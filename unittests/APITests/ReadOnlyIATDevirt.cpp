// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Arm64ECEntryThunk.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/set.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <vector>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class IatSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  bool ExecWritable {false};
  uint64_t IatBase {};
  uint64_t IatSize {};
  bool IatReadOnly {true};
  fextl::set<uint64_t> ProtectedPages;

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, ExecWritable, false};
    }
    return {0, 0, false, false};
  }

  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    if (Size == 0 || Address + Size < Address) {
      return false;
    }
    const bool InIat = IatReadOnly && Address >= IatBase && Address + Size <= IatBase + IatSize;
    const bool InCode = !ExecWritable && Address >= ExecBase && Address + Size <= ExecBase + ExecSize;
    if (!InIat && !InCode) {
      return false;
    }
    if (SameImageSection) {
      *SameImageSection = InCode;
    }
    return true;
  }

  void MarkGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Start, uint64_t Length) override {
    for (uint64_t P = Start & FEXCore::Utils::FEX_PAGE_MASK; P < Start + Length; P += FEXCore::Utils::FEX_PAGE_SIZE) {
      ProtectedPages.insert(P);
    }
  }
};

#ifdef VIXL_SIMULATOR
class CountingSimulator final : public vixl::aarch64::Simulator {
public:
  explicit CountingSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    DisableGCSCheck();
  }

  uint64_t DynamicInstructions {};

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    ++DynamicInstructions;
    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};
#endif

void* MapLow32BitMemory(size_t Size, int Prot) {
  int HintFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_32BIT
  HintFlags |= MAP_32BIT;
#endif
  for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x1000'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr = mmap(reinterpret_cast<void*>(Hint), Size, Prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (FixedPtr != MAP_FAILED) {
      const uint64_t Addr = reinterpret_cast<uint64_t>(FixedPtr);
      if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
        return FixedPtr;
      }
      munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = mmap(reinterpret_cast<void*>(Hint), Size, Prot, HintFlags, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
      return Ptr;
    }
    munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

void* MapCanonical64BitMemory(size_t Size, int Prot) {
  constexpr uint64_t MaxCanonicalUserAddr = 1ULL << 47;
  auto IsCanonical = [Size](void* Ptr) -> bool {
    if (Ptr == MAP_FAILED) {
      return false;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    return Addr != 0 && Addr < MaxCanonicalUserAddr && (MaxCanonicalUserAddr - Addr) >= Size;
  };

  // Prefer canonical 47-bit guest user addresses (48-bit ARM64 Linux kernels hand out 0xff...
  // from mmap(nullptr, ...), which exceeds x86-64 canonical 47-bit user VA space).
  for (uint64_t Hint = 0x0000'0002'0000'0000ULL; Hint <= 0x0000'000E'0000'0000ULL; Hint += 0x0000'0001'0000'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr = mmap(reinterpret_cast<void*>(Hint), Size, Prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (IsCanonical(FixedPtr)) {
      return FixedPtr;
    }
    if (FixedPtr != MAP_FAILED) {
      munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = mmap(reinterpret_cast<void*>(Hint), Size, Prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (IsCanonical(Ptr)) {
      return Ptr;
    }
    if (Ptr != MAP_FAILED) {
      munmap(Ptr, Size);
    }
  }

  for (uint64_t Hint = 0x0000'0010'0000'0000ULL; Hint <= 0x0000'7000'0000'0000ULL; Hint <<= 1) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr = mmap(reinterpret_cast<void*>(Hint), Size, Prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (IsCanonical(FixedPtr)) {
      return FixedPtr;
    }
    if (FixedPtr != MAP_FAILED) {
      munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = mmap(reinterpret_cast<void*>(Hint), Size, Prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (IsCanonical(Ptr)) {
      return Ptr;
    }
    if (Ptr != MAP_FAILED) {
      munmap(Ptr, Size);
    }
  }

  void* Fallback = mmap(nullptr, Size, Prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (IsCanonical(Fallback)) {
    return Fallback;
  }
  if (Fallback != MAP_FAILED) {
    munmap(Fallback, Size);
  }
  return MapLow32BitMemory(Size, Prot);
}

struct IatTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  IatSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* IatBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;
  bool Is64Bit {true};
  bool CombinedBuf {false};
  uint64_t DoneRIP {};
  static constexpr size_t CodeBufSize = 4096 * 4;
  static constexpr size_t IatBufSize = 4096 * 2;
  static constexpr size_t StackBufSize = 4096 * 2;

  explicit IatTestEnv(bool Is64Bit_ = true, bool Multiblock = true)
    : Is64Bit(Is64Bit_) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, Multiblock ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

    auto AllocBuf = [this](size_t Size) -> uint8_t* {
      void* Ptr = Is64Bit ? MapCanonical64BitMemory(Size, PROT_READ | PROT_WRITE) : MapLow32BitMemory(Size, PROT_READ | PROT_WRITE);
      REQUIRE(Ptr != MAP_FAILED);
      if (Is64Bit) {
        REQUIRE(reinterpret_cast<uint64_t>(Ptr) + Size <= (1ULL << 47));
      } else {
        REQUIRE(reinterpret_cast<uint64_t>(Ptr) + Size <= 0x1'0000'0000ULL);
      }
      return static_cast<uint8_t*>(Ptr);
    };

    if (Is64Bit) {
      // Single contiguous 6-page region (4 code pages + 2 IAT pages) ensures RIP-relative disp32 always fits.
      auto* Combined = AllocBuf(CodeBufSize + IatBufSize);
      CodeBuf = Combined;
      IatBuf = Combined + CodeBufSize;
      CombinedBuf = true;
    } else {
      CodeBuf = AllocBuf(CodeBufSize);
      IatBuf = AllocBuf(IatBufSize);
    }
    StackBuf = AllocBuf(StackBufSize);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memset(IatBuf, 0, IatBufSize);
    std::memset(StackBuf, 0, StackBufSize);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = CodeBufSize;
    SyscallHandler.ExecWritable = false;
    SyscallHandler.IatBase = reinterpret_cast<uint64_t>(IatBuf);
    SyscallHandler.IatSize = IatBufSize;
    SyscallHandler.IatReadOnly = true;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = GDT;
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    DoneRIP = reinterpret_cast<uint64_t>(CodeBuf + CodeBufSize - 16);
    RegisterDoneSentinel();
  }

  ~IatTestEnv() {
    if (IatBuf && IatBuf != MAP_FAILED) {
      mprotect(IatBuf, IatBufSize, PROT_READ | PROT_WRITE);
    }
    if (Thread) {
      if (OwnedCallRetStack && Thread->CallRetStackBase == OwnedCallRetStack) {
        Thread->CallRetStackBase = nullptr;
      }
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    if (CombinedBuf) {
      if (CodeBuf && CodeBuf != MAP_FAILED) {
        munmap(CodeBuf, CodeBufSize + IatBufSize);
      }
    } else {
      if (CodeBuf && CodeBuf != MAP_FAILED) {
        munmap(CodeBuf, CodeBufSize);
      }
      if (IatBuf && IatBuf != MAP_FAILED) {
        munmap(IatBuf, IatBufSize);
      }
    }
    if (StackBuf && StackBuf != MAP_FAILED) {
      munmap(StackBuf, StackBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  void RegisterDoneSentinel() {
    auto* Cache = Thread->LookupCache.get();
    const uint64_t StopHandler = Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA;
    REQUIRE(StopHandler != 0);
    {
      auto WLk = Cache->AcquireWriteLock();
      const std::array<uint64_t, 1> Pages {DoneRIP & FEXCore::Utils::FEX_PAGE_MASK};
      Cache->Shared->AddBlockMapping(DoneRIP, Pages, reinterpret_cast<void*>(StopHandler), WLk);
    }
    REQUIRE(Cache->FindBlock(Thread, DoneRIP) == StopHandler);
  }

  void InvalidateRange(uint64_t Start, uint64_t Length) {
    auto CodeInvalidationLk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(Start, Length);
    CTX->InvalidateThreadCachedCodeRange(Thread, Start, Length);
  }

  void ResetCodeCache() {
    InvalidateRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    InvalidateRange(reinterpret_cast<uint64_t>(IatBuf), IatBufSize);
    SyscallHandler.ProtectedPages.clear();
    RegisterDoneSentinel();
  }

  uint64_t CodeAddr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(CodeBuf + Offset);
  }

  uint64_t IatAddr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(IatBuf + Offset);
  }

  void WriteCode(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void WriteCodeVec(size_t Offset, const std::vector<uint8_t>& Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.data(), Bytes.size());
  }

  void SetIatProt(bool ReadOnly) {
    REQUIRE(mprotect(IatBuf, IatBufSize, ReadOnly ? PROT_READ : (PROT_READ | PROT_WRITE)) == 0);
    SyscallHandler.IatReadOnly = ReadOnly;
  }

  void WriteIat64(size_t Offset, uint64_t Val) {
    REQUIRE(mprotect(IatBuf, IatBufSize, PROT_READ | PROT_WRITE) == 0);
    std::memcpy(IatBuf + Offset, &Val, sizeof(Val));
    if (SyscallHandler.IatReadOnly) {
      REQUIRE(mprotect(IatBuf, IatBufSize, PROT_READ) == 0);
    }
  }

  void WriteIat32(size_t Offset, uint32_t Val) {
    REQUIRE(mprotect(IatBuf, IatBufSize, PROT_READ | PROT_WRITE) == 0);
    std::memcpy(IatBuf + Offset, &Val, sizeof(Val));
    if (SyscallHandler.IatReadOnly) {
      REQUIRE(mprotect(IatBuf, IatBufSize, PROT_READ) == 0);
    }
  }

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = CodeAddr(Offset);
    Capture.Compile(*CTX, Thread, GuestRIP, MaxInst);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  bool BlockTracksPage(uint64_t EntryRIP, uint64_t PageAddr) const {
    const uint64_t Page = PageAddr & FEXCore::Utils::FEX_PAGE_MASK;
    auto RLk = Thread->LookupCache->Shared->AcquireReadLock();
    auto It = Thread->LookupCache->Shared->BlockList.find(EntryRIP);
    if (It == Thread->LookupCache->Shared->BlockList.end()) {
      return false;
    }
    const auto Pages = It->second.CodePages();
    return std::find(Pages.begin(), Pages.end(), Page) != Pages.end();
  }

  bool HasDisasm(std::string_view Needle) const {
    return FindFirstContaining(Capture.Lines, Needle).has_value();
  }

#ifdef VIXL_SIMULATOR
  struct SimResult {
    uint64_t RAX {};
    uint64_t RSP {};
    uint64_t ExpectedRSP {};
    uint64_t DynamicInstructions {};
  };

  SimResult RunGuest(size_t EntryOffset, uint64_t RAX = 0) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.rip = CodeAddr(EntryOffset);
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = RAX;

    const uint64_t StackTop = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 64);
    if (Is64Bit) {
      std::memcpy(reinterpret_cast<void*>(StackTop), &DoneRIP, sizeof(DoneRIP));
    } else {
      const uint32_t DoneRIP32 = static_cast<uint32_t>(DoneRIP);
      std::memcpy(reinterpret_cast<void*>(StackTop), &DoneRIP32, sizeof(DoneRIP32));
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    const uint64_t CallRetMid = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    std::memset(reinterpret_cast<void*>(CallRetMid - 128), 0, 256);
    Frame->State.callret_sp = CallRetMid;

    RegisterDoneSentinel();

    vixl::aarch64::Decoder Decoder;
    CountingSimulator Sim(&Decoder);
    Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
    Sim.WriteXRegister(1, 0);
    const auto* DispatchEntry = reinterpret_cast<const vixl::aarch64::Instruction*>(Impl()->Dispatcher->GetBufferBase());
    Sim.RunFrom(DispatchEntry);

    return {
      .RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX],
      .RSP = Frame->State.gregs[FEXCore::X86State::REG_RSP],
      .ExpectedRSP = StackTop + (Is64Bit ? 8ULL : 4ULL),
      .DynamicInstructions = Sim.DynamicInstructions,
    };
  }
#endif
};

void AppendU32(std::vector<uint8_t>& Buf, uint32_t Val) {
  const size_t Pos = Buf.size();
  Buf.resize(Pos + 4);
  std::memcpy(Buf.data() + Pos, &Val, 4);
}

void AppendI32(std::vector<uint8_t>& Buf, int32_t Val) {
  AppendU32(Buf, static_cast<uint32_t>(Val));
}

void BuildArm64ECFfs(uint8_t Dst[14], uint64_t FfsAddr, uint64_t NativeEC) {
  static constexpr uint8_t Prefix[10] = {0x48, 0x8B, 0xC4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5D, 0xE9};
  std::memcpy(Dst, Prefix, sizeof(Prefix));
  const int32_t Rel32 = static_cast<int32_t>(static_cast<int64_t>(NativeEC) - static_cast<int64_t>(FfsAddr + 14ULL));
  std::memcpy(Dst + sizeof(Prefix), &Rel32, sizeof(Rel32));
}
} // namespace

TEST_CASE("ReadOnlyIATDevirt - 64-bit FF 15 CALL and FF 25 JMP devirtualization") {
  IatTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t CalleeOff = 0x400;
  constexpr size_t CallSiteOff = 0x100;
  constexpr size_t JmpSiteOff = 0x200;
  constexpr size_t IatSlotOff = 0x080;

  // Callee: add eax, 0x1234; ret
  Env.WriteCode(CalleeOff, {0x05, 0x34, 0x12, 0x00, 0x00, 0xC3});
  Env.WriteIat64(IatSlotOff, Env.CodeAddr(CalleeOff));

  // Caller (FF 15): call qword [rip + disp32]; add eax, 1; ret
  {
    std::vector<uint8_t> Code {0xFF, 0x15};
    const int32_t Disp =
      static_cast<int32_t>(static_cast<int64_t>(Env.IatAddr(IatSlotOff)) - static_cast<int64_t>(Env.CodeAddr(CallSiteOff + 6)));
    AppendI32(Code, Disp);
    Code.insert(Code.end(), {0x83, 0xC0, 0x01, 0xC3});
    Env.WriteCodeVec(CallSiteOff, Code);
  }

  // Import stub (FF 25): jmp qword [rip + disp32]
  {
    std::vector<uint8_t> Code {0xFF, 0x25};
    const int32_t Disp =
      static_cast<int32_t>(static_cast<int64_t>(Env.IatAddr(IatSlotOff)) - static_cast<int64_t>(Env.CodeAddr(JmpSiteOff + 6)));
    AppendI32(Code, Disp);
    Env.WriteCodeVec(JmpSiteOff, Code);
  }

  SECTION("FF 15 CALL devirtualizes on RO IAT, skips DiskCache, tracks IAT page, and beats writable baseline") {
    // Baseline: writable IAT page MUST NOT devirtualize.
    Env.SetIatProt(false);
    REQUIRE(Env.CompileAt(CalleeOff) != 0);
    REQUIRE(Env.CompileAt(CallSiteOff) != 0);
    const auto* WritableInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(WritableInfo != nullptr);
    CHECK(WritableInfo->DevirtualizedBranches.empty());
    CHECK_FALSE(WritableInfo->HasNonDiskCacheableInline);
    CHECK_FALSE(Env.BlockTracksPage(Env.CodeAddr(CallSiteOff), Env.IatAddr(IatSlotOff)));
#ifdef VIXL_DISASSEMBLER
    const auto WritableBrIdx = FindFirstContaining(Env.Capture.Lines, "blr ");
    REQUIRE(WritableBrIdx.has_value());
    const auto WritableL1Hash = FindFirstContaining(Env.Capture.Lines, "eor ");
    CHECK((WritableL1Hash.has_value() && *WritableL1Hash < *WritableBrIdx));
#endif
#ifdef VIXL_SIMULATOR
    const auto WritableRes1 = Env.RunGuest(CallSiteOff, 0x10);
    CHECK(WritableRes1.RAX == 0x1245);
    CHECK(WritableRes1.RSP == WritableRes1.ExpectedRSP);
    // Second run hits the warm L1 cache on the writable indirect CALL path.
    const auto WritableRes2 = Env.RunGuest(CallSiteOff, 0x20);
    CHECK(WritableRes2.RAX == 0x1255);
    CHECK(WritableRes2.RSP == WritableRes2.ExpectedRSP);
#endif

    // Now switch IAT page to PROT_READ and recompile.
    Env.ResetCodeCache();
    Env.SetIatProt(true);
    REQUIRE(Env.CompileAt(CalleeOff) != 0);
    REQUIRE(Env.CompileAt(CallSiteOff) != 0);
    const auto* RoInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(RoInfo != nullptr);
    REQUIRE(RoInfo->DevirtualizedBranches.contains(Env.CodeAddr(CallSiteOff)));
    CHECK(RoInfo->DevirtualizedBranches.at(Env.CodeAddr(CallSiteOff)) == Env.CodeAddr(CalleeOff));
    CHECK(RoInfo->HasNonDiskCacheableInline);
    CHECK(Env.BlockTracksPage(Env.CodeAddr(CallSiteOff), Env.IatAddr(IatSlotOff)));

#ifdef VIXL_DISASSEMBLER
    const auto RoBlIdx = FindFirstContaining(Env.Capture.Lines, "bl #");
    REQUIRE(RoBlIdx.has_value());
    INFO("64-bit FF 15 static hot-path insns: writable=" << (*WritableBrIdx + 1) << " ro=" << (*RoBlIdx + 1));
    CHECK(*RoBlIdx < *WritableBrIdx);
    const auto RoL1Hash = FindFirstContaining(Env.Capture.Lines, "eor ");
    CHECK_FALSE((RoL1Hash.has_value() && *RoL1Hash < *RoBlIdx));
    const auto RoBlr = FindFirstContaining(Env.Capture.Lines, "blr ");
    CHECK_FALSE((RoBlr.has_value() && *RoBlr < *RoBlIdx));
#endif

#ifdef VIXL_SIMULATOR
    // Run 1 invokes ExitFunctionLink and backpatches `bl JmpThunk` -> `bl CalleeHost`.
    const auto Res1 = Env.RunGuest(CallSiteOff, 0x10);
    CHECK(Res1.RAX == 0x1245);
    CHECK(Res1.RSP == Res1.ExpectedRSP);
    // Run 2 executes the directly linked `bl CalleeHost` + CallRetStack return.
    const auto Res2 = Env.RunGuest(CallSiteOff, 0x20);
    CHECK(Res2.RAX == 0x1255);
    CHECK(Res2.RSP == Res2.ExpectedRSP);
    INFO("64-bit FF 15 warm dynamic insns: writable=" << WritableRes2.DynamicInstructions << " ro=" << Res2.DynamicInstructions);
    CHECK(Res2.DynamicInstructions < WritableRes2.DynamicInstructions);
#endif
  }

  SECTION("FF 25 JMP devirtualizes on RO IAT to direct linked branch") {
    Env.SetIatProt(false);
    REQUIRE(Env.CompileAt(CalleeOff) != 0);
    REQUIRE(Env.CompileAt(JmpSiteOff) != 0);
    const auto* WritableInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(WritableInfo != nullptr);
    CHECK(WritableInfo->DevirtualizedBranches.empty());
    CHECK_FALSE(WritableInfo->HasNonDiskCacheableInline);
#ifdef VIXL_DISASSEMBLER
    const auto WritableBrIdx = FindFirstContaining(Env.Capture.Lines, "br ");
    REQUIRE(WritableBrIdx.has_value());
    const auto WritableL1Hash = FindFirstContaining(Env.Capture.Lines, "eor ");
    CHECK((WritableL1Hash.has_value() && *WritableL1Hash < *WritableBrIdx));
#endif
#ifdef VIXL_SIMULATOR
    const auto WritableRes1 = Env.RunGuest(JmpSiteOff, 0x100);
    CHECK(WritableRes1.RAX == 0x1334);
    CHECK(WritableRes1.RSP == WritableRes1.ExpectedRSP);
    const auto WritableRes2 = Env.RunGuest(JmpSiteOff, 0x200);
    CHECK(WritableRes2.RAX == 0x1434);
    CHECK(WritableRes2.RSP == WritableRes2.ExpectedRSP);
#endif

    Env.ResetCodeCache();
    Env.SetIatProt(true);
    REQUIRE(Env.CompileAt(CalleeOff) != 0);
    REQUIRE(Env.CompileAt(JmpSiteOff) != 0);
    const auto* RoInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(RoInfo != nullptr);
    REQUIRE(RoInfo->DevirtualizedBranches.contains(Env.CodeAddr(JmpSiteOff)));
    CHECK(RoInfo->DevirtualizedBranches.at(Env.CodeAddr(JmpSiteOff)) == Env.CodeAddr(CalleeOff));
    CHECK(RoInfo->HasNonDiskCacheableInline);
    CHECK(Env.BlockTracksPage(Env.CodeAddr(JmpSiteOff), Env.IatAddr(IatSlotOff)));

#ifdef VIXL_DISASSEMBLER
    const auto RoBIdx = FindFirstContaining(Env.Capture.Lines, "b #");
    REQUIRE(RoBIdx.has_value());
    INFO("64-bit FF 25 static hot-path insns: writable=" << (*WritableBrIdx + 1) << " ro=" << (*RoBIdx + 1));
    CHECK(*RoBIdx < *WritableBrIdx);
    const auto RoL1Hash = FindFirstContaining(Env.Capture.Lines, "eor ");
    CHECK_FALSE((RoL1Hash.has_value() && *RoL1Hash < *RoBIdx));
    const auto RoBr = FindFirstContaining(Env.Capture.Lines, "br ");
    CHECK_FALSE((RoBr.has_value() && *RoBr < *RoBIdx));
#endif

#ifdef VIXL_SIMULATOR
    // Run 1 invokes ExitFunctionLink and backpatches `b JmpThunk` -> `b CalleeHost`.
    const auto Res1 = Env.RunGuest(JmpSiteOff, 0x100);
    CHECK(Res1.RAX == 0x1334);
    CHECK(Res1.RSP == Res1.ExpectedRSP);
    // Run 2 executes the directly linked `b CalleeHost`.
    const auto Res2 = Env.RunGuest(JmpSiteOff, 0x200);
    CHECK(Res2.RAX == 0x1434);
    CHECK(Res2.RSP == Res2.ExpectedRSP);
    INFO("64-bit FF 25 warm dynamic insns: writable=" << WritableRes2.DynamicInstructions << " ro=" << Res2.DynamicInstructions);
    CHECK(Res2.DynamicInstructions < WritableRes2.DynamicInstructions);
#endif
  }
}

TEST_CASE("ReadOnlyIATDevirt - Page-straddling 64-bit RO IAT slot tracks both pages") {
  IatTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t CalleeOff = 0x400;
  constexpr size_t CallSiteOff = 0x100;
  // Offset 0xFFC straddles IatBuf page 0 and page 1 (8 bytes: [0xFFC, 0x1004)).
  constexpr size_t StraddleOff = 0xFFC;

  Env.WriteCode(CalleeOff, {0xB8, 0x77, 0x00, 0x00, 0x00, 0xC3});
  Env.WriteIat64(StraddleOff, Env.CodeAddr(CalleeOff));

  std::vector<uint8_t> Code {0xFF, 0x15};
  const int32_t Disp =
    static_cast<int32_t>(static_cast<int64_t>(Env.IatAddr(StraddleOff)) - static_cast<int64_t>(Env.CodeAddr(CallSiteOff + 6)));
  AppendI32(Code, Disp);
  Code.push_back(0xC3);
  Env.WriteCodeVec(CallSiteOff, Code);

  Env.SetIatProt(true);
  REQUIRE(Env.CompileAt(CallSiteOff) != 0);

  CHECK(Env.BlockTracksPage(Env.CodeAddr(CallSiteOff), Env.IatAddr(0)));
  CHECK(Env.BlockTracksPage(Env.CodeAddr(CallSiteOff), Env.IatAddr(4096)));

  // Invalidating ONLY the second straddled page must evict the compiled caller block.
  Env.InvalidateRange(Env.IatAddr(4096), 4096);
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, Env.CodeAddr(CallSiteOff)) == 0);
}

TEST_CASE("ReadOnlyIATDevirt - 32-bit [abs32] and SIB [disp32] FF 15 / FF 25 devirtualization") {
  IatTestEnv Env(/*Is64Bit=*/false);

  constexpr size_t CalleeOff = 0x400;
  constexpr size_t CallAbsOff = 0x100;
  constexpr size_t JmpAbsOff = 0x140;
  constexpr size_t CallSibOff = 0x180;
  constexpr size_t JmpSibOff = 0x1C0;
  constexpr size_t IatSlotOff = 0x040;

  // Callee: add eax, 0x42; ret
  Env.WriteCode(CalleeOff, {0x83, 0xC0, 0x42, 0xC3});
  Env.WriteIat32(IatSlotOff, static_cast<uint32_t>(Env.CodeAddr(CalleeOff)));
  const uint32_t SlotAbs32 = static_cast<uint32_t>(Env.IatAddr(IatSlotOff));

  // FF 15 <abs32>; add eax, 1; ret
  {
    std::vector<uint8_t> Code {0xFF, 0x15};
    AppendU32(Code, SlotAbs32);
    Code.insert(Code.end(), {0x83, 0xC0, 0x01, 0xC3});
    Env.WriteCodeVec(CallAbsOff, Code);
  }
  // FF 25 <abs32>
  {
    std::vector<uint8_t> Code {0xFF, 0x25};
    AppendU32(Code, SlotAbs32);
    Env.WriteCodeVec(JmpAbsOff, Code);
  }
  // FF 14 25 <abs32>; add eax, 2; ret (SIB no-base, no-index [disp32])
  {
    std::vector<uint8_t> Code {0xFF, 0x14, 0x25};
    AppendU32(Code, SlotAbs32);
    Code.insert(Code.end(), {0x83, 0xC0, 0x02, 0xC3});
    Env.WriteCodeVec(CallSibOff, Code);
  }
  // FF 24 25 <abs32> (SIB no-base, no-index [disp32])
  {
    std::vector<uint8_t> Code {0xFF, 0x24, 0x25};
    AppendU32(Code, SlotAbs32);
    Env.WriteCodeVec(JmpSibOff, Code);
  }

  // Measure writable baseline for 32-bit [abs32] FF 15 and FF 25.
  Env.SetIatProt(false);
  REQUIRE(Env.CompileAt(CalleeOff) != 0);
  REQUIRE(Env.CompileAt(CallAbsOff) != 0);
#ifdef VIXL_DISASSEMBLER
  const auto Writable32CallIdx = FindFirstContaining(Env.Capture.Lines, "blr ");
  REQUIRE(Writable32CallIdx.has_value());
#endif
#ifdef VIXL_SIMULATOR
  CHECK(Env.RunGuest(CallAbsOff, 0x10).RAX == 0x53);
  const auto Writable32CallRes = Env.RunGuest(CallAbsOff, 0x20);
  CHECK(Writable32CallRes.RAX == 0x63);
#endif
  REQUIRE(Env.CompileAt(JmpAbsOff) != 0);
#ifdef VIXL_DISASSEMBLER
  const auto Writable32JmpIdx = FindFirstContaining(Env.Capture.Lines, "br ");
  REQUIRE(Writable32JmpIdx.has_value());
#endif
#ifdef VIXL_SIMULATOR
  CHECK(Env.RunGuest(JmpAbsOff, 0x10).RAX == 0x52);
  const auto Writable32JmpRes = Env.RunGuest(JmpAbsOff, 0x20);
  CHECK(Writable32JmpRes.RAX == 0x62);
#endif

  Env.ResetCodeCache();
  Env.SetIatProt(true);
  REQUIRE(Env.CompileAt(CalleeOff) != 0);

  for (const size_t Off : {CallAbsOff, JmpAbsOff, CallSibOff, JmpSibOff}) {
    REQUIRE(Env.CompileAt(Off) != 0);
    const auto* Info = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Info != nullptr);
    REQUIRE(Info->DevirtualizedBranches.contains(Env.CodeAddr(Off)));
    CHECK(Info->DevirtualizedBranches.at(Env.CodeAddr(Off)) == Env.CodeAddr(CalleeOff));
    CHECK(Info->HasNonDiskCacheableInline);
    CHECK(Env.BlockTracksPage(Env.CodeAddr(Off), Env.IatAddr(IatSlotOff)));
#ifdef VIXL_DISASSEMBLER
    if (Off == CallAbsOff) {
      const auto RoIdx = FindFirstContaining(Env.Capture.Lines, "bl #");
      REQUIRE(RoIdx.has_value());
      INFO("32-bit FF 15 [abs32] static hot-path insns: writable=" << (*Writable32CallIdx + 1) << " ro=" << (*RoIdx + 1));
      CHECK(*RoIdx < *Writable32CallIdx);
    } else if (Off == JmpAbsOff) {
      const auto RoIdx = FindFirstContaining(Env.Capture.Lines, "b #");
      REQUIRE(RoIdx.has_value());
      INFO("32-bit FF 25 [abs32] static hot-path insns: writable=" << (*Writable32JmpIdx + 1) << " ro=" << (*RoIdx + 1));
      CHECK(*RoIdx < *Writable32JmpIdx);
    }
#endif
  }

#ifdef VIXL_SIMULATOR
  CHECK(Env.RunGuest(CallAbsOff, 0x10).RAX == 0x53);
  const auto Ro32CallRes = Env.RunGuest(CallAbsOff, 0x20);
  CHECK(Ro32CallRes.RAX == 0x63);
  INFO("32-bit FF 15 [abs32] warm dynamic insns: writable=" << Writable32CallRes.DynamicInstructions << " ro=" << Ro32CallRes.DynamicInstructions);
  CHECK(Ro32CallRes.DynamicInstructions < Writable32CallRes.DynamicInstructions);

  CHECK(Env.RunGuest(JmpAbsOff, 0x10).RAX == 0x52);
  const auto Ro32JmpRes = Env.RunGuest(JmpAbsOff, 0x20);
  CHECK(Ro32JmpRes.RAX == 0x62);
  INFO("32-bit FF 25 [abs32] warm dynamic insns: writable=" << Writable32JmpRes.DynamicInstructions << " ro=" << Ro32JmpRes.DynamicInstructions);
  CHECK(Ro32JmpRes.DynamicInstructions < Writable32JmpRes.DynamicInstructions);

  CHECK(Env.RunGuest(CallSibOff, 0x10).RAX == 0x54);
  CHECK(Env.RunGuest(JmpSibOff, 0x10).RAX == 0x52);
#endif
}

TEST_CASE("ReadOnlyIATDevirt - Negative guards refuse unsafe encodings and targets") {
  IatTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t CalleeOff = 0x400;
  constexpr size_t ValidSlotOff = 0x080;
  constexpr size_t ZeroSlotOff = 0x088;
  constexpr size_t NonCanonSlotOff = 0x090;
  constexpr size_t Above47SlotOff = 0x098;

  Env.WriteCode(CalleeOff, {0xC3});
  Env.WriteIat64(ValidSlotOff, Env.CodeAddr(CalleeOff));
  Env.WriteIat64(ZeroSlotOff, 0);
  Env.WriteIat64(NonCanonSlotOff, 0xFFFF'8000'0000'1000ULL);
  Env.WriteIat64(Above47SlotOff, 0x0000'8000'0000'1000ULL);
  Env.SetIatProt(true);

  auto CheckRefused = [&](size_t SiteOff, const std::vector<uint8_t>& Bytes, uint64_t MaxInst = 0) {
    Env.ResetCodeCache();
    Env.WriteCodeVec(SiteOff, Bytes);
    REQUIRE(Env.CompileAt(SiteOff, MaxInst) != 0);
    const auto* Info = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Info != nullptr);
    CHECK(Info->DevirtualizedBranches.empty());
    CHECK_FALSE(Info->HasNonDiskCacheableInline);
  };

  auto MakeRipCall = [&](size_t SiteOff, std::initializer_list<uint8_t> Prefix, uint8_t ModRM, size_t SlotOff) {
    std::vector<uint8_t> Bytes(Prefix);
    Bytes.push_back(0xFF);
    Bytes.push_back(ModRM);
    const size_t InstLen = Bytes.size() + 4;
    const int32_t Disp =
      static_cast<int32_t>(static_cast<int64_t>(Env.IatAddr(SlotOff)) - static_cast<int64_t>(Env.CodeAddr(SiteOff + InstLen)));
    AppendI32(Bytes, Disp);
    Bytes.push_back(0xC3);
    return Bytes;
  };

  // Segment overrides (GS / FS) must not devirtualize.
  CheckRefused(0x100, MakeRipCall(0x100, {0x65}, 0x15, ValidSlotOff));
  CheckRefused(0x120, MakeRipCall(0x120, {0x64}, 0x25, ValidSlotOff));

  // Operand-size override (0x66) and address-size override (0x67) must not devirtualize.
  CheckRefused(0x140, MakeRipCall(0x140, {0x66}, 0x15, ValidSlotOff));
  CheckRefused(0x160, MakeRipCall(0x160, {0x67}, 0x25, ValidSlotOff));

  // Null target and non-canonical / >= 47-bit 64-bit targets must not devirtualize.
  CheckRefused(0x180, MakeRipCall(0x180, {}, 0x15, ZeroSlotOff));
  CheckRefused(0x1A0, MakeRipCall(0x1A0, {}, 0x25, NonCanonSlotOff));
  CheckRefused(0x1B0, MakeRipCall(0x1B0, {}, 0x15, Above47SlotOff));

  // Register-indirect call/jmp (`call rax`, `jmp [rax]`) must not devirtualize.
  CheckRefused(0x1C0, {0xFF, 0xD0, 0xC3});
  CheckRefused(0x1E0, {0xFF, 0x20});

  // Single-instruction mode (`MaxInst == 1`) must not devirtualize.
  CheckRefused(0x200, MakeRipCall(0x200, {}, 0x15, ValidSlotOff), /*MaxInst=*/1);
}

TEST_CASE("ReadOnlyIATDevirt - Hotpatch via mprotect(RW) invalidates and executes new hook target") {
  IatTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t TargetAOff = 0x400;
  constexpr size_t TargetBOff = 0x440;
  constexpr size_t CallSiteOff = 0x100;
  constexpr size_t JmpSiteOff = 0x140;
  constexpr size_t IatSlotOff = 0x080;

  // TargetA: mov eax, 0x1111; ret
  Env.WriteCode(TargetAOff, {0xB8, 0x11, 0x11, 0x00, 0x00, 0xC3});
  // TargetB: mov eax, 0x2222; ret
  Env.WriteCode(TargetBOff, {0xB8, 0x22, 0x22, 0x00, 0x00, 0xC3});

  // Caller: call qword [rip + iat]; ret
  {
    std::vector<uint8_t> Code {0xFF, 0x15};
    const int32_t Disp =
      static_cast<int32_t>(static_cast<int64_t>(Env.IatAddr(IatSlotOff)) - static_cast<int64_t>(Env.CodeAddr(CallSiteOff + 6)));
    AppendI32(Code, Disp);
    Code.push_back(0xC3);
    Env.WriteCodeVec(CallSiteOff, Code);
  }
  // Stub: jmp qword [rip + iat]
  {
    std::vector<uint8_t> Code {0xFF, 0x25};
    const int32_t Disp =
      static_cast<int32_t>(static_cast<int64_t>(Env.IatAddr(IatSlotOff)) - static_cast<int64_t>(Env.CodeAddr(JmpSiteOff + 6)));
    AppendI32(Code, Disp);
    Env.WriteCodeVec(JmpSiteOff, Code);
  }

  // Initial state: RO IAT -> TargetA.
  Env.WriteIat64(IatSlotOff, Env.CodeAddr(TargetAOff));
  Env.SetIatProt(true);

#ifdef VIXL_SIMULATOR
  CHECK(Env.RunGuest(CallSiteOff).RAX == 0x1111);
  CHECK(Env.RunGuest(JmpSiteOff).RAX == 0x1111);
#else
  REQUIRE(Env.CompileAt(CallSiteOff) != 0);
  REQUIRE(Env.CompileAt(JmpSiteOff) != 0);
#endif
  REQUIRE(Env.BlockTracksPage(Env.CodeAddr(CallSiteOff), Env.IatAddr(IatSlotOff)));
  REQUIRE(Env.BlockTracksPage(Env.CodeAddr(JmpSiteOff), Env.IatAddr(IatSlotOff)));

  // Hotpatch: mprotect(PROT_READ | PROT_WRITE), invalidate ONLY the IAT page (not the code page!),
  // verify both caller blocks are evicted, write TargetB, restore PROT_READ, and re-run.
  Env.SetIatProt(false);
  Env.InvalidateRange(Env.IatAddr(IatSlotOff) & FEXCore::Utils::FEX_PAGE_MASK, FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, Env.CodeAddr(CallSiteOff)) == 0);
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, Env.CodeAddr(JmpSiteOff)) == 0);

  Env.WriteIat64(IatSlotOff, Env.CodeAddr(TargetBOff));
  Env.SetIatProt(true);

#ifdef VIXL_SIMULATOR
  CHECK(Env.RunGuest(CallSiteOff).RAX == 0x2222);
  CHECK(Env.RunGuest(JmpSiteOff).RAX == 0x2222);
#else
  REQUIRE(Env.CompileAt(CallSiteOff) != 0);
  const auto* UpdatedInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  REQUIRE(UpdatedInfo != nullptr);
  CHECK(UpdatedInfo->DevirtualizedBranches.at(Env.CodeAddr(CallSiteOff)) == Env.CodeAddr(TargetBOff));
#endif
}

TEST_CASE("ReadOnlyIATDevirt - 1-hop ARM64EC .hexpthk FFS collapse verification") {
  constexpr uint64_t FfsAddr = 0x0000'0001'8001'0000ULL;
  constexpr uint64_t PosNativeEC = 0x0000'0001'8005'4320ULL;
  constexpr uint64_t NegNativeEC = 0x0000'0001'7FFE'1200ULL;

  uint8_t FfsBytes[14] {};
  auto ReadFromBuf = [&](uint64_t Addr, uint8_t* Dst, size_t Len) -> bool {
    if (Addr != FfsAddr || Len != sizeof(FfsBytes)) {
      return false;
    }
    std::memcpy(Dst, FfsBytes, Len);
    return true;
  };
  auto IsEcTarget = [&](uint64_t Addr) -> bool {
    return Addr == PosNativeEC || Addr == NegNativeEC;
  };

  // Positive displacement unmodified FFS on RO exec page collapses to NativeEC.
  {
    BuildArm64ECFfs(FfsBytes, FfsAddr, PosNativeEC);
    uint64_t OutNativeEC = 0;
    CHECK(FEXCore::TryCollapseArm64ECFfsHop(FfsAddr, IsEcTarget, [](uint64_t, size_t) { return true; }, ReadFromBuf, OutNativeEC));
    CHECK(OutNativeEC == PosNativeEC);
  }

  // Negative displacement unmodified FFS on RO exec page collapses to NativeEC.
  {
    BuildArm64ECFfs(FfsBytes, FfsAddr, NegNativeEC);
    uint64_t OutNativeEC = 0;
    CHECK(FEXCore::TryCollapseArm64ECFfsHop(FfsAddr, IsEcTarget, [](uint64_t, size_t) { return true; }, ReadFromBuf, OutNativeEC));
    CHECK(OutNativeEC == NegNativeEC);
  }

  // Patched / hooked FFS bytes must be refused (e.g. detour `E9` at byte 0 or `CC` breakpoint).
  {
    BuildArm64ECFfs(FfsBytes, FfsAddr, PosNativeEC);
    FfsBytes[0] = 0xE9;
    uint64_t OutNativeEC = 0xDEAD;
    CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsHop(FfsAddr, IsEcTarget, [](uint64_t, size_t) { return true; }, ReadFromBuf, OutNativeEC));
    CHECK(OutNativeEC == 0xDEAD);

    BuildArm64ECFfs(FfsBytes, FfsAddr, PosNativeEC);
    FfsBytes[7] = 0xCC;
    CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsHop(FfsAddr, IsEcTarget, [](uint64_t, size_t) { return true; }, ReadFromBuf, OutNativeEC));
  }

  // Writable or non-executable FFS page must be refused.
  {
    BuildArm64ECFfs(FfsBytes, FfsAddr, PosNativeEC);
    uint64_t OutNativeEC = 0;
    CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsHop(FfsAddr, IsEcTarget, [](uint64_t, size_t) { return false; }, ReadFromBuf, OutNativeEC));
  }

  // Misaligned FFS address must be refused.
  {
    BuildArm64ECFfs(FfsBytes, FfsAddr + 4, PosNativeEC);
    uint64_t OutNativeEC = 0;
    CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsHop(
      FfsAddr + 4, IsEcTarget, [](uint64_t, size_t) { return true; },
      [&](uint64_t, uint8_t* Dst, size_t Len) {
        std::memcpy(Dst, FfsBytes, Len);
        return true;
      },
      OutNativeEC));
  }

  // Already-EC target or non-EC jump destination must be refused.
  {
    BuildArm64ECFfs(FfsBytes, FfsAddr, PosNativeEC);
    uint64_t OutNativeEC = 0;
    CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsHop(
      FfsAddr, [](uint64_t) { return true; }, [](uint64_t, size_t) { return true; }, ReadFromBuf, OutNativeEC));
    CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsHop(
      FfsAddr, [](uint64_t) { return false; }, [](uint64_t, size_t) { return true; }, ReadFromBuf, OutNativeEC));
  }
}

TEST_CASE("ReadOnlyIATDevirt - 2-hop x64 ff 25 import thunk -> RO IAT -> .hexpthk FFS collapse") {
  constexpr uint64_t ThunkAddr = 0x0000'0001'8000'8100ULL;
  constexpr uint64_t PosSlotAddr = 0x0000'0001'8002'4080ULL;
  constexpr uint64_t NegSlotAddr = 0x0000'0001'7FFF'9080ULL;
  constexpr uint64_t FfsAddr = 0x0000'0002'0001'0000ULL;
  constexpr uint64_t NativeEC = 0x0000'0002'0005'2000ULL;

  uint8_t ThunkBytes[6] {};
  uint8_t FfsBytes[14] {};
  uint64_t SlotTarget = FfsAddr;
  uint64_t ActiveSlotAddr = PosSlotAddr;

  auto BuildJmpRipRel = [&](uint64_t Thunk, uint64_t Slot) {
    ThunkBytes[0] = 0xFFU;
    ThunkBytes[1] = 0x25U;
    const int32_t Disp32 = static_cast<int32_t>(static_cast<int64_t>(Slot) - static_cast<int64_t>(Thunk + 6ULL));
    std::memcpy(ThunkBytes + 2, &Disp32, sizeof(Disp32));
  };
  BuildArm64ECFfs(FfsBytes, FfsAddr, NativeEC);

  bool ThunkRoExec = true;
  bool FfsRoExec = true;
  bool SlotRoData = true;
  auto IsEc = [&](uint64_t Addr) {
    return Addr == NativeEC;
  };
  auto IsRoExec = [&](uint64_t Addr, size_t Len) {
    if (Addr == ThunkAddr && Len == 6) {
      return ThunkRoExec;
    }
    if (Addr == FfsAddr && Len == 14) {
      return FfsRoExec;
    }
    return false;
  };
  auto IsRoData = [&](uint64_t Addr, size_t Len) {
    return Addr == ActiveSlotAddr && Len == 8 && SlotRoData;
  };
  auto ReadMem = [&](uint64_t Addr, uint8_t* Dst, size_t Len) -> bool {
    if (Addr == ThunkAddr && Len == 6) {
      std::memcpy(Dst, ThunkBytes, 6);
      return true;
    }
    if (Addr == ActiveSlotAddr && Len == 8) {
      std::memcpy(Dst, &SlotTarget, 8);
      return true;
    }
    if (Addr == FfsAddr && Len == 14) {
      std::memcpy(Dst, FfsBytes, 14);
      return true;
    }
    return false;
  };

  // Direct 14B FFS collapses with zero IatThunkAddr / IatSlotAddr.
  {
    FEXCore::Arm64ECFfsCollapseResult Res {};
    CHECK(FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(FfsAddr, IsEc, IsRoExec, IsRoData, ReadMem, Res));
    CHECK(Res.NativeEC == NativeEC);
    CHECK(Res.FfsAddr == FfsAddr);
    CHECK(Res.IatThunkAddr == 0);
    CHECK(Res.IatSlotAddr == 0);
  }

  // Positive and negative displacement x64 `ff 25 <rel32>` -> RO MainIAT -> 14B FFS -> NativeEC.
  for (uint64_t Slot : {PosSlotAddr, NegSlotAddr}) {
    ActiveSlotAddr = Slot;
    BuildJmpRipRel(ThunkAddr, Slot);
    FEXCore::Arm64ECFfsCollapseResult Res {};
    CHECK(FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(ThunkAddr, IsEc, IsRoExec, IsRoData, ReadMem, Res));
    CHECK(Res.NativeEC == NativeEC);
    CHECK(Res.FfsAddr == FfsAddr);
    CHECK(Res.IatThunkAddr == ThunkAddr);
    CHECK(Res.IatSlotAddr == Slot);
  }

  // Negative guards: writable thunk, writable IAT slot, non-`ff 25` opcode, patched FFS, misaligned FFS.
  ActiveSlotAddr = PosSlotAddr;
  BuildJmpRipRel(ThunkAddr, PosSlotAddr);
  FEXCore::Arm64ECFfsCollapseResult Res {};

  ThunkRoExec = false;
  CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(ThunkAddr, IsEc, IsRoExec, IsRoData, ReadMem, Res));
  ThunkRoExec = true;

  SlotRoData = false;
  CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(ThunkAddr, IsEc, IsRoExec, IsRoData, ReadMem, Res));
  SlotRoData = true;

  ThunkBytes[1] = 0x15U; // CALL [rip+disp32], not JMP
  CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(ThunkAddr, IsEc, IsRoExec, IsRoData, ReadMem, Res));
  BuildJmpRipRel(ThunkAddr, PosSlotAddr);

  FfsBytes[0] = 0xE9U; // Hooked FFS
  CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(ThunkAddr, IsEc, IsRoExec, IsRoData, ReadMem, Res));
  BuildArm64ECFfs(FfsBytes, FfsAddr, NativeEC);

  SlotTarget = FfsAddr + 4; // Misaligned FFS
  CHECK_FALSE(FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(ThunkAddr, IsEc, IsRoExec, IsRoData, ReadMem, Res));
}

TEST_CASE("ReadOnlyIATDevirt - Cross-image ARM64EC entry-thunk and hop-chain page tracking") {
  constexpr uint64_t PageMask = ~0xFFFULL;

  SECTION("Entry thunk spanning page boundaries collects NativeEC-4, NativeEC, EntryThunk, and GotSlot") {
    FEXCore::HLE::SyscallHandler::Arm64ECEntryThunkInfo Info {};
    // NativeEC right at page boundary so NativeEC - 4 is on page 0x1000 and NativeEC is on page 0x2000.
    constexpr uint64_t NativeEC = 0x0000'0001'8000'2000ULL;
    // EntryThunk starts at 0x4FE0 with length 0x50 -> straddles 0x4000 and 0x5000.
    constexpr uint64_t EntryThunk = 0x0000'0001'8000'4FE0ULL;
    constexpr uint64_t GotSlot = 0x0000'0001'8009'0128ULL;

    size_t Count = 0;
    REQUIRE(FEXCore::CollectArm64ECEntryThunkPages(NativeEC, EntryThunk, 0x50, GotSlot, Info.TrackedPages, Count));
    Info.TrackedPageCount = static_cast<uint8_t>(Count);
    REQUIRE(Info.TrackedPageCount == 5);

    auto HasPage = [&](uint64_t Addr) {
      const uint64_t P = Addr & PageMask;
      return std::find(Info.TrackedPages.begin(), Info.TrackedPages.begin() + Info.TrackedPageCount, P) !=
             Info.TrackedPages.begin() + Info.TrackedPageCount;
    };
    CHECK(HasPage(NativeEC - 4));
    CHECK(HasPage(NativeEC));
    CHECK(HasPage(EntryThunk));
    CHECK(HasPage(EntryThunk + 0x4F));
    CHECK(HasPage(GotSlot));
  }

  SECTION("2-hop cross-DLL fast leaf chain tracks FFS, wrapper, both IAT slots, intermediate hop, and resolved body") {
    constexpr uint64_t FfsAddr = 0x0000'0001'8001'0000ULL;
    constexpr uint64_t WrapperAddr = 0x0000'0001'8002'0000ULL;
    constexpr uint64_t Iat0 = 0x0000'0001'8003'0010ULL;
    constexpr uint64_t Hop1Addr = 0x0000'0002'0001'0000ULL;
    constexpr uint64_t Iat1 = 0x0000'0002'0005'0020ULL;
    // Resolved body straddles 0x30001000 and 0x30002000.
    constexpr uint64_t ResolvedAddr = 0x0000'0003'0000'1FF0ULL;

    std::array<uint64_t, FEXCore::HLE::SyscallHandler::Arm64ECEntryThunkInfo::MAX_TRACKED_PAGES> Pages {};
    size_t Count = 0;
    const std::array<uint64_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> HopTargets {Hop1Addr, ResolvedAddr};
    const std::array<uint64_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> IatSlots {Iat0, Iat1};
    const std::array<uint8_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> SiteBytes {12, 12};

    REQUIRE(FEXCore::CollectArm64ECFastLeafChainPages(FfsAddr, WrapperAddr, ResolvedAddr, 0x20, 2, HopTargets, IatSlots, SiteBytes, Pages, Count));
    REQUIRE(Count == 7);

    auto HasPage = [&](uint64_t Addr) {
      const uint64_t P = Addr & PageMask;
      return std::find(Pages.begin(), Pages.begin() + Count, P) != Pages.begin() + Count;
    };
    CHECK(HasPage(FfsAddr));
    CHECK(HasPage(WrapperAddr));
    CHECK(HasPage(Iat0));
    CHECK(HasPage(Hop1Addr));
    CHECK(HasPage(Iat1));
    CHECK(HasPage(ResolvedAddr));
    CHECK(HasPage(ResolvedAddr + 0x1F));
  }

  SECTION("3-hop cross-DLL fast leaf chain with __icall_helper_arm64ec fits within MAX_TRACKED_PAGES") {
    constexpr uint64_t FfsAddr = 0x0000'0001'8001'0000ULL;
    constexpr uint64_t WrapperAddr = 0x0000'0001'8002'0000ULL;
    constexpr uint64_t Hop1Addr = 0x0000'0001'8003'0000ULL;
    constexpr uint64_t Iat1 = 0x0000'0001'8004'0010ULL;
    constexpr uint64_t Hop2Addr = 0x0000'0001'8005'0000ULL;
    constexpr uint64_t MainIat = 0x0000'0001'8006'0020ULL;
    constexpr uint64_t HelperAddr = 0x0000'0001'8007'0000ULL;
    constexpr uint64_t CheckSlot = 0x0000'0001'8008'0020ULL;
    constexpr uint64_t TargetFfs = 0x0000'0002'0001'0000ULL;
    constexpr uint64_t ResolvedAddr = 0x0000'0002'0002'0000ULL;

    std::array<uint64_t, FEXCore::HLE::SyscallHandler::Arm64ECEntryThunkInfo::MAX_TRACKED_PAGES> Pages {};
    size_t Count = 0;
    const std::array<uint64_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> HopTargets {Hop1Addr, Hop2Addr, ResolvedAddr};
    const std::array<uint64_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> IatSlots {0, Iat1, MainIat};
    const std::array<uint8_t, FEXCore::ARM64EC_FAST_LEAF_MAX_HOPS> SiteBytes {4, 12, 20};

    REQUIRE(FEXCore::CollectArm64ECFastLeafChainPages(FfsAddr, WrapperAddr, ResolvedAddr, 0x10, 3, HopTargets, IatSlots, SiteBytes, Pages,
                                                      Count, 4096, TargetFfs, HelperAddr, CheckSlot));
    REQUIRE(Count == 10);
  }

  SECTION("Page tracking fails closed on capacity overflow") {
    std::array<uint64_t, 2> SmallPages {};
    size_t Count = 0;
    CHECK(FEXCore::AddArm64ECTrackedPageRange(0x1000, 0x1000, SmallPages, Count));
    CHECK(FEXCore::AddArm64ECTrackedPageRange(0x2000, 0x1000, SmallPages, Count));
    // Duplicate page still succeeds.
    CHECK(FEXCore::AddArm64ECTrackedPageRange(0x1234, 8, SmallPages, Count));
    CHECK(Count == 2);
    // 3rd distinct page exceeds capacity -> fails closed.
    CHECK_FALSE(FEXCore::AddArm64ECTrackedPageRange(0x3000, 0x1000, SmallPages, Count));
  }
}
