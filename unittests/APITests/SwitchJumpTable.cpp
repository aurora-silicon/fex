// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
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

class SwitchSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  bool ExecWritable {false};
  uint64_t TableBase {};
  uint64_t TableSize {};
  bool TableReadOnly {true};
  bool TableSameImageSection {true};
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
    const bool InTable = TableReadOnly && Address >= TableBase && Address + Size <= TableBase + TableSize;
    const bool InCode = !ExecWritable && Address >= ExecBase && Address + Size <= ExecBase + ExecSize;
    if (!InTable && !InCode) {
      return false;
    }
    if (SameImageSection) {
      *SameImageSection = InCode ? true : TableSameImageSection;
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

struct SwitchTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  SwitchSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* TableBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;
  bool Is64Bit {true};
  uint64_t DoneRIP {};
  static constexpr size_t CodeBufSize = 4096 * 4;
  static constexpr size_t TableBufSize = 4096 * 2;
  static constexpr size_t StackBufSize = 4096 * 2;

  explicit SwitchTestEnv(bool Is64Bit_ = true, bool Multiblock = true)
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
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

    auto AllocBuf = [this](size_t Size) -> uint8_t* {
      void* Ptr = Is64Bit ? mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) :
                            MapLow32BitMemory(Size, PROT_READ | PROT_WRITE);
      REQUIRE(Ptr != MAP_FAILED);
      if (!Is64Bit) {
        REQUIRE(reinterpret_cast<uint64_t>(Ptr) + Size <= 0x1'0000'0000ULL);
      }
      return static_cast<uint8_t*>(Ptr);
    };
    CodeBuf = AllocBuf(CodeBufSize);
    TableBuf = AllocBuf(TableBufSize);
    StackBuf = AllocBuf(StackBufSize);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memset(TableBuf, 0, TableBufSize);
    std::memset(StackBuf, 0, StackBufSize);

    // Ensure CodeBuf and TableBuf stay within 32-bit signed RIP-relative displacement of each other in 64-bit mode.
    if (Is64Bit) {
      const int64_t Diff = reinterpret_cast<intptr_t>(TableBuf) - reinterpret_cast<intptr_t>(CodeBuf);
      if (Diff < INT32_MIN + 0x10000 || Diff > INT32_MAX - 0x10000) {
        munmap(TableBuf, TableBufSize);
        // Reserve a single contiguous 6-page region and split into CodeBuf (4 pages) + TableBuf (2 pages).
        munmap(CodeBuf, CodeBufSize);
        auto* Combined =
          static_cast<uint8_t*>(mmap(nullptr, CodeBufSize + TableBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        REQUIRE(Combined != MAP_FAILED);
        CodeBuf = Combined;
        TableBuf = Combined + CodeBufSize;
        CombinedBuf = true;
        std::memset(CodeBuf, 0xCC, CodeBufSize);
        std::memset(TableBuf, 0, TableBufSize);
      }
    }

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = CodeBufSize;
    SyscallHandler.ExecWritable = false;
    SyscallHandler.TableBase = reinterpret_cast<uint64_t>(TableBuf);
    SyscallHandler.TableSize = TableBufSize;
    SyscallHandler.TableReadOnly = true;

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

  ~SwitchTestEnv() {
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
        munmap(CodeBuf, CodeBufSize + TableBufSize);
      }
    } else {
      if (CodeBuf && CodeBuf != MAP_FAILED) {
        munmap(CodeBuf, CodeBufSize);
      }
      if (TableBuf && TableBuf != MAP_FAILED) {
        munmap(TableBuf, TableBufSize);
      }
    }
    if (StackBuf && StackBuf != MAP_FAILED) {
      munmap(StackBuf, StackBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  bool CombinedBuf {false};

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

  void ResetCodeCache() {
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    SyscallHandler.ProtectedPages.clear();
    RegisterDoneSentinel();
  }

  uint64_t CodeAddr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(CodeBuf + Offset);
  }

  uint64_t TableAddr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(TableBuf + Offset);
  }

  void WriteCode(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.begin(), Bytes.size());
  }

  void WriteCodeVec(size_t Offset, const std::vector<uint8_t>& Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.data(), Bytes.size());
  }

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = CodeAddr(Offset);
    Capture.Compile(*CTX, Thread, GuestRIP, MaxInst);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

  bool HasDisasm(std::string_view Needle) const {
    return FindFirstContaining(Capture.Lines, Needle).has_value();
  }

#ifdef VIXL_SIMULATOR
  struct SimResult {
    uint64_t RAX {};
    uint64_t RBX {};
    uint64_t RCX {};
    uint64_t RDX {};
    uint64_t R12 {};
    uint64_t R13 {};
    uint64_t DynamicInstructions {};
  };

  SimResult RunGuest(size_t EntryOffset, uint64_t RAX = 0, uint64_t RCX = 0, uint64_t RDX = 0, uint64_t RBX = 0, uint64_t R12 = 0,
                     uint64_t R13 = 0, uint64_t RSI = 0) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.rip = CodeAddr(EntryOffset);
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = RSI;
    Frame->State.gregs[FEXCore::X86State::REG_R12] = R12;
    Frame->State.gregs[FEXCore::X86State::REG_R13] = R13;

    // Push DoneRIP onto guest stack so guest `ret` terminates simulation cleanly.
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

    // Re-ensure DoneRIP is cached in L1/L2 before running.
    RegisterDoneSentinel();

    vixl::aarch64::Decoder Decoder;
    CountingSimulator Sim(&Decoder);
    Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
    Sim.WriteXRegister(1, 0);
    const auto* DispatchEntry = reinterpret_cast<const vixl::aarch64::Instruction*>(Impl()->Dispatcher->GetBufferBase());
    Sim.RunFrom(DispatchEntry);

    return {
      .RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX],
      .RBX = Frame->State.gregs[FEXCore::X86State::REG_RBX],
      .RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX],
      .RDX = Frame->State.gregs[FEXCore::X86State::REG_RDX],
      .R12 = Frame->State.gregs[FEXCore::X86State::REG_R12],
      .R13 = Frame->State.gregs[FEXCore::X86State::REG_R13],
      .DynamicInstructions = Sim.DynamicInstructions,
    };
  }
#endif
};

// Tiny x86-64 / x86-32 emission helpers for readable test programs.
void EmitU32(std::vector<uint8_t>& Buf, uint32_t Val) {
  const size_t Pos = Buf.size();
  Buf.resize(Pos + 4);
  std::memcpy(Buf.data() + Pos, &Val, 4);
}

void EmitI32(std::vector<uint8_t>& Buf, int32_t Val) {
  EmitU32(Buf, static_cast<uint32_t>(Val));
}

void EmitRel32At(uint8_t* Base, size_t DispOffset, size_t NextInstOffset, size_t TargetOffset) {
  const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(TargetOffset) - static_cast<int64_t>(NextInstOffset));
  std::memcpy(Base + DispOffset, &Rel, 4);
}
} // namespace

TEST_CASE("SwitchJumpTable - Idiom 1 (MSVC x64 / Clang-cl PIC RVA32) discovery, overwrite capture, and VIXL execution") {
  SwitchTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t NumCases = 6;
  constexpr size_t CaseStride = 0x20;
  constexpr size_t CaseBaseOff = 0x100;
  constexpr size_t DefaultOff = 0x240;

  // ImageBase = CodeBuf (RVA offsets relative to CodeBuf).
  // Table at TableBuf + 0x100: 6 uint32_t RVAs pointing to CaseBaseOff + i * CaseStride.
  constexpr size_t TableOff = 0x100;
  const uint64_t ImageBase = Env.CodeAddr(0);
  const int32_t TableRVA = static_cast<int32_t>(Env.TableAddr(TableOff) - ImageBase);
  for (size_t i = 0; i < NumCases; ++i) {
    const uint32_t CaseRVA = static_cast<uint32_t>(CaseBaseOff + i * CaseStride);
    std::memcpy(Env.TableBuf + TableOff + i * 4, &CaseRVA, 4);
    // Case i: mov eax, (0x1000 + i * 17); ret
    std::vector<uint8_t> CaseCode {0xB8};
    EmitU32(CaseCode, static_cast<uint32_t>(0x1000 + i * 17));
    CaseCode.push_back(0xC3);
    Env.WriteCodeVec(CaseBaseOff + i * CaseStride, CaseCode);
  }
  // Default: mov eax, 0xDEAD; ret
  Env.WriteCode(DefaultOff, {0xB8, 0xAD, 0xDE, 0x00, 0x00, 0xC3});

  SECTION("Standard MSVC x64 RVA32 (cmp ecx, 5; ja default; lea rdx, [rip+base]; mov eax, [rdx+rcx*4+rva]; add rax, rdx; jmp rax)") {
    std::vector<uint8_t> Switch;
    // cmp ecx, 5 (83 F9 05)
    Switch.insert(Switch.end(), {0x83, 0xF9, 0x05});
    // ja DefaultOff (0F 87 rel32)
    Switch.insert(Switch.end(), {0x0F, 0x87});
    const size_t JaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJa = Switch.size();
    // lea rdx, [rip + (ImageBase - next_rip)] (48 8D 15 disp32)
    Switch.insert(Switch.end(), {0x48, 0x8D, 0x15});
    const size_t LeaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterLea = Switch.size();
    // mov eax, dword ptr [rdx + rcx*4 + TableRVA] (8B 84 8A disp32)
    Switch.insert(Switch.end(), {0x8B, 0x84, 0x8A});
    EmitI32(Switch, TableRVA);
    // add rax, rdx (48 01 D0)
    Switch.insert(Switch.end(), {0x48, 0x01, 0xD0});
    // jmp rax (FF E0)
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0xE0});

    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff);
    EmitRel32At(Env.CodeBuf, LeaDisp, AfterLea, 0x000);

    const uintptr_t HostCode = Env.CompileAt(0x000);
    REQUIRE(HostCode != 0);

    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t JmpPC = Env.CodeAddr(JmpOff);
    REQUIRE(Decoded->SwitchTables.contains(JmpPC));
    const auto& Table = Decoded->SwitchTables.at(JmpPC);
    CHECK(Table.Count == NumCases);
    CHECK(!Table.IsMemIndirectJmp);
    CHECK(!Table.IndexOverwrittenBeforeJmp);
    CHECK(Table.GuardBaseReg == FEXCore::X86State::REG_INVALID);

    // Table page recorded in CodePages for SMC invalidation without write-protecting non-exec .rodata.
    const uint64_t TablePage = Env.TableAddr(TableOff) & FEXCore::Utils::FEX_PAGE_MASK;
    CHECK(Decoded->CodePages.contains(TablePage));
    CHECK(!Env.SyscallHandler.ProtectedPages.contains(TablePage));

#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("lsr "));
    CHECK(Env.HasDisasm("adr "));
    CHECK(Env.HasDisasm("br "));
#endif

#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < NumCases; ++i) {
      const auto Res = Env.RunGuest(0x000, /*RAX=*/0, /*RCX=*/i, /*RDX=*/0, /*RBX=*/0x1122334455667788ULL,
                                    /*R12=*/0xAAAABBBBCCCCDDDDULL, /*R13=*/0x123456789ABCDEF0ULL);
      CHECK(Res.RAX == 0x1000 + i * 17);
      CHECK(Res.RBX == 0x1122334455667788ULL);
      CHECK(Res.R12 == 0xAAAABBBBCCCCDDDDULL);
      CHECK(Res.R13 == 0x123456789ABCDEF0ULL);
    }
    // Out-of-range indices hit default via ja.
    for (uint64_t Bad : {6ULL, 7ULL, 64ULL, 0xFFFF'FFFFULL}) {
      const auto Res = Env.RunGuest(0x000, 0, Bad);
      CHECK(Res.RAX == 0xDEAD);
    }
#endif
  }

  SECTION("IndexReg == TargetReg overwritten by table load (mov eax, [rdx+rax*4+rva]; add rax, rdx; jmp rax)") {
    Env.ResetCodeCache();
    std::vector<uint8_t> Switch;
    // cmp eax, 5 (83 F8 05)
    Switch.insert(Switch.end(), {0x83, 0xF8, 0x05});
    // ja DefaultOff (0F 87 rel32)
    Switch.insert(Switch.end(), {0x0F, 0x87});
    const size_t JaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJa = Switch.size();
    // lea rdx, [rip + (ImageBase - next_rip)]
    Switch.insert(Switch.end(), {0x48, 0x8D, 0x15});
    const size_t LeaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterLea = Switch.size();
    // mov eax, dword ptr [rdx + rax*4 + TableRVA] (8B 84 82 disp32) — overwrites RAX!
    Switch.insert(Switch.end(), {0x8B, 0x84, 0x82});
    EmitI32(Switch, TableRVA);
    // lea rax, [rdx + rax] (48 8D 04 02)
    Switch.insert(Switch.end(), {0x48, 0x8D, 0x04, 0x02});
    // jmp rax (FF E0)
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0xE0});

    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff);
    EmitRel32At(Env.CodeBuf, LeaDisp, AfterLea, 0x000);

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t JmpPC = Env.CodeAddr(JmpOff);
    REQUIRE(Decoded->SwitchTables.contains(JmpPC));
    CHECK(Decoded->SwitchTables.at(JmpPC).IndexOverwrittenBeforeJmp);

#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < NumCases; ++i) {
      CHECK(Env.RunGuest(0x000, /*RAX=*/i).RAX == 0x1000 + i * 17);
    }
    CHECK(Env.RunGuest(0x000, /*RAX=*/9).RAX == 0xDEAD);
#endif
  }
}

TEST_CASE("SwitchJumpTable - Idiom 2a (memory-indirect jmp) and Idiom 2b (mov + jmp reg) direct pointer tables") {
  SwitchTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t NumCases = 4;
  constexpr size_t CaseBaseOff = 0x100;
  constexpr size_t CaseStride = 0x20;
  constexpr size_t DefaultOff = 0x240;
  constexpr size_t TableOff = 0x100;

  for (size_t i = 0; i < NumCases; ++i) {
    const uint64_t Target = Env.CodeAddr(CaseBaseOff + i * CaseStride);
    std::memcpy(Env.TableBuf + TableOff + i * 8, &Target, 8);
    // mov eax, 0x200 + i * 11; ret
    std::vector<uint8_t> CaseCode {0xB8};
    EmitU32(CaseCode, static_cast<uint32_t>(0x200 + i * 11));
    CaseCode.push_back(0xC3);
    Env.WriteCodeVec(CaseBaseOff + i * CaseStride, CaseCode);
  }
  Env.WriteCode(DefaultOff, {0xB8, 0xFF, 0x00, 0x00, 0x00, 0xC3});

  SECTION("Idiom 2a with `jae` bound and `and` mask variant") {
    std::vector<uint8_t> Switch;
    // cmp eax, 4 (83 F8 04)
    Switch.insert(Switch.end(), {0x83, 0xF8, 0x04});
    // jae DefaultOff (0F 83 rel32)
    Switch.insert(Switch.end(), {0x0F, 0x83});
    const size_t JaeDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJae = Switch.size();
    // lea rdx, [rip + TableAddr] (48 8D 15 disp32)
    Switch.insert(Switch.end(), {0x48, 0x8D, 0x15});
    const size_t LeaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterLea = Switch.size();
    // jmp qword ptr [rdx + rax*8] (FF 24 C2)
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0x24, 0xC2});

    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JaeDisp, AfterJae, DefaultOff);
    const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(Env.TableAddr(TableOff)) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
    std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->SwitchTables.contains(Env.CodeAddr(JmpOff)));
    CHECK(Decoded->SwitchTables.at(Env.CodeAddr(JmpOff)).IsMemIndirectJmp);
    CHECK(Decoded->SwitchTables.at(Env.CodeAddr(JmpOff)).Count == NumCases);

#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < NumCases; ++i) {
      CHECK(Env.RunGuest(0x000, /*RAX=*/i).RAX == 0x200 + i * 11);
    }
    CHECK(Env.RunGuest(0x000, /*RAX=*/4).RAX == 0xFF);
    CHECK(Env.RunGuest(0x000, /*RAX=*/42).RAX == 0xFF);
#endif

    // Power-of-2 mask variant (and eax, 3; lea rdx, [rip+table]; jmp [rdx+rax*8]) without cmp/jcc!
    Env.ResetCodeCache();
    std::vector<uint8_t> Masked;
    // and eax, 3 (83 E0 03)
    Masked.insert(Masked.end(), {0x83, 0xE0, 0x03});
    // lea rdx, [rip + TableAddr]
    Masked.insert(Masked.end(), {0x48, 0x8D, 0x15});
    const size_t MLeaDisp = Masked.size();
    EmitI32(Masked, 0);
    const size_t MAfterLea = Masked.size();
    // jmp qword ptr [rdx + rax*8]
    const size_t MJmpOff = Masked.size();
    Masked.insert(Masked.end(), {0xFF, 0x24, 0xC2});

    Env.WriteCodeVec(0x000, Masked);
    const int32_t MLeaRel = static_cast<int32_t>(static_cast<int64_t>(Env.TableAddr(TableOff)) - static_cast<int64_t>(Env.CodeAddr(MAfterLea)));
    std::memcpy(Env.CodeBuf + MLeaDisp, &MLeaRel, 4);

    REQUIRE(Env.CompileAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(MJmpOff)));
#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < 12; ++i) {
      CHECK(Env.RunGuest(0x000, /*RAX=*/i).RAX == 0x200 + (i & 3) * 11);
    }
#endif
  }

  SECTION("Idiom 2b (mov rcx, [rdx+rax*8]; jmp rcx) with `jbe` polarity") {
    Env.ResetCodeCache();
    std::vector<uint8_t> Switch;
    // cmp eax, 3 (83 F8 03)
    Switch.insert(Switch.end(), {0x83, 0xF8, 0x03});
    // jbe InRange (76 rel8)
    Switch.insert(Switch.end(), {0x76, 0x00});
    const size_t JbeDisp = Switch.size() - 1;
    const size_t AfterJbe = Switch.size();
    // jmp DefaultOff (E9 rel32)
    Switch.insert(Switch.end(), {0xE9});
    const size_t JmpDefDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJmpDef = Switch.size();
    // InRange:
    const size_t InRangeOff = Switch.size();
    // lea rdx, [rip + TableAddr]
    Switch.insert(Switch.end(), {0x48, 0x8D, 0x15});
    const size_t LeaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterLea = Switch.size();
    // mov rcx, qword ptr [rdx + rax*8] (48 8B 0C C2)
    Switch.insert(Switch.end(), {0x48, 0x8B, 0x0C, 0xC2});
    // jmp rcx (FF E1)
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0xE1});

    Switch[JbeDisp] = static_cast<uint8_t>(InRangeOff - AfterJbe);
    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JmpDefDisp, AfterJmpDef, DefaultOff);
    const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(Env.TableAddr(TableOff)) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
    std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->SwitchTables.contains(Env.CodeAddr(JmpOff)));
    CHECK(!Decoded->SwitchTables.at(Env.CodeAddr(JmpOff)).IsMemIndirectJmp);
    CHECK(Decoded->SwitchTables.at(Env.CodeAddr(JmpOff)).Count == NumCases);

#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < NumCases; ++i) {
      CHECK(Env.RunGuest(0x000, /*RAX=*/i).RAX == 0x200 + i * 11);
    }
    CHECK(Env.RunGuest(0x000, /*RAX=*/4).RAX == 0xFF);
#endif
  }
}

TEST_CASE("SwitchJumpTable - Idiom 3 (GCC/Clang PIC signed 32-bit), hoisted base, padding slots, and hoisted-base mismatch fallback") {
  SwitchTestEnv Env(/*Is64Bit=*/true);

  // 5 cases (non-power-of-2: Pow2 = 8 -> slots 5, 6, 7 are padding -> FallbackBlock!).
  constexpr size_t NumCases = 5;
  constexpr size_t CaseBaseOff = 0x100;
  constexpr size_t CaseStride = 0x20;
  constexpr size_t AltCaseOff = 0x280;
  constexpr size_t DefaultOff = 0x2C0;
  constexpr size_t TableOff = 0x100;
  constexpr size_t AltTableOff = 0x200;

  const uint64_t TableBaseAddr = Env.TableAddr(TableOff);
  const uint64_t AltTableBaseAddr = Env.TableAddr(AltTableOff);

  for (size_t i = 0; i < NumCases; ++i) {
    const int32_t Delta =
      static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(CaseBaseOff + i * CaseStride)) - static_cast<int64_t>(TableBaseAddr));
    std::memcpy(Env.TableBuf + TableOff + i * 4, &Delta, 4);
    // Case i: mov eax, 0x300 + i * 13; ret (also leaves RDX intact to check architectural RDX!)
    std::vector<uint8_t> CaseCode {0xB8};
    EmitU32(CaseCode, static_cast<uint32_t>(0x300 + i * 13));
    CaseCode.push_back(0xC3);
    Env.WriteCodeVec(CaseBaseOff + i * CaseStride, CaseCode);

    // Alternate table entries all point to AltCaseOff (returns 0xCAFE).
    const int32_t AltDelta = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(AltCaseOff)) - static_cast<int64_t>(AltTableBaseAddr));
    std::memcpy(Env.TableBuf + AltTableOff + i * 4, &AltDelta, 4);
  }
  // Put a valid fallback target at slot 5 & 6 of TableBuf so if we enter the switch block directly
  // bypassing `cmp`, FallbackBlock jumps cleanly to DefaultOff!
  for (size_t i = NumCases; i < 8; ++i) {
    const int32_t DefDelta = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(DefaultOff)) - static_cast<int64_t>(TableBaseAddr));
    std::memcpy(Env.TableBuf + TableOff + i * 4, &DefDelta, 4);
  }
  Env.WriteCode(AltCaseOff, {0xB8, 0xFE, 0xCA, 0x00, 0x00, 0xC3});
  Env.WriteCode(DefaultOff, {0xB8, 0xEE, 0x00, 0x00, 0x00, 0xC3});

  // Preheader at 0x000:
  //   test rbx, rbx        (if rbx != 0, skip preheader lea so caller's custom RDX reaches switch!)
  //   jnz SwitchHeader
  //   lea rdx, [rip + TableOff]
  // SwitchHeader:
  //   cmp ecx, 4
  //   ja DefaultOff
  // SwitchBody:
  //   movsxd rax, dword ptr [rdx + rcx*4]
  //   add rdx, rax         (overwrites hoisted GuardBaseReg RDX!)
  //   jmp rdx
  std::vector<uint8_t> Prog;
  // test rbx, rbx (48 85 DB)
  Prog.insert(Prog.end(), {0x48, 0x85, 0xDB});
  // jnz SwitchHeader (75 rel8)
  Prog.insert(Prog.end(), {0x75, 0x00});
  const size_t JnzDisp = Prog.size() - 1;
  const size_t AfterJnz = Prog.size();
  // lea rdx, [rip + TableBaseAddr] (48 8D 15 disp32)
  Prog.insert(Prog.end(), {0x48, 0x8D, 0x15});
  const size_t LeaDisp = Prog.size();
  EmitI32(Prog, 0);
  const size_t AfterLea = Prog.size();
  // SwitchHeader:
  const size_t SwitchHeaderOff = Prog.size();
  // cmp rbx, 2 -> if rbx == 2, skip bounds check directly to SwitchBody to test padding slots (idx = 5, 6, 7)!
  // cmp ebx, 2 (83 FB 02); je SwitchBody (74 rel8)
  Prog.insert(Prog.end(), {0x83, 0xFB, 0x02, 0x74, 0x00});
  const size_t JeSkipDisp = Prog.size() - 1;
  const size_t AfterJeSkip = Prog.size();
  // cmp ecx, 4 (83 F9 04)
  Prog.insert(Prog.end(), {0x83, 0xF9, 0x04});
  // ja DefaultOff (0F 87 rel32)
  Prog.insert(Prog.end(), {0x0F, 0x87});
  const size_t JaDisp = Prog.size();
  EmitI32(Prog, 0);
  const size_t AfterJa = Prog.size();
  // SwitchBody:
  const size_t SwitchBodyOff = Prog.size();
  // movsxd rax, dword ptr [rdx + rcx*4] (48 63 04 8A)
  Prog.insert(Prog.end(), {0x48, 0x63, 0x04, 0x8A});
  // add rdx, rax (48 01 C2) — overwrites hoisted GuardBaseReg RDX!
  Prog.insert(Prog.end(), {0x48, 0x01, 0xC2});
  // jmp rdx (FF E2)
  const size_t JmpOff = Prog.size();
  Prog.insert(Prog.end(), {0xFF, 0xE2});

  Prog[JnzDisp] = static_cast<uint8_t>(SwitchHeaderOff - AfterJnz);
  Prog[JeSkipDisp] = static_cast<uint8_t>(SwitchBodyOff - AfterJeSkip);
  Env.WriteCodeVec(0x000, Prog);
  EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff);
  const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(TableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
  std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);

  REQUIRE(Env.CompileAt(0x000) != 0);
  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  const uint64_t JmpPC = Env.CodeAddr(JmpOff);
  REQUIRE(Decoded->SwitchTables.contains(JmpPC));
  const auto& Table = Decoded->SwitchTables.at(JmpPC);
  CHECK(Table.Count == NumCases);
  CHECK(Table.GuardBaseReg == FEXCore::X86State::REG_RDX);
  CHECK(Table.BaseOverwrittenBeforeJmp);

#ifdef VIXL_SIMULATOR
  // 1. Normal path (rbx == 0): hoisted lea sets RDX = TableBaseAddr.
  for (uint64_t i = 0; i < NumCases; ++i) {
    const auto Res = Env.RunGuest(0x000, /*RAX=*/0, /*RCX=*/i, /*RDX=*/0, /*RBX=*/0);
    CHECK(Res.RAX == 0x300 + i * 13);
    // Verify architectural RDX holds the exact case target RIP after `add rdx, rax`!
    CHECK(Res.RDX == Env.CodeAddr(CaseBaseOff + i * CaseStride));
  }
  // 2. Normal out-of-range (rbx == 0, rcx == 5): hits DefaultOff via ja.
  CHECK(Env.RunGuest(0x000, 0, 5, 0, 0).RAX == 0xEE);

  // 3. Padding slots (idx = 5, 6, 7 with rbx == 2 bypassing `cmp/ja` directly into SwitchBody):
  //    SwitchJump trampoline slots [5..7] MUST jump to FallbackBlock -> ExitFunction(RDX) -> DefaultOff!
  for (uint64_t PadIdx : {5ULL, 6ULL, 7ULL}) {
    const auto Res = Env.RunGuest(0x000, 0, PadIdx, /*RDX=*/TableBaseAddr, /*RBX=*/2);
    CHECK(Res.RAX == 0xEE);
  }

  // 4. Hoisted-base mismatch (rbx == 1 skips preheader lea, passes RDX = AltTableBaseAddr):
  //    SwitchJump detects RDX != ExpectedBase, takes FallbackBlock -> ExitFunction(RDX) -> AltCaseOff (0xCAFE)!
  for (uint64_t i = 0; i < NumCases; ++i) {
    const auto Res = Env.RunGuest(0x000, 0, i, /*RDX=*/AltTableBaseAddr, /*RBX=*/1);
    CHECK(Res.RAX == 0xCAFE);
  }
#endif
}

TEST_CASE("SwitchJumpTable - select two targets by a single index bit without clobbering flags") {
  for (bool Is64Bit : {false, true}) {
    for (unsigned Bit : {0U, 1U, 2U}) {
      for (bool Mismatch : {false, true}) {
        CAPTURE(Is64Bit, Bit, Mismatch);
        SwitchTestEnv Env(Is64Bit);
        constexpr size_t NumCases = 8;
        constexpr size_t Default = 0x180;
        const auto Select = [&](size_t i) {
          return ((i >> Bit) & 1) ^ (Mismatch && i == NumCases - 1);
        };
        for (size_t i = 0; i < NumCases; ++i) {
          const uint64_t Target = Env.CodeAddr(0x100 + Select(i) * 0x20);
          const size_t Stride = Is64Bit ? 8 : 4;
          std::memcpy(Env.TableBuf + i * Stride, &Target, Stride);
        }
        // MOV preserves the carry from CMP, so the return value checks both the target and CF.
        Env.WriteCode(0x100, {0xB8, 10, 0, 0, 0, 0x83, 0xD0, 0, 0xC3}); // mov eax, 10; adc eax, 0; ret
        Env.WriteCode(0x120, {0xB8, 20, 0, 0, 0, 0x83, 0xD0, 0, 0xC3});
        Env.WriteCode(Default, {0xB8, 30, 0, 0, 0, 0xC3});

        std::vector<uint8_t> Code {0x83, 0xF8, NumCases - 1, 0x0F, 0x87}; // cmp eax, 7; ja default
        EmitI32(Code, 0);
        if (Is64Bit) {
          Code.insert(Code.end(), {0x48, 0x8D, 0x15}); // lea rdx, [rip + table]
          EmitI32(Code, static_cast<int32_t>(Env.TableAddr(0) - Env.CodeAddr(Code.size() + 4)));
        }
        const size_t Jump = Code.size();
        if (Is64Bit) {
          Code.insert(Code.end(), {0xFF, 0x24, 0xC2}); // jmp [rdx + rax*8]
        } else {
          Code.insert(Code.end(), {0xFF, 0x24, 0x85}); // jmp [table + eax*4]
          EmitU32(Code, static_cast<uint32_t>(Env.TableAddr(0)));
        }
        Env.WriteCodeVec(0, Code);
        EmitRel32At(Env.CodeBuf, 5, 9, Default);
        REQUIRE(Env.CompileAt(0) != 0);
        REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(Jump)));
#ifdef VIXL_DISASSEMBLER
        if (!Mismatch) {
          const auto& Lines = Env.Capture.Lines;
          const auto SelectBit = FindFirstContaining(Lines, fextl::fmt::format("tbz w4, #{},", Bit));
          REQUIRE(SelectBit.has_value());
          REQUIRE(*SelectBit >= 2);
          CHECK(Lines[*SelectBit - 2].starts_with(Is64Bit ? "lsr x0, x4, #3" : "lsr w0, w4, #3"));
          CHECK(Lines[*SelectBit - 1].starts_with(Is64Bit ? "cbnz x0," : "cbnz w0,"));
        }
#endif
#ifdef VIXL_SIMULATOR
        for (size_t i = 0; i < NumCases; ++i) {
          CAPTURE(i);
          CHECK(Env.RunGuest(0, i).RAX == 10 + 10 * Select(i) + (i < NumCases - 1));
        }
        CHECK(Env.RunGuest(0, NumCases).RAX == 30);
        CHECK(Env.RunGuest(0, UINT32_MAX).RAX == 30);
#endif
      }
    }
  }
}

TEST_CASE("SwitchJumpTable - preserves guest EFLAGS across SwitchJump") {
  SwitchTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t NumCases = 4;
  constexpr size_t CaseBaseOff = 0x100;
  constexpr size_t CaseStride = 0x20;
  constexpr size_t DefaultOff = 0x240;
  constexpr size_t TableOff = 0x100;

  for (size_t i = 0; i < NumCases; ++i) {
    const uint64_t Target = Env.CodeAddr(CaseBaseOff + i * CaseStride);
    std::memcpy(Env.TableBuf + TableOff + i * 8, &Target, 8);
    // Each case captures (ZF<<0 | CF<<1 | SF<<2 | OF<<3) into EAX and returns.
    // setz al (0F 94 C0); setc bl (0F 92 C3); sets cl (0F 98 C1); seto dl (0F 90 C2)
    // movzx eax, al; shl bl,1; or al,bl; shl cl,2; or al,cl; shl dl,3; or al,dl; ret
    Env.WriteCode(CaseBaseOff + i * CaseStride, {
                                                  0x0F, 0x94, 0xC0, // setz al
                                                  0x0F, 0x92, 0xC3, // setc bl
                                                  0x0F, 0x98, 0xC1, // sets cl
                                                  0x0F, 0x90, 0xC2, // seto dl
                                                  0x0F, 0xB6, 0xC0, // movzx eax, al
                                                  0xD0, 0xE3,       // shl bl, 1
                                                  0x08, 0xD8,       // or al, bl
                                                  0xC0, 0xE1, 0x02, // shl cl, 2
                                                  0x08, 0xC8,       // or al, cl
                                                  0xC0, 0xE2, 0x03, // shl dl, 3
                                                  0x08, 0xD0,       // or al, dl
                                                  0xC3,             // ret
                                                });
  }
  Env.WriteCode(DefaultOff, {0xB8, 0xFF, 0x00, 0x00, 0x00, 0xC3});

  // Switch entry at 0x000:
  //   cmp eax, 3; ja DefaultOff
  //   lea rdx, [rip + TableOff]
  //   add r12d, r13d        <-- sets ZF/CF/SF/OF right before SwitchJump!
  //   jmp qword ptr [rdx + rax*8]
  std::vector<uint8_t> Switch;
  Switch.insert(Switch.end(), {0x83, 0xF8, 0x03}); // cmp eax, 3
  Switch.insert(Switch.end(), {0x0F, 0x87});
  const size_t JaDisp = Switch.size();
  EmitI32(Switch, 0);
  const size_t AfterJa = Switch.size();
  Switch.insert(Switch.end(), {0x48, 0x8D, 0x15}); // lea rdx, [rip + table]
  const size_t LeaDisp = Switch.size();
  EmitI32(Switch, 0);
  const size_t AfterLea = Switch.size();
  Switch.insert(Switch.end(), {0x45, 0x01, 0xEC}); // add r12d, r13d (sets flags!)
  const size_t JmpOff = Switch.size();
  Switch.insert(Switch.end(), {0xFF, 0x24, 0xC2}); // jmp qword ptr [rdx + rax*8]

  Env.WriteCodeVec(0x000, Switch);
  EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff);
  const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(Env.TableAddr(TableOff)) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
  std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);

  REQUIRE(Env.CompileAt(0x000) != 0);
  REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(JmpOff)));

#ifdef VIXL_SIMULATOR
  // Test 4 distinct flag combinations across all 4 switch cases:
  struct FlagVec {
    uint32_t A, B, ExpectedMask;
  };
  const std::array<FlagVec, 4> Vectors {{
    {0x00000000U, 0x00000000U, 0x1}, // ZF=1
    {0xFFFFFFFFU, 0x00000001U, 0x3}, // ZF=1, CF=1
    {0x7FFFFFFFU, 0x00000001U, 0xC}, // SF=1, OF=1
    {0x80000000U, 0x80000000U, 0xB}, // ZF=1, CF=1, OF=1
  }};
  for (uint64_t CaseIdx = 0; CaseIdx < NumCases; ++CaseIdx) {
    for (const auto& V : Vectors) {
      const auto Res = Env.RunGuest(0x000, /*RAX=*/CaseIdx, 0, 0, 0, /*R12=*/V.A, /*R13=*/V.B);
      CHECK(Res.RAX == V.ExpectedMask);
    }
  }
#endif
}

TEST_CASE("SwitchJumpTable - 32-bit guest mode (direct pointer table and PIC call+0/pop)") {
  SwitchTestEnv Env(/*Is64Bit=*/false);

  constexpr size_t NumCases = 4;
  constexpr size_t CaseBaseOff = 0x100;
  constexpr size_t CaseStride = 0x20;
  constexpr size_t DefaultOff = 0x240;
  constexpr size_t TableOff = 0x100;

  for (size_t i = 0; i < NumCases; ++i) {
    std::vector<uint8_t> CaseCode {0xB8};
    EmitU32(CaseCode, static_cast<uint32_t>(0x400 + i * 7));
    CaseCode.push_back(0xC3);
    Env.WriteCodeVec(CaseBaseOff + i * CaseStride, CaseCode);
  }
  Env.WriteCode(DefaultOff, {0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3});

  SECTION("32-bit direct pointer table: cmp eax, 3; ja default; jmp dword ptr [disp32 + eax*4]") {
    for (size_t i = 0; i < NumCases; ++i) {
      const uint32_t Target32 = static_cast<uint32_t>(Env.CodeAddr(CaseBaseOff + i * CaseStride));
      std::memcpy(Env.TableBuf + TableOff + i * 4, &Target32, 4);
    }
    std::vector<uint8_t> Switch;
    Switch.insert(Switch.end(), {0x83, 0xF8, 0x03}); // cmp eax, 3
    Switch.insert(Switch.end(), {0x0F, 0x87});
    const size_t JaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJa = Switch.size();
    // jmp dword ptr [TableAddr32 + eax*4] (FF 24 85 disp32)
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0x24, 0x85});
    EmitU32(Switch, static_cast<uint32_t>(Env.TableAddr(TableOff)));

    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff);

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->SwitchTables.contains(Env.CodeAddr(JmpOff)));
    CHECK(Decoded->SwitchTables.at(Env.CodeAddr(JmpOff)).IndexSize == FEXCore::IR::OpSize::i32Bit);

#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("lsr w0, w4, #2"));
    CHECK_FALSE(Env.HasDisasm("br x0"));
#endif

#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < NumCases; ++i) {
      CHECK(Env.RunGuest(0x000, /*EAX=*/i).RAX == 0x400 + i * 7);
    }
    CHECK(Env.RunGuest(0x000, /*EAX=*/4).RAX == 0x99);
#endif
  }

  SECTION("32-bit 5-case direct pointer table uses uxtw #2 trampoline") {
    Env.ResetCodeCache();
    constexpr size_t NumCases5 = 5;
    constexpr size_t DefaultOff5 = 0x260;
    for (size_t i = 0; i < NumCases5; ++i) {
      std::vector<uint8_t> CaseCode {0xB8};
      EmitU32(CaseCode, static_cast<uint32_t>(0x500 + i * 11));
      CaseCode.push_back(0xC3);
      Env.WriteCodeVec(CaseBaseOff + i * CaseStride, CaseCode);
      const uint32_t Target32 = static_cast<uint32_t>(Env.CodeAddr(CaseBaseOff + i * CaseStride));
      std::memcpy(Env.TableBuf + TableOff + i * 4, &Target32, 4);
    }
    Env.WriteCode(DefaultOff5, {0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3});

    std::vector<uint8_t> Switch;
    Switch.insert(Switch.end(), {0x83, 0xF8, 0x04}); // cmp eax, 4
    Switch.insert(Switch.end(), {0x0F, 0x87});
    const size_t JaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJa = Switch.size();
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0x24, 0x85});
    EmitU32(Switch, static_cast<uint32_t>(Env.TableAddr(TableOff)));

    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff5);

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->SwitchTables.contains(Env.CodeAddr(JmpOff)));
    CHECK(Decoded->SwitchTables.at(Env.CodeAddr(JmpOff)).IndexSize == FEXCore::IR::OpSize::i32Bit);

#ifdef VIXL_DISASSEMBLER
    CHECK(Env.HasDisasm("uxtw #2"));
#endif

#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < NumCases5; ++i) {
      CHECK(Env.RunGuest(0x000, /*EAX=*/i).RAX == 0x500 + i * 11);
    }
    CHECK(Env.RunGuest(0x000, /*EAX=*/5).RAX == 0x99);
#endif
  }

  SECTION("32-bit PIC call +0; pop ebx; add ebx, off; mov eax, [ebx + ecx*4]; add eax, ebx; jmp eax") {
    Env.ResetCodeCache();
    const uint32_t TableAddr32 = static_cast<uint32_t>(Env.TableAddr(TableOff));
    for (size_t i = 0; i < NumCases; ++i) {
      const int32_t Delta = static_cast<int32_t>(static_cast<uint32_t>(Env.CodeAddr(CaseBaseOff + i * CaseStride)) - TableAddr32);
      std::memcpy(Env.TableBuf + TableOff + i * 4, &Delta, 4);
    }

    std::vector<uint8_t> Switch;
    // cmp ecx, 3 (83 F9 03); ja DefaultOff (0F 87 rel32)
    Switch.insert(Switch.end(), {0x83, 0xF9, 0x03, 0x0F, 0x87});
    const size_t JaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJa = Switch.size();
    // call +0 (E8 00 00 00 00)
    Switch.insert(Switch.end(), {0xE8, 0x00, 0x00, 0x00, 0x00});
    const size_t PopOff = Switch.size();
    // pop ebx (5B)
    Switch.push_back(0x5B);
    // add ebx, imm32 (81 C3 imm32) -> ebx = TableAddr32
    Switch.insert(Switch.end(), {0x81, 0xC3});
    const uint32_t PicDelta = TableAddr32 - static_cast<uint32_t>(Env.CodeAddr(PopOff));
    EmitU32(Switch, PicDelta);
    // mov eax, dword ptr [ebx + ecx*4] (8B 04 8B)
    Switch.insert(Switch.end(), {0x8B, 0x04, 0x8B});
    // add eax, ebx (01 D8)
    Switch.insert(Switch.end(), {0x01, 0xD8});
    // jmp eax (FF E0)
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0xE0});

    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff);

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded->SwitchTables.contains(Env.CodeAddr(JmpOff)));
    CHECK(Decoded->SwitchTables.at(Env.CodeAddr(JmpOff)).IndexSize == FEXCore::IR::OpSize::i32Bit);

#ifdef VIXL_SIMULATOR
    for (uint64_t i = 0; i < NumCases; ++i) {
      CHECK(Env.RunGuest(0x000, /*EAX=*/0, /*ECX=*/i).RAX == 0x400 + i * 7);
    }
    CHECK(Env.RunGuest(0x000, /*EAX=*/0, /*ECX=*/5).RAX == 0x99);
#endif
  }
}

TEST_CASE("SwitchJumpTable - negative safety checks and SMC invalidation") {
  SwitchTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t CaseBaseOff = 0x1000; // Place cases on page 1 for cross-page SMC invalidation test!
  constexpr size_t DefaultOff = 0x200;
  constexpr size_t TableOff = 0x100;

  auto BuildIdiom2a = [&](uint8_t CmpMax, size_t NumEntries, uint64_t OverrideTarget = 0, bool ModifyIndex = false) -> size_t {
    Env.ResetCodeCache();
    for (size_t i = 0; i < NumEntries; ++i) {
      const uint64_t Target = OverrideTarget && i == 1 ? OverrideTarget : Env.CodeAddr(CaseBaseOff + i * 0x10);
      std::memcpy(Env.TableBuf + TableOff + i * 8, &Target, 8);
      if (CaseBaseOff + i * 0x10 + 6 < SwitchTestEnv::CodeBufSize) {
        Env.WriteCode(CaseBaseOff + i * 0x10, {0xB8, static_cast<uint8_t>(i), 0x00, 0x00, 0x00, 0xC3});
      }
    }
    Env.WriteCode(DefaultOff, {0xB8, 0xEE, 0x00, 0x00, 0x00, 0xC3});

    std::vector<uint8_t> Switch;
    Switch.insert(Switch.end(), {0x83, 0xF8, CmpMax}); // cmp eax, CmpMax
    Switch.insert(Switch.end(), {0x0F, 0x87});
    const size_t JaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterJa = Switch.size();
    if (ModifyIndex) {
      Switch.insert(Switch.end(), {0xFF, 0xC0}); // inc eax (invalidates cmp bound!)
    }
    Switch.insert(Switch.end(), {0x48, 0x8D, 0x15}); // lea rdx, [rip + table]
    const size_t LeaDisp = Switch.size();
    EmitI32(Switch, 0);
    const size_t AfterLea = Switch.size();
    const size_t JmpOff = Switch.size();
    Switch.insert(Switch.end(), {0xFF, 0x24, 0xC2}); // jmp qword ptr [rdx + rax*8]

    Env.WriteCodeVec(0x000, Switch);
    EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, DefaultOff);
    const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(Env.TableAddr(TableOff)) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
    std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);
    return JmpOff;
  };

  // 1. Writable jump table MUST be rejected.
  Env.SyscallHandler.TableReadOnly = false;
  BuildIdiom2a(/*CmpMax=*/3, /*NumEntries=*/4);
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.empty());
  Env.SyscallHandler.TableReadOnly = true;

  // 2. Count < 3 (CmpMax == 1 -> Count == 2) MUST be rejected.
  BuildIdiom2a(/*CmpMax=*/1, /*NumEntries=*/2);
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.empty());

  // 3. Count > 64 (CmpMax == 64 -> Count == 65) MUST be rejected.
  BuildIdiom2a(/*CmpMax=*/64, /*NumEntries=*/65);
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.empty());

  // 4. Out-of-range / non-executable case target MUST be rejected.
  BuildIdiom2a(/*CmpMax=*/3, /*NumEntries=*/4, /*OverrideTarget=*/0x12345678ULL);
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.empty());

  // 5. Index modified between `cmp` and `jmp` MUST be rejected.
  BuildIdiom2a(/*CmpMax=*/3, /*NumEntries=*/4, /*OverrideTarget=*/0, /*ModifyIndex=*/true);
  REQUIRE(Env.CompileAt(0x000) != 0);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.empty());

  // 6. SMC invalidation: invalidating EITHER a case page OR the jump-table page invalidates the multiblock!
  const size_t JmpOff = BuildIdiom2a(/*CmpMax=*/3, /*NumEntries=*/4);
  const uintptr_t HostCode = Env.CompileAt(0x000);
  REQUIRE(HostCode != 0);
  REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(JmpOff)));

  const uint64_t EntryPC = Env.CodeAddr(0x000);
  const uint64_t CasePage = Env.CodeAddr(CaseBaseOff) & FEXCore::Utils::FEX_PAGE_MASK;
  const uint64_t TablePage = Env.TableAddr(TableOff) & FEXCore::Utils::FEX_PAGE_MASK;
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, EntryPC) == HostCode);
  {
    auto Lock = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
    Env.Thread->LookupCache->Shared->InvalidateRange(CasePage, FEXCore::Utils::FEX_PAGE_SIZE);
    Env.Thread->LookupCache->InvalidateCacheRange(CasePage, FEXCore::Utils::FEX_PAGE_SIZE);
  }
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, EntryPC) == 0);

  // Recompile and verify invalidating TablePage also invalidates the multiblock!
  const uintptr_t HostCode2 = Env.CompileAt(0x000);
  REQUIRE(HostCode2 != 0);
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, EntryPC) == HostCode2);
  {
    auto Lock = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
    Env.Thread->LookupCache->Shared->InvalidateRange(TablePage, FEXCore::Utils::FEX_PAGE_SIZE);
    Env.Thread->LookupCache->InvalidateCacheRange(TablePage, FEXCore::Utils::FEX_PAGE_SIZE);
  }
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, EntryPC) == 0);
}

TEST_CASE("SwitchJumpTable - GCC -O2 hoisted-base movzbl+and+movslq loop and backedge split guard") {
  // Subcase 1: Separate preheader block with `lea table(%rip), %r8`, SSE/ALU setup, and multi-byte alignment NOPs,
  // followed by the exact GCC -O2 loop dispatch:
  //   movzbl (%rsi,%rax,1), %edx
  //   and $7, %edx
  //   movslq (%r8,%rdx,4), %rdx
  //   add %r8, %rdx
  //   jmp *%rdx
  {
    SwitchTestEnv Env(/*Is64Bit=*/true);

    constexpr size_t NumCases = 8;
    constexpr size_t TableOff = 0x100;
    constexpr size_t CaseBaseOff = 0x200;
    constexpr size_t CaseStride = 0x20;
    constexpr size_t DoneOff = 0x1C0;
    const uint64_t TableBaseAddr = Env.TableAddr(TableOff);

    std::vector<uint8_t> Prog;
    // Preheader block:
    //   lea r8, [rip + TableOff] (4C 8D 05 disp32)
    Prog.insert(Prog.end(), {0x4C, 0x8D, 0x05});
    const size_t LeaDisp = Prog.size();
    EmitI32(Prog, 0);
    const size_t AfterLea = Prog.size();
    //   pxor xmm0, xmm0 (66 0F EF C0)
    Prog.insert(Prog.end(), {0x66, 0x0F, 0xEF, 0xC0});
    //   imul r10d, ecx, 3 (44 6B D1 03)
    Prog.insert(Prog.end(), {0x44, 0x6B, 0xD1, 0x03});
    //   neg r10d (41 F7 DA)
    Prog.insert(Prog.end(), {0x41, 0xF7, 0xDA});
    //   test rcx, rcx (48 85 C9); je DoneOff (0F 84 rel32)
    Prog.insert(Prog.end(), {0x48, 0x85, 0xC9, 0x0F, 0x84});
    const size_t JeDisp = Prog.size();
    EmitI32(Prog, 0);
    const size_t AfterJe = Prog.size();

    // Fallthrough pre-loop setup + 11-byte GCC alignment NOP:
    //   xor eax, eax (31 C0); xor ebx, ebx (31 DB)
    Prog.insert(Prog.end(), {0x31, 0xC0, 0x31, 0xDB});
    //   data16 cs nop WORD PTR [rax+rax*1+0x0]
    Prog.insert(Prog.end(), {0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00});

    // Loop header:
    const size_t LoopOff = Prog.size();
    //   movzbl (%rsi,%rax,1), %edx (0F B6 14 06)
    Prog.insert(Prog.end(), {0x0F, 0xB6, 0x14, 0x06});
    //   and $7, %edx (83 E2 07)
    Prog.insert(Prog.end(), {0x83, 0xE2, 0x07});
    //   movslq (%r8,%rdx,4), %rdx (49 63 14 90)
    Prog.insert(Prog.end(), {0x49, 0x63, 0x14, 0x90});
    //   add %r8, %rdx (4C 01 C2)
    Prog.insert(Prog.end(), {0x4C, 0x01, 0xC2});
    //   jmp *%rdx (FF E2)
    const size_t JmpOff = Prog.size();
    Prog.insert(Prog.end(), {0xFF, 0xE2});

    Env.WriteCodeVec(0x000, Prog);
    const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(TableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
    std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);
    EmitRel32At(Env.CodeBuf, JeDisp, AfterJe, DoneOff);

    // Done: xor eax, eax; ret
    Env.WriteCode(DoneOff, {0x31, 0xC0, 0xC3});

    for (size_t i = 0; i < NumCases; ++i) {
      const size_t CaseOff = CaseBaseOff + i * CaseStride;
      const int32_t Delta = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(CaseOff)) - static_cast<int64_t>(TableBaseAddr));
      std::memcpy(Env.TableBuf + TableOff + i * 4, &Delta, 4);

      std::vector<uint8_t> CaseCode;
      // add ebx, (i * 11 + 5) (83 C3 imm8)
      CaseCode.insert(CaseCode.end(), {0x83, 0xC3, static_cast<uint8_t>(i * 11 + 5)});
      // add rax, 1 (48 83 C0 01); cmp rax, rcx (48 39 C8); jne LoopOff (0F 85 rel32)
      CaseCode.insert(CaseCode.end(), {0x48, 0x83, 0xC0, 0x01, 0x48, 0x39, 0xC8, 0x0F, 0x85});
      const size_t JneDisp = CaseCode.size();
      EmitI32(CaseCode, 0);
      const size_t AfterJne = CaseCode.size();
      // mov eax, ebx (89 D8); ret (C3)
      CaseCode.insert(CaseCode.end(), {0x89, 0xD8, 0xC3});

      Env.WriteCodeVec(CaseOff, CaseCode);
      EmitRel32At(Env.CodeBuf, CaseOff + JneDisp, CaseOff + AfterJne, LoopOff);
    }

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t JmpPC = Env.CodeAddr(JmpOff);
    REQUIRE(Decoded->SwitchTables.contains(JmpPC));
    const auto& Table = Decoded->SwitchTables.at(JmpPC);
    CHECK(Table.Count == NumCases);
    CHECK(Table.IndexReg == FEXCore::X86State::REG_RDX);
    CHECK(Table.GuardBaseReg == FEXCore::X86State::REG_R8);
    CHECK(Table.BaseIsRIPRelative);
    CHECK(Table.IndexOverwrittenBeforeJmp);
    CHECK(!Table.BaseOverwrittenBeforeJmp);

#ifdef VIXL_SIMULATOR
    constexpr size_t InputOff = 0x400;
    constexpr size_t InputLen = 32;
    uint32_t ExpectedSum = 0;
    for (size_t i = 0; i < InputLen; ++i) {
      const uint8_t Val = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
      Env.TableBuf[InputOff + i] = Val;
      ExpectedSum += static_cast<uint32_t>((Val & 7) * 11 + 5);
    }
    // Pass upper-32-bit garbage in RDX to verify 32-bit `and $7, %edx` zero-extension feeds 64-bit `movslq`.
    const auto Res = Env.RunGuest(0x000, /*RAX=*/0, /*RCX=*/InputLen, /*RDX=*/0xDEAD'BEEF'FFFF'FF00ULL, /*RBX=*/0, /*R12=*/0, /*R13=*/0,
                                  /*RSI=*/Env.TableAddr(InputOff));
    CHECK(Res.RAX == ExpectedSum);
    CHECK(Env.RunGuest(0x000, 0, /*RCX=*/0, 0, 0, 0, 0, Env.TableAddr(InputOff)).RAX == 0);
#endif
  }

  // Subcase 2: Same-block `lea table(%rip), %r8` + `loop:` later split at `loop:` by a loop backedge (`jne loop`).
  // Splitting between `lea` and `movslq` MUST promote `GuardBaseReg = R8` so mutating R8 inside a case triggers fallback.
  {
    SwitchTestEnv Env(/*Is64Bit=*/true);

    constexpr size_t NumCases = 8;
    constexpr size_t TableOff = 0x100;
    constexpr size_t AltTableOff = 0x200;
    constexpr size_t CaseBaseOff = 0x200;
    constexpr size_t CaseStride = 0x30;
    constexpr size_t AltCaseOff = 0x400;
    const uint64_t TableBaseAddr = Env.TableAddr(TableOff);
    const uint64_t AltTableBaseAddr = Env.TableAddr(AltTableOff);

    std::vector<uint8_t> Prog;
    //   lea r8, [rip + TableOff] (4C 8D 05 disp32)
    Prog.insert(Prog.end(), {0x4C, 0x8D, 0x05});
    const size_t LeaDisp = Prog.size();
    EmitI32(Prog, 0);
    const size_t AfterLea = Prog.size();
    //   xor eax, eax (31 C0); xor ebx, ebx (31 DB)
    Prog.insert(Prog.end(), {0x31, 0xC0, 0x31, 0xDB});
    // Loop:
    const size_t LoopOff = Prog.size();
    Prog.insert(Prog.end(), {0x0F, 0xB6, 0x14, 0x06}); // movzbl (%rsi,%rax,1), %edx
    Prog.insert(Prog.end(), {0x83, 0xE2, 0x07});       // and $7, %edx
    Prog.insert(Prog.end(), {0x49, 0x63, 0x14, 0x90}); // movslq (%r8,%rdx,4), %rdx
    Prog.insert(Prog.end(), {0x4C, 0x01, 0xC2});       // add %r8, %rdx
    const size_t JmpOff = Prog.size();
    Prog.insert(Prog.end(), {0xFF, 0xE2}); // jmp *%rdx

    Env.WriteCodeVec(0x000, Prog);
    const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(TableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
    std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);

    for (size_t i = 0; i < NumCases; ++i) {
      const size_t CaseOff = CaseBaseOff + i * CaseStride;
      const int32_t Delta = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(CaseOff)) - static_cast<int64_t>(TableBaseAddr));
      std::memcpy(Env.TableBuf + TableOff + i * 4, &Delta, 4);

      const int32_t AltDelta = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(AltCaseOff)) - static_cast<int64_t>(AltTableBaseAddr));
      std::memcpy(Env.TableBuf + AltTableOff + i * 4, &AltDelta, 4);

      std::vector<uint8_t> CaseCode;
      if (i == 3) {
        // add ebx, 100 (83 C3 64)
        CaseCode.insert(CaseCode.end(), {0x83, 0xC3, 100});
        // lea r8, [rip + AltTableOff] (4C 8D 05 disp32) — mutates hoisted R8 before looping back!
        CaseCode.insert(CaseCode.end(), {0x4C, 0x8D, 0x05});
        const size_t AltLeaDisp = CaseCode.size();
        EmitI32(CaseCode, 0);
        const size_t AfterAltLea = CaseCode.size();
        // add rax, 1; cmp rax, rcx; jne LoopOff; mov eax, ebx; ret
        CaseCode.insert(CaseCode.end(), {0x48, 0x83, 0xC0, 0x01, 0x48, 0x39, 0xC8, 0x0F, 0x85});
        const size_t JneDisp = CaseCode.size();
        EmitI32(CaseCode, 0);
        const size_t AfterJne = CaseCode.size();
        CaseCode.insert(CaseCode.end(), {0x89, 0xD8, 0xC3});

        Env.WriteCodeVec(CaseOff, CaseCode);
        const int32_t AltLeaRel =
          static_cast<int32_t>(static_cast<int64_t>(AltTableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(CaseOff + AfterAltLea)));
        std::memcpy(Env.CodeBuf + CaseOff + AltLeaDisp, &AltLeaRel, 4);
        EmitRel32At(Env.CodeBuf, CaseOff + JneDisp, CaseOff + AfterJne, LoopOff);
      } else {
        // add ebx, (i + 1)
        CaseCode.insert(CaseCode.end(), {0x83, 0xC3, static_cast<uint8_t>(i + 1)});
        CaseCode.insert(CaseCode.end(), {0x48, 0x83, 0xC0, 0x01, 0x48, 0x39, 0xC8, 0x0F, 0x85});
        const size_t JneDisp = CaseCode.size();
        EmitI32(CaseCode, 0);
        const size_t AfterJne = CaseCode.size();
        CaseCode.insert(CaseCode.end(), {0x89, 0xD8, 0xC3});

        Env.WriteCodeVec(CaseOff, CaseCode);
        EmitRel32At(Env.CodeBuf, CaseOff + JneDisp, CaseOff + AfterJne, LoopOff);
      }
    }

    // AltCase: add ebx, 1000 (81 C3 E8 03 00 00); add rax, 1; cmp rax, rcx; jne LoopOff; mov eax, ebx; ret
    {
      std::vector<uint8_t> AltCode {0x81, 0xC3, 0xE8, 0x03, 0x00, 0x00, 0x48, 0x83, 0xC0, 0x01, 0x48, 0x39, 0xC8, 0x0F, 0x85};
      const size_t JneDisp = AltCode.size();
      EmitI32(AltCode, 0);
      const size_t AfterJne = AltCode.size();
      AltCode.insert(AltCode.end(), {0x89, 0xD8, 0xC3});
      Env.WriteCodeVec(AltCaseOff, AltCode);
      EmitRel32At(Env.CodeBuf, AltCaseOff + JneDisp, AltCaseOff + AfterJne, LoopOff);
    }

    REQUIRE(Env.CompileAt(0x000) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    const uint64_t JmpPC = Env.CodeAddr(JmpOff);
    REQUIRE(Decoded->SwitchTables.contains(JmpPC));
    const auto& Table = Decoded->SwitchTables.at(JmpPC);
    CHECK(Table.Count == NumCases);
    CHECK(Table.GuardBaseReg == FEXCore::X86State::REG_R8);
    CHECK(Table.BaseIsRIPRelative);

#ifdef VIXL_SIMULATOR
    constexpr size_t InputOff = 0x400;
    const std::array<uint8_t, 4> Inputs {0, 1, 3, 2};
    std::memcpy(Env.TableBuf + InputOff, Inputs.data(), Inputs.size());
    // Iter 0 (case 0): +1; Iter 1 (case 1): +2; Iter 2 (case 3): +100 & R8=AltTable; Iter 3 (AltCase): +1000 -> 1103.
    const auto Res = Env.RunGuest(0x000, 0, Inputs.size(), 0, 0, 0, 0, Env.TableAddr(InputOff));
    CHECK(Res.RAX == 1103);
#endif
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("SwitchJumpTable - VIXL dynamic ARM64 instruction count benchmark (8-case and 16-case switch-in-loop)") {
  auto RunSwitchLoopBench = [](size_t NumCases, uint32_t Iterations) {
    SwitchTestEnv Env(/*Is64Bit=*/true);

    constexpr size_t CaseBaseOff = 0x200;
    constexpr size_t CaseStride = 0x20;
    constexpr size_t TableOff = 0x100;
    const uint64_t TableBaseAddr = Env.TableAddr(TableOff);

    // Loop structure at 0x000:
    //   xor eax, eax                 ; accumulator = 0
    //   mov r12d, Iterations         ; loop counter
    //   xor r13d, r13d               ; state = 0
    //   lea rdx, [rip + TableOff]    ; hoisted table base (Idiom 3 PIC)
    // LoopHeader:
    //   add r13d, 5                  ; state = (state + 5)
    //   mov ecx, r13d
    //   and ecx, (NumCases - 1)      ; idx = state & (N - 1)
    //   movsxd rbx, dword ptr [rdx + rcx*4]
    //   add rbx, rdx
    //   jmp rbx
    // Case i (at CaseBaseOff + i * CaseStride):
    //   add eax, (i * 7 + 3)
    //   xor eax, r13d
    //   dec r12d
    //   jnz LoopHeader
    //   ret
    std::vector<uint8_t> Head;
    Head.insert(Head.end(), {0x31, 0xC0}); // xor eax, eax
    Head.insert(Head.end(), {0x41, 0xBC}); // mov r12d, imm32
    EmitU32(Head, Iterations);
    Head.insert(Head.end(), {0x45, 0x31, 0xED}); // xor r13d, r13d
    Head.insert(Head.end(), {0x48, 0x8D, 0x15}); // lea rdx, [rip + TableOff]
    const size_t LeaDisp = Head.size();
    EmitI32(Head, 0);
    const size_t AfterLea = Head.size();

    const size_t LoopHeaderOff = Head.size();
    Head.insert(Head.end(), {0x41, 0x83, 0xC5, 0x05});                         // add r13d, 5
    Head.insert(Head.end(), {0x44, 0x89, 0xE9});                               // mov ecx, r13d
    Head.insert(Head.end(), {0x83, 0xE1, static_cast<uint8_t>(NumCases - 1)}); // and ecx, N-1
    Head.insert(Head.end(), {0x48, 0x63, 0x1C, 0x8A});                         // movsxd rbx, dword ptr [rdx + rcx*4]
    Head.insert(Head.end(), {0x48, 0x01, 0xD3});                               // add rbx, rdx
    const size_t JmpOff = Head.size();
    Head.insert(Head.end(), {0xFF, 0xE3}); // jmp rbx

    Env.WriteCodeVec(0x000, Head);
    const int32_t LeaRel = static_cast<int32_t>(static_cast<int64_t>(TableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
    std::memcpy(Env.CodeBuf + LeaDisp, &LeaRel, 4);

    for (size_t i = 0; i < NumCases; ++i) {
      const size_t CaseOff = CaseBaseOff + i * CaseStride;
      const int32_t Delta = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(CaseOff)) - static_cast<int64_t>(TableBaseAddr));
      std::memcpy(Env.TableBuf + TableOff + i * 4, &Delta, 4);

      std::vector<uint8_t> CaseCode;
      // add eax, (i * 7 + 3) (05 imm32)
      CaseCode.push_back(0x05);
      EmitU32(CaseCode, static_cast<uint32_t>(i * 7 + 3));
      // xor eax, r13d (44 31 E8)
      CaseCode.insert(CaseCode.end(), {0x44, 0x31, 0xE8});
      // dec r12d (41 FF CC)
      CaseCode.insert(CaseCode.end(), {0x41, 0xFF, 0xCC});
      // jnz LoopHeader (0F 85 rel32)
      CaseCode.insert(CaseCode.end(), {0x0F, 0x85});
      const size_t JnzDisp = CaseCode.size();
      EmitI32(CaseCode, 0);
      const size_t AfterJnz = CaseCode.size();
      CaseCode.push_back(0xC3); // ret

      Env.WriteCodeVec(CaseOff, CaseCode);
      EmitRel32At(Env.CodeBuf, CaseOff + JnzDisp, CaseOff + AfterJnz, LoopHeaderOff);
    }

    // Compute golden architectural reference in C++.
    uint32_t ExpectedEAX = 0;
    uint32_t State = 0;
    for (uint32_t it = 0; it < Iterations; ++it) {
      State += 5;
      const uint32_t Idx = State & static_cast<uint32_t>(NumCases - 1);
      ExpectedEAX += Idx * 7 + 3;
      ExpectedEAX ^= State;
    }

    // Arm A: Baseline (writable jump table -> indirect ExitFunction L1 lookup per switch iteration).
    Env.SyscallHandler.TableReadOnly = false;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileAt(0x000) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.empty());
    // Warmup run populates all case blocks + L1/L2 caches so zero CompileBlock calls occur during measurement.
    const auto WarmupBase = Env.RunGuest(0x000);
    REQUIRE(WarmupBase.RAX == ExpectedEAX);
    const auto MeasBase = Env.RunGuest(0x000);
    REQUIRE(MeasBase.RAX == ExpectedEAX);

    // Arm B: SwitchJump (read-only jump table -> entire switch + all cases + loop in ONE multiblock).
    Env.SyscallHandler.TableReadOnly = true;
    Env.ResetCodeCache();
    REQUIRE(Env.CompileAt(0x000) != 0);
    REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(JmpOff)));
    const auto WarmupOpt = Env.RunGuest(0x000);
    REQUIRE(WarmupOpt.RAX == ExpectedEAX);
    const auto MeasOpt = Env.RunGuest(0x000);
    REQUIRE(MeasOpt.RAX == ExpectedEAX);

    const double ReductionPct = 100.0 * static_cast<double>(MeasBase.DynamicInstructions - MeasOpt.DynamicInstructions) /
                                static_cast<double>(MeasBase.DynamicInstructions);
    std::printf("[SwitchJumpTable VIXL Bench] %zu-case x %u iters: before=%llu insns, after=%llu insns (saved=%llu, -%.1f%%)\n", NumCases, Iterations,
                static_cast<unsigned long long>(MeasBase.DynamicInstructions), static_cast<unsigned long long>(MeasOpt.DynamicInstructions),
                static_cast<unsigned long long>(MeasBase.DynamicInstructions - MeasOpt.DynamicInstructions), ReductionPct);

    CHECK(MeasOpt.DynamicInstructions < MeasBase.DynamicInstructions);
    CHECK(ReductionPct >= 25.0);
  };

  RunSwitchLoopBench(/*NumCases=*/8, /*Iterations=*/256);
  RunSwitchLoopBench(/*NumCases=*/16, /*Iterations=*/256);
}

TEST_CASE("SwitchJumpTable: backward-ordered shared merge block does not trigger false LICM preheader", "[SwitchJumpTable][LICM]") {
  // Reproduces a real multiblock SIGSEGV where a SwitchJump jumps to cases whose IR block order
  // follows a shared merge block: without OP_SWITCHJUMP CFG edges and forward-reachability
  // verification in LoopInvariantHoist, cases jumping backward to the merge block look like
  // zero-predecessor loop latches and hoist merge/case constants into a single-edge preheader.
  SwitchTestEnv Env(/*Is64Bit=*/true, /*Combined=*/true);

  const size_t Case0Off = 0x080;
  const size_t MergeOff = 0x0C0;
  const size_t Case1Off = 0x100;
  const size_t Case2Off = 0x140;
  const size_t Case3Off = 0x180;
  const size_t RetZeroOff = 0x1C0;
  const size_t FallbackOff = 0x200;
  const size_t ByteTableOff = 0x400; // inside TableBuf

  // ByteTable in read-only TableBuf
  Env.TableBuf[ByteTableOff + 0] = 0x11;
  Env.TableBuf[ByteTableOff + 1] = 0x22;
  Env.TableBuf[ByteTableOff + 2] = 0x33;
  Env.TableBuf[ByteTableOff + 3] = 0x44;

  // 4-entry PC-relative i32 jump table at TableBuf + 0x000
  const uint64_t TableBaseAddr = Env.TableAddr(0);
  const std::array<size_t, 4> Targets {Case0Off, Case1Off, Case2Off, Case3Off};
  int32_t RelEntries[4];
  for (size_t i = 0; i < 4; ++i) {
    RelEntries[i] = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(Targets[i])) - static_cast<int64_t>(TableBaseAddr));
  }
  std::memcpy(Env.TableBuf, RelEntries, sizeof(RelEntries));

  // Entry at 0x000:
  //   cmp eax, 3; ja Fallback
  //   lea rbx, [rip + TableBaseAddr]
  //   mov eax, eax
  //   movsxd rcx, dword [rbx + rax*4]
  //   add rcx, rbx
  //   jmp rcx
  std::vector<uint8_t> Entry;
  Entry.insert(Entry.end(), {0x83, 0xF8, 0x03}); // cmp eax, 3
  Entry.insert(Entry.end(), {0x0F, 0x87});       // ja rel32
  const size_t JaDisp = Entry.size();
  EmitI32(Entry, 0);
  const size_t AfterJa = Entry.size();
  Entry.insert(Entry.end(), {0x48, 0x8D, 0x1D}); // lea rbx, [rip + disp32]
  const size_t LeaDisp = Entry.size();
  EmitI32(Entry, 0);
  const size_t AfterLea = Entry.size();
  Entry.insert(Entry.end(), {0x89, 0xC0});             // mov eax, eax
  Entry.insert(Entry.end(), {0x48, 0x63, 0x0C, 0x83}); // movsxd rcx, dword [rbx + rax*4]
  Entry.insert(Entry.end(), {0x48, 0x01, 0xD9});       // add rcx, rbx
  const size_t JmpOff = Entry.size();
  Entry.insert(Entry.end(), {0xFF, 0xE1}); // jmp rcx
  Env.WriteCodeVec(0x000, Entry);
  EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, FallbackOff);
  const int32_t TableRipDisp = static_cast<int32_t>(static_cast<int64_t>(TableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
  std::memcpy(Env.CodeBuf + LeaDisp, &TableRipDisp, 4);

  // Case0 at 0x080: cmp esi, 0x3fffff; jbe RetZero; jmp Merge
  {
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x81, 0xFE, 0xFF, 0xFF, 0x3F, 0x00}); // cmp esi, 0x3fffff
    Code.insert(Code.end(), {0x0F, 0x86});                         // jbe RetZero
    const size_t JbeDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterJbe = Code.size();
    Code.push_back(0xE9); // jmp Merge
    const size_t JmpMergeDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterJmpMerge = Code.size();
    Env.WriteCodeVec(Case0Off, Code);
    EmitRel32At(Env.CodeBuf, Case0Off + JbeDisp, Case0Off + AfterJbe, RetZeroOff);
    EmitRel32At(Env.CodeBuf, Case0Off + JmpMergeDisp, Case0Off + AfterJmpMerge, MergeOff);
  }

  // Merge at 0x0C0 (earlier address/block order than Cases 1..3):
  //   lea rcx, [rip + ByteTableAddr]; movzx eax, byte [rcx + rax]; ret
  {
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x48, 0x8D, 0x0D}); // lea rcx, [rip + disp32]
    const size_t ByteLeaDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterByteLea = Code.size();
    Code.insert(Code.end(), {0x0F, 0xB6, 0x04, 0x01}); // movzx eax, byte [rcx + rax]
    Code.push_back(0xC3);                              // ret
    Env.WriteCodeVec(MergeOff, Code);
    const int32_t ByteDisp =
      static_cast<int32_t>(static_cast<int64_t>(Env.TableAddr(ByteTableOff)) - static_cast<int64_t>(Env.CodeAddr(MergeOff + AfterByteLea)));
    std::memcpy(Env.CodeBuf + MergeOff + ByteLeaDisp, &ByteDisp, 4);
  }

  // Case1 at 0x100: cmp esi, 0x400fff; ja Merge; jmp RetZero
  {
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x81, 0xFE, 0xFF, 0x0F, 0x40, 0x00}); // cmp esi, 0x400fff
    Code.insert(Code.end(), {0x0F, 0x87});                         // ja Merge
    const size_t JaMergeDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterJaMerge = Code.size();
    Code.push_back(0xE9); // jmp RetZero
    const size_t JmpZeroDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterJmpZero = Code.size();
    Env.WriteCodeVec(Case1Off, Code);
    EmitRel32At(Env.CodeBuf, Case1Off + JaMergeDisp, Case1Off + AfterJaMerge, MergeOff);
    EmitRel32At(Env.CodeBuf, Case1Off + JmpZeroDisp, Case1Off + AfterJmpZero, RetZeroOff);
  }

  // Case2 at 0x140: test edx, edx; jne Merge; jmp RetZero
  {
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x85, 0xD2}); // test edx, edx
    Code.insert(Code.end(), {0x0F, 0x85}); // jne Merge
    const size_t JneDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterJne = Code.size();
    Code.push_back(0xE9); // jmp RetZero
    const size_t JmpZeroDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterJmpZero = Code.size();
    Env.WriteCodeVec(Case2Off, Code);
    EmitRel32At(Env.CodeBuf, Case2Off + JneDisp, Case2Off + AfterJne, MergeOff);
    EmitRel32At(Env.CodeBuf, Case2Off + JmpZeroDisp, Case2Off + AfterJmpZero, RetZeroOff);
  }

  // Case3 at 0x180: jmp Merge
  {
    std::vector<uint8_t> Code;
    Code.push_back(0xE9);
    EmitI32(Code, 0);
    Env.WriteCodeVec(Case3Off, Code);
    EmitRel32At(Env.CodeBuf, Case3Off + 1, Case3Off + 5, MergeOff);
  }

  // RetZero at 0x1C0: xor eax, eax; ret
  Env.WriteCode(RetZeroOff, {0x31, 0xC0, 0xC3});
  // Fallback at 0x200: mov eax, 0x99; ret
  Env.WriteCode(FallbackOff, {0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3});

  REQUIRE(Env.CompileAt(0x000) != 0);
  REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(JmpOff)));

  // Case 0: taken & not taken
  CHECK(Env.RunGuest(0x000, /*RAX=*/0, 0, 0, 0, 0, 0, /*RSI=*/0x400000).RAX == 0x11);
  CHECK(Env.RunGuest(0x000, /*RAX=*/0, 0, 0, 0, 0, 0, /*RSI=*/0x3fffff).RAX == 0x00);
  // Case 1: compares against 0x400fff and branches backward to Merge
  CHECK(Env.RunGuest(0x000, /*RAX=*/1, 0, 0, 0, 0, 0, /*RSI=*/0x401000).RAX == 0x22);
  CHECK(Env.RunGuest(0x000, /*RAX=*/1, 0, 0, 0, 0, 0, /*RSI=*/0x400fff).RAX == 0x00);
  // Case 2: branches backward to Merge without touching Case 0
  CHECK(Env.RunGuest(0x000, /*RAX=*/2, 0, /*RDX=*/1).RAX == 0x33);
  CHECK(Env.RunGuest(0x000, /*RAX=*/2, 0, /*RDX=*/0).RAX == 0x00);
  // Case 3: unconditional backward branch to Merge
  CHECK(Env.RunGuest(0x000, /*RAX=*/3).RAX == 0x44);
  // Fallback
  CHECK(Env.RunGuest(0x000, /*RAX=*/4).RAX == 0x99);
}

TEST_CASE("SwitchJumpTable: natural loop entered directly from SwitchJump redirects to LICM preheader", "[SwitchJumpTable][LICM]") {
  SwitchTestEnv Env(/*Is64Bit=*/true, /*Combined=*/true);

  const size_t RetZeroOff = 0x080;
  const size_t LoopOff = 0x0C0;
  const size_t FallbackOff = 0x140;

  const uint64_t TableBaseAddr = Env.TableAddr(0);
  const std::array<size_t, 4> Targets {RetZeroOff, LoopOff, RetZeroOff, LoopOff};
  int32_t RelEntries[4];
  for (size_t i = 0; i < 4; ++i) {
    RelEntries[i] = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(Targets[i])) - static_cast<int64_t>(TableBaseAddr));
  }
  std::memcpy(Env.TableBuf, RelEntries, sizeof(RelEntries));

  // Entry at 0x000: SwitchJump on eax in [0, 3], ecx holds iteration count
  std::vector<uint8_t> Entry;
  Entry.insert(Entry.end(), {0x83, 0xF8, 0x03}); // cmp eax, 3
  Entry.insert(Entry.end(), {0x0F, 0x87});       // ja Fallback
  const size_t JaDisp = Entry.size();
  EmitI32(Entry, 0);
  const size_t AfterJa = Entry.size();
  Entry.insert(Entry.end(), {0x48, 0x8D, 0x1D}); // lea rbx, [rip + Table]
  const size_t LeaDisp = Entry.size();
  EmitI32(Entry, 0);
  const size_t AfterLea = Entry.size();
  Entry.insert(Entry.end(), {0x89, 0xC0});             // mov eax, eax
  Entry.insert(Entry.end(), {0x48, 0x63, 0x14, 0x83}); // movsxd rdx, dword [rbx + rax*4]
  Entry.insert(Entry.end(), {0x48, 0x01, 0xDA});       // add rdx, rbx
  const size_t JmpOff = Entry.size();
  Entry.insert(Entry.end(), {0xFF, 0xE2}); // jmp rdx
  Env.WriteCodeVec(0x000, Entry);
  EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, FallbackOff);
  const int32_t TableRipDisp = static_cast<int32_t>(static_cast<int64_t>(TableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
  std::memcpy(Env.CodeBuf + LeaDisp, &TableRipDisp, 4);

  // RetZero at 0x080
  Env.WriteCode(RetZeroOff, {0x31, 0xC0, 0xC3});

  // Loop at 0x0C0:
  //   add eax, 0x12345678
  //   xor eax, 0x0badc0de
  //   dec ecx
  //   jnz LoopOff
  //   ret
  {
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x05, 0x78, 0x56, 0x34, 0x12}); // add eax, 0x12345678
    Code.insert(Code.end(), {0x35, 0xDE, 0xC0, 0xAD, 0x0B}); // xor eax, 0x0badc0de
    Code.insert(Code.end(), {0xFF, 0xC9});                   // dec ecx
    Code.insert(Code.end(), {0x0F, 0x85});                   // jnz LoopOff
    const size_t JnzDisp = Code.size();
    EmitI32(Code, 0);
    const size_t AfterJnz = Code.size();
    Code.push_back(0xC3); // ret
    Env.WriteCodeVec(LoopOff, Code);
    EmitRel32At(Env.CodeBuf, LoopOff + JnzDisp, LoopOff + AfterJnz, LoopOff);
  }

  // Fallback at 0x140: mov eax, 0x77; ret
  Env.WriteCode(FallbackOff, {0xB8, 0x77, 0x00, 0x00, 0x00, 0xC3});

  REQUIRE(Env.CompileAt(0x000) != 0);
  REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(JmpOff)));

  auto ExpectedLoop = [](uint32_t Init, uint32_t Iters) {
    uint32_t A = Init;
    for (uint32_t i = 0; i < Iters; ++i) {
      A += 0x12345678U;
      A ^= 0x0badc0deU;
    }
    return static_cast<uint64_t>(A);
  };

  CHECK(Env.RunGuest(0x000, /*RAX=*/0, /*RCX=*/12).RAX == 0);
  CHECK(Env.RunGuest(0x000, /*RAX=*/1, /*RCX=*/12).RAX == ExpectedLoop(1, 12));
  CHECK(Env.RunGuest(0x000, /*RAX=*/2, /*RCX=*/12).RAX == 0);
  CHECK(Env.RunGuest(0x000, /*RAX=*/3, /*RCX=*/12).RAX == ExpectedLoop(3, 12));
  CHECK(Env.RunGuest(0x000, /*RAX=*/9, /*RCX=*/12).RAX == 0x77);
}
#endif

TEST_CASE("SwitchJumpTable - folded loop CondJump targeting ret case keeps case", "[SwitchJumpTable][LocalMemoryForwarding]") {
  SwitchTestEnv Env(/*Is64Bit=*/true, /*Multiblock=*/true);

  constexpr size_t Case0Off = 0x080;
  constexpr size_t Case1Off = 0x0A0;
  constexpr size_t Case2Off = 0x0B0;
  constexpr size_t FallbackOff = 0x0B8;
  constexpr size_t Case3Off = 0x0C0; // Last block in unit, ends in `ret`, reached only by SwitchJump + folded `loop`

  const uint64_t TableBaseAddr = Env.TableAddr(0);
  const std::array<size_t, 4> Targets {Case0Off, Case1Off, Case2Off, Case3Off};
  int32_t RelEntries[4];
  for (size_t i = 0; i < 4; ++i) {
    RelEntries[i] = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(Targets[i])) - static_cast<int64_t>(TableBaseAddr));
  }
  std::memcpy(Env.TableBuf, RelEntries, sizeof(RelEntries));

  // Entry at 0x000: SwitchJump on eax in [0, 3]
  std::vector<uint8_t> Entry;
  Entry.insert(Entry.end(), {0x83, 0xF8, 0x03}); // cmp eax, 3
  Entry.insert(Entry.end(), {0x0F, 0x87});       // ja Fallback
  const size_t JaDisp = Entry.size();
  EmitI32(Entry, 0);
  const size_t AfterJa = Entry.size();
  Entry.insert(Entry.end(), {0x48, 0x8D, 0x1D}); // lea rbx, [rip + Table]
  const size_t LeaDisp = Entry.size();
  EmitI32(Entry, 0);
  const size_t AfterLea = Entry.size();
  Entry.insert(Entry.end(), {0x89, 0xC0});             // mov eax, eax
  Entry.insert(Entry.end(), {0x48, 0x63, 0x14, 0x83}); // movsxd rdx, dword [rbx + rax*4]
  Entry.insert(Entry.end(), {0x48, 0x01, 0xDA});       // add rdx, rbx
  const size_t JmpOff = Entry.size();
  Entry.insert(Entry.end(), {0xFF, 0xE2}); // jmp rdx
  Env.WriteCodeVec(0x000, Entry);
  EmitRel32At(Env.CodeBuf, JaDisp, AfterJa, FallbackOff);
  const int32_t TableRipDisp = static_cast<int32_t>(static_cast<int64_t>(TableBaseAddr) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
  std::memcpy(Env.CodeBuf + LeaDisp, &TableRipDisp, 4);

  // Case0 at 0x080:
  //   +0x080: mov qword [rsi], 1 (7B: 48 C7 06 01 00 00 00)
  //   +0x087: mov rcx, [rsi]     (3B: 48 8B 0E)
  //   +0x08A: loop Case3 (+0x34) (2B: E2 34 -> 0x08C + 0x34 = 0x0C0)
  //   +0x08C: mov eax, 0x100     (5B: B8 00 01 00 00)
  //   +0x091: ret                (1B: C3)
  const int8_t LoopRel = static_cast<int8_t>(static_cast<int64_t>(Case3Off) - static_cast<int64_t>(Case0Off + 12));
  Env.WriteCode(Case0Off, {0x48, 0xC7, 0x06, 0x01, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x0E, 0xE2, static_cast<uint8_t>(LoopRel), 0xB8, 0x00,
                           0x01, 0x00, 0x00, 0xC3});
  // Case1 at 0x0A0: mov eax, 0x200; ret
  Env.WriteCode(Case1Off, {0xB8, 0x00, 0x02, 0x00, 0x00, 0xC3});
  // Case2 at 0x0B0: mov eax, 0x300; ret
  Env.WriteCode(Case2Off, {0xB8, 0x00, 0x03, 0x00, 0x00, 0xC3});
  // Fallback at 0x0B8: mov eax, 0x999; ret
  Env.WriteCode(FallbackOff, {0xB8, 0x99, 0x09, 0x00, 0x00, 0xC3});
  // Case3 at 0x0C0: mov eax, 0x400; ret
  Env.WriteCode(Case3Off, {0xB8, 0x00, 0x04, 0x00, 0x00, 0xC3});

  REQUIRE(Env.CompileAt(0x000) != 0);
  REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->SwitchTables.contains(Env.CodeAddr(JmpOff)));

  const uint64_t ScratchAddr = reinterpret_cast<uint64_t>(Env.StackBuf + 0x100);
#ifdef VIXL_SIMULATOR
  CHECK(Env.RunGuest(0x000, /*RAX=*/0, 0, 0, 0, 0, 0, /*RSI=*/ScratchAddr).RAX == 0x100);
  CHECK(*reinterpret_cast<uint64_t*>(ScratchAddr) == 1);
  CHECK(Env.RunGuest(0x000, /*RAX=*/1, 0, 0, 0, 0, 0, /*RSI=*/ScratchAddr).RAX == 0x200);
  CHECK(Env.RunGuest(0x000, /*RAX=*/2, 0, 0, 0, 0, 0, /*RSI=*/ScratchAddr).RAX == 0x300);
  CHECK(Env.RunGuest(0x000, /*RAX=*/3, 0, 0, 0, 0, 0, /*RSI=*/ScratchAddr).RAX == 0x400);
  CHECK(Env.RunGuest(0x000, /*RAX=*/4, 0, 0, 0, 0, 0, /*RSI=*/ScratchAddr).RAX == 0x999);
#elif defined(__aarch64__) || defined(_M_ARM_64)
  auto RunNative = [&](uint64_t Idx) -> uint64_t {
    auto* Frame = Env.Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.rip = Env.CodeAddr(0x000);
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = Idx;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = ScratchAddr;
    const uint64_t StackTop = reinterpret_cast<uint64_t>(Env.StackBuf + SwitchTestEnv::StackBufSize - 64);
    std::memcpy(reinterpret_cast<void*>(StackTop), &Env.DoneRIP, sizeof(Env.DoneRIP));
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    const uint64_t CallRetMid =
      reinterpret_cast<uint64_t>(Env.Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    std::memset(reinterpret_cast<void*>(CallRetMid - 128), 0, 256);
    Frame->State.callret_sp = CallRetMid;
    Env.RegisterDoneSentinel();
    Env.CTX->ExecuteThread(Env.Thread);
    return Frame->State.gregs[FEXCore::X86State::REG_RAX];
  };
  CHECK(RunNative(0) == 0x100);
  CHECK(*reinterpret_cast<uint64_t*>(ScratchAddr) == 1);
  CHECK(RunNative(1) == 0x200);
  CHECK(RunNative(2) == 0x300);
  CHECK(RunNative(3) == 0x400);
  CHECK(RunNative(4) == 0x999);
#endif
}
