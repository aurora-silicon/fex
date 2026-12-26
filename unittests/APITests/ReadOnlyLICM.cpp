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

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

class ROSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  uint64_t DataPage0 {};
  uint64_t DataPage1 {};
  bool Page0ReadOnly {true};
  bool Page1ReadOnly {false};
  bool Page0SameImage {true};
  bool Page1SameImage {true};
  uint32_t ROQueryCount {};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, false, false};
    }
    return {0, 0, false, false};
  }

  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    ++ROQueryCount;
    if (SameImageSection) {
      *SameImageSection = false;
    }
    if (Size == 0 || Address + Size < Address) {
      return false;
    }
    bool AllSame = true;
    const uint64_t First = Address & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t Last = (Address + Size - 1ULL) & FEXCore::Utils::FEX_PAGE_MASK;
    for (uint64_t P = First;; P += FEXCore::Utils::FEX_PAGE_SIZE) {
      if (P >= ExecBase && P < ExecBase + ExecSize) {
        // Code pages are read-only and same-image.
      } else if (P == DataPage0 && Page0ReadOnly) {
        AllSame &= Page0SameImage;
      } else if (P == DataPage1 && Page1ReadOnly) {
        AllSame &= Page1SameImage;
      } else {
        return false;
      }
      if (P == Last) {
        break;
      }
    }
    if (SameImageSection) {
      *SameImageSection = AllSame;
    }
    return true;
  }
};

#ifdef VIXL_SIMULATOR
class CountingSimulator final : public vixl::aarch64::Simulator {
public:
  explicit CountingSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    SetVectorLengthInBits(256);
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

struct LoopBodyStats {
  size_t LoopInsns {};
  size_t LoopLoads {};
  size_t LoopStores {};
};

// Finds the backward loop branch (e.g. `b.ne #-0x24`) and counts instructions, loads, and stores in the loop body.
LoopBodyStats MeasureLoopBody(const fextl::vector<fextl::string>& Lines) {
  for (size_t i = 0; i < Lines.size(); ++i) {
    const std::string_view Line = Lines[i];
    const size_t Pos = Line.find("#-0x");
    if (Pos == std::string_view::npos) {
      continue;
    }
    if (Line.find("b.") == std::string_view::npos && Line.find("cbz") == std::string_view::npos &&
        Line.find("cbnz") == std::string_view::npos && Line.find("b ") == std::string_view::npos) {
      continue;
    }
    size_t HexStart = Pos + 4;
    size_t HexEnd = HexStart;
    while (HexEnd < Line.size() && ((Line[HexEnd] >= '0' && Line[HexEnd] <= '9') || (Line[HexEnd] >= 'a' && Line[HexEnd] <= 'f') ||
                                    (Line[HexEnd] >= 'A' && Line[HexEnd] <= 'F'))) {
      ++HexEnd;
    }
    uint64_t ByteDist = 0;
    auto Res = std::from_chars(Line.data() + HexStart, Line.data() + HexEnd, ByteDist, 16);
    if (Res.ec != std::errc {} || ByteDist == 0 || (ByteDist & 3ULL) != 0) {
      continue;
    }
    const size_t InsnDist = static_cast<size_t>(ByteDist / 4);
    if (InsnDist > i) {
      continue;
    }
    const size_t Start = i - InsnDist;
    LoopBodyStats Stats {};
    Stats.LoopInsns = i - Start + 1;
    for (size_t j = Start; j <= i; ++j) {
      const std::string_view L = Lines[j];
      if (L.find("ldp ") != std::string_view::npos) {
        Stats.LoopLoads += 2;
      } else if (L.find("ldr ") != std::string_view::npos || L.find("ldur ") != std::string_view::npos ||
                 L.find("ldrb ") != std::string_view::npos || L.find("ldrh ") != std::string_view::npos ||
                 L.find("ldrsb ") != std::string_view::npos || L.find("ldrsh ") != std::string_view::npos ||
                 L.find("ldrsw ") != std::string_view::npos) {
        ++Stats.LoopLoads;
      }
      if (L.find("stp ") != std::string_view::npos) {
        Stats.LoopStores += 2;
      } else if (L.find("str ") != std::string_view::npos || L.find("stur ") != std::string_view::npos ||
                 L.find("strb ") != std::string_view::npos || L.find("strh ") != std::string_view::npos) {
        ++Stats.LoopStores;
      }
    }
    return Stats;
  }
  return {};
}

struct ROLICMTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  ROSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* RegionBuf {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  uint8_t* WorkBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;
  bool Is64Bit {true};
  uint64_t DoneRIP {};
  static constexpr size_t CodeBufSize = 4096 * 4;
  static constexpr size_t DataBufSize = 4096 * 2;
  static constexpr size_t WorkBufSize = 4096 * 2;
  static constexpr size_t StackBufSize = 4096 * 2;

  explicit ROLICMTestEnv(bool Is64Bit_ = true)
    : Is64Bit(Is64Bit_) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;

    const size_t TotalRegion = CodeBufSize + DataBufSize + WorkBufSize + StackBufSize;
    void* Ptr = Is64Bit ? mmap(nullptr, TotalRegion, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) :
                          MapLow32BitMemory(TotalRegion, PROT_READ | PROT_WRITE);
    REQUIRE(Ptr != MAP_FAILED);
    RegionBuf = static_cast<uint8_t*>(Ptr);
    CodeBuf = RegionBuf;
    DataBuf = CodeBuf + CodeBufSize;
    WorkBuf = DataBuf + DataBufSize;
    StackBuf = WorkBuf + WorkBufSize;
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memset(DataBuf, 0, DataBufSize);
    std::memset(WorkBuf, 0, WorkBufSize);
    std::memset(StackBuf, 0, StackBufSize);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(CodeBuf);
    SyscallHandler.ExecSize = CodeBufSize;
    SyscallHandler.DataPage0 = reinterpret_cast<uint64_t>(DataBuf);
    SyscallHandler.DataPage1 = reinterpret_cast<uint64_t>(DataBuf + 4096);
    SyscallHandler.Page0ReadOnly = true;
    SyscallHandler.Page1ReadOnly = false;
    SyscallHandler.Page0SameImage = true;
    SyscallHandler.Page1SameImage = true;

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

  ~ROLICMTestEnv() {
    if (DataBuf) {
      mprotect(DataBuf, DataBufSize, PROT_READ | PROT_WRITE);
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
    if (RegionBuf && RegionBuf != MAP_FAILED) {
      munmap(RegionBuf, CodeBufSize + DataBufSize + WorkBufSize + StackBufSize);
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

  void InvalidateAllCode() {
    {
      auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    RegisterDoneSentinel();
  }

  uint64_t CodeAddr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(CodeBuf + Offset);
  }

  uint64_t DataAddr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(DataBuf + Offset);
  }

  uint64_t WorkAddr(size_t Offset) const {
    return reinterpret_cast<uint64_t>(WorkBuf + Offset);
  }

  void WriteCodeVec(size_t Offset, const std::vector<uint8_t>& Bytes) {
    std::memcpy(CodeBuf + Offset, Bytes.data(), Bytes.size());
  }

  uintptr_t CompileAt(size_t Offset, uint64_t MaxInst = 0) {
    const uint64_t GuestRIP = CodeAddr(Offset);
    Capture.Compile(*CTX, Thread, GuestRIP, MaxInst);
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  }

#ifdef VIXL_SIMULATOR
  struct SimResult {
    uint64_t RAX {};
    float XMM0_f32 {};
    uint64_t DynamicInstructions {};
  };

  SimResult RunGuest(size_t EntryOffset, uint64_t RDI = 0, uint64_t RSI = 0, uint64_t RDX = 0, uint64_t RCX = 0, uint64_t RAX = 0) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    Frame->State.rip = CodeAddr(EntryOffset);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = RSI;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = RCX;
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

    float XMM0F32 = 0.0f;
    std::memcpy(&XMM0F32, &Frame->State.xmm.sse.data[0][0], sizeof(float));

    return {
      .RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX],
      .XMM0_f32 = XMM0F32,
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

void EmitRipDisp32(std::vector<uint8_t>& Buf, uint64_t CodeBase, uint64_t TargetAddr) {
  const uint64_t NextPC = CodeBase + Buf.size() + 4;
  const int64_t Disp = static_cast<int64_t>(TargetAddr - NextPC);
  REQUIRE(Disp >= INT32_MIN);
  REQUIRE(Disp <= INT32_MAX);
  AppendI32(Buf, static_cast<int32_t>(Disp));
}
} // namespace

TEST_CASE("ReadOnlyLICM - 64-bit storing FP loop hoists .rdata, memoizes page, tracks CodePages and SkipDiskCache") {
  ROLICMTestEnv Env(/*Is64Bit=*/true);

  const float Consts[4] {2.5f, 1.25f, 0.5f, -3.0f};
  std::memcpy(Env.DataBuf, Consts, sizeof(Consts));

  auto* InArr = reinterpret_cast<float*>(Env.WorkBuf);
  auto* OutArr = reinterpret_cast<float*>(Env.WorkBuf + 256);
  constexpr size_t Count = 8;
  for (size_t i = 0; i < Count; ++i) {
    InArr[i] = static_cast<float>(i + 1) * 1.5f;
    OutArr[i] = 0.0f;
  }

  // Storing loop:
  //   xor ecx, ecx
  // .loop:
  //   movss xmm0, [rdi + rcx*4]
  //   mulss xmm0, [rip + scale]
  //   addss xmm0, [rip + bias]
  //   mulss xmm0, [rip + gain]
  //   addss xmm0, [rip + off]
  //   movss [rsi + rcx*4], xmm0
  //   inc rcx
  //   cmp rcx, rdx
  //   jne .loop
  //   ret
  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xF3, 0x0F, 0x10, 0x04, 0x8F}); // movss xmm0, [rdi + rcx*4]
  Code.insert(Code.end(), {0xF3, 0x0F, 0x59, 0x05});       // mulss xmm0, [rip + scale]
  EmitRipDisp32(Code, Base, Env.DataAddr(0));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x58, 0x05}); // addss xmm0, [rip + bias]
  EmitRipDisp32(Code, Base, Env.DataAddr(4));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x59, 0x05}); // mulss xmm0, [rip + gain]
  EmitRipDisp32(Code, Base, Env.DataAddr(8));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x58, 0x05}); // addss xmm0, [rip + off]
  EmitRipDisp32(Code, Base, Env.DataAddr(12));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x11, 0x04, 0x8E}); // movss [rsi + rcx*4], xmm0
  Code.insert(Code.end(), {0x48, 0xFF, 0xC1});             // inc rcx
  Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)}); // jne .loop
  Code.push_back(0xC3);                                           // ret
  Env.WriteCodeVec(0, Code);

  // Arm 1: Writable data page -> loads MUST stay in loop body.
  Env.SyscallHandler.Page0ReadOnly = false;
  Env.SyscallHandler.ROQueryCount = 0;
  REQUIRE(Env.CompileAt(0) != 0);
  CHECK(Env.SyscallHandler.ROQueryCount == 1);
  CHECK_FALSE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
  const auto RWStats = MeasureLoopBody(Env.Capture.Lines);
#ifdef VIXL_DISASSEMBLER
  REQUIRE(RWStats.LoopLoads == 10); // 2x unrolled: 2 * (1 array load + 4 .rdata loads)
#endif
#ifdef VIXL_SIMULATOR
  const auto RWSim = Env.RunGuest(0, Env.WorkAddr(0), Env.WorkAddr(256), Count);
  for (size_t i = 0; i < Count; ++i) {
    const float Expected = ((InArr[i] * Consts[0] + Consts[1]) * Consts[2]) + Consts[3];
    CHECK(OutArr[i] == Expected);
  }
#endif

  // Arm 2: Proven RO same-image page -> all 4 .rdata loads hoist; IsGuestRangeReadOnly called ONCE!
  Env.InvalidateAllCode();
  REQUIRE(mprotect(Env.DataBuf, 4096, PROT_READ) == 0);
  Env.SyscallHandler.Page0ReadOnly = true;
  Env.SyscallHandler.Page0SameImage = true;
  Env.SyscallHandler.ROQueryCount = 0;
  std::memset(OutArr, 0, sizeof(float) * Count);

  REQUIRE(Env.CompileAt(0) != 0);
  CHECK(Env.SyscallHandler.ROQueryCount == 1);
  const auto* BlockInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  CHECK(BlockInfo->CodePages.contains(Env.SyscallHandler.DataPage0));
  CHECK_FALSE(BlockInfo->HasNonDiskCacheableInline);

  const auto ROStats = MeasureLoopBody(Env.Capture.Lines);
#ifdef VIXL_DISASSEMBLER
  INFO("RW loop body: " << RWStats.LoopInsns << " insns, " << RWStats.LoopLoads << " loads; RO loop body: " << ROStats.LoopInsns
                        << " insns, " << ROStats.LoopLoads << " loads");
  REQUIRE(ROStats.LoopLoads == 2); // 2x unrolled: only the 2 array element loads remain!
  REQUIRE(ROStats.LoopInsns + 4 <= RWStats.LoopInsns);
#endif
#ifdef VIXL_SIMULATOR
  const auto ROSim = Env.RunGuest(0, Env.WorkAddr(0), Env.WorkAddr(256), Count);
  INFO("VIXL dynamic insns: RW=" << RWSim.DynamicInstructions << ", RO=" << ROSim.DynamicInstructions);
  CHECK(ROSim.DynamicInstructions < RWSim.DynamicInstructions);
  for (size_t i = 0; i < Count; ++i) {
    const float Expected = ((InArr[i] * Consts[0] + Consts[1]) * Consts[2]) + Consts[3];
    CHECK(OutArr[i] == Expected);
  }
#endif

  // Arm 3: Cross-image RO page -> hoists, records CodePage, and sets SkipDiskCache + HasNonDiskCacheableInline.
  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0SameImage = false;
  Env.SyscallHandler.ROQueryCount = 0;
  Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.CodeAddr(0), 0, true, false,
                                                              FEXCore::Frontend::Decoder::UnitKind::Whole, 0);
  auto CompileRes = Env.Impl()->CompileCode(Env.Thread, Env.CodeAddr(0), 0);
  CHECK(Env.SyscallHandler.ROQueryCount == 1);
  CHECK(CompileRes.CompiledCode.SkipDiskCache);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->HasNonDiskCacheableInline);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
  Env.Thread->CPUBackend->Recycle(std::move(CompileRes.CompiledCode));
}

TEST_CASE("ReadOnlyLICM - Non-header .rdata branch threshold (ucomiss; ja) hoists cleanly") {
  ROLICMTestEnv Env(/*Is64Bit=*/true);

  const float Eps = 10.0f;
  const float Cap = 10.0f;
  std::memcpy(Env.DataBuf + 0, &Eps, sizeof(float));
  std::memcpy(Env.DataBuf + 4, &Cap, sizeof(float));
  REQUIRE(mprotect(Env.DataBuf, 4096, PROT_READ) == 0);

  auto* InArr = reinterpret_cast<float*>(Env.WorkBuf);
  auto* OutArr = reinterpret_cast<float*>(Env.WorkBuf + 256);
  const std::array<float, 6> Inputs {20.0f, 25.0f, 3.0f, 5.0f, 15.0f, 12.0f};
  std::memcpy(InArr, Inputs.data(), sizeof(Inputs));

  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xF3, 0x0F, 0x10, 0x04, 0x8F}); // movss xmm0, [rdi + rcx*4]
  Code.insert(Code.end(), {0xF6, 0xC1, 0x01});             // test cl, 1
  const size_t JzDispPos = Code.size() + 1;
  Code.insert(Code.end(), {0x74, 0x00}); // jz .store
  // Non-header block:
  Code.insert(Code.end(), {0x0F, 0x2E, 0x05}); // ucomiss xmm0, [rip + eps]
  EmitRipDisp32(Code, Base, Env.DataAddr(0));
  const size_t JbeDispPos = Code.size() + 1;
  Code.insert(Code.end(), {0x76, 0x00});             // jbe .store
  Code.insert(Code.end(), {0xF3, 0x0F, 0x10, 0x05}); // movss xmm0, [rip + cap]
  EmitRipDisp32(Code, Base, Env.DataAddr(4));
  const size_t StoreOff = Code.size();
  Code[JzDispPos] = static_cast<uint8_t>(StoreOff - (JzDispPos + 1));
  Code[JbeDispPos] = static_cast<uint8_t>(StoreOff - (JbeDispPos + 1));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x11, 0x04, 0x8E}); // movss [rsi + rcx*4], xmm0
  Code.insert(Code.end(), {0x48, 0xFF, 0xC1});             // inc rcx
  Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)}); // jne .loop
  Code.push_back(0xC3);                                           // ret
  Env.WriteCodeVec(0, Code);

  Env.SyscallHandler.ROQueryCount = 0;
  REQUIRE(Env.CompileAt(0) != 0);
  CHECK(Env.SyscallHandler.ROQueryCount == 1);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));

#ifdef VIXL_DISASSEMBLER
  const auto Stats = MeasureLoopBody(Env.Capture.Lines);
  REQUIRE(Stats.LoopLoads == 1); // Only [rdi + rcx*4]; eps and cap both hoisted out of non-header blocks!
#endif

#ifdef VIXL_SIMULATOR
  Env.RunGuest(0, Env.WorkAddr(0), Env.WorkAddr(256), Inputs.size());
  // Even indices bypass clamp; odd indices > 10.0f clamp to 10.0f.
  CHECK(OutArr[0] == 20.0f);
  CHECK(OutArr[1] == 10.0f);
  CHECK(OutArr[2] == 3.0f);
  CHECK(OutArr[3] == 5.0f);
  CHECK(OutArr[4] == 15.0f);
  CHECK(OutArr[5] == 10.0f);
#endif
}

TEST_CASE("ReadOnlyLICM - 32-bit/WOW64 [abs32] .rdata load hoists across storing loop") {
  ROLICMTestEnv Env(/*Is64Bit=*/false);

  const float Scale = 3.0f;
  const float Bias = 0.5f;
  std::memcpy(Env.DataBuf + 0, &Scale, sizeof(float));
  std::memcpy(Env.DataBuf + 4, &Bias, sizeof(float));
  REQUIRE(mprotect(Env.DataBuf, 4096, PROT_READ) == 0);

  auto* InArr = reinterpret_cast<float*>(Env.WorkBuf);
  auto* OutArr = reinterpret_cast<float*>(Env.WorkBuf + 256);
  constexpr size_t Count = 6;
  for (size_t i = 0; i < Count; ++i) {
    InArr[i] = static_cast<float>(i + 1);
    OutArr[i] = 0.0f;
  }

  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xF3, 0x0F, 0x10, 0x04, 0x8F}); // movss xmm0, [edi + ecx*4]
  Code.insert(Code.end(), {0xF3, 0x0F, 0x59, 0x05});       // mulss xmm0, [abs32_scale]
  AppendU32(Code, static_cast<uint32_t>(Env.DataAddr(0)));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x58, 0x05}); // addss xmm0, [abs32_bias]
  AppendU32(Code, static_cast<uint32_t>(Env.DataAddr(4)));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x11, 0x04, 0x8E}); // movss [esi + ecx*4], xmm0
  Code.push_back(0x41);                                    // inc ecx (32-bit)
  Code.insert(Code.end(), {0x39, 0xD1});                   // cmp ecx, edx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)}); // jne .loop
  Code.push_back(0xC3);                                           // ret
  Env.WriteCodeVec(0, Code);

  Env.SyscallHandler.ROQueryCount = 0;
  REQUIRE(Env.CompileAt(0) != 0);
  CHECK(Env.SyscallHandler.ROQueryCount == 1);
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));

#ifdef VIXL_DISASSEMBLER
  const auto Stats = MeasureLoopBody(Env.Capture.Lines);
  REQUIRE(Stats.LoopStores >= 1);
  REQUIRE(Stats.LoopLoads == Stats.LoopStores); // Only [edi + ecx*4] per iteration; both [abs32] .rdata loads hoisted!
#endif

#ifdef VIXL_SIMULATOR
  Env.RunGuest(0, Env.WorkAddr(0), Env.WorkAddr(256), Count);
  for (size_t i = 0; i < Count; ++i) {
    CHECK(OutArr[i] == InArr[i] * Scale + Bias);
  }
#endif
}

TEST_CASE("ReadOnlyLICM - mprotect(RW) invalidates hoisted block and observes mutated value") {
  ROLICMTestEnv Env(/*Is64Bit=*/true);

  float Val = 2.0f;
  std::memcpy(Env.DataBuf, &Val, sizeof(float));
  REQUIRE(mprotect(Env.DataBuf, 4096, PROT_READ) == 0);

  auto* InArr = reinterpret_cast<float*>(Env.WorkBuf);
  auto* OutArr = reinterpret_cast<float*>(Env.WorkBuf + 256);
  constexpr size_t Count = 4;
  for (size_t i = 0; i < Count; ++i) {
    InArr[i] = static_cast<float>(i + 1);
  }

  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xF3, 0x0F, 0x10, 0x04, 0x8F}); // movss xmm0, [rdi + rcx*4]
  Code.insert(Code.end(), {0xF3, 0x0F, 0x59, 0x05});       // mulss xmm0, [rip + val]
  EmitRipDisp32(Code, Base, Env.DataAddr(0));
  Code.insert(Code.end(), {0xF3, 0x0F, 0x11, 0x04, 0x8E}); // movss [rsi + rcx*4], xmm0
  Code.insert(Code.end(), {0x48, 0xFF, 0xC1});             // inc rcx
  Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)}); // jne .loop
  Code.push_back(0xC3);                                           // ret
  Env.WriteCodeVec(0, Code);

  // Compile while DataPage0 is RO -> hoists and records DataPage0 in CodePages / LookupCache.
  const uintptr_t FirstHostCode = Env.CompileAt(0);
  REQUIRE(FirstHostCode != 0);
  REQUIRE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
  const auto ROStats = MeasureLoopBody(Env.Capture.Lines);
  REQUIRE(ROStats.LoopStores >= 1);
  REQUIRE(ROStats.LoopLoads == ROStats.LoopStores);
#endif
#ifdef VIXL_SIMULATOR
  Env.RunGuest(0, Env.WorkAddr(0), Env.WorkAddr(256), Count);
  for (size_t i = 0; i < Count; ++i) {
    CHECK(OutArr[i] == InArr[i] * 2.0f);
  }
#endif

  // Simulate mprotect(DataPage0, 4096, PROT_READ | PROT_WRITE) + SMC range invalidation of DataPage0 ONLY!
  REQUIRE(mprotect(Env.DataBuf, 4096, PROT_READ | PROT_WRITE) == 0);
  Env.SyscallHandler.Page0ReadOnly = false;
  {
    auto Lock = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
    Env.CTX->InvalidateCodeBuffersCodeRange(Env.SyscallHandler.DataPage0, FEXCore::Utils::FEX_PAGE_SIZE);
    Env.CTX->InvalidateThreadCachedCodeRange(Env.Thread, Env.SyscallHandler.DataPage0, FEXCore::Utils::FEX_PAGE_SIZE);
  }
  // Invalidating DataPage0 MUST have evicted the compiled block at CodeAddr(0).
  REQUIRE(Env.Thread->LookupCache->FindBlock(Env.Thread, Env.CodeAddr(0)) == 0);

  // Mutate the constant in place and recompile/execute: must NOT hoist and must observe 5.0f!
  Val = 5.0f;
  std::memcpy(Env.DataBuf, &Val, sizeof(float));
  REQUIRE(Env.CompileAt(0) != 0);
  CHECK_FALSE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
  const auto RWStats = MeasureLoopBody(Env.Capture.Lines);
  REQUIRE(RWStats.LoopStores >= 1);
  REQUIRE(RWStats.LoopLoads == 2 * RWStats.LoopStores);
#endif
#ifdef VIXL_SIMULATOR
  Env.RunGuest(0, Env.WorkAddr(0), Env.WorkAddr(256), Count);
  for (size_t i = 0; i < Count; ++i) {
    CHECK(OutArr[i] == InArr[i] * 5.0f);
  }
#endif
}

TEST_CASE("ReadOnlyLICM - Page-straddling RO+RW load is never hoisted") {
  ROLICMTestEnv Env(/*Is64Bit=*/true);

  const double StraddleConst = 3.5;
  // Offset 4092: 4 bytes in RO DataPage0, 4 bytes in RW DataPage1!
  std::memcpy(Env.DataBuf + 4092, &StraddleConst, sizeof(double));
  REQUIRE(mprotect(Env.DataBuf, 4096, PROT_READ) == 0);
  Env.SyscallHandler.Page0ReadOnly = true;
  Env.SyscallHandler.Page1ReadOnly = false;

  auto* InArr = reinterpret_cast<double*>(Env.WorkBuf);
  auto* OutArr = reinterpret_cast<double*>(Env.WorkBuf + 256);
  constexpr size_t Count = 4;
  for (size_t i = 0; i < Count; ++i) {
    InArr[i] = static_cast<double>(i + 1) * 2.0;
  }

  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xF2, 0x0F, 0x10, 0x04, 0xCF}); // movsd xmm0, [rdi + rcx*8]
  Code.insert(Code.end(), {0xF2, 0x0F, 0x59, 0x05});       // mulsd xmm0, [rip + straddle_double]
  EmitRipDisp32(Code, Base, Env.DataAddr(4092));
  Code.insert(Code.end(), {0xF2, 0x0F, 0x11, 0x04, 0xCE}); // movsd [rsi + rcx*8], xmm0
  Code.insert(Code.end(), {0x48, 0xFF, 0xC1});             // inc rcx
  Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)}); // jne .loop
  Code.push_back(0xC3);                                           // ret
  Env.WriteCodeVec(0, Code);

  REQUIRE(Env.CompileAt(0) != 0);
  const auto* BlockInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  CHECK_FALSE(BlockInfo->CodePages.contains(Env.SyscallHandler.DataPage0));
  CHECK_FALSE(BlockInfo->CodePages.contains(Env.SyscallHandler.DataPage1));
#ifdef VIXL_DISASSEMBLER
  const auto Stats = MeasureLoopBody(Env.Capture.Lines);
  REQUIRE(Stats.LoopStores >= 1);
  REQUIRE(Stats.LoopLoads == 2 * Stats.LoopStores); // Straddling load stays in loop!
#endif
#ifdef VIXL_SIMULATOR
  Env.RunGuest(0, Env.WorkAddr(0), Env.WorkAddr(256), Count);
  for (size_t i = 0; i < Count; ++i) {
    CHECK(OutArr[i] == InArr[i] * StraddleConst);
  }
#endif
}

TEST_CASE("ReadOnlyLICM - Loop containing lowered OP_SWITCHJUMP and .rdata loads compiles, hoists, and executes") {
  ROLICMTestEnv Env(/*Is64Bit=*/true);

  constexpr size_t CaseStride = 0x20;
  constexpr size_t CaseBaseOff = 0x100;
  constexpr size_t LatchOff = 0x1A0;
  constexpr size_t DefaultOff = 0x180;
  constexpr size_t TableOff = 0x100;

  // Store 4 float constants at DataBuf + 0x00..0x0C and 4 relative int32 jump-table entries at DataBuf + 0x100.
  const float CaseConsts[4] {1.0f, 2.0f, 4.0f, 8.0f};
  std::memcpy(Env.DataBuf, CaseConsts, sizeof(CaseConsts));

  const uint64_t TableBase = Env.DataAddr(TableOff);
  for (size_t i = 0; i < 4; ++i) {
    const int32_t Rel = static_cast<int32_t>(static_cast<int64_t>(Env.CodeAddr(CaseBaseOff + i * CaseStride)) - static_cast<int64_t>(TableBase));
    std::memcpy(Env.DataBuf + TableOff + i * 4, &Rel, sizeof(int32_t));
  }
  REQUIRE(mprotect(Env.DataBuf, 4096, PROT_READ) == 0);

  // Entry:
  //   xorps xmm0, xmm0
  //   xor ecx, ecx
  // .loop:
  //   movzx eax, byte ptr [rdi + rcx]
  //   cmp eax, 3
  //   ja .default
  //   lea r8, [rip + table]
  //   movsxd rax, dword ptr [r8 + rax*4]
  //   add rax, r8
  //   jmp rax
  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Head;
  Head.insert(Head.end(), {0x0F, 0x57, 0xC0}); // xorps xmm0, xmm0
  Head.insert(Head.end(), {0x31, 0xC9});       // xor ecx, ecx
  const size_t LoopOff = Head.size();
  Head.insert(Head.end(), {0x0F, 0xB6, 0x04, 0x0F}); // movzx eax, byte ptr [rdi + rcx]
  Head.insert(Head.end(), {0x83, 0xF8, 0x03});       // cmp eax, 3
  const size_t JaDispPos = Head.size() + 2;
  Head.insert(Head.end(), {0x0F, 0x87, 0x00, 0x00, 0x00, 0x00}); // ja rel32 .default
  Head.insert(Head.end(), {0x4C, 0x8D, 0x05});                   // lea r8, [rip + table]
  EmitRipDisp32(Head, Base, TableBase);
  Head.insert(Head.end(), {0x49, 0x63, 0x04, 0x80}); // movsxd rax, dword ptr [r8 + rax*4]
  Head.insert(Head.end(), {0x4C, 0x01, 0xC0});       // add rax, r8
  Head.insert(Head.end(), {0xFF, 0xE0});             // jmp rax
  const int32_t JaRel = static_cast<int32_t>(static_cast<int64_t>(DefaultOff) - static_cast<int64_t>(JaDispPos + 4));
  std::memcpy(Head.data() + JaDispPos, &JaRel, sizeof(int32_t));
  Env.WriteCodeVec(0, Head);

  // Each case i: addss xmm0, [rip + CaseConsts[i]]; jmp .latch
  for (size_t i = 0; i < 4; ++i) {
    const size_t CaseOff = CaseBaseOff + i * CaseStride;
    std::vector<uint8_t> CaseCode;
    CaseCode.insert(CaseCode.end(), {0xF3, 0x0F, 0x58, 0x05}); // addss xmm0, [rip + CaseConsts[i]]
    EmitRipDisp32(CaseCode, Env.CodeAddr(CaseOff), Env.DataAddr(i * 4));
    const int32_t JmpRel = static_cast<int32_t>(static_cast<int64_t>(LatchOff) - static_cast<int64_t>(CaseOff + CaseCode.size() + 5));
    CaseCode.push_back(0xE9);
    AppendI32(CaseCode, JmpRel);
    Env.WriteCodeVec(CaseOff, CaseCode);
  }

  // Default: jmp .latch
  {
    std::vector<uint8_t> DefCode {0xE9};
    const int32_t JmpRel = static_cast<int32_t>(static_cast<int64_t>(LatchOff) - static_cast<int64_t>(DefaultOff + 5));
    AppendI32(DefCode, JmpRel);
    Env.WriteCodeVec(DefaultOff, DefCode);
  }

  // Latch: inc rcx; cmp rcx, rdx; jne .loop; ret
  {
    std::vector<uint8_t> LatchCode;
    LatchCode.insert(LatchCode.end(), {0x48, 0xFF, 0xC1}); // inc rcx
    LatchCode.insert(LatchCode.end(), {0x48, 0x39, 0xD1}); // cmp rcx, rdx
    const int32_t BackRel = static_cast<int32_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(LatchOff + LatchCode.size() + 6));
    LatchCode.insert(LatchCode.end(), {0x0F, 0x85}); // jne rel32 .loop
    AppendI32(LatchCode, BackRel);
    LatchCode.push_back(0xC3); // ret
    Env.WriteCodeVec(LatchOff, LatchCode);
  }

  const std::array<uint8_t, 6> Ops {0, 1, 2, 3, 9, 2}; // 1 + 2 + 4 + 8 + 0 + 4 = 19.0f
  std::memcpy(Env.WorkBuf, Ops.data(), Ops.size());

  REQUIRE(Env.CompileAt(0) != 0);
  const auto* BlockInfo = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  REQUIRE_FALSE(BlockInfo->SwitchTables.empty());
  CHECK(BlockInfo->CodePages.contains(Env.SyscallHandler.DataPage0));

#ifdef VIXL_SIMULATOR
  const auto Sim = Env.RunGuest(0, Env.WorkAddr(0), 0, Ops.size());
  CHECK(Sim.XMM0_f32 == 19.0f);
#endif
}
