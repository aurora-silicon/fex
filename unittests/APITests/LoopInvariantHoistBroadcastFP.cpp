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

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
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
  bool Page0ReadOnly {true};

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
    if (SameImageSection) {
      *SameImageSection = false;
    }
    if (Size == 0 || Address + Size < Address) {
      return false;
    }
    const uint64_t First = Address & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t Last = (Address + Size - 1ULL) & FEXCore::Utils::FEX_PAGE_MASK;
    for (uint64_t P = First;; P += FEXCore::Utils::FEX_PAGE_SIZE) {
      if (P >= ExecBase && P < ExecBase + ExecSize) {
        // Code pages are read-only and same-image.
      } else if (P == DataPage0 && Page0ReadOnly) {
        // DataPage0 is read-only when enabled.
      } else {
        return false;
      }
      if (P == Last) {
        break;
      }
    }
    if (SameImageSection) {
      *SameImageSection = true;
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
  std::vector<uint32_t> ObservedFdivFZ;

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    ++DynamicInstructions;
    if (instr->Mask(vixl::aarch64::FPDataProcessing2SourceMask) == vixl::aarch64::FDIV_s) {
      ObservedFdivFZ.push_back(ReadFpcr().GetFZ());
    }
    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};
#endif

struct LoopSpan {
  size_t Start {};
  size_t End {}; // inclusive
};

std::vector<LoopSpan> FindLoopSpans(const fextl::vector<fextl::string>& Lines) {
  std::vector<LoopSpan> Spans;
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
    const size_t Target = i - InsnDist;
    // Skip cold out-of-line stub resume branches (`b #-0x...` returning to StubCaller + 1,
    // where StubCaller is a forward conditional branch into the stub body).
    if (Line.find("b #-0x") != std::string_view::npos && Target > 0) {
      const std::string_view Prev = Lines[Target - 1];
      if (Prev.find("#+0x") != std::string_view::npos &&
          (Prev.find("cbz") != std::string_view::npos || Prev.find("cbnz") != std::string_view::npos || Prev.find("b.") != std::string_view::npos ||
           Prev.find("tbz") != std::string_view::npos || Prev.find("tbnz") != std::string_view::npos)) {
        continue;
      }
    }
    Spans.push_back({Target, i});
  }
  return Spans;
}

size_t CountInSpan(const fextl::vector<fextl::string>& Lines, LoopSpan Span, std::string_view Needle) {
  size_t Count = 0;
  for (size_t i = Span.Start; i <= Span.End && i < Lines.size(); ++i) {
    if (Lines[i].find(Needle) != std::string_view::npos) {
      ++Count;
    }
  }
  return Count;
}

size_t CountInAllLoops(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  size_t Total = 0;
  for (const auto& Span : FindLoopSpans(Lines)) {
    Total += CountInSpan(Lines, Span, Needle);
  }
  return Total;
}

std::string FormatDisasm(const fextl::vector<fextl::string>& Lines) {
  std::string Out;
  for (size_t i = 0; i < Lines.size(); ++i) {
    Out += std::to_string(i);
    Out += ": ";
    Out.append(Lines[i].data(), Lines[i].size());
    Out += '\n';
  }
  return Out;
}

struct EnvConfig {
  bool SupportsSVE128 {false};
  bool SupportsSVE256 {false};
  bool SupportsAFP {false};
  bool LazyAFP {false};
};

struct BroadcastFPTestEnv {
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
  uint64_t DoneRIP {};
  bool UseSVE256State {false};
  static constexpr size_t CodeBufSize = 4096 * 4;
  static constexpr size_t DataBufSize = 4096 * 2;
  static constexpr size_t WorkBufSize = 4096 * 2;
  static constexpr size_t StackBufSize = 4096 * 2;

  explicit BroadcastFPTestEnv(EnvConfig Cfg = {}) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = Cfg.SupportsAFP;
    HostFeatures.SupportsRPRES = Cfg.SupportsAFP;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = Cfg.SupportsSVE128;
    HostFeatures.ProcessFeatures.SupportsSVE256 = Cfg.SupportsSVE256;
    UseSVE256State = Cfg.SupportsSVE256;
    HostFeatures.SVEVectorLengthInBytes = Cfg.SupportsSVE256 ? 32 : (Cfg.SupportsSVE128 ? 16 : 0);
    HostFeatures.ProcessFeatures.LazyAFP = Cfg.LazyAFP;

    const size_t TotalRegion = CodeBufSize + DataBufSize + WorkBufSize + StackBufSize;
    void* Ptr = mmap(nullptr, TotalRegion, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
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
    SyscallHandler.Page0ReadOnly = true;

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
    CSGDT->L = 1;
    CSGDT->D = 0;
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

  ~BroadcastFPTestEnv() {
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
  struct SimState {
    uint64_t RDI {};
    uint64_t RSI {};
    uint64_t RDX {};
    uint64_t RCX {};
    uint64_t R8 {};
    uint64_t R9 {};
    uint64_t RAX {};
    std::array<std::array<uint64_t, 2>, 16> XMM {};
    std::array<std::array<uint64_t, 2>, 16> YMMHigh {};
  };

  struct SimResult {
    uint64_t RAX {};
    std::array<std::array<uint64_t, 2>, 16> XMM {};
    std::array<std::array<uint64_t, 2>, 16> YMMHigh {};
    uint8_t AFPActive {};
    uint64_t DynamicInstructions {};
    std::vector<uint32_t> ObservedFdivFZ;
  };

  SimResult RunGuest(size_t EntryOffset, const SimState& Init) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->AvxHighDirtyMask = 0xFFFFU;
    Frame->State.mxcsr = 0x1F80;
    Frame->AFPActive = 0;
    Frame->State.rip = CodeAddr(EntryOffset);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = Init.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = Init.RSI;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = Init.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = Init.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = Init.R8;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = Init.R9;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = Init.RAX;
    for (size_t i = 0; i < 16; ++i) {
      if (UseSVE256State) {
        Frame->State.xmm.avx.data[i][0] = Init.XMM[i][0];
        Frame->State.xmm.avx.data[i][1] = Init.XMM[i][1];
        Frame->State.xmm.avx.data[i][2] = Init.YMMHigh[i][0];
        Frame->State.xmm.avx.data[i][3] = Init.YMMHigh[i][1];
      } else {
        Frame->State.xmm.sse.data[i][0] = Init.XMM[i][0];
        Frame->State.xmm.sse.data[i][1] = Init.XMM[i][1];
        Frame->State.avx_high[i][0] = Init.YMMHigh[i][0];
        Frame->State.avx_high[i][1] = Init.YMMHigh[i][1];
      }
    }

    const uint64_t StackTop = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 64);
    std::memcpy(reinterpret_cast<void*>(StackTop), &DoneRIP, sizeof(DoneRIP));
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

    SimResult Res {};
    Res.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    Res.AFPActive = Frame->AFPActive;
    Res.DynamicInstructions = Sim.DynamicInstructions;
    Res.ObservedFdivFZ = std::move(Sim.ObservedFdivFZ);
    for (size_t i = 0; i < 16; ++i) {
      if (UseSVE256State) {
        Res.XMM[i][0] = Frame->State.xmm.avx.data[i][0];
        Res.XMM[i][1] = Frame->State.xmm.avx.data[i][1];
        Res.YMMHigh[i][0] = Frame->State.xmm.avx.data[i][2];
        Res.YMMHigh[i][1] = Frame->State.xmm.avx.data[i][3];
      } else {
        Res.XMM[i][0] = Frame->State.xmm.sse.data[i][0];
        Res.XMM[i][1] = Frame->State.xmm.sse.data[i][1];
        Res.YMMHigh[i][0] = Frame->State.avx_high[i][0];
        Res.YMMHigh[i][1] = Frame->State.avx_high[i][1];
      }
    }
    return Res;
  }
#endif
};

void AppendI32(std::vector<uint8_t>& Buf, int32_t Val) {
  const size_t Pos = Buf.size();
  Buf.resize(Pos + 4);
  std::memcpy(Buf.data() + Pos, &Val, 4);
}

void EmitRipDisp32(std::vector<uint8_t>& Buf, uint64_t CodeBase, uint64_t TargetAddr) {
  const uint64_t NextPC = CodeBase + Buf.size() + 4;
  const int64_t Disp = static_cast<int64_t>(TargetAddr - NextPC);
  REQUIRE(Disp >= INT32_MIN);
  REQUIRE(Disp <= INT32_MAX);
  AppendI32(Buf, static_cast<int32_t>(Disp));
}

void PackF32x4(std::array<uint64_t, 2>& Dst, float a, float b, float c, float d) {
  const float Arr[4] {a, b, c, d};
  std::memcpy(Dst.data(), Arr, sizeof(Arr));
}

std::array<float, 4> UnpackF32x4(const std::array<uint64_t, 2>& Src) {
  std::array<float, 4> Out {};
  std::memcpy(Out.data(), Src.data(), sizeof(Out));
  return Out;
}

std::string AFPActiveOffsetToken() {
  const auto Str = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  return std::string(Str.data(), Str.size());
}
} // namespace

TEST_CASE("LICM Broadcast - .rdata VBroadcastFromMem hoisted on AdvSIMD storing & non-storing loops, blocked on mutable RAM") {
  BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = false});

  const float ScaleF = 1.5f;
  const double BiasD = 0.25;
  const uint32_t MaskI = 0x0001'0003U;
  std::memcpy(Env.DataBuf + 0, &ScaleF, sizeof(ScaleF));
  std::memcpy(Env.DataBuf + 8, &BiasD, sizeof(BiasD));
  std::memcpy(Env.DataBuf + 16, &MaskI, sizeof(MaskI));

  constexpr size_t VecCount = 8;
  auto* InArr = reinterpret_cast<float*>(Env.WorkBuf);
  auto* OutArr = reinterpret_cast<float*>(Env.WorkBuf + 512);
  for (size_t i = 0; i < VecCount * 4; ++i) {
    InArr[i] = static_cast<float>(i + 1) * 0.75f;
    OutArr[i] = 0.0f;
  }

  // Storing loop with vbroadcastss + vpbroadcastq + vpbroadcastd from DataBuf:
  //   xor ecx, ecx
  // .loop:
  //   vbroadcastss xmm1, [rip + ScaleF]
  //   vpbroadcastq xmm2, [rip + BiasD]
  //   vpbroadcastd xmm3, [rip + MaskI]
  //   vmovups      xmm0, [rdi + rcx]
  //   vmulps       xmm0, xmm0, xmm1
  //   vaddpd       xmm0, xmm0, xmm2
  //   vpaddd       xmm0, xmm0, xmm3
  //   vmovups      [rsi + rcx], xmm0
  //   add rcx, 16
  //   cmp rcx, rdx
  //   jne .loop
  //   ret
  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xC4, 0xE2, 0x79, 0x18, 0x0D}); // vbroadcastss xmm1, [rip+disp]
  EmitRipDisp32(Code, Base, Env.DataAddr(0));
  Code.insert(Code.end(), {0xC4, 0xE2, 0x79, 0x59, 0x15}); // vpbroadcastq xmm2, [rip+disp]
  EmitRipDisp32(Code, Base, Env.DataAddr(8));
  Code.insert(Code.end(), {0xC4, 0xE2, 0x79, 0x58, 0x1D}); // vpbroadcastd xmm3, [rip+disp]
  EmitRipDisp32(Code, Base, Env.DataAddr(16));
  Code.insert(Code.end(), {0xC5, 0xF8, 0x10, 0x04, 0x0F}); // vmovups xmm0, [rdi+rcx]
  Code.insert(Code.end(), {0xC5, 0xF8, 0x59, 0xC1});       // vmulps xmm0, xmm0, xmm1
  Code.insert(Code.end(), {0xC5, 0xF9, 0x58, 0xC2});       // vaddpd xmm0, xmm0, xmm2
  Code.insert(Code.end(), {0xC5, 0xF9, 0xFE, 0xC3});       // vpaddd xmm0, xmm0, xmm3
  Code.insert(Code.end(), {0xC5, 0xF8, 0x11, 0x04, 0x0E}); // vmovups [rsi+rcx], xmm0
  Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10});       // add rcx, 16
  Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)}); // jne .loop
  Code.push_back(0xC3);                                           // ret
  Env.WriteCodeVec(0, Code);

  // Arm 1: Mutable RAM -> broadcasts MUST stay inside both the unrolled and epilogue loop bodies.
  Env.SyscallHandler.Page0ReadOnly = false;
  REQUIRE(Env.CompileAt(0) != 0);
  INFO(FormatDisasm(Env.Capture.Lines));
  CHECK_FALSE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
  const auto MutableSpans = FindLoopSpans(Env.Capture.Lines);
  REQUIRE(MutableSpans.size() == 2);
  for (const auto& Span : MutableSpans) {
    CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1r ") >= 3);
  }
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1r ") == 9);
#endif
  std::array<uint32_t, VecCount * 4> ExpectedBits {};
#ifdef VIXL_SIMULATOR
  BroadcastFPTestEnv::SimState Init {};
  Init.RDI = Env.WorkAddr(0);
  Init.RSI = Env.WorkAddr(512);
  Init.RDX = VecCount * 16;
  (void)Env.RunGuest(0, Init);
  std::memcpy(ExpectedBits.data(), OutArr, sizeof(ExpectedBits));
  std::memset(OutArr, 0, sizeof(ExpectedBits));
#endif

  // Arm 2: Read-only .rdata -> all 3 ld1r broadcasts hoisted ONCE before the LoopUnroll guard,
  // shared across both the 2x-unrolled main loop and the epilogue loop with zero in-loop copies.
  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0ReadOnly = true;
  REQUIRE(Env.CompileAt(0) != 0);
  INFO(FormatDisasm(Env.Capture.Lines));
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
  const auto ROSpans = FindLoopSpans(Env.Capture.Lines);
  REQUIRE(ROSpans.size() == 2);
  for (const auto& Span : ROSpans) {
    CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1r ") == 0);
  }
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1r ") == 0);
  CHECK(CountContaining(Env.Capture.Lines, "ld1r ") == 3);
#endif
#ifdef VIXL_SIMULATOR
  (void)Env.RunGuest(0, Init);
  std::array<uint32_t, VecCount * 4> ActualBits {};
  std::memcpy(ActualBits.data(), OutArr, sizeof(ActualBits));
  CHECK(ActualBits == ExpectedBits);
#endif

  // Non-storing accumulator loop with vbroadcastss:
  const size_t AccOff = 256;
  const uint64_t AccBase = Env.CodeAddr(AccOff);
  std::vector<uint8_t> AccCode;
  AccCode.insert(AccCode.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t AccLoop = AccCode.size();
  AccCode.insert(AccCode.end(), {0xC4, 0xE2, 0x79, 0x18, 0x0D}); // vbroadcastss xmm1, [rip+ScaleF]
  EmitRipDisp32(AccCode, AccBase, Env.DataAddr(0));
  AccCode.insert(AccCode.end(), {0xC5, 0xF8, 0x58, 0xC1}); // vaddps xmm0, xmm0, xmm1
  AccCode.insert(AccCode.end(), {0x48, 0x83, 0xC1, 0x10}); // add rcx, 16
  AccCode.insert(AccCode.end(), {0x48, 0x39, 0xD1});       // cmp rcx, rdx
  const int8_t AccRel = static_cast<int8_t>(static_cast<int64_t>(AccLoop) - static_cast<int64_t>(AccCode.size() + 2));
  AccCode.insert(AccCode.end(), {0x75, static_cast<uint8_t>(AccRel)});
  AccCode.push_back(0xC3);
  Env.WriteCodeVec(AccOff, AccCode);

  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0ReadOnly = false;
  REQUIRE(Env.CompileAt(AccOff) != 0);
#ifdef VIXL_DISASSEMBLER
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1r ") >= 1);
#endif
#ifdef VIXL_SIMULATOR
  BroadcastFPTestEnv::SimState AccInit {};
  AccInit.RDX = 128; // 8 iterations
  const auto AccRWRes = Env.RunGuest(AccOff, AccInit);
#endif

  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0ReadOnly = true;
  REQUIRE(Env.CompileAt(AccOff) != 0);
  INFO(FormatDisasm(Env.Capture.Lines));
#ifdef VIXL_DISASSEMBLER
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1r ") == 0);
  CHECK(CountContaining(Env.Capture.Lines, "ld1r ") >= 1);
#endif
#ifdef VIXL_SIMULATOR
  const auto AccRes = Env.RunGuest(AccOff, AccInit);
  const auto Lanes = UnpackF32x4(AccRes.XMM[0]);
  for (int i = 0; i < 4; ++i) {
    CHECK(Lanes[i] == 12.0f);
  }
  CHECK(AccRes.DynamicInstructions < AccRWRes.DynamicInstructions);
#endif
}

TEST_CASE("LICM Broadcast - .rdata SVE256 VBroadcastFromMem hoisted, blocked on mutable RAM") {
  BroadcastFPTestEnv Env({.SupportsSVE128 = true, .SupportsSVE256 = true, .SupportsAFP = false});

  const float ScaleF = 2.25f;
  const double BiasD = -1.5;
  std::memcpy(Env.DataBuf + 0, &ScaleF, sizeof(ScaleF));
  std::memcpy(Env.DataBuf + 8, &BiasD, sizeof(BiasD));

  auto* InArr = reinterpret_cast<float*>(Env.WorkBuf);
  auto* OutArr = reinterpret_cast<float*>(Env.WorkBuf + 512);
  constexpr size_t VecCount = 4;
  for (size_t i = 0; i < VecCount * 8; ++i) {
    InArr[i] = static_cast<float>(i + 1) * 0.5f;
  }

  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xC4, 0xE2, 0x7D, 0x18, 0x0D}); // vbroadcastss ymm1, [rip+ScaleF]
  EmitRipDisp32(Code, Base, Env.DataAddr(0));
  Code.insert(Code.end(), {0xC4, 0xE2, 0x7D, 0x19, 0x15}); // vbroadcastsd ymm2, [rip+BiasD]
  EmitRipDisp32(Code, Base, Env.DataAddr(8));
  Code.insert(Code.end(), {0xC5, 0xFC, 0x10, 0x04, 0x0F}); // vmovups ymm0, [rdi+rcx]
  Code.insert(Code.end(), {0xC5, 0xFC, 0x59, 0xC1});       // vmulps ymm0, ymm0, ymm1
  Code.insert(Code.end(), {0xC5, 0xFD, 0x58, 0xC2});       // vaddpd ymm0, ymm0, ymm2
  Code.insert(Code.end(), {0xC5, 0xFC, 0x11, 0x04, 0x0E}); // vmovups [rsi+rcx], ymm0
  Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x20});       // add rcx, 32
  Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
  Code.push_back(0xC3);
  Env.WriteCodeVec(0, Code);

  // Mutable RAM: stays in loop (unrolled + epilogue loops keep ld1rw/ld1rd inside loop bodies).
  Env.SyscallHandler.Page0ReadOnly = false;
  REQUIRE(Env.CompileAt(0) != 0);
#ifdef VIXL_DISASSEMBLER
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1rw ") >= 1);
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1rd ") >= 1);
#endif
  std::array<uint32_t, VecCount * 8> ExpectedBits {};
#ifdef VIXL_SIMULATOR
  BroadcastFPTestEnv::SimState Init {};
  Init.RDI = Env.WorkAddr(0);
  Init.RSI = Env.WorkAddr(512);
  Init.RDX = VecCount * 32;
  (void)Env.RunGuest(0, Init);
  std::memcpy(ExpectedBits.data(), OutArr, sizeof(ExpectedBits));
  std::memset(OutArr, 0, sizeof(ExpectedBits));
#endif

  // Read-only .rdata: both SVE broadcasts hoisted once before guard (shared across main + epilogue loops).
  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0ReadOnly = true;
  REQUIRE(Env.CompileAt(0) != 0);
  INFO(FormatDisasm(Env.Capture.Lines));
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1rw ") == 0);
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1rd ") == 0);
  CHECK(CountContaining(Env.Capture.Lines, "ld1rw ") == 1);
  CHECK(CountContaining(Env.Capture.Lines, "ld1rd ") == 1);
#endif
#ifdef VIXL_SIMULATOR
  const auto RORes = Env.RunGuest(0, Init);
  (void)RORes;
  std::array<uint32_t, VecCount * 8> ActualBits {};
  std::memcpy(ActualBits.data(), OutArr, sizeof(ActualBits));
  CHECK(ActualBits == ExpectedBits);
#endif

  // Non-storing SVE256 accumulator loop: hoisting eliminates per-iteration ld1rw + reduces dynamic insns.
  const size_t AccOff = 256;
  const uint64_t AccBase = Env.CodeAddr(AccOff);
  std::vector<uint8_t> AccCode;
  AccCode.insert(AccCode.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t AccLoop = AccCode.size();
  AccCode.insert(AccCode.end(), {0xC4, 0xE2, 0x7D, 0x18, 0x0D}); // vbroadcastss ymm1, [rip+ScaleF]
  EmitRipDisp32(AccCode, AccBase, Env.DataAddr(0));
  AccCode.insert(AccCode.end(), {0xC5, 0xFC, 0x58, 0xC1}); // vaddps ymm0, ymm0, ymm1
  AccCode.insert(AccCode.end(), {0x48, 0x83, 0xC1, 0x20}); // add rcx, 32
  AccCode.insert(AccCode.end(), {0x48, 0x39, 0xD1});       // cmp rcx, rdx
  const int8_t AccRel = static_cast<int8_t>(static_cast<int64_t>(AccLoop) - static_cast<int64_t>(AccCode.size() + 2));
  AccCode.insert(AccCode.end(), {0x75, static_cast<uint8_t>(AccRel)});
  AccCode.push_back(0xC3);
  Env.WriteCodeVec(AccOff, AccCode);

  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0ReadOnly = false;
  REQUIRE(Env.CompileAt(AccOff) != 0);
#ifdef VIXL_DISASSEMBLER
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1rw ") >= 1);
#endif
#ifdef VIXL_SIMULATOR
  BroadcastFPTestEnv::SimState AccInit {};
  AccInit.RDX = 32 * 8; // 8 iterations
  const auto AccRWRes = Env.RunGuest(AccOff, AccInit);
#endif

  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0ReadOnly = true;
  REQUIRE(Env.CompileAt(AccOff) != 0);
#ifdef VIXL_DISASSEMBLER
  CHECK(CountInAllLoops(Env.Capture.Lines, "ld1rw ") == 0);
  CHECK(CountContaining(Env.Capture.Lines, "ld1rw ") == 1);
#endif
#ifdef VIXL_SIMULATOR
  const auto AccRORes = Env.RunGuest(AccOff, AccInit);
  CHECK(UnpackF32x4(AccRORes.XMM[0])[0] == 8.0f * ScaleF);
  CHECK(AccRORes.DynamicInstructions < AccRWRes.DynamicInstructions);
#endif
}

TEST_CASE("LICM VLoadVectorExtend - .rdata vpmovzxbq (AdvSIMD) and vpmovzxbd/vpmovsxwd (SVE128) hoisted, blocked on mutable RAM") {
  SECTION("AdvSIMD vpmovzxbq from .rdata") {
    BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = false});

    const uint8_t Pair[2] {0x2A, 0xD7};
    std::memcpy(Env.DataBuf + 0, Pair, sizeof(Pair));

    const uint64_t Base = Env.CodeAddr(0);
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC4, 0xE2, 0x79, 0x32, 0x0D}); // vpmovzxbq xmm1, word ptr [rip+Pair]
    EmitRipDisp32(Code, Base, Env.DataAddr(0));
    Code.insert(Code.end(), {0xC5, 0xF9, 0xD4, 0xC1});       // vpaddq xmm0, xmm0, xmm1
    Code.insert(Code.end(), {0xC5, 0xF8, 0x11, 0x04, 0x0E}); // vmovups [rsi+rcx], xmm0
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10});       // add rcx, 16
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    Env.SyscallHandler.Page0ReadOnly = false;
    REQUIRE(Env.CompileAt(0) != 0);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "ldr h") >= 1);
#endif

    Env.InvalidateAllCode();
    Env.SyscallHandler.Page0ReadOnly = true;
    REQUIRE(Env.CompileAt(0) != 0);
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "ldr h") == 0);
    CHECK(CountContaining(Env.Capture.Lines, "ldr h") >= 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    Init.RSI = Env.WorkAddr(0);
    Init.RDX = 64; // 4 iterations
    const auto Res = Env.RunGuest(0, Init);
    CHECK(Res.XMM[0][0] == 4ULL * 0x2AULL);
    CHECK(Res.XMM[0][1] == 4ULL * 0xD7ULL);
#endif
  }

  SECTION("SVE128 vpmovzxbd and vpmovsxwd from .rdata") {
    BroadcastFPTestEnv Env({.SupportsSVE128 = true, .SupportsSVE256 = false, .SupportsAFP = false});

    const uint8_t Bytes4[4] {1, 2, 200, 255};
    const int16_t Words4[4] {-10, 20, -300, 400};
    std::memcpy(Env.DataBuf + 0, Bytes4, sizeof(Bytes4));
    std::memcpy(Env.DataBuf + 16, Words4, sizeof(Words4));

    const uint64_t Base = Env.CodeAddr(0);
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC4, 0xE2, 0x79, 0x31, 0x0D}); // vpmovzxbd xmm1, dword ptr [rip+Bytes4]
    EmitRipDisp32(Code, Base, Env.DataAddr(0));
    Code.insert(Code.end(), {0xC4, 0xE2, 0x79, 0x23, 0x15}); // vpmovsxwd xmm2, qword ptr [rip+Words4]
    EmitRipDisp32(Code, Base, Env.DataAddr(16));
    Code.insert(Code.end(), {0xC5, 0xF9, 0xFE, 0xC1});       // vpaddd xmm0, xmm0, xmm1
    Code.insert(Code.end(), {0xC5, 0xF9, 0xFE, 0xC2});       // vpaddd xmm0, xmm0, xmm2
    Code.insert(Code.end(), {0xC5, 0xF8, 0x11, 0x04, 0x0E}); // vmovups [rsi+rcx], xmm0
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10});       // add rcx, 16
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    Env.SyscallHandler.Page0ReadOnly = false;
    REQUIRE(Env.CompileAt(0) != 0);
    INFO(FormatDisasm(Env.Capture.Lines));
#ifdef VIXL_DISASSEMBLER
    const auto MutableSpans = FindLoopSpans(Env.Capture.Lines);
    REQUIRE(MutableSpans.size() == 2);
    for (const auto& Span : MutableSpans) {
      CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1b ") >= 1);
      CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1sh ") >= 1);
    }
    CHECK(CountInAllLoops(Env.Capture.Lines, "ld1b ") == 5);
    CHECK(CountInAllLoops(Env.Capture.Lines, "ld1sh ") == 5);
#endif

    Env.InvalidateAllCode();
    Env.SyscallHandler.Page0ReadOnly = true;
    REQUIRE(Env.CompileAt(0) != 0);
    INFO(FormatDisasm(Env.Capture.Lines));
    CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
    const auto ROSpans = FindLoopSpans(Env.Capture.Lines);
    REQUIRE(ROSpans.size() == 2);
    for (const auto& Span : ROSpans) {
      CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1b ") == 0);
      CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1sh ") == 0);
    }
    CHECK(CountInAllLoops(Env.Capture.Lines, "ld1b ") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "ld1sh ") == 0);
    CHECK(CountContaining(Env.Capture.Lines, "ld1b ") == 1);
    CHECK(CountContaining(Env.Capture.Lines, "ld1sh ") == 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    Init.RSI = Env.WorkAddr(0);
    Init.RDX = 64; // 4 iterations
    const auto Res = Env.RunGuest(0, Init);
    int32_t Lanes[4] {};
    std::memcpy(Lanes, Res.XMM[0].data(), sizeof(Lanes));
    for (int i = 0; i < 4; ++i) {
      CHECK(Lanes[i] == 4 * (static_cast<int32_t>(Bytes4[i]) + static_cast<int32_t>(Words4[i])));
    }
#endif
  }
}

TEST_CASE("LICM FP - Loop-invariant vdivps, vsqrtps, vcvtsi2ss, vcvtdq2ps, vfmadd213ps, vmaxps, vminps, vcmpltps hoisted with bit-exact "
          "results") {
  BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = false});

  SECTION("Packed vdivps + vsqrtps hoisted out of hot storing loop") {
    //   xor ecx, ecx
    // .loop:
    //   vdivps  xmm3, xmm1, xmm2
    //   vsqrtps xmm4, xmm3
    //   vaddps  xmm0, xmm0, xmm4
    //   vmovaps [rsi + rcx], xmm0
    //   add rcx, 16
    //   cmp rcx, rdx
    //   jne .loop
    //   ret
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9});
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC5, 0xF0, 0x5E, 0xDA});       // vdivps xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xF8, 0x51, 0xE3});       // vsqrtps xmm4, xmm3
    Code.insert(Code.end(), {0xC5, 0xF8, 0x58, 0xC4});       // vaddps xmm0, xmm0, xmm4
    Code.insert(Code.end(), {0xC5, 0xF8, 0x29, 0x04, 0x0E}); // vmovaps [rsi+rcx], xmm0
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10});       // add rcx, 16
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
    INFO(FormatDisasm(Env.Capture.Lines));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "fdiv ") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "fsqrt ") == 0);
    CHECK(CountContaining(Env.Capture.Lines, "fdiv ") >= 1);
    CHECK(CountContaining(Env.Capture.Lines, "fsqrt ") >= 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    PackF32x4(Init.XMM[0], 0.0f, 1.0f, -2.0f, 0.5f);
    PackF32x4(Init.XMM[1], 16.0f, 9.0f, 25.0f, 100.0f);
    PackF32x4(Init.XMM[2], 4.0f, 1.0f, 4.0f, 4.0f);
    Init.RSI = Env.WorkAddr(0);
    Init.RDX = 16 * 5;
    const auto Res = Env.RunGuest(0, Init);
    const auto Got = UnpackF32x4(Res.XMM[0]);
    const float Init0[4] {0.0f, 1.0f, -2.0f, 0.5f};
    const float Step[4] {std::sqrt(16.0f / 4.0f), std::sqrt(9.0f / 1.0f), std::sqrt(25.0f / 4.0f), std::sqrt(100.0f / 4.0f)};
    for (int i = 0; i < 4; ++i) {
      float Expected = Init0[i];
      for (int it = 0; it < 5; ++it) {
        Expected += Step[i];
      }
      CHECK(std::bit_cast<uint32_t>(Got[i]) == std::bit_cast<uint32_t>(Expected));
    }
#endif
  }

  SECTION("Scalar vdivss + vsqrtss + vcvtsi2ss + vfmadd213ss + packed vcvtdq2ps + vfmadd213ps + vmaxps/vminps/vcmpltps") {
    //   xor ecx, ecx
    // .loop:
    //   vcvtdq2ps   xmm4, xmm5
    //   vfmadd213ps xmm4, xmm1, xmm2
    //   vmaxps      xmm4, xmm4, xmm2
    //   vminps      xmm4, xmm4, xmm1
    //   vcmpltps    xmm6, xmm4, xmm1
    //   vandps      xmm4, xmm4, xmm6
    //   vaddps      xmm0, xmm0, xmm4
    //   vcvtsi2ss   xmm3, xmm1, r8d
    //   vdivss      xmm3, xmm3, xmm2
    //   vsqrtss     xmm3, xmm1, xmm3
    //   vfmadd213ss xmm3, xmm1, xmm2
    //   vaddss      xmm0, xmm0, xmm3
    //   add rcx, 16
    //   cmp rcx, rdx
    //   jne .loop
    //   ret
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9});
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC5, 0xF8, 0x5B, 0xE5});       // vcvtdq2ps xmm4, xmm5
    Code.insert(Code.end(), {0xC4, 0xE2, 0x71, 0xA8, 0xE2}); // vfmadd213ps xmm4, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xD8, 0x5F, 0xE2});       // vmaxps xmm4, xmm4, xmm2
    Code.insert(Code.end(), {0xC5, 0xD8, 0x5D, 0xE1});       // vminps xmm4, xmm4, xmm1
    Code.insert(Code.end(), {0xC5, 0xD8, 0xC2, 0xF1, 0x01}); // vcmpltps xmm6, xmm4, xmm1
    Code.insert(Code.end(), {0xC5, 0xD8, 0x54, 0xE6});       // vandps xmm4, xmm4, xmm6
    Code.insert(Code.end(), {0xC5, 0xF8, 0x58, 0xC4});       // vaddps xmm0, xmm0, xmm4
    Code.insert(Code.end(), {0xC4, 0xC1, 0x72, 0x2A, 0xD8}); // vcvtsi2ss xmm3, xmm1, r8d
    Code.insert(Code.end(), {0xC5, 0xE2, 0x5E, 0xDA});       // vdivss xmm3, xmm3, xmm2
    Code.insert(Code.end(), {0xC5, 0xF2, 0x51, 0xDB});       // vsqrtss xmm3, xmm1, xmm3
    Code.insert(Code.end(), {0xC4, 0xE2, 0x71, 0xA9, 0xDA}); // vfmadd213ss xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xFA, 0x58, 0xC3});       // vaddss xmm0, xmm0, xmm3
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10});       // add rcx, 16
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
    INFO(FormatDisasm(Env.Capture.Lines));
#ifdef VIXL_DISASSEMBLER
    const auto Spans = FindLoopSpans(Env.Capture.Lines);
    REQUIRE(Spans.size() == 2);
    for (const auto& Span : Spans) {
      CHECK(CountInSpan(Env.Capture.Lines, Span, "fdiv ") == 0);
      CHECK(CountInSpan(Env.Capture.Lines, Span, "fsqrt ") == 0);
    }
    CHECK(CountInAllLoops(Env.Capture.Lines, "scvtf ") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "fdiv ") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "fsqrt ") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "fmla ") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "fmadd ") == 0);
    CHECK(CountContaining(Env.Capture.Lines, "scvtf ") >= 2);
    CHECK(CountContaining(Env.Capture.Lines, "fdiv ") == 1);
    CHECK(CountContaining(Env.Capture.Lines, "fsqrt ") == 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    PackF32x4(Init.XMM[0], 0.0f, 0.0f, 0.0f, 0.0f);
    PackF32x4(Init.XMM[1], 10.0f, 10.0f, 10.0f, 10.0f);
    PackF32x4(Init.XMM[2], 2.0f, 2.0f, 2.0f, 2.0f);
    const int32_t Ints[4] {0, -1, 1, 2};
    std::memcpy(Init.XMM[5].data(), Ints, sizeof(Ints));
    Init.R8 = 32;
    Init.RDX = 16 * 4; // 4 iterations
    const auto Res = Env.RunGuest(0, Init);
    const auto Got = UnpackF32x4(Res.XMM[0]);

    // Lane reference calculation:
    // xmm4 = clamp(fma(float(Ints), 10.0f, 2.0f), min=2.0f, max=10.0f), masked by (< 10.0f)
    // Ints={0, -1, 1, 2} -> fma={2, -8, 12, 22} -> max(,2)={2, 2, 12, 22} -> min(,10)={2, 2, 10, 10}
    // (< 10) -> {2, 2, 0, 0}.
    // Scalar xmm3 = fma(sqrt(32.0f / 2.0f), 10.0f, 2.0f) = 4.0f * 10.0f + 2.0f = 42.0f.
    CHECK(Got[0] == 4.0f * (2.0f + 42.0f));
    CHECK(Got[1] == 4.0f * 2.0f);
    CHECK(Got[2] == 0.0f);
    CHECK(Got[3] == 0.0f);
#endif
  }

  SECTION("Special IEEE-754 values (-0.0, NaN, Inf, subnormal) preserved bit-exactly") {
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9});
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC5, 0xF0, 0x5E, 0xDA});       // vdivps xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xF8, 0x29, 0x1C, 0x0E}); // vmovaps [rsi+rcx], xmm3
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10});       // add rcx, 16
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "fdiv ") == 0);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    const uint32_t NumBits[4] {0x8000'0000U, 0x0000'0001U, 0x7FC1'2345U, 0x3F80'0000U}; // -0.0, subnormal, qNaN, +1.0
    const uint32_t DenBits[4] {0x3F80'0000U, 0x4000'0000U, 0x3F80'0000U, 0x8000'0000U}; // +1.0, +2.0, +1.0, -0.0
    std::memcpy(Init.XMM[1].data(), NumBits, sizeof(NumBits));
    std::memcpy(Init.XMM[2].data(), DenBits, sizeof(DenBits));
    Init.RSI = Env.WorkAddr(0);
    Init.RDX = 32;
    Env.RunGuest(0, Init);

    uint32_t Out0[4] {};
    uint32_t Out1[4] {};
    std::memcpy(Out0, Env.WorkBuf + 0, sizeof(Out0));
    std::memcpy(Out1, Env.WorkBuf + 16, sizeof(Out1));
    CHECK(Out0[0] == 0x8000'0000U);                  // -0.0 / +1.0 = -0.0
    CHECK(Out0[1] == 0x0000'0000U);                  // smallest subnormal / 2.0 underflows to +0.0 (RN)
    CHECK((Out0[2] & 0x7FC0'0000U) == 0x7FC0'0000U); // NaN preserved
    CHECK(Out0[3] == 0xFF80'0000U);                  // +1.0 / -0.0 = -Inf
    CHECK(std::memcmp(Out0, Out1, sizeof(Out0)) == 0);
#endif
  }
}

TEST_CASE("LICM FP - Rounding-mode mutations block FP LICM while still allowing .rdata broadcast LICM") {
  BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = false});

  SECTION("ldmxcsr inside loop blocks vdivss hoisting and yields distinct per-iteration rounded results; .rdata broadcast still hoists") {
    const float ConstBcast = 2.0f;
    std::memcpy(Env.DataBuf + 0, &ConstBcast, sizeof(ConstBcast));

    auto* MxcsrArr = reinterpret_cast<uint32_t*>(Env.WorkBuf + 0);
    // Toggle both rounding mode (bits [14:13]) and FTZ (bit 15 = 0x8000): VIXL simulator models
    // FPCR.FZ (bit 24) while hardware models both RMode and FZ. Dividing 2^-126 by 2.0f yields
    // exact subnormal 2^-127 (0x00400000) when FZ=0 and flushes to +0.0 (0x00000000) when FZ=1.
    MxcsrArr[0] = 0x1F80U | 0x4000U;           // FZ=0, +Inf
    MxcsrArr[1] = 0x1F80U | 0x8000U | 0x2000U; // FZ=1, -Inf
    MxcsrArr[2] = 0x1F80U | 0x4000U;           // FZ=0, +Inf
    MxcsrArr[3] = 0x1F80U | 0x8000U | 0x2000U; // FZ=1, -Inf

    //   xor ecx, ecx
    // .loop:
    //   ldmxcsr      [rdi + rcx*4]
    //   vbroadcastss xmm4, [rip + ConstBcast]
    //   vdivss       xmm3, xmm1, xmm2
    //   movss        [rsi + rcx*4], xmm3
    //   vaddps       xmm0, xmm0, xmm4
    //   inc rcx
    //   cmp rcx, rdx
    //   jne .loop
    //   ret
    const uint64_t Base = Env.CodeAddr(0);
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9});
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0x0F, 0xAE, 0x14, 0x8F});       // ldmxcsr [rdi+rcx*4]
    Code.insert(Code.end(), {0xC4, 0xE2, 0x79, 0x18, 0x25}); // vbroadcastss xmm4, [rip+ConstBcast]
    EmitRipDisp32(Code, Base, Env.DataAddr(0));
    Code.insert(Code.end(), {0xC5, 0xF2, 0x5E, 0xDA});       // vdivss xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xF3, 0x0F, 0x11, 0x1C, 0x8E}); // movss [rsi+rcx*4], xmm3
    Code.insert(Code.end(), {0xC5, 0xF8, 0x58, 0xC4});       // vaddps xmm0, xmm0, xmm4
    Code.insert(Code.end(), {0x48, 0xFF, 0xC1});             // inc rcx
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "fdiv ") >= 1);
    CHECK(CountInAllLoops(Env.Capture.Lines, "ld1r ") == 0);
    CHECK(CountContaining(Env.Capture.Lines, "ld1r ") >= 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    const uint32_t SmallestNormal = 0x0080'0000U; // 2^-126
    PackF32x4(Init.XMM[1], std::bit_cast<float>(SmallestNormal), 0.0f, 0.0f, 0.0f);
    PackF32x4(Init.XMM[2], 2.0f, 0.0f, 0.0f, 0.0f);
    Init.RDI = Env.WorkAddr(0);
    Init.RSI = Env.WorkAddr(256);
    Init.RDX = 4;
    const auto Res = Env.RunGuest(0, Init);
    // Verify dynamically that fdiv executed once per iteration under the live per-iteration FPCR.FZ
    // updated by ldmxcsr (0, 1, 0, 1) rather than being hoisted before the loop.
    REQUIRE(Res.ObservedFdivFZ.size() == 4);
    CHECK(Res.ObservedFdivFZ == std::vector<uint32_t> {0U, 1U, 0U, 1U});
    CHECK(UnpackF32x4(Res.XMM[0])[0] == 8.0f);
#endif
  }

  SECTION("PushRoundingMode/PopRoundingMode (vcvtps2ph) inside loop blocks FP LICM") {
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9});
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC4, 0xE3, 0x79, 0x1D, 0xEC, 0x00}); // vcvtps2ph xmm4, xmm5, 0 (Push/PopRoundingMode)
    Code.insert(Code.end(), {0xC5, 0xF2, 0x5E, 0xDA});             // vdivss xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xFA, 0x58, 0xC3});             // vaddss xmm0, xmm0, xmm3
    Code.insert(Code.end(), {0xC5, 0xFA, 0x58, 0xC4});             // vaddss xmm0, xmm0, xmm4
    Code.insert(Code.end(), {0x48, 0xFF, 0xC1});                   // inc rcx
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});                   // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "fdiv ") >= 1);
#endif
  }

  SECTION("Nested loop: outer ldmxcsr prevents outer-hoist promotion of inner hoisted vdivss") {
    auto* MxcsrArr = reinterpret_cast<uint32_t*>(Env.WorkBuf + 0);
    MxcsrArr[0] = 0x1F80U | 0x4000U;           // FZ=0, +Inf
    MxcsrArr[1] = 0x1F80U | 0x8000U | 0x2000U; // FZ=1, -Inf

    // Outer loop r9 in [0, r8):
    //   ldmxcsr [rdi + r9*4]
    //   vxorps xmm0, xmm0, xmm0
    //   xor ecx, ecx
    // .inner:
    //   vdivss xmm3, xmm1, xmm2
    //   vaddss xmm0, xmm0, xmm3
    //   inc rcx
    //   cmp rcx, rdx
    //   jne .inner
    //   movss [rsi + r9*4], xmm0
    //   add r9, 1
    //   cmp r9, r8
    //   jne .outer
    //   ret
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x45, 0x31, 0xC9}); // xor r9d, r9d
    const size_t OuterOff = Code.size();
    Code.insert(Code.end(), {0x42, 0x0F, 0xAE, 0x14, 0x8F}); // ldmxcsr [rdi+r9*4]
    Code.insert(Code.end(), {0xC5, 0xF8, 0x57, 0xC0});       // vxorps xmm0, xmm0, xmm0
    Code.insert(Code.end(), {0x31, 0xC9});                   // xor ecx, ecx
    const size_t InnerOff = Code.size();
    Code.insert(Code.end(), {0xC5, 0xF2, 0x5E, 0xDA}); // vdivss xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xFA, 0x58, 0xC3}); // vaddss xmm0, xmm0, xmm3
    Code.insert(Code.end(), {0x48, 0xFF, 0xC1});       // inc rcx
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});       // cmp rcx, rdx
    const int8_t InnerRel = static_cast<int8_t>(static_cast<int64_t>(InnerOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(InnerRel)});
    Code.insert(Code.end(), {0xF3, 0x42, 0x0F, 0x11, 0x04, 0x8E}); // movss [rsi+r9*4], xmm0
    Code.insert(Code.end(), {0x49, 0x83, 0xC1, 0x01});             // add r9, 1
    Code.insert(Code.end(), {0x4D, 0x39, 0xC1});                   // cmp r9, r8
    const int8_t OuterRel = static_cast<int8_t>(static_cast<int64_t>(OuterOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(OuterRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
#ifdef VIXL_DISASSEMBLER
    // Inner loop must hoist fdiv to the inner preheader (still inside outer loop), NEVER outside outer loop.
    const auto Spans = FindLoopSpans(Env.Capture.Lines);
    REQUIRE(Spans.size() >= 2);
    const auto InnerSpan =
      *std::min_element(Spans.begin(), Spans.end(), [](LoopSpan A, LoopSpan B) { return (A.End - A.Start) < (B.End - B.Start); });
    const auto OuterSpan =
      *std::max_element(Spans.begin(), Spans.end(), [](LoopSpan A, LoopSpan B) { return (A.End - A.Start) < (B.End - B.Start); });
    CHECK(CountInSpan(Env.Capture.Lines, InnerSpan, "fdiv ") == 0);
    CHECK(CountInSpan(Env.Capture.Lines, OuterSpan, "fdiv ") == 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    const uint32_t SmallestNormal = 0x0080'0000U; // 2^-126
    PackF32x4(Init.XMM[1], std::bit_cast<float>(SmallestNormal), 0.0f, 0.0f, 0.0f);
    PackF32x4(Init.XMM[2], 2.0f, 0.0f, 0.0f, 0.0f);
    Init.RDI = Env.WorkAddr(0);
    Init.RSI = Env.WorkAddr(256);
    Init.RDX = 3; // 3 inner iterations per outer iteration
    Init.R8 = 2;  // 2 outer iterations
    const auto Res = Env.RunGuest(0, Init);
    // fdiv MUST be hoisted out of the 3-iter inner loop (2 total fdivs, not 6),
    // yet MUST NOT be promoted out of the outer loop (observes outer FPCR.FZ = 0 then 1).
    REQUIRE(Res.ObservedFdivFZ.size() == 2);
    CHECK(Res.ObservedFdivFZ == std::vector<uint32_t> {0U, 1U});
#endif
  }
}

TEST_CASE("LICM FP - LazyAFP 0-trip safety, guarded diamond shared hoisting, and high FPR pressure without spills") {
  SECTION("0-trip loop with LazyAFP keeps AFP inactive on 0-trip path and checks once before loop on non-zero trips") {
    BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = true, .LazyAFP = true});

    //   test rdx, rdx
    //   jz .done
    //   xor ecx, ecx
    // .loop:
    //   vdivps xmm3, xmm1, xmm2
    //   vaddps xmm0, xmm0, xmm3
    //   add rcx, 16
    //   cmp rcx, rdx
    //   jne .loop
    // .done:
    //   ret
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x48, 0x85, 0xD2}); // test rdx, rdx
    const size_t JzPatchPos = Code.size() + 1;
    Code.insert(Code.end(), {0x74, 0x00}); // jz .done
    Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC5, 0xF0, 0x5E, 0xDA}); // vdivps xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xF8, 0x58, 0xC3}); // vaddps xmm0, xmm0, xmm3
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10}); // add rcx, 16
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});       // cmp rcx, rdx
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    const size_t DoneOff = Code.size();
    Code[JzPatchPos] = static_cast<uint8_t>(DoneOff - (JzPatchPos + 1));
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
    INFO(FormatDisasm(Env.Capture.Lines));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "fdiv ") == 0);
    CHECK(CountContaining(Env.Capture.Lines, "fdiv ") >= 1);
    // Zero AFPActive checks inside loop bodies, and exactly one guard before entering the loop.
    CHECK(CountInAllLoops(Env.Capture.Lines, AFPActiveOffsetToken()) == 0);
    CHECK(CountContaining(Env.Capture.Lines, std::string("ldrb w0, ") + AFPActiveOffsetToken()) == 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState ZeroInit {};
    PackF32x4(ZeroInit.XMM[0], 7.0f, 8.0f, 9.0f, 10.0f);
    PackF32x4(ZeroInit.XMM[1], 12.0f, 12.0f, 12.0f, 12.0f);
    PackF32x4(ZeroInit.XMM[2], 3.0f, 3.0f, 3.0f, 3.0f);
    ZeroInit.RDX = 0;
    const auto ZeroRes = Env.RunGuest(0, ZeroInit);
    CHECK(ZeroRes.AFPActive == 0);
    CHECK(UnpackF32x4(ZeroRes.XMM[0])[0] == 7.0f);

    BroadcastFPTestEnv::SimState PosInit = ZeroInit;
    PosInit.RDX = 48; // 3 iterations
    const auto PosRes = Env.RunGuest(0, PosInit);
    CHECK(PosRes.AFPActive == 1);
    CHECK(UnpackF32x4(PosRes.XMM[0])[0] == 7.0f + 3.0f * 4.0f);
#endif
  }

  SECTION("Guarded diamond shares hoisted divps, .rdata pmovzxbq, and cvtdq2ps across main and epilogue loops") {
    BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = false});

    const uint8_t BonusBytes[2] {2, 3};
    std::memcpy(Env.DataBuf + 0, BonusBytes, sizeof(BonusBytes));

    // Entry block -> Guard block (non-entry!) -> {L1 (.main), L2 (.epi)} diamond.
    // Variable strides (r8=2, r9=1) keep LoopUnrollPass from splitting L1/L2, and pure SSE ops
    // avoid AVXHighPromotion split blocks so Phase 1 directly shares one hoisted divps, one
    // hoisted .rdata pmovzxbq (VLoadVectorExtend), and one chained cvtdq2ps before Guard.
    //   test rdx, rdx
    //   jz   .done
    // .guard:
    //   cmp  rdx, 4
    //   jb   .epi
    // .main:
    //   movaps   xmm3, xmm1
    //   divps    xmm3, xmm2
    //   addps    xmm0, xmm3
    //   pmovzxbq xmm4, word ptr [rip + BonusBytes]
    //   cvtdq2ps xmm4, xmm4
    //   addps    xmm0, xmm4
    //   sub  rdx, r8
    //   cmp  rdx, 4
    //   jae  .main
    // .epi:
    //   movaps   xmm3, xmm1
    //   divps    xmm3, xmm2
    //   addps    xmm0, xmm3
    //   pmovzxbq xmm4, word ptr [rip + BonusBytes]
    //   cvtdq2ps xmm4, xmm4
    //   addps    xmm0, xmm4
    //   sub  rdx, r9
    //   jne  .epi
    // .done:
    //   ret
    const uint64_t Base = Env.CodeAddr(0);
    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x48, 0x85, 0xD2}); // test rdx, rdx
    const size_t JzPatchPos = Code.size() + 1;
    Code.insert(Code.end(), {0x74, 0x00});             // jz .done
    Code.insert(Code.end(), {0x48, 0x83, 0xFA, 0x04}); // cmp rdx, 4
    const size_t JbPatchPos = Code.size() + 1;
    Code.insert(Code.end(), {0x72, 0x00}); // jb .epi
    const size_t MainOff = Code.size();
    Code.insert(Code.end(), {0x0F, 0x28, 0xD9});             // movaps xmm3, xmm1
    Code.insert(Code.end(), {0x0F, 0x5E, 0xDA});             // divps xmm3, xmm2
    Code.insert(Code.end(), {0x0F, 0x58, 0xC3});             // addps xmm0, xmm3
    Code.insert(Code.end(), {0x66, 0x0F, 0x38, 0x32, 0x25}); // pmovzxbq xmm4, word ptr [rip+BonusBytes]
    EmitRipDisp32(Code, Base, Env.DataAddr(0));
    Code.insert(Code.end(), {0x0F, 0x5B, 0xE4});       // cvtdq2ps xmm4, xmm4
    Code.insert(Code.end(), {0x0F, 0x58, 0xC4});       // addps xmm0, xmm4
    Code.insert(Code.end(), {0x4C, 0x29, 0xC2});       // sub rdx, r8
    Code.insert(Code.end(), {0x48, 0x83, 0xFA, 0x04}); // cmp rdx, 4
    const int8_t MainRel = static_cast<int8_t>(static_cast<int64_t>(MainOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x73, static_cast<uint8_t>(MainRel)}); // jae .main
    const size_t EpiOff = Code.size();
    Code[JbPatchPos] = static_cast<uint8_t>(EpiOff - (JbPatchPos + 1));
    Code.insert(Code.end(), {0x0F, 0x28, 0xD9});             // movaps xmm3, xmm1
    Code.insert(Code.end(), {0x0F, 0x5E, 0xDA});             // divps xmm3, xmm2
    Code.insert(Code.end(), {0x0F, 0x58, 0xC3});             // addps xmm0, xmm3
    Code.insert(Code.end(), {0x66, 0x0F, 0x38, 0x32, 0x25}); // pmovzxbq xmm4, word ptr [rip+BonusBytes]
    EmitRipDisp32(Code, Base, Env.DataAddr(0));
    Code.insert(Code.end(), {0x0F, 0x5B, 0xE4}); // cvtdq2ps xmm4, xmm4
    Code.insert(Code.end(), {0x0F, 0x58, 0xC4}); // addps xmm0, xmm4
    Code.insert(Code.end(), {0x4C, 0x29, 0xCA}); // sub rdx, r9
    const int8_t EpiRel = static_cast<int8_t>(static_cast<int64_t>(EpiOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(EpiRel)}); // jne .epi
    const size_t DoneOff = Code.size();
    Code[JzPatchPos] = static_cast<uint8_t>(DoneOff - (JzPatchPos + 1));
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
    INFO(FormatDisasm(Env.Capture.Lines));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "fdiv ") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "ldr h") == 0);
    CHECK(CountInAllLoops(Env.Capture.Lines, "scvtf ") == 0);
    CHECK(CountContaining(Env.Capture.Lines, "fdiv ") == 1);
    CHECK(CountContaining(Env.Capture.Lines, "ldr h") == 1);
    CHECK(CountContaining(Env.Capture.Lines, "scvtf ") == 1);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    PackF32x4(Init.XMM[1], 10.0f, 10.0f, 10.0f, 10.0f);
    PackF32x4(Init.XMM[2], 4.0f, 4.0f, 4.0f, 4.0f);
    Init.R8 = 2;
    Init.R9 = 1;
    // Per iter: lane 0 adds 10/4 + 2 = 4.5, lane 2 adds 10/4 + 3 = 5.5.
    // Epilogue-only path (rdx = 2 -> 2 iters).
    Init.RDX = 2;
    const auto EpiOnly = UnpackF32x4(Env.RunGuest(0, Init).XMM[0]);
    CHECK(EpiOnly[0] == 9.0f);
    CHECK(EpiOnly[2] == 11.0f);
    // Main + epilogue path (rdx = 7 -> main: 7->5->3 (2 iters), epi: 3->2->1->0 (3 iters), total 5 iters).
    Init.RDX = 7;
    const auto MainAndEpi = UnpackF32x4(Env.RunGuest(0, Init).XMM[0]);
    CHECK(MainAndEpi[0] == 22.5f);
    CHECK(MainAndEpi[2] == 27.5f);
#endif
  }

  SECTION("High FPR pressure loop avoids stack spills while executing bit-exactly") {
    BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = false});

    std::vector<uint8_t> Code;
    Code.insert(Code.end(), {0x31, 0xC9});
    const size_t LoopOff = Code.size();
    Code.insert(Code.end(), {0xC5, 0xF0, 0x5E, 0xDA}); // vdivps xmm3, xmm1, xmm2
    Code.insert(Code.end(), {0xC5, 0xC0, 0x58, 0xFB}); // vaddps xmm7, xmm7, xmm3
    Code.insert(Code.end(), {0xC5, 0x38, 0x58, 0xC3}); // vaddps xmm8, xmm8, xmm3
    Code.insert(Code.end(), {0xC5, 0x30, 0x58, 0xCB}); // vaddps xmm9, xmm9, xmm3
    Code.insert(Code.end(), {0xC5, 0x28, 0x58, 0xD3}); // vaddps xmm10, xmm10, xmm3
    Code.insert(Code.end(), {0xC5, 0x20, 0x58, 0xDB}); // vaddps xmm11, xmm11, xmm3
    Code.insert(Code.end(), {0xC5, 0x18, 0x58, 0xE3}); // vaddps xmm12, xmm12, xmm3
    Code.insert(Code.end(), {0xC5, 0x10, 0x58, 0xEB}); // vaddps xmm13, xmm13, xmm3
    Code.insert(Code.end(), {0xC5, 0x08, 0x58, 0xF3}); // vaddps xmm14, xmm14, xmm3
    Code.insert(Code.end(), {0xC5, 0x00, 0x58, 0xFB}); // vaddps xmm15, xmm15, xmm3
    Code.insert(Code.end(), {0xC5, 0xF8, 0x29, 0x3C, 0x0E});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0x44, 0x0E, 0x10});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0x4C, 0x0E, 0x20});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0x54, 0x0E, 0x30});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0x5C, 0x0E, 0x40});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0x64, 0x0E, 0x50});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0x6C, 0x0E, 0x60});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0x74, 0x0E, 0x70});
    Code.insert(Code.end(), {0xC5, 0x78, 0x29, 0xBC, 0x0E, 0x80, 0x00, 0x00, 0x00});
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x10});
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});
    const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
    Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)});
    Code.push_back(0xC3);
    Env.WriteCodeVec(0, Code);

    REQUIRE(Env.CompileAt(0) != 0);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountInAllLoops(Env.Capture.Lines, "[sp") == 0);
#endif
#ifdef VIXL_SIMULATOR
    BroadcastFPTestEnv::SimState Init {};
    PackF32x4(Init.XMM[1], 15.0f, 15.0f, 15.0f, 15.0f);
    PackF32x4(Init.XMM[2], 3.0f, 3.0f, 3.0f, 3.0f);
    Init.RSI = Env.WorkAddr(0);
    Init.RDX = 48; // 3 iterations
    const auto Res = Env.RunGuest(0, Init);
    for (int r = 7; r <= 15; ++r) {
      CHECK(UnpackF32x4(Res.XMM[r])[0] == 15.0f);
    }
#endif
  }
}

TEST_CASE("LICM + LoopUnroll + AVXHighPromotion - 256-bit AVX2 unrolled loops share hoisted invariants across pinned bridges") {
  BroadcastFPTestEnv Env({.SupportsSVE128 = false, .SupportsSVE256 = false, .SupportsAFP = false});

  const float DivisorF = 4.0f;
  std::memcpy(Env.DataBuf + 0, &DivisorF, sizeof(DivisorF));

  // 256-bit AVX2 storing loop on !SupportsSVE256:
  //   - LoopUnroll splits into an unrolled main loop (L1) + epilogue loop (L2) behind Guard G.
  //   - AVXHighPromotion inserts entry/exit bridges (B_entry1, B_exit1, B_entry2) with
  //     NumPinnedFPRs > 0 for YMM upper-half promotion while G stays unpinned (0/0).
  //   - LoopInvariantHoist Phase 1 looks through those bridges and hoists the shared .rdata
  //     broadcast + vdivps + vsqrtps chain ONCE before G (never duplicated per loop).
  //
  //   xor ecx, ecx
  // .loop:
  //   vbroadcastss ymm1, dword ptr [rip + DivisorF]
  //   vdivps       ymm3, ymm2, ymm1
  //   vsqrtps      ymm3, ymm3
  //   vaddps       ymm0, ymm0, ymm3
  //   vmovups      ymmword ptr [rsi + rcx], ymm0
  //   add rcx, 32
  //   cmp rcx, rdx
  //   jne .loop
  //   ret
  const uint64_t Base = Env.CodeAddr(0);
  std::vector<uint8_t> Code;
  Code.insert(Code.end(), {0x31, 0xC9}); // xor ecx, ecx
  const size_t LoopOff = Code.size();
  Code.insert(Code.end(), {0xC4, 0xE2, 0x7D, 0x18, 0x0D}); // vbroadcastss ymm1, [rip+DivisorF]
  EmitRipDisp32(Code, Base, Env.DataAddr(0));
  Code.insert(Code.end(), {0xC5, 0xEC, 0x5E, 0xD9});       // vdivps ymm3, ymm2, ymm1
  Code.insert(Code.end(), {0xC5, 0xFC, 0x51, 0xDB});       // vsqrtps ymm3, ymm3
  Code.insert(Code.end(), {0xC5, 0xFC, 0x58, 0xC3});       // vaddps ymm0, ymm0, ymm3
  Code.insert(Code.end(), {0xC5, 0xFC, 0x11, 0x04, 0x0E}); // vmovups [rsi+rcx], ymm0
  Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x20});       // add rcx, 32
  Code.insert(Code.end(), {0x48, 0x39, 0xD1});             // cmp rcx, rdx
  const int8_t BackRel = static_cast<int8_t>(static_cast<int64_t>(LoopOff) - static_cast<int64_t>(Code.size() + 2));
  Code.insert(Code.end(), {0x75, static_cast<uint8_t>(BackRel)}); // jne .loop
  Code.push_back(0xC3);                                           // ret
  Env.WriteCodeVec(0, Code);

  // Arm 1: Read-only .rdata -> broadcast + fdiv + fsqrt hoisted ONCE before Guard across pinned bridges.
  Env.SyscallHandler.Page0ReadOnly = true;
  REQUIRE(Env.CompileAt(0) != 0);
  INFO(FormatDisasm(Env.Capture.Lines));
  CHECK(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
  const auto ROSpans = FindLoopSpans(Env.Capture.Lines);
  REQUIRE(ROSpans.size() == 2);
  for (const auto& Span : ROSpans) {
    CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1r ") == 0);
    CHECK(CountInSpan(Env.Capture.Lines, Span, "fdiv ") == 0);
    CHECK(CountInSpan(Env.Capture.Lines, Span, "fsqrt ") == 0);
    CHECK(CountInSpan(Env.Capture.Lines, Span, "[sp") == 0);
  }
  CHECK(CountContaining(Env.Capture.Lines, "ld1r ") == 1);
  // 256-bit AdvSIMD decomposes ymm into low + high 128-bit lanes: low lane is hoisted once
  // before Guard (Phase 1) and high lane (which reads AVXHighPromotion's per-loop pinned FPR)
  // is hoisted into each loop's preheader via PrePinnedRef (Phase 2), leaving 0 inside all loops.
  CHECK(CountContaining(Env.Capture.Lines, "fdiv ") <= 3);
  CHECK(CountContaining(Env.Capture.Lines, "fsqrt ") <= 3);
#endif

#ifdef VIXL_SIMULATOR
  auto VerifyTrips = [&](size_t Iters) {
    auto* OutArr = reinterpret_cast<float*>(Env.WorkBuf);
    std::memset(OutArr, 0, Iters * 8 * sizeof(float));

    BroadcastFPTestEnv::SimState Init {};
    PackF32x4(Init.XMM[0], 0.5f, -1.0f, 2.0f, 3.5f);
    PackF32x4(Init.YMMHigh[0], -2.5f, 4.0f, 0.25f, 1.25f);
    PackF32x4(Init.XMM[2], 16.0f, 36.0f, 64.0f, 100.0f);
    PackF32x4(Init.YMMHigh[2], 144.0f, 196.0f, 256.0f, 324.0f);
    Init.RSI = Env.WorkAddr(0);
    Init.RDX = Iters * 32;

    const auto Res = Env.RunGuest(0, Init);
    const auto GotLow = UnpackF32x4(Res.XMM[0]);
    const auto GotHigh = UnpackF32x4(Res.YMMHigh[0]);

    const float Init0[8] {0.5f, -1.0f, 2.0f, 3.5f, -2.5f, 4.0f, 0.25f, 1.25f};
    const float Num[8] {16.0f, 36.0f, 64.0f, 100.0f, 144.0f, 196.0f, 256.0f, 324.0f};
    float Acc[8] {};
    for (int lane = 0; lane < 8; ++lane) {
      Acc[lane] = Init0[lane];
    }
    for (size_t it = 0; it < Iters; ++it) {
      for (int lane = 0; lane < 8; ++lane) {
        Acc[lane] += std::sqrt(Num[lane] / DivisorF);
        CHECK(std::bit_cast<uint32_t>(OutArr[it * 8 + lane]) == std::bit_cast<uint32_t>(Acc[lane]));
      }
    }
    for (int lane = 0; lane < 4; ++lane) {
      CHECK(std::bit_cast<uint32_t>(GotLow[lane]) == std::bit_cast<uint32_t>(Acc[lane]));
      CHECK(std::bit_cast<uint32_t>(GotHigh[lane]) == std::bit_cast<uint32_t>(Acc[lane + 4]));
    }
  };

  // Exercise epilogue-only (1), main-only (2), main+epilogue across B_exit1->B_entry2 (5, 7).
  VerifyTrips(1);
  VerifyTrips(2);
  VerifyTrips(5);
  VerifyTrips(7);
#endif

  // Arm 2: Mutable RAM -> broadcast MUST stay inside both loops (never hoisted across pinned bridges).
  Env.InvalidateAllCode();
  Env.SyscallHandler.Page0ReadOnly = false;
  REQUIRE(Env.CompileAt(0) != 0);
  INFO(FormatDisasm(Env.Capture.Lines));
  CHECK_FALSE(Env.Thread->FrontendDecoder->GetDecodedBlockInfo()->CodePages.contains(Env.SyscallHandler.DataPage0));
#ifdef VIXL_DISASSEMBLER
  const auto MutableSpans = FindLoopSpans(Env.Capture.Lines);
  REQUIRE(MutableSpans.size() == 2);
  for (const auto& Span : MutableSpans) {
    CHECK(CountInSpan(Env.Capture.Lines, Span, "ld1r ") >= 1);
  }
#endif
#ifdef VIXL_SIMULATOR
  VerifyTrips(1);
  VerifyTrips(2);
  VerifyTrips(5);
#endif
}
