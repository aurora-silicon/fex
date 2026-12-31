// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <sys/mman.h>

namespace {
using YmmVal = std::array<uint64_t, 4>;

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct ModeSpec {
  const char* Name;
  bool EnableSVE256;
  bool EnableFlagM;
  bool EnableAPFLG;
};

FEXCore::HostFeatures ProbeNativeHostFeatures() {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  auto Features = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  return Features;
}

bool CanExecuteMode(const FEXCore::HostFeatures& Native, const ModeSpec& Mode) {
#ifdef VIXL_SIMULATOR
  // VIXL simulator supports AdvSIMD, SVE256, and FlagM/FlagM2, but not Apple APFLG.
  return !Mode.EnableAPFLG;
#else
  if (Mode.EnableSVE256 && !Native.SupportsSVE256()) {
    return false;
  }
  if (Mode.EnableFlagM && (!Native.SupportsFlagM || !Native.SupportsFlagM2)) {
    return false;
  }
  if (Mode.EnableAPFLG && !Native.SupportsAPFLG) {
    return false;
  }
  return true;
#endif
}

struct LoopDisasmRange {
  size_t Start {};
  size_t End {};
  bool Found {};
};

LoopDisasmRange FindLoopBodyRange(const fextl::vector<fextl::string>& Lines) {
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
    const auto Res = std::from_chars(Line.data() + HexStart, Line.data() + HexEnd, ByteDist, 16);
    if (Res.ec != std::errc {} || ByteDist == 0 || (ByteDist & 3ULL) != 0) {
      continue;
    }
    const size_t InsnDist = static_cast<size_t>(ByteDist / 4);
    if (InsnDist <= i) {
      return {i - InsnDist, i, true};
    }
  }
  return {};
}

size_t CountInRange(const fextl::vector<fextl::string>& Lines, size_t Start, size_t End, std::string_view Needle) {
  size_t Count = 0;
  for (size_t i = Start; i <= End && i < Lines.size(); ++i) {
    if (Lines[i].find(Needle) != std::string_view::npos) {
      ++Count;
    }
  }
  return Count;
}

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* RegionBuf {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  bool UsesSVE256 {};
  DisasmCapture Capture;

  static constexpr size_t CodeBufSize = 4096 * 2;
  static constexpr size_t DataBufSize = 4096 * 4;
  static constexpr size_t StackBufSize = 4096 * 2;
  static constexpr size_t TotalRegionSize = CodeBufSize + DataBufSize + StackBufSize;

  explicit JITEnv(const ModeSpec& Mode, bool EnableDisasm = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    if (EnableDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    if (Mode.EnableSVE256) {
      HostFeatures.ProcessFeatures.SupportsSVE128 = true;
      HostFeatures.ProcessFeatures.SupportsSVE256 = true;
      HostFeatures.SVEVectorLengthInBytes = 32;
    } else {
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 0;
    }
    HostFeatures.SupportsFlagM = Mode.EnableFlagM;
    HostFeatures.SupportsFlagM2 = Mode.EnableFlagM;
    HostFeatures.SupportsAPFLG = Mode.EnableAPFLG;
    UsesSVE256 = HostFeatures.SupportsSVE256();

    void* Ptr = ::mmap(nullptr, TotalRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    RegionBuf = static_cast<uint8_t*>(Ptr);
    CodeBuf = RegionBuf;
    DataBuf = CodeBuf + CodeBufSize;
    StackBuf = DataBuf + DataBufSize;
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memset(DataBuf, 0, DataBufSize);
    std::memset(StackBuf, 0, StackBufSize);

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
    auto* CS = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CS, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CS, 0xF'FFFFU);
    CS->L = 1;
    CS->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CS);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    // Place StopRIP inside a mapped page (never an unmapped sentinel address).
    StopRIP = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 64);
    RegisterStopMapping();
  }

  ~JITEnv() {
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
      ::munmap(RegionBuf, TotalRegionSize);
    }
    FEXCore::Config::Shutdown();
  }

  void RegisterStopMapping() {
    auto* Cache = Thread->LookupCache.get();
    const uint64_t StopHandler = Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA;
    REQUIRE(StopHandler != 0);
    auto WLk = Cache->AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {StopRIP & FEXCore::Utils::FEX_PAGE_MASK};
    Cache->Shared->AddBlockMapping(StopRIP, Pages, reinterpret_cast<void*>(StopHandler), WLk);
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(CodeBuf);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), CodeBufSize);
    }
    RegisterStopMapping();
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
  }

  void CompileOnly(const fextl::vector<uint8_t>& Bytes) {
    LoadCode(Bytes);
    Capture.Compile(*CTX, Thread, CodeRIP(), 0);
  }

  void SetYmm(uint32_t Reg, const YmmVal& Val) {
    auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      for (size_t i = 0; i < 4; ++i) {
        State.xmm.avx.data[Reg][i] = Val[i];
      }
    } else {
      State.xmm.sse.data[Reg][0] = Val[0];
      State.xmm.sse.data[Reg][1] = Val[1];
      State.avx_high[Reg][0] = Val[2];
      State.avx_high[Reg][1] = Val[3];
      Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Reg);
    }
  }

  YmmVal GetYmm(uint32_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      return {State.xmm.avx.data[Reg][0], State.xmm.avx.data[Reg][1], State.xmm.avx.data[Reg][2], State.xmm.avx.data[Reg][3]};
    }
    return {State.xmm.sse.data[Reg][0], State.xmm.sse.data[Reg][1], State.avx_high[Reg][0], State.avx_high[Reg][1]};
  }

  void ResetRunState(uint64_t RDI = 0, uint64_t RSI = 0, uint64_t RDX = 0, uint64_t RCX = 0, uint64_t R10 = 0x202ULL) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.pf_raw = 1;
    Frame->State.af_raw = 0;

    const uint64_t StackTop = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 256);
    std::memcpy(reinterpret_cast<void*>(StackTop), &StopRIP, sizeof(StopRIP));
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = RSI;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = RCX;
    Frame->State.gregs[FEXCore::X86State::REG_R10] = R10;
    Frame->State.gregs[FEXCore::X86State::REG_R11] = 0;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
  }

  void Execute() {
    CTX->ExecuteThread(Thread);
  }
};

// x86-64 byte encoders (registers 0..7)
void AppendVEX0F38_W0_66(fextl::vector<uint8_t>& Out, bool L256, uint8_t Vvvv, uint8_t Opcode, uint8_t ModRM) {
  Out.push_back(0xC4);
  Out.push_back(0xE2);
  Out.push_back(static_cast<uint8_t>(((~Vvvv & 0xFU) << 3) | (L256 ? 0x04U : 0x00U) | 0x01U));
  Out.push_back(Opcode);
  Out.push_back(ModRM);
}

uint8_t ModRMReg(uint8_t Reg, uint8_t RM) {
  return static_cast<uint8_t>(0xC0U | ((Reg & 7U) << 3) | (RM & 7U));
}

uint8_t ModRMMemRdi(uint8_t Reg) {
  return static_cast<uint8_t>(((Reg & 7U) << 3) | 7U); // [rdi]
}

void AppendVPermilPDReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Ctrl) {
  AppendVEX0F38_W0_66(Out, L256, Src, 0x0D, ModRMReg(Dst, Ctrl));
}

void AppendVPermilPDMemRdi(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX0F38_W0_66(Out, L256, Src, 0x0D, ModRMMemRdi(Dst));
}

void AppendVPermilPSReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Ctrl) {
  AppendVEX0F38_W0_66(Out, L256, Src, 0x0C, ModRMReg(Dst, Ctrl));
}

void AppendVPermilPSMemRdi(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX0F38_W0_66(Out, L256, Src, 0x0C, ModRMMemRdi(Dst));
}

void AppendVPermDReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Idx, uint8_t Src) {
  AppendVEX0F38_W0_66(Out, true, Idx, 0x36, ModRMReg(Dst, Src));
}

void AppendVPermDMemRdi(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Idx) {
  AppendVEX0F38_W0_66(Out, true, Idx, 0x36, ModRMMemRdi(Dst));
}

void AppendVPermPSReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Idx, uint8_t Src) {
  AppendVEX0F38_W0_66(Out, true, Idx, 0x16, ModRMReg(Dst, Src));
}

void AppendVPermPSMemRdi(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Idx) {
  AppendVEX0F38_W0_66(Out, true, Idx, 0x16, ModRMMemRdi(Dst));
}

void AppendPTestReg(fextl::vector<uint8_t>& Out, uint8_t A, uint8_t B) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0x38);
  Out.push_back(0x17);
  Out.push_back(ModRMReg(A, B));
}

void AppendPTestMemRdi(fextl::vector<uint8_t>& Out, uint8_t A) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0x38);
  Out.push_back(0x17);
  Out.push_back(ModRMMemRdi(A));
}

void AppendVPTestReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t A, uint8_t B) {
  AppendVEX0F38_W0_66(Out, L256, 0, 0x17, ModRMReg(A, B));
}

void AppendVPTestMemRdi(fextl::vector<uint8_t>& Out, bool L256, uint8_t A) {
  AppendVEX0F38_W0_66(Out, L256, 0, 0x17, ModRMMemRdi(A));
}

void AppendVTestPSReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t A, uint8_t B) {
  AppendVEX0F38_W0_66(Out, L256, 0, 0x0E, ModRMReg(A, B));
}

void AppendVTestPSMemRdi(fextl::vector<uint8_t>& Out, bool L256, uint8_t A) {
  AppendVEX0F38_W0_66(Out, L256, 0, 0x0E, ModRMMemRdi(A));
}

void AppendVTestPDReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t A, uint8_t B) {
  AppendVEX0F38_W0_66(Out, L256, 0, 0x0F, ModRMReg(A, B));
}

void AppendVTestPDMemRdi(fextl::vector<uint8_t>& Out, bool L256, uint8_t A) {
  AppendVEX0F38_W0_66(Out, L256, 0, 0x0F, ModRMMemRdi(A));
}

// Reference semantics
YmmVal RefVPermilPD(const YmmVal& Src, const YmmVal& Ctrl, bool Is256) {
  YmmVal Out {};
  Out[0] = (Ctrl[0] & 2ULL) ? Src[1] : Src[0];
  Out[1] = (Ctrl[1] & 2ULL) ? Src[1] : Src[0];
  if (Is256) {
    Out[2] = (Ctrl[2] & 2ULL) ? Src[3] : Src[2];
    Out[3] = (Ctrl[3] & 2ULL) ? Src[3] : Src[2];
  }
  return Out;
}

YmmVal RefVPermilPS(const YmmVal& Src, const YmmVal& Ctrl, bool Is256) {
  std::array<uint32_t, 8> S {}, C {}, O {};
  std::memcpy(S.data(), Src.data(), 32);
  std::memcpy(C.data(), Ctrl.data(), 32);
  for (size_t i = 0; i < 4; ++i) {
    O[i] = S[C[i] & 3U];
  }
  if (Is256) {
    for (size_t i = 0; i < 4; ++i) {
      O[4 + i] = S[4 + (C[4 + i] & 3U)];
    }
  }
  YmmVal Out {};
  std::memcpy(Out.data(), O.data(), 32);
  return Out;
}

YmmVal RefVPermD(const YmmVal& Idx, const YmmVal& Src) {
  std::array<uint32_t, 8> I {}, S {}, O {};
  std::memcpy(I.data(), Idx.data(), 32);
  std::memcpy(S.data(), Src.data(), 32);
  for (size_t i = 0; i < 8; ++i) {
    O[i] = S[I[i] & 7U];
  }
  YmmVal Out {};
  std::memcpy(Out.data(), O.data(), 32);
  return Out;
}

enum class VTestKind {
  PTest,
  VPTest128,
  VPTest256,
  VTestPS128,
  VTestPS256,
  VTestPD128,
  VTestPD256,
};

struct ExpectedFlags {
  bool ZF {};
  bool CF {};
};

ExpectedFlags RefVTest(VTestKind Kind, const YmmVal& A, const YmmVal& B) {
  const bool Is256 = (Kind == VTestKind::VPTest256 || Kind == VTestKind::VTestPS256 || Kind == VTestKind::VTestPD256);
  const size_t QWords = Is256 ? 4 : 2;
  uint64_t AndBits = 0;
  uint64_t BicBits = 0;
  if (Kind == VTestKind::PTest || Kind == VTestKind::VPTest128 || Kind == VTestKind::VPTest256) {
    for (size_t i = 0; i < QWords; ++i) {
      AndBits |= (A[i] & B[i]);
      BicBits |= (~A[i] & B[i]);
    }
  } else if (Kind == VTestKind::VTestPS128 || Kind == VTestKind::VTestPS256) {
    constexpr uint64_t Mask32Sign = 0x8000'0000'8000'0000ULL;
    for (size_t i = 0; i < QWords; ++i) {
      AndBits |= (A[i] & B[i] & Mask32Sign);
      BicBits |= (~A[i] & B[i] & Mask32Sign);
    }
  } else {
    constexpr uint64_t Mask64Sign = 0x8000'0000'0000'0000ULL;
    for (size_t i = 0; i < QWords; ++i) {
      AndBits |= (A[i] & B[i] & Mask64Sign);
      BicBits |= (~A[i] & B[i] & Mask64Sign);
    }
  }
  return {AndBits == 0, BicBits == 0};
}

constexpr uint64_t FlagCF = 1ULL << 0;
constexpr uint64_t FlagPF = 1ULL << 2;
constexpr uint64_t FlagAF = 1ULL << 4;
constexpr uint64_t FlagZF = 1ULL << 6;
constexpr uint64_t FlagSF = 1ULL << 7;
constexpr uint64_t FlagOF = 1ULL << 11;
constexpr uint64_t AllArithFlags = FlagCF | FlagPF | FlagAF | FlagZF | FlagSF | FlagOF;

constexpr std::array<ModeSpec, 3> ExecModes {{
  {"AdvSIMD+FlagM", false, true, false},
  {"AdvSIMD-NoFlagM", false, false, false},
  {"SVE256+FlagM", true, true, false},
}};

} // namespace

TEST_CASE("AdvSIMDVPermVTest - VPERMILPD register and memory forms across aliasing and junk control bits") {
  const auto Native = ProbeNativeHostFeatures();

  const YmmVal Src = {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL, 0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL};
  // Include junk bits in bit 0 and bits [63:2] to prove only bit 1 selects the lane.
  const std::array<YmmVal, 6> Controls {{
    {0xFFFF'FFFF'FFFF'FFFDULL, 0x0000'0000'0000'0001ULL, 0xAAAA'AAAA'AAAA'AAA9ULL, 0x5555'5555'5555'5555ULL},
    {0x0000'0000'0000'0002ULL, 0xFFFF'FFFF'FFFF'FFFDULL, 0x8000'0000'0000'0003ULL, 0x7FFF'FFFF'FFFF'FFFCULL},
    {0xFFFF'FFFF'FFFF'FFFDULL, 0x8000'0000'0000'0002ULL, 0x0000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL},
    {0x0000'0000'0000'0003ULL, 0x0000'0000'0000'0002ULL, 0x0000'0000'0000'0002ULL, 0x0000'0000'0000'0003ULL},
    {0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0002ULL, 0x0000'0000'0000'0000ULL},
    {0xDEAD'BEEF'CAFE'BABEULL, 0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3212ULL, 0x1111'2222'3333'4444ULL},
  }};
  const YmmVal Poison = {0xAAAA'AAAA'AAAA'AAAAULL, 0xBBBB'BBBB'BBBB'BBBBULL, 0xCCCC'CCCC'CCCC'CCCCULL, 0xDDDD'DDDD'DDDD'DDDDULL};

  for (const auto& Mode : ExecModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      for (bool Is256 : {false, true}) {
        // Distinct dst, src, ctrl; dst == src; dst == ctrl; src == ctrl; dst == src == ctrl.
        struct AliasCase {
          const char* Label;
          uint8_t Dst, Src, Ctrl;
        };
        constexpr std::array<AliasCase, 5> Cases {{
          {"distinct", 0, 1, 2},
          {"dst==src", 0, 0, 2},
          {"dst==ctrl", 0, 1, 0},
          {"src==ctrl", 0, 1, 1},
          {"dst==src==ctrl", 0, 0, 0},
        }};

        for (const auto& C : Cases) {
          fextl::vector<uint8_t> Code;
          AppendVPermilPDReg(Code, Is256, C.Dst, C.Src, C.Ctrl);
          Code.push_back(0xC3); // ret
          Env.LoadCode(Code);

          for (const auto& Ctrl : Controls) {
            CAPTURE(Is256, C.Label);
            Env.ResetRunState();
            Env.SetYmm(0, Poison);
            Env.SetYmm(1, Poison);
            Env.SetYmm(2, Poison);
            const YmmVal EffSrc = (C.Src == C.Ctrl) ? Ctrl : Src;
            Env.SetYmm(C.Src, EffSrc);
            Env.SetYmm(C.Ctrl, Ctrl);
            Env.Execute();
            CHECK(Env.GetYmm(C.Dst) == RefVPermilPD(EffSrc, Ctrl, Is256));
          }
        }

        // Memory control operand [rdi]
        {
          fextl::vector<uint8_t> Code;
          AppendVPermilPDMemRdi(Code, Is256, 0, 1);
          Code.push_back(0xC3);
          Env.LoadCode(Code);

          for (const auto& Ctrl : Controls) {
            std::memcpy(Env.DataBuf, Ctrl.data(), 32);
            Env.ResetRunState(reinterpret_cast<uint64_t>(Env.DataBuf));
            Env.SetYmm(0, Poison);
            Env.SetYmm(1, Src);
            Env.Execute();
            CHECK(Env.GetYmm(0) == RefVPermilPD(Src, Ctrl, Is256));
          }
        }
      }
    }
  }
}

TEST_CASE("AdvSIMDVPermVTest - VPERMILPS, VPERMD, VPERMPS correctness across all lanes, junk bits, aliasing, and memory") {
  const auto Native = ProbeNativeHostFeatures();

  const YmmVal Src = {0x1111'1111'0000'0000ULL, 0x3333'3333'2222'2222ULL, 0x5555'5555'4444'4444ULL, 0x7777'7777'6666'6666ULL};
  const YmmVal Poison = {0xDEAD'BEEF'DEAD'BEEFULL, 0xCAFE'BABE'CAFE'BABEULL, 0xFEED'FACE'FEED'FACEULL, 0xBAAD'F00D'BAAD'F00DULL};

  auto MakeIdx = [](std::array<uint32_t, 8> Lanes) -> YmmVal {
    YmmVal Out {};
    std::memcpy(Out.data(), Lanes.data(), 32);
    return Out;
  };

  // Include high junk bits in bits [31:3] / [31:2] to ensure proper masking.
  const std::array<YmmVal, 5> Indices {{
    MakeIdx({0xFFFF'FFF8U | 7, 0x8000'0000U | 6, 0x1234'5670U | 5, 0xABCD'EF00U | 4, 0x7FFF'FFF8U | 3, 0x0000'FF00U | 2, 0x5555'5550U | 1,
             0xAAAA'AAA8U | 0}),
    MakeIdx({0, 1, 2, 3, 4, 5, 6, 7}),
    MakeIdx({3, 3, 0, 2, 7, 4, 4, 6}),
    MakeIdx({5, 2, 7, 0, 1, 6, 3, 4}),
    MakeIdx({0xFFFF'FFFCU | 2, 0xFFFF'FFFCU | 1, 0xFFFF'FFFCU | 3, 0xFFFF'FFFCU | 0, 0xFFFF'FFF8U | 7, 0xFFFF'FFF8U | 5, 0xFFFF'FFF8U | 1,
             0xFFFF'FFF8U | 3}),
  }};

  for (const auto& Mode : ExecModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);

      // VPERMILPS XMM & YMM (distinct, dst==src, dst==ctrl, memory)
      for (bool Is256 : {false, true}) {
        for (const auto [Dst, SrcReg, CtrlReg] : std::array<std::array<uint8_t, 3>, 3> {{{0, 1, 2}, {0, 0, 2}, {0, 1, 0}}}) {
          fextl::vector<uint8_t> Code;
          AppendVPermilPSReg(Code, Is256, Dst, SrcReg, CtrlReg);
          Code.push_back(0xC3);
          Env.LoadCode(Code);
          for (const auto& Ctrl : Indices) {
            Env.ResetRunState();
            Env.SetYmm(0, Poison);
            Env.SetYmm(1, Poison);
            Env.SetYmm(2, Poison);
            Env.SetYmm(SrcReg, Src);
            Env.SetYmm(CtrlReg, Ctrl);
            Env.Execute();
            CHECK(Env.GetYmm(Dst) == RefVPermilPS(Src, Ctrl, Is256));
          }
        }
        {
          fextl::vector<uint8_t> Code;
          AppendVPermilPSMemRdi(Code, Is256, 0, 1);
          Code.push_back(0xC3);
          Env.LoadCode(Code);
          for (const auto& Ctrl : Indices) {
            std::memcpy(Env.DataBuf, Ctrl.data(), 32);
            Env.ResetRunState(reinterpret_cast<uint64_t>(Env.DataBuf));
            Env.SetYmm(0, Poison);
            Env.SetYmm(1, Src);
            Env.Execute();
            CHECK(Env.GetYmm(0) == RefVPermilPS(Src, Ctrl, Is256));
          }
        }
      }

      // VPERMD & VPERMPS YMM (distinct, dst==src, dst==idx, idx==src, memory)
      for (bool IsPS : {false, true}) {
        for (const auto [Dst, IdxReg, SrcReg] : std::array<std::array<uint8_t, 3>, 4> {{{0, 1, 2}, {0, 1, 0}, {0, 0, 2}, {0, 1, 1}}}) {
          fextl::vector<uint8_t> Code;
          if (IsPS) {
            AppendVPermPSReg(Code, Dst, IdxReg, SrcReg);
          } else {
            AppendVPermDReg(Code, Dst, IdxReg, SrcReg);
          }
          Code.push_back(0xC3);
          Env.LoadCode(Code);

          for (const auto& Idx : Indices) {
            Env.ResetRunState();
            Env.SetYmm(0, Poison);
            Env.SetYmm(1, Poison);
            Env.SetYmm(2, Poison);
            const YmmVal EffSrc = (IdxReg == SrcReg) ? Idx : Src;
            Env.SetYmm(SrcReg, EffSrc);
            Env.SetYmm(IdxReg, Idx);
            Env.Execute();
            CHECK(Env.GetYmm(Dst) == RefVPermD(Idx, EffSrc));
          }
        }
        {
          fextl::vector<uint8_t> Code;
          if (IsPS) {
            AppendVPermPSMemRdi(Code, 0, 1);
          } else {
            AppendVPermDMemRdi(Code, 0, 1);
          }
          Code.push_back(0xC3);
          Env.LoadCode(Code);
          std::memcpy(Env.DataBuf, Src.data(), 32);
          for (const auto& Idx : Indices) {
            Env.ResetRunState(reinterpret_cast<uint64_t>(Env.DataBuf));
            Env.SetYmm(0, Poison);
            Env.SetYmm(1, Idx);
            Env.Execute();
            CHECK(Env.GetYmm(0) == RefVPermD(Idx, Src));
          }
        }
      }
    }
  }
}

TEST_CASE("AdvSIMDVPermVTest - split VPERMD and VPERMPS use repeated or zero halves") {
  JITEnv Env({"AdvSIMD", false, false, false}, /*EnableDisasm=*/true);
  const YmmVal Table {0x2222222211111111, 0x4444444433333333, 0x6666666655555555, 0x8888888877777777};
  const YmmVal Index {0xFFFFFFFE00000003, 0x0000000780000000, 0x0000000200000005, 0x0000000100000004};
  const YmmVal Replacement {0x0000000500000004, 0x0000000100000002, 0, 0};

  for (bool IsPS : {false, true}) {
    for (uint8_t Dst : {0, 1, 2}) {
      auto Check = [&](fextl::vector<uint8_t> Code, YmmVal Idx, YmmVal Src, size_t Lookups, bool SingleTable) {
        CAPTURE(IsPS, Dst, Lookups, SingleTable);
        if (IsPS) {
          AppendVPermPSReg(Code, Dst, 1, 2);
        } else {
          AppendVPermDReg(Code, Dst, 1, 2);
        }
        Code.push_back(0xC3);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        CHECK(CountContaining(Env.Capture.Lines, "tbl ") == Lookups);
        for (const auto& Line : Env.Capture.Lines) {
          if (Line.find("tbl ") != fextl::string::npos) {
            CHECK((Line.find(".16b, v", Line.find('{')) == fextl::string::npos) == SingleTable);
          }
        }
#endif
        Env.ResetRunState(reinterpret_cast<uint64_t>(Env.DataBuf));
        std::memcpy(Env.DataBuf, Table.data(), 16);
        Env.SetYmm(1, Index);
        Env.SetYmm(2, Table);
        Env.SetYmm(3, Index);
        Env.SetYmm(4, Replacement);
        Env.Execute();
        CHECK(Env.GetYmm(Dst) == RefVPermD(Idx, Src));
      };

      // VBROADCASTI128 ymm2, [rdi] and VMOVDQA xmm2, xmm2 differ for indices 4..7.
      Check({0xC4, 0xE2, 0x7D, 0x5A, 0x17}, Index, {Table[0], Table[1], Table[0], Table[1]}, 2, true);
      Check({0xC5, 0xF9, 0x6F, 0xD2}, Index, {Table[0], Table[1], 0, 0}, 2, true);

      // VINSERTI128 ymm1, ymm3, xmm3, 1. A subsequent write to either half breaks equality.
      fextl::vector<uint8_t> Repeat {0xC4, 0xE3, 0x65, 0x38, 0xCB, 0x01};
      Check(Repeat, {Index[0], Index[1], Index[0], Index[1]}, Table, 1, false);
      auto ReplaceLow = Repeat;
      ReplaceLow.insert(ReplaceLow.end(), {0x0F, 0x28, 0xCC}); // MOVAPS xmm1, xmm4
      Check(ReplaceLow, {Replacement[0], Replacement[1], Index[0], Index[1]}, Table, 2, false);
      Repeat.insert(Repeat.end(), {0xC4, 0xE3, 0x75, 0x38, 0xCC, 0x01}); // VINSERTI128 ymm1, ymm1, xmm4, 1
      Check(Repeat, {Index[0], Index[1], Replacement[0], Replacement[1]}, Table, 2, false);

      // VINSERTI128 ymm1, ymm1, xmm1, 1. The upper half is a load of the same register, until that is written.
      Repeat = {0xC4, 0xE3, 0x75, 0x38, 0xC9, 0x01};
      Check(Repeat, {Index[0], Index[1], Index[0], Index[1]}, Table, 1, false);
      Repeat.insert(Repeat.end(), {0x0F, 0x28, 0xCC}); // MOVAPS xmm1, xmm4
      Check(Repeat, {Replacement[0], Replacement[1], Index[0], Index[1]}, Table, 2, false);
    }
  }

  // Both halves of the table are the same zero, but that is only known for the lower one. The halves of the indices are zero and all-ones.
  for (bool IsPS : {false, true}) {
    CAPTURE(IsPS);
    fextl::vector<uint8_t> Code {
      0xC5, 0xC5, 0xEF, 0xFF,             // VPXOR ymm7, ymm7, ymm7
      0xC5, 0xCD, 0x76, 0xF6,             // VPCMPEQD ymm6, ymm6, ymm6
      0xC4, 0xE3, 0x45, 0x46, 0xFE, 0x30, // VPERM2I128 ymm7, ymm7, ymm6, 0x30
      0xC5, 0xE9, 0xEF, 0xD2,             // VPXOR xmm2, xmm2, xmm2
      0xC4, 0xE3, 0x55, 0x38, 0xEA, 0x01, // VINSERTI128 ymm5, ymm5, xmm2, 1
      0xC4, 0xE3, 0x7D, 0x39, 0xE9, 0x01, // VEXTRACTI128 xmm1, ymm5, 1
      0xC5, 0xF9, 0x6F, 0xD3,             // VMOVDQA xmm2, xmm3
      0xC4, 0xE3, 0x75, 0x46, 0xCD, 0x30, // VPERM2I128 ymm1, ymm1, ymm5, 0x30
    };
    if (IsPS) {
      AppendVPermPSReg(Code, 4, 7, 1);
    } else {
      AppendVPermDReg(Code, 4, 7, 1);
    }
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.ResetRunState();
    Env.SetYmm(3, Table);
    Env.SetYmm(4, Table);
    Env.Execute();
    CHECK(Env.GetYmm(4) == YmmVal {});
  }

  // The final fixed XMM register can form a wrapping table pair with the first scratch register.
  Env.LoadCode({0xC4, 0xC2, 0x75, 0x16, 0xC7, 0xC3}); // VPERMPS ymm0, ymm1, ymm15
  Env.ResetRunState();
  Env.SetYmm(1, Index);
  Env.SetYmm(15, Table);
  Env.Execute();
  CHECK(Env.GetYmm(0) == RefVPermD(Index, Table));
}

TEST_CASE("AdvSIMDVPermVTest - PTEST, VPTEST, VTESTPS, VTESTPD full flag semantics (ZF, CF, SF=OF=PF=AF=0)") {
  const auto Native = ProbeNativeHostFeatures();

  // Construct vectors covering all 4 (ZF, CF) pairs, low-only, high-only, sign-bit-only,
  // non-sign-bit-only, bit-31-set, bit-63-set, and self-test zero/non-zero cases.
  const std::array<YmmVal, 10> Vecs {{
    {0, 0, 0, 0},
    {0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL},
    {0x8000'0000'0000'0000ULL, 0, 0, 0},
    {0x0000'0000'8000'0000ULL, 0, 0, 0},
    {0, 0, 0x8000'0000'0000'0000ULL, 0},
    {0, 0, 0, 0x0000'0000'8000'0000ULL},
    {0x7FFF'FFFF'7FFF'FFFFULL, 0x7FFF'FFFF'7FFF'FFFFULL, 0x7FFF'FFFF'7FFF'FFFFULL, 0x7FFF'FFFF'7FFF'FFFFULL},
    {0x8000'0000'8000'0000ULL, 0x0000'0000'0000'0001ULL, 0x0000'0001'0000'0000ULL, 0x8000'0000'0000'0000ULL},
    {0x0000'0000'0000'0001ULL, 0x8000'0000'0000'0000ULL, 0x0000'0000'8000'0000ULL, 0x0000'0000'0000'0001ULL},
    {0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0001ULL, 0x0000'0000'0000'0000ULL},
  }};

  const std::array<VTestKind, 7> Kinds {{
    VTestKind::PTest,
    VTestKind::VPTest128,
    VTestKind::VPTest256,
    VTestKind::VTestPS128,
    VTestKind::VTestPS256,
    VTestKind::VTestPD128,
    VTestKind::VTestPD256,
  }};

  auto EmitOp = [](fextl::vector<uint8_t>& Code, VTestKind Kind, uint8_t A, uint8_t B, bool MemB) {
    switch (Kind) {
    case VTestKind::PTest: MemB ? AppendPTestMemRdi(Code, A) : AppendPTestReg(Code, A, B); break;
    case VTestKind::VPTest128: MemB ? AppendVPTestMemRdi(Code, false, A) : AppendVPTestReg(Code, false, A, B); break;
    case VTestKind::VPTest256: MemB ? AppendVPTestMemRdi(Code, true, A) : AppendVPTestReg(Code, true, A, B); break;
    case VTestKind::VTestPS128: MemB ? AppendVTestPSMemRdi(Code, false, A) : AppendVTestPSReg(Code, false, A, B); break;
    case VTestKind::VTestPS256: MemB ? AppendVTestPSMemRdi(Code, true, A) : AppendVTestPSReg(Code, true, A, B); break;
    case VTestKind::VTestPD128: MemB ? AppendVTestPDMemRdi(Code, false, A) : AppendVTestPDReg(Code, false, A, B); break;
    case VTestKind::VTestPD256: MemB ? AppendVTestPDMemRdi(Code, true, A) : AppendVTestPDReg(Code, true, A, B); break;
    }
  };

  for (const auto& Mode : ExecModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      for (const auto Kind : Kinds) {
        // 2-op register form (xmm0, xmm1)
        {
          fextl::vector<uint8_t> Code = {0x41, 0x52, 0x9D}; // push r10; popfq (poison all flags)
          EmitOp(Code, Kind, 0, 1, false);
          Code.insert(Code.end(), {0x9C, 0x41, 0x5B, 0xC3}); // pushfq; pop r11; ret
          Env.LoadCode(Code);

          for (size_t i = 0; i < Vecs.size(); ++i) {
            for (size_t j = 0; j < Vecs.size(); ++j) {
              CAPTURE(static_cast<int>(Kind), i, j);
              Env.ResetRunState(0, 0, 0, 0, AllArithFlags | 0x202ULL);
              Env.SetYmm(0, Vecs[i]);
              Env.SetYmm(1, Vecs[j]);
              Env.Execute();
              const auto Exp = RefVTest(Kind, Vecs[i], Vecs[j]);
              const uint64_t ExpectedMask = (Exp.ZF ? FlagZF : 0ULL) | (Exp.CF ? FlagCF : 0ULL);
              const uint64_t Got = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & AllArithFlags;
              CHECK(Got == ExpectedMask);
            }
          }
        }

        // Self-test register form (xmm0, xmm0)
        {
          fextl::vector<uint8_t> Code = {0x41, 0x52, 0x9D};
          EmitOp(Code, Kind, 0, 0, false);
          Code.insert(Code.end(), {0x9C, 0x41, 0x5B, 0xC3});
          Env.LoadCode(Code);

          for (size_t i = 0; i < Vecs.size(); ++i) {
            CAPTURE(static_cast<int>(Kind), i);
            Env.ResetRunState(0, 0, 0, 0, AllArithFlags | 0x202ULL);
            Env.SetYmm(0, Vecs[i]);
            Env.Execute();
            const auto Exp = RefVTest(Kind, Vecs[i], Vecs[i]);
            const uint64_t ExpectedMask = (Exp.ZF ? FlagZF : 0ULL) | (Exp.CF ? FlagCF : 0ULL);
            const uint64_t Got = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & AllArithFlags;
            CHECK(Got == ExpectedMask);
          }
        }

        // Memory operand form (xmm0, [rdi])
        {
          fextl::vector<uint8_t> Code = {0x41, 0x52, 0x9D};
          EmitOp(Code, Kind, 0, 0, true);
          Code.insert(Code.end(), {0x9C, 0x41, 0x5B, 0xC3});
          Env.LoadCode(Code);

          for (size_t i : {size_t {0}, size_t {2}, size_t {6}, size_t {7}, size_t {8}}) {
            for (size_t j : {size_t {0}, size_t {4}, size_t {5}, size_t {7}, size_t {9}}) {
              std::memcpy(Env.DataBuf, Vecs[j].data(), 32);
              Env.ResetRunState(reinterpret_cast<uint64_t>(Env.DataBuf), 0, 0, 0, AllArithFlags | 0x202ULL);
              Env.SetYmm(0, Vecs[i]);
              Env.Execute();
              const auto Exp = RefVTest(Kind, Vecs[i], Vecs[j]);
              const uint64_t ExpectedMask = (Exp.ZF ? FlagZF : 0ULL) | (Exp.CF ? FlagCF : 0ULL);
              const uint64_t Got = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & AllArithFlags;
              CHECK(Got == ExpectedMask);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("AdvSIMDVPermVTest - Dead-flag vector test branches and setcc execution + codegen") {
  const auto Native = ProbeNativeHostFeatures();

  // Pairs hitting all 4 (ZF, CF) combinations for PTEST, VPTEST, VTESTPS, and VTESTPD.
  const std::array<std::pair<YmmVal, YmmVal>, 8> Pairs {{
    {{0, 0, 0, 0}, {0, 0, 0, 0}},
    {{0x8000'0000'8000'0000ULL, 0, 0, 0}, {0x8000'0000'8000'0000ULL, 0, 0, 0}},
    {{0x0000'0000'0000'0000ULL, 0, 0, 0}, {0x8000'0000'8000'0000ULL, 0, 0, 0}},
    {{0x8000'0000'8000'0000ULL, 0, 0, 0}, {0x8000'0000'8000'0000ULL, 0x8000'0000'8000'0000ULL, 0, 0}},
    {{0, 0, 0x8000'0000'8000'0000ULL, 0}, {0, 0, 0x8000'0000'8000'0000ULL, 0}},
    {{0, 0, 0, 0}, {0, 0, 0, 0x8000'0000'8000'0000ULL}},
    {{0, 0, 0x8000'0000'8000'0000ULL, 0}, {0, 0, 0x8000'0000'8000'0000ULL, 0x8000'0000'8000'0000ULL}},
    {{0x0000'0000'0000'0001ULL, 0, 0, 0}, {0x0000'0000'0000'0003ULL, 0, 0, 0}},
  }};

  struct BranchCase {
    const char* Name;
    VTestKind Kind;
    bool SelfTest;
    uint8_t JccOpcode; // 0x74=jz, 0x75=jnz, 0x72=jc, 0x73=jnc
  };
  constexpr std::array<BranchCase, 12> BranchCases {{
    {"ptest; jz", VTestKind::PTest, false, 0x74},
    {"ptest; jnz", VTestKind::PTest, false, 0x75},
    {"ptest; jc", VTestKind::PTest, false, 0x72},
    {"ptest; jnc", VTestKind::PTest, false, 0x73},
    {"ptest self; jz", VTestKind::PTest, true, 0x74},
    {"vptest256; jz", VTestKind::VPTest256, false, 0x74},
    {"vptest256; jc", VTestKind::VPTest256, false, 0x72},
    {"vptest256 self; jz", VTestKind::VPTest256, true, 0x74},
    {"vtestps256; jz", VTestKind::VTestPS256, false, 0x74},
    {"vtestps256; jc", VTestKind::VTestPS256, false, 0x72},
    {"vtestpd256; jz", VTestKind::VTestPD256, false, 0x74},
    {"vtestpd256; jc", VTestKind::VTestPD256, false, 0x72},
  }};

  auto EmitOp = [](fextl::vector<uint8_t>& Code, VTestKind Kind, bool SelfTest) {
    const uint8_t B = SelfTest ? 0 : 1;
    switch (Kind) {
    case VTestKind::PTest: AppendPTestReg(Code, 0, B); break;
    case VTestKind::VPTest128: AppendVPTestReg(Code, false, 0, B); break;
    case VTestKind::VPTest256: AppendVPTestReg(Code, true, 0, B); break;
    case VTestKind::VTestPS128: AppendVTestPSReg(Code, false, 0, B); break;
    case VTestKind::VTestPS256: AppendVTestPSReg(Code, true, 0, B); break;
    case VTestKind::VTestPD128: AppendVTestPDReg(Code, false, 0, B); break;
    case VTestKind::VTestPD256: AppendVTestPDReg(Code, true, 0, B); break;
    }
  };

  for (const auto& Mode : ExecModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      for (const auto& BC : BranchCases) {
        // <vtest>; jcc .taken; xor eax, eax; ret; .taken: xor eax, eax; add eax, 1; ret
        fextl::vector<uint8_t> Code;
        EmitOp(Code, BC.Kind, BC.SelfTest);
        Code.insert(Code.end(), {
                                  BC.JccOpcode,
                                  0x03, // jcc +3 (.taken)
                                  0x31,
                                  0xC0, // xor eax, eax
                                  0xC3, // ret
                                  0x31,
                                  0xC0, // .taken: xor eax, eax
                                  0x83,
                                  0xC0,
                                  0x01, // add eax, 1
                                  0xC3, // ret
                                });
        Env.LoadCode(Code);

        for (const auto& [A, B] : Pairs) {
          CAPTURE(BC.Name);
          const YmmVal EffB = BC.SelfTest ? A : B;
          const auto Exp = RefVTest(BC.Kind, A, EffB);
          bool Taken = false;
          switch (BC.JccOpcode) {
          case 0x74: Taken = Exp.ZF; break;
          case 0x75: Taken = !Exp.ZF; break;
          case 0x72: Taken = Exp.CF; break;
          case 0x73: Taken = !Exp.CF; break;
          default: FAIL("Unexpected JccOpcode");
          }
          Env.ResetRunState();
          Env.SetYmm(0, A);
          Env.SetYmm(1, B);
          Env.Execute();
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (Taken ? 1ULL : 0ULL));
        }
      }

      // setz with dead CF and dead SF: ptest xmm0, xmm1; setz al; xor ecx, ecx; ret
      {
        fextl::vector<uint8_t> Code;
        AppendPTestReg(Code, 0, 1);
        Code.insert(Code.end(), {0x0F, 0x94, 0xC0, 0x31, 0xC9, 0xC3});
        Env.LoadCode(Code);
        for (const auto& [A, B] : Pairs) {
          const auto Exp = RefVTest(VTestKind::PTest, A, B);
          Env.ResetRunState();
          Env.SetYmm(0, A);
          Env.SetYmm(1, B);
          Env.Execute();
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFU) == (Exp.ZF ? 1U : 0U));
        }
      }

      // setz with dead CF and LIVE SF: ptest xmm0, xmm1; setz al; stc; pushfq; pop r11; ret
      // Must preserve SF == 0 even when bit 31 and bit 63 are set in (xmm0 & xmm1)!
      {
        fextl::vector<uint8_t> Code = {0x41, 0x52, 0x9D}; // push r10; popfq (poison SF=1, OF=1)
        AppendPTestReg(Code, 0, 1);
        Code.insert(Code.end(), {0x0F, 0x94, 0xC0, 0xF9, 0x9C, 0x41, 0x5B, 0xC3}); // setz al; stc; pushfq; pop r11; ret
        Env.LoadCode(Code);
        for (const auto& [A, B] : Pairs) {
          const auto Exp = RefVTest(VTestKind::PTest, A, B);
          Env.ResetRunState(0, 0, 0, 0, AllArithFlags | 0x202ULL);
          Env.SetYmm(0, A);
          Env.SetYmm(1, B);
          Env.Execute();
          const uint64_t R11 = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11];
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFU) == (Exp.ZF ? 1U : 0U));
          CHECK((R11 & FlagCF) == FlagCF);
          CHECK((R11 & FlagZF) == (Exp.ZF ? FlagZF : 0ULL));
          CHECK((R11 & FlagSF) == 0ULL);
          CHECK((R11 & FlagOF) == 0ULL);
        }
      }

      // setc with dead ZF: ptest xmm0, xmm1; setc al; xor ecx, ecx; ret
      {
        fextl::vector<uint8_t> Code;
        AppendPTestReg(Code, 0, 1);
        Code.insert(Code.end(), {0x0F, 0x92, 0xC0, 0x31, 0xC9, 0xC3});
        Env.LoadCode(Code);
        for (const auto& [A, B] : Pairs) {
          const auto Exp = RefVTest(VTestKind::PTest, A, B);
          Env.ResetRunState();
          Env.SetYmm(0, A);
          Env.SetYmm(1, B);
          Env.Execute();
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFU) == (Exp.CF ? 1U : 0U));
        }
      }
    }
  }

  SECTION("Disassembly verifies dead-half elimination on AdvSIMD+FlagM, SVE256+FlagM, and APFLG") {
    RequireDisassembly();

    auto FindFirstBranch = [](const fextl::vector<fextl::string>& Lines, std::string_view BranchMnemonic) -> size_t {
      const auto Idx = FindFirstContaining(Lines, BranchMnemonic);
      REQUIRE(Idx.has_value());
      // Ensure this branch is in the entry block (well before the ret/lookup-cache epilogues).
      REQUIRE(*Idx < 16);
      return *Idx;
    };

    for (const auto Mode : std::array<ModeSpec, 2> {{{"AdvSIMD+FlagM", false, true, false}, {"AdvSIMD+APFLG", false, true, true}}}) {
      DYNAMIC_SECTION(Mode.Name) {
        JITEnv Env(Mode, /*EnableDisasm=*/true);

        // ptest; jz -> strips bic/cmtst/rmif, emits and v + umaxp + cbz
        {
          fextl::vector<uint8_t> Code;
          AppendPTestReg(Code, 0, 1);
          Code.insert(Code.end(), {0x74, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
          Env.CompileOnly(Code);
          const size_t Br = FindFirstBranch(Env.Capture.Lines, "cbz ");
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "and v") == 1);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "bic v") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "cmtst ") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "rmif ") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "umaxp ") == 1);
        }

        // ptest; jc -> strips and/cmtst/rmif, emits bic v + umaxp + cbz
        {
          fextl::vector<uint8_t> Code;
          AppendPTestReg(Code, 0, 1);
          Code.insert(Code.end(), {0x72, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
          Env.CompileOnly(Code);
          const size_t Br = FindFirstBranch(Env.Capture.Lines, "cbz ");
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "and v") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "bic v") == 1);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "cmtst ") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "rmif ") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "umaxp ") == 1);
        }

        // ptest self; jz -> replaces umaxv with umaxp + cbz
        {
          fextl::vector<uint8_t> Code;
          AppendPTestReg(Code, 0, 0);
          Code.insert(Code.end(), {0x74, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
          Env.CompileOnly(Code);
          const size_t Br = FindFirstBranch(Env.Capture.Lines, "cbz ");
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "umaxv ") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "umaxp ") == 1);
        }

        // vtestps ymm0, ymm1; jz -> strips bic, emits and v + umaxv + tbz
        {
          fextl::vector<uint8_t> Code;
          AppendVTestPSReg(Code, true, 0, 1);
          Code.insert(Code.end(), {0x74, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
          Env.CompileOnly(Code);
          const size_t Br = FindFirstBranch(Env.Capture.Lines, "tbz ");
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "and v") == 2);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "bic v") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "rmif ") == 0);
        }

        // vtestpd ymm0, ymm1; jc -> strips and, emits uzp2 + single bic v + umaxv + tbz
        {
          fextl::vector<uint8_t> Code;
          AppendVTestPDReg(Code, true, 0, 1);
          Code.insert(Code.end(), {0x72, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
          Env.CompileOnly(Code);
          const size_t Br = FindFirstBranch(Env.Capture.Lines, "tbz ");
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "and v") == 0);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "bic v") == 1);
          CHECK(CountInRange(Env.Capture.Lines, 0, Br, "rmif ") == 0);
        }
      }
    }

    DYNAMIC_SECTION("SVE256+FlagM") {
      JITEnv Env({"SVE256+FlagM", true, true, false}, /*EnableDisasm=*/true);

      // vtestpd ymm0, ymm1; jz -> strips bic z, emits and z + umaxv d + tbz #63
      {
        fextl::vector<uint8_t> Code;
        AppendVTestPDReg(Code, true, 0, 1);
        Code.insert(Code.end(), {0x74, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
        Env.CompileOnly(Code);
        const size_t Br = FindFirstBranch(Env.Capture.Lines, "tbz ");
        CHECK(CountInRange(Env.Capture.Lines, 0, Br, "and z") == 1);
        CHECK(CountInRange(Env.Capture.Lines, 0, Br, "bic z") == 0);
        CHECK(CountInRange(Env.Capture.Lines, 0, Br, "rmif ") == 0);
      }

      // vtestpd ymm0, ymm0; jz -> self-test umaxv d + tbz #63
      {
        fextl::vector<uint8_t> Code;
        AppendVTestPDReg(Code, true, 0, 0);
        Code.insert(Code.end(), {0x74, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
        Env.CompileOnly(Code);
        const size_t Br = FindFirstBranch(Env.Capture.Lines, "tbz ");
        CHECK(CountInRange(Env.Capture.Lines, 0, Br, "and z") == 0);
        CHECK(CountInRange(Env.Capture.Lines, 0, Br, "bic z") == 0);
        CHECK(CountInRange(Env.Capture.Lines, 0, Br, "umaxv d") == 1);
      }
    }
  }
}

TEST_CASE("AdvSIMDVPermVTest - LICM hoists invariant VPERMD/VPERMPS/VPERMILPS/VPERMILPD control prep out of loops") {
  const auto Native = ProbeNativeHostFeatures();

  enum class LoopPermKind {
    VPermD,
    VPermPS,
    VPermilPS256,
    VPermilPD256,
  };

  auto BuildLoop = [](LoopPermKind Kind) -> fextl::vector<uint8_t> {
    fextl::vector<uint8_t> Code;
    // xor ecx, ecx
    Code.insert(Code.end(), {0x31, 0xC9});
    const size_t LoopStart = Code.size();
    // vmovdqu ymm2, [rsi + rcx] -> C5 FE 6F 14 0E
    Code.insert(Code.end(), {0xC5, 0xFE, 0x6F, 0x14, 0x0E});
    switch (Kind) {
    case LoopPermKind::VPermD: AppendVPermDReg(Code, 0, 1, 2); break;
    case LoopPermKind::VPermPS: AppendVPermPSReg(Code, 0, 1, 2); break;
    case LoopPermKind::VPermilPS256: AppendVPermilPSReg(Code, true, 0, 2, 1); break;
    case LoopPermKind::VPermilPD256: AppendVPermilPDReg(Code, true, 0, 2, 1); break;
    }
    // vmovdqu [rdi + rcx], ymm0 -> C5 FE 7F 04 0F
    Code.insert(Code.end(), {0xC5, 0xFE, 0x7F, 0x04, 0x0F});
    // add rcx, 32 -> 48 83 C1 20
    Code.insert(Code.end(), {0x48, 0x83, 0xC1, 0x20});
    // cmp rcx, rdx -> 48 39 D1
    Code.insert(Code.end(), {0x48, 0x39, 0xD1});
    // jne .loop
    const int8_t Rel = static_cast<int8_t>(static_cast<intptr_t>(LoopStart) - static_cast<intptr_t>(Code.size() + 2));
    Code.push_back(0x75);
    Code.push_back(static_cast<uint8_t>(Rel));
    // ret
    Code.push_back(0xC3);
    return Code;
  };

  constexpr size_t NumVecs = 8;
  std::array<YmmVal, NumVecs> Inputs {};
  for (size_t i = 0; i < NumVecs; ++i) {
    const uint64_t Base = 0x1000'0000'0000'0000ULL * (i + 1);
    Inputs[i] = {Base + 0x0000'0001'0000'0000ULL, Base + 0x0000'0003'0000'0002ULL, Base + 0x0000'0005'0000'0004ULL, Base + 0x0000'0007'0000'0006ULL};
  }
  // Control with junk upper bits in every lane.
  const std::array<uint32_t, 8> CtrlLanes {0xFFFF'FFF8U | 7, 0x8000'0000U | 2, 0x1234'5670U | 5, 0xDEAD'BEE8U | 0,
                                           0x7FFF'FFF8U | 3, 0xAAAA'AAA8U | 6, 0x5555'5550U | 1, 0xBEEF'0000U | 4};
  YmmVal Ctrl {};
  std::memcpy(Ctrl.data(), CtrlLanes.data(), 32);

  for (const auto& Mode : ExecModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      for (const auto Kind : {LoopPermKind::VPermD, LoopPermKind::VPermPS, LoopPermKind::VPermilPS256, LoopPermKind::VPermilPD256}) {
        CAPTURE(static_cast<int>(Kind));
        Env.LoadCode(BuildLoop(Kind));

        auto* InPtr = Env.DataBuf;
        auto* OutPtr = Env.DataBuf + 1024;
        std::memcpy(InPtr, Inputs.data(), sizeof(Inputs));
        std::memset(OutPtr, 0xA5, sizeof(Inputs));

        Env.ResetRunState(reinterpret_cast<uint64_t>(OutPtr), reinterpret_cast<uint64_t>(InPtr), sizeof(Inputs));
        Env.SetYmm(1, Ctrl);
        Env.Execute();

        for (size_t i = 0; i < NumVecs; ++i) {
          YmmVal Got {};
          std::memcpy(Got.data(), OutPtr + i * 32, 32);
          YmmVal Exp {};
          switch (Kind) {
          case LoopPermKind::VPermD:
          case LoopPermKind::VPermPS: Exp = RefVPermD(Ctrl, Inputs[i]); break;
          case LoopPermKind::VPermilPS256: Exp = RefVPermilPS(Inputs[i], Ctrl, true); break;
          case LoopPermKind::VPermilPD256: Exp = RefVPermilPD(Inputs[i], Ctrl, true); break;
          }
          CHECK(Got == Exp);
        }
      }
    }
  }

  SECTION("Disassembly verifies LICM hoisting out of AdvSIMD loop bodies") {
    RequireDisassembly();
    JITEnv Env({"AdvSIMD+FlagM", false, true, false}, /*EnableDisasm=*/true);

    for (const auto Kind : {LoopPermKind::VPermD, LoopPermKind::VPermPS, LoopPermKind::VPermilPS256}) {
      Env.CompileOnly(BuildLoop(Kind));
      const auto Range = FindLoopBodyRange(Env.Capture.Lines);
      REQUIRE(Range.Found);
      CHECK(CountInRange(Env.Capture.Lines, Range.Start, Range.End, "movi ") == 0);
      CHECK(CountInRange(Env.Capture.Lines, Range.Start, Range.End, "mla ") == 0);
      CHECK(CountInRange(Env.Capture.Lines, Range.Start, Range.End, "mul ") == 0);
      CHECK(CountInRange(Env.Capture.Lines, Range.Start, Range.End, "and ") == 0);
      // 2x unrolled medium AVX2 loop emits 2 tbl instructions per iteration (4 total).
      CHECK(CountInRange(Env.Capture.Lines, Range.Start, Range.End, "tbl ") == 4);
    }

    {
      Env.CompileOnly(BuildLoop(LoopPermKind::VPermilPD256));
      const auto Range = FindLoopBodyRange(Env.Capture.Lines);
      REQUIRE(Range.Found);
      CHECK(CountInRange(Env.Capture.Lines, Range.Start, Range.End, "shl ") == 0);
      CHECK(CountInRange(Env.Capture.Lines, Range.Start, Range.End, "cmlt ") == 0);
    }
  }
}
