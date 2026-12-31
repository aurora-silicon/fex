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
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

namespace {
using YmmVal = std::array<uint64_t, 4>;

constexpr uint64_t FLAG_CF = 1ULL << 0;
constexpr uint64_t FLAG_PF = 1ULL << 2;
constexpr uint64_t FLAG_AF = 1ULL << 4;
constexpr uint64_t FLAG_ZF = 1ULL << 6;
constexpr uint64_t FLAG_SF = 1ULL << 7;
constexpr uint64_t FLAG_OF = 1ULL << 11;
constexpr uint64_t FLAG_ALL6 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

bool EvenParity8(uint8_t V) {
  return (std::popcount(V) & 1) == 0;
}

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
  bool EnableSVE256 {false};
  bool EnableFCMA {false};
  bool EnableAFP {false};
  bool EnableFlagM {false};
  bool EnableAPFLG {false};
  bool EnableSSE4a {false};
};

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  size_t PageSize {};
  size_t CodeBufSize {};
  size_t DataBufSize {};
  size_t StackBufSize {};
  size_t TotalRegionSize {};
  uint8_t* RegionBuf {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  bool CanExecute {true};
  bool UsesSVE256 {};
  bool DisasmEnabled {};
  std::optional<DisasmCapture> Capture;

  explicit JITEnv(const ModeSpec& Mode, bool EnableDisasm = false)
    : DisasmEnabled(EnableDisasm) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    CodeBufSize = PageSize * 4;
    DataBufSize = PageSize * 4;
    StackBufSize = PageSize * 2;
    TotalRegionSize = CodeBufSize + DataBufSize + StackBufSize;

    if (DisasmEnabled) {
      Capture.emplace();
    }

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
#ifndef VIXL_SIMULATOR
    // Check the real host before overriding features for compile-only and disassembly coverage.
    CanExecute =
      HostFeatures.SupportsAVX() && (!Mode.EnableSVE256 || (HostFeatures.SupportsSVE256() && HostFeatures.SVEVectorLengthInBytes == 32)) &&
      (!Mode.EnableFCMA || HostFeatures.SupportsFCMA) && (!Mode.EnableAFP || HostFeatures.SupportsAFP) &&
      (!Mode.EnableFlagM || (HostFeatures.SupportsFlagM && HostFeatures.SupportsFlagM2)) && (!Mode.EnableAPFLG || HostFeatures.SupportsAPFLG);
#else
    // VIXL does not model FPCR.NEP upper-lane merging or Apple's parity/adjust flags.
    CanExecute = !Mode.EnableAFP && !Mode.EnableAPFLG;
#endif
    HostFeatures.IsInstCountCI = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.SupportsSSE4a = Mode.EnableSSE4a;
    HostFeatures.SupportsFCMA = Mode.EnableFCMA;
    HostFeatures.SupportsAFP = Mode.EnableAFP;
    HostFeatures.SupportsFlagM = Mode.EnableFlagM;
    HostFeatures.SupportsFlagM2 = Mode.EnableFlagM;
    HostFeatures.SupportsAPFLG = Mode.EnableAPFLG;
    if (Mode.EnableSVE256) {
      HostFeatures.ProcessFeatures.SupportsSVE128 = true;
      HostFeatures.ProcessFeatures.SupportsSVE256 = true;
      HostFeatures.SVEVectorLengthInBytes = 32;
    } else {
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 0;
    }
    UsesSVE256 = HostFeatures.SupportsSVE256();

    void* Ptr = FEXCore::Allocator::mmap(nullptr, TotalRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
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

    StopRIP = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 64);
    RegisterStopMapping();
  }

  ~JITEnv() {
    Capture.reset();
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
      FEXCore::Allocator::munmap(RegionBuf, TotalRegionSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  void RegisterStopMapping() {
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    REQUIRE(SigCfg.ThreadStopHandlerAddressSpillSRA != 0);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(CodeBuf);
  }

  uint64_t DataAddr() const {
    return reinterpret_cast<uint64_t>(DataBuf);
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
    CTX->CompileRIPCount(Thread, CodeRIP(), 0);
    REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
  }

  fextl::vector<fextl::string> CompileDisasm(const fextl::vector<uint8_t>& Bytes) {
    LoadCode(Bytes);
    REQUIRE(DisasmEnabled);
    Capture->Compile(*CTX, Thread, CodeRIP(), 0);
    REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
    return Capture->Lines;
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
      Thread->CurrentFrame->AvxHighDirtyMask = 0xFFFF;
    }
  }

  YmmVal GetYmm(uint32_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      return {State.xmm.avx.data[Reg][0], State.xmm.avx.data[Reg][1], State.xmm.avx.data[Reg][2], State.xmm.avx.data[Reg][3]};
    }
    return {State.xmm.sse.data[Reg][0], State.xmm.sse.data[Reg][1], State.avx_high[Reg][0], State.avx_high[Reg][1]};
  }

  void SetMM(uint32_t Reg, uint64_t Val) {
    auto& State = Thread->CurrentFrame->State;
    State.mm[Reg][0] = Val;
    State.mm[Reg][1] = 0xFFFF;
  }

  uint64_t GetMM(uint32_t Reg) const {
    return Thread->CurrentFrame->State.mm[Reg][0];
  }

  void ResetRunState(uint64_t RDI = 0, uint64_t RSI = 0) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.pf_raw = 1;
    Frame->State.af_raw = 0;
    Frame->State.AbridgedFTW = 0xFF;
    Frame->State.FCW = 0x037F;

    const uint64_t StackTop = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 256);
    std::memcpy(reinterpret_cast<void*>(StackTop), &StopRIP, sizeof(StopRIP));
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = RSI;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
  }

  void Execute() {
    REQUIRE(CanExecute);
    CTX->ExecuteThread(Thread);
  }
};

#if defined(VIXL_DISASSEMBLER)
fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  // Stop at the guest RET's stack pop, before the call/return stack check and state flush.
  const auto PopIdx = FindFirstContaining(Lines, ", [x8], #8");
  REQUIRE(PopIdx.has_value());
  return fextl::vector<fextl::string>(Lines.begin(), Lines.begin() + static_cast<ptrdiff_t>(*PopIdx));
}

bool AnyLineContains(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  return FindFirstContaining(Lines, Needle).has_value();
}

#endif

uint8_t ModRMReg(uint8_t Reg, uint8_t RM) {
  return static_cast<uint8_t>(0xC0U | ((Reg & 7U) << 3) | (RM & 7U));
}

void AppendVEX3(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Vvvv, uint8_t Opcode, uint8_t ModRM, bool W = false) {
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(0xE0U | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>((W ? 0x80U : 0x00U) | ((~Vvvv & 0xFU) << 3) | (L256 ? 0x04U : 0x00U) | (PP & 3U)));
  Out.push_back(Opcode);
  Out.push_back(ModRM);
}

void AppendPushfqPopRaxRet(fextl::vector<uint8_t>& Out) {
  Out.push_back(0x9C); // pushfq
  Out.push_back(0x58); // pop rax
  Out.push_back(0xC3); // ret
}
} // namespace

TEST_CASE("VADDSUBPD 256-bit FCMA correctness", "[VectorFlagsDispatcherOpt][FCMA]") {
  const ModeSpec Modes[] = {
    {"SVE256+FCMA", /*EnableSVE256=*/true, /*EnableFCMA=*/true},
    {"SVE256-NoFCMA", /*EnableSVE256=*/true, /*EnableFCMA=*/false},
    {"AdvSIMD+FCMA", /*EnableSVE256=*/false, /*EnableFCMA=*/true},
  };

  for (const auto& Mode : Modes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      if (!Env.CanExecute) {
        Env.CompileOnly({0xC4, 0xE1, 0x75, 0xD0, 0xC2, 0xC3}); // vaddsubpd ymm0, ymm1, ymm2
        continue;
      }
      const double A[4] = {10.5, -3.25, 100.75, 42.0};
      const double B[4] = {2.25, 7.5, -19.5, 5.125};
      const double Expected[4] = {A[0] - B[0], A[1] + B[1], A[2] - B[2], A[3] + B[3]};

      YmmVal ValA {}, ValB {};
      std::memcpy(ValA.data(), A, sizeof(A));
      std::memcpy(ValB.data(), B, sizeof(B));

      // Cover distinct inputs and destination aliasing either source: (ymm0, ymm1, ymm2), (ymm0, ymm0, ymm2), (ymm0, ymm1, ymm0)
      struct Case {
        uint8_t Dst, Src1, Src2;
      };
      const Case Cases[] = {{0, 1, 2}, {0, 0, 2}, {0, 1, 0}};
      for (const auto& C : Cases) {
        fextl::vector<uint8_t> Code;
        // vaddsubpd ymm(Dst), ymm(Src1), ymm(Src2) : VEX.256.66.0F D0 /r
        AppendVEX3(Code, 1, 1, true, C.Src1, 0xD0, ModRMReg(C.Dst, C.Src2));
        Code.push_back(0xC3);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(C.Src1, ValA);
        Env.SetYmm(C.Src2, ValB);
        Env.Execute();

        const YmmVal Got = Env.GetYmm(C.Dst);
        double GotD[4];
        std::memcpy(GotD, Got.data(), sizeof(GotD));
        for (int i = 0; i < 4; ++i) {
          CHECK(GotD[i] == Expected[i]);
        }
      }
    }
  }

#if defined(VIXL_DISASSEMBLER)
  // Verify SVE256+FCMA does not emit cross-lane SVE ext for 256-bit vaddsubpd.
  {
    JITEnv DisasmEnv(ModeSpec {"SVE256+FCMA", /*EnableSVE256=*/true, /*EnableFCMA=*/true}, /*EnableDisasm=*/true);
    fextl::vector<uint8_t> Code;
    AppendVEX3(Code, 1, 1, true, 0, 0xD0, ModRMReg(0, 2)); // vaddsubpd ymm0, ymm0, ymm2
    Code.push_back(0xC3);
    auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
    CHECK_FALSE(AnyLineContains(Body, "ext "));
    CHECK(AnyLineContains(Body, "fcadd "));
    CHECK(Body.size() <= 3);
  }
#endif
}

TEST_CASE("VSHUFPS exhaustive 256-immediate sweep and SHUFPS table lookups", "[VectorFlagsDispatcherOpt][SHUFPS]") {
  const ModeSpec Mode {"AdvSIMD"};
  if (JITEnv Env(Mode); Env.CanExecute) {
    const std::array<uint32_t, 4> L = {0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U};
    const std::array<uint32_t, 4> R = {0xAAAAAAAAU, 0xBBBBBBBBU, 0xCCCCCCCCU, 0xDDDDDDDDU};
    YmmVal ValL {}, ValR {};
    std::memcpy(ValL.data(), L.data(), 16);
    std::memcpy(ValR.data(), R.data(), 16);

    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      // vshufps xmm0, xmm1, xmm2, imm8 : VEX.128.0F C6 /r ib
      fextl::vector<uint8_t> Code;
      AppendVEX3(Code, 1, 0, false, 1, 0xC6, ModRMReg(0, 2));
      Code.push_back(static_cast<uint8_t>(Imm));
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, {0xDEADBEEFULL, 0xCAFEBABEULL, 0x12345678ULL, 0x9ABCDEF0ULL});
      Env.SetYmm(1, ValL);
      Env.SetYmm(2, ValR);
      Env.Execute();

      const YmmVal Got = Env.GetYmm(0);
      std::array<uint32_t, 4> Got32 {};
      std::memcpy(Got32.data(), Got.data(), 16);
      CHECK(Got32[0] == L[Imm & 3U]);
      CHECK(Got32[1] == L[(Imm >> 2U) & 3U]);
      CHECK(Got32[2] == R[(Imm >> 4U) & 3U]);
      CHECK(Got32[3] == R[(Imm >> 6U) & 3U]);
      CHECK(Got[2] == 0);
      CHECK(Got[3] == 0);
    }
  } else {
    Env.CompileOnly({0xC5, 0xF0, 0xC6, 0xC2, 0x47, 0xC3}); // vshufps xmm0, xmm1, xmm2, 0x47
  }

#if defined(VIXL_DISASSEMBLER)
  JITEnv DisasmEnv(Mode, /*EnableDisasm=*/true);
  // A permute followed by a dependent lane insert regresses chains of these shuffles.
  // Keep the table lookup for both the destructive SSE and three-operand AVX forms.
  constexpr uint8_t TableImms[] = {0x09, 0x19, 0x1D, 0x29, 0x2E, 0x39, 0x42, 0x46, 0x4C, 0x64, 0x6E, 0x74, 0x7E, 0x89, 0x8B, 0x8C, 0x93,
                                   0x97, 0x98, 0x9B, 0x9D, 0x9F, 0xB8, 0xC4, 0xC8, 0xCD, 0xCE, 0xD1, 0xD9, 0xDC, 0xE2, 0xE6, 0xEC};
  for (uint8_t Imm : TableImms) {
    CAPTURE(Imm);
    CHECK(AnyLineContains(BodyBeforeRet(DisasmEnv.CompileDisasm({0x0F, 0xC6, 0xC1, Imm, 0xC3})), "tbl "));
    CHECK(AnyLineContains(BodyBeforeRet(DisasmEnv.CompileDisasm({0xC5, 0xF0, 0xC6, 0xC2, Imm, 0xC3})), "tbl "));
  }
#endif
}

TEST_CASE("VMOVHLPS single zip2 and PINSR known-zero index 0", "[VectorFlagsDispatcherOpt][VMOVHLPS][PINSR]") {
  const ModeSpec Mode {"AdvSIMD"};

  if (JITEnv Env(Mode); Env.CanExecute) {
    // vmovhlps xmm0, xmm1, xmm2 : VEX.128.0F 12 /r
    {
      fextl::vector<uint8_t> Code;
      AppendVEX3(Code, 1, 0, false, 1, 0x12, ModRMReg(0, 2));
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, {1, 2, 3, 4});
      Env.SetYmm(1, {0x1111111111111111ULL, 0x2222222222222222ULL, 0xAAAA, 0xBBBB});
      Env.SetYmm(2, {0x3333333333333333ULL, 0x4444444444444444ULL, 0xCCCC, 0xDDDD});
      Env.Execute();
      const auto Got = Env.GetYmm(0);
      CHECK(Got[0] == 0x4444444444444444ULL);
      CHECK(Got[1] == 0x2222222222222222ULL);
      CHECK(Got[2] == 0);
      CHECK(Got[3] == 0);
    }

    // Known-zero PINSRD/PINSRQ (GPR) and PINSRB/PINSRW/PINSRD/PINSRQ (memory) at index 0
    {
      const uint64_t TestVal = 0xFEDCBA9876543210ULL;
      std::memcpy(Env.DataBuf + 16, &TestVal, sizeof(TestVal));

      // pxor xmm0, xmm0; pinsrd xmm0, edi, 0; ret
      fextl::vector<uint8_t> Code = {0x66, 0x0F, 0xEF, 0xC0, 0x66, 0x0F, 0x3A, 0x22, 0xC7, 0x00, 0xC3};
      Env.LoadCode(Code);
      Env.ResetRunState(0x1122334455667788ULL);
      Env.SetYmm(0, {0xAAAA, 0xBBBB, 0xDEAD1234ULL, 0xBEEF5678ULL});
      Env.Execute();
      auto Got = Env.GetYmm(0);
      CHECK(Got[0] == 0x55667788ULL);
      CHECK(Got[1] == 0);
      CHECK(Got[2] == 0xDEAD1234ULL);
      CHECK(Got[3] == 0xBEEF5678ULL);

      // vpxor xmm1, xmm1, xmm1; vpinsrq xmm0, xmm1, rdi, 0; ret
      Code = {0xC5, 0xF1, 0xEF, 0xC9, 0xC4, 0xE3, 0xF1, 0x22, 0xC7, 0x00, 0xC3};
      Env.LoadCode(Code);
      Env.ResetRunState(TestVal);
      Env.SetYmm(0, {1, 2, 3, 4});
      Env.Execute();
      Got = Env.GetYmm(0);
      CHECK(Got[0] == TestVal);
      CHECK(Got[1] == 0);
      CHECK(Got[2] == 0);
      CHECK(Got[3] == 0);

      // vpxor xmm1, xmm1, xmm1; vpinsrb xmm0, xmm1, [rdi+16], 0; ret
      Code = {0xC5, 0xF1, 0xEF, 0xC9, 0xC4, 0xE3, 0x71, 0x20, 0x47, 0x10, 0x00, 0xC3};
      Env.LoadCode(Code);
      Env.ResetRunState(Env.DataAddr());
      Env.SetYmm(0, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
      Env.Execute();
      Got = Env.GetYmm(0);
      CHECK(Got[0] == 0x10ULL);
      CHECK(Got[1] == 0);
      CHECK(Got[2] == 0);
      CHECK(Got[3] == 0);

      // vpxor xmm1, xmm1, xmm1; vpinsrw xmm0, xmm1, [rdi+16], 0; ret
      Code = {0xC5, 0xF1, 0xEF, 0xC9, 0xC5, 0xF1, 0xC4, 0x47, 0x10, 0x00, 0xC3};
      Env.LoadCode(Code);
      Env.ResetRunState(Env.DataAddr());
      Env.SetYmm(0, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
      Env.Execute();
      Got = Env.GetYmm(0);
      CHECK(Got[0] == 0x3210ULL);
      CHECK(Got[1] == 0);
      CHECK(Got[2] == 0);
      CHECK(Got[3] == 0);
    }
  } else {
    Env.CompileOnly({0xC5, 0xF0, 0x12, 0xC2, 0xC3});                                     // vmovhlps xmm0, xmm1, xmm2
    Env.CompileOnly({0x66, 0x0F, 0xEF, 0xC0, 0x66, 0x0F, 0x3A, 0x22, 0xC7, 0x00, 0xC3}); // pxor; pinsrd
  }

#if defined(VIXL_DISASSEMBLER)
  JITEnv DisasmEnv(Mode, /*EnableDisasm=*/true);
  {
    fextl::vector<uint8_t> Code;
    AppendVEX3(Code, 1, 0, false, 1, 0x12, ModRMReg(0, 2));
    Code.push_back(0xC3);
    auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
    CHECK(Body.size() == 1);
    CHECK(AnyLineContains(Body, "zip2"));
  }
  {
    // pxor xmm0, xmm0; pinsrd xmm0, edi, 0; ret
    fextl::vector<uint8_t> Code = {0x66, 0x0F, 0xEF, 0xC0, 0x66, 0x0F, 0x3A, 0x22, 0xC7, 0x00, 0xC3};
    auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
    CHECK(AnyLineContains(Body, "fmov s"));
  }
#endif
}

TEST_CASE("MMX PSHUFW exhaustive sweep and 1-insn upgrades", "[VectorFlagsDispatcherOpt][PSHUFW]") {
  const ModeSpec Mode {"AdvSIMD"};

  if (JITEnv Env(Mode); Env.CanExecute) {
    const uint16_t W[4] = {0x1111, 0x2222, 0x3333, 0x4444};
    uint64_t In = 0;
    std::memcpy(&In, W, sizeof(W));

    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      // pshufw mm0, mm1, imm8 : 0F 70 C1 imm8; ret
      fextl::vector<uint8_t> Code = {0x0F, 0x70, 0xC1, static_cast<uint8_t>(Imm), 0xC3};
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetMM(0, 0xDEADBEEFCAFEBABEULL);
      Env.SetMM(1, In);
      Env.Execute();

      const uint64_t Got = Env.GetMM(0);
      uint16_t GotW[4];
      std::memcpy(GotW, &Got, sizeof(GotW));
      CHECK(GotW[0] == W[Imm & 3U]);
      CHECK(GotW[1] == W[(Imm >> 2U) & 3U]);
      CHECK(GotW[2] == W[(Imm >> 4U) & 3U]);
      CHECK(GotW[3] == W[(Imm >> 6U) & 3U]);
    }
  } else {
    Env.CompileOnly({0x0F, 0x70, 0xC1, 0x1B, 0xC3}); // pshufw mm0, mm1, 0x1b
  }

#if defined(VIXL_DISASSEMBLER)
  JITEnv DisasmEnv(Mode, /*EnableDisasm=*/true);
  constexpr uint8_t Upgraded[] = {0x1B, 0x50, 0x88, 0x93, 0xA0, 0xB1, 0xDD, 0xF5, 0xFA};
  for (uint8_t Imm : Upgraded) {
    fextl::vector<uint8_t> Code = {0x0F, 0x70, 0xC1, Imm, 0xC3};
    auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
    INFO(fextl::fmt::format("pshufw imm=0x{:02x}", Imm));
    CHECK_FALSE(AnyLineContains(Body, "tbl"));
    CHECK_FALSE(AnyLineContains(Body, "ins"));
  }
#endif
}

TEST_CASE("PMOVMSKB packs canonical comparison lanes at their proven width", "[VectorFlagsDispatcherOpt][PMOVMSKB]") {
  const fextl::vector<uint8_t> Dwords {0x66, 0x0F, 0x76, 0xC1};                              // pcmpeqd xmm0, xmm1
  const fextl::vector<uint8_t> Qwords {0x66, 0x0F, 0x38, 0x29, 0xC1};                        // pcmpeqq xmm0, xmm1
  const fextl::vector<uint8_t> Words {0x66, 0x0F, 0x75, 0xC1};                               // pcmpeqw xmm0, xmm1
  const fextl::vector<uint8_t> Splat {0x66, 0x0F, 0x76, 0xC1, 0x66, 0x0F, 0x70, 0xC0, 0xAA}; // pcmpeqd; pshufd xmm0, xmm0, 0xaa
  const fextl::vector<uint8_t> Raw {};
  for (bool SVE : {false, true}) {
    JITEnv Env({"PMOVMSKB", SVE}, true);
    for (const auto* Prefix : {&Dwords, &Qwords, &Words, &Splat, &Raw}) {
      auto Code = *Prefix;
      Code.insert(Code.end(), {0x66, 0x0F, 0xD7, 0xC0, 0xC3}); // pmovmskb eax, xmm0; ret
#if defined(VIXL_DISASSEMBLER)
      const auto Lines = BodyBeforeRet(Env.CompileDisasm(Code));
      // SVE256 merges the untouched YMM half, so a whole-register
      // canonical mask is only guaranteed in the split XMM path.
      if (!SVE && (Prefix == &Dwords || Prefix == &Qwords || Prefix == &Splat)) {
        CHECK_FALSE(AnyLineContains(Lines, "addp "));
        CHECK(CountContaining(Lines, "shrn ") == (Prefix == &Dwords ? 3 : 0));
        CHECK(CountContaining(Lines, "ext ") == (Prefix == &Qwords ? 1 : 0));
      }
#endif
      if (!Env.CanExecute) {
        Env.CompileOnly(Code);
        continue;
      }

      Env.LoadCode(Code);
      const unsigned Bytes = Prefix == &Qwords ? 8 : Prefix == &Words ? 2 : Prefix == &Raw ? 1 : 4;
      // Exhaust all comparison outcomes, including each qword independently.
      const unsigned Count = Prefix == &Raw ? 16 : 1U << (16 / Bytes);
      for (unsigned Pattern = 0; Pattern < Count; ++Pattern) {
        YmmVal A {0x800000007FFFFFFFULL, 0xFFFFFFFF00000000ULL, 0x1234, 0x5678};
        if (Prefix == &Raw) {
          A[Pattern / 8] ^= 0x80ULL << (8 * (Pattern % 8));
        }
        YmmVal B = A;
        uint64_t Expected = 0;
        for (unsigned I = 0; I < 16; ++I) {
          if (Prefix == &Raw) {
            Expected |= ((A[I / 8] >> (8 * (I % 8) + 7)) & 1) << I;
          } else if (Pattern & (1U << (I / Bytes))) {
            Expected |= 1ULL << I;
          } else {
            B[I / 8] ^= 1ULL << (8 * (I % 8));
          }
        }
        if (Prefix == &Splat) {
          Expected = (Pattern & 4) ? 0xFFFF : 0;
        }
        Env.ResetRunState();
        Env.SetYmm(0, A);
        Env.SetYmm(1, B);
        auto& Rax = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
        Rax = ~0ULL;
        Env.Execute();
        CHECK(Rax == Expected);
      }
    }
  }
}

TEST_CASE("SBB self masks depend only on carry and set all six flags", "[VectorFlagsDispatcherOpt][Flags]") {
  struct SbbCase {
    uint64_t Mask;
    fextl::vector<uint8_t> Code;
  };
  const SbbCase Cases[] = {
    {0xFF, {0x18, 0xC0}},         // sbb al, al
    {0xFF00, {0x18, 0xE4}},       // sbb ah, ah
    {0xFFFF, {0x66, 0x19, 0xC0}}, // sbb ax, ax
    {0xFFFFFFFF, {0x19, 0xC0}},   // sbb eax, eax
    {~0ULL, {0x48, 0x19, 0xC0}},  // sbb rax, rax
  };
  for (const ModeSpec Mode :
       {ModeSpec {"NoFlagM"}, ModeSpec {"FlagM", false, false, false, true}, ModeSpec {"APFLG", false, false, false, true, true}}) {
    INFO(Mode.Name);
    JITEnv Env(Mode, true);
    for (const auto& [Mask, Sbb] : Cases) {
      CAPTURE(Mask);
#if defined(VIXL_DISASSEMBLER)
      auto Live = Sbb;
      Live.push_back(0xC3);
      const auto Lines = BodyBeforeRet(Env.CompileDisasm(Live));
      // VIXL prints SBCS Rd, ZR, ZR as NGCS Rd, ZR.
      CHECK(CountContaining(Lines, "ngcs ") == 1);
      const auto Ngcs = FindFirstContaining(Lines, Mask == ~0ULL ? "ngcs x" : "ngcs w");
      REQUIRE(Ngcs.has_value());
      CHECK(Lines[*Ngcs].ends_with(Mask == ~0ULL ? ", xzr" : ", wzr"));
      CHECK_FALSE(AnyLineContains(Lines, "setf"));
      CHECK_FALSE(AnyLineContains(Lines, "mrs "));
#endif
      if (!Env.CanExecute) {
        continue;
      }
      for (bool FromAdd : {false, true}) {
        fextl::vector<uint8_t> Code = FromAdd ? fextl::vector<uint8_t> {0x01, 0xF7} : fextl::vector<uint8_t> {0x39, 0xF7};
        Code.insert(Code.end(), Sbb.begin(), Sbb.end());
        Code.insert(Code.end(), {0xC1, 0xE2, 0x00, 0x9C, 0x5A, 0xC3}); // shl edx,0; pushfq; pop rdx; ret
        Env.LoadCode(Code);
        for (bool Borrow : {false, true}) {
          for (uint64_t A : {0ULL, 0x7F7FULL, 0x8080ULL, 0xA5A5FFFF80007FFFULL, 0x0123456789ABCDEFULL, ~0ULL}) {
            Env.ResetRunState(FromAdd ? (Borrow ? 0xFFFFFFFFU : 0U) : !Borrow, 1);
            auto& Regs = Env.Thread->CurrentFrame->State.gregs;
            Regs[FEXCore::X86State::REG_RAX] = A;
            Env.Execute();
            const uint64_t Preserved = Mask == 0xFFFFFFFF ? 0 : (A & ~Mask);
            CHECK(Regs[FEXCore::X86State::REG_RAX] == (Preserved | (Borrow ? Mask : 0)));
            CHECK((Regs[FEXCore::X86State::REG_RDX] & FLAG_ALL6) == (FLAG_PF | (Borrow ? FLAG_CF | FLAG_AF | FLAG_SF : FLAG_ZF)));
          }
        }
      }
    }
  }
}

TEST_CASE("PTEST, VPTEST, VTESTPS, VTESTPD MSR-free flags across modes", "[VectorFlagsDispatcherOpt][PTEST][VTESTP]") {
  const ModeSpec Modes[] = {
    {"AdvSIMD-NoFlagM", false, false, false, false, false}, {"AdvSIMD-FlagM", false, false, false, true, false},
    {"AdvSIMD-APFLG", false, false, false, true, true},     {"SVE256-NoFlagM", true, false, false, false, false},
    {"SVE256-FlagM", true, false, false, true, false},
  };

  for (const auto& Mode : Modes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      if (!Env.CanExecute) {
        Env.CompileOnly({0xC4, 0xE2, 0x7D, 0x17, 0xC1, 0x9C, 0x58, 0xC3}); // vptest ymm0, ymm1; pushfq; pop rax
        continue;
      }

      const YmmVal Patterns[] = {
        {0, 0, 0, 0},
        {0x0000000100000000ULL, 0, 0, 0},
        {0x8000000000000000ULL, 0, 0, 0},
        {0, 0x8000000000000000ULL, 0, 0},
        {0, 0, 0x8000000000000000ULL, 0},
        {0, 0, 0, 0x8000000080000000ULL},
        {0x8000000080000000ULL, 0x8000000080000000ULL, 0x8000000080000000ULL, 0x8000000080000000ULL},
        {0x0F0F0F0F0F0F0F0FULL, 0x00FF00FF00FF00FFULL, 0x0000FFFF0000FFFFULL, 0x7FFFFFFF7FFFFFFFULL},
      };

      // 1) General 128-bit PTEST + 256-bit VPTEST
      for (bool Is256 : {false, true}) {
        fextl::vector<uint8_t> Code;
        AppendVEX3(Code, 2, 1, Is256, 0, 0x17, ModRMReg(0, 1)); // vptest xmm/ymm0, xmm/ymm1
        AppendPushfqPopRaxRet(Code);
        Env.LoadCode(Code);
        const size_t Lanes = Is256 ? 4 : 2;

        for (const auto& A : Patterns) {
          for (const auto& B : Patterns) {
            Env.ResetRunState();
            Env.SetYmm(0, A);
            Env.SetYmm(1, B);
            Env.Execute();

            bool AndZero = true;
            bool AndnZero = true;
            for (size_t i = 0; i < Lanes; ++i) {
              if ((A[i] & B[i]) != 0) {
                AndZero = false;
              }
              if ((~A[i] & B[i]) != 0) {
                AndnZero = false;
              }
            }
            const uint64_t ExpectedFlags = (AndZero ? FLAG_ZF : 0) | (AndnZero ? FLAG_CF : 0);
            const uint64_t GotFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & FLAG_ALL6;
            CHECK(GotFlags == ExpectedFlags);
          }
        }
      }

      // 2) General 128/256-bit VTESTPS and VTESTPD
      for (bool Is256 : {false, true}) {
        for (bool IsDouble : {false, true}) {
          fextl::vector<uint8_t> Code;
          AppendVEX3(Code, 2, 1, Is256, 0, IsDouble ? 0x0F : 0x0E, ModRMReg(0, 1));
          AppendPushfqPopRaxRet(Code);
          Env.LoadCode(Code);
          const size_t Lanes = Is256 ? 4 : 2;
          const uint64_t SignMask = IsDouble ? 0x8000000000000000ULL : 0x8000000080000000ULL;

          for (const auto& A : Patterns) {
            for (const auto& B : Patterns) {
              Env.ResetRunState();
              Env.SetYmm(0, A);
              Env.SetYmm(1, B);
              Env.Execute();

              bool AndZero = true;
              bool AndnZero = true;
              for (size_t i = 0; i < Lanes; ++i) {
                if ((A[i] & B[i] & SignMask) != 0) {
                  AndZero = false;
                }
                if ((~A[i] & B[i] & SignMask) != 0) {
                  AndnZero = false;
                }
              }
              const uint64_t ExpectedFlags = (AndZero ? FLAG_ZF : 0) | (AndnZero ? FLAG_CF : 0);
              const uint64_t GotFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & FLAG_ALL6;
              CHECK(GotFlags == ExpectedFlags);
            }
          }
        }
      }

      // 3) Known-zero Src & known-zero Dest/Src1 fast paths (PTEST + VTESTPS + VTESTPD)
      {
        // vpxor xmm1, xmm1, xmm1; ptest xmm0, xmm1; pushfq; pop rax; ret -> ZF=1, CF=1
        fextl::vector<uint8_t> Code = {0xC5, 0xF1, 0xEF, 0xC9, 0x66, 0x0F, 0x38, 0x17, 0xC1};
        AppendPushfqPopRaxRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0, 0});
        Env.Execute();
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & FLAG_ALL6) == (FLAG_ZF | FLAG_CF));

        // vpxor xmm0, xmm0, xmm0; ptest xmm0, xmm1; pushfq; pop rax; ret -> ZF=1, CF=(xmm1==0)
        Code = {0xC5, 0xF9, 0xEF, 0xC0, 0x66, 0x0F, 0x38, 0x17, 0xC1};
        AppendPushfqPopRaxRet(Code);
        Env.LoadCode(Code);
        for (const auto& B : {YmmVal {0, 0, 0, 0}, YmmVal {1, 0, 0, 0}, YmmVal {0, 0x8000000000000000ULL, 0, 0}}) {
          Env.ResetRunState();
          Env.SetYmm(1, B);
          Env.Execute();
          const bool Zero = (B[0] == 0 && B[1] == 0);
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & FLAG_ALL6) == (FLAG_ZF | (Zero ? FLAG_CF : 0)));
        }

        // vpxor xmm0, xmm0, xmm0; vtestps xmm0, xmm1; pushfq; pop rax; ret
        Code = {0xC5, 0xF9, 0xEF, 0xC0};
        AppendVEX3(Code, 2, 1, false, 0, 0x0E, ModRMReg(0, 1));
        AppendPushfqPopRaxRet(Code);
        Env.LoadCode(Code);
        for (const auto& B : {YmmVal {0x7FFFFFFF7FFFFFFFULL, 0x7FFFFFFF7FFFFFFFULL, 0, 0}, YmmVal {0, 0x80000000ULL, 0, 0}}) {
          Env.ResetRunState();
          Env.SetYmm(1, B);
          Env.Execute();
          const bool NoSign = (((B[0] | B[1]) & 0x8000000080000000ULL) == 0);
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & FLAG_ALL6) == (FLAG_ZF | (NoSign ? FLAG_CF : 0)));
        }
      }
    }
  }

#if defined(VIXL_DISASSEMBLER)
  // The SVE256 dispatcher uses VTESTOpImpl for both XMM and YMM. The split AVX128
  // dispatcher has a separate VTESTP implementation, but shares the XMM PTEST path.
  for (bool SVE256 : {false, true}) {
    JITEnv DisasmEnv(ModeSpec {"NoFlagM", SVE256}, /*EnableDisasm=*/true);
    auto CheckFlags = [&](bool Is256, uint8_t Opcode) {
      fextl::vector<uint8_t> Code;
      AppendVEX3(Code, 2, 1, Is256, 0, Opcode, ModRMReg(0, 1));
      Code.push_back(0xC3);
      auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
      CHECK_FALSE(AnyLineContains(Body, "msr nzcv"));
      CHECK_FALSE(AnyLineContains(Body, "mrs "));
    };
    CheckFlags(false, 0x17); // vptest xmm
    if (SVE256) {
      CheckFlags(true, 0x17);               // vptest ymm
      for (uint8_t Opcode : {0x0E, 0x0F}) { // vtestps, vtestpd
        CheckFlags(false, Opcode);
        CheckFlags(true, Opcode);
      }
    }
  }
#endif
}

TEST_CASE("PSHUFB known constants and SSE4a EXTRQ/INSERTQ", "[VectorFlagsDispatcherOpt][PSHUFB][SSE4a]") {
  const ModeSpec Mode {"AdvSIMD"};

  if (JITEnv Env(Mode); Env.CanExecute) {
    // PSHUFB known-zero Src2 -> broadcast byte 0; known-all-ones Src2 -> zero
    {
      // pxor xmm1, xmm1; pshufb xmm0, xmm1; ret
      fextl::vector<uint8_t> Code = {0x66, 0x0F, 0xEF, 0xC9, 0x66, 0x0F, 0x38, 0x00, 0xC1, 0xC3};
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, {0x080706050403025AULL, 0x100F0E0D0C0B0A09ULL, 0, 0});
      Env.Execute();
      const auto Got = Env.GetYmm(0);
      CHECK(Got[0] == 0x5A5A5A5A5A5A5A5AULL);
      CHECK(Got[1] == 0x5A5A5A5A5A5A5A5AULL);

      // pcmpeqd xmm1, xmm1; pshufb xmm0, xmm1; ret
      Code = {0x66, 0x0F, 0x76, 0xC9, 0x66, 0x0F, 0x38, 0x00, 0xC1, 0xC3};
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, {0x080706050403025AULL, 0x100F0E0D0C0B0A09ULL, 0, 0});
      Env.Execute();
      const auto Zero = Env.GetYmm(0);
      CHECK(Zero[0] == 0);
      CHECK(Zero[1] == 0);
    }
  } else {
    Env.CompileOnly({0x66, 0x0F, 0xEF, 0xC9, 0x66, 0x0F, 0x38, 0x00, 0xC1, 0xC3}); // pxor; pshufb
  }

  const ModeSpec SSE4aModes[] = {
    {.Name = "AdvSIMD+SSE4a", .EnableSVE256 = false, .EnableSSE4a = true},
    {.Name = "SVE256+SSE4a", .EnableSVE256 = true, .EnableSSE4a = true},
  };
  const std::pair<uint8_t, uint8_t> Cases[] = {
    {0, 0},   {0, 12},  {0, 31},  {0, 63},  {32, 32}, {1, 0},  {1, 63}, {7, 5},
    {16, 40}, {24, 48}, {31, 16}, {31, 31}, {48, 8},  {63, 0}, {63, 1}, {63, 63},
  };
  const uint64_t Base = 0xFEDCBA9876543210ULL;
  const uint64_t SrcVal = 0x123456789ABCDEF0ULL;
  const uint64_t DirtyHi = 0xB76472A37404B890ULL;
  const uint64_t High0 = 0x24426B4C72F110ADULL;
  const uint64_t High1 = 0x8A6789F2D415A567ULL;

  for (const auto& Mode : SSE4aModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      if (!Env.CanExecute) {
        Env.CompileOnly({0x66, 0x0F, 0x78, 0xC0, 0x3F, 0x00, 0xC3});
        Env.CompileOnly({0x66, 0x0F, 0x78, 0xC0, 0x3F, 0x3F, 0xC3});
        Env.CompileOnly({0x66, 0x0F, 0x78, 0xC0, 0x00, 0x1F, 0xC3});
        Env.CompileOnly({0xF2, 0x0F, 0x78, 0xC1, 0x20, 0x20, 0xC3});
        Env.CompileOnly({0x66, 0x0F, 0x79, 0xC1, 0xC3});
        Env.CompileOnly({0xF2, 0x0F, 0x79, 0xC1, 0xC3});
        continue;
      }

      // EXTRQ immediate: 66 0F 78 C0 imm8(len) imm8(idx)
      for (auto [Len, Idx] : Cases) {
        fextl::vector<uint8_t> Code = {0x66, 0x0F, 0x78, 0xC0, Len, Idx, 0xC3};
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {Base, DirtyHi, High0, High1});
        Env.Execute();
        const uint64_t Mask = ~0ULL >> (Len == 0 ? 0 : (64 - Len));
        const uint64_t Expected = (Base >> Idx) & Mask;
        const auto Got = Env.GetYmm(0);
        CHECK(Got[0] == Expected);
        CHECK(Got[1] == 0);
        CHECK(Got[2] == High0);
        CHECK(Got[3] == High1);
      }

      // INSERTQ immediate: F2 0F 78 C1 imm8(len) imm8(idx)
      for (auto [Len, Idx] : Cases) {
        fextl::vector<uint8_t> Code = {0xF2, 0x0F, 0x78, 0xC1, Len, Idx, 0xC3};
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {Base, DirtyHi, High0, High1});
        Env.SetYmm(1, {SrcVal, 0xCCCCCCCCCCCCCCCCULL, 0, 0});
        Env.Execute();
        const uint64_t Mask0 = ~0ULL >> (Len == 0 ? 0 : (64 - Len));
        const uint64_t ShiftedMask = Mask0 << Idx;
        const uint64_t Expected = (Base & ~ShiftedMask) | ((SrcVal & Mask0) << Idx);
        const auto Got = Env.GetYmm(0);
        CHECK(Got[0] == Expected);
        CHECK(Got[1] == 0);
        CHECK(Got[2] == High0);
        CHECK(Got[3] == High1);
      }

      // EXTRQ reg-reg (66 0F 79 C1) and INSERTQ reg-reg (F2 0F 79 C1) with dirty upper selector bits
      {
        fextl::vector<uint8_t> Code = {0x66, 0x0F, 0x79, 0xC1, 0xC3};
        Env.LoadCode(Code);
        for (auto [Len, Idx] : Cases) {
          const uint64_t DirtySel = 0xDEAD0000BEEF0000ULL | (uint64_t(Idx | 0xC0U) << 8) | uint64_t(Len | 0xC0U);
          Env.ResetRunState();
          Env.SetYmm(0, {Base, DirtyHi, High0, High1});
          Env.SetYmm(1, {DirtySel, 0, 0, 0});
          Env.Execute();
          const uint64_t Mask = ~0ULL >> (Len == 0 ? 0 : (64 - Len));
          const auto Got = Env.GetYmm(0);
          CHECK(Got[0] == ((Base >> Idx) & Mask));
          CHECK(Got[1] == 0);
          CHECK(Got[2] == High0);
          CHECK(Got[3] == High1);
        }

        Code = {0xF2, 0x0F, 0x79, 0xC1, 0xC3};
        Env.LoadCode(Code);
        for (auto [Len, Idx] : Cases) {
          const uint64_t DirtySel = 0xCAFE0000F00D0000ULL | (uint64_t(Idx | 0xC0U) << 8) | uint64_t(Len | 0xC0U);
          Env.ResetRunState();
          Env.SetYmm(0, {Base, DirtyHi, High0, High1});
          Env.SetYmm(1, {SrcVal, DirtySel, 0, 0});
          Env.Execute();
          const uint64_t Mask0 = ~0ULL >> (Len == 0 ? 0 : (64 - Len));
          const uint64_t Expected = (Base & ~(Mask0 << Idx)) | ((SrcVal & Mask0) << Idx);
          const auto Got = Env.GetYmm(0);
          CHECK(Got[0] == Expected);
          CHECK(Got[1] == 0);
          CHECK(Got[2] == High0);
          CHECK(Got[3] == High1);
        }
      }

      // MMX 64-bit immediate shifts exercise OpSize::i64Bit paths in VUShrI/VSShrI/VShlI.
      {
        struct MmxShiftCase {
          uint8_t Op;
          uint8_t ModRM;
          uint8_t Shift;
          uint64_t In;
          uint64_t Expected;
        };
        const MmxShiftCase MmxCases[] = {
          {0x71, 0xD0, 5, 0x80017FFF00201234ULL, 0x040003FF00010091ULL},  // psrlw mm0, 5
          {0x71, 0xE0, 5, 0x80017FFF0020F000ULL, 0xFC0003FF0001FF80ULL},  // psraw mm0, 5
          {0x71, 0xE0, 20, 0x80017FFF0020F000ULL, 0xFFFF00000000FFFFULL}, // psraw mm0, 20 (clamped)
          {0x71, 0xF0, 5, 0x80017FFF00201234ULL, 0x0020FFE004004680ULL},  // psllw mm0, 5
          {0x72, 0xD0, 5, 0x800000207FFFFFFFULL, 0x0400000103FFFFFFULL},  // psrld mm0, 5
          {0x72, 0xE0, 5, 0x800000207FFFFFFFULL, 0xFC00000103FFFFFFULL},  // psrad mm0, 5
          {0x72, 0xE0, 40, 0x800000207FFFFFFFULL, 0xFFFFFFFF00000000ULL}, // psrad mm0, 40 (clamped)
          {0x72, 0xF0, 5, 0x800000207FFFFFFFULL, 0x00000400FFFFFFE0ULL},  // pslld mm0, 5
          {0x73, 0xD0, 5, 0x8000000000000020ULL, 0x0400000000000001ULL},  // psrlq mm0, 5
          {0x73, 0xF0, 5, 0x8000000000000020ULL, 0x0000000000000400ULL},  // psllq mm0, 5
        };
        for (const auto& C : MmxCases) {
          Env.LoadCode({0x0F, C.Op, C.ModRM, C.Shift, 0xC3});
          Env.ResetRunState();
          Env.SetMM(0, C.In);
          Env.Execute();
          CHECK(Env.GetMM(0) == C.Expected);
        }
      }
    }
  }

#if defined(VIXL_DISASSEMBLER)
  for (const auto& Mode : SSE4aModes) {
    DYNAMIC_SECTION(fextl::fmt::format("{} disasm", Mode.Name)) {
      JITEnv DisasmEnv(Mode, /*EnableDisasm=*/true);

      // extrq xmm0, 0, 0 -> 64-bit mov .8b (never .2d)
      {
        auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm({0x66, 0x0F, 0x78, 0xC0, 0x00, 0x00, 0xC3}));
        CHECK(AnyLineContains(Body, "mov "));
        CHECK(AnyLineContains(Body, ".8b"));
        CHECK_FALSE(AnyLineContains(Body, ".2d"));
      }

      // extrq xmm0, 0, 31 -> scalar ushr d, d, #31 (never .2d)
      {
        auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm({0x66, 0x0F, 0x78, 0xC0, 0x00, 0x1F, 0xC3}));
        CHECK(AnyLineContains(Body, "ushr d"));
        CHECK(AnyLineContains(Body, "#31"));
        CHECK_FALSE(AnyLineContains(Body, ".2d"));
      }

      // extrq xmm0, 63, 63 -> scalar ushr d, d, #63 (never .2d)
      {
        auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm({0x66, 0x0F, 0x78, 0xC0, 0x3F, 0x3F, 0xC3}));
        CHECK(AnyLineContains(Body, "ushr d"));
        CHECK(AnyLineContains(Body, "#63"));
        CHECK_FALSE(AnyLineContains(Body, ".2d"));
      }

      // extrq xmm0, 63, 0 -> scalar shl d, d, #1 + ushr d, d, #1 (never .2d)
      {
        auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm({0x66, 0x0F, 0x78, 0xC0, 0x3F, 0x00, 0xC3}));
        CHECK(AnyLineContains(Body, "shl d"));
        CHECK(AnyLineContains(Body, "ushr d"));
        CHECK(AnyLineContains(Body, "#1"));
        CHECK_FALSE(AnyLineContains(Body, ".2d"));
      }

      // extrq xmm0, 31, 31 -> scalar shl d, d, #2 + ushr d, d, #33 (never .2d)
      {
        auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm({0x66, 0x0F, 0x78, 0xC0, 0x1F, 0x1F, 0xC3}));
        CHECK(AnyLineContains(Body, "shl d"));
        CHECK(AnyLineContains(Body, "#2"));
        CHECK(AnyLineContains(Body, "ushr d"));
        CHECK(AnyLineContains(Body, "#33"));
        CHECK_FALSE(AnyLineContains(Body, ".2d"));
      }

      // insertq xmm0, xmm1, 32, 32 -> 64-bit zip1 .2s (never .4s)
      {
        auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm({0xF2, 0x0F, 0x78, 0xC1, 0x20, 0x20, 0xC3}));
        CHECK(AnyLineContains(Body, "zip1 "));
        CHECK(AnyLineContains(Body, ".2s"));
        CHECK_FALSE(AnyLineContains(Body, ".4s"));
      }

      // MMX 64-bit immediate shifts emit 64-bit .4h / .2s / scalar d encodings (never .8h / .4s / .2d)
      {
        auto BodyW = BodyBeforeRet(DisasmEnv.CompileDisasm({0x0F, 0x71, 0xD0, 0x05, 0xC3}));
        CHECK(AnyLineContains(BodyW, "ushr "));
        CHECK(AnyLineContains(BodyW, ".4h"));
        CHECK_FALSE(AnyLineContains(BodyW, ".8h"));

        auto BodyWS = BodyBeforeRet(DisasmEnv.CompileDisasm({0x0F, 0x71, 0xE0, 0x05, 0xC3}));
        CHECK(AnyLineContains(BodyWS, "sshr "));
        CHECK(AnyLineContains(BodyWS, ".4h"));
        CHECK_FALSE(AnyLineContains(BodyWS, ".8h"));

        auto BodyD = BodyBeforeRet(DisasmEnv.CompileDisasm({0x0F, 0x72, 0xF0, 0x05, 0xC3}));
        CHECK(AnyLineContains(BodyD, "shl "));
        CHECK(AnyLineContains(BodyD, ".2s"));
        CHECK_FALSE(AnyLineContains(BodyD, ".4s"));

        auto BodyQR = BodyBeforeRet(DisasmEnv.CompileDisasm({0x0F, 0x73, 0xD0, 0x05, 0xC3}));
        CHECK(AnyLineContains(BodyQR, "ushr d"));
        CHECK_FALSE(AnyLineContains(BodyQR, ".2d"));

        auto BodyQL = BodyBeforeRet(DisasmEnv.CompileDisasm({0x0F, 0x73, 0xF0, 0x05, 0xC3}));
        CHECK(AnyLineContains(BodyQL, "shl d"));
        CHECK_FALSE(AnyLineContains(BodyQL, ".2d"));
      }
    }
  }
#endif
}

TEST_CASE("FMA3 128-bit scalar/packed, VPERMQ 256-selector sweep, VPMADDWD 256-bit", "[VectorFlagsDispatcherOpt][SVE256]") {
  const ModeSpec Modes[] = {
    {"SVE256", true, false, false, false, false},
    {"SVE256+AFP", true, false, true, true, false},
  };

  for (const auto& Mode : Modes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      if (!Env.CanExecute) {
        Env.CompileOnly({0xC5, 0xED, 0xEF, 0xD2, 0xC4, 0xE2, 0x75, 0x00, 0xC2, 0xC3});
        Env.CompileOnly({0xC4, 0xE2, 0x71, 0xB9, 0xC2, 0xC3});       // vfmadd231ss xmm0, xmm1, xmm2
        Env.CompileOnly({0xC4, 0xE3, 0xFD, 0x00, 0xC1, 0x39, 0xC3}); // vpermq ymm0, ymm1, 0x39
        Env.CompileOnly({0xC4, 0xE1, 0x75, 0xF5, 0xC2, 0xC3});       // vpmaddwd ymm0, ymm1, ymm2
        continue;
      }

      // A zero byte selector must broadcast a different byte from each 128-bit half.
      {
        // vpxor ymm2, ymm2, ymm2; vpshufb ymm0, ymm1, ymm2; ret
        Env.LoadCode({0xC5, 0xED, 0xEF, 0xD2, 0xC4, 0xE2, 0x75, 0x00, 0xC2, 0xC3});
        Env.ResetRunState();
        Env.SetYmm(1, {0x1234, 0, 0x5678, 0});
        Env.Execute();
        const YmmVal Expected {0x3434343434343434ULL, 0x3434343434343434ULL, 0x7878787878787878ULL, 0x7878787878787878ULL};
        CHECK(Env.GetYmm(0) == Expected);
      }

      // 1) Scalar and packed 128-bit FMA3: verify exact arithmetic, scalar upper [127:32] preservation, and [255:128] zeroing!
      const float F0[4] = {2.0f, 11.0f, 22.0f, 33.0f};
      const float F1[4] = {3.0f, 4.0f, 5.0f, 6.0f};
      const float F2[4] = {7.0f, 8.0f, 9.0f, 10.0f};
      YmmVal V0 {}, V1 {}, V2 {};
      std::memcpy(V0.data(), F0, 16);
      V0[2] = 0xAAAAAAAAAAAAAAAAULL;
      V0[3] = 0xBBBBBBBBBBBBBBBBULL;
      std::memcpy(V1.data(), F1, 16);
      V1[2] = 0xCCCCCCCCCCCCCCCCULL;
      V1[3] = 0xDDDDDDDDDDDDDDDDULL;
      std::memcpy(V2.data(), F2, 16);
      V2[2] = 0xEEEEEEEEEEEEEEEEULL;
      V2[3] = 0xFFFFFFFFFFFFFFFFULL;

      // vfmadd132ss, vfmsub132ss, vfnmadd132ss, vfnmsub132ss, vfmadd231ss
      struct ScalarFmaCase {
        uint8_t Op;
        float Expected0;
      };
      const ScalarFmaCase ScalarCases[] = {
        {0x99, 2.0f * 7.0f + 3.0f},  // vfmadd132ss
        {0x9B, 2.0f * 7.0f - 3.0f},  // vfmsub132ss
        {0x9D, -2.0f * 7.0f + 3.0f}, // vfnmadd132ss
        {0x9F, -2.0f * 7.0f - 3.0f}, // vfnmsub132ss
        {0xB9, 3.0f * 7.0f + 2.0f},  // vfmadd231ss (Upper == Addend AFP path!)
      };
      for (const auto& C : ScalarCases) {
        fextl::vector<uint8_t> Code;
        AppendVEX3(Code, 2, 1, false, 1, C.Op, ModRMReg(0, 2), false);
        Code.push_back(0xC3);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, V0);
        Env.SetYmm(1, V1);
        Env.SetYmm(2, V2);
        Env.Execute();

        const auto Got = Env.GetYmm(0);
        float GotF[4];
        std::memcpy(GotF, Got.data(), 16);
        CHECK(GotF[0] == C.Expected0);
        CHECK(GotF[1] == F0[1]);
        CHECK(GotF[2] == F0[2]);
        CHECK(GotF[3] == F0[3]);
        CHECK(Got[2] == 0);
        CHECK(Got[3] == 0);
      }

      // Packed 128-bit vfmadd231ps, vfmsub231ps, vfnmadd231ps, vfnmsub231ps, vfmaddsub132ps -> MUST zero [255:128]
      const uint8_t PackedOps[] = {0xB8, 0xBA, 0xBC, 0xBE, 0x96};
      for (uint8_t Op : PackedOps) {
        fextl::vector<uint8_t> Code;
        AppendVEX3(Code, 2, 1, false, 1, Op, ModRMReg(0, 2), false);
        Code.push_back(0xC3);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, V0);
        Env.SetYmm(1, V1);
        Env.SetYmm(2, V2);
        Env.Execute();

        const auto Got = Env.GetYmm(0);
        CHECK(Got[2] == 0);
        CHECK(Got[3] == 0);
      }

      // 2) VPERMQ exhaustive 256-selector sweep on SVE256
      if (!Mode.EnableAFP) {
        const YmmVal In = {0x1111111111111111ULL, 0x2222222222222222ULL, 0x3333333333333333ULL, 0x4444444444444444ULL};
        for (uint32_t Imm = 0; Imm < 256; ++Imm) {
          fextl::vector<uint8_t> Code;
          AppendVEX3(Code, 3, 1, true, 0, 0x00, ModRMReg(0, 1), true); // vpermq ymm0, ymm1, imm8
          Code.push_back(static_cast<uint8_t>(Imm));
          Code.push_back(0xC3);
          Env.LoadCode(Code);
          Env.ResetRunState();
          Env.SetYmm(0, {0, 0, 0, 0});
          Env.SetYmm(1, In);
          Env.Execute();
          const auto Got = Env.GetYmm(0);
          CHECK(Got[0] == In[Imm & 3U]);
          CHECK(Got[1] == In[(Imm >> 2U) & 3U]);
          CHECK(Got[2] == In[(Imm >> 4U) & 3U]);
          CHECK(Got[3] == In[(Imm >> 6U) & 3U]);
        }

        // 3) VPMADDWD 256-bit (including -32768 * -32768 + -32768 * -32768 wraparound)
        const int16_t A16[16] = {-32768, -32768, 100, -200, 32767, 1, -50, 75, 10, 20, -30, -40, 1000, -1000, 7, -9};
        const int16_t B16[16] = {-32768, -32768, 3, 4, 2, -100, 10, -20, -5, 6, 7, -8, 9, 11, -13, 15};
        YmmVal VA {}, VB {};
        std::memcpy(VA.data(), A16, sizeof(A16));
        std::memcpy(VB.data(), B16, sizeof(B16));

        fextl::vector<uint8_t> Code;
        AppendVEX3(Code, 1, 1, true, 1, 0xF5, ModRMReg(0, 2)); // vpmaddwd ymm0, ymm1, ymm2
        Code.push_back(0xC3);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(1, VA);
        Env.SetYmm(2, VB);
        Env.Execute();

        const auto Got = Env.GetYmm(0);
        int32_t Got32[8];
        std::memcpy(Got32, Got.data(), sizeof(Got32));
        for (int i = 0; i < 8; ++i) {
          const uint32_t Exp = static_cast<uint32_t>(static_cast<int32_t>(A16[2 * i]) * static_cast<int32_t>(B16[2 * i])) +
                               static_cast<uint32_t>(static_cast<int32_t>(A16[2 * i + 1]) * static_cast<int32_t>(B16[2 * i + 1]));
          CHECK(static_cast<uint32_t>(Got32[i]) == Exp);
        }
      }
    }
  }

#if defined(VIXL_DISASSEMBLER)
  // Compile-only SVE256 codegen checks (safe on non-SVE256 native ARM64 hosts).
  {
    JITEnv DisasmEnv(ModeSpec {"SVE256+AFP", /*EnableSVE256=*/true, false, /*EnableAFP=*/true, true, false}, /*EnableDisasm=*/true);

    // vfmadd231ss xmm0, xmm1, xmm2 under SVE256+AFP -> direct scalar fmadd (no extra ins/mov).
    {
      fextl::vector<uint8_t> Code;
      AppendVEX3(Code, 2, 1, false, 1, 0xB9, ModRMReg(0, 2), false);
      Code.push_back(0xC3);
      auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
      CHECK(AnyLineContains(Body, "fmadd s"));
      CHECK(Body.size() <= 2);
    }

    // vpermq ymm0, ymm1, imm8 on SVE256 -> bounded <= 6 insns across rotated/mixed/half selectors.
    for (uint8_t Imm : {0x04U, 0x06U, 0x07U, 0x39U, 0x4EU, 0x93U, 0xD2U}) {
      fextl::vector<uint8_t> Code;
      AppendVEX3(Code, 3, 1, true, 0, 0x00, ModRMReg(0, 1), true);
      Code.push_back(Imm);
      Code.push_back(0xC3);
      auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
      INFO(fextl::fmt::format("vpermq imm=0x{:02x}", Imm));
      CHECK(Body.size() <= 6);
    }

    // vpmaddwd ymm0, ymm1, ymm2 on SVE256 -> AdvSIMD split halves (smull + addp).
    {
      fextl::vector<uint8_t> Code;
      AppendVEX3(Code, 1, 1, true, 1, 0xF5, ModRMReg(0, 2));
      Code.push_back(0xC3);
      auto Body = BodyBeforeRet(DisasmEnv.CompileDisasm(Code));
      for (const auto* Mnemonic : {"smull ", "smull2 ", "addp "}) {
        CHECK(CountContaining(Body, Mnemonic) == 2);
      }
      CHECK(Body.size() <= 10);
    }
  }
#endif
}

TEST_CASE("SHLD by 1, narrow SAR/SHR/SHL, LAHF/PUSHFQ", "[VectorFlagsDispatcherOpt][Flags]") {
  const ModeSpec Modes[] = {
    {"NoFlagM", false, false, false, false, false},
    {"FlagM", false, false, false, true, false},
    {"FlagM+APFLG", false, false, false, true, true},
  };

  for (const auto& Mode : Modes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      if (!Env.CanExecute) {
        Env.CompileOnly({0x0F, 0xA4, 0xF7, 0x01, 0x9C, 0x58, 0xC3}); // shld edi, esi, 1; pushfq; pop rax
        continue;
      }

      // 1) SHLD r32, r32, 1 and SHLD r64, r64, 1 (standalone and mid-block)
      {
        // shld edi, esi, 1; pushfq; pop rax; ret -> 0F A4 F7 01
        fextl::vector<uint8_t> Code32 = {0x0F, 0xA4, 0xF7, 0x01};
        AppendPushfqPopRaxRet(Code32);
        Env.LoadCode(Code32);
        const uint32_t Vals32[] = {0x00000000U, 0x00000001U, 0x40000000U, 0x7FFFFFFFU, 0x80000000U, 0xC0000000U, 0xFFFFFFFFU, 0x80000001U};
        for (uint32_t D : Vals32) {
          for (uint32_t S : {0x00000000U, 0x80000000U, 0x7FFFFFFFU}) {
            Env.ResetRunState(D, S);
            Env.Execute();
            const uint32_t ExpRes = (D << 1U) | (S >> 31U);
            const uint64_t ExpFlags = ((D >> 31U) ? FLAG_CF : 0) | (((D ^ ExpRes) >> 31U) ? FLAG_OF : 0) | ((ExpRes == 0) ? FLAG_ZF : 0) |
                                      ((ExpRes >> 31U) ? FLAG_SF : 0) | (EvenParity8(static_cast<uint8_t>(ExpRes)) ? FLAG_PF : 0);
            CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] == ExpRes);
            CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & (FLAG_ALL6 & ~FLAG_AF)) == ExpFlags);
          }
        }

        // shld rdi, rsi, 1; pushfq; pop rax; ret -> 48 0F A4 F7 01
        fextl::vector<uint8_t> Code64 = {0x48, 0x0F, 0xA4, 0xF7, 0x01};
        AppendPushfqPopRaxRet(Code64);
        Env.LoadCode(Code64);
        const uint64_t Vals64[] = {0ULL, 1ULL, 1ULL << 62, (1ULL << 63) - 1, 1ULL << 63, 0xC000000000000000ULL, ~0ULL};
        for (uint64_t D : Vals64) {
          for (uint64_t S : {0ULL, 1ULL << 63}) {
            Env.ResetRunState(D, S);
            Env.Execute();
            const uint64_t ExpRes = (D << 1U) | (S >> 63U);
            const uint64_t ExpFlags = ((D >> 63U) ? FLAG_CF : 0) | (((D ^ ExpRes) >> 63U) ? FLAG_OF : 0) | ((ExpRes == 0) ? FLAG_ZF : 0) |
                                      ((ExpRes >> 63U) ? FLAG_SF : 0) | (EvenParity8(static_cast<uint8_t>(ExpRes)) ? FLAG_PF : 0);
            CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] == ExpRes);
            CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & (FLAG_ALL6 & ~FLAG_AF)) == ExpFlags);
          }
        }
      }

      // 2) Over-width 8-bit SHL: shl dil, 8 (40 C0 E7 08) -> result 0, ZF=1, PF=1, SF=CF=OF=0
      {
        fextl::vector<uint8_t> Code = {0x40, 0xC0, 0xE7, 0x08};
        AppendPushfqPopRaxRet(Code);
        Env.LoadCode(Code);
        for (uint64_t In : {0x00ULL, 0x01ULL, 0x80ULL, 0xFFULL, 0xDEADBEEF000000A5ULL}) {
          Env.ResetRunState(In);
          Env.Execute();
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] & 0xFFULL) == 0);
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & (FLAG_ALL6 & ~FLAG_AF)) == (FLAG_ZF | FLAG_PF));
        }
      }

      // 3) Narrow 8-bit SAR & SHR immediate (Shift=1, 3, 7, 8) + 16-bit SHRD dirty upper guard
      {
        const uint8_t Shifts[] = {1, 3, 7, 8};
        const uint8_t Inputs[] = {0x00, 0x01, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF};
        for (uint8_t Sh : Shifts) {
          // sar dil, Sh : 40 C0 FF Sh
          fextl::vector<uint8_t> CodeSar = {0x40, 0xC0, 0xFF, Sh};
          AppendPushfqPopRaxRet(CodeSar);
          Env.LoadCode(CodeSar);
          for (uint8_t In : Inputs) {
            Env.ResetRunState(0x12345600ULL | In);
            Env.Execute();
            const int8_t SignedIn = static_cast<int8_t>(In);
            const uint8_t ExpRes = static_cast<uint8_t>(Sh < 8 ? (SignedIn >> Sh) : (SignedIn < 0 ? -1 : 0));
            const bool ExpCF = Sh < 8 ? ((In >> (Sh - 1)) & 1U) != 0 : (In >> 7U) != 0;
            const uint64_t ExpFlags =
              (ExpCF ? FLAG_CF : 0) | (ExpRes == 0 ? FLAG_ZF : 0) | ((ExpRes & 0x80U) ? FLAG_SF : 0) | (EvenParity8(ExpRes) ? FLAG_PF : 0);
            CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] & 0xFFULL) == ExpRes);
            CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & (FLAG_ALL6 & ~FLAG_AF)) == ExpFlags);
          }

          // shr dil, Sh : 40 C0 EF Sh
          fextl::vector<uint8_t> CodeShr = {0x40, 0xC0, 0xEF, Sh};
          AppendPushfqPopRaxRet(CodeShr);
          Env.LoadCode(CodeShr);
          for (uint8_t In : Inputs) {
            Env.ResetRunState(0x12345600ULL | In);
            Env.Execute();
            const uint8_t ExpRes = Sh < 8 ? static_cast<uint8_t>(In >> Sh) : 0;
            const bool ExpCF = ((In >> (Sh - 1)) & 1U) != 0;
            const bool ExpOF = (Sh == 1) && ((In & 0x80U) != 0);
            const uint64_t ExpFlags = (ExpCF ? FLAG_CF : 0) | (ExpOF ? FLAG_OF : 0) | (ExpRes == 0 ? FLAG_ZF : 0) |
                                      ((ExpRes & 0x80U) ? FLAG_SF : 0) | (EvenParity8(ExpRes) ? FLAG_PF : 0);
            CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] & 0xFFULL) == ExpRes);
            CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & (FLAG_ALL6 & ~FLAG_AF)) == ExpFlags);
          }
        }

        // 16-bit SHRD with dirty upper 16 bits in RDI/RSI must still compute exact 16-bit SF/ZF/PF/CF/OF
        // shrd di, si, 1 : 66 0F AC F7 01
        fextl::vector<uint8_t> CodeShrd16 = {0x66, 0x0F, 0xAC, 0xF7, 0x01};
        AppendPushfqPopRaxRet(CodeShrd16);
        Env.LoadCode(CodeShrd16);
        Env.ResetRunState(0xFFFF0000ULL | 0x0001ULL, 0xAAAA0000ULL | 0x0000ULL);
        Env.Execute();
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] & 0xFFFFULL) == 0x0000ULL);
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & (FLAG_ALL6 & ~FLAG_AF)) == (FLAG_CF | FLAG_ZF | FLAG_PF));
      }

      // 4) LAHF after integer add and after UCOMISS (LT/EQ/GT/Unordered)
      {
        // add edi, esi; lahf; movzx eax, ah; ret -> 01 F7 9F 0F B6 C4 C3
        fextl::vector<uint8_t> CodeAddLahf = {0x01, 0xF7, 0x9F, 0x0F, 0xB6, 0xC4, 0xC3};
        Env.LoadCode(CodeAddLahf);
        for (uint32_t A : {0x00U, 0x0FU, 0x7FU, 0x80U, 0xFFU, 0xFFFFFFFFU}) {
          for (uint32_t B : {0x00U, 0x01U, 0x03U, 0x80U}) {
            Env.ResetRunState(A, B);
            Env.Execute();
            const uint64_t Sum64 = uint64_t(A) + uint64_t(B);
            const uint32_t Sum32 = static_cast<uint32_t>(Sum64);
            const uint8_t ExpAH = static_cast<uint8_t>(
              0x02U | ((Sum64 >> 32U) ? 0x01U : 0U) | (EvenParity8(static_cast<uint8_t>(Sum32)) ? 0x04U : 0U) |
              ((((A ^ B ^ Sum32) & 0x10U) != 0) ? 0x10U : 0U) | (Sum32 == 0 ? 0x40U : 0U) | ((Sum32 & 0x80000000U) ? 0x80U : 0U));
            CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ExpAH);
          }
        }

        // ucomiss xmm0, xmm1; lahf; movzx eax, ah; ret -> 0F 2E C1 9F 0F B6 C4 C3
        fextl::vector<uint8_t> CodeUcomissLahf = {0x0F, 0x2E, 0xC1, 0x9F, 0x0F, 0xB6, 0xC4, 0xC3};
        Env.LoadCode(CodeUcomissLahf);
        struct FpCmp {
          float A, B;
          uint8_t ExpAH;
        };
        const FpCmp CmpCases[] = {
          {1.0f, 2.0f, 0x02U | 0x01U},          // LT: CF=1
          {2.0f, 2.0f, 0x02U | 0x40U},          // EQ: ZF=1
          {3.0f, 2.0f, 0x02U},                  // GT: 0
          {std::nanf(""), 1.0f, 0x02U | 0x45U}, // UNORD: ZF=1, PF=1, CF=1
        };
        for (const auto& C : CmpCases) {
          YmmVal VA {}, VB {};
          std::memcpy(VA.data(), &C.A, 4);
          std::memcpy(VB.data(), &C.B, 4);
          Env.ResetRunState();
          Env.SetYmm(0, VA);
          Env.SetYmm(1, VB);
          Env.Execute();
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == C.ExpAH);
        }
      }
    }
  }

#if defined(VIXL_DISASSEMBLER)
  // Verify SHLD ..., 1 uses ADCS and LAHF (non-APFLG) uses BFI instead of ORN.
  {
    JITEnv FlagMEnv(ModeSpec {"FlagM", false, false, false, true, false}, /*EnableDisasm=*/true);
    auto BodyShld = BodyBeforeRet(FlagMEnv.CompileDisasm({0x0F, 0xA4, 0xF7, 0x01, 0xC3}));
    CHECK(AnyLineContains(BodyShld, "adcs"));

    auto BodyLahf = BodyBeforeRet(FlagMEnv.CompileDisasm({0x9F, 0xC3}));
    CHECK(AnyLineContains(BodyLahf, "bfi"));
    CHECK_FALSE(AnyLineContains(BodyLahf, "orn"));
  }
#endif
}

#endif
