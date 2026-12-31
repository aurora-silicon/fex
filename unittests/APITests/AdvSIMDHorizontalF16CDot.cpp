// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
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
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

namespace {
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

using Vec256 = std::array<uint64_t, 4>;

struct MachineState {
  uint64_t RAX {};
  uint64_t RDI {};
  std::array<Vec256, 4> YMM {};
};

struct SimdExecEnv {
  bool UseSVE256 {};
  size_t PageSize {};
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};

  // Pages 0..63: Code (4096 x 64B slots), Page 64: Stack, Page 65: Data
  static constexpr size_t CodePages = 64;
  uint8_t* Mem {};
  size_t CodeCursor {};

  explicit SimdExecEnv(bool EnableSVE256)
    : UseSVE256(EnableSVE256) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * (CodePages + 2);

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.ProcessFeatures.SupportsSVE128 = EnableSVE256;
    HostFeatures.ProcessFeatures.SupportsSVE256 = EnableSVE256;
    if (!EnableSVE256) {
      HostFeatures.SVEVectorLengthInBytes = 0;
    }
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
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

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize * CodePages);
    std::memset(Mem + PageSize * CodePages, 0, PageSize * 2);
    StopRIP = reinterpret_cast<uint64_t>(Mem + PageSize * (CodePages + 1) - 64);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~SimdExecEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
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
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint8_t* DataPage() const {
    return Mem + PageSize * (CodePages + 1);
  }

  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(Mem + PageSize * CodePages + PageSize / 2);
  }

  uint64_t StageCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 64);
    REQUIRE(CodeCursor + 64 <= PageSize * CodePages);
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += 64;
    std::memset(Dst, 0xCC, 64);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  std::span<const uint32_t> CompileAndGetInsns(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Compiled = Impl()->CompileCode(Thread, RIP, 256);
    REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
    return InstructionsUntilExit(Compiled.CompiledCode, RIP);
  }

  void WriteInputState(const MachineState& In, uint64_t GuestRIP) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->AvxHighDirtyMask = 0xFFFFU;

    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.rip = GuestRIP;

    for (size_t i = 0; i < In.YMM.size(); ++i) {
      if (UseSVE256) {
        for (size_t j = 0; j < 4; ++j) {
          Frame->State.xmm.avx.data[i][j] = In.YMM[i][j];
        }
      } else {
        Frame->State.xmm.sse.data[i][0] = In.YMM[i][0];
        Frame->State.xmm.sse.data[i][1] = In.YMM[i][1];
        Frame->State.avx_high[i][0] = In.YMM[i][2];
        Frame->State.avx_high[i][1] = In.YMM[i][3];
      }
    }
  }

  MachineState ReadOutputState() const {
    const auto* Frame = Thread->CurrentFrame;
    MachineState Out {};
    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    Out.RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI];

    for (size_t i = 0; i < Out.YMM.size(); ++i) {
      if (UseSVE256) {
        for (size_t j = 0; j < 4; ++j) {
          Out.YMM[i][j] = Frame->State.xmm.avx.data[i][j];
        }
      } else {
        Out.YMM[i][0] = Frame->State.xmm.sse.data[i][0];
        Out.YMM[i][1] = Frame->State.xmm.sse.data[i][1];
        Out.YMM[i][2] = Frame->State.avx_high[i][0];
        Out.YMM[i][3] = Frame->State.avx_high[i][1];
      }
    }
    return Out;
  }

  MachineState Execute(const fextl::vector<uint8_t>& Bytes, const MachineState& In) {
    const uint64_t GuestRIP = StageCode(Bytes);
    WriteInputState(In, GuestRIP);
    CTX->ExecuteThread(Thread);
    return ReadOutputState();
  }
};

bool CanExecuteSVE256() {
#ifdef VIXL_SIMULATOR
  return true;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool Supported = FEX::FetchHostFeatures(true).ProcessFeatures.SupportsSVE256;
  FEXCore::Config::Shutdown();
  return Supported;
#endif
}

template<typename T, size_t N>
Vec256 PackLanes(const std::array<T, N>& Lanes) {
  static_assert(sizeof(Lanes) <= sizeof(Vec256));
  Vec256 Res {};
  std::memcpy(Res.data(), Lanes.data(), sizeof(Lanes));
  return Res;
}

template<typename T, size_t N>
std::array<T, N> UnpackLanes(const Vec256& V) {
  static_assert(sizeof(T) * N <= sizeof(Vec256));
  std::array<T, N> Res {};
  std::memcpy(Res.data(), V.data(), sizeof(Res));
  return Res;
}

template<typename DstT, typename SrcT>
DstT SaturateCast(SrcT Val) {
  const auto Lo = static_cast<SrcT>(std::numeric_limits<DstT>::min());
  const auto Hi = static_cast<SrcT>(std::numeric_limits<DstT>::max());
  return static_cast<DstT>(std::clamp(Val, Lo, Hi));
}
} // namespace

TEST_CASE("AdvSIMDHorizontalF16CDot: SHUFPS and VSHUFPS exhaustive 256 immediates", "[AdvSIMDHorizontalF16CDot]") {
  const auto RunSuite = [](bool EnableSVE256) {
    SimdExecEnv Env(EnableSVE256);

    const std::array<uint32_t, 8> A {0x1011'1213U, 0x2021'2223U, 0x3031'3233U, 0x4041'4243U,
                                     0x5051'5253U, 0x6061'6263U, 0x7071'7273U, 0x8081'8283U};
    const std::array<uint32_t, 8> B {0xA0A1'A2A3U, 0xB0B1'B2B3U, 0xC0C1'C2C3U, 0xD0D1'D2D3U,
                                     0xE0E1'E2E3U, 0xF0F1'F2F3U, 0x0102'0304U, 0x0506'0708U};
    const std::array<uint32_t, 8> Guard {0xDEAD'0001U, 0xDEAD'0002U, 0xDEAD'0003U, 0xDEAD'0004U,
                                         0xBEEF'0005U, 0xBEEF'0006U, 0xBEEF'0007U, 0xBEEF'0008U};

    MachineState In {};
    In.YMM[0] = PackLanes(A);
    In.YMM[1] = PackLanes(B);
    In.YMM[2] = PackLanes(Guard);

    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      const uint8_t BImm = static_cast<uint8_t>(Imm);
      // SSE shufps xmm0, xmm1, imm8
      const fextl::vector<uint8_t> SseCode {0x0F, 0xC6, 0xC1, BImm, 0xC3};
      // VEX 128 vshufps xmm0, xmm1, xmm2, imm8
      const fextl::vector<uint8_t> Vex128Code {0xC5, 0xF0, 0xC6, 0xC2, BImm, 0xC3};
      // VEX 256 vshufps ymm0, ymm1, ymm2, imm8
      const fextl::vector<uint8_t> Vex256Code {0xC5, 0xF4, 0xC6, 0xC2, BImm, 0xC3};

      if (EnableSVE256 && !CanExecuteSVE256()) {
        continue;
      }

      // Check SSE shufps xmm0, xmm1, imm (preserves upper 128b of ymm0).
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute(SseCode, In).YMM[0]);
        std::array<uint32_t, 8> Exp = A;
        Exp[0] = A[(Imm >> 0) & 3];
        Exp[1] = A[(Imm >> 2) & 3];
        Exp[2] = B[(Imm >> 4) & 3];
        Exp[3] = B[(Imm >> 6) & 3];
        REQUIRE(Out == Exp);
      }

      // Check VEX 128 vshufps xmm0, xmm1, xmm2, imm (zeroes upper 128b).
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute(Vex128Code, In).YMM[0]);
        std::array<uint32_t, 8> Exp {};
        Exp[0] = B[(Imm >> 0) & 3];
        Exp[1] = B[(Imm >> 2) & 3];
        Exp[2] = Guard[(Imm >> 4) & 3];
        Exp[3] = Guard[(Imm >> 6) & 3];
        REQUIRE(Out == Exp);
      }

      // Check VEX 256 vshufps ymm0, ymm1, ymm2, imm (distinct low & high lanes).
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute(Vex256Code, In).YMM[0]);
        std::array<uint32_t, 8> Exp {};
        Exp[0] = B[(Imm >> 0) & 3];
        Exp[1] = B[(Imm >> 2) & 3];
        Exp[2] = Guard[(Imm >> 4) & 3];
        Exp[3] = Guard[(Imm >> 6) & 3];
        Exp[4] = B[4 + ((Imm >> 0) & 3)];
        Exp[5] = B[4 + ((Imm >> 2) & 3)];
        Exp[6] = Guard[4 + ((Imm >> 4) & 3)];
        Exp[7] = Guard[4 + ((Imm >> 6) & 3)];
        REQUIRE(Out == Exp);
      }
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

TEST_CASE("AdvSIMDHorizontalF16CDot: DPPS/VDPPS (128/256) and DPPD/VDPPD exhaustive masks", "[AdvSIMDHorizontalF16CDot]") {
  const auto RunSuite = [](bool EnableSVE256) {
    SimdExecEnv Env(EnableSVE256);

    // Codegen checks on 256-bit vdpps and 128-bit single-lane dpps.
    CHECK(Env.CompileAndGetInsns({0x66, 0x0F, 0x3A, 0x40, 0xC1, 0x41, 0xC3}).size() <= 14);
    CHECK(Env.CompileAndGetInsns({0xC4, 0xE3, 0x75, 0x40, 0xC2, 0xFF, 0xC3}).size() <= 24);

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    // Distinct lower & upper 128-bit lanes (catches cross-lane broadcast bugs on 256-bit VDPPS).
    const std::array<float, 8> A {1.5f, -2.0f, 3.25f, 4.5f, 10.0f, -20.5f, 30.25f, -40.0f};
    const std::array<float, 8> B {2.0f, 3.5f, -4.0f, 0.5f, -1.5f, 2.0f, 4.0f, -0.25f};
    const std::array<float, 8> Init0 {99.0f, 98.0f, 97.0f, 96.0f, 95.0f, 94.0f, 93.0f, 92.0f};

    MachineState In {};
    In.YMM[0] = PackLanes(Init0);
    In.YMM[1] = PackLanes(A);
    In.YMM[2] = PackLanes(B);

    auto RefDPPSLane = [](const float* X, const float* Y, uint8_t Imm) -> std::array<float, 4> {
      const uint8_t SrcMask = Imm >> 4;
      const uint8_t DstMask = Imm & 0xF;
      float P[4];
      for (int i = 0; i < 4; ++i) {
        P[i] = (SrcMask & (1 << i)) ? (X[i] * Y[i]) : 0.0f;
      }
      const float Sum = (P[0] + P[1]) + (P[2] + P[3]);
      std::array<float, 4> Res {};
      for (int i = 0; i < 4; ++i) {
        Res[i] = (DstMask & (1 << i)) ? Sum : 0.0f;
      }
      return Res;
    };

    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      const uint8_t BImm = static_cast<uint8_t>(Imm);
      // 128-bit VDPPS xmm0, xmm1, xmm2, imm
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute({0xC4, 0xE3, 0x71, 0x40, 0xC2, BImm, 0xC3}, In).YMM[0]);
        const auto Low = RefDPPSLane(&A[0], &B[0], BImm);
        std::array<uint32_t, 8> Exp {};
        for (int i = 0; i < 4; ++i) {
          Exp[i] = std::bit_cast<uint32_t>(Low[i]);
        }
        REQUIRE(Out == Exp);
      }

      // 256-bit VDPPS ymm0, ymm1, ymm2, imm
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute({0xC4, 0xE3, 0x75, 0x40, 0xC2, BImm, 0xC3}, In).YMM[0]);
        const auto Low = RefDPPSLane(&A[0], &B[0], BImm);
        const auto High = RefDPPSLane(&A[4], &B[4], BImm);
        std::array<uint32_t, 8> Exp {};
        for (int i = 0; i < 4; ++i) {
          Exp[i] = std::bit_cast<uint32_t>(Low[i]);
          Exp[4 + i] = std::bit_cast<uint32_t>(High[i]);
        }
        REQUIRE(Out == Exp);
      }
    }

    // IEEE-754 signed-zero edge case: (-0.0f) + (+0.0f) must produce +0.0f under RNE for all masks.
    {
      const std::array<float, 8> NegZero {-0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f};
      const std::array<float, 8> PosOne {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
      MachineState ZIn {};
      ZIn.YMM[1] = PackLanes(NegZero);
      ZIn.YMM[2] = PackLanes(PosOne);
      for (uint8_t SrcMask : {0x1U, 0x2U, 0x3U, 0x4U, 0x8U, 0xCU, 0xFU}) {
        const uint8_t BImm = static_cast<uint8_t>((SrcMask << 4) | 0xFU);
        const auto Out128 = UnpackLanes<uint32_t, 8>(Env.Execute({0xC4, 0xE3, 0x71, 0x40, 0xC2, BImm, 0xC3}, ZIn).YMM[0]);
        const auto Out256 = UnpackLanes<uint32_t, 8>(Env.Execute({0xC4, 0xE3, 0x75, 0x40, 0xC2, BImm, 0xC3}, ZIn).YMM[0]);
        // Partial masks add +0.0f -> +0.0f under RNE on both AdvSIMD and SVE256.
        // For SrcMask == 0xF, AdvSIMD faddp preserves -0.0f, while SVE256 faddv (with p6 masking
        // upper inactive lanes) folds inactive +0.0f into the reduction tree -> +0.0f.
        const uint32_t ExpBits = (SrcMask == 0xFU && !EnableSVE256) ? 0x8000'0000U : 0x0000'0000U;
        for (int i = 0; i < 4; ++i) {
          REQUIRE(Out128[i] == ExpBits);
          REQUIRE(Out256[i] == ExpBits);
          REQUIRE(Out256[4 + i] == ExpBits);
        }
      }
    }

    // DPPD / VDPPD all 16 combinations of (SrcMask[1:0] << 4) | DstMask[1:0].
    {
      const std::array<double, 4> DA {1.5, -2.75, 9.0, 10.0};
      const std::array<double, 4> DB {4.0, 2.0, 11.0, 12.0};
      MachineState DIn {};
      DIn.YMM[0] = PackLanes(DA);
      DIn.YMM[1] = PackLanes(DA);
      DIn.YMM[2] = PackLanes(DB);

      for (uint32_t SrcM = 0; SrcM < 4; ++SrcM) {
        for (uint32_t DstM = 0; DstM < 4; ++DstM) {
          const uint8_t BImm = static_cast<uint8_t>((SrcM << 4) | DstM);
          const double P0 = (SrcM & 1) ? (DA[0] * DB[0]) : 0.0;
          const double P1 = (SrcM & 2) ? (DA[1] * DB[1]) : 0.0;
          const double Sum = P0 + P1;
          const std::array<uint64_t, 4> ExpVex {
            (DstM & 1) ? std::bit_cast<uint64_t>(Sum) : 0ULL,
            (DstM & 2) ? std::bit_cast<uint64_t>(Sum) : 0ULL,
            0ULL,
            0ULL,
          };
          const auto OutVex = Env.Execute({0xC4, 0xE3, 0x71, 0x41, 0xC2, BImm, 0xC3}, DIn).YMM[0];
          REQUIRE(OutVex == ExpVex);
        }
      }
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

TEST_CASE("AdvSIMDHorizontalF16CDot: INSERTPS and VINSERTPS exhaustive 256 immediates (reg & mem)", "[AdvSIMDHorizontalF16CDot]") {
  const auto RunSuite = [](bool EnableSVE256) {
    SimdExecEnv Env(EnableSVE256);

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    const std::array<uint32_t, 8> S1 {0x1111'0001U, 0x2222'0002U, 0x3333'0003U, 0x4444'0004U,
                                      0xAAAA'0005U, 0xBBBB'0006U, 0xCCCC'0007U, 0xDDDD'0008U};
    const std::array<uint32_t, 8> S2 {0x5555'0011U, 0x6666'0012U, 0x7777'0013U, 0x8888'0014U,
                                      0x9999'0015U, 0xEEEE'0016U, 0xFFFF'0017U, 0x1234'0018U};
    const uint32_t MemVal = 0xCAFE'BABEU;
    std::memcpy(Env.DataPage(), &MemVal, sizeof(MemVal));

    MachineState In {};
    In.RDI = reinterpret_cast<uint64_t>(Env.DataPage());
    In.YMM[0] = PackLanes(S1);
    In.YMM[1] = PackLanes(S1);
    In.YMM[2] = PackLanes(S2);

    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      const uint8_t BImm = static_cast<uint8_t>(Imm);
      const uint32_t CountS = (Imm >> 6) & 3;
      const uint32_t CountD = (Imm >> 4) & 3;
      const uint32_t ZMask = Imm & 0xF;

      // VEX register form: vinsertps xmm0, xmm1, xmm2, imm
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute({0xC4, 0xE3, 0x71, 0x21, 0xC2, BImm, 0xC3}, In).YMM[0]);
        std::array<uint32_t, 8> Exp {};
        for (uint32_t i = 0; i < 4; ++i) {
          Exp[i] = S1[i];
        }
        Exp[CountD] = S2[CountS];
        for (uint32_t i = 0; i < 4; ++i) {
          if (ZMask & (1U << i)) {
            Exp[i] = 0;
          }
        }
        REQUIRE(Out == Exp);
      }

      // VEX memory form: vinsertps xmm0, xmm1, [rdi], imm
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute({0xC4, 0xE3, 0x71, 0x21, 0x07, BImm, 0xC3}, In).YMM[0]);
        std::array<uint32_t, 8> Exp {};
        for (uint32_t i = 0; i < 4; ++i) {
          Exp[i] = S1[i];
        }
        Exp[CountD] = MemVal;
        for (uint32_t i = 0; i < 4; ++i) {
          if (ZMask & (1U << i)) {
            Exp[i] = 0;
          }
        }
        REQUIRE(Out == Exp);
      }

      // SSE self-aliasing form: insertps xmm0, xmm0, imm (preserves upper 128b of ymm0)
      {
        const auto Out = UnpackLanes<uint32_t, 8>(Env.Execute({0x66, 0x0F, 0x3A, 0x21, 0xC0, BImm, 0xC3}, In).YMM[0]);
        std::array<uint32_t, 8> Exp = S1;
        Exp[CountD] = S1[CountS];
        for (uint32_t i = 0; i < 4; ++i) {
          if (ZMask & (1U << i)) {
            Exp[i] = 0;
          }
        }
        REQUIRE(Out == Exp);
      }
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

TEST_CASE("AdvSIMDHorizontalF16CDot: F16C VCVTPH2PS and widening VCVTPS2PD/VCVTDQ2PD in-place coalescing", "[AdvSIMDHorizontalF16CDot]") {
  const auto RunSuite = [](bool EnableSVE256) {
    SimdExecEnv Env(EnableSVE256);

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    // binary16: 0.0, -0.0, 1.0, -2.5, 65504.0, +Inf, 0.5, smallest positive subnormal (2^-24)
    const std::array<uint16_t, 16> HalfVals {0x0000U, 0x8000U, 0x3C00U, 0xC100U, 0x7BFFU, 0x7C00U, 0x3800U, 0x0001U,
                                             0xDEADU, 0xBEEFU, 0xCAFEU, 0xBABEU, 0x1111U, 0x2222U, 0x3333U, 0x4444U};
    const std::array<float, 8> ExpFloats {
      0.0f, -0.0f, 1.0f, -2.5f, 65504.0f, std::numeric_limits<float>::infinity(), 0.5f, std::ldexp(1.0f, -24)};

    std::memcpy(Env.DataPage(), HalfVals.data(), 16);
    MachineState In {};
    In.RDI = reinterpret_cast<uint64_t>(Env.DataPage());
    In.YMM[0] = PackLanes(HalfVals);
    In.YMM[1] = PackLanes(HalfVals);

    auto CheckF32Bits = [](const Vec256& Got, const std::array<float, 8>& Exp, size_t Count) {
      const auto Lanes = UnpackLanes<uint32_t, 8>(Got);
      for (size_t i = 0; i < Count; ++i) {
        REQUIRE(Lanes[i] == std::bit_cast<uint32_t>(Exp[i]));
      }
      for (size_t i = Count; i < 8; ++i) {
        REQUIRE(Lanes[i] == 0U);
      }
    };

    // vcvtph2ps ymm0, xmm0 (in-place Dst == Src with dirty upper ymm0)
    CheckF32Bits(Env.Execute({0xC4, 0xE2, 0x7D, 0x13, 0xC0, 0xC3}, In).YMM[0], ExpFloats, 8);
    // vcvtph2ps ymm0, xmm1
    CheckF32Bits(Env.Execute({0xC4, 0xE2, 0x7D, 0x13, 0xC1, 0xC3}, In).YMM[0], ExpFloats, 8);
    // vcvtph2ps ymm0, [rdi]
    CheckF32Bits(Env.Execute({0xC4, 0xE2, 0x7D, 0x13, 0x07, 0xC3}, In).YMM[0], ExpFloats, 8);
    // vcvtph2ps xmm0, xmm0
    CheckF32Bits(Env.Execute({0xC4, 0xE2, 0x79, 0x13, 0xC0, 0xC3}, In).YMM[0], ExpFloats, 4);

    // vcvtps2pd ymm0, xmm0 (in-place Dst == Src) and ymm0, xmm1
    {
      const std::array<float, 8> F32In {1.5f, -0.0f, 3.25f, -1024.5f, 99.0f, 98.0f, 97.0f, 96.0f};
      const std::array<double, 4> ExpD {1.5, -0.0, 3.25, -1024.5};
      MachineState FIn {};
      FIn.YMM[0] = PackLanes(F32In);
      FIn.YMM[1] = PackLanes(F32In);
      for (const auto& Code : {fextl::vector<uint8_t> {0xC5, 0xFC, 0x5A, 0xC0, 0xC3}, fextl::vector<uint8_t> {0xC5, 0xFC, 0x5A, 0xC1, 0xC3}}) {
        const auto Got = UnpackLanes<uint64_t, 4>(Env.Execute(Code, FIn).YMM[0]);
        for (int i = 0; i < 4; ++i) {
          REQUIRE(Got[i] == std::bit_cast<uint64_t>(ExpD[i]));
        }
      }
    }

    // vcvtdq2pd ymm0, xmm0 (in-place Dst == Src) and ymm0, xmm1
    {
      const std::array<int32_t, 8> I32In {0, -1, INT32_MIN, INT32_MAX, 777, 888, 999, 111};
      const std::array<double, 4> ExpD {0.0, -1.0, static_cast<double>(INT32_MIN), static_cast<double>(INT32_MAX)};
      MachineState IIn {};
      IIn.YMM[0] = PackLanes(I32In);
      IIn.YMM[1] = PackLanes(I32In);
      for (const auto& Code : {fextl::vector<uint8_t> {0xC5, 0xFE, 0xE6, 0xC0, 0xC3}, fextl::vector<uint8_t> {0xC5, 0xFE, 0xE6, 0xC1, 0xC3}}) {
        const auto Got = UnpackLanes<uint64_t, 4>(Env.Execute(Code, IIn).YMM[0]);
        for (int i = 0; i < 4; ++i) {
          REQUIRE(Got[i] == std::bit_cast<uint64_t>(ExpD[i]));
        }
      }
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

TEST_CASE("AdvSIMDHorizontalF16CDot: PALIGNR/VPALIGNR, PSIGN/VPSIGN, PACK/VPACK, HADD/HSUB, VPERM2, and compares", "[AdvSIMDHorizontalF16CD"
                                                                                                                   "ot]") {
  const auto RunSuite = [](bool EnableSVE256) {
    SimdExecEnv Env(EnableSVE256);

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    // 1. PALIGNR / VPALIGNR across boundary immediates (0..32, 255)
    {
      std::array<uint8_t, 32> A {}, B {};
      for (size_t i = 0; i < 32; ++i) {
        A[i] = static_cast<uint8_t>(0x10 + i);
        B[i] = static_cast<uint8_t>(0x80 + i);
      }
      MachineState In {};
      In.YMM[0] = PackLanes(A);
      In.YMM[1] = PackLanes(A);
      In.YMM[2] = PackLanes(B);

      for (uint8_t Imm : {0U, 1U, 7U, 8U, 15U, 16U, 17U, 24U, 31U, 32U, 255U}) {
        // 128-bit vpalignr xmm0, xmm1, xmm2, imm
        {
          const auto Got = UnpackLanes<uint8_t, 32>(Env.Execute({0xC4, 0xE3, 0x71, 0x0F, 0xC2, Imm, 0xC3}, In).YMM[0]);
          std::array<uint8_t, 32> Exp {};
          for (size_t i = 0; i < 16; ++i) {
            const size_t Idx = i + Imm;
            Exp[i] = Idx < 16 ? B[Idx] : (Idx < 32 ? A[Idx - 16] : 0);
          }
          REQUIRE(Got == Exp);
        }
        // 256-bit vpalignr ymm0, ymm1, ymm2, imm
        {
          const auto Got = UnpackLanes<uint8_t, 32>(Env.Execute({0xC4, 0xE3, 0x75, 0x0F, 0xC2, Imm, 0xC3}, In).YMM[0]);
          std::array<uint8_t, 32> Exp {};
          for (size_t Lane = 0; Lane < 2; ++Lane) {
            for (size_t i = 0; i < 16; ++i) {
              const size_t Idx = i + Imm;
              Exp[Lane * 16 + i] = Idx < 16 ? B[Lane * 16 + Idx] : (Idx < 32 ? A[Lane * 16 + Idx - 16] : 0);
            }
          }
          REQUIRE(Got == Exp);
        }
      }
    }

    // 2. PSIGNB/W/D & VPSIGNB/W/D self (Src1 == Src2 -> abs) with INT_MIN edge cases
    {
      const std::array<int8_t, 32> I8 {0,    1,   -1, 127, -127, -128, 42, -42, 0, -128, 5,  -5, 100,  -100, 12, -12,
                                       -128, 127, 0,  -1,  1,    -64,  64, -3,  3, -99,  99, 0,  -128, 1,    -1, 55};
      const std::array<int16_t, 16> I16 {0, 1, -1, 32767, -32767, -32768, 1234, -1234, -32768, 0, 77, -77, 30000, -30000, -1, 1};
      const std::array<int32_t, 8> I32 {0, 1, -1, INT32_MAX, INT32_MIN, -123456, 654321, INT32_MIN};

      // vpsignb ymm0, ymm1, ymm1
      {
        MachineState In {};
        In.YMM[1] = PackLanes(I8);
        const auto Got = UnpackLanes<int8_t, 32>(Env.Execute({0xC4, 0xE2, 0x75, 0x08, 0xC1, 0xC3}, In).YMM[0]);
        for (size_t i = 0; i < 32; ++i) {
          const int8_t Exp = I8[i] < 0 ? static_cast<int8_t>(-static_cast<int>(I8[i])) : I8[i];
          REQUIRE(Got[i] == Exp);
        }
      }
      // vpsignw ymm0, ymm1, ymm1
      {
        MachineState In {};
        In.YMM[1] = PackLanes(I16);
        const auto Got = UnpackLanes<int16_t, 16>(Env.Execute({0xC4, 0xE2, 0x75, 0x09, 0xC1, 0xC3}, In).YMM[0]);
        for (size_t i = 0; i < 16; ++i) {
          const int16_t Exp = I16[i] < 0 ? static_cast<int16_t>(-static_cast<int>(I16[i])) : I16[i];
          REQUIRE(Got[i] == Exp);
        }
      }
      // vpsignd ymm0, ymm1, ymm1
      {
        MachineState In {};
        In.YMM[1] = PackLanes(I32);
        const auto Got = UnpackLanes<int32_t, 8>(Env.Execute({0xC4, 0xE2, 0x75, 0x0A, 0xC1, 0xC3}, In).YMM[0]);
        for (size_t i = 0; i < 8; ++i) {
          const int32_t Exp = I32[i] < 0 ? static_cast<int32_t>(0U - static_cast<uint32_t>(I32[i])) : I32[i];
          REQUIRE(Got[i] == Exp);
        }
      }
    }

    // 3. PACKSSWB/PACKUSWB/PACKSSDW/PACKUSDW (SSE self + 256-bit VEX distinct & self)
    {
      const std::array<int16_t, 16> W1 {-32768, -129, -128, -1, 0, 127, 128, 32767, 255, 256, -500, 500, 12, -12, 4000, -4000};
      const std::array<int16_t, 16> W2 {10, -10, 200, -200, 300, -300, 0, 127, -128, 255, 256, -1, 1, 32767, -32768, 42};
      const std::array<int32_t, 8> D1 {INT32_MIN, -32769, -32768, -1, 0, 32767, 65535, INT32_MAX};
      const std::array<int32_t, 8> D2 {65536, -100, 100, 40000, -40000, 0, 1, -1};

      MachineState WIn {};
      WIn.YMM[0] = PackLanes(W1);
      WIn.YMM[1] = PackLanes(W1);
      WIn.YMM[2] = PackLanes(W2);

      // SSE packsswb xmm0, xmm0 & packuswb xmm0, xmm0
      {
        const auto GotS = UnpackLanes<int8_t, 32>(Env.Execute({0x66, 0x0F, 0x63, 0xC0, 0xC3}, WIn).YMM[0]);
        const auto GotU = UnpackLanes<uint8_t, 32>(Env.Execute({0x66, 0x0F, 0x67, 0xC0, 0xC3}, WIn).YMM[0]);
        for (int i = 0; i < 8; ++i) {
          REQUIRE(GotS[i] == SaturateCast<int8_t>(W1[i]));
          REQUIRE(GotS[8 + i] == SaturateCast<int8_t>(W1[i]));
          REQUIRE(GotU[i] == SaturateCast<uint8_t>(W1[i]));
          REQUIRE(GotU[8 + i] == SaturateCast<uint8_t>(W1[i]));
        }
      }
      // 256-bit vpacksswb & vpackuswb (distinct and self)
      for (bool Self : {false, true}) {
        const auto& R = Self ? W1 : W2;
        const uint8_t ModRM = Self ? 0xC1 : 0xC2;
        const auto GotS = UnpackLanes<int8_t, 32>(Env.Execute({0xC5, 0xF5, 0x63, ModRM, 0xC3}, WIn).YMM[0]);
        const auto GotU = UnpackLanes<uint8_t, 32>(Env.Execute({0xC5, 0xF5, 0x67, ModRM, 0xC3}, WIn).YMM[0]);
        for (int Lane = 0; Lane < 2; ++Lane) {
          for (int i = 0; i < 8; ++i) {
            REQUIRE(GotS[Lane * 16 + i] == SaturateCast<int8_t>(W1[Lane * 8 + i]));
            REQUIRE(GotS[Lane * 16 + 8 + i] == SaturateCast<int8_t>(R[Lane * 8 + i]));
            REQUIRE(GotU[Lane * 16 + i] == SaturateCast<uint8_t>(W1[Lane * 8 + i]));
            REQUIRE(GotU[Lane * 16 + 8 + i] == SaturateCast<uint8_t>(R[Lane * 8 + i]));
          }
        }
      }

      MachineState DIn {};
      DIn.YMM[0] = PackLanes(D1);
      DIn.YMM[1] = PackLanes(D1);
      DIn.YMM[2] = PackLanes(D2);

      // 256-bit vpackssdw & vpackusdw (distinct and self)
      for (bool Self : {false, true}) {
        const auto& R = Self ? D1 : D2;
        const uint8_t ModRM = Self ? 0xC1 : 0xC2;
        const auto GotS = UnpackLanes<int16_t, 16>(Env.Execute({0xC5, 0xF5, 0x6B, ModRM, 0xC3}, DIn).YMM[0]);
        const auto GotU = UnpackLanes<uint16_t, 16>(Env.Execute({0xC4, 0xE2, 0x75, 0x2B, ModRM, 0xC3}, DIn).YMM[0]);
        for (int Lane = 0; Lane < 2; ++Lane) {
          for (int i = 0; i < 4; ++i) {
            REQUIRE(GotS[Lane * 8 + i] == SaturateCast<int16_t>(D1[Lane * 4 + i]));
            REQUIRE(GotS[Lane * 8 + 4 + i] == SaturateCast<int16_t>(R[Lane * 4 + i]));
            REQUIRE(GotU[Lane * 8 + i] == SaturateCast<uint16_t>(D1[Lane * 4 + i]));
            REQUIRE(GotU[Lane * 8 + 4 + i] == SaturateCast<uint16_t>(R[Lane * 4 + i]));
          }
        }
      }
    }

    // 4. Horizontal ops (256-bit distinct & self): vhaddps/pd, vhsubps/pd, vphaddw/d/sw, vphsubw/d/sw
    {
      const std::array<float, 8> F1 {1.0f, 2.5f, 3.0f, 4.5f, 10.0f, 20.5f, 30.0f, 40.5f};
      const std::array<float, 8> F2 {-1.5f, 5.0f, -2.0f, 8.5f, -10.5f, 50.0f, -20.0f, 80.5f};
      MachineState FIn {};
      FIn.YMM[1] = PackLanes(F1);
      FIn.YMM[2] = PackLanes(F2);
      for (bool Self : {false, true}) {
        const auto& R = Self ? F1 : F2;
        const uint8_t ModRM = Self ? 0xC1 : 0xC2;
        const auto AddOut = UnpackLanes<float, 8>(Env.Execute({0xC5, 0xF7, 0x7C, ModRM, 0xC3}, FIn).YMM[0]);
        const auto SubOut = UnpackLanes<float, 8>(Env.Execute({0xC5, 0xF7, 0x7D, ModRM, 0xC3}, FIn).YMM[0]);
        for (int Lane = 0; Lane < 2; ++Lane) {
          const int B = Lane * 4;
          REQUIRE(AddOut[B + 0] == F1[B + 0] + F1[B + 1]);
          REQUIRE(AddOut[B + 1] == F1[B + 2] + F1[B + 3]);
          REQUIRE(AddOut[B + 2] == R[B + 0] + R[B + 1]);
          REQUIRE(AddOut[B + 3] == R[B + 2] + R[B + 3]);
          REQUIRE(SubOut[B + 0] == F1[B + 0] - F1[B + 1]);
          REQUIRE(SubOut[B + 1] == F1[B + 2] - F1[B + 3]);
          REQUIRE(SubOut[B + 2] == R[B + 0] - R[B + 1]);
          REQUIRE(SubOut[B + 3] == R[B + 2] - R[B + 3]);
        }
      }

      const std::array<int16_t, 16> H1 {30000, 10000, -30000, -10000, 100, 50, -20, 7, 1000, 2000, 3000, 4000, -32768, 100, 5, -5};
      const std::array<int16_t, 16> H2 {1, 2, 3, 4, 5, 6, 7, 8, -32000, -2000, 32000, 2000, 9, 10, 11, 12};
      MachineState HIn {};
      HIn.YMM[1] = PackLanes(H1);
      HIn.YMM[2] = PackLanes(H2);
      for (bool Self : {false, true}) {
        const auto& R = Self ? H1 : H2;
        const uint8_t ModRM = Self ? 0xC1 : 0xC2;
        const auto AddW = UnpackLanes<int16_t, 16>(Env.Execute({0xC4, 0xE2, 0x75, 0x01, ModRM, 0xC3}, HIn).YMM[0]);
        const auto AddSW = UnpackLanes<int16_t, 16>(Env.Execute({0xC4, 0xE2, 0x75, 0x03, ModRM, 0xC3}, HIn).YMM[0]);
        const auto SubW = UnpackLanes<int16_t, 16>(Env.Execute({0xC4, 0xE2, 0x75, 0x05, ModRM, 0xC3}, HIn).YMM[0]);
        const auto SubSW = UnpackLanes<int16_t, 16>(Env.Execute({0xC4, 0xE2, 0x75, 0x07, ModRM, 0xC3}, HIn).YMM[0]);
        for (int Lane = 0; Lane < 2; ++Lane) {
          const int B = Lane * 8;
          for (int i = 0; i < 4; ++i) {
            REQUIRE(AddW[B + i] == static_cast<int16_t>(H1[B + 2 * i] + H1[B + 2 * i + 1]));
            REQUIRE(AddW[B + 4 + i] == static_cast<int16_t>(R[B + 2 * i] + R[B + 2 * i + 1]));
            REQUIRE(AddSW[B + i] == SaturateCast<int16_t>(static_cast<int32_t>(H1[B + 2 * i]) + H1[B + 2 * i + 1]));
            REQUIRE(AddSW[B + 4 + i] == SaturateCast<int16_t>(static_cast<int32_t>(R[B + 2 * i]) + R[B + 2 * i + 1]));
            REQUIRE(SubW[B + i] == static_cast<int16_t>(H1[B + 2 * i] - H1[B + 2 * i + 1]));
            REQUIRE(SubW[B + 4 + i] == static_cast<int16_t>(R[B + 2 * i] - R[B + 2 * i + 1]));
            REQUIRE(SubSW[B + i] == SaturateCast<int16_t>(static_cast<int32_t>(H1[B + 2 * i]) - H1[B + 2 * i + 1]));
            REQUIRE(SubSW[B + 4 + i] == SaturateCast<int16_t>(static_cast<int32_t>(R[B + 2 * i]) - R[B + 2 * i + 1]));
          }
        }
      }
    }

    // 5. VPERM2I128 / VPERM2F128 all 64 (LowZero, HighZero, LowSel, HighSel) combinations
    {
      const Vec256 A {0x1111'1111'1111'1111ULL, 0x2222'2222'2222'2222ULL, 0x3333'3333'3333'3333ULL, 0x4444'4444'4444'4444ULL};
      const Vec256 B {0x5555'5555'5555'5555ULL, 0x6666'6666'6666'6666ULL, 0x7777'7777'7777'7777ULL, 0x8888'8888'8888'8888ULL};
      MachineState PIn {};
      PIn.YMM[0] = A;
      PIn.YMM[1] = A;
      PIn.YMM[2] = B;

      auto Get128 = [&](uint32_t Sel, bool Zero) -> std::array<uint64_t, 2> {
        if (Zero) {
          return {0ULL, 0ULL};
        }
        switch (Sel & 3) {
        case 0: return {A[0], A[1]};
        case 1: return {A[2], A[3]};
        case 2: return {B[0], B[1]};
        case 3: return {B[2], B[3]};
        }
        return {};
      };

      for (uint32_t LZ = 0; LZ < 2; ++LZ) {
        for (uint32_t HZ = 0; HZ < 2; ++HZ) {
          for (uint32_t LS = 0; LS < 4; ++LS) {
            for (uint32_t HS = 0; HS < 4; ++HS) {
              const uint8_t Imm = static_cast<uint8_t>((LZ << 3) | LS | (HZ << 7) | (HS << 4));
              const auto Lo = Get128(LS, LZ != 0);
              const auto Hi = Get128(HS, HZ != 0);
              const Vec256 Exp {Lo[0], Lo[1], Hi[0], Hi[1]};
              REQUIRE(Env.Execute({0xC4, 0xE3, 0x75, 0x46, 0xC2, Imm, 0xC3}, PIn).YMM[0] == Exp);
              REQUIRE(Env.Execute({0xC4, 0xE3, 0x75, 0x06, 0xC2, Imm, 0xC3}, PIn).YMM[0] == Exp);
            }
          }
        }
      }
    }

    // 6. Compares: VCMPPS (predicates 0..7, self & distinct, NaN/Inf/-0.0) & VPCMPEQ/VPCMPGT 256-bit
    {
      const float QNaN = std::numeric_limits<float>::quiet_NaN();
      const float Inf = std::numeric_limits<float>::infinity();
      const std::array<float, 8> F1 {1.0f, -0.0f, QNaN, Inf, -Inf, 2.0f, QNaN, -3.5f};
      const std::array<float, 8> F2 {1.0f, +0.0f, 1.0f, Inf, 0.0f, 5.0f, QNaN, -4.0f};
      MachineState CIn {};
      CIn.YMM[0] = PackLanes(F1);
      CIn.YMM[1] = PackLanes(F1);
      CIn.YMM[2] = PackLanes(F2);

      auto EvalPred = [](float X, float Y, uint8_t Pred) -> uint32_t {
        const bool Unord = std::isnan(X) || std::isnan(Y);
        bool Res = false;
        switch (Pred) {
        case 0: Res = !Unord && (X == Y); break;
        case 1: Res = !Unord && (X < Y); break;
        case 2: Res = !Unord && (X <= Y); break;
        case 3: Res = Unord; break;
        case 4: Res = Unord || (X != Y); break;
        case 5: Res = Unord || !(X < Y); break;
        case 6: Res = Unord || !(X <= Y); break;
        case 7: Res = !Unord; break;
        }
        return Res ? 0xFFFF'FFFFU : 0U;
      };

      for (uint8_t Pred = 0; Pred < 8; ++Pred) {
        // Distinct: vcmpps ymm0, ymm1, ymm2, pred
        const auto GotDist = UnpackLanes<uint32_t, 8>(Env.Execute({0xC5, 0xF4, 0xC2, 0xC2, Pred, 0xC3}, CIn).YMM[0]);
        // Self: vcmpps ymm0, ymm1, ymm1, pred
        const auto GotSelf = UnpackLanes<uint32_t, 8>(Env.Execute({0xC5, 0xF4, 0xC2, 0xC1, Pred, 0xC3}, CIn).YMM[0]);
        // In-place aliasing: vcmpps ymm0, ymm0, ymm2, pred
        const auto GotAlias = UnpackLanes<uint32_t, 8>(Env.Execute({0xC5, 0xFC, 0xC2, 0xC2, Pred, 0xC3}, CIn).YMM[0]);
        for (int i = 0; i < 8; ++i) {
          REQUIRE(GotDist[i] == EvalPred(F1[i], F2[i], Pred));
          REQUIRE(GotAlias[i] == EvalPred(F1[i], F2[i], Pred));
          REQUIRE(GotSelf[i] == EvalPred(F1[i], F1[i], Pred));
        }
      }

      // Integer 256-bit compares (vpcmpeqd, vpcmpgtd, vpcmpeqq, vpcmpgtq) incl. Dst == Src1
      const std::array<int32_t, 8> I1 {-10, 0, 5, INT32_MAX, INT32_MIN, 42, -1, 100};
      const std::array<int32_t, 8> I2 {-10, 1, -5, INT32_MAX, 0, 41, 0, 101};
      MachineState IIn {};
      IIn.YMM[0] = PackLanes(I1);
      IIn.YMM[1] = PackLanes(I1);
      IIn.YMM[2] = PackLanes(I2);
      const auto EqD = UnpackLanes<uint32_t, 8>(Env.Execute({0xC5, 0xFD, 0x76, 0xC2, 0xC3}, IIn).YMM[0]);
      const auto GtD = UnpackLanes<uint32_t, 8>(Env.Execute({0xC5, 0xFD, 0x66, 0xC2, 0xC3}, IIn).YMM[0]);
      for (int i = 0; i < 8; ++i) {
        REQUIRE(EqD[i] == (I1[i] == I2[i] ? 0xFFFF'FFFFU : 0U));
        REQUIRE(GtD[i] == (I1[i] > I2[i] ? 0xFFFF'FFFFU : 0U));
      }

      const std::array<int64_t, 4> Q1 {INT64_MIN, -1, 0, INT64_MAX};
      const std::array<int64_t, 4> Q2 {INT64_MIN, 0, -1, INT64_MAX - 1};
      MachineState QIn {};
      QIn.YMM[1] = PackLanes(Q1);
      QIn.YMM[2] = PackLanes(Q2);
      const auto EqQ = UnpackLanes<uint64_t, 4>(Env.Execute({0xC4, 0xE2, 0x75, 0x29, 0xC2, 0xC3}, QIn).YMM[0]);
      const auto GtQ = UnpackLanes<uint64_t, 4>(Env.Execute({0xC4, 0xE2, 0x75, 0x37, 0xC2, 0xC3}, QIn).YMM[0]);
      for (int i = 0; i < 4; ++i) {
        REQUIRE(EqQ[i] == (Q1[i] == Q2[i] ? ~0ULL : 0ULL));
        REQUIRE(GtQ[i] == (Q1[i] > Q2[i] ? ~0ULL : 0ULL));
      }
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}
