// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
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
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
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

struct ConvFeatureConfig {
  bool EnableSVE128 {false};
  bool EnableSVE256 {false};
  bool EnableFRINTTS {true};
  bool EnableAFP {false};
  bool EnableBF16 {true};
};

struct JITTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  void* OwnedCallRetStack {};
  void* StackBuf {};
  std::optional<DisasmCapture> Capture;
  static constexpr size_t CodeBufSize = 16384;
  static constexpr size_t StackBufSize = 16384;
  uint64_t StopRIP {};
  bool SupportsSVE256 {false};

  explicit JITTestEnv(ConvFeatureConfig Cfg, bool EnableExec = false, bool EnableDisasm = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    if (EnableDisasm && !EnableExec) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableExec ? "0" : "1");
    if (Cfg.EnableSVE128 && !Cfg.EnableSVE256) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_FORCESVEWIDTH, "128");
    } else if (Cfg.EnableSVE256) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_FORCESVEWIDTH, "256");
    }
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

#if !defined(VIXL_SIMULATOR)
    if (EnableExec) {
      HostFeatures.ProcessFeatures.SupportsSVE256 = Cfg.EnableSVE256 && HostFeatures.SupportsSVE256();
      HostFeatures.ProcessFeatures.SupportsSVE128 = (Cfg.EnableSVE128 || Cfg.EnableSVE256) && HostFeatures.SupportsSVE128();
      if (!HostFeatures.SupportsSVE()) {
        HostFeatures.SVEVectorLengthInBytes = 0;
      }
      HostFeatures.SupportsFRINTTS = Cfg.EnableFRINTTS && HostFeatures.SupportsFRINTTS;
      HostFeatures.SupportsAFP = Cfg.EnableAFP && HostFeatures.SupportsAFP;
      HostFeatures.SupportsBF16 = Cfg.EnableBF16 && HostFeatures.SupportsBF16;
    } else
#endif
    {
      HostFeatures.ProcessFeatures.SupportsSVE256 = Cfg.EnableSVE256;
      HostFeatures.ProcessFeatures.SupportsSVE128 = Cfg.EnableSVE128 || Cfg.EnableSVE256;
      if (Cfg.EnableSVE256) {
        HostFeatures.SVEVectorLengthInBytes = 32;
      } else if (Cfg.EnableSVE128) {
        HostFeatures.SVEVectorLengthInBytes = 16;
      } else {
        HostFeatures.SVEVectorLengthInBytes = 0;
      }
      HostFeatures.SupportsFRINTTS = Cfg.EnableFRINTTS;
      HostFeatures.SupportsAFP = Cfg.EnableAFP;
      HostFeatures.SupportsBF16 = Cfg.EnableBF16;
    }

    SupportsSVE256 = HostFeatures.SupportsSVE256();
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

    CodeBuf = FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);

    if (EnableExec) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      StackBuf = FEXCore::Allocator::mmap(nullptr, StackBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(StackBuf != MAP_FAILED);

      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      StopRIP = reinterpret_cast<uint64_t>(StackBuf) + StackBufSize - 64;
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }
  }

  ~JITTestEnv() {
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
    if (StackBuf && StackBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(StackBuf, StackBufSize);
    }
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
    if (Capture.has_value()) {
      Capture->Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, reinterpret_cast<uint64_t>(CodeBuf), 0);
    return {};
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    return CompileBytes(fextl::vector<uint8_t>(Bytes.begin(), Bytes.end()));
  }

  void ResetForExec() {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    auto* Stack = reinterpret_cast<uint64_t*>(StackBuf);
    Stack[1024] = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[1024]);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = reinterpret_cast<uint64_t>(CodeBuf);
  }

  void SetYmm(size_t Reg, const std::array<uint64_t, 4>& Val) {
    auto* State = &Thread->CurrentFrame->State;
    if (SupportsSVE256) {
      std::memcpy(State->xmm.avx.data[Reg], Val.data(), 32);
    } else {
      std::memcpy(State->xmm.sse.data[Reg], Val.data(), 16);
      std::memcpy(State->avx_high[Reg], Val.data() + 2, 16);
      Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Reg);
    }
  }

  std::array<uint64_t, 4> GetYmm(size_t Reg) const {
    const auto* State = &Thread->CurrentFrame->State;
    std::array<uint64_t, 4> Out {};
    if (SupportsSVE256) {
      std::memcpy(Out.data(), State->xmm.avx.data[Reg], 32);
    } else {
      std::memcpy(Out.data(), State->xmm.sse.data[Reg], 16);
      std::memcpy(Out.data() + 2, State->avx_high[Reg], 16);
    }
    return Out;
  }
};

fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  const auto PopIdx = FindFirstContaining(Lines, "ldp x0, x1, [x25], #16");
  if (!PopIdx.has_value()) {
    return Lines;
  }
  return fextl::vector<fextl::string>(Lines.begin(), Lines.begin() + static_cast<ptrdiff_t>(*PopIdx));
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
constexpr int32_t kInt32Indef = static_cast<int32_t>(0x8000'0000U);
constexpr int64_t kInt64Indef = static_cast<int64_t>(0x8000'0000'0000'0000ULL);

int32_t ExpectedFloatToI32(double Val, bool Trunc, int MxcsrMode = 0) {
  if (std::isnan(Val) || std::isinf(Val)) {
    return kInt32Indef;
  }
  double Rounded = Val;
  if (Trunc || MxcsrMode == 3) {
    Rounded = std::trunc(Val);
  } else if (MxcsrMode == 1) {
    Rounded = std::floor(Val);
  } else if (MxcsrMode == 2) {
    Rounded = std::ceil(Val);
  } else {
    // Round to nearest, ties to even
    Rounded = std::rint(Val);
  }
  if (Rounded < -2147483648.0 || Rounded >= 2147483648.0) {
    return kInt32Indef;
  }
  return static_cast<int32_t>(Rounded);
}

int64_t ExpectedDoubleToI64(double Val, bool Trunc) {
  if (std::isnan(Val) || std::isinf(Val)) {
    return kInt64Indef;
  }
  const double Rounded = Trunc ? std::trunc(Val) : std::rint(Val);
  if (Rounded < -9223372036854775808.0 || Rounded >= 9223372036854775808.0) {
    return kInt64Indef;
  }
  return static_cast<int64_t>(Rounded);
}

uint32_t F16ToF32Bits(uint16_t H) {
  const uint32_t Sign = static_cast<uint32_t>(H >> 15) << 31;
  const uint32_t Exp = (H >> 10) & 0x1FU;
  const uint32_t Mant = H & 0x3FFU;
  if (Exp == 0) {
    if (Mant == 0) {
      return Sign;
    }
    uint32_t M = Mant;
    int32_t E = -14;
    while ((M & 0x400U) == 0) {
      M <<= 1;
      --E;
    }
    M &= 0x3FFU;
    return Sign | (static_cast<uint32_t>(E + 127) << 23) | (M << 13);
  }
  if (Exp == 31) {
    if (Mant == 0) {
      return Sign | 0x7F80'0000U;
    }
    return Sign | 0x7FC0'0000U | (Mant << 13);
  }
  return Sign | ((Exp + (127 - 15)) << 23) | (Mant << 13);
}

uint16_t F32ToBF16RNE(float V) {
  uint32_t Bits = std::bit_cast<uint32_t>(V);
  if ((Bits & 0x7FFF'FFFFU) > 0x7F80'0000U) {
    return static_cast<uint16_t>((Bits >> 16) | 0x0040U);
  }
  const uint32_t Bias = 0x7FFFU + ((Bits >> 16) & 1U);
  return static_cast<uint16_t>((Bits + Bias) >> 16);
}
#endif
} // namespace

TEST_CASE("ConversionRoundingOpt - Disassembly verifies scalar AFP/SVE, 256-bit FRINTTS, constant materialization, and AVX-NE-CONVERT") {
  RequireDisassembly();

  SECTION("SVE256 + AFP + FRINTTS: drops redundant self-mov on VROUNDSS/SD, enables 256-bit FRINTTS, and optimizes AVX-NE-CONVERT") {
    JITTestEnv Env({.EnableSVE128 = true, .EnableSVE256 = true, .EnableFRINTTS = true, .EnableAFP = true, .EnableBF16 = true});

    // vroundss xmm0, xmm0, xmm1, 0; ret -> single frintn (no redundant mov v16.16b, v16.16b)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE3, 0x79, 0x0A, 0xC1, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "frintn s16, s17") == 1);
      CHECK(CountContaining(Body, "mov v16.16b, v16.16b") == 0);
    }

    // vroundsd xmm0, xmm0, xmm1, 3; ret -> single frintz
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE3, 0x79, 0x0B, 0xC1, 0x03, 0xC3}));
      CHECK(CountContaining(Body, "frintz d16, d17") == 1);
      CHECK(CountContaining(Body, "mov v16.16b, v16.16b") == 0);
    }

    // vcvtps2dq ymm0, ymm1; ret -> 256-bit FRINTTS (frint32x + fcvtzs, zero ld1b / sel / fcmgt)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xFD, 0x5B, 0xC1, 0xC3}));
      CHECK(CountContaining(Body, "frint32x ") == 2);
      CHECK(CountContaining(Body, "fcvtzs ") == 1);
      CHECK(CountContaining(Body, "ld1b ") == 0);
      CHECK(CountContaining(Body, "sel ") == 0);
    }

    // vcvttpd2dq xmm0, yword [rax]; ret -> ldp q + frint32z + fcvtzs + uzp1
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xFD, 0xE6, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "ldp q") == 1);
      CHECK(CountContaining(Body, "frint32z ") == 2);
      CHECK(CountContaining(Body, "fcvtzs ") == 2);
      CHECK(CountContaining(Body, "uzp1 ") == 1);
      CHECK(CountContaining(Body, "ld1b ") == 0);
    }

    // vcvtpd2ps xmm0, yword [rax]; ret -> ldp q + fcvtn + fcvtn2
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xFD, 0x5A, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "ldp q") == 1);
      CHECK(CountContaining(Body, "fcvtn ") == 1);
      CHECK(CountContaining(Body, "fcvtn2 ") == 1);
    }

    // vcvtneps2bf16 xmm0, yword [rax]; ret -> ldp q + bfcvtn + bfcvtn2
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7E, 0x72, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "ldp q") == 1);
      CHECK(CountContaining(Body, "bfcvtn ") == 1);
      CHECK(CountContaining(Body, "bfcvtn2 ") == 1);
    }

    // vcvtneeph2ps ymm0, yword [rax]; ret -> SVE fcvt (no uzp1)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7D, 0xB0, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "fcvt ") == 1);
      CHECK(CountContaining(Body, "uzp1 ") == 0);
    }

    // vcvtneoph2ps ymm0, yword [rax]; ret -> SVE2 fcvtlt (no uzp2)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7C, 0xB0, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "fcvtlt ") == 1);
      CHECK(CountContaining(Body, "uzp2 ") == 0);
    }

    // vcvtneobf162ps ymm0, yword [rax]; ret -> SVE and immediate (no lsr/lsl)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7F, 0xB0, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "#0xffff0000") == 1);
      CHECK(CountContaining(Body, "lsr ") == 0);
      CHECK(CountContaining(Body, "lsl ") == 0);
    }

    // vbcstnesh2ps ymm0, word [rax]; ret -> exact 16-bit ldr h (not 32-byte ld1b)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7D, 0xB1, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "ldr h") == 1);
      CHECK(CountContaining(Body, "ld1b ") == 0);
    }

    // vbcstnebf162ps ymm0, word [rax]; ret -> exact 16-bit ld1rh broadcast (not 32-byte ld1b)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7E, 0xB1, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "ld1rh ") == 1);
      CHECK(CountContaining(Body, "ld1b ") == 0);
    }
  }

  SECTION("Apple Silicon AVX128 + AFP + FRINTTS: Dst == Src2 64-bit scalar unary and AVX-NE-CONVERT AdvSIMD") {
    JITTestEnv Env({.EnableSVE128 = false, .EnableSVE256 = false, .EnableFRINTTS = true, .EnableAFP = true, .EnableBF16 = true});

    // vcvtss2sd xmm0, xmm1, xmm0; ret -> fcvt d16, s16 + mov v16.d[1], v17.d[1] (no mov v16.16b, v17.16b)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xF2, 0x5A, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "fcvt d16, s16") == 1);
      CHECK(CountContaining(Body, "mov v16.d[1], v17.d[1]") == 1);
      CHECK(CountContaining(Body, "mov v16.16b, v17.16b") == 0);
    }

    // vroundsd xmm0, xmm1, xmm0, 0; ret -> frintn d16, d16 + mov v16.d[1], v17.d[1]
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE3, 0x71, 0x0B, 0xC0, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "frintn d16, d16") == 1);
      CHECK(CountContaining(Body, "mov v16.d[1], v17.d[1]") == 1);
      CHECK(CountContaining(Body, "mov v16.16b, v17.16b") == 0);
    }

    // vsqrtsd xmm0, xmm1, xmm0; ret -> fsqrt d16, d16 + mov v16.d[1], v17.d[1]
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xF3, 0x51, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "fsqrt d16, d16") == 1);
      CHECK(CountContaining(Body, "mov v16.d[1], v17.d[1]") == 1);
      CHECK(CountContaining(Body, "mov v16.16b, v17.16b") == 0);
    }

    // vcvtneeph2ps ymm0, yword [rax]; ret -> single uzp1 + fcvtl2 + fcvtl
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7D, 0xB0, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "uzp1 ") == 1);
      CHECK(CountContaining(Body, "fcvtl2 ") == 1);
      CHECK(CountContaining(Body, "fcvtl ") == 1);
    }

    // vcvtneobf162ps ymm0, yword [rax]; ret -> shared movi mask + 2x and (no ushr/shl)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7F, 0xB0, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "movi ") == 1);
      CHECK(CountContaining(Body, "and ") == 2);
      CHECK(CountContaining(Body, "ushr ") == 0);
      CHECK(CountContaining(Body, "shl ") == 0);
    }
  }

  SECTION("Non-FRINTTS AVX128 and SVE256: immediate CVTMAX constants and compact 256-bit vcvt{t}pd2dq") {
    {
      JITTestEnv Env({.EnableSVE128 = false, .EnableSVE256 = false, .EnableFRINTTS = false, .EnableAFP = false, .EnableBF16 = true});

      // vcvtps2dq xmm0, xmm1; ret -> movi #0x4f lsl #24 and movi #0x80 lsl #24 (no constant-pool ldr)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xF9, 0x5B, 0xC1, 0xC3}));
        CHECK(CountContaining(Body, "movi ") >= 2);
        CHECK(CountContaining(Body, "ldr q") == 0);
      }

      // vcvtpd2dq xmm0, ymm1; ret -> sqxtn (.2s, .2d) + sqxtn2 (.4s, .2d) + uzp1 + single bsl (no zip1)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xFF, 0xE6, 0xC1, 0xC3}));
        CHECK(CountContaining(Body, "sqxtn ") == 1);
        CHECK(CountContaining(Body, ".2s, ") == 1);
        CHECK(CountContaining(Body, "sqxtn2 ") == 1);
        CHECK(CountContaining(Body, ".4s, ") >= 1);
        CHECK(CountContaining(Body, "uzp1 ") == 1);
        CHECK(CountContaining(Body, "bsl ") == 1);
        CHECK(CountContaining(Body, "zip1 ") == 0);
      }
    }

    {
      JITTestEnv Env({.EnableSVE128 = true, .EnableSVE256 = true, .EnableFRINTTS = false, .EnableAFP = false, .EnableBF16 = true});

      // vcvtps2dq ymm0, ymm1; ret -> dupm (#0x80000000) instead of buggy 32-byte ld1b
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xFD, 0x5B, 0xC1, 0xC3}));
        CHECK(CountContaining(Body, "#0x80000000") == 1);
        CHECK(CountContaining(Body, "ld1b ") == 1); // Only CVTMAX_F32_I32 (not CVTMAX_I32)
      }

      // vcvtpd2dq xmm0, ymm1; ret -> single uzp1 + single bsl (no shrnb)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC5, 0xFF, 0xE6, 0xC1, 0xC3}));
        CHECK(CountContaining(Body, "shrnb ") == 0);
        CHECK(CountContaining(Body, "bsl ") == 1);
      }
    }

    {
      JITTestEnv Env({.EnableSVE128 = true, .EnableSVE256 = false, .EnableFRINTTS = false, .EnableAFP = false, .EnableBF16 = true});

      // AVX128 + SVE128: vcvtneeph2ps/vcvtneoph2ps/vcvtneobf162ps use SVE fcvt/fcvtlt/and_imm
      {
        const auto Even = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7D, 0xB0, 0x00, 0xC3}));
        CHECK(CountContaining(Even, "fcvt ") == 2);
        CHECK(CountContaining(Even, "uzp1 ") == 0);

        const auto Odd = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7C, 0xB0, 0x00, 0xC3}));
        CHECK(CountContaining(Odd, "fcvtlt ") == 2);
        CHECK(CountContaining(Odd, "uzp2 ") == 0);

        const auto BF16Odd = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x7F, 0xB0, 0x00, 0xC3}));
        CHECK(CountContaining(BF16Odd, "#0xffff0000") == 2);
        CHECK(CountContaining(BF16Odd, "ushr ") == 0);
      }
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("ConversionRoundingOpt - Bit-exact execution across NaN/Inf/overflow/aliasing/upper-lane preservation") {
  fextl::vector<ConvFeatureConfig> Configs;
#ifdef VIXL_SIMULATOR
  Configs = {
    {.EnableSVE128 = true, .EnableSVE256 = true, .EnableFRINTTS = true, .EnableAFP = false, .EnableBF16 = true},
    {.EnableSVE128 = true, .EnableSVE256 = true, .EnableFRINTTS = false, .EnableAFP = false, .EnableBF16 = true},
    {.EnableSVE128 = false, .EnableSVE256 = false, .EnableFRINTTS = true, .EnableAFP = false, .EnableBF16 = true},
    {.EnableSVE128 = false, .EnableSVE256 = false, .EnableFRINTTS = false, .EnableAFP = false, .EnableBF16 = true},
    {.EnableSVE128 = true, .EnableSVE256 = false, .EnableFRINTTS = true, .EnableAFP = false, .EnableBF16 = true},
  };
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Real = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();

  Configs.push_back({.EnableSVE128 = false, .EnableSVE256 = false, .EnableFRINTTS = false, .EnableAFP = false, .EnableBF16 = Real.SupportsBF16});
  if (Real.SupportsFRINTTS) {
    Configs.push_back({.EnableSVE128 = false, .EnableSVE256 = false, .EnableFRINTTS = true, .EnableAFP = false, .EnableBF16 = Real.SupportsBF16});
  }
  if (Real.SupportsAFP) {
    Configs.push_back(
      {.EnableSVE128 = false, .EnableSVE256 = false, .EnableFRINTTS = Real.SupportsFRINTTS, .EnableAFP = true, .EnableBF16 = Real.SupportsBF16});
  }
  if (Real.SupportsSVE128()) {
    Configs.push_back(
      {.EnableSVE128 = true, .EnableSVE256 = false, .EnableFRINTTS = Real.SupportsFRINTTS, .EnableAFP = Real.SupportsAFP, .EnableBF16 = Real.SupportsBF16});
  }
  if (Real.SupportsSVE256()) {
    Configs.push_back(
      {.EnableSVE128 = true, .EnableSVE256 = true, .EnableFRINTTS = false, .EnableAFP = Real.SupportsAFP, .EnableBF16 = Real.SupportsBF16});
    if (Real.SupportsFRINTTS) {
      Configs.push_back(
        {.EnableSVE128 = true, .EnableSVE256 = true, .EnableFRINTTS = true, .EnableAFP = Real.SupportsAFP, .EnableBF16 = Real.SupportsBF16});
    }
  }
#endif

  constexpr std::array<uint64_t, 4> kDirtyYmm = {
    0xDEAD'BEEF'1111'2222ULL,
    0xCAFE'BABE'3333'4444ULL,
    0xFEED'FACE'5555'6666ULL,
    0xBADD'C0DE'7777'8888ULL,
  };

  for (size_t CfgIdx = 0; CfgIdx < Configs.size(); ++CfgIdx) {
    const auto& Cfg = Configs[CfgIdx];
    const auto CfgTag = fextl::fmt::format("cfg{}(sve128={},sve256={},frintts={},afp={},bf16={})", CfgIdx, Cfg.EnableSVE128,
                                           Cfg.EnableSVE256, Cfg.EnableFRINTTS, Cfg.EnableAFP, Cfg.EnableBF16);
    DYNAMIC_SECTION(CfgTag) {
      JITTestEnv Env(Cfg, /*EnableExec=*/true, /*EnableDisasm=*/false);

      SECTION("256-bit vcvt{t}ps2dq ymm (all 8 lanes including lanes 4 & 6 overflow/NaN, and Dst == Src)") {
        // Pack 16 edge-case floats into 2 batches of 8 lanes.
        const std::array<std::array<uint32_t, 8>, 2> Batches = {{
          {
            0x0000'0000U, // +0.0f
            0x8000'0000U, // -0.0f
            0x3F00'0000U, // +0.5f -> 0 (RNE), 0 (trunc)
            0xBF00'0000U, // -0.5f -> 0 (RNE), 0 (trunc)
            0x7FC0'0000U, // lane 4: qNaN -> 0x80000000 (tests SVE256 dupm fix!)
            0x3FC0'0000U, // +1.5f -> 2 (RNE), 1 (trunc)
            0x4F00'0000U, // lane 6: +2^31 -> 0x80000000 (tests SVE256 dupm fix!)
            0xBFC0'0000U, // -1.5f -> -2 (RNE), -1 (trunc)
          },
          {
            0x4EFF'FFFFU, // 2147483520.0f (max exact f32 < 2^31)
            0xCF00'0000U, // -2147483648.0f (exact INT32_MIN)
            0xCF00'0001U, // -2147483904.0f (< INT32_MIN -> 0x80000000)
            0x7F80'0000U, // +Inf -> 0x80000000
            0xFF80'0000U, // lane 4: -Inf -> 0x80000000
            0xFFC0'0001U, // -qNaN -> 0x80000000
            0x7FA0'0001U, // lane 6: sNaN -> 0x80000000
            0x4020'0000U, // +2.5f -> 2 (RNE), 2 (trunc)
          },
        }};

        for (const bool Trunc : {false, true}) {
          for (const bool AliasDstSrc : {false, true}) {
            const uint8_t Vex2 = Trunc ? 0xFE : 0xFD;
            const uint8_t ModRM = AliasDstSrc ? 0xC0 : 0xC1;
            Env.CompileBytes({0xC5, Vex2, 0x5B, ModRM, 0xC3});

            for (const auto& Batch : Batches) {
              Env.ResetForExec();
              std::array<uint64_t, 4> In {};
              std::memcpy(In.data(), Batch.data(), 32);
              Env.SetYmm(0, kDirtyYmm);
              Env.SetYmm(AliasDstSrc ? 0 : 1, In);
              Env.CTX->ExecuteThread(Env.Thread);

              const auto Out = Env.GetYmm(0);
              std::array<int32_t, 8> Got {};
              std::memcpy(Got.data(), Out.data(), 32);
              for (size_t i = 0; i < 8; ++i) {
                const float F = std::bit_cast<float>(Batch[i]);
                CHECK(Got[i] == ExpectedFloatToI32(static_cast<double>(F), Trunc));
              }
            }
          }
        }
      }

      SECTION("256-bit vcvt{t}pd2dq xmm, ymm and memory operand (zeroes [255:128], NaN/Inf/INT32 boundary)") {
        const std::array<std::array<uint64_t, 4>, 3> Batches = {{
          {
            std::bit_cast<uint64_t>(2147483647.0),  // INT32_MAX
            std::bit_cast<uint64_t>(2147483647.5),  // RNE -> 2^31 (0x80000000), trunc -> INT32_MAX
            std::bit_cast<uint64_t>(-2147483648.0), // INT32_MIN
            std::bit_cast<uint64_t>(-2147483648.6), // RNE -> -2^31-1 (0x80000000), trunc -> INT32_MIN
          },
          {
            std::bit_cast<uint64_t>(2147483648.0),  // +2^31 -> 0x80000000
            std::bit_cast<uint64_t>(-2147483649.0), // < INT32_MIN -> 0x80000000
            0x7FF8'0000'0000'0000ULL,               // qNaN -> 0x80000000
            0xFFF0'0000'0000'0000ULL,               // -Inf -> 0x80000000
          },
          {
            0x8000'0000'0000'0000ULL,      // -0.0 -> 0
            std::bit_cast<uint64_t>(1.5),  // RNE -> 2, trunc -> 1
            std::bit_cast<uint64_t>(-2.5), // RNE -> -2, trunc -> -2
            0x7FF0'0000'0000'0000ULL,      // +Inf -> 0x80000000
          },
        }};

        alignas(32) std::array<uint64_t, 4> MemSrc {};
        for (const bool Trunc : {false, true}) {
          for (const bool FromMem : {false, true}) {
            const uint8_t Vex2 = Trunc ? 0xFD : 0xFF;
            const uint8_t ModRM = FromMem ? 0x00 : 0xC1; // [rax] vs ymm1
            Env.CompileBytes({0xC5, Vex2, 0xE6, ModRM, 0xC3});

            for (const auto& Batch : Batches) {
              Env.ResetForExec();
              Env.SetYmm(0, kDirtyYmm);
              if (FromMem) {
                MemSrc = Batch;
                Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(MemSrc.data());
              } else {
                Env.SetYmm(1, Batch);
              }
              Env.CTX->ExecuteThread(Env.Thread);

              const auto Out = Env.GetYmm(0);
              std::array<int32_t, 4> Got {};
              std::memcpy(Got.data(), Out.data(), 16);
              for (size_t i = 0; i < 4; ++i) {
                const double D = std::bit_cast<double>(Batch[i]);
                CHECK(Got[i] == ExpectedFloatToI32(D, Trunc));
              }
              // VEX 128-bit destination must zero [255:128].
              CHECK(Out[2] == 0ULL);
              CHECK(Out[3] == 0ULL);
            }
          }
        }
      }

      SECTION("Scalar float-to-GPR conversions (cvt{t}ss2si / cvt{t}sd2si 32-bit & 64-bit)") {
        const std::array<uint32_t, 8> F32Vals = {
          0x0000'0000U, 0x8000'0000U, 0x3FC0'0000U, 0xBFC0'0000U, 0x4EFF'FFFFU, 0x4F00'0000U, 0x7F80'0000U, 0x7FC0'0000U,
        };
        for (const bool Trunc : {false, true}) {
          const uint8_t Op = Trunc ? 0x2C : 0x2D;
          Env.CompileBytes({0xF3, 0x0F, Op, 0xC0, 0xC3}); // cvt{t}ss2si eax, xmm0
          for (const uint32_t Bits : F32Vals) {
            Env.ResetForExec();
            Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFF'FFFF'FFFFULL;
            Env.SetYmm(0, {Bits, 0x123456789ABCDEF0ULL, 0, 0});
            Env.CTX->ExecuteThread(Env.Thread);
            const uint32_t Exp = static_cast<uint32_t>(ExpectedFloatToI32(static_cast<double>(std::bit_cast<float>(Bits)), Trunc));
            CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp));
          }

          Env.CompileBytes({0xF2, 0x48, 0x0F, Op, 0xC0, 0xC3}); // cvt{t}sd2si rax, xmm0
          for (const uint64_t Bits : std::array<uint64_t, 6> {
                 std::bit_cast<uint64_t>(1.5),
                 std::bit_cast<uint64_t>(-2.5),
                 std::bit_cast<uint64_t>(9223372036854775808.0),
                 std::bit_cast<uint64_t>(-9223372036854775808.0),
                 0x7FF0'0000'0000'0000ULL,
                 0x7FF8'0000'0000'0000ULL,
               }) {
            Env.ResetForExec();
            Env.SetYmm(0, {Bits, 0xAAAA'BBBB'CCCC'DDDDULL, 0, 0});
            Env.CTX->ExecuteThread(Env.Thread);
            const int64_t Exp = ExpectedDoubleToI64(std::bit_cast<double>(Bits), Trunc);
            CHECK(static_cast<int64_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == Exp);
          }
        }
      }

      SECTION("Scalar FP unary upper preservation, VEX [255:128] zeroing, and Dst == Src2 aliasing") {
        // vroundss xmm0, xmm0, xmm1, imm (Dst == Src1: preserves [127:32], zeroes [255:128])
        for (const uint8_t Imm : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {3}, uint8_t {4}}) {
          Env.CompileBytes({0xC4, 0xE3, 0x79, 0x0A, 0xC1, Imm, 0xC3});
          for (const float InF : {1.5f, -1.5f, 2.5f, -0.0f}) {
            Env.ResetForExec();
            Env.SetYmm(0, kDirtyYmm);
            Env.SetYmm(1, {std::bit_cast<uint32_t>(InF), 0x9999'8888'7777'6666ULL, 0, 0});
            Env.CTX->ExecuteThread(Env.Thread);

            const auto Out = Env.GetYmm(0);
            const float ExpF = Imm == 1 ? std::floor(InF) : Imm == 2 ? std::ceil(InF) : Imm == 3 ? std::trunc(InF) : std::rint(InF);
            CHECK(static_cast<uint32_t>(Out[0]) == std::bit_cast<uint32_t>(ExpF));
            CHECK((Out[0] >> 32) == (kDirtyYmm[0] >> 32));
            CHECK(Out[1] == kDirtyYmm[1]);
            CHECK(Out[2] == 0ULL);
            CHECK(Out[3] == 0ULL);
          }
        }

        // vroundsd xmm0, xmm1, xmm0, imm (Dst == Src2, Dst != Src1: merges xmm1[127:64] and zeroes [255:128])
        for (const uint8_t Imm : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {3}, uint8_t {4}}) {
          Env.CompileBytes({0xC4, 0xE3, 0x71, 0x0B, 0xC0, Imm, 0xC3});
          for (const double InD : {1.5, -1.5, -2.5, -0.0}) {
            Env.ResetForExec();
            Env.SetYmm(0, {std::bit_cast<uint64_t>(InD), 0x1111'1111'1111'1111ULL, 0x2222'2222'2222'2222ULL, 0x3333'3333'3333'3333ULL});
            Env.SetYmm(1, kDirtyYmm);
            Env.CTX->ExecuteThread(Env.Thread);

            const auto Out = Env.GetYmm(0);
            const double ExpD = Imm == 1 ? std::floor(InD) : Imm == 2 ? std::ceil(InD) : Imm == 3 ? std::trunc(InD) : std::rint(InD);
            CHECK(Out[0] == std::bit_cast<uint64_t>(ExpD));
            CHECK(Out[1] == kDirtyYmm[1]);
            CHECK(Out[2] == 0ULL);
            CHECK(Out[3] == 0ULL);
          }
        }

        // vcvtss2sd xmm0, xmm1, xmm0 (Dst == Src2, Dst != Src1)
        {
          Env.CompileBytes({0xC5, 0xF2, 0x5A, 0xC0, 0xC3});
          Env.ResetForExec();
          const float InF = -42.25f;
          Env.SetYmm(0, {std::bit_cast<uint32_t>(InF), 0xAAAA'AAAA'AAAA'AAAAULL, 0xBBBB'BBBB'BBBB'BBBBULL, 0xCCCC'CCCC'CCCC'CCCCULL});
          Env.SetYmm(1, kDirtyYmm);
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          CHECK(Out[0] == std::bit_cast<uint64_t>(static_cast<double>(InF)));
          CHECK(Out[1] == kDirtyYmm[1]);
          CHECK(Out[2] == 0ULL);
          CHECK(Out[3] == 0ULL);
        }

        // vsqrtsd xmm0, xmm1, xmm0 (Dst == Src2, Dst != Src1)
        {
          Env.CompileBytes({0xC5, 0xF3, 0x51, 0xC0, 0xC3});
          Env.ResetForExec();
          Env.SetYmm(0, {std::bit_cast<uint64_t>(625.0), 0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL});
          Env.SetYmm(1, kDirtyYmm);
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          CHECK(Out[0] == std::bit_cast<uint64_t>(25.0));
          CHECK(Out[1] == kDirtyYmm[1]);
          CHECK(Out[2] == 0ULL);
          CHECK(Out[3] == 0ULL);
        }

        // SSE roundsd xmm0, xmm1, 3: preserves [127:64] AND [255:128]!
        {
          Env.CompileBytes({0x66, 0x0F, 0x3A, 0x0B, 0xC1, 0x03, 0xC3});
          Env.ResetForExec();
          Env.SetYmm(0, kDirtyYmm);
          Env.SetYmm(1, {std::bit_cast<uint64_t>(-3.75), 0x9999'9999'9999'9999ULL, 0, 0});
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          CHECK(Out[0] == std::bit_cast<uint64_t>(-3.0));
          CHECK(Out[1] == kDirtyYmm[1]);
          CHECK(Out[2] == kDirtyYmm[2]);
          CHECK(Out[3] == kDirtyYmm[3]);
        }
      }

      SECTION("256-bit memory vcvtpd2ps and vcvtneps2bf16 zero [255:128]") {
        // vcvtpd2ps xmm0, yword [rax]
        {
          alignas(32) const std::array<double, 4> In = {1.5, -2.25, 0.0, -0.0};
          Env.CompileBytes({0xC5, 0xFD, 0x5A, 0x00, 0xC3});
          Env.ResetForExec();
          Env.SetYmm(0, kDirtyYmm);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(In.data());
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          std::array<uint32_t, 4> Got {};
          std::memcpy(Got.data(), Out.data(), 16);
          for (size_t i = 0; i < 4; ++i) {
            CHECK(Got[i] == std::bit_cast<uint32_t>(static_cast<float>(In[i])));
          }
          CHECK(Out[2] == 0ULL);
          CHECK(Out[3] == 0ULL);
        }

        // vcvtneps2bf16 xmm0, yword [rax]
        if (Cfg.EnableBF16) {
          alignas(32) const std::array<float, 8> In = {1.0f, -2.5f, 3.1415926f, -0.0f, 65504.0f, 1.00390625f, -128.5f, 0.5f};
          Env.CompileBytes({0xC4, 0xE2, 0x7E, 0x72, 0x00, 0xC3});
          Env.ResetForExec();
          Env.SetYmm(0, kDirtyYmm);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(In.data());
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          std::array<uint16_t, 8> Got {};
          std::memcpy(Got.data(), Out.data(), 16);
          for (size_t i = 0; i < 8; ++i) {
            CHECK(Got[i] == F32ToBF16RNE(In[i]));
          }
          CHECK(Out[2] == 0ULL);
          CHECK(Out[3] == 0ULL);
        }
      }

      SECTION("AVX-NE-CONVERT interleaved f16/bf16 loads and m16 page-end fault safety") {
        alignas(32) const std::array<uint16_t, 16> Src16 = {
          0x3C00, 0xC000, 0x4200, 0xBC00, // 1.0, -2.0, 3.0, -1.0 (as f16)
          0x4400, 0x4500, 0x4600, 0x4700, // 4.0, 5.0, 6.0, 7.0
          0x4800, 0xC800, 0x0000, 0x8000, // 8.0, -8.0, +0.0, -0.0
          0x7C00, 0xFC00, 0x3800, 0xB800, // +Inf, -Inf, 0.5, -0.5
        };

        for (const bool Is256 : {false, true}) {
          const size_t Lanes = Is256 ? 8 : 4;
          // vcvtneeph2ps (even f16) and vcvtneoph2ps (odd f16)
          for (const bool Odd : {false, true}) {
            const uint8_t Vex2 = static_cast<uint8_t>((Is256 ? 0x7C : 0x78) | (Odd ? 0 : 1));
            Env.CompileBytes({0xC4, 0xE2, Vex2, 0xB0, 0x00, 0xC3});
            Env.ResetForExec();
            Env.SetYmm(0, kDirtyYmm);
            Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(Src16.data());
            Env.CTX->ExecuteThread(Env.Thread);

            const auto Out = Env.GetYmm(0);
            std::array<uint32_t, 8> Got {};
            std::memcpy(Got.data(), Out.data(), 32);
            for (size_t i = 0; i < Lanes; ++i) {
              CHECK(Got[i] == F16ToF32Bits(Src16[2 * i + (Odd ? 1 : 0)]));
            }
            if (!Is256) {
              CHECK(Out[2] == 0ULL);
              CHECK(Out[3] == 0ULL);
            }
          }

          // vcvtneebf162ps (even bf16) and vcvtneobf162ps (odd bf16)
          for (const bool Odd : {false, true}) {
            const uint8_t Vex2 = static_cast<uint8_t>((Is256 ? 0x7C : 0x78) | (Odd ? 3 : 2));
            Env.CompileBytes({0xC4, 0xE2, Vex2, 0xB0, 0x00, 0xC3});
            Env.ResetForExec();
            Env.SetYmm(0, kDirtyYmm);
            Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(Src16.data());
            Env.CTX->ExecuteThread(Env.Thread);

            const auto Out = Env.GetYmm(0);
            std::array<uint32_t, 8> Got {};
            std::memcpy(Got.data(), Out.data(), 32);
            for (size_t i = 0; i < Lanes; ++i) {
              CHECK(Got[i] == (static_cast<uint32_t>(Src16[2 * i + (Odd ? 1 : 0)]) << 16));
            }
            if (!Is256) {
              CHECK(Out[2] == 0ULL);
              CHECK(Out[3] == 0ULL);
            }
          }
        }

        // Forwarding test: vmovdqu [rax], xmm1; vcvtneobf162ps xmm0, [rax]; ret with dirty ymm1[255:128].
        {
          alignas(32) std::array<uint64_t, 4> Scratch {};
          Env.CompileBytes({
            0xC5,
            0xFA,
            0x7F,
            0x08, // vmovdqu oword [rax], xmm1
            0xC4,
            0xE2,
            0x7B,
            0xB0,
            0x00, // vcvtneobf162ps xmm0, oword [rax]
            0xC3, // ret
          });
          Env.ResetForExec();
          Env.SetYmm(0, kDirtyYmm);
          Env.SetYmm(1, kDirtyYmm);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(Scratch.data());
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          CHECK(Out[0] == (kDirtyYmm[0] & 0xFFFF'0000'FFFF'0000ULL));
          CHECK(Out[1] == (kDirtyYmm[1] & 0xFFFF'0000'FFFF'0000ULL));
          CHECK(Out[2] == 0ULL);
          CHECK(Out[3] == 0ULL);
        }

        // Page-boundary fault-safety test for vbcstnesh2ps & vbcstnebf162ps (must only load 2 bytes).
        const size_t PageSize = std::max<size_t>(FEXCore::Utils::FEX_PAGE_SIZE, static_cast<size_t>(::sysconf(_SC_PAGESIZE)));
        void* Guarded = FEXCore::Allocator::mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(Guarded != MAP_FAILED);
        REQUIRE(mprotect(static_cast<uint8_t*>(Guarded) + PageSize, PageSize, PROT_NONE) == 0);

        uint16_t* Tail16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(Guarded) + PageSize - sizeof(uint16_t));
        *Tail16 = 0x4200U; // f16: 3.0f; bf16: 32.0f (0x42000000)

        // vbcstnesh2ps ymm0, word [rax]
        {
          Env.CompileBytes({0xC4, 0xE2, 0x7D, 0xB1, 0x00, 0xC3});
          Env.ResetForExec();
          Env.SetYmm(0, kDirtyYmm);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(Tail16);
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          std::array<uint32_t, 8> Got {};
          std::memcpy(Got.data(), Out.data(), 32);
          for (size_t i = 0; i < 8; ++i) {
            CHECK(Got[i] == F16ToF32Bits(0x4200U));
          }
        }

        // vbcstnebf162ps ymm0, word [rax]
        {
          Env.CompileBytes({0xC4, 0xE2, 0x7E, 0xB1, 0x00, 0xC3});
          Env.ResetForExec();
          Env.SetYmm(0, kDirtyYmm);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(Tail16);
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          std::array<uint32_t, 8> Got {};
          std::memcpy(Got.data(), Out.data(), 32);
          for (size_t i = 0; i < 8; ++i) {
            CHECK(Got[i] == 0x4200'0000U);
          }
        }

        FEXCore::Allocator::munmap(Guarded, PageSize * 2);
      }

#if defined(ARCHITECTURE_arm64) && !defined(VIXL_SIMULATOR)
      SECTION("Native ARM64 MXCSR rounding modes across FRINTTS and non-FRINTTS") {
        // MXCSR RC field (bits 14:13): 0=RNE, 1=Floor(-Inf), 2=Ceil(+Inf), 3=Trunc(0).
        constexpr std::array<uint32_t, 4> MxcsrVals = {0x1F80U, 0x3F80U, 0x5F80U, 0x7F80U};
        alignas(16) uint32_t MxcsrMem = 0x1F80U;
        alignas(16) const uint32_t DefaultMxcsr = 0x1F80U;

        // ldmxcsr [rdi]; vcvtpd2dq xmm0, ymm1; ldmxcsr [rsi]; ret
        Env.CompileBytes({0x0F, 0xAE, 0x17, 0xC5, 0xFF, 0xE6, 0xC1, 0x0F, 0xAE, 0x16, 0xC3});
        const std::array<uint64_t, 4> InD = {
          std::bit_cast<uint64_t>(1.25),
          std::bit_cast<uint64_t>(-1.25),
          std::bit_cast<uint64_t>(2147483647.25),  // Ceil -> 2^31 -> 0x80000000!
          std::bit_cast<uint64_t>(-2147483648.25), // Floor -> -2^31-1 -> 0x80000000!
        };

        for (int Mode = 0; Mode < 4; ++Mode) {
          MxcsrMem = MxcsrVals[Mode];
          Env.ResetForExec();
          Env.SetYmm(0, kDirtyYmm);
          Env.SetYmm(1, InD);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&MxcsrMem);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&DefaultMxcsr);
          Env.CTX->ExecuteThread(Env.Thread);

          const auto Out = Env.GetYmm(0);
          std::array<int32_t, 4> Got {};
          std::memcpy(Got.data(), Out.data(), 16);
          for (size_t i = 0; i < 4; ++i) {
            CHECK(Got[i] == ExpectedFloatToI32(std::bit_cast<double>(InD[i]), false, Mode));
          }
          CHECK(Out[2] == 0ULL);
          CHECK(Out[3] == 0ULL);
        }
      }
#endif
    }
  }
}
#endif
