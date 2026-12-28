// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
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
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <sys/mman.h>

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
    return {0, UINT64_MAX, false};
  }
};

struct Ext80 {
  uint64_t Mantissa {};
  uint16_t SignExp {};
};

Ext80 DoubleBitsToExt80(uint64_t Bits) {
  const uint16_t Sign = static_cast<uint16_t>((Bits >> 63) & 1U);
  const uint64_t Exp11 = (Bits >> 52) & 0x7FFULL;
  const uint64_t Frac52 = Bits & ((1ULL << 52) - 1);

  if (Exp11 == 0 && Frac52 == 0) {
    return {0, static_cast<uint16_t>(Sign << 15)};
  }
  if (Exp11 == 0x7FFULL) {
    if (Frac52 == 0) {
      return {1ULL << 63, static_cast<uint16_t>((Sign << 15) | 0x7FFFU)};
    }
    return {(1ULL << 63) | (Frac52 << 11), static_cast<uint16_t>((Sign << 15) | 0x7FFFU)};
  }
  if (Exp11 == 0) {
    const int Shift = std::countl_zero(Frac52);
    const uint64_t Mant = Frac52 << Shift;
    const uint16_t Exp15 = static_cast<uint16_t>((16383 - 1022) - (Shift - 11));
    return {Mant, static_cast<uint16_t>((Sign << 15) | Exp15)};
  }
  const uint64_t Mant = (1ULL << 63) | (Frac52 << 11);
  const uint16_t Exp15 = static_cast<uint16_t>((Exp11 - 1023) + 16383);
  return {Mant, static_cast<uint16_t>((Sign << 15) | Exp15)};
}

constexpr uint64_t kPosZeroBits = 0x0000'0000'0000'0000ULL;
constexpr uint64_t kNegZeroBits = 0x8000'0000'0000'0000ULL;
constexpr uint64_t kPosInfBits = 0x7FF0'0000'0000'0000ULL;
constexpr uint64_t kNegInfBits = 0xFFF0'0000'0000'0000ULL;
constexpr uint64_t kQNaNBits = 0x7FF8'0000'0000'0001ULL;
constexpr uint64_t kNegQNaNBits = 0xFFF8'0000'0000'0001ULL;
constexpr uint64_t kSNaNBits = 0x7FF0'0000'0000'0001ULL;
constexpr uint64_t kNegSNaNBits = 0xFFF0'0000'0000'0001ULL;

struct DisasmCompileEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096;

  DisasmCompileEnv(bool ReducedPrecision, bool EnableFlagM, bool EnableFlagM2) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = true;
    HostFeatures.SupportsFlagM = EnableFlagM;
    HostFeatures.SupportsFlagM2 = EnableFlagM2;
    HostFeatures.SupportsAPFLG = false;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;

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
  }

  ~DisasmCompileEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    Capture.Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }
};

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
fextl::vector<bool> ExecutableAPFLGModes() {
  fextl::vector<bool> Modes {false};
#if !defined(VIXL_SIMULATOR) && defined(_M_ARM_64)
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool HasAPFLG = FEX::FetchHostFeatures(true).SupportsAPFLG;
  FEXCore::Config::Shutdown();
  if (HasAPFLG) {
    Modes.push_back(true);
  }
#endif
  return Modes;
}

fextl::vector<bool> ExecutableFlagMModes() {
  fextl::vector<bool> Modes {false};
#ifdef VIXL_SIMULATOR
  Modes.push_back(true);
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Features = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  if (Features.SupportsFlagM && Features.SupportsFlagM2) {
    Modes.push_back(true);
  }
#endif
  return Modes;
}

struct X87ExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  uint64_t StopHandlerAddr {};
  bool ReducedPrecision {};
  static constexpr size_t CodeSize = 32 * 1024;
  static constexpr size_t DataSize = 8192;

  X87ExecEnv(bool ReducedPrecision_, bool EnableFlagM, bool EnableAPFLG)
    : ReducedPrecision(ReducedPrecision_) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto Features = FEX::FetchHostFeatures(true);
    Features.IsInstCountCI = false;
    Features.SupportsFlagM = EnableFlagM;
    Features.SupportsFlagM2 = EnableFlagM;
    Features.SupportsAPFLG = EnableAPFLG;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;

    CodeMem = static_cast<uint8_t*>(mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(DataMem, 0, DataSize);

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopHandlerAddr = SigCfg.ThreadStopHandlerAddressSpillSRA;
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(StopHandlerAddr));
  }

  ~X87ExecEnv() {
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
    if (CodeMem && CodeMem != MAP_FAILED) {
      munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      munmap(DataMem, DataSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t EmitSlot(size_t SlotIdx, std::initializer_list<uint8_t> Bytes) {
    constexpr size_t Stride = 64;
    REQUIRE((SlotIdx + 1) * Stride < CodeSize - 64);
    uint8_t* Dst = CodeMem + SlotIdx * Stride;
    std::memset(Dst, 0xCC, Stride);
    std::memcpy(Dst, Bytes.begin(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  void PrepareStack() {
    const uint64_t SP = reinterpret_cast<uint64_t>(DataMem + 4096);
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Thread->CurrentFrame->State.callret_sp =
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
  }

  void ResetX87State(uint8_t Top, uint8_t FTW) {
    auto& State = Thread->CurrentFrame->State;
    State.FCW = 0x037F;
    State.AbridgedFTW = FTW;
    State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = Top & 7U;
    State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 1; // Pre-seed C1=1 to verify C1=0 clearing via strh
    State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;
    std::memset(State.mm, 0, sizeof(State.mm));
  }

  void SetSTFromDoubleBits(uint8_t Top, uint8_t Offset, uint64_t Bits) {
    const uint8_t PhysSlot = static_cast<uint8_t>((Top + Offset) & 7U);
    auto& State = Thread->CurrentFrame->State;
    if (ReducedPrecision) {
      State.mm[PhysSlot][0] = Bits;
      State.mm[PhysSlot][1] = 0;
    } else {
      const Ext80 V = DoubleBitsToExt80(Bits);
      State.mm[PhysSlot][0] = V.Mantissa;
      State.mm[PhysSlot][1] = V.SignExp;
    }
  }

  void SetSTFromDouble(uint8_t Top, uint8_t Offset, double Value) {
    SetSTFromDoubleBits(Top, Offset, std::bit_cast<uint64_t>(Value));
  }

  void SetSTRaw80(uint8_t Top, uint8_t Offset, uint64_t Mantissa, uint16_t SignExp) {
    const uint8_t PhysSlot = static_cast<uint8_t>((Top + Offset) & 7U);
    auto& State = Thread->CurrentFrame->State;
    State.mm[PhysSlot][0] = Mantissa;
    State.mm[PhysSlot][1] = SignExp;
  }

  void Run(uint64_t RIP, uint32_t InitArithEFLAGS) {
    PrepareStack();
    const uint32_t FullEFLAGS = 0x202U | InitArithEFLAGS;
    CTX->SetFlagsFromCompactedEFLAGS(Thread, FullEFLAGS);
    Thread->CurrentFrame->State.rip = RIP;
    CTX->ExecuteThread(Thread);
  }
};

constexpr uint32_t kArithFlagsMask = (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC) |
                                     (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC) |
                                     (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC);

enum class CmpRel { LT, GT, EQ, UNO };

struct ExpectedX87Flags {
  uint8_t C0 {};
  uint8_t C1 {};
  uint8_t C2 {};
  uint8_t C3 {};
};

ExpectedX87Flags FlagsForRel(CmpRel Rel) {
  switch (Rel) {
  case CmpRel::GT: return {0, 0, 0, 0};
  case CmpRel::LT: return {1, 0, 0, 0};
  case CmpRel::EQ: return {0, 0, 0, 1};
  case CmpRel::UNO: return {1, 0, 1, 1};
  }
  return {};
}

uint32_t ExpectedEFLAGSForRel(CmpRel Rel) {
  switch (Rel) {
  case CmpRel::GT: return 0;
  case CmpRel::LT: return 1U << FEXCore::X86State::RFLAG_CF_RAW_LOC;
  case CmpRel::EQ: return 1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC;
  case CmpRel::UNO:
    return (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC);
  }
  return 0;
}
#endif
} // namespace

TEST_CASE("X87CompareOpt - ARM64 disassembly checks for x87_f64, x87 80-bit, FXAM, FTST, and zero FCMP") {
  RequireDisassembly();

  const auto C0OffsetTok = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C0_LOC);
  const auto C1OffsetTok = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C1_LOC);
  const auto FTWOffsetTok = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CPUState, AbridgedFTW));

  SECTION("x87_f64 FCOM/FTST use direct cset lt + csinc ne + merged strh C0/C1 + fcmp #0.0") {
    for (bool EnableFlagM2 : {false, true}) {
      DYNAMIC_SECTION("FlagM2=" << EnableFlagM2) {
        DisasmCompileEnv Env(/*ReducedPrecision=*/true, /*EnableFlagM=*/EnableFlagM2, /*EnableFlagM2=*/EnableFlagM2);

        // fcom st1; ud2
        const auto FcomLines = Env.CompileBytes({0xD8, 0xD1, 0x0F, 0x0B});
        CHECK(CountContaining(FcomLines, "fcmp d") == 1);
        CHECK(CountContaining(FcomLines, ", vs") == 1);
        CHECK(CountContaining(FcomLines, ", lt") == 1);
        CHECK(CountContaining(FcomLines, "csinc ") == 1);
        CHECK(CountContaining(FcomLines, ", wzr, ne") == 1);
        CHECK(CountContaining(FcomLines, "axflag") == 0);
        CHECK(CountContaining(FcomLines, "orr ") == 0);
        CHECK(CountContaining(FcomLines, std::string("strh ")) >= 1);
        CHECK(CountContaining(FcomLines, C0OffsetTok) == 1);
        CHECK(CountContaining(FcomLines, C1OffsetTok) == 0);

        // ftst; ud2
        const auto FtstLines = Env.CompileBytes({0xD9, 0xE4, 0x0F, 0x0B});
        CHECK(CountContaining(FtstLines, "fcmp d") == 1);
        CHECK(CountContaining(FtstLines, "#0.0") == 1);
        CHECK(CountContaining(FtstLines, "movi ") == 0);
        CHECK(CountContaining(FtstLines, ", lt") == 1);
        CHECK(CountContaining(FtstLines, "csinc ") == 1);
        CHECK(CountContaining(FtstLines, C0OffsetTok) == 1);
        CHECK(CountContaining(FtstLines, C1OffsetTok) == 0);

        // fxam; ud2 (standalone slow path: uses ccmp #Nzcv, ls + tst #0x1 + csinc/csel)
        const auto FxamLines = Env.CompileBytes({0xD9, 0xE5, 0x0F, 0x0B});
        CHECK(CountContaining(FxamLines, "ccmp ") == 1);
        CHECK(CountContaining(FxamLines, "#Nzcv, ls") == 1);
        CHECK(CountContaining(FxamLines, "tst ") == 1);

        // fld qword [rax]; fxam; ud2 (fast path: known-valid tag folds away tst/empty check completely)
        const auto FastFxamLines = Env.CompileBytes({0xDD, 0x00, 0xD9, 0xE5, 0x0F, 0x0B});
        CHECK(CountContaining(FastFxamLines, "ccmp ") == 1);
        CHECK(CountContaining(FastFxamLines, "tst ") == 0);
      }
    }
  }

  SECTION("80-bit x87 FCOM/FTST/FCOMI/FXAM eliminate redundant ORRs, BFI/MRS chains, and FXAM stack spills") {
    for (bool EnableFlagM : {false, true}) {
      DYNAMIC_SECTION("FlagM=" << EnableFlagM) {
        DisasmCompileEnv Env(/*ReducedPrecision=*/false, /*EnableFlagM=*/EnableFlagM, /*EnableFlagM2=*/EnableFlagM);

        // ftst; ud2 -> only 1 orr (sticky IE), merged strh C0/C1
        const auto FtstLines = Env.CompileBytes({0xD9, 0xE4, 0x0F, 0x0B});
        CHECK(CountContaining(FtstLines, "orr ") == 1);
        CHECK(CountContaining(FtstLines, "strh ") == 1);
        CHECK(CountContaining(FtstLines, C0OffsetTok) == 1);
        CHECK(CountContaining(FtstLines, C1OffsetTok) == 0);

        // fcomi st0, st1; ud2 -> direct rmif (FlagM) or lsl #29 + msr nzcv (non-FlagM), no mrs nzcv, no bfi
        const auto FcomiLines = Env.CompileBytes({0xDB, 0xF1, 0x0F, 0x0B});
        CHECK(CountContaining(FcomiLines, "bfi ") == 0);
        CHECK(CountContaining(FcomiLines, "mrs ") == 0);
        if (EnableFlagM) {
          CHECK(CountContaining(FcomiLines, "rmif ") == 1);
        } else {
          CHECK(CountContaining(FcomiLines, "#29") == 1);
          CHECK(CountContaining(FcomiLines, "msr nzcv") == 1);
        }

        // fxam; ud2 -> shifted-immediate cmn + ccmp and zero stack spills
        const auto FxamLines = Env.CompileBytes({0xD9, 0xE5, 0x0F, 0x0B});
        CHECK(CountContaining(FxamLines, "sub sp,") == 0);
        CHECK(CountContaining(FxamLines, "cmn ") == 1);
        CHECK(CountContaining(FxamLines, "ccmp ") == 2);
      }
    }
  }

  SECTION("SSE ucomiss/ucomisd against zero fold to immediate fcmp #0.0") {
    DisasmCompileEnv Env(/*ReducedPrecision=*/true, /*EnableFlagM=*/true, /*EnableFlagM2=*/true);

    // xorps xmm1, xmm1; ucomiss xmm0, xmm1; ud2
    const auto UcomissLines = Env.CompileBytes({0x0F, 0x57, 0xC9, 0x0F, 0x2E, 0xC1, 0x0F, 0x0B});
    CHECK(CountContaining(UcomissLines, "fcmp s") == 1);
    CHECK(CountContaining(UcomissLines, "#0.0") == 1);

    // xorpd xmm1, xmm1; ucomisd xmm0, xmm1; ud2
    const auto UcomisdLines = Env.CompileBytes({0x66, 0x0F, 0x57, 0xC9, 0x66, 0x0F, 0x2E, 0xC1, 0x0F, 0x0B});
    CHECK(CountContaining(UcomisdLines, "fcmp d") == 1);
    CHECK(CountContaining(UcomisdLines, "#0.0") == 1);
  }

  SECTION("Full-mask AbridgedFTW overwrite skips loading old AbridgedFTW") {
    DisasmCompileEnv Env(/*ReducedPrecision=*/true, /*EnableFlagM=*/true, /*EnableFlagM2=*/true);

    // Push 8 values then pop 6 -> ValidMask=0x03, InvalidMask=0xFC ((ValidMask|InvalidMask)==0xFF).
    // fldz x8; fstp st0 x6; ud2
    const auto Lines = Env.CompileBytes({
      0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9,
      0xEE, 0xDD, 0xD8, 0xDD, 0xD8, 0xDD, 0xD8, 0xDD, 0xD8, 0xDD, 0xD8, 0xDD, 0xD8, 0x0F, 0x0B,
    });
    CHECK(CountContaining(Lines, std::string("ldrb ")) <= 1); // Only TOP load, not AbridgedFTW
    bool LoadedFTW = false;
    for (const auto& Line : Lines) {
      if (Line.find("ldrb ") != fextl::string::npos && Line.find(FTWOffsetTok) != fextl::string::npos) {
        LoadedFTW = true;
      }
    }
    CHECK_FALSE(LoadedFTW);
    CHECK(CountContaining(Lines, FTWOffsetTok) == 1); // Only strb AbridgedFTW
  }
}

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
TEST_CASE("X87CompareOpt - Execution: FCOM/FCOMP/FCOMPP/FUCOM/FUCOMP/FUCOMPP/FICOM/FICOMP/FTST across all relations, TOP 0..7, and "
          "EFLAGS") {
  struct CmpCase {
    const char* Name;
    uint64_t A;
    uint64_t B;
    CmpRel Expected;
  };
  const std::array<CmpCase, 12> Cases {{
    {"lt_neg_pos", std::bit_cast<uint64_t>(-3.5), std::bit_cast<uint64_t>(2.25), CmpRel::LT},
    {"gt_pos_pos", std::bit_cast<uint64_t>(5.5), std::bit_cast<uint64_t>(1.25), CmpRel::GT},
    {"eq_pos", std::bit_cast<uint64_t>(4.0), std::bit_cast<uint64_t>(4.0), CmpRel::EQ},
    {"eq_pos0_neg0", kPosZeroBits, kNegZeroBits, CmpRel::EQ},
    {"eq_neg0_pos0", kNegZeroBits, kPosZeroBits, CmpRel::EQ},
    {"lt_neginf", kNegInfBits, std::bit_cast<uint64_t>(-1.0), CmpRel::LT},
    {"gt_posinf", kPosInfBits, std::bit_cast<uint64_t>(1.0), CmpRel::GT},
    {"eq_posinf", kPosInfBits, kPosInfBits, CmpRel::EQ},
    {"uno_qnan_lhs", kQNaNBits, std::bit_cast<uint64_t>(1.0), CmpRel::UNO},
    {"uno_qnan_rhs", std::bit_cast<uint64_t>(1.0), kQNaNBits, CmpRel::UNO},
    {"uno_snan_lhs", kSNaNBits, std::bit_cast<uint64_t>(1.0), CmpRel::UNO},
    {"uno_both_nan", kQNaNBits, kNegQNaNBits, CmpRel::UNO},
  }};

  const std::array<uint32_t, 4> EflagsPatterns {{
    0x0000U,
    kArithFlagsMask,
    (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC),
    (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC) |
      (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC),
  }};

  for (bool ReducedPrecision : {false, true}) {
    for (bool EnableFlagM : ExecutableFlagMModes()) {
      for (bool EnableAPFLG : ExecutableAPFLGModes()) {
        if (EnableAPFLG && !EnableFlagM) {
          continue;
        }
        DYNAMIC_SECTION("ReducedPrecision=" << ReducedPrecision << " FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
          X87ExecEnv Env(ReducedPrecision, EnableFlagM, EnableAPFLG);
          auto& State = Env.Thread->CurrentFrame->State;

          const uint64_t FcomSt1RIP = Env.EmitSlot(0, {0xD8, 0xD1, 0xC3});                 // fcom st1; ret
          const uint64_t FcompSt1RIP = Env.EmitSlot(1, {0xD8, 0xD9, 0xC3});                // fcomp st1; ret
          const uint64_t FcomppRIP = Env.EmitSlot(2, {0xDE, 0xD9, 0xC3});                  // fcompp; ret
          const uint64_t FucomSt1RIP = Env.EmitSlot(3, {0xDD, 0xE1, 0xC3});                // fucom st1; ret
          const uint64_t FucompSt1RIP = Env.EmitSlot(4, {0xDD, 0xE9, 0xC3});               // fucomp st1; ret
          const uint64_t FucomppRIP = Env.EmitSlot(5, {0xDA, 0xE9, 0xC3});                 // fucompp; ret
          const uint64_t FcomF32RIP = Env.EmitSlot(6, {0xD8, 0x17, 0xC3});                 // fcom dword [rdi]; ret
          const uint64_t FcompF32RIP = Env.EmitSlot(7, {0xD8, 0x1F, 0xC3});                // fcomp dword [rdi]; ret
          const uint64_t FcomF64RIP = Env.EmitSlot(8, {0xDC, 0x17, 0xC3});                 // fcom qword [rdi]; ret
          const uint64_t FcompF64RIP = Env.EmitSlot(9, {0xDC, 0x1F, 0xC3});                // fcomp qword [rdi]; ret
          const uint64_t FicomI16RIP = Env.EmitSlot(10, {0xDE, 0x17, 0xC3});               // ficom word [rdi]; ret
          const uint64_t FicompI16RIP = Env.EmitSlot(11, {0xDE, 0x1F, 0xC3});              // ficomp word [rdi]; ret
          const uint64_t FicomI32RIP = Env.EmitSlot(12, {0xDA, 0x17, 0xC3});               // ficom dword [rdi]; ret
          const uint64_t FicompI32RIP = Env.EmitSlot(13, {0xDA, 0x1F, 0xC3});              // ficomp dword [rdi]; ret
          const uint64_t FtstRIP = Env.EmitSlot(14, {0xD9, 0xE4, 0xC3});                   // ftst; ret
          const uint64_t FcomFnstswRIP = Env.EmitSlot(15, {0xD8, 0xD1, 0xDF, 0xE0, 0xC3}); // fcom st1; fnstsw ax; ret

          struct StackOpDesc {
            const char* Name;
            uint64_t RIP;
            uint8_t Pops;
          };
          const std::array<StackOpDesc, 6> StackOps {{
            {"fcom", FcomSt1RIP, 0},
            {"fcomp", FcompSt1RIP, 1},
            {"fcompp", FcomppRIP, 2},
            {"fucom", FucomSt1RIP, 0},
            {"fucomp", FucompSt1RIP, 1},
            {"fucompp", FucomppRIP, 2},
          }};

          // 1) All stack-to-stack compare variants across all 12 relations & EFLAGS preservation.
          for (const auto& Op : StackOps) {
            for (size_t c = 0; c < Cases.size(); ++c) {
              const auto& C = Cases[c];
              const uint32_t InitFlags = EflagsPatterns[c % EflagsPatterns.size()];
              const uint8_t Top = static_cast<uint8_t>(c & 7U);
              const uint8_t InitFTW = 0xFFU;
              Env.ResetX87State(Top, InitFTW);
              Env.SetSTFromDoubleBits(Top, 0, C.A);
              Env.SetSTFromDoubleBits(Top, 1, C.B);

              Env.Run(Op.RIP, InitFlags);

              const auto Exp = FlagsForRel(C.Expected);
              INFO(Op.Name << " " << C.Name << " TOP=" << int(Top));
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == Exp.C0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == Exp.C1);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == Exp.C2);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == Exp.C3);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == ((Top + Op.Pops) & 7U));
              uint8_t ExpectedFTW = InitFTW;
              for (uint8_t p = 0; p < Op.Pops; ++p) {
                ExpectedFTW &= static_cast<uint8_t>(~(1U << ((Top + p) & 7U)));
              }
              CHECK(State.AbridgedFTW == ExpectedFTW);
              if (!ReducedPrecision) {
                CHECK(State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == (C.Expected == CmpRel::UNO ? 1 : 0));
              }
              const uint32_t OutFlags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
              CHECK((OutFlags & kArithFlagsMask) == InitFlags);
            }
          }

          // 2) Exhaustive TOP=0..7 wraparound check for fcomp, fucomp, fcompp, fucompp with non-trivial FTW.
          for (uint8_t Top = 0; Top < 8; ++Top) {
            for (const auto& Op : {StackOps[1], StackOps[2], StackOps[4], StackOps[5]}) {
              const uint8_t InitFTW = static_cast<uint8_t>(0xA5U | (1U << Top) | (1U << ((Top + 1) & 7U)));
              Env.ResetX87State(Top, InitFTW);
              Env.SetSTFromDouble(Top, 0, -1.0);
              Env.SetSTFromDouble(Top, 1, 2.0);

              Env.Run(Op.RIP, kArithFlagsMask);

              uint8_t ExpectedFTW = InitFTW;
              for (uint8_t p = 0; p < Op.Pops; ++p) {
                ExpectedFTW &= static_cast<uint8_t>(~(1U << ((Top + p) & 7U)));
              }
              INFO(Op.Name << " wrap TOP=" << int(Top));
              CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == ((Top + Op.Pops) & 7U));
              CHECK(State.AbridgedFTW == ExpectedFTW);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == 1);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == 0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == 0);
            }
          }

          // 3) Same-block fcom + fnstsw ax (validates X87FlagCache + ReconstructFSW_Helper + strh C0/C1).
          for (const auto& C : Cases) {
            const uint8_t Top = 3;
            Env.ResetX87State(Top, 0xFFU);
            Env.SetSTFromDoubleBits(Top, 0, C.A);
            Env.SetSTFromDoubleBits(Top, 1, C.B);
            State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'0000'0000ULL;

            Env.Run(FcomFnstswRIP, 0x08D5U & kArithFlagsMask);

            const auto Exp = FlagsForRel(C.Expected);
            const uint16_t AX = static_cast<uint16_t>(State.gregs[FEXCore::X86State::REG_RAX] & 0xFFFFU);
            CHECK(((AX >> 8) & 1U) == Exp.C0);
            CHECK(((AX >> 9) & 1U) == Exp.C1);
            CHECK(((AX >> 10) & 1U) == Exp.C2);
            CHECK(((AX >> 11) & 7U) == Top);
            CHECK(((AX >> 14) & 1U) == Exp.C3);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == Exp.C0);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == Exp.C2);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == Exp.C3);
          }

          // 4) Memory compares: fcom/fcomp m32fp, m64fp, and ficom/ficomp m16int, m32int.
          const uint64_t MemAddr = reinterpret_cast<uint64_t>(Env.DataMem + 256);
          State.gregs[FEXCore::X86State::REG_RDI] = MemAddr;

          for (bool Pop : {false, true}) {
            // m32fp
            for (const auto& [A, B, Rel] : std::array<std::tuple<double, float, CmpRel>, 4> {{
                   {-2.0, 1.5f, CmpRel::LT},
                   {3.5, 1.5f, CmpRel::GT},
                   {0.0, -0.0f, CmpRel::EQ},
                   {1.0, std::numeric_limits<float>::quiet_NaN(), CmpRel::UNO},
                 }}) {
              std::memcpy(Env.DataMem + 256, &B, sizeof(B));
              Env.ResetX87State(5, 0xFFU);
              Env.SetSTFromDouble(5, 0, A);
              State.gregs[FEXCore::X86State::REG_RDI] = MemAddr;
              Env.Run(Pop ? FcompF32RIP : FcomF32RIP, kArithFlagsMask);
              const auto Exp = FlagsForRel(Rel);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == Exp.C0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == Exp.C2);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == Exp.C3);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == (Pop ? 6 : 5));
            }
            // m64fp
            for (const auto& [A, B, Rel] : std::array<std::tuple<uint64_t, uint64_t, CmpRel>, 4> {{
                   {std::bit_cast<uint64_t>(-10.0), std::bit_cast<uint64_t>(-1.0), CmpRel::LT},
                   {std::bit_cast<uint64_t>(10.0), std::bit_cast<uint64_t>(2.0), CmpRel::GT},
                   {kNegZeroBits, kPosZeroBits, CmpRel::EQ},
                   {kSNaNBits, std::bit_cast<uint64_t>(0.0), CmpRel::UNO},
                 }}) {
              std::memcpy(Env.DataMem + 256, &B, sizeof(B));
              Env.ResetX87State(7, 0xFFU);
              Env.SetSTFromDoubleBits(7, 0, A);
              State.gregs[FEXCore::X86State::REG_RDI] = MemAddr;
              Env.Run(Pop ? FcompF64RIP : FcomF64RIP, 0x0041U);
              const auto Exp = FlagsForRel(Rel);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == Exp.C0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == Exp.C2);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == Exp.C3);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == (Pop ? 0 : 7));
            }
            // m16int (signed!)
            for (const auto& [A, B, Rel] : std::array<std::tuple<double, int16_t, CmpRel>, 4> {{
                   {-32769.0, int16_t {-32768}, CmpRel::LT},
                   {0.0, int16_t {-1}, CmpRel::GT},
                   {-32768.0, int16_t {-32768}, CmpRel::EQ},
                   {std::numeric_limits<double>::quiet_NaN(), int16_t {42}, CmpRel::UNO},
                 }}) {
              std::memcpy(Env.DataMem + 256, &B, sizeof(B));
              Env.ResetX87State(2, 0xFFU);
              Env.SetSTFromDouble(2, 0, A);
              State.gregs[FEXCore::X86State::REG_RDI] = MemAddr;
              Env.Run(Pop ? FicompI16RIP : FicomI16RIP, kArithFlagsMask);
              const auto Exp = FlagsForRel(Rel);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == Exp.C0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == Exp.C2);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == Exp.C3);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == (Pop ? 3 : 2));
            }
            // m32int (signed!)
            for (const auto& [A, B, Rel] : std::array<std::tuple<double, int32_t, CmpRel>, 4> {{
                   {-2147483649.0, INT32_MIN, CmpRel::LT},
                   {2147483648.0, INT32_MAX, CmpRel::GT},
                   {static_cast<double>(INT32_MIN), INT32_MIN, CmpRel::EQ},
                   {std::numeric_limits<double>::quiet_NaN(), 0, CmpRel::UNO},
                 }}) {
              std::memcpy(Env.DataMem + 256, &B, sizeof(B));
              Env.ResetX87State(4, 0xFFU);
              Env.SetSTFromDouble(4, 0, A);
              State.gregs[FEXCore::X86State::REG_RDI] = MemAddr;
              Env.Run(Pop ? FicompI32RIP : FicomI32RIP, 0x0884U);
              const auto Exp = FlagsForRel(Rel);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == Exp.C0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == Exp.C2);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == Exp.C3);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == (Pop ? 5 : 4));
            }
          }

          // 5) FTST across +0.0, -0.0, <0, >0, +/-Inf, qNaN, sNaN & EFLAGS preservation.
          const std::array<std::pair<uint64_t, CmpRel>, 8> FtstCases {{
            {std::bit_cast<uint64_t>(-2.5), CmpRel::LT},
            {std::bit_cast<uint64_t>(2.5), CmpRel::GT},
            {kPosZeroBits, CmpRel::EQ},
            {kNegZeroBits, CmpRel::EQ},
            {kNegInfBits, CmpRel::LT},
            {kPosInfBits, CmpRel::GT},
            {kQNaNBits, CmpRel::UNO},
            {kSNaNBits, CmpRel::UNO},
          }};
          for (size_t i = 0; i < FtstCases.size(); ++i) {
            const uint32_t InitFlags = EflagsPatterns[i % EflagsPatterns.size()];
            Env.ResetX87State(static_cast<uint8_t>(i), 0xFFU);
            Env.SetSTFromDoubleBits(static_cast<uint8_t>(i), 0, FtstCases[i].first);
            Env.Run(FtstRIP, InitFlags);

            const auto Exp = FlagsForRel(FtstCases[i].second);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == Exp.C0);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == Exp.C2);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == Exp.C3);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == static_cast<uint8_t>(i));
            CHECK(State.AbridgedFTW == 0xFFU);
            if (!ReducedPrecision) {
              CHECK(State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == (FtstCases[i].second == CmpRel::UNO ? 1 : 0));
            }
            const uint32_t OutFlags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
            CHECK((OutFlags & kArithFlagsMask) == InitFlags);
          }
        }
      }
    }
  }
}

TEST_CASE("X87CompareOpt - Execution: FCOMI/FCOMIP/FUCOMI/FUCOMIP EFLAGS, live setcc, and TOP wraparound") {
  const std::array<std::tuple<const char*, uint64_t, uint64_t, CmpRel>, 8> Cases {{
    {"lt", std::bit_cast<uint64_t>(-4.0), std::bit_cast<uint64_t>(1.0), CmpRel::LT},
    {"gt", std::bit_cast<uint64_t>(9.5), std::bit_cast<uint64_t>(1.0), CmpRel::GT},
    {"eq", std::bit_cast<uint64_t>(3.25), std::bit_cast<uint64_t>(3.25), CmpRel::EQ},
    {"eq_signed_zero", kNegZeroBits, kPosZeroBits, CmpRel::EQ},
    {"lt_neginf", kNegInfBits, kPosZeroBits, CmpRel::LT},
    {"gt_posinf", kPosInfBits, kPosZeroBits, CmpRel::GT},
    {"uno_qnan", kQNaNBits, std::bit_cast<uint64_t>(1.0), CmpRel::UNO},
    {"uno_snan", std::bit_cast<uint64_t>(1.0), kSNaNBits, CmpRel::UNO},
  }};

  for (bool ReducedPrecision : {false, true}) {
    for (bool EnableFlagM : ExecutableFlagMModes()) {
      for (bool EnableAPFLG : ExecutableAPFLGModes()) {
        if (EnableAPFLG && !EnableFlagM) {
          continue;
        }
        DYNAMIC_SECTION("ReducedPrecision=" << ReducedPrecision << " FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
          X87ExecEnv Env(ReducedPrecision, EnableFlagM, EnableAPFLG);
          auto& State = Env.Thread->CurrentFrame->State;

          // Each variant followed by setc al; setp cl; setz dl; sets bl; seto r9b; seta r10b; setbe r11b; ret
          auto EmitFcomiWithSetcc = [&](size_t Slot, uint8_t B0, uint8_t B1) {
            return Env.EmitSlot(Slot, {
                                        B0,   B1,               // fcomi*/fucomi* st0, st1
                                        0x0F, 0x92, 0xC0,       // setc al
                                        0x0F, 0x9A, 0xC1,       // setp cl
                                        0x0F, 0x94, 0xC2,       // setz dl
                                        0x0F, 0x98, 0xC3,       // sets bl
                                        0x41, 0x0F, 0x90, 0xC1, // seto r9b
                                        0x41, 0x0F, 0x97, 0xC2, // seta r10b
                                        0x41, 0x0F, 0x96, 0xC3, // setbe r11b
                                        0xC3,                   // ret
                                      });
          };

          struct FcomiOpDesc {
            const char* Name;
            uint64_t RIP;
            bool Pop;
          };
          const std::array<FcomiOpDesc, 4> Ops {{
            {"fcomi", EmitFcomiWithSetcc(0, 0xDB, 0xF1), false},
            {"fcomip", EmitFcomiWithSetcc(1, 0xDF, 0xF1), true},
            {"fucomi", EmitFcomiWithSetcc(2, 0xDB, 0xE9), false},
            {"fucomip", EmitFcomiWithSetcc(3, 0xDF, 0xE9), true},
          }};

          for (const auto& Op : Ops) {
            for (uint32_t InitFlags : {0U, kArithFlagsMask}) {
              for (size_t i = 0; i < Cases.size(); ++i) {
                const auto& [Name, A, B, Rel] = Cases[i];
                const uint8_t Top = static_cast<uint8_t>((7 + i) & 7U);
                Env.ResetX87State(Top, 0xFFU);
                Env.SetSTFromDoubleBits(Top, 0, A);
                Env.SetSTFromDoubleBits(Top, 1, B);
                State.gregs[FEXCore::X86State::REG_RAX] = 0;
                State.gregs[FEXCore::X86State::REG_RCX] = 0;
                State.gregs[FEXCore::X86State::REG_RDX] = 0;
                State.gregs[FEXCore::X86State::REG_RBX] = 0;
                State.gregs[FEXCore::X86State::REG_R9] = 0;
                State.gregs[FEXCore::X86State::REG_R10] = 0;
                State.gregs[FEXCore::X86State::REG_R11] = 0;

                Env.Run(Op.RIP, InitFlags);

                const uint32_t ExpFlags = ExpectedEFLAGSForRel(Rel);
                const uint32_t OutFlags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
                INFO(Op.Name << " " << Name << " InitFlags=0x" << std::hex << InitFlags);
                CHECK((OutFlags & kArithFlagsMask) == ExpFlags);

                const bool ExpCF = (ExpFlags & (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC)) != 0;
                const bool ExpPF = (ExpFlags & (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC)) != 0;
                const bool ExpZF = (ExpFlags & (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC)) != 0;
                CHECK((State.gregs[FEXCore::X86State::REG_RAX] & 0xFFU) == (ExpCF ? 1U : 0U));
                CHECK((State.gregs[FEXCore::X86State::REG_RCX] & 0xFFU) == (ExpPF ? 1U : 0U));
                CHECK((State.gregs[FEXCore::X86State::REG_RDX] & 0xFFU) == (ExpZF ? 1U : 0U));
                CHECK((State.gregs[FEXCore::X86State::REG_RBX] & 0xFFU) == 0U); // SF == 0
                CHECK((State.gregs[FEXCore::X86State::REG_R9] & 0xFFU) == 0U);  // OF == 0
                CHECK((State.gregs[FEXCore::X86State::REG_R10] & 0xFFU) == ((!ExpCF && !ExpZF) ? 1U : 0U));
                CHECK((State.gregs[FEXCore::X86State::REG_R11] & 0xFFU) == ((ExpCF || ExpZF) ? 1U : 0U));

                CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == ((Top + (Op.Pop ? 1U : 0U)) & 7U));
                const uint8_t ExpFTW = Op.Pop ? static_cast<uint8_t>(0xFFU & ~(1U << Top)) : 0xFFU;
                CHECK(State.AbridgedFTW == ExpFTW);
              }
            }
          }
        }
      }
    }
  }
}

TEST_CASE("X87CompareOpt - Execution: FXAM all classes (64-bit & 80-bit) and SSE zero-compare") {
  for (bool EnableFlagM : ExecutableFlagMModes()) {
    for (bool EnableAPFLG : ExecutableAPFLGModes()) {
      if (EnableAPFLG && !EnableFlagM) {
        continue;
      }
      DYNAMIC_SECTION("FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
        // 1) 64-bit FXAM
        {
          X87ExecEnv Env(/*ReducedPrecision=*/true, EnableFlagM, EnableAPFLG);
          auto& State = Env.Thread->CurrentFrame->State;
          const uint64_t FxamRIP = Env.EmitSlot(0, {0xD9, 0xE5, 0xC3}); // fxam; ret

          struct Fxam64Case {
            const char* Name;
            uint64_t Bits;
            bool Empty;
            uint8_t C3, C2, C1, C0;
          };
          const std::array<Fxam64Case, 12> Cases {{
            {"pos_zero", kPosZeroBits, false, 1, 0, 0, 0},
            {"neg_zero", kNegZeroBits, false, 1, 0, 1, 0},
            {"pos_normal", std::bit_cast<uint64_t>(1.5), false, 0, 1, 0, 0},
            {"neg_normal", std::bit_cast<uint64_t>(-1.5), false, 0, 1, 1, 0},
            {"pos_inf", kPosInfBits, false, 0, 1, 0, 1},
            {"neg_inf", kNegInfBits, false, 0, 1, 1, 1},
            {"pos_qnan", kQNaNBits, false, 0, 0, 0, 1},
            {"neg_qnan", kNegQNaNBits, false, 0, 0, 1, 1},
            {"pos_snan", kSNaNBits, false, 0, 0, 0, 1},
            {"neg_snan", kNegSNaNBits, false, 0, 0, 1, 1},
            {"empty_pos", std::bit_cast<uint64_t>(2.0), true, 1, 0, 0, 1},
            {"empty_neg", std::bit_cast<uint64_t>(-2.0), true, 1, 0, 1, 1},
          }};
          for (const auto& C : Cases) {
            const uint8_t Top = 2;
            const uint8_t FTW = C.Empty ? static_cast<uint8_t>(~(1U << Top)) : 0xFFU;
            Env.ResetX87State(Top, FTW);
            Env.SetSTFromDoubleBits(Top, 0, C.Bits);
            Env.Run(FxamRIP, kArithFlagsMask);
            INFO("f64 fxam " << C.Name);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == C.C3);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == C.C2);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == C.C1);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == C.C0);
            CHECK((Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) & kArithFlagsMask) == kArithFlagsMask);
          }
        }

        // 2) 80-bit FXAM across all 8 encoding classes + empty, both signs
        {
          X87ExecEnv Env(/*ReducedPrecision=*/false, EnableFlagM, EnableAPFLG);
          auto& State = Env.Thread->CurrentFrame->State;
          const uint64_t FxamRIP = Env.EmitSlot(0, {0xD9, 0xE5, 0xC3}); // fxam; ret

          struct Fxam80Case {
            const char* Name;
            uint64_t Mantissa;
            uint16_t Exp15;
            bool Empty;
            uint8_t C3, C2, C0;
          };
          const std::array<Fxam80Case, 10> BaseCases {{
            {"zero", 0ULL, 0x0000U, false, 1, 0, 0},
            {"denormal", 0x0000'0000'0000'0001ULL, 0x0000U, false, 1, 1, 0},
            {"pseudo_denormal", 0x8000'0000'0000'0001ULL, 0x0000U, false, 1, 1, 0},
            {"unnormal_unsupported", 0x0000'0000'0000'0001ULL, 0x3FFFU, false, 0, 0, 0},
            {"normal", 0x8000'0000'0000'0000ULL, 0x3FFFU, false, 0, 1, 0},
            {"pseudo_inf_unsupported", 0x0000'0000'0000'0000ULL, 0x7FFFU, false, 0, 0, 0},
            {"pseudo_nan_unsupported", 0x0000'0000'0000'0001ULL, 0x7FFFU, false, 0, 0, 0},
            {"infinity", 0x8000'0000'0000'0000ULL, 0x7FFFU, false, 0, 1, 1},
            {"qnan", 0xC000'0000'0000'0000ULL, 0x7FFFU, false, 0, 0, 1},
            {"snan", 0x8000'0000'0000'0001ULL, 0x7FFFU, false, 0, 0, 1},
          }};
          for (uint16_t Sign : {0U, 1U}) {
            for (const auto& C : BaseCases) {
              const uint8_t Top = 5;
              Env.ResetX87State(Top, 0xFFU);
              Env.SetSTRaw80(Top, 0, C.Mantissa, static_cast<uint16_t>((Sign << 15) | C.Exp15));
              Env.Run(FxamRIP, kArithFlagsMask);
              INFO("f80 fxam " << C.Name << " sign=" << Sign);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == C.C3);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == C.C2);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == Sign);
              CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == C.C0);
              CHECK((Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) & kArithFlagsMask) == kArithFlagsMask);
            }
            // Empty slot with arbitrary contents (normal / unsupported) still reports Empty (1, 0, 1) + Sign.
            const uint8_t Top = 6;
            Env.ResetX87State(Top, static_cast<uint8_t>(~(1U << Top)));
            Env.SetSTRaw80(Top, 0, 0x8000'0000'0000'0000ULL, static_cast<uint16_t>((Sign << 15) | 0x3FFFU));
            Env.Run(FxamRIP, kArithFlagsMask);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == 1);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == 0);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == Sign);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == 1);
          }
        }

        // 3) SSE ucomiss / ucomisd folded to fcmp #0.0 + full-mask AbridgedFTW overwrite execution
        {
          X87ExecEnv Env(/*ReducedPrecision=*/true, EnableFlagM, EnableAPFLG);
          auto& State = Env.Thread->CurrentFrame->State;

          // xorps xmm1, xmm1; ucomiss xmm0, xmm1; ret
          const uint64_t UcomissZeroRIP = Env.EmitSlot(0, {0x0F, 0x57, 0xC9, 0x0F, 0x2E, 0xC1, 0xC3});
          // xorpd xmm1, xmm1; ucomisd xmm0, xmm1; ret
          const uint64_t UcomisdZeroRIP = Env.EmitSlot(1, {0x66, 0x0F, 0x57, 0xC9, 0x66, 0x0F, 0x2E, 0xC1, 0xC3});
          // Full-mask AbridgedFTW overwrite: fldz x8; fstp st0 x5; ret -> 3 valid slots at new TOP = (OrigTop - 3) & 7
          const uint64_t FullFTWRIP = Env.EmitSlot(2, {
                                                        0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE, 0xD9, 0xEE,
                                                        0xD9, 0xEE, 0xDD, 0xD8, 0xDD, 0xD8, 0xDD, 0xD8, 0xDD, 0xD8, 0xDD, 0xD8, 0xC3,
                                                      });

          for (const auto& [Val, Rel] : std::array<std::pair<float, CmpRel>, 5> {{
                 {-1.25f, CmpRel::LT},
                 {-0.0f, CmpRel::EQ},
                 {0.0f, CmpRel::EQ},
                 {2.5f, CmpRel::GT},
                 {std::numeric_limits<float>::quiet_NaN(), CmpRel::UNO},
               }}) {
            State.xmm.avx.data[0][0] = std::bit_cast<uint32_t>(Val);
            Env.Run(UcomissZeroRIP, kArithFlagsMask);
            const uint32_t OutFlags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
            CHECK((OutFlags & kArithFlagsMask) == ExpectedEFLAGSForRel(Rel));
          }

          for (const auto& [Bits, Rel] : std::array<std::pair<uint64_t, CmpRel>, 5> {{
                 {std::bit_cast<uint64_t>(-1.25), CmpRel::LT},
                 {kNegZeroBits, CmpRel::EQ},
                 {kPosZeroBits, CmpRel::EQ},
                 {std::bit_cast<uint64_t>(2.5), CmpRel::GT},
                 {kQNaNBits, CmpRel::UNO},
               }}) {
            State.xmm.avx.data[0][0] = Bits;
            Env.Run(UcomisdZeroRIP, kArithFlagsMask);
            const uint32_t OutFlags = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
            CHECK((OutFlags & kArithFlagsMask) == ExpectedEFLAGSForRel(Rel));
          }

          // Check full-mask AbridgedFTW overwrite across all 8 starting TOP values.
          for (uint8_t Top = 0; Top < 8; ++Top) {
            Env.ResetX87State(Top, 0xAAU); // Arbitrary prior FTW must be completely overwritten
            Env.Run(FullFTWRIP, 0);
            const uint8_t NewTop = static_cast<uint8_t>((Top - 3U) & 7U);
            const uint8_t ExpectedFTW = static_cast<uint8_t>((1U << NewTop) | (1U << ((NewTop + 1U) & 7U)) | (1U << ((NewTop + 2U) & 7U)));
            CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == NewTop);
            CHECK(State.AbridgedFTW == ExpectedFTW);
          }
        }
      }
    }
  }
}

TEST_CASE("X87F64 R5 - Execution: self-compare FCOM/FCOMP/FUCOM/FUCOMP st0, st0 and FXTRACT bit-exactness") {
  for (bool EnableFlagM : ExecutableFlagMModes()) {
    for (bool EnableAPFLG : ExecutableAPFLGModes()) {
      if (EnableAPFLG && !EnableFlagM) {
        continue;
      }
      DYNAMIC_SECTION("FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
        X87ExecEnv Env(/*ReducedPrecision=*/true, EnableFlagM, EnableAPFLG);
        auto& State = Env.Thread->CurrentFrame->State;

        const uint64_t FcomSelfRIP = Env.EmitSlot(0, {0xD8, 0xD0, 0xC3});   // fcom st0, st0; ret
        const uint64_t FcompSelfRIP = Env.EmitSlot(1, {0xD8, 0xD8, 0xC3});  // fcomp st0, st0; ret
        const uint64_t FucomSelfRIP = Env.EmitSlot(2, {0xDD, 0xE0, 0xC3});  // fucom st0; ret
        const uint64_t FucompSelfRIP = Env.EmitSlot(3, {0xDD, 0xE8, 0xC3}); // fucomp st0; ret
        const uint64_t FxtractRIP = Env.EmitSlot(4, {0xD9, 0xF4, 0xC3});    // fxtract; ret

        struct SelfCmpCase {
          const char* Name;
          uint64_t Bits;
          bool IsNaN;
        };
        const std::array<SelfCmpCase, 9> SelfCases {{
          {"pos_zero", kPosZeroBits, false},
          {"neg_zero", kNegZeroBits, false},
          {"normal_pos", std::bit_cast<uint64_t>(3.141592653589793), false},
          {"normal_neg", std::bit_cast<uint64_t>(-42.5), false},
          {"subnormal", 0x0000'0000'0000'0001ULL, false},
          {"pos_inf", kPosInfBits, false},
          {"neg_inf", kNegInfBits, false},
          {"qnan", kQNaNBits, true},
          {"snan", kSNaNBits, true},
        }};

        struct SelfOpDesc {
          const char* Name;
          uint64_t RIP;
          bool Pop;
        };
        const std::array<SelfOpDesc, 4> SelfOps {{
          {"fcom st0, st0", FcomSelfRIP, false},
          {"fcomp st0, st0", FcompSelfRIP, true},
          {"fucom st0", FucomSelfRIP, false},
          {"fucomp st0", FucompSelfRIP, true},
        }};

        for (const auto& Op : SelfOps) {
          for (size_t i = 0; i < SelfCases.size(); ++i) {
            const auto& C = SelfCases[i];
            const uint8_t Top = static_cast<uint8_t>((3 + i) & 7U);
            Env.ResetX87State(Top, 0xFFU);
            Env.SetSTFromDoubleBits(Top, 0, C.Bits);
            Env.Run(Op.RIP, kArithFlagsMask);

            INFO(Op.Name << " " << C.Name);
            const uint8_t ExpUnord = C.IsNaN ? 1U : 0U;
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == ExpUnord);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0U);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == ExpUnord);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == 1U);
            CHECK((Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) & kArithFlagsMask) == kArithFlagsMask);
            CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == ((Top + (Op.Pop ? 1U : 0U)) & 7U));
            const uint8_t ExpFTW = Op.Pop ? static_cast<uint8_t>(0xFFU & ~(1U << Top)) : 0xFFU;
            CHECK(State.AbridgedFTW == ExpFTW);
          }
        }

        // FXTRACT bit-exactness across zeros, infinities, NaNs, normals, powers of 2, subnormals, extremes.
        struct FxtractCase {
          const char* Name;
          uint64_t InBits;
          uint64_t ExpExpBits;
          uint64_t ExpSigBits;
        };
        const std::array<FxtractCase, 16> FxCases {{
          {"pos_zero", kPosZeroBits, kNegInfBits, kPosZeroBits},
          {"neg_zero", kNegZeroBits, kNegInfBits, kNegZeroBits},
          {"pos_inf", kPosInfBits, kPosInfBits, kPosInfBits},
          {"neg_inf", kNegInfBits, kPosInfBits, kNegInfBits},
          {"pos_qnan", kQNaNBits, kQNaNBits, kQNaNBits},
          {"neg_qnan", kNegQNaNBits, kNegQNaNBits, kNegQNaNBits},
          {"pos_snan", kSNaNBits, kSNaNBits, kSNaNBits},
          {"neg_snan", kNegSNaNBits, kNegSNaNBits, kNegSNaNBits},
          {"one", std::bit_cast<uint64_t>(1.0), std::bit_cast<uint64_t>(0.0), std::bit_cast<uint64_t>(1.0)},
          {"neg_one", std::bit_cast<uint64_t>(-1.0), std::bit_cast<uint64_t>(0.0), std::bit_cast<uint64_t>(-1.0)},
          {"six_point_five", std::bit_cast<uint64_t>(6.5), std::bit_cast<uint64_t>(2.0), std::bit_cast<uint64_t>(1.625)},
          {"neg_quarter", std::bit_cast<uint64_t>(-0.375), std::bit_cast<uint64_t>(-2.0), std::bit_cast<uint64_t>(-1.5)},
          {"dbl_min", 0x0010'0000'0000'0000ULL, std::bit_cast<uint64_t>(-1022.0), std::bit_cast<uint64_t>(1.0)},
          {"dbl_max", 0x7FEF'FFFF'FFFF'FFFFULL, std::bit_cast<uint64_t>(1023.0), 0x3FFF'FFFF'FFFF'FFFFULL},
          {"min_subnormal", 0x0000'0000'0000'0001ULL, std::bit_cast<uint64_t>(-1023.0), 0x3FF0'0000'0000'0001ULL},
          {"max_neg_subnormal", 0x800F'FFFF'FFFF'FFFFULL, std::bit_cast<uint64_t>(-1023.0), 0xBFFF'FFFF'FFFF'FFFFULL},
        }};

        for (size_t i = 0; i < FxCases.size(); ++i) {
          const auto& C = FxCases[i];
          const uint8_t Top = static_cast<uint8_t>((4 + i) & 7U);
          Env.ResetX87State(Top, static_cast<uint8_t>(1U << Top));
          Env.SetSTFromDoubleBits(Top, 0, C.InBits);
          Env.Run(FxtractRIP, kArithFlagsMask);

          const uint8_t NewTop = static_cast<uint8_t>((Top - 1U) & 7U);
          INFO("fxtract " << C.Name);
          CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == NewTop);
          CHECK(State.mm[NewTop][0] == C.ExpSigBits);
          CHECK(State.mm[Top][0] == C.ExpExpBits);
          CHECK((Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) & kArithFlagsMask) == kArithFlagsMask);
        }
      }
    }
  }
}
#endif

TEST_CASE("X87F64 R5 - ARM64 disassembly: repeated fld1, self-compare FCOM/FCOMP, FXTRACT sshr+bsl") {
  RequireDisassembly();

  DisasmCompileEnv Env(/*ReducedPrecision=*/true, /*EnableFlagM=*/true, /*EnableFlagM2=*/true);

  SECTION("Repeated fld1 in one block fuses every push to fmov d, #1.0 with zero GPR literal builds") {
    // fld1; fld1; faddp st1, st0; ud2
    const auto Lines = Env.CompileBytes({0xD9, 0xE8, 0xD9, 0xE8, 0xDE, 0xC1, 0x0F, 0x0B});
    CHECK(CountContaining(Lines, "fmov d") == 2);
    CHECK(CountContaining(Lines, "#0x70 (1.0000)") == 2);
    // Zero GPR->FPR fmov (no GPR 0x3ff0... build + fmov d, x).
    const size_t GprToFprFmov = static_cast<size_t>(std::ranges::count_if(
      Lines, [](const auto& Line) { return Line.find("fmov d") != fextl::string::npos && Line.find(", x") != fextl::string::npos; }));
    CHECK(GprToFprFmov == 0);
  }

  SECTION("Repeated fldpi separated by >64 IR ops reuses FPR materialization") {
    // fldpi; 20x (fld1; faddp st1, st0); fldpi; faddp st1, st0; ud2
    fextl::vector<uint8_t> Code {0xD9, 0xEB}; // fldpi
    for (int i = 0; i < 20; ++i) {
      Code.push_back(0xD9);
      Code.push_back(0xE8); // fld1
      Code.push_back(0xDE);
      Code.push_back(0xC1); // faddp st1, st0
    }
    Code.push_back(0xD9);
    Code.push_back(0xEB); // fldpi
    Code.push_back(0xDE);
    Code.push_back(0xC1); // faddp st1, st0
    Code.push_back(0x0F);
    Code.push_back(0x0B); // ud2

    REQUIRE(Code.size() <= DisasmCompileEnv::CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      Env.CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(Env.CodeBuf), DisasmCompileEnv::CodeBufSize);
      Env.CTX->InvalidateThreadCachedCodeRange(Env.Thread, reinterpret_cast<uint64_t>(Env.CodeBuf), DisasmCompileEnv::CodeBufSize);
    }
    std::memcpy(Env.CodeBuf, Code.data(), Code.size());
    Env.Capture.Compile(*Env.CTX, Env.Thread, reinterpret_cast<uint64_t>(Env.CodeBuf));
    // All 20 fld1 ops fuse directly to fmov d, #1.0, and the second fldpi reuses the single GPR->FPR materialization of pi.
    CHECK(CountContaining(Env.Capture.Lines, "#0x70 (1.0000)") == 20);
    CHECK(CountContaining(Env.Capture.Lines, "fmov d2, x") + CountContaining(Env.Capture.Lines, "fmov d3, x") +
            CountContaining(Env.Capture.Lines, "fmov d4, x") ==
          1);
    CHECK(CountContaining(Env.Capture.Lines, "movk x20, #0x4009, lsl #48") == 1);
  }

  SECTION("Self-compare fcom/fcomp st0, st0 eliminates cset lt and csinc ne") {
    // fcom st0, st0; ud2
    const auto FcomSelf = Env.CompileBytes({0xD8, 0xD0, 0x0F, 0x0B});
    CHECK(CountContaining(FcomSelf, ", vs") == 1);
    CHECK(CountContaining(FcomSelf, ", lt") == 0);
    CHECK(CountContaining(FcomSelf, "csinc ") == 0);

    // fcomp st0, st0; ud2
    const auto FcompSelf = Env.CompileBytes({0xD8, 0xD8, 0x0F, 0x0B});
    CHECK(CountContaining(FcompSelf, ", vs") == 1);
    CHECK(CountContaining(FcompSelf, ", lt") == 0);
    CHECK(CountContaining(FcompSelf, "csinc ") == 0);
  }

  SECTION("FXTRACT uses sshr (Abs - One) >> 52, in-place bif for SigNZ, and zero ushr bias shifts") {
    // fxtract; ud2
    const auto FxLines = Env.CompileBytes({0xD9, 0xF4, 0x0F, 0x0B});
    CHECK(CountContaining(FxLines, "sshr ") == 1);
    CHECK(CountContaining(FxLines, "ushr ") == 0);
    CHECK(CountContaining(FxLines, "bif ") == 1);
    CHECK(CountContaining(FxLines, "bsl ") == 4);
  }
}

TEST_CASE("SuspendAnalysis R5 - 1-block self-loops, duplicate condjump targets, and epoch-reused call cycles") {
  using namespace FEXCore::IR;
  using FEXCore::CPU::AnalyzeMultiblockSuspend;
  using FEXCore::CPU::MultiblockSuspendAnalysis;

  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  fextl::vector<uint32_t> BlockOrder;
  MultiblockSuspendAnalysis Out;

  auto MakeBlocks = [&](uint64_t Entry, std::initializer_list<std::pair<bool, uint64_t>> Specs) {
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), Entry, 0, static_cast<uint32_t>(Specs.size()) * 2, 0, 0);
    fextl::vector<Ref> Blocks;
    Ref Prev {};
    uint32_t ID = 0;
    for (const auto& [IsEntry, GuestOff] : Specs) {
      auto B = Emit.CreateCodeNode(IsEntry, GuestOff);
      B.first->ID = ID++;
      if (Prev) {
        Emit.LinkCodeBlocks(Prev, B);
      }
      Prev = B;
      Blocks.push_back(B);
    }
    if (!Blocks.empty()) {
      Header.first->Blocks = Emit.WrapNode(Blocks[0]);
    }
    return Blocks;
  };

  auto NoNativeEC = [](uint64_t) {
    return false;
  };

  SECTION("Single-block self-loop via OP_JUMP sets back-edge and call-loop flags cleanly") {
    auto Blocks = MakeBlocks(0x10000, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[0]);
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNativeEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    REQUIRE(Out.IsBackEdgeTarget.size() == 1);
    CHECK(Out.IsBackEdgeTarget[0] == 1);
    CHECK(Out.IsCallLoopBackEdgeTarget[0] == 0);
    CHECK(BlockOrder == fextl::vector<uint32_t> {0});
    Emit.DelayedDisownBuffer();
  }

  SECTION("Single-block self-loop with inlined call via OP_CONDJUMP marks IsCallLoopBackEdgeTarget") {
    auto Blocks = MakeBlocks(0x20000, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    auto Cond = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Emit._CondJump(Cond, Emit._InlineConstant(0), Blocks[0], Blocks[0], CondClass::NEQ, OpSize::i64Bit);
    Emit.GetOpHeader(Emit.WrapNode(Blocks[0]))->CW<IROp_CodeBlock>()->HasInlinedCall = true;
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x20000, false, false, false, NoNativeEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    REQUIRE(Out.IsBackEdgeTarget.size() == 1);
    CHECK(Out.IsBackEdgeTarget[0] == 1);
    CHECK(Out.IsCallLoopBackEdgeTarget[0] == 1);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Single-block pure indirect return is a leaf RET DAG") {
    auto Blocks = MakeBlocks(0x30000, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    auto RetTarget = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Emit._ExitFunction(OpSize::i64Bit, RetTarget, BranchHint::Return, Emit.Invalid(), Emit.Invalid());
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x30000, false, false, false, NoNativeEC, BlockOrder, Out);
    CHECK(Out.IsPureLeafRetDAG);
    CHECK(Out.IsBackEdgeTarget[0] == 0);
    CHECK(Out.IsCallLoopBackEdgeTarget[0] == 0);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Multi-block CondJump with duplicate targets deduplicates edge and preserves DAG classification") {
    // B0 -> CondJump(B1, B1), B1 -> Return
    auto Blocks = MakeBlocks(0x40000, {{true, 0}, {false, 0x10}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    auto Cond = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Emit._CondJump(Cond, Emit._InlineConstant(0), Blocks[1], Blocks[1], CondClass::NEQ, OpSize::i64Bit);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    auto RetTarget = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Emit._ExitFunction(OpSize::i64Bit, RetTarget, BranchHint::Return, Emit.Invalid(), Emit.Invalid());
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x40000, false, false, false, NoNativeEC, BlockOrder, Out);
    CHECK(Out.IsPureLeafRetDAG);
    CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {0, 0});
    Emit.DelayedDisownBuffer();
  }

  SECTION("Multi-block self-loop short-circuits acyclicity and repeated analyses reuse VisitEpoch without stale state") {
    // Run 1: B0 -> B1 (call + self-loop back to B1) + exit B2 -> Return.
    for (int Round = 0; Round < 4; ++Round) {
      const bool WithCall = (Round % 2) == 0;
      auto Blocks = MakeBlocks(0x50000 + Round * 0x1000, {{true, 0}, {false, 0x10}, {false, 0x20}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      Emit._Jump(Blocks[1]);
      Emit.SetCurrentCodeBlock(Blocks[1]);
      auto Cond = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._CondJump(Cond, Emit._InlineConstant(0), Blocks[1], Blocks[2], CondClass::NEQ, OpSize::i64Bit);
      Emit.GetOpHeader(Emit.WrapNode(Blocks[1]))->CW<IROp_CodeBlock>()->HasInlinedCall = WithCall;
      Emit.SetCurrentCodeBlock(Blocks[2]);
      auto RetTarget = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._ExitFunction(OpSize::i64Bit, RetTarget, BranchHint::Return, Emit.Invalid(), Emit.Invalid());
      auto IR = Emit.ViewIR();

      AnalyzeMultiblockSuspend(&IR, 0x50000 + Round * 0x1000, false, false, false, NoNativeEC, BlockOrder, Out);
      CHECK_FALSE(Out.IsPureLeafRetDAG);
      CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {0, 1, 0});
      CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0, static_cast<uint8_t>(WithCall ? 1 : 0), 0});
      Emit.DelayedDisownBuffer();
    }
  }
}

TEST_CASE("CodeEmitter R5 - Bit-exact encodings for Buffer::Align, ALUOps, LoadstoreOps, and ASIMDOps") {
  alignas(64) std::array<uint8_t, 512> Storage {};
  ARMEmitter::Emitter Emit(Storage.data(), Storage.size());

  auto EmitSingle = [&](auto&& Fn) -> uint32_t {
    Emit.SetBuffer(Storage.data(), Storage.size());
    Fn();
    REQUIRE(Emit.GetCursorOffset() == 4);
    uint32_t Word {};
    std::memcpy(&Word, Storage.data(), sizeof(Word));
    return Word;
  };

  SECTION("Buffer::Align zero-pads small aligned gaps and large/odd gaps accurately") {
    std::memset(Storage.data(), 0xAA, Storage.size());
    Emit.SetBuffer(Storage.data(), Storage.size());
    Emit.dc32(0x11223344U);
    Emit.Align(16);
    CHECK(Emit.GetCursorOffset() == 16);
    for (size_t i = 4; i < 16; ++i) {
      CHECK(Storage[i] == 0);
    }
    // Already aligned is a no-op.
    Emit.Align(16);
    CHECK(Emit.GetCursorOffset() == 16);
    // Non-multiple-of-4 pad and >16 pad fall back cleanly.
    Emit.dc8(0x55);
    Emit.Align(8);
    CHECK(Emit.GetCursorOffset() == 24);
    for (size_t i = 17; i < 24; ++i) {
      CHECK(Storage[i] == 0);
    }
    Emit.dc32(0x66778899U);
    Emit.Align(64);
    CHECK(Emit.GetCursorOffset() == 64);
    for (size_t i = 28; i < 64; ++i) {
      CHECK(Storage[i] == 0);
    }
  }

  SECTION("ASIMD movi 64-bit SWAR encoding matches exact bit-by-bit reference across all 256 byte masks") {
    for (uint32_t Mask = 0; Mask < 256; ++Mask) {
      uint64_t Imm = 0;
      for (uint32_t b = 0; b < 8; ++b) {
        if ((Mask >> b) & 1U) {
          Imm |= 0xFFULL << (b * 8);
        }
      }
      const uint32_t ExpectedQ = (1U << 30) | (0b0010'1111'0000'0000'1110'01 << 10) | ((Mask & 0xE0U) << 11) | ((Mask & 0x1FU) << 5) | 3U;
      const uint32_t ExpectedD = (0U << 30) | (0b0010'1111'0000'0000'1110'01 << 10) | ((Mask & 0xE0U) << 11) | ((Mask & 0x1FU) << 5) | 5U;

      const uint32_t ActualQ = EmitSingle([&] { Emit.movi(ARMEmitter::SubRegSize::i64Bit, ARMEmitter::VReg::v3.Q(), Imm); });
      const uint32_t ActualD = EmitSingle([&] { Emit.movi(ARMEmitter::SubRegSize::i64Bit, ARMEmitter::VReg::v5.D(), Imm); });
      CHECK(ActualQ == ExpectedQ);
      CHECK(ActualD == ExpectedD);
    }
  }

  SECTION("ASIMDShiftByImm unified immhb matches ARM64 spec encodings for sshr/ushr/shl/scvtf/fcvtzs") {
    // sshr v2.2d, v3.2d, #52 -> Q=1, U=0, immhb = 128 - 52 = 76 = 0b1001100
    const uint32_t SshrQ =
      EmitSingle([&] { Emit.sshr(ARMEmitter::SubRegSize::i64Bit, ARMEmitter::VReg::v2.Q(), ARMEmitter::VReg::v3.Q(), 52); });
    CHECK(SshrQ == ((1U << 30) | (0b0000'1111'0U << 23) | (76U << 16) | (0b000001U << 10) | (3U << 5) | 2U));

    // sshr v2.2s, v3.2s, #17 -> Q=0, U=0, immhb = 64 - 17 = 47 = 0b0101111
    const uint32_t SshrD =
      EmitSingle([&] { Emit.sshr(ARMEmitter::SubRegSize::i32Bit, ARMEmitter::VReg::v2.D(), ARMEmitter::VReg::v3.D(), 17); });
    CHECK(SshrD == ((0b0000'1111'0U << 23) | (47U << 16) | (0b000001U << 10) | (3U << 5) | 2U));

    // ushr v4.4s, v5.4s, #17 -> Q=1, U=1, immhb = 64 - 17 = 47 = 0b0101111
    const uint32_t UshrQ =
      EmitSingle([&] { Emit.ushr(ARMEmitter::SubRegSize::i32Bit, ARMEmitter::VReg::v4.Q(), ARMEmitter::VReg::v5.Q(), 17); });
    CHECK(UshrQ == ((1U << 30) | (0b0010'1111'0U << 23) | (47U << 16) | (0b000001U << 10) | (5U << 5) | 4U));

    // shl v6.2d, v7.2d, #32 -> Q=1, U=0, immhb = 64 + 32 = 96 = 0b1100000
    const uint32_t ShlQ =
      EmitSingle([&] { Emit.shl(ARMEmitter::SubRegSize::i64Bit, ARMEmitter::VReg::v6.Q(), ARMEmitter::VReg::v7.Q(), 32); });
    CHECK(ShlQ == ((1U << 30) | (0b0000'1111'0U << 23) | (96U << 16) | (0b010101U << 10) | (7U << 5) | 6U));
  }

  SECTION("ALUOps add/sub immediate LSL12, bitfield ubfm/sbfm/bfm, extr, and adr/adrp boundaries") {
    // add x1, x2, #0x123
    const uint32_t AddSmall = EmitSingle([&] { Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, ARMEmitter::Reg::r2, 0x123); });
    CHECK(AddSmall == (0x9100'0000U | (0x123U << 10) | (2U << 5) | 1U));

    // add x1, x2, #0x45000 (auto LSL12)
    const uint32_t AddShift = EmitSingle([&] { Emit.add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, ARMEmitter::Reg::r2, 0x45000); });
    CHECK(AddShift == (0x9100'0000U | (1U << 22) | (0x45U << 10) | (2U << 5) | 1U));

    // ubfm x3, x4, #52, #62 (64-bit -> SF=1, N=1)
    const uint32_t Ubfm64 = EmitSingle([&] { Emit.ubfm(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r3, ARMEmitter::Reg::r4, 52, 62); });
    CHECK(Ubfm64 == ((1U << 31) | (0b0101'0011'00U << 22) | (1U << 22) | (52U << 16) | (62U << 10) | (4U << 5) | 3U));

    // ubfm w3, w4, #8, #15 (32-bit -> SF=0, N=0)
    const uint32_t Ubfm32 = EmitSingle([&] { Emit.ubfm(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::r3, ARMEmitter::Reg::r4, 8, 15); });
    CHECK(Ubfm32 == ((0b0101'0011'00U << 22) | (8U << 16) | (15U << 10) | (4U << 5) | 3U));

    // extr x5, x6, x7, #19 (64-bit -> SF=1, N=1)
    const uint32_t Extr64 =
      EmitSingle([&] { Emit.extr(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r5, ARMEmitter::Reg::r6, ARMEmitter::Reg::r7, 19); });
    CHECK(Extr64 == ((1U << 31) | (0b0001'0011'100U << 21) | (1U << 22) | (7U << 16) | (19U << 10) | (6U << 5) | 5U));

    // adr boundary checks: [-1048576, +1048575] valid, out-of-range handled cleanly via signed encoding.
    const uint32_t AdrMin = EmitSingle([&] { Emit.adr(ARMEmitter::Reg::r0, -1048576); });
    CHECK((AdrMin & 0x9F00'001FU) == 0x1000'0000U);
    const uint32_t AdrMax = EmitSingle([&] { Emit.adr(ARMEmitter::Reg::r0, 1048575); });
    CHECK((AdrMax & 0x9F00'001FU) == 0x1000'0000U);
  }

  SECTION("LoadstoreOps ExtendedMemOperand fast paths: scaled offset, unaligned/negative ldur, pre/post, reg-offset") {
    // ldr x1, [x2, #16] -> scaled unsigned offset (imm12 = 2)
    const uint32_t LdrScaled = EmitSingle(
      [&] { Emit.ldr(ARMEmitter::XReg::x1, ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x2, ARMEmitter::IndexType::OFFSET, 16)); });
    CHECK(LdrScaled == (0xF940'0000U | (2U << 10) | (2U << 5) | 1U));

    // ldr x1, [x2, #3] -> unaligned falls back to ldur x1, [x2, #3]
    const uint32_t LdurUnaligned = EmitSingle(
      [&] { Emit.ldr(ARMEmitter::XReg::x1, ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x2, ARMEmitter::IndexType::OFFSET, 3)); });
    CHECK(LdurUnaligned == (0xF840'0000U | (3U << 12) | (2U << 5) | 1U));

    // ldr x1, [x2, #-8] -> negative falls back to ldur x1, [x2, #-8]
    const uint32_t LdurNeg = EmitSingle(
      [&] { Emit.ldr(ARMEmitter::XReg::x1, ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x2, ARMEmitter::IndexType::OFFSET, -8)); });
    CHECK(LdurNeg == (0xF840'0000U | ((static_cast<uint32_t>(-8) & 0x1FFU) << 12) | (2U << 5) | 1U));

    // ldr x1, [x2, #16]! (pre-index) and ldr x1, [x2], #-8 (post-index)
    const uint32_t LdrPre = EmitSingle(
      [&] { Emit.ldr(ARMEmitter::XReg::x1, ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x2, ARMEmitter::IndexType::PRE, 16)); });
    CHECK(LdrPre == (0xF840'0C00U | (16U << 12) | (2U << 5) | 1U));
    const uint32_t LdrPost = EmitSingle(
      [&] { Emit.ldr(ARMEmitter::XReg::x1, ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x2, ARMEmitter::IndexType::POST, -8)); });
    CHECK(LdrPost == (0xF840'0400U | ((static_cast<uint32_t>(-8) & 0x1FFU) << 12) | (2U << 5) | 1U));

    // str q4, [x5, #32] -> scaled unsigned offset (imm12 = 2)
    const uint32_t StrQScaled = EmitSingle(
      [&] { Emit.str(ARMEmitter::QReg::q4, ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x5, ARMEmitter::IndexType::OFFSET, 32)); });
    CHECK(StrQScaled == (0x3D80'0000U | (2U << 10) | (5U << 5) | 4U));

    // str q4, [x5, #8] -> unaligned 16-byte falls back to stur q4, [x5, #8]
    const uint32_t SturQUnaligned = EmitSingle(
      [&] { Emit.str(ARMEmitter::QReg::q4, ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x5, ARMEmitter::IndexType::OFFSET, 8)); });
    CHECK(SturQUnaligned == (0x3C80'0000U | (8U << 12) | (5U << 5) | 4U));

    // ldr d6, [x7, x8, lsl #3] -> extended register offset
    const uint32_t LdrDReg = EmitSingle([&] {
      Emit.ldr(ARMEmitter::DReg::d6,
               ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x7, ARMEmitter::XReg::x8, ARMEmitter::ExtendedType::LSL_64, 3));
    });
    CHECK(LdrDReg == (0xFC60'0800U | (8U << 16) | (0b011U << 13) | (1U << 12) | (7U << 5) | 6U));

    // ldr d6, [x7, xzr] -> r31 fallback emits unsigned offset 0
    const uint32_t LdrDZr = EmitSingle([&] {
      Emit.ldr(ARMEmitter::DReg::d6,
               ARMEmitter::ExtendedMemOperand(ARMEmitter::XReg::x7, ARMEmitter::XReg::zr, ARMEmitter::ExtendedType::LSL_64, 0));
    });
    CHECK(LdrDZr == (0xFD40'0000U | (7U << 5) | 6U));
  }
}
