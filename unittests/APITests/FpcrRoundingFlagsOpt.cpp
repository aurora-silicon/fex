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
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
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

constexpr uint64_t FLAG_CF = 1ULL << 0;
constexpr uint64_t FLAG_PF = 1ULL << 2;
constexpr uint64_t FLAG_AF = 1ULL << 4;
constexpr uint64_t FLAG_ZF = 1ULL << 6;
constexpr uint64_t FLAG_SF = 1ULL << 7;
constexpr uint64_t FLAG_OF = 1ULL << 11;
constexpr uint64_t FLAG_ALL6 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

struct EnvOptions {
  bool SupportsFlagM = true;
  bool SupportsAPFLG = false;
  bool SupportsAFP = false;
  bool LazyAFP = false;
  bool SupportsAVX = true;
  bool X87ReducedPrecision = false;
  bool CaptureDisasm = false;
  bool DisableVixlIndirectCalls = false;
  bool IsInstCountCI = false;
};

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  size_t PageSize {};
  size_t TotalMemSize {};

  explicit JITEnv(const EnvOptions& Opts) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    TotalMemSize = PageSize * 3;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, Opts.X87ReducedPrecision ? "1" : "0");
    if (Opts.CaptureDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    const bool DisableIndirect = Opts.DisableVixlIndirectCalls || Opts.CaptureDisasm;
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, DisableIndirect ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = Opts.IsInstCountCI;
    HostFeatures.SupportsFlagM = Opts.SupportsFlagM;
#ifdef VIXL_SIMULATOR
    HostFeatures.SupportsFlagM2 = Opts.SupportsFlagM;
#else
    HostFeatures.SupportsFlagM2 = Opts.CaptureDisasm ? Opts.SupportsFlagM : (Opts.SupportsFlagM && HostFeatures.SupportsFlagM2);
#endif
    HostFeatures.SupportsAPFLG = Opts.SupportsAPFLG;
    HostFeatures.SupportsAFP = Opts.SupportsAFP;
    HostFeatures.SupportsRPRES = Opts.SupportsAFP;
    HostFeatures.ProcessFeatures.SupportsAVX = Opts.SupportsAVX;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.LazyAFP = Opts.LazyAFP;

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
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 2);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    if (Opts.CaptureDisasm) {
      Capture.emplace();
    }
  }

  ~JITEnv() {
    Capture.reset();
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

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }
  uint8_t* StackBuf() const {
    return Mem + PageSize;
  }
  uint8_t* StackTop() const {
    return StackBuf() + PageSize / 2;
  }
  uint64_t StopRIP() const {
    return reinterpret_cast<uint64_t>(StackBuf() + PageSize - 16);
  }
  uint8_t* DataPage() const {
    return Mem + PageSize * 2;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes, uint64_t* OutHostPC = nullptr) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    fextl::vector<fextl::string> Lines;
    if (Capture) {
      Capture->Compile(*CTX, Thread, CodeRIP());
      Lines = Capture->Lines;
    } else {
      CTX->CompileRIPCount(Thread, CodeRIP(), 0);
    }
    const uint64_t HostPC = Thread->LookupCache->FindBlock(Thread, CodeRIP());
    REQUIRE(HostPC != 0);
    if (OutHostPC) {
      *OutHostPC = HostPC;
    }
    return Lines;
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  void RunLoadedGuest() {
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP();
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes) {
    LoadCode(Bytes);
    RunLoadedGuest();
  }
};

std::string AFPActiveOffsetToken() {
  const auto Str = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  return std::string(Str.data(), Str.size());
}

#ifdef VIXL_SIMULATOR
// Simulator subclass that intercepts mrs/msr FPCR to execute real ARM64 cold-stub fast/slow paths
// (compiled with DisableVixlIndirectCalls=1) and observe exact FPCR state and write counts.
class FpcrTrackingSimulator final : public vixl::aarch64::Simulator {
public:
  explicit FpcrTrackingSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    DisableGCSCheck();
  }

  uint64_t SimulatedFPCR {};
  uint64_t FpcrReads {};
  uint64_t FpcrWrites {};
  bool SawFcvtn {};
  uint64_t ObservedFPCRAtFcvtn {};
  bool ExitedViaIndirectBranch {};
  uint64_t ExecutedInsns {};

  void Reset(uint64_t InitialFPCR) {
    SimulatedFPCR = InitialFPCR;
    FpcrReads = 0;
    FpcrWrites = 0;
    SawFcvtn = false;
    ObservedFPCRAtFcvtn = 0;
    ExitedViaIndirectBranch = false;
    ExecutedInsns = 0;
  }

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    const uint32_t Bits = instr->GetInstructionBits();
    ++ExecutedInsns;

    // Intercept mrs xRt, fpcr (0xD53B4400 | Rt)
    if ((Bits & 0xFFFFFFE0U) == 0xD53B4400U) {
      WriteXRegister(Bits & 0x1FU, SimulatedFPCR);
      ++FpcrReads;
      return;
    }
    // Intercept msr fpcr, xRt (0xD51B4400 | Rt)
    if ((Bits & 0xFFFFFFE0U) == 0xD51B4400U) {
      SimulatedFPCR = ReadXRegister(Bits & 0x1FU);
      ++FpcrWrites;
      return;
    }
    // Observe FCVTN / FCVTN2 (0x0E216800 / 0x4E216800: bits [31,29:10] == 0x0E216800)
    if ((Bits & 0xBFFFFC00U) == 0x0E216800U) {
      SawFcvtn = true;
      ObservedFPCRAtFcvtn = SimulatedFPCR;
    }
    // Stop cleanly at block-exit indirect branch (br xRn: 0xD61F0000 | Rn<<5).
    if ((Bits & 0xFFFFFC1FU) == 0xD61F0000U) {
      ExitedViaIndirectBranch = true;
      WritePc(vixl::aarch64::Simulator::kEndOfSimAddress);
      return;
    }

    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};

void RunCompiledBlockInFpcrSim(JITEnv& Env, uint64_t HostPC, FpcrTrackingSimulator& Sim, uint64_t InitialFPCR, uint32_t InitialNZCV4,
                               uint64_t GuestRDI = 0) {
  auto* Frame = Env.Thread->CurrentFrame;
  Sim.Reset(InitialFPCR);
  Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(Frame));
  // x8 = guest RSP (SRA), x11 = guest RDI (SRA).
  Sim.WriteXRegister(8, reinterpret_cast<uint64_t>(Env.StackTop()));
  Sim.WriteXRegister(11, GuestRDI);
  Sim.WriteXRegister(4, 0);
  Sim.WriteXRegister(5, 0);
  Sim.WriteXRegister(6, 0);
  Sim.WriteXRegister(7, 0);
  Sim.WriteXRegister(26, 0);
  Sim.WriteXRegister(27, 0);
  Sim.ReadNzcv().SetN((InitialNZCV4 >> 3) & 1U);
  Sim.ReadNzcv().SetZ((InitialNZCV4 >> 2) & 1U);
  Sim.ReadNzcv().SetC((InitialNZCV4 >> 1) & 1U);
  Sim.ReadNzcv().SetV((InitialNZCV4 >> 0) & 1U);
  Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(HostPC));
  REQUIRE(Sim.ExitedViaIndirectBranch);
}

uint32_t ReadSimNZCV4(FpcrTrackingSimulator& Sim) {
  return (static_cast<uint32_t>(Sim.ReadNzcv().GetN()) << 3) | (static_cast<uint32_t>(Sim.ReadNzcv().GetZ()) << 2) |
         (static_cast<uint32_t>(Sim.ReadNzcv().GetC()) << 1) | (static_cast<uint32_t>(Sim.ReadNzcv().GetV()) << 0);
}
#endif // VIXL_SIMULATOR

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
bool CalcParity(uint8_t Val) {
  return (__builtin_popcount(Val) & 1) == 0;
}

struct AluRefResult {
  uint64_t Res;
  uint64_t Flags;
};

AluRefResult RefAdc(uint64_t A, uint64_t B, bool CF, unsigned Bits) {
  const uint64_t Mask = (1ULL << Bits) - 1ULL;
  const uint64_t UA = A & Mask;
  const uint64_t UB = B & Mask;
  const uint64_t Full = UA + UB + (CF ? 1ULL : 0ULL);
  const uint64_t Res = Full & Mask;
  uint64_t F = 0;
  if ((Full >> Bits) & 1ULL) {
    F |= FLAG_CF;
  }
  if (CalcParity(static_cast<uint8_t>(Res))) {
    F |= FLAG_PF;
  }
  if (((UA ^ UB ^ Res) >> 4) & 1ULL) {
    F |= FLAG_AF;
  }
  if (Res == 0) {
    F |= FLAG_ZF;
  }
  if ((Res >> (Bits - 1)) & 1ULL) {
    F |= FLAG_SF;
  }
  if ((((~(UA ^ UB)) & (UA ^ Res)) >> (Bits - 1)) & 1ULL) {
    F |= FLAG_OF;
  }
  return {Res, F};
}

AluRefResult RefSbb(uint64_t A, uint64_t B, bool CF, unsigned Bits) {
  const uint64_t Mask = (1ULL << Bits) - 1ULL;
  const uint64_t UA = A & Mask;
  const uint64_t UB = B & Mask;
  const uint64_t Subtrahend = UB + (CF ? 1ULL : 0ULL);
  const uint64_t Res = (UA - Subtrahend) & Mask;
  uint64_t F = 0;
  if (UA < Subtrahend) {
    F |= FLAG_CF;
  }
  if (CalcParity(static_cast<uint8_t>(Res))) {
    F |= FLAG_PF;
  }
  if (((UA ^ UB ^ Res) >> 4) & 1ULL) {
    F |= FLAG_AF;
  }
  if (Res == 0) {
    F |= FLAG_ZF;
  }
  if ((Res >> (Bits - 1)) & 1ULL) {
    F |= FLAG_SF;
  }
  if ((((UA ^ UB) & (UA ^ Res)) >> (Bits - 1)) & 1ULL) {
    F |= FLAG_OF;
  }
  return {Res, F};
}

void AppendPushfqPopR8Ret(fextl::vector<uint8_t>& Code) {
  // pushfq; pop r8; ret
  Code.push_back(0x9C);
  Code.push_back(0x41);
  Code.push_back(0x58);
  Code.push_back(0xC3);
}

void AppendLoadInputCF(fextl::vector<uint8_t>& Code) {
  // r9b holds input CF (0 or 1): btr r9, 0 / bt r9, 0 -> `49 0f ba e1 00` (bt r9, 0) sets CF = r9[0].
  Code.push_back(0x49);
  Code.push_back(0x0F);
  Code.push_back(0xBA);
  Code.push_back(0xE1);
  Code.push_back(0x00);
}
#endif // defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

} // namespace

// ============================================================================
// 1. Disassembly & Codegen Verification
// ============================================================================

TEST_CASE("FpcrRoundingFlagsOpt - Push/PopRoundingMode zero-msr cold stubs for all rounding modes", "[FpcrRoundingFlagsOpt]") {
  RequireDisassembly();

  JITEnv Env({
    .SupportsFlagM = true,
    .SupportsAPFLG = false,
    .SupportsAFP = false,
    .LazyAFP = false,
    .SupportsAVX = true,
    .CaptureDisasm = true,
    .DisableVixlIndirectCalls = true,
    .IsInstCountCI = true,
  });

  SECTION("vcvtps2ph 128-bit and 256-bit modes 0..2 keep msr fpcr strictly in cold stubs and mode 3 stays inline") {
    for (uint8_t Imm : {0U, 1U, 2U}) {
      CAPTURE(Imm);
      // vcvtps2ph xmm0, xmm1, Imm; ud2
      const auto Lines128 = Env.CompileBytes({0xC4, 0xE3, 0x79, 0x1D, 0xC8, Imm, 0x0F, 0x0B});
      const auto FcvtnIdx = FindFirstContaining(Lines128, "fcvtn ");
      const auto PopIdx = FindFirstContaining(Lines128, Imm == 0U ? "cbnz x" : "tbnz x");
      const auto FirstMsrIdx = FindFirstContaining(Lines128, "msr fpcr,");
      REQUIRE(FcvtnIdx.has_value());
      REQUIRE(PopIdx.has_value());
      REQUIRE(FirstMsrIdx.has_value());
      // Hot path before Pop must have ZERO msr fpcr; both Push and Pop msr live in cold stubs after Pop.
      CHECK(*FcvtnIdx < *FirstMsrIdx);
      CHECK(*PopIdx < *FirstMsrIdx);
      CHECK(CountContaining(Lines128, "msr fpcr,") == 2);
      if (Imm == 0U) {
        CHECK(CountContaining(Lines128, "cbnz x") >= 2);
      } else {
        CHECK(*FcvtnIdx < *PopIdx);
        CHECK(CountContaining(Lines128, "#63,") >= 1);
      }

      // vcvtps2ph xmm0, ymm1, Imm; ud2
      const auto Lines256 = Env.CompileBytes({0xC4, 0xE3, 0x7D, 0x1D, 0xC8, Imm, 0x0F, 0x0B});
      const auto Fcvtn2Idx = FindFirstContaining(Lines256, "fcvtn2 ");
      const auto FirstMsr256 = FindFirstContaining(Lines256, "msr fpcr,");
      REQUIRE(Fcvtn2Idx.has_value());
      REQUIRE(FirstMsr256.has_value());
      CHECK(*Fcvtn2Idx < *FirstMsr256);
      CHECK(CountContaining(Lines256, "msr fpcr,") == 2);
    }

    // Mode 3 (RZ / truncate) stays inline to avoid 4 taken cold-stub branches under default RN MXCSR.
    const auto LinesRz = Env.CompileBytes({0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x03, 0x0F, 0x0B});
    const auto FirstMsrRz = FindFirstContaining(LinesRz, "msr fpcr,");
    const auto FcvtnRz = FindFirstContaining(LinesRz, "fcvtn ");
    REQUIRE((FirstMsrRz && FcvtnRz));
    CHECK(*FirstMsrRz < *FcvtnRz);
    CHECK(CountContaining(LinesRz, "msr fpcr,") == 2);
  }

  SECTION("vcvtps2ph imm8=4 (MXCSR mode) emits zero mrs/msr fpcr") {
    const auto Lines = Env.CompileBytes({0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x04, 0x0F, 0x0B});
    CHECK(CountContaining(Lines, "mrs ") == 0);
    CHECK(CountContaining(Lines, "msr fpcr,") == 0);
    CHECK(CountContaining(Lines, "fcvtn ") == 1);
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - LazyAFP hoists single guard across vcvtps2ph loop", "[FpcrRoundingFlagsOpt]") {
  RequireDisassembly();

  JITEnv Env({
    .SupportsFlagM = true,
    .SupportsAPFLG = false,
    .SupportsAFP = true,
    .LazyAFP = true,
    .SupportsAVX = true,
    .CaptureDisasm = true,
    .DisableVixlIndirectCalls = true,
    .IsInstCountCI = true,
  });

  const auto LoadGuard = std::string("ldrb w0, ") + AFPActiveOffsetToken();

  for (uint8_t Imm : {0U, 3U}) {
    CAPTURE(Imm);
    // Loop:
    //   0: vcvtps2ph xmm0, xmm1, Imm  (6 bytes)
    //   6: addss xmm2, xmm3           (4 bytes)
    //  10: dec ecx                    (2 bytes)
    //  12: jnz -14 (back to 0)        (2 bytes)
    //  14: ud2                        (2 bytes)
    const auto Lines = Env.CompileBytes({
      0xC4,
      0xE3,
      0x79,
      0x1D,
      0xC8,
      Imm, // vcvtps2ph xmm0, xmm1, Imm
      0xF3,
      0x0F,
      0x58,
      0xD3, // addss xmm2, xmm3
      0xFF,
      0xC9, // dec ecx
      0x75,
      0xF2, // jnz -14
      0x0F,
      0x0B, // ud2
    });
    // Because OP_POPROUNDINGMODE is Effect::None, LazyAFP keeps AFP ensured after vcvtps2ph
    // and emits only ONE AFPActive check for the entire loop (zero extra checks before addss).
    CHECK(CountContaining(Lines, LoadGuard) == 1);
    const auto LoadIdx = FindFirstContaining(Lines, LoadGuard);
    const auto FcvtnIdx = FindFirstContaining(Lines, "fcvtn ");
    const auto FaddIdx = FindFirstContaining(Lines, "fadd s");
    REQUIRE((LoadIdx && FcvtnIdx && FaddIdx));
    CHECK(*LoadIdx < *FcvtnIdx);
    CHECK(*FcvtnIdx < *FaddIdx);
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - fold x87 rounding only between compatible control word writes") {
  RequireDisassembly();
  JITEnv Env({.X87ReducedPrecision = true, .CaptureDisasm = true, .DisableVixlIndirectCalls = true});
  // fninit; fld qword [rdi+8]; frndint; fstp qword [rdi+16]; fldcw [rdi]; ud2
  const auto Lines = Env.CompileBytes({0xDB, 0xE3, 0xDD, 0x47, 8, 0xD9, 0xFC, 0xDD, 0x5F, 16, 0xD9, 0x2F, 0x0F, 0x0B});
  CHECK(CountContaining(Lines, "frintn ") == 1);
  CHECK(CountContaining(Lines, "frintm ") == 0);
  CHECK(CountContaining(Lines, "frintp ") == 0);
  CHECK(CountContaining(Lines, "frintz ") == 0);
  CHECK(CountContaining(Lines, "mrs x0, fpcr") == 1);

  // fldcw [rdi]; fild word/qword [rdi+8]; fstp qword [rdi+16]; fldcw [rdi+2]; ud2
  // Only the signed word is guaranteed to convert exactly to binary64.
  for (bool Wide : {false, true}) {
    CAPTURE(Wide);
    const uint8_t ModRM = Wide ? 0x6F : 0x47;
    uint64_t HostPC {};
    const auto Body = Env.CompileBytes({0xD9, 0x2F, 0xDF, ModRM, 8, 0xDD, 0x5F, 16, 0xD9, 0x6F, 2, 0x0F, 0x0B}, &HostPC);
    CHECK(CountContaining(Body, "mrs x0, fpcr") == (Wide ? 2 : 1));
    const auto Store = FindFirstContaining(Body, "str d");
    REQUIRE(Store.has_value());
    const uint64_t StorePC = HostPC + *Store * sizeof(uint32_t);
    CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, StorePC) == Env.CodeRIP() + 5);
    Env.Thread->CurrentFrame->State.FCW = 0x077F; // round down
    CHECK(Env.CTX->RestoreFPCRFromHostPC(Env.Thread, StorePC, 0) == (Wide ? 0U : 2U << 22));
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - SetRoundingMode XOR-diff disassembly", "[FpcrRoundingFlagsOpt]") {
  RequireDisassembly();

  SECTION("fninit and fldcw use rbit+eor-lsr8 XOR-diff without bfi") {
    JITEnv Env({
      .SupportsFlagM = true,
      .SupportsAFP = false,
      .X87ReducedPrecision = true,
      .CaptureDisasm = true,
      .DisableVixlIndirectCalls = true,
      .IsInstCountCI = true,
    });

    // fninit; ud2
    const auto FninitLines = Env.CompileBytes({0xDB, 0xE3, 0x0F, 0x0B});
    CHECK(CountContaining(FninitLines, "rbit ") == 1);
    CHECK(CountContaining(FninitLines, "bfi ") == 0);
    CHECK(CountContaining(FninitLines, "lsr #8") == 1);
    CHECK(CountContaining(FninitLines, "and w2, w2, #0xc00000") == 1);
    CHECK(CountContaining(FninitLines, "msr fpcr, x0") == 1);

    // fldcw [rdi]; ud2
    const auto FldcwLines = Env.CompileBytes({0xD9, 0x2F, 0x0F, 0x0B});
    CHECK(CountContaining(FldcwLines, "rbit ") == 1);
    CHECK(CountContaining(FldcwLines, "bfi ") == 0);
    CHECK(CountContaining(FldcwLines, "lsr #8") == 1);
    CHECK(CountContaining(FldcwLines, "and w2, w2, #0xc00000") == 1);
    CHECK(CountContaining(FldcwLines, "msr fpcr, x0") == 1);
  }

  SECTION("ldmxcsr uses rbit+bfxil+eor-ror8 with and without AFP") {
    for (bool EnableAFP : {false, true}) {
      CAPTURE(EnableAFP);
      JITEnv Env({
        .SupportsFlagM = true,
        .SupportsAFP = EnableAFP,
        .CaptureDisasm = true,
        .DisableVixlIndirectCalls = true,
        .IsInstCountCI = true,
      });

      // ldmxcsr [rdi]; ud2
      const auto Lines = Env.CompileBytes({0x0F, 0xAE, 0x17, 0x0F, 0x0B});
      CHECK(CountContaining(Lines, "rbit ") == 1);
      CHECK(CountContaining(Lines, "ror #8") == 1);
      CHECK(CountContaining(Lines, "#0x1c00000") == 1);
      CHECK(CountContaining(Lines, "lsr #6") == (EnableAFP ? 1U : 0U));
      CHECK(CountContaining(Lines, "msr fpcr, x0") == 1);
    }
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - Flags.cpp ARM64 codegen wins", "[FpcrRoundingFlagsOpt]") {
  RequireDisassembly();

  SECTION("64-bit shr rax, 1 fuses CF and OF into a single rmif #63, #nzCV") {
    for (bool APFLG : {false, true}) {
      CAPTURE(APFLG);
      JITEnv Env({
        .SupportsFlagM = true,
        .SupportsAPFLG = APFLG,
        .CaptureDisasm = true,
        .DisableVixlIndirectCalls = true,
        .IsInstCountCI = true,
      });
      // shr rax, 1; ud2
      const auto Lines = Env.CompileBytes({0x48, 0xD1, 0xE8, 0x0F, 0x0B});
      CHECK(CountContaining(Lines, "rmif ") == 1);
      CHECK(CountContaining(Lines, "#63, #nzCV") == 1);
    }
  }

  SECTION("APFLG lahf folds (NZCV >> 24) & ~0x38 + cinc") {
    JITEnv Env({
      .SupportsFlagM = true,
      .SupportsAPFLG = true,
      .CaptureDisasm = true,
      .DisableVixlIndirectCalls = true,
      .IsInstCountCI = true,
    });
    // add eax, -1; lahf; ud2
    const auto Lines = Env.CompileBytes({0x83, 0xC0, 0xFF, 0x9F, 0x0F, 0x0B});
    CHECK(CountContaining(Lines, "lsr w") >= 1);
    CHECK(CountContaining(Lines, "#0xffffffc7") == 1);
    CHECK(CountContaining(Lines, "cinc ") >= 1);
  }

  SECTION("Non-FlagM narrow SBB/ADC uses top-aligned hardware SUBS/ADDS and a single NGCS for sbb al, al") {
    JITEnv Env({
      .SupportsFlagM = false,
      .SupportsAPFLG = false,
      .CaptureDisasm = true,
      .DisableVixlIndirectCalls = true,
      .IsInstCountCI = true,
    });

    // sbb al, al; ud2 -> ngcs wD, wzr without mrs/msr NZCV
    const auto SbbSelf = Env.CompileBytes({0x18, 0xC0, 0x0F, 0x0B});
    CHECK(CountContaining(SbbSelf, "ngcs w") == 1);
    CHECK(CountContaining(SbbSelf, "mrs ") == 0);
    CHECK(CountContaining(SbbSelf, "msr nzcv") == 0);

    // sbb bl, cl; ud2 -> top-aligned subs + Z fixup
    const auto SbbReg = Env.CompileBytes({0x18, 0xCB, 0x0F, 0x0B});
    CHECK(CountContaining(SbbReg, "subs w") == 1);
    CHECK(CountContaining(SbbReg, "bfi w") == 1);

    // adc bl, cl; ud2 -> top-aligned adds + Z fixup
    const auto AdcReg = Env.CompileBytes({0x10, 0xCB, 0x0F, 0x0B});
    CHECK(CountContaining(AdcReg, "adds w") == 1);
    CHECK(CountContaining(AdcReg, "bfi w") == 1);
  }
}

// ============================================================================
// 2. Real Cold-Stub Simulation on VIXL Simulator (FPCR write counts + NZCV)
// ============================================================================

#ifdef VIXL_SIMULATOR
TEST_CASE("FpcrRoundingFlagsOpt - Simulated Push/PopRoundingMode executes 0 msr on match and restores FPCR+NZCV on mismatch", "[FpcrRoundin"
                                                                                                                              "gFlagsOpt"
                                                                                                                              "]") {
  JITEnv Env({
    .SupportsFlagM = true,
    .SupportsAFP = false,
    .LazyAFP = false,
    .SupportsAVX = true,
    .CaptureDisasm = false,
    .DisableVixlIndirectCalls = true,
    .IsInstCountCI = true,
  });

  vixl::aarch64::Decoder Decoder;
  FpcrTrackingSimulator Sim(&Decoder);

  // x86 imm8 -> ARM64 FPCR.RMode[23:22]: 0->0 (RN), 1->2 (RM), 2->1 (RP), 3->3 (RZ)
  constexpr std::array<uint32_t, 4> X86ToArmRMode {0U, 2U, 1U, 3U};
  // Distinct non-RMode FPCR bits: DN(25) | FZ(24) | NEP(2) | AH(1) | FIZ(0) = 0x03000007
  constexpr uint64_t PreservedBits = 0x0300'0007ULL;

  for (uint8_t Imm = 0; Imm <= 4; ++Imm) {
    uint64_t HostPC = 0;
    // vcvtps2ph xmm0, xmm1, Imm; ud2
    Env.CompileBytes({0xC4, 0xE3, 0x79, 0x1D, 0xC8, Imm, 0x0F, 0x0B}, &HostPC);

    for (uint32_t StartArmMode = 0; StartArmMode < 4; ++StartArmMode) {
      for (uint32_t NZCV4 : {0x0U, 0x5U, 0xAU, 0xFU}) {
        CAPTURE(Imm, StartArmMode, NZCV4);
        const uint64_t InitialFPCR = PreservedBits | (static_cast<uint64_t>(StartArmMode) << 22);
        RunCompiledBlockInFpcrSim(Env, HostPC, Sim, InitialFPCR, NZCV4);

        REQUIRE(Sim.SawFcvtn);
        CHECK(ReadSimNZCV4(Sim) == NZCV4);
        CHECK(Sim.SimulatedFPCR == InitialFPCR);

        if (Imm == 4) {
          CHECK(Sim.FpcrReads == 0);
          CHECK(Sim.FpcrWrites == 0);
          CHECK(Sim.ObservedFPCRAtFcvtn == InitialFPCR);
        } else {
          const uint32_t TargetArmMode = X86ToArmRMode[Imm];
          const uint64_t ExpectedActiveFPCR = PreservedBits | (static_cast<uint64_t>(TargetArmMode) << 22);
          CHECK(Sim.ObservedFPCRAtFcvtn == ExpectedActiveFPCR);
          if (Imm != 3 && StartArmMode == TargetArmMode) {
            CHECK(Sim.FpcrWrites == 0);
          } else {
            CHECK(Sim.FpcrWrites == 2);
          }
        }
      }
    }
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - Simulated LazyAFP vcvtps2ph preserves AFPActive and NEP|AH with 0 msr when already active and matching",
          "[FpcrRoundingFlagsOpt]") {
  JITEnv Env({
    .SupportsFlagM = true,
    .SupportsAFP = true,
    .LazyAFP = true,
    .SupportsAVX = true,
    .CaptureDisasm = false,
    .DisableVixlIndirectCalls = true,
    .IsInstCountCI = true,
  });

  vixl::aarch64::Decoder Decoder;
  FpcrTrackingSimulator Sim(&Decoder);

  uint64_t HostPC = 0;
  // vcvtps2ph xmm0, xmm1, 0; ud2
  Env.CompileBytes({0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x00, 0x0F, 0x0B}, &HostPC);

  // Case 1: AFP already active, FPCR already RN -> 0 msr fpcr!
  Env.Thread->CurrentFrame->AFPActive = 1;
  RunCompiledBlockInFpcrSim(Env, HostPC, Sim, 0x0000'0006ULL, 0x9U);
  REQUIRE(Sim.SawFcvtn);
  CHECK(Sim.FpcrWrites == 0);
  CHECK(Sim.ObservedFPCRAtFcvtn == 0x0000'0006ULL);
  CHECK(Sim.SimulatedFPCR == 0x0000'0006ULL);
  CHECK(Env.Thread->CurrentFrame->AFPActive == 1);
  CHECK(ReadSimNZCV4(Sim) == 0x9U);

  // Case 2: AFP initially inactive, FPCR in RZ (3 << 22) -> 1 msr (LazyAFP enable) + 2 msr (Push/Pop) = 3 msr,
  // and restored FPCR retains NEP|AH == 0b11 with AFPActive != 0.
  Env.Thread->CurrentFrame->AFPActive = 0;
  RunCompiledBlockInFpcrSim(Env, HostPC, Sim, 3ULL << 22, 0x6U);
  REQUIRE(Sim.SawFcvtn);
  CHECK(Sim.FpcrWrites == 3);
  CHECK(Sim.ObservedFPCRAtFcvtn == 0x0000'0006ULL);
  CHECK(Sim.SimulatedFPCR == ((3ULL << 22) | 0x6ULL));
  CHECK(Env.Thread->CurrentFrame->AFPActive != 0);
  CHECK(ReadSimNZCV4(Sim) == 0x6U);
}

TEST_CASE("FpcrRoundingFlagsOpt - FNINIT rounds ties to even before restoring the guest control word") {
  JITEnv Env({.X87ReducedPrecision = true, .DisableVixlIndirectCalls = true});
  vixl::aarch64::Decoder Decoder;
  FpcrTrackingSimulator Sim(&Decoder);
  uint64_t HostPC {};
  // fninit; fld qword [rdi+8]; frndint; fstp qword [rdi+16]; fldcw [rdi]; ud2
  Env.CompileBytes({0xDB, 0xE3, 0xDD, 0x47, 8, 0xD9, 0xFC, 0xDD, 0x5F, 16, 0xD9, 0x2F, 0x0F, 0x0B}, &HostPC);
  constexpr std::array<uint32_t, 4> ArmMode {0, 2, 1, 3};
  for (uint16_t RC = 0; RC < 4; ++RC) {
    const uint16_t FCW = 0x037F | (RC << 10);
    std::memcpy(Env.DataPage(), &FCW, sizeof(FCW));
    for (double Input : {-2.5, -1.5, 1.5, 2.5}) {
      CAPTURE(RC, Input);
      std::memcpy(Env.DataPage() + 8, &Input, sizeof(Input));
      const uint32_t FPCR = (ArmMode[RC] << 22) | (1U << 24);
      RunCompiledBlockInFpcrSim(Env, HostPC, Sim, FPCR, 0xAU, reinterpret_cast<uint64_t>(Env.DataPage()));
      double Output;
      std::memcpy(&Output, Env.DataPage() + 16, sizeof(Output));
      CHECK(Output == (Input < 0 ? -2.0 : 2.0));
      CHECK(Env.Thread->CurrentFrame->State.FCW == FCW);
      CHECK(Sim.SimulatedFPCR == FPCR);
      CHECK(Sim.FpcrWrites == 0);
      CHECK(ReadSimNZCV4(Sim) == 0xAU);
    }
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - Simulated SetRoundingMode (fninit, fldcw, ldmxcsr) executes 0 msr on match and exact diff on mismatch",
          "[FpcrRoundingFlagsOpt]") {
  vixl::aarch64::Decoder Decoder;
  FpcrTrackingSimulator Sim(&Decoder);

  constexpr std::array<uint32_t, 4> X86ToArmRMode {0U, 2U, 1U, 3U};
  constexpr uint64_t UnrelatedBits = 0x0200'0006ULL; // DN(25) | NEP(2) | AH(1)

  SECTION("fninit and fldcw update only FPCR.RMode[23:22] and preserve FZ/FIZ/DN/NEP/AH/NZCV") {
    JITEnv Env({
      .SupportsFlagM = true,
      .SupportsAFP = false,
      .X87ReducedPrecision = true,
      .CaptureDisasm = false,
      .DisableVixlIndirectCalls = true,
      .IsInstCountCI = true,
    });

    // fninit; ud2
    uint64_t FninitPC = 0;
    Env.CompileBytes({0xDB, 0xE3, 0x0F, 0x0B}, &FninitPC);
    for (uint32_t StartArmMode = 0; StartArmMode < 4; ++StartArmMode) {
      const uint64_t Extra = UnrelatedBits | (1ULL << 24) | 1ULL; // FZ=1, FIZ=1 must survive!
      const uint64_t StartFPCR = Extra | (static_cast<uint64_t>(StartArmMode) << 22);
      RunCompiledBlockInFpcrSim(Env, FninitPC, Sim, StartFPCR, 0xCU);
      CHECK(Sim.SimulatedFPCR == Extra);
      CHECK(Sim.FpcrWrites == (StartArmMode == 0 ? 0U : 1U));
      CHECK(ReadSimNZCV4(Sim) == 0xCU);
    }

    // fldcw [rdi]; ud2
    uint64_t FldcwPC = 0;
    Env.CompileBytes({0xD9, 0x2F, 0x0F, 0x0B}, &FldcwPC);
    auto* FcwSlot = reinterpret_cast<uint16_t*>(Env.DataPage());
    for (uint32_t X86Mode = 0; X86Mode < 4; ++X86Mode) {
      *FcwSlot = static_cast<uint16_t>(0x037FU | (X86Mode << 10));
      for (uint32_t StartArmMode = 0; StartArmMode < 4; ++StartArmMode) {
        CAPTURE(X86Mode, StartArmMode);
        const uint64_t Extra = UnrelatedBits | (1ULL << 24) | 1ULL;
        const uint64_t StartFPCR = Extra | (static_cast<uint64_t>(StartArmMode) << 22);
        RunCompiledBlockInFpcrSim(Env, FldcwPC, Sim, StartFPCR, 0x5U, reinterpret_cast<uint64_t>(FcwSlot));
        const uint32_t TargetArmMode = X86ToArmRMode[X86Mode];
        CHECK(Sim.SimulatedFPCR == (Extra | (static_cast<uint64_t>(TargetArmMode) << 22)));
        CHECK(Sim.FpcrWrites == (StartArmMode == TargetArmMode ? 0U : 1U));
        CHECK(ReadSimNZCV4(Sim) == 0x5U);
      }
    }
  }

  SECTION("ldmxcsr updates RMode[23:22], FZ[24], and (with AFP) FIZ[0] with 0 msr on match") {
    for (bool EnableAFP : {false, true}) {
      JITEnv Env({
        .SupportsFlagM = true,
        .SupportsAFP = EnableAFP,
        .CaptureDisasm = false,
        .DisableVixlIndirectCalls = true,
        .IsInstCountCI = true,
      });

      uint64_t LdmxcsrPC = 0;
      // ldmxcsr [rdi]; ud2
      Env.CompileBytes({0x0F, 0xAE, 0x17, 0x0F, 0x0B}, &LdmxcsrPC);
      auto* MxcsrSlot = reinterpret_cast<uint32_t*>(Env.DataPage());

      for (uint32_t X86Mode = 0; X86Mode < 4; ++X86Mode) {
        for (uint32_t FTZ : {0U, 1U}) {
          for (uint32_t DAZ : {0U, 1U}) {
            *MxcsrSlot = 0x1F80U | (X86Mode << 13) | (FTZ << 15) | (DAZ << 6);
            const uint32_t TargetArmMode = X86ToArmRMode[X86Mode];

            for (uint32_t StartMode : {TargetArmMode, (TargetArmMode ^ 3U)}) {
              for (uint32_t StartFZ : {0U, 1U}) {
                for (uint32_t StartFIZ : {0U, 1U}) {
                  CAPTURE(EnableAFP, X86Mode, FTZ, DAZ, StartMode, StartFZ, StartFIZ);
                  const uint64_t StartFPCR = UnrelatedBits | (static_cast<uint64_t>(StartMode) << 22) |
                                             (static_cast<uint64_t>(StartFZ) << 24) | static_cast<uint64_t>(StartFIZ);
                  const uint64_t ExpectedFIZ = EnableAFP ? DAZ : StartFIZ;
                  const uint64_t ExpectedFPCR =
                    UnrelatedBits | (static_cast<uint64_t>(TargetArmMode) << 22) | (static_cast<uint64_t>(FTZ) << 24) | ExpectedFIZ;

                  RunCompiledBlockInFpcrSim(Env, LdmxcsrPC, Sim, StartFPCR, 0xAU, reinterpret_cast<uint64_t>(MxcsrSlot));
                  CHECK(Sim.SimulatedFPCR == ExpectedFPCR);
                  CHECK(Sim.FpcrWrites == (StartFPCR == ExpectedFPCR ? 0U : 1U));
                  CHECK(ReadSimNZCV4(Sim) == 0xAU);
                }
              }
            }
          }
        }
      }
    }
  }
}
#endif // VIXL_SIMULATOR

// ============================================================================
// 3. Full Execution Correctness for Flags.cpp Optimizations
// ============================================================================

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("FpcrRoundingFlagsOpt - Non-FlagM 8-bit ADC/SBB exhaustive 256x256x2 sweep and special forms", "[FpcrRoundingFlagsOpt]") {
  JITEnv Env({
    .SupportsFlagM = false,
    .SupportsAPFLG = false,
  });

  // In-guest loop over all 256 values of cl for a fixed (al, cf), checking result & all 6 flags
  // against reference table on DataPage? Even cleaner: store (Res | (Flags << 8)) per cl (256 u32s)
  // in a tight guest loop so all 256*256*2 = 131,072 inputs execute in milliseconds!
  // Inputs: rdi = out_u32[256], rsi = a (with upper garbage), r9 = input_cf (0 or 1).
  auto Run256Loop = [&](uint8_t Opcode, bool IsSbb) {
    // rdx = b counter (0..255):
    //   xor edx, edx                  : 31 d2
    // loop:
    //   mov eax, esi                  : 89 f0   (al = a, upper bits carry garbage)
    //   mov ecx, edx                  : 89 d1   (cl = b)
    //   or  ecx, 0x12345600           : 81 c9 00 56 34 12 (garbage in upper bits of cl!)
    //   bt  r9, 0                     : 49 0f ba e1 00
    //   adc/sbb al, cl                : <Opcode> c8  (0x10 c8 = adc al, cl; 0x18 c8 = sbb al, cl)
    //   pushfq                        : 9c
    //   pop r8                        : 41 58
    //   and eax, 0xff                 : 25 ff 00 00 00
    //   and r8d, 0x8d5                : 41 81 e0 d5 08 00 00
    //   shl r8d, 8                    : 41 c1 e0 08
    //   or  eax, r8d                  : 44 09 c0
    //   mov [rdi + rdx*4], eax        : 89 04 97
    //   inc edx                       : ff c2
    //   cmp edx, 256                  : 81 fa 00 01 00 00
    //   jb  loop                      : 72 d1 (-47 bytes)
    //   ret                           : c3
    fextl::vector<uint8_t> Code = {
      0x31,   0xD2,                               // 0:  xor edx, edx
      0x89,   0xF0,                               // 2:  mov eax, esi
      0x89,   0xD1,                               // 4:  mov ecx, edx
      0x81,   0xC9, 0x00, 0x56, 0x34, 0x12,       // 6:  or ecx, 0x12345600
      0x49,   0x0F, 0xBA, 0xE1, 0x00,             // 12: bt r9, 0
      Opcode, 0xC8,                               // 17: adc/sbb al, cl
      0x9C,                                       // 19: pushfq
      0x41,   0x58,                               // 20: pop r8
      0x25,   0xFF, 0x00, 0x00, 0x00,             // 22: and eax, 0xff
      0x41,   0x81, 0xE0, 0xD5, 0x08, 0x00, 0x00, // 27: and r8d, 0x8d5 (FLAG_ALL6)
      0x41,   0xC1, 0xE0, 0x08,                   // 34: shl r8d, 8
      0x44,   0x09, 0xC0,                         // 38: or eax, r8d
      0x89,   0x04, 0x97,                         // 41: mov [rdi + rdx*4], eax
      0xFF,   0xC2,                               // 44: inc edx
      0x81,   0xFA, 0x00, 0x01, 0x00, 0x00,       // 46: cmp edx, 256
      0x72,   0xCE,                               // 52: jb -50 (54 - 50 = 4? wait: loop starts at offset 2 -> 54 - 2 = 52 = -52 = 0xCC)
      0xC3,                                       // 54: ret
    };
    Code[53] = static_cast<uint8_t>(static_cast<int8_t>(2 - 54));
    Env.LoadCode(Code);

    auto* Out = reinterpret_cast<uint32_t*>(Env.DataPage());
    for (uint32_t CF = 0; CF < 2; ++CF) {
      for (uint32_t A = 0; A < 256; ++A) {
        auto& Regs = Env.Thread->CurrentFrame->State.gregs;
        Regs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Out);
        Regs[FEXCore::X86State::REG_RSI] = 0xABCD'EF00ULL | A;
        Regs[FEXCore::X86State::REG_R9] = CF;
        Env.RunLoadedGuest();

        for (uint32_t B = 0; B < 256; ++B) {
          const auto Ref = IsSbb ? RefSbb(A, B, CF != 0, 8) : RefAdc(A, B, CF != 0, 8);
          const uint32_t Expected = static_cast<uint32_t>(Ref.Res | (Ref.Flags << 8));
          if (Out[B] != Expected) {
            CAPTURE(IsSbb, A, B, CF, Out[B], Expected);
            REQUIRE(Out[B] == Expected);
          }
        }
      }
    }
  };

  SECTION("Exhaustive 8-bit adc al, cl (131,072 inputs)") {
    Run256Loop(0x10, false);
  }
  SECTION("Exhaustive 8-bit sbb al, cl (131,072 inputs)") {
    Run256Loop(0x18, true);
  }

  SECTION("8-bit adc/sbb immediate boundaries (0, 1, 0x10, 0x7E, 0x7F, 0x80, 0xFE, 0xFF) and same-reg") {
    constexpr std::array<uint8_t, 9> Imms {0x00, 0x01, 0x10, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF};
    constexpr std::array<uint8_t, 12> Vals {0x00, 0x01, 0x0F, 0x10, 0x7E, 0x7F, 0x80, 0x81, 0xEF, 0xF0, 0xFE, 0xFF};

    for (bool IsSbb : {false, true}) {
      for (uint8_t Imm : Imms) {
        fextl::vector<uint8_t> Code;
        AppendLoadInputCF(Code);
        Code.push_back(IsSbb ? 0x1C : 0x14); // sbb/adc al, imm8
        Code.push_back(Imm);
        AppendPushfqPopR8Ret(Code);
        Env.LoadCode(Code);

        for (uint8_t A : Vals) {
          for (uint32_t CF = 0; CF < 2; ++CF) {
            auto& Regs = Env.Thread->CurrentFrame->State.gregs;
            Regs[FEXCore::X86State::REG_RAX] = 0xDEAD'BE00ULL | A;
            Regs[FEXCore::X86State::REG_R9] = CF;
            Env.RunLoadedGuest();

            const auto Ref = IsSbb ? RefSbb(A, Imm, CF != 0, 8) : RefAdc(A, Imm, CF != 0, 8);
            CAPTURE(IsSbb, A, Imm, CF);
            CHECK(Regs[FEXCore::X86State::REG_RAX] == (0xDEAD'BE00ULL | Ref.Res));
            CHECK((Regs[FEXCore::X86State::REG_R8] & FLAG_ALL6) == Ref.Flags);
          }
        }
      }

      // Same-register: adc al, al (10 c0) / sbb al, al (18 c0)
      fextl::vector<uint8_t> SelfCode;
      AppendLoadInputCF(SelfCode);
      SelfCode.push_back(IsSbb ? 0x18 : 0x10);
      SelfCode.push_back(0xC0);
      AppendPushfqPopR8Ret(SelfCode);
      Env.LoadCode(SelfCode);

      for (uint8_t A : Vals) {
        for (uint32_t CF = 0; CF < 2; ++CF) {
          auto& Regs = Env.Thread->CurrentFrame->State.gregs;
          Regs[FEXCore::X86State::REG_RAX] = 0x55AA'CC00ULL | A;
          Regs[FEXCore::X86State::REG_R9] = CF;
          Env.RunLoadedGuest();

          const auto Ref = IsSbb ? RefSbb(A, A, CF != 0, 8) : RefAdc(A, A, CF != 0, 8);
          CAPTURE(IsSbb, A, CF);
          CHECK(Regs[FEXCore::X86State::REG_RAX] == (0x55AA'CC00ULL | Ref.Res));
          CHECK((Regs[FEXCore::X86State::REG_R8] & FLAG_ALL6) == Ref.Flags);
        }
      }
    }

    // Dead-result sbb al, al followed by mov eax, 0x12345678 (triggers RFCE SbbWithFlags -> SbbNZCV!)
    {
      fextl::vector<uint8_t> Code;
      AppendLoadInputCF(Code);
      // sbb al, al; mov eax, 0x12345678; pushfq; pop r8; ret
      Code.insert(Code.end(), {0x18, 0xC0, 0xB8, 0x78, 0x56, 0x34, 0x12});
      AppendPushfqPopR8Ret(Code);
      Env.LoadCode(Code);

      for (uint32_t CF = 0; CF < 2; ++CF) {
        auto& Regs = Env.Thread->CurrentFrame->State.gregs;
        Regs[FEXCore::X86State::REG_RAX] = 0x1122'3344ULL;
        Regs[FEXCore::X86State::REG_R9] = CF;
        Env.RunLoadedGuest();

        const auto Ref = RefSbb(0x44, 0x44, CF != 0, 8);
        CHECK(Regs[FEXCore::X86State::REG_RAX] == 0x1234'5678ULL);
        CHECK((Regs[FEXCore::X86State::REG_R8] & FLAG_ALL6) == Ref.Flags);
      }
    }
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - Non-FlagM 16-bit ADC/SBB boundary sweep", "[FpcrRoundingFlagsOpt]") {
  JITEnv Env({
    .SupportsFlagM = false,
    .SupportsAPFLG = false,
  });

  constexpr std::array<uint16_t, 14> Vals {
    0x0000, 0x0001, 0x000F, 0x0010, 0x007F, 0x0080, 0x00FF, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFF00, 0xFFFE, 0xFFFF,
  };

  for (bool IsSbb : {false, true}) {
    // 16-bit reg-reg: 66 11 c8 (adc ax, cx) / 66 19 c8 (sbb ax, cx)
    {
      fextl::vector<uint8_t> Code;
      AppendLoadInputCF(Code);
      Code.push_back(0x66);
      Code.push_back(IsSbb ? 0x19 : 0x11);
      Code.push_back(0xC8);
      AppendPushfqPopR8Ret(Code);
      Env.LoadCode(Code);

      for (uint16_t A : Vals) {
        for (uint16_t B : Vals) {
          for (uint32_t CF = 0; CF < 2; ++CF) {
            auto& Regs = Env.Thread->CurrentFrame->State.gregs;
            Regs[FEXCore::X86State::REG_RAX] = 0xCAFE'0000ULL | A;
            Regs[FEXCore::X86State::REG_RCX] = 0xBEEF'0000ULL | B;
            Regs[FEXCore::X86State::REG_R9] = CF;
            Env.RunLoadedGuest();

            const auto Ref = IsSbb ? RefSbb(A, B, CF != 0, 16) : RefAdc(A, B, CF != 0, 16);
            CAPTURE(IsSbb, A, B, CF);
            CHECK(Regs[FEXCore::X86State::REG_RAX] == (0xCAFE'0000ULL | Ref.Res));
            CHECK((Regs[FEXCore::X86State::REG_R8] & FLAG_ALL6) == Ref.Flags);
          }
        }
      }
    }

    // 16-bit immediate: 66 15 imm16 (adc ax, imm16) / 66 1d imm16 (sbb ax, imm16)
    for (uint16_t Imm : {uint16_t {0x0000}, uint16_t {0x0001}, uint16_t {0x0010}, uint16_t {0x7FFE}, uint16_t {0x7FFF}, uint16_t {0x8000},
                         uint16_t {0xFFFE}, uint16_t {0xFFFF}}) {
      fextl::vector<uint8_t> Code;
      AppendLoadInputCF(Code);
      Code.push_back(0x66);
      Code.push_back(IsSbb ? 0x1D : 0x15);
      Code.push_back(static_cast<uint8_t>(Imm & 0xFF));
      Code.push_back(static_cast<uint8_t>(Imm >> 8));
      AppendPushfqPopR8Ret(Code);
      Env.LoadCode(Code);

      for (uint16_t A : Vals) {
        for (uint32_t CF = 0; CF < 2; ++CF) {
          auto& Regs = Env.Thread->CurrentFrame->State.gregs;
          Regs[FEXCore::X86State::REG_RAX] = 0x1234'0000ULL | A;
          Regs[FEXCore::X86State::REG_R9] = CF;
          Env.RunLoadedGuest();

          const auto Ref = IsSbb ? RefSbb(A, Imm, CF != 0, 16) : RefAdc(A, Imm, CF != 0, 16);
          CAPTURE(IsSbb, A, Imm, CF);
          CHECK(Regs[FEXCore::X86State::REG_RAX] == (0x1234'0000ULL | Ref.Res));
          CHECK((Regs[FEXCore::X86State::REG_R8] & FLAG_ALL6) == Ref.Flags);
        }
      }
    }

    // 16-bit same-reg: 66 11 c0 (adc ax, ax) / 66 19 c0 (sbb ax, ax)
    {
      fextl::vector<uint8_t> Code;
      AppendLoadInputCF(Code);
      Code.push_back(0x66);
      Code.push_back(IsSbb ? 0x19 : 0x11);
      Code.push_back(0xC0);
      AppendPushfqPopR8Ret(Code);
      Env.LoadCode(Code);

      for (uint16_t A : Vals) {
        for (uint32_t CF = 0; CF < 2; ++CF) {
          auto& Regs = Env.Thread->CurrentFrame->State.gregs;
          Regs[FEXCore::X86State::REG_RAX] = 0x9988'0000ULL | A;
          Regs[FEXCore::X86State::REG_R9] = CF;
          Env.RunLoadedGuest();

          const auto Ref = IsSbb ? RefSbb(A, A, CF != 0, 16) : RefAdc(A, A, CF != 0, 16);
          CAPTURE(IsSbb, A, CF);
          CHECK(Regs[FEXCore::X86State::REG_RAX] == (0x9988'0000ULL | Ref.Res));
          CHECK((Regs[FEXCore::X86State::REG_R8] & FLAG_ALL6) == Ref.Flags);
        }
      }
    }
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - 64-bit shr rax, 1 exact CF/OF/ZF/SF/PF across FlagM and non-FlagM", "[FpcrRoundingFlagsOpt]") {
  constexpr std::array<uint64_t, 12> Inputs {
    0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0001ULL, 0x0000'0000'0000'0002ULL, 0x0000'0000'0000'0003ULL,
    0x0000'0000'0000'01FEULL, 0x7FFF'FFFF'FFFF'FFFEULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0000ULL,
    0x8000'0000'0000'0001ULL, 0x8000'0000'0000'0002ULL, 0xFFFF'FFFF'FFFF'FFFEULL, 0xFFFF'FFFF'FFFF'FFFFULL,
  };

  for (bool SupportsFlagM : {false, true}) {
    JITEnv Env({
      .SupportsFlagM = SupportsFlagM,
      .SupportsAPFLG = false,
    });

    fextl::vector<uint8_t> Code = {0x48, 0xD1, 0xE8}; // shr rax, 1
    AppendPushfqPopR8Ret(Code);
    Env.LoadCode(Code);

    for (uint64_t Val : Inputs) {
      auto& Regs = Env.Thread->CurrentFrame->State.gregs;
      Regs[FEXCore::X86State::REG_RAX] = Val;
      Env.RunLoadedGuest();

      const uint64_t ExpRes = Val >> 1;
      uint64_t ExpFlags = 0;
      if (Val & 1ULL) {
        ExpFlags |= FLAG_CF;
      }
      if (CalcParity(static_cast<uint8_t>(ExpRes))) {
        ExpFlags |= FLAG_PF;
      }
      if (ExpRes == 0) {
        ExpFlags |= FLAG_ZF;
      }
      if (ExpRes >> 63) {
        ExpFlags |= FLAG_SF;
      }
      if (Val >> 63) {
        ExpFlags |= FLAG_OF;
      }

      constexpr uint64_t DefinedMask = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | FLAG_OF;
      CAPTURE(SupportsFlagM, Val);
      CHECK(Regs[FEXCore::X86State::REG_RAX] == ExpRes);
      CHECK((Regs[FEXCore::X86State::REG_R8] & DefinedMask) == ExpFlags);
    }
  }
}

TEST_CASE("FpcrRoundingFlagsOpt - sahf/lahf and popfq/pushfq/popfw/pushfw round-trip", "[FpcrRoundingFlagsOpt]") {
  for (bool SupportsFlagM : {false, true}) {
    JITEnv Env({
      .SupportsFlagM = SupportsFlagM,
      .SupportsAPFLG = false,
    });

    // sahf; lahf; ret
    {
      Env.LoadCode({0x9E, 0x9F, 0xC3});
      for (uint32_t Mask = 0; Mask < 32; ++Mask) {
        uint8_t InAH = 0;
        if (Mask & 1U) {
          InAH |= 0x01U; // CF
        }
        if (Mask & 2U) {
          InAH |= 0x04U; // PF
        }
        if (Mask & 4U) {
          InAH |= 0x10U; // AF
        }
        if (Mask & 8U) {
          InAH |= 0x40U; // ZF
        }
        if (Mask & 16U) {
          InAH |= 0x80U; // SF
        }
        auto& Regs = Env.Thread->CurrentFrame->State.gregs;
        Regs[FEXCore::X86State::REG_RAX] = (static_cast<uint64_t>(InAH) << 8) | 0x5AU;
        Env.RunLoadedGuest();

        const uint8_t OutAH = static_cast<uint8_t>((Regs[FEXCore::X86State::REG_RAX] >> 8) & 0xFFU);
        CAPTURE(SupportsFlagM, InAH);
        CHECK(OutAH == (InAH | 0x02U));
        CHECK((Regs[FEXCore::X86State::REG_RAX] & 0xFFU) == 0x5AU);
      }
    }

    // push rdi; popfq; pushfq; pop rax; ret
    {
      Env.LoadCode({0x57, 0x9D, 0x9C, 0x58, 0xC3});
      // Test DF, OF, SF, ZF, AF, PF, CF, AC(18), ID(21) combinations (leaving TF=0).
      for (uint64_t InFlags : {0x0000'0002ULL, 0x0000'0CD7ULL, 0x0024'08D5ULL, 0x0024'0402ULL, 0x0000'0A02ULL}) {
        auto& Regs = Env.Thread->CurrentFrame->State.gregs;
        Regs[FEXCore::X86State::REG_RDI] = InFlags;
        Env.RunLoadedGuest();
        // Reset DF = 0 in CPUState after test if DF was set, just in case.
        const uint64_t OutFlags = Regs[FEXCore::X86State::REG_RAX];
        constexpr uint64_t CheckMask = FLAG_ALL6 | (1ULL << 10) /* DF */ | (1ULL << 18) /* AC */ | (1ULL << 21) /* ID */;
        CAPTURE(SupportsFlagM, InFlags, OutFlags);
        CHECK((OutFlags & CheckMask) == (InFlags & CheckMask));
      }
    }

    // 16-bit pushfw/popfw preserves upper bits (AC/ID):
    //   push rdi; popfq; push si; popfw; pushfq; pop rax; ret
    {
      Env.LoadCode({0x57, 0x9D, 0x66, 0x56, 0x66, 0x9D, 0x9C, 0x58, 0xC3});
      auto& Regs = Env.Thread->CurrentFrame->State.gregs;
      Regs[FEXCore::X86State::REG_RDI] = (1ULL << 18) | (1ULL << 21) | FLAG_CF | FLAG_OF;
      Regs[FEXCore::X86State::REG_RSI] = FLAG_ZF | FLAG_SF | FLAG_PF;
      Env.RunLoadedGuest();
      const uint64_t OutFlags = Regs[FEXCore::X86State::REG_RAX];
      constexpr uint64_t CheckMask = FLAG_ALL6 | (1ULL << 10) | (1ULL << 18) | (1ULL << 21);
      CHECK((OutFlags & CheckMask) == ((1ULL << 18) | (1ULL << 21) | FLAG_ZF | FLAG_SF | FLAG_PF));
    }
  }
}
#endif // defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
