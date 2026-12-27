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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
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
    return {0, UINT64_MAX, true};
  }
};

struct DivTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;

  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 2;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'5678ULL;
  static constexpr uint32_t InstCountEndMarker = 0x0000'420FU; // udf #0x420F

  explicit DivTestEnv(bool IsInstCountCI = false, bool EnableDisasm = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    if (EnableDisasm) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = IsInstCountCI;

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
    std::memset(Mem + PageSize, 0, PageSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~DivTestEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
    if (Thread) {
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

  uint8_t* StackTop() const {
    return Mem + PageSize + 2048;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  void LoadCode(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.begin(), Bytes.size());
  }

  FEXCore::Context::ContextImpl::CompileCodeResult Compile(std::initializer_list<uint8_t> Bytes, uint64_t MaxInst = 16) {
    LoadCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, CodeRIP(), MaxInst, false, false);
    return Impl()->CompileCode(Thread, CodeRIP(), MaxInst);
  }

  fextl::vector<fextl::string> CompileDisasm(std::initializer_list<uint8_t> Bytes, uint64_t MaxInst = 16) {
    REQUIRE(Capture.has_value());
    LoadCode(Bytes);
    Capture->Compile(*CTX, Thread, CodeRIP(), MaxInst);
    return Capture->Lines;
  }

  void RunGuest(std::initializer_list<uint8_t> Bytes) {
    LoadCode(Bytes);
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};

std::span<const uint32_t> HotInstructionsBeforeMarker(const FEXCore::CPU::CPUBackend::CompiledCode& Compiled, uint64_t GuestRIP) {
  REQUIRE(Compiled.BlockBegin != nullptr);
  REQUIRE(Compiled.EntryPoints.contains(GuestRIP));
  const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Compiled.BlockBegin);
  const uint8_t* EntryPtr = Compiled.EntryPoints.at(GuestRIP);
  const uint8_t* CodeEnd = Compiled.BlockBegin + Header->OffsetToBlockTail;
  REQUIRE(CodeEnd > EntryPtr);
  const std::span<const uint32_t> All {reinterpret_cast<const uint32_t*>(EntryPtr), static_cast<size_t>(CodeEnd - EntryPtr) / 4};
  const auto EndMarker = std::ranges::find(All, DivTestEnv::InstCountEndMarker);
  REQUIRE(EndMarker != All.end());
  return All.first(static_cast<size_t>(EndMarker - All.begin()));
}

#ifdef VIXL_SIMULATOR
// SRA GPR mapping on Linux x86-64 FEX JIT (from Arm64Emitter.cpp x64::SRA):
// RAX=x4, RCX=x7, RDX=x5, RBX=x6, RSP=x8, RBP=x9, RSI=x10, RDI=x11, R8=x12, R9=x13.
constexpr unsigned kRegRAX = 4;
constexpr unsigned kRegRCX = 7;
constexpr unsigned kRegRDX = 5;
constexpr unsigned kRegRBX = 6;
constexpr unsigned kRegRSP = 8;
constexpr unsigned kRegR8 = 12;
constexpr unsigned kRegR9 = 13;
constexpr unsigned kRegSTATE = 28;

class DivTrapSimulator final : public vixl::aarch64::Simulator {
public:
  explicit DivTrapSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder) { }

  bool Trapped {false};
  uintptr_t TrapPC {0};

  void VisitException(const vixl::aarch64::Instruction* Instr) override {
    if (Instr->Mask(vixl::aarch64::ExceptionMask) == vixl::aarch64::HLT && Instr->GetImmException() == 0) {
      Trapped = true;
      TrapPC = reinterpret_cast<uintptr_t>(Instr);
      WritePc(kEndOfSimAddress);
      return;
    }
    vixl::aarch64::Simulator::VisitException(Instr);
  }
};

struct SimDivState {
  uint64_t RAX {};
  uint64_t RDX {};
  uint64_t RBX {};
  uint64_t RCX {};
  uint64_t RSP {};
  uint64_t R8 {};
  uint64_t R9 {};
  uint32_t NZCV {0xA000'0000U}; // N=1, Z=0, C=1, V=0
};

struct SimDivResult {
  bool Trapped {};
  uintptr_t TrapPC {};
  uint64_t OutRAX {};
  uint64_t OutRDX {};
  uint64_t OutRBX {};
  uint64_t OutRCX {};
  uint64_t OutRSP {};
  uint32_t OutNZCV {};
  uint64_t InitialHostSP {};
  uint64_t FinalHostSP {};
  size_t ExecutedInsns {};
  size_t TakenBranches {};
  FEXCore::Core::CpuStateFrame::SynchronousFaultDataStruct FaultData {};
};

SimDivResult RunCompiledBlockInVixl(DivTestEnv& Env, const FEXCore::CPU::CPUBackend::CompiledCode& Compiled, const SimDivState& In) {
  REQUIRE(Compiled.BlockBegin != nullptr);
  REQUIRE(Compiled.EntryPoints.contains(Env.CodeRIP()));
  const uint8_t* EntryPtr = Compiled.EntryPoints.at(Env.CodeRIP());

  auto* Frame = Env.Thread->CurrentFrame;
  Frame->SynchronousFaultData = {};

  vixl::aarch64::Decoder Decoder;
  DivTrapSimulator Sim(&Decoder);
  Sim.WriteXRegister(kRegRAX, In.RAX);
  Sim.WriteXRegister(kRegRDX, In.RDX);
  Sim.WriteXRegister(kRegRBX, In.RBX);
  Sim.WriteXRegister(kRegRCX, In.RCX);
  Sim.WriteXRegister(kRegRSP, In.RSP);
  Sim.WriteXRegister(kRegR8, In.R8);
  Sim.WriteXRegister(kRegR9, In.R9);
  Sim.WriteXRegister(kRegSTATE, reinterpret_cast<uint64_t>(Frame));
  Sim.ReadNzcv().SetRawValue(In.NZCV);

  const uint64_t InitialHostSP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer));

  Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPtr), vixl::aarch64::Simulator::NoBranchLog);

  size_t ExecutedInsns = 0;
  size_t TakenBranches = 0;
  constexpr size_t MaxSteps = 1024;
  while (Sim.ReadPc() != vixl::aarch64::Simulator::kEndOfSimAddress) {
    REQUIRE(ExecutedInsns < MaxSteps);
    const auto* CurPC = Sim.ReadPc();
    if (*reinterpret_cast<const uint32_t*>(CurPC) == DivTestEnv::InstCountEndMarker) {
      break;
    }
    Sim.ExecuteInstruction();
    ++ExecutedInsns;
    const auto* NextPC = Sim.ReadPc();
    if (NextPC != vixl::aarch64::Simulator::kEndOfSimAddress && NextPC != CurPC->GetNextInstruction()) {
      ++TakenBranches;
    }
  }

  return SimDivResult {
    .Trapped = Sim.Trapped,
    .TrapPC = Sim.TrapPC,
    .OutRAX = static_cast<uint64_t>(Sim.ReadXRegister(kRegRAX)),
    .OutRDX = static_cast<uint64_t>(Sim.ReadXRegister(kRegRDX)),
    .OutRBX = static_cast<uint64_t>(Sim.ReadXRegister(kRegRBX)),
    .OutRCX = static_cast<uint64_t>(Sim.ReadXRegister(kRegRCX)),
    .OutRSP = static_cast<uint64_t>(Sim.ReadXRegister(kRegRSP)),
    .OutNZCV = Sim.ReadNzcv().GetRawValue(),
    .InitialHostSP = InitialHostSP,
    .FinalHostSP = static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer)),
    .ExecutedInsns = ExecutedInsns,
    .TakenBranches = TakenBranches,
    .FaultData = Frame->SynchronousFaultData,
  };
}

void CheckDivideErrorTrap(DivTestEnv& Env, const SimDivResult& Res, const SimDivState& In, uint64_t ExpectedGuestRIP) {
  REQUIRE(Res.Trapped);
  CHECK(Res.FaultData.FaultToTopAndGeneratedException);
  CHECK(Res.FaultData.Signal == FEXCore::Core::FAULT_SIGFPE);
  CHECK(Res.FaultData.TrapNo == FEXCore::X86State::X86_TRAPNO_DE);
  CHECK(Res.FaultData.si_code == 1);
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, Res.TrapPC) == ExpectedGuestRIP);
  CHECK(Res.OutNZCV == In.NZCV);
  CHECK(Res.FinalHostSP == Res.InitialHostSP);
  CHECK(Res.OutRAX == In.RAX);
  CHECK(Res.OutRDX == In.RDX);
  CHECK(Res.OutRBX == In.RBX);
  CHECK(Res.OutRCX == In.RCX);
  CHECK(Res.OutRSP == In.RSP);
}
#endif
} // namespace

TEST_CASE("DivColdStub - 64-bit DIV and IDIV outline 128-by-64 slow path with straight-line hot path") {
  RequireDisassembly();
  DivTestEnv Env(/*IsInstCountCI=*/true, /*EnableDisasm=*/true);

  SECTION("div rbx hot path is 6 insns with cbnz to cold stub and shared #DE stub") {
    // div rbx (48 F7 F3)
    const auto Res = Env.Compile({0x48, 0xF7, 0xF3}, 1);
    const auto Hot = HotInstructionsBeforeMarker(Res.CompiledCode, Env.CodeRIP());
    CHECK(Hot.size() == 6);

    const auto Lines = Env.CompileDisasm({0x48, 0xF7, 0xF3}, 1);
    const auto EndIdx = FindFirstContaining(Lines, "udf #0x420f");
    REQUIRE(EndIdx.has_value());
    CHECK(*EndIdx == 6);

    // Hot path: cbnz Upper -> cold stub, cbz Divisor -> #DE, udiv, msub, mov RDX, mov RAX.
    CHECK(Lines[0].find("cbnz x5, #+") != fextl::string::npos);
    CHECK(Lines[1].find("cbz x6, #+") != fextl::string::npos);
    CHECK(Lines[2].find("udiv ") != fextl::string::npos);
    CHECK(Lines[3].find("msub ") != fextl::string::npos);

    // Cold 128-by-64 stub is emitted AFTER the hot exit marker, and shares a single hlt #0 #DE stub.
    const auto ColdClz = FindFirstContaining(Lines, "clz ", *EndIdx + 1);
    CHECK(ColdClz.has_value());
    CHECK(CountContaining(Lines, "hlt #0x0") == 1);
  }

  SECTION("idiv rbx hot path is 10 insns with eor+cbnz to cold stub and shared #DE stub") {
    // idiv rbx (48 F7 FB)
    const auto Res = Env.Compile({0x48, 0xF7, 0xFB}, 1);
    const auto Hot = HotInstructionsBeforeMarker(Res.CompiledCode, Env.CodeRIP());
    CHECK(Hot.size() == 10);

    const auto Lines = Env.CompileDisasm({0x48, 0xF7, 0xFB}, 1);
    const auto EndIdx = FindFirstContaining(Lines, "udf #0x420f");
    REQUIRE(EndIdx.has_value());
    CHECK(*EndIdx == 10);

    CHECK(Lines[0].find("eor x0, x5, x4, asr #63") != fextl::string::npos);
    CHECK(Lines[1].find("cbnz x0, #+") != fextl::string::npos);
    CHECK(Lines[2].find("cbz x6, #+") != fextl::string::npos);
    CHECK(Lines[3].find("eor x0, x4, #0x8000000000000000") != fextl::string::npos);
    CHECK(Lines[4].find("orn x0, x0, x6") != fextl::string::npos);
    CHECK(Lines[5].find("cbz x0, #+") != fextl::string::npos);
    CHECK(Lines[6].find("sdiv ") != fextl::string::npos);
    CHECK(Lines[7].find("msub ") != fextl::string::npos);

    // Cold 128-by-64 stub is emitted AFTER the hot exit marker, and shares a single hlt #0 #DE stub.
    const auto ColdClz = FindFirstContaining(Lines, "clz ", *EndIdx + 1);
    CHECK(ColdClz.has_value());
    CHECK(CountContaining(Lines, "hlt #0x0") == 1);
  }

  SECTION("NarrowUpper idioms eliminate 128-by-64 check and cold stub when safe") {
    // mov rdx, rax; sar rdx, 63; idiv rcx (48 89 C2, 48 C1 FA 3F, 48 F7 F9)
    {
      const auto Lines = Env.CompileDisasm({0x48, 0x89, 0xC2, 0x48, 0xC1, 0xFA, 0x3F, 0x48, 0xF7, 0xF9}, 3);
      CHECK(CountContaining(Lines, "clz ") == 0);
      CHECK(CountContaining(Lines, "sdiv ") == 1);
    }
    // add rax, 1; cqo; idiv rcx (48 83 C0 01, 48 99, 48 F7 F9)
    {
      const auto Lines = Env.CompileDisasm({0x48, 0x83, 0xC0, 0x01, 0x48, 0x99, 0x48, 0xF7, 0xF9}, 3);
      CHECK(CountContaining(Lines, "clz ") == 0);
      CHECK(CountContaining(Lines, "sdiv ") == 1);
    }
    // add rax, 1; mov rdx, rax; sar rdx, 63; idiv rcx (48 83 C0 01, 48 89 C2, 48 C1 FA 3F, 48 F7 F9)
    {
      const auto Lines = Env.CompileDisasm({0x48, 0x83, 0xC0, 0x01, 0x48, 0x89, 0xC2, 0x48, 0xC1, 0xFA, 0x3F, 0x48, 0xF7, 0xF9}, 4);
      CHECK(CountContaining(Lines, "clz ") == 0);
      CHECK(CountContaining(Lines, "sdiv ") == 1);
    }
    // Negative case: mov rdx, rax; add rax, 1; sar rdx, 63; idiv rcx must NOT narrow.
    {
      const auto Lines = Env.CompileDisasm({0x48, 0x89, 0xC2, 0x48, 0x83, 0xC0, 0x01, 0x48, 0xC1, 0xFA, 0x3F, 0x48, 0xF7, 0xF9}, 4);
      CHECK(CountContaining(Lines, "clz ") == 1);
    }
    // Adversarial negative case (non-SRA copy + constant write to RAX):
    // mov r12, rax (49 89 C4); mov rax, 42 (48 C7 C0 2A 00 00 00); mov rdx, r12 (4C 89 E2); sar rdx, 63 (48 C1 FA 3F); idiv rcx (48 F7 F9)
    {
      const auto Lines = Env.CompileDisasm(
        {0x49, 0x89, 0xC4, 0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xE2, 0x48, 0xC1, 0xFA, 0x3F, 0x48, 0xF7, 0xF9}, 5);
      CHECK(CountContaining(Lines, "clz ") == 1);
    }
    // sub rdx, rdx; div rcx (48 29 D2, 48 F7 F1)
    {
      const auto Lines = Env.CompileDisasm({0x48, 0x29, 0xD2, 0x48, 0xF7, 0xF1}, 2);
      CHECK(CountContaining(Lines, "clz ") == 0);
      CHECK(CountContaining(Lines, "udiv ") == 1);
    }
    // sub edx, edx; div rcx (29 D2, 48 F7 F1)
    {
      const auto Lines = Env.CompileDisasm({0x29, 0xD2, 0x48, 0xF7, 0xF1}, 2);
      CHECK(CountContaining(Lines, "clz ") == 0);
      CHECK(CountContaining(Lines, "udiv ") == 1);
    }
    // and edx, 0; div rcx (83 E2 00, 48 F7 F1)
    {
      const auto Lines = Env.CompileDisasm({0x83, 0xE2, 0x00, 0x48, 0xF7, 0xF1}, 2);
      CHECK(CountContaining(Lines, "clz ") == 0);
      CHECK(CountContaining(Lines, "udiv ") == 1);
    }
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("DivColdStub - VIXL execution: unsigned 64-by-64 and 128-by-64 DIV arithmetic and zero taken branches") {
  DivTestEnv Env(/*IsInstCountCI=*/true);
  // div rbx (48 F7 F3)
  const auto Compiled = Env.Compile({0x48, 0xF7, 0xF3}, 1);

  auto VerifyUDiv = [&](uint64_t Upper, uint64_t Lower, uint64_t Divisor, uint32_t NZCV = 0xA000'0000U) {
    const unsigned __int128 Dividend = (static_cast<unsigned __int128>(Upper) << 64) | Lower;
    const uint64_t ExpectedQ = static_cast<uint64_t>(Dividend / Divisor);
    const uint64_t ExpectedR = static_cast<uint64_t>(Dividend % Divisor);

    SimDivState In {.RAX = Lower, .RDX = Upper, .RBX = Divisor, .NZCV = NZCV};
    const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
    INFO("Upper=0x" << std::hex << Upper << " Lower=0x" << Lower << " Divisor=0x" << Divisor << std::dec);
    REQUIRE_FALSE(Res.Trapped);
    CHECK(Res.OutRAX == ExpectedQ);
    CHECK(Res.OutRDX == ExpectedR);
    CHECK(Res.OutRBX == Divisor);
    CHECK(Res.OutNZCV == NZCV);
    CHECK(Res.FinalHostSP == Res.InitialHostSP);
    if (Upper == 0) {
      // Straight-line fast path: zero taken branches!
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.ExecutedInsns == 6);
    } else {
      // Cold stub entered + returned cleanly.
      CHECK(Res.TakenBranches == 2);
    }
  };

  // 64-by-64 unsigned fast path (rdx == 0)
  VerifyUDiv(0, 0, 1, 0xF000'0000U);
  VerifyUDiv(0, 1, 1, 0x0000'0000U);
  VerifyUDiv(0, 100, 7, 0x5000'0000U);
  VerifyUDiv(0, UINT64_MAX, 1, 0xA000'0000U);
  VerifyUDiv(0, UINT64_MAX, 2);
  VerifyUDiv(0, UINT64_MAX, UINT64_MAX);
  VerifyUDiv(0, 0x8000'0000'0000'0000ULL, 3);
  VerifyUDiv(0, 0xDEAD'BEEF'CAFE'BABEULL, 0x1234'5678'9ABC'DEF1ULL);

  // True 128-by-64 unsigned cold stub (rdx != 0, rdx < divisor)
  VerifyUDiv(1, 0, 2, 0xF000'0000U);
  VerifyUDiv(1, UINT64_MAX, 2, 0x5000'0000U);
  VerifyUDiv(1, 0, 3);
  VerifyUDiv(2, UINT64_MAX, 3);
  // Maximum shift = 0 (divisor MSB set)
  VerifyUDiv(0x8000'0000'0000'0000ULL, 0, 0x8000'0000'0000'0001ULL);
  VerifyUDiv(0xFFFF'FFFF'FFFF'FFFEULL, 0xFFFF'FFFF'FFFF'FFFFULL, UINT64_MAX);
  // Near-overflow boundary: quot == UINT64_MAX, rem == 0 and rem == divisor - 1
  for (uint64_t D : std::array<uint64_t, 7> {2ULL, 3ULL, 7ULL, 0x1'0000'0001ULL, 0x8000'0000'0000'0000ULL, 0x8000'0000'FFFF'FFFFULL, UINT64_MAX}) {
    const unsigned __int128 ExactMax = static_cast<unsigned __int128>(UINT64_MAX) * D;
    VerifyUDiv(static_cast<uint64_t>(ExactMax >> 64), static_cast<uint64_t>(ExactMax), D);
    const unsigned __int128 MaxWithRem = ExactMax + (D - 1);
    VerifyUDiv(static_cast<uint64_t>(MaxWithRem >> 64), static_cast<uint64_t>(MaxWithRem), D);
  }
  // Knuth Algorithm D correction edge cases (qhat off by 1 and 2)
  VerifyUDiv(0x7FFF'FFFF'8000'0000ULL, 0, 0x8000'0000'FFFF'FFFFULL);
  VerifyUDiv(0x7FFF'FFFF'FFFF'FFFFULL, 0, 0x8000'0000'FFFF'FFFFULL);
  VerifyUDiv(0x0000'0000'7FFF'FFFFULL, 0, 0x0000'0000'8000'0001ULL);

  // Deterministic stress cases across all normalization shifts (0..62)
  uint64_t State = 0x1234'5678'9ABC'DEF0ULL;
  auto NextU64 = [&]() {
    State ^= State << 13;
    State ^= State >> 7;
    State ^= State << 17;
    return State;
  };
  for (unsigned Shift = 0; Shift <= 62; ++Shift) {
    const uint64_t D = (1ULL << (63 - Shift)) | (NextU64() & ((1ULL << (63 - Shift)) - 1));
    const uint64_t Upper = (NextU64() % (D - 1)) + 1;
    const uint64_t Lower = NextU64();
    VerifyUDiv(Upper, Lower, D);
  }
}

TEST_CASE("DivColdStub - VIXL execution: signed 64-by-64 and 128-by-64 IDIV arithmetic and zero taken branches") {
  DivTestEnv Env(/*IsInstCountCI=*/true);
  // idiv rbx (48 F7 FB)
  const auto Compiled = Env.Compile({0x48, 0xF7, 0xFB}, 1);

  auto VerifySDiv = [&](int64_t Upper, uint64_t Lower, int64_t Divisor, uint32_t NZCV = 0x5000'0000U) {
    const __int128 Dividend = (static_cast<__int128>(Upper) << 64) | Lower;
    const int64_t ExpectedQ = static_cast<int64_t>(Dividend / Divisor);
    const int64_t ExpectedR = static_cast<int64_t>(Dividend % Divisor);
    const bool Is64By64 = (Upper == (static_cast<int64_t>(Lower) >> 63));

    SimDivState In {
      .RAX = Lower,
      .RDX = static_cast<uint64_t>(Upper),
      .RBX = static_cast<uint64_t>(Divisor),
      .NZCV = NZCV,
    };
    const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
    INFO("Upper=0x" << std::hex << static_cast<uint64_t>(Upper) << " Lower=0x" << Lower << " Divisor=0x" << static_cast<uint64_t>(Divisor)
                    << std::dec);
    REQUIRE_FALSE(Res.Trapped);
    CHECK(Res.OutRAX == static_cast<uint64_t>(ExpectedQ));
    CHECK(Res.OutRDX == static_cast<uint64_t>(ExpectedR));
    CHECK(Res.OutRBX == static_cast<uint64_t>(Divisor));
    CHECK(Res.OutNZCV == NZCV);
    CHECK(Res.FinalHostSP == Res.InitialHostSP);
    if (Is64By64) {
      // Straight-line fast path: zero taken branches!
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.ExecutedInsns == 10);
    } else {
      CHECK(Res.TakenBranches == 2);
    }
  };

  constexpr int64_t I64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t I64Max = std::numeric_limits<int64_t>::max();

  // 64-by-64 signed fast path (rdx == rax >> 63)
  auto VerifySDiv64 = [&](int64_t Dividend, int64_t Divisor, uint32_t NZCV = 0x5000'0000U) {
    VerifySDiv(Dividend >> 63, static_cast<uint64_t>(Dividend), Divisor, NZCV);
  };
  VerifySDiv64(0, 1, 0xF000'0000U);
  VerifySDiv64(0, -1, 0x0000'0000U);
  VerifySDiv64(1, 1);
  VerifySDiv64(1, -1);
  VerifySDiv64(-1, 1);
  VerifySDiv64(-1, -1);
  VerifySDiv64(100, 7);
  VerifySDiv64(100, -7);
  VerifySDiv64(-100, 7);
  VerifySDiv64(-100, -7);
  VerifySDiv64(I64Min, 2);
  VerifySDiv64(I64Min, -2);
  VerifySDiv64(I64Min, I64Min);
  VerifySDiv64(I64Min, I64Max);
  VerifySDiv64(I64Max, -1);
  VerifySDiv64(I64Max, I64Min);
  VerifySDiv64(I64Max, I64Max);

  // True 128-by-64 signed cold stub: all 4 sign combinations (+,+), (+,-), (-,+), (-,-)
  // (+,+)
  VerifySDiv(1, 0, 3, 0xF000'0000U);
  VerifySDiv(0, 0x8000'0000'0000'0000ULL, 2); // +2^63 / 2 = +2^62
  // (+,-)
  VerifySDiv(1, 0, -3, 0xA000'0000U);
  VerifySDiv(0, 0x8000'0000'0000'0000ULL, I64Min); // +2^63 / -2^63 = -1, rem = 0
  VerifySDiv(0, 0x8000'0000'0000'0000ULL, -1);     // +2^63 / -1 = INT64_MIN, rem = 0
  // (-,+)
  VerifySDiv(-2, 0, 5, 0x5000'0000U); // -2 * 2^64 / 5 = -0.4 * 2^64 (fits in int64_t)
  VerifySDiv(-1, 0x7FFF'FFFF'FFFF'FFFFULL, 2); // (-2^63 - 1) / 2
  // (-,-)
  VerifySDiv(-2, 0, -5, 0x0000'0000U); // -2 * 2^64 / -5 = +0.4 * 2^64 (fits in int64_t)
  VerifySDiv(-1, 0x7FFF'FFFF'FFFF'FFFFULL, I64Min); // (-2^63 - 1) / -2^63 = +1, rem = -1

  // Exact INT64_MAX and INT64_MIN quotient boundaries in all 4 sign combinations
  for (int64_t D : std::array<int64_t, 8> {2LL, -2LL, 7LL, -7LL, 0x1'0000'0001LL, -0x1'0000'0001LL, I64Max, I64Min}) {
    // Target quotient = INT64_MAX
    {
      const __int128 Prod = static_cast<__int128>(I64Max) * D;
      VerifySDiv(static_cast<int64_t>(Prod >> 64), static_cast<uint64_t>(Prod), D);
      // Add maximum remainder of matching sign
      const __int128 Rem = (D > 0) ? (D - 1) : (D + 1);
      const __int128 WithRem = Prod + Rem;
      VerifySDiv(static_cast<int64_t>(WithRem >> 64), static_cast<uint64_t>(WithRem), D);
    }
    // Target quotient = INT64_MIN
    {
      const __int128 Prod = static_cast<__int128>(I64Min) * D;
      VerifySDiv(static_cast<int64_t>(Prod >> 64), static_cast<uint64_t>(Prod), D);
      // Add maximum remainder of matching sign (sign of Prod is opposite of D)
      const __int128 Rem = (D > 0) ? -(D - 1) : (-static_cast<__int128>(D) - 1);
      const __int128 WithRem = Prod + Rem;
      VerifySDiv(static_cast<int64_t>(WithRem >> 64), static_cast<uint64_t>(WithRem), D);
    }
  }

  // Deterministic stress suite across all 4 sign combinations and shift widths
  uint64_t State = 0xCAFE'BABE'DEAD'BEEFULL;
  auto NextU64 = [&]() {
    State ^= State << 13;
    State ^= State >> 7;
    State ^= State << 17;
    return State;
  };
  for (int i = 0; i < 64; ++i) {
    const bool NegQ = (i & 1) != 0;
    const bool NegD = (i & 2) != 0;
    const unsigned Shift = static_cast<unsigned>(i % 62);
    const uint64_t AbsD = std::max<uint64_t>(2ULL, (1ULL << (62 - Shift)) | (NextU64() & ((1ULL << (62 - Shift)) - 1)));
    const int64_t D = NegD ? -static_cast<int64_t>(AbsD) : static_cast<int64_t>(AbsD);
    const uint64_t AbsQ = (NextU64() & 0x7FFF'FFFF'FFFF'FFFFULL) | 0x4000'0000'0000'0000ULL;
    const int64_t Q = NegQ ? -static_cast<int64_t>(AbsQ) : static_cast<int64_t>(AbsQ);
    const uint64_t AbsR = NextU64() % AbsD;
    const __int128 Prod = static_cast<__int128>(Q) * D;
    const __int128 Rem = (Prod < 0) ? -static_cast<__int128>(AbsR) : static_cast<__int128>(AbsR);
    const __int128 Dividend = Prod + Rem;
    VerifySDiv(static_cast<int64_t>(Dividend >> 64), static_cast<uint64_t>(Dividend), D);
  }
}

TEST_CASE("DivColdStub - VIXL #DE traps preserve guest registers, host SP, NZCV, and exact RIP") {
  DivTestEnv Env(/*IsInstCountCI=*/true);

  SECTION("Constant divisors still trap on zero and INT64_MIN / -1 after a proven extension") {
    // mov edx, 0; mov ebx, 0; div rbx
    const auto Zero = Env.Compile({0xBA, 0, 0, 0, 0, 0xBB, 0, 0, 0, 0, 0x48, 0xF7, 0xF3}, 3);
    SimDivState In {.RAX = 42, .RDX = 0, .RBX = 0, .NZCV = 0x5000'0000U};
    CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Zero.CompiledCode, In), In, Env.CodeRIP() + 10);

    // cqo; mov rbx, -1; idiv rbx
    const auto Overflow = Env.Compile({0x48, 0x99, 0x48, 0xC7, 0xC3, 0xFF, 0xFF, 0xFF, 0xFF, 0x48, 0xF7, 0xFB}, 3);
    SimDivState Min {.RAX = 1ULL << 63, .RDX = ~0ULL, .RBX = ~0ULL, .NZCV = 0xA000'0000U};
    CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Overflow.CompiledCode, Min), Min, Env.CodeRIP() + 9);
  }

  SECTION("Unsigned DIV #DE traps (hot zero-divisor, cold zero-divisor, overflow)") {
    // div rbx (48 F7 F3)
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xF3}, 1);

    for (uint32_t NZCV : {0x0000'0000U, 0x5000'0000U, 0xA000'0000U, 0xF000'0000U}) {
      // Hot-path divide by zero (rdx == 0, divisor == 0)
      {
        SimDivState In {.RAX = 0x1122'3344'5566'7788ULL, .RDX = 0, .RBX = 0, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // Cold-path divide by zero (rdx != 0, divisor == 0)
      {
        SimDivState In {.RAX = 0x1122'3344'5566'7788ULL, .RDX = 1, .RBX = 0, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // Unsigned overflow: rdx == divisor (quot == 2^64)
      {
        SimDivState In {.RAX = 0, .RDX = 1, .RBX = 1, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      {
        SimDivState In {.RAX = 0x1234ULL, .RDX = 0x8000'0000'0000'0000ULL, .RBX = 0x8000'0000'0000'0000ULL, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // Unsigned overflow: rdx > divisor
      {
        SimDivState In {.RAX = UINT64_MAX, .RDX = UINT64_MAX, .RBX = 2, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
    }
  }

  SECTION("Signed IDIV #DE traps (hot zero-divisor, INT64_MIN/-1, cold zero-divisor, pre- and post-Divllu overflow)") {
    // idiv rbx (48 F7 FB)
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xFB}, 1);
    constexpr uint64_t I64MinU = 0x8000'0000'0000'0000ULL;

    for (uint32_t NZCV : {0x0000'0000U, 0x5000'0000U, 0xA000'0000U, 0xF000'0000U}) {
      // Hot-path divide by zero (positive and negative 64-bit dividend)
      {
        SimDivState In {.RAX = 42, .RDX = 0, .RBX = 0, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      {
        SimDivState In {.RAX = static_cast<uint64_t>(-42LL), .RDX = ~0ULL, .RBX = 0, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // Hot-path INT64_MIN / -1
      {
        SimDivState In {.RAX = I64MinU, .RDX = ~0ULL, .RBX = ~0ULL, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // Cold-path divide by zero (rdx != rax >> 63)
      {
        SimDivState In {.RAX = 0x1234, .RDX = 5, .RBX = 0, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // Cold-path EmitDivllu early overflow (AbsUpper >= AbsDivisor): +2^64 / 1 and -2^127 / -2^63
      {
        SimDivState In {.RAX = 0, .RDX = 1, .RBX = 1, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      {
        SimDivState In {.RAX = 0, .RDX = I64MinU, .RBX = I64MinU, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // Cold-path post-EmitDivllu signed overflow (tbnz TMP1, #63 -> restores Quotient/Remainder/SP/NZCV!):
      // quot == INT64_MAX + 1 = +2^63: (+2^63) / 1 and (-2^126) / (-2^63)
      {
        SimDivState In {.RAX = I64MinU, .RDX = 0, .RBX = 1, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      {
        SimDivState In {.RAX = 0, .RDX = 0xC000'0000'0000'0000ULL, .RBX = I64MinU, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // quot == INT64_MIN - 1 = -(2^63 + 1): (+2^63 + 1) / -1 and (-2^63 - 1) / 1
      {
        SimDivState In {.RAX = I64MinU + 1, .RDX = 0, .RBX = ~0ULL, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      {
        SimDivState In {.RAX = 0x7FFF'FFFF'FFFF'FFFFULL, .RDX = ~0ULL, .RBX = 1, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      // -2 * 2^64 / 3 and -2 * 2^64 / -3 have |quotient| = 2/3 * 2^64 > 2^63 (post-EmitDivllu signed overflow!)
      {
        SimDivState In {.RAX = 0, .RDX = static_cast<uint64_t>(-2LL), .RBX = 3, .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
      {
        SimDivState In {.RAX = 0, .RDX = static_cast<uint64_t>(-2LL), .RBX = static_cast<uint64_t>(-3LL), .NZCV = NZCV};
        CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
      }
    }
  }

  SECTION("Post-EmitDivllu overflow restores RAX/RDX even when inputs come from non-RAX/RDX registers") {
    // mov rax, r8; mov rdx, r9; idiv rbx (4C 89 C0, 4C 89 CA, 48 F7 FB)
    // Allows RA to allocate Quotient/Remainder directly to SRA x4/x5 (RAX/RDX); stp/ldp must restore them on #DE!
    const auto Compiled = Env.Compile({0x4C, 0x89, 0xC0, 0x4C, 0x89, 0xCA, 0x48, 0xF7, 0xFB}, 3);
    constexpr uint64_t ExpectedDivRIP = 6; // after 3 + 3 bytes of mov

    SimDivState In {
      .RAX = 0xAAAA'AAAA'AAAA'AAAAULL,
      .RDX = 0xBBBB'BBBB'BBBB'BBBBULL,
      .RBX = 1,
      .R8 = 0x8000'0000'0000'0000ULL, // +2^63 / 1 -> post-EmitDivllu signed overflow!
      .R9 = 0,
      .NZCV = 0xF000'0000U,
    };
    const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
    REQUIRE(Res.Trapped);
    CHECK(Res.FaultData.Signal == FEXCore::Core::FAULT_SIGFPE);
    CHECK(Res.FaultData.TrapNo == FEXCore::X86State::X86_TRAPNO_DE);
    CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, Res.TrapPC) == Env.CodeRIP() + ExpectedDivRIP);
    CHECK(Res.OutNZCV == In.NZCV);
    CHECK(Res.FinalHostSP == Res.InitialHostSP);
    // Before idiv executed, mov rax, r8 and mov rdx, r9 had already committed RAX=R8 and RDX=R9.
    CHECK(Res.OutRAX == In.R8);
    CHECK(Res.OutRDX == In.R9);
  }

  SECTION("Multiple 64-bit divides in one block report distinct exact guest RIPs on #DE") {
    // div rbx (offset 0, 3 bytes); idiv rcx (offset 3, 3 bytes)
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xF3, 0x48, 0xF7, 0xF9}, 2);

    // First div traps (cold overflow) -> RIP == CodeRIP() + 0
    {
      SimDivState In {.RAX = 0, .RDX = 10, .RBX = 5, .RCX = 2, .NZCV = 0xA000'0000U};
      CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
    }
    // First div succeeds (128-by-64), second idiv traps (cold signed overflow) -> RIP == CodeRIP() + 3
    {
      // After div rbx: (1<<64) / 2 = 0x8000'0000'0000'0000, rem = 0 -> RAX = 2^63, RDX = 0.
      // Then idiv rcx with rcx = 1: (+2^63) / 1 overflows INT64_MAX!
      SimDivState In {.RAX = 0, .RDX = 1, .RBX = 2, .RCX = 1, .NZCV = 0x5000'0000U};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE(Res.Trapped);
      CHECK(Res.FaultData.Signal == FEXCore::Core::FAULT_SIGFPE);
      CHECK(Res.FaultData.TrapNo == FEXCore::X86State::X86_TRAPNO_DE);
      CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, Res.TrapPC) == Env.CodeRIP() + 3);
      CHECK(Res.OutNZCV == In.NZCV);
      CHECK(Res.FinalHostSP == Res.InitialHostSP);
      CHECK(Res.OutRAX == 0x8000'0000'0000'0000ULL);
      CHECK(Res.OutRDX == 0);
    }
    // Both succeed (hot 64-by-64 then hot 64-by-64) -> zero taken branches!
    {
      SimDivState In {.RAX = 100, .RDX = 0, .RBX = 5, .RCX = 4, .NZCV = 0xA000'0000U};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.OutRAX == 5);
      CHECK(Res.OutRDX == 0);
      CHECK(Res.OutNZCV == In.NZCV);
    }
  }
}

TEST_CASE("DivColdStub - Register aliasing (div/idiv rax, rdx, rsp) across hot, cold, and #DE paths") {
  DivTestEnv Env(/*IsInstCountCI=*/true);

  SECTION("div rax (48 F7 F0)") {
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xF0}, 1);
    // Hot 64-by-64: rax / rax = 1, rem = 0
    {
      SimDivState In {.RAX = 12345, .RDX = 0};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.OutRAX == 1);
      CHECK(Res.OutRDX == 0);
    }
    // Cold 128-by-64: (rdx:rax) / rax where 0 < rdx < rax
    {
      const uint64_t Rax = 0x8000'0000'0000'0003ULL;
      const uint64_t Rdx = 0x4000'0000'0000'0001ULL;
      const unsigned __int128 Dividend = (static_cast<unsigned __int128>(Rdx) << 64) | Rax;
      SimDivState In {.RAX = Rax, .RDX = Rdx};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 2);
      CHECK(Res.OutRAX == static_cast<uint64_t>(Dividend / Rax));
      CHECK(Res.OutRDX == static_cast<uint64_t>(Dividend % Rax));
    }
    // #DE trap: rax == 0 (both hot and cold)
    {
      SimDivState In {.RAX = 0, .RDX = 0};
      CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
    }
    {
      SimDivState In {.RAX = 0, .RDX = 7};
      CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
    }
  }

  SECTION("div rdx (48 F7 F2)") {
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xF2}, 1);
    // Always #DE: if rdx == 0 then divide-by-zero; if rdx > 0 then rdx >= rdx (overflow)!
    for (uint64_t Rdx : std::array<uint64_t, 4> {0ULL, 1ULL, 0x8000'0000'0000'0000ULL, UINT64_MAX}) {
      SimDivState In {.RAX = 0x1234'5678ULL, .RDX = Rdx};
      CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
    }
  }

  SECTION("div rsp (48 F7 F4)") {
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xF4}, 1);
    // Hot 64-by-64
    {
      SimDivState In {.RAX = 1000, .RDX = 0, .RSP = 7};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.OutRAX == 142);
      CHECK(Res.OutRDX == 6);
      CHECK(Res.OutRSP == 7);
    }
    // Cold 128-by-64
    {
      const uint64_t Rsp = 0x0000'7FFF'1234'5678ULL;
      const uint64_t Rdx = 0x0000'0000'0000'0123ULL;
      const uint64_t Rax = 0xDEAD'BEEF'CAFE'BABEULL;
      const unsigned __int128 Dividend = (static_cast<unsigned __int128>(Rdx) << 64) | Rax;
      SimDivState In {.RAX = Rax, .RDX = Rdx, .RSP = Rsp};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 2);
      CHECK(Res.OutRAX == static_cast<uint64_t>(Dividend / Rsp));
      CHECK(Res.OutRDX == static_cast<uint64_t>(Dividend % Rsp));
      CHECK(Res.OutRSP == Rsp);
      CHECK(Res.FinalHostSP == Res.InitialHostSP);
    }
  }

  SECTION("idiv rax (48 F7 F8)") {
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xF8}, 1);
    // Hot 64-by-64 (positive and negative)
    {
      SimDivState In {.RAX = 777, .RDX = 0};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.OutRAX == 1);
      CHECK(Res.OutRDX == 0);
    }
    {
      SimDivState In {.RAX = static_cast<uint64_t>(-777LL), .RDX = ~0ULL};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.OutRAX == 1);
      CHECK(Res.OutRDX == 0);
    }
    // Cold 128-by-64: (rdx:rax) / rax
    {
      const int64_t Rax = -0x4000'0000'0000'0003LL;
      const int64_t Rdx = 0x1000'0000'0000'0001LL;
      const __int128 Dividend = (static_cast<__int128>(Rdx) << 64) | static_cast<uint64_t>(Rax);
      SimDivState In {.RAX = static_cast<uint64_t>(Rax), .RDX = static_cast<uint64_t>(Rdx)};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 2);
      CHECK(Res.OutRAX == static_cast<uint64_t>(static_cast<int64_t>(Dividend / Rax)));
      CHECK(Res.OutRDX == static_cast<uint64_t>(static_cast<int64_t>(Dividend % Rax)));
    }
    // #DE trap: rax == 0
    {
      SimDivState In {.RAX = 0, .RDX = 1};
      CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
    }
  }

  SECTION("idiv rdx (48 F7 FA)") {
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xFA}, 1);
    // Hot 64-by-64: rdx == -1 and rax < 0 (e.g. -42 / -1 = +42, rem = 0)
    {
      SimDivState In {.RAX = static_cast<uint64_t>(-42LL), .RDX = ~0ULL};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.OutRAX == 42);
      CHECK(Res.OutRDX == 0);
    }
    // Hot 64-by-64 #DE: rdx == -1, rax == INT64_MIN -> INT64_MIN / -1
    {
      SimDivState In {.RAX = 0x8000'0000'0000'0000ULL, .RDX = ~0ULL};
      CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
    }
    // Cold 128-by-64 #DE: rdx == 1 -> (+2^64 + rax) / 1 overflows!
    {
      SimDivState In {.RAX = 5, .RDX = 1};
      CheckDivideErrorTrap(Env, RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In), In, Env.CodeRIP());
    }
    // Cold 128-by-64 valid: rdx == -1, rax == 0x7FFF... (-2^63 - 1) / -1 overflows (+2^63 + 1),
    // while rdx == -1, rax == 0x8000'0000'0000'0001 -> hot path (-2^63 + 1) / -1 = INT64_MAX!
    {
      SimDivState In {.RAX = 0x8000'0000'0000'0001ULL, .RDX = ~0ULL};
      const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
      REQUIRE_FALSE(Res.Trapped);
      CHECK(Res.TakenBranches == 0);
      CHECK(Res.OutRAX == 0x7FFF'FFFF'FFFF'FFFFULL);
      CHECK(Res.OutRDX == 0);
    }
  }

  SECTION("idiv rsp (48 F7 FC)") {
    const auto Compiled = Env.Compile({0x48, 0xF7, 0xFC}, 1);
    const int64_t Rsp = -0x0000'7FFF'1234'5678LL;
    const int64_t Rdx = 0x0000'0000'0000'0042LL;
    const uint64_t Rax = 0x1122'3344'5566'7788ULL;
    const __int128 Dividend = (static_cast<__int128>(Rdx) << 64) | Rax;
    SimDivState In {.RAX = Rax, .RDX = static_cast<uint64_t>(Rdx), .RSP = static_cast<uint64_t>(Rsp)};
    const auto Res = RunCompiledBlockInVixl(Env, Compiled.CompiledCode, In);
    REQUIRE_FALSE(Res.Trapped);
    CHECK(Res.TakenBranches == 2);
    CHECK(Res.OutRAX == static_cast<uint64_t>(static_cast<int64_t>(Dividend / Rsp)));
    CHECK(Res.OutRDX == static_cast<uint64_t>(static_cast<int64_t>(Dividend % Rsp)));
    CHECK(Res.OutRSP == static_cast<uint64_t>(Rsp));
    CHECK(Res.FinalHostSP == Res.InitialHostSP);
  }
}

TEST_CASE("DivColdStub - End-to-end ExecuteThread for NarrowUpper idioms and 128-by-64 paths") {
  DivTestEnv Env(/*IsInstCountCI=*/false);
  auto* Frame = Env.Thread->CurrentFrame;

  // mov rdx, rax; sar rdx, 63; idiv rcx; ret
  {
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = static_cast<uint64_t>(-123456789LL);
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0xDEAD'BEEFULL;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1000;
    Env.RunGuest({0x48, 0x89, 0xC2, 0x48, 0xC1, 0xFA, 0x3F, 0x48, 0xF7, 0xF9, 0xC3});
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(-123456LL));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == static_cast<uint64_t>(-789LL));
  }

  // Negative case: mov rdx, rax; add rax, 1; sar rdx, 63; idiv rcx; ret
  // Start with rax = -1 -> rdx becomes -1 (via sar), rax becomes 0 -> dividend is (-1<<64)|0 = -2^64, div by 2 = -2^63 (INT64_MIN)!
  {
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = ~0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 2;
    Env.RunGuest({0x48, 0x89, 0xC2, 0x48, 0x83, 0xC0, 0x01, 0x48, 0xC1, 0xFA, 0x3F, 0x48, 0xF7, 0xF9, 0xC3});
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x8000'0000'0000'0000ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == 0);
  }

  // sub rdx, rdx; div rcx; ret
  {
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFF'FFFF'FFFFULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x1234'5678'9ABC'DEF0ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 10;
    Env.RunGuest({0x48, 0x29, 0xD2, 0x48, 0xF7, 0xF1, 0xC3});
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == UINT64_MAX / 10);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == UINT64_MAX % 10);
  }

  // and edx, 0; div rcx; ret (32-bit zeroing clears upper 32 bits of RDX too)
  {
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 9876543210ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0xFFFF'FFFF'FFFF'FFFFULL;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 97;
    Env.RunGuest({0x83, 0xE2, 0x00, 0x48, 0xF7, 0xF1, 0xC3});
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 9876543210ULL / 97);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == 9876543210ULL % 97);
  }
}
#endif
