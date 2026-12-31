// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/IRValidation.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <charconv>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

namespace {
constexpr uint64_t EFLAGS_ARITH_MASK = 0x8D5ULL; // CF | PF | AF | ZF | SF | OF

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
    return {0, UINT64_MAX, true, false};
  }
};

#ifdef VIXL_DISASSEMBLER
struct BackedgeLoop {
  size_t StartIdx {};
  size_t BranchIdx {};
};

fextl::vector<BackedgeLoop> FindBackwardLoops(const fextl::vector<fextl::string>& Lines) {
  fextl::vector<BackedgeLoop> Loops;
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
    // Skip out-of-line cold-stub return branches (`b #-0x...` jumping right after a forward `cbnz`/`tbnz` guard).
    if (Line.find("b ") != std::string_view::npos && Target > 0 &&
        (Lines[Target - 1].find("cbnz") != std::string_view::npos || Lines[Target - 1].find("tbnz") != std::string_view::npos) &&
        Lines[Target - 1].find("#+0x") != std::string_view::npos) {
      continue;
    }
    Loops.push_back({Target, i});
  }
  return Loops;
}

size_t CountInRange(const fextl::vector<fextl::string>& Lines, size_t Start, size_t EndInclusive, std::string_view Needle) {
  size_t Count = 0;
  for (size_t i = Start; i <= EndInclusive && i < Lines.size(); ++i) {
    if (Lines[i].find(Needle) != std::string_view::npos) {
      ++Count;
    }
  }
  return Count;
}

size_t CountAll(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  if (Lines.empty()) {
    return 0;
  }
  return CountInRange(Lines, 0, Lines.size() - 1, Needle);
}

bool HasStackSpill(const fextl::vector<fextl::string>& Lines) {
  for (const auto& Line : Lines) {
    if (Line.find("sub sp, sp") != std::string_view::npos || Line.find(", [sp") != std::string_view::npos) {
      return true;
    }
  }
  return false;
}
#endif

struct FullRegState {
  uint64_t RAX = 0;
  uint64_t RCX = 0;
  uint64_t RDX = 0;
  uint64_t RBX = 0;
  uint64_t RDI = 0;
  uint64_t RSI = 0;
  uint64_t R8 = 0;
  uint64_t R9 = 0;
  uint64_t R10 = 0;
  uint64_t R11 = 0;
  uint64_t EFLAGS = 0;
  std::array<std::array<uint64_t, 4>, 16> YMM {};
};

struct FaultCaptureResult {
  bool Faulted = false;
  uint64_t FaultHostPC = 0;
  uint64_t RestoredRIP = 0;
  uint64_t RAX = 0;
  uint64_t RCX = 0;
  uint64_t RSI = 0;
  uint64_t RDI = 0;
};

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
sigjmp_buf g_FaultJmp;
volatile sig_atomic_t g_InFaultTest = 0;
uint64_t g_FaultHostPC = 0;
std::array<uint64_t, 31> g_FaultRegs {};
#ifdef VIXL_SIMULATOR
vixl::aarch64::Simulator* g_ActiveSim = nullptr;
#endif

void TestSigSegvHandler(int, siginfo_t*, void* UContext) {
  if (!g_InFaultTest) {
    ::_exit(139);
  }
#ifdef VIXL_SIMULATOR
  if (g_ActiveSim) {
    g_FaultHostPC = reinterpret_cast<uint64_t>(g_ActiveSim->ReadPc());
    for (unsigned r = 0; r < 31; ++r) {
      g_FaultRegs[r] = static_cast<uint64_t>(g_ActiveSim->ReadXRegister(r));
    }
  }
#elif defined(ARCHITECTURE_arm64) && defined(__linux__)
  const auto* UC = static_cast<const ucontext_t*>(UContext);
  g_FaultHostPC = UC->uc_mcontext.pc;
  for (unsigned r = 0; r < 31; ++r) {
    g_FaultRegs[r] = UC->uc_mcontext.regs[r];
  }
#else
  (void)UContext;
#endif
  g_InFaultTest = 0;
  ::siglongjmp(g_FaultJmp, 1);
}
#endif

struct TestOptions {
  bool O0 = false;
  bool EnableAVX = true;
  bool Disassemble = false;
  bool PreferZVAForVZero = false;
};

struct TestEnv {
  size_t PageSize = 4096;
  uint64_t SentinelStopRIP = 0x0000'DEAD'BEEF'0000ULL;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;

  // Layout of Mem (6 pages):
  //   [0]: CodePage (RW)
  //   [1]: StackPage (RW)
  //   [2]: PageA (RW, PageSize)
  //   [3]: PageB (RW, PageSize)
  //   [4]: PageC (RW, PageSize, immediately before GuardPage)
  //   [5]: GuardPage (PROT_NONE)
  uint8_t* Mem {};
  size_t TotalMemSize = 0;
  size_t CodeCursor = 0;

  explicit TestEnv(TestOptions Opts = {}) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * 6;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, Opts.O0 ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    if (Opts.Disassemble) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAPFLG = false;
    HostFeatures.PreferZVAForVZero = Opts.PreferZVAForVZero;
    HostFeatures.SVEVectorLengthInBytes = 0;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.SupportsAVX = Opts.EnableAVX;

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 4);
    REQUIRE(::mprotect(Mem + PageSize * 5, PageSize, PROT_NONE) == 0);

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(true);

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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~TestEnv() {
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

  uint8_t* PageA() const {
    return Mem + PageSize * 2;
  }
  uint8_t* PageB() const {
    return Mem + PageSize * 3;
  }
  uint8_t* PageC() const {
    return Mem + PageSize * 4;
  }
  uint8_t* GuardPage() const {
    return Mem + PageSize * 5;
  }
  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(Mem + PageSize + PageSize / 2);
  }

  uint64_t StageCode(const fextl::vector<uint8_t>& Bytes) {
    const size_t Slot = (Bytes.size() + 127) & ~size_t {127};
    REQUIRE(Slot <= PageSize);
    if (CodeCursor + Slot > PageSize) {
      CTX->ClearCodeCache(Thread);
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
      CodeCursor = 0;
      std::memset(Mem, 0xCC, PageSize);
    }
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += Slot;
    std::memset(Dst, 0xCC, Slot);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  uint32_t GetIRUnrollFactor(const fextl::vector<uint8_t>& Bytes) {
    using namespace FEXCore::IR;
    const uint64_t RIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Res = Impl()->GenerateIR(Thread, RIP, false, 256);
    REQUIRE(Res.IRView.has_value());
    const auto& IR = *Res.IRView;

    struct SelfLoopInfo {
      uint32_t GuestEntryOffset = 0;
      uint32_t GuestOpcodes = 0;
      uint32_t GPRFixedWrites = 0;
    };
    fextl::vector<SelfLoopInfo> SelfLoops;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
      if (BlockOp->Last == BlockOp->Begin) {
        continue;
      }
      auto LastIt = IR.at(BlockOp->Last);
      --LastIt;
      auto [TermNode, TermHeader] = LastIt();
      if (TermHeader->Op != OP_CONDJUMP) {
        continue;
      }
      const auto* CJ = TermHeader->C<IROp_CondJump>();
      const bool TrueSelf = !CJ->TrueBlock.IsInvalid() && IR.GetNode(CJ->TrueBlock) == BlockNode;
      const bool FalseSelf = !CJ->FalseBlock.IsInvalid() && IR.GetNode(CJ->FalseBlock) == BlockNode;
      if (TrueSelf == FalseSelf) {
        continue;
      }
      uint32_t GuestOps = 0;
      uint32_t GPRWrites = 0;
      for (auto [Node, Header] : IR.GetCode(BlockNode)) {
        if (Header->Op == OP_GUESTOPCODE) {
          ++GuestOps;
        } else if (Header->Op != OP_LOADREGISTER && PhysicalRegister(Node).AsRegClass() == RegClass::GPRFixed) {
          ++GPRWrites;
        }
      }
      SelfLoops.push_back({BlockOp->GuestEntryOffset, GuestOps, GPRWrites});
    }

    uint32_t Factor = 1;
    for (size_t i = 0; i + 1 < SelfLoops.size(); ++i) {
      if (SelfLoops[i].GuestEntryOffset != 0 && SelfLoops[i].GuestEntryOffset == SelfLoops[i + 1].GuestEntryOffset) {
        if (SelfLoops[i + 1].GuestOpcodes > 0 && SelfLoops[i].GuestOpcodes % SelfLoops[i + 1].GuestOpcodes == 0) {
          Factor = SelfLoops[i].GuestOpcodes / SelfLoops[i + 1].GuestOpcodes;
          break;
        }
        if (SelfLoops[i + 1].GPRFixedWrites > 0 && SelfLoops[i].GPRFixedWrites % SelfLoops[i + 1].GPRFixedWrites == 0) {
          Factor = SelfLoops[i].GPRFixedWrites / SelfLoops[i + 1].GPRFixedWrites;
          break;
        }
      }
    }

    Thread->OpDispatcher->DelayedDisownBuffer();
    return Factor;
  }

#ifdef VIXL_DISASSEMBLER
  const fextl::vector<fextl::string>& CompileAndDisassemble(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Capture.Compile(*CTX, Thread, RIP, 256);
    return Capture.Lines;
  }
#endif

  FullRegState Execute(uint64_t GuestRIP, const FullRegState& In) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));

    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = In.R8;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = In.R9;
    Frame->State.gregs[FEXCore::X86State::REG_R10] = In.R10;
    Frame->State.gregs[FEXCore::X86State::REG_R11] = In.R11;
    for (size_t i = 0; i < In.YMM.size(); ++i) {
      Frame->State.xmm.sse.data[i][0] = In.YMM[i][0];
      Frame->State.xmm.sse.data[i][1] = In.YMM[i][1];
      Frame->State.avx_high[i][0] = In.YMM[i][2];
      Frame->State.avx_high[i][1] = In.YMM[i][3];
    }
    Frame->AvxHighDirtyMask = 0xFFFF;
    Frame->State.rip = GuestRIP;

    CTX->ExecuteThread(Thread);

    FullRegState Out {};
    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    Out.RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX];
    Out.RDX = Frame->State.gregs[FEXCore::X86State::REG_RDX];
    Out.RBX = Frame->State.gregs[FEXCore::X86State::REG_RBX];
    Out.RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI];
    Out.RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI];
    Out.R8 = Frame->State.gregs[FEXCore::X86State::REG_R8];
    Out.R9 = Frame->State.gregs[FEXCore::X86State::REG_R9];
    Out.R10 = Frame->State.gregs[FEXCore::X86State::REG_R10];
    Out.R11 = Frame->State.gregs[FEXCore::X86State::REG_R11];
    Out.EFLAGS = Impl()->ReconstructCompactedEFLAGS(Thread, false, nullptr, 0) & EFLAGS_ARITH_MASK;
    for (size_t i = 0; i < Out.YMM.size(); ++i) {
      Out.YMM[i][0] = Frame->State.xmm.sse.data[i][0];
      Out.YMM[i][1] = Frame->State.xmm.sse.data[i][1];
      Out.YMM[i][2] = Frame->State.avx_high[i][0];
      Out.YMM[i][3] = Frame->State.avx_high[i][1];
    }
    return Out;
  }

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
  FaultCaptureResult ExecuteExpectingSegfault(uint64_t GuestRIP, const FullRegState& In) {
    CTX->CompileRIP(Thread, GuestRIP);

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    for (size_t i = 0; i < In.YMM.size(); ++i) {
      Frame->State.xmm.sse.data[i][0] = In.YMM[i][0];
      Frame->State.xmm.sse.data[i][1] = In.YMM[i][1];
      Frame->State.avx_high[i][0] = In.YMM[i][2];
      Frame->State.avx_high[i][1] = In.YMM[i][3];
    }
    Frame->AvxHighDirtyMask = 0xFFFF;
    Frame->State.rip = GuestRIP;

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();

    struct sigaction SA {};
    struct sigaction OldSA {};
    SA.sa_sigaction = TestSigSegvHandler;
    SA.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&SA.sa_mask);
    REQUIRE(::sigaction(SIGSEGV, &SA, &OldSA) == 0);

    FaultCaptureResult Res {};
    g_FaultHostPC = 0;
    g_FaultRegs.fill(0);

    if (::sigsetjmp(g_FaultJmp, 1) == 0) {
      g_InFaultTest = 1;
#ifdef VIXL_SIMULATOR
      vixl::aarch64::Decoder Decoder;
      vixl::aarch64::Simulator Sim(&Decoder);
      Sim.DisableGCSCheck();
      g_ActiveSim = &Sim;
      Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
      Sim.WriteXRegister(1, 0);
      Sim.WriteXRegister(30, reinterpret_cast<int64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
      Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(SigCfg.DispatcherBegin));
      g_ActiveSim = nullptr;
#else
      CTX->ExecuteThread(Thread);
#endif
      g_InFaultTest = 0;
    } else {
#ifdef VIXL_SIMULATOR
      g_ActiveSim = nullptr;
#endif
      Res.Faulted = true;
      Res.FaultHostPC = g_FaultHostPC;
      Res.RestoredRIP = CTX->RestoreRIPFromHostPC(Thread, g_FaultHostPC);
      auto ReadGuestGPR = [&](uint32_t GuestReg) -> uint64_t {
        if (GuestReg < SigCfg.SRAGPRCount) {
          return g_FaultRegs[SigCfg.SRAGPRMapping[GuestReg]];
        }
        return Frame->State.gregs[GuestReg];
      };
      Res.RAX = ReadGuestGPR(FEXCore::X86State::REG_RAX);
      Res.RCX = ReadGuestGPR(FEXCore::X86State::REG_RCX);
      Res.RSI = ReadGuestGPR(FEXCore::X86State::REG_RSI);
      Res.RDI = ReadGuestGPR(FEXCore::X86State::REG_RDI);
    }

    REQUIRE(::sigaction(SIGSEGV, &OldSA, nullptr) == 0);
    return Res;
  }
#endif
};

void CheckStatesMatch(const FullRegState& Got, const FullRegState& Ref) {
  CHECK(Got.RAX == Ref.RAX);
  CHECK(Got.RCX == Ref.RCX);
  CHECK(Got.RDX == Ref.RDX);
  CHECK(Got.RBX == Ref.RBX);
  CHECK(Got.RDI == Ref.RDI);
  CHECK(Got.RSI == Ref.RSI);
  CHECK(Got.R8 == Ref.R8);
  CHECK(Got.R9 == Ref.R9);
  CHECK(Got.R10 == Ref.R10);
  CHECK(Got.R11 == Ref.R11);
  CHECK((Got.EFLAGS & EFLAGS_ARITH_MASK) == (Ref.EFLAGS & EFLAGS_ARITH_MASK));
  for (size_t i = 0; i < Got.YMM.size(); ++i) {
    for (size_t lane = 0; lane < 4; ++lane) {
      CHECK(Got.YMM[i][lane] == Ref.YMM[i][lane]);
    }
  }
}

FullRegState MakeDirtyYmmState() {
  FullRegState S {};
  for (size_t i = 0; i < S.YMM.size(); ++i) {
    S.YMM[i][0] = 0x1111'0000'0000'0000ULL | (i * 0x101ULL + 1);
    S.YMM[i][1] = 0x2222'0000'0000'0000ULL | (i * 0x203ULL + 2);
    S.YMM[i][2] = 0xDEAD'BEEF'0000'0000ULL | (i * 0x305ULL + 3);
    S.YMM[i][3] = 0xCAFE'BABE'0000'0000ULL | (i * 0x407ULL + 4);
  }
  return S;
}

void FillFloatData(uint8_t* Buf, size_t NumFloats, float Base, float Step) {
  auto* F = reinterpret_cast<float*>(Buf);
  for (size_t i = 0; i < NumFloats; ++i) {
    F[i] = Base + static_cast<float>(i % 29) * Step;
  }
}

void FillPatternBytes(uint8_t* Buf, size_t Bytes, uint64_t Seed) {
  auto* W = reinterpret_cast<uint64_t*>(Buf);
  uint64_t X = Seed;
  for (size_t i = 0; i < Bytes / sizeof(uint64_t); ++i) {
    X ^= X << 13;
    X ^= X >> 7;
    X ^= X << 17;
    W[i] = X;
  }
}
} // namespace

TEST_CASE("LoopUnrollPass - direct constant NEQ limit checks (positive, negative cmn, countdown, wraparound)") {
  // nop; .loop: add rax, rcx; add rcx, 1; cmp rcx, 64; jne .loop; ret
  const fextl::vector<uint8_t> ConstNeqUp64 = {
    0x90, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x01, 0x48, 0x83, 0xF9, 0x40, 0x75, 0xF3, 0xC3,
  };
  // nop; .loop: add eax, ecx; add ecx, 4; cmp ecx, 8; jne .loop; ret  (exercises wraparound starts > 8)
  const fextl::vector<uint8_t> ConstNeqWrap32 = {
    0x90, 0x01, 0xC8, 0x83, 0xC1, 0x04, 0x83, 0xF9, 0x08, 0x75, 0xF6, 0xC3,
  };
  // nop; .loop: xor eax, ecx; add ecx, 1; cmp ecx, -4; jne .loop; ret  (negative bound -> cmn w?, #0x8)
  const fextl::vector<uint8_t> ConstNeqNeg32 = {
    0x90, 0x31, 0xC8, 0x83, 0xC1, 0x01, 0x83, 0xF9, 0xFC, 0x75, 0xF6, 0xC3,
  };
  // nop; .loop: add rax, rcx; sub rcx, 1; cmp rcx, 16; jne .loop; ret  (countdown -> cmp x?, #0x14; b.hi)
  const fextl::vector<uint8_t> ConstNeqDown64 = {
    0x90, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01, 0x48, 0x83, 0xF9, 0x10, 0x75, 0xF3, 0xC3,
  };
  // nop; .loop: add eax, ecx; sub ecx, 4; cmp ecx, -12; jne .loop; ret (countdown wraparound starts < -12)
  const fextl::vector<uint8_t> ConstNeqDownWrap32 = {
    0x90, 0x01, 0xC8, 0x83, 0xE9, 0x04, 0x83, 0xF9, 0xF4, 0x75, 0xF6, 0xC3,
  };
  // nop; .loop: mov edx, ecx; add eax, ecx; add ecx, 1; cmp edx, 32; jne .loop; ret (pre-update compare)
  const fextl::vector<uint8_t> ConstNeqPreUpd = {
    0x90, 0x89, 0xCA, 0x01, 0xC8, 0x83, 0xC1, 0x01, 0x83, 0xFA, 0x20, 0x75, 0xF4, 0xC3,
  };

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv DisEnv({.O0 = false, .Disassemble = true});

    REQUIRE(DisEnv.GetIRUnrollFactor(ConstNeqUp64) == 4);
    {
      const auto& Lines = DisEnv.CompileAndDisassemble(ConstNeqUp64);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      // Direct cmp #0x3c (64 - 4) + b.lo with zero `sub` distance computation in Unrolled.
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "#0x3c") >= 1);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "b.lo") == 1);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "sub ") == 0);
    }

    REQUIRE(DisEnv.GetIRUnrollFactor(ConstNeqNeg32) == 4);
    {
      const auto& Lines = DisEnv.CompileAndDisassemble(ConstNeqNeg32);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      // Limit = 0xFFFFFFFC - 4 = 0xFFFFFFF8 -> NegLimit = 8 -> cmn w?, #0x8; b.lo.
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "cmn ") >= 1);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "b.lo") == 1);
    }

    REQUIRE(DisEnv.GetIRUnrollFactor(ConstNeqDown64) == 4);
    {
      const auto& Lines = DisEnv.CompileAndDisassemble(ConstNeqDown64);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      // Limit = 16 + 4 = 20 (0x14) -> cmp x?, #0x14; b.hi.
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "#0x14") >= 1);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "b.hi") == 1);
    }

    REQUIRE(DisEnv.GetIRUnrollFactor(ConstNeqPreUpd) == 4);
  }
#endif

  // Differential execution (O0 vs Opt) across edge trip counts and unsigned wraparound starts.
  TestEnv RefEnv({.O0 = true});
  TestEnv OptEnv({.O0 = false});

  {
    const uint64_t RefRIP = RefEnv.StageCode(ConstNeqUp64);
    const uint64_t OptRIP = OptEnv.StageCode(ConstNeqUp64);
    for (uint64_t Start : {0ULL, 1ULL, 15ULL, 56ULL, 58ULL, 59ULL, 60ULL, 61ULL, 62ULL, 63ULL}) {
      FullRegState In {};
      In.RAX = 0x1234'5678ULL;
      In.RCX = Start;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(ConstNeqWrap32);
    const uint64_t OptRIP = OptEnv.StageCode(ConstNeqWrap32);
    // Starts above bound=8 wrap through 0xFFFFFFFF -> 0 -> 4 -> 8; guard must route to Epilogue.
    for (uint32_t Start : {0U, 4U, 0xFFFFFFE0U, 0xFFFFFFECU, 0xFFFFFFF0U, 0xFFFFFFF4U, 0xFFFFFFF8U, 0xFFFFFFFCU}) {
      FullRegState In {};
      In.RAX = 0x77U;
      In.RCX = Start;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(ConstNeqNeg32);
    const uint64_t OptRIP = OptEnv.StageCode(ConstNeqNeg32);
    for (uint32_t Start :
         {0xFFFFFFD0U, 0xFFFFFFF0U, 0xFFFFFFF4U, 0xFFFFFFF5U, 0xFFFFFFF6U, 0xFFFFFFF7U, 0xFFFFFFF8U, 0xFFFFFFF9U, 0xFFFFFFFAU, 0xFFFFFFFBU}) {
      FullRegState In {};
      In.RAX = 0xA5A5U;
      In.RCX = Start;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(ConstNeqDown64);
    const uint64_t OptRIP = OptEnv.StageCode(ConstNeqDown64);
    for (uint64_t Start : {17ULL, 18ULL, 19ULL, 20ULL, 21ULL, 22ULL, 23ULL, 24ULL, 31ULL, 32ULL, 48ULL}) {
      FullRegState In {};
      In.RAX = 99ULL;
      In.RCX = Start;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(ConstNeqDownWrap32);
    const uint64_t OptRIP = OptEnv.StageCode(ConstNeqDownWrap32);
    // Starts below bound=0xFFFFFFF4 wrap through 0 -> 0xFFFFFFFC -> 0xFFFFFFF8 -> 0xFFFFFFF4.
    for (uint32_t Start : {0U, 4U, 8U, 16U, 0xFFFFFFF8U, 0xFFFFFFFCU}) {
      FullRegState In {};
      In.RAX = 0x55U;
      In.RCX = Start;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(ConstNeqPreUpd);
    const uint64_t OptRIP = OptEnv.StageCode(ConstNeqPreUpd);
    for (uint32_t Start : {0U, 1U, 15U, 27U, 28U, 29U, 30U, 31U, 32U}) {
      FullRegState In {};
      In.RAX = 11U;
      In.RCX = Start;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }
}

TEST_CASE("LoopUnrollPass - fault-free post-update IV folding, multi-step IV chains, and faulting negative guard") {
  // nop; .loop: add rcx, 1; xor rax, rcx; add rdx, rcx; cmp rcx, rdi; jb .loop; ret
  const fextl::vector<uint8_t> PostUpdateFold = {
    0x90, 0x48, 0x83, 0xC1, 0x01, 0x48, 0x31, 0xC8, 0x48, 0x01, 0xCA, 0x48, 0x39, 0xF9, 0x72, 0xF1, 0xC3,
  };
  // nop; .loop: add rcx, 8; xor rax, rcx; add rcx, 8; add rdx, rcx; cmp rcx, rdi; jb .loop; ret
  const fextl::vector<uint8_t> MultiStepIVChain = {
    0x90, 0x48, 0x83, 0xC1, 0x08, 0x48, 0x31, 0xC8, 0x48, 0x83, 0xC1, 0x08, 0x48, 0x01, 0xCA, 0x48, 0x39, 0xF9, 0x72, 0xED, 0xC3,
  };
  // nop; .loop: add rsi, 8; xor rax, [rsi-8]; add rsi, 8; add rax, [rsi-8]; cmp rsi, rdi; jb .loop; ret
  const fextl::vector<uint8_t> MultiStepIVWithLoads = {
    0x90, 0x48, 0x83, 0xC6, 0x08, 0x48, 0x33, 0x46, 0xF8, 0x48, 0x83, 0xC6,
    0x08, 0x48, 0x03, 0x46, 0xF8, 0x48, 0x39, 0xFE, 0x72, 0xEB, 0xC3,
  };
  // nop; .loop: add rcx, 8; add rax, rcx; sub rcx, 4; cmp rcx, rdi; jb .loop; ret (mixed-direction negative guard -> 1x)
  const fextl::vector<uint8_t> MixedSignMultiStepIV = {
    0x90, 0x48, 0x83, 0xC1, 0x08, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x04, 0x48, 0x39, 0xF9, 0x72, 0xF0, 0xC3,
  };
  // nop; .loop: add rsi, 8; add rax, [rsi]; cmp rsi, rdi; jb .loop; ret (faulting body must preserve post-update rsi on SIGSEGV)
  const fextl::vector<uint8_t> FaultingPostUpd = {
    0x90, 0x48, 0x83, 0xC6, 0x08, 0x48, 0x03, 0x06, 0x48, 0x39, 0xFE, 0x72, 0xF4, 0xC3,
  };
  // nop; .loop: add ecx, 2; add eax, ecx; add ecx, 2; cmp edx, ecx; jg .loop; ret (signed jg with multi-step IV)
  const fextl::vector<uint8_t> MultiStepSignedJG = {
    0x90, 0x83, 0xC1, 0x02, 0x01, 0xC8, 0x83, 0xC1, 0x02, 0x39, 0xCA, 0x7F, 0xF4, 0xC3,
  };

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv DisEnv({.O0 = false, .Disassemble = true});

    REQUIRE(DisEnv.GetIRUnrollFactor(PostUpdateFold) == 4);
    {
      const auto& Lines = DisEnv.CompileAndDisassemble(PostUpdateFold);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      // Post-update ALU IV keeps in-place `add R, R, #1` x4 (zero dynamic GPR fan-out overhead).
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "#0x1 (1)") == 4);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "#0x2 (2)") == 0);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "#0x3 (3)") == 0);
    }

    REQUIRE(DisEnv.GetIRUnrollFactor(MultiStepIVChain) >= 2);
    {
      const auto& Lines = DisEnv.CompileAndDisassemble(MultiStepIVChain);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
    }

    REQUIRE(DisEnv.GetIRUnrollFactor(MultiStepIVWithLoads) >= 2);
    {
      const auto& Lines = DisEnv.CompileAndDisassemble(MultiStepIVWithLoads);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
    }

    // Negative guard: mixed-direction multi-step IV chain (+8 then -4) must NOT unroll.
    CHECK(DisEnv.GetIRUnrollFactor(MixedSignMultiStepIV) == 1);
  }
#endif

  TestEnv RefEnv({.O0 = true});
  TestEnv OptEnv({.O0 = false});

  {
    const uint64_t RefRIP = RefEnv.StageCode(PostUpdateFold);
    const uint64_t OptRIP = OptEnv.StageCode(PostUpdateFold);
    for (uint64_t N : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 9ULL, 15ULL, 16ULL, 17ULL, 63ULL, 64ULL, 65ULL}) {
      FullRegState In {};
      In.RAX = 0x1357'9BDFULL;
      In.RCX = 3ULL;
      In.RDX = 0x2468'ACE0ULL;
      In.RDI = 3ULL + N;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(MultiStepIVChain);
    const uint64_t OptRIP = OptEnv.StageCode(MultiStepIVChain);
    for (uint64_t N : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 9ULL, 16ULL, 17ULL}) {
      FullRegState In {};
      In.RAX = 0x1020'3040ULL;
      In.RDX = 0x55AA'1122ULL;
      In.RCX = 0ULL;
      In.RDI = N * 16ULL;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    FillPatternBytes(RefEnv.PageA(), RefEnv.PageSize, 0x9E37'79B9'7F4A'7C15ULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), RefEnv.PageSize);
    const uint64_t RefRIP = RefEnv.StageCode(MultiStepIVWithLoads);
    const uint64_t OptRIP = OptEnv.StageCode(MultiStepIVWithLoads);
    for (uint64_t Pairs : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 9ULL, 16ULL, 17ULL}) {
      FullRegState RefIn {};
      RefIn.RAX = 0x1020'3040ULL;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = RefIn.RSI + Pairs * 16ULL;

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = OptIn.RSI + Pairs * 16ULL;

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      CHECK(OptOut.RAX == RefOut.RAX);
      CHECK((OptOut.RSI - OptIn.RSI) == (RefOut.RSI - RefIn.RSI));
      CHECK((OptOut.EFLAGS & EFLAGS_ARITH_MASK) == (RefOut.EFLAGS & EFLAGS_ARITH_MASK));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(MixedSignMultiStepIV);
    const uint64_t OptRIP = OptEnv.StageCode(MixedSignMultiStepIV);
    for (uint64_t N : {0ULL, 1ULL, 4ULL, 16ULL, 24ULL}) {
      FullRegState In {};
      In.RAX = 7ULL;
      In.RCX = 0ULL;
      In.RDI = N;
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

  {
    const uint64_t RefRIP = RefEnv.StageCode(MultiStepSignedJG);
    const uint64_t OptRIP = OptEnv.StageCode(MultiStepSignedJG);
    // Include signed near-INT32_MAX boundary (without non-terminating overflow) and short/edge trip counts.
    const std::array<std::pair<int32_t, int32_t>, 8> Cases = {{
      {0, 0},
      {0, 4},
      {0, 16},
      {0, 20},
      {-20, 12},
      {0x7FFF'FFE0, 0x7FFF'FFFC},
      {0x7FFF'FFF4, 0x7FFF'FFFC},
      {0x7FFF'FFFA, 0x7FFF'FFFE},
    }};
    for (const auto& [Start, Bound] : Cases) {
      FullRegState In {};
      In.RAX = 0x33U;
      In.RCX = static_cast<uint32_t>(Start);
      In.RDX = static_cast<uint32_t>(Bound);
      CheckStatesMatch(OptEnv.Execute(OptRIP, In), RefEnv.Execute(RefRIP, In));
    }
  }

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
  {
    // Exact SIGSEGV architectural state check on FaultingPostUpd when [rsi] crosses PageC -> GuardPage.
    FillPatternBytes(RefEnv.PageC(), RefEnv.PageSize, 0xC0FFEE'1234'5678ULL);
    std::memcpy(OptEnv.PageC(), RefEnv.PageC(), OptEnv.PageSize);

    const uint64_t RefRIP = RefEnv.StageCode(FaultingPostUpd);
    const uint64_t OptRIP = OptEnv.StageCode(FaultingPostUpd);

    // Start 56 bytes before GuardPage: iterations load GuardPage-48, -40, -32, -24, -16, -8, then FAULT at GuardPage+0!
    FullRegState RefIn {};
    RefIn.RAX = 0x1111ULL;
    RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.GuardPage()) - 56ULL;
    RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.GuardPage()) + 128ULL;

    FullRegState OptIn = RefIn;
    OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.GuardPage()) - 56ULL;
    OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.GuardPage()) + 128ULL;

    const auto RefFault = RefEnv.ExecuteExpectingSegfault(RefRIP, RefIn);
    const auto OptFault = OptEnv.ExecuteExpectingSegfault(OptRIP, OptIn);
    REQUIRE(RefFault.Faulted);
    REQUIRE(OptFault.Faulted);
    CHECK((OptFault.RestoredRIP - OptRIP) == (RefFault.RestoredRIP - RefRIP));
    CHECK(OptFault.RAX == RefFault.RAX);
    // RSI must reflect the post-update address GuardPage+0 on the faulting iteration.
    CHECK(OptFault.RSI == reinterpret_cast<uint64_t>(OptEnv.GuardPage()));
    CHECK(RefFault.RSI == reinterpret_cast<uint64_t>(RefEnv.GuardPage()));
  }
#endif
}

TEST_CASE("AVXHighPromotion - zero-algebra folding, sparse vzeroupper narrowing, mixed 128/256, and FP negative guards") {
  // Post-vzeroupper diamond with vpaddq, vpxor, vpand, vpandn, vpmulld, vpslld.
  const fextl::vector<uint8_t> IntZeroFoldDiamond = {
    0xC5, 0xF8, 0x77, 0x85, 0xD2, 0x74, 0x23, 0xC5, 0xFD, 0xD4, 0x06, 0xC5, 0xF5, 0xEF, 0x4E, 0x20, 0xC5, 0xED, 0xDB,
    0x56, 0x40, 0xC5, 0xE5, 0xDF, 0x5E, 0x60, 0xC4, 0xE2, 0x5D, 0x40, 0xA6, 0x80, 0x00, 0x00, 0x00, 0xC5, 0xD5, 0x72,
    0xF5, 0x03, 0xEB, 0x21, 0xC5, 0xFD, 0xD4, 0x46, 0x20, 0xC5, 0xF5, 0xEF, 0x0E, 0xC5, 0xED, 0xDB, 0x56, 0x60, 0xC5,
    0xE5, 0xDF, 0x5E, 0x40, 0xC4, 0xE2, 0x5D, 0x40, 0xA6, 0x80, 0x00, 0x00, 0x00, 0xC5, 0xD5, 0x72, 0xF5, 0x05, 0xC5,
    0xFE, 0x7F, 0x07, 0xC5, 0xFE, 0x7F, 0x4F, 0x20, 0xC5, 0xFE, 0x7F, 0x57, 0x40, 0xC5, 0xFE, 0x7F, 0x5F, 0x60, 0xC5,
    0xFE, 0x7F, 0xA7, 0x80, 0x00, 0x00, 0x00, 0xC5, 0xFE, 0x7F, 0xAF, 0xA0, 0x00, 0x00, 0x00, 0xC3,
  };
  // Negative guard: FP vaddps/vmulps after vzeroupper must NOT fold (-0.0 / Inf / NaN).
  const fextl::vector<uint8_t> FpZeroNegGuard = {
    0xC5, 0xF8, 0x77, 0x85, 0xD2, 0x74, 0x0B, 0xC5, 0xFC, 0x58, 0x06, 0xC5, 0xF4, 0x59, 0x4E, 0x20, 0xEB, 0x09, 0xC5,
    0xFC, 0x58, 0x46, 0x20, 0xC5, 0xF4, 0x59, 0x0E, 0xC5, 0xFE, 0x7F, 0x07, 0xC5, 0xFE, 0x7F, 0x4F, 0x20, 0xC3,
  };
  // Early-return sparse vzeroupper: entry vzeroupper genuinely survives DSE (fast early-return path
  // skips the second vzeroupper, and a keep_dirty branch keeps ymm0_hi live past the work block),
  // so only ymm0 upper half needs clearing at the 2nd vzeroupper -> narrows to 1 stp xzr, xzr.
  const fextl::vector<uint8_t> EarlyReturnSparseVzeroupper = {
    0xC5, 0xF8, 0x77, 0x85, 0xD2, 0x74, 0x14, 0xC5, 0xFE, 0x6F, 0x06, 0xC5, 0xFD, 0xD4, 0x46, 0x20, 0xC5,
    0xFE, 0x7F, 0x07, 0x85, 0xC9, 0x75, 0x04, 0xC5, 0xF8, 0x77, 0xC3, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3,
  };
  // Post-dominated two-vzeroupper sparse branch: entry vzeroupper survives before the faulting branch
  // memory ops, while the trailing avx_high stores are dropped and the redundant exit vzeroupper is
  // eliminated (8 context stp q total, zero stp xzr, xzr).
  const fextl::vector<uint8_t> PostDominatedSparseVzeroupper = {
    0xC5, 0xF8, 0x77, 0x85, 0xD2, 0x74, 0x0D, 0xC5, 0xFE, 0x6F, 0x06, 0xC5,
    0xFD, 0xD4, 0x46, 0x20, 0xC5, 0xFE, 0x7F, 0x07, 0xC5, 0xF8, 0x77, 0xC3,
  };
  // Zero-fold diamond bounded by entry + exit vzeroupper (mirrors benchmark kernel_avx2_zero_fold):
  // entry vzeroupper survives across faulting loads/stores (8 context stp q) while exit vzeroupper
  // drops redundant clears on slots 2..15 and only spills the 2 pinned slots (9 context stp q total,
  // not 16), folding upper-lane vpand/vpmulld to zero and keeping zero upper-lane mul/and ops.
  const fextl::vector<uint8_t> ZeroFoldTwoVzeroupperDiamond = {
    0xC5, 0xF8, 0x77, 0xC5, 0xFA, 0x6F, 0x06, 0xC5, 0xFA, 0x6F, 0x4E, 0x20, 0xC5, 0xFA, 0x6F, 0x56, 0x40, 0xC5, 0xFA,
    0x6F, 0x5E, 0x60, 0x85, 0xD2, 0x74, 0x16, 0xC5, 0xFD, 0xD4, 0x06, 0xC5, 0xF5, 0xEF, 0x4E, 0x20, 0xC5, 0xED, 0xDB,
    0x56, 0x40, 0xC4, 0xE2, 0x65, 0x40, 0x5E, 0x60, 0xEB, 0x14, 0xC5, 0xFD, 0xD4, 0x46, 0x20, 0xC5, 0xF5, 0xEF, 0x0E,
    0xC5, 0xED, 0xDB, 0x56, 0x60, 0xC4, 0xE2, 0x65, 0x40, 0x5E, 0x40, 0xC5, 0xFE, 0x7F, 0x07, 0xC5, 0xFE, 0x7F, 0x4F,
    0x20, 0xC5, 0xFE, 0x7F, 0x57, 0x40, 0xC5, 0xFE, 0x7F, 0x5F, 0x60, 0xC5, 0xF8, 0x77, 0xC3,
  };
  // STLF-safe zero-folded store before unpromoted merge read: entry zeroes ymm1_hi, branch A writes
  // non-zero ymm0_hi, branch B folds vpand ymm0, ymm1, [rsi+32] high lane to zero (StoreContextFPR),
  // and merge reads ymm0_hi via vextracti128 (128-bit ldr q) -> must keep 128-bit str q zero store
  // rather than lowering to 64-bit stp xzr, xzr feeding 128-bit ldr q.
  const fextl::vector<uint8_t> StlfSafeZeroStoreBeforeLoad = {
    0xC5, 0xFA, 0x6F, 0x0E, 0x85, 0xD2, 0x74, 0x06, 0xC5, 0xFE, 0x6F, 0x06, 0xEB, 0x05, 0xC5,
    0xF5, 0xDB, 0x46, 0x20, 0xC4, 0xE3, 0x7D, 0x39, 0xC2, 0x01, 0xC5, 0xFA, 0x7F, 0x17, 0xC3,
  };
  // Full vzeroupper negative guard: 14 ymm upper halves dirtied -> 2nd vzeroupper stays bulk 8-pair clear.
  const fextl::vector<uint8_t> FullVzeroupper = {
    0xC5, 0xF8, 0x77, 0x85, 0xD2, 0x0F, 0x84, 0xAD, 0x00, 0x00, 0x00, 0xC5, 0xFE, 0x6F, 0x06, 0xC5, 0xFE, 0x6F, 0x4E, 0x20, 0xC5,
    0xFE, 0x6F, 0x56, 0x40, 0xC5, 0xFE, 0x6F, 0x5E, 0x60, 0xC5, 0xFE, 0x6F, 0xA6, 0x80, 0x00, 0x00, 0x00, 0xC5, 0xFE, 0x6F, 0xAE,
    0xA0, 0x00, 0x00, 0x00, 0xC5, 0xFE, 0x6F, 0xB6, 0xC0, 0x00, 0x00, 0x00, 0xC5, 0xFE, 0x6F, 0xBE, 0xE0, 0x00, 0x00, 0x00, 0xC5,
    0x7E, 0x6F, 0x86, 0x00, 0x01, 0x00, 0x00, 0xC5, 0x7E, 0x6F, 0x8E, 0x20, 0x01, 0x00, 0x00, 0xC5, 0x7E, 0x6F, 0x96, 0x40, 0x01,
    0x00, 0x00, 0xC5, 0x7E, 0x6F, 0x9E, 0x60, 0x01, 0x00, 0x00, 0xC5, 0x7E, 0x6F, 0xA6, 0x80, 0x01, 0x00, 0x00, 0xC5, 0x7E, 0x6F,
    0xAE, 0xA0, 0x01, 0x00, 0x00, 0xC5, 0xFD, 0xD4, 0xC1, 0xC5, 0xED, 0xD4, 0xD3, 0xC5, 0xDD, 0xD4, 0xE5, 0xC5, 0xCD, 0xD4, 0xF7,
    0xC4, 0x41, 0x3D, 0xD4, 0xC1, 0xC4, 0x41, 0x2D, 0xD4, 0xD3, 0xC4, 0x41, 0x1D, 0xD4, 0xE5, 0xC5, 0xFE, 0x7F, 0x07, 0xC5, 0xFE,
    0x7F, 0x57, 0x20, 0xC5, 0xFE, 0x7F, 0x67, 0x40, 0xC5, 0xFE, 0x7F, 0x77, 0x60, 0xC5, 0x7E, 0x7F, 0x87, 0x80, 0x00, 0x00, 0x00,
    0xC5, 0x7E, 0x7F, 0x97, 0xA0, 0x00, 0x00, 0x00, 0xC5, 0x7E, 0x7F, 0xA7, 0xC0, 0x00, 0x00, 0x00, 0xC5, 0xF8, 0x77, 0xC3,
  };
  // Mixed 256-bit vpaddq + 128-bit VEX zeroing vpxor xmm1 + vzeroupper across loop exit.
  const fextl::vector<uint8_t> Mixed128And256Loop = {
    0xC5, 0xF8, 0x77, 0x31, 0xC9, 0x48, 0x39, 0xD1, 0x73, 0x1C, 0xC5, 0xFD, 0xD4, 0x04, 0x0E, 0xC5, 0xF1, 0xEF, 0x0C, 0x0E, 0xC5,
    0xF5, 0xD4, 0xC8, 0xC5, 0xFE, 0x7F, 0x0C, 0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xE4, 0xC5, 0xF8, 0x77, 0xC3,
  };

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv DisEnv({.O0 = false, .Disassemble = true});

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(IntZeroFoldDiamond);
      CHECK(!HasStackSpill(Lines));
      // Each of the 2 branches performs only 1 low-lane add, 1 low-lane eor, 1 low-lane and,
      // 1 low-lane bic, 1 low-lane mul, 1 low-lane shl (zero upper-lane ALU ops!).
      CHECK(CountAll(Lines, "mul v") == 2);
      CHECK(CountAll(Lines, "shl v") == 2);
      CHECK(CountAll(Lines, "bic v") == 2);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(FpZeroNegGuard);
      // Both low and high 128-bit lanes must execute fadd and fmul in both branches (4 each).
      CHECK(CountAll(Lines, "fadd v") == 4);
      CHECK(CountAll(Lines, "fmul v") == 4);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(EarlyReturnSparseVzeroupper);
      // Entry vzeroupper genuinely survives DSE (fast early-return skips exit vzeroupper), and the
      // taken-path vzeroupper narrows to 1 STLF-safe 128-bit str q16 (9 context stores total instead of 16).
      CHECK(CountAll(Lines, "str q0, [x28, #192]") == 1);
      size_t CtxPairClears = 0;
      for (const auto& Line : Lines) {
        if (Line.find("stp q") != std::string_view::npos && Line.find("[x28, #") != std::string_view::npos) {
          ++CtxPairClears;
        }
      }
      CHECK(CtxPairClears == 8);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(PostDominatedSparseVzeroupper);
      // Entry vzeroupper survives before the faulting branch memory ops; trailing avx_high stores are
      // dropped and the redundant exit vzeroupper is eliminated (8 context stp q total, zero stp xzr, xzr).
      size_t CtxPairClears = 0;
      for (const auto& Line : Lines) {
        if (Line.find("stp q") != std::string_view::npos && Line.find("[x28, #") != std::string_view::npos) {
          ++CtxPairClears;
        }
      }
      CHECK(CtxPairClears == 8);
      CHECK(CountAll(Lines, "stp xzr, xzr") == 0);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(ZeroFoldTwoVzeroupperDiamond);
      CHECK(!HasStackSpill(Lines));
      // Entry vzeroupper survives before faulting loads (8 stp q), while exit vzeroupper drops slots 2..15
      // as redundant and only spills pinned slots 0..1 (1 stp q -> 9 total, not 16), zero stp xzr, xzr,
      // zero context loads (ZeroIn initializes pinned regs via movi), and upper-lane vpmulld/vpand folded.
      size_t CtxPairClears = 0;
      size_t CtxLoads = 0;
      for (const auto& Line : Lines) {
        if (Line.find("stp q") != std::string_view::npos && Line.find("[x28, #") != std::string_view::npos) {
          ++CtxPairClears;
        }
        if ((Line.find("ldr q") != std::string_view::npos || Line.find("ldp q") != std::string_view::npos) &&
            Line.find("[x28, #") != std::string_view::npos) {
          ++CtxLoads;
        }
      }
      CHECK(CtxPairClears == 9);
      CHECK(CtxLoads == 0);
      CHECK(CountAll(Lines, "stp xzr, xzr") == 0);
      CHECK(CountAll(Lines, "mul v") == 2);
      CHECK(CountAll(Lines, "and v") == 2);
      // 1 entry ContextClear movi + 2x2 arm-entry ZeroIn pinned clears before faulting loads + 1 shared
      // zero movi for the 2 zero-folded output stores + 1 exit pinned-reg zero clear.
      CHECK(CountAll(Lines, "movi v") == 7);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(StlfSafeZeroStoreBeforeLoad);
      // Slot 0 is read by vextracti128 at merge -> zero-folded StoreContextFPR must keep 128-bit str q,
      // NOT lower to 64-bit stp xzr, xzr feeding 128-bit ldr q, while still folding upper-lane vpand.
      CHECK(CountAll(Lines, "stp xzr, xzr, [x28, #192]") == 0);
      CHECK(CountAll(Lines, "and v") == 1);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(FullVzeroupper);
      // Entry vzeroupper survives before faulting loads/stores (8 context stp q); trailing avx_high stores
      // after the faulting stores are dead and the redundant exit vzeroupper is eliminated.
      size_t CtxPairClears = 0;
      for (const auto& Line : Lines) {
        if (Line.find("stp q") != std::string_view::npos && Line.find("[x28, #") != std::string_view::npos) {
          ++CtxPairClears;
        }
      }
      CHECK(CtxPairClears == 8);
      CHECK(CountAll(Lines, "stp xzr, xzr") == 0);
    }
  }
#endif

  TestEnv RefEnv({.O0 = true});
  TestEnv OptEnv({.O0 = false});

  // Differential check: IntZeroFoldDiamond across both branches.
  {
    FillPatternBytes(RefEnv.PageA(), 256, 0xA1B2'C3D4'E5F6'0718ULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 256);
    const uint64_t RefRIP = RefEnv.StageCode(IntZeroFoldDiamond);
    const uint64_t OptRIP = OptEnv.StageCode(IntZeroFoldDiamond);

    for (uint64_t Branch : {0ULL, 1ULL}) {
      std::memset(RefEnv.PageB(), 0xAA, 256);
      std::memset(OptEnv.PageB(), 0xAA, 256);
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RDX = Branch;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 192) == 0);
    }
  }

  // Differential check: FpZeroNegGuard with IEEE-754 -0.0f, +Inf, -Inf, qNaN, sNaN, negative finite.
  {
    const std::array<uint32_t, 16> SpecialFloats = {
      0x8000'0000U, // -0.0f
      0x7F80'0000U, // +Inf
      0xFF80'0000U, // -Inf
      0xBF80'0000U, // -1.0f
      0x8000'0000U, // -0.0f (upper lane)
      0x7FC0'1234U, // qNaN (upper lane)
      0x7F80'0000U, // +Inf (upper lane: 0 * Inf = NaN!)
      0xBF80'0000U, // -1.0f (upper lane: 0 * -1 = -0.0!)
      0xFF80'0000U, // -Inf
      0x8000'0001U, // -subnormal
      0x0000'0000U, // +0.0f
      0x3F80'0000U, // +1.0f
      0x8000'0000U, // -0.0f (upper lane: +0 + -0 = +0!)
      0xFF80'0000U, // -Inf (upper lane)
      0x7FA0'0001U, // sNaN (upper lane)
      0xC040'0000U, // -3.0f (upper lane)
    };
    std::memcpy(RefEnv.PageA(), SpecialFloats.data(), sizeof(SpecialFloats));
    std::memcpy(OptEnv.PageA(), SpecialFloats.data(), sizeof(SpecialFloats));
    const uint64_t RefRIP = RefEnv.StageCode(FpZeroNegGuard);
    const uint64_t OptRIP = OptEnv.StageCode(FpZeroNegGuard);

    for (uint64_t Branch : {0ULL, 1ULL}) {
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RDX = Branch;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 64) == 0);
    }
  }

  // Differential check: EarlyReturnSparseVzeroupper across (edx, ecx) branch combinations.
  {
    FillPatternBytes(RefEnv.PageA(), 512, 0x5555'AAAA'1111'2222ULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 512);
    const uint64_t RefRIP = RefEnv.StageCode(EarlyReturnSparseVzeroupper);
    const uint64_t OptRIP = OptEnv.StageCode(EarlyReturnSparseVzeroupper);

    for (uint64_t BranchD : {0ULL, 1ULL}) {
      for (uint64_t BranchC : {0ULL, 1ULL}) {
        std::memset(RefEnv.PageB(), 0, 256);
        std::memset(OptEnv.PageB(), 0, 256);
        FullRegState RefIn = MakeDirtyYmmState();
        RefIn.RDX = BranchD;
        RefIn.RCX = BranchC;
        RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
        RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

        FullRegState OptIn = RefIn;
        OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
        OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

        const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
        const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
        CHECK(OptOut.RAX == RefOut.RAX);
        for (size_t i = 0; i < 16; ++i) {
          for (size_t lane = 0; lane < 4; ++lane) {
            CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
          }
        }
        CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 256) == 0);
      }
    }
  }

  // Differential check: PostDominatedSparseVzeroupper, ZeroFoldTwoVzeroupperDiamond, and FullVzeroupper
  // across both branch directions.
  for (const auto& Kernel : {PostDominatedSparseVzeroupper, ZeroFoldTwoVzeroupperDiamond, FullVzeroupper}) {
    FillPatternBytes(RefEnv.PageA(), 512, 0x5555'AAAA'1111'2222ULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 512);
    const uint64_t RefRIP = RefEnv.StageCode(Kernel);
    const uint64_t OptRIP = OptEnv.StageCode(Kernel);

    for (uint64_t Branch : {0ULL, 1ULL}) {
      std::memset(RefEnv.PageB(), 0, 256);
      std::memset(OptEnv.PageB(), 0, 256);
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RDX = Branch;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        CHECK(OptOut.YMM[i][0] == RefOut.YMM[i][0]);
        CHECK(OptOut.YMM[i][1] == RefOut.YMM[i][1]);
        CHECK(OptOut.YMM[i][2] == 0);
        CHECK(OptOut.YMM[i][3] == 0);
        CHECK(RefOut.YMM[i][2] == 0);
        CHECK(RefOut.YMM[i][3] == 0);
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 256) == 0);
    }
  }

  // Differential check: StlfSafeZeroStoreBeforeLoad across both branches.
  {
    FillPatternBytes(RefEnv.PageA(), 64, 0xCAFE'BABE'1357'9BDFULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 64);
    const uint64_t RefRIP = RefEnv.StageCode(StlfSafeZeroStoreBeforeLoad);
    const uint64_t OptRIP = OptEnv.StageCode(StlfSafeZeroStoreBeforeLoad);

    for (uint64_t Branch : {0ULL, 1ULL}) {
      std::memset(RefEnv.PageB(), 0x55, 64);
      std::memset(OptEnv.PageB(), 0x55, 64);
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RDX = Branch;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 64) == 0);
    }
  }

  // Differential check: Mixed128And256Loop across trip counts 0..9.
  {
    FillPatternBytes(RefEnv.PageA(), 1024, 0x1234'5678'9ABC'DEF0ULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 1024);
    const uint64_t RefRIP = RefEnv.StageCode(Mixed128And256Loop);
    const uint64_t OptRIP = OptEnv.StageCode(Mixed128And256Loop);

    for (uint64_t Iters : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 8ULL, 9ULL}) {
      std::memset(RefEnv.PageB(), 0, 1024);
      std::memset(OptEnv.PageB(), 0, 1024);
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RDX = Iters * 32ULL;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), Iters * 32ULL) == 0);
    }
  }
}

TEST_CASE("AVXHighPromotion - unrolled loop handoff elimination, dead preheader zero elision, and >8 YMM read-priority") {
  // vxorps xmm0, xmm0, xmm0; loop: vmovups ymm1, [rsi+rcx]; vfmadd231ps ymm0, ymm1, [rdi+rcx]; ...; vextractf128 + vaddps; ret
  const fextl::vector<uint8_t> DotUnrollHandoff = {
    0xC5, 0xF8, 0x57, 0xC0, 0x31, 0xC9, 0x48, 0x39, 0xD1, 0x73, 0x14, 0xC5, 0xFC, 0x10, 0x0C, 0x0E, 0xC4, 0xE2, 0x75, 0xB8, 0x04,
    0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xEC, 0xC4, 0xE3, 0x7D, 0x19, 0xC1, 0x01, 0xC5, 0xF8, 0x58, 0xC1, 0xC3,
  };
  // 9 active YMM upper halves: ymm0 write-only, ymm1..ymm8 read-only -> pins all 8 read-only slots!
  const fextl::vector<uint8_t> HighPressure9Ymm = {
    0x31, 0xC9, 0xC5, 0xFC, 0x10, 0x04, 0x0E, 0xC5, 0xFC, 0x58, 0xC1, 0xC5, 0xFC, 0x58, 0xC2, 0xC5, 0xFC, 0x58, 0xC3,
    0xC5, 0xFC, 0x58, 0xC4, 0xC5, 0xFC, 0x58, 0xC5, 0xC5, 0xFC, 0x58, 0xC6, 0xC5, 0xFC, 0x58, 0xC7, 0xC4, 0xC1, 0x7C,
    0x58, 0xC0, 0xC5, 0xFC, 0x11, 0x04, 0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xCC, 0xC3,
  };
  // Negative guard: Loop1 dirties ymm0, Loop2 only reads ymm0 -> Loop1's dirty avx_high[0] must survive Loop2 exit!
  const fextl::vector<uint8_t> DirtyToReadOnlyHandoff = {
    0x31, 0xC9, 0x48, 0x39, 0xD1, 0x73, 0x0E, 0xC5, 0xFD, 0xD4, 0x04, 0x0E, 0x48, 0x83, 0xC1, 0x20, 0x48,
    0x39, 0xD1, 0x72, 0xF2, 0x45, 0x31, 0xC0, 0x4D, 0x39, 0xC8, 0x73, 0x15, 0xC4, 0xA1, 0x7D, 0xD4, 0x0C,
    0x07, 0xC4, 0xA1, 0x7E, 0x7F, 0x0C, 0x07, 0x49, 0x83, 0xC0, 0x20, 0x4D, 0x39, 0xC8, 0x72, 0xEB, 0xC3,
  };
  // Loop containing sparse vzeroupper leaf body (Direct == 0, DeadAtEntry == 0xFFFF): hoists
  // ContextClear once to loop entry -> zero context stores inside the loop body!
  const fextl::vector<uint8_t> LoopInlinedSparseVzeroupperHoist = {
    0x45, 0x31, 0xC0, 0x44, 0x89, 0xC2, 0x83, 0xE2, 0x01, 0xC5, 0xF8, 0x77, 0x85, 0xD2, 0x74, 0x10, 0xC5, 0xFA, 0x6F, 0x06, 0xC5,
    0xF9, 0xD4, 0x46, 0x10, 0xC5, 0xFA, 0x7F, 0x07, 0xC5, 0xF8, 0x77, 0x49, 0xFF, 0xC0, 0x49, 0x39, 0xC8, 0x72, 0xDB, 0xC3,
  };
  // Loop containing zero-fold diamond + vzeroupper (Pins = slots 0..1, Clear = slots 2..15):
  // vzeroupper precedes the faulting loads in the loop header so unpinned ContextClear slots hoist
  // once to loop entry -> zero context stores inside loop!
  const fextl::vector<uint8_t> LoopInlinedZeroFoldVzeroupperHoist = {
    0x45, 0x31, 0xC0, 0x44, 0x89, 0xC2, 0x83, 0xE2, 0x01, 0xC5, 0xF8, 0x77, 0xC5, 0xFA, 0x6F, 0x06, 0xC5, 0xFA, 0x6F, 0x4E, 0x20, 0xC5,
    0xFA, 0x6F, 0x56, 0x40, 0xC5, 0xFA, 0x6F, 0x5E, 0x60, 0x85, 0xD2, 0x74, 0x16, 0xC5, 0xFD, 0xD4, 0x06, 0xC5, 0xF5, 0xEF, 0x4E, 0x20,
    0xC5, 0xED, 0xDB, 0x56, 0x40, 0xC4, 0xE2, 0x65, 0x40, 0x5E, 0x60, 0xEB, 0x14, 0xC5, 0xFD, 0xD4, 0x46, 0x20, 0xC5, 0xF5, 0xEF, 0x0E,
    0xC5, 0xED, 0xDB, 0x56, 0x60, 0xC4, 0xE2, 0x65, 0x40, 0x5E, 0x40, 0xC5, 0xFE, 0x7F, 0x07, 0xC5, 0xFE, 0x7F, 0x4F, 0x20, 0xC5, 0xFE,
    0x7F, 0x57, 0x40, 0xC5, 0xFE, 0x7F, 0x5F, 0x60, 0xC5, 0xF8, 0x77, 0x49, 0xFF, 0xC0, 0x49, 0x39, 0xC8, 0x72, 0x98, 0xC3,
  };
  // Negative guard: faulting loads precede vzeroupper in the loop header (DeadAtEntry == 0), so
  // ContextClear must NOT hoist before the faulting loads on iteration 0.
  const fextl::vector<uint8_t> LoopFaultBeforeVzeroupperNegGuard = {
    0x45, 0x31, 0xC0, 0x44, 0x89, 0xC2, 0x83, 0xE2, 0x01, 0xC5, 0xFA, 0x6F, 0x06, 0xC5, 0xFA, 0x6F, 0x4E, 0x20, 0xC5, 0xFA, 0x6F, 0x56,
    0x40, 0xC5, 0xFA, 0x6F, 0x5E, 0x60, 0xC5, 0xF8, 0x77, 0x85, 0xD2, 0x74, 0x16, 0xC5, 0xFD, 0xD4, 0x06, 0xC5, 0xF5, 0xEF, 0x4E, 0x20,
    0xC5, 0xED, 0xDB, 0x56, 0x40, 0xC4, 0xE2, 0x65, 0x40, 0x5E, 0x60, 0xEB, 0x14, 0xC5, 0xFD, 0xD4, 0x46, 0x20, 0xC5, 0xF5, 0xEF, 0x0E,
    0xC5, 0xED, 0xDB, 0x56, 0x60, 0xC4, 0xE2, 0x65, 0x40, 0x5E, 0x40, 0xC5, 0xFE, 0x7F, 0x07, 0xC5, 0xFE, 0x7F, 0x4F, 0x20, 0xC5, 0xFE,
    0x7F, 0x57, 0x40, 0xC5, 0xFE, 0x7F, 0x5F, 0x60, 0xC5, 0xF8, 0x77, 0x49, 0xFF, 0xC0, 0x49, 0x39, 0xC8, 0x72, 0x98, 0xC3,
  };
  // Negative guard: loop with early exit before vzeroupper (DeadAtEntry == 0) must NOT hoist ContextClear.
  const fextl::vector<uint8_t> LoopEarlyExitSkipsVzeroupperNegGuard = {
    0x45, 0x31, 0xC0, 0x49, 0x39, 0xD0, 0x74, 0x18, 0xC5, 0xFA, 0x6F, 0x06, 0xC5, 0xF9, 0xD4, 0x46, 0x10,
    0xC5, 0xFA, 0x7F, 0x07, 0xC5, 0xF8, 0x77, 0x49, 0xFF, 0xC0, 0x49, 0x39, 0xC8, 0x72, 0xE3, 0xC3,
  };

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv DisEnv({.O0 = false, .Disassemble = true});

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(DotUnrollHandoff);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      // Zero spill/reload handoff between Unrolled and Epilogue: no str/ldr q15 between loop 0 and loop 1!
      CHECK(CountInRange(Lines, Loops[0].BranchIdx, Loops[1].StartIdx, "str q15, [x28, #192]") == 0);
      CHECK(CountInRange(Lines, Loops[0].BranchIdx, Loops[1].StartIdx, "ldr q15, [x28, #192]") == 0);
      // Surviving Epilogue entry uses movi v15.2d, #0x0 instead of reloading [x28, #192].
      CHECK(CountInRange(Lines, Loops[0].BranchIdx, Loops[1].StartIdx, "movi v15.2d, #0x0") == 1);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(HighPressure9Ymm);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      // All 8 read-only upper halves (ymm1..ymm8) stay pinned -> ZERO context ldr and only 1 vector str inside the loop body!
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "str q") == 1);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ldr q") == 0);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(LoopInlinedSparseVzeroupperHoist);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      // ClearAvxHigh hoisted once to loop entry -> ZERO context stores inside the loop body,
      // hot guard in preheader and 8 stp q pairs in the out-of-line cold stub.
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "[x28, #") == 0);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "ldrh ") == 1);
      CHECK(CountAll(Lines, "stp q0, q0, [x28, #") == 8);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(LoopInlinedZeroFoldVzeroupperHoist);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      // ClearAvxHigh slots 2..15 hoisted once before the loop (guard in preheader, 7 stp q pairs in cold stub);
      // zero context stores inside loop!
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "[x28, #") == 0);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "ldrh ") == 1);
      CHECK(CountAll(Lines, "stp q0, q0, [x28, #") == 7);
      // 2 header pinned-reg zero clears before faulting loads + 1 shared zero movi for the 2 zero-folded
      // output stores + 1 exit pinned-reg zero clear.
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "movi v") == 4);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(LoopFaultBeforeVzeroupperNegGuard);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      // Faulting loads precede vzeroupper -> ClearAvxHigh guard must remain inside the loop (never hoisted before faults).
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "ldrh ") == 0);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "stp q") == 0);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ldrh ") == 1);
      CHECK(CountAll(Lines, "stp q0, q0, [x28, #") == 8);
    }

    {
      const auto& Lines = DisEnv.CompileAndDisassemble(LoopEarlyExitSkipsVzeroupperNegGuard);
      CHECK(!HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      // Early exit skips vzeroupper -> ClearAvxHigh guard must remain inside the loop (never hoisted before early exit).
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "[x28, #") == 0);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ldrh ") == 1);
      CHECK(CountAll(Lines, "stp q0, q0, [x28, #") == 8);
    }
  }

  // Verify the Ampere PreferZVAForVZero codegen path (compile-only; dc zva clears 4x64B lines in cold stub).
  {
    TestEnv ZvaDisEnv({.O0 = false, .Disassemble = true, .PreferZVAForVZero = true});

    {
      const auto& Lines = ZvaDisEnv.CompileAndDisassemble(LoopInlinedSparseVzeroupperHoist);
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "ldrh ") == 1);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "[x28, #") == 0);
      CHECK(CountAll(Lines, "dc zva") == 4);
    }

    {
      const auto& Lines = ZvaDisEnv.CompileAndDisassemble(LoopFaultBeforeVzeroupperNegGuard);
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "ldrh ") == 0);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ldrh ") == 1);
      CHECK(CountAll(Lines, "dc zva") == 4);
    }

    {
      const auto& Lines = ZvaDisEnv.CompileAndDisassemble(LoopEarlyExitSkipsVzeroupperNegGuard);
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 1);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx, "[x28, #") == 0);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ldrh ") == 1);
      CHECK(CountAll(Lines, "dc zva") == 4);
    }
  }
#endif

  TestEnv RefEnv({.O0 = true});
  TestEnv OptEnv({.O0 = false});

  // Differential check: DotUnrollHandoff across 0..16 vectors (hits Guard skip, Unrolled, Epilogue, handoff).
  {
    FillFloatData(RefEnv.PageA(), 256, 0.25f, 0.125f);
    FillFloatData(RefEnv.PageB(), 256, -1.5f, 0.25f);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 1024);
    std::memcpy(OptEnv.PageB(), RefEnv.PageB(), 1024);
    const uint64_t RefRIP = RefEnv.StageCode(DotUnrollHandoff);
    const uint64_t OptRIP = OptEnv.StageCode(DotUnrollHandoff);

    for (uint64_t Vecs : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL, 16ULL}) {
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RDX = Vecs * 32ULL;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
    }
  }

  // Differential check: HighPressure9Ymm across 1..8 vectors.
  {
    FillFloatData(RefEnv.PageA(), 128, 1.0f, 0.5f);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 512);
    const uint64_t RefRIP = RefEnv.StageCode(HighPressure9Ymm);
    const uint64_t OptRIP = OptEnv.StageCode(HighPressure9Ymm);

    for (uint64_t Vecs : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 8ULL}) {
      std::memset(RefEnv.PageB(), 0, 512);
      std::memset(OptEnv.PageB(), 0, 512);
      FullRegState RefIn {};
      for (size_t i = 0; i < 16; ++i) {
        float Vals[8];
        for (size_t k = 0; k < 8; ++k) {
          Vals[k] = static_cast<float>((i + 1) * 0.25f + k * 0.125f);
        }
        std::memcpy(RefIn.YMM[i].data(), Vals, sizeof(Vals));
      }
      RefIn.RDX = Vecs * 32ULL;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), Vecs * 32ULL) == 0);
    }
  }

  // Differential check: DirtyToReadOnlyHandoff across all (N1, N2) trip count combinations.
  {
    FillPatternBytes(RefEnv.PageA(), 512, 0xFEDC'BA98'7654'3210ULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 512);
    const uint64_t RefRIP = RefEnv.StageCode(DirtyToReadOnlyHandoff);
    const uint64_t OptRIP = OptEnv.StageCode(DirtyToReadOnlyHandoff);

    for (uint64_t N1 : {0ULL, 1ULL, 2ULL, 4ULL, 5ULL}) {
      for (uint64_t N2 : {0ULL, 1ULL, 2ULL, 4ULL, 5ULL}) {
        FillPatternBytes(RefEnv.PageB(), 512, 0x0123'4567'89AB'CDEFULL ^ (N1 * 31 + N2));
        std::memcpy(OptEnv.PageB(), RefEnv.PageB(), 512);

        FullRegState RefIn = MakeDirtyYmmState();
        RefIn.RDX = N1 * 32ULL;
        RefIn.R9 = N2 * 32ULL;
        RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
        RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

        FullRegState OptIn = RefIn;
        OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
        OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

        const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
        const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
        for (size_t i = 0; i < 16; ++i) {
          for (size_t lane = 0; lane < 4; ++lane) {
            CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
          }
        }
        CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 512) == 0);
      }
    }
  }

  // Differential check: LoopInlinedSparseVzeroupperHoist, LoopInlinedZeroFoldVzeroupperHoist, and LoopFaultBeforeVzeroupperNegGuard.
  for (const auto& Kernel : {LoopInlinedSparseVzeroupperHoist, LoopInlinedZeroFoldVzeroupperHoist, LoopFaultBeforeVzeroupperNegGuard}) {
    FillPatternBytes(RefEnv.PageA(), 256, 0xCAFE'1234'5678'9ABCULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 256);
    const uint64_t RefRIP = RefEnv.StageCode(Kernel);
    const uint64_t OptRIP = OptEnv.StageCode(Kernel);

    for (uint64_t Iters : {1ULL, 2ULL, 3ULL, 5ULL, 8ULL}) {
      std::memset(RefEnv.PageB(), 0x5A, 256);
      std::memset(OptEnv.PageB(), 0x5A, 256);
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RCX = Iters;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 128) == 0);
    }
  }

  // Differential check: LoopEarlyExitSkipsVzeroupperNegGuard (including early exit at iter 0 preserving dirty YMM highs!).
  {
    FillPatternBytes(RefEnv.PageA(), 256, 0x1122'3344'5566'7788ULL);
    std::memcpy(OptEnv.PageA(), RefEnv.PageA(), 256);
    const uint64_t RefRIP = RefEnv.StageCode(LoopEarlyExitSkipsVzeroupperNegGuard);
    const uint64_t OptRIP = OptEnv.StageCode(LoopEarlyExitSkipsVzeroupperNegGuard);

    for (uint64_t EarlyAt : {0ULL, 1ULL, 2ULL, 5ULL}) {
      std::memset(RefEnv.PageB(), 0x3C, 64);
      std::memset(OptEnv.PageB(), 0x3C, 64);
      FullRegState RefIn = MakeDirtyYmmState();
      RefIn.RCX = 4ULL;
      RefIn.RDX = EarlyAt;
      RefIn.RSI = reinterpret_cast<uint64_t>(RefEnv.PageA());
      RefIn.RDI = reinterpret_cast<uint64_t>(RefEnv.PageB());

      FullRegState OptIn = RefIn;
      OptIn.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
      OptIn.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());

      const auto RefOut = RefEnv.Execute(RefRIP, RefIn);
      const auto OptOut = OptEnv.Execute(OptRIP, OptIn);
      for (size_t i = 0; i < 16; ++i) {
        for (size_t lane = 0; lane < 4; ++lane) {
          CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
        }
      }
      CHECK(std::memcmp(OptEnv.PageB(), RefEnv.PageB(), 64) == 0);
    }
  }
}

TEST_CASE("LoopUnrollPass - adjusted register limits and split counter updates") {
  // nop; .loop: xor rax, rbx; add rcx, 8; cmp rcx, rdi; jne .loop; ret
  const fextl::vector<uint8_t> Up {0x90, 0x48, 0x31, 0xD8, 0x48, 0x83, 0xC1, 0x08, 0x48, 0x39, 0xF9, 0x75, 0xF4, 0xC3};
  // nop; .loop: xor eax, ebx; sub ecx, 8; cmp ecx, edi; jne .loop; ret
  const fextl::vector<uint8_t> Down {0x90, 0x31, 0xD8, 0x83, 0xE9, 0x08, 0x39, 0xF9, 0x75, 0xF7, 0xC3};
  // nop; .loop: xor rax, rbx; cmp rcx, rdi; lea rcx, [rcx+16]; jne .loop; ret
  const fextl::vector<uint8_t> Pre {0x90, 0x48, 0x31, 0xD8, 0x48, 0x39, 0xF9, 0x48, 0x8D, 0x49, 0x10, 0x75, 0xF4, 0xC3};
  // nop; .loop: xor eax, ebx; add ecx, 8; cmp ecx, edi; jle .loop; ret
  const fextl::vector<uint8_t> SignedUp {0x90, 0x31, 0xD8, 0x83, 0xC1, 0x08, 0x39, 0xF9, 0x7E, 0xF7, 0xC3};
  // nop; .loop: xor eax, ebx; sub ecx, 8; cmp ecx, edi; jge .loop; ret
  const fextl::vector<uint8_t> SignedDown {0x90, 0x31, 0xD8, 0x83, 0xE9, 0x08, 0x39, 0xF9, 0x7D, 0xF7, 0xC3};
  // nop; .loop: add rcx, 3; xor rax, rbx; add rcx, 5; cmp rcx, rdi; jb .loop; ret
  const fextl::vector<uint8_t> Split {0x90, 0x48, 0x83, 0xC1, 0x03, 0x48, 0x31, 0xD8, 0x48,
                                      0x83, 0xC1, 0x05, 0x48, 0x39, 0xF9, 0x72, 0xF0, 0xC3};
  // nop; .loop: add rcx, 3; xor rax, rcx; add rcx, 5; cmp rcx, rdi; jb .loop; ret
  const fextl::vector<uint8_t> Observed {0x90, 0x48, 0x83, 0xC1, 0x03, 0x48, 0x31, 0xC8, 0x48,
                                         0x83, 0xC1, 0x05, 0x48, 0x39, 0xF9, 0x72, 0xF0, 0xC3};

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Dis({.Disassemble = true});
    for (const auto* Code : {&Up, &Down, &Pre, &SignedUp, &SignedDown, &Split, &Observed}) {
      const auto& Lines = Dis.CompileAndDisassemble(*Code);
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto& Hot = Loops.front();
      CHECK(CountInRange(Lines, 0, Hot.StartIdx - 1, "ccmp ") == 1);
      CHECK(CountInRange(Lines, Hot.StartIdx, Hot.BranchIdx, "cmp ") == 1);
      // The end-pointer difference is gone. Only the countdown's IV
      // update needs a subtraction in the unrolled body.
      CHECK(CountInRange(Lines, Hot.StartIdx, Hot.BranchIdx, "sub ") == (Code == &Down || Code == &SignedDown ? 1 : 0));
      if (Code == &Split || Code == &Observed) {
        CHECK(CountInRange(Lines, Hot.StartIdx, Hot.BranchIdx, "add ") == (Code == &Split ? 1 : 8));
      }
    }
  }
#endif

  TestEnv Ref({.O0 = true});
  TestEnv Opt;
  auto Stage = [&](const auto& Code) {
    const auto RefRIP = Ref.StageCode(Code);
    const auto OptRIP = Opt.StageCode(Code);
    return [&, RefRIP, OptRIP](uint64_t Start, uint64_t Bound) {
      FullRegState In {};
      In.RAX = 0x2468'ACE0;
      In.RBX = 0x1357'9BDF;
      In.RCX = Start;
      In.RDI = Bound;
      CheckStatesMatch(Opt.Execute(OptRIP, In), Ref.Execute(RefRIP, In));
    };
  };
  const auto CheckUp = Stage(Up);
  const auto CheckDown = Stage(Down);
  const auto CheckPre = Stage(Pre);
  const auto CheckSignedUp = Stage(SignedUp);
  const auto CheckSignedDown = Stage(SignedDown);
  const auto CheckSplit = Stage(Split);
  const auto CheckObserved = Stage(Observed);
  for (uint64_t Trips : {1, 4, 5, 8, 9, 17}) {
    CheckUp(7, 7 + 8 * Trips);
    CheckDown(0x1234'0000'0000ULL + 8 * Trips + 1, 1);
    CheckPre(0, 16 * (Trips - 1));
    CheckSplit(7, 7 + 8 * Trips);
    CheckObserved(7, 7 + 8 * Trips);
  }
  // Modular != starts, including unsigned limit adjustment overflow.
  CheckUp(UINT64_MAX - 31, 16);
  CheckDown(24, 0xFFFF'FFF0);
  CheckPre(UINT64_MAX - 31, 16);
  // Signed inclusive compares must reject overflow of Bound +/- 32.
  CheckSignedUp(0x8000'0000, 0x8000'000F);
  CheckSignedDown(0x7FFF'FFFF, 0x7FFF'FFF0);
  CheckSignedUp(0xFFFF'FF80, 16);
  CheckSignedDown(128, 0xFFFF'FFF0);
}

TEST_CASE("AVXHighPromotion - loop-carried zeros through paired writes, permutations and saturating arithmetic") {
  // vmovdqa xmm0, xmm3; vmovdqa xmm1, xmm4; .loop: vpaddd ymm0, ymm0, ymm1; vpxor ymm1, ymm1, ymm0; sub ecx, 1; jnz .loop; ret
  const fextl::vector<uint8_t> Pair {0xC5, 0xF9, 0x6F, 0xC3, 0xC5, 0xF9, 0x6F, 0xCC, 0xC5, 0xFD, 0xFE,
                                     0xC1, 0xC5, 0xF5, 0xEF, 0xC8, 0x83, 0xE9, 0x01, 0x75, 0xF3, 0xC3};
  // vzeroupper; .loop: vpshufd ymm0, ymm0, 0x1b; vpunpckldq ymm1, ymm0, ymm1; vpshufb ymm2, ymm1, ymm0; sub ecx, 1; jnz .loop; ret
  const fextl::vector<uint8_t> Permute {0xC5, 0xF8, 0x77, 0xC5, 0xFD, 0x70, 0xC0, 0x1B, 0xC5, 0xFD, 0x62, 0xC9,
                                        0xC4, 0xE2, 0x75, 0x00, 0xD0, 0x83, 0xE9, 0x01, 0x75, 0xED, 0xC3};
  // vzeroupper; .loop: vpaddusb ymm0, ymm0, ymm1; vpsubusw ymm2, ymm2, ymm1; vpavgb ymm1, ymm1, ymm0; sub ecx, 1; jne .loop; ret
  const fextl::vector<uint8_t> Saturate {0xC5, 0xF8, 0x77, 0xC5, 0xFD, 0xDC, 0xC1, 0xC5, 0xED, 0xD9, 0xD1,
                                         0xC5, 0xF5, 0xE0, 0xC8, 0x83, 0xE9, 0x01, 0x75, 0xEF, 0xC3};
  // vmovdqa xmm0, xmm3; vmovdqa xmm1, xmm4; test edx, edx; jz .loop; vmovdqa ymm1, ymm4; .loop: vpaddd ymm0, ymm0, ymm1; vpxor ymm1, ymm1, ymm0; sub ecx, 1; jnz .loop; ret
  const fextl::vector<uint8_t> DirtyMerge {0xC5, 0xF9, 0x6F, 0xC3, 0xC5, 0xF9, 0x6F, 0xCC, 0x85, 0xD2, 0x74, 0x04, 0xC5, 0xFD, 0x6F,
                                           0xCC, 0xC5, 0xFD, 0xFE, 0xC1, 0xC5, 0xF5, 0xEF, 0xC8, 0x83, 0xE9, 0x01, 0x75, 0xF3, 0xC3};
  // vmovdqa xmm0, xmm3; .loop: vpshufb ymm1, ymm1, ymm0; sub ecx, 1; jne .loop; ret
  const fextl::vector<uint8_t> Table {0xC5, 0xF9, 0x6F, 0xC3, 0xC4, 0xE2, 0x75, 0x00, 0xC8, 0x83, 0xE9, 0x01, 0x75, 0xF6, 0xC3};

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Dis({.Disassemble = true});
    auto CheckBody = [&](const auto& Code, std::string_view Op, size_t Count) {
      const auto& Lines = Dis.CompileAndDisassemble(Code);
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      CHECK_FALSE(HasStackSpill(Lines));
      CHECK(CountInRange(Lines, Loops.front().StartIdx, Loops.front().BranchIdx, Op) == Count);
    };
    CheckBody(Pair, "add v", 4);
    CheckBody(Permute, "zip1 v", 4);
    CheckBody(Saturate, "uqsub v", 4);
    CheckBody(DirtyMerge, "add v", 8);
    // A zero shuffle index selects table byte zero, which may be nonzero.
    CheckBody(Table, "tbl v", 8);
  }
#endif

  TestEnv Ref({.O0 = true});
  TestEnv Opt;
  for (const auto* Code : {&Pair, &Permute, &Saturate, &DirtyMerge, &Table}) {
    const auto RefRIP = Ref.StageCode(*Code);
    const auto OptRIP = Opt.StageCode(*Code);
    for (uint64_t Trips : {1, 4, 5, 8, 9, 17}) {
      auto In = MakeDirtyYmmState();
      In.RCX = Trips;
      In.RDX = Trips & 1;
      CheckStatesMatch(Opt.Execute(OptRIP, In), Ref.Execute(RefRIP, In));
    }
  }
}

TEST_CASE("AVXHighPromotion and LoopUnroll - loop-to-acyclic handoff and coalesced multi-step IV fold") {
  // Dirty AVX2 loop feeding an acyclic diamond that ends in vzeroupper -> zero handoff spills/reloads.
  const fextl::vector<uint8_t> LoopToAcyclicDiamondHandoff = {
    0x90, 0xC5, 0xFD, 0xFE, 0x04, 0x0E, 0xC5, 0xF5, 0xEF, 0xC8, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xEE, 0xC5,
    0xFD, 0xFE, 0xC1, 0x45, 0x85, 0xC0, 0x74, 0x0A, 0xC5, 0xFD, 0xFE, 0xC1, 0xC5, 0xF5, 0xFE, 0xC8, 0xEB, 0x08, 0xC5, 0xFD,
    0xFA, 0xC1, 0xC5, 0xF5, 0xEF, 0xC8, 0xC5, 0xFD, 0xFE, 0xC1, 0xC5, 0xFE, 0x7F, 0x07, 0xC5, 0xF8, 0x77, 0xC3,
  };
  // Negative guard: dirty AVX2 loop feeding a read-only acyclic diamond without vzeroupper -> ymm0 live-out must still spill!
  const fextl::vector<uint8_t> LoopToReadOnlyAcyclicLiveOutNegGuard = {
    0x90, 0xC5, 0xFD, 0xFE, 0x04, 0x0E, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xF2, 0xC5, 0xFD, 0xFE, 0xD3, 0x45, 0x85, 0xC0,
    0x74, 0x06, 0xC5, 0xED, 0xFE, 0xD0, 0xEB, 0x04, 0xC5, 0xED, 0xFA, 0xD0, 0xC5, 0xED, 0xFE, 0xD0, 0xC5, 0xFE, 0x7F, 0x17, 0xC3,
  };
  // Fault-free coalesced multi-step IV chain: nop; .loop: xor rax, rbx; lea rcx, [rcx+16]; lea rcx, [rcx+16]; cmp rcx, rdi; jb .loop; ret
  const fextl::vector<uint8_t> CoalescedMultiStepIVFold = {
    0x90, 0x48, 0x31, 0xD8, 0x48, 0x8D, 0x49, 0x10, 0x48, 0x8D, 0x49, 0x10, 0x48, 0x39, 0xF9, 0x72, 0xF0, 0xC3,
  };

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Dis({.Disassemble = true});

    // 1. Loop -> Acyclic diamond with vzeroupper: zero avx_high reloads/spills at handoff (only 2 initial ldr q for ymm0/ymm1).
    {
      const auto& Lines = Dis.CompileAndDisassemble(LoopToAcyclicDiamondHandoff);
      CHECK_FALSE(HasStackSpill(Lines));
      size_t HighLoads = 0;
      for (const auto& Line : Lines) {
        if ((Line.find("ldr q") != std::string_view::npos || Line.find("ldp q") != std::string_view::npos) &&
            Line.find("[x28, #") != std::string_view::npos) {
          ++HighLoads;
        }
      }
      // Only entry load(s) before loop (no handoff reload into the acyclic diamond).
      CHECK(HighLoads <= 2);
      // Zero individual str q context spills at the loop-to-diamond handoff.
      size_t HighSingleStores = 0;
      for (const auto& Line : Lines) {
        if (Line.find("str q") != std::string_view::npos && Line.find("[x28, #") != std::string_view::npos) {
          ++HighSingleStores;
        }
      }
      CHECK(HighSingleStores == 0);
    }

    // 2. Coalesced multi-step IV chain folds 4x(16+16) into a single `add ..., #0x80` inside the hot loop.
    {
      const auto& Lines = Dis.CompileAndDisassemble(CoalescedMultiStepIVFold);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      const auto& Hot = Loops.front();
      CHECK(CountInRange(Lines, Hot.StartIdx, Hot.BranchIdx, "add ") == 1);
      CHECK(CountInRange(Lines, Hot.StartIdx, Hot.BranchIdx, "#0x80") == 1);
    }
  }
#endif

  TestEnv Ref({.O0 = true});
  TestEnv Opt;

  // Differential execution: LoopToAcyclicDiamondHandoff and LoopToReadOnlyAcyclicLiveOutNegGuard.
  for (const auto* Code : {&LoopToAcyclicDiamondHandoff, &LoopToReadOnlyAcyclicLiveOutNegGuard}) {
    FillPatternBytes(Ref.PageA(), 512, 0x1357'2468'9ACE'BDF0ULL);
    std::memcpy(Opt.PageA(), Ref.PageA(), 512);
    const uint64_t RefRIP = Ref.StageCode(*Code);
    const uint64_t OptRIP = Opt.StageCode(*Code);

    for (uint64_t N : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 9ULL}) {
      for (uint64_t Branch : {0ULL, 1ULL}) {
        std::memset(Ref.PageB(), 0xA5, 64);
        std::memset(Opt.PageB(), 0xA5, 64);

        FullRegState RefIn = MakeDirtyYmmState();
        RefIn.RCX = 0;
        RefIn.RDX = N * 32ULL;
        RefIn.R8 = Branch;
        RefIn.RSI = reinterpret_cast<uint64_t>(Ref.PageA());
        RefIn.RDI = reinterpret_cast<uint64_t>(Ref.PageB());

        FullRegState OptIn = RefIn;
        OptIn.RSI = reinterpret_cast<uint64_t>(Opt.PageA());
        OptIn.RDI = reinterpret_cast<uint64_t>(Opt.PageB());

        const auto RefOut = Ref.Execute(RefRIP, RefIn);
        const auto OptOut = Opt.Execute(OptRIP, OptIn);
        for (size_t i = 0; i < 16; ++i) {
          for (size_t lane = 0; lane < 4; ++lane) {
            CHECK(OptOut.YMM[i][lane] == RefOut.YMM[i][lane]);
          }
        }
        CHECK(std::memcmp(Opt.PageB(), Ref.PageB(), 32) == 0);
      }
    }
  }

  // Differential execution: CoalescedMultiStepIVFold across short, boundary, and unrolled trip counts.
  {
    const uint64_t RefRIP = Ref.StageCode(CoalescedMultiStepIVFold);
    const uint64_t OptRIP = Opt.StageCode(CoalescedMultiStepIVFold);
    for (uint64_t Trips : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 9ULL, 17ULL}) {
      FullRegState In {};
      In.RAX = 0x2468'ACE0'1122'3344ULL;
      In.RBX = 0x1357'9BDF'5566'7788ULL;
      In.RCX = 16ULL;
      In.RDI = 16ULL + Trips * 32ULL;
      CheckStatesMatch(Opt.Execute(OptRIP, In), Ref.Execute(RefRIP, In));
    }
  }
}
