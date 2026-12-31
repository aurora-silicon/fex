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
#include <limits>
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
    Loops.push_back({i - InsnDist, i});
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

bool HasStackSpill(const fextl::vector<fextl::string>& Lines) {
  for (const auto& Line : Lines) {
    if (Line.find("sub sp, sp") != std::string_view::npos || Line.find(", [sp") != std::string_view::npos) {
      return true;
    }
  }
  return false;
}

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
  std::array<std::array<uint64_t, 4>, 6> YMM {};
};

struct ExecStats {
  uint64_t Instructions = 0;
  uint64_t TakenBranches = 0;
};

struct FaultCaptureResult {
  bool Faulted = false;
  uint64_t FaultHostPC = 0;
  uint64_t RestoredRIP = 0;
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
  bool SupportsAPFLG = false;
  bool EnableAVX = true;
  bool Disassemble = false;
};

struct MediumAvx2Env {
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
  //   [2]: PageA (RW, 4096B)
  //   [3]: PageB (RW, 4096B)
  //   [4]: PageC (RW, 4096B, immediately before GuardPage)
  //   [5]: GuardPage (PROT_NONE)
  uint8_t* Mem {};
  size_t TotalMemSize = 0;
  size_t CodeCursor = 0;

  explicit MediumAvx2Env(TestOptions Opts = {}) {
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
    HostFeatures.SupportsAPFLG = Opts.SupportsAPFLG;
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

  ~MediumAvx2Env() {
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

  const fextl::vector<fextl::string>& CompileAndDisassemble(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Capture.Compile(*CTX, Thread, RIP, 256);
    return Capture.Lines;
  }

  FullRegState Execute(uint64_t GuestRIP, const FullRegState& In) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->AvxHighDirtyMask = 0xFFFFU;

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

#ifdef VIXL_SIMULATOR
  ExecStats ExecuteAndCountSim(const fextl::vector<uint8_t>& Bytes, const FullRegState& In, FullRegState& Out) {
    const uint64_t GuestRIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 256, false, false);
    auto Compiled = Impl()->CompileCode(Thread, GuestRIP, 256);
    REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
    void* HostEntry = nullptr;
    for (const auto& [EntryGuest, EntryHost] : Compiled.CompiledCode.EntryPoints) {
      if (EntryGuest == GuestRIP) {
        HostEntry = EntryHost;
        break;
      }
    }
    REQUIRE(HostEntry != nullptr);
    const uint64_t HostBegin = reinterpret_cast<uint64_t>(HostEntry);
    const uint64_t HostEnd = reinterpret_cast<uint64_t>(Compiled.CompiledCode.BlockBegin) + Compiled.CompiledCode.Size;
    Thread->LookupCache->AddBlockMapping(Thread, GuestRIP, {}, HostEntry);

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->AvxHighDirtyMask = 0xFFFFU;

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
    Frame->State.rip = GuestRIP;

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    vixl::aarch64::Decoder Decoder;
    vixl::aarch64::Simulator Sim(&Decoder);
    Sim.DisableGCSCheck();
    Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Frame));
    Sim.WriteXRegister(1, 0);
    Sim.WriteXRegister(30, reinterpret_cast<int64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(SigCfg.DispatcherBegin));

    ExecStats Stats {};
    while (!Sim.IsSimulationFinished()) {
      const uint64_t PC = reinterpret_cast<uint64_t>(Sim.ReadPc());
      Sim.ExecuteInstruction();
      const uint64_t NextPC = reinterpret_cast<uint64_t>(Sim.ReadPc());
      if (PC >= HostBegin && PC < HostEnd) {
        ++Stats.Instructions;
        if (NextPC != PC + 4) {
          ++Stats.TakenBranches;
        }
      }
    }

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
    return Stats;
  }
#endif

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
  FaultCaptureResult ExecuteExpectingSegfault(uint64_t GuestRIP, const FullRegState& In) {
    CTX->CompileRIP(Thread, GuestRIP);

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->AvxHighDirtyMask = 0xFFFFU;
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

std::array<uint64_t, 4> MakeFloat8(float V) {
  uint32_t Bits = 0;
  std::memcpy(&Bits, &V, sizeof(Bits));
  const uint64_t Pair = (static_cast<uint64_t>(Bits) << 32) | Bits;
  return {Pair, Pair, Pair, Pair};
}

// Assemble-verified x86-64 snippets (nasm -f bin).
const fextl::vector<uint8_t> X64_AVX2_FMA_MED {0x31, 0xC9, 0xC5, 0xFC, 0x10, 0x04, 0x0E, 0xC5, 0xFC, 0x10, 0x0C, 0x0F, 0xC4,
                                               0xC1, 0x7C, 0x10, 0x14, 0x08, 0xC4, 0xE2, 0x6D, 0xB8, 0xCB, 0xC5, 0xF4, 0x59,
                                               0xCC, 0xC4, 0xE2, 0x75, 0xB8, 0xC3, 0xC5, 0xFC, 0x11, 0x04, 0x0E, 0xC5, 0xFC,
                                               0x11, 0x0C, 0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xCF, 0xC3};

const fextl::vector<uint8_t> X64_SSE_PHYSICS_MED {0x31, 0xC9, 0x0F, 0x10, 0x04, 0x0E, 0x0F, 0x10, 0x0C, 0x0F, 0x41, 0x0F,
                                                  0x10, 0x14, 0x08, 0x0F, 0x59, 0xD3, 0x0F, 0x58, 0xCA, 0x0F, 0x59, 0xCC,
                                                  0x0F, 0x11, 0x0C, 0x0F, 0x0F, 0x59, 0xCB, 0x0F, 0x58, 0xC1, 0x0F, 0x11,
                                                  0x04, 0x0E, 0x48, 0x83, 0xC1, 0x10, 0x48, 0x39, 0xD1, 0x72, 0xD3, 0xC3};

const fextl::vector<uint8_t> X64_MIXED_WIDTH_ACCUM {0x31, 0xC9, 0x44, 0x8B, 0x0C, 0x8E, 0x44, 0x8B, 0x14, 0x8F, 0x45, 0x0F, 0xAF, 0xCA,
                                                    0x44, 0x01, 0xC8, 0x45, 0x31, 0xD1, 0x41, 0x01, 0xC1, 0x45, 0x31, 0xC8, 0x45, 0x89,
                                                    0x0C, 0x8B, 0x48, 0x83, 0xC1, 0x01, 0x48, 0x39, 0xD1, 0x72, 0xDB, 0xC3};

const fextl::vector<uint8_t> X64_COUNTDOWN_VEC {
  0x90, 0xC5, 0xFC, 0x10, 0x06, 0xC5, 0xFC, 0x10, 0x0F, 0xC4, 0xE2, 0x75, 0xB8, 0xC2, 0xC5, 0xFC, 0x58, 0xC3, 0xC4, 0xE2, 0x7D, 0xB8, 0xCC,
  0xC5, 0xFC, 0x11, 0x06, 0xC5, 0xFC, 0x11, 0x0F, 0x48, 0x83, 0xC6, 0x20, 0x48, 0x83, 0xC7, 0x20, 0x48, 0x83, 0xE9, 0x01, 0x75, 0xD4, 0xC3};

const fextl::vector<uint8_t> X64_COUNTDOWN_ADD_NEG1_SSE {0x90, 0x0F, 0x10, 0x06, 0x0F, 0x10, 0x0F, 0x0F, 0x59, 0xCA, 0x0F, 0x58, 0xC1, 0x0F,
                                                         0x59, 0xC3, 0x0F, 0x58, 0xC8, 0x0F, 0x11, 0x06, 0x0F, 0x11, 0x0F, 0x48, 0x83, 0xC6,
                                                         0x10, 0x48, 0x83, 0xC7, 0x10, 0x48, 0x83, 0xC1, 0xFF, 0x75, 0xDA, 0xC3};

const fextl::vector<uint8_t> X64_MED_CONST_BOUND_0x800 {
  0x90, 0xC5, 0xFC, 0x10, 0x04, 0x0E, 0xC5, 0xFC, 0x10, 0x0C, 0x0F, 0xC4, 0xE2, 0x75, 0xB8, 0xC2, 0xC5, 0xFC, 0x58, 0xC3, 0xC5, 0xFC,
  0x11, 0x04, 0x0E, 0xC5, 0xFC, 0x11, 0x0C, 0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x81, 0xF9, 0x00, 0x08, 0x00, 0x00, 0x72, 0xD6, 0xC3};

const fextl::vector<uint8_t> X64_MED_CONST_BOUND_0x8000 {
  0x31, 0xC9, 0xC5, 0xFC, 0x10, 0x04, 0x0E, 0xC5, 0xFC, 0x10, 0x0C, 0x0F, 0xC4, 0xE2, 0x75, 0xB8, 0xC2, 0xC5, 0xFC, 0x58, 0xC3, 0xC5, 0xFC,
  0x11, 0x04, 0x0E, 0xC5, 0xFC, 0x11, 0x0C, 0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x81, 0xF9, 0x00, 0x80, 0x00, 0x00, 0x72, 0xD6, 0xC3};

const fextl::vector<uint8_t> X64_COPY_TEMP_LEA_IV {0x90, 0x48, 0x03, 0x04, 0xCE, 0x4C, 0x8D, 0x41, 0x01,
                                                   0x4C, 0x89, 0xC1, 0x48, 0x39, 0xD1, 0x72, 0xF0, 0xC3};

const fextl::vector<uint8_t> X64_COPY_TEMP_LEA_IV_PURE {0x90, 0x48, 0x01, 0xD8, 0x4C, 0x8D, 0x41, 0x01, 0x4C,
                                                        0x89, 0xC1, 0x48, 0x39, 0xD1, 0x72, 0xF1, 0xC3};

const fextl::vector<uint8_t> X64_PREUPDATE_COPY_CMP {0x90, 0x49, 0x89, 0xC8, 0x48, 0x03, 0x04, 0xCE, 0x48,
                                                     0x83, 0xC1, 0x01, 0x49, 0x39, 0xD0, 0x72, 0xF0, 0xC3};

const fextl::vector<uint8_t> X64_SWAPPED_CMP_MED {0x31, 0xC9, 0x0F, 0x10, 0x04, 0x0E, 0x0F, 0x10, 0x0C, 0x0F, 0x0F, 0x59, 0xC2, 0x0F,
                                                  0x58, 0xC1, 0x0F, 0x59, 0xCB, 0x0F, 0x58, 0xC8, 0x0F, 0x11, 0x04, 0x0E, 0x0F, 0x11,
                                                  0x0C, 0x0F, 0x48, 0x83, 0xC1, 0x10, 0x48, 0x39, 0xCA, 0x77, 0xDB, 0xC3};

const fextl::vector<uint8_t> X64_MED_FAULT_AVX2 {0x31, 0xC9, 0xC5, 0xFC, 0x10, 0x06, 0xC5, 0xFC, 0x10, 0x0F, 0xC4, 0xE2, 0x75,
                                                 0xB8, 0xC2, 0xC5, 0xFC, 0x58, 0xC3, 0xC4, 0xE2, 0x7D, 0xB8, 0xCC, 0xC5, 0xFC,
                                                 0x11, 0x06, 0xC5, 0xFC, 0x11, 0x0F, 0x48, 0x83, 0xC6, 0x20, 0x48, 0x83, 0xC7,
                                                 0x20, 0x48, 0x83, 0xC1, 0x01, 0x48, 0x39, 0xD1, 0x72, 0xD1, 0xC3};
constexpr uint64_t X64_MED_FAULT_LOAD_OFFSET = 6; // vmovups ymm1, [rdi]

const fextl::vector<uint8_t> X64_OVERCAP_20OP_SSE {
  0x31, 0xC9, 0x0F, 0x10, 0x04, 0x0E, 0x0F, 0x10, 0x0C, 0x0F, 0x41, 0x0F, 0x10, 0x14, 0x08, 0x0F, 0x59, 0xC3, 0x0F, 0x58, 0xC1, 0x0F, 0x59,
  0xCC, 0x0F, 0x58, 0xCA, 0x0F, 0x59, 0xD3, 0x0F, 0x58, 0xD0, 0x0F, 0x5C, 0xC1, 0x0F, 0x58, 0xCA, 0x0F, 0x59, 0xC4, 0x0F, 0x58, 0xD1, 0x0F,
  0x5C, 0xC8, 0x0F, 0x58, 0xC2, 0x0F, 0x11, 0x04, 0x0E, 0x0F, 0x11, 0x0C, 0x0F, 0x48, 0x83, 0xC1, 0x10, 0x48, 0x39, 0xD1, 0x72, 0xBE, 0xC3};

const fextl::vector<uint8_t> X64_HIGH_YMM_PRESSURE_9 {0x31, 0xC9, 0xC5, 0xFC, 0x10, 0x04, 0x0E, 0xC5, 0xFC, 0x58, 0xC1, 0xC5, 0xFC, 0x58,
                                                      0xC2, 0xC5, 0xFC, 0x58, 0xC3, 0xC5, 0xFC, 0x58, 0xC4, 0xC5, 0xFC, 0x58, 0xC5, 0xC5,
                                                      0xFC, 0x58, 0xC6, 0xC5, 0xFC, 0x58, 0xC7, 0xC4, 0xC1, 0x7C, 0x58, 0xC0, 0xC5, 0xFC,
                                                      0x11, 0x04, 0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xCC, 0xC3};

const fextl::vector<uint8_t> X64_MED_LIVE_ADC_REJECT {0x90, 0x44, 0x8B, 0x0C, 0x8E, 0x44, 0x11, 0xC8, 0x44, 0x8B, 0x14,
                                                      0x8F, 0x45, 0x11, 0xD0, 0x45, 0x31, 0xD1, 0x45, 0x89, 0x0C, 0x8B,
                                                      0x48, 0x83, 0xC1, 0x01, 0x48, 0x39, 0xD1, 0x72, 0xE2, 0xC3};

const fextl::vector<uint8_t> X64_MED_MIXED_32IV_NEQ {0x90, 0x44, 0x8B, 0x0E, 0x44, 0x01, 0xC8, 0x41, 0x31, 0xD9,
                                                     0x41, 0x01, 0xC1, 0x45, 0x31, 0xCA, 0x41, 0x01, 0xDA, 0x44,
                                                     0x89, 0x17, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x75, 0xE4, 0xC3};

const fextl::vector<uint8_t> X64_MED_MIXED_32IV_SLT {0x90, 0x44, 0x8B, 0x0E, 0x44, 0x01, 0xC8, 0x41, 0x31, 0xD9,
                                                     0x41, 0x01, 0xC1, 0x45, 0x31, 0xCA, 0x41, 0x01, 0xDA, 0x44,
                                                     0x89, 0x17, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x7C, 0xE4, 0xC3};

const fextl::vector<uint8_t> X64_MED_MIXED_32IV_SGT_DN {0x90, 0x44, 0x8B, 0x0E, 0x44, 0x01, 0xC8, 0x41, 0x31, 0xD9,
                                                        0x41, 0x01, 0xC1, 0x45, 0x31, 0xCA, 0x41, 0x01, 0xDA, 0x44,
                                                        0x89, 0x17, 0x83, 0xE9, 0x01, 0x39, 0xD1, 0x7F, 0xE4, 0xC3};

const fextl::vector<uint8_t> X64_MED_AVX2_GUARDED_FOR {
  0x31, 0xC9, 0x48, 0x39, 0xD1, 0x73, 0x26, 0xC5, 0xFC, 0x10, 0x04, 0x0E, 0xC5, 0xFC, 0x10, 0x0C, 0x0F, 0xC4, 0xE2, 0x75, 0xB8, 0xC2, 0xC5,
  0xFC, 0x58, 0xC3, 0xC5, 0xFC, 0x11, 0x04, 0x0E, 0xC5, 0xFC, 0x11, 0x0C, 0x0F, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xDA, 0xC3};

constexpr std::array<uint64_t, 14> kTripCounts {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65};
constexpr std::array<uint64_t, 15> kTripCountsWithZero {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65};

} // namespace

TEST_CASE("LoopUnrollMediumAvx2 - Direct IR mixed-width GPR, AddShift IV, and width-mismatch safety") {
  using namespace FEXCore::IR;

  auto RunPassAndValidate = [](auto&& BuildFn) -> uint32_t {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter IREmit(Alloc, false);
    IREmit.ReownOrClaimBuffer();
    BuildFn(IREmit);

    auto Pass = CreateLoopUnrollPass(/*APFLG=*/false);
    Pass->Run(&IREmit);

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Val = Validation::CreateIRValidation();
    Val->Run(&IREmit);
#endif
    return IREmit.ViewIR().GetHeader()->BlockCount;
  };

  SECTION("Mixed 64-bit IV + 32-bit accumulator GPR LoadRegister/StoreRegister unrolls cleanly") {
    const uint32_t Blocks = RunPassAndValidate([](IREmitter& IREmit) {
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Pre = IREmit.CreateCodeNode(true, 0);
      auto Loop = IREmit.CreateCodeNode(false, 0x10);
      auto Exit = IREmit.CreateCodeNode(false, 0x40);
      Header.first->Blocks = IREmit.WrapNode(Pre);
      IREmit.LinkCodeBlocks(Pre, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Pre.first->Begin));
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
      // 32-bit accumulator on Reg 0 + 64-bit IV on Reg 1 + 64-bit Bound on Reg 2.
      Ref Acc32 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
      Ref NewAcc32 = IREmit._Add(OpSize::i32Bit, Acc32, IREmit._InlineConstant(7));
      Ref StoreAcc32 = IREmit._StoreRegister(NewAcc32, OpSize::i32Bit);
      StoreAcc32->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;

      Ref IV64 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref NextIV64 = IREmit._AddWithFlags(OpSize::i64Bit, IV64, IREmit._InlineConstant(1));
      Ref StoreIV64 = IREmit._StoreRegister(NextIV64, OpSize::i64Bit);
      StoreIV64->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;

      Ref Bound64 = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      IREmit._SubNZCV(OpSize::i64Bit, NextIV64, Bound64);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);

      IREmit.SetCurrentCodeBlock(Exit);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x40), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(Blocks == 5);
  }

  SECTION("Mixed 32-bit IV/Bound + 64-bit pointer GPR LoadRegister/StoreRegister unrolls cleanly") {
    const uint32_t Blocks = RunPassAndValidate([](IREmitter& IREmit) {
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Pre = IREmit.CreateCodeNode(true, 0);
      auto Loop = IREmit.CreateCodeNode(false, 0x10);
      auto Exit = IREmit.CreateCodeNode(false, 0x40);
      Header.first->Blocks = IREmit.WrapNode(Pre);
      IREmit.LinkCodeBlocks(Pre, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Pre.first->Begin));
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
      // 64-bit accumulator/ptr on Reg 0 + 32-bit IV on Reg 1 + 32-bit Bound on Reg 2.
      Ref Ptr64 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref NextPtr64 = IREmit._Add(OpSize::i64Bit, Ptr64, IREmit._InlineConstant(8));
      Ref StorePtr64 = IREmit._StoreRegister(NextPtr64, OpSize::i64Bit);
      StorePtr64->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;

      Ref IV32 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
      Ref NextIV32 = IREmit._AddWithFlags(OpSize::i32Bit, IV32, IREmit._InlineConstant(1));
      Ref StoreIV32 = IREmit._StoreRegister(NextIV32, OpSize::i32Bit);
      StoreIV32->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;

      Ref Bound32 = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i32Bit);
      IREmit._SubNZCV(OpSize::i32Bit, NextIV32, Bound32);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i32Bit, true);

      IREmit.SetCurrentCodeBlock(Exit);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x40), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(Blocks == 5);
  }

  SECTION("32-bit LoadRegister on IV feeding 64-bit compare is rejected") {
    const uint32_t Blocks = RunPassAndValidate([](IREmitter& IREmit) {
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Pre = IREmit.CreateCodeNode(true, 0);
      auto Loop = IREmit.CreateCodeNode(false, 0x10);
      auto Exit = IREmit.CreateCodeNode(false, 0x40);
      Header.first->Blocks = IREmit.WrapNode(Pre);
      IREmit.LinkCodeBlocks(Pre, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Pre.first->Begin));
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
      Ref IV32 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
      Ref NextIV64 = IREmit._AddWithFlags(OpSize::i64Bit, IV32, IREmit._InlineConstant(1));
      Ref StoreIV64 = IREmit._StoreRegister(NextIV64, OpSize::i64Bit);
      StoreIV64->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;

      Ref Bound64 = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      IREmit._SubNZCV(OpSize::i64Bit, NextIV64, Bound64);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);

      IREmit.SetCurrentCodeBlock(Exit);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x40), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(Blocks == 3);
  }

  SECTION("Conflicting 32-bit and 64-bit LoadRegister on the same IV register is rejected") {
    const uint32_t Blocks = RunPassAndValidate([](IREmitter& IREmit) {
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Pre = IREmit.CreateCodeNode(true, 0);
      auto Loop = IREmit.CreateCodeNode(false, 0x10);
      auto Exit = IREmit.CreateCodeNode(false, 0x40);
      Header.first->Blocks = IREmit.WrapNode(Pre);
      IREmit.LinkCodeBlocks(Pre, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Pre.first->Begin));
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
      Ref IV32 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
      Ref Acc = IREmit._Add(OpSize::i32Bit, IV32, IREmit._InlineConstant(1));
      Ref StoreAcc = IREmit._StoreRegister(Acc, OpSize::i32Bit);
      StoreAcc->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;

      Ref IV64 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref NextIV64 = IREmit._AddWithFlags(OpSize::i64Bit, IV64, IREmit._InlineConstant(1));
      Ref StoreIV64 = IREmit._StoreRegister(NextIV64, OpSize::i64Bit);
      StoreIV64->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;

      Ref Bound64 = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      IREmit._SubNZCV(OpSize::i64Bit, NextIV64, Bound64);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);

      IREmit.SetCurrentCodeBlock(Exit);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x40), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(Blocks == 3);
  }

  SECTION("AddShift with constant shifted step matches and unrolls cleanly") {
    const uint32_t Blocks = RunPassAndValidate([](IREmitter& IREmit) {
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Pre = IREmit.CreateCodeNode(true, 0);
      auto Loop = IREmit.CreateCodeNode(false, 0x10);
      auto Exit = IREmit.CreateCodeNode(false, 0x40);
      Header.first->Blocks = IREmit.WrapNode(Pre);
      IREmit.LinkCodeBlocks(Pre, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Pre.first->Begin));
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
      Ref IV = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref NextIV = IREmit._AddShift(OpSize::i64Bit, IV, IREmit._InlineConstant(1), ShiftType::LSL, 2);
      Ref StoreIV = IREmit._StoreRegister(NextIV, OpSize::i64Bit);
      StoreIV->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;

      Ref Bound = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      IREmit._SubNZCV(OpSize::i64Bit, NextIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);

      IREmit.SetCurrentCodeBlock(Exit);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x40), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(Blocks == 5);
  }
}

TEST_CASE("LoopUnrollMediumAvx2 - Disassembly, unroll factors, spill safety, and negative guards") {
  for (bool SupportsAPFLG : {false, true}) {
    MediumAvx2Env Env({.O0 = false, .SupportsAPFLG = SupportsAPFLG, .EnableAVX = true, .Disassemble = true});

    SECTION(SupportsAPFLG ? "APFLG: Medium AVX2/SSE/mixed/countdown/copy-temp unroll with zero spills" :
                            "Non-APFLG: Medium AVX2/SSE/mixed/countdown/copy-temp unroll with zero spills") {
      CHECK(Env.GetIRUnrollFactor(X64_AVX2_FMA_MED) == 2);
      CHECK(Env.GetIRUnrollFactor(X64_SSE_PHYSICS_MED) == 2);
      CHECK(Env.GetIRUnrollFactor(X64_MIXED_WIDTH_ACCUM) == 2);
      CHECK(Env.GetIRUnrollFactor(X64_COUNTDOWN_VEC) == 2);
      CHECK(Env.GetIRUnrollFactor(X64_COUNTDOWN_ADD_NEG1_SSE) == 2);
      CHECK(Env.GetIRUnrollFactor(X64_MED_CONST_BOUND_0x8000) == 2);
      CHECK(Env.GetIRUnrollFactor(X64_SWAPPED_CMP_MED) == 2);
      CHECK(Env.GetIRUnrollFactor(X64_COPY_TEMP_LEA_IV) == 4);
      CHECK(Env.GetIRUnrollFactor(X64_PREUPDATE_COPY_CMP) == 4);

      // Negative guards: over-cap body, >8 active YMM upper halves, live incoming CF (adc).
      CHECK(Env.GetIRUnrollFactor(X64_OVERCAP_20OP_SSE) == 1);
      CHECK(Env.GetIRUnrollFactor(X64_HIGH_YMM_PRESSURE_9) == 1);
      CHECK(Env.GetIRUnrollFactor(X64_MED_LIVE_ADC_REJECT) == 1);

#ifdef VIXL_DISASSEMBLER
      // 1. AVX2 FMA medium loop: 2x unrolled, zero stack spills, zero [x28 avx_high inside Unrolled,
      //    zero ccmp inside Unrolled, hoisted Limit before Unrolled.
      {
        const auto& Lines = Env.CompileAndDisassemble(X64_AVX2_FMA_MED);
        REQUIRE(!Lines.empty());
        CHECK_FALSE(HasStackSpill(Lines));
        const auto Loops = FindBackwardLoops(Lines);
        REQUIRE(Loops.size() == 2);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ccmp") == 0);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "[x28") == 0);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "fmla ") == 8);
        CHECK(CountInRange(Lines, 0, Loops[0].StartIdx - 1, "sub ") >= 1);
      }

      // 2. SSE physics medium loop: 2x unrolled, zero spills, zero ccmp inside Unrolled.
      {
        const auto& Lines = Env.CompileAndDisassemble(X64_SSE_PHYSICS_MED);
        REQUIRE(!Lines.empty());
        CHECK_FALSE(HasStackSpill(Lines));
        const auto Loops = FindBackwardLoops(Lines);
        REQUIRE(Loops.size() == 2);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ccmp") == 0);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "fadd ") == 4);
      }

      // 3. Mixed-width 64-bit IV + 32-bit accumulator loop: 2x unrolled, zero spills.
      {
        const auto& Lines = Env.CompileAndDisassemble(X64_MIXED_WIDTH_ACCUM);
        REQUIRE(!Lines.empty());
        CHECK_FALSE(HasStackSpill(Lines));
        const auto Loops = FindBackwardLoops(Lines);
        REQUIRE(Loops.size() == 2);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "mul ") == 2);
      }

      // 4. AVX2 countdown loop (sub rcx, 1; jnz): 2x unrolled, zero spills, zero [x28 in Unrolled.
      {
        const auto& Lines = Env.CompileAndDisassemble(X64_COUNTDOWN_VEC);
        REQUIRE(!Lines.empty());
        CHECK_FALSE(HasStackSpill(Lines));
        const auto Loops = FindBackwardLoops(Lines);
        REQUIRE(Loops.size() == 2);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "[x28") == 0);
        CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "fmla ") == 8);
      }

      // 5. Over-cap & high-YMM-pressure negative guards stay single-loop (1x).
      {
        const auto& OverCapLines = Env.CompileAndDisassemble(X64_OVERCAP_20OP_SSE);
        CHECK(FindBackwardLoops(OverCapLines).size() == 1);

        const auto& HighYmmLines = Env.CompileAndDisassemble(X64_HIGH_YMM_PRESSURE_9);
        CHECK(FindBackwardLoops(HighYmmLines).size() == 1);
      }
#endif
    }
  }
}

TEST_CASE("LoopUnrollMediumAvx2 - O0 vs Opt differential equivalence across trip counts and edge cases") {
  auto RunFloat3BufPair = [](const fextl::vector<uint8_t>& Code, uint32_t StrideBytes, const fextl::vector<uint64_t>& Trips,
                             bool SupportsAPFLG = false) {
    constexpr size_t NumFloats = 1024;
    fextl::vector<FullRegState> BaseStates;
    fextl::vector<fextl::vector<uint8_t>> BaseA, BaseB;

    auto FillBuffers = [](uint8_t* A, uint8_t* B, uint8_t* C) {
      auto* FA = reinterpret_cast<float*>(A);
      auto* FB = reinterpret_cast<float*>(B);
      auto* FC = reinterpret_cast<float*>(C);
      for (size_t i = 0; i < NumFloats; ++i) {
        FA[i] = static_cast<float>((i * 7 + 1) & 63) * 0.125f - 2.0f;
        FB[i] = static_cast<float>((i * 11 + 3) & 31) * 0.0625f - 1.0f;
        FC[i] = static_cast<float>((i * 13 + 5) & 15) * 0.03125f - 0.25f;
      }
    };

    auto BuildInput = [&](MediumAvx2Env& E, uint64_t N) {
      FullRegState In {};
      In.RSI = reinterpret_cast<uint64_t>(E.PageA());
      In.RDI = reinterpret_cast<uint64_t>(E.PageB());
      In.R8 = reinterpret_cast<uint64_t>(E.PageC());
      In.RDX = N * StrideBytes;
      In.YMM[2] = MakeFloat8(0.0625f);
      In.YMM[3] = MakeFloat8(0.015625f);
      In.YMM[4] = MakeFloat8(0.99609375f);
      return In;
    };

    {
      MediumAvx2Env BaseEnv({.O0 = true, .SupportsAPFLG = SupportsAPFLG, .EnableAVX = true});
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (uint64_t N : Trips) {
        FillBuffers(BaseEnv.PageA(), BaseEnv.PageB(), BaseEnv.PageC());
        BaseStates.push_back(BaseEnv.Execute(RIP, BuildInput(BaseEnv, N)));
        BaseA.emplace_back(BaseEnv.PageA(), BaseEnv.PageA() + NumFloats * sizeof(float));
        BaseB.emplace_back(BaseEnv.PageB(), BaseEnv.PageB() + NumFloats * sizeof(float));
      }
    }
    {
      MediumAvx2Env OptEnv({.O0 = false, .SupportsAPFLG = SupportsAPFLG, .EnableAVX = true});
      REQUIRE(OptEnv.GetIRUnrollFactor(Code) == 2);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t idx = 0; idx < Trips.size(); ++idx) {
        FillBuffers(OptEnv.PageA(), OptEnv.PageB(), OptEnv.PageC());
        const auto OptOut = OptEnv.Execute(RIP, BuildInput(OptEnv, Trips[idx]));
        // Normalize pointer registers to relative offsets before comparing.
        FullRegState AdjOpt = OptOut;
        FullRegState AdjBase = BaseStates[idx];
        AdjOpt.RSI -= reinterpret_cast<uint64_t>(OptEnv.PageA());
        AdjOpt.RDI -= reinterpret_cast<uint64_t>(OptEnv.PageB());
        AdjOpt.R8 -= reinterpret_cast<uint64_t>(OptEnv.PageC());
        AdjBase.RSI = 0;
        AdjBase.RDI = 0;
        AdjBase.R8 = 0;
        CheckStatesMatch(AdjOpt, AdjBase);
        CHECK(std::memcmp(OptEnv.PageA(), BaseA[idx].data(), BaseA[idx].size()) == 0);
        CHECK(std::memcmp(OptEnv.PageB(), BaseB[idx].data(), BaseB[idx].size()) == 0);
      }
    }
  };

  SECTION("AVX2 FMA medium loop (non-APFLG and APFLG), guarded 0-trip, SSE physics, and swapped compare") {
    fextl::vector<uint64_t> Trips(kTripCounts.begin(), kTripCounts.end());
    fextl::vector<uint64_t> TripsZero(kTripCountsWithZero.begin(), kTripCountsWithZero.end());
    RunFloat3BufPair(X64_AVX2_FMA_MED, 32, Trips, false);
    RunFloat3BufPair(X64_AVX2_FMA_MED, 32, Trips, true);
    RunFloat3BufPair(X64_MED_AVX2_GUARDED_FOR, 32, TripsZero, false);
    RunFloat3BufPair(X64_SSE_PHYSICS_MED, 16, Trips, false);
    RunFloat3BufPair(X64_SWAPPED_CMP_MED, 16, Trips, false);
  }

  SECTION("AVX2 & SSE countdown loops (sub rcx, 1; jnz and add rcx, -1; jnz)") {
    auto RunCountdown = [](const fextl::vector<uint8_t>& Code, uint32_t StrideBytes) {
      constexpr size_t NumFloats = 1024;
      fextl::vector<FullRegState> BaseStates;
      fextl::vector<fextl::vector<uint8_t>> BaseA, BaseB;

      auto Fill = [](uint8_t* A, uint8_t* B) {
        auto* FA = reinterpret_cast<float*>(A);
        auto* FB = reinterpret_cast<float*>(B);
        for (size_t i = 0; i < NumFloats; ++i) {
          FA[i] = static_cast<float>((i * 5 + 1) & 31) * 0.0625f - 1.0f;
          FB[i] = static_cast<float>((i * 9 + 7) & 31) * 0.0625f - 1.0f;
        }
      };

      auto BuildIn = [&](MediumAvx2Env& E, uint64_t N) {
        FullRegState In {};
        In.RSI = reinterpret_cast<uint64_t>(E.PageA());
        In.RDI = reinterpret_cast<uint64_t>(E.PageB());
        In.RCX = N;
        In.YMM[2] = MakeFloat8(0.03125f);
        In.YMM[3] = MakeFloat8(0.0078125f);
        In.YMM[4] = MakeFloat8(-0.015625f);
        return In;
      };

      {
        MediumAvx2Env BaseEnv({.O0 = true, .EnableAVX = true});
        const uint64_t RIP = BaseEnv.StageCode(Code);
        for (uint64_t N : kTripCounts) {
          Fill(BaseEnv.PageA(), BaseEnv.PageB());
          auto Out = BaseEnv.Execute(RIP, BuildIn(BaseEnv, N));
          Out.RSI -= reinterpret_cast<uint64_t>(BaseEnv.PageA());
          Out.RDI -= reinterpret_cast<uint64_t>(BaseEnv.PageB());
          BaseStates.push_back(Out);
          BaseA.emplace_back(BaseEnv.PageA(), BaseEnv.PageA() + NumFloats * sizeof(float));
          BaseB.emplace_back(BaseEnv.PageB(), BaseEnv.PageB() + NumFloats * sizeof(float));
        }
      }
      {
        MediumAvx2Env OptEnv({.O0 = false, .EnableAVX = true});
        REQUIRE(OptEnv.GetIRUnrollFactor(Code) == 2);
        const uint64_t RIP = OptEnv.StageCode(Code);
        for (size_t idx = 0; idx < kTripCounts.size(); ++idx) {
          Fill(OptEnv.PageA(), OptEnv.PageB());
          auto OptOut = OptEnv.Execute(RIP, BuildIn(OptEnv, kTripCounts[idx]));
          OptOut.RSI -= reinterpret_cast<uint64_t>(OptEnv.PageA());
          OptOut.RDI -= reinterpret_cast<uint64_t>(OptEnv.PageB());
          CHECK(OptOut.RSI == kTripCounts[idx] * StrideBytes);
          CHECK(OptOut.RDI == kTripCounts[idx] * StrideBytes);
          CheckStatesMatch(OptOut, BaseStates[idx]);
          CHECK(std::memcmp(OptEnv.PageA(), BaseA[idx].data(), BaseA[idx].size()) == 0);
          CHECK(std::memcmp(OptEnv.PageB(), BaseB[idx].data(), BaseB[idx].size()) == 0);
        }
      }
    };

    RunCountdown(X64_COUNTDOWN_VEC, 32);
    RunCountdown(X64_COUNTDOWN_ADD_NEG1_SSE, 16);
  }

  SECTION("Mixed-width 64-bit IV + 32-bit accumulator loop matches O0 across all trip counts") {
    constexpr size_t NumU32 = 512;
    auto FillU32 = [](uint8_t* A, uint8_t* B, uint8_t* C) {
      auto* UA = reinterpret_cast<uint32_t*>(A);
      auto* UB = reinterpret_cast<uint32_t*>(B);
      auto* UC = reinterpret_cast<uint32_t*>(C);
      for (size_t i = 0; i < NumU32; ++i) {
        UA[i] = static_cast<uint32_t>(i * 2654435761U + 0x1357'9BDFU);
        UB[i] = static_cast<uint32_t>(i * 2246822519U + 0x2468'ACE1U);
        UC[i] = 0;
      }
    };

    fextl::vector<FullRegState> BaseStates;
    fextl::vector<fextl::vector<uint8_t>> BaseOut;
    {
      MediumAvx2Env BaseEnv({.O0 = true});
      const uint64_t RIP = BaseEnv.StageCode(X64_MIXED_WIDTH_ACCUM);
      for (uint64_t N : kTripCounts) {
        FillU32(BaseEnv.PageA(), BaseEnv.PageB(), BaseEnv.PageC());
        FullRegState In {};
        In.RAX = 0xDEAD'BEEF'1234'5678ULL;
        In.R8 = 0xCAFE'BABE'9ABC'DEF0ULL;
        In.RSI = reinterpret_cast<uint64_t>(BaseEnv.PageA());
        In.RDI = reinterpret_cast<uint64_t>(BaseEnv.PageB());
        In.R11 = reinterpret_cast<uint64_t>(BaseEnv.PageC());
        In.RDX = N;
        auto Out = BaseEnv.Execute(RIP, In);
        Out.RSI = Out.RDI = Out.R11 = 0;
        BaseStates.push_back(Out);
        BaseOut.emplace_back(BaseEnv.PageC(), BaseEnv.PageC() + NumU32 * sizeof(uint32_t));
      }
    }
    {
      MediumAvx2Env OptEnv({.O0 = false});
      REQUIRE(OptEnv.GetIRUnrollFactor(X64_MIXED_WIDTH_ACCUM) == 2);
      const uint64_t RIP = OptEnv.StageCode(X64_MIXED_WIDTH_ACCUM);
      for (size_t idx = 0; idx < kTripCounts.size(); ++idx) {
        FillU32(OptEnv.PageA(), OptEnv.PageB(), OptEnv.PageC());
        FullRegState In {};
        In.RAX = 0xDEAD'BEEF'1234'5678ULL;
        In.R8 = 0xCAFE'BABE'9ABC'DEF0ULL;
        In.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
        In.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());
        In.R11 = reinterpret_cast<uint64_t>(OptEnv.PageC());
        In.RDX = kTripCounts[idx];
        auto OptOut = OptEnv.Execute(RIP, In);
        OptOut.RSI = OptOut.RDI = OptOut.R11 = 0;
        CheckStatesMatch(OptOut, BaseStates[idx]);
        CHECK(std::memcmp(OptEnv.PageC(), BaseOut[idx].data(), BaseOut[idx].size()) == 0);
      }
    }
  }

  SECTION("Medium constant-bound non-AddSub ConstLimit (0x800, limit=0x7C0), copy-temp lea IV, and pre-update copy compare") {
    // 1. Medium constant-bound AVX2 loop starting at various distances from 0x800 (and past bound).
    {
      constexpr std::array<uint64_t, 12> Starts {0x800 - 32 * 64, 0x800 - 32 * 17, 0x800 - 32 * 9, 0x800 - 32 * 5,
                                                 0x800 - 32 * 4,  0x800 - 32 * 3,  0x800 - 32 * 2, 0x800 - 32 * 1,
                                                 0x800,           0x820,           0x800 - 32 * 7, 0x800 - 32 * 15};
      fextl::vector<FullRegState> BaseStates;
      fextl::vector<fextl::vector<uint8_t>> BaseA;
      auto Fill = [](uint8_t* A, uint8_t* B) {
        auto* FA = reinterpret_cast<float*>(A);
        auto* FB = reinterpret_cast<float*>(B);
        for (size_t i = 0; i < 1024; ++i) {
          FA[i] = static_cast<float>(i & 31) * 0.25f;
          FB[i] = static_cast<float>((i * 3) & 31) * 0.125f;
        }
      };
      {
        MediumAvx2Env BaseEnv({.O0 = true, .EnableAVX = true});
        const uint64_t RIP = BaseEnv.StageCode(X64_MED_CONST_BOUND_0x800);
        for (uint64_t S : Starts) {
          Fill(BaseEnv.PageA(), BaseEnv.PageB());
          FullRegState In {};
          In.RSI = reinterpret_cast<uint64_t>(BaseEnv.PageA());
          In.RDI = reinterpret_cast<uint64_t>(BaseEnv.PageB());
          In.RCX = S;
          In.YMM[2] = MakeFloat8(0.5f);
          In.YMM[3] = MakeFloat8(1.0f);
          auto Out = BaseEnv.Execute(RIP, In);
          Out.RSI = Out.RDI = 0;
          BaseStates.push_back(Out);
          BaseA.emplace_back(BaseEnv.PageA(), BaseEnv.PageA() + 4096);
        }
      }
      {
        MediumAvx2Env OptEnv({.O0 = false, .EnableAVX = true});
        REQUIRE(OptEnv.GetIRUnrollFactor(X64_MED_CONST_BOUND_0x800) == 2);
        const uint64_t RIP = OptEnv.StageCode(X64_MED_CONST_BOUND_0x800);
        for (size_t idx = 0; idx < Starts.size(); ++idx) {
          Fill(OptEnv.PageA(), OptEnv.PageB());
          FullRegState In {};
          In.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
          In.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());
          In.RCX = Starts[idx];
          In.YMM[2] = MakeFloat8(0.5f);
          In.YMM[3] = MakeFloat8(1.0f);
          auto OptOut = OptEnv.Execute(RIP, In);
          OptOut.RSI = OptOut.RDI = 0;
          CheckStatesMatch(OptOut, BaseStates[idx]);
          CHECK(std::memcmp(OptEnv.PageA(), BaseA[idx].data(), BaseA[idx].size()) == 0);
        }
      }
    }

    // 2. Copy-through-temp lea IV and pre-update copied IV compare across trip counts + Bound == IV.
    for (const auto& Code : {X64_COPY_TEMP_LEA_IV, X64_PREUPDATE_COPY_CMP}) {
      fextl::vector<FullRegState> BaseStates;
      auto FillU64 = [](uint8_t* A) {
        auto* U = reinterpret_cast<uint64_t*>(A);
        for (size_t i = 0; i < 256; ++i) {
          U[i] = 0x1000'0000'0000'0001ULL * (i + 1);
        }
      };
      {
        MediumAvx2Env BaseEnv({.O0 = true});
        FillU64(BaseEnv.PageA());
        const uint64_t RIP = BaseEnv.StageCode(Code);
        for (uint64_t N : kTripCountsWithZero) {
          FullRegState In {};
          In.RAX = 0x55AAULL;
          In.RCX = 0;
          In.RDX = N;
          In.RSI = reinterpret_cast<uint64_t>(BaseEnv.PageA());
          auto Out = BaseEnv.Execute(RIP, In);
          Out.RSI = 0;
          BaseStates.push_back(Out);
        }
      }
      {
        MediumAvx2Env OptEnv({.O0 = false});
        FillU64(OptEnv.PageA());
        REQUIRE(OptEnv.GetIRUnrollFactor(Code) == 4);
        const uint64_t RIP = OptEnv.StageCode(Code);
        for (size_t idx = 0; idx < kTripCountsWithZero.size(); ++idx) {
          FullRegState In {};
          In.RAX = 0x55AAULL;
          In.RCX = 0;
          In.RDX = kTripCountsWithZero[idx];
          In.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
          auto OptOut = OptEnv.Execute(RIP, In);
          OptOut.RSI = 0;
          CheckStatesMatch(OptOut, BaseStates[idx]);
        }
      }
    }
  }

  SECTION("32-bit wrap-around, INT32_MIN/INT32_MAX/UINT32_MAX, and 64-bit boundary stress") {
    constexpr uint64_t Hi = 0xBEEF'0000'0000'0000ULL;
    constexpr uint32_t I32Max = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    constexpr uint32_t I32Min = static_cast<uint32_t>(std::numeric_limits<int32_t>::min());

    auto Run32WrapBatch = [&](const fextl::vector<uint8_t>& Code, const fextl::vector<std::pair<uint64_t, uint64_t>>& Pairs) {
      fextl::vector<FullRegState> BaseStates;
      {
        MediumAvx2Env BaseEnv({.O0 = true});
        *reinterpret_cast<uint32_t*>(BaseEnv.PageA()) = 0x9E37'79B9U;
        const uint64_t RIP = BaseEnv.StageCode(Code);
        for (const auto& [Start, Bound] : Pairs) {
          FullRegState In {};
          In.RAX = 0x1111'2222'3333'4444ULL;
          In.RBX = 0x5555'6666'7777'8888ULL;
          In.R10 = 0xAAAA'BBBB'CCCC'DDDDULL;
          In.RCX = Start;
          In.RDX = Bound;
          In.RSI = reinterpret_cast<uint64_t>(BaseEnv.PageA());
          In.RDI = reinterpret_cast<uint64_t>(BaseEnv.PageB());
          auto Out = BaseEnv.Execute(RIP, In);
          Out.RSI = Out.RDI = 0;
          BaseStates.push_back(Out);
        }
      }
      {
        MediumAvx2Env OptEnv({.O0 = false});
        *reinterpret_cast<uint32_t*>(OptEnv.PageA()) = 0x9E37'79B9U;
        REQUIRE(OptEnv.GetIRUnrollFactor(Code) == 2);
        const uint64_t RIP = OptEnv.StageCode(Code);
        for (size_t idx = 0; idx < Pairs.size(); ++idx) {
          FullRegState In {};
          In.RAX = 0x1111'2222'3333'4444ULL;
          In.RBX = 0x5555'6666'7777'8888ULL;
          In.R10 = 0xAAAA'BBBB'CCCC'DDDDULL;
          In.RCX = Pairs[idx].first;
          In.RDX = Pairs[idx].second;
          In.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
          In.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());
          auto OptOut = OptEnv.Execute(RIP, In);
          OptOut.RSI = OptOut.RDI = 0;
          CheckStatesMatch(OptOut, BaseStates[idx]);
        }
      }
    };

    // Wrap across UINT32_MAX -> 0 with non-zero upper 32 bits.
    Run32WrapBatch(X64_MED_MIXED_32IV_NEQ, {
                                             {Hi | 0xFFFF'FFFFU, Hi | 0U}, // 1 iter
                                             {Hi | 0xFFFF'FFFEU, Hi | 0U}, // 2 iters
                                             {Hi | 0xFFFF'FFFDU, Hi | 0U}, // 3 iters
                                             {Hi | 0xFFFF'FFFEU, Hi | 2U}, // 4 iters across wrap
                                             {Hi | 0xFFFF'FFFDU, Hi | 2U}, // 5 iters across wrap
                                             {Hi | 0xFFFF'FFF8U, Hi | 7U}, // 15 iters across wrap
                                           });

    // Signed 32-bit up-count near INT32_MAX, INT32_MIN, Bound == IV, and INT32_MAX -> INT32_MIN wrap.
    Run32WrapBatch(X64_MED_MIXED_32IV_SLT, {
                                             {Hi | (I32Max - 1U), Hi | I32Max},
                                             {Hi | (I32Max - 2U), Hi | I32Max},
                                             {Hi | (I32Max - 3U), Hi | I32Max},
                                             {Hi | (I32Max - 9U), Hi | I32Max},
                                             {Hi | I32Min, Hi | (I32Min + 5U)},
                                             {Hi | (I32Max - 1U), Hi | (I32Max - 1U)}, // Bound == IV on entry
                                             {Hi | I32Max, Hi | I32Min},               // Signed wrap + B.VS Limit overflow guard
                                             {Hi | I32Max, Hi | (I32Min + 2U)},        // 3 iters crossing INT32_MAX -> INT32_MIN
                                             {Hi | (I32Max - 1U), Hi | (I32Min + 1U)},
                                           });

    // Signed 32-bit down-count near INT32_MIN, INT32_MAX, Bound == IV, and INT32_MIN -> INT32_MAX wrap.
    Run32WrapBatch(X64_MED_MIXED_32IV_SGT_DN, {
                                                {Hi | (I32Min + 1U), Hi | I32Min},
                                                {Hi | (I32Min + 2U), Hi | I32Min},
                                                {Hi | (I32Min + 3U), Hi | I32Min},
                                                {Hi | (I32Min + 9U), Hi | I32Min},
                                                {Hi | I32Max, Hi | (I32Max - 5U)},
                                                {Hi | (I32Min + 1U), Hi | (I32Min + 1U)}, // Bound == IV on entry
                                                {Hi | I32Min, Hi | I32Max},               // Signed wrap + B.VS Limit overflow guard
                                                {Hi | I32Min, Hi | (I32Max - 2U)},        // 3 iters crossing INT32_MIN -> INT32_MAX
                                                {Hi | (I32Min + 1U), Hi | (I32Max - 1U)},
                                              });

    // 64-bit unsigned extreme boundary on copy-through-temp lea IV loop.
    {
      constexpr uint64_t U64Max = std::numeric_limits<uint64_t>::max();
      fextl::vector<std::pair<uint64_t, uint64_t>> Cases {
        {U64Max - 1, U64Max},
        {U64Max - 2, U64Max},
        {U64Max - 4, U64Max},
        {U64Max - 5, U64Max},
        {U64Max - 9, U64Max},
        {U64Max, 2},
        {10, 10},
        {20, 5},
      };
      fextl::vector<FullRegState> BaseStates;
      {
        MediumAvx2Env BaseEnv({.O0 = true});
        const uint64_t RIP = BaseEnv.StageCode(X64_COPY_TEMP_LEA_IV_PURE);
        for (const auto& [S, B] : Cases) {
          BaseStates.push_back(BaseEnv.Execute(RIP, {.RAX = 3, .RCX = S, .RDX = B, .RBX = 0x1000'0001ULL}));
        }
      }
      {
        MediumAvx2Env OptEnv({.O0 = false});
        REQUIRE(OptEnv.GetIRUnrollFactor(X64_COPY_TEMP_LEA_IV_PURE) == 4);
        const uint64_t RIP = OptEnv.StageCode(X64_COPY_TEMP_LEA_IV_PURE);
        for (size_t idx = 0; idx < Cases.size(); ++idx) {
          const auto OptOut = OptEnv.Execute(RIP, {.RAX = 3, .RCX = Cases[idx].first, .RDX = Cases[idx].second, .RBX = 0x1000'0001ULL});
          CheckStatesMatch(OptOut, BaseStates[idx]);
        }
      }
    }
  }
}

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
TEST_CASE("LoopUnrollMediumAvx2 - Exact mid-loop SIGSEGV RIP and guest state in 2x AVX2 Unrolled & Epilogue") {
  MediumAvx2Env OptEnv({.O0 = false, .EnableAVX = true});
  REQUIRE(OptEnv.GetIRUnrollFactor(X64_MED_FAULT_AVX2) == 2);
  const uint64_t GuestRIP = OptEnv.StageCode(X64_MED_FAULT_AVX2);
  const uint64_t ExpectedFaultRIP = GuestRIP + X64_MED_FAULT_LOAD_OFFSET;
  const uint64_t GuardAddr = reinterpret_cast<uint64_t>(OptEnv.GuardPage());

  // TotalIters = 6 -> Guard enters 2x Unrolled: pass 1 covers (0, 1), pass 2 covers (2, 3),
  // then Epilogue covers (4, 5). Fault on elements 2 (Unrolled Iter 1), 3 (Unrolled Iter 2),
  // and 5 (Epilogue) and assert exact RIP, RCX, RSI, RDI, prefix stores, and 3 distinct host PCs.
  const std::array<size_t, 3> FaultPositions {2, 3, 5};
  std::array<FaultCaptureResult, 3> Captures {};

  for (size_t idx = 0; idx < FaultPositions.size(); ++idx) {
    const size_t ValidVecs = FaultPositions[idx];
    auto* SrcBase = reinterpret_cast<float*>(OptEnv.PageA());
    auto* DstBase = reinterpret_cast<float*>(OptEnv.GuardPage() - ValidVecs * 32);
    for (size_t i = 0; i < 64; ++i) {
      SrcBase[i] = static_cast<float>(i + 1);
    }
    for (size_t i = 0; i < ValidVecs * 8; ++i) {
      DstBase[i] = 2.0f;
    }

    FullRegState In {};
    In.RSI = reinterpret_cast<uint64_t>(SrcBase);
    In.RDI = reinterpret_cast<uint64_t>(DstBase);
    In.RDX = 6;
    In.YMM[2] = MakeFloat8(0.5f);
    In.YMM[3] = MakeFloat8(1.0f);
    In.YMM[4] = MakeFloat8(0.25f);

    Captures[idx] = OptEnv.ExecuteExpectingSegfault(GuestRIP, In);
    REQUIRE(Captures[idx].Faulted);
    CHECK(Captures[idx].RestoredRIP == ExpectedFaultRIP);
    CHECK(Captures[idx].RCX == ValidVecs);
    CHECK(Captures[idx].RSI == reinterpret_cast<uint64_t>(SrcBase) + ValidVecs * 32);
    CHECK(Captures[idx].RDI == GuardAddr);
    // Element ValidVecs was NOT overwritten in SrcBase because [rdi] faulted before the store.
    CHECK(SrcBase[ValidVecs * 8] == static_cast<float>(ValidVecs * 8 + 1));
    // Prior elements WERE updated in both low and high 128-bit YMM lanes:
    // SrcBase[0] = 1.0 + 2.0*0.5 + 1.0 = 3.0, SrcBase[4] = 5.0 + 2.0*0.5 + 1.0 = 7.0.
    CHECK(SrcBase[0] == 3.0f);
    CHECK(SrcBase[4] == 7.0f);
  }

  CHECK(Captures[0].FaultHostPC != Captures[1].FaultHostPC);
  CHECK(Captures[0].FaultHostPC != Captures[2].FaultHostPC);
  CHECK(Captures[1].FaultHostPC != Captures[2].FaultHostPC);
}
#endif

#ifdef VIXL_SIMULATOR
TEST_CASE("LoopUnrollMediumAvx2 - Dynamic ARM64 instruction and taken-branch reduction (2x)") {
  auto RunSimCount = [](const fextl::vector<uint8_t>& Code, uint32_t StrideBytes, bool IsCountdown) {
    MediumAvx2Env OptEnv({.O0 = false, .EnableAVX = true});
    auto* FA = reinterpret_cast<float*>(OptEnv.PageA());
    auto* FB = reinterpret_cast<float*>(OptEnv.PageB());
    auto* FC = reinterpret_cast<float*>(OptEnv.PageC());
    for (size_t i = 0; i < 1024; ++i) {
      FA[i] = static_cast<float>((i & 31) + 1) * 0.25f;
      FB[i] = static_cast<float>((i & 15) + 1) * 0.5f;
      FC[i] = static_cast<float>((i & 7) + 1) * 0.125f;
    }
    FullRegState In {};
    In.RSI = reinterpret_cast<uint64_t>(OptEnv.PageA());
    In.RDI = reinterpret_cast<uint64_t>(OptEnv.PageB());
    In.R8 = reinterpret_cast<uint64_t>(OptEnv.PageC());
    In.R11 = reinterpret_cast<uint64_t>(OptEnv.PageC());
    if (IsCountdown) {
      In.RCX = 64;
    } else {
      In.RDX = 64ULL * StrideBytes;
    }
    In.YMM[2] = MakeFloat8(0.5f);
    In.YMM[3] = MakeFloat8(0.25f);
    In.YMM[4] = MakeFloat8(0.95f);

    FullRegState Out {};
    const auto Stats = OptEnv.ExecuteAndCountSim(Code, In, Out);
    // 64 iterations at 2x unroll -> 31 taken backedges in Unrolled + 1 in Epilogue + 1 ret = ~33 (vs ~65 at 1x).
    CHECK(Stats.TakenBranches <= 36);
    return Stats;
  };

  const auto Avx2Stats = RunSimCount(X64_AVX2_FMA_MED, 32, false);
  const auto SseStats = RunSimCount(X64_SSE_PHYSICS_MED, 16, false);
  const auto MixedStats = RunSimCount(X64_MIXED_WIDTH_ACCUM, 1, false);
  const auto CntStats = RunSimCount(X64_COUNTDOWN_VEC, 32, true);
  CHECK(Avx2Stats.Instructions > 0);
  CHECK(SseStats.Instructions > 0);
  CHECK(MixedStats.Instructions > 0);
  CHECK(CntStats.Instructions > 0);
}
#endif
