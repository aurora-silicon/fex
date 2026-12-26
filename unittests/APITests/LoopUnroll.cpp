// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/IR/PassManager.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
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
    return {0, UINT64_MAX, true};
  }
};

// Portable low-32-bit allocation for 32-bit x86 guest tests (avoids non-portable MAP_32BIT on AArch64).
void* AllocLow32(size_t Size) {
  for (uint64_t Hint = 0x2000'0000ULL; Hint < 0x7000'0000ULL; Hint += 0x0100'0000ULL) {
    void* Ptr = ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
      return Ptr;
    }
    ::munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct ExecStats {
  uint64_t Instructions = 0;
  uint64_t TakenBranches = 0;
};

struct RegState {
  uint64_t RAX = 0;
  uint64_t RCX = 0;
  uint64_t RDX = 0;
  uint64_t RBX = 0;
  uint64_t RDI = 0;
  uint64_t RSI = 0;
};

struct FaultCaptureResult {
  bool Faulted = false;
  uint64_t FaultHostPC = 0;
  uint64_t RestoredRIP = 0;
  uint64_t RAX = 0;
  uint64_t RCX = 0;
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

struct LoopExecEnv {
  bool Is64Bit = true;
  bool DisableOpts = false;
  size_t PageSize = 4096;
  uint64_t SentinelStopRIP = 0;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};

  // Layout of Mem:
  //   [0 * PageSize]: CodePage (RW)
  //   [1 * PageSize]: StackPage (RW)
  //   [2 * PageSize]: ArrayPage (RW)
  //   [3 * PageSize]: GuardPage (PROT_NONE, immediately following ArrayPage)
  uint8_t* Mem {};
  size_t TotalMemSize = 0;
  size_t CodeCursor = 0;

  explicit LoopExecEnv(bool Is64BitMode = true, bool O0 = false, bool SupportsAPFLG = false, bool EnableAVX = false)
    : Is64Bit(Is64BitMode)
    , DisableOpts(O0) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * 4;
    SentinelStopRIP = Is64Bit ? 0x0000'DEAD'BEEF'0000ULL : 0x0000'0000'00FE'E000ULL;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, O0 ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAPFLG = SupportsAPFLG;
    if (EnableAVX) {
      HostFeatures.ProcessFeatures.SupportsAVX = true;
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    }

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
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    if (Is64Bit) {
      Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    } else {
      Mem = static_cast<uint8_t*>(AllocLow32(TotalMemSize));
    }
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 2);
    REQUIRE(::mprotect(Mem + PageSize * 3, PageSize, PROT_NONE) == 0);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~LoopExecEnv() {
    if (Mem && Mem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(Mem, TotalMemSize);
      } else {
        ::munmap(Mem, TotalMemSize);
      }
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

  uint8_t* ArrayPage() const {
    return Mem + PageSize * 2;
  }

  uint8_t* GuardPage() const {
    return Mem + PageSize * 3;
  }

  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(Mem + PageSize + PageSize / 2);
  }

  uint64_t StageCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 128);
    if (CodeCursor + 128 > PageSize) {
      CTX->ClearCodeCache(Thread);
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
      CodeCursor = 0;
      std::memset(Mem, 0xCC, PageSize);
    }
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += 128;
    std::memset(Dst, 0xCC, 128);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  uint32_t GetIRBlockCount(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Res = Impl()->GenerateIR(Thread, RIP, false, 256);
    REQUIRE(Res.IRView.has_value());
    const uint32_t Blocks = Res.IRView->GetHeader()->BlockCount;
    Thread->OpDispatcher->DelayedDisownBuffer();
    return Blocks;
  }

  // Returns the detected unroll factor (1 = not unrolled, 2 = 2x, 4 = 4x) by comparing the
  // guest-opcode / architectural-GPR-write counts of the Unrolled and Epilogue self-loop blocks
  // sharing GuestEntryOffset.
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

  RegState Execute(uint64_t GuestRIP, const RegState& In) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));

    const uint64_t SP = StackPtr();
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(SP) = static_cast<uint32_t>(SentinelStopRIP);
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.rip = GuestRIP;

    CTX->ExecuteThread(Thread);

    RegState Out {};
    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    Out.RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX];
    Out.RDX = Frame->State.gregs[FEXCore::X86State::REG_RDX];
    Out.RBX = Frame->State.gregs[FEXCore::X86State::REG_RBX];
    Out.RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI];
    Out.RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI];
    return Out;
  }

#ifdef VIXL_SIMULATOR
  ExecStats ExecuteAndCountSim(const fextl::vector<uint8_t>& Bytes, const RegState& In, RegState& Out) {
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
    const uint64_t SP = StackPtr();
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(SP) = static_cast<uint32_t>(SentinelStopRIP);
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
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
    return Stats;
  }
#endif

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
  FaultCaptureResult ExecuteExpectingSegfault(uint64_t GuestRIP, const RegState& In) {
    // Compile ahead of time so LookupCache holds the block and DebugData is registered for RestoreRIPFromHostPC.
    CTX->CompileRIP(Thread, GuestRIP);

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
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
      Res.RDI = ReadGuestGPR(FEXCore::X86State::REG_RDI);
    }

    REQUIRE(::sigaction(SIGSEGV, &OldSA, nullptr) == 0);
    return Res;
  }
#endif
};

fextl::vector<uint8_t> WithInitialCF(fextl::vector<uint8_t> Bytes, bool SetCF) {
  REQUIRE(!Bytes.empty());
  Bytes[0] = SetCF ? 0xF9 : 0xF8; // stc vs clc
  return Bytes;
}

void CheckEquivalence(const RegState& Opt, const RegState& Base, bool Is64Bit) {
  const uint64_t Mask = Is64Bit ? ~0ULL : 0xFFFF'FFFFULL;
  CHECK((Opt.RAX & Mask) == (Base.RAX & Mask));
  CHECK((Opt.RCX & Mask) == (Base.RCX & Mask));
  CHECK((Opt.RDX & Mask) == (Base.RDX & Mask));
  CHECK((Opt.RDI & Mask) == (Base.RDI & Mask));
  CHECK((Opt.RSI & Mask) == (Base.RSI & Mask));
  CHECK((Opt.RBX & EFLAGS_ARITH_MASK) == (Base.RBX & EFLAGS_ARITH_MASK));
}

// Parametric x86 loop builders (assemble-verified with nasm).
// Jcc opcodes: 0x72=jb(ULT), 0x73=jae(UGE), 0x75=jne(NEQ), 0x76=jbe(ULE),
//              0x77=ja(UGT), 0x7C=jl(SLT), 0x7D=jge(SGE), 0x7E=jle(SLE), 0x7F=jg(SGT).
fextl::vector<uint8_t> MakeRegBoundLoop64(bool IsCountUp, uint8_t Step, uint8_t JccOp) {
  const uint8_t ModRM = IsCountUp ? 0xC1 : 0xE9; // add rcx, imm8 vs sub rcx, imm8
  return {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, ModRM, Step, 0x48, 0x39, 0xD1, JccOp, 0xF4, 0x9C, 0x5B, 0xC3};
}

fextl::vector<uint8_t> MakeConstBoundLoop64(bool IsCountUp, uint8_t Step, int32_t Bound, uint8_t JccOp) {
  const uint8_t ModRM = IsCountUp ? 0xC1 : 0xE9;
  const uint32_t U = static_cast<uint32_t>(Bound);
  return {0xF8,
          0x48,
          0x01,
          0xC8,
          0x48,
          0x83,
          ModRM,
          Step,
          0x48,
          0x81,
          0xF9,
          static_cast<uint8_t>(U & 0xFF),
          static_cast<uint8_t>((U >> 8) & 0xFF),
          static_cast<uint8_t>((U >> 16) & 0xFF),
          static_cast<uint8_t>((U >> 24) & 0xFF),
          JccOp,
          0xF0,
          0x9C,
          0x5B,
          0xC3};
}

fextl::vector<uint8_t> MakeRegBoundLoop32(bool IsCountUp, uint8_t Step, uint8_t JccOp) {
  const uint8_t ModRM = IsCountUp ? 0xC1 : 0xE9;
  return {0xF8, 0x01, 0xC8, 0x83, ModRM, Step, 0x39, 0xD1, JccOp, 0xF7, 0x9C, 0x5B, 0xC3};
}

fextl::vector<uint8_t> MakeConstBoundLoop32(bool IsCountUp, uint8_t Step, int32_t Bound, uint8_t JccOp) {
  const uint8_t ModRM = IsCountUp ? 0xC1 : 0xE9;
  const uint32_t U = static_cast<uint32_t>(Bound);
  return {0xF8,
          0x01,
          0xC8,
          0x83,
          ModRM,
          Step,
          0x81,
          0xF9,
          static_cast<uint8_t>(U & 0xFF),
          static_cast<uint8_t>((U >> 8) & 0xFF),
          static_cast<uint8_t>((U >> 16) & 0xFF),
          static_cast<uint8_t>((U >> 24) & 0xFF),
          JccOp,
          0xF3,
          0x9C,
          0x5B,
          0xC3};
}

// Preheader-guarded 0-trip-safe `for (rcx; rcx < rdx; rcx += 1)` loop.
const fextl::vector<uint8_t> X64_GUARDED_FOR {0xF8, 0x48, 0x39, 0xD1, 0x73, 0x0C, 0x48, 0x01, 0xC8, 0x48, 0x83,
                                              0xC1, 0x01, 0x48, 0x39, 0xD1, 0x72, 0xF4, 0x9C, 0x5B, 0xC3};

// Assemble-verified x86-64 snippets (all start with a preheader op so the loop is not block 0).
const fextl::vector<uint8_t> X64_DEC_JNZ {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DEC_PRESERVE_CF {0xF8, 0x4C, 0x8B, 0x07, 0x4A, 0x8D, 0x04, 0x00, 0x48, 0x8D,
                                                  0x7F, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xF0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_JNZ {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48,
                                           0x83, 0xE9, 0x01, 0x75, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DEC32_JNZ {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0xFF, 0xC9, 0x75, 0xF5, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_INC_JNZ {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0xFF, 0xC1, 0x75, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_JNZ {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x83, 0xC1, 0x01, 0x75, 0xF6, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_MCPY_DEC_JNZ {0xF8, 0x48, 0x8B, 0x06, 0x48, 0x89, 0x07, 0x48, 0x83, 0xC6, 0x08, 0x48,
                                               0x83, 0xC7, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xED, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DEC2_LIVE_EXIT {0xF8, 0x48, 0x03, 0x07, 0x48, 0x33, 0x57, 0x08, 0x48, 0x83,
                                                 0xC7, 0x10, 0x48, 0xFF, 0xC9, 0x75, 0xF0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DEC2_KILL_EXIT {0xF8, 0x48, 0x03, 0x07, 0x48, 0x33, 0x57, 0x08, 0x48, 0x83, 0xC7, 0x10,
                                                 0x48, 0xFF, 0xC9, 0x75, 0xF0, 0x48, 0x31, 0xD0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_CMP_JB {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x83, 0xC1, 0x01,
                                              0x48, 0x39, 0xD1, 0x72, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_CMP_JA {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01,
                                              0x48, 0x39, 0xD1, 0x77, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADC_DEC_JNZ {0xF8, 0x48, 0x13, 0x07, 0x48, 0x83, 0xC7, 0x08,
                                              0x48, 0xFF, 0xC9, 0x75, 0xF4, 0x9C, 0x5B, 0xC3};

// Tiny real-world FP/SIMD/AVX/LEA/stride/idiom 4x loops (assemble-verified with nasm).
const fextl::vector<uint8_t> X64_FP_SUM {0x0F, 0x57, 0xC0, 0xF3, 0x0F, 0x58, 0x07, 0x48, 0x83, 0xC7, 0x04, 0x48,
                                         0x39, 0xF7, 0x72, 0xF3, 0x66, 0x0F, 0x7E, 0xC0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DOT_PRODUCT {0x0F, 0x57, 0xC0, 0xF3, 0x0F, 0x10, 0x0C, 0x8F, 0xF3, 0x0F, 0x59,
                                              0x0C, 0x8E, 0xF3, 0x0F, 0x58, 0xC1, 0x48, 0xFF, 0xC1, 0x48, 0x39,
                                              0xD1, 0x72, 0xEA, 0x66, 0x0F, 0x7E, 0xC0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SIMD_SCALE {0xF3, 0x0F, 0x10, 0x08, 0x0F, 0xC6, 0xC9, 0x00, 0x0F, 0x10, 0x06, 0x0F, 0x59,
                                             0xC1, 0x0F, 0x11, 0x07, 0x48, 0x83, 0xC6, 0x10, 0x48, 0x83, 0xC7, 0x10, 0x48,
                                             0x39, 0xD6, 0x72, 0xEA, 0x66, 0x0F, 0x7E, 0xC0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_PTR_STRIDE16_JB {0x0F, 0x57, 0xC0, 0x0F, 0x58, 0x06, 0x48, 0x83, 0xC6, 0x10, 0x48,
                                                  0x39, 0xFE, 0x72, 0xF4, 0x66, 0x0F, 0x7E, 0xC0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_PTR_STRIDE16_JNE {0x0F, 0x57, 0xC0, 0x0F, 0x58, 0x06, 0x48, 0x83, 0xC6, 0x10, 0x48,
                                                   0x39, 0xFE, 0x75, 0xF4, 0x66, 0x0F, 0x7E, 0xC0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_AVX_FMA_DOT {0xC5, 0xF8, 0x57, 0xC0, 0xC5, 0xFC, 0x10, 0x0C, 0x0F, 0xC4, 0xE2, 0x75, 0xB8, 0x04,
                                              0x0E, 0x48, 0x83, 0xC1, 0x20, 0x48, 0x39, 0xD1, 0x72, 0xEC, 0xC4, 0xE3, 0x7D, 0x19,
                                              0xC1, 0x01, 0xC5, 0xF8, 0x58, 0xC1, 0xC5, 0xF9, 0x7E, 0xC0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_LEA64_CMP_JB {0xF8, 0x48, 0x03, 0x04, 0xCF, 0x48, 0x8D, 0x49, 0x01,
                                               0x48, 0x39, 0xD1, 0x72, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_LEA32_CMP_JB {0xF8, 0x01, 0xC8, 0x8D, 0x49, 0x01, 0x39, 0xD1, 0x72, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_LEA_PTR_JNE {0xF8, 0x48, 0x03, 0x07, 0x48, 0x8D, 0x7F, 0x08,
                                              0x48, 0x39, 0xF7, 0x75, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD_NEG1_JNZ {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48,
                                               0x83, 0xC1, 0xFF, 0x75, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB2_JA {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x02, 0x77, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB2_JAE {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x02, 0x73, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB2_JG {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x02, 0x7F, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB2_JGE {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x02, 0x7D, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_SUB1_JNS {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xE9, 0x01, 0x79, 0xF7, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_DEC_JNS {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48, 0xFF, 0xC9, 0x79, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD1_JS {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x01, 0x78, 0xF7, 0x9C, 0x5B, 0xC3};

// Medium 2x loop (9 guest ops, ~65 raw ops, live dec rmif fixup) and tiny constant-bound 4x->2x fallback.
const fextl::vector<uint8_t> X64_MEDIUM_2X_DEC {0xF8, 0x48, 0x03, 0x07, 0x48, 0x33, 0x57, 0x08, 0x48, 0x03, 0x47, 0x10,
                                                0x48, 0x33, 0x57, 0x18, 0x48, 0x03, 0x47, 0x20, 0x48, 0x33, 0x57, 0x28,
                                                0x48, 0x83, 0xC7, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xE0, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_TINY_BOUND3_FALLBACK2X {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xC1, 0x01, 0x48,
                                                         0x83, 0xF9, 0x03, 0x72, 0xF3, 0x9C, 0x5B, 0xC3};

// Faulting loop: xor eax, eax (2B); .L: add rax, [rdi] (offset 2); add rdi, 8; dec rcx; jnz .L; ret
const fextl::vector<uint8_t> X64_FAULT_LOOP {0x31, 0xC0, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xF4, 0xC3};
constexpr uint64_t X64_FAULT_LOAD_OFFSET = 2;

// Negative safety filter snippets.
const fextl::vector<uint8_t> X64_LOCK_ATOMIC {0xF8, 0xF0, 0x48, 0x83, 0x07, 0x01, 0x48, 0xFF, 0xC9, 0x75, 0xF6, 0xC3};
const fextl::vector<uint8_t> X64_MOD_BOUND {0xF8, 0x48, 0x01, 0xC8, 0x48, 0x83, 0xEA, 0x01, 0x48,
                                            0x83, 0xC1, 0x01, 0x48, 0x39, 0xD1, 0x72, 0xF0, 0xC3};
const fextl::vector<uint8_t> X64_ENTRY_SELF {0x48, 0xFF, 0xC9, 0x75, 0xFB, 0xC3};
const fextl::vector<uint8_t> X64_DEC_JA_REJECT {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08,
                                                0x48, 0xFF, 0xC9, 0x77, 0xF4, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_ADD_NEG1_JA_REJECT {0xF8, 0x48, 0x03, 0x07, 0x48, 0x83, 0xC7, 0x08, 0x48,
                                                     0x83, 0xC1, 0xFF, 0x77, 0xF3, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X64_BIG_BODY_18OPS {
  0xF8, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0,
  0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48,
  0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0xFF, 0xC9, 0x75, 0xCB, 0xC3,
};

// Assemble-verified x86-32 snippets.
const fextl::vector<uint8_t> X32_DEC_JNZ {0xF8, 0x03, 0x07, 0x83, 0xC7, 0x04, 0x49, 0x75, 0xF8, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_INC_JNZ {0xF8, 0x03, 0x04, 0x8F, 0x41, 0x75, 0xFA, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_ADD1_JNZ {0xF8, 0x03, 0x04, 0x8F, 0x83, 0xC1, 0x01, 0x75, 0xF8, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_ADD1_CMP_JB {0xF8, 0x03, 0x04, 0x8F, 0x83, 0xC1, 0x01, 0x39, 0xD1, 0x72, 0xF6, 0x9C, 0x5B, 0xC3};
const fextl::vector<uint8_t> X32_ADC_DEC_JNZ {0xF8, 0x13, 0x07, 0x83, 0xC7, 0x04, 0x49, 0x75, 0xF8, 0x9C, 0x5B, 0xC3};

constexpr std::array<uint64_t, 16> ExhaustiveTripCounts {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64};
constexpr std::array<uint64_t, 17> ExhaustiveTripCountsWithZero {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64};
} // namespace

TEST_CASE("LoopUnroll E2E - x86-64 4x tiny loops, 2x medium loops, and idioms match O0") {
  auto RunPair = [](const fextl::vector<uint8_t>& Code, const fextl::vector<RegState>& Cases, uint32_t ExpectedFactor = 4,
                    bool SupportsAPFLG = false) {
    fextl::vector<RegState> BaseResults;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/true, /*O0=*/true, SupportsAPFLG);
      auto* Arr = reinterpret_cast<uint64_t*>(BaseEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFF'FFFF'FFFFULL : (0x1000'0000'0000'0001ULL * (i + 1));
      }
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (auto In : Cases) {
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RDI == 2) {
          In.RDI = reinterpret_cast<uint64_t>(Arr + 128);
        }
        if (In.RSI == 1) {
          In.RSI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RSI >= 0x10000 && In.RSI < 0x20000) {
          In.RSI = reinterpret_cast<uint64_t>(Arr) + (In.RSI - 0x10000);
        }
        BaseResults.push_back(BaseEnv.Execute(RIP, In));
      }
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false, SupportsAPFLG);
      auto* Arr = reinterpret_cast<uint64_t*>(OptEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFF'FFFF'FFFFULL : (0x1000'0000'0000'0001ULL * (i + 1));
      }
      REQUIRE(OptEnv.GetIRUnrollFactor(Code) == ExpectedFactor);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t i = 0; i < Cases.size(); ++i) {
        auto In = Cases[i];
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RDI == 2) {
          In.RDI = reinterpret_cast<uint64_t>(Arr + 128);
        }
        if (In.RSI == 1) {
          In.RSI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RSI >= 0x10000 && In.RSI < 0x20000) {
          In.RSI = reinterpret_cast<uint64_t>(Arr) + (In.RSI - 0x10000);
        }
        const auto OptOut = OptEnv.Execute(RIP, In);
        CheckEquivalence(OptOut, BaseResults[i], /*Is64Bit=*/true);
      }
    }
  };

  SECTION("dec/sub/inc/add rcx; jnz (64-bit and 32-bit IV) unroll 4x") {
    fextl::vector<RegState> Cases;
    for (uint64_t N : ExhaustiveTripCounts) {
      Cases.push_back({.RAX = 7, .RCX = N, .RDI = 1});
    }
    RunPair(WithInitialCF(X64_DEC_JNZ, false), Cases, 4, false);
    RunPair(WithInitialCF(X64_DEC_JNZ, true), Cases, 4, false);
    RunPair(WithInitialCF(X64_DEC_JNZ, true), Cases, 4, true);
    RunPair(X64_SUB1_JNZ, Cases, 4, false);
    RunPair(X64_SUB1_JNZ, Cases, 4, true);
    RunPair(X64_ADD_NEG1_JNZ, Cases, 4, false);
    RunPair(X64_ADD_NEG1_JNZ, Cases, 4, true);

    fextl::vector<RegState> Cases32;
    for (uint64_t N : ExhaustiveTripCounts) {
      Cases32.push_back({.RAX = 0, .RCX = 0xDEAD'BEEF'0000'0000ULL | N, .RDI = 1});
    }
    RunPair(X64_DEC32_JNZ, Cases32, 4, false);
    RunPair(X64_DEC32_JNZ, Cases32, 4, true);

    fextl::vector<RegState> NegUpCases;
    for (uint64_t N : ExhaustiveTripCounts) {
      NegUpCases.push_back({.RAX = 0, .RCX = static_cast<uint64_t>(-static_cast<int64_t>(N)), .RDI = 2});
    }
    RunPair(X64_INC_JNZ, NegUpCases, 4, false);
    RunPair(X64_INC_JNZ, NegUpCases, 4, true);
    RunPair(X64_ADD1_JNZ, NegUpCases, 4, false);
    RunPair(X64_ADD1_JNZ, NegUpCases, 4, true);
  }

  SECTION("mcpy, 2-accumulator dec, lea64/lea32/lea-ptr, cmp+jb/ja unroll 4x") {
    fextl::vector<RegState> CopyCases;
    for (uint64_t N : ExhaustiveTripCounts) {
      CopyCases.push_back({.RCX = N, .RDI = 2, .RSI = 1});
    }
    RunPair(X64_MCPY_DEC_JNZ, CopyCases, 4, false);
    RunPair(X64_MCPY_DEC_JNZ, CopyCases, 4, true);

    fextl::vector<RegState> Dec2Cases;
    for (uint64_t N : ExhaustiveTripCounts) {
      Dec2Cases.push_back({.RAX = 3, .RCX = N, .RDX = 11, .RDI = 1});
    }
    RunPair(X64_DEC2_LIVE_EXIT, Dec2Cases, 4, false);
    RunPair(X64_DEC2_LIVE_EXIT, Dec2Cases, 4, true);
    RunPair(X64_DEC2_KILL_EXIT, Dec2Cases, 4, false);
    RunPair(X64_DEC2_KILL_EXIT, Dec2Cases, 4, true);

    fextl::vector<RegState> UpCases;
    for (uint64_t N : ExhaustiveTripCounts) {
      UpCases.push_back({.RAX = 0, .RCX = 0, .RDX = N, .RDI = 1});
    }
    RunPair(X64_ADD1_CMP_JB, UpCases, 4, false);
    RunPair(X64_ADD1_CMP_JB, UpCases, 4, true);
    RunPair(X64_LEA64_CMP_JB, UpCases, 4, false);
    RunPair(X64_LEA64_CMP_JB, UpCases, 4, true);

    fextl::vector<RegState> Lea32Cases;
    for (uint64_t N : ExhaustiveTripCounts) {
      Lea32Cases.push_back({.RAX = 0, .RCX = 0x1234'5678'0000'0000ULL, .RDX = 0xABCD'0000'0000'0000ULL | N, .RDI = 1});
    }
    RunPair(X64_LEA32_CMP_JB, Lea32Cases, 4, false);
    RunPair(X64_LEA32_CMP_JB, Lea32Cases, 4, true);

    fextl::vector<RegState> LeaPtrCases;
    for (uint64_t N : ExhaustiveTripCounts) {
      LeaPtrCases.push_back({.RAX = 0, .RDI = 1, .RSI = 0x10000 + N * 8});
    }
    RunPair(X64_LEA_PTR_JNE, LeaPtrCases, 4, false);
    RunPair(X64_LEA_PTR_JNE, LeaPtrCases, 4, true);

    fextl::vector<RegState> JaCases;
    for (uint64_t N : ExhaustiveTripCounts) {
      JaCases.push_back({.RAX = 0, .RCX = N + 10, .RDX = 10});
    }
    RunPair(X64_SUB1_CMP_JA, JaCases, 4, false);
    RunPair(X64_SUB1_CMP_JA, JaCases, 4, true);
  }

  SECTION("Direct sub/dec/add + ja/jae/jg/jge/jns/js idioms unroll 4x and match O0") {
    fextl::vector<RegState> Sub2Cases;
    for (uint64_t N : ExhaustiveTripCountsWithZero) {
      Sub2Cases.push_back({.RAX = 0, .RCX = N});
    }
    RunPair(X64_SUB2_JA, Sub2Cases, 4, false);
    RunPair(X64_SUB2_JA, Sub2Cases, 4, true);
    RunPair(X64_SUB2_JAE, Sub2Cases, 4, false);
    RunPair(X64_SUB2_JAE, Sub2Cases, 4, true);
    RunPair(X64_SUB2_JG, Sub2Cases, 4, false);
    RunPair(X64_SUB2_JG, Sub2Cases, 4, true);
    RunPair(X64_SUB2_JGE, Sub2Cases, 4, false);
    RunPair(X64_SUB2_JGE, Sub2Cases, 4, true);
    RunPair(X64_SUB1_JNS, Sub2Cases, 4, false);
    RunPair(X64_SUB1_JNS, Sub2Cases, 4, true);

    fextl::vector<RegState> DecJnsCases;
    for (uint64_t N : ExhaustiveTripCountsWithZero) {
      DecJnsCases.push_back({.RAX = 0, .RCX = N, .RDI = 1});
    }
    RunPair(X64_DEC_JNS, DecJnsCases, 4, false);
    RunPair(X64_DEC_JNS, DecJnsCases, 4, true);

    fextl::vector<RegState> AddJsCases;
    for (uint64_t N : ExhaustiveTripCountsWithZero) {
      AddJsCases.push_back({.RAX = 0, .RCX = static_cast<uint64_t>(-static_cast<int64_t>(N))});
    }
    RunPair(X64_ADD1_JS, AddJsCases, 4, false);
    RunPair(X64_ADD1_JS, AddJsCases, 4, true);
  }

  SECTION("Medium loop (17..40 ops) and tiny Bound=3 fallback unroll 2x and match O0") {
    fextl::vector<RegState> MedCases;
    for (uint64_t N : ExhaustiveTripCounts) {
      MedCases.push_back({.RAX = 5, .RCX = N, .RDX = 13, .RDI = 1});
    }
    RunPair(X64_MEDIUM_2X_DEC, MedCases, 2, false);
    RunPair(X64_MEDIUM_2X_DEC, MedCases, 2, true);

    fextl::vector<RegState> FallCases;
    for (uint64_t Start : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL}) {
      FallCases.push_back({.RAX = 0, .RCX = Start});
    }
    RunPair(X64_TINY_BOUND3_FALLBACK2X, FallCases, 2, false);
    RunPair(X64_TINY_BOUND3_FALLBACK2X, FallCases, 2, true);
  }

  SECTION("Flag-preserving, adc carry-chain, and unsafe CF-polarity idioms stay 1x and match O0") {
    fextl::vector<RegState> DecCases;
    for (uint64_t N : ExhaustiveTripCounts) {
      DecCases.push_back({.RAX = 0x1234, .RCX = N, .RDX = 11, .RDI = 1});
    }
    RunPair(WithInitialCF(X64_DEC_PRESERVE_CF, true), DecCases, 1, false);
    RunPair(WithInitialCF(X64_DEC_PRESERVE_CF, true), DecCases, 1, true);
    RunPair(WithInitialCF(X64_ADC_DEC_JNZ, true), DecCases, 1, false);
    RunPair(WithInitialCF(X64_ADC_DEC_JNZ, true), DecCases, 1, true);
    RunPair(WithInitialCF(X64_DEC_JA_REJECT, false), DecCases, 1, false);
    RunPair(WithInitialCF(X64_DEC_JA_REJECT, true), DecCases, 1, false);
    RunPair(X64_ADD_NEG1_JA_REJECT, DecCases, 1, false);
    RunPair(X64_ADD_NEG1_JA_REJECT, DecCases, 1, true);
  }
}

TEST_CASE("LoopUnroll E2E - FP sum, dot product, SIMD scale, AVX FMA, and pointer-stride 16 unroll 4x") {
  auto RunFloatLoop = [](const fextl::vector<uint8_t>& Code, auto MakeCase, uint32_t ExpectedFactor = 4, bool VerifyDst = false,
                         bool EnableAVX = false) {
    fextl::vector<RegState> BaseResults;
    fextl::vector<float> BaseDst;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/true, /*O0=*/true, /*SupportsAPFLG=*/false, EnableAVX);
      auto* Arr = reinterpret_cast<float*>(BaseEnv.ArrayPage());
      for (size_t i = 0; i < 1024; ++i) {
        Arr[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.25f + 0.125f;
      }
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (uint64_t N : ExhaustiveTripCounts) {
        const RegState In = MakeCase(Arr, N);
        BaseResults.push_back(BaseEnv.Execute(RIP, In));
      }
      if (VerifyDst) {
        BaseDst.assign(Arr + 512, Arr + 512 + 256);
      }
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false, /*SupportsAPFLG=*/false, EnableAVX);
      auto* Arr = reinterpret_cast<float*>(OptEnv.ArrayPage());
      for (size_t i = 0; i < 1024; ++i) {
        Arr[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.25f + 0.125f;
      }
      REQUIRE(OptEnv.GetIRUnrollFactor(Code) == ExpectedFactor);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t i = 0; i < ExhaustiveTripCounts.size(); ++i) {
        const RegState In = MakeCase(Arr, ExhaustiveTripCounts[i]);
        const auto OptOut = OptEnv.Execute(RIP, In);
        CheckEquivalence(OptOut, BaseResults[i], /*Is64Bit=*/true);
      }
      if (VerifyDst) {
        for (size_t i = 0; i < 256; ++i) {
          CHECK(std::memcmp(&Arr[512 + i], &BaseDst[i], sizeof(float)) == 0);
        }
      }
    }
  };

  SECTION("FP sum (addss; add rdi, 4; cmp rdi, rsi; jb)") {
    RunFloatLoop(X64_FP_SUM, [](float* Arr, uint64_t N) {
      return RegState {.RDI = reinterpret_cast<uint64_t>(Arr), .RSI = reinterpret_cast<uint64_t>(Arr + N)};
    });
  }

  SECTION("FP dot product (movss; mulss; addss; inc rcx; cmp rcx, rdx; jb)") {
    RunFloatLoop(X64_DOT_PRODUCT, [](float* Arr, uint64_t N) {
      return RegState {.RCX = 0, .RDX = N, .RDI = reinterpret_cast<uint64_t>(Arr), .RSI = reinterpret_cast<uint64_t>(Arr + 128)};
    });
  }

  SECTION("SIMD array scale (movups; mulps; movups; add rsi/rdi, 16; cmp rsi, rdx; jb)") {
    RunFloatLoop(
      X64_SIMD_SCALE,
      [](float* Arr, uint64_t N) {
        return RegState {
          .RAX = reinterpret_cast<uint64_t>(Arr + 1000),
          .RDX = reinterpret_cast<uint64_t>(Arr) + N * 16,
          .RDI = reinterpret_cast<uint64_t>(Arr + 512),
          .RSI = reinterpret_cast<uint64_t>(Arr),
        };
      },
      /*ExpectedFactor=*/4, /*VerifyDst=*/true);
  }

  SECTION("Pointer-stride 16 (addps; add rsi, 16; cmp rsi, rdi; jb and jne)") {
    auto MakePtr16 = [](float* Arr, uint64_t N) {
      return RegState {.RDI = reinterpret_cast<uint64_t>(Arr) + N * 16, .RSI = reinterpret_cast<uint64_t>(Arr)};
    };
    RunFloatLoop(X64_PTR_STRIDE16_JB, MakePtr16);
    RunFloatLoop(X64_PTR_STRIDE16_JNE, MakePtr16);
  }

  SECTION("AVX 256-bit FMA dot product (vmovups ymm; vfmadd231ps ymm; add rcx, 32; cmp rcx, rdx; jb)") {
    RunFloatLoop(
      X64_AVX_FMA_DOT,
      [](float* Arr, uint64_t N) {
        return RegState {
          .RCX = 0,
          .RDX = N * 32,
          .RDI = reinterpret_cast<uint64_t>(Arr),
          .RSI = reinterpret_cast<uint64_t>(Arr + 512),
        };
      },
      /*ExpectedFactor=*/4, /*VerifyDst=*/false, /*EnableAVX=*/true);
  }
}

TEST_CASE("LoopUnroll E2E - exhaustive trip-count, condition, boundary, and wraparound NEQ oracle") {
  auto RunOracleBatch = [](bool Is64Bit, const fextl::vector<uint8_t>& Code, const fextl::vector<RegState>& Cases,
                           uint32_t ExpectedFactor = 4, bool SupportsAPFLG = false) {
    fextl::vector<RegState> BaseResults;
    {
      LoopExecEnv BaseEnv(Is64Bit, /*O0=*/true, SupportsAPFLG);
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (const auto& In : Cases) {
        BaseResults.push_back(BaseEnv.Execute(RIP, In));
      }
    }
    {
      LoopExecEnv OptEnv(Is64Bit, /*O0=*/false, SupportsAPFLG);
      REQUIRE(OptEnv.GetIRUnrollFactor(Code) == ExpectedFactor);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t i = 0; i < Cases.size(); ++i) {
        const auto OptOut = OptEnv.Execute(RIP, Cases[i]);
        CheckEquivalence(OptOut, BaseResults[i], Is64Bit);
      }
    }
  };

  SECTION("64-bit register-bound all 9 conditions (ULT/ULE/UGT/UGE/SLT/SLE/SGT/SGE/NEQ) + extremes") {
    constexpr uint64_t I64Max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    constexpr uint64_t I64Min = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
    constexpr uint64_t U64Max = std::numeric_limits<uint64_t>::max();

    struct RegSpec {
      bool IsCountUp;
      uint8_t Step;
      uint8_t JccOp;
      bool IsStrict;
      bool IsSigned;
      bool IsNEQ;
    };

    const std::array<RegSpec, 10> Specs {{
      {true, 1, 0x72, true, false, false},   // ULT (jb)
      {true, 1, 0x76, false, false, false},  // ULE (jbe)
      {false, 1, 0x77, true, false, false},  // UGT (ja)
      {false, 1, 0x73, false, false, false}, // UGE (jae)
      {true, 1, 0x7C, true, true, false},    // SLT (jl)
      {true, 1, 0x7E, false, true, false},   // SLE (jle)
      {false, 1, 0x7F, true, true, false},   // SGT (jg)
      {false, 1, 0x7D, false, true, false},  // SGE (jge)
      {true, 1, 0x75, true, false, true},    // NEQ up Step=1
      {true, 16, 0x75, true, false, true},   // NEQ up Step=16
    }};

    for (const auto& S : Specs) {
      const auto Code = MakeRegBoundLoop64(S.IsCountUp, S.Step, S.JccOp);
      fextl::vector<RegState> Cases;
      for (uint64_t N : ExhaustiveTripCountsWithZero) {
        if (S.IsNEQ && N == 0) {
          continue; // Do-while NEQ with IV == Bound wraps 2^64.
        }
        if (S.IsCountUp) {
          const uint64_t Base = S.IsSigned ? static_cast<uint64_t>(-10LL) : 0ULL;
          Cases.push_back({.RAX = 3, .RCX = Base, .RDX = Base + N * S.Step});
        } else {
          const uint64_t Base = S.IsSigned ? static_cast<uint64_t>(-10LL) : 10ULL;
          Cases.push_back({.RAX = 3, .RCX = Base + N * S.Step, .RDX = Base});
        }
      }
      // Boundary values near INT64_MAX / INT64_MIN / UINT64_MAX / 0 (avoiding do-while 2^64 wrap).
      if (!S.IsNEQ) {
        if (S.IsCountUp && S.IsSigned) {
          const uint64_t Bound = S.IsStrict ? I64Max : (I64Max - 1ULL);
          for (uint64_t D : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 9ULL}) {
            if (!S.IsStrict || D > 0) {
              Cases.push_back({.RAX = 1, .RCX = Bound - D, .RDX = Bound});
            }
            Cases.push_back({.RAX = 1, .RCX = I64Min, .RDX = I64Min + D});
          }
          // Already past bound (IV > Bound, including cross-sign INT64_MAX vs INT64_MIN).
          Cases.push_back({.RAX = 1, .RCX = I64Max - 2, .RDX = I64Min + 2});
        } else if (!S.IsCountUp && S.IsSigned) {
          const uint64_t Bound = S.IsStrict ? I64Min : (I64Min + 1ULL);
          for (uint64_t D : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 9ULL}) {
            if (!S.IsStrict || D > 0) {
              Cases.push_back({.RAX = 1, .RCX = Bound + D, .RDX = Bound});
            }
            Cases.push_back({.RAX = 1, .RCX = I64Max, .RDX = I64Max - D});
          }
          Cases.push_back({.RAX = 1, .RCX = I64Min + 2, .RDX = I64Max - 2});
        } else if (S.IsCountUp && !S.IsSigned) {
          const uint64_t Bound = S.IsStrict ? U64Max : (U64Max - 1ULL);
          for (uint64_t D : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 9ULL}) {
            if (!S.IsStrict || D > 0) {
              Cases.push_back({.RAX = 1, .RCX = Bound - D, .RDX = Bound});
            }
          }
          Cases.push_back({.RAX = 1, .RCX = 10, .RDX = 2});
        } else {
          const uint64_t Bound = S.IsStrict ? 0ULL : 1ULL;
          for (uint64_t D : {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 9ULL}) {
            if (!S.IsStrict || D > 0) {
              Cases.push_back({.RAX = 1, .RCX = Bound + D, .RDX = Bound});
            }
          }
          Cases.push_back({.RAX = 1, .RCX = 2, .RDX = 10});
        }
      } else if (S.Step == 1) {
        // 64-bit wraparound NEQ across UINT64_MAX -> 0!
        Cases.push_back({.RAX = 7, .RCX = U64Max - 1, .RDX = 2}); // 4 iterations
        Cases.push_back({.RAX = 7, .RCX = U64Max - 2, .RDX = 2}); // 5 iterations
        Cases.push_back({.RAX = 7, .RCX = U64Max - 5, .RDX = 3}); // 9 iterations
      } else {
        // 64-bit wraparound NEQ with Step=16!
        Cases.push_back({.RAX = 7, .RCX = 0ULL - 0x40ULL, .RDX = 0x20ULL}); // 6 iterations
        Cases.push_back({.RAX = 7, .RCX = 0ULL - 0x20ULL, .RDX = 0x10ULL}); // 3 iterations
      }

      RunOracleBatch(/*Is64Bit=*/true, Code, Cases, /*ExpectedFactor=*/4, /*SupportsAPFLG=*/false);
    }

    // Also test 0-trip preheader-guarded loop for N = 0..64 (both non-APFLG and APFLG).
    fextl::vector<RegState> ForCases;
    for (uint64_t N : ExhaustiveTripCountsWithZero) {
      ForCases.push_back({.RAX = 11, .RCX = 0, .RDX = N});
    }
    RunOracleBatch(/*Is64Bit=*/true, X64_GUARDED_FOR, ForCases, 4, false);
    RunOracleBatch(/*Is64Bit=*/true, X64_GUARDED_FOR, ForCases, 4, true);
  }

  SECTION("Constant-bound 64-bit and 32-bit relational & NEQ loops (positive, negative, extremes)") {
    // 64-bit constant bounds: ULT (Bound=64), ULE (Bound=64), UGT (Bound=0), UGE (Bound=1),
    // SLT (Bound=32 & Bound=-10), SLE (Bound=32), SGT (Bound=-10), SGE (Bound=0), NEQ (Bound=64).
    auto TestConst64 = [&](bool Up, uint8_t Step, int32_t Bound, uint8_t JccOp, const fextl::vector<uint64_t>& Starts) {
      fextl::vector<RegState> Cases;
      for (uint64_t S : Starts) {
        Cases.push_back({.RAX = 5, .RCX = S});
      }
      RunOracleBatch(/*Is64Bit=*/true, MakeConstBoundLoop64(Up, Step, Bound, JccOp), Cases, 4, false);
    };

    fextl::vector<uint64_t> UpStarts;
    for (uint64_t N : ExhaustiveTripCountsWithZero) {
      UpStarts.push_back(64ULL - N);
    }
    TestConst64(true, 1, 64, 0x72, UpStarts); // ULT
    TestConst64(true, 1, 64, 0x76, UpStarts); // ULE
    TestConst64(true, 1, 64, 0x7C, UpStarts); // SLT
    TestConst64(true, 1, 64, 0x7E, UpStarts); // SLE

    fextl::vector<uint64_t> UpStartsNoZero(UpStarts.begin() + 1, UpStarts.end());
    TestConst64(true, 1, 64, 0x75, UpStartsNoZero); // NEQ const bound

    fextl::vector<uint64_t> NegUpStarts;
    for (uint64_t N : ExhaustiveTripCountsWithZero) {
      NegUpStarts.push_back(static_cast<uint64_t>(-10LL - static_cast<int64_t>(N)));
    }
    TestConst64(true, 1, -10, 0x7C, NegUpStarts); // SLT negative const bound -> AddNZCV!

    fextl::vector<uint64_t> DnStarts;
    for (uint64_t N : ExhaustiveTripCountsWithZero) {
      DnStarts.push_back(10ULL + N);
    }
    TestConst64(false, 1, 10, 0x77, DnStarts); // UGT
    TestConst64(false, 1, 10, 0x73, DnStarts); // UGE
    TestConst64(false, 1, 10, 0x7F, DnStarts); // SGT
    TestConst64(false, 1, 10, 0x7D, DnStarts); // SGE

    // 32-bit constant bound in 64-bit mode with non-zero upper 32 bits & signed/unsigned boundaries.
    constexpr int32_t I32Max = std::numeric_limits<int32_t>::max();
    constexpr int32_t I32Min = std::numeric_limits<int32_t>::min();
    fextl::vector<RegState> C32SignedMaxCases;
    for (uint32_t D : {1U, 2U, 3U, 4U, 5U, 8U, 9U, 17U}) {
      C32SignedMaxCases.push_back({.RAX = 1, .RCX = 0xCAFE'0000'0000'0000ULL | static_cast<uint32_t>(I32Max - static_cast<int32_t>(D))});
    }
    RunOracleBatch(/*Is64Bit=*/true, MakeConstBoundLoop32(true, 1, I32Max, 0x7C), C32SignedMaxCases, 4, false);

    fextl::vector<RegState> C32SignedMinCases;
    for (uint32_t D : {1U, 2U, 3U, 4U, 5U, 8U, 9U, 17U}) {
      C32SignedMinCases.push_back({.RAX = 1, .RCX = 0xCAFE'0000'0000'0000ULL | static_cast<uint32_t>(I32Min + static_cast<int32_t>(D))});
    }
    RunOracleBatch(/*Is64Bit=*/true, MakeConstBoundLoop32(false, 1, I32Min, 0x7F), C32SignedMinCases, 4, false);
  }

  SECTION("32-bit IV in x86-64 (non-zero upper bits) and x86-32: boundaries & wraparound NEQ") {
    constexpr uint32_t I32Max = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    constexpr uint32_t I32Min = static_cast<uint32_t>(std::numeric_limits<int32_t>::min());
    constexpr uint32_t U32Max = std::numeric_limits<uint32_t>::max();

    for (bool Is64Bit : {true, false}) {
      const uint64_t Hi = Is64Bit ? 0xBEEF'0000'0000'0000ULL : 0ULL;

      // Wraparound 32-bit NEQ: IV = 0xFFFFFFFE, Bound = 2, Step = 1 (and 5, 9, 17 iters + Step=16).
      {
        fextl::vector<RegState> WrapCases {
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFEU, .RDX = Hi | 2U}, // 4 iters (Epilogue)
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFDU, .RDX = Hi | 2U}, // 5 iters (4x Unrolled + 1 Epilogue)
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFAU, .RDX = Hi | 3U}, // 9 iters (8x Unrolled + 1 Epilogue)
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFF0U, .RDX = Hi | 1U}, // 17 iters
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFFU, .RDX = Hi | 0U}, // 1 iter
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFEU, .RDX = Hi | 0U}, // 2 iters
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFDU, .RDX = Hi | 0U}, // 3 iters
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFCU, .RDX = Hi | 0U}, // 4 iters
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFFBU, .RDX = Hi | 0U}, // 5 iters
        };
        RunOracleBatch(Is64Bit, MakeRegBoundLoop32(true, 1, 0x75), WrapCases, 4, false);
        RunOracleBatch(Is64Bit, MakeConstBoundLoop32(true, 1, 2, 0x75),
                       {
                         {.RAX = 1, .RCX = Hi | 0xFFFF'FFFEU},
                         {.RAX = 1, .RCX = Hi | 0xFFFF'FFFDU},
                         {.RAX = 1, .RCX = Hi | 0xFFFF'FFFAU},
                       },
                       4, false);

        fextl::vector<RegState> Wrap16Cases {
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFF0U, .RDX = Hi | 0x20U}, // 3 iters
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFE0U, .RDX = Hi | 0x20U}, // 4 iters
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFD0U, .RDX = Hi | 0x20U}, // 5 iters
          {.RAX = 1, .RCX = Hi | 0xFFFF'FFC0U, .RDX = Hi | 0x20U}, // 6 iters
        };
        RunOracleBatch(Is64Bit, MakeRegBoundLoop32(true, 16, 0x75), Wrap16Cases, 4, false);
      }

      // 32-bit unsigned & signed extremes: UINT32_MAX - 2, INT32_MAX - 2, INT32_MIN + 2, 0..4.
      {
        fextl::vector<RegState> UltCases;
        for (uint32_t D : {0U, 1U, 2U, 3U, 4U, 5U, 9U, 17U}) {
          if (D > 0) {
            UltCases.push_back({.RAX = 1, .RCX = Hi | (U32Max - D), .RDX = Hi | U32Max});
          }
          UltCases.push_back({.RAX = 1, .RCX = Hi | 0U, .RDX = Hi | D});
        }
        RunOracleBatch(Is64Bit, MakeRegBoundLoop32(true, 1, 0x72), UltCases, 4, false);

        fextl::vector<RegState> SltCases;
        for (uint32_t D : {0U, 1U, 2U, 3U, 4U, 5U, 9U, 17U}) {
          if (D > 0) {
            SltCases.push_back({.RAX = 1, .RCX = Hi | (I32Max - D), .RDX = Hi | I32Max});
          }
          SltCases.push_back({.RAX = 1, .RCX = Hi | I32Min, .RDX = Hi | (I32Min + D)});
        }
        SltCases.push_back({.RAX = 1, .RCX = Hi | (I32Max - 2), .RDX = Hi | (I32Min + 2)});
        RunOracleBatch(Is64Bit, MakeRegBoundLoop32(true, 1, 0x7C), SltCases, 4, false);

        fextl::vector<RegState> SgtCases;
        for (uint32_t D : {0U, 1U, 2U, 3U, 4U, 5U, 9U, 17U}) {
          if (D > 0) {
            SgtCases.push_back({.RAX = 1, .RCX = Hi | (I32Min + D), .RDX = Hi | I32Min});
          }
          SgtCases.push_back({.RAX = 1, .RCX = Hi | I32Max, .RDX = Hi | (I32Max - D)});
        }
        SgtCases.push_back({.RAX = 1, .RCX = Hi | (I32Min + 2), .RDX = Hi | (I32Max - 2)});
        RunOracleBatch(Is64Bit, MakeRegBoundLoop32(false, 1, 0x7F), SgtCases, 4, false);
      }
    }
  }
}

TEST_CASE("LoopUnroll E2E - x86-32 counted loops match O0 registers and EFLAGS") {
  auto RunPair32 = [](const fextl::vector<uint8_t>& Code, const fextl::vector<RegState>& Cases, uint32_t ExpectedFactor = 4) {
    fextl::vector<RegState> BaseResults;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/false, /*O0=*/true);
      auto* Arr = reinterpret_cast<uint32_t*>(BaseEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFFU : static_cast<uint32_t>(0x1234'0001U * (i + 1));
      }
      const uint64_t RIP = BaseEnv.StageCode(Code);
      for (auto In : Cases) {
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RDI == 2) {
          In.RDI = reinterpret_cast<uint64_t>(Arr + 128);
        }
        BaseResults.push_back(BaseEnv.Execute(RIP, In));
      }
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/false, /*O0=*/false);
      auto* Arr = reinterpret_cast<uint32_t*>(OptEnv.ArrayPage());
      for (size_t i = 0; i < 256; ++i) {
        Arr[i] = (i % 3 == 0) ? 0xFFFF'FFFFU : static_cast<uint32_t>(0x1234'0001U * (i + 1));
      }
      REQUIRE(OptEnv.GetIRUnrollFactor(Code) == ExpectedFactor);
      const uint64_t RIP = OptEnv.StageCode(Code);
      for (size_t i = 0; i < Cases.size(); ++i) {
        auto In = Cases[i];
        if (In.RDI == 1) {
          In.RDI = reinterpret_cast<uint64_t>(Arr);
        } else if (In.RDI == 2) {
          In.RDI = reinterpret_cast<uint64_t>(Arr + 128);
        }
        const auto OptOut = OptEnv.Execute(RIP, In);
        CheckEquivalence(OptOut, BaseResults[i], /*Is64Bit=*/false);
      }
    }
  };

  fextl::vector<RegState> DecCases;
  for (uint64_t N : ExhaustiveTripCounts) {
    DecCases.push_back({.RAX = 5, .RCX = N, .RDI = 1});
  }
  RunPair32(WithInitialCF(X32_DEC_JNZ, false), DecCases, 4);
  RunPair32(WithInitialCF(X32_DEC_JNZ, true), DecCases, 4);
  RunPair32(WithInitialCF(X32_ADC_DEC_JNZ, false), DecCases, 1);
  RunPair32(WithInitialCF(X32_ADC_DEC_JNZ, true), DecCases, 1);

  fextl::vector<RegState> NegUpCases;
  for (uint64_t N : ExhaustiveTripCounts) {
    NegUpCases.push_back({.RAX = 0, .RCX = static_cast<uint32_t>(-static_cast<int32_t>(N)), .RDI = 2});
  }
  RunPair32(X32_INC_JNZ, NegUpCases, 4);
  RunPair32(X32_ADD1_JNZ, NegUpCases, 4);

  fextl::vector<RegState> UpCases;
  for (uint64_t N : ExhaustiveTripCounts) {
    UpCases.push_back({.RAX = 0, .RCX = 0, .RDX = N, .RDI = 1});
  }
  RunPair32(X32_ADD1_CMP_JB, UpCases, 4);
}

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
TEST_CASE("LoopUnroll E2E - exact mid-loop SIGSEGV RIP and guest state in Iter 1..4 and Epilogue") {
  LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
  REQUIRE(OptEnv.GetIRUnrollFactor(X64_FAULT_LOOP) == 4);
  const uint64_t GuestRIP = OptEnv.StageCode(X64_FAULT_LOOP);
  const uint64_t ExpectedFaultRIP = GuestRIP + X64_FAULT_LOAD_OFFSET;
  const uint64_t GuardAddr = reinterpret_cast<uint64_t>(OptEnv.GuardPage());

  auto RunFaultAtElement = [&](size_t ValidCount, uint64_t TotalIters) -> FaultCaptureResult {
    auto* StartPtr = reinterpret_cast<uint64_t*>(OptEnv.GuardPage() - ValidCount * sizeof(uint64_t));
    for (size_t i = 0; i < ValidCount; ++i) {
      StartPtr[i] = (i + 1) * 10;
    }
    return OptEnv.ExecuteExpectingSegfault(GuestRIP, {.RCX = TotalIters, .RDI = reinterpret_cast<uint64_t>(StartPtr)});
  };

  // TotalIters = 10 -> Guard enters 4x Unrolled: pass 1 covers (0,1,2,3), pass 2 covers (4,5,6,7),
  // then Epilogue covers (8, 9). Verify exact restored RIP & guest GPRs and 5 distinct ARM64 fault PCs.
  const std::array<size_t, 5> FaultPositions {4, 5, 6, 7, 9};
  std::array<FaultCaptureResult, 5> Captures {};

  for (size_t idx = 0; idx < FaultPositions.size(); ++idx) {
    const size_t ValidCount = FaultPositions[idx];
    const uint64_t ExpectedSum = static_cast<uint64_t>(ValidCount * (ValidCount + 1) / 2) * 10ULL;
    Captures[idx] = RunFaultAtElement(ValidCount, /*TotalIters=*/10);
    REQUIRE(Captures[idx].Faulted);
    CHECK(Captures[idx].RestoredRIP == ExpectedFaultRIP);
    CHECK(Captures[idx].RAX == ExpectedSum);
    CHECK(Captures[idx].RCX == 10 - ValidCount);
    CHECK(Captures[idx].RDI == GuardAddr);
  }

  for (size_t i = 0; i < Captures.size(); ++i) {
    for (size_t j = i + 1; j < Captures.size(); ++j) {
      CHECK(Captures[i].FaultHostPC != Captures[j].FaultHostPC);
    }
  }
}
#endif

TEST_CASE("LoopUnroll E2E - negative safety filters and SkipIfQuick") {
  auto CheckNotUnrolled = [](const fextl::vector<uint8_t>& Code, bool SupportsAPFLG = false) {
    uint32_t BaseBlocks = 0;
    {
      LoopExecEnv BaseEnv(/*Is64Bit=*/true, /*O0=*/true, SupportsAPFLG);
      BaseBlocks = BaseEnv.GetIRBlockCount(Code);
    }
    {
      LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false, SupportsAPFLG);
      CHECK(OptEnv.GetIRBlockCount(Code) == BaseBlocks);
    }
  };

  CheckNotUnrolled(X64_LOCK_ATOMIC);
  CheckNotUnrolled(X64_MOD_BOUND);
  CheckNotUnrolled(X64_ENTRY_SELF);
  CheckNotUnrolled(X64_BIG_BODY_18OPS);
  CheckNotUnrolled(X64_DEC_JA_REJECT);
  CheckNotUnrolled(X64_ADD_NEG1_JA_REJECT);

  SECTION("Production PassManager skips LoopUnrollPass when Quick=true") {
    LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
    auto BuildCountdownLoop = [](FEXCore::IR::IREmitter& IREmit) {
      using namespace FEXCore::IR;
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
      Ref Acc = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref NewAcc = IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(1));
      Ref StoreAcc = IREmit._StoreRegister(NewAcc, OpSize::i64Bit);
      StoreAcc->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
      Ref OldNZCV = IREmit._LoadNZCV();
      Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
      Ref IV = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      IREmit._RmifNZCV(SavedCF, 0, 0b0010);
      Ref Store = IREmit._StoreRegister(NewIV, OpSize::i64Bit);
      Store->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);

      IREmit.SetCurrentCodeBlock(Exit);
      IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x40), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    };

    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    {
      FEXCore::IR::IREmitter IREmit(Alloc, false);
      IREmit.ReownOrClaimBuffer();
      BuildCountdownLoop(IREmit);
      OptEnv.Thread->PassManager->Run(&IREmit, /*Quick=*/true);
      CHECK(IREmit.ViewIR().GetHeader()->BlockCount == 3);
    }
    {
      FEXCore::IR::IREmitter IREmit(Alloc, false);
      IREmit.ReownOrClaimBuffer();
      BuildCountdownLoop(IREmit);
      OptEnv.Thread->PassManager->Run(&IREmit, /*Quick=*/false);
      CHECK(IREmit.ViewIR().GetHeader()->BlockCount == 5);
    }
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("LoopUnroll E2E - 4x dynamic ARM64 instruction and taken-branch reduction") {
  LoopExecEnv OptEnv(/*Is64Bit=*/true, /*O0=*/false);
  auto* Arr = reinterpret_cast<uint64_t*>(OptEnv.ArrayPage());
  uint64_t ExpectedSum = 0;
  for (size_t i = 0; i < 100; ++i) {
    Arr[i] = i + 1;
    ExpectedSum += Arr[i];
  }

  SECTION("dec rcx; jnz (N=100) cuts taken branches by ~75% (4x)") {
    RegState Out {};
    const auto Stats = OptEnv.ExecuteAndCountSim(X64_DEC_JNZ, {.RAX = 0, .RCX = 100, .RDI = reinterpret_cast<uint64_t>(Arr)}, Out);
    CHECK(Out.RAX == ExpectedSum);
    CHECK(Out.RCX == 0);
    // 100 iterations -> 24 taken backedges in 4x Unrolled + 3 epilogue backedges (vs ~50 at 2x, ~100 at 1x).
    CHECK(Stats.TakenBranches <= 30);
  }

  SECTION("inc rcx; jnz (N=100) cuts taken branches by ~75% (4x)") {
    RegState Out {};
    const auto Stats = OptEnv.ExecuteAndCountSim(
      X64_INC_JNZ, {.RAX = 0, .RCX = static_cast<uint64_t>(-100LL), .RDI = reinterpret_cast<uint64_t>(Arr + 100)}, Out);
    CHECK(Out.RAX == ExpectedSum);
    CHECK(Out.RCX == 0);
    CHECK(Stats.TakenBranches <= 30);
  }

  SECTION("mcpy dec rcx; jnz (N=100) cuts taken branches by ~75% (4x)") {
    RegState Out {};
    const auto Stats = OptEnv.ExecuteAndCountSim(
      X64_MCPY_DEC_JNZ, {.RCX = 100, .RDI = reinterpret_cast<uint64_t>(Arr + 128), .RSI = reinterpret_cast<uint64_t>(Arr)}, Out);
    CHECK(Out.RCX == 0);
    CHECK(Stats.TakenBranches <= 30);
  }

  SECTION("FP sum, dot product, and lea64 cmp+jb (N=100) cut taken branches by ~75% (4x)") {
    RegState LeaOut {};
    const auto LeaStats =
      OptEnv.ExecuteAndCountSim(X64_LEA64_CMP_JB, {.RAX = 0, .RCX = 0, .RDX = 100, .RDI = reinterpret_cast<uint64_t>(Arr)}, LeaOut);
    CHECK(LeaOut.RAX == ExpectedSum);
    CHECK(LeaOut.RCX == 100);
    CHECK(LeaStats.TakenBranches <= 30);

    auto* FArr = reinterpret_cast<float*>(OptEnv.ArrayPage());
    for (size_t i = 0; i < 256; ++i) {
      FArr[i] = static_cast<float>(i + 1) * 0.5f;
    }
    RegState FpOut {};
    const auto FpStats =
      OptEnv.ExecuteAndCountSim(X64_FP_SUM, {.RDI = reinterpret_cast<uint64_t>(FArr), .RSI = reinterpret_cast<uint64_t>(FArr + 100)}, FpOut);
    CHECK(FpStats.TakenBranches <= 30);

    RegState DotOut {};
    const auto DotStats = OptEnv.ExecuteAndCountSim(
      X64_DOT_PRODUCT, {.RCX = 0, .RDX = 100, .RDI = reinterpret_cast<uint64_t>(FArr), .RSI = reinterpret_cast<uint64_t>(FArr + 128)}, DotOut);
    CHECK(DotStats.TakenBranches <= 30);
  }
}
#endif
