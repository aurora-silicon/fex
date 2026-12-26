// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"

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
#include <optional>
#include <sys/mman.h>
#include <ucontext.h>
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

struct RegState {
  uint64_t RAX = 0;
  uint64_t RCX = 0;
  uint64_t RDI = 0;
  uint64_t RSI = 0;
  bool DF = false;
  bool CF = false;
  bool ZF = false;
  bool SF = false;
  bool OF = false;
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
  uint64_t RDI = 0;
  uint64_t RSI = 0;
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

struct RepExecEnv {
  bool Is64Bit = true;
  size_t PageSize = 4096;
  uint64_t SentinelStopRIP = 0;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};

  // Layout of Mem (5 pages):
  //   [0]: CodePage (RW)
  //   [1]: StackPage (RW)
  //   [2]: GuardLow (PROT_NONE)
  //   [3]: DataPage (RW, 4096B)
  //   [4]: GuardHigh (PROT_NONE)
  uint8_t* Mem {};
  size_t TotalMemSize = 0;
  size_t CodeCursor = 0;

  explicit RepExecEnv(bool Is64BitMode = true, bool SlowVecPairLoads = false, bool AtomicTSO = false)
    : Is64Bit(Is64BitMode) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * 5;
    SentinelStopRIP = Is64Bit ? 0x0000'DEAD'BEEF'0000ULL : 0x0000'0000'00FE'E000ULL;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, AtomicTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MEMCPYSETTSOENABLED, AtomicTSO ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsMOPS = false;
    HostFeatures.HasSlowVectorPairLoads = SlowVecPairLoads;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(!AtomicTSO);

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
    std::memset(Mem + PageSize, 0, PageSize);
    std::memset(Mem + PageSize * 3, 0, PageSize);
    REQUIRE(::mprotect(Mem + PageSize * 2, PageSize, PROT_NONE) == 0);
    REQUIRE(::mprotect(Mem + PageSize * 4, PageSize, PROT_NONE) == 0);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~RepExecEnv() {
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

  uint8_t* DataPage() const {
    return Mem + PageSize * 3;
  }

  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(Mem + PageSize + PageSize / 2);
  }

  uint64_t StageCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 64);
    if (CodeCursor + 64 > PageSize) {
      CTX->ClearCodeCache(Thread);
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
      CodeCursor = 0;
      std::memset(Mem, 0xCC, PageSize);
    }
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += 64;
    std::memset(Dst, 0xCC, 64);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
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
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] = In.DF ? 0xFF : 1;
    Frame->State.flags[FEXCore::X86State::RFLAG_CF_RAW_LOC] = In.CF ? 1 : 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_ZF_RAW_LOC] = In.ZF ? 1 : 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_SF_RAW_LOC] = In.SF ? 1 : 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_OF_RAW_LOC] = In.OF ? 1 : 0;
    Frame->State.rip = GuestRIP;

    CTX->ExecuteThread(Thread);

    RegState Out {};
    Out.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
    Out.RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX];
    Out.RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI];
    Out.RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI];
    Out.DF = Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] == 0xFF;
    Out.CF = Frame->State.flags[FEXCore::X86State::RFLAG_CF_RAW_LOC] != 0;
    Out.ZF = Frame->State.flags[FEXCore::X86State::RFLAG_ZF_RAW_LOC] != 0;
    Out.SF = Frame->State.flags[FEXCore::X86State::RFLAG_SF_RAW_LOC] != 0;
    Out.OF = Frame->State.flags[FEXCore::X86State::RFLAG_OF_RAW_LOC] != 0;
    return Out;
  }

#ifdef VIXL_SIMULATOR
  ExecStats ExecuteAndCountSim(uint64_t GuestRIP, const RegState& In, RegState& Out) {
    // Clear the code cache so LookupCache points at the exact freshly compiled block range.
    CTX->ClearCodeCache(Thread);
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 64, false, false);
    auto Compiled = Impl()->CompileCode(Thread, GuestRIP, 64);
    REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
    void* HostEntry = nullptr;
    for (const auto& [EntryGuest, EntryHost] : Compiled.CompiledCode.EntryPoints) {
      if (EntryGuest == GuestRIP) {
        HostEntry = EntryHost;
        break;
      }
    }
    REQUIRE(HostEntry != nullptr);
    const uint64_t HostBegin = reinterpret_cast<uint64_t>(Compiled.CompiledCode.BlockBegin);
    const uint64_t HostEnd = HostBegin + Compiled.CompiledCode.Size;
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
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] = In.DF ? 0xFF : 1;
    Frame->State.rip = GuestRIP;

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
    Out.RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI];
    Out.RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI];
    return Stats;
  }
#endif

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
  FaultCaptureResult ExecuteExpectingSegfault(uint64_t GuestRIP, const RegState& In) {
    CTX->CompileRIP(Thread, GuestRIP);

    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] = In.DF ? 0xFF : 1;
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
      Res.RDI = ReadGuestGPR(FEXCore::X86State::REG_RDI);
      Res.RSI = ReadGuestGPR(FEXCore::X86State::REG_RSI);
    }

    REQUIRE(::sigaction(SIGSEGV, &OldSA, nullptr) == 0);
    return Res;
  }
#endif
};

// Reference element-by-element x86 rep movs* implementation.
void ReferenceRepMovs(uint8_t* Buf, size_t DstOff, size_t SrcOff, size_t Count, uint32_t ElemSize, bool DF) {
  const ptrdiff_t Step = DF ? -static_cast<ptrdiff_t>(ElemSize) : static_cast<ptrdiff_t>(ElemSize);
  ptrdiff_t D = static_cast<ptrdiff_t>(DstOff);
  ptrdiff_t S = static_cast<ptrdiff_t>(SrcOff);
  for (size_t i = 0; i < Count; ++i) {
    uint8_t Tmp[8];
    std::memcpy(Tmp, Buf + S, ElemSize);
    std::memcpy(Buf + D, Tmp, ElemSize);
    D += Step;
    S += Step;
  }
}

// Reference element-by-element x86 rep stos* implementation.
void ReferenceRepStos(uint8_t* Buf, size_t DstOff, uint64_t Value, size_t Count, uint32_t ElemSize, bool DF) {
  const ptrdiff_t Step = DF ? -static_cast<ptrdiff_t>(ElemSize) : static_cast<ptrdiff_t>(ElemSize);
  ptrdiff_t D = static_cast<ptrdiff_t>(DstOff);
  for (size_t i = 0; i < Count; ++i) {
    std::memcpy(Buf + D, &Value, ElemSize);
    D += Step;
  }
}

fextl::vector<uint8_t> MakeRepMovsCode(uint32_t ElemSize, bool Addr32Prefix, int InlineDir = 0) {
  fextl::vector<uint8_t> Code;
  if (InlineDir > 0) {
    Code.push_back(0xFC); // cld
  } else if (InlineDir < 0) {
    Code.push_back(0xFD); // std
  }
  if (Addr32Prefix) {
    Code.push_back(0x67);
  }
  Code.push_back(0xF3); // rep
  switch (ElemSize) {
  case 1: Code.push_back(0xA4); break;
  case 2:
    Code.push_back(0x66);
    Code.push_back(0xA5);
    break;
  case 4: Code.push_back(0xA5); break;
  case 8:
    Code.push_back(0x48);
    Code.push_back(0xA5);
    break;
  default: FAIL("invalid ElemSize");
  }
  Code.push_back(0xC3); // ret
  return Code;
}

fextl::vector<uint8_t> MakeRepStosCode(uint32_t ElemSize, bool Addr32Prefix, int InlineDir = 0, bool ZeroRax = false) {
  fextl::vector<uint8_t> Code;
  if (InlineDir > 0) {
    Code.push_back(0xFC); // cld
  } else if (InlineDir < 0) {
    Code.push_back(0xFD); // std
  }
  if (ZeroRax) {
    Code.push_back(0x31); // xor eax, eax
    Code.push_back(0xC0);
  }
  if (Addr32Prefix) {
    Code.push_back(0x67);
  }
  Code.push_back(0xF3); // rep
  switch (ElemSize) {
  case 1: Code.push_back(0xAA); break;
  case 2:
    Code.push_back(0x66);
    Code.push_back(0xAB);
    break;
  case 4: Code.push_back(0xAB); break;
  case 8:
    Code.push_back(0x48);
    Code.push_back(0xAB);
    break;
  default: FAIL("invalid ElemSize");
  }
  Code.push_back(0xC3); // ret
  return Code;
}

constexpr std::array<size_t, 25> kTestLengths = {
  0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95, 128, 131,
};

void FillPattern(uint8_t* Buf, size_t Size) {
  for (size_t i = 0; i < Size; ++i) {
    Buf[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
  }
}
} // namespace

TEST_CASE("RepStos non-MOPS: all sizes, lengths, DF=0/1, inline/dynamic DF, zero-fill", "[RepStringOps]") {
  for (bool SlowVecPair : {false, true}) {
    RepExecEnv Env(/*Is64BitMode=*/true, SlowVecPair);
    uint8_t* Data = Env.DataPage();
    std::array<uint8_t, 4096> Ref {};

    constexpr uint64_t FillVal = 0x1122334455667788ULL;

    for (uint32_t ElemSize : {1U, 2U, 4U, 8U}) {
      for (int InlineDir : {0, 1, -1}) {
        for (bool ZeroRax : {false, true}) {
          const uint64_t RIP = Env.StageCode(MakeRepStosCode(ElemSize, false, InlineDir, ZeroRax));
          for (bool DF : {false, true}) {
            if ((InlineDir > 0 && DF) || (InlineDir < 0 && !DF)) {
              continue;
            }
            for (size_t Count : kTestLengths) {
              const size_t ByteLen = Count * ElemSize;
              const size_t DstOff = DF ? (2048 + 13) : (256 + 7); // unaligned
              REQUIRE(DstOff + (DF ? ElemSize : ByteLen) + 64 < 4096);
              REQUIRE((!DF || DstOff >= ByteLen + 64));

              FillPattern(Data, 4096);
              std::memcpy(Ref.data(), Data, 4096);

              const uint64_t EffectiveVal = ZeroRax ? 0ULL : FillVal;
              ReferenceRepStos(Ref.data(), DstOff, EffectiveVal, Count, ElemSize, DF);

              RegState In {};
              In.RAX = FillVal;
              In.RCX = Count;
              In.RDI = reinterpret_cast<uint64_t>(Data + DstOff);
              In.DF = DF;
              In.CF = true;
              In.ZF = false;
              In.SF = true;
              In.OF = true;

              const RegState Out = Env.Execute(RIP, In);
              const uint64_t ExpectedRDI = DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen);

              INFO("SlowVecPair=" << SlowVecPair << " ElemSize=" << ElemSize << " InlineDir=" << InlineDir << " ZeroRax=" << ZeroRax
                                  << " DF=" << DF << " Count=" << Count);
              REQUIRE(Out.RCX == 0);
              REQUIRE(Out.RDI == ExpectedRDI);
              REQUIRE(Out.DF == DF);
              if (!ZeroRax) {
                // Flags must be preserved by rep stos* when no xor eax, eax ran.
                REQUIRE(Out.CF == In.CF);
                REQUIRE(Out.ZF == In.ZF);
                REQUIRE(Out.SF == In.SF);
                REQUIRE(Out.OF == In.OF);
              }
              REQUIRE(std::memcmp(Data, Ref.data(), 4096) == 0);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("RepMovs non-MOPS: all sizes, lengths, DF=0/1, disjoint and all overlap distances", "[RepStringOps]") {
  constexpr std::array<ptrdiff_t, 21> kDeltas = {
    -256, -32, -31, -16, -15, -8, -7, -4, -2, -1, 0, 1, 2, 4, 7, 8, 15, 16, 31, 32, 256,
  };

  for (bool SlowVecPair : {false, true}) {
    RepExecEnv Env(/*Is64BitMode=*/true, SlowVecPair);
    uint8_t* Data = Env.DataPage();
    std::array<uint8_t, 4096> Ref {};

    for (uint32_t ElemSize : {1U, 2U, 4U, 8U}) {
      for (int InlineDir : {0, 1, -1}) {
        const uint64_t RIP = Env.StageCode(MakeRepMovsCode(ElemSize, false, InlineDir));
        for (bool DF : {false, true}) {
          if ((InlineDir > 0 && DF) || (InlineDir < 0 && !DF)) {
            continue;
          }
          for (ptrdiff_t Delta : kDeltas) {
            // Test all lengths for key deltas, and a rich subset for every delta.
            const bool FullLengths = (InlineDir == 0) || (Delta == 256 || Delta == -256 || Delta == 0 || Delta == 1 || Delta == -1 ||
                                                          Delta == 8 || Delta == -8 || Delta == 16 || Delta == -16 || Delta == 31 || Delta == -31);
            for (size_t Count : kTestLengths) {
              if (!FullLengths && Count > 65) {
                continue;
              }
              const size_t ByteLen = Count * ElemSize;
              const size_t BaseOff = 2048 + 3; // unaligned
              const size_t SrcOff = BaseOff;
              const size_t DstOff = static_cast<size_t>(static_cast<ptrdiff_t>(BaseOff) + Delta);

              FillPattern(Data, 4096);
              std::memcpy(Ref.data(), Data, 4096);
              ReferenceRepMovs(Ref.data(), DstOff, SrcOff, Count, ElemSize, DF);

              RegState In {};
              In.RCX = Count;
              In.RSI = reinterpret_cast<uint64_t>(Data + SrcOff);
              In.RDI = reinterpret_cast<uint64_t>(Data + DstOff);
              In.DF = DF;
              In.CF = true;
              In.ZF = true;
              In.SF = false;
              In.OF = true;

              const RegState Out = Env.Execute(RIP, In);
              const uint64_t ExpectedRDI = DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen);
              const uint64_t ExpectedRSI = DF ? (In.RSI - ByteLen) : (In.RSI + ByteLen);

              INFO("SlowVecPair=" << SlowVecPair << " ElemSize=" << ElemSize << " InlineDir=" << InlineDir << " DF=" << DF
                                  << " Delta=" << Delta << " Count=" << Count);
              REQUIRE(Out.RCX == 0);
              REQUIRE(Out.RDI == ExpectedRDI);
              REQUIRE(Out.RSI == ExpectedRSI);
              REQUIRE(Out.DF == DF);
              REQUIRE(Out.CF == In.CF);
              REQUIRE(Out.ZF == In.ZF);
              REQUIRE(Out.SF == In.SF);
              REQUIRE(Out.OF == In.OF);
              REQUIRE(std::memcmp(Data, Ref.data(), 4096) == 0);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("RepMovs/RepStos: 32-bit address size (a32 in 64-bit mode) and 32-bit mode", "[RepStringOps]") {
  SECTION("64-bit mode with a32 prefix (ECX/ESI/EDI zero-extension and count=0 preservation)") {
    RepExecEnv Env(/*Is64BitMode=*/true);
    // Use low 32-bit buffer so a32 truncates cleanly to valid addresses.
    uint8_t* LowBuf = static_cast<uint8_t*>(AllocLow32(4096));
    REQUIRE(LowBuf != MAP_FAILED);
    std::array<uint8_t, 4096> Ref {};
    constexpr uint64_t HighBits = 0xDEAD'BEEF'0000'0000ULL;

    for (uint32_t ElemSize : {1U, 2U, 4U, 8U}) {
      const uint64_t MovsRIP = Env.StageCode(MakeRepMovsCode(ElemSize, true, 0));
      const uint64_t StosRIP = Env.StageCode(MakeRepStosCode(ElemSize, true, 0));

      for (bool DF : {false, true}) {
        for (size_t Count : {size_t {0}, size_t {1}, size_t {7}, size_t {19}, size_t {37}, size_t {67}}) {
          const size_t ByteLen = Count * ElemSize;
          const size_t SrcOff = DF ? 2048 : 256;
          const size_t DstOff = DF ? 3072 : 1280;

          // rep movs*
          FillPattern(LowBuf, 4096);
          std::memcpy(Ref.data(), LowBuf, 4096);
          ReferenceRepMovs(Ref.data(), DstOff, SrcOff, Count, ElemSize, DF);

          RegState In {};
          In.RCX = HighBits | Count;
          In.RSI = HighBits | (reinterpret_cast<uint64_t>(LowBuf + SrcOff) & 0xFFFF'FFFFULL);
          In.RDI = HighBits | (reinterpret_cast<uint64_t>(LowBuf + DstOff) & 0xFFFF'FFFFULL);
          In.DF = DF;

          RegState Out = Env.Execute(MovsRIP, In);
          if (Count == 0) {
            // x86: a32 rep with ECX == 0 does not write RCX/RSI/RDI (upper 32 bits preserved).
            REQUIRE(Out.RCX == In.RCX);
            REQUIRE(Out.RSI == In.RSI);
            REQUIRE(Out.RDI == In.RDI);
          } else {
            const uint32_t ExpRSI = static_cast<uint32_t>(DF ? (In.RSI - ByteLen) : (In.RSI + ByteLen));
            const uint32_t ExpRDI = static_cast<uint32_t>(DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen));
            REQUIRE(Out.RCX == 0);
            REQUIRE(Out.RSI == ExpRSI);
            REQUIRE(Out.RDI == ExpRDI);
          }
          REQUIRE(std::memcmp(LowBuf, Ref.data(), 4096) == 0);

          // rep stos*
          FillPattern(LowBuf, 4096);
          std::memcpy(Ref.data(), LowBuf, 4096);
          constexpr uint64_t Val = 0xCAFEBABE12345678ULL;
          ReferenceRepStos(Ref.data(), DstOff, Val, Count, ElemSize, DF);

          In.RAX = Val;
          In.RCX = HighBits | Count;
          In.RDI = HighBits | (reinterpret_cast<uint64_t>(LowBuf + DstOff) & 0xFFFF'FFFFULL);
          Out = Env.Execute(StosRIP, In);
          if (Count == 0) {
            REQUIRE(Out.RCX == In.RCX);
            REQUIRE(Out.RDI == In.RDI);
          } else {
            const uint32_t ExpRDI = static_cast<uint32_t>(DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen));
            REQUIRE(Out.RCX == 0);
            REQUIRE(Out.RDI == ExpRDI);
          }
          REQUIRE(std::memcmp(LowBuf, Ref.data(), 4096) == 0);
        }
      }
    }

    ::munmap(LowBuf, 4096);
  }

  SECTION("32-bit guest mode") {
    RepExecEnv Env(/*Is64BitMode=*/false);
    uint8_t* Data = Env.DataPage();
    std::array<uint8_t, 4096> Ref {};

    for (uint32_t ElemSize : {1U, 2U, 4U}) {
      const uint64_t MovsRIP = Env.StageCode(MakeRepMovsCode(ElemSize, false, 0));
      const uint64_t StosRIP = Env.StageCode(MakeRepStosCode(ElemSize, false, 0));
      for (bool DF : {false, true}) {
        for (size_t Count : {size_t {0}, size_t {1}, size_t {15}, size_t {17}, size_t {31}, size_t {65}, size_t {131}}) {
          const size_t ByteLen = Count * ElemSize;
          const size_t SrcOff = DF ? 2048 : 256;
          const size_t DstOff = DF ? 2048 - 16 : 256 + 16; // includes 16B overlap!

          FillPattern(Data, 4096);
          std::memcpy(Ref.data(), Data, 4096);
          ReferenceRepMovs(Ref.data(), DstOff, SrcOff, Count, ElemSize, DF);

          RegState In {};
          In.RCX = Count;
          In.RSI = reinterpret_cast<uint64_t>(Data + SrcOff);
          In.RDI = reinterpret_cast<uint64_t>(Data + DstOff);
          In.DF = DF;
          RegState Out = Env.Execute(MovsRIP, In);
          REQUIRE((Out.RCX & 0xFFFF'FFFFULL) == 0);
          REQUIRE((Out.RSI & 0xFFFF'FFFFULL) == static_cast<uint32_t>(DF ? (In.RSI - ByteLen) : (In.RSI + ByteLen)));
          REQUIRE((Out.RDI & 0xFFFF'FFFFULL) == static_cast<uint32_t>(DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen)));
          REQUIRE(std::memcmp(Data, Ref.data(), 4096) == 0);

          FillPattern(Data, 4096);
          std::memcpy(Ref.data(), Data, 4096);
          constexpr uint64_t Val = 0xA5B6C7D8ULL;
          ReferenceRepStos(Ref.data(), DstOff, Val, Count, ElemSize, DF);
          In.RAX = Val;
          In.RCX = Count;
          In.RDI = reinterpret_cast<uint64_t>(Data + DstOff);
          Out = Env.Execute(StosRIP, In);
          REQUIRE((Out.RCX & 0xFFFF'FFFFULL) == 0);
          REQUIRE((Out.RDI & 0xFFFF'FFFFULL) == static_cast<uint32_t>(DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen)));
          REQUIRE(std::memcmp(Data, Ref.data(), 4096) == 0);
        }
      }
    }
  }
}

TEST_CASE("RepMovs/RepStos: Atomic TSO mode preserves cold DF=1 stub and exact semantics", "[RepStringOps]") {
  RepExecEnv Env(/*Is64BitMode=*/true, /*SlowVecPairLoads=*/false, /*AtomicTSO=*/true);
  uint8_t* Data = Env.DataPage();
  std::array<uint8_t, 4096> Ref {};

  for (uint32_t ElemSize : {1U, 2U, 4U, 8U}) {
    const uint64_t MovsRIP = Env.StageCode(MakeRepMovsCode(ElemSize, false, 0));
    const uint64_t StosRIP = Env.StageCode(MakeRepStosCode(ElemSize, false, 0));
    for (bool DF : {false, true}) {
      for (size_t Count : {size_t {0}, size_t {1}, size_t {17}, size_t {33}}) {
        const size_t ByteLen = Count * ElemSize;
        const size_t SrcOff = DF ? 2048 : 256;
        // Keep addresses naturally aligned for ARM64 ldar/stlr (unaligned atomic TSO relies on SIGBUS backpatching).
        const size_t DstOff = DF ? (2048 - ElemSize) : (256 + ElemSize);

        FillPattern(Data, 4096);
        std::memcpy(Ref.data(), Data, 4096);
        ReferenceRepMovs(Ref.data(), DstOff, SrcOff, Count, ElemSize, DF);

        RegState In {};
        In.RCX = Count;
        In.RSI = reinterpret_cast<uint64_t>(Data + SrcOff);
        In.RDI = reinterpret_cast<uint64_t>(Data + DstOff);
        In.DF = DF;
        RegState Out = Env.Execute(MovsRIP, In);
        REQUIRE(Out.RCX == 0);
        REQUIRE(Out.RSI == (DF ? (In.RSI - ByteLen) : (In.RSI + ByteLen)));
        REQUIRE(Out.RDI == (DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen)));
        REQUIRE(std::memcmp(Data, Ref.data(), 4096) == 0);

        FillPattern(Data, 4096);
        std::memcpy(Ref.data(), Data, 4096);
        constexpr uint64_t Val = 0x0123456789ABCDEFULL;
        ReferenceRepStos(Ref.data(), DstOff, Val, Count, ElemSize, DF);
        In.RAX = Val;
        In.RCX = Count;
        In.RDI = reinterpret_cast<uint64_t>(Data + DstOff);
        Out = Env.Execute(StosRIP, In);
        REQUIRE(Out.RCX == 0);
        REQUIRE(Out.RDI == (DF ? (In.RDI - ByteLen) : (In.RDI + ByteLen)));
        REQUIRE(std::memcmp(Data, Ref.data(), 4096) == 0);
      }
    }
  }
}

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
TEST_CASE("RepMovs/RepStos: exact page-boundary access and cold-stub fault RIP restoration", "[RepStringOps]") {
  RepExecEnv Env(/*Is64BitMode=*/true);
  uint8_t* Data = Env.DataPage();
  const size_t PS = Env.PageSize;
  std::array<uint8_t, 4096> Ref {};

  // 1. Exact page-boundary copies/sets (touching the very last / very first valid byte without crossing into PROT_NONE guard pages).
  const uint64_t MovsB = Env.StageCode(MakeRepMovsCode(1, false, 0));
  const uint64_t StosB = Env.StageCode(MakeRepStosCode(1, false, 0));

  for (size_t Count : {size_t {1}, size_t {7}, size_t {15}, size_t {16}, size_t {23}, size_t {31}, size_t {32}, size_t {63}, size_t {65}}) {
    // DF=0 ending at exact upper page boundary.
    FillPattern(Data, PS);
    std::memcpy(Ref.data(), Data, PS);
    ReferenceRepMovs(Ref.data(), PS - Count, 128, Count, 1, false);
    RegState In {};
    In.RCX = Count;
    In.RSI = reinterpret_cast<uint64_t>(Data + 128);
    In.RDI = reinterpret_cast<uint64_t>(Data + PS - Count);
    In.DF = false;
    RegState Out = Env.Execute(MovsB, In);
    REQUIRE(Out.RCX == 0);
    REQUIRE(std::memcmp(Data, Ref.data(), PS) == 0);

    // DF=1 ending at exact lower page boundary (Data[0]).
    FillPattern(Data, PS);
    std::memcpy(Ref.data(), Data, PS);
    ReferenceRepMovs(Ref.data(), Count - 1, 2048 + Count - 1, Count, 1, true);
    In.RCX = Count;
    In.RSI = reinterpret_cast<uint64_t>(Data + 2048 + Count - 1);
    In.RDI = reinterpret_cast<uint64_t>(Data + Count - 1);
    In.DF = true;
    Out = Env.Execute(MovsB, In);
    REQUIRE(Out.RCX == 0);
    REQUIRE(std::memcmp(Data, Ref.data(), PS) == 0);

    // DF=1 stosb ending at Data[0].
    FillPattern(Data, PS);
    std::memcpy(Ref.data(), Data, PS);
    ReferenceRepStos(Ref.data(), Count - 1, 0x5A, Count, 1, true);
    In.RAX = 0x5A;
    In.RCX = Count;
    In.RDI = reinterpret_cast<uint64_t>(Data + Count - 1);
    In.DF = true;
    Out = Env.Execute(StosB, In);
    REQUIRE(Out.RCX == 0);
    REQUIRE(std::memcmp(Data, Ref.data(), PS) == 0);
  }

  // 2. Fault inside hot DF=0 path, cold DF=1 stub, and cold forward-overlap stub:
  // RestoreRIPFromHostPC must recover the exact rep movsb/stosb guest RIP and preserve pre-fault architectural registers.
  {
    RegState In {};
    In.RCX = 32;
    In.RSI = reinterpret_cast<uint64_t>(Data + PS - 16); // crosses into GuardHigh
    In.RDI = reinterpret_cast<uint64_t>(Data + 64);
    In.DF = false;
    const auto Res = Env.ExecuteExpectingSegfault(MovsB, In);
    REQUIRE(Res.Faulted);
    REQUIRE(Res.RestoredRIP == MovsB);
    REQUIRE(Res.RCX == 32);
    REQUIRE(Res.RSI == In.RSI);
    REQUIRE(Res.RDI == In.RDI);
  }
  {
    // Cold DF=1 stub fault (crossing into GuardLow).
    RegState In {};
    In.RCX = 32;
    In.RSI = reinterpret_cast<uint64_t>(Data + 15);
    In.RDI = reinterpret_cast<uint64_t>(Data + 512);
    In.DF = true;
    const auto Res = Env.ExecuteExpectingSegfault(MovsB, In);
    REQUIRE(Res.Faulted);
    REQUIRE(Res.RestoredRIP == MovsB);
    REQUIRE(Res.RCX == 32);
    REQUIRE(Res.RSI == In.RSI);
    REQUIRE(Res.RDI == In.RDI);
  }
  {
    // Cold forward-overlap stub fault (dst = src + 16, crossing into GuardHigh).
    RegState In {};
    In.RCX = 32;
    In.RSI = reinterpret_cast<uint64_t>(Data + PS - 32);
    In.RDI = reinterpret_cast<uint64_t>(Data + PS - 16);
    In.DF = false;
    const auto Res = Env.ExecuteExpectingSegfault(MovsB, In);
    REQUIRE(Res.Faulted);
    REQUIRE(Res.RestoredRIP == MovsB);
    REQUIRE(Res.RCX == 32);
    REQUIRE(Res.RSI == In.RSI);
    REQUIRE(Res.RDI == In.RDI);
  }
  {
    // Cold DF=1 stosb stub fault (crossing into GuardLow).
    RegState In {};
    In.RAX = 0xAA;
    In.RCX = 32;
    In.RDI = reinterpret_cast<uint64_t>(Data + 15);
    In.DF = true;
    const auto Res = Env.ExecuteExpectingSegfault(StosB, In);
    REQUIRE(Res.Faulted);
    REQUIRE(Res.RestoredRIP == StosB);
    REQUIRE(Res.RCX == 32);
    REQUIRE(Res.RDI == In.RDI);
  }
}
#endif

#ifdef VIXL_SIMULATOR
TEST_CASE("RepMovs/RepStos: dynamic instruction count win on 16-31B copies, sets, and 16B overlap", "[RepStringOps]") {
  RepExecEnv Env(/*Is64BitMode=*/true);
  uint8_t* Data = Env.DataPage();
  const uint64_t MovsB = Env.StageCode(MakeRepMovsCode(1, false, 0));
  const uint64_t StosB = Env.StageCode(MakeRepStosCode(1, false, 0));

  for (size_t Count : {size_t {16}, size_t {24}, size_t {31}, size_t {48}, size_t {63}}) {
    RegState In {};
    RegState Out {};
    In.RCX = Count;
    In.RSI = reinterpret_cast<uint64_t>(Data + 64);
    In.RDI = reinterpret_cast<uint64_t>(Data + 256);
    In.DF = false;

    const ExecStats MovsStats = Env.ExecuteAndCountSim(MovsB, In, Out);
    REQUIRE(Out.RCX == 0);
    // Previously 16-31B and 1-31B tails fell into a 1B scalar loop (~105-175 insns including ret); now <= 60 insns.
    INFO("rep movsb Count=" << Count << " dyn_insns=" << MovsStats.Instructions);
    REQUIRE(MovsStats.Instructions > 0);
    REQUIRE(MovsStats.Instructions <= 60);

    // 16B forward overlap (dst = src + 16): previously 1B scalar loop (~100-290 insns); now 16B vector + tail (<= 75 insns).
    In.RDI = reinterpret_cast<uint64_t>(Data + 64 + 16);
    const ExecStats OverlapStats = Env.ExecuteAndCountSim(MovsB, In, Out);
    REQUIRE(Out.RCX == 0);
    INFO("rep movsb overlap+16 Count=" << Count << " dyn_insns=" << OverlapStats.Instructions);
    REQUIRE(OverlapStats.Instructions > 0);
    REQUIRE(OverlapStats.Instructions <= 75);

    // rep stosb 16-63B: previously 1B scalar loop (~75-145 insns); now <= 50 insns.
    In.RAX = 0x42;
    In.RDI = reinterpret_cast<uint64_t>(Data + 256);
    const ExecStats StosStats = Env.ExecuteAndCountSim(StosB, In, Out);
    REQUIRE(Out.RCX == 0);
    INFO("rep stosb Count=" << Count << " dyn_insns=" << StosStats.Instructions);
    REQUIRE(StosStats.Instructions > 0);
    REQUIRE(StosStats.Instructions <= 50);
  }
}

TEST_CASE("RepMovs/RepStos: exact 64B-multiple fast exit dynamic count", "[RepStringOps]") {
  RepExecEnv Env(/*Is64BitMode=*/true);
  uint8_t* Data = Env.DataPage();
  const uint64_t MovsB = Env.StageCode(MakeRepMovsCode(1, false, 0));
  const uint64_t StosB = Env.StageCode(MakeRepStosCode(1, false, 0));

  RegState In {};
  RegState Out {};
  In.RAX = 0x42;
  In.RSI = reinterpret_cast<uint64_t>(Data + 64);
  In.RDI = reinterpret_cast<uint64_t>(Data + 512);
  In.DF = false;

  In.RCX = 64;
  const ExecStats Stos64 = Env.ExecuteAndCountSim(StosB, In, Out);
  REQUIRE(Out.RCX == 0);
  const ExecStats Movs64 = Env.ExecuteAndCountSim(MovsB, In, Out);
  REQUIRE(Out.RCX == 0);

  In.RCX = 128;
  const ExecStats Stos128 = Env.ExecuteAndCountSim(StosB, In, Out);
  REQUIRE(Out.RCX == 0);
  const ExecStats Movs128 = Env.ExecuteAndCountSim(MovsB, In, Out);
  REQUIRE(Out.RCX == 0);

  In.RCX = 256;
  const ExecStats Stos256 = Env.ExecuteAndCountSim(StosB, In, Out);
  REQUIRE(Out.RCX == 0);
  const ExecStats Movs256 = Env.ExecuteAndCountSim(MovsB, In, Out);
  REQUIRE(Out.RCX == 0);

  // Exact 64B multiples must take the zero-tail fast exit instead of falling through 6 taken tbz checks.
  INFO("STOSB_64 insns=" << Stos64.Instructions << " taken=" << Stos64.TakenBranches
       << " | STOSB_128 insns=" << Stos128.Instructions << " taken=" << Stos128.TakenBranches
       << " | STOSB_256 insns=" << Stos256.Instructions << " taken=" << Stos256.TakenBranches);
  INFO("MOVSB_64 insns=" << Movs64.Instructions << " taken=" << Movs64.TakenBranches
       << " | MOVSB_128 insns=" << Movs128.Instructions << " taken=" << Movs128.TakenBranches
       << " | MOVSB_256 insns=" << Movs256.Instructions << " taken=" << Movs256.TakenBranches);

  REQUIRE(Stos128.Instructions > 0);
  REQUIRE(Movs128.Instructions > 0);

  REQUIRE(Stos64.TakenBranches <= 5);
  REQUIRE(Stos128.TakenBranches == Stos64.TakenBranches + 1);
  REQUIRE(Stos128.Instructions == Stos64.Instructions + 4);
  REQUIRE(Stos256.TakenBranches == Stos64.TakenBranches + 3);
  REQUIRE(Stos256.Instructions == Stos64.Instructions + 12);

  REQUIRE(Movs64.TakenBranches <= 5);
  REQUIRE(Movs128.TakenBranches == Movs64.TakenBranches + 1);
  REQUIRE(Movs128.Instructions == Movs64.Instructions + 6);
  REQUIRE(Movs256.TakenBranches == Movs64.TakenBranches + 3);
  REQUIRE(Movs256.Instructions == Movs64.Instructions + 18);
}
#endif
