// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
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

class TestSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  uint64_t DataPage0 {};
  bool Page0ReadOnly {true};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, false, false};
    }
    return {0, UINT64_MAX, true, false};
  }

  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    if (SameImageSection) {
      *SameImageSection = false;
    }
    if (Size == 0 || Address + Size < Address) {
      return false;
    }
    const uint64_t First = Address & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t Last = (Address + Size - 1ULL) & FEXCore::Utils::FEX_PAGE_MASK;
    for (uint64_t P = First;; P += FEXCore::Utils::FEX_PAGE_SIZE) {
      if (P >= ExecBase && P < ExecBase + ExecSize) {
        // Code page is read-only.
      } else if (P == DataPage0 && Page0ReadOnly) {
        // Read-only data page.
      } else {
        return false;
      }
      if (P == Last) {
        break;
      }
    }
    if (SameImageSection) {
      *SameImageSection = true;
    }
    return true;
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

struct OptTestOptions {
  bool Is64Bit = true;
  bool O0 = false;
  bool SupportsAPFLG = false;
  bool EnableAVX = false;
  bool ForceAdvSIMD = false;
  bool Disassemble = false;
  bool Page0ReadOnly = true;
};

struct OptTestEnv {
  bool Is64Bit = true;
  bool DisableOpts = false;
  size_t PageSize = 4096;
  uint64_t SentinelStopRIP = 0;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TestSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;

  // Layout of Mem (6 pages):
  //   [0]: CodePage (RW)
  //   [1]: StackPage (RW)
  //   [2]: DataPage0 (RO-queryable .rdata)
  //   [3]: WorkPageA (RW input array)
  //   [4]: WorkPageB (RW output array)
  //   [5]: GuardPage (PROT_NONE, immediately following WorkPageB)
  uint8_t* Mem {};
  size_t TotalMemSize = 0;
  size_t CodeCursor = 0;

  explicit OptTestEnv(OptTestOptions Opts = {})
    : Is64Bit(Opts.Is64Bit)
    , DisableOpts(Opts.O0) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * 6;
    SentinelStopRIP = Is64Bit ? 0x0000'DEAD'BEEF'0000ULL : 0x0000'0000'00FE'E000ULL;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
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
    if (Opts.EnableAVX || Opts.ForceAdvSIMD) {
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    }
    if (Opts.EnableAVX) {
      HostFeatures.ProcessFeatures.SupportsAVX = true;
    }

    if (Is64Bit) {
      Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    } else {
      Mem = static_cast<uint8_t*>(AllocLow32(TotalMemSize));
    }
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 4);
    REQUIRE(::mprotect(Mem + PageSize * 5, PageSize, PROT_NONE) == 0);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(Mem);
    SyscallHandler.ExecSize = PageSize;
    SyscallHandler.DataPage0 = reinterpret_cast<uint64_t>(Mem + PageSize * 2);
    SyscallHandler.Page0ReadOnly = Opts.Page0ReadOnly;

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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~OptTestEnv() {
    if (Mem && Mem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(Mem, TotalMemSize);
      } else {
        ::munmap(Mem, TotalMemSize);
      }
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
    return Mem + PageSize * 2;
  }
  uint8_t* SrcPage() const {
    return Mem + PageSize * 3;
  }
  uint8_t* DstPage() const {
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

  const fextl::vector<fextl::string>& CompileAndDisassemble(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Capture.Compile(*CTX, Thread, RIP, 256);
    return Capture.Lines;
  }

  FullRegState Execute(uint64_t GuestRIP, const FullRegState& In) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->AvxHighDirtyMask = 0xFFFFU;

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
    Frame->State.gregs[FEXCore::X86State::REG_R8] = In.R8;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = In.R9;
    Frame->State.gregs[FEXCore::X86State::REG_R10] = In.R10;
    Frame->State.gregs[FEXCore::X86State::REG_R11] = In.R11;
    for (size_t i = 0; i < In.YMM.size(); ++i) {
      Frame->State.xmm.avx.data[i][0] = In.YMM[i][0];
      Frame->State.xmm.avx.data[i][1] = In.YMM[i][1];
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
      Out.YMM[i][0] = Frame->State.xmm.avx.data[i][0];
      Out.YMM[i][1] = Frame->State.xmm.avx.data[i][1];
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

void CheckStatesMatch(const FullRegState& Got, const FullRegState& Ref, bool CheckEFLAGS = true, uint64_t EflagsMask = EFLAGS_ARITH_MASK) {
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
  if (CheckEFLAGS) {
    CHECK((Got.EFLAGS & EflagsMask) == (Ref.EFLAGS & EflagsMask));
  }
  for (size_t i = 0; i < Got.YMM.size(); ++i) {
    for (size_t lane = 0; lane < 4; ++lane) {
      CHECK(Got.YMM[i][lane] == Ref.YMM[i][lane]);
    }
  }
}

constexpr std::array<uint64_t, 13> kTripCounts {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64};

// Helper: append little-endian 64-bit integer to byte vector.
void AppendU64(fextl::vector<uint8_t>& V, uint64_t Val) {
  for (int i = 0; i < 8; ++i) {
    V.push_back(static_cast<uint8_t>((Val >> (i * 8)) & 0xFFU));
  }
}

// Helper: post-update 64-bit relational loop reading [rdi + rcx*8].
// xor eax, eax; .loop: add rax, [rdi + rcx*8]; add/sub rcx, step; cmp rcx, rdx; jcc .loop; ret
fextl::vector<uint8_t> BuildRelMemLoop64(bool CountUp, uint8_t Step, uint8_t JccOpcode) {
  return {
    0x31,      0xC0, // xor eax, eax
    0x48,      0x03, 0x04,
    0xCF, // add rax, [rdi + rcx*8]
    0x48,      0x83, uint8_t(CountUp ? 0xC1 : 0xE9),
    Step,                  // add/sub rcx, Step
    0x48,      0x39, 0xD1, // cmp rcx, rdx
    JccOpcode, 0xF3,       // jcc .loop (-13)
    0xC3,                  // ret
  };
}

// Helper: post-update 64-bit fault-free relational loop (for signed/unsigned boundary wraparound).
// xor eax, eax; .loop: add rax, rbx; add/sub rcx, step; cmp rcx, rdx; jcc .loop; ret
fextl::vector<uint8_t> BuildRelPureLoop64(bool CountUp, uint8_t Step, uint8_t JccOpcode) {
  return {
    0x31,      0xC0,       // xor eax, eax
    0x48,      0x01, 0xD8, // add rax, rbx
    0x48,      0x83, uint8_t(CountUp ? 0xC1 : 0xE9),
    Step,                  // add/sub rcx, Step
    0x48,      0x39, 0xD1, // cmp rcx, rdx
    JccOpcode, 0xF4,       // jcc .loop (-12)
    0xC3,                  // ret
  };
}

// Helper: post-update 32-bit fault-free relational loop in 64-bit mode.
// xor eax, eax; .loop: add eax, ebx; add/sub ecx, step; cmp ecx, edx; jcc .loop; ret
fextl::vector<uint8_t> BuildRelPureLoop32In64(bool CountUp, uint8_t Step, uint8_t JccOpcode) {
  return {
    0x31,      0xC0, // xor eax, eax
    0x01,      0xD8, // add eax, ebx
    0x83,      uint8_t(CountUp ? 0xC1 : 0xE9),
    Step,            // add/sub ecx, Step
    0x39,      0xD1, // cmp ecx, edx
    JccOpcode, 0xF7, // jcc .loop (-9)
    0xC3,            // ret
  };
}

// Helper: pre-update compare 64-bit fault-free relational loop.
// xor eax, eax; .loop: add rax, rbx; cmp rcx, rdx; lea rcx, [rcx + signed_step]; jcc .loop; ret
fextl::vector<uint8_t> BuildPreUpdateRelLoop64(int8_t SignedStep, uint8_t JccOpcode) {
  return {
    0x31,      0xC0,                                         // xor eax, eax
    0x48,      0x01, 0xD8,                                   // add rax, rbx
    0x48,      0x39, 0xD1,                                   // cmp rcx, rdx
    0x48,      0x8D, 0x49, static_cast<uint8_t>(SignedStep), // lea rcx, [rcx + SignedStep]
    JccOpcode, 0xF4,                                         // jcc .loop (-12)
    0xC3,                                                    // ret
  };
}

// Helper: pre-update compare 64-bit memory-reading loop.
// xor eax, eax; .loop: add rax, [rdi + rcx*8]; cmp rcx, rdx; lea rcx, [rcx + 1]; jb .loop; ret
fextl::vector<uint8_t> BuildPreUpdateMemLoop64() {
  return {
    0x31, 0xC0,             // xor eax, eax
    0x48, 0x03, 0x04, 0xCF, // add rax, [rdi + rcx*8]
    0x48, 0x39, 0xD1,       // cmp rcx, rdx
    0x48, 0x8D, 0x49, 0x01, // lea rcx, [rcx + 1]
    0x72, 0xF3,             // jb .loop (-13)
    0xC3,                   // ret
  };
}
} // namespace

TEST_CASE("LoopLicmUnrollOpt - A1 register-bound relational Unrolled hoists Limit for 2-insn backedge") {
  SECTION("ARM64 disassembly: zero ccmp in Unrolled, Limit hoisted before Unrolled, zero stack spills") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .Disassemble = true});

    for (const auto& [CountUp, Step, Jcc] : std::array<std::tuple<bool, uint8_t, uint8_t>, 4> {{
           {true, 1, 0x72},  // ULT (jb)
           {true, 2, 0x76},  // ULE (jbe)
           {true, 1, 0x7C},  // SLT (jl)
           {false, 2, 0x7F}, // SGT (jg)
         }}) {
      const auto& Lines = Env.CompileAndDisassemble(BuildRelMemLoop64(CountUp, Step, Jcc));
      CHECK_FALSE(HasStackSpill(Lines));

      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2); // Unrolled + Epilogue
      const auto& Unrolled = Loops[0];
      CHECK(CountInRange(Lines, Unrolled.StartIdx, Unrolled.BranchIdx, "ccmp") == 0);
      // Backedge is 2-insn cmp + b.cc (Limit was hoisted into Unrolled's preheader).
      REQUIRE(Unrolled.BranchIdx >= 1);
      CHECK(Lines[Unrolled.BranchIdx - 1].find("cmp ") != std::string_view::npos);
      // Limit computation appears strictly before Unrolled's loop start.
      const std::string_view LimitOp = CountUp ? "sub " : "add ";
      CHECK(CountInRange(Lines, 0, Unrolled.StartIdx - 1, LimitOp) >= 1);
    }
  }

  SECTION("VIXL execution oracle: all 8 signed/unsigned relational ops across trip counts & wraparound") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    auto* OptArr = reinterpret_cast<uint64_t*>(Opt.SrcPage());
    auto* RefArr = reinterpret_cast<uint64_t*>(Ref.SrcPage());
    for (size_t i = 0; i < 256; ++i) {
      const uint64_t Val = 0x10001ULL * (i + 1) ^ (i << 7);
      OptArr[i] = Val;
      RefArr[i] = Val;
    }

    // Memory-reading count-up ULT/ULE across kTripCounts.
    for (uint8_t Jcc : {uint8_t {0x72}, uint8_t {0x76}, uint8_t {0x7C}, uint8_t {0x7E}}) {
      const auto Code = BuildRelMemLoop64(true, 1, Jcc);
      const uint64_t OptRIP = Opt.StageCode(Code);
      const uint64_t RefRIP = Ref.StageCode(Code);
      for (uint64_t Trips : kTripCounts) {
        FullRegState InOpt {};
        InOpt.RCX = 0;
        InOpt.RDX = Trips;
        InOpt.RDI = reinterpret_cast<uint64_t>(OptArr);
        FullRegState InRef = InOpt;
        InRef.RDI = reinterpret_cast<uint64_t>(RefArr);

        auto Got = Opt.Execute(OptRIP, InOpt);
        auto Exp = Ref.Execute(RefRIP, InRef);
        Got.RDI = 0;
        Exp.RDI = 0;
        CheckStatesMatch(Got, Exp);
      }
    }

    // Fault-free 64-bit boundary wraparound tests across all 8 relational conditions.
    struct RelCase {
      bool CountUp;
      uint8_t Step;
      uint8_t Jcc;
      uint64_t Start;
      uint64_t Bound;
    };
    const std::array<RelCase, 17> BoundaryCases {{
      {true, 1, 0x72, 0, 0},
      {true, 1, 0x72, 5, 3},
      {true, 1, 0x72, UINT64_MAX - 6, UINT64_MAX},
      {true, 2, 0x76, UINT64_MAX - 10, UINT64_MAX - 1},
      {true, 1, 0x7C, static_cast<uint64_t>(INT64_MIN), static_cast<uint64_t>(INT64_MIN) + 9},
      {true, 1, 0x7C, static_cast<uint64_t>(INT64_MAX) - 7, static_cast<uint64_t>(INT64_MAX)},
      {true, 2, 0x7E, static_cast<uint64_t>(INT64_MIN), static_cast<uint64_t>(INT64_MIN) + 10},
      {true, 1, 0x7E, static_cast<uint64_t>(-10LL), static_cast<uint64_t>(7LL)},
      {false, 1, 0x77, 1, 0},
      {false, 1, 0x77, 3, 5},
      {false, 1, 0x77, 17, 0},
      {false, 2, 0x73, 20, 2},
      {false, 1, 0x77, UINT64_MAX, UINT64_MAX - 9},
      {false, 1, 0x7F, static_cast<uint64_t>(INT64_MAX), static_cast<uint64_t>(INT64_MAX) - 11},
      {false, 1, 0x7F, static_cast<uint64_t>(INT64_MIN) + 8, static_cast<uint64_t>(INT64_MIN)},
      {false, 2, 0x7D, static_cast<uint64_t>(9LL), static_cast<uint64_t>(-9LL)},
      {false, 4, 0x7D, 64, 4},
    }};
    for (const auto& C : BoundaryCases) {
      const auto Code = BuildRelPureLoop64(C.CountUp, C.Step, C.Jcc);
      const uint64_t OptRIP = Opt.StageCode(Code);
      const uint64_t RefRIP = Ref.StageCode(Code);
      FullRegState In {};
      In.RCX = C.Start;
      In.RDX = C.Bound;
      In.RBX = 0x13579BDFULL;
      CheckStatesMatch(Opt.Execute(OptRIP, In), Ref.Execute(RefRIP, In));
    }

    // 32-bit signed/unsigned wraparound boundary cases in 64-bit mode.
    const std::array<RelCase, 6> BoundaryCases32 {{
      {true, 1, 0x72, UINT32_MAX - 7, UINT32_MAX},
      {true, 1, 0x7C, static_cast<uint32_t>(INT32_MIN), static_cast<uint32_t>(INT32_MIN) + 9},
      {true, 1, 0x7C, static_cast<uint32_t>(INT32_MAX) - 9, static_cast<uint32_t>(INT32_MAX)},
      {false, 1, 0x77, 15, 0},
      {false, 1, 0x7F, static_cast<uint32_t>(INT32_MAX), static_cast<uint32_t>(INT32_MAX) - 11},
      {false, 2, 0x7D, static_cast<uint32_t>(7), static_cast<uint32_t>(-11)},
    }};
    for (const auto& C : BoundaryCases32) {
      const auto Code = BuildRelPureLoop32In64(C.CountUp, C.Step, C.Jcc);
      const uint64_t OptRIP = Opt.StageCode(Code);
      const uint64_t RefRIP = Ref.StageCode(Code);
      FullRegState In {};
      In.RCX = C.Start | (0xABCD0000ULL << 32); // Nonzero upper 32 bits must zero-extend cleanly
      In.RDX = C.Bound;
      In.RBX = 0x2468ACE1U;
      CheckStatesMatch(Opt.Execute(OptRIP, In), Ref.Execute(RefRIP, In));
    }
  }

  SECTION("32-bit x86 guest: register-bound ULT unrolls 4x with hoisted Limit") {
    const fextl::vector<uint8_t> Loop32 {
      0x31, 0xC0,       // xor eax, eax
      0x03, 0x04, 0x8F, // add eax, [edi + ecx*4]
      0x83, 0xC1, 0x01, // add ecx, 1
      0x39, 0xD1,       // cmp ecx, edx
      0x72, 0xF6,       // jb .loop (-10)
      0xC3,             // ret
    };

    if (true) {
#ifdef VIXL_DISASSEMBLER
      OptTestEnv DisEnv({.Is64Bit = false, .Disassemble = true});
      const auto& Lines = DisEnv.CompileAndDisassemble(Loop32);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ccmp") == 0);
#endif
    }

    OptTestEnv Opt({.Is64Bit = false, .O0 = false});
    OptTestEnv Ref({.Is64Bit = false, .O0 = true});
    auto* OptArr = reinterpret_cast<uint32_t*>(Opt.SrcPage());
    auto* RefArr = reinterpret_cast<uint32_t*>(Ref.SrcPage());
    for (uint32_t i = 0; i < 128; ++i) {
      OptArr[i] = i * 17U + 3U;
      RefArr[i] = i * 17U + 3U;
    }
    const uint64_t OptRIP = Opt.StageCode(Loop32);
    const uint64_t RefRIP = Ref.StageCode(Loop32);
    for (uint64_t Trips : kTripCounts) {
      FullRegState InOpt {};
      InOpt.RCX = 0;
      InOpt.RDX = Trips;
      InOpt.RDI = reinterpret_cast<uint64_t>(OptArr);
      FullRegState InRef = InOpt;
      InRef.RDI = reinterpret_cast<uint64_t>(RefArr);

      auto Got = Opt.Execute(OptRIP, InOpt);
      auto Exp = Ref.Execute(RefRIP, InRef);
      Got.RDI = 0;
      Exp.RDI = 0;
      CheckStatesMatch(Got, Exp);
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - A2 pre-update compare loops unroll 4x across all boundary cases") {
  SECTION("ARM64 disassembly: pre-update compare unrolls 4x with hoisted Limit and zero ccmp") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .Disassemble = true});

    const auto& Lines = Env.CompileAndDisassemble(BuildPreUpdateMemLoop64());
    CHECK_FALSE(HasStackSpill(Lines));
    const auto Loops = FindBackwardLoops(Lines);
    REQUIRE(Loops.size() == 2); // Unrolled + Epilogue
    CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ccmp") == 0);
    // 4x unrolled memory loads inside Unrolled.
    CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ldr ") == 4);
  }

  SECTION("VIXL execution oracle: pre-update ULT/ULE/SLT/SGT/NEQ0 across trip counts & wraparound") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    auto* OptArr = reinterpret_cast<uint64_t*>(Opt.SrcPage());
    auto* RefArr = reinterpret_cast<uint64_t*>(Ref.SrcPage());
    for (size_t i = 0; i < 128; ++i) {
      OptArr[i] = 0x101ULL * i + 7ULL;
      RefArr[i] = 0x101ULL * i + 7ULL;
    }

    // Memory-reading pre-update ULT.
    {
      const auto Code = BuildPreUpdateMemLoop64();
      const uint64_t OptRIP = Opt.StageCode(Code);
      const uint64_t RefRIP = Ref.StageCode(Code);
      for (uint64_t Trips : kTripCounts) {
        FullRegState InOpt {};
        InOpt.RCX = 0;
        InOpt.RDX = Trips;
        InOpt.RDI = reinterpret_cast<uint64_t>(OptArr);
        FullRegState InRef = InOpt;
        InRef.RDI = reinterpret_cast<uint64_t>(RefArr);
        auto Got = Opt.Execute(OptRIP, InOpt);
        auto Exp = Ref.Execute(RefRIP, InRef);
        Got.RDI = 0;
        Exp.RDI = 0;
        CheckStatesMatch(Got, Exp);
      }
    }

    // Fault-free pre-update relational cases (count-up & count-down, signed & unsigned, wraparound).
    struct PreCase {
      int8_t Step;
      uint8_t Jcc;
      uint64_t Start;
      uint64_t Bound;
    };
    const std::array<PreCase, 12> Cases {{
      {1, 0x72, 0, 0},
      {1, 0x72, 0, 17},
      {1, 0x72, UINT64_MAX - 4, UINT64_MAX},
      {1, 0x72, UINT64_MAX - 3, UINT64_MAX},
      {4, 0x76, 0, 64},
      {1, 0x7C, static_cast<uint64_t>(-10LL), static_cast<uint64_t>(9LL)},
      {1, 0x7C, static_cast<uint64_t>(INT64_MIN), static_cast<uint64_t>(INT64_MIN) + 9},
      {1, 0x7E, static_cast<uint64_t>(INT64_MAX) - 6, static_cast<uint64_t>(INT64_MAX) - 1},
      {-1, 0x77, 17, 0},
      {-2, 0x73, 20, 2},
      {-2, 0x7F, static_cast<uint64_t>(11LL), static_cast<uint64_t>(-7LL)},
      {-1, 0x7D, static_cast<uint64_t>(INT64_MIN) + 9, static_cast<uint64_t>(INT64_MIN) + 2},
    }};
    for (const auto& C : Cases) {
      const auto Code = BuildPreUpdateRelLoop64(C.Step, C.Jcc);
      const uint64_t OptRIP = Opt.StageCode(Code);
      const uint64_t RefRIP = Ref.StageCode(Code);
      FullRegState In {};
      In.RCX = C.Start;
      In.RDX = C.Bound;
      In.RBX = 0x55AA33CCULL;
      CheckStatesMatch(Opt.Execute(OptRIP, In), Ref.Execute(RefRIP, In));
    }

    // Pre-update count-up NEQ 0: test rcx, rcx; lea rcx, [rcx + 1]; jne .loop
    // Note: x86 TEST leaves AF (bit 4) architecturally undefined.
    constexpr uint64_t EFLAGS_NO_AF_MASK = EFLAGS_ARITH_MASK & ~0x10ULL;
    const fextl::vector<uint8_t> PreUpNeq0 {
      0x31, 0xC0,             // xor eax, eax
      0x48, 0x01, 0xD8,       // add rax, rbx
      0x48, 0x85, 0xC9,       // test rcx, rcx
      0x48, 0x8D, 0x49, 0x01, // lea rcx, [rcx + 1]
      0x75, 0xF4,             // jne .loop (-12)
      0xC3,                   // ret
    };
    const uint64_t OptUpRIP = Opt.StageCode(PreUpNeq0);
    const uint64_t RefUpRIP = Ref.StageCode(PreUpNeq0);
    for (uint64_t Trips : kTripCounts) {
      FullRegState In {};
      In.RCX = (Trips == 0) ? 0ULL : (0ULL - Trips);
      In.RBX = 0x99887766ULL;
      CheckStatesMatch(Opt.Execute(OptUpRIP, In), Ref.Execute(RefUpRIP, In), true, EFLAGS_NO_AF_MASK);
    }

    // Pre-update count-down NEQ 0: test rcx, rcx; lea rcx, [rcx - 1]; jne .loop
    const fextl::vector<uint8_t> PreDownNeq0 {
      0x31, 0xC0,             // xor eax, eax
      0x48, 0x01, 0xD8,       // add rax, rbx
      0x48, 0x85, 0xC9,       // test rcx, rcx
      0x48, 0x8D, 0x49, 0xFF, // lea rcx, [rcx - 1]
      0x75, 0xF4,             // jne .loop (-12)
      0xC3,                   // ret
    };
    const uint64_t OptDnRIP = Opt.StageCode(PreDownNeq0);
    const uint64_t RefDnRIP = Ref.StageCode(PreDownNeq0);
    for (uint64_t Trips : kTripCounts) {
      FullRegState In {};
      In.RCX = Trips;
      In.RBX = 0x11223344ULL;
      CheckStatesMatch(Opt.Execute(OptDnRIP, In), Ref.Execute(RefDnRIP, In), true, EFLAGS_NO_AF_MASK);
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - A3 fault-free linear IV folding, parallel fan-out, and fault safety") {
  // Pure counter loop: imul rax, rdx; add rax, rbx; dec rcx; jnz .loop; ret
  const fextl::vector<uint8_t> PureCounterLoop {
    0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
    0x48, 0x0F, 0xAF, 0xC2,       // imul rax, rdx
    0x48, 0x01, 0xD8,             // add rax, rbx
    0x48, 0xFF, 0xC9,             // dec rcx
    0x75, 0xF4,                   // jnz .loop (-12)
    0xC3,                         // ret
  };

  // Parallel fan-out loop: add rax, rcx; sub rcx, 2; ja .loop; ret
  const fextl::vector<uint8_t> FanOutLoop {
    0x31, 0xC0,             // xor eax, eax
    0x48, 0x01, 0xC8,       // add rax, rcx
    0x48, 0x83, 0xE9, 0x02, // sub rcx, 2
    0x77, 0xF7,             // ja .loop (-9)
    0xC3,                   // ret
  };

  // Dual folded IVs: add rax, rdx; add rdx, 5; dec rcx; jnz .loop; ret
  const fextl::vector<uint8_t> DualIVLoop {
    0x31, 0xC0,             // xor eax, eax
    0x48, 0x01, 0xD0,       // add rax, rdx
    0x48, 0x83, 0xC2, 0x05, // add rdx, 5
    0x48, 0xFF, 0xC9,       // dec rcx
    0x75, 0xF4,             // jnz .loop (-12)
    0xC3,                   // ret
  };

  // 32-bit IV update in 64-bit mode reading 64-bit rcx: add rax, rcx; dec ecx; jnz .loop; ret
  const fextl::vector<uint8_t> NarrowIVIn64Loop {
    0x31, 0xC0,       // xor eax, eax
    0x48, 0x01, 0xC8, // add rax, rcx
    0xFF, 0xC9,       // dec ecx
    0x75, 0xF9,       // jnz .loop (-7)
    0xC3,             // ret
  };

  SECTION("ARM64 disassembly: 4x counter collapses to 1x sub #4 and fan-out breaks serial chain") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .Disassemble = true});

    // Pure counter: 4x fused `madd` (imul+add) + ONLY 1x `sub x7, x7, #0x4` inside Unrolled.
    {
      const auto& Lines = Env.CompileAndDisassemble(PureCounterLoop);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      const auto& Unr = Loops[0];
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "madd ") == 4);
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "sub x7, x7, #0x4") == 1);
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "sub x7, x7, #0x1") == 0);
    }

    // Parallel fan-out: offsets #2, #4, #6 + single final `sub x7, x7, #0x8`.
    {
      const auto& Lines = Env.CompileAndDisassemble(FanOutLoop);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      const auto& Unr = Loops[0];
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "sub x7, x7, #0x8") == 1);
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "sub x7, x7, #0x2") == 0);
    }

    // Dual IV: both rdx (+20) and rcx (-4) fold cleanly.
    {
      const auto& Lines = Env.CompileAndDisassemble(DualIVLoop);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2);
      const auto& Unr = Loops[0];
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "#0x14 (20)") == 1);
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "sub x7, x7, #0x4") == 1);
    }
  }

  SECTION("VIXL execution oracle: exact results across trip counts & upper-32 clearing") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    const uint64_t OptPure = Opt.StageCode(PureCounterLoop);
    const uint64_t RefPure = Ref.StageCode(PureCounterLoop);
    const uint64_t OptFan = Opt.StageCode(FanOutLoop);
    const uint64_t RefFan = Ref.StageCode(FanOutLoop);
    const uint64_t OptDual = Opt.StageCode(DualIVLoop);
    const uint64_t RefDual = Ref.StageCode(DualIVLoop);
    const uint64_t OptNar = Opt.StageCode(NarrowIVIn64Loop);
    const uint64_t RefNar = Ref.StageCode(NarrowIVIn64Loop);

    for (uint64_t Trips : kTripCounts) {
      if (Trips == 0) {
        continue; // dec rcx; jnz with rcx==0 wraps around 2^64.
      }
      FullRegState In {};
      In.RCX = Trips;
      In.RDX = 3;
      In.RBX = 7;
      CheckStatesMatch(Opt.Execute(OptPure, In), Ref.Execute(RefPure, In));
      CheckStatesMatch(Opt.Execute(OptDual, In), Ref.Execute(RefDual, In));

      // Fan-out loop: sub rcx, 2; ja works for even/odd including 0, 1, 2.
      In.RCX = Trips * 2 + (Trips & 1ULL);
      CheckStatesMatch(Opt.Execute(OptFan, In), Ref.Execute(RefFan, In));

      // Narrow 32-bit IV update with nonzero upper 32 bits on entry!
      In.RCX = (0xCAFEBABEULL << 32) | Trips;
      CheckStatesMatch(Opt.Execute(OptNar, In), Ref.Execute(RefNar, In));
    }
  }

  SECTION("Mid-loop SIGSEGV fault safety: faulting memory loop preserves exact RIP and guest GPRs") {
#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
    // xor eax, eax; .loop: add rax, [rdi]; add rdi, 8; dec rcx; jnz .loop; ret
    const fextl::vector<uint8_t> MemSumLoop {
      0x31, 0xC0,             // xor eax, eax
      0x48, 0x03, 0x07,       // add rax, [rdi]  (offset +2)
      0x48, 0x83, 0xC7, 0x08, // add rdi, 8
      0x48, 0xFF, 0xC9,       // dec rcx
      0x75, 0xF4,             // jnz .loop (-12)
      0xC3,                   // ret
    };

    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    // Place 6 valid qwords right before GuardPage so iteration 6 (Unrolled copy j = 2) faults.
    constexpr size_t ValidCount = 6;
    uint64_t* OptStart = reinterpret_cast<uint64_t*>(Opt.GuardPage()) - ValidCount;
    uint64_t* RefStart = reinterpret_cast<uint64_t*>(Ref.GuardPage()) - ValidCount;
    uint64_t ExpectedSum = 0;
    for (size_t i = 0; i < ValidCount; ++i) {
      const uint64_t V = 100 + i * 11;
      OptStart[i] = V;
      RefStart[i] = V;
      ExpectedSum += V;
    }

    const uint64_t OptRIP = Opt.StageCode(MemSumLoop);
    const uint64_t RefRIP = Ref.StageCode(MemSumLoop);

    FullRegState InOpt {};
    InOpt.RDI = reinterpret_cast<uint64_t>(OptStart);
    InOpt.RCX = 16;
    FullRegState InRef = InOpt;
    InRef.RDI = reinterpret_cast<uint64_t>(RefStart);

    const auto OptFault = Opt.ExecuteExpectingSegfault(OptRIP, InOpt);
    const auto RefFault = Ref.ExecuteExpectingSegfault(RefRIP, InRef);

    REQUIRE(OptFault.Faulted);
    REQUIRE(RefFault.Faulted);
    CHECK(OptFault.RestoredRIP == OptRIP + 2);
    CHECK(RefFault.RestoredRIP == RefRIP + 2);
    CHECK(OptFault.RAX == ExpectedSum);
    CHECK(OptFault.RAX == RefFault.RAX);
    CHECK(OptFault.RCX == 16 - ValidCount);
    CHECK(OptFault.RCX == RefFault.RCX);
    CHECK(OptFault.RDI == reinterpret_cast<uint64_t>(Opt.GuardPage()));
#endif
  }
}

TEST_CASE("LoopLicmUnrollOpt - A4 AVX-256 loop with avx_high context ops unrolls 4x") {
  // AVX-256 affine loop:
  //   xor ecx, ecx
  // .loop:
  //   vmovups ymm1, [rsi + rcx]
  //   vaddps  ymm1, ymm1, ymm2
  //   vmulps  ymm1, ymm1, ymm3
  //   vmovups [rdi + rcx], ymm1
  //   add rcx, 32
  //   cmp rcx, rdx
  //   jb .loop
  //   vzeroupper
  //   ret
  const fextl::vector<uint8_t> Avx256Affine {
    0x31, 0xC9,                   // xor ecx, ecx
    0xC5, 0xFC, 0x10, 0x0C, 0x0E, // vmovups ymm1, [rsi + rcx]
    0xC5, 0xF4, 0x58, 0xCA,       // vaddps ymm1, ymm1, ymm2
    0xC5, 0xF4, 0x59, 0xCB,       // vmulps ymm1, ymm1, ymm3
    0xC5, 0xFC, 0x11, 0x0C, 0x0F, // vmovups [rdi + rcx], ymm1
    0x48, 0x83, 0xC1, 0x20,       // add rcx, 32
    0x48, 0x39, 0xD1,             // cmp rcx, rdx
    0x72, 0xE5,                   // jb .loop (-27)
    0xC5, 0xF8, 0x77,             // vzeroupper
    0xC3,                         // ret
  };

  SECTION("ARM64 disassembly: AVX-256 loop unrolls 4x with hoisted Limit and zero ccmp") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .EnableAVX = true, .Disassemble = true});
    const auto& Lines = Env.CompileAndDisassemble(Avx256Affine);
    CHECK_FALSE(HasStackSpill(Lines));

    const auto Loops = FindBackwardLoops(Lines);
    REQUIRE(Loops.size() >= 2); // Unrolled + Epilogue (plus optional trailing ClearAvxHigh cold-stub return branch)
    const auto& Unr = Loops[0];
    // 4x unrolled * 2 halves (128-bit pairs) = 8 fadd + 8 fmul inside Unrolled.
    CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "fadd ") == 8);
    CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "fmul ") == 8);
    CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "ccmp") == 0);
  }

  SECTION("VIXL execution oracle: AVX-256 affine loop exact float output across trip counts") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false, .EnableAVX = true});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true, .EnableAVX = true});

    const uint64_t OptRIP = Opt.StageCode(Avx256Affine);
    const uint64_t RefRIP = Ref.StageCode(Avx256Affine);

    auto* OptSrc = reinterpret_cast<float*>(Opt.SrcPage());
    auto* RefSrc = reinterpret_cast<float*>(Ref.SrcPage());
    for (size_t i = 0; i < 64 * 8; ++i) {
      const float V = static_cast<float>(i) * 0.25f - 10.0f;
      OptSrc[i] = V;
      RefSrc[i] = V;
    }

    auto Pack4F = [](float a, float b, float c, float d) -> std::array<uint64_t, 2> {
      uint32_t ua, ub, uc, ud;
      std::memcpy(&ua, &a, 4);
      std::memcpy(&ub, &b, 4);
      std::memcpy(&uc, &c, 4);
      std::memcpy(&ud, &d, 4);
      return {static_cast<uint64_t>(ua) | (static_cast<uint64_t>(ub) << 32), static_cast<uint64_t>(uc) | (static_cast<uint64_t>(ud) << 32)};
    };

    const auto AddLo = Pack4F(1.5f, -2.0f, 3.25f, 0.5f);
    const auto AddHi = Pack4F(-0.75f, 4.0f, -1.25f, 2.5f);
    const auto MulLo = Pack4F(2.0f, 0.5f, -1.5f, 3.0f);
    const auto MulHi = Pack4F(0.25f, -2.0f, 1.25f, -0.5f);

    for (uint64_t Trips : kTripCounts) {
      if (Trips == 0) {
        continue; // Post-test loop executes at least 1 iteration when Trips == 0.
      }
      std::memset(Opt.DstPage(), 0, Opt.PageSize);
      std::memset(Ref.DstPage(), 0, Ref.PageSize);

      FullRegState InOpt {};
      InOpt.RSI = reinterpret_cast<uint64_t>(Opt.SrcPage());
      InOpt.RDI = reinterpret_cast<uint64_t>(Opt.DstPage());
      InOpt.RDX = Trips * 32;
      InOpt.YMM[2] = {AddLo[0], AddLo[1], AddHi[0], AddHi[1]};
      InOpt.YMM[3] = {MulLo[0], MulLo[1], MulHi[0], MulHi[1]};
      FullRegState InRef = InOpt;
      InRef.RSI = reinterpret_cast<uint64_t>(Ref.SrcPage());
      InRef.RDI = reinterpret_cast<uint64_t>(Ref.DstPage());

      auto Got = Opt.Execute(OptRIP, InOpt);
      auto Exp = Ref.Execute(RefRIP, InRef);
      Got.RSI = Got.RDI = 0;
      Exp.RSI = Exp.RDI = 0;
      CheckStatesMatch(Got, Exp);
      CHECK(std::memcmp(Opt.DstPage(), Ref.DstPage(), Trips * 32) == 0);
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - B1 pure vector/bit ops and extended RO address arithmetic hoist") {
  // Pure AdvSIMD loop-invariant chain: paddd + pminsd + pshufb inside loop.
  //   xor ecx, ecx
  // .loop:
  //   movdqa xmm4, xmm2
  //   paddd  xmm4, xmm3
  //   pminsd xmm4, xmm5
  //   pshufb xmm4, xmm1
  //   movdqu xmm0, [rsi + rcx]
  //   paddd  xmm0, xmm4
  //   movdqu [rdi + rcx], xmm0
  //   add rcx, 16
  //   cmp rcx, rdx
  //   jne .loop
  //   ret
  const fextl::vector<uint8_t> PureVecLoop {
    0x31, 0xC9,                   // xor ecx, ecx
    0x66, 0x0F, 0x6F, 0xE2,       // movdqa xmm4, xmm2
    0x66, 0x0F, 0xFE, 0xE3,       // paddd xmm4, xmm3
    0x66, 0x0F, 0x38, 0x39, 0xE5, // pminsd xmm4, xmm5
    0x66, 0x0F, 0x38, 0x00, 0xE1, // pshufb xmm4, xmm1
    0xF3, 0x0F, 0x6F, 0x04, 0x0E, // movdqu xmm0, [rsi + rcx]
    0x66, 0x0F, 0xFE, 0xC4,       // paddd xmm0, xmm4
    0xF3, 0x0F, 0x7F, 0x04, 0x0F, // movdqu [rdi + rcx], xmm0
    0x48, 0x83, 0xC1, 0x10,       // add rcx, 16
    0x48, 0x39, 0xD1,             // cmp rcx, rdx
    0x75, 0xD7,                   // jne .loop (-41)
    0xC3,                         // ret
  };

  // Pure GPR bit-op loop-invariant chain: popcnt + bswap inside loop.
  //   xor ecx, ecx
  // .loop:
  //   popcnt rax, rbx
  //   bswap rax
  //   xor rax, [rsi + rcx*8]
  //   mov [rdi + rcx*8], rax
  //   add rcx, 1
  //   cmp rcx, rdx
  //   jne .loop
  //   ret
  const fextl::vector<uint8_t> PureBitLoop {
    0x31, 0xC9,                   // xor ecx, ecx
    0xF3, 0x48, 0x0F, 0xB8, 0xC3, // popcnt rax, rbx
    0x48, 0x0F, 0xC8,             // bswap rax
    0x48, 0x33, 0x04, 0xCE,       // xor rax, [rsi + rcx*8]
    0x48, 0x89, 0x04, 0xCF,       // mov [rdi + rcx*8], rax
    0x48, 0x83, 0xC1, 0x01,       // add rcx, 1
    0x48, 0x39, 0xD1,             // cmp rcx, rdx
    0x75, 0xE7,                   // jne .loop (-25)
    0xC3,                         // ret
  };

  SECTION("ARM64 disassembly: invariant smin/tbl/cnt/rev disappear from hot loop body") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .ForceAdvSIMD = true, .Disassemble = true});

    // AdvSIMD pure ops hoisted out of loop body (Apple Silicon 128-bit AdvSIMD target).
    {
      const auto& Lines = Env.CompileAndDisassemble(PureVecLoop);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(!Loops.empty());
      for (const auto& L : Loops) {
        CHECK(CountInRange(Lines, L.StartIdx, L.BranchIdx, "smin ") == 0);
        CHECK(CountInRange(Lines, L.StartIdx, L.BranchIdx, "tbl ") == 0);
      }
      // They must still exist before the first loop.
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx - 1, "smin ") >= 1);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx - 1, "tbl ") >= 1);
    }

    // GPR bit ops (popcnt + bswap) hoisted out of loop body.
    {
      const auto& Lines = Env.CompileAndDisassemble(PureBitLoop);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(!Loops.empty());
      for (const auto& L : Loops) {
        CHECK(CountInRange(Lines, L.StartIdx, L.BranchIdx, "cnt ") == 0);
        CHECK(CountInRange(Lines, L.StartIdx, L.BranchIdx, "rev ") == 0);
      }
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx - 1, "cnt ") >= 1);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx - 1, "rev ") >= 1);
    }
  }

  SECTION("Extended RO address arithmetic hoists when Page0ReadOnly=true and refuses when writable") {
    RequireDisassembly();

    auto BuildConstAddrROLoop = [](uint64_t BaseAddr) {
      // xor ecx, ecx
      // .loop:
      //   mov r8, BaseAddr (imm64)
      //   mov r9d, 5
      //   shl r9, 3          (const shifted offset -> TryEvalConstAddr)
      //   mov rax, [r8 + r9] (load from BaseAddr + 40)
      //   add rax, [rsi + rcx*8]
      //   mov [rdi + rcx*8], rax
      //   add rcx, 1
      //   cmp rcx, rdx
      //   jne .loop
      //   ret
      fextl::vector<uint8_t> Code {
        0x31,
        0xC9, // xor ecx, ecx
        0x49,
        0xB8, // .loop: mov r8, imm64
      };
      AppendU64(Code, BaseAddr);
      const uint8_t Body[] {
        0x41, 0xB9, 0x05, 0x00, 0x00, 0x00, // mov r9d, 5
        0x49, 0xC1, 0xE1, 0x03,             // shl r9, 3
        0x4B, 0x8B, 0x04, 0x08,             // mov rax, [r8 + r9]
        0x48, 0x03, 0x04, 0xCE,             // add rax, [rsi + rcx*8]
        0x48, 0x89, 0x04, 0xCF,             // mov [rdi + rcx*8], rax
        0x48, 0x83, 0xC1, 0x01,             // add rcx, 1
        0x48, 0x39, 0xD1,                   // cmp rcx, rdx
        0x75, 0xD7,                         // jne .loop (-41)
        0xC3,                               // ret
      };
      Code.insert(Code.end(), std::begin(Body), std::end(Body));
      return Code;
    };

    // Read-only DataPage0: invariant load hoists out of loop!
    {
      OptTestEnv ROEnv({.Is64Bit = true, .Disassemble = true, .Page0ReadOnly = true});
      const auto Code = BuildConstAddrROLoop(reinterpret_cast<uint64_t>(ROEnv.DataPage()));
      const auto& Lines = ROEnv.CompileAndDisassemble(Code);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(!Loops.empty());
      // Inside the innermost loop (Epilogue or single loop), only 1 load ([rsi + rcx*8]) remains.
      const auto& LastLoop = Loops.back();
      CHECK(CountInRange(Lines, LastLoop.StartIdx, LastLoop.BranchIdx, "ldr ") == 1);
    }

    // Writable DataPage0: aliasing store forbids hoisting the load!
    {
      OptTestEnv RWEnv({.Is64Bit = true, .Disassemble = true, .Page0ReadOnly = false});
      const auto Code = BuildConstAddrROLoop(reinterpret_cast<uint64_t>(RWEnv.DataPage()));
      const auto& Lines = RWEnv.CompileAndDisassemble(Code);
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(!Loops.empty());
      const auto& LastLoop = Loops.back();
      CHECK(CountInRange(Lines, LastLoop.StartIdx, LastLoop.BranchIdx, "ldr ") == 2);
    }
  }

  SECTION("VIXL execution oracle: pure vector/bit loops + writable aliasing store correctness") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false, .ForceAdvSIMD = true, .Page0ReadOnly = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true, .ForceAdvSIMD = true, .Page0ReadOnly = false});

    // Pure vector loop.
    {
      auto* OptSrc = reinterpret_cast<uint32_t*>(Opt.SrcPage());
      auto* RefSrc = reinterpret_cast<uint32_t*>(Ref.SrcPage());
      for (size_t i = 0; i < 64 * 4; ++i) {
        OptSrc[i] = static_cast<uint32_t>(i * 37U + 11U);
        RefSrc[i] = static_cast<uint32_t>(i * 37U + 11U);
      }
      const uint64_t OptRIP = Opt.StageCode(PureVecLoop);
      const uint64_t RefRIP = Ref.StageCode(PureVecLoop);
      for (uint64_t Trips : kTripCounts) {
        if (Trips == 0) {
          continue;
        }
        std::memset(Opt.DstPage(), 0, Opt.PageSize);
        std::memset(Ref.DstPage(), 0, Ref.PageSize);
        FullRegState InOpt {};
        InOpt.RSI = reinterpret_cast<uint64_t>(Opt.SrcPage());
        InOpt.RDI = reinterpret_cast<uint64_t>(Opt.DstPage());
        InOpt.RDX = Trips * 16;
        InOpt.YMM[1] = {0x0001020304050607ULL, 0x08090A0B0C0D0E0FULL, 0, 0};
        InOpt.YMM[2] = {0x0000010000000050ULL, 0xFFFF000100000002ULL, 0, 0};
        InOpt.YMM[3] = {0x0000001000000020ULL, 0x0000003000000040ULL, 0, 0};
        InOpt.YMM[5] = {0x0000008000000080ULL, 0x0000008000000080ULL, 0, 0};
        FullRegState InRef = InOpt;
        InRef.RSI = reinterpret_cast<uint64_t>(Ref.SrcPage());
        InRef.RDI = reinterpret_cast<uint64_t>(Ref.DstPage());

        auto Got = Opt.Execute(OptRIP, InOpt);
        auto Exp = Ref.Execute(RefRIP, InRef);
        Got.RSI = Got.RDI = 0;
        Exp.RSI = Exp.RDI = 0;
        CheckStatesMatch(Got, Exp);
        CHECK(std::memcmp(Opt.DstPage(), Ref.DstPage(), Trips * 16) == 0);
      }
    }

    // Pure bit loop.
    {
      auto* OptSrc = reinterpret_cast<uint64_t*>(Opt.SrcPage());
      auto* RefSrc = reinterpret_cast<uint64_t*>(Ref.SrcPage());
      for (size_t i = 0; i < 64; ++i) {
        OptSrc[i] = 0x1122334455667788ULL ^ (i * 0x10101ULL);
        RefSrc[i] = OptSrc[i];
      }
      const uint64_t OptRIP = Opt.StageCode(PureBitLoop);
      const uint64_t RefRIP = Ref.StageCode(PureBitLoop);
      for (uint64_t Trips : kTripCounts) {
        if (Trips == 0) {
          continue;
        }
        std::memset(Opt.DstPage(), 0, Opt.PageSize);
        std::memset(Ref.DstPage(), 0, Ref.PageSize);
        FullRegState InOpt {};
        InOpt.RSI = reinterpret_cast<uint64_t>(Opt.SrcPage());
        InOpt.RDI = reinterpret_cast<uint64_t>(Opt.DstPage());
        InOpt.RDX = Trips;
        InOpt.RBX = 0xF0E1D2C3B4A59687ULL;
        FullRegState InRef = InOpt;
        InRef.RSI = reinterpret_cast<uint64_t>(Ref.SrcPage());
        InRef.RDI = reinterpret_cast<uint64_t>(Ref.DstPage());

        auto Got = Opt.Execute(OptRIP, InOpt);
        auto Exp = Ref.Execute(RefRIP, InRef);
        Got.RSI = Got.RDI = 0;
        Exp.RSI = Exp.RDI = 0;
        CheckStatesMatch(Got, Exp);
        CHECK(std::memcmp(Opt.DstPage(), Ref.DstPage(), Trips * 8) == 0);
      }
    }

    // Aliasing writable memory loop: store overwrites [r8 + 40] mid-loop, must match O0!
    {
      auto BuildAliasingLoop = [](uint64_t BaseAddr) {
        fextl::vector<uint8_t> Code {
          0x31,
          0xC9, // xor ecx, ecx
          0x49,
          0xB8, // .loop: mov r8, BaseAddr
        };
        AppendU64(Code, BaseAddr);
        const uint8_t Body[] {
          0x41, 0xB9, 0x05, 0x00, 0x00, 0x00, // mov r9d, 5
          0x49, 0xC1, 0xE1, 0x03,             // shl r9, 3
          0x4B, 0x8B, 0x04, 0x08,             // mov rax, [r8 + r9] (slot 5)
          0x48, 0x03, 0x04, 0xCE,             // add rax, [rsi + rcx*8]
          0x48, 0x89, 0x04, 0xCF,             // mov [rdi + rcx*8], rax (overwrites slot 5 on iter 5!)
          0x48, 0x83, 0xC1, 0x01,             // add rcx, 1
          0x48, 0x39, 0xD1,                   // cmp rcx, rdx
          0x75, 0xD7,                         // jne .loop (-41)
          0xC3,                               // ret
        };
        Code.insert(Code.end(), std::begin(Body), std::end(Body));
        return Code;
      };
      const uint64_t OptRIP = Opt.StageCode(BuildAliasingLoop(reinterpret_cast<uint64_t>(Opt.DstPage())));
      const uint64_t RefRIP = Ref.StageCode(BuildAliasingLoop(reinterpret_cast<uint64_t>(Ref.DstPage())));

      auto* OptSrc = reinterpret_cast<uint64_t*>(Opt.SrcPage());
      auto* RefSrc = reinterpret_cast<uint64_t*>(Ref.SrcPage());
      for (size_t i = 0; i < 64; ++i) {
        OptSrc[i] = i + 1;
        RefSrc[i] = i + 1;
      }

      for (uint64_t Trips : {uint64_t {6}, uint64_t {10}, uint64_t {17}}) {
        std::memset(Opt.DstPage(), 0, Opt.PageSize);
        std::memset(Ref.DstPage(), 0, Ref.PageSize);
        reinterpret_cast<uint64_t*>(Opt.DstPage())[5] = 0x1000;
        reinterpret_cast<uint64_t*>(Ref.DstPage())[5] = 0x1000;

        FullRegState InOpt {};
        InOpt.RSI = reinterpret_cast<uint64_t>(Opt.SrcPage());
        InOpt.RDI = reinterpret_cast<uint64_t>(Opt.DstPage());
        InOpt.RDX = Trips;
        FullRegState InRef = InOpt;
        InRef.RSI = reinterpret_cast<uint64_t>(Ref.SrcPage());
        InRef.RDI = reinterpret_cast<uint64_t>(Ref.DstPage());

        auto Got = Opt.Execute(OptRIP, InOpt);
        auto Exp = Ref.Execute(RefRIP, InRef);
        Got.RSI = Got.RDI = Got.R8 = 0;
        Exp.RSI = Exp.RDI = Exp.R8 = 0;
        CheckStatesMatch(Got, Exp);
        CHECK(std::memcmp(Opt.DstPage(), Ref.DstPage(), Trips * 8) == 0);
      }
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - B4 guarded diamond shared-preheader and multi-block loop body") {
  // Unrolled relational shuffle loop:
  //   pshufd indexed constant is shared by Unrolled and Epilogue -> hoisted ONCE before Guard!
  //   Limit = Bound - 64 is Unrolled-only -> stays AFTER Guard's b.ls (not before Guard)!
  const fextl::vector<uint8_t> ShuffleUnrollLoop {
    0x31, 0xC9,                   // xor ecx, ecx
    0xF3, 0x0F, 0x6F, 0x04, 0x0E, // movdqu xmm0, [rsi + rcx]
    0x66, 0x0F, 0x70, 0xC0, 0x27, // pshufd xmm0, xmm0, 0x27
    0xF3, 0x0F, 0x7F, 0x04, 0x0F, // movdqu [rdi + rcx], xmm0
    0x48, 0x83, 0xC1, 0x10,       // add rcx, 16
    0x48, 0x39, 0xD1,             // cmp rcx, rdx
    0x72, 0xE8,                   // jb .loop (-24)
    0xC3,                         // ret
  };

  // Multi-block diamond body inside loop (if/else sharing a 64-bit magic constant):
  //   xor eax, eax; xor ecx, ecx
  // .loop:
  //   mov r8, 0x9e3779b97f4a7c15
  //   test cl, 1
  //   jnz .odd
  //   add rax, r8
  //   jmp .join
  // .odd:
  //   xor rax, r8
  // .join:
  //   add rax, [rsi + rcx*8]
  //   add rcx, 1
  //   cmp rcx, rdx
  //   jb .loop
  //   ret
  fextl::vector<uint8_t> DiamondBodyLoop {
    0x31, 0xC0, // xor eax, eax
    0x31, 0xC9, // xor ecx, ecx
    0x49, 0xB8, // mov r8, 0x9e3779b97f4a7c15
  };
  AppendU64(DiamondBodyLoop, 0x9e3779b97f4a7c15ULL);
  const uint8_t DiamondTail[] {
    0xF6, 0xC1, 0x01,       // test cl, 1
    0x75, 0x05,             // jnz .odd (+5)
    0x4C, 0x01, 0xC0,       // add rax, r8
    0xEB, 0x03,             // jmp .join (+3)
    0x4C, 0x31, 0xC0,       // .odd: xor rax, r8
    0x48, 0x03, 0x04, 0xCE, // .join: add rax, [rsi + rcx*8]
    0x48, 0x83, 0xC1, 0x01, // add rcx, 1
    0x48, 0x39, 0xD1,       // cmp rcx, rdx
    0x72, 0xDC,             // jb .loop (-36)
    0xC3,                   // ret
  };
  DiamondBodyLoop.insert(DiamondBodyLoop.end(), std::begin(DiamondTail), std::end(DiamondTail));

  SECTION("ARM64 disassembly: shared vector table hoisted once before Guard, Limit kept in Unrolled preheader") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .Disassemble = true});

    {
      const auto& Lines = Env.CompileAndDisassemble(ShuffleUnrollLoop);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2); // Unrolled + Epilogue

      const auto GuardBranch = FindFirstContaining(Lines, "b.ls ");
      REQUIRE(GuardBranch.has_value());
      REQUIRE(*GuardBranch < Loops[0].StartIdx);

      // Indexed named vector constant load (`ldr q..., [x..., #...]`) appears ONCE before Guard!
      CHECK(CountInRange(Lines, 0, *GuardBranch - 1, "ldr q") == 1);
      CHECK(CountInRange(Lines, *GuardBranch, Lines.size() - 1, "ldr q15") == 0);
      // The guard folds the stride into SUBS. The loop-invariant SUB is
      // still hoisted only onto the long-trip path.
      CHECK(CountInRange(Lines, 0, *GuardBranch, "subs ") == 1);
      CHECK(CountInRange(Lines, 0, *GuardBranch, "sub ") == 0);
      CHECK(CountInRange(Lines, *GuardBranch + 1, Loops[0].StartIdx - 1, "#0x40 (64)") == 1);
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "ccmp") == 0);
    }

    // Multi-block if/else diamond inside loop hoists 64-bit magic constant ONCE before loop.
    {
      const auto& Lines = Env.CompileAndDisassemble(DiamondBodyLoop);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(!Loops.empty());
      CHECK(CountInRange(Lines, Loops[0].StartIdx, Loops[0].BranchIdx, "movk ") == 0);
      CHECK(CountInRange(Lines, 0, Loops[0].StartIdx - 1, "movk ") == 3);
    }
  }

  SECTION("VIXL execution oracle: diamond shared-preheader & multi-block loop exact across trip counts") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    auto* OptSrc = reinterpret_cast<uint64_t*>(Opt.SrcPage());
    auto* RefSrc = reinterpret_cast<uint64_t*>(Ref.SrcPage());
    for (size_t i = 0; i < 128; ++i) {
      OptSrc[i] = 0x0102030405060708ULL * (i + 1);
      RefSrc[i] = OptSrc[i];
    }

    const uint64_t OptShuf = Opt.StageCode(ShuffleUnrollLoop);
    const uint64_t RefShuf = Ref.StageCode(ShuffleUnrollLoop);
    const uint64_t OptDiam = Opt.StageCode(DiamondBodyLoop);
    const uint64_t RefDiam = Ref.StageCode(DiamondBodyLoop);

    for (uint64_t Trips : kTripCounts) {
      if (Trips == 0) {
        continue;
      }
      std::memset(Opt.DstPage(), 0, Opt.PageSize);
      std::memset(Ref.DstPage(), 0, Ref.PageSize);
      FullRegState InOpt {};
      InOpt.RSI = reinterpret_cast<uint64_t>(Opt.SrcPage());
      InOpt.RDI = reinterpret_cast<uint64_t>(Opt.DstPage());
      InOpt.RDX = Trips * 16;
      FullRegState InRef = InOpt;
      InRef.RSI = reinterpret_cast<uint64_t>(Ref.SrcPage());
      InRef.RDI = reinterpret_cast<uint64_t>(Ref.DstPage());

      auto Got = Opt.Execute(OptShuf, InOpt);
      auto Exp = Ref.Execute(RefShuf, InRef);
      Got.RSI = Got.RDI = 0;
      Exp.RSI = Exp.RDI = 0;
      CheckStatesMatch(Got, Exp);
      CHECK(std::memcmp(Opt.DstPage(), Ref.DstPage(), Trips * 16) == 0);

      InOpt.RDX = Trips;
      InRef.RDX = Trips;
      auto GotD = Opt.Execute(OptDiam, InOpt);
      auto ExpD = Ref.Execute(RefDiam, InRef);
      GotD.RSI = GotD.RDI = 0;
      ExpD.RSI = ExpD.RDI = 0;
      CheckStatesMatch(GotD, ExpD);
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - B5 nested 2D loop promotes outer-invariant values out of outer loop") {
  // Nested 2D loop:
  //   xor eax, eax
  //   xor r9d, r9d
  // .outer:                           ; r9 = 0 .. r10-1
  //   xor ecx, ecx
  // .inner:                           ; rcx = 0 .. rdx-1
  //   mov r8, 0x9e3779b97f4a7c15      ; OUTER-invariant 64-bit magic constant -> promote above .outer!
  //   lea r11, [rsi + r9*8]           ; INNER-only invariant (depends on outer IV r9) -> stays inside .outer!
  //   mov rbx, [r11 + rcx*8]
  //   xor rbx, r8
  //   add rax, rbx
  //   add rcx, 1
  //   cmp rcx, rdx
  //   jb .inner
  //   add r9, 1
  //   cmp r9, r10
  //   jb .outer
  //   ret
  fextl::vector<uint8_t> Nested2D {
    0x31,
    0xC0, // xor eax, eax
    0x45,
    0x31,
    0xC9, // xor r9d, r9d
    // .outer (offset 5):
    0x31,
    0xC9, // xor ecx, ecx
    // .inner (offset 7):
    0x49,
    0xB8, // mov r8, 0x9e3779b97f4a7c15 (10B)
  };
  AppendU64(Nested2D, 0x9e3779b97f4a7c15ULL);
  const uint8_t NestedTail[] {
    0x4E, 0x8D, 0x1C, 0xCE, // lea r11, [rsi + r9*8] (4B)
    0x49, 0x8B, 0x1C, 0xCB, // mov rbx, [r11 + rcx*8] (4B)
    0x4C, 0x31, 0xC3,       // xor rbx, r8 (3B)
    0x48, 0x01, 0xD8,       // add rax, rbx (3B)
    0x48, 0x83, 0xC1, 0x01, // add rcx, 1 (4B)
    0x48, 0x39, 0xD1,       // cmp rcx, rdx (3B)
    0x72, 0xDF,             // jb .inner (-33: 10+4+4+3+3+4+3+2 = 33)
    0x49, 0x83, 0xC1, 0x01, // add r9, 1 (4B)
    0x4D, 0x39, 0xD1,       // cmp r9, r10 (3B)
    0x72, 0xD4,             // jb .outer (-44: 2+33+4+3+2 = 44)
    0xC3,                   // ret
  };
  Nested2D.insert(Nested2D.end(), std::begin(NestedTail), std::end(NestedTail));

  SECTION("ARM64 disassembly: 64-bit magic constant promoted strictly before outer loop") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .Disassemble = true});

    const auto& Lines = Env.CompileAndDisassemble(Nested2D);
    CHECK_FALSE(HasStackSpill(Lines));
    const auto Loops = FindBackwardLoops(Lines);
    REQUIRE(Loops.size() >= 2);
    // Outermost loop spans the widest interval (last backward branch targets .outer).
    const auto& OuterLoop = Loops.back();
    REQUIRE(OuterLoop.StartIdx > 0);
    // All 3 `movk` instructions of 0x9e3779b97f4a7c15 must appear BEFORE OuterLoop.StartIdx
    // and ZERO inside the outer loop body!
    CHECK(CountInRange(Lines, 0, OuterLoop.StartIdx - 1, "movk ") == 3);
    CHECK(CountInRange(Lines, OuterLoop.StartIdx, OuterLoop.BranchIdx, "movk ") == 0);
  }

  SECTION("VIXL execution oracle: nested 2D loop exact across M x N combinations") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    auto* OptSrc = reinterpret_cast<uint64_t*>(Opt.SrcPage());
    auto* RefSrc = reinterpret_cast<uint64_t*>(Ref.SrcPage());
    for (size_t i = 0; i < 128; ++i) {
      OptSrc[i] = 0x1020304050607080ULL + i * 0x1001ULL;
      RefSrc[i] = OptSrc[i];
    }

    const uint64_t OptRIP = Opt.StageCode(Nested2D);
    const uint64_t RefRIP = Ref.StageCode(Nested2D);

    for (uint64_t M : {uint64_t {1}, uint64_t {2}, uint64_t {4}, uint64_t {7}}) {
      for (uint64_t N : {uint64_t {1}, uint64_t {2}, uint64_t {3}, uint64_t {4}, uint64_t {5}, uint64_t {9}, uint64_t {16}}) {
        FullRegState InOpt {};
        InOpt.RSI = reinterpret_cast<uint64_t>(Opt.SrcPage());
        InOpt.RDX = N;
        InOpt.R10 = M;
        FullRegState InRef = InOpt;
        InRef.RSI = reinterpret_cast<uint64_t>(Ref.SrcPage());

        auto Got = Opt.Execute(OptRIP, InOpt);
        auto Exp = Ref.Execute(RefRIP, InRef);
        Got.RSI = Got.R11 = 0;
        Exp.RSI = Exp.R11 = 0;
        CheckStatesMatch(Got, Exp);
      }
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - B3 regression: hoisted Sub(0, InlineConst) and shared temp constant across outer/inner ops") {
  // Left loop: B3 register forwarding turns Sub(r9, InlineConstant(42)) into Sub(Constant(0), InlineConstant(42)).
  // InlineSubtractZero must not inline Src1=0 when Src2 is already an InlineConstant.
  //   xor r8d, r8d
  // 1:
  //   xor r9d, r9d
  //   lea r9, [r9 - 42]
  //   add r8, r9
  //   dec ecx
  //   jne 1b
  //   ret
  const fextl::vector<uint8_t> SubZeroInlineConstLoop {
    0x45, 0x31, 0xC0,       // xor r8d, r8d
    0x45, 0x31, 0xC9,       // xor r9d, r9d
    0x4D, 0x8D, 0x49, 0xD6, // lea r9, [r9 - 42]
    0x4D, 0x01, 0xC8,       // add r8, r9
    0xFF, 0xC9,             // dec ecx
    0x75, 0xF2,             // jne -14
    0xC3,                   // ret
  };

  // Right loop: outer Or(C0=Const(1), Sub(r10, Const(1))) reuses Const(1) after the inner Sub inlines it.
  // Deferred temporary-constant cleanup must keep Const(1) alive until all admitted expressions finish emitting.
  //   xor eax, eax
  // 1:
  //   mov rbx, r10
  //   mov rax, 1
  //   sub rbx, rax
  //   or eax, ebx
  //   dec ecx
  //   jne 1b
  //   ret
  const fextl::vector<uint8_t> ReusedTempConstLoop {
    0x31, 0xC0,                               // xor eax, eax
    0x4C, 0x89, 0xD3,                         // mov rbx, r10
    0x48, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00, // mov rax, 1
    0x48, 0x29, 0xC3,                         // sub rbx, rax
    0x09, 0xD8,                               // or eax, ebx
    0xFF, 0xC9,                               // dec ecx
    0x75, 0xED,                               // jne -19
    0xC3,                                     // ret
  };

  SECTION("VIXL execution oracle: Sub(0, InlineConst) and reused temp constant match O0") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    const uint64_t OptLeft = Opt.StageCode(SubZeroInlineConstLoop);
    const uint64_t RefLeft = Ref.StageCode(SubZeroInlineConstLoop);
    const uint64_t OptRight = Opt.StageCode(ReusedTempConstLoop);
    const uint64_t RefRight = Ref.StageCode(ReusedTempConstLoop);

    for (uint64_t Rounds : {uint64_t {1}, uint64_t {2}, uint64_t {3}, uint64_t {4}, uint64_t {5}, uint64_t {20}}) {
      FullRegState InLeft {};
      InLeft.RCX = Rounds;
      const auto GotLeft = Opt.Execute(OptLeft, InLeft);
      const auto ExpLeft = Ref.Execute(RefLeft, InLeft);
      CheckStatesMatch(GotLeft, ExpLeft);
      CHECK(GotLeft.R8 == static_cast<uint64_t>(-42LL * static_cast<int64_t>(Rounds)));

      FullRegState InRight {};
      InRight.RCX = Rounds;
      InRight.R10 = 100;
      const auto GotRight = Opt.Execute(OptRight, InRight);
      const auto ExpRight = Ref.Execute(RefRight, InRight);
      CheckStatesMatch(GotRight, ExpRight);
      CHECK(GotRight.RAX == 99ULL);
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - EmitExpr constant folding for forwarded InlineConst+Constant operands") {
  // Forwarded constant into `neg rax` (`Sub(InlineConstant(0), Constant(42))`) after 4x unrolling:
  //   xor r8d, r8d
  // 1:
  //   neg rax
  //   add r8, rax
  //   mov eax, 42
  //   dec ecx
  //   jne 1b
  //   ret
  const fextl::vector<uint8_t> NegRaxMovEax42 {
    0x45, 0x31, 0xC0,             // xor r8d, r8d
    0x48, 0xF7, 0xD8,             // neg rax
    0x49, 0x01, 0xC0,             // add r8, rax
    0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
    0xFF, 0xC9,                   // dec ecx
    0x75, 0xF1,                   // jne 1b
    0xC3,                         // ret
  };

  // 32-bit `neg eax` variant: folded 32-bit result must zero-extend into 64-bit RAX.
  const fextl::vector<uint8_t> NegEaxMovEax42 {
    0x45, 0x31, 0xC0,             // xor r8d, r8d
    0xF7, 0xD8,                   // neg eax
    0x49, 0x01, 0xC0,             // add r8, rax
    0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
    0xFF, 0xC9,                   // dec ecx
    0x75, 0xF2,                   // jne 1b
    0xC3,                         // ret
  };

  // 64-bit `mov rax, 42` variant.
  const fextl::vector<uint8_t> NegRaxMovRax42 {
    0x45, 0x31, 0xC0,                         // xor r8d, r8d
    0x48, 0xF7, 0xD8,                         // neg rax
    0x49, 0x01, 0xC0,                         // add r8, rax
    0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, // mov rax, 42
    0xFF, 0xC9,                               // dec ecx
    0x75, 0xEF,                               // jne 1b
    0xC3,                                     // ret
  };

  // Shifted imm12 add/sub immediate (`0x5000 = 5 << 12`) forwarded into `neg rax`.
  const fextl::vector<uint8_t> NegRaxMovEax5000 {
    0x45, 0x31, 0xC0,             // xor r8d, r8d
    0x48, 0xF7, 0xD8,             // neg rax
    0x49, 0x01, 0xC0,             // add r8, rax
    0xB8, 0x00, 0x50, 0x00, 0x00, // mov eax, 0x5000
    0xFF, 0xC9,                   // dec ecx
    0x75, 0xF1,                   // jne 1b
    0xC3,                         // ret
  };

  // Non-inline large constant (`0x12345678`) forwarded into `neg rax`.
  const fextl::vector<uint8_t> NegRaxMovEaxLarge {
    0x45, 0x31, 0xC0,             // xor r8d, r8d
    0x48, 0xF7, 0xD8,             // neg rax
    0x49, 0x01, 0xC0,             // add r8, rax
    0xB8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
    0xFF, 0xC9,                   // dec ecx
    0x75, 0xF1,                   // jne 1b
    0xC3,                         // ret
  };

  // Folded non-admitted constant (`neg(-42) == +42`) consumed and inlined by parent `Add(r10, 42)`.
  const fextl::vector<uint8_t> FoldedTempInlinedByParent {
    0x45, 0x31, 0xC0,                         // xor r8d, r8d
    0x48, 0xF7, 0xD8,                         // neg rax
    0x4D, 0x8D, 0x0C, 0x02,                   // lea r9, [r10 + rax]
    0x4D, 0x01, 0xC8,                         // add r8, r9
    0x48, 0xC7, 0xC0, 0xD6, 0xFF, 0xFF, 0xFF, // mov rax, -42
    0xFF, 0xC9,                               // dec ecx
    0x75, 0xEB,                               // jne 1b
    0xC3,                                     // ret
  };

  // Multi-op chained pure ALU constant folding (`not` -> `xor imm` -> `and imm` -> `ror imm`).
  const fextl::vector<uint8_t> ChainedPureAluFold {
    0x45, 0x31, 0xC0,                         // xor r8d, r8d
    0x48, 0x89, 0xC2,                         // mov rdx, rax
    0x48, 0xF7, 0xD2,                         // not rdx
    0x48, 0x83, 0xF2, 0x55,                   // xor rdx, 0x55
    0x48, 0x81, 0xE2, 0x0F, 0x0F, 0x0F, 0x0F, // and rdx, 0x0f0f0f0f
    0x48, 0xC1, 0xCA, 0x05,                   // ror rdx, 5
    0x49, 0x01, 0xD0,                         // add r8, rdx
    0xB8, 0x78, 0x56, 0x34, 0x12,             // mov eax, 0x12345678
    0xFF, 0xC9,                               // dec ecx
    0x75, 0xDF,                               // jne 1b
    0xC3,                                     // ret
  };

  // Mul + Neg constant folding (`MulSub` / `Sub(0, Mul)`).
  const fextl::vector<uint8_t> MulNegFold {
    0x45, 0x31, 0xC0,             // xor r8d, r8d
    0x48, 0x89, 0xC2,             // mov rdx, rax
    0x48, 0x6B, 0xD2, 0x07,       // imul rdx, rdx, 7
    0x48, 0xF7, 0xDA,             // neg rdx
    0x49, 0x01, 0xD0,             // add r8, rdx
    0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
    0xFF, 0xC9,                   // dec ecx
    0x75, 0xEA,                   // jne 1b
    0xC3,                         // ret
  };

  // Narrow 16-bit `neg ax` + bitfield / shift ops (`movsx`, `shl`, `shr`, `sar`) on forwarded constant.
  const fextl::vector<uint8_t> NarrowNegAndShiftsFold {
    0x45, 0x31, 0xC0,             // xor r8d, r8d
    0x66, 0xF7, 0xD8,             // neg ax
    0x48, 0x0F, 0xBF, 0xD0,       // movsx rdx, ax
    0x48, 0xC1, 0xE2, 0x03,       // shl rdx, 3
    0x48, 0xC1, 0xFA, 0x01,       // sar rdx, 1
    0x48, 0xC1, 0xEA, 0x02,       // shr rdx, 2
    0x49, 0x01, 0xD0,             // add r8, rdx
    0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
    0xFF, 0xC9,                   // dec ecx
    0x75, 0xE1,                   // jne 1b (-31: 3+4+4+4+4+3+5+2+2 = 31)
    0xC3,                         // ret
  };

  SECTION("ARM64 disassembly: forwarded neg(42) and neg(0x5000) constant-fold into hoisted preheader constants") {
    RequireDisassembly();
    OptTestEnv Env({.Is64Bit = true, .Disassemble = true});

    for (const auto& Code : {NegRaxMovEax42, NegRaxMovEax5000}) {
      const auto& Lines = Env.CompileAndDisassemble(Code);
      CHECK_FALSE(HasStackSpill(Lines));
      const auto Loops = FindBackwardLoops(Lines);
      REQUIRE(Loops.size() == 2); // Unrolled + Epilogue
      const auto& Unr = Loops[0];
      // Copy 1 negates live-in rax; copies 2..4 fold `Sub(InlineConst(0), Constant)` into a single hoisted constant.
      CHECK(CountInRange(Lines, Unr.StartIdx, Unr.BranchIdx, "neg ") == 1);
    }
  }

  SECTION("VIXL execution oracle: neg of forwarded constant and chained ALU folds match O0") {
    OptTestEnv Opt({.Is64Bit = true, .O0 = false});
    OptTestEnv Ref({.Is64Bit = true, .O0 = true});

    const uint64_t OptNeg64 = Opt.StageCode(NegRaxMovEax42);
    const uint64_t RefNeg64 = Ref.StageCode(NegRaxMovEax42);
    const uint64_t OptNeg32 = Opt.StageCode(NegEaxMovEax42);
    const uint64_t RefNeg32 = Ref.StageCode(NegEaxMovEax42);
    const uint64_t OptNegMov64 = Opt.StageCode(NegRaxMovRax42);
    const uint64_t RefNegMov64 = Ref.StageCode(NegRaxMovRax42);
    const uint64_t OptNeg5000 = Opt.StageCode(NegRaxMovEax5000);
    const uint64_t RefNeg5000 = Ref.StageCode(NegRaxMovEax5000);
    const uint64_t OptNegLarge = Opt.StageCode(NegRaxMovEaxLarge);
    const uint64_t RefNegLarge = Ref.StageCode(NegRaxMovEaxLarge);
    const uint64_t OptFoldTemp = Opt.StageCode(FoldedTempInlinedByParent);
    const uint64_t RefFoldTemp = Ref.StageCode(FoldedTempInlinedByParent);
    const uint64_t OptChain = Opt.StageCode(ChainedPureAluFold);
    const uint64_t RefChain = Ref.StageCode(ChainedPureAluFold);
    const uint64_t OptMulNeg = Opt.StageCode(MulNegFold);
    const uint64_t RefMulNeg = Ref.StageCode(MulNegFold);
    const uint64_t OptNarrow = Opt.StageCode(NarrowNegAndShiftsFold);
    const uint64_t RefNarrow = Ref.StageCode(NarrowNegAndShiftsFold);

    constexpr std::array<uint64_t, 8> kRounds {1, 2, 3, 4, 5, 8, 20, 100};
    for (uint64_t Rounds : kRounds) {
      FullRegState In {};
      In.RAX = 7;
      In.RCX = Rounds;
      In.R10 = 1000;

      const auto Got64 = Opt.Execute(OptNeg64, In);
      const auto Exp64 = Ref.Execute(RefNeg64, In);
      CheckStatesMatch(Got64, Exp64);
      CHECK(Got64.R8 == static_cast<uint64_t>(-7LL + -42LL * static_cast<int64_t>(Rounds - 1)));

      const auto Got32 = Opt.Execute(OptNeg32, In);
      const auto Exp32 = Ref.Execute(RefNeg32, In);
      CheckStatesMatch(Got32, Exp32);
      const uint64_t ExpNeg32Sum =
        static_cast<uint64_t>(static_cast<uint32_t>(-7)) + static_cast<uint64_t>(static_cast<uint32_t>(-42)) * (Rounds - 1);
      CHECK(Got32.R8 == ExpNeg32Sum);

      const auto GotMov64 = Opt.Execute(OptNegMov64, In);
      const auto ExpMov64 = Ref.Execute(RefNegMov64, In);
      CheckStatesMatch(GotMov64, ExpMov64);
      CHECK(GotMov64.R8 == static_cast<uint64_t>(-7LL + -42LL * static_cast<int64_t>(Rounds - 1)));

      const auto Got5000 = Opt.Execute(OptNeg5000, In);
      const auto Exp5000 = Ref.Execute(RefNeg5000, In);
      CheckStatesMatch(Got5000, Exp5000);
      CHECK(Got5000.R8 == static_cast<uint64_t>(-7LL + -0x5000LL * static_cast<int64_t>(Rounds - 1)));

      const auto GotLarge = Opt.Execute(OptNegLarge, In);
      const auto ExpLarge = Ref.Execute(RefNegLarge, In);
      CheckStatesMatch(GotLarge, ExpLarge);
      CHECK(GotLarge.R8 == static_cast<uint64_t>(-7LL + -0x12345678LL * static_cast<int64_t>(Rounds - 1)));

      const auto GotTemp = Opt.Execute(OptFoldTemp, In);
      const auto ExpTemp = Ref.Execute(RefFoldTemp, In);
      CheckStatesMatch(GotTemp, ExpTemp);
      CHECK(GotTemp.R8 == static_cast<uint64_t>((1000LL - 7LL) + (1000LL + 42LL) * static_cast<int64_t>(Rounds - 1)));

      CheckStatesMatch(Opt.Execute(OptChain, In), Ref.Execute(RefChain, In));
      CheckStatesMatch(Opt.Execute(OptMulNeg, In), Ref.Execute(RefMulNeg, In));
      CheckStatesMatch(Opt.Execute(OptNarrow, In), Ref.Execute(RefNarrow, In));
    }
  }
}

TEST_CASE("LoopLicmUnrollOpt - EmitExpr widens narrow flag-stripped ALU ops cleanly") {
  // Exact assertion reproducer: RFCE strips dead flags from 16-bit `and dx, dx`
  // (`OP_ANDWITHFLAGS` -> `OP_AND` keeping `Header.Size == OpSize::i16Bit`), then LICM hoists it.
  const fextl::vector<uint8_t> Narrow16AndMemCounter {
    0x89, 0x4C, 0x24, 0x10, // mov dword ptr [rsp + 0x10], ecx
    0x4C, 0x89, 0xDA,       // .L1: mov rdx, r11
    0x66, 0x21, 0xD2,       //      and dx, dx
    0xFF, 0x4C, 0x24, 0x10, //      dec dword ptr [rsp + 0x10]
    0x75, 0xF4,             //      jne .L1
    0xC3,                   // ret
  };

  // Narrow 8-bit and 16-bit flag-stripped ALU chain (`and`, `add`, `sub`, `or`, `xor`) inside a loop.
  const fextl::vector<uint8_t> Narrow8And16AddSubOrXor {
    0x89, 0x4C, 0x24, 0x10, // mov dword ptr [rsp + 0x10], ecx
    0x4C, 0x89, 0xDA,       // .L1: mov rdx, r11
    0x44, 0x20, 0xD2,       //      and dl, r10b
    0x66, 0x44, 0x01, 0xCA, //      add dx, r9w
    0x66, 0x44, 0x29, 0xC2, //      sub dx, r8w
    0x08, 0xC2,             //      or dl, al
    0x66, 0x31, 0xFA,       //      xor dx, di
    0x48, 0x01, 0xD3,       //      add rbx, rdx
    0xFF, 0x4C, 0x24, 0x10, //      dec dword ptr [rsp + 0x10]
    0x75, 0xE4,             //      jne .L1
    0xC3,                   // ret
  };

  // Register-counted loop with 16-bit `and dx, r10w` hoisted across unrolling + LICM.
  const fextl::vector<uint8_t> Narrow16AndRegCounter {
    0x4C, 0x89, 0xDA,       // .L1: mov rdx, r11
    0x66, 0x44, 0x21, 0xD2, //      and dx, r10w
    0x49, 0x01, 0xD0,       //      add r8, rdx
    0xFF, 0xC9,             //      dec ecx
    0x75, 0xF2,             //      jne .L1
    0xC3,                   // ret
  };

  OptTestEnv Opt({.Is64Bit = true, .O0 = false});
  OptTestEnv Ref({.Is64Bit = true, .O0 = true});

  const uint64_t OptAnd16 = Opt.StageCode(Narrow16AndMemCounter);
  const uint64_t RefAnd16 = Ref.StageCode(Narrow16AndMemCounter);
  const uint64_t OptChain = Opt.StageCode(Narrow8And16AddSubOrXor);
  const uint64_t RefChain = Ref.StageCode(Narrow8And16AddSubOrXor);
  const uint64_t OptReg16 = Opt.StageCode(Narrow16AndRegCounter);
  const uint64_t RefReg16 = Ref.StageCode(Narrow16AndRegCounter);

  for (uint64_t Rounds : {1ULL, 2ULL, 4ULL, 9ULL}) {
    FullRegState In {};
    In.RAX = 0x1122334455667788ULL;
    In.RBX = 0x0000100020003000ULL;
    In.RCX = Rounds;
    In.RDI = 0xAABBCCDDEEFF1234ULL;
    In.R8 = 0x0102030405060708ULL;
    In.R9 = 0xF0E0D0C0B0A09080ULL;
    In.R10 = 0xDEADBEEFCAFEBABEULL;
    In.R11 = 0x123456789ABCDEF0ULL;

    CheckStatesMatch(Opt.Execute(OptAnd16, In), Ref.Execute(RefAnd16, In));
    CheckStatesMatch(Opt.Execute(OptChain, In), Ref.Execute(RefChain, In));
    CheckStatesMatch(Opt.Execute(OptReg16, In), Ref.Execute(RefReg16, In));
  }
}
