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

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <bit>
#include <cmath>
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

using Vec128 = std::array<uint64_t, 2>;
using Vec256 = std::array<uint64_t, 4>;

struct MachineState {
  uint64_t RAX {};
  uint64_t RCX {};
  uint64_t RDX {};
  uint64_t RSI {};
  uint64_t RDI {};
  std::array<Vec256, 8> YMM {};
};

struct FaultCapture {
  bool Faulted {};
  uint64_t FaultHostPC {};
  uint64_t RestoredRIP {};
  uint64_t RAX {};
  Vec128 XMM0 {};
};

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
sigjmp_buf g_FaultJmp;
volatile sig_atomic_t g_InFaultTest = 0;
uint64_t g_FaultHostPC = 0;
std::array<uint64_t, 31> g_FaultRegs {};
std::array<Vec128, 32> g_FaultFPRs {};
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
    for (unsigned r = 0; r < 32; ++r) {
      const auto Q = g_ActiveSim->ReadQRegister(r);
      std::memcpy(g_FaultFPRs[r].data(), Q.val, sizeof(Vec128));
    }
  }
#elif defined(ARCHITECTURE_arm64) && defined(__linux__)
  const auto* UC = static_cast<const ucontext_t*>(UContext);
  g_FaultHostPC = UC->uc_mcontext.pc;
  for (unsigned r = 0; r < 31; ++r) {
    g_FaultRegs[r] = UC->uc_mcontext.regs[r];
  }
  struct CtxHeader {
    uint32_t Magic;
    uint32_t Size;
  };
  struct FpsimdCtx {
    CtxHeader Head;
    uint32_t FPSR;
    uint32_t FPCR;
    __uint128_t VRegs[32];
  };
  constexpr uint32_t FPRMagic = 0x46508001U;
  const uint8_t* Cur = reinterpret_cast<const uint8_t*>(UC->uc_mcontext.__reserved);
  const uint8_t* End = Cur + sizeof(UC->uc_mcontext.__reserved);
  while (Cur + sizeof(CtxHeader) <= End) {
    const auto* Hdr = reinterpret_cast<const CtxHeader*>(Cur);
    if (Hdr->Magic == 0 || Hdr->Size == 0 || Cur + Hdr->Size > End) {
      break;
    }
    if (Hdr->Magic == FPRMagic && Hdr->Size >= sizeof(FpsimdCtx)) {
      const auto* Fp = reinterpret_cast<const FpsimdCtx*>(Cur);
      for (unsigned r = 0; r < 32; ++r) {
        std::memcpy(g_FaultFPRs[r].data(), &Fp->VRegs[r], sizeof(Vec128));
      }
      break;
    }
    Cur += Hdr->Size;
  }
#else
  (void)UContext;
#endif
  g_InFaultTest = 0;
  ::siglongjmp(g_FaultJmp, 1);
}
#endif

struct CoalesceExecEnv {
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

  // Page 0: Code, Page 1: Stack, Page 2: Data, Page 3: Guard (PROT_NONE)
  uint8_t* Mem {};
  size_t CodeCursor {};

  explicit CoalesceExecEnv(bool EnableSVE256)
    : UseSVE256(EnableSVE256) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * 4;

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
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 2);
    REQUIRE(::mprotect(Mem + PageSize * 3, PageSize, PROT_NONE) == 0);
    StopRIP = reinterpret_cast<uint64_t>(Mem + PageSize + PageSize - 64);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~CoalesceExecEnv() {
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
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
      CodeCursor = 0;
      std::memset(Mem, 0xCC, PageSize);
    }
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += 128;
    std::memset(Dst, 0xCC, 128);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  size_t CompileAndCountInsns(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Compiled = Impl()->CompileCode(Thread, RIP, 256);
    REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
    return InstructionsUntilExit(Compiled.CompiledCode, RIP).size();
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
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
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
    Out.RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX];
    Out.RDX = Frame->State.gregs[FEXCore::X86State::REG_RDX];
    Out.RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI];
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

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
  FaultCapture ExecuteExpectingSegfault(const fextl::vector<uint8_t>& Bytes, const MachineState& In, uint64_t& OutGuestRIP) {
    const uint64_t GuestRIP = StageCode(Bytes);
    OutGuestRIP = GuestRIP;
    CTX->CompileRIP(Thread, GuestRIP);
    WriteInputState(In, GuestRIP);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();

    struct sigaction SA {};
    struct sigaction OldSA {};
    SA.sa_sigaction = TestSigSegvHandler;
    SA.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&SA.sa_mask);
    REQUIRE(::sigaction(SIGSEGV, &SA, &OldSA) == 0);

    FaultCapture Res {};
    g_FaultHostPC = 0;
    g_FaultRegs.fill(0);
    g_FaultFPRs.fill(Vec128 {0, 0});

    if (::sigsetjmp(g_FaultJmp, 1) == 0) {
      g_InFaultTest = 1;
#ifdef VIXL_SIMULATOR
      vixl::aarch64::Decoder Decoder;
      vixl::aarch64::Simulator Sim(&Decoder);
      Sim.DisableGCSCheck();
      g_ActiveSim = &Sim;
      Sim.WriteXRegister(0, reinterpret_cast<int64_t>(Thread->CurrentFrame));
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
      const auto* Frame = Thread->CurrentFrame;
      if (FEXCore::X86State::REG_RAX < SigCfg.SRAGPRCount) {
        Res.RAX = g_FaultRegs[SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RAX]];
      } else {
        Res.RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX];
      }
      if (0 < SigCfg.SRAFPRCount) {
        Res.XMM0 = g_FaultFPRs[SigCfg.SRAFPRMapping[0]];
      } else {
        Res.XMM0 = {Frame->State.xmm.sse.data[0][0], Frame->State.xmm.sse.data[0][1]};
      }
    }

    REQUIRE(::sigaction(SIGSEGV, &OldSA, nullptr) == 0);
    return Res;
  }
#endif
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
  static_assert(sizeof(T) * N <= sizeof(Vec256));
  Vec256 Out {};
  std::memcpy(Out.data(), Lanes.data(), sizeof(T) * N);
  return Out;
}

template<typename T, size_t N>
std::array<T, N> UnpackLanes(const Vec256& V) {
  static_assert(sizeof(T) * N <= sizeof(Vec256));
  std::array<T, N> Out {};
  std::memcpy(Out.data(), V.data(), sizeof(T) * N);
  return Out;
}

Vec256 RefBlendBytes(const Vec256& Src1, const Vec256& Src2, const Vec256& Mask, size_t Bytes) {
  auto A = UnpackLanes<uint8_t, 32>(Src1);
  auto B = UnpackLanes<uint8_t, 32>(Src2);
  auto M = UnpackLanes<uint8_t, 32>(Mask);
  std::array<uint8_t, 32> Out {};
  for (size_t i = 0; i < Bytes; ++i) {
    Out[i] = (M[i] & 0x80U) ? B[i] : A[i];
  }
  return PackLanes(Out);
}

Vec256 RefBlendU32(const Vec256& Src1, const Vec256& Src2, const Vec256& Mask, size_t Lanes) {
  auto A = UnpackLanes<uint32_t, 8>(Src1);
  auto B = UnpackLanes<uint32_t, 8>(Src2);
  auto M = UnpackLanes<uint32_t, 8>(Mask);
  std::array<uint32_t, 8> Out {};
  for (size_t i = 0; i < Lanes; ++i) {
    Out[i] = (M[i] & 0x8000'0000U) ? B[i] : A[i];
  }
  return PackLanes(Out);
}

Vec256 RefBlendU64(const Vec256& Src1, const Vec256& Src2, const Vec256& Mask, size_t Lanes) {
  std::array<uint64_t, 4> Out {};
  for (size_t i = 0; i < Lanes; ++i) {
    Out[i] = (Mask[i] & (1ULL << 63)) ? Src2[i] : Src1[i];
  }
  return PackLanes(Out);
}

// Machine-verified x86-64 snippets (assembled with nasm).
const fextl::vector<uint8_t> VPBLENDVB_128_DISTINCT {0xC4, 0xE3, 0x71, 0x4C, 0xC2, 0x30, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_128_DST_SRC1 {0xC4, 0xE3, 0x79, 0x4C, 0xC1, 0x20, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_128_DST_SRC2 {0xC4, 0xE3, 0x71, 0x4C, 0xC0, 0x20, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_128_DST_MASK {0xC4, 0xE3, 0x71, 0x4C, 0xC2, 0x00, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_128_MEM {0xC4, 0xE3, 0x71, 0x4C, 0x07, 0x20, 0xC3};
const fextl::vector<uint8_t> VBLENDVPS_128_DISTINCT {0xC4, 0xE3, 0x71, 0x4A, 0xC2, 0x30, 0xC3};
const fextl::vector<uint8_t> VBLENDVPS_128_DST_SRC2 {0xC4, 0xE3, 0x71, 0x4A, 0xC0, 0x20, 0xC3};
const fextl::vector<uint8_t> VBLENDVPD_128_DST_MASK {0xC4, 0xE3, 0x71, 0x4B, 0xC2, 0x00, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_256_DISTINCT {0xC4, 0xE3, 0x75, 0x4C, 0xC2, 0x30, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_256_DST_SRC1 {0xC4, 0xE3, 0x7D, 0x4C, 0xC1, 0x20, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_256_DST_SRC2 {0xC4, 0xE3, 0x75, 0x4C, 0xC0, 0x20, 0xC3};
const fextl::vector<uint8_t> VPBLENDVB_256_DST_MASK {0xC4, 0xE3, 0x75, 0x4C, 0xC2, 0x00, 0xC3};
const fextl::vector<uint8_t> VBLENDVPS_256_DISTINCT {0xC4, 0xE3, 0x75, 0x4A, 0xC2, 0x30, 0xC3};
const fextl::vector<uint8_t> VBLENDVPD_256_DST_SRC2 {0xC4, 0xE3, 0x75, 0x4B, 0xC0, 0x20, 0xC3};

const fextl::vector<uint8_t> VFMADD213PS_128_REG {0xC4, 0xE2, 0x71, 0xA8, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMADD231PS_128_REG {0xC4, 0xE2, 0x71, 0xB8, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMADD132PS_128_REG {0xC4, 0xE2, 0x71, 0x98, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMSUB132PS_128_REG {0xC4, 0xE2, 0x71, 0x9A, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMADDSUB213PS_128_REG {0xC4, 0xE2, 0x71, 0xA6, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMSUBADD213PS_128_REG {0xC4, 0xE2, 0x71, 0xA7, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMADD213PS_128_MEM {0xC4, 0xE2, 0x71, 0xA8, 0x07, 0xC3};
const fextl::vector<uint8_t> VFMADD231PS_128_MEM {0xC4, 0xE2, 0x71, 0xB8, 0x07, 0xC3};
const fextl::vector<uint8_t> VFMADD132PS_128_MEM {0xC4, 0xE2, 0x71, 0x98, 0x07, 0xC3};
const fextl::vector<uint8_t> VFMADD132PS_128_SELF {0xC4, 0xE2, 0x79, 0x98, 0xC0, 0xC3};
const fextl::vector<uint8_t> VFMADDSUB132PS_128_REG {0xC4, 0xE2, 0x71, 0x96, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMADD213PS_256_REG {0xC4, 0xE2, 0x75, 0xA8, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMADD231PS_256_MEM {0xC4, 0xE2, 0x75, 0xB8, 0x07, 0xC3};
const fextl::vector<uint8_t> VFMADD132PS_256_REG {0xC4, 0xE2, 0x75, 0x98, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMADDSUB213PS_256_REG {0xC4, 0xE2, 0x75, 0xA6, 0xC2, 0xC3};
const fextl::vector<uint8_t> VFMSUBADD213PS_256_REG {0xC4, 0xE2, 0x75, 0xA7, 0xC2, 0xC3};

const fextl::vector<uint8_t> VCVTPS2PH_128_DISTINCT {0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x00, 0xC3};
const fextl::vector<uint8_t> VCVTPS2PH_128_ALIAS {0xC4, 0xE3, 0x79, 0x1D, 0xC0, 0x00, 0xC3};
const fextl::vector<uint8_t> VCVTPS2PH_256_DISTINCT {0xC4, 0xE3, 0x7D, 0x1D, 0xC8, 0x00, 0xC3};
const fextl::vector<uint8_t> VCVTPS2PH_256_ALIAS {0xC4, 0xE3, 0x7D, 0x1D, 0xC0, 0x00, 0xC3};
const fextl::vector<uint8_t> VCVTPS2PH_128_MEM {0xC4, 0xE3, 0x79, 0x1D, 0x0F, 0x00, 0xC3};
const fextl::vector<uint8_t> VCVTPS2PH_256_MEM {0xC4, 0xE3, 0x7D, 0x1D, 0x0F, 0x00, 0xC3};

const fextl::vector<uint8_t> PINSR_CHAIN {0x66, 0x0F, 0x3A, 0x20, 0xC0, 0x03, 0x66, 0x0F, 0xC4, 0xC1, 0x05, 0x66, 0x0F,
                                          0x3A, 0x22, 0xC2, 0x02, 0x66, 0x48, 0x0F, 0x3A, 0x22, 0xC6, 0x01, 0xC3};
const fextl::vector<uint8_t> VPINSR_DISTINCT_CHAIN {0xC4, 0xE3, 0x71, 0x20, 0xC0, 0x01, 0xC5, 0xF9, 0xC4, 0xC1, 0x02, 0xC4,
                                                    0xE3, 0x79, 0x22, 0xC2, 0x02, 0xC4, 0xE3, 0xF9, 0x22, 0xC6, 0x01, 0xC3};
const fextl::vector<uint8_t> INSERTPS_CHAIN {0xC4, 0xE3, 0x71, 0x21, 0xC2, 0x90, 0xC4, 0xE3, 0x79, 0x21,
                                             0x07, 0x20, 0xC4, 0xE3, 0x79, 0x21, 0xC3, 0x34, 0xC3};
const fextl::vector<uint8_t> VMOVLPD_HPD_LHPS_HLPS {0xC5, 0xF0, 0x16, 0xC2, 0xC5, 0xF0, 0x12, 0xDA, 0xC5,
                                                    0xF1, 0x12, 0x27, 0xC5, 0xE9, 0x16, 0x6F, 0x08, 0xC3};
const fextl::vector<uint8_t> VINSERTF128_256_ALIAS {0xC4, 0xE3, 0x75, 0x18, 0xC2, 0x01, 0xC4, 0xE3, 0x65, 0x18, 0xDA, 0x00, 0xC4,
                                                    0xE3, 0x75, 0x18, 0xE4, 0x00, 0xC4, 0xE3, 0x75, 0x18, 0xED, 0x01, 0xC3};
const fextl::vector<uint8_t> VMINMAX_256 {0xC5, 0xF4, 0x5D, 0xC2, 0xC5, 0xF4, 0x5F, 0xDA, 0xC3};
const fextl::vector<uint8_t> VBLENDPS_256 {0xC4, 0xE3, 0x75, 0x0C, 0xC2, 0x5A, 0xC3};
const fextl::vector<uint8_t> PARTIAL_REG_BFI_CHAIN {0x88, 0xC8, 0x88, 0xD4, 0x66, 0x89, 0xF0, 0xC3};
const fextl::vector<uint8_t> PARTIAL_REG_BFI_MERGE {0x88, 0xC8, 0x88, 0xD4, 0xC3};

const fextl::vector<uint8_t> FAULT_AFTER_VEC_OP {0xC5, 0xF0, 0x58, 0xC2, 0xC4, 0xE3, 0x79, 0x21, 0x06, 0x10, 0xC3};
const fextl::vector<uint8_t> FAULT_VMOVLPD_CHAIN {0xC5, 0xF1, 0x12, 0x07, 0xC3};
const fextl::vector<uint8_t> FAULT_VFMADD213PS_MEM {0xC4, 0xE2, 0x71, 0xA8, 0x07, 0xC3};
const fextl::vector<uint8_t> FAULT_PINSRD_MEM {0x66, 0x0F, 0x3A, 0x22, 0x07, 0x02, 0xC3};
const fextl::vector<uint8_t> FAULT_GPR_BFI_MEM {0x8A, 0x07, 0xC3};
const fextl::vector<uint8_t> FAULT_GPR_BFI_THEN_LOAD {0x88, 0xC8, 0x88, 0xD4, 0x48, 0x03, 0x06, 0xC3};
} // namespace

TEST_CASE("RATiedCoalescing: vpblendvb/vblendvps/vblendvpd aliasing and mem forms", "[RATiedCoalescing]") {
  const auto RunSuite = [](bool EnableSVE256) {
    CoalesceExecEnv Env(EnableSVE256);

    // Codegen checks run unconditionally on all hosts (AdvSIMD and SVE256).
    CHECK(Env.CompileAndCountInsns(VPBLENDVB_128_DISTINCT) <= 12);
    CHECK(Env.CompileAndCountInsns(VPBLENDVB_256_DISTINCT) <= 20);

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    MachineState In {};
    In.YMM[0] = {0x1112'1314'1516'1718ULL, 0x191A'1B1C'1D1E'1F20ULL, 0xA1A2'A3A4'A5A6'A7A8ULL, 0xA9AA'ABAC'ADAE'AFB0ULL};
    In.YMM[1] = {0x2122'2324'2526'2728ULL, 0x292A'2B2C'2D2E'2F30ULL, 0xB1B2'B3B4'B5B6'B7B8ULL, 0xB9BA'BBBC'BDBE'BFC0ULL};
    In.YMM[2] = {0x807F'8100'FF01'807FULL, 0x0080'7F80'01FF'8000ULL, 0x8000'FF01'0080'7F80ULL, 0xFF7F'8001'8000'00FFULL};
    In.YMM[3] = {0x00FF'807F'0180'7F00ULL, 0x8001'0080'FF7F'0080ULL, 0x7F80'00FF'8001'0080ULL, 0x0080'FF00'7F80'8001ULL};
    In.RDI = reinterpret_cast<uint64_t>(Env.DataPage());
    std::memcpy(Env.DataPage(), In.YMM[3].data(), 32);

    // 128-bit vpblendvb (distinct + dst==src1 + dst==src2 + dst==mask + mem)
    {
      const auto Out = Env.Execute(VPBLENDVB_128_DISTINCT, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[1], In.YMM[2], In.YMM[3], 16));
      CHECK(Out.YMM[1] == In.YMM[1]);
      CHECK(Out.YMM[2] == In.YMM[2]);
      CHECK(Out.YMM[3] == In.YMM[3]);
    }
    {
      const auto Out = Env.Execute(VPBLENDVB_128_DST_SRC1, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[0], In.YMM[1], In.YMM[2], 16));
    }
    {
      const auto Out = Env.Execute(VPBLENDVB_128_DST_SRC2, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[1], In.YMM[0], In.YMM[2], 16));
    }
    {
      const auto Out = Env.Execute(VPBLENDVB_128_DST_MASK, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[1], In.YMM[2], In.YMM[0], 16));
    }
    {
      const auto Out = Env.Execute(VPBLENDVB_128_MEM, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[1], In.YMM[3], In.YMM[2], 16));
    }

    // 128-bit vblendvps / vblendvpd
    {
      const auto Out = Env.Execute(VBLENDVPS_128_DISTINCT, In);
      CHECK(Out.YMM[0] == RefBlendU32(In.YMM[1], In.YMM[2], In.YMM[3], 4));
    }
    {
      const auto Out = Env.Execute(VBLENDVPS_128_DST_SRC2, In);
      CHECK(Out.YMM[0] == RefBlendU32(In.YMM[1], In.YMM[0], In.YMM[2], 4));
    }
    {
      const auto Out = Env.Execute(VBLENDVPD_128_DST_MASK, In);
      CHECK(Out.YMM[0] == RefBlendU64(In.YMM[1], In.YMM[2], In.YMM[0], 2));
    }

    // 256-bit vpblendvb / vblendvps / vblendvpd
    {
      const auto Out = Env.Execute(VPBLENDVB_256_DISTINCT, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[1], In.YMM[2], In.YMM[3], 32));
    }
    {
      const auto Out = Env.Execute(VPBLENDVB_256_DST_SRC1, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[0], In.YMM[1], In.YMM[2], 32));
    }
    {
      const auto Out = Env.Execute(VPBLENDVB_256_DST_SRC2, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[1], In.YMM[0], In.YMM[2], 32));
    }
    {
      const auto Out = Env.Execute(VPBLENDVB_256_DST_MASK, In);
      CHECK(Out.YMM[0] == RefBlendBytes(In.YMM[1], In.YMM[2], In.YMM[0], 32));
    }
    {
      const auto Out = Env.Execute(VBLENDVPS_256_DISTINCT, In);
      CHECK(Out.YMM[0] == RefBlendU32(In.YMM[1], In.YMM[2], In.YMM[3], 8));
    }
    {
      const auto Out = Env.Execute(VBLENDVPD_256_DST_SRC2, In);
      CHECK(Out.YMM[0] == RefBlendU64(In.YMM[1], In.YMM[0], In.YMM[2], 4));
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

TEST_CASE("RATiedCoalescing: FMA 213/231/132/addsub/subadd reg, mem, and self-aliasing", "[RATiedCoalescing]") {
  const auto RunSuite = [](bool EnableSVE256) {
    CoalesceExecEnv Env(EnableSVE256);

    CHECK(Env.CompileAndCountInsns(VFMADD213PS_128_MEM) <= 10);
    CHECK(Env.CompileAndCountInsns(VFMADDSUB132PS_128_REG) <= 12);

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    const std::array<float, 8> A {1.5f, -2.25f, 3.75f, -4.5f, 5.125f, -6.25f, 7.5f, -8.75f};
    const std::array<float, 8> B {2.0f, 3.0f, -1.5f, 0.5f, -2.5f, 4.0f, -0.25f, 1.25f};
    const std::array<float, 8> C {-0.75f, 1.25f, 2.5f, -3.5f, 0.5f, -1.75f, 4.25f, 2.0f};
    const std::array<float, 8> M {4.25f, -5.5f, 0.125f, 6.75f, -3.25f, 2.5f, -1.5f, 8.0f};

    MachineState In {};
    In.YMM[0] = PackLanes(A);
    In.YMM[1] = PackLanes(B);
    In.YMM[2] = PackLanes(C);
    In.RDI = reinterpret_cast<uint64_t>(Env.DataPage());
    std::memcpy(Env.DataPage(), M.data(), sizeof(M));

    auto CheckF32 = [](const Vec256& Got, const std::array<float, 8>& Expected, size_t Lanes) {
      const auto GotF = UnpackLanes<float, 8>(Got);
      for (size_t i = 0; i < Lanes; ++i) {
        CHECK(std::bit_cast<uint32_t>(GotF[i]) == std::bit_cast<uint32_t>(Expected[i]));
      }
      for (size_t i = Lanes; i < 8; ++i) {
        CHECK(std::bit_cast<uint32_t>(GotF[i]) == 0U);
      }
    };

    auto Compute = [](const std::array<float, 8>& X, const std::array<float, 8>& Y, const std::array<float, 8>& Z, int Mode) {
      std::array<float, 8> Out {};
      for (size_t i = 0; i < 8; ++i) {
        if (Mode == 0) {
          Out[i] = std::fmaf(X[i], Y[i], Z[i]);
        } else if (Mode == 1) {
          Out[i] = std::fmaf(X[i], Y[i], -Z[i]);
        } else if (Mode == 2) {
          // fmaddsub: even lanes subtract, odd lanes add
          Out[i] = std::fmaf(X[i], Y[i], (i & 1) ? Z[i] : -Z[i]);
        } else {
          // fmsubadd: even lanes add, odd lanes subtract
          Out[i] = std::fmaf(X[i], Y[i], (i & 1) ? -Z[i] : Z[i]);
        }
      }
      return Out;
    };

    // 128-bit variants
    CheckF32(Env.Execute(VFMADD213PS_128_REG, In).YMM[0], Compute(B, A, C, 0), 4);
    CheckF32(Env.Execute(VFMADD231PS_128_REG, In).YMM[0], Compute(B, C, A, 0), 4);
    CheckF32(Env.Execute(VFMADD132PS_128_REG, In).YMM[0], Compute(A, C, B, 0), 4);
    CheckF32(Env.Execute(VFMSUB132PS_128_REG, In).YMM[0], Compute(A, C, B, 1), 4);
    CheckF32(Env.Execute(VFMADDSUB213PS_128_REG, In).YMM[0], Compute(B, A, C, 2), 4);
    CheckF32(Env.Execute(VFMSUBADD213PS_128_REG, In).YMM[0], Compute(B, A, C, 3), 4);
    CheckF32(Env.Execute(VFMADDSUB132PS_128_REG, In).YMM[0], Compute(A, C, B, 2), 4);
    CheckF32(Env.Execute(VFMADD213PS_128_MEM, In).YMM[0], Compute(B, A, M, 0), 4);
    CheckF32(Env.Execute(VFMADD231PS_128_MEM, In).YMM[0], Compute(B, M, A, 0), 4);
    CheckF32(Env.Execute(VFMADD132PS_128_MEM, In).YMM[0], Compute(A, M, B, 0), 4);
    CheckF32(Env.Execute(VFMADD132PS_128_SELF, In).YMM[0], Compute(A, A, A, 0), 4);

    // 256-bit variants
    CheckF32(Env.Execute(VFMADD213PS_256_REG, In).YMM[0], Compute(B, A, C, 0), 8);
    CheckF32(Env.Execute(VFMADD231PS_256_MEM, In).YMM[0], Compute(B, M, A, 0), 8);
    CheckF32(Env.Execute(VFMADD132PS_256_REG, In).YMM[0], Compute(A, C, B, 0), 8);
    CheckF32(Env.Execute(VFMADDSUB213PS_256_REG, In).YMM[0], Compute(B, A, C, 2), 8);
    CheckF32(Env.Execute(VFMSUBADD213PS_256_REG, In).YMM[0], Compute(B, A, C, 3), 8);
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

TEST_CASE("RATiedCoalescing: vcvtps2ph 128-bit and 256-bit reg, alias, and mem forms", "[RATiedCoalescing]") {
  const auto RunSuite = [](bool EnableSVE256) {
    CoalesceExecEnv Env(EnableSVE256);

    // Non-SVE256 emits a 2-insn AvxHighDirtyMask guard (ldrh+tbnz) instead of a 1-insn unconditional stp xzr, xzr.
    CHECK(Env.CompileAndCountInsns(VCVTPS2PH_128_DISTINCT) <= (EnableSVE256 ? 10U : 11U));
    CHECK(Env.CompileAndCountInsns(VCVTPS2PH_256_DISTINCT) <= 14);

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    // Exact binary16 encodings for RNE (imm=0):
    // 0.0f -> 0x0000, -0.0f -> 0x8000, 1.0f -> 0x3C00, -2.5f -> 0xC100,
    // 65504.0f -> 0x7BFF, 100000.0f (overflow) -> 0x7C00 (+Inf), 0.5f -> 0x3800, -0.25f -> 0xB400
    const std::array<float, 8> Vals {0.0f, -0.0f, 1.0f, -2.5f, 65504.0f, 100000.0f, 0.5f, -0.25f};
    const std::array<uint16_t, 8> Expected {0x0000U, 0x8000U, 0x3C00U, 0xC100U, 0x7BFFU, 0x7C00U, 0x3800U, 0xB400U};

    MachineState In {};
    In.YMM[0] = PackLanes(Vals);
    In.YMM[1] = PackLanes(Vals);
    In.RDI = reinterpret_cast<uint64_t>(Env.DataPage());

    auto CheckHalf = [](const Vec256& Got, const std::array<uint16_t, 8>& Exp, size_t Count) {
      const auto GotH = UnpackLanes<uint16_t, 16>(Got);
      for (size_t i = 0; i < Count; ++i) {
        CHECK(GotH[i] == Exp[i]);
      }
      for (size_t i = Count; i < 16; ++i) {
        CHECK(GotH[i] == 0U);
      }
    };

    CheckHalf(Env.Execute(VCVTPS2PH_128_DISTINCT, In).YMM[0], Expected, 4);
    CheckHalf(Env.Execute(VCVTPS2PH_128_ALIAS, In).YMM[0], Expected, 4);
    CheckHalf(Env.Execute(VCVTPS2PH_256_DISTINCT, In).YMM[0], Expected, 8);
    CheckHalf(Env.Execute(VCVTPS2PH_256_ALIAS, In).YMM[0], Expected, 8);

    std::memset(Env.DataPage(), 0xAA, 32);
    Env.Execute(VCVTPS2PH_128_MEM, In);
    std::array<uint16_t, 8> MemOut {};
    std::memcpy(MemOut.data(), Env.DataPage(), 8);
    for (size_t i = 0; i < 4; ++i) {
      CHECK(MemOut[i] == Expected[i]);
    }

    std::memset(Env.DataPage(), 0xAA, 32);
    Env.Execute(VCVTPS2PH_256_MEM, In);
    std::memcpy(MemOut.data(), Env.DataPage(), 16);
    for (size_t i = 0; i < 8; ++i) {
      CHECK(MemOut[i] == Expected[i]);
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

TEST_CASE("RATiedCoalescing: pinsr/insertps/vmovlpd/vinsertf128/vminmax/bfi chains", "[RATiedCoalescing]") {
  const auto RunSuite = [](bool EnableSVE256) {
    CoalesceExecEnv Env(EnableSVE256);

    if (EnableSVE256) {
      CHECK(Env.CompileAndCountInsns(VMINMAX_256) <= 10);
      CHECK(Env.CompileAndCountInsns(VBLENDPS_256) <= 10);
    }

    if (EnableSVE256 && !CanExecuteSVE256()) {
      return;
    }

    // 1. pinsrb/pinsrw/pinsrd/pinsrq chain
    {
      MachineState In {};
      In.RAX = 0xDEAD'BEEF'1234'5678ULL;
      In.RCX = 0xCAFE'BABE'9ABC'DEF0ULL;
      In.RDX = 0x1122'3344'5566'7788ULL;
      In.RSI = 0x0123'4567'89AB'CDEFULL;
      In.YMM[0] = {0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL, 0x9999'8888'7777'6666ULL, 0x5555'4444'3333'2222ULL};
      In.YMM[1] = {0x1020'3040'5060'7080ULL, 0x90A0'B0C0'D0E0'F000ULL, 0x1234'5678'9ABC'DEF0ULL, 0xFEDC'BA98'7654'3210ULL};

      const auto Out1 = Env.Execute(PINSR_CHAIN, In);
      // pinsrb xmm0, eax, 3 -> byte 3 = 0x78
      // pinsrw xmm0, ecx, 5 -> word 5 (bytes 10..11) overwritten later by pinsrq lane 1
      // pinsrd xmm0, edx, 2 -> dword 2 overwritten later by pinsrq lane 1
      // pinsrq xmm0, rsi, 1 -> qword 1 = RSI
      const uint64_t ExpLo1 = (In.YMM[0][0] & ~(0xFFULL << 24)) | (0x78ULL << 24);
      CHECK(Out1.YMM[0][0] == ExpLo1);
      CHECK(Out1.YMM[0][1] == In.RSI);

      const auto Out2 = Env.Execute(VPINSR_DISTINCT_CHAIN, In);
      // vpinsrb xmm0, xmm1, eax, 1 -> byte 1 = 0x78
      // vpinsrw xmm0, xmm0, ecx, 2 -> word 2 (bytes 4..5) = 0xDEF0
      // vpinsrq xmm0, xmm0, rsi, 1 -> qword 1 = RSI, upper 128 zeroed
      uint64_t ExpLo2 = (In.YMM[1][0] & ~(0xFFULL << 8)) | (0x78ULL << 8);
      ExpLo2 = (ExpLo2 & ~(0xFFFFULL << 32)) | (0xDEF0ULL << 32);
      CHECK(Out2.YMM[0][0] == ExpLo2);
      CHECK(Out2.YMM[0][1] == In.RSI);
      CHECK(Out2.YMM[0][2] == 0ULL);
      CHECK(Out2.YMM[0][3] == 0ULL);
    }

    // 2. insertps chain (reg + mem + zero-mask)
    {
      MachineState In {};
      In.YMM[1] = PackLanes<uint32_t, 4>({0x1111'1111U, 0x2222'2222U, 0x3333'3333U, 0x4444'4444U});
      In.YMM[2] = PackLanes<uint32_t, 4>({0xAAAA'AAAAU, 0xBBBB'BBBBU, 0xCCCC'CCCCU, 0xDDDD'DDDDU});
      In.YMM[3] = PackLanes<uint32_t, 4>({0x9999'9999U, 0x8888'8888U, 0x7777'7777U, 0x6666'6666U});
      const uint32_t MemVal = 0x5555'5555U;
      std::memcpy(Env.DataPage(), &MemVal, sizeof(MemVal));
      In.RDI = reinterpret_cast<uint64_t>(Env.DataPage());

      // vinsertps xmm0, xmm1, xmm2, 0x90 -> src lane 2 (0xCCCC...) into dst lane 1
      // vinsertps xmm0, xmm0, [rdi], 0x20 -> mem (0x5555...) into dst lane 2
      // vinsertps xmm0, xmm0, xmm3, 0x34 -> src lane 0 (0x9999...) into dst lane 3, zero mask bit 2 (lane 2 -> 0)
      const auto Out = Env.Execute(INSERTPS_CHAIN, In);
      const auto Lanes = UnpackLanes<uint32_t, 4>(Out.YMM[0]);
      CHECK(Lanes[0] == 0x1111'1111U);
      CHECK(Lanes[1] == 0xCCCC'CCCCU);
      CHECK(Lanes[2] == 0x0000'0000U);
      CHECK(Lanes[3] == 0x9999'9999U);
    }

    // 3. vmovlhps / vmovhlps / vmovlpd / vmovhpd (64-bit VInsElement zip1/zip2/ins)
    {
      MachineState In {};
      In.YMM[1] = {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0, 0};
      In.YMM[2] = {0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0000ULL, 0, 0};
      const std::array<uint64_t, 2> Mem64 {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL};
      std::memcpy(Env.DataPage(), Mem64.data(), sizeof(Mem64));
      In.RDI = reinterpret_cast<uint64_t>(Env.DataPage());

      const auto Out = Env.Execute(VMOVLPD_HPD_LHPS_HLPS, In);
      // vmovlhps xmm0, xmm1, xmm2 -> {xmm1[0], xmm2[0]}
      CHECK(Out.YMM[0][0] == In.YMM[1][0]);
      CHECK(Out.YMM[0][1] == In.YMM[2][0]);
      // vmovhlps xmm3, xmm1, xmm2 -> {xmm2[1], xmm1[1]}
      CHECK(Out.YMM[3][0] == In.YMM[2][1]);
      CHECK(Out.YMM[3][1] == In.YMM[1][1]);
      // vmovlpd xmm4, xmm1, [rdi] -> {Mem64[0], xmm1[1]}
      CHECK(Out.YMM[4][0] == Mem64[0]);
      CHECK(Out.YMM[4][1] == In.YMM[1][1]);
      // vmovhpd xmm5, xmm2, [rdi+8] -> {xmm2[0], Mem64[1]}
      CHECK(Out.YMM[5][0] == In.YMM[2][0]);
      CHECK(Out.YMM[5][1] == Mem64[1]);
    }

    // 4. 256-bit vinsertf128 aliasing (including dst==src2 with imm=0 and imm=1)
    {
      MachineState In {};
      In.YMM[1] = {0x10, 0x11, 0x12, 0x13};
      In.YMM[2] = {0x20, 0x21, 0x22, 0x23};
      In.YMM[3] = {0x30, 0x31, 0x32, 0x33};
      In.YMM[4] = {0x40, 0x41, 0x42, 0x43};
      In.YMM[5] = {0x50, 0x51, 0x52, 0x53};

      const auto Out = Env.Execute(VINSERTF128_256_ALIAS, In);
      // ymm0 = vinsertf128(ymm1, xmm2, 1) -> {0x10, 0x11, 0x20, 0x21}
      CHECK(Out.YMM[0] == Vec256 {0x10, 0x11, 0x20, 0x21});
      // ymm3 = vinsertf128(ymm3, xmm2, 0) -> {0x20, 0x21, 0x32, 0x33}
      CHECK(Out.YMM[3] == Vec256 {0x20, 0x21, 0x32, 0x33});
      // ymm4 = vinsertf128(ymm1, xmm4, 0) -> {0x40, 0x41, 0x12, 0x13}
      CHECK(Out.YMM[4] == Vec256 {0x40, 0x41, 0x12, 0x13});
      // ymm5 = vinsertf128(ymm1, xmm5, 1) -> {0x10, 0x11, 0x50, 0x51}
      CHECK(Out.YMM[5] == Vec256 {0x10, 0x11, 0x50, 0x51});
    }

    // 5. 256-bit vminps/vmaxps (x86 NaN and +/-0.0 second-operand semantics!) & vblendps
    {
      const uint32_t QNaN1 = 0x7FC0'0001U;
      const uint32_t QNaN2 = 0x7FC0'0002U;
      const std::array<uint32_t, 8> Src1 {
        std::bit_cast<uint32_t>(1.0f),
        std::bit_cast<uint32_t>(5.0f),
        std::bit_cast<uint32_t>(0.0f),
        std::bit_cast<uint32_t>(-0.0f),
        QNaN1,
        std::bit_cast<uint32_t>(2.0f),
        QNaN1,
        std::bit_cast<uint32_t>(-3.0f),
      };
      const std::array<uint32_t, 8> Src2 {
        std::bit_cast<uint32_t>(2.0f),
        std::bit_cast<uint32_t>(3.0f),
        std::bit_cast<uint32_t>(-0.0f),
        std::bit_cast<uint32_t>(0.0f),
        std::bit_cast<uint32_t>(4.0f),
        QNaN2,
        QNaN2,
        std::bit_cast<uint32_t>(-1.0f),
      };

      MachineState In {};
      In.YMM[1] = PackLanes(Src1);
      In.YMM[2] = PackLanes(Src2);
      const auto Out = Env.Execute(VMINMAX_256, In);
      const auto GotMin = UnpackLanes<uint32_t, 8>(Out.YMM[0]);
      const auto GotMax = UnpackLanes<uint32_t, 8>(Out.YMM[3]);

      // x86 MINPS: (a < b) ? a : b; MAXPS: (a > b) ? a : b
      for (size_t i = 0; i < 8; ++i) {
        const float A = std::bit_cast<float>(Src1[i]);
        const float B = std::bit_cast<float>(Src2[i]);
        const uint32_t ExpMin = (A < B) ? Src1[i] : Src2[i];
        const uint32_t ExpMax = (A > B) ? Src1[i] : Src2[i];
        CHECK(GotMin[i] == ExpMin);
        CHECK(GotMax[i] == ExpMax);
      }

      const auto BlendOut = Env.Execute(VBLENDPS_256, In);
      const auto GotBlend = UnpackLanes<uint32_t, 8>(BlendOut.YMM[0]);
      for (size_t i = 0; i < 8; ++i) {
        const uint32_t Exp = ((0x5AU >> i) & 1U) ? Src2[i] : Src1[i];
        CHECK(GotBlend[i] == Exp);
      }
    }

    // 6. Partial-register GPR bfi chains
    {
      MachineState In {};
      In.RAX = 0x1122'3344'5566'7788ULL;
      In.RCX = 0xAAULL;
      In.RDX = 0xBBULL;
      In.RSI = 0xCCDDULL;

      const auto Out1 = Env.Execute(PARTIAL_REG_BFI_MERGE, In);
      CHECK(Out1.RAX == 0x1122'3344'5566'BBAAULL);

      const auto Out2 = Env.Execute(PARTIAL_REG_BFI_CHAIN, In);
      CHECK(Out2.RAX == 0x1122'3344'5566'CCDDULL);
    }
  };

  SECTION("AdvSIMD + AVX128") {
    RunSuite(false);
  }
  SECTION("SVE256") {
    RunSuite(true);
  }
}

#if defined(VIXL_SIMULATOR) || (defined(ARCHITECTURE_arm64) && defined(__linux__))
TEST_CASE("RATiedCoalescing: faulting memory loads preserve architectural XMM and GPR state", "[RATiedCoalescing]") {
  CoalesceExecEnv Env(false);

  const Vec128 SentinelXMM0 {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL};
  const uint64_t SentinelRAX = 0xDEAD'BEEF'CAFE'BABEULL;

  // 1. Vector op writes xmm0 BEFORE a subsequent faulting vinsertps [rsi]:
  //    xmm0 must contain the exact vaddps result, and RIP must restore to vinsertps (+4).
  {
    const std::array<float, 4> V1 {1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<float, 4> V2 {10.0f, 20.0f, 30.0f, 40.0f};
    const std::array<float, 4> Sum {11.0f, 22.0f, 33.0f, 44.0f};
    Vec128 ExpSum {};
    std::memcpy(ExpSum.data(), Sum.data(), sizeof(ExpSum));

    MachineState In {};
    In.YMM[0] = {SentinelXMM0[0], SentinelXMM0[1], 0, 0};
    In.YMM[1] = PackLanes(V1);
    In.YMM[2] = PackLanes(V2);
    In.RSI = reinterpret_cast<uint64_t>(Env.GuardPage());

    uint64_t GuestRIP = 0;
    const auto Cap = Env.ExecuteExpectingSegfault(FAULT_AFTER_VEC_OP, In, GuestRIP);
    REQUIRE(Cap.Faulted);
    CHECK(Cap.RestoredRIP == GuestRIP + 4);
    CHECK(Cap.XMM0 == ExpSum);
  }

  // 2. Single faulting two-address tied-chain memory ops must NOT corrupt xmm0.
  for (const auto& Snippet : {FAULT_VMOVLPD_CHAIN, FAULT_VFMADD213PS_MEM, FAULT_PINSRD_MEM}) {
    MachineState In {};
    In.YMM[0] = {SentinelXMM0[0], SentinelXMM0[1], 0, 0};
    In.YMM[1] = {0xAAAA'BBBB'CCCC'DDDDULL, 0x1111'2222'3333'4444ULL, 0, 0};
    In.RDI = reinterpret_cast<uint64_t>(Env.GuardPage());

    uint64_t GuestRIP = 0;
    const auto Cap = Env.ExecuteExpectingSegfault(Snippet, In, GuestRIP);
    REQUIRE(Cap.Faulted);
    CHECK(Cap.RestoredRIP == GuestRIP);
    CHECK(Cap.XMM0 == SentinelXMM0);
  }

  // 3. Partial-register GPR bfi faulting load must NOT corrupt RAX.
  {
    MachineState In {};
    In.RAX = SentinelRAX;
    In.RDI = reinterpret_cast<uint64_t>(Env.GuardPage());

    uint64_t GuestRIP = 0;
    const auto Cap = Env.ExecuteExpectingSegfault(FAULT_GPR_BFI_MEM, In, GuestRIP);
    REQUIRE(Cap.Faulted);
    CHECK(Cap.RestoredRIP == GuestRIP);
    CHECK(Cap.RAX == SentinelRAX);
  }

  // 4. Partial-register GPR bfi chain followed by faulting load must commit bfi result and stop at add.
  {
    MachineState In {};
    In.RAX = SentinelRAX;
    In.RCX = 0x34ULL;
    In.RDX = 0x12ULL;
    In.RSI = reinterpret_cast<uint64_t>(Env.GuardPage());

    uint64_t GuestRIP = 0;
    const auto Cap = Env.ExecuteExpectingSegfault(FAULT_GPR_BFI_THEN_LOAD, In, GuestRIP);
    REQUIRE(Cap.Faulted);
    CHECK(Cap.RestoredRIP == GuestRIP + 4);
    CHECK(Cap.RAX == ((SentinelRAX & ~0xFFFFULL) | 0x1234ULL));
  }
}
#endif
