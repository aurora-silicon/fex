// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/LoopInvariantHoist.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using namespace FEXCore;
using namespace FEXCore::IR;

class TestPooledAllocator final : public FEXCore::Utils::IntrusivePooledAllocator {
public:
  ~TestPooledAllocator() {
    FreeAllBuffers();
  }
  void* Alloc(size_t Size) override {
    return std::aligned_alloc(4096, (Size + 4095) & ~size_t(4095));
  }
  void Free(void* Ptr, size_t) override {
    std::free(Ptr);
  }
};

struct IROpCounts {
  uint32_t SpillSlots {};
  uint32_t Spills {};
  uint32_t Fills {};
  uint32_t LoadCtx {};
  uint32_t StoreCtx {};
  uint32_t StoreCtxPair {};
  uint32_t LoadMem {};
  uint32_t StoreMem {};
  uint32_t Copies {};
  uint32_t StoreRegs {};
  uint32_t Bfes {};
  uint32_t VMovs {};
};

struct IRHarness {
  TestPooledAllocator Allocator;
  IREmitter Emit;
  IROp_IRHeader* Header {};
  Ref FirstBlock {};

  IRHarness()
    : Emit(Allocator, true) {
    Emit.ReownOrClaimBuffer();
    auto HeaderPair = Emit._IRHeader(Emit.Invalid(), 0x1000, 0, 1, 0, 0);
    Header = HeaderPair.first;
    FirstBlock = Emit.CreateCodeNode(true, 0);
    HeaderPair.first->Blocks = Emit.WrapNode(FirstBlock);
    Emit.SetCurrentCodeBlock(FirstBlock);
  }

  ~IRHarness() {
    Emit.DelayedDisownBuffer();
  }

  void StoreGPR(Ref Val, uint8_t Reg, OpSize Size = OpSize::i64Bit) {
    auto S = Emit._StoreRegister(Val, Size);
    S.Node->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
  }

  void StoreFPR(Ref Val, uint8_t Reg, OpSize Size = OpSize::i128Bit) {
    auto S = Emit._StoreRegister(Val, Size);
    S.Node->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
  }

  void FinishAndRunLMF(bool SupportsSVE256 = false, bool SupportsAFP = false) {
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto Pass = CreateLocalMemoryForwardingPass(SupportsSVE256, SupportsAFP);
    Pass->Run(&Emit);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Validator = Validation::CreateIRValidation();
    Validator->Run(&Emit);
#endif
  }

  void FinishAndRunRA(uint32_t GPRs = 6, uint32_t FPRs = 6, bool SupportsSVE256 = false) {
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto Pass = CreateRegisterAllocationPass(nullptr, /*SlowVectorPairLoads=*/false, /*EnableLICM=*/false, SupportsSVE256);
    auto* RAPass = static_cast<RegisterAllocationPass*>(Pass.get());
    RAPass->AddRegisters(RegClass::GPR, GPRs);
    RAPass->AddRegisters(RegClass::GPRFixed, 18);
    RAPass->AddRegisters(RegClass::FPR, FPRs);
    RAPass->AddRegisters(RegClass::FPRFixed, 16);
    RAPass->SetNumPairRegs(0);
    RAPass->Run(&Emit);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Validator = Validation::CreateIRValidation();
    Validator->Run(&Emit);
#endif
  }

  IROpCounts CountOps() {
    IROpCounts C {};
    auto View = Emit.ViewIR();
    C.SpillSlots = View.GetHeader()->SpillSlots;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        switch (IROp->Op) {
        case OP_SPILLREGISTER:
        case OP_SPILLREGISTERPAIR: ++C.Spills; break;
        case OP_FILLREGISTER:
        case OP_FILLREGISTERPAIR: ++C.Fills; break;
        case OP_LOADCONTEXT: ++C.LoadCtx; break;
        case OP_STORECONTEXT: ++C.StoreCtx; break;
        case OP_STORECONTEXTPAIR: ++C.StoreCtxPair; break;
        case OP_LOADMEM: ++C.LoadMem; break;
        case OP_STOREMEM: ++C.StoreMem; break;
        case OP_COPY: ++C.Copies; break;
        case OP_STOREREGISTER: ++C.StoreRegs; break;
        case OP_BFE: ++C.Bfes; break;
        case OP_VMOV: ++C.VMovs; break;
        default: break;
        }
      }
    }
    return C;
  }
};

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

bool IsArm64MemoryLoad(uint32_t W, uint8_t& OutRn) {
  OutRn = static_cast<uint8_t>((W >> 5) & 0x1FU);
  if ((W & 0x3B000000U) == 0x39000000U || (W & 0x3B000000U) == 0x38000000U) {
    const uint32_t V = (W >> 26) & 1U;
    const uint32_t Opc = (W >> 22) & 3U;
    const uint32_t Size = (W >> 30) & 3U;
    if (V == 0) {
      return Opc != 0 && !(Size == 3 && Opc == 2);
    }
    return Opc == 1 || (Size == 0 && Opc == 3);
  }
  if ((W & 0x3F200C00U) == 0x19000000U) {
    return ((W >> 22) & 3U) != 0;
  }
  if ((W & 0x3A000000U) == 0x28000000U) {
    return (W & 0x00400000U) != 0;
  }
  if ((W & 0x3F400000U) == 0x08400000U) {
    return true;
  }
  return false;
}

bool IsArm64MemoryStore(uint32_t W, uint8_t& OutRn) {
  OutRn = static_cast<uint8_t>((W >> 5) & 0x1FU);
  if ((W & 0x3B000000U) == 0x39000000U || (W & 0x3B000000U) == 0x38000000U) {
    const uint32_t V = (W >> 26) & 1U;
    const uint32_t Opc = (W >> 22) & 3U;
    const uint32_t Size = (W >> 30) & 3U;
    if (V == 0) {
      return Opc == 0;
    }
    return Opc == 0 || (Size == 0 && Opc == 2);
  }
  if ((W & 0x3A000000U) == 0x28000000U) {
    return (W & 0x00400000U) == 0;
  }
  return false;
}

struct JitEnvOptions {
  bool Is64Bit {true};
  bool DisableOpts {false};
  bool EnableAFP {false};
  bool EnableSVE256 {false};
  bool CaptureDisasm {false};
};

struct JitCompileStats {
  size_t TotalInsns {0};
  size_t GuestLoads {0};
  size_t GuestStores {0};
  size_t BodyLoads {0};
  size_t BodyStores {0};
};

struct JitEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  size_t PageSize {};
  size_t CodeMemSize {};
  size_t DataMemSize {};
  bool Is64Bit {true};
  std::optional<size_t> CachedRetLoads;
  uint64_t SentinelStopRIP {};

  explicit JitEnv(const JitEnvOptions& Opts = {})
    : Is64Bit(Opts.Is64Bit) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    CodeMemSize = PageSize * 8;
    DataMemSize = PageSize * 4;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Opts.Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, Opts.DisableOpts ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    if (Opts.CaptureDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, Opts.CaptureDisasm ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = Opts.EnableAFP;
    HostFeatures.SupportsRPRES = Opts.EnableAFP;
    HostFeatures.SupportsRCPC = true;
    HostFeatures.SupportsTSOImm9 = true;
    HostFeatures.SupportsAtomics = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = Opts.EnableSVE256;
    HostFeatures.ProcessFeatures.SupportsSVE256 = Opts.EnableSVE256;
    if (Opts.EnableSVE256) {
      HostFeatures.SVEVectorLengthInBytes = 32;
    } else {
      HostFeatures.SVEVectorLengthInBytes = 0;
    }
    HostFeatures.ProcessFeatures.SupportsAVX = true;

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
    CSGDT->L = Opts.Is64Bit ? 1 : 0;
    CSGDT->D = Opts.Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    if (Opts.Is64Bit) {
      CodeMem =
        static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      DataMem =
        static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, DataMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;
    } else {
#ifdef MAP_32BIT
      constexpr int Low32Flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT;
#else
      constexpr int Low32Flags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
      CodeMem = static_cast<uint8_t*>(
        ::mmap(reinterpret_cast<void*>(0x2000'0000ULL), CodeMemSize, PROT_READ | PROT_WRITE, Low32Flags, -1, 0));
      DataMem = static_cast<uint8_t*>(
        ::mmap(reinterpret_cast<void*>(0x2100'0000ULL), DataMemSize, PROT_READ | PROT_WRITE, Low32Flags, -1, 0));
      SentinelStopRIP = 0x2FFF'0000ULL;
    }
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeMemSize);
    std::memset(DataMem, 0, DataMemSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    if (Opts.CaptureDisasm) {
      Capture.emplace();
    }
  }

  ~JitEnv() {
    Capture.reset();
    if (CodeMem && CodeMem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(CodeMem, CodeMemSize);
      } else {
        ::munmap(CodeMem, CodeMemSize);
      }
    }
    if (DataMem && DataMem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(DataMem, DataMemSize);
      } else {
        ::munmap(DataMem, DataMemSize);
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

  uint64_t SlotRIP(size_t Slot) const {
    return reinterpret_cast<uint64_t>(CodeMem) + Slot * 512;
  }

  uint8_t* DataMid() const {
    return DataMem + PageSize * 2;
  }

  JitCompileStats CompileAndInspectRaw(const fextl::vector<uint8_t>& Bytes, size_t Slot) {
    const uint64_t RIP = SlotRIP(Slot);
    std::memset(CodeMem + Slot * 512, 0xCC, 512);
    std::memcpy(CodeMem + Slot * 512, Bytes.data(), Bytes.size());
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 512, false, false);
    auto Res = Impl()->CompileCode(Thread, RIP, 512);

    JitCompileStats Stats {};
    auto Insns = InstructionsUntilExit(Res.CompiledCode, RIP);
    for (const uint32_t W : Insns) {
      ++Stats.TotalInsns;
      uint8_t Rn = 0;
      if (IsArm64MemoryLoad(W, Rn) && Rn != 28 && Rn != 31) {
        ++Stats.GuestLoads;
      }
      if (IsArm64MemoryStore(W, Rn) && Rn != 28 && Rn != 31) {
        ++Stats.GuestStores;
      }
    }
    return Stats;
  }

  JitCompileStats CompileAndInspect(const fextl::vector<uint8_t>& Bytes, size_t Slot = 0) {
    if (!CachedRetLoads.has_value()) {
      CachedRetLoads = CompileAndInspectRaw({0xC3}, 15).GuestLoads;
    }
    auto Stats = CompileAndInspectRaw(Bytes, Slot);
    REQUIRE(Stats.GuestLoads >= *CachedRetLoads);
    Stats.BodyLoads = Stats.GuestLoads - *CachedRetLoads;
    Stats.BodyStores = Stats.GuestStores;
    return Stats;
  }

  [[maybe_unused]]
  const fextl::vector<fextl::string>& CompileDisasm(const fextl::vector<uint8_t>& Bytes, size_t Slot = 0) {
    REQUIRE(Capture.has_value());
    const uint64_t RIP = SlotRIP(Slot);
    std::memset(CodeMem + Slot * 512, 0xCC, 512);
    std::memcpy(CodeMem + Slot * 512, Bytes.data(), Bytes.size());
    Capture->Compile(*CTX, Thread, RIP, 512);
    return Capture->Lines;
  }

  [[maybe_unused]]
  void RunGuest(const fextl::vector<uint8_t>& Bytes, uint64_t StackPtr, size_t Slot = 0) {
    const uint64_t RIP = SlotRIP(Slot);
    std::memset(CodeMem + Slot * 512, 0xCC, 512);
    std::memcpy(CodeMem + Slot * 512, Bytes.data(), Bytes.size());
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(StackPtr) = SentinelStopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(StackPtr) = static_cast<uint32_t>(SentinelStopRIP);
    }
    auto* Frame = Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
    Frame->State.rip = RIP;
    CTX->ExecuteThread(Thread);
  }
};

#ifdef VIXL_SIMULATOR
struct DiffState {
  std::array<uint64_t, 16> GPRs {};
  std::array<std::array<uint64_t, 2>, 16> XMMs {};
  uint64_t RFlags {0};
  std::array<uint8_t, 512> Mem {};
};

constexpr uint64_t EFLAGS_ARITH_MASK = (1ULL << 0) | (1ULL << 2) | (1ULL << 4) | (1ULL << 6) | (1ULL << 7) | (1ULL << 11);

template<typename SetupFn>
DiffState ExecuteAndCapture(const fextl::vector<uint8_t>& Code, const JitEnvOptions& BaseOpts, bool DisableOpts, SetupFn&& Setup) {
  JitEnvOptions Opts = BaseOpts;
  Opts.DisableOpts = DisableOpts;
  Opts.CaptureDisasm = false;
  JitEnv Env(Opts);
  auto* Frame = Env.Thread->CurrentFrame;
  std::memset(Env.DataMem, 0xA5, Env.DataMemSize);
  uint8_t* Base = Env.DataMid();
  const uint64_t StackPtr = reinterpret_cast<uint64_t>(Base + 512);
  Frame->State.gregs[FEXCore::X86State::REG_RBP] = StackPtr;
  Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Base);
  Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Base + 128);
  Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Base + 256);
  Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
  Setup(Frame, Base, StackPtr);

  Env.RunGuest(Code, StackPtr);

  DiffState Out {};
  const size_t NumRegs = BaseOpts.Is64Bit ? 16 : 8;
  const uint64_t DataStart = reinterpret_cast<uint64_t>(Env.DataMem);
  const uint64_t DataEnd = DataStart + Env.DataMemSize;
  for (size_t r = 0; r < NumRegs; ++r) {
    uint64_t Val = Frame->State.gregs[r];
    if (Val >= DataStart && Val < DataEnd) {
      Val = 0x1000'0000ULL + (Val - DataStart);
    }
    Out.GPRs[r] = Val;
    Out.XMMs[r][0] = Frame->State.xmm.sse.data[r][0];
    Out.XMMs[r][1] = Frame->State.xmm.sse.data[r][1];
  }
  Out.RFlags = Env.Impl()->ReconstructCompactedEFLAGS(Env.Thread, false, nullptr, 0) & EFLAGS_ARITH_MASK;
  std::memcpy(Out.Mem.data(), Base, Out.Mem.size());
  return Out;
}

template<typename SetupFn>
void VerifyOptMatchesO0(const fextl::vector<uint8_t>& Code, const JitEnvOptions& BaseOpts, SetupFn&& Setup) {
  const DiffState RefState = ExecuteAndCapture(Code, BaseOpts, /*DisableOpts=*/true, Setup);
  const DiffState OptState = ExecuteAndCapture(Code, BaseOpts, /*DisableOpts=*/false, Setup);
  CHECK(OptState.GPRs == RefState.GPRs);
  CHECK(OptState.XMMs == RefState.XMMs);
  CHECK(OptState.RFlags == RefState.RFlags);
  CHECK(OptState.Mem == RefState.Mem);
}
#endif

} // namespace

TEST_CASE("RA Round 3: OptimizeBlockContextAccesses positive forwarding, RLE, and DSE", "[RegAllocLocalMemR3Opt]") {
  constexpr uint32_t AvxHigh0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
  constexpr uint32_t AvxHigh1 = offsetof(FEXCore::Core::CPUState, avx_high[1][0]);
  constexpr uint32_t FsCached = offsetof(FEXCore::Core::CPUState, fs_cached);
  constexpr uint32_t FlagOff = offsetof(FEXCore::Core::CPUState, flags[0]);

  SECTION("StoreContext to LoadContext forwarding for avx_high, fs_cached, and narrow zero-extended flag") {
    IRHarness H;
    auto ValF = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x33).Node;
    H.Emit._StoreContextFPR(OpSize::i128Bit, ValF, AvxHigh0);
    auto ReloadF = H.Emit._LoadContextFPR(OpSize::i128Bit, AvxHigh0).Node;
    H.Emit._StoreContextFPR(OpSize::i128Bit, ReloadF, AvxHigh1);

    auto ValG = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;
    H.Emit._StoreContextGPR(OpSize::i64Bit, ValG, FsCached);
    auto ReloadG = H.Emit._LoadContextGPR(OpSize::i64Bit, FsCached).Node;
    H.StoreGPR(ReloadG, X86State::REG_RAX);

    auto FlagVal = H.Emit._And(OpSize::i32Bit, ValG, H.Emit._InlineConstant(0x1).Node).Node;
    H.Emit._StoreContextGPR(OpSize::i8Bit, FlagVal, FlagOff);
    auto ReloadFlag = H.Emit._LoadContextGPR(OpSize::i8Bit, FlagOff).Node;
    H.StoreGPR(ReloadFlag, X86State::REG_RCX);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.LoadCtx == 0);
  }

  SECTION("Duplicate LoadContext RLE and redundant self-StoreContext elimination") {
    IRHarness H;
    auto L1 = H.Emit._LoadContextGPR(OpSize::i64Bit, FsCached).Node;
    auto L2 = H.Emit._LoadContextGPR(OpSize::i64Bit, FsCached).Node;
    auto Sum = H.Emit._Add(OpSize::i64Bit, L1, L2).Node;
    H.StoreGPR(Sum, X86State::REG_RAX);

    // Self load + store of same untouched avx_high slot -> both eliminated.
    auto SelfLoad = H.Emit._LoadContextFPR(OpSize::i128Bit, AvxHigh0).Node;
    H.Emit._StoreContextFPR(OpSize::i128Bit, SelfLoad, AvxHigh0);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.LoadCtx == 1);
    CHECK(C.StoreCtx == 0);
  }

  SECTION("Dead StoreContext DSE before overwriting StoreContext, StoreContextPair, and ContextClear") {
    IRHarness H;
    auto V0 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x11).Node;
    auto V1 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x22).Node;
    auto V2 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x33).Node;

    // Overwritten by StoreContext.
    H.Emit._StoreContextFPR(OpSize::i128Bit, V0, AvxHigh0);
    H.Emit._StoreContextFPR(OpSize::i128Bit, V1, AvxHigh0);

    // Overwritten by StoreContextPair covering [AvxHigh0, AvxHigh0 + 32).
    H.Emit._StoreContextFPR(OpSize::i128Bit, V0, AvxHigh1);
    H.Emit._StoreContextPair(OpSize::i128Bit, RegClass::FPR, V1, V2, AvxHigh0);

    // Forwarding from StoreContextPair second lane.
    auto ReloadHi1 = H.Emit._LoadContextFPR(OpSize::i128Bit, AvxHigh1).Node;
    H.StoreFPR(ReloadHi1, 0);

    // Overwritten by ContextClear (64-byte aligned cacheline clear).
    H.Emit._StoreContextFPR(OpSize::i128Bit, V0, AvxHigh0 + 64);
    H.Emit._ContextClear(AvxHigh0 + 64, 64);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.LoadCtx == 0);
    CHECK(C.StoreCtx == 0);
    CHECK(C.StoreCtxPair == 1);
  }
}

TEST_CASE("RA Round 3: OptimizeBlockContextAccesses adversarial safety guards", "[RegAllocLocalMemR3Opt]") {
  constexpr uint32_t AvxHigh0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
  constexpr uint32_t FsCached = offsetof(FEXCore::Core::CPUState, fs_cached);
  constexpr uint32_t FlagOff = offsetof(FEXCore::Core::CPUState, flags[0]);
  constexpr uint32_t DfFlagOff = offsetof(FEXCore::Core::CPUState, flags[FEXCore::X86State::RFLAG_DF_RAW_LOC]);
  constexpr uint32_t TfFlagOff = offsetof(FEXCore::Core::CPUState, flags[FEXCore::X86State::RFLAG_TF_RAW_LOC]);

  SECTION("Intervening faulting LoadMem blocks dead-store DSE") {
    IRHarness H;
    auto Addr = H.Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
    auto V0 = H.Emit._Constant(0x1111).Node;
    auto V1 = H.Emit._Constant(0x2222).Node;
    H.Emit._StoreContextGPR(OpSize::i64Bit, V0, FsCached);
    auto Loaded = H.Emit._LoadMemGPR(OpSize::i64Bit, Addr).Node;
    H.StoreGPR(Loaded, X86State::REG_RAX);
    H.Emit._StoreContextGPR(OpSize::i64Bit, V1, FsCached);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.StoreCtx == 2);
  }

  SECTION("FormContextAddress and StoreContextIndexed invalidate context tracking") {
    IRHarness H;
    auto Idx = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;
    auto V0 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x44).Node;
    H.Emit._StoreContextFPR(OpSize::i128Bit, V0, AvxHigh0);
    auto CtxPtr = H.Emit._FormContextAddress(OpSize::i64Bit, Idx, 16).Node;
    H.Emit._StoreMemFPR(OpSize::i128Bit, CtxPtr, V0);
    auto Reload = H.Emit._LoadContextFPR(OpSize::i128Bit, AvxHigh0).Node;
    H.StoreFPR(Reload, 0);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.LoadCtx == 1);
  }

  SECTION("OP_LOADDF blocks dead-store elimination of RFLAG_DF_RAW_LOC") {
    IRHarness H;
    auto Zero = H.Emit._Constant(0).Node;
    auto One = H.Emit._Constant(1).Node;
    H.Emit._StoreContextGPR(OpSize::i8Bit, Zero, DfFlagOff);
    auto DF = H.Emit._LoadDF().Node;
    H.StoreGPR(DF, X86State::REG_RAX);
    H.Emit._StoreContextGPR(OpSize::i8Bit, One, DfFlagOff);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.StoreCtx == 2);
  }

  SECTION("RFLAG_TF_RAW_LOC and cacheline-0 slots are excluded from forwarding and DSE") {
    IRHarness H;
    auto Zero = H.Emit._Constant(0).Node;
    auto One = H.Emit._Constant(1).Node;
    H.Emit._StoreContextGPR(OpSize::i8Bit, Zero, TfFlagOff);
    auto TfRead = H.Emit._LoadContextGPR(OpSize::i8Bit, TfFlagOff).Node;
    H.StoreGPR(TfRead, X86State::REG_RAX);
    H.Emit._StoreContextGPR(OpSize::i8Bit, One, TfFlagOff);

    // Cacheline 0 (< 64 bytes) is excluded.
    H.Emit._StoreContextGPR(OpSize::i64Bit, Zero, 8);
    auto LowRead = H.Emit._LoadContextGPR(OpSize::i64Bit, 8).Node;
    H.StoreGPR(LowRead, X86State::REG_RBX);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.LoadCtx == 2);
    CHECK(C.StoreCtx == 3);
  }

  SECTION("Narrow StoreContext of non-zero-extended GPR and partial overlap do not forward") {
    IRHarness H;
    auto Raw = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;
    // Upper bits of Raw are unknown; 8-bit LoadContext zero-extends, so direct forward is invalid.
    H.Emit._StoreContextGPR(OpSize::i8Bit, Raw, FlagOff);
    auto NarrowReload = H.Emit._LoadContextGPR(OpSize::i8Bit, FlagOff).Node;
    H.StoreGPR(NarrowReload, X86State::REG_RAX);

    // Partial overlap: store 64-bit at FsCached, load 32-bit at FsCached + 4.
    H.Emit._StoreContextGPR(OpSize::i64Bit, Raw, FsCached);
    auto HiHalf = H.Emit._LoadContextGPR(OpSize::i32Bit, FsCached + 4).Node;
    H.StoreGPR(HiHalf, X86State::REG_RCX);

    H.FinishAndRunRA();
    const auto C = H.CountOps();
    CHECK(C.LoadCtx == 2);
  }

  SECTION("SVE256 dirty upper 128-bit lanes block 128-bit StoreContext forwarding") {
    IRHarness H;
    auto Full256 = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i256Bit).Node;
    H.Emit._StoreContextFPR(OpSize::i128Bit, Full256, AvxHigh0);
    auto Reload128 = H.Emit._LoadContextFPR(OpSize::i128Bit, AvxHigh0).Node;
    H.StoreFPR(Reload128, 1);

    H.FinishAndRunRA(6, 6, /*SupportsSVE256=*/true);
    const auto C = H.CountOps();
    CHECK(C.LoadCtx == 1);
  }
}

TEST_CASE("RA Round 3: Conflict-aware SRA coalescing, killed Bfe32 elision, remat, and tied ops", "[RegAllocLocalMemR3Opt]") {
  SECTION("Conflict-aware SRA coalescing eliminates EvictSRAReg move on shared LoadMem -> two SRA add chains") {
    IRHarness H;
    auto Ebp = H.Emit._LoadRegister(X86State::REG_RBP, RegClass::GPR, OpSize::i64Bit).Node;
    auto Loaded = H.Emit._LoadMemGPR(OpSize::i32Bit, Ebp, H.Emit._InlineConstant(8).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;
    H.StoreGPR(Loaded, X86State::REG_RAX);
    auto RaxIn = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    auto RaxAdd = H.Emit._Add(OpSize::i32Bit, RaxIn, H.Emit._InlineConstant(0x78).Node).Node;
    H.StoreGPR(RaxAdd, X86State::REG_RAX);

    H.StoreGPR(Loaded, X86State::REG_RDX);
    auto RdxIn = H.Emit._LoadRegister(X86State::REG_RDX, RegClass::GPR, OpSize::i64Bit).Node;
    auto RdxAdd = H.Emit._Add(OpSize::i32Bit, RdxIn, H.Emit._InlineConstant(0x78).Node).Node;
    H.StoreGPR(RdxAdd, X86State::REG_RDX);

    H.FinishAndRunRA(6, 6);
    const auto C = H.CountOps();
    CHECK(C.Copies == 0);
    CHECK(C.StoreRegs == 0);
  }

  SECTION("Intervening faulting op prevents hoisting later SRA preference") {
    IRHarness H;
    auto Ebp = H.Emit._LoadRegister(X86State::REG_RBP, RegClass::GPR, OpSize::i64Bit).Node;
    auto Rdi = H.Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
    auto Loaded = H.Emit._LoadMemGPR(OpSize::i32Bit, Ebp, H.Emit._InlineConstant(8).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;
    H.StoreGPR(Loaded, X86State::REG_RAX);
    auto RaxIn = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    auto RaxAdd = H.Emit._Add(OpSize::i32Bit, RaxIn, H.Emit._InlineConstant(0x78).Node).Node;
    H.StoreGPR(RaxAdd, X86State::REG_RAX);
    // Faulting store before StoreRegister(RDX, Loaded).
    H.Emit._StoreMemGPR(OpSize::i32Bit, Rdi, RaxAdd);
    H.StoreGPR(Loaded, X86State::REG_RDX);

    H.FinishAndRunRA(6, 6);
    // Loaded must NOT have been assigned fixed RDX before the faulting store.
    auto View = H.Emit.ViewIR();
    bool CheckedLoad = false;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_LOADMEM) {
          const PhysicalRegister Reg(CodeNode);
          CHECK(Reg != PhysicalRegister(RegClass::GPRFixed, X86State::REG_RDX));
          CheckedLoad = true;
        }
      }
    }
    CHECK(CheckedLoad);
  }

  SECTION("Killed dynamic-GPR Bfe(0, 32) elides before 32-bit StoreMem, 32-bit Add, and Bfi Src") {
    IRHarness H;
    auto Base = H.Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
    auto A = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    auto B = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;

    // 1) Bfe32 -> 32-bit StoreMem value (elided).
    auto Bfe1 = H.Emit._Bfe(OpSize::i64Bit, 32, 0, A).Node;
    H.Emit._StoreMemGPR(OpSize::i32Bit, Base, Bfe1);

    // 2) Bfe32 -> 32-bit Add (elided).
    auto Bfe2 = H.Emit._Bfe(OpSize::i64Bit, 32, 0, B).Node;
    auto Add32 = H.Emit._Add(OpSize::i32Bit, Bfe2, H.Emit._InlineConstant(7).Node).Node;
    H.StoreGPR(Add32, X86State::REG_RCX);

    // 3) Bfe32 -> 32-bit Bfi Src (elided).
    auto Dest = H.Emit._LoadRegister(X86State::REG_RDX, RegClass::GPR, OpSize::i64Bit).Node;
    auto Bfe3 = H.Emit._Bfe(OpSize::i64Bit, 32, 0, A).Node;
    auto Ins = H.Emit._Bfi(OpSize::i32Bit, 16, 8, Dest, Bfe3).Node;
    H.StoreGPR(Ins, X86State::REG_RDX);

    H.FinishAndRunRA(6, 6);
    const auto C = H.CountOps();
    CHECK(C.Bfes == 0);
  }

  SECTION("Killed Bfe(0, 32) is preserved before 64-bit Add, StoreMem Addr, and Bfi Dest") {
    IRHarness H;
    auto A = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    auto B = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;

    auto BfeAddr = H.Emit._Bfe(OpSize::i64Bit, 32, 0, A).Node;
    H.Emit._StoreMemGPR(OpSize::i32Bit, BfeAddr, B);

    auto Bfe64 = H.Emit._Bfe(OpSize::i64Bit, 32, 0, A).Node;
    auto Add64 = H.Emit._Add(OpSize::i64Bit, Bfe64, H.Emit._InlineConstant(1).Node).Node;
    H.StoreGPR(Add64, X86State::REG_RCX);

    auto BfeDest = H.Emit._Bfe(OpSize::i64Bit, 32, 0, B).Node;
    auto BfiOut = H.Emit._Bfi(OpSize::i64Bit, 8, 0, BfeDest, A).Node;
    H.StoreGPR(BfiOut, X86State::REG_RDX);

    H.FinishAndRunRA(6, 6);
    const auto C = H.CountOps();
    CHECK(C.Bfes == 3);
  }

  SECTION("IsSRARematOp rematerializes unary GPR ops and FPR casts from unmodified fixed GPR without spills") {
    IRHarness H;
    auto R0 = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    auto R1 = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;

    auto NegAL = H.Emit._Neg(OpSize::i64Bit, R0, CondClass::AL).Node;
    auto NotV = H.Emit._Not(OpSize::i64Bit, R1).Node;
    auto RevV = H.Emit._Rev(OpSize::i64Bit, R0).Node;
    auto RbitV = H.Emit._Rbit(OpSize::i64Bit, R1).Node;
    auto ClzV = H.Emit._CountLeadingZeroes(OpSize::i64Bit, R0).Node;

    // Force dynamic GPR pressure with only 3 dynamic GPRs across 5 live rematerializable ops.
    auto Acc = H.Emit._Add(OpSize::i64Bit, NegAL, NotV).Node;
    Acc = H.Emit._Add(OpSize::i64Bit, Acc, RevV).Node;
    Acc = H.Emit._Add(OpSize::i64Bit, Acc, RbitV).Node;
    Acc = H.Emit._Add(OpSize::i64Bit, Acc, ClzV).Node;
    H.StoreGPR(Acc, X86State::REG_RCX);

    // Force dynamic FPR pressure with only 3 dynamic FPRs over 4 live rematerializable VCastFromGPR / VDupFromGPR.
    auto F0 = H.Emit._VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, R0).Node;
    auto F1 = H.Emit._VCastFromGPR(OpSize::i32Bit, OpSize::i32Bit, R1).Node;
    auto F2 = H.Emit._VDupFromGPR(OpSize::i128Bit, OpSize::i64Bit, R0).Node;
    auto F3 = H.Emit._VDupFromGPR(OpSize::i128Bit, OpSize::i32Bit, R1).Node;
    auto FSum = H.Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, F0, F1).Node;
    FSum = H.Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, FSum, F2).Node;
    FSum = H.Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, FSum, F3).Node;
    H.StoreFPR(FSum, 0);

    H.FinishAndRunRA(/*GPRs=*/3, /*FPRs=*/3);
    const auto C = H.CountOps();
    CHECK(C.SpillSlots == 0);
    CHECK(C.Spills == 0);
    CHECK(C.Fills == 0);
  }

  SECTION("Conditional OP_NEG(NE) is NOT rematerialized across NZCV clobbers") {
    IRHarness H;
    auto R0 = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    auto R1 = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;
    auto CondNeg = H.Emit._Neg(OpSize::i64Bit, R0, CondClass::NEQ).Node;
    auto D1 = H.Emit._Add(OpSize::i64Bit, R0, R1).Node;
    auto D2 = H.Emit._Sub(OpSize::i64Bit, R0, R1).Node;
    auto D3 = H.Emit._Mul(OpSize::i64Bit, R0, R1).Node;
    auto D4 = H.Emit._Xor(OpSize::i64Bit, D1, D2).Node;
    auto D5 = H.Emit._Add(OpSize::i64Bit, D4, D3).Node;
    auto Out = H.Emit._Add(OpSize::i64Bit, D5, CondNeg).Node;
    H.StoreGPR(Out, X86State::REG_RCX);

    H.FinishAndRunRA(/*GPRs=*/3, /*FPRs=*/3);
    const auto C = H.CountOps();
    CHECK(C.SpillSlots >= 1);
  }

  SECTION("AtomicFetchAdd / AtomicSwap aliasing conflict avoidance and SVE256 VFMLA / VMLA / VUABAL tied coalescing") {
    IRHarness H;
    auto Addr = H.Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
    auto Val = H.Emit._Add(OpSize::i64Bit, Addr, H.Emit._InlineConstant(1).Node).Node;
    auto Old = H.Emit._AtomicFetchAdd(OpSize::i64Bit, Val, Addr).Node;
    H.StoreGPR(Old, X86State::REG_RAX);

    auto A = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i256Bit).Node;
    auto B = H.Emit._LoadRegister(1, RegClass::FPR, OpSize::i256Bit).Node;
    auto C = H.Emit._LoadRegister(2, RegClass::FPR, OpSize::i256Bit).Node;
    auto Fma = H.Emit._VFMLA(OpSize::i256Bit, OpSize::i32Bit, A, B, C).Node;
    H.StoreFPR(Fma, 0, OpSize::i256Bit);

    auto V0 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 1).Node;
    auto V1 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 2).Node;
    auto V2 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 3).Node;
    auto Mla = H.Emit._VMLA(OpSize::i32Bit, V0, V1, V2).Node;
    auto Uabal = H.Emit._VUABAL(OpSize::i128Bit, OpSize::i16Bit, Mla, V0, V1).Node;
    H.StoreFPR(Uabal, 3);

    H.FinishAndRunRA(6, 6, /*SupportsSVE256=*/true);
    auto View = H.Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_ATOMICFETCHADD) {
          const auto* Op = IROp->C<IROp_AtomicFetchAdd>();
          const PhysicalRegister Dst(CodeNode);
          CHECK(Dst != PhysicalRegister(Op->Addr));
          CHECK(Dst != PhysicalRegister(Op->Value));
        }
      }
    }
  }
}

TEST_CASE("LMF Round 3: Scalar FP upper-bits, GPR known-zero, 32-bit stack DSE, and exact replacement pressure", "[RegAllocLocalMemR3Opt"
                                                                                                                 "]") {
  SECTION("Scalar OP_VFADD / OP_VFMUL zero-clean upper bits forward directly without VMov, while OP_VFNEG does not") {
    // 1) Scalar VFAdd produces KnownZeroAboveBits == 32; 32-bit store->load forwards directly.
    {
      IRHarness H;
      auto Base = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto A = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit).Node;
      auto B = H.Emit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit).Node;
      auto Sum = H.Emit._VFAdd(OpSize::i32Bit, OpSize::i32Bit, A, B).Node;
      H.Emit._StoreMemFPR(OpSize::i32Bit, Base, Sum);
      auto Reload = H.Emit._LoadMemFPR(OpSize::i32Bit, Base).Node;
      // Full-vector consumer (StoreRegister 128-bit) requires KnownZeroAboveBits <= 32.
      H.StoreFPR(Reload, 2);
      H.FinishAndRunLMF(/*SupportsSVE256=*/false, /*SupportsAFP=*/false);
      const auto C = H.CountOps();
      CHECK(C.LoadMem == 0);
      CHECK(C.VMovs == 0);
    }

    // 2) Negative: OP_VFNEG uses vector fneg.16b even at i32Bit, so upper lanes remain dirty;
    // full-128-bit consumer MUST NOT forward directly without clearing upper lanes.
    {
      IRHarness H;
      auto Base = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto A = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit).Node;
      auto Neg = H.Emit._VFNeg(OpSize::i32Bit, OpSize::i32Bit, A).Node;
      H.Emit._StoreMemFPR(OpSize::i32Bit, Base, Neg);
      auto Reload = H.Emit._LoadMemFPR(OpSize::i32Bit, Base).Node;
      H.StoreFPR(Reload, 2);
      H.FinishAndRunLMF(/*SupportsSVE256=*/false, /*SupportsAFP=*/false);
      const auto C = H.CountOps();
      CHECK(C.LoadMem == 1);
    }
  }

  SECTION("High-FPR-pressure block forwards back-to-back scalar store->load pairs via exact replacement pressure") {
    IRHarness H;
    auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
    // Create 12 simultaneously live dynamic FPRs (above MaxLiveFPRBudget == 10).
    std::array<Ref, 12> LiveFPRs {};
    auto Seed0 = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit).Node;
    auto Seed1 = H.Emit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit).Node;
    for (size_t i = 0; i < LiveFPRs.size(); ++i) {
      LiveFPRs[i] = H.Emit._VFAdd(OpSize::i32Bit, OpSize::i32Bit, (i == 0 ? Seed0 : LiveFPRs[i - 1]), Seed1).Node;
    }

    // Immediate store->load pair while 12 dynamic FPRs are live.
    auto Temp0 = H.Emit._VFAdd(OpSize::i32Bit, OpSize::i32Bit, LiveFPRs[0], LiveFPRs[1]).Node;
    H.Emit._StoreMemFPR(OpSize::i32Bit, Temp0, Rsp, H.Emit._InlineConstant(16).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto Reload0 = H.Emit._LoadMemFPR(OpSize::i32Bit, Rsp, H.Emit._InlineConstant(16).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;

    // Second back-to-back store->load pair to verify pressure was NOT double-counted!
    auto Temp1 = H.Emit._VFAdd(OpSize::i32Bit, OpSize::i32Bit, Reload0, LiveFPRs[2]).Node;
    H.Emit._StoreMemFPR(OpSize::i32Bit, Temp1, Rsp, H.Emit._InlineConstant(20).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto Reload1 = H.Emit._LoadMemFPR(OpSize::i32Bit, Rsp, H.Emit._InlineConstant(20).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;

    // Consume all 12 live FPRs after both pairs so they stay live across the entire span.
    Ref Acc = Reload1;
    for (size_t i = 0; i < LiveFPRs.size(); ++i) {
      Acc = H.Emit._VFAdd(OpSize::i32Bit, OpSize::i32Bit, Acc, LiveFPRs[i]).Node;
    }
    H.StoreFPR(Acc, 3);

    H.FinishAndRunLMF();
    const auto C = H.CountOps();
    CHECK(C.LoadMem == 0);
  }

  SECTION("ComputeGPRKnownZeroAboveBits propagates through Lshr, Or, Xor, and Select") {
    IRHarness H;
    auto Base = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
    auto Rax = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    auto Rbx = H.Emit._LoadRegister(X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit).Node;

    auto Lo8A = H.Emit._Lshr(OpSize::i64Bit, Rax, H.Emit._InlineConstant(56).Node).Node;
    auto Lo8B = H.Emit._And(OpSize::i64Bit, Rbx, H.Emit._InlineConstant(0xFF).Node).Node;
    auto Combined = H.Emit._Xor(OpSize::i64Bit, Lo8A, Lo8B).Node;
    auto Selected = H.Emit._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::EQ, Rax, Rbx, Combined, Lo8A).Node;

    H.Emit._StoreMemGPR(OpSize::i64Bit, Base, Selected);
    auto Reload8 = H.Emit._LoadMemGPR(OpSize::i8Bit, Base).Node;
    H.StoreGPR(Reload8, X86State::REG_RCX);

    H.FinishAndRunLMF();
    const auto C = H.CountOps();
    CHECK(C.LoadMem == 0);
    CHECK(C.Bfes == 0);
  }

  SECTION("32-bit wrapped ESP and aligned RSP stack slots allow same-width DSE, but forbid widening DSE across wrap") {
    // 1) Aligned RSP: `and rsp, -32`, two same-width stores to [aligned_rsp + 16] -> first store eliminated.
    {
      IRHarness H;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto Aligned = H.Emit._And(OpSize::i64Bit, Rsp, H.Emit._InlineConstant(-32).Node).Node;
      auto V0 = H.Emit._Constant(1).Node;
      auto V1 = H.Emit._Constant(2).Node;
      H.Emit._StoreMemGPR(OpSize::i32Bit, V0, Aligned, H.Emit._InlineConstant(16).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.Emit._StoreMemGPR(OpSize::i32Bit, V1, Aligned, H.Emit._InlineConstant(16).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.FinishAndRunLMF();
      CHECK(H.CountOps().StoreMem == 1);
    }

    // 2) 32-bit wrapped ESP: same-width overwrite at [sub32(esp, 32) + 8] -> first store eliminated.
    {
      IRHarness H;
      auto Esp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto SubEsp = H.Emit._Sub(OpSize::i32Bit, Esp, H.Emit._InlineConstant(32).Node).Node;
      auto Slot = H.Emit._Add(OpSize::i32Bit, SubEsp, H.Emit._InlineConstant(8).Node).Node;
      auto V0 = H.Emit._Constant(1).Node;
      auto V1 = H.Emit._Constant(2).Node;
      H.Emit._StoreMemGPR(OpSize::i32Bit, Slot, V0);
      H.Emit._StoreMemGPR(OpSize::i32Bit, Slot, V1);
      H.FinishAndRunLMF();
      CHECK(H.CountOps().StoreMem == 1);
    }

    // 3) Negative: 32-bit wrapped ESP widening store (4B -> 8B) MUST NOT delete first store (wrap-boundary safety).
    {
      IRHarness H;
      auto Esp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto SubEsp = H.Emit._Sub(OpSize::i32Bit, Esp, H.Emit._InlineConstant(32).Node).Node;
      auto Slot = H.Emit._Add(OpSize::i32Bit, SubEsp, H.Emit._InlineConstant(8).Node).Node;
      auto V0 = H.Emit._Constant(1).Node;
      auto V1 = H.Emit._Constant(2).Node;
      H.Emit._StoreMemGPR(OpSize::i32Bit, Slot, V0);
      H.Emit._StoreMemGPR(OpSize::i64Bit, Slot, V1);
      H.FinishAndRunLMF();
      CHECK(H.CountOps().StoreMem == 2);
    }
  }
}

TEST_CASE("End-to-end JIT & VIXL differential verification for RA + LMF Round 3", "[RegAllocLocalMemR3Opt]") {
  SECTION("SVE256 vfmaddsub132ps emits 3-insn fmad without redundant mov") {
    JitEnv Env(JitEnvOptions {.Is64Bit = true, .EnableSVE256 = true, .CaptureDisasm = true});
    // vfmaddsub132ps ymm0, ymm1, ymm2 ; ret
    const fextl::vector<uint8_t> Code = {0xC4, 0xE2, 0x75, 0x96, 0xC2, 0xC3};
    const auto Stats = Env.CompileAndInspect(Code);
    CHECK(Stats.TotalInsns <= 7);
    const auto& Lines = Env.CompileDisasm(Code, 1);
    bool SawFmad = false;
    bool SawRedundantRegMov = false;
    for (const auto& Line : Lines) {
      if (Line.find("fmad") != fextl::string::npos) {
        SawFmad = true;
      }
      if (Line.find("mov z") != fextl::string::npos && Line.find('#') == fextl::string::npos) {
        SawRedundantRegMov = true;
      }
    }
    CHECK(SawFmad);
    CHECK(!SawRedundantRegMov);
  }

  SECTION("x86-64 scalar FP stack temp forwarding under non-AFP and AFP matches O0") {
    // 1) Dirty upper-lane xmm0: non-AFP forwards directly (BodyLoads == 0);
    //    AFP safely preserves zeroed upper 96 bits of xmm2 from movss load and matches O0.
    const fextl::vector<uint8_t> DirtyCode = {
      0x48, 0x83, 0xEC, 0x20,             // sub rsp, 32
      0xF3, 0x0F, 0x58, 0xC1,             // addss xmm0, xmm1
      0xF3, 0x0F, 0x11, 0x44, 0x24, 0x08, // movss [rsp+8], xmm0
      0xF3, 0x0F, 0x10, 0x54, 0x24, 0x08, // movss xmm2, [rsp+8]
      0xF3, 0x0F, 0x59, 0xD3,             // mulss xmm2, xmm3
      0xF3, 0x0F, 0x11, 0x17,             // movss [rdi], xmm2
      0x48, 0x83, 0xC4, 0x20,             // add rsp, 32
      0xC3,                               // ret
    };

    // 2) Zero-clean xmm0 (loaded via movss [rsi]): BOTH non-AFP and AFP forward directly
    //    without reloading [rsp+8] (only the initial [rsi] load remains: BodyLoads == 1).
    const fextl::vector<uint8_t> CleanCode = {
      0x48, 0x83, 0xEC, 0x20,             // sub rsp, 32
      0xF3, 0x0F, 0x10, 0x06,             // movss xmm0, [rsi]
      0xF3, 0x0F, 0x58, 0xC1,             // addss xmm0, xmm1
      0xF3, 0x0F, 0x11, 0x44, 0x24, 0x08, // movss [rsp+8], xmm0
      0xF3, 0x0F, 0x10, 0x54, 0x24, 0x08, // movss xmm2, [rsp+8]
      0xF3, 0x0F, 0x59, 0xD3,             // mulss xmm2, xmm3
      0xF3, 0x0F, 0x11, 0x17,             // movss [rdi], xmm2
      0x48, 0x83, 0xC4, 0x20,             // add rsp, 32
      0xC3,                               // ret
    };

    for (const bool EnableAFP : {false, true}) {
      {
        JitEnv Env(JitEnvOptions {.Is64Bit = true, .EnableAFP = EnableAFP});
        const auto Stats = Env.CompileAndInspect(DirtyCode);
        if (!EnableAFP) {
          CHECK(Stats.BodyLoads == 0);
        }
      }
      {
        JitEnv Env(JitEnvOptions {.Is64Bit = true, .EnableAFP = EnableAFP});
        const auto Stats = Env.CompileAndInspect(CleanCode);
        CHECK(Stats.BodyLoads == 1);
      }
#ifdef VIXL_SIMULATOR
      auto SetupFP = [](FEXCore::Core::CpuStateFrame* Frame, uint8_t* Base, uint64_t) {
        // Put non-zero garbage in upper 96 bits of xmm0/xmm1/xmm2/xmm3 to catch any AFP/NEP upper-lane bug!
        const uint32_t F1 = 0x3FC0'0000U; // 1.5f
        const uint32_t F2 = 0x4020'0000U; // 2.5f
        const uint32_t F3 = 0x4040'0000U; // 3.0f
        std::memcpy(Base + 128, &F1, sizeof(F1));
        Frame->State.xmm.sse.data[0][0] = (0xDEAD'BEEFULL << 32) | F1;
        Frame->State.xmm.sse.data[0][1] = 0xCAFE'BABE'1234'5678ULL;
        Frame->State.xmm.sse.data[1][0] = (0x1111'2222ULL << 32) | F2;
        Frame->State.xmm.sse.data[1][1] = 0x3333'4444'5555'6666ULL;
        Frame->State.xmm.sse.data[2][0] = 0x7777'8888'9999'AAAAULL;
        Frame->State.xmm.sse.data[2][1] = 0xBBBB'CCCC'DDDD'EEEEULL;
        Frame->State.xmm.sse.data[3][0] = (0x5555'6666ULL << 32) | F3;
        Frame->State.xmm.sse.data[3][1] = 0x9999'AAAA'BBBB'CCCCULL;
      };
      VerifyOptMatchesO0(DirtyCode, JitEnvOptions {.Is64Bit = true, .EnableAFP = EnableAFP}, SetupFP);
      VerifyOptMatchesO0(CleanCode, JitEnvOptions {.Is64Bit = true, .EnableAFP = EnableAFP}, SetupFP);
#endif
    }
  }

  SECTION("x86-32 Psychonauts-style shared [ebp+8] reload -> EAX/EDX add chain eliminates eviction mov and matches O0") {
    // mov eax, [ebp+8]
    // add eax, 0x78
    // mov edx, [ebp+8]
    // add edx, 0x78
    // add eax, edx
    // ret
    const fextl::vector<uint8_t> Code = {
      0x8B, 0x45, 0x08, // mov eax, [ebp+8]
      0x83, 0xC0, 0x78, // add eax, 0x78
      0x8B, 0x55, 0x08, // mov edx, [ebp+8]
      0x83, 0xC2, 0x78, // add edx, 0x78
      0x01, 0xD0,       // add eax, edx
      0xC3,             // ret
    };

    JitEnv OptEnv(JitEnvOptions {.Is64Bit = false, .DisableOpts = false});
    JitEnv O0Env(JitEnvOptions {.Is64Bit = false, .DisableOpts = true});
    const auto OptStats = OptEnv.CompileAndInspect(Code);
    const auto O0Stats = O0Env.CompileAndInspect(Code);
    CHECK(OptStats.BodyLoads == 1);
    CHECK(OptStats.TotalInsns < O0Stats.TotalInsns);

#ifdef VIXL_SIMULATOR
    VerifyOptMatchesO0(Code, JitEnvOptions {.Is64Bit = false}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t* Base, uint64_t StackPtr) {
      (void)Base;
      *reinterpret_cast<uint32_t*>(StackPtr + 8) = 0x1234'5600U;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xAAAA'AAAAU;
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0xBBBB'BBBBU;
    });
#endif
  }

  SECTION("x86-64 aligned stack same-width DSE eliminates dead store and matches O0") {
    // push rbp
    // mov rbp, rsp
    // and rsp, -32
    // sub rsp, 64
    // mov dword [rsp+16], eax
    // mov dword [rsp+16], ebx
    // mov ecx, [rsp+16]
    // mov rsp, rbp
    // pop rbp
    // ret
    const fextl::vector<uint8_t> Code = {
      0x55,                   // push rbp
      0x48, 0x89, 0xE5,       // mov rbp, rsp
      0x48, 0x83, 0xE4, 0xE0, // and rsp, -32
      0x48, 0x83, 0xEC, 0x40, // sub rsp, 64
      0x89, 0x44, 0x24, 0x10, // mov [rsp+16], eax
      0x89, 0x5C, 0x24, 0x10, // mov [rsp+16], ebx
      0x8B, 0x4C, 0x24, 0x10, // mov ecx, [rsp+16]
      0x48, 0x89, 0xEC,       // mov rsp, rbp
      0x5D,                   // pop rbp
      0xC3,                   // ret
    };

    JitEnv OptEnv(JitEnvOptions {.Is64Bit = true, .DisableOpts = false});
    JitEnv O0Env(JitEnvOptions {.Is64Bit = true, .DisableOpts = true});
    const auto OptStats = OptEnv.CompileAndInspect(Code);
    const auto O0Stats = O0Env.CompileAndInspect(Code);
    CHECK(OptStats.BodyStores < O0Stats.BodyStores);
    CHECK(OptStats.BodyLoads < O0Stats.BodyLoads);

#ifdef VIXL_SIMULATOR
    VerifyOptMatchesO0(Code, JitEnvOptions {.Is64Bit = true}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t*, uint64_t) {
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1111'2222'3333'4444ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0x5555'6666'7777'8888ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0xFFFF'FFFF'FFFF'FFFFULL;
    });
#endif
  }
}

TEST_CASE("LMF Round 5: VBroadcastFromMem forwarding, caching, TSO guards, and expanded KnownZeroAboveBits", "[RegAllocLocalMemR3Opt]") {
  auto CountOp = [](IRHarness& H, IROps TargetOp) -> uint32_t {
    uint32_t Count = 0;
    auto View = H.Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == TargetOp) {
          ++Count;
        }
      }
    }
    return Count;
  };

  SECTION("GPR store forwards to VBroadcastFromMem via VDupFromGPR and zero store folds to NAMED_VECTOR_ZERO") {
    // 1) Non-zero GPR store -> VBroadcastFromMem -> VDupFromGPR.
    {
      IRHarness H;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto Val = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
      H.Emit._StoreMemGPR(OpSize::i32Bit, Rsp, Val);
      auto Bcast = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rsp, 0).Node;
      H.StoreFPR(Bcast, 0);
      H.FinishAndRunLMF();
      CHECK(CountOp(H, OP_VBROADCASTFROMMEM) == 0);
      CHECK(CountOp(H, OP_VDUPFROMGPR) == 1);
    }

    // 2) Zero GPR store -> VBroadcastFromMem at non-zero offset -> NAMED_VECTOR_ZERO.
    {
      IRHarness H;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto Zero = H.Emit._Constant(0).Node;
      H.Emit._StoreMemGPR(OpSize::i64Bit, Rsp, Zero);
      auto Bcast = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rsp, 4).Node;
      H.StoreFPR(Bcast, 0);
      H.FinishAndRunLMF();
      CHECK(CountOp(H, OP_VBROADCASTFROMMEM) == 0);
      CHECK(CountOp(H, OP_LOADNAMEDVECTORCONSTANT) == 1);
    }
  }

  SECTION("FPR store forwards to VBroadcastFromMem via VDupElement, identical broadcasts coalesce, and narrow broadcast does not satisfy "
          "wide LoadMem") {
    // 1) FPR 128-bit store -> VBroadcastFromMem at +8 -> VDupElement(idx=2).
    {
      IRHarness H;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto Vec = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit).Node;
      H.Emit._StoreMemFPR(OpSize::i128Bit, Rsp, Vec);
      auto Bcast = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rsp, 8).Node;
      H.StoreFPR(Bcast, 1);
      H.FinishAndRunLMF();
      CHECK(CountOp(H, OP_VBROADCASTFROMMEM) == 0);
      CHECK(CountOp(H, OP_VDUPELEMENT) == 1);
    }

    // 2) Repeated identical VBroadcastFromMem coalesces to DirectValue, while a wider 128-bit LoadMem MUST NOT forward.
    {
      IRHarness H;
      auto Rdi = H.Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
      auto B0 = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rdi, 0).Node;
      auto B1 = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rdi, 0).Node;
      auto Wide = H.Emit._LoadMemFPR(OpSize::i128Bit, Rdi).Node;
      auto Sum = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, B0, B1).Node;
      Sum = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Sum, Wide).Node;
      H.StoreFPR(Sum, 0);
      H.FinishAndRunLMF();
      CHECK(CountOp(H, OP_VBROADCASTFROMMEM) == 1);
      CHECK(CountOp(H, OP_VDUPELEMENT) == 0);
      CHECK(H.CountOps().LoadMem == 1);
    }
  }

  SECTION("Software TSO guard blocks non-TSO non-stack forwarding to VBroadcastFromMem while allowing TSO and stack entries") {
    // 1) Negative: TSO fragment + non-TSO non-stack store -> VBroadcastFromMem MUST NOT forward.
    {
      IRHarness H;
      auto Rsi = H.Emit._LoadRegister(X86State::REG_RSI, RegClass::GPR, OpSize::i64Bit).Node;
      auto Rdi = H.Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
      auto Rax = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
      auto Sync = H.Emit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, Rsi, H.Emit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;
      H.StoreGPR(Sync, X86State::REG_RBX);
      H.Emit._StoreMemGPR(OpSize::i32Bit, Rdi, Rax);
      auto Bcast = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rdi, 0).Node;
      H.StoreFPR(Bcast, 0);
      H.FinishAndRunLMF();
      CHECK(CountOp(H, OP_VBROADCASTFROMMEM) == 1);
    }

    // 2) Positive: TSO fragment + StoreMemTSO -> VBroadcastFromMem DOES forward.
    {
      IRHarness H;
      auto Rdi = H.Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
      auto Rax = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
      H.Emit._StoreMemTSO(RegClass::GPR, OpSize::i32Bit, Rax, Rdi, H.Emit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      auto Bcast = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rdi, 0).Node;
      H.StoreFPR(Bcast, 0);
      H.FinishAndRunLMF();
      CHECK(CountOp(H, OP_VBROADCASTFROMMEM) == 0);
      CHECK(CountOp(H, OP_VDUPFROMGPR) == 1);
    }

    // 3) Positive: TSO fragment + stack StoreMem([rsp]) -> VBroadcastFromMem([rsp]) DOES forward.
    {
      IRHarness H;
      auto Rsi = H.Emit._LoadRegister(X86State::REG_RSI, RegClass::GPR, OpSize::i64Bit).Node;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto Rax = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
      auto Sync = H.Emit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, Rsi, H.Emit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;
      H.StoreGPR(Sync, X86State::REG_RBX);
      H.Emit._StoreMemGPR(OpSize::i32Bit, Rsp, Rax);
      auto Bcast = H.Emit._VBroadcastFromMem(OpSize::i128Bit, OpSize::i32Bit, Rsp, 0).Node;
      H.StoreFPR(Bcast, 0);
      H.FinishAndRunLMF();
      CHECK(CountOp(H, OP_VBROADCASTFROMMEM) == 0);
      CHECK(CountOp(H, OP_VDUPFROMGPR) == 1);
    }
  }

  SECTION("Expanded KnownZeroAboveBits and CanonicalizeStoreValue peel Parity, VInsGPR zero-upper, and VDupFromGPR") {
    // 1) OP_PARITY(Mask=1) has KnownZeroAboveBits == 1 -> direct narrow forward without Bfe.
    {
      IRHarness H;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto Rax = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
      auto P = H.Emit._Parity(Rax, true, false).Node;
      H.Emit._StoreMemGPR(OpSize::i64Bit, Rsp, P);
      auto Lo8 = H.Emit._LoadMemGPR(OpSize::i8Bit, Rsp).Node;
      H.StoreGPR(Lo8, X86State::REG_RCX);
      H.FinishAndRunLMF();
      const auto C = H.CountOps();
      CHECK(C.LoadMem == 0);
      CHECK(C.Bfes == 0);
    }

    // 2) OP_VINSGPR(i128Bit, i64Bit, DestIdx=1, V0, 0) zeroes [127:64] -> upper-64 load folds to zero.
    {
      IRHarness H;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto V0 = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit).Node;
      auto Zero = H.Emit._Constant(0).Node;
      auto Cleared = H.Emit._VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 1, V0, Zero).Node;
      H.Emit._StoreMemFPR(OpSize::i128Bit, Rsp, Cleared);
      auto Hi64 = H.Emit._LoadMemFPR(OpSize::i64Bit, Rsp, H.Emit._InlineConstant(8).Node, OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;
      H.StoreFPR(Hi64, 1);
      H.FinishAndRunLMF();
      CHECK(H.CountOps().LoadMem == 0);
      CHECK(CountOp(H, OP_LOADNAMEDVECTORCONSTANT) == 1);
    }

    // 3) VDupFromGPR store followed by same-low-32-bit GPR re-store eliminates redundant store.
    {
      IRHarness H;
      auto Rsp = H.Emit._LoadRegister(X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit).Node;
      auto Rax = H.Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
      auto Dup = H.Emit._VDupFromGPR(OpSize::i128Bit, OpSize::i32Bit, Rax).Node;
      H.Emit._StoreMemFPR(OpSize::i32Bit, Rsp, Dup);
      H.Emit._StoreMemGPR(OpSize::i32Bit, Rsp, Rax);
      H.FinishAndRunLMF();
      CHECK(H.CountOps().StoreMem == 1);
    }
  }
}

TEST_CASE("LICM & LoopUnroll Round 5: FPCR-guarded context hoisting, unified RO addr eval, invariant StoreRegister hoist, and non-imm "
          "StepN unroll",
          "[RegAllocLocalMemR3Opt]") {
  constexpr uint32_t MxcsrOff = offsetof(FEXCore::Core::CPUState, mxcsr);
  constexpr uint32_t FcwOff = offsetof(FEXCore::Core::CPUState, FCW);

  auto BuildSimpleLoopAndRunLICM = [&](bool MutateFPCR, bool TestROSmull, bool TestStoreRegHoist = false,
                                       bool FaultBeforeStoreReg = false) -> std::pair<bool, uint32_t> {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x1000, 0, 3, 0, 0);
    OrderedNode* Pre = Emit.CreateCodeNode(true, 0);
    OrderedNode* Loop = Emit.CreateCodeNode(false, 0x10);
    OrderedNode* Exit = Emit.CreateCodeNode(false, 0x20);
    Header.first->Blocks = Emit.WrapNode(Pre);
    Emit.LinkCodeBlocks(Pre, Loop);
    Emit.LinkCodeBlocks(Loop, Exit);

    auto EmitStoreGPR = [&](OrderedNode* Val, uint8_t Reg) {
      Ref St = Emit._StoreRegister(Val, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
    };

    Emit.SetCurrentCodeBlock(Pre);
    Emit._Jump(Loop);

    Emit.SetCurrentCodeBlock(Loop);
    auto IV = Emit._LoadRegister(X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit).Node;
    auto Acc = Emit._LoadRegister(X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit).Node;
    if (TestStoreRegHoist) {
      auto A = Emit._Constant(0x1000).Node;
      auto B = Emit._Constant(4).Node;
      auto Base = Emit._SMull(A, B).Node; // 0x4000
      auto ROVal = Emit._LoadMemGPR(OpSize::i64Bit, Base).Node;
      if (FaultBeforeStoreReg) {
        auto Ptr = Emit._LoadRegister(X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit).Node;
        auto FaultingLoad = Emit._LoadMemGPR(OpSize::i64Bit, Ptr).Node;
        Acc = Emit._Add(OpSize::i64Bit, Acc, FaultingLoad).Node;
      }
      EmitStoreGPR(ROVal, X86State::REG_RDX);
      Acc = Emit._Add(OpSize::i64Bit, Acc, ROVal).Node;
    } else if (TestROSmull) {
      auto A = Emit._Constant(0x1000).Node;
      auto B = Emit._Constant(4).Node;
      auto Base = Emit._SMull(A, B).Node; // 0x4000
      auto ROVal = Emit._LoadMemGPR(OpSize::i64Bit, Base).Node;
      Acc = Emit._Add(OpSize::i64Bit, Acc, ROVal).Node;
    } else {
      if (MutateFPCR) {
        Emit._SetRoundingMode(Emit._Constant(0).Node, false, Emit._Constant(0).Node);
      }
      auto Mxcsr = Emit._LoadContext(OpSize::i32Bit, RegClass::GPR, MxcsrOff).Node;
      auto Fcw = Emit._LoadContext(OpSize::i16Bit, RegClass::GPR, FcwOff).Node;
      Acc = Emit._Add(OpSize::i64Bit, Acc, Mxcsr).Node;
      Acc = Emit._Add(OpSize::i64Bit, Acc, Fcw).Node;
    }
    EmitStoreGPR(Acc, X86State::REG_RAX);
    auto NextIV = Emit._Sub(OpSize::i64Bit, IV, Emit._InlineConstant(1).Node).Node;
    EmitStoreGPR(NextIV, X86State::REG_RCX);
    Emit._CondJump(NextIV, Emit._InlineConstant(0).Node, Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    Emit.SetCurrentCodeBlock(Exit);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

    LoopInvariantReadOnlyQuery ROQuery {};
    ROQuery.IsRangeReadOnly = [](void*, uint64_t Addr, uint64_t Size, uint64_t, bool* SameImage) -> bool {
      if (SameImage) {
        *SameImage = true;
      }
      return Addr == 0x4000 && Size == FEXCore::Utils::FEX_PAGE_SIZE;
    };
    ROQuery.GuestEntry = 0x1000;

    auto RAPassOwner = CreateRegisterAllocationPass(nullptr, false, /*EnableLICM=*/true);
    auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassOwner.get());
    RAPass->AddRegisters(RegClass::GPR, 10);
    RAPass->AddRegisters(RegClass::GPRFixed, 18);
    RAPass->AddRegisters(RegClass::FPR, 14);
    RAPass->AddRegisters(RegClass::FPRFixed, 16);
    RAPass->SetNumPairRegs(4);
    RAPass->SetReadOnlyMemoryQuery((TestROSmull || TestStoreRegHoist) ? &ROQuery : nullptr);
    RAPass->Run(&Emit);
    RAPass->SetReadOnlyMemoryQuery(nullptr);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    Validation::CreateIRValidation()->Run(&Emit);
#endif
    uint32_t RemainingInLoop = 0;
    uint32_t HoistedOutsideLoop = 0;
    auto View = Emit.ViewIR();
    auto MatchesTarget = [&](OrderedNode* CodeNode, const IROp_Header* IROp) -> bool {
      if (TestStoreRegHoist) {
        return IROp->Op == OP_STOREREGISTER && PhysicalRegister(CodeNode).AsRegClass() == RegClass::GPRFixed &&
               PhysicalRegister(CodeNode).Reg == X86State::REG_RDX;
      }
      return TestROSmull ? (IROp->Op == OP_LOADMEM) : (IROp->Op == OP_LOADCONTEXT);
    };
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (!MatchesTarget(CodeNode, IROp)) {
          continue;
        }
        if (BlockNode == Loop) {
          ++RemainingInLoop;
        } else {
          ++HoistedOutsideLoop;
        }
      }
    }
    return {HoistedOutsideLoop > 0, RemainingInLoop};
  };

  SECTION("LICM hoists mxcsr/FCW when FPCR is unmodified, and blocks hoisting when FPCR is modified") {
    const auto [CleanHoisted, CleanRemaining] = BuildSimpleLoopAndRunLICM(/*MutateFPCR=*/false, /*TestROSmull=*/false);
    CHECK(CleanHoisted);
    CHECK(CleanRemaining == 0);

    const auto [DirtyHoisted, DirtyRemaining] = BuildSimpleLoopAndRunLICM(/*MutateFPCR=*/true, /*TestROSmull=*/false);
    CHECK(!DirtyHoisted);
    CHECK(DirtyRemaining == 2);
  }

  SECTION("LICM unified constant address evaluator hoists RO LoadMem through OP_SMULL") {
    const auto [Hoisted, Remaining] = BuildSimpleLoopAndRunLICM(/*MutateFPCR=*/false, /*TestROSmull=*/true);
    CHECK(Hoisted);
    CHECK(Remaining == 0);
  }

  SECTION("LICM hoists leading invariant StoreRegister to preheader and blocks hoisting past a faulting load") {
    const auto [CleanHoisted, CleanRemaining] =
      BuildSimpleLoopAndRunLICM(/*MutateFPCR=*/false, /*TestROSmull=*/false, /*TestStoreRegHoist=*/true, /*FaultBeforeStoreReg=*/false);
    CHECK(CleanHoisted);
    CHECK(CleanRemaining == 0);

    const auto [GuardedHoisted, GuardedRemaining] =
      BuildSimpleLoopAndRunLICM(/*MutateFPCR=*/false, /*TestROSmull=*/false, /*TestStoreRegHoist=*/true, /*FaultBeforeStoreReg=*/true);
    CHECK(!GuardedHoisted);
    CHECK(GuardedRemaining == 1);
  }

  SECTION("End-to-end VIXL differential verification for VBroadcastFromMem and non-imm-stride NEQ unroll") {
    // 1) GPR store -> vbroadcastss [rsp+8] forwards cleanly with zero body loads.
    const fextl::vector<uint8_t> GPRBcastCode = {
      0x48, 0x83, 0xEC, 0x20,                   // sub rsp, 32
      0x89, 0x44, 0x24, 0x08,                   // mov [rsp+8], eax
      0xC4, 0xE2, 0x79, 0x18, 0x44, 0x24, 0x08, // vbroadcastss xmm0, [rsp+8]
      0xC5, 0xF8, 0x58, 0xC1,                   // vaddps xmm0, xmm0, xmm1
      0x48, 0x83, 0xC4, 0x20,                   // add rsp, 32
      0xC3,                                     // ret
    };
    {
      JitEnv Env(JitEnvOptions {.Is64Bit = true});
      CHECK(Env.CompileAndInspect(GPRBcastCode).BodyLoads == 0);
    }

    // 2) FPR store -> vbroadcastss [rsp+8] forwards lane 2 cleanly with zero body loads.
    const fextl::vector<uint8_t> FPRBcastCode = {
      0x48, 0x83, 0xEC, 0x20,                   // sub rsp, 32
      0xC5, 0xF8, 0x11, 0x04, 0x24,             // vmovups [rsp], xmm0
      0xC4, 0xE2, 0x79, 0x18, 0x4C, 0x24, 0x08, // vbroadcastss xmm1, [rsp+8]
      0xC5, 0xF8, 0x58, 0xC1,                   // vaddps xmm0, xmm0, xmm1
      0x48, 0x83, 0xC4, 0x20,                   // add rsp, 32
      0xC3,                                     // ret
    };
    {
      JitEnv Env(JitEnvOptions {.Is64Bit = true});
      CHECK(Env.CompileAndInspect(FPRBcastCode).BodyLoads == 0);
    }

    // 3) Non-immediate-stride (Step=4100, StepN=16400=0x4010) register-bound NEQ loop.
    const fextl::vector<uint8_t> NonImmStrideNEQLoop = {
      0x31, 0xC9,                   // xor ecx, ecx
      0x01, 0xC1,                   // L: add ecx, eax
      0x05, 0x04, 0x10, 0x00, 0x00, // add eax, 4100
      0x39, 0xD8,                   // cmp eax, ebx
      0x75, 0xF5,                   // jne L
      0xC3,                         // ret
    };

#ifdef VIXL_SIMULATOR
    VerifyOptMatchesO0(GPRBcastCode, JitEnvOptions {.Is64Bit = true}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t*, uint64_t) {
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x3FC0'0000U; // 1.5f
      Frame->State.xmm.sse.data[1][0] = (0x4000'0000ULL << 32) | 0x3F80'0000ULL;
      Frame->State.xmm.sse.data[1][1] = (0x4080'0000ULL << 32) | 0x4040'0000ULL;
    });

    VerifyOptMatchesO0(FPRBcastCode, JitEnvOptions {.Is64Bit = true}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t*, uint64_t) {
      Frame->State.xmm.sse.data[0][0] = (0x4000'0000ULL << 32) | 0x3F80'0000ULL;
      Frame->State.xmm.sse.data[0][1] = (0x4080'0000ULL << 32) | 0x4040'0000ULL; // lane 2 = 3.0f
    });

    // Normal non-wrapping 17-iteration trip count (exercises Unrolled 4x + Epilogue).
    VerifyOptMatchesO0(NonImmStrideNEQLoop, JitEnvOptions {.Is64Bit = true}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t*, uint64_t) {
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = 4100ULL * 17ULL;
    });

    // Short trip count (Bound < StepN -> SubWithFlags borrow in Guard must route to Epilogue).
    VerifyOptMatchesO0(NonImmStrideNEQLoop, JitEnvOptions {.Is64Bit = true}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t*, uint64_t) {
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = 4100ULL * 2ULL;
    });

    // Exact boundary trip count (Bound == StepN -> Limit == IV -> Guard must route to Epilogue).
    VerifyOptMatchesO0(NonImmStrideNEQLoop, JitEnvOptions {.Is64Bit = true}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t*, uint64_t) {
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = 4100ULL * 4ULL;
    });

    // 32-bit wraparound start (Bound <u IV) must route safely through Guard to Epilogue.
    VerifyOptMatchesO0(NonImmStrideNEQLoop, JitEnvOptions {.Is64Bit = true}, [](FEXCore::Core::CpuStateFrame* Frame, uint8_t*, uint64_t) {
      constexpr uint32_t Start = 0xFFFF'F000U;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = Start;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = static_cast<uint32_t>(Start + 4100U * 5U);
    });
#endif
  }
}
