// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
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
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using namespace FEXCore::IR;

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

struct RAOpSummary {
  uint32_t SpillSlots {};
  uint32_t Spills {};
  uint32_t SpillPairs {};
  uint32_t DirectSRASpills {};
  uint32_t Fills {};
  uint32_t FillPairs {};
  uint32_t DirectSRAFills {};
  uint32_t DirectSRAFillPairs {};
  uint32_t StoreRegs {};
  uint32_t BFEs {};
  uint32_t Constants {};
};

struct RAHarness {
  TestPooledAllocator Allocator;
  IREmitter Emit;
  IROp_IRHeader* Header {};
  Ref FirstBlock {};

  RAHarness()
    : Emit(Allocator, true) {
    Emit.ReownOrClaimBuffer();
    auto HeaderPair = Emit._IRHeader(Emit.Invalid(), 0x1000, 0, 1, 0, 0);
    Header = HeaderPair.first;
    FirstBlock = Emit.CreateCodeNode(true, 0);
    HeaderPair.first->Blocks = Emit.WrapNode(FirstBlock);
    Emit.SetCurrentCodeBlock(FirstBlock);
  }

  ~RAHarness() {
    Emit.DelayedDisownBuffer();
  }

  void RunRA(uint32_t GPRs = 2, uint32_t FPRs = 2, bool SlowVectorPairLoads = false, bool SupportsSVE256 = false) {
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto Pass = CreateRegisterAllocationPass(nullptr, SlowVectorPairLoads, /*EnableLICM=*/false, SupportsSVE256);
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

  RAOpSummary Summarize() {
    RAOpSummary S {};
    auto View = Emit.ViewIR();
    S.SpillSlots = View.GetHeader()->SpillSlots;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        switch (IROp->Op) {
        case OP_SPILLREGISTER: {
          ++S.Spills;
          const auto* Op = IROp->C<IROp_SpillRegister>();
          const auto Class = PhysicalRegister(Op->Value).AsRegClass();
          if (Class == RegClass::GPRFixed || Class == RegClass::FPRFixed) {
            ++S.DirectSRASpills;
          }
          break;
        }
        case OP_SPILLREGISTERPAIR: ++S.SpillPairs; break;
        case OP_FILLREGISTER: {
          ++S.Fills;
          const auto Class = PhysicalRegister(CodeNode).AsRegClass();
          if (Class == RegClass::GPRFixed || Class == RegClass::FPRFixed) {
            ++S.DirectSRAFills;
          }
          break;
        }
        case OP_FILLREGISTERPAIR: {
          ++S.FillPairs;
          const auto* Op = IROp->C<IROp_FillRegisterPair>();
          const auto C1 = PhysicalRegister(Op->OutValue1).AsRegClass();
          const auto C2 = PhysicalRegister(Op->OutValue2).AsRegClass();
          if (C1 == RegClass::FPRFixed || C2 == RegClass::FPRFixed || C1 == RegClass::GPRFixed || C2 == RegClass::GPRFixed) {
            ++S.DirectSRAFillPairs;
          }
          break;
        }
        case OP_STOREREGISTER: ++S.StoreRegs; break;
        case OP_BFE: ++S.BFEs; break;
        case OP_CONSTANT: ++S.Constants; break;
        default: break;
        }
      }
    }
    return S;
  }
};

struct HostCfg {
  bool SupportsFlagM {true};
  bool SupportsFlagM2 {true};
  bool SupportsAFP {false};
  bool LazyAFP {false};
  bool SupportsSHA {false};
};

struct alignas(32) ScratchIO {
  std::array<uint64_t, 16> InGPR {};
  std::array<uint64_t, 16> OutGPR {};
  std::array<double, 8> InF64 {};
  std::array<double, 8> OutF64 {};
  std::array<float, 8> InF32 {};
  std::array<float, 8> OutF32 {};
  std::array<std::array<uint64_t, 2>, 8> InVec {};
  std::array<std::array<uint64_t, 2>, 8> OutVec {};
};

struct RaJitTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  size_t PageSize {};
  size_t CodeBufSize {};
  size_t StackBufSize {};
  uint8_t* CodeBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
#ifdef VIXL_DISASSEMBLER
  std::optional<DisasmCapture> Capture;
#endif
  ScratchIO* IO {};
  uint64_t StopRIP {};
  uint64_t NextSyntheticRIP {0x0000'5100'0000'1000ULL};

  explicit RaJitTestEnv(HostCfg Cfg = {}, bool EnableExec = true, bool EnableDisasm = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, "0");
#ifdef VIXL_DISASSEMBLER
    if (EnableDisasm) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#else
    (void)EnableDisasm;
#endif
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableExec ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HF = FEX::FetchHostFeatures(true);
    HF.IsInstCountCI = !EnableExec;
    HF.ProcessFeatures.SupportsAVX = true;

#if !defined(VIXL_SIMULATOR)
    if (EnableExec) {
      HF.SupportsFlagM = Cfg.SupportsFlagM && HF.SupportsFlagM;
      HF.SupportsFlagM2 = Cfg.SupportsFlagM2 && HF.SupportsFlagM2;
      HF.SupportsAFP = Cfg.SupportsAFP && HF.SupportsAFP;
      HF.SupportsRPRES = Cfg.SupportsAFP && HF.SupportsAFP && HF.SupportsRPRES;
      HF.SupportsSHA = Cfg.SupportsSHA && HF.SupportsSHA;
      HF.ProcessFeatures.LazyAFP = Cfg.LazyAFP && HF.SupportsAFP;
    } else
#endif
    {
      HF.SupportsFlagM = Cfg.SupportsFlagM;
      HF.SupportsFlagM2 = Cfg.SupportsFlagM2;
      HF.SupportsAFP = Cfg.SupportsAFP;
      HF.SupportsRPRES = Cfg.SupportsAFP;
      HF.SupportsSHA = Cfg.SupportsSHA;
      HF.ProcessFeatures.LazyAFP = Cfg.LazyAFP && Cfg.SupportsAFP;
    }

    CTX = FEXCore::Context::Context::CreateNewContext(HF);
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

    const long SysPage = ::sysconf(_SC_PAGESIZE);
    PageSize = SysPage > 0 ? static_cast<size_t>(SysPage) : 4096U;
    CodeBufSize = std::max<size_t>(16384U, PageSize);
    StackBufSize = std::max<size_t>(16384U, PageSize * 2U);

    CodeBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    StackBuf =
      static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, StackBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    REQUIRE(StackBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memset(StackBuf, 0, StackBufSize);
    IO = reinterpret_cast<ScratchIO*>(StackBuf);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }

    StopRIP = reinterpret_cast<uint64_t>(StackBuf) + StackBufSize - 64;
    RegisterStopMapping();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  void RegisterStopMapping() {
    Thread->LookupCache->AddBlockMapping(
      Thread, StopRIP, {}, reinterpret_cast<void*>(Impl()->Dispatcher->MakeSignalDelegatorConfig().ThreadStopHandlerAddressSpillSRA));
  }

  ~RaJitTestEnv() {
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
    if (StackBuf && StackBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(StackBuf, StackBufSize);
    }
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  struct CompiledIR {
    uint64_t EntryRIP {};
    fextl::vector<fextl::string> Disasm;
  };

  fextl::vector<fextl::string> CompileGuestBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto lk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    RegisterStopMapping();
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
#ifdef VIXL_DISASSEMBLER
    if (Capture.has_value()) {
      Capture->Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
      return Capture->Lines;
    }
#endif
    CTX->CompileRIPCount(Thread, reinterpret_cast<uint64_t>(CodeBuf), 0);
    return {};
  }

  CompiledIR
  CompileDirectIR(const std::function<void(IREmitter&, OrderedNode*)>& BuildFn, const std::function<void(IREmitter&)>& PostRAHook = nullptr) {
    TestPooledAllocator IRAlloc;
    IREmitter Emit(IRAlloc, true);
    Emit.ReownOrClaimBuffer();
    const uint64_t EntryRIP = NextSyntheticRIP;
    NextSyntheticRIP += 0x100;

    auto HeaderPair = Emit._IRHeader(Emit.Invalid(), EntryRIP, 0, 1, 0, 0);
    auto FirstBlock = Emit.CreateCodeNode(true, 0);
    HeaderPair.first->Blocks = Emit.WrapNode(FirstBlock);
    Emit.SetCurrentCodeBlock(FirstBlock);

    auto BasePtr = Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, offsetof(FEXCore::Core::CpuStateFrame, State.mm[7][0]));
    BuildFn(Emit, BasePtr);

    auto* RAPass = Thread->PassManager->GetPass<RegisterAllocationPass>("RA");
    REQUIRE(RAPass != nullptr);
    RAPass->Run(&Emit);
    if (PostRAHook) {
      PostRAHook(Emit);
    }

    auto View = Emit.ViewIR();
#ifdef VIXL_DISASSEMBLER
    if (Capture.has_value()) {
      Capture->Lines.clear();
    }
#endif
    FEXCore::Core::DebugData DebugData {};
    auto Code = Thread->CPUBackend->EmitJITCode(EntryRIP, 16, false, &View, &DebugData, false, 0);
    REQUIRE(Code.BlockBegin != nullptr);
    void* CodeEntry = Code.EntryPoints.empty() ? (Code.BlockBegin + sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader)) : Code.EntryPoints[0].second;
    Thread->LookupCache->AddBlockMapping(Thread, EntryRIP, {}, CodeEntry);

    CompiledIR Out;
    Out.EntryRIP = EntryRIP;
#ifdef VIXL_DISASSEMBLER
    if (Capture.has_value()) {
      size_t MaxCodeEnd = 0;
      for (const auto& Sub : DebugData.Subblocks) {
        const size_t SubEnd = static_cast<size_t>(Sub.HostCodeOffset) + static_cast<size_t>(Sub.HostCodeSize);
        if (SubEnd > sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader)) {
          MaxCodeEnd = std::max(MaxCodeEnd, SubEnd - sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader));
        }
      }
      const size_t MaxLines = MaxCodeEnd > 0 ? std::min(Capture->Lines.size(), MaxCodeEnd / 4) : Capture->Lines.size();
      Out.Disasm.assign(Capture->Lines.begin(), Capture->Lines.begin() + static_cast<ptrdiff_t>(MaxLines));
    }
#endif
    Emit.DelayedDisownBuffer();
    return Out;
  }

  void ResetForExec(uint64_t EntryRIP) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->State.FCW = 0x037F;
    Frame->State.AbridgedFTW = 0;
    Frame->State.mm[7][0] = reinterpret_cast<uint64_t>(IO);
    auto* Stack = reinterpret_cast<uint64_t*>(StackBuf + PageSize);
    Stack[256] = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[256]);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = EntryRIP;
  }

  void RunDirectIR(const CompiledIR& Block) {
    ResetForExec(Block.EntryRIP);
    CTX->ExecuteThread(Thread);
    REQUIRE((Thread->CurrentFrame->State.rip == Block.EntryRIP || Thread->CurrentFrame->State.rip == StopRIP));
  }

  OrderedNode* LoadInGPR(IREmitter& E, OrderedNode* Base, size_t Idx) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, InGPR) + Idx * sizeof(uint64_t));
    return E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  void StoreOutGPR(IREmitter& E, OrderedNode* Base, size_t Idx, OrderedNode* Val) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, OutGPR) + Idx * sizeof(uint64_t));
    E._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  OrderedNode* LoadInF64(IREmitter& E, OrderedNode* Base, size_t Idx) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, InF64) + Idx * sizeof(double));
    return E._LoadMem(RegClass::FPR, OpSize::i64Bit, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  void StoreOutF64(IREmitter& E, OrderedNode* Base, size_t Idx, OrderedNode* Val) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, OutF64) + Idx * sizeof(double));
    E._StoreMem(RegClass::FPR, OpSize::i64Bit, Val, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  OrderedNode* LoadInF32(IREmitter& E, OrderedNode* Base, size_t Idx) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, InF32) + Idx * sizeof(float));
    return E._LoadMem(RegClass::FPR, OpSize::i32Bit, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  void StoreOutF32(IREmitter& E, OrderedNode* Base, size_t Idx, OrderedNode* Val) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, OutF32) + Idx * sizeof(float));
    E._StoreMem(RegClass::FPR, OpSize::i32Bit, Val, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  OrderedNode* LoadInVec(IREmitter& E, OrderedNode* Base, size_t Idx) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, InVec) + Idx * 16);
    return E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  void StoreOutVec(IREmitter& E, OrderedNode* Base, size_t Idx, OrderedNode* Val) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, OutVec) + Idx * 16);
    E._StoreMem(RegClass::FPR, OpSize::i128Bit, Val, Base, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
  }

  void EmitStopExit(IREmitter& E) {
    E._ExitFunction(OpSize::i64Bit, E._InlineConstant(StopRIP), BranchHint::None, E.Invalid(), E.Invalid());
  }
};
} // namespace

TEST_CASE("RA direct-to-SRA fill and remat eliminates move and pairs fills", "[RaJitArm64Opt][RA]") {
  SECTION("Consecutive spilled FPRs fill directly into FPRFixed and pair") {
    RAHarness H;
    auto& E = H.Emit;
    auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto V0 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(0), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto V1 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto V2 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(32), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto V3 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(48), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    // Keep V2 and V3 live across the SRA stores so V0 and V1 are guaranteed to spill under FPRs=2.
    auto Sum23 = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, V2, V3);
    E._StoreMem(RegClass::FPR, OpSize::i128Bit, Sum23, Base, E._InlineConstant(64), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    // Store spilled V0, V1 directly into SRA FPRFixed(0) and FPRFixed(1).
    auto St0 = E._StoreRegister(V0, OpSize::i128Bit);
    St0.Node->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    auto St1 = E._StoreRegister(V1, OpSize::i128Bit);
    St1.Node->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;

    H.RunRA(/*GPRs=*/2, /*FPRs=*/2);
    const auto S = H.Summarize();
    CHECK(S.StoreRegs == 0);
    CHECK((S.DirectSRAFills + S.DirectSRAFillPairs) > 0);
  }

  SECTION("Direct-to-SRA fill works safely when value stays live after StoreRegister") {
    RAHarness H;
    auto& E = H.Emit;
    auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto V0 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(0), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto V1 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto V2 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(32), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto Sum12 = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, V1, V2);
    E._StoreMem(RegClass::FPR, OpSize::i128Bit, Sum12, Base, E._InlineConstant(48), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    // V0 is spilled, stored to FPRFixed(2), AND used again afterwards.
    auto St0 = E._StoreRegister(V0, OpSize::i128Bit);
    St0.Node->Reg = PhysicalRegister(RegClass::FPRFixed, 2).Raw;
    auto Again = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, V0, V0);
    E._StoreMem(RegClass::FPR, OpSize::i128Bit, Again, Base, E._InlineConstant(64), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    H.RunRA(/*GPRs=*/2, /*FPRs=*/2);
    const auto S = H.Summarize();
    CHECK(S.StoreRegs == 0);
    CHECK(S.DirectSRAFills >= 1);
  }

  SECTION("Direct-to-SRA constant rematerialization under full GPR pressure avoids spills and moves") {
    RAHarness H;
    auto& E = H.Emit;
    auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto C0 = E._Constant(0x1122ULL);
    auto G1 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(8), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto G2 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    // Keep G1 and G2 live across the store of C0 so all 2 dynamic GPRs are occupied.
    auto St0 = E._StoreRegister(C0, OpSize::i64Bit);
    St0.Node->Reg = PhysicalRegister(RegClass::GPRFixed, 3).Raw;
    auto Sum = E._Add(OpSize::i64Bit, G1, G2);
    E._StoreMem(RegClass::GPR, OpSize::i64Bit, Sum, Base, E._InlineConstant(24), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    H.RunRA(/*GPRs=*/2, /*FPRs=*/2);
    const auto S = H.Summarize();
    CHECK(S.SpillSlots == 0);
    CHECK(S.StoreRegs == 0);
  }
}

TEST_CASE("RA EvictSRAReg drops remat and spills directly from SRA without move", "[RaJitArm64Opt][RA]") {
  SECTION("Evicting rematerializable SRA occupant under full dynamic pressure emits zero spills") {
    RAHarness H;
    auto& E = H.Emit;
    auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto C0 = E._Constant(0x55AAULL);
    // Store C0 to GPRFixed(1) while keeping C0 live later; C0 now lives in GPRFixed(1).
    auto StC = E._StoreRegister(C0, OpSize::i64Bit);
    StC.Node->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    // Occupy all 2 dynamic GPRs with live non-rematerializable loads.
    auto G1 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(8), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto G2 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    // Overwrite GPRFixed(1) with G1 -> triggers EvictSRAReg(GPRFixed(1)) while all dynamic GPRs are busy!
    auto StNew = E._StoreRegister(G1, OpSize::i64Bit);
    StNew.Node->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    // Use G2 and C0 later.
    auto Final = E._Add(OpSize::i64Bit, G2, C0);
    E._StoreMem(RegClass::GPR, OpSize::i64Bit, Final, Base, E._InlineConstant(24), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    H.RunRA(/*GPRs=*/2, /*FPRs=*/2);
    const auto S = H.Summarize();
    CHECK(S.SpillSlots == 0);
    CHECK(S.BFEs == 0);
  }

  SECTION("Evicting furthest-use non-remat SRA occupant spills directly from SRA") {
    RAHarness H;
    auto& E = H.Emit;
    auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto Old = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    // Load two near-use dynamic GPRs so Available GPRs == 0.
    auto Near1 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(8), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto Near2 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    // Overwrite GPRFixed(1) with an unrelated load from GPRFixed(2) -> forces EvictSRAReg(GPRFixed(1))!
    auto Replacement = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
    auto St = E._StoreRegister(Replacement, OpSize::i64Bit);
    St.Node->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    // Use Near1 and Near2 immediately so Old has strictly furthest next use.
    auto NearSum = E._Add(OpSize::i64Bit, Near1, Near2);
    E._StoreMem(RegClass::GPR, OpSize::i64Bit, NearSum, Base, E._InlineConstant(24), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    // Use Old much later.
    auto Far = E._Add(OpSize::i64Bit, Old, Base);
    E._StoreMem(RegClass::GPR, OpSize::i64Bit, Far, Base, E._InlineConstant(32), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    H.RunRA(/*GPRs=*/2, /*FPRs=*/2);
    const auto S = H.Summarize();
    CHECK(S.DirectSRASpills >= 1);
    CHECK(S.BFEs == 0);
  }
}

TEST_CASE("RA remat tiering prefers keeping 4-insn 64-bit constants over 1-insn immediates", "[RaJitArm64Opt][RA]") {
  RAHarness H;
  auto& E = H.Emit;
  auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  auto Cheap = E._Constant(0x42ULL);
  auto Expensive = E._Constant(0x1234'5678'9ABC'DEF0ULL);
  // Use both once first so neither initial OP_CONSTANT is dead before eviction, then force 1 dynamic GPR eviction
  // while GPRs=2 with Cheap having the CLOSER next use than Expensive (so tiering must beat distance!).
  auto U1 = E._StoreMem(RegClass::GPR, OpSize::i64Bit, Cheap, Base, E._InlineConstant(0), OpSize::i64Bit, MemOffsetType::SXTX, 1);
  (void)U1;
  auto U2 = E._StoreMem(RegClass::GPR, OpSize::i64Bit, Expensive, Base, E._InlineConstant(8), OpSize::i64Bit, MemOffsetType::SXTX, 1);
  (void)U2;
  auto Live = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
  // Consume Live immediately so it frees its GPR before T1; only 1 eviction occurs (at Live).
  E._StoreMem(RegClass::GPR, OpSize::i64Bit, Live, Base, E._InlineConstant(24), OpSize::i64Bit, MemOffsetType::SXTX, 1);
  // Cheap is used FIRST (closer), Expensive is used SECOND (further): use Mul (never inlines constants)
  // so tiering must beat distance and evict Cheap (Immediate) while keeping Expensive (DirectLoad).
  auto T1 = E._Mul(OpSize::i64Bit, Cheap, Base);
  auto T2 = E._Mul(OpSize::i64Bit, T1, Expensive);
  E._StoreMem(RegClass::GPR, OpSize::i64Bit, T2, Base, E._InlineConstant(32), OpSize::i64Bit, MemOffsetType::SXTX, 1);

  H.RunRA(/*GPRs=*/2, /*FPRs=*/2);
  const auto S = H.Summarize();
  CHECK(S.SpillSlots == 0);
  uint32_t CheapCount = 0;
  uint32_t ExpensiveCount = 0;
  auto View = H.Emit.ViewIR();
  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
      if (IROp->Op == OP_CONSTANT) {
        const uint64_t Val = IROp->C<IROp_Constant>()->Constant;
        if (Val == 0x42ULL) {
          ++CheapCount;
        } else if (Val == 0x1234'5678'9ABC'DEF0ULL) {
          ++ExpensiveCount;
        }
      }
    }
  }
  CHECK(ExpensiveCount == 1);
  CHECK(CheapCount == 2);
}

TEST_CASE("RA KillMove 32-bit BFE elision and aliasing/tied coalescing", "[RaJitArm64Opt][RA]") {
  SECTION("32-bit BFE killed before UMULL/SMULL/BFE32/SBFE32/FINDMSB32/MULH32/UMULH32, kept for >32-bit BFE") {
    RAHarness H;
    auto& E = H.Emit;
    auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto A = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(0), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto B = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(8), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    // Each 32-bit BFE is immediately followed by its consumer with its result dead after the consumer so
    // KillMove coalesces PhysicalRegister(LastNode) == PhysicalRegister(CodeNode) and elides the BFE.
    auto A32 = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto Um = E._UMull(A32, B);

    auto A32_2 = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto Sm = E._SMull(A32_2, B);

    // Emit raw OP_BFE/OP_SBFE via IREmitterBase so emission-time Bfe-of-Bfe folding does not
    // bypass the 32-bit BFE consumers before RAHarness::RunRA tests KillMove elision.
    auto A32_3 = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto BfeSub = E.IREmitterBase::_Bfe(OpSize::i32Bit, 12, 4, A32_3);

    auto A32_4 = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto SbfeSub = E.IREmitterBase::_Sbfe(OpSize::i32Bit, 12, 4, A32_4);

    auto A32_5 = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto Msb = E._FindMSB(OpSize::i32Bit, A32_5);

    auto A32_6 = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto Mh = E._MulH(OpSize::i32Bit, A32_6, B);

    auto A32_7 = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto Umh = E._UMulH(OpSize::i32Bit, A32_7, B);

    // Negative test: i64 BFE reading bits [8..39] crosses bit 32, so the 32-bit zero-extension MUST NOT be killed!
    auto A32_Keep = E._Bfe(OpSize::i64Bit, 32, 0, A);
    auto Bfe64Cross = E._Bfe(OpSize::i64Bit, 32, 8, A32_Keep);

    auto Acc = E._Add(OpSize::i64Bit, Um, Sm);
    Acc = E._Add(OpSize::i64Bit, Acc, BfeSub);
    Acc = E._Add(OpSize::i64Bit, Acc, SbfeSub);
    Acc = E._Add(OpSize::i64Bit, Acc, Msb);
    Acc = E._Add(OpSize::i64Bit, Acc, Mh);
    Acc = E._Add(OpSize::i64Bit, Acc, Umh);
    Acc = E._Add(OpSize::i64Bit, Acc, Bfe64Cross);
    // Keep B live past Umh so freeing B does not steal a lower register bit from A32_7.
    Acc = E._Add(OpSize::i64Bit, Acc, B);
    E._StoreMem(RegClass::GPR, OpSize::i64Bit, Acc, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    H.RunRA(/*GPRs=*/12, /*FPRs=*/4);

    // Only A32_Keep should remain among 32-bit zero-extending BFEs (lsb=0, width=32).
    uint32_t ZeroExt32Left = 0;
    auto View = H.Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_BFE) {
          const auto* Op = IROp->C<IROp_Bfe>();
          if (Op->lsb == 0 && Op->Width == 32) {
            ++ZeroExt32Left;
          }
        }
      }
    }
    CHECK(ZeroExt32Left == 1);
  }

  SECTION("VSha256U1 coalesces Dst with Src0 and VStringEqualOrdered avoids Inv2 aliasing") {
    RAHarness H;
    auto& E = H.Emit;
    auto Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    // Load V1 before V0 so V1 occupies FPR(0) and V0 occupies FPR(1); VSha256U1 must coalesce
    // Dst with tied Src0 (V0 -> FPR(1)) instead of picking lowest-free FPR(0).
    auto V1 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(0), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto V0 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto V2 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(32), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto Sha = E._VSha256U1(V0, V1, V2);
    E._StoreMem(RegClass::FPR, OpSize::i128Bit, Sha, Base, E._InlineConstant(48), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    // Load GPR Inv2 before GPR Inv1 so Inv2 occupies GPR(0); VStringEqualOrdered must avoid
    // aliasing Dst with Inv2 (Args[3] -> GPR(0)) and pick a different GPR instead.
    auto S1 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(64), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto S2 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(80), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto Inv2 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(96), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto Inv1 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, E._InlineConstant(104), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto Ord = E._VStringEqualOrdered(OpSize::i8Bit, S1, S2, Inv1, Inv2);
    E._StoreMem(RegClass::GPR, OpSize::i64Bit, Ord, Base, E._InlineConstant(112), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    H.RunRA(/*GPRs=*/6, /*FPRs=*/6);
    bool SawSha = false;
    bool SawOrd = false;
    auto View = H.Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_VSHA256U1) {
          SawSha = true;
          CHECK(PhysicalRegister(CodeNode) == PhysicalRegister(IROp->Args[0]));
        } else if (IROp->Op == OP_VSTRINGEQUALORDERED) {
          SawOrd = true;
          CHECK(PhysicalRegister(CodeNode) != PhysicalRegister(IROp->Args[3]));
        }
      }
    }
    CHECK(SawSha);
    CHECK(SawOrd);
  }
}

TEST_CASE("KillMove 32-bit BFE execution ignores upper 32-bit garbage", "[RaJitArm64Opt][Exec]") {
  RaJitTestEnv Env;
  auto Block = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
    auto A = Env.LoadInGPR(E, Base, 0);
    auto B = Env.LoadInGPR(E, Base, 1);

    auto Um = E._UMull(E._Bfe(OpSize::i64Bit, 32, 0, A), E._Bfe(OpSize::i64Bit, 32, 0, B));
    auto Sm = E._SMull(E._Bfe(OpSize::i64Bit, 32, 0, A), E._Bfe(OpSize::i64Bit, 32, 0, B));
    auto BfeSub = E._Bfe(OpSize::i32Bit, 12, 4, E._Bfe(OpSize::i64Bit, 32, 0, A));
    auto SbfeSub = E._Sbfe(OpSize::i32Bit, 12, 4, E._Bfe(OpSize::i64Bit, 32, 0, A));
    auto Msb = E._FindMSB(OpSize::i32Bit, E._Bfe(OpSize::i64Bit, 32, 0, A));
    auto Mh = E._MulH(OpSize::i32Bit, E._Bfe(OpSize::i64Bit, 32, 0, A), E._Bfe(OpSize::i64Bit, 32, 0, B));
    auto Umh = E._UMulH(OpSize::i32Bit, E._Bfe(OpSize::i64Bit, 32, 0, A), E._Bfe(OpSize::i64Bit, 32, 0, B));
    // Negative case: bits [8..39] MUST observe zeroed upper 32 bits from the 32-bit BFE!
    auto Bfe64Cross = E._Bfe(OpSize::i64Bit, 32, 8, E._Bfe(OpSize::i64Bit, 32, 0, A));

    Env.StoreOutGPR(E, Base, 0, Um);
    Env.StoreOutGPR(E, Base, 1, Sm);
    Env.StoreOutGPR(E, Base, 2, BfeSub);
    Env.StoreOutGPR(E, Base, 3, SbfeSub);
    Env.StoreOutGPR(E, Base, 4, Msb);
    Env.StoreOutGPR(E, Base, 5, Mh);
    Env.StoreOutGPR(E, Base, 6, Umh);
    Env.StoreOutGPR(E, Base, 7, Bfe64Cross);
    Env.EmitStopExit(E);
  });

  // Poison upper 32 bits of both inputs!
  const uint64_t RawA = 0xDEAD'BEEF'8000'F853ULL;
  const uint64_t RawB = 0xCAFE'BABE'7FFF'1235ULL;
  const uint32_t A32 = static_cast<uint32_t>(RawA);
  const uint32_t B32 = static_cast<uint32_t>(RawB);
  Env.IO->InGPR[0] = RawA;
  Env.IO->InGPR[1] = RawB;
  Env.RunDirectIR(Block);

  CHECK(Env.IO->OutGPR[0] == (static_cast<uint64_t>(A32) * static_cast<uint64_t>(B32)));
  CHECK(Env.IO->OutGPR[1] ==
        static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(A32)) * static_cast<int64_t>(static_cast<int32_t>(B32))));
  CHECK(static_cast<uint32_t>(Env.IO->OutGPR[2]) == ((A32 >> 4) & 0xFFFU));
  const int32_t ExpectedSbfe = (static_cast<int32_t>((A32 >> 4) << 20)) >> 20;
  CHECK(static_cast<uint32_t>(Env.IO->OutGPR[3]) == static_cast<uint32_t>(ExpectedSbfe));
  CHECK(static_cast<uint32_t>(Env.IO->OutGPR[4]) == 31U);
  const int64_t SignedProd = static_cast<int64_t>(static_cast<int32_t>(A32)) * static_cast<int64_t>(static_cast<int32_t>(B32));
  CHECK(static_cast<uint32_t>(Env.IO->OutGPR[5]) == static_cast<uint32_t>(static_cast<uint64_t>(SignedProd) >> 32));
  const uint64_t UnsignedProd = static_cast<uint64_t>(A32) * static_cast<uint64_t>(B32);
  CHECK(static_cast<uint32_t>(Env.IO->OutGPR[6]) == static_cast<uint32_t>(UnsignedProd >> 32));
  // Because A32_Keep zero-extended to 32 bits, bits [32..39] MUST be 0 (not 0xEF from RawA)!
  CHECK(Env.IO->OutGPR[7] == (static_cast<uint64_t>(A32) >> 8));
}

TEST_CASE("Op_Unhandled dead LR, Func reload, and VTMP1 forwarding/passthrough", "[RaJitArm64Opt][JIT][Exec]") {
  SECTION("Dead LR & Func elision + VTMP1 passthrough across unary/binary/squaring/Src2/live-after chains") {
    RaJitTestEnv Env;
    auto Block = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto A64 = Env.LoadInF64(E, Base, 0);
      auto B64 = Env.LoadInF64(E, Base, 1);
      auto C64 = Env.LoadInF64(E, Base, 2);
      auto D64 = Env.LoadInF64(E, Base, 3);

      // 1. Unary-to-unary + binary Src1 passthrough:
      //    F80CVTTO(A64) -> F80SQRT -> F80ADD(prev, F80CVTTO(B64)) -> F80CVT(f64)
      auto A80 = E._F80CVTTo(A64, OpSize::i64Bit);
      auto B80 = E._F80CVTTo(B64, OpSize::i64Bit);
      auto C80 = E._F80CVTTo(C64, OpSize::i64Bit);
      auto D80 = E._F80CVTTo(D64, OpSize::i64Bit);

      auto SqrtA = E._F80SQRT(A80);
      auto RndA = E._F80Round(SqrtA);
      auto AddAB = E._F80Add(RndA, B80);
      Env.StoreOutF64(E, Base, 0, E._F80CVT(OpSize::i64Bit, AddAB));

      // 2. Binary Src2 deferred passthrough (non-commutative SUB and DIV!):
      //    T = F80Add(A80, B80); U = F80Sub(C80, T); V = F80Div(D80, U)
      auto SumAB = E._F80Add(A80, B80);
      auto SubC = E._F80Sub(C80, SumAB);
      auto DivD = E._F80Div(D80, SubC);
      Env.StoreOutF64(E, Base, 1, E._F80CVT(OpSize::i64Bit, DivD));

      // 3. Binary Src1 == Src2 == Dst squaring passthrough:
      //    S = F80Add(A80, C80); S2 = F80Mul(S, S)
      auto SumAC = E._F80Add(A80, C80);
      auto Squared = E._F80Mul(SumAC, SumAC);
      Env.StoreOutF64(E, Base, 2, E._F80CVT(OpSize::i64Bit, Squared));

      // 4. Non-deferred VTMP1 reuse when Dst stays live after Op2:
      //    Keep = F80Add(A80, B80); Prod = F80Mul(Keep, C80); Final = F80Sub(Prod, Keep)
      auto Keep = E._F80Add(A80, B80);
      auto Prod = E._F80Mul(Keep, C80);
      auto Final = E._F80Sub(Prod, Keep);
      Env.StoreOutF64(E, Base, 3, E._F80CVT(OpSize::i64Bit, Final));

      // 5. F32 round-trip through VTMP1.S(): F80CVT(f32) -> F80CVTTo(f32) -> F80CVT(f32)
      auto AsF32 = E._F80CVT(OpSize::i32Bit, A80);
      auto BackF80 = E._F80CVTTo(AsF32, OpSize::i32Bit);
      Env.StoreOutF32(E, Base, 0, E._F80CVT(OpSize::i32Bit, BackF80));

      Env.EmitStopExit(E);
    });

#ifdef VIXL_DISASSEMBLER
    // LR is never live across any of the F80 ops -> ZERO LR spill/fill!
    CHECK(CountContaining(Block.Disasm, "str x30, [sp, #-16]!") == 0);
    CHECK(CountContaining(Block.Disasm, "ldr x30, [sp], #16") == 0);
    // All ops are inline F80 converters or fast ARM64 F80 handlers -> ZERO TMP4 (x4) Func loads!
    CHECK(CountContaining(Block.Disasm, "ldr x4, [x28") == 0);
    // Verify squaring emits mov v1.16b, v0.16b directly from VTMP1!
    CHECK(CountContaining(Block.Disasm, "mov v1.16b, v0.16b") >= 1);
#endif

    // Normal finite inputs (fast ARM64 F80 path)
    Env.IO->InF64[0] = 9.0;
    Env.IO->InF64[1] = 2.5;
    Env.IO->InF64[2] = 20.0;
    Env.IO->InF64[3] = 85.0;
    Env.RunDirectIR(Block);

    CHECK(Env.IO->OutF64[0] == 5.5);   // round(sqrt(9.0)) + 2.5 = 3.0 + 2.5
    CHECK(Env.IO->OutF64[1] == 10.0);  // 85.0 / (20.0 - (9.0 + 2.5)) = 85.0 / 8.5 = 10.0
    CHECK(Env.IO->OutF64[2] == 841.0); // (9.0 + 20.0)^2 = 29^2 = 841
    CHECK(Env.IO->OutF64[3] == 218.5); // (11.5 * 20.0) - 11.5 = 230.0 - 11.5 = 218.5
    CHECK(Env.IO->OutF32[0] == 9.0f);

    // Special values (Inf / NaN / subnormal -> exercises EmitF80Fallback slow path without caller ldr TMP4!)
    Env.IO->InF64[0] = 1e-308;
    Env.IO->InF64[1] = std::numeric_limits<double>::infinity();
    Env.IO->InF64[2] = 4.0;
    Env.IO->InF64[3] = 16.0;
    Env.RunDirectIR(Block);
    CHECK(std::isinf(Env.IO->OutF64[0]));
    CHECK(Env.IO->OutF64[1] == 0.0);      // 16.0 / (4.0 - +inf) = -0.0
    CHECK(std::isnan(Env.IO->OutF64[3])); // (+inf * 4.0) - +inf = NaN
  }

  SECTION("Live x30 (LR) across Op_Unhandled is saved and restored bit-exact") {
    RaJitTestEnv Env;
    // Keep 12 dynamic GPRs simultaneously live across F80Add + F80CVTTo so RA MUST allocate x30 (lr) to one of them!
    auto Block = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      std::array<OrderedNode*, 12> LiveG {};
      for (size_t i = 0; i < LiveG.size(); ++i) {
        LiveG[i] = Env.LoadInGPR(E, Base, i);
      }
      auto A80 = E._F80CVTTo(Env.LoadInF64(E, Base, 0), OpSize::i64Bit);
      auto B80 = E._F80CVTTo(Env.LoadInF64(E, Base, 1), OpSize::i64Bit);
      auto Sum80 = E._F80Add(A80, B80);
      auto IntRes = E._F80CVTInt(OpSize::i64Bit, Sum80, false);
      Env.StoreOutGPR(E, Base, 12, IntRes);
      for (size_t i = 0; i < LiveG.size(); ++i) {
        Env.StoreOutGPR(E, Base, i, LiveG[i]);
      }
      Env.EmitStopExit(E);
    });

#ifdef VIXL_DISASSEMBLER
    // Because 12 dynamic GPRs exceed the non-LR dynamic pool, LR MUST be saved & restored around the fallback calls!
    CHECK(CountContaining(Block.Disasm, "str x30, [sp, #-16]!") >= 1);
    CHECK(CountContaining(Block.Disasm, "ldr x30, [sp], #16") >= 1);
#endif

    for (size_t i = 0; i < 12; ++i) {
      Env.IO->InGPR[i] = 0x1000'0000'0000'0001ULL * (i + 1);
    }
    Env.IO->InF64[0] = 17.0;
    Env.IO->InF64[1] = 25.0;
    Env.RunDirectIR(Block);

    CHECK(Env.IO->OutGPR[12] == 42ULL);
    for (size_t i = 0; i < 12; ++i) {
      CHECK(Env.IO->OutGPR[i] == 0x1000'0000'0000'0001ULL * (i + 1));
    }
  }

  SECTION("Op_Unhandled writing its own integer result directly into LR skips LR save and returns bit-exact value") {
    RaJitTestEnv Env;
    auto Block = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto A80 = E._F80CVTTo(Env.LoadInF64(E, Base, 0), OpSize::i64Bit);
      auto IntRes = E._F80CVTInt(OpSize::i64Bit, A80, false);
      Env.StoreOutGPR(E, Base, 0, IntRes);
      Env.EmitStopExit(E);
    });

    Env.IO->InF64[0] = 123456.0;
    Env.RunDirectIR(Block);
    CHECK(Env.IO->OutGPR[0] == 123456ULL);
  }
}

TEST_CASE("Op_Unhandled inline F80 converters preserve LazyAFP state", "[RaJitArm64Opt][JIT]") {
  HostCfg Cfg {};
  Cfg.SupportsAFP = true;
  Cfg.LazyAFP = true;
  RaJitTestEnv Env(Cfg, /*EnableExec=*/false, /*EnableDisasm=*/true);

  auto Block = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
    auto V0 = Env.LoadInVec(E, Base, 0);
    auto V1 = Env.LoadInVec(E, Base, 1);
    // First AFP-requiring scalar FP op establishes BlockAFPEnsured = true.
    auto Add1 = E._VFAddScalarInsert(OpSize::i128Bit, OpSize::i64Bit, V0, V1, false);
    // Pure inline ARM64 F80 converters must NOT invalidate BlockAFPEnsured!
    auto AsF80 = E._F80CVTTo(Add1, OpSize::i64Bit);
    auto IntVal = Env.LoadInGPR(E, Base, 0);
    auto IntF80 = E._F80CVTToInt(IntVal, OpSize::i32Bit);
    // Second AFP-requiring scalar FP op should reuse BlockAFPEnsured without a second AFPActive check.
    auto Add2 = E._VFAddScalarInsert(OpSize::i128Bit, OpSize::i64Bit, Add1, V1, false);
    Env.StoreOutVec(E, Base, 0, Add2);
    Env.StoreOutVec(E, Base, 1, AsF80);
    Env.StoreOutVec(E, Base, 2, IntF80);
    Env.EmitStopExit(E);
  });

#ifdef VIXL_DISASSEMBLER
  const auto AFPCheckNeedle = fextl::fmt::format("#{}", offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  // Only ONE lazy-AFP guard at the first VFAddScalarInsert, NOT re-checked after F80CVTTo / F80CVTToInt!
  CHECK(CountContaining(Block.Disasm, AFPCheckNeedle) == 1);
#else
  (void)Block;
#endif
}

TEST_CASE("High-pressure guest execution preserves SRA, spills, and indirect jump", "[RaJitArm64Opt][Exec]") {
  RaJitTestEnv Env;

  SECTION("Indirect jump (jmp rax) executes cleanly with compact L1 cold stub") {
    // Guest code:
    //   0: lea rax, [rip + 7]   ; target = CodeBuf + 14
    //   7: mov rcx, 0x1234
    //  14: jmp rax (actually placed right before target)
    // Simpler:
    //   0: 48 8d 05 09 00 00 00  lea rax, [rip + 9]  ; target = 7 + 9 = 16
    //   7: 48 c7 c1 34 12 00 00  mov rcx, 0x1234
    //  14: ff e0                 jmp rax
    //  16: 48 83 c1 08           add rcx, 8
    //  20: c3                    ret
    auto Disasm = Env.CompileGuestBytes({
      0x48, 0x8D, 0x05, 0x09, 0x00, 0x00, 0x00, 0x48, 0xC7, 0xC1, 0x34, 0x12, 0x00, 0x00, 0xFF, 0xE0, 0x48, 0x83, 0xC1, 0x08, 0xC3,
    });
    (void)Disasm;

    Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
    Env.CTX->ExecuteThread(Env.Thread);
    const uint64_t FinalRIP = Env.Thread->CurrentFrame->State.rip;
    const uint64_t StartRIP = reinterpret_cast<uint64_t>(Env.CodeBuf);
    CHECK((FinalRIP == StartRIP || FinalRIP == StartRIP + 16 || FinalRIP == Env.StopRIP));
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == 0x123CULL);
  }

  SECTION("High FPR spill + SRA store/evict execution produces bit-exact results") {
    auto Block = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      std::array<OrderedNode*, 8> V {};
      for (size_t i = 0; i < V.size(); ++i) {
        V[i] = Env.LoadInVec(E, Base, i);
      }
      // Compute 12 live 128-bit intermediates to force FPR spilling + direct-to-SRA stores + SRA eviction.
      std::array<OrderedNode*, 12> Live {};
      for (size_t i = 0; i < Live.size(); ++i) {
        Live[i] = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, V[i % 8], V[(i + 3) % 8]);
      }
      const auto FPRRegSize =
        (Env.Impl()->HostFeatures.SupportsAVX() && Env.Impl()->HostFeatures.SupportsSVE256()) ? OpSize::i256Bit : OpSize::i128Bit;
      // Store several into FPRFixed SRA regs while keeping them live afterwards.
      for (size_t i = 0; i < 4; ++i) {
        auto St = E._StoreRegister(Live[i], FPRRegSize);
        St.Node->Reg = PhysicalRegister(RegClass::FPRFixed, static_cast<uint8_t>(i)).Raw;
      }
      // Overwrite those SRA regs while old values remain live (triggers EvictSRAReg under pressure!).
      for (size_t i = 0; i < 4; ++i) {
        auto St = E._StoreRegister(Live[i + 4], FPRRegSize);
        St.Node->Reg = PhysicalRegister(RegClass::FPRFixed, static_cast<uint8_t>(i)).Raw;
      }
      // Combine all 12 values into OutVec[0..3].
      for (size_t i = 0; i < 4; ++i) {
        auto A = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, Live[i], Live[i + 4]);
        auto B = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, A, Live[i + 8]);
        Env.StoreOutVec(E, Base, i, B);
      }
      Env.EmitStopExit(E);
    });

    for (size_t i = 0; i < 8; ++i) {
      const uint32_t BaseVal = static_cast<uint32_t>((i + 1) * 100);
      uint32_t Lanes[4] {BaseVal + 1, BaseVal + 2, BaseVal + 3, BaseVal + 4};
      std::memcpy(Env.IO->InVec[i].data(), Lanes, sizeof(Lanes));
    }
    Env.RunDirectIR(Block);

    auto GetInLane = [&](size_t VecIdx, size_t Lane) -> uint32_t {
      uint32_t Lanes[4];
      std::memcpy(Lanes, Env.IO->InVec[VecIdx].data(), sizeof(Lanes));
      return Lanes[Lane];
    };
    for (size_t i = 0; i < 4; ++i) {
      uint32_t Got[4];
      std::memcpy(Got, Env.IO->OutVec[i].data(), sizeof(Got));
      for (size_t l = 0; l < 4; ++l) {
        const uint32_t L0 = GetInLane(i % 8, l) + GetInLane((i + 3) % 8, l);
        const uint32_t L1 = GetInLane((i + 4) % 8, l) + GetInLane((i + 7) % 8, l);
        const uint32_t L2 = GetInLane((i + 8) % 8, l) + GetInLane((i + 11) % 8, l);
        CHECK(Got[l] == (L0 + L1 + L2));
      }
    }
  }
}
