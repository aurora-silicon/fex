// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IR.h"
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
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

namespace {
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

struct OpCounts {
  uint32_t SpillSlots {};
  uint32_t Spills {};
  uint32_t SpillPairs {};
  uint32_t Fills {};
  uint32_t FillPairs {};
  uint32_t VectorImms {};
  uint32_t NamedConsts {};
  uint32_t LoadCtx {};
  uint32_t LoadCtxPairs {};
  uint32_t StoreCtx {};
  uint32_t StoreCtxPairs {};
  uint32_t LoadMem {};
  uint32_t LoadMemPairs {};
  uint32_t StoreMem {};
  uint32_t StoreMemPairs {};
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

  void RunRA(uint32_t GPRs = 2, uint32_t FPRs = 2, bool SlowVectorPairLoads = false, bool SupportsSVE256 = false, bool Validate = true) {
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
    if (Validate) {
      auto Validator = Validation::CreateIRValidation();
      Validator->Run(&Emit);
    }
#else
    (void)Validate;
#endif
  }

  OpCounts CountOps() {
    OpCounts C {};
    auto View = Emit.ViewIR();
    C.SpillSlots = View.GetHeader()->SpillSlots;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        switch (IROp->Op) {
        case OP_SPILLREGISTER: ++C.Spills; break;
        case OP_SPILLREGISTERPAIR: ++C.SpillPairs; break;
        case OP_FILLREGISTER: ++C.Fills; break;
        case OP_FILLREGISTERPAIR: ++C.FillPairs; break;
        case OP_VECTORIMM: ++C.VectorImms; break;
        case OP_LOADNAMEDVECTORCONSTANT: ++C.NamedConsts; break;
        case OP_LOADCONTEXT: ++C.LoadCtx; break;
        case OP_LOADCONTEXTPAIR: ++C.LoadCtxPairs; break;
        case OP_STORECONTEXT: ++C.StoreCtx; break;
        case OP_STORECONTEXTPAIR: ++C.StoreCtxPairs; break;
        case OP_LOADMEM: ++C.LoadMem; break;
        case OP_LOADMEMPAIR: ++C.LoadMemPairs; break;
        case OP_STOREMEM: ++C.StoreMem; break;
        case OP_STOREMEMPAIR: ++C.StoreMemPairs; break;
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

struct Arm64MemSummary {
  std::array<size_t, 2> StackStrNarrow {};
  std::array<size_t, 2> StackLdrNarrow {};
  size_t StackStpQ {};
  size_t StackLdpQ {};
  size_t StackStrQ {};
  size_t StackLdrQ {};
};

struct ExecEnv {
  size_t PageSize {};
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  uint8_t* Mem {};
  size_t CodeCursor {};

  explicit ExecEnv(bool SlowVectorPairLoads = false, bool EnableSVE256 = false) {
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
    HostFeatures.HasSlowVectorPairLoads = SlowVectorPairLoads;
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
    std::memset(Mem + PageSize, 0, PageSize * 3);
    StopRIP = reinterpret_cast<uint64_t>(Mem + PageSize + PageSize - 64);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~ExecEnv() {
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

  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(Mem + PageSize + PageSize / 2);
  }

  uint64_t StageCode(const fextl::vector<uint8_t>& Bytes) {
    const size_t SlotSize = ((Bytes.size() + 63) / 64) * 64;
    REQUIRE(SlotSize <= PageSize);
    if (CodeCursor + SlotSize > PageSize) {
      CTX->ClearCodeCache(Thread);
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
      CodeCursor = 0;
      std::memset(Mem, 0xCC, PageSize);
    }
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += SlotSize;
    std::memset(Dst, 0xCC, SlotSize);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  Arm64MemSummary CompileAndAnalyze(const fextl::vector<uint8_t>& Bytes, uint64_t* OutGuestRIP = nullptr) {
    const uint64_t RIP = StageCode(Bytes);
    if (OutGuestRIP) {
      *OutGuestRIP = RIP;
    }
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 512, false, false);
    const auto Compiled = Impl()->CompileCode(Thread, RIP, 512);
    REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);

    Arm64MemSummary S {};
    for (const uint32_t W : InstructionsUntilExit(Compiled.CompiledCode, RIP)) {
      const uint8_t Rn = static_cast<uint8_t>((W >> 5) & 0x1FU);
      if (Rn == 31) {
        if ((W & 0xBFC00000U) == 0x3D000000U) {
          ++S.StackStrNarrow[W >> 30]; // str b/h
        } else if ((W & 0xBFC00000U) == 0x3D400000U) {
          ++S.StackLdrNarrow[W >> 30]; // ldr b/h
        } else if ((W & 0xFFC00000U) == 0xAD000000U) {
          ++S.StackStpQ;
        } else if ((W & 0xFFC00000U) == 0xAD400000U) {
          ++S.StackLdpQ;
        } else if ((W & 0xFFC00000U) == 0x3D800000U || (W & 0xFFE00C00U) == 0x3C800000U) {
          ++S.StackStrQ;
        } else if ((W & 0xFFC00000U) == 0x3DC00000U || (W & 0xFFE00C00U) == 0x3CC00000U) {
          ++S.StackLdrQ;
        }
      }
    }
    // Execute the exact block inspected above, including any spills introduced by forwarding.
    Thread->LookupCache->AddBlockMapping(Thread, RIP, {}, Compiled.CompiledCode.EntryPoints.at(RIP));
    return S;
  }

  void PrepareGuestState(uint64_t GuestRIP) {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(State.flags, 0, sizeof(State.flags));
    std::memset(&State.xmm, 0, sizeof(State.xmm));
    std::memset(State.avx_high, 0, sizeof(State.avx_high));

    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    State.gregs[FEXCore::X86State::REG_RSP] = SP;
    State.rip = GuestRIP;
  }
};

void AppendVpmaddwdYmm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // 3-byte VEX: 66 0F F5 /r (VEX.256.66.0F.WIG F5 /r)
  const uint8_t R = Dst >= 8 ? 0 : 1;
  const uint8_t B = Src2 >= 8 ? 0 : 1;
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>((R << 7) | (1U << 6) | (B << 5) | 0x01));
  Out.push_back(static_cast<uint8_t>(((~Src1 & 0xFU) << 3) | 0x05));
  Out.push_back(0xF5);
  Out.push_back(static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src2 & 7)));
}
} // namespace

TEST_CASE("RegisterAllocOpt - Goal 1: OP_VECTORIMM and immediate LoadNamedVectorConstant rematerialize") {
  SECTION("OP_VECTORIMM rematerializes with zero spill slots") {
    RAHarness H;
    auto Imm = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0x5A, 0, false);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, 0x3000);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V2, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Imm, 0x3040);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 0);
    REQUIRE(C.Spills == 0);
    REQUIRE(C.SpillPairs == 0);
    REQUIRE(C.Fills == 0);
    REQUIRE(C.FillPairs == 0);
    REQUIRE(C.VectorImms == 2);
  }

  SECTION("Immediate CVTMAX named vector constants rematerialize at 128-bit") {
    for (auto Const : {NamedVectorConstant::NAMED_VECTOR_CVTMAX_I32, NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I32,
                       NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I64}) {
      RAHarness H;
      auto Val = H.Emit._LoadNamedVectorConstant(OpSize::i128Bit, Const);
      auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
      auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, 0x3000);
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V2, 0x3020);
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Val, 0x3040);

      H.RunRA(2, 2);
      const auto C = H.CountOps();
      REQUIRE(C.SpillSlots == 0);
      REQUIRE(C.Spills == 0);
      REQUIRE(C.Fills == 0);
      REQUIRE(C.NamedConsts == 2);
    }
  }

  SECTION("256-bit NAMED_VECTOR_CVTMAX_I64 rematerializes only when SupportsSVE256 is true") {
    for (bool SVE256 : {false, true}) {
      RAHarness H;
      auto Val = H.Emit._LoadNamedVectorConstant(OpSize::i256Bit, NamedVectorConstant::NAMED_VECTOR_CVTMAX_I64);
      auto V1 = H.Emit._LoadContext(OpSize::i256Bit, RegClass::FPR, 0x2000);
      auto V2 = H.Emit._LoadContext(OpSize::i256Bit, RegClass::FPR, 0x2020);
      H.Emit._StoreContext(OpSize::i256Bit, RegClass::FPR, V1, 0x3000);
      H.Emit._StoreContext(OpSize::i256Bit, RegClass::FPR, V2, 0x3020);
      H.Emit._StoreContext(OpSize::i256Bit, RegClass::FPR, Val, 0x3040);

      H.RunRA(2, 2, /*SlowVectorPairLoads=*/false, /*SupportsSVE256=*/SVE256);
      const auto C = H.CountOps();
      if (SVE256) {
        REQUIRE(C.SpillSlots == 0);
        REQUIRE(C.Spills == 0);
        REQUIRE(C.NamedConsts == 2);
      } else {
        REQUIRE(C.SpillSlots == 1);
        REQUIRE(C.Spills == 1);
        REQUIRE(C.NamedConsts == 1);
      }
    }
  }
}

TEST_CASE("RegisterAllocOpt - Goal 1: Block-local LoadContext rematerialization and fail-closed clobber guards") {
  constexpr uint32_t AVXHi0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
  constexpr uint32_t AVXHi1 = offsetof(FEXCore::Core::CPUState, avx_high[1][0]);
  constexpr uint32_t AVXHi2 = offsetof(FEXCore::Core::CPUState, avx_high[2][0]);
  constexpr uint32_t AVXHi4 = offsetof(FEXCore::Core::CPUState, avx_high[4][0]);
  constexpr uint32_t MXCSROff = offsetof(FEXCore::Core::CPUState, mxcsr);
  constexpr uint32_t RIPOff = offsetof(FEXCore::Core::CPUState, rip);
  constexpr uint32_t PFRawOff = offsetof(FEXCore::Core::CPUState, pf_raw);
  constexpr uint32_t DeferredOff = offsetof(FEXCore::Core::CPUState, DeferredSignalRefCount);

  SECTION("Unmodified avx_high and mxcsr rematerialize with zero spill slots") {
    RAHarness H;
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, 0x3000);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V2, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi0, 0x3040);

    auto Mx = H.Emit._LoadContext(OpSize::i32Bit, RegClass::GPR, MXCSROff);
    auto G1 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2100);
    auto G2 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2120);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G1, 0x3100);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G2, 0x3120);
    H.Emit._StoreContext(OpSize::i32Bit, RegClass::GPR, Mx, 0x3140);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 0);
    REQUIRE(C.Spills == 0);
    REQUIRE(C.SpillPairs == 0);
  }

  SECTION("StoreContext to avx_high[0] blocks avx_high[0] while disjoint avx_high[1] still rematerializes") {
    RAHarness H;
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto Hi1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, AVXHi0);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V2, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi0, 0x3040);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi1, 0x3060);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    // Hi0 must spill (1 slot), Hi1 must rematerialize (0 extra slots).
    REQUIRE(C.SpillSlots == 1);
    REQUIRE(C.Spills == 1);
  }

  SECTION("StoreContextPair overlapping avx_high[0..1] blocks both while avx_high[2] still rematerializes") {
    RAHarness H;
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto Hi1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
    auto Hi2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi2);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    H.Emit._StoreContextPair(OpSize::i128Bit, RegClass::FPR, V1, V2, AVXHi0);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi0, 0x3040);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi1, 0x3060);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi2, 0x3080);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 2);
  }

  SECTION("ContextClear overlapping avx_high[0..3] blocks avx_high[0] while disjoint avx_high[4] rematerializes") {
    constexpr uint32_t ClearBase = AVXHi0 & ~63U;
    static_assert(ClearBase <= AVXHi0 && AVXHi0 + 16 <= ClearBase + 64);
    static_assert(AVXHi4 >= ClearBase + 64);

    RAHarness H;
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto Hi4 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi4);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    H.Emit._ContextClear(ClearBase, 64);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, 0x3000);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V2, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi0, 0x3040);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi4, 0x3060);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 1);
  }

  SECTION("Fail-closed clobbers (StoreContextIndexed, FormContextAddress, StoreMem ToContext, Syscall) block avx_high remat") {
    for (int Mode = 0; Mode < 4; ++Mode) {
      RAHarness H;
      auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
      auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
      auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
      auto Idx = H.Emit._Constant(0);
      if (Mode == 0) {
        H.Emit._StoreContextIndexed(V1, Idx, OpSize::i128Bit, AVXHi0, 16, RegClass::FPR);
      } else if (Mode == 1) {
        auto Ptr = H.Emit._FormContextAddress(OpSize::i64Bit, Idx, 16);
        H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Ptr, 0x3100);
      } else if (Mode == 2) {
        H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, Idx, Idx, H.Emit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1, /*ToContext=*/true);
      } else {
        H.Emit._Syscall();
      }
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, 0x3000);
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V2, 0x3020);
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Hi0, 0x3040);

      H.RunRA(2, 2, /*SlowVectorPairLoads=*/false, /*SupportsSVE256=*/false, /*Validate=*/Mode != 3);
      const auto C = H.CountOps();
      REQUIRE(C.SpillSlots >= 1);
    }
  }

  SECTION("Excluded volatile CPUState fields (rip, pf_raw, DeferredSignalRefCount) never rematerialize") {
    for (auto [Off, Sz] :
         std::array<std::pair<uint32_t, OpSize>, 3> {{{RIPOff, OpSize::i64Bit}, {PFRawOff, OpSize::i32Bit}, {DeferredOff, OpSize::i64Bit}}}) {
      RAHarness H;
      auto Val = H.Emit._LoadContext(Sz, RegClass::GPR, Off);
      auto G1 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2000);
      auto G2 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2020);
      H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G1, 0x3000);
      H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G2, 0x3020);
      H.Emit._StoreContext(Sz, RegClass::GPR, Val, 0x3040);

      H.RunRA(2, 2);
      const auto C = H.CountOps();
      REQUIRE(C.SpillSlots == 1);
      REQUIRE(C.Spills == 1);
    }
  }

  SECTION("3-tier eviction priority evicts Immediate before DirectLoad before NonRemat") {
    RAHarness H;
    // 2 FPRs available: define DirectLoad (avx_high[0]), then Immediate (VectorImm),
    // then force 1 eviction with a non-remat load so Immediate is evicted rather than DirectLoad.
    auto Direct = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto Imm = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0x11, 0, false);
    auto NonRemat = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    // Use Direct and NonRemat first, then Imm last: only Imm should have been rematerialized.
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Direct, 0x3000);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, NonRemat, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Imm, 0x3040);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 0);
    REQUIRE(C.VectorImms == 2); // Original + 1 remat
    REQUIRE(C.LoadCtx == 2);    // Direct was kept in reg, NOT reloaded!
  }
}

TEST_CASE("RegisterAllocOpt - Goal 2: 128-bit FPR SpillRegisterPair and FillRegisterPair") {
  auto BuildPressureSpillAndPairFill = [](RAHarness& H) {
    // Load 8 128-bit FPR values with 4 dynamic FPRs, consume Vals[4..7] first so Belady
    // evicts Vals[0..3] to contiguous slots 0..3 (forming SpillRegisterPairs), then consume
    // (Vals[0], Vals[1]) and (Vals[2], Vals[3]) pairwise in binary VAdd ops so RA emits
    // adjacent FillRegisters into distinct registers (forming FillRegisterPairs).
    fextl::vector<Ref> Vals;
    for (int i = 0; i < 8; ++i) {
      Vals.push_back(H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000 + i * 32));
    }
    auto S45 = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Vals[4], Vals[5]);
    auto S67 = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Vals[6], Vals[7]);
    auto S01 = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Vals[0], Vals[1]);
    auto S23 = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Vals[2], Vals[3]);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, S45, 0x3000);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, S67, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, S01, 0x3040);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, S23, 0x3060);
  };

  SECTION("High 128-bit FPR pressure emits SpillRegisterPair and FillRegisterPair") {
    RAHarness H;
    BuildPressureSpillAndPairFill(H);

    H.RunRA(2, 4);
    const auto C = H.CountOps();
    REQUIRE(C.SpillPairs >= 2);
    REQUIRE(C.FillPairs >= 2);
  }

  SECTION("SlowVectorPairLoads suppresses FillRegisterPair while still emitting SpillRegisterPair") {
    RAHarness H;
    BuildPressureSpillAndPairFill(H);

    H.RunRA(2, 4, /*SlowVectorPairLoads=*/true, /*SupportsSVE256=*/false);
    const auto C = H.CountOps();
    REQUIRE(C.SpillPairs >= 2);
    REQUIRE(C.FillPairs == 0);
    REQUIRE(C.Fills >= 4);
  }

  SECTION("SupportsSVE256 suppresses both SpillRegisterPair and FillRegisterPair") {
    RAHarness H;
    BuildPressureSpillAndPairFill(H);

    H.RunRA(2, 4, /*SlowVectorPairLoads=*/false, /*SupportsSVE256=*/true);
    const auto C = H.CountOps();
    REQUIRE(C.SpillPairs == 0);
    REQUIRE(C.FillPairs == 0);
    REQUIRE(C.Spills >= 4);
    REQUIRE(C.Fills >= 4);
  }

  SECTION("Slot offset boundary: MinSlot 63 (offset 1008) pairs while MinSlot 64 (offset 1024) stays single") {
    RAHarness H;
    // Allocate 68 simultaneously live 128-bit FPR values with 2 dynamic FPRs -> slots 0..65 spilled!
    // Slots 62+63 (or 63+64) fit MinSlot <= 63; slots 64+65 have MinSlot == 64 (> 63) and must NOT pair.
    fextl::vector<Ref> Vals;
    for (int i = 0; i < 68; ++i) {
      Vals.push_back(H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000 + i * 32));
    }
    for (int i = 0; i < 68; ++i) {
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Vals[i], 0x4000 + i * 32);
    }

    H.RunRA(2, 2);
    auto View = H.Emit.ViewIR();
    bool SawSlot64SingleSpill = false;
    bool SawSlot65SingleSpill = false;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_SPILLREGISTERPAIR) {
          const uint32_t Slot = IROp->C<IROp_SpillRegisterPair>()->Slot;
          REQUIRE(Slot <= 63);
        } else if (IROp->Op == OP_FILLREGISTERPAIR) {
          const uint32_t Slot = IROp->C<IROp_FillRegisterPair>()->Slot;
          REQUIRE(Slot <= 63);
        } else if (IROp->Op == OP_SPILLREGISTER) {
          const uint32_t Slot = IROp->C<IROp_SpillRegister>()->Slot;
          if (Slot == 64) {
            SawSlot64SingleSpill = true;
          } else if (Slot == 65) {
            SawSlot65SingleSpill = true;
          }
        }
      }
    }
    REQUIRE(SawSlot64SingleSpill);
    REQUIRE(SawSlot65SingleSpill);
  }
}

TEST_CASE("RegisterAllocOpt - End-to-end ARM64 codegen and execution verification") {
  SECTION("Goal 2: High-pressure AVX128 256-bit block emits stack stp/ldp q and executes bit-exact") {
    // Overwriting ymm0..ymm15 while prior ymm high halves remain live forces 128-bit FPR
    // stack spills/fills that pair into `stp q, q, [sp, ...]` and `ldp q, q, [sp, ...]`.
    struct VpmOp {
      uint8_t Dst;
      uint8_t Src1;
      uint8_t Src2;
    };
    static constexpr std::array<VpmOp, 16> Ops {{
      {0, 1, 15},
      {1, 2, 14},
      {2, 3, 13},
      {3, 4, 12},
      {4, 5, 11},
      {5, 6, 10},
      {6, 7, 9},
      {7, 8, 8},
      {8, 9, 7},
      {9, 10, 6},
      {10, 11, 5},
      {11, 12, 4},
      {12, 13, 3},
      {13, 14, 2},
      {14, 15, 1},
      {15, 0, 0},
    }};
    fextl::vector<uint8_t> Code;
    for (const auto& Op : Ops) {
      AppendVpmaddwdYmm(Code, Op.Dst, Op.Src1, Op.Src2);
    }
    Code.push_back(0xC3); // ret

    ExecEnv Env(/*SlowVectorPairLoads=*/false, /*EnableSVE256=*/false);
    uint64_t GuestRIP = 0;
    const auto Summary = Env.CompileAndAnalyze(Code, &GuestRIP);
    // Interval-exact avx_high LoadContext rematerialization eliminates avoidable spills,
    // leaving at least one paired stack spill/fill for the remaining live computed results.
    CHECK(Summary.StackStpQ >= 1);
    CHECK(Summary.StackLdpQ >= 1);

    // Execute and verify all 16 ymm outputs bit-exact against C++ reference.
    Env.PrepareGuestState(GuestRIP);
    auto& State = Env.Thread->CurrentFrame->State;
    std::array<std::array<uint8_t, 32>, 16> Regs {};
    for (int r = 0; r < 16; ++r) {
      std::array<int16_t, 16> Lanes {};
      for (int lane = 0; lane < 16; ++lane) {
        Lanes[lane] = static_cast<int16_t>((r + 1) * 5 + lane * 3 - 23);
      }
      std::memcpy(Regs[r].data(), Lanes.data(), 32);
      std::memcpy(&State.xmm.sse.data[r][0], Regs[r].data(), 16);
      std::memcpy(&State.avx_high[r][0], Regs[r].data() + 16, 16);
    }

    for (const auto& Op : Ops) {
      std::array<int16_t, 16> A {}, B {};
      std::memcpy(A.data(), Regs[Op.Src1].data(), 32);
      std::memcpy(B.data(), Regs[Op.Src2].data(), 32);
      std::array<int32_t, 8> Out {};
      for (int k = 0; k < 8; ++k) {
        Out[k] = static_cast<int32_t>(A[2 * k]) * static_cast<int32_t>(B[2 * k]) +
                 static_cast<int32_t>(A[2 * k + 1]) * static_cast<int32_t>(B[2 * k + 1]);
      }
      std::memcpy(Regs[Op.Dst].data(), Out.data(), 32);
    }

    Env.CTX->ExecuteThread(Env.Thread);
    for (int r = 0; r < 16; ++r) {
      std::array<uint8_t, 32> Actual {};
      std::memcpy(Actual.data(), &State.xmm.sse.data[r][0], 16);
      std::memcpy(Actual.data() + 16, &State.avx_high[r][0], 16);
      CAPTURE(r);
      CHECK(Actual == Regs[r]);
    }
  }
}

TEST_CASE("RegisterAllocOpt - narrow PINSR memory values survive FPR spills") {
  for (bool Word : {false, true}) {
    CAPTURE(Word);
    ExecEnv Env;
    // Forward the same narrow load to both inserts. Limit the dynamic FPR pool so
    // VPMADDWD needs all three registers for its high-half operands and temporaries.
    Env.Thread->PassManager->GetPass<RegisterAllocationPass>("RA")->AddRegisters(RegClass::FPR, 3);
    fextl::vector<uint8_t> Code;
    auto Insert = [&](uint8_t ModRM, uint8_t Lane) {
      Code.insert(Code.end(), {0x66, 0x0F});
      if (Word) {
        Code.push_back(0xC4); // pinsrw
      } else {
        Code.insert(Code.end(), {0x3A, 0x20}); // pinsrb
      }
      Code.insert(Code.end(), {ModRM, 2, Lane}); // [rax + 2]
    };
    Insert(0x40, 3); // xmm0
    AppendVpmaddwdYmm(Code, 2, 3, 4);
    Insert(0x48, 6); // xmm1
    Code.push_back(0xC3);

    uint64_t GuestRIP {};
    const auto Summary = Env.CompileAndAnalyze(Code, &GuestRIP);
    REQUIRE(Summary.StackStrNarrow[Word] > 0);
    REQUIRE(Summary.StackLdrNarrow[Word] > 0);

    Env.PrepareGuestState(GuestRIP);
    auto& State = Env.Thread->CurrentFrame->State;
    auto* Data = Env.Mem + 2 * Env.PageSize;
    constexpr std::array<uint8_t, 2> Input {0xA7, 0xD3};
    std::memcpy(Data + 2, Input.data(), Input.size());
    std::memset(&State.xmm.sse.data[0], 0x5A, 16);
    std::memset(&State.xmm.sse.data[1], 0x5A, 16);
    State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(Data);
    for (unsigned Reg : {3U, 4U}) {
      for (unsigned i = 0; i < 2; ++i) {
        State.xmm.sse.data[Reg][i] = State.avx_high[Reg][i] = Reg * 0x0001'0001'0001'0001ULL;
      }
    }

    Env.CTX->ExecuteThread(Env.Thread);
    for (unsigned Reg : {0U, 1U}) {
      std::array<uint8_t, 16> Expected {};
      Expected.fill(0x5A);
      const size_t Width = Word ? 2 : 1;
      std::memcpy(&Expected[(Reg ? 6 : 3) * Width], Input.data(), Width);
      CHECK(std::memcmp(&State.xmm.sse.data[Reg], Expected.data(), 16) == 0);
    }
    for (unsigned i = 0; i < 2; ++i) {
      CHECK(State.xmm.sse.data[2][i] == 0x0000'0018'0000'0018ULL);
      CHECK(State.avx_high[2][i] == 0x0000'0018'0000'0018ULL);
    }
  }
}

TEST_CASE("RegisterAllocOpt - Round 2 Opt 1A: Interval-exact LoadContext remat and PairedCtxNodes") {
  constexpr uint32_t AVXHi0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
  constexpr uint32_t AVXHi1 = offsetof(FEXCore::Core::CPUState, avx_high[1][0]);

  SECTION("Tail StoreContext strictly after avx_high last use still rematerializes with zero spills") {
    RAHarness H;
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    auto Sum = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, V1, V2);
    auto Res = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Sum, Hi0);
    // Write back avx_high[0] strictly after Hi0's last use (RMW loop tail pattern).
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Res, AVXHi0);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 0);
    REQUIRE(C.Spills == 0);
    REQUIRE(C.Fills == 0);
  }

  SECTION("LoadContextPair formed before first spill still rematerializes both operands across pressure") {
    RAHarness H;
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto Hi1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    auto V3 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2040);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, 0x3000);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V2, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V3, 0x3040);
    auto Sum = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Hi0, Hi1);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Sum, AVXHi0);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Sum, AVXHi1);

    H.RunRA(2, 3);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 0);
    REQUIRE(C.Spills == 0);
    REQUIRE(C.SpillPairs == 0);
    REQUIRE(C.LoadCtxPairs >= 1);
  }
}

TEST_CASE("RegisterAllocOpt - Round 2 Opt 1B: Unmodified GPRFixed ALU/shift/bitfield rematerialization") {
  SECTION("Clean GPRFixed Add/Sub/And/Lshl/Bfe/Sbfe all rematerialize with zero spill slots") {
    RAHarness H;
    auto Base = H.Emit._LoadRegister(FEXCore::X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit);
    auto OffAdd = H.Emit._Add(OpSize::i64Bit, Base, H.Emit._InlineConstant(0x40));
    auto OffSub = H.Emit._Sub(OpSize::i64Bit, Base, H.Emit._InlineConstant(0x20));
    auto Masked = H.Emit._And(OpSize::i64Bit, Base, H.Emit._InlineConstant(0xFF));
    auto Shifted = H.Emit._Lshl(OpSize::i64Bit, Base, H.Emit._InlineConstant(3));
    auto ExtU = H.Emit._Bfe(OpSize::i64Bit, 32, 0, Base);
    auto ExtS = H.Emit._Sbfe(OpSize::i64Bit, 16, 0, Base);

    // Force heavy GPR pressure across all 6 derived values with only 2 dynamic GPRs.
    auto G1 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2000);
    auto G2 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2020);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G1, 0x3000);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G2, 0x3020);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, OffAdd, 0x3040);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, OffSub, 0x3060);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Masked, 0x3080);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Shifted, 0x30A0);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, ExtU, 0x30C0);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, ExtS, 0x30E0);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 0);
    REQUIRE(C.Spills == 0);
    REQUIRE(C.Fills == 0);
  }

  SECTION("Intervening StoreRegister to base GPRFixed blocks rematerialization and spills") {
    RAHarness H;
    auto Base = H.Emit._LoadRegister(FEXCore::X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit);
    auto OffAdd = H.Emit._Add(OpSize::i64Bit, Base, H.Emit._InlineConstant(0x40));
    auto G1 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2000);
    auto G2 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2020);
    auto G3 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2040);
    // Clobber RBX before OffAdd's last use (with G2 and G3 saturating both dynamic GPRs).
    auto StoreRBX = H.Emit._StoreRegister(G1, OpSize::i64Bit);
    StoreRBX.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RBX).Raw;
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G2, 0x3020);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, G3, 0x3030);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, OffAdd, 0x3040);

    H.RunRA(2, 2);
    const auto C = H.CountOps();
    REQUIRE(C.SpillSlots == 1);
    REQUIRE(C.Spills == 1);
    REQUIRE(C.Fills == 1);
  }
}

TEST_CASE("RegisterAllocOpt - Round 2 Opt 1C: SpillReg prefers already-spilled value over fresh stack spill") {
  RAHarness H;
  auto V0 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2000);
  auto V1 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2020);
  auto V2 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2040);
  // First spill: V0 has furthest use -> spills to slot 0.
  H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, V2, 0x3000);
  // Reload V0 into a dynamic reg while V1 is still live (2 regs full: V0 [already spilled] & V1 [clean]).
  H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, V0, 0x3020);
  // Force a second eviction where V1 is used AFTER V0 (further next-use), but V0 is ALREADY spilled:
  // unified 3-tier priority must evict already-spilled V0 (Tier 1) rather than emitting a fresh spill for V1 (Tier 2).
  auto V3 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2060);
  H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, V3, 0x3040);
  H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, V0, 0x3060);
  H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, V1, 0x3080);

  H.RunRA(2, 2);
  const auto C = H.CountOps();
  REQUIRE(C.SpillSlots == 1);
  REQUIRE(C.Spills == 1);
}

TEST_CASE("RegisterAllocOpt - Round 2 Opt 2: Pair-window ChooseReg avoidance and adjacent reused FPR spill slots") {
  SECTION("Consecutive killed stack LoadMems avoid same destination reg and pair into LoadMemPair") {
    RAHarness H;
    auto RSP = H.Emit._LoadRegister(FEXCore::X86State::REG_RSP, RegClass::GPR, OpSize::i64Bit);
    auto Acc = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2000);
    auto L0 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto A0 = H.Emit._Xor(OpSize::i64Bit, Acc, L0);
    H.Emit._GuestOpcode(0x1004);
    auto L1 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto A1 = H.Emit._Add(OpSize::i64Bit, A0, L1);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, A1, 0x3000);

    H.RunRA(4, 2);
    const auto C = H.CountOps();
    REQUIRE(C.LoadMemPairs == 1);
    REQUIRE(C.LoadMem == 0);
  }

  SECTION("Consecutive pointer LoadMems where base dies on Load 2 avoid overwriting Base and pair into LoadMemPair") {
    RAHarness H;
    auto Ptr = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2000);
    auto L0 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, Ptr, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto L1 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, Ptr, H.Emit._InlineConstant(8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto Sum = H.Emit._Add(OpSize::i64Bit, L0, L1);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Sum, 0x3000);

    H.RunRA(4, 2);
    const auto C = H.CountOps();
    REQUIRE(C.LoadMemPairs == 1);
    REQUIRE(C.LoadMem == 0);
  }

  SECTION("Consecutive killed LoadContexts avoid same destination reg and pair into LoadContextPair") {
    constexpr uint32_t AVXHi0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
    constexpr uint32_t AVXHi1 = offsetof(FEXCore::Core::CPUState, avx_high[1][0]);
    RAHarness H;
    auto Acc = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto H0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto A0 = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, Acc, H0);
    auto H1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
    auto A1 = H.Emit._VAdd(OpSize::i128Bit, OpSize::i32Bit, A0, H1);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, A1, 0x3000);

    H.RunRA(2, 4);
    const auto C = H.CountOps();
    REQUIRE(C.LoadCtxPairs == 1);
  }

  SECTION("Large-frame reused 128-bit FPR spills pop adjacent slots to preserve SpillRegisterPair") {
    RAHarness H;
    // Wave 1 (Block 0): with 4 dynamic FPRs, 14 live 128-bit values allocate 10 spill slots
    // (exceeds MinSpillSlotsBeforeReuse=8), then kill them in even-then-odd order to fragment the freelist.
    fextl::vector<Ref> W1;
    for (int i = 0; i < 14; ++i) {
      W1.push_back(H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000 + i * 32));
    }
    for (int i = 0; i < 14; i += 2) {
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, W1[i], 0x3000 + i * 32);
    }
    for (int i = 1; i < 14; i += 2) {
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, W1[i], 0x3000 + i * 32);
    }

    // Wave 2 (Block 1): spill 4 new 128-bit FPRs from distinct dynamic regs reusing slots from the
    // fragmented freelist; adjacent-slot preference pairs them into >= 2 SpillRegisterPairs.
    auto B1 = H.Emit.CreateNewCodeBlockAtEnd();
    H.Emit._Jump(B1);
    H.Emit.SetCurrentCodeBlock(B1);
    fextl::vector<Ref> W2;
    for (int i = 0; i < 8; ++i) {
      W2.push_back(H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2400 + i * 32));
    }
    // Consume W2[4..7] first so Belady evicts W2[0..3] from distinct registers.
    for (int i = 4; i < 8; ++i) {
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, W2[i], 0x3400 + i * 32);
    }
    for (int i = 0; i < 4; ++i) {
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, W2[i], 0x3400 + i * 32);
    }

    H.RunRA(2, 4);
    auto View = H.Emit.ViewIR();
    size_t B1SpillPairs = 0;
    for (auto [CodeNode, IROp] : View.GetCode(B1)) {
      if (IROp->Op == OP_SPILLREGISTERPAIR) {
        ++B1SpillPairs;
      }
    }
    REQUIRE(View.GetHeader()->SpillSlots == 10);
    REQUIRE(B1SpillPairs >= 2);
  }
}

TEST_CASE("RegisterAllocOpt - Round 2 Opt 3: Bounded-window non-adjacent KillMove") {
  SECTION("Non-adjacent StoreRegister separated by non-faulting op is killed by 3-address consumer") {
    RAHarness H;
    auto Src = H.Emit._LoadRegister(FEXCore::X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit);
    auto Indep = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2020);
    auto Other = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2040);
    // Src lives in GPRFixed(RBX), so StoreRAX1 is a real non-trivial mov xRAX, xRBX.
    auto StoreRAX1 = H.Emit._StoreRegister(Src, OpSize::i64Bit);
    StoreRAX1.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    // Independent non-faulting op between StoreRegister and its consumer.
    auto IndepRes = H.Emit._Add(OpSize::i64Bit, Indep, H.Emit._InlineConstant(7));
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, IndepRes, 0x3020);
    // Consumer reads RAX and writes RAX via 3-address Add.
    auto LoadRAX = H.Emit._LoadRegister(FEXCore::X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit);
    auto Sum = H.Emit._Add(OpSize::i64Bit, LoadRAX, Other);
    auto StoreRAX2 = H.Emit._StoreRegister(Sum, OpSize::i64Bit);
    StoreRAX2.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Src, 0x3040);

    H.RunRA(6, 2);
    auto View = H.Emit.ViewIR();
    size_t StoreRegCount = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_STOREREGISTER) {
          ++StoreRegCount;
        }
      }
    }
    REQUIRE(StoreRegCount == 0);
  }

  SECTION("Non-adjacent StoreRegister + 32-bit Bfe + 32-bit Add chains to eliminate both moves") {
    RAHarness H;
    auto Src = H.Emit._LoadRegister(FEXCore::X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit);
    auto Indep1 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2020);
    auto Indep2 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2040);
    auto Other = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2060);
    auto StoreRAX1 = H.Emit._StoreRegister(Src, OpSize::i64Bit);
    StoreRAX1.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    auto R1 = H.Emit._Add(OpSize::i64Bit, Indep1, H.Emit._InlineConstant(3));
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, R1, 0x3020);
    auto LoadRAX1 = H.Emit._LoadRegister(FEXCore::X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit);
    auto ZeroExt = H.Emit._Bfe(OpSize::i64Bit, 32, 0, LoadRAX1);
    auto StoreRAX2 = H.Emit._StoreRegister(ZeroExt, OpSize::i64Bit);
    StoreRAX2.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    auto R2 = H.Emit._Add(OpSize::i64Bit, Indep2, H.Emit._InlineConstant(5));
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, R2, 0x3040);
    auto LoadRAX2 = H.Emit._LoadRegister(FEXCore::X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit);
    auto Sum32 = H.Emit._Add(OpSize::i32Bit, LoadRAX2, Other);
    auto StoreRAX3 = H.Emit._StoreRegister(Sum32, OpSize::i64Bit);
    StoreRAX3.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Src, 0x3060);

    H.RunRA(6, 2);
    auto View = H.Emit.ViewIR();
    size_t StoreRegCount = 0;
    size_t BfeCount = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_STOREREGISTER) {
          ++StoreRegCount;
        } else if (IROp->Op == OP_BFE) {
          ++BfeCount;
        }
      }
    }
    REQUIRE(StoreRegCount == 0);
    REQUIRE(BfeCount == 0);
  }

  SECTION("A fixed GPR copy stays before independent vector copies") {
    RAHarness H;
    const auto RAX = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX);
    auto Index = H.Emit._LoadRegister(FEXCore::X86State::REG_RDX, RegClass::GPR, OpSize::i64Bit);
    H.Emit._StoreRegister(Index, OpSize::i64Bit).Node->Reg = RAX.Raw;
    for (uint8_t i = 0; i < 2; ++i) {
      auto V = H.Emit._LoadRegister(i, RegClass::FPR, OpSize::i128Bit);
      H.Emit._StoreRegister(V, OpSize::i128Bit).Node->Reg = PhysicalRegister(RegClass::FPRFixed, i + 2).Raw;
    }
    auto Copy = H.Emit._LoadRegister(FEXCore::X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit);
    auto Masked = H.Emit._And(OpSize::i32Bit, Copy, H.Emit._InlineConstant(31));
    H.Emit._StoreRegister(Masked, OpSize::i64Bit).Node->Reg = RAX.Raw;

    H.RunRA(6, 4);
    auto View = H.Emit.ViewIR();
    size_t Copies = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [Node, Op] : View.GetCode(BlockNode)) {
        if (Op->Op == OP_STOREREGISTER && PhysicalRegister(Node) == RAX) {
          ++Copies;
        }
        if (Op->Op == OP_AND) {
          CHECK(PhysicalRegister(Op->Args[0]) == RAX);
        }
      }
    }
    CHECK(Copies == 1);
  }

  SECTION("Intervening faulting LoadMem blocks non-adjacent StoreRegister KillMove") {
    RAHarness H;
    auto Src = H.Emit._LoadRegister(FEXCore::X86State::REG_RBX, RegClass::GPR, OpSize::i64Bit);
    auto Ptr = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2020);
    // Src lives in GPRFixed(RBX), so StoreRAX1 is a real non-trivial mov xRAX, xRBX.
    auto StoreRAX1 = H.Emit._StoreRegister(Src, OpSize::i64Bit);
    StoreRAX1.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    // Faulting load must preserve RAX before the fault point.
    auto Loaded = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, Ptr, H.Emit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto LoadRAX = H.Emit._LoadRegister(FEXCore::X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit);
    auto Sum = H.Emit._Add(OpSize::i64Bit, LoadRAX, Loaded);
    auto StoreRAX2 = H.Emit._StoreRegister(Sum, OpSize::i64Bit);
    StoreRAX2.Node->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Src, 0x3040);

    H.RunRA(6, 2);
    auto View = H.Emit.ViewIR();
    size_t StoreRegCount = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_STOREREGISTER) {
          ++StoreRegCount;
        }
      }
    }
    REQUIRE(StoreRegCount == 1);
  }
}

TEST_CASE("RegisterAllocOpt - Round 2 Opt 4: Scalar insert tied coalescing and aliasing-conflict avoidance") {
  SECTION("VFAddScalarInsert coalesces Dst with killed Vector1 and avoids Vector2") {
    RAHarness H;
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    auto Res = H.Emit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, V1, V2, false);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Res, 0x3000);

    H.RunRA(2, 4);
    auto View = H.Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_VFADDSCALARINSERT) {
          const auto Dst = PhysicalRegister(CodeNode);
          const auto Arg0 = PhysicalRegister(IROp->Args[0]);
          const auto Arg1 = PhysicalRegister(IROp->Args[1]);
          REQUIRE(Dst == Arg0);
          REQUIRE(Dst != Arg1);
        }
      }
    }
  }

  SECTION("VFSqrtScalarInsert avoids Vector2 when Vector1 stays live") {
    RAHarness H;
    auto V2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto V1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    // V2 is killed while V1 stays live: Dst must NOT reuse V2's freed reg (would cause VTMP1 bounce).
    auto Res = H.Emit._VFSqrtScalarInsert(OpSize::i128Bit, OpSize::i32Bit, V1, V2, false);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Res, 0x3000);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, V1, 0x3020);

    H.RunRA(2, 4);
    auto View = H.Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_VFSQRTSCALARINSERT) {
          const auto Dst = PhysicalRegister(CodeNode);
          const auto Arg1 = PhysicalRegister(IROp->Args[1]);
          REQUIRE(Dst != Arg1);
        }
      }
    }
  }

  SECTION("VMAddUBSWD avoids aliasing killed Vector/Bytes and VXar coalesces with killed RHS") {
    RAHarness H;
    auto A = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2000);
    auto B = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2020);
    auto W = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2040);
    auto Flag = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 0x2060);
    auto M = H.Emit._VMAddUBSWD(A, B, W, Flag);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, M, 0x3000);

    auto X1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x2080);
    auto X2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 0x20A0);
    // Keep X1 (LHS) live while killing X2 (RHS): commutative VXar must coalesce Dst == RHS.
    auto XorRot = H.Emit._VXar(OpSize::i128Bit, OpSize::i64Bit, X1, X2, 7);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, XorRot, 0x3020);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X1, 0x3040);

    H.RunRA(2, 4);
    auto View = H.Emit.ViewIR();
    bool SawMAdd = false;
    bool SawVXar = false;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_VMADDUBSWD) {
          SawMAdd = true;
          const auto Dst = PhysicalRegister(CodeNode);
          REQUIRE(Dst != PhysicalRegister(IROp->Args[0]));
          REQUIRE(Dst != PhysicalRegister(IROp->Args[1]));
        } else if (IROp->Op == OP_VXAR) {
          SawVXar = true;
          REQUIRE(PhysicalRegister(CodeNode) == PhysicalRegister(IROp->Args[1]));
        }
      }
    }
    REQUIRE(SawMAdd);
    REQUIRE(SawVXar);
  }
}

TEST_CASE("RegisterAllocOpt - Round 2 End-to-end execution: scalar FP insert and non-adjacent BFE/StoreRegister chains") {
  // x86-64 sequence exercising:
  // 1) vaddss xmm0, xmm0, xmm1; vsqrtss xmm1, xmm1, xmm0; vcvtsi2ss xmm0, xmm0, eax
  // 2) mov eax, ebx; add ecx, 7; add eax, ecx; mov edx, ecx; xor eax, 0x55; and edx, eax; add ecx, edx; ret
  static constexpr std::array<uint8_t, 43> Bytes = {
    0xC5, 0xFA, 0x58, 0xC1, // vaddss xmm0, xmm0, xmm1
    0xC5, 0xF2, 0x51, 0xC8, // vsqrtss xmm1, xmm1, xmm0
    0xC5, 0xFA, 0x2A, 0xC0, // vcvtsi2ss xmm0, xmm0, eax
    0x89, 0xD8,             // mov eax, ebx
    0x83, 0xC1, 0x07,       // add ecx, 7
    0x01, 0xC8,             // add eax, ecx
    0x89, 0xCA,             // mov edx, ecx
    0x83, 0xF0, 0x55,       // xor eax, 0x55
    0x21, 0xC2,             // and edx, eax
    0x01, 0xD1,             // add ecx, edx
    0x48, 0x8D, 0x77, 0x10, // lea rsi, [rdi + 0x10]
    0x48, 0x03, 0xC6,       // add rax, rsi
    0x48, 0x8D, 0x77, 0x20, // lea rsi, [rdi + 0x20]
    0x48, 0x03, 0xC6,       // add rax, rsi
    0xC3,                   // ret
  };
  fextl::vector<uint8_t> Code(Bytes.begin(), Bytes.end());

  ExecEnv Env(/*SlowVectorPairLoads=*/false, /*EnableSVE256=*/false);
  uint64_t GuestRIP = 0;
  Env.CompileAndAnalyze(Code, &GuestRIP);
  Env.PrepareGuestState(GuestRIP);

  auto& State = Env.Thread->CurrentFrame->State;
  const float InitX0[4] = {2.25f, 11.0f, 13.0f, 17.0f};
  const float InitX1[4] = {1.75f, 19.0f, 23.0f, 29.0f};
  std::memcpy(&State.xmm.sse.data[0][0], InitX0, 16);
  std::memcpy(&State.xmm.sse.data[1][0], InitX1, 16);
  State.gregs[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFF'0000'002AULL; // eax = 42, upper garbage
  State.gregs[FEXCore::X86State::REG_RBX] = 0xDEAD'BEEF'0000'1000ULL;
  State.gregs[FEXCore::X86State::REG_RCX] = 0xCAFE'BABE'0000'0010ULL;
  State.gregs[FEXCore::X86State::REG_RDI] = 0x0000'0001'0000'0000ULL;

  Env.CTX->ExecuteThread(Env.Thread);

  float OutX0[4] {}, OutX1[4] {};
  std::memcpy(OutX0, &State.xmm.sse.data[0][0], 16);
  std::memcpy(OutX1, &State.xmm.sse.data[1][0], 16);
  // Upper lanes of xmm0 & xmm1 must be preserved intact; lane 0 must match scalar FP ops.
  CHECK(OutX0[0] == 42.0f);
  CHECK(OutX0[1] == 11.0f);
  CHECK(OutX0[2] == 13.0f);
  CHECK(OutX0[3] == 17.0f);
  CHECK(OutX1[0] == 2.0f); // sqrt(2.25 + 1.75) = 2.0
  CHECK(OutX1[1] == 19.0f);
  CHECK(OutX1[2] == 23.0f);
  CHECK(OutX1[3] == 29.0f);

  uint32_t Eax = 0x1000U;
  uint32_t Ecx = 0x10U + 7U;
  Eax += Ecx;
  uint32_t Edx = Ecx;
  Eax ^= 0x55U;
  Edx &= Eax;
  Ecx += Edx;
  const uint64_t ExpectedRax = static_cast<uint64_t>(Eax) + (0x1'0000'0000ULL + 0x10ULL) + (0x1'0000'0000ULL + 0x20ULL);
  CHECK(State.gregs[FEXCore::X86State::REG_RAX] == ExpectedRax);
  CHECK(State.gregs[FEXCore::X86State::REG_RCX] == static_cast<uint64_t>(Ecx));
  CHECK(State.gregs[FEXCore::X86State::REG_RDX] == static_cast<uint64_t>(Edx));
}
