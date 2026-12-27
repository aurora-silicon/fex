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
    CHECK(Summary.StackStpQ >= 2);
    CHECK(Summary.StackLdpQ >= 2);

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
