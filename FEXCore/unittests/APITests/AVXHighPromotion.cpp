// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>

#include <cstdint>
#include <vector>

namespace {
using namespace FEXCore::IR;

constexpr uint32_t HighBegin = offsetof(FEXCore::Core::CPUState, avx_high);
constexpr uint32_t HighSize = sizeof(FEXCore::Core::CPUState::avx_high[0]);
constexpr uint32_t HighEnd = HighBegin + sizeof(FEXCore::Core::CPUState::avx_high);

constexpr uint32_t SlotOffset(uint32_t Slot) {
  return HighBegin + Slot * HighSize;
}

constexpr uint32_t TestGPRFixed = 18; // 16 GPRs + PF + AF
constexpr uint32_t TestFPRFixed = 16;

void ConfigureRA(RegisterAllocationPass* Pass, uint32_t NumGPR = 7, uint32_t NumFPR = 14, uint32_t PairRegs = 4) {
  Pass->AddRegisters(RegClass::GPR, NumGPR);
  Pass->AddRegisters(RegClass::GPRFixed, TestGPRFixed);
  Pass->AddRegisters(RegClass::FPR, NumFPR);
  Pass->AddRegisters(RegClass::FPRFixed, TestFPRFixed);
  Pass->SetNumPairRegs(PairRegs);
}

struct EmptyConfigLayer final : public FEXCore::Config::Layer {
  EmptyConfigLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

struct ConfigScope {
  ConfigScope() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyConfigLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  }
  ~ConfigScope() {
    FEXCore::Config::Shutdown();
  }
};

struct BlockSummary {
  uint32_t ID {};
  bool EntryPoint {};
  uint8_t NumPinnedFPRs {};
  uint64_t PinnedFPRSlots {};
  uint32_t HighLoads {};
  uint32_t HighStores {};
  uint32_t ZeroConsts {};
  uint32_t ContextClears {};
  std::vector<uint32_t> Succs;
};

struct PassSummary {
  uint32_t SpillSlots {};
  uint32_t SpillOps {};
  uint32_t FillOps {};
  std::vector<BlockSummary> Blocks;

  const BlockSummary* Find(uint32_t ID) const {
    for (const auto& B : Blocks) {
      if (B.ID == ID) {
        return &B;
      }
    }
    return nullptr;
  }
};

bool IsHighContextAccess(uint32_t Offset, uint32_t Size) {
  return Size > 0 && Offset >= HighBegin && Offset + Size <= HighEnd;
}

PassSummary CollectSummary(const IRListView& View) {
  PassSummary S {};
  S.SpillSlots = View.GetHeader()->SpillSlots;

  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
    BlockSummary BS {};
    BS.ID = BlockOp->ID;
    BS.EntryPoint = BlockOp->EntryPoint;
    BS.NumPinnedFPRs = BlockOp->NumPinnedFPRs;
    BS.PinnedFPRSlots = BlockOp->PinnedFPRSlots;

    for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
      switch (IROp->Op) {
      case OP_LOADCONTEXT: {
        const auto* Op = IROp->C<IROp_LoadContext>();
        if (IsHighContextAccess(Op->Offset, OpSizeToSize(IROp->Size))) {
          ++BS.HighLoads;
        }
        break;
      }
      case OP_STORECONTEXT: {
        const auto* Op = IROp->C<IROp_StoreContext>();
        if (IsHighContextAccess(Op->Offset, OpSizeToSize(IROp->Size))) {
          ++BS.HighStores;
        }
        break;
      }
      case OP_STORECONTEXTPAIR: {
        const auto* Op = IROp->C<IROp_StoreContextPair>();
        if (IsHighContextAccess(Op->Offset, OpSizeToSize(IROp->Size) * 2)) {
          BS.HighStores += 2;
        }
        break;
      }
      case OP_LOADNAMEDVECTORCONSTANT: {
        if (IROp->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
          ++BS.ZeroConsts;
        }
        break;
      }
      case OP_CONTEXTCLEAR: {
        ++BS.ContextClears;
        break;
      }
      case OP_SPILLREGISTER: ++S.SpillOps; break;
      case OP_FILLREGISTER: ++S.FillOps; break;
      case OP_JUMP: {
        const auto* Op = IROp->C<IROp_Jump>();
        BS.Succs.push_back(View.GetOp<IROp_CodeBlock>(Op->Header.Args[0])->ID);
        break;
      }
      case OP_CONDJUMP: {
        const auto* Op = IROp->C<IROp_CondJump>();
        BS.Succs.push_back(View.GetOp<IROp_CodeBlock>(Op->FalseBlock)->ID);
        BS.Succs.push_back(View.GetOp<IROp_CodeBlock>(Op->TrueBlock)->ID);
        break;
      }
      default: break;
      }
    }
    S.Blocks.push_back(std::move(BS));
  }
  return S;
}

void EmitExit(IREmitter& E) {
  E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
}

void EmitHighRMW(IREmitter& E, uint32_t Slot, uint32_t AddendFPR = 1) {
  Ref Hi = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(Slot));
  Ref Add = E._LoadRegister(AddendFPR, RegClass::FPR, OpSize::i128Bit);
  Ref Res = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Hi, Add);
  E._StoreContextFPR(OpSize::i128Bit, Res, SlotOffset(Slot));
}

void EmitHighRMWObserved(IREmitter& E, uint32_t Slot, uint32_t AddendFPR = 1, uint32_t DestFPR = 2) {
  Ref Hi = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(Slot));
  Ref Add = E._LoadRegister(AddendFPR, RegClass::FPR, OpSize::i128Bit);
  Ref Res = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Hi, Add);
  Ref St = E._StoreRegister(Res, OpSize::i128Bit);
  St->Reg = PhysicalRegister(RegClass::FPRFixed, DestFPR).Raw;
  E._StoreContextFPR(OpSize::i128Bit, Res, SlotOffset(Slot));
}

void EmitHighRead(IREmitter& E, uint32_t Slot, uint32_t DestFPR = 2) {
  Ref Hi = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(Slot));
  Ref St = E._StoreRegister(Hi, OpSize::i128Bit);
  St->Reg = PhysicalRegister(RegClass::FPRFixed, DestFPR).Raw;
}

template<typename BuildFn>
PassSummary RunAVXHighAndRA(BuildFn&& Build, bool Quick = false) {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter E(Alloc, false);
  Build(E);

  if (Quick) {
    ConfigScope Cfg;
    FEXCore::HostFeatures Features {};
    Features.ProcessFeatures.Is64BitMode = true;
    Features.ProcessFeatures.SupportsAVX = true;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    auto CTX = FEXCore::Context::Context::CreateNewContext(Features);
    auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    PassManager PM(Impl);
    auto* RAPass = PM.GetPass<RegisterAllocationPass>("RA");
    REQUIRE(RAPass != nullptr);
    ConfigureRA(RAPass);
    PM.Run(&E, /*Quick=*/true);
  } else {
    auto Promo = CreateAVXHighPromotionPass(/*Is64BitMode=*/true);
    Promo->Run(&E);

    auto RA = CreateRegisterAllocationPass(nullptr);
    ConfigureRA(static_cast<RegisterAllocationPass*>(RA.get()));
    RA->Run(&E);

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Validator = Validation::CreateIRValidation();
    Validator->Run(&E);
#endif
  }

  return CollectSummary(E.ViewIR());
}

std::vector<OrderedNode*> CreateBlocks(IREmitter& E, uint32_t Count) {
  E.ReownOrClaimBuffer();
  auto Header = E._IRHeader(E.Invalid(), 0x60000, 0, Count, 0, 0);
  Header.first->HasAVXHigh = true;
  std::vector<OrderedNode*> Blocks;
  Blocks.reserve(Count);
  for (uint32_t i = 0; i < Count; ++i) {
    Blocks.push_back(E.CreateCodeNode(i == 0, i * 32));
  }
  Header.first->Blocks = E.WrapNode(Blocks[0]);
  for (uint32_t i = 0; i + 1 < Count; ++i) {
    E.LinkCodeBlocks(Blocks[i], Blocks[i + 1]);
  }
  return Blocks;
}
} // namespace

TEST_CASE("AVXHighPromotion - acyclic diamond promotes hot avx_high slot with clean entry and exit") {
  // B0 -> {B1, B2} -> B3 -> B4 (ExitFunction). All of B0..B3 RMW slot 0; B4 reads slot 0.
  auto BuildDiamond = [](IREmitter& E) {
    auto B = CreateBlocks(E, 5);
    Ref Cond = nullptr;

    E.SetCurrentCodeBlock(B[0]);
    EmitHighRMW(E, 0);
    Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[1]);
    EmitHighRMW(E, 0);
    E._Jump(B[3]);

    E.SetCurrentCodeBlock(B[2]);
    EmitHighRMW(E, 0);
    E._Jump(B[3]);

    E.SetCurrentCodeBlock(B[3]);
    EmitHighRMW(E, 0);
    E._Jump(B[4]);

    E.SetCurrentCodeBlock(B[4]);
    EmitHighRead(E, 0);
    EmitExit(E);
  };

  const auto Res = RunAVXHighAndRA(BuildDiamond);
  CHECK(Res.SpillSlots == 0U);
  CHECK(Res.SpillOps == 0U);

  // B0..B4 (B4 split prefix) must be pinned to slot 0 with zero intra-region avx_high context ops.
  for (uint32_t ID = 0; ID <= 4; ++ID) {
    const auto* B = Res.Find(ID);
    REQUIRE(B != nullptr);
    CHECK(B->NumPinnedFPRs == 1U);
    CHECK(B->PinnedFPRSlots == 1ULL); // slot 0 + 1
    CHECK(B->HighLoads == 0U);
    CHECK(B->HighStores == 0U);
    CHECK(!B->EntryPoint);
  }

  // Verify synthesized Entry (EntryPoint=true, PinnedFPRSlots=0, 1 load), unpinned Suffix (EmitExit),
  // and Exit spill (PinnedFPRSlots=1, 1 store -> Suffix).
  uint32_t EntryBlocks {}, ExitSpillBlocks {}, SuffixBlocks {};
  uint32_t SuffixID = ~0U;
  for (const auto& B : Res.Blocks) {
    if (B.ID < 5) {
      continue;
    }
    if (B.EntryPoint) {
      ++EntryBlocks;
      CHECK(B.NumPinnedFPRs == 1U);
      CHECK(B.PinnedFPRSlots == 0ULL);
      CHECK(B.HighLoads == 1U);
      CHECK(B.HighStores == 0U);
    } else if (B.PinnedFPRSlots == 0ULL) {
      ++SuffixBlocks;
      SuffixID = B.ID;
      CHECK(B.NumPinnedFPRs == 0U);
      CHECK(B.HighLoads == 0U);
      CHECK(B.HighStores == 0U);
      CHECK(B.Succs.empty());
    } else {
      ++ExitSpillBlocks;
      CHECK(B.NumPinnedFPRs == 1U);
      CHECK(B.PinnedFPRSlots == 1ULL);
      CHECK(B.HighLoads == 0U);
      CHECK(B.HighStores == 1U);
      REQUIRE(B.Succs.size() == 1U);
    }
  }
  CHECK(EntryBlocks == 1U);
  CHECK(SuffixBlocks == 1U);
  CHECK(ExitSpillBlocks == 1U);
  const auto* B4 = Res.Find(4);
  REQUIRE(B4 != nullptr);
  REQUIRE(B4->Succs.size() == 1U);
  const auto* ExitSpill = Res.Find(B4->Succs[0]);
  REQUIRE(ExitSpill != nullptr);
  CHECK(ExitSpill->HighStores == 1U);
  REQUIRE(ExitSpill->Succs.size() == 1U);
  CHECK(ExitSpill->Succs[0] == SuffixID);

  // Quick mode must skip acyclic promotion completely.
  const auto QuickRes = RunAVXHighAndRA(BuildDiamond, /*Quick=*/true);
  for (const auto& B : QuickRes.Blocks) {
    CHECK(B.NumPinnedFPRs == 0U);
    CHECK(B.PinnedFPRSlots == 0ULL);
  }
}

TEST_CASE("AVXHighPromotion - per-target dirty exits avoid spilling unmodified branches") {
  // B0 reads slot 0 -> branches to:
  //   B1 (reads slot 0, jumps to B4 clean exit)
  //   B2 (RMWs slot 0 -> B3 RMWs slot 0 -> jumps to B5 dirty exit)
  // B4 and B5 both read slot 0 and exit.
  const auto Res = RunAVXHighAndRA([](IREmitter& E) {
    auto B = CreateBlocks(E, 6);

    E.SetCurrentCodeBlock(B[0]);
    EmitHighRead(E, 0);
    Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[1]);
    EmitHighRead(E, 0);
    E._Jump(B[4]);

    E.SetCurrentCodeBlock(B[2]);
    EmitHighRMW(E, 0);
    E._Jump(B[3]);

    E.SetCurrentCodeBlock(B[3]);
    EmitHighRMW(E, 0);
    E._Jump(B[5]);

    E.SetCurrentCodeBlock(B[4]);
    EmitHighRead(E, 0);
    EmitExit(E);

    E.SetCurrentCodeBlock(B[5]);
    EmitHighRead(E, 0);
    EmitExit(E);
  });

  CHECK(Res.SpillSlots == 0U);
  const auto* B1 = Res.Find(1);
  const auto* B3 = Res.Find(3);
  const auto* B4 = Res.Find(4);
  const auto* B5 = Res.Find(5);
  REQUIRE(B1 != nullptr);
  REQUIRE(B3 != nullptr);
  REQUIRE(B4 != nullptr);
  REQUIRE(B5 != nullptr);
  CHECK(B1->PinnedFPRSlots == 1ULL);
  CHECK(B3->PinnedFPRSlots == 1ULL);
  CHECK(B4->PinnedFPRSlots == 1ULL);
  CHECK(B5->PinnedFPRSlots == 1ULL);
  CHECK(B4->HighLoads == 0U);
  CHECK(B5->HighLoads == 0U);

  // Clean path B0 -> B1 -> B4 never wrote slot 0, so B4 falls straight into its unpinned exit suffix with zero spill block.
  REQUIRE(B1->Succs.size() == 1U);
  CHECK(B1->Succs[0] == 4U);
  REQUIRE(B4->Succs.size() == 1U);
  const auto* CleanSuffix = Res.Find(B4->Succs[0]);
  REQUIRE(CleanSuffix != nullptr);
  CHECK(CleanSuffix->ID >= 6U);
  CHECK(CleanSuffix->PinnedFPRSlots == 0ULL);
  CHECK(CleanSuffix->HighStores == 0U);
  CHECK(CleanSuffix->Succs.empty());

  // Dirty path B2 -> B3 -> B5 wrote slot 0, so B5 routes through a synthesized spill block to its unpinned exit suffix.
  REQUIRE(B3->Succs.size() == 1U);
  CHECK(B3->Succs[0] == 5U);
  REQUIRE(B5->Succs.size() == 1U);
  const auto* SpillB = Res.Find(B5->Succs[0]);
  REQUIRE(SpillB != nullptr);
  CHECK(SpillB->ID >= 6U);
  CHECK(SpillB->PinnedFPRSlots == 1ULL);
  CHECK(SpillB->HighStores == 1U);
  REQUIRE(SpillB->Succs.size() == 1U);
  const auto* DirtySuffix = Res.Find(SpillB->Succs[0]);
  REQUIRE(DirtySuffix != nullptr);
  CHECK(DirtySuffix->PinnedFPRSlots == 0ULL);
  CHECK(DirtySuffix->Succs.empty());
}

TEST_CASE("AVXHighPromotion - respects vzeroupper boundaries and uses ZeroIn entry initialization") {
  SECTION("Exit into vzeroupper emits zero spill stores") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMWObserved(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMWObserved(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    for (uint32_t ID = 0; ID <= 2; ++ID) {
      const auto* B = Res.Find(ID);
      REQUIRE(B != nullptr);
      CHECK(B->PinnedFPRSlots == 1ULL);
      CHECK(B->HighLoads == 0U);
      CHECK(B->HighStores == 0U);
    }
    const auto* B3 = Res.Find(3);
    REQUIRE(B3 != nullptr);
    CHECK(B3->PinnedFPRSlots == 0ULL);

    // Only one synthesized block (the Entry loader) and zero exit spill blocks.
    uint32_t SynthStores {};
    for (const auto& B : Res.Blocks) {
      if (B.ID >= 4) {
        SynthStores += B.HighStores;
      }
    }
    CHECK(SynthStores == 0U);
  }

  SECTION("Post-vzeroupper acyclic diamond initializes pinned slots with zero instead of context load") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 5);

      // B0 clears all upper halves (vzeroupper), establishing ZeroIn for B1..B3.
      E.SetCurrentCodeBlock(B[0]);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[2], B[3], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      E._Jump(B[4]);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRMW(E, 0);
      E._Jump(B[4]);

      E.SetCurrentCodeBlock(B[4]);
      EmitHighRead(E, 0);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B0 = Res.Find(0);
    REQUIRE(B0 != nullptr);
    CHECK(B0->PinnedFPRSlots == 0ULL);

    for (uint32_t ID = 1; ID <= 3; ++ID) {
      const auto* B = Res.Find(ID);
      REQUIRE(B != nullptr);
      CHECK(B->PinnedFPRSlots == 1ULL);
      CHECK(B->HighLoads == 0U);
      CHECK(B->HighStores == 0U);
    }

    // B0 must jump to the synthesized Entry block which emits EmitZero() and ZERO avx_high loads.
    REQUIRE(B0->Succs.size() == 1U);
    const auto* Entry = Res.Find(B0->Succs[0]);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->ID >= 5U);
    CHECK(Entry->PinnedFPRSlots == 0ULL);
    CHECK(Entry->HighLoads == 0U);
    CHECK(Entry->ZeroConsts == 1U);
  }
}

TEST_CASE("AVXHighPromotion - never pins across barriers or unprofitable/high-pressure acyclic regions") {
  SECTION("Syscall barrier splits acyclic blocks so pinned ranges never cross syscall") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      E._Syscall();
      E._Jump(B[2]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      EmitExit(E);
    });

    for (const auto& B : Res.Blocks) {
      CHECK(B.NumPinnedFPRs == 0U);
      CHECK(B.PinnedFPRSlots == 0ULL);
    }

    // Even when the post-syscall exit block has a splittable avx_high prefix, the syscall block itself and pre-syscall block stay unpinned.
    const auto SplitAfterSyscall = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      E._Syscall();
      E._Jump(B[2]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRead(E, 0);
      EmitExit(E);
    });

    const auto* Pre = SplitAfterSyscall.Find(0);
    const auto* Sys = SplitAfterSyscall.Find(1);
    REQUIRE(Pre != nullptr);
    REQUIRE(Sys != nullptr);
    CHECK(Pre->NumPinnedFPRs == 0U);
    CHECK(Pre->PinnedFPRSlots == 0ULL);
    CHECK(Sys->NumPinnedFPRs == 0U);
    CHECK(Sys->PinnedFPRSlots == 0ULL);
  }

  SECTION("Mutually exclusive single-read branches with zero dynamic path savings are rejected") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRead(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRead(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      EmitExit(E);
    });

    for (const auto& B : Res.Blocks) {
      CHECK(B.NumPinnedFPRs == 0U);
      CHECK(B.PinnedFPRSlots == 0ULL);
    }
  }

  SECTION("High live dynamic FPR pressure disables acyclic pinning to avoid FPR spills") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      // 12 live non-avx-high dynamic FPR values simultaneously -> MaxPressure >= 12 -> 12 + 2 >= 14 (budget 0).
      Ref Base = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref Inc = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < 12; ++i) {
        Live.push_back(E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Base, Inc));
      }
      Ref Acc = Live[0];
      for (uint32_t i = 1; i < Live.size(); ++i) {
        Acc = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Acc, Live[i]);
      }
      Ref St = E._StoreRegister(Acc, OpSize::i128Bit);
      St->Reg = PhysicalRegister(RegClass::FPRFixed, 3).Raw;
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMWObserved(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMWObserved(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRead(E, 0);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    for (const auto& B : Res.Blocks) {
      CHECK(B.NumPinnedFPRs == 0U);
      CHECK(B.PinnedFPRSlots == 0ULL);
    }
  }
}

TEST_CASE("AVXHighPromotion - convex-hull trimming excludes cold side guard touching only unpinned slot") {
  // B0 (cold guard: reads slot 5 once) -> {B5 (early exit), B1}
  // B1 -> {B2, B3} -> B4 (all RMW slot 0) -> B6 (Exit)
  const auto Res = RunAVXHighAndRA([](IREmitter& E) {
    auto B = CreateBlocks(E, 7);

    E.SetCurrentCodeBlock(B[0]);
    EmitHighRead(E, 5, 4);
    Ref Guard = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(Guard, E._InlineConstant(0), B[1], B[5], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[1]);
    EmitHighRMW(E, 0);
    Ref Cond = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(Cond, E._InlineConstant(0), B[2], B[3], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[2]);
    EmitHighRMW(E, 0);
    E._Jump(B[4]);

    E.SetCurrentCodeBlock(B[3]);
    EmitHighRMW(E, 0);
    E._Jump(B[4]);

    E.SetCurrentCodeBlock(B[4]);
    EmitHighRMW(E, 0);
    E._Jump(B[6]);

    E.SetCurrentCodeBlock(B[5]);
    EmitExit(E);

    E.SetCurrentCodeBlock(B[6]);
    EmitHighRead(E, 0);
    EmitExit(E);
  });

  CHECK(Res.SpillSlots == 0U);
  // Cold guard B0 must remain unpinned so early exit B5 never pays slot 0's entry load.
  const auto* B0 = Res.Find(0);
  REQUIRE(B0 != nullptr);
  CHECK(B0->NumPinnedFPRs == 0U);
  CHECK(B0->PinnedFPRSlots == 0ULL);

  for (uint32_t ID = 1; ID <= 4; ++ID) {
    const auto* B = Res.Find(ID);
    REQUIRE(B != nullptr);
    CHECK(B->NumPinnedFPRs == 1U);
    CHECK(B->PinnedFPRSlots == 1ULL);
    CHECK(B->HighLoads == 0U);
    CHECK(B->HighStores == 0U);
  }
}

TEST_CASE("AVXHighPromotion - epilogue splitting promotes 2-block if early-out and 4-block diamonds") {
  auto EmitHighWrite = [](IREmitter& E, uint32_t Slot, uint32_t SrcFPR = 1) {
    Ref A = E._LoadRegister(SrcFPR, RegClass::FPR, OpSize::i128Bit);
    Ref B = E._LoadRegister(SrcFPR + 1, RegClass::FPR, OpSize::i128Bit);
    Ref Res = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, A, B);
    E._StoreContextFPR(OpSize::i128Bit, Res, SlotOffset(Slot));
  };

  SECTION("2-block if early-out ending in vzeroupper + ret pins both blocks with zero exit spills") {
    const auto Res = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 3);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighWrite(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      EmitExit(E);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRead(E, 0);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B0 = Res.Find(0);
    const auto* B1 = Res.Find(1);
    const auto* B2 = Res.Find(2);
    REQUIRE(B0 != nullptr);
    REQUIRE(B1 != nullptr);
    REQUIRE(B2 != nullptr);

    CHECK(B0->NumPinnedFPRs == 1U);
    CHECK(B0->PinnedFPRSlots == 1ULL);
    CHECK(B0->HighLoads == 0U);
    CHECK(B0->HighStores == 0U);

    CHECK(B1->NumPinnedFPRs == 0U);
    CHECK(B1->PinnedFPRSlots == 0ULL);

    CHECK(B2->NumPinnedFPRs == 1U);
    CHECK(B2->PinnedFPRSlots == 1ULL);
    CHECK(B2->HighLoads == 0U);
    CHECK(B2->HighStores == 0U);
    CHECK(B2->ContextClears == 0U);

    // B2 falls straight into its unpinned vzeroupper+ret suffix with zero exit spills.
    REQUIRE(B2->Succs.size() == 1U);
    const auto* Suffix = Res.Find(B2->Succs[0]);
    REQUIRE(Suffix != nullptr);
    CHECK(Suffix->NumPinnedFPRs == 0U);
    CHECK(Suffix->PinnedFPRSlots == 0ULL);
    CHECK(Suffix->ContextClears == 1U);

    uint32_t SynthStores {};
    for (const auto& B : Res.Blocks) {
      if (B.ID >= 3) {
        SynthStores += B.HighStores;
      }
    }
    CHECK(SynthStores == 0U);
  }

  SECTION("4-block diamond ending in Merge(AVX2 + vzeroupper + ret) avoids reloads and exit spills") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRead(E, 0);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    for (uint32_t ID = 0; ID <= 3; ++ID) {
      const auto* B = Res.Find(ID);
      REQUIRE(B != nullptr);
      CHECK(B->NumPinnedFPRs == 1U);
      CHECK(B->PinnedFPRSlots == 1ULL);
      CHECK(B->HighLoads == 0U);
      CHECK(B->HighStores == 0U);
    }

    const auto* B3 = Res.Find(3);
    REQUIRE(B3 != nullptr);
    REQUIRE(B3->Succs.size() == 1U);
    const auto* Suffix = Res.Find(B3->Succs[0]);
    REQUIRE(Suffix != nullptr);
    CHECK(Suffix->NumPinnedFPRs == 0U);
    CHECK(Suffix->PinnedFPRSlots == 0ULL);
    CHECK(Suffix->ContextClears == 1U);

    uint32_t SynthStores {};
    for (const auto& B : Res.Blocks) {
      if (B.ID >= 4) {
        SynthStores += B.HighStores;
      }
    }
    CHECK(SynthStores == 0U);
  }

  SECTION("4-block diamond ending in Merge(AVX2 + ret) without vzeroupper spills dirty slots before ret") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRead(E, 0);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    for (uint32_t ID = 0; ID <= 3; ++ID) {
      const auto* B = Res.Find(ID);
      REQUIRE(B != nullptr);
      CHECK(B->NumPinnedFPRs == 1U);
      CHECK(B->PinnedFPRSlots == 1ULL);
      CHECK(B->HighLoads == 0U);
      CHECK(B->HighStores == 0U);
    }

    const auto* B3 = Res.Find(3);
    REQUIRE(B3 != nullptr);
    REQUIRE(B3->Succs.size() == 1U);
    const auto* ExitSpill = Res.Find(B3->Succs[0]);
    REQUIRE(ExitSpill != nullptr);
    CHECK(ExitSpill->PinnedFPRSlots == 1ULL);
    CHECK(ExitSpill->HighStores == 1U);
    REQUIRE(ExitSpill->Succs.size() == 1U);
    const auto* Suffix = Res.Find(ExitSpill->Succs[0]);
    REQUIRE(Suffix != nullptr);
    CHECK(Suffix->NumPinnedFPRs == 0U);
    CHECK(Suffix->PinnedFPRSlots == 0ULL);
    CHECK(Suffix->Succs.empty());
  }

  SECTION("Epilogue block with SSA value crossing into ExitFunction is safely not split") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 4);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      // Target is defined before EmitHighRead and consumed by ExitFunction: no SSA-clean split exists.
      Ref Target = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      EmitHighRead(E, 0);
      E._ExitFunction(OpSize::i64Bit, Target, BranchHint::None, E.Invalid(), E.Invalid());
    });

    CHECK(Res.SpillSlots == 0U);
    for (uint32_t ID = 0; ID <= 2; ++ID) {
      const auto* B = Res.Find(ID);
      REQUIRE(B != nullptr);
      CHECK(B->PinnedFPRSlots == 1ULL);
    }
    const auto* B3 = Res.Find(3);
    REQUIRE(B3 != nullptr);
    CHECK(B3->NumPinnedFPRs == 0U);
    CHECK(B3->PinnedFPRSlots == 0ULL);
    CHECK(B3->HighLoads == 1U);
  }

  SECTION("Unprofitable region with virtual tail-split candidate materializes zero dead split blocks") {
    const auto Res = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 3);

      // B0 writes slot 0 -> {B1 (live-out Exit), B2 (read + vzeroupper + Exit)}.
      // StaticSaved = 2 - 1 (entry) - 1 (spill to B1) = 0, MinPathSaved = -1 -> rejected without splitting B2.
      E.SetCurrentCodeBlock(B[0]);
      EmitHighWrite(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitExit(E);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRead(E, 0);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      EmitExit(E);
    });

    CHECK(Res.Blocks.size() == 3U);
    for (const auto& B : Res.Blocks) {
      CHECK(B.NumPinnedFPRs == 0U);
      CHECK(B.PinnedFPRSlots == 0ULL);
    }
  }
}

TEST_CASE("AVXHighPromotion - loop-entry UseZeroIn uses external predecessor ZeroOut") {
  auto EmitZeroStore = [](IREmitter& E, uint32_t Slot) {
    Ref Zero = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    E._StoreContextFPR(OpSize::i128Bit, Zero, SlotOffset(Slot));
  };

  SECTION("Preheader zeroing ymm0..ymm3 initializes loop entry with zero constants despite non-zero back-edge") {
    const auto Res = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 3);

      E.SetCurrentCodeBlock(B[0]);
      for (uint32_t s = 0; s < 4; ++s) {
        EmitZeroStore(E, s);
      }
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      for (uint32_t s = 0; s < 4; ++s) {
        EmitHighRMW(E, s);
      }
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[2]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B0 = Res.Find(0);
    const auto* B1 = Res.Find(1);
    REQUIRE(B0 != nullptr);
    REQUIRE(B1 != nullptr);
    CHECK(B1->NumPinnedFPRs == 4U);
    CHECK(B1->HighLoads == 0U);
    CHECK(B1->HighStores == 0U);

    REQUIRE(B0->Succs.size() == 1U);
    const auto* Entry = Res.Find(B0->Succs[0]);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->ID >= 3U);
    CHECK(Entry->NumPinnedFPRs == 4U);
    CHECK(Entry->PinnedFPRSlots == 0ULL);
    CHECK(Entry->HighLoads == 0U);
    CHECK(Entry->ZeroConsts == 4U);
  }

  SECTION("Mixed external predecessors (one zero, one non-zero) still emit LoadContextFPR at loop entry") {
    const auto Res = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 5);

      E.SetCurrentCodeBlock(B[0]);
      Ref Cond0 = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond0, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitZeroStore(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      E._Jump(B[3]);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRMW(E, 0);
      Ref Cond1 = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond1, E._InlineConstant(0), B[3], B[4], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[4]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B1 = Res.Find(1);
    const auto* B3 = Res.Find(3);
    REQUIRE(B1 != nullptr);
    REQUIRE(B3 != nullptr);
    CHECK(B3->PinnedFPRSlots == 1ULL);

    REQUIRE(B1->Succs.size() == 1U);
    const auto* Entry = Res.Find(B1->Succs[0]);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->ID >= 5U);
    CHECK(Entry->HighLoads == 1U);
    CHECK(Entry->ZeroConsts == 0U);
  }

  SECTION("Loop header at EntryPoint always initializes pinned slots via LoadContextFPR") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 2);

      E.SetCurrentCodeBlock(B[0]);
      EmitHighRMW(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[0], B[1], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[1]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    uint32_t EntryBlocks {};
    for (const auto& B : Res.Blocks) {
      if (B.ID >= 2 && B.EntryPoint) {
        ++EntryBlocks;
        CHECK(B.HighLoads == 1U);
        CHECK(B.ZeroConsts == 0U);
      }
    }
    CHECK(EntryBlocks == 1U);
  }
}

TEST_CASE("AVXHighPromotion - nested-loop residual pinning and spill-free inner fallback") {
  SECTION("Outer loop exceeding budget pins all inner slots plus spill-free outer slots") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 5);

      E.SetCurrentCodeBlock(B[0]);
      E._Jump(B[1]);

      // Outer header touches 9 outer-only slots (2..10); total candidates with inner (0..1) = 11 > MaxPinnedFPRs (8).
      E.SetCurrentCodeBlock(B[1]);
      for (uint32_t s = 2; s <= 10; ++s) {
        EmitHighRMW(E, s);
      }
      E._Jump(B[2]);

      // Inner loop touches slots 0 and 1.
      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      EmitHighRMW(E, 1);
      Ref InnerCond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(InnerCond, E._InlineConstant(0), B[2], B[3], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[3]);
      Ref OuterCond = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(OuterCond, E._InlineConstant(0), B[1], B[4], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[4]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B1 = Res.Find(1);
    const auto* B2 = Res.Find(2);
    const auto* B3 = Res.Find(3);
    REQUIRE(B1 != nullptr);
    REQUIRE(B2 != nullptr);
    REQUIRE(B3 != nullptr);

    // Whole outer+inner nest shares one uniform pinned set containing inner slots 0 and 1 plus residual outer slots.
    CHECK(B1->NumPinnedFPRs >= 3U);
    CHECK(B1->NumPinnedFPRs == B2->NumPinnedFPRs);
    CHECK(B1->PinnedFPRSlots == B2->PinnedFPRSlots);
    CHECK(B1->PinnedFPRSlots == B3->PinnedFPRSlots);
    CHECK(B2->HighLoads == 0U);
    CHECK(B2->HighStores == 0U);
    // Direct edge from outer header to inner loop (zero inner entry/exit overhead).
    REQUIRE(B1->Succs.size() == 1U);
    CHECK(B1->Succs[0] == 2U);
  }

  SECTION("High outer FPR pressure falls back cleanly to pinning the inner loop") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 5);

      E.SetCurrentCodeBlock(B[0]);
      E._Jump(B[1]);

      // Outer header has 12 live non-avx-high dynamic FPRs (exceeds MinDynamicFPRs with inner pins) plus 9 slots.
      E.SetCurrentCodeBlock(B[1]);
      for (uint32_t s = 2; s <= 10; ++s) {
        EmitHighRMW(E, s);
      }
      Ref Base = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref Inc = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < 12; ++i) {
        Live.push_back(E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Base, Inc));
      }
      Ref Acc = Live[0];
      for (uint32_t i = 1; i < Live.size(); ++i) {
        Acc = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Acc, Live[i]);
      }
      Ref St = E._StoreRegister(Acc, OpSize::i128Bit);
      St->Reg = PhysicalRegister(RegClass::FPRFixed, 3).Raw;
      E._Jump(B[2]);

      // Inner loop has low pressure and RMWs slots 0 and 1.
      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      EmitHighRMW(E, 1);
      Ref InnerCond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(InnerCond, E._InlineConstant(0), B[2], B[3], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[3]);
      Ref OuterCond = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(OuterCond, E._InlineConstant(0), B[1], B[4], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[4]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B1 = Res.Find(1);
    const auto* B2 = Res.Find(2);
    const auto* B3 = Res.Find(3);
    REQUIRE(B1 != nullptr);
    REQUIRE(B2 != nullptr);
    REQUIRE(B3 != nullptr);

    CHECK(B1->NumPinnedFPRs == 0U);
    CHECK(B3->NumPinnedFPRs == 0U);
    CHECK(B2->NumPinnedFPRs == 2U);
    CHECK(B2->HighLoads == 0U);
    CHECK(B2->HighStores == 0U);
  }
}

TEST_CASE("AVXHighPromotion - a partial write or syscall kills a loop-carried zero") {
  enum class Clobber { None, Partial, Syscall };
  for (auto Kind : {Clobber::None, Clobber::Partial, Clobber::Syscall}) {
    const auto Result = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 4);
      E.SetCurrentCodeBlock(B[0]);
      E._ContextClear(HighBegin, HighEnd - HighBegin);
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      if (Kind == Clobber::Partial) {
        Ref Value = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
        E._StoreContext(OpSize::i64Bit, RegClass::GPR, Value, SlotOffset(0) + 8);
      } else if (Kind == Clobber::Syscall) {
        E._Syscall();
      }
      E._Jump(B[2]);

      E.SetCurrentCodeBlock(B[2]);
      Ref High = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(0));
      Ref Doubled = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, High, High);
      E._StoreContextFPR(OpSize::i128Bit, Doubled, SlotOffset(0));
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[2], B[3], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRead(E, 0);
      EmitExit(E);
    });
    REQUIRE(Result.Find(2));
    CHECK(Result.Find(2)->NumPinnedFPRs == (Kind == Clobber::None ? 0 : 1));
    CHECK(Result.SpillSlots == 0);
  }
}

TEST_CASE("AVXHighPromotion - expanded zero algebra, self-op zero tracking, 4-round cascade, and negative guards") {
  SECTION("ProducesZero and TryFoldZeroVectorOp fold VBSL, VBlendMask, VUSDot, VSDot, VUQSub, VSQSub, VCMPGT, VEor3, VBcax, VUXTL, "
          "VSMull") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 3);

      E.SetCurrentCodeBlock(B[0]);
      E._ContextClear(HighBegin, HighEnd - HighBegin);
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      Ref X = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref Y = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref Z0 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(0));
      Ref Z1 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(1));

      // VBSL(0, X, Y) -> Y; VBSL(X, 0, 0) -> 0
      Ref BslPass = E._VBSL(OpSize::i128Bit, Z0, X, Y);
      Ref BslZero = E._VBSL(OpSize::i128Bit, X, Z0, Z1);
      E._StoreContextFPR(OpSize::i128Bit, BslZero, SlotOffset(0));

      // VBlendMask(X, Y, 0) -> X; VBlendMask(0, 0, X) -> 0
      Ref BlendPass = E._VBlendMask(OpSize::i128Bit, X, Y, Z0);
      Ref BlendZero = E._VBlendMask(OpSize::i128Bit, Z0, Z1, X);
      E._StoreContextFPR(OpSize::i128Bit, BlendZero, SlotOffset(1));

      // VUSDot(Acc, 0, X) -> Acc; VUSDot(0, 0, X) -> 0; VSDot(0, X, 0) -> 0
      Ref UsDotZero = E._VUSDot(OpSize::i128Bit, Z0, Z1, X);
      Ref SDotZero = E._VSDot(OpSize::i128Bit, Z0, X, Z1);
      E._StoreContextFPR(OpSize::i128Bit, UsDotZero, SlotOffset(2));
      E._StoreContextFPR(OpSize::i128Bit, SDotZero, SlotOffset(3));

      // VUQSub(0, X) -> 0; VSQSub(X, X) -> 0; VCMPGT(X, X) -> 0
      Ref UqZero = E._VUQSub(OpSize::i128Bit, OpSize::i16Bit, Z0, X);
      Ref SqSelf = E._VSQSub(OpSize::i128Bit, OpSize::i16Bit, X, X);
      Ref CmpSelf = E._VCMPGT(OpSize::i128Bit, OpSize::i32Bit, X, X);
      E._StoreContextFPR(OpSize::i128Bit, UqZero, SlotOffset(4));
      E._StoreContextFPR(OpSize::i128Bit, SqSelf, SlotOffset(5));
      E._StoreContextFPR(OpSize::i128Bit, CmpSelf, SlotOffset(6));

      // VEor3(0, X, X) -> 0; VBcax(0, X, X) -> 0; VUXTL(0) -> 0; VSMull(0, X) -> 0
      Ref Eor3Zero = E._VEor3(OpSize::i128Bit, Z0, X, X);
      Ref BcaxZero = E._VBcax(OpSize::i128Bit, Z0, X, X);
      Ref UxtlZero = E._VUXTL(OpSize::i128Bit, OpSize::i8Bit, Z0);
      Ref SMullZero = E._VSMull(OpSize::i128Bit, OpSize::i16Bit, Z0, X);
      E._StoreContextFPR(OpSize::i128Bit, Eor3Zero, SlotOffset(7));
      E._StoreContextFPR(OpSize::i128Bit, BcaxZero, SlotOffset(8));
      E._StoreContextFPR(OpSize::i128Bit, UxtlZero, SlotOffset(9));
      E._StoreContextFPR(OpSize::i128Bit, SMullZero, SlotOffset(10));

      Ref Keep = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, BslPass, BlendPass);
      Ref St = E._StoreRegister(Keep, OpSize::i128Bit);
      St->Reg = PhysicalRegister(RegClass::FPRFixed, 3).Raw;

      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[2]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B1 = Res.Find(1);
    REQUIRE(B1 != nullptr);
    CHECK(B1->NumPinnedFPRs == 0U);
    CHECK(B1->HighLoads == 0U);
    CHECK(B1->HighStores == 0U);
  }

  SECTION("Negative guards: VSQSub(0, X) and VBSL(X, 0, Y) must NOT fold to zero") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 2);

      E.SetCurrentCodeBlock(B[0]);
      E._ContextClear(HighBegin, HighEnd - HighBegin);
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      Ref X = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref Y = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref Z0 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(0));

      // Signed saturating 0 -s X == -X (nonzero for X != 0).
      Ref NegX = E._VSQSub(OpSize::i128Bit, OpSize::i16Bit, Z0, X);
      E._StoreContextFPR(OpSize::i128Bit, NegX, SlotOffset(0));

      // VBSL(Mask=X, True=0, False=Y) == ~X & Y (nonzero for ~X & Y != 0).
      Ref MaskedY = E._VBSL(OpSize::i128Bit, X, Z0, Y);
      E._StoreContextFPR(OpSize::i128Bit, MaskedY, SlotOffset(1));
      EmitExit(E);
    });

    const auto* B1 = Res.Find(1);
    REQUIRE(B1 != nullptr);
    CHECK(B1->HighLoads == 0U);
    CHECK(B1->HighStores == 2U);
  }

  SECTION("4-round RemoveRedundantZeroes convergence eliminates 3-hop reverse-order loop zero cascade") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 3);

      E.SetCurrentCodeBlock(B[0]);
      E._ContextClear(HighBegin, HighEnd - HighBegin);
      E._Jump(B[1]);

      // Reverse-order cascade: each round proves one more slot zero via VAdd(0, R) -> R and VXor(R, R) -> 0.
      E.SetCurrentCodeBlock(B[1]);
      Ref R1 = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref R2 = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref R3 = E._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);

      Ref L2 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(2));
      Ref S3 = E._VXor(OpSize::i128Bit, E._VAdd(OpSize::i128Bit, OpSize::i32Bit, L2, R3), R3);
      E._StoreContextFPR(OpSize::i128Bit, S3, SlotOffset(3));

      Ref L1 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(1));
      Ref S2 = E._VXor(OpSize::i128Bit, E._VAdd(OpSize::i128Bit, OpSize::i32Bit, L1, R2), R2);
      E._StoreContextFPR(OpSize::i128Bit, S2, SlotOffset(2));

      Ref L0 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(0));
      Ref S1 = E._VXor(OpSize::i128Bit, E._VAdd(OpSize::i128Bit, OpSize::i32Bit, L0, R1), R1);
      E._StoreContextFPR(OpSize::i128Bit, S1, SlotOffset(1));

      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[2]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B1 = Res.Find(1);
    REQUIRE(B1 != nullptr);
    CHECK(B1->NumPinnedFPRs == 0U);
    CHECK(B1->HighLoads == 0U);
    CHECK(B1->HighStores == 0U);
  }
}

TEST_CASE("AVXHighPromotion - loop-to-acyclic handoff via acyclic RegionDirtySlots") {
  SECTION("Dirty loop feeding acyclic diamond that clears at exit eliminates spill and reload on handoff") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 6);

      // B0: preheader -> B1 (loop)
      E.SetCurrentCodeBlock(B[0]);
      E._Jump(B[1]);

      // B1: loop RMW slot 0 -> {B1, B2}
      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      Ref LoopCond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(LoopCond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      // B2 -> {B3, B4} -> B5 (acyclic diamond reading/writing slot 0, ending with ContextClear + Exit).
      E.SetCurrentCodeBlock(B[2]);
      EmitHighRMW(E, 0);
      Ref BranchCond = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(BranchCond, E._InlineConstant(0), B[3], B[4], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRMW(E, 0);
      E._Jump(B[5]);

      E.SetCurrentCodeBlock(B[4]);
      EmitHighRMW(E, 0);
      E._Jump(B[5]);

      E.SetCurrentCodeBlock(B[5]);
      EmitHighRead(E, 0);
      E._ContextClear(HighBegin, HighEnd - HighBegin);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    // Walk B0 -> Entry -> Loop -> AcyclicHeader -> {BranchA, BranchB} -> Merge -> ClearSuffix
    // (block IDs are compacted when EliminateMatchingLoopHandoffs unlinks the spill/reload pair).
    const auto* B0 = Res.Find(0);
    REQUIRE(B0 != nullptr);
    REQUIRE(B0->Succs.size() == 1U);
    const auto* Entry = Res.Find(B0->Succs[0]);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->HighLoads == 1U);
    CHECK(Entry->HighStores == 0U);
    REQUIRE(Entry->Succs.size() == 1U);

    const auto* Loop = Res.Find(Entry->Succs[0]);
    REQUIRE(Loop != nullptr);
    REQUIRE(Loop->Succs.size() == 2U);
    CHECK(Loop->PinnedFPRSlots == 1ULL);
    CHECK(Loop->HighLoads == 0U);
    CHECK(Loop->HighStores == 0U);

    // Direct handoff from Loop to AcyclicHeader with ZERO intermediate spill or reload blocks!
    const uint32_t AcyclicHdrID = Loop->Succs[0] == Loop->ID ? Loop->Succs[1] : Loop->Succs[0];
    const auto* AcyclicHdr = Res.Find(AcyclicHdrID);
    REQUIRE(AcyclicHdr != nullptr);
    CHECK(AcyclicHdr->PinnedFPRSlots == 1ULL);
    CHECK(AcyclicHdr->HighLoads == 0U);
    CHECK(AcyclicHdr->HighStores == 0U);
    REQUIRE(AcyclicHdr->Succs.size() == 2U);

    uint32_t TotalHighLoads = 0;
    uint32_t TotalHighStores = 0;
    uint32_t PromotedBlocks = 0;
    for (const auto& B : Res.Blocks) {
      TotalHighLoads += B.HighLoads;
      TotalHighStores += B.HighStores;
      if (B.PinnedFPRSlots == 1ULL) {
        ++PromotedBlocks;
      }
    }
    CHECK(PromotedBlocks == 5U);
    CHECK(TotalHighLoads == 1U);  // Only the single loop-entry load (zero handoff reload!)
    CHECK(TotalHighStores == 0U); // Zero handoff spill and zero exit spill (killed by ContextClear)!
  }

  SECTION("Negative guard: dirty loop feeding read-only acyclic diamond with live-out exit MUST preserve loop exit spill") {
    const auto Res = RunAVXHighAndRA([](IREmitter& E) {
      auto B = CreateBlocks(E, 7);

      // B0 -> B1 (dirty loop RMW slot 0)
      E.SetCurrentCodeBlock(B[0]);
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      Ref LoopCond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(LoopCond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      // B2 -> {B3, B4} -> B5 -> B6: read-only acyclic diamond (does NOT overwrite slot 0; B6 exits live-out).
      E.SetCurrentCodeBlock(B[2]);
      EmitHighRead(E, 0);
      Ref BranchCond = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(BranchCond, E._InlineConstant(0), B[3], B[4], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[3]);
      EmitHighRead(E, 0);
      E._Jump(B[5]);

      E.SetCurrentCodeBlock(B[4]);
      EmitHighRead(E, 0);
      E._Jump(B[5]);

      E.SetCurrentCodeBlock(B[5]);
      EmitHighRead(E, 0);
      E._Jump(B[6]);

      E.SetCurrentCodeBlock(B[6]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B1 = Res.Find(1);
    REQUIRE(B1 != nullptr);
    CHECK(B1->PinnedFPRSlots == 1ULL);

    // Since the read-only diamond does not spill or kill slot 0 before exiting at B6,
    // slot 0 MUST be spilled to CPUState.avx_high[0] on at least one block along the exit path.
    uint32_t TotalHighStores = 0;
    for (const auto& B : Res.Blocks) {
      TotalHighStores += B.HighStores;
    }
    CHECK(TotalHighStores >= 1U);
  }
}

TEST_CASE("AVXHighPromotion - faulting ops preserve preceding avx_high stores across all dead-store passes") {
  auto EmitFaultingUDiv = [](IREmitter& E) {
    Ref Lo = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Div = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref Q = E._AllocateGPR(true);
    Ref R = E._AllocateGPR(true);
    E._UDiv(OpSize::i32Bit, Lo, E.Invalid(), Div, Q, R);
    Ref StQ = E._StoreRegister(Q, OpSize::i64Bit);
    StQ->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    Ref StR = E._StoreRegister(R, OpSize::i64Bit);
    StR->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
  };

  SECTION("RemoveDeadStores preserves avx_high store before faulting op") {
    // Models vpcmpeqd ymm0, ymm0, ymm0; div ecx; vzeroupper across a multiblock unit:
    // UDiv can raise SIGFPE (#DE), so the StoreContext(avx_high[0]) before UDiv is live at the fault
    // and must NOT be dropped by RemoveDeadStores due to the trailing ContextClear.
    const auto Res = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 2);

      E.SetCurrentCodeBlock(B[0]);
      Ref Val = E._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      E._StoreContextFPR(OpSize::i128Bit, Val, HighBegin);
      EmitFaultingUDiv(E);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      EmitExit(E);
    });

    const auto* B0 = Res.Find(0);
    REQUIRE(B0 != nullptr);
    CHECK(B0->HighStores >= 1U);
  }

  SECTION("RebuildBlockRecords preserves faulting op after narrowing ContextClear") {
    // B0 zeroes all slots; loop B1 dirties non-adjacent slots {0, 2}; exit B2 executes UDiv then ContextClear.
    // NarrowRedundantContextClears narrows B2's ContextClear to {0, 2} and calls RebuildBlockRecords(2).
    // RebuildBlockRecords must keep UDiv in B2's records so SummarizeAll does not mark {0, 2} dead on entry
    // to B2 and elide B1's exit spills before UDiv.
    const auto Res = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 3);

      E.SetCurrentCodeBlock(B[0]);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      EmitHighRMW(E, 2);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[2]);
      EmitFaultingUDiv(E);
      E._ContextClear(HighBegin, sizeof(FEXCore::Core::CPUState::avx_high));
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B1 = Res.Find(1);
    REQUIRE(B1 != nullptr);
    CHECK(B1->NumPinnedFPRs == 2U);
    REQUIRE(B1->Succs.size() == 2U);
    const uint32_t ExitID = B1->Succs[0] == 1U ? B1->Succs[1] : B1->Succs[0];
    CHECK(ExitID != 2U);
    const auto* ExitSpill = Res.Find(ExitID);
    REQUIRE(ExitSpill != nullptr);
    CHECK(ExitSpill->HighStores == 2U);
    REQUIRE(ExitSpill->Succs.size() == 1U);
    CHECK(ExitSpill->Succs[0] == 2U);
  }

  SECTION("RemovePostPromotionDeadStores preserves avx_high store before faulting op") {
    // B0 writes a live value to slot 0, executes a faulting UDiv, then zeros slot 0 before loop B1.
    // Promoting B1 uses ZeroAtEntry for slot 0 and triggers RemovePostPromotionDeadStores on unpinned B0,
    // which may eliminate the post-UDiv zero store but must preserve the pre-UDiv store.
    const auto Res = RunAVXHighAndRA([&](IREmitter& E) {
      auto B = CreateBlocks(E, 3);

      E.SetCurrentCodeBlock(B[0]);
      Ref Val = E._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      E._StoreContextFPR(OpSize::i128Bit, Val, SlotOffset(0));
      EmitFaultingUDiv(E);
      Ref Zero = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
      E._StoreContextFPR(OpSize::i128Bit, Zero, SlotOffset(0));
      E._Jump(B[1]);

      E.SetCurrentCodeBlock(B[1]);
      EmitHighRMW(E, 0);
      Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      E._CondJump(Cond, E._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      E.SetCurrentCodeBlock(B[2]);
      EmitExit(E);
    });

    CHECK(Res.SpillSlots == 0U);
    const auto* B0 = Res.Find(0);
    const auto* B1 = Res.Find(1);
    REQUIRE(B0 != nullptr);
    REQUIRE(B1 != nullptr);
    CHECK(B1->PinnedFPRSlots == 1ULL);
    REQUIRE(B0->Succs.size() == 1U);
    const auto* Entry = Res.Find(B0->Succs[0]);
    REQUIRE(Entry != nullptr);
    CHECK(Entry->ID >= 3U);
    CHECK(Entry->ZeroConsts == 1U);
    CHECK(B0->HighStores == 1U);
  }
}
