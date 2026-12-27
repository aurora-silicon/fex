// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/RegisterAllocationData.h"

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

constexpr uint32_t TestGPRFixed = 18;
constexpr uint32_t TestFPRFixed = 16;

void ConfigureRA(RegisterAllocationPass* Pass, uint32_t NumGPR = 7, uint32_t NumFPR = 14, uint32_t PairRegs = 4) {
  Pass->AddRegisters(RegClass::GPR, NumGPR);
  Pass->AddRegisters(RegClass::GPRFixed, TestGPRFixed);
  Pass->AddRegisters(RegClass::FPR, NumFPR);
  Pass->AddRegisters(RegClass::FPRFixed, TestFPRFixed);
  Pass->SetNumPairRegs(PairRegs);
}

bool IsHighContextAccess(uint32_t Offset, uint32_t Size) {
  return Size > 0 && Offset >= HighBegin && Offset + Size <= HighEnd;
}

struct BlockSummary {
  uint32_t ID {};
  uint8_t NumPinnedFPRs {};
  uint64_t PinnedFPRSlots {};
  uint32_t HighLoads {};
  uint32_t HighStores {};
  uint32_t ContextClears {};
  uint32_t OpCounts[OP_LAST + 1] {};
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

  uint32_t TotalOp(IROps Op) const {
    uint32_t Sum = 0;
    for (const auto& B : Blocks) {
      Sum += B.OpCounts[Op];
    }
    return Sum;
  }
};

PassSummary CollectSummary(const IRListView& View) {
  PassSummary S {};
  S.SpillSlots = View.GetHeader()->SpillSlots;

  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
    BlockSummary BS {};
    BS.ID = BlockOp->ID;
    BS.NumPinnedFPRs = BlockOp->NumPinnedFPRs;
    BS.PinnedFPRSlots = BlockOp->PinnedFPRSlots;

    for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
      if (IROp->Op <= OP_LAST) {
        ++BS.OpCounts[IROp->Op];
      }
      switch (IROp->Op) {
      case OP_LOADCONTEXT: {
        const auto* Op = IROp->C<IROp_LoadContext>();
        if (IsHighContextAccess(Op->Offset, OpSizeToSize(IROp->Size))) {
          ++BS.HighLoads;
        }
        break;
      }
      case OP_LOADCONTEXTPAIR: {
        const auto* Op = IROp->C<IROp_LoadContextPair>();
        if (IsHighContextAccess(Op->Offset, OpSizeToSize(IROp->Size) * 2)) {
          BS.HighLoads += 2;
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
      case OP_CONTEXTCLEAR: ++BS.ContextClears; break;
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

void EmitHighRead(IREmitter& E, uint32_t Slot, uint32_t DestFPR = 2) {
  Ref Hi = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(Slot));
  Ref St = E._StoreRegister(Hi, OpSize::i128Bit);
  St->Reg = PhysicalRegister(RegClass::FPRFixed, DestFPR).Raw;
}

std::vector<OrderedNode*> CreateBlocks(IREmitter& E, uint32_t Count) {
  E.ReownOrClaimBuffer();
  auto Header = E._IRHeader(E.Invalid(), 0x70000, 0, Count, 0, 0);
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

template<typename BuildFn>
PassSummary RunPassAndValidate(BuildFn&& Build) {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter E(Alloc, false);
  Build(E);

  auto Promo = CreateAVXHighPromotionPass(/*Is64BitMode=*/true);
  Promo->Run(&E);

  auto RA = CreateRegisterAllocationPass(nullptr);
  ConfigureRA(static_cast<RegisterAllocationPass*>(RA.get()));
  RA->Run(&E);

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  auto Validator = Validation::CreateIRValidation();
  Validator->Run(&E);
#endif

  return CollectSummary(E.ViewIR());
}
} // namespace

TEST_CASE("AVXHighPromotion - TryFoldZeroVectorOp folds VTBL2, VBSL, VBlendMask, shifts, VMLA/VMLS, and VExtr") {
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 2);

    // B0 zeroes slots 0..3 and jumps to B1.
    E.SetCurrentCodeBlock(B[0]);
    Ref Z = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    for (uint32_t s = 0; s < 4; ++s) {
      E._StoreContextFPR(OpSize::i128Bit, Z, SlotOffset(s));
    }
    E._Jump(B[1]);

    // B1 loads zeroed slots 0..3 and feeds VTBL2, VBSL, VBlendMask, shifts, VMLA/VMLS, and VExtr.
    E.SetCurrentCodeBlock(B[1]);
    Ref Z0 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(0));
    Ref Z1 = E._LoadContextFPR(OpSize::i128Bit, SlotOffset(1));
    Ref A = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref BReg = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
    Ref Mask = E._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);

    // VTBL2(A, 0, Mask) -> VTBL1(A, Mask)
    Ref Tbl = E._VTBL2(OpSize::i128Bit, A, Z0, Mask);
    // VBSL(Mask, 0, A) -> VAndn(A, Mask); VBlendMask(0, A, Mask) -> VAnd(A, Mask)
    Ref Bsl = E._VBSL(OpSize::i128Bit, Mask, Z0, A);
    Ref Blm = E._VBlendMask(OpSize::i128Bit, Z1, BReg, Mask);
    // Zero-count variable shifts -> identity
    Ref Sh1 = E._VUShl(OpSize::i128Bit, OpSize::i32Bit, Tbl, Z0, true);
    Ref Sh2 = E._VSShr(OpSize::i128Bit, OpSize::i32Bit, Bsl, Z1, true);
    // VMLA with zero multiplicand -> Acc; VMLA with zero Acc -> VMul
    Ref MlaAcc = E._VMLA(OpSize::i32Bit, Z0, A, Blm);
    Ref MlaMul = E._VMLA(OpSize::i32Bit, A, BReg, Z1);
    // VExtr(Lower=Z0, Upper=A, Index=24) -> Zero; VExtr(Lower=A, Upper=B, Index=0) -> B
    Ref ExtZero = E._VExtr(OpSize::i128Bit, OpSize::i8Bit, Z0, A, 24);
    Ref ExtId = E._VExtr(OpSize::i128Bit, OpSize::i8Bit, A, MlaMul, 0);

    // Combine all live results so DCE keeps every folded op.
    Ref Sum = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, Sh1, Sh2);
    Sum = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, Sum, MlaAcc);
    Sum = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, Sum, ExtId);
    Sum = E._VAdd(OpSize::i128Bit, OpSize::i32Bit, Sum, ExtZero);
    Ref St = E._StoreRegister(Sum, OpSize::i128Bit);
    St->Reg = PhysicalRegister(RegClass::FPRFixed, 4).Raw;
    EmitExit(E);
  });

  CHECK(Res.TotalOp(OP_VTBL2) == 0U);
  CHECK(Res.TotalOp(OP_VTBL1) == 1U);
  CHECK(Res.TotalOp(OP_VBSL) == 0U);
  CHECK(Res.TotalOp(OP_VBLENDMASK) == 0U);
  CHECK(Res.TotalOp(OP_VANDN) >= 1U);
  CHECK(Res.TotalOp(OP_VAND) >= 1U);
  CHECK(Res.TotalOp(OP_VUSHL) == 0U);
  CHECK(Res.TotalOp(OP_VSSHR) == 0U);
  CHECK(Res.TotalOp(OP_VMLA) == 0U);
  CHECK(Res.TotalOp(OP_VMUL) == 1U);
  CHECK(Res.TotalOp(OP_VEXTR) == 0U);
  CHECK(Res.SpillOps == 0U);
}

TEST_CASE("AVXHighPromotion - loop with pinned slots narrows in-loop ContextClear even when WorthHoisting is zero") {
  // B0 -> B1 (loop reading slots 0..11 before ContextClear(0..11) and writing non-zero to 0..7 after) -> B2 (reads 0..11).
  // Every slot 0..11 is read before ContextClear, so DeadAtEntry == 0 and HeaderZeroAtEntry == 0 (WorthHoisting == 0).
  // Slots 0..7 have Read+NonZeroWrite and take all 8 pinned FPRs; dropping Pins.Slots narrows the 12-slot ContextClear
  // down to 4 stores for slots 8..11 even without any hoisted ClearOnly slots.
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 3);

    E.SetCurrentCodeBlock(B[0]);
    E._Jump(B[1]);

    E.SetCurrentCodeBlock(B[1]);
    for (uint32_t s = 0; s < 12; ++s) {
      EmitHighRead(E, s, s);
    }
    E._ContextClear(HighBegin, 12 * HighSize);
    Ref Add = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    for (uint32_t s = 0; s < 8; ++s) {
      Ref Cur = E._LoadRegister(s, RegClass::FPR, OpSize::i128Bit);
      Ref ResVal = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Cur, Add);
      E._StoreContextFPR(OpSize::i128Bit, ResVal, SlotOffset(s));
    }
    Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(Cond, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[2]);
    for (uint32_t s = 0; s < 12; ++s) {
      EmitHighRead(E, s, s);
    }
    EmitExit(E);
  });

  const auto* LoopBlock = Res.Find(1);
  REQUIRE(LoopBlock != nullptr);
  CHECK(LoopBlock->NumPinnedFPRs == 8U);
  CHECK(LoopBlock->ContextClears == 0U);
  CHECK(LoopBlock->HighStores <= 4U);
  CHECK(Res.SpillOps == 0U);
}

TEST_CASE("AVXHighPromotion - superset loop handoff aligns pin order and skips spilling/reloading shared pins") {
  // B0 -> B1 (Loop A pins {2, 5}) -> B2 (Loop B pins {0, 2, 5}) -> B3 (reads 0, 2, 5).
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 4);

    E.SetCurrentCodeBlock(B[0]);
    E._Jump(B[1]);

    // Loop A: RMW slots 2 and 5.
    E.SetCurrentCodeBlock(B[1]);
    EmitHighRMW(E, 2);
    EmitHighRMW(E, 5);
    Ref CondA = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondA, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

    // Loop B: RMW slots 0, 2, and 5.
    E.SetCurrentCodeBlock(B[2]);
    EmitHighRMW(E, 0);
    EmitHighRMW(E, 2);
    EmitHighRMW(E, 5);
    Ref CondB = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondB, E._InlineConstant(0), B[3], B[2], CondClass::NEQ, OpSize::i64Bit);

    // B3: read slots 0, 2, 5.
    E.SetCurrentCodeBlock(B[3]);
    EmitHighRead(E, 0, 2);
    EmitHighRead(E, 2, 3);
    EmitHighRead(E, 5, 4);
    EmitExit(E);
  });

  const auto* LoopA = Res.Find(1);
  const auto* LoopB = Res.Find(2);
  REQUIRE(LoopA != nullptr);
  REQUIRE(LoopB != nullptr);
  CHECK(LoopA->NumPinnedFPRs == 2U);
  CHECK(LoopA->PinnedFPRSlots == 0x0603ULL); // Pin0=slot2 (3), Pin1=slot5 (6)
  CHECK(LoopB->NumPinnedFPRs == 3U);
  CHECK(LoopB->PinnedFPRSlots == 0x010603ULL); // Aligned: Pin0=slot2 (3), Pin1=slot5 (6), Pin2=slot0 (1)

  // Find the handoff block between LoopA (B1) and LoopB (B2).
  REQUIRE(LoopA->Succs.size() == 2U);
  const uint32_t HandoffID = LoopA->Succs[0] == 1 ? LoopA->Succs[1] : LoopA->Succs[0];
  const auto* Handoff = Res.Find(HandoffID);
  REQUIRE(Handoff != nullptr);
  CHECK(Handoff->NumPinnedFPRs == 3U);
  CHECK(Handoff->PinnedFPRSlots == 0x0603ULL);
  CHECK(Handoff->HighStores == 0U); // Shared slots 2 and 5 are NOT spilled!
  CHECK(Handoff->HighLoads == 1U);  // Only slot 0 is loaded into Pin2!
  REQUIRE(Handoff->Succs.size() == 1U);
  CHECK(Handoff->Succs[0] == 2U);
  CHECK(Res.SpillOps == 0U);
}

TEST_CASE("AVXHighPromotion - subset loop handoff spills only dropped pin and skips reloading shared pins") {
  // B0 -> B1 (Loop A pins {0, 2, 5}) -> B2 (Loop B pins {0, 2}) -> B3 (reads 0, 2, 5).
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 4);

    E.SetCurrentCodeBlock(B[0]);
    E._Jump(B[1]);

    // Loop A: RMW slots 0, 2, 5.
    E.SetCurrentCodeBlock(B[1]);
    EmitHighRMW(E, 0);
    EmitHighRMW(E, 2);
    EmitHighRMW(E, 5);
    Ref CondA = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondA, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

    // Loop B: RMW slots 0 and 2.
    E.SetCurrentCodeBlock(B[2]);
    EmitHighRMW(E, 0);
    EmitHighRMW(E, 2);
    Ref CondB = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondB, E._InlineConstant(0), B[3], B[2], CondClass::NEQ, OpSize::i64Bit);

    // B3: read slots 0, 2, 5.
    E.SetCurrentCodeBlock(B[3]);
    EmitHighRead(E, 0, 2);
    EmitHighRead(E, 2, 3);
    EmitHighRead(E, 5, 4);
    EmitExit(E);
  });

  const auto* LoopA = Res.Find(1);
  const auto* LoopB = Res.Find(2);
  REQUIRE(LoopA != nullptr);
  REQUIRE(LoopB != nullptr);
  CHECK(LoopA->NumPinnedFPRs == 3U);
  CHECK(LoopA->PinnedFPRSlots == 0x060301ULL);
  CHECK(LoopB->NumPinnedFPRs == 2U);
  CHECK(LoopB->PinnedFPRSlots == 0x0301ULL);

  REQUIRE(LoopA->Succs.size() == 2U);
  const uint32_t HandoffID = LoopA->Succs[0] == 1 ? LoopA->Succs[1] : LoopA->Succs[0];
  const auto* Handoff = Res.Find(HandoffID);
  REQUIRE(Handoff != nullptr);
  CHECK(Handoff->NumPinnedFPRs == 3U);
  CHECK(Handoff->PinnedFPRSlots == 0x060301ULL);
  CHECK(Handoff->HighStores == 1U); // Only dropped slot 5 is spilled!
  CHECK(Handoff->HighLoads == 0U);  // Zero reloads for shared slots 0 and 2!
  REQUIRE(Handoff->Succs.size() == 1U);
  CHECK(Handoff->Succs[0] == 2U);
  CHECK(Res.SpillOps == 0U);
}

TEST_CASE("AVXHighPromotion - partial-spill handoff spills read-only shared pin without reloading either pin") {
  // B0 -> B1 (Loop A RMWs {0, 1}) -> B2 (Loop B reads {0} only and RMWs {1}) -> B3 (reads {0, 1}).
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 4);

    E.SetCurrentCodeBlock(B[0]);
    E._Jump(B[1]);

    E.SetCurrentCodeBlock(B[1]);
    EmitHighRMW(E, 0);
    EmitHighRMW(E, 1);
    Ref CondA = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondA, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[2]);
    EmitHighRead(E, 0, 3);
    EmitHighRMW(E, 1);
    Ref CondB = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondB, E._InlineConstant(0), B[3], B[2], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[3]);
    EmitHighRead(E, 0, 2);
    EmitHighRead(E, 1, 3);
    EmitExit(E);
  });

  const auto* LoopA = Res.Find(1);
  const auto* LoopB = Res.Find(2);
  REQUIRE(LoopA != nullptr);
  REQUIRE(LoopB != nullptr);
  CHECK(LoopA->PinnedFPRSlots == 0x0201ULL);
  CHECK(LoopB->PinnedFPRSlots == 0x0201ULL);

  REQUIRE(LoopA->Succs.size() == 2U);
  const uint32_t HandoffID = LoopA->Succs[0] == 1 ? LoopA->Succs[1] : LoopA->Succs[0];
  const auto* Handoff = Res.Find(HandoffID);
  REQUIRE(Handoff != nullptr);
  CHECK(Handoff->HighStores == 1U); // Only slot 0 (not dirty in Loop B) is spilled!
  CHECK(Handoff->HighLoads == 0U);  // Neither slot 0 nor slot 1 is reloaded!
  REQUIRE(Handoff->Succs.size() == 1U);
  CHECK(Handoff->Succs[0] == 2U);
  CHECK(Res.SpillOps == 0U);
}

TEST_CASE("AVXHighPromotion - DirectClear folds loop-invariant zero slot proven zero on entry") {
  // B0 stores zero to slot 0 -> B1 reads slot 0 before storing zero to slot 0 -> B2 reads slot 0.
  // Slot 0 is NOT DeadAtEntry (read first in B1), yet IS ZeroAtAllEntries, so DirectClear eliminates
  // both the in-loop load and zero store without burning a pinned FPR.
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 3);

    E.SetCurrentCodeBlock(B[0]);
    Ref Z0 = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    E._StoreContextFPR(OpSize::i128Bit, Z0, SlotOffset(0));
    E._Jump(B[1]);

    E.SetCurrentCodeBlock(B[1]);
    EmitHighRead(E, 0, 2);
    Ref Z1 = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    E._StoreContextFPR(OpSize::i128Bit, Z1, SlotOffset(0));
    Ref Cond = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(Cond, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[2]);
    EmitHighRead(E, 0, 3);
    EmitExit(E);
  });

  const auto* LoopBlock = Res.Find(1);
  REQUIRE(LoopBlock != nullptr);
  CHECK(LoopBlock->NumPinnedFPRs == 0U);
  CHECK(LoopBlock->HighLoads == 0U);
  CHECK(LoopBlock->HighStores == 0U);
  CHECK(Res.SpillOps == 0U);
}

TEST_CASE("AVXHighPromotion - handoff preserves EntryClear when it overlaps SrcMask") {
  // B0 -> B1 (Loop A RMWs {0, 1}) -> B2 (Loop B pins {0} and DirectClears {1}) -> B3 (reads {0, 1}).
  // Loop B's synthesized Entry block has EntryClear == {1} which overlaps SrcMask == {0, 1}, so
  // EliminateMatchingLoopHandoffs must NOT bypass the spill+clear transition.
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 4);

    E.SetCurrentCodeBlock(B[0]);
    E._Jump(B[1]);

    E.SetCurrentCodeBlock(B[1]);
    EmitHighRMW(E, 0);
    EmitHighRMW(E, 1);
    Ref CondA = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondA, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[2]);
    EmitHighRMW(E, 0);
    Ref Z = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    E._StoreContextFPR(OpSize::i128Bit, Z, SlotOffset(1));
    Ref CondB = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondB, E._InlineConstant(0), B[3], B[2], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[3]);
    EmitHighRead(E, 0, 2);
    EmitHighRead(E, 1, 3);
    EmitExit(E);
  });

  const auto* LoopA = Res.Find(1);
  const auto* LoopB = Res.Find(2);
  REQUIRE(LoopA != nullptr);
  REQUIRE(LoopB != nullptr);
  CHECK(LoopA->NumPinnedFPRs == 2U);
  CHECK(LoopB->NumPinnedFPRs == 1U);
  CHECK(LoopB->HighStores == 0U);

  // Follow LoopA's exit chain to LoopB and verify slot 1 is still zero-stored before LoopB.
  REQUIRE(LoopA->Succs.size() == 2U);
  uint32_t Cur = LoopA->Succs[0] == 1 ? LoopA->Succs[1] : LoopA->Succs[0];
  uint32_t TotalHighStoresOnTransition = 0;
  for (uint32_t Steps = 0; Steps < 4 && Cur != 2U; ++Steps) {
    const auto* B = Res.Find(Cur);
    REQUIRE(B != nullptr);
    TotalHighStoresOnTransition += B->HighStores;
    REQUIRE(B->Succs.size() == 1U);
    Cur = B->Succs[0];
  }
  CHECK(Cur == 2U);
  CHECK(TotalHighStoresOnTransition >= 1U);
  CHECK(Res.SpillOps == 0U);
}

TEST_CASE("AVXHighPromotion - wide 1-to-8 superset handoff stays spill-free") {
  // B0 -> B1 (Loop A pins {3}) -> B2 (Loop B pins {0..7}, aligned with 3 first) -> B3 (reads {0..7}).
  auto Res = RunPassAndValidate([](IREmitter& E) {
    auto B = CreateBlocks(E, 4);

    E.SetCurrentCodeBlock(B[0]);
    E._Jump(B[1]);

    E.SetCurrentCodeBlock(B[1]);
    EmitHighRMW(E, 3);
    Ref CondA = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondA, E._InlineConstant(0), B[2], B[1], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[2]);
    for (uint32_t s = 0; s < 8; ++s) {
      EmitHighRMW(E, s);
    }
    Ref CondB = E._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    E._CondJump(CondB, E._InlineConstant(0), B[3], B[2], CondClass::NEQ, OpSize::i64Bit);

    E.SetCurrentCodeBlock(B[3]);
    for (uint32_t s = 0; s < 8; ++s) {
      EmitHighRead(E, s, s);
    }
    EmitExit(E);
  });

  const auto* LoopA = Res.Find(1);
  const auto* LoopB = Res.Find(2);
  REQUIRE(LoopA != nullptr);
  REQUIRE(LoopB != nullptr);
  CHECK(LoopA->NumPinnedFPRs == 1U);
  CHECK(LoopA->PinnedFPRSlots == 0x04ULL);
  CHECK(LoopB->NumPinnedFPRs == 8U);
  CHECK((LoopB->PinnedFPRSlots & 0xFFULL) == 0x04ULL);

  REQUIRE(LoopA->Succs.size() == 2U);
  const uint32_t HandoffID = LoopA->Succs[0] == 1 ? LoopA->Succs[1] : LoopA->Succs[0];
  const auto* Handoff = Res.Find(HandoffID);
  REQUIRE(Handoff != nullptr);
  CHECK(Handoff->HighStores == 0U);
  CHECK(Handoff->HighLoads == 7U); // Only the 7 newly pinned slots are loaded; slot 3 stays in its pinned FPR!
  CHECK(Res.SpillOps == 0U);
}
