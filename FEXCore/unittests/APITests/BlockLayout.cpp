// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Core/JIT/BlockLayout.h"
#include "Interface/Core/JIT/LazyAFPAnalysis.h"
#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/IR/IREmitter.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <utility>

using namespace FEXCore::IR;
using FEXCore::CPU::AnalyzeLazyAFP;
using FEXCore::CPU::AnalyzeMultiblockSuspend;
using FEXCore::CPU::BlockLayoutState;
using FEXCore::CPU::CanInvertCondJump;
using FEXCore::CPU::ComputeBlockLayoutOrder;
using FEXCore::CPU::InvertCondClass;
using FEXCore::CPU::LazyAFPAnalysis;
using FEXCore::CPU::MultiblockSuspendAnalysis;

namespace {
enum class TermKind : uint8_t {
  Jump,
  CondJump,
  ExitReturn,
  ExitSerialize,
  ExitCheckTF,
  ExitCallWithReturn,
  ExitCallNoReturn,
  Break,
  Syscall,
  CallbackReturn,
  Thunk,
};

struct BlockDesc {
  bool EntryPoint {false};
  bool HasWork {true}; ///< Emits a non-trivial IR op before terminator when true
  bool UsesFP {false};
  TermKind Term {TermKind::ExitReturn};
  int Target0 {-1}; ///< Jump target, CondJump TrueBlock, or CallReturnBlock
  int Target1 {-1}; ///< CondJump FalseBlock
  uint32_t GuestOffset {0};
};

struct BuiltIR {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit;
  fextl::vector<Ref> Blocks;

  BuiltIR()
    : Emit(Alloc, false) { }

  void Build(std::initializer_list<BlockDesc> Specs) {
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
    Blocks.clear();
    for (const auto& Spec : Specs) {
      auto Block = Emit.CreateCodeNode(Spec.EntryPoint);
      if (Spec.GuestOffset != 0) {
        Block.first->GuestEntryOffset = Spec.GuestOffset;
      }
      if (!Blocks.empty()) {
        Emit.LinkCodeBlocks(Blocks.back(), Block);
      }
      Blocks.push_back(Block);
    }
    Header.first->Blocks = Emit.WrapNode(Blocks[0]);

    size_t Idx = 0;
    for (const auto& Spec : Specs) {
      Emit.SetCurrentCodeBlock(Blocks[Idx]);
      if (Spec.HasWork) {
        Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      }
      if (Spec.UsesFP) {
        Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      }

      switch (Spec.Term) {
      case TermKind::Jump: Emit._Jump(Blocks[Spec.Target0]); break;
      case TermKind::CondJump: {
        Ref CondVal = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
        Emit._CondJump(CondVal, Emit._InlineConstant(0), Blocks[Spec.Target0], Blocks[Spec.Target1], CondClass::NEQ, OpSize::i64Bit);
        break;
      }
      case TermKind::ExitReturn:
        Emit._ExitFunction(OpSize::i64Bit, Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BranchHint::Return, Emit.Invalid(),
                           Emit.Invalid());
        break;
      case TermKind::ExitSerialize:
        Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::Serialize, Emit.Invalid(), Emit.Invalid());
        break;
      case TermKind::ExitCheckTF:
        Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::CheckTF, Emit.Invalid(), Emit.Invalid());
        break;
      case TermKind::ExitCallWithReturn: {
        Ref RetAddr = Emit._InlineEntrypointOffset(OpSize::i64Bit, 0x10);
        Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0x1000), BranchHint::Call, RetAddr, Blocks[Spec.Target0]);
        break;
      }
      case TermKind::ExitCallNoReturn:
        Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0x1000), BranchHint::Call, Emit.Invalid(), Emit.Invalid());
        break;
      case TermKind::Break: Emit._Break(FEXCore::IR::BreakDefinition {}, Emit.Invalid()); break;
      case TermKind::Syscall: Emit._Syscall(); break;
      case TermKind::CallbackReturn: Emit._CallbackReturn(); break;
      case TermKind::Thunk: {
        Ref Arg = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
        Emit._Thunk(Arg, {});
        break;
      }
      }
      ++Idx;
    }
  }

  IRListView View() {
    return Emit.ViewIR();
  }
};

IROp_CondJump MakeCondJumpOp(CondClass Cond, bool FromNZCV, uint8_t TrueFF = 0, uint8_t FalseFF = 0) {
  IROp_CondJump Op;
  std::memset(&Op, 0, sizeof(Op));
  Op.Cond = Cond;
  Op.FromNZCV = FromNZCV;
  Op.TrueFloatFlags = TrueFF;
  Op.FalseFloatFlags = FalseFF;
  return Op;
}

fextl::vector<uint32_t> VerifyAndExtractOrder(const IRListView& IR, BlockLayoutState& State) {
  ComputeBlockLayoutOrder(IR, State);
  const uint32_t BlockCount = IR.GetHeader()->BlockCount;
  REQUIRE(State.OrderedBlocks.size() == BlockCount);
  REQUIRE(State.LayoutPos.size() == BlockCount);
  REQUIRE(State.NextBlockID.size() == BlockCount);

  if (BlockCount > 0) {
    // Entry block (block 0) must stay first so CodeBegin / EntryPoints / HotCount remain at offset 0.
    CHECK(State.OrderedBlocks[0].BlockOp->ID == 0);
    CHECK(State.LayoutPos[0] == 0);
  }

  fextl::vector<uint8_t> Seen(BlockCount, 0);
  fextl::vector<uint32_t> Order;
  Order.reserve(BlockCount);
  for (uint32_t Pos = 0; Pos < BlockCount; ++Pos) {
    const uint32_t ID = State.OrderedBlocks[Pos].BlockOp->ID;
    REQUIRE(ID < BlockCount);
    CHECK(Seen[ID] == 0);
    Seen[ID] = 1;
    CHECK(State.LayoutPos[ID] == Pos);
    const uint32_t ExpectedNext = (Pos + 1 < BlockCount) ? State.OrderedBlocks[Pos + 1].BlockOp->ID : BlockLayoutState::InvalidBlockID;
    CHECK(State.GetNextBlockID(ID) == ExpectedNext);
    Order.push_back(ID);
  }
  return Order;
}
} // namespace

TEST_CASE("BlockLayout - InvertCondClass and CanInvertCondJump cover all conditions accurately") {
  constexpr std::array<std::pair<CondClass, CondClass>, 11> Pairs {{
    {CondClass::EQ, CondClass::NEQ},
    {CondClass::UGE, CondClass::ULT},
    {CondClass::MI, CondClass::PL},
    {CondClass::VS, CondClass::VC},
    {CondClass::UGT, CondClass::ULE},
    {CondClass::SGE, CondClass::SLT},
    {CondClass::SGT, CondClass::SLE},
    {CondClass::TSTZ, CondClass::TSTNZ},
    {CondClass::FLU, CondClass::FGE},
    {CondClass::FLEU, CondClass::FGT},
    {CondClass::FU, CondClass::FNU},
  }};

  for (const auto [A, B] : Pairs) {
    REQUIRE(InvertCondClass(A) == B);
    REQUIRE(InvertCondClass(B) == A);

    const IROp_CondJump OpA = MakeCondJumpOp(A, true);
    CHECK(CanInvertCondJump(&OpA));

    const IROp_CondJump OpB = MakeCondJumpOp(B, true);
    CHECK(CanInvertCondJump(&OpB));
  }

  CHECK_FALSE(InvertCondClass(CondClass::AL).has_value());
  {
    const IROp_CondJump AlwaysOp = MakeCondJumpOp(CondClass::AL, true);
    CHECK_FALSE(CanInvertCondJump(&AlwaysOp));
  }

  // Float-flag CondJumps are only invertible for the 4 RFCE float comparisons with FromNZCV.
  for (const CondClass C : {CondClass::FGT, CondClass::FGE, CondClass::FLU, CondClass::FLEU}) {
    const IROp_CondJump OpTrueFF = MakeCondJumpOp(C, true, 1, 0);
    CHECK(CanInvertCondJump(&OpTrueFF));

    const IROp_CondJump OpFalseFF = MakeCondJumpOp(C, true, 0, 2);
    CHECK(CanInvertCondJump(&OpFalseFF));

    const IROp_CondJump OpNoNZCV = MakeCondJumpOp(C, false, 0, 2);
    CHECK_FALSE(CanInvertCondJump(&OpNoNZCV));
  }

  for (const CondClass C : {CondClass::EQ, CondClass::SLT, CondClass::FU, CondClass::FNU}) {
    const IROp_CondJump Op = MakeCondJumpOp(C, true, 1, 0);
    CHECK_FALSE(CanInvertCondJump(&Op));
  }
}

TEST_CASE("BlockLayout - Fast paths for 1 and 2 blocks preserve order and populate NextBlockID") {
  BlockLayoutState State;

  SECTION("1 block") {
    BuiltIR Built;
    Built.Build({{.EntryPoint = true, .Term = TermKind::ExitReturn}});
    const auto Order = VerifyAndExtractOrder(Built.View(), State);
    CHECK(Order == fextl::vector<uint32_t> {0});
  }

  SECTION("2 blocks with CondJump true->1, false->0 self-loop") {
    BuiltIR Built;
    Built.Build({
      {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 1, .Target1 = 0},
      {.Term = TermKind::ExitReturn},
    });
    const auto Order = VerifyAndExtractOrder(Built.View(), State);
    CHECK(Order == fextl::vector<uint32_t> {0, 1});
    CHECK(State.GetNextBlockID(0) == 1);
    CHECK(State.GetNextBlockID(1) == BlockLayoutState::InvalidBlockID);
  }
}

TEST_CASE("BlockLayout - Hot loop with interleaved cold exits packs loop contiguously and sinks cold exits") {
  BuiltIR Built;
  // B0: CondJump(True=B2_loop, False=B1_early_ret)
  // B1: ExitReturn (interleaved early exit)
  // B2: CondJump(True=B4_body, False=B3_trap_break)
  // B3: Break (interleaved cold trap)
  // B4: CondJump(True=B2_loop, False=B5_normal_ret)
  // B5: ExitReturn (normal loop exit)
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 2, .Target1 = 1},
    {.Term = TermKind::ExitReturn},
    {.Term = TermKind::CondJump, .Target0 = 4, .Target1 = 3},
    {.Term = TermKind::Break},
    {.Term = TermKind::CondJump, .Target0 = 2, .Target1 = 5},
    {.Term = TermKind::ExitReturn},
  });

  BlockLayoutState State;
  const auto Order = VerifyAndExtractOrder(Built.View(), State);
  CHECK(Order == fextl::vector<uint32_t> {0, 2, 4, 5, 1, 3});
}

TEST_CASE("BlockLayout - Hard-cold classification sinks Break, Syscall, CallbackReturn, Thunk, Serialize, CheckTF chains") {
  for (const TermKind ColdTerm : {TermKind::Break, TermKind::Syscall, TermKind::CallbackReturn, TermKind::Thunk, TermKind::ExitSerialize,
                                  TermKind::ExitCheckTF, TermKind::ExitCallNoReturn}) {
    BuiltIR Built;
    // B0 -> CondJump(True=B3_hot_work, False=B1_cold_prep)
    // B1_cold_prep -> Jump(B2_cold_leaf)   [multi-block cold chain!]
    // B2_cold_leaf -> ColdTerm
    // B3_hot_work -> Jump(B4_normal_ret)
    // B4_normal_ret -> ExitReturn
    Built.Build({
      {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 3, .Target1 = 1},
      {.Term = TermKind::Jump, .Target0 = 2},
      {.Term = ColdTerm},
      {.Term = TermKind::Jump, .Target0 = 4},
      {.Term = TermKind::ExitReturn},
    });

    BlockLayoutState State;
    const auto Order = VerifyAndExtractOrder(Built.View(), State);
    CHECK(Order == fextl::vector<uint32_t> {0, 3, 4, 1, 2});
  }
}

TEST_CASE("BlockLayout - Nested loops keep inner loop contiguous inside outer loop and sink cold exits") {
  BuiltIR Built;
  // B0 (entry) -> Jump(B1_outer_hdr)
  // B1_outer_hdr -> CondJump(True=B3_inner_hdr, False=B2_outer_trap)
  // B2_outer_trap -> Break
  // B3_inner_hdr -> CondJump(True=B5_inner_latch, False=B4_inner_trap)
  // B4_inner_trap -> Syscall
  // B5_inner_latch -> CondJump(True=B3_inner_hdr, False=B6_outer_latch)
  // B6_outer_latch -> CondJump(True=B1_outer_hdr, False=B7_exit)
  // B7_exit -> ExitReturn
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::Jump, .Target0 = 1},
    {.Term = TermKind::CondJump, .Target0 = 3, .Target1 = 2},
    {.Term = TermKind::Break},
    {.Term = TermKind::CondJump, .Target0 = 5, .Target1 = 4},
    {.Term = TermKind::Syscall},
    {.Term = TermKind::CondJump, .Target0 = 3, .Target1 = 6},
    {.Term = TermKind::CondJump, .Target0 = 1, .Target1 = 7},
    {.Term = TermKind::ExitReturn},
  });

  BlockLayoutState State;
  const auto Order = VerifyAndExtractOrder(Built.View(), State);
  CHECK(Order == fextl::vector<uint32_t> {0, 1, 3, 5, 6, 7, 2, 4});
}

TEST_CASE("BlockLayout - Pure DAG never creates spurious backedges") {
  BuiltIR Built;
  // Two consecutive diamonds with an interleaved cold exit off the first arm.
  // B0 -> (B1, B2)
  // B1 -> (B3_cold_break, B4_merge1)
  // B2 -> B4_merge1
  // B3 -> Break
  // B4 -> (B5, B6)
  // B5 -> B7_exit
  // B6 -> B7_exit
  // B7 -> ExitReturn
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 1, .Target1 = 2},
    {.Term = TermKind::CondJump, .Target0 = 3, .Target1 = 4},
    {.Term = TermKind::Jump, .Target0 = 4},
    {.Term = TermKind::Break},
    {.Term = TermKind::CondJump, .Target0 = 5, .Target1 = 6},
    {.Term = TermKind::Jump, .Target0 = 7},
    {.Term = TermKind::Jump, .Target0 = 7},
    {.Term = TermKind::ExitReturn},
  });

  BlockLayoutState State;
  const auto View = Built.View();
  (void)VerifyAndExtractOrder(View, State);

  // Every CFG edge must go strictly forward in LayoutPos.
  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
    auto CodeLast = View.at(BlockOp->Last);
    if (CodeLast().Header->Op == OP_ENDBLOCK) {
      --CodeLast;
    }
    const auto* ExitOp = CodeLast().Header;
    if (ExitOp->Op == OP_JUMP) {
      const uint32_t Dst = View.GetOp<IROp_CodeBlock>(ExitOp->C<IROp_Jump>()->TargetBlock)->ID;
      CHECK(State.LayoutPos[BlockOp->ID] < State.LayoutPos[Dst]);
    } else if (ExitOp->Op == OP_CONDJUMP) {
      const auto* J = ExitOp->C<IROp_CondJump>();
      const uint32_t T = View.GetOp<IROp_CodeBlock>(J->TrueBlock)->ID;
      const uint32_t F = View.GetOp<IROp_CodeBlock>(J->FalseBlock)->ID;
      CHECK(State.LayoutPos[BlockOp->ID] < State.LayoutPos[T]);
      CHECK(State.LayoutPos[BlockOp->ID] < State.LayoutPos[F]);
    }
  }
  // Cold Break block B3 must be placed last.
  CHECK(State.OrderedBlocks.back().BlockOp->ID == 3);
}

TEST_CASE("BlockLayout - Dual-direction REP-style loops do not strand trivial forwarding jump blocks") {
  BuiltIR Built;
  // Mirrors CMPSOp / SCASOp: two sibling self-loops exiting through empty Jump(Merge) blocks.
  // B0: CondJump(True=B9_exit, False=B1_dir)
  // B1: CondJump(True=B5_neg_pre, False=B2_pos_pre)
  // B2: empty Jump(B3_pos_loop)
  // B3: CondJump(True=B3, False=B4_pos_end)
  // B4: empty Jump(B8_merge)
  // B5: empty Jump(B6_neg_loop)
  // B6: CondJump(True=B6, False=B7_neg_end)
  // B7: empty Jump(B8_merge)
  // B8: work + Jump(B9_exit)
  // B9: ExitReturn
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 9, .Target1 = 1},
    {.Term = TermKind::CondJump, .Target0 = 5, .Target1 = 2},
    {.HasWork = false, .Term = TermKind::Jump, .Target0 = 3},
    {.Term = TermKind::CondJump, .Target0 = 3, .Target1 = 4},
    {.HasWork = false, .Term = TermKind::Jump, .Target0 = 8},
    {.HasWork = false, .Term = TermKind::Jump, .Target0 = 6},
    {.Term = TermKind::CondJump, .Target0 = 6, .Target1 = 7},
    {.HasWork = false, .Term = TermKind::Jump, .Target0 = 8},
    {.Term = TermKind::Jump, .Target0 = 9},
    {.Term = TermKind::ExitReturn},
  });

  BlockLayoutState State;
  const auto Order = VerifyAndExtractOrder(Built.View(), State);
  // B4 must stay right after B3 (not stranded between B7 and B8), and B7 must fall straight into B8.
  CHECK(State.GetNextBlockID(3) == 4);
  CHECK(State.GetNextBlockID(6) == 7);
  CHECK(State.GetNextBlockID(7) == 8);
  CHECK(State.GetNextBlockID(8) == 9);
  CHECK(Order == fextl::vector<uint32_t> {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
}

TEST_CASE("BlockLayout - Call with CallReturnBlock preserves return fallthrough and sinks cold traps") {
  BuiltIR Built;
  // B0 -> CondJump(True=B2_call, False=B1_trap)
  // B1_trap -> Break
  // B2_call -> ExitFunction(Call, CallReturnBlock=B3_ret_cont)
  // B3_ret_cont -> ExitReturn
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 2, .Target1 = 1},
    {.Term = TermKind::Break},
    {.Term = TermKind::ExitCallWithReturn, .Target0 = 3},
    {.EntryPoint = true, .Term = TermKind::ExitReturn, .GuestOffset = 0x10},
  });

  BlockLayoutState State;
  const auto Order = VerifyAndExtractOrder(Built.View(), State);
  CHECK(Order == fextl::vector<uint32_t> {0, 2, 3, 1});
  CHECK(State.GetNextBlockID(2) == 3);
}

TEST_CASE("BlockLayout - Irreducible loop and unreachable block preserve completeness and safety") {
  BuiltIR Built;
  // B0 -> CondJump(True=B1, False=B2)
  // B1 -> CondJump(True=B2, False=B3_exit)
  // B2 -> CondJump(True=B1, False=B4_trap)
  // B3_exit -> ExitReturn
  // B4_trap -> Break
  // B5_unreachable -> ExitReturn
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 1, .Target1 = 2},
    {.Term = TermKind::CondJump, .Target0 = 2, .Target1 = 3},
    {.Term = TermKind::CondJump, .Target0 = 1, .Target1 = 4},
    {.Term = TermKind::ExitReturn},
    {.Term = TermKind::Break},
    {.Term = TermKind::ExitReturn},
  });

  BlockLayoutState State;
  const auto Order = VerifyAndExtractOrder(Built.View(), State);
  // Entry first, cycle {1, 2} contiguous right after entry, exit before trap, unreachable appended.
  CHECK(Order[0] == 0);
  CHECK(State.LayoutPos[1] < State.LayoutPos[3]);
  CHECK(State.LayoutPos[2] < State.LayoutPos[3]);
  CHECK(State.LayoutPos[3] < State.LayoutPos[4]);
  CHECK(Order.back() == 5);
}

TEST_CASE("BlockLayout - LazyAFP hoists check across an inverted loop-entry CondJump") {
  BuiltIR Built;
  // B0: CondJump(True=B1_fp_loop, False=B2_no_fp_exit)
  // B1: FP op + CondJump(True=B1_fp_loop, False=B2_no_fp_exit)
  // B2: ExitReturn (no FP)
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 1, .Target1 = 2},
    {.UsesFP = true, .Term = TermKind::CondJump, .Target0 = 1, .Target1 = 2},
    {.Term = TermKind::ExitReturn},
  });

  const auto View = Built.View();
  BlockLayoutState Layout;
  const auto Order = VerifyAndExtractOrder(View, Layout);
  CHECK(Order == fextl::vector<uint32_t> {0, 1, 2});

  // Without inversion awareness, B1 is Succs[0] (taken) so LazyAFP cannot hoist into B0's fallthrough.
  LazyAFPAnalysis NonInvertedAFP;
  AnalyzeLazyAFP(View, [](uint32_t) { return true; }, NonInvertedAFP);
  CHECK(NonInvertedAFP.EnsuredAtEntry == fextl::vector<uint8_t> {0, 0, 0});

  // With inversion awareness (B0's TrueBlock=B1 is NextBlockID[0]), B1 is fallthrough Succs[1] -> hoisted!
  LazyAFPAnalysis InvertedAFP;
  AnalyzeLazyAFP(
    View, [](uint32_t) { return true; },
    [&](uint32_t BlockID, const IROp_CondJump* Jump) {
      return CanInvertCondJump(Jump) && View.GetOp<IROp_CodeBlock>(Jump->TrueBlock)->ID == Layout.GetNextBlockID(BlockID);
    },
    InvertedAFP);
  CHECK(InvertedAFP.EnsuredAtEntry == fextl::vector<uint8_t> {0, 1, 0});
}

TEST_CASE("BlockLayout - SuspendAnalysis call-loop backedge detection remains sound under reordering") {
  BuiltIR Built;
  // B0 (entry) -> CondJump(True=B2_call_loop, False=B1_trap)
  // B1_trap -> Break
  // B2_call_loop (GuestOffset=0x10) -> ExitFunction(Call, CallReturnBlock=B3_after_call)
  // B3_after_call (EntryPoint, GuestOffset=0x15) -> CondJump(True=B2_call_loop, False=B4_exit)
  // B4_exit -> ExitReturn
  Built.Build({
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 2, .Target1 = 1},
    {.Term = TermKind::Break},
    {.Term = TermKind::ExitCallWithReturn, .Target0 = 3, .GuestOffset = 0x10},
    {.EntryPoint = true, .Term = TermKind::CondJump, .Target0 = 2, .Target1 = 4, .GuestOffset = 0x15},
    {.Term = TermKind::ExitReturn},
  });

  const auto View = Built.View();
  BlockLayoutState Layout;
  const auto Order = VerifyAndExtractOrder(View, Layout);
  CHECK(Order == fextl::vector<uint32_t> {0, 2, 3, 4, 1});

  fextl::vector<uint32_t> SuspendBlockOrder;
  MultiblockSuspendAnalysis Suspend;
  AnalyzeMultiblockSuspend(
    &View, 0x10000, /*SingleInst=*/false, /*CheckTF=*/false, /*BlockDebugging=*/false, [](uint64_t) { return false; }, SuspendBlockOrder, Suspend);
  CHECK_FALSE(Suspend.IsPureLeafRetDAG);
  CHECK(Suspend.IsCallLoopBackEdgeTarget[2] == 1);
  CHECK(Suspend.IsCallReturnBlock[3] == 1);
}

TEST_CASE("BlockLayout - switch defaults and deferred arms preserve their tie breaks") {
  BlockLayoutState State;
  auto Layout = [&](std::initializer_list<uint32_t> Cases) {
    BuiltIR Built;
    auto& Emit = Built.Emit;
    auto& Blocks = Built.Blocks;
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
    for (uint32_t i = 0; i < 9; ++i) {
      auto Block = Emit.CreateCodeNode(i == 0);
      if (i) {
        Emit.LinkCodeBlocks(Blocks.back(), Block);
      }
      Blocks.push_back(Block);
    }
    Header.first->Blocks = Emit.WrapNode(Blocks[0]);
    Emit.SetCurrentCodeBlock(Blocks[0]);
    fextl::vector<OrderedNodeWrapper> Targets;
    for (const auto ID : Cases) {
      Targets.push_back(Emit.WrapNode(Blocks[ID]));
    }
    Ref Index = Emit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
    const auto Offset = Emit.AllocateSwitchJumpTable(Targets);
    Emit._SwitchJump(OpSize::i32Bit, Index, Blocks[6], Offset, Targets.size());
    // Arm 1 continues to 7, which must precede all the deferred arms.
    for (uint32_t i = 1; i <= 7; ++i) {
      Emit.SetCurrentCodeBlock(Blocks[i]);
      Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._Jump(Blocks[i == 1 ? 7 : 8]);
    }
    Emit.SetCurrentCodeBlock(Blocks[8]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BranchHint::Return, Emit.Invalid(), Emit.Invalid());
    return VerifyAndExtractOrder(Built.View(), State);
  };

  // Five distinct guest targets require a jump table. The order of the
  // deferred arms is their IR order even though the cases run backwards.
  CHECK(Layout({5, 4, 3, 2, 1}) == fextl::vector<uint32_t> {0, 1, 7, 2, 3, 4, 5, 6, 8});
  // Four targets still allow a guest default and three groups.
  CHECK(Layout({4, 1, 4, 2, 4, 3, 4, 4})[1] == 4);
  // The first guest wins a frequency tie even when the second reaches two first.
  CHECK(Layout({3, 1, 1, 3})[1] == 3);
}
