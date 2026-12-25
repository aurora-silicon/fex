// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/IR/IntrusiveIRList.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <cstdint>

namespace FEXCore::CPU {

// Finds the blocks that a jump goes back to: one at the end of the same block or of a later one. Every loop has such a block.
struct BackEdgeAnalysis {
  enum : uint8_t {
    Reached = 1U << 0, ///< The walk has come to this block
    Target = 1U << 1,  ///< A jump goes back to this block
  };
  fextl::vector<uint8_t> Blocks;

  [[nodiscard]]
  bool IsTarget(uint32_t ID) const {
    return (Blocks[ID] & Target) != 0;
  }
};

// One walk is enough: a jump goes back if the walk has already come to the block that it goes to.
// How a block ends and whether its jumps go back is hard to predict, so this doesn't branch on it.
inline void AnalyzeBackEdges(const IR::IRListView& IR, BackEdgeAnalysis& Out) {
  auto& Blocks = Out.Blocks;
  Blocks.assign(IR.GetHeader()->BlockCount, 0);

  auto MarkTarget = [&](IR::OrderedNodeWrapper Block, bool IsJump) {
    auto& State = Blocks[IR.GetOp<IR::IROp_CodeBlock>(Block)->ID];
    static_assert(BackEdgeAnalysis::Target == BackEdgeAnalysis::Reached << 1);
    State |= (State & BackEdgeAnalysis::Reached) << (IsJump ? 1 : 0);
  };

  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    const auto* BlockOp = BlockHeader->C<IR::IROp_CodeBlock>();
    Blocks[BlockOp->ID] = BackEdgeAnalysis::Reached;
    if (BlockOp->Last == BlockOp->Begin) {
      continue;
    }

    auto CodeLast = IR.at(BlockOp->Last);
    auto [LastNode, LastOp] = CodeLast();
    if (LastOp->Op == IR::OP_ENDBLOCK) {
      --CodeLast;
    }
    auto [ExitNode, ExitOp] = CodeLast();

    // Without a jump both targets are this block, and don't count.
    const auto Self = IR.WrapNode(BlockNode);
    const bool IsCondJump = ExitOp->Op == IR::OP_CONDJUMP;
    const bool IsJump = IsCondJump || ExitOp->Op == IR::OP_JUMP;
    const size_t FirstArg = IsCondJump ? IR::IROp_CondJump::TrueBlock_Index : IR::IROp_Jump::TargetBlock_Index;
    const size_t SecondArg = IsCondJump ? IR::IROp_CondJump::FalseBlock_Index : IR::IROp_Jump::TargetBlock_Index;
    const IR::OrderedNodeWrapper* First = IsJump ? &ExitOp->Args[FirstArg] : &Self;
    const IR::OrderedNodeWrapper* Second = IsJump ? &ExitOp->Args[SecondArg] : &Self;
    MarkTarget(*First, IsJump);
    MarkTarget(*Second, IsJump);
  }
}

} // namespace FEXCore::CPU
