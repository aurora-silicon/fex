// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/IR/IR.h"
#include "Interface/IR/IntrusiveIRList.h"

#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace FEXCore::CPU {

struct MultiblockSuspendAnalysisTestAccess;

struct MultiblockSuspendAnalysis {
  // True iff the multiblock has no intra-block back-edges, has at least one indirect
  // BranchHint::Return exit, and every exit is strictly an indirect BranchHint::Return,
  // a native ARM64EC non-Call exit, or a JIT-exiting op (Syscall / Break / CallbackReturn).
  bool IsPureLeafRetDAG {};

  // Indexed by IROp_CodeBlock::ID:
  fextl::vector<uint8_t> IsBackEdgeTarget;
  fextl::vector<uint8_t> IsCallReturnBlock;
  // Back-edge targets that lie on an intra-multiblock cycle containing a CALL, so loops
  // calling pure leaf-RET DAGs still check SuspendDoorbell once per iteration, or a PAUSE,
  // so a thread that spins until another thread changes memory can be suspended.
  fextl::vector<uint8_t> IsCallLoopBackEdgeTarget;

private:
  friend struct MultiblockSuspendAnalysisTestAccess;

  template<typename NativeExitPred>
  friend void AnalyzeMultiblockSuspend(const IR::IRListView* IR, uint64_t Entry, bool SingleInst, bool CheckTF, bool BlockDebugging,
                                       NativeExitPred&& IsNativeECExit, fextl::vector<uint32_t>& BlockOrder,
                                       MultiblockSuspendAnalysis& Out);

  struct EdgePair {
    uint32_t Count {};
    uint32_t Dst[2] {};
  };

  struct PredEdge {
    uint32_t Pred;
    uint32_t Next;
  };

  // Persistent per-thread scratch storage reused across compiles so steady-state analysis
  // performs zero heap allocations.
  fextl::vector<EdgePair> Succs;
  fextl::vector<uint8_t> IsCallBlock;
  fextl::vector<std::pair<uint32_t, uint32_t>> BackEdges;
  fextl::vector<uint8_t> HasGuestOffsetOrEntry;
  fextl::vector<uint32_t> PredHead;
  fextl::vector<PredEdge> PredEdges;
  fextl::vector<uint32_t> FwdStamp;
  fextl::vector<uint32_t> BwdStamp;
  fextl::vector<uint32_t> Queue;
  uint32_t StampGen {};

  uint32_t NextStampGen() {
    if (StampGen == ~0U) [[unlikely]] {
      std::fill(FwdStamp.begin(), FwdStamp.end(), 0U);
      std::fill(BwdStamp.begin(), BwdStamp.end(), 0U);
      StampGen = 1;
      return 1;
    }
    return ++StampGen;
  }
};

template<typename NativeExitPred>
inline void AnalyzeMultiblockSuspend(const IR::IRListView* IR, uint64_t Entry, bool SingleInst, bool CheckTF, bool BlockDebugging,
                                     NativeExitPred&& IsNativeECExit, fextl::vector<uint32_t>& BlockOrder,
                                     MultiblockSuspendAnalysis& Out) {
  const uint32_t BlockCount = IR->GetHeader()->BlockCount;
  BlockOrder.assign(BlockCount, ~0U);
  Out.IsBackEdgeTarget.assign(BlockCount, 0);
  Out.IsCallReturnBlock.assign(BlockCount, 0);
  Out.IsCallLoopBackEdgeTarget.assign(BlockCount, 0);
  Out.IsPureLeafRetDAG = false;

  if (BlockCount == 0) {
    return;
  }

  auto IsInlineRIP = [&](const IR::OrderedNodeWrapper& WNode, uint64_t* Value) -> bool {
    if (WNode.IsImmediate()) {
      return false;
    }
    const auto* OpHeader = IR->GetOp<IR::IROp_Header>(WNode);
    if (OpHeader->Op == IR::IROps::OP_INLINECONSTANT) {
      if (Value) {
        *Value = OpHeader->C<IR::IROp_InlineConstant>()->Constant;
      }
      return true;
    }
    if (OpHeader->Op == IR::IROps::OP_INLINEENTRYPOINTOFFSET) {
      if (Value) {
        const auto* OffOp = OpHeader->C<IR::IROp_InlineEntrypointOffset>();
        const uint64_t Mask = (OpHeader->Size == IR::OpSize::i32Bit) ? 0xFFFF'FFFFULL : ~0ULL;
        *Value = (Entry + OffOp->Offset) & Mask;
      }
      return true;
    }
    return false;
  };

  // Fast path for single-block IR without a self-edge: avoids touching or zeroing
  // the multi-block CFG scratch arrays. Single-block self-loops fall through below.
  if (BlockCount == 1) {
    auto BlocksRange = IR->GetBlocks();
    auto BlockIt = BlocksRange.begin();
    if (BlockIt == BlocksRange.end()) {
      return;
    }
    auto [BlockNode, BlockHeader] = *BlockIt;
    const auto* BlockIROp = BlockHeader->C<IR::IROp_CodeBlock>();
    BlockOrder[BlockIROp->ID] = 0;

    if (BlockIROp->Last == BlockIROp->Begin) {
      return;
    }

    auto CodeLast = IR->at(BlockIROp->Last);
    auto [LastNode, LastOp] = CodeLast();
    if (LastOp->Op == IR::OP_ENDBLOCK) {
      --CodeLast;
    }
    auto [ExitNode, ExitOp] = CodeLast();

    if (ExitOp->Op != IR::OP_JUMP && ExitOp->Op != IR::OP_CONDJUMP) {
      if (ExitOp->Op == IR::OP_EXITFUNCTION) {
        const auto* ExitFnOp = ExitOp->C<IR::IROp_ExitFunction>();
        if (ExitFnOp->Hint == IR::BranchHint::Call) {
          if (!CheckTF && !BlockDebugging && !ExitFnOp->CallReturnBlock.IsInvalid()) {
            const auto* ReturnBlock = IR->GetOp<IR::IROp_CodeBlock>(ExitFnOp->CallReturnBlock);
            if (ReturnBlock->EntryPoint && ReturnBlock->GuestEntryOffset != 0) {
              Out.IsCallReturnBlock[ReturnBlock->ID] = 1;
            }
          }
        } else if (ExitFnOp->Hint == IR::BranchHint::Return) {
          if (!SingleInst && !CheckTF && !BlockDebugging && !IsInlineRIP(ExitFnOp->NewRIP, nullptr)) {
            Out.IsPureLeafRetDAG = true;
          }
        }
      }
      return;
    }
  }

  Out.HasGuestOffsetOrEntry.assign(BlockCount, 0);
  uint32_t Order = 0;
  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    const auto* BlockIROp = BlockHeader->C<IR::IROp_CodeBlock>();
    BlockOrder[BlockIROp->ID] = Order++;
    if (BlockIROp->EntryPoint || BlockIROp->GuestEntryOffset != 0 || BlockIROp->StartsInstruction) {
      Out.HasGuestOffsetOrEntry[BlockIROp->ID] = 1;
    }
  }

  bool HasAnyBackEdge = false;
  bool HasAnyCall = false;
  bool HasIndirectReturn = false;
  bool AllBlocksLeafEligible = !SingleInst && !CheckTF && !BlockDebugging;

  Out.Succs.assign(BlockCount, MultiblockSuspendAnalysis::EdgePair {});
  Out.IsCallBlock.assign(BlockCount, 0);
  Out.BackEdges.clear();

  auto AddEdge = [&](uint32_t SrcID, uint32_t DstID, bool CheckBackEdge) {
    if (Out.Succs[SrcID].Count < 2) {
      Out.Succs[SrcID].Dst[Out.Succs[SrcID].Count++] = DstID;
    }
    if (CheckBackEdge && BlockOrder[DstID] <= BlockOrder[SrcID]) {
      Out.IsBackEdgeTarget[DstID] = 1;
      HasAnyBackEdge = true;
      Out.BackEdges.emplace_back(SrcID, DstID);
    }
  };

  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    const auto* BlockIROp = BlockHeader->C<IR::IROp_CodeBlock>();
    const uint32_t SrcID = BlockIROp->ID;
    if (BlockIROp->Last == BlockIROp->Begin) {
      AllBlocksLeafEligible = false;
      continue;
    }
    auto CodeLast = IR->at(BlockIROp->Last);
    auto [LastNode, LastOp] = CodeLast();
    if (LastOp->Op == IR::OP_ENDBLOCK) {
      --CodeLast;
    }
    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op == IR::OP_JUMP) {
      const auto* DstBlock = IR->GetOp<IR::IROp_CodeBlock>(ExitOp->C<IR::IROp_Jump>()->TargetBlock);
      AddEdge(SrcID, DstBlock->ID, /*CheckBackEdge=*/true);
    } else if (ExitOp->Op == IR::OP_CONDJUMP) {
      const auto* CondJumpOp = ExitOp->C<IR::IROp_CondJump>();
      const auto* TrueBlock = IR->GetOp<IR::IROp_CodeBlock>(CondJumpOp->TrueBlock);
      const auto* FalseBlock = IR->GetOp<IR::IROp_CodeBlock>(CondJumpOp->FalseBlock);
      AddEdge(SrcID, TrueBlock->ID, /*CheckBackEdge=*/true);
      AddEdge(SrcID, FalseBlock->ID, /*CheckBackEdge=*/true);
    } else if (ExitOp->Op == IR::OP_EXITFUNCTION) {
      const auto* ExitFnOp = ExitOp->C<IR::IROp_ExitFunction>();
      if (ExitFnOp->Hint == IR::BranchHint::Call) {
        AllBlocksLeafEligible = false;
        HasAnyCall = true;
        Out.IsCallBlock[SrcID] = 1;
        if (!CheckTF && !BlockDebugging && !ExitFnOp->CallReturnBlock.IsInvalid()) {
          const auto* ReturnBlock = IR->GetOp<IR::IROp_CodeBlock>(ExitFnOp->CallReturnBlock);
          if (ReturnBlock->EntryPoint && ReturnBlock->GuestEntryOffset != 0) {
            Out.IsCallReturnBlock[ReturnBlock->ID] = 1;
          }
          AddEdge(SrcID, ReturnBlock->ID, /*CheckBackEdge=*/false);
        }
      } else if (ExitFnOp->Hint == IR::BranchHint::Return) {
        uint64_t InlineRIP {};
        if (!IsInlineRIP(ExitFnOp->NewRIP, &InlineRIP)) {
          HasIndirectReturn = true;
        } else if (!IsNativeECExit(InlineRIP)) {
          // A constant-folded direct RET bypasses CallRetStack/RetMissStub; do not treat as leaf-RET DAG.
          AllBlocksLeafEligible = false;
        }
      } else if (ExitFnOp->Hint == IR::BranchHint::None) {
        uint64_t InlineRIP {};
        if (!IsInlineRIP(ExitFnOp->NewRIP, &InlineRIP) || !IsNativeECExit(InlineRIP)) {
          AllBlocksLeafEligible = false;
        }
      } else {
        // BranchHint::CheckTF or unknown hint.
        AllBlocksLeafEligible = false;
      }
    } else if (ExitOp->Op == IR::OP_SYSCALL || ExitOp->Op == IR::OP_BREAK || ExitOp->Op == IR::OP_CALLBACKRETURN) {
      // Exits JIT cleanly (syscall/exception/callback return).
    } else {
      AllBlocksLeafEligible = false;
    }
  }

  Out.IsPureLeafRetDAG = AllBlocksLeafEligible && !HasAnyBackEdge && HasIndirectReturn;

  if (HasAnyBackEdge) {
    // Nothing else stops a thread in a loop without a CALL. A compute loop ends by itself, but a loop with a PAUSE waits for
    // another thread. If that thread wants to suspend this one first, as a garbage collector does, both would wait forever.
    for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
      const uint32_t ID = BlockHeader->C<IR::IROp_CodeBlock>()->ID;
      for (auto [CodeNode, IROp] : IR->GetCode(BlockNode)) {
        if (IROp->Op == IR::OP_YIELD) {
          Out.IsCallBlock[ID] = 1;
          HasAnyCall = true;
          break;
        }
      }
    }
  }

  if (!CheckTF && !BlockDebugging && HasAnyBackEdge && HasAnyCall) {
    Out.PredHead.assign(BlockCount, ~0U);
    Out.PredEdges.clear();
    if (Out.PredEdges.capacity() < static_cast<size_t>(BlockCount) * 2) {
      Out.PredEdges.reserve(static_cast<size_t>(BlockCount) * 2);
    }
    for (uint32_t u = 0; u < BlockCount; ++u) {
      for (uint32_t i = 0; i < Out.Succs[u].Count; ++i) {
        const uint32_t v = Out.Succs[u].Dst[i];
        const uint32_t EdgeIdx = static_cast<uint32_t>(Out.PredEdges.size());
        Out.PredEdges.push_back({u, Out.PredHead[v]});
        Out.PredHead[v] = EdgeIdx;
      }
    }

    if (Out.FwdStamp.size() < BlockCount) {
      Out.FwdStamp.resize(BlockCount, 0);
    }
    if (Out.BwdStamp.size() < BlockCount) {
      Out.BwdStamp.resize(BlockCount, 0);
    }
    if (Out.Queue.capacity() < BlockCount) {
      Out.Queue.reserve(BlockCount);
    }

    for (const auto& [SrcID, DstID] : Out.BackEdges) {
      if (Out.IsCallLoopBackEdgeTarget[DstID]) {
        continue;
      }

      const uint32_t Gen = Out.NextStampGen();
      Out.Queue.clear();
      Out.FwdStamp[DstID] = Gen;
      Out.Queue.push_back(DstID);
      for (size_t q = 0; q < Out.Queue.size(); ++q) {
        const uint32_t Cur = Out.Queue[q];
        for (uint32_t i = 0; i < Out.Succs[Cur].Count; ++i) {
          const uint32_t Nxt = Out.Succs[Cur].Dst[i];
          if (Out.FwdStamp[Nxt] != Gen) {
            Out.FwdStamp[Nxt] = Gen;
            Out.Queue.push_back(Nxt);
          }
        }
      }

      Out.Queue.clear();
      bool CycleHasCall = false;
      if (Out.FwdStamp[SrcID] == Gen) {
        Out.BwdStamp[SrcID] = Gen;
        Out.Queue.push_back(SrcID);
        for (size_t q = 0; q < Out.Queue.size(); ++q) {
          const uint32_t Cur = Out.Queue[q];
          if (Out.IsCallBlock[Cur]) {
            CycleHasCall = true;
            break;
          }
          for (uint32_t Edge = Out.PredHead[Cur]; Edge != ~0U; Edge = Out.PredEdges[Edge].Next) {
            const uint32_t Prev = Out.PredEdges[Edge].Pred;
            if (Out.FwdStamp[Prev] == Gen && Out.BwdStamp[Prev] != Gen) {
              Out.BwdStamp[Prev] = Gen;
              Out.Queue.push_back(Prev);
            }
          }
        }
      }

      if (CycleHasCall) {
        if (Out.HasGuestOffsetOrEntry[DstID]) {
          Out.IsCallLoopBackEdgeTarget[DstID] = 1;
        } else {
          // The target is a loop inside one guest instruction, such as REPE CMPS, where the guest can't be stopped.
          // Defensive fallback: keep inline suspend checks on post-CALL returns in this multiblock.
          // Go on with the other back-edges: the guest loop around the instruction has its own, to a guest instruction.
          Out.IsCallReturnBlock.assign(BlockCount, 0);
        }
      }
    }
  }
}

} // namespace FEXCore::CPU
