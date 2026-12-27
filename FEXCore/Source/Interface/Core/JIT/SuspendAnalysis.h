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
  // BranchHint::Return or native ARM64EC non-Call exit (which checks SuspendDoorbell
  // inside ExitFunctionEC*/FastLeaf before leaving the JIT), and every exit is strictly
  // an indirect BranchHint::Return, a native ARM64EC non-Call exit, or a JIT-exiting op
  // (Syscall / Break / CallbackReturn).
  bool IsPureLeafRetDAG {};

  // Indexed by IROp_CodeBlock::ID:
  fextl::vector<uint8_t> IsBackEdgeTarget;
  fextl::vector<uint8_t> IsCallReturnBlock;
  // Back-edge targets that lie on an intra-multiblock cycle containing a CALL, so loops
  // calling pure leaf-RET DAGs still check SuspendDoorbell once per iteration.
  fextl::vector<uint8_t> IsCallLoopBackEdgeTarget;

private:
  friend struct MultiblockSuspendAnalysisTestAccess;

  template<typename NativeExitPred>
  friend void AnalyzeMultiblockSuspend(const IR::IRListView* IR, uint64_t Entry, bool SingleInst, bool CheckTF, bool BlockDebugging,
                                       NativeExitPred&& IsNativeECExit, fextl::vector<uint32_t>& BlockOrder,
                                       MultiblockSuspendAnalysis& Out);

  struct EdgeRange {
    uint32_t Begin {};
    uint32_t Count {};
  };

  struct PredEdge {
    uint32_t Pred;
    uint32_t Next;
  };

  // Persistent per-thread scratch storage reused across compiles so steady-state analysis
  // performs zero heap allocations.
  fextl::vector<EdgeRange> Succs;
  fextl::vector<uint32_t> SuccTargets;
  fextl::vector<uint8_t> IsCallBlock;
  fextl::vector<std::pair<uint32_t, uint32_t>> BackEdges;
  fextl::vector<std::pair<uint32_t, uint32_t>> CallBackEdges;
  fextl::vector<uint8_t> HasGuestOffsetOrEntry;
  fextl::vector<uint8_t> CallCycleVisited;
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

    if (ExitOp->Op != IR::OP_JUMP && ExitOp->Op != IR::OP_CONDJUMP && ExitOp->Op != IR::OP_SWITCHJUMP) {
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
          uint64_t InlineRIP {};
          if (!SingleInst && !CheckTF && !BlockDebugging && (!IsInlineRIP(ExitFnOp->NewRIP, &InlineRIP) || IsNativeECExit(InlineRIP))) {
            Out.IsPureLeafRetDAG = true;
          }
        } else if (ExitFnOp->Hint == IR::BranchHint::None) {
          uint64_t InlineRIP {};
          if (!SingleInst && !CheckTF && !BlockDebugging && IsInlineRIP(ExitFnOp->NewRIP, &InlineRIP) && IsNativeECExit(InlineRIP)) {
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
  bool HasNativeECExit = false;
  bool AllBlocksLeafEligible = !SingleInst && !CheckTF && !BlockDebugging;

  Out.Succs.assign(BlockCount, MultiblockSuspendAnalysis::EdgeRange {});
  Out.SuccTargets.clear();
  Out.IsCallBlock.assign(BlockCount, 0);
  Out.BackEdges.clear();
  Out.CallBackEdges.clear();

  auto AddEdge = [&](uint32_t SrcID, uint32_t DstID, bool CheckBackEdge) {
    if (Out.Succs[SrcID].Count == 0) {
      Out.Succs[SrcID].Begin = static_cast<uint32_t>(Out.SuccTargets.size());
    }
    Out.SuccTargets.push_back(DstID);
    ++Out.Succs[SrcID].Count;
    if (CheckBackEdge && BlockOrder[DstID] <= BlockOrder[SrcID]) {
      Out.IsBackEdgeTarget[DstID] = 1;
      HasAnyBackEdge = true;
      Out.BackEdges.emplace_back(SrcID, DstID);
    }
  };

  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    const auto* BlockIROp = BlockHeader->C<IR::IROp_CodeBlock>();
    const uint32_t SrcID = BlockIROp->ID;
    if (BlockIROp->HasInlinedCall) {
      HasAnyCall = true;
      Out.IsCallBlock[SrcID] = 1;
    }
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
    } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
      const auto* SwitchJumpOp = ExitOp->C<IR::IROp_SwitchJump>();
      const auto* FallbackBlock = IR->GetOp<IR::IROp_CodeBlock>(SwitchJumpOp->FallbackBlock);
      AddEdge(SrcID, FallbackBlock->ID, /*CheckBackEdge=*/true);
      for (const auto Target : IR->GetSwitchJumpTargets(SwitchJumpOp)) {
        const auto* TargetBlock = IR->GetOp<IR::IROp_CodeBlock>(Target);
        AddEdge(SrcID, TargetBlock->ID, /*CheckBackEdge=*/true);
      }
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
          if (BlockOrder[ReturnBlock->ID] < BlockOrder[SrcID]) {
            Out.CallBackEdges.emplace_back(SrcID, ReturnBlock->ID);
          }
        }
      } else if (ExitFnOp->Hint == IR::BranchHint::Return) {
        uint64_t InlineRIP {};
        if (!IsInlineRIP(ExitFnOp->NewRIP, &InlineRIP)) {
          HasIndirectReturn = true;
        } else if (IsNativeECExit(InlineRIP)) {
          HasNativeECExit = true;
        } else {
          // A constant-folded direct RET bypasses CallRetStack/RetMissStub; do not treat as leaf-RET DAG.
          AllBlocksLeafEligible = false;
        }
      } else if (ExitFnOp->Hint == IR::BranchHint::None) {
        uint64_t InlineRIP {};
        if (IsInlineRIP(ExitFnOp->NewRIP, &InlineRIP) && IsNativeECExit(InlineRIP)) {
          HasNativeECExit = true;
        } else {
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

  if (AllBlocksLeafEligible && (HasIndirectReturn || HasNativeECExit)) {
    if (!HasAnyBackEdge) {
      Out.IsPureLeafRetDAG = true;
    } else {
      // Raw IR block order can contain backward jumps in acyclic DAGs (e.g. a shared epilogue
      // placed before a cold branch). Verify exact acyclicity in O(V+E) via Kahn's algorithm
      // before disqualifying a pure leaf-RET DAG.
      Out.PredHead.assign(BlockCount, 0);
      for (uint32_t u = 0; u < BlockCount; ++u) {
        for (uint32_t i = 0; i < Out.Succs[u].Count; ++i) {
          ++Out.PredHead[Out.SuccTargets[Out.Succs[u].Begin + i]];
        }
      }
      Out.Queue.clear();
      if (Out.Queue.capacity() < BlockCount) {
        Out.Queue.reserve(BlockCount);
      }
      for (uint32_t u = 0; u < BlockCount; ++u) {
        if (Out.PredHead[u] == 0) {
          Out.Queue.push_back(u);
        }
      }
      for (size_t q = 0; q < Out.Queue.size(); ++q) {
        const uint32_t Cur = Out.Queue[q];
        for (uint32_t i = 0; i < Out.Succs[Cur].Count; ++i) {
          const uint32_t Nxt = Out.SuccTargets[Out.Succs[Cur].Begin + i];
          if (--Out.PredHead[Nxt] == 0) {
            Out.Queue.push_back(Nxt);
          }
        }
      }
      Out.IsPureLeafRetDAG = (Out.Queue.size() == BlockCount);
    }
  }

  if (!CheckTF && !BlockDebugging && HasAnyCall && (HasAnyBackEdge || !Out.CallBackEdges.empty())) {
    bool PredBuilt = false;
    auto EnsurePredGraph = [&]() {
      if (PredBuilt) {
        return;
      }
      PredBuilt = true;
      Out.PredHead.assign(BlockCount, ~0U);
      Out.PredEdges.clear();
      if (Out.PredEdges.capacity() < static_cast<size_t>(BlockCount) * 2) {
        Out.PredEdges.reserve(static_cast<size_t>(BlockCount) * 2);
      }
      for (uint32_t u = 0; u < BlockCount; ++u) {
        for (uint32_t i = 0; i < Out.Succs[u].Count; ++i) {
          const uint32_t v = Out.SuccTargets[Out.Succs[u].Begin + i];
          const uint32_t EdgeIdx = static_cast<uint32_t>(Out.PredEdges.size());
          Out.PredEdges.push_back({u, Out.PredHead[v]});
          Out.PredHead[v] = EdgeIdx;
        }
      }
    };

    if (Out.Queue.capacity() < BlockCount) {
      Out.Queue.reserve(BlockCount);
    }

    if (HasAnyBackEdge) {
      if (Out.FwdStamp.size() < BlockCount) {
        Out.FwdStamp.resize(BlockCount, 0);
      }
      if (Out.BwdStamp.size() < BlockCount) {
        Out.BwdStamp.resize(BlockCount, 0);
      }

      for (const auto& [SrcID, DstID] : Out.BackEdges) {
        if (Out.IsCallLoopBackEdgeTarget[DstID]) {
          continue;
        }

        const uint32_t Gen = Out.NextStampGen();
        Out.Queue.clear();
        Out.FwdStamp[DstID] = Gen;
        Out.Queue.push_back(DstID);
        bool FwdSawCall = Out.IsCallBlock[DstID] != 0;
        for (size_t q = 0; q < Out.Queue.size(); ++q) {
          const uint32_t Cur = Out.Queue[q];
          for (uint32_t i = 0; i < Out.Succs[Cur].Count; ++i) {
            const uint32_t Nxt = Out.SuccTargets[Out.Succs[Cur].Begin + i];
            if (Out.FwdStamp[Nxt] != Gen) {
              Out.FwdStamp[Nxt] = Gen;
              FwdSawCall |= Out.IsCallBlock[Nxt] != 0;
              Out.Queue.push_back(Nxt);
            }
          }
        }

        bool CycleHasCall = false;
        if (FwdSawCall && Out.FwdStamp[SrcID] == Gen) {
          if (Out.IsCallBlock[DstID] || Out.IsCallBlock[SrcID]) {
            CycleHasCall = true;
          } else {
            EnsurePredGraph();
            Out.Queue.clear();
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
        }

        if (CycleHasCall) {
          if (Out.HasGuestOffsetOrEntry[DstID]) {
            Out.IsCallLoopBackEdgeTarget[DstID] = 1;
          } else {
            // Defensive fallback: if a cycle back-edge target has no guest instruction offset,
            // keep inline suspend checks on post-CALL returns in this multiblock, and continue
            // scanning remaining back-edges so enclosing caller loop headers keep their checks.
            Out.IsCallReturnBlock.assign(BlockCount, 0);
            continue;
          }
        }
      }
    }

    // Also guard cycles whose only backward edge in IR order is a CALL -> CallReturnBlock edge
    // (e.g. bottom-tested loops where CallReturnBlock precedes the CALL block). Stop traversal
    // at blocks already marked IsCallLoopBackEdgeTarget so checked cycles never get duplicate checks.
    for (const auto& [CallSrc, RetDst] : Out.CallBackEdges) {
      if (Out.IsCallLoopBackEdgeTarget[RetDst] || Out.IsCallLoopBackEdgeTarget[CallSrc]) {
        continue;
      }
      Out.CallCycleVisited.assign(BlockCount, 0);
      Out.Queue.clear();
      Out.CallCycleVisited[RetDst] = 1;
      Out.Queue.push_back(RetDst);
      bool ReachesCallSrc = false;
      for (size_t q = 0; q < Out.Queue.size(); ++q) {
        const uint32_t Cur = Out.Queue[q];
        for (uint32_t i = 0; i < Out.Succs[Cur].Count; ++i) {
          const uint32_t Nxt = Out.SuccTargets[Out.Succs[Cur].Begin + i];
          if (Nxt == CallSrc) {
            ReachesCallSrc = true;
            break;
          }
          if (!Out.CallCycleVisited[Nxt] && !Out.IsCallLoopBackEdgeTarget[Nxt]) {
            Out.CallCycleVisited[Nxt] = 1;
            Out.Queue.push_back(Nxt);
          }
        }
        if (ReachesCallSrc) {
          break;
        }
      }
      if (ReachesCallSrc) {
        if (Out.HasGuestOffsetOrEntry[RetDst]) {
          Out.IsCallLoopBackEdgeTarget[RetDst] = 1;
        } else {
          Out.IsCallReturnBlock.assign(BlockCount, 0);
        }
      }
    }
  }
}

} // namespace FEXCore::CPU
