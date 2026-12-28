// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/IR/IR.h"
#include "Interface/IR/IntrusiveIRList.h"

#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace FEXCore::CPU {

struct MultiblockSuspendAnalysis {
  // True iff the multiblock is acyclic, has at least one indirect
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
  template<typename NativeExitPred>
  friend void AnalyzeMultiblockSuspend(const IR::IRListView* IR, uint64_t Entry, bool SingleInst, bool CheckTF, bool BlockDebugging,
                                       NativeExitPred&& IsNativeECExit, fextl::vector<uint32_t>& BlockOrder,
                                       MultiblockSuspendAnalysis& Out);

  struct EdgeRange {
    uint32_t Begin {};
    uint32_t Count {};
  };

  struct DFSNode {
    uint32_t Index {};
    uint32_t LowLink {};
    uint32_t NextEdge {};
    uint32_t Parent {};
    uint32_t Component {~0U};
  };

  // Persistent per-thread scratch storage reused across compiles so steady-state analysis
  // performs zero heap allocations.
  fextl::vector<EdgeRange> Succs;
  fextl::vector<uint32_t> SuccTargets;
  fextl::vector<uint8_t> IsCallBlock;
  fextl::vector<std::pair<uint32_t, uint32_t>> BackEdges;
  fextl::vector<std::pair<uint32_t, uint32_t>> CallBackEdges;
  fextl::vector<uint8_t> HasGuestOffsetOrEntry;
  fextl::vector<uint32_t> CallCycleVisited;
  uint32_t VisitEpoch {0};
  fextl::vector<uint32_t> InDegree;
  fextl::vector<uint32_t> Queue;
  fextl::vector<DFSNode> Nodes;

  // Allocate `Count` fresh non-zero epoch stamps without zeroing CallCycleVisited in steady state.
  uint32_t AllocVisitEpochs(uint32_t BlockCount, uint32_t Count) {
    if (CallCycleVisited.size() < BlockCount) {
      CallCycleVisited.resize(BlockCount, 0);
    }
    if (VisitEpoch > (~0U - Count)) [[unlikely]] {
      std::fill(CallCycleVisited.begin(), CallCycleVisited.end(), 0U);
      VisitEpoch = 0;
    }
    const uint32_t Base = VisitEpoch;
    VisitEpoch += Count;
    return Base;
  }

  // A single back-edge only needs one forward search. Revisit a block
  // only when a second path reaches it through a call. At most two visits
  // per block, even if a CALL returns to an earlier block.
  bool HasCallPath(uint32_t From, uint32_t To) {
    const uint32_t Base = AllocVisitEpochs(static_cast<uint32_t>(Succs.size()), 2);
    const uint32_t NoCall = Base + 1;
    const uint32_t WithCall = Base + 2;
    Queue.clear();
    CallCycleVisited[From] = IsCallBlock[From] ? WithCall : NoCall;
    Queue.push_back(From);
    for (size_t q = 0; q < Queue.size(); ++q) {
      const auto ID = Queue[q];
      const auto State = CallCycleVisited[ID];
      if (ID == To && State == WithCall) {
        return true;
      }
      for (uint32_t i = 0; i < Succs[ID].Count; ++i) {
        const uint32_t Child = SuccTargets[Succs[ID].Begin + i];
        const uint32_t Next = IsCallBlock[Child] ? WithCall : State;
        if (CallCycleVisited[Child] < Next) {
          CallCycleVisited[Child] = Next;
          Queue.push_back(Child);
        }
      }
    }
    return false;
  }

  // For an ordinary back-edge Src -> Dst we need a path Dst -> CALL -> Src.
  // Together these edges form a closed walk, so this holds exactly when Src and
  // Dst are in the same strongly connected component and it contains a call.
  // Run iterative Tarjan once from the candidate targets, including secondary
  // entries. An indexed node without a component is still on ComponentStack.
  void FindCallComponents() {
    Nodes.assign(Succs.size(), DFSNode {});
    auto& ComponentStack = Queue;
    ComponentStack.clear();
    uint32_t Index = 0;
    auto Push = [&](uint32_t ID, uint32_t Parent) {
      Nodes[ID].Index = Nodes[ID].LowLink = ++Index;
      Nodes[ID].Parent = Parent;
      ComponentStack.push_back(ID);
    };

    for (const auto& [Src, Dst] : BackEdges) {
      if (Nodes[Dst].Index) {
        continue;
      }
      uint32_t ID = Dst;
      Push(ID, ~0U);
      while (true) {
        auto& Node = Nodes[ID];
        if (Node.NextEdge < Succs[ID].Count) {
          const uint32_t Child = SuccTargets[Succs[ID].Begin + Node.NextEdge++];
          if (!Nodes[Child].Index) {
            Push(Child, ID);
            ID = Child;
          } else if (Nodes[Child].Component == ~0U) {
            Node.LowLink = std::min(Node.LowLink, Nodes[Child].Index);
          }
          continue;
        }

        if (Node.LowLink == Node.Index) {
          // Summarize calls at the root once all members of this SCC are known.
          uint32_t Member;
          do {
            Member = ComponentStack.back();
            ComponentStack.pop_back();
            Nodes[Member].Component = ID;
            IsCallBlock[ID] |= IsCallBlock[Member];
          } while (Member != ID);
        }
        ID = Node.Parent;
        if (ID == ~0U) {
          break;
        }
        Nodes[ID].LowLink = std::min(Nodes[ID].LowLink, Node.LowLink);
      }
    }
  }
};

template<typename NativeExitPred>
inline void AnalyzeMultiblockSuspend(const IR::IRListView* IR, uint64_t Entry, bool SingleInst, bool CheckTF, bool BlockDebugging,
                                     NativeExitPred&& IsNativeECExit, fextl::vector<uint32_t>& BlockOrder,
                                     MultiblockSuspendAnalysis& Out) {
  const uint32_t BlockCount = IR->GetHeader()->BlockCount;
  Out.IsPureLeafRetDAG = false;

  if (BlockCount == 0) {
    BlockOrder.clear();
    Out.IsBackEdgeTarget.clear();
    Out.IsCallReturnBlock.clear();
    Out.IsCallLoopBackEdgeTarget.clear();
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

  // Complete fast path for single-block IR (including single-block self-loops): avoids
  // memset/assign calls and never touches the multi-block CFG scratch arrays.
  if (BlockCount == 1) {
    BlockOrder.resize(1);
    Out.IsBackEdgeTarget.resize(1);
    Out.IsCallReturnBlock.resize(1);
    Out.IsCallLoopBackEdgeTarget.resize(1);
    BlockOrder[0] = ~0U;
    Out.IsBackEdgeTarget[0] = 0;
    Out.IsCallReturnBlock[0] = 0;
    Out.IsCallLoopBackEdgeTarget[0] = 0;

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

    if (ExitOp->Op == IR::OP_JUMP || ExitOp->Op == IR::OP_CONDJUMP || ExitOp->Op == IR::OP_SWITCHJUMP) {
      const uint32_t ID = BlockIROp->ID;
      Out.IsBackEdgeTarget[ID] = 1;
      if (!CheckTF && !BlockDebugging && BlockIROp->HasInlinedCall &&
          (BlockIROp->EntryPoint || BlockIROp->GuestEntryOffset != 0 || BlockIROp->StartsInstruction)) {
        Out.IsCallLoopBackEdgeTarget[ID] = 1;
      }
      return;
    }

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

  BlockOrder.assign(BlockCount, ~0U);
  Out.IsBackEdgeTarget.assign(BlockCount, 0);
  Out.IsCallReturnBlock.assign(BlockCount, 0);
  Out.IsCallLoopBackEdgeTarget.assign(BlockCount, 0);

  uint32_t Order = 0;
  bool HasAnyCall = false;
  bool HasSelfLoop = false;
  bool HasIndirectReturn = false;
  bool HasNativeECExit = false;
  bool AllBlocksLeafEligible = !SingleInst && !CheckTF && !BlockDebugging;

  Out.HasGuestOffsetOrEntry.resize(BlockCount);
  Out.Succs.resize(BlockCount);
  Out.SuccTargets.clear();
  if (Out.SuccTargets.capacity() < static_cast<size_t>(BlockCount) * 2) {
    Out.SuccTargets.reserve(static_cast<size_t>(BlockCount) * 2);
  }
  Out.IsCallBlock.resize(BlockCount);
  Out.BackEdges.clear();
  Out.CallBackEdges.clear();

  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    const auto* BlockIROp = BlockHeader->C<IR::IROp_CodeBlock>();
    const uint32_t SrcID = BlockIROp->ID;
    const uint32_t EdgeBegin = static_cast<uint32_t>(Out.SuccTargets.size());
    uint32_t EdgeCount = 0;
    auto AddEdge = [&](uint32_t DstID, bool CheckBackEdge) {
      Out.SuccTargets.push_back(DstID);
      ++EdgeCount;
      if (CheckBackEdge && BlockOrder[DstID] <= BlockOrder[SrcID]) {
        Out.IsBackEdgeTarget[DstID] = 1;
        Out.BackEdges.emplace_back(SrcID, DstID);
        if (DstID == SrcID) {
          HasSelfLoop = true;
        }
      }
    };

    // Unvisited destinations still have order ~0U, so forward edges fail
    // both back-edge tests. Publish the source first to include self-edges.
    BlockOrder[SrcID] = Order++;
    Out.HasGuestOffsetOrEntry[SrcID] = BlockIROp->EntryPoint || BlockIROp->GuestEntryOffset != 0 || BlockIROp->StartsInstruction;
    Out.IsCallBlock[SrcID] = BlockIROp->HasInlinedCall;
    HasAnyCall |= BlockIROp->HasInlinedCall;
    if (BlockIROp->Last == BlockIROp->Begin) {
      Out.Succs[SrcID] = {EdgeBegin, 0};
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
      AddEdge(DstBlock->ID, /*CheckBackEdge=*/true);
    } else if (ExitOp->Op == IR::OP_CONDJUMP) {
      const auto* CondJumpOp = ExitOp->C<IR::IROp_CondJump>();
      const uint32_t TrueID = IR->GetOp<IR::IROp_CodeBlock>(CondJumpOp->TrueBlock)->ID;
      const uint32_t FalseID = IR->GetOp<IR::IROp_CodeBlock>(CondJumpOp->FalseBlock)->ID;
      AddEdge(TrueID, /*CheckBackEdge=*/true);
      if (FalseID != TrueID) {
        AddEdge(FalseID, /*CheckBackEdge=*/true);
      }
    } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
      const auto* SwitchJumpOp = ExitOp->C<IR::IROp_SwitchJump>();
      const auto* FallbackBlock = IR->GetOp<IR::IROp_CodeBlock>(SwitchJumpOp->FallbackBlock);
      AddEdge(FallbackBlock->ID, /*CheckBackEdge=*/true);
      for (const auto Target : IR->GetSwitchJumpTargets(SwitchJumpOp)) {
        const auto* TargetBlock = IR->GetOp<IR::IROp_CodeBlock>(Target);
        AddEdge(TargetBlock->ID, /*CheckBackEdge=*/true);
      }
    } else if (ExitOp->Op == IR::OP_EXITFUNCTION) {
      const auto* ExitFnOp = ExitOp->C<IR::IROp_ExitFunction>();
      if (ExitFnOp->Hint == IR::BranchHint::Call) {
        AllBlocksLeafEligible = false;
        HasAnyCall = true;
        Out.IsCallBlock[SrcID] = 1;
        if (!CheckTF && !BlockDebugging && !ExitFnOp->CallReturnBlock.IsInvalid()) {
          const auto* ReturnBlock = IR->GetOp<IR::IROp_CodeBlock>(ExitFnOp->CallReturnBlock);
          // IROp_CodeBlock is packed. Copy the ID before emplace_back binds a reference to it.
          const uint32_t ReturnID = ReturnBlock->ID;
          if (ReturnBlock->EntryPoint && ReturnBlock->GuestEntryOffset != 0) {
            Out.IsCallReturnBlock[ReturnID] = 1;
          }
          AddEdge(ReturnID, /*CheckBackEdge=*/false);
          if (BlockOrder[ReturnID] < BlockOrder[SrcID]) {
            Out.CallBackEdges.emplace_back(SrcID, ReturnID);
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
      } else if (ExitFnOp->Hint == IR::BranchHint::Serialize) {
        // Exits JIT cleanly via DispatcherSerialize, which checks suspend before re-entering JIT.
      } else {
        // BranchHint::CheckTF or unknown hint.
        AllBlocksLeafEligible = false;
      }
    } else if (ExitOp->Op == IR::OP_SYSCALL || ExitOp->Op == IR::OP_BREAK || ExitOp->Op == IR::OP_CALLBACKRETURN || ExitOp->Op == IR::OP_CPUID) {
      // Exits JIT cleanly (syscall/exception/callback/CPUID handler).
    } else {
      AllBlocksLeafEligible = false;
    }
    Out.Succs[SrcID] = {EdgeBegin, EdgeCount};
  }

  if (Order != BlockCount) [[unlikely]] {
    for (uint32_t u = 0; u < BlockCount; ++u) {
      if (BlockOrder[u] == ~0U) {
        Out.Succs[u] = {};
        Out.IsCallBlock[u] = 0;
        Out.HasGuestOffsetOrEntry[u] = 0;
      }
    }
  }

  const bool HasAnyBackEdge = !Out.BackEdges.empty();
  if (AllBlocksLeafEligible && (HasIndirectReturn || HasNativeECExit)) {
    if (!HasAnyBackEdge) {
      Out.IsPureLeafRetDAG = true;
    } else if (!HasSelfLoop) {
      // Raw IR block order can contain backward jumps in acyclic DAGs (e.g. a shared epilogue
      // placed before a cold branch). Verify exact acyclicity in O(V+E) via Kahn's algorithm
      // before disqualifying a pure leaf-RET DAG.
      Out.InDegree.assign(BlockCount, 0);
      for (const uint32_t Dst : Out.SuccTargets) {
        ++Out.InDegree[Dst];
      }
      Out.Queue.clear();
      Out.Queue.reserve(BlockCount);
      for (uint32_t u = 0; u < BlockCount; ++u) {
        if (Out.InDegree[u] == 0) {
          Out.Queue.push_back(u);
        }
      }
      for (size_t q = 0; q < Out.Queue.size(); ++q) {
        const uint32_t Cur = Out.Queue[q];
        for (uint32_t i = 0; i < Out.Succs[Cur].Count; ++i) {
          const uint32_t Nxt = Out.SuccTargets[Out.Succs[Cur].Begin + i];
          if (--Out.InDegree[Nxt] == 0) {
            Out.Queue.push_back(Nxt);
          }
        }
      }
      Out.IsPureLeafRetDAG = (Out.Queue.size() == BlockCount);
    }
  }

  if (!CheckTF && !BlockDebugging && HasAnyCall && (HasAnyBackEdge || !Out.CallBackEdges.empty())) {
    Out.Queue.reserve(BlockCount);
    bool KeepReturnChecks = false;
    auto MarkHeader = [&](uint32_t ID) {
      if (Out.HasGuestOffsetOrEntry[ID]) {
        Out.IsCallLoopBackEdgeTarget[ID] = 1;
      } else {
        // A synthetic header has no guest offset for a check. Keep all return
        // checks and continue looking for enclosing guest loop headers.
        KeepReturnChecks = true;
      }
    };

    if (Out.BackEdges.size() == 1) {
      const auto [Src, Dst] = Out.BackEdges.front();
      if (Src == Dst) {
        if (Out.IsCallBlock[Dst]) {
          MarkHeader(Dst);
        }
      } else if (Out.HasCallPath(Dst, Src)) {
        MarkHeader(Dst);
      }
    } else if (HasAnyBackEdge) {
      Out.FindCallComponents();
      for (const auto& [SrcID, DstID] : Out.BackEdges) {
        const uint32_t Component = Out.Nodes[DstID].Component;
        if (Out.Nodes[SrcID].Component == Component && Out.IsCallBlock[Component]) {
          MarkHeader(DstID);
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
      const uint32_t Stamp = Out.AllocVisitEpochs(BlockCount, 1) + 1;
      Out.Queue.clear();
      Out.CallCycleVisited[RetDst] = Stamp;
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
          if (Out.CallCycleVisited[Nxt] != Stamp && !Out.IsCallLoopBackEdgeTarget[Nxt]) {
            Out.CallCycleVisited[Nxt] = Stamp;
            Out.Queue.push_back(Nxt);
          }
        }
        if (ReachesCallSrc) {
          break;
        }
      }
      if (ReachesCallSrc) {
        MarkHeader(RetDst);
      }
    }
    if (KeepReturnChecks) {
      Out.IsCallReturnBlock.assign(BlockCount, 0);
    }
  }
}

} // namespace FEXCore::CPU
