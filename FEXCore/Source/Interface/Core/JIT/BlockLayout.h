// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Core/JIT/LazyAFPAnalysis.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IntrusiveIRList.h"

#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace FEXCore::CPU {

[[nodiscard]] constexpr std::optional<IR::CondClass> InvertCondClass(IR::CondClass Cond) {
  switch (Cond) {
  case IR::CondClass::EQ: return IR::CondClass::NEQ;
  case IR::CondClass::NEQ: return IR::CondClass::EQ;
  case IR::CondClass::UGE: return IR::CondClass::ULT;
  case IR::CondClass::ULT: return IR::CondClass::UGE;
  case IR::CondClass::MI: return IR::CondClass::PL;
  case IR::CondClass::PL: return IR::CondClass::MI;
  case IR::CondClass::VS: return IR::CondClass::VC;
  case IR::CondClass::VC: return IR::CondClass::VS;
  case IR::CondClass::UGT: return IR::CondClass::ULE;
  case IR::CondClass::ULE: return IR::CondClass::UGT;
  case IR::CondClass::SGE: return IR::CondClass::SLT;
  case IR::CondClass::SLT: return IR::CondClass::SGE;
  case IR::CondClass::SGT: return IR::CondClass::SLE;
  case IR::CondClass::SLE: return IR::CondClass::SGT;
  case IR::CondClass::TSTZ: return IR::CondClass::TSTNZ;
  case IR::CondClass::TSTNZ: return IR::CondClass::TSTZ;
  case IR::CondClass::FLU: return IR::CondClass::FGE;
  case IR::CondClass::FGE: return IR::CondClass::FLU;
  case IR::CondClass::FLEU: return IR::CondClass::FGT;
  case IR::CondClass::FGT: return IR::CondClass::FLEU;
  case IR::CondClass::FU: return IR::CondClass::FNU;
  case IR::CondClass::FNU: return IR::CondClass::FU;
  default: return std::nullopt;
  }
}

[[nodiscard]] inline bool CanInvertCondJump(const IR::IROp_CondJump* Op) {
  if (!InvertCondClass(Op->Cond).has_value()) {
    return false;
  }
  if (Op->TrueFloatFlags || Op->FalseFloatFlags) {
    if (!Op->FromNZCV) {
      return false;
    }
    switch (Op->Cond) {
    case IR::CondClass::FGT:
    case IR::CondClass::FGE:
    case IR::CondClass::FLU:
    case IR::CondClass::FLEU: return true;
    default: return false;
    }
  }
  return true;
}

// Mirrors Arm64 BranchOps DEF_OP(SwitchJump)'s direct-branch lowering to determine which target
// block (if any) is emitted via PendingTargetLabel as the switch's fallthrough.
// Returns {FallthroughBlockID, IsFallbackTarget}; {InvalidBlockID, false} for jump-table switches.
[[nodiscard]] inline std::pair<uint32_t, bool>
ComputeSwitchJumpFallthrough(const IR::IRListView& IR, const IR::IROp_SwitchJump* Op, uint32_t InvalidID) {
  const auto Targets = IR.GetSwitchJumpTargets(Op);
  uint32_t EffectiveCount = Op->Count;
  while (EffectiveCount > 0 && Targets[EffectiveCount - 1] == Op->FallbackBlock) {
    --EffectiveCount;
  }
  const uint32_t FallbackID = IR.GetOp<IR::IROp_CodeBlock>(Op->FallbackBlock)->ID;
  if (EffectiveCount <= 1) {
    return {FallbackID, true};
  }

  const uint32_t Pow2 = std::bit_ceil<uint32_t>(EffectiveCount);
  auto SlotTarget = [&](uint32_t i) -> IR::OrderedNodeWrapper {
    return i < EffectiveCount ? Targets[i] : Op->FallbackBlock;
  };

  if (EffectiveCount == Pow2) {
    bool AllSame = true;
    for (uint32_t i = 1; i < EffectiveCount; ++i) {
      if (Targets[i] != Targets[0]) {
        AllSame = false;
        break;
      }
    }
    if (AllSame) {
      return {FallbackID, true};
    }
  }

  if (EffectiveCount == 4 && Targets[0] != Op->FallbackBlock && Targets[0] == Targets[1] && Targets[2] == Targets[3]) {
    const uint32_t TargetID = IR.GetOp<IR::IROp_CodeBlock>(Targets[2])->ID;
    return {TargetID, false};
  }

  auto EvalDirectPlan = [&](IR::OrderedNodeWrapper DefaultTarget) -> std::pair<bool, uint32_t> {
    uint32_t NumGroups = 0;
    uint32_t Cost = (DefaultTarget != Op->FallbackBlock) ? 2U : 0U;
    uint32_t i = 0;
    while (i < Pow2) {
      const auto Target = SlotTarget(i);
      if (Target == DefaultTarget) {
        ++i;
        continue;
      }
      if (NumGroups >= 3) {
        return {false, 0};
      }
      uint32_t RunLen = 1;
      while (i + RunLen < Pow2 && SlotTarget(i + RunLen) == Target) {
        ++RunLen;
      }
      const uint32_t GroupLen = std::bit_floor(RunLen);
      const uint32_t GroupShift = std::countr_zero(GroupLen);
      ++NumGroups;
      Cost += (i != 0 ? 1U : 0U) + (GroupShift != 0 ? 1U : 0U) + 1U;
      i += GroupLen;
    }
    return {Cost < (5U + Pow2), Cost};
  };

  auto [BestValid, BestCost] = EvalDirectPlan(Op->FallbackBlock);
  IR::OrderedNodeWrapper BestDefault = Op->FallbackBlock;

  // A direct plan has at most three groups besides its default. A fifth distinct
  // guest target rules out both plans. Keep first-occurrence order for ties.
  struct GuestTarget {
    IR::OrderedNodeWrapper Target {};
    uint32_t Count;
  };
  GuestTarget Guests[4] {};
  uint32_t NumGuests = 0;
  for (uint32_t i = 0; i < EffectiveCount; ++i) {
    const auto Cand = Targets[i];
    if (Cand == Op->FallbackBlock) {
      continue;
    }
    uint32_t j = 0;
    while (j < NumGuests && Guests[j].Target != Cand) {
      ++j;
    }
    if (j == NumGuests) {
      if (NumGuests == std::size(Guests)) {
        return {InvalidID, false};
      }
      Guests[NumGuests++].Target = Cand;
    }
    ++Guests[j].Count;
  }

  IR::OrderedNodeWrapper BestGuestTarget {};
  uint32_t BestGuestCount = 0;
  for (uint32_t i = 0; i < NumGuests; ++i) {
    if (Guests[i].Count > BestGuestCount) {
      BestGuestCount = Guests[i].Count;
      BestGuestTarget = Guests[i].Target;
    }
  }
  if (BestGuestCount >= 2) {
    const auto [GuestValid, GuestCost] = EvalDirectPlan(BestGuestTarget);
    if (GuestValid && (!BestValid || GuestCost < BestCost)) {
      BestValid = true;
      BestDefault = BestGuestTarget;
    }
  }

  if (BestValid) {
    const uint32_t TargetID = IR.GetOp<IR::IROp_CodeBlock>(BestDefault)->ID;
    return {TargetID, BestDefault == Op->FallbackBlock};
  }
  return {InvalidID, false};
}

struct BlockLayoutEntry {
  IR::Ref Node {};
  IR::IROp_CodeBlock* BlockOp {};
};

// Computes a hot/cold basic-block emission order for a multiblock IR unit,
// reusing persistent per-thread scratch storage so steady-state compiles avoid heap allocations.
//
// Invariants preserved:
// 1. Entry block (first block in IR->GetBlocks()) always stays at index 0.
// 2. Every block in IR->GetBlocks() appears in OrderedBlocks exactly once.
// 3. Natural and nested loops are placed contiguously with their headers first, and loop-body
//    continuations are ordered directly after their predecessors for zero-branch fallthrough
//    (combining with CondJump fallthrough inversion when TrueBlock is emitted next).
// 4. Hard-cold exits (Break, Syscall, CallbackReturn, CPUID, Serialize/CheckTF exits, and
//    chains leading exclusively to them) and conditional early exits are sunk to the tail.
// 5. All non-backedges in the reachable CFG go strictly forward in LayoutPos, so pure DAGs
//    never acquire spurious backedges or interrupt checks.
struct BlockLayoutState {
  static constexpr uint32_t InvalidBlockID = std::numeric_limits<uint32_t>::max();

  static constexpr uint8_t FLAG_TERMINAL_EXIT = 1U << 0;
  static constexpr uint8_t FLAG_HARD_COLD = 1U << 1;
  static constexpr uint8_t FLAG_TRIVIAL_JUMP = 1U << 2;
  static constexpr uint8_t FLAG_SELF_LOOP = 1U << 3;
  static constexpr uint8_t FLAG_IN_LOOP = 1U << 4;
  static constexpr uint8_t FLAG_REACHES_LOOP = 1U << 5;
  static constexpr uint8_t FLAG_ON_DFS_STACK = 1U << 6;
  static constexpr uint8_t FLAG_ON_SCC_STACK = 1U << 7;

  fextl::vector<BlockLayoutEntry> OrderedBlocks;
  // Indexed by IROp_CodeBlock::ID -> emission position in OrderedBlocks.
  fextl::vector<uint32_t> LayoutPos;
  // Indexed by IROp_CodeBlock::ID -> IROp_CodeBlock::ID of the immediately following emitted block,
  // or InvalidBlockID if this block is emitted last.
  fextl::vector<uint32_t> NextBlockID;

  [[nodiscard]] uint32_t GetNextBlockID(uint32_t BlockID) const {
    return BlockID < NextBlockID.size() ? NextBlockID[BlockID] : InvalidBlockID;
  }

  // Packed into a single 64-byte cache line per block and zero-initialized with one memset.
  struct alignas(64) BlockData {
    IR::Ref Node;                // 0..7
    IR::IROp_CodeBlock* BlockOp; // 8..15
    uint32_t RawOrder;           // 16..19
    uint32_t Succs[2];           // 20..27
    uint32_t FallthroughSucc;    // 28..31 (valid iff NumSuccs > 0)
    uint32_t Tin;                // 32..35 (0 = unvisited; 1-based DFS discovery time)
    uint32_t Lowlink;            // 36..39
    uint32_t BlockScc;           // 40..43
    uint32_t HeaderBackEdgeHead; // 44..47 (0 = none; 1-based index into BackEdges)
    uint32_t PredHead;           // 48..51 (0 = none; 1-based index into PredEdges)
    uint32_t WalkStamp;          // 52..55 (local per-call BFS stamp)
    uint32_t UnplacedPreds;      // 56..59
    uint16_t LoopDepth;          // 60..61
    uint8_t NumSuccs       : 2;  // 62 (0..2 when HasSwitchSuccs == 0; bit 0 = FallbackOnly when HasSwitchSuccs == 1)
    uint8_t PlaceState     : 3;  // 62 (0: unready, 1: HotReady, 2: ExitReady, 3: ColdReady, 4: placed)
    uint8_t IsBackEdgeMask : 2;  // 62 (bit i set iff edge -> Succs[i] is a DFS backedge)
    uint8_t HasSwitchSuccs : 1;  // 62 (1 iff Succs = {SwitchSuccBegin, SwitchSuccCount})
    uint8_t Flags;               // 63 (FLAG_* bitmask)
  };
  static_assert(sizeof(BlockData) == 64);
  static_assert(std::is_trivially_copyable_v<BlockData>);

  struct DfsFrame {
    uint32_t BlockID;
    uint32_t ChildIdx;
  };

  struct BackEdgeEntry {
    uint32_t Latch;
    uint32_t NextForHeader; // 0 = none; 1-based index into BackEdges
  };

  struct PredEdge {
    uint32_t Pred;
    uint32_t Next; // 0 = none; 1-based index into PredEdges
  };

  // Persistent scratch arrays reused across compiles.
  fextl::vector<BlockData> Blocks;
  fextl::vector<uint32_t> SccSizes;
  fextl::vector<DfsFrame> DfsStack;
  fextl::vector<uint32_t> SccStack;
  fextl::vector<uint32_t> PostOrder;
  fextl::vector<BackEdgeEntry> BackEdges;
  fextl::vector<uint32_t> UniqueHeaders;
  fextl::vector<PredEdge> PredEdges;
  fextl::vector<uint32_t> WalkQueue;
  fextl::vector<uint32_t> HotReady;
  fextl::vector<uint32_t> ExitReady;
  fextl::vector<uint32_t> ColdReady;
  fextl::vector<uint32_t> SwitchSuccs;
  fextl::vector<uint8_t> SwitchBackEdges;
};

inline void ComputeBlockLayoutOrder(const IR::IRListView& IR, BlockLayoutState& Out, bool EnableLazyAFP = false) {
  const uint32_t BlockCount = IR.GetHeader()->BlockCount;
  Out.OrderedBlocks.clear();

  if (BlockCount == 0) {
    Out.LayoutPos.clear();
    Out.NextBlockID.clear();
    return;
  }

  Out.LayoutPos.resize(BlockCount);
  Out.NextBlockID.resize(BlockCount);

  // Fast path: 1 or 2 blocks cannot be reordered while keeping entry first,
  // yet NextBlockID is still populated so CondJump fallthrough inversion works on 2-block units.
  if (BlockCount <= 2) {
    if (Out.OrderedBlocks.capacity() < BlockCount) [[unlikely]] {
      Out.OrderedBlocks.reserve(BlockCount);
    }
    uint32_t Pos = 0;
    uint32_t PrevID = BlockLayoutState::InvalidBlockID;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      auto* BlockOp = BlockHeader->CW<IR::IROp_CodeBlock>();
      const uint32_t ID = BlockOp->ID;
      Out.OrderedBlocks.push_back({BlockNode, BlockOp});
      Out.LayoutPos[ID] = Pos++;
      Out.NextBlockID[ID] = BlockLayoutState::InvalidBlockID;
      if (PrevID != BlockLayoutState::InvalidBlockID) {
        Out.NextBlockID[PrevID] = ID;
      }
      PrevID = ID;
    }
    return;
  }

  if (Out.Blocks.size() < BlockCount) [[unlikely]] {
    Out.Blocks.resize(BlockCount);
  }
  auto* Blocks = Out.Blocks.data();
  std::memset(Blocks, 0, static_cast<size_t>(BlockCount) * sizeof(BlockLayoutState::BlockData));

  if (Out.OrderedBlocks.capacity() < BlockCount) [[unlikely]] {
    Out.OrderedBlocks.reserve(BlockCount);
  }
  if (Out.DfsStack.capacity() < BlockCount) [[unlikely]] {
    Out.DfsStack.reserve(BlockCount);
    Out.SccStack.reserve(BlockCount);
    Out.PostOrder.reserve(BlockCount);
    Out.SccSizes.reserve(BlockCount);
    Out.HotReady.reserve(BlockCount);
    Out.ExitReady.reserve(BlockCount);
    Out.ColdReady.reserve(BlockCount);
  }

  uint32_t EntryID = BlockLayoutState::InvalidBlockID;
  uint32_t RawIdx = 0;
  uint32_t SwitchDedupStamp = 0;
  Out.SwitchSuccs.clear();
  Out.SwitchBackEdges.clear();

  auto GetNumSuccs = [](const BlockLayoutState::BlockData& Info) -> uint32_t {
    return Info.HasSwitchSuccs ? Info.Succs[1] : Info.NumSuccs;
  };
  auto GetSucc = [&](const BlockLayoutState::BlockData& Info, uint32_t Idx) -> uint32_t {
    return Info.HasSwitchSuccs ? Out.SwitchSuccs[Info.Succs[0] + Idx] : Info.Succs[Idx];
  };
  auto IsBackEdge = [&](const BlockLayoutState::BlockData& Info, uint32_t Idx) -> bool {
    return Info.HasSwitchSuccs ? (Out.SwitchBackEdges[Info.Succs[0] + Idx] != 0) : ((Info.IsBackEdgeMask & (1U << Idx)) != 0);
  };
  auto MarkBackEdge = [&](BlockLayoutState::BlockData& Info, uint32_t Idx) {
    if (Info.HasSwitchSuccs) {
      Out.SwitchBackEdges[Info.Succs[0] + Idx] = 1;
    } else {
      Info.IsBackEdgeMask |= static_cast<uint8_t>(1U << Idx);
    }
  };

  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    auto* BlockOp = BlockHeader->CW<IR::IROp_CodeBlock>();
    const uint32_t ID = BlockOp->ID;
    if (EntryID == BlockLayoutState::InvalidBlockID) {
      EntryID = ID;
    }

    auto& Info = Blocks[ID];
    Info.Node = BlockNode;
    Info.BlockOp = BlockOp;
    Info.RawOrder = RawIdx++;
    Out.NextBlockID[ID] = BlockLayoutState::InvalidBlockID;

    if (BlockOp->Last == BlockOp->Begin) {
      if (ID != EntryID) {
        Info.Flags |= BlockLayoutState::FLAG_TERMINAL_EXIT;
      }
      continue;
    }

    auto CodeLast = IR.at(BlockOp->Last);
    auto [LastNode, LastOp] = CodeLast();
    if (LastOp->Op == IR::OP_ENDBLOCK && BlockOp->Last != BlockOp->Begin) {
      --CodeLast;
    }
    auto [ExitNode, ExitOp] = CodeLast();

    if (ExitOp->Op == IR::OP_JUMP) {
      const uint32_t TargetID = IR.GetOp<IR::IROp_CodeBlock>(ExitOp->C<IR::IROp_Jump>()->TargetBlock)->ID;
      Info.Succs[0] = TargetID;
      Info.NumSuccs = 1;
      Info.FallthroughSucc = TargetID;
      if (TargetID == ID) {
        Info.Flags |= BlockLayoutState::FLAG_SELF_LOOP;
      } else if (ID != EntryID && !BlockOp->EntryPoint) {
        bool Trivial = true;
        auto It = CodeLast;
        const auto Begin = IR.at(BlockOp->Begin);
        while (It != Begin) {
          --It;
          const auto Op = It().Header->Op;
          if (Op != IR::OP_BEGINBLOCK && Op != IR::OP_GUESTOPCODE) {
            Trivial = false;
            break;
          }
        }
        if (Trivial) {
          Info.Flags |= BlockLayoutState::FLAG_TRIVIAL_JUMP;
        }
      }
    } else if (ExitOp->Op == IR::OP_CONDJUMP) {
      const auto* CondOp = ExitOp->C<IR::IROp_CondJump>();
      const uint32_t TrueID = IR.GetOp<IR::IROp_CodeBlock>(CondOp->TrueBlock)->ID;
      const uint32_t FalseID = IR.GetOp<IR::IROp_CodeBlock>(CondOp->FalseBlock)->ID;
      // Explore natural fallthrough (FalseID) first during DFS.
      Info.FallthroughSucc = FalseID;
      if (TrueID == FalseID) {
        Info.Succs[0] = FalseID;
        Info.NumSuccs = 1;
        if (FalseID == ID) {
          Info.Flags |= BlockLayoutState::FLAG_SELF_LOOP;
        }
      } else {
        Info.Succs[0] = FalseID;
        Info.Succs[1] = TrueID;
        Info.NumSuccs = 2;
        if (FalseID == ID || TrueID == ID) {
          Info.Flags |= BlockLayoutState::FLAG_SELF_LOOP;
        }
      }
    } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
      const auto* SwitchOp = ExitOp->C<IR::IROp_SwitchJump>();
      const uint32_t Begin = static_cast<uint32_t>(Out.SwitchSuccs.size());
      const uint32_t FallbackID = IR.GetOp<IR::IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID;
      ++SwitchDedupStamp;
      auto AddSwitchSucc = [&](uint32_t TargetID) {
        if (TargetID == ID) {
          Info.Flags |= BlockLayoutState::FLAG_SELF_LOOP;
        }
        if (Blocks[TargetID].WalkStamp == SwitchDedupStamp) {
          return;
        }
        Blocks[TargetID].WalkStamp = SwitchDedupStamp;
        Out.SwitchSuccs.push_back(TargetID);
      };
      for (const auto Target : IR.GetSwitchJumpTargets(SwitchOp)) {
        AddSwitchSucc(IR.GetOp<IR::IROp_CodeBlock>(Target)->ID);
      }
      AddSwitchSucc(FallbackID);
      const uint32_t Count = static_cast<uint32_t>(Out.SwitchSuccs.size()) - Begin;
      for (uint32_t i = Begin; i < Out.SwitchSuccs.size(); ++i) {
        Blocks[Out.SwitchSuccs[i]].WalkStamp = 0;
      }
      Out.SwitchBackEdges.resize(Out.SwitchSuccs.size(), 0);
      const auto [SwitchFallthroughID, IsFallbackOnly] = ComputeSwitchJumpFallthrough(IR, SwitchOp, BlockLayoutState::InvalidBlockID);
      // When HasSwitchSuccs == 1, NumSuccs is unused for successor count; store IsFallbackOnly in it
      // so Stage 4 uses an out-of-range FallbackBlock fallthrough only in HotReady (hot continuing
      // block), never pulling a cold/exit indirect-jump stub ahead of hot switch cases in ExitReady.
      Info.HasSwitchSuccs = 1;
      Info.NumSuccs = IsFallbackOnly ? 1 : 0;
      Info.Succs[0] = Begin;
      Info.Succs[1] = Count;
      Info.FallthroughSucc = SwitchFallthroughID;
    } else if (ExitOp->Op == IR::OP_EXITFUNCTION) {
      const auto* ExitFn = ExitOp->C<IR::IROp_ExitFunction>();
      if (ExitFn->Hint == IR::BranchHint::Call && !ExitFn->CallReturnBlock.IsInvalid()) {
        // Call with a known return block inside this multiblock continues at CallReturnBlock.
        const uint32_t ReturnID = IR.GetOp<IR::IROp_CodeBlock>(ExitFn->CallReturnBlock)->ID;
        Info.Succs[0] = ReturnID;
        Info.NumSuccs = 1;
        Info.FallthroughSucc = ReturnID;
        if (ReturnID == ID) {
          Info.Flags |= BlockLayoutState::FLAG_SELF_LOOP;
        }
      } else if (ID != EntryID) {
        Info.Flags |= BlockLayoutState::FLAG_TERMINAL_EXIT;
        if (ExitFn->Hint == IR::BranchHint::Serialize || ExitFn->Hint == IR::BranchHint::CheckTF || ExitFn->Hint == IR::BranchHint::Call) {
          Info.Flags |= BlockLayoutState::FLAG_HARD_COLD;
        }
      }
    } else if (ExitOp->Op == IR::OP_BREAK || ExitOp->Op == IR::OP_SYSCALL || ExitOp->Op == IR::OP_CALLBACKRETURN ||
               ExitOp->Op == IR::OP_CPUID || ExitOp->Op == IR::OP_THUNK) {
      if (ID != EntryID) {
        Info.Flags |= BlockLayoutState::FLAG_TERMINAL_EXIT | BlockLayoutState::FLAG_HARD_COLD;
      }
    } else if (ID != EntryID) {
      Info.Flags |= BlockLayoutState::FLAG_TERMINAL_EXIT;
    }
  }

  if (EntryID == BlockLayoutState::InvalidBlockID) [[unlikely]] {
    return;
  }

  // Stage 1: Iterative Tarjan SCC + DFS backedge detection from EntryID.
  Out.SccSizes.clear();
  Out.DfsStack.clear();
  Out.SccStack.clear();
  Out.PostOrder.clear();
  Out.BackEdges.clear();
  Out.UniqueHeaders.clear();

  uint32_t NextTin = 1;
  Blocks[EntryID].Tin = NextTin++;
  Blocks[EntryID].Lowlink = 1;
  Blocks[EntryID].Flags |= BlockLayoutState::FLAG_ON_DFS_STACK | BlockLayoutState::FLAG_ON_SCC_STACK;
  Out.SccStack.push_back(EntryID);
  Out.DfsStack.push_back({EntryID, 0});

  while (!Out.DfsStack.empty()) {
    auto& Frame = Out.DfsStack.back();
    const uint32_t U = Frame.BlockID;
    auto& UInfo = Blocks[U];

    if (Frame.ChildIdx < GetNumSuccs(UInfo)) {
      const uint32_t EdgeIdx = Frame.ChildIdx++;
      const uint32_t V = GetSucc(UInfo, EdgeIdx);
      auto& VInfo = Blocks[V];
      // Count tree and cross/forward edges for placement as DFS classifies
      // them. Only edges back to active ancestors are excluded.
      if (VInfo.Tin == 0) {
        ++VInfo.UnplacedPreds;
        const uint32_t VTin = NextTin++;
        VInfo.Tin = VTin;
        VInfo.Lowlink = VTin;
        VInfo.Flags |= BlockLayoutState::FLAG_ON_DFS_STACK | BlockLayoutState::FLAG_ON_SCC_STACK;
        Out.SccStack.push_back(V);
        Out.DfsStack.push_back({V, 0});
      } else {
        if ((VInfo.Flags & BlockLayoutState::FLAG_ON_DFS_STACK) != 0) {
          MarkBackEdge(UInfo, EdgeIdx);
          if (VInfo.HeaderBackEdgeHead == 0) {
            Out.UniqueHeaders.push_back(V);
          }
          Out.BackEdges.push_back({U, VInfo.HeaderBackEdgeHead});
          VInfo.HeaderBackEdgeHead = static_cast<uint32_t>(Out.BackEdges.size());
        } else {
          ++VInfo.UnplacedPreds;
        }
        if ((VInfo.Flags & BlockLayoutState::FLAG_ON_SCC_STACK) != 0) {
          if (VInfo.Tin < UInfo.Lowlink) {
            UInfo.Lowlink = VInfo.Tin;
          }
        }
      }
    } else {
      UInfo.Flags &= static_cast<uint8_t>(~BlockLayoutState::FLAG_ON_DFS_STACK);
      Out.PostOrder.push_back(U);
      if (UInfo.Lowlink == UInfo.Tin) {
        const uint32_t SccID = static_cast<uint32_t>(Out.SccSizes.size());
        uint32_t SccSize = 0;
        while (true) {
          const uint32_t W = Out.SccStack.back();
          Out.SccStack.pop_back();
          auto& WInfo = Blocks[W];
          WInfo.Flags &= static_cast<uint8_t>(~BlockLayoutState::FLAG_ON_SCC_STACK);
          WInfo.BlockScc = SccID;
          ++SccSize;
          if (W == U) {
            break;
          }
        }
        Out.SccSizes.push_back(SccSize);
      }
      const uint32_t ULow = UInfo.Lowlink;
      Out.DfsStack.pop_back();
      if (!Out.DfsStack.empty()) {
        auto& PInfo = Blocks[Out.DfsStack.back().BlockID];
        if (ULow < PInfo.Lowlink) {
          PInfo.Lowlink = ULow;
        }
      }
    }
  }

  // Stage 2: Exact cycle membership & loop nesting depth (bounded O(Blocks)).
  // Skipped entirely on pure DAGs (UniqueHeaders.empty()).
  if (!Out.UniqueHeaders.empty()) {
    const auto* SccSizes = Out.SccSizes.data();
    Out.PredEdges.clear();

    for (uint32_t U : Out.PostOrder) {
      auto& UInfo = Blocks[U];
      if (SccSizes[UInfo.BlockScc] > 1 || (UInfo.Flags & BlockLayoutState::FLAG_SELF_LOOP) != 0) {
        UInfo.Flags |= BlockLayoutState::FLAG_IN_LOOP;
      }
    }

    for (uint32_t U : Out.PostOrder) {
      const auto& UInfo = Blocks[U];
      if ((UInfo.Flags & BlockLayoutState::FLAG_IN_LOOP) == 0) {
        continue;
      }
      const uint32_t UScc = UInfo.BlockScc;
      for (uint32_t i = 0, N = GetNumSuccs(UInfo); i < N; ++i) {
        const uint32_t V = GetSucc(UInfo, i);
        auto& VInfo = Blocks[V];
        if (VInfo.BlockScc == UScc) {
          Out.PredEdges.push_back({U, VInfo.PredHead});
          VInfo.PredHead = static_cast<uint32_t>(Out.PredEdges.size());
        }
      }
    }

    // Process outer headers before inner headers (ascending DFS discovery time) so that after
    // Stage 2 finishes, each loop block's WalkStamp uniquely identifies its innermost loop.
    if (Out.UniqueHeaders.size() > 1) {
      std::sort(Out.UniqueHeaders.begin(), Out.UniqueHeaders.end(),
                [Blocks](uint32_t A, uint32_t B) { return Blocks[A].Tin < Blocks[B].Tin; });
    }

    const uint32_t VisitBudget = BlockCount * 8;
    uint32_t TotalVisits = 0;
    uint32_t Stamp = 0;

    for (uint32_t Header : Out.UniqueHeaders) {
      if (TotalVisits >= VisitBudget) {
        break;
      }
      ++Stamp;
      auto& HInfo = Blocks[Header];
      const uint32_t HeaderTin = HInfo.Tin;
      const uint32_t HeaderScc = HInfo.BlockScc;

      Out.WalkQueue.clear();
      HInfo.WalkStamp = Stamp;
      ++HInfo.LoopDepth;
      ++TotalVisits;

      for (uint32_t BE = HInfo.HeaderBackEdgeHead; BE != 0; BE = Out.BackEdges[BE - 1].NextForHeader) {
        const uint32_t Latch = Out.BackEdges[BE - 1].Latch;
        auto& LInfo = Blocks[Latch];
        if (LInfo.WalkStamp != Stamp) {
          LInfo.WalkStamp = Stamp;
          ++LInfo.LoopDepth;
          Out.WalkQueue.push_back(Latch);
          ++TotalVisits;
        }
      }

      for (size_t q = 0; q < Out.WalkQueue.size() && TotalVisits < VisitBudget; ++q) {
        const uint32_t Cur = Out.WalkQueue[q];
        for (uint32_t Edge = Blocks[Cur].PredHead; Edge != 0; Edge = Out.PredEdges[Edge - 1].Next) {
          const uint32_t Pred = Out.PredEdges[Edge - 1].Pred;
          auto& PInfo = Blocks[Pred];
          if (PInfo.WalkStamp != Stamp && PInfo.BlockScc == HeaderScc && PInfo.Tin >= HeaderTin) {
            PInfo.WalkStamp = Stamp;
            ++PInfo.LoopDepth;
            Out.WalkQueue.push_back(Pred);
            if (++TotalVisits >= VisitBudget) {
              break;
            }
          }
        }
      }
    }

    for (uint32_t U : Out.PostOrder) {
      auto& UInfo = Blocks[U];
      if ((UInfo.Flags & BlockLayoutState::FLAG_IN_LOOP) != 0 && UInfo.LoopDepth == 0) {
        UInfo.LoopDepth = 1;
      }
    }
  }

  // Stage 3: Propagate HardCold and ReachesLoop in reverse topological order.
  for (uint32_t U : Out.PostOrder) {
    auto& UInfo = Blocks[U];
    if ((UInfo.Flags & BlockLayoutState::FLAG_IN_LOOP) != 0) {
      UInfo.Flags = static_cast<uint8_t>((UInfo.Flags | BlockLayoutState::FLAG_REACHES_LOOP) & ~BlockLayoutState::FLAG_HARD_COLD);
      continue;
    }

    const uint32_t NumSuccs = GetNumSuccs(UInfo);
    if (NumSuccs > 0) {
      bool AllSuccsHardCold = true;
      bool AnySuccReachesLoop = false;
      for (uint32_t i = 0; i < NumSuccs; ++i) {
        const uint8_t VFlags = Blocks[GetSucc(UInfo, i)].Flags;
        AllSuccsHardCold &= ((VFlags & BlockLayoutState::FLAG_HARD_COLD) != 0);
        AnySuccReachesLoop |= ((VFlags & BlockLayoutState::FLAG_REACHES_LOOP) != 0);
      }
      if (U != EntryID && AllSuccsHardCold) {
        UInfo.Flags |= BlockLayoutState::FLAG_HARD_COLD;
      }
      if (AnySuccReachesLoop) {
        UInfo.Flags |= BlockLayoutState::FLAG_REACHES_LOOP;
      }
    }
  }

  // Stage 4: Priority-driven topological emission over the reachable non-backedge DAG.
  Out.HotReady.clear();
  Out.ExitReady.clear();
  Out.ColdReady.clear();

  uint32_t InLoopReadyCount = 0;
  uint32_t HotLoopReadyCount = 0;
  size_t ExitReadyHead = 0;
  size_t ColdReadyHead = 0;

  auto EnqueueReady = [&](uint32_t U) {
    auto& UInfo = Blocks[U];
    const uint8_t Flags = UInfo.Flags;
    if (UInfo.LoopDepth > 0 || (Flags & (BlockLayoutState::FLAG_HARD_COLD | BlockLayoutState::FLAG_TERMINAL_EXIT)) == 0) {
      UInfo.PlaceState = 1;
      Out.HotReady.push_back(U);
      if (UInfo.LoopDepth > 0) {
        ++InLoopReadyCount;
        ++HotLoopReadyCount;
      } else if ((Flags & BlockLayoutState::FLAG_REACHES_LOOP) != 0) {
        ++HotLoopReadyCount;
      }
    } else if ((Flags & BlockLayoutState::FLAG_HARD_COLD) == 0) {
      UInfo.PlaceState = 2;
      Out.ExitReady.push_back(U);
    } else {
      UInfo.PlaceState = 3;
      Out.ColdReady.push_back(U);
    }
  };

  auto PlaceBlock = [&](uint32_t U) {
    auto& UInfo = Blocks[U];
    UInfo.PlaceState = 4;
    const uint32_t Pos = static_cast<uint32_t>(Out.OrderedBlocks.size());
    if (Pos > 0) {
      Out.NextBlockID[Out.OrderedBlocks.back().BlockOp->ID] = U;
    }
    Out.OrderedBlocks.push_back({UInfo.Node, UInfo.BlockOp});
    Out.LayoutPos[U] = Pos;

    uint32_t ForwardCount = 0;
    uint32_t LastForward = BlockLayoutState::InvalidBlockID;
    const uint32_t NumSuccs = GetNumSuccs(UInfo);
    for (uint32_t i = 0; i < NumSuccs; ++i) {
      if (!IsBackEdge(UInfo, i)) {
        // Every forward successor still has U among its unplaced predecessors.
        const uint32_t V = GetSucc(UInfo, i);
        ++ForwardCount;
        LastForward = V;
        if (--Blocks[V].UnplacedPreds == 0) {
          EnqueueReady(V);
        }
      }
    }
    return ForwardCount == 1 ? LastForward : BlockLayoutState::InvalidBlockID;
  };

  // A ready forward successor must have become ready during PlaceBlock(Prev):
  // its in-degree included Prev until then. Backedges lead to already placed
  // ancestors. Thus the new suffix of HotReady is exactly the direct candidates.
  const bool IsDAG = Out.UniqueHeaders.empty();
  auto Later = [Blocks](uint32_t A, uint32_t B) {
    return Blocks[A].RawOrder > Blocks[B].RawOrder;
  };
  uint32_t Prev = EntryID;
  while (true) {
    const size_t Deferred = Out.HotReady.size();
    const uint32_t SoleForward = PlaceBlock(Prev);
    const auto& PrevInfo = Blocks[Prev];
    const uint32_t PrevNumSuccs = GetNumSuccs(PrevInfo);
    uint32_t Chosen = BlockLayoutState::InvalidBlockID;

    // 1. If no in-loop block is waiting and Prev's sole remaining forward successor is a ready
    //    0-byte forwarding jump block (or a ready normal exit when no loop-reaching hot block is
    //    waiting), place it immediately to eliminate unconditional branches and avoid stranding
    //    empty forwarding blocks before a merge target.
    if (InLoopReadyCount == 0 && SoleForward != BlockLayoutState::InvalidBlockID) {
      const auto& CInfo = Blocks[SoleForward];
      if (CInfo.PlaceState == 1 && (CInfo.Flags & BlockLayoutState::FLAG_TRIVIAL_JUMP) != 0 && CInfo.LoopDepth == 0) {
        // The sole forward successor is the sole new ready block.
        Out.HotReady.pop_back();
        if ((CInfo.Flags & BlockLayoutState::FLAG_REACHES_LOOP) != 0) {
          --HotLoopReadyCount;
        }
        Chosen = SoleForward;
      } else if (HotLoopReadyCount == 0 && CInfo.PlaceState == 2) {
        Chosen = SoleForward;
      }
    }

    // 2. Otherwise pick the highest-priority hot block.
    if (Chosen == BlockLayoutState::InvalidBlockID && !Out.HotReady.empty()) {
      if (Out.HotReady.size() == 1) {
        Chosen = Out.HotReady[0];
        Out.HotReady.pop_back();
      } else if (IsDAG && Deferred == Out.HotReady.size()) {
        // No direct candidate. In a DAG the remaining priority is just IR order.
        std::pop_heap(Out.HotReady.begin(), Out.HotReady.end(), Later);
        Chosen = Out.HotReady.back();
        Out.HotReady.pop_back();
      } else {
        uint32_t PreferredFallthrough = PrevNumSuccs > 0 ? PrevInfo.FallthroughSucc : BlockLayoutState::InvalidBlockID;

        // LazyAFP + CondJump inversion synergy: when Prev is an invertible CondJump that does not
        // already leave AFP enabled, and it enters a strictly deeper loop directly (no preheader)
        // with sibling True/False loop headers where only TrueBlock requires AFP at entry, placing
        // TrueBlock next lets CondJump invert and hoist the AFPActive guard completely out of the
        // FP loop at zero branch cost. Skip LoopDepth <= PrevInfo.LoopDepth (such as LoopDepth == 0
        // loop preheaders, which already enable AFP once outside the loop, or same-depth if/else
        // diamonds), where inversion saves zero AFP checks and overrides guest fallthrough layout.
        if (EnableLazyAFP && IR.GetHeader()->HasLazyAFPOps && PrevNumSuccs == 2 && !PrevInfo.HasSwitchSuccs &&
            PrevInfo.BlockOp->Last != PrevInfo.BlockOp->Begin) {
          const uint32_t FalseID = PrevInfo.Succs[0];
          const uint32_t TrueID = PrevInfo.Succs[1];
          const auto& TrueInfo = Blocks[TrueID];
          const auto& FalseInfo = Blocks[FalseID];
          const bool BothReady = TrueInfo.PlaceState == 1 && FalseInfo.PlaceState == 1;
          const bool EntersDeeperLoop = TrueInfo.LoopDepth > PrevInfo.LoopDepth;
          if (BothReady && EntersDeeperLoop && TrueID != 0 && !TrueInfo.BlockOp->EntryPoint && TrueInfo.LoopDepth == FalseInfo.LoopDepth) {
            const uint8_t PrevPacked = PrevInfo.BlockOp->LazyAFPEffect;
            const bool PrevLeavesAFPEnabled = (PrevPacked & LazyAFPAnalysis::PopulatedBit) != 0 &&
                                              static_cast<LazyAFPAnalysis::Effect>((PrevPacked >> 2) & 3U) == LazyAFPAnalysis::Effect::Needs;
            if (!PrevLeavesAFPEnabled) {
              auto NeedsAFPLoopEntry = [&](uint32_t ID) -> bool {
                const auto& Info = Blocks[ID];
                const uint8_t Packed = Info.BlockOp->LazyAFPEffect;
                if ((Packed & LazyAFPAnalysis::PopulatedBit) == 0 || Info.BlockOp->EntryPoint || ID == 0) {
                  return false;
                }
                const auto First = static_cast<LazyAFPAnalysis::Effect>(Packed & 3U);
                const auto Last = static_cast<LazyAFPAnalysis::Effect>((Packed >> 2) & 3U);
                if (First == LazyAFPAnalysis::Effect::Needs) {
                  return Last == LazyAFPAnalysis::Effect::Needs;
                }
                // Also recognize 1-hop straight-line loop headers leading directly to an in-loop FP block.
                if (First == LazyAFPAnalysis::Effect::None && !Info.HasSwitchSuccs && Info.NumSuccs == 1 && Info.Succs[0] != ID) {
                  const auto& NextInfo = Blocks[Info.Succs[0]];
                  const uint8_t NextPacked = NextInfo.BlockOp->LazyAFPEffect;
                  return NextInfo.LoopDepth >= Info.LoopDepth && !NextInfo.BlockOp->EntryPoint && Info.Succs[0] != 0 &&
                         (NextPacked & LazyAFPAnalysis::PopulatedBit) != 0 &&
                         static_cast<LazyAFPAnalysis::Effect>(NextPacked & 3U) == LazyAFPAnalysis::Effect::Needs &&
                         static_cast<LazyAFPAnalysis::Effect>((NextPacked >> 2) & 3U) == LazyAFPAnalysis::Effect::Needs;
                }
                return false;
              };
              if (NeedsAFPLoopEntry(TrueID) && !NeedsAFPLoopEntry(FalseID)) {
                auto CodeLast = IR.at(PrevInfo.BlockOp->Last);
                if (CodeLast().Header->Op == IR::OP_ENDBLOCK) {
                  --CodeLast;
                }
                const auto* ExitOp = CodeLast().Header;
                if (ExitOp->Op == IR::OP_CONDJUMP && CanInvertCondJump(ExitOp->C<IR::IROp_CondJump>())) {
                  PreferredFallthrough = TrueID;
                }
              }
            }
          }
        }

        const bool PrevInLoop = PrevInfo.LoopDepth > 0;
        const uint32_t PrevWalkStamp = PrevInfo.WalkStamp;
        const uint32_t PrevScc = PrevInfo.BlockScc;

        auto ScoreCandidate = [&](size_t Idx) -> uint64_t {
          const uint32_t Cand = Out.HotReady[Idx];
          const auto& CInfo = Blocks[Cand];
          const uint64_t Depth = static_cast<uint64_t>(CInfo.LoopDepth) << 36;
          const uint64_t Reaches = static_cast<uint64_t>((CInfo.Flags & BlockLayoutState::FLAG_REACHES_LOOP) != 0) << 35;
          const bool SameLoop = PrevInLoop && (PrevWalkStamp != 0 ? (CInfo.WalkStamp == PrevWalkStamp) : (CInfo.BlockScc == PrevScc));
          const uint64_t SameLoopBit = static_cast<uint64_t>(SameLoop) << 34;
          const uint64_t DirectBit = static_cast<uint64_t>(Idx >= Deferred) << 33;
          const uint64_t FallBit = static_cast<uint64_t>(Cand == PreferredFallthrough) << 32;
          return Depth | Reaches | SameLoopBit | DirectBit | FallBit | static_cast<uint32_t>(~CInfo.RawOrder);
        };

        // Only loop priorities can outrank a direct successor. For a DAG,
        // leave the deferred prefix in its heap and score just the new suffix.
        size_t BestIdx = IsDAG ? Deferred : 0;
        uint64_t BestScore = ScoreCandidate(BestIdx);
        for (size_t i = BestIdx + 1; i < Out.HotReady.size(); ++i) {
          const uint64_t Score = ScoreCandidate(i);
          if (Score > BestScore) {
            BestScore = Score;
            BestIdx = i;
          }
        }
        Chosen = Out.HotReady[BestIdx];
        Out.HotReady[BestIdx] = Out.HotReady.back();
        Out.HotReady.pop_back();
        if (IsDAG) {
          for (size_t i = Deferred; i < Out.HotReady.size(); ++i) {
            std::push_heap(Out.HotReady.begin(), Out.HotReady.begin() + i + 1, Later);
          }
        }
      }
      const auto& CInfo = Blocks[Chosen];
      if (CInfo.LoopDepth > 0) {
        --InLoopReadyCount;
        --HotLoopReadyCount;
      } else if ((CInfo.Flags & BlockLayoutState::FLAG_REACHES_LOOP) != 0) {
        --HotLoopReadyCount;
      }
    }

    const bool SwitchFallbackOnly = PrevInfo.HasSwitchSuccs != 0 && PrevInfo.NumSuccs != 0;

    // 3. No hot blocks left: prefer a direct normal-exit successor of Prev (Fallthrough first), else FIFO ExitReady.
    if (Chosen == BlockLayoutState::InvalidBlockID) {
      if (PrevNumSuccs > 0 && !SwitchFallbackOnly && PrevInfo.FallthroughSucc != BlockLayoutState::InvalidBlockID &&
          Blocks[PrevInfo.FallthroughSucc].PlaceState == 2) {
        Chosen = PrevInfo.FallthroughSucc;
      } else {
        for (uint32_t i = 0; i < PrevNumSuccs; ++i) {
          const uint32_t V = GetSucc(PrevInfo, i);
          if (Blocks[V].PlaceState == 2) {
            Chosen = V;
            break;
          }
        }
      }
    }
    if (Chosen == BlockLayoutState::InvalidBlockID) {
      while (ExitReadyHead < Out.ExitReady.size()) {
        const uint32_t Cand = Out.ExitReady[ExitReadyHead++];
        if (Blocks[Cand].PlaceState == 2) {
          Chosen = Cand;
          break;
        }
      }
    }

    // 4. Finally drain HardCold blocks at the tail, preserving direct-successor fallthrough chains.
    if (Chosen == BlockLayoutState::InvalidBlockID) {
      if (PrevNumSuccs > 0 && !SwitchFallbackOnly && PrevInfo.FallthroughSucc != BlockLayoutState::InvalidBlockID &&
          Blocks[PrevInfo.FallthroughSucc].PlaceState == 3) {
        Chosen = PrevInfo.FallthroughSucc;
      } else {
        for (uint32_t i = 0; i < PrevNumSuccs; ++i) {
          const uint32_t V = GetSucc(PrevInfo, i);
          if (Blocks[V].PlaceState == 3) {
            Chosen = V;
            break;
          }
        }
      }
    }
    if (Chosen == BlockLayoutState::InvalidBlockID) {
      while (ColdReadyHead < Out.ColdReady.size()) {
        const uint32_t Cand = Out.ColdReady[ColdReadyHead++];
        if (Blocks[Cand].PlaceState == 3) {
          Chosen = Cand;
          break;
        }
      }
    }

    if (Chosen == BlockLayoutState::InvalidBlockID) {
      break;
    }

    Prev = Chosen;
  }

  // Append any blocks unreachable from EntryID (e.g., secondary entrypoints or dead blocks) in original IR order.
  if (Out.OrderedBlocks.size() < RawIdx) [[unlikely]] {
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      auto* BlockOp = BlockHeader->CW<IR::IROp_CodeBlock>();
      const uint32_t ID = BlockOp->ID;
      if (Blocks[ID].PlaceState != 4) {
        Blocks[ID].PlaceState = 4;
        const uint32_t Pos = static_cast<uint32_t>(Out.OrderedBlocks.size());
        if (Pos > 0) {
          Out.NextBlockID[Out.OrderedBlocks.back().BlockOp->ID] = ID;
        }
        Out.OrderedBlocks.push_back({BlockNode, BlockOp});
        Out.LayoutPos[ID] = Pos;
      }
    }
  }
}

} // namespace FEXCore::CPU
