// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: General loop-invariant code motion and cross-block dynamic register pinning
$end_info$
*/
#pragma once

#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <cstdint>

namespace FEXCore::IR {
class IREmitter;
class OrderedNode;

struct LoopInvariantReadOnlyQuery {
  using QueryFn = bool (*)(void* UserData, uint64_t Address, uint64_t Size, uint64_t GuestEntry, bool* SameImageSection);

  QueryFn IsRangeReadOnly {};
  void* UserData {};
  uint64_t GuestEntry {};
  fextl::vector<uint64_t>* OutROCodePages {};
  bool* OutHasCrossImageROPage {};

  bool IsEnabled() const {
    return IsRangeReadOnly != nullptr;
  }
};

struct LoopInvariantHoistConfig {
  uint32_t NumDynamicGPRs {};
  uint32_t NumDynamicFPRs {};
  uint32_t NumStaticFPRs {};
  uint32_t NumPairGPRs {};
  uint32_t FirstFlagReg {};
  uint64_t AllRegisters {};
  const LoopInvariantReadOnlyQuery* ReadOnlyQuery {};
};

// Identifies single-entry natural loops, hoists loop-invariant values into loop
// preheaders (splitting critical/multi-predecessor entry edges when needed), and
// pins them into unused top dynamic registers across loop blocks without causing
// register spills.
//
// Persistent across compiles on ConstrainedRAPass so steady-state compilation
// performs zero heap allocations and early-exits in O(1) on single-block IR and
// O(B) on acyclic multi-block IR.
class LoopInvariantHoister final {
public:
  struct PinnedEntry {
    PhysicalRegister Reg {PhysicalRegister::Invalid()};
    OrderedNode* Node {};
  };

  struct BlockPinSpan {
    uint32_t Offset {};
    uint32_t Count {};
  };

  // Analyzes loops, hoists admitted loop-invariant ops into preheaders, rewrites
  // loop uses to canonical pre-pinned defs, and populates per-block reserved masks.
  // Returns true if at least one value was hoisted.
  bool Run(IREmitter* IREmit, const LoopInvariantHoistConfig& Config);

  bool HasHoisted() const {
    return AnyHoisted;
  }

  uint64_t GetBlockReservedRegs(uint32_t BlockID) const {
    return BlockID < BlockReservedRegs.size() ? BlockReservedRegs[BlockID] : 0ULL;
  }

  BlockPinSpan GetBlockPinSpan(uint32_t BlockID) const {
    return BlockID < BlockPinSpans.size() ? BlockPinSpans[BlockID] : BlockPinSpan {};
  }

  const PinnedEntry* GetPinnedEntries() const {
    return PinnedEntries.data();
  }

  uint64_t GetBlockPrePinnedOutMask(uint32_t BlockID) const {
    return BlockID < BlockPrePinnedOutMask.size() ? BlockPrePinnedOutMask[BlockID] : 0ULL;
  }

  bool IsPrePinnedDef(uint32_t NodeID) const {
    return NodeID < PrePinnedDefs.size() && PrePinnedDefs[NodeID] == 1;
  }

  bool IsHoistedNode(uint32_t NodeID) const {
    return NodeID < PrePinnedDefs.size() && PrePinnedDefs[NodeID] != 0;
  }

private:
  struct SuccEdge {
    uint32_t Dst {};
    uint32_t Next {};
  };

  struct PredEdge {
    uint32_t Pred {};
    uint32_t Next {};
  };

  struct ROPageCacheEntry {
    uint64_t PageBase {};
    bool IsRO {};
    bool SameImageSection {};
  };

  struct ContextRange {
    uint32_t Begin {};
    uint32_t End {};
  };

  struct ExprEntry {
    enum class Kind : uint8_t {
      InlineConst,
      PrePinnedRef,
      SRALoad,
      EntrypointOffset,
      Constant,
      VectorImm,
      NamedVectorConst,
      NamedVectorIndexedConst,
      LoadContext,
      LoadDF,
      ReadOnlyLoadMem,
      ReadOnlyLoadMemSigned,
      ReadOnlyVBroadcastFromMem,
      ReadOnlyVLoadVectorExtend,
      ReadOnlyVLoadNonTemporal,
      PureOp,
    };

    Kind ExprKind {Kind::Constant};
    IROps Op {OP_DUMMY};
    OpSize Size {OpSize::iInvalid};
    OpSize ElementSize {OpSize::iInvalid};
    RegClass Class {RegClass::Invalid};
    uint8_t Aux0 {};
    uint8_t Aux1 {};
    uint8_t Depth {};
    uint64_t Imm0 {};
    uint64_t Imm1 {};
    int32_t Child0 {-1};
    int32_t Child1 {-1};
    int32_t Child2 {-1};
    int32_t Child3 {-1};

    // Proven read-only load metadata (derived from key; used to record CodePages on emission).
    uint64_t ROGuestAddr {};
    uint8_t ROByteSize {};
    bool ROSameImageSection {};

    // Derived from the loop's SRA writes and the expression key. Nonzero
    // only for partial GPR inputs, which are never standalone candidates.
    uint64_t VaryingBits {};

    // Per-loop statistics reset per loop.
    uint32_t Cost {};
    uint32_t DefCount {};
    uint32_t HeaderUses {};
    uint32_t BodyUses {};
    uint32_t StoreRegUses {};
    uint32_t NonStoreRegUses {};
    uint32_t L1Uses {};
    uint32_t L2Uses {};
    bool HasExternalConsumer {};
    bool StandaloneEligible {};
    bool Admitted {};
    bool PromotedFromInner {};
    uint32_t PromotedSourceBlockID {};
    OrderedNode* PromotedSourceNode {};
    PhysicalRegister AssignedReg {PhysicalRegister::Invalid()};
    OrderedNode* EmittedRef {};

    bool MatchesKey(const ExprEntry& Other) const {
      return ExprKind == Other.ExprKind && Op == Other.Op && Size == Other.Size && ElementSize == Other.ElementSize &&
             Class == Other.Class && Aux0 == Other.Aux0 && Aux1 == Other.Aux1 && Imm0 == Other.Imm0 && Imm1 == Other.Imm1 &&
             Child0 == Other.Child0 && Child1 == Other.Child1 && Child2 == Other.Child2 && Child3 == Other.Child3;
    }
  };

  struct BlockPinEntry {
    uint32_t BlockID {};
    PinnedEntry Entry {};
  };

  // Outputs consumed by ConstrainedRAPass.
  bool AnyHoisted {};
  fextl::vector<uint64_t> BlockReservedRegs;
  fextl::vector<BlockPinSpan> BlockPinSpans;
  fextl::vector<PinnedEntry> PinnedEntries;
  fextl::vector<uint8_t> PrePinnedDefs;

  // Persistent CFG scratch storage reused across compiles.
  fextl::vector<OrderedNode*> BlockNodes;
  fextl::vector<OrderedNode*> BlockTerminators;
  fextl::vector<uint32_t> BlockOrder;
  fextl::vector<uint8_t> BlockEntryPoint;
  fextl::vector<uint8_t> IsCallReturnBlock;
  fextl::vector<uint32_t> SuccHead;
  fextl::vector<SuccEdge> SuccEdges;
  fextl::vector<uint32_t> PredHead;
  fextl::vector<PredEdge> PredEdges;
  fextl::vector<std::pair<uint32_t, uint32_t>> BackEdges;
  fextl::vector<uint32_t> CandidateHeaders;
  fextl::vector<std::pair<uint32_t, uint32_t>> RankedHeaders; // (InitialLoopSize, HeaderID)
  fextl::vector<uint32_t> InLoopStamp;
  uint32_t CurrentLoopStamp {};
  fextl::vector<uint32_t> ReachStamp;
  uint32_t CurrentReachStamp {};
  fextl::vector<uint32_t> LoopBlocks;
  fextl::vector<uint32_t> OutsidePreds;
  fextl::vector<uint32_t> WorkQueue;
  fextl::vector<uint32_t> DiamondL1Blocks;
  fextl::vector<uint32_t> DiamondL2Blocks;
  fextl::vector<uint32_t> DiamondBridgeBlocks;
  fextl::vector<uint32_t> DiamondBridge1Chain;
  fextl::vector<uint32_t> DiamondL2EntryPreds;
  fextl::vector<uint32_t> GuardOutsidePreds;
  fextl::vector<uint8_t> BlockRegionTag;
  fextl::vector<uint32_t> PromotedExprs;
  fextl::vector<uint64_t> BlockPrePinnedOutMask;
  fextl::vector<BlockPinEntry> RawBlockPins;

  // Per-compile 4 KiB page read-only query memoization cache (cleared once per Run).
  fextl::vector<ROPageCacheEntry> ROPageCache;

  // Persistent per-loop analysis scratch storage.
  fextl::vector<ContextRange> WrittenContextRanges;
  fextl::vector<ExprEntry> ExprTable;
  fextl::vector<int32_t> NodeToExpr;
  fextl::vector<uint32_t> LastUseIP;
  fextl::vector<OrderedNode*> BlockOps;
  fextl::vector<OrderedNode*> DeadWorklist;
  fextl::vector<uint8_t> RemovedMark;
  fextl::vector<uint8_t> ShadowedStoreMark;
  fextl::vector<uint32_t> AdmittedExprs;
  fextl::vector<uint32_t> CandidateIndices;
  fextl::vector<uint64_t> SRAWritesGPR;
  fextl::vector<uint8_t> SRAWritesFPR;
  fextl::vector<uint32_t> TempBlockPinCounts;
};

} // namespace FEXCore::IR
