// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Keeps the upper halves of YMM registers in host registers across loops and removes their redundant context stores
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>

// Without 256-bit SVE a guest YMM register is split: the lower half has a static host register, the upper half lives in
// CPUState::avx_high. The dispatcher only caches the upper half inside a block, so every loop iteration loads the upper halves
// it reads and stores the ones it wrote. An accumulator then goes through memory on every iteration, and scalar VEX code stores
// a zero for each destination register because VEX.128 clears the upper half.
//
// This pass works on whole multiblocks, in three steps:
// 1. Remove stores of zero to upper halves that already are zero on every path.
// 2. Remove stores to upper halves that every path overwrites before anything reads them.
// 3. For each loop, move the remaining accesses to host registers ("pinned" registers) which hold the upper halves for as long
//    as the loop runs. New blocks on the edges into the loop load them, and new blocks on the edges out of it store the ones the
//    loop wrote. Upper halves that a loop only ever clears are cleared once on the way in instead.
//
// The context stays authoritative outside of the loops, at every exit from the multiblock, and at every operation that can look
// at or replace the guest state. While the host is inside a loop, the code block's metadata says which host register holds which
// upper half, so state reconstruction can spill them (see JITPinnedVectorRange).
namespace FEXCore::IR {
namespace {
  constexpr uint32_t HighBegin = offsetof(Core::CPUState, avx_high);
  constexpr uint32_t HighSize = sizeof(Core::CPUState::avx_high[0]);
  constexpr uint32_t NumSlots = sizeof(Core::CPUState::avx_high) / HighSize;
  constexpr uint32_t HighEnd = HighBegin + sizeof(Core::CPUState::avx_high);

  static_assert(HighSize == 16 && NumSlots == 16);

  // One bit per upper half.
  using SlotMask = uint16_t;
  constexpr SlotMask AllSlots = 0xFFFF;

  constexpr uint32_t NoBlock = ~0U;

  constexpr uint32_t SlotOffset(uint32_t Slot) {
    return HighBegin + Slot * HighSize;
  }

  template<typename F>
  void ForEachSlot(SlotMask Mask, F&& Func) {
    for (uint32_t Bits = Mask; Bits != 0; Bits &= Bits - 1) {
      Func(static_cast<uint32_t>(std::countr_zero(Bits)));
    }
  }

  // Shared by the dataflow analysis and the rewrite. Only bit-exact integer
  // operations belong here. In particular, a zero TBL index selects byte 0,
  // while a zero table produces zero for every index.
  template<typename F>
  bool ProducesZero(IROps Op, F IsZeroArg) {
    switch (Op) {
    case OP_COPY:
    case OP_VABS:
    case OP_VNEG:
    case OP_VPOPCOUNT:
    case OP_VSHLI:
    case OP_VUSHRI:
    case OP_VSSHRI:
    case OP_VUSHL:
    case OP_VSSHL:
    case OP_VUSHR:
    case OP_VSSHR:
    case OP_VUSHLS:
    case OP_VUSHRS:
    case OP_VSSHRS:
    case OP_VUSHLSWIDE:
    case OP_VUSHRSWIDE:
    case OP_VSSHRSWIDE:
    case OP_VANDN:
    case OP_VUQSUB:
    case OP_VREV32:
    case OP_VREV64:
    case OP_VDUPELEMENT:
    case OP_VUXTL:
    case OP_VUXTL2:
    case OP_VSXTL:
    case OP_VSXTL2:
    case OP_VSSHLL:
    case OP_VSSHLL2:
    case OP_VSQXTN:
    case OP_VSQXTUN:
    case OP_VUSHRNI:
    case OP_VRSHRN:
    case OP_VSRSHR:
    case OP_VSQSHL:
    case OP_VUQSHL:
    case OP_VUADDLP:
    case OP_VSADDLP:
    case OP_VADDV:
    case OP_VUMINV:
    case OP_VUMAXV:
    case OP_VCMPGTZ:
    case OP_VCMPLTZ:
    case OP_VTBL1: return IsZeroArg(0);
    case OP_VAND:
    case OP_VMUL:
    case OP_VUMULH:
    case OP_VSMULH:
    case OP_VSQDMULH:
    case OP_VUMULL:
    case OP_VUMULL2:
    case OP_VSMULL:
    case OP_VSMULL2:
    case OP_VCMPTST:
    case OP_PCLMUL:
    case OP_VUMIN: return IsZeroArg(0) || IsZeroArg(1);
    case OP_VADD:
    case OP_VSUB:
    case OP_VOR:
    case OP_VXOR:
    case OP_VUMAX:
    case OP_VSMIN:
    case OP_VSMAX:
    case OP_VUQADD:
    case OP_VSQADD:
    case OP_VSQSUB:
    case OP_VURAVG:
    case OP_VADDP:
    case OP_VUMAXP:
    case OP_VUABD:
    case OP_VUABDL:
    case OP_VUSAD8:
    case OP_VCMPGT:
    case OP_VUCMPGT:
    case OP_VXAR:
    case OP_VZIP:
    case OP_VZIP2:
    case OP_VUNZIP:
    case OP_VUNZIP2:
    case OP_VTRN:
    case OP_VTRN2:
    case OP_VEXTR:
    case OP_VSQXTN2:
    case OP_VSQXTNPAIR:
    case OP_VSQXTUN2:
    case OP_VSQXTUNPAIR:
    case OP_VUSHRNI2:
    case OP_VRSHRNPAIR:
    case OP_VTBL2:
    case OP_VTBX1:
    case OP_VBLENDIMM:
    case OP_VINSELEMENT:
    case OP_VSADALP:
    case OP_VBCAX: return IsZeroArg(0) && IsZeroArg(1);
    case OP_VBSL: return (IsZeroArg(1) && IsZeroArg(2)) || (IsZeroArg(0) && IsZeroArg(2));
    case OP_VBLENDMASK: return (IsZeroArg(0) && IsZeroArg(1)) || (IsZeroArg(2) && IsZeroArg(0));
    case OP_VUSDOT:
    case OP_VSDOT: return IsZeroArg(0) && (IsZeroArg(1) || IsZeroArg(2));
    case OP_VMLA:
    case OP_VMLS:
    case OP_VSMLAL:
    case OP_VSMLAL2: return IsZeroArg(2) && (IsZeroArg(0) || IsZeroArg(1));
    case OP_VEOR3:
    case OP_VUABAL: return IsZeroArg(0) && IsZeroArg(1) && IsZeroArg(2);
    default: return false;
    }
  }

  // What a single operation does to the upper halves.
  struct Access {
    SlotMask Read {};
    SlotMask Write {};
    // The part of Write that stores zero.
    SlotMask Zero {};
    // The operation can read or replace all of the guest state, or doesn't preserve the dynamic host registers.
    bool Barrier {};
    // The operation can fault synchronously (e.g. LoadMem/StoreMem/DIV/UDIV), exposing State.avx_high to a signal handler.
    bool CanFault {};
  };

  // An operation that accesses upper halves or is a barrier.
  struct Record {
    Ref Node {};
    IROp_Header* IROp {};
    Access Acc {};

    // The pass removes operations while it goes.
    bool Exists() const {
      return Node && IROp->Op != OP_DUMMY;
    }
  };

  struct BlockInfo {
    Ref Node {};
    IROp_CodeBlock* Op {};
    Ref Terminator {};

    // Its part of AVXHighPromotion::SuccTargets. When HasFallthrough is true, index 0 is the fallthrough target.
    uint32_t SuccBegin {};
    uint16_t NumSuccs {};
    bool HasFallthrough {};

    // Its part of AVXHighPromotion::Records.
    uint32_t FirstRecord {};
    uint32_t NumRecords {};

    SlotMask Read {};
    SlotMask Write {};
    SlotMask NonZeroWrite {};
    // Accessed by something other than a ContextClear.
    SlotMask Direct {};
    bool Barrier {};
    bool HasContextClear {};

    // Dataflow. ZeroIn: the upper half is zero on every path to this block. DeadIn: every path from the start of this block
    // overwrites the upper half before reading it.
    SlotMask ZeroKeep {AllSlots}, ZeroGen {}, ZeroIn {};
    SlotMask DeadKeep {AllSlots}, DeadGen {}, DeadIn {}, DeadOut {};

    // Loop detection.
    uint32_t Scope {};
    uint32_t Loop {};
    uint32_t Index {};
    uint32_t LowLink {};
    bool OnStack {};

    // Synthesized entry/exit block metadata for loop handoff elimination.
    bool IsSynthesizedEntry {};
    bool IsSynthesizedExit {};
    SlotMask EntryClear {};
    uint32_t EntryHeader {NoBlock};
    SlotMask ExitSpillSlots {};
    SlotMask RegionDirtySlots {};
  };
} // namespace

class AVXHighPromotion final : public Pass {
public:
  explicit AVXHighPromotion(bool Is64BitMode)
    : PinnedFPRBase {GetPinnedFPRBase(Is64BitMode)} { }

  void Run(IREmitter* IREmit) override;

private:
  const uint32_t PinnedFPRBase;
  IREmitter* IREmit {};
  IRListView* IR {};

  // Indexed by IROp_CodeBlock::ID.
  fextl::vector<BlockInfo> Blocks;
  // Block IDs in layout order.
  fextl::vector<uint32_t> Layout;
  // Flat successor list indexed by BlockInfo::SuccBegin / NumSuccs.
  fextl::vector<uint32_t> SuccTargets;
  // Few of the operations matter here, so they are only looked for once.
  fextl::vector<Record> Records;
  // Values that may have lost their last use.
  fextl::vector<Ref> MaybeUnused;
  fextl::vector<uint8_t> LiveValues;
  // Scratch map from SSA NodeID to op index inside a candidate tail-split block.
  fextl::vector<uint32_t> NodePosInBlock;
  bool ZeroInValid {};
  bool AnyBlocksUnlinked {};
  bool AnyPostPromotionDeadStoreCandidate {};

  struct TailSplitCandidate {
    Ref SplitNode {};
    const IROp_GuestOpcode* CopyGuestOpcode {};
    uint32_t PrefixRecCount {};
    SlotMask PrefixRead {};
    SlotMask PrefixWrite {};
    SlotMask PrefixNonZeroWrite {};
    SlotMask PrefixDirect {};
    SlotMask SuffixDeadIn {};
    std::array<uint8_t, NumSlots> PrefixOps {};

    bool Valid() const {
      return SplitNode != nullptr;
    }
  };

  uint32_t LastScope {};
  uint32_t LastLoop {};

  struct Frame {
    uint32_t Block;
    uint32_t NextSucc;
  };
  fextl::vector<Frame> DFSStack;
  fextl::vector<uint32_t> SCCStack;

  static bool IsZero(const IROp_Header* Op) {
    switch (Op->Op) {
    case OP_LOADNAMEDVECTORCONSTANT: return Op->C<IROp_LoadNamedVectorConstant>()->Constant == IR::NamedVectorConstant::NAMED_VECTOR_ZERO;
    case OP_VECTORIMM: return Op->C<IROp_VectorImm>()->Immediate == 0;
    case OP_INLINECONSTANT: return Op->C<IROp_InlineConstant>()->Constant == 0;
    case OP_CONSTANT: return Op->C<IROp_Constant>()->Constant == 0;
    default: return false;
    }
  }

  Access Decode(const IROp_Header* IROp) const;
  void AddBlock(Ref Node);
  void Summarize(BlockInfo& Block);
  void SummarizeAll();

  std::span<Record> RecordsOf(const BlockInfo& Block) {
    return {Records.data() + Block.FirstRecord, Block.NumRecords};
  }
  std::span<uint32_t> SuccsOf(const BlockInfo& Block) {
    return {SuccTargets.data() + Block.SuccBegin, Block.NumSuccs};
  }
  std::span<const uint32_t> SuccsOf(const BlockInfo& Block) const {
    return {SuccTargets.data() + Block.SuccBegin, Block.NumSuccs};
  }

  Ref EmitZero() {
    return IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  }
  Ref EmitSingleZeroStore(uint32_t Slot);
  Ref EmitStore(uint32_t Slot, Ref Value, SlotMask AvoidGprZeroSlots = 0);
  void EmitZeroStores(SlotMask Slots, SlotMask AvoidGprZeroSlots = 0);
  void EmitStoreToPin(uint32_t Pin, Ref Value);
  void ReplaceLoad(Record& Rec, Ref Value);
  Ref StoredValue(const Record& Rec, uint32_t Slot) const;
  void RemoveStore(Record& Rec);
  static uint32_t ZeroStoresInsnCost(SlotMask Slots, SlotMask AvoidGprZeroSlots = 0);
  bool DropWrites(Record& Rec, SlotMask Drop, bool AllowNarrowContextClear = true, SlotMask AvoidGprZeroSlots = 0);
  void RebuildBlockRecords(uint32_t ID);
  void TryFoldZeroVectorOp(Ref OpNode, IROp_Header* IROp);
  void RemoveUnusedValues();

  SlotMask ComputeBlockZeroOut(uint32_t ID) const;
  SlotMask ComputeZeroAtRegionEntry(uint32_t Header, const fextl::vector<TailSplitCandidate>* TailSplits = nullptr) const;
  SlotMask TraceZeroOut(const BlockInfo& Block, fextl::vector<uint8_t>& ZeroValues);
  void ComputeZeroIn(bool TraceStores = false);
  void ComputeDeadIn(SlotMask Slots = AllSlots);
  void RemoveRedundantZeroes();
  void RemoveDeadStores();
  void NarrowRedundantContextClears();
  void EliminateMatchingLoopHandoffs();
  void RemovePostPromotionDeadStores();

  void FindLoops(const fextl::vector<uint32_t>& Scope, fextl::vector<fextl::vector<uint32_t>>& Loops);
  uint32_t MaxPressure(const fextl::vector<uint32_t>& Loop, SlotMask IgnoredSlots = AllSlots,
                       const fextl::vector<TailSplitCandidate>* TailSplits = nullptr);

  struct LoopPins {
    uint32_t Count {};
    std::array<uint8_t, MaxPinnedFPRs> Slot {};
    SlotMask Slots {};
  };
  static SlotMask DecodePinnedMask(uint64_t PinnedSlots);
  bool AlignPinsToPromotedPred(uint32_t Header, LoopPins& Pins) const;
  bool AlignPinsToPromotedSucc(const fextl::vector<uint32_t>& Region, LoopPins& Pins) const;
  void OrderPinsForUnpromotedSuccs(const fextl::vector<uint32_t>& Loop, const fextl::vector<uint8_t>& InAnyLoop, LoopPins& Pins) const;
  // Returns the blocks to look for inner loops in, if this loop as a whole needs too many registers.
  fextl::vector<uint32_t> PromoteLoop(const fextl::vector<uint32_t>& Loop, const fextl::vector<uint8_t>& InAnyLoop);
  TailSplitCandidate FindTailSplit(uint32_t ID);
  uint32_t MaterializeTailSplit(uint32_t ID, const TailSplitCandidate& Split);
  void PromoteAcyclicRegions(const fextl::vector<uint8_t>& InAnyLoop, uint32_t InitialBlockCount);
  void PromoteAcyclicComponent(const fextl::vector<uint32_t>& Component, fextl::vector<TailSplitCandidate>& TailSplits);
  fextl::vector<uint32_t>
  TrimToConvexHull(const fextl::vector<uint32_t>& Region, SlotMask ActiveMask, const fextl::vector<TailSplitCandidate>& TailSplits) const;
  void RewritePinnedRegion(const fextl::vector<uint32_t>& Region, const LoopPins& Pins, uint64_t PinnedSlots,
                           SlotMask ExtraContextClearDrop = 0, SlotMask AvoidGprZeroSlots = 0, bool AllowNarrowContextClear = false);
  void AddLoopEntry(uint32_t Header, SlotMask Clear, const LoopPins& Pins, SlotMask ZeroAtEntry = 0);
  template<typename DirtyForTargetFn>
  void AddRegionExits(const fextl::vector<uint32_t>& Region, const LoopPins& Pins, uint64_t PinnedSlots, DirtyForTargetFn&& DirtyForTarget);
  void AddLoopExits(const fextl::vector<uint32_t>& Loop, const LoopPins& Pins, uint64_t PinnedSlots, SlotMask Dirty);
  uint32_t CreateBlock(const LoopPins& Pins);
  void RetargetEdge(uint32_t From, uint32_t Edge, uint32_t To);

  bool InLoop(uint32_t Block) const {
    return Blocks[Block].Loop == LastLoop;
  }
};

Access AVXHighPromotion::Decode(const IROp_Header* IROp) const {
  // Which upper halves a context access covers. Anything that isn't made of whole upper halves is left alone.
  const auto Slots = [](uint32_t Offset, uint32_t Size, SlotMask* Mask) -> bool {
    if (Offset >= HighEnd || Offset + Size <= HighBegin) {
      *Mask = 0;
      return true;
    }
    if (Offset < HighBegin || Offset + Size > HighEnd || (Offset - HighBegin) % HighSize != 0 || Size % HighSize != 0) {
      return false;
    }
    *Mask = static_cast<SlotMask>(((1U << (Size / HighSize)) - 1) << ((Offset - HighBegin) / HighSize));
    return true;
  };

  Access Acc {};
  switch (IROp->Op) {
  case OP_LOADCONTEXT: Acc.Barrier = !Slots(IROp->C<IROp_LoadContext>()->Offset, OpSizeToSize(IROp->Size), &Acc.Read); break;
  case OP_LOADCONTEXTPAIR: {
    // Only used to save all of the AVX state.
    SlotMask Mask {};
    Acc.Barrier = !Slots(IROp->C<IROp_LoadContextPair>()->Offset, OpSizeToSize(IROp->Size) * 2, &Mask) || Mask != 0;
    break;
  }
  case OP_STORECONTEXT: {
    const auto* Op = IROp->C<IROp_StoreContext>();
    Acc.Barrier = !Slots(Op->Offset, OpSizeToSize(IROp->Size), &Acc.Write);
    if (Acc.Write && IsZero(IR->GetOp<IROp_Header>(Op->Value))) {
      Acc.Zero = Acc.Write;
    }
    break;
  }
  case OP_STORECONTEXTPAIR: {
    const auto* Op = IROp->C<IROp_StoreContextPair>();
    Acc.Barrier = !Slots(Op->Offset, OpSizeToSize(IROp->Size) * 2, &Acc.Write);
    if (Acc.Write) {
      const bool Zero1 = IsZero(IR->GetOp<IROp_Header>(Op->Value1));
      const bool Zero2 = IsZero(IR->GetOp<IROp_Header>(Op->Value2));
      if (IROp->Size == OpSize::i128Bit) {
        const SlotMask Low = Acc.Write & -Acc.Write;
        Acc.Zero = (Zero1 ? Low : 0) | (Zero2 ? (Acc.Write & ~Low) : 0);
      } else if (Zero1 && Zero2) {
        Acc.Zero = Acc.Write;
      } else {
        Acc.Barrier = true;
      }
    }
    break;
  }
  case OP_CONTEXTCLEAR: {
    const auto* Op = IROp->C<IROp_ContextClear>();
    Acc.Barrier = !Slots(Op->Offset, Op->Size, &Acc.Write);
    Acc.Zero = Acc.Write;
    break;
  }
  case OP_LOADCONTEXTINDEXED:
  case OP_STORECONTEXTINDEXED: {
    // Used for the x87 stack, which isn't near the upper halves.
    const uint32_t Offset =
      IROp->Op == OP_LOADCONTEXTINDEXED ? IROp->C<IROp_LoadContextIndexed>()->BaseOffset : IROp->C<IROp_StoreContextIndexed>()->BaseOffset;
    Acc.Barrier = Offset >= HighBegin && Offset < HighEnd;
    break;
  }

  // These leave the JIT, or run code that can look at the guest state.
  case OP_EXITFUNCTION:
  case OP_SYSCALL:
  case OP_THUNK:
  case OP_BREAK:
  case OP_CALLBACKRETURN:
  case OP_VALIDATECODE:
  case OP_CPUID:
  case OP_XGETBV:
  case OP_RDRAND:
  case OP_PROCESSORID:
  case OP_MONOBACKPATCHERWRITE:
  case OP_PRINT:
  case OP_PRINTMSG: Acc.Barrier = true; break;
  default: break;
  }

  if (Acc.Barrier) {
    return {.Barrier = true};
  }
  Acc.CanFault = IR::CanFault(IROp->Op);
  return Acc;
}

void AVXHighPromotion::AddBlock(Ref Node) {
  auto* Op = IR->GetOp<IROp_CodeBlock>(Node);
  LOGMAN_THROW_A_FMT(Op->ID < Blocks.size(), "Block ID out of range");

  auto& Block = Blocks[Op->ID];
  Block = {.Node = Node, .Op = Op};

  auto Last = IR->at(Op->Last);
  --Last;
  auto [Terminator, TermOp] = Last();
  Block.Terminator = Terminator;

  Block.SuccBegin = static_cast<uint32_t>(SuccTargets.size());
  if (TermOp->Op == OP_JUMP) {
    SuccTargets.push_back(IR->GetOp<IROp_CodeBlock>(TermOp->C<IROp_Jump>()->TargetBlock)->ID);
    Block.NumSuccs = 1;
    Block.HasFallthrough = true;
  } else if (TermOp->Op == OP_CONDJUMP) {
    // The JIT falls through to the false block.
    SuccTargets.push_back(IR->GetOp<IROp_CodeBlock>(TermOp->C<IROp_CondJump>()->FalseBlock)->ID);
    SuccTargets.push_back(IR->GetOp<IROp_CodeBlock>(TermOp->C<IROp_CondJump>()->TrueBlock)->ID);
    Block.NumSuccs = 2;
    Block.HasFallthrough = true;
  } else if (TermOp->Op == OP_SWITCHJUMP) {
    const auto* Jump = TermOp->C<IROp_SwitchJump>();
    SuccTargets.push_back(IR->GetOp<IROp_CodeBlock>(Jump->FallbackBlock)->ID);
    for (const auto Target : IR->GetSwitchJumpTargets(Jump)) {
      SuccTargets.push_back(IR->GetOp<IROp_CodeBlock>(Target)->ID);
    }
    Block.NumSuccs = static_cast<uint16_t>(1 + Jump->Count);
    Block.HasFallthrough = false;
  }

  Block.FirstRecord = Records.size();
  for (auto It = IR->at(Op->Begin), End = IR->at(Op->Last); It != End; ++It) {
    auto [CodeNode, IROp] = It();
    if (const auto Acc = Decode(IROp); Acc.Barrier || Acc.CanFault || Acc.Read || Acc.Write) {
      Records.push_back({CodeNode, IROp, Acc});
    }
  }
  Block.NumRecords = Records.size() - Block.FirstRecord;
}

void AVXHighPromotion::Summarize(BlockInfo& Block) {
  Block.Read = Block.Write = Block.NonZeroWrite = Block.Direct = 0;
  Block.Barrier = false;
  Block.HasContextClear = false;
  Block.ZeroKeep = Block.DeadKeep = AllSlots;
  Block.ZeroGen = Block.DeadGen = 0;

  SlotMask Seen {};
  for (const auto& Rec : RecordsOf(Block)) {
    if (!Rec.Exists()) {
      continue;
    }

    const auto& Acc = Rec.Acc;
    if (Acc.Barrier) {
      Block.Barrier = true;
      Block.ZeroKeep = Block.ZeroGen = 0;
      Block.DeadKeep &= Seen;
      Seen = AllSlots;
      continue;
    }

    if (Acc.CanFault) {
      // A synchronous fault exposes State.avx_high to a signal handler, so writes before it
      // cannot be dropped as dead stores, without blocking loop pinning or ZeroIn propagation.
      Block.DeadKeep &= Seen;
      Seen = AllSlots;
      continue;
    }

    Block.Read |= Acc.Read;
    Block.Write |= Acc.Write;
    Block.NonZeroWrite |= Acc.Write & ~Acc.Zero;
    if (Rec.IROp->Op == OP_CONTEXTCLEAR) {
      Block.HasContextClear = true;
    } else {
      Block.Direct |= Acc.Read | Acc.Write;
    }

    Block.ZeroKeep &= ~Acc.Write;
    Block.ZeroGen = (Block.ZeroGen & ~Acc.Write) | Acc.Zero;

    Block.DeadGen |= Acc.Write & ~Seen;
    Block.DeadKeep &= ~((Acc.Read | Acc.Write) & ~Seen);
    Seen |= Acc.Read | Acc.Write;
  }
}

void AVXHighPromotion::SummarizeAll() {
  for (const uint32_t ID : Layout) {
    if (Blocks[ID].NumRecords) {
      Summarize(Blocks[ID]);
    }
  }
}

Ref AVXHighPromotion::EmitSingleZeroStore(uint32_t Slot) {
  // Zero doesn't need a vector register. Inline constants don't have a register class, so the operation is created with a
  // regular constant first.
  Ref Zero = IREmit->_Constant(0);
  Ref Store = IREmit->_StoreContextPair(OpSize::i64Bit, RegClass::GPR, Zero, Zero, SlotOffset(Slot));
  Ref InlineZero = IREmit->_InlineConstant(0);
  IREmit->ReplaceNodeArgument(Store, 0, InlineZero);
  IREmit->ReplaceNodeArgument(Store, 1, InlineZero);
  IREmit->Remove(Zero);
  return Store;
}

Ref AVXHighPromotion::EmitStore(uint32_t Slot, Ref Value, SlotMask AvoidGprZeroSlots) {
  if ((AvoidGprZeroSlots & (1U << Slot)) || !IsZero(IREmit->GetOpHeader(IREmit->WrapNode(Value)))) {
    return IREmit->_StoreContextFPR(OpSize::i128Bit, Value, SlotOffset(Slot));
  }
  return EmitSingleZeroStore(Slot);
}

void AVXHighPromotion::EmitZeroStores(SlotMask Slots, SlotMask AvoidGprZeroSlots) {
  if (Slots == AllSlots) {
    IREmit->_ContextClear(HighBegin, HighEnd - HighBegin);
    return;
  }
  Ref Zero {};
  while (Slots) {
    const uint32_t Slot = std::countr_zero(Slots);
    if (Slots & (2U << Slot)) {
      if (!Zero) {
        Zero = EmitZero();
      }
      IREmit->_StoreContextPair(OpSize::i128Bit, RegClass::FPR, Zero, Zero, SlotOffset(Slot));
      Slots &= ~(3U << Slot);
    } else if (AvoidGprZeroSlots & (1U << Slot)) {
      if (!Zero) {
        Zero = EmitZero();
      }
      IREmit->_StoreContextFPR(OpSize::i128Bit, Zero, SlotOffset(Slot));
      Slots &= ~(1U << Slot);
    } else {
      EmitSingleZeroStore(Slot);
      Slots &= ~(1U << Slot);
    }
  }
}

void AVXHighPromotion::EmitStoreToPin(uint32_t Pin, Ref Value) {
  Ref Store = IREmit->_StoreRegister(Value, OpSize::i128Bit);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, PinnedFPRBase + Pin).Raw;
}

void AVXHighPromotion::ReplaceLoad(Record& Rec, Ref Value) {
  if (Rec.Node->GetUses() != 0) {
    IREmit->ReplaceUsesWithAfter(Rec.Node, Value, Rec.Node);
  }
  IREmit->Remove(Rec.Node);
  Rec = {};
}

// The value a store writes to one of the upper halves it covers.
Ref AVXHighPromotion::StoredValue(const Record& Rec, uint32_t Slot) const {
  if (Rec.IROp->Op == OP_STORECONTEXT) {
    return IR->GetNode(Rec.IROp->C<IROp_StoreContext>()->Value);
  }
  const auto* Op = Rec.IROp->C<IROp_StoreContextPair>();
  return IR->GetNode(static_cast<uint32_t>(std::countr_zero(Rec.Acc.Write)) == Slot ? Op->Value1 : Op->Value2);
}

void AVXHighPromotion::RemoveStore(Record& Rec) {
  const uint8_t NumArgs = IR::GetArgs(Rec.IROp->Op);
  for (uint8_t i = 0; i < NumArgs; ++i) {
    MaybeUnused.push_back(IR->GetNode(Rec.IROp->Args[i]));
  }
  IREmit->Remove(Rec.Node);
  Rec = {};
}

uint32_t AVXHighPromotion::ZeroStoresInsnCost(SlotMask Slots, SlotMask AvoidGprZeroSlots) {
  uint32_t Pairs = 0;
  uint32_t Singles = 0;
  bool NeedsZeroReg = false;
  while (Slots) {
    const uint32_t Slot = std::countr_zero(Slots);
    if (Slots & (2U << Slot)) {
      ++Pairs;
      NeedsZeroReg = true;
      Slots &= ~(3U << Slot);
    } else {
      ++Singles;
      NeedsZeroReg |= (AvoidGprZeroSlots & (1U << Slot)) != 0;
      Slots &= ~(1U << Slot);
    }
  }
  return Pairs + Singles + (NeedsZeroReg ? 1U : 0U);
}

// Removes the given upper halves from what a store writes. Returns true when a ContextClear was
// expanded into multiple zero stores so the caller refreshes the block's record slice afterward.
bool AVXHighPromotion::DropWrites(Record& Rec, SlotMask Drop, bool AllowNarrowContextClear, SlotMask AvoidGprZeroSlots) {
  const SlotMask Remaining = Rec.Acc.Write & ~Drop;
  if (Remaining == Rec.Acc.Write) {
    return false;
  }

  if (!Remaining) {
    RemoveStore(Rec);
    return false;
  }

  if (Rec.IROp->Op == OP_CONTEXTCLEAR) {
    if (!AllowNarrowContextClear) {
      return false;
    }
    // Narrow a sparse vzeroupper/vzeroall only when individual/pair zero stores are strictly
    // cheaper than the bulk clear on both standard ARM64 (movi + N/2 stp) and ZVA hosts.
    const uint32_t OrigSlots = static_cast<uint32_t>(std::popcount(Rec.Acc.Write));
    const uint32_t OrigCost = (OrigSlots + 1U) / 2U + 1U;
    const uint32_t NewCost = ZeroStoresInsnCost(Remaining, AvoidGprZeroSlots);
    if (NewCost + 1U >= OrigCost) {
      return false;
    }

    IREmit->SetWriteCursorBefore(Rec.Node);
    const uint32_t FirstSlot = std::countr_zero(Remaining);
    if (std::has_single_bit(Remaining)) {
      Ref Store = (AvoidGprZeroSlots & Remaining) ? IREmit->_StoreContextFPR(OpSize::i128Bit, EmitZero(), SlotOffset(FirstSlot)) :
                                                    EmitSingleZeroStore(FirstSlot);
      const Access Acc {.Write = Remaining, .Zero = Remaining};
      RemoveStore(Rec);
      Rec = {Store, IR->GetOp<IROp_Header>(Store), Acc};
      return false;
    }
    if (Remaining == static_cast<SlotMask>(3U << FirstSlot)) {
      Ref Zero = EmitZero();
      Ref Store = IREmit->_StoreContextPair(OpSize::i128Bit, RegClass::FPR, Zero, Zero, SlotOffset(FirstSlot));
      const Access Acc {.Write = Remaining, .Zero = Remaining};
      RemoveStore(Rec);
      Rec = {Store, IR->GetOp<IROp_Header>(Store), Acc};
      return false;
    }

    EmitZeroStores(Remaining, AvoidGprZeroSlots);
    RemoveStore(Rec);
    return true;
  }

  // This is a pair, so one of the two is left.
  const uint32_t Slot = std::countr_zero(Remaining);
  LOGMAN_THROW_A_FMT(std::has_single_bit(Remaining), "Unexpected store");
  IREmit->SetWriteCursorBefore(Rec.Node);
  Ref Store = EmitStore(Slot, StoredValue(Rec, Slot), AvoidGprZeroSlots);
  const Access Acc {.Write = Remaining, .Zero = static_cast<SlotMask>(Rec.Acc.Zero & Remaining)};
  RemoveStore(Rec);
  Rec = {Store, IR->GetOp<IROp_Header>(Store), Acc};
  return false;
}

void AVXHighPromotion::RebuildBlockRecords(uint32_t ID) {
  auto& Block = Blocks[ID];
  Block.FirstRecord = static_cast<uint32_t>(Records.size());
  for (auto It = IR->at(Block.Op->Begin), End = IR->at(Block.Op->Last); It != End; ++It) {
    auto [CodeNode, IROp] = It();
    if (const auto Acc = Decode(IROp); Acc.Barrier || Acc.CanFault || Acc.Read || Acc.Write) {
      Records.push_back({CodeNode, IROp, Acc});
    }
  }
  Block.NumRecords = static_cast<uint32_t>(Records.size()) - Block.FirstRecord;
}

void AVXHighPromotion::TryFoldZeroVectorOp(Ref OpNode, IROp_Header* IROp) {
  if (IROp->Size != OpSize::i128Bit) {
    return;
  }

  auto GetArg = [&](uint8_t Idx) -> Ref {
    const OrderedNodeWrapper W = IROp->Args[Idx];
    if (W.IsInvalid() || W.IsImmediate()) {
      return nullptr;
    }
    return IR->GetNode(W);
  };
  auto IsVec128 = [&](Ref Node) -> bool {
    return Node && IR->GetOp<IROp_Header>(Node)->Size == OpSize::i128Bit;
  };
  auto IsZeroNode = [&](Ref Node) -> bool {
    return Node && IsZero(IR->GetOp<IROp_Header>(Node));
  };

  Ref Replacement = nullptr;
  bool FoldToZero = ProducesZero(IROp->Op, [&](uint8_t Idx) { return IsZeroNode(GetArg(Idx)); });
  if (!FoldToZero) {
    switch (IROp->Op) {
    case OP_VADD:
    case OP_VUQADD:
    case OP_VSQADD:
    case OP_VOR:
    case OP_VXOR:
    case OP_VUMAX: {
      Ref A = GetArg(0);
      Ref B = GetArg(1);
      if (IsZeroNode(A) && IsVec128(B)) {
        Replacement = B;
      } else if (IsZeroNode(B) && IsVec128(A)) {
        Replacement = A;
      } else if (IROp->Op == OP_VXOR && A && A == B) {
        FoldToZero = true;
      } else if ((IROp->Op == OP_VOR || IROp->Op == OP_VUMAX) && A && A == B && IsVec128(A)) {
        Replacement = A;
      }
      break;
    }
    case OP_VAND:
    case OP_VUMIN:
    case OP_VSMIN:
    case OP_VSMAX:
    case OP_VBLENDIMM: {
      Ref A = GetArg(0);
      Ref B = GetArg(1);
      if (A && A == B && IsVec128(A)) {
        Replacement = A;
      }
      break;
    }
    case OP_VSUB:
    case OP_VUQSUB:
    case OP_VSQSUB:
    case OP_VANDN: {
      // VAndn(A, B) = A & ~B.
      Ref A = GetArg(0);
      Ref B = GetArg(1);
      if (IsZeroNode(B) && IsVec128(A)) {
        Replacement = A;
      } else if (A && A == B) {
        FoldToZero = true;
      }
      break;
    }
    case OP_VCMPGT:
    case OP_VUCMPGT:
    case OP_VUABD:
    case OP_VUSAD8: {
      Ref A = GetArg(0);
      Ref B = GetArg(1);
      if (A && A == B) {
        FoldToZero = true;
      }
      break;
    }
    case OP_VBSL: {
      Ref Mask = GetArg(0);
      Ref TrueVal = GetArg(1);
      Ref FalseVal = GetArg(2);
      if (IsZeroNode(Mask) && IsVec128(FalseVal)) {
        Replacement = FalseVal;
      } else if (TrueVal && TrueVal == FalseVal && IsVec128(TrueVal)) {
        Replacement = TrueVal;
      } else if (IsZeroNode(TrueVal) && IsVec128(FalseVal) && IsVec128(Mask) && OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VAndn(OpSize::i128Bit, FalseVal, Mask);
      } else if (IsZeroNode(FalseVal) && IsVec128(TrueVal) && IsVec128(Mask) && OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VAnd(OpSize::i128Bit, TrueVal, Mask);
      }
      break;
    }
    case OP_VBLENDMASK: {
      Ref FalseVal = GetArg(0);
      Ref TrueVal = GetArg(1);
      Ref Mask = GetArg(2);
      if (IsZeroNode(Mask) && IsVec128(FalseVal)) {
        Replacement = FalseVal;
      } else if (FalseVal && FalseVal == TrueVal && IsVec128(FalseVal)) {
        Replacement = FalseVal;
      } else if (IsZeroNode(TrueVal) && IsVec128(FalseVal) && IsVec128(Mask) && OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VAndn(OpSize::i128Bit, FalseVal, Mask);
      } else if (IsZeroNode(FalseVal) && IsVec128(TrueVal) && IsVec128(Mask) && OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VAnd(OpSize::i128Bit, TrueVal, Mask);
      }
      break;
    }
    case OP_VTBL2: {
      Ref Table1 = GetArg(0);
      Ref Table2 = GetArg(1);
      Ref Indices = GetArg(2);
      if (!IsZeroNode(Table1) && IsZeroNode(Table2) && IsVec128(Table1) && IsVec128(Indices) && OpNode->GetUses() != 0) {
        // Indices in [16, 31] read zero from Table2 in VTBL2 and are out-of-range (also zero) in VTBL1.
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VTBL1(OpSize::i128Bit, Table1, Indices);
      }
      break;
    }
    case OP_VUSHL:
    case OP_VSSHL:
    case OP_VUSHR:
    case OP_VSSHR:
    case OP_VUSHLS:
    case OP_VUSHRS:
    case OP_VSSHRS:
    case OP_VUSHLSWIDE:
    case OP_VUSHRSWIDE:
    case OP_VSSHRSWIDE: {
      Ref Vec = GetArg(0);
      Ref Shift = GetArg(1);
      if (IsZeroNode(Shift) && IsVec128(Vec)) {
        Replacement = Vec;
      }
      break;
    }
    case OP_VMLA:
    case OP_VMLS:
    case OP_VSMLAL:
    case OP_VSMLAL2: {
      Ref V1 = GetArg(0);
      Ref V2 = GetArg(1);
      Ref Acc = GetArg(2);
      if ((IsZeroNode(V1) || IsZeroNode(V2)) && IsVec128(Acc)) {
        Replacement = Acc;
      } else if (IROp->Op == OP_VMLA && IsZeroNode(Acc) && IsVec128(V1) && IsVec128(V2) && OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VMul(OpSize::i128Bit, IROp->ElementSize, V1, V2);
      }
      break;
    }
    case OP_VEXTR: {
      // VExtr(Lower, Upper, Index) extracts from [Lower:Upper] starting at Index elements from Upper.
      Ref Lower = GetArg(0);
      Ref Upper = GetArg(1);
      const uint8_t Index = IROp->C<IROp_VExtr>()->Index;
      if (Index == 0 && IsVec128(Upper)) {
        Replacement = Upper;
      } else if (IROp->ElementSize == OpSize::i8Bit && Index == 16 && IsVec128(Lower)) {
        Replacement = Lower;
      } else if (IROp->ElementSize == OpSize::i8Bit && Index >= 16 && IsZeroNode(Lower)) {
        FoldToZero = true;
      }
      break;
    }
    case OP_VUSDOT:
    case OP_VSDOT: {
      Ref Acc = GetArg(0);
      Ref V1 = GetArg(1);
      Ref V2 = GetArg(2);
      if ((IsZeroNode(V1) || IsZeroNode(V2)) && IsVec128(Acc)) {
        Replacement = Acc;
      }
      break;
    }
    case OP_VSADALP: {
      Ref Acc = GetArg(0);
      Ref V = GetArg(1);
      if (IsZeroNode(V) && IsVec128(Acc)) {
        Replacement = Acc;
      }
      break;
    }
    case OP_VUABAL: {
      Ref Acc = GetArg(0);
      Ref V1 = GetArg(1);
      Ref V2 = GetArg(2);
      if (V1 && V1 == V2 && IsVec128(Acc)) {
        Replacement = Acc;
      }
      break;
    }
    case OP_VSQXTNPAIR: {
      Ref Lower = GetArg(0);
      Ref Upper = GetArg(1);
      if (IsZeroNode(Upper) && IsVec128(Lower) && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit &&
          OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VSQXTN(OpSize::i128Bit, IROp->ElementSize << 1, Lower);
      }
      break;
    }
    case OP_VSQXTUNPAIR: {
      Ref Lower = GetArg(0);
      Ref Upper = GetArg(1);
      if (IsZeroNode(Upper) && IsVec128(Lower) && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit &&
          OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VSQXTUN(OpSize::i128Bit, IROp->ElementSize << 1, Lower);
      }
      break;
    }
    case OP_VRSHRNPAIR: {
      Ref Lower = GetArg(0);
      Ref Upper = GetArg(1);
      if (IsZeroNode(Upper) && IsVec128(Lower) && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit &&
          OpNode->GetUses() != 0) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = IREmit->_VRSHRN(OpSize::i128Bit, IROp->ElementSize << 1, Lower, IROp->C<IROp_VRSHRNPair>()->BitShift);
      }
      break;
    }
    case OP_VEOR3: {
      Ref A = GetArg(0);
      Ref B = GetArg(1);
      Ref C = GetArg(2);
      if (((IsZeroNode(A) && IsZeroNode(B)) || (A && A == B)) && IsVec128(C)) {
        Replacement = C;
      } else if (((IsZeroNode(A) && IsZeroNode(C)) || (A && A == C)) && IsVec128(B)) {
        Replacement = B;
      } else if (((IsZeroNode(B) && IsZeroNode(C)) || (B && B == C)) && IsVec128(A)) {
        Replacement = A;
      }
      break;
    }
    case OP_VBCAX: {
      // VBcax(V1, V2, V3) = V1 ^ (V2 & ~V3).
      Ref V1 = GetArg(0);
      Ref V2 = GetArg(1);
      Ref V3 = GetArg(2);
      if ((IsZeroNode(V2) || (V2 && V2 == V3)) && IsVec128(V1)) {
        Replacement = V1;
      } else if (IsZeroNode(V1) && IsZeroNode(V3) && IsVec128(V2)) {
        Replacement = V2;
      }
      break;
    }
    default: return;
    }
  }

  if (!FoldToZero && !Replacement) {
    return;
  }

  if (OpNode->GetUses() != 0) {
    if (FoldToZero) {
      // Reuse an existing 128-bit zero operand if available to avoid emitting a duplicate zero node.
      const uint8_t NumArgs = IR::GetArgs(IROp->Op);
      for (uint8_t i = 0; i < NumArgs; ++i) {
        Ref Arg = GetArg(i);
        if (IsZeroNode(Arg) && IsVec128(Arg)) {
          Replacement = Arg;
          break;
        }
      }
      if (!Replacement) {
        IREmit->SetWriteCursorBefore(OpNode);
        Replacement = EmitZero();
      }
    }
    IREmit->ReplaceUsesWithAfter(OpNode, Replacement, OpNode);
  }

  const uint8_t NumArgs = IR::GetArgs(IROp->Op);
  for (uint8_t i = 0; i < NumArgs; ++i) {
    if (Ref Arg = GetArg(i)) {
      MaybeUnused.push_back(Arg);
    }
  }
  IREmit->Remove(OpNode);
  IROp->Op = OP_DUMMY;
}

void AVXHighPromotion::RemoveUnusedValues() {
  while (!MaybeUnused.empty()) {
    Ref Node = MaybeUnused.back();
    MaybeUnused.pop_back();

    const auto* IROp = IR->GetOp<IROp_Header>(Node);
    if (Node->GetUses() != 0 || !GetHasDest(IROp->Op) || IR::HasSideEffects(IROp->Op) || IROp->Op == OP_DUMMY) {
      continue;
    }

    const uint8_t NumArgs = IR::GetArgs(IROp->Op);
    for (uint8_t i = 0; i < NumArgs; ++i) {
      if (!IROp->Args[i].IsInvalid()) {
        MaybeUnused.push_back(IR->GetNode(IROp->Args[i]));
      }
    }
    IREmit->Remove(Node);
    // It can be in the list more than once, and have a record.
    IR->GetOp<IROp_Header>(Node)->Op = OP_DUMMY;
  }
}

SlotMask AVXHighPromotion::DecodePinnedMask(uint64_t PinnedSlots) {
  SlotMask Mask {};
  while (PinnedSlots) {
    const uint32_t Encoded = static_cast<uint32_t>(PinnedSlots & 0xFFU);
    if (Encoded > 0 && Encoded <= NumSlots) {
      Mask |= static_cast<SlotMask>(1U << (Encoded - 1));
    }
    PinnedSlots >>= 8;
  }
  return Mask;
}

SlotMask AVXHighPromotion::ComputeBlockZeroOut(uint32_t ID) const {
  const auto& Block = Blocks[ID];
  SlotMask Out = (Block.ZeroIn & Block.ZeroKeep) | Block.ZeroGen;
  if (const uint64_t Pinned = Block.Op->PinnedFPRSlots; Pinned != 0) {
    // Rewritten pinned blocks hold their upper-half writes in physical FPRs rather than
    // StoreContext ops, so conservatively invalidate pinned slots in ZeroOut.
    Out &= ~DecodePinnedMask(Pinned);
  }
  return Out;
}

SlotMask AVXHighPromotion::ComputeZeroAtRegionEntry(uint32_t Header, const fextl::vector<TailSplitCandidate>* TailSplits) const {
  if (Blocks[Header].Op->EntryPoint || IR->GetHeader()->Blocks == IREmit->WrapNode(Blocks[Header].Node)) {
    return 0;
  }

  SlotMask Zero = AllSlots;
  bool HasExternalPred = false;
  for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
    const auto& Block = Blocks[ID];
    if (!Block.Node) {
      continue;
    }
    const bool IsVirtualTailSplit = TailSplits && ID < TailSplits->size() && (*TailSplits)[ID].Valid();
    if (InLoop(ID) && !IsVirtualTailSplit) {
      continue;
    }
    bool TargetsHeader = false;
    for (const uint32_t Succ : SuccsOf(Block)) {
      if (Succ == Header) {
        TargetsHeader = true;
        break;
      }
    }
    if (!TargetsHeader) {
      continue;
    }
    HasExternalPred = true;
    if (InLoop(ID) && IsVirtualTailSplit) {
      // Conservative for cyclic barrier-suffix edges looping back into the same acyclic region.
      return 0;
    }
    Zero &= ComputeBlockZeroOut(ID);
    if (!Zero) {
      return 0;
    }
  }
  return HasExternalPred ? Zero : 0;
}

// An unrolled iteration can read the high halves written by the preceding
// copy of the body. Track each load at its definition, before any later
// overwrite of that slot. SSA values are local to a block and every vector
// definition overwrites its scratch bit on each visit.
SlotMask AVXHighPromotion::TraceZeroOut(const BlockInfo& Block, fextl::vector<uint8_t>& ZeroValues) {
  const size_t SSACount = IREmit->ViewIR().GetSSACount();
  if (ZeroValues.size() < SSACount) {
    ZeroValues.resize(SSACount, 0);
  }
  SlotMask Zero = Block.ZeroIn;
  auto Recs = RecordsOf(Block);
  for (auto [Node, Op] : IR->GetCode(Block.Node)) {
    while (!Recs.empty() && !Recs.front().Exists()) {
      Recs = Recs.subspan(1);
    }
    if (Recs.empty()) {
      break;
    }
    if (Node == Recs.front().Node) {
      const auto& Rec = Recs.front();
      const auto& Acc = Rec.Acc;
      if (Acc.Barrier) {
        Zero = 0;
      } else if (Acc.Read && Op->Size == OpSize::i128Bit) {
        ZeroValues[IR->GetID(Node).Value] = (Zero & Acc.Read) != 0;
      } else if (Acc.Write) {
        Zero = (Zero & ~Acc.Write) | Acc.Zero;
        if (Op->Size == OpSize::i128Bit && Op->Op != OP_CONTEXTCLEAR) {
          ForEachSlot(Acc.Write & ~Acc.Zero, [&](uint32_t Slot) {
            if (ZeroValues[IR->GetID(StoredValue(Rec, Slot)).Value]) {
              Zero |= 1U << Slot;
            }
          });
        }
      }
      Recs = Recs.subspan(1);
    } else if (Op->Size == OpSize::i128Bit && GetHasDest(Op->Op)) {
      const auto SameArgs = [&](uint8_t AIdx, uint8_t BIdx) -> bool {
        const auto A = Op->Args[AIdx];
        const auto B = Op->Args[BIdx];
        return !A.IsInvalid() && !A.IsImmediate() && !B.IsInvalid() && !B.IsImmediate() && A.ID() == B.ID();
      };
      const auto IsZeroVal = [&](uint8_t Idx) -> bool {
        const auto Arg = Op->Args[Idx];
        return !Arg.IsInvalid() && !Arg.IsImmediate() && ZeroValues[Arg.ID().Value];
      };
      const bool SelfZero = ((Op->Op == OP_VXOR || Op->Op == OP_VSUB || Op->Op == OP_VANDN || Op->Op == OP_VUQSUB || Op->Op == OP_VSQSUB ||
                              Op->Op == OP_VCMPGT || Op->Op == OP_VUCMPGT || Op->Op == OP_VUABD || Op->Op == OP_VUSAD8) &&
                             SameArgs(0, 1)) ||
                            (Op->Op == OP_VBCAX && IsZeroVal(0) && SameArgs(1, 2)) ||
                            (Op->Op == OP_VEXTR && ((Op->ElementSize == OpSize::i8Bit && Op->C<IROp_VExtr>()->Index >= 16 && IsZeroVal(0)) ||
                                                    (Op->C<IROp_VExtr>()->Index == 0 && IsZeroVal(1))));
      ZeroValues[IR->GetID(Node).Value] = IsZero(Op) || SelfZero || ProducesZero(Op->Op, IsZeroVal);
    }
  }
  return Zero;
}

void AVXHighPromotion::ComputeZeroIn(bool TraceStores) {
  fextl::vector<uint8_t> ZeroValues;
  // An incoming zero must originate at a clear or an explicit zero store.
  // Avoid tracing SSA at all for fragments that only manipulate dirty YMMs.
  bool HasZeroSource = false;
  fextl::vector<uint8_t> Pending(Blocks.size(), 0);
  for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
    if (!Blocks[ID].Node) {
      continue;
    }
    HasZeroSource |= Blocks[ID].ZeroGen != 0;
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      Pending[Succ] = 1;
    }
  }
  const OrderedNodeWrapper FirstBlockWrap = IR->GetHeader()->Blocks;
  for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
    if (!Blocks[ID].Node) {
      continue;
    }
    const bool IsRoot = Blocks[ID].Op->EntryPoint || !Pending[ID] || FirstBlockWrap == IREmit->WrapNode(Blocks[ID].Node);
    Blocks[ID].ZeroIn = IsRoot || !HasZeroSource ? 0 : AllSlots;
    Pending[ID] = 1;
  }

  // Greatest fixed point, so a loop doesn't lose what is true before and at the end of it.
  for (bool Changed = HasZeroSource; Changed;) {
    Changed = false;
    for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
      const auto& Block = Blocks[ID];
      if (!Block.Node || !Pending[ID]) {
        continue;
      }
      Pending[ID] = 0;
      // Before the first rewrite the records are intact. Only rescan blocks
      // that can turn an incoming zero into a new outgoing zero. A cycle
      // cannot establish a fact by itself: every incoming edge must agree.
      const bool Trace = TraceStores && Block.NumSuccs && !Block.Barrier && !Block.Op->NumPinnedFPRs && !Block.Op->PinnedFPRSlots &&
                         Block.NonZeroWrite && (Block.Read & Block.ZeroIn);
      const SlotMask Out = Trace ? TraceZeroOut(Block, ZeroValues) : ComputeBlockZeroOut(ID);
      for (const uint32_t Succ : SuccsOf(Block)) {
        if (Blocks[Succ].ZeroIn & ~Out) {
          Blocks[Succ].ZeroIn &= Out;
          Pending[Succ] = 1;
          Changed = true;
        }
      }
    }
  }
  ZeroInValid = true;
}

void AVXHighPromotion::RemoveRedundantZeroes() {
  for (uint32_t Round = 0; Round < 4; ++Round) {
    ComputeZeroIn(/*TraceStores=*/true);
    bool GainedNewZeroStore = false;

    for (const uint32_t ID : Layout) {
      SlotMask Zero = Blocks[ID].ZeroIn;
      auto BlockRecords = RecordsOf(Blocks[ID]);
      bool BlockNeedsRebuild = false;

      size_t RecIdx = 0;
      bool FoldingActive = false;
      Ref BlockZero {};
      uint32_t OpsSinceBlockZero = 0;
      constexpr uint32_t MaxBlockZeroReuseWindow = 16;
      auto OpIt = IR->at(Blocks[ID].Op->Begin);
      const auto OpEnd = IR->at(Blocks[ID].Op->Last);

      auto ProcessRecord = [&](Record& Rec) {
        if (!Rec.Exists()) {
          return;
        }
        const SlotMask OldZero = Rec.Acc.Zero;
        if (FoldingActive) {
          Rec.Acc = Decode(Rec.IROp);
        }
        const auto Acc = Rec.Acc;
        if (Acc.Barrier) {
          Zero = 0;
          BlockZero = nullptr;
          OpsSinceBlockZero = 0;
        } else if (Acc.Read & Zero) {
          IREmit->SetWriteCursorBefore(Rec.Node);
          if (!FoldingActive) {
            OpIt = IR->at(Rec.Node);
            ++OpIt;
            FoldingActive = true;
          }
          // Share a nearby still-live zero constant across consecutive zero-replaced loads
          // (e.g. consecutive YMM stores in a join block) without extending live range across
          // large blocks or folded-away producers.
          if (!BlockZero || BlockZero->GetUses() == 0 || OpsSinceBlockZero > MaxBlockZeroReuseWindow) {
            if (BlockZero && BlockZero->GetUses() == 0) {
              MaybeUnused.push_back(BlockZero);
            }
            BlockZero = EmitZero();
            OpsSinceBlockZero = 0;
          }
          ReplaceLoad(Rec, BlockZero);
        } else if (Acc.Write) {
          // Do not narrow partially-redundant ContextClear ops before RemoveDeadStores(): keeping
          // a full ContextClear intact lets DSE delete an earlier ContextClear completely (8 stores
          // total instead of keeping the earlier 8-store clear plus extra narrowed stores).
          if (DropWrites(Rec, Acc.Zero & Zero, /*AllowNarrowContextClear=*/false, /*AvoidGprZeroSlots=*/AllSlots)) {
            BlockNeedsRebuild = true;
          }
          if (Acc.Zero & ~OldZero) {
            GainedNewZeroStore = true;
          }
          Zero = (Zero & ~Acc.Write) | Acc.Zero;
        }
      };

      while (RecIdx < BlockRecords.size()) {
        if (!FoldingActive) {
          ProcessRecord(BlockRecords[RecIdx++]);
          continue;
        }

        while (OpIt != OpEnd) {
          auto NextIt = OpIt;
          ++NextIt;
          auto [OpNode, IROp] = OpIt();

          while (RecIdx < BlockRecords.size() && !BlockRecords[RecIdx].Exists()) {
            ++RecIdx;
          }
          if (RecIdx < BlockRecords.size() && BlockRecords[RecIdx].Node == OpNode) {
            ProcessRecord(BlockRecords[RecIdx++]);
            OpIt = NextIt;
            continue;
          }

          TryFoldZeroVectorOp(OpNode, IROp);
          if (BlockZero) {
            ++OpsSinceBlockZero;
          }
          OpIt = NextIt;
        }
        break;
      }

      if (FoldingActive) {
        while (OpIt != OpEnd) {
          auto NextIt = OpIt;
          ++NextIt;
          auto [OpNode, IROp] = OpIt();
          TryFoldZeroVectorOp(OpNode, IROp);
          OpIt = NextIt;
        }
      }

      if (BlockNeedsRebuild) {
        RebuildBlockRecords(ID);
      }
    }

    RemoveUnusedValues();
    if (!GainedNewZeroStore) {
      break;
    }
    SummarizeAll();
  }
}

// Slots: Only computes it for these upper halves, and leaves it as it is for the others.
void AVXHighPromotion::ComputeDeadIn(SlotMask Slots) {
  for (auto& Block : Blocks) {
    Block.DeadIn |= Slots;
  }

  const auto Update = [&](BlockInfo& Block) -> bool {
    // Everything is live when leaving the multiblock.
    SlotMask Out = Block.NumSuccs == 0 ? 0 : AllSlots;
    for (const uint32_t Succ : SuccsOf(Block)) {
      Out &= Blocks[Succ].DeadIn;
    }

    const SlotMask In = (((Out & Block.DeadKeep) | Block.DeadGen) & Slots) | (Block.DeadIn & ~Slots);
    const bool Changed = In != Block.DeadIn;
    Block.DeadOut = (Out & Slots) | (Block.DeadOut & ~Slots);
    Block.DeadIn = In;
    return Changed;
  };

  for (bool Changed = true; Changed;) {
    Changed = false;
    // The blocks that the pass created aren't in the layout, and have the highest IDs.
    for (uint32_t ID = Blocks.size(); ID-- > Layout.size();) {
      Changed |= Update(Blocks[ID]);
    }
    for (auto It = Layout.rbegin(); It != Layout.rend(); ++It) {
      Changed |= Update(Blocks[*It]);
    }
  }
}

void AVXHighPromotion::RemoveDeadStores() {
  ComputeDeadIn();

  SlotMask AnyRead = 0;
  for (const uint32_t ID : Layout) {
    AnyRead |= Blocks[ID].Read;
  }

  for (const uint32_t ID : Layout) {
    SlotMask Dead = Blocks[ID].DeadOut;
    bool BlockNeedsRebuild = false;
    const auto BlockRecords = RecordsOf(Blocks[ID]);
    for (auto It = BlockRecords.rbegin(); It != BlockRecords.rend(); ++It) {
      if (!It->Exists()) {
        continue;
      }

      const auto Acc = It->Acc;
      if (Acc.Barrier || Acc.CanFault) {
        Dead = 0;
      } else if (Acc.Write) {
        if (DropWrites(*It, Dead, /*AllowNarrowContextClear=*/true, AnyRead)) {
          BlockNeedsRebuild = true;
        }
        Dead |= Acc.Write;
      } else {
        Dead &= ~Acc.Read;
      }
    }
    if (BlockNeedsRebuild) {
      RebuildBlockRecords(ID);
    }
  }
}

// Finds the outermost loops made only of the given blocks. These are the strongly connected components of their graph, so this
// also handles loops with more than one entry.
void AVXHighPromotion::FindLoops(const fextl::vector<uint32_t>& Scope, fextl::vector<fextl::vector<uint32_t>>& Loops) {
  const uint32_t ScopeID = ++LastScope;
  for (const uint32_t ID : Scope) {
    Blocks[ID].Scope = ScopeID;
    Blocks[ID].Index = 0;
  }

  uint32_t NextIndex = 1;
  const auto Visit = [&](uint32_t ID) {
    Blocks[ID].Index = Blocks[ID].LowLink = NextIndex++;
    Blocks[ID].OnStack = true;
    SCCStack.push_back(ID);
    DFSStack.push_back({ID, 0});
  };

  for (const uint32_t Root : Scope) {
    if (Blocks[Root].Index != 0) {
      continue;
    }

    Visit(Root);
    while (!DFSStack.empty()) {
      const uint32_t ID = DFSStack.back().Block;
      auto& Block = Blocks[ID];

      if (DFSStack.back().NextSucc < Block.NumSuccs) {
        const uint32_t Succ = SuccTargets[Block.SuccBegin + DFSStack.back().NextSucc++];
        if (Blocks[Succ].Scope != ScopeID) {
          continue;
        }
        if (Blocks[Succ].Index == 0) {
          Visit(Succ);
        } else if (Blocks[Succ].OnStack) {
          Block.LowLink = std::min(Block.LowLink, Blocks[Succ].Index);
        }
        continue;
      }

      DFSStack.pop_back();
      if (!DFSStack.empty()) {
        auto& Parent = Blocks[DFSStack.back().Block];
        Parent.LowLink = std::min(Parent.LowLink, Block.LowLink);
      }

      if (Block.LowLink == Block.Index) {
        const auto First = std::find(SCCStack.rbegin(), SCCStack.rend(), ID).base() - 1;
        for (auto It = First; It != SCCStack.end(); ++It) {
          Blocks[*It].OnStack = false;
        }
        const auto Succs = SuccsOf(Block);
        const bool HasSelfEdge = std::find(Succs.begin(), Succs.end(), ID) != Succs.end();
        if (SCCStack.end() - First > 1 || HasSelfEdge) {
          Loops.emplace_back(First, SCCStack.end());
        }
        SCCStack.erase(First, SCCStack.end());
      }
    }
  }
}

// The most dynamic FPRs a region needs at the same time, not counting values that end up in a static or pinned register.
uint32_t AVXHighPromotion::MaxPressure(const fextl::vector<uint32_t>& Loop, SlotMask IgnoredSlots,
                                       const fextl::vector<TailSplitCandidate>* TailSplits) {
  // Every value dies in the block that made it, so this is all zero again after each block.
  LiveValues.resize(std::max<size_t>(LiveValues.size(), IREmit->ViewIR().GetSSACount()), 0);

  const auto NeedsRegister = [&](Ref Node) {
    const auto* IROp = IR->GetOp<IROp_Header>(Node);
    if (!GetHasDest(IROp->Op) || IROp->Op == OP_LOADREGISTER || IROp->Op == OP_INLINECONSTANT || IROp->Op == OP_INLINEENTRYPOINTOFFSET) {
      return false;
    }
    if (IROp->Op == OP_LOADCONTEXT) {
      const SlotMask Read = Decode(IROp).Read;
      if (Read && (Read & ~IgnoredSlots) == 0) {
        return false;
      }
    }
    return IREmit->WalkFindRegClass(Node) == RegClass::FPR;
  };

  uint32_t Max {};
  for (const uint32_t ID : Loop) {
    const auto& Block = Blocks[ID];
    const Ref SplitNode = (TailSplits && ID < TailSplits->size()) ? (*TailSplits)[ID].SplitNode : nullptr;
    uint32_t Live {};
    auto It = SplitNode ? IR->at(SplitNode) : IR->at(Block.Op->Last);
    const auto Begin = IR->at(Block.Op->Begin);
    if (SplitNode && It != Begin) {
      --It;
    }
    while (It != Begin) {
      auto [Node, IROp] = It();
      --It;

      const uint32_t NodeID = IR->GetID(Node).Value;
      if (LiveValues[NodeID]) {
        LiveValues[NodeID] = 0;
        --Live;
      }

      // The register allocator puts a stored value in its destination from the start.
      if (IROp->Op == OP_STOREREGISTER) {
        continue;
      }
      if (const SlotMask Write = Decode(IROp).Write; Write && (Write & ~IgnoredSlots) == 0) {
        continue;
      }

      const uint8_t NumArgs = IR::GetRAArgs(IROp->Op);
      for (uint8_t i = 0; i < NumArgs; ++i) {
        if (IROp->Args[i].IsInvalid()) {
          continue;
        }
        const uint32_t ArgID = IROp->Args[i].ID().Value;
        if (!LiveValues[ArgID] && NeedsRegister(IR->GetNode(IROp->Args[i]))) {
          LiveValues[ArgID] = 1;
          Max = std::max(Max, ++Live);
        }
      }
    }
  }
  return Max;
}

// Creates a block that isn't linked in to the list of blocks yet. Its predecessors and terminator are up to the caller.
uint32_t AVXHighPromotion::CreateBlock(const LoopPins& Pins) {
  auto Block = IREmit->CreateCodeNode();
  // The register allocator can't use the pinned registers here, but the context is what holds the guest state.
  Block.first->NumPinnedFPRs = Pins.Count;

  const uint32_t ID = Block.first->ID;
  LOGMAN_THROW_A_FMT(ID == Blocks.size(), "Block IDs must be dense");
  // Conservatively clear ZeroKeep/ZeroGen on synthesized entry/exit blocks so subsequent
  // ComputeZeroIn() runs never assume unknown context slots stay zero across them.
  Blocks.push_back({.Node = Block, .Op = Block.first, .ZeroKeep = 0, .ZeroGen = 0});

  IREmit->SetWriteCursor(IR->GetNode(Block.first->Begin));
  return ID;
}

// Edge is an index in to SuccsOf(Blocks[From]).
void AVXHighPromotion::RetargetEdge(uint32_t From, uint32_t Edge, uint32_t To) {
  auto* TermOp = IR->GetOp<IROp_Header>(Blocks[From].Terminator);
  if (TermOp->Op == OP_JUMP) {
    IREmit->SetJumpTarget(TermOp->CW<IROp_Jump>(), Blocks[To].Node);
  } else if (TermOp->Op == OP_CONDJUMP) {
    if (Edge == 0) {
      IREmit->SetFalseJumpTarget(TermOp->CW<IROp_CondJump>(), Blocks[To].Node);
    } else {
      IREmit->SetTrueJumpTarget(TermOp->CW<IROp_CondJump>(), Blocks[To].Node);
    }
  } else if (TermOp->Op == OP_SWITCHJUMP) {
    if (Edge == 0) {
      IREmit->ReplaceNodeArgument(Blocks[From].Terminator, IROp_SwitchJump::FallbackBlock_Index, Blocks[To].Node);
    } else {
      IREmit->SetSwitchJumpTarget(TermOp->CW<IROp_SwitchJump>(), static_cast<uint16_t>(Edge - 1), Blocks[To].Node);
    }
  }
  SuccTargets[Blocks[From].SuccBegin + Edge] = To;
}

// Routes every edge from outside of the region to Header through a new block that prepares the upper halves.
void AVXHighPromotion::AddLoopEntry(uint32_t Header, SlotMask Clear, const LoopPins& Pins, SlotMask ZeroAtEntry) {
  const uint32_t Entry = CreateBlock(Pins);
  const SlotMask EmitClear = static_cast<SlotMask>(Clear & ~ZeroAtEntry);

  EmitZeroStores(EmitClear);

  ZeroAtEntry &= Pins.Slots;

  // Keep context loads adjacent so the register allocator can merge consecutive slots in pairs.
  std::array<Ref, MaxPinnedFPRs> Values {};
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    if (!(ZeroAtEntry & (1U << Pins.Slot[Pin]))) {
      Values[Pin] = IREmit->_LoadContextFPR(OpSize::i128Bit, SlotOffset(Pins.Slot[Pin]));
    }
  }
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    if (Values[Pin]) {
      EmitStoreToPin(Pin, Values[Pin]);
    }
  }
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    if (ZeroAtEntry & (1U << Pins.Slot[Pin])) {
      EmitStoreToPin(Pin, EmitZero());
    }
  }
  auto Jump = IREmit->_Jump();
  IREmit->SetJumpTarget(Jump, Blocks[Header].Node);
  Blocks[Entry].Terminator = Jump;
  Blocks[Entry].SuccBegin = static_cast<uint32_t>(SuccTargets.size());
  SuccTargets.push_back(Header);
  Blocks[Entry].NumSuccs = 1;
  Blocks[Entry].HasFallthrough = true;
  Blocks[Entry].DeadKeep = static_cast<SlotMask>(~Pins.Slots);
  Blocks[Entry].DeadGen = EmitClear;
  Blocks[Entry].DeadIn = static_cast<SlotMask>((Blocks[Header].DeadIn & ~Pins.Slots) | EmitClear);
  Blocks[Entry].DeadOut = Blocks[Header].DeadIn;
  // Synthesized entry blocks only zero Clear slots and load/zero-init host pinned FPRs without
  // writing non-zero values to context memory, so all untouched slots preserve ZeroIn.
  Blocks[Entry].ZeroKeep = AllSlots;
  Blocks[Entry].ZeroGen = EmitClear;
  Blocks[Entry].HasContextClear = (EmitClear == AllSlots);
  Blocks[Entry].IsSynthesizedEntry = true;
  Blocks[Entry].EntryClear = EmitClear;
  Blocks[Entry].EntryHeader = Header;
  AnyPostPromotionDeadStoreCandidate |= (ZeroAtEntry != 0 || EmitClear != 0);

  auto* HeaderOp = Blocks[Header].Op;
  auto* EntryOp = Blocks[Entry].Op;
  const bool WasEntryPoint = HeaderOp->EntryPoint;

  // The new block takes the place of the header for everything outside of the loop. It also starts at a guest instruction, so
  // that an outer loop around it still gets its interrupt check.
  EntryOp->EntryPoint = WasEntryPoint;
  EntryOp->GuestEntryOffset = HeaderOp->GuestEntryOffset;
  EntryOp->StartsInstruction = HeaderOp->StartsInstruction || WasEntryPoint;
  HeaderOp->StartsInstruction = EntryOp->StartsInstruction;
  HeaderOp->EntryPoint = false;

  uint32_t JumpPred = NoBlock;
  for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
    auto& Block = Blocks[ID];
    if (!Block.Node || ID == Entry) {
      continue;
    }

    if (WasEntryPoint) {
      const auto* TermOp = IR->GetOp<IROp_Header>(Block.Terminator);
      if (TermOp->Op == OP_EXITFUNCTION && IR->GetNode(TermOp->C<IROp_ExitFunction>()->CallReturnBlock) == Blocks[Header].Node) {
        IREmit->ReplaceNodeArgument(Block.Terminator, IROp_ExitFunction::CallReturnBlock_Index, Blocks[Entry].Node);
      }
    }

    if (InLoop(ID)) {
      continue;
    }
    for (uint32_t Edge = 0; Edge < Block.NumSuccs; ++Edge) {
      if (SuccTargets[Block.SuccBegin + Edge] == Header) {
        if (IR->GetOp<IROp_Header>(Block.Terminator)->Op == OP_JUMP) {
          JumpPred = ID;
        }
        RetargetEdge(ID, Edge, Entry);
      }
    }
  }

  // Place the block right before the header, unless that would separate it from the part of the loop that falls through to it.
  const auto ListBegin = IR->GetListData();
  const auto Previous = Blocks[Header].Node->Header.Previous;
  const uint32_t PreviousID = Previous.IsInvalid() ? NoBlock : IR->GetOp<IROp_CodeBlock>(Previous)->ID;
  if (PreviousID == NoBlock || !InLoop(PreviousID) || !Blocks[PreviousID].HasFallthrough || SuccTargets[Blocks[PreviousID].SuccBegin] != Header) {
    Blocks[Header].Node->prepend(ListBegin, Blocks[Entry].Node);
    if (PreviousID == NoBlock) {
      IR->GetHeader()->Blocks = IREmit->WrapNode(Blocks[Entry].Node);
    }
  } else if (JumpPred != NoBlock) {
    IREmit->LinkCodeBlocks(Blocks[JumpPred].Node, Blocks[Entry].Node);
  } else {
    Ref Last = Blocks[Header].Node;
    while (!Last->Header.Next.IsInvalid()) {
      Last = IR->GetNode(Last->Header.Next);
    }
    IREmit->LinkCodeBlocks(Last, Blocks[Entry].Node);
  }
}

// Writes the pinned registers in DirtyForTarget(Target) back to the context on every edge out of Region where something can still read them.
template<typename DirtyForTargetFn>
void AVXHighPromotion::AddRegionExits(const fextl::vector<uint32_t>& Region, const LoopPins& Pins, uint64_t PinnedSlots,
                                      DirtyForTargetFn&& DirtyForTarget) {
  const auto EmitStores = [&](SlotMask Slots) {
    std::array<Ref, MaxPinnedFPRs> Values {};
    for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
      if (Slots & (1U << Pins.Slot[Pin])) {
        Values[Pin] = IREmit->_LoadRegister(PinnedFPRBase + Pin, RegClass::FPR, OpSize::i128Bit);
      }
    }
    for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
      if (Values[Pin]) {
        IREmit->_StoreContextFPR(OpSize::i128Bit, Values[Pin], SlotOffset(Pins.Slot[Pin]));
      }
    }
  };

  // Target and the block that leads to it.
  fextl::vector<std::pair<uint32_t, uint32_t>> Exits;

  const auto RewriteExitEdge = [&](uint32_t ID, uint32_t Edge, bool IsFallthrough) {
    const uint32_t Target = SuccTargets[Blocks[ID].SuccBegin + Edge];
    if (InLoop(Target)) {
      return;
    }

    const SlotMask Live = DirtyForTarget(Target) & ~Blocks[Target].DeadIn;
    if (!Live) {
      return;
    }

    auto Exit = std::find_if(Exits.begin(), Exits.end(), [&](const auto& Entry) { return Entry.first == Target; });
    if (Exit == Exits.end()) {
      const uint32_t NewBlock = CreateBlock(Pins);
      // The pinned registers remain authoritative until all exit stores finish, so keep PinnedFPRSlots set
      // here for state reconstruction if a signal or suspend arrives mid-spill.
      Blocks[NewBlock].Op->PinnedFPRSlots = PinnedSlots;
      EmitStores(Live);
      auto Jump = IREmit->_Jump();
      IREmit->SetJumpTarget(Jump, Blocks[Target].Node);
      Blocks[NewBlock].Terminator = Jump;
      Blocks[NewBlock].SuccBegin = static_cast<uint32_t>(SuccTargets.size());
      SuccTargets.push_back(Target);
      Blocks[NewBlock].NumSuccs = 1;
      Blocks[NewBlock].HasFallthrough = true;
      Blocks[NewBlock].DeadIn = Blocks[NewBlock].DeadOut = Blocks[Target].DeadIn;
      Blocks[NewBlock].ZeroKeep = static_cast<SlotMask>(AllSlots & ~Live);
      Blocks[NewBlock].ZeroGen = 0;
      Blocks[NewBlock].IsSynthesizedExit = true;
      Blocks[NewBlock].ExitSpillSlots = Live;

      Ref After = Blocks[ID].Node;
      if (!IsFallthrough) {
        while (!After->Header.Next.IsInvalid()) {
          After = IR->GetNode(After->Header.Next);
        }
      }
      IREmit->LinkCodeBlocks(After, Blocks[NewBlock].Node);

      Exits.emplace_back(Target, NewBlock);
      Exit = Exits.end() - 1;
    }
    RetargetEdge(ID, Edge, Exit->second);
  };

  // The fallthrough edges go first because a block there doesn't need an extra branch.
  for (const uint32_t ID : Region) {
    if (Blocks[ID].HasFallthrough && Blocks[ID].NumSuccs > 0) {
      RewriteExitEdge(ID, 0, true);
    }
  }
  for (const uint32_t ID : Region) {
    const uint32_t FirstNonFallthrough = Blocks[ID].HasFallthrough ? 1 : 0;
    const uint32_t NumSuccs = Blocks[ID].NumSuccs;
    for (uint32_t Edge = FirstNonFallthrough; Edge < NumSuccs; ++Edge) {
      RewriteExitEdge(ID, Edge, false);
    }
  }
}

void AVXHighPromotion::AddLoopExits(const fextl::vector<uint32_t>& Loop, const LoopPins& Pins, uint64_t PinnedSlots, SlotMask Dirty) {
  AddRegionExits(Loop, Pins, PinnedSlots, [Dirty](uint32_t) { return Dirty; });
}

void AVXHighPromotion::RewritePinnedRegion(const fextl::vector<uint32_t>& Region, const LoopPins& Pins, uint64_t PinnedSlots,
                                           SlotMask ExtraContextClearDrop, SlotMask AvoidGprZeroSlots, bool AllowNarrowContextClear) {
  std::array<uint8_t, NumSlots> PinOfSlot {};
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    PinOfSlot[Pins.Slot[Pin]] = Pin;
  }

  for (const uint32_t ID : Region) {
    auto& Block = Blocks[ID];
    Block.Op->NumPinnedFPRs = Pins.Count;
    Block.Op->PinnedFPRSlots = PinnedSlots;

    bool BlockNeedsRebuild = false;
    for (auto& Rec : RecordsOf(Block)) {
      if (!Rec.Exists()) {
        continue;
      }
      if (Rec.Acc.Read & Pins.Slots) {
        IREmit->SetWriteCursorBefore(Rec.Node);
        ReplaceLoad(Rec, IREmit->_LoadRegister(PinnedFPRBase + PinOfSlot[std::countr_zero(Rec.Acc.Read)], RegClass::FPR, OpSize::i128Bit));
      } else if (Rec.Acc.Write & Pins.Slots) {
        IREmit->SetWriteCursorBefore(Rec.Node);
        const bool HasVectorValue = Rec.IROp->Op != OP_CONTEXTCLEAR && Rec.IROp->Size == OpSize::i128Bit;
        ForEachSlot(Rec.Acc.Write & Pins.Slots,
                    [&](uint32_t Slot) { EmitStoreToPin(PinOfSlot[Slot], HasVectorValue ? StoredValue(Rec, Slot) : EmitZero()); });
        const SlotMask DropMask = static_cast<SlotMask>(Pins.Slots | (Rec.IROp->Op == OP_CONTEXTCLEAR ? ExtraContextClearDrop : SlotMask {}));
        if (DropWrites(Rec, DropMask, /*AllowNarrowContextClear=*/AllowNarrowContextClear || ExtraContextClearDrop != 0, AvoidGprZeroSlots)) {
          BlockNeedsRebuild = true;
        }
      }
    }
    if (BlockNeedsRebuild) {
      RebuildBlockRecords(ID);
    }
  }
}

bool AVXHighPromotion::AlignPinsToPromotedPred(uint32_t Header, LoopPins& Pins) const {
  if (Pins.Count <= 1) {
    return false;
  }

  uint64_t UniquePredSlots = 0;
  bool Ambiguous = false;
  auto InspectPred = [&](uint32_t PredID) {
    const uint64_t Slots = Blocks[PredID].Op->PinnedFPRSlots;
    if (Slots == 0) {
      return;
    }
    if (UniquePredSlots == 0) {
      UniquePredSlots = Slots;
    } else if (UniquePredSlots != Slots) {
      Ambiguous = true;
    }
  };

  auto InspectPredThroughExit = [&](uint32_t CandID) {
    if (Blocks[CandID].IsSynthesizedExit) {
      for (uint32_t P = 0; P < Blocks.size() && !Ambiguous; ++P) {
        if (!Blocks[P].Node || InLoop(P) || Blocks[P].IsSynthesizedExit) {
          continue;
        }
        for (const uint32_t PSucc : SuccsOf(Blocks[P])) {
          if (PSucc == CandID) {
            InspectPred(P);
            break;
          }
        }
      }
    } else {
      InspectPred(CandID);
    }
  };

  for (uint32_t ID = 0; ID < Blocks.size() && !Ambiguous; ++ID) {
    if (!Blocks[ID].Node || InLoop(ID)) {
      continue;
    }
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ != Header) {
        continue;
      }
      if (Blocks[ID].IsSynthesizedExit) {
        InspectPredThroughExit(ID);
      } else if (!Blocks[ID].IsSynthesizedEntry && Blocks[ID].Op->NumPinnedFPRs == 0 && Blocks[ID].Op->PinnedFPRSlots == 0 && !Blocks[ID].Barrier &&
                 Blocks[ID].Read == 0 && Blocks[ID].Write == 0 && !Blocks[ID].HasContextClear && Blocks[ID].NumSuccs == 1) {
        // Look 1 hop backward through an empty-AVX-high loop-setup bridge block (e.g. `mov ecx, N`).
        for (uint32_t P = 0; P < Blocks.size() && !Ambiguous; ++P) {
          if (!Blocks[P].Node || InLoop(P) || P == ID) {
            continue;
          }
          for (const uint32_t PSucc : SuccsOf(Blocks[P])) {
            if (PSucc == ID) {
              InspectPredThroughExit(P);
              break;
            }
          }
        }
      } else {
        InspectPred(ID);
      }
      break;
    }
  }

  if (Ambiguous || UniquePredSlots == 0) {
    return false;
  }

  std::array<uint8_t, MaxPinnedFPRs> PredOrder {};
  uint32_t PredCount = 0;
  for (uint64_t Enc = UniquePredSlots; Enc != 0 && PredCount < MaxPinnedFPRs; Enc >>= 8) {
    const uint32_t SlotEnc = static_cast<uint32_t>(Enc & 0xFFU);
    if (SlotEnc > 0 && SlotEnc <= NumSlots) {
      PredOrder[PredCount++] = static_cast<uint8_t>(SlotEnc - 1);
    }
  }

  if (PredCount == 0) {
    return false;
  }

  // Align to the longest prefix of PredOrder whose slots are all present in Pins.Slots.
  // This handles exact match, superset, prefix-subset, and partial-overlap handoffs.
  uint32_t MatchLen = 0;
  SlotMask PrefixMask {};
  while (MatchLen < PredCount && (Pins.Slots & (1U << PredOrder[MatchLen])) != 0) {
    PrefixMask |= static_cast<SlotMask>(1U << PredOrder[MatchLen]);
    ++MatchLen;
  }
  if (MatchLen == 0) {
    return false;
  }

  uint32_t Out = 0;
  for (uint32_t i = 0; i < MatchLen; ++i) {
    Pins.Slot[Out++] = PredOrder[i];
  }
  ForEachSlot(static_cast<SlotMask>(Pins.Slots & ~PrefixMask), [&](uint32_t Slot) { Pins.Slot[Out++] = static_cast<uint8_t>(Slot); });
  return true;
}

bool AVXHighPromotion::AlignPinsToPromotedSucc(const fextl::vector<uint32_t>& Region, LoopPins& Pins) const {
  if (Pins.Count <= 1) {
    return false;
  }

  uint64_t UniqueSuccSlots = 0;
  bool Ambiguous = false;
  for (const uint32_t ID : Region) {
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (InLoop(Succ) || !Blocks[Succ].Node) {
        continue;
      }
      const uint32_t Target = Blocks[Succ].IsSynthesizedEntry && Blocks[Succ].EntryHeader != NoBlock ? Blocks[Succ].EntryHeader : Succ;
      if (!Blocks[Target].Node) {
        continue;
      }
      const uint64_t Slots = Blocks[Target].Op->PinnedFPRSlots;
      if (Slots == 0) {
        continue;
      }
      if (UniqueSuccSlots == 0) {
        UniqueSuccSlots = Slots;
      } else if (UniqueSuccSlots != Slots) {
        Ambiguous = true;
        break;
      }
    }
    if (Ambiguous) {
      break;
    }
  }

  if (Ambiguous || UniqueSuccSlots == 0) {
    return false;
  }

  std::array<uint8_t, MaxPinnedFPRs> SuccOrder {};
  uint32_t SuccCount = 0;
  for (uint64_t Enc = UniqueSuccSlots; Enc != 0 && SuccCount < MaxPinnedFPRs; Enc >>= 8) {
    const uint32_t SlotEnc = static_cast<uint32_t>(Enc & 0xFFU);
    if (SlotEnc > 0 && SlotEnc <= NumSlots) {
      SuccOrder[SuccCount++] = static_cast<uint8_t>(SlotEnc - 1);
    }
  }

  uint32_t MatchLen = 0;
  SlotMask PrefixMask {};
  while (MatchLen < SuccCount && (Pins.Slots & (1U << SuccOrder[MatchLen])) != 0) {
    PrefixMask |= static_cast<SlotMask>(1U << SuccOrder[MatchLen]);
    ++MatchLen;
  }
  if (MatchLen == 0) {
    return false;
  }

  uint32_t Out = 0;
  for (uint32_t i = 0; i < MatchLen; ++i) {
    Pins.Slot[Out++] = SuccOrder[i];
  }
  ForEachSlot(static_cast<SlotMask>(Pins.Slots & ~PrefixMask), [&](uint32_t Slot) { Pins.Slot[Out++] = static_cast<uint8_t>(Slot); });
  return true;
}

void AVXHighPromotion::OrderPinsForUnpromotedSuccs(const fextl::vector<uint32_t>& Loop, const fextl::vector<uint8_t>& InAnyLoop,
                                                   LoopPins& Pins) const {
  if (Pins.Count <= 1) {
    return;
  }

  const uint32_t NumBlocks = Blocks.size();
  fextl::vector<uint8_t> Visited(NumBlocks, 0);
  fextl::vector<uint32_t> LoopSeeds;

  // Walk up to 2 unpromoted acyclic bridge hops from Loop exits to find downstream unpromoted loops.
  struct BridgeItem {
    uint32_t ID;
    uint8_t Depth;
  };
  fextl::vector<BridgeItem> BridgeWork;
  for (const uint32_t ID : Loop) {
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ >= NumBlocks || InLoop(Succ) || Visited[Succ] || !Blocks[Succ].Node) {
        continue;
      }
      Visited[Succ] = 1;
      BridgeWork.push_back({Succ, 0});
    }
  }

  for (size_t i = 0; i < BridgeWork.size() && BridgeWork.size() <= 16; ++i) {
    const auto [ID, Depth] = BridgeWork[i];
    const auto& Block = Blocks[ID];
    if (Block.Barrier || Block.Op->NumPinnedFPRs != 0 || Block.Op->PinnedFPRSlots != 0) {
      continue;
    }
    if (ID < InAnyLoop.size() && InAnyLoop[ID]) {
      LoopSeeds.push_back(ID);
      continue;
    }
    if (Depth < 2) {
      for (const uint32_t Succ : SuccsOf(Block)) {
        if (Succ < NumBlocks && !InLoop(Succ) && !Visited[Succ] && Blocks[Succ].Node) {
          Visited[Succ] = 1;
          BridgeWork.push_back({Succ, static_cast<uint8_t>(Depth + 1)});
        }
      }
    }
  }

  if (LoopSeeds.empty()) {
    return;
  }

  SlotMask UniqueOverlap = 0;
  bool Ambiguous = false;
  fextl::vector<uint8_t> LoopSeen(NumBlocks, 0);
  fextl::vector<uint32_t> Queue;
  for (const uint32_t Seed : LoopSeeds) {
    if (LoopSeen[Seed]) {
      continue;
    }
    Queue.clear();
    Queue.push_back(Seed);
    LoopSeen[Seed] = 1;
    SlotMask DownstreamDirect = 0;
    for (size_t i = 0; i < Queue.size() && Queue.size() <= 32; ++i) {
      const uint32_t B = Queue[i];
      DownstreamDirect |= Blocks[B].Direct;
      for (const uint32_t Succ : SuccsOf(Blocks[B])) {
        if (Succ < InAnyLoop.size() && InAnyLoop[Succ] && !InLoop(Succ) && !LoopSeen[Succ] && Blocks[Succ].Node && !Blocks[Succ].Barrier &&
            Blocks[Succ].Op->NumPinnedFPRs == 0 && Blocks[Succ].Op->PinnedFPRSlots == 0) {
          LoopSeen[Succ] = 1;
          Queue.push_back(Succ);
        }
      }
    }

    const SlotMask Overlap = static_cast<SlotMask>(Pins.Slots & DownstreamDirect);
    if (Overlap == 0) {
      continue;
    }
    if (UniqueOverlap == 0) {
      UniqueOverlap = Overlap;
    } else if (UniqueOverlap != Overlap) {
      Ambiguous = true;
      break;
    }
  }

  if (Ambiguous || UniqueOverlap == 0 || UniqueOverlap == Pins.Slots) {
    return;
  }

  uint32_t Out = 0;
  ForEachSlot(UniqueOverlap, [&](uint32_t Slot) { Pins.Slot[Out++] = static_cast<uint8_t>(Slot); });
  ForEachSlot(static_cast<SlotMask>(Pins.Slots & ~UniqueOverlap), [&](uint32_t Slot) { Pins.Slot[Out++] = static_cast<uint8_t>(Slot); });
}

fextl::vector<uint32_t> AVXHighPromotion::PromoteLoop(const fextl::vector<uint32_t>& Loop, const fextl::vector<uint8_t>& InAnyLoop) {
  SlotMask Write {}, NonZeroWrite {}, Direct {};
  bool HasContextClear = false;
  for (const uint32_t ID : Loop) {
    if (Blocks[ID].Op->NumPinnedFPRs != 0 || Blocks[ID].Op->PinnedFPRSlots != 0) {
      return {};
    }
    Write |= Blocks[ID].Write;
    NonZeroWrite |= Blocks[ID].NonZeroWrite;
    Direct |= Blocks[ID].Direct;
    HasContextClear |= Blocks[ID].HasContextClear;
  }

  if (!Direct && !HasContextClear) {
    return {};
  }

  ++LastLoop;
  for (const uint32_t ID : Loop) {
    Blocks[ID].Loop = LastLoop;
  }

  // Where the loop can be entered.
  fextl::vector<uint32_t> Headers;
  SlotMask DeadAtEntry = AllSlots;
  {
    fextl::vector<uint8_t> IsHeader(Blocks.size(), 0);
    for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
      if (!Blocks[ID].Node || InLoop(ID)) {
        continue;
      }
      for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
        if (InLoop(Succ)) {
          IsHeader[Succ] = 1;
        }
      }
    }
    const OrderedNodeWrapper FirstBlockWrap = IR->GetHeader()->Blocks;
    for (const uint32_t ID : Loop) {
      if (IsHeader[ID] || Blocks[ID].Op->EntryPoint || FirstBlockWrap == IREmit->WrapNode(Blocks[ID].Node)) {
        Headers.push_back(ID);
        DeadAtEntry &= Blocks[ID].DeadIn;
      }
    }
  }

  if (Headers.empty()) {
    return {};
  }

  // Compute slots proven zero across all external predecessors of each header before mutating IR.
  if (!ZeroInValid) {
    ComputeZeroIn();
  }
  fextl::vector<SlotMask> HeaderZeroAtEntry;
  HeaderZeroAtEntry.reserve(Headers.size());
  SlotMask ZeroAtAllEntries = AllSlots;
  for (const uint32_t Header : Headers) {
    const SlotMask ZeroAtHeader = ComputeZeroAtRegionEntry(Header);
    HeaderZeroAtEntry.push_back(ZeroAtHeader);
    ZeroAtAllEntries &= ZeroAtHeader;
  }

  // Upper halves which only ever become zero via direct accesses, and whose previous value nothing
  // in or after the loop needs (or which are already proven zero on all external entries). Fold
  // zero-consuming vector ops in blocks where a load became zero so cascaded upper-half chains
  // collapse before candidate selection.
  SlotMask DirectClear {};
  for (uint32_t Round = 0; Round < 2; ++Round) {
    const SlotMask RoundClear = static_cast<SlotMask>(Direct & Write & ~NonZeroWrite & (DeadAtEntry | ZeroAtAllEntries));
    if (!RoundClear) {
      break;
    }
    DirectClear |= RoundClear;
    bool AnyFolded = false;
    for (const uint32_t ID : Loop) {
      bool FoldInBlock = false;
      for (auto& Rec : RecordsOf(Blocks[ID])) {
        if (!Rec.Exists()) {
          continue;
        }
        if (Rec.Acc.Read & RoundClear) {
          IREmit->SetWriteCursorBefore(Rec.Node);
          ReplaceLoad(Rec, EmitZero());
          FoldInBlock = true;
        } else if (Rec.Acc.Write && Rec.IROp->Op != OP_CONTEXTCLEAR) {
          DropWrites(Rec, RoundClear);
        }
      }
      if (FoldInBlock) {
        AnyFolded = true;
        auto OpIt = IR->at(Blocks[ID].Op->Begin);
        const auto OpEnd = IR->at(Blocks[ID].Op->Last);
        while (OpIt != OpEnd) {
          auto NextIt = OpIt;
          ++NextIt;
          auto [OpNode, IROp] = OpIt();
          TryFoldZeroVectorOp(OpNode, IROp);
          OpIt = NextIt;
        }
        for (auto& Rec : RecordsOf(Blocks[ID])) {
          if (Rec.Exists()) {
            Rec.Acc = Decode(Rec.IROp);
          }
        }
      }
      Summarize(Blocks[ID]);
    }
    RemoveUnusedValues();
    if (!AnyFolded) {
      break;
    }
    Write = 0;
    NonZeroWrite = 0;
    Direct = 0;
    for (const uint32_t ID : Loop) {
      Write |= Blocks[ID].Write;
      NonZeroWrite |= Blocks[ID].NonZeroWrite;
      Direct |= Blocks[ID].Direct;
    }
  }

  // Detect whether this loop is a bounded unrolled epilogue following an earlier loop with the
  // same guest header offset (e.g. LoopUnrollPass Unrolled -> Epilogue). Matching the predecessor
  // loop's pinned set unlocks zero-spill/zero-reload direct handoffs, while pruning write-only
  // candidates not pinned in the predecessor avoids wasting entry load + exit spill on <= K-1 iters.
  bool IsUnrolledEpilogue = false;
  SlotMask PredLoopPinnedMask {};
  if (Headers.size() == 1 && Blocks[Headers[0]].Op->GuestEntryOffset != 0) {
    const uint32_t Header = Headers[0];
    const uint32_t HeaderOff = Blocks[Header].Op->GuestEntryOffset;
    auto CheckPredLoop = [&](uint32_t PredID) {
      if (PredID < InAnyLoop.size() && InAnyLoop[PredID] && Blocks[PredID].Op->GuestEntryOffset == HeaderOff) {
        IsUnrolledEpilogue = true;
        if (Blocks[PredID].Op->PinnedFPRSlots != 0) {
          PredLoopPinnedMask = DecodePinnedMask(Blocks[PredID].Op->PinnedFPRSlots);
        }
      }
    };
    for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
      if (!Blocks[ID].Node || InLoop(ID)) {
        continue;
      }
      for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
        if (Succ == Header) {
          if (Blocks[ID].IsSynthesizedExit) {
            for (uint32_t P = 0; P < Blocks.size(); ++P) {
              if (!Blocks[P].Node || InLoop(P) || Blocks[P].IsSynthesizedExit) {
                continue;
              }
              for (const uint32_t PSucc : SuccsOf(Blocks[P])) {
                if (PSucc == ID) {
                  CheckPredLoop(P);
                  break;
                }
              }
            }
          } else {
            CheckPredLoop(ID);
          }
          break;
        }
      }
    }
  }

  // Pick what gets a register.
  const SlotMask CandidateMask = Direct & ~DirectClear;
  struct Candidate {
    uint32_t Weight;
    uint8_t Slot;
  };
  std::array<Candidate, NumSlots> Candidates {};
  uint32_t NumCandidates {};
  SlotMask EffectiveCandidateMask {};
  ForEachSlot(CandidateMask, [&](uint32_t Slot) {
    // A value that goes around the loop matters most, it makes each iteration wait for a store and load of the previous one.
    // Prioritize read-only upper halves over write-only ones because loads lie on the critical dependency path.
    const SlotMask Bit = 1U << Slot;
    bool Reads {}, Writes {};
    uint32_t Weight {};
    for (const uint32_t ID : Loop) {
      const auto& Block = Blocks[ID];
      Reads |= (Block.Read & Bit) != 0;
      Writes |= (Block.NonZeroWrite & Bit) != 0;
      Weight += ((Block.Read & Bit) ? 3 : 0) + ((Block.NonZeroWrite & Bit) ? 2 : (Block.Write & Bit) ? 1 : 0);
    }
    if (IsUnrolledEpilogue && !Reads && Writes && !(PredLoopPinnedMask & Bit)) {
      return;
    }
    EffectiveCandidateMask |= Bit;
    Candidates[NumCandidates++] = {Weight * (Reads && Writes ? 2 : 1), static_cast<uint8_t>(Slot)};
  });

  std::stable_sort(Candidates.begin(), Candidates.begin() + NumCandidates, [](const auto& A, const auto& B) { return A.Weight > B.Weight; });

  const auto FitsWithoutSpill = [&](SlotMask SelectedMask, uint32_t SelectedCount) -> bool {
    if (SelectedCount == 0) {
      return true;
    }
    if (SelectedCount > MaxPinnedFPRs) {
      return false;
    }
    // One register of slack, since the pressure doesn't account for the copies the allocator inserts.
    const uint32_t Reserved = std::max(MaxPressure(Loop, SelectedMask) + 1, MinUnpinnedFPRs);
    return Reserved + SelectedCount <= MinDynamicFPRs;
  };

  // One register of slack, since the pressure doesn't account for the copies the allocator inserts.
  const uint32_t Reserved = std::max(NumCandidates ? MaxPressure(Loop, EffectiveCandidateMask) + 1 : 0, MinUnpinnedFPRs);
  const uint32_t Budget = std::min<uint32_t>(Reserved < MinDynamicFPRs ? MinDynamicFPRs - Reserved : 0, MaxPinnedFPRs);

  fextl::vector<uint32_t> Inner;
  LoopPins Pins {};
  if (IsUnrolledEpilogue && PredLoopPinnedMask != 0 && (PredLoopPinnedMask & EffectiveCandidateMask) == PredLoopPinnedMask) {
    const uint32_t PredCount = static_cast<uint32_t>(std::popcount(PredLoopPinnedMask));
    if (PredCount <= MaxPinnedFPRs && FitsWithoutSpill(PredLoopPinnedMask, PredCount)) {
      ForEachSlot(PredLoopPinnedMask, [&](uint32_t Slot) { Pins.Slot[Pins.Count++] = static_cast<uint8_t>(Slot); });
      Pins.Slots = PredLoopPinnedMask;
    }
  }
  if (Pins.Count != 0) {
    // Matched the predecessor unrolled loop's exact pinned set for direct handoff.
  } else if (NumCandidates <= Budget) {
    Pins.Count = NumCandidates;
    for (uint32_t i = 0; i < Pins.Count; ++i) {
      Pins.Slot[i] = Candidates[i].Slot;
      Pins.Slots |= 1U << Candidates[i].Slot;
    }
  } else {
    // Check whether removing the headers exposes inner loops that still have direct upper-half accesses.
    for (const uint32_t ID : Loop) {
      if (std::find(Headers.begin(), Headers.end(), ID) == Headers.end()) {
        Inner.push_back(ID);
      }
    }
    fextl::vector<fextl::vector<uint32_t>> InnerLoops;
    FindLoops(Inner, InnerLoops);
    SlotMask InnerDirectMask {};
    for (const auto& InnerLoop : InnerLoops) {
      for (const uint32_t ID : InnerLoop) {
        InnerDirectMask |= Blocks[ID].Direct;
      }
    }
    InnerDirectMask &= EffectiveCandidateMask;

    if (InnerDirectMask != 0) {
      // Nested loop: if every inner-loop direct slot fits spill-free across the whole outer loop,
      // pin all inner slots first and greedily fill any remaining spill-free budget with the
      // highest-weight outer-only candidates. Otherwise leave the outer loop unpinned and recurse
      // into the inner loops so they receive the full register budget.
      const uint32_t InnerCount = static_cast<uint32_t>(std::popcount(InnerDirectMask));
      if (InnerCount <= MaxPinnedFPRs && FitsWithoutSpill(InnerDirectMask, InnerCount)) {
        SlotMask SelectedMask = InnerDirectMask;
        uint32_t SelectedCount = InnerCount;
        for (uint32_t i = 0; i < NumCandidates && SelectedCount < MaxPinnedFPRs; ++i) {
          const SlotMask Bit = 1U << Candidates[i].Slot;
          if (SelectedMask & Bit) {
            continue;
          }
          if (FitsWithoutSpill(SelectedMask | Bit, SelectedCount + 1)) {
            SelectedMask |= Bit;
            ++SelectedCount;
          }
        }
        ForEachSlot(SelectedMask, [&](uint32_t Slot) { Pins.Slot[Pins.Count++] = static_cast<uint8_t>(Slot); });
        Pins.Slots = SelectedMask;
        Inner.clear();
      }
    } else {
      Inner.clear();
      // Verify unpinned avx_high accesses against live vector pressure so partial pinning never
      // induces FPR stack spills.
      uint32_t SelectedCount = std::min(NumCandidates, Budget);
      while (SelectedCount > 0) {
        SlotMask SelectedMask {};
        for (uint32_t i = 0; i < SelectedCount; ++i) {
          SelectedMask |= 1U << Candidates[i].Slot;
        }
        if (FitsWithoutSpill(SelectedMask, SelectedCount)) {
          for (uint32_t i = 0; i < SelectedCount; ++i) {
            Pins.Slot[i] = Candidates[i].Slot;
          }
          Pins.Count = SelectedCount;
          Pins.Slots = SelectedMask;
          break;
        }
        --SelectedCount;
      }
    }
  }

  if (Pins.Count) {
    // Neighbours can be loaded and stored as pairs, unless aligning to a promoted predecessor
    // (or placing slots shared with a downstream unpromoted loop first) unlocks a prefix-matching
    // handoff without spilling/reloading shared pins.
    std::sort(Pins.Slot.begin(), Pins.Slot.begin() + Pins.Count);
    bool AlignedToPred = false;
    if (Headers.size() == 1) {
      AlignedToPred = AlignPinsToPromotedPred(Headers[0], Pins);
    }
    if (!AlignedToPred) {
      OrderPinsForUnpromotedSuccs(Loop, InAnyLoop, Pins);
    }
  }

  SlotMask Clear = DirectClear;
  SlotMask AnyRead {};
  bool HoistContextClear = false;
  bool AllowNarrowContextClear = false;
  if (HasContextClear || Pins.Count) {
    for (const uint32_t ID : Layout) {
      AnyRead |= Blocks[ID].Read;
    }
  }
  if (HasContextClear && Headers.size() == 1 && Inner.empty()) {
    // Hoist loop-invariant ContextClear slots (written only to zero and dead or already zero on
    // loop entry) once into the entry block whenever dropping Clear | Pins.Slots eliminates or
    // strictly narrows an in-loop ContextClear (e.g. inlined leaf AVX2 helpers ending in vzeroupper).
    const SlotMask ClearOnly = static_cast<SlotMask>(Write & ~NonZeroWrite & (DeadAtEntry | HeaderZeroAtEntry[0]));
    if (ClearOnly | Pins.Slots) {
      SlotMask WorthHoisting {};
      for (const uint32_t ID : Loop) {
        if (!Blocks[ID].HasContextClear) {
          continue;
        }
        for (const auto& Rec : RecordsOf(Blocks[ID])) {
          if (!Rec.Exists() || Rec.IROp->Op != OP_CONTEXTCLEAR) {
            continue;
          }
          const SlotMask Drop = static_cast<SlotMask>(Rec.Acc.Write & (ClearOnly | Pins.Slots));
          if (!Drop) {
            continue;
          }
          const SlotMask Remaining = static_cast<SlotMask>(Rec.Acc.Write & ~Drop);
          const uint32_t OrigSlots = static_cast<uint32_t>(std::popcount(Rec.Acc.Write));
          const uint32_t OrigCost = (OrigSlots + 1U) / 2U + 1U;
          const bool NeedsVecZero = Remaining != 0 && (((Remaining & (Remaining >> 1)) != 0) || ((Remaining & AnyRead) != 0));
          const bool PressureOK = !NeedsVecZero || Pins.Count == 0 || (MaxPressure(Loop, Pins.Slots) + 2 + Pins.Count <= MinDynamicFPRs);
          if (PressureOK && (!Remaining || ZeroStoresInsnCost(Remaining, AnyRead) + 1U < OrigCost)) {
            WorthHoisting |= static_cast<SlotMask>(Rec.Acc.Write & ClearOnly);
            AllowNarrowContextClear = true;
          }
        }
      }
      if (WorthHoisting) {
        Clear |= WorthHoisting;
        HoistContextClear = true;
      }
    }
  }

  if (!Clear && !Pins.Count) {
    return Inner;
  }

  uint64_t PinnedSlots {};
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    PinnedSlots |= static_cast<uint64_t>(Pins.Slot[Pin] + 1) << (Pin * 8);
  }

  if (Pins.Count) {
    RewritePinnedRegion(Loop, Pins, PinnedSlots, HoistContextClear ? Clear : SlotMask {}, AnyRead, AllowNarrowContextClear);
    const SlotMask Dirty = static_cast<SlotMask>(Write & Pins.Slots);
    for (const uint32_t Header : Headers) {
      Blocks[Header].RegionDirtySlots = Dirty;
    }
  }

  if (HoistContextClear) {
    for (const uint32_t ID : Loop) {
      if (!Blocks[ID].HasContextClear) {
        continue;
      }
      bool BlockNeedsRebuild = false;
      for (auto& Rec : RecordsOf(Blocks[ID])) {
        if (!Rec.Exists() || Rec.IROp->Op != OP_CONTEXTCLEAR) {
          continue;
        }
        if (DropWrites(Rec, Clear, /*AllowNarrowContextClear=*/true, AnyRead)) {
          BlockNeedsRebuild = true;
        }
      }
      if (BlockNeedsRebuild) {
        RebuildBlockRecords(ID);
      }
    }
  }

  SlotMask NeededZeroes {};
  for (size_t i = 0; i < Headers.size(); ++i) {
    NeededZeroes |= Clear & HeaderZeroAtEntry[i];
    if (Pins.Count || (Clear & ~HeaderZeroAtEntry[i])) {
      AddLoopEntry(Headers[i], Clear, Pins, HeaderZeroAtEntry[i]);
    }
  }
  if (Pins.Count) {
    AddLoopExits(Loop, Pins, PinnedSlots, Write & Pins.Slots);
  }

  RemoveUnusedValues();
  for (const uint32_t ID : Loop) {
    Summarize(Blocks[ID]);
  }
  if (NeededZeroes) {
    // The loop doesn't clear these anymore, because the context already has their zeroes on the way in. That makes them live there,
    // so a region that gets pinned before the loop has to write them back.
    ComputeDeadIn(NeededZeroes);
  }
  ZeroInValid = false;
  return Inner;
}

AVXHighPromotion::TailSplitCandidate AVXHighPromotion::FindTailSplit(uint32_t ID) {
  const auto& Block = Blocks[ID];
  if (!Block.Node || !Block.Direct || Block.NumRecords == 0) {
    return {};
  }

  struct BlockOp {
    Ref Node;
    const IROp_Header* IROp;
  };
  fextl::vector<BlockOp> Ops;

  const size_t SSACount = IREmit->ViewIR().GetSSACount();
  if (NodePosInBlock.size() < SSACount) {
    NodePosInBlock.resize(SSACount, NoBlock);
  }

  auto It = IR->at(Block.Op->Begin);
  const auto End = IR->at(Block.Op->Last);
  if (It == End) {
    return {};
  }
  ++It; // Skip OP_BEGINBLOCK.

  bool HasGuestOpcodes = false;
  for (; It != End; ++It) {
    auto [Node, IROp] = It();
    const uint32_t Idx = static_cast<uint32_t>(Ops.size());
    const uint32_t NodeID = IR->GetID(Node).Value;
    if (NodeID < NodePosInBlock.size()) {
      NodePosInBlock[NodeID] = Idx;
    }
    HasGuestOpcodes |= IROp->Op == OP_GUESTOPCODE;
    Ops.push_back({Node, IROp});
  }

  const auto ClearNodePos = [&]() {
    for (const auto& Op : Ops) {
      const uint32_t NodeID = IR->GetID(Op.Node).Value;
      if (NodeID < NodePosInBlock.size()) {
        NodePosInBlock[NodeID] = NoBlock;
      }
    }
  };

  if (Ops.size() < 2) {
    ClearNodePos();
    return {};
  }

  // Find the first barrier or ContextClear record, and the span of direct avx_high accesses before it.
  uint32_t StopIdx = NoBlock;
  uint32_t FirstDirectIdx = NoBlock;
  uint32_t LastDirectIdx = NoBlock;
  for (const auto& Rec : RecordsOf(Block)) {
    if (!Rec.Exists()) {
      continue;
    }
    const uint32_t NodeID = IR->GetID(Rec.Node).Value;
    const uint32_t Pos = NodeID < NodePosInBlock.size() ? NodePosInBlock[NodeID] : NoBlock;
    if (Pos == NoBlock) {
      continue;
    }
    if (Rec.Acc.Barrier || Rec.IROp->Op == OP_CONTEXTCLEAR) {
      StopIdx = Pos;
      break;
    }
    if (Rec.Acc.Read || Rec.Acc.Write) {
      if (FirstDirectIdx == NoBlock) {
        FirstDirectIdx = Pos;
      }
      LastDirectIdx = Pos;
    }
  }

  if (StopIdx == NoBlock && Block.NumSuccs == 0) {
    StopIdx = static_cast<uint32_t>(Ops.size() - 1);
  }
  if (StopIdx == NoBlock || FirstDirectIdx == NoBlock || FirstDirectIdx >= StopIdx) {
    ClearNodePos();
    return {};
  }

  // Compute last-use index inside this block for every SSA value defined in Ops.
  // Only OP_IRHEADER and OP_INLINECONSTANT are valid cross-block SSA values (see IRValidation).
  fextl::vector<uint32_t> LastUse(Ops.size(), 0);
  for (uint32_t i = 0; i < Ops.size(); ++i) {
    LastUse[i] = i;
    const auto* IROp = Ops[i].IROp;
    const uint8_t NumArgs = IR::GetArgs(IROp->Op);
    for (uint8_t a = 0; a < NumArgs; ++a) {
      const OrderedNodeWrapper Arg = IROp->Args[a];
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        continue;
      }
      const uint32_t ArgID = Arg.ID().Value;
      if (ArgID >= NodePosInBlock.size()) {
        continue;
      }
      const uint32_t DefPos = NodePosInBlock[ArgID];
      if (DefPos == NoBlock) {
        continue;
      }
      const IROps DefOp = Ops[DefPos].IROp->Op;
      if (DefOp == OP_INLINECONSTANT || DefOp == OP_IRHEADER) {
        continue;
      }
      LastUse[DefPos] = std::max(LastUse[DefPos], i);
    }
  }

  // Scan candidate cut points Cut in (FirstDirectIdx, StopIdx].
  // A cut is SSA-clean iff no SSA node defined before Cut is used at or after Cut.
  uint32_t MaxLastUse = 0;
  for (uint32_t i = 0; i <= FirstDirectIdx; ++i) {
    MaxLastUse = std::max(MaxLastUse, LastUse[i]);
  }

  uint32_t BestCut = NoBlock;
  for (uint32_t Cut = FirstDirectIdx + 1; Cut <= StopIdx; ++Cut) {
    const bool SSAClean = MaxLastUse < Cut;
    const bool TrailingGuestOp = Ops[Cut - 1].IROp->Op == OP_GUESTOPCODE;
    const IROps CutOp = Ops[Cut].IROp->Op;
    const bool BoundaryOK = !HasGuestOpcodes || CutOp == OP_GUESTOPCODE || Cut == StopIdx ||
                            ((CutOp == OP_INLINEENTRYPOINTOFFSET || CutOp == OP_CONSTANT) && Cut + 1 == StopIdx);
    if (SSAClean && !TrailingGuestOp && BoundaryOK) {
      BestCut = Cut;
      if (Cut > LastDirectIdx) {
        // Earliest clean cut after all pre-barrier direct accesses minimizes prefix pressure and pinned range.
        break;
      }
    }
    MaxLastUse = std::max(MaxLastUse, LastUse[Cut]);
  }

  if (BestCut == NoBlock) {
    ClearNodePos();
    return {};
  }

  const IROp_GuestOpcode* LastGuestOp = nullptr;
  for (uint32_t i = 0; i < BestCut; ++i) {
    if (Ops[i].IROp->Op == OP_GUESTOPCODE) {
      LastGuestOp = Ops[i].IROp->C<IROp_GuestOpcode>();
    }
  }

  TailSplitCandidate Cand {};
  Cand.SplitNode = Ops[BestCut].Node;
  Cand.CopyGuestOpcode = (Ops[BestCut].IROp->Op == OP_GUESTOPCODE) ? nullptr : LastGuestOp;

  const auto BlockRecs = RecordsOf(Block);
  uint32_t PrefixRecCount = 0;
  for (const auto& Rec : BlockRecs) {
    if (!Rec.Exists()) {
      ++PrefixRecCount;
      continue;
    }
    const uint32_t NodeID = IR->GetID(Rec.Node).Value;
    const uint32_t Pos = NodeID < NodePosInBlock.size() ? NodePosInBlock[NodeID] : NoBlock;
    if (Pos == NoBlock || Pos >= BestCut) {
      break;
    }
    ++PrefixRecCount;
    const auto& Acc = Rec.Acc;
    Cand.PrefixRead |= Acc.Read;
    Cand.PrefixWrite |= Acc.Write;
    Cand.PrefixNonZeroWrite |= Acc.Write & ~Acc.Zero;
    if (Rec.IROp->Op != OP_CONTEXTCLEAR) {
      Cand.PrefixDirect |= Acc.Read | Acc.Write;
    }
    ForEachSlot(Acc.Read, [&](uint32_t Slot) { ++Cand.PrefixOps[Slot]; });
    ForEachSlot(Acc.Write, [&](uint32_t Slot) { ++Cand.PrefixOps[Slot]; });
  }

  ClearNodePos();

  if (!Cand.PrefixDirect || PrefixRecCount == 0) {
    return {};
  }

  // Compute DeadIn at the entry of the virtual Suffix ([PrefixRecCount .. BlockRecs.size())).
  SlotMask SuffixDeadKeep = AllSlots;
  SlotMask SuffixDeadGen = 0;
  SlotMask Seen = 0;
  for (uint32_t i = PrefixRecCount; i < BlockRecs.size(); ++i) {
    const auto& Rec = BlockRecs[i];
    if (!Rec.Exists()) {
      continue;
    }
    const auto& Acc = Rec.Acc;
    if (Acc.Barrier || Acc.CanFault) {
      SuffixDeadKeep &= Seen;
      Seen = AllSlots;
      continue;
    }
    SuffixDeadGen |= Acc.Write & ~Seen;
    SuffixDeadKeep &= ~((Acc.Read | Acc.Write) & ~Seen);
    Seen |= Acc.Read | Acc.Write;
  }
  const SlotMask SuffixDeadOut = Block.NumSuccs == 0 ? 0 : Block.DeadOut;
  Cand.SuffixDeadIn = static_cast<SlotMask>((SuffixDeadOut & SuffixDeadKeep) | SuffixDeadGen);
  Cand.PrefixRecCount = PrefixRecCount;
  return Cand;
}

uint32_t AVXHighPromotion::MaterializeTailSplit(uint32_t ID, const TailSplitCandidate& Split) {
  auto SuffixBlock = IREmit->CreateCodeNode();
  SuffixBlock.first->NumPinnedFPRs = 0;
  SuffixBlock.first->PinnedFPRSlots = 0;
  SuffixBlock.first->EntryPoint = false;
  SuffixBlock.first->GuestEntryOffset = 0;
  SuffixBlock.first->StartsInstruction = false;

  const uint32_t SuffixID = SuffixBlock.first->ID;
  LOGMAN_THROW_A_FMT(SuffixID == Blocks.size(), "Block IDs must be dense");
  Blocks.push_back({.Node = SuffixBlock, .Op = SuffixBlock.first, .ZeroKeep = 0, .ZeroGen = 0});

  auto& Prefix = Blocks[ID];
  auto& Suffix = Blocks[SuffixID];

  // Splice [Split.SplitNode .. LastBody] from Prefix into Suffix.
  const uintptr_t ListBase = IR->GetListData();
  Ref PrefixLast = IR->GetNode(Prefix.Op->Last);
  Ref PrevNode = Split.SplitNode->Header.Previous.GetNode(ListBase);
  Ref LastBody = PrefixLast->Header.Previous.GetNode(ListBase);
  Ref SuffixBegin = IR->GetNode(Suffix.Op->Begin);
  Ref SuffixLast = IR->GetNode(Suffix.Op->Last);

  PrevNode->Header.Next = Prefix.Op->Last;
  PrefixLast->Header.Previous = PrevNode->Wrapped(ListBase);

  SuffixBegin->Header.Next = Split.SplitNode->Wrapped(ListBase);
  Split.SplitNode->Header.Previous = SuffixBegin->Wrapped(ListBase);
  LastBody->Header.Next = Suffix.Op->Last;
  SuffixLast->Header.Previous = LastBody->Wrapped(ListBase);

  // Preserve guest-instruction debug metadata at the start of Suffix if the split did not land on OP_GUESTOPCODE.
  if (Split.CopyGuestOpcode) {
    IREmit->SetWriteCursor(SuffixBegin);
    const auto* G = Split.CopyGuestOpcode;
    IREmit->_GuestOpcode(G->GuestEntryOffset, G->CarryInverted, G->PendingState, G->LeaveAtOnce, G->RoundingInFCW);
  }

  // Terminate Prefix with an unconditional fallthrough jump to Suffix.
  IREmit->SetWriteCursor(PrevNode);
  auto Jump = IREmit->_Jump();
  IREmit->SetJumpTarget(Jump, Suffix.Node);

  // Place Suffix immediately after Prefix so fallthrough and ExitSpillBlock placement stay branch-free.
  IREmit->LinkCodeBlocks(Prefix.Node, Suffix.Node);

  // Transfer outgoing edges and tail records to Suffix.
  Suffix.Terminator = Prefix.Terminator;
  Suffix.SuccBegin = Prefix.SuccBegin;
  Suffix.NumSuccs = Prefix.NumSuccs;
  Suffix.HasFallthrough = Prefix.HasFallthrough;
  Suffix.DeadOut = Prefix.DeadOut;
  Suffix.DeadIn = Split.SuffixDeadIn;
  Suffix.FirstRecord = Prefix.FirstRecord + Split.PrefixRecCount;
  Suffix.NumRecords = Prefix.NumRecords - Split.PrefixRecCount;

  Prefix.Terminator = Jump;
  Prefix.SuccBegin = static_cast<uint32_t>(SuccTargets.size());
  SuccTargets.push_back(SuffixID);
  Prefix.NumSuccs = 1;
  Prefix.HasFallthrough = true;
  Prefix.NumRecords = Split.PrefixRecCount;
  Prefix.DeadOut = Split.SuffixDeadIn;

  Summarize(Prefix);
  Summarize(Suffix);
  return SuffixID;
}

fextl::vector<uint32_t> AVXHighPromotion::TrimToConvexHull(const fextl::vector<uint32_t>& Region, SlotMask ActiveMask,
                                                           const fextl::vector<TailSplitCandidate>& TailSplits) const {
  const uint32_t NumBlocks = Blocks.size();
  const auto IsSplit = [&](uint32_t ID) {
    return ID < TailSplits.size() && TailSplits[ID].Valid();
  };

  fextl::vector<uint8_t> InRegion(NumBlocks, 0);
  fextl::vector<uint8_t> FwdReach(NumBlocks, 0);
  fextl::vector<uint8_t> BwdReach(NumBlocks, 0);
  fextl::vector<uint32_t> FwdQueue;
  fextl::vector<uint32_t> BwdQueue;

  for (const uint32_t ID : Region) {
    InRegion[ID] = 1;
    const SlotMask BlockDirect = IsSplit(ID) ? TailSplits[ID].PrefixDirect : Blocks[ID].Direct;
    if (BlockDirect & ActiveMask) {
      FwdReach[ID] = 1;
      BwdReach[ID] = 1;
      FwdQueue.push_back(ID);
      BwdQueue.push_back(ID);
    }
  }
  if (FwdQueue.size() < 2) {
    return {};
  }

  // Build reverse adjacency inside Region (virtual tail-split blocks are sinks).
  fextl::vector<uint32_t> PredHead(NumBlocks, NoBlock);
  fextl::vector<std::pair<uint32_t, uint32_t>> PredEdges;
  PredEdges.reserve(Region.size() * 2);
  for (const uint32_t ID : Region) {
    if (IsSplit(ID)) {
      continue;
    }
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ < NumBlocks && InRegion[Succ]) {
        PredEdges.emplace_back(ID, PredHead[Succ]);
        PredHead[Succ] = static_cast<uint32_t>(PredEdges.size() - 1);
      }
    }
  }

  for (size_t i = 0; i < FwdQueue.size(); ++i) {
    const uint32_t ID = FwdQueue[i];
    if (IsSplit(ID)) {
      continue;
    }
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ < NumBlocks && InRegion[Succ] && !FwdReach[Succ]) {
        FwdReach[Succ] = 1;
        FwdQueue.push_back(Succ);
      }
    }
  }

  for (size_t i = 0; i < BwdQueue.size(); ++i) {
    const uint32_t ID = BwdQueue[i];
    for (uint32_t Edge = PredHead[ID]; Edge != NoBlock; Edge = PredEdges[Edge].second) {
      const uint32_t Pred = PredEdges[Edge].first;
      if (!BwdReach[Pred]) {
        BwdReach[Pred] = 1;
        BwdQueue.push_back(Pred);
      }
    }
  }

  // Drop isolated blocks that have no internal edge inside the hull (no cross-block reuse).
  fextl::vector<uint8_t> HasInternalEdge(NumBlocks, 0);
  for (const uint32_t ID : Region) {
    if (!FwdReach[ID] || !BwdReach[ID] || IsSplit(ID)) {
      continue;
    }
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ < NumBlocks && FwdReach[Succ] && BwdReach[Succ]) {
        HasInternalEdge[ID] = 1;
        HasInternalEdge[Succ] = 1;
      }
    }
  }

  fextl::vector<uint32_t> Hull;
  Hull.reserve(Region.size());
  for (const uint32_t ID : Region) {
    if (FwdReach[ID] && BwdReach[ID] && HasInternalEdge[ID]) {
      Hull.push_back(ID);
    }
  }
  return Hull;
}

void AVXHighPromotion::PromoteAcyclicComponent(const fextl::vector<uint32_t>& Component, fextl::vector<TailSplitCandidate>& TailSplits) {
  auto Region = TrimToConvexHull(Component, AllSlots, TailSplits);
  if (Region.size() < 2) {
    return;
  }

  if (!ZeroInValid) {
    ComputeZeroIn();
  }

  const auto IsSplit = [&](uint32_t ID) {
    return ID < TailSplits.size() && TailSplits[ID].Valid();
  };

  struct RegionAnalysis {
    fextl::vector<uint32_t> Topo;
    fextl::vector<uint32_t> Headers;
    fextl::vector<SlotMask> HeaderZeroAtEntry;
    fextl::vector<uint32_t> ExitTargets;
    fextl::vector<SlotMask> ExitDirty;
    fextl::vector<uint32_t> VirtualSuffixExits;
    fextl::vector<SlotMask> VirtualSuffixDirty;
    std::array<int32_t, NumSlots> StaticSaved {};
    std::array<int32_t, NumSlots> MaxPathSaved {};
    std::array<int32_t, NumSlots> MinPathSaved {};
    std::array<uint32_t, NumSlots> TouchedBlocks {};
    SlotMask Direct {};
  };

  const auto IsProfitable = [](const RegionAnalysis& A, uint32_t Slot) -> bool {
    return A.TouchedBlocks[Slot] >= 2 && A.MaxPathSaved[Slot] >= 1 &&
           (A.StaticSaved[Slot] >= 2 || (A.StaticSaved[Slot] >= 1 && A.MinPathSaved[Slot] >= 0));
  };

  const auto Analyze = [&](const fextl::vector<uint32_t>& BlocksInRegion) -> RegionAnalysis {
    RegionAnalysis Res {};
    const uint32_t NumBlocks = Blocks.size();

    ++LastLoop;
    for (const uint32_t ID : BlocksInRegion) {
      Blocks[ID].Loop = LastLoop;
      Res.Direct |= IsSplit(ID) ? TailSplits[ID].PrefixDirect : Blocks[ID].Direct;
    }

    // Topological order inside the DAG region (virtual tail-split blocks have no internal successors).
    fextl::vector<uint32_t> InDegree(NumBlocks, 0);
    for (const uint32_t ID : BlocksInRegion) {
      if (IsSplit(ID)) {
        continue;
      }
      for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
        if (InLoop(Succ)) {
          ++InDegree[Succ];
        }
      }
    }

    Res.Topo.reserve(BlocksInRegion.size());
    for (const uint32_t ID : BlocksInRegion) {
      if (InDegree[ID] == 0) {
        Res.Topo.push_back(ID);
      }
    }
    for (size_t i = 0; i < Res.Topo.size(); ++i) {
      const uint32_t ID = Res.Topo[i];
      if (IsSplit(ID)) {
        continue;
      }
      for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
        if (InLoop(Succ) && --InDegree[Succ] == 0) {
          Res.Topo.push_back(Succ);
        }
      }
    }
    LOGMAN_THROW_A_FMT(Res.Topo.size() == BlocksInRegion.size(), "Acyclic region must be a DAG");

    // Identify all entries (headers) into the region.
    fextl::vector<uint8_t> IsHeader(NumBlocks, 0);
    for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
      if (!Blocks[ID].Node || (InLoop(ID) && !IsSplit(ID))) {
        continue;
      }
      for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
        if (InLoop(Succ)) {
          IsHeader[Succ] = 1;
        }
      }
    }
    const OrderedNodeWrapper FirstBlockWrap = IR->GetHeader()->Blocks;
    Res.HeaderZeroAtEntry.assign(NumBlocks, 0);
    for (const uint32_t ID : Res.Topo) {
      if (IsHeader[ID] || Blocks[ID].Op->EntryPoint || FirstBlockWrap == IREmit->WrapNode(Blocks[ID].Node)) {
        IsHeader[ID] = 1;
        Res.Headers.push_back(ID);
        Res.HeaderZeroAtEntry[ID] = ComputeZeroAtRegionEntry(ID, &TailSplits);
      }
    }

    // Propagate may-be-dirty mask forward through the DAG to each real and virtual-suffix exit target.
    fextl::vector<SlotMask> DirtyIn(NumBlocks, 0);
    fextl::vector<uint8_t> SeenExit(NumBlocks, 0);
    Res.ExitDirty.assign(NumBlocks, 0);
    Res.VirtualSuffixDirty.assign(NumBlocks, 0);

    for (const uint32_t ID : Res.Topo) {
      const SlotMask BlockWrite = IsSplit(ID) ? TailSplits[ID].PrefixWrite : Blocks[ID].Write;
      const SlotMask Out = DirtyIn[ID] | BlockWrite;
      if (IsSplit(ID)) {
        Res.VirtualSuffixExits.push_back(ID);
        Res.VirtualSuffixDirty[ID] = Out;
      } else {
        for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
          if (InLoop(Succ)) {
            DirtyIn[Succ] |= Out;
          } else {
            if (!SeenExit[Succ]) {
              SeenExit[Succ] = 1;
              Res.ExitTargets.push_back(Succ);
            }
            Res.ExitDirty[Succ] |= Out;
          }
        }
      }
    }

    // Per-block exact memory-op count for each slot.
    fextl::vector<std::array<uint8_t, NumSlots>> OpsPerBlock(Res.Topo.size());
    fextl::vector<uint32_t> TopoPos(NumBlocks, 0);
    for (size_t i = 0; i < Res.Topo.size(); ++i) {
      const uint32_t ID = Res.Topo[i];
      TopoPos[ID] = static_cast<uint32_t>(i);
      if (IsSplit(ID)) {
        OpsPerBlock[i] = TailSplits[ID].PrefixOps;
      } else {
        for (const auto& Rec : RecordsOf(Blocks[ID])) {
          if (!Rec.Exists()) {
            continue;
          }
          ForEachSlot(Rec.Acc.Read, [&](uint32_t Slot) { ++OpsPerBlock[i][Slot]; });
          ForEachSlot(Rec.Acc.Write, [&](uint32_t Slot) { ++OpsPerBlock[i][Slot]; });
        }
      }
    }

    constexpr int32_t NegInf = -1'000'000;
    constexpr int32_t PosInf = 1'000'000;
    fextl::vector<int32_t> BestTo(Res.Topo.size(), NegInf);
    fextl::vector<int32_t> WorstTo(Res.Topo.size(), PosInf);

    ForEachSlot(Res.Direct, [&](uint32_t Slot) {
      const SlotMask Bit = 1U << Slot;
      uint32_t TotalOps {};
      uint32_t Touched {};
      for (size_t i = 0; i < Res.Topo.size(); ++i) {
        const uint32_t Ops = OpsPerBlock[i][Slot];
        TotalOps += Ops;
        if (Ops != 0) {
          ++Touched;
        }
      }
      Res.TouchedBlocks[Slot] = Touched;

      uint32_t StaticEntryCost {};
      for (const uint32_t Header : Res.Headers) {
        StaticEntryCost += (Res.HeaderZeroAtEntry[Header] & Bit) ? 0U : 1U;
      }

      uint32_t StaticExitCost {};
      for (const uint32_t Target : Res.ExitTargets) {
        if ((Res.ExitDirty[Target] & ~Blocks[Target].DeadIn) & Bit) {
          ++StaticExitCost;
        }
      }
      for (const uint32_t SplitID : Res.VirtualSuffixExits) {
        if ((Res.VirtualSuffixDirty[SplitID] & ~TailSplits[SplitID].SuffixDeadIn) & Bit) {
          ++StaticExitCost;
        }
      }

      Res.StaticSaved[Slot] = static_cast<int32_t>(TotalOps) - static_cast<int32_t>(StaticEntryCost) - static_cast<int32_t>(StaticExitCost);

      std::fill(BestTo.begin(), BestTo.end(), NegInf);
      std::fill(WorstTo.begin(), WorstTo.end(), PosInf);
      int32_t MaxPath = NegInf;
      int32_t MinPath = PosInf;
      for (size_t i = 0; i < Res.Topo.size(); ++i) {
        const uint32_t ID = Res.Topo[i];
        if (IsHeader[ID]) {
          const int32_t EntryCost = (Res.HeaderZeroAtEntry[ID] & Bit) ? 0 : 1;
          BestTo[i] = std::max(BestTo[i], -EntryCost);
          WorstTo[i] = std::min(WorstTo[i], -EntryCost);
        }
        if (BestTo[i] == NegInf) {
          continue;
        }
        const int32_t Ops = static_cast<int32_t>(OpsPerBlock[i][Slot]);
        const int32_t BestOut = BestTo[i] + Ops;
        const int32_t WorstOut = WorstTo[i] + Ops;
        if (IsSplit(ID)) {
          const int32_t ExitCost = ((Res.VirtualSuffixDirty[ID] & ~TailSplits[ID].SuffixDeadIn) & Bit) ? 1 : 0;
          MaxPath = std::max(MaxPath, BestOut - ExitCost);
          MinPath = std::min(MinPath, WorstOut - ExitCost);
        } else {
          for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
            if (InLoop(Succ)) {
              const uint32_t SuccPos = TopoPos[Succ];
              BestTo[SuccPos] = std::max(BestTo[SuccPos], BestOut);
              WorstTo[SuccPos] = std::min(WorstTo[SuccPos], WorstOut);
            } else {
              const int32_t ExitCost = ((Res.ExitDirty[Succ] & ~Blocks[Succ].DeadIn) & Bit) ? 1 : 0;
              MaxPath = std::max(MaxPath, BestOut - ExitCost);
              MinPath = std::min(MinPath, WorstOut - ExitCost);
            }
          }
        }
      }
      Res.MaxPathSaved[Slot] = MaxPath;
      Res.MinPathSaved[Slot] = MinPath;
    });

    return Res;
  };

  auto Initial = Analyze(Region);
  if (Initial.Headers.empty()) {
    return;
  }

  struct Candidate {
    int32_t MaxPathSaved;
    int32_t StaticSaved;
    uint8_t Slot;
  };
  std::array<Candidate, NumSlots> Candidates {};
  uint32_t NumCandidates {};
  SlotMask CandidateMask {};

  ForEachSlot(Initial.Direct, [&](uint32_t Slot) {
    if (IsProfitable(Initial, Slot)) {
      Candidates[NumCandidates++] = {
        .MaxPathSaved = Initial.MaxPathSaved[Slot],
        .StaticSaved = Initial.StaticSaved[Slot],
        .Slot = static_cast<uint8_t>(Slot),
      };
      CandidateMask |= 1U << Slot;
    }
  });

  if (NumCandidates == 0) {
    return;
  }

  // Drop cold side blocks that only touched non-candidate slots before measuring vector pressure.
  if (CandidateMask != Initial.Direct) {
    if (auto Trimmed = TrimToConvexHull(Region, CandidateMask, TailSplits); Trimmed.size() >= 2 && Trimmed.size() < Region.size()) {
      auto TrimmedAnalysis = Analyze(Trimmed);
      if (!TrimmedAnalysis.Headers.empty()) {
        Region = std::move(Trimmed);
        Initial = std::move(TrimmedAnalysis);
        NumCandidates = 0;
        CandidateMask = 0;
        ForEachSlot(Initial.Direct, [&](uint32_t Slot) {
          if (IsProfitable(Initial, Slot)) {
            Candidates[NumCandidates++] = {
              .MaxPathSaved = Initial.MaxPathSaved[Slot],
              .StaticSaved = Initial.StaticSaved[Slot],
              .Slot = static_cast<uint8_t>(Slot),
            };
            CandidateMask |= 1U << Slot;
          }
        });
        if (NumCandidates == 0) {
          return;
        }
      }
    }
  }

  std::stable_sort(Candidates.begin(), Candidates.begin() + NumCandidates, [](const auto& A, const auto& B) {
    if (A.MaxPathSaved != B.MaxPathSaved) {
      return A.MaxPathSaved > B.MaxPathSaved;
    }
    return A.StaticSaved > B.StaticSaved;
  });

  // Reserve 2 FPRs of slack (vs 1 in loops) and verify unpinned avx_high accesses against live
  // vector pressure so acyclic pinning never introduces FPR stack spills.
  const uint32_t InitialReserved = std::max(MaxPressure(Region, CandidateMask, &TailSplits) + 2, MinUnpinnedFPRs);
  const uint32_t Budget = std::min<uint32_t>(InitialReserved < MinDynamicFPRs ? MinDynamicFPRs - InitialReserved : 0, MaxPinnedFPRs);
  uint32_t SelectedCount = std::min(NumCandidates, Budget);
  while (SelectedCount > 0) {
    SlotMask SelectedMask {};
    for (uint32_t i = 0; i < SelectedCount; ++i) {
      SelectedMask |= 1U << Candidates[i].Slot;
    }
    const uint32_t ActualReserved = std::max(MaxPressure(Region, SelectedMask, &TailSplits) + 2, MinUnpinnedFPRs);
    if (ActualReserved + SelectedCount <= MinDynamicFPRs) {
      break;
    }
    --SelectedCount;
  }

  if (SelectedCount == 0) {
    return;
  }

  LoopPins Pins {};
  Pins.Count = SelectedCount;
  for (uint32_t i = 0; i < Pins.Count; ++i) {
    Pins.Slot[i] = Candidates[i].Slot;
    Pins.Slots |= 1U << Candidates[i].Slot;
  }
  // Neighbours can be loaded and stored as pairs.
  std::sort(Pins.Slot.begin(), Pins.Slot.begin() + Pins.Count);

  // Re-trim Region to the convex hull of blocks that actually access the selected pinned slots,
  // avoiding pinning across cold branches that only touched unpinned registers.
  auto FinalRegion = std::move(Region);
  auto FinalAnalysis = std::move(Initial);
  if (auto Trimmed = TrimToConvexHull(FinalRegion, Pins.Slots, TailSplits); Trimmed.size() >= 2 && Trimmed.size() < FinalRegion.size()) {
    auto TrimmedAnalysis = Analyze(Trimmed);
    bool AllStillProfitable = !TrimmedAnalysis.Headers.empty();
    ForEachSlot(Pins.Slots, [&](uint32_t Slot) {
      if (!IsProfitable(TrimmedAnalysis, Slot)) {
        AllStillProfitable = false;
      }
    });
    if (AllStillProfitable) {
      FinalRegion = std::move(Trimmed);
      FinalAnalysis = std::move(TrimmedAnalysis);
    }
  }

  // Materialize deferred tail splits only for blocks that survived into FinalRegion.
  for (const uint32_t ID : FinalRegion) {
    if (IsSplit(ID)) {
      const SlotMask SuffixDirty = FinalAnalysis.VirtualSuffixDirty[ID];
      const uint32_t SuffixID = MaterializeTailSplit(ID, TailSplits[ID]);
      TailSplits[ID] = {};
      if (SuffixID >= FinalAnalysis.ExitDirty.size()) {
        FinalAnalysis.ExitDirty.resize(SuffixID + 1, 0);
      }
      FinalAnalysis.ExitDirty[SuffixID] |= SuffixDirty;
    }
  }

  // Ensure InLoop() matches FinalRegion before aligning pins, rewriting, and adding entries/exits.
  ++LastLoop;
  for (const uint32_t ID : FinalRegion) {
    Blocks[ID].Loop = LastLoop;
  }

  bool AlignedToPred = false;
  if (FinalAnalysis.Headers.size() == 1) {
    AlignedToPred = AlignPinsToPromotedPred(FinalAnalysis.Headers[0], Pins);
  }
  if (!AlignedToPred) {
    AlignPinsToPromotedSucc(FinalRegion, Pins);
  }

  uint64_t PinnedSlots {};
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    PinnedSlots |= static_cast<uint64_t>(Pins.Slot[Pin] + 1) << (Pin * 8);
  }

  RewritePinnedRegion(FinalRegion, Pins, PinnedSlots);

  // Record the pinned slots guaranteed to be either spilled on exit or dead at every external
  // successor of FinalRegion so matching predecessor loops/regions can hand off pinned FPRs directly.
  SlotMask MustSpillOrDead = Pins.Slots;
  for (const uint32_t ID : FinalRegion) {
    if (Blocks[ID].NumSuccs == 0) {
      MustSpillOrDead = 0;
      break;
    }
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (!InLoop(Succ)) {
        const SlotMask ExitMask = Succ < FinalAnalysis.ExitDirty.size() ? static_cast<SlotMask>(FinalAnalysis.ExitDirty[Succ] & Pins.Slots) : 0;
        MustSpillOrDead &= static_cast<SlotMask>(ExitMask | Blocks[Succ].DeadIn);
      }
    }
  }
  for (const uint32_t Header : FinalAnalysis.Headers) {
    Blocks[Header].RegionDirtySlots = MustSpillOrDead;
  }

  for (const uint32_t Header : FinalAnalysis.Headers) {
    AddLoopEntry(Header, /*Clear=*/0, Pins, FinalAnalysis.HeaderZeroAtEntry[Header]);
  }
  AddRegionExits(FinalRegion, Pins, PinnedSlots, [&](uint32_t Target) -> SlotMask {
    return Target < FinalAnalysis.ExitDirty.size() ? static_cast<SlotMask>(FinalAnalysis.ExitDirty[Target] & Pins.Slots) : 0;
  });

  RemoveUnusedValues();
  for (const uint32_t ID : FinalRegion) {
    Summarize(Blocks[ID]);
  }
  ZeroInValid = false;
}

void AVXHighPromotion::PromoteAcyclicRegions(const fextl::vector<uint8_t>& InAnyLoop, uint32_t InitialBlockCount) {
  if (InitialBlockCount < 2) {
    return;
  }

  // Restrict to blocks reachable from an entry point so unreachable dead blocks never create bogus headers.
  const uint32_t TotalBlocks = Blocks.size();
  fextl::vector<uint8_t> Reachable(TotalBlocks, 0);
  fextl::vector<uint32_t> Queue;
  Queue.reserve(TotalBlocks);

  const OrderedNodeWrapper FirstBlockWrap = IR->GetHeader()->Blocks;
  for (uint32_t ID = 0; ID < TotalBlocks; ++ID) {
    if (!Blocks[ID].Node) {
      continue;
    }
    if (Blocks[ID].Op->EntryPoint || FirstBlockWrap == IREmit->WrapNode(Blocks[ID].Node)) {
      if (!Reachable[ID]) {
        Reachable[ID] = 1;
        Queue.push_back(ID);
      }
    }
  }
  for (size_t i = 0; i < Queue.size(); ++i) {
    const uint32_t ID = Queue[i];
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ < TotalBlocks && !Reachable[Succ]) {
        Reachable[Succ] = 1;
        Queue.push_back(Succ);
      }
    }
  }

  // Eligible acyclic blocks:
  // 1: reachable, outside every loop SCC, barrier-free, ContextClear-free, internal CFG only, unpinned.
  // 2: virtual tail-split sink reachable from an Eligible==1 block, with direct avx_high accesses strictly
  //    before its first barrier/ContextClear and an SSA-clean cut point.
  fextl::vector<uint8_t> Eligible(InitialBlockCount, 0);
  uint32_t DirectBlockCount {};
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    const auto& Block = Blocks[ID];
    if (!Block.Node || !Reachable[ID] || InAnyLoop[ID] || Block.Barrier || Block.HasContextClear || Block.NumSuccs == 0 ||
        Block.Op->NumPinnedFPRs != 0 || Block.Op->PinnedFPRSlots != 0) {
      continue;
    }
    Eligible[ID] = 1;
    if (Block.Direct != 0) {
      ++DirectBlockCount;
    }
  }

  fextl::vector<uint8_t> HasEligiblePred(InitialBlockCount, 0);
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    if (Eligible[ID] != 1) {
      continue;
    }
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ < InitialBlockCount) {
        HasEligiblePred[Succ] = 1;
      }
    }
  }

  fextl::vector<TailSplitCandidate> TailSplits(InitialBlockCount);
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    const auto& Block = Blocks[ID];
    if (Eligible[ID] || !HasEligiblePred[ID] || !Block.Node || !Reachable[ID] || InAnyLoop[ID] || !Block.Direct ||
        Block.Op->NumPinnedFPRs != 0 || Block.Op->PinnedFPRSlots != 0) {
      continue;
    }
    if (auto Split = FindTailSplit(ID); Split.Valid()) {
      TailSplits[ID] = Split;
      Eligible[ID] = 2;
      ++DirectBlockCount;
    }
  }

  if (DirectBlockCount < 2) {
    return;
  }

  // Decompose eligible DAG blocks into weakly connected components.
  // Virtual tail-split blocks (Eligible == 2) are sinks; their outgoing edges belong to their unpinned suffix.
  fextl::vector<uint32_t> AdjHead(InitialBlockCount, NoBlock);
  fextl::vector<std::pair<uint32_t, uint32_t>> AdjEdges;
  AdjEdges.reserve(InitialBlockCount * 4);
  auto AddUndirectedEdge = [&](uint32_t U, uint32_t V) {
    AdjEdges.emplace_back(V, AdjHead[U]);
    AdjHead[U] = static_cast<uint32_t>(AdjEdges.size() - 1);
    AdjEdges.emplace_back(U, AdjHead[V]);
    AdjHead[V] = static_cast<uint32_t>(AdjEdges.size() - 1);
  };

  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    if (Eligible[ID] != 1) {
      continue;
    }
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (Succ < InitialBlockCount && Eligible[Succ] != 0) {
        AddUndirectedEdge(ID, Succ);
      }
    }
  }

  fextl::vector<uint8_t> Visited(InitialBlockCount, 0);
  fextl::vector<fextl::vector<uint32_t>> Components;
  for (const uint32_t Root : Layout) {
    if (Root >= InitialBlockCount || !Eligible[Root] || Visited[Root]) {
      continue;
    }
    fextl::vector<uint32_t> Comp;
    Visited[Root] = 1;
    Comp.push_back(Root);
    uint32_t CompDirectCount = (Eligible[Root] == 2 ? TailSplits[Root].PrefixDirect : Blocks[Root].Direct) ? 1U : 0U;
    for (size_t i = 0; i < Comp.size(); ++i) {
      const uint32_t U = Comp[i];
      for (uint32_t Edge = AdjHead[U]; Edge != NoBlock; Edge = AdjEdges[Edge].second) {
        const uint32_t V = AdjEdges[Edge].first;
        if (!Visited[V]) {
          Visited[V] = 1;
          Comp.push_back(V);
          if (Eligible[V] == 2 ? TailSplits[V].PrefixDirect : Blocks[V].Direct) {
            ++CompDirectCount;
          }
        }
      }
    }
    if (CompDirectCount >= 2) {
      Components.emplace_back(std::move(Comp));
    }
  }

  for (const auto& Comp : Components) {
    PromoteAcyclicComponent(Comp, TailSplits);
  }
}

void AVXHighPromotion::EliminateMatchingLoopHandoffs() {
  const OrderedNodeWrapper FirstBlockWrap = IR->GetHeader()->Blocks;
  const uint32_t NumBlocks = static_cast<uint32_t>(Blocks.size());

  // Compute exact incoming edge counts from CFG successors and ExitFunction CallReturnBlock
  // references (SetJumpTarget does not maintain OP_CODEBLOCK::NumUses).
  fextl::vector<uint32_t> PredCount(NumBlocks, 0);
  fextl::vector<uint8_t> IsCallReturn(NumBlocks, 0);
  for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
    const auto& Block = Blocks[ID];
    if (!Block.Node) {
      continue;
    }
    for (const uint32_t Succ : SuccsOf(Block)) {
      if (Succ < NumBlocks) {
        ++PredCount[Succ];
      }
    }
    if (Block.Terminator) {
      const auto* TermOp = IR->GetOp<IROp_Header>(Block.Terminator);
      if (TermOp->Op == OP_EXITFUNCTION) {
        const auto RetBlock = TermOp->C<IROp_ExitFunction>()->CallReturnBlock;
        if (!RetBlock.IsInvalid()) {
          const uint32_t RetID = IR->GetOp<IROp_CodeBlock>(RetBlock)->ID;
          if (RetID < NumBlocks) {
            IsCallReturn[RetID] = 1;
          }
        }
      }
    }
  }

  fextl::vector<uint32_t> CandidateDead;
  bool AnyRetargeted = false;

  struct HandoffEntry {
    uint8_t SrcCount;
    uint64_t SrcSlots;
    uint32_t OrigTarget;
    uint32_t BlockID;
  };
  fextl::vector<HandoffEntry> CreatedHandoffs;

  for (uint32_t Src = 0; Src < NumBlocks; ++Src) {
    if (!Blocks[Src].Node || Blocks[Src].IsSynthesizedExit || Blocks[Src].IsSynthesizedEntry || Blocks[Src].Op->NumPinnedFPRs == 0 ||
        Blocks[Src].Op->PinnedFPRSlots == 0) {
      continue;
    }

    const uint8_t SrcCount = Blocks[Src].Op->NumPinnedFPRs;
    const uint64_t SrcSlots = Blocks[Src].Op->PinnedFPRSlots;
    const uint32_t SrcSuccBegin = Blocks[Src].SuccBegin;
    const uint16_t SrcNumSuccs = Blocks[Src].NumSuccs;

    for (uint32_t Edge = 0; Edge < SrcNumSuccs; ++Edge) {
      const uint32_t Target = SuccTargets[SrcSuccBegin + Edge];
      if (Target >= NumBlocks || !Blocks[Target].Node) {
        continue;
      }

      uint32_t ExitSpill = NoBlock;
      uint32_t Bridge = NoBlock;
      uint32_t EntryB = NoBlock;
      SlotMask SpillMask = 0;

      auto TryMatchBridgeToEntry = [&](uint32_t Cand) -> bool {
        if (Cand >= NumBlocks || !Blocks[Cand].Node || Blocks[Cand].IsSynthesizedEntry || Blocks[Cand].IsSynthesizedExit) {
          return false;
        }
        const auto& B = Blocks[Cand];
        if (B.Op->NumPinnedFPRs != 0 || B.Op->PinnedFPRSlots != 0 || B.Barrier || B.Read != 0 || B.Write != 0 || B.HasContextClear ||
            B.NumSuccs != 1 || PredCount[Cand] != 1 || IsCallReturn[Cand] || B.Op->EntryPoint || FirstBlockWrap == IREmit->WrapNode(B.Node)) {
          return false;
        }
        const uint32_t AfterBridge = SuccTargets[B.SuccBegin];
        if (AfterBridge < NumBlocks && Blocks[AfterBridge].Node && Blocks[AfterBridge].IsSynthesizedEntry) {
          Bridge = Cand;
          EntryB = AfterBridge;
          return true;
        }
        return false;
      };

      if (Blocks[Target].IsSynthesizedExit && Blocks[Target].NumSuccs == 1) {
        ExitSpill = Target;
        SpillMask = Blocks[ExitSpill].ExitSpillSlots;
        const uint32_t Next = SuccTargets[Blocks[ExitSpill].SuccBegin];
        if (Next < NumBlocks && Blocks[Next].Node && Blocks[Next].IsSynthesizedEntry) {
          EntryB = Next;
        } else if (PredCount[ExitSpill] == 1 && !IsCallReturn[ExitSpill] && !Blocks[ExitSpill].Op->EntryPoint &&
                   FirstBlockWrap != IREmit->WrapNode(Blocks[ExitSpill].Node)) {
          TryMatchBridgeToEntry(Next);
        }
      } else if (Blocks[Target].IsSynthesizedEntry) {
        EntryB = Target;
      } else {
        TryMatchBridgeToEntry(Target);
      }

      if (EntryB == NoBlock) {
        continue;
      }

      const uint32_t HeaderB = Blocks[EntryB].EntryHeader;
      const SlotMask EntryClear = Blocks[EntryB].EntryClear;
      if (HeaderB == NoBlock || HeaderB >= NumBlocks || !Blocks[HeaderB].Node) {
        continue;
      }
      if (Blocks[EntryB].Op->EntryPoint || FirstBlockWrap == IREmit->WrapNode(Blocks[EntryB].Node)) {
        continue;
      }

      const uint8_t DstCount = Blocks[HeaderB].Op->NumPinnedFPRs;
      const uint64_t DstSlots = Blocks[HeaderB].Op->PinnedFPRSlots;
      if (DstCount == 0 || DstSlots == 0) {
        continue;
      }

      const uint32_t MinCount = std::min<uint32_t>(SrcCount, DstCount);
      uint32_t SharedCount = 0;
      while (SharedCount < MinCount && ((SrcSlots >> (SharedCount * 8)) & 0xFFU) == ((DstSlots >> (SharedCount * 8)) & 0xFFU)) {
        ++SharedCount;
      }
      if (SharedCount == 0) {
        continue;
      }

      const uint64_t PrefixMask64 = SharedCount == 8 ? ~uint64_t {0} : ((uint64_t {1} << (SharedCount * 8)) - 1);
      const uint64_t SharedPrefixSlots = SrcSlots & PrefixMask64;
      const bool PartialOverlap = SharedCount < SrcCount && SharedCount < DstCount;

      const SlotMask SrcMask = DecodePinnedMask(SrcSlots);
      const SlotMask DstMask = DecodePinnedMask(DstSlots);
      const SlotMask SharedMask = DecodePinnedMask(SharedPrefixSlots);
      // Never clear a slot in context memory while SrcSlots still holds it in a pinned register.
      if ((EntryClear & SrcMask) != 0) {
        continue;
      }

      // Spill any dirty Src slot that HeaderB either does not pin or does not guarantee to spill on exit.
      const SlotMask NeedSpill = static_cast<SlotMask>((SpillMask & ~SharedMask) | (SpillMask & SharedMask & ~Blocks[HeaderB].RegionDirtySlots));
      const SlotMask NewMask = static_cast<SlotMask>(DstMask & ~SharedMask);

      if (Bridge != NoBlock) {
        // Carry SharedPrefixSlots pinned directly across the single-entry, single-exit, barrier-free,
        // zero-AVX-high loop-setup bridge block (e.g. `mov ecx, N` between back-to-back loops).
        const bool Profitable =
          ExitSpill != NoBlock || (PredCount[EntryB] == 1 && !IsCallReturn[EntryB]) || (SharedCount >= 2 && EntryClear == 0);
        if (!Profitable) {
          continue;
        }

        SlotMask EntryLoadedMask {};
        for (auto [OpNode, IROp] : IR->GetCode(Blocks[EntryB].Node)) {
          if (IROp->Op == OP_LOADCONTEXT && IROp->Size == OpSize::i128Bit) {
            EntryLoadedMask |= Decode(IROp).Read;
          }
        }

        uint32_t PreBridgeTarget = Bridge;
        if (NeedSpill != 0) {
          LoopPins SpillPins {};
          SpillPins.Count = SrcCount;
          const uint32_t HandoffSpill = CreateBlock(SpillPins);
          Blocks[HandoffSpill].Op->PinnedFPRSlots = SrcSlots;
          std::array<Ref, MaxPinnedFPRs> SpillVals {};
          std::array<uint8_t, MaxPinnedFPRs> SpillSlotIdx {};
          for (uint32_t Pin = 0; Pin < SrcCount; ++Pin) {
            const uint32_t SlotEnc = static_cast<uint32_t>((SrcSlots >> (Pin * 8)) & 0xFFU);
            if (SlotEnc > 0 && SlotEnc <= NumSlots) {
              const uint32_t Slot = SlotEnc - 1;
              if (NeedSpill & (1U << Slot)) {
                SpillVals[Pin] = IREmit->_LoadRegister(PinnedFPRBase + Pin, RegClass::FPR, OpSize::i128Bit);
                SpillSlotIdx[Pin] = static_cast<uint8_t>(Slot);
              }
            }
          }
          for (uint32_t Pin = 0; Pin < SrcCount; ++Pin) {
            if (SpillVals[Pin]) {
              IREmit->_StoreContextFPR(OpSize::i128Bit, SpillVals[Pin], SlotOffset(SpillSlotIdx[Pin]));
            }
          }
          auto SpillJump = IREmit->_Jump();
          IREmit->SetJumpTarget(SpillJump, Blocks[Bridge].Node);
          Blocks[HandoffSpill].Terminator = SpillJump;
          Blocks[HandoffSpill].SuccBegin = static_cast<uint32_t>(SuccTargets.size());
          SuccTargets.push_back(Bridge);
          Blocks[HandoffSpill].NumSuccs = 1;
          Blocks[HandoffSpill].HasFallthrough = true;
          Blocks[HandoffSpill].DeadIn = ExitSpill != NoBlock ? Blocks[ExitSpill].DeadIn : Blocks[Bridge].DeadIn;
          Blocks[HandoffSpill].DeadOut = Blocks[Bridge].DeadIn;
          Blocks[HandoffSpill].ZeroKeep = static_cast<SlotMask>(AllSlots & ~NeedSpill);
          Blocks[HandoffSpill].ZeroGen = 0;
          Blocks[HandoffSpill].HasContextClear = false;
          Blocks[Bridge].Node->prepend(IR->GetListData(), Blocks[HandoffSpill].Node);
          PreBridgeTarget = HandoffSpill;
        }

        Blocks[Bridge].Op->NumPinnedFPRs = static_cast<uint8_t>(SharedCount);
        Blocks[Bridge].Op->PinnedFPRSlots = SharedPrefixSlots;

        uint32_t PostBridgeTarget = HeaderB;
        if (EntryClear != 0 || NewMask != 0) {
          LoopPins LoadPins {};
          LoadPins.Count = DstCount;
          const uint32_t HandoffLoad = CreateBlock(LoadPins);
          Blocks[HandoffLoad].Op->PinnedFPRSlots = SharedPrefixSlots;
          if (EntryClear != 0) {
            EmitZeroStores(EntryClear);
          }
          if (NewMask != 0) {
            std::array<Ref, MaxPinnedFPRs> LoadVals {};
            for (uint32_t Pin = SharedCount; Pin < DstCount; ++Pin) {
              const uint32_t SlotEnc = static_cast<uint32_t>((DstSlots >> (Pin * 8)) & 0xFFU);
              if (SlotEnc > 0 && SlotEnc <= NumSlots) {
                const uint32_t Slot = SlotEnc - 1;
                if (EntryLoadedMask & (1U << Slot)) {
                  LoadVals[Pin] = IREmit->_LoadContextFPR(OpSize::i128Bit, SlotOffset(Slot));
                }
              }
            }
            for (uint32_t Pin = SharedCount; Pin < DstCount; ++Pin) {
              if (LoadVals[Pin]) {
                EmitStoreToPin(Pin, LoadVals[Pin]);
              }
            }
            for (uint32_t Pin = SharedCount; Pin < DstCount; ++Pin) {
              const uint32_t SlotEnc = static_cast<uint32_t>((DstSlots >> (Pin * 8)) & 0xFFU);
              if (SlotEnc > 0 && SlotEnc <= NumSlots) {
                const uint32_t Slot = SlotEnc - 1;
                if (!(EntryLoadedMask & (1U << Slot))) {
                  EmitStoreToPin(Pin, EmitZero());
                }
              }
            }
          }
          auto LoadJump = IREmit->_Jump();
          IREmit->SetJumpTarget(LoadJump, Blocks[HeaderB].Node);
          Blocks[HandoffLoad].Terminator = LoadJump;
          Blocks[HandoffLoad].SuccBegin = static_cast<uint32_t>(SuccTargets.size());
          SuccTargets.push_back(HeaderB);
          Blocks[HandoffLoad].NumSuccs = 1;
          Blocks[HandoffLoad].HasFallthrough = true;
          Blocks[HandoffLoad].DeadIn = Blocks[EntryB].DeadIn;
          Blocks[HandoffLoad].DeadOut = Blocks[HeaderB].DeadIn;
          Blocks[HandoffLoad].ZeroKeep = AllSlots;
          Blocks[HandoffLoad].ZeroGen = EntryClear;
          Blocks[HandoffLoad].HasContextClear = (EntryClear == AllSlots);
          IREmit->LinkCodeBlocks(Blocks[Bridge].Node, Blocks[HandoffLoad].Node);
          PostBridgeTarget = HandoffLoad;
        }

        if (PreBridgeTarget != Target) {
          RetargetEdge(Src, Edge, PreBridgeTarget);
          --PredCount[Target];
          ++PredCount[Bridge];
        }
        RetargetEdge(Bridge, 0, PostBridgeTarget);
        --PredCount[EntryB];
        ++PredCount[HeaderB];
        AnyRetargeted = true;
        AnyPostPromotionDeadStoreCandidate = true;

        if (ExitSpill != NoBlock) {
          CandidateDead.push_back(ExitSpill);
        }
        CandidateDead.push_back(EntryB);
        continue;
      }

      if (NeedSpill == 0 && EntryClear == 0 && NewMask == 0) {
        // Skip zero-spill handoffs when EntryB would still survive (multiple predecessors) and
        // bypassing it would add a static branch without eliminating any static spill stores.
        if (ExitSpill == NoBlock && (PredCount[EntryB] > 1 || IsCallReturn[EntryB])) {
          continue;
        }

        RetargetEdge(Src, Edge, HeaderB);
        --PredCount[Target];
        ++PredCount[HeaderB];
        AnyRetargeted = true;
        AnyPostPromotionDeadStoreCandidate = true;

        if (ExitSpill != NoBlock) {
          CandidateDead.push_back(ExitSpill);
        }
        CandidateDead.push_back(EntryB);
        continue;
      }

      // Partial-spill / subset / superset / partial-overlap prefix handoff: keep SharedCount slots
      // live in their pinned registers across the transition, spilling only NeedSpill and loading only NewMask.
      const bool Profitable = ExitSpill != NoBlock || (PredCount[EntryB] == 1 && !IsCallReturn[EntryB]) || (SharedCount >= 2 && EntryClear == 0);
      if (!Profitable) {
        continue;
      }

      uint32_t Handoff = NoBlock;
      for (const auto& Cached : CreatedHandoffs) {
        if (Cached.SrcCount == SrcCount && Cached.SrcSlots == SrcSlots && Cached.OrigTarget == Target) {
          Handoff = Cached.BlockID;
          break;
        }
      }

      if (Handoff == NoBlock) {
        // Scan EntryB to distinguish slots loaded from context vs zero-initialized from ZeroAtEntry.
        SlotMask EntryLoadedMask {};
        for (auto [OpNode, IROp] : IR->GetCode(Blocks[EntryB].Node)) {
          if (IROp->Op == OP_LOADCONTEXT && IROp->Size == OpSize::i128Bit) {
            EntryLoadedMask |= Decode(IROp).Read;
          }
        }

        auto EmitSpills = [&]() {
          std::array<Ref, MaxPinnedFPRs> SpillVals {};
          std::array<uint8_t, MaxPinnedFPRs> SpillSlotIdx {};
          for (uint32_t Pin = 0; Pin < SrcCount; ++Pin) {
            const uint32_t SlotEnc = static_cast<uint32_t>((SrcSlots >> (Pin * 8)) & 0xFFU);
            if (SlotEnc > 0 && SlotEnc <= NumSlots) {
              const uint32_t Slot = SlotEnc - 1;
              if (NeedSpill & (1U << Slot)) {
                SpillVals[Pin] = IREmit->_LoadRegister(PinnedFPRBase + Pin, RegClass::FPR, OpSize::i128Bit);
                SpillSlotIdx[Pin] = static_cast<uint8_t>(Slot);
              }
            }
          }
          for (uint32_t Pin = 0; Pin < SrcCount; ++Pin) {
            if (SpillVals[Pin]) {
              IREmit->_StoreContextFPR(OpSize::i128Bit, SpillVals[Pin], SlotOffset(SpillSlotIdx[Pin]));
            }
          }
        };

        auto EmitNewLoads = [&]() {
          std::array<Ref, MaxPinnedFPRs> LoadVals {};
          for (uint32_t Pin = SharedCount; Pin < DstCount; ++Pin) {
            const uint32_t SlotEnc = static_cast<uint32_t>((DstSlots >> (Pin * 8)) & 0xFFU);
            if (SlotEnc > 0 && SlotEnc <= NumSlots) {
              const uint32_t Slot = SlotEnc - 1;
              if (EntryLoadedMask & (1U << Slot)) {
                LoadVals[Pin] = IREmit->_LoadContextFPR(OpSize::i128Bit, SlotOffset(Slot));
              }
            }
          }
          for (uint32_t Pin = SharedCount; Pin < DstCount; ++Pin) {
            if (LoadVals[Pin]) {
              EmitStoreToPin(Pin, LoadVals[Pin]);
            }
          }
          for (uint32_t Pin = SharedCount; Pin < DstCount; ++Pin) {
            const uint32_t SlotEnc = static_cast<uint32_t>((DstSlots >> (Pin * 8)) & 0xFFU);
            if (SlotEnc > 0 && SlotEnc <= NumSlots) {
              const uint32_t Slot = SlotEnc - 1;
              if (!(EntryLoadedMask & (1U << Slot))) {
                EmitStoreToPin(Pin, EmitZero());
              }
            }
          }
        };

        if (PartialOverlap && NeedSpill != 0) {
          // Split into two fallthrough blocks so signal/suspend reconstruction stays exact at every PC:
          // 1) HandoffSpill keeps SrcSlots authoritative while spilling NeedSpill to context memory.
          // 2) HandoffLoad narrows PinnedFPRSlots to SharedPrefixSlots (contiguous, zero holes) while
          //    emitting EntryClear and overwriting pins [SharedCount .. DstCount - 1] with Dst's new slots.
          LoopPins SpillPins {};
          SpillPins.Count = SrcCount;
          const uint32_t HandoffSpill = CreateBlock(SpillPins);
          Blocks[HandoffSpill].Op->PinnedFPRSlots = SrcSlots;
          EmitSpills();

          LoopPins LoadPins {};
          LoadPins.Count = DstCount;
          const uint32_t HandoffLoad = CreateBlock(LoadPins);
          Blocks[HandoffLoad].Op->PinnedFPRSlots = SharedPrefixSlots;
          if (EntryClear != 0) {
            EmitZeroStores(EntryClear);
          }
          if (NewMask != 0) {
            EmitNewLoads();
          }

          auto LoadJump = IREmit->_Jump();
          IREmit->SetJumpTarget(LoadJump, Blocks[HeaderB].Node);
          Blocks[HandoffLoad].Terminator = LoadJump;
          Blocks[HandoffLoad].SuccBegin = static_cast<uint32_t>(SuccTargets.size());
          SuccTargets.push_back(HeaderB);
          Blocks[HandoffLoad].NumSuccs = 1;
          Blocks[HandoffLoad].HasFallthrough = true;
          Blocks[HandoffLoad].DeadIn = Blocks[EntryB].DeadIn;
          Blocks[HandoffLoad].DeadOut = Blocks[HeaderB].DeadIn;
          Blocks[HandoffLoad].ZeroKeep = AllSlots;
          Blocks[HandoffLoad].ZeroGen = EntryClear;
          Blocks[HandoffLoad].HasContextClear = (EntryClear == AllSlots);

          Ref SpillLast = IR->GetNode(Blocks[HandoffSpill].Op->Last);
          IREmit->SetWriteCursor(SpillLast->Header.Previous.GetNode(IR->GetListData()));
          auto SpillJump = IREmit->_Jump();
          IREmit->SetJumpTarget(SpillJump, Blocks[HandoffLoad].Node);
          Blocks[HandoffSpill].Terminator = SpillJump;
          Blocks[HandoffSpill].SuccBegin = static_cast<uint32_t>(SuccTargets.size());
          SuccTargets.push_back(HandoffLoad);
          Blocks[HandoffSpill].NumSuccs = 1;
          Blocks[HandoffSpill].HasFallthrough = true;
          Blocks[HandoffSpill].DeadIn = Blocks[ExitSpill].DeadIn;
          Blocks[HandoffSpill].DeadOut = Blocks[EntryB].DeadIn;
          Blocks[HandoffSpill].ZeroKeep = static_cast<SlotMask>(AllSlots & ~NeedSpill);
          Blocks[HandoffSpill].ZeroGen = 0;
          Blocks[HandoffSpill].HasContextClear = false;

          if (ExitSpill != NoBlock) {
            IREmit->LinkCodeBlocks(Blocks[ExitSpill].Node, Blocks[HandoffSpill].Node);
          } else {
            Blocks[EntryB].Node->prepend(IR->GetListData(), Blocks[HandoffSpill].Node);
          }
          IREmit->LinkCodeBlocks(Blocks[HandoffSpill].Node, Blocks[HandoffLoad].Node);
          Handoff = HandoffSpill;
        } else {
          LoopPins HandoffPins {};
          HandoffPins.Count = std::max<uint32_t>(SrcCount, DstCount);
          Handoff = CreateBlock(HandoffPins);
          // For PartialOverlap with NeedSpill == 0, non-shared Src slots are already up-to-date/dead in
          // context memory, so narrow PinnedFPRSlots to SharedPrefixSlots before overwriting pins
          // [SharedCount .. DstCount - 1]. Otherwise keep SrcSlots authoritative across spills/loads.
          Blocks[Handoff].Op->PinnedFPRSlots = PartialOverlap ? SharedPrefixSlots : SrcSlots;

          if (NeedSpill != 0) {
            EmitSpills();
          }

          if (EntryClear != 0) {
            EmitZeroStores(EntryClear);
          }

          if (NewMask != 0) {
            EmitNewLoads();
          }

          auto Jump = IREmit->_Jump();
          IREmit->SetJumpTarget(Jump, Blocks[HeaderB].Node);
          Blocks[Handoff].Terminator = Jump;
          Blocks[Handoff].SuccBegin = static_cast<uint32_t>(SuccTargets.size());
          SuccTargets.push_back(HeaderB);
          Blocks[Handoff].NumSuccs = 1;
          Blocks[Handoff].HasFallthrough = true;
          Blocks[Handoff].DeadIn = Blocks[EntryB].DeadIn;
          Blocks[Handoff].DeadOut = Blocks[HeaderB].DeadIn;
          Blocks[Handoff].ZeroKeep = static_cast<SlotMask>(AllSlots & ~NeedSpill);
          Blocks[Handoff].ZeroGen = EntryClear;
          Blocks[Handoff].HasContextClear = (EntryClear == AllSlots);

          if (ExitSpill != NoBlock) {
            IREmit->LinkCodeBlocks(Blocks[ExitSpill].Node, Blocks[Handoff].Node);
          } else {
            Blocks[EntryB].Node->prepend(IR->GetListData(), Blocks[Handoff].Node);
          }
        }

        ++PredCount[HeaderB];
        CreatedHandoffs.push_back({SrcCount, SrcSlots, Target, Handoff});
      }

      RetargetEdge(Src, Edge, Handoff);
      --PredCount[Target];
      AnyRetargeted = true;
      AnyPostPromotionDeadStoreCandidate = true;

      if (ExitSpill != NoBlock) {
        CandidateDead.push_back(ExitSpill);
      }
      CandidateDead.push_back(EntryB);
    }
  }

  if (!AnyRetargeted) {
    return;
  }

  // Unlink dead ExitSpill blocks first (decrementing EntryB's PredCount), then dead EntryB blocks.
  for (uint32_t PassIdx = 0; PassIdx < 2; ++PassIdx) {
    for (const uint32_t ID : CandidateDead) {
      if (ID >= NumBlocks || !Blocks[ID].Node) {
        continue;
      }
      if (PredCount[ID] != 0 || IsCallReturn[ID] || Blocks[ID].Op->EntryPoint || FirstBlockWrap == IREmit->WrapNode(Blocks[ID].Node)) {
        continue;
      }
      for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
        if (Succ < NumBlocks && PredCount[Succ] > 0) {
          --PredCount[Succ];
        }
      }
      // UnlinkDeadCodeBlock asserts NumUses == 2 (BeginBlock/EndBlock); SetJumpTarget does not
      // maintain OP_CODEBLOCK::NumUses, and PredCount == 0 && !IsCallReturn proves zero external uses.
      Blocks[ID].Node->NumUses = 2;
      IREmit->UnlinkDeadCodeBlock(Blocks[ID].Node);
      Blocks[ID].Node = nullptr;
      Blocks[ID].Op = nullptr;
      Blocks[ID].NumSuccs = 0;
      AnyBlocksUnlinked = true;
    }
  }

  // Recompute ZeroIn now that backedge/exit-spill edges into surviving Entry blocks have been
  // removed, upgrading newly proven zero LoadContextFPRs in Entry blocks to EmitZero().
  ZeroInValid = false;
  ComputeZeroIn();
  bool UpgradedEntryLoad = false;
  for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
    const auto& Block = Blocks[ID];
    if (!Block.Node || !Block.IsSynthesizedEntry || !Block.ZeroIn) {
      continue;
    }
    auto It = IR->at(Block.Op->Begin);
    const auto End = IR->at(Block.Op->Last);
    while (It != End) {
      auto NextIt = It;
      ++NextIt;
      auto [OpNode, IROp] = It();
      if (IROp->Op == OP_LOADCONTEXT && IROp->Size == OpSize::i128Bit) {
        const Access Acc = Decode(IROp);
        if (Acc.Read & Block.ZeroIn) {
          IREmit->SetWriteCursorBefore(OpNode);
          Ref Zero = EmitZero();
          if (OpNode->GetUses() != 0) {
            IREmit->ReplaceUsesWithAfter(OpNode, Zero, OpNode);
          }
          IREmit->Remove(OpNode);
          UpgradedEntryLoad = true;
        }
      }
      It = NextIt;
    }
  }
  if (UpgradedEntryLoad) {
    RemoveUnusedValues();
    AnyPostPromotionDeadStoreCandidate = true;
  }
}

void AVXHighPromotion::RemovePostPromotionDeadStores() {
  if (AnyBlocksUnlinked) {
    // Compact surviving block IDs in ascending original ID order so original block IDs stay stable
    // while keeping [0, BlockCount) dense.
    auto View = IREmit->ViewIR();
    fextl::vector<IROp_CodeBlock*> Surviving;
    Surviving.reserve(View.GetHeader()->BlockCount);
    for (auto [Node, BlockHeader] : View.GetBlocks()) {
      Surviving.push_back(BlockHeader->CW<IROp_CodeBlock>());
    }
    std::sort(Surviving.begin(), Surviving.end(), [](const auto* A, const auto* B) { return A->ID < B->ID; });
    for (uint32_t NewID = 0; NewID < Surviving.size(); ++NewID) {
      Surviving[NewID]->ID = NewID;
    }
    View.GetHeader()->BlockCount = static_cast<uint32_t>(Surviving.size());
    AnyBlocksUnlinked = false;
  }
  if (!AnyPostPromotionDeadStoreCandidate) {
    return;
  }

  auto View = IREmit->ViewIR();
  IR = &View;
  const auto* Header = IR->GetHeader();
  if (Header->BlockCount == 0) {
    return;
  }

  Blocks.clear();
  Blocks.resize(Header->BlockCount);
  Layout.clear();
  SuccTargets.clear();
  Records.clear();

  fextl::vector<uint32_t> BlockOrder(Header->BlockCount, 0);
  uint32_t Order = 0;
  for (auto [Node, BlockHeader] : IR->GetBlocks()) {
    AddBlock(Node);
    const uint32_t ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    Layout.push_back(ID);
    BlockOrder[ID] = Order++;
  }

  // Conservatively treat any back-edge target as reading all unpinned context state at entry,
  // matching SuspendAnalysis/StartsWithInterruptCheck so interrupt checks stay exact.
  fextl::vector<SlotMask> BackEdgeLiveMask(Header->BlockCount, 0);
  for (const uint32_t ID : Layout) {
    for (const uint32_t Succ : SuccsOf(Blocks[ID])) {
      if (BlockOrder[Succ] <= BlockOrder[ID]) {
        BackEdgeLiveMask[Succ] = static_cast<SlotMask>(AllSlots & ~DecodePinnedMask(Blocks[Succ].Op->PinnedFPRSlots));
      }
    }
  }

  SummarizeAll();

  for (const uint32_t ID : Layout) {
    Blocks[ID].DeadIn = static_cast<SlotMask>(AllSlots & ~BackEdgeLiveMask[ID]);
  }

  for (bool Changed = true; Changed;) {
    Changed = false;
    for (auto It = Layout.rbegin(); It != Layout.rend(); ++It) {
      const uint32_t ID = *It;
      auto& Block = Blocks[ID];
      SlotMask Out = Block.NumSuccs == 0 ? 0 : AllSlots;
      for (const uint32_t Succ : SuccsOf(Block)) {
        Out &= Blocks[Succ].DeadIn;
      }

      const SlotMask In = static_cast<SlotMask>(((Out & Block.DeadKeep) | Block.DeadGen) & ~BackEdgeLiveMask[ID]);
      Changed |= In != Block.DeadIn;
      Block.DeadOut = Out;
      Block.DeadIn = In;
    }
  }

  SlotMask AnyRead = 0;
  for (const uint32_t ID : Layout) {
    AnyRead |= Blocks[ID].Read;
  }

  bool AnyRemoved = false;
  for (const uint32_t ID : Layout) {
    const auto& Block = Blocks[ID];
    // Only touch unpinned, non-synthesized blocks so promoted/entry/exit blocks stay untouched.
    if (Block.Op->NumPinnedFPRs != 0 || Block.Op->PinnedFPRSlots != 0) {
      continue;
    }

    SlotMask Dead = Block.DeadOut;
    bool BlockNeedsRebuild = false;
    const auto BlockRecords = RecordsOf(Block);
    for (auto It = BlockRecords.rbegin(); It != BlockRecords.rend(); ++It) {
      if (!It->Exists()) {
        continue;
      }

      const auto Acc = It->Acc;
      if (Acc.Barrier || Acc.CanFault) {
        Dead = 0;
      } else if (Acc.Write) {
        if (Acc.Write & Dead) {
          Ref OldNode = It->Node;
          if (DropWrites(*It, Dead, /*AllowNarrowContextClear=*/true, AnyRead)) {
            BlockNeedsRebuild = true;
            AnyRemoved = true;
          } else if (!It->Exists() || It->Node != OldNode) {
            AnyRemoved = true;
          }
        }
        Dead |= Acc.Write;
      } else {
        Dead &= ~Acc.Read;
      }
    }
    if (BlockNeedsRebuild) {
      RebuildBlockRecords(ID);
    }
  }

  if (AnyRemoved) {
    RemoveUnusedValues();
  }
}

void AVXHighPromotion::NarrowRedundantContextClears() {
  bool AnyCandidate = false;
  SlotMask AnyRead = 0;
  for (const uint32_t ID : Layout) {
    const auto& Block = Blocks[ID];
    AnyRead |= Block.Read;
    if (Block.HasContextClear || (Block.Write & ~Block.NonZeroWrite)) {
      AnyCandidate = true;
    }
  }
  if (!AnyCandidate) {
    return;
  }

  ComputeZeroIn();

  bool AnyChanged = false;
  for (const uint32_t ID : Layout) {
    const auto& Block = Blocks[ID];
    if (!Block.HasContextClear && !(Block.Write & ~Block.NonZeroWrite)) {
      continue;
    }

    SlotMask Zero = Block.ZeroIn;
    bool BlockNeedsRebuild = false;
    for (auto& Rec : RecordsOf(Block)) {
      if (!Rec.Exists()) {
        continue;
      }

      const auto Acc = Rec.Acc;
      if (Acc.Barrier) {
        Zero = 0;
      } else if (Acc.Write) {
        if (Rec.IROp->Op == OP_CONTEXTCLEAR) {
          const SlotMask Drop = Acc.Zero & Zero;
          if (Drop) {
            Ref OldNode = Rec.Node;
            if (DropWrites(Rec, Drop, /*AllowNarrowContextClear=*/true, AnyRead)) {
              BlockNeedsRebuild = true;
              AnyChanged = true;
            } else if (!Rec.Exists() || Rec.Node != OldNode) {
              AnyChanged = true;
            }
          }
        } else if (Rec.IROp->Op == OP_STORECONTEXT && Acc.Zero == Acc.Write && std::has_single_bit(Acc.Write) && !(AnyRead & Acc.Write)) {
          // Lower standalone zero StoreContextFPR to stp xzr, xzr only when no surviving LoadContext
          // in this multiblock reads the slot (avoiding 64-bit stp xzr, xzr -> 128-bit ldr q STLF stalls).
          const uint32_t Slot = std::countr_zero(Acc.Write);
          IREmit->SetWriteCursorBefore(Rec.Node);
          Ref Store = EmitSingleZeroStore(Slot);
          const Access NewAcc {.Write = Acc.Write, .Zero = Acc.Zero};
          RemoveStore(Rec);
          Rec = {Store, IR->GetOp<IROp_Header>(Store), NewAcc};
          AnyChanged = true;
        }
        Zero = (Zero & ~Acc.Write) | Acc.Zero;
      }
    }

    if (BlockNeedsRebuild) {
      RebuildBlockRecords(ID);
    }
  }

  if (AnyChanged) {
    RemoveUnusedValues();
    SummarizeAll();
    ComputeDeadIn();
    ZeroInValid = false;
  }
}

void AVXHighPromotion::Run(IREmitter* IREmit_) {
  auto View = IREmit_->ViewIR();
  const auto* Header = View.GetHeader();

  // The dispatcher already takes care of everything inside of a block.
  if (!Header->HasAVXHigh || Header->BlockCount == 0) {
    return;
  }

  FEXCORE_PROFILE_SCOPED("PassManager::AVXHighPromotion");

  IREmit = IREmit_;
  IR = &View;

  Blocks.clear();
  Blocks.resize(Header->BlockCount);
  Layout.clear();
  SuccTargets.clear();
  Records.clear();
  LastScope = LastLoop = 0;
  ZeroInValid = false;
  AnyBlocksUnlinked = false;
  AnyPostPromotionDeadStoreCandidate = false;

  bool AnyEdge = false;
  for (auto [Node, BlockHeader] : IR->GetBlocks()) {
    AddBlock(Node);
    const uint32_t ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    Layout.push_back(ID);
    AnyEdge |= Blocks[ID].NumSuccs != 0;
  }
  if (!AnyEdge) {
    return;
  }

  SummarizeAll();
  RemoveRedundantZeroes();
  SummarizeAll();
  RemoveDeadStores();
  RemoveUnusedValues();
  SummarizeAll();
  ZeroInValid = false;
  NarrowRedundantContextClears();

  const uint32_t InitialBlockCount = Blocks.size();
  fextl::vector<uint8_t> InAnyLoop(InitialBlockCount, 0);

  // Loops with a barrier or already-pinned FPRs don't count as loops, only the parts of them that go around without it do.
  fextl::vector<fextl::vector<uint32_t>> Scopes(1);
  for (const uint32_t ID : Layout) {
    if (!Blocks[ID].Barrier && Blocks[ID].Op->NumPinnedFPRs == 0 && Blocks[ID].Op->PinnedFPRSlots == 0) {
      Scopes.back().push_back(ID);
    }
  }

  bool FirstScope = true;
  fextl::vector<fextl::vector<uint32_t>> Loops;
  while (!Scopes.empty()) {
    const auto Scope = std::move(Scopes.back());
    Scopes.pop_back();

    Loops.clear();
    FindLoops(Scope, Loops);
    if (FirstScope) {
      FirstScope = false;
      for (const auto& Loop : Loops) {
        for (const uint32_t ID : Loop) {
          if (ID < InitialBlockCount) {
            InAnyLoop[ID] = 1;
          }
        }
      }
    }
    // Tarjan's SCC emits loops in reverse topological order; process in topological order so
    // earlier loops (e.g. an unrolled main loop) are promoted before downstream loops/epilogues.
    for (auto It = Loops.rbegin(); It != Loops.rend(); ++It) {
      if (auto Inner = PromoteLoop(*It, InAnyLoop); !Inner.empty()) {
        Scopes.emplace_back(std::move(Inner));
      }
    }
  }

  if (!IsQuick()) {
    PromoteAcyclicRegions(InAnyLoop, InitialBlockCount);
  }

  EliminateMatchingLoopHandoffs();
  RemovePostPromotionDeadStores();
}

fextl::unique_ptr<Pass> CreateAVXHighPromotionPass(bool Is64BitMode) {
  return fextl::make_unique<AVXHighPromotion>(Is64BitMode);
}
} // namespace FEXCore::IR
