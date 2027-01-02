// SPDX-License-Identifier: MIT
#include "FEXCore/Utils/LogManager.h"
#include "Interface/Core/Interpreter/Fallbacks/FallbackOpHandler.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/RegisterAllocationData.h"
#include "FEXCore/IR/IR.h"
#include "FEXCore/Utils/Profiler.h"
#include "FEXCore/Core/HostFeatures.h"
#include "Interface/Core/Addressing.h"
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdint.h>
#include <utility>

// This file adds a pass to process X87 stack instructions.
// These instructions are marked in IR.json with `X87: true` and are generated
// by X87 guest instructions.
//
// Within a block, `StackData` (fast path) and `TopValueCache`/`TopValidCache` (slow path)
// model the virtual x87 stack so values stay in host registers, popped slots are never
// written back to CPUState::mm[], `fld; fstp` copies bypass FP conversions on both paths,
// and TOP/AbridgedFTW updates are deferred until block exit or barriers.
//
// Across multi-block CFGs (loops and acyclic diamonds/chains):
// 1. Whole-function AbridgedFTW known-valid / known-invalid dataflow eliminates redundant
//    AbridgedFTW read-modify-writes and folds OP_STACKVALIDTAG queries, with one-time
//    preheader clearing of loop-scratch tags that are dead at loop entry.
// 2. Depth-neutral loops carry live x87 stack slots across iterations in pinned FPRs
//    (eliminating per-iteration mm[] loads and store-to-load forwarding stalls while
//    writing through modified slots at block end so CPUState stays exact at interrupt
//    checks, signals, SMC, and Windows thread suspension), and propagate pinned values
//    into post-loop exit blocks.
// 3. Barrier-free acyclic regions carry live x87 slots across blocks in pinned FPRs and
//    defer context flushes across provably SMC-safe internal edges.

namespace FEXCore::IR {

// FIXME(pmatos): copy from OpcodeDispatcher.h
static uint32_t MMBaseOffset() {
  return static_cast<uint32_t>(offsetof(Core::CPUState, mm[0][0]));
}

static constexpr uint8_t RotL8(uint8_t V, uint8_t Shift) {
  Shift &= 7;
  return static_cast<uint8_t>((V << Shift) | (V >> ((8 - Shift) & 7)));
}

static constexpr uint8_t RotR8(uint8_t V, uint8_t Shift) {
  Shift &= 7;
  return static_cast<uint8_t>((V >> Shift) | (V << ((8 - Shift) & 7)));
}

// Similar helper to the one in OpcodeDispatcher.h except we do not
// need to handle flags, etc.
template<typename T>
static void DeriveOp(Ref& RefV, IROps NewOp, IREmitter::IRPair<T> Expr) {
  Expr.first->Header.Op = NewOp;
  RefV = Expr;
}

enum class StackSlot { UNUSED, INVALID, VALID };
// FixedSizeStack is a model of the x87 Stack where each element in this
// fixed size stack lives at an offset from top. The top of the stack is at
// index 0.
template<typename T>
class FixedSizeStack {
public:
  struct StackSlotEntry final {
    StackSlot Type = StackSlot::UNUSED;
    T Value = T::Invalid;
  };

  static constexpr uint8_t size = 8;

  // Real top as an offset from stored top value (or the one at the beginning of the block)
  // For example, if we start and push a value to our simulated stack, because we don't
  // update top straight away the TopOffset is 1.
  // If SlowPath is true, then TopOffset is always zero.
  int8_t TopOffset = 0;

  FixedSizeStack() = default;

  void push(const T& Value) {
    rotate();
    buffer.front() = {StackSlot::VALID, Value};
  }

  // Rotate the elements with the direction controlled by Right
  void rotate(bool Right = true) {
    if (Right) {
      std::rotate(buffer.begin(), buffer.end() - 1, buffer.end());
      TopOffset++;
    } else {
      std::rotate(buffer.begin(), buffer.begin() + 1, buffer.end());
      TopOffset--;
    }
  }

  void pop() {
    buffer.front() = {StackSlot::INVALID, T::Invalid};
    rotate(false);
  }

  const StackSlotEntry& top(size_t Offset = 0) const {
    return buffer[Offset];
  }

  void setTop(const T& Value, size_t Offset = 0) {
    buffer[Offset] = {StackSlot::VALID, Value};
  }

  bool isValid(size_t Offset) const {
    return buffer[Offset].Type == StackSlot::VALID;
  }

  void clear() {
    buffer.fill({StackSlot::UNUSED, T::Invalid});
    TopOffset = 0;
    Freed = false;
  }

  void dump() const {
    LogMan::Msg::DFmt("-- Stack");

    for (size_t i = 0; i < buffer.size(); i++) {
      const auto& [Valid, Element] = buffer[i];
      if (Valid == StackSlot::VALID) {
        LogMan::Msg::DFmt("| ST{}: 0x{:x}", i, (uintptr_t)(Element.StackDataNode));
      } else if (Valid == StackSlot::INVALID) {
        LogMan::Msg::DFmt("| ST{}: INVALID", i);
      }
    }
    LogMan::Msg::DFmt("--");
  }

  void setTagInvalid(size_t Index) {
    buffer[Index].Type = StackSlot::INVALID;
    Freed = true;
  }

  // Does the real stack differ? Popped values don't count, as almost always the register was empty before the push. If it wasn't, TopOffset
  // shows it, unless FDECSTP goes back to it.
  bool hasChanges() const {
    return TopOffset != 0 || Freed || getValidMask() != 0;
  }

  // Returns a mask to set in AbridgedTagWord
  uint8_t getValidMask() const {
    uint8_t Mask = 0;
    for (size_t i = 0; i < buffer.size(); i++) {
      if (buffer[i].Type == StackSlot::VALID) {
        Mask |= 1U << i;
      }
    }
    return Mask;
  }

  // Returns a mask to set in AbridgedTagWord
  uint8_t getInvalidMask() const {
    uint8_t Mask = 0;
    for (size_t i = 0; i < buffer.size(); i++) {
      if (buffer[i].Type == StackSlot::INVALID) {
        Mask |= 1U << i;
      }
    }
    return Mask;
  }

private:
  std::array<StackSlotEntry, size> buffer {};
  // An instruction like FFREE has emptied a register.
  bool Freed = false;
};

namespace {
  constexpr uint32_t NoBlock = ~0U;
  constexpr uint32_t MaxMultiBlockAnalysisBlocks = 512;

  bool ContextRangeOverlapsX87State(uint32_t Offset, uint32_t ByteSize) {
    if (ByteSize == 0) {
      return false;
    }
    const uint32_t End = Offset + ByteSize;
    const uint32_t MMBegin = MMBaseOffset();
    const uint32_t MMEnd = MMBegin + sizeof(Core::CPUState::mm);
    const uint32_t TopLoc = static_cast<uint32_t>(offsetof(Core::CPUState, flags) + X86State::X87FLAG_TOP_LOC);
    const uint32_t FTWLoc = static_cast<uint32_t>(offsetof(Core::CPUState, AbridgedFTW));

    const bool OverlapsMM = Offset < MMEnd && End > MMBegin;
    const bool OverlapsTop = Offset <= TopLoc && End > TopLoc;
    const bool OverlapsFTW = Offset <= FTWLoc && End > FTWLoc;
    return OverlapsMM || OverlapsTop || OverlapsFTW;
  }

  bool ContextRangeOverlapsStoreCvtState(uint32_t Offset, uint32_t ByteSize) {
    if (ByteSize == 0) {
      return false;
    }
    const uint32_t End = Offset + ByteSize;
    const uint32_t FCWBegin = static_cast<uint32_t>(offsetof(Core::CPUState, FCW));
    const uint32_t FCWEnd = FCWBegin + sizeof(Core::CPUState::FCW);
    const uint32_t IELoc = static_cast<uint32_t>(offsetof(Core::CPUState, flags) + X86State::X87FLAG_IE_LOC);
    return (Offset < FCWEnd && End > FCWBegin) || (Offset <= IELoc && End > IELoc);
  }

  bool InvalidatesStoreCvtCache(const IROp_Header* IROp) {
    switch (IROp->Op) {
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_SYSCALL:
    case OP_THUNK:
    case OP_BREAK:
    case OP_CALLBACKRETURN:
    case OP_STORECONTEXTINDEXED: return true;
    case OP_STORECONTEXT: return ContextRangeOverlapsStoreCvtState(IROp->C<IROp_StoreContext>()->Offset, OpSizeToSize(IROp->Size));
    case OP_STORECONTEXTPAIR:
      return ContextRangeOverlapsStoreCvtState(IROp->C<IROp_StoreContextPair>()->Offset, OpSizeToSize(IROp->Size) * 2);
    case OP_CONTEXTCLEAR:
      return ContextRangeOverlapsStoreCvtState(IROp->C<IROp_ContextClear>()->Offset, IROp->C<IROp_ContextClear>()->Size);
    default: return false;
    }
  }

  bool IsNonX87BarrierOp(const IROp_Header* IROp) {
    switch (IROp->Op) {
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
    case OP_PRINTMSG:
    case OP_FORMCONTEXTADDRESS:
    case OP_LOADCONTEXTINDEXED:
    case OP_STORECONTEXTINDEXED: return true;
    case OP_LOADCONTEXT: return ContextRangeOverlapsX87State(IROp->C<IROp_LoadContext>()->Offset, OpSizeToSize(IROp->Size));
    case OP_STORECONTEXT: return ContextRangeOverlapsX87State(IROp->C<IROp_StoreContext>()->Offset, OpSizeToSize(IROp->Size));
    case OP_LOADCONTEXTPAIR: return ContextRangeOverlapsX87State(IROp->C<IROp_LoadContextPair>()->Offset, OpSizeToSize(IROp->Size) * 2);
    case OP_STORECONTEXTPAIR: return ContextRangeOverlapsX87State(IROp->C<IROp_StoreContextPair>()->Offset, OpSizeToSize(IROp->Size) * 2);
    case OP_CONTEXTCLEAR: return ContextRangeOverlapsX87State(IROp->C<IROp_ContextClear>()->Offset, IROp->C<IROp_ContextClear>()->Size);
    default: return false;
    }
  }

  bool IsGuestStoreOp(const IROp_Header* IROp) {
    switch (IROp->Op) {
    case OP_STOREMEM: return !IROp->C<IROp_StoreMem>()->ToContext;
    case OP_STOREMEMPAIR:
    case OP_STOREMEMTSO:
    case OP_STOREMEMX87SVEOPTPREDICATE:
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_STORESTACKMEM: return true;
    default: return CodeMayChange(IROp->Op);
    }
  }

  // Mirrors LoopUnrollPass::IsForbiddenInLoopBody so we never set NumPinnedFPRs > 0
  // on a block that LoopUnrollPass could clone into Guard/Unrolled blocks with NumPinnedFPRs = 0.
  bool IsForbiddenInLoopUnrollBody(const IROp_Header* IROp, bool ReducedPrecisionMode) {
    const IROps Op = IROp->Op;
    if (LoweredX87(Op)) {
      if (!ReducedPrecisionMode) {
        switch (Op) {
        case OP_F80ADDSTACK:
        case OP_F80SUBSTACK:
        case OP_F80MULSTACK:
        case OP_F80DIVSTACK:
        case OP_F80FPREMSTACK:
        case OP_F80FPREM1STACK:
        case OP_F80SCALESTACK:
        case OP_F80FYL2XSTACK:
        case OP_F80FYL2XP1STACK:
        case OP_F80ATANSTACK:
        case OP_F80ADDVALUE:
        case OP_F80SUBRVALUE:
        case OP_F80SUBVALUE:
        case OP_F80DIVRVALUE:
        case OP_F80DIVVALUE:
        case OP_F80MULVALUE:
        case OP_F80SQRTSTACK:
        case OP_F80SINSTACK:
        case OP_F80COSSTACK:
        case OP_F80F2XM1STACK:
        case OP_F80PTANSTACK:
        case OP_F80SINCOSSTACK:
        case OP_F80CMPSTACK:
        case OP_F80STACKTEST:
        case OP_F80CMPVALUE:
        case OP_F80ROUNDSTACK: return true;
        default: return false;
        }
      }
      switch (Op) {
      case OP_F80FPREMSTACK:
      case OP_F80FPREM1STACK:
      case OP_F80SCALESTACK:
      case OP_F80FYL2XSTACK:
      case OP_F80FYL2XP1STACK:
      case OP_F80ATANSTACK:
      case OP_F80SINSTACK:
      case OP_F80COSSTACK:
      case OP_F80F2XM1STACK:
      case OP_F80PTANSTACK:
      case OP_F80SINCOSSTACK: return true;
      case OP_STORESTACKMEM: return IROp->C<IROp_StoreStackMem>()->StoreSize == OpSize::f80Bit;
      default: return false;
      }
    }

    if (Op >= OP_F64ATAN) {
      return true;
    }

    switch (Op) {
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_SWITCHJUMP:
    case OP_EXITFUNCTION:
    case OP_BREAK:
    case OP_CALLBACKRETURN:
    case OP_SYSCALL:
    case OP_THUNK:
    case OP_CPUID:
    case OP_XGETBV:
    case OP_VALIDATECODE:
    case OP_CAS:
    case OP_CASPAIR:
    case OP_ATOMICSWAP:
    case OP_ATOMICFETCHADD:
    case OP_ATOMICFETCHSUB:
    case OP_ATOMICFETCHAND:
    case OP_ATOMICFETCHCLR:
    case OP_ATOMICFETCHOR:
    case OP_ATOMICFETCHXOR:
    case OP_ATOMICFETCHNEG:
    case OP_TELEMETRYSETVALUE:
    case OP_FENCE:
    case OP_CACHELINECLEAR:
    case OP_CACHELINECLEAN:
    case OP_CACHELINEZERO:
    case OP_MEMSET:
    case OP_MEMCPY:
    case OP_REPSCAS:
    case OP_REPCMPS:
    case OP_MONOBACKPATCHERWRITE:
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_POP:
    case OP_POPTWO:
    case OP_RMWHANDLE:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_PROCESSORID:
    case OP_RDRAND:
    case OP_YIELD:
    case OP_WFET:
    case OP_CYCLECOUNTER:
    case OP_PRINT:
    case OP_PRINTMSG:
    case OP_PATCHABLEGUESTDATA:
    case OP_PATCHABLEGUESTRIP:
    case OP_PATCHABLEGUESTCRC:
    case OP_DIV:
    case OP_UDIV:
    case OP_ALLOCATEGPRAFTER:
    case OP_LOADCONTEXTPAIR:
    case OP_LOADCONTEXTINDEXED:
    case OP_STORECONTEXTINDEXED:
    case OP_FORMCONTEXTADDRESS:
    case OP_SPILLREGISTER:
    case OP_FILLREGISTER:
    case OP_STOREMEMX87SVEOPTPREDICATE:
    case OP_LOADMEMX87SVEOPTPREDICATE:
    case OP_CONTEXTCLEAR: return true;
    case OP_ALLOCATEGPR: return IROp->C<IROp_AllocateGPR>()->ForPair;
    case OP_GUESTOPCODE: return IROp->C<IROp_GuestOpcode>()->LeaveAtOnce;
    case OP_STORECONTEXT: {
      const auto* Ctx = IROp->C<IROp_StoreContext>();
      return Ctx->Offset < offsetof(Core::CPUState, gregs) + sizeof(Core::CPUState::gregs);
    }
    case OP_STORECONTEXTPAIR: {
      const auto* Ctx = IROp->C<IROp_StoreContextPair>();
      return Ctx->Offset < offsetof(Core::CPUState, gregs) + sizeof(Core::CPUState::gregs);
    }
    default: return false;
    }
  }

  constexpr bool IsSupportedLoopUnrollCond(CondClass Cond) {
    switch (Cond) {
    case CondClass::EQ:
    case CondClass::NEQ:
    case CondClass::ULT:
    case CondClass::ULE:
    case CondClass::UGT:
    case CondClass::UGE:
    case CondClass::SLT:
    case CondClass::SLE:
    case CondClass::SGT:
    case CondClass::SGE:
    case CondClass::MI:
    case CondClass::PL: return true;
    default: return false;
    }
  }

  struct BlockSummary {
    Ref Node {};
    IROp_CodeBlock* Op {};
    Ref Terminator {};

    uint32_t SuccBegin {};
    uint16_t NumSuccs {};
    bool HasFallthrough {};

    uint32_t PredBegin {};
    uint16_t NumPreds {};

    bool IsEntryPoint {};
    bool HasExternalExit {};
    bool HasBarrier {};
    bool HasLeaveAtOnce {};
    bool EndsWithInitStack {};
    bool HasX87Ops {};
    bool MayBeUnrolledIfNoContextAddr {};

    uint16_t GuestStoreCount {};
    uint8_t EstPeakFPR {};

    // Per-block x87 summary in entry-TOP frame (for barrier-free blocks; for barrier blocks,
    // PostBarrier* summarizes the suffix after the last barrier).
    uint8_t NetDelta {};
    uint8_t SlotReadBeforeWriteMask {};
    uint8_t SlotWrittenMask {};
    uint8_t SlotFinalValidMask {};
    uint8_t SlotFinalInvalidMask {};
    uint8_t SlotTouchedMask {};
    uint8_t TagDeadGen {};
    uint8_t TagDeadKeep {};

    // Post-barrier suffix tags (for propagating KnownValid/KnownInvalid out of blocks with fninit).
    uint8_t PostBarrierValidMask {};
    uint8_t PostBarrierInvalidMask {};
    uint8_t PostBarrierNetDelta {};

    // Dataflow results (in entry-TOP frame).
    uint8_t TagDeadIn {};
    uint8_t TagDeadOut {};
    uint8_t KnownValidIn {};
    uint8_t KnownInvalidIn {};
    uint8_t KnownValidOut {};
    uint8_t KnownInvalidOut {};
    // Exact architectural TOP at block entry/exit (0..7), or -1 if unknown/conflicting.
    int8_t KnownTopIn {-1};
    int8_t KnownTopOut {-1};

    // Loop & region assignment.
    uint32_t Scope {};
    uint32_t LoopID {};
    uint32_t RegionID {};
    uint32_t TarjanIndex {};
    uint32_t TarjanLowLink {};
    bool OnStack {};
    bool InAnyLoop {};
    uint8_t RelTop {};
  };

  struct BlockLowerPlan {
    uint8_t KnownValidIn {};
    uint8_t KnownInvalidIn {};
    int8_t KnownTopIn {-1};

    bool StartInSlowPath {};
    bool DeferContextFlush {};

    // Pinned register mapping at block entry (valid when StartInSlowPath == true)
    // and at block exit (valid when ExitWritePinsMask != 0 || ExitInitPinsMask != 0).
    std::array<int8_t, 8> EntrySlotPin {-1, -1, -1, -1, -1, -1, -1, -1};
    std::array<int8_t, 8> ExitSlotPin {-1, -1, -1, -1, -1, -1, -1, -1};

    // Bitmask of pin indices (0..7) to write back if dirty at block exit.
    uint8_t ExitWritePinsMask {};
    // Bitmask of pin indices (0..7) that must be initialized (loaded from context if not computed here) at block exit.
    uint8_t ExitInitPinsMask {};
    // Loop scratch tags (in block exit frame) to clear once in a natural preheader.
    uint8_t PreClearMask {};

    // Deferred acyclic incoming state (in block entry frame, valid when StartInSlowPath == true).
    uint8_t DeferredTopDeltaIn {};
    uint8_t DeferredValidIn {};
    uint8_t DeferredInvalidIn {};
    uint8_t DeferredDirtyIn {};
  };
} // namespace

class X87StackOptimization final : public Pass {
public:
  X87StackOptimization(const FEXCore::HostFeatures& Features, OpSize GPROpSize)
    : Features(Features)
    , GPROpSize(GPROpSize)
    , PinnedFPRBase(GetPinnedFPRBase(GPROpSize == OpSize::i64Bit))
    , PinRegSize((Features.SupportsAVX() && Features.SupportsSVE256()) ? OpSize::i256Bit : OpSize::i128Bit) {
    FEX_CONFIG_OPT(ReducedPrecision, X87REDUCEDPRECISION);
    ReducedPrecisionMode = ReducedPrecision;
  }
  void Run(IREmitter* Emit) override;

private:
  const FEXCore::HostFeatures& Features;
  const OpSize GPROpSize;
  const uint32_t PinnedFPRBase;
  const OpSize PinRegSize;
  bool ReducedPrecisionMode;
  FEX_CONFIG_OPT(DisableVixlIndirectCalls, DISABLE_VIXL_INDIRECT_RUNTIME_CALLS);

  // Helpers
  void F80SplitStoreUpperGPR_Helper(const IRListView& IR, const IROp_StoreStackMem* Op, Ref Upper, Ref AddrNode, Ref Offset,
                                    MemOffsetType OffsetType, uint8_t OffsetScale) {
    // Store the upper 2 bytes of an 80-bit value at [Addr + Offset + 8].
    // Fold constant Op->Offset into AddressMode::Offset so SelectAddressMode can
    // emit a single scaled/unscaled store without an extra base+offset ADD.
    int64_t UpperOffset = 8;
    Ref UpperIndex = Op->Offset.IsInvalid() ? nullptr : Offset;
    if (UpperIndex && OffsetScale == 1 && OffsetType == MemOffsetType::SXTX) {
      const auto* OffHdr = IR.GetOp<IROp_Header>(Op->Offset);
      int64_t ConstOff = 0;
      bool HasConst = false;
      if (OffHdr->Op == OP_INLINECONSTANT) {
        ConstOff = static_cast<int64_t>(OffHdr->C<IROp_InlineConstant>()->Constant);
        HasConst = true;
      } else if (OffHdr->Op == OP_CONSTANT) {
        ConstOff = static_cast<int64_t>(OffHdr->C<IROp_Constant>()->Constant);
        HasConst = true;
      }
      if (HasConst && ConstOff <= std::numeric_limits<int64_t>::max() - 8) {
        UpperOffset = ConstOff + 8;
        UpperIndex = nullptr;
      }
    }

    AddressMode A {.Base = AddrNode,
                   .Index = UpperIndex,
                   .Offset = UpperOffset,
                   .IndexType = MemOffsetType::SXTX,
                   .IndexScale = UpperIndex ? OffsetScale : uint8_t {1},
                   .AddrSize = OpSize::i64Bit};
    A = SelectAddressMode(IREmit, A, GPROpSize, Features.SupportsTSOImm9, false, false, OpSize::i16Bit);
    IREmit->_StoreMemGPR(OpSize::i16Bit, Upper, A.Base, A.Index, OpSize::i64Bit, MemOffsetType::SXTX, A.IndexScale);
  }

  void F80SplitStore_Helper(const IRListView& IR, const IROp_StoreStackMem* Op, Ref StackNode, Ref AddrNode, Ref Offset, OpSize Align,
                            MemOffsetType OffsetType, uint8_t OffsetScale) {
    IREmit->_StoreMemFPR(OpSize::i64Bit, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
    auto Upper = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, StackNode, 1);
    F80SplitStoreUpperGPR_Helper(IR, Op, Upper, AddrNode, Offset, OffsetType, OffsetScale);
  }

  void Store80BitToMem(const IRListView& IR, const IROp_StoreStackMem* Op, Ref StackNode, Ref AddrNode, Ref Offset, OpSize Align,
                       MemOffsetType OffsetType, uint8_t OffsetScale) {
    if (Features.SupportsSVE()) {
      AddressMode A {.Base = AddrNode,
                     .Index = Op->Offset.IsInvalid() ? nullptr : Offset,
                     .IndexType = MemOffsetType::SXTX,
                     .IndexScale = OffsetScale,
                     .AddrSize = OpSize::i64Bit};
      AddrNode = LoadEffectiveAddress(IREmit, A, GPROpSize, false);
      IREmit->_StoreMemX87SVEOptPredicate(OpSize::i128Bit, OpSize::i16Bit, StackNode, AddrNode);
    } else {
      F80SplitStore_Helper(IR, Op, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
    }
  }

  Ref LookupStoreCvtCache(Ref SrcNode, OpSize StoreSize) const {
    for (const auto& Entry : StoreCvtCache) {
      if (Entry.SrcNode == SrcNode && Entry.StoreSize == StoreSize) {
        return Entry.ConvertedNode;
      }
    }
    return nullptr;
  }

  void RecordStoreCvtCache(Ref SrcNode, OpSize StoreSize, Ref ConvertedNode) {
    for (auto& Entry : StoreCvtCache) {
      if (Entry.SrcNode == SrcNode && Entry.StoreSize == StoreSize) {
        Entry.ConvertedNode = ConvertedNode;
        return;
      }
    }
    StoreCvtCache[StoreCvtCacheCursor] = {SrcNode, StoreSize, ConvertedNode};
    StoreCvtCacheCursor = (StoreCvtCacheCursor + 1) % StoreCvtCache.size();
  }

  void ClearStoreCvtCache() {
    StoreCvtCache.fill({});
    StoreCvtCacheCursor = 0;
    F32NarrowCandidates.fill({});
    F32NarrowCursor = 0;
    ++RoundingEpoch;
  }

  // Returns the exact binary32 FPR source behind a 64-bit x87 stack operand if it is
  // widened directly from float32 (`OP_FLOAT_FTOF(i64Bit, i32Bit, Src)`) or exact +0.0.
  Ref ExtractExactF32Source(const IRListView& IR, Ref WideSrc, bool& IsZero) const {
    IsZero = false;
    if (!WideSrc) {
      return nullptr;
    }
    const auto* Hdr = IR.GetOp<IROp_Header>(WideSrc);
    if (Hdr->Op == OP_FLOAT_FTOF && Hdr->Size == OpSize::i64Bit && Hdr->C<IROp_Float_FToF>()->SrcElementSize == OpSize::i32Bit) {
      return IR.GetNode(Hdr->C<IROp_Float_FToF>()->Scalar);
    }
    if (Hdr->Op == OP_LOADNAMEDVECTORCONSTANT && Hdr->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
      IsZero = true;
      return WideSrc;
    }
    return nullptr;
  }

  bool IsOnlyInTopSlot(Ref Node) const {
    if (SlowPath) {
      for (size_t k = 1; k < 8; ++k) {
        if (TopValueCache[k] == Node) {
          return false;
        }
      }
      for (size_t k = 0; k < 8; ++k) {
        if (ContextValueCache[k] == Node) {
          return false;
        }
      }
    } else {
      for (size_t k = 1; k < FixedSizeStack<StackMemberInfo>::size; ++k) {
        if (StackData.isValid(k) && StackData.top(k).Value.StackDataNode == Node) {
          return false;
        }
      }
    }
    return true;
  }

  bool IsInAnyStackSlot(Ref Node) const {
    if (SlowPath) {
      for (size_t k = 0; k < 8; ++k) {
        if (TopValueCache[k] == Node || ContextValueCache[k] == Node) {
          return true;
        }
      }
    } else {
      for (size_t k = 0; k < FixedSizeStack<StackMemberInfo>::size; ++k) {
        if (StackData.isValid(k) && StackData.top(k).Value.StackDataNode == Node) {
          return true;
        }
      }
    }
    return false;
  }

  void RecordF32NarrowCandidate(const IRListView& IR, Ref WideOp, IROps Op, Ref WideSrc0, Ref WideSrc1) {
    if (!ReducedPrecisionMode) {
      return;
    }
    switch (Op) {
    case OP_VFADD:
    case OP_VFSUB:
    case OP_VFMUL:
    case OP_VFDIV:
    case OP_VFSQRT:
    case OP_VFNEG:
    case OP_VFABS: break;
    default: return;
    }

    auto ExtractOrUnwrapUnary = [&](Ref WideSrc, IROps& OutUnaryOp) -> Ref {
      OutUnaryOp = OP_DUMMY;
      bool IsZero = false;
      if (Ref Narrow = ExtractExactF32Source(IR, WideSrc, IsZero)) {
        return Narrow;
      }
      if (!WideSrc || Op == OP_VFNEG || Op == OP_VFABS) {
        return nullptr;
      }
      const auto* Hdr = IR.GetOp<IROp_Header>(WideSrc);
      if ((Hdr->Op == OP_VFNEG || Hdr->Op == OP_VFABS) && Hdr->Size == OpSize::i64Bit && Hdr->ElementSize == OpSize::i64Bit) {
        Ref Inner = IR.GetNode(Hdr->Args[0]);
        if (Ref NarrowInner = ExtractExactF32Source(IR, Inner, IsZero)) {
          OutUnaryOp = Hdr->Op;
          return NarrowInner;
        }
      }
      return nullptr;
    };

    IROps Src0UnaryOp = OP_DUMMY;
    IROps Src1UnaryOp = OP_DUMMY;
    Ref NarrowSrc0 = ExtractOrUnwrapUnary(WideSrc0, Src0UnaryOp);
    if (!NarrowSrc0) {
      return;
    }
    Ref NarrowSrc1 = nullptr;
    if (WideSrc1) {
      NarrowSrc1 = ExtractOrUnwrapUnary(WideSrc1, Src1UnaryOp);
      if (!NarrowSrc1) {
        return;
      }
    }

    F32NarrowCandidates[F32NarrowCursor] = {WideOp,     Op,          WideSrc0,    NarrowSrc0,   WideSrc1,
                                            NarrowSrc1, Src0UnaryOp, Src1UnaryOp, RoundingEpoch};
    F32NarrowCursor = (F32NarrowCursor + 1) % F32NarrowCandidates.size();
  }

  // Single-op binary32 narrowing for `ReducedPrecisionMode`:
  // By Figueroa's double-rounding theorem (p_wide = 53 >= 2 * 24 + 2 = 50, and exponent
  // range [-1022, 1023] covers all binary32 products/quotients/sqrts without intermediate
  // underflow or overflow), float(double(a) op double(b)) is bit-identical to float(a op b)
  // for +, -, *, /, and sqrt across all finite, subnormal, signed-zero, infinity, and
  // single-NaN inputs in all four IEEE-754 rounding modes.
  // Exact 16-bit and 32-bit signed integers are also represented without loss in double, so
  // float(double(int32/int16)) == float(int32/int16) across all inputs and rounding modes.
  // Note: when an input is a signaling NaN, narrowing directly to binary32 may store a different
  // quiet-NaN payload than the widened double-then-narrow path.
  // Only narrows a single leaf op when its result dies immediately on pop (never chained ops,
  // preserving full 64-bit intermediate precision) and rounding mode has not changed.
  bool TryNarrowF32Store(const IRListView& IR, const IROp_CodeBlock* BlockIROp, Ref CodeNode, const IROp_StoreStackMem* Op, Ref StackNode) {
    if (!ReducedPrecisionMode || Op->StoreSize != OpSize::i32Bit || !StackNode || StackNode->GetUses() != 0) {
      return false;
    }

    F32NarrowCandidate* Found = nullptr;
    for (auto& Cand : F32NarrowCandidates) {
      if (Cand.WideOp == StackNode && Cand.Epoch == RoundingEpoch) {
        Found = &Cand;
        break;
      }
    }

    const IROp_Float_FromGPR_S* IntCvtOp = nullptr;
    Ref IntCvtSrc = nullptr;
    if (!Found) {
      // Check for leaf int16/int32 fild (`Float_FromGPR_S` -> `fstp dword`). Never narrow int64,
      // which can double-round through binary64.
      const auto* StackHdr = IR.GetOp<IROp_Header>(StackNode);
      if (StackHdr->Op != OP_FLOAT_FROMGPR_S || StackHdr->Size != OpSize::i64Bit) {
        return false;
      }
      const auto* FromOp = StackHdr->C<IROp_Float_FromGPR_S>();
      Ref SrcNode = IR.GetNode(FromOp->Src);
      const auto* SrcHdr = IR.GetOp<IROp_Header>(SrcNode);
      const bool IsInt32OrNarrower =
        FromOp->SrcElementSize == OpSize::i32Bit ||
        (FromOp->SrcElementSize == OpSize::i64Bit && ((SrcHdr->Op == OP_SBFE && SrcHdr->C<IROp_Sbfe>()->Width <= 32) ||
                                                      (SrcHdr->Op == OP_LOADMEMSIGNED && SrcHdr->Size <= OpSize::i32Bit)));
      if (!IsInt32OrNarrower) {
        return false;
      }
      // Verify StackNode belongs to this block with no intervening rounding-mode change or barrier.
      bool SameEpochInBlock = false;
      auto BackIt = IR.at(CodeNode);
      const auto BeginIt = IR.at(BlockIROp->Begin);
      for (uint32_t Steps = 0; BackIt != BeginIt && Steps < 64; ++Steps) {
        --BackIt;
        auto [PrevNode, PrevOp] = BackIt();
        if (PrevNode == StackNode) {
          SameEpochInBlock = true;
          break;
        }
        if (InvalidatesStoreCvtCache(PrevOp) || IsNonX87BarrierOp(PrevOp)) {
          break;
        }
      }
      if (!SameEpochInBlock) {
        return false;
      }
      IntCvtOp = FromOp;
      IntCvtSrc = SrcNode;
    }

    // Ensure WideOp is not live in any other virtual stack slot or committed to CPUState::mm[].
    if (!IsOnlyInTopSlot(StackNode)) {
      return false;
    }

    // If narrowing unwraps a 64-bit fneg/fabs source, require that source to be dead outside
    // Cand.WideOp so emitting the narrowed fneg/fabs never duplicates work.
    if (Found) {
      if (Found->Src0UnaryOp != OP_DUMMY) {
        const uint32_t ExpectedUses = (Found->WideSrc0 == Found->WideSrc1) ? 2U : 1U;
        if (Found->WideSrc0->GetUses() != ExpectedUses || IsInAnyStackSlot(Found->WideSrc0)) {
          return false;
        }
      }
      if (Found->Src1UnaryOp != OP_DUMMY && Found->WideSrc1 != Found->WideSrc0) {
        if (Found->WideSrc1->GetUses() != 1U || IsInAnyStackSlot(Found->WideSrc1)) {
          return false;
        }
      }
    }

    // Verify st(0) is popped before any other x87 op, rounding-mode change, barrier, or block exit
    // (allowing additional i32Bit StoreStackMem ops of the same st(0) before pop).
    bool DiesOnPop = false;
    auto It = IR.at(CodeNode);
    const auto End = IR.at(BlockIROp->Last);
    ++It;
    for (uint32_t Steps = 0; It != End && Steps < 16; ++It, ++Steps) {
      auto [NextNode, NextIROp] = It();
      const IROps NextOp = NextIROp->Op;
      if (NextOp == OP_POPSTACKDESTROY) {
        DiesOnPop = true;
        break;
      }
      if (NextOp == OP_STORESTACKMEM) {
        if (NextIROp->C<IROp_StoreStackMem>()->StoreSize != OpSize::i32Bit) {
          break;
        }
        continue;
      }
      if (NextOp == OP_GUESTOPCODE) {
        if (NextIROp->C<IROp_GuestOpcode>()->LeaveAtOnce) {
          break;
        }
        continue;
      }
      if (LoweredX87(NextOp) || IsBlockExit(NextOp) || IsNonX87BarrierOp(NextIROp) || InvalidatesStoreCvtCache(NextIROp)) {
        break;
      }
    }
    if (!DiesOnPop) {
      return false;
    }

    // Emit the narrowed binary32 op at WideOp's original position so source live ranges do not grow.
    Ref NarrowOp {};
    if (Found) {
      const F32NarrowCandidate Cand = *Found;
      *Found = {};

      IREmit->SetWriteCursorBefore(Cand.WideOp);
      Ref Narrow0 = Cand.NarrowSrc0;
      if (Cand.Src0UnaryOp == OP_VFNEG) {
        Narrow0 = IREmit->_VFNeg(OpSize::i32Bit, OpSize::i32Bit, Narrow0);
      } else if (Cand.Src0UnaryOp == OP_VFABS) {
        Narrow0 = IREmit->_VFAbs(OpSize::i32Bit, OpSize::i32Bit, Narrow0);
      }
      Ref Narrow1 = Cand.NarrowSrc1;
      if (Cand.Src1UnaryOp != OP_DUMMY) {
        if (Cand.WideSrc1 == Cand.WideSrc0) {
          Narrow1 = Narrow0;
        } else if (Cand.Src1UnaryOp == OP_VFNEG) {
          Narrow1 = IREmit->_VFNeg(OpSize::i32Bit, OpSize::i32Bit, Narrow1);
        } else if (Cand.Src1UnaryOp == OP_VFABS) {
          Narrow1 = IREmit->_VFAbs(OpSize::i32Bit, OpSize::i32Bit, Narrow1);
        }
      }
      if (Cand.Op == OP_VFSQRT) {
        NarrowOp = IREmit->_VFSqrt(OpSize::i32Bit, OpSize::i32Bit, Narrow0);
      } else if (Cand.Op == OP_VFNEG) {
        NarrowOp = IREmit->_VFNeg(OpSize::i32Bit, OpSize::i32Bit, Narrow0);
      } else if (Cand.Op == OP_VFABS) {
        NarrowOp = IREmit->_VFAbs(OpSize::i32Bit, OpSize::i32Bit, Narrow0);
      } else {
        DeriveOp(NarrowOp, Cand.Op, IREmit->_VFAdd(OpSize::i32Bit, OpSize::i32Bit, Narrow0, Narrow1));
      }
      DeferredDeadF32Ops.push_back({Cand.WideOp, Cand.WideSrc0, Cand.WideSrc1});
    } else {
      IREmit->SetWriteCursorBefore(StackNode);
      NarrowOp = IREmit->_Float_FromGPR_S(OpSize::i32Bit, IntCvtOp->SrcElementSize, IntCvtSrc);
      DeferredDeadF32Ops.push_back({StackNode, nullptr, nullptr});
    }

    IREmit->SetWriteCursor(CodeNode);
    RecordStoreCvtCache(StackNode, OpSize::i32Bit, NarrowOp);

    Ref AddrNode = IR.GetNode(Op->Addr);
    Ref Offset = IR.GetNode(Op->Offset);
    IREmit->_StoreMemFPR(OpSize::i32Bit, NarrowOp, AddrNode, Offset, Op->Align, Op->OffsetType, Op->OffsetScale);
    return true;
  }

  Ref TryEmitNarrowF32Cmp(const IRListView& IR, Ref Wide1, Ref Wide2) {
    bool IsZero1 = false;
    bool IsZero2 = false;
    Ref Narrow1 = ExtractExactF32Source(IR, Wide1, IsZero1);
    Ref Narrow2 = ExtractExactF32Source(IR, Wide2, IsZero2);
    if (!Narrow1 || !Narrow2 || (IsZero1 && IsZero2)) {
      return nullptr;
    }
    // Emit narrow float32 comparison; widening f32 -> f64 is strictly order-, zero-, Inf-, and NaN-preserving.
    Ref CmpNode = IsZero2 ? IREmit->_FCmp(OpSize::i32Bit, Narrow1, IREmit->_InlineConstant(0)) : IREmit->_FCmp(OpSize::i32Bit, Narrow1, Narrow2);
    DeferredDeadF32Ops.push_back({nullptr, IsZero1 ? nullptr : Wide1, IsZero2 ? nullptr : Wide2});
    return CmpNode;
  }

  // Narrow F64 X87FXAM classification directly onto an exact binary32 source so the
  // widening `fcvt d, s` becomes dead. Every binary32 class maps identically onto
  // reduced-precision F64 FXAM: ±0 -> Zero, subnormal/normal -> Normal, ±Inf -> Inf,
  // ±NaN -> NaN, with identical sign bit in C1.
  bool TryNarrowF32FXAM(const IRListView& IR, const IROp_CodeBlock* BlockIROp, Ref CodeNode, Ref WideVal) {
    if (!ReducedPrecisionMode || CodeNode->GetUses() != 1) {
      return false;
    }
    bool IsZero = false;
    Ref Narrow = ExtractExactF32Source(IR, WideVal, IsZero);
    if (!Narrow || IsZero) {
      return false;
    }

    const uint32_t CodeOff = IR.WrapNode(CodeNode).NodeOffset;
    Ref ExtractNode = nullptr;
    Ref SignBfeNode = nullptr;
    Ref AbsBfeNode = nullptr;
    Ref SubNode = nullptr;
    Ref CondSubNode = nullptr;
    Ref OldMaskNode = nullptr;
    uint32_t ExtractOff = 0;
    uint32_t AbsOff = 0;
    uint32_t FoundExtractUses = 0;
    uint32_t FoundAbsUses = 0;

    auto It = IR.at(CodeNode);
    const auto End = IR.at(BlockIROp->Last);
    ++It;
    for (uint32_t Steps = 0; It != End && Steps < 24; ++It, ++Steps) {
      auto [Node, Op] = It();
      if (Op->Op == OP_GUESTOPCODE || IsBlockExit(Op->Op) || IsNonX87BarrierOp(Op)) {
        break;
      }

      if (!ExtractNode) {
        if (Op->Op == OP_VEXTRACTTOGPR && Op->Size == OpSize::i64Bit && Op->ElementSize == OpSize::i64Bit) {
          const auto* Ext = Op->C<IROp_VExtractToGPR>();
          if (Ext->Index == 0 && Ext->Vector.NodeOffset == CodeOff) {
            if (Node->GetUses() != 2) {
              return false;
            }
            ExtractNode = Node;
            ExtractOff = IR.WrapNode(ExtractNode).NodeOffset;
            continue;
          }
        }
        const uint8_t NumArgs = IR::GetArgs(Op->Op);
        for (uint8_t a = 0; a < NumArgs; ++a) {
          if (Op->Args[a].NodeOffset == CodeOff) {
            return false;
          }
        }
        continue;
      }

      const uint8_t NumArgs = IR::GetArgs(Op->Op);
      for (uint8_t a = 0; a < NumArgs; ++a) {
        if (Op->Args[a].NodeOffset == ExtractOff) {
          ++FoundExtractUses;
          if (Op->Op == OP_BFE && Op->Size == OpSize::i64Bit && a == IROp_Bfe::Src_Index) {
            const auto* Bfe = Op->C<IROp_Bfe>();
            if (Bfe->Width == 1 && Bfe->lsb == 63 && !SignBfeNode) {
              SignBfeNode = Node;
            } else if (Bfe->Width == 63 && Bfe->lsb == 0 && !AbsBfeNode && Node->GetUses() == 2) {
              AbsBfeNode = Node;
              AbsOff = IR.WrapNode(AbsBfeNode).NodeOffset;
            } else {
              return false;
            }
          } else {
            return false;
          }
        }
      }

      if (AbsBfeNode) {
        for (uint8_t a = 0; a < NumArgs; ++a) {
          if (Op->Args[a].NodeOffset == AbsOff) {
            ++FoundAbsUses;
            if (Op->Op == OP_SUBNZCV && Op->Size == OpSize::i64Bit && a == IROp_SubNZCV::Src1_Index && !SubNode) {
              const auto* Sub = Op->C<IROp_SubNZCV>();
              Ref MaskRef = IR.GetNode(Sub->Src2);
              const auto* MaskH = IR.GetOp<IROp_Header>(MaskRef);
              if (MaskH->Op == OP_CONSTANT && MaskH->C<IROp_Constant>()->Constant == 0x7FF0'0000'0000'0000ULL) {
                SubNode = Node;
                OldMaskNode = MaskRef;
              } else {
                return false;
              }
            } else if (Op->Op == OP_CONDSUBNZCV && Op->Size == OpSize::i64Bit && a == IROp_CondSubNZCV::Src1_Index && !CondSubNode) {
              const auto* CSub = Op->C<IROp_CondSubNZCV>();
              const auto* ZeroH = IR.GetOp<IROp_Header>(CSub->Src2);
              const bool IsZeroConst = (ZeroH->Op == OP_INLINECONSTANT && ZeroH->C<IROp_InlineConstant>()->Constant == 0) ||
                                       (ZeroH->Op == OP_CONSTANT && ZeroH->C<IROp_Constant>()->Constant == 0);
              if (CSub->Cond == CondClass::ULE && CSub->FalseNZCV == 0x8 && IsZeroConst) {
                CondSubNode = Node;
              } else {
                return false;
              }
            } else {
              return false;
            }
          }
        }
      }

      if (SignBfeNode && AbsBfeNode && SubNode && CondSubNode && FoundExtractUses == 2 && FoundAbsUses == 2) {
        IREmit->SetWriteCursorBefore(SubNode);
        Ref NewMaskNode = IREmit->_Constant(0x7F80'0000ULL);
        const auto FreshIR = IREmit->ViewIR();

        auto* ExtractOp = FreshIR.GetOp<IROp_VExtractToGPR>(ExtractNode);
        ExtractOp->Header.Size = OpSize::i32Bit;
        ExtractOp->Header.ElementSize = OpSize::i32Bit;
        IREmit->ReplaceNodeArgument(ExtractNode, IROp_VExtractToGPR::Vector_Index, Narrow);

        auto* SignBfeOp = FreshIR.GetOp<IROp_Bfe>(SignBfeNode);
        SignBfeOp->Header.Size = OpSize::i32Bit;
        SignBfeOp->lsb = 31;

        auto* AbsBfeOp = FreshIR.GetOp<IROp_Bfe>(AbsBfeNode);
        AbsBfeOp->Header.Size = OpSize::i32Bit;
        AbsBfeOp->Width = 31;

        auto* SubOp = FreshIR.GetOp<IROp_SubNZCV>(SubNode);
        SubOp->Header.Size = OpSize::i32Bit;
        IREmit->ReplaceNodeArgument(SubNode, IROp_SubNZCV::Src2_Index, NewMaskNode);

        auto* CondSubOp = FreshIR.GetOp<IROp_CondSubNZCV>(CondSubNode);
        CondSubOp->Header.Size = OpSize::i32Bit;

        if (OldMaskNode->GetUses() == 0) {
          IREmit->Remove(OldMaskNode);
        }

        IREmit->SetWriteCursor(CodeNode);
        DeferredDeadF32Ops.push_back({nullptr, WideVal, nullptr});
        return true;
      }
    }

    return false;
  }

  void CleanupDeferredDeadF32Ops(const IRListView& IR) {
    if (DeferredDeadF32Ops.empty()) {
      return;
    }
    fextl::vector<Ref> CandidateSrcs;
    CandidateSrcs.reserve(DeferredDeadF32Ops.size() * 2);
    for (const auto& Entry : DeferredDeadF32Ops) {
      if (Entry.WideOp && Entry.WideOp->GetUses() == 0) {
        IREmit->Remove(Entry.WideOp);
      }
      if (Entry.WideSrc0) {
        CandidateSrcs.push_back(Entry.WideSrc0);
      }
      if (Entry.WideSrc1) {
        CandidateSrcs.push_back(Entry.WideSrc1);
      }
    }
    DeferredDeadF32Ops.clear();

    std::sort(CandidateSrcs.begin(), CandidateSrcs.end());
    CandidateSrcs.erase(std::unique(CandidateSrcs.begin(), CandidateSrcs.end()), CandidateSrcs.end());
    for (Ref Src : CandidateSrcs) {
      if (Src->GetUses() != 0) {
        continue;
      }
      const auto* Hdr = IR.GetOp<IROp_Header>(Src);
      if (Hdr->Op == OP_FLOAT_FTOF && Hdr->Size == OpSize::i64Bit && Hdr->C<IROp_Float_FToF>()->SrcElementSize == OpSize::i32Bit) {
        IREmit->Remove(Src);
      } else if ((Hdr->Op == OP_VFNEG || Hdr->Op == OP_VFABS) && Hdr->Size == OpSize::i64Bit && Hdr->ElementSize == OpSize::i64Bit) {
        Ref Inner = IR.GetNode(Hdr->Args[0]);
        IREmit->Remove(Src);
        if (Inner->GetUses() == 0) {
          const auto* InnerHdr = IR.GetOp<IROp_Header>(Inner);
          if (InnerHdr->Op == OP_FLOAT_FTOF && InnerHdr->Size == OpSize::i64Bit && InnerHdr->C<IROp_Float_FToF>()->SrcElementSize == OpSize::i32Bit) {
            IREmit->Remove(Inner);
          }
        }
      }
    }
  }

  // Fast-path exact constant stores (`fldz`, `fld1`, exact binary32/64 constants):
  // bypasses FP conversion, FPR materialization, and F80 conversion helper calls.
  // Exact values convert identically under all four IEEE-754 rounding modes and
  // never raise invalid-operation exceptions.
  bool TryStoreExactConstantMem(const IRListView& IR, const IROp_StoreStackMem* Op, Ref StackNode) {
    Ref AddrNode = IR.GetNode(Op->Addr);
    Ref Offset = IR.GetNode(Op->Offset);
    OpSize Align = Op->Align;
    MemOffsetType OffsetType = Op->OffsetType;
    uint8_t OffsetScale = Op->OffsetScale;
    const OpSize StoreSize = Op->StoreSize;
    const auto* StackHdr = IR.GetOp<IROp_Header>(StackNode);

    if (StackHdr->Op == OP_LOADNAMEDVECTORCONSTANT) {
      const auto ConstIdx = StackHdr->C<IROp_LoadNamedVectorConstant>()->Constant;
      if (ConstIdx == NamedVectorConstant::NAMED_VECTOR_ZERO) {
        if (StoreSize == OpSize::i32Bit || StoreSize == OpSize::i64Bit) {
          IREmit->_StoreMemGPR(StoreSize, IREmit->_InlineConstant(0), AddrNode, Offset, Align, OffsetType, OffsetScale);
          return true;
        }
        if (StoreSize == OpSize::f80Bit && !Features.SupportsSVE()) {
          IREmit->_StoreMemGPR(OpSize::i64Bit, IREmit->_InlineConstant(0), AddrNode, Offset, Align, OffsetType, OffsetScale);
          F80SplitStoreUpperGPR_Helper(IR, Op, IREmit->_InlineConstant(0), AddrNode, Offset, OffsetType, OffsetScale);
          return true;
        }
      } else if (ConstIdx == NamedVectorConstant::NAMED_VECTOR_X87_ONE) {
        if (StoreSize == OpSize::i32Bit) {
          IREmit->_StoreMemGPR(OpSize::i32Bit, IREmit->_Constant(0x3F80'0000ULL), AddrNode, Offset, Align, OffsetType, OffsetScale);
          return true;
        }
        if (StoreSize == OpSize::i64Bit) {
          IREmit->_StoreMemGPR(OpSize::i64Bit, IREmit->_Constant(0x3FF0'0000'0000'0000ULL), AddrNode, Offset, Align, OffsetType, OffsetScale);
          return true;
        }
      }
      return false;
    }

    if (ReducedPrecisionMode && StackHdr->Op == OP_VCASTFROMGPR && StackHdr->Size == OpSize::i64Bit && StackHdr->ElementSize == OpSize::i64Bit) {
      Ref SrcRef = IR.GetNode(StackHdr->C<IROp_VCastFromGPR>()->Src);
      const auto* SrcHdr = IR.GetOp<IROp_Header>(SrcRef);
      if (SrcHdr->Op != OP_CONSTANT) {
        return false;
      }
      const uint64_t Val64 = SrcHdr->C<IROp_Constant>()->Constant;
      if (StoreSize == OpSize::i64Bit) {
        Ref StoreVal = (Val64 == 0) ? Ref(IREmit->_InlineConstant(0)) : SrcRef;
        IREmit->_StoreMemGPR(OpSize::i64Bit, StoreVal, AddrNode, Offset, Align, OffsetType, OffsetScale);
        return true;
      }
      if (StoreSize == OpSize::i32Bit) {
        const double D = std::bit_cast<double>(Val64);
        if (!std::isnan(D)) {
          const float F = static_cast<float>(D);
          if (static_cast<double>(F) == D && std::signbit(F) == std::signbit(D)) {
            const uint32_t Bits32 = std::bit_cast<uint32_t>(F);
            // Emit directly only when Bits32 materializes in <= 1 instruction (wzr or single movz).
            if (Bits32 == 0 || (Bits32 & 0xFFFFU) == 0 || (Bits32 >> 16) == 0) {
              Ref StoreVal = (Bits32 == 0) ? Ref(IREmit->_InlineConstant(0)) : Ref(IREmit->_Constant(Bits32));
              IREmit->_StoreMemGPR(OpSize::i32Bit, StoreVal, AddrNode, Offset, Align, OffsetType, OffsetScale);
              return true;
            }
          }
        }
        return false;
      }
      if (StoreSize == OpSize::f80Bit && !Features.SupportsSVE()) {
        if (Val64 == 0) {
          IREmit->_StoreMemGPR(OpSize::i64Bit, IREmit->_InlineConstant(0), AddrNode, Offset, Align, OffsetType, OffsetScale);
          F80SplitStoreUpperGPR_Helper(IR, Op, IREmit->_InlineConstant(0), AddrNode, Offset, OffsetType, OffsetScale);
          return true;
        }
        if (Val64 == 0x3FF0'0000'0000'0000ULL) {
          IREmit->_StoreMemGPR(OpSize::i64Bit, IREmit->_Constant(0x8000'0000'0000'0000ULL), AddrNode, Offset, Align, OffsetType, OffsetScale);
          F80SplitStoreUpperGPR_Helper(IR, Op, IREmit->_Constant(0x3FFFULL), AddrNode, Offset, OffsetType, OffsetScale);
          return true;
        }
      }
    }

    return false;
  }

  void StoreStackMem_Helper(const IRListView& IR, const IROp_StoreStackMem* Op, Ref StackNode) {
    LOGMAN_THROW_A_FMT(!ReducedPrecisionMode, "Full precision mode expected.");

    Ref AddrNode = IR.GetNode(Op->Addr);
    Ref Offset = IR.GetNode(Op->Offset);
    OpSize Align = Op->Align;
    MemOffsetType OffsetType = Op->OffsetType;
    uint8_t OffsetScale = Op->OffsetScale;

    // Normal Precision Mode
    switch (Op->StoreSize) {
    case OpSize::i32Bit:
    case OpSize::i64Bit: {
      Ref Converted = LookupStoreCvtCache(StackNode, Op->StoreSize);
      if (!Converted) {
        Converted = IREmit->_F80CVT(Op->StoreSize, StackNode);
        RecordStoreCvtCache(StackNode, Op->StoreSize, Converted);
      }
      IREmit->_StoreMemFPR(Op->StoreSize, Converted, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }

    case OpSize::f80Bit: {
      Store80BitToMem(IR, Op, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }
    default: ERROR_AND_DIE_FMT("Unsupported x87 size");
    }
  }

  // Performs a store to memory from a value the stack passed in as StackNode.
  // This is the version dealing with the reduced precision case.
  void StoreStackMem_Reduced_Helper(const IRListView& IR, const IROp_StoreStackMem* Op, Ref StackNode) {
    LOGMAN_THROW_A_FMT(ReducedPrecisionMode, "Reduced precision mode expected.");

    Ref AddrNode = IR.GetNode(Op->Addr);
    Ref Offset = IR.GetNode(Op->Offset);
    OpSize Align = Op->Align;
    MemOffsetType OffsetType = Op->OffsetType;
    uint8_t OffsetScale = Op->OffsetScale;

    switch (Op->StoreSize) {
    case OpSize::i32Bit: {
      Ref Converted = LookupStoreCvtCache(StackNode, OpSize::i32Bit);
      if (!Converted) {
        Converted = IREmit->_Float_FToF(OpSize::i32Bit, OpSize::i64Bit, StackNode);
        RecordStoreCvtCache(StackNode, OpSize::i32Bit, Converted);
      }
      IREmit->_StoreMemFPR(OpSize::i32Bit, Converted, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }
    case OpSize::i64Bit: {
      IREmit->_StoreMemFPR(OpSize::i64Bit, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }

    case OpSize::f80Bit: {
      Ref Converted = LookupStoreCvtCache(StackNode, OpSize::f80Bit);
      if (!Converted) {
        Converted = IREmit->_F80CVTTo(StackNode, OpSize::i64Bit);
        RecordStoreCvtCache(StackNode, OpSize::f80Bit, Converted);
      }
      Store80BitToMem(IR, Op, Converted, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }
    default: ERROR_AND_DIE_FMT("Unsupported x87 size");
    }
  }

  // Handles a Unary operation.
  // Takes the op we are handling, the Node for the reduced precision case and the node for the normal case.
  // Depending on the type of Op64, we might need to pass a couple of extra constant arguments, this happens
  // when VFOp64 is true.
  void HandleUnop(IROps Op64, bool VFOp64, IROps Op80);
  void HandleBinopValue(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, bool MarkDestValid, uint8_t StackOffset,
                        Ref ValueNode, bool Reverse = false);
  void HandleBinopStack(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, uint8_t StackOffset1, uint8_t StackOffset2,
                        bool Reverse = false);

  // Top Management Helpers
  /// Set the valid tag for Value as valid (if Valid is true), or invalid (if Valid is false).
  void SetX87ValidTag(uint8_t Offset, bool Valid);
  // Generates slow code to load/store a value from an offset from the top of the stack
  Ref LoadStackValueFromContext_Slow(uint8_t Offset = 0);
  Ref LoadStackValueAtOffset_Slow(uint8_t Offset = 0);
  void StoreStackValueAtOffset_Slow(Ref Value, uint8_t Offset = 0, bool SetValid = true);
  // Synchronizes the current simulated stack with the slow-path caches.
  void SynchronizeStackValues();
  // Moves us from the fast to the slow path if ShouldMigrate is true.
  void MigrateToSlowPathIf(bool ShouldMigrate);
  // Top Cache Management
  Ref GetTopWithCache_Slow(uint8_t Offset = 0);
  Ref GetOffsetTopAddressWithCache_Slow(uint8_t Offset);
  // Moves Top by Delta: 1 for a pop, -1 for a push
  void MoveTop_Slow(int8_t Delta);
  Ref GetX87ValidTag_Slow(uint8_t Offset);
  // Resets fields to initial values
  void Reset();

  Ref EmitLoadFromPin(uint32_t Pin) {
    return IREmit->_LoadRegister(PinnedFPRBase + Pin, RegClass::FPR, PinRegSize);
  }

  void EmitStoreToPin(uint32_t Pin, Ref Value) {
    Ref Store = IREmit->_StoreRegister(Value, PinRegSize);
    Store->Reg = PhysicalRegister(RegClass::FPRFixed, PinnedFPRBase + Pin).Raw;
  }

  void EmitFTWUpdate(uint8_t ValidMask, uint8_t InvalidMask, uint8_t EffValidMask, uint8_t EffInvalidMask);

  struct StackMemberInfo {
    constexpr StackMemberInfo() = default;
    constexpr StackMemberInfo(Ref Data)
      : StackDataNode(Data) { }
    constexpr StackMemberInfo(Ref Data, Ref Source, OpSize Size)
      : StackDataNode(Data)
      , Source({Size, Source}) { }
    Ref StackDataNode {}; // Reference to the data in the Stack.
                          // This is the source data node in the stack format, possibly converted to 64/80 bits.
    struct StackMemberData final {
      OpSize Size;
      Ref Node;
    };

    static const StackMemberInfo Invalid;

    // Tuple is only valid if we have information about the Source of the Stack Data Node.
    // In it's valid then OpSize is the original source size and Ref is the original source node.
    std::optional<StackMemberData> Source {};
  };

  // StackData needs to be always properly set to ensure it reflects the current state of the FPU.
  // This sync only makes sense while taking the fast path. Once in the slow path, we are syncing everything.

  // Index on vector is offset to top value at start of block
  // If slow path is true, then StackData is always empty.
  FixedSizeStack<StackMemberInfo> StackData;

  void InvalidateCaches();
  void InvalidateCachedRegs();

  // Path Migration helper management
  std::optional<StackMemberInfo> MigrateToSlowPath_IfInvalid(uint8_t Offset = 0);
  Ref LoadStackValue(uint8_t Offset = 0);
  void StoreStackValue(Ref Value, uint8_t Offset = 0, bool SetValid = false);
  void StackPop();

  // Cache for Constants
  // ConstantPool[i] has IREmit->_Constant(i);
  std::array<Ref, 8> ConstantPool {};
  Ref GetConstant(ssize_t Offset);
  Ref F80SignMaskCached {};

  struct StoreCvtCacheEntry {
    Ref SrcNode {};
    OpSize StoreSize {OpSize::iInvalid};
    Ref ConvertedNode {};
  };
  std::array<StoreCvtCacheEntry, 4> StoreCvtCache {};
  size_t StoreCvtCacheCursor {};

  struct F32NarrowCandidate {
    Ref WideOp {};
    IROps Op {};
    Ref WideSrc0 {};
    Ref NarrowSrc0 {};
    Ref WideSrc1 {};
    Ref NarrowSrc1 {};
    IROps Src0UnaryOp {OP_DUMMY};
    IROps Src1UnaryOp {OP_DUMMY};
    uint32_t Epoch {};
  };
  std::array<F32NarrowCandidate, 8> F32NarrowCandidates {};
  size_t F32NarrowCursor {};
  uint32_t RoundingEpoch {};

  struct DeferredDeadF32Entry {
    Ref WideOp {};
    Ref WideSrc0 {};
    Ref WideSrc1 {};
  };
  fextl::vector<DeferredDeadF32Entry> DeferredDeadF32Ops;

  // Difference of the current Top from the one in the context, modulo 8. Every position is calculated directly from the one in the
  // context, so that a block that ends with the same Top doesn't store it, and later blocks don't have to wait for it.
  uint8_t TopDelta {};

  // FNINIT fixes TOP at zero. Track the absolute TOP of the slow-path caches
  // until a state restore or block boundary invalidates them.
  std::optional<uint8_t> KnownTop;
  uint32_t KnownSlotOffset(uint8_t Offset) const {
    return MMBaseOffset() + ((*KnownTop + Offset) & 7) * sizeof(Core::CPUState::mm[0]);
  }

  std::array<bool, 8> FlushValuesPending {};
  bool FlushValidPending = false;
  enum class FlushMode { Sync, BlockExit, Deferred };
  void FlushCachedRegs(FlushMode Mode = FlushMode::Sync);
  void FlushExitPins(const std::array<int8_t, 8>& ExitSlotPin, uint8_t ExitWritePinsMask, uint8_t ExitInitPinsMask);

  bool HasEffectiveValidPending() const {
    if (!FlushValidPending) {
      return false;
    }
    uint8_t ValidMask = 0;
    uint8_t InvalidMask = 0;
    for (size_t i = 0; i < 8; ++i) {
      if (TopValidCache[i] == StackSlot::VALID) {
        ValidMask |= 1U << i;
      } else if (TopValidCache[i] == StackSlot::INVALID) {
        InvalidMask |= 1U << i;
      }
    }
    return ((ValidMask & ~ContextKnownValid) | (InvalidMask & ~ContextKnownInvalid)) != 0;
  }

  // Is there anything that the end of the block still has to store?
  bool HasPendingState() const {
    if (StackData.hasChanges() || TopDelta != 0 || HasEffectiveValidPending()) {
      return true;
    }
    return std::ranges::any_of(FlushValuesPending, [](bool Pending) { return Pending; });
  }

  Ref GetFTW();

  Ref FTWCached {};
  std::array<Ref, 8> TopOffsetCache {};
  std::array<Ref, 8> TopOffsetAddressCache {};
  std::array<Ref, 8> TopValueCache {};
  // Exact SSA Ref currently committed in CPUState::mm[(TOP + i) & 7] (nullptr if unknown).
  std::array<Ref, 8> ContextValueCache {};
  std::array<std::optional<StackMemberInfo::StackMemberData>, 8> TopSourceCache {};
  std::array<StackSlot, 8> TopValidCache {};

  // Known AbridgedFTW state currently committed in CPUState (indexed relative to current virtual TOP).
  uint8_t ContextKnownValid {};
  uint8_t ContextKnownInvalid {};

  // Active pinned FPR index (0..MaxPinnedFPRs-1) for each virtual stack slot, or -1 if unpinned.
  std::array<int8_t, 8> SlotPin {-1, -1, -1, -1, -1, -1, -1, -1};

  // Multi-block CFG analysis and planning helpers.
  void AnalyzeAndPlanMultiBlock(const IRListView& CurrentIR, uint32_t InitialBlockCount, fextl::vector<BlockLowerPlan>& Plans);
  void SummarizeBlock(const IRListView& CurrentIR, BlockSummary& B, uint32_t& MaxEstPeakFPR);
  void FindSCCLoops(fextl::vector<BlockSummary>& Blocks, const fextl::vector<uint32_t>& SuccTargets,
                    const fextl::vector<uint32_t>& ScopeBlocks, uint32_t ScopeID, fextl::vector<fextl::vector<uint32_t>>& Loops);
  void RunTagDataflow(fextl::vector<BlockSummary>& Blocks, const fextl::vector<uint32_t>& SuccTargets,
                      const fextl::vector<uint32_t>& PredSources, uint32_t InitialBlockCount);
  uint32_t SynthesizeLoopPreheader(fextl::vector<BlockSummary>& Blocks, fextl::vector<uint32_t>& SuccTargets, uint32_t HeaderID,
                                   uint32_t LoopID, uint8_t LiveInPinnedMask, const std::array<int8_t, 8>& CanonSlotToPin,
                                   uint8_t PreClearMask, int8_t KnownTopIn);
  void RetargetBlockEdge(const IRListView& CurrentIR, const BlockSummary& From, uint32_t Edge, Ref TargetNode);

  // Are we on the slow path?
  // On the slow path, TopDelta gives the current top. TopOffset is ignored.
  bool SlowPath = false;

  // Keeping IREmitter not to pass arguments around
  IREmitter* IREmit = nullptr;
};

inline const X87StackOptimization::StackMemberInfo X87StackOptimization::StackMemberInfo::Invalid {nullptr};

inline void X87StackOptimization::InvalidateCaches() {
  InvalidateCachedRegs();
  ConstantPool.fill(nullptr);
  F80SignMaskCached = nullptr;
  ClearStoreCvtCache();
}

inline void X87StackOptimization::InvalidateCachedRegs() {
  FlushCachedRegs();
  KnownTop.reset();
  FTWCached = {};
  TopOffsetCache.fill(nullptr);
  TopOffsetAddressCache.fill(nullptr);
  TopValueCache.fill(nullptr);
  ContextValueCache.fill(nullptr);
  TopSourceCache.fill(std::nullopt);
  TopValidCache.fill(StackSlot::UNUSED);
}

inline void X87StackOptimization::Reset() {
  SlowPath = false;
  StackData.clear();
  SlotPin.fill(-1);
  ContextKnownValid = 0;
  ContextKnownInvalid = 0;
  InvalidateCaches();
}

inline Ref X87StackOptimization::GetConstant(ssize_t Offset) {
  if (Offset < 0 || Offset >= static_cast<ssize_t>(X87StackOptimization::ConstantPool.size())) {
    // not dealt by pool
    return IREmit->_Constant(Offset);
  }
  if (ConstantPool[Offset] == nullptr) {
    ConstantPool[Offset] = IREmit->_Constant(Offset);
  }
  return ConstantPool[Offset];
}

inline void X87StackOptimization::MigrateToSlowPathIf(bool ShouldMigrate) {
  if (ShouldMigrate && !SlowPath) {
    SynchronizeStackValues();
    StackData.clear();
    SlowPath = true;
  }
}

inline Ref X87StackOptimization::GetTopWithCache_Slow(uint8_t Offset) {
  if (KnownTop) {
    return GetConstant((*KnownTop + Offset) & 7);
  }
  Ref& ContextTop = TopOffsetCache[-TopDelta & 7];
  if (!ContextTop) {
    ContextTop = IREmit->_LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
  }
  if (!TopOffsetCache[Offset]) {
    TopOffsetCache[Offset] = IREmit->_And(OpSize::i32Bit, IREmit->Add(OpSize::i32Bit, ContextTop, (TopDelta + Offset) & 7), GetConstant(7));
  }

  return TopOffsetCache[Offset];
}

inline Ref X87StackOptimization::GetOffsetTopAddressWithCache_Slow(uint8_t Offset) {
  if (TopOffsetAddressCache[Offset]) {
    return TopOffsetAddressCache[Offset];
  }

  Ref OffsetRef = GetTopWithCache_Slow(Offset);
  TopOffsetAddressCache[Offset] = IREmit->_FormContextAddress(OpSize::i64Bit, OffsetRef, 16);

  return TopOffsetAddressCache[Offset];
}

inline void X87StackOptimization::MoveTop_Slow(int8_t Delta) {
  const uint8_t Shift = static_cast<uint8_t>(Delta & 7);
  if (Shift == 0) {
    return;
  }
  const auto Rotate = [Shift](auto& Container) {
    std::rotate(Container.begin(), Container.begin() + Shift, Container.end());
  };
  Rotate(TopOffsetCache);
  Rotate(TopOffsetAddressCache);
  Rotate(TopValueCache);
  Rotate(ContextValueCache);
  Rotate(TopSourceCache);
  Rotate(FlushValuesPending);
  Rotate(TopValidCache);
  Rotate(SlotPin);
  ContextKnownValid = RotR8(ContextKnownValid, Shift);
  ContextKnownInvalid = RotR8(ContextKnownInvalid, Shift);
  TopDelta = (TopDelta + Shift) & 7;
  if (KnownTop) {
    KnownTop = (*KnownTop + Shift) & 7;
  }
}

inline Ref X87StackOptimization::GetFTW() {
  if (!FTWCached) {
    FTWCached = IREmit->_LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
  }
  return FTWCached;
}

inline void X87StackOptimization::SetX87ValidTag(uint8_t Offset, bool Valid) {
  TopValidCache[Offset] = Valid ? StackSlot::VALID : StackSlot::INVALID;
  FlushValidPending = true;
}

inline Ref X87StackOptimization::GetX87ValidTag_Slow(uint8_t Offset) {
  switch (TopValidCache[Offset]) {
  case StackSlot::UNUSED:
    if ((ContextKnownValid >> Offset) & 1) {
      return GetConstant(1);
    }
    if ((ContextKnownInvalid >> Offset) & 1) {
      return GetConstant(0);
    }
    return IREmit->_And(OpSize::i32Bit, IREmit->_Lshr(OpSize::i32Bit, GetFTW(), GetTopWithCache_Slow(Offset)), IREmit->_InlineConstant(1));
  case StackSlot::INVALID: return GetConstant(0);
  case StackSlot::VALID: return GetConstant(1);
  }
  return GetConstant(0);
}

inline Ref X87StackOptimization::LoadStackValueFromContext_Slow(uint8_t Offset) {
  auto Size = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  if (KnownTop) {
    return IREmit->_LoadContextFPR(Size, KnownSlotOffset(Offset));
  }
  OrderedNode* TopOffsetAddress = GetOffsetTopAddressWithCache_Slow(Offset);
  return IREmit->_LoadMemFPR(Size, TopOffsetAddress, IREmit->_InlineConstant(MMBaseOffset()), Size, MemOffsetType::SXTX, 1);
}

inline Ref X87StackOptimization::LoadStackValueAtOffset_Slow(uint8_t Offset) {
  if (!TopValueCache[Offset]) {
    if (SlotPin[Offset] >= 0) {
      TopValueCache[Offset] = EmitLoadFromPin(static_cast<uint32_t>(SlotPin[Offset]));
    } else {
      TopValueCache[Offset] = LoadStackValueFromContext_Slow(Offset);
      ContextValueCache[Offset] = TopValueCache[Offset];
    }
  }
  return TopValueCache[Offset];
}

inline void X87StackOptimization::StoreStackValueAtOffset_Slow(Ref Value, uint8_t Offset, bool SetValid) {
  TopValueCache[Offset] = Value;
  TopSourceCache[Offset] = std::nullopt;
  // Skip redundant mm[] writeback when an unpinned slot returns to the exact value already in memory.
  FlushValuesPending[Offset] = (SlotPin[Offset] >= 0) || (Value != ContextValueCache[Offset]);
  // mark it valid
  // In some cases we might already know it has been previously set as valid so we don't need to do it again
  if (SetValid) {
    SetX87ValidTag(Offset, true);
  }
}

inline std::optional<X87StackOptimization::StackMemberInfo> X87StackOptimization::MigrateToSlowPath_IfInvalid(uint8_t Offset) {
  if (SlowPath) {
    return {};
  }
  const auto& [Valid, StackMember] = StackData.top(Offset);
  MigrateToSlowPathIf(Valid != StackSlot::VALID);
  if (Valid == StackSlot::VALID) {
    return StackMember;
  }
  return {};
}

inline Ref X87StackOptimization::LoadStackValue(uint8_t Offset) {
  const auto& StackValue = MigrateToSlowPath_IfInvalid(Offset);
  return SlowPath ? LoadStackValueAtOffset_Slow(Offset) : StackValue->StackDataNode;
}

inline void X87StackOptimization::StoreStackValue(Ref Value, uint8_t Offset, bool SetValid) {
  if (SlowPath) {
    StoreStackValueAtOffset_Slow(Value, Offset, SetValid);
  } else {
    StackData.setTop(StackMemberInfo {Value}, Offset);
  }
}

inline void X87StackOptimization::StackPop() {
  if (SlowPath) {
    // Popped stack slots are empty and never need their dead value flushed back to mm[].
    SetX87ValidTag(0, false);
    FlushValuesPending[0] = false;
    TopValueCache[0] = nullptr;
    TopSourceCache[0] = std::nullopt;
    MoveTop_Slow(1);
  } else {
    StackData.pop();
  }
}

void X87StackOptimization::HandleUnop(IROps Op64, bool VFOp64, IROps Op80) {
  Ref St0 = LoadStackValue();
  Ref Value {};

  if (ReducedPrecisionMode) {
    if (VFOp64) {
      DeriveOp(Value, Op64, IREmit->_VFSqrt(OpSize::i64Bit, OpSize::i64Bit, St0));
      RecordF32NarrowCandidate(IREmit->ViewIR(), Value, Op64, St0, nullptr);
    } else {
      DeriveOp(Value, Op64, IREmit->_F64SIN(St0));
    }
  } else {
    DeriveOp(Value, Op80, IREmit->_F80SQRT(St0));
  }

  StoreStackValue(Value);
}

void X87StackOptimization::HandleBinopValue(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, bool MarkDestValid,
                                            uint8_t StackOffset, Ref ValueNode, bool Reverse) {
  LOGMAN_THROW_A_FMT(!Reverse || VFOp64, "There are no reverse operations using non VFOp64 ops");
  auto StackNode = LoadStackValue(StackOffset);

  Ref Node = {};
  if (ReducedPrecisionMode) {
    if (Op64 == OP_VFADD) {
      const auto View = IREmit->ViewIR();
      auto IsPosZeroF64 = [&](Ref R) -> bool {
        if (!R) {
          return false;
        }
        const auto* H = View.GetOp<IROp_Header>(R);
        return H->Op == OP_LOADNAMEDVECTORCONSTANT && H->C<IROp_LoadNamedVectorConstant>()->Constant == NAMED_VECTOR_ZERO;
      };
      auto IsNonNegZeroQuietF64 = [&](auto&& Self, Ref R, unsigned Depth) -> bool {
        if (!R || Depth == 0) {
          return false;
        }
        if (IsPosZeroF64(R)) {
          return true;
        }
        const auto* H = View.GetOp<IROp_Header>(R);
        if (H->Size != OpSize::i64Bit || H->ElementSize != OpSize::i64Bit) {
          return false;
        }
        if (H->Op == OP_VFMUL) {
          // x * x always has sign bit 0 (never -0.0, even on underflow in FE_DOWNWARD) and
          // quiets any SNaN, so (x * x) + (+0.0) is bit-identical to x * x in all rounding modes.
          const auto* Mul = H->C<IROp_VFMul>();
          return Mul->Vector1 == Mul->Vector2;
        }
        if (H->Op == OP_VFADD) {
          const auto* Add = H->C<IROp_VFAdd>();
          return Self(Self, View.GetNode(Add->Vector1), Depth - 1) && Self(Self, View.GetNode(Add->Vector2), Depth - 1);
        }
        return false;
      };
      if (IsPosZeroF64(ValueNode) && IsNonNegZeroQuietF64(IsNonNegZeroQuietF64, StackNode, 4)) {
        StoreStackValue(StackNode, DestStackOffset, MarkDestValid && StackOffset != DestStackOffset);
        return;
      }
      if (IsPosZeroF64(StackNode) && IsNonNegZeroQuietF64(IsNonNegZeroQuietF64, ValueNode, 4)) {
        StoreStackValue(ValueNode, DestStackOffset, MarkDestValid && StackOffset != DestStackOffset);
        return;
      }
    }

    if (Reverse) {
      DeriveOp(Node, Op64, IREmit->_VFAdd(OpSize::i64Bit, OpSize::i64Bit, ValueNode, StackNode));
      RecordF32NarrowCandidate(IREmit->ViewIR(), Node, Op64, ValueNode, StackNode);
    } else {
      if (VFOp64) {
        DeriveOp(Node, Op64, IREmit->_VFAdd(OpSize::i64Bit, OpSize::i64Bit, StackNode, ValueNode));
        RecordF32NarrowCandidate(IREmit->ViewIR(), Node, Op64, StackNode, ValueNode);
      } else {
        DeriveOp(Node, Op64, IREmit->_F64FPREM(StackNode, ValueNode));
      }
    }
  } else {
    if (Reverse) {
      DeriveOp(Node, Op80, IREmit->_F80Add(ValueNode, StackNode));
    } else {
      DeriveOp(Node, Op80, IREmit->_F80Add(StackNode, ValueNode));
    }
  }

  StoreStackValue(Node, DestStackOffset, MarkDestValid && StackOffset != DestStackOffset);
}

void X87StackOptimization::HandleBinopStack(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, uint8_t StackOffset1,
                                            uint8_t StackOffset2, bool Reverse) {
  auto StackNode = LoadStackValue(StackOffset2);
  HandleBinopValue(Op64, VFOp64, Op80, DestStackOffset, StackOffset2 != DestStackOffset, StackOffset1, StackNode, Reverse);
}

void X87StackOptimization::EmitFTWUpdate(uint8_t ValidMask, uint8_t InvalidMask, uint8_t EffValidMask, uint8_t EffInvalidMask) {
  if (!EffValidMask && !EffInvalidMask) {
    return;
  }

  Ref NewFTW = [&]() -> Ref {
    const uint8_t AllKnownMask = static_cast<uint8_t>(ValidMask | InvalidMask | ContextKnownValid | ContextKnownInvalid);
    if (AllKnownMask == 0xff) {
      const uint8_t FinalValidMask = static_cast<uint8_t>((ContextKnownValid & ~InvalidMask) | ValidMask);
      if (FinalValidMask == 0x00 || FinalValidMask == 0xff) {
        return GetConstant(FinalValidMask);
      }
      if (KnownTop) {
        return GetConstant(RotL8(FinalValidMask, *KnownTop));
      }
      // Every bit of AbridgedFTW is known relative to virtual TOP: compute RotateLeft8(FinalValidMask, Top) directly.
      if (std::popcount(FinalValidMask) == 1 &&
          (std::countr_zero(FinalValidMask) == 0 || TopOffsetCache[std::countr_zero(FinalValidMask)] != nullptr)) {
        const uint8_t BitIdx = std::countr_zero(FinalValidMask);
        return IREmit->_Lshl(OpSize::i32Bit, GetConstant(1), GetTopWithCache_Slow(BitIdx));
      }
      const uint32_t DupMask = static_cast<uint32_t>(FinalValidMask) | (static_cast<uint32_t>(FinalValidMask) << 8);
      Ref Shifted = IREmit->_Lshl(OpSize::i32Bit, GetConstant(DupMask), GetTopWithCache_Slow());
      return IREmit->_Bfe(OpSize::i32Bit, 8, 8, Shifted);
    } else {
      Ref CurFTW = GetFTW();
      const bool SingleValidFast = std::popcount(EffValidMask) == 1 &&
                                   (std::countr_zero(EffValidMask) == 0 || TopOffsetCache[std::countr_zero(EffValidMask)] != nullptr);
      const bool SingleInvalidFast = std::popcount(EffInvalidMask) == 1 &&
                                     (std::countr_zero(EffInvalidMask) == 0 || TopOffsetCache[std::countr_zero(EffInvalidMask)] != nullptr);

      if (EffValidMask && EffInvalidMask && !(SingleValidFast && SingleInvalidFast)) {
        // Pack DupValid in [15:0] and DupKeep (~EffInvalidMask duplicated) in [47:32] so one
        // 64-bit shift by Top (in [0, 7]) computes both rotated masks in bits [15:8] and [47:40].
        const uint64_t DupValid = static_cast<uint64_t>(EffValidMask) | (static_cast<uint64_t>(EffValidMask) << 8);
        const uint64_t Keep8 = static_cast<uint64_t>(static_cast<uint8_t>(~EffInvalidMask));
        const uint64_t DupKeep = Keep8 | (Keep8 << 8);
        const uint64_t Packed = DupValid | (DupKeep << 32);
        Ref Shifted = IREmit->_Lshl(OpSize::i64Bit, IREmit->_Constant(Packed), GetTopWithCache_Slow());
        CurFTW = IREmit->_Orlshr(OpSize::i64Bit, CurFTW, Shifted, 8);
        CurFTW = IREmit->_AndShift(OpSize::i64Bit, CurFTW, Shifted, ShiftType::LSR, 40);
        return CurFTW;
      }

      if (SingleValidFast) {
        const uint8_t BitIdx = std::countr_zero(EffValidMask);
        Ref RegMask = IREmit->_Lshl(OpSize::i32Bit, GetConstant(1), GetTopWithCache_Slow(BitIdx));
        CurFTW = IREmit->_Or(OpSize::i32Bit, CurFTW, RegMask);
      } else if (EffValidMask) {
        // Duplicate the 8-bit mask across bits [15:0]; shifting left by Top (in [0, 7])
        // places RotateLeft8(EffValidMask, Top) in bits [15:8], folded into ORR via LSR #8.
        const uint32_t DupMask = static_cast<uint32_t>(EffValidMask) | (static_cast<uint32_t>(EffValidMask) << 8);
        Ref Shifted = IREmit->_Lshl(OpSize::i32Bit, GetConstant(DupMask), GetTopWithCache_Slow());
        CurFTW = IREmit->_Orlshr(OpSize::i32Bit, CurFTW, Shifted, 8);
      }

      if (SingleInvalidFast) {
        const uint8_t BitIdx = std::countr_zero(EffInvalidMask);
        Ref RegMask = IREmit->_Lshl(OpSize::i32Bit, GetConstant(1), GetTopWithCache_Slow(BitIdx));
        CurFTW = IREmit->_Andn(OpSize::i32Bit, CurFTW, RegMask);
      } else if (EffInvalidMask) {
        // Duplicate ~EffInvalidMask across bits [15:0]; shifting left by Top (in [0, 7])
        // places RotateLeft8(~EffInvalidMask, Top) in bits [15:8], folded into AND via LSR #8.
        const uint32_t Keep8 = static_cast<uint32_t>(static_cast<uint8_t>(~EffInvalidMask));
        const uint32_t DupKeep = Keep8 | (Keep8 << 8);
        Ref Shifted = IREmit->_Lshl(OpSize::i32Bit, GetConstant(DupKeep), GetTopWithCache_Slow());
        CurFTW = IREmit->_AndShift(OpSize::i32Bit, CurFTW, Shifted, ShiftType::LSR, 8);
      }
      return CurFTW;
    }
  }();

  IREmit->_StoreContextGPR(OpSize::i8Bit, NewFTW, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
  FTWCached = NewFTW;
}

void X87StackOptimization::FlushExitPins(const std::array<int8_t, 8>& ExitSlotPin, uint8_t ExitWritePinsMask, uint8_t ExitInitPinsMask) {
  if (!ExitWritePinsMask && !ExitInitPinsMask) {
    return;
  }

  uint8_t WrittenMask = 0;

  // Emit StoreRegister for already-computed dirty pinned slots FIRST (before any LoadMem/StoreMem),
  // so RegisterAllocationPass hoists the SRA preference into the producing op with zero movs.
  for (size_t i = 0; i < 8; ++i) {
    const int8_t Pin = ExitSlotPin[i];
    if (Pin < 0) {
      continue;
    }
    const uint8_t PinBit = static_cast<uint8_t>(1U << Pin);
    if ((ExitWritePinsMask & PinBit) && FlushValuesPending[i] && TopValueCache[i]) {
      EmitStoreToPin(static_cast<uint32_t>(Pin), TopValueCache[i]);
      WrittenMask |= PinBit;
    }
  }

  // Initialize any pinned slots required by successors that were not written in this block
  // (used by natural loop preheaders and acyclic region entry blocks).
  if (ExitInitPinsMask & ~WrittenMask) {
    for (size_t i = 0; i < 8; ++i) {
      const int8_t Pin = ExitSlotPin[i];
      if (Pin < 0) {
        continue;
      }
      const uint8_t PinBit = static_cast<uint8_t>(1U << Pin);
      if ((ExitInitPinsMask & PinBit) && !(WrittenMask & PinBit)) {
        Ref Val = TopValueCache[i] ? TopValueCache[i] : LoadStackValueFromContext_Slow(static_cast<uint8_t>(i));
        EmitStoreToPin(static_cast<uint32_t>(Pin), Val);
        WrittenMask |= PinBit;
      }
    }
  }
}

void X87StackOptimization::FlushCachedRegs(FlushMode Mode) {
  if (Mode == FlushMode::Deferred) {
    TopDelta = 0;
    FlushValuesPending.fill(false);
    FlushValidPending = false;
    return;
  }

  if (TopDelta != 0) {
    IREmit->_StoreContextGPR(OpSize::i8Bit, GetTopWithCache_Slow(), offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
    TopDelta = 0;
  }

  auto Size = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  for (size_t i = 0; i < FlushValuesPending.size(); i++) {
    if (FlushValuesPending[i]) {
      if (!TopValueCache[i] && SlotPin[i] >= 0) {
        // Deferred dirty pinned value written in an earlier block of an acyclic region and
        // never read in this leaf exit block: materialize from the pinned register before flushing.
        TopValueCache[i] = EmitLoadFromPin(static_cast<uint32_t>(SlotPin[i]));
      }
      // At explicit sync points keep the ToContext store, which closes the
      // memory-forwarding and pairing windows before a faultable guest store.
      if (KnownTop && Mode == FlushMode::BlockExit) {
        IREmit->_StoreContextFPR(Size, TopValueCache[i], KnownSlotOffset(i));
      } else {
        OrderedNode* TopOffsetAddress = GetOffsetTopAddressWithCache_Slow(i);
        IREmit->_StoreMem(RegClass::FPR, Size, TopValueCache[i], TopOffsetAddress, IREmit->_InlineConstant(MMBaseOffset()), Size,
                          MemOffsetType::SXTX, 1, true);
      }
      ContextValueCache[i] = TopValueCache[i];
      FlushValuesPending[i] = false;
    }
  }

  if (FlushValidPending) {
    uint8_t ValidMask = 0;
    uint8_t InvalidMask = 0;
    for (auto It = TopValidCache.rbegin(); It != TopValidCache.rend(); It++) {
      ValidMask <<= 1;
      InvalidMask <<= 1;
      if (*It == StackSlot::VALID) {
        ValidMask |= 1;
      } else if (*It == StackSlot::INVALID) {
        InvalidMask |= 1;
      }
    }

    const uint8_t EffValidMask = static_cast<uint8_t>(ValidMask & ~ContextKnownValid);
    const uint8_t EffInvalidMask = static_cast<uint8_t>(InvalidMask & ~ContextKnownInvalid);

    EmitFTWUpdate(ValidMask, InvalidMask, EffValidMask, EffInvalidMask);

    ContextKnownValid = static_cast<uint8_t>((ContextKnownValid & ~InvalidMask) | ValidMask);
    ContextKnownInvalid = static_cast<uint8_t>((ContextKnownInvalid & ~ValidMask) | InvalidMask);
    FlushValidPending = false;
  }
}

// Synchronizes StackData into the slow-path caches without eagerly emitting TOP loads
// when the fast-path stack has no changes.
void X87StackOptimization::SynchronizeStackValues() {
  if (SlowPath) {
    return;
  }

  const uint8_t ValidMask = StackData.getValidMask();
  const uint8_t InvalidMask = StackData.getInvalidMask();
  if (!StackData.hasChanges() && InvalidMask == 0) {
    return;
  }

  // The new top is the original top minus the recorded top offset.
  MoveTop_Slow(-StackData.TopOffset);
  StackData.TopOffset = 0;

  // Transfer live fast-path stack values and source metadata to the slow-path cache.
  for (size_t i = 0; i < StackData.size; ++i) {
    const auto& [Valid, StackMember] = StackData.top(i);

    if (Valid == StackSlot::VALID) {
      StoreStackValueAtOffset_Slow(StackMember.StackDataNode, i, false);
      TopSourceCache[i] = StackMember.Source;
    }
  }

  if (ValidMask || InvalidMask) {
    uint8_t V = ValidMask;
    uint8_t Inv = InvalidMask;
    for (auto& Elem : TopValidCache) {
      Elem = (V & 1) ? StackSlot::VALID : ((Inv & 1) ? StackSlot::INVALID : StackSlot::UNUSED);
      V >>= 1;
      Inv >>= 1;
    }
    FlushValidPending = true;
  }
}

void X87StackOptimization::SummarizeBlock(const IRListView& CurrentIR, BlockSummary& B, uint32_t& MaxEstPeakFPR) {
  uint8_t CurDelta = 0;
  uint8_t WrittenMask = 0;
  uint8_t ReadBeforeWriteMask = 0;
  uint8_t ValidMask = 0;
  uint8_t InvalidMask = 0;
  uint8_t TouchedMask = 0;
  uint8_t TagDeadGen = 0;
  uint8_t TagReadBeforeWrite = 0;

  // Post-barrier state (mirrors main state until a barrier, then tracks post-barrier suffix).
  uint8_t PostDelta = 0;
  uint8_t PostValid = 0;
  uint8_t PostInvalid = 0;
  bool PostKnownAllInvalid = false;

  auto SlotOf = [&](uint8_t Offset) -> uint8_t {
    return static_cast<uint8_t>((CurDelta + Offset) & 7);
  };
  auto PostSlotOf = [&](uint8_t Offset) -> uint8_t {
    return static_cast<uint8_t>((PostDelta + Offset) & 7);
  };

  auto MarkRead = [&](uint8_t Offset) {
    if (!B.HasBarrier) {
      const uint8_t S = SlotOf(Offset);
      const uint8_t Bit = static_cast<uint8_t>(1U << S);
      TouchedMask |= Bit;
      if (!(WrittenMask & Bit)) {
        ReadBeforeWriteMask |= Bit;
      }
    }
  };

  auto MarkWrite = [&](uint8_t Offset, bool SetValid) {
    if (!B.HasBarrier) {
      const uint8_t S = SlotOf(Offset);
      const uint8_t Bit = static_cast<uint8_t>(1U << S);
      TouchedMask |= Bit;
      WrittenMask |= Bit;
      if (SetValid) {
        ValidMask |= Bit;
        InvalidMask &= ~Bit;
        if (!(TagReadBeforeWrite & Bit)) {
          TagDeadGen |= Bit;
        }
      }
    }
    if (SetValid) {
      const uint8_t PS = PostSlotOf(Offset);
      const uint8_t PBit = static_cast<uint8_t>(1U << PS);
      PostValid |= PBit;
      PostInvalid &= ~PBit;
    }
  };

  auto MarkInvalidate = [&](uint8_t Offset) {
    if (!B.HasBarrier) {
      const uint8_t S = SlotOf(Offset);
      const uint8_t Bit = static_cast<uint8_t>(1U << S);
      TouchedMask |= Bit;
      WrittenMask &= ~Bit;
      ValidMask &= ~Bit;
      InvalidMask |= Bit;
      if (!(TagReadBeforeWrite & Bit)) {
        TagDeadGen |= Bit;
      }
    }
    const uint8_t PS = PostSlotOf(Offset);
    const uint8_t PBit = static_cast<uint8_t>(1U << PS);
    PostValid &= ~PBit;
    PostInvalid |= PBit;
  };

  auto MarkPush = [&]() {
    CurDelta = static_cast<uint8_t>((CurDelta + 7) & 7);
    PostDelta = static_cast<uint8_t>((PostDelta + 7) & 7);
    MarkWrite(0, true);
  };

  auto MarkPop = [&]() {
    MarkInvalidate(0);
    CurDelta = static_cast<uint8_t>((CurDelta + 1) & 7);
    PostDelta = static_cast<uint8_t>((PostDelta + 1) & 7);
  };

  auto MarkTagRead = [&](uint8_t Offset) {
    if (!B.HasBarrier) {
      const uint8_t S = SlotOf(Offset);
      const uint8_t Bit = static_cast<uint8_t>(1U << S);
      TouchedMask |= Bit;
      if (!((ValidMask | InvalidMask) & Bit)) {
        TagReadBeforeWrite |= Bit;
      }
    }
  };

  auto ResetBarrier = [&](bool IsInitStack) {
    B.HasBarrier = true;
    PostDelta = 0;
    PostValid = 0;
    PostInvalid = IsInitStack ? 0xFF : 0;
    PostKnownAllInvalid = IsInitStack;
  };

  uint32_t RawOpCount = 0;
  uint32_t GuestOpcodeCount = 0;
  uint64_t LastGuestEntryOffset = ~0ULL;
  bool HasForbiddenUnrollOp = false;
  uint32_t BlockFPRDefs = 0;
  uint32_t CurX87Live = 0;
  uint32_t MaxX87Live = 0;

  for (auto [CodeNode, IROp] : CurrentIR.GetCode(B.Node)) {
    const IROps Op = IROp->Op;
    if (Op == OP_BEGINBLOCK || Op == OP_ENDBLOCK) {
      continue;
    }

    if (IsBlockExit(Op)) {
      B.Terminator = CodeNode;
      if (Op == OP_EXITFUNCTION || Op == OP_BREAK || Op == OP_CALLBACKRETURN || Op == OP_SYSCALL || Op == OP_THUNK) {
        B.HasExternalExit = true;
        if (Op != OP_EXITFUNCTION) {
          ResetBarrier(false);
        }
      }
      continue;
    }

    ++RawOpCount;
    if (Op == OP_GUESTOPCODE) {
      const auto* GuestOp = IROp->C<IROp_GuestOpcode>();
      if (GuestOp->LeaveAtOnce) {
        B.HasLeaveAtOnce = true;
      }
      const uint64_t GuestOff = static_cast<uint64_t>(GuestOp->GuestEntryOffset);
      if (GuestOff != LastGuestEntryOffset) {
        LastGuestEntryOffset = GuestOff;
        ++GuestOpcodeCount;
      }
    }

    if (IsForbiddenInLoopUnrollBody(IROp, ReducedPrecisionMode)) {
      HasForbiddenUnrollOp = true;
    }

    if (IsGuestStoreOp(IROp)) {
      ++B.GuestStoreCount;
    }

    // Conservatively count FPR-producing ops (excluding fixed-register loads) to bound dynamic FPR pressure.
    if (GetHasDest(Op) && Op != OP_LOADREGISTER && Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET && !LoweredX87(Op)) {
      const RegClass RC = GetRegClass(Op);
      if (RC == RegClass::FPR) {
        ++BlockFPRDefs;
      } else if (RC == RegClass::Complex) {
        if ((Op == OP_LOADMEM && IROp->C<IROp_LoadMem>()->Class == RegClass::FPR) ||
            (Op == OP_LOADMEMTSO && IROp->C<IROp_LoadMemTSO>()->Class == RegClass::FPR) ||
            (Op == OP_LOADCONTEXT && IROp->C<IROp_LoadContext>()->Class == RegClass::FPR) ||
            (Op == OP_LOADCONTEXTINDEXED && IROp->C<IROp_LoadContextIndexed>()->Class == RegClass::FPR)) {
          ++BlockFPRDefs;
        }
      }
    }

    if (!LoweredX87(Op)) {
      if (IsNonX87BarrierOp(IROp)) {
        ResetBarrier(false);
      }
      continue;
    }

    B.HasX87Ops = true;

    switch (Op) {
    case OP_F80ADDSTACK: {
      const auto* X = IROp->C<IROp_F80AddStack>();
      MarkRead(X->SrcStack2);
      MarkRead(X->SrcStack1);
      MarkWrite(X->SrcStack1, false);
      break;
    }
    case OP_F80SUBSTACK: {
      const auto* X = IROp->C<IROp_F80SubStack>();
      MarkRead(X->SrcStack2);
      MarkRead(X->SrcStack1);
      MarkWrite(X->DstStack, X->SrcStack2 != X->DstStack && X->SrcStack1 != X->DstStack);
      break;
    }
    case OP_F80MULSTACK: {
      const auto* X = IROp->C<IROp_F80MulStack>();
      MarkRead(X->SrcStack2);
      MarkRead(X->SrcStack1);
      MarkWrite(X->SrcStack1, false);
      break;
    }
    case OP_F80DIVSTACK: {
      const auto* X = IROp->C<IROp_F80DivStack>();
      MarkRead(X->SrcStack2);
      MarkRead(X->SrcStack1);
      MarkWrite(X->DstStack, X->SrcStack2 != X->DstStack && X->SrcStack1 != X->DstStack);
      break;
    }
    case OP_F80FPREMSTACK:
    case OP_F80FPREM1STACK:
    case OP_F80SCALESTACK:
      MarkRead(1);
      MarkRead(0);
      MarkWrite(0, false);
      break;
    case OP_F80FYL2XSTACK:
    case OP_F80FYL2XP1STACK:
    case OP_F80ATANSTACK:
      MarkRead(1);
      MarkRead(0);
      MarkWrite(1, false);
      MarkPop();
      if (CurX87Live > 0) {
        --CurX87Live;
      }
      break;
    case OP_F80ADDVALUE: {
      const auto* X = IROp->C<IROp_F80AddValue>();
      MarkRead(X->SrcStack);
      MarkWrite(0, X->SrcStack != 0);
      break;
    }
    case OP_F80SUBRVALUE:
    case OP_F80SUBVALUE: {
      const auto* X = IROp->C<IROp_F80SubValue>();
      MarkRead(X->SrcStack);
      MarkWrite(0, X->SrcStack != 0);
      break;
    }
    case OP_F80DIVRVALUE:
    case OP_F80DIVVALUE: {
      const auto* X = IROp->C<IROp_F80DivValue>();
      MarkRead(X->SrcStack);
      MarkWrite(0, X->SrcStack != 0);
      break;
    }
    case OP_F80MULVALUE: {
      const auto* X = IROp->C<IROp_F80MulValue>();
      MarkRead(X->SrcStack);
      MarkWrite(0, X->SrcStack != 0);
      break;
    }
    case OP_F80SQRTSTACK:
    case OP_F80SINSTACK:
    case OP_F80COSSTACK:
    case OP_F80F2XM1STACK:
    case OP_F80STACKCHANGESIGN:
    case OP_F80STACKABS:
    case OP_F80ROUNDSTACK:
      MarkRead(0);
      MarkWrite(0, false);
      break;
    case OP_F80PTANSTACK:
    case OP_F80SINCOSSTACK:
      MarkRead(0);
      MarkWrite(0, false);
      MarkPush();
      MaxX87Live = std::max(MaxX87Live, ++CurX87Live);
      break;
    case OP_INITSTACK:
      ResetBarrier(true);
      CurX87Live = 0;
      break;
    case OP_INVALIDATESTACK: {
      const auto* X = IROp->C<IROp_ReadStackValue>();
      if (X->StackLocation != 0xff) {
        MarkInvalidate(X->StackLocation);
      } else {
        for (uint8_t i = 0; i < 8; ++i) {
          MarkInvalidate(i);
        }
        CurX87Live = 0;
      }
      break;
    }
    case OP_PUSHSTACK:
      MarkPush();
      MaxX87Live = std::max(MaxX87Live, ++CurX87Live);
      break;
    case OP_COPYPUSHSTACK: {
      const auto* X = IROp->C<IROp_CopyPushStack>();
      MarkRead(X->StackLocation);
      MarkPush();
      MaxX87Live = std::max(MaxX87Live, ++CurX87Live);
      break;
    }
    case OP_READSTACKVALUE: {
      const auto* X = IROp->C<IROp_ReadStackValue>();
      MarkRead(X->StackLocation);
      break;
    }
    case OP_STACKVALIDTAG: {
      const auto* X = IROp->C<IROp_StackValidTag>();
      MarkTagRead(X->StackLocation);
      break;
    }
    case OP_STORESTACKMEM: MarkRead(0); break;
    case OP_STORESTACKTOSTACK: {
      const auto* X = IROp->C<IROp_StoreStackToStack>();
      if (X->StackLocation != 0) {
        MarkRead(0);
        MarkWrite(X->StackLocation, true);
      } else {
        if (!B.HasBarrier) {
          const uint8_t S = SlotOf(0);
          const uint8_t Bit = static_cast<uint8_t>(1U << S);
          TouchedMask |= Bit;
          ValidMask |= Bit;
          InvalidMask &= ~Bit;
          if (!(TagReadBeforeWrite & Bit)) {
            TagDeadGen |= Bit;
          }
        }
        const uint8_t PS = PostSlotOf(0);
        const uint8_t PBit = static_cast<uint8_t>(1U << PS);
        PostValid |= PBit;
        PostInvalid &= ~PBit;
      }
      break;
    }
    case OP_POPSTACKDESTROY:
      MarkPop();
      if (CurX87Live > 0) {
        --CurX87Live;
      }
      break;
    case OP_F80STACKXCHANGE: {
      const auto* X = IROp->C<IROp_F80StackXchange>();
      if (X->SrcStack != 0) {
        MarkRead(0);
        MarkRead(X->SrcStack);
        MarkWrite(0, true);
        MarkWrite(X->SrcStack, true);
      }
      break;
    }
    case OP_F80CMPSTACK: {
      const auto* X = IROp->C<IROp_F80CmpStack>();
      MarkRead(0);
      MarkRead(X->SrcStack);
      break;
    }
    case OP_F80STACKTEST: {
      const auto* X = IROp->C<IROp_F80StackTest>();
      MarkRead(X->SrcStack);
      break;
    }
    case OP_F80CMPVALUE: MarkRead(0); break;
    case OP_SYNCSTACKTOSLOW:
    case OP_STACKFORCESLOW: ResetBarrier(false); break;
    case OP_READSTACKTOP: break;
    case OP_INCSTACKTOP:
      CurDelta = static_cast<uint8_t>((CurDelta + 1) & 7);
      PostDelta = static_cast<uint8_t>((PostDelta + 1) & 7);
      break;
    case OP_DECSTACKTOP:
      CurDelta = static_cast<uint8_t>((CurDelta + 7) & 7);
      PostDelta = static_cast<uint8_t>((PostDelta + 7) & 7);
      break;
    case OP_F80VBSLSTACK: {
      const auto* X = IROp->C<IROp_F80VBSLStack>();
      MarkRead(X->SrcStack1);
      MarkRead(X->SrcStack2);
      MarkWrite(0, X->SrcStack1 != 0 && X->SrcStack2 != 0);
      break;
    }
    default: ResetBarrier(false); break;
    }
  }

  B.NetDelta = CurDelta;
  B.SlotReadBeforeWriteMask = ReadBeforeWriteMask;
  B.SlotWrittenMask = WrittenMask;
  B.SlotFinalValidMask = ValidMask;
  B.SlotFinalInvalidMask = InvalidMask;
  B.SlotTouchedMask = TouchedMask;
  B.TagDeadGen = TagDeadGen;
  B.TagDeadKeep = (B.HasBarrier || B.HasExternalExit) ? 0 : static_cast<uint8_t>(~TagReadBeforeWrite);
  B.EndsWithInitStack = PostKnownAllInvalid;
  B.PostBarrierValidMask = PostValid;
  B.PostBarrierInvalidMask = PostInvalid;
  B.PostBarrierNetDelta = PostDelta;

  // Check if LoopUnrollPass could unroll this block if no context-address op is emitted in it.
  if (B.Terminator && B.Op->GuestEntryOffset != 0 && !HasForbiddenUnrollOp && RawOpCount <= 96 && GuestOpcodeCount <= 16) {
    const auto* TermHdr = CurrentIR.GetOp<IROp_Header>(B.Terminator);
    if (TermHdr->Op == OP_CONDJUMP) {
      const auto* CJ = TermHdr->C<IROp_CondJump>();
      const bool TrueSelf = CurrentIR.GetNode(CJ->TrueBlock) == B.Node;
      const bool FalseSelf = CurrentIR.GetNode(CJ->FalseBlock) == B.Node;
      if ((TrueSelf != FalseSelf) && IsSupportedLoopUnrollCond(CJ->Cond)) {
        B.MayBeUnrolledIfNoContextAddr = true;
      }
    }
  }

  // Conservative per-block dynamic FPR pressure bound: cap local FPR defs + x87 live depth + 2 slack.
  const uint32_t EstPressure = std::min<uint32_t>(BlockFPRDefs, 6U) + std::min<uint32_t>(MaxX87Live, 4U) + 2U;
  B.EstPeakFPR = static_cast<uint8_t>(std::min<uint32_t>(EstPressure, 32U));
  MaxEstPeakFPR = std::max(MaxEstPeakFPR, static_cast<uint32_t>(B.EstPeakFPR));
}

void X87StackOptimization::FindSCCLoops(fextl::vector<BlockSummary>& Blocks, const fextl::vector<uint32_t>& SuccTargets,
                                        const fextl::vector<uint32_t>& ScopeBlocks, uint32_t ScopeID,
                                        fextl::vector<fextl::vector<uint32_t>>& Loops) {
  for (uint32_t ID : ScopeBlocks) {
    Blocks[ID].Scope = ScopeID;
    Blocks[ID].TarjanIndex = 0;
    Blocks[ID].TarjanLowLink = 0;
    Blocks[ID].OnStack = false;
  }

  fextl::vector<uint32_t> SCCStack;
  struct Frame {
    uint32_t ID;
    uint32_t Edge;
  };
  fextl::vector<Frame> CallStack;
  uint32_t NextIndex = 1;

  for (uint32_t Root : ScopeBlocks) {
    if (Blocks[Root].TarjanIndex != 0) {
      continue;
    }

    Blocks[Root].TarjanIndex = Blocks[Root].TarjanLowLink = NextIndex++;
    Blocks[Root].OnStack = true;
    SCCStack.push_back(Root);
    CallStack.push_back({Root, 0});

    while (!CallStack.empty()) {
      auto& F = CallStack.back();
      const uint32_t U = F.ID;
      if (F.Edge < Blocks[U].NumSuccs) {
        const uint32_t V = SuccTargets[Blocks[U].SuccBegin + F.Edge++];
        if (V >= Blocks.size() || Blocks[V].Scope != ScopeID) {
          continue;
        }
        if (Blocks[V].TarjanIndex == 0) {
          Blocks[V].TarjanIndex = Blocks[V].TarjanLowLink = NextIndex++;
          Blocks[V].OnStack = true;
          SCCStack.push_back(V);
          CallStack.push_back({V, 0});
        } else if (Blocks[V].OnStack) {
          Blocks[U].TarjanLowLink = std::min(Blocks[U].TarjanLowLink, Blocks[V].TarjanIndex);
        }
        continue;
      }

      CallStack.pop_back();
      if (!CallStack.empty()) {
        const uint32_t Parent = CallStack.back().ID;
        Blocks[Parent].TarjanLowLink = std::min(Blocks[Parent].TarjanLowLink, Blocks[U].TarjanLowLink);
      }

      if (Blocks[U].TarjanLowLink == Blocks[U].TarjanIndex) {
        fextl::vector<uint32_t> Comp;
        while (true) {
          const uint32_t W = SCCStack.back();
          SCCStack.pop_back();
          Blocks[W].OnStack = false;
          Comp.push_back(W);
          if (W == U) {
            break;
          }
        }

        bool IsLoop = Comp.size() > 1;
        if (!IsLoop) {
          for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
            if (SuccTargets[Blocks[U].SuccBegin + e] == U) {
              IsLoop = true;
              break;
            }
          }
        }
        if (IsLoop) {
          std::reverse(Comp.begin(), Comp.end());
          Loops.push_back(std::move(Comp));
        }
      }
    }
  }
}

void X87StackOptimization::RunTagDataflow(fextl::vector<BlockSummary>& Blocks, const fextl::vector<uint32_t>& SuccTargets,
                                          const fextl::vector<uint32_t>& PredSources, uint32_t InitialBlockCount) {
  // 1) Backward TagDeadIn / TagDeadOut dataflow (greatest fixed point).
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    Blocks[ID].TagDeadOut = 0;
    Blocks[ID].TagDeadIn = Blocks[ID].TagDeadGen;
  }

  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (uint32_t ID = InitialBlockCount; ID-- > 0;) {
      auto& B = Blocks[ID];
      uint8_t DeadOut = 0;
      if (!B.HasExternalExit && !B.HasBarrier && B.NumSuccs > 0) {
        DeadOut = 0xFF;
        for (uint32_t e = 0; e < B.NumSuccs; ++e) {
          const uint32_t S = SuccTargets[B.SuccBegin + e];
          if (S < InitialBlockCount) {
            // Slot k in B's entry frame is at (k - NetDelta) & 7 in S's entry frame:
            // bit k of DeadOut = bit (k - NetDelta) & 7 of TagDeadIn[S] = RotL8(TagDeadIn[S], NetDelta).
            DeadOut &= RotL8(Blocks[S].TagDeadIn, B.NetDelta);
          } else {
            DeadOut = 0;
          }
        }
      }
      const uint8_t DeadIn = static_cast<uint8_t>(B.TagDeadGen | (B.TagDeadKeep & DeadOut));
      if (DeadOut != B.TagDeadOut || DeadIn != B.TagDeadIn) {
        B.TagDeadOut = DeadOut;
        B.TagDeadIn = DeadIn;
        Changed = true;
      }
    }
  }

  // 2) Forward KnownValidIn / KnownInvalidIn dataflow (greatest fixed point).
  auto ComputeBlockOut = [](const BlockSummary& B, uint8_t InValid, uint8_t InInvalid, uint8_t& OutValid, uint8_t& OutInvalid) {
    if (B.HasBarrier) {
      OutValid = RotR8(B.PostBarrierValidMask, B.PostBarrierNetDelta);
      OutInvalid = RotR8(B.PostBarrierInvalidMask, B.PostBarrierNetDelta);
      return;
    }
    const uint8_t VEntry = static_cast<uint8_t>((InValid & ~B.SlotFinalInvalidMask) | B.SlotFinalValidMask);
    const uint8_t IEntry = static_cast<uint8_t>((InInvalid & ~B.SlotFinalValidMask) | B.SlotFinalInvalidMask);
    OutValid = RotR8(VEntry, B.NetDelta);
    OutInvalid = RotR8(IEntry, B.NetDelta);
  };

  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    auto& B = Blocks[ID];
    if (B.IsEntryPoint || B.NumPreds == 0) {
      B.KnownValidIn = 0;
      B.KnownInvalidIn = 0;
    } else {
      B.KnownValidIn = 0xFF;
      B.KnownInvalidIn = 0xFF;
    }
    ComputeBlockOut(B, B.KnownValidIn, B.KnownInvalidIn, B.KnownValidOut, B.KnownInvalidOut);
  }

  Changed = true;
  while (Changed) {
    Changed = false;
    for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
      auto& B = Blocks[ID];
      uint8_t NewVIn = 0;
      uint8_t NewIIn = 0;
      if (!B.IsEntryPoint && B.NumPreds > 0) {
        NewVIn = 0xFF;
        NewIIn = 0xFF;
        for (uint32_t p = 0; p < B.NumPreds; ++p) {
          const uint32_t P = PredSources[B.PredBegin + p];
          NewVIn &= Blocks[P].KnownValidOut;
          NewIIn &= Blocks[P].KnownInvalidOut;
        }
      }
      uint8_t NewVOut = 0;
      uint8_t NewIOut = 0;
      ComputeBlockOut(B, NewVIn, NewIIn, NewVOut, NewIOut);
      if (NewVIn != B.KnownValidIn || NewIIn != B.KnownInvalidIn || NewVOut != B.KnownValidOut || NewIOut != B.KnownInvalidOut) {
        B.KnownValidIn = NewVIn;
        B.KnownInvalidIn = NewIIn;
        B.KnownValidOut = NewVOut;
        B.KnownInvalidOut = NewIOut;
        Changed = true;
      }
    }
  }

  // Forward lattice for exact architectural TOP (propagated across CFG edges from OP_INITSTACK).
  // Lattice values: -2 = Unvisited (top), 0..7 = Exact TOP, -1 = Unknown/Conflict (bottom).
  auto ComputeTopOut = [](const BlockSummary& B, int8_t InTop) -> int8_t {
    if (B.HasBarrier) {
      return B.EndsWithInitStack ? static_cast<int8_t>(B.PostBarrierNetDelta & 7) : static_cast<int8_t>(-1);
    }
    return InTop >= 0 ? static_cast<int8_t>((InTop + B.NetDelta) & 7) : InTop;
  };

  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    auto& B = Blocks[ID];
    B.KnownTopIn = (B.IsEntryPoint || B.NumPreds == 0) ? -1 : -2;
    B.KnownTopOut = ComputeTopOut(B, B.KnownTopIn);
  }

  Changed = true;
  while (Changed) {
    Changed = false;
    for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
      auto& B = Blocks[ID];
      int8_t NewIn = -1;
      if (!B.IsEntryPoint && B.NumPreds > 0) {
        NewIn = -2;
        for (uint32_t p = 0; p < B.NumPreds; ++p) {
          const int8_t POut = Blocks[PredSources[B.PredBegin + p]].KnownTopOut;
          if (POut == -2) {
            continue;
          }
          if (POut == -1) {
            NewIn = -1;
            break;
          }
          if (NewIn == -2) {
            NewIn = POut;
          } else if (NewIn != POut) {
            NewIn = -1;
            break;
          }
        }
      }
      const int8_t NewOut = ComputeTopOut(B, NewIn);
      if (NewIn != B.KnownTopIn || NewOut != B.KnownTopOut) {
        B.KnownTopIn = NewIn;
        B.KnownTopOut = NewOut;
        Changed = true;
      }
    }
  }
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    if (Blocks[ID].KnownTopIn < 0) {
      Blocks[ID].KnownTopIn = -1;
    }
    if (Blocks[ID].KnownTopOut < 0) {
      Blocks[ID].KnownTopOut = -1;
    }
  }
}

void X87StackOptimization::RetargetBlockEdge(const IRListView& CurrentIR, const BlockSummary& From, uint32_t Edge, Ref TargetNode) {
  auto* TermHdr = CurrentIR.GetOp<IROp_Header>(From.Terminator);
  if (TermHdr->Op == OP_JUMP) {
    IREmit->SetJumpTarget(TermHdr->CW<IROp_Jump>(), TargetNode);
  } else if (TermHdr->Op == OP_CONDJUMP) {
    if (Edge == 0) {
      IREmit->SetFalseJumpTarget(TermHdr->CW<IROp_CondJump>(), TargetNode);
    } else {
      IREmit->SetTrueJumpTarget(TermHdr->CW<IROp_CondJump>(), TargetNode);
    }
  } else if (TermHdr->Op == OP_SWITCHJUMP) {
    auto* SwitchOp = TermHdr->CW<IROp_SwitchJump>();
    if (Edge == 0) {
      IREmit->SetSwitchJumpFallbackTarget(SwitchOp, TargetNode);
    } else {
      IREmit->SetSwitchJumpTarget(SwitchOp, static_cast<uint16_t>(Edge - 1), TargetNode);
    }
  }
}

uint32_t X87StackOptimization::SynthesizeLoopPreheader(fextl::vector<BlockSummary>& Blocks, fextl::vector<uint32_t>& SuccTargets,
                                                       uint32_t HeaderID, uint32_t LoopID, uint8_t LiveInPinnedMask,
                                                       const std::array<int8_t, 8>& CanonSlotToPin, uint8_t PreClearMask, int8_t KnownTopIn) {
  auto PreBlock = IREmit->CreateCodeNode();
  const uint32_t PreID = PreBlock.first->ID;
  LOGMAN_THROW_A_FMT(PreID == Blocks.size(), "Block IDs must be dense");

  auto CurrentIR = IREmit->ViewIR();
  IREmit->SetCurrentCodeBlock(PreBlock.Node);

  // Reset per-block caches before emitting preheader loads/FTW clear.
  Reset();
  SlowPath = true;
  if (KnownTopIn >= 0) {
    KnownTop = static_cast<uint8_t>(KnownTopIn);
  }

  // Load each loop-live pinned canonical slot into its pinned FPR.
  for (uint8_t s = 0; s < 8; ++s) {
    if ((LiveInPinnedMask & (1U << s)) && CanonSlotToPin[s] >= 0) {
      Ref Val = LoadStackValueFromContext_Slow(s);
      EmitStoreToPin(static_cast<uint32_t>(CanonSlotToPin[s]), Val);
    }
  }

  // Clear loop-scratch AbridgedFTW bits once on entry to the loop.
  if (PreClearMask) {
    EmitFTWUpdate(0, PreClearMask, 0, PreClearMask);
  }

  auto Jump = IREmit->_Jump();
  IREmit->SetJumpTarget(Jump, Blocks[HeaderID].Node);

  // Move EntryPoint / GuestEntryOffset / StartsInstruction from Header to Preheader,
  // keeping StartsInstruction on Header so loop back-edges retain their interrupt check.
  auto* HeaderOp = Blocks[HeaderID].Op;
  auto* PreOp = PreBlock.first;
  const bool WasEntryPoint = HeaderOp->EntryPoint;
  PreOp->EntryPoint = WasEntryPoint;
  PreOp->GuestEntryOffset = HeaderOp->GuestEntryOffset;
  PreOp->StartsInstruction = HeaderOp->StartsInstruction || WasEntryPoint;
  HeaderOp->StartsInstruction = PreOp->StartsInstruction;
  HeaderOp->EntryPoint = false;

  CurrentIR = IREmit->ViewIR();

  BlockSummary PreSummary {};
  PreSummary.Node = PreBlock.Node;
  PreSummary.Op = PreOp;
  PreSummary.Terminator = Jump.Node;
  PreSummary.SuccBegin = static_cast<uint32_t>(SuccTargets.size());
  SuccTargets.push_back(HeaderID);
  PreSummary.NumSuccs = 1;
  PreSummary.HasFallthrough = true;
  PreSummary.IsEntryPoint = WasEntryPoint;
  Blocks.push_back(PreSummary);

  // Redirect all external edges (and CallReturnBlock if Header was an entry point) into Preheader.
  uint32_t JumpPred = NoBlock;
  for (uint32_t ID = 0; ID < PreID; ++ID) {
    auto& B = Blocks[ID];
    if (!B.Node || !B.Terminator) {
      continue;
    }

    if (WasEntryPoint) {
      const auto* TermHdr = CurrentIR.GetOp<IROp_Header>(B.Terminator);
      if (TermHdr->Op == OP_EXITFUNCTION && CurrentIR.GetNode(TermHdr->C<IROp_ExitFunction>()->CallReturnBlock) == Blocks[HeaderID].Node) {
        IREmit->ReplaceNodeArgument(B.Terminator, IROp_ExitFunction::CallReturnBlock_Index, PreBlock.Node);
      }
    }

    if (B.LoopID == LoopID) {
      continue;
    }

    for (uint32_t e = 0; e < B.NumSuccs; ++e) {
      if (SuccTargets[B.SuccBegin + e] == HeaderID) {
        if (CurrentIR.GetOp<IROp_Header>(B.Terminator)->Op == OP_JUMP) {
          JumpPred = ID;
        }
        SuccTargets[B.SuccBegin + e] = PreID;
        RetargetBlockEdge(CurrentIR, B, e, PreBlock.Node);
      }
    }
  }

  // Link Preheader right before Header unless a loop block falls through directly into Header.
  const auto ListBegin = CurrentIR.GetListData();
  const auto PrevWrap = Blocks[HeaderID].Node->Header.Previous;
  const uint32_t PrevID = PrevWrap.IsInvalid() ? NoBlock : CurrentIR.GetOp<IROp_CodeBlock>(PrevWrap)->ID;
  if (PrevID == NoBlock || Blocks[PrevID].LoopID != LoopID || !Blocks[PrevID].HasFallthrough || SuccTargets[Blocks[PrevID].SuccBegin] != HeaderID) {
    Blocks[HeaderID].Node->prepend(ListBegin, PreBlock.Node);
    if (PrevID == NoBlock) {
      CurrentIR.GetHeader()->Blocks = IREmit->WrapNode(PreBlock.Node);
    }
  } else if (JumpPred != NoBlock) {
    IREmit->LinkCodeBlocks(Blocks[JumpPred].Node, PreBlock.Node);
  } else {
    Ref Last = Blocks[HeaderID].Node;
    while (!Last->Header.Next.IsInvalid()) {
      Last = CurrentIR.GetNode(Last->Header.Next);
    }
    IREmit->LinkCodeBlocks(Last, PreBlock.Node);
  }

  return PreID;
}

void X87StackOptimization::AnalyzeAndPlanMultiBlock(const IRListView& CurrentIR, uint32_t InitialBlockCount, fextl::vector<BlockLowerPlan>& Plans) {
  Plans.assign(InitialBlockCount, BlockLowerPlan {});
  if (InitialBlockCount < 2 || InitialBlockCount > MaxMultiBlockAnalysisBlocks) {
    return;
  }

  fextl::vector<BlockSummary> Blocks(InitialBlockCount);
  fextl::vector<uint32_t> SuccTargets;
  SuccTargets.reserve(InitialBlockCount * 2);

  uint32_t MaxEstPeakFPR = 0;
  bool AnyX87 = false;
  uint32_t FirstBlockID = NoBlock;

  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    auto* BlockOp = BlockHeader->CW<IROp_CodeBlock>();
    const uint32_t ID = BlockOp->ID;
    if (ID >= InitialBlockCount) {
      continue;
    }
    if (FirstBlockID == NoBlock) {
      FirstBlockID = ID;
    }

    auto& B = Blocks[ID];
    B.Node = BlockNode;
    B.Op = BlockOp;
    B.IsEntryPoint = BlockOp->EntryPoint || (ID == FirstBlockID);
    SummarizeBlock(CurrentIR, B, MaxEstPeakFPR);
    AnyX87 |= B.HasX87Ops;

    B.SuccBegin = static_cast<uint32_t>(SuccTargets.size());
    if (B.Terminator) {
      const auto* TermHdr = CurrentIR.GetOp<IROp_Header>(B.Terminator);
      if (TermHdr->Op == OP_JUMP) {
        const auto Target = TermHdr->C<IROp_Jump>()->TargetBlock;
        if (!Target.IsInvalid()) {
          SuccTargets.push_back(CurrentIR.GetOp<IROp_CodeBlock>(Target)->ID);
          B.HasFallthrough = true;
        }
      } else if (TermHdr->Op == OP_CONDJUMP) {
        const auto* CJ = TermHdr->C<IROp_CondJump>();
        // Edge 0 = FalseBlock (fallthrough), Edge 1 = TrueBlock.
        SuccTargets.push_back(CurrentIR.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID);
        SuccTargets.push_back(CurrentIR.GetOp<IROp_CodeBlock>(CJ->TrueBlock)->ID);
        B.HasFallthrough = true;
      } else if (TermHdr->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = TermHdr->C<IROp_SwitchJump>();
        SuccTargets.push_back(CurrentIR.GetOp<IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID);
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(SwitchOp)) {
          SuccTargets.push_back(CurrentIR.GetOp<IROp_CodeBlock>(Target)->ID);
        }
      } else if (TermHdr->Op == OP_EXITFUNCTION) {
        const auto CallRet = TermHdr->C<IROp_ExitFunction>()->CallReturnBlock;
        if (!CallRet.IsInvalid()) {
          const uint32_t RetID = CurrentIR.GetOp<IROp_CodeBlock>(CallRet)->ID;
          if (RetID < InitialBlockCount) {
            Blocks[RetID].IsEntryPoint = true;
          }
        }
      }
    }
    B.NumSuccs = static_cast<uint16_t>(SuccTargets.size() - B.SuccBegin);
  }

  if (!AnyX87) {
    return;
  }

  // Build predecessor lists.
  fextl::vector<uint32_t> PredCounts(InitialBlockCount, 0);
  for (uint32_t U = 0; U < InitialBlockCount; ++U) {
    for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
      const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
      if (V < InitialBlockCount) {
        ++PredCounts[V];
      }
    }
  }
  fextl::vector<uint32_t> PredSources;
  PredSources.reserve(SuccTargets.size());
  uint32_t Offset = 0;
  for (uint32_t V = 0; V < InitialBlockCount; ++V) {
    Blocks[V].PredBegin = Offset;
    Offset += PredCounts[V];
  }
  PredSources.resize(Offset, NoBlock);
  fextl::vector<uint32_t> PredWrite(InitialBlockCount, 0);
  for (uint32_t U = 0; U < InitialBlockCount; ++U) {
    for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
      const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
      if (V < InitialBlockCount) {
        PredSources[Blocks[V].PredBegin + PredWrite[V]++] = U;
      }
    }
  }
  for (uint32_t V = 0; V < InitialBlockCount; ++V) {
    Blocks[V].NumPreds = static_cast<uint16_t>(PredCounts[V]);
  }

  // Layer 2A: Whole-function AbridgedFTW tag and KnownTop dataflow.
  RunTagDataflow(Blocks, SuccTargets, PredSources, InitialBlockCount);
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    Plans[ID].KnownValidIn = Blocks[ID].KnownValidIn;
    Plans[ID].KnownInvalidIn = Blocks[ID].KnownInvalidIn;
    Plans[ID].KnownTopIn = Blocks[ID].KnownTopIn;
  }

  // Find all SCC loops (outermost first; if an outer loop is ineligible we can still inspect inner loops).
  fextl::vector<uint32_t> AllBlocks;
  AllBlocks.reserve(InitialBlockCount);
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    if (Blocks[ID].Node) {
      AllBlocks.push_back(ID);
    }
  }
  fextl::vector<fextl::vector<uint32_t>> WorkLoops;
  uint32_t NextScope = 1;
  FindSCCLoops(Blocks, SuccTargets, AllBlocks, NextScope++, WorkLoops);

  // Mark all blocks belonging to any loop SCC.
  for (const auto& Loop : WorkLoops) {
    for (uint32_t ID : Loop) {
      Blocks[ID].InAnyLoop = true;
    }
  }

  // Global pinning safety checks:
  // 1) Never contend with AVXHighPromotion when HasAVXHigh is set.
  // 2) Respect dynamic FPR pressure across the multiblock (keeping >= MinUnpinnedFPRs dynamic FPRs).
  // 3) Avoid pinning if any non-x87 single-block self-loop in the multiblock could be unrolled by LoopUnrollPass.
  const bool AllowPinningBase = !CurrentIR.GetHeader()->HasAVXHigh;
  uint32_t GlobalPinBudget = 0;
  if (AllowPinningBase) {
    const uint32_t Reserved = std::max<uint32_t>(MaxEstPeakFPR, MinUnpinnedFPRs);
    if (Reserved < MinDynamicFPRs) {
      GlobalPinBudget = std::min<uint32_t>(MinDynamicFPRs - Reserved, MaxPinnedFPRs);
    }
  }

  // If any block without x87 ops could be unrolled by LoopUnrollPass, disable pinning globally so
  // LoopUnrollPass cannot emit Guard/Unrolled blocks with NumPinnedFPRs = 0 into a pinned multiblock.
  for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
    if (Blocks[ID].MayBeUnrolledIfNoContextAddr && !Blocks[ID].HasX87Ops) {
      GlobalPinBudget = 0;
      break;
    }
  }

  uint32_t MaxPinsUsed = 0;
  uint32_t NextLoopID = 1;
  uint32_t NextRegionID = 1;
  fextl::vector<uint8_t> Claimed(InitialBlockCount, 0);

  // Helper: assign consistent RelTop across a subset of blocks (returns false on depth mismatch).
  auto AssignConsistentRelTop = [&](const fextl::vector<uint32_t>& MemberBlocks, uint32_t RootID, const fextl::vector<uint8_t>& InSet) -> bool {
    fextl::vector<uint8_t> Visited(InitialBlockCount, 0);
    fextl::vector<uint32_t> Queue;
    Queue.reserve(MemberBlocks.size());
    Blocks[RootID].RelTop = 0;
    Visited[RootID] = 1;
    Queue.push_back(RootID);

    for (size_t q = 0; q < Queue.size(); ++q) {
      const uint32_t U = Queue[q];
      const uint8_t OutRel = static_cast<uint8_t>((Blocks[U].RelTop + Blocks[U].NetDelta) & 7);
      for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
        const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
        if (V >= InitialBlockCount || !InSet[V]) {
          continue;
        }
        if (!Visited[V]) {
          Blocks[V].RelTop = OutRel;
          Visited[V] = 1;
          Queue.push_back(V);
        } else if (Blocks[V].RelTop != OutRel) {
          return false;
        }
      }
      // Also traverse reverse internal edges so every block in a weakly connected set is reached.
      for (uint32_t p = 0; p < Blocks[U].NumPreds; ++p) {
        const uint32_t P = PredSources[Blocks[U].PredBegin + p];
        if (P >= InitialBlockCount || !InSet[P]) {
          continue;
        }
        const uint8_t PredRel = static_cast<uint8_t>((Blocks[U].RelTop - Blocks[P].NetDelta) & 7);
        if (!Visited[P]) {
          Blocks[P].RelTop = PredRel;
          Visited[P] = 1;
          Queue.push_back(P);
        } else if (((Blocks[P].RelTop + Blocks[P].NetDelta) & 7) != Blocks[U].RelTop) {
          return false;
        }
      }
    }

    for (uint32_t ID : MemberBlocks) {
      if (!Visited[ID]) {
        return false;
      }
    }
    return true;
  };

  // Phase 2A: Optimize Loops (SCCs).
  for (size_t li = 0; li < WorkLoops.size(); ++li) {
    fextl::vector<uint32_t> Loop = WorkLoops[li];
    fextl::vector<uint8_t> InLoopMask(InitialBlockCount, 0);
    bool AnyBarrier = false;
    bool AnyLoopX87 = false;
    bool AnyClaimed = false;
    for (uint32_t ID : Loop) {
      InLoopMask[ID] = 1;
      AnyBarrier |= Blocks[ID].HasBarrier;
      AnyLoopX87 |= Blocks[ID].HasX87Ops;
      AnyClaimed |= (Claimed[ID] != 0);
    }

    if (!AnyLoopX87 || AnyClaimed) {
      continue;
    }

    // Find loop headers (entry points or blocks with predecessors outside the loop).
    fextl::vector<uint32_t> Headers;
    for (uint32_t ID : Loop) {
      bool IsHeader = Blocks[ID].IsEntryPoint;
      if (!IsHeader) {
        for (uint32_t p = 0; p < Blocks[ID].NumPreds; ++p) {
          const uint32_t P = PredSources[Blocks[ID].PredBegin + p];
          if (!InLoopMask[P]) {
            IsHeader = true;
            break;
          }
        }
      }
      if (IsHeader) {
        Headers.push_back(ID);
      }
    }

    // If this outer loop is ineligible (barrier, multi-header, or non-depth-neutral),
    // peel off its headers and search for eligible inner loops inside it.
    auto RecurseInnerLoops = [&]() {
      if (Headers.empty() || Loop.size() <= Headers.size()) {
        return;
      }
      fextl::vector<uint8_t> IsHdr(InitialBlockCount, 0);
      for (uint32_t H : Headers) {
        IsHdr[H] = 1;
      }
      fextl::vector<uint32_t> InnerScope;
      for (uint32_t ID : Loop) {
        if (!IsHdr[ID]) {
          InnerScope.push_back(ID);
        }
      }
      if (!InnerScope.empty()) {
        FindSCCLoops(Blocks, SuccTargets, InnerScope, NextScope++, WorkLoops);
      }
    };

    if (AnyBarrier || Headers.size() != 1) {
      RecurseInnerLoops();
      continue;
    }

    const uint32_t HeaderID = Headers[0];
    if (!AssignConsistentRelTop(Loop, HeaderID, InLoopMask)) {
      RecurseInnerLoops();
      continue;
    }

    // Aggregate loop-wide x87 slot access masks in Header's canonical frame (RelTop[Header] == 0).
    uint8_t LoopReadBeforeWrite = 0;
    uint8_t LoopWritten = 0;
    uint8_t LoopFinalValid = 0;
    uint8_t LoopFinalInvalid = 0;
    for (uint32_t ID : Loop) {
      const uint8_t Rel = Blocks[ID].RelTop;
      LoopReadBeforeWrite |= RotL8(Blocks[ID].SlotReadBeforeWriteMask, Rel);
      LoopWritten |= RotL8(Blocks[ID].SlotWrittenMask, Rel);
      LoopFinalValid |= RotL8(Blocks[ID].SlotFinalValidMask, Rel);
      LoopFinalInvalid |= RotL8(Blocks[ID].SlotFinalInvalidMask, Rel);
    }

    // Compute exact canonical slots live-in at Header via backward liveness over Loop,
    // including reads by candidate post-loop exit blocks (which inherit pinned FPRs directly
    // from the loop; e.g., a zero-trip while-loop whose body writes before reading must still
    // initialize the pinned register before entering Header).
    fextl::vector<uint8_t> LiveIn(InitialBlockCount, 0);
    bool LiveChanged = true;
    while (LiveChanged) {
      LiveChanged = false;
      for (uint32_t ID : Loop) {
        const uint8_t Rel = Blocks[ID].RelTop;
        const uint8_t Use = RotL8(Blocks[ID].SlotReadBeforeWriteMask, Rel);
        const uint8_t Def = RotL8(Blocks[ID].SlotWrittenMask | Blocks[ID].SlotFinalInvalidMask, Rel);
        uint8_t Out = 0;
        for (uint32_t e = 0; e < Blocks[ID].NumSuccs; ++e) {
          const uint32_t S = SuccTargets[Blocks[ID].SuccBegin + e];
          if (S < InitialBlockCount) {
            if (InLoopMask[S]) {
              Out |= LiveIn[S];
            } else if (!Claimed[S] && !Blocks[S].InAnyLoop && !Blocks[S].IsEntryPoint && !Blocks[S].HasBarrier && Blocks[S].HasX87Ops) {
              const uint8_t EdgeRel = static_cast<uint8_t>((Rel + Blocks[ID].NetDelta) & 7);
              Out |= RotL8(Blocks[S].SlotReadBeforeWriteMask, EdgeRel);
            }
          }
        }
        const uint8_t In = static_cast<uint8_t>(Use | (Out & ~Def));
        if (In != LiveIn[ID]) {
          LiveIn[ID] = In;
          LiveChanged = true;
        }
      }
    }
    const uint8_t LiveInAtHeader = LiveIn[HeaderID];

    // Identify loop-scratch AbridgedFTW bits that can be cleared once in the preheader.
    const uint8_t PreClearMask = static_cast<uint8_t>(
      ~LoopReadBeforeWrite & ~LoopFinalValid & LoopFinalInvalid & Blocks[HeaderID].TagDeadIn & ~Blocks[HeaderID].KnownInvalidIn);

    // Select pinned canonical slots (prioritizing loop-carried read+write accumulators, then read-only invariants).
    uint8_t PinnedCanonMask = 0;
    std::array<int8_t, 8> CanonSlotToPin {-1, -1, -1, -1, -1, -1, -1, -1};
    uint32_t LoopPinCount = 0;

    if (GlobalPinBudget > 0 && LoopReadBeforeWrite != 0) {
      const uint8_t AccMask = static_cast<uint8_t>(LoopReadBeforeWrite & LoopWritten);
      const uint8_t ReadOnlyMask = static_cast<uint8_t>(LoopReadBeforeWrite & ~LoopWritten);
      for (uint8_t PassMask : {AccMask, ReadOnlyMask}) {
        for (uint8_t s = 0; s < 8 && LoopPinCount < GlobalPinBudget; ++s) {
          if ((PassMask & (1U << s)) && !(PinnedCanonMask & (1U << s))) {
            CanonSlotToPin[s] = static_cast<int8_t>(LoopPinCount++);
            PinnedCanonMask |= static_cast<uint8_t>(1U << s);
          }
        }
      }

      // Single-block F64 self-loop guard for LoopUnrollPass: if pinning would eliminate every
      // FormContextAddress in a block that LoopUnrollPass could unroll, decline pinning for this
      // loop (it still gets Layer 1 + Layer 2A + PreClearMask).
      if (Loop.size() == 1 && Blocks[HeaderID].MayBeUnrolledIfNoContextAddr) {
        const uint8_t ModifiedPinned = static_cast<uint8_t>(PinnedCanonMask & LoopWritten);
        const uint8_t UnpinnedAccessed = static_cast<uint8_t>((LoopReadBeforeWrite | LoopWritten) & ~PinnedCanonMask);
        if (ModifiedPinned == 0 && UnpinnedAccessed == 0) {
          PinnedCanonMask = 0;
          CanonSlotToPin.fill(-1);
          LoopPinCount = 0;
        }
      }
    }

    if (LoopPinCount == 0 && PreClearMask == 0) {
      continue;
    }

    const uint32_t ThisLoopID = NextLoopID++;
    const uint32_t ThisRegionID = NextRegionID++;
    for (uint32_t ID : Loop) {
      Blocks[ID].LoopID = ThisLoopID;
      Blocks[ID].RegionID = ThisRegionID;
      Claimed[ID] = 1;
    }

    // Check if Header has a single natural preheader block outside the loop that we can reuse
    // directly (zero extra jump block, and pre-loop `fldz` values move directly to pinned FPRs!).
    // Guarded loops (`fldz; test rcx, rcx; jz exit; loop: ...`) have NumSuccs > 1 on the preheader;
    // allow those when the preheader already executes x87 ops and intersect PreClearMask with
    // TagDeadIn of all non-header successors so bypass edges never observe modified scratch tags.
    uint32_t NaturalPreheader = NoBlock;
    uint8_t NaturalPreClearMask = PreClearMask;
    if (!Blocks[HeaderID].IsEntryPoint) {
      uint32_t ExtPredCount = 0;
      uint32_t ExtPred = NoBlock;
      for (uint32_t p = 0; p < Blocks[HeaderID].NumPreds; ++p) {
        const uint32_t P = PredSources[Blocks[HeaderID].PredBegin + p];
        if (!InLoopMask[P]) {
          ++ExtPredCount;
          ExtPred = P;
        }
      }
      if (ExtPredCount == 1 && ExtPred < InitialBlockCount && !Blocks[ExtPred].InAnyLoop && !Blocks[ExtPred].HasBarrier &&
          !Blocks[ExtPred].HasExternalExit && !Claimed[ExtPred] &&
          ((Blocks[ExtPred].NumSuccs == 1 && SuccTargets[Blocks[ExtPred].SuccBegin] == HeaderID) ||
           (Blocks[ExtPred].NumSuccs > 1 && Blocks[ExtPred].HasX87Ops))) {
        uint8_t SafePreClear = PreClearMask;
        for (uint32_t e = 0; e < Blocks[ExtPred].NumSuccs; ++e) {
          const uint32_t S = SuccTargets[Blocks[ExtPred].SuccBegin + e];
          if (S != HeaderID && S < InitialBlockCount) {
            SafePreClear &= Blocks[S].TagDeadIn;
          }
        }
        // Never sacrifice any hot-loop PreClearMask bit just to avoid synthesizing a cold preheader:
        // dropping PreClearMask reintroduces per-iteration AbridgedFTW tag traffic in the loop body.
        if (SafePreClear == PreClearMask && (LoopPinCount > 0 || SafePreClear != 0)) {
          NaturalPreheader = ExtPred;
          NaturalPreClearMask = SafePreClear;
        }
      }
    }

    const uint8_t ActivePreClearMask = (NaturalPreheader != NoBlock) ? NaturalPreClearMask : PreClearMask;
    const uint8_t LiveInPinnedMask = static_cast<uint8_t>(LiveInAtHeader & PinnedCanonMask);
    uint8_t LiveInPinBits = 0;
    for (uint8_t s = 0; s < 8; ++s) {
      if ((LiveInPinnedMask & (1U << s)) && CanonSlotToPin[s] >= 0) {
        LiveInPinBits |= static_cast<uint8_t>(1U << CanonSlotToPin[s]);
      }
    }

    if (NaturalPreheader != NoBlock) {
      Claimed[NaturalPreheader] = 1;
      Blocks[NaturalPreheader].RegionID = ThisRegionID;
      auto& PrePlan = Plans[NaturalPreheader];
      PrePlan.PreClearMask = ActivePreClearMask;
      if (LoopPinCount > 0) {
        // NaturalPreheader's exit frame IS Header's entry frame (RelTop[Header] == 0).
        PrePlan.ExitSlotPin = CanonSlotToPin;
        PrePlan.ExitWritePinsMask = LiveInPinBits;
        PrePlan.ExitInitPinsMask = LiveInPinBits;
      }
    } else if (LiveInPinnedMask != 0 || ActivePreClearMask != 0) {
      SynthesizeLoopPreheader(Blocks, SuccTargets, HeaderID, ThisLoopID, LiveInPinnedMask, CanonSlotToPin, ActivePreClearMask,
                              Blocks[HeaderID].KnownTopIn);
    }

    // Propagate pre-cleared scratch tags into KnownInvalidIn for all loop blocks.
    if (ActivePreClearMask != 0) {
      for (uint32_t ID : Loop) {
        const uint8_t RotClear = RotR8(ActivePreClearMask, Blocks[ID].RelTop);
        Plans[ID].KnownInvalidIn |= RotClear;
      }
    }

    if (LoopPinCount == 0) {
      continue;
    }

    MaxPinsUsed = std::max(MaxPinsUsed, LoopPinCount);
    const uint8_t AllLoopPinBits = static_cast<uint8_t>((1U << LoopPinCount) - 1);

    // Configure every block inside the loop to use pinned FPRs (write-through for modified slots).
    for (uint32_t ID : Loop) {
      auto& P = Plans[ID];
      const uint8_t EntryRel = Blocks[ID].RelTop;
      const uint8_t ExitRel = static_cast<uint8_t>((EntryRel + Blocks[ID].NetDelta) & 7);
      P.StartInSlowPath = true;
      P.DeferContextFlush = false;
      for (uint8_t k = 0; k < 8; ++k) {
        P.EntrySlotPin[k] = CanonSlotToPin[(EntryRel + k) & 7];
        P.ExitSlotPin[k] = CanonSlotToPin[(ExitRel + k) & 7];
      }
      P.ExitWritePinsMask = AllLoopPinBits;
    }

    // Propagate pinned FPRs into post-loop exit blocks whose predecessors are all in this loop
    // (or the loop's NaturalPreheader for guarded zero-trip bypass edges), eliminating reloads
    // of accumulated results from mm[] in `exit: fstp [rdx]; ret`.
    for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
      if (Claimed[ID] || Blocks[ID].InAnyLoop || Blocks[ID].IsEntryPoint || Blocks[ID].HasBarrier || Blocks[ID].NumPreds == 0 ||
          !Blocks[ID].HasX87Ops) {
        continue;
      }
      bool AllPredsValid = true;
      bool HasLoopPred = false;
      bool HasPreheaderPred = false;
      uint8_t ExpectedRel = 0;
      bool HasExpected = false;
      for (uint32_t p = 0; p < Blocks[ID].NumPreds; ++p) {
        const uint32_t Pred = PredSources[Blocks[ID].PredBegin + p];
        uint8_t PredOutRel = 0;
        if (InLoopMask[Pred]) {
          HasLoopPred = true;
          PredOutRel = static_cast<uint8_t>((Blocks[Pred].RelTop + Blocks[Pred].NetDelta) & 7);
        } else if (NaturalPreheader != NoBlock && Pred == NaturalPreheader) {
          HasPreheaderPred = true;
          // NaturalPreheader's exit frame matches Header's entry frame (RelTop == 0).
          PredOutRel = 0;
        } else {
          AllPredsValid = false;
          break;
        }
        if (!HasExpected) {
          ExpectedRel = PredOutRel;
          HasExpected = true;
        } else if (ExpectedRel != PredOutRel) {
          AllPredsValid = false;
          break;
        }
      }
      if (!AllPredsValid || !HasLoopPred || !HasExpected) {
        continue;
      }

      // Only claim the exit block if it actually reads at least one pinned slot before write.
      const uint8_t ExitReadCanon = RotL8(Blocks[ID].SlotReadBeforeWriteMask, ExpectedRel);
      const uint8_t ExitReadPinned = static_cast<uint8_t>(ExitReadCanon & PinnedCanonMask);
      if (ExitReadPinned == 0) {
        continue;
      }

      Claimed[ID] = 1;
      Blocks[ID].RegionID = ThisRegionID;
      Blocks[ID].RelTop = ExpectedRel;
      auto& EP = Plans[ID];
      EP.StartInSlowPath = true;
      EP.DeferContextFlush = false;
      for (uint8_t k = 0; k < 8; ++k) {
        EP.EntrySlotPin[k] = CanonSlotToPin[(ExpectedRel + k) & 7];
      }
      // Exit block only reads inherited pins; no downstream loop successor needs pin writeback.
      EP.ExitWritePinsMask = 0;
      EP.ExitInitPinsMask = 0;
      if (ActivePreClearMask != 0) {
        EP.KnownInvalidIn |= RotR8(ActivePreClearMask, ExpectedRel);
      }

      // If NaturalPreheader can bypass the loop directly into this exit block, ensure every
      // pinned slot read by the exit block is initialized in NaturalPreheader.
      if (HasPreheaderPred) {
        uint8_t ExtraPrePinBits = 0;
        for (uint8_t s = 0; s < 8; ++s) {
          if ((ExitReadPinned & (1U << s)) && CanonSlotToPin[s] >= 0) {
            ExtraPrePinBits |= static_cast<uint8_t>(1U << CanonSlotToPin[s]);
          }
        }
        Plans[NaturalPreheader].ExitWritePinsMask |= ExtraPrePinBits;
        Plans[NaturalPreheader].ExitInitPinsMask |= ExtraPrePinBits;
      }
    }
  }

  // Phase 2B: Acyclic Multi-Block Regions (diamonds `if/else`, chains outside all loops).
  if (GlobalPinBudget > 0) {
    fextl::vector<uint8_t> AcyclicEligible(InitialBlockCount, 0);
    for (uint32_t ID = 0; ID < InitialBlockCount; ++ID) {
      if (Blocks[ID].Node && !Claimed[ID] && !Blocks[ID].InAnyLoop && !Blocks[ID].HasBarrier) {
        AcyclicEligible[ID] = 1;
      }
    }

    fextl::vector<uint8_t> VisitedComp(InitialBlockCount, 0);
    for (uint32_t StartID = 0; StartID < InitialBlockCount; ++StartID) {
      if (!AcyclicEligible[StartID] || VisitedComp[StartID]) {
        continue;
      }

      // Collect weakly connected component of eligible acyclic blocks.
      fextl::vector<uint32_t> Comp;
      fextl::vector<uint8_t> InComp(InitialBlockCount, 0);
      VisitedComp[StartID] = 1;
      InComp[StartID] = 1;
      Comp.push_back(StartID);
      for (size_t q = 0; q < Comp.size(); ++q) {
        const uint32_t U = Comp[q];
        for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
          const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
          if (V < InitialBlockCount && AcyclicEligible[V] && !VisitedComp[V]) {
            VisitedComp[V] = 1;
            InComp[V] = 1;
            Comp.push_back(V);
          }
        }
        for (uint32_t p = 0; p < Blocks[U].NumPreds; ++p) {
          const uint32_t P = PredSources[Blocks[U].PredBegin + p];
          if (P < InitialBlockCount && AcyclicEligible[P] && !VisitedComp[P]) {
            VisitedComp[P] = 1;
            InComp[P] = 1;
            Comp.push_back(P);
          }
        }
      }

      if (Comp.size() < 2) {
        continue;
      }

      // Identify external entries into this acyclic component. Require a single entry block.
      fextl::vector<uint32_t> Entries;
      for (uint32_t ID : Comp) {
        bool IsExtEntry = Blocks[ID].IsEntryPoint || Blocks[ID].NumPreds == 0;
        if (!IsExtEntry) {
          for (uint32_t p = 0; p < Blocks[ID].NumPreds; ++p) {
            if (!InComp[PredSources[Blocks[ID].PredBegin + p]]) {
              IsExtEntry = true;
              break;
            }
          }
        }
        if (IsExtEntry) {
          Entries.push_back(ID);
        }
      }

      if (Entries.size() != 1) {
        continue;
      }
      const uint32_t EntryID = Entries[0];

      // Require consistent RelTop across all edges in Comp.
      if (!AssignConsistentRelTop(Comp, EntryID, InComp)) {
        continue;
      }

      // Compute topological order over Comp starting from EntryID.
      fextl::vector<uint32_t> InDeg(InitialBlockCount, 0);
      for (uint32_t U : Comp) {
        for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
          const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
          if (V < InitialBlockCount && InComp[V]) {
            ++InDeg[V];
          }
        }
      }
      fextl::vector<uint32_t> Topo;
      Topo.reserve(Comp.size());
      if (InDeg[EntryID] != 0) {
        continue;
      }
      Topo.push_back(EntryID);
      for (size_t i = 0; i < Topo.size(); ++i) {
        const uint32_t U = Topo[i];
        for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
          const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
          if (V < InitialBlockCount && InComp[V]) {
            if (--InDeg[V] == 0) {
              Topo.push_back(V);
            }
          }
        }
      }
      if (Topo.size() != Comp.size()) {
        continue;
      }

      // Determine canonical slots read-before-write in any non-entry block of Comp.
      uint8_t NonEntryReadMask = 0;
      uint8_t CompWrittenMask = 0;
      for (uint32_t ID : Topo) {
        const uint8_t Rel = Blocks[ID].RelTop;
        CompWrittenMask |= RotL8(Blocks[ID].SlotWrittenMask, Rel);
        if (ID != EntryID) {
          NonEntryReadMask |= RotL8(Blocks[ID].SlotReadBeforeWriteMask, Rel);
        }
      }
      if (NonEntryReadMask == 0) {
        continue;
      }

      // Compute backward liveness of canonical slots inside Comp (for non-entry reads).
      fextl::vector<uint8_t> LiveIn(InitialBlockCount, 0);
      fextl::vector<uint8_t> LiveOut(InitialBlockCount, 0);
      for (size_t i = Topo.size(); i-- > 0;) {
        const uint32_t U = Topo[i];
        const uint8_t Rel = Blocks[U].RelTop;
        uint8_t Out = 0;
        for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
          const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
          if (V < InitialBlockCount && InComp[V]) {
            Out |= LiveIn[V];
          }
        }
        LiveOut[U] = Out;
        const uint8_t Use = RotL8(Blocks[U].SlotReadBeforeWriteMask, Rel);
        const uint8_t Def = RotL8(Blocks[U].SlotWrittenMask | Blocks[U].SlotFinalInvalidMask, Rel);
        LiveIn[U] = static_cast<uint8_t>(Use | (Out & ~Def));
      }

      // Choose pinned slots: prioritize slots both written in Comp and read across edges, then
      // pre-existing slots read across edges (and slots written in Entry for potential deferred sync).
      uint8_t PinnedCanonMask = 0;
      std::array<int8_t, 8> CanonSlotToPin {-1, -1, -1, -1, -1, -1, -1, -1};
      uint32_t CompPinCount = 0;

      const uint8_t HotCross = static_cast<uint8_t>(NonEntryReadMask & CompWrittenMask);
      const uint8_t ReadOnlyCross = static_cast<uint8_t>(NonEntryReadMask & ~CompWrittenMask);
      const uint8_t EntryOnlyWritten = static_cast<uint8_t>(RotL8(Blocks[EntryID].SlotWrittenMask, Blocks[EntryID].RelTop) & ~NonEntryReadMask);
      for (uint8_t PassMask : {HotCross, ReadOnlyCross, EntryOnlyWritten}) {
        for (uint8_t s = 0; s < 8 && CompPinCount < GlobalPinBudget; ++s) {
          if ((PassMask & (1U << s)) && !(PinnedCanonMask & (1U << s))) {
            CanonSlotToPin[s] = static_cast<int8_t>(CompPinCount++);
            PinnedCanonMask |= static_cast<uint8_t>(1U << s);
          }
        }
      }

      if (CompPinCount == 0) {
        continue;
      }

      // Check whether Deferred Acyclic Sync is provably 100% SMC-safe and exact across Comp:
      // 1) Every block in Comp is either purely internal (all succs in Comp, !HasExternalExit)
      //    or a pure leaf (no succs in Comp).
      // 2) Maximum total non-context guest stores along any path through Comp is <= 1
      //    (so ClearPendingStateBeforeStores never clears PendingState on an SMC store).
      // 3) Every merge in Comp agrees on DeferredValidOut and DeferredInvalidOut (in canonical frame),
      //    and every dirty canonical slot crossing an internal edge is in PinnedCanonMask.
      bool CanDeferSync = true;
      fextl::vector<uint8_t> IsInternal(InitialBlockCount, 0);
      fextl::vector<uint32_t> MaxStoresTo(InitialBlockCount, 0);
      fextl::vector<uint8_t> DefValidIn(InitialBlockCount, 0);
      fextl::vector<uint8_t> DefInvalidIn(InitialBlockCount, 0);
      fextl::vector<uint8_t> DefDirtyIn(InitialBlockCount, 0);
      fextl::vector<uint8_t> DefValidOut(InitialBlockCount, 0);
      fextl::vector<uint8_t> DefInvalidOut(InitialBlockCount, 0);
      fextl::vector<uint8_t> DefDirtyOut(InitialBlockCount, 0);
      fextl::vector<uint8_t> HasPredState(InitialBlockCount, 0);

      for (uint32_t U : Topo) {
        uint32_t InCompSuccs = 0;
        for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
          const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
          if (V < InitialBlockCount && InComp[V]) {
            ++InCompSuccs;
          }
        }
        const bool AllInComp = (!Blocks[U].HasExternalExit && Blocks[U].NumSuccs > 0 && InCompSuccs == Blocks[U].NumSuccs);
        const bool PureLeaf = (InCompSuccs == 0);
        if (!AllInComp && !PureLeaf) {
          CanDeferSync = false;
          break;
        }
        IsInternal[U] = AllInComp ? 1 : 0;

        const uint32_t PathStores = MaxStoresTo[U] + Blocks[U].GuestStoreCount;
        if (PathStores > 1 || Blocks[U].HasLeaveAtOnce) {
          CanDeferSync = false;
          break;
        }

        const uint8_t Rel = Blocks[U].RelTop;
        const uint8_t WrittenCanon = RotL8(Blocks[U].SlotWrittenMask, Rel);
        const uint8_t ValidCanon = RotL8(Blocks[U].SlotFinalValidMask, Rel);
        const uint8_t InvalidCanon = RotL8(Blocks[U].SlotFinalInvalidMask, Rel);

        const uint8_t VOut = static_cast<uint8_t>((DefValidIn[U] & ~InvalidCanon) | ValidCanon);
        const uint8_t IOut = static_cast<uint8_t>((DefInvalidIn[U] & ~ValidCanon) | InvalidCanon);
        const uint8_t DOut = static_cast<uint8_t>((DefDirtyIn[U] & ~InvalidCanon) | WrittenCanon);

        DefValidOut[U] = VOut;
        DefInvalidOut[U] = IOut;
        DefDirtyOut[U] = DOut;

        if (AllInComp) {
          // Every dirty slot flowing across an internal edge must live in a pinned FPR.
          if ((DOut & ~PinnedCanonMask) != 0) {
            CanDeferSync = false;
            break;
          }
          for (uint32_t e = 0; e < Blocks[U].NumSuccs; ++e) {
            const uint32_t V = SuccTargets[Blocks[U].SuccBegin + e];
            MaxStoresTo[V] = std::max(MaxStoresTo[V], PathStores);
            if (!HasPredState[V]) {
              DefValidIn[V] = VOut;
              DefInvalidIn[V] = IOut;
              DefDirtyIn[V] = DOut;
              HasPredState[V] = 1;
            } else {
              if (DefValidIn[V] != VOut || DefInvalidIn[V] != IOut) {
                CanDeferSync = false;
                break;
              }
              DefDirtyIn[V] |= DOut;
            }
          }
          if (!CanDeferSync) {
            break;
          }
        }
      }

      // If Deferred Sync is enabled, ensure every pin in DefDirtyIn at any merge is written on ALL paths
      // (i.e., if a slot is dirty on one branch and not the other, the non-writing branch already has it in its pin
      // if initialized at Entry). Require every bit in DefDirtyIn[V] to be initialized at Entry or written on all paths.
      uint8_t DeferredExtraInitMask = 0;
      if (CanDeferSync) {
        for (uint32_t U : Topo) {
          DeferredExtraInitMask |= DefDirtyIn[U];
        }
      }

      const uint32_t ThisRegionID = NextRegionID++;
      MaxPinsUsed = std::max(MaxPinsUsed, CompPinCount);

      // Compute pins needed on exit from EntryID.
      const uint8_t EntryNeededCanon = static_cast<uint8_t>((LiveOut[EntryID] | DeferredExtraInitMask) & PinnedCanonMask);
      uint8_t EntryPinBits = 0;
      for (uint8_t s = 0; s < 8; ++s) {
        if ((EntryNeededCanon & (1U << s)) && CanonSlotToPin[s] >= 0) {
          EntryPinBits |= static_cast<uint8_t>(1U << CanonSlotToPin[s]);
        }
      }

      const uint8_t EntryKnownV = Blocks[EntryID].KnownValidIn;
      const uint8_t EntryKnownI = Blocks[EntryID].KnownInvalidIn;

      for (uint32_t ID : Topo) {
        Claimed[ID] = 1;
        Blocks[ID].RegionID = ThisRegionID;
        auto& P = Plans[ID];
        const uint8_t EntryRel = Blocks[ID].RelTop;
        const uint8_t ExitRel = static_cast<uint8_t>((EntryRel + Blocks[ID].NetDelta) & 7);

        if (ID == EntryID) {
          P.StartInSlowPath = false;
          P.DeferContextFlush = CanDeferSync && (IsInternal[ID] != 0);
          for (uint8_t k = 0; k < 8; ++k) {
            P.ExitSlotPin[k] = CanonSlotToPin[(ExitRel + k) & 7];
          }
          P.ExitWritePinsMask = EntryPinBits;
          P.ExitInitPinsMask = EntryPinBits;
        } else {
          P.StartInSlowPath = true;
          P.DeferContextFlush = CanDeferSync && (IsInternal[ID] != 0);
          for (uint8_t k = 0; k < 8; ++k) {
            P.EntrySlotPin[k] = CanonSlotToPin[(EntryRel + k) & 7];
            P.ExitSlotPin[k] = CanonSlotToPin[(ExitRel + k) & 7];
          }

          uint8_t OutPinBits = 0;
          if (IsInternal[ID] || LiveOut[ID] != 0) {
            const uint8_t OutNeed = static_cast<uint8_t>((LiveOut[ID] | (CanDeferSync ? DefDirtyOut[ID] : 0)) & PinnedCanonMask);
            for (uint8_t s = 0; s < 8; ++s) {
              if ((OutNeed & (1U << s)) && CanonSlotToPin[s] >= 0) {
                OutPinBits |= static_cast<uint8_t>(1U << CanonSlotToPin[s]);
              }
            }
          }
          P.ExitWritePinsMask = OutPinBits;
          P.ExitInitPinsMask = 0;

          if (CanDeferSync) {
            // CPUState::AbridgedFTW still holds Entry's incoming state (rotated by EntryRel).
            P.KnownValidIn = RotR8(EntryKnownV, EntryRel);
            P.KnownInvalidIn = RotR8(EntryKnownI, EntryRel);
            P.DeferredTopDeltaIn = EntryRel;
            P.DeferredValidIn = RotR8(DefValidIn[ID], EntryRel);
            P.DeferredInvalidIn = RotR8(DefInvalidIn[ID], EntryRel);
            P.DeferredDirtyIn = RotR8(DefDirtyIn[ID], EntryRel);
          }
        }
      }
    }
  }

  // Apply uniform NumPinnedFPRs across all blocks of the multiblock so LocalMemoryForwarding,
  // LoopInvariantHoist, RFCE, and RegisterAllocationPass see consistent pinned FPR ownership.
  // Keep PinnedFPRSlots = 0 (reserved exclusively for avx_high spilling).
  if (MaxPinsUsed > 0) {
    auto FreshIR = IREmit->ViewIR();
    for (auto [BlockNode, BlockHeader] : FreshIR.GetBlocks()) {
      auto* BlockOp = BlockHeader->CW<IROp_CodeBlock>();
      BlockOp->NumPinnedFPRs = static_cast<uint8_t>(MaxPinsUsed);
    }
  }
}

void X87StackOptimization::Run(IREmitter* Emit) {
  FEXCORE_PROFILE_SCOPED("PassManager::x87StackOpt");

  auto CurrentIR = Emit->ViewIR();
  auto* HeaderOp = CurrentIR.GetHeader();
  LOGMAN_THROW_A_FMT(HeaderOp->Header.Op == OP_IRHEADER, "First op wasn't IRHeader");

  if (!HeaderOp->HasX87) {
    // If there is no x87 in this, just early exit.
    return;
  }

  // Initialize IREmit member
  IREmit = Emit;

  const uint32_t InitialBlockCount = HeaderOp->BlockCount;
  fextl::vector<BlockLowerPlan> Plans;
  if (InitialBlockCount >= 2) {
    AnalyzeAndPlanMultiBlock(CurrentIR, InitialBlockCount, Plans);
    // Refresh IR view in case preheader blocks were synthesized.
    CurrentIR = Emit->ViewIR();
    HeaderOp = CurrentIR.GetHeader();
  }

  // Run optimization proper
  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    auto BlockIROp = BlockHeader->CW<FEXCore::IR::IROp_CodeBlock>();
    const uint32_t BlockID = BlockIROp->ID;
    if (BlockID >= InitialBlockCount) {
      // Synthesized preheader block was already emitted completely.
      continue;
    }

    const BlockLowerPlan EmptyPlan {};
    const BlockLowerPlan& Plan = (BlockID < Plans.size()) ? Plans[BlockID] : EmptyPlan;

    // Reset per-block state and seed cross-block analysis info.
    Reset();
    ContextKnownValid = Plan.KnownValidIn;
    ContextKnownInvalid = Plan.KnownInvalidIn;
    if (Plan.KnownTopIn >= 0) {
      KnownTop = static_cast<uint8_t>(Plan.KnownTopIn);
    }
    if (Plan.StartInSlowPath) {
      SlowPath = true;
      SlotPin = Plan.EntrySlotPin;
      TopDelta = Plan.DeferredTopDeltaIn;
      if (Plan.DeferredValidIn || Plan.DeferredInvalidIn) {
        for (size_t i = 0; i < 8; ++i) {
          if ((Plan.DeferredValidIn >> i) & 1) {
            TopValidCache[i] = StackSlot::VALID;
          } else if ((Plan.DeferredInvalidIn >> i) & 1) {
            TopValidCache[i] = StackSlot::INVALID;
          }
        }
        FlushValidPending = true;
      }
      if (Plan.DeferredDirtyIn) {
        for (size_t i = 0; i < 8; ++i) {
          FlushValuesPending[i] = ((Plan.DeferredDirtyIn >> i) & 1) != 0;
        }
      }
    }

    IREmit->SetCurrentCodeBlock(BlockNode);
    for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
      if (!LoweredX87(IROp->Op)) {
        if (IROp->Op == OP_SYSCALL) {
          // This leaves the block and doesn't come back to its end. The kernel or a new thread may need the state as well.
          IREmit->SetWriteCursorBefore(CodeNode);
          SynchronizeStackValues();
          FlushCachedRegs();
          CleanupDeferredDeadF32Ops(CurrentIR);
          Reset();
        } else {
          if (InvalidatesStoreCvtCache(IROp)) {
            ClearStoreCvtCache();
          }
          if (IROp->Op == OP_GUESTOPCODE && HasPendingState()) {
            auto* Op = IROp->CW<IROp_GuestOpcode>();
            Op->PendingState = !Op->LeaveAtOnce;
            HeaderOp->HasPendingState |= Op->PendingState;
          }
        }
        continue;
      }
      IREmit->SetWriteCursor(CodeNode);
      switch (IROp->Op) {
      case OP_F80ADDSTACK: {
        const auto* Op = IROp->C<IROp_F80AddStack>();
        HandleBinopStack(OP_VFADD, true, OP_F80ADD, Op->SrcStack1, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80SUBSTACK: {
        const auto* Op = IROp->C<IROp_F80SubStack>();
        HandleBinopStack(OP_VFSUB, true, OP_F80SUB, Op->DstStack, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80MULSTACK: {
        const auto* Op = IROp->C<IROp_F80MulStack>();
        HandleBinopStack(OP_VFMUL, true, OP_F80MUL, Op->SrcStack1, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80DIVSTACK: {
        const auto* Op = IROp->C<IROp_F80DivStack>();
        HandleBinopStack(OP_VFDIV, true, OP_F80DIV, Op->DstStack, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80FPREMSTACK: {
        HandleBinopStack(OP_F64FPREM, false, OP_F80FPREM, 0, 0, 1);
        break;
      }

      case OP_F80FPREM1STACK: {
        HandleBinopStack(OP_F64FPREM1, false, OP_F80FPREM1, 0, 0, 1);
        break;
      }

      case OP_F80SCALESTACK: {
        HandleBinopStack(OP_F64SCALE, false, OP_F80SCALE, 0, 0, 1);
        break;
      }

      case OP_F80FYL2XSTACK: {
        HandleBinopStack(OP_F64FYL2X, false, OP_F80FYL2X, 1, 0, 1);
        StackPop();
        break;
      }

      case OP_F80FYL2XP1STACK: {
        HandleBinopStack(OP_F64FYL2XP1, false, OP_F80FYL2XP1, 1, 0, 1);
        StackPop();
        break;
      }

      case OP_F80ATANSTACK: {
        HandleBinopStack(OP_F64ATAN, false, OP_F80ATAN, 1, 1, 0);
        StackPop();
        break;
      }

      case OP_F80ADDVALUE: {
        const auto* Op = IROp->C<IROp_F80AddValue>();
        HandleBinopValue(OP_VFADD, true, OP_F80ADD, 0, true, Op->SrcStack, CurrentIR.GetNode(Op->X80Src));
        break;
      }

      case OP_F80SUBRVALUE:
      case OP_F80SUBVALUE: {
        const auto* Op = IROp->C<IROp_F80SubValue>();
        HandleBinopValue(OP_VFSUB, true, OP_F80SUB, 0, true, Op->SrcStack, CurrentIR.GetNode(Op->X80Src), IROp->Op == OP_F80SUBRVALUE);
        break;
      }

      case OP_F80DIVRVALUE:
      case OP_F80DIVVALUE: {
        const auto* Op = IROp->C<IROp_F80DivValue>();
        HandleBinopValue(OP_VFDIV, true, OP_F80DIV, 0, true, Op->SrcStack, CurrentIR.GetNode(Op->X80Src), IROp->Op == OP_F80DIVRVALUE);
        break;
      }

      case OP_F80MULVALUE: {
        const auto* Op = IROp->C<IROp_F80MulValue>();
        HandleBinopValue(OP_VFMUL, true, OP_F80MUL, 0, true, Op->SrcStack, CurrentIR.GetNode(Op->X80Src));
        break;
      }

      case OP_F80SQRTSTACK: {
        HandleUnop(OP_VFSQRT, true, OP_F80SQRT);
        break;
      }

      case OP_F80SINSTACK: {
        HandleUnop(OP_F64SIN, false, OP_F80SIN);
        break;
      }

      case OP_F80COSSTACK: {
        HandleUnop(OP_F64COS, false, OP_F80COS);
        break;
      }

      case OP_F80F2XM1STACK: {
        HandleUnop(OP_F64F2XM1, false, OP_F80F2XM1);
        break;
      }

      case OP_F80PTANSTACK: {
        HandleUnop(OP_F64TAN, false, OP_F80TAN);
        Ref OneConst {};
        if (ReducedPrecisionMode) {
          OneConst = IREmit->_VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, GetConstant(0x3FF0000000000000));
        } else {
          OneConst = IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_X87_ONE);
        }

        if (SlowPath) {
          MoveTop_Slow(-1);
          StoreStackValueAtOffset_Slow(OneConst);
        } else {
          StackData.push(StackMemberInfo {OneConst});
        }
        break;
      }

      case OP_F80SINCOSSTACK: {
        Ref St0 = LoadStackValue();

        Ref SinValue {};
        Ref CosValue {};

        if (ReducedPrecisionMode) {
          SinValue = IREmit->_F64SIN(St0);
          CosValue = IREmit->_F64COS(St0);
        }
#ifdef VIXL_SIMULATOR
        else if (DisableVixlIndirectCalls() == 0) {
          SinValue = IREmit->_F80SIN(St0);
          CosValue = IREmit->_F80COS(St0);
        }
#endif
        else {
          SinValue = IREmit->_AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
          CosValue = IREmit->_AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
          IREmit->_F80SINCOS(St0, SinValue, CosValue);
        }

        // Push values
        if (SlowPath) {
          StoreStackValueAtOffset_Slow(SinValue, 0, false);
          MoveTop_Slow(-1);
          StoreStackValueAtOffset_Slow(CosValue, 0, true);
        } else {
          StackData.setTop(StackMemberInfo {SinValue});
          StackData.push(StackMemberInfo {CosValue});
        }
        break;
      }

      case OP_INITSTACK: {
        SlowPath = false;
        StackData.clear();
        InvalidateCachedRegs();
        ClearStoreCvtCache();
        KnownTop = 0;
        ContextKnownValid = 0;
        ContextKnownInvalid = 0xFF;
        break;
      }

      case OP_INVALIDATESTACK: {
        const auto* Op = IROp->C<IROp_ReadStackValue>();
        auto Offset = Op->StackLocation;

        if (Offset != 0xff) { // invalidate single offset
          if (SlowPath) {
            SetX87ValidTag(Offset, false);
            FlushValuesPending[Offset] = false;
            TopValueCache[Offset] = nullptr;
            TopSourceCache[Offset] = std::nullopt;
          } else {
            StackData.setTagInvalid(Offset);
          }
        } else { // invalidate all
          if (SlowPath) {
            TopValidCache.fill(StackSlot::INVALID);
            FlushValuesPending.fill(false);
            TopValueCache.fill(nullptr);
            TopSourceCache.fill(std::nullopt);
            FlushValidPending = true;
          } else {
            for (size_t i = 0; i < StackData.size; i++) {
              StackData.setTagInvalid(i);
            }
          }
        }
        break;
      }

      case OP_PUSHSTACK: {
        const auto* Op = IROp->C<IROp_PushStack>();
        auto* SourceNode = CurrentIR.GetNode(Op->X80Src);

        if (SlowPath) {
          MoveTop_Slow(-1);
          StoreStackValueAtOffset_Slow(SourceNode);
          if (!Op->OriginalValue.IsInvalid()) {
            TopSourceCache[0] = StackMemberInfo::StackMemberData {Op->LoadSize, CurrentIR.GetNode(Op->OriginalValue)};
          }
        } else {
          if (Op->OriginalValue.IsInvalid()) {
            // No original value to track - just push the converted data
            StackData.push(StackMemberInfo {SourceNode});
          } else {
            auto* OriginalNode = CurrentIR.GetNode(Op->OriginalValue);
            StackData.push(StackMemberInfo {SourceNode, OriginalNode, Op->LoadSize});
          }
        }
        break;
      }

      case OP_COPYPUSHSTACK: {
        const auto* Op = IROp->C<IROp_CopyPushStack>();
        auto Offset = Op->StackLocation;
        auto Value = MigrateToSlowPath_IfInvalid(Offset);

        if (SlowPath) {
          Ref St0 = LoadStackValueAtOffset_Slow(Offset);
          auto SavedSource = TopSourceCache[Offset];
          MoveTop_Slow(-1);
          StoreStackValueAtOffset_Slow(St0);
          TopSourceCache[0] = SavedSource;
        } else {
          StackData.push(*Value);
        }
        break;
      }

      case OP_READSTACKVALUE: {
        const auto* Op = IROp->C<IROp_ReadStackValue>();
        auto Offset = Op->StackLocation;
        Ref NewValue = LoadStackValue(Offset);

        if (!TryNarrowF32FXAM(CurrentIR, BlockIROp, CodeNode, NewValue)) {
          IREmit->ReplaceUsesWithAfter(CodeNode, NewValue, CodeNode);
        }
        break;
      }

      case OP_STACKVALIDTAG: {
        // Returns 1 if value is valid and 0 otherwise.
        const auto* Op = IROp->C<IROp_StackValidTag>();
        auto Offset = Op->StackLocation;

        Ref Tag {};
        if (!SlowPath) {
          const auto EntryType = StackData.top(Offset).Type;
          if (EntryType == StackSlot::VALID) {
            Tag = GetConstant(1);
          } else if (EntryType == StackSlot::INVALID) {
            Tag = GetConstant(0);
          } else {
            const uint8_t Shift = static_cast<uint8_t>((-StackData.TopOffset) & 7);
            const uint8_t CurValid = RotR8(ContextKnownValid, Shift);
            const uint8_t CurInvalid = RotR8(ContextKnownInvalid, Shift);
            if ((CurValid >> Offset) & 1) {
              Tag = GetConstant(1);
            } else if ((CurInvalid >> Offset) & 1) {
              Tag = GetConstant(0);
            } else {
              MigrateToSlowPathIf(true);
              Tag = GetX87ValidTag_Slow(Offset);
            }
          }
        } else {
          Tag = GetX87ValidTag_Slow(Offset);
        }

        IREmit->ReplaceUsesWithAfter(CodeNode, Tag, CodeNode);
        break;
      }

      case OP_STORESTACKMEM: {
        const auto* Op = IROp->C<IROp_StoreStackMem>();
        const auto& Value = MigrateToSlowPath_IfInvalid();
        Ref AddrNode = CurrentIR.GetNode(Op->Addr);
        Ref Offset = CurrentIR.GetNode(Op->Offset);
        OpSize Align = Op->Align;
        MemOffsetType OffsetType = Op->OffsetType;
        uint8_t OffsetScale = Op->OffsetScale;

        OpSize StoreSize = Op->StoreSize;
        LOGMAN_THROW_A_FMT(Op->StoreSize == OpSize::i32Bit || Op->StoreSize == OpSize::i64Bit || Op->StoreSize == OpSize::f80Bit,
                           "Invalid store size in x87 store stack mem");

        Ref StackNode = SlowPath ? LoadStackValueAtOffset_Slow() : Value->StackDataNode;
        if (TryStoreExactConstantMem(CurrentIR, Op, StackNode)) {
          break;
        }

        // Optimize memory copies (`fld dword [rax]; fst dword [rbx]` -> direct load/store)
        // on both fast path and slow path whenever source and store sizes match.
        const auto& SourceOpt = SlowPath ? TopSourceCache[0] : Value->Source;
        if (SourceOpt && SourceOpt->Size == StoreSize) {
          Ref SourceValue = SourceOpt->Node;
          if (Op->StoreSize == OpSize::f80Bit) {
            Store80BitToMem(CurrentIR, Op, SourceValue, AddrNode, Offset, Align, OffsetType, OffsetScale);
          } else {
            IREmit->_StoreMemFPR(StoreSize, SourceValue, AddrNode, Offset, Align, OffsetType, OffsetScale);
          }
          break;
        }

        if (ReducedPrecisionMode) {
          if (TryNarrowF32Store(CurrentIR, BlockIROp, CodeNode, Op, StackNode)) {
            break;
          }
          StoreStackMem_Reduced_Helper(CurrentIR, Op, StackNode);
          break;
        }

        StoreStackMem_Helper(CurrentIR, Op, StackNode);
        break;
      }

      case OP_STORESTACKTOSTACK: { // stores top of stack in another place in stack.
        const auto* Op = IROp->C<IROp_StoreStackToStack>();
        auto Offset = Op->StackLocation;

        if (Offset == 0) {
          // fst st0: value in st0 is unchanged; only ensure its valid tag is set.
          if (SlowPath) {
            SetX87ValidTag(0, true);
          } else if (!StackData.isValid(0)) {
            MigrateToSlowPathIf(true);
            SetX87ValidTag(0, true);
          }
          break;
        }

        auto Value = MigrateToSlowPath_IfInvalid();

        // Need to store st0 to stack location - basically a copy.
        if (SlowPath) {
          Ref St0 = LoadStackValueAtOffset_Slow();
          auto SavedSource = TopSourceCache[0];
          StoreStackValueAtOffset_Slow(St0, Offset);
          TopSourceCache[Offset] = SavedSource;
        } else {
          StackData.setTop(*Value, Offset);
        }
        break;
      }
      case OP_POPSTACKDESTROY: {
        StackPop();
        break;
      }

      case OP_F80STACKXCHANGE: {
        const auto* Op = IROp->C<IROp_F80StackXchange>();
        auto Offset = Op->SrcStack;

        if (Offset == 0) {
          // No-op
          break;
        }

        if (!SlowPath && StackData.isValid(0) && StackData.isValid(Offset)) {
          // Fast path: swap complete StackMemberInfo preserving Source metadata
          const auto MemberTop = StackData.top(0).Value;
          const auto MemberOffset = StackData.top(Offset).Value;
          StackData.setTop(MemberOffset, 0);
          StackData.setTop(MemberTop, Offset);
        } else {
          // Slow path: swap cached/pinned/memory stack values preserving Source metadata
          Ref ValueTop = LoadStackValue();
          Ref ValueOffset = LoadStackValue(Offset);
          auto SrcTop = TopSourceCache[0];
          auto SrcOffset = TopSourceCache[Offset];
          StoreStackValue(ValueOffset, 0, true);
          StoreStackValue(ValueTop, Offset, true);
          TopSourceCache[0] = SrcOffset;
          TopSourceCache[Offset] = SrcTop;
        }
        break;
      }

      case OP_F80STACKCHANGESIGN: {
        Ref Value = LoadStackValue();

        // In F64 mode, fneg commutes exactly with widening fcvt(f32->f64) for all binary32
        // values (finite, subnormal, signed zero, infinity, NaN) in all rounding modes.
        // Commuting lets downstream single-op binary32 stores (`fchs; fstp f32`, `fchs; fmul f32; fstp f32`)
        // and narrow compares eliminate both the widen and the narrow conversions.
        if (ReducedPrecisionMode) {
          const auto* ValHdr = CurrentIR.GetOp<IROp_Header>(Value);
          if (Value->GetUses() == 0 && IsOnlyInTopSlot(Value) && ValHdr->Op == OP_FLOAT_FTOF && ValHdr->Size == OpSize::i64Bit &&
              ValHdr->C<IROp_Float_FToF>()->SrcElementSize == OpSize::i32Bit) {
            Ref NarrowSrc = CurrentIR.GetNode(ValHdr->C<IROp_Float_FToF>()->Scalar);
            Ref NarrowRes = IREmit->_VFNeg(OpSize::i32Bit, OpSize::i32Bit, NarrowSrc);
            Ref WideRes = IREmit->_Float_FToF(OpSize::i64Bit, OpSize::i32Bit, NarrowRes);
            if (SlowPath) {
              StoreStackValueAtOffset_Slow(WideRes, 0, false);
              TopSourceCache[0] = StackMemberInfo::StackMemberData {OpSize::i32Bit, NarrowRes};
            } else {
              StackData.setTop(StackMemberInfo {WideRes, NarrowRes, OpSize::i32Bit});
            }
            DeferredDeadF32Ops.push_back({nullptr, Value, WideRes});
            break;
          }
          Ref ResultNode = IREmit->_VFNeg(OpSize::i64Bit, OpSize::i64Bit, Value);
          RecordF32NarrowCandidate(CurrentIR, ResultNode, OP_VFNEG, Value, nullptr);
          StoreStackValue(ResultNode);
        } else {
          if (!F80SignMaskCached) {
            F80SignMaskCached = IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, IR::NamedVectorConstant::NAMED_VECTOR_F80_SIGN_MASK);
          }
          Ref ResultNode = IREmit->_VXor(OpSize::i128Bit, Value, F80SignMaskCached);
          StoreStackValue(ResultNode);
        }
        break;
      }

      case OP_F80STACKABS: {
        Ref Value = LoadStackValue();

        if (ReducedPrecisionMode) {
          const auto* ValHdr = CurrentIR.GetOp<IROp_Header>(Value);
          if (Value->GetUses() == 0 && IsOnlyInTopSlot(Value) && ValHdr->Op == OP_FLOAT_FTOF && ValHdr->Size == OpSize::i64Bit &&
              ValHdr->C<IROp_Float_FToF>()->SrcElementSize == OpSize::i32Bit) {
            Ref NarrowSrc = CurrentIR.GetNode(ValHdr->C<IROp_Float_FToF>()->Scalar);
            Ref NarrowRes = IREmit->_VFAbs(OpSize::i32Bit, OpSize::i32Bit, NarrowSrc);
            Ref WideRes = IREmit->_Float_FToF(OpSize::i64Bit, OpSize::i32Bit, NarrowRes);
            if (SlowPath) {
              StoreStackValueAtOffset_Slow(WideRes, 0, false);
              TopSourceCache[0] = StackMemberInfo::StackMemberData {OpSize::i32Bit, NarrowRes};
            } else {
              StackData.setTop(StackMemberInfo {WideRes, NarrowRes, OpSize::i32Bit});
            }
            DeferredDeadF32Ops.push_back({nullptr, Value, WideRes});
            break;
          }
          Ref ResultNode = IREmit->_VFAbs(OpSize::i64Bit, OpSize::i64Bit, Value);
          RecordF32NarrowCandidate(CurrentIR, ResultNode, OP_VFABS, Value, nullptr);
          StoreStackValue(ResultNode);
        } else {
          // Intermediate insts
          if (!F80SignMaskCached) {
            F80SignMaskCached = IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, IR::NamedVectorConstant::NAMED_VECTOR_F80_SIGN_MASK);
          }
          Ref ResultNode = IREmit->_VAndn(OpSize::i128Bit, Value, F80SignMaskCached);
          StoreStackValue(ResultNode);
        }
        break;
      }

      case OP_F80CMPSTACK: {
        const auto* Op = IROp->C<IROp_F80CmpStack>();
        auto Offset = Op->SrcStack;
        Ref StackValue1 = LoadStackValue();
        Ref StackValue2 = LoadStackValue(Offset);

        Ref CmpNode {};
        if (ReducedPrecisionMode) {
          CmpNode = TryEmitNarrowF32Cmp(CurrentIR, StackValue1, StackValue2);
          if (!CmpNode) {
            CmpNode = IREmit->_FCmp(OpSize::i64Bit, StackValue1, StackValue2);
          }
        } else {
          CmpNode = IREmit->_F80Cmp(StackValue1, StackValue2);
        }

        IREmit->ReplaceUsesWithAfter(CodeNode, CmpNode, CodeNode);
        break;
      }
      case OP_F80STACKTEST: {
        const auto* Op = IROp->C<IROp_F80StackTest>();
        auto Offset = Op->SrcStack;
        auto StackNode = LoadStackValue(Offset);

        Ref CmpNode {};
        if (ReducedPrecisionMode) {
          bool IsZero = false;
          Ref Narrow = ExtractExactF32Source(CurrentIR, StackNode, IsZero);
          if (Narrow && !IsZero) {
            CmpNode = IREmit->_FCmp(OpSize::i32Bit, Narrow, IREmit->_InlineConstant(0));
            DeferredDeadF32Ops.push_back({nullptr, StackNode, nullptr});
          } else {
            CmpNode = IREmit->_FCmp(OpSize::i64Bit, StackNode, IREmit->_InlineConstant(0));
          }
        } else {
          Ref ZeroConst = IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
          CmpNode = IREmit->_F80Cmp(StackNode, ZeroConst);
        }
        IREmit->ReplaceUsesWithAfter(CodeNode, CmpNode, CodeNode);
        break;
      }

      case OP_F80CMPVALUE: {
        const auto* Op = IROp->C<IROp_F80CmpValue>();
        const auto& Value = CurrentIR.GetNode(Op->X80Src);
        auto StackNode = LoadStackValue();

        Ref CmpNode {};
        if (ReducedPrecisionMode) {
          CmpNode = TryEmitNarrowF32Cmp(CurrentIR, StackNode, Value);
          if (!CmpNode) {
            CmpNode = IREmit->_FCmp(OpSize::i64Bit, StackNode, Value);
          }
        } else {
          CmpNode = IREmit->_F80Cmp(StackNode, Value);
        }
        IREmit->ReplaceUsesWithAfter(CodeNode, CmpNode, CodeNode);
        break;
      }

      case OP_SYNCSTACKTOSLOW: {
        MigrateToSlowPathIf(true);
        FlushCachedRegs();
        if (CodeNode->GetUses() != 0) {
          IREmit->ReplaceUsesWithAfter(CodeNode, GetTopWithCache_Slow(), CodeNode);
        }
        break;
      }

      case OP_READSTACKTOP: {
        // Query the current architectural x87 stack TOP without flushing live virtual stack slots
        // or invalidating cached TOP/FTW registers.
        Ref TopNode = SlowPath ? GetTopWithCache_Slow() : GetTopWithCache_Slow(static_cast<uint8_t>(-StackData.TopOffset) & 7);
        IREmit->ReplaceUsesWithAfter(CodeNode, TopNode, CodeNode);
        break;
      }

      case OP_STACKFORCESLOW: {
        MigrateToSlowPathIf(true);
        InvalidateCachedRegs();
        ClearStoreCvtCache();
        ContextKnownValid = 0;
        ContextKnownInvalid = 0;
        break;
      }

      case OP_INCSTACKTOP: {
        if (SlowPath) {
          MoveTop_Slow(1);
        } else {
          StackData.rotate(false);
        }
        break;
      }

      case OP_DECSTACKTOP: {
        if (SlowPath) {
          MoveTop_Slow(-1);
        } else {
          StackData.rotate(true);
        }
        break;
      }

      case OP_F80ROUNDSTACK: {
        Ref St0 = LoadStackValue();

        Ref Value {};
        if (ReducedPrecisionMode) {
          Value = IREmit->_Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, St0, RoundMode::Host);
        } else {
          Value = IREmit->_F80Round(St0);
        }
        StoreStackValue(Value);
        break;
      }

      case OP_F80VBSLSTACK: {
        const auto* Op = IROp->C<IROp_F80VBSLStack>();

        auto StackOffset1 = Op->SrcStack1;
        auto StackOffset2 = Op->SrcStack2;
        Ref Value1 = LoadStackValue(StackOffset1);
        Ref Value2 = LoadStackValue(StackOffset2);

        // In F64 mode, fold VDupFromGPR(NZCVSelect(Cond, ~0, 0)) + VBSL into a
        // single scalar FCSEL (NZCVSelectV), and fold 2-select float-compare JP/JNP
        // masks into two scalar FCSELs, when NZCV is untouched between the select(s)
        // and this op. Also narrow the select to f32 when both inputs are exact f32
        // values and st(0) (Value2) is a single-use fcvt that dies immediately.
        Ref DeadVecMask = nullptr;
        Ref DeadSelect = nullptr;
        Ref DeadInnerSelect = nullptr;
        Ref StackNode = nullptr;
        std::optional<StackMemberInfo::StackMemberData> NarrowSelectSource {};
        if (ReducedPrecisionMode) {
          Ref VecMaskNode = CurrentIR.GetNode(Op->VectorMask);
          const auto* VecMaskHeader = CurrentIR.GetOp<IROp_Header>(Op->VectorMask);
          if (VecMaskNode->GetUses() == 1 && VecMaskHeader->Op == OP_VDUPFROMGPR && VecMaskHeader->Size == OpSize::i128Bit &&
              VecMaskHeader->ElementSize == OpSize::i64Bit) {
            const auto* DupOp = VecMaskHeader->C<IROp_VDupFromGPR>();
            Ref SelectNode = CurrentIR.GetNode(DupOp->Src);
            const auto* SelectHeader = CurrentIR.GetOp<IROp_Header>(DupOp->Src);
            if (SelectNode->GetUses() == 1 && SelectHeader->Op == OP_NZCVSELECT) {
              const auto* SelectOp = SelectHeader->C<IROp_NZCVSelect>();
              const auto* TrueHeader = CurrentIR.GetOp<IROp_Header>(SelectOp->TrueVal);
              const auto* FalseHeader = CurrentIR.GetOp<IROp_Header>(SelectOp->FalseVal);
              const uint64_t AllOnes = SelectHeader->Size == OpSize::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;

              enum class FoldKind : uint8_t { None, Single, ParityJP, ParityJNP };
              FoldKind Kind = FoldKind::None;
              CondClass OuterCond = SelectOp->Cond;
              CondClass InnerCond {};
              Ref FirstSelectNode = SelectNode;

              if (TrueHeader->Op == OP_INLINECONSTANT && FalseHeader->Op == OP_INLINECONSTANT &&
                  TrueHeader->C<IROp_InlineConstant>()->Constant == AllOnes && FalseHeader->C<IROp_InlineConstant>()->Constant == 0) {
                Kind = FoldKind::Single;
              } else if (SelectOp->Cond == CondClass::EQ && FalseHeader->Op == OP_INLINECONSTANT && TrueHeader->Op == OP_NZCVSELECT) {
                Ref InnerNode = CurrentIR.GetNode(SelectOp->TrueVal);
                if (InnerNode->GetUses() == 1) {
                  const auto* InnerOp = TrueHeader->C<IROp_NZCVSelect>();
                  const auto* InnerTrueH = CurrentIR.GetOp<IROp_Header>(InnerOp->TrueVal);
                  const auto* InnerFalseH = CurrentIR.GetOp<IROp_Header>(InnerOp->FalseVal);
                  const uint64_t OuterFalseVal = FalseHeader->C<IROp_InlineConstant>()->Constant;
                  if (InnerTrueH->Op == OP_INLINECONSTANT && InnerFalseH->Op == OP_INLINECONSTANT) {
                    const uint64_t InnerTrueVal = InnerTrueH->C<IROp_InlineConstant>()->Constant;
                    const uint64_t InnerFalseVal = InnerFalseH->C<IROp_InlineConstant>()->Constant;
                    if (OuterFalseVal == 0 && InnerTrueVal == AllOnes && InnerFalseVal == 0) {
                      Kind = FoldKind::ParityJP;
                      InnerCond = InnerOp->Cond;
                      FirstSelectNode = InnerNode;
                    } else if (OuterFalseVal == AllOnes && InnerTrueVal == 0 && InnerFalseVal == AllOnes) {
                      Kind = FoldKind::ParityJNP;
                      InnerCond = InnerOp->Cond;
                      FirstSelectNode = InnerNode;
                    }
                  }
                }
              }

              if (Kind != FoldKind::None) {
                // Confirm only VecMaskNode, SelectNode, and inline constants lie between FirstSelectNode
                // and CodeNode, guaranteeing NZCV is unmodified at CodeNode.
                bool SafeNZCV = false;
                auto It = CurrentIR.at(CodeNode);
                auto Begin = CurrentIR.at(BlockIROp->Begin);
                while (It != Begin) {
                  --It;
                  auto [PrevNode, PrevOp] = It();
                  if (PrevNode == FirstSelectNode) {
                    SafeNZCV = true;
                    break;
                  }
                  if (PrevNode != VecMaskNode && PrevNode != SelectNode && PrevOp->Op != OP_INLINECONSTANT) {
                    break;
                  }
                }
                if (SafeNZCV) {
                  auto EmitSelect = [&](OpSize SelSize, Ref V1, Ref V2) -> Ref {
                    if (Kind == FoldKind::Single) {
                      return IREmit->_NZCVSelectV(SelSize, OuterCond, V1, V2);
                    }
                    if (Kind == FoldKind::ParityJP) {
                      Ref Mid = IREmit->_NZCVSelectV(SelSize, InnerCond, V1, V2);
                      return IREmit->_NZCVSelectV(SelSize, CondClass::EQ, Mid, V2);
                    }
                    Ref Mid = IREmit->_NZCVSelectV(SelSize, InnerCond, V2, V1);
                    return IREmit->_NZCVSelectV(SelSize, CondClass::EQ, Mid, V1);
                  };

                  bool IsZero1 = false;
                  bool IsZero2 = false;
                  Ref Narrow1 = ExtractExactF32Source(CurrentIR, Value1, IsZero1);
                  Ref Narrow2 = ExtractExactF32Source(CurrentIR, Value2, IsZero2);
                  if (Narrow1 && Narrow2 && !IsZero2 && StackOffset2 == 0 && Value2->GetUses() == 0 && IsOnlyInTopSlot(Value2)) {
                    Ref NarrowRes = EmitSelect(OpSize::i32Bit, Narrow1, Narrow2);
                    StackNode = IREmit->_Float_FToF(OpSize::i64Bit, OpSize::i32Bit, NarrowRes);
                    NarrowSelectSource = StackMemberInfo::StackMemberData {OpSize::i32Bit, NarrowRes};
                    DeferredDeadF32Ops.push_back({nullptr, IsZero1 ? nullptr : Value1, Value2});
                    DeferredDeadF32Ops.push_back({nullptr, StackNode, nullptr});
                  } else {
                    StackNode = EmitSelect(OpSize::i64Bit, Value1, Value2);
                  }
                  DeadVecMask = VecMaskNode;
                  DeadSelect = SelectNode;
                  if (FirstSelectNode != SelectNode) {
                    DeadInnerSelect = FirstSelectNode;
                  }
                }
              }
            }
          }
        }

        if (!StackNode) {
          StackNode = IREmit->_VBSL(OpSize::i128Bit, CurrentIR.GetNode(Op->VectorMask), Value1, Value2);
        }
        const bool MarkValid = StackOffset1 && StackOffset2;
        if (NarrowSelectSource) {
          if (SlowPath) {
            StoreStackValueAtOffset_Slow(StackNode, 0, MarkValid);
            TopSourceCache[0] = NarrowSelectSource;
          } else {
            StackData.setTop(StackMemberInfo {StackNode, NarrowSelectSource->Node, NarrowSelectSource->Size});
          }
        } else {
          StoreStackValue(StackNode, 0, MarkValid);
        }
        if (DeadVecMask) {
          // Remove CodeNode before removing its single-use mask producers so use counts stay valid.
          IREmit->Remove(CodeNode);
          IREmit->Remove(DeadVecMask);
          IREmit->Remove(DeadSelect);
          if (DeadInnerSelect) {
            IREmit->Remove(DeadInnerSelect);
          }
          continue;
        }
        break;
      }

      default: LOGMAN_THROW_A_FMT(false, "IROp was expected to be lowered");
      }
      IREmit->Remove(CodeNode);
    }

    auto Last = CurrentIR.at(BlockIROp->Last);
    --Last;
    auto [LastCodeNode, LastIROp] = Last();
    LOGMAN_THROW_A_FMT(IsBlockExit(LastIROp->Op), "must be exit");
    IREmit->SetWriteCursorBefore(LastCodeNode);
    SynchronizeStackValues();

    if (Plan.PreClearMask != 0) {
      for (uint8_t s = 0; s < 8; ++s) {
        if ((Plan.PreClearMask & (1U << s)) && TopValidCache[s] != StackSlot::VALID) {
          SetX87ValidTag(s, false);
        }
      }
    }

    if (Plan.ExitWritePinsMask || Plan.ExitInitPinsMask) {
      FlushExitPins(Plan.ExitSlotPin, Plan.ExitWritePinsMask, Plan.ExitInitPinsMask);
    }

    FlushCachedRegs(Plan.DeferContextFlush ? FlushMode::Deferred : FlushMode::BlockExit);
    CleanupDeferredDeadF32Ops(CurrentIR);
  }
}

fextl::unique_ptr<Pass> CreateX87StackOptimizationPass(const HostFeatures& Features, OpSize GPROpSize) {
  return fextl::make_unique<X87StackOptimization>(Features, GPROpSize);
}
} // namespace FEXCore::IR
