// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Coalesces surviving avx_high zero-stores and vzeroupper clears into ClearAvxHigh(Mask)
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>

namespace FEXCore::IR {
namespace {
  constexpr uint32_t HighBegin = offsetof(Core::CPUState, avx_high);
  constexpr uint32_t HighSize = sizeof(Core::CPUState::avx_high[0]);
  constexpr uint32_t HighEnd = HighBegin + sizeof(Core::CPUState::avx_high);

  bool IsZeroGPR(const IRListView& IR, OrderedNodeWrapper Wrap) {
    if (Wrap.IsInvalid()) {
      return false;
    }
    const auto* Op = IR.GetOp<IROp_Header>(Wrap);
    if (Op->Op == OP_CONSTANT) {
      return Op->C<IROp_Constant>()->Constant == 0;
    }
    if (Op->Op == OP_INLINECONSTANT) {
      return Op->C<IROp_InlineConstant>()->Constant == 0;
    }
    return false;
  }

  bool IsRemovableZeroProducer(const IRListView& IR, Ref Node) {
    if (!Node) {
      return false;
    }
    const auto Op = IR.GetOp<IROp_Header>(Node)->Op;
    return Op != OP_INLINECONSTANT && Op != OP_DUMMY;
  }

  bool IsZeroFPR(const IRListView& IR, OrderedNodeWrapper Wrap) {
    if (Wrap.IsInvalid()) {
      return false;
    }
    const auto* Op = IR.GetOp<IROp_Header>(Wrap);
    if (Op->Op == OP_LOADNAMEDVECTORCONSTANT) {
      return Op->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
    }
    if (Op->Op == OP_VECTORIMM) {
      return Op->C<IROp_VectorImm>()->Immediate == 0;
    }
    return false;
  }

  uint16_t ExactAvxHighSlotMask(uint32_t Offset, uint32_t Bytes) {
    if (Bytes == 0 || Offset < HighBegin || Offset + Bytes > HighEnd) {
      return 0;
    }
    if (((Offset - HighBegin) % HighSize) != 0 || (Bytes % HighSize) != 0) {
      return 0;
    }
    const uint32_t FirstSlot = (Offset - HighBegin) / HighSize;
    const uint32_t Count = Bytes / HighSize;
    return static_cast<uint16_t>(((1U << Count) - 1U) << FirstSlot);
  }

  uint16_t OverlapAvxHighSlotMask(uint32_t Offset, uint32_t Bytes) {
    if (Bytes == 0 || Offset >= HighEnd || (Offset + Bytes) <= HighBegin) {
      return 0;
    }
    const uint32_t Begin = std::max(Offset, HighBegin) - HighBegin;
    const uint32_t End = std::min(Offset + Bytes, HighEnd) - HighBegin;
    const uint32_t FirstSlot = Begin / HighSize;
    const uint32_t LastSlot = (End - 1U) / HighSize;
    uint16_t Mask = 0;
    for (uint32_t Slot = FirstSlot; Slot <= LastSlot; ++Slot) {
      Mask |= static_cast<uint16_t>(1U << Slot);
    }
    return Mask;
  }

  bool OverlapsAvxHigh(uint32_t Offset, uint32_t Bytes) {
    return Bytes != 0 && Offset < HighEnd && (Offset + Bytes) > HighBegin;
  }

  class AvxHighDirtyMaskPass final : public Pass {
  public:
    void Run(IREmitter* IREmit) override {
      const auto CurrentIR = IREmit->ViewIR();
      const auto* Header = CurrentIR.GetHeader();
      if (!Header->HasAVXHigh || Header->BlockCount == 0) {
        return;
      }

      FEXCORE_PROFILE_SCOPED("PassManager::AvxHighDirtyMask");

      fextl::vector<Ref> MaybeDeadZeros;

      for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
        const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
        auto It = CurrentIR.at(BlockOp->Begin);
        const auto End = CurrentIR.at(BlockOp->Last);

        uint16_t PendingZeroMask = 0;
        uint16_t PendingDirtyMask = 0;
        Ref FirstDirtyAnchor = nullptr;

        auto FlushPendingZeroBefore = [&](Ref Anchor) {
          if (PendingZeroMask != 0) {
            IREmit->SetWriteCursorBefore(Anchor);
            IREmit->_ClearAvxHigh(PendingZeroMask);
            PendingZeroMask = 0;
          }
        };

        auto FlushPendingDirty = [&]() {
          if (PendingDirtyMask != 0) {
            IREmit->SetWriteCursorBefore(FirstDirtyAnchor);
            IREmit->_MarkAvxHighDirty(PendingDirtyMask);
            PendingDirtyMask = 0;
            FirstDirtyAnchor = nullptr;
          }
        };

        while (It != End) {
          auto Next = It;
          ++Next;
          auto [CodeNode, IROp] = It();

          uint16_t ZeroSlots = 0;
          uint16_t DirtySlots = 0;
          bool MatchedZeroOp = false;
          Ref DeadArg0 = nullptr;
          Ref DeadArg1 = nullptr;

          if (IROp->Op == OP_CONTEXTCLEAR) {
            const auto* ClearOp = IROp->C<IROp_ContextClear>();
            ZeroSlots = ExactAvxHighSlotMask(ClearOp->Offset, ClearOp->Size);
            MatchedZeroOp = ZeroSlots != 0;
          } else if (IROp->Op == OP_STORECONTEXT) {
            const auto* StoreOp = IROp->C<IROp_StoreContext>();
            const uint32_t Bytes = IR::OpSizeToSize(IROp->Size);
            const uint16_t ExactSlots = ExactAvxHighSlotMask(StoreOp->Offset, Bytes);
            if (ExactSlots != 0 && StoreOp->Class == RegClass::FPR && IsZeroFPR(CurrentIR, StoreOp->Value)) {
              ZeroSlots = ExactSlots;
              MatchedZeroOp = true;
              DeadArg0 = CurrentIR.GetNode(StoreOp->Value);
            } else {
              const uint16_t Overlap = OverlapAvxHighSlotMask(StoreOp->Offset, Bytes);
              if (Overlap != 0 && !(StoreOp->Class == RegClass::GPR && IsZeroGPR(CurrentIR, StoreOp->Value))) {
                DirtySlots = Overlap;
              }
            }
          } else if (IROp->Op == OP_STORECONTEXTPAIR) {
            const auto* StoreOp = IROp->C<IROp_StoreContextPair>();
            const uint32_t ElemBytes = IR::OpSizeToSize(IROp->Size);
            const uint16_t ExactSlots = ExactAvxHighSlotMask(StoreOp->Offset, ElemBytes * 2U);
            const bool Zero1 = StoreOp->Class == RegClass::GPR ? IsZeroGPR(CurrentIR, StoreOp->Value1) : IsZeroFPR(CurrentIR, StoreOp->Value1);
            const bool Zero2 = StoreOp->Class == RegClass::GPR ? IsZeroGPR(CurrentIR, StoreOp->Value2) : IsZeroFPR(CurrentIR, StoreOp->Value2);
            if (ExactSlots != 0 && Zero1 && Zero2 &&
                ((StoreOp->Class == RegClass::GPR && IROp->Size == OpSize::i64Bit) ||
                 (StoreOp->Class == RegClass::FPR && IROp->Size == OpSize::i128Bit))) {
              ZeroSlots = ExactSlots;
              MatchedZeroOp = true;
              DeadArg0 = CurrentIR.GetNode(StoreOp->Value1);
              DeadArg1 = CurrentIR.GetNode(StoreOp->Value2);
            } else {
              if (!Zero1) {
                DirtySlots |= OverlapAvxHighSlotMask(StoreOp->Offset, ElemBytes);
              }
              if (!Zero2) {
                DirtySlots |= OverlapAvxHighSlotMask(StoreOp->Offset + ElemBytes, ElemBytes);
              }
            }
          } else if (IROp->Op == OP_STORECONTEXTINDEXED) {
            const auto* StoreOp = IROp->C<IROp_StoreContextIndexed>();
            if (StoreOp->BaseOffset >= HighBegin && StoreOp->BaseOffset < HighEnd) {
              DirtySlots = 0xFFFFU;
            }
          }

          if (MatchedZeroOp) {
            if ((PendingDirtyMask & ZeroSlots) != 0) {
              FlushPendingDirty();
            }
            PendingZeroMask |= ZeroSlots;
            IREmit->Remove(CodeNode);
            if (IsRemovableZeroProducer(CurrentIR, DeadArg0)) {
              MaybeDeadZeros.push_back(DeadArg0);
            }
            if (DeadArg1 != DeadArg0 && IsRemovableZeroProducer(CurrentIR, DeadArg1)) {
              MaybeDeadZeros.push_back(DeadArg1);
            }
            It = Next;
            continue;
          }

          if (DirtySlots != 0) {
            if ((PendingZeroMask & DirtySlots) != 0) {
              FlushPendingZeroBefore(CodeNode);
            }
            if (PendingDirtyMask == 0) {
              FirstDirtyAnchor = CodeNode;
            }
            PendingDirtyMask |= DirtySlots;
            It = Next;
            continue;
          }

          if (PendingZeroMask != 0 || PendingDirtyMask != 0) {
            const bool IsNonAvxHighContextAccess =
              IROp->Op == OP_INLINECONSTANT || IROp->Op == OP_STOREREGISTER || IROp->Op == OP_LOADREGISTER ||
              (IROp->Op == OP_STORECONTEXT && !OverlapsAvxHigh(IROp->C<IROp_StoreContext>()->Offset, IR::OpSizeToSize(IROp->Size))) ||
              (IROp->Op == OP_STORECONTEXTPAIR &&
               !OverlapsAvxHigh(IROp->C<IROp_StoreContextPair>()->Offset, IR::OpSizeToSize(IROp->Size) * 2U)) ||
              (IROp->Op == OP_LOADCONTEXT && !OverlapsAvxHigh(IROp->C<IROp_LoadContext>()->Offset, IR::OpSizeToSize(IROp->Size))) ||
              (IROp->Op == OP_LOADCONTEXTPAIR &&
               !OverlapsAvxHigh(IROp->C<IROp_LoadContextPair>()->Offset, IR::OpSizeToSize(IROp->Size) * 2U));

            const bool IsBarrier = !IsNonAvxHighContextAccess && (IR::HasSideEffects(IROp->Op) || IR::CanFault(IROp->Op));
            if (PendingDirtyMask != 0 && (IsBarrier || IROp->Op == OP_CLEARAVXHIGH)) {
              FlushPendingDirty();
            }
            if (PendingZeroMask != 0) {
              bool MustFlushZero = IsBarrier;
              if (!MustFlushZero) {
                if (IROp->Op == OP_LOADCONTEXT) {
                  const auto* LoadOp = IROp->C<IROp_LoadContext>();
                  MustFlushZero = OverlapsAvxHigh(LoadOp->Offset, IR::OpSizeToSize(IROp->Size));
                } else if (IROp->Op == OP_LOADCONTEXTPAIR) {
                  const auto* LoadOp = IROp->C<IROp_LoadContextPair>();
                  MustFlushZero = OverlapsAvxHigh(LoadOp->Offset, IR::OpSizeToSize(IROp->Size) * 2U);
                } else if (IROp->Op == OP_LOADCONTEXTINDEXED) {
                  const auto* LoadOp = IROp->C<IROp_LoadContextIndexed>();
                  MustFlushZero = LoadOp->BaseOffset >= HighBegin && LoadOp->BaseOffset < HighEnd;
                }
              }
              if (MustFlushZero) {
                FlushPendingZeroBefore(CodeNode);
              }
            }
          }

          It = Next;
        }

        FlushPendingDirty();
        FlushPendingZeroBefore(CurrentIR.GetNode(BlockOp->Last));
      }

      std::sort(MaybeDeadZeros.begin(), MaybeDeadZeros.end());
      MaybeDeadZeros.erase(std::unique(MaybeDeadZeros.begin(), MaybeDeadZeros.end()), MaybeDeadZeros.end());
      for (Ref Node : MaybeDeadZeros) {
        if (Node && Node->GetUses() == 0 && CurrentIR.GetOp<IROp_Header>(Node)->Op != OP_DUMMY) {
          IREmit->Remove(Node);
        }
      }
    }
  };
} // namespace

fextl::unique_ptr<Pass> CreateAvxHighDirtyMaskPass() {
  return fextl::make_unique<AvxHighDirtyMaskPass>();
}
} // namespace FEXCore::IR
