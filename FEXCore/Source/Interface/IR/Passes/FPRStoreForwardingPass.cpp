// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Forwards and eliminates overwritten FPRFixed StoreRegister ops within fault-free regions
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>

#include <array>
#include <cstdint>

namespace FEXCore::IR {
namespace {
  constexpr uint32_t XmmBegin = offsetof(Core::CPUState, xmm);
  constexpr uint32_t XmmEnd = XmmBegin + sizeof(Core::CPUState::xmm);
  constexpr uint32_t MaxPendingLoads = 8;
  constexpr uint32_t MaxForwardSpan = 28;

  bool OverlapsXmm(uint32_t Offset, uint32_t Bytes) {
    return Bytes != 0 && Offset < XmmEnd && (Offset + Bytes) > XmmBegin;
  }

  bool IsFPRForwardBarrier(const IROp_Header* IROp) {
    if (IR::CanFault(IROp->Op)) {
      return true;
    }
    if (!IR::HasSideEffects(IROp->Op)) {
      return false;
    }
    switch (IROp->Op) {
    case OP_GUESTOPCODE:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_LOADPF:
    case OP_STOREPF:
    case OP_LOADAF:
    case OP_STOREAF:
    case OP_LOADNZCV:
    case OP_STORENZCV:
    case OP_LOADDF:
    case OP_STOREAPFLG:
    case OP_CLEARAVXHIGH:
    case OP_MARKAVXHIGHDIRTY: return false;
    case OP_LOADCONTEXT: return OverlapsXmm(IROp->C<IROp_LoadContext>()->Offset, IR::OpSizeToSize(IROp->Size));
    case OP_STORECONTEXT: return OverlapsXmm(IROp->C<IROp_StoreContext>()->Offset, IR::OpSizeToSize(IROp->Size));
    case OP_LOADCONTEXTPAIR: return OverlapsXmm(IROp->C<IROp_LoadContextPair>()->Offset, IR::OpSizeToSize(IROp->Size) * 2U);
    case OP_STORECONTEXTPAIR: return OverlapsXmm(IROp->C<IROp_StoreContextPair>()->Offset, IR::OpSizeToSize(IROp->Size) * 2U);
    default: return true;
    }
  }

  struct PendingFPRStore {
    Ref StoreNode {};
    OpSize Size {};
    uint32_t StorePos {};
    uint32_t NumLoads {};
    bool Overflowed {};
    std::array<Ref, MaxPendingLoads> Loads {};
  };

  bool AllUsesWithinWindow(const IRListView& IR, Ref LoadNode, Ref WindowEndInclusive) {
    const uint32_t ExpectedUses = LoadNode->GetUses();
    if (ExpectedUses == 0) {
      return true;
    }
    const uintptr_t ListBase = IR.GetListData();
    const uint32_t NodeOffset = LoadNode->Wrapped(ListBase).NodeOffset;

    auto It = IR.at(LoadNode);
    ++It;
    auto End = IR.at(WindowEndInclusive);
    ++End;

    uint32_t FoundUses = 0;
    while (It != End) {
      auto [CurNode, CurOp] = It();
      const uint8_t NumArgs = IR::GetArgs(CurOp->Op);
      for (uint8_t a = 0; a < NumArgs; ++a) {
        if (CurOp->Args[a].NodeOffset == NodeOffset) {
          ++FoundUses;
        }
      }
      if (FoundUses == ExpectedUses) {
        return true;
      }
      ++It;
    }
    return false;
  }

  class FPRStoreForwardingPass final : public Pass {
  public:
    void Run(IREmitter* IREmit) override {
      const auto CurrentIR = IREmit->ViewIR();
      if (CurrentIR.GetHeader()->BlockCount == 0) {
        return;
      }

      FEXCORE_PROFILE_SCOPED("PassManager::FPRStoreForwarding");

      for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
        const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
        auto It = CurrentIR.at(BlockOp->Begin);
        const auto End = CurrentIR.at(BlockOp->Last);

        std::array<PendingFPRStore, 16> Pending {};
        uint16_t ActiveMask = 0;
        uint32_t CurPos = 0;

        while (It != End) {
          auto Next = It;
          ++Next;
          auto [CodeNode, IROp] = It();
          ++CurPos;

          if (IROp->Op == OP_LOADREGISTER) {
            const auto* LoadOp = IROp->C<IROp_LoadRegister>();
            if (LoadOp->Class == RegClass::FPR && LoadOp->Reg < 16) {
              const uint32_t Reg = LoadOp->Reg;
              if (ActiveMask & (1U << Reg)) {
                auto& Entry = Pending[Reg];
                if (!Entry.Overflowed && Entry.Size == IROp->Size && Entry.NumLoads < MaxPendingLoads) {
                  Entry.Loads[Entry.NumLoads++] = CodeNode;
                } else {
                  Entry.Overflowed = true;
                }
              }
            }
            It = Next;
            continue;
          }

          if (IROp->Op == OP_STOREREGISTER) {
            const PhysicalRegister Phys(CodeNode);
            if (Phys.AsRegClass() == RegClass::FPRFixed && Phys.Reg < 16) {
              const uint32_t Reg = Phys.Reg;
              if (ActiveMask & (1U << Reg)) {
                const auto& Entry = Pending[Reg];
                const bool SizeMatches = Entry.Size == IROp->Size;
                const bool WithinSpan = Entry.NumLoads == 0 || (CurPos - Entry.StorePos) <= MaxForwardSpan;
                if (!Entry.Overflowed && SizeMatches && WithinSpan) {
                  const auto* PrevStoreOp = CurrentIR.GetOp<IROp_Header>(Entry.StoreNode);
                  Ref Val = CurrentIR.GetNode(PrevStoreOp->Args[0]);
                  if (Val && CurrentIR.GetOp<IROp_Header>(Val)->Op != OP_DUMMY) {
                    const auto ValOp = CurrentIR.GetOp<IROp_Header>(Val)->Op;
                    uint32_t ForwardedUses = 0;
                    for (uint32_t i = 0; i < Entry.NumLoads; ++i) {
                      ForwardedUses += Entry.Loads[i]->GetUses();
                    }
                    // Never leave a 0-use value node behind (RA would keep its register live until block end).
                    const bool SafeDeadDrop = ForwardedUses > 0 || Val->GetUses() > 1 || ValOp == OP_LOADREGISTER;
                    bool CanForward = SafeDeadDrop;
                    for (uint32_t i = 0; CanForward && i < Entry.NumLoads; ++i) {
                      if (!AllUsesWithinWindow(CurrentIR, Entry.Loads[i], CodeNode)) {
                        CanForward = false;
                      }
                    }

                    if (CanForward) {
                      auto EndExcl = CurrentIR.at(CodeNode);
                      ++EndExcl;
                      for (uint32_t i = 0; i < Entry.NumLoads; ++i) {
                        Ref LoadNode = Entry.Loads[i];
                        auto Begin = CurrentIR.at(LoadNode);
                        ++Begin;
                        IREmit->ReplaceAllUsesWithRange(LoadNode, Val, Begin, EndExcl);
                        if (LoadNode->GetUses() == 0) {
                          IREmit->Remove(LoadNode);
                        }
                      }
                      IREmit->Remove(Entry.StoreNode);
                      if (Val->GetUses() == 0 && ValOp == OP_LOADREGISTER) {
                        const auto* ValLoadOp = CurrentIR.GetOp<IROp_Header>(Val)->C<IROp_LoadRegister>();
                        if (ValLoadOp->Class == RegClass::FPR && ValLoadOp->Reg < 16 && (ActiveMask & (1U << ValLoadOp->Reg))) {
                          auto& SrcEntry = Pending[ValLoadOp->Reg];
                          for (uint32_t k = 0; k < SrcEntry.NumLoads; ++k) {
                            if (SrcEntry.Loads[k] == Val) {
                              SrcEntry.Loads[k] = SrcEntry.Loads[--SrcEntry.NumLoads];
                              break;
                            }
                          }
                        }
                        IREmit->Remove(Val);
                      }
                    }
                  }
                }
              }

              Pending[Reg] = PendingFPRStore {
                .StoreNode = CodeNode,
                .Size = IROp->Size,
                .StorePos = CurPos,
                .NumLoads = 0,
                .Overflowed = false,
                .Loads = {},
              };
              ActiveMask |= static_cast<uint16_t>(1U << Reg);
            }
            It = Next;
            continue;
          }

          if (ActiveMask != 0 && IsFPRForwardBarrier(IROp)) {
            ActiveMask = 0;
          }

          It = Next;
        }
      }
    }
  };
} // namespace

fextl::unique_ptr<Pass> CreateFPRStoreForwardingPass() {
  return fextl::make_unique<FPRStoreForwardingPass>();
}
} // namespace FEXCore::IR
