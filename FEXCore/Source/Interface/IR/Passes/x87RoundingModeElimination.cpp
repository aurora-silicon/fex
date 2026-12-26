// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Removes changes of the host rounding mode that only x87 roundings to integer see
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>

namespace FEXCore::IR {

namespace {

  // FISTP and FRNDINT round with this, and CVTSD2SI on hosts without FRINTTS. It can take the rounding mode from a register instead of the
  // host. That is right for CVTSD2SI as well, because FLDCW changes the mode of the host for it too.
  bool IsHostRounding(const IROp_Header* IROp) {
    return IROp->Op == OP_VECTOR_FTOI && IROp->Size == OpSize::i64Bit && IROp->ElementSize == OpSize::i64Bit &&
           IROp->C<IROp_Vector_FToI>()->Round == RoundMode::Host;
  }

  // Whether an operation does the same with any host rounding mode. This only has to know what usually is around FISTP and FRNDINT.
  bool IgnoresRounding(const IROp_Header* IROp) {
    switch (IROp->Op) {
    // Guest instruction boundaries and constants
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    // Moves between registers, context and memory
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_LOADCONTEXT:
    case OP_LOADCONTEXTPAIR:
    case OP_LOADCONTEXTINDEXED:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_LOADMEM:
    case OP_LOADMEMSIGNED:
    case OP_LOADMEMPAIR:
    case OP_LOADMEMTSO:
    case OP_STOREMEM:
    case OP_STOREMEMPAIR:
    case OP_STOREMEMTSO:
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_POP:
    case OP_POPTWO:
    case OP_VMOV:
    // FISTP with 64 bits truncates with this what is already rounded. The conversions for other sizes have a GPR result.
    case OP_VECTOR_FTOZS:
    // Integer flags
    case OP_ADDNZCV:
    case OP_ADDWITHFLAGS:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_STORENZCV: return true;
    // Only a conversion to a smaller type rounds.
    case OP_FLOAT_FTOF: return IROp->Size > IROp->C<IROp_Float_FToF>()->SrcElementSize;
    // Everything else with a GPR result and without side effects: integer arithmetic, and moves and truncating conversions from FPRs
    default: return GetRegClass(IROp->Op) == RegClass::GPR && !HasSideEffects(IROp->Op);
    }
  }

  // Old compilers switch the x87 rounding mode to truncate and back around each conversion of a float to an integer, and C libraries
  // do the same with other modes for floor() and ceil(). With reduced precision, FLDCW sets the rounding mode of the host, which is
  // very slow. This makes the roundings between two such changes take the mode from a register, so that the first change isn't needed.
  //
  // If the block is left between the two, because of a fault, RestoreFPCRFromHostPC does the first change.
  class X87RoundingModeElimination final : public Pass {
  public:
    void Run(IREmitter* IREmit) override;
  };

  void X87RoundingModeElimination::Run(IREmitter* IREmit) {
    FEXCORE_PROFILE_SCOPED("PassManager::x87RoundingMode");

    const auto CurrentIR = IREmit->ViewIR();
    if (!CurrentIR.GetHeader()->HasX87) {
      return;
    }

    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      IREmit->SetCurrentCodeBlock(BlockNode);

      // The last change of only the rounding mode, as long as only operations that IsHostRounding accepts depend on it
      Ref Change = nullptr;

      for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
        if (IROp->Op != OP_SETROUNDINGMODE) {
          if (Change && !IsHostRounding(IROp) && !IgnoresRounding(IROp)) {
            Change = nullptr;
          }
          continue;
        }

        if (Change) {
          const Ref Mode = CurrentIR.GetNode(CurrentIR.GetOp<IROp_SetRoundingMode>(Change)->RoundMode);
          const auto End = CurrentIR.at(CodeNode);
          for (auto It = CurrentIR.at(Change); It != End; ++It) {
            auto [Node, Op] = It();
            if (IsHostRounding(Op)) {
              IREmit->SetWriteCursorBefore(Node);
              const Ref Rounded = IREmit->_Float_F64ToIWithMode(CurrentIR.GetNode(Op->C<IROp_Vector_FToI>()->Vector), Mode);
              IREmit->ReplaceUsesWithAfter(Node, Rounded, Node);
              IREmit->Remove(Node);
            } else if (Op->Op == OP_GUESTOPCODE) {
              Op->CW<IROp_GuestOpcode>()->RoundingInFCW = true;
            }
          }
          IREmit->Remove(Change);
        }

        // A change through MXCSR also sets how denormals are handled.
        Change = IROp->C<IROp_SetRoundingMode>()->SetDAZ ? nullptr : CodeNode;
      }
    }
  }

} // namespace

fextl::unique_ptr<Pass> CreateX87RoundingModeEliminationPass() {
  return fextl::make_unique<X87RoundingModeElimination>();
}

} // namespace FEXCore::IR
