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

  // A signed 32-bit value is exact in binary64 and fits either FCVTZS destination.
  bool IsSigned32Input(const IRListView& IR, const IROp_Float_FromGPR_S* Convert) {
    if (Convert->SrcElementSize == OpSize::i32Bit) {
      return true;
    }
    // FILD m16 sign-extends the word to a 64-bit GPR before conversion.
    const auto* Src = IR.GetOp<IROp_Header>(Convert->Src);
    return Src->Op == OP_SBFE && Src->Size == OpSize::i64Bit && Src->C<IROp_Sbfe>()->Width <= 32;
  }

  // Even an inexact FILD m64 produces an integral double. Keep the conversion
  // itself, since it can round differently from the original integer.
  bool IsIntegralF64(const IROp_Header* Op) {
    return Op->Size == OpSize::i64Bit && Op->ElementSize == OpSize::i64Bit &&
           (Op->Op == OP_FLOAT_FROMGPR_S || Op->Op == OP_VECTOR_FTOI || Op->Op == OP_FLOAT_F64TOIWITHMODE);
  }

  // Fold FILD followed by FIST(P), FISTTP or FSTP without changing the memory
  // operation, its width or its ordering. Only the bits written by the store matter.
  void FoldIntegerStore(IREmitter* IREmit, const IRListView& IR, Ref Store, const IROp_Header* Op) {
    if (Op->Size != OpSize::i16Bit && Op->Size != OpSize::i32Bit) {
      return;
    }
    static_assert(IROp_StoreMem::Value_Index == IROp_StoreMemTSO::Value_Index);
    const auto Value = Op->Args[IROp_StoreMem::Value_Index];
    const auto* Cvt = IR.GetOp<IROp_Header>(Value);
    OrderedNodeWrapper Wide;
    if (Cvt->Op == OP_FLOAT_TOGPR_ZS && Cvt->C<IROp_Float_ToGPR_ZS>()->SrcElementSize == OpSize::i64Bit) {
      Wide = Cvt->C<IROp_Float_ToGPR_ZS>()->Scalar;
    } else if (Cvt->Op == OP_FLOAT_FTOF && Op->Size == OpSize::i32Bit && Cvt->Size == OpSize::i32Bit &&
               Cvt->C<IROp_Float_FToF>()->SrcElementSize == OpSize::i64Bit) {
      Wide = Cvt->C<IROp_Float_FToF>()->Scalar;
    } else {
      return;
    }

    const auto* Source = IR.GetOp<IROp_Header>(Wide);
    if (Source->Op != OP_FLOAT_FROMGPR_S || Source->Size != OpSize::i64Bit || !IsSigned32Input(IR, Source->C<IROp_Float_FromGPR_S>())) {
      return;
    }
    const auto* FromInt = Source->C<IROp_Float_FromGPR_S>();
    Ref Result = IR.GetNode(FromInt->Src);
    if (Cvt->Op == OP_FLOAT_FTOF) {
      if (IR.GetNode(Wide)->GetUses() != 1 || IR.GetNode(Value)->GetUses() != 1) {
        return;
      }
      // The first conversion was exact. Round once at the narrowing site,
      // since FLDCW may have changed the rounding mode since the FILD.
      IREmit->SetWriteCursorBefore(IR.GetNode(Value));
      Result = IREmit->_Float_FromGPR_S(OpSize::i32Bit, FromInt->SrcElementSize, Result);
    }
    IREmit->ReplaceNodeArgument(Store, IROp_StoreMem::Value_Index, Result);
  }

  // Whether an operation does the same with any host rounding mode. This only has to know what usually is around FISTP and FRNDINT.
  bool IgnoresRounding(const IRListView& CurrentIR, const IROp_Header* IROp) {
    switch (IROp->Op) {
    // Guest instruction boundaries, constants, and register/allocation plumbing
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_COPY:
    case OP_RMWHANDLE:
    case OP_ALLOCATEGPR:
    case OP_ALLOCATEFPR:
    case OP_ALLOCATEGPRAFTER:
    case OP_SPILLREGISTER:
    case OP_FILLREGISTER:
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
    // Pure non-rounding vector/bitwise/lane/constant operations
    case OP_LOADNAMEDVECTORCONSTANT:
    case OP_VECTORIMM:
    case OP_VCASTFROMGPR:
    case OP_VLOADTWOGPRS:
    case OP_VINSGPR:
    case OP_VINSELEMENT:
    case OP_VDUPELEMENT:
    case OP_VDUPFROMGPR:
    case OP_VEXTR:
    case OP_VZIP:
    case OP_VZIP2:
    case OP_VUNZIP:
    case OP_VUNZIP2:
    case OP_VTRN:
    case OP_VTRN2:
    case OP_VAND:
    case OP_VANDN:
    case OP_VOR:
    case OP_VXOR:
    case OP_VNOT:
    // IEEE 754 sign-bit ops and comparisons never depend on FPCR.RMode
    case OP_VFNEG:
    case OP_VFABS:
    case OP_FCMP:
    // FISTP with 64 bits truncates with this what is already rounded. The conversions for other sizes have a GPR result.
    case OP_VECTOR_FTOZS:
    // Integer flags
    case OP_ADDNZCV:
    case OP_ADDWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_CMPPAIRZ:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE: return true;
    // Explicit rounding modes ignore FPCR.RMode.
    case OP_VECTOR_FTOI: return IROp->C<IROp_Vector_FToI>()->Round != RoundMode::Host;
    case OP_VFTOISCALARINSERT: return IROp->C<IROp_VFToIScalarInsert>()->Round != RoundMode::Host;
    // Only a conversion to a smaller type rounds.
    case OP_FLOAT_FTOF: return IROp->ElementSize > IROp->C<IROp_Float_FToF>()->SrcElementSize;
    case OP_VFTOFSCALARINSERT: return IROp->ElementSize > IROp->C<IROp_VFToFScalarInsert>()->SrcElementSize;
    case OP_FLOAT_FROMGPR_S: return IROp->ElementSize == OpSize::i64Bit && IsSigned32Input(CurrentIR, IROp->C<IROp_Float_FromGPR_S>());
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
          if (IsHostRounding(IROp)) {
            // FRNDINT or FILD already produced an integral value. Do this before
            // expanding the rounding into a runtime dispatch on the control word.
            const auto Input = IROp->C<IROp_Vector_FToI>()->Vector;
            if (IsIntegralF64(CurrentIR.GetOp<IROp_Header>(Input))) {
              IREmit->ReplaceUsesWithAfter(CodeNode, CurrentIR.GetNode(Input), CodeNode);
              IREmit->Remove(CodeNode);
            }
            continue;
          }
          if (IROp->Op == OP_STOREMEM || IROp->Op == OP_STOREMEMTSO) {
            FoldIntegerStore(IREmit, CurrentIR, CodeNode, IROp);
          }
          if (Change && !IgnoresRounding(CurrentIR, IROp)) {
            Change = nullptr;
          }
          continue;
        }

        if (Change) {
          const auto Mode = CurrentIR.GetOp<IROp_SetRoundingMode>(Change)->RoundMode;
          uint64_t RC {};
          const bool KnownNearest = IREmit->IsValueConstant(Mode, &RC) && RC == 0;
          Ref LastInput = nullptr;
          Ref LastRounded = nullptr;
          const auto End = CurrentIR.at(CodeNode);
          for (auto It = CurrentIR.at(Change); It != End; ++It) {
            auto [Node, Op] = It();
            if (IsHostRounding(Op)) {
              // FNINIT supplies a constant RC. Keep a single explicit FRINT
              // instead of dispatching between all four modes at runtime.
              if (KnownNearest) {
                Op->CW<IROp_Vector_FToI>()->Round = RoundMode::Nearest;
                continue;
              }
              // Multiple non-popping FISTs can read the same stack value.
              // Reuse its rounding only inside this one control-word interval.
              const Ref Input = CurrentIR.GetNode(Op->C<IROp_Vector_FToI>()->Vector);
              if (Input != LastInput) {
                IREmit->SetWriteCursorBefore(Node);
                LastRounded = IREmit->_Float_F64ToIWithMode(Input, CurrentIR.GetNode(Mode));
                LastInput = Input;
              }
              IREmit->ReplaceUsesWithAfter(Node, LastRounded, Node);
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
