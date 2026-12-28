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

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <optional>

namespace FEXCore::IR {

namespace {

  constexpr bool RangesOverlap(uint32_t OffA, uint32_t SizeA, uint32_t OffB, uint32_t SizeB) {
    return SizeA != 0 && SizeB != 0 && OffA < (OffB + SizeB) && OffB < (OffA + SizeA);
  }

  bool TryGetConstValue(const IRListView& IR, OrderedNodeWrapper Wrap, uint64_t& OutVal) {
    if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
      return false;
    }
    const auto* H = IR.GetOp<IROp_Header>(Wrap);
    if (H->Op == OP_CONSTANT) {
      OutVal = H->C<IROp_Constant>()->Constant;
      return true;
    }
    if (H->Op == OP_INLINECONSTANT) {
      OutVal = H->C<IROp_InlineConstant>()->Constant;
      return true;
    }
    return false;
  }

  void ComputeKnownBits32(const IRListView& IR, Ref Node, uint32_t& KnownZero, uint32_t& KnownOne, uint32_t Depth = 0) {
    KnownZero = 0;
    KnownOne = 0;
    if (!Node || Depth > 16) {
      return;
    }
    const auto* H = IR.GetOp<IROp_Header>(Node);
    switch (H->Op) {
    case OP_CONSTANT: {
      const uint32_t V = static_cast<uint32_t>(H->C<IROp_Constant>()->Constant);
      KnownOne = V;
      KnownZero = ~V;
      return;
    }
    case OP_INLINECONSTANT: {
      const uint32_t V = static_cast<uint32_t>(H->C<IROp_InlineConstant>()->Constant);
      KnownOne = V;
      KnownZero = ~V;
      return;
    }
    case OP_OR: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(IR, IR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(IR, IR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownOne = O1 | O2;
      KnownZero = Z1 & Z2;
      return;
    }
    case OP_AND:
    case OP_ANDWITHFLAGS: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(IR, IR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(IR, IR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownZero = Z1 | Z2;
      KnownOne = O1 & O2;
      return;
    }
    case OP_ANDN:
    case OP_ANDNWITHFLAGS: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(IR, IR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(IR, IR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownZero = Z1 | O2;
      KnownOne = O1 & Z2;
      return;
    }
    case OP_XOR: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(IR, IR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(IR, IR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownZero = (Z1 & Z2) | (O1 & O2);
      KnownOne = (Z1 & O2) | (O1 & Z2);
      return;
    }
    case OP_NOT: {
      uint32_t Z1, O1;
      ComputeKnownBits32(IR, IR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      KnownZero = O1;
      KnownOne = Z1;
      return;
    }
    case OP_BFE: {
      const auto* Op = H->C<IROp_Bfe>();
      if (Op->Width == 0) {
        return;
      }
      if (Op->lsb < 32) {
        uint32_t SZ, SO;
        ComputeKnownBits32(IR, IR.GetNode(Op->Src), SZ, SO, Depth + 1);
        const uint32_t Avail = std::min<uint32_t>(Op->Width, 32U - Op->lsb);
        const uint32_t SrcMask = Avail >= 32U ? ~0U : ((1U << Avail) - 1U);
        KnownOne = (SO >> Op->lsb) & SrcMask;
        KnownZero = (SZ >> Op->lsb) & SrcMask;
      }
      if (Op->Width < 32U) {
        KnownZero |= ~((1U << Op->Width) - 1U);
      }
      return;
    }
    case OP_BFI: {
      const auto* Op = H->C<IROp_Bfi>();
      if (Op->Width == 0) {
        return;
      }
      uint32_t DZ, DO;
      ComputeKnownBits32(IR, IR.GetNode(Op->Dest), DZ, DO, Depth + 1);
      if (Op->lsb >= 32) {
        KnownZero = DZ;
        KnownOne = DO;
        return;
      }
      uint32_t SZ, SO;
      ComputeKnownBits32(IR, IR.GetNode(Op->Src), SZ, SO, Depth + 1);
      const uint32_t Avail = std::min<uint32_t>(Op->Width, 32U - Op->lsb);
      const uint32_t FieldMask = (Avail >= 32U ? ~0U : ((1U << Avail) - 1U)) << Op->lsb;
      KnownZero = (DZ & ~FieldMask) | ((SZ << Op->lsb) & FieldMask);
      KnownOne = (DO & ~FieldMask) | ((SO << Op->lsb) & FieldMask);
      return;
    }
    case OP_BFXIL: {
      const auto* Op = H->C<IROp_Bfxil>();
      if (Op->Width == 0) {
        return;
      }
      uint32_t DZ, DO;
      ComputeKnownBits32(IR, IR.GetNode(Op->Dest), DZ, DO, Depth + 1);
      const uint32_t LowMask = Op->Width >= 32U ? ~0U : ((1U << Op->Width) - 1U);
      KnownZero = DZ & ~LowMask;
      KnownOne = DO & ~LowMask;
      if (Op->lsb < 32) {
        uint32_t SZ, SO;
        ComputeKnownBits32(IR, IR.GetNode(Op->Src), SZ, SO, Depth + 1);
        const uint32_t Avail = std::min<uint32_t>(Op->Width, 32U - Op->lsb);
        const uint32_t SrcMask = Avail >= 32U ? ~0U : ((1U << Avail) - 1U);
        KnownZero |= (SZ >> Op->lsb) & SrcMask;
        KnownOne |= (SO >> Op->lsb) & SrcMask;
      }
      return;
    }
    case OP_LSHL: {
      uint64_t ShiftVal {};
      if (TryGetConstValue(IR, H->Args[1], ShiftVal) && ShiftVal < 32U) {
        uint32_t SZ, SO;
        ComputeKnownBits32(IR, IR.GetNode(H->Args[0]), SZ, SO, Depth + 1);
        const uint32_t S = static_cast<uint32_t>(ShiftVal);
        KnownOne = SO << S;
        KnownZero = (SZ << S) | (S == 0 ? 0U : ((1U << S) - 1U));
      }
      return;
    }
    case OP_LSHR: {
      uint64_t ShiftVal {};
      if (TryGetConstValue(IR, H->Args[1], ShiftVal) && ShiftVal < 32U) {
        uint32_t SZ, SO;
        ComputeKnownBits32(IR, IR.GetNode(H->Args[0]), SZ, SO, Depth + 1);
        const uint32_t S = static_cast<uint32_t>(ShiftVal);
        const uint32_t LowMask = S == 0 ? ~0U : ((1U << (32U - S)) - 1U);
        KnownOne = (SO >> S) & LowMask;
        KnownZero = (SZ >> S) & LowMask;
        if (H->Size == OpSize::i32Bit && S != 0) {
          KnownZero |= ~LowMask;
        }
      }
      return;
    }
    default: return;
    }
  }

  std::optional<uint32_t> GetKnownRoundingModeArg(const IRListView& IR, Ref Mode) {
    uint32_t KnownZero = 0;
    uint32_t KnownOne = 0;
    ComputeKnownBits32(IR, Mode, KnownZero, KnownOne);
    if (((KnownZero | KnownOne) & 3U) == 3U) {
      return KnownOne & 3U;
    }
    return std::nullopt;
  }

  std::optional<uint32_t> GetKnownFCWRoundingMode(const IRListView& IR, Ref FCW) {
    uint32_t KnownZero = 0;
    uint32_t KnownOne = 0;
    ComputeKnownBits32(IR, FCW, KnownZero, KnownOne);
    if (((KnownZero | KnownOne) & 0x0C00U) == 0x0C00U) {
      return (KnownOne >> 10) & 3U;
    }
    return std::nullopt;
  }

  constexpr RoundMode MapX86RoundMode(uint32_t RC) {
    switch (RC & 3U) {
    case 0: return RoundMode::Nearest;
    case 1: return RoundMode::NegInfinity;
    case 2: return RoundMode::PosInfinity;
    default: return RoundMode::TowardsZero;
    }
  }

  // Returns the FCW node if Mode directly extracts FCW[11:10].
  Ref TryExtractFCWFromMode(const IRListView& IR, Ref Mode) {
    if (!Mode) {
      return nullptr;
    }
    const auto* H = IR.GetOp<IROp_Header>(Mode);
    if (H->Op == OP_BFE) {
      const auto* Op = H->C<IROp_Bfe>();
      if (Op->Width == 2 && Op->lsb == 10) {
        return IR.GetNode(Op->Src);
      }
    } else if (H->Op == OP_AND) {
      uint64_t Mask = 0;
      OrderedNodeWrapper Other {};
      if (TryGetConstValue(IR, H->Args[1], Mask)) {
        Other = H->Args[0];
      } else if (TryGetConstValue(IR, H->Args[0], Mask)) {
        Other = H->Args[1];
      }
      if ((Mask & 3ULL) == 3ULL && !Other.IsInvalid() && !Other.IsImmediate()) {
        const auto* OtherH = IR.GetOp<IROp_Header>(Other);
        if (OtherH->Op == OP_LSHR) {
          uint64_t Shift = 0;
          if (TryGetConstValue(IR, OtherH->Args[1], Shift) && Shift == 10) {
            return IR.GetNode(OtherH->Args[0]);
          }
        }
      }
    }
    return nullptr;
  }

  bool MatchesHostRM(const IRListView& IR, Ref Mode, std::optional<uint32_t> ModeKnownRC, Ref HostMode, Ref HostFCW,
                     std::optional<uint32_t> HostKnownRC) {
    if (HostMode != nullptr && Mode == HostMode) {
      return true;
    }
    if (ModeKnownRC.has_value() && HostKnownRC.has_value() && *ModeKnownRC == *HostKnownRC) {
      return true;
    }
    if (HostFCW != nullptr) {
      if (Ref ModeFCW = TryExtractFCWFromMode(IR, Mode); ModeFCW != nullptr && ModeFCW == HostFCW) {
        return true;
      }
      if (ModeKnownRC.has_value()) {
        const auto HostFCWRC = GetKnownFCWRoundingMode(IR, HostFCW);
        if (HostFCWRC.has_value() && *HostFCWRC == *ModeKnownRC) {
          return true;
        }
      }
    }
    return false;
  }

  bool IsOnlyUsedByTruncToInt(const IRListView& IR, Ref FToINode, Ref EndNode) {
    const uint32_t ExpectedUses = FToINode->GetUses();
    if (ExpectedUses == 0 || FToINode == EndNode) {
      return false;
    }
    const uint32_t TargetOff = IR.WrapNode(FToINode).NodeOffset;
    uint32_t FoundUses = 0;
    auto It = IR.at(FToINode);
    ++It;
    while (true) {
      auto [Node, Op] = It();
      if (Node == EndNode) {
        break;
      }
      const uint8_t NumArgs = IR::GetArgs(Op->Op);
      for (uint8_t i = 0; i < NumArgs; ++i) {
        if (Op->Args[i].NodeOffset == TargetOff) {
          if (Op->Op != OP_VECTOR_FTOZS && Op->Op != OP_FLOAT_TOGPR_ZS) {
            return false;
          }
          ++FoundUses;
        }
      }
      ++It;
    }
    return FoundUses == ExpectedUses;
  }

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
  bool IsIntegralF64(const IRListView& IR, const IROp_Header* Op, uint32_t Depth = 0) {
    if (Depth > 4) {
      return false;
    }
    if (Op->Op == OP_LOADNAMEDVECTORCONSTANT) {
      return Op->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
    }
    if (Op->Size != OpSize::i64Bit || Op->ElementSize != OpSize::i64Bit) {
      return false;
    }
    switch (Op->Op) {
    case OP_FLOAT_FROMGPR_S:
    case OP_VECTOR_STOF:
    case OP_VECTOR_FTOI:
    case OP_FLOAT_F64TOIWITHMODE: return true;
    case OP_VFNEG:
    case OP_VFABS: return IsIntegralF64(IR, IR.GetOp<IROp_Header>(Op->Args[0]), Depth + 1);
    case OP_VCASTFROMGPR: {
      uint64_t Bits = 0;
      if (!TryGetConstValue(IR, Op->C<IROp_VCastFromGPR>()->Src, Bits)) {
        return false;
      }
      const double Val = std::bit_cast<double>(Bits);
      return std::isfinite(Val) && std::trunc(Val) == Val;
    }
    default: return false;
    }
  }

  // Fold FILD followed by FIST(P), FISTTP or FSTP without changing the memory
  // operation, its width or its ordering. Only the bits written by the store matter.
  void FoldIntegerStore(IREmitter* IREmit, const IRListView& IR, Ref Store, IROp_Header* Op) {
    if (Op->Size != OpSize::i16Bit && Op->Size != OpSize::i32Bit) {
      return;
    }
    static_assert(IROp_StoreMem::Value_Index == IROp_StoreMemTSO::Value_Index);
    const auto Value = Op->Args[IROp_StoreMem::Value_Index];
    const auto* Cvt = IR.GetOp<IROp_Header>(Value);
    OrderedNodeWrapper Wide;
    bool SwitchStoreToGPR = false;
    if (Cvt->Op == OP_FLOAT_TOGPR_ZS && Cvt->C<IROp_Float_ToGPR_ZS>()->SrcElementSize == OpSize::i64Bit) {
      Wide = Cvt->C<IROp_Float_ToGPR_ZS>()->Scalar;
    } else if (Cvt->Op == OP_VECTOR_FTOZS && Cvt->Size == OpSize::i64Bit && Cvt->ElementSize == OpSize::i64Bit) {
      if (Op->Op == OP_STOREMEMTSO) {
        const auto* StoreTSO = Op->C<IROp_StoreMemTSO>();
        // GPR StoreMemTSO requires no offset on hosts without TSOImm9.
        if (!StoreTSO->Offset.IsInvalid() || StoreTSO->OffsetScale != 1 || StoreTSO->OffsetType != MemOffsetType::SXTX) {
          return;
        }
      }
      Wide = Cvt->C<IROp_Vector_FToZS>()->Vector;
      SwitchStoreToGPR = true;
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
    if (SwitchStoreToGPR) {
      if (Op->Op == OP_STOREMEM) {
        Op->CW<IROp_StoreMem>()->Class = RegClass::GPR;
      } else {
        Op->CW<IROp_StoreMemTSO>()->Class = RegClass::GPR;
      }
    }
    IREmit->ReplaceNodeArgument(Store, IROp_StoreMem::Value_Index, Result);
    if (SwitchStoreToGPR) {
      Ref CvtNode = IR.GetNode(Value);
      if (CvtNode->GetUses() == 0) {
        IREmit->Remove(CvtNode);
      }
    }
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
    // Pure non-rounding vector/bitwise/lane/constant/integer operations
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
    case OP_VBSL:
    case OP_NZCVSELECTV:
    case OP_VCMPEQ:
    case OP_VCMPEQZ:
    case OP_VCMPGT:
    case OP_VCMPGTZ:
    case OP_VCMPLTZ:
    case OP_VCMPTST:
    case OP_VADD:
    case OP_VSUB:
    case OP_VSHLI:
    case OP_VUSHRI:
    case OP_VSSHRI:
    // IEEE 754 sign-bit ops, explicit-mode roundings, and comparisons never depend on FPCR.RMode
    case OP_VFNEG:
    case OP_VFABS:
    case OP_FCMP:
    case OP_FLOAT_F64TOIWITHMODE:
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

    constexpr uint32_t FCWOffset = offsetof(FEXCore::Core::CPUState, FCW);
    constexpr uint32_t FCWSize = sizeof(FEXCore::Core::CPUState::FCW);

    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      IREmit->SetCurrentCodeBlock(BlockNode);
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();

      // The last change of only the rounding mode, as long as only operations that IsHostRounding accepts depend on it
      Ref Change = nullptr;

      // Active host FPCR rounding-mode state tracked across surviving changes and clean FCW reads.
      Ref ActiveHostMode = nullptr;
      Ref ActiveHostFCW = nullptr;
      std::optional<uint32_t> ActiveHostKnownRC = std::nullopt;
      bool PendingFCWMismatch = false;

      // Snapshot of host FPCR rounding-mode state immediately before `Change`.
      Ref PreChangeHostMode = nullptr;
      Ref PreChangeHostFCW = nullptr;
      std::optional<uint32_t> PreChangeHostKnownRC = std::nullopt;

      auto ClearActiveHostRM = [&]() {
        ActiveHostMode = nullptr;
        ActiveHostFCW = nullptr;
        ActiveHostKnownRC = std::nullopt;
        PendingFCWMismatch = true;
      };

      auto CommitSurvivingRM = [&](Ref RMNode) {
        const auto* RMOp = CurrentIR.GetOp<IROp_SetRoundingMode>(RMNode);
        Ref Mode = CurrentIR.GetNode(RMOp->RoundMode);
        const auto KnownRC = GetKnownRoundingModeArg(CurrentIR, Mode);
        ActiveHostFCW = TryExtractFCWFromMode(CurrentIR, Mode);
        const IROps ModeOp = CurrentIR.GetOp<IROp_Header>(Mode)->Op;
        if (KnownRC.has_value() && ModeOp != OP_INLINECONSTANT && ModeOp != OP_CONSTANT) {
          IREmit->SetWriteCursorBefore(RMNode);
          Ref InlineRC = IREmit->_InlineConstant(*KnownRC);
          IREmit->ReplaceNodeArgument(RMNode, IROp_SetRoundingMode::RoundMode_Index, InlineRC);
          IREmit->ReplaceNodeArgument(RMNode, IROp_SetRoundingMode::MXCSR_Index, InlineRC);
          Mode = InlineRC;
        }
        ActiveHostMode = Mode;
        ActiveHostKnownRC = KnownRC;
        PendingFCWMismatch = false;
      };

      for (auto It = CurrentIR.at(BlockIROp->Begin), End = CurrentIR.at(BlockIROp->Last); It != End;) {
        auto [CodeNode, IROp] = It();
        ++It;

        if (IROp->Op != OP_SETROUNDINGMODE) {
          if (IsHostRounding(IROp)) {
            // FRNDINT or FILD already produced an integral value. Do this before
            // expanding the rounding into a runtime dispatch on the control word.
            const auto Input = IROp->C<IROp_Vector_FToI>()->Vector;
            if (IsIntegralF64(CurrentIR, CurrentIR.GetOp<IROp_Header>(Input))) {
              IREmit->ReplaceUsesWithAfter(CodeNode, CurrentIR.GetNode(Input), CodeNode);
              IREmit->Remove(CodeNode);
            }
            continue;
          }
          if (IROp->Op == OP_STOREMEM || IROp->Op == OP_STOREMEMTSO) {
            FoldIntegerStore(IREmit, CurrentIR, CodeNode, IROp);
          }

          if (IROp->Op == OP_LOADCONTEXT) {
            const auto* Op = IROp->C<IROp_LoadContext>();
            if (!Change && !PendingFCWMismatch && Op->Offset == FCWOffset && IROp->Size == OpSize::i16Bit && Op->Class == RegClass::GPR) {
              ActiveHostFCW = CodeNode;
            }
          } else if (IROp->Op == OP_STORECONTEXT) {
            const auto* Op = IROp->C<IROp_StoreContext>();
            if (!Change && RangesOverlap(Op->Offset, OpSizeToSize(IROp->Size), FCWOffset, FCWSize)) {
              PendingFCWMismatch = true;
            }
          } else if (IROp->Op == OP_STORECONTEXTPAIR) {
            const auto* Op = IROp->C<IROp_StoreContextPair>();
            if (!Change && RangesOverlap(Op->Offset, OpSizeToSize(IROp->Size) * 2U, FCWOffset, FCWSize)) {
              PendingFCWMismatch = true;
            }
          } else if (IROp->Op == OP_CONTEXTCLEAR) {
            const auto* Op = IROp->C<IROp_ContextClear>();
            if (!Change && RangesOverlap(Op->Offset, Op->Size, FCWOffset, FCWSize)) {
              PendingFCWMismatch = true;
            }
          } else if (IROp->Op == OP_STORECONTEXTINDEXED) {
            if (!Change) {
              PendingFCWMismatch = true;
            }
          } else if (IROp->Op == OP_GUESTOPCODE && IROp->C<IROp_GuestOpcode>()->RoundingInFCW) {
            if (!Change) {
              PendingFCWMismatch = true;
            }
          }

          if (Change && !IgnoresRounding(CurrentIR, IROp)) {
            CommitSurvivingRM(Change);
            Change = nullptr;
          }

          if (IROp->Op == OP_PUSHROUNDINGMODE || IROp->Op == OP_POPROUNDINGMODE || IROp->Op == OP_SYSCALL || IROp->Op == OP_THUNK ||
              IROp->Op == OP_BREAK || IROp->Op == OP_CALLBACKRETURN) {
            ClearActiveHostRM();
          }
          continue;
        }

        const auto* RMOp = IROp->C<IROp_SetRoundingMode>();
        const bool SetDAZ = RMOp->SetDAZ;
        Ref Mode2 = CurrentIR.GetNode(RMOp->RoundMode);
        const auto KnownRC2 = GetKnownRoundingModeArg(CurrentIR, Mode2);

        if (Change) {
          const auto Mode = CurrentIR.GetOp<IROp_SetRoundingMode>(Change)->RoundMode;
          const auto KnownRC = GetKnownRoundingModeArg(CurrentIR, CurrentIR.GetNode(Mode));
          Ref LastInput = nullptr;
          Ref LastRounded = nullptr;
          const auto BracketEnd = CurrentIR.at(CodeNode);
          for (auto BracketIt = CurrentIR.at(Change); BracketIt != BracketEnd;) {
            auto [Node, Op] = BracketIt();
            ++BracketIt;
            if (IsHostRounding(Op)) {
              const Ref Input = CurrentIR.GetNode(Op->C<IROp_Vector_FToI>()->Vector);
              if (KnownRC.has_value()) {
                // Known rounding mode: emit a single explicit frintn/m/p/z, or drop
                // redundant frintz when every consumer already truncates via fcvtzs.
                if (*KnownRC == 3U && IsOnlyUsedByTruncToInt(CurrentIR, Node, CodeNode)) {
                  IREmit->ReplaceUsesWithAfter(Node, Input, Node);
                  IREmit->Remove(Node);
                } else {
                  Op->CW<IROp_Vector_FToI>()->Round = MapX86RoundMode(*KnownRC);
                }
                continue;
              }
              // Multiple non-popping FISTs can read the same stack value.
              // Reuse its rounding only inside this one control-word interval.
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

          if (!SetDAZ && MatchesHostRM(CurrentIR, Mode2, KnownRC2, PreChangeHostMode, PreChangeHostFCW, PreChangeHostKnownRC)) {
            IREmit->Remove(CodeNode);
            ActiveHostMode = PreChangeHostMode;
            ActiveHostFCW = PreChangeHostFCW;
            ActiveHostKnownRC = PreChangeHostKnownRC;
            Change = nullptr;
            continue;
          }

          if (SetDAZ) {
            ClearActiveHostRM();
            Change = nullptr;
          } else {
            Change = CodeNode;
          }
          continue;
        }

        if (SetDAZ) {
          ClearActiveHostRM();
          Change = nullptr;
          continue;
        }

        if (MatchesHostRM(CurrentIR, Mode2, KnownRC2, ActiveHostMode, ActiveHostFCW, ActiveHostKnownRC)) {
          IREmit->Remove(CodeNode);
          continue;
        }

        PreChangeHostMode = ActiveHostMode;
        PreChangeHostFCW = ActiveHostFCW;
        PreChangeHostKnownRC = ActiveHostKnownRC;
        Change = CodeNode;
      }

      if (Change) {
        CommitSurvivingRM(Change);
      }
    }
  }

} // namespace

fextl::unique_ptr<Pass> CreateX87RoundingModeEliminationPass() {
  return fextl::make_unique<X87RoundingModeElimination>();
}

} // namespace FEXCore::IR
