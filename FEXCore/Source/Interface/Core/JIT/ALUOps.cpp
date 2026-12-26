// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "CodeEmitter/Emitter.h"
#include "FEXCore/Debug/InternalThreadState.h"
#include "FEXCore/IR/IR.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"

#include <bit>

namespace FEXCore::CPU {

#define DEF_BINOP_WITH_CONSTANT(FEXOp, VarOp, ConstOp)                                    \
  DEF_OP(FEXOp) {                                                                         \
    auto Op = IROp->C<IR::IROp_##FEXOp>();                                                \
                                                                                          \
    uint64_t Const;                                                                       \
    if (IsInlineConstant(Op->Src2, &Const)) {                                             \
      ConstOp(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src1), Const);                  \
    } else {                                                                              \
      VarOp(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetReg(Op->Src2)); \
    }                                                                                     \
  }

DEF_BINOP_WITH_CONSTANT(Add, add, add)
DEF_OP(Sub) {
  auto Op = IROp->C<IR::IROp_Sub>();

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (IsInlineConstant(Op->Src1)) {
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported when both Sub sources are inline constants");
      sub(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), ARMEmitter::Reg::zr);
    } else {
      sub(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src1), Const);
    }
  } else {
    sub(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetReg(Op->Src2));
  }
}
DEF_BINOP_WITH_CONSTANT(AddWithFlags, adds, adds)
DEF_OP(SubWithFlags) {
  auto Op = IROp->C<IR::IROp_SubWithFlags>();

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (IsInlineConstant(Op->Src1)) {
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported when both SubWithFlags sources are inline constants");
      subs(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), ARMEmitter::Reg::zr);
    } else {
      subs(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src1), Const);
    }
  } else {
    subs(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetReg(Op->Src2));
  }
}
DEF_BINOP_WITH_CONSTANT(Or, orr, orr)
DEF_BINOP_WITH_CONSTANT(And, and_, and_)
DEF_BINOP_WITH_CONSTANT(Andn, bic, bic)
DEF_BINOP_WITH_CONSTANT(AndnWithFlags, bics, bics)
DEF_BINOP_WITH_CONSTANT(Xor, eor, eor)
DEF_BINOP_WITH_CONSTANT(Lshl, lslv, lsl)
DEF_BINOP_WITH_CONSTANT(Lshr, lsrv, lsr)
DEF_BINOP_WITH_CONSTANT(Ror, rorv, ror)

DEF_OP(Constant) {
  if (std::exchange(ZeroWrittenBySub, nullptr) == Node) {
    return;
  }

  auto Op = IROp->C<IR::IROp_Constant>();
  auto Dst = GetReg(Node);

  const auto PadType = [Pad = Op->Pad]() {
    switch (Pad) {
    case IR::ConstPad::NoPad: return CPU::Arm64Emitter::PadType::NOPAD;
    case IR::ConstPad::DoPad: return CPU::Arm64Emitter::PadType::DOPAD;
    default: return CPU::Arm64Emitter::PadType::AUTOPAD;
    }
  }();
  LoadConstant(ARMEmitter::Size::i64Bit, Dst, Op->Constant, PadType, Op->MaxBytes);
}

DEF_OP(EntrypointOffset) {
  auto Op = IROp->C<IR::IROp_EntrypointOffset>();

  auto Constant = Entry + Op->Offset;
  uint64_t Mask = ~0ULL;
  const auto OpSize = IROp->Size;
  if (OpSize == IR::OpSize::i32Bit) {
    Mask = 0xFFFF'FFFFULL;
  }

  InsertGuestRIPMove(GetReg(Node), Constant & Mask);
}

DEF_OP(PatchableGuestData) {
  auto Op = IROp->C<IR::IROp_PatchableGuestData>();
  InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE, GetReg(Node), Op->Value, Op->SiteAddress, (uint8_t)Op->SiteSize);
}

DEF_OP(PatchableGuestRIP) {
  auto Op = IROp->C<IR::IROp_PatchableGuestRIP>();
  InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE, GetReg(Node), Op->Value, Op->SiteAddress, (uint8_t)Op->SiteSize);
}

DEF_OP(PatchableGuestCRC) {
  auto Op = IROp->C<IR::IROp_PatchableGuestRIP>();
  InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE, GetReg(Node), Op->Value, Op->SiteAddress, (uint8_t)Op->SiteSize);
}

DEF_OP(CycleCounter) {
  auto Op = IROp->C<IR::IROp_CycleCounter>();
  if (CTX->HostFeatures.SupportsECV && Op->SelfSynchronizingLoads) {
    // CNTVCTSS_EL0 is "self-synchronizing", which means loads can't speculate past this instruction.
    // Stores still aren't synchronized although.
    mrs(GetReg(Node), ARMEmitter::SystemRegister::CNTVCTSS_EL0);
  } else {
    if (Op->SelfSynchronizingLoads) {
      // If ECV isn't supported then an ISB must be emitted to synchronize all instructions and loads before the cycle read.
      isb();
    }
    mrs(GetReg(Node), ARMEmitter::SystemRegister::CNTVCT_EL0);
  }
}

DEF_OP(AddShift) {
  auto Op = IROp->C<IR::IROp_AddShift>();

  add(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

void Arm64JITCore::APFLGFixNarrowCompare(bool IsAdd, ARMEmitter::Register Src1, ARMEmitter::Register Src2) {
  mrs(TMP2, ARMEmitter::SystemRegister::NZCV);
  if (IsAdd) {
    cmn(ARMEmitter::Size::i32Bit, Src1, Src2);
  } else {
    cmp(ARMEmitter::Size::i32Bit, Src1, Src2);
  }
  rmif(TMP2, 28, 0xf /* NZCV */);
}

void Arm64JITCore::APFLGTestNarrow(IR::OpSize OpSize, ARMEmitter::Register Src) {
  const unsigned Bits = IR::OpSizeAsBits(OpSize);
  // TST of the low bits: Z, PF and AF=0 are right, C=V=0, N is clear.
  tst(ARMEmitter::Size::i32Bit, Src, (1u << Bits) - 1);
  // N = sign bit of the narrow value.
  rmif(Src.X(), Bits - 4, 1 << 3 /* Nzcv */);
}

DEF_OP(AddNZCV) {
  auto Op = IROp->C<IR::IROp_AddNZCV>();

  const auto EmitSize = ConvertSize(IROp);
  auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    LOGMAN_THROW_A_FMT(IROp->Size >= IR::OpSize::i32Bit, "Constant not allowed here");
    cmn(EmitSize, Src1, Const);
  } else if (IROp->Size < IR::OpSize::i32Bit) {
    unsigned Shift = 32 - IR::OpSizeAsBits(IROp->Size);

    // Under APFLG, Flags.cpp emits a separate APFLGFromCompare so RFCE can
    // eliminate it when PF/AF are dead.
    lsl(ARMEmitter::Size::i32Bit, TMP1, Src1, Shift);
    cmn(EmitSize, TMP1, GetReg(Op->Src2), ARMEmitter::ShiftType::LSL, Shift);
  } else {
    cmn(EmitSize, Src1, GetReg(Op->Src2));
  }
}

DEF_OP(AdcNZCV) {
  auto Op = IROp->C<IR::IROp_AdcNZCV>();

  adcs(ConvertSize48(IROp), ARMEmitter::Reg::zr, GetReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(AdcWithFlags) {
  auto Op = IROp->C<IR::IROp_AdcWithFlags>();

  adcs(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(AdcZeroWithFlags) {
  auto Op = IROp->C<IR::IROp_AdcZeroWithFlags>();
  auto Size = ConvertSize48(IROp);

  cset(Size, TMP1, ARMEmitter::Condition::CC_CC);
  adds(Size, GetReg(Node), GetReg(Op->Src1), TMP1);
}

DEF_OP(AdcZero) {
  auto Op = IROp->C<IR::IROp_AdcZero>();
  auto Size = ConvertSize48(IROp);

  cinc(Size, GetReg(Node), GetReg(Op->Src1), ARMEmitter::Condition::CC_CC);
}

DEF_OP(Adc) {
  auto Op = IROp->C<IR::IROp_Adc>();

  adc(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(SbbWithFlags) {
  auto Op = IROp->C<IR::IROp_SbbWithFlags>();

  sbcs(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(SbbNZCV) {
  auto Op = IROp->C<IR::IROp_SbbNZCV>();

  sbcs(ConvertSize48(IROp), ARMEmitter::Reg::zr, GetReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(Sbb) {
  auto Op = IROp->C<IR::IROp_Sbb>();

  sbc(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(TestNZ) {
  auto Op = IROp->C<IR::IROp_TestNZ>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  auto Src1 = GetReg(Op->Src1);

  // Shift the sign bit into place, clearing out the garbage in upper bits.
  // Adding zero does an effective test, setting NZ according to the result and
  // zeroing CV.
  if (IROp->Size < IR::OpSize::i32Bit) {
    // Cheaper to and+cmn than to lsl+lsl+tst, so do the and ourselves if
    // needed.
    if (Op->Src1 != Op->Src2) {
      if (IsInlineConstant(Op->Src2, &Const)) {
        and_(EmitSize, TMP1, Src1, Const);
      } else {
        auto Src2 = GetReg(Op->Src2);
        and_(EmitSize, TMP1, Src1, Src2);
      }

      Src1 = TMP1;
    }

    if (HostSupportsAPFLG) {
      APFLGTestNarrow(IROp->Size, Src1);
    } else {
      unsigned Shift = 32 - IR::OpSizeAsBits(IROp->Size);
      cmn(EmitSize, ARMEmitter::Reg::zr, Src1, ARMEmitter::ShiftType::LSL, Shift);
    }
  } else {
    if (IsInlineConstant(Op->Src2, &Const)) {
      tst(EmitSize, Src1, Const);
    } else {
      const auto Src2 = GetReg(Op->Src2);
      tst(EmitSize, Src1, Src2);
    }
  }
}

DEF_OP(TestZ) {
  auto Op = IROp->C<IR::IROp_TestZ>();
  LOGMAN_THROW_A_FMT(IROp->Size < IR::OpSize::i32Bit, "TestNZ used at higher sizes");
  const auto EmitSize = ARMEmitter::Size::i32Bit;

  uint64_t Const;
  uint64_t Mask = IROp->Size == IR::OpSize::i64Bit ? ~0ULL : ((1ull << IR::OpSizeAsBits(IROp->Size)) - 1);
  auto Src1 = GetReg(Op->Src1);

  if (IsInlineConstant(Op->Src2, &Const)) {
    // We can promote 8/16-bit tests to 32-bit since the constant is masked.
    LOGMAN_THROW_A_FMT(!(Const & ~Mask), "constant is already masked");
    tst(EmitSize, Src1, Const);
  } else {
    const auto Src2 = GetReg(Op->Src2);
    if (Src1 == Src2) {
      tst(EmitSize, Src1 /* Src2 */, Mask);
    } else {
      and_(EmitSize, TMP1, Src1, Src2);
      tst(EmitSize, TMP1, Mask);
    }
  }
}

DEF_OP(SubShift) {
  auto Op = IROp->C<IR::IROp_SubShift>();

  sub(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(SubShiftNZCV) {
  auto Op = IROp->C<IR::IROp_SubShiftNZCV>();

  cmp(ConvertSize48(IROp), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(SubExtNZCV) {
  auto Op = IROp->C<IR::IROp_SubExtNZCV>();

  ARMEmitter::ExtendedType Ext {};
  switch (Op->ExtendSize) {
  case IR::OpSize::i8Bit: Ext = Op->Signed ? ARMEmitter::ExtendedType::SXTB : ARMEmitter::ExtendedType::UXTB; break;
  case IR::OpSize::i16Bit: Ext = Op->Signed ? ARMEmitter::ExtendedType::SXTH : ARMEmitter::ExtendedType::UXTH; break;
  case IR::OpSize::i32Bit: Ext = Op->Signed ? ARMEmitter::ExtendedType::SXTW : ARMEmitter::ExtendedType::UXTW; break;
  default: FEX_UNREACHABLE;
  }

  cmp(ConvertSize48(IROp), GetReg(Op->Src1), GetReg(Op->Src2), Ext);
}

DEF_OP(SubNZCV) {
  auto Op = IROp->C<IR::IROp_SubNZCV>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (IsInlineConstant(Op->Src1)) {
      LOGMAN_THROW_A_FMT(OpSize >= IR::OpSize::i32Bit, "Constant not allowed here");
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported when both SubNZCV sources are inline constants");

      // `xor reg, reg` with live flags: the zero for reg follows, so write it here too.
      const auto NextNode = IR->GetNode(Node->Header.Next);
      const auto NextOp = IR->GetOp<IR::IROp_Header>(NextNode);
      auto Dst = ARMEmitter::Reg::zr;
      if (NextOp->Op == IR::OP_CONSTANT) {
        const auto Zero = NextOp->C<IR::IROp_Constant>();
        if (Zero->Constant == 0 && Zero->Pad == IR::ConstPad::NoPad) {
          ZeroWrittenBySub = NextNode;
          Dst = GetReg(NextNode);
        }
      }
      subs(EmitSize, Dst, GetZeroableReg(Op->Src1), ARMEmitter::Reg::zr);
    } else if (OpSize < IR::OpSize::i32Bit) {
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported for narrow SubNZCV");
      lsl(ARMEmitter::Size::i32Bit, TMP1, GetReg(Op->Src1), 32 - IR::OpSizeAsBits(OpSize));
      cmp(EmitSize, TMP1, 0);
    } else {
      cmp(EmitSize, GetReg(Op->Src1), Const);
    }
  } else {
    unsigned Shift = OpSize < IR::OpSize::i32Bit ? (32 - IR::OpSizeAsBits(OpSize)) : 0;
    ARMEmitter::Register ShiftedSrc1 = GetZeroableReg(Op->Src1);

    // Shift to fix flags for <32-bit ops.
    // Any shift of zero is still zero so optimize out silly zero shifts.
    if (OpSize < IR::OpSize::i32Bit && ShiftedSrc1 != ARMEmitter::Reg::zr) {
      lsl(ARMEmitter::Size::i32Bit, TMP1, ShiftedSrc1, Shift);
      ShiftedSrc1 = TMP1;
    }

    if (OpSize < IR::OpSize::i32Bit) {
      // Under APFLG, Flags.cpp emits a separate APFLGFromCompare so RFCE can
      // eliminate it when PF/AF are dead or when SubNZCV is promoted to 32-bit.
      cmp(EmitSize, ShiftedSrc1, GetReg(Op->Src2), ARMEmitter::ShiftType::LSL, Shift);
    } else {
      cmp(EmitSize, ShiftedSrc1, GetReg(Op->Src2));
    }
  }
}

DEF_OP(CmpPairZ) {
  auto Op = IROp->C<IR::IROp_CmpPairZ>();
  const auto EmitSize = ConvertSize(IROp);

  const bool PreserveNCV = (Op->PreserveMask & 0x1U) != 0;
  const bool PreservePA = HostSupportsAPFLG && ((Op->PreserveMask & 0x2U) != 0);

  if (!PreserveNCV && !PreservePA) {
    // Only Z is live afterwards; skip saving/restoring N/C/V (and APFLG P/A).
    cmp(EmitSize, GetReg(Op->Src1Lo), GetReg(Op->Src2Lo));
    ccmp(EmitSize, GetReg(Op->Src1Hi), GetReg(Op->Src2Hi), ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_EQ);
    return;
  }

  // Save NZCV
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);

  // Compare, setting Z and clobbering NzCV (plus APFLG PF/AF).
  cmp(EmitSize, GetReg(Op->Src1Lo), GetReg(Op->Src2Lo));
  ccmp(EmitSize, GetReg(Op->Src1Hi), GetReg(Op->Src2Hi), ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_EQ);

  // Restore NzCV via single-instruction RMIF whenever APFLG PF/AF are dead
  // (or absent). Only take the serializing MSR path when non-FlagM or when
  // APFLG bits 26/27 must be preserved.
  if (CTX->HostFeatures.SupportsFlagM && !PreservePA) {
    rmif(TMP1, 28, 0xb /* NzCV */);
  } else {
    cset(ARMEmitter::Size::i32Bit, TMP2, ARMEmitter::Condition::CC_EQ);
    bfi(ARMEmitter::Size::i32Bit, TMP1, TMP2, 30 /* lsb: Z */, 1);
    msr(ARMEmitter::SystemRegister::NZCV, TMP1);
  }
}

DEF_OP(CarryInvert) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsFlagM, "Unsupported flagm op");
  cfinv();
}

DEF_OP(RmifNZCV) {
  auto Op = IROp->C<IR::IROp_RmifNZCV>();
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsFlagM, "Unsupported flagm op");

  rmif(GetZeroableReg(Op->Src).X(), Op->Rotate, Op->Mask);
}

DEF_OP(SetSmallNZV) {
  auto Op = IROp->C<IR::IROp_SetSmallNZV>();
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsFlagM, "Unsupported flagm op");

  const auto OpSize = IROp->Size;
  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i8Bit || OpSize == IR::OpSize::i16Bit, "Unsupported {} size: {}", __func__, OpSize);

  if (OpSize == IR::OpSize::i8Bit) {
    setf8(GetReg(Op->Src).W());
  } else {
    setf16(GetReg(Op->Src).W());
  }
}

DEF_OP(AXFlag) {
  if (CTX->HostFeatures.SupportsFlagM2) {
    axflag();
  } else {
    // AXFLAG is defined in the Arm spec as
    //
    //   gt: nzCv -> nzCv
    //   lt: Nzcv -> nzcv  <==>  1 + 0
    //   eq: nZCv -> nZCv  <==>  1 + (~0)
    //   un: nzCV -> nZcv  <==>  0 + 0
    //
    // For the latter 3 cases, we therefore get the right NZCV by adding V_inv
    // to (eq ? ~0 : 0). The remaining case is forced with ccmn.
    auto V_inv = GetReg(IROp->Args[0]);
    csetm(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Condition::CC_EQ);
    ccmn(ARMEmitter::Size::i64Bit, V_inv, TMP1, ARMEmitter::StatusFlags {0x2} /* nzCv */, ARMEmitter::Condition::CC_LE);
  }
}

DEF_OP(Parity) {
  auto Op = IROp->C<IR::IROp_Parity>();
  auto Raw = GetReg(Op->Raw);
  auto Dest = GetReg(Node);

  // Cascade to calculate parity of bottom 8-bits to bottom bit.
  eor(ARMEmitter::Size::i32Bit, TMP1, Raw, Raw, ARMEmitter::ShiftType::LSR, 4);
  eor(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 2);

  if (Op->Invert) {
    eon(ARMEmitter::Size::i32Bit, Dest, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 1);
  } else {
    eor(ARMEmitter::Size::i32Bit, Dest, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 1);
  }

  // The above sequence leaves garbage in the upper bits.
  if (Op->Mask) {
    and_(ARMEmitter::Size::i32Bit, Dest, Dest, 1);
  }
}

DEF_OP(CondAddNZCV) {
  auto Op = IROp->C<IR::IROp_CondAddNZCV>();

  ARMEmitter::StatusFlags Flags = (ARMEmitter::StatusFlags)Op->FalseNZCV;
  uint64_t Const = 0;
  auto Src1 = GetZeroableReg(Op->Src1);

  if (IsInlineConstant(Op->Src2, &Const)) {
    ccmn(ConvertSize48(IROp), Src1, Const, Flags, MapCC(Op->Cond));
  } else {
    ccmn(ConvertSize48(IROp), Src1, GetReg(Op->Src2), Flags, MapCC(Op->Cond));
  }
}

DEF_OP(CondSubNZCV) {
  auto Op = IROp->C<IR::IROp_CondSubNZCV>();

  ARMEmitter::StatusFlags Flags = (ARMEmitter::StatusFlags)Op->FalseNZCV;
  uint64_t Const = 0;
  auto Src1 = GetZeroableReg(Op->Src1);

  if (IsInlineConstant(Op->Src2, &Const)) {
    ccmp(ConvertSize48(IROp), Src1, Const, Flags, MapCC(Op->Cond));
  } else {
    ccmp(ConvertSize48(IROp), Src1, GetReg(Op->Src2), Flags, MapCC(Op->Cond));
  }
}

DEF_OP(Neg) {
  auto Op = IROp->C<IR::IROp_Neg>();

  if (Op->Cond == IR::CondClass::AL) {
    neg(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src));
  } else {
    cneg(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src), MapCC(Op->Cond));
  }
}

DEF_OP(Mul) {
  auto Op = IROp->C<IR::IROp_Mul>();

  mul(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(UMul) {
  auto Op = IROp->C<IR::IROp_UMul>();

  mul(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(UMull) {
  auto Op = IROp->C<IR::IROp_UMull>();
  umull(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W());
}

DEF_OP(SMull) {
  auto Op = IROp->C<IR::IROp_SMull>();
  smull(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W());
}

DEF_OP(MulAdd) {
  auto Op = IROp->C<IR::IROp_MulAdd>();
  madd(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), GetZeroableReg(Op->Addend));
}

DEF_OP(MulSub) {
  auto Op = IROp->C<IR::IROp_MulSub>();
  msub(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), GetZeroableReg(Op->Minuend));
}

DEF_OP(SMulAddL) {
  auto Op = IROp->C<IR::IROp_SMulAddL>();
  smaddl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Addend).X());
}

DEF_OP(SMulSubL) {
  auto Op = IROp->C<IR::IROp_SMulSubL>();
  smsubl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Minuend).X());
}

DEF_OP(UMulAddL) {
  auto Op = IROp->C<IR::IROp_UMulAddL>();
  umaddl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Addend).X());
}

DEF_OP(UMulSubL) {
  auto Op = IROp->C<IR::IROp_UMulSubL>();
  umsubl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Minuend).X());
}

DEF_OP(MulH) {
  auto Op = IROp->C<IR::IROp_MulH>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit, "Unsupported {} size: {}", __func__, OpSize);

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);
  const auto Src2 = GetReg(Op->Src2);

  if (OpSize == IR::OpSize::i32Bit) {
    smull(Dst.X(), Src1.W(), Src2.W());
    lsr(ARMEmitter::Size::i64Bit, Dst, Dst, 32);
  } else {
    smulh(Dst.X(), Src1.X(), Src2.X());
  }
}

DEF_OP(UMulH) {
  auto Op = IROp->C<IR::IROp_UMulH>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit, "Unsupported {} size: {}", __func__, OpSize);

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);
  const auto Src2 = GetReg(Op->Src2);

  if (OpSize == IR::OpSize::i32Bit) {
    umull(Dst.X(), Src1.W(), Src2.W());
    lsr(ARMEmitter::Size::i64Bit, Dst, Dst, 32);
  } else {
    umulh(Dst.X(), Src1.X(), Src2.X());
  }
}

DEF_OP(Orlshl) {
  auto Op = IROp->C<IR::IROp_Orlshl>();
  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    orr(ConvertSize(IROp), Dst, Src1, Const << Op->BitShift);
  } else {
    const auto Src2 = GetReg(Op->Src2);
    orr(ConvertSize(IROp), Dst, Src1, Src2, ARMEmitter::ShiftType::LSL, Op->BitShift);
  }
}

DEF_OP(Orlshr) {
  auto Op = IROp->C<IR::IROp_Orlshr>();

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    orr(ConvertSize(IROp), Dst, Src1, Const >> Op->BitShift);
  } else {
    const auto Src2 = GetReg(Op->Src2);
    orr(ConvertSize(IROp), Dst, Src1, Src2, ARMEmitter::ShiftType::LSR, Op->BitShift);
  }
}

DEF_OP(Ornror) {
  auto Op = IROp->C<IR::IROp_Ornror>();

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  const auto Src2 = GetReg(Op->Src2);
  orn(ConvertSize(IROp), Dst, Src1, Src2, ARMEmitter::ShiftType::ROR, Op->BitShift);
}

DEF_OP(AndWithFlags) {
  auto Op = IROp->C<IR::IROp_AndWithFlags>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  const auto Dst = GetReg(Node);
  auto Src1 = GetReg(Op->Src1);

  // See TestNZ
  if (OpSize < IR::OpSize::i32Bit) {
    if (IsInlineConstant(Op->Src2, &Const)) {
      and_(EmitSize, Dst, Src1, Const);
    } else {
      auto Src2 = GetReg(Op->Src2);

      if (Src1 != Src2) {
        and_(EmitSize, Dst, Src1, Src2);
      } else if (Dst != Src1) {
        mov(ARMEmitter::Size::i64Bit, Dst, Src1);
      }
    }

    if (HostSupportsAPFLG) {
      APFLGTestNarrow(OpSize, Dst);
    } else {
      unsigned Shift = 32 - IR::OpSizeAsBits(OpSize);
      cmn(EmitSize, ARMEmitter::Reg::zr, Dst, ARMEmitter::ShiftType::LSL, Shift);
    }
  } else {
    if (IsInlineConstant(Op->Src2, &Const)) {
      ands(EmitSize, Dst, Src1, Const);
    } else {
      const auto Src2 = GetReg(Op->Src2);
      ands(EmitSize, Dst, Src1, Src2);
    }
  }
}

DEF_OP(AndShift) {
  auto Op = IROp->C<IR::IROp_AndShift>();

  and_(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(XorShift) {
  auto Op = IROp->C<IR::IROp_XorShift>();

  eor(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(XornShift) {
  auto Op = IROp->C<IR::IROp_XornShift>();

  eon(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(Ashr) {
  auto Op = IROp->C<IR::IROp_Ashr>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (OpSize >= IR::OpSize::i32Bit) {
      asr(EmitSize, Dst, Src1, (unsigned int)Const);
    } else {
      const unsigned Bits = IR::OpSizeAsBits(OpSize);
      const unsigned Shift = static_cast<unsigned>(Const) & 31U;
      if (Shift == 0) {
        ubfx(EmitSize, Dst, Src1, 0, Bits);
      } else if (Shift < Bits) {
        sbfx(EmitSize, Dst, Src1, Shift, Bits - Shift);
        ubfx(EmitSize, Dst, Dst, 0, Bits);
      } else {
        sbfx(EmitSize, Dst, Src1, Bits - 1, 1);
        ubfx(EmitSize, Dst, Dst, 0, Bits);
      }
    }
  } else {
    const auto Src2 = GetReg(Op->Src2);
    if (OpSize >= IR::OpSize::i32Bit) {
      asrv(EmitSize, Dst, Src1, Src2);
    } else {
      sbfx(EmitSize, TMP1, Src1, 0, IR::OpSizeAsBits(OpSize));
      asrv(EmitSize, Dst, TMP1, Src2);
      ubfx(EmitSize, Dst, Dst, 0, IR::OpSizeAsBits(OpSize));
    }
  }
}

DEF_OP(ShiftFlags) {
  auto Op = IROp->C<IR::IROp_ShiftFlags>();
  const auto OpSize = Op->Size;
  const auto EmitSize = OpSize == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  constexpr uint8_t FlagV = 1U << 0;
  constexpr uint8_t FlagC = 1U << 1;
  constexpr uint8_t FlagZ = 1U << 2;
  constexpr uint8_t FlagN = 1U << 3;
  constexpr uint8_t FlagP = 1U << 4;

  const uint8_t LiveFlags = Op->LiveFlags;
  const bool NeedNZ = (LiveFlags & (FlagN | FlagZ)) != 0;
  const bool NeedC = (LiveFlags & FlagC) != 0;
  const bool NeedV = (LiveFlags & FlagV) != 0;
  const bool NeedPF = (LiveFlags & FlagP) != 0;
  const bool NeedPFGPR = !HostSupportsAPFLG && NeedPF;
  const bool NeedTest = NeedNZ || (HostSupportsAPFLG && NeedPF);

  if (!NeedTest && !NeedC && !NeedV && !NeedPFGPR) {
    return;
  }

  const auto Dst = GetReg(Op->Result);
  const auto Src1 = GetReg(Op->Src1);
  const auto Src2 = GetReg(Op->Src2);

  ARMEmitter::Register PFOutput = ARMEmitter::Reg::r0;
  ARMEmitter::Register PFTemp = ARMEmitter::Reg::r0;
  if (NeedPFGPR) {
    PFOutput = GetReg(Node);
    const auto PFInput = GetReg(Op->PFInput);
    const bool PFBlocked = (PFOutput == Dst) || (PFOutput == Src1) || (PFOutput == Src2);
    PFTemp = PFBlocked ? TMP4.R() : PFOutput;

    // Set the output outside the branch to avoid needing an extra leg of the
    // branch. We specifically do not hardcode the PF register anywhere (relying
    // on a tied SRA register instead) to avoid fighting with RA.
    if (PFTemp != PFInput) {
      mov(ARMEmitter::Size::i64Bit, PFTemp, PFInput);
    }
  }

  // Mask the shift count before testing for zero unless RFCE already proved Src2 fits in ShiftMask.
  const uint64_t ShiftMask = OpSize == IR::OpSize::i64Bit ? 0x3f : 0x1f;
  ARMEmitter::Register ShiftTestReg = Src2;
  if (Op->NeedMask) {
    and_(ARMEmitter::Size::i32Bit, TMP1, Src2, ShiftMask);
    ShiftTestReg = TMP1.R();
  }

  ARMEmitter::ForwardLabel Done;
  (void)cbz(EmitSize, ShiftTestReg, &Done);
  {
    const unsigned Bits = IR::OpSizeToSize(OpSize) * 8;

    // PF/SF/ZF/OF
    if (NeedTest) {
      if (OpSize >= IR::OpSize::i32Bit) {
        if (NeedPFGPR) {
          ands(EmitSize, PFTemp, Dst, Dst);
        } else {
          tst(EmitSize, Dst, Dst);
        }
      } else {
        if (HostSupportsAPFLG) {
          APFLGTestNarrow(OpSize, Dst);
        } else {
          unsigned Shift = 32 - Bits;
          cmn(EmitSize, ARMEmitter::Reg::zr, Dst, ARMEmitter::ShiftType::LSL, Shift);
        }
        if (NeedPFGPR) {
          mov(ARMEmitter::Size::i64Bit, PFTemp, Dst);
        }
      }
    } else if (NeedPFGPR) {
      mov(ARMEmitter::Size::i64Bit, PFTemp, Dst);
    }

    // NeedTest already clears C and V, so ASR (which sets OF=0 on shift=1) only
    // needs an explicit V clear when NeedTest is skipped.
    const bool EmitOF = NeedV && (Op->Shift != IR::ShiftType::ASR || !NeedTest);
    if (NeedC || EmitOF) {
      auto CFWord = TMP1;
      unsigned CFBit = 0;

      if (NeedC) {
        // Extract the last bit shifted in to CF
        if (Op->Shift == IR::ShiftType::LSL) {
          if (OpSize >= IR::OpSize::i32Bit) {
            neg(EmitSize, CFWord, Src2);
            lsrv(EmitSize, CFWord, Src1, CFWord);
          } else {
            CFWord = Dst.X();
            CFBit = Bits;
          }
        } else {
          sub(ARMEmitter::Size::i64Bit, CFWord, Src2, 1);
          lsrv(EmitSize, CFWord, Src1, CFWord);
        }
      }

      const bool ComputeOFXor = EmitOF && Op->Shift != IR::ShiftType::ASR;
      if (ComputeOFXor) {
        // Only defined when Shift is 1 else undefined
        // OF flag is set if a sign change occurred
        eor(EmitSize, TMP3, Src1, Dst);
      }

      if (CTX->HostFeatures.SupportsFlagM) {
        if (NeedC) {
          if (Op->InvertCF) {
            mvn(ARMEmitter::Size::i64Bit, TMP1, CFWord);
            CFWord = TMP1;
          }
          rmif(CFWord, (CFBit - 1) % 64, (1 << 1) /* C */);
        }

        if (EmitOF) {
          if (ComputeOFXor) {
            rmif(TMP3, Bits - 1, (1 << 0) /* V */);
          } else {
            rmif(ARMEmitter::Reg::zr.X(), 0, (1 << 0) /* V */);
          }
        }
      } else if (!NeedTest && !HostSupportsAPFLG && NeedC && !EmitOF) {
        // Non-FlagM C-only path (N/Z/V dead): set C without mrs/msr nzcv.
        if (CFBit != 0) {
          ubfx(ARMEmitter::Size::i64Bit, TMP1, CFWord, CFBit, 1);
        } else {
          and_(ARMEmitter::Size::i32Bit, TMP1, CFWord, 1);
        }
        if (Op->InvertCF) {
          cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, TMP1);
        } else {
          cmp(ARMEmitter::Size::i32Bit, TMP1, 1);
        }
      } else if (!NeedTest && !HostSupportsAPFLG && EmitOF && !NeedC) {
        // Non-FlagM V-only path (N/Z/C dead): set V without mrs/msr nzcv.
        if (ComputeOFXor) {
          if (OpSize >= IR::OpSize::i32Bit) {
            and_(EmitSize, TMP3, TMP3, 1ULL << (Bits - 1));
            adds(EmitSize, TMP3, TMP3, TMP3);
          } else {
            ubfx(ARMEmitter::Size::i32Bit, TMP3, TMP3, Bits - 1, 1);
            lsl(ARMEmitter::Size::i32Bit, TMP3, TMP3, 31);
            adds(ARMEmitter::Size::i32Bit, TMP3, TMP3, TMP3);
          }
        } else {
          tst(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr);
        }
      } else {
        if (NeedTest || HostSupportsAPFLG) {
          mrs(TMP2, ARMEmitter::SystemRegister::NZCV);
        } else {
          movz(ARMEmitter::Size::i32Bit, TMP2, 0);
        }

        if (NeedC) {
          if (Op->InvertCF) {
            mvn(ARMEmitter::Size::i64Bit, TMP1, CFWord);
            CFWord = TMP1;
          }
          if (CFBit != 0) {
            lsr(ARMEmitter::Size::i64Bit, TMP1, CFWord, CFBit);
            CFWord = TMP1;
          }
          bfi(ARMEmitter::Size::i32Bit, TMP2, CFWord, 29 /* C */, 1);
        }

        if (EmitOF) {
          if (ComputeOFXor) {
            lsr(EmitSize, TMP3, TMP3, Bits - 1);
            bfi(ARMEmitter::Size::i32Bit, TMP2, TMP3, 28 /* V */, 1);
          } else {
            bfi(ARMEmitter::Size::i32Bit, TMP2, ARMEmitter::Reg::zr, 28 /* V */, 1);
          }
        }

        msr(ARMEmitter::SystemRegister::NZCV, TMP2);
      }
    }
  }
  (void)Bind(&Done);

  // TODO: Make RA less dumb so this can't happen (e.g. with late-kill).
  if (NeedPFGPR && PFOutput != PFTemp) {
    mov(ARMEmitter::Size::i64Bit, PFOutput, PFTemp);
  }
}

DEF_OP(RotateFlags) {
  auto Op = IROp->C<IR::IROp_RotateFlags>();
  const uint8_t LiveFlags = Op->LiveFlags;
  const bool NeedV = (LiveFlags & (1U << 0)) != 0;
  const bool NeedC = (LiveFlags & (1U << 1)) != 0;
  if (!NeedC && !NeedV) {
    return;
  }

  const auto Result = GetReg(Op->Result);
  const auto Shift = GetReg(Op->Shift);
  const bool Left = Op->Left;
  const auto EmitSize = Op->Size == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  // If shift=0, flags are unaffected. Wrap the whole implementation in a cbz.
  ARMEmitter::ForwardLabel Done;
  (void)cbz(EmitSize, Shift, &Done);
  {
    // Extract the last bit shifted in to CF
    const auto BitSize = IR::OpSizeToSize(Op->Size) * 8;
    const unsigned CFBit = Left ? 0 : BitSize - 1;
    const unsigned OFBit = Left ? 0 : BitSize - 2;

    // For ROR, OF is the XOR of the new CF bit and the most significant bit of the result.
    // For ROL, OF is the LSB and MSB XOR'd together.
    // OF is architecturally only defined for 1-bit rotate.
    if (NeedV) {
      eor(ARMEmitter::Size::i64Bit, TMP1, Result, Result, ARMEmitter::ShiftType::LSR, Left ? BitSize - 1 : 1);
    }

    if (CTX->HostFeatures.SupportsFlagM) {
      if (NeedC) {
        // Invert result so we get inverted carry.
        mvn(ARMEmitter::Size::i64Bit, TMP2, Result);
        rmif(TMP2, (CFBit - 1) % 64, 1 << 1 /* nzCv */);
      }
      if (NeedV) {
        rmif(TMP1, OFBit, 1 << 0 /* nzcV */);
      }
    } else if (!Op->PreserveOtherFlags && !HostSupportsAPFLG && NeedC && !NeedV) {
      // Non-FlagM C-only path (other flags dead): set inverted C without mrs/msr nzcv.
      if (CFBit != 0) {
        ubfx(ARMEmitter::Size::i64Bit, TMP2, Result, CFBit, 1);
      } else {
        and_(ARMEmitter::Size::i32Bit, TMP2, Result, 1);
      }
      cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, TMP2);
    } else if (!Op->PreserveOtherFlags && !HostSupportsAPFLG && NeedV && !NeedC) {
      // Non-FlagM V-only path (other flags dead): set V without mrs/msr nzcv.
      if (OFBit != 0) {
        ubfx(ARMEmitter::Size::i64Bit, TMP1, TMP1, OFBit, 1);
      }
      lsl(ARMEmitter::Size::i32Bit, TMP1, TMP1, 31);
      adds(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP1);
    } else {
      if (NeedV && OFBit != 0) {
        lsr(EmitSize, TMP1, TMP1, OFBit);
      }
      if (NeedC) {
        mvn(ARMEmitter::Size::i64Bit, TMP2, Result);
        if (CFBit != 0) {
          lsr(EmitSize, TMP2, TMP2, CFBit);
        }
      }

      if (Op->PreserveOtherFlags) {
        mrs(TMP3, ARMEmitter::SystemRegister::NZCV);
      } else {
        movz(ARMEmitter::Size::i32Bit, TMP3, 0);
      }
      if (NeedV) {
        bfi(ARMEmitter::Size::i32Bit, TMP3, TMP1, 28 /* V */, 1);
      }
      if (NeedC) {
        bfi(ARMEmitter::Size::i32Bit, TMP3, TMP2, 29 /* C */, 1);
      }
      msr(ARMEmitter::SystemRegister::NZCV, TMP3);
    }
  }
  (void)Bind(&Done);
}

DEF_OP(Extr) {
  auto Op = IROp->C<IR::IROp_Extr>();
  const auto Dst = GetReg(Node);
  const auto Upper = GetReg(Op->Upper);
  const auto Lower = GetReg(Op->Lower);

  extr(ConvertSize48(IROp), Dst, Upper, Lower, Op->LSB);
}

DEF_OP(PDep) {
  auto Op = IROp->C<IR::IROp_PDep>();
  const auto EmitSize = ConvertSize48(IROp);
  const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
  const uint32_t Bits = Is64 ? 64 : 32;
  const uint32_t Stages = Is64 ? 6 : 5;
  const uint64_t MaskAll = Is64 ? ~0ULL : 0xFFFF'FFFFULL;

  const auto Dest = GetReg(Node);
  const auto OrigInput = GetReg(Op->Input);

  if (CTX->HostFeatures.SupportsSVEBitPerm) {
    ARMEmitter::Register MaskReg = TMP1.R();
    uint64_t ConstMask {};
    if (IsInlineConstant(Op->Mask, &ConstMask)) {
      LoadConstant(EmitSize, TMP1, ConstMask & MaskAll);
    } else {
      MaskReg = GetReg(Op->Mask);
    }

    // SVE added support for PDEP but it needs to be done in a vector register.
    if (EmitSize == ARMEmitter::Size::i32Bit) {
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), OrigInput);
      fmov(ARMEmitter::Size::i32Bit, VTMP2.S(), MaskReg);
      bdep(ARMEmitter::SubRegSize::i32Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i32Bit>(Dest, VTMP1, 0);
    } else {
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), OrigInput);
      fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), MaskReg);
      bdep(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i64Bit>(Dest, VTMP1, 0);
    }
    return;
  }

  // Check for compile-time constant mask (inlined by ConstProp via IR.json "Inline": ["", "Any"]).
  uint64_t ConstMask {};
  if (IsInlineConstant(Op->Mask, &ConstMask)) {
    const uint64_t M = ConstMask & MaskAll;
    if (M == 0) {
      mov(EmitSize, Dest, ARMEmitter::Reg::zr);
      return;
    }
    if (M == MaskAll) {
      mov(EmitSize, Dest, OrigInput);
      return;
    }
    // Single contiguous bit run -> single ubfiz instruction.
    if (((M + (M & (~M + 1ULL))) & M) == 0) {
      const uint32_t LSB = std::countr_zero(M);
      const uint32_t Width = static_cast<uint32_t>(std::popcount(M));
      ubfiz(EmitSize, Dest, OrigInput, LSB, Width);
      return;
    }
    // Two disjoint contiguous bit runs -> 3 branchless bitfield instructions.
    const uint32_t LSB0 = std::countr_zero(M);
    const uint32_t W0 = static_cast<uint32_t>(std::countr_one(M >> LSB0));
    const uint64_t Rem = M ^ (((1ULL << W0) - 1ULL) << LSB0);
    if (Rem != 0 && ((Rem + (Rem & (~Rem + 1ULL))) & Rem) == 0) {
      const uint32_t LSB1 = std::countr_zero(Rem);
      const uint32_t W1 = static_cast<uint32_t>(std::popcount(Rem));
      ubfx(EmitSize, TMP1.R(), OrigInput, W0, W1);
      ubfiz(EmitSize, Dest, OrigInput, LSB0, W0);
      bfi(EmitSize, Dest, TMP1.R(), LSB1, W1);
      return;
    }

    // General constant mask: compile-time Hacker's Delight 7-5 parallel-prefix butterfly.
    // Zero branches, zero NZCV clobbers; skips zero-delta stages and uses 1-insn shifts /
    // 2-insn (x | (x << s)) & m_out collapses whenever bits outside the active mask are clean.
    uint64_t StageMask[6] {};
    uint64_t StageMove[6] {};
    uint64_t ActiveIn[6] {};
    uint64_t CurM = M;
    uint64_t MK = (~M << 1) & MaskAll;
    for (uint32_t k = 0; k < Stages; ++k) {
      uint64_t MP = MK;
      for (uint32_t s = 1; s < Bits; s <<= 1) {
        MP ^= (MP << s) & MaskAll;
      }
      const uint64_t MV = MP & CurM;
      StageMask[k] = CurM;
      StageMove[k] = MV;
      CurM = ((CurM ^ MV) | (MV >> (1U << k))) & MaskAll;
      ActiveIn[k] = CurM;
      MK &= ~MP;
    }
    const uint64_t FinalMask = CurM;

    auto CanCollapseReverseStage = [&](uint32_t k) -> bool {
      const uint32_t Shift = 1U << k;
      const uint64_t MV = StageMove[k];
      const uint64_t OutM = StageMask[k];
      const uint64_t Stay = OutM ^ MV;
      const uint64_t InM = ActiveIn[k];
      if (Stay == 0) {
        return true;
      }
      return ((((InM << Shift) & MaskAll) & Stay) == 0) && ((InM & MV) == 0) && ARMEmitter::Emitter::IsImmLogical(OutM, Bits);
    };

    bool UseClean = false;
    for (int32_t k = static_cast<int32_t>(Stages) - 1; k >= 0; --k) {
      if (StageMove[k] != 0) {
        UseClean = CanCollapseReverseStage(static_cast<uint32_t>(k));
        break;
      }
    }

    ARMEmitter::Register Cur = OrigInput;
    bool Clean = false;
    if (UseClean) {
      and_(EmitSize, Dest, OrigInput, FinalMask);
      Cur = Dest;
      Clean = true;
    }

    for (int32_t k = static_cast<int32_t>(Stages) - 1; k >= 0; --k) {
      const uint64_t MV = StageMove[k];
      if (MV == 0) {
        continue;
      }
      const uint32_t Shift = 1U << k;
      const uint64_t OutM = StageMask[k];
      const uint64_t Stay = OutM ^ MV;
      const uint64_t InM = ActiveIn[k];

      if (Clean && Stay == 0) {
        lsl(EmitSize, Dest, Cur, Shift);
      } else if (Clean && ((((InM << Shift) & MaskAll) & Stay) == 0) && ((InM & MV) == 0) && ARMEmitter::Emitter::IsImmLogical(OutM, Bits)) {
        orr(EmitSize, Dest, Cur, Cur, ARMEmitter::ShiftType::LSL, Shift);
        and_(EmitSize, Dest, Dest, OutM);
      } else {
        eor(EmitSize, TMP1.R(), Cur, Cur, ARMEmitter::ShiftType::LSL, Shift);
        if (ARMEmitter::Emitter::IsImmLogical(MV, Bits)) {
          and_(EmitSize, TMP1.R(), TMP1.R(), MV);
        } else {
          LoadConstant(EmitSize, TMP2, MV);
          and_(EmitSize, TMP1.R(), TMP1.R(), TMP2.R());
        }
        eor(EmitSize, Dest, Cur, TMP1.R());
        Clean = false;
      }
      Cur = Dest;
    }

    if (!Clean) {
      if (ARMEmitter::Emitter::IsImmLogical(M, Bits)) {
        and_(EmitSize, Dest, Cur, M);
      } else {
        LoadConstant(EmitSize, TMP1, M);
        and_(EmitSize, Dest, Cur, TMP1.R());
      }
    }
    return;
  }

  // Variable-mask non-SVE_BitPerm path: call compact shared Dispatcher helper
  // (fast zero / contiguous / sparse loop / dense branchless parallel-prefix butterfly).
  constexpr size_t PDep32Offset =
    offsetof(FEXCore::Core::InternalThreadState, PDep32Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t PDep64Offset =
    offsetof(FEXCore::Core::InternalThreadState, PDep64Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(PDep32Offset % 8 == 0 && PDep32Offset <= 32760, "PDep32Handler offset must fit scaled ldr immediate");
  static_assert(PDep64Offset % 8 == 0 && PDep64Offset <= 32760, "PDep64Handler offset must fit scaled ldr immediate");

  const auto OrigMask = GetReg(Op->Mask);
  mov(ARMEmitter::Size::i64Bit, TMP1.R(), OrigInput);
  mov(ARMEmitter::Size::i64Bit, TMP2.R(), OrigMask);
  ldr(TMP3, STATE, Is64 ? PDep64Offset : PDep32Offset);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  blr(TMP3);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  mov(EmitSize, Dest, TMP1.R());
}

DEF_OP(PExt) {
  auto Op = IROp->C<IR::IROp_PExt>();
  const auto EmitSize = ConvertSize48(IROp);
  const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
  const uint32_t Bits = Is64 ? 64 : 32;
  const uint32_t Stages = Is64 ? 6 : 5;
  const uint64_t MaskAll = Is64 ? ~0ULL : 0xFFFF'FFFFULL;

  const auto Input = GetReg(Op->Input);
  const auto Dest = GetReg(Node);

  if (CTX->HostFeatures.SupportsSVEBitPerm) {
    ARMEmitter::Register MaskReg = TMP1.R();
    uint64_t ConstMask {};
    if (IsInlineConstant(Op->Mask, &ConstMask)) {
      LoadConstant(EmitSize, TMP1, ConstMask & MaskAll);
    } else {
      MaskReg = GetReg(Op->Mask);
    }

    // SVE added support for PEXT but it needs to be done in a vector register.
    if (EmitSize == ARMEmitter::Size::i32Bit) {
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Input);
      fmov(ARMEmitter::Size::i32Bit, VTMP2.S(), MaskReg);
      bext(ARMEmitter::SubRegSize::i32Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i32Bit>(Dest, VTMP1, 0);
    } else {
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), Input);
      fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), MaskReg);
      bext(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i64Bit>(Dest, VTMP1, 0);
    }
    return;
  }

  // Check for compile-time constant mask (inlined by ConstProp via IR.json "Inline": ["", "Any"]).
  uint64_t ConstMask {};
  if (IsInlineConstant(Op->Mask, &ConstMask)) {
    const uint64_t M = ConstMask & MaskAll;
    if (M == 0) {
      mov(EmitSize, Dest, ARMEmitter::Reg::zr);
      return;
    }
    if (M == MaskAll) {
      mov(EmitSize, Dest, Input);
      return;
    }
    // Single contiguous bit run -> single ubfx instruction.
    if (((M + (M & (~M + 1ULL))) & M) == 0) {
      const uint32_t LSB = std::countr_zero(M);
      const uint32_t Width = static_cast<uint32_t>(std::popcount(M));
      ubfx(EmitSize, Dest, Input, LSB, Width);
      return;
    }
    // Two disjoint contiguous bit runs -> 3 branchless bitfield instructions.
    const uint32_t LSB0 = std::countr_zero(M);
    const uint32_t W0 = static_cast<uint32_t>(std::countr_one(M >> LSB0));
    const uint64_t Rem = M ^ (((1ULL << W0) - 1ULL) << LSB0);
    if (Rem != 0 && ((Rem + (Rem & (~Rem + 1ULL))) & Rem) == 0) {
      const uint32_t LSB1 = std::countr_zero(Rem);
      const uint32_t W1 = static_cast<uint32_t>(std::popcount(Rem));
      ubfx(EmitSize, TMP1.R(), Input, LSB1, W1);
      ubfx(EmitSize, Dest, Input, LSB0, W0);
      bfi(EmitSize, Dest, TMP1.R(), W0, W1);
      return;
    }

    // General constant mask: compile-time Hacker's Delight 7-4 parallel-prefix compress.
    // Pre-mask keeps bits outside StageMask[k] provably zero at every stage.
    if (ARMEmitter::Emitter::IsImmLogical(M, Bits)) {
      and_(EmitSize, Dest, Input, M);
    } else {
      LoadConstant(EmitSize, TMP1, M);
      and_(EmitSize, Dest, Input, TMP1.R());
    }

    uint64_t CurM = M;
    uint64_t MK = (~M << 1) & MaskAll;
    for (uint32_t k = 0; k < Stages; ++k) {
      uint64_t MP = MK;
      for (uint32_t s = 1; s < Bits; s <<= 1) {
        MP ^= (MP << s) & MaskAll;
      }
      const uint64_t MV = MP & CurM;
      const uint32_t Shift = 1U << k;
      const uint64_t Stay = CurM ^ MV;
      const uint64_t NextM = (Stay | (MV >> Shift)) & MaskAll;

      if (MV != 0) {
        if (Stay == 0) {
          lsr(EmitSize, Dest, Dest, Shift);
        } else if ((((CurM >> Shift) & Stay) == 0) && ((CurM & (MV >> Shift)) == 0) && ARMEmitter::Emitter::IsImmLogical(NextM, Bits)) {
          orr(EmitSize, Dest, Dest, Dest, ARMEmitter::ShiftType::LSR, Shift);
          and_(EmitSize, Dest, Dest, NextM);
        } else {
          if (ARMEmitter::Emitter::IsImmLogical(MV, Bits)) {
            and_(EmitSize, TMP1.R(), Dest, MV);
          } else {
            LoadConstant(EmitSize, TMP2, MV);
            and_(EmitSize, TMP1.R(), Dest, TMP2.R());
          }
          eor(EmitSize, Dest, Dest, TMP1.R());
          orr(EmitSize, Dest, Dest, TMP1.R(), ARMEmitter::ShiftType::LSR, Shift);
        }
      }

      CurM = NextM;
      MK &= ~MP;
    }
    return;
  }

  // Variable-mask non-SVE_BitPerm path: call compact shared Dispatcher helper
  // (fast zero / contiguous / sparse loop / dense branchless parallel-prefix butterfly).
  constexpr size_t PExt32Offset =
    offsetof(FEXCore::Core::InternalThreadState, PExt32Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t PExt64Offset =
    offsetof(FEXCore::Core::InternalThreadState, PExt64Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(PExt32Offset % 8 == 0 && PExt32Offset <= 32760, "PExt32Handler offset must fit scaled ldr immediate");
  static_assert(PExt64Offset % 8 == 0 && PExt64Offset <= 32760, "PExt64Handler offset must fit scaled ldr immediate");

  const auto Mask = GetReg(Op->Mask);
  mov(ARMEmitter::Size::i64Bit, TMP1.R(), Input);
  mov(ARMEmitter::Size::i64Bit, TMP2.R(), Mask);
  ldr(TMP3, STATE, Is64 ? PExt64Offset : PExt32Offset);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  blr(TMP3);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  mov(EmitSize, Dest, TMP1.R());
}

// Divide a uint128_t by a uint64_t, producing quotient and remainder.
//
// Adapted from divllu() in libdivide: https://github.com/ridiculousfish/libdivide/blob/master/doc/divlu.c
// divllu() specifically is licensed as public domain, despite the zlib license that covers the rest of libdivide.
// divllu() is itself an adaptation of Knuth's classic Algorithm D for long division, with some optimizations.
// Where possible we have followed divllu() to the letter, including comments, but some changes were needed
// due to our limited set of temp registers. Some comments below represent the original C code from divllu()
// which is intended to match the assembly we emit.
//
// Additional reading:
// https://ridiculousfish.com/blog/posts/labor-of-division-episode-iv.html
// https://ridiculousfish.com/blog/posts/labor-of-division-episode-v.html
void Arm64JITCore::EmitDivllu(ARMEmitter::Register Quotient, ARMEmitter::Register Remainder, ARMEmitter::Register Upper,
                              ARMEmitter::Register Lower, ARMEmitter::Register Divisor, ARMEmitter::ForwardLabel* DoesNotFit) {
  const auto EmitSize = ARMEmitter::Size::i64Bit;

  // The algorithm needs Upper < Divisor. Otherwise the quotient doesn't fit or the divisor is zero.
  cmp(EmitSize, Upper, Divisor);
  (void)b(ARMEmitter::Condition::CC_HS, DoesNotFit);

  // We work in base 2**32.
  // A uint32 holds a single digit. A uint64 holds two digits.
  // Our numerator is conceptually [num3, num2, num1, num0].
  // Our denominator is [den1, den0].

  // The normalization shift factor.
  const auto Shift = TMP1;

  // The divisor, and the high and low words of the dividend.
  const auto Den = TMP2;
  const auto NumHi = TMP3;
  const auto NumLo = TMP4;

  // A partial remainder.
  const auto Rem = TMP3;

  if (NumHi != Upper) {
    mov(EmitSize, NumHi, Upper);
  }

  // Determine the normalization factor. We multiply den by this, so that its leading digit is at
  // least half b. In binary this means just shifting left by the number of leading zeros, so that
  // there's a 1 in the MSB.
  // We also shift numer by the same amount. This cannot overflow because numhi < den.
  // The expression (-shift & 63) is the same as (64 - shift), except it avoids the UB of shifting
  // by 64. The funny bitwise 'and' ensures that numlo does not get shifted into numhi if shift is 0.

  // shift = divlu_count_leading_zeros64(den);
  clz(EmitSize, Shift, Divisor);
  // den <<= shift;
  lslv(EmitSize, Den, Divisor, Shift);
  // numhi <<= shift;
  lslv(EmitSize, NumHi, NumHi, Shift);
  // numhi |= (numlo >> (-shift & 63)) & (-(int64_t)shift >> 63);
  mvn(EmitSize, Quotient, Shift);
  lsr(EmitSize, Remainder, Lower, 1);
  lsrv(EmitSize, Remainder, Remainder, Quotient);
  orr(EmitSize, NumHi, NumHi, Remainder);
  // numlo <<= shift;
  lslv(EmitSize, NumLo, Lower, Shift);

  // We wish to compute q1 = [n3 n2 n1] / [d1 d0].
  // Estimate q1 as [n3 n2] / [d1], and then correct it.
  // Note while qhat may be 2 digits, q1 is always 1 digit.
  {
    const auto Den1 = TMP1;
    const auto Den0 = TMP1;

    // The estimated quotient, and estimated remainder.
    const auto QHat = Quotient;
    const auto RHat = Remainder;

    // Variables used to correct the estimated quotient.
    const auto C1 = TMP1;
    const auto C2 = Remainder;

    // qhat = numhi / den1;
    lsr(EmitSize, Den1, Den, 32);
    udiv(EmitSize, QHat, NumHi, Den1);
    // rhat = numhi % den1;
    msub(EmitSize, RHat, QHat, Den1, NumHi);
    // c1 = qhat * den0;
    mov(ARMEmitter::Size::i32Bit, Den0, Den);
    mul(EmitSize, C1, QHat, Den0);
    // c2 = rhat * b + num1;
    extr(EmitSize, C2, RHat, NumLo, 32);
    // if (c1 > c2)
    //     qhat -= (c1 - c2 > den) ? 2 : 1;
    // C1 holds c1 - c2 after the subs; C2 (Remainder) is dead afterwards.
    subs(EmitSize, C1, C1, C2);
    cset(EmitSize, C2, ARMEmitter::Condition::CC_HI);
    ccmp(EmitSize, C1, Den, ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_HI);
    cinc(EmitSize, C2, C2, ARMEmitter::Condition::CC_HI);
    sub(EmitSize, QHat, QHat, C2);
    // q1 = (uint32_t)qhat;
    // This move is a nop for us.
  }

  // Compute the true (partial) remainder.
  // rem = numhi * b + num1 - q1 * den;
  extr(EmitSize, Rem, NumHi, NumLo, 32);
  msub(EmitSize, Rem, Quotient, Den, Rem);

  // We wish to compute q0 = [rem1 rem0 n0] / [d1 d0].
  // Estimate q0 as [rem1 rem0] / [d1] and correct it.
  {
    const auto Den1 = TMP1;
    const auto Den0 = TMP3;

    // The estimated quotient, and its corresponding remainder
    const auto QHat = Remainder;
    const auto RHat = TMP1;

    // Variables used to correct the estimated quotient.
    const auto C1 = TMP3;
    const auto C2 = NumLo;

    // qhat = rem / den1;
    lsr(EmitSize, Den1, Den, 32);
    udiv(EmitSize, QHat, Rem, Den1);
    // rhat = rem % den1;
    msub(EmitSize, RHat, QHat, Den1, Rem);
    // c1 = qhat * den0;
    mov(ARMEmitter::Size::i32Bit, Den0, Den);
    mul(EmitSize, C1, QHat, Den0);
    // c2 = rhat * b + num0;
    bfi(EmitSize, C2, RHat, 32, 32);
    // if (c1 > c2)
    //     qhat -= (c1 - c2 > den) ? 2 : 1;
    // C1 holds c1 - c2 after the subs; C2 (NumLo) is dead afterwards.
    subs(EmitSize, C1, C1, C2);
    cset(EmitSize, C2, ARMEmitter::Condition::CC_HI);
    ccmp(EmitSize, C1, Den, ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_HI);
    cinc(EmitSize, C2, C2, ARMEmitter::Condition::CC_HI);
    sub(EmitSize, QHat, QHat, C2);
    // q0 = (uint32_t)qhat;
    // This move is a nop for us.
  }

  // q = ((uint64_t)q1 << 32) | q0;
  orr(EmitSize, Quotient, Remainder, Quotient, ARMEmitter::ShiftType::LSL, 32);
}

ARMEmitter::ForwardLabel* Arm64JITCore::AddDivideErrorStub() {
  const auto& GuestOpcode = DebugData->GuestOpcodes.back();
  for (auto& Stub : PendingDivideErrorStubs) {
    if (Stub.GuestEntryOffset == GuestOpcode.GuestEntryOffset && Stub.CarryInverted == GuestOpcode.CarryInverted &&
        Stub.PinnedFPRSlots == CurrentPinnedSlots) {
      return &Stub.Label;
    }
  }
  return &PendingDivideErrorStubs
            .emplace_back(PendingDivideErrorStub {
              .GuestEntryOffset = GuestOpcode.GuestEntryOffset,
              .CarryInverted = GuestOpcode.CarryInverted,
              .PinnedFPRSlots = CurrentPinnedSlots,
            })
            .Label;
}

void Arm64JITCore::EmitNarrowingDivide(IR::OpSize Size, bool Signed, ARMEmitter::Register Quotient, ARMEmitter::Register Remainder,
                                       ARMEmitter::Register Lower, IR::OrderedNodeWrapper Upper, ARMEmitter::Register Divisor,
                                       ARMEmitter::ForwardLabel* DivideError) {
  const auto EmitSize = Size == IR::OpSize::i32Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  const auto Bits = IR::OpSizeAsBits(Size);
  const auto Dividend = TMP1;
  const auto WideDivisor = TMP2;
  const auto WideQuotient = TMP3;

  // The registers can have anything above their Size.
  if (Upper.IsInvalid()) {
    if (Signed) {
      sbfx(EmitSize, Dividend, Lower, 0, Bits * 2);
    } else {
      ubfx(EmitSize, Dividend, Lower, 0, Bits * 2);
    }
  } else {
    mov(EmitSize, Dividend, Lower);
    bfi(EmitSize, Dividend, GetReg(Upper), Bits, Bits);
  }

  // Zero only if the quotient fits in Size. If the dividend fills the register, the most negative one divided by -1 wraps to itself, which
  // doesn't fit either.
  const auto Excess = TMP4;
  if (Signed) {
    const auto Extend = Size == IR::OpSize::i8Bit  ? ARMEmitter::ExtendedType::SXTB :
                        Size == IR::OpSize::i16Bit ? ARMEmitter::ExtendedType::SXTH :
                                                     ARMEmitter::ExtendedType::SXTW;
    sbfx(EmitSize, WideDivisor, Divisor, 0, Bits);
    cbz_OrRestart(EmitSize, WideDivisor, DivideError);
    sdiv(EmitSize, WideQuotient, Dividend, WideDivisor);
    sub(EmitSize, Excess, WideQuotient, WideQuotient, Extend);
  } else {
    ubfx(EmitSize, WideDivisor, Divisor, 0, Bits);
    cbz_OrRestart(EmitSize, WideDivisor, DivideError);
    udiv(EmitSize, WideQuotient, Dividend, WideDivisor);
    lsr(EmitSize, Excess, WideQuotient, Bits);
  }
  cbnz_OrRestart(EmitSize, Excess, DivideError);

  // Both results fit in Size now. Zero-extends them from 32 bits.
  msub(ARMEmitter::Size::i32Bit, Remainder, WideQuotient, WideDivisor, Dividend);
  mov(ARMEmitter::Size::i32Bit, Quotient, WideQuotient);
}

// The long divisions need NZCV, which can hold the flags of the guest.
void Arm64JITCore::SpillNZCV() {
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[X86State::RFLAG_NZCV_LOC]));
}

void Arm64JITCore::FillNZCV() {
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[X86State::RFLAG_NZCV_LOC]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);
}

// The outputs can be the registers of the guest. At a fault, every division leaves them as they were.
DEF_OP(Div) {
  auto Op = IROp->C<IR::IROp_Div>();
  const auto OpSize = IROp->Size;

  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  const auto DivideLower = [&] {
    const auto EmitSize = ConvertSize(IROp);
    cbz_OrRestart(EmitSize, Divisor, DivideError);
    // Only the most negative number divided by -1 doesn't fit.
    eor(EmitSize, TMP1, Lower, 1ULL << (IR::OpSizeAsBits(OpSize) - 1));
    orn(EmitSize, TMP1, TMP1, Divisor);
    cbz_OrRestart(EmitSize, TMP1, DivideError);

    sdiv(EmitSize, Quotient, Lower, Divisor);
    msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  };

  if (OpSize >= IR::OpSize::i32Bit && Op->Upper.IsInvalid()) {
    DivideLower();
    return;
  }

  if (OpSize < IR::OpSize::i64Bit) {
    EmitNarrowingDivide(OpSize, true, Quotient, Remainder, Lower, Op->Upper, Divisor, DivideError);
    return;
  }

  // 128-bit by 64-bit: keep the 64-bit fast path straight-line (zero taken branches)
  // and outline the cold 128-by-64 long division into a PendingOpStub.
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Upper = GetReg(Op->Upper);
  auto& Stub = AddOpStub(&Arm64JITCore::EmitDiv128Stub, IROp, Node);
  Stub.CustomResume = true;

  // Check if the upper bits match the sign-extended top bit of the lower 64 bits.
  eor(EmitSize, TMP1, Upper, Lower, ARMEmitter::ShiftType::ASR, 63);
  cbnz_OrRestart(EmitSize, TMP1, &Stub.ColdLabel);

  DivideLower();
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EmitDiv128Stub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_Div>();
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Upper = GetReg(Op->Upper);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  // Long divide
  // EmitDivllu() is the unsigned case, so we need to "cast" to unsigned first,
  // and then apply the correct sign back to the results afterwards.
  const auto Sign = TMP1;
  const auto AbsUpper = TMP3;
  const auto AbsLower = TMP4;
  const auto AbsDivisor = TMP2;
  ARMEmitter::ForwardLabel DoesNotFit {};

  SpillNZCV();
  // EmitDivllu() writes these before it is known that the signed quotient fits.
  stp<ARMEmitter::IndexType::PRE>(Quotient.X(), Remainder.X(), ARMEmitter::Reg::rsp, -16);

  // Extract sign bit of the dividend.
  asr(EmitSize, Sign, Upper, 63);

  // Compute absolute value of the 128 bit dividend.
  eor(EmitSize, AbsLower, Lower, Sign);
  eor(EmitSize, AbsUpper, Upper, Sign);
  subs(EmitSize, AbsLower, AbsLower, Sign);
  sbc(EmitSize, AbsUpper, AbsUpper, Sign);

  // Absolute value of the divisor.
  cmp(EmitSize, Divisor, 0);
  cneg(EmitSize, AbsDivisor, Divisor, ARMEmitter::Condition::CC_LT);

  // Now do the unsigned divide.
  EmitDivllu(Quotient, Remainder, AbsUpper, AbsLower, AbsDivisor, &DoesNotFit);

  // The quotient is negative when the dividend and the divisor have different signs.
  eor(EmitSize, TMP1, Upper, Divisor);
  cmp(EmitSize, TMP1, 0);
  cneg(EmitSize, Quotient, Quotient, ARMEmitter::Condition::CC_LT);

  // It isn't zero here, so if it has the wrong sign then it was too large.
  eor(EmitSize, TMP1, TMP1, Quotient);
  (void)tbnz(TMP1, 63, &DoesNotFit);

  FillNZCV();
  add(EmitSize, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 16);

  // Compute the remainder.
  msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  b_OrRestart(&CurrentOpStub->ResumeLabel);

  (void)Bind(&DoesNotFit);
  FillNZCV();
  ldp<ARMEmitter::IndexType::POST>(Quotient.X(), Remainder.X(), ARMEmitter::Reg::rsp, 16);
  b_OrRestart(DivideError);
}

DEF_OP(UDiv) {
  auto Op = IROp->C<IR::IROp_UDiv>();
  const auto OpSize = IROp->Size;

  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  const auto DivideLower = [&] {
    const auto EmitSize = ConvertSize(IROp);
    cbz_OrRestart(EmitSize, Divisor, DivideError);
    udiv(EmitSize, Quotient, Lower, Divisor);
    msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  };

  if (OpSize >= IR::OpSize::i32Bit && Op->Upper.IsInvalid()) {
    DivideLower();
    return;
  }

  if (OpSize < IR::OpSize::i64Bit) {
    EmitNarrowingDivide(OpSize, false, Quotient, Remainder, Lower, Op->Upper, Divisor, DivideError);
    return;
  }

  // 128-bit by 64-bit: keep the 64-bit fast path straight-line (zero taken branches)
  // and outline the cold 128-by-64 long division into a PendingOpStub.
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Upper = GetReg(Op->Upper);
  auto& Stub = AddOpStub(&Arm64JITCore::EmitUDiv128Stub, IROp, Node);
  Stub.CustomResume = true;

  // If the upper bits are non-zero, branch out of line to the 128-by-64 stub.
  cbnz_OrRestart(EmitSize, Upper, &Stub.ColdLabel);

  DivideLower();
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EmitUDiv128Stub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_UDiv>();
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Upper = GetReg(Op->Upper);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  ARMEmitter::ForwardLabel DoesNotFit {};
  SpillNZCV();
  EmitDivllu(Quotient, Remainder, Upper, Lower, Divisor, &DoesNotFit);
  FillNZCV();

  // Compute the remainder.
  msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  b_OrRestart(&CurrentOpStub->ResumeLabel);

  (void)Bind(&DoesNotFit);
  FillNZCV();
  b_OrRestart(DivideError);
}

DEF_OP(Not) {
  auto Op = IROp->C<IR::IROp_Not>();

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  mvn(ConvertSize48(IROp), Dst, Src);
}

DEF_OP(Popcount) {
  auto Op = IROp->C<IR::IROp_Popcount>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (CTX->HostFeatures.SupportsCSSC) {
    switch (OpSize) {
    case IR::OpSize::i8Bit:
      uxtb(ARMEmitter::Size::i32Bit, Dst, Src);
      cnt(ARMEmitter::Size::i32Bit, Dst, Dst);
      break;
    case IR::OpSize::i16Bit:
      uxth(ARMEmitter::Size::i32Bit, Dst, Src);
      cnt(ARMEmitter::Size::i32Bit, Dst, Dst);
      break;
    case IR::OpSize::i32Bit: cnt(ARMEmitter::Size::i32Bit, Dst, Src); break;
    case IR::OpSize::i64Bit: cnt(ARMEmitter::Size::i64Bit, Dst, Src); break;
    default: LOGMAN_MSG_A_FMT("Unsupported Popcount size: {}", OpSize);
    }
  } else {
    switch (OpSize) {
    case IR::OpSize::i8Bit:
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Src);
      // only use lowest byte
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      break;
    case IR::OpSize::i16Bit:
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Src);
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      // only count two lowest bytes
      addp(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D(), VTMP1.D());
      break;
    case IR::OpSize::i32Bit:
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Src);
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      // fmov has zero extended, unused bytes are zero
      addv(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      break;
    case IR::OpSize::i64Bit:
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), Src);
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      // fmov has zero extended, unused bytes are zero
      addv(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      break;
    default: LOGMAN_MSG_A_FMT("Unsupported Popcount size: {}", OpSize);
    }

    umov<ARMEmitter::SubRegSize::i8Bit>(Dst, VTMP1, 0);
  }
}

DEF_OP(FindLSB) {
  auto Op = IROp->C<IR::IROp_FindLSB>();
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  // We assume the source is nonzero, so we can ignore upper garbage for smaller types.
  if (CTX->HostFeatures.SupportsCSSC) {
    ctz(EmitSize, Dst, Src);
  } else {
    rbit(EmitSize, TMP1, Src);
    clz(EmitSize, Dst, TMP1);
  }
}

DEF_OP(FindMSB) {
  auto Op = IROp->C<IR::IROp_FindMSB>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  // We assume the source is nonzero, so clz is in [0, Bits - 1] and
  // (Bits - 1) - clz == clz ^ (Bits - 1).
  if (OpSize == IR::OpSize::i16Bit) {
    lsl(EmitSize, Dst, Src, 16);
    clz(EmitSize, Dst, Dst);
  } else {
    clz(EmitSize, Dst, Src);
  }

  eor(EmitSize, Dst, Dst, IR::OpSizeAsBits(OpSize) - 1);
}

DEF_OP(FindTrailingZeroes) {
  auto Op = IROp->C<IR::IROp_FindTrailingZeroes>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (CTX->HostFeatures.SupportsCSSC) {
    if (OpSize == IR::OpSize::i16Bit) {
      // Setting bit 16 ensures zero (masked) inputs return 16 and ignores upper
      // garbage in Src without explicitly masking.
      orr(EmitSize, Dst, Src, 0x10000);
      ctz(EmitSize, Dst, Dst);
    } else {
      ctz(EmitSize, Dst, Src);
    }
    return;
  }

  rbit(EmitSize, Dst, Src);

  if (OpSize == IR::OpSize::i16Bit) {
    // This orr does two things. First, if the (masked) source is zero, it
    // reverses to zero in the top so it forces clz to return 16. Second, it
    // ensures garbage in the upper bits of the source don't affect clz, because
    // they'll rbit to garbage in the bottom below the 0x8000 and be ignored by
    // the clz. So we handle Src upper garbage without explicitly masking.
    orr(EmitSize, Dst, Dst, 0x8000);
  }

  clz(EmitSize, Dst, Dst);
}

DEF_OP(CountLeadingZeroes) {
  auto Op = IROp->C<IR::IROp_CountLeadingZeroes>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (OpSize == IR::OpSize::i16Bit) {
    // Expressing as lsl+orr+clz clears away any garbage in the upper bits
    // (alternatively could do uxth+clz+sub.. equal cost in total).
    lsl(EmitSize, Dst, Src, 16);
    orr(EmitSize, Dst, Dst, 0x8000);
    clz(EmitSize, Dst, Dst);
  } else {
    clz(EmitSize, Dst, Src);
  }
}

DEF_OP(Rev) {
  auto Op = IROp->C<IR::IROp_Rev>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (OpSize == IR::OpSize::i16Bit) {
    rev16(EmitSize, Dst, Src);
  } else {
    rev(EmitSize, Dst, Src);
  }
}

DEF_OP(Rbit) {
  auto Op = IROp->C<IR::IROp_Rbit>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit, "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize48(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  rbit(EmitSize, Dst, Src);
}

DEF_OP(Bfi) {
  auto Op = IROp->C<IR::IROp_Bfi>();
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto SrcDst = GetReg(Op->Dest);
  const auto Src = GetReg(Op->Src);

  if (Dst == SrcDst) {
    // If Dst and SrcDst match then this turns in to a simple BFI instruction.
    bfi(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else if (Dst != Src) {
    // If the destination isn't the source then we can move the DstSrc and insert directly.
    //
    // The move is 64-bit to allow register renaming, the upper bits don't
    // matter because of the bfi's EmitSize.
    mov(ARMEmitter::Size::i64Bit, Dst, SrcDst);
    bfi(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else {
    // Destination didn't match the dst source register.
    // TODO: Inefficient until FEX can have RA constraints here.
    // Use 64-bit moves for 0-cycle register renaming; bfi with EmitSize already zeroes upper bits for i32Bit.
    mov(ARMEmitter::Size::i64Bit, TMP1, SrcDst);
    bfi(EmitSize, TMP1, Src, Op->lsb, Op->Width);

    if (IROp->Size >= IR::OpSize::i32Bit) {
      mov(ARMEmitter::Size::i64Bit, Dst, TMP1.R());
    } else {
      ubfx(EmitSize, Dst, TMP1, 0, IR::OpSizeAsBits(IROp->Size));
    }
  }
}

DEF_OP(Bfxil) {
  auto Op = IROp->C<IR::IROp_Bfxil>();
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto SrcDst = GetReg(Op->Dest);
  const auto Src = GetReg(Op->Src);

  if (Dst == SrcDst) {
    // If Dst and SrcDst match then this turns in to a single instruction.
    bfxil(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else if (Dst != Src) {
    // If the destination isn't the source then we can move the DstSrc and insert directly.
    // The move is 64-bit for 0-cycle register renaming; bfxil with EmitSize ignores/zeroes upper bits for i32Bit.
    mov(ARMEmitter::Size::i64Bit, Dst, SrcDst);
    bfxil(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else {
    // Destination didn't match the dst source register.
    // TODO: Inefficient until FEX can have RA constraints here.
    mov(ARMEmitter::Size::i64Bit, TMP1, SrcDst);
    bfxil(EmitSize, TMP1, Src, Op->lsb, Op->Width);
    mov(ARMEmitter::Size::i64Bit, Dst, TMP1.R());
  }
}

DEF_OP(Bfe) {
  auto Op = IROp->C<IR::IROp_Bfe>();
  LOGMAN_THROW_A_FMT(IROp->Size <= IR::OpSize::i64Bit, "OpSize is too large for BFE: {}", IROp->Size);
  LOGMAN_THROW_A_FMT(Op->Width != 0, "Invalid BFE width of 0");
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (Op->lsb == 0 && Op->Width == 32) {
    mov(ARMEmitter::Size::i32Bit, Dst, Src);
  } else if (Op->lsb == 0 && Op->Width == 64) {
    LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i64Bit, "Must be 64-bit wide register");
    mov(ARMEmitter::Size::i64Bit, Dst, Src);
  } else {
    ubfx(EmitSize, Dst, Src, Op->lsb, Op->Width);
  }
}

DEF_OP(Sbfe) {
  auto Op = IROp->C<IR::IROp_Sbfe>();
  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  sbfx(ConvertSize(IROp), Dst, Src, Op->lsb, Op->Width);
}

DEF_OP(MaskGenerateFromBitWidth) {
  auto Op = IROp->C<IR::IROp_MaskGenerateFromBitWidth>();
  auto BitWidth = GetReg(Op->BitWidth);

  // BitWidth is masked to [0, 63] by callers (SSE4a EXTRQ/INSERTQ):
  //   BitWidth == 0  -> (-1ULL) >> (-0 & 63)  == ~0ULL
  //   BitWidth in 1..63 -> (-1ULL) >> (64 - BitWidth) == (1ULL << BitWidth) - 1
  LoadConstant(ARMEmitter::Size::i64Bit, TMP1, -1);
  neg(ARMEmitter::Size::i64Bit, TMP2, BitWidth);
  lsrv(ARMEmitter::Size::i64Bit, GetReg(Node), TMP1, TMP2);
}

DEF_OP(Select) {
  auto Op = IROp->C<IR::IROp_Select>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);
  const auto CompareEmitSize = Op->CompareSize == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  uint64_t Const;
  auto cc = MapCC(Op->Cond);

  uint64_t const_true, const_false;
  bool is_const_true = IsInlineConstant(Op->TrueVal, &const_true);
  bool is_const_false = IsInlineConstant(Op->FalseVal, &const_false);

  ARMEmitter::Register Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsCSSC && IsGPR(Op->Cmp1) && !is_const_true && !is_const_false && Op->CompareSize == OpSize &&
      (OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit) && !IsInlineConstant(Op->Cmp2, &Const)) {
    const auto Cmp1 = GetReg(Op->Cmp1);
    const auto Cmp2 = GetReg(Op->Cmp2);
    const auto TrueReg = GetReg(Op->TrueVal);
    const auto FalseReg = GetReg(Op->FalseVal);
    const bool Direct = TrueReg == Cmp1 && FalseReg == Cmp2;
    const bool Swapped = TrueReg == Cmp2 && FalseReg == Cmp1;

    if (Direct || Swapped) {
      switch (Op->Cond) {
      case IR::CondClass::SLT:
      case IR::CondClass::SLE:
        if (Direct) {
          smin(EmitSize, Dst, Cmp1, Cmp2);
        } else {
          smax(EmitSize, Dst, Cmp1, Cmp2);
        }
        return;
      case IR::CondClass::SGT:
      case IR::CondClass::SGE:
        if (Direct) {
          smax(EmitSize, Dst, Cmp1, Cmp2);
        } else {
          smin(EmitSize, Dst, Cmp1, Cmp2);
        }
        return;
      case IR::CondClass::ULT:
      case IR::CondClass::ULE:
        if (Direct) {
          umin(EmitSize, Dst, Cmp1, Cmp2);
        } else {
          umax(EmitSize, Dst, Cmp1, Cmp2);
        }
        return;
      case IR::CondClass::UGT:
      case IR::CondClass::UGE:
        if (Direct) {
          umax(EmitSize, Dst, Cmp1, Cmp2);
        } else {
          umin(EmitSize, Dst, Cmp1, Cmp2);
        }
        return;
      default: break;
      }
    }
  }

  if (IsGPR(Op->Cmp1)) {
    const auto Src1 = GetReg(Op->Cmp1);

    if (IsInlineConstant(Op->Cmp2, &Const)) {
      cmp(CompareEmitSize, Src1, Const);
    } else {
      const auto Src2 = GetReg(Op->Cmp2);
      cmp(CompareEmitSize, Src1, Src2);
    }
  } else if (IsFPR(Op->Cmp1)) {
    EnsureAFPActive();
    const auto Src1 = GetVReg(Op->Cmp1);
    const auto Src2 = GetVReg(Op->Cmp2);
    fcmp(Op->CompareSize == IR::OpSize::i64Bit ? ARMEmitter::ScalarRegSize::i64Bit : ARMEmitter::ScalarRegSize::i32Bit, Src1, Src2);
  } else {
    LOGMAN_MSG_A_FMT("Select: Expected GPR or FPR");
  }

  const uint64_t all_ones = OpSize == IR::OpSize::i64Bit ? 0xffff'ffff'ffff'ffffull : 0xffff'ffffull;

  if (is_const_true && is_const_false) {
    const uint64_t ct = const_true & all_ones;
    const uint64_t cf = const_false & all_ones;
    if (cf == 0 && ct == 1) {
      cset(EmitSize, Dst, cc);
    } else if (cf == 0 && ct == all_ones) {
      csetm(EmitSize, Dst, cc);
    } else if (ct == 0 && cf == 1) {
      cset(EmitSize, Dst, InvertCondition(cc));
    } else if (ct == 0 && cf == all_ones) {
      csetm(EmitSize, Dst, InvertCondition(cc));
    } else {
      LOGMAN_MSG_A_FMT("Select: Unsupported compare inline parameters");
    }
  } else if (is_const_true) {
    const uint64_t ct = const_true & all_ones;
    const auto FalseReg = GetReg(Op->FalseVal);
    const auto InvCC = InvertCondition(cc);
    if (ct == 0) {
      csel(EmitSize, Dst, FalseReg, ARMEmitter::Reg::zr, InvCC);
    } else if (ct == 1) {
      csinc(EmitSize, Dst, FalseReg, ARMEmitter::Reg::zr, InvCC);
    } else if (ct == all_ones) {
      csinv(EmitSize, Dst, FalseReg, ARMEmitter::Reg::zr, InvCC);
    } else {
      LOGMAN_MSG_A_FMT("Select: Unsupported compare inline parameters");
    }
  } else if (is_const_false) {
    const uint64_t cf = const_false & all_ones;
    const auto TrueReg = GetReg(Op->TrueVal);
    if (cf == 0) {
      csel(EmitSize, Dst, TrueReg, ARMEmitter::Reg::zr, cc);
    } else if (cf == 1) {
      csinc(EmitSize, Dst, TrueReg, ARMEmitter::Reg::zr, cc);
    } else if (cf == all_ones) {
      csinv(EmitSize, Dst, TrueReg, ARMEmitter::Reg::zr, cc);
    } else {
      LOGMAN_MSG_A_FMT("Select: Unsupported compare inline parameters");
    }
  } else {
    csel(EmitSize, Dst, GetReg(Op->TrueVal), GetReg(Op->FalseVal), cc);
  }
}

DEF_OP(SMin) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for SMin");
  auto Op = IROp->C<IR::IROp_SMin>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const int64_t SignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<int32_t>(Const) : static_cast<int64_t>(Const);
    smin(EmitSize, GetReg(Node), GetReg(Op->Src1), SignedImm);
  } else {
    smin(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(SMax) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for SMax");
  auto Op = IROp->C<IR::IROp_SMax>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const int64_t SignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<int32_t>(Const) : static_cast<int64_t>(Const);
    smax(EmitSize, GetReg(Node), GetReg(Op->Src1), SignedImm);
  } else {
    smax(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(UMin) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for UMin");
  auto Op = IROp->C<IR::IROp_UMin>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const uint64_t UnsignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<uint32_t>(Const) : Const;
    umin(EmitSize, GetReg(Node), GetReg(Op->Src1), UnsignedImm);
  } else {
    umin(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(UMax) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for UMax");
  auto Op = IROp->C<IR::IROp_UMax>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const uint64_t UnsignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<uint32_t>(Const) : Const;
    umax(EmitSize, GetReg(Node), GetReg(Op->Src1), UnsignedImm);
  } else {
    umax(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(Abs) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for Abs");
  auto Op = IROp->C<IR::IROp_Abs>();
  abs(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src));
}

DEF_OP(NZCVSelect) {
  auto Op = IROp->C<IR::IROp_NZCVSelect>();
  const auto EmitSize = ConvertSize(IROp);

  auto cc = MapCC(Op->Cond);

  uint64_t const_true, const_false;
  bool is_const_true = IsInlineConstant(Op->TrueVal, &const_true);
  bool is_const_false = IsInlineConstant(Op->FalseVal, &const_false);

  const uint64_t all_ones = IROp->Size == IR::OpSize::i64Bit ? 0xffff'ffff'ffff'ffffull : 0xffff'ffffull;

  ARMEmitter::Register Dst = GetReg(Node);

  if (is_const_true && is_const_false) {
    const uint64_t ct = const_true & all_ones;
    const uint64_t cf = const_false & all_ones;
    if (cf == 0 && ct == 1) {
      cset(EmitSize, Dst, cc);
    } else if (cf == 0 && ct == all_ones) {
      csetm(EmitSize, Dst, cc);
    } else if (ct == 0 && cf == 1) {
      cset(EmitSize, Dst, InvertCondition(cc));
    } else if (ct == 0 && cf == all_ones) {
      csetm(EmitSize, Dst, InvertCondition(cc));
    } else {
      LOGMAN_MSG_A_FMT("NZCVSelect: Unsupported constant");
    }
  } else if (is_const_true) {
    const uint64_t ct = const_true & all_ones;
    const auto FalseReg = GetReg(Op->FalseVal);
    const auto InvCC = InvertCondition(cc);
    if (ct == 0) {
      csel(EmitSize, Dst, FalseReg, ARMEmitter::Reg::zr, InvCC);
    } else if (ct == 1) {
      csinc(EmitSize, Dst, FalseReg, ARMEmitter::Reg::zr, InvCC);
    } else if (ct == all_ones) {
      csinv(EmitSize, Dst, FalseReg, ARMEmitter::Reg::zr, InvCC);
    } else {
      LOGMAN_MSG_A_FMT("NZCVSelect: Unsupported constant");
    }
  } else if (is_const_false) {
    const uint64_t cf = const_false & all_ones;
    const auto TrueReg = GetReg(Op->TrueVal);
    if (cf == 0) {
      csel(EmitSize, Dst, TrueReg, ARMEmitter::Reg::zr, cc);
    } else if (cf == 1) {
      csinc(EmitSize, Dst, TrueReg, ARMEmitter::Reg::zr, cc);
    } else if (cf == all_ones) {
      csinv(EmitSize, Dst, TrueReg, ARMEmitter::Reg::zr, cc);
    } else {
      LOGMAN_MSG_A_FMT("NZCVSelect: Unsupported constant");
    }
  } else {
    csel(EmitSize, Dst, GetReg(Op->TrueVal), GetReg(Op->FalseVal), cc);
  }
}

DEF_OP(NZCVSelectV) {
  auto Op = IROp->C<IR::IROp_NZCVSelectV>();

  auto cc = MapCC(Op->Cond);
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  fcsel(SubRegSize.Scalar, GetVReg(Node), GetVReg(Op->TrueVal), GetVReg(Op->FalseVal), cc);
}

DEF_OP(NZCVSelectIncrement) {
  auto Op = IROp->C<IR::IROp_NZCVSelectIncrement>();

  csinc(ConvertSize(IROp), GetReg(Node), GetReg(Op->TrueVal), GetZeroableReg(Op->FalseVal), MapCC(Op->Cond));
}

DEF_OP(VExtractToGPR) {
  const auto Op = IROp->C<IR::IROp_VExtractToGPR>();
  const auto OpSize = IROp->Size;

  constexpr auto AVXRegBitSize = Core::CPUState::XMM_AVX_REG_SIZE * 8;
  constexpr auto SSERegBitSize = Core::CPUState::XMM_SSE_REG_SIZE * 8;
  const auto ElementSizeBits = IR::OpSizeAsBits(Op->Header.ElementSize);

  const auto Offset = ElementSizeBits * Op->Index;
  const auto Is256Bit = Offset >= SSERegBitSize;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  const auto PerformMove = [&](const ARMEmitter::VRegister reg, int index) {
    switch (OpSize) {
    case IR::OpSize::i8Bit: umov<ARMEmitter::SubRegSize::i8Bit>(Dst, reg, index); break;
    case IR::OpSize::i16Bit: umov<ARMEmitter::SubRegSize::i16Bit>(Dst, reg, index); break;
    case IR::OpSize::i32Bit: umov<ARMEmitter::SubRegSize::i32Bit>(Dst, reg, index); break;
    case IR::OpSize::i64Bit: umov<ARMEmitter::SubRegSize::i64Bit>(Dst, reg, index); break;
    default: LOGMAN_MSG_A_FMT("Unhandled ExtractElementSize: {}", OpSize); break;
    }
  };

  if (Offset < SSERegBitSize) {
    // Desired data lies within the lower 128-bit lane, so we
    // can treat the operation as a 128-bit operation, even
    // when acting on larger register sizes.
    PerformMove(Vector, Op->Index);
  } else {
    LOGMAN_THROW_A_FMT(Is256Bit, "Can't perform 256-bit extraction with op side: {}", OpSize);
    LOGMAN_THROW_A_FMT(Offset < AVXRegBitSize, "Trying to extract element outside bounds of register. Offset={}, Index={}", Offset, Op->Index);

    // Move the upper 128-bit lane down into VTMP1 in a single unpredicated instruction.
    dup(ARMEmitter::SubRegSize::i128Bit, VTMP1.Z(), Vector.Z(), 1);

    // Sanitize the zero-based index to work on the now-moved
    // upper half of the vector.
    const auto SanitizedIndex = [OpSize, Op] {
      switch (OpSize) {
      case IR::OpSize::i8Bit: return Op->Index - 16;
      case IR::OpSize::i16Bit: return Op->Index - 8;
      case IR::OpSize::i32Bit: return Op->Index - 4;
      case IR::OpSize::i64Bit: return Op->Index - 2;
      default: LOGMAN_MSG_A_FMT("Unhandled OpSize: {}", OpSize); return 0;
      }
    }();

    // Move the value from the now-low-lane data.
    PerformMove(VTMP1, SanitizedIndex);
  }
}

DEF_OP(Float_ToGPR_ZS) {
  EnsureAFPActive();
  auto Op = IROp->C<IR::IROp_Float_ToGPR_ZS>();

  ARMEmitter::Register Dst = GetReg(Node);
  ARMEmitter::VRegister Src = GetVReg(Op->Scalar);

  if (Op->SrcElementSize == IR::OpSize::i64Bit) {
    fcvtzs(ConvertSize(IROp), Dst, Src.D());
  } else {
    fcvtzs(ConvertSize(IROp), Dst, Src.S());
  }
}

DEF_OP(FCmp) {
  EnsureAFPActive();
  auto Op = IROp->C<IR::IROp_FCmp>();
  const auto EmitSubSize = Op->ElementSize == IR::OpSize::i64Bit ? ARMEmitter::ScalarRegSize::i64Bit : ARMEmitter::ScalarRegSize::i32Bit;

  ARMEmitter::VRegister Scalar1 = GetVReg(Op->Scalar1);

  uint64_t Const {};
  if (IsInlineConstant(Op->Scalar2, &Const)) {
    LOGMAN_THROW_A_FMT(Const == 0, "FCmp only supports #0.0 inline constant");
    if (Op->ElementSize == IR::OpSize::i64Bit) {
      fcmp(Scalar1.D());
    } else {
      fcmp(Scalar1.S());
    }
  } else {
    ARMEmitter::VRegister Scalar2 = GetVReg(Op->Scalar2);
    fcmp(EmitSubSize, Scalar1, Scalar2);
  }
}

} // namespace FEXCore::CPU
