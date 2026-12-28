// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-to-ir, opcodes|dispatcher-implementations
desc: Handles x86/64 x87 to IR
$end_info$
*/

#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>

#include <stddef.h>
#include <stdint.h>

namespace FEXCore::IR {
class OrderedNode;

#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

// F64 ops
// Float load op with memory operand
void OpDispatchBuilder::FLDF64(OpcodeArgs, IR::OpSize Width) {
  Ref Data = LoadSourceFPR_WithOpSize(Op, Op->Src[0], Width, Op->Flags);
  // Convert to 64bit float
  Ref ConvertedData = Data;
  if (Width == OpSize::i32Bit) {
    ConvertedData = _Float_FToF(OpSize::i64Bit, OpSize::i32Bit, Data);
  } else if (Width == OpSize::f80Bit) {
    ConvertedData = _F80CVT(OpSize::i64Bit, Data);
  }
  _PushStack(ConvertedData, Data, Width);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FBLDF64(OpcodeArgs) {
  // Read from memory
  Ref Data = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::f80Bit, Op->Flags);
  Ref ConvertedData = _F80BCDLoad(Data);
  ConvertedData = _F80CVT(OpSize::i64Bit, ConvertedData);
  _PushStack(ConvertedData, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FBSTPF64(OpcodeArgs) {
  Ref converted = _F80CVTTo(_ReadStackValue(0), OpSize::i64Bit);
  converted = _F80BCDStore(converted);
  StoreResultFPR_WithOpSize(Op, Op->Dest, converted, OpSize::f80Bit, OpSize::i8Bit);
  _PopStackDestroy();
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FLDF64_Const(OpcodeArgs, uint64_t Num) {
  Ref Data {};
  if (Num == 0) {
    Data = LoadZeroVector(OpSize::i64Bit);
  } else if (Num == 0x3FF0'0000'0000'0000ULL) {
    // Use a fresh 1-use constant so VCastFromGPR always fuses to `fmov d, #1.0`
    // without touching a GPR even when multiple `fld1` ops occur in the same block.
    Data = _VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, _Constant(Num));
  } else {
    // Non-trivial transcendental constants (pi, log2(10), log2(e), log10(2), ln(2)) require a 4-instruction
    // GPR literal build plus GPR-to-FPR move. Reuse an earlier identical vector materialization in the
    // same block rather than rebuilding it on every push.
    if (CurrentCodeBlock != nullptr && CurrentWriteCursor != nullptr) {
      const uintptr_t ListBegin = DualListData.ListBegin();
      const uintptr_t DataBegin = DualListData.DataBegin();
      uint32_t ScanCount = 0;
      for (Ref Node = CurrentWriteCursor; Node != nullptr && ScanCount < 256; ++ScanCount) {
        const auto* Header = Node->Op(DataBegin);
        if (Header->Op == OP_BEGINBLOCK) {
          break;
        }
        if (Header->Op == OP_VCASTFROMGPR && Header->Size == OpSize::i64Bit && Header->ElementSize == OpSize::i64Bit) {
          const auto* CastOp = Header->C<IROp_VCastFromGPR>();
          uint64_t ConstVal {};
          if (IsValueConstant(CastOp->Src, &ConstVal) && ConstVal == Num) {
            Data = Node;
            break;
          }
        }
        if (Node->Header.Previous.IsInvalid()) {
          break;
        }
        Node = Node->Header.Previous.GetNode(ListBegin);
      }
    }
    if (!Data) {
      Data = _VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, Constant(Num));
    }
  }
  _PushStack(Data, Data, OpSize::i64Bit);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FILDF64(OpcodeArgs) {
  const auto ReadWidth = OpSizeFromSrc(Op);

  // Read from memory
  Ref ConvertedData {};
  if (ReadWidth == OpSize::i64Bit) {
    // Load the 64-bit integer directly into an FPR and convert with scalar AdvSIMD scvtf,
    // avoiding a GPR load + GPR-to-FPR domain crossing.
    Ref Data = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i64Bit, Op->Flags);
    ConvertedData = _Vector_SToF(OpSize::i64Bit, OpSize::i64Bit, Data);
  } else {
    Ref Data = LoadSourceGPR_WithOpSize(Op, Op->Src[0], ReadWidth, Op->Flags);
    if (ReadWidth == OpSize::i16Bit) {
      Data = _Sbfe(OpSize::i64Bit, IR::OpSizeAsBits(ReadWidth), 0, Data);
    }
    ConvertedData = _Float_FromGPR_S(OpSize::i64Bit, ReadWidth == OpSize::i32Bit ? OpSize::i32Bit : OpSize::i64Bit, Data);
  }
  _PushStack(ConvertedData, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FISTF64(OpcodeArgs, bool Truncate) {
  const auto Size = OpSizeFromSrc(Op);

  Ref data = _ReadStackValue(0);
  if (!Truncate) {
    data = _Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, data, RoundMode::Host);
  }

  if (Size == OpSize::i64Bit || Size == OpSize::i16Bit) {
    // Keep 64-bit and 16-bit integer conversions in scalar D-register form to avoid GPR transfer
    // and unnecessary upper-lane conversion.
    data = _Vector_FToZS(OpSize::i64Bit, OpSize::i64Bit, data);
    StoreResultFPR_WithOpSize(Op, Op->Dest, data, Size, OpSize::i8Bit);
  } else {
    data = _Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, data);
    StoreResultGPR_WithOpSize(Op, Op->Dest, data, Size, OpSize::i8Bit,
                              CTX->IsVectorAtomicTSOEnabled() ? MemoryAccessType::DEFAULT : MemoryAccessType::NONTSO);
  }

  if ((Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FADDF64(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) { // Implicit argument case
    auto Offset = Op->OP & 7;
    auto St0 = 0;
    if (ResInST0 == OpResult::RES_STI) {
      _F80AddStack(Offset, St0);
    } else {
      _F80AddStack(St0, Offset);
    }
    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  // We have one memory argument
  Ref arg {};

  if (Integer) {
    arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    if (Width == OpSize::i16Bit) {
      arg = _Sbfe(OpSize::i64Bit, 16, 0, arg);
    }
    arg = _Float_FromGPR_S(OpSize::i64Bit, Width == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit, arg);
  } else if (Width == OpSize::i32Bit) {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    arg = _Float_FToF(OpSize::i64Bit, OpSize::i32Bit, arg);
  } else if (Width == OpSize::i64Bit) {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  } else {
    FEX_UNREACHABLE;
  }

  // top of stack is at offset zero
  _F80AddValue(0, arg);
  StoreX87FIP(Op);
}

// FIXME: following is very similar to FADDF64
void OpDispatchBuilder::FMULF64(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) { // Implicit argument case
    auto offset = Op->OP & 7;
    auto st0 = 0;
    if (ResInST0 == OpResult::RES_STI) {
      _F80MulStack(offset, st0);
    } else {
      _F80MulStack(st0, offset);
    }
    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  // We have one memory argument
  Ref arg {};

  if (Integer) {
    arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    if (Width == OpSize::i16Bit) {
      arg = _Sbfe(OpSize::i64Bit, 16, 0, arg);
    }
    arg = _Float_FromGPR_S(OpSize::i64Bit, Width == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit, arg);
  } else if (Width == OpSize::i32Bit) {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    arg = _Float_FToF(OpSize::i64Bit, OpSize::i32Bit, arg);
  } else if (Width == OpSize::i64Bit) {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  } else {
    FEX_UNREACHABLE;
  }

  // top of stack is at offset zero
  _F80MulValue(0, arg);

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FDIVF64(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) {
    const auto offset = Op->OP & 7;
    const auto st0 = 0;

    if (Reverse) {
      if (ResInST0 == OpResult::RES_STI) {
        _F80DivStack(offset, st0, offset);
      } else {
        _F80DivStack(st0, offset, st0);
      }
    } else {
      if (ResInST0 == OpResult::RES_STI) {
        _F80DivStack(offset, offset, st0);
      } else {
        _F80DivStack(st0, st0, offset);
      }
    }

    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  // We have one memory argument
  Ref Arg {};

  if (Width == OpSize::i16Bit || Width == OpSize::i32Bit || Width == OpSize::i64Bit) {
    if (Integer) {
      Arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
      if (Width == OpSize::i16Bit) {
        Arg = _Sbfe(OpSize::i64Bit, 16, 0, Arg);
      }
      Arg = _Float_FromGPR_S(OpSize::i64Bit, Width == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit, Arg);
    } else if (Width == OpSize::i32Bit) {
      Arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
      Arg = _Float_FToF(OpSize::i64Bit, OpSize::i32Bit, Arg);
    } else if (Width == OpSize::i64Bit) {
      Arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    }
  } else {
    FEX_UNREACHABLE;
  }

  // top of stack is at offset zero
  if (Reverse) {
    _F80DivRValue(Arg, 0);
  } else {
    _F80DivValue(0, Arg);
  }

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FSUBF64(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) {
    const auto Offset = Op->OP & 7;
    const auto St0 = 0;

    if (Reverse) {
      if (ResInST0 == OpResult::RES_STI) {
        _F80SubStack(Offset, St0, Offset);
      } else {
        _F80SubStack(St0, Offset, St0);
      }
    } else {
      if (ResInST0 == OpResult::RES_STI) {
        _F80SubStack(Offset, Offset, St0);
      } else {
        _F80SubStack(St0, St0, Offset);
      }
    }

    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);

    return;
  }

  // We have one memory argument
  Ref arg {};

  if (Width == OpSize::i16Bit || Width == OpSize::i32Bit || Width == OpSize::i64Bit) {
    if (Integer) {
      arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
      if (Width == OpSize::i16Bit) {
        arg = _Sbfe(OpSize::i64Bit, 16, 0, arg);
      }
      arg = _Float_FromGPR_S(OpSize::i64Bit, Width == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit, arg);
    } else if (Width == OpSize::i32Bit) {
      arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
      arg = _Float_FToF(OpSize::i64Bit, OpSize::i32Bit, arg);
    } else if (Width == OpSize::i64Bit) {
      arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    }
  } else {
    FEX_UNREACHABLE;
  }

  // top of stack is at offset zero
  if (Reverse) {
    _F80SubRValue(arg, 0);
  } else {
    _F80SubValue(0, arg);
  }

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FTSTF64(OpcodeArgs) {
  // We are going to clobber NZCV, make sure it's in a GPR first.
  SaveNZCV();

  // Now we do our comparison.
  _F80StackTest(0);
  ConvertNZCVToX87();
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FCOMIF64(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::FCOMIFlags WhichFlags, bool PopTwice) {
  Ref arg {};
  Ref b {};
  const bool IsSelfCompare = Op->Src[0].IsNone() && (Op->OP & 7) == 0;

  if (Op->Src[0].IsNone()) {
    // Implicit arg
    uint8_t offset = Op->OP & 7;
    b = _ReadStackValue(offset);
  } else if (Width == OpSize::i16Bit || Width == OpSize::i32Bit || Width == OpSize::i64Bit) {
    // Memory arg
    if (Integer) {
      arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
      if (Width == OpSize::i16Bit) {
        arg = _Sbfe(OpSize::i64Bit, 16, 0, arg);
      }
      b = _Float_FromGPR_S(OpSize::i64Bit, Width == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit, arg);
    } else if (Width == OpSize::i32Bit) {
      arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
      b = _Float_FToF(OpSize::i64Bit, OpSize::i32Bit, arg);
    } else if (Width == OpSize::i64Bit) {
      b = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    }
  } else {
    FEX_UNREACHABLE;
  }

  if (WhichFlags == FCOMIFlags::FLAGS_X87) {
    // We are going to clobber NZCV, make sure it's in a GPR first.
    SaveNZCV();

    _F80CmpValue(b);
    if (IsSelfCompare) {
      // Self-compare st0 against st0: ordered values are always equal (C0=0, C1=0, C2=0, C3=1),
      // while NaN is unordered (C0=1, C1=0, C2=1, C3=1). Thus C0 == C2 == VS, C1 == 0, C3 == 1.
      Ref Unordered = _NZCVSelect01(CondClass::VS);
      SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(Unordered);
      SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
      SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(Unordered);
      SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(Constant(1));
    } else {
      ConvertNZCVToX87();
    }
  } else {
    HandleNZCVWrite();
    _F80CmpValue(b);
    ComissFlags();
  }

  if (PopTwice) {
    _PopStackDestroy();
    _PopStackDestroy();
  } else if ((Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FXTRACTF64(OpcodeArgs) {
  // Split node into SIG and EXP while handling the special cases entirely in the FP/SIMD domain
  // (no GPR<->FP crossings and no NZCV save/restore):
  //   val == +/-0.0  => sig = val,   exp = -Inf
  //   val == +/-Inf  => sig = val,   exp = +Inf
  //   val is NaN     => sig = val,   exp = val
  //   finite nonzero => sig = (val & ~0x7ff0...) | 1.0, exp = double((|val| >> 52) - 1023)
  Ref Node = _ReadStackValue(0);

  // fabs clears bit 63 purely bitwise without flushing subnormals or quieting SNaNs.
  Ref Abs = _VFAbs(OpSize::i64Bit, OpSize::i64Bit, Node);

  // Materialize 1.0 (0x3ff0_0000_0000_0000) directly via fmov d, #1.0 (fresh 1-use constant
  // fuses in VCastFromGPR without touching any GPR), then derive +Inf/exponent mask
  // (0x7ff0_0000_0000_0000 = (1.0 + 1.0) | 1.0) and -Inf in SIMD.
  Ref One = _VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, _Constant(0x3ff0'0000'0000'0000ULL));
  Ref Inf = _VOr(OpSize::i64Bit, _VAdd(OpSize::i64Bit, OpSize::i64Bit, One, One), One);
  Ref NegInf = _VFNeg(OpSize::i64Bit, OpSize::i64Bit, Inf);

  // Extract unbiased exponent: Abs has bit 63 clear and One = 1023 << 52 has zero mantissa,
  // so (Abs - One) >>s 52 computes floor((Abs - 1023 * 2^52) / 2^52) == (Abs >> 52) - 1023
  // identically for every 64-bit IEEE-754 double bit pattern without a separate bias shift.
  Ref ExpNZ =
    _Vector_SToF(OpSize::i64Bit, OpSize::i64Bit, _VSShrI(OpSize::i64Bit, OpSize::i64Bit, _VSub(OpSize::i64Bit, OpSize::i64Bit, Abs, One), 52));

  // Significand for finite non-zero inputs: preserve sign and mantissa, set exponent to 1023 (1.0).
  // One dies here so VBSL(Inf, One, Node) coalesces onto One as a single in-place BIF instruction.
  Ref SigNZ = _VBSL(OpSize::i64Bit, Inf, One, Node);

  // Both Abs and Inf have sign bit 0, so signed 64-bit CMGT matches unsigned magnitude comparison:
  //   Abs == 0        => IsZero
  //   0 < Abs < Inf   => IsFiniteNZ
  //   Abs > Inf       => IsNaN
  //   Abs == Inf      => !IsZero && !IsFiniteNZ && !IsNaN (+/-Inf)
  Ref IsZero = _VCMPEQZ(OpSize::i64Bit, OpSize::i64Bit, Abs);
  Ref IsFinite = _VCMPGT(OpSize::i64Bit, OpSize::i64Bit, Inf, Abs);
  Ref IsFiniteNZ = _VAndn(OpSize::i64Bit, IsFinite, IsZero);
  Ref IsNaN = _VCMPGT(OpSize::i64Bit, OpSize::i64Bit, Abs, Inf);

  // Each mask dies on its sole BSL use, avoiding destructive-mask preservation moves
  // and reducing the exponent select tree depth from 3 serial BSLs to 2 parallel BSLs.
  Ref Sig = _VBSL(OpSize::i64Bit, IsFiniteNZ, SigNZ, Node);
  Ref ExpFin = _VBSL(OpSize::i64Bit, IsZero, NegInf, ExpNZ);
  Ref ExpInfOrNaN = _VBSL(OpSize::i64Bit, IsNaN, Node, Inf);
  Ref Exp = _VBSL(OpSize::i64Bit, IsFinite, ExpFin, ExpInfOrNaN);

  _PopStackDestroy();
  _PushStack(Exp, Invalid(), OpSize::iInvalid);
  _PushStack(Sig, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}
} // namespace FEXCore::IR
