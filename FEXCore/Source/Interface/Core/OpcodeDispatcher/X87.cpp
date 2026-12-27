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
#include "Interface/Core/Addressing.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/FPState.h>

#include <stddef.h>
#include <stdint.h>

namespace FEXCore::IR {
class OrderedNode;
#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

Ref OpDispatchBuilder::GetX87Top() {
  // Yes, we are storing 3 bits in a single flag register.
  // Deal with it
  return _LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
}

void OpDispatchBuilder::SetX87FTW(Ref FTW) {
  _StackForceSlow(); // Invalidate x87 FTW register cache

  // For the output, we want a 1-bit for each pair not equal to 11 (Empty).
  static_assert(static_cast<uint8_t>(FPState::X87Tag::Empty) == 0b11);

  // Make even bits 1 if the pair is equal to 11, and 0 otherwise.
  FTW = _AndShift(OpSize::i32Bit, FTW, FTW, ShiftType::LSR, 1);

  // Invert FTW and clear the odd bits. Even bits are 1 if the pair
  // is not equal to 11, and odd bits are 0.
  FTW = _Andn(OpSize::i32Bit, Constant(0x55555555), FTW);

  // All that's left is to compact away the odd bits. That is a Morton
  // deinterleave operation, which has a standard solution. See
  // https://stackoverflow.com/questions/3137266/how-to-de-interleave-bits-unmortonizing
  FTW = _And(OpSize::i32Bit, _Orlshr(OpSize::i32Bit, FTW, FTW, 1), Constant(0x33333333));
  FTW = _And(OpSize::i32Bit, _Orlshr(OpSize::i32Bit, FTW, FTW, 2), Constant(0x0f0f0f0f));
  FTW = _Orlshr(OpSize::i32Bit, FTW, FTW, 4);

  // ...and that's it. StoreContext implicitly does the final masking.
  _StoreContextGPR(OpSize::i8Bit, FTW, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
}

void OpDispatchBuilder::SetX87Top(Ref Value) {
  _StoreContextGPR(OpSize::i8Bit, Value, offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
}

// Float LoaD operation with memory operand
void OpDispatchBuilder::FLD(OpcodeArgs, IR::OpSize Width) {
  Ref Data = LoadSourceFPR_WithOpSize(Op, Op->Src[0], Width, Op->Flags);
  Ref ConvertedData = Data;
  // Convert to 80bit float
  if (Width == OpSize::i32Bit || Width == OpSize::i64Bit) {
    ConvertedData = _F80CVTTo(Data, Width);
  }
  _PushStack(ConvertedData, Data, Width);
  StoreX87FIP(Op);
}

// Float LoaD operation with memory operand
void OpDispatchBuilder::FLDFromStack(OpcodeArgs) {
  _CopyPushStack(Op->OP & 7);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FBLD(OpcodeArgs) {
  // Read from memory
  Ref Data = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::f80Bit, Op->Flags);
  Ref ConvertedData = _F80BCDLoad(Data);
  _PushStack(ConvertedData, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FBSTP(OpcodeArgs) {
  Ref converted = _F80BCDStore(_ReadStackValue(0));
  StoreResultFPR_WithOpSize(Op, Op->Dest, converted, OpSize::f80Bit, OpSize::i8Bit);
  _PopStackDestroy();
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FLD_Const(OpcodeArgs, NamedVectorConstant K) {
  // Update TOP
  Ref Data = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, K);
  _PushStack(Data, Data, OpSize::f80Bit);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FILD(OpcodeArgs) {
  const auto ReadWidth = OpSizeFromSrc(Op);
  // Read from memory
  Ref Data = LoadSourceGPR_WithOpSize(Op, Op->Src[0], ReadWidth, Op->Flags);

  // Sign extend to 64bits
  if (ReadWidth != OpSize::i64Bit) {
    Data = _Sbfe(OpSize::i64Bit, IR::OpSizeAsBits(ReadWidth), 0, Data);
  }

  // We're about to clobber flags to grab the sign, so save NZCV.
  SaveNZCV();

  // Extract sign+bias base and make integer absolute
  auto zero = _InlineConstant(0);
  _SubNZCV(OpSize::i64Bit, Data, zero);
  auto sign_bias = _NZCVSelect(OpSize::i64Bit, CondClass::SLT, Constant(0x8000 | (0x3fff + 63)), Constant(0x3fff + 63));
  auto absolute = _Neg(OpSize::i64Bit, Data, CondClass::MI);

  // left justify the absolute integer
  auto shift = _CountLeadingZeroes(OpSize::i64Bit, absolute);
  auto shifted = _Lshl(OpSize::i64Bit, absolute, shift);

  // Since shift is in [0, 63] for non-zero Data, subtracting shift from (sign | 0x403E)
  // never borrows across bit 15, yielding (sign | (0x403E - shift)) directly.
  // Data == 0 iff absolute == 0, so reuse the NZCV flags already set by _SubNZCV above.
  auto adjusted_upper = Sub(OpSize::i64Bit, sign_bias, shift);
  auto upper = _NZCVSelect(OpSize::i64Bit, CondClass::NEQ, adjusted_upper, zero);

  Ref ConvertedData = _VLoadTwoGPRs(shifted, upper);
  _PushStack(ConvertedData, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FST(OpcodeArgs, IR::OpSize Width) {
  LOGMAN_THROW_A_FMT(Width == OpSize::i32Bit || Width == OpSize::i64Bit || Width == OpSize::f80Bit, "Invalid store width for FST");
  const auto SourceSize = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::f80Bit;
  AddressMode A = DecodeAddress(Op, Op->Dest, MemoryAccessType::DEFAULT, false);

  A = SelectAddressModeCached(A, GetGPROpSize(), CTX->HostFeatures.SupportsTSOImm9, false, false, Width);
  _StoreStackMem(SourceSize, Width, A.Base, A.Index, OpSize::iInvalid, A.IndexType, A.IndexScale);

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FSTToStack(OpcodeArgs) {
  const uint8_t Offset = Op->OP & 7;
  const bool Pop = (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0;
  if (Offset != 0 || !Pop) {
    _StoreStackToStack(Offset);
  }

  if (Pop) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

// Store integer to memory (possibly with truncation)
void OpDispatchBuilder::FIST(OpcodeArgs, bool Truncate) {
  const auto Size = OpSizeFromSrc(Op);
  Ref Data = _ReadStackValue(0);

  Data = _F80CVTInt(Size, Data, Truncate);

  StoreResultGPR_WithOpSize(Op, Op->Dest, Data, Size, OpSize::i8Bit,
                            CTX->IsVectorAtomicTSOEnabled() ? MemoryAccessType::DEFAULT : MemoryAccessType::NONTSO);

  if ((Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FADD(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::OpResult ResInST0) {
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

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref Arg {};
  if (Integer) {
    Arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTToInt(Arg, Width);
  } else {
    Arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTTo(Arg, Width);
  }

  // top of stack is at offset zero
  _F80AddValue(0, Arg);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FMUL(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::OpResult ResInST0) {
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

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref arg {};
  if (Integer) {
    arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTToInt(arg, Width);
  } else {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTTo(arg, Width);
  }

  // top of stack is at offset zero
  _F80MulValue(0, arg);

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FDIV(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) {
    const uint8_t Offset = Op->OP & 7;
    const uint8_t St0 = 0;
    const uint8_t Result = (ResInST0 == OpResult::RES_STI) ? Offset : St0;

    if (Reverse ^ (ResInST0 == OpResult::RES_STI)) {
      _F80DivStack(Result, Offset, St0);
    } else {
      _F80DivStack(Result, St0, Offset);
    }

    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref arg {};
  if (Integer) {
    arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTToInt(arg, Width);
  } else {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTTo(arg, Width);
  }

  // top of stack is at offset zero
  if (Reverse) {
    _F80DivRValue(arg, 0);
  } else {
    _F80DivValue(0, arg);
  }

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FSUB(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) {
    const auto Offset = Op->OP & 7;
    const auto St0 = 0;
    const auto Result = (ResInST0 == OpResult::RES_STI) ? Offset : St0;

    if (Reverse ^ (ResInST0 == OpResult::RES_STI)) {
      _F80SubStack(Result, Offset, St0);
    } else {
      _F80SubStack(Result, St0, Offset);
    }

    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref Arg {};
  if (Integer) {
    Arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTToInt(Arg, Width);
  } else {
    Arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTTo(Arg, Width);
  }

  // top of stack is at offset zero
  if (Reverse) {
    _F80SubRValue(Arg, 0);
  } else {
    _F80SubValue(0, Arg);
  }

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

Ref OpDispatchBuilder::GetX87FTW_Helper() {
  // AbridgedFTWIndex has 1-bit per slot (8 slots). Duplicate each bit to get
  // 2-bits per slot (16-bit result). Duplicating bits is equivalent to
  // Morton interleaving a number with itself. To interleave efficiently two
  // bytes, we use the well-known bit twiddling algorithm:
  //
  // https://graphics.stanford.edu/~seander/bithacks.html#InterleaveBMN
  Ref X = _LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
  X = _Orlshl(OpSize::i32Bit, X, X, 4);
  X = _And(OpSize::i32Bit, X, Constant(0x0f0f0f0f));
  X = _Orlshl(OpSize::i32Bit, X, X, 2);
  X = _And(OpSize::i32Bit, X, Constant(0x33333333));
  X = _Orlshl(OpSize::i32Bit, X, X, 1);
  X = _And(OpSize::i32Bit, X, Constant(0x55555555));
  X = _Orlshl(OpSize::i32Bit, X, X, 1);

  // The above sequence sets valid to 11 and empty to 00, so invert to finalize.
  static_assert(static_cast<uint8_t>(FPState::X87Tag::Valid) == 0b00);
  static_assert(static_cast<uint8_t>(FPState::X87Tag::Empty) == 0b11);
  return _Xor(OpSize::i32Bit, X, Constant(0xffff));
}

void OpDispatchBuilder::X87FNSTENV(OpcodeArgs) {


  // 14 bytes for 16bit
  // 2 Bytes : FCW
  // 2 Bytes : FSW
  // 2 bytes : FTW
  // 2 bytes : Instruction offset
  // 2 bytes : Instruction CS selector
  // 2 bytes : Data offset
  // 2 bytes : Data selector

  // 28 bytes for 32bit
  // 4 bytes : FCW
  // 4 bytes : FSW
  // 4 bytes : FTW
  // 4 bytes : Instruction pointer
  // 2 bytes : Instruction pointer selector
  // 2 bytes : Opcode
  // 4 bytes : data pointer offset
  // 4 bytes : data pointer selector

  // Before we store anything we need to sync our stack and cached condition flags.
  FlushX87FlagCache(false);
  _SyncStackToSlow();

  const auto Size = OpSizeFromSrc(Op);
  Ref Mem = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.LoadData = false});
  Mem = AppendSegmentOffset(Mem, Op->Flags);

  {
    auto FCW = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
    _StoreMemGPR(Size, Mem, FCW, Size);
  }

  { _StoreMemGPR(Size, ReconstructFSW_Helper(), Mem, Constant(IR::OpSizeToSize(Size) * 1), Size, MemOffsetType::SXTX, 1); }

  auto ZeroConst = Constant(0);

  {
    // FTW
    _StoreMemGPR(Size, GetX87FTW_Helper(), Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction Offset
    auto FIP = _LoadContextGPR(OpSize::i64Bit, offsetof(FEXCore::Core::CPUState, FIP));
    _StoreMemGPR(Size, FIP, Mem, Constant(IR::OpSizeToSize(Size) * 3), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction CS selector (+ Opcode)
    _StoreMemGPR(Size, ZeroConst, Mem, Constant(IR::OpSizeToSize(Size) * 4), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Data pointer offset
    _StoreMemGPR(Size, ZeroConst, Mem, Constant(IR::OpSizeToSize(Size) * 5), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Data pointer selector
    _StoreMemGPR(Size, ZeroConst, Mem, Constant(IR::OpSizeToSize(Size) * 6), Size, MemOffsetType::SXTX, 1);
  }
}

Ref OpDispatchBuilder::ReconstructX87StateFromFSW_Helper(Ref FSW) {
  static_assert(FEXCore::X86State::X87FLAG_C1_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 1);
  static_assert(FEXCore::X86State::X87FLAG_C2_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 2);
  static_assert(FEXCore::X86State::X87FLAG_TOP_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 3);
  static_assert((ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC) % 4) == 0);

  auto Top = _Bfe(OpSize::i32Bit, 3, 11, FSW);

  // Unpack C0/C1/C2 (FSW[10:8]) into bytes 0..2 and TOP into byte 3 in one 32-bit store.
  // Multiplying 3-bit B = (b2<<2)|(b1<<1)|b0 by 0x4081 (1 + 2^7 + 2^14) places b0 at bit 0,
  // b1 at bit 8, and b2 at bit 16 with zero carries between bytes.
  X87FlagCache.CachedMask &= static_cast<uint8_t>(~0b0111);
  X87FlagCache.DirtyMask &= static_cast<uint8_t>(~0b0111);
  X87FlagCache.ConstZeroMask &= static_cast<uint8_t>(~0b0111);
  X87FlagCache.Value[0] = nullptr;
  X87FlagCache.Value[1] = nullptr;
  X87FlagCache.Value[2] = nullptr;

  Ref C012 = _Bfe(OpSize::i32Bit, 3, 8, FSW);
  Ref Scattered = _And(OpSize::i32Bit, _Mul(OpSize::i32Bit, C012, Constant(0x4081U)), Constant(0x0101'0101U));
  Ref Packed = _Orlshl(OpSize::i32Bit, Scattered, Top, 24);
  _StoreContextGPR(OpSize::i32Bit, Packed, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC));

  auto C3 = _Bfe(OpSize::i32Bit, 1, 14, FSW);
  auto IE = _Bfe(OpSize::i32Bit, 1, 0, FSW);

  SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(C3);
  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(IE);
  return Top;
}

void OpDispatchBuilder::SetX87ControlWord(Ref NewFCW) {
  if (ReducedPrecisionMode) {
    // ignore the rounding precision, we're always 64-bit in F64.
    // extract rounding mode (bits [11:10]; bit 12 is x87 Infinity Control, not FTZ).
    Ref roundingMode = _Bfe(OpSize::i32Bit, 2, 10, NewFCW);
    _SetRoundingMode(roundingMode, false, roundingMode);
  }
  _StoreContextGPR(OpSize::i16Bit, NewFCW, offsetof(FEXCore::Core::CPUState, FCW));
}

void OpDispatchBuilder::X87LDENV(OpcodeArgs) {
  _StackForceSlow();

  const auto Size = OpSizeFromSrc(Op);
  Ref Mem = MakeSegmentAddress(Op, Op->Src[0]);

  // Load all words that this uses first, so that nothing has changed if a load faults.
  auto NewFCW = _LoadMemGPR(OpSize::i16Bit, Mem, OpSize::i16Bit);
  auto NewFSW = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size)), Size, MemOffsetType::SXTX, 1);
  auto NewFTW = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1);

  SetX87ControlWord(NewFCW);

  ReconstructX87StateFromFSW_Helper(NewFSW);
  SetX87FTW(NewFTW);
}

void OpDispatchBuilder::X87FNSAVE(OpcodeArgs) {
  LeaveBlockAtOnce();
  FlushX87FlagCache(false);
  Ref Top = _SyncStackToSlow();

  // 14 bytes for 16bit
  // 2 Bytes : FCW
  // 2 Bytes : FSW
  // 2 bytes : FTW
  // 2 bytes : Instruction offset
  // 2 bytes : Instruction CS selector
  // 2 bytes : Data offset
  // 2 bytes : Data selector

  // 28 bytes for 32bit
  // 4 bytes : FCW
  // 4 bytes : FSW
  // 4 bytes : FTW
  // 4 bytes : Instruction pointer
  // 2 bytes : instruction pointer selector
  // 2 bytes : Opcode
  // 4 bytes : data pointer offset
  // 4 bytes : data pointer selector
  const auto Size = OpSizeFromDst(Op);
  Ref Mem = MakeSegmentAddress(Op, Op->Dest);
  {
    auto FCW = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
    _StoreMemGPR(Size, Mem, FCW, Size);
  }

  { _StoreMemGPR(Size, ReconstructFSW_Helper(Top), Mem, Constant(IR::OpSizeToSize(Size) * 1), Size, MemOffsetType::SXTX, 1); }

  auto ZeroConst = Constant(0);

  {
    // FTW
    _StoreMemGPR(Size, GetX87FTW_Helper(), Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction Offset
    auto FIP = _LoadContextGPR(OpSize::i64Bit, offsetof(FEXCore::Core::CPUState, FIP));
    _StoreMemGPR(Size, FIP, Mem, Constant(IR::OpSizeToSize(Size) * 3), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction CS selector (+ Opcode)
    _StoreMemGPR(Size, ZeroConst, Mem, Constant(IR::OpSizeToSize(Size) * 4), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Data pointer offset
    _StoreMemGPR(Size, ZeroConst, Mem, Constant(IR::OpSizeToSize(Size) * 5), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Data pointer selector
    _StoreMemGPR(Size, ZeroConst, Mem, Constant(IR::OpSizeToSize(Size) * 6), Size, MemOffsetType::SXTX, 1);
  }

  auto SevenConst = Constant(7);
  const auto LoadSize = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  for (int i = 0; i < 7; ++i) {
    Ref data = _LoadContextFPRIndexed(Top, LoadSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
    if (ReducedPrecisionMode) {
      data = _F80CVTTo(data, OpSize::i64Bit);
    }
    _StoreMemFPR(OpSize::i128Bit, data, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * i)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Top = _And(OpSize::i32Bit, Add(OpSize::i32Bit, Top, 1), SevenConst);
  }

  // The final st(7) needs a bit of special handling here
  Ref data = _LoadContextFPRIndexed(Top, LoadSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
  if (ReducedPrecisionMode) {
    data = _F80CVTTo(data, OpSize::i64Bit);
  }
  // ST7 broken in to two parts
  // Lower 64bits [63:0]
  // upper 16 bits [79:64]
  _StoreMemFPR(OpSize::i64Bit, data, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (7 * 10)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  auto topBytes = _VDupElement(OpSize::i128Bit, OpSize::i16Bit, data, 4);
  _StoreMemFPR(OpSize::i16Bit, topBytes, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (7 * 10) + 8), OpSize::i8Bit, MemOffsetType::SXTX, 1);

  // reset to default
  FNINIT(Op);
}

void OpDispatchBuilder::X87FRSTOR(OpcodeArgs) {
  _StackForceSlow();
  const auto Size = OpSizeFromSrc(Op);
  Ref Mem = MakeSegmentAddress(Op, Op->Src[0]);

  auto NewFCW = _LoadMemGPR(OpSize::i16Bit, Mem, OpSize::i16Bit);
  SetX87ControlWord(NewFCW);

  auto NewFSW = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 1), Size, MemOffsetType::SXTX, 1);
  Ref Top = ReconstructX87StateFromFSW_Helper(NewFSW);
  {
    // FTW
    SetX87FTW(_LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1));
  }

  {
    // FIP
    auto FIP = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 3), Size, MemOffsetType::SXTX, 1);
    _StoreContextGPR(OpSize::i64Bit, FIP, offsetof(FEXCore::Core::CPUState, FIP));
  }

  auto SevenConst = Constant(7);
  auto low = Constant(~0ULL);
  auto high = Constant(0xFFFF);
  Ref Mask = _VLoadTwoGPRs(low, high);
  const auto StoreSize = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  for (int i = 0; i < 7; ++i) {
    Ref Reg = _LoadMemFPR(OpSize::i128Bit, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * i)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    // Mask off the top bits
    Reg = _VAnd(OpSize::i128Bit, Reg, Mask);
    if (ReducedPrecisionMode) {
      // Convert to double precision
      Reg = _F80CVT(OpSize::i64Bit, Reg);
    }
    _StoreContextFPRIndexed(Reg, Top, StoreSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));

    Top = _And(OpSize::i32Bit, Add(OpSize::i32Bit, Top, 1), SevenConst);
  }

  // The final st(7) needs a bit of special handling here
  // ST7 broken in to two parts
  // Lower 64bits [63:0]
  // upper 16 bits [79:64]
  Ref Reg = _LoadMemFPR(OpSize::i64Bit, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * 7)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  Ref RegHigh = _LoadMemFPR(OpSize::i16Bit, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * 7) + 8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  Reg = _VInsElement(OpSize::i128Bit, OpSize::i16Bit, 4, 0, Reg, RegHigh);
  if (ReducedPrecisionMode) {
    Reg = _F80CVT(OpSize::i64Bit, Reg); // Convert to double precision
  }
  _StoreContextFPRIndexed(Reg, Top, StoreSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
}

// Load / Store Control Word
void OpDispatchBuilder::X87FSTCW(OpcodeArgs) {
  auto FCW = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
  StoreResultGPR(Op, FCW);
}

void OpDispatchBuilder::X87FLDCW(OpcodeArgs) {
  // The virtual x87 stack can stay in registers: its values are already rounded, and the stack pass lowers every
  // operation in place, so each one reads the control word that is current at its position in the block.
  // Values that were popped aren't written back, here as anywhere else. A CPU keeps them in the empty register, where MMX instructions
  // can read them. Getting that right would take a store for each pop.
  Ref NewFCW = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
  SetX87ControlWord(NewFCW);
}

void OpDispatchBuilder::FXCH(OpcodeArgs) {
  uint8_t Offset = Op->OP & 7;
  // fxch st0, st0 is for us essentially a nop
  if (Offset != 0) {
    _F80StackXchange(Offset);
  }
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FYL2X(OpcodeArgs, bool IsFYL2XP1) {
  if (IsFYL2XP1) {
    _F80FYL2XP1Stack();
  } else {
    _F80FYL2XStack();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FCOMI(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::FCOMIFlags WhichFlags, bool PopTwice) {
  Ref arg {};
  Ref b {};

  Ref Res {};
  if (Op->Src[0].IsNone()) {
    // Implicit arg
    uint8_t Offset = Op->OP & 7;
    Res = _F80CmpStack(Offset);
  } else {
    if (Width == OpSize::i16Bit || Width == OpSize::i32Bit || Width == OpSize::i64Bit) {
      // Memory arg
      if (Integer) {
        arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
        b = _F80CVTToInt(arg, Width);
      } else {
        arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
        b = _F80CVTTo(arg, Width);
      }
    } else {
      FEX_UNREACHABLE;
    }
    Res = _F80CmpValue(b);
  }

  Ref HostFlag_Unordered = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_UNORDERED, Res);

  if (WhichFlags == FCOMIFlags::FLAGS_X87) {
    // EmitF80Cmp and OpHandlers<OP_F80CMP> already set LT and EQ on unordered,
    // so the extracted bits directly yield C0, C2, and C3.
    Ref HostFlag_CF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_LT, Res);
    Ref HostFlag_ZF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_EQ, Res);
    SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(HostFlag_CF);
    SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
    SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(HostFlag_Unordered);
    SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(HostFlag_ZF);
  } else {
    // Res packs bits: [0]=CF, [1]=ZF, [2]=0 (SF), [3]=Unordered (PF), [63:4]=0.
    // Inverting bit 0 matches the CFInverted ABI directly: [0]=!CF, [1]=ZF, [2]=0, [63]=0.
    static_assert(FCMP_FLAG_LT == 0);
    static_assert(FCMP_FLAG_EQ == 1);
    static_assert(FCMP_FLAG_UNORDERED == 3);
    HandleNZCVWrite();
    Ref Inv = _Xor(OpSize::i32Bit, Res, _InlineConstant(1));
    if (CTX->HostFeatures.SupportsFlagM) {
      _RmifNZCV(Inv, 63, 0b1111 /* NZCV */);
    } else {
      SetNZCV(_Lshl(OpSize::i32Bit, Inv, Constant(29)));
    }
    CFInverted = true;

    if (APFLG()) {
      SetAPFLGBits(HostFlag_Unordered, Constant(0));
    } else {
      // PF is stored inverted, so invert from the host flag.
      auto PF = _Xor(OpSize::i32Bit, HostFlag_Unordered, Constant(1));
      SetRFLAG<FEXCore::X86State::RFLAG_PF_RAW_LOC>(PF);
      SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(Constant(0));
    }
  }

  // Set Invalid Operation flag when unordered (NaN comparison)
  // The x87 exception flags are sticky. Preserve earlier result
  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(_Or(OpSize::i32Bit, GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC), HostFlag_Unordered));

  if (PopTwice) {
    _PopStackDestroy();
    _PopStackDestroy();
  } else if ((Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FTST(OpcodeArgs) {
  Ref Res = _F80StackTest(0);

  Ref HostFlag_CF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_LT, Res);
  Ref HostFlag_ZF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_EQ, Res);
  Ref HostFlag_Unordered = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_UNORDERED, Res);

  SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(HostFlag_CF);
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
  SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(HostFlag_Unordered);
  SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(HostFlag_ZF);

  // Set Invalid Operation flag when unordered (NaN comparison)
  // The x87 exception flags are sticky. Preserve earlier result
  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(_Or(OpSize::i32Bit, GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC), HostFlag_Unordered));
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87OpHelper(OpcodeArgs, FEXCore::IR::IROps IROp, bool ZeroC2) {
  if (IROp == OP_F80FPREMSTACK || IROp == OP_F80FPREM1STACK) {
    // FPREM/FPREM1 helpers write C0/C1/C3 directly to CpuState::flags.
    FlushX87FlagCache(true);
  }
  DeriveOp(Result, IROp, _F80SCALEStack());
  if (ZeroC2) {
    SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(Constant(0));
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87ModifySTP(OpcodeArgs, bool Inc) {
  if (Inc) {
    _IncStackTop();
  } else {
    _DecStackTop();
  }

  // C1 set to 0
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
  StoreX87FIP(Op);
}

// Operations dealing with loading and storing environment pieces

// Reconstruct as a constant the Status Word of the FPU.
// We only track stack top and each of the code conditions (C flags)
// Top is 3 bits at bit 11.
// C0 is 1 bit at bit 8.
// C1 is 1 bit at bit 9.
// C2 is 1 bit at bit 10.
// C3 is 1 bit at bit 14.
// Optionally we can pass a pre calculated value for Top, otherwise we calculate it
// during the function runtime.
Ref OpDispatchBuilder::ReconstructFSW_Helper(Ref T) {
  auto Top = T ? T : GetX87Top();
  const bool HasC0 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C0_LOC);
  const bool HasC1 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C1_LOC);
  const bool HasC2 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C2_LOC);
  const bool HasC3 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C3_LOC);

  // When all C0..C3 are known zero (e.g. after fninit), no subsequent OR chain exists,
  // so fold IE | (Top << 11) directly into one shifted OR.
  if (!HasC0 && !HasC1 && !HasC2 && !HasC3) {
    auto IE = GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC);
    return _Orlshl(OpSize::i64Bit, IE, Top, 11);
  }

  // Otherwise start from Top << 11 and merge IE at the end so the uncached IE load overlaps
  // with the C0..C3 shift-OR chain instead of serializing ahead of it.
  Ref FSW = _Lshl(OpSize::i64Bit, Top, Constant(11));

  // We must construct the FSW from our various bits (skipping C0..C3 known to be zero)
  if (HasC0) {
    auto C0 = GetRFLAG(FEXCore::X86State::X87FLAG_C0_LOC);
    FSW = _Orlshl(OpSize::i64Bit, FSW, C0, 8);
  }

  if (HasC1) {
    auto C1 = GetRFLAG(FEXCore::X86State::X87FLAG_C1_LOC);
    FSW = _Orlshl(OpSize::i64Bit, FSW, C1, 9);
  }

  if (HasC2) {
    auto C2 = GetRFLAG(FEXCore::X86State::X87FLAG_C2_LOC);
    FSW = _Orlshl(OpSize::i64Bit, FSW, C2, 10);
  }

  if (HasC3) {
    auto C3 = GetRFLAG(FEXCore::X86State::X87FLAG_C3_LOC);
    FSW = _Orlshl(OpSize::i64Bit, FSW, C3, 14);
  }

  auto IE = GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC);
  FSW = _Or(OpSize::i64Bit, FSW, IE);

  return FSW;
}

// Store Status Word
// There's no load Status Word instruction but you can load it through frstor
// or fldenv.
void OpDispatchBuilder::X87FNSTSW(OpcodeArgs, bool DestRAX) {
  if (DestRAX) {
    Ref TopValue = _ReadStackTop();
    Ref StatusWord = ReconstructFSW_Helper(TopValue);
    StoreGPRRegister(X86State::REG_RAX, StatusWord, OpSize::i16Bit);
  } else {
    // Memory-destination fnstsw can fault on an SMC-protected page and trigger
    // LeaveBlock (especially when another store follows in the same block), so
    // materialize dirty x87 condition flags and the virtual stack before storing.
    FlushX87FlagCache(false);
    Ref TopValue = _SyncStackToSlow();
    Ref StatusWord = ReconstructFSW_Helper(TopValue);
    StoreResultGPR(Op, StatusWord);
  }
}

void OpDispatchBuilder::FNCLEX(OpcodeArgs) {
  // Clear the exception flag bit
  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(_Constant(0));
}

void OpDispatchBuilder::FNINIT(OpcodeArgs) {
  _SyncStackToSlow(); // Invalidate x87 register caches

  auto Zero = Constant(0);

  if (ReducedPrecisionMode) {
    _SetRoundingMode(Zero, false, Zero);
  }

  // Init FCW to 0x037F
  auto NewFCW = Constant(0x037F);
  _StoreContextGPR(OpSize::i16Bit, NewFCW, offsetof(FEXCore::Core::CPUState, FCW));

  static_assert(FEXCore::X86State::X87FLAG_C1_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 1);
  static_assert(FEXCore::X86State::X87FLAG_C2_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 2);
  static_assert(FEXCore::X86State::X87FLAG_TOP_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 3);
  static_assert(FEXCore::X86State::X87FLAG_C3_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 6);
  static_assert(FEXCore::X86State::X87FLAG_B_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 7);
  static_assert((ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC) % 8) == 0);

  // Clear C0, C1, C2, TOP, C3, and B in one aligned 64-bit zero store, and keep
  // C0..C3 cached as clean constant zeros for any subsequent same-block reads.
  _StoreContextGPR(OpSize::i64Bit, Zero, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC));
  X87FlagCache.CachedMask = 0x0F;
  X87FlagCache.DirtyMask = 0;
  X87FlagCache.ConstZeroMask = 0x0F;
  X87FlagCache.Value.fill(Zero);

  // Tags all get marked as invalid
  _StoreContextGPR(OpSize::i8Bit, Zero, offsetof(FEXCore::Core::CPUState, AbridgedFTW));

  // Reinits the simulated stack
  _InitStack();

  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(Zero);

  // fninit resets the FIP.
  _StoreContextGPR(OpSize::i64Bit, _Constant(0), offsetof(FEXCore::Core::CPUState, FIP));
}

void OpDispatchBuilder::X87FFREE(OpcodeArgs) {
  _InvalidateStack(Op->OP & 7);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87EMMS(OpcodeArgs) {
  // Tags all get set to 0b11
  _InvalidateStack(0xff);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FCMOV(OpcodeArgs) {
  const uint8_t SrcOffset = Op->OP & 7;
  if (SrcOffset == 0) {
    // fcmovcc st0, st0 never modifies st0, TOP, tags, or condition flags.
    StoreX87FIP(Op);
    return;
  }

  uint16_t Opcode = Op->OP & 0b1111'1111'1000;
  uint8_t CC = 0;

  switch (Opcode) {
  case 0x3'C0:
    CC = 0x3; // JNC
    break;
  case 0x2'C0:
    CC = 0x2; // JC
    break;
  case 0x2'C8:
    CC = 0x4; // JE
    break;
  case 0x3'C8:
    CC = 0x5; // JNE
    break;
  case 0x2'D0:
    CC = 0x6; // JNA
    break;
  case 0x3'D0:
    CC = 0x7; // JA
    break;
  case 0x2'D8:
    CC = 0xA; // JP
    break;
  case 0x3'D8:
    CC = 0xB; // JNP
    break;
  default: LOGMAN_MSG_A_FMT("Unhandled FCMOV op: 0x{:x}", Opcode); break;
  }

  // Only JP/JNP inspect PF; the other FCMOV conditions only read CF/ZF.
  CalculateDeferredFlags(CC != 0xA && CC != 0xB);

  Ref VecCond = _VDupFromGPR(OpSize::i128Bit, OpSize::i64Bit, SelectCC0All1(CC));
  _F80VBSLStack(OpSize::i128Bit, VecCond, SrcOffset, 0);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FXAM(OpcodeArgs) {
  auto a = _ReadStackValue(0);
  Ref Value = ReducedPrecisionMode ? _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, a, 0) : _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, a, 1);

  // Extract the sign bit, which goes in C1
  Ref Result = ReducedPrecisionMode ? _Bfe(OpSize::i64Bit, 1, 63, Value) : _Bfe(OpSize::i64Bit, 1, 15, Value);
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Result);

  // Set C3, C2, C0 directly from the SDM FXAM class table:
  // +----------------------+----+----+----+
  // | Class                | C3 | C2 | C0 |
  // +----------------------+----+----+----+
  // | Unsupported          | 0  | 0  | 0  |
  // | NaN                  | 0  | 0  | 1  |
  // | Normal finite number | 0  | 1  | 0  |
  // | Infinity             | 0  | 1  | 1  |
  // | Zero                 | 1  | 0  | 0  |
  // | Empty                | 1  | 0  | 1  |
  // | Denormal number      | 1  | 1  | 0  |
  // +----------------------+----+----+----+
  Ref C0NoEmpty {};
  Ref C2IfValid {};
  Ref C3NoEmpty {};

  if (ReducedPrecisionMode) {
    // 64-bit floats cannot represent x87 denormals or unsupported encodings.
    // With NoSignBit = Value[62:0] (non-negative in signed 64-bit) and ExpMask = 0x7FF0_0000_0000_0000:
    //   Zero:   NoSignBit == 0              -> C3=1, C2=0, C0=0
    //   Normal: 0 < NoSignBit < ExpMask     -> C3=0, C2=1, C0=0
    //   Inf:    NoSignBit == ExpMask        -> C3=0, C2=1, C0=1
    //   NaN:    NoSignBit > ExpMask         -> C3=0, C2=0, C0=1
    SaveNZCV();
    constexpr uint64_t ExponentMask = 0x7FF0'0000'0000'0000ULL;
    Ref NoSignBit = _Bfe(OpSize::i64Bit, 63, 0, Value);
    _SubNZCV(OpSize::i64Bit, NoSignBit, Constant(ExponentMask));
    C0NoEmpty = _NZCVSelect01(CondClass::UGE);
    // If NoSignBit <= ExpMask, compare against 0; otherwise (NaN) force N=1,Z=0,V=0 so EQ=0 and SGT=0.
    _CondSubNZCV(OpSize::i64Bit, NoSignBit, _InlineConstant(0), CondClass::ULE, 0x8 /* Nzcv */);
    C3NoEmpty = _NZCVSelect01(CondClass::EQ);
    C2IfValid = _NZCVSelect01(CondClass::SGT);
  } else {
    // 80-bit extended precision:
    //   Zero | Denormal       <=> Exp == 0
    //   Inf  | NaN            <=> Exp == 0x7FFF && Mantissa >= (1ULL << 63)
    //   NaN                   <=> Exp == 0x7FFF && Mantissa >  (1ULL << 63)
    //   Inf | Denorm | Normal <=> (Exp == 0 && Mantissa != 0) || (JBit && !NaN)
    SaveNZCV();
    Ref Mantissa = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, a, 0);
    Ref JBit = _Bfe(OpSize::i64Bit, 1, 63, Mantissa);
    // Shifting Value[14:0] into bits [31:17] drops the sign bit and lets Exp == 0x7FFF
    // be tested with a single shifted-immediate CMN (+0x20000 wraps to 0 iff Exp == 0x7FFF).
    Ref ShiftedExp = _Lshl(OpSize::i32Bit, Value, Constant(17));

    _SubNZCV(OpSize::i32Bit, ShiftedExp, _InlineConstant(0));
    C3NoEmpty = _NZCVSelect01(CondClass::EQ);
    // If Exp == 0, compare Mantissa with 0; else force Z=1 so C2PreNaN selects JBit.
    // When Exp == 0 && Mantissa == 0, JBit is 0 so EQ selects 0; when Mantissa != 0, NEQ yields 0 + 1 = 1.
    _CondSubNZCV(OpSize::i64Bit, Mantissa, _InlineConstant(0), CondClass::EQ, 0x4 /* nZcv */);
    Ref C2PreNaN = _NZCVSelectIncrement(OpSize::i64Bit, CondClass::EQ, JBit, _InlineConstant(0));

    _AddNZCV(OpSize::i32Bit, ShiftedExp, Constant(0x20000));
    // If Exp == 0x7FFF, compare Mantissa with (1ULL << 63); else force NZCV=0 (C=0,Z=0 -> UGE=0, ULE=1).
    _CondSubNZCV(OpSize::i64Bit, Mantissa, Constant(1ULL << 63), CondClass::EQ, 0x0 /* nzcv */);
    C0NoEmpty = _NZCVSelect01(CondClass::UGE);
    C2IfValid = _NZCVSelect(OpSize::i64Bit, CondClass::ULE, C2PreNaN, _InlineConstant(0));
  }

  // Defer reading the stack valid tag until after the flag comparisons above so
  // NotEmpty does not stay live across peak GPR pressure.
  Ref NotEmpty = _StackValidTag(0);
  _TestNZ(OpSize::i32Bit, NotEmpty, _InlineConstant(1));
  Ref C0 = _NZCVSelectIncrement(OpSize::i64Bit, CondClass::NEQ, C0NoEmpty, _InlineConstant(0));
  Ref C2 = _NZCVSelect(OpSize::i64Bit, CondClass::NEQ, C2IfValid, _InlineConstant(0));
  Ref C3 = _NZCVSelectIncrement(OpSize::i64Bit, CondClass::NEQ, C3NoEmpty, _InlineConstant(0));

  SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(C0);
  SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(C2);
  SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(C3);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FXTRACT(OpcodeArgs) {
  auto Top = _ReadStackValue(0);

  _PopStackDestroy();
  auto Exp = _F80XTRACT_EXP(Top);
  auto Sig = _F80XTRACT_SIG(Top);
  _PushStack(Exp, Invalid(), OpSize::iInvalid);
  _PushStack(Sig, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87NOP(OpcodeArgs) {
  StoreX87FIP(Op);
}

} // namespace FEXCore::IR
