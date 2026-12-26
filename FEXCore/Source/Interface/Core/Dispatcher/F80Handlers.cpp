// SPDX-License-Identifier: MIT
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Core/CoreState.h>

// Integer-only versions of the common 80-bit x87 operations.
//
// They have the calling convention of the fallback ABI handlers: sources in VTMP1 and VTMP2, result in VTMP1 or TMP1, and no other
// register changes except TMP1-TMP4. NZCV holds guest flags.
//
// A handler only finishes an operation when the result is certain to match softfloat (and hardware) with no exception flag that FEX
// reports: every operand is a normal number or zero, the exponent of the result can't leave the normal range, and the rounding mode is
// one of the supported ones. Everything else (infinities, NaNs, denormals, unnormals, huge exponents, directed rounding) goes to softfloat
// with the sources untouched.

namespace FEXCore::CPU {
namespace {
  constexpr auto i32 = ARMEmitter::Size::i32Bit;
  constexpr auto i64 = ARMEmitter::Size::i64Bit;
  constexpr auto LSL = ARMEmitter::ShiftType::LSL;
  constexpr auto LSR = ARMEmitter::ShiftType::LSR;
  constexpr uint64_t IntegerBit = 1ULL << 63;

  // Stack frame of handlers that need more than the four temporaries: link register, one register, NZCV.
  constexpr int32_t FrameSize = 32;
  constexpr int32_t NZCVSlot = 16;

  // x87 control word: precision control in bits 8-9, rounding control in bits 10-11.
  constexpr uint64_t FCW_PC_RC_MASK = 0xF00;
  constexpr uint64_t FCW_RC_MASK = 0xC00;
  constexpr uint64_t FCW_PC_EXTENDED = 0x300;
  constexpr uint64_t FCW_PC_DOUBLE = 0x200;
} // namespace

void Dispatcher::EmitF80Fallback(FEXCore::Core::FallbackHandlerIndex Index, FallbackABI ABI) {
  ldr(TMP4, FALLBACK_HANDLER_OFFSET(Index, Func));
  const auto Distance = static_cast<int64_t>(ABIPointers[ABI]) - static_cast<int64_t>(GetCursorAddress<uint64_t>());
  b(static_cast<uint32_t>(Distance >> 2));
}

void Dispatcher::EmitF80RangeCheck(ARMEmitter::Register SignExp, ARMEmitter::Register Tmp, ARMEmitter::BiDirectionalLabel* Slow) {
  // Exponents in [0x2000, 0x6000) are the ones where bits 13 and 14 differ. This includes all numbers that fit in a double, and leaves
  // enough space for one operation not to reach either end of the exponent range, except for a product at the top.
  eor(i32, Tmp, SignExp, SignExp, LSL, 1);
  (void)tbz(Tmp, 14, Slow);
}

void Dispatcher::EmitF80RoundNearest(ARMEmitter::Register Hi, ARMEmitter::Register Lo, ARMEmitter::Register Tmp) {
  // Rounds Hi:Lo to Hi without NZCV. Lo is above one half, or exactly one half with an odd Hi, only if (Lo | (Hi & 1)) > 2^63.
  and_(i64, Tmp, Hi, 1);
  orr(i64, Lo, Lo, Tmp);
  sub(i64, Lo, Lo, Lo, LSR, 63);
  add(i64, Hi, Hi, Lo, LSR, 63);
}

void Dispatcher::EmitF80RoundNearest(ARMEmitter::Register Hi, ARMEmitter::Register Lo, ARMEmitter::Register Tmp, uint32_t DropBits) {
  // Precision control: rounds to 64 - DropBits bits. The bits below go to Lo, where only their being non-zero matters.
  and_(i64, Tmp, Lo, (1ULL << DropBits) - 1);
  orr(i64, Lo, Tmp, Lo, LSR, DropBits);
  orr(i64, Lo, Lo, Hi, LSL, 64 - DropBits);
  lsr(i64, Hi, Hi, DropBits);
  EmitF80RoundNearest(Hi, Lo, Tmp);
  lsl(i64, Hi, Hi, DropBits);
}

uint64_t Dispatcher::EmitF80Mul() {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];

  ARMEmitter::ForwardLabel NotNormal, NotNormalA, ZeroANormalB, OtherPrecision, SinglePrecision, Carry;
  ARMEmitter::BiDirectionalLabel Slow, Zero, Rounded, Pack;

  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -FrameSize);
  ldrh(Tmp5, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  fmov(i64, TMP2, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  and_(i32, Tmp5, Tmp5, FCW_PC_RC_MASK);
  eor(i32, Tmp5, Tmp5, FCW_PC_EXTENDED);

  and_(i64, LR, TMP1, TMP2);
  (void)tbz(LR, 63, &NotNormal);
  EmitF80RangeCheck(TMP3, LR, &Slow);
  EmitF80RangeCheck(TMP4, LR, &Slow);

  // TMP3: exponent of the result in the low half, sign in bit 31.
  eor(i32, LR, TMP3, TMP4);
  and_(i32, LR, LR, 0x8000);
  ubfx(i32, TMP3, TMP3, 0, 15);
  ubfx(i32, TMP4, TMP4, 0, 15);
  add(i32, TMP3, TMP3, TMP4);
  sub(i32, TMP3, TMP3, 0x3000);
  sub(i32, TMP3, TMP3, 0xFFE);
  orr(i32, TMP3, TMP3, LR, LSL, 16);

  // TMP4:TMP1 is the product, which has at most one leading zero.
  umulh(TMP4, TMP1, TMP2);
  mul(i64, TMP1, TMP1, TMP2);
  clz(i64, TMP2, TMP4);
  sub(i32, TMP3, TMP3, TMP2);
  lslv(i64, TMP4, TMP4, TMP2);
  and_(i64, LR, TMP2, TMP1, LSR, 63);
  orr(i64, TMP4, TMP4, LR);
  lslv(i64, TMP1, TMP1, TMP2);

  (void)cbnz(i32, Tmp5, &OtherPrecision);
  EmitF80RoundNearest(TMP4, TMP1, LR);
  (void)Bind(&Rounded);
  (void)cbz(i64, TMP4, &Carry);

  (void)Bind(&Pack);
  // The exponent is in [1, 0x8000] here. 0x7FFF and above is an overflow.
  add(i32, TMP2, TMP3, 1);
  (void)tbnz(TMP2, 15, &Slow);
  orr(i32, TMP3, TMP3, TMP3, LSR, 16);
  fmov(i64, VTMP1.D(), TMP4);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  // Rounding carried out of the significand.
  (void)Bind(&Carry);
  LoadConstant(i64, TMP4, IntegerBit);
  add(i32, TMP3, TMP3, 1);
  (void)b(&Pack);

  (void)Bind(&OtherPrecision);
  eor(i32, Tmp5, Tmp5, FCW_PC_EXTENDED ^ FCW_PC_DOUBLE);
  (void)cbnz(i32, Tmp5, &SinglePrecision);
  EmitF80RoundNearest(TMP4, TMP1, LR, 11);
  (void)b(&Rounded);

  (void)Bind(&SinglePrecision);
  eor(i32, Tmp5, Tmp5, FCW_PC_DOUBLE);
  (void)cbnz(i32, Tmp5, &Slow);
  EmitF80RoundNearest(TMP4, TMP1, LR, 40);
  (void)b(&Rounded);

  // Zero times zero or a normal number.
  (void)Bind(&NotNormal);
  (void)cbnz(i64, TMP1, &NotNormalA);
  ubfx(i32, LR, TMP3, 0, 15);
  (void)cbnz(i32, LR, &Slow);
  (void)tbnz(TMP2, 63, &ZeroANormalB);
  ubfx(i32, LR, TMP4, 0, 15);
  orr(i64, LR, LR, TMP2);
  (void)cbnz(i64, LR, &Slow);
  (void)b(&Zero);

  (void)Bind(&ZeroANormalB);
  EmitF80RangeCheck(TMP4, LR, &Slow);
  (void)b(&Zero);

  (void)Bind(&NotNormalA);
  ubfx(i32, LR, TMP4, 0, 15);
  orr(i64, LR, LR, TMP2);
  (void)cbnz(i64, LR, &Slow);
  (void)tbz(TMP1, 63, &Slow);
  EmitF80RangeCheck(TMP3, LR, &Slow);

  (void)Bind(&Zero);
  eor(i32, TMP3, TMP3, TMP4);
  and_(i32, TMP3, TMP3, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  (void)Bind(&Slow);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  EmitF80Fallback(Core::OPINDEX_F80MUL, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80Div() {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];

  ARMEmitter::ForwardLabel NotNormal, OtherPrecision, SinglePrecision, Carry;
  ARMEmitter::BiDirectionalLabel Slow, Rounded, Pack;

  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -FrameSize);
  ldrh(Tmp5, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  fmov(i64, TMP2, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  // The sources get lost before the result is rounded, so the rounding mode has to be a supported one here already. Precision control 1 is
  // invalid.
  and_(i32, LR, Tmp5, FCW_RC_MASK);
  (void)cbnz(i32, LR, &Slow);
  eor(i32, Tmp5, Tmp5, 0x100);
  and_(i32, LR, Tmp5, 0x300);
  (void)cbz(i32, LR, &Slow);

  EmitF80RangeCheck(TMP4, LR, &Slow);
  (void)tbz(TMP2, 63, &Slow);
  (void)tbz(TMP1, 63, &NotNormal);
  EmitF80RangeCheck(TMP3, LR, &Slow);

  // TMP3: exponent of the result in the low half, sign in bit 31.
  eor(i32, LR, TMP3, TMP4);
  and_(i32, LR, LR, 0x8000);
  ubfx(i32, TMP3, TMP3, 0, 15);
  ubfx(i32, TMP4, TMP4, 0, 15);
  sub(i32, TMP3, TMP3, TMP4);
  add(i32, TMP3, TMP3, 0x3000);
  add(i32, TMP3, TMP3, 0xFFF);
  EmitF80RangeCheck(TMP3, TMP4, &Slow);
  orr(i32, TMP3, TMP3, LR, LSL, 16);

  mrs(LR, ARMEmitter::SystemRegister::NZCV);
  str(LR.W(), ARMEmitter::Reg::rsp, NZCVSlot);

  // TMP4:TMP1 becomes the dividend: A * 2^63 for A >= B and A * 2^64 for A < B. The quotient is then in [2^63, 2^64).
  cmp(i64, TMP1, TMP2);
  cset(i32, LR, ARMEmitter::Condition::CC_HS);
  add(i32, TMP3, TMP3, LR);
  sub(i32, TMP3, TMP3, 1);
  lsrv(i64, TMP4, TMP1, LR);
  lsl(i64, TMP1, TMP1, 63);
  csel(i64, TMP1, ARMEmitter::Reg::zr, TMP1, ARMEmitter::Condition::CC_LO);
  // The sources aren't necessary anymore.
  fmov(i32, VTMP1.S(), TMP3);

  // Tmp5: 2^96 / B from a division by the high half of B, rounded up. It is below the exact value by less than 2^-30 of it.
  // The dividend is 2^64 - 8. The product with B plus 4 below then stays under 2^96.
  lsr(i64, LR, TMP2, 32);
  add(i64, LR, LR, 1);
  LoadConstant(i64, Tmp5, ~7ULL);
  udiv(i64, Tmp5, Tmp5, LR);
  // One Newton step gives 2^127 / B, below the exact value by less than 2^-59 of it. LR becomes the relative error times 2^94, rounded
  // down. It is 2^94 minus a product just below that, and 2^94 is zero in 64 bits.
  lsr(i64, LR, TMP2, 2);
  add(i64, LR, LR, 1);
  mneg(i64, LR, LR, Tmp5);
  lsl(i64, Tmp5, Tmp5, 31);
  umulh(LR.X(), LR.X(), Tmp5.X());
  add(i64, Tmp5, Tmp5, LR, LSR, 30);

  // LR: quotient, at most 31 too small. TMP4:TMP1: remainder, at most 32 * B.
  umulh(LR.X(), Tmp5.X(), TMP4);
  lsl(i64, LR, LR, 1);
  mul(i64, TMP3, LR, TMP2);
  subs(i64, TMP1, TMP1, TMP3);
  umulh(TMP3, LR.X(), TMP2);
  sbc(i64, TMP4, TMP4, TMP3);

  // The same with the remainder. The quotient is then at most one too small.
  extr(i64, TMP3, TMP4, TMP1, 5);
  umulh(TMP3, TMP3, Tmp5.X());
  lsr(i64, TMP3, TMP3, 58);
  add(i64, LR, LR, TMP3);
  mul(i64, Tmp5, TMP3, TMP2);
  umulh(TMP3, TMP3, TMP2);
  subs(i64, TMP1, TMP1, Tmp5);
  sbc(i64, TMP4, TMP4, TMP3);
  subs(i64, TMP3, TMP1, TMP2);
  sbcs(i64, ARMEmitter::Reg::zr, TMP4, ARMEmitter::Reg::zr);
  csel(i64, TMP1, TMP3, TMP1, ARMEmitter::Condition::CC_HS);
  adc(i64, LR, LR, ARMEmitter::Reg::zr);

  // LR is the exact truncated quotient and TMP1 the remainder.
  ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  and_(i32, TMP3, TMP3, FCW_PC_RC_MASK);
  eor(i32, TMP3, TMP3, FCW_PC_EXTENDED);
  (void)cbnz(i32, TMP3, &OtherPrecision);
  // No tie is possible here, it would need a dividend of 65 bits. For the same reason the result stays below 2^64.
  sub(i64, TMP2, TMP2, TMP1);
  cmp(i64, TMP1, TMP2);
  cinc(i64, LR, LR, ARMEmitter::Condition::CC_HI);

  (void)Bind(&Pack);
  fmov(i32, TMP3, VTMP1.S());
  ldr(TMP4.W(), ARMEmitter::Reg::rsp, NZCVSlot);
  orr(i32, TMP3, TMP3, TMP3, LSR, 16);
  fmov(i64, VTMP1.D(), LR);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  msr(ARMEmitter::SystemRegister::NZCV, TMP4);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  (void)Bind(&OtherPrecision);
  // A remainder that isn't zero only has to make the result inexact.
  eor(i32, TMP3, TMP3, FCW_PC_EXTENDED ^ FCW_PC_DOUBLE);
  (void)cbnz(i32, TMP3, &SinglePrecision);
  EmitF80RoundNearest(LR, TMP1, TMP3, 11);
  (void)Bind(&Rounded);
  (void)cbz(i64, LR, &Carry);
  (void)b(&Pack);

  (void)Bind(&SinglePrecision);
  EmitF80RoundNearest(LR, TMP1, TMP3, 40);
  (void)b(&Rounded);

  // Rounding carried out of the significand.
  (void)Bind(&Carry);
  fmov(i32, TMP3, VTMP1.S());
  add(i32, TMP3, TMP3, 1);
  fmov(i32, VTMP1.S(), TMP3);
  LoadConstant(i64, LR, IntegerBit);
  (void)b(&Pack);

  // Zero divided by a normal number.
  (void)Bind(&NotNormal);
  ubfx(i32, LR, TMP3, 0, 15);
  orr(i64, LR, LR, TMP1);
  (void)cbnz(i64, LR, &Slow);
  eor(i32, TMP3, TMP3, TMP4);
  and_(i32, TMP3, TMP3, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  (void)Bind(&Slow);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  EmitF80Fallback(Core::OPINDEX_F80DIV, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80AddSub(bool Subtract) {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];

  ARMEmitter::ForwardLabel NotNormal, NotNormalA, OtherPrecision, SinglePrecision, Carry, NoHighBits, SlowRestoreFlags;
  ARMEmitter::BiDirectionalLabel Slow, CheckRange, Rounded, Pack;

  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -FrameSize);
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  fmov(i64, TMP2, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  if (Subtract) {
    eor(i32, TMP4, TMP4, 0x8000);
  }

  and_(i64, LR, TMP1, TMP2);
  (void)tbz(LR, 63, &NotNormal);
  (void)Bind(&CheckRange);
  EmitF80RangeCheck(TMP3, LR, &Slow);
  EmitF80RangeCheck(TMP4, LR, &Slow);

  // NZCV holds guest flags.
  mrs(LR, ARMEmitter::SystemRegister::NZCV);
  str(LR.W(), ARMEmitter::Reg::rsp, NZCVSlot);

  // Order the sources by magnitude. The shift removes the signs.
  lsl(i32, LR, TMP3, 17);
  lsl(i32, Tmp5, TMP4, 17);
  cmp(i64, TMP1, TMP2);
  sbcs(i32, ARMEmitter::Reg::zr, LR, Tmp5);
  sub(i32, LR, LR, Tmp5);
  csel(i32, Tmp5, TMP3, TMP4, ARMEmitter::Condition::CC_HS);
  eor(i32, TMP4, TMP3, TMP4);
  csel(i64, TMP3, TMP1, TMP2, ARMEmitter::Condition::CC_HS);
  csel(i64, TMP2, TMP2, TMP1, ARMEmitter::Condition::CC_HS);
  cneg(i32, LR, LR, ARMEmitter::Condition::CC_LO);
  lsr(i32, LR, LR, 17);
  sbfx(i64, TMP4, TMP4, 15, 1);
  lsr(i32, TMP1, LR, 6);
  (void)cbnz(i32, TMP1, &SlowRestoreFlags);

  // TMP3: significand of the larger one, TMP2: of the smaller one, Tmp5: sign and exponent of the larger one, LR: exponent difference below 64,
  // TMP4: all ones if the signs differ.
  // Both significands go one bit to the right in 128 bits. The sum then can't overflow and no bit is lost.
  lsr(i64, TMP1, TMP2, 1);
  lsrv(i64, TMP1, TMP1, LR);
  mvn(i32, LR, LR);
  lslv(i64, TMP2, TMP2, LR);
  eor(i64, TMP1, TMP1, TMP4);
  eor(i64, TMP2, TMP2, TMP4);
  lsl(i64, LR, TMP3, 63);
  lsr(i64, TMP3, TMP3, 1);
  cmn(i64, TMP4, 1); // Carry if the signs differ, to finish the negation.
  adcs(i64, TMP2, TMP2, LR);
  adc(i64, TMP1, TMP1, TMP3);

  // TMP1:TMP2 is the exact result. Normalize it.
  (void)cbz(i64, TMP1, &NoHighBits);
  clz(i64, TMP3, TMP1);
  mvn(i32, TMP4, TMP3);
  lsr(i64, LR, TMP2, 1);
  lsrv(i64, LR, LR, TMP4);
  lslv(i64, TMP1, TMP1, TMP3);
  orr(i64, TMP1, TMP1, LR);
  lslv(i64, TMP2, TMP2, TMP3);
  sub(i32, Tmp5, Tmp5, TMP3);
  add(i32, Tmp5, Tmp5, 1);

  ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  and_(i32, TMP3, TMP3, FCW_PC_RC_MASK);
  eor(i32, TMP3, TMP3, FCW_PC_EXTENDED);
  (void)cbnz(i32, TMP3, &OtherPrecision);
  EmitF80RoundNearest(TMP1, TMP2, LR);
  (void)Bind(&Rounded);
  (void)cbz(i64, TMP1, &Carry);

  (void)Bind(&Pack);
  ldr(LR.W(), ARMEmitter::Reg::rsp, NZCVSlot);
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, Tmp5);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  // Rounding carried out of the significand.
  (void)Bind(&Carry);
  LoadConstant(i64, TMP1, IntegerBit);
  add(i32, Tmp5, Tmp5, 1);
  (void)b(&Pack);

  (void)Bind(&OtherPrecision);
  eor(i32, TMP3, TMP3, FCW_PC_EXTENDED ^ FCW_PC_DOUBLE);
  (void)cbnz(i32, TMP3, &SinglePrecision);
  EmitF80RoundNearest(TMP1, TMP2, LR, 11);
  (void)b(&Rounded);

  (void)Bind(&SinglePrecision);
  eor(i32, TMP3, TMP3, FCW_PC_DOUBLE);
  (void)cbnz(i32, TMP3, &SlowRestoreFlags);
  EmitF80RoundNearest(TMP1, TMP2, LR, 40);
  (void)b(&Rounded);

  // An exact zero is positive when rounding to nearest.
  (void)Bind(&NoHighBits);
  (void)cbnz(i64, TMP2, &SlowRestoreFlags);
  ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  and_(i32, TMP3, TMP3, FCW_RC_MASK);
  (void)cbnz(i32, TMP3, &SlowRestoreFlags);
  ldr(LR.W(), ARMEmitter::Reg::rsp, NZCVSlot);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  // One zero: give it the sign and exponent of the other source, which has a non-zero significand and so is the larger one.
  (void)Bind(&NotNormal);
  (void)cbnz(i64, TMP1, &NotNormalA);
  ubfx(i32, LR, TMP3, 0, 15);
  (void)cbnz(i32, LR, &Slow);
  (void)tbz(TMP2, 63, &Slow);
  mov(i32, TMP3, TMP4);
  (void)b(&CheckRange);

  (void)Bind(&NotNormalA);
  ubfx(i32, LR, TMP4, 0, 15);
  orr(i64, LR, LR, TMP2);
  (void)cbnz(i64, LR, &Slow);
  mov(i32, TMP4, TMP3);
  (void)tbnz(TMP1, 63, &CheckRange);
  (void)b(&Slow);

  (void)Bind(&SlowRestoreFlags);
  ldr(LR.W(), ARMEmitter::Reg::rsp, NZCVSlot);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  (void)Bind(&Slow);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  EmitF80Fallback(Subtract ? Core::OPINDEX_F80SUB : Core::OPINDEX_F80ADD, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80Cmp() {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];

  ARMEmitter::ForwardLabel NotNormal, NotNormalA;
  ARMEmitter::BiDirectionalLabel Slow, CheckRangeB, Compare;

  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -FrameSize);
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  fmov(i64, TMP2, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);

  and_(i64, LR, TMP1, TMP2);
  (void)tbz(LR, 63, &NotNormal);
  EmitF80RangeCheck(TMP3, LR, &Slow);
  (void)Bind(&CheckRangeB);
  EmitF80RangeCheck(TMP4, LR, &Slow);

  (void)Bind(&Compare);
  mrs(Tmp5, ARMEmitter::SystemRegister::NZCV);
  // Inverting exponent and significand of negative numbers gives 128-bit signed integers in the same order.
  const auto MakeOrdered = [&](ARMEmitter::Register Significand, ARMEmitter::Register SignExp) {
    sbfx(i64, LR, SignExp, 15, 1);
    eor(i64, Significand, Significand, LR);
    sxth(i64, SignExp, SignExp);
    eor(i64, SignExp, SignExp, LR, LSR, 49);
  };
  MakeOrdered(TMP1, TMP3);
  MakeOrdered(TMP2, TMP4);
  cmp(i64, TMP1, TMP2);
  sbcs(i64, ARMEmitter::Reg::zr, TMP3, TMP4);
  cset(i32, LR, ARMEmitter::Condition::CC_LT);
  cmp(i64, TMP1, TMP2);
  ccmp(i64, TMP3, TMP4, ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_EQ);
  cset(i32, TMP1, ARMEmitter::Condition::CC_EQ);
  static_assert(IR::FCMP_FLAG_LT == 0);
  orr(i32, TMP1, LR, TMP1, LSL, IR::FCMP_FLAG_EQ);
  msr(ARMEmitter::SystemRegister::NZCV, Tmp5);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  // A zero has the right order against normal numbers. Two zeroes are equal whatever their signs.
  (void)Bind(&NotNormal);
  (void)cbnz(i64, TMP1, &NotNormalA);
  ubfx(i32, LR, TMP3, 0, 15);
  (void)cbnz(i32, LR, &Slow);
  (void)tbnz(TMP2, 63, &CheckRangeB);
  ubfx(i32, LR, TMP4, 0, 15);
  orr(i64, LR, LR, TMP2);
  (void)cbnz(i64, LR, &Slow);
  LoadConstant(i64, TMP1, 1 << IR::FCMP_FLAG_EQ);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  (void)Bind(&NotNormalA);
  ubfx(i32, LR, TMP4, 0, 15);
  orr(i64, LR, LR, TMP2);
  (void)cbnz(i64, LR, &Slow);
  (void)tbz(TMP1, 63, &Slow);
  EmitF80RangeCheck(TMP3, LR, &Slow);
  (void)b(&Compare);

  (void)Bind(&Slow);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  EmitF80Fallback(Core::OPINDEX_F80CMP, FABI_I64_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80ToFloat(bool Double) {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel NotNormal, Slow;

  // Exponent bits, fraction bits, and the 80-bit exponent of the smallest normal number.
  const uint32_t ExpBits = Double ? 11 : 8;
  const uint32_t FracBits = Double ? 52 : 23;
  const uint32_t MinExponent = Double ? 0x3C01 : 0x3F81;

  ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  and_(i32, TMP3, TMP3, FCW_RC_MASK);
  (void)cbnz(i32, TMP3, &Slow);
  ubfx(i32, TMP3, TMP2, 0, 15);
  lsr(i32, TMP2, TMP2, 15);
  (void)tbz(TMP1, 63, &NotNormal);

  // TMP3 becomes the exponent of the result minus one, because the integer bit adds one below.
  // All ones and all ones minus one aren't normal, the maximum rounds up to infinity as it should.
  sub(i32, TMP3, TMP3, 0x3000);
  sub(i32, TMP3, TMP3, MinExponent - 0x3000);
  lsr(i32, TMP4, TMP3, ExpBits);
  (void)cbnz(i32, TMP4, &Slow);
  add(i32, TMP4, TMP3, 2);
  (void)tbnz(TMP4, ExpBits, &Slow);
  orr(i32, TMP3, TMP3, TMP2, LSL, ExpBits);

  lsr(i64, TMP4, TMP1, 63 - FracBits);
  lsl(i64, TMP1, TMP1, FracBits + 1);
  EmitF80RoundNearest(TMP4, TMP1, TMP2);
  add(i64, TMP4, TMP4, TMP3, LSL, FracBits);
  if (Double) {
    fmov(i64, VTMP1.D(), TMP4);
  } else {
    fmov(i32, VTMP1.S(), TMP4);
  }
  ret();

  (void)Bind(&NotNormal);
  orr(i64, TMP1, TMP1, TMP3);
  (void)cbnz(i64, TMP1, &Slow);
  if (Double) {
    lsl(i64, TMP2, TMP2, 63);
    fmov(i64, VTMP1.D(), TMP2);
  } else {
    lsl(i32, TMP2, TMP2, 31);
    fmov(i32, VTMP1.S(), TMP2);
  }
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Double ? Core::OPINDEX_F80CVT_8 : Core::OPINDEX_F80CVT_4, Double ? FABI_F64_I16_F80_PTR : FABI_F32_I16_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80ToInt(uint32_t Bits, bool Truncate, FEXCore::Core::FallbackHandlerIndex Index, FallbackABI ABI) {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel NotNormal, NotNearest, OutOfRange;
  ARMEmitter::BiDirectionalLabel Slow, HaveMagnitude;

  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  ubfx(i32, TMP3, TMP2, 0, 15);
  (void)tbz(TMP1, 63, &NotNormal);

  // The significand goes right by TMP3 + 2 to be an integer. TMP3 in [0, 63] is for magnitudes from 1/4 up to 2^62.
  LoadConstant(i64, TMP4, 0x403C);
  sub(i32, TMP3, TMP4, TMP3);
  lsr(i32, TMP4, TMP3, 6);
  (void)cbnz(i32, TMP4, &OutOfRange);

  if (!Truncate) {
    ldrh(TMP4, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    ubfx(i32, TMP4, TMP4, 10, 2);
    (void)cbnz(i32, TMP4, &NotNearest);
    // The bits that go out of TMP1, from the top of TMP4. For TMP3 = 63 the shift by -1 is a shift by 63. This leaves at most exactly one
    // half, which rounds to zero, the right result below 1/2.
    LoadConstant(i64, TMP4, 62);
    sub(i32, TMP4, TMP4, TMP3);
    lslv(i64, TMP4, TMP1, TMP4);
    lsr(i64, TMP1, TMP1, 2);
    lsrv(i64, TMP1, TMP1, TMP3);
    EmitF80RoundNearest(TMP1, TMP4, TMP3);
  } else {
    lsr(i64, TMP1, TMP1, 2);
    lsrv(i64, TMP1, TMP1, TMP3);
  }

  (void)Bind(&HaveMagnitude);
  sbfx(i64, TMP2, TMP2, 15, 1);
  eor(i64, TMP1, TMP1, TMP2);
  sub(i64, TMP1, TMP1, TMP2);
  // Softfloat reports numbers that don't fit.
  if (Bits == 32) {
    sxtw(TMP3, TMP1.W());
    eor(i64, TMP3, TMP3, TMP1);
    (void)cbnz(i64, TMP3, &Slow);
  } else if (Bits == 16) {
    sxth(i64, TMP3, TMP1);
    eor(i64, TMP3, TMP3, TMP1);
    (void)cbnz(i64, TMP3, &Slow);
  }
  ret();

  if (!Truncate) {
    // Compilers set truncation around FISTP for a cast to integer.
    (void)Bind(&NotNearest);
    eor(i32, TMP4, TMP4, 3);
    (void)cbnz(i32, TMP4, &Slow);
    lsr(i64, TMP1, TMP1, 2);
    lsrv(i64, TMP1, TMP1, TMP3);
    (void)b(&HaveMagnitude);
  }

  // Too large, or below 1/4. The latter is zero unless rounding goes up or down: (RC + 1) & 2 is zero for nearest (0) and truncation (3).
  (void)Bind(&OutOfRange);
  (void)tbnz(TMP3, 31, &Slow);
  if (!Truncate) {
    ldrh(TMP4, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    ubfx(i32, TMP4, TMP4, 10, 2);
    add(i32, TMP4, TMP4, 1);
    and_(i32, TMP4, TMP4, 2);
    (void)cbnz(i32, TMP4, &Slow);
  }
  LoadConstant(i64, TMP1, 0);
  ret();

  (void)Bind(&NotNormal);
  orr(i64, TMP1, TMP1, TMP3);
  (void)cbnz(i64, TMP1, &Slow);
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Index, ABI);
  return Address;
}

void Dispatcher::EmitF80Handlers() {
  const auto Set = [this](FEXCore::Core::FallbackHandlerIndex Index, uint64_t Address) {
    F80Handlers.emplace_back(Index, Address);
  };

  Set(Core::OPINDEX_F80ADD, EmitF80AddSub(false));
  Set(Core::OPINDEX_F80SUB, EmitF80AddSub(true));
  Set(Core::OPINDEX_F80MUL, EmitF80Mul());
  Set(Core::OPINDEX_F80DIV, EmitF80Div());
  Set(Core::OPINDEX_F80CMP, EmitF80Cmp());
  Set(Core::OPINDEX_F80CVT_4, EmitF80ToFloat(false));
  Set(Core::OPINDEX_F80CVT_8, EmitF80ToFloat(true));

  const auto SetInt = [&](uint32_t Bits, bool Truncate, FEXCore::Core::FallbackHandlerIndex Index, FallbackABI ABI) {
    Set(Index, EmitF80ToInt(Bits, Truncate, Index, ABI));
  };
  SetInt(16, false, Core::OPINDEX_F80CVTINT_2, FABI_I16_I16_F80_PTR);
  SetInt(32, false, Core::OPINDEX_F80CVTINT_4, FABI_I32_I16_F80_PTR);
  SetInt(64, false, Core::OPINDEX_F80CVTINT_8, FABI_I64_I16_F80_PTR);
  SetInt(16, true, Core::OPINDEX_F80CVTINT_TRUNC2, FABI_I16_I16_F80_PTR);
  SetInt(32, true, Core::OPINDEX_F80CVTINT_TRUNC4, FABI_I32_I16_F80_PTR);
  SetInt(64, true, Core::OPINDEX_F80CVTINT_TRUNC8, FABI_I64_I16_F80_PTR);
}
} // namespace FEXCore::CPU
