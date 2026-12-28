// SPDX-License-Identifier: MIT
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>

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

  static_assert(offsetof(FEXCore::Core::CpuStateFrame, State) == 0);
  constexpr uint32_t X87FlagC0Offset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C0_LOC;
  constexpr uint32_t X87FlagC1Offset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C1_LOC;
  constexpr uint32_t X87FlagC3Offset = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_C3_LOC;
  static_assert(X87FlagC0Offset <= 4095 && X87FlagC1Offset <= 4095 && X87FlagC3Offset <= 4095);

  // Stack frame of handlers that need six registers plus saved NZCV (e.g. F80Fprem).
  constexpr int32_t FrameSize = 32;

  // x87 control word: precision control in bits 8-9, rounding control in bits 10-11.
  constexpr uint64_t FCW_PC_RC_MASK = 0xF00;
  constexpr uint64_t FCW_PC_EXTENDED = 0x300;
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
  ARMEmitter::ForwardLabel NotNormalA, NotNormalB, ZeroANormalB, OtherPCOrRC, ReducedPC, SinglePrecision, Carry;
  ARMEmitter::BiDirectionalLabel Slow, Zero, Rounded, Pack;

  // Validate operands and FCW before mutating VTMP1/VTMP2 (zero stack frame, zero NZCV clobber).
  fmov(i64, TMP1, VTMP1.D());
  (void)tbz(TMP1, 63, &NotNormalA);
  fmov(i64, TMP2, VTMP2.D());
  (void)tbz(TMP2, 63, &NotNormalB);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  EmitF80RangeCheck(TMP3, TMP1, &Slow);
  EmitF80RangeCheck(TMP4, TMP1, &Slow);

  // TMP3: (PC|RC << 16) | (Sign << 15) | RawResExp (RawResExp in [2, 0x7FFD]).
  // Reject RawResExp >= 0x7FFE so even +1 rounding carry stays <= 0x7FFE (guaranteed no overflow,
  // and NormExp + carry can never borrow from or carry into Sign bit 15).
  eor(i32, TMP1, TMP3, TMP4);
  and_(i32, TMP1, TMP1, 0x8000);
  ubfx(i32, TMP3, TMP3, 0, 15);
  ubfx(i32, TMP4, TMP4, 0, 15);
  add(i32, TMP3, TMP3, TMP4);
  LoadConstant(i32, TMP4, 0x3FFE);
  sub(i32, TMP3, TMP3, TMP4);
  add(i32, TMP4, TMP3, 2);
  (void)tbnz(TMP4, 15, &Slow);
  orr(i32, TMP3, TMP3, TMP1);

  // Reject invalid FCW.PC == 1 before point of no return.
  ldrh(TMP4, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP1, TMP4, 8, 2);
  eor(i32, TMP1, TMP1, 1);
  (void)cbz(i32, TMP1, &Slow);

  // Point of no return: VTMP1/VTMP2 are free scratch; no fallback can occur below.
  // TMP2 still holds SigB from early validation.
  fmov(i64, TMP1, VTMP1.D());
  and_(i32, TMP4, TMP4, FCW_PC_RC_MASK);
  orr(i32, TMP3, TMP3, TMP4, LSL, 8);

  // TMP4:TMP1 is the product, which has at most one leading zero.
  // Keep (PC|RC << 16) | (Sign << 15) | NormExp live in TMP3[19:0] and stash the 1-bit shift
  // in TMP3[32] so the common PC == 3, RC == 0 path executes zero cross-domain fmov spills.
  umulh(TMP4, TMP1, TMP2);
  mul(i64, TMP1, TMP1, TMP2);
  clz(i64, TMP2, TMP4);
  sub(i32, TMP3, TMP3, TMP2);
  orr(i64, TMP3, TMP3, TMP2, LSL, 32);
  lslv(i64, TMP4, TMP4, TMP2);
  and_(i64, TMP2, TMP2, TMP1, LSR, 63);
  orr(i64, TMP4, TMP4, TMP2);
  lsr(i64, TMP2, TMP3, 32);
  lslv(i64, TMP1, TMP1, TMP2);

  ubfx(i32, TMP2, TMP3, 16, 4);
  eor(i32, TMP2, TMP2, 3);
  (void)cbnz(i32, TMP2, &OtherPCOrRC);
  EmitF80RoundNearest(TMP4, TMP1, TMP2);
  (void)Bind(&Rounded);
  (void)cbz(i64, TMP4, &Carry);

  (void)Bind(&Pack);
  fmov(i64, VTMP1.D(), TMP4);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  // Rounding carried out of the significand.
  (void)Bind(&Carry);
  add(i32, TMP3, TMP3, 1);
  LoadConstant(i64, TMP4, IntegerBit);
  (void)b(&Pack);

  ARMEmitter::BiDirectionalLabel ReloadAndRounded;
  (void)Bind(&OtherPCOrRC);
  fmov(i32, VTMP1.S(), TMP3); // Stash (PC|RC << 16) | (Sign << 15) | NormExp only on cold path.
  ubfx(i32, TMP2, TMP3, 18, 2);
  ubfx(i32, TMP3, TMP3, 16, 2);
  eor(i32, TMP3, TMP3, 3);
  (void)cbnz(i32, TMP3, &ReducedPC);
  // PC == 3 (64-bit), RC in {1, 2, 3}: away-from-zero iff (RC + Sign) == 2.
  fmov(i32, TMP3, VTMP1.S());
  ubfx(i32, TMP3, TMP3, 15, 1);
  add(i32, TMP2, TMP2, TMP3);
  eor(i32, TMP2, TMP2, 2);
  (void)cbnz(i32, TMP2, &ReloadAndRounded);
  neg(i64, TMP3, TMP1);
  orr(i64, TMP1, TMP1, TMP3);
  add(i64, TMP4, TMP4, TMP1, LSR, 63);
  (void)Bind(&ReloadAndRounded);
  fmov(i32, TMP3, VTMP1.S());
  (void)b(&Rounded);

  const auto EmitReduced = [&](uint32_t DropBits) {
    ARMEmitter::ForwardLabel Directed;
    ARMEmitter::BiDirectionalLabel ShiftBack;
    and_(i64, TMP3, TMP1, (1ULL << DropBits) - 1);
    orr(i64, TMP1, TMP3, TMP1, LSR, DropBits);
    orr(i64, TMP1, TMP1, TMP4, LSL, 64 - DropBits);
    lsr(i64, TMP4, TMP4, DropBits);
    (void)cbnz(i32, TMP2, &Directed);
    EmitF80RoundNearest(TMP4, TMP1, TMP3);
    (void)Bind(&ShiftBack);
    lsl(i64, TMP4, TMP4, DropBits);
    (void)b(&ReloadAndRounded);

    (void)Bind(&Directed);
    fmov(i32, TMP3, VTMP1.S());
    ubfx(i32, TMP3, TMP3, 15, 1);
    add(i32, TMP2, TMP2, TMP3);
    eor(i32, TMP2, TMP2, 2);
    (void)cbnz(i32, TMP2, &ShiftBack);
    neg(i64, TMP3, TMP1);
    orr(i64, TMP1, TMP1, TMP3);
    add(i64, TMP4, TMP4, TMP1, LSR, 63);
    (void)b(&ShiftBack);
  };

  // TMP3 == (PC ^ 3): 1 for PC == 2 (double), 3 for PC == 0 (single).
  (void)Bind(&ReducedPC);
  eor(i32, TMP3, TMP3, 1);
  (void)cbnz(i32, TMP3, &SinglePrecision);
  EmitReduced(11);

  (void)Bind(&SinglePrecision);
  EmitReduced(40);

  // Zero times zero or a normal number (zero-spill).
  (void)Bind(&NotNormalA);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  ubfx(i32, TMP2, TMP3, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  fmov(i64, TMP2, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  (void)tbnz(TMP2, 63, &ZeroANormalB);
  ubfx(i32, TMP1, TMP4, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  (void)b(&Zero);

  (void)Bind(&ZeroANormalB);
  EmitF80RangeCheck(TMP4, TMP1, &Slow);
  (void)b(&Zero);

  (void)Bind(&NotNormalB);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  ubfx(i32, TMP1, TMP4, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  EmitF80RangeCheck(TMP3, TMP1, &Slow);

  (void)Bind(&Zero);
  eor(i32, TMP3, TMP3, TMP4);
  and_(i32, TMP3, TMP3, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80MUL, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80Div() {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];

  ARMEmitter::ForwardLabel NotNormal, OtherPCOrRC, ReducedPC, ReducedDirected, Carry;
  ARMEmitter::BiDirectionalLabel Slow, ReducedFinish, Pack;

  // Early zero-spill validation: reject invalid PC == 1, non-normal B, out-of-range exponents, and handle 0 / normal.
  fmov(i64, TMP1, VTMP1.D());
  (void)tbz(TMP1, 63, &NotNormal);
  fmov(i64, TMP2, VTMP2.D());
  (void)tbz(TMP2, 63, &Slow);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  EmitF80RangeCheck(TMP3, TMP1, &Slow);
  EmitF80RangeCheck(TMP4, TMP1, &Slow);

  // Reject invalid FCW.PC == 1 before point of no return (all 4 rounding modes supported).
  ldrh(TMP2, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP1, TMP2, 8, 2);
  eor(i32, TMP1, TMP1, 1);
  (void)cbz(i32, TMP1, &Slow);

  // TMP3: (PC|RC << 16) | (Sign << 15) | RawResExp (RawResExp in [0x2000, 0x5FFF]).
  // NormExp in [0x1FFF, 0x5FFF] and +1 rounding carry <= 0x6000 never touch Sign bit 15.
  eor(i32, TMP1, TMP3, TMP4);
  and_(i32, TMP1, TMP1, 0x8000);
  ubfx(i32, TMP3, TMP3, 0, 15);
  ubfx(i32, TMP4, TMP4, 0, 15);
  sub(i32, TMP3, TMP3, TMP4);
  LoadConstant(i32, TMP4, 0x3FFF);
  add(i32, TMP3, TMP3, TMP4);
  EmitF80RangeCheck(TMP3, TMP4, &Slow);
  orr(i32, TMP3, TMP3, TMP1);
  and_(i32, TMP2, TMP2, FCW_PC_RC_MASK);
  orr(i32, TMP3, TMP3, TMP2, LSL, 8);

  // Point of no return: no fallback can occur below, so stash NZCV in VTMP2.S() and use a 16-byte frame.
  constexpr int32_t DivFrameSize = 16;
  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -DivFrameSize);
  mrs(LR, ARMEmitter::SystemRegister::NZCV);
  fmov(i64, TMP1, VTMP1.D());
  fmov(i64, TMP2, VTMP2.D());
  fmov(i32, VTMP2.S(), LR);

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
  fmov(i32, TMP3, VTMP1.S());
  lsr(i32, TMP4, TMP3, 16);
  eor(i32, TMP4, TMP4, 3);
  (void)cbnz(i32, TMP4, &OtherPCOrRC);
  // No tie is possible here, it would need a dividend of 65 bits. For the same reason the result stays below 2^64.
  sub(i64, TMP2, TMP2, TMP1);
  cmp(i64, TMP1, TMP2);
  cinc(i64, LR, LR, ARMEmitter::Condition::CC_HI);

  (void)Bind(&Pack);
  fmov(i32, TMP4, VTMP2.S());
  fmov(i64, VTMP1.D(), LR);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  msr(ARMEmitter::SystemRegister::NZCV, TMP4);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, DivFrameSize);
  ret();

  (void)Bind(&OtherPCOrRC);
  ubfx(i32, TMP4, TMP3, 18, 2);
  ubfx(i32, TMP2, TMP3, 16, 2);
  cmp(i32, TMP2, 3);
  (void)b(ARMEmitter::Condition::CC_NE, &ReducedPC);
  // PC == 3 (64-bit), RC in {1, 2, 3}: away-from-zero iff (RC + Sign) == 2.
  ubfx(i32, TMP2, TMP3, 15, 1);
  add(i32, TMP4, TMP4, TMP2);
  eor(i32, TMP4, TMP4, 2);
  (void)cbnz(i32, TMP4, &Pack);
  cmp(i64, TMP1, 0);
  cinc(i64, LR, LR, ARMEmitter::Condition::CC_NE);
  (void)cbz(i64, LR, &Carry);
  (void)b(&Pack);

  // Reduced precision: PC == 2 (DropBits = 11) or PC == 0 (DropBits = 40).
  (void)Bind(&ReducedPC);
  cmp(i64, TMP1, 0);
  cset(i64, TMP1, ARMEmitter::Condition::CC_NE);
  cmp(i32, TMP2, 2);
  LoadConstant(i32, TMP3, 11);
  LoadConstant(i32, Tmp5, 40);
  csel(i32, TMP3, TMP3, Tmp5, ARMEmitter::Condition::CC_EQ);
  neg(i32, TMP2, TMP3);
  lslv(i64, TMP2, LR, TMP2);
  orr(i64, TMP1, TMP2, TMP1);
  lsrv(i64, LR, LR, TMP3);
  (void)cbnz(i32, TMP4, &ReducedDirected);
  EmitF80RoundNearest(LR, TMP1, Tmp5);

  (void)Bind(&ReducedFinish);
  lslv(i64, LR, LR, TMP3);
  fmov(i32, TMP3, VTMP1.S());
  (void)cbz(i64, LR, &Carry);
  (void)b(&Pack);

  (void)Bind(&ReducedDirected);
  fmov(i32, TMP2, VTMP1.S());
  ubfx(i32, TMP2, TMP2, 15, 1);
  add(i32, TMP4, TMP4, TMP2);
  eor(i32, TMP4, TMP4, 2);
  (void)cbnz(i32, TMP4, &ReducedFinish);
  cmp(i64, TMP1, 0);
  cinc(i64, LR, LR, ARMEmitter::Condition::CC_NE);
  (void)b(&ReducedFinish);

  // Rounding carried out of the significand.
  (void)Bind(&Carry);
  add(i32, TMP3, TMP3, 1);
  LoadConstant(i64, LR, IntegerBit);
  (void)b(&Pack);

  // Zero divided by a normal number (zero-spill).
  (void)Bind(&NotNormal);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  ubfx(i32, TMP4, TMP3, 0, 15);
  orr(i64, TMP1, TMP1, TMP4);
  (void)cbnz(i64, TMP1, &Slow);
  fmov(i64, TMP2, VTMP2.D());
  (void)tbz(TMP2, 63, &Slow);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  EmitF80RangeCheck(TMP4, TMP1, &Slow);
  eor(i32, TMP3, TMP3, TMP4);
  and_(i32, TMP3, TMP3, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80DIV, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80AddSub(bool Subtract) {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];

  ARMEmitter::ForwardLabel NotNormalA, BothZero, BothZeroNegInf, PackBDirect, NotNormalBReduced;
  ARMEmitter::ForwardLabel LargeExpDiff, ExpDiffGt64, ExpDiffGe66;
  ARMEmitter::ForwardLabel OtherPCOrRC, ReducedPC, SinglePrecision, Carry, NoHighBits, ExactZero, SlowRestoreFrame;
  ARMEmitter::BiDirectionalLabel NotNormalB, Slow, PushAndAdd, HaveShiftedSmall, AfterNormalize, Rounded, Pack, ReturnZeroSign;

  // Early zero-spill validation & zero fast paths (0+0, x+0, 0+x under PC == 3).
  // Range-check TMP3 and TMP4 using TMP2 before loading SigB so TMP1 (SigA) stays live with a single fmov.
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  fmov(i64, TMP1, VTMP1.D());
  (void)tbz(TMP1, 63, &NotNormalA);
  EmitF80RangeCheck(TMP3, TMP2, &Slow);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  EmitF80RangeCheck(TMP4, TMP2, &NotNormalB);
  fmov(i64, TMP2, VTMP2.D());
  (void)tbz(TMP2, 63, &Slow);
  if (Subtract) {
    eor(i32, TMP4, TMP4, 0x8000);
  }

  constexpr int32_t AddFrameSize = 16;
  (void)Bind(&PushAndAdd);
  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -AddFrameSize);
  // Reject invalid FCW.PC == 1 before modifying VTMP1/VTMP2 or guest NZCV.
  ldrh(Tmp5, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, LR, Tmp5, 8, 2);
  eor(i32, LR, LR, 1);
  (void)cbz(i32, LR, &SlowRestoreFrame);

  // Point of no return: stash FCW in VTMP1.S() and guest NZCV in VTMP2.S() (16-byte stack frame).
  fmov(i32, VTMP1.S(), Tmp5);
  mrs(LR, ARMEmitter::SystemRegister::NZCV);
  fmov(i32, VTMP2.S(), LR);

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
  (void)cbnz(i32, TMP1, &LargeExpDiff);

  // TMP3: significand of the larger one, TMP2: of the smaller one, Tmp5: sign and exponent of the larger one, LR: exponent difference below 64,
  // TMP4: all ones if the signs differ.
  // Both significands go one bit to the right in 128 bits. The sum then can't overflow and no bit is lost.
  lsr(i64, TMP1, TMP2, 1);
  lsrv(i64, TMP1, TMP1, LR);
  mvn(i32, LR, LR);
  lslv(i64, TMP2, TMP2, LR);
  (void)Bind(&HaveShiftedSmall);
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

  (void)Bind(&AfterNormalize);
  fmov(i32, TMP3, VTMP1.S());
  and_(i32, TMP4, TMP3, FCW_PC_RC_MASK);
  eor(i32, TMP4, TMP4, FCW_PC_EXTENDED);
  (void)cbnz(i32, TMP4, &OtherPCOrRC);
  EmitF80RoundNearest(TMP1, TMP2, LR);
  (void)Bind(&Rounded);
  (void)cbz(i64, TMP1, &Carry);

  (void)Bind(&Pack);
  fmov(i32, LR, VTMP2.S());
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, Tmp5);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, AddFrameSize);
  ret();

  // Rounding carried out of the significand.
  (void)Bind(&Carry);
  LoadConstant(i64, TMP1, IntegerBit);
  add(i32, Tmp5, Tmp5, 1);
  (void)b(&Pack);

  // ExpDiff >= 64 (both inputs guaranteed normal so M_small >= 2^63):
  //   ExpDiff == 64: Small_lo = (M_small >> 1) | (M_small & 1)
  //   ExpDiff == 65: Small_lo = (M_small >> 2) | ((M_small & 3) != 0)
  //   ExpDiff >= 66: Small_lo = 1 (pure sticky bit strictly inside (0, 2^61))
  (void)Bind(&LargeExpDiff);
  LoadConstant(i64, TMP1, 0);
  cmp(i32, LR, 64);
  (void)b(ARMEmitter::Condition::CC_NE, &ExpDiffGt64);
  and_(i64, LR, TMP2, 1);
  orr(i64, TMP2, LR, TMP2, LSR, 1);
  (void)b(&HaveShiftedSmall);

  (void)Bind(&ExpDiffGt64);
  cmp(i32, LR, 65);
  (void)b(ARMEmitter::Condition::CC_NE, &ExpDiffGe66);
  tst(i64, TMP2, 3);
  cset(i64, LR, ARMEmitter::Condition::CC_NE);
  orr(i64, TMP2, LR, TMP2, LSR, 2);
  (void)b(&HaveShiftedSmall);

  (void)Bind(&ExpDiffGe66);
  LoadConstant(i64, TMP2, 1);
  (void)b(&HaveShiftedSmall);

  (void)Bind(&OtherPCOrRC);
  ubfx(i32, TMP4, TMP3, 10, 2);
  ubfx(i32, TMP3, TMP3, 8, 2);
  cmp(i32, TMP3, 3);
  (void)b(ARMEmitter::Condition::CC_NE, &ReducedPC);
  // PC == 3 (64-bit), RC in {1, 2, 3}: away-from-zero iff (RC + Sign) == 2.
  add(i32, TMP4, TMP4, Tmp5, LSR, 15);
  eor(i32, TMP4, TMP4, 2);
  (void)cbnz(i32, TMP4, &Rounded);
  cmp(i64, TMP2, 0);
  cinc(i64, TMP1, TMP1, ARMEmitter::Condition::CC_NE);
  (void)b(&Rounded);

  const auto EmitReduced = [&](uint32_t DropBits) {
    ARMEmitter::ForwardLabel Directed;
    ARMEmitter::BiDirectionalLabel ShiftBack;
    and_(i64, LR, TMP2, (1ULL << DropBits) - 1);
    orr(i64, TMP2, LR, TMP2, LSR, DropBits);
    orr(i64, TMP2, TMP2, TMP1, LSL, 64 - DropBits);
    lsr(i64, TMP1, TMP1, DropBits);
    (void)cbnz(i32, TMP4, &Directed);
    EmitF80RoundNearest(TMP1, TMP2, LR);
    (void)Bind(&ShiftBack);
    lsl(i64, TMP1, TMP1, DropBits);
    (void)b(&Rounded);

    (void)Bind(&Directed);
    add(i32, TMP4, TMP4, Tmp5, LSR, 15);
    eor(i32, TMP4, TMP4, 2);
    (void)cbnz(i32, TMP4, &ShiftBack);
    cmp(i64, TMP2, 0);
    cinc(i64, TMP1, TMP1, ARMEmitter::Condition::CC_NE);
    (void)b(&ShiftBack);
  };

  (void)Bind(&ReducedPC);
  cmp(i32, TMP3, 2);
  (void)b(ARMEmitter::Condition::CC_NE, &SinglePrecision);
  EmitReduced(11);

  (void)Bind(&SinglePrecision);
  EmitReduced(40);

  // Catastrophic or exact cancellation (TMP1 == 0).
  (void)Bind(&NoHighBits);
  (void)cbz(i64, TMP2, &ExactZero);
  clz(i64, TMP3, TMP2);
  lslv(i64, TMP1, TMP2, TMP3);
  LoadConstant(i64, TMP2, 0);
  sub(i32, Tmp5, Tmp5, 63);
  sub(i32, Tmp5, Tmp5, TMP3);
  (void)b(&AfterNormalize);

  // Exact cancellation: -0.0 iff RC == 1 (round toward -inf), else +0.0.
  (void)Bind(&ExactZero);
  fmov(i32, TMP3, VTMP1.S());
  ubfx(i32, TMP3, TMP3, 10, 2);
  cmp(i32, TMP3, 1);
  cset(i32, TMP3, ARMEmitter::Condition::CC_EQ);
  lsl(i32, TMP3, TMP3, 15);
  fmov(i32, LR, VTMP2.S());
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, AddFrameSize);
  ret();

  // A is +/-0.0 (or non-normal); check 0+0 and 0+normal (zero-spill for PC == 3 and 0+0).
  (void)Bind(&NotNormalA);
  ubfx(i32, TMP2, TMP3, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  fmov(i64, TMP2, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  if (Subtract) {
    eor(i32, TMP4, TMP4, 0x8000);
  }
  (void)tbz(TMP2, 63, &BothZero);
  // 0 +/- normal B: for PC == 3 return B directly (with sign flipped on Subtract); else round via main path.
  ubfx(i32, TMP1, TMP4, 0, 15);
  (void)cbz(i32, TMP1, &Slow);
  add(i32, TMP1, TMP1, 1);
  (void)tbnz(TMP1, 15, &Slow);
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP1, TMP1, 8, 2);
  eor(i32, TMP1, TMP1, 3);
  (void)cbz(i32, TMP1, &PackBDirect);
  EmitF80RangeCheck(TMP4, TMP1, &Slow);
  LoadConstant(i64, TMP1, 0);
  mov(i32, TMP3, TMP4);
  (void)b(&PushAndAdd);

  (void)Bind(&PackBDirect);
  fmov(i64, VTMP1.D(), TMP2);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP4);
  ret();

  (void)Bind(&BothZero);
  ubfx(i32, TMP1, TMP4, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  // IEEE 0 + 0 sign: SignA | SignB_eff if RC == 1, else SignA & SignB_eff.
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP1, TMP1, 10, 2);
  eor(i32, TMP1, TMP1, 1);
  (void)cbz(i32, TMP1, &BothZeroNegInf);
  and_(i32, TMP3, TMP3, TMP4);
  (void)b(&ReturnZeroSign);

  (void)Bind(&BothZeroNegInf);
  orr(i32, TMP3, TMP3, TMP4);

  (void)Bind(&ReturnZeroSign);
  and_(i32, TMP3, TMP3, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  // Normal A (already range-checked in TMP3) +/- 0.0 (zero-spill for PC == 3).
  (void)Bind(&NotNormalB);
  fmov(i64, TMP2, VTMP2.D());
  ubfx(i32, TMP1, TMP4, 0, 15);
  orr(i64, TMP2, TMP2, TMP1);
  (void)cbnz(i64, TMP2, &Slow);
  ldrh(TMP2, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP2, TMP2, 8, 2);
  eor(i32, TMP2, TMP2, 3);
  (void)cbnz(i32, TMP2, &NotNormalBReduced);
  fmov(VTMP1.D(), VTMP1.D());
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  (void)Bind(&NotNormalBReduced);
  fmov(i64, TMP1, VTMP1.D());
  LoadConstant(i64, TMP2, 0);
  mov(i32, TMP4, TMP3);
  (void)b(&PushAndAdd);

  (void)Bind(&SlowRestoreFrame);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, AddFrameSize);
  (void)Bind(&Slow);
  EmitF80Fallback(Subtract ? Core::OPINDEX_F80SUB : Core::OPINDEX_F80ADD, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80Cmp() {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel NotNormalA, NotNormalB, ZeroANormalB, SameSignExp;
  ARMEmitter::BiDirectionalLabel Slow, DiffSignExp;

  // Zero-spill, zero-NZCV compare using only TMP1..TMP4.
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  fmov(i64, TMP1, VTMP1.D());
  (void)tbz(TMP1, 63, &NotNormalA);
  EmitF80RangeCheck(TMP3, TMP2, &Slow);
  fmov(i64, TMP2, VTMP2.D());
  (void)tbz(TMP2, 63, &NotNormalB);

  // Check equal SignExp before range-checking TMP4: when equal, TMP4 == TMP3 is already validated
  // and TMP1 still holds SigA (saving a second range check and a cross-domain fmov).
  eor(i32, TMP4, TMP3, TMP4);
  (void)cbz(i32, TMP4, &SameSignExp);
  eor(i32, TMP4, TMP3, TMP4);
  EmitF80RangeCheck(TMP4, TMP1, &Slow);

  // Different SignExp (both normal, or one normal and one +/-0.0): result depends solely on SignExp.
  // f(s) = sxth(s) ^ ((uint32_t)sxth(s) >> 17) maps [-max..-min..-0..+0..+min..+max] strictly monotonically
  // into [-32767..+32766], so (f(A) - f(B)) >> 31 is exact LT (FCMP_FLAG_LT == 0), and EQ is 0.
  (void)Bind(&DiffSignExp);
  static_assert(IR::FCMP_FLAG_LT == 0);
  sxth(i32, TMP3, TMP3);
  eor(i32, TMP3, TMP3, TMP3, LSR, 17);
  sxth(i32, TMP4, TMP4);
  eor(i32, TMP4, TMP4, TMP4, LSR, 17);
  sub(i32, TMP1, TMP3, TMP4);
  lsr(i32, TMP1, TMP1, 31);
  ret();

  // Same SignExp (both normal, same sign): TMP1 still holds SigA; compare significands flaglessly.
  (void)Bind(&SameSignExp);
  sbfx(i64, TMP3, TMP3, 15, 1);
  eor(i64, TMP1, TMP1, TMP3);
  eor(i64, TMP2, TMP2, TMP3);
  eor(i64, TMP3, TMP1, TMP2); // t = a ^ b
  sub(i64, TMP4, TMP1, TMP2); // d = a - b
  bic(i64, TMP1, TMP2, TMP1); // ~a & b
  bic(i64, TMP4, TMP4, TMP3); // ~t & d
  orr(i64, TMP1, TMP1, TMP4); // bit 63 = unsigned (a < b)
  clz(i64, TMP3, TMP3);       // 64 iff a == b, else 0..63
  lsr(i64, TMP1, TMP1, 63);
  lsr(i64, TMP3, TMP3, 6);
  orr(i32, TMP1, TMP1, TMP3, LSL, IR::FCMP_FLAG_EQ);
  ret();

  // A has integer bit 0: check +/-0.0 against normal B or +/-0.0 B.
  (void)Bind(&NotNormalA);
  ubfx(i32, TMP2, TMP3, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  fmov(i64, TMP2, VTMP2.D());
  (void)tbnz(TMP2, 63, &ZeroANormalB);
  ubfx(i32, TMP1, TMP4, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  LoadConstant(i64, TMP1, 1 << IR::FCMP_FLAG_EQ);
  ret();

  (void)Bind(&ZeroANormalB);
  EmitF80RangeCheck(TMP4, TMP1, &Slow);
  (void)b(&DiffSignExp);

  // A is already validated normal; B has integer bit 0 -> check +/-0.0.
  (void)Bind(&NotNormalB);
  ubfx(i32, TMP1, TMP4, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  (void)b(&DiffSignExp);

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80CMP, FABI_I64_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80ToFloat(bool Double) {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel NotNormal, DirectedRound, Slow;
  ARMEmitter::BiDirectionalLabel Pack;

  // Exponent bits, fraction bits, and the 80-bit exponent of the smallest normal number.
  const uint32_t ExpBits = Double ? 11 : 8;
  const uint32_t FracBits = Double ? 52 : 23;
  const uint32_t MinExponent = Double ? 0x3C01 : 0x3F81;

  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  ubfx(i32, TMP3, TMP2, 0, 15);
  lsr(i32, TMP2, TMP2, 15);
  (void)tbz(TMP1, 63, &NotNormal);

  // TMP3 becomes the exponent of the result minus one, because the integer bit adds one below.
  // All ones and all ones minus one aren't normal, the maximum rounds up to infinity as it should.
  LoadConstant(i32, TMP4, MinExponent);
  sub(i32, TMP3, TMP3, TMP4);
  lsr(i32, TMP4, TMP3, ExpBits);
  (void)cbnz(i32, TMP4, &Slow);
  add(i32, TMP4, TMP3, 2);
  (void)tbnz(TMP4, ExpBits, &Slow);
  orr(i32, TMP3, TMP3, TMP2, LSL, ExpBits);

  lsr(i64, TMP4, TMP1, 63 - FracBits);
  lsl(i64, TMP1, TMP1, FracBits + 1);
  ldrh(TMP2, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP2, TMP2, 10, 2);
  (void)cbnz(i32, TMP2, &DirectedRound);
  EmitF80RoundNearest(TMP4, TMP1, TMP2);

  (void)Bind(&Pack);
  add(i64, TMP4, TMP4, TMP3, LSL, FracBits);
  if (Double) {
    fmov(i64, VTMP1.D(), TMP4);
  } else {
    fmov(i32, VTMP1.S(), TMP4);
  }
  ret();

  // Directed modes (RC in {1, 2, 3}): away from zero iff (RC + Sign) == 2.
  (void)Bind(&DirectedRound);
  add(i32, TMP2, TMP2, TMP3, LSR, ExpBits);
  eor(i32, TMP2, TMP2, 2);
  (void)cbnz(i32, TMP2, &Pack);
  neg(i64, TMP2, TMP1);
  orr(i64, TMP1, TMP1, TMP2);
  add(i64, TMP4, TMP4, TMP1, LSR, 63);
  (void)b(&Pack);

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
  ARMEmitter::ForwardLabel NotNormal, OutOfRange;
  ARMEmitter::BiDirectionalLabel Slow, HaveMagnitude;
  ARMEmitter::ForwardLabel NotNearest, TruncateMag;
  ARMEmitter::BiDirectionalLabel ReturnMagOne;
  (void)NotNearest;
  (void)TruncateMag;
  (void)ReturnMagOne;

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
    // Directed modes (RC in {1, 2, 3}): away from zero iff (RC + Sign) == 2; otherwise truncate.
    (void)Bind(&NotNearest);
    add(i32, TMP4, TMP4, TMP2, LSR, 15);
    eor(i32, TMP4, TMP4, 2);
    (void)cbnz(i32, TMP4, &TruncateMag);
    // TMP3 == 63 means 0.25 <= |x| < 0.5: always has non-zero fraction, so magnitude rounds away from zero to 1.
    eor(i32, TMP4, TMP3, 63);
    (void)cbz(i32, TMP4, &ReturnMagOne);
    LoadConstant(i64, TMP4, 62);
    sub(i32, TMP4, TMP4, TMP3);
    lslv(i64, TMP4, TMP1, TMP4);
    lsr(i64, TMP1, TMP1, 2);
    lsrv(i64, TMP1, TMP1, TMP3);
    neg(i64, TMP3, TMP4);
    orr(i64, TMP4, TMP4, TMP3);
    add(i64, TMP1, TMP1, TMP4, LSR, 63);
    (void)b(&HaveMagnitude);

    (void)Bind(&TruncateMag);
    lsr(i64, TMP1, TMP1, 2);
    lsrv(i64, TMP1, TMP1, TMP3);
    (void)b(&HaveMagnitude);

    (void)Bind(&ReturnMagOne);
    LoadConstant(i64, TMP1, 1);
    (void)b(&HaveMagnitude);
  }

  // Too large, or below 1/4. For 0 < |x| < 1/4, away-from-zero ((RC + Sign) == 2) rounds to +/-1; all others yield 0.
  (void)Bind(&OutOfRange);
  (void)tbnz(TMP3, 31, &Slow);
  if (!Truncate) {
    ldrh(TMP4, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    ubfx(i32, TMP4, TMP4, 10, 2);
    add(i32, TMP4, TMP4, TMP2, LSR, 15);
    eor(i32, TMP4, TMP4, 2);
    (void)cbz(i32, TMP4, &ReturnMagOne);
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

uint64_t Dispatcher::EmitF80Round() {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel NotNormal, OutOfMiddle, DirectedRound, SmallDirected;
  ARMEmitter::BiDirectionalLabel Slow, AlreadyInt, PackInt, ReturnOne, ReturnZero;

  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  ubfx(i32, TMP3, TMP2, 0, 15);
  (void)tbz(TMP1, 63, &NotNormal);
  (void)cbz(i32, TMP3, &Slow);
  add(i32, TMP4, TMP3, 1);
  (void)tbnz(TMP4, 15, &Slow);

  // Shift = 0x403E - Exp:
  //   Shift <= 0       (Exp >= 0x403E): already an integer.
  //   1 <= Shift <= 63 (0x3FFF..0x403D): 1 <= |x| < 2^63.
  //   Shift >= 64      (Exp <= 0x3FFE): 0 < |x| < 1.
  LoadConstant(i32, TMP4, 0x403E);
  sub(i32, TMP3, TMP4, TMP3);
  lsr(i32, TMP4, TMP3, 6);
  (void)cbnz(i32, TMP4, &OutOfMiddle);
  (void)cbz(i32, TMP3, &AlreadyInt);

  // Shift in [1, 63]: split into Integer in [1, 2^63 - 1] and Fraction (bit 0 always 0).
  neg(i32, TMP4, TMP3);
  lslv(i64, TMP4, TMP1, TMP4);
  lsrv(i64, TMP1, TMP1, TMP3);

  ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP3, TMP3, 10, 2);
  (void)cbnz(i32, TMP3, &DirectedRound);
  EmitF80RoundNearest(TMP1, TMP4, TMP3);

  (void)Bind(&PackInt);
  clz(i64, TMP3, TMP1);
  lslv(i64, TMP1, TMP1, TMP3);
  LoadConstant(i32, TMP4, 0x403E);
  sub(i32, TMP4, TMP4, TMP3);
  and_(i32, TMP2, TMP2, 0x8000);
  orr(i32, TMP4, TMP4, TMP2);
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP4);
  ret();

  // Directed modes (RC in {1, 2, 3}): away from zero iff (RC + Sign) == 2.
  (void)Bind(&DirectedRound);
  add(i32, TMP3, TMP3, TMP2, LSR, 15);
  eor(i32, TMP3, TMP3, 2);
  (void)cbnz(i32, TMP3, &PackInt);
  neg(i64, TMP3, TMP4);
  orr(i64, TMP4, TMP4, TMP3);
  add(i64, TMP1, TMP1, TMP4, LSR, 63);
  (void)b(&PackInt);

  (void)Bind(&OutOfMiddle);
  (void)tbnz(TMP3, 31, &AlreadyInt);

  // 0 < |x| < 1 (Shift >= 64; Shift == 64 iff Exp == 0x3FFE, i.e. 0.5 <= |x| < 1.0).
  ldrh(TMP4, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP4, TMP4, 10, 2);
  (void)cbnz(i32, TMP4, &SmallDirected);
  // Nearest-even: rounds to +/-1.0 iff |x| > 0.5 (Shift == 64 && (Sig << 1) != 0).
  eor(i32, TMP3, TMP3, 64);
  (void)cbnz(i32, TMP3, &ReturnZero);
  lsl(i64, TMP1, TMP1, 1);
  (void)cbz(i64, TMP1, &ReturnZero);

  (void)Bind(&ReturnOne);
  LoadConstant(i64, TMP1, IntegerBit);
  and_(i32, TMP2, TMP2, 0x8000);
  orr(i32, TMP2, TMP2, 0x3FFF);
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ret();

  (void)Bind(&SmallDirected);
  add(i32, TMP4, TMP4, TMP2, LSR, 15);
  eor(i32, TMP4, TMP4, 2);
  (void)cbz(i32, TMP4, &ReturnOne);

  (void)Bind(&ReturnZero);
  and_(i32, TMP2, TMP2, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ret();

  (void)Bind(&AlreadyInt);
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ret();

  (void)Bind(&NotNormal);
  orr(i64, TMP1, TMP1, TMP3);
  (void)cbnz(i64, TMP1, &Slow);
  (void)b(&ReturnZero);

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80ROUND, FABI_F80_I16_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80Sqrt() {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];

  ARMEmitter::ForwardLabel NotNormal, OtherPCOrRC, ReducedPC, ReducedDirected, Carry;
  ARMEmitter::BiDirectionalLabel Slow, DecLoop, IncCheck, ExactRoot, ReducedFinish, Pack;

  // Early zero-spill validation: reject invalid PC == 1, negative normals, denormals, unnormals, Inf, NaN.
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(i32, TMP4, TMP3, 8, 2);
  eor(i32, TMP4, TMP4, 1);
  (void)cbz(i32, TMP4, &Slow);
  (void)tbz(TMP1, 63, &NotNormal);
  (void)tbnz(TMP2, 15, &Slow);
  (void)cbz(i32, TMP2, &Slow);
  add(i32, TMP4, TMP2, 1);
  (void)tbnz(TMP4, 15, &Slow);

  // Positive normal with valid PC in {0, 2, 3}: ResExp in [0x2000, 0x5FFE], guaranteed no fallback.
  // Stash guest NZCV in VTMP2.S() and hold Square_hi in LR (16-byte stack frame, zero Tmp6 spill).
  constexpr int32_t SqrtFrameSize = 16;
  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -SqrtFrameSize);
  mrs(LR, ARMEmitter::SystemRegister::NZCV);
  fmov(i32, VTMP2.S(), LR);

  // Odd = (Exp - 0x3FFF) & 1 = (Exp ^ 1) & 1;
  // Tmp5 = ((FCW & FCW_PC_RC_MASK) << 8) | ((Exp + 0x3FFF) >> 1) (ResExp in [0x2000, 0x5FFE], carry <= 0x5FFF).
  eor(i32, TMP4, TMP2, 1);
  and_(i32, TMP4, TMP4, 1);
  LoadConstant(i32, Tmp5, 0x3FFF);
  add(i32, Tmp5, Tmp5, TMP2);
  lsr(i32, Tmp5, Tmp5, 1);
  and_(i32, TMP2, TMP3, FCW_PC_RC_MASK);
  orr(i32, Tmp5, Tmp5, TMP2, LSL, 8);

  // Square = Sig << (63 + Odd) in LR:TMP2.
  eor(i32, TMP3, TMP4, 1);
  lsrv(i64, LR, TMP1, TMP3);
  lsl(i64, TMP2, TMP1, 63);
  tst(i32, TMP4, TMP4);
  csel(i64, TMP2, TMP2, ARMEmitter::Reg::zr, ARMEmitter::Condition::CC_EQ);

  // 53-bit seed via hardware double fsqrt on d = Square / 2^126 in [1.0, 4.0) (FPCR FZ/DAZ/DN/AH/RMode immune).
  // Adding ((0x3FE + Odd) << 52) to (Sig >> 11) carries Sig[63] into the double exponent field.
  LoadConstant(i64, TMP3, 0x3FE0'0000'0000'0000ULL);
  add(i64, TMP3, TMP3, TMP4, LSL, 52);
  add(i64, TMP3, TMP3, TMP1, LSR, 11);
  fmov(i64, VTMP1.D(), TMP3);
  fsqrt(VTMP1.D(), VTMP1.D());
  fmov(i64, TMP3, VTMP1.D());
  // Clamp fsqrt == 2.0 (0x4000..., bit 62 set) to ~0ULL; otherwise shift fraction to [2^63, 2^64).
  sbfx(i64, TMP4, TMP3, 62, 1);
  orr(i64, TMP1, TMP4, TMP3, LSL, 11);

  // One integer Newton step: r1 = r0 + sdiv((Square - r0^2) >> 32, r0 >> 31).
  // Guaranteed r1 in [2^63, 2^64 - 1] and within [-1, +1] of floor(sqrt(Square)).
  mul(i64, TMP3, TMP1, TMP1);
  umulh(TMP4, TMP1, TMP1);
  subs(i64, TMP3, TMP2, TMP3);
  sbc(i64, TMP4, LR, TMP4);
  extr(i64, TMP3, TMP4, TMP3, 32);
  lsr(i64, TMP4, TMP1, 31);
  sdiv(i64, TMP3, TMP3, TMP4);
  add(i64, TMP1, TMP1, TMP3);

  // Exact 128-bit remainder Rest = Square - r1^2 in TMP4:TMP3 (LR dead after sbc).
  mul(i64, TMP3, TMP1, TMP1);
  umulh(TMP4, TMP1, TMP1);
  subs(i64, TMP3, TMP2, TMP3);
  sbc(i64, TMP4, LR, TMP4);
  (void)tbnz(TMP4, 63, &DecLoop);

  // Adjust upward while Rest >= 2 * Root + 1 (at most 1 iteration).
  (void)Bind(&IncCheck);
  lsl(i64, TMP2, TMP1, 1);
  orr(i64, TMP2, TMP2, 1);
  lsr(i64, LR, TMP1, 63);
  subs(i64, TMP2, TMP3, TMP2);
  sbcs(i64, LR, TMP4, LR);
  (void)b(ARMEmitter::Condition::CC_LO, &ExactRoot);
  mov(i64, TMP3, TMP2);
  mov(i64, TMP4, LR);
  add(i64, TMP1, TMP1, 1);
  (void)b(&IncCheck);

  // Adjust downward while Rest < 0 (at most 1 iteration).
  (void)Bind(&DecLoop);
  sub(i64, TMP1, TMP1, 1);
  lsl(i64, TMP2, TMP1, 1);
  orr(i64, TMP2, TMP2, 1);
  lsr(i64, LR, TMP1, 63);
  adds(i64, TMP3, TMP3, TMP2);
  adc(i64, TMP4, TMP4, LR);
  (void)tbnz(TMP4, 63, &DecLoop);

  // Exact floor(sqrt(Square)) in TMP1, Rest in TMP4:TMP3 (0 <= Rest <= 2 * Root).
  (void)Bind(&ExactRoot);
  lsr(i32, LR, Tmp5, 16);
  eor(i32, LR, LR, 3);
  (void)cbnz(i32, LR, &OtherPCOrRC);

  // Hot path: PC == 64-bit, RC == nearest-even. Round up iff Rest > Root (no tie or carry possible).
  cmp(i64, TMP1, TMP3);
  sbcs(i64, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr, TMP4);
  cinc(i64, TMP1, TMP1, ARMEmitter::Condition::CC_LO);

  (void)Bind(&Pack);
  fmov(i32, LR, VTMP2.S());
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, Tmp5);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, SqrtFrameSize);
  ret();

  (void)Bind(&OtherPCOrRC);
  ubfx(i32, LR, Tmp5, 18, 2);
  ubfx(i32, TMP2, Tmp5, 16, 2);
  cmp(i32, TMP2, 3);
  (void)b(ARMEmitter::Condition::CC_NE, &ReducedPC);
  // PC == 64-bit, RC != 0: positive result rounds up only for RC == +inf (2) when Rest != 0.
  eor(i32, LR, LR, 2);
  (void)cbnz(i32, LR, &Pack);
  orr(i64, TMP3, TMP3, TMP4);
  cmp(i64, TMP3, 0);
  cinc(i64, TMP1, TMP1, ARMEmitter::Condition::CC_NE);
  (void)cbz(i64, TMP1, &Carry);
  (void)b(&Pack);

  // Reduced precision: PC == 2 (DropBits = 11) or PC == 0 (DropBits = 40).
  (void)Bind(&ReducedPC);
  orr(i64, TMP3, TMP3, TMP4);
  cmp(i64, TMP3, 0);
  cset(i64, TMP3, ARMEmitter::Condition::CC_NE);
  cmp(i32, TMP2, 2);
  LoadConstant(i32, TMP4, 11);
  LoadConstant(i32, TMP2, 40);
  csel(i32, TMP4, TMP4, TMP2, ARMEmitter::Condition::CC_EQ);
  neg(i32, TMP2, TMP4);
  lslv(i64, TMP2, TMP1, TMP2);
  orr(i64, TMP2, TMP2, TMP3);
  lsrv(i64, TMP1, TMP1, TMP4);
  (void)cbnz(i32, LR, &ReducedDirected);
  EmitF80RoundNearest(TMP1, TMP2, TMP3);

  (void)Bind(&ReducedFinish);
  lslv(i64, TMP1, TMP1, TMP4);
  (void)cbz(i64, TMP1, &Carry);
  (void)b(&Pack);

  (void)Bind(&ReducedDirected);
  eor(i32, LR, LR, 2);
  (void)cbnz(i32, LR, &ReducedFinish);
  cmp(i64, TMP2, 0);
  cinc(i64, TMP1, TMP1, ARMEmitter::Condition::CC_NE);
  (void)b(&ReducedFinish);

  (void)Bind(&Carry);
  LoadConstant(i64, TMP1, IntegerBit);
  add(i32, Tmp5, Tmp5, 1);
  (void)b(&Pack);

  // +/-0.0 -> +/-0.0 preserving sign; everything else goes to slow path.
  (void)Bind(&NotNormal);
  ubfx(i32, TMP4, TMP2, 0, 15);
  orr(i64, TMP1, TMP1, TMP4);
  (void)cbnz(i64, TMP1, &Slow);
  and_(i32, TMP2, TMP2, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80SQRT, FABI_F80_I16_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80Scale() {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel NotNormalX, NotNormalY, ZeroXZeroY, ReturnZeroX;
  ARMEmitter::BiDirectionalLabel Slow, ReturnX;

  // Validate ST(0) = x is normal.
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  (void)tbz(TMP1, 63, &NotNormalX);
  ubfx(i32, TMP2, TMP3, 0, 15);
  (void)cbz(i32, TMP2, &Slow);
  add(i32, TMP4, TMP2, 1);
  (void)tbnz(TMP4, 15, &Slow);

  // Validate ST(1) = y is normal (or +/-0.0 in NotNormalY).
  fmov(i64, TMP1, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  (void)tbz(TMP1, 63, &NotNormalY);
  ubfx(i32, TMP2, TMP4, 0, 15);
  (void)cbz(i32, TMP2, &Slow);
  sub(i32, TMP2, TMP2, 0x3000);
  sub(i32, TMP2, TMP2, 0xFFF);
  // |y| < 1 (UnbiasedY < 0): trunc(y) == 0, so x is unchanged.
  (void)tbnz(TMP2, 31, &ReturnX);

  // Stash Sign_y in bit 31 of TMP3, freeing TMP4.
  and_(i32, TMP4, TMP4, 0x8000);
  orr(i32, TMP3, TMP3, TMP4, LSL, 16);

  // UnbiasedY >= 16 (including Inf/NaN at 0x4000) always overflows/underflows or is special.
  lsr(i32, TMP4, TMP2, 4);
  (void)cbnz(i32, TMP4, &Slow);
  LoadConstant(i32, TMP4, 63);
  sub(i32, TMP2, TMP4, TMP2);
  lsrv(i64, TMP1, TMP1, TMP2);

  // Apply Sign_y from TMP3[31] to obtain signed exponent delta in [-65535, +65535].
  asr(i32, TMP4, TMP3, 31);
  eor(i32, TMP1, TMP1, TMP4);
  sub(i32, TMP1, TMP1, TMP4);

  ubfx(i32, TMP2, TMP3, 0, 15);
  add(i32, TMP2, TMP2, TMP1);

  // Require NewExp in [1, 0x7FFE]: ((NewExp - 1) | (NewExp + 1)) >> 15 == 0.
  sub(i32, TMP1, TMP2, 1);
  add(i32, TMP4, TMP2, 1);
  orr(i32, TMP1, TMP1, TMP4);
  lsr(i32, TMP1, TMP1, 15);
  (void)cbnz(i32, TMP1, &Slow);

  and_(i32, TMP3, TMP3, 0x8000);
  orr(i32, TMP2, TMP2, TMP3);
  fmov(VTMP1.D(), VTMP1.D());
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ret();

  (void)Bind(&NotNormalY);
  ubfx(i32, TMP2, TMP4, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);

  (void)Bind(&ReturnX);
  fmov(VTMP1.D(), VTMP1.D());
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  // x == +/-0.0 with normal or +/-0.0 y returns +/-0.0 preserving x's sign.
  (void)Bind(&NotNormalX);
  ubfx(i32, TMP2, TMP3, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  fmov(i64, TMP1, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  ubfx(i32, TMP2, TMP4, 0, 15);
  (void)tbz(TMP1, 63, &ZeroXZeroY);
  (void)cbz(i32, TMP2, &Slow);
  add(i32, TMP2, TMP2, 1);
  (void)tbnz(TMP2, 15, &Slow);
  (void)b(&ReturnZeroX);

  (void)Bind(&ZeroXZeroY);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);

  (void)Bind(&ReturnZeroX);
  and_(i32, TMP3, TMP3, 0x8000);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80SCALE, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80XtractExp() {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel Zero, Slow;

  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  (void)tbz(TMP1, 63, &Slow);
  ubfx(i32, TMP3, TMP2, 0, 15);
  (void)cbz(i32, TMP3, &Slow);
  add(i32, TMP4, TMP3, 1);
  (void)tbnz(TMP4, 15, &Slow);

  // Unbiased exponent in [-16382, +16383].
  LoadConstant(i32, TMP4, 0x3FFF);
  sub(i32, TMP3, TMP3, TMP4);
  (void)cbz(i32, TMP3, &Zero);

  sxtw(TMP3, TMP3.W());
  asr(i64, TMP4, TMP3, 63);
  eor(i64, TMP1, TMP3, TMP4);
  sub(i64, TMP1, TMP1, TMP4);
  clz(i64, TMP2, TMP1);
  lslv(i64, TMP1, TMP1, TMP2);
  LoadConstant(i32, TMP3, 0x403E);
  sub(i32, TMP3, TMP3, TMP2);
  and_(i32, TMP4, TMP4, 0x8000);
  orr(i32, TMP3, TMP3, TMP4);
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
  ret();

  (void)Bind(&Zero);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80XTRACT_EXP, FABI_F80_I16_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80XtractSig() {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel Slow;

  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  (void)tbz(TMP1, 63, &Slow);
  ubfx(i32, TMP3, TMP2, 0, 15);
  (void)cbz(i32, TMP3, &Slow);
  add(i32, TMP4, TMP3, 1);
  (void)tbnz(TMP4, 15, &Slow);

  and_(i32, TMP2, TMP2, 0x8000);
  orr(i32, TMP2, TMP2, 0x3FFF);
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ret();

  (void)Bind(&Slow);
  EmitF80Fallback(Core::OPINDEX_F80XTRACT_SIG, FABI_F80_I16_F80_PTR);
  return Address;
}

uint64_t Dispatcher::EmitF80Fprem(bool Nearest) {
  const auto Address = GetCursorAddress<uint64_t>();
  const ARMEmitter::Register LR = ARMEmitter::Reg::r30;
  const ARMEmitter::Register Tmp5 = GeneralRegisters[0];
  const ARMEmitter::Register Tmp6 = GeneralRegisters[1];

  ARMEmitter::ForwardLabel NotNormalX, DistNeg1, DistNeg1Flip, FinalStep, Loop32Corrected, FinalCorrected;
  ARMEmitter::ForwardLabel NearestFlip, NearestDone, ReturnZero, SlowRestoreFrame;
  ARMEmitter::BiDirectionalLabel Slow, ReturnXZeroQ, Loop32, LoopDone, NormalizeAndPack, StoreFlagsAndPack;

  // Early zero-spill validation: require normal y and normal (or +/-0.0) x.
  fmov(i64, TMP1, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  fmov(i64, TMP2, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
  (void)tbz(TMP2, 63, &Slow);
  (void)tbz(TMP1, 63, &NotNormalX);
  ubfx(i32, TMP1, TMP3, 0, 15);
  (void)cbz(i32, TMP1, &Slow);
  add(i32, TMP3, TMP1, 1);
  (void)tbnz(TMP3, 15, &Slow);
  ubfx(i32, TMP2, TMP4, 0, 15);
  (void)cbz(i32, TMP2, &Slow);
  add(i32, TMP3, TMP2, 1);
  (void)tbnz(TMP3, 15, &Slow);

  // Distance = Exp_x - Exp_y. Fast zero-spill exit when |x| < |y| (or |x| < |y| / 2 for FPREM1).
  sub(i32, TMP3, TMP1, TMP2);
  if (Nearest) {
    add(i32, TMP4, TMP3, 1);
    (void)tbnz(TMP4, 31, &ReturnXZeroQ);
  } else {
    (void)tbnz(TMP3, 31, &ReturnXZeroQ);
  }

  // Push frame; VTMP1, VTMP2, and STATE->flags stay untouched until guaranteed no fallback.
  stp<ARMEmitter::IndexType::PRE>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, -FrameSize);
  mrs(LR, ARMEmitter::SystemRegister::NZCV);
  stp<ARMEmitter::IndexType::OFFSET>(Tmp6.X(), LR.X(), ARMEmitter::Reg::rsp, 16);

  fmov(i64, TMP1, VTMP1.D()); // Rest = Sig_x
  fmov(i64, Tmp5, VTMP2.D()); // Sig_y
  if (Nearest) {
    (void)tbnz(TMP3, 31, &DistNeg1);
  }

  // Distance >= 0: initial 1-bit reduction, then 32-bit digit long division matching X87Math::FPREM.
  subs(i64, TMP2, TMP1, Tmp5);
  csel(i64, TMP1, TMP2, TMP1, ARMEmitter::Condition::CC_HS);
  cset(i64, Tmp6, ARMEmitter::Condition::CC_HS);
  (void)cbz(i32, TMP3, &LoopDone);

  (void)Bind(&Loop32);
  cmp(i32, TMP3, 32);
  (void)b(ARMEmitter::Condition::CC_LT, &FinalStep);
  lsr(i64, TMP2, Tmp5, 32);
  udiv(i64, LR, TMP1, TMP2);
  mul(i64, TMP4, LR, Tmp5);
  lsl(i64, TMP2, TMP1, 32);
  subs(i64, TMP2, TMP2, TMP4);
  umulh(TMP4, LR.X(), Tmp5.X());
  lsr(i64, TMP1, TMP1, 32);
  sbc(i64, TMP1, TMP1, TMP4);
  // Digit estimate is at most 2 too large.
  (void)tbz(TMP1, 63, &Loop32Corrected);
  adds(i64, TMP2, TMP2, Tmp5);
  adc(i64, TMP1, TMP1, ARMEmitter::Reg::zr);
  sub(i64, LR, LR, 1);
  (void)tbz(TMP1, 63, &Loop32Corrected);
  add(i64, TMP2, TMP2, Tmp5);
  sub(i64, LR, LR, 1);
  (void)Bind(&Loop32Corrected);
  mov(i64, TMP1, TMP2);
  add(i64, Tmp6, LR, Tmp6, LSL, 32);
  sub(i32, TMP3, TMP3, 32);
  (void)cbnz(i32, TMP3, &Loop32);
  (void)b(&LoopDone);

  // Final partial step: 1 <= TMP3 (Bits) <= 31.
  (void)Bind(&FinalStep);
  LoadConstant(i32, TMP2, 32);
  sub(i32, TMP2, TMP2, TMP3);
  lsrv(i64, TMP2, TMP1, TMP2);
  lsr(i64, TMP4, Tmp5, 32);
  udiv(i64, LR, TMP2, TMP4);
  lslv(i64, Tmp6, Tmp6, TMP3);
  lslv(i64, TMP2, TMP1, TMP3);
  neg(i32, TMP3, TMP3);
  lsrv(i64, TMP1, TMP1, TMP3);
  mul(i64, TMP4, LR, Tmp5);
  subs(i64, TMP2, TMP2, TMP4);
  umulh(TMP4, LR.X(), Tmp5.X());
  sbc(i64, TMP1, TMP1, TMP4);
  (void)tbz(TMP1, 63, &FinalCorrected);
  adds(i64, TMP2, TMP2, Tmp5);
  adc(i64, TMP1, TMP1, ARMEmitter::Reg::zr);
  sub(i64, LR, LR, 1);
  (void)tbz(TMP1, 63, &FinalCorrected);
  add(i64, TMP2, TMP2, Tmp5);
  sub(i64, LR, LR, 1);
  (void)Bind(&FinalCorrected);
  mov(i64, TMP1, TMP2);
  add(i64, Tmp6, Tmp6, LR);

  (void)Bind(&LoopDone);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP2, 4);
  and_(i32, TMP3, TMP3, 0x8000);
  ubfx(i32, TMP2, TMP2, 0, 15);
  orr(i32, TMP2, TMP2, TMP3);

  if (Nearest) {
    sub(i64, TMP3, Tmp5, TMP1);
    cmp(i64, TMP1, TMP3);
    (void)b(ARMEmitter::Condition::CC_LO, &NearestDone);
    (void)b(ARMEmitter::Condition::CC_HI, &NearestFlip);
    (void)tbz(Tmp6, 0, &NearestDone);
    (void)Bind(&NearestFlip);
    mov(i64, TMP1, TMP3);
    add(i64, Tmp6, Tmp6, 1);
    eor(i32, TMP2, TMP2, 0x8000);
    (void)Bind(&NearestDone);
  }
  (void)cbz(i64, TMP1, &ReturnZero);

  // Normalize non-zero remainder; if it underflows to a denormal, fall back cleanly.
  (void)Bind(&NormalizeAndPack);
  clz(i64, TMP3, TMP1);
  ubfx(i32, TMP4, TMP2, 0, 15);
  sub(i32, TMP4, TMP4, TMP3);
  cmp(i32, TMP4, 1);
  (void)b(ARMEmitter::Condition::CC_LT, &SlowRestoreFrame);
  lslv(i64, TMP1, TMP1, TMP3);
  and_(i32, TMP2, TMP2, 0x8000);
  orr(i32, TMP2, TMP2, TMP4);

  (void)Bind(&StoreFlagsAndPack);
  ubfx(i32, TMP3, Tmp6, 2, 1);
  strb(TMP3, STATE, X87FlagC0Offset);
  ubfx(i32, TMP3, Tmp6, 1, 1);
  strb(TMP3, STATE, X87FlagC3Offset);
  and_(i32, TMP3, Tmp6, 1);
  strb(TMP3, STATE, X87FlagC1Offset);
  fmov(i64, VTMP1.D(), TMP1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ldp<ARMEmitter::IndexType::OFFSET>(Tmp6.X(), LR.X(), ARMEmitter::Reg::rsp, 16);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  ret();

  (void)Bind(&ReturnZero);
  and_(i32, TMP2, TMP2, 0x8000);
  (void)b(&StoreFlagsAndPack);

  if (Nearest) {
    // Distance == -1: |x| in [|y|/2, |y|). Only flip when Sig_x > Sig_y (strictly > |y|/2).
    (void)Bind(&DistNeg1);
    cmp(i64, TMP1, Tmp5);
    (void)b(ARMEmitter::Condition::CC_HI, &DistNeg1Flip);
    ldp<ARMEmitter::IndexType::OFFSET>(Tmp6.X(), LR.X(), ARMEmitter::Reg::rsp, 16);
    msr(ARMEmitter::SystemRegister::NZCV, LR);
    ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
    (void)b(&ReturnXZeroQ);

    (void)Bind(&DistNeg1Flip);
    sub(i64, TMP1, TMP1, Tmp5);
    sub(i64, TMP1, Tmp5, TMP1);
    LoadConstant(i64, Tmp6, 1);
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
    eor(i32, TMP2, TMP2, 0x8000);
    (void)b(&NormalizeAndPack);
  }

  // +/-0.0 % normal y -> +/-0.0 with Q = 0.
  (void)Bind(&NotNormalX);
  ubfx(i32, TMP2, TMP3, 0, 15);
  orr(i64, TMP1, TMP1, TMP2);
  (void)cbnz(i64, TMP1, &Slow);
  ubfx(i32, TMP2, TMP4, 0, 15);
  (void)cbz(i32, TMP2, &Slow);
  add(i32, TMP2, TMP2, 1);
  (void)tbnz(TMP2, 15, &Slow);

  (void)Bind(&ReturnXZeroQ);
  strb(ARMEmitter::Reg::zr, STATE, X87FlagC0Offset);
  strb(ARMEmitter::Reg::zr, STATE, X87FlagC3Offset);
  strb(ARMEmitter::Reg::zr, STATE, X87FlagC1Offset);
  umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
  fmov(VTMP1.D(), VTMP1.D());
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
  ret();

  (void)Bind(&SlowRestoreFrame);
  ldp<ARMEmitter::IndexType::OFFSET>(Tmp6.X(), LR.X(), ARMEmitter::Reg::rsp, 16);
  msr(ARMEmitter::SystemRegister::NZCV, LR);
  ldp<ARMEmitter::IndexType::POST>(LR.X(), Tmp5.X(), ARMEmitter::Reg::rsp, FrameSize);
  (void)Bind(&Slow);
  EmitF80Fallback(Nearest ? Core::OPINDEX_F80FPREM1 : Core::OPINDEX_F80FPREM, FABI_F80_I16_F80_F80_PTR);
  return Address;
}

void Dispatcher::EmitF80Handlers() {
  const auto Set = [this](FEXCore::Core::FallbackHandlerIndex Index, auto&& EmitFn) {
    Align16B();
    F80Handlers.emplace_back(Index, EmitFn());
  };

  Set(Core::OPINDEX_F80ADD, [this] { return EmitF80AddSub(false); });
  Set(Core::OPINDEX_F80SUB, [this] { return EmitF80AddSub(true); });
  Set(Core::OPINDEX_F80MUL, [this] { return EmitF80Mul(); });
  Set(Core::OPINDEX_F80DIV, [this] { return EmitF80Div(); });
  Set(Core::OPINDEX_F80CMP, [this] { return EmitF80Cmp(); });
  Set(Core::OPINDEX_F80CVT_4, [this] { return EmitF80ToFloat(false); });
  Set(Core::OPINDEX_F80CVT_8, [this] { return EmitF80ToFloat(true); });
  Set(Core::OPINDEX_F80ROUND, [this] { return EmitF80Round(); });
  Set(Core::OPINDEX_F80SQRT, [this] { return EmitF80Sqrt(); });
  Set(Core::OPINDEX_F80SCALE, [this] { return EmitF80Scale(); });
  Set(Core::OPINDEX_F80XTRACT_EXP, [this] { return EmitF80XtractExp(); });
  Set(Core::OPINDEX_F80XTRACT_SIG, [this] { return EmitF80XtractSig(); });
  Set(Core::OPINDEX_F80FPREM, [this] { return EmitF80Fprem(false); });
  Set(Core::OPINDEX_F80FPREM1, [this] { return EmitF80Fprem(true); });

  const auto SetInt = [&](uint32_t Bits, bool Truncate, FEXCore::Core::FallbackHandlerIndex Index, FallbackABI ABI) {
    Set(Index, [&] { return EmitF80ToInt(Bits, Truncate, Index, ABI); });
  };
  SetInt(16, false, Core::OPINDEX_F80CVTINT_2, FABI_I16_I16_F80_PTR);
  SetInt(32, false, Core::OPINDEX_F80CVTINT_4, FABI_I32_I16_F80_PTR);
  SetInt(64, false, Core::OPINDEX_F80CVTINT_8, FABI_I64_I16_F80_PTR);
  SetInt(16, true, Core::OPINDEX_F80CVTINT_TRUNC2, FABI_I16_I16_F80_PTR);
  SetInt(32, true, Core::OPINDEX_F80CVTINT_TRUNC4, FABI_I32_I16_F80_PTR);
  SetInt(64, true, Core::OPINDEX_F80CVTINT_TRUNC8, FABI_I64_I16_F80_PTR);

  // Full native SWAR FBLD (OP_F80BCDLOAD): zero loops, zero spills, zero NZCV clobbers, bit-exact for all 2^80 inputs.
  Set(Core::OPINDEX_F80BCDLOAD, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel ReturnZero;

    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);

    // Bytes 0..7: b = 16*hi + lo -> 10*hi + lo = b - 6*hi (max 165 <= 255, zero inter-byte carry even for A..F nibbles).
    lsr(i64, TMP3, TMP1, 4);
    and_(i64, TMP3, TMP3, 0x0F0F'0F0F'0F0F'0F0FULL);
    sub(i64, TMP1, TMP1, TMP3, LSL, 2);
    sub(i64, TMP1, TMP1, TMP3, LSL, 1);

    // Adjacent bytes -> 16-bit lanes: d_{2k+1} * 100 + d_{2k} (max 16665 < 2^16).
    and_(i64, TMP3, TMP1, 0x00FF'00FF'00FF'00FFULL);
    lsr(i64, TMP1, TMP1, 8);
    and_(i64, TMP1, TMP1, 0x00FF'00FF'00FF'00FFULL);
    LoadConstant(i64, TMP4, 100);
    madd(i64, TMP1, TMP1, TMP4, TMP3);

    // Adjacent 16-bit lanes -> 32-bit lanes: w_{2k+1} * 10000 + w_{2k} (max 166666665 < 2^32).
    and_(i64, TMP3, TMP1, 0x0000'FFFF'0000'FFFFULL);
    lsr(i64, TMP1, TMP1, 16);
    and_(i64, TMP1, TMP1, 0x0000'FFFF'0000'FFFFULL);
    LoadConstant(i64, TMP4, 10000);
    madd(i64, TMP1, TMP1, TMP4, TMP3);

    // Adjacent 32-bit lanes -> 64-bit integer: hi32 * 10^8 + lo32.
    ubfx(i64, TMP3, TMP1, 0, 32);
    lsr(i64, TMP1, TMP1, 32);
    LoadConstant(i64, TMP4, 100'000'000ULL);
    madd(i64, TMP1, TMP1, TMP4, TMP3);

    // Add byte 8 * 10^16.
    and_(i32, TMP3, TMP2, 0xFF);
    lsr(i32, TMP4, TMP3, 4);
    sub(i32, TMP3, TMP3, TMP4, LSL, 2);
    sub(i32, TMP3, TMP3, TMP4, LSL, 1);
    LoadConstant(i64, TMP4, 10'000'000'000'000'000ULL);
    madd(i64, TMP1, TMP3, TMP4, TMP1);

    and_(i32, TMP2, TMP2, 0x8000);
    (void)cbz(i64, TMP1, &ReturnZero);
    clz(i64, TMP3, TMP1);
    lslv(i64, TMP1, TMP1, TMP3);
    LoadConstant(i32, TMP4, 0x403E);
    sub(i32, TMP4, TMP4, TMP3);
    orr(i32, TMP4, TMP4, TMP2);
    fmov(i64, VTMP1.D(), TMP1);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP4);
    ret();

    (void)Bind(&ReturnZero);
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    ret();
    return Address;
  });

  // Native SWAR FBSTP (OP_F80BCDSTORE) for normal |x| < 10^18 and +/-0.0 across all 4 rounding modes (zero spills, zero NZCV clobbers).
  Set(Core::OPINDEX_F80BCDSTORE, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel NotNormal, SmallFrac, SmallDirected, DirectedRound;
    ARMEmitter::BiDirectionalLabel Slow, HaveInt, ReturnOneBCD, ReturnZeroBCD;

    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
    ubfx(i32, TMP3, TMP2, 0, 15);
    (void)tbz(TMP1, 63, &NotNormal);
    (void)cbz(i32, TMP3, &Slow);

    // Shift = 0x403E - Exp:
    //   Shift < 4  (|x| >= 2^60 > 10^18, Inf, NaN): Slow
    //   4 <= Shift <= 63 (1 <= |x| < 2^60): round to uint64_t, check < 10^18
    //   Shift >= 64 (0 < |x| < 1): rounds to 0 or 1
    LoadConstant(i32, TMP4, 0x403E);
    sub(i32, TMP3, TMP4, TMP3);
    sub(i32, TMP4, TMP3, 4);
    (void)tbnz(TMP4, 31, &Slow);
    lsr(i32, TMP4, TMP3, 6);
    (void)cbnz(i32, TMP4, &SmallFrac);

    neg(i32, TMP4, TMP3);
    lslv(i64, TMP4, TMP1, TMP4);
    lsrv(i64, TMP1, TMP1, TMP3);
    ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    ubfx(i32, TMP3, TMP3, 10, 2);
    (void)cbnz(i32, TMP3, &DirectedRound);
    EmitF80RoundNearest(TMP1, TMP4, TMP3);

    (void)Bind(&HaveInt);
    // Reject N >= 10^18 (N <= 2^60 so N - 10^18 has bit 63 set iff N < 10^18).
    LoadConstant(i64, TMP4, 1'000'000'000'000'000'000ULL);
    sub(i64, TMP3, TMP1, TMP4);
    (void)tbz(TMP3, 63, &Slow);
    (void)cbz(i64, TMP1, &ReturnZeroBCD);

    // Point of no return: encode uint64_t N in [1, 10^18 - 1] via SWAR base-100 -> packed BCD.
    // Exact reciprocal division by 10^16: q = (N * 0xE69594BEC44DE15C >> 64) >> 53 (exact for all N < 2.365e19).
    LoadConstant(i64, TMP4, 0xE695'94BE'C44D'E15CULL);
    umulh(TMP3, TMP1, TMP4);
    lsr(i64, TMP3, TMP3, 53);
    LoadConstant(i64, TMP4, 10'000'000'000'000'000ULL);
    msub(i64, TMP1, TMP3, TMP4, TMP1);
    LoadConstant(i32, TMP4, 205);
    mul(i32, TMP4, TMP3, TMP4);
    lsr(i32, TMP4, TMP4, 11);
    add(i32, TMP3, TMP3, TMP4, LSL, 2);
    add(i32, TMP3, TMP3, TMP4, LSL, 1);
    and_(i32, TMP2, TMP2, 0x8000);
    orr(i32, TMP2, TMP2, TMP3);
    fmov(i32, VTMP2.S(), TMP2); // Stash (b9 << 8) | b8.

    // Exact reciprocal division by 10^8: q = (N_lo16 * 0xABCC77118461CEFD >> 64) >> 26 (exact for all N < 1.413e21).
    LoadConstant(i64, TMP4, 0xABCC'7711'8461'CEFDULL);
    umulh(TMP2, TMP1, TMP4);
    lsr(i64, TMP2, TMP2, 26); // Hi8
    LoadConstant(i64, TMP4, 100'000'000ULL);
    msub(i64, TMP1, TMP2, TMP4, TMP1); // Lo8

    LoadConstant(i64, TMP4, 0xD1B71759ULL);
    mul(i64, TMP3, TMP2, TMP4);
    lsr(i64, TMP3, TMP3, 45); // w3 = Hi8 / 10000
    mul(i64, TMP4, TMP1, TMP4);
    lsr(i64, TMP4, TMP4, 45); // w1 = Lo8 / 10000
    orr(i64, TMP3, TMP4, TMP3, LSL, 32);
    orr(i64, TMP1, TMP1, TMP2, LSL, 32); // (Hi8 << 32) | Lo8
    mov(i64, TMP2, TMP3);                // P1 = (w3 << 32) | w1
    LoadConstant(i64, TMP4, 10000);
    msub(i64, TMP1, TMP2, TMP4, TMP1); // P0 = (w2 << 32) | w0

    // 2-lane SWAR div100 on P0 (TMP1) and P1 (TMP2).
    LoadConstant(i64, TMP4, 5243);
    mul(i64, TMP3, TMP1, TMP4);
    lsr(i64, TMP3, TMP3, 19);
    and_(i64, TMP3, TMP3, 0x0000'00FF'0000'00FFULL); // q0 = (b5 << 32) | b1
    mul(i64, TMP4, TMP2, TMP4);
    lsr(i64, TMP4, TMP4, 19);
    and_(i64, TMP4, TMP4, 0x0000'00FF'0000'00FFULL); // q1 = (b7 << 32) | b3
    orr(i64, TMP4, TMP3, TMP4, LSL, 16);
    fmov(i64, VTMP1.D(), TMP4); // O = (b7<<48)|(b5<<32)|(b3<<16)|b1

    LoadConstant(i64, TMP4, 100);
    msub(i64, TMP1, TMP3, TMP4, TMP1); // r0 = (b4 << 32) | b0
    fmov(i64, TMP3, VTMP1.D());
    lsr(i64, TMP3, TMP3, 16);
    and_(i64, TMP3, TMP3, 0x0000'00FF'0000'00FFULL); // q1
    msub(i64, TMP2, TMP3, TMP4, TMP2);               // r1 = (b6 << 32) | b2
    orr(i64, TMP1, TMP1, TMP2, LSL, 16);             // E = (b6<<48)|(b4<<32)|(b2<<16)|b0

    // 4-lane 16-bit SWAR base-100 -> packed BCD on E and O.
    LoadConstant(i64, TMP4, 205);
    mul(i64, TMP3, TMP1, TMP4);
    lsr(i64, TMP3, TMP3, 11);
    and_(i64, TMP3, TMP3, 0x000F'000F'000F'000FULL);
    add(i64, TMP1, TMP1, TMP3, LSL, 2);
    add(i64, TMP1, TMP1, TMP3, LSL, 1);

    fmov(i64, TMP2, VTMP1.D());
    mul(i64, TMP3, TMP2, TMP4);
    lsr(i64, TMP3, TMP3, 11);
    and_(i64, TMP3, TMP3, 0x000F'000F'000F'000FULL);
    add(i64, TMP2, TMP2, TMP3, LSL, 2);
    add(i64, TMP2, TMP2, TMP3, LSL, 1);

    orr(i64, TMP1, TMP1, TMP2, LSL, 8);
    fmov(i32, TMP2, VTMP2.S());
    fmov(i64, VTMP1.D(), TMP1);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    ret();

    (void)Bind(&DirectedRound);
    add(i32, TMP3, TMP3, TMP2, LSR, 15);
    eor(i32, TMP3, TMP3, 2);
    (void)cbnz(i32, TMP3, &HaveInt);
    neg(i64, TMP3, TMP4);
    orr(i64, TMP4, TMP4, TMP3);
    add(i64, TMP1, TMP1, TMP4, LSR, 63);
    (void)b(&HaveInt);

    // 0 < |x| < 1 (Shift >= 64): rounds to 0 or 1 while preserving input sign in BCD[9].
    (void)Bind(&SmallFrac);
    ldrh(TMP4, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    ubfx(i32, TMP4, TMP4, 10, 2);
    (void)cbnz(i32, TMP4, &SmallDirected);
    eor(i32, TMP3, TMP3, 64);
    (void)cbnz(i32, TMP3, &ReturnZeroBCD);
    lsl(i64, TMP1, TMP1, 1);
    (void)cbz(i64, TMP1, &ReturnZeroBCD);

    (void)Bind(&ReturnOneBCD);
    LoadConstant(i64, TMP1, 1);
    and_(i32, TMP2, TMP2, 0x8000);
    fmov(i64, VTMP1.D(), TMP1);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    ret();

    (void)Bind(&SmallDirected);
    add(i32, TMP4, TMP4, TMP2, LSR, 15);
    eor(i32, TMP4, TMP4, 2);
    (void)cbz(i32, TMP4, &ReturnOneBCD);

    (void)Bind(&ReturnZeroBCD);
    and_(i32, TMP2, TMP2, 0x8000);
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    ret();

    (void)Bind(&NotNormal);
    orr(i64, TMP1, TMP1, TMP3);
    (void)cbnz(i64, TMP1, &Slow);
    (void)b(&ReturnZeroBCD);

    (void)Bind(&Slow);
    EmitF80Fallback(Core::OPINDEX_F80BCDSTORE, FABI_F80_I16_F80_PTR);
    return Address;
  });

  // Zero-spill exact-identity native fast wrappers for the F80 transcendentals.
  const auto EmitZeroPreservingUnary = [&](Core::FallbackHandlerIndex Index) {
    return [this, Index] {
      const auto Address = GetCursorAddress<uint64_t>();
      ARMEmitter::ForwardLabel Slow;
      fmov(i64, TMP1, VTMP1.D());
      umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
      ubfx(i32, TMP3, TMP2, 0, 15);
      orr(i64, TMP1, TMP1, TMP3);
      (void)cbnz(i64, TMP1, &Slow);
      movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
      ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
      ret();

      (void)Bind(&Slow);
      EmitF80Fallback(Index, FABI_F80_I16_F80_PTR);
      return Address;
    };
  };
  Set(Core::OPINDEX_F80SIN, EmitZeroPreservingUnary(Core::OPINDEX_F80SIN));
  Set(Core::OPINDEX_F80TAN, EmitZeroPreservingUnary(Core::OPINDEX_F80TAN));

  Set(Core::OPINDEX_F80COS, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel Slow;
    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
    ubfx(i32, TMP3, TMP2, 0, 15);
    orr(i64, TMP1, TMP1, TMP3);
    (void)cbnz(i64, TMP1, &Slow);
    LoadConstant(i64, TMP1, IntegerBit);
    LoadConstant(i32, TMP2, 0x3FFF);
    fmov(i64, VTMP1.D(), TMP1);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    ret();

    (void)Bind(&Slow);
    EmitF80Fallback(Core::OPINDEX_F80COS, FABI_F80_I16_F80_PTR);
    return Address;
  });

  Set(Core::OPINDEX_F80SINCOS, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel Slow;
    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
    ubfx(i32, TMP3, TMP2, 0, 15);
    orr(i64, TMP1, TMP1, TMP3);
    (void)cbnz(i64, TMP1, &Slow);
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    LoadConstant(i64, TMP1, IntegerBit);
    LoadConstant(i32, TMP2, 0x3FFF);
    fmov(i64, VTMP2.D(), TMP1);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP2, 4, TMP2);
    ret();

    (void)Bind(&Slow);
    EmitF80Fallback(Core::OPINDEX_F80SINCOS, FABI_F80x2_I16_F80_PTR);
    return Address;
  });

  Set(Core::OPINDEX_F80F2XM1, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel ReturnZero, Slow;
    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP2, VTMP1, 4);
    ubfx(i32, TMP3, TMP2, 0, 15);
    orr(i64, TMP4, TMP1, TMP3);
    (void)cbz(i64, TMP4, &ReturnZero);
    // Exact identities: +1.0 -> +1.0, -1.0 -> -0.5 (SignExp = SignExp - Sign).
    LoadConstant(i64, TMP4, IntegerBit);
    eor(i64, TMP1, TMP1, TMP4);
    eor(i32, TMP3, TMP3, 0x3FFF);
    orr(i64, TMP1, TMP1, TMP3);
    (void)cbnz(i64, TMP1, &Slow);
    sub(i32, TMP2, TMP2, TMP2, LSR, 15);
    fmov(VTMP1.D(), VTMP1.D());
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    ret();

    (void)Bind(&ReturnZero);
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP2);
    ret();

    (void)Bind(&Slow);
    EmitF80Fallback(Core::OPINDEX_F80F2XM1, FABI_F80_I16_F80_PTR);
    return Address;
  });

  // FYL2X(VTMP1 = x = ST0, VTMP2 = y = ST1): fast identities for x in {0.5, 1.0, 2.0} or y == +/-0.0.
  Set(Core::OPINDEX_F80FYL2X, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel CheckYZero, CheckYNormalOrZero, Pow2NotOne, ReturnNegY, ReturnZeroY;
    ARMEmitter::BiDirectionalLabel Slow, ReturnZeroSign;

    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
    // Require positive normal x (Sign_x == 0, Exp_x in [1, 0x7FFE], Sig_x[63] == 1).
    (void)tbz(TMP1, 63, &Slow);
    (void)tbnz(TMP3, 15, &Slow);
    (void)cbz(i32, TMP3, &Slow);
    add(i32, TMP4, TMP3, 1);
    (void)tbnz(TMP4, 15, &Slow);

    // Check exact powers of two x in {0.5, 1.0, 2.0}: Sig_x == 1ULL << 63 && (Exp_x - 0x3FFE) <= 2.
    lsl(i64, TMP1, TMP1, 1);
    (void)cbnz(i64, TMP1, &CheckYZero);
    sub(i32, TMP1, TMP3, 0x3000);
    sub(i32, TMP1, TMP1, 0xFFE);
    lsr(i32, TMP4, TMP1, 2);
    (void)cbnz(i32, TMP4, &CheckYZero);
    eor(i32, TMP4, TMP1, 3);
    (void)cbz(i32, TMP4, &CheckYZero);

    // TMP1 is 0 (x=0.5), 1 (x=1.0), or 2 (x=2.0). Validate y is normal or +/-0.0.
    fmov(i64, TMP2, VTMP2.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
    (void)tbz(TMP2, 63, &CheckYNormalOrZero);
    ubfx(i32, TMP3, TMP4, 0, 15);
    (void)cbz(i32, TMP3, &Slow);
    add(i32, TMP3, TMP3, 1);
    (void)tbnz(TMP3, 15, &Slow);
    (void)b(&Pow2NotOne);

    (void)Bind(&CheckYNormalOrZero);
    ubfx(i32, TMP3, TMP4, 0, 15);
    orr(i64, TMP3, TMP3, TMP2);
    (void)cbnz(i64, TMP3, &Slow);

    (void)Bind(&Pow2NotOne);
    eor(i32, TMP3, TMP1, 1);
    (void)cbz(i32, TMP3, &ReturnZeroY);
    (void)cbz(i32, TMP1, &ReturnNegY);
    // x == 2.0 -> y.
    fmov(i64, VTMP1.D(), TMP2);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP4);
    ret();

    (void)Bind(&ReturnNegY);
    // x == 0.5 -> -y.
    eor(i32, TMP4, TMP4, 0x8000);
    fmov(i64, VTMP1.D(), TMP2);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP4);
    ret();

    (void)Bind(&ReturnZeroY);
    and_(i32, TMP4, TMP4, 0x8000);
    (void)b(&ReturnZeroSign);

    // Positive normal x, check if y == +/-0.0 -> Zero(Sign_y ^ (Exp_x < 0x3FFF)).
    (void)Bind(&CheckYZero);
    fmov(i64, TMP2, VTMP2.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
    ubfx(i32, TMP1, TMP4, 0, 15);
    orr(i64, TMP1, TMP1, TMP2);
    (void)cbnz(i64, TMP1, &Slow);
    sub(i32, TMP3, TMP3, 0x3000);
    sub(i32, TMP3, TMP3, 0xFFF);
    lsr(i32, TMP3, TMP3, 31);
    eor(i32, TMP4, TMP4, TMP3, LSL, 15);
    and_(i32, TMP4, TMP4, 0x8000);

    (void)Bind(&ReturnZeroSign);
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP4);
    ret();

    (void)Bind(&Slow);
    EmitF80Fallback(Core::OPINDEX_F80FYL2X, FABI_F80_I16_F80_F80_PTR);
    return Address;
  });

  // FYL2XP1(VTMP1 = x = ST0, VTMP2 = y = ST1): fast identities when x == +/-0.0 or y == +/-0.0 with finite normal/zero peer.
  Set(Core::OPINDEX_F80FYL2XP1, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel CheckYZero, XZeroCheckY;
    ARMEmitter::BiDirectionalLabel Slow, ReturnZeroXOR;

    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
    fmov(i64, TMP2, VTMP2.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);

    // Check x == +/-0.0.
    ubfx(i32, TMP1, TMP3, 0, 15);
    (void)cbnz(i32, TMP1, &CheckYZero);
    fmov(i64, TMP1, VTMP1.D());
    (void)cbnz(i64, TMP1, &Slow);
    // x == +/-0.0: require y normal or +/-0.0.
    (void)tbz(TMP2, 63, &XZeroCheckY);
    ubfx(i32, TMP1, TMP4, 0, 15);
    (void)cbz(i32, TMP1, &Slow);
    add(i32, TMP1, TMP1, 1);
    (void)tbnz(TMP1, 15, &Slow);
    (void)b(&ReturnZeroXOR);

    (void)Bind(&XZeroCheckY);
    ubfx(i32, TMP1, TMP4, 0, 15);
    orr(i64, TMP1, TMP1, TMP2);
    (void)cbnz(i64, TMP1, &Slow);
    (void)b(&ReturnZeroXOR);

    // x has non-zero exponent; check y == +/-0.0 with finite normal x > -1.0 (x <= -1.0 gives NaN/Inf).
    (void)Bind(&CheckYZero);
    ubfx(i32, TMP1, TMP4, 0, 15);
    orr(i64, TMP1, TMP1, TMP2);
    (void)cbnz(i64, TMP1, &Slow);
    fmov(i64, TMP1, VTMP1.D());
    (void)tbz(TMP1, 63, &Slow);
    ubfx(i32, TMP1, TMP3, 0, 15);
    add(i32, TMP2, TMP1, 1);
    (void)tbnz(TMP2, 15, &Slow);
    (void)tbz(TMP3, 15, &ReturnZeroXOR);
    sub(i32, TMP1, TMP1, 0x3000);
    sub(i32, TMP1, TMP1, 0xFFF);
    (void)tbz(TMP1, 31, &Slow);

    (void)Bind(&ReturnZeroXOR);
    eor(i32, TMP3, TMP3, TMP4);
    and_(i32, TMP3, TMP3, 0x8000);
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
    ret();

    (void)Bind(&Slow);
    EmitF80Fallback(Core::OPINDEX_F80FYL2XP1, FABI_F80_I16_F80_F80_PTR);
    return Address;
  });

  // FPATAN(VTMP1 = y = ST1, VTMP2 = x = ST0): fast identity when y == +/-0.0 and x is +0.0 or positive normal.
  Set(Core::OPINDEX_F80ATAN, [this] {
    const auto Address = GetCursorAddress<uint64_t>();
    ARMEmitter::ForwardLabel CheckXZero, ReturnZeroY, Slow;

    fmov(i64, TMP1, VTMP1.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP3, VTMP1, 4);
    ubfx(i32, TMP2, TMP3, 0, 15);
    orr(i64, TMP1, TMP1, TMP2);
    (void)cbnz(i64, TMP1, &Slow);

    // y == +/-0.0: require x non-negative normal or +0.0.
    fmov(i64, TMP2, VTMP2.D());
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP4, VTMP2, 4);
    (void)tbnz(TMP4, 15, &Slow);
    (void)tbz(TMP2, 63, &CheckXZero);
    (void)cbz(i32, TMP4, &Slow);
    add(i32, TMP1, TMP4, 1);
    (void)tbnz(TMP1, 15, &Slow);
    (void)b(&ReturnZeroY);

    (void)Bind(&CheckXZero);
    orr(i64, TMP1, TMP2, TMP4);
    (void)cbnz(i64, TMP1, &Slow);

    (void)Bind(&ReturnZeroY);
    and_(i32, TMP3, TMP3, 0x8000);
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP3);
    ret();

    (void)Bind(&Slow);
    EmitF80Fallback(Core::OPINDEX_F80ATAN, FABI_F80_I16_F80_F80_PTR);
    return Address;
  });
}
} // namespace FEXCore::CPU
