// SPDX-License-Identifier: MIT
#pragma once

// The transcendental functions of the x87 for normal numbers, with integers of 128 bits.
//
// Each function calculates its result with about 80 correct bits or more, and gives up if that isn't enough to know how the 64 bits of the
// x87 are rounded, or if the operands or the result are special. The caller then has to use the slow way. No floating point is involved
// that could change a result, so the rounding mode and flush-to-zero of the guest's SSE state don't matter.
//
// Comments use Qn for a fixed-point number with n fractional bits.

#include "Common/SoftFloat.h"
#include "Common/X87MathTables.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <utility>

namespace FEXCore::X87Math {
// (-1)^Sign * Mantissa * 2^(Exponent - 127), the highest bit of the mantissa is set.
struct Unrounded {
  Uint128 Mantissa;
  int32_t Exponent;
  bool Sign;
  // The mantissa may be too small or too large by this. Zero means that it is exact, or that it was moved to the right side of a number
  // where the rounding changes. Then it's rounded like the right one.
  uint64_t Error;
};

// The largest errors of the mantissas. The sums behind them are next to the polynomials, a relative error of 2^-n is up to 2^(128 - n) here.
constexpr uint64_t LogError = 1ULL << 45;  // The sum is 2^44.6, the largest error found was 2^42.3.
constexpr uint64_t ExpError = 1ULL << 43;  // 2^39.8, found 2^39.1
constexpr uint64_t AtanError = 1ULL << 41; // 2^38.3, found 2^37.8
constexpr uint64_t SinError = 1ULL << 43;  // 2^39.1, and 2^39.8 for the tangent, found 2^38.6

// Loads need fewer instructions than the up to four moves that the compiler takes for a constant that it knows.
template<typename T>
[[gnu::always_inline]]
inline const T& FromMemory(const T& Constants) {
  const T* Pointer = &Constants;
  __asm__("" : "+r"(Pointer));
  return *Pointer;
}

[[gnu::always_inline]]
inline uint64_t High(Uint128 Value) {
  return static_cast<uint64_t>(Value >> 64);
}

// Value of (a * b) >> 128, or up to 3 less.
[[gnu::always_inline]]
inline Uint128 MulHigh(Uint128 a, Uint128 b) {
  const uint64_t a0 = static_cast<uint64_t>(a), b0 = static_cast<uint64_t>(b);
  return Uint128 {High(a)} * High(b) + High(Uint128 {High(a)} * b0) + High(Uint128 {a0} * High(b));
}

// (a * b) >> 64
[[gnu::always_inline]]
inline Uint128 MulHigh(uint64_t a, Uint128 b) {
  return Uint128 {a} * High(b) + High(Uint128 {a} * static_cast<uint64_t>(b));
}

[[gnu::always_inline]]
inline int64_t MulHighSigned(int64_t a, int64_t b) {
#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__arm64ec__)) && (defined(__GNUC__) || defined(__clang__))
  // Emit SMULH directly so LLVM never lowers conditional-negated signed high multiplies into
  // 128-bit UMULH + ASR + MADD emulation sequences.
  int64_t Result;
  __asm__("smulh %0, %1, %2" : "=r"(Result) : "r"(a), "r"(b));
  return Result;
#else
  return static_cast<int64_t>((static_cast<__int128>(a) * b) >> 64);
#endif
}

[[gnu::always_inline]]
inline int CountLeadingZeros(Uint128 Value) {
  return High(Value) ? std::countl_zero(High(Value)) : 64 + std::countl_zero(static_cast<uint64_t>(Value));
}

// Moves the highest bit to the top, which can't be in the lower half. Returns the shift.
[[gnu::always_inline]]
inline int Normalize(Uint128* Value) {
  const int Shift = std::countl_zero(High(*Value));
  *Value <<= Shift & 63; // The compiler needs fewer instructions if it knows that the shift is short.
  return Shift;
}

// Value >> Shift for all shifts that aren't negative.
[[gnu::always_inline]]
inline Uint128 ShiftRight(Uint128 Value, uint32_t Shift) {
  return Shift < 128 ? Value >> Shift : 0;
}

// (-1)^Sign * Significand * 2^(Exponent - 63), the highest bit of the significand is set.
struct Operand {
  uint64_t Significand;
  int32_t Exponent;
  bool Sign;
};

// False for zero, infinity, NaN and the encodings that aren't numbers since the 387.
[[gnu::always_inline]]
inline bool Decode(Operand* Result, const X80SoftFloat& Value) {
  *Result = {.Significand = Value.Significand, .Exponent = Value.Top.Exponent - 16383, .Sign = static_cast<bool>(Value.Top.Sign)};
  if (static_cast<uint32_t>(Value.Top.Exponent - 1) >= 0x7FFE || !(Value.Significand >> 63)) [[unlikely]] {
    if (Value.Top.Exponent != 0 || Value.Significand == 0) {
      return false;
    }
    // Denormal numbers have the smallest exponent. The highest bit may be set too.
    const int Shift = std::countl_zero(Value.Significand);
    Result->Significand <<= Shift;
    Result->Exponent = -16382 - Shift;
  }
  return true;
}

// Rounds to 64 bits as the control word says. False if the error could change the result.
[[gnu::always_inline]]
inline bool Round(X80SoftFloat* Result, uint16_t FCW, Unrounded Value) {
  const uint32_t Mode = (FCW >> 10) & 3;
  const bool AwayFromZero = Mode == (Value.Sign ? 1 : 2);
  int32_t Exponent = Value.Exponent + 16383;
  if (Exponent <= 0) [[unlikely]] {
    // Fewer bits for denormal numbers. The lowest bit stands for all that is cut off.
    const int32_t Shift = 1 - Exponent;
    if (Shift > 64) {
      // Less than half of the smallest number
      *Result = X80SoftFloat(Value.Sign, 0, AwayFromZero);
      return true;
    }
    Value.Mantissa = (Value.Mantissa >> Shift) | ((Value.Mantissa << (128 - Shift)) != 0);
    Exponent = 0;
  }

  const uint64_t Low = static_cast<uint64_t>(Value.Mantissa);
  uint64_t Significand = High(Value.Mantissa);

  // The result changes where the low half is 2^63 with rounding to nearest, and where it is zero with the other modes. The right value is
  // up to Error away, so nothing is certain if Low is that close to such a border, on either side. With Error = 16, zero as the border and
  // Low = 2^64 - 5, the sum below wraps around to 11. For Low = 5 it's 21, and for all that is farther away it's more than 32.
  uint64_t Up = Mode == 0 ? Low >> 63 : AwayFromZero;
  if (Low + (Mode == 0 ? 1ULL << 63 : 0) + Value.Error <= 2 * Value.Error) [[unlikely]] {
    if (Value.Error) {
      return false;
    }
    if (Mode == 0 && Low == 1ULL << 63) {
      Up = Significand & 1;
    } else if (Low == 0) {
      Up = 0;
    }
  }

  Significand += Up;
  const uint32_t Carry = Significand < Up;
  Exponent += Carry;
  if (static_cast<uint32_t>(Exponent - 1) >= 0x7FFE) [[unlikely]] {
    if (Exponent != 0) {
      // Infinity, or the largest number
      const bool Infinity = Mode == 0 || AwayFromZero;
      *Result = X80SoftFloat(Value.Sign, Infinity ? 0x7FFF : 0x7FFE, Infinity ? 1ULL << 63 : ~0ULL);
      return true;
    }
    // Rounding can make a denormal number a normal one.
    Exponent = Significand >> 63;
  }
  *Result = X80SoftFloat(Value.Sign, Exponent, Significand | (static_cast<uint64_t>(Carry) << 63));
  return true;
}

// For numbers that Round() can't decide. Only two neighbours come into question then. The other way to calculate the result has more bits,
// but is far off for some operands. So it may choose between these two, and doesn't count if it's neither of them. This is a guess if the
// right value is closer to the border than the 113 bits of the other way can tell. That happens for about one of 2^49 operands of every
// function that uses this, and is wrong by one unit then. An example is FYL2X with ST0 = 3 and ST1 = 0x403d'80cb304255e175f0, rounded down.
// It happens more often in two ranges. F2XM1 subtracts 1 at the end, which costs small numbers up to 23 of the 113 bits. That's one of
// about 2^25 operands next to 2^-23, like 0x3fe8'ae7274115b5fb523 rounded to nearest, and half as many each time that they double. FSIN,
// FCOS and FPTAN have no other way above 2^55, so the estimate decides. That's wrong for about one of 2^28 operands.
inline X80SoftFloat Choose(uint16_t FCW, const Unrounded& Value, const X80SoftFloat& Other) {
  if (!Value.Error) {
    // There is no estimate for this operand.
    return Other;
  }

  Unrounded Below = Value, Above = Value;
  Below.Mantissa -= Value.Error;
  if (!(Below.Mantissa >> 127)) {
    Below.Mantissa <<= 1;
    --Below.Exponent;
  }
  Above.Mantissa += Value.Error;
  if (!(Above.Mantissa >> 127)) {
    Above.Mantissa = (Above.Mantissa >> 1) | (Uint128 {1} << 127);
    ++Above.Exponent;
  }

  X80SoftFloat Result;
  for (Unrounded Candidate : {Below, Above, Value}) {
    Candidate.Error = 0;
    Round(&Result, FCW, Candidate);
    if (Result.Significand == Other.Significand && Result.Top.Raw == Other.Top.Raw) {
      break;
    }
  }
  return Result;
}

// log2(1 + r) / r in Q127. r is +-R in Q135 and not larger than 2^-7.
// The error is less than 2^-83.9: q is wrong by 2^-63.3 (polynomial 2^-64.7, steps with 64 bits 2^-64) and gets multiplied by r^3. The
// product r * q has only 64 bits of r, that's 2^-72.4 and gets multiplied by r^2.
[[gnu::always_inline]]
inline Uint128 LogRatio(Uint128 R, bool Negative) {
  const int64_t r = Negative ? -static_cast<int64_t>(High(R) >> 1) : static_cast<int64_t>(High(R) >> 1); // Q71 to Q70
  const auto& Constants = FromMemory(LogConstants);
  // Evaluate degree-7 polynomial via Estrin's scheme (3 serial smulh levels instead of 7).
  // Keep r^2 in Q76 and r^4 in Q88 (no overflow since |r| <= 2^63) to preserve full precision.
  const int64_t r2 = MulHighSigned(r, r);   // Q76
  const int64_t r4 = MulHighSigned(r2, r2); // Q88
  const int64_t q01 = Constants.Poly[0] + (MulHighSigned(Constants.Poly[1], r) >> 6);
  const int64_t q23 = Constants.Poly[2] + (MulHighSigned(Constants.Poly[3], r) >> 6);
  const int64_t q45 = Constants.Poly[4] + (MulHighSigned(Constants.Poly[5], r) >> 6);
  const int64_t q67 = Constants.Poly[6] + (MulHighSigned(Constants.Poly[7], r) >> 6);
  const int64_t q03 = q01 + (MulHighSigned(q23, r2) >> 12);
  const int64_t q47 = q45 + (MulHighSigned(q67, r2) >> 12);
  const int64_t q = q03 + (MulHighSigned(q47, r4) >> 24);

  // C0 - C1 * r + r^2 * (C2 - r * q)
  const Uint128 rq = (Uint128 {High(R)} * static_cast<uint64_t>(q)) >> 7;                              // Q135 to Q128
  const Uint128 Tail = MulHigh(MulHigh(R, R), Negative ? Constants.C2 + rq : Constants.C2 - rq) >> 15; // Q142 to Q127
  const Uint128 Linear = MulHigh(R, Constants.C1) >> 8;                                                // Q135 to Q127
  return (Negative ? Constants.C0 + Linear : Constants.C0 - Linear) + Tail;
}

// y * (Exponent + log2(Mantissa)). The mantissa is in Q127 and has its highest bit set.
[[gnu::always_inline]]
inline bool MultiplyWithLog(Unrounded* Result, Uint128 Mantissa, int32_t Exponent, const Operand& y) {
  const uint32_t Index = High(Mantissa) >> 56 & 127;
  const uint64_t Factor = LogFactor[Index];

  // r = Mantissa * Factor - 1. This is exact.
  const Uint128 ProductHigh = Uint128 {High(Mantissa)} * Factor + High(Uint128 {static_cast<uint64_t>(Mantissa)} * Factor);
  const bool Negative = High(ProductHigh) < 128;
  Uint128 R = (ProductHigh << 64) | (static_cast<uint64_t>(Mantissa) * Factor);
  R = Negative ? -R : R;

  const bool NearOne = (Index == 0 && Exponent == 0) || (Index == 127 && Exponent == -1);
  if (NearOne && R == 0) [[unlikely]] {
    *Result = {.Mantissa = 0, .Exponent = -16383, .Sign = y.Sign, .Error = 0};
    return true;
  }

  // Compute LogRatio once before the NearOne split to avoid duplicating its inlined body.
  const Uint128 Ratio = LogRatio(R, Negative);

  Uint128 Log;
  int32_t LogExponent; // Of the lowest bit
  bool Sign;
  if (NearOne) {
    // Close to 1. The logarithm of the factor cancels out, and the result has to be right relative to r.
    LogExponent = -134 - Normalize(&R); // At least 2^71 because the number has 64 bits, or isn't that close to 1
    Log = MulHigh(R, Ratio);
    Sign = Negative;
  } else {
    // The error is |r| * 2^-83.9, less than 2^-90.9. The logarithm is at least 2^-7.5 here, so it has a relative error of 2^-83.4.
    const Uint128 LogOfR = MulHigh(R, Ratio) >> 22; // Q134 to Q112
    const Uint128 Sum = (static_cast<Uint128>(static_cast<__int128>(Exponent)) << 112) + LogOfFactor[Index] + (Negative ? -LogOfR : LogOfR);
    Sign = Sum >> 127;
    Log = Sign ? -Sum : Sum;
    LogExponent = -112;
  }

  LogExponent -= Normalize(&Log);
  const Uint128 Product = MulHigh(y.Significand, Log);
  const int Shift = !(Product >> 127);
  Result->Mantissa = Product << Shift;
  Result->Exponent = LogExponent + y.Exponent + 128 - Shift;
  Result->Sign = Sign ^ y.Sign;
  Result->Error = R == 0 ? 0 : LogError; // Zero if the logarithm is an integer.
  return true;
}

// y * log2(x)
[[gnu::always_inline]]
inline bool FYL2X(Unrounded* Result, const X80SoftFloat& ST0, const X80SoftFloat& ST1) {
  Operand x, y;
  if (!Decode(&x, ST0) || x.Sign || !Decode(&y, ST1)) [[unlikely]] {
    return false;
  }
  if (x.Significand == 1ULL << 63) [[unlikely]] {
    if (!x.Exponent) {
      *Result = {.Mantissa = 0, .Exponent = -16383, .Sign = y.Sign, .Error = 0};
      return true;
    }
    // log2 of a power of two is its exponent. The product fits in 79 bits.
    const uint32_t Magnitude = x.Exponent < 0 ? -x.Exponent : x.Exponent;
    const Uint128 Product = Uint128 {y.Significand} * Magnitude;
    const int Shift = CountLeadingZeros(Product);
    *Result = {.Mantissa = Product << Shift, .Exponent = y.Exponent + 64 - Shift, .Sign = y.Sign != (x.Exponent < 0), .Error = 0};
    return true;
  }
  return MultiplyWithLog(Result, Uint128 {x.Significand} << 64, x.Exponent, y);
}

// y * log2(x + 1) for -1 < x < 1
[[gnu::always_inline]]
inline bool FYL2XP1(Unrounded* Result, const X80SoftFloat& ST0, const X80SoftFloat& ST1) {
  Operand x, y;
  if (!Decode(&x, ST0) || x.Exponent >= 0 || !Decode(&y, ST1)) [[unlikely]] {
    return false;
  }
  if (x.Exponent >= -8) {
    const Uint128 X = Uint128 {x.Significand} << (63 + x.Exponent); // Q126
    Uint128 Sum = x.Sign ? (Uint128 {1} << 126) - X : (Uint128 {1} << 126) + X;
    const int Shift = CountLeadingZeros(Sum); // Up to 65 if x is close to -1
    return MultiplyWithLog(Result, Sum << Shift, 1 - Shift, y);
  }

  const Uint128 R = ShiftRight(Uint128 {x.Significand} << 64, -8 - x.Exponent);
  const Uint128 Log = MulHigh(x.Significand, LogRatio(R, x.Sign)); // At least 2^126
  Result->Mantissa = MulHigh(y.Significand, Log);
  Result->Exponent = x.Exponent + y.Exponent + 2 - Normalize(&Result->Mantissa);
  Result->Sign = x.Sign ^ y.Sign;
  Result->Error = LogError;
  return true;
}

// (e^w - 1) / w in Q127. w is +-W in Q134 and not larger than ln(2) / 128, 2^-7.5.
// The error is less than 2^-88.3: q is wrong by 2^-66.5 (polynomial 2^-68.3, steps with 64 bits 2^-67) and gets multiplied by w^3. The
// product w * q has only 64 bits of w, that's 2^-74.5 and gets multiplied by w^2.
[[gnu::always_inline]]
inline Uint128 ExpRatio(Uint128 W, bool Negative) {
  const int64_t w = Negative ? -static_cast<int64_t>(High(W)) : static_cast<int64_t>(High(W)); // Q70
  const auto& Constants = FromMemory(ExpConstants);
  // Evaluate degree-5 polynomial via Estrin's scheme (3 serial smulh levels instead of 5).
  const int64_t w2 = MulHighSigned(w, w); // Q76
  const int64_t q01 = Constants.Poly[0] + (MulHighSigned(Constants.Poly[1], w) >> 6);
  const int64_t q23 = Constants.Poly[2] + (MulHighSigned(Constants.Poly[3], w) >> 6);
  const int64_t q45 = Constants.Poly[4] + (MulHighSigned(Constants.Poly[5], w) >> 6);
  const int64_t q25 = q23 + (MulHighSigned(q45, w2) >> 12);
  const int64_t q = q01 + (MulHighSigned(q25, w2) >> 12);

  // 1 + w / 2 + w^2 * (1 / 6 + w * q)
  const Uint128 wq = (Uint128 {High(W)} * static_cast<uint64_t>(q)) >> 9;
  const Uint128 Tail = MulHigh(MulHigh(W, W), Negative ? Constants.C3 - wq : Constants.C3 + wq) >> 13;
  constexpr Uint128 One = Uint128 {1} << 127;
  return (Negative ? One - (W >> 8) : One + (W >> 8)) + Tail;
}

// 2^x - 1 for -1 <= x <= 1
[[gnu::always_inline]]
inline bool F2XM1(Unrounded* Result, const X80SoftFloat& ST0) {
  Operand x;
  if (!Decode(&x, ST0) || x.Exponent >= 0) [[unlikely]] {
    if (x.Exponent != 0 || x.Significand != 1ULL << 63) {
      return false;
    }
    *Result = {.Mantissa = Uint128 {1} << 127, .Exponent = x.Sign ? -1 : 0, .Sign = x.Sign, .Error = 0};
    return true;
  }
  Result->Sign = x.Sign;
  Result->Error = ExpError;

  const bool Small = x.Exponent < -7;
  Uint128 W;
  Uint128 RatioArg;
  Uint128 Factor {};
  bool Negative;

  if (Small) {
    W = MulHigh(x.Significand, FromMemory(ExpConstants).Ln2);
    RatioArg = ShiftRight(W, -7 - x.Exponent);
    Negative = x.Sign;
  } else {
    // |x| = Index / 64 + h with |h| <= 2^-7
    const Uint128 Fixed = Uint128 {x.Significand} << ((x.Exponent + 7) & 7); // Q70
    const uint64_t Low = static_cast<uint64_t>(Fixed);
    const uint32_t Index = High(Fixed) + (Low >> 63);
    const bool NegativeH = Low >> 63;
    const uint64_t h = NegativeH ? -Low : Low;
    Factor = ExpOf64th[x.Sign ? 64 - Index : Index];
    // Exact multiples of 1/64 need only the table value.
    if (h == 0) [[unlikely]] {
      Result->Mantissa = x.Sign ? (Uint128 {1} << 127) - Factor : Factor - (Uint128 {1} << 126);
      Result->Exponent = (x.Sign ? 0 : 1) - Normalize(&Result->Mantissa);
      return true;
    }
    W = MulHigh(h, FromMemory(ExpConstants).Ln2);
    RatioArg = W;
    Negative = NegativeH ^ x.Sign;
  }

  // Share one ExpRatio + MulHigh evaluation across both small and table-reduced inputs.
  const Uint128 Delta = MulHigh(W, ExpRatio(RatioArg, Negative));
  if (Small) {
    Result->Mantissa = Delta;
    Result->Exponent = x.Exponent + 1 - Normalize(&Result->Mantissa);
    return true;
  }

  // The error is |h| * 2^-88.3, and |h| isn't larger than |x|. So the result has nearly the same relative error.
  const Uint128 Change = MulHigh(Factor, Delta) >> 5; // Q131 to Q126
  const Uint128 Power = Negative ? Factor - Change : Factor + Change;
  // The factor is twice the right one for a negative x.
  Result->Mantissa = x.Sign ? (Uint128 {1} << 127) - Power : Power - (Uint128 {1} << 126);
  Result->Exponent = (x.Sign ? 0 : 1) - Normalize(&Result->Mantissa);
  return true;
}

// Numerator / Denominator in Q127, too small by less than 2^12 or too large by up to 2. Both have their highest bit set.
[[gnu::always_inline]]
inline Uint128 Divide(Uint128 Numerator, Uint128 Denominator) {
  const uint64_t D = High(Denominator);
  // 2^127 / D, never too large. First with 30 bits, then with one step of Newton's method.
  const uint64_t Estimate = (~0ULL / ((D >> 32) + 1)) << 31;
  // 1 - D * Estimate / 2^127 in Q93, and its product with the estimate
  const uint64_t Missing = static_cast<uint64_t>(((Uint128 {1} << 127) - Uint128 {D} * Estimate) >> 34);
  const uint64_t Reciprocal = Estimate + (High(Uint128 {Estimate} * Missing) >> 29);

  // As in long division with digits of 64 bits. The second one is calculated with 53 bits, which is where nearly all of the error is from.
  const uint64_t Quotient = High(Uint128 {High(Numerator)} * Reciprocal);                      // Q63
  const __int128 Rest = Numerator - (MulHigh(Quotient, Denominator) << 1);                     // Same scale as the numerator
  const int64_t Correction = MulHighSigned(static_cast<int64_t>(Rest >> 10), Reciprocal >> 1); // Q116
  return (Uint128 {Quotient} << 64) + (static_cast<__int128>(Correction) << 11);
}

// atan(t) / t in Q127, t is in Q133 and not larger than 2^-7.
// The error is less than 2^-89.8: q is wrong by 2^-63.7 (polynomial 2^-66.3, steps with 64 bits 2^-64) and gets multiplied by t^4. The
// product t^2 * q has only 64 bits of t^2, that's 2^-76.3 and gets multiplied by t^2.
[[gnu::always_inline]]
inline Uint128 AtanRatio(Uint128 t) {
  const Uint128 Square = MulHigh(t, t); // Q138
  const uint64_t s = High(Square);      // Q74
  const auto& Constants = FromMemory(AtanConstants);
  // Evaluate degree-3 alternating polynomial via Estrin's scheme (2 serial umulh levels instead of 3).
  const uint64_t s2 = High(Uint128 {s} * s); // Q84
  const uint64_t q01 = Constants.Poly[0] - (High(Uint128 {Constants.Poly[1]} * s) >> 10);
  const uint64_t q23 = Constants.Poly[2] - (High(Uint128 {Constants.Poly[3]} * s) >> 10);
  const uint64_t q = q01 + (High(Uint128 {q23} * s2) >> 20);
  // 1 - t^2 * (1 / 3 - t^2 * q)
  const Uint128 sq = (Uint128 {s} * q) >> 10;                               // Q138 to Q128
  return (Uint128 {1} << 127) - (MulHigh(Square, Constants.C3 - sq) >> 11); // Q138 to Q127
}

// The arc tangent of a small quotient can be closer to a number where the rounding changes than the slow way can tell, because it's the
// quotient less a bit: q * (1 - Change), and Change = q^2 * (1/3 - q^2 / 5 + q^4 / 7). This compares it with that number, multiplied by the
// denominator, so that the quotient itself needs no rounding. It is for Distance > 21, so for quotients below 2^-22, and for those up to
// 2^-21 if Small >= Large. The other ones up to 2^-21 don't need it, because q^5 / 5 is large enough for the slow way there.
[[gnu::always_inline]]
inline void RoundSmallAngle(Unrounded* Result, uint64_t Small, uint64_t Large, int32_t Distance, Uint128 Quotient) {
  // The rounding changes at multiples of 2^63.
  const Uint128 Border = ((Result->Mantissa >> 62) + 1) >> 1;
  if (Result->Mantissa - (Border << 63) + AtanError > 2 * AtanError) {
    return;
  }

  // q * Large - Border * Large in units of 2^63 of the mantissa. It has less than 90 bits, so it doesn't matter that the parts have more
  // than 128.
  const int32_t Shift = 64 - Distance - Result->Exponent; // 64 to 66
  const auto Rest = static_cast<__int128>((Uint128 {Small} << Shift) - Border * Large);
  // q * Large * Change, with 32 more bits. The error of the quotient makes this wrong by less than 2^5, the 64 bits of q^2 / 7 by 2^14.
  const Uint128 Square = MulHigh(Quotient, Quotient);               // q^2 in Q(126 + 2 * Distance)
  const Uint128 SquareFixed = ShiftRight(Square, 2 * Distance - 2); // Q128
  const uint64_t Inner = ~0ULL / 5 - High(SquareFixed) / 7;         // Q64
  const Uint128 Change = MulHigh(Square, FromMemory(AtanConstants).C3 - MulHigh(Inner, SquareFixed));
  const auto Less = static_cast<__int128>(ShiftRight(MulHigh(Small, Change), 30 + 2 * Distance - Shift));
  const __int128 Difference = Rest * (__int128 {1} << 32) - Less;

  // Change isn't zero, even if nothing is left of it here.
  const bool Below = Rest <= 0 || Difference < 0;
  constexpr uint32_t Margin = 1U << 16;
  if (Rest > 0 && static_cast<Uint128>(Difference + Margin) <= 2 * Margin) {
    return;
  }
  Result->Error = 0;
  Result->Mantissa = (Border << 63) + (Below ? -1 : 1);
  if (!(Result->Mantissa >> 127)) {
    // It crossed a power of two.
    Result->Mantissa = Below ? ~Uint128 {0} : (Uint128 {1} << 127) + 1;
    Result->Exponent += Below ? -1 : 1;
  }
}

// Angle of the point (x, y)
[[gnu::always_inline]]
inline bool FPATAN(Unrounded* Result, const X80SoftFloat& ST1, const X80SoftFloat& ST0) {
  Operand x, y;
  if (!Decode(&x, ST0) || !Decode(&y, ST1)) [[unlikely]] {
    return false;
  }

  int32_t Distance = x.Exponent - y.Exponent;
  const bool Swap = Distance < 0 || (Distance == 0 && y.Significand > x.Significand);
  const uint64_t Small = Swap ? x.Significand : y.Significand;
  const uint64_t Large = Swap ? y.Significand : x.Significand;
  Distance = Swap ? -Distance : Distance;

  Result->Sign = y.Sign;
  Result->Error = AtanError;

  Uint128 Angle {}; // Q127, of Small / Large
  uint32_t Index = 0;
  if (Distance < 8) {
    Index = (((Small >> 32 << 7) >> Distance) / (Large >> 32) + 1) >> 1;
  }

  // Share one Divide + AtanRatio across both indexed (Distance < 8) and small-ratio branches.
  Uint128 DivNum;
  Uint128 DivDen;
  uint32_t TShift;
  bool DiffNeg = false;
  bool HaveExactAngle = false;

  if (Index) {
    // atan(s / l) = atan(i / 64) + atan((64 * s - i * l) / (64 * l + i * s))
    const Uint128 s = Uint128 {Small} << ((7 - Distance) & 7);
    const Uint128 l = Uint128 {Large} << 7;
    const __int128 Difference = (s << 6) - l * Index;
    const Uint128 Denominator = (l << 6) + s * Index;
    Angle = AtanOf64th[Index];
    if (Difference == 0) [[unlikely]] {
      HaveExactAngle = true;
    } else {
      DiffNeg = Difference < 0;
      const Uint128 Numerator = DiffNeg ? -Difference : Difference;
      const int NumeratorShift = CountLeadingZeros(Numerator);
      const int DenominatorShift = CountLeadingZeros(Denominator);
      DivNum = Numerator << NumeratorShift;
      DivDen = Denominator << DenominatorShift;
      TShift = static_cast<uint32_t>(NumeratorShift - DenominatorShift - 6);
    }
  } else {
    // When Index == 0, Distance >= 7 is guaranteed (Small/Large > 0.5 implies Index >= 1 for Distance <= 6).
    DivNum = Uint128 {Small} << 64;
    DivDen = Uint128 {Large} << 64;
    TShift = static_cast<uint32_t>(Distance - 6);
  }

  if (!HaveExactAngle) {
    const Uint128 Quotient = Divide(DivNum, DivDen);
    const Uint128 t = ShiftRight(Quotient, TShift); // Q133
    const Uint128 Ratio = AtanRatio(t);
    if (!Index && !Swap && !x.Sign) {
      Result->Mantissa = MulHigh(Quotient, Ratio);
      Result->Exponent = 1 - Distance - Normalize(&Result->Mantissa);
      if (Distance > 21) [[unlikely]] {
        RoundSmallAngle(Result, Small, Large, Distance, Quotient);
      }
      return true;
    }
    const Uint128 Rest = MulHigh(t, Ratio) >> 5; // Q127
    if (Index) {
      Angle = DiffNeg ? Angle - Rest : Angle + Rest;
    } else {
      Angle = Rest;
    }
  }

  // Q126
  Angle >>= 1;
  if (Swap) {
    const Uint128 HalfPiVal = FromMemory(HalfPi);
    Angle = x.Sign ? HalfPiVal + Angle : HalfPiVal - Angle;
  } else if (x.Sign) {
    Angle = FromMemory(Pi) - Angle;
  }
  Result->Exponent = 1 - Normalize(&Angle);
  Result->Mantissa = Angle;
  return true;
}

// An angle in quarters of a turn, split into an integer and a fraction from -1/2 to 1/2.
struct Quarters {
  Uint128 Fraction; // Q128, without its sign
  uint64_t Low;     // 64 more bits of the fraction, for angles close to a multiple of a quarter
  uint32_t Integer; // Modulo 4
  bool Negative;    // Sign of the fraction
};

// For an angle from 2^-21 to 2^63.
[[gnu::always_inline]]
inline Quarters ToQuarters(const Operand& x) {
  // The highest 256 bits of the product. The error is less than 2^-192 after the shift. No number of 64 bits in this range is closer than
  // 2^-69 to a multiple of a quarter other than zero, so at least 123 bits of the distance are right. x87_math_tables.py checks this with
  // the continued fractions of 2 / pi * 2^n, which give the integers below 2^64 with the closest multiples.
  const auto& Factor = FromMemory(QuartersPerRadian);
  const Uint128 P1 = Uint128 {x.Significand} * Factor[2] + High(Uint128 {x.Significand} * Factor[3]);
  const Uint128 P2 = Uint128 {x.Significand} * Factor[1] + High(P1);
  const Uint128 P3 = Uint128 {x.Significand} * Factor[0] + High(P2);

  const uint64_t P3Hi = High(P3);
  const uint64_t P3Lo = static_cast<uint64_t>(P3);
  const uint64_t P2Lo = static_cast<uint64_t>(P2);
  const uint64_t P1Lo = static_cast<uint64_t>(P1);

  Quarters Result {};
  if (x.Exponent >= 0) [[likely]] {
    // 0 <= x.Exponent < 63, so Shift and InvShift are strictly in [1, 63].
    const uint32_t Shift = static_cast<uint32_t>(1 + x.Exponent);
    const uint32_t InvShift = 64 - Shift;
    Result.Integer = static_cast<uint32_t>(P3Hi >> InvShift);
    const uint64_t FracHi = (P3Hi << Shift) | (P3Lo >> InvShift);
    const uint64_t FracLo = (P3Lo << Shift) | (P2Lo >> InvShift);
    Result.Fraction = (Uint128 {FracHi} << 64) | FracLo;
    Result.Low = (P2Lo << Shift) | (P1Lo >> InvShift);
  } else {
    // -21 <= x.Exponent <= -1, so Shift is in [0, 20] and InvShiftM1 is in [43, 63].
    const uint32_t Shift = static_cast<uint32_t>(-1 - x.Exponent);
    const uint32_t InvShiftM1 = 63 - Shift;
    const uint64_t FracHi = P3Hi >> Shift;
    const uint64_t FracLo = (P3Lo >> Shift) | ((P3Hi << 1) << InvShiftM1);
    Result.Fraction = (Uint128 {FracHi} << 64) | FracLo;
    Result.Low = (P3Lo << 1) << InvShiftM1;
  }

  // The error of negating like this is 2^-192.
  Result.Negative = Result.Fraction >> 127;
  if (Result.Negative) {
    ++Result.Integer;
    Result.Low = ~Result.Low;
    Result.Fraction = ~Result.Fraction;
  }
  return Result;
}

// Sine and cosine of a small angle, the distance to the next 64th of a quarter.
struct SmallAngle {
  Uint128 Ratio;       // Sine / angle, Q127
  Uint128 Sin;         // Q133
  Uint128 OneMinusCos; // Q139
  uint32_t Index;
  bool Negative;
};

// Angle is in Q128. It is Index / 64 + h with |h| <= 2^-7.
// The ratio has an error of 2^-92: the polynomial (2^-64.9, steps with 64 bits 2^-67) gets multiplied by h^4, and the 64 bits of h^2 in the
// product with it, 2^-79.6, by h^2. The cosine has one of 2^-90: the polynomial (2^-62.3, steps 2^-65) multiplied by h^4.
[[gnu::always_inline]]
inline SmallAngle SplitAngle(Uint128 Angle) {
  SmallAngle Result;
  Result.Index = ((High(Angle) >> 57) + 1) >> 1;
  const Uint128 Difference = Angle - (Uint128 {Result.Index} << 122);
  Result.Negative = Difference >> 127;
  const Uint128 h = (Result.Negative ? -Difference : Difference) << 6; // Q134

  const Uint128 Square = MulHigh(h, h); // Q140
  const uint64_t s = High(Square);      // Q76
  const auto& Constants = FromMemory(SinConstants);
  uint64_t Sin = Constants.Sin[2], Cos = Constants.Cos[2]; // Q67, Q65
  for (int i = 1; i >= 0; --i) {
    Sin = Constants.Sin[i] - (High(Uint128 {Sin} * s) >> 12); // Q79 to Q67
    Cos = Constants.Cos[i] - (High(Uint128 {Cos} * s) >> 12); // Q77 to Q65
  }
  const Uint128 SinTail = (Uint128 {s} * Sin) >> 15; // Q143 to Q128
  // With all bits of the square, because CosOfFraction() needs this to the last bits for small angles.
  const Uint128 CosTail = MulHigh(Cos, Square) >> 14;                            // Q141 to Q127
  Result.Ratio = Constants.S1 - (MulHigh(Square, Constants.S3 - SinTail) >> 13); // Q140 to Q127
  Result.Sin = MulHigh(h, Result.Ratio);
  Result.OneMinusCos = MulHigh(Square, Constants.C2 - CosTail);
  return Result;
}

// Sine of Index / 64 + h or Index / 64 - h, in Q127. The cosine is the sine of the rest of the quarter.
// The error of OneMinusCos counts most. The smallest result for an index other than zero is half of the sine of the index, so the relative
// error is 2^-88.9. It is 2^-92 for the index zero, and 2^-88.2 for the quotient of sine and cosine.
[[gnu::always_inline]]
inline Uint128 SinOfSum(uint32_t Index, const SmallAngle& h, bool Negative) {
  const Uint128 Sin = SinOf64th[Index];
  const Uint128 Main = Sin - (MulHigh(Sin, h.OneMinusCos) >> 11);
  const Uint128 Change = MulHigh(SinOf64th[64 - Index], h.Sin) >> 5;
  return Negative ? Main - Change : Main + Change;
}

// Computes both sine and cosine of Index / 64 +- h in Q127, sharing the two table loads.
[[gnu::always_inline]]
inline std::pair<Uint128, Uint128> SinCosOfSum(uint32_t Index, const SmallAngle& h) {
  const Uint128 Sin = SinOf64th[Index];
  const Uint128 Cos = SinOf64th[64 - Index];
  const Uint128 SinMain = Sin - (MulHigh(Sin, h.OneMinusCos) >> 11);
  const Uint128 SinChange = MulHigh(Cos, h.Sin) >> 5;
  const Uint128 CosMain = Cos - (MulHigh(Cos, h.OneMinusCos) >> 11);
  const Uint128 CosChange = MulHigh(Sin, h.Sin) >> 5;
  return {h.Negative ? SinMain - SinChange : SinMain + SinChange, h.Negative ? CosMain + CosChange : CosMain - CosChange};
}

struct Normalized {
  Uint128 Mantissa;
  int32_t Exponent;
  uint64_t Error;
};

// Sine of the fraction. This is right relative to the result, however small it is.
[[gnu::always_inline]]
inline Normalized SinOfFraction(const Quarters& Angle, const SmallAngle& h) {
  Uint128 Value;
  int32_t Exponent = 0;
  if (h.Index == 0) {
    Value = Angle.Fraction;
    if (High(Value) >> 32) [[likely]] {
      Exponent = -Normalize(&Value);
    } else {
      const int Shift = CountLeadingZeros(Value); // Less than 69, see ToQuarters()
      Value = (Value << Shift) | ((Uint128 {Angle.Low} << 63) >> (127 - Shift));
      Exponent = -Shift;
    }
    Value = MulHigh(Value, h.Ratio);
  } else {
    Value = SinOfSum(h.Index, h, h.Negative);
  }
  const int Shift = Normalize(&Value);
  return {.Mantissa = Value, .Exponent = Exponent - Shift, .Error = SinError};
}

[[gnu::always_inline]]
inline Normalized CosOfFraction(const SmallAngle& h) {
  if (h.Index == 0) [[unlikely]] {
    // SinOf64th[64] is 2^127 and SinOf64th[0] is 0, so cos(h) is 1 - OneMinusCos directly.
    // When very close to 1, nearly nothing is left of the polynomial error.
    const Uint128 Less = h.OneMinusCos >> 11;
    const bool NearOne = h.OneMinusCos < (Uint128 {1} << (139 - 40));
    const uint64_t Error = NearOne ? (Less < 64 ? 0U : 2U) : SinError;
    return {.Mantissa = -std::max<Uint128>(Less, 64), .Exponent = -1, .Error = Error};
  }
  // Reduction leaves at most half a quarter turn. Its cosine is at least
  // sqrt(1/2), and the near-one case above keeps this Q127 value below 1.
  const Uint128 Value = SinOfSum(64 - h.Index, h, !h.Negative);
  return {.Mantissa = Value << 1, .Exponent = -1, .Error = SinError};
}

// The result is x, and a bit less or more by a part that is smaller than 2^-65.
[[gnu::always_inline]]
inline Unrounded SlightlyLess(uint64_t Significand, int32_t Exponent, bool Sign) {
  const Uint128 Value = (Uint128 {Significand} << 64) - 1;
  const int Shift = !(Value >> 127);
  return {.Mantissa = Value << Shift, .Exponent = Exponent - Shift, .Sign = Sign, .Error = 0};
}

[[gnu::always_inline]]
inline Unrounded SlightlyMore(uint64_t Significand, int32_t Exponent, bool Sign) {
  return {.Mantissa = (Uint128 {Significand} << 64) + 1, .Exponent = Exponent, .Sign = Sign, .Error = 0};
}

// Sine of a number below 2^-20 or tangent of one below 2^-21, with all bits: x - x^3 / 6 + x^5 / 120 or x + x^3 / 3 + 2 * x^5 / 15. If the
// number is three times one with few bits, the first two parts can be exactly where the rounding changes. Then the third one decides, but
// that can be too small for the slow way. The low bits of fifteen times such a number can cancel the third part as well, like for the sine
// of 3fe5'f0000000000000e1. The slow way guesses then.
[[gnu::always_inline]]
inline Unrounded SinOrTanOfSmall(const Operand& x, bool Tangent) {
  if (x.Exponent < -32) {
    return Tangent ? SlightlyMore(x.Significand, x.Exponent, x.Sign) : SlightlyLess(x.Significand, x.Exponent, x.Sign);
  }
  // All parts are in units of the lowest bit of the result, 2^-64 of the lowest bit of x. The second one is m^3 / (3 * 2^CubicShift).
  const uint64_t m = x.Significand;
  const uint32_t CubicShift = (Tangent ? 62 : 63) - 2 * x.Exponent; // 105 to 127
  const Uint128 Square = Uint128 {m} * m;
  const uint64_t Third = m / 3, Remainder = m - Third * 3;
  const Uint128 Cubic = MulHigh(Square, (Uint128 {Third} << 64) | (Remainder * 0x5555'5555'5555'5555ULL)) >> (CubicShift - 64);
  const bool CubicIsExact = Remainder == 0 && 3 * std::countr_zero(m) >= static_cast<int>(CubicShift);
  // Less than 2^42. The next part is less than 1/4.
  const uint64_t Quintic = (High(Uint128 {High(Uint128 {m} * High(Square))} * High(Square)) >> ((Tangent ? -72 : -68) - 4 * x.Exponent)) / 120;

  // The second and third part are up to 1 too small each. That makes the sine up to 1 too large or too small, and the tangent up to 2 too
  // small. The next part adds 0.05 for the sine and 0.25 for the tangent. The shift at the end doubles the error of the sine, so it's 2.25
  // at most.
  const Uint128 Sum = Uint128 {m} << 64;
  Unrounded Result {.Mantissa = (Tangent ? Sum + Cubic : Sum - Cubic) + Quintic, .Exponent = x.Exponent, .Sign = x.Sign, .Error = 3};
  if (CubicIsExact) {
    // Only the third part was cut off, so the right value is between 0.05 below and 1.25 above this. That alone doesn't tell the side of a
    // border that is as close, but there is none: of all 356 million numbers with an exact second part, none gets within 4 of a border.
    Result.Mantissa |= 1;
    Result.Error = 0;
  }
  if (!(Result.Mantissa >> 127)) {
    // Less than a power of two, or 2^128 or more.
    Result.Mantissa = Tangent ? (Result.Mantissa >> 1) | (Uint128 {1} << 127) : Result.Mantissa << 1;
    Result.Exponent += Tangent ? 1 : -1;
  }
  return Result;
}

// Cosine of a number below 2^-20, with all bits: 1 - x^2 / 2 + x^4 / 24 - x^6 / 720. If the number has few bits, like 2^-32, the first two
// parts can be exactly where the rounding changes. The low bits of x^2 / 2 can also cancel x^4 / 24, like for 3fe3'c000000000000012.
[[gnu::always_inline]]
inline Unrounded CosOfSmall(const Operand& x) {
  if (x.Exponent < -32) {
    return SlightlyLess(1ULL << 63, 0, false);
  }
  // Q(127 - 2 * Exponent), so that all bits of x^2 / 2 are there. This many of them are below the mantissa.
  const uint32_t Extra = -1 - 2 * x.Exponent; // 41 to 63
  const Uint128 Second = Uint128 {x.Significand} * x.Significand;
  const uint64_t s = High(Second);
  const Uint128 Fourth = MulHigh(MulHigh(Second, Second), FromMemory(ExpConstants).C3) >> Extra;
  const uint64_t Sixth = (High(Uint128 {High(Uint128 {s} * s)} * s) >> (2 * Extra - 64)) / 90;
  // One minus the result, wrong by less than 2.
  const Uint128 Less = Second - Fourth + Sixth;

  // The right value is between this mantissa and the next one below or above, and the rounding only changes at even ones.
  Unrounded Result {.Mantissa = ~(Less >> Extra) | 1, .Exponent = -1, .Sign = false, .Error = 0};
  const uint64_t CutOff = (1ULL << Extra) - 1;
  if (((static_cast<uint64_t>(Less) + 2) & CutOff) <= 4) {
    Result.Error = 2;
  }
  return Result;
}

// Sine of x if Quarter is 0, cosine if it is 1.
[[gnu::always_inline]]
inline bool FSINOrFCOS(Unrounded* Result, const X80SoftFloat& ST0, uint32_t Quarter) {
  Operand x;
  if (!Decode(&x, ST0) || x.Exponent >= 63) [[unlikely]] {
    return false;
  }
  if (x.Exponent < -20) [[unlikely]] {
    *Result = Quarter ? CosOfSmall(x) : SinOrTanOfSmall(x, false);
    return true;
  }

  const Quarters Angle = ToQuarters(x);
  const SmallAngle h = SplitAngle(Angle.Fraction);
  const uint32_t Integer = Angle.Integer + Quarter;
  const bool Odd = Integer & 1;
  Normalized Value;
  if (h.Index != 0) [[likely]] {
    // Unify SinOfSum across both sine and cosine to avoid duplicating its 128-bit body.
    Uint128 Sum = SinOfSum(Odd ? 64 - h.Index : h.Index, h, Odd ? !h.Negative : h.Negative);
    const int Shift = Normalize(&Sum);
    Value = {.Mantissa = Sum, .Exponent = -Shift, .Error = SinError};
  } else {
    Value = Odd ? CosOfFraction(h) : SinOfFraction(Angle, h);
  }
  const bool Sign = ((Integer >> 1) & 1) ^ (Quarter ? false : x.Sign) ^ (Odd ? false : Angle.Negative);
  *Result = {.Mantissa = Value.Mantissa, .Exponent = Value.Exponent, .Sign = Sign, .Error = Value.Error};
  return true;
}

[[gnu::always_inline]]
inline bool FSINCOS(Unrounded* Sin, Unrounded* Cos, const X80SoftFloat& ST0) {
  Operand x;
  if (!Decode(&x, ST0) || x.Exponent >= 63) [[unlikely]] {
    return false;
  }
  if (x.Exponent < -20) [[unlikely]] {
    *Sin = SinOrTanOfSmall(x, false);
    *Cos = CosOfSmall(x);
    return true;
  }

  const Quarters Angle = ToQuarters(x);
  const SmallAngle h = SplitAngle(Angle.Fraction);
  const bool Odd = Angle.Integer & 1, Half = (Angle.Integer >> 1) & 1;
  Normalized SinOfX, CosOfX;
  if (h.Index != 0) [[likely]] {
    auto [SinVal, CosVal] = SinCosOfSum(h.Index, h);
    const int SinShift = Normalize(&SinVal);
    SinOfX = {.Mantissa = SinVal, .Exponent = -SinShift, .Error = SinError};
    CosOfX = {.Mantissa = CosVal << 1, .Exponent = -1, .Error = SinError};
  } else {
    SinOfX = SinOfFraction(Angle, h);
    CosOfX = CosOfFraction(h);
  }
  if (Odd) {
    std::swap(SinOfX, CosOfX);
  }
  *Sin = {.Mantissa = SinOfX.Mantissa,
          .Exponent = SinOfX.Exponent,
          .Sign = static_cast<bool>(x.Sign ^ Half ^ (!Odd && Angle.Negative)),
          .Error = SinOfX.Error};
  *Cos = {
    .Mantissa = CosOfX.Mantissa, .Exponent = CosOfX.Exponent, .Sign = static_cast<bool>(Half ^ (Odd && !Angle.Negative)), .Error = CosOfX.Error};
  return true;
}

[[gnu::always_inline]]
inline bool FPTAN(Unrounded* Result, const X80SoftFloat& ST0) {
  Operand x;
  if (!Decode(&x, ST0) || x.Exponent >= 63) [[unlikely]] {
    return false;
  }
  if (x.Exponent < -21) [[unlikely]] {
    *Result = SinOrTanOfSmall(x, true);
    return true;
  }

  const Quarters Angle = ToQuarters(x);
  const SmallAngle h = SplitAngle(Angle.Fraction);
  Normalized Sin, Cos;
  if (h.Index != 0) [[likely]] {
    auto [SinVal, CosVal] = SinCosOfSum(h.Index, h);
    const int SinShift = Normalize(&SinVal);
    Sin = {.Mantissa = SinVal, .Exponent = -SinShift, .Error = SinError};
    Cos = {.Mantissa = CosVal << 1, .Exponent = -1, .Error = SinError};
  } else {
    Sin = SinOfFraction(Angle, h);
    Cos = CosOfFraction(h);
  }

  const bool Odd = Angle.Integer & 1;
  const Uint128 Num = Odd ? Cos.Mantissa : Sin.Mantissa;
  const Uint128 Den = Odd ? Sin.Mantissa : Cos.Mantissa;
  Uint128 Quotient = Divide(Num, Den);
  const int32_t Exponent = Sin.Exponent - Cos.Exponent;
  const int Shift = Normalize(&Quotient);
  *Result = {
    .Mantissa = Quotient, .Exponent = (Odd ? -Exponent : Exponent) - Shift, .Sign = static_cast<bool>(x.Sign ^ Odd ^ Angle.Negative), .Error = SinError};
  return true;
}

// Square root of a positive number, rounded as the control word says. This is always exact.
[[gnu::always_inline]]
inline bool FSQRT(X80SoftFloat* Result, uint16_t FCW, const X80SoftFloat& ST0) {
  // Precision control: 0 is 24 bits, 2 is 53, 3 is 64, and 1 is invalid.
  const uint32_t Precision = (FCW >> 8) & 3;
  Operand x;
  if (!Decode(&x, ST0) || x.Sign || Precision == 1) [[unlikely]] {
    return false;
  }

  // The root of this number has 64 bits before the point.
  const uint32_t Odd = x.Exponent & 1;
  const Uint128 Square = Uint128 {x.Significand} << (63 + Odd);

  // A bit too small to be never 2^64, in any rounding mode.
  const double Estimate = __builtin_sqrt(static_cast<double>(x.Significand) * (Odd ? 0x1p64 : 0x1p63)) * 0x1.ffffffffffffcp-1;
  uint64_t Root = static_cast<uint64_t>(Estimate);
  // One step of Newton's method gets it right but for the last bit.
  __int128 Rest = Square - Uint128 {Root} * Root;
  Root += static_cast<int64_t>(static_cast<double>(static_cast<int64_t>(Rest >> 17)) * 0x1p16 / Estimate);
  Rest = Square - Uint128 {Root} * Root;
  while (Rest < 0) {
    --Root;
    Rest += Uint128 {Root} * 2 + 1;
  }
  while (Rest > static_cast<__int128>(Uint128 {Root} * 2)) {
    Rest -= Uint128 {Root} * 2 + 1;
    ++Root;
  }

  const uint32_t Mode = (FCW >> 10) & 3;
  uint64_t Up;
  if (Precision == 3) {
    Up = Mode == 0 ? Rest > static_cast<__int128>(Uint128 {Root}) : Mode == 2 && Rest != 0;
  } else {
    // Unlike with 64 bits, the root can be exactly between two results with 24 bits.
    const uint64_t LowestBit = 1ULL << (Precision == 2 ? 11 : 40);
    const uint64_t Below = Root & (LowestBit - 1);
    Root -= Below;
    const bool RoundUp = Mode == 0 ? Below + (Rest != 0 || (Root & LowestBit)) > LowestBit / 2 : Mode == 2 && (Below | (Rest != 0));
    Up = RoundUp ? LowestBit : 0;
  }
  Root += Up;
  const uint32_t Carry = Root < Up;
  *Result = X80SoftFloat(0, ((x.Exponent - static_cast<int32_t>(Odd)) >> 1) + 16383 + Carry, Root | (static_cast<uint64_t>(Carry) << 63));
  return true;
}

// Rounds to an integer as the control word says. This is always exact.
[[gnu::always_inline]]
inline bool FRNDINT(X80SoftFloat* Result, uint16_t FCW, const X80SoftFloat& ST0) {
  Operand x;
  if (!Decode(&x, ST0)) [[unlikely]] {
    return false;
  }
  if (x.Exponent >= 63) {
    *Result = ST0;
    return true;
  }

  // The integer is in the upper half and the fraction in the lower one. With 65 all of the number is still in the lower half and is less
  // than 1/2.
  const uint32_t Shift = std::min(62 - x.Exponent, 65);
  const Uint128 Fixed = (Uint128 {x.Significand} << 63) >> Shift;
  uint64_t Integer = High(Fixed);
  const uint64_t Fraction = static_cast<uint64_t>(Fixed);

  const uint32_t Mode = (FCW >> 10) & 3;
  const bool AwayFromZero = Mode == (x.Sign ? 1 : 2);
  // Bit 0 of the fraction is clear if the integer isn't zero, so the addition can't overflow.
  Integer += Mode == 0 ? Fraction + (Integer & 1) > 1ULL << 63 : AwayFromZero && Fraction;
  const int LeadingZeros = std::countl_zero(Integer);
  *Result = Integer ? X80SoftFloat(x.Sign, 16383 + 63 - LeadingZeros, Integer << LeadingZeros) : X80SoftFloat(x.Sign, 0, 0);
  return true;
}

// x * 2^y with the integer part of y
[[gnu::always_inline]]
inline bool FSCALE(X80SoftFloat* Result, uint16_t FCW, const X80SoftFloat& ST0, const X80SoftFloat& ST1) {
  Operand x, y;
  // A zero in ST1 has the exponent of a small number, that's enough.
  if (!Decode(&x, ST0) || (!Decode(&y, ST1) && (ST1.Significand != 0 || ST1.Top.Exponent != 0))) [[unlikely]] {
    return false;
  }
  // Any number with more than 16 bits is too large.
  const int32_t Shift = y.Exponent < 0 ? 0 : static_cast<int32_t>(y.Significand >> (63 - std::min(y.Exponent, 16)));
  return Round(Result, FCW,
               {.Mantissa = Uint128 {x.Significand} << 64, .Exponent = x.Exponent + (y.Sign ? -Shift : Shift), .Sign = x.Sign, .Error = 0});
}

// x - y * Quotient, which is always exact. The quotient is x / y rounded to the nearest integer or towards zero. Only its lowest 64 bits
// are kept. The CPU needs several operations if the quotient has more than 63 bits, this doesn't.
[[gnu::always_inline]]
inline bool FPREM(X80SoftFloat* Result, uint64_t* Quotient, const X80SoftFloat& ST0, const X80SoftFloat& ST1, bool Nearest) {
  Operand x, y;
  if (!Decode(&x, ST0) || !Decode(&y, ST1)) [[unlikely]] {
    return false;
  }

  int32_t Distance = x.Exponent - y.Exponent;
  uint64_t Rest = x.Significand;
  uint64_t Digits = 0;
  if (Distance >= 0) {
    Digits = Rest >= y.Significand;
    Rest -= Digits ? y.Significand : 0;
    if (Distance > 32) {
      // Precompute 2^127 / y.Significand once (<= exact) so each iteration retires up to 58 bits
      // with a single multiply instead of a 64-bit hardware division every 32 bits.
      const uint64_t Estimate = (~0ULL / ((y.Significand >> 32) + 1)) << 31;
      const uint64_t Missing = static_cast<uint64_t>(((Uint128 {1} << 127) - Uint128 {y.Significand} * Estimate) >> 34);
      const uint64_t Reciprocal = Estimate + (High(Uint128 {Estimate} * Missing) >> 29);
      while (Distance > 0) {
        const int32_t Bits = std::min(Distance, 58);
        uint64_t Digit = High(Uint128 {Rest} * Reciprocal) >> (63 - Bits);
        Uint128 Difference = (Uint128 {Rest} << Bits) - Uint128 {Digit} * y.Significand;
        // Reciprocal <= 2^127 / y guarantees Digit <= exact, and for Bits <= 58 the error is at most 1.
        const bool Under = Difference >= y.Significand;
        Digit += Under;
        Rest = static_cast<uint64_t>(Difference - (Under ? y.Significand : 0));
        Digits = (Digits << Bits) + Digit;
        Distance -= Bits;
      }
    } else if (Distance > 0) {
      // Single 32-bit digit step; branchless correction avoids mispredicts on the quotient estimate.
      uint64_t Digit = (Rest >> (32 - Distance)) / (y.Significand >> 32);
      __int128 Difference = (Uint128 {Rest} << Distance) - Uint128 {Digit} * y.Significand;
      const uint64_t Mask1 = static_cast<uint64_t>(Difference >> 127);
      Digit += Mask1;
      Difference += y.Significand & Mask1;
      const uint64_t Mask2 = static_cast<uint64_t>(Difference >> 127);
      Digit += Mask2;
      Difference += y.Significand & Mask2;
      Rest = static_cast<uint64_t>(Difference);
      Digits = (Digits << Distance) + Digit;
    }
    x.Exponent = y.Exponent;
    if (Nearest) {
      const uint64_t Other = y.Significand - Rest;
      if (Rest > Other || (Rest == Other && (Digits & 1))) {
        Rest = Other;
        ++Digits;
        x.Sign = !x.Sign;
      }
    }
    if (Rest == 0) {
      // Zero has the sign of x. It can't have been changed because y isn't zero.
      *Result = X80SoftFloat(x.Sign, 0, 0);
      *Quotient = Digits;
      return true;
    }
  } else if (Nearest && Distance == -1 && Rest > y.Significand) {
    // More than y / 2
    Rest = y.Significand - (Rest - y.Significand);
    Digits = 1;
    x.Sign = !x.Sign;
  }

  const int Shift = std::countl_zero(Rest);
  Round(Result, 0, {.Mantissa = Uint128 {Rest << Shift} << 64, .Exponent = x.Exponent - Shift, .Sign = x.Sign, .Error = 0});
  *Quotient = Digits;
  return true;
}

// Results for operands that aren't numbers other than zero, as the CPU has them. These functions return false for other operands.
enum class OperandClass {
  Zero,
  Number,
  Infinity,
  NaN,
  Unsupported, // The highest bit of the significand is missing.
};

inline OperandClass Classify(const X80SoftFloat& Value) {
  if (Value.Top.Exponent == 0) {
    return Value.Significand ? OperandClass::Number : OperandClass::Zero;
  }
  if (!(Value.Significand >> 63)) {
    return OperandClass::Unsupported;
  }
  if (Value.Top.Exponent != 0x7FFF) {
    return OperandClass::Number;
  }
  return Value.Significand << 1 ? OperandClass::NaN : OperandClass::Infinity;
}

inline X80SoftFloat Invalid(softfloat_state* State) {
  State->exceptionFlags |= softfloat_flag_invalid;
  return X80SoftFloat(1, 0x7FFF, 3ULL << 62);
}

inline X80SoftFloat Zero(bool Sign) {
  return X80SoftFloat(Sign, 0, 0);
}

inline X80SoftFloat Infinity(bool Sign) {
  return X80SoftFloat(Sign, 0x7FFF, 1ULL << 63);
}

// Operands without a value. Every operation with two operands chooses the same NaN. Use the same operand twice if there is only one.
inline bool SpecialNaN(X80SoftFloat* Result, softfloat_state* State, const X80SoftFloat& a, const X80SoftFloat& b) {
  const auto A = Classify(a), B = Classify(b);
  if (A == OperandClass::Unsupported || B == OperandClass::Unsupported) {
    *Result = Invalid(State);
    return true;
  }
  if (A == OperandClass::NaN || B == OperandClass::NaN) {
    *Result = X80SoftFloat::FADD(State, a, b);
    return true;
  }
  return false;
}

inline bool SpecialFYL2X(X80SoftFloat* Result, softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat& y) {
  if (SpecialNaN(Result, State, x, y)) {
    return true;
  }
  const auto X = Classify(x), Y = Classify(y);
  const bool LogIsNegative = x.Top.Exponent < 0x3FFF;
  if (X == OperandClass::Zero) {
    if (Y == OperandClass::Zero) {
      *Result = Invalid(State);
      return true;
    }
    if (Y == OperandClass::Number) {
      State->exceptionFlags |= softfloat_flag_infinite;
    }
    *Result = Infinity(!y.Top.Sign);
  } else if (x.Top.Sign || (X == OperandClass::Infinity && Y == OperandClass::Zero) ||
             (Y == OperandClass::Infinity && x.Top.Exponent == 0x3FFF && x.Significand == 1ULL << 63)) {
    *Result = Invalid(State);
  } else if (Y == OperandClass::Zero) {
    *Result = Zero(y.Top.Sign ^ LogIsNegative);
  } else if (X == OperandClass::Infinity || Y == OperandClass::Infinity) {
    *Result = Infinity(y.Top.Sign ^ LogIsNegative);
  } else {
    return false;
  }
  return true;
}

inline bool SpecialFYL2XP1(X80SoftFloat* Result, softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat& y) {
  if (SpecialNaN(Result, State, x, y)) {
    return true;
  }
  const auto X = Classify(x), Y = Classify(y);
  const bool Sign = x.Top.Sign ^ y.Top.Sign;
  if ((X == OperandClass::Zero && Y == OperandClass::Infinity) || (X == OperandClass::Infinity && (x.Top.Sign || Y == OperandClass::Zero))) {
    *Result = Invalid(State);
  } else if (X == OperandClass::Zero || Y == OperandClass::Zero) {
    *Result = Zero(Sign);
  } else if (X == OperandClass::Infinity || Y == OperandClass::Infinity) {
    *Result = Infinity(Sign);
  } else if (x.Top.Sign && x.Top.Exponent >= 0x3FFF) {
    // The result is undefined up to -1. An AMD CPU leaves the operand.
    *Result = x;
  } else {
    return false;
  }
  return true;
}

inline bool SpecialF2XM1(X80SoftFloat* Result, softfloat_state* State, const X80SoftFloat& x) {
  if (SpecialNaN(Result, State, x, x)) {
    return true;
  }
  switch (Classify(x)) {
  case OperandClass::Zero: *Result = x; return true;
  case OperandClass::Infinity: *Result = x.Top.Sign ? X80SoftFloat(1, 0x3FFF, 1ULL << 63) : x; return true;
  default: return false;
  }
}

inline bool SpecialFPATAN(X80SoftFloat* Result, softfloat_state* State, uint16_t FCW, const X80SoftFloat& y, const X80SoftFloat& x) {
  if (SpecialNaN(Result, State, y, x)) {
    return true;
  }
  const auto X = Classify(x), Y = Classify(y);
  Unrounded Angle {.Mantissa = Pi, .Exponent = 1, .Sign = static_cast<bool>(y.Top.Sign), .Error = 1};
  if (X == OperandClass::Infinity && Y == OperandClass::Infinity) {
    if (x.Top.Sign) {
      Angle.Mantissa -= Pi / 4; // 3 / 4 * pi
    } else {
      Angle.Exponent = -1;
    }
  } else if (Y == OperandClass::Zero || X == OperandClass::Infinity) {
    if (!x.Top.Sign) {
      *Result = Zero(y.Top.Sign);
      return true;
    }
  } else if (X == OperandClass::Zero || Y == OperandClass::Infinity) {
    Angle.Exponent = 0;
  } else {
    return false;
  }
  Round(Result, FCW, Angle);
  return true;
}

inline X80SoftFloat SpecialFPREM(softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat& y) {
  X80SoftFloat Result;
  if (SpecialNaN(&Result, State, x, y)) {
    return Result;
  }
  if (Classify(x) == OperandClass::Infinity || Classify(y) == OperandClass::Zero) {
    return Invalid(State);
  }
  // Zero, or a number that is divided by infinity.
  return X80SoftFloat(x.Top.Sign, x.Top.Exponent | (x.Top.Exponent == 0 && x.Significand >> 63), x.Significand);
}

inline X80SoftFloat SpecialFSCALE(softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat& y) {
  X80SoftFloat Result;
  if (SpecialNaN(&Result, State, x, y)) {
    return Result;
  }
  const auto X = Classify(x);
  if (Classify(y) == OperandClass::Infinity) {
    if (X == (y.Top.Sign ? OperandClass::Infinity : OperandClass::Zero)) {
      return Invalid(State);
    }
    return y.Top.Sign ? Zero(x.Top.Sign) : Infinity(x.Top.Sign);
  }
  // Zero or infinity
  return x;
}

// Both results of FXTRACT
inline void SpecialFXTRACT(X80SoftFloat* Exponent, X80SoftFloat* Significand, softfloat_state* State, const X80SoftFloat& x) {
  if (SpecialNaN(Significand, State, x, x)) {
    *Exponent = *Significand;
    return;
  }
  // Zero or infinity
  *Exponent = Infinity(Classify(x) == OperandClass::Zero);
  *Significand = x;
}

// Sine and tangent
inline bool SpecialFSIN(X80SoftFloat* Result, softfloat_state* State, const X80SoftFloat& x) {
  if (SpecialNaN(Result, State, x, x)) {
    return true;
  }
  switch (Classify(x)) {
  case OperandClass::Zero: *Result = x; return true;
  case OperandClass::Infinity: *Result = Invalid(State); return true;
  default: return false;
  }
}

inline bool SpecialFCOS(X80SoftFloat* Result, softfloat_state* State, const X80SoftFloat& x) {
  if (Classify(x) == OperandClass::Zero) {
    *Result = X80SoftFloat(0, 0x3FFF, 1ULL << 63);
    return true;
  }
  return SpecialFSIN(Result, State, x);
}

} // namespace FEXCore::X87Math
