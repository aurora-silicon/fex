// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/sstream.h>
#include <FEXCore/fextl/string.h>
#include "cephes_128bit.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdint.h>

#include "Common/VectorRegType.h"

extern "C" {
#include "SoftFloat-3e/platform.h"
#include "SoftFloat-3e/softfloat.h"
}

struct FEX_PACKED X80SoftFloat {
#ifdef ARCHITECTURE_x86_64
// Define this to push some operations to x87
// Only useful to see if precision loss is killing something
// #define DEBUG_X86_FLOAT
#ifdef DEBUG_X86_FLOAT
#define BIGFLOAT long double
#define BIGFLOATSIZE 10
#else
#define BIGFLOAT float128_t
#define BIGFLOATSIZE 16
#endif
#elif defined(ARCHITECTURE_arm64)
#define BIGFLOAT float128_t
#define BIGFLOATSIZE 16
#else
#error No 128bit float for this target!
#endif

  uint64_t Significand;
  union {
    uint16_t Raw;
    struct {
      uint16_t Exponent : 15;
      uint16_t Sign     : 1;
    };
  } Top;

  constexpr X80SoftFloat() noexcept
    : Significand {0}
    , Top {.Raw = 0} { }
  constexpr X80SoftFloat(uint16_t _Sign, uint16_t _Exponent, uint64_t _Significand) noexcept
    : Significand {_Significand}
    , Top {.Raw = static_cast<uint16_t>((_Exponent & 0x7FFF) | (_Sign << 15))} { }

  fextl::string str() const {
    fextl::ostringstream string;
    string << std::hex << Top.Sign;
    string << "_" << Top.Exponent;
    string << "_" << (Significand >> 63);
    string << "_" << (Significand & ((1ULL << 63) - 1));
    return string.str();
  }

  // Ops
  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FADD(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[rhs]; # st1
    fldt %[lhs]; # st0
    faddp;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs), [rhs] "m"(rhs)
        : "st", "st(1)");

    return Result;
#else
    return AddSubExtF80(state, lhs, rhs, false);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FSUB(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[rhs]; # st1
    fldt %[lhs]; # st0
    fsubp;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs), [rhs] "m"(rhs)
        : "st", "st(1)");

    return Result;
#else
    return AddSubExtF80(state, lhs, rhs, true);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FMUL(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[rhs]; # st1
    fldt %[lhs]; # st0
    fmulp;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs), [rhs] "m"(rhs)
        : "st", "st(1)");

    return Result;
#else
    const uint16_t expA = lhs.Top.Exponent;
    const uint16_t expB = rhs.Top.Exponent;
    const uint64_t sigA = lhs.Significand;
    const uint64_t sigB = rhs.Significand;
    if (static_cast<uint32_t>(expA - 1U) < 0x7FFEU && static_cast<uint32_t>(expB - 1U) < 0x7FFEU && ((sigA & sigB) & IntegerBit) != 0 &&
        state->roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      const bool signZ = ((lhs.Top.Raw ^ rhs.Top.Raw) >> 15) != 0;
      int32_t expZ = static_cast<int32_t>(expA) + static_cast<int32_t>(expB) - 0x3FFE;
      __uint128_t prod = static_cast<__uint128_t>(sigA) * static_cast<__uint128_t>(sigB);
      uint64_t sigHi = static_cast<uint64_t>(prod >> 64);
      uint64_t sigLo = static_cast<uint64_t>(prod);
      if (sigHi < IntegerBit) {
        --expZ;
        prod <<= 1;
        sigHi = static_cast<uint64_t>(prod >> 64);
        sigLo = static_cast<uint64_t>(prod);
      }
      if (static_cast<uint32_t>(expZ - 1) < 0x7FFDU) [[likely]] {
        return RoundPackNormalExtF80(state, signZ, expZ, sigHi, sigLo, state->roundingPrecision);
      }
    }
    return extF80_mul(state, lhs, rhs);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FDIV(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[rhs]; # st1
    fldt %[lhs]; # st0
    fdivp;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs), [rhs] "m"(rhs)
        : "st", "st(1)");

    return Result;
#else
    const uint16_t expA = lhs.Top.Exponent;
    const uint16_t expB = rhs.Top.Exponent;
    const uint64_t sigA = lhs.Significand;
    const uint64_t sigB = rhs.Significand;
    if (static_cast<uint32_t>(expA - 1U) < 0x7FFEU && static_cast<uint32_t>(expB - 1U) < 0x7FFEU && ((sigA & sigB) & IntegerBit) != 0 &&
        state->roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      const bool sigALtB = sigA < sigB;
      const int32_t expZ = static_cast<int32_t>(expA) - static_cast<int32_t>(expB) + 0x3FFF - static_cast<int32_t>(sigALtB);
      if (static_cast<uint32_t>(expZ - 1) < 0x7FFDU) [[likely]] {
        const bool signZ = ((lhs.Top.Raw ^ rhs.Top.Raw) >> 15) != 0;
        const uint64_t hi = sigALtB ? sigA : (sigA >> 1);
        const uint64_t lo = sigALtB ? 0ULL : (sigA << 63);

        // Exact 128-by-64 division via two 64-bit hardware divisions using an upper-bound
        // divisor prefix (sigB >> 32) + 1 so trial quotients never overestimate.
        const uint64_t divHi = (sigB >> 32) + 1ULL;
        const __uint128_t d128 = sigB;
        const __uint128_t dShifted = d128 << 32;
        __uint128_t rem = (static_cast<__uint128_t>(hi) << 64) | lo;

        uint64_t q1 = hi / divHi;
        rem -= (d128 * q1) << 32;
        while (rem >= dShifted) {
          rem -= dShifted;
          ++q1;
        }

        const uint64_t remHi = static_cast<uint64_t>(rem >> 32);
        uint64_t q0 = remHi / divHi;
        rem -= d128 * q0;
        while (rem >= d128) {
          rem -= d128;
          ++q0;
        }

        const uint64_t q = (q1 << 32) + q0;
        const uint64_t r = static_cast<uint64_t>(rem);
        uint64_t sigZExtra = 0;
        if (r != 0) {
          const uint64_t halfDiff = sigB - r;
          if (r < halfDiff) {
            sigZExtra = 1ULL;
          } else if (r == halfDiff) {
            sigZExtra = IntegerBit;
          } else {
            sigZExtra = IntegerBit | 1ULL;
          }
        }
        return RoundPackNormalExtF80(state, signZ, expZ, q, sigZExtra, state->roundingPrecision);
      }
    }
    return extF80_div(state, lhs, rhs);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FRNDINT(softfloat_state* state, const X80SoftFloat& lhs) {
    return FRNDINT(state, lhs, state->roundingMode);
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FRNDINT(softfloat_state* state, const X80SoftFloat& lhs, uint_fast8_t RoundMode) {
    if (RoundMode <= softfloat_round_near_maxMag) [[likely]] {
      const uint16_t uiA64 = lhs.Top.Raw;
      const uint16_t signUI64 = uiA64 & 0x8000U;
      const uint16_t exp = uiA64 & 0x7FFFU;
      const uint64_t sigA = lhs.Significand;
      if ((sigA & IntegerBit) != 0 && exp != 0x7FFFU) [[likely]] {
        if (exp >= 0x403EU) {
          return lhs;
        }
        if (exp <= 0x3FFEU) {
          bool mag1 = false;
          if (RoundMode == softfloat_round_near_even) {
            mag1 = (exp == 0x3FFEU) && ((sigA & ~IntegerBit) != 0);
          } else if (RoundMode == softfloat_round_near_maxMag) {
            mag1 = (exp == 0x3FFEU);
          } else if (RoundMode == softfloat_round_min) {
            mag1 = (signUI64 != 0);
          } else if (RoundMode == softfloat_round_max) {
            mag1 = (signUI64 == 0);
          }
          X80SoftFloat Result;
          Result.Top.Raw = mag1 ? static_cast<uint16_t>(signUI64 | 0x3FFFU) : signUI64;
          Result.Significand = mag1 ? IntegerBit : 0ULL;
          return Result;
        }
        uint16_t uiZ64 = uiA64;
        const uint64_t lastBitMask = 1ULL << (0x403EU - exp);
        const uint64_t roundBitsMask = lastBitMask - 1;
        uint64_t sigZ = sigA;
        if (RoundMode == softfloat_round_near_even) {
          sigZ += lastBitMask >> 1;
          if ((sigZ & roundBitsMask) == 0) {
            sigZ &= ~lastBitMask;
          }
        } else if (RoundMode == softfloat_round_near_maxMag) {
          sigZ += lastBitMask >> 1;
        } else if (RoundMode == (signUI64 ? softfloat_round_min : softfloat_round_max)) {
          sigZ += roundBitsMask;
        }
        sigZ &= ~roundBitsMask;
        if (sigZ == 0) {
          ++uiZ64;
          sigZ = IntegerBit;
        }
        X80SoftFloat Result;
        Result.Top.Raw = uiZ64;
        Result.Significand = sigZ;
        return Result;
      }
      if (sigA == 0 && exp != 0x7FFFU) {
        X80SoftFloat Result;
        Result.Top.Raw = signUI64;
        Result.Significand = 0ULL;
        return Result;
      }
    }
    return extF80_roundToInt(state, lhs, RoundMode, false);
  }

  FEXCORE_PRESERVE_ALL_ATTR static void
  FCMP(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs, bool* eq, bool* lt, bool* nan) {
    // Match SoftFloat's extF80_lt + isNaNExtF80UI bit-for-bit without an out-of-line call.
    const uint16_t uiA64 = lhs.Top.Raw;
    const uint64_t uiA0 = lhs.Significand;
    const uint16_t uiB64 = rhs.Top.Raw;
    const uint64_t uiB0 = rhs.Significand;
    const uint16_t expA = uiA64 & 0x7FFFU;
    const uint16_t expB = uiB64 & 0x7FFFU;
    if ((expA == 0x7FFFU && (uiA0 & ~IntegerBit)) || (expB == 0x7FFFU && (uiB0 & ~IntegerBit))) [[unlikely]] {
      state->exceptionFlags |= softfloat_flag_invalid;
      *nan = true;
      *lt = false;
      *eq = false;
      return;
    }
    *nan = false;
    const bool signA = (uiA64 >> 15) != 0;
    const bool signB = (uiB64 >> 15) != 0;
    const bool nonZero = ((expA | expB) | uiA0 | uiB0) != 0;
    if (signA != signB) {
      *eq = !nonZero;
      *lt = signA && nonZero;
    } else if (uiA64 == uiB64 && uiA0 == uiB0) {
      *eq = true;
      *lt = false;
    } else {
      *eq = false;
      const bool rawLt = (uiA64 < uiB64) || (uiA64 == uiB64 && uiA0 < uiB0);
      *lt = signA ^ rawLt;
    }
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat F2XM1(softfloat_state* state, const X80SoftFloat& lhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[lhs]; # st0
    f2xm1; # st0 = 2^st(0) - 1
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs)
        : "st");

    return Result;
#else
    auto Src1_d = lhs.ToFMax(state);
    auto Result = FEXCore::cephes_128bit::exp2l(Src1_d);

    static const float128_t one {0x0ULL, 0x3fff000000000000ULL};
    return X80SoftFloat(state, f128_sub(state, Result, one));
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FYL2X(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[rhs]; # st(1)
    fldt %[lhs]; # st(0)
    fyl2x; # st(1) * log2l(st(0))
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs), [rhs] "m"(rhs)
        : "st", "st(1)");

    return Result;
#else
    auto Src1_d = lhs.ToFMax(state);
    auto Src2_d = rhs.ToFMax(state);

    auto Tmp = f128_mul(state, Src2_d, FEXCore::cephes_128bit::log2l(Src1_d));
    return X80SoftFloat(state, Tmp);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FYL2XP1(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs) {
#ifdef DEBUG_X86_FLOAT
    return FYL2X(state, FADD(state, lhs, i32_to_extF80(1)), rhs);
#else
    // The sum has more than the 64 bits of an x87 register.
    static const float128_t one {0x0ULL, 0x3fff000000000000ULL};
    auto Sum = f128_add(state, lhs.ToFMax(state), one);
    return X80SoftFloat(state, f128_mul(state, rhs.ToFMax(state), FEXCore::cephes_128bit::log2l(Sum)));
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FATAN(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[lhs];
    fldt %[rhs];
    fpatan;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs), [rhs] "m"(rhs)
        : "st", "st(1)");

    return Result;
#else
    BIGFLOAT Src1_d = lhs.ToFMax(state);
    BIGFLOAT Src2_d = rhs.ToFMax(state);
    BIGFLOAT Tmp = FEXCore::cephes_128bit::atan2l(Src1_d, Src2_d);
    return X80SoftFloat(state, Tmp);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FTAN(softfloat_state* state, const X80SoftFloat& lhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[lhs]; # st0
    fptan;
    ffreep %%st(0);
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs)
        : "st");

    return Result;
#else
    X80SoftFloat result;
    if (HandleInfinityOp(state, lhs, result)) {
      return result;
    }

    BIGFLOAT Src_d = lhs.ToFMax(state);
    Src_d = FEXCore::cephes_128bit::tanl(Src_d);
    return X80SoftFloat(state, Src_d);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FSIN(softfloat_state* state, const X80SoftFloat& lhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[lhs]; # st0
    fsin;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs)
        : "st");

    return Result;
#else
    X80SoftFloat result;
    if (HandleInfinityOp(state, lhs, result)) {
      return result;
    }

    BIGFLOAT Src_d = lhs.ToFMax(state);
    Src_d = FEXCore::cephes_128bit::sinl(Src_d);
    return X80SoftFloat(state, Src_d);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FCOS(softfloat_state* state, const X80SoftFloat& lhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[lhs]; # st0
    fcos;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs)
        : "st");

    return Result;
#else
    X80SoftFloat result;
    if (HandleInfinityOp(state, lhs, result)) {
      return result;
    }

    BIGFLOAT Src_d = lhs.ToFMax(state);
    Src_d = FEXCore::cephes_128bit::cosl(Src_d);
    return X80SoftFloat(state, Src_d);
#endif
  }

  FEXCORE_PRESERVE_ALL_ATTR static X80SoftFloat FSQRT(softfloat_state* state, const X80SoftFloat& lhs) {
#ifdef DEBUG_X86_FLOAT
    BIGFLOAT Result;
    asm(R"(
    fninit;
    fldt %[lhs]; # st0
    fsqrt;
    fstpt %[result];
    )"
        : [result] "=m"(Result)
        : [lhs] "m"(lhs)
        : "st");

    return Result;
#else
    return extF80_sqrt(state, lhs);
#endif
  }

  float ToF32(softfloat_state* state) const {
    const uint32_t sign = Top.Sign;
    const uint32_t exp = Top.Exponent;
    const uint64_t sig = Significand;
    const uint32_t exp32 = exp - 0x3F81U;
    const uint_fast8_t roundingMode = state->roundingMode;
    if (exp32 < 0xFDU && roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      uint32_t sig32 = static_cast<uint32_t>((sig >> 33) | static_cast<uint64_t>((sig & 0x1FFFFFFFFULL) != 0));
      const bool roundNearEven = (roundingMode == softfloat_round_near_even);
      uint32_t roundIncrement = 0x40U;
      if (!roundNearEven && roundingMode != softfloat_round_near_maxMag) {
        roundIncrement = (roundingMode == (sign ? softfloat_round_min : softfloat_round_max)) ? 0x7FU : 0U;
      }
      const uint32_t roundBits = sig32 & 0x7FU;
      sig32 = (sig32 + roundIncrement) >> 7;
      if (roundBits != 0) {
        state->exceptionFlags |= softfloat_flag_inexact;
      }
      sig32 &= ~static_cast<uint32_t>((roundBits == 0x40U) & roundNearEven);
      const uint32_t packedExp = sig32 ? exp32 : 0U;
      const uint32_t uiZ = (sign << 31) + (packedExp << 23) + sig32;
      return std::bit_cast<float>(uiZ);
    }
    if ((exp | sig) == 0) {
      return std::bit_cast<float>(sign << 31);
    }
    if (exp == 0x7FFFU && (sig & ~IntegerBit) == 0) {
      return std::bit_cast<float>((sign << 31) | 0x7F800000U);
    }
    const float32_t Result = extF80_to_f32(state, *this);
    return std::bit_cast<float>(Result);
  }

  double ToF64(softfloat_state* state) const {
    const uint64_t sign = Top.Sign;
    const uint32_t exp = Top.Exponent;
    const uint64_t sig = Significand;
    const uint32_t exp64 = exp - 0x3C01U;
    const uint_fast8_t roundingMode = state->roundingMode;
    if (exp64 < 0x7FDU && roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      uint64_t sig64 = (sig >> 1) | (sig & 1ULL);
      const bool roundNearEven = (roundingMode == softfloat_round_near_even);
      uint32_t roundIncrement = 0x200U;
      if (!roundNearEven && roundingMode != softfloat_round_near_maxMag) {
        roundIncrement = (roundingMode == (sign ? softfloat_round_min : softfloat_round_max)) ? 0x3FFU : 0U;
      }
      const uint32_t roundBits = static_cast<uint32_t>(sig64) & 0x3FFU;
      sig64 = (sig64 + roundIncrement) >> 10;
      if (roundBits != 0) {
        state->exceptionFlags |= softfloat_flag_inexact;
      }
      sig64 &= ~static_cast<uint64_t>((roundBits == 0x200U) & roundNearEven);
      const uint64_t packedExp = sig64 ? static_cast<uint64_t>(exp64) : 0ULL;
      const uint64_t uiZ = (sign << 63) + (packedExp << 52) + sig64;
      return std::bit_cast<double>(uiZ);
    }
    if ((exp | sig) == 0) {
      return std::bit_cast<double>(sign << 63);
    }
    if (exp == 0x7FFFU && (sig & ~IntegerBit) == 0) {
      return std::bit_cast<double>((sign << 63) | 0x7FF0000000000000ULL);
    }
    const float64_t Result = extF80_to_f64(state, *this);
    return std::bit_cast<double>(Result);
  }

  FEXCore::VectorRegType ToVector() const {
    // Pack the 10-byte x87 value into a zero-extended 16-byte vector via two
    // 64-bit words so ARM64 emits fmov/ldr + ins without a constant-pool mask.
    const uint64_t Words[2] {Significand, Top.Raw};
    return std::bit_cast<FEXCore::VectorRegType>(Words);
  }

  BIGFLOAT ToFMax(softfloat_state* state) const {
#if BIGFLOATSIZE == 16
    // Denormal numbers have the same exponent as the smallest normal ones, and may have the integer bit too. SoftFloat doesn't expect that.
    const uint16_t exp = (Top.Exponent == 0 && (Significand & IntegerBit)) ? 1U : Top.Exponent;
    const uint64_t frac = Significand & ~IntegerBit;
    if (exp == 0x7FFFU && frac != 0) [[unlikely]] {
      extFloat80_t Value = *this;
      const float128_t Result = extF80_to_f128(state, Value);
      return std::bit_cast<BIGFLOAT>(Result);
    }
    const float128_t Result {{
      frac << 49,
      (static_cast<uint64_t>(Top.Sign) << 63) | (static_cast<uint64_t>(exp) << 48) | (frac >> 15),
    }};
    return std::bit_cast<BIGFLOAT>(Result);
#else
    BIGFLOAT result {};
    memcpy(&result, this, sizeof(result));
    return result;
#endif
  }

  int16_t ToI16(softfloat_state* state) const {
    if (Top.Exponent != 0 && (Significand & IntegerBit) == 0) [[unlikely]] {
      ///< Unsupported x87 formats (unnormals, pseudo-infinities, pseudo-NaNs).
      state->exceptionFlags |= softfloat_flag_invalid;
      return INT16_MIN;
    }
    auto rv = ToI32(state);
    if (rv > INT16_MAX || rv < INT16_MIN) [[unlikely]] {
      ///< Indefinite value for 16-bit conversions.
      state->exceptionFlags |= softfloat_flag_invalid;
      return INT16_MIN;
    } else {
      return static_cast<int16_t>(rv);
    }
  }

  int32_t ToI32(softfloat_state* state) const {
    const uint_fast8_t roundingMode = state->roundingMode;
    if (roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      const bool sign = Top.Sign != 0;
      int32_t shiftDist = 0x4032 - static_cast<int32_t>(Top.Exponent);
      if (shiftDist <= 0) {
        shiftDist = 1;
      }
      uint64_t shifted = (shiftDist < 63) ? ((Significand >> shiftDist) | static_cast<uint64_t>((Significand << (64 - shiftDist)) != 0)) :
                                            static_cast<uint64_t>(Significand != 0);
      uint32_t roundIncrement = 0x800U;
      if (roundingMode != softfloat_round_near_even && roundingMode != softfloat_round_near_maxMag) {
        roundIncrement = (roundingMode == (sign ? softfloat_round_min : softfloat_round_max)) ? 0xFFFU : 0U;
      }
      const uint32_t roundBits = static_cast<uint32_t>(shifted) & 0xFFFU;
      shifted += roundIncrement;
      if (shifted & 0xFFFFF00000000000ULL) [[unlikely]] {
        state->exceptionFlags |= softfloat_flag_invalid;
        return INT32_MIN;
      }
      uint32_t sig32 = static_cast<uint32_t>(shifted >> 12);
      if (roundBits == 0x800U && roundingMode == softfloat_round_near_even) {
        sig32 &= ~1U;
      }
      const int32_t z = static_cast<int32_t>(sign ? (0U - sig32) : sig32);
      if (z && ((z < 0) != sign)) [[unlikely]] {
        state->exceptionFlags |= softfloat_flag_invalid;
        return INT32_MIN;
      }
      return z;
    }
    return extF80_to_i32(state, *this, roundingMode, false);
  }

  int64_t ToI64(softfloat_state* state) const {
    const uint_fast8_t roundingMode = state->roundingMode;
    if (roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      const bool sign = Top.Sign != 0;
      const int32_t shiftDist = 0x403E - static_cast<int32_t>(Top.Exponent);
      if (shiftDist < 0) [[unlikely]] {
        state->exceptionFlags |= softfloat_flag_invalid;
        return INT64_MIN;
      }
      uint64_t sig = Significand;
      uint64_t sigExtra = 0;
      if (shiftDist != 0) {
        if (shiftDist < 64) {
          sig = Significand >> shiftDist;
          sigExtra = Significand << (64 - shiftDist);
        } else {
          sig = 0;
          sigExtra = (shiftDist == 64) ? Significand : static_cast<uint64_t>(Significand != 0);
        }
      }
      const bool inc = (roundingMode == softfloat_round_near_even || roundingMode == softfloat_round_near_maxMag) ?
                         (sigExtra >= IntegerBit) :
                         (sigExtra != 0 && roundingMode == (sign ? softfloat_round_min : softfloat_round_max));
      if (inc) {
        ++sig;
        if (sig == 0) [[unlikely]] {
          state->exceptionFlags |= softfloat_flag_invalid;
          return INT64_MIN;
        }
        if (sigExtra == IntegerBit && roundingMode == softfloat_round_near_even) {
          sig &= ~1ULL;
        }
      }
      const int64_t z = static_cast<int64_t>(sign ? (0ULL - sig) : sig);
      if (z && ((z < 0) != sign)) [[unlikely]] {
        state->exceptionFlags |= softfloat_flag_invalid;
        return INT64_MIN;
      }
      return z;
    }
    return extF80_to_i64(state, *this, roundingMode, false);
  }

  uint64_t ToUI64(softfloat_state* state) const {
    const uint_fast8_t roundingMode = state->roundingMode;
    if (roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      const bool sign = Top.Sign != 0;
      const int32_t shiftDist = 0x403E - static_cast<int32_t>(Top.Exponent);
      if (shiftDist < 0) [[unlikely]] {
        state->exceptionFlags |= softfloat_flag_invalid;
        return UINT64_MAX;
      }
      uint64_t sig = Significand;
      uint64_t sigExtra = 0;
      if (shiftDist != 0) {
        if (shiftDist < 64) {
          sig = Significand >> shiftDist;
          sigExtra = Significand << (64 - shiftDist);
        } else {
          sig = 0;
          sigExtra = (shiftDist == 64) ? Significand : static_cast<uint64_t>(Significand != 0);
        }
      }
      if (roundingMode == softfloat_round_near_even || roundingMode == softfloat_round_near_maxMag) {
        if (sigExtra >= IntegerBit) {
          ++sig;
          if (sig == 0) [[unlikely]] {
            state->exceptionFlags |= softfloat_flag_invalid;
            return UINT64_MAX;
          }
          if (sigExtra == IntegerBit && roundingMode == softfloat_round_near_even) {
            sig &= ~1ULL;
          }
        }
      } else if (sign) {
        if ((sig | sigExtra) == 0) {
          return 0;
        }
        if (roundingMode == softfloat_round_min) [[unlikely]] {
          state->exceptionFlags |= softfloat_flag_invalid;
          return UINT64_MAX;
        }
      } else if (roundingMode == softfloat_round_max && sigExtra != 0) {
        ++sig;
        if (sig == 0) [[unlikely]] {
          state->exceptionFlags |= softfloat_flag_invalid;
          return UINT64_MAX;
        }
      }
      if (sign && sig != 0) [[unlikely]] {
        state->exceptionFlags |= softfloat_flag_invalid;
        return UINT64_MAX;
      }
      return sig;
    }
    return extF80_to_ui64(state, *this, roundingMode, false);
  }

  static X80SoftFloat FromI32(const int32_t rhs) {
    if (rhs == 0) {
      return X80SoftFloat(0, 0, 0);
    }
    const bool Sign = rhs < 0;
    const uint32_t Mag = Sign ? static_cast<uint32_t>(0U - static_cast<uint32_t>(rhs)) : static_cast<uint32_t>(rhs);
    const int Shift = std::countl_zero(Mag);
    return X80SoftFloat(Sign, static_cast<uint16_t>(0x3FFF + 31 - Shift), static_cast<uint64_t>(Mag) << (32 + Shift));
  }

  static X80SoftFloat FromUI64(const uint64_t rhs) {
    if (rhs == 0) {
      return X80SoftFloat(0, 0, 0);
    }
    const int Shift = std::countl_zero(rhs);
    return X80SoftFloat(0, static_cast<uint16_t>(0x3FFF + 63 - Shift), rhs << Shift);
  }

  void operator=(const int16_t rhs) {
    *this = FromI32(rhs);
  }

  void operator=(const int32_t rhs) {
    *this = FromI32(rhs);
  }

  void operator=(const uint64_t rhs) {
    *this = FromUI64(rhs);
  }

#if BIGFLOATSIZE == 10
  void operator=(const long double rhs) {
    memcpy(this, &rhs, sizeof(rhs));
  }
#endif

  operator void*() {
    return reinterpret_cast<void*>(this);
  }

  X80SoftFloat(extFloat80_t rhs) {
    Significand = rhs.signif;
    Top.Raw = rhs.signExp;
  }

  X80SoftFloat(softfloat_state* state, const float rhs) {
    const uint32_t uiA = std::bit_cast<uint32_t>(rhs);
    const uint16_t sign = static_cast<uint16_t>(uiA >> 31);
    const uint32_t exp = (uiA >> 23) & 0xFFU;
    const uint32_t frac = uiA & 0x007FFFFFU;
    if (exp - 1U < 0xFEU) [[likely]] {
      Significand = (static_cast<uint64_t>(frac) | 0x00800000ULL) << 40;
      Top.Raw = static_cast<uint16_t>((sign << 15) | (exp + 0x3F80U));
      return;
    }
    if (exp == 0) {
      if (frac == 0) {
        Significand = 0;
        Top.Raw = static_cast<uint16_t>(sign << 15);
      } else {
        const uint32_t clz = static_cast<uint32_t>(std::countl_zero(frac));
        Significand = static_cast<uint64_t>(frac) << (32U + clz);
        Top.Raw = static_cast<uint16_t>((sign << 15) | (0x3F89U - clz));
      }
      return;
    }
    // exp == 0xFF (Infinity or NaN)
    Top.Raw = static_cast<uint16_t>((sign << 15) | 0x7FFFU);
    if (frac == 0) {
      Significand = IntegerBit;
    } else {
      if ((frac & 0x00400000U) == 0) {
        state->exceptionFlags |= softfloat_flag_invalid;
      }
      Significand = 0xC000000000000000ULL | (static_cast<uint64_t>(frac) << 40);
    }
  }

  X80SoftFloat(softfloat_state* state, const double rhs) {
    const uint64_t uiA = std::bit_cast<uint64_t>(rhs);
    const uint16_t sign = static_cast<uint16_t>(uiA >> 63);
    const uint32_t exp = static_cast<uint32_t>((uiA >> 52) & 0x7FFU);
    const uint64_t frac = uiA & 0x000FFFFFFFFFFFFFULL;
    if (exp - 1U < 0x7FEU) [[likely]] {
      Significand = (frac | 0x0010000000000000ULL) << 11;
      Top.Raw = static_cast<uint16_t>((sign << 15) | (exp + 0x3C00U));
      return;
    }
    if (exp == 0) {
      if (frac == 0) {
        Significand = 0;
        Top.Raw = static_cast<uint16_t>(sign << 15);
      } else {
        const uint32_t clz = static_cast<uint32_t>(std::countl_zero(frac));
        Significand = frac << clz;
        Top.Raw = static_cast<uint16_t>((sign << 15) | (0x3C0CU - clz));
      }
      return;
    }
    // exp == 0x7FF (Infinity or NaN)
    Top.Raw = static_cast<uint16_t>((sign << 15) | 0x7FFFU);
    if (frac == 0) {
      Significand = IntegerBit;
    } else {
      if ((frac & 0x0008000000000000ULL) == 0) {
        state->exceptionFlags |= softfloat_flag_invalid;
      }
      Significand = 0xC000000000000000ULL | (frac << 11);
    }
  }

  X80SoftFloat(softfloat_state* state, BIGFLOAT rhs) {
#if BIGFLOATSIZE == 16
    const float128_t f128 = std::bit_cast<float128_t>(rhs);
    const uint64_t uiA64 = f128.v[1];
    const uint64_t uiA0 = f128.v[0];
    const bool sign = (uiA64 >> 63) != 0;
    const uint32_t exp = static_cast<uint32_t>((uiA64 >> 48) & 0x7FFFU);
    const uint64_t frac64 = uiA64 & 0x0000FFFFFFFFFFFFULL;
    if (exp - 1U < 0x7FFDU && state->roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      const uint64_t sigHi = ((frac64 | 0x0001000000000000ULL) << 15) | (uiA0 >> 49);
      const uint64_t sigLo = uiA0 << 15;
      *this = RoundPackNormalExtF80(state, sign, static_cast<int32_t>(exp), sigHi, sigLo, 80);
      return;
    }
    if (exp == 0 && (frac64 | uiA0) == 0) {
      Significand = 0;
      Top.Raw = static_cast<uint16_t>(static_cast<uint16_t>(sign) << 15);
      return;
    }
    if (exp == 0x7FFFU && (frac64 | uiA0) == 0) {
      Significand = IntegerBit;
      Top.Raw = static_cast<uint16_t>((static_cast<uint16_t>(sign) << 15) | 0x7FFFU);
      return;
    }
    *this = f128_to_extF80(state, f128);
#else
    *this = std::bit_cast<long double>(rhs);
#endif
  }

  X80SoftFloat(const int16_t rhs)
    : X80SoftFloat(FromI32(rhs)) {}

  X80SoftFloat(const int32_t rhs)
    : X80SoftFloat(FromI32(rhs)) {}

  X80SoftFloat(const FEXCore::VectorRegType rhs) {
    // Symmetric to ToVector(): extract 64-bit significand + 16-bit signExp in registers
    // without spilling the 16-byte Q register to the stack for a 10-byte memcpy.
    const auto Words = std::bit_cast<std::array<uint64_t, 2>>(rhs);
    Significand = Words[0];
    Top.Raw = static_cast<uint16_t>(Words[1]);
  }

  void operator=(extFloat80_t rhs) {
    Significand = rhs.signif;
    Top.Raw = rhs.signExp;
  }

  operator FEXCore::VectorRegType() const {
    return ToVector();
  }

  operator extFloat80_t() const {
    extFloat80_t Result {};
    Result.signif = Significand;
    Result.signExp = Top.Raw;
    return Result;
  }

  static bool IsNan(const X80SoftFloat& lhs) {
    return (lhs.Top.Exponent == 0x7FFF) && (lhs.Significand & IntegerBit) && (lhs.Significand & Bottom62Significand);
  }

  static bool SignBit(const X80SoftFloat& lhs) {
    return lhs.Top.Sign;
  }

private:
  static constexpr uint64_t IntegerBit = (1ULL << 63);
  static constexpr uint64_t Bottom62Significand = ((1ULL << 62) - 1);

  // Rounds and packs a strictly normal extF80 significand (exp in [1, 0x7FFD],
  // bit 63 of sig set, roundingMode <= softfloat_round_near_maxMag) with bit-exact
  // SoftFloat-3e rounding and inexact flag semantics.
  static X80SoftFloat RoundPackNormalExtF80(softfloat_state* state, bool sign, int32_t exp, uint64_t sig, uint64_t sigExtra, uint_fast8_t prec) {
    const uint_fast8_t roundingMode = state->roundingMode;
    const bool roundNearEven = (roundingMode == softfloat_round_near_even);
    if (prec == 80 || (prec != 64 && prec != 32)) [[likely]] {
      if (sigExtra != 0) {
        state->exceptionFlags |= softfloat_flag_inexact;
        bool doIncrement;
        if (roundNearEven || roundingMode == softfloat_round_near_maxMag) {
          doIncrement = (sigExtra >= IntegerBit);
        } else {
          doIncrement = (roundingMode == (sign ? softfloat_round_min : softfloat_round_max));
        }
        if (doIncrement) {
          ++sig;
          if (sig == 0) {
            ++exp;
            sig = IntegerBit;
          } else if (roundNearEven && sigExtra == IntegerBit) {
            sig &= ~1ULL;
          }
        }
      }
      return X80SoftFloat(sign, static_cast<uint16_t>(exp), sig);
    }

    const uint64_t roundMask = (prec == 64) ? 0x00000000000007FFULL : 0x000000FFFFFFFFFFULL;
    uint64_t roundIncrement = (prec == 64) ? 0x0000000000000400ULL : 0x0000008000000000ULL;
    sig |= static_cast<uint64_t>(sigExtra != 0);
    if (!roundNearEven && roundingMode != softfloat_round_near_maxMag) {
      roundIncrement = (roundingMode == (sign ? softfloat_round_min : softfloat_round_max)) ? roundMask : 0ULL;
    }
    const uint64_t roundBits = sig & roundMask;
    if (roundBits != 0) {
      state->exceptionFlags |= softfloat_flag_inexact;
    }
    sig += roundIncrement;
    if (sig < roundIncrement) {
      ++exp;
      sig = IntegerBit;
    }
    const uint64_t tieBits = roundMask + 1;
    uint64_t clearMask = roundMask;
    if (roundNearEven && (roundBits << 1) == tieBits) {
      clearMask |= tieBits;
    }
    sig &= ~clearMask;
    return X80SoftFloat(sign, static_cast<uint16_t>(exp), sig);
  }

  static X80SoftFloat AddSubExtF80(softfloat_state* state, const X80SoftFloat& lhs, const X80SoftFloat& rhs, bool Sub) {
    const uint16_t uiA64 = lhs.Top.Raw;
    const uint16_t uiB64 = rhs.Top.Raw ^ (Sub ? 0x8000U : 0U);
    const uint16_t expA = uiA64 & 0x7FFFU;
    const uint16_t expB = uiB64 & 0x7FFFU;
    const uint64_t sigA = lhs.Significand;
    const uint64_t sigB = rhs.Significand;
    if (static_cast<uint32_t>(expA - 1U) < 0x7FFEU && static_cast<uint32_t>(expB - 1U) < 0x7FFEU && ((sigA & sigB) & IntegerBit) != 0 &&
        state->roundingMode <= softfloat_round_near_maxMag) [[likely]] {
      const bool signA = (uiA64 >> 15) != 0;
      const bool signB = (uiB64 >> 15) != 0;
      const int32_t expDiff = static_cast<int32_t>(expA) - static_cast<int32_t>(expB);
      if (signA == signB) {
        int32_t expZ;
        uint64_t sigZ;
        uint64_t sigZExtra;
        if (expDiff == 0) {
          expZ = static_cast<int32_t>(expA) + 1;
          if (expZ <= 0x7FFD) [[likely]] {
            const uint64_t sum = sigA + sigB;
            sigZExtra = sum << 63;
            sigZ = (sum >> 1) | IntegerBit;
            return RoundPackNormalExtF80(state, signA, expZ, sigZ, sigZExtra, state->roundingPrecision);
          }
        } else {
          uint64_t bigSig;
          uint64_t smallSig;
          uint32_t dist;
          if (expDiff > 0) {
            expZ = expA;
            bigSig = sigA;
            smallSig = sigB;
            dist = static_cast<uint32_t>(expDiff);
          } else {
            expZ = expB;
            bigSig = sigB;
            smallSig = sigA;
            dist = static_cast<uint32_t>(-expDiff);
          }
          uint64_t alignedSmall;
          if (dist < 64) {
            alignedSmall = smallSig >> dist;
            sigZExtra = smallSig << (64 - dist);
          } else if (dist == 64) {
            alignedSmall = 0;
            sigZExtra = smallSig;
          } else {
            alignedSmall = 0;
            sigZExtra = 1ULL;
          }
          sigZ = bigSig + alignedSmall;
          if ((sigZ & IntegerBit) == 0) {
            sigZExtra = (sigZ << 63) | static_cast<uint64_t>(sigZExtra != 0);
            sigZ = (sigZ >> 1) | IntegerBit;
            ++expZ;
          }
          if (static_cast<uint32_t>(expZ - 1) < 0x7FFDU) [[likely]] {
            return RoundPackNormalExtF80(state, signA, expZ, sigZ, sigZExtra, state->roundingPrecision);
          }
        }
      } else {
        bool signZ = signA;
        int32_t expZ;
        uint64_t diffHi;
        uint64_t diffLo;
        if (expDiff == 0) {
          if (sigA == sigB) {
            return X80SoftFloat(state->roundingMode == softfloat_round_min ? 1 : 0, 0, 0);
          }
          expZ = expA;
          diffLo = 0;
          if (sigA > sigB) {
            diffHi = sigA - sigB;
          } else {
            signZ = !signZ;
            diffHi = sigB - sigA;
          }
        } else {
          uint64_t bigSig;
          uint64_t smallSig;
          uint32_t dist;
          if (expDiff > 0) {
            expZ = expA;
            bigSig = sigA;
            smallSig = sigB;
            dist = static_cast<uint32_t>(expDiff);
          } else {
            signZ = !signZ;
            expZ = expB;
            bigSig = sigB;
            smallSig = sigA;
            dist = static_cast<uint32_t>(-expDiff);
          }
          uint64_t alignedHi;
          uint64_t alignedLo;
          if (dist < 64) {
            alignedHi = smallSig >> dist;
            alignedLo = smallSig << (64 - dist);
          } else if (dist < 127) {
            const uint32_t subDist = dist - 64;
            alignedHi = 0;
            alignedLo = (smallSig >> subDist) | static_cast<uint64_t>((smallSig & ((1ULL << subDist) - 1)) != 0);
          } else {
            alignedHi = 0;
            alignedLo = 1ULL;
          }
          diffLo = 0ULL - alignedLo;
          diffHi = bigSig - alignedHi - static_cast<uint64_t>(alignedLo != 0);
        }
        if (diffHi == 0) {
          expZ -= 64;
          diffHi = diffLo;
          diffLo = 0;
        }
        const int shift = std::countl_zero(diffHi);
        expZ -= shift;
        if (shift != 0) {
          diffHi = (diffHi << shift) | (diffLo >> (64 - shift));
          diffLo <<= shift;
        }
        if (static_cast<uint32_t>(expZ - 1) < 0x7FFDU) [[likely]] {
          return RoundPackNormalExtF80(state, signZ, expZ, diffHi, diffLo, state->roundingPrecision);
        }
      }
    }
    return Sub ? extF80_sub(state, lhs, rhs) : extF80_add(state, lhs, rhs);
  }

  // Helper function to check for infinity and set invalid operation flag.
  // Returns true if infinity is dealt with, false otherwise.
  FEXCORE_PRESERVE_ALL_ATTR static bool HandleInfinityOp(softfloat_state* state, const X80SoftFloat& arg, X80SoftFloat& result) {
    if (arg.Top.Exponent == 0x7FFF && arg.Significand == 0x8000000000000000ULL) {
      state->exceptionFlags |= softfloat_flag_invalid;
      // Return QNaN.
      result.Top.Raw = 0x7FFF;
      result.Significand = 0xC000000000000000ULL;
      return true;
    }
    return false;
  }
};

static_assert(sizeof(X80SoftFloat) == 10, "tword must be 10bytes in size");
