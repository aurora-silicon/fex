// SPDX-License-Identifier: MIT
#pragma once
#include "Common/SoftFloat.h"
#include "Common/X87Math.h"

#include "Interface/Core/Interpreter/Fallbacks/FallbackOpHandler.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/SHMStats.h>

#include <bit>
#include <cmath>
#include <cstdint>

namespace FEXCore::CPU {
[[gnu::noinline, gnu::cold]]
FEXCORE_PRESERVE_ALL_ATTR static void LogInvalidPrecisionMode(uint32_t PC) {
  LOGMAN_MSG_A_FMT("Invalid x87 precision mode, {}", PC);
}

template<bool Force80BitPrecision = false>
FEXCORE_PRESERVE_ALL_ATTR static inline softfloat_state SoftFloatStateFromFCW(uint16_t FCW) {
  static_assert(softfloat_round_near_even == 0 && softfloat_round_minMag == 1 && softfloat_round_min == 2 && softfloat_round_max == 3,
                "SoftFloat rounding mode enum values changed");

  softfloat_state State {};
  State.detectTininess = softfloat_tininess_afterRounding;
  State.exceptionFlags = 0;

  if constexpr (Force80BitPrecision) {
    State.roundingPrecision = 80;
  } else {
    const uint32_t PC = (FCW >> 8) & 3U;
    if (PC == 1) [[unlikely]] {
      LogInvalidPrecisionMode(PC);
    }
    // Map x87 PC (0=32, 1=80, 2=64, 3=80) as (nibble << 4) without memory LUT loads or movk.
    State.roundingPrecision = static_cast<uint8_t>(((0x5452U >> (PC << 2)) & 0xFU) << 4);
  }

  // Map x87 RC (0=near_even, 1=min, 2=max, 3=minMag) -> SoftFloat (0, 2, 3, 1) without memory LUT loads.
  const uint32_t RC = (FCW >> 10) & 3U;
  State.roundingMode = static_cast<uint8_t>((0x78U >> (RC << 1)) & 3U);

  return State;
}

FEXCORE_PRESERVE_ALL_ATTR static inline softfloat_state SoftFloatStateFromFCW(uint16_t FCW, bool Force80BitPrecision) {
  return Force80BitPrecision ? SoftFloatStateFromFCW<true>(FCW) : SoftFloatStateFromFCW<false>(FCW);
}

FEXCORE_PRESERVE_ALL_ATTR static inline void HandleX87Exception(const softfloat_state& State, FEXCore::Core::CpuStateFrame* Frame) {
  // Check for Invalid Operation exception (bit 0 of X87 status word)
  if (State.exceptionFlags & softfloat_flag_invalid) [[unlikely]] {
    Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 1;
  }
}

// Wrapper for SoftFloat state to handle X87 exceptions
template<bool Force80BitPrecision = false>
class ScopedSoftFloatState {
public:
  FEXCORE_PRESERVE_ALL_ATTR ScopedSoftFloatState(uint16_t FCW, FEXCore::Core::CpuStateFrame* Frame)
    : State(SoftFloatStateFromFCW<Force80BitPrecision>(FCW))
    , Frame(Frame) { }

  FEXCORE_PRESERVE_ALL_ATTR ~ScopedSoftFloatState() {
    HandleX87Exception(State, Frame);
  }

  // Disable copy and move to ensure RAII semantics
  ScopedSoftFloatState(const ScopedSoftFloatState&) = delete;
  ScopedSoftFloatState& operator=(const ScopedSoftFloatState&) = delete;
  ScopedSoftFloatState(ScopedSoftFloatState&&) = delete;
  ScopedSoftFloatState& operator=(ScopedSoftFloatState&&) = delete;

  softfloat_state State;

private:
  FEXCore::Core::CpuStateFrame* Frame;
};

template<>
struct OpHandlers<IR::OP_F80CVTTO> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle4(uint16_t FCW, float src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const uint32_t Bits = std::bit_cast<uint32_t>(src);
    const uint16_t Sign = static_cast<uint16_t>(Bits >> 31);
    const uint32_t Exp = (Bits >> 23) & 0xFFU;
    const uint32_t Frac = Bits & 0x7F'FFFFU;

    if (Exp != 0 && Exp != 0xFFU) [[likely]] {
      return X80SoftFloat(Sign, static_cast<uint16_t>(Exp + 0x3F80U), (static_cast<uint64_t>(Frac) | 0x0080'0000ULL) << 40);
    }
    if (Exp == 0) {
      if (Frac == 0) {
        return X80SoftFloat(Sign, 0, 0);
      }
      const unsigned Shift = static_cast<unsigned>(std::countl_zero(Frac)) - 8U;
      return X80SoftFloat(Sign, static_cast<uint16_t>(0x3F81U - Shift), static_cast<uint64_t>(Frac) << (40U + Shift));
    }
    if (Frac == 0) {
      return X80SoftFloat(Sign, 0x7FFFU, 0x8000'0000'0000'0000ULL);
    }
    return Slow4(src, Frame);
  }

  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle8(uint16_t FCW, double src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const uint64_t Bits = std::bit_cast<uint64_t>(src);
    const uint16_t Sign = static_cast<uint16_t>(Bits >> 63);
    const uint32_t Exp = static_cast<uint32_t>((Bits >> 52) & 0x7FFULL);
    const uint64_t Frac = Bits & 0x000F'FFFF'FFFF'FFFFULL;

    if (Exp != 0 && Exp != 0x7FFU) [[likely]] {
      return X80SoftFloat(Sign, static_cast<uint16_t>(Exp + 0x3C00U), (Frac | 0x0010'0000'0000'0000ULL) << 11);
    }
    if (Exp == 0) {
      if (Frac == 0) {
        return X80SoftFloat(Sign, 0, 0);
      }
      const unsigned Shift = static_cast<unsigned>(std::countl_zero(Frac)) - 11U;
      return X80SoftFloat(Sign, static_cast<uint16_t>(0x3C01U - Shift), Frac << (11U + Shift));
    }
    if (Frac == 0) {
      return X80SoftFloat(Sign, 0x7FFFU, 0x8000'0000'0000'0000ULL);
    }
    return Slow8(src, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow4(float src, FEXCore::Core::CpuStateFrame* Frame) {
    softfloat_state State {};
    State.detectTininess = softfloat_tininess_afterRounding;
    State.roundingPrecision = 80;
    const X80SoftFloat Result(&State, src);
    HandleX87Exception(State, Frame);
    return Result;
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow8(double src, FEXCore::Core::CpuStateFrame* Frame) {
    softfloat_state State {};
    State.detectTininess = softfloat_tininess_afterRounding;
    State.roundingPrecision = 80;
    const X80SoftFloat Result(&State, src);
    HandleX87Exception(State, Frame);
    return Result;
  }
};

template<>
struct OpHandlers<IR::OP_F80CMP> {
  FEXCORE_PRESERVE_ALL_ATTR static uint64_t handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const X80SoftFloat Lhs = Src1;
    const X80SoftFloat Rhs = Src2;
    const uint16_t LhsTop = Lhs.Top.Raw;
    const uint16_t RhsTop = Rhs.Top.Raw;
    const uint16_t LhsExp = LhsTop & 0x7FFFU;
    const uint16_t RhsExp = RhsTop & 0x7FFFU;
    const uint64_t LhsSig = Lhs.Significand;
    const uint64_t RhsSig = Rhs.Significand;
    constexpr uint64_t NonIntMask = 0x7FFF'FFFF'FFFF'FFFFULL;

    // Match SoftFloat's extF80_lt + X80SoftFloat::FCMP NaN semantics bit-for-bit,
    // raising IE on any NaN encoding (ignoring explicit integer bit).
    if ((LhsExp == 0x7FFFU && (LhsSig & NonIntMask) != 0) || (RhsExp == 0x7FFFU && (RhsSig & NonIntMask) != 0)) [[unlikely]] {
      Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 1;
      // Unordered sets C0/CF (LT), C3/ZF (EQ), and C2/PF (UNORDERED) together.
      return (1ULL << IR::FCMP_FLAG_UNORDERED) | (1ULL << IR::FCMP_FLAG_LT) | (1ULL << IR::FCMP_FLAG_EQ);
    }

    if (((LhsExp | RhsExp) | (LhsSig | RhsSig)) == 0) {
      return 1ULL << IR::FCMP_FLAG_EQ;
    }

    if (LhsTop == RhsTop && LhsSig == RhsSig) {
      return 1ULL << IR::FCMP_FLAG_EQ;
    }

    const bool SignA = (LhsTop >> 15) != 0;
    const bool SignB = (RhsTop >> 15) != 0;
    bool Lt;
    if (SignA != SignB) {
      Lt = SignA;
    } else {
      const bool MagLt = (LhsExp < RhsExp) || (LhsExp == RhsExp && LhsSig < RhsSig);
      Lt = SignA ^ MagLt;
    }
    return Lt ? (1ULL << IR::FCMP_FLAG_LT) : 0ULL;
  }
};

template<>
struct OpHandlers<IR::OP_F80CVT> {
  FEXCORE_PRESERVE_ALL_ATTR static float handle4(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const X80SoftFloat Val = src;
    const uint16_t Exp = Val.Top.Exponent;
    const uint64_t Sig = Val.Significand;
    const bool Sign = Val.Top.Sign != 0;

    if ((Sig & IntegerBit) != 0 && static_cast<uint32_t>(Exp - 0x3F81U) <= 0xFCU) [[likely]] {
      const uint32_t RC = (FCW >> 10) & 3U;
      uint32_t RoundIncrement;
      if (RC == 0) [[likely]] {
        RoundIncrement = 0x40U;
      } else {
        const bool RoundAway = (RC == (Sign ? 1U : 2U));
        RoundIncrement = RoundAway ? 0x7FU : 0U;
      }
      const uint32_t Sig32 = static_cast<uint32_t>((Sig >> 33) | ((Sig & ((1ULL << 33) - 1)) != 0));
      const uint32_t RoundBits = Sig32 & 0x7FU;
      uint32_t PackedSig = (Sig32 + RoundIncrement) >> 7;
      if (RC == 0 && RoundBits == 0x40U) {
        PackedSig &= ~1U;
      }
      const uint32_t Bits = (static_cast<uint32_t>(Sign) << 31) + (static_cast<uint32_t>(Exp - 0x3F81U) << 23) + PackedSig;
      return std::bit_cast<float>(Bits);
    }

    if ((Exp | Sig) == 0) {
      return std::bit_cast<float>(static_cast<uint32_t>(Sign) << 31);
    }
    if (Exp == 0x7FFFU && (Sig & 0x7FFF'FFFF'FFFF'FFFFULL) == 0) {
      return std::bit_cast<float>((static_cast<uint32_t>(Sign) << 31) | 0x7F80'0000U);
    }
    return Slow4(FCW, src, Frame);
  }

  FEXCORE_PRESERVE_ALL_ATTR static double handle8(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const X80SoftFloat Val = src;
    const uint16_t Exp = Val.Top.Exponent;
    const uint64_t Sig = Val.Significand;
    const bool Sign = Val.Top.Sign != 0;

    if ((Sig & IntegerBit) != 0 && static_cast<uint32_t>(Exp - 0x3C01U) <= 0x7FCU) [[likely]] {
      const uint32_t RC = (FCW >> 10) & 3U;
      uint64_t RoundIncrement;
      if (RC == 0) [[likely]] {
        RoundIncrement = 0x200ULL;
      } else {
        const bool RoundAway = (RC == (Sign ? 1U : 2U));
        RoundIncrement = RoundAway ? 0x3FFULL : 0ULL;
      }
      const uint64_t SigJam = (Sig >> 1) | (Sig & 1ULL);
      const uint64_t RoundBits = SigJam & 0x3FFULL;
      uint64_t PackedSig = (SigJam + RoundIncrement) >> 10;
      if (RC == 0 && RoundBits == 0x200ULL) {
        PackedSig &= ~1ULL;
      }
      const uint64_t Bits = (static_cast<uint64_t>(Sign) << 63) + (static_cast<uint64_t>(Exp - 0x3C01U) << 52) + PackedSig;
      return std::bit_cast<double>(Bits);
    }

    if ((Exp | Sig) == 0) {
      return std::bit_cast<double>(static_cast<uint64_t>(Sign) << 63);
    }
    if (Exp == 0x7FFFU && (Sig & 0x7FFF'FFFF'FFFF'FFFFULL) == 0) {
      return std::bit_cast<double>((static_cast<uint64_t>(Sign) << 63) | 0x7FF0'0000'0000'0000ULL);
    }
    return Slow8(FCW, src, Frame);
  }

private:
  static constexpr uint64_t IntegerBit = 1ULL << 63;

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static float Slow4(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    return X80SoftFloat(src).ToF32(&State.State);
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow8(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    return X80SoftFloat(src).ToF64(&State.State);
  }
};

template<>
struct OpHandlers<IR::OP_F80CVTINT> {
  FEXCORE_PRESERVE_ALL_ATTR static int16_t handle2(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    int16_t Out;
    if (TryConvertRound<int16_t, 0x400DU, 0x7FFFULL>(FCW, X80SoftFloat(src), Out)) [[likely]] {
      return Out;
    }
    return Slow2(FCW, src, Frame);
  }

  FEXCORE_PRESERVE_ALL_ATTR static int32_t handle4(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    int32_t Out;
    if (TryConvertRound<int32_t, 0x401DU, 0x7FFF'FFFFULL>(FCW, X80SoftFloat(src), Out)) [[likely]] {
      return Out;
    }
    return Slow4(FCW, src, Frame);
  }

  FEXCORE_PRESERVE_ALL_ATTR static int64_t handle8(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    int64_t Out;
    if (TryConvertRound<int64_t, 0x403DU, 0x7FFF'FFFF'FFFF'FFFFULL>(FCW, X80SoftFloat(src), Out)) [[likely]] {
      return Out;
    }
    return Slow8(FCW, src, Frame);
  }

  FEXCORE_PRESERVE_ALL_ATTR static int16_t handle2t(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    int16_t Out;
    if (TryConvertTrunc<int16_t, 0x400DU>(X80SoftFloat(src), Out)) [[likely]] {
      return Out;
    }
    return Slow2t(src, Frame);
  }

  FEXCORE_PRESERVE_ALL_ATTR static int32_t handle4t(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    int32_t Out;
    if (TryConvertTrunc<int32_t, 0x401DU>(X80SoftFloat(src), Out)) [[likely]] {
      return Out;
    }
    return Slow4t(src, Frame);
  }

  FEXCORE_PRESERVE_ALL_ATTR static int64_t handle8t(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    int64_t Out;
    if (TryConvertTrunc<int64_t, 0x403DU>(X80SoftFloat(src), Out)) [[likely]] {
      return Out;
    }
    return Slow8t(src, Frame);
  }

private:
  static constexpr uint64_t IntegerBit = 1ULL << 63;

  template<typename IntT, uint16_t MaxExp>
  [[gnu::always_inline]]
  static bool TryConvertTrunc(const X80SoftFloat& Val, IntT& Out) {
    const uint16_t Exp = Val.Top.Exponent;
    const uint64_t Sig = Val.Significand;
    if ((Exp | Sig) == 0) {
      Out = 0;
      return true;
    }
    if ((Sig & IntegerBit) == 0 || Exp > MaxExp) [[unlikely]] {
      return false;
    }
    if (Exp < 0x3FFFU) {
      Out = 0;
      return true;
    }
    const unsigned Shift = 0x403EU - Exp;
    const uint64_t Mag = Sig >> Shift;
    Out = static_cast<IntT>(Val.Top.Sign ? (0ULL - Mag) : Mag);
    return true;
  }

  template<typename IntT, uint16_t MaxExp, uint64_t MaxPosMag>
  [[gnu::always_inline]]
  static bool TryConvertRound(uint16_t FCW, const X80SoftFloat& Val, IntT& Out) {
    const uint16_t Exp = Val.Top.Exponent;
    const uint64_t Sig = Val.Significand;
    if ((Exp | Sig) == 0) {
      Out = 0;
      return true;
    }
    if ((Sig & IntegerBit) == 0 || Exp > MaxExp) [[unlikely]] {
      return false;
    }
    const bool Sign = Val.Top.Sign != 0;
    uint64_t Mag;
    uint64_t Frac;
    if (Exp >= 0x3FFFU) {
      const unsigned Shift = 0x403EU - Exp;
      Mag = Sig >> Shift;
      Frac = Sig << (64U - Shift);
    } else {
      Mag = 0;
      Frac = (Exp == 0x3FFEU) ? Sig : 1ULL;
    }

    const uint32_t RC = (FCW >> 10) & 3U;
    bool Inc;
    if (RC == 0) [[likely]] {
      Inc = (Frac > 0x8000'0000'0000'0000ULL) || (Frac == 0x8000'0000'0000'0000ULL && (Mag & 1ULL) != 0);
    } else if (RC == 1) {
      Inc = Sign && Frac != 0;
    } else if (RC == 2) {
      Inc = !Sign && Frac != 0;
    } else {
      Inc = false;
    }

    Mag += Inc;
    const uint64_t Limit = MaxPosMag + static_cast<uint64_t>(Sign);
    if (Mag > Limit) [[unlikely]] {
      return false;
    }
    Out = static_cast<IntT>(Sign ? (0ULL - Mag) : Mag);
    return true;
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static int16_t Slow2(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    return X80SoftFloat(src).ToI16(&State.State);
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static int32_t Slow4(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    return X80SoftFloat(src).ToI32(&State.State);
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static int64_t Slow8(uint16_t FCW, VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    return X80SoftFloat(src).ToI64(&State.State);
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static int16_t Slow2t(VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    softfloat_state State {};
    State.detectTininess = softfloat_tininess_afterRounding;
    State.roundingPrecision = 80;
    State.roundingMode = softfloat_round_minMag;
    const int16_t Result = X80SoftFloat(src).ToI16(&State);
    HandleX87Exception(State, Frame);
    return Result;
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static int32_t Slow4t(VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    softfloat_state State {};
    State.detectTininess = softfloat_tininess_afterRounding;
    State.roundingPrecision = 80;
    State.roundingMode = softfloat_round_minMag;
    const int32_t Result = extF80_to_i32(&State, X80SoftFloat(src), softfloat_round_minMag, false);
    HandleX87Exception(State, Frame);
    return Result;
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static int64_t Slow8t(VectorRegType src, FEXCore::Core::CpuStateFrame* Frame) {
    softfloat_state State {};
    State.detectTininess = softfloat_tininess_afterRounding;
    State.roundingPrecision = 80;
    State.roundingMode = softfloat_round_minMag;
    const int64_t Result = extF80_to_i64(&State, X80SoftFloat(src), softfloat_round_minMag, false);
    HandleX87Exception(State, Frame);
    return Result;
  }
};

template<>
struct OpHandlers<IR::OP_F80CVTTOINT> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle2(uint16_t FCW, int16_t src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    return X80SoftFloat(src);
  }

  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle4(uint16_t FCW, int32_t src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    return X80SoftFloat(src);
  }
};

template<>
struct OpHandlers<IR::OP_F80ROUND> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X80SoftFloat Result;
    if (X87Math::FRNDINT(&Result, FCW, Src1)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    // Zero and infinity stay as they are.
    return X87Math::SpecialNaN(&Result, &State.State, Src1, Src1) ? Result : X80SoftFloat(Src1);
  }
};

template<>
struct OpHandlers<IR::OP_F80F2XM1> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    if (X87Math::F2XM1(&Value, Src1) && X87Math::Round(&Result, FCW, Value)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialF2XM1(&Result, &State.State, Src1)) {
      return Result;
    }
    X87Math::Unrounded Value {};
    X87Math::F2XM1(&Value, Src1); // Again. A value that is passed would cost the fast path a stack frame.
    if (Value.Error && X80SoftFloat(Src1).Top.Exponent < 16383 - 23) {
      // Subtracting 1 at the end costs too many bits for small numbers. The estimate is better.
      Value.Error = 0;
      X87Math::Round(&Result, FCW, Value);
      return Result;
    }
    return X87Math::Choose(FCW, Value, X80SoftFloat::F2XM1(&State.State, Src1));
  }
};

template<>
struct OpHandlers<IR::OP_F80TAN> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    if (X87Math::FPTAN(&Value, Src1) && X87Math::Round(&Result, FCW, Value)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialFSIN(&Result, &State.State, Src1)) {
      return Result;
    }
    X87Math::Unrounded Value {};
    X87Math::FPTAN(&Value, Src1); // Again. A value that is passed would cost the fast path a stack frame.
    return X87Math::Choose(FCW, Value, X80SoftFloat::FTAN(&State.State, Src1));
  }
};

template<>
struct OpHandlers<IR::OP_F80SQRT> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X80SoftFloat Result;
    if (X87Math::FSQRT(&Result, FCW, Src1)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialNaN(&Result, &State.State, Src1, Src1)) {
      return Result;
    }
    return X80SoftFloat::FSQRT(&State.State, Src1);
  }
};

template<>
struct OpHandlers<IR::OP_F80SIN> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    if (X87Math::FSINOrFCOS(&Value, Src1, 0) && X87Math::Round(&Result, FCW, Value)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialFSIN(&Result, &State.State, Src1)) {
      return Result;
    }
    X87Math::Unrounded Value {};
    X87Math::FSINOrFCOS(&Value, Src1, 0); // Again. A value that is passed would cost the fast path a stack frame.
    return X87Math::Choose(FCW, Value, X80SoftFloat::FSIN(&State.State, Src1));
  }
};

template<>
struct OpHandlers<IR::OP_F80COS> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    if (X87Math::FSINOrFCOS(&Value, Src1, 1) && X87Math::Round(&Result, FCW, Value)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialFCOS(&Result, &State.State, Src1)) {
      return Result;
    }
    X87Math::Unrounded Value {};
    X87Math::FSINOrFCOS(&Value, Src1, 1); // Again. A value that is passed would cost the fast path a stack frame.
    return X87Math::Choose(FCW, Value, X80SoftFloat::FCOS(&State.State, Src1));
  }
};

template<>
struct OpHandlers<IR::OP_F80SINCOS> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegPairType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded SinValue, CosValue;
    X80SoftFloat Sin, Cos;
    if (X87Math::FSINCOS(&SinValue, &CosValue, Src1) && X87Math::Round(&Sin, FCW, SinValue) && X87Math::Round(&Cos, FCW, CosValue)) [[likely]] {
      return FEXCore::MakeVectorRegPair(Sin, Cos);
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegPairType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Sin, Cos;
    if (X87Math::SpecialFSIN(&Sin, &State.State, Src1) && X87Math::SpecialFCOS(&Cos, &State.State, Src1)) {
      return FEXCore::MakeVectorRegPair(Sin, Cos);
    }
    X87Math::Unrounded SinValue {}, CosValue {};
    // Again. Values that are passed would cost the fast path a stack frame.
    const bool HasEstimate = X87Math::FSINCOS(&SinValue, &CosValue, Src1);
    if (!HasEstimate || !X87Math::Round(&Sin, FCW, SinValue)) {
      Sin = X87Math::Choose(FCW, SinValue, X80SoftFloat::FSIN(&State.State, Src1));
    }
    if (!HasEstimate || !X87Math::Round(&Cos, FCW, CosValue)) {
      Cos = X87Math::Choose(FCW, CosValue, X80SoftFloat::FCOS(&State.State, Src1));
    }
    return FEXCore::MakeVectorRegPair(Sin, Cos);
  }
};

template<>
struct OpHandlers<IR::OP_F80XTRACT_EXP> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Operand x;
    if (X87Math::Decode(&x, Src1)) [[likely]] {
      return X80SoftFloat(x.Exponent);
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Exponent, Significand;
    X87Math::SpecialFXTRACT(&Exponent, &Significand, &State.State, Src1);
    return Exponent;
  }
};

template<>
struct OpHandlers<IR::OP_F80XTRACT_SIG> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Operand x;
    if (X87Math::Decode(&x, Src1)) [[likely]] {
      return X80SoftFloat(x.Sign, 0x3FFF, x.Significand);
    }
    return Slow(FCW, Src1, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Exponent, Significand;
    X87Math::SpecialFXTRACT(&Exponent, &Significand, &State.State, Src1);
    return Significand;
  }
};

template<>
struct OpHandlers<IR::OP_F80ADD> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    ScopedSoftFloatState State {FCW, Frame};
    return X80SoftFloat::FADD(&State.State, Src1, Src2);
  }
};

template<>
struct OpHandlers<IR::OP_F80SUB> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    ScopedSoftFloatState State {FCW, Frame};
    return X80SoftFloat::FSUB(&State.State, Src1, Src2);
  }
};

template<>
struct OpHandlers<IR::OP_F80MUL> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    ScopedSoftFloatState State {FCW, Frame};
    return X80SoftFloat::FMUL(&State.State, Src1, Src2);
  }
};

template<>
struct OpHandlers<IR::OP_F80DIV> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    ScopedSoftFloatState State {FCW, Frame};
    return X80SoftFloat::FDIV(&State.State, Src1, Src2);
  }
};

template<>
struct OpHandlers<IR::OP_F80FYL2X> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    if (X87Math::FYL2X(&Value, Src1, Src2) && X87Math::Round(&Result, FCW, Value)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Src2, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialFYL2X(&Result, &State.State, Src1, Src2)) {
      return Result;
    }
    X87Math::Unrounded Value {};
    X87Math::FYL2X(&Value, Src1, Src2); // Again. A value that is passed would cost the fast path a stack frame.
    return X87Math::Choose(FCW, Value, X80SoftFloat::FYL2X(&State.State, Src1, Src2));
  }
};

template<>
struct OpHandlers<IR::OP_F80FYL2XP1> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    if (X87Math::FYL2XP1(&Value, Src1, Src2) && X87Math::Round(&Result, FCW, Value)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Src2, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialFYL2XP1(&Result, &State.State, Src1, Src2)) {
      return Result;
    }
    X87Math::Unrounded Value {};
    X87Math::FYL2XP1(&Value, Src1, Src2); // Again. A value that is passed would cost the fast path a stack frame.
    if (Value.Error && X80SoftFloat(Src1).Top.Exponent < 16383 - 24) {
      // Adding 1 first costs too many bits for small numbers. The estimate is better.
      Value.Error = 0;
      X87Math::Round(&Result, FCW, Value);
      return Result;
    }
    return X87Math::Choose(FCW, Value, X80SoftFloat::FYL2XP1(&State.State, Src1, Src2));
  }
};

template<>
struct OpHandlers<IR::OP_F80ATAN> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    if (X87Math::FPATAN(&Value, Src1, Src2) && X87Math::Round(&Result, FCW, Value)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Src2, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    X80SoftFloat Result;
    if (X87Math::SpecialFPATAN(&Result, &State.State, FCW, Src1, Src2)) {
      return Result;
    }
    X87Math::Unrounded Value {};
    X87Math::FPATAN(&Value, Src1, Src2); // Again. A value that is passed would cost the fast path a stack frame.
    return X87Math::Choose(FCW, Value, X80SoftFloat::FATAN(&State.State, Src1, Src2));
  }
};

template<bool Nearest>
struct FPREMHandler {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X80SoftFloat Result;
    uint64_t Quotient = 0;
    if (!X87Math::FPREM(&Result, &Quotient, Src1, Src2, Nearest)) [[unlikely]] {
      Result = Slow(FCW, Src1, Src2, Frame);
      if (X87Math::Classify(Result) == X87Math::OperandClass::NaN) {
        // There is no quotient then. C0 and C3 keep their values, but C1 is always cleared.
        Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 0;
        return Result;
      }
    }
    Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = (Quotient >> 2) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = (Quotient >> 1) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = Quotient & 1;
    return Result;
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    return X87Math::SpecialFPREM(&State.State, Src1, Src2);
  }
};

template<>
struct OpHandlers<IR::OP_F80FPREM1> : FPREMHandler<true> { };

template<>
struct OpHandlers<IR::OP_F80FPREM> : FPREMHandler<false> { };

template<>
struct OpHandlers<IR::OP_F80SCALE> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    X80SoftFloat Result;
    if (X87Math::FSCALE(&Result, FCW, Src1, Src2)) [[likely]] {
      return Result;
    }
    return Slow(FCW, Src1, Src2, Frame);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, VectorRegType Src1, VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};
    return X87Math::SpecialFSCALE(&State.State, Src1, Src2);
  }
};

template<>
struct OpHandlers<IR::OP_F64SIN> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    if (src == 0.0) {
      return src;
    }
    return Slow(src);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src) {
    return sin(src);
  }
};

template<>
struct OpHandlers<IR::OP_F64COS> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    if (src == 0.0) {
      return 1.0;
    }
    return Slow(src);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src) {
    return cos(src);
  }
};

template<>
struct OpHandlers<IR::OP_F64SINCOS> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorScalarF64Pair handle(double src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    if (src == 0.0) {
      return VectorScalarF64Pair {src, 1.0};
    }
    return Slow(src);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorScalarF64Pair Slow(double src) {
    double sin, cos;
#ifdef _WIN32
    sin = ::sin(src);
    cos = ::cos(src);
#else
    sincos(src, &sin, &cos);
#endif
    return VectorScalarF64Pair {sin, cos};
  }
};

template<>
struct OpHandlers<IR::OP_F64TAN> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    if (src == 0.0) {
      return src;
    }
    return Slow(src);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src) {
    return tan(src);
  }
};

template<>
struct OpHandlers<IR::OP_F64F2XM1> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    return exp2(src) - 1.0;
  }
};

template<>
struct OpHandlers<IR::OP_F64ATAN> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src1, double src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    return atan2(src1, src2);
  }
};

template<>
struct OpHandlers<IR::OP_F64FPREM> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src1, double src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    if (std::fabs(src1) < std::fabs(src2)) {
      return src1;
    }
    return Slow(src1, src2);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src1, double src2) {
    return fmod(src1, src2);
  }
};

template<>
struct OpHandlers<IR::OP_F64FPREM1> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src1, double src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const uint64_t Exp2 = (std::bit_cast<uint64_t>(src2) >> 52) & 0x7FFULL;
    if (Exp2 >= 2 && Exp2 < 0x7FFULL && std::fabs(src1) < std::fabs(src2) * 0.5) {
      return src1;
    }
    return Slow(src1, src2);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src1, double src2) {
    return remainder(src1, src2);
  }
};

template<>
struct OpHandlers<IR::OP_F64FYL2X> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src1, double src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const uint64_t Bits = std::bit_cast<uint64_t>(src1);
    if ((Bits & 0x800F'FFFF'FFFF'FFFFULL) == 0) {
      const uint64_t Exp = Bits >> 52;
      if (Exp >= 1 && Exp <= 0x7FEU) {
        return src2 * static_cast<double>(static_cast<int64_t>(Exp) - 1023);
      }
    }
    return Slow(src1, src2);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src1, double src2) {
    return src2 * log2(src1);
  }
};

template<>
struct OpHandlers<IR::OP_F64FYL2XP1> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src1, double src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    if (src1 == 0.0) {
      return src2 * 0.0;
    }
    return Slow(src1, src2);
  }

private:
  [[gnu::noinline]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src1, double src2) {
    return src2 * log2(1.0 + src1);
  }
};

template<>
struct OpHandlers<IR::OP_F64SCALE> {
  FEXCORE_PRESERVE_ALL_ATTR static double handle(double src1, double src2, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    if (src1 == 0.0) { // src1 might be +/- zero
      return src1;     // this will return negative or positive zero if when appropriate
    }
    const double trun = trunc(src2);
    if (std::fabs(trun) < 1024.0) [[likely]] {
      const int64_t Exp = static_cast<int64_t>(trun);
      if (Exp != -1023) [[likely]] {
        const double Scale = std::bit_cast<double>(static_cast<uint64_t>(Exp + 1023) << 52);
        return src1 * Scale;
      }
    }
    return Slow(src1, trun);
  }

private:
  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static double Slow(double src1, double trun) {
    return src1 * exp2(trun);
  }
};

template<>
struct OpHandlers<IR::OP_F80BCDSTORE> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src1q, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const X80SoftFloat Src1 = Src1q;
    const bool Negative = Src1.Top.Sign;

    // Fast path: +/-0.0 or finite number whose rounded magnitude fits in 18 BCD digits (< 10^18).
    uint64_t Mag = 0;
    bool FastValid = false;
    if (Src1.Top.Exponent == 0 && Src1.Significand == 0) {
      FastValid = true;
    } else {
      X80SoftFloat Rounded;
      if (X87Math::FRNDINT(&Rounded, FCW, Src1)) [[likely]] {
        if (Rounded.Top.Exponent == 0 && Rounded.Significand == 0) {
          FastValid = true;
        } else if (Rounded.Top.Exponent >= 0x3FFF && Rounded.Top.Exponent <= 0x403A) {
          Mag = Rounded.Significand >> (0x403E - Rounded.Top.Exponent);
          FastValid = (Mag < 1'000'000'000'000'000'000ULL);
        }
      }
    }

    if (FastValid) [[likely]] {
      return EncodeBCD(Mag, Negative);
    }

    return Slow(FCW, Src1, Negative, Frame);
  }

private:
  [[gnu::always_inline]]
  static VectorRegType EncodeBCD(uint64_t Mag, bool Negative) {
    X80SoftFloat Rv;
    if (Mag == 0) {
      Rv.Significand = 0;
      Rv.Top.Raw = Negative ? 0x8000U : 0U;
      return Rv;
    }

    const uint64_t Top2 = Mag / 10'000'000'000'000'000ULL;
    const uint64_t Rem16 = Mag - Top2 * 10'000'000'000'000'000ULL;
    const uint32_t Top2Tens = static_cast<uint32_t>((Top2 * 205U) >> 11);
    const uint16_t Byte8 = static_cast<uint16_t>(Top2 + Top2Tens * 6U);

    const uint64_t Hi8 = Rem16 / 100'000'000ULL;
    const uint64_t Lo8 = Rem16 - Hi8 * 100'000'000ULL;
    const uint64_t W3 = (Hi8 * 0xD1B71759ULL) >> 45;
    const uint64_t W1 = (Lo8 * 0xD1B71759ULL) >> 45;
    const uint64_t P1 = (W3 << 32) | W1;
    const uint64_t P0 = ((Hi8 << 32) | Lo8) - P1 * 10000ULL;

    const uint64_t Q0 = ((P0 * 5243ULL) >> 19) & 0x0000'00FF'0000'00FFULL;
    const uint64_t R0 = P0 - Q0 * 100ULL;
    const uint64_t Q1 = ((P1 * 5243ULL) >> 19) & 0x0000'00FF'0000'00FFULL;
    const uint64_t R1 = P1 - Q1 * 100ULL;

    const uint64_t Even = R0 | (R1 << 16);
    const uint64_t Odd = Q0 | (Q1 << 16);
    const uint64_t TensEven = ((Even * 205ULL) >> 11) & 0x000F'000F'000F'000FULL;
    const uint64_t TensOdd = ((Odd * 205ULL) >> 11) & 0x000F'000F'000F'000FULL;
    const uint64_t BCDEven = Even + (TensEven << 2) + (TensEven << 1);
    const uint64_t BCDOdd = Odd + (TensOdd << 2) + (TensOdd << 1);

    Rv.Significand = BCDEven | (BCDOdd << 8);
    Rv.Top.Raw = static_cast<uint16_t>((Negative ? 0x8000U : 0U) | Byte8);
    return Rv;
  }

  [[gnu::noinline, gnu::cold]]
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType Slow(uint16_t FCW, X80SoftFloat Src1, bool Negative, FEXCore::Core::CpuStateFrame* Frame) {
    ScopedSoftFloatState<true> State {FCW, Frame};

    Src1 = X80SoftFloat::FRNDINT(&State.State, Src1);

    // Clear the Sign bit
    Src1.Top.Sign = 0;

    uint64_t Tmp = Src1.ToI64(&State.State);
    X80SoftFloat Rv;
    uint8_t* BCD = reinterpret_cast<uint8_t*>(&Rv);

    for (size_t i = 0; i < 9; ++i) {
      if (Tmp == 0) {
        // Nothing left? Just leave
        break;
      }
      // Extract the lower 100 values
      uint8_t Digit = Tmp % 100;

      // Now divide it for the next iteration
      Tmp /= 100;

      uint8_t UpperNibble = Digit / 10;
      uint8_t LowerNibble = Digit % 10;

      // Now store the BCD
      BCD[i] = (UpperNibble << 4) | LowerNibble;
    }

    // Set negative flag once converted to x87
    BCD[9] = Negative ? 0x80 : 0;

    return Rv;
  }
};

template<>
struct OpHandlers<IR::OP_F80BCDLOAD> {
  FEXCORE_PRESERVE_ALL_ATTR static VectorRegType handle(uint16_t FCW, VectorRegType Src, FEXCore::Core::CpuStateFrame* Frame) {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Frame->Thread, AccumulatedFloatFallbackCount, 1);
    const X80SoftFloat Raw = Src;

    // SWAR decode of packed BCD bytes 0..7 + byte 8 (bit-exact even for invalid A..F nibbles).
    uint64_t Lo = Raw.Significand;
    const uint64_t HiNibbles = (Lo >> 4) & 0x0F0F'0F0F'0F0F'0F0FULL;
    Lo = Lo - (HiNibbles << 2) - (HiNibbles << 1);
    Lo = ((Lo >> 8) & 0x00FF'00FF'00FF'00FFULL) * 100ULL + (Lo & 0x00FF'00FF'00FF'00FFULL);
    Lo = ((Lo >> 16) & 0x0000'FFFF'0000'FFFFULL) * 10000ULL + (Lo & 0x0000'FFFF'0000'FFFFULL);
    uint64_t BCD = (Lo >> 32) * 100'000'000ULL + (Lo & 0xFFFF'FFFFULL);

    const uint32_t Byte8 = Raw.Top.Raw & 0xFFU;
    const uint64_t Digit8 = Byte8 - ((Byte8 >> 4) * 6U);
    BCD += Digit8 * 10'000'000'000'000'000ULL;

    const bool Negative = (Raw.Top.Raw & 0x8000U) != 0;
    X80SoftFloat Tmp;
    Tmp = BCD;
    Tmp.Top.Sign = Negative;
    return Tmp;
  }
};

} // namespace FEXCore::CPU
