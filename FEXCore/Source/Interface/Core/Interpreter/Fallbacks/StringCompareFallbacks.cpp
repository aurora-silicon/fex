// SPDX-License-Identifier: MIT
#include "Interface/Core/Interpreter/Fallbacks/VectorFallbacks.h"

#ifdef ARCHITECTURE_arm64
#include <arm_neon.h>
#endif

#include <algorithm>
#include <bit>

namespace FEXCore::CPU {
namespace {
  template<typename T>
  using Lanes = __attribute__((vector_size(16))) T;

  template<unsigned Idx, typename T>
  [[gnu::always_inline]] inline Lanes<T> DupLane(Lanes<T> Vec) {
#ifdef ARCHITECTURE_arm64
    if constexpr (sizeof(T) == 1) {
      return std::bit_cast<Lanes<T>>(vdupq_laneq_u8(std::bit_cast<uint8x16_t>(Vec), Idx));
    } else {
      return std::bit_cast<Lanes<T>>(vdupq_laneq_u16(std::bit_cast<uint16x8_t>(Vec), Idx));
    }
#else
    if constexpr (sizeof(T) == 1) {
      return __builtin_shufflevector(Vec, Vec, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx);
    } else {
      return __builtin_shufflevector(Vec, Vec, Idx, Idx, Idx, Idx, Idx, Idx, Idx, Idx);
    }
#endif
  }

  template<unsigned N, typename T>
  [[gnu::always_inline]] inline Lanes<T> ShiftDown(Lanes<T> Lo, Lanes<T> Hi) {
#ifdef ARCHITECTURE_arm64
    if constexpr (sizeof(T) == 1) {
      return std::bit_cast<Lanes<T>>(vextq_u8(std::bit_cast<uint8x16_t>(Lo), std::bit_cast<uint8x16_t>(Hi), N));
    } else {
      return std::bit_cast<Lanes<T>>(vextq_u16(std::bit_cast<uint16x8_t>(Lo), std::bit_cast<uint16x8_t>(Hi), N));
    }
#else
    if constexpr (sizeof(T) == 1) {
      return __builtin_shufflevector(Lo, Hi, N, N + 1, N + 2, N + 3, N + 4, N + 5, N + 6, N + 7, N + 8, N + 9, N + 10, N + 11, N + 12,
                                     N + 13, N + 14, N + 15);
    } else {
      return __builtin_shufflevector(Lo, Hi, N, N + 1, N + 2, N + 3, N + 4, N + 5, N + 6, N + 7);
    }
#endif
  }

  template<typename Mask>
  [[gnu::always_inline]] inline bool AnyNonZero(Mask Vec) {
#ifdef ARCHITECTURE_arm64
    return vmaxvq_u32(std::bit_cast<uint32x4_t>(Vec)) != 0;
#else
    return std::bit_cast<unsigned __int128>(Vec) != 0;
#endif
  }

  // Comparisons produce all ones or all zeroes per lane. Collapse them to
  // one bit per element in least-significant-element-first order.
  template<typename Mask>
  uint32_t PackMask(Mask Matches) {
#ifdef ARCHITECTURE_arm64
    if constexpr (sizeof(Matches[0]) == 2) {
      constexpr uint16x8_t Weights {1, 2, 4, 8, 16, 32, 64, 128};
      return vaddvq_u16(vandq_u16(std::bit_cast<uint16x8_t>(Matches), Weights));
    } else {
      // Three pairwise byte additions fold lanes 0..7 into byte 0 and lanes 8..15 into byte 1,
      // requiring only a single FPR->GPR lane transfer (umov w, v.h[0]).
      constexpr uint8x16_t Weights {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
      const auto Bits = vandq_u8(std::bit_cast<uint8x16_t>(Matches), Weights);
      const auto P1 = vpaddq_u8(Bits, Bits);
      const auto P2 = vpaddq_u8(P1, P1);
      const auto P3 = vpaddq_u8(P2, P2);
      return vgetq_lane_u16(vreinterpretq_u16_u8(P3), 0);
    }
#else
    uint32_t Bits = 0;
    for (unsigned i = 0; i < sizeof(Matches) / sizeof(Matches[0]); ++i) {
      Bits |= (Matches[i] & 1U) << i;
    }
    return Bits;
#endif
  }

  template<typename T>
  unsigned ImplicitLength(Lanes<T> Data) {
#ifdef ARCHITECTURE_arm64
    // SHRN leaves four bits per byte (eight per word). A vector with no NULs
    // gives countr_zero(0) == 64, hence exactly the full width.
    const auto Zeros = std::bit_cast<uint16x8_t>(Data == 0);
    return std::countr_zero(std::bit_cast<uint64_t>(vshrn_n_u16(Zeros, 4))) / (4 * sizeof(T));
#else
    return std::countr_zero(PackMask(Data == 0) | (1U << (16 / sizeof(T))));
#endif
  }

  unsigned ExplicitLength(uint64_t Reg, uint16_t Control, unsigned Limit) {
    // Control[8] is REX.W. Take the magnitude in unsigned arithmetic so
    // INT32_MIN and INT64_MIN saturate like any other out-of-range length.
    const int64_t Length = (Control & 0x100) ? static_cast<int64_t>(Reg) : static_cast<int32_t>(Reg);
    const uint64_t Magnitude = Length < 0 ? -static_cast<uint64_t>(Length) : static_cast<uint64_t>(Length);
    return std::min<uint64_t>(Magnitude, Limit);
  }

  template<typename T>
  FEXCORE_PRESERVE_ALL_ATTR uint32_t Aggregate(Lanes<T> LHS, Lanes<T> RHS, unsigned LenA, unsigned LenB, uint16_t Control) {
    constexpr unsigned Count = 16 / sizeof(T);
    constexpr uint32_t All = (1U << Count) - 1;
    const uint32_t ValidB = (1U << LenB) - 1;
    using MaskVec = decltype(LHS == RHS);
    MaskVec Matches {};
    switch (static_cast<AggregationOp>((Control >> 2) & 3)) {
    case AggregationOp::EqualAny: {
      if (LenA == 0 || LenB == 0) {
        return 0;
      }
      const Lanes<T> Zero {};
      Lanes<T> CurLHS = LHS;
      unsigned Rem = LenA;
      while (Rem >= 4) {
        Matches |= (RHS == DupLane<0>(CurLHS)) | (RHS == DupLane<1>(CurLHS)) | (RHS == DupLane<2>(CurLHS)) | (RHS == DupLane<3>(CurLHS));
        CurLHS = ShiftDown<4>(CurLHS, Zero);
        Rem -= 4;
      }
      if (Rem >= 2) {
        Matches |= (RHS == DupLane<0>(CurLHS)) | (RHS == DupLane<1>(CurLHS));
        CurLHS = ShiftDown<2>(CurLHS, Zero);
        Rem -= 2;
      }
      if (Rem != 0) {
        Matches |= RHS == DupLane<0>(CurLHS);
      }
      return PackMask(Matches) & ValidB;
    }
    case AggregationOp::Ranges: {
      if (LenA < 2 || LenB == 0) {
        return 0;
      }
      // Bias signed elements into unsigned order. Ignore an unpaired lower bound.
      if (Control & 2) {
        const T Bias = static_cast<T>(1U << (sizeof(T) * 8 - 1));
        LHS ^= Bias;
        RHS ^= Bias;
      }
      const Lanes<T> Zero {};
      Lanes<T> CurLHS = LHS;
      unsigned Rem = LenA;
      while (Rem >= 4) {
        Matches |= ((RHS >= DupLane<0>(CurLHS)) & (RHS <= DupLane<1>(CurLHS))) | ((RHS >= DupLane<2>(CurLHS)) & (RHS <= DupLane<3>(CurLHS)));
        CurLHS = ShiftDown<4>(CurLHS, Zero);
        Rem -= 4;
      }
      if (Rem >= 2) {
        Matches |= (RHS >= DupLane<0>(CurLHS)) & (RHS <= DupLane<1>(CurLHS));
      }
      return PackMask(Matches) & ValidB;
    }
    case AggregationOp::EqualEach: {
      // Two invalid elements compare equal, one invalid element never does.
      const uint32_t ValidA = (1U << LenA) - 1;
      return (PackMask(LHS == RHS) & ValidA & ValidB) | (All & ~(ValidA | ValidB));
    }
    case AggregationOp::EqualOrdered: {
      // Bit j represents a possible start in RHS. An invalid RHS element
      // rejects a match, while comparisons past the register edge are omitted.
      // Accumulate shifted lane matches entirely in SIMD registers and call PackMask once.
      if (LenA == 0) {
        return All;
      }
      if (LenB < Count && LenB < LenA) {
        return 0;
      }
      Matches = RHS == DupLane<0>(LHS);
      if (!AnyNonZero(Matches)) {
        return 0;
      }
      const Lanes<T> Zero {};
      Lanes<T> CurLHS = LHS;
      Lanes<T> CurRHS = RHS;
      if (LenB < Count) {
        const uint32_t ValidStarts = (1U << (LenB - LenA + 1)) - 1;
        for (unsigned i = 1; i < LenA; ++i) {
          CurLHS = ShiftDown<1>(CurLHS, Zero);
          CurRHS = ShiftDown<1>(CurRHS, Zero);
          Matches &= CurRHS == DupLane<0>(CurLHS);
          if (i == 1 && LenA >= 4 && !AnyNonZero(Matches)) {
            return 0;
          }
        }
        return PackMask(Matches) & ValidStarts;
      }
      const Lanes<T> Ones = ~Zero;
      Lanes<T> CurOutOfBounds {};
      for (unsigned i = 1; i < LenA; ++i) {
        CurLHS = ShiftDown<1>(CurLHS, Zero);
        CurRHS = ShiftDown<1>(CurRHS, Zero);
        CurOutOfBounds = ShiftDown<1>(CurOutOfBounds, Ones);
        Matches &= std::bit_cast<MaskVec>(CurOutOfBounds) | (CurRHS == DupLane<0>(CurLHS));
        if (i == 1 && LenA >= 4 && !AnyNonZero(Matches)) {
          return 0;
        }
      }
      return PackMask(Matches);
    }
    }
    FEX_UNREACHABLE;
  }

  template<typename T, bool Explicit>
  FEXCORE_PRESERVE_ALL_ATTR uint32_t Compare(VectorRegType A, VectorRegType B, uint16_t Control, uint64_t RAX = 0, uint64_t RDX = 0) {
    constexpr unsigned Count = 16 / sizeof(T);
    const auto LHS = std::bit_cast<Lanes<T>>(A);
    const auto RHS = std::bit_cast<Lanes<T>>(B);
    const unsigned LenA = Explicit ? ExplicitLength(RAX, Control, Count) : ImplicitLength<T>(LHS);
    const unsigned LenB = Explicit ? ExplicitLength(RDX, Control, Count) : ImplicitLength<T>(RHS);
    uint32_t Result = Aggregate<T>(LHS, RHS, LenA, LenB, Control);
    switch (static_cast<Polarity>((Control >> 4) & 3)) {
    case Polarity::Negative: Result ^= (1U << Count) - 1; break;
    case Polarity::NegativeMasked: Result ^= (1U << LenB) - 1; break;
    case Polarity::Positive:
    case Polarity::PositiveMasked: break;
    }

    const uint32_t Flags = ((LenA < Count) << 3) | ((LenB < Count) << 2) | ((Result != 0) << 1) | (Result & 1);
    return Result | (Flags << 28);
  }
} // namespace

FEXCORE_PRESERVE_ALL_ATTR uint32_t OpHandlers<IR::OP_VPCMPESTRX>::handle(uint64_t RAX, uint64_t RDX, VectorRegType LHS, VectorRegType RHS,
                                                                         uint16_t Control) {
  return (Control & 1) ? Compare<uint16_t, true>(LHS, RHS, Control, RAX, RDX) : Compare<uint8_t, true>(LHS, RHS, Control, RAX, RDX);
}

FEXCORE_PRESERVE_ALL_ATTR uint32_t OpHandlers<IR::OP_VPCMPISTRX>::handle(VectorRegType LHS, VectorRegType RHS, uint16_t Control) {
  return (Control & 1) ? Compare<uint16_t, false>(LHS, RHS, Control) : Compare<uint8_t, false>(LHS, RHS, Control);
}

} // namespace FEXCore::CPU
