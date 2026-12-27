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

  // Comparisons produce all ones or all zeroes per lane. Collapse them to
  // one bit per element in least-significant-element-first order.
  template<typename Mask>
  uint32_t PackMask(Mask Matches) {
#ifdef ARCHITECTURE_arm64
    if constexpr (sizeof(Matches[0]) == 2) {
      constexpr uint16x8_t Weights {1, 2, 4, 8, 16, 32, 64, 128};
      return vaddvq_u16(vandq_u16(std::bit_cast<uint16x8_t>(Matches), Weights));
    } else {
      constexpr uint8x16_t Weights {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
      const auto Bits = vandq_u8(std::bit_cast<uint8x16_t>(Matches), Weights);
      return vaddv_u8(vget_low_u8(Bits)) | (vaddv_u8(vget_high_u8(Bits)) << 8);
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
    constexpr uint32_t All = (1U << (16 / sizeof(T))) - 1;
    const uint32_t ValidB = (1U << LenB) - 1;
    decltype(LHS == RHS) Matches {};
    switch (static_cast<AggregationOp>((Control >> 2) & 3)) {
    case AggregationOp::EqualAny:
      for (unsigned i = 0; i < LenA; ++i) {
        Matches |= RHS == LHS[i];
      }
      return PackMask(Matches) & ValidB;
    case AggregationOp::Ranges: {
      // Bias signed elements into unsigned order. Ignore an unpaired lower bound.
      const T Bias = (Control & 2) ? (1U << (sizeof(T) * 8 - 1)) : 0;
      LHS ^= Bias;
      RHS ^= Bias;
      for (unsigned i = 0; i + 1 < LenA; i += 2) {
        Matches |= (RHS >= LHS[i]) & (RHS <= LHS[i + 1]);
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
      // rejects a match, but comparisons past the register edge are omitted.
      uint32_t Starts = All;
      for (unsigned i = 0; i < LenA && Starts; ++i) {
        Starts &= ((PackMask(RHS == LHS[i]) & ValidB) | ~All) >> i;
      }
      return Starts;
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
