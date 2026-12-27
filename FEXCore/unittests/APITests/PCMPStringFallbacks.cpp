// SPDX-License-Identifier: MIT
#include "Interface/Core/Interpreter/Fallbacks/VectorFallbacks.h"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <numeric>
#include <random>

namespace {
using namespace FEXCore;
using Bytes = std::array<uint8_t, 16>;

// Scalar oracle. Check each possible output position independently, including
// the invalid-element overrides in Intel SDM Vol. 2, section 4.1.
uint32_t Reference(const Bytes& A, const Bytes& B, unsigned Control, unsigned LenA, unsigned LenB) {
  const unsigned Count = (Control & 1) ? 8 : 16;
  auto Element = [Control](const Bytes& Data, unsigned Index) -> int {
    if (Control & 1) {
      const uint16_t Word = Data[2 * Index] | (Data[2 * Index + 1] << 8);
      return (Control & 2) ? static_cast<int16_t>(Word) : Word;
    }
    return (Control & 2) ? static_cast<int8_t>(Data[Index]) : Data[Index];
  };
  uint32_t Result = 0;
  for (unsigned j = 0; j < Count; ++j) {
    const int Value = Element(B, j);
    bool Match = false;
    switch ((Control >> 2) & 3) {
    case 0:
      for (unsigned i = 0; j < LenB && i < LenA; ++i) {
        Match |= Element(A, i) == Value;
      }
      break;
    case 1:
      for (unsigned i = 0; j < LenB && i + 1 < LenA; i += 2) {
        Match |= Element(A, i) <= Value && Value <= Element(A, i + 1);
      }
      break;
    case 2: Match = j < LenA && j < LenB ? Element(A, j) == Value : j >= LenA && j >= LenB; break;
    case 3:
      Match = true;
      for (unsigned i = 0; i < LenA && j + i < Count; ++i) {
        Match &= j + i < LenB && Element(A, i) == Element(B, j + i);
      }
      break;
    }
    if ((Control & 0x30) == 0x10 || ((Control & 0x30) == 0x30 && j < LenB)) {
      Match = !Match;
    }
    Result |= static_cast<uint32_t>(Match) << j;
  }
  return Result | (LenA < Count ? 0x80000000U : 0) | (LenB < Count ? 0x40000000U : 0) | (Result ? 0x20000000U : 0) | ((Result & 1) << 28);
}

unsigned Clamp(uint64_t Raw, bool Wide, int Limit) {
  const int64_t Value = Wide ? static_cast<int64_t>(Raw) : static_cast<int32_t>(Raw);
  if (Value < -Limit || Value > Limit) {
    return Limit;
  }
  return Value < 0 ? -Value : Value;
}
} // namespace

TEST_CASE("PCMP*STR* reference handlers agree with the scalar comparison matrix for every imm8") {
  std::mt19937 Random {0x50434D50};
  constexpr auto Lengths = [] {
    std::array<uint64_t, 47> Values {0x80000000ULL,  0x8000000000000000ULL, INT64_MAX,
                                     0x100000000ULL, 0xFFFFFFFF00000003ULL, 0x1FFFFFFFFULL};
    std::iota(Values.end() - 41, Values.end(), -20);
    return Values;
  }();
  for (unsigned Imm = 0; Imm < 256; ++Imm) {
    CAPTURE(Imm);
    const unsigned Width = 1 + (Imm & 1);
    const unsigned Count = 16 / Width;
    for (uint64_t RAX : Lengths) {
      CAPTURE(RAX);
      for (uint64_t RDX : Lengths) {
        CAPTURE(RDX);
        Bytes A, B;
        for (unsigned i = 0; i < 16; ++i) {
          A[i] = Random();
          B[i] = Random();
        }
        // Exercise equal prefixes, embedded zeroes, and partial end matches.
        if (RAX & 1) {
          B = A;
        }
        for (unsigned i = 0; i < Width; ++i) {
          B[16 - Width + i] = A[i];
          A[Width + i] = 0;
        }
        for (bool Wide : {false, true}) {
          const auto Expected = Reference(A, B, Imm, Clamp(RAX, Wide, Count), Clamp(RDX, Wide, Count));
          const auto Actual = CPU::OpHandlers<IR::OP_VPCMPESTRX>::handle(RAX, RDX, std::bit_cast<VectorRegType>(A),
                                                                         std::bit_cast<VectorRegType>(B), Imm | (Wide << 8));
          CAPTURE(Wide);
          REQUIRE(Actual == Expected);
        }
      }
    }
    auto MakeString = [&](unsigned Len) {
      Bytes Data;
      for (unsigned i = 0; i < Count; ++i) {
        // A single zero byte in a nonzero word must not terminate it.
        Data[i * Width] = i == Len ? 0 : 1 + Random() % 4;
        if (Width == 2) {
          Data[i * Width + 1] = 0;
        }
      }
      return Data;
    };
    for (unsigned LenA = 0; LenA <= Count; ++LenA) {
      for (unsigned LenB = 0; LenB <= Count; ++LenB) {
        CAPTURE(LenA, LenB);
        const auto A = MakeString(LenA);
        const auto B = MakeString(LenB);
        const auto Actual = CPU::OpHandlers<IR::OP_VPCMPISTRX>::handle(std::bit_cast<VectorRegType>(A), std::bit_cast<VectorRegType>(B), Imm);
        CHECK(Actual == Reference(A, B, Imm, LenA, LenB));
      }
    }
  }
}
