// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Common/X87Math.h"
#include "Interface/Core/Interpreter/Fallbacks/F80Fallbacks.h"
#include "Interface/Core/Interpreter/InterpreterOps.h"
#include "Utils/Allocator/FlexBitSet.h"
#include "Utils/Allocator/IntrusiveArenaAllocator.h"
#include "Utils/atomic_bitset.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <thread>
#include <vector>

using namespace FEXCore;

// The 128-bit functions that are used if the integer ones can't decide how to round. They have about 40 more bits than a result, so both
// have to give the same one wherever the old ones don't lose bits by cancellation.
namespace {
std::mt19937_64 Random {0x87};

X80SoftFloat Number(int32_t LowestExponent, int32_t HighestExponent) {
  uint64_t Significand = Random();
  switch (Random() % 4) {
  case 0: Significand &= ~0ULL << (Random() % 64); break; // Few bits
  case 1: Significand |= ~0ULL >> 1 >> (Random() % 63); break;
  default: break;
  }
  const uint32_t Exponent = 16383 + LowestExponent + Random() % (HighestExponent - LowestExponent + 1);
  return X80SoftFloat(Random() & 1, Exponent, Significand | (1ULL << 63));
}

softfloat_state MakeState(uint16_t FCW) {
  constexpr uint_fast8_t Modes[] = {softfloat_round_near_even, softfloat_round_min, softfloat_round_max, softfloat_round_minMag};
  softfloat_state State {};
  State.detectTininess = softfloat_tininess_afterRounding;
  State.roundingPrecision = ((FCW >> 8) & 3) == 3 ? 80 : ((FCW >> 8) & 3) == 2 ? 64 : 32;
  State.roundingMode = Modes[(FCW >> 10) & 3];
  return State;
}

constexpr float128_t OneFloat128 {0, 0x3FFFULL << 48};

bool Same(const X80SoftFloat& a, const X80SoftFloat& b) {
  return a.Significand == b.Significand && a.Top.Raw == b.Top.Raw;
}

// How far an estimate is from a result with 113 bits, in units of the lowest bit of its mantissa.
X87Math::Uint128 Distance(const X87Math::Unrounded& Value, const float128_t& Other) {
  constexpr X87Math::Uint128 HighestBit = X87Math::Uint128 {1} << 127;
  const X87Math::Uint128 Mantissa = (X87Math::U128(Other.v[1], Other.v[0]) << 15) | HighestBit;
  const int32_t Exponent = static_cast<int32_t>((Other.v[1] >> 48) & 0x7FFF) - 16383;
  if (Value.Sign != static_cast<bool>(Other.v[1] >> 63)) {
    return ~X87Math::Uint128 {0};
  }
  switch (Exponent - Value.Exponent) {
  case 0: return Mantissa > Value.Mantissa ? Mantissa - Value.Mantissa : Value.Mantissa - Mantissa;
  // One is just below a power of two and the other one isn't. Both of these have 2^128 added, which wraps around.
  case 1: return (Mantissa - HighestBit) * 2 - Value.Mantissa;
  case -1: return (Value.Mantissa - HighestBit) * 2 - Mantissa;
  default: return ~X87Math::Uint128 {0};
  }
}

constexpr size_t Count = 100000;

// ExactFunction is SlowFunction before it rounds the result to 64 bits.
template<typename Fast, typename Slow, typename Exact, typename Generate>
void Compare(bool AllModes, Fast&& FastFunction, Slow&& SlowFunction, Exact&& ExactFunction, Generate&& GenerateOperands) {
  size_t Undecided = 0;
  for (size_t i = 0; i < Count; ++i) {
    const auto [x, y] = GenerateOperands();
    const uint16_t FCW = 0x37F | (AllModes ? (i & 3) << 10 : 0);
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    auto State = MakeState(FCW);
    const bool Known = FastFunction(&Value, x, y);
    // The estimate has to be as good as it says. A wrong bit in a table can be far below the 64 bits of the result, and changes only one of
    // many thousands of them then. The other way is wrong by a few of its 113 bits, too. The logarithm of 1 is exactly zero.
    if (Known && Value.Mantissa != 0 && Distance(Value, ExactFunction(&State, x, y)) > Value.Error + (1ULL << 20)) {
      FAIL("x " << x.str().c_str() << " y " << y.str().c_str() << ": the estimate is too far from the right value");
    }
    if (!Known || !X87Math::Round(&Result, FCW, Value)) {
      ++Undecided;
      continue;
    }
    const X80SoftFloat Expected = SlowFunction(&State, x, y);
    if (!Same(Result, Expected)) {
      FAIL("x " << x.str().c_str() << " y " << y.str().c_str() << " control word " << FCW << ": " << Result.str().c_str() << " instead of "
                << Expected.str().c_str());
    }
  }
  // The slow way has to be rare.
  CHECK(Undecided < Count / 1000);
}
} // namespace

TEST_CASE("X87Math: Choose") {
  // Just between two numbers, so both are possible with rounding to nearest.
  constexpr X87Math::Uint128 Middle = X87Math::U128(0x8000000000000001ULL, 1ULL << 63);
  const X87Math::Unrounded Value {.Mantissa = Middle + 1, .Exponent = 0, .Sign = true, .Error = 8};
  X80SoftFloat Result;
  REQUIRE(!X87Math::Round(&Result, 0x37F, Value));
  const X80SoftFloat Below(1, 16383, 0x8000000000000001ULL), Above(1, 16383, 0x8000000000000002ULL);
  CHECK(Same(X87Math::Choose(0x37F, Value, Below), Below));
  CHECK(Same(X87Math::Choose(0x37F, Value, Above), Above));
  // Anything else is wrong. The estimate decides then.
  CHECK(Same(X87Math::Choose(0x37F, Value, X80SoftFloat(1, 16383, 0x8000000000000003ULL)), Above));

  // Between numbers with different exponents. Rounding up, a bit more than 1 isn't 1.
  const X87Math::Unrounded One {.Mantissa = X87Math::Uint128 {1} << 127, .Exponent = 0, .Sign = false, .Error = 8};
  REQUIRE(!X87Math::Round(&Result, 0x77F, One));
  const X80SoftFloat LessThanOne(0, 16382, ~0ULL), JustOne(0, 16383, 1ULL << 63);
  CHECK(Same(X87Math::Choose(0x77F, One, LessThanOne), LessThanOne));
  CHECK(Same(X87Math::Choose(0x77F, One, JustOne), JustOne));
  const X87Math::Unrounded Less {.Mantissa = ~X87Math::Uint128 {0}, .Exponent = -1, .Sign = false, .Error = 8};
  REQUIRE(!X87Math::Round(&Result, 0x77F, Less));
  CHECK(Same(X87Math::Choose(0x77F, Less, LessThanOne), LessThanOne));
  CHECK(Same(X87Math::Choose(0x77F, Less, JustOne), JustOne));

  // No estimate
  CHECK(Same(X87Math::Choose(0x37F, {}, Below), Below));
}

TEST_CASE("X87Math: FYL2X") {
  Compare(
    true, X87Math::FYL2X, X80SoftFloat::FYL2X,
    [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat& y) {
      return f128_mul(State, y.ToFMax(State), cephes_128bit::log2l(x.ToFMax(State)));
    },
    [] {
      auto x = Number(-3, 3);
      x.Top.Sign = 0;
      return std::pair {x, Number(-8, 8)};
    });
}

TEST_CASE("X87Math: FYL2XP1") {
  // Nothing is lost by the addition of 1 to these.
  Compare(
    true, X87Math::FYL2XP1, X80SoftFloat::FYL2XP1,
    [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat& y) {
      return f128_mul(State, y.ToFMax(State), cephes_128bit::log2l(f128_add(State, x.ToFMax(State), OneFloat128)));
    },
    [] { return std::pair {Number(-16, -2), Number(-8, 8)}; });
}

TEST_CASE("X87Math: FYL2XP1 close to -1") {
  X87Math::Unrounded Value;
  X80SoftFloat Result;
  // log2(2^-64)
  REQUIRE(X87Math::FYL2XP1(&Value, X80SoftFloat(1, 0x3FFE, ~0ULL), X80SoftFloat(0, 0x3FFF, 1ULL << 63)));
  REQUIRE(X87Math::Round(&Result, 0x37F, Value));
  CHECK(Same(Result, X80SoftFloat(1, 0x3FFF + 6, 1ULL << 63)));
}

TEST_CASE("X87Math: F2XM1") {
  Compare(
    true, [](X87Math::Unrounded* Value, const X80SoftFloat& x, const X80SoftFloat&) { return X87Math::F2XM1(Value, x); },
    [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) { return X80SoftFloat::F2XM1(State, x); },
    [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) {
      return f128_sub(State, cephes_128bit::exp2l(x.ToFMax(State)), OneFloat128);
    },
    [] { return std::pair {Number(-8, -1), X80SoftFloat {}}; });
}

TEST_CASE("X87Math: FPATAN") {
  Compare(
    true, X87Math::FPATAN, X80SoftFloat::FATAN,
    [](softfloat_state* State, const X80SoftFloat& y, const X80SoftFloat& x) {
      return cephes_128bit::atan2l(y.ToFMax(State), x.ToFMax(State));
    },
    [] { return std::pair {Number(-6, 6), Number(-6, 6)}; });
}

TEST_CASE("X87Math: small arc tangents") {
  // The quotient is just where the rounding changes, or above it by less than 2^-128. The arc tangent can be below it then.
  const struct {
    X80SoftFloat y, x;
    uint16_t FCW;
    X80SoftFloat Result;
  } Cases[] = {
    {{0, 0x2DAD, 1ULL << 63}, {0, 0x2DEF, ~0ULL}, 0x37F, {0, 0x3FBC, 0x8000000000000001ULL}},
    {{0, 0x2851, 1ULL << 63}, {0, 0x288C, ~2ULL}, 0x37F, {0, 0x3FC3, 0x8000000000000001ULL}},
    {{1, 0x33BA, 1ULL << 63}, {0, 0x6FAF, ~20ULL}, 0x37F, {1, 0x0409, 0x800000000000000BULL}},
    {{0, 0x5E03, 1ULL << 63}, {0, 0x5E39, ~255ULL}, 0xF7F, {0, 0x3FC8, 0x800000000000007FULL}},
    {{0, 0x3F00, 3ULL << 62}, {0, 0x3FFF, 1ULL << 63}, 0x37F, {0, 0x3F00, 3ULL << 62}},
    {{0, 0x3F00, 3ULL << 62}, {0, 0x3FFF, 1ULL << 63}, 0x77F, {0, 0x3F00, (3ULL << 62) - 1}},
    {{0, 0x3F00, 1ULL << 63}, {0, 0x3FFF, 1ULL << 63}, 0xF7F, {0, 0x3EFF, ~0ULL}},
  };
  for (const auto& Case : Cases) {
    X87Math::Unrounded Value;
    X80SoftFloat Result;
    REQUIRE(X87Math::FPATAN(&Value, Case.y, Case.x));
    REQUIRE(X87Math::Round(&Result, Case.FCW, Value));
    CHECK(Same(Result, Case.Result));
  }
}

TEST_CASE("X87Math: FSIN, FCOS, FSINCOS and FPTAN") {
  const auto Generate = [] {
    return std::pair {Number(-10, 20), X80SoftFloat {}};
  };
  const auto Sin = [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) {
    return X80SoftFloat::FSIN(State, x);
  };
  const auto Cos = [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) {
    return X80SoftFloat::FCOS(State, x);
  };
  const auto ExactSin = [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) {
    return cephes_128bit::sinl(x.ToFMax(State));
  };
  const auto ExactCos = [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) {
    return cephes_128bit::cosl(x.ToFMax(State));
  };
  Compare(
    true, [](X87Math::Unrounded* Value, const X80SoftFloat& x, const X80SoftFloat&) { return X87Math::FSINOrFCOS(Value, x, 0); }, Sin,
    ExactSin, Generate);
  Compare(
    true, [](X87Math::Unrounded* Value, const X80SoftFloat& x, const X80SoftFloat&) { return X87Math::FSINOrFCOS(Value, x, 1); }, Cos,
    ExactCos, Generate);
  X87Math::Unrounded Other;
  Compare(
    true, [&](X87Math::Unrounded* Value, const X80SoftFloat& x, const X80SoftFloat&) { return X87Math::FSINCOS(Value, &Other, x); }, Sin,
    ExactSin, Generate);
  Compare(
    true, [&](X87Math::Unrounded* Value, const X80SoftFloat& x, const X80SoftFloat&) { return X87Math::FSINCOS(&Other, Value, x); }, Cos,
    ExactCos, Generate);
  Compare(
    true, [](X87Math::Unrounded* Value, const X80SoftFloat& x, const X80SoftFloat&) { return X87Math::FPTAN(Value, x); },
    [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) { return X80SoftFloat::FTAN(State, x); },
    [](softfloat_state* State, const X80SoftFloat& x, const X80SoftFloat&) { return cephes_128bit::tanl(x.ToFMax(State)); }, Generate);
}

TEST_CASE("X87Math: cosine of small angles") {
  // The square of these is where the rounding changes, and more than 113 bits are needed to know the side.
  const X80SoftFloat One(0, 16383, 1ULL << 63), Below(0, 16382, ~0ULL), Below2(0, 16382, ~1ULL);
  const auto Cos = [](uint16_t FCW, uint32_t Exponent, uint64_t Significand) {
    X87Math::Unrounded Sin, Value, Value2;
    X80SoftFloat Result, Result2;
    const X80SoftFloat x(1, Exponent, Significand);
    REQUIRE(X87Math::FSINOrFCOS(&Value, x, 1));
    REQUIRE(X87Math::Round(&Result, FCW, Value));
    REQUIRE(X87Math::FSINCOS(&Sin, &Value2, x));
    REQUIRE(X87Math::Round(&Result2, FCW, Value2));
    CHECK(Same(Result, Result2));
    return Result;
  };
  // Nearest
  CHECK(Same(Cos(0x37F, 16383 - 32, 1ULL << 63), One));
  CHECK(Same(Cos(0x37F, 16383 - 32, (1ULL << 63) + 1), Below));
  CHECK(Same(Cos(0x37F, 16383 - 33, ~0ULL), One));
  // 1 - 2^-63 and a bit more
  CHECK(Same(Cos(0x37F, 16383 - 31, 1ULL << 63), Below2));
  CHECK(Same(Cos(0x77F, 16383 - 31, 1ULL << 63), Below2)); // Down
  CHECK(Same(Cos(0xB7F, 16383 - 31, 1ULL << 63), Below));  // Up
  CHECK(Same(Cos(0xF7F, 16383 - 31, 1ULL << 63), Below2)); // Towards zero
}

TEST_CASE("X87Math: next to the middle of two numbers") {
  // Calculated with 320 bits. The terms that decide are below the 113 bits of the 128-bit functions.
  const X80SoftFloat One(0, 0x3FFF, 1ULL << 63), Two(0, 0x4000, 1ULL << 63), Three(0, 0x4000, 3ULL << 62);
  constexpr uint16_t Nearest = 0x37F, Down = 0x77F, Up = 0xB7F, Truncate = 0xF7F;
  const auto Check = [](bool Known, const X87Math::Unrounded& Value, uint16_t FCW, const X80SoftFloat& Expected) {
    X80SoftFloat Result;
    REQUIRE(Known);
    REQUIRE(X87Math::Round(&Result, FCW, Value));
    INFO(Result.str().c_str() << " instead of " << Expected.str().c_str() << ", control word " << FCW);
    CHECK(Same(Result, Expected));
  };
  struct Case {
    uint16_t FCW;
    X80SoftFloat x, Result;
  };
  X87Math::Unrounded Value, Other;

  const Case Sines[] = {
    {Nearest, {0, 0x3FE4, 0x9000000000000000ULL}, {0, 0x3FE4, 0x8FFFFFFFFFFFFF87ULL}},
    {Down, {0, 0x3FE4, 0x9000000000000000ULL}, {0, 0x3FE4, 0x8FFFFFFFFFFFFF86ULL}},
    {Nearest, {0, 0x3FE1, 0xBFFFFFFFFFFFFFFFULL}, {0, 0x3FE1, 0xBFFFFFFFFFFFFFFBULL}},
    {Nearest, {0, 0x3FE2, 0xC000000000000000ULL}, {0, 0x3FE2, 0xBFFFFFFFFFFFFFEEULL}},
    {Up, {0, 0x3FE2, 0xC000000000000000ULL}, {0, 0x3FE2, 0xBFFFFFFFFFFFFFEFULL}},
    {Down, {1, 0x3FE8, 0xC000000000000000ULL}, {1, 0x3FE8, 0xBFFFFFFFFFFEE001ULL}},
    {Up, {1, 0x3FE8, 0xC000000000000000ULL}, {1, 0x3FE8, 0xBFFFFFFFFFFEE000ULL}},
  };
  for (const auto& Case : Sines) {
    Check(X87Math::FSINOrFCOS(&Value, Case.x, 0), Value, Case.FCW, Case.Result);
    Check(X87Math::FSINCOS(&Value, &Other, Case.x), Value, Case.FCW, Case.Result);
  }

  const Case Cosines[] = {
    // The error has to be small if the result is close to 1. The last ones are right only with all bits of the square.
    {Nearest, {0, 0x3FEB, 0xA590E4A5FDBFE5F5ULL}, {0, 0x3FFE, 0xFFFFFFFFFF29D7CFULL}},
    {Truncate, {0, 0x3FEB, 0xA590E4A5FDBFE5F5ULL}, {0, 0x3FFE, 0xFFFFFFFFFF29D7CEULL}},
    {Down, {0, 0x3FEB, 0xA4714AD1D8253F88ULL}, {0, 0x3FFE, 0xFFFFFFFFFF2CBD4CULL}},
    {Up, {1, 0x3FEB, 0xA4714AD1D8253F88ULL}, {0, 0x3FFE, 0xFFFFFFFFFF2CBD4DULL}},
    {Up, {0, 0x3FE3, 0xC000000000000012ULL}, {0, 0x3FFE, 0xFFFFFFFFFFFFFEE1ULL}},
    {Down, {0, 0x3FE3, 0xC000000000000012ULL}, {0, 0x3FFE, 0xFFFFFFFFFFFFFEE0ULL}},
    {Up, {0, 0x3FE4, 0xC000000000000048ULL}, {0, 0x3FFE, 0xFFFFFFFFFFFFFB81ULL}},
    {Nearest, {0, 0x3FE4, 0xC000000000000048ULL}, {0, 0x3FFE, 0xFFFFFFFFFFFFFB80ULL}},
  };
  for (const auto& Case : Cosines) {
    Check(X87Math::FSINOrFCOS(&Value, Case.x, 1), Value, Case.FCW, Case.Result);
    Check(X87Math::FSINCOS(&Other, &Value, Case.x), Value, Case.FCW, Case.Result);
  }

  const Case Tangents[] = {
    {Up, {0, 0x3FE1, 0xC000000000000000ULL}, {0, 0x3FE1, 0xC00000000000000AULL}},
    {Nearest, {0, 0x3FE1, 0xC000000000000000ULL}, {0, 0x3FE1, 0xC000000000000009ULL}},
    {Nearest, {0, 0x3FE4, 0x9000000000000000ULL}, {0, 0x3FE4, 0x90000000000000F3ULL}},
    {Down, {1, 0x3FE7, 0xC000000000000000ULL}, {1, 0x3FE7, 0xC000000000009001ULL}},
    {Up, {0, 0x3FE9, 0x9000000000000000ULL}, {0, 0x3FE9, 0x900000000003CC01ULL}},
  };
  for (const auto& Case : Tangents) {
    Check(X87Math::FPTAN(&Value, Case.x), Value, Case.FCW, Case.Result);
  }

  const struct {
    uint16_t FCW;
    X80SoftFloat y, x, Result;
  } ArcTangents[] = {
    {Up, {0, 0x3FE1, 0xC000000000000000ULL}, One, {0, 0x3FE1, 0xBFFFFFFFFFFFFFF8ULL}},
    {Nearest, {0, 0x3FE1, 0xC000000000000000ULL}, One, {0, 0x3FE1, 0xBFFFFFFFFFFFFFF7ULL}},
    {Up, {0, 0x3FE8, 0xC000000000000000ULL}, One, {0, 0x3FE8, 0xBFFFFFFFFFFDC001ULL}},
    {Up, {1, 0x3FD6, 0xC000000000000000ULL}, One, {1, 0x3FD6, 0xBFFFFFFFFFFFFFFFULL}},
    {Truncate, {0, 0x3FE5, 0xC000000000000000ULL}, Two, {0, 0x3FE4, 0xBFFFFFFFFFFFFDC0ULL}},
    {Up, {0, 0x3FE6, 0x9000000000000000ULL}, Three, {0, 0x3FE4, 0xBFFFFFFFFFFFFDC1ULL}},
  };
  for (const auto& Case : ArcTangents) {
    Check(X87Math::FPATAN(&Value, Case.y, Case.x), Value, Case.FCW, Case.Result);
  }
}

TEST_CASE("X87Math: large angles") {
  // Calculated with 400 bits. The 128-bit functions give up here.
  X87Math::Unrounded Value;
  X80SoftFloat Result;
  // The closest number of 64 bits to a multiple of pi / 2.
  const X80SoftFloat x(0, 16383 + 48, 0xfb3ab09a4ba1d149ULL);
  REQUIRE(X87Math::FSINOrFCOS(&Value, x, 0));
  REQUIRE(X87Math::Round(&Result, 0x37F, Value));
  CHECK(Same(Result, X80SoftFloat(1, 16383, 0x8000000000000000ULL)));
  REQUIRE(X87Math::FSINOrFCOS(&Value, x, 1));
  REQUIRE(X87Math::Round(&Result, 0x37F, Value));
  CHECK(Same(Result, X80SoftFloat(1, 16383 - 69, 0xdde293c6704a0ec2ULL)));
  // Another close one, which is so large that it needs the lowest 64 bits of 2 / pi.
  const X80SoftFloat y(0, 16383 + 60, 0x92ebc57f85963e64ULL);
  REQUIRE(X87Math::FSINOrFCOS(&Value, y, 1));
  REQUIRE(X87Math::Round(&Result, 0x77F, Value));
  CHECK(Same(Result, X80SoftFloat(1, 16383 - 68, 0xe07fc7fd31b3447aULL)));
  REQUIRE(X87Math::FPTAN(&Value, y));
  REQUIRE(X87Math::Round(&Result, 0x37F, Value));
  CHECK(Same(Result, X80SoftFloat(0, 16383 + 67, 0x91f5e1233835ac5cULL)));
  // Too large
  CHECK(!X87Math::FSINOrFCOS(&Value, X80SoftFloat(0, 16383 + 63, 1ULL << 63), 0));
}

TEST_CASE("X87Math: FSQRT") {
  // Precision of 64, 53 and 24 bits
  constexpr uint16_t ControlWords[] = {0x37F, 0x27F, 0x07F};
  for (size_t i = 0; i < Count * 3; ++i) {
    auto x = Number(-16382, 16383);
    x.Top.Sign = 0;
    if (i % 8 == 0) {
      // The square of a number with 25 bits is exactly between two results with 24 bits.
      const uint64_t Root = (Random() >> 39) | (1ULL << 24) | 1;
      const int LeadingZeros = std::countl_zero(Root * Root);
      x = X80SoftFloat(0, 16383 + 63 - LeadingZeros, (Root * Root) << LeadingZeros);
    }
    const uint16_t FCW = ControlWords[i % 3] | (i & 3) << 10;
    X80SoftFloat Result;
    REQUIRE(X87Math::FSQRT(&Result, FCW, x));
    auto State = MakeState(FCW);
    if (!Same(Result, X80SoftFloat::FSQRT(&State, x))) {
      FAIL("x " << x.str().c_str() << " control word " << FCW);
    }
  }
}

TEST_CASE("X87Math: FRNDINT") {
  for (size_t i = 0; i < Count; ++i) {
    // Exponents from 1/16 to 2^66
    const auto x = i % 16 ? Number(-4, 66) : Number(-16382, 16383);
    const uint16_t FCW = 0x37F | (i & 3) << 10;
    X80SoftFloat Result;
    REQUIRE(X87Math::FRNDINT(&Result, FCW, x));
    auto State = MakeState(FCW);
    if (!Same(Result, X80SoftFloat::FRNDINT(&State, x))) {
      FAIL("x " << x.str().c_str() << " control word " << FCW);
    }
  }
}

TEST_CASE("X80SoftFloat: 16-bit FIST/FISTTP invalid flag and indefinite value") {
  struct Case {
    double Value;
    int16_t Expected[4];
    bool ExpectedIE[4];
  };
  // Rounding modes in FCW order: RN (0x37F), RD (0x77F), RU (0xB7F), RZ (0xF7F).
  constexpr uint16_t ControlWords[4] = {0x37F, 0x77F, 0xB7F, 0xF7F};
  constexpr Case Cases[] = {
    {32767.0, {32767, 32767, 32767, 32767}, {false, false, false, false}},
    {32767.25, {32767, 32767, INT16_MIN, 32767}, {false, false, true, false}},
    {32767.5, {INT16_MIN, 32767, INT16_MIN, 32767}, {true, false, true, false}},
    {32767.75, {INT16_MIN, 32767, INT16_MIN, 32767}, {true, false, true, false}},
    {32768.0, {INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN}, {true, true, true, true}},
    {-32768.0, {INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN}, {false, false, false, false}},
    {-32768.25, {INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN}, {false, true, false, false}},
    {-32768.5, {INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN}, {false, true, false, false}},
    {-32768.75, {INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN}, {true, true, false, false}},
    {-32769.0, {INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN}, {true, true, true, true}},
  };

  for (const auto& C : Cases) {
    softfloat_state InitState = MakeState(0x37F);
    const X80SoftFloat Val(&InitState, C.Value);

    for (int m = 0; m < 4; ++m) {
      softfloat_state State = MakeState(ControlWords[m]);
      const int16_t Res = Val.ToI16(&State);
      CHECK(Res == C.Expected[m]);
      CHECK(((State.exceptionFlags & softfloat_flag_invalid) != 0) == C.ExpectedIE[m]);
    }
  }

  // Unsupported 80-bit formats (unnormals, pseudo-infinities, pseudo-NaNs) must return
  // the 16-bit integer indefinite value and raise IE; pseudo-denormals remain valid.
  const X80SoftFloat Unsupported[] = {
    X80SoftFloat(0, 0x4000, 1ULL),
    X80SoftFloat(0, 0x7FFF, 0ULL),
    X80SoftFloat(0, 0x7FFF, 0x4000000000000000ULL),
  };
  for (const auto& Val : Unsupported) {
    softfloat_state State = MakeState(0x37F);
    CHECK(Val.ToI16(&State) == INT16_MIN);
    CHECK((State.exceptionFlags & softfloat_flag_invalid) != 0);
  }
  {
    const X80SoftFloat PseudoDenormal(0, 0x0000, (1ULL << 63) | 1ULL);
    softfloat_state State = MakeState(0x37F);
    CHECK(PseudoDenormal.ToI16(&State) == 0);
    CHECK((State.exceptionFlags & softfloat_flag_invalid) == 0);
  }
}

TEST_CASE("X87Math: exact logarithms retain all product bits") {
  for (const int Exponent : {-16445, -16382, -31, -1, 0, 1, 31, 16383}) {
    const X80SoftFloat x = Exponent == -16445 ? X80SoftFloat(0, 0, 1) : X80SoftFloat(0, Exponent + 16383, 1ULL << 63);
    for (const bool Negative : {false, true}) {
      const X80SoftFloat y(Negative, 16383, ~0ULL);
      X87Math::Operand Multiplier;
      REQUIRE(X87Math::Decode(&Multiplier, y));
      X87Math::Unrounded Value, Expected;
      REQUIRE(X87Math::FYL2X(&Value, x, y));
      REQUIRE(X87Math::MultiplyWithLog(&Expected, X87Math::Uint128 {1} << 127, Exponent, Multiplier));
      CHECK(Value.Mantissa == Expected.Mantissa);
      CHECK(Value.Exponent == Expected.Exponent);
      CHECK(Value.Sign == Expected.Sign);
      CHECK(Value.Error == 0);
    }
  }
}

TEST_CASE("X87Math: F2XM1 on each signed table point") {
  for (int i = -63; i <= 63; ++i) {
    if (i == 0) {
      continue;
    }
    for (uint16_t Mode = 0; Mode < 4; ++Mode) {
      const uint16_t FCW = 0x37F | (Mode << 10);
      auto State = MakeState(FCW);
      const X80SoftFloat x(&State, i / 64.0);
      X87Math::Unrounded Value;
      X80SoftFloat Result;
      REQUIRE(X87Math::F2XM1(&Value, x));
      REQUIRE(X87Math::Round(&Result, FCW, Value));
      CHECK(Same(Result, X80SoftFloat::F2XM1(&State, x)));
    }
  }
}

TEST_CASE("X80SoftFloat: comparison flags match ordered SoftFloat comparisons") {
  constexpr uint64_t Bit = 1ULL << 63;
  const X80SoftFloat Values[] = {
    {0, 0, 0},     {1, 0, 0},        {0, 0, 1},        {0, 0, Bit},    {0, 1, Bit},    {1, 16383, Bit},      {0, 16383, Bit},
    {0, 16383, 1}, {0, 0x7FFF, Bit}, {1, 0x7FFF, Bit}, {0, 0x7FFF, 0}, {0, 0x7FFF, 1}, {0, 0x7FFF, Bit | 1}, {0, 0x7FFF, Bit | (Bit >> 1)},
  };
  for (const auto& x : Values) {
    for (const auto& y : Values) {
      auto State = MakeState(0x37F);
      auto Reference = State;
      const bool Equal = extF80_eq(&Reference, x, y);
      const bool Less = extF80_lt(&Reference, x, y);
      const bool Unordered = !Equal && !Less && !extF80_le(&Reference, y, x);
      bool Eq, Lt, NaN;
      X80SoftFloat::FCMP(&State, x, y, &Eq, &Lt, &NaN);
      CHECK(Eq == Equal);
      CHECK(Lt == Less);
      CHECK(NaN == Unordered);
      CHECK(State.exceptionFlags == Reference.exceptionFlags);
    }
  }
}

namespace {
class Lane154EmptyLayer final : public FEXCore::Config::Layer {
public:
  Lane154EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class Lane154DummySignalDelegator final : public FEXCore::SignalDelegator { };

class Lane154DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
};

struct FallbackFrameEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  Lane154DummySignalDelegator SignalDelegation;
  Lane154DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CpuStateFrame* Frame {};

  FallbackFrameEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<Lane154EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    auto HostFeatures = FEX::FetchHostFeatures(true);
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    Frame = Thread->CurrentFrame;
  }

  ~FallbackFrameEnv() {
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  void ClearIE() {
    Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;
  }

  bool GetIE() const {
    return Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] != 0;
  }
};

constexpr uint16_t MakeLane154FCW(uint32_t PC, uint32_t RC) {
  return static_cast<uint16_t>(0x007F | ((PC & 3U) << 8) | ((RC & 3U) << 10));
}

bool SameDoubleBits(double A, double B) {
  if (std::isnan(A) && std::isnan(B)) {
    return true;
  }
  return std::bit_cast<uint64_t>(A) == std::bit_cast<uint64_t>(B);
}
} // namespace

TEST_CASE("Lane154: F80CVTTO bit-exact parity vs SoftFloat") {
  FallbackFrameEnv Env;
  std::mt19937_64 Rng {0x154001ULL};

  const uint32_t FloatCases[] = {
    0x0000'0000U, 0x8000'0000U, // +/-0.0
    0x0000'0001U, 0x8000'0001U, // smallest subnormals
    0x007F'FFFFU, 0x807F'FFFFU, // largest subnormals
    0x0040'0000U, 0x0012'3456U, // mid subnormals
    0x0080'0000U, 0x8080'0000U, // min normals
    0x3F80'0000U, 0xBF80'0000U, // +/-1.0
    0x7F7F'FFFFU, 0xFF7F'FFFFU, // max normals
    0x7F80'0000U, 0xFF80'0000U, // +/-inf
    0x7FC0'0000U, 0xFFC0'0000U, // canonical QNaNs
    0x7FC1'2345U, 0xFFDE'AD01U, // payload QNaNs
    0x7F80'0001U, 0xFF80'0001U, // SNaNs
    0x7FBF'FFFFU, 0xFFAB'CD01U, // payload SNaNs
  };

  auto CheckFloat = [&](uint32_t Bits) {
    const float Val = std::bit_cast<float>(Bits);
    Env.ClearIE();
    const X80SoftFloat Actual = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTO>::handle4(0x37F, Val, Env.Frame);
    const bool ActualIE = Env.GetIE();

    auto State = MakeState(0x37F);
    const X80SoftFloat Expected(&State, Val);
    const bool ExpectedIE = (State.exceptionFlags & softfloat_flag_invalid) != 0;

    INFO("float bits=0x" << std::hex << Bits);
    CHECK(Same(Actual, Expected));
    CHECK(ActualIE == ExpectedIE);
  };

  for (uint32_t Bits : FloatCases) {
    CheckFloat(Bits);
  }
  for (size_t i = 0; i < 4000; ++i) {
    CheckFloat(static_cast<uint32_t>(Rng()));
  }

  const uint64_t DoubleCases[] = {
    0x0000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, // +/-0.0
    0x0000'0000'0000'0001ULL, 0x8000'0000'0000'0001ULL, // smallest subnormals
    0x000F'FFFF'FFFF'FFFFULL, 0x800F'FFFF'FFFF'FFFFULL, // largest subnormals
    0x0008'0000'1234'5678ULL, 0x8000'0012'3456'789AULL, // mid subnormals
    0x0010'0000'0000'0000ULL, 0x8010'0000'0000'0000ULL, // min normals
    0x3FF0'0000'0000'0000ULL, 0xBFF0'0000'0000'0000ULL, // +/-1.0
    0x7FEF'FFFF'FFFF'FFFFULL, 0xFFEF'FFFF'FFFF'FFFFULL, // max normals
    0x7FF0'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL, // +/-inf
    0x7FF8'0000'0000'0000ULL, 0xFFF8'0000'0000'0000ULL, // QNaNs
    0x7FF9'2345'6789'ABCDULL, 0xFFFF'DEAD'BEEF'0001ULL, // payload QNaNs
    0x7FF0'0000'0000'0001ULL, 0xFFF0'0000'0000'0001ULL, // SNaNs
    0x7FF7'FFFF'FFFF'FFFFULL, 0xFFF4'1234'5678'9ABCULL, // payload SNaNs
  };

  auto CheckDouble = [&](uint64_t Bits) {
    const double Val = std::bit_cast<double>(Bits);
    Env.ClearIE();
    const X80SoftFloat Actual = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTO>::handle8(0x37F, Val, Env.Frame);
    const bool ActualIE = Env.GetIE();

    auto State = MakeState(0x37F);
    const X80SoftFloat Expected(&State, Val);
    const bool ExpectedIE = (State.exceptionFlags & softfloat_flag_invalid) != 0;

    INFO("double bits=0x" << std::hex << Bits);
    CHECK(Same(Actual, Expected));
    CHECK(ActualIE == ExpectedIE);
  };

  for (uint64_t Bits : DoubleCases) {
    CheckDouble(Bits);
  }
  for (size_t i = 0; i < 4000; ++i) {
    CheckDouble(Rng());
  }
}

TEST_CASE("Lane154: F80CMP bit-exact parity vs X80SoftFloat::FCMP") {
  FallbackFrameEnv Env;
  constexpr uint64_t JBit = 1ULL << 63;
  const X80SoftFloat Values[] = {
    {0, 0, 0},
    {1, 0, 0},
    {0, 0, 1},
    {1, 0, 1},
    {0, 0, JBit - 1},
    {1, 0, JBit - 1},
    {0, 0, JBit},
    {1, 0, JBit | 1},
    {0, 1, JBit},
    {1, 1, JBit},
    {0, 0x3FFF, JBit},
    {1, 0x3FFF, JBit},
    {0, 0x3FFF, JBit | 1},
    {1, 0x3FFF, JBit | 1},
    {0, 0x4000, JBit},
    {1, 0x4000, JBit},
    {0, 0x4000, 1},                  // unnormal
    {1, 0x4000, JBit - 1},           // unnormal
    {0, 0x7FFE, ~0ULL},              // max normal
    {1, 0x7FFE, ~0ULL},              // -max normal
    {0, 0x7FFF, JBit},               // +inf
    {1, 0x7FFF, JBit},               // -inf
    {0, 0x7FFF, 0},                  // pseudo-inf
    {1, 0x7FFF, 1},                  // pseudo-NaN
    {0, 0x7FFF, JBit | 1},           // SNaN
    {0, 0x7FFF, JBit | (JBit >> 1)}, // QNaN
  };

  auto CheckPair = [&](const X80SoftFloat& A, const X80SoftFloat& B) {
    Env.ClearIE();
    const uint64_t Actual = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CMP>::handle(0x37F, A, B, Env.Frame);
    const bool ActualIE = Env.GetIE();

    auto State = MakeState(0x37F);
    bool Eq {}, Lt {}, NaN {};
    X80SoftFloat::FCMP(&State, A, B, &Eq, &Lt, &NaN);
    uint64_t Expected = 0;
    if (NaN) {
      Expected = (1ULL << FEXCore::IR::FCMP_FLAG_UNORDERED) | (1ULL << FEXCore::IR::FCMP_FLAG_LT) | (1ULL << FEXCore::IR::FCMP_FLAG_EQ);
    } else {
      if (Lt) {
        Expected |= (1ULL << FEXCore::IR::FCMP_FLAG_LT);
      }
      if (Eq) {
        Expected |= (1ULL << FEXCore::IR::FCMP_FLAG_EQ);
      }
    }
    const bool ExpectedIE = (State.exceptionFlags & softfloat_flag_invalid) != 0;

    CHECK(Actual == Expected);
    CHECK(ActualIE == ExpectedIE);
  };

  for (const auto& A : Values) {
    for (const auto& B : Values) {
      CheckPair(A, B);
    }
  }
  for (size_t i = 0; i < 4000; ++i) {
    CheckPair(Number(-16382, 16383), Number(-16382, 16383));
  }
}

TEST_CASE("Lane154: F80CVT (F80->F32/F64) bit-exact parity vs SoftFloat") {
  FallbackFrameEnv Env;
  constexpr uint64_t JBit = 1ULL << 63;
  const X80SoftFloat EdgeValues[] = {
    {0, 0, 0},
    {1, 0, 0},
    {0, 0, 1},
    {1, 0, JBit},
    {0, 0x3F80, JBit},
    {0, 0x3F81, JBit},
    {0, 0x3F81, ~0ULL},
    {1, 0x3F81, 0xFFFF'FF80'0000'0000ULL},
    {0, 0x3FFF, 0x8000'0080'0000'0000ULL}, // F32 tie even
    {0, 0x3FFF, 0x8000'0180'0000'0000ULL}, // F32 tie odd
    {0, 0x3FFF, 0x8000'0080'0000'0001ULL}, // F32 above tie
    {0, 0x3FFF, 0xFFFF'FF80'0000'0000ULL}, // F32 carry-out
    {0, 0x407E, 0xFFFF'FF80'0000'0000ULL}, // F32 max normal -> inf on RN/RU
    {1, 0x407E, 0xFFFF'FF80'0000'0000ULL}, // -F32 max normal -> -inf on RN/RD
    {0, 0x407E, 0xFFFF'FF00'0000'0000ULL},
    {0, 0x407F, JBit},                        // F32 overflow
    {0, 0x3C00, JBit},                        // F64 subnormal boundary
    {0, 0x3C01, JBit},                        // F64 min normal
    {0, 0x3FFF, 0x8000'0000'0000'0400ULL},    // F64 tie even
    {0, 0x3FFF, 0x8000'0000'0000'0C00ULL},    // F64 tie odd
    {0, 0x3FFF, 0x8000'0000'0000'0401ULL},    // F64 above tie
    {0, 0x3FFF, 0xFFFF'FFFF'FFFF'FC00ULL},    // F64 carry-out
    {0, 0x43FE, 0xFFFF'FFFF'FFFF'FC00ULL},    // F64 max normal -> inf on RN/RU
    {1, 0x43FE, 0xFFFF'FFFF'FFFF'FC00ULL},    // -F64 max normal -> -inf on RN/RD
    {0, 0x43FF, JBit},                        // F64 overflow
    {0, 0x4000, 1},                           // unnormal
    {0, 0x7FFF, JBit},                        // +inf
    {1, 0x7FFF, JBit},                        // -inf
    {0, 0x7FFF, JBit | 1},                    // SNaN
    {1, 0x7FFF, JBit | (JBit >> 1) | 0x1234}, // QNaN
  };

  auto CheckOne = [&](const X80SoftFloat& X, uint16_t FCW) {
    // Reference must use 80-bit precision (Force80BitPrecision = true) matching OP_F80CVT.
    auto State4 = MakeState(static_cast<uint16_t>((FCW & ~0x300U) | 0x300U));
    const float Exp4 = X.ToF32(&State4);
    const bool Exp4IE = (State4.exceptionFlags & softfloat_flag_invalid) != 0;

    Env.ClearIE();
    const float Act4 = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVT>::handle4(FCW, X, Env.Frame);
    CHECK(std::bit_cast<uint32_t>(Act4) == std::bit_cast<uint32_t>(Exp4));
    CHECK(Env.GetIE() == Exp4IE);

    auto State8 = MakeState(static_cast<uint16_t>((FCW & ~0x300U) | 0x300U));
    const double Exp8 = X.ToF64(&State8);
    const bool Exp8IE = (State8.exceptionFlags & softfloat_flag_invalid) != 0;

    Env.ClearIE();
    const double Act8 = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVT>::handle8(FCW, X, Env.Frame);
    CHECK(std::bit_cast<uint64_t>(Act8) == std::bit_cast<uint64_t>(Exp8));
    CHECK(Env.GetIE() == Exp8IE);
  };

  for (uint32_t PC : {0U, 2U, 3U}) {
    for (uint32_t RC = 0; RC < 4; ++RC) {
      const uint16_t FCW = MakeLane154FCW(PC, RC);
      for (const auto& X : EdgeValues) {
        CheckOne(X, FCW);
      }
    }
  }
  for (size_t i = 0; i < 4000; ++i) {
    const uint16_t FCW = MakeLane154FCW((i % 3) == 0 ? 0U : ((i % 3) == 1 ? 2U : 3U), static_cast<uint32_t>(i & 3U));
    const X80SoftFloat X = (i & 1) ? Number(-135, 135) : Number(-1030, 1030);
    CheckOne(X, FCW);
  }
}

TEST_CASE("Lane154: F80CVTINT round and trunc bit-exact parity vs SoftFloat") {
  FallbackFrameEnv Env;
  constexpr uint64_t JBit = 1ULL << 63;

  std::vector<X80SoftFloat> Cases = {
    {0, 0, 0},
    {1, 0, 0},
    {0, 0, 1},
    {1, 0, 1},
    {0, 0, JBit | 1},                // pseudo-denormal +
    {1, 0, JBit | 1},                // pseudo-denormal -
    {0, 0x4000, 1},                  // unnormal
    {0, 0x7FFF, JBit},               // +inf
    {1, 0x7FFF, JBit},               // -inf
    {0, 0x7FFF, JBit | 1},           // SNaN
    {0, 0x7FFF, JBit | (JBit >> 1)}, // QNaN
    {0, 0x3FFE, JBit},               // +0.5
    {1, 0x3FFE, JBit},               // -0.5
    {0, 0x3FFE, JBit | 1},           // +0.5 + eps
    {1, 0x3FFE, JBit | 1},           // -0.5 - eps
    {0, 0x3FFD, ~0ULL},              // +0.5 - eps
    {1, 0x3FFD, ~0ULL},              // -0.5 + eps
    {0, 0x403D, ~0ULL},              // INT64_MAX - 0.5 + eps
    {0, 0x403E, ~0ULL},              // 2^64 - 1 (overflows INT64_MAX)
    {0, 0x403E, JBit},               // 2^63 (overflows INT64_MAX)
    {1, 0x403E, JBit},               // INT64_MIN exact
    {1, 0x403E, JBit | 1},           // INT64_MIN - 1 (overflows INT64_MIN)
    {1, 0x403D, ~0ULL},              // -(2^63 - 1)
    {0, 0x403D, 0xFFFF'FFFF'FFFF'FFFEULL},
    {0, 0x403F, JBit}, // 2^64
  };
  const double DoubleBoundaryValues[] = {
    0.25,          -0.25,          1.0,           -1.0,          1.5,          -1.5,          2.5,          -2.5,          3.5,
    -3.5,          32767.0,        32767.25,      32767.5,       32767.75,     32768.0,       -32768.0,     -32768.25,     -32768.5,
    -32768.75,     -32769.0,       2147483647.0,  2147483647.25, 2147483647.5, 2147483647.75, 2147483648.0, -2147483648.0, -2147483648.25,
    -2147483648.5, -2147483648.75, -2147483649.0,
  };
  auto InitState = MakeState(0x37F);
  for (double V : DoubleBoundaryValues) {
    Cases.emplace_back(&InitState, V);
  }
  for (size_t i = 0; i < 2000; ++i) {
    Cases.push_back(Number(-6, 65));
  }

  for (const auto& X : Cases) {
    for (uint32_t RC = 0; RC < 4; ++RC) {
      const uint16_t FCW = MakeLane154FCW((RC & 1) ? 0U : 3U, RC);
      const uint16_t FCW80 = static_cast<uint16_t>((FCW & ~0x300U) | 0x300U);

      // Rounded i16/i32/i64
      {
        auto Ref = MakeState(FCW80);
        const int16_t Exp = X.ToI16(&Ref);
        Env.ClearIE();
        const int16_t Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle2(FCW, X, Env.Frame);
        CHECK(Act == Exp);
        CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
      }
      {
        auto Ref = MakeState(FCW80);
        const int32_t Exp = X.ToI32(&Ref);
        Env.ClearIE();
        const int32_t Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle4(FCW, X, Env.Frame);
        CHECK(Act == Exp);
        CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
      }
      {
        auto Ref = MakeState(FCW80);
        const int64_t Exp = X.ToI64(&Ref);
        Env.ClearIE();
        const int64_t Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle8(FCW, X, Env.Frame);
        CHECK(Act == Exp);
        CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
      }

      // Truncated i16/i32/i64
      {
        auto Ref = MakeState(MakeLane154FCW(3U, 3U));
        const int16_t Exp = X.ToI16(&Ref);
        Env.ClearIE();
        const int16_t Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle2t(FCW, X, Env.Frame);
        CHECK(Act == Exp);
        CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
      }
      {
        auto Ref = MakeState(MakeLane154FCW(3U, 3U));
        const int32_t Exp = extF80_to_i32(&Ref, X, softfloat_round_minMag, false);
        Env.ClearIE();
        const int32_t Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle4t(FCW, X, Env.Frame);
        CHECK(Act == Exp);
        CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
      }
      {
        auto Ref = MakeState(MakeLane154FCW(3U, 3U));
        const int64_t Exp = extF80_to_i64(&Ref, X, softfloat_round_minMag, false);
        Env.ClearIE();
        const int64_t Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle8t(FCW, X, Env.Frame);
        CHECK(Act == Exp);
        CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
      }
    }
  }
}

TEST_CASE("Lane154: F80 ADD/SUB/MUL/DIV SoftFloatStateFromFCW parity") {
  FallbackFrameEnv Env;
  for (uint32_t PC : {0U, 2U, 3U}) {
    for (uint32_t RC = 0; RC < 4; ++RC) {
      const uint16_t FCW = MakeLane154FCW(PC, RC);
      for (int i = 0; i < 64; ++i) {
        const X80SoftFloat A = Number(-20, 20);
        const X80SoftFloat B = Number(-20, 20);
        {
          auto Ref = MakeState(FCW);
          const X80SoftFloat Exp = X80SoftFloat::FADD(&Ref, A, B);
          Env.ClearIE();
          const X80SoftFloat Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80ADD>::handle(FCW, A, B, Env.Frame);
          CHECK(Same(Act, Exp));
          CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
        }
        {
          auto Ref = MakeState(FCW);
          const X80SoftFloat Exp = X80SoftFloat::FSUB(&Ref, A, B);
          Env.ClearIE();
          const X80SoftFloat Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SUB>::handle(FCW, A, B, Env.Frame);
          CHECK(Same(Act, Exp));
          CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
        }
        {
          auto Ref = MakeState(FCW);
          const X80SoftFloat Exp = X80SoftFloat::FMUL(&Ref, A, B);
          Env.ClearIE();
          const X80SoftFloat Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80MUL>::handle(FCW, A, B, Env.Frame);
          CHECK(Same(Act, Exp));
          CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
        }
        {
          auto Ref = MakeState(FCW);
          const X80SoftFloat Exp = X80SoftFloat::FDIV(&Ref, A, B);
          Env.ClearIE();
          const X80SoftFloat Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80DIV>::handle(FCW, A, B, Env.Frame);
          CHECK(Same(Act, Exp));
          CHECK(Env.GetIE() == ((Ref.exceptionFlags & softfloat_flag_invalid) != 0));
        }
      }
    }
  }
}

TEST_CASE("Lane154: F64 fallback fast paths bit-exact parity vs libm") {
  FallbackFrameEnv Env;
  const double Inf = std::numeric_limits<double>::infinity();
  const double QNaN = std::numeric_limits<double>::quiet_NaN();
  const double Subnorm = std::numeric_limits<double>::denorm_min();
  const double MinNorm = std::numeric_limits<double>::min();
  const double MaxNorm = std::numeric_limits<double>::max();

  const double UnaryInputs[] = {0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.141592653589793, Subnorm, Inf, -Inf, QNaN};
  for (double X : UnaryInputs) {
    CHECK(SameDoubleBits(FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64SIN>::handle(X, Env.Frame), std::sin(X)));
    CHECK(SameDoubleBits(FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64COS>::handle(X, Env.Frame), std::cos(X)));
    CHECK(SameDoubleBits(FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64TAN>::handle(X, Env.Frame), std::tan(X)));
    const auto SC = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64SINCOS>::handle(X, Env.Frame);
    CHECK(SameDoubleBits(SC.val[0], std::sin(X)));
    CHECK(SameDoubleBits(SC.val[1], std::cos(X)));
  }

  const double ScaleSrc1[] = {0.0, -0.0, 1.0, -1.5, Subnorm, MinNorm, MaxNorm, Inf, -Inf, QNaN};
  const double ScaleSrc2[] = {-2000.0, -1024.0, -1023.5, -1023.0, -1022.9, -1022.0, -3.7, -0.9, -0.0, 0.0,
                              0.9,     3.7,     1023.0,  1023.9,  1024.0,  2000.0,  Inf,  -Inf, QNaN};
  for (double A : ScaleSrc1) {
    for (double B : ScaleSrc2) {
      const double Act = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64SCALE>::handle(A, B, Env.Frame);
      const double Exp = (A == 0.0) ? A : A * std::exp2(std::trunc(B));
      CHECK(SameDoubleBits(Act, Exp));
    }
  }

  const double LogSrc1[] = {0.0, -0.0, 0.25,    0.5, 1.0, 2.0, 4.0, 1024.0, std::ldexp(1.0, -1022), std::ldexp(1.0, 1023),
                            1.5, -1.0, Subnorm, Inf, QNaN};
  const double LogSrc2[] = {0.0, -0.0, 1.0, -1.0, 3.5, -7.25, Inf, -Inf, QNaN};
  for (double A : LogSrc1) {
    for (double B : LogSrc2) {
      CHECK(SameDoubleBits(FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64FYL2X>::handle(A, B, Env.Frame), B * std::log2(A)));
      CHECK(SameDoubleBits(FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64FYL2XP1>::handle(A, B, Env.Frame), B * std::log2(1.0 + A)));
    }
  }

  const double RemInputs[] = {0.0, -0.0, Subnorm, MinNorm, MinNorm * 2.0, 0.25, -0.25, 0.5,  -0.5,
                              1.0, -1.0, 2.0,     -2.0,    3.5,           -3.5, Inf,   -Inf, QNaN};
  for (double A : RemInputs) {
    for (double B : RemInputs) {
      CHECK(SameDoubleBits(FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64FPREM>::handle(A, B, Env.Frame), std::fmod(A, B)));
      CHECK(SameDoubleBits(FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F64FPREM1>::handle(A, B, Env.Frame), std::remainder(A, B)));
    }
  }
}

TEST_CASE("Lane154: InterpreterOps::GetFallbackHandler table parity") {
  auto ExpectedFixed = [](FEXCore::IR::IROps Op) -> std::optional<FEXCore::CPU::FallbackInfo> {
    using namespace FEXCore::IR;
    using namespace FEXCore::CPU;
    using namespace FEXCore::Core;
    switch (Op) {
    case OP_F80CMP: return FallbackInfo {FABI_I64_I16_F80_F80_PTR, OPINDEX_F80CMP};
    case OP_F80ROUND: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80ROUND};
    case OP_F80F2XM1: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80F2XM1};
    case OP_F80TAN: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80TAN};
    case OP_F80SQRT: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80SQRT};
    case OP_F80SIN: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80SIN};
    case OP_F80COS: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80COS};
    case OP_F80SINCOS: return FallbackInfo {FABI_F80x2_I16_F80_PTR, OPINDEX_F80SINCOS};
    case OP_F80XTRACT_EXP: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80XTRACT_EXP};
    case OP_F80XTRACT_SIG: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80XTRACT_SIG};
    case OP_F80BCDSTORE: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80BCDSTORE};
    case OP_F80BCDLOAD: return FallbackInfo {FABI_F80_I16_F80_PTR, OPINDEX_F80BCDLOAD};
    case OP_F80ADD: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80ADD};
    case OP_F80SUB: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80SUB};
    case OP_F80MUL: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80MUL};
    case OP_F80DIV: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80DIV};
    case OP_F80FYL2X: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80FYL2X};
    case OP_F80FYL2XP1: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80FYL2XP1};
    case OP_F80ATAN: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80ATAN};
    case OP_F80FPREM1: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80FPREM1};
    case OP_F80FPREM: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80FPREM};
    case OP_F80SCALE: return FallbackInfo {FABI_F80_I16_F80_F80_PTR, OPINDEX_F80SCALE};
    case OP_F64F2XM1: return FallbackInfo {FABI_F64_F64_PTR, OPINDEX_F64F2XM1};
    case OP_F64TAN: return FallbackInfo {FABI_F64_F64_PTR, OPINDEX_F64TAN};
    case OP_F64SIN: return FallbackInfo {FABI_F64_F64_PTR, OPINDEX_F64SIN};
    case OP_F64COS: return FallbackInfo {FABI_F64_F64_PTR, OPINDEX_F64COS};
    case OP_F64SINCOS: return FallbackInfo {FABI_F64x2_F64_PTR, OPINDEX_F64SINCOS};
    case OP_F64FYL2X: return FallbackInfo {FABI_F64_F64_F64_PTR, OPINDEX_F64FYL2X};
    case OP_F64FYL2XP1: return FallbackInfo {FABI_F64_F64_F64_PTR, OPINDEX_F64FYL2XP1};
    case OP_F64ATAN: return FallbackInfo {FABI_F64_F64_F64_PTR, OPINDEX_F64ATAN};
    case OP_F64FPREM1: return FallbackInfo {FABI_F64_F64_F64_PTR, OPINDEX_F64FPREM1};
    case OP_F64FPREM: return FallbackInfo {FABI_F64_F64_F64_PTR, OPINDEX_F64FPREM};
    case OP_F64SCALE: return FallbackInfo {FABI_F64_F64_F64_PTR, OPINDEX_F64SCALE};
    case OP_VPCMPESTRX: return FallbackInfo {FABI_I32_I64_I64_V128_V128_I16, OPINDEX_VPCMPESTRX};
    case OP_VPCMPISTRX: return FallbackInfo {FABI_I32_V128_V128_I16, OPINDEX_VPCMPISTRX};
    default: return std::nullopt;
    }
  };

  for (uint32_t RawOp = 0; RawOp < static_cast<uint32_t>(FEXCore::IR::OP_LAST); ++RawOp) {
    const auto Op = static_cast<FEXCore::IR::IROps>(RawOp);
    if (Op == FEXCore::IR::OP_F80CVTTO || Op == FEXCore::IR::OP_F80CVT || Op == FEXCore::IR::OP_F80CVTINT || Op == FEXCore::IR::OP_F80CVTTOINT) {
      continue;
    }
    FEXCore::IR::IROp_Header Header {};
    Header.Op = Op;
    Header.Size = FEXCore::IR::OpSize::i64Bit;
    FEXCore::CPU::FallbackInfo Info {};
    const bool Found = FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Header, &Info);
    const auto Expected = ExpectedFixed(Op);
    CHECK(Found == Expected.has_value());
    if (Expected) {
      CHECK(Info.ABI == Expected->ABI);
      CHECK(Info.HandlerIndex == Expected->HandlerIndex);
    }
  }

  // Size-dispatched handlers
  {
    FEXCore::IR::IROp_F80CVTTo Op;
    std::memset(&Op, 0, sizeof(Op));
    Op.Header.Op = FEXCore::IR::OP_F80CVTTO;
    FEXCore::CPU::FallbackInfo Info {};
    Op.SrcSize = FEXCore::IR::OpSize::i32Bit;
    REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
    CHECK(Info.ABI == FEXCore::CPU::FABI_F80_I16_F32_PTR);
    CHECK(Info.HandlerIndex == FEXCore::Core::OPINDEX_F80CVTTO_4);

    Op.SrcSize = FEXCore::IR::OpSize::i64Bit;
    REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
    CHECK(Info.ABI == FEXCore::CPU::FABI_F80_I16_F64_PTR);
    CHECK(Info.HandlerIndex == FEXCore::Core::OPINDEX_F80CVTTO_8);

    Op.SrcSize = FEXCore::IR::OpSize::i8Bit;
    CHECK_FALSE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
  }
  {
    FEXCore::IR::IROp_Header Op {};
    Op.Op = FEXCore::IR::OP_F80CVT;
    FEXCore::CPU::FallbackInfo Info {};
    Op.Size = FEXCore::IR::OpSize::i32Bit;
    REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op, &Info));
    CHECK(Info.ABI == FEXCore::CPU::FABI_F32_I16_F80_PTR);
    CHECK(Info.HandlerIndex == FEXCore::Core::OPINDEX_F80CVT_4);

    Op.Size = FEXCore::IR::OpSize::i64Bit;
    REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op, &Info));
    CHECK(Info.ABI == FEXCore::CPU::FABI_F64_I16_F80_PTR);
    CHECK(Info.HandlerIndex == FEXCore::Core::OPINDEX_F80CVT_8);

    Op.Size = FEXCore::IR::OpSize::i16Bit;
    CHECK_FALSE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op, &Info));
  }
  {
    FEXCore::IR::IROp_F80CVTInt Op;
    std::memset(&Op, 0, sizeof(Op));
    Op.Header.Op = FEXCore::IR::OP_F80CVTINT;
    FEXCore::CPU::FallbackInfo Info {};
    for (bool Trunc : {false, true}) {
      Op.Truncate = Trunc;
      Op.Header.Size = FEXCore::IR::OpSize::i16Bit;
      REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
      CHECK(Info.HandlerIndex == (Trunc ? FEXCore::Core::OPINDEX_F80CVTINT_TRUNC2 : FEXCore::Core::OPINDEX_F80CVTINT_2));

      Op.Header.Size = FEXCore::IR::OpSize::i32Bit;
      REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
      CHECK(Info.HandlerIndex == (Trunc ? FEXCore::Core::OPINDEX_F80CVTINT_TRUNC4 : FEXCore::Core::OPINDEX_F80CVTINT_4));

      Op.Header.Size = FEXCore::IR::OpSize::i64Bit;
      REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
      CHECK(Info.HandlerIndex == (Trunc ? FEXCore::Core::OPINDEX_F80CVTINT_TRUNC8 : FEXCore::Core::OPINDEX_F80CVTINT_8));

      Op.Header.Size = FEXCore::IR::OpSize::i8Bit;
      CHECK_FALSE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
    }
  }
  {
    FEXCore::IR::IROp_F80CVTToInt Op;
    std::memset(&Op, 0, sizeof(Op));
    Op.Header.Op = FEXCore::IR::OP_F80CVTTOINT;
    FEXCore::CPU::FallbackInfo Info {};
    Op.SrcSize = FEXCore::IR::OpSize::i16Bit;
    REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
    CHECK(Info.ABI == FEXCore::CPU::FABI_F80_I16_I16_PTR);
    CHECK(Info.HandlerIndex == FEXCore::Core::OPINDEX_F80CVTTOINT_2);

    Op.SrcSize = FEXCore::IR::OpSize::i32Bit;
    REQUIRE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
    CHECK(Info.ABI == FEXCore::CPU::FABI_F80_I16_I32_PTR);
    CHECK(Info.HandlerIndex == FEXCore::Core::OPINDEX_F80CVTTOINT_4);

    Op.SrcSize = FEXCore::IR::OpSize::i64Bit;
    CHECK_FALSE(FEXCore::CPU::InterpreterOps::GetFallbackHandler(&Op.Header, &Info));
  }
}

TEST_CASE("Lane154: FlexBitSet bulk ops and scan parity") {
  constexpr size_t NumBits = 512;
  alignas(64) std::array<uint64_t, NumBits / 64 + 1> Storage {};
  auto* BS = reinterpret_cast<FEXCore::FlexBitSet<uint64_t>*>(Storage.data());
  std::vector<bool> Oracle(NumBits, false);
  BS->MemClear(NumBits);

  auto VerifyExact = [&] {
    for (size_t i = 0; i < NumBits; ++i) {
      REQUIRE(BS->Get(i) == Oracle[i]);
    }
  };

  std::mt19937_64 Rng {0x154F1E5ULL};
  for (size_t Iter = 0; Iter < 200; ++Iter) {
    const size_t Start = Rng() % NumBits;
    const size_t MaxLen = NumBits - Start;
    const size_t Len = (Iter % 13 == 0) ? 0 : (Rng() % std::min<size_t>(MaxLen, 195) + 1);

    // Check AllUnset
    bool ExpectedUnset = true;
    for (size_t i = Start; i < Start + Len; ++i) {
      if (Oracle[i]) {
        ExpectedUnset = false;
        break;
      }
    }
    CHECK(BS->AllUnset(Start, Len) == ExpectedUnset);

    const uint32_t Action = Iter % 4;
    if (Action == 0) {
      size_t ExpectedNew = 0;
      for (size_t i = Start; i < Start + Len; ++i) {
        if (!Oracle[i]) {
          ++ExpectedNew;
          Oracle[i] = true;
        }
      }
      CHECK(BS->SetRangeAndCountNewlySet(Start, Len) == ExpectedNew);
    } else if (Action == 1) {
      size_t ExpectedCleared = 0;
      for (size_t i = Start; i < Start + Len; ++i) {
        if (Oracle[i]) {
          ++ExpectedCleared;
          Oracle[i] = false;
        }
      }
      CHECK(BS->ClearRangeAndCountCleared(Start, Len) == ExpectedCleared);
    } else if (Action == 2) {
      for (size_t i = Start; i < Start + Len; ++i) {
        Oracle[i] = true;
      }
      BS->SetRange(Start, Len);
    } else {
      // Force full all-ones words to exercise Forward/Backward all-ones skip paths
      const size_t BlockStart = (Rng() % 6) * 64;
      for (size_t i = BlockStart; i < BlockStart + 128; ++i) {
        Oracle[i] = true;
      }
      BS->SetRange(BlockStart, 128);
    }
    VerifyExact();

    // Verify ForwardScanForRange<true> and BackwardScanForRange<true>
    for (size_t RunLen : {size_t {1}, size_t {7}, size_t {64}, size_t {73}}) {
      const size_t ScanBegin = Rng() % (NumBits - RunLen);
      const auto Fwd = BS->ForwardScanForRange<true>(ScanBegin, RunLen, NumBits);
      size_t ExpFwd = ~0ULL;
      size_t Consec = 0;
      for (size_t i = ScanBegin; i < NumBits; ++i) {
        if (!Oracle[i]) {
          ++Consec;
          if (Consec == RunLen) {
            ExpFwd = i + 1 - RunLen;
            break;
          }
        } else {
          Consec = 0;
        }
      }
      CHECK(Fwd.FoundElement == ExpFwd);

      const size_t BackStart = (RunLen - 1) + (Rng() % (NumBits - RunLen + 1));
      const auto Bwd = BS->BackwardScanForRange<true>(BackStart, RunLen, 0);
      size_t ExpBwd = ~0ULL;
      Consec = 0;
      for (size_t i = BackStart + 1; i-- > 0;) {
        if (!Oracle[i]) {
          ++Consec;
          if (Consec == RunLen) {
            ExpBwd = i;
            break;
          }
        } else {
          Consec = 0;
        }
      }
      CHECK(Bwd.FoundElement == ExpBwd);
    }
  }
}

TEST_CASE("Lane154: IntrusiveArenaAllocator accounting, wrap-around, and reuse") {
  constexpr size_t NumPages = 64;
  constexpr size_t PageSize = FEXCore::Utils::FEX_PAGE_SIZE;
  constexpr size_t TotalBytes = NumPages * PageSize;
  alignas(FEXCore::Utils::FEX_PAGE_SIZE) std::array<uint8_t, TotalBytes> Backing {};

  auto* Arena = new (Backing.data()) Alloc::IntrusiveArenaAllocator(Backing.data(), TotalBytes);

  // Header occupies 1 page for 64 pages; remaining 63 pages are allocatable.
  std::vector<std::pair<void*, size_t>> Live;
  void* P1 = Arena->allocate(PageSize * 20, PageSize);
  REQUIRE(P1 != nullptr);
  Live.emplace_back(P1, PageSize * 20);

  void* P2 = Arena->allocate(PageSize * 20, PageSize);
  REQUIRE(P2 != nullptr);
  Live.emplace_back(P2, PageSize * 20);

  void* P3 = Arena->allocate(PageSize * 20, PageSize);
  REQUIRE(P3 != nullptr);
  Live.emplace_back(P3, PageSize * 20);

  // Only 3 pages left: 4 pages must fail, 3 pages must succeed.
  CHECK(Arena->new_construct<std::array<uint8_t, PageSize * 4>>() == nullptr);
  void* P4 = Arena->allocate(PageSize * 3, PageSize);
  REQUIRE(P4 != nullptr);
  Live.emplace_back(P4, PageSize * 3);

  // Arena is now 100% full.
  CHECK(Arena->new_construct<uint8_t>(static_cast<uint8_t>(1)) == nullptr);
  CHECK(Arena->new_construct<uint64_t>(42ULL) == nullptr);

  // Free P1 (20 pages) and P2 (20 pages) -> contiguous 40-page hole at front, forcing wrap-around.
  Arena->deallocate(P1, PageSize * 20, PageSize);
  Arena->deallocate(P2, PageSize * 20, PageSize);

  void* Big = Arena->allocate(PageSize * 35, PageSize);
  REQUIRE(Big != nullptr);
  CHECK(Big == P1);

  // Free P3 and P4, then allocate a block that straddles the previous LastAllocatedPageOffset.
  Arena->deallocate(P3, PageSize * 20, PageSize);
  Arena->deallocate(P4, PageSize * 3, PageSize);
  Arena->deallocate(Big, PageSize * 35, PageSize);

  // Full 63 pages should be recoverable after freeing everything.
  void* Whole = Arena->allocate(PageSize * 63, PageSize);
  REQUIRE(Whole != nullptr);
  Arena->deallocate(Whole, PageSize * 63, PageSize);

  // Zero-byte allocation rounds to 1 page; new_construct forwards arguments.
  struct PairObj {
    uint64_t A;
    uint64_t B;
  };
  auto* Obj = Arena->new_construct<PairObj>(0x1234ULL, 0x5678ULL);
  REQUIRE(Obj != nullptr);
  CHECK(Obj->A == 0x1234ULL);
  CHECK(Obj->B == 0x5678ULL);
  Arena->deallocate(Obj, sizeof(PairObj), alignof(PairObj));

  void* ZeroAlloc = Arena->allocate(0, 1);
  REQUIRE(ZeroAlloc != nullptr);
  Arena->deallocate(ZeroAlloc, 0, 1);
}

TEST_CASE("Lane154: atomic_bitset word-level and multi-threaded stress") {
  // Single-threaded exact coverage: fragmented words, count==64, >64 blocker skip, wrap-around, aligned-head free.
  {
    constexpr size_t Bits = 64 * 16; // 1024 bits
    alignas(64) std::array<uint64_t, Bits / 64> Backing {};
    FEXCore::Utils::atomic_bitset<true, false> BS;
    BS.init(Backing.data(), Bits);

    // Fragment word 0 with alternating bits to exercise find_zero_run_inside_word early exits.
    for (size_t i = 0; i < 64; i += 2) {
      REQUIRE(BS.allocate(1) == i);
      if (i + 1 < 64) {
        REQUIRE(BS.allocate(1) == i + 1);
      }
    }
    for (size_t i = 1; i < 64; i += 2) {
      BS.free(i, 1);
    }
    // Every zero run in word 0 has length 1, so allocating 2 bits must skip word 0 and land in word 1.
    const size_t TwoIdx = BS.allocate(2);
    REQUIRE(TwoIdx == 64);

    // Count == 64 must skip word 0 and word 1 and land at bit 128.
    const size_t FullWordIdx = BS.allocate(64);
    REQUIRE(FullWordIdx == 128);
    BS.free(FullWordIdx, 64);
    CHECK(Backing[2] == 0);

    // Blocker at MSB of word 3 (bit 255) while words 4..7 are empty -> 200-bit alloc must skip past word 3 and start at bit 256.
    Backing[3] = 1ULL << 63;
    const size_t BigIdx = BS.allocate(200);
    REQUIRE(BigIdx == 256);
    // Free aligned-head large allocation (exercises release store on head word).
    BS.free(BigIdx, 200);
    CHECK(Backing[4] == 0);
    CHECK(Backing[5] == 0);
    CHECK(Backing[6] == 0);
    CHECK(Backing[7] == 0);

    // Force wrap-around from near the end of the bitset.
    BS.clear();
    const size_t NearEnd = BS.allocate(64 * 14);
    REQUIRE(NearEnd == 0);
    BS.free(0, 64 * 8);
    // Remaining tail has only 128 bits, so 200-bit allocation must wrap around to bit 0.
    const size_t Wrapped = BS.allocate(200);
    REQUIRE(Wrapped == 0);
    BS.free(Wrapped, 200);
    BS.free(64 * 8, 64 * 6);
  }

  // Multi-threaded contention stress: verify zero overlapping live ranges across 4 threads.
  {
    constexpr size_t Bits = 64 * 64; // 4096 bits
    alignas(64) std::array<uint64_t, Bits / 64> Backing {};
    std::array<std::atomic<uint8_t>, Bits> Owners {};
    for (auto& O : Owners) {
      O.store(0, std::memory_order_relaxed);
    }
    FEXCore::Utils::atomic_bitset<true, false> BS;
    BS.init(Backing.data(), Bits);

    std::atomic<bool> OverlapDetected {false};
    constexpr size_t Sizes[] = {1, 3, 7, 16, 32, 64, 65, 97, 128, 193};
    std::vector<std::thread> Threads;
    for (int t = 0; t < 4; ++t) {
      Threads.emplace_back([&, t] {
        std::mt19937_64 Rng {0x154BEEFULL + static_cast<uint64_t>(t)};
        std::vector<std::pair<size_t, size_t>> Held;
        for (int Iter = 0; Iter < 2500; ++Iter) {
          if (Held.size() < 8 && (Held.empty() || (Rng() & 1))) {
            const size_t Sz = Sizes[Rng() % std::size(Sizes)];
            const size_t Idx = BS.allocate(Sz);
            if (Idx != BS.invalid()) {
              for (size_t b = 0; b < Sz; ++b) {
                if (Owners[Idx + b].exchange(1, std::memory_order_acq_rel) != 0) {
                  OverlapDetected.store(true, std::memory_order_relaxed);
                }
              }
              Held.emplace_back(Idx, Sz);
            }
          } else {
            const size_t Pick = Rng() % Held.size();
            const auto [Idx, Sz] = Held[Pick];
            Held.erase(Held.begin() + static_cast<ptrdiff_t>(Pick));
            for (size_t b = 0; b < Sz; ++b) {
              if (Owners[Idx + b].exchange(0, std::memory_order_acq_rel) != 1) {
                OverlapDetected.store(true, std::memory_order_relaxed);
              }
            }
            BS.free(Idx, Sz);
          }
        }
        for (const auto& [Idx, Sz] : Held) {
          for (size_t b = 0; b < Sz; ++b) {
            Owners[Idx + b].store(0, std::memory_order_release);
          }
          BS.free(Idx, Sz);
        }
      });
    }
    for (auto& Th : Threads) {
      Th.join();
    }
    CHECK_FALSE(OverlapDetected.load());
    for (uint64_t Word : Backing) {
      CHECK(Word == 0);
    }
  }
}
