// SPDX-License-Identifier: MIT
#include "Common/X87Math.h"

#include <catch2/catch_test_macros.hpp>

#include <random>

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
