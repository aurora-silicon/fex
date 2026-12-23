#include <catch2/catch_test_macros.hpp>

#include <cfenv>
#include <cstdint>

// x87 operations whose results aren't used. The invalid flag in the status word is all that is left of them.

struct F80 {
  uint64_t Significand;
  uint16_t SignExponent;
};

constexpr uint64_t IntegerBit = 1ULL << 63;
constexpr F80 Zero {0, 0};
constexpr F80 Eighth {IntegerBit, 0x3ffc};
constexpr F80 One {IntegerBit, 0x3fff};
constexpr F80 MinusOne {IntegerBit, 0xbfff};
constexpr F80 Two {IntegerBit, 0x4000};
constexpr F80 Pi {0xc90f'daa2'2168'c235ULL, 0x4000};
constexpr F80 Inf {IntegerBit, 0x7fff};
constexpr F80 MinusInf {IntegerBit, 0xffff};
constexpr F80 QuietNaN {0xc000'0000'0000'1234ULL, 0x7fff};
constexpr F80 SignalingNaN {0x8000'0000'0000'1234ULL, 0x7fff};

// Runs the code with two values on the stack, and returns the invalid flag.
#define OPERATION(Name, Code)                                                                       \
  [[gnu::noinline]]                                                                                 \
  static bool Name(const F80& ST0, const F80& ST1) {                                                \
    uint16_t FSW;                                                                                   \
    asm volatile("fninit; fld tbyte ptr %2; fld tbyte ptr %1\n" Code "\nfnstsw word ptr %0; fninit" \
                 : "=m"(FSW)                                                                        \
                 : "m"(ST0), "m"(ST1)                                                               \
                 : "cc", "st", "st(1)", "st(2)");                                                   \
    return FSW & 1;                                                                                 \
  }

#define DROP2 "\nfstp st(0); fstp st(0)"
OPERATION(Add, "fadd st(0), st(1)" DROP2)
OPERATION(AddPop, "faddp; fstp st(0)")
OPERATION(Sub, "fsub st(0), st(1)" DROP2)
OPERATION(Mul, "fmul st(0), st(1)" DROP2)
OPERATION(Div, "fdiv st(0), st(1)" DROP2)
OPERATION(DivOther, "fdiv st(1), st(0)" DROP2)
OPERATION(Sqrt, "fsqrt" DROP2)
OPERATION(Round, "frndint" DROP2)
OPERATION(Scale, "fscale" DROP2)
OPERATION(Rem, "fprem" DROP2)
OPERATION(Rem1, "fprem1" DROP2)
OPERATION(Sin, "fsin" DROP2)
OPERATION(Cos, "fcos" DROP2)
OPERATION(SinCos, "fsincos; fstp st(0)" DROP2)
OPERATION(Tan, "fptan; fstp st(0)" DROP2)
OPERATION(Atan, "fpatan; fstp st(0)")
OPERATION(Exp, "f2xm1" DROP2)
OPERATION(Log, "fyl2x; fstp st(0)")
OPERATION(Log1, "fyl2xp1; fstp st(0)")

// Something that never sets the flag uses the result, or moves it.
OPERATION(DivSign, "fdiv st(0), st(1); fchs; fabs" DROP2)
OPERATION(DivMove, "fdiv st(0), st(1); cmp eax, eax; fcmovne st(0), st(1)" DROP2)
OPERATION(DivExtract, "fdiv st(0), st(1); fxtract; fstp st(0)" DROP2)
OPERATION(DivExchange, "fdiv st(0), st(1); fxch; fst st(1)" DROP2)
OPERATION(DivOverwrite, "fdiv st(0), st(1); fstp st(1); fld1; fstp st(1); fstp st(0)")

// The jump ends the block that loads the values.
OPERATION(DivOtherBlock, "jmp 2f; 2: fdiv st(0), st(1); fstp st(0); fld1" DROP2)

// The operation stays before FNCLEX.
OPERATION(DivClear, "fdiv st(0), st(1); fnclex" DROP2)

// The invalid flag tells which value FSQRT got. PF is set if the lowest byte of Value has an even number of ones.
#define MOVE(Name, Instruction)                                                                            \
  [[gnu::noinline]]                                                                                        \
  static bool Name(const F80& ST0, const F80& ST1, uint32_t Value) {                                       \
    uint16_t FSW;                                                                                          \
    asm volatile("fninit; fld tbyte ptr %2; fld tbyte ptr %1; test %3, %3; " Instruction " st(0), st(1)\n" \
                 "fsqrt" DROP2 "\nfnstsw word ptr %0; fninit"                                              \
                 : "=m"(FSW)                                                                               \
                 : "m"(ST0), "m"(ST1), "r"(Value)                                                          \
                 : "cc", "st", "st(1)", "st(2)");                                                          \
    return FSW & 1;                                                                                        \
  }
MOVE(MoveIfPF, "fcmovu")
MOVE(MoveIfNotPF, "fcmovnu")

struct Test {
  const char* Name;
  bool (*Function)(const F80& ST0, const F80& ST1);
  F80 ST0, ST1;
  bool Invalid;
};
#define TEST(Function, ...) {#Function, Function, __VA_ARGS__}

static const Test Tests[] = {
  TEST(Add, One, Two, false),
  TEST(Add, QuietNaN, One, false),
  TEST(Add, Inf, MinusInf, true),
  TEST(Add, SignalingNaN, One, true),
  TEST(AddPop, One, Two, false),
  TEST(AddPop, Inf, MinusInf, true),
  TEST(Sub, Inf, One, false),
  TEST(Sub, Inf, Inf, true),
  TEST(Mul, Zero, Two, false),
  TEST(Mul, Zero, Inf, true),
  TEST(Div, One, Two, false),
  TEST(Div, One, Zero, false),
  TEST(Div, Zero, Zero, true),
  TEST(DivOther, One, Two, false),
  TEST(DivOther, Inf, Inf, true),
  TEST(Sqrt, Two, One, false),
  TEST(Sqrt, MinusOne, One, true),
  TEST(Round, Pi, One, false),
  TEST(Round, SignalingNaN, One, true),
  TEST(Scale, One, Two, false),
  TEST(Scale, Zero, Inf, true),
  TEST(Rem, Pi, One, false),
  TEST(Rem, Inf, One, true),
  TEST(Rem, One, Zero, true),
  TEST(Rem1, Pi, One, false),
  TEST(Rem1, Inf, One, true),
  TEST(Sin, One, One, false),
  TEST(Sin, Inf, One, true),
  TEST(Cos, One, One, false),
  TEST(Cos, Inf, One, true),
  TEST(SinCos, One, One, false),
  TEST(SinCos, Inf, One, true),
  TEST(Tan, One, One, false),
  TEST(Tan, Inf, One, true),
  TEST(Atan, One, Two, false),
  TEST(Atan, SignalingNaN, One, true),
  TEST(Exp, Eighth, One, false),
  TEST(Exp, SignalingNaN, One, true),
  TEST(Log, Two, One, false),
  TEST(Log, SignalingNaN, One, true),
  TEST(Log1, Eighth, One, false),
  TEST(Log1, SignalingNaN, One, true),
  TEST(DivSign, One, Two, false),
  TEST(DivSign, Zero, Zero, true),
  TEST(DivMove, One, Two, false),
  TEST(DivMove, Zero, Zero, true),
  TEST(DivExtract, One, Two, false),
  TEST(DivExtract, Zero, Zero, true),
  TEST(DivExchange, One, Two, false),
  TEST(DivExchange, Zero, Zero, true),
  TEST(DivOverwrite, One, Two, false),
  TEST(DivOverwrite, Zero, Zero, true),
  TEST(DivOtherBlock, One, Two, false),
  TEST(DivOtherBlock, Zero, Zero, true),
  TEST(DivClear, Zero, Zero, false),
};

TEST_CASE("Results that aren't used") {
  for (const auto& Test : Tests) {
    CAPTURE(Test.Name, Test.ST0.Significand, Test.ST0.SignExponent, Test.ST1.Significand, Test.ST1.SignExponent);
    CHECK(Test.Function(Test.ST0, Test.ST1) == Test.Invalid);
  }
}

TEST_CASE("FCMOVU before an operation whose result isn't used") {
  for (const uint32_t Value : {0x0U, 0x3U, 0x81U, 0x8000U, 0x1U, 0x2U, 0x7U, 0x8001U}) {
    const bool PF = !__builtin_parity(Value & 0xff);
    CAPTURE(Value, PF);
    CHECK(MoveIfPF(One, MinusOne, Value) == PF);
    CHECK(MoveIfPF(MinusOne, One, Value) == !PF);
    CHECK(MoveIfNotPF(One, MinusOne, Value) == !PF);
    CHECK(MoveIfNotPF(MinusOne, One, Value) == PF);
  }
}

#ifdef __i386__
// glibc divides zero by zero for this and drops the result. The 64-bit version uses SSE.
TEST_CASE("feraiseexcept") {
  feclearexcept(FE_ALL_EXCEPT);
  CHECK(fetestexcept(FE_INVALID) == 0);
  feraiseexcept(FE_INVALID);
  CHECK(fetestexcept(FE_INVALID) == FE_INVALID);
  feclearexcept(FE_ALL_EXCEPT);
}
#endif
