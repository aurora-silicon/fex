// SPDX-License-Identifier: MIT
// DIV, IDIV and AAM raise SIGFPE if the divisor is zero or the quotient doesn't fit. The handler sees the state before the instruction.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <type_traits>
#include <ucontext.h>
#include <unistd.h>

namespace {
#ifdef __x86_64__
using Wide = __int128;
using UWide = unsigned __int128;
constexpr int AX = REG_RAX, CX = REG_RCX, DX = REG_RDX, SI = REG_RSI, IP = REG_RIP;
#else
using Wide = int64_t;
using UWide = uint64_t;
constexpr int AX = REG_EAX, CX = REG_ECX, DX = REG_EDX, SI = REG_ESI, IP = REG_EIP;
#endif

// CF, PF, AF, ZF, SF and OF
constexpr uint32_t StatusFlags = 0x8d5;

constexpr uint32_t BeforeDivision = 0x1111'1111;
constexpr uint32_t AfterDivision = 0x2222'2222;

struct Registers {
  uintptr_t A, D;
  bool operator==(const Registers&) const = default;
};

struct {
  volatile int Count;
  int Code;
  uintptr_t Address, Trap, Error, SI;
  uint32_t Flags;
  uint8_t Instruction[4];
  uintptr_t RIP;
  Registers Regs;
} Fault;

// What the handler does: go on behind the division, or do it again with this divisor.
int SkipBytes;
uintptr_t NewDivisor;

void Handler(int, siginfo_t* Info, void* Context) {
  auto& GRegs = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  Fault.Count = Fault.Count + 1;
  Fault.Code = Info->si_code;
  Fault.Address = reinterpret_cast<uintptr_t>(Info->si_addr);
  Fault.Trap = GRegs[REG_TRAPNO];
  Fault.Error = GRegs[REG_ERR];
  Fault.SI = GRegs[SI];
  Fault.Flags = GRegs[REG_EFL] & StatusFlags;
  Fault.RIP = GRegs[IP];
  memcpy(Fault.Instruction, reinterpret_cast<void*>(Fault.RIP), sizeof(Fault.Instruction));
  Fault.Regs = {static_cast<uintptr_t>(GRegs[AX]), static_cast<uintptr_t>(GRegs[DX])};
  if (NewDivisor) {
    GRegs[CX] = NewDivisor;
  } else {
    GRegs[IP] += SkipBytes;
  }
}

struct HandleSIGFPE {
  explicit HandleSIGFPE(int Skip, uintptr_t Divisor = 0) {
    SkipBytes = Skip;
    NewDivisor = Divisor;
    Fault = {};
    struct sigaction Action {};
    Action.sa_sigaction = Handler;
    Action.sa_flags = SA_SIGINFO;
    sigaction(SIGFPE, &Action, &Old);
  }
  ~HandleSIGFPE() {
    sigaction(SIGFPE, &Old, nullptr);
  }
  struct sigaction Old;
};

struct Outcome {
  Registers Regs;
  uint32_t SI;
};

// ESI is written in the same block as the division.
#define DIVISION(Name, Setup, Instruction)                                                  \
  Outcome Name(Registers Regs, uintptr_t Divisor) {                                         \
    uintptr_t SI;                                                                           \
    __asm volatile("mov esi, 0x11111111\n" Setup Instruction "\n mov esi, 0x22222222\n"     \
                   : "+a"(Regs.A), "+d"(Regs.D), "+c"(Divisor), "=&S"(SI)::"cc", "memory"); \
    return {Regs, static_cast<uint32_t>(SI)};                                               \
  }

DIVISION(Div8, "", "div cl")
DIVISION(Div16, "", "div cx")
DIVISION(Div32, "", "div ecx")
DIVISION(Div32Zero, "xor edx, edx\n", "div ecx")
DIVISION(IDiv8, "", "idiv cl")
DIVISION(IDiv16, "", "idiv cx")
DIVISION(IDiv32, "", "idiv ecx")
DIVISION(IDiv32Sign, "cdq\n", "idiv ecx")
#ifdef __x86_64__
DIVISION(Div64, "", "div rcx")
DIVISION(Div64Zero, "xor edx, edx\n", "div rcx")
DIVISION(IDiv64, "", "idiv rcx")
DIVISION(IDiv64Sign, "cqo\n", "idiv rcx")
#endif

uintptr_t Insert(uintptr_t Old, uintptr_t Value, unsigned Bits) {
  if (Bits >= 32) {
    // A 32-bit result clears the upper half of the register.
    return Bits == 32 ? static_cast<uint32_t>(Value) : Value;
  }
  const uintptr_t Mask = (uintptr_t {1} << Bits) - 1;
  return (Old & ~Mask) | (Value & Mask);
}

// The registers after the division, or nothing if it faults. T is the type of the divisor.
template<typename T>
std::optional<Registers> Expected(Registers Regs, uintptr_t DivisorReg) {
  constexpr unsigned Bits = sizeof(T) * 8;
  using U = std::make_unsigned_t<T>;
  using Dividend = std::conditional_t<std::is_signed_v<T>, Wide, UWide>;

  const T Divisor = static_cast<T>(DivisorReg);
  const U Low = static_cast<U>(Regs.A);
  const U High = static_cast<U>(Bits == 8 ? Regs.A >> 8 : Regs.D);
  // The upper half gives the sign.
  const Dividend Value = static_cast<Dividend>((static_cast<UWide>(static_cast<Dividend>(static_cast<T>(High))) << Bits) | Low);

  if (Divisor == 0) {
    return std::nullopt;
  }
  // The most negative dividend divided by -1 doesn't even fit in the wide type.
  const bool Negate = std::is_signed_v<T> && Divisor == static_cast<T>(-1);
  const Dividend Quotient = Negate ? static_cast<Dividend>(-static_cast<UWide>(Value)) : Value / static_cast<Dividend>(Divisor);
  const Dividend Remainder = Negate ? 0 : Value % static_cast<Dividend>(Divisor);
  if (static_cast<Dividend>(static_cast<T>(Quotient)) != Quotient || (Negate && Value != 0 && (Value < 0) == (Quotient < 0))) {
    return std::nullopt;
  }

  const auto Q = static_cast<uintptr_t>(Quotient);
  const auto R = static_cast<uintptr_t>(Remainder);
  if (Bits == 8) {
    return Registers {Insert(Regs.A, (Q & 0xff) | ((R & 0xff) << 8), 16), Regs.D};
  }
  return Registers {Insert(Regs.A, Q, Bits), Insert(Regs.D, R, Bits)};
}

enum class Upper { Any, Zero, Sign };

template<typename T>
void Check(Outcome (*Divide)(Registers, uintptr_t), int Length, Upper Kind = Upper::Any) {
  constexpr unsigned Bits = sizeof(T) * 8;
  constexpr uintptr_t Top = uintptr_t {1} << (Bits - 1);
  // Bits above the operand size must not matter.
  constexpr uintptr_t Garbage =
    Bits < sizeof(uintptr_t) * 8 ? static_cast<uintptr_t>(0x5a5a'5a5a'5a5a'5a5aULL) << (Bits % (sizeof(uintptr_t) * 8)) : 0;
  constexpr uintptr_t Values[] = {
    0, 1, 2, 3, 7, 10, Top / 2, Top - 2, Top - 1, Top, Top + 1, Top + 2, Top + Top / 2, ~uintptr_t {0} - 9, ~uintptr_t {0} - 2, ~uintptr_t {0} - 1, ~uintptr_t {0}};
  const HandleSIGFPE Handle {Length};

  int Faults = 0;
  int Wrong = 0;
  for (const auto Low : Values) {
    for (const auto High : Values) {
      if (Kind != Upper::Any && High != 0) {
        continue;
      }
      for (const auto Divisor : Values) {
        Registers Regs {Low ^ Garbage, High ^ Garbage};
        if (Bits == 8) {
          Regs.A = (Garbage & ~uintptr_t {0xffff}) | ((High & 0xff) << 8) | (Low & 0xff);
        }
        Registers AtDivision = Regs;
        if (Kind == Upper::Zero) {
          AtDivision.D = 0;
        } else if (Kind == Upper::Sign) {
          AtDivision.D = Bits == 32 ? static_cast<uint32_t>(static_cast<int32_t>(Low) >> 31) :
                                      static_cast<uintptr_t>(static_cast<intptr_t>(Low) >> (sizeof(intptr_t) * 8 - 1));
        }

        const auto Result = Expected<T>(AtDivision, Divisor);
        Fault.Count = 0;
        const auto Got = Divide(Regs, Divisor ^ Garbage);

        bool Right = Got.SI == AfterDivision && Got.Regs == Result.value_or(AtDivision) && Fault.Count == !Result;
        if (!Result && Fault.Count) {
          // The last byte is the ModRM byte. It is 0xf1 for DIV and 0xf9 for IDIV, with the divisor in CL, CX, ECX or RCX.
          Right &= Fault.Code == FPE_INTDIV && Fault.Address == Fault.RIP && Fault.Trap == 0 && Fault.Error == 0 &&
                   Fault.SI == BeforeDivision && Fault.Regs == AtDivision && (Fault.Instruction[Length - 1] & 0xf7) == 0xf1;
        }
        Faults += !Result;
        if (!Right && ++Wrong <= 5) {
          UNSCOPED_INFO("Upper " << std::hex << AtDivision.D << " lower " << AtDivision.A << " divisor " << Divisor << ": faults " << Fault.Count
                                 << ", expected " << !Result << ", got " << Got.Regs.A << " and " << Got.Regs.D << ". Last fault: code "
                                 << Fault.Code << ", address " << Fault.Address << ", RIP " << Fault.RIP << ", trap " << Fault.Trap << ", error "
                                 << Fault.Error << ", ESI " << Fault.SI << ", RAX " << Fault.Regs.A << ", RDX " << Fault.Regs.D);
        }
      }
    }
  }
  CHECK(Wrong == 0);
  CHECK(Faults != 0);
}
} // namespace

TEST_CASE("DIV") {
  SECTION("8 bit") {
    Check<uint8_t>(Div8, 2);
  }
  SECTION("16 bit") {
    Check<uint16_t>(Div16, 3);
  }
  SECTION("32 bit") {
    Check<uint32_t>(Div32, 2);
  }
  SECTION("32 bit, upper half is zero") {
    Check<uint32_t>(Div32Zero, 2, Upper::Zero);
  }
#ifdef __x86_64__
  SECTION("64 bit") {
    Check<uint64_t>(Div64, 3);
  }
  SECTION("64 bit, upper half is zero") {
    Check<uint64_t>(Div64Zero, 3, Upper::Zero);
  }
#endif
}

TEST_CASE("IDIV") {
  SECTION("8 bit") {
    Check<int8_t>(IDiv8, 2);
  }
  SECTION("16 bit") {
    Check<int16_t>(IDiv16, 3);
  }
  SECTION("32 bit") {
    Check<int32_t>(IDiv32, 2);
  }
  SECTION("32 bit, upper half is the sign") {
    Check<int32_t>(IDiv32Sign, 2, Upper::Sign);
  }
#ifdef __x86_64__
  SECTION("64 bit") {
    Check<int64_t>(IDiv64, 3);
  }
  SECTION("64 bit, upper half is the sign") {
    Check<int64_t>(IDiv64Sign, 3, Upper::Sign);
  }
#endif
}

TEST_CASE("The handler changes the divisor") {
  const HandleSIGFPE Handle {0, 7};
  const auto Got = Div32({100, 0}, 0);
  CHECK(Fault.Count == 1);
  CHECK(Got.Regs.A == 14);
  CHECK(Got.Regs.D == 2);
}

TEST_CASE("The flags stay") {
  const HandleSIGFPE Handle {2};
// Sets the flags in some way after a comparison that gives ZF and PF, then divides by zero. Returns the flags after that.
#define FLAGS_AFTER_DIVISION(Setup, Instruction)                                                                               \
  [] {                                                                                                                         \
    uint32_t A = 0xd500, D = 0, B = 0x100f;                                                                                    \
    __asm volatile("cmp edx, edx\n" Setup "\n" Instruction "\n lahf\n" : "+a"(A), "+d"(D), "+b"(B) : "c"(0) : "cc", "memory"); \
    return (A >> 8) & StatusFlags;                                                                                             \
  }
#define FLAGS_TEST(Setup, Flags)                                        \
  {Setup "; div ecx", FLAGS_AFTER_DIVISION(Setup, "div ecx"), Flags}, { \
    Setup "; idiv cl", FLAGS_AFTER_DIVISION(Setup, "idiv cl"), Flags    \
  }
  const struct {
    const char* Name;
    uint32_t (*Run)();
    uint32_t Expected;
  } Tests[] = {
    FLAGS_TEST("clc", 0x44),  FLAGS_TEST("stc", 0x45),    FLAGS_TEST("cmp dl, dl", 0x44), FLAGS_TEST("cmp dl, 1", 0x95),
    FLAGS_TEST("sahf", 0xd5), FLAGS_TEST("inc bl", 0x10), FLAGS_TEST("dec bh", 0x14),
  };
#undef FLAGS_TEST
#undef FLAGS_AFTER_DIVISION
  for (const auto& Test : Tests) {
    INFO(Test.Name);
    Fault.Count = 0;
    CHECK(Test.Run() == Test.Expected);
    CHECK(Fault.Count == 1);
    CHECK(Fault.Flags == Test.Expected);
  }
}

// The program goes on with these registers from the signal frame.
TEST_CASE("The x87, MMX and YMM registers stay") {
  const HandleSIGFPE Handle {0, 7};
  uint32_t A = 100, D = 0, C = 0;

  double Sum {};
  __asm volatile("fld1; fld1; faddp; div ecx; fstp qword ptr %[Sum];"
                 : [Sum] "=m"(Sum), "+a"(A), "+d"(D), "+c"(C)::"cc", "memory", "st", "st(1)");
  CHECK(Sum == 2.0);
  CHECK(A == 14);

  const uint64_t Value = 0x0123'4567'89ab'cdef;
  uint64_t Result {};
  D = C = 0;
  __asm volatile("movq mm0, %[Value]; paddb mm0, mm0; div ecx; movq %[Result], mm0; emms;"
                 : [Result] "=m"(Result), "+a"(A), "+d"(D), "+c"(C)
                 : [Value] "m"(Value)
                 : "cc", "memory", "mm0", "st", "st(1)", "st(2)", "st(3)", "st(4)", "st(5)", "st(6)", "st(7)");
  CHECK(Result == 0x0246'8ace'1256'9ade);
  CHECK(Fault.Count == 2);

  if (__builtin_cpu_supports("avx2")) {
    std::array<uint64_t, 4> Vector {};
    D = C = 0;
    __asm volatile("vpcmpeqd ymm0, ymm0, ymm0; div ecx; vmovdqu %[Vector], ymm0; vzeroupper;"
                   : [Vector] "=m"(Vector), "+a"(A), "+d"(D), "+c"(C)::"cc", "memory", "xmm0");
    CHECK(Vector == std::array<uint64_t, 4> {~0ULL, ~0ULL, ~0ULL, ~0ULL});
    CHECK(Fault.Count == 3);
  }
}

#ifndef __x86_64__
TEST_CASE("AAM divides by its immediate") {
  const HandleSIGFPE Handle {2};
  uint32_t A = 0x1234'5678;
  // The assembler only accepts AAM with an immediate of 0 as bytes.
  __asm volatile(".byte 0xd4, 0\n" : "+a"(A)::"cc", "memory");
  CHECK(Fault.Count == 1);
  CHECK(Fault.Code == FPE_INTDIV);
  CHECK(Fault.Address == Fault.RIP);
  CHECK(Fault.Instruction[0] == 0xd4);
  CHECK(A == 0x1234'5678);
}
#endif

TEST_CASE("Without a handler that can run, the program ends") {
  const auto Action = GENERATE(as<std::string> {}, "default", "ignored", "blocked");
  CAPTURE(Action);
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    const HandleSIGFPE Handle {2};
    if (Action == "default") {
      signal(SIGFPE, SIG_DFL);
    } else if (Action == "ignored") {
      signal(SIGFPE, SIG_IGN);
    } else {
      sigset_t Mask;
      sigemptyset(&Mask);
      sigaddset(&Mask, SIGFPE);
      sigprocmask(SIG_BLOCK, &Mask, nullptr);
    }
    Div32({1, 0}, 0);
    _exit(1);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFSIGNALED(Status));
  CHECK(WTERMSIG(Status) == SIGFPE);
}
