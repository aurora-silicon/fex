// Code that runs often may be translated again, together with the function around it. The results must not depend on how often code ran
// before, or on which path ran first.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <bit>
#include <csetjmp>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define FUNCTION(Type, Name, Args, ...) \
  extern "C" Type Name Args;            \
  asm(".text\n.p2align 4\n.globl " #Name "\n" #Name ":\n" __VA_ARGS__ "\n");

// RDX = 0 leaves the path that sets all flags again, for one that reads the flags from before the branch.
FUNCTION(uint64_t, AddThenLeave, (uint64_t A, uint64_t B, uint64_t Stay), R"(
  mov rcx, rdx
  add rdi, rsi
  jrcxz 2f
  mov rax, rdi
  xor ecx, ecx
  ret
2:
  pushfq
  pop rax
  and eax, 0x8d5
  ret
)")

// The branch depends on the flags that the late path reads.
FUNCTION(uint64_t, CompareThenLeave, (uint64_t A, uint64_t B), R"(
  cmp rdi, rsi
  jb 2f
  xor eax, eax
  ret
2:
  pushfq
  pop rax
  and eax, 0x8d5
  ret
)")

// Takes the other path in iteration RSI only, and returns 3 * RDI + 4 if there is such an iteration.
FUNCTION(uint64_t, LoopWithLatePath, (uint64_t Iterations, uint64_t LateIteration), R"(
  xor eax, eax
  xor ecx, ecx
2:
  inc rcx
  cmp rcx, rsi
  je 4f
  add rax, 3
3:
  cmp rcx, rdi
  jne 2b
  ret
4:
  add rax, 7
  jmp 3b
)")

FUNCTION(uint64_t, Recurse, (uint64_t Depth), R"(
  test rdi, rdi
  je 2f
  push rdi
  dec rdi
  call Recurse
  pop rdi
  add rax, rdi
  ret
2:
  xor eax, eax
  ret
)")

// Calls Code(Arg) with EAX = 0
FUNCTION(uint32_t, CallWithZero, (uint32_t Arg, const uint8_t* Code), R"(
  xor eax, eax
  jmp rsi
)")

namespace {
constexpr uint64_t CF = 1, PF = 4, AF = 0x10, ZF = 0x40, SF = 0x80, OF = 0x800;

uint64_t ResultFlags(uint64_t A, uint64_t B, uint64_t Result) {
  return (std::popcount(Result & 0xff) & 1 ? 0 : PF) | ((A ^ B ^ Result) & AF) | (Result ? 0 : ZF) | (Result >> 63 ? SF : 0);
}
uint64_t AddFlags(uint64_t A, uint64_t B) {
  const uint64_t Result = A + B;
  return ResultFlags(A, B, Result) | (Result < A ? CF : 0) | (((A ^ Result) & (B ^ Result)) >> 63 ? OF : 0);
}
uint64_t CompareFlags(uint64_t A, uint64_t B) {
  const uint64_t Result = A - B;
  return ResultFlags(A, B, Result) | (A < B ? CF : 0) | (((A ^ B) & (A ^ Result)) >> 63 ? OF : 0);
}

constexpr uint64_t Values[] = {
  0, 1, 0xf, 0x10, 0x7f, 0x80, 0xff, 0x7fff'ffff, 0x8000'0000, 0xffff'ffff, 0x7fff'ffff'ffff'ffff, 0x8000'0000'0000'0000, ~0ULL, ~0xfULL};
// How often code runs before something new happens
constexpr int Counts[] = {0, 1, 2, 3, 4, 5, 9, 10, 11, 28, 29, 30, 31, 32, 33, 60, 100, 101, 1000};

// Writable code. Each function that a test makes is at an address of its own, so that it is new code.
class CodePool {
public:
  CodePool() {
    Memory = static_cast<uint8_t*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Memory != MAP_FAILED);
  }
  ~CodePool() {
    munmap(Memory, Size);
  }
  uint8_t* Add(const std::vector<uint8_t>& Code) {
    REQUIRE(Used + Code.size() <= Size);
    auto Result = Memory + Used;
    memcpy(Result, Code.data(), Code.size());
    Used += (Code.size() + 63) & ~size_t {63};
    return Result;
  }
  // The next function starts a new page.
  void NextPage() {
    Used = (Used + 4095) & ~size_t {4095};
  }

private:
  static constexpr size_t Size = 4 << 20;
  uint8_t* Memory;
  size_t Used {};
};

using Select = uint32_t (*)(uint32_t);
// uint32_t Select(uint32_t Arg) { return Arg ? 1 : 2; }
const std::vector<uint8_t> SelectCode = {0x85, 0xff, 0x74, 0x06, 0xb8, 1, 0, 0, 0, 0xc3, 0xb8, 2, 0, 0, 0, 0xc3};
constexpr size_t Imm1 = 5, Imm2 = 11;
} // namespace

TEST_CASE("A path that first runs late gets the flags") {
  for (int i = 0; i < 1000; ++i) {
    REQUIRE(AddThenLeave(i, 5, 1) == static_cast<uint64_t>(i) + 5);
    REQUIRE(CompareThenLeave(i, 0) == 0);
  }
  for (int Repeat = 0; Repeat < 50; ++Repeat) {
    for (auto A : Values) {
      for (auto B : Values) {
        CHECK(AddThenLeave(A, B, 0) == AddFlags(A, B));
        CHECK(AddThenLeave(A, B, 1) == A + B);
        CHECK(CompareThenLeave(A, B) == (A < B ? CompareFlags(A, B) : 0));
      }
    }
  }
}

TEST_CASE("Loops that leave their usual path once") {
  for (uint64_t Iterations = 1; Iterations < 150; ++Iterations) {
    for (uint64_t Late = 0; Late <= Iterations; Late += 1 + Late / 8) {
      REQUIRE(LoopWithLatePath(Iterations, Late) == 3 * Iterations + (Late ? 4 : 0));
    }
  }
}

TEST_CASE("Code that changes after it ran a number of times") {
  CodePool Pool;
  for (const bool SamePage : {true, false}) {
    for (auto Count : Counts) {
      if (!SamePage) {
        Pool.NextPage();
      }
      auto Code = Pool.Add(SelectCode);
      auto Function = reinterpret_cast<Select>(Code);
      for (uint32_t Round = 0; Round < 4; ++Round) {
        const uint32_t First = Round ? Round * 100 + 1 : 1, Second = Round ? Round * 100 + 2 : 2;
        for (int i = 0; i < Count; ++i) {
          REQUIRE(Function(1) == First);
        }
        // Has not run at all in the first round
        const uint32_t NewSecond = Second + 50;
        memcpy(Code + Imm2, &NewSecond, 4);
        for (int i = 0; i < Count + 1; ++i) {
          REQUIRE(Function(0) == NewSecond);
          REQUIRE(Function(1) == First);
        }
        const uint32_t NextFirst = (Round + 1) * 100 + 1, NextSecond = (Round + 1) * 100 + 2;
        memcpy(Code + Imm1, &NextFirst, 4);
        REQUIRE(Function(1) == NextFirst);
        memcpy(Code + Imm2, &NextSecond, 4);
        REQUIRE(Function(0) == NextSecond);
      }
    }
  }
}

TEST_CASE("A loop at the end of a very long function") {
  // xor eax, eax, then Blocks times: add eax, 1; jc to the next instruction. That is more than one translation holds.
  // Then: add eax, 3; dec edi; jnz to the add; ret
  constexpr uint32_t Blocks = 3000;
  std::vector<uint8_t> Code = {0x31, 0xc0};
  for (uint32_t i = 0; i < Blocks; ++i) {
    Code.insert(Code.end(), {0x83, 0xc0, 1, 0x72, 0});
  }
  Code.insert(Code.end(), {0x83, 0xc0, 3, 0xff, 0xcf, 0x75, 0xf9, 0xc3});
  CodePool Pool;
  for (uint32_t Iterations : {1, 2, 29, 30, 31, 100, 101, 1000}) {
    auto Function = reinterpret_cast<Select>(Pool.Add(Code));
    for (int i = 0; i < 150; ++i) {
      REQUIRE(Function(Iterations) == Blocks + 3 * Iterations);
    }
  }
}

TEST_CASE("A loop that starts inside of the function's first instruction") {
  const std::vector<uint8_t> Functions[] = {
    // jmp to the second byte. From there: inc eax; dec edi; jnz to the inc; ret
    {0xeb, 0xff, 0xc0, 0xff, 0xcf, 0x75, 0xfa, 0xc3},
    // cmp eax, 0xcfffc0ff; jnz to the second byte. From there it's the same loop, with the same jnz.
    {0x3d, 0xff, 0xc0, 0xff, 0xcf, 0x75, 0xfa, 0xc3},
  };
  CodePool Pool;
  for (const auto& Function : Functions) {
    for (uint32_t Iterations : {1, 2, 3, 299, 300, 301, 302, 1000}) {
      const auto Code = Pool.Add(Function);
      for (int i = 0; i < 400; ++i) {
        REQUIRE(CallWithZero(Iterations, Code) == Iterations);
      }
    }
  }
}

TEST_CASE("The start of a function changes, and a loop on another page doesn't") {
  // mov eax, IMM; jmp to the loop, which starts the next page: add eax, 1; dec edi; jnz to the add; ret
  constexpr size_t LoopOffset = 4096, ImmOffset = 1;
  std::vector<uint8_t> Code(LoopOffset, 0xcc);
  const uint32_t Distance = LoopOffset - 10;
  Code[0] = 0xb8;
  Code[5] = 0xe9;
  memcpy(&Code[6], &Distance, 4);
  Code.insert(Code.end(), {0x83, 0xc0, 1, 0xff, 0xcf, 0x75, 0xf9, 0xc3});
  CodePool Pool;
  for (uint32_t Iterations : {1, 7, 1000}) {
    for (auto Count : Counts) {
      Pool.NextPage();
      auto Start = Pool.Add(Code);
      auto Function = reinterpret_cast<Select>(Start);
      for (uint32_t Round = 1; Round < 5; ++Round) {
        const uint32_t Imm = Round * 10000;
        memcpy(Start + ImmOffset, &Imm, 4);
        for (int i = 0; i < Count + 1; ++i) {
          REQUIRE(Function(Iterations) == Imm + Iterations);
        }
      }
    }
  }
}

TEST_CASE("More new code than a process counts, and a child process") {
  // The later functions get whole units at once. The other path of the earlier ones first runs after that.
  constexpr uint32_t NumFunctions = 8000, NumForChild = 500;
  CodePool Pool;
  std::vector<Select> Functions;
  for (uint32_t i = 0; i < NumFunctions + NumForChild; ++i) {
    auto Code = SelectCode;
    const uint32_t First = i * 2 + 1000, Second = i * 2 + 1001;
    memcpy(Code.data() + Imm1, &First, 4);
    memcpy(Code.data() + Imm2, &Second, 4);
    Functions.push_back(reinterpret_cast<Select>(Pool.Add(Code)));
  }
  const auto CountWrong = [&](uint32_t Begin, uint32_t End) {
    uint32_t Wrong {};
    for (int Round = 0; Round < 50; ++Round) {
      for (uint32_t i = Begin; i < End; ++i) {
        const uint32_t Arg = Round % 3 != 1;
        Wrong += Functions[i](Arg) != i * 2 + (Arg ? 1000 : 1001);
      }
    }
    return Wrong;
  };
  CHECK(CountWrong(0, NumFunctions) == 0);

  // The child counts from the start, and has the parent's code of both steps.
  const auto Child = fork();
  if (Child == 0) {
    _exit(CountWrong(0, NumFunctions + NumForChild) == 0 ? 0 : 1);
  }
  REQUIRE(Child > 0);
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);
  CHECK(CountWrong(NumFunctions, NumFunctions + NumForChild) == 0);
}

TEST_CASE("Children of a server that has run their code a few times") {
  // Too few for the second step, by default. So each child has to do that itself. A function has three blocks, so all of them together stay
  // below the limit of new code that a process counts.
  constexpr uint32_t NumFunctions = 1900, NumChildren = 8;
  CodePool Pool;
  std::vector<Select> Functions;
  for (uint32_t i = 0; i < NumFunctions; ++i) {
    auto Code = SelectCode;
    const uint32_t First = i * 2 + 1000, Second = i * 2 + 1001;
    memcpy(Code.data() + Imm1, &First, 4);
    memcpy(Code.data() + Imm2, &Second, 4);
    Functions.push_back(reinterpret_cast<Select>(Pool.Add(Code)));
  }
  const auto CountWrong = [&](int Rounds) {
    uint32_t Wrong {};
    for (int Round = 0; Round < Rounds; ++Round) {
      for (uint32_t i = 0; i < NumFunctions; ++i) {
        const uint32_t Arg = Round % 3 != 1;
        Wrong += Functions[i](Arg) != i * 2 + (Arg ? 1000 : 1001);
      }
    }
    return Wrong;
  };
  // The other tests may have reached that limit in this process. So the server is a new one, which counts from the start.
  const auto Server = fork();
  if (Server == 0) {
    bool Failed = CountWrong(10) != 0;
    for (uint32_t i = 0; i < NumChildren; ++i) {
      const auto Child = fork();
      if (Child == 0) {
        _exit(CountWrong(1000) == 0 ? 0 : 1);
      }
      int Status {};
      Failed |= Child < 0 || waitpid(Child, &Status, 0) != Child || Status != 0;
    }
    Failed |= CountWrong(10) != 0;
    _exit(Failed ? 1 : 0);
  }
  REQUIRE(Server > 0);
  int Status {};
  REQUIRE(waitpid(Server, &Status, 0) == Server);
  CHECK(Status == 0);
}

TEST_CASE("Threads that reach new code at the same time") {
  constexpr int NumThreads = 8, NumFunctions = 200;
  CodePool Pool;
  std::vector<Select> Functions;
  for (uint32_t i = 0; i < NumFunctions; ++i) {
    auto Code = SelectCode;
    const uint32_t First = i * 2 + 1000, Second = i * 2 + 1001;
    memcpy(Code.data() + Imm1, &First, 4);
    memcpy(Code.data() + Imm2, &Second, 4);
    Functions.push_back(reinterpret_cast<Select>(Pool.Add(Code)));
  }
  std::atomic<int> Arrived[NumFunctions] {};
  std::atomic<uint32_t> Wrong {};
  std::vector<std::thread> Threads;
  for (int Thread = 0; Thread < NumThreads; ++Thread) {
    Threads.emplace_back([&, Thread] {
      for (uint32_t i = 0; i < NumFunctions; ++i) {
        ++Arrived[i];
        while (Arrived[i].load(std::memory_order_relaxed) < NumThreads) {
          std::this_thread::yield();
        }
        for (int Run = 0; Run < 100; ++Run) {
          const uint32_t Arg = (Run + Thread) % 7 != 0;
          Wrong += Functions[i](Arg) != i * 2 + (Arg ? 1000 : 1001);
        }
      }
    });
  }
  for (auto& Thread : Threads) {
    Thread.join();
  }
  CHECK(Wrong == 0);
}

TEST_CASE("Returns into code that was translated again meanwhile") {
  for (uint64_t Depth : {1, 2, 3, 5, 29, 30, 31, 32, 100, 5000, 7, 5000}) {
    REQUIRE(Recurse(Depth) == Depth * (Depth + 1) / 2);
  }
  volatile int Jumps = 0;
  std::jmp_buf Buffer;
  setjmp(Buffer);
  REQUIRE(Recurse(200) == 20100);
  Jumps = Jumps + 1;
  if (Jumps < 200) {
    longjmp(Buffer, 1);
  }
  CHECK(Jumps == 200);
}
