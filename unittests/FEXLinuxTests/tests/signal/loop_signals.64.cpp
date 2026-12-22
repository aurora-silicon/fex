// A signal must interrupt every loop, whatever its shape and however it is entered. Each loop below runs until a signal handler sets
// a flag, so one that is never interrupted hangs the test. The handler only accepts an address inside the loop.

#include <catch2/catch_test_macros.hpp>

#include <csignal>
#include <cstdint>
#include <sys/time.h>
#include <ucontext.h>

// void Loop(volatile int* Flag, uint64_t* Counters): RDI = Flag, RSI = Counters.
#define LOOP(Name, ...)                                         \
  extern "C" void Name(volatile int* Flag, uint64_t* Counters); \
  extern "C" const char Name##_end[];                           \
  asm(".text\n.p2align 4\n.globl " #Name "\n" #Name ":\n" __VA_ARGS__ "\n.globl " #Name "_end\n" #Name "_end:\n");

LOOP(SelfLoop, R"(
1:
  cmpl $0, (%rdi)
  je 1b
  ret
)")

// The path that isn't taken often is out of line, and jumps back into the middle of the loop.
LOOP(OutOfLinePath, R"(
  xor %ecx, %ecx
1:
  inc %ecx
  test $7, %ecx
  je 3f
2:
  cmpl $0, (%rdi)
  je 1b
  ret
3:
  incq (%rsi)
  jmp 2b
)")

// Entered at both blocks, so neither is a loop header.
LOOP(TwoEntries, R"(
  xor %ecx, %ecx
  cmpq $0, (%rsi)
  je 2f
1:
  inc %ecx
  cmpl $0, (%rdi)
  jne 3f
2:
  dec %ecx
  cmpl $0, (%rdi)
  je 1b
3:
  ret
)")

LOOP(NestedLoops, R"(
1:
  mov $3, %ecx
2:
  mov $2, %edx
3:
  dec %edx
  jne 3b
  dec %ecx
  jne 2b
  cmpl $0, (%rdi)
  je 1b
  ret
)")

// The loop goes through a return, and nothing jumps back to the block after the call.
LOOP(LoopWithCall, R"(
1:
  call 2f
  cmpl $0, (%rdi)
  je 1b
  ret
2:
  incq (%rsi)
  ret
)")

// The block after the call is the loop header as well.
LOOP(LoopAtCallReturn, R"(
  call 2f
1:
  incq (%rsi)
  cmpl $0, (%rdi)
  je 1b
2:
  ret
)")

// The call happens once. After that the block after it is entered by returns that don't belong to a call...
LOOP(ReturnsWithoutCall, R"(
  call 2f
1:
  cmpl $0, (%rdi)
  jne 2f
  lea 1b(%rip), %rax
  push %rax
2:
  ret
)")

// ...and by jumps from another function.
LOOP(JumpsToCallReturn, R"(
  lea 1f(%rip), %r10
  call 2f
1:
  cmpl $0, (%rdi)
  jne 2f
  lea 3f(%rip), %rax
  jmp *%rax
2:
  ret
  .p2align 6
3:
  incq (%rsi)
  jmp *%r10
)")

// Calls and returns only, with several calls between two passes of the loop.
LOOP(Recursion, R"(
1:
  mov $5, %ecx
  call 2f
  cmpl $0, (%rdi)
  je 1b
  ret
2:
  dec %ecx
  je 3f
  push %rcx
  call 2b
  pop %rcx
  call 2b
3:
  ret
)")

// A loop inside an instruction isn't interrupted, but the loop around it is.
LOOP(RepeatedString, R"(
  mov %rdi, %rdx
1:
  lea 8(%rsi), %rdi
  mov $16, %ecx
  xor %eax, %eax
  cld
  rep stosb
  cmpl $0, (%rdx)
  je 1b
  ret
)")

LOOP(JumpTable, R"(
  xor %ecx, %ecx
  lea 5f(%rip), %r10
1:
  inc %ecx
  mov %ecx, %eax
  and $3, %eax
  cmp $3, %eax
  ja 4f
  movslq (%r10, %rax, 4), %rax
  add %r10, %rax
  jmp *%rax
2:
  incq (%rsi)
  jmp 1b
3:
  cmpl $0, (%rdi)
  je 1b
4:
  ret
  .p2align 2
5:
  .long 2b - 5b, 3b - 5b, 1b - 5b, 3b - 5b
)")

static volatile int Flag;
static volatile int Outside;
static volatile uintptr_t LoopBegin, LoopEnd;
static uint64_t Counters[8];

static void Handler(int, siginfo_t*, void* Context) {
  const auto& Regs = static_cast<ucontext_t*>(Context)->uc_mcontext.gregs;
  const uintptr_t Rip = Regs[REG_RIP];
  if (Rip < LoopBegin || Rip >= LoopEnd) {
    // Didn't reach the loop yet. The timer runs again.
    Outside = Outside + 1;
    return;
  }
  Flag = 1;
}

static bool IsInterrupted(void (*Loop)(volatile int*, uint64_t*), const char* End) {
  LoopBegin = reinterpret_cast<uintptr_t>(Loop);
  LoopEnd = reinterpret_cast<uintptr_t>(End);

  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO;
  sigaction(SIGALRM, &Action, nullptr);

  // More than once, so that the loops are also interrupted once all of their parts are linked to each other.
  for (int i = 0; i < 5; ++i) {
    Flag = 0;
    Counters[0] = i & 1;
    itimerval Timer {.it_interval = {0, 3000}, .it_value = {0, 3000}};
    setitimer(ITIMER_REAL, &Timer, nullptr);
    Loop(&Flag, Counters);
    Timer = {};
    setitimer(ITIMER_REAL, &Timer, nullptr);
  }
  return Flag == 1;
}

#define CHECK_LOOP(Name)                    \
  TEST_CASE("Signals: " #Name) {            \
    CHECK(IsInterrupted(Name, Name##_end)); \
  }

CHECK_LOOP(SelfLoop)
CHECK_LOOP(OutOfLinePath)
CHECK_LOOP(TwoEntries)
CHECK_LOOP(NestedLoops)
CHECK_LOOP(LoopWithCall)
CHECK_LOOP(LoopAtCallReturn)
CHECK_LOOP(ReturnsWithoutCall)
CHECK_LOOP(JumpsToCallReturn)
CHECK_LOOP(Recursion)
CHECK_LOOP(RepeatedString)
CHECK_LOOP(JumpTable)
