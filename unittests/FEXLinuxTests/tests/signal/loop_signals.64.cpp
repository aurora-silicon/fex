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
2:
  cmp dword ptr [rdi], 0
  je 2b
  ret
)")

// The path that isn't taken often is out of line, and jumps back into the middle of the loop.
LOOP(OutOfLinePath, R"(
  xor ecx, ecx
2:
  inc ecx
  test ecx, 7
  je 4f
3:
  cmp dword ptr [rdi], 0
  je 2b
  ret
4:
  inc qword ptr [rsi]
  jmp 3b
)")

// Entered at both blocks, so neither is a loop header.
LOOP(TwoEntries, R"(
  xor ecx, ecx
  cmp qword ptr [rsi], 0
  je 3f
2:
  inc ecx
  cmp dword ptr [rdi], 0
  jne 4f
3:
  dec ecx
  cmp dword ptr [rdi], 0
  je 2b
4:
  ret
)")

LOOP(NestedLoops, R"(
2:
  mov ecx, 3
3:
  mov edx, 2
4:
  dec edx
  jne 4b
  dec ecx
  jne 3b
  cmp dword ptr [rdi], 0
  je 2b
  ret
)")

// The loop goes through a return, and nothing jumps back to the block after the call.
LOOP(LoopWithCall, R"(
2:
  call 3f
  cmp dword ptr [rdi], 0
  je 2b
  ret
3:
  inc qword ptr [rsi]
  ret
)")

// The block after the call is the loop header as well.
LOOP(LoopAtCallReturn, R"(
  call 3f
2:
  inc qword ptr [rsi]
  cmp dword ptr [rdi], 0
  je 2b
3:
  ret
)")

// The call happens once. After that the block after it is entered by returns that don't belong to a call...
LOOP(ReturnsWithoutCall, R"(
  call 3f
2:
  cmp dword ptr [rdi], 0
  jne 3f
  lea rax, [rip + 2b]
  push rax
3:
  ret
)")

// ...and by jumps from another function.
LOOP(JumpsToCallReturn, R"(
  lea r10, [rip + 2f]
  call 3f
2:
  cmp dword ptr [rdi], 0
  jne 3f
  lea rax, [rip + 4f]
  jmp rax
3:
  ret
  .p2align 6
4:
  inc qword ptr [rsi]
  jmp r10
)")

// Calls and returns only, with several calls between two passes of the loop.
LOOP(Recursion, R"(
2:
  mov ecx, 5
  call 3f
  cmp dword ptr [rdi], 0
  je 2b
  ret
3:
  dec ecx
  je 4f
  push rcx
  call 3b
  pop rcx
  call 3b
4:
  ret
)")

// A loop inside an instruction isn't interrupted, but the loop around it is.
LOOP(RepeatedString, R"(
  mov rdx, rdi
2:
  lea rdi, [rsi + 8]
  mov ecx, 16
  xor eax, eax
  cld
  rep stosb
  cmp dword ptr [rdx], 0
  je 2b
  ret
)")

LOOP(JumpTable, R"(
  xor ecx, ecx
  lea r10, [rip + 6f]
2:
  inc ecx
  mov eax, ecx
  and eax, 3
  cmp eax, 3
  ja 5f
  movsxd rax, dword ptr [r10 + rax*4]
  add rax, r10
  jmp rax
3:
  inc qword ptr [rsi]
  jmp 2b
4:
  cmp dword ptr [rdi], 0
  je 2b
5:
  ret
  .p2align 2
6:
  .long 3b - 6b, 4b - 6b, 2b - 6b, 4b - 6b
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
