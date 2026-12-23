// FEX stores the interrupted state on the host's stack for each guest signal. The stack of the main thread has to grow for that. This must
// also work if the store of the state is the first thing that needs the new part: SIGSEGV can be blocked then, so a fault there would end
// the process.
//
// Nothing in the loops makes FEX translate code or run a system call, as that would use the stack before the signal does.

#include <catch2/catch_test_macros.hpp>

#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <sys/mman.h>
#include <ucontext.h>

#ifdef __x86_64__
constexpr int InstructionPointer = REG_RIP;
#else
constexpr int InstructionPointer = REG_EIP;
#endif

static void Fault() {
  uintptr_t Address = 0;
  // mov eax, [rax] or mov eax, [eax]
  __asm volatile(".byte 0x8b, 0x00" : "+a"(Address) : : "memory");
}

static sigjmp_buf FaultReturn;

static void JumpHandler(int) {
  siglongjmp(FaultReturn, 1);
}

TEST_CASE("signal stack: handlers that leave with siglongjmp") {
  struct sigaction Action {}, OldAction {};
  Action.sa_handler = JumpHandler;
  // The signal isn't blocked in the handler, so nobody has to change the mask
  Action.sa_flags = SA_NODEFER;
  REQUIRE(sigaction(SIGSEGV, &Action, &OldAction) == 0);

  // About 2 KB each. The stack begins with 64 MB if it has no limit, usually with 8 MB.
  constexpr int Count = 40000;
  static volatile int Faults;
  Faults = 0;
  while (Faults < Count) {
    if (sigsetjmp(FaultReturn, 0) == 0) {
      Fault();
      break;
    }
    Faults = Faults + 1;
  }

  CHECK(Faults == Count);
  REQUIRE(sigaction(SIGSEGV, &OldAction, nullptr) == 0);
}

// More than 8 MB for FEX
constexpr int MaxDepth = 6000;
static volatile int Depth;
static volatile int Returned;

static void NestedHandler(int, siginfo_t*, void* Context) {
  Depth = Depth + 1;
  if (Depth < MaxDepth) {
    Fault();
  }
  Returned = Returned + 1;

  // Go on after the instruction that faulted
  static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[InstructionPointer] += 2;
}

TEST_CASE("signal stack: many handlers at the same time") {
  // The guest's stack needs a few KB for each handler
  stack_t Stack {}, OldStack {};
  Stack.ss_size = 128 * 1024 * 1024;
  Stack.ss_sp = mmap(nullptr, Stack.ss_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  REQUIRE(Stack.ss_sp != MAP_FAILED);
  REQUIRE(sigaltstack(&Stack, &OldStack) == 0);

  struct sigaction Action {}, OldAction {};
  Action.sa_sigaction = NestedHandler;
  Action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
  REQUIRE(sigaction(SIGSEGV, &Action, &OldAction) == 0);

  Fault();

  REQUIRE(sigaction(SIGSEGV, &OldAction, nullptr) == 0);
  REQUIRE(sigaltstack(&OldStack, nullptr) == 0);
  CHECK(Depth == MaxDepth);
  CHECK(Returned == MaxDepth);
  munmap(Stack.ss_sp, Stack.ss_size);
}
