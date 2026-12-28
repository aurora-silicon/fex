// FEX stores the interrupted state on the host's stack for each guest signal. The stack of the main thread has to grow for that. This must
// also work if the store of the state is the first thing that needs the new part: SIGSEGV can be blocked then, so a fault there would end
// the process.
//
// Nothing in the loops makes FEX translate code or run a system call, as that would use the stack before the signal does.
//
// FEX makes as much of the stack usable at the start as the limit says, or 64 MB if there is none. The state takes a bit more than 2 KB.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <sys/mman.h>
#include <sys/resource.h>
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

// Returns how many states need at least a quarter more than what is usable at the start, or 0 if the test isn't possible.
static int GetSignalCount() {
  static constexpr rlim_t MaxUsable = 64 * 1024 * 1024;
  static const int Count = [] {
    struct rlimit Limit {};
    if (getrlimit(RLIMIT_STACK, &Limit) != 0) {
      return 0;
    }
    if (Limit.rlim_cur != RLIM_INFINITY && Limit.rlim_cur > MaxUsable) {
      // Would need too much memory
      return 0;
    }
    const rlim_t Usable = std::min(Limit.rlim_cur, MaxUsable);

    // On systems with less than 48 bits of address space, FEX doesn't handle the stack itself. The kernel goes by this limit then, and
    // leaves at least 128 MB free below the start of the stack.
    if (Limit.rlim_cur != RLIM_INFINITY) {
      Limit.rlim_cur = 2 * MaxUsable;
      if (setrlimit(RLIMIT_STACK, &Limit) != 0) {
        return 0;
      }
    }
    return static_cast<int>(Usable / 2048 / 4 * 5);
  }();
  return Count;
}

static sigjmp_buf FaultReturn;

static void JumpHandler(int) {
  siglongjmp(FaultReturn, 1);
}

TEST_CASE("signal stack: handlers that leave with siglongjmp") {
  const int Count = GetSignalCount();
  if (Count == 0) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }

  struct sigaction Action {}, OldAction {};
  Action.sa_handler = JumpHandler;
  // The signal isn't blocked in the handler, so nobody has to change the mask
  Action.sa_flags = SA_NODEFER;
  REQUIRE(sigaction(SIGSEGV, &Action, &OldAction) == 0);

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

static volatile int MaxDepth;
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
  MaxDepth = GetSignalCount();
  if (MaxDepth == 0) {
    SKIP("The limit for the stack is too high, or it can't be raised");
  }
  Depth = 0;
  Returned = 0;

  // The guest's stack needs up to 4 KB for each handler
  stack_t Stack {}, OldStack {};
  Stack.ss_size = static_cast<size_t>(MaxDepth) * 4096 + 64 * 1024;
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
