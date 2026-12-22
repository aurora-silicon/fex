// A handler that changes RIP makes FEX leave a block in the middle. The block's spill slots must not stay on the host stack.

#include <catch2/catch_test_macros.hpp>

#include <csignal>
#include <cstdint>
#include <ucontext.h>

extern "C" void FaultingLoop(uint64_t Iterations);
extern "C" const char AfterFault[];

// The upper halves of the YMM registers need 64 bytes of spill slots. 150,000 times that is more than a stack of 8 MiB.
asm(R"(
.intel_syntax noprefix
.text
.p2align 4
.globl FaultingLoop
FaultingLoop:
  xor edx, edx
2:
.irp n, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  vpaddq ymm\n, ymm\n, ymm\n
.endr
  mov eax, [rdx]
.globl AfterFault
AfterFault:
.irp n, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
  vpxor ymm\n, ymm0, ymm\n
.endr
  dec rdi
  jnz 2b
  vzeroupper
  ret
)");

static volatile uint64_t Faults;

static void Handler(int, siginfo_t*, void* Context) {
  Faults = Faults + 1;
  static_cast<ucontext_t*>(Context)->uc_mcontext.gregs[REG_RIP] = reinterpret_cast<greg_t>(AfterFault);
}

TEST_CASE("Signals: handler leaves a block with spill slots") {
  if (!__builtin_cpu_supports("avx2")) {
    SKIP("Needs AVX2");
  }

  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &Action, nullptr);

  constexpr uint64_t Iterations = 150'000;
  FaultingLoop(Iterations);
  CHECK(Faults == Iterations);
}
