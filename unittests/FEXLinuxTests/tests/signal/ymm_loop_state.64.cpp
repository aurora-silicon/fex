// The JIT can keep the upper halves of YMM registers in host registers while a loop runs. A signal handler has to see their
// current values in its signal frame, changes it makes to them there have to take effect, and using YMM registers in the handler
// must not disturb the interrupted loop.

#include "fpstate.h"

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

#pragma GCC diagnostic ignored "-Wattributes"

namespace {
constexpr size_t PageSize = 4096;

FEX::Unittests::xstate* XState(void* Context) {
  auto* State = reinterpret_cast<FEX::Unittests::xstate*>(static_cast<ucontext_t*>(Context)->uc_mcontext.fpregs);
  return State->fpstate.sw_reserved.magic1 == FEX::Unittests::fpx_sw_bytes::FP_XSTATE_MAGIC_1 ? State : nullptr;
}

struct YMM {
  uint64_t Value[4];
};
} // namespace

static sigjmp_buf Jump;
static bool HasHigh;
static YMM Fault0, Fault3;

static void FaultHandler(int, siginfo_t*, void* Context) {
  if (const auto* State = XState(Context)) {
    HasHigh = true;
    memcpy(&Fault0.Value[0], &State->fpstate._xmm[0], 16);
    memcpy(&Fault0.Value[2], &State->ymmh.ymmh_space[0], 16);
    memcpy(&Fault3.Value[0], &State->fpstate._xmm[3], 16);
    memcpy(&Fault3.Value[2], &State->ymmh.ymmh_space[3], 16);
  }
  siglongjmp(Jump, 1);
}

TEST_CASE("Signals: a fault in a loop has the loop's YMM state") {
  if (!__builtin_cpu_supports("avx2")) {
    SKIP("Needs AVX2");
  }

  // The loop runs in to the inaccessible page.
  auto* Memory = static_cast<uint8_t*>(mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Memory != MAP_FAILED);
  REQUIRE(mprotect(Memory + PageSize, PageSize, PROT_NONE) == 0);

  constexpr uint64_t Count = PageSize / sizeof(YMM);
  for (uint64_t i = 0; i < Count; ++i) {
    const YMM Value {{i, i * 3, i * 5, i * 7}};
    memcpy(Memory + i * sizeof(YMM), &Value, sizeof(Value));
  }

  struct sigaction act {}, old {};
  act.sa_sigaction = FaultHandler;
  act.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGSEGV, &act, &old) == 0);

  if (sigsetjmp(Jump, 1) == 0) {
    __asm volatile(R"(
      vpxor xmm0, xmm0, xmm0
      vpcmpeqd ymm3, ymm3, ymm3
    .LFaultLoop%=:
      vmovdqu ymm1, ymmword ptr [%[Memory]]
      vpaddq ymm0, ymm0, ymm1
      vpsubq ymm3, ymm3, ymm1
      add %[Memory], 32
      jmp .LFaultLoop%=
    )"
                   :
                   : [Memory] "r"(Memory)
                   : "memory", "cc", "xmm0", "xmm1", "xmm3");
  }

  REQUIRE(sigaction(SIGSEGV, &old, nullptr) == 0);
  munmap(Memory, PageSize * 2);

  REQUIRE(HasHigh);
  constexpr uint64_t Sum = Count * (Count - 1) / 2;
  constexpr uint64_t Factors[] = {1, 3, 5, 7};
  for (int i = 0; i < 4; ++i) {
    CHECK(Fault0.Value[i] == Sum * Factors[i]);
    CHECK(Fault3.Value[i] == ~0ULL - Sum * Factors[i]);
  }
}

static std::atomic<int> Interrupted;
static volatile int Spinning;
static volatile int EditFailed;

static void AsyncHandler(int, siginfo_t*, void* Context) {
  // The handler's own registers must not end up in the interrupted code.
  __asm volatile(R"(
    vpcmpeqd ymm0, ymm0, ymm0
    vpcmpeqd ymm1, ymm1, ymm1
    vpcmpeqd ymm2, ymm2, ymm2
    vpcmpeqd ymm3, ymm3, ymm3
    vpcmpeqd ymm4, ymm4, ymm4
  )" ::
                   : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4");

  Interrupted = Interrupted + 1;
  if (Spinning) {
    // Tell the loop to stop through the upper half of ymm1, and count in the one of ymm2.
    if (auto* State = XState(Context)) {
      uint64_t High[2] {0, 1};
      memcpy(&State->ymmh.ymmh_space[1], High, sizeof(High));
      memcpy(High, &State->ymmh.ymmh_space[2], sizeof(High));
      High[0] += 0x100;
      memcpy(&State->ymmh.ymmh_space[2], High, sizeof(High));
    } else {
      EditFailed = 1;
    }
  }
}

namespace {
struct Sender {
  std::atomic<bool> Done {};
  std::thread Thread;

  Sender() {
    const pid_t Tid = ::gettid();
    Thread = std::thread([this, Tid] {
      while (!Done) {
        tgkill(::getpid(), Tid, SIGUSR1);
        usleep(200);
      }
    });
  }

  ~Sender() {
    Done = true;
    Thread.join();
  }
};
} // namespace

TEST_CASE("Signals: YMM state in a loop survives signals") {
  if (!__builtin_cpu_supports("avx2")) {
    SKIP("Needs AVX2");
  }

  struct sigaction act {};
  act.sa_sigaction = AsyncHandler;
  act.sa_flags = SA_SIGINFO | SA_RESTART;
  REQUIRE(sigaction(SIGUSR1, &act, nullptr) == 0);

  const YMM Step {{1, 2, 3, 4}};
  bool Ok = true;
  // A loaded machine can starve the sender: keep going until enough signals arrived, within a bound.
  constexpr int MinSignals = 50;
  constexpr int MaxRounds = 5000;
  constexpr uint64_t Iterations = 200'000;

  Interrupted = 0;
  {
    Sender Send;
    for (int Round = 0; Round < MaxRounds && Interrupted < MinSignals && Ok; ++Round) {
      YMM Sum, Count;
      uint64_t Left = Iterations;
      __asm volatile(R"(
        vpxor xmm0, xmm0, xmm0
        vpxor xmm3, xmm3, xmm3
        vmovdqu ymm1, %[Step]
        vpcmpeqd ymm4, ymm4, ymm4
      .LSumLoop%=:
        vpaddq ymm0, ymm0, ymm1
        vpsubq ymm3, ymm3, ymm4
        dec %[Left]
        jnz .LSumLoop%=
        vmovdqu %[Sum], ymm0
        vmovdqu %[Count], ymm3
      )"
                     : [Left] "+r"(Left), [Sum] "=m"(Sum), [Count] "=m"(Count)
                     : [Step] "m"(Step)
                     : "cc", "xmm0", "xmm1", "xmm3", "xmm4");
      for (int i = 0; i < 4; ++i) {
        Ok &= Sum.Value[i] == Iterations * Step.Value[i] && Count.Value[i] == Iterations;
      }
    }
  }
  CHECK(Interrupted > 0);
  CHECK(Ok);
}

TEST_CASE("Signals: rt_sigreturn applies changes to YMM state in a loop") {
  if (!__builtin_cpu_supports("avx2")) {
    SKIP("Needs AVX2");
  }

  struct sigaction act {};
  act.sa_sigaction = AsyncHandler;
  act.sa_flags = SA_SIGINFO | SA_RESTART;
  REQUIRE(sigaction(SIGUSR1, &act, nullptr) == 0);

  Interrupted = 0;
  // Bounded, so that a change which never arrives fails the test instead of hanging it.
  uint64_t Left = 20'000'000'000;
  YMM Flag, Edited;
  const YMM Zero {};
  {
    Sender Send;
    __asm volatile(R"(
      vmovdqu ymm1, %[Zero]
      vmovdqu ymm2, %[Zero]
      vmovdqu ymm3, %[Zero]
      # With all upper halves zero, the signal frame wouldn't have them.
      vpcmpeqd ymm4, ymm4, ymm4
      mov dword ptr %[Spinning], 1
    .LEditLoop%=:
      vpaddq ymm1, ymm1, ymm3
      vpaddq ymm2, ymm2, ymm3
      dec %[Left]
      jz .LEditDone%=
      vptest ymm1, ymm1
      jz .LEditLoop%=
    .LEditDone%=:
      mov dword ptr %[Spinning], 0
      vmovdqu %[Flag], ymm1
      vmovdqu %[Edited], ymm2
    )"
                   : [Left] "+r"(Left), [Flag] "=m"(Flag), [Edited] "=m"(Edited), [Spinning] "+m"(Spinning)
                   : [Zero] "m"(Zero)
                   : "cc", "memory", "xmm1", "xmm2", "xmm3", "xmm4");
  }

  CHECK(!EditFailed);
  CHECK(Left != 0);
  CHECK(Flag.Value[0] == 0);
  CHECK(Flag.Value[1] == 0);
  CHECK(Flag.Value[2] == 0);
  CHECK(Flag.Value[3] == 1);
  CHECK(Edited.Value[0] == 0);
  CHECK(Edited.Value[1] == 0);
  // One for each signal until the loop noticed.
  CHECK(Edited.Value[2] >= 0x100);
  CHECK(Edited.Value[2] % 0x100 == 0);
  CHECK(Edited.Value[3] == 0);
}

static std::atomic<int> StripYmmSignalSeen;

static void StripYmmXStateHandler(int, siginfo_t*, void* Context) {
  // Clear FP_XSTATE_MAGIC_1 so rt_sigreturn restores only the legacy FXSAVE XMM state
  // (HasYmm == false) after RestoreThreadState has restored Context->GuestState.
  if (auto* State = XState(Context)) {
    State->fpstate.sw_reserved.magic1 = 0;
  }
  StripYmmSignalSeen.fetch_add(1, std::memory_order_relaxed);
}

__attribute__((noinline, naked, nocf_check)) static void DoVex128Xmm0() {
  __asm volatile(R"(
    vmovaps xmm0, xmm0
    ret
  )");
}

__attribute__((noinline, naked, nocf_check)) static void DoVZeroUpper() {
  __asm volatile(R"(
    vzeroupper
    ret
  )");
}

TEST_CASE("Signals: rt_sigreturn without YMM xstate keeps VEX.128 and vzeroupper zeroing intact") {
  if (!__builtin_cpu_supports("avx2")) {
    SKIP("Needs AVX2");
  }

  struct sigaction act {}, old {};
  act.sa_sigaction = StripYmmXStateHandler;
  act.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGUSR1, &act, &old) == 0);

  StripYmmSignalSeen = 0;
  const long Pid = ::getpid();
  const long Tid = ::gettid();
  YMM AfterVex128 {};
  YMM AfterVZeroUpper {};
  void (*volatile CallVex128)() = DoVex128Xmm0;
  void (*volatile CallVZeroUpper)() = DoVZeroUpper;

  __asm volatile(R"(
    vpcmpeqd ymm0, ymm0, ymm0
    vpcmpeqd ymm2, ymm2, ymm2
    mov rax, 234 # SYS_tgkill
    syscall
    # Separate blocks via indirect calls so RegCache cannot forward in-block zeros:
    # ClearAvxHigh must observe AvxHighDirtyMask dirty and zero State.avx_high in memory.
    call %[CallVex128]
    vmovdqu %[AfterVex128], ymm0
    call %[CallVZeroUpper]
    vmovdqu %[AfterVZeroUpper], ymm2
  )"
                 : [AfterVex128] "=m"(AfterVex128), [AfterVZeroUpper] "=m"(AfterVZeroUpper)
                 : "D"(Pid), "S"(Tid), "d"(static_cast<long>(SIGUSR1)), [CallVex128] "r"(CallVex128), [CallVZeroUpper] "r"(CallVZeroUpper)
                 : "rax", "rcx", "r11", "cc", "memory", "xmm0", "xmm2");

  REQUIRE(sigaction(SIGUSR1, &old, nullptr) == 0);

  CHECK(StripYmmSignalSeen.load() == 1);
  CHECK(AfterVex128.Value[2] == 0);
  CHECK(AfterVex128.Value[3] == 0);
  CHECK(AfterVZeroUpper.Value[2] == 0);
  CHECK(AfterVZeroUpper.Value[3] == 0);
}
