#include <catch2/catch_test_macros.hpp>
#include <unistd.h>
#include <signal.h>
#include <sys/syscall.h>
#include <stdio.h>

constexpr uint64_t ExpectedOrder[64] = {
  0,  1,  2,  3,  4,  5,  6,  7,  0,  8,  9,  10, 11, 12, 13, 14, 15, 16, 0,  17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
  30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
};

uint64_t Count {};
uint64_t Order[64] = {};

#ifndef __x86_64__
[[gnu::regparm(3)]]
#endif
static void handler(int signal, siginfo_t* siginfo, void* context) {
  REQUIRE((signal > 0 && signal < 65));
  if (signal < 1 || signal > 64) {
    return;
  }
  Order[signal - 1] = Count;
  ++Count;
}

#ifdef __x86_64__
__attribute__((naked)) void asm_handler(int signal, siginfo_t* siginfo, void* context) {
  __asm volatile(R"(
  call %[Handler];
  ret;
  )" ::[Handler] "r"(handler)
                 : "memory");
}

__attribute__((naked)) void restorer() {
  __asm volatile(R"(
  mov eax, %[sigreturn];
  syscall;
  )" ::[sigreturn] "i"(SYS_rt_sigreturn)
                 : "memory");
}
#else
__attribute__((naked)) void asm_handler(int signal, siginfo_t* siginfo, void* context) {
  __asm volatile(R"(
  mov ebx, %[Handler];
  mov eax, [esp + 4];
  mov ecx, [esp + 8];
  mov edx, [esp + 12];
  call ebx;
  ret;
  )" ::[Handler] "r"(handler)
                 : "eax", "ecx", "edx", "memory");
}


__attribute__((naked)) void restorer() {
  __asm volatile(R"(
  mov eax, %[sigreturn];
  int 0x80;
  )" ::[sigreturn] "i"(SYS_rt_sigreturn)
                 : "memory");
}
#endif


struct __attribute__((packed)) GuestSAMask {
  uint64_t Val;
};

struct __attribute__((packed)) GuestSigAction {
  union {
    void (*handler)(int);
    void (*sigaction)(int, siginfo_t*, void*);
  } sigaction_handler;

  size_t sa_flags;
  void (*restorer)(void);
  GuestSAMask sa_mask;
};

TEST_CASE("signal order") {

#define SA_RESTORER 0x04000000
  struct GuestSigAction act {};
  act.sigaction_handler.sigaction = (decltype(act.sigaction_handler.sigaction))asm_handler;
  act.restorer = restorer;
  act.sa_flags = SA_SIGINFO | SA_RESTORER;
  for (size_t i = 1; i <= 64; ++i) {
    ::syscall(SYS_rt_sigaction, i, &act, nullptr, 8);
  }

  auto pid = ::getpid();
  auto tid = ::gettid();
  for (size_t i = 1; i <= 64; ++i) {
    if (i == SIGKILL || i == SIGSTOP) {
      continue;
    }
    tgkill(pid, tid, i);
  }

  for (size_t i = 1; i <= 64; ++i) {
    CHECK(Order[i - 1] == ExpectedOrder[i - 1]);
  }
}

// The handlers in the order in which they ran. The value of a realtime signal is added to its number.
static volatile int RunCount;
static int Runs[8];

static void RecordRun(int Signal, siginfo_t* Info, void*) {
  if (RunCount < 8) {
    Runs[RunCount] = Signal + (Signal == SIGRTMIN ? Info->si_value.sival_int : 0);
    RunCount = RunCount + 1;
  }
}

TEST_CASE("signal order: several signals that one call unblocks") {
  const int RT = SIGRTMIN;
  // Linux starts the handlers in the order of the signal numbers, and those of the same realtime signal as they were sent. If sa_mask is
  // empty, each one is interrupted by the next one before its first instruction. So the last one runs first, except that a signal blocks
  // itself.
  constexpr int Total = 5;
  const int WithMask[Total] = {SIGHUP, SIGUSR1, SIGUSR2, RT + 100, RT + 200};
  const int WithoutMask[Total] = {RT + 100, RT + 200, SIGUSR2, SIGUSR1, SIGHUP};

  for (const bool BlockAll : {false, true}) {
    CAPTURE(BlockAll);
    struct sigaction Action {};
    Action.sa_sigaction = RecordRun;
    Action.sa_flags = SA_SIGINFO;
    if (BlockAll) {
      sigfillset(&Action.sa_mask);
    } else {
      sigemptyset(&Action.sa_mask);
    }

    sigset_t Blocked, Old;
    sigemptyset(&Blocked);
    for (int Signal : {SIGHUP, SIGUSR1, SIGUSR2, RT}) {
      REQUIRE(sigaction(Signal, &Action, nullptr) == 0);
      sigaddset(&Blocked, Signal);
    }
    REQUIRE(sigprocmask(SIG_BLOCK, &Blocked, &Old) == 0);

    RunCount = 0;
    for (int Value : {100, 200}) {
      sigval Data {};
      Data.sival_int = Value;
      REQUIRE(sigqueue(getpid(), RT, Data) == 0);
    }
    for (int Signal : {SIGUSR2, SIGUSR1, SIGHUP}) {
      REQUIRE(raise(Signal) == 0);
    }
    CHECK(RunCount == 0);

    REQUIRE(sigprocmask(SIG_SETMASK, &Old, nullptr) == 0);
    REQUIRE(RunCount == Total);
    for (int i = 0; i < Total; ++i) {
      CAPTURE(i);
      CHECK(Runs[i] == (BlockAll ? WithMask[i] : WithoutMask[i]));
    }
  }
}
