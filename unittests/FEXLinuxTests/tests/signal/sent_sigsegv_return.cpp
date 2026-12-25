// SIGSEGV and SIGBUS that another thread sends while this one gets other signals and returns from their handlers. FEX needs both itself.
//
// All handlers use the same stack. When a handler returns, FEX puts the state of the interrupted code back and then reads the rest of the
// signal frame. If the next signal arrives in between, its frame must not go to where the first one still is.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
std::atomic<int> Handled[NSIG];
std::atomic<int> WrongInfo;
std::atomic<bool> Stop;

void OnSignal(int Signal) {
  ++Handled[Signal];
}

void OnSignalInfo(int Signal, siginfo_t* Info, void*) {
  ++Handled[Signal];
  if (Info->si_signo != Signal || Info->si_code != SI_TKILL || Info->si_pid != getpid()) {
    ++WrongInfo;
  }
}

void SetHandler(int Signal, int InfoFlag) {
  struct sigaction Action {};
  Action.sa_flags = InfoFlag;
  if (InfoFlag) {
    Action.sa_sigaction = OnSignalInfo;
  } else {
    Action.sa_handler = OnSignal;
  }
  sigaction(Signal, &Action, nullptr);
}

// Also stops after two seconds, because sending all signals can take long on a busy machine.
void* SendUntilStopped(void* Thread) {
  const auto End = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  do {
    pthread_kill(*static_cast<pthread_t*>(Thread), SIGSEGV);
    pthread_kill(*static_cast<pthread_t*>(Thread), SIGBUS);
    usleep(50);
  } while (!Stop && std::chrono::steady_clock::now() < End);
  Stop = true;
  return nullptr;
}

bool IsBlocked(int Signal) {
  sigset_t Set;
  sigprocmask(SIG_BLOCK, nullptr, &Set);
  return sigismember(&Set, Signal) == 1;
}

struct alignas(16) Vectors {
  uint32_t Values[8][4];
};

// Sends SIGUSR1 to this thread. It arrives with these values in XMM0 to XMM7. Returns the values after the handler has returned.
Vectors Send(const Vectors& Before) {
  Vectors After {};
  long Result = SYS_tgkill;
  __asm volatile(R"(
    movaps xmm0, xmmword ptr [%[Before]]
    movaps xmm1, xmmword ptr [%[Before] + 16]
    movaps xmm2, xmmword ptr [%[Before] + 32]
    movaps xmm3, xmmword ptr [%[Before] + 48]
    movaps xmm4, xmmword ptr [%[Before] + 64]
    movaps xmm5, xmmword ptr [%[Before] + 80]
    movaps xmm6, xmmword ptr [%[Before] + 96]
    movaps xmm7, xmmword ptr [%[Before] + 112]
)"
#ifdef __x86_64__
                 "syscall"
#else
                 "int 0x80"
#endif
                 R"(
    movaps xmmword ptr [%[After]], xmm0
    movaps xmmword ptr [%[After] + 16], xmm1
    movaps xmmword ptr [%[After] + 32], xmm2
    movaps xmmword ptr [%[After] + 48], xmm3
    movaps xmmword ptr [%[After] + 64], xmm4
    movaps xmmword ptr [%[After] + 80], xmm5
    movaps xmmword ptr [%[After] + 96], xmm6
    movaps xmmword ptr [%[After] + 112], xmm7
  )"
                 : "+a"(Result)
#ifdef __x86_64__
                 : "D"(getpid()), "S"(::syscall(SYS_gettid)), "d"(SIGUSR1), [Before] "r"(&Before), [After] "r"(&After)
                 : "rcx", "r11",
#else
                 : "b"(getpid()), "c"(::syscall(SYS_gettid)), "d"(SIGUSR1), [Before] "S"(&Before), [After] "D"(&After)
                 :
#endif
                   "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7");
  return After;
}

struct Counter {
  alignas(64) uint8_t Line[64];
  uint32_t Count;
};

void* AddUntilStopped(void* Arg) {
  auto* Counter = static_cast<struct Counter*>(Arg);
  do {
    __asm volatile("lock add dword ptr [%[Value]], 1" ::[Value] "r"(&Counter->Line[14]) : "memory", "cc");
    ++Counter->Count;
  } while (!Stop && Handled[SIGSEGV] < 3000);
  Stop = true;
  return nullptr;
}
} // namespace

TEST_CASE("Signals: SIGSEGV and SIGBUS from another thread while a handler returns") {
  // Ends the test if there is a fault. The handler would be called for it again and again.
  alarm(20);

  // 32-bit programs get another kind of frame without SA_SIGINFO
  for (int InfoFlag : {0, SA_SIGINFO}) {
    CAPTURE(InfoFlag);
    Stop = false;
    WrongInfo = 0;
    for (int Signal : {SIGUSR1, SIGSEGV, SIGBUS}) {
      Handled[Signal] = 0;
      SetHandler(Signal, InfoFlag);
    }

    pthread_t Self = pthread_self();
    pthread_t Sender {};
    REQUIRE(pthread_create(&Sender, nullptr, SendUntilStopped, &Self) == 0);

    int Sent = 0;
    bool Blocked = false;
    bool SameVectors = true;
    do {
      ++Sent;
      Vectors Before;
      for (uint32_t i = 0; i < 32; ++i) {
        Before.Values[i / 4][i % 4] = Sent * 32 + i;
      }
      const Vectors After = Send(Before);
      SameVectors = memcmp(&Before, &After, sizeof(Before)) == 0;
      Blocked = IsBlocked(SIGUSR1);
    } while (!Stop && Handled[SIGSEGV] < 3000 && Handled[SIGUSR1] == Sent && !Blocked && SameVectors);
    Stop = true;
    pthread_join(Sender, nullptr);

    CHECK(Handled[SIGSEGV] > 0);
    CHECK(Handled[SIGBUS] > 0);
    CHECK(Handled[SIGUSR1] == Sent);
    CHECK(WrongInfo == 0);
    CHECK_FALSE(Blocked);
    CHECK_FALSE(IsBlocked(SIGSEGV));
    CHECK_FALSE(IsBlocked(SIGBUS));
    CHECK(SameVectors);
  }
}

// ARM64 has no atomic operation that crosses a 16-byte boundary. The host raises SIGBUS for it, and FEX does the operation in the handler.
TEST_CASE("Signals: SIGSEGV and SIGBUS from another thread during unaligned atomic operations") {
  alarm(20);

  Stop = false;
  WrongInfo = 0;
  for (int Signal : {SIGSEGV, SIGBUS}) {
    Handled[Signal] = 0;
    SetHandler(Signal, SA_SIGINFO);
  }

  // Not in the main thread, as that is special for some system calls about signals.
  Counter Counter {};
  pthread_t Receiver {};
  pthread_t Sender {};
  REQUIRE(pthread_create(&Receiver, nullptr, AddUntilStopped, &Counter) == 0);
  REQUIRE(pthread_create(&Sender, nullptr, SendUntilStopped, &Receiver) == 0);
  pthread_join(Sender, nullptr);
  pthread_join(Receiver, nullptr);

  uint32_t Value {};
  memcpy(&Value, &Counter.Line[14], sizeof(Value));
  CHECK(Value == Counter.Count);
  CHECK(Handled[SIGSEGV] > 0);
  CHECK(Handled[SIGBUS] > 0);
  CHECK(WrongInfo == 0);
}
