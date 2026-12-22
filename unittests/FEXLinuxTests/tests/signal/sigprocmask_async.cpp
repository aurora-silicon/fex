// sigprocmask while signals keep arriving whose handler edits the mask that it returns to: neither change may get lost, and what
// sigprocmask reports must be what the kernel does.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csignal>
#include <ctime>
#include <poll.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <thread>
#include <ucontext.h>
#include <unistd.h>

static volatile sig_atomic_t Alarms, Usr1, Usr2;
static volatile sig_atomic_t BlockUsr2;

static void AlarmHandler(int, siginfo_t*, void* Context) {
  // Switch SIGUSR2 between blocked and unblocked in the interrupted mask.
  auto Mask = &static_cast<ucontext_t*>(Context)->uc_sigmask;
  BlockUsr2 = !BlockUsr2;
  if (BlockUsr2) {
    sigaddset(Mask, SIGUSR2);
  } else {
    sigdelset(Mask, SIGUSR2);
  }
  Alarms = Alarms + 1;
}

static void CountHandler(int Signal) {
  if (Signal == SIGUSR1) {
    Usr1 = Usr1 + 1;
  } else {
    Usr2 = Usr2 + 1;
  }
}

static sigset_t SetOf(int Signal) {
  sigset_t Set;
  sigemptyset(&Set);
  sigaddset(&Set, Signal);
  return Set;
}

TEST_CASE("sigprocmask: changes under asynchronous mask edits") {
  struct sigaction Act {};
  Act.sa_handler = CountHandler;
  // An alarm in these handlers would edit the mask of the handler, which is gone once it returns.
  sigaddset(&Act.sa_mask, SIGALRM);
  sigaction(SIGUSR1, &Act, nullptr);
  sigaction(SIGUSR2, &Act, nullptr);
  Act = {};
  Act.sa_sigaction = AlarmHandler;
  Act.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGALRM, &Act, nullptr);

  const auto Usr1Set = SetOf(SIGUSR1);
  const auto Usr2Set = SetOf(SIGUSR2);
  const auto AlarmSet = SetOf(SIGALRM);

  const struct itimerval Interval {{0, 50}, {0, 50}};
  REQUIRE(setitimer(ITIMER_REAL, &Interval, nullptr) == 0);

  int Wrong = 0;
  for (int i = 0; i < 100000 && Alarms < 2000; ++i) {
    // SIGUSR1 is only ever changed here.
    sigset_t Old;
    sigprocmask(SIG_BLOCK, &Usr1Set, &Old);
    Wrong += sigismember(&Old, SIGUSR1) != 0;
    const int Before = Usr1;
    raise(SIGUSR1);
    Wrong += Usr1 != Before;
    sigprocmask(SIG_UNBLOCK, &Usr1Set, &Old);
    Wrong += sigismember(&Old, SIGUSR1) != 1;
    Wrong += Usr1 != Before + 1;

    // SIGUSR2 is only ever changed by the SIGALRM handler. Without more alarms its state has to be that of the last one.
    sigprocmask(SIG_BLOCK, &AlarmSet, nullptr);
    sigprocmask(SIG_BLOCK, nullptr, &Old);
    Wrong += sigismember(&Old, SIGUSR2) != BlockUsr2;
    const int Before2 = Usr2;
    raise(SIGUSR2);
    Wrong += Usr2 != Before2 + (BlockUsr2 ? 0 : 1);
    if (BlockUsr2) {
      // Take the pending signal so that it doesn't arrive later.
      Wrong += sigwaitinfo(&Usr2Set, nullptr) != SIGUSR2;
    }
    sigprocmask(SIG_UNBLOCK, &AlarmSet, nullptr);
  }

  const struct itimerval Stop {};
  setitimer(ITIMER_REAL, &Stop, nullptr);
  CHECK(Alarms > 0);
  CHECK(Wrong == 0);
}

// Another thread sends SIGUSR1 while this one blocks it. If the handler didn't run before that, the signal has to be pending, where
// the calls that wait for signals see it.
static int LostSignals(bool Poll) {
  struct sigaction Act {};
  Act.sa_handler = CountHandler;
  sigaction(SIGUSR1, &Act, nullptr);

  constexpr int Rounds = 3000;
  const auto Usr1Set = SetOf(SIGUSR1);
  sigset_t Empty;
  sigemptyset(&Empty);
  const auto TID = ::syscall(SYS_gettid);
  std::atomic<int> Go {}, Sent {};
  std::thread Sender([&] {
    uint32_t Random = 1;
    for (int i = 1; i <= Rounds; ++i) {
      while (Go.load() != i) {}
      Random = Random * 1103515245 + 12345;
      for (volatile uint32_t n = (Random >> 16) % 600; n; n = n - 1) {}
      ::syscall(SYS_tgkill, ::getpid(), TID, SIGUSR1);
      Sent = i;
    }
  });

  int Lost = 0;
  for (int i = 1; i <= Rounds; ++i) {
    Usr1 = 0;
    Go = i;
    sigprocmask(SIG_BLOCK, &Usr1Set, nullptr);
    while (Sent.load() != i) {}
    if (!Usr1) {
      const struct timespec Timeout {0, 20'000'000};
      Lost += Poll ? ppoll(nullptr, 0, &Timeout, &Empty) != -1 : sigtimedwait(&Usr1Set, nullptr, &Timeout) != SIGUSR1;
    }
    sigprocmask(SIG_UNBLOCK, &Usr1Set, nullptr);
  }
  Sender.join();
  return Lost;
}

TEST_CASE("sigprocmask: a signal that arrives while it gets blocked wakes sigtimedwait") {
  CHECK(LostSignals(false) == 0);
}

TEST_CASE("sigprocmask: a signal that arrives while it gets blocked wakes ppoll") {
  CHECK(LostSignals(true) == 0);
}
