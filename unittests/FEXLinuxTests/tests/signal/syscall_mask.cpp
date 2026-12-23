#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/epoll.h>
#include <sys/select.h>
#include <sys/time.h>
#include <thread>
#include <ucontext.h>
#include <unistd.h>

// ppoll, pselect and epoll_pwait can allow a signal that is blocked otherwise. Its handler has to run before they return.

static volatile int Calls;
static uint64_t MaskInFrame;
static sigset_t MaskInHandler;

static void Handler(int, siginfo_t*, void* Context) {
  Calls = Calls + 1;
  // The kernel only has 64 bits
  memcpy(&MaskInFrame, &static_cast<ucontext_t*>(Context)->uc_sigmask, sizeof(MaskInFrame));
  sigprocmask(SIG_SETMASK, nullptr, &MaskInHandler);
}

template<typename F>
static void Check(F&& Wait) {
  struct sigaction Action {};
  Action.sa_sigaction = Handler;
  Action.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);
  REQUIRE(sigaction(SIGALRM, &Action, nullptr) == 0);

  // The mask of the call allows the two signals, and it blocks one that the thread doesn't block.
  sigset_t Blocked, Empty, Mask, Now;
  sigemptyset(&Empty);
  sigemptyset(&Mask);
  sigaddset(&Mask, SIGWINCH);

  // A signal that is there already, one that arrives during the call, and one that the thread hasn't blocked either.
  struct Case {
    int Signal;
    bool BlockedByThread;
  };
  for (const auto& C : {Case {SIGUSR1, true}, Case {SIGALRM, true}, Case {SIGALRM, false}}) {
    const int Signal = C.Signal;
    const bool BlockedByThread = C.BlockedByThread;
    CAPTURE(Signal, BlockedByThread);
    sigemptyset(&Blocked);
    sigaddset(&Blocked, SIGUSR1);
    if (BlockedByThread) {
      sigaddset(&Blocked, SIGALRM);
    }
    REQUIRE(sigprocmask(SIG_SETMASK, &Blocked, nullptr) == 0);

    Calls = 0;
    MaskInFrame = 0;
    sigemptyset(&MaskInHandler);
    if (Signal == SIGUSR1) {
      raise(Signal);
      CHECK(Calls == 0);
    } else {
      itimerval Timer {};
      Timer.it_value.tv_usec = 50'000;
      REQUIRE(setitimer(ITIMER_REAL, &Timer, nullptr) == 0);
    }

    const timespec Timeout {.tv_sec = 10, .tv_nsec = 0};
    errno = 0;
    CHECK(Wait(&Timeout, &Mask) == -1);
    CHECK(errno == EINTR);
    CHECK(Calls == 1);

    // The handler still has the mask of the call, and its own signal.
    CHECK(sigismember(&MaskInHandler, SIGWINCH) == 1);
    CHECK(sigismember(&MaskInHandler, SIGUSR1) == (Signal == SIGUSR1));
    CHECK(sigismember(&MaskInHandler, SIGALRM) == (Signal == SIGALRM));

    // The old mask is in the frame, and back after the handler.
    CHECK(((MaskInFrame & (1ULL << (Signal - 1))) != 0) == BlockedByThread);
    CHECK((MaskInFrame & (1ULL << (SIGWINCH - 1))) == 0);
    REQUIRE(sigprocmask(SIG_SETMASK, nullptr, &Now) == 0);
    CHECK(sigismember(&Now, SIGUSR1) == 1);
    CHECK(sigismember(&Now, SIGALRM) == BlockedByThread);
    CHECK(sigismember(&Now, SIGWINCH) == 0);
    REQUIRE(sigpending(&Now) == 0);
    CHECK(sigismember(&Now, Signal) == 0);
  }

  REQUIRE(sigprocmask(SIG_SETMASK, &Empty, nullptr) == 0);
  CHECK(Calls == 1);
}

TEST_CASE("Signals: Mask of ppoll") {
  Check([](const timespec* Timeout, const sigset_t* Mask) { return ppoll(nullptr, 0, Timeout, Mask); });
}

TEST_CASE("Signals: Mask of pselect") {
  Check([](const timespec* Timeout, const sigset_t* Mask) { return pselect(0, nullptr, nullptr, nullptr, Timeout, Mask); });
}

TEST_CASE("Signals: Mask of epoll_pwait") {
  const int FD = epoll_create1(0);
  REQUIRE(FD >= 0);
  Check([FD](const timespec* Timeout, const sigset_t* Mask) {
    epoll_event Event {};
    return epoll_pwait(FD, &Event, 1, static_cast<int>(Timeout->tv_sec * 1000), Mask);
  });
  close(FD);
}

// SIGUSR1 is only allowed by ppoll, SIGUSR2 is never blocked. The handlers of both block all signals, so neither may interrupt the other.
static volatile int AllowedCalls, UnblockedCalls;
static volatile uint64_t InterruptedMasks;

static void ExclusiveHandler(int Signal, siginfo_t*, void* Context) {
  uint64_t Mask;
  memcpy(&Mask, &static_cast<ucontext_t*>(Context)->uc_sigmask, sizeof(Mask));
  InterruptedMasks = InterruptedMasks | Mask;
  if (Signal == SIGUSR1) {
    AllowedCalls = AllowedCalls + 1;
  } else {
    UnblockedCalls = UnblockedCalls + 1;
  }
}

TEST_CASE("Signals: Mask of ppoll and sa_mask") {
  struct sigaction Action {};
  Action.sa_sigaction = ExclusiveHandler;
  Action.sa_flags = SA_SIGINFO;
  sigfillset(&Action.sa_mask);
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);
  REQUIRE(sigaction(SIGUSR2, &Action, nullptr) == 0);

  sigset_t Blocked, Empty, Old;
  sigemptyset(&Empty);
  sigemptyset(&Blocked);
  sigaddset(&Blocked, SIGUSR1);
  REQUIRE(sigprocmask(SIG_SETMASK, &Blocked, &Old) == 0);

  // The other thread sends both right after each other, so that they often arrive together.
  constexpr int Rounds = 2000;
  std::atomic<int> Round {};
  const pthread_t Waiter = pthread_self();
  std::thread Sender([&] {
    for (int i = 1; i <= Rounds; ++i) {
      int Now;
      while ((Now = Round.load()) != i) {
        if (Now < 0) {
          return;
        }
        sched_yield();
      }
      pthread_kill(Waiter, SIGUSR1);
      pthread_kill(Waiter, SIGUSR2);
    }
  });

  InterruptedMasks = 0;
  bool TimedOut = false;
  for (int i = 1; i <= Rounds && !TimedOut; ++i) {
    AllowedCalls = 0;
    UnblockedCalls = 0;
    Round = i;
    const timespec Timeout {.tv_sec = 10, .tv_nsec = 0};
    while (AllowedCalls == 0 && !TimedOut) {
      TimedOut = ppoll(nullptr, 0, &Timeout, &Empty) == 0;
    }
    while (UnblockedCalls == 0 && !TimedOut) {
      sched_yield();
    }
  }
  Round = -1;
  Sender.join();

  CHECK_FALSE(TimedOut);
  CHECK((InterruptedMasks & (1ULL << (SIGUSR1 - 1))) != 0);
  CHECK((InterruptedMasks & (1ULL << (SIGUSR2 - 1))) == 0);
  REQUIRE(sigprocmask(SIG_SETMASK, &Old, nullptr) == 0);
}

// A signal can arrive while sigprocmask blocks it. Then either its handler runs before sigprocmask returns, or the signal waits, and ppoll
// allows it. It must not get lost in between.
static volatile int LateCalls;

TEST_CASE("Signals: Signal while sigprocmask blocks it") {
  struct sigaction Action {};
  Action.sa_handler = [](int) {
    LateCalls = LateCalls + 1;
  };
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);

  sigset_t Blocked, Empty, Old;
  sigemptyset(&Empty);
  sigemptyset(&Blocked);
  sigaddset(&Blocked, SIGUSR1);
  REQUIRE(sigprocmask(SIG_SETMASK, &Empty, &Old) == 0);

  // One signal in each round, as another one would end ppoll and hide that the first one is lost. The delay changes, so that the signals
  // arrive in all parts of the loop below.
  constexpr int Rounds = 20'000;
  std::atomic<int> Round {}, Sent {};
  const pthread_t Waiter = pthread_self();
  std::thread Sender([&] {
    for (int i = 1; i <= Rounds; ++i) {
      int Now;
      while ((Now = Round.load()) != i) {
        if (Now < 0) {
          return;
        }
        sched_yield();
      }
      for (volatile int Delay = i * 1021 % 4096; Delay > 0; Delay = Delay - 1) { }
      pthread_kill(Waiter, SIGUSR1);
      Sent = i;
    }
  });

  int Lost = 0, Repeated = 0, InWait = 0;
  for (int i = 1; i <= Rounds && Lost == 0; ++i) {
    LateCalls = 0;
    Round = i;
    while (LateCalls == 0 && Lost == 0) {
      sigprocmask(SIG_BLOCK, &Blocked, nullptr);
      // The other thread may still be on its way back from pthread_kill.
      for (int n = 0; n < 100 && Sent != i; ++n) { }
      if (LateCalls == 0 && Sent == i) {
        const timespec Timeout {.tv_sec = 2, .tv_nsec = 0};
        if (ppoll(nullptr, 0, &Timeout, &Empty) == 0 || LateCalls == 0) {
          ++Lost;
        }
        ++InWait;
      }
      sigprocmask(SIG_UNBLOCK, &Blocked, nullptr);
    }
    Repeated += LateCalls > 1;
  }
  Round = -1;
  Sender.join();

  CHECK(Lost == 0);
  CHECK(Repeated == 0);
  // Some have to arrive while they are blocked, or this doesn't test anything.
  CHECK(InWait > 0);
  REQUIRE(sigprocmask(SIG_SETMASK, &Old, nullptr) == 0);
}
