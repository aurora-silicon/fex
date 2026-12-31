// Two signals arrive together, and the handler of the first one blocks the second one. That one then has to be pending in the kernel, where
// sigtimedwait, signalfd, ppoll, other threads and execve find it.
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <ctime>
#include <initializer_list>
#include <poll.h>
#include <sys/signalfd.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

static void (*InHandler)();
static volatile int FirstCalls, SecondCalls;

static sigset_t MakeSet(std::initializer_list<int> Signals) {
  sigset_t Set;
  sigemptyset(&Set);
  for (int Signal : Signals) {
    sigaddset(&Set, Signal);
  }
  return Set;
}

static void SendToThread(int Signal) {
  ::syscall(SYS_tgkill, getpid(), ::syscall(SYS_gettid), Signal);
}

// Sends SIGUSR1 to this thread and SIGUSR2 to this thread or the process while both are blocked, then unblocks both. Function runs in the
// handler of SIGUSR1.
static void SendBoth(void (*Function)(), bool SecondToProcess = false) {
  InHandler = Function;
  FirstCalls = 0;
  SecondCalls = 0;

  struct sigaction Action {};
  Action.sa_handler = [](int) {
    FirstCalls = FirstCalls + 1;
    InHandler();
  };
  Action.sa_mask = MakeSet({SIGUSR2});
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);
  Action.sa_handler = [](int) {
    SecondCalls = SecondCalls + 1;
  };
  Action.sa_mask = MakeSet({});
  REQUIRE(sigaction(SIGUSR2, &Action, nullptr) == 0);

  const sigset_t Both = MakeSet({SIGUSR1, SIGUSR2});
  REQUIRE(sigprocmask(SIG_BLOCK, &Both, nullptr) == 0);
  SendToThread(SIGUSR1);
  if (SecondToProcess) {
    kill(getpid(), SIGUSR2);
  } else {
    SendToThread(SIGUSR2);
  }
  REQUIRE(sigprocmask(SIG_UNBLOCK, &Both, nullptr) == 0);
  CHECK(FirstCalls == 1);
}

static volatile int Result, Error;

TEST_CASE("Signals: Second signal waits for sigtimedwait") {
  SendBoth([] {
    const sigset_t Second = MakeSet({SIGUSR2});
    const timespec Timeout {.tv_sec = 1, .tv_nsec = 0};
    Result = sigtimedwait(&Second, nullptr, &Timeout);
  });
  CHECK(Result == SIGUSR2);
  CHECK(SecondCalls == 0);
}

TEST_CASE("Signals: Second signal waits for signalfd") {
  SendBoth([] {
    const sigset_t Second = MakeSet({SIGUSR2});
    const int FD = signalfd(-1, &Second, SFD_NONBLOCK | SFD_CLOEXEC);
    signalfd_siginfo Info {};
    Result = read(FD, &Info, sizeof(Info)) == sizeof(Info) ? static_cast<int>(Info.ssi_signo) : -errno;
    close(FD);
  });
  CHECK(Result == SIGUSR2);
  CHECK(SecondCalls == 0);
}

TEST_CASE("Signals: Second signal ends ppoll") {
  SendBoth([] {
    const sigset_t None = MakeSet({});
    const timespec Timeout {.tv_sec = 1, .tv_nsec = 0};
    errno = 0;
    Result = ppoll(nullptr, 0, &Timeout, &None);
    Error = errno;
  });
  CHECK(Result == -1);
  CHECK(Error == EINTR);
  CHECK(SecondCalls == 1);
}

static std::atomic<bool> Started, Finished;

TEST_CASE("Signals: Second signal goes to another thread") {
  // The new thread has both signals blocked.
  const sigset_t Both = MakeSet({SIGUSR1, SIGUSR2});
  REQUIRE(sigprocmask(SIG_BLOCK, &Both, nullptr) == 0);
  Result = 0;
  std::thread Other([] {
    while (!Started) {
      usleep(1000);
    }
    const sigset_t Second = MakeSet({SIGUSR2});
    const timespec Timeout {.tv_sec = 1, .tv_nsec = 0};
    Result = sigtimedwait(&Second, nullptr, &Timeout);
    Finished = true;
  });

  SendBoth(
    [] {
      Started = true;
      while (!Finished) {
        usleep(1000);
      }
    },
    true);
  Other.join();
  CHECK(Result == SIGUSR2);
  CHECK(SecondCalls == 0);
}

// Not run on its own, because the tag starts with a dot.
TEST_CASE("Signals: Program after execve", "[.after_execve]") {
  sigset_t Pending;
  REQUIRE(sigpending(&Pending) == 0);
  CHECK(sigismember(&Pending, SIGUSR2) == 1);
}

TEST_CASE("Signals: Second signal is still pending after execve") {
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    SendBoth([] {
      execl("/proc/self/exe", "signal_stays_pending", "[.after_execve]", nullptr);
      _exit(1);
    });
    _exit(1);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 0);
}

static volatile int RunCount;
static int Runs[8];

TEST_CASE("Signals: Order of pending realtime signals") {
  // Linux takes the lowest number first, and signals with the same number as they were sent.
  struct sigaction Action {};
  Action.sa_sigaction = [](int Signal, siginfo_t* Info, void*) {
    if (RunCount < 8) {
      Runs[RunCount] = (Signal - SIGRTMIN) * 10 + Info->si_value.sival_int;
      RunCount = RunCount + 1;
    }
  };
  Action.sa_flags = SA_SIGINFO;
  sigfillset(&Action.sa_mask);

  const sigset_t Both = MakeSet({SIGRTMIN, SIGRTMIN + 1});
  REQUIRE(sigaction(SIGRTMIN, &Action, nullptr) == 0);
  REQUIRE(sigaction(SIGRTMIN + 1, &Action, nullptr) == 0);
  REQUIRE(sigprocmask(SIG_BLOCK, &Both, nullptr) == 0);
  for (int Value = 0; Value < 3; ++Value) {
    for (int Signal : {SIGRTMIN, SIGRTMIN + 1}) {
      sigval Data {};
      Data.sival_int = Value;
      REQUIRE(sigqueue(getpid(), Signal, Data) == 0);
    }
  }
  REQUIRE(sigprocmask(SIG_UNBLOCK, &Both, nullptr) == 0);

  constexpr int Expected[] = {0, 1, 2, 10, 11, 12};
  REQUIRE(RunCount == 6);
  for (int i = 0; i < 6; ++i) {
    CAPTURE(i);
    CHECK(Runs[i] == Expected[i]);
  }
}
