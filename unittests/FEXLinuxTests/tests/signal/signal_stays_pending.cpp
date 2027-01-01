// Two signals arrive together, and the handler of the first one blocks the second one. That one then has to be pending in the kernel, where
// sigtimedwait, signalfd, ppoll, other threads and execve find it.
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <initializer_list>
#include <poll.h>
#include <sys/signalfd.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <string>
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
  Started = false;
  Finished = false;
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
  RunCount = 0;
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

static std::atomic<int> InBlock, TrapCount, AsyncCount;

TEST_CASE("Signals: int3 while a signal waits") {
  // The signal arrives in the middle of a long block of code, so it has to wait. The int3 at the end of the block comes first.
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    constexpr int Rounds = 20;
    struct sigaction Action {};
    Action.sa_handler = [](int) {
      ++TrapCount;
    };
    sigaction(SIGTRAP, &Action, nullptr);
    Action.sa_handler = [](int) {
      ++AsyncCount;
    };
    sigaction(SIGUSR1, &Action, nullptr);

    InBlock = 0;
    TrapCount = 0;
    AsyncCount = 0;
    const pid_t Main = ::syscall(SYS_gettid);
    std::thread Sender([Main] {
      for (int i = 1; i <= Rounds; ++i) {
        while (InBlock != i) { }
        ::syscall(SYS_tgkill, getpid(), Main, SIGUSR1);
        while (AsyncCount != i) { }
      }
    });
    for (int i = 1; i <= Rounds; ++i) {
      __asm volatile(R"(
        fld1;
        mov dword ptr [%[InBlock]], %[Round];
        .rept 400;
        fsin;
        .endr;
        int3;
        fstp st(0);
      )"
                     :
                     : [InBlock] "r"(&InBlock), [Round] "r"(i)
                     : "memory", "cc", "st");
      while (AsyncCount != i) { }
    }
    Sender.join();
    _exit(TrapCount == Rounds ? 0 : 1);
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CAPTURE(WIFSIGNALED(Status), WTERMSIG(Status));
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 0);
}

static std::atomic<int> Interrupted, SentCount, ArrivedCount;

// Waits until the thread sleeps in the kernel.
static void WaitForSleep(pid_t TID) {
  const std::string Path = "/proc/self/task/" + std::to_string(TID) + "/stat";
  for (char State = 0; State != 'S'; usleep(1000)) {
    FILE* File = fopen(Path.c_str(), "r");
    if (File) {
      if (fscanf(File, "%*d (%*[^)]) %c", &State) != 1) {
        State = 0;
      }
      fclose(File);
    }
  }
}

TEST_CASE("Signals: Signals arrive in a syscall that starts again") {
  // The handler of SIGUSR1 blocks everything and gets a SIGILL, which then has to wait. After it, the read starts again. Other signals
  // still have to interrupt that.
  Interrupted = 0;
  SentCount = 0;
  ArrivedCount = 0;
  struct sigaction Action {};
  Action.sa_flags = SA_RESTART;
  Action.sa_handler = [](int) {
    SendToThread(SIGILL);
    Interrupted = 1;
  };
  sigfillset(&Action.sa_mask);
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);
  Action.sa_mask = MakeSet({});
  Action.sa_handler = [](int) {
    ++SentCount;
  };
  REQUIRE(sigaction(SIGILL, &Action, nullptr) == 0);
  Action.sa_handler = [](int) {
    ++ArrivedCount;
  };
  for (int Signal : {SIGINT, SIGUSR2, SIGALRM}) {
    REQUIRE(sigaction(Signal, &Action, nullptr) == 0);
  }

  int Pipe[2];
  REQUIRE(pipe(Pipe) == 0);
  const pid_t Main = ::syscall(SYS_gettid);
  int ArrivedInRead {};
  Started = false;
  std::thread Sender([&] {
    while (!Started) {
      usleep(1000);
    }
    WaitForSleep(Main);
    ::syscall(SYS_tgkill, getpid(), Main, SIGUSR1);
    while (!Interrupted) {
      usleep(1000);
    }
    WaitForSleep(Main);
    for (int Signal : {SIGINT, SIGUSR2, SIGALRM}) {
      ::syscall(SYS_tgkill, getpid(), Main, Signal);
    }
    // Ends at once, unless the signals are blocked. Then only the write below ends the read.
    for (int i = 0; i < 2000 && ArrivedCount != 3; ++i) {
      usleep(1000);
    }
    ArrivedInRead = ArrivedCount;
    (void)!write(Pipe[1], "x", 1);
  });
  char Byte {};
  Started = true;
  const ssize_t Size = read(Pipe[0], &Byte, 1);
  Sender.join();
  close(Pipe[0]);
  close(Pipe[1]);

  CHECK(Size == 1);
  CHECK(ArrivedInRead == 3);
  CHECK(ArrivedCount == 3);
  CHECK(SentCount == 1);
}
