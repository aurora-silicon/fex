// SPDX-License-Identifier: MIT
// Clones without CLONE_THREAD behave as on Linux. FEX leaves most of their flags, such as CLONE_IO and CLONE_PARENT, to the kernel.
// Also covers what FEX does itself for threads: the checks of their arguments, and their pidfds.
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <linux/sched.h>
#include <optional>
#include <poll.h>
#include <sched.h>
#include <stop_token>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <ucontext.h>
#include <unistd.h>

namespace {
constexpr int ExitCode = 7;

// For a child or a thread that needs its own stack. Only one at a time uses it.
alignas(16) char ChildStack[64 * 1024];
constexpr char* ChildStackTop = ChildStack + sizeof(ChildStack);

// Changes a signal action until the end of the scope.
class ScopedAction {
public:
  ScopedAction(int Signal, const struct sigaction& Action)
    : Signal {Signal} {
    REQUIRE(::sigaction(Signal, &Action, &Old) == 0);
  }
  ScopedAction(int Signal, void (*Handler)(int))
    : ScopedAction {Signal, WithHandler(Handler)} {}
  ScopedAction(const ScopedAction&) = delete;
  ScopedAction& operator=(const ScopedAction&) = delete;
  ~ScopedAction() {
    ::sigaction(Signal, &Old, nullptr);
  }

private:
  static struct sigaction WithHandler(void (*Handler)(int)) {
    struct sigaction Action {};
    Action.sa_handler = Handler;
    return Action;
  }

  int Signal;
  struct sigaction Old {};
};

// Blocks a signal until the end of the scope.
class ScopedBlock {
public:
  explicit ScopedBlock(int Signal) {
    sigset_t Set;
    ::sigemptyset(&Set);
    ::sigaddset(&Set, Signal);
    REQUIRE(::sigprocmask(SIG_BLOCK, &Set, &Old) == 0);
  }
  ScopedBlock(const ScopedBlock&) = delete;
  ScopedBlock& operator=(const ScopedBlock&) = delete;
  ~ScopedBlock() {
    ::sigprocmask(SIG_SETMASK, &Old, nullptr);
  }

private:
  sigset_t Old;
};

// Returns the exit code of the child, or -1 if a signal killed it or it isn't our child.
int Reap(pid_t Child) {
  int Status {};
  return Child > 0 && ::waitpid(Child, &Status, 0) == Child && WIFEXITED(Status) ? WEXITSTATUS(Status) : -1;
}

// Reaps the child through its pidfd.
void CheckPidFD(pid_t Child, int PidFD) {
  REQUIRE(Child > 0);
  siginfo_t Info {};
  REQUIRE(::waitid(static_cast<idtype_t>(P_PIDFD), PidFD, &Info, WEXITED) == 0);
  CHECK(Info.si_pid == Child);
  CHECK(Info.si_status == ExitCode);
  CHECK(::close(PidFD) == 0);
}

// Runs Func in the child of a raw clone, and returns the PID or a negative errno in the parent.
template<typename F>
pid_t RunChild(long Child, F Func) {
  if (Child == 0) {
    Func();
    ::_exit(ExitCode);
  }
  return Child == -1 ? -errno : Child;
}

// The child runs Func on a copy of the parent's stack, so Flags can't have CLONE_VM. Returns the PID or a negative errno.
template<typename F>
pid_t Clone(int Flags, pid_t* ParentTID, F Func) {
  // Linux ignores the last two arguments unless a flag asks for them.
  return RunChild(::syscall(SYS_clone, Flags | SIGCHLD, nullptr, ParentTID, ~0UL, ~0UL), Func);
}

pid_t Clone(int Flags, pid_t* ParentTID = nullptr) {
  return Clone(Flags, ParentTID, [] {});
}

template<typename F>
pid_t Clone3(const clone_args& Args, F Func) {
  return RunChild(::syscall(SYS_clone3, &Args, sizeof(Args)), Func);
}

pid_t Clone3(const clone_args& Args) {
  return Clone3(Args, [] {});
}

// For a child that waits, so that it doesn't outlive a crashed or killed test.
void DieWithParent() {
  ::prctl(PR_SET_PDEATHSIG, SIGKILL);
}

template<typename T>
T* MapPage(int Prot, int Flags) {
  void* Page = ::mmap(nullptr, 4096, Prot, Flags | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Page != MAP_FAILED);
  return static_cast<T*>(Page);
}
} // namespace

TEST_CASE("clone - the child runs on its own stack") {
  constexpr std::array Flags {CLONE_IO, CLONE_IO | CLONE_VM | CLONE_VFORK, CLONE_IO | CLONE_VM | CLONE_SIGHAND | CLONE_VFORK};
  const auto RunAll = [&Flags] {
    std::array<int, Flags.size()> Results;
    for (size_t i = 0; i < Flags.size(); ++i) {
      Results[i] = Reap(::clone([](void*) { return ExitCode; }, ChildStackTop, Flags[i] | SIGCHLD, nullptr));
    }
    return Results;
  };

  constexpr std::array Expected {ExitCode, ExitCode, ExitCode};
  CHECK(RunAll() == Expected);

  // FEX's main thread and its other threads run on different kinds of host stacks.
  std::array<int, Flags.size()> Results {};
  std::thread {[&] {
    Results = RunAll();
  }}.join();
  CHECK(Results == Expected);
}

TEST_CASE("clone - a signal sent right after the clone finds the child on its own stack") {
  const auto ExitOnChildStack = [](int) {
    const auto Frame = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
    const auto Base = reinterpret_cast<uintptr_t>(ChildStack);
    ::_exit(Frame >= Base && Frame < Base + sizeof(ChildStack) ? ExitCode : 1);
  };
  const auto WaitForSignal = [](void*) -> int {
    DieWithParent();
    while (true) {
      ::pause();
    }
  };

  for (const int Signal : {SIGSEGV, SIGBUS, SIGUSR1}) {
    const ScopedAction Action {Signal, ExitOnChildStack};
    for (int i = 0; i < 10; ++i) {
      const pid_t Child = ::clone(WaitForSignal, ChildStackTop, SIGCHLD, nullptr);
      REQUIRE(Child > 0);
      ::kill(Child, Signal);
      CHECK(Reap(Child) == ExitCode);
    }
  }
}

TEST_CASE("clone - a signal handler that runs right after the clone can change the signal mask") {
  static std::atomic<bool> Handled;
  struct sigaction Unblock {};
  Unblock.sa_flags = SA_SIGINFO;
  Unblock.sa_sigaction = [](int, siginfo_t*, void* Context) {
    ::sigdelset(&static_cast<ucontext_t*>(Context)->uc_sigmask, SIGUSR1);
    Handled = true;
  };
  const ScopedAction UnblockAction {SIGSEGV, Unblock};
  const ScopedAction ExitAction {SIGUSR1, [](int) {
                                   ::_exit(ExitCode);
                                 }};
  const ScopedBlock Block {SIGUSR1};

  for (int i = 0; i < 10; ++i) {
    const pid_t Child = Clone(0, nullptr, [] {
      DieWithParent();
      while (!Handled) {}
      ::kill(::getpid(), SIGUSR1);
      ::_exit(1);
    });
    REQUIRE(Child > 0);
    ::kill(Child, SIGSEGV);
    CHECK(Reap(Child) == ExitCode);
  }
}

TEST_CASE("clone - a signal that arrives during a fork doesn't affect the child") {
  static std::atomic<int> Handled;
  // The child frees what FEX has for the other threads of the parent.
  std::array<std::jthread, 3> Others;
  {
    // The threads inherit the signal mask.
    const ScopedBlock BlockSEGV {SIGSEGV};
    const ScopedBlock BlockUSR1 {SIGUSR1};
    for (auto& Other : Others) {
      Other = std::jthread {[](std::stop_token Stop) {
        while (!Stop.stop_requested()) {
          ::usleep(1000);
        }
      }};
    }
  }

  auto Round = MapPage<std::atomic<int>>(PROT_READ | PROT_WRITE, MAP_SHARED);
  for (const int Signal : {SIGUSR1, SIGSEGV}) {
    const ScopedAction Action {Signal, [](int) {
                                 ++Handled;
                               }};
    *Round = Handled = 0;
    // Sends one signal for each fork, a bit later each time.
    const pid_t Sender = Clone(0, nullptr, [Round, Signal, Parent = ::getpid(), TID = ::gettid()] {
      DieWithParent();
      for (int Last = 0;; ++Last) {
        while (*Round == Last) {
          ::sched_yield();
        }
        if (*Round < 0) {
          return;
        }
        for (volatile int Delay = 0; Delay < Last % 100 * 100; Delay = Delay + 1) {}
        ::syscall(SYS_tgkill, Parent, TID, Signal);
      }
    });
    REQUIRE(Sender > 0);

    int Failed {};
    for (int i = 1; i <= 150; ++i) {
      *Round = i;
      const pid_t Child = Clone(0, nullptr, [Signal] {
        // The child must still be able to get the signal.
        const int Before = Handled;
        ::kill(::getpid(), Signal);
        ::_exit(Handled == Before + 1 ? ExitCode : 1);
      });
      while (Handled < i) {
        ::sched_yield();
      }
      Failed += Reap(Child) != ExitCode;
    }
    CHECK(Failed == 0);
    *Round = -1;
    CHECK(Reap(Sender) == ExitCode);
  }
  ::munmap(Round, 4096);
}

TEST_CASE("clone - the child has no robust futex list") {
  CHECK(Reap(Clone(0, nullptr, [] {
          void* Head {};
          size_t Size {};
          if (::syscall(SYS_get_robust_list, 0, &Head, &Size) != 0 || Head) {
            ::_exit(1);
          }
        })) == ExitCode);
}

TEST_CASE("clone - unused arguments are ignored") {
  CHECK(Reap(Clone(0)) == ExitCode);
  CHECK(Reap(Clone(CLONE_IO)) == ExitCode);
}

TEST_CASE("clone - the parent gets the PID or the pidfd") {
  pid_t ParentTID {-1};
  const pid_t Child = Clone(CLONE_PARENT_SETTID, &ParentTID);
  CHECK(ParentTID == Child);
  CHECK(Reap(Child) == ExitCode);

  int PidFD {-1};
  const pid_t PidFDChild = Clone(CLONE_PIDFD, &PidFD);
  CheckPidFD(PidFDChild, PidFD);
}

TEST_CASE("clone - the TID is stored before the child runs") {
  auto Slot = MapPage<pid_t>(PROT_READ | PROT_WRITE, MAP_SHARED);
  for (const unsigned Flags : {0U, CLONE_IO}) {
    *Slot = 0;
    CHECK(Reap(Clone(CLONE_PARENT_SETTID | Flags, Slot, [Slot] {
            if (*static_cast<volatile pid_t*>(Slot) != ::syscall(SYS_getpid)) {
              ::_exit(1);
            }
          })) == ExitCode);
  }
  ::munmap(Slot, 4096);
}

TEST_CASE("clone - invalid arguments fail as on Linux") {
  CHECK(Clone(CLONE_SIGHAND) == -EINVAL);
  CHECK(Clone(CLONE_FS | CLONE_NEWNS) == -EINVAL);
  CHECK(Clone(CLONE_VM | CLONE_THREAD) == -EINVAL);
  CHECK(Clone(CLONE_VM | CLONE_SIGHAND | CLONE_THREAD | CLONE_NEWPID) == -EINVAL);

  int Slot {-1};
  CHECK(Clone(CLONE_PIDFD | CLONE_PARENT_SETTID, &Slot) == -EINVAL);

  auto ReadOnly = MapPage<int>(PROT_READ, MAP_PRIVATE);
  CHECK(Clone(CLONE_PIDFD, ReadOnly) == -EFAULT);
  CHECK(Clone(CLONE_PIDFD | CLONE_SIGHAND, ReadOnly) == -EINVAL);
  ::munmap(ReadOnly, 4096);

  constexpr __u64 Thread = CLONE_VM | CLONE_SIGHAND | CLONE_THREAD;
  CHECK(Clone3({.flags = Thread, .exit_signal = SIGCHLD}) == -EINVAL);
  CHECK(Clone3({.flags = Thread | CLONE_DETACHED}) == -EINVAL);
  CHECK(Clone3({.flags = Thread | (1ULL << 60)}) == -EINVAL);
  CHECK(Clone3({.flags = Thread, .set_tid_size = 1}) == -EINVAL);
  CHECK(Clone3({.flags = Thread, .set_tid = 4096, .set_tid_size = 33}) == -EINVAL);
  CHECK(Clone3({.flags = Thread | CLONE_INTO_CGROUP, .cgroup = 1ULL << 31}) == -EINVAL);
  CHECK(Clone3({.exit_signal = 65}) == -EINVAL);

  CHECK(Clone3({.exit_signal = SIGCHLD, .stack_size = 4096}) == -EINVAL);
  CHECK(Clone3({.exit_signal = SIGCHLD, .stack = 4096, .stack_size = ~0ULL}) == -EINVAL);

#ifdef __i386__
  // A TLS descriptor that can't be read, and one that asks for a new entry, which clone doesn't support.
  std::array<uint32_t, 4> Desc {~0U};
  CHECK(Clone3({.flags = CLONE_SETTLS, .exit_signal = SIGCHLD}) == -EFAULT);
  CHECK(Clone3({.flags = CLONE_SETTLS, .exit_signal = SIGCHLD, .tls = reinterpret_cast<uintptr_t>(Desc.data())}) == -EINVAL);
#endif
}

TEST_CASE("clone - the parent's results can share a page with code") {
  constexpr unsigned char Code[] {0xb8, 5, 0, 0, 0, 0xc3}; // mov eax, 5; ret
  auto Page = MapPage<unsigned char>(PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE);
  auto Slot = reinterpret_cast<int*>(Page + 256);
  ::memcpy(Page, Code, sizeof(Code));
  const auto RunCode = [Page] {
    return reinterpret_cast<int (*)()>(Page)();
  };

  CHECK(RunCode() == 5);
  const pid_t Child = Clone(CLONE_PARENT_SETTID, Slot);
  CHECK(*Slot == Child);
  CHECK(Reap(Child) == ExitCode);

  CHECK(RunCode() == 5);
  const pid_t PidFDChild = Clone(CLONE_PIDFD, Slot);
  CheckPidFD(PidFDChild, *Slot);
  ::munmap(Page, 4096);
}

TEST_CASE("clone - CLONE_PARENT makes the child a sibling") {
  auto Sibling = MapPage<pid_t>(PROT_READ | PROT_WRITE, MAP_SHARED);
  CHECK(Reap(Clone(0, nullptr, [Sibling] { *Sibling = Clone(CLONE_PARENT); })) == ExitCode);
  CHECK(Reap(*Sibling) == ExitCode);
  ::munmap(Sibling, 4096);
}

TEST_CASE("clone - a child with a bad TID slot can end its thread") {
  auto Page = MapPage<char>(PROT_READ | PROT_WRITE, MAP_PRIVATE);
  auto Unmapped = MapPage<char>(PROT_READ, MAP_PRIVATE);
  ::munmap(Unmapped, 4096);
  for (char* Slot : {Unmapped, Page + 14}) {
    const clone_args Args {
      .flags = CLONE_CHILD_CLEARTID | CLONE_CHILD_SETTID, .child_tid = reinterpret_cast<uintptr_t>(Slot), .exit_signal = SIGCHLD};
    CHECK(Reap(Clone3(Args, [] { ::syscall(SYS_exit, ExitCode); })) == ExitCode);
  }
  ::munmap(Page, 4096);
}

TEST_CASE("clone - only a CLONE_VM child without CLONE_VFORK loses the alternate signal stack") {
  static char AltStack[64 * 1024];
  const stack_t New {.ss_sp = AltStack, .ss_flags = 0, .ss_size = sizeof(AltStack)};
  stack_t Old {};
  REQUIRE(::sigaltstack(&New, &Old) == 0);
  for (const int Flags : {0, CLONE_VM, CLONE_VM | CLONE_VFORK}) {
    const auto IsDisabled = [](void*) {
      stack_t Current {};
      ::sigaltstack(nullptr, &Current);
      return Current.ss_flags & SS_DISABLE ? 1 : 0;
    };
    CHECK(Reap(::clone(IsDisabled, ChildStackTop, Flags | SIGCHLD, nullptr)) == (Flags == CLONE_VM ? 1 : 0));
  }
  ::sigaltstack(&Old, nullptr);
}

TEST_CASE("clone - a vfork parent waits for a child that shares its files") {
  auto Exiting = MapPage<std::atomic<bool>>(PROT_READ | PROT_WRITE, MAP_SHARED);
  const pid_t Child = Clone(CLONE_VFORK | CLONE_FILES, nullptr, [Exiting] {
    ::usleep(100'000);
    *Exiting = true;
  });
  CHECK(*Exiting);
  CHECK(Reap(Child) == ExitCode);
  ::munmap(Exiting, 4096);
}

TEST_CASE("clone - a vfork parent handles no signal before its child has ended") {
  static std::atomic<bool>* ChildRuns;
  static std::atomic<int> Early, Handled;
  ChildRuns = MapPage<std::atomic<bool>>(PROT_READ | PROT_WRITE, MAP_SHARED);
  for (const int Signal : {SIGUSR1, SIGSEGV}) {
    Early = Handled = 0;
    const ScopedAction Action {Signal, [](int) {
                                 ++Handled;
                                 Early += *ChildRuns;
                               }};
    const pid_t Child = Clone(CLONE_VFORK, nullptr, [Parent = ::getpid(), Signal] {
      *ChildRuns = true;
      ::kill(Parent, Signal);
      ::usleep(50'000);
      *ChildRuns = false;
    });
    CHECK(Reap(Child) == ExitCode);
    CHECK(Handled == 1);
    CHECK(Early == 0);
  }
  ::munmap(ChildRuns, 4096);
}

TEST_CASE("clone - the child is the first process of a new PID namespace") {
  const pid_t Child = Clone(CLONE_NEWUSER | CLONE_NEWPID, nullptr, [] {
    if (::syscall(SYS_getpid) != 1) {
      ::_exit(1);
    }
  });
  if (Child == -EPERM || Child == -ENOSPC) {
    SKIP("This system doesn't allow user namespaces");
  }
  CHECK(Reap(Child) == ExitCode);
}

TEST_CASE("clone3 - CLONE_CLEAR_SIGHAND resets handlers but keeps ignored signals") {
  const ScopedAction Handler {SIGUSR1, [](int) {
                              }};
  const ScopedAction Ignore {SIGUSR2, SIG_IGN};
  // The kernel reaps the children of a process that has this flag.
  struct sigaction NoWait {};
  NoWait.sa_flags = SA_NOCLDWAIT;
  std::optional<ScopedAction> Reaped {std::in_place, SIGCHLD, NoWait};

  const pid_t Child = Clone3({.flags = CLONE_CLEAR_SIGHAND, .exit_signal = SIGCHLD}, [] {
    struct sigaction Reset {}, Kept {};
    ::sigaction(SIGUSR1, nullptr, &Reset);
    ::sigaction(SIGUSR2, nullptr, &Kept);
    if (Reset.sa_handler != SIG_DFL || Kept.sa_handler != SIG_IGN || Reap(Clone(0)) != ExitCode) {
      ::_exit(1);
    }
  });
  // The parent has to reap its own child.
  Reaped.reset();
  CHECK(Reap(Child) == ExitCode);
}

TEST_CASE("clone3 - the child runs") {
  CHECK(Reap(Clone3({.flags = CLONE_IO, .exit_signal = SIGCHLD})) == ExitCode);
#ifdef __x86_64__
  CHECK(Reap(Clone3({.flags = CLONE_IO | CLONE_SETTLS, .exit_signal = SIGCHLD, .tls = reinterpret_cast<__u64>(__builtin_thread_pointer())})) ==
        ExitCode);

  // The child ends without its stack, so that this works without a function that switches to it.
  const clone_args Args {
    .flags = CLONE_IO, .exit_signal = SIGCHLD, .stack = reinterpret_cast<uintptr_t>(ChildStack), .stack_size = sizeof(ChildStack)};
  long Child = SYS_clone3;
  asm volatile("syscall; test rax, rax; jnz 1f; lea rdi, %[End]; sub rdi, rsp; mov eax, 231; syscall; 1:"
               : "+a"(Child)
               : "D"(&Args), "S"(sizeof(Args)), [End] "m"(ChildStack[sizeof(ChildStack) - 1])
               : "rcx", "r11", "memory", "cc");
  // The stack pointer is one past the last byte.
  CHECK(Reap(Child) == 0xff);
#endif

  int PidFD {-1};
  const pid_t PidFDChild = Clone3({.flags = CLONE_PIDFD, .pidfd = reinterpret_cast<uintptr_t>(&PidFD), .exit_signal = SIGCHLD});
  CheckPidFD(PidFDChild, PidFD);
}

TEST_CASE("clone - a thread's pidfd becomes readable when it ends") {
  constexpr int Flags = CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM | CLONE_PIDFD;
  static std::atomic<bool> End;
  int PidFD {-1};
  // This thread shares its creator's TLS, so it can't use errno.
  const auto WaitForEnd = [](void*) {
    while (!End) {}
    return 0;
  };
  const int TID = ::clone(WaitForEnd, ChildStackTop, Flags, nullptr, &PidFD);
  if (TID == -1 && errno == EINVAL) {
    SKIP("This kernel has no pidfds for threads");
  }
  REQUIRE(TID != -1);

  pollfd PollFD {.fd = PidFD, .events = POLLIN, .revents = 0};
  CHECK(::poll(&PollFD, 1, 0) == 0);
  End = true;
  CHECK(::poll(&PollFD, 1, 10'000) == 1);
  ::close(PidFD);
}
