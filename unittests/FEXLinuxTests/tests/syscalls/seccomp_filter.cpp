// SPDX-License-Identifier: MIT
// Tests seccomp filters, and how seccomp reads its arguments. FEX needs FEX_NEEDSSECCOMP=1 for this.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <latch>
#include <linux/audit.h>
#include <linux/capability.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {
#ifdef __x86_64__
constexpr uint32_t Arch = AUDIT_ARCH_X86_64;
#else
constexpr uint32_t Arch = AUDIT_ARCH_I386;
#endif

constexpr int FilteredFD = 12345;

// Runs a function in a child, as a filter stays until the process ends. Returns the wait status.
template<typename F>
int RunInChild(F Function) {
  const pid_t Child = ::fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    ::_exit(Function());
  }
  int Status {};
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  return Status;
}

template<typename F>
int ExitCode(F Function) {
  const int Status = RunInChild(Function);
  REQUIRE(WIFEXITED(Status));
  return WEXITSTATUS(Status);
}

// Gives close(FilteredFD) this result, and allows every other system call. A wrong architecture ends the process.
template<uint32_t Result>
sock_filter CloseFilter[] = {
  BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, arch)),
  BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, Arch, 1, 0),
  BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
  BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
  BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_close, 0, 3),
  BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, args)),
  BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, FilteredFD, 0, 1),
  BPF_STMT(BPF_RET | BPF_K, Result),
  BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
};

template<uint32_t Result>
sock_fprog CloseProgram {.len = std::size(CloseFilter<Result>), .filter = CloseFilter<Result>};

enum class Interface { Prctl, Seccomp };

// Returns 0 or errno.
int Install(const sock_fprog* Program, Interface Call = Interface::Seccomp) {
  const auto Result = Call == Interface::Prctl ? ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, Program) :
                                                 ::syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, Program);
  return Result == 0 ? 0 : errno;
}

int InstallWithNoNewPrivs(const sock_fprog* Program, Interface Call = Interface::Seccomp) {
  return ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) ? 255 : Install(Program, Call);
}

// Two pages, the second one can't be accessed.
class GuardedPage final {
public:
  GuardedPage()
    : Size {static_cast<size_t>(::sysconf(_SC_PAGESIZE))}
    , Base {static_cast<char*>(::mmap(nullptr, Size * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0))} {
    REQUIRE(Base != MAP_FAILED);
    REQUIRE(::mprotect(Base + Size, Size, PROT_NONE) == 0);
  }
  ~GuardedPage() {
    ::munmap(Base, Size * 2);
  }
  // The address with this many accessible bytes before the end.
  template<typename T>
  T* BeforeEnd(size_t Bytes) const {
    return reinterpret_cast<T*>(Base + Size - Bytes);
  }

private:
  size_t Size;
  char* Base;
};

volatile sig_atomic_t TrapSyscall, TrapArch, TrapData;

void TrapHandler(int, siginfo_t* Info, void*) {
  TrapSyscall = Info->si_syscall;
  TrapArch = Info->si_arch;
  TrapData = Info->si_errno;
}
} // namespace

TEST_CASE("A filter decides about a system call and its argument") {
  const auto Call = GENERATE(Interface::Prctl, Interface::Seccomp);
  constexpr uint32_t Result = SECCOMP_RET_ERRNO | ENOTTY;
  CHECK(ExitCode([&] {
          if (InstallWithNoNewPrivs(&CloseProgram<Result>, Call)) {
            return 1;
          }
          if (::close(FilteredFD) != -1 || errno != ENOTTY) {
            return 2;
          }
          if (::close(FilteredFD + 1) != -1 || errno != EBADF) {
            return 3;
          }
          return ::prctl(PR_GET_SECCOMP) == SECCOMP_MODE_FILTER ? 0 : 4;
        }) == 0);
}

TEST_CASE("A filter raises SIGSYS") {
  constexpr uint32_t Result = SECCOMP_RET_TRAP | 7;
  CHECK(ExitCode([] {
          struct sigaction Action {};
          Action.sa_sigaction = TrapHandler;
          Action.sa_flags = SA_SIGINFO;
          ::sigaction(SIGSYS, &Action, nullptr);
          if (InstallWithNoNewPrivs(&CloseProgram<Result>)) {
            return 1;
          }
          ::close(FilteredFD);
          if (TrapSyscall != SYS_close) {
            return 2;
          }
          if (static_cast<uint32_t>(TrapArch) != Arch) {
            return 3;
          }
          return TrapData == 7 ? 0 : 4;
        }) == 0);
}

TEST_CASE("A filter ends the process") {
  const int Status = RunInChild([] {
    if (InstallWithNoNewPrivs(&CloseProgram<SECCOMP_RET_KILL_PROCESS>)) {
      return 1;
    }
    ::close(FilteredFD);
    return 2;
  });
  REQUIRE(WIFSIGNALED(Status));
  CHECK(WTERMSIG(Status) == SIGSYS);
}

TEST_CASE("Strict mode ignores the argument of prctl") {
  // The system call doesn't.
  CHECK(ExitCode([] { return ::syscall(SYS_seccomp, SECCOMP_SET_MODE_STRICT, 0, 1) == 0 ? 0 : errno; }) == EINVAL);

  const int Status = RunInChild([] {
    if (::prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT, 1)) {
      return 1;
    }
    ::syscall(SYS_getppid);
    return 2;
  });
  REQUIRE(WIFSIGNALED(Status));
  CHECK(WTERMSIG(Status) == SIGKILL);
}

TEST_CASE("Unreadable programs") {
  const GuardedPage Page;
  auto& Filter = CloseFilter<SECCOMP_RET_ALLOW>;
  const auto Call = GENERATE(Interface::Prctl, Interface::Seccomp);

  CHECK(ExitCode([&] { return InstallWithNoNewPrivs(nullptr, Call); }) == EFAULT);
  CHECK(ExitCode([&] { return InstallWithNoNewPrivs(Page.BeforeEnd<sock_fprog>(0), Call); }) == EFAULT);
  // Only the length is readable.
  CHECK(ExitCode([&] { return InstallWithNoNewPrivs(Page.BeforeEnd<sock_fprog>(offsetof(sock_fprog, filter)), Call); }) == EFAULT);

  // The struct ends at the last readable byte, so reading it with a larger layout fails.
  auto* const Program = Page.BeforeEnd<sock_fprog>(sizeof(sock_fprog));
  *Program = {.len = std::size(Filter), .filter = Filter};
  CHECK(ExitCode([&] { return InstallWithNoNewPrivs(Program, Call); }) == 0);
  Program->filter = nullptr;
  CHECK(ExitCode([&] { return InstallWithNoNewPrivs(Program, Call); }) == EINVAL);

  sock_fprog AtEnd {.len = std::size(Filter), .filter = Page.BeforeEnd<sock_filter>(sizeof(Filter))};
  std::memcpy(AtEnd.filter, Filter, sizeof(Filter));
  CHECK(ExitCode([&] { return InstallWithNoNewPrivs(&AtEnd, Call); }) == 0);
  ++AtEnd.len;
  CHECK(ExitCode([&] { return InstallWithNoNewPrivs(&AtEnd, Call); }) == EFAULT);
}

TEST_CASE("The order of the checks around no_new_privs") {
  auto& Filter = CloseFilter<SECCOMP_RET_ALLOW>;
  const sock_fprog Empty {.len = 0, .filter = Filter};
  const sock_fprog TooLong {.len = BPF_MAXINSNS + 1, .filter = Filter};
  CHECK(ExitCode([&] { return Install(&Empty); }) == EINVAL);
  CHECK(ExitCode([&] { return Install(&TooLong); }) == EINVAL);

  // Without no_new_privs, only a privileged process can install a filter.
  __user_cap_header_struct Header {.version = _LINUX_CAPABILITY_VERSION_3, .pid = 0};
  __user_cap_data_struct Capabilities[_LINUX_CAPABILITY_U32S_3] {};
  REQUIRE(::syscall(SYS_capget, &Header, Capabilities) == 0);
  const bool Privileged = Capabilities[CAP_TO_INDEX(CAP_SYS_ADMIN)].effective & CAP_TO_MASK(CAP_SYS_ADMIN);
  if (!Privileged && ::prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) == 0) {
    const sock_fprog NullFilter {.len = std::size(Filter), .filter = nullptr};
    CHECK(ExitCode([&] { return Install(&CloseProgram<SECCOMP_RET_ALLOW>); }) == EACCES);
    CHECK(ExitCode([&] { return Install(&NullFilter); }) == EACCES);
  }
}

TEST_CASE("An invalid program is rejected before the other threads are checked") {
  CHECK(ExitCode([] {
          std::latch Installed {1}, Done {1};
          int ThreadError {};
          pid_t OtherThread {};
          if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) {
            return 1;
          }
          // With its own filter, this thread can't take over the ones of the main thread.
          std::thread Other {[&] {
            OtherThread = ::gettid();
            ThreadError = Install(&CloseProgram<SECCOMP_RET_ALLOW>);
            Installed.count_down();
            Done.wait();
          }};
          Installed.wait();

          const auto Sync = [](const sock_fprog& Program, unsigned Flags) {
            const long Result = ::syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC | Flags, &Program);
            return Result == -1 ? -errno : Result;
          };
          sock_filter InvalidInstruction {.code = 0xffff, .jt = 0, .jf = 0, .k = 0};
          const sock_fprog Invalid {.len = 1, .filter = &InvalidInstruction};
          const auto& Valid = CloseProgram<SECCOMP_RET_ALLOW>;
          int Result = 0;
          if (ThreadError) {
            Result = 2;
          } else if (Sync(Valid, 0) != OtherThread) {
            Result = 3;
          } else if (Sync(Valid, SECCOMP_FILTER_FLAG_TSYNC_ESRCH) != -ESRCH) {
            Result = 4;
          } else if (Sync(Invalid, 0) != -EINVAL) {
            Result = 5;
          } else if (Sync(Invalid, SECCOMP_FILTER_FLAG_TSYNC_ESRCH) != -EINVAL) {
            Result = 6;
          }
          Done.count_down();
          Other.join();
          return Result;
        }) == 0);
}

TEST_CASE("Unreadable arguments of other operations") {
  const GuardedPage Page;
  CHECK(::syscall(SYS_seccomp, SECCOMP_GET_ACTION_AVAIL, 0, Page.BeforeEnd<void>(0)) == -1);
  CHECK(errno == EFAULT);
  auto* const Action = Page.BeforeEnd<uint32_t>(sizeof(uint32_t));
  *Action = SECCOMP_RET_ERRNO;
  CHECK(::syscall(SYS_seccomp, SECCOMP_GET_ACTION_AVAIL, 0, Action) == 0);

  CHECK(::syscall(SYS_seccomp, SECCOMP_GET_NOTIF_SIZES, 0, Page.BeforeEnd<void>(2)) == -1);
  CHECK(errno == EFAULT);
  auto* const Sizes = Page.BeforeEnd<seccomp_notif_sizes>(sizeof(seccomp_notif_sizes));
  CHECK(::syscall(SYS_seccomp, SECCOMP_GET_NOTIF_SIZES, 0, Sizes) == 0);
  CHECK(Sizes->seccomp_data == sizeof(seccomp_data));
}

// FEX copies the program while signals are open. The handler makes it allocate memory, as it has to translate new code.
TEST_CASE("Signals while seccomp reads a program") {
  constexpr size_t CodeSize = 128;
  constexpr size_t Handlers = 20'000;
  static char* Code;
  static volatile sig_atomic_t Hits;
  Code = static_cast<char*>(::mmap(nullptr, CodeSize * Handlers, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Code != MAP_FAILED);
  // Not a valid instruction, so this gets no further than the check.
  static sock_filter Invalid[60];
  std::ranges::fill(Invalid, sock_filter {.code = 0xffff, .jt = 0, .jf = 0, .k = 0});

  CHECK(ExitCode([] {
          struct sigaction Action {};
          Action.sa_flags = SA_RESTART;
          // The functions and the programs below have different sizes, for allocations of different sizes.
          Action.sa_handler = [](int) {
            if (Hits == Handlers) {
              // This signal was already pending when the timer stopped.
              return;
            }
            char* const Function = Code + CodeSize * Hits;
            const size_t NOPs = Hits % 100;
            std::memset(Function, 0x90, NOPs);
            Function[NOPs] = '\xc3'; // ret
            reinterpret_cast<void (*)()>(Function)();
            Hits = Hits + 1;
            if (Hits == Handlers) {
              const itimerval Stop {};
              ::setitimer(ITIMER_REAL, &Stop, nullptr);
            }
          };
          ::sigaction(SIGALRM, &Action, nullptr);
          ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
          const itimerval Timer {.it_interval = {.tv_sec = 0, .tv_usec = 60}, .it_value = {.tv_sec = 0, .tv_usec = 60}};
          ::setitimer(ITIMER_REAL, &Timer, nullptr);
          for (unsigned i = 0; Hits < Handlers; ++i) {
            const sock_fprog Program {.len = static_cast<uint16_t>(1 + i * 13 % std::size(Invalid)), .filter = Invalid};
            if (Install(&Program) != EINVAL) {
              return 1;
            }
          }
          return 0;
        }) == 0);
  ::munmap(Code, CodeSize * Handlers);
}
