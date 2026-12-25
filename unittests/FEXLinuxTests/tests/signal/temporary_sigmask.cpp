// ppoll, pselect, epoll_pwait and sigsuspend wait with another signal mask. A signal that only this mask lets through must run its
// handler before they return, with that mask, and afterwards the thread has its own mask again.

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <iterator>
#include <poll.h>
#include <sys/epoll.h>
#include <sys/select.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>

static volatile sig_atomic_t Handled, HandledInWait, InWait;
static sigset_t MaskInHandler;

static void Handler(int) {
  Handled = Handled + 1;
  HandledInWait = HandledInWait + InWait;
  sigprocmask(SIG_BLOCK, nullptr, &MaskInHandler);
}

static sigset_t SetOf(int A, int B = 0) {
  sigset_t Set;
  sigemptyset(&Set);
  sigaddset(&Set, A);
  if (B) {
    sigaddset(&Set, B);
  }
  return Set;
}

static bool Blocked(int Signal) {
  sigset_t Set;
  sigprocmask(SIG_BLOCK, nullptr, &Set);
  return sigismember(&Set, Signal) == 1;
}

struct Pipe {
  Pipe() {
    REQUIRE(pipe(FD) == 0);
    Epoll = epoll_create1(0);
    epoll_event Event {};
    Event.events = EPOLLIN;
    REQUIRE(epoll_ctl(Epoll, EPOLL_CTL_ADD, FD[0], &Event) == 0);
  }
  ~Pipe() {
    close(FD[0]);
    close(FD[1]);
    close(Epoll);
  }
  int FD[2];
  int Epoll;
};

using WaitFunction = int (*)(const Pipe&, int Milliseconds, const sigset_t* Mask);

static int WaitPPoll(const Pipe& P, int Milliseconds, const sigset_t* Mask) {
  struct pollfd FD {P.FD[0], POLLIN, 0};
  const struct timespec Timeout {Milliseconds / 1000, Milliseconds % 1000 * 1'000'000};
  return ppoll(&FD, 1, &Timeout, Mask);
}

static int WaitPSelect(const Pipe& P, int Milliseconds, const sigset_t* Mask) {
  fd_set Set;
  FD_ZERO(&Set);
  FD_SET(P.FD[0], &Set);
  const struct timespec Timeout {Milliseconds / 1000, Milliseconds % 1000 * 1'000'000};
  return pselect(P.FD[0] + 1, &Set, nullptr, nullptr, &Timeout, Mask);
}

static int WaitEPoll(const Pipe& P, int Milliseconds, const sigset_t* Mask) {
  epoll_event Event;
  return epoll_pwait(P.Epoll, &Event, 1, Milliseconds, Mask);
}

static constexpr WaitFunction Waits[] = {WaitPPoll, WaitPSelect, WaitEPoll};

static void Reset() {
  struct sigaction Act {};
  Act.sa_handler = Handler;
  sigaction(SIGUSR1, &Act, nullptr);
  sigaction(SIGUSR2, &Act, nullptr);
  sigaction(SIGALRM, &Act, nullptr);
  const auto Set = SetOf(SIGUSR1, SIGUSR2);
  sigprocmask(SIG_SETMASK, &Set, nullptr);
  Handled = 0;
  HandledInWait = 0;
  InWait = 0;
  sigemptyset(&MaskInHandler);
}

static int DoWait(WaitFunction Wait, const Pipe& P, int Milliseconds, const sigset_t* Mask) {
  InWait = 1;
  const int Result = Wait(P, Milliseconds, Mask);
  const int Error = errno;
  InWait = 0;
  errno = Error;
  return Result;
}

TEST_CASE("Temporary mask: a pending signal runs its handler") {
  for (size_t i = 0; i < std::size(Waits); ++i) {
    INFO("system call " << i);
    Pipe P;
    Reset();
    const auto Mask = SetOf(SIGWINCH);
    for (int Pass = 1; Pass <= 50; ++Pass) {
      raise(SIGUSR1);
      REQUIRE(Handled == Pass - 1);
      const int Result = DoWait(Waits[i], P, 2000, &Mask);
      REQUIRE(Result == -1);
      REQUIRE(errno == EINTR);
      REQUIRE(HandledInWait == Pass);
    }
    // The handler ran with the temporary mask and its own signal.
    CHECK(sigismember(&MaskInHandler, SIGUSR1) == 1);
    CHECK(sigismember(&MaskInHandler, SIGUSR2) == 0);
    CHECK(sigismember(&MaskInHandler, SIGWINCH) == 1);
    CHECK(Blocked(SIGUSR1));
    CHECK(Blocked(SIGUSR2));
    CHECK(!Blocked(SIGWINCH));
    // Nothing is left over.
    CHECK(DoWait(Waits[i], P, 0, &Mask) == 0);
    CHECK(Handled == 50);
  }
}

TEST_CASE("Temporary mask: a signal that arrives during the wait runs its handler") {
  for (size_t i = 0; i < std::size(Waits); ++i) {
    INFO("system call " << i);
    Pipe P;
    Reset();
    const auto Alarm = SetOf(SIGALRM);
    sigprocmask(SIG_BLOCK, &Alarm, nullptr);
    sigset_t Empty;
    sigemptyset(&Empty);
    const struct itimerval Once {{0, 0}, {0, 20'000}};
    setitimer(ITIMER_REAL, &Once, nullptr);
    CHECK(DoWait(Waits[i], P, 5000, &Empty) == -1);
    CHECK(errno == EINTR);
    CHECK(HandledInWait == 1);
    CHECK(Blocked(SIGALRM));
  }
}

TEST_CASE("Temporary mask: it can block more as well") {
  for (size_t i = 0; i < std::size(Waits); ++i) {
    INFO("system call " << i);
    Pipe P;
    Reset();
    const auto Mask = SetOf(SIGALRM);
    const struct itimerval Once {{0, 0}, {0, 10'000}};
    setitimer(ITIMER_REAL, &Once, nullptr);
    // Not interrupted. The handler runs once the thread has its own mask again, on the way out of the system call.
    CHECK(DoWait(Waits[i], P, 100, &Mask) == 0);
    CHECK(Handled == 1);
    CHECK(!Blocked(SIGALRM));
    CHECK(Blocked(SIGUSR1));
  }
}

TEST_CASE("Temporary mask: a ready descriptor comes first") {
  for (size_t i = 0; i < std::size(Waits); ++i) {
    INFO("system call " << i);
    Pipe P;
    Reset();
    sigset_t Empty;
    sigemptyset(&Empty);
    REQUIRE(write(P.FD[1], "x", 1) == 1);
    raise(SIGUSR1);
    CHECK(DoWait(Waits[i], P, 2000, &Empty) == 1);
    CHECK(Handled == 0);
    CHECK(Blocked(SIGUSR1));
    // Still pending.
    const auto Set = SetOf(SIGUSR1);
    sigprocmask(SIG_UNBLOCK, &Set, nullptr);
    CHECK(Handled == 1);
    // Without a mask.
    CHECK(DoWait(Waits[i], P, 2000, nullptr) == 1);
  }
}

TEST_CASE("Temporary mask: sigsuspend") {
  Reset();
  const auto Mask = SetOf(SIGWINCH);
  for (int Pass = 1; Pass <= 50; ++Pass) {
    raise(SIGUSR1);
    REQUIRE(sigsuspend(&Mask) == -1);
    REQUIRE(errno == EINTR);
    REQUIRE(Handled == Pass);
  }
  CHECK(sigismember(&MaskInHandler, SIGUSR2) == 0);
  CHECK(sigismember(&MaskInHandler, SIGWINCH) == 1);
  CHECK(Blocked(SIGUSR1));
  CHECK(Blocked(SIGUSR2));
  CHECK(!Blocked(SIGWINCH));
}

#ifdef __x86_64__
TEST_CASE("Temporary mask: bad arguments") {
  Reset();
  const struct timespec Timeout {0, 0};
  uint64_t Mask {};
  auto Bad = reinterpret_cast<const uint64_t*>(8);
  CHECK(syscall(SYS_ppoll, nullptr, 0, &Timeout, Bad, 8) == -1);
  CHECK(errno == EFAULT);
  CHECK(syscall(SYS_ppoll, nullptr, 0, &Timeout, &Mask, 4) == -1);
  CHECK(errno == EINVAL);
  // The size doesn't matter without a mask.
  CHECK(syscall(SYS_ppoll, nullptr, 0, &Timeout, nullptr, 4) == 0);

  struct {
    const void* Set;
    size_t Size;
  } Pack {Bad, 8};
  CHECK(syscall(SYS_pselect6, 0, nullptr, nullptr, nullptr, &Timeout, &Pack) == -1);
  CHECK(errno == EFAULT);
  CHECK(syscall(SYS_pselect6, 0, nullptr, nullptr, nullptr, &Timeout, Bad) == -1);
  CHECK(errno == EFAULT);
  Pack = {&Mask, 4};
  CHECK(syscall(SYS_pselect6, 0, nullptr, nullptr, nullptr, &Timeout, &Pack) == -1);
  CHECK(errno == EINVAL);
  Pack = {nullptr, 4};
  CHECK(syscall(SYS_pselect6, 0, nullptr, nullptr, nullptr, &Timeout, &Pack) == 0);
  CHECK(Blocked(SIGUSR1));
}
#endif
