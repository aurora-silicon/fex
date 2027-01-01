#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <linux/futex.h>
#include <mqueue.h>
#include <poll.h>
#include <sys/epoll.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/sem.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <unistd.h>

// The calls that take 64-bit times. The last 4 bytes of the kernel's structure are padding, and programs don't have to set them.

namespace {
struct Time64 {
  int64_t Sec;
  uint32_t Nsec;
  uint32_t Padding;
};
static_assert(sizeof(Time64) == 16);

constexpr uint32_t Paddings[] = {0, 1, 0xdeadbeef};
constexpr uint32_t Millisecond = 1'000'000;

template<typename... Args>
int Call(long Number, Args... args) {
  return ::syscall(Number, args...) == -1 ? -errno : 0;
}

const void* Unreadable() {
  static void* Memory = ::mmap(nullptr, 64 * 1024, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Memory != MAP_FAILED);
  return Memory;
}

// 100 seconds, in memory that can't be written
Time64* ReadOnlyTime() {
  auto Time = static_cast<Time64*>(::mmap(nullptr, 64 * 1024, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Time != MAP_FAILED);
  *Time = {100, 0, 0xdeadbeef};
  REQUIRE(::mprotect(Time, 64 * 1024, PROT_READ) == 0);
  return Time;
}

// Func makes the call with the given time. A valid one has to give Expected with any padding.
template<typename F>
void Check(int Expected, F Func, int64_t Sec = 0) {
  for (uint32_t Padding : Paddings) {
    CAPTURE(Padding);
    Time64 Time {Sec, Millisecond, Padding};
    CHECK(Func(&Time) == Expected);
    Time = {Sec, 1'000'000'000, Padding};
    CHECK(Func(&Time) == -EINVAL);
    Time = {Sec, 0xffff'ffff, Padding};
    CHECK(Func(&Time) == -EINVAL);
  }
  CHECK(Func(Unreadable()) == -EFAULT);
}
} // namespace

TEST_CASE("clock_nanosleep_time64") {
  Check(0, [](const void* Time) { return Call(SYS_clock_nanosleep_time64, CLOCK_MONOTONIC, 0, Time, nullptr); });
  // The clock is checked first
  CHECK(Call(SYS_clock_nanosleep_time64, 12345, 0, Unreadable(), nullptr) == -EINVAL);
  CHECK(Call(SYS_clock_nanosleep_time64, CLOCK_MONOTONIC, 0, nullptr, nullptr) == -EFAULT);
}

TEST_CASE("clock_settime64") {
  if (::geteuid() == 0) {
    SKIP("would set the clock");
  }
  Check(-EPERM, [](const void* Time) { return Call(SYS_clock_settime64, CLOCK_REALTIME, Time); }, ::time(nullptr));
}

TEST_CASE("ppoll_time64") {
  Check(0, [](const void* Time) { return Call(SYS_ppoll_time64, nullptr, 0, Time, nullptr, 8); });

  // Something is ready at once, and the kernel stores the time that is left
  int Pipe[2];
  REQUIRE(::pipe(Pipe) == 0);
  pollfd FD {.fd = Pipe[1], .events = POLLOUT, .revents = 0};
  Time64 Time {100, 0, 0xdeadbeef};
  CHECK(::syscall(SYS_ppoll_time64, &FD, 1, &Time, nullptr, 8) == 1);
  CHECK(Time.Sec <= 100);
  CHECK(Time.Nsec < 1'000'000'000);
  CHECK(Time.Padding == 0);

  // Without a time
  CHECK(::syscall(SYS_ppoll_time64, &FD, 1, nullptr, nullptr, 8) == 1);

  // The time that is left can't be stored
  const Time64* ReadOnly = ReadOnlyTime();
  CHECK(::syscall(SYS_ppoll_time64, &FD, 1, ReadOnly, nullptr, 8) == 1);
  CHECK(ReadOnly->Sec == 100);
}

TEST_CASE("pselect6_time64") {
  Check(0, [](const void* Time) { return Call(SYS_pselect6_time64, 0, nullptr, nullptr, nullptr, Time, nullptr); });
}

TEST_CASE("epoll_pwait2") {
  const int FD = ::epoll_create1(0);
  REQUIRE(FD != -1);
  epoll_event Event {};
  Check(0, [&](const void* Time) { return Call(SYS_epoll_pwait2, FD, &Event, 1, Time, nullptr, 8); });
}

TEST_CASE("futex_time64") {
  uint32_t Word {};
  Check(-ETIMEDOUT, [&](const void* Time) { return Call(SYS_futex_time64, &Word, FUTEX_WAIT_PRIVATE, 0, Time, nullptr, 0); });
  // A point in time that has passed
  Check(
    -ETIMEDOUT,
    [&](const void* Time) { return Call(SYS_futex_time64, &Word, FUTEX_WAIT_BITSET_PRIVATE, 0, Time, nullptr, FUTEX_BITSET_MATCH_ANY); }, 0);
  CHECK(Call(SYS_futex_time64, &Word, FUTEX_WAIT_PRIVATE, 1, nullptr, nullptr, 0) == -EAGAIN);

  // For others this argument is a number or nothing
  uint32_t Word2 {};
  CHECK(Call(SYS_futex_time64, &Word, FUTEX_WAKE_PRIVATE, 1, 1, nullptr, 0) == 0);
  CHECK(Call(SYS_futex_time64, &Word, FUTEX_CMP_REQUEUE_PRIVATE, 1, 1, &Word2, 0) == 0);
  CHECK(Call(SYS_futex_time64, &Word, FUTEX_CMP_REQUEUE_PRIVATE, 1, -1, &Word2, 0) == -EINVAL);
}

TEST_CASE("futex_waitv and futex_wait") {
  constexpr uint32_t Flags = 2 /* 32 bits */ | FUTEX_PRIVATE_FLAG;
  constexpr long WaitV = 449;
  constexpr long Wait = 455;
  uint32_t Word {};
  struct {
    uint64_t Value, Address;
    uint32_t Flags, Reserved;
  } Waiter {0, reinterpret_cast<uintptr_t>(&Word), Flags, 0};

  if (Call(WaitV, nullptr, 0, 0, nullptr, 0) != -ENOSYS) {
    Check(-ETIMEDOUT, [&](const void* Time) { return Call(WaitV, &Waiter, 1, 0, Time, CLOCK_MONOTONIC); });
  }
  if (Call(Wait, nullptr, 0, 0, 0, nullptr, 0) != -ENOSYS) {
    Check(-ETIMEDOUT, [&](const void* Time) { return Call(Wait, &Word, 0, ~0U, Flags, Time, CLOCK_MONOTONIC); });
  }
}

TEST_CASE("rt_sigtimedwait_time64") {
  const uint64_t Set = 1ULL << (SIGUSR1 - 1);
  Check(-EAGAIN, [&](const void* Time) { return Call(SYS_rt_sigtimedwait_time64, &Set, nullptr, Time, 8); });
}

TEST_CASE("semtimedop_time64") {
  const int ID = ::semget(IPC_PRIVATE, 1, 0600);
  if (ID == -1 && errno == ENOSYS) {
    SKIP("no semaphores");
  }
  REQUIRE(ID != -1);
  sembuf Operation {.sem_num = 0, .sem_op = -1, .sem_flg = 0};
  Check(-EAGAIN, [&](const void* Time) { return Call(SYS_semtimedop_time64, ID, &Operation, 1, Time); });
  ::semctl(ID, 0, IPC_RMID);
}

TEST_CASE("mq_timedsend_time64 and mq_timedreceive_time64") {
  char Name[64];
  snprintf(Name, sizeof(Name), "/fex_time64_%d", ::getpid());
  mq_attr Attributes {};
  Attributes.mq_maxmsg = 1;
  Attributes.mq_msgsize = 1;
  const mqd_t Queue = ::mq_open(Name, O_RDWR | O_CREAT | O_EXCL, 0600, &Attributes);
  if (Queue == -1) {
    SKIP("no message queues");
  }
  ::mq_unlink(Name);

  // Points in time that have passed. First the queue is empty and then full.
  char Message {};
  Check(-ETIMEDOUT, [&](const void* Time) { return Call(SYS_mq_timedreceive_time64, Queue, &Message, 1, nullptr, Time); });
  REQUIRE(Call(SYS_mq_timedsend_time64, Queue, &Message, 1, 0, nullptr) == 0);
  Check(-ETIMEDOUT, [&](const void* Time) { return Call(SYS_mq_timedsend_time64, Queue, &Message, 1, 0, Time); });
  ::mq_close(Queue);
}

TEST_CASE("recvmmsg_time64") {
  int Sockets[2];
  REQUIRE(::socketpair(AF_UNIX, SOCK_DGRAM, 0, Sockets) == 0);
  char Data {};
  iovec Vector {.iov_base = &Data, .iov_len = 1};
  mmsghdr Message {};
  Message.msg_hdr.msg_iov = &Vector;
  Message.msg_hdr.msg_iovlen = 1;

  for (uint32_t Padding : Paddings) {
    CAPTURE(Padding);
    REQUIRE(::send(Sockets[0], "a", 1, 0) == 1);
    Time64 Time {100, 0, Padding};
    CHECK(::syscall(SYS_recvmmsg_time64, Sockets[1], &Message, 1, 0, &Time) == 1);
    CHECK(Data == 'a');
    // The time that is left
    CHECK(Time.Sec <= 100);
    CHECK(Time.Padding == 0);
  }

  // Nothing is received, so nothing is stored
  Time64 Time {100, 0, 0xdeadbeef};
  CHECK(Call(SYS_recvmmsg_time64, Sockets[1], &Message, 1, MSG_DONTWAIT, &Time) == -EAGAIN);
  CHECK(Time.Sec == 100);
  CHECK(Time.Padding == 0xdeadbeef);
  CHECK(Call(SYS_recvmmsg_time64, Sockets[1], &Message, 1, MSG_DONTWAIT, Unreadable()) == -EFAULT);
}

// If the time that is left can't be stored, the program only gets an error, so FEX closes the file descriptors that came with the messages.
// Linux returns the same error but leaves them open, so this one fails without FEX.
TEST_CASE("recvmmsg_time64 - received file descriptors") {
  int Sockets[2];
  REQUIRE(::socketpair(AF_UNIX, SOCK_DGRAM, 0, Sockets) == 0);

  for (const bool Writable : {true, false}) {
    CAPTURE(Writable);
    int Pipe[2];
    REQUIRE(::pipe2(Pipe, O_NONBLOCK) == 0);

    char Data = 'a';
    iovec Vector {.iov_base = &Data, .iov_len = 1};
    alignas(cmsghdr) uint8_t Control[CMSG_SPACE(sizeof(int))] {};
    mmsghdr Message {};
    Message.msg_hdr.msg_iov = &Vector;
    Message.msg_hdr.msg_iovlen = 1;
    Message.msg_hdr.msg_control = Control;
    Message.msg_hdr.msg_controllen = sizeof(Control);
    cmsghdr* Header = CMSG_FIRSTHDR(&Message.msg_hdr);
    Header->cmsg_level = SOL_SOCKET;
    Header->cmsg_type = SCM_RIGHTS;
    Header->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(Header), &Pipe[1], sizeof(int));
    REQUIRE(::sendmsg(Sockets[0], &Message.msg_hdr, 0) == 1);
    REQUIRE(::close(Pipe[1]) == 0);

    // The message has the only write end now. The read end sees the end of the file as soon as nobody has it.
    char Byte;
    REQUIRE(::read(Pipe[0], &Byte, 1) == -1);

    if (Writable) {
      Time64 Time {100, 0, 0xdeadbeef};
      REQUIRE(::syscall(SYS_recvmmsg_time64, Sockets[1], &Message, 1, 0, &Time) == 1);
      CHECK(Time.Padding == 0);
      CHECK(::read(Pipe[0], &Byte, 1) == -1);
      int Received;
      memcpy(&Received, CMSG_DATA(Header), sizeof(int));
      CHECK(::close(Received) == 0);
    } else {
      CHECK(Call(SYS_recvmmsg_time64, Sockets[1], &Message, 1, 0, ReadOnlyTime()) == -EFAULT);
    }
    CHECK(::read(Pipe[0], &Byte, 1) == 0);
    ::close(Pipe[0]);
  }
}

TEST_CASE("timerfd_settime64 and timer_settime64") {
  const int FD = ::timerfd_create(CLOCK_MONOTONIC, 0);
  REQUIRE(FD != -1);
  sigevent Event {};
  Event.sigev_notify = SIGEV_NONE;
  int Timer {};
  REQUIRE(Call(SYS_timer_create, CLOCK_MONOTONIC, &Event, &Timer) == 0);

  for (uint32_t Padding : Paddings) {
    CAPTURE(Padding);
    // The interval and the first time
    const Time64 New[2] = {{200, 5, Padding}, {100, 5, Padding}};
    Time64 Now[2] {};
    CHECK(Call(SYS_timerfd_settime64, FD, 0, New, nullptr) == 0);
    CHECK(Call(SYS_timerfd_gettime64, FD, Now) == 0);
    CHECK(Now[0].Sec == 200);
    CHECK(Now[0].Nsec == 5);
    CHECK((Now[1].Sec == 99 || Now[1].Sec == 100));

    Now[0] = Now[1] = {};
    CHECK(Call(SYS_timer_settime64, Timer, 0, New, nullptr) == 0);
    CHECK(Call(SYS_timer_gettime64, Timer, Now) == 0);
    CHECK(Now[0].Sec == 200);
    CHECK((Now[1].Sec == 99 || Now[1].Sec == 100));
  }

  CHECK(Call(SYS_timerfd_settime64, FD, 0, Unreadable(), nullptr) == -EFAULT);
  CHECK(Call(SYS_timer_settime64, Timer, 0, Unreadable(), nullptr) == -EFAULT);
  CHECK(Call(SYS_timerfd_settime64, FD, 0, nullptr, nullptr) == -EFAULT);
  CHECK(Call(SYS_timer_settime64, Timer, 0, nullptr, nullptr) == -EINVAL);
}

TEST_CASE("utimensat_time64") {
  char Name[] = "/tmp/fex_time64_XXXXXX";
  const int FD = ::mkstemp(Name);
  REQUIRE(FD != -1);
  ::unlink(Name);

  for (uint32_t Padding : Paddings) {
    CAPTURE(Padding);
    struct stat Stat {};
    Time64 Times[2] = {{1000, 5, Padding}, {2000, 6, Padding}};
    CHECK(Call(SYS_utimensat_time64, FD, nullptr, Times, 0) == 0);
    REQUIRE(::fstat(FD, &Stat) == 0);
    CHECK(Stat.st_atim.tv_sec == 1000);
    CHECK(Stat.st_mtim.tv_sec == 2000);
    CHECK(Stat.st_mtim.tv_nsec == 6);

    Times[0] = {0, UTIME_OMIT, Padding};
    Times[1] = {0, UTIME_NOW, Padding};
    CHECK(Call(SYS_utimensat_time64, FD, nullptr, Times, 0) == 0);
    REQUIRE(::fstat(FD, &Stat) == 0);
    CHECK(Stat.st_atim.tv_sec == 1000);
    CHECK(std::abs(Stat.st_mtim.tv_sec - ::time(nullptr)) < 100);
  }
  CHECK(Call(SYS_utimensat_time64, FD, nullptr, Unreadable(), 0) == -EFAULT);
  CHECK(Call(SYS_utimensat_time64, FD, nullptr, nullptr, 0) == 0);
  ::close(FD);
}
