// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FDWaitHelpers.h>

#include <catch2/catch_test_macros.hpp>

#include "../../../Source/Common/Async.h"
#include "../../../Source/Common/AsyncNet.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/socket.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
uint64_t GetThreadCpuTimeNs() {
  timespec ts {};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

size_t CountOpenFDs() {
  DIR* Dir = ::opendir("/proc/self/fd");
  REQUIRE(Dir != nullptr);
  size_t Count = 0;
  while (dirent* Entry = ::readdir(Dir)) {
    if (Entry->d_name[0] != '.') {
      ++Count;
    }
  }
  ::closedir(Dir);
  return Count;
}

std::atomic<bool> g_GotSigpipe {false};
void SigpipeHandler(int) {
  g_GotSigpipe.store(true, std::memory_order_relaxed);
}

std::atomic<int> g_Sigusr1Count {0};
void Sigusr1Handler(int) {
  g_Sigusr1Count.fetch_add(1, std::memory_order_relaxed);
}
} // namespace

TEST_CASE("fasio::tcp_socket::read_some sleeps in poll on non-blocking EAGAIN", "[fasio][power]") {
  int FDs[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, FDs) == 0);

  std::thread Writer([WriteFD = FDs[1]]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    const char Msg[] = "ok";
    (void)::write(WriteFD, Msg, 2);
  });

  fasio::tcp_socket Sock {FDs[0]};
  std::array<std::byte, 2> Buf {};
  fasio::error ec = fasio::error::invalid;

  const uint64_t CpuBefore = GetThreadCpuTimeNs();
  const size_t N = Sock.read_some(fasio::mutable_buffer {std::span {Buf}}, ec);
  const uint64_t CpuElapsedMs = (GetThreadCpuTimeNs() - CpuBefore) / 1'000'000ULL;

  Writer.join();
  ::close(FDs[0]);
  ::close(FDs[1]);

  REQUIRE(ec == fasio::error::success);
  REQUIRE(N == 2);
  CHECK(Buf[0] == std::byte {'o'});
  CHECK(Buf[1] == std::byte {'k'});
  // Must sleep in poll() rather than busy-spinning on EAGAIN for 40ms.
  CHECK(CpuElapsedMs < 15);
}

TEST_CASE("fasio::tcp_socket::write_some sleeps in poll on non-blocking EAGAIN", "[fasio][power]") {
  int FDs[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, FDs) == 0);

  int SmallBuf = 4096;
  (void)::setsockopt(FDs[0], SOL_SOCKET, SO_SNDBUF, &SmallBuf, sizeof(SmallBuf));
  (void)::setsockopt(FDs[1], SOL_SOCKET, SO_RCVBUF, &SmallBuf, sizeof(SmallBuf));

  // Fill the socket send buffer until non-blocking send returns EAGAIN.
  std::array<char, 4096> Fill {};
  while (::send(FDs[0], Fill.data(), Fill.size(), MSG_DONTWAIT | MSG_NOSIGNAL) > 0) {}
  REQUIRE((errno == EAGAIN || errno == EWOULDBLOCK));

  std::thread Reader([ReadFD = FDs[1]]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    std::array<char, 4096> Sink {};
    while (::recv(ReadFD, Sink.data(), Sink.size(), MSG_DONTWAIT) > 0) {}
  });

  fasio::tcp_socket Sock {FDs[0]};
  std::array<std::byte, 16> Payload {};
  fasio::error ec = fasio::error::invalid;

  const uint64_t CpuBefore = GetThreadCpuTimeNs();
  const size_t N = Sock.write_some(fasio::mutable_buffer {std::span {Payload}}, ec);
  const uint64_t CpuElapsedMs = (GetThreadCpuTimeNs() - CpuBefore) / 1'000'000ULL;

  Reader.join();
  ::close(FDs[0]);
  ::close(FDs[1]);

  REQUIRE(ec == fasio::error::success);
  REQUIRE(N > 0);
  CHECK(CpuElapsedMs < 15);
}

TEST_CASE("fasio::tcp_socket::write_some uses MSG_NOSIGNAL on closed peer", "[fasio]") {
  int FDs[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, FDs) == 0);
  ::close(FDs[1]);

  struct sigaction NewAct {};
  struct sigaction OldAct {};
  NewAct.sa_handler = SigpipeHandler;
  sigemptyset(&NewAct.sa_mask);
  REQUIRE(::sigaction(SIGPIPE, &NewAct, &OldAct) == 0);
  g_GotSigpipe.store(false, std::memory_order_relaxed);

  fasio::tcp_socket Sock {FDs[0]};
  std::array<std::byte, 4> Payload {};
  fasio::error ec = fasio::error::success;
  const size_t N = Sock.write_some(fasio::mutable_buffer {std::span {Payload}}, ec);
  const int SavedErrno = errno;

  ::sigaction(SIGPIPE, &OldAct, nullptr);
  ::close(FDs[0]);

  CHECK(N == 0);
  CHECK(ec == fasio::error::generic_errno);
  CHECK(SavedErrno == EPIPE);
  CHECK_FALSE(g_GotSigpipe.load(std::memory_order_relaxed));
}

TEST_CASE("fasio::tcp_socket::read_some closes unexpected or multi-FD SCM_RIGHTS", "[fasio]") {
  int FDs[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, FDs) == 0);

  int PipeFDs[2] {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_CLOEXEC) == 0);

  const size_t OpenBefore = CountOpenFDs();

  // Send 2 FDs in one SCM_RIGHTS cmsg when caller only expects 1 FD.
  char Byte = 'A';
  iovec Iov {.iov_base = &Byte, .iov_len = 1};
  alignas(cmsghdr) uint8_t AncBuf[CMSG_SPACE(sizeof(int) * 2)] {};
  msghdr Msg {};
  Msg.msg_iov = &Iov;
  Msg.msg_iovlen = 1;
  Msg.msg_control = AncBuf;
  Msg.msg_controllen = sizeof(AncBuf);
  cmsghdr* Cmsg = CMSG_FIRSTHDR(&Msg);
  Cmsg->cmsg_level = SOL_SOCKET;
  Cmsg->cmsg_type = SCM_RIGHTS;
  Cmsg->cmsg_len = CMSG_LEN(sizeof(int) * 2);
  std::memcpy(CMSG_DATA(Cmsg), PipeFDs, sizeof(PipeFDs));
  REQUIRE(::sendmsg(FDs[1], &Msg, MSG_NOSIGNAL) == 1);

  fasio::tcp_socket Sock {FDs[0]};
  std::array<std::byte, 1> RecvBuf {};
  int ReceivedFD = 12345;
  fasio::error ec = fasio::error::invalid;
  const size_t N = Sock.read_some(fasio::mutable_buffer {.Data = std::span {RecvBuf}, .FD = &ReceivedFD}, ec);

  CHECK(ec == fasio::error::success);
  CHECK(N == 1);
  CHECK(ReceivedFD == -1);
  CHECK(CountOpenFDs() == OpenBefore);

  // Send 1 FD when caller does NOT request any FD (Buffers.FD == nullopt).
  alignas(cmsghdr) uint8_t AncBuf1[CMSG_SPACE(sizeof(int))] {};
  msghdr Msg1 {};
  Msg1.msg_iov = &Iov;
  Msg1.msg_iovlen = 1;
  Msg1.msg_control = AncBuf1;
  Msg1.msg_controllen = sizeof(AncBuf1);
  cmsghdr* Cmsg1 = CMSG_FIRSTHDR(&Msg1);
  Cmsg1->cmsg_level = SOL_SOCKET;
  Cmsg1->cmsg_type = SCM_RIGHTS;
  Cmsg1->cmsg_len = CMSG_LEN(sizeof(int));
  std::memcpy(CMSG_DATA(Cmsg1), &PipeFDs[0], sizeof(int));
  REQUIRE(::sendmsg(FDs[1], &Msg1, MSG_NOSIGNAL) == 1);

  const size_t N2 = Sock.read_some(fasio::mutable_buffer {.Data = std::span {RecvBuf}}, ec);
  CHECK(ec == fasio::error::success);
  CHECK(N2 == 1);
  CHECK(CountOpenFDs() == OpenBefore);

  ::close(PipeFDs[0]);
  ::close(PipeFDs[1]);
  ::close(FDs[0]);
  ::close(FDs[1]);
}

TEST_CASE("fasio::poll_reactor::run_one expires monotonic timeout despite periodic EINTR", "[fasio][power]") {
  struct sigaction NewAct {};
  struct sigaction OldAct {};
  NewAct.sa_handler = Sigusr1Handler;
  sigemptyset(&NewAct.sa_mask);
  NewAct.sa_flags = 0; // Do not set SA_RESTART so ppoll returns EINTR.
  REQUIRE(::sigaction(SIGUSR1, &NewAct, &OldAct) == 0);
  g_Sigusr1Count.store(0, std::memory_order_relaxed);

  int PipeFDs[2] {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_CLOEXEC) == 0);

  fasio::poll_reactor Reactor;
  Reactor.bind_handler(pollfd {.fd = PipeFDs[0], .events = POLLIN, .revents = 0}, [](fasio::error) {
    return fasio::post_callback::drop;
  });

  std::atomic<bool> Done {false};
  const pthread_t MainThread = ::pthread_self();
  std::thread Signaler([&]() {
    for (int i = 0; i < 15 && !Done.load(std::memory_order_acquire); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      if (!Done.load(std::memory_order_acquire)) {
        ::pthread_kill(MainThread, SIGUSR1);
      }
    }
  });

  const auto Start = std::chrono::steady_clock::now();
  const auto Res = Reactor.run_one(std::chrono::milliseconds(50));
  const auto ElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start).count();
  Done.store(true, std::memory_order_release);

  Signaler.join();
  ::sigaction(SIGUSR1, &OldAct, nullptr);
  ::close(PipeFDs[0]);
  ::close(PipeFDs[1]);

  CHECK(Res == fasio::error::timeout);
  CHECK(g_Sigusr1Count.load(std::memory_order_relaxed) >= 1);
  // Without monotonic deadline tracking, periodic 15ms signals reset a 50ms timeout until the loop ends (~225ms+).
  CHECK(ElapsedMs < 150);
}

TEST_CASE("fasio::posix_descriptor move-assignment closes previous FD cleanly", "[fasio]") {
  int PipeA[2] {-1, -1};
  int PipeB[2] {-1, -1};
  REQUIRE(::pipe2(PipeA, O_CLOEXEC) == 0);
  REQUIRE(::pipe2(PipeB, O_CLOEXEC) == 0);

  fasio::poll_reactor Reactor;
  fasio::posix_descriptor DescA {Reactor, PipeA[0]};
  fasio::posix_descriptor DescB {Reactor, PipeB[0]};

  const int OldFD = PipeA[0];
  DescA = std::move(DescB);
  CHECK(DescA.FD == PipeB[0]);
  CHECK(DescB.FD == -1);
  // OldFD must have been closed.
  CHECK(::fcntl(OldFD, F_GETFD) == -1);
  CHECK(errno == EBADF);

  ::close(PipeA[1]);
  ::close(PipeB[1]);
}

TEST_CASE("WaitForFDEnd waits on specified non-blocking FD without spinning", "[ServerManager][power]") {
  int PipeFDs[2] {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_NONBLOCK | O_CLOEXEC) == 0);

  std::thread Closer([WriteFD = PipeFDs[1]]() {
    const char Msg[] = "hello";
    (void)::write(WriteFD, Msg, sizeof(Msg) - 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    ::close(WriteFD);
  });

  const auto WallBefore = std::chrono::steady_clock::now();
  const uint64_t CpuBefore = GetThreadCpuTimeNs();
  FEXCore::Utils::WaitForFDEnd(PipeFDs[0]);
  const uint64_t CpuElapsedMs = (GetThreadCpuTimeNs() - CpuBefore) / 1'000'000ULL;
  const auto WallElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - WallBefore).count();

  Closer.join();
  ::close(PipeFDs[0]);

  // Must actually wait for PipeFDs[0] EOF (~40ms), not immediately read STDIN_FILENO.
  CHECK(WallElapsedMs >= 30);
  // Must sleep in poll() rather than busy-spinning on EAGAIN.
  CHECK(CpuElapsedMs < 15);
}
