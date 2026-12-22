// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "../../../Source/Common/Async.h"
#include "../../../Source/Common/AsyncNet.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

TEST_CASE("fasio::mutable_buffer operator+= advances across 3+ chained chunks", "[fasio]") {
  std::array<std::byte, 4> Chunk0 {};
  std::array<std::byte, 8> Chunk1 {};
  std::array<std::byte, 12> Chunk2 {};

  for (size_t i = 0; i < Chunk2.size(); ++i) {
    Chunk2[i] = static_cast<std::byte>(0xA0 + i);
  }

  std::array<fasio::mutable_buffer, 3> Chain = {{
    {.Data = std::span {Chunk0}},
    {.Data = std::span {Chunk1}},
    {.Data = std::span {Chunk2}},
  }};

  auto Buf = fasio::Chained(Chain);
  REQUIRE(Buf.size() == 24);

  auto& Ret = (Buf += 14);
  CHECK(&Ret == &Buf);
  CHECK(Buf.size() == 10);
  REQUIRE(Buf.Data.size() == 10);
  CHECK(Buf.Data.data() == Chunk2.data() + 2);
  CHECK(Buf.Data[0] == static_cast<std::byte>(0xA2));
}

TEST_CASE("fasio::poll_reactor drops FD cleanly when callback returns post_callback::drop", "[fasio]") {
  int Pipe1[2] {-1, -1};
  int Pipe2[2] {-1, -1};
  REQUIRE(::pipe2(Pipe1, O_CLOEXEC) == 0);
  REQUIRE(::pipe2(Pipe2, O_CLOEXEC) == 0);

  fasio::poll_reactor Reactor;
  int Pipe1Calls = 0;
  int Pipe2Calls = 0;

  Reactor.bind_handler(
    pollfd {
      .fd = Pipe1[0],
      .events = POLLIN,
      .revents = 0,
    },
    [&](fasio::error ec) {
      REQUIRE(ec == fasio::error::success);
      char Byte {};
      REQUIRE(::read(Pipe1[0], &Byte, 1) == 1);
      ++Pipe1Calls;
      return fasio::post_callback::drop;
    });

  Reactor.bind_handler(
    pollfd {
      .fd = Pipe2[0],
      .events = POLLIN,
      .revents = 0,
    },
    [&](fasio::error ec) {
      REQUIRE(ec == fasio::error::success);
      char Byte {};
      REQUIRE(::read(Pipe2[0], &Byte, 1) == 1);
      ++Pipe2Calls;
      return fasio::post_callback::drop;
    });

  // Write two bytes to Pipe1 so POLLIN remains ready after the first 1-byte read.
  // After returning drop, Pipe1 must be removed so the next run_one does not crash on Pipe1.
  const char TwoBytes[2] = {'a', 'b'};
  REQUIRE(::write(Pipe1[1], TwoBytes, 2) == 2);
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  CHECK(Pipe1Calls == 1);

  const char OneByte = 'c';
  REQUIRE(::write(Pipe2[1], &OneByte, 1) == 1);
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  CHECK(Pipe1Calls == 1);
  CHECK(Pipe2Calls == 1);

  ::close(Pipe1[0]);
  ::close(Pipe1[1]);
  ::close(Pipe2[0]);
  ::close(Pipe2[1]);
}

TEST_CASE("fasio::async_read_until appends multi-chunk reads and respects tight max_size", "[fasio]") {
  int Sfds[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, Sfds) == 0);

  fasio::poll_reactor Reactor;
  fasio::tcp_socket Reader {Reactor, Sfds[0]};

  fextl::vector<std::byte> Storage;
  Storage.reserve(64);
  fasio::dynamic_vector_buffer DynBuf {.Data = Storage, .max_size = 64};

  bool Done = false;
  fasio::error FinalErr = fasio::error::invalid;
  size_t MatchPos = 0;

  fasio::async_read_until(
    Reader, DynBuf,
    [](auto Begin, auto End) {
      for (auto It = Begin; It != End; ++It) {
        if (*It == static_cast<std::byte>('\n')) {
          return std::pair {It + 1, true};
        }
      }
      return std::pair {End, false};
    },
    [&](fasio::error ec, size_t Pos) {
      Done = true;
      FinalErr = ec;
      MatchPos = Pos;
    });

  const char* Part1 = "hello ";
  const char* Part2 = "world\n";
  REQUIRE(::write(Sfds[1], Part1, strlen(Part1)) == static_cast<ssize_t>(strlen(Part1)));
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  CHECK_FALSE(Done);

  REQUIRE(::write(Sfds[1], Part2, strlen(Part2)) == static_cast<ssize_t>(strlen(Part2)));
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  REQUIRE(Done);
  CHECK(FinalErr == fasio::error::success);
  CHECK(MatchPos == 12);

  std::string Got(reinterpret_cast<const char*>(Storage.data()), Storage.size());
  CHECK(Got == "hello world\n");

  ::close(Sfds[0]);
  ::close(Sfds[1]);
}

TEST_CASE("fasio::read with FD returns eof cleanly on peer disconnect", "[fasio]") {
  int Sfds[2] {-1, -1};
  REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, Sfds) == 0);
  ::close(Sfds[1]);

  fasio::tcp_socket Sock {Sfds[0]};
  uint64_t Dummy {};
  int ReceivedFD = -1;
  fasio::mutable_buffer Buf {.Data = std::as_writable_bytes(std::span {&Dummy, 1}), .FD = &ReceivedFD};
  fasio::error ec = fasio::error::success;

  const size_t Bytes = fasio::read(Sock, Buf, ec);
  CHECK(Bytes == 0);
  CHECK(ec == fasio::error::eof);
  CHECK(ReceivedFD == -1);

  ::close(Sfds[0]);
}

TEST_CASE("fasio::tcp_acceptor bounds, move-assignment FD close, and CLOEXEC on accept/recvmsg", "[fasio]") {
  fasio::poll_reactor Reactor;

  // Oversized socket name must return nullopt with ENAMETOOLONG instead of aborting.
  std::string TooLong(sizeof(sockaddr_un::sun_path) + 8, 'x');
  errno = 0;
  auto Bad = fasio::tcp_acceptor::create(Reactor, true, TooLong);
  CHECK_FALSE(Bad.has_value());
  CHECK(errno == ENAMETOOLONG);

  // Move-assignment must close the overwritten acceptor FD.
  std::string Name1 = "fex-test-acceptor-1-" + std::to_string(::getpid());
  std::string Name2 = "fex-test-acceptor-2-" + std::to_string(::getpid());
  auto Acc1 = fasio::tcp_acceptor::create(Reactor, true, Name1);
  auto Acc2 = fasio::tcp_acceptor::create(Reactor, true, Name2);
  REQUIRE(Acc1.has_value());
  REQUIRE(Acc2.has_value());
  const int OldFD = Acc1->FD;
  *Acc1 = std::move(*Acc2);
  CHECK(::fcntl(OldFD, F_GETFD) == -1);
  CHECK(errno == EBADF);

  // Accepted sockets and received SCM_RIGHTS FDs must have FD_CLOEXEC set.
  int AcceptedFD = -1;
  Acc1->async_accept([&](fasio::error ec, std::optional<fasio::tcp_socket> Sock) {
    REQUIRE(ec == fasio::error::success);
    REQUIRE(Sock.has_value());
    AcceptedFD = Sock->FD;
    return fasio::post_callback::drop;
  });

  int ClientFD = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  REQUIRE(ClientFD >= 0);
  sockaddr_un Addr {};
  Addr.sun_family = AF_UNIX;
  Addr.sun_path[0] = '\0';
  memcpy(Addr.sun_path + 1, Name2.data(), Name2.size());
  REQUIRE(::connect(ClientFD, reinterpret_cast<sockaddr*>(&Addr), sizeof(Addr.sun_family) + 1 + Name2.size()) == 0);

  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  REQUIRE(AcceptedFD >= 0);
  CHECK((::fcntl(AcceptedFD, F_GETFD) & FD_CLOEXEC) != 0);

  // Verify SCM_RIGHTS received FD gets FD_CLOEXEC via MSG_CMSG_CLOEXEC.
  int Pipe[2] {-1, -1};
  REQUIRE(::pipe2(Pipe, O_CLOEXEC) == 0);
  fasio::tcp_socket ClientSock {ClientFD};
  fasio::tcp_socket ServerSock {AcceptedFD};
  uint32_t Ping = 0x12345678;
  fasio::error ec = fasio::error::invalid;
  fasio::mutable_buffer SendBuf {.Data = std::as_writable_bytes(std::span {&Ping, 1}), .FD = &Pipe[0]};
  REQUIRE(fasio::write(ClientSock, SendBuf, ec) == sizeof(Ping));
  REQUIRE(ec == fasio::error::success);

  uint32_t Pong = 0;
  int GotFD = -1;
  fasio::mutable_buffer RecvBuf {.Data = std::as_writable_bytes(std::span {&Pong, 1}), .FD = &GotFD};
  REQUIRE(fasio::read(ServerSock, RecvBuf, ec) == sizeof(Pong));
  REQUIRE(ec == fasio::error::success);
  CHECK(Pong == Ping);
  REQUIRE(GotFD >= 0);
  CHECK((::fcntl(GotFD, F_GETFD) & FD_CLOEXEC) != 0);

  ::close(GotFD);
  ::close(Pipe[0]);
  ::close(Pipe[1]);
  ::close(AcceptedFD);
  ::close(ClientFD);
}

TEST_CASE("fasio::poll_reactor stop_async is safe before enable_async_stop and idempotent", "[fasio]") {
  fasio::poll_reactor Reactor;

  // Calling stop_async before enable_async_stop must be a safe no-op (no abort).
  Reactor.stop_async();
  Reactor.stop_async();
  CHECK_FALSE(Reactor.stopped());

  REQUIRE(Reactor.enable_async_stop());

  // First stop_async closes the write end; repeated calls must be idempotent no-ops
  // and must not double-close an unrelated FD that might reuse the same descriptor number.
  Reactor.stop_async();
  int GuardPipe[2] {-1, -1};
  REQUIRE(::pipe2(GuardPipe, O_CLOEXEC) == 0);
  Reactor.stop_async();
  Reactor.stop_async();
  CHECK(::fcntl(GuardPipe[0], F_GETFD) != -1);
  CHECK(::fcntl(GuardPipe[1], F_GETFD) != -1);

  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  CHECK(Reactor.stopped());

  ::close(GuardPipe[0]);
  ::close(GuardPipe[1]);
}

TEST_CASE("fasio::poll_reactor cancel unregisters FD before close and preserves replacement client", "[fasio]") {
  fasio::poll_reactor Reactor;

  // 1. Cancel outside dispatch before closing FD: must not fire POLLNVAL or callback,
  //    even if a newly opened FD reuses the same descriptor number.
  int Pipe1[2] {-1, -1};
  REQUIRE(::pipe2(Pipe1, O_CLOEXEC) == 0);
  int StaleCalls = 0;
  Reactor.bind_handler(
    pollfd {.fd = Pipe1[0], .events = POLLIN, .revents = 0},
    [&](fasio::error) {
      ++StaleCalls;
      return fasio::post_callback::drop;
    });

  // Flush queued insert into PollFDs with a short timeout.
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {1}) == fasio::error::timeout);

  Reactor.cancel(Pipe1[0]);
  ::close(Pipe1[0]);
  ::close(Pipe1[1]);

  int PipeReuse[2] {-1, -1};
  REQUIRE(::pipe2(PipeReuse, O_CLOEXEC) == 0);
  const char Ping = 'x';
  REQUIRE(::write(PipeReuse[1], &Ping, 1) == 1);
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {5}) == fasio::error::timeout);
  CHECK(StaleCalls == 0);
  ::close(PipeReuse[0]);
  ::close(PipeReuse[1]);

  // 2. Cancel inside an accept callback when client 2 replaces client 1 while client 1
  //    also has pending readiness in the same ppoll() batch.
  std::string SockName = "fex-test-cancel-replace-" + std::to_string(::getpid());
  auto Acceptor = fasio::tcp_acceptor::create(Reactor, true, SockName);
  REQUIRE(Acceptor.has_value());

  std::optional<fasio::tcp_socket> ActiveClient;
  uint64_t ActiveGen = 0;
  fextl::vector<std::byte> RecvBuf;
  RecvBuf.reserve(64);
  int Client1Callbacks = 0;
  int Client2Callbacks = 0;
  std::string Client2Message;

  auto ArmRead = [&](uint64_t Gen) {
    fasio::async_read_until(
      *ActiveClient, fasio::dynamic_vector_buffer {RecvBuf},
      [](auto Begin, auto End) {
        for (auto It = Begin; It != End; ++It) {
          if (*It == static_cast<std::byte>('\n')) {
            return std::pair {It + 1, true};
          }
        }
        return std::pair {End, false};
      },
      [&, Gen](fasio::error ec, size_t Bytes) {
        if (Gen == 1) {
          ++Client1Callbacks;
        } else if (Gen == 2) {
          ++Client2Callbacks;
          if (ec == fasio::error::success && Bytes <= RecvBuf.size()) {
            Client2Message.assign(reinterpret_cast<const char*>(RecvBuf.data()), Bytes);
          }
        }
        // Stale generation guard: must never close a newer client socket.
        if (Gen != ActiveGen) {
          return;
        }
        if (ec != fasio::error::success && ActiveClient) {
          Reactor.cancel(ActiveClient->FD);
          ::close(ActiveClient->FD);
          ActiveClient.reset();
          ++ActiveGen;
        }
      });
  };

  Acceptor->async_accept([&](fasio::error ec, std::optional<fasio::tcp_socket> Socket) {
    REQUIRE(ec == fasio::error::success);
    REQUIRE(Socket.has_value());
    if (ActiveClient) {
      Reactor.cancel(ActiveClient->FD);
      ::close(ActiveClient->FD);
      ActiveClient.reset();
    }
    ActiveClient.emplace(*std::move(Socket));
    RecvBuf.clear();
    const uint64_t Gen = ++ActiveGen;
    ArmRead(Gen);
    return fasio::post_callback::repeat;
  });

  auto ConnectPeer = [&]() {
    int FD = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    REQUIRE(FD >= 0);
    sockaddr_un Addr {};
    Addr.sun_family = AF_UNIX;
    Addr.sun_path[0] = '\0';
    memcpy(Addr.sun_path + 1, SockName.data(), SockName.size());
    REQUIRE(::connect(FD, reinterpret_cast<sockaddr*>(&Addr), sizeof(Addr.sun_family) + 1 + SockName.size()) == 0);
    return FD;
  };

  // Connect client 1 and accept it.
  int Peer1 = ConnectPeer();
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  REQUIRE(ActiveClient.has_value());
  CHECK(ActiveGen == 1);

  // Flush client 1's read registration into PollFDs.
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {5}) == fasio::error::timeout);

  // Simultaneously connect client 2 AND close Peer1 (triggering POLLIN|POLLHUP on client 1)
  // so both Acceptor and client 1 are ready in the same ppoll() batch.
  int Peer2 = ConnectPeer();
  ::close(Peer1);
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  REQUIRE(ActiveClient.has_value());
  CHECK(ActiveGen == 2);
  CHECK(Client1Callbacks == 0);

  // Client 2 must still be alive and able to deliver packets cleanly.
  const char* Msg = "hello-client-2\n";
  REQUIRE(::write(Peer2, Msg, strlen(Msg)) == static_cast<ssize_t>(strlen(Msg)));
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  CHECK(Client1Callbacks == 0);
  CHECK(Client2Callbacks == 1);
  CHECK(Client2Message == "hello-client-2\n");
  REQUIRE(ActiveClient.has_value());

  Reactor.cancel(ActiveClient->FD);
  ::close(ActiveClient->FD);
  ActiveClient.reset();
  Reactor.cancel(Acceptor->FD);
  ::close(Peer2);
}

TEST_CASE("fasio::poll_reactor cancel and rebind same FD during dispatch preserves new handler", "[fasio]") {
  int Pipe1[2] {-1, -1};
  int Pipe2[2] {-1, -1};
  REQUIRE(::pipe2(Pipe1, O_CLOEXEC) == 0);
  REQUIRE(::pipe2(Pipe2, O_CLOEXEC) == 0);

  fasio::poll_reactor Reactor;
  int OldTargetCalls = 0;
  int NewTargetCalls = 0;

  Reactor.bind_handler(
    pollfd {.fd = Pipe1[0], .events = POLLIN, .revents = 0},
    [&](fasio::error ec) {
      REQUIRE(ec == fasio::error::success);
      char Byte {};
      REQUIRE(::read(Pipe1[0], &Byte, 1) == 1);

      // Cancel Pipe2[0] and immediately rebind a fresh handler for Pipe2[0] in the same dispatch.
      Reactor.cancel(Pipe2[0]);
      Reactor.bind_handler(
        pollfd {.fd = Pipe2[0], .events = POLLIN, .revents = 0},
        [&](fasio::error ec2) {
          REQUIRE(ec2 == fasio::error::success);
          char Byte2 {};
          REQUIRE(::read(Pipe2[0], &Byte2, 1) == 1);
          ++NewTargetCalls;
          return fasio::post_callback::drop;
        });
      return fasio::post_callback::drop;
    });

  Reactor.bind_handler(
    pollfd {.fd = Pipe2[0], .events = POLLIN, .revents = 0},
    [&](fasio::error) {
      ++OldTargetCalls;
      return fasio::post_callback::drop;
    });

  // Flush both FDs into PollFDs.
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {5}) == fasio::error::timeout);

  // Trigger Pipe1[0] and Pipe2[0] together: Pipe1's callback cancels Pipe2's old handler
  // and binds a new handler for Pipe2[0]. Old handler must not fire; new handler must fire next.
  const char Byte = 'a';
  REQUIRE(::write(Pipe1[1], &Byte, 1) == 1);
  REQUIRE(::write(Pipe2[1], &Byte, 1) == 1);
  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  CHECK(OldTargetCalls == 0);
  CHECK(NewTargetCalls == 0);

  REQUIRE(Reactor.run_one(std::chrono::milliseconds {500}) == fasio::error::success);
  CHECK(OldTargetCalls == 0);
  CHECK(NewTargetCalls == 1);

  ::close(Pipe1[0]);
  ::close(Pipe1[1]);
  ::close(Pipe2[0]);
  ::close(Pipe2[1]);
}
