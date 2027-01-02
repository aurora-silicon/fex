#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

// If the time that is left can't be stored, the program only gets an error, so FEX closes the file descriptors that came with the messages.
// Linux returns the same error but leaves them open, so this test is disabled on the host.

namespace {
struct Time64 {
  int64_t Sec;
  uint32_t Nsec;
  uint32_t Padding;
};
static_assert(sizeof(Time64) == 16);

template<typename... Args>
int Call(long Number, Args... args) {
  return ::syscall(Number, args...) == -1 ? -errno : 0;
}

// 100 seconds, in memory that can't be written
Time64* ReadOnlyTime() {
  auto Time = static_cast<Time64*>(::mmap(nullptr, 64 * 1024, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Time != MAP_FAILED);
  *Time = {100, 0, 0xdeadbeef};
  REQUIRE(::mprotect(Time, 64 * 1024, PROT_READ) == 0);
  return Time;
}
} // namespace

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
