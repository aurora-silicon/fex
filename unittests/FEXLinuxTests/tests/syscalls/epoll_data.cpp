// The kernel gives back all 64 bits of the data of an event, also to 32-bit programs. Go keeps a pointer in the upper half there.

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <sys/epoll.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr size_t SigsetSize = 8;

struct Timespec64 {
  int64_t Seconds;
  int64_t Nanoseconds;
};

using WaitFn = long (*)(int, epoll_event*, int);

long Wait(int FD, epoll_event* Events, int Count) {
  return ::syscall(SYS_epoll_wait, FD, Events, Count, 0);
}

long PWait(int FD, epoll_event* Events, int Count) {
  return ::syscall(SYS_epoll_pwait, FD, Events, Count, 0, nullptr, SigsetSize);
}

long PWait2(int FD, epoll_event* Events, int Count) {
  const Timespec64 Timeout {};
  return ::syscall(SYS_epoll_pwait2, FD, Events, Count, &Timeout, nullptr, SigsetSize);
}

// Two pipes that are ready to be read. The halves of the data differ in every byte.
struct ReadyPipes {
  static constexpr uint64_t Data[2] = {0x1122'3344'5566'7788ULL, 0xFFEE'DDCC'BBAA'9900ULL};
  int FD = epoll_create1(0);
  int Pipes[2][2] {};

  ReadyPipes() {
    REQUIRE(FD != -1);
    for (size_t i = 0; i < 2; ++i) {
      REQUIRE(pipe(Pipes[i]) == 0);
      REQUIRE(write(Pipes[i][1], "x", 1) == 1);
      epoll_event Event {};
      Event.events = EPOLLIN;
      Event.data.u64 = Data[i];
      REQUIRE(epoll_ctl(FD, EPOLL_CTL_ADD, Pipes[i][0], &Event) == 0);
    }
  }

  ~ReadyPipes() {
    for (const auto& Pipe : Pipes) {
      close(Pipe[0]);
      close(Pipe[1]);
    }
    close(FD);
  }
};

void CheckData(WaitFn Fn) {
  const ReadyPipes Ready;

  // FEX keeps up to 64 events on the stack, and more on the heap.
  for (const int Count : {2, 100}) {
    INFO("Count: " << Count);
    std::vector<epoll_event> Events(Count);
    memset(Events.data(), 0xA5, Events.size() * sizeof(epoll_event));
    REQUIRE(Fn(Ready.FD, Events.data(), Count) == 2);

    for (size_t i = 0; i < 2; ++i) {
      // Copies, because the struct is packed.
      const uint32_t Mask = Events[i].events;
      const uint64_t Data = Events[i].data.u64;
      CHECK(Mask == EPOLLIN);
      CHECK(Data == ReadyPipes::Data[i]);
    }
  }
}
} // namespace

TEST_CASE("epoll_wait: data") {
  CheckData(Wait);
}

TEST_CASE("epoll_pwait: data") {
  CheckData(PWait);
}

TEST_CASE("epoll_pwait2: data") {
  CheckData(PWait2);
}
