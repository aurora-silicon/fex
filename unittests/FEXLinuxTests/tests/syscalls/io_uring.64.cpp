#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

// A ring as a program without liburing makes it, one request at a time.
struct Ring {
  io_uring_params Params {};
  int FD = -1;
  char* Queues {};
  io_uring_sqe* Requests {};

  Ring() {
    FD = ::syscall(SYS_io_uring_setup, 4, &Params);
    if (FD == -1) {
      return;
    }
    REQUIRE((Params.features & IORING_FEAT_SINGLE_MMAP) != 0);
    Queues = reinterpret_cast<char*>(::mmap(nullptr, QueuesSize(), PROT_READ | PROT_WRITE, MAP_SHARED, FD, IORING_OFF_SQ_RING));
    REQUIRE(Queues != MAP_FAILED);
    Requests = reinterpret_cast<io_uring_sqe*>(::mmap(nullptr, RequestsSize(), PROT_READ | PROT_WRITE, MAP_SHARED, FD, IORING_OFF_SQES));
    REQUIRE(Requests != MAP_FAILED);
  }

  ~Ring() {
    if (FD != -1) {
      munmap(Requests, RequestsSize());
      munmap(Queues, QueuesSize());
      close(FD);
    }
  }

  size_t QueuesSize() const {
    const size_t Submission = Params.sq_off.array + Params.sq_entries * sizeof(uint32_t);
    const size_t Completion = Params.cq_off.cqes + Params.cq_entries * sizeof(io_uring_cqe);
    return Submission > Completion ? Submission : Completion;
  }

  size_t RequestsSize() const {
    return Params.sq_entries * sizeof(io_uring_sqe);
  }

  uint32_t& Word(uint32_t Offset) {
    return *reinterpret_cast<uint32_t*>(Queues + Offset);
  }

  int32_t Run(const io_uring_sqe& Request) {
    const uint32_t Tail = Word(Params.sq_off.tail);
    const uint32_t Slot = Tail & Word(Params.sq_off.ring_mask);
    Requests[Slot] = Request;
    Word(Params.sq_off.array + Slot * sizeof(uint32_t)) = Slot;
    __atomic_store_n(&Word(Params.sq_off.tail), Tail + 1, __ATOMIC_RELEASE);
    REQUIRE(::syscall(SYS_io_uring_enter, FD, 1, 1, IORING_ENTER_GETEVENTS, nullptr, 0) == 1);

    const uint32_t Head = Word(Params.cq_off.head);
    REQUIRE(__atomic_load_n(&Word(Params.cq_off.tail), __ATOMIC_ACQUIRE) == Head + 1);
    const auto Completion = reinterpret_cast<io_uring_cqe*>(Queues + Params.cq_off.cqes)[Head & Word(Params.cq_off.ring_mask)];
    __atomic_store_n(&Word(Params.cq_off.head), Head + 1, __ATOMIC_RELEASE);
    REQUIRE(Completion.user_data == Request.user_data);
    return Completion.res;
  }

  // Opcodes that the kernel says it supports on this ring
  std::vector<bool> Probe() {
    constexpr size_t Ops = 256;
    std::vector<uint64_t> Memory((sizeof(io_uring_probe) + Ops * sizeof(io_uring_probe_op)) / sizeof(uint64_t));
    auto* Result = reinterpret_cast<io_uring_probe*>(Memory.data());
    REQUIRE(::syscall(SYS_io_uring_register, FD, IORING_REGISTER_PROBE, Result, Ops) == 0);
    REQUIRE(Result->ops_len > IORING_OP_NOP);
    std::vector<bool> Supported(Ops);
    for (size_t i = 0; i < Result->ops_len; ++i) {
      Supported[i] = (Result->ops[i].flags & IO_URING_OP_SUPPORTED) != 0;
    }
    return Supported;
  }
};

// Adds the read end of a pipe to an epoll set through the ring and waits for it. Returns the request's result.
static int32_t EPollThroughRing(Ring& R) {
  constexpr uint64_t Cookie = 0x1122'3344'5566'7788ULL;
  int Pipe[2];
  REQUIRE(pipe2(Pipe, O_CLOEXEC) == 0);
  const int EPoll = epoll_create1(EPOLL_CLOEXEC);
  REQUIRE(EPoll != -1);

  epoll_event Event {};
  Event.events = EPOLLIN;
  Event.data.u64 = Cookie;
  io_uring_sqe Request {};
  Request.opcode = IORING_OP_EPOLL_CTL;
  Request.fd = EPoll;
  Request.addr = reinterpret_cast<uintptr_t>(&Event);
  Request.len = EPOLL_CTL_ADD;
  Request.off = Pipe[0];
  Request.user_data = 1;
  const int32_t Result = R.Run(Request);

  if (Result == 0) {
    REQUIRE(write(Pipe[1], "x", 1) == 1);
    epoll_event Got {};
    CHECK(epoll_wait(EPoll, &Got, 1, 10'000) == 1);
    CHECK(Got.events == EPOLLIN);
    CHECK(Got.data.u64 == Cookie);
  }
  close(EPoll);
  close(Pipe[0]);
  close(Pipe[1]);
  return Result;
}

TEST_CASE("io_uring: libuv's check and its epoll_ctl") {
  Ring R;
  if (R.FD == -1) {
    // No io_uring here: programs have to do without.
    REQUIRE((errno == ENOSYS || errno == EPERM));
    return;
  }

  // libuv closes the ring without this feature. With it, each of its epoll_ctl calls goes through the ring and has to work.
  if (R.Params.features & IORING_FEAT_RSRC_TAGS) {
    CHECK(EPollThroughRing(R) == 0);
  }
}

TEST_CASE("io_uring: the probe is right about epoll_ctl") {
  Ring R;
  if (R.FD == -1) {
    REQUIRE((errno == ENOSYS || errno == EPERM));
    return;
  }

  const auto Supported = R.Probe();
  const int32_t Result = EPollThroughRing(R);
  if (Supported[IORING_OP_EPOLL_CTL]) {
    CHECK(Result == 0);
  } else {
    CHECK(Result < 0);
  }

  // A shorter list ends where the program says.
  constexpr size_t Used = sizeof(io_uring_probe) + 2 * sizeof(io_uring_probe_op);
  std::vector<uint8_t> Memory(Used + 512);
  REQUIRE(::syscall(SYS_io_uring_register, R.FD, IORING_REGISTER_PROBE, Memory.data(), 2) == 0);
  for (size_t i = Used; i < Memory.size(); ++i) {
    REQUIRE(Memory[i] == 0);
  }
}

TEST_CASE("io_uring: other requests work") {
  Ring R;
  if (R.FD == -1) {
    REQUIRE((errno == ENOSYS || errno == EPERM));
    return;
  }

  const auto Supported = R.Probe();
  REQUIRE(Supported[IORING_OP_NOP]);
  REQUIRE(Supported[IORING_OP_READ]);

  int Pipe[2];
  REQUIRE(pipe2(Pipe, O_CLOEXEC) == 0);
  REQUIRE(write(Pipe[1], "ring", 4) == 4);
  char Data[4] {};
  io_uring_sqe Request {};
  Request.opcode = IORING_OP_READ;
  Request.fd = Pipe[0];
  Request.addr = reinterpret_cast<uintptr_t>(Data);
  Request.len = sizeof(Data);
  Request.user_data = 2;
  CHECK(R.Run(Request) == 4);
  CHECK(memcmp(Data, "ring", 4) == 0);
  close(Pipe[0]);
  close(Pipe[1]);
}
