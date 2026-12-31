#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <arpa/inet.h>
#include <cstdint>
#include <cstring>
#include <netinet/in.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vector>

// The calls and numbers are used directly, because a libc with 64-bit time_t has other ones.
namespace {
constexpr int TIMESTAMP = 29;    // SO_TIMESTAMP_OLD
constexpr int TIMESTAMPNS = 35;  // SO_TIMESTAMPNS_OLD
constexpr int TIMESTAMPING = 37; // SO_TIMESTAMPING_OLD
constexpr int RX_SOFTWARE_AND_SOFTWARE = (1 << 3) | (1 << 4);
constexpr size_t HEADER = 12;

int64_t Now(clockid_t Clock = CLOCK_REALTIME) {
  timespec Time;
  REQUIRE(clock_gettime(Clock, &Time) == 0);
  return Time.tv_sec * 1'000'000'000LL + Time.tv_nsec;
}

struct Cmsg {
  uint32_t Len;
  int32_t Level;
  int32_t Type;
  std::vector<int32_t> Data; // If the last word is cut, its other bytes are 0
};

struct Result {
  std::vector<Cmsg> Cmsgs;
  uint32_t ControlLen;
  bool Truncated;
  bool Overrun;
  int64_t Before, After;

  void CheckTime(int32_t Seconds, int32_t Fraction, int64_t Unit) const {
    const int64_t Time = Seconds * 1'000'000'000LL + Fraction * Unit;
    CHECK(Time >= Before / Unit * Unit);
    CHECK(Time <= After);
  }
};

enum class Call { RecvMsg, RecvMMsg, SocketCall };

struct Sockets {
  int RX = socket(AF_INET, SOCK_DGRAM, 0);
  int TX = socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in Address {};

  Sockets() {
    Address.sin_family = AF_INET;
    Address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t Length = sizeof(Address);
    REQUIRE(bind(RX, reinterpret_cast<sockaddr*>(&Address), Length) == 0);
    REQUIRE(getsockname(RX, reinterpret_cast<sockaddr*>(&Address), &Length) == 0);
  }
  ~Sockets() {
    close(RX);
    close(TX);
  }

  void Enable(int Option, int Value = 1) {
    REQUIRE(syscall(SYS_setsockopt, RX, SOL_SOCKET, Option, &Value, sizeof(Value)) == 0);
  }

  // The kernel turns these timestamps on in the background, and packets before that have none. Only a packet shows when
  // it is done, so this waits in real time. The limit is for a kernel that never does it.
  void EnableTimestamping() {
    Enable(TIMESTAMPING, RX_SOFTWARE_AND_SOFTWARE);
    const int64_t Deadline = Now(CLOCK_MONOTONIC) + 30'000'000'000LL;
    for (;;) {
      const auto R = Receive(128);
      if (!R.Cmsgs.empty() && R.Cmsgs.back().Type == TIMESTAMPING) {
        return;
      }
      REQUIRE(Now(CLOCK_MONOTONIC) < Deadline);
      sched_yield();
    }
  }

  // Sends a byte to itself and receives it with a control buffer of this size
  Result Receive(size_t Size, Call How = Call::RecvMsg) {
    Result Out {};
    Out.Before = Now();
    REQUIRE(sendto(TX, "x", 1, 0, reinterpret_cast<sockaddr*>(&Address), sizeof(Address)) == 1);

    alignas(4) uint8_t Control[128];
    memset(Control, 0xAA, sizeof(Control));
    char Byte;
    iovec IOV {&Byte, 1};
    mmsghdr Message {};
    Message.msg_hdr.msg_iov = &IOV;
    Message.msg_hdr.msg_iovlen = 1;
    Message.msg_hdr.msg_control = Control;
    Message.msg_hdr.msg_controllen = Size;
    if (How == Call::RecvMsg) {
      REQUIRE(syscall(SYS_recvmsg, RX, &Message.msg_hdr, 0) == 1);
    } else if (How == Call::RecvMMsg) {
      REQUIRE(syscall(SYS_recvmmsg, RX, &Message, 1, 0, nullptr) == 1);
    } else {
      uint32_t Args[] = {static_cast<uint32_t>(RX), reinterpret_cast<uint32_t>(&Message.msg_hdr), 0};
      REQUIRE(syscall(SYS_socketcall, 17 /* SYS_RECVMSG */, Args) == 1);
    }
    Out.After = Now();

    Out.ControlLen = Message.msg_hdr.msg_controllen;
    Out.Truncated = Message.msg_hdr.msg_flags & MSG_CTRUNC;
    Out.Overrun = std::any_of(Control + Size, std::end(Control), [](uint8_t Value) { return Value != 0xAA; });
    REQUIRE(Out.ControlLen <= Size);
    for (size_t Offset = 0; Offset + HEADER <= Out.ControlLen;) {
      Cmsg Entry {};
      memcpy(&Entry.Len, Control + Offset, 4);
      memcpy(&Entry.Level, Control + Offset + 4, 4);
      memcpy(&Entry.Type, Control + Offset + 8, 4);
      REQUIRE(Entry.Len >= HEADER);
      REQUIRE(Offset + Entry.Len <= Out.ControlLen);
      Entry.Data.resize((Entry.Len - HEADER + 3) / 4);
      if (!Entry.Data.empty()) {
        memcpy(Entry.Data.data(), Control + Offset + HEADER, Entry.Len - HEADER);
      }
      Offset += (Entry.Len + 3) & ~3U;
      Out.Cmsgs.push_back(Entry);
    }
    return Out;
  }
};
} // namespace

TEST_CASE("SO_TIMESTAMP and SO_TIMESTAMPNS: two 32-bit words") {
  for (int Option : {TIMESTAMP, TIMESTAMPNS}) {
    for (Call How : {Call::RecvMsg, Call::RecvMMsg, Call::SocketCall}) {
      for (size_t Size : {20, 64}) {
        CAPTURE(Option, static_cast<int>(How), Size);
        Sockets S;
        S.Enable(Option);
        const auto R = S.Receive(Size, How);
        CHECK_FALSE(R.Truncated);
        CHECK_FALSE(R.Overrun);
        CHECK(R.ControlLen == 20);
        REQUIRE(R.Cmsgs.size() == 1);
        CHECK(R.Cmsgs[0].Len == 20);
        CHECK(R.Cmsgs[0].Level == SOL_SOCKET);
        CHECK(R.Cmsgs[0].Type == Option);
        REQUIRE(R.Cmsgs[0].Data.size() >= 2);
        R.CheckTime(R.Cmsgs[0].Data[0], R.Cmsgs[0].Data[1], Option == TIMESTAMP ? 1000 : 1);
      }
    }
  }
}

TEST_CASE("SO_TIMESTAMPING: three pairs of 32-bit words") {
  for (size_t Size : {36, 128}) {
    CAPTURE(Size);
    Sockets S;
    S.EnableTimestamping();
    const auto R = S.Receive(Size);
    CHECK_FALSE(R.Truncated);
    CHECK_FALSE(R.Overrun);
    CHECK(R.ControlLen == 36);
    REQUIRE(R.Cmsgs.size() == 1);
    CHECK(R.Cmsgs[0].Type == TIMESTAMPING);
    REQUIRE(R.Cmsgs[0].Data.size() == 6);
    R.CheckTime(R.Cmsgs[0].Data[0], R.Cmsgs[0].Data[1], 1);
    CHECK(std::vector(R.Cmsgs[0].Data.begin() + 2, R.Cmsgs[0].Data.end()) == std::vector<int32_t>(4));
  }
}

TEST_CASE("Both kinds fit into a buffer of exactly their size") {
  Sockets S;
  S.Enable(TIMESTAMP);
  S.EnableTimestamping();
  const auto R = S.Receive(20 + 36);
  CHECK_FALSE(R.Truncated);
  CHECK_FALSE(R.Overrun);
  CHECK(R.ControlLen == 56);
  REQUIRE(R.Cmsgs.size() == 2);
  CHECK(R.Cmsgs[0].Len == 20);
  CHECK(R.Cmsgs[1].Len == 36);
  REQUIRE(R.Cmsgs[1].Data.size() == 6);
  R.CheckTime(R.Cmsgs[1].Data[0], R.Cmsgs[1].Data[1], 1);
}

TEST_CASE("A buffer that is too small gets the first part") {
  struct Kind {
    int Option;
    size_t FullSize;
  };
  for (const auto [Option, FullSize] : {Kind {TIMESTAMP, 20}, Kind {TIMESTAMPNS, 20}, Kind {TIMESTAMPING, 36}}) {
    Sockets S;
    if (Option == TIMESTAMPING) {
      S.EnableTimestamping();
    } else {
      S.Enable(Option);
    }
    for (size_t Size = HEADER; Size < FullSize; ++Size) {
      CAPTURE(Option, Size);
      const auto R = S.Receive(Size);
      CHECK(R.Truncated);
      CHECK_FALSE(R.Overrun);
      CHECK(R.ControlLen == Size);
      REQUIRE(R.Cmsgs.size() == 1);
      CHECK(R.Cmsgs[0].Len == Size);
      CHECK(R.Cmsgs[0].Type == Option);
      const auto& Data = R.Cmsgs[0].Data;
      if (Size >= HEADER + 4) {
        CHECK(Data[0] >= R.Before / 1'000'000'000);
        CHECK(Data[0] <= R.After / 1'000'000'000);
      }
      // The other two times of SO_TIMESTAMPING are 0
      CHECK(std::all_of(Data.begin() + std::min<size_t>(2, Data.size()), Data.end(), [](int32_t Value) { return Value == 0; }));
    }
  }
}
