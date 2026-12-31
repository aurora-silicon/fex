// The MCAST_* socket options. Their structures have other sizes in 32-bit programs.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <net/if.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

#ifdef __i386__
static_assert(sizeof(group_req) == 132 && sizeof(group_source_req) == 260 && offsetof(group_filter, gf_slist) == 140);
#else
static_assert(sizeof(group_req) == 136 && sizeof(group_source_req) == 264 && offsetof(group_filter, gf_slist) == 144);
#endif

// A multiple of every page size, also of the 16 KiB of a Mac
constexpr size_t PageSize = 65536;
constexpr size_t FilterHeader = offsetof(group_filter, gf_slist);

// Every option in every way that a program can use
enum class Entry { Libc, Direct, SocketCall };

struct Setup {
  int Family;
  Entry Call;
  int Level = Family == AF_INET ? IPPROTO_IP : IPPROTO_IPV6;
  int FD = -1;
  uint32_t Interface = if_nametoindex("lo");

  Setup(int Family, Entry Call)
    : Family {Family}
    , Call {Call}
    , FD {socket(Family, SOCK_DGRAM, 0)} {
    if (FD == -1 && errno == EAFNOSUPPORT) {
      SKIP("This system doesn't have the protocol");
    }
    REQUIRE(FD != -1);
    REQUIRE(Interface != 0);
  }
  Setup(const Setup&) = delete;
  ~Setup() {
    close(FD);
  }

  // Returns 0 or the error
  int Set(int Name, const void* Value, socklen_t Size) const {
    int Result {};
    switch (Call) {
    case Entry::Libc: Result = setsockopt(FD, Level, Name, Value, Size); break;
    case Entry::Direct: Result = syscall(SYS_setsockopt, FD, Level, Name, Value, Size); break;
    case Entry::SocketCall: {
#ifdef __i386__
      unsigned long Args[] = {(unsigned long)FD, (unsigned long)Level, (unsigned long)Name, (unsigned long)Value, Size};
      Result = syscall(SYS_socketcall, 14, Args);
#endif
      break;
    }
    }
    return Result == 0 ? 0 : errno;
  }

  int Get(int Name, void* Value, socklen_t* Size) const {
    int Result {};
    switch (Call) {
    case Entry::Libc: Result = getsockopt(FD, Level, Name, Value, Size); break;
    case Entry::Direct: Result = syscall(SYS_getsockopt, FD, Level, Name, Value, Size); break;
    case Entry::SocketCall: {
#ifdef __i386__
      unsigned long Args[] = {(unsigned long)FD, (unsigned long)Level, (unsigned long)Name, (unsigned long)Value, (unsigned long)Size};
      Result = syscall(SYS_socketcall, 15, Args);
#endif
      break;
    }
    }
    return Result == 0 ? 0 : errno;
  }

  sockaddr_storage Address(uint32_t IPv4, uint8_t IPv6Prefix, uint8_t Last) const {
    sockaddr_storage Storage {};
    if (Family == AF_INET) {
      auto Address = reinterpret_cast<sockaddr_in*>(&Storage);
      Address->sin_family = AF_INET;
      Address->sin_addr.s_addr = htonl(IPv4 | Last);
    } else {
      auto Address = reinterpret_cast<sockaddr_in6*>(&Storage);
      Address->sin6_family = AF_INET6;
      Address->sin6_addr.s6_addr[0] = IPv6Prefix;
      Address->sin6_addr.s6_addr[1] = 0x01;
      Address->sin6_addr.s6_addr[15] = Last;
    }
    return Storage;
  }
  // 239.1.2.x or ff01::x
  sockaddr_storage Group(uint8_t Last) const {
    return Address(0xEF01'0200, 0xFF, Last);
  }
  // 10.0.0.x or 2001::x
  sockaddr_storage Source(uint8_t Last) const {
    return Address(0x0A00'0000, 0x20, Last);
  }
  // The last byte of the address
  uint8_t Last(const sockaddr_storage& Storage) const {
    CHECK(Storage.ss_family == Family);
    return Family == AF_INET ? ntohl(reinterpret_cast<const sockaddr_in*>(&Storage)->sin_addr.s_addr) :
                               reinterpret_cast<const sockaddr_in6*>(&Storage)->sin6_addr.s6_addr[15];
  }
};

static int AnyFamily() {
  return GENERATE(AF_INET, AF_INET6);
}

static Entry AnyEntry() {
#ifdef __i386__
  return GENERATE(Entry::Libc, Entry::Direct, Entry::SocketCall);
#else
  return GENERATE(Entry::Libc, Entry::Direct);
#endif
}

// What follows the memory can't be accessed
struct GuardedMemory {
  uint8_t* Begin = static_cast<uint8_t*>(mmap(nullptr, 2 * PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  uint8_t* End = Begin + PageSize;

  GuardedMemory() {
    REQUIRE(Begin != MAP_FAILED);
    REQUIRE(mprotect(End, PageSize, PROT_NONE) == 0);
  }
  GuardedMemory(const GuardedMemory&) = delete;
  ~GuardedMemory() {
    munmap(Begin, 2 * PageSize);
  }

  // The value ends where the memory does
  template<typename T>
  T* Put(const T& Value) {
    return static_cast<T*>(memcpy(End - sizeof(T), &Value, sizeof(T)));
  }
};

static group_filter* MakeFilter(uint8_t* Memory, const Setup& Socket, uint8_t Group, uint32_t Mode, uint32_t NumSources) {
  auto Filter = reinterpret_cast<group_filter*>(Memory);
  Filter->gf_interface = Socket.Interface;
  Filter->gf_group = Socket.Group(Group);
  Filter->gf_fmode = Mode;
  Filter->gf_numsrc = NumSources;
  return Filter;
}

struct FilterState {
  uint32_t Mode;
  std::vector<uint8_t> Sources;
  bool operator==(const FilterState&) const = default;
};

static FilterState ReadFilter(const Setup& Socket, uint8_t Group) {
  alignas(group_filter) uint8_t Memory[GROUP_FILTER_SIZE(8)] {};
  auto Filter = MakeFilter(Memory, Socket, Group, ~0U, 8);
  socklen_t Size = sizeof(Memory);
  REQUIRE(Socket.Get(MCAST_MSFILTER, Filter, &Size) == 0);
  REQUIRE(Filter->gf_numsrc <= 8);
  CHECK(Size == GROUP_FILTER_SIZE(Filter->gf_numsrc));
  FilterState State {Filter->gf_fmode, {}};
  for (uint32_t i = 0; i < Filter->gf_numsrc; ++i) {
    sockaddr_storage Source;
    memcpy(&Source, Memory + FilterHeader + i * sizeof(Source), sizeof(Source));
    State.Sources.push_back(Socket.Last(Source));
  }
  std::sort(State.Sources.begin(), State.Sources.end());
  return State;
}

TEST_CASE("MCAST_JOIN_GROUP and MCAST_LEAVE_GROUP") {
  const Setup Socket(AnyFamily(), AnyEntry());
  GuardedMemory Memory;
  const auto Request = Memory.Put(group_req {Socket.Interface, Socket.Group(3)});

  CHECK(Socket.Set(MCAST_LEAVE_GROUP, Request, sizeof(*Request)) == EADDRNOTAVAIL);
  CHECK(Socket.Set(MCAST_JOIN_GROUP, Request, sizeof(*Request)) == 0);
  // The kernel has the right group and interface
  CHECK(ReadFilter(Socket, 3) == FilterState {MCAST_EXCLUDE, {}});
  CHECK(Socket.Set(MCAST_JOIN_GROUP, Request, sizeof(*Request)) == EADDRINUSE);
  CHECK(Socket.Set(MCAST_LEAVE_GROUP, Request, sizeof(*Request)) == 0);
  CHECK(Socket.Set(MCAST_LEAVE_GROUP, Request, sizeof(*Request)) == EADDRNOTAVAIL);

  // A larger size is allowed, and nothing behind the structure is read
  CHECK(Socket.Set(MCAST_JOIN_GROUP, Request, sizeof(*Request) + 8) == 0);
  CHECK(Socket.Set(MCAST_LEAVE_GROUP, Request, sizeof(*Request) + 8) == 0);
}

TEST_CASE("MCAST_*_SOURCE_GROUP") {
  const Setup Socket(AnyFamily(), AnyEntry());
  GuardedMemory Memory;
  auto Set = [&](int Name, uint8_t Source) {
    const auto Request = Memory.Put(group_source_req {Socket.Interface, Socket.Group(4), Socket.Source(Source)});
    return Socket.Set(Name, Request, sizeof(*Request));
  };

  CHECK(Set(MCAST_JOIN_SOURCE_GROUP, 1) == 0);
  CHECK(ReadFilter(Socket, 4) == FilterState {MCAST_INCLUDE, {1}});
  CHECK(Set(MCAST_JOIN_SOURCE_GROUP, 2) == 0);
  CHECK(ReadFilter(Socket, 4) == FilterState {MCAST_INCLUDE, {1, 2}});
  CHECK(Set(MCAST_LEAVE_SOURCE_GROUP, 1) == 0);
  CHECK(ReadFilter(Socket, 4) == FilterState {MCAST_INCLUDE, {2}});
}

TEST_CASE("MCAST_BLOCK_SOURCE and MCAST_UNBLOCK_SOURCE") {
  const Setup Socket(AnyFamily(), AnyEntry());
  GuardedMemory Memory;
  const group_req Join {Socket.Interface, Socket.Group(5)};
  REQUIRE(Socket.Set(MCAST_JOIN_GROUP, &Join, sizeof(Join)) == 0);
  auto Set = [&](int Name, uint8_t Source) {
    const auto Request = Memory.Put(group_source_req {Socket.Interface, Socket.Group(5), Socket.Source(Source)});
    return Socket.Set(Name, Request, sizeof(*Request));
  };

  CHECK(Set(MCAST_BLOCK_SOURCE, 7) == 0);
  CHECK(Set(MCAST_BLOCK_SOURCE, 8) == 0);
  CHECK(ReadFilter(Socket, 5) == FilterState {MCAST_EXCLUDE, {7, 8}});
  CHECK(Set(MCAST_UNBLOCK_SOURCE, 7) == 0);
  CHECK(ReadFilter(Socket, 5) == FilterState {MCAST_EXCLUDE, {8}});
  CHECK(Set(MCAST_UNBLOCK_SOURCE, 7) == EADDRNOTAVAIL);
}

TEST_CASE("MCAST_MSFILTER") {
  const Setup Socket(AnyFamily(), AnyEntry());
  GuardedMemory Memory;
  const group_req Join {Socket.Interface, Socket.Group(6)};
  REQUIRE(Socket.Set(MCAST_JOIN_GROUP, &Join, sizeof(Join)) == 0);

  constexpr size_t Size = GROUP_FILTER_SIZE(3);
  auto Filter = MakeFilter(Memory.End - Size, Socket, 6, MCAST_INCLUDE, 3);
  for (uint8_t i = 0; i < 3; ++i) {
    const auto Source = Socket.Source(11 + i);
    memcpy(reinterpret_cast<uint8_t*>(Filter) + FilterHeader + i * sizeof(Source), &Source, sizeof(Source));
  }
  REQUIRE(Socket.Set(MCAST_MSFILTER, Filter, Size) == 0);
  CHECK(ReadFilter(Socket, 6) == FilterState {MCAST_INCLUDE, {11, 12, 13}});

  // The number of sources is larger than the size allows
  CHECK(Socket.Set(MCAST_MSFILTER, Filter, Size - 1) == EINVAL);
  CHECK(Socket.Set(MCAST_MSFILTER, Filter, FilterHeader) == EINVAL);

  // Only as many sources are stored as there is room for, but the number is that of all
  for (const uint32_t Room : {0U, 1U, 2U, 3U, 5U}) {
    INFO("Room: " << Room);
    const uint32_t Stored = std::min(Room, 3U);
    const size_t Used = GROUP_FILTER_SIZE(Stored);
    memset(Memory.Begin, 0xA5, PageSize);
    Filter = MakeFilter(Memory.End - GROUP_FILTER_SIZE(Room), Socket, 6, ~0U, Room);
    socklen_t Length = GROUP_FILTER_SIZE(Room);
    REQUIRE(Socket.Get(MCAST_MSFILTER, Filter, &Length) == 0);
    CHECK(Length == Used);
    CHECK(Filter->gf_interface == Socket.Interface);
    CHECK(Socket.Last(Filter->gf_group) == 6);
    CHECK(Filter->gf_fmode == MCAST_INCLUDE);
    CHECK(Filter->gf_numsrc == 3);
    for (uint32_t i = 0; i < Stored; ++i) {
      sockaddr_storage Source;
      memcpy(&Source, reinterpret_cast<uint8_t*>(Filter) + FilterHeader + i * sizeof(Source), sizeof(Source));
      CHECK(Socket.Last(Source) == 11 + i);
    }
    CHECK(std::all_of(reinterpret_cast<uint8_t*>(Filter) + Used, Memory.End, [](uint8_t Byte) { return Byte == 0xA5; }));
  }

  // A number that no buffer has room for. Only the sources that exist are stored.
  Filter = MakeFilter(Memory.End - Size, Socket, 6, ~0U, 0x7FFF'FFFF);
  socklen_t Length = Size;
  CHECK(Socket.Get(MCAST_MSFILTER, Filter, &Length) == 0);
  CHECK(Length == Size);
  CHECK(Filter->gf_numsrc == 3);

  // The sources don't fit in the memory
  Filter = MakeFilter(Memory.End - GROUP_FILTER_SIZE(1), Socket, 6, ~0U, 3);
  Length = GROUP_FILTER_SIZE(3);
  CHECK(Socket.Get(MCAST_MSFILTER, Filter, &Length) == EFAULT);
}

TEST_CASE("MCAST_* errors") {
  const Setup Socket(AnyFamily(), AnyEntry());
  GuardedMemory Memory;
  const auto Bad = Memory.End;

  const auto Join = Memory.Put(group_req {Socket.Interface, Socket.Group(9)});
  CHECK(Socket.Set(MCAST_JOIN_GROUP, Join, sizeof(*Join) - 1) == EINVAL);
  CHECK(Socket.Set(MCAST_JOIN_GROUP, Join, 0) == EINVAL);
  CHECK(Socket.Set(MCAST_JOIN_GROUP, Join, -1) == EINVAL);
  CHECK(Socket.Set(MCAST_JOIN_GROUP, Bad, sizeof(*Join)) == EFAULT);
  CHECK(Socket.Set(MCAST_JOIN_GROUP, reinterpret_cast<uint8_t*>(Join) + 4, sizeof(*Join)) == EFAULT);

  const auto Source = Memory.Put(group_source_req {Socket.Interface, Socket.Group(9), Socket.Source(1)});
  CHECK(Socket.Set(MCAST_JOIN_SOURCE_GROUP, Source, sizeof(*Source) - 1) == EINVAL);
  CHECK(Socket.Set(MCAST_JOIN_SOURCE_GROUP, Bad, sizeof(*Source)) == EFAULT);
  // Only IPv4 wants the exact size
  for (const size_t More : {1, 4, 8, 4096}) {
    INFO("More: " << More);
    const int Expected = Socket.Family == AF_INET ? EINVAL : 0;
    CHECK(Socket.Set(MCAST_JOIN_SOURCE_GROUP, Source, sizeof(*Source) + More) == Expected);
    CHECK(Socket.Set(MCAST_LEAVE_SOURCE_GROUP, Source, sizeof(*Source) + More) == Expected);
  }

  const auto Filter = MakeFilter(Memory.End - FilterHeader, Socket, 10, MCAST_INCLUDE, 0);
  CHECK(Socket.Set(MCAST_MSFILTER, Filter, FilterHeader - 1) == EINVAL);
  CHECK(Socket.Set(MCAST_MSFILTER, Bad, FilterHeader) == EFAULT);
  // The kernel has a limit
  CHECK(Socket.Set(MCAST_MSFILTER, Filter, 0x7FFF'FFFF) == ENOBUFS);

  socklen_t Length = FilterHeader;
  CHECK(Socket.Get(MCAST_MSFILTER, Filter, &Length) == EADDRNOTAVAIL);
  CHECK(Socket.Get(MCAST_MSFILTER, Bad, &Length) == EFAULT);
  Length = FilterHeader - 1;
  CHECK(Socket.Get(MCAST_MSFILTER, Filter, &Length) == EINVAL);
  CHECK(Socket.Get(MCAST_MSFILTER, Filter, nullptr) == EFAULT);
}
