// Socket ioctls whose structures have other sizes in 32-bit programs: ifconf, ifreq, ifmap, rtentry, in6_rtmsg, timeval and timespec

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <linux/ethtool.h>
#include <linux/if_tun.h>
#include <linux/sockios.h>
#include <net/if.h>
#include <net/if_arp.h>
#include <net/route.h>
#include <netinet/in.h>
#include <poll.h>
#include <sched.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifndef SIOCGSTAMP_OLD
#define SIOCGSTAMP_OLD 0x8906
#define SIOCGSTAMPNS_OLD 0x8907
#endif

constexpr size_t PageSize = 4096;
// Enough for any machine that runs this
constexpr size_t BufferSize = 16 * PageSize;

// Returns the end of the memory. What follows can't be accessed.
static uint8_t* MapWithEnd(size_t Size, int Prot = PROT_READ | PROT_WRITE) {
  auto Memory = static_cast<uint8_t*>(mmap(nullptr, Size + PageSize, Prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Memory != MAP_FAILED);
  REQUIRE(mprotect(Memory + Size, PageSize, PROT_NONE) == 0);
  return Memory + Size;
}

// The structure ends where its memory does
static ifconf* MakeConfig(void* Buffer, int Length) {
  static auto Config = reinterpret_cast<ifconf*>(MapWithEnd(PageSize)) - 1;
  Config->ifc_len = Length;
  Config->ifc_buf = static_cast<char*>(Buffer);
  return Config;
}

static int OpenSocket() {
  const int FD = socket(AF_INET, SOCK_DGRAM, 0);
  if (FD == -1 && errno == EAFNOSUPPORT) {
    SKIP("This system has no IPv4");
  }
  REQUIRE(FD != -1);
  return FD;
}

TEST_CASE("SIOCGIFCONF") {
  const int FD = OpenSocket();

  // Without a buffer it returns the size
  auto Config = MakeConfig(nullptr, 0);
  REQUIRE(ioctl(FD, SIOCGIFCONF, Config) == 0);
  const int Size = Config->ifc_len;
  CHECK(Size % sizeof(ifreq) == 0);
  REQUIRE(Size <= static_cast<int>(BufferSize));
  const int Num = Size / sizeof(ifreq);

  auto End = MapWithEnd(BufferSize);
  std::vector<ifreq> All(Num);
  Config = MakeConfig(End - BufferSize, BufferSize);
  REQUIRE(ioctl(FD, SIOCGIFCONF, Config) == 0);
  REQUIRE(Config->ifc_len == Size);
  CHECK(Config->ifc_buf == reinterpret_cast<char*>(End - BufferSize));
  memcpy(All.data(), End - BufferSize, Size);
  for (const auto& Interface : All) {
    INFO("Interface: " << Interface.ifr_name);
    CHECK(Interface.ifr_addr.sa_family == AF_INET);
    // Asked with the address, as an interface can have more than one
    ifreq Single = Interface;
    CHECK(ioctl(FD, SIOCGIFADDR, &Single) == 0);
    CHECK(memcmp(&Single.ifr_addr, &Interface.ifr_addr, sizeof(sockaddr)) == 0);
  }

  // Only whole elements that fit are stored, and nothing behind them
  constexpr int ElementSize = sizeof(ifreq);
  for (const int Length : {Size + 3 * ElementSize, Size + 1, Size, Size - 1, Size - ElementSize, ElementSize, ElementSize - 1, 0, -1, -4096}) {
    INFO("Length: " << Length << " of " << Size);
    const int Expected = std::min(std::max(Length, 0) / ElementSize, Num) * ElementSize;
    const auto Buffer = End - std::max(Length, 0);
    memset(End - BufferSize, 0xA5, BufferSize);
    Config = MakeConfig(Buffer, Length);
    CHECK(ioctl(FD, SIOCGIFCONF, Config) == 0);
    CHECK(Config->ifc_len == Expected);
    CHECK(memcmp(Buffer, All.data(), Expected) == 0);
    CHECK(std::all_of(Buffer + Expected, End, [](uint8_t Byte) { return Byte == 0xA5; }));
  }
  close(FD);
}

TEST_CASE("SIOCGIFCONF: errors") {
  const int FD = OpenSocket();
  auto Config = MakeConfig(nullptr, 0);
  REQUIRE(ioctl(FD, SIOCGIFCONF, Config) == 0);
  const bool HasInterfaces = Config->ifc_len != 0;

  CHECK(ioctl(FD, SIOCGIFCONF, nullptr) == -1);
  CHECK(errno == EFAULT);
  // The structure doesn't end where its memory does
  CHECK(ioctl(FD, SIOCGIFCONF, reinterpret_cast<uint8_t*>(Config) + 4) == -1);
  CHECK(errno == EFAULT);

  if (HasInterfaces) {
    auto ReadOnly = MapWithEnd(PageSize, PROT_READ) - PageSize;
    CHECK(ioctl(FD, SIOCGIFCONF, MakeConfig(ReadOnly, PageSize)) == -1);
    CHECK(errno == EFAULT);
  }

  // The file descriptor is checked first
  const int Null = open("/dev/null", O_RDWR);
  CHECK(ioctl(Null, SIOCGIFCONF, nullptr) == -1);
  CHECK(errno == ENOTTY);
  CHECK(ioctl(Null, SIOCGIFCONF, MakeConfig(nullptr, 0)) == -1);
  CHECK(errno == ENOTTY);
  CHECK(ioctl(-1, SIOCGIFCONF, nullptr) == -1);
  CHECK(errno == EBADF);
  close(Null);
  close(FD);
}

// The structure ends where its memory does, so that any access behind it fails
template<typename T>
static T* MakeAtEnd(const T& Value) {
  static auto End = MapWithEnd(PageSize);
  auto Result = reinterpret_cast<T*>(End) - 1;
  memcpy(Result, &Value, sizeof(T));
  return Result;
}

static ifreq MakeRequest(const char* Name) {
  ifreq Request {};
  strcpy(Request.ifr_name, Name);
  return Request;
}

// Without the right to change the network the kernel reads the structure and then returns EPERM. Otherwise it looks for the interface.
constexpr char NoInterface[] = "fextest-none";
static bool NotAllowedOrNoInterface() {
  return errno == EPERM || errno == ENODEV;
}

TEST_CASE("struct ifreq") {
  const int FD = OpenSocket();

  // This one always has the index 1
  auto Request = MakeAtEnd(MakeRequest("lo"));
  REQUIRE(ioctl(FD, SIOCGIFINDEX, Request) == 0);
  CHECK(Request->ifr_ifindex == 1);
  CHECK(std::string {Request->ifr_name} == "lo");

  Request = MakeAtEnd(MakeRequest(""));
  Request->ifr_ifindex = 1;
  CHECK(ioctl(FD, SIOCGIFNAME, Request) == 0);
  CHECK(std::string {Request->ifr_name} == "lo");

  Request = MakeAtEnd(MakeRequest("lo"));
  CHECK(ioctl(FD, SIOCGIFFLAGS, Request) == 0);
  CHECK((Request->ifr_flags & IFF_LOOPBACK) != 0);

  Request = MakeAtEnd(MakeRequest("lo"));
  CHECK(ioctl(FD, SIOCGIFHWADDR, Request) == 0);
  CHECK(Request->ifr_hwaddr.sa_family == ARPHRD_LOOPBACK);

  Request = MakeAtEnd(MakeRequest("lo"));
  CHECK(ioctl(FD, SIOCGIFMTU, Request) == 0);
  CHECK(Request->ifr_mtu > 0);

  Request = MakeAtEnd(MakeRequest("lo"));
  if (ioctl(FD, SIOCGIFADDR, Request) == 0) {
    CHECK(Request->ifr_addr.sa_family == AF_INET);
  } else {
    CHECK(errno == EADDRNOTAVAIL);
  }

  CHECK(ioctl(FD, SIOCGIFINDEX, MakeAtEnd(MakeRequest(NoInterface))) == -1);
  CHECK(errno == ENODEV);
  close(FD);
}

TEST_CASE("struct ifreq: errors") {
  const int FD = OpenSocket();
  auto Requests = reinterpret_cast<ifreq*>(MapWithEnd(PageSize)) - 2;
  Requests[0] = MakeRequest("lo");
  Requests[1] = MakeRequest(NoInterface);
  REQUIRE(mprotect(reinterpret_cast<uint8_t*>(Requests + 2) - PageSize, PageSize, PROT_READ) == 0);

  // The index can't be stored
  CHECK(ioctl(FD, SIOCGIFINDEX, &Requests[0]) == -1);
  CHECK(errno == EFAULT);
  // Nothing is stored
  CHECK(ioctl(FD, SIOCSIFFLAGS, &Requests[1]) == -1);
  CHECK(NotAllowedOrNoInterface());
  // The structure doesn't end where its memory does
  CHECK(ioctl(FD, SIOCGIFINDEX, reinterpret_cast<uint8_t*>(&Requests[1]) + 4) == -1);
  CHECK(errno == EFAULT);
  CHECK(ioctl(FD, SIOCGIFINDEX, nullptr) == -1);
  CHECK(errno == EFAULT);

  // The file descriptor is checked first
  const int Null = open("/dev/null", O_RDWR);
  for (const unsigned long Command : {SIOCGIFINDEX, SIOCGIFMAP, SIOCETHTOOL, SIOCGSTAMP_OLD, SIOCADDRT}) {
    INFO("Command: " << Command);
    CHECK(ioctl(Null, Command, nullptr) == -1);
    CHECK(errno == ENOTTY);
    CHECK(ioctl(-1, Command, nullptr) == -1);
    CHECK(errno == EBADF);
  }
  close(Null);
  close(FD);
}

TEST_CASE("SIOCGIFMAP") {
  const int FD = OpenSocket();
  auto Request = MakeAtEnd(MakeRequest("lo"));
  memset(&Request->ifr_ifru, 0xA5, sizeof(Request->ifr_ifru));
  REQUIRE(ioctl(FD, SIOCGIFMAP, Request) == 0);
  // No hardware
  CHECK(Request->ifr_map.mem_start == 0);
  CHECK(Request->ifr_map.mem_end == 0);
  CHECK(Request->ifr_map.base_addr == 0);
  CHECK(Request->ifr_map.irq == 0);
  CHECK(Request->ifr_map.dma == 0);
  CHECK(Request->ifr_map.port == 0);
  close(FD);
}

TEST_CASE("SIOCETHTOOL") {
  const int FD = OpenSocket();
  ethtool_value Link {};
  Link.cmd = ETHTOOL_GLINK;
  Link.data = 0xA5A5A5A5;
  auto Request = MakeAtEnd(MakeRequest("lo"));
  // What follows the pointer in the union isn't used
  memset(&Request->ifr_ifru, 0xA5, sizeof(Request->ifr_ifru));
  Request->ifr_data = reinterpret_cast<char*>(&Link);
  REQUIRE(ioctl(FD, SIOCETHTOOL, Request) == 0);
  CHECK(Link.data <= 1);
  close(FD);
}

TEST_CASE("SIOCGSTAMP") {
  struct Time {
    long Seconds;
    long Fraction;
  };
  const int FD = OpenSocket();
  CHECK(ioctl(FD, SIOCGSTAMP_OLD, MakeAtEnd(Time {})) == -1);
  CHECK(errno == ENOENT);

  // Send something to itself
  sockaddr_in Address {};
  Address.sin_family = AF_INET;
  Address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t AddressSize = sizeof(Address);
  if (bind(FD, reinterpret_cast<sockaddr*>(&Address), AddressSize) == -1 && errno == EADDRNOTAVAIL) {
    SKIP("The loopback interface has no address");
  }
  REQUIRE(getsockname(FD, reinterpret_cast<sockaddr*>(&Address), &AddressSize) == 0);
  const long Before = time(nullptr);
  char Data = 1;
  REQUIRE(sendto(FD, &Data, sizeof(Data), 0, reinterpret_cast<sockaddr*>(&Address), AddressSize) == 1);
  pollfd Poll {.fd = FD, .events = POLLIN, .revents = 0};
  REQUIRE(poll(&Poll, 1, 10000) == 1);
  REQUIRE(recv(FD, &Data, sizeof(Data), 0) == 1);
  const long After = time(nullptr);

  auto Micro = MakeAtEnd(Time {-1, -1});
  REQUIRE(ioctl(FD, SIOCGSTAMP_OLD, Micro) == 0);
  const Time Stamp = *Micro;
  CHECK(Stamp.Seconds >= Before);
  // time() can be a few milliseconds late
  CHECK(Stamp.Seconds <= After + 1);
  CHECK(Stamp.Fraction >= 0);
  CHECK(Stamp.Fraction < 1'000'000);

  auto Nano = MakeAtEnd(Time {-1, -1});
  REQUIRE(ioctl(FD, SIOCGSTAMPNS_OLD, Nano) == 0);
  CHECK(Nano->Seconds == Stamp.Seconds);
  CHECK(Nano->Fraction / 1000 == Stamp.Fraction);
  close(FD);
}

static void SetAddress(sockaddr* Result, uint32_t Address) {
  sockaddr_in IPv4 {};
  IPv4.sin_family = AF_INET;
  IPv4.sin_addr.s_addr = htonl(Address);
  memcpy(Result, &IPv4, sizeof(IPv4));
}

// 10.11.12.0/24
static rtentry MakeRoute(const char* Device) {
  rtentry Route {};
  SetAddress(&Route.rt_dst, 0x0A0B0C00);
  SetAddress(&Route.rt_genmask, 0xFFFFFF00);
  Route.rt_flags = RTF_UP | RTF_MTU | RTF_WINDOW | RTF_IRTT;
  // One more than the real one
  Route.rt_metric = 8;
  Route.rt_dev = const_cast<char*>(Device);
  Route.rt_mtu = 1400;
  Route.rt_window = 1000;
  Route.rt_irtt = 5;
  return Route;
}

// fd12::/64
static in6_rtmsg MakeRoute6(int Interface) {
  in6_rtmsg Route {};
  Route.rtmsg_dst.s6_addr[0] = 0xFD;
  Route.rtmsg_dst.s6_addr[1] = 0x12;
  Route.rtmsg_dst_len = 64;
  Route.rtmsg_metric = 0x123;
  Route.rtmsg_flags = RTF_UP;
  Route.rtmsg_ifindex = Interface;
  return Route;
}

TEST_CASE("SIOCADDRT: errors") {
  // Nothing is changed, also if this runs as root
  const int FD = OpenSocket();
  CHECK(ioctl(FD, SIOCADDRT, MakeAtEnd(MakeRoute(NoInterface))) == -1);
  CHECK(NotAllowedOrNoInterface());
  CHECK(ioctl(FD, SIOCDELRT, MakeAtEnd(MakeRoute(NoInterface))) == -1);
  CHECK(NotAllowedOrNoInterface());
  CHECK(ioctl(FD, SIOCADDRT, nullptr) == -1);
  CHECK(errno == EFAULT);
  close(FD);

  const int FD6 = socket(AF_INET6, SOCK_DGRAM, 0);
  if (FD6 == -1) {
    WARN("This system has no IPv6");
    return;
  }
  CHECK(ioctl(FD6, SIOCADDRT, MakeAtEnd(MakeRoute6(0x7FFFFFF0))) == -1);
  CHECK(NotAllowedOrNoInterface());
  CHECK(ioctl(FD6, SIOCADDRT, nullptr) == -1);
  CHECK(errno == EFAULT);
  close(FD6);
}

static bool HasLine(const char* Path, const std::string& Start, const std::string& Part) {
  std::ifstream File {Path};
  for (std::string Line; std::getline(File, Line);) {
    if (Line.starts_with(Start) && Line.find(Part) != std::string::npos) {
      return true;
    }
  }
  return false;
}

constexpr int NoNamespace = 100;

// The function returns 0, NoNamespace or something else if it failed. It runs in a process of its own, as it changes the namespaces.
static void CheckInChild(auto&& Function) {
  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    _exit(Function());
  }
  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  REQUIRE(WIFEXITED(Status));
  if (WEXITSTATUS(Status) == NoNamespace) {
    SKIP("This system doesn't allow network namespaces");
  }
  CHECK(WEXITSTATUS(Status) == 0);
}

// Returns 0, NoNamespace or which step failed
static int ChangeRoutes(ifreq* Loopback, rtentry* Route, in6_rtmsg* Route6) {
  if (unshare(CLONE_NEWUSER | CLONE_NEWNET) == -1) {
    return NoNamespace;
  }
  const int FD = socket(AF_INET, SOCK_DGRAM, 0);
  if (ioctl(FD, SIOCSIFFLAGS, Loopback) == -1) {
    // Some systems allow the namespace, but give no rights in it.
    return errno == EPERM ? NoNamespace : 1;
  }
  if (ioctl(FD, SIOCADDRT, Route) == -1) {
    return 2;
  }
  // Interface, destination, gateway, flags, two unused, metric, mask, MTU, window, round-trip time
  if (!HasLine("/proc/self/net/route", "lo\t000C0B0A\t00000000\t0001\t0\t0\t7\t00FFFFFF\t1400\t1000\t5", "")) {
    return 3;
  }
  if (ioctl(FD, SIOCDELRT, Route) == -1) {
    return 4;
  }
  if (ioctl(FD, SIOCDELRT, Route) != -1 || errno != ESRCH) {
    return 5;
  }

  const int FD6 = socket(AF_INET6, SOCK_DGRAM, 0);
  if (FD6 == -1) {
    return 0;
  }
  if (ioctl(FD6, SIOCADDRT, Route6) == -1) {
    // IPv6 can be disabled for the interface
    return errno == EACCES ? 0 : 6;
  }
  if (!HasLine("/proc/self/net/ipv6_route", "fd120000000000000000000000000000 40 ", " 00000123 ")) {
    return 7;
  }
  return ioctl(FD6, SIOCDELRT, Route6) == -1 ? 8 : 0;
}

TEST_CASE("SIOCADDRT: in a new network namespace") {
  auto Loopback = MakeAtEnd(MakeRequest("lo"));
  Loopback->ifr_flags = IFF_UP;
  auto Route = MakeAtEnd(MakeRoute("lo"));
  auto Route6 = MakeAtEnd(MakeRoute6(1));
  CheckInChild([&] { return ChangeRoutes(Loopback, Route, Route6); });
}

constexpr char TunName[] = "fextest-tun";

// Returns 0, NoNamespace or which step failed
static int CreateTun(ifreq* Request) {
  if (unshare(CLONE_NEWUSER | CLONE_NEWNET) == -1) {
    return NoNamespace;
  }
  const int FD = open("/dev/net/tun", O_RDWR);
  if (FD == -1) {
    return 1;
  }
  if (ioctl(FD, TUNSETIFF, Request) == -1) {
    return errno == EPERM ? NoNamespace : 2;
  }
  if (strcmp(Request->ifr_name, TunName) != 0) {
    return 3;
  }
  memset(Request, 0xA5, sizeof(*Request));
  if (ioctl(FD, TUNGETIFF, Request) == -1) {
    return 4;
  }
  return strcmp(Request->ifr_name, TunName) == 0 && (Request->ifr_flags & IFF_TUN) ? 0 : 5;
}

TEST_CASE("TUNSETIFF") {
  const int FD = open("/dev/net/tun", O_RDWR);
  if (FD == -1) {
    SKIP("This system has no /dev/net/tun, or it can't be opened");
  }
  // Without a type this has to fail, but only after the structure is read
  CHECK(ioctl(FD, TUNSETIFF, MakeAtEnd(MakeRequest(TunName))) == -1);
  CHECK((errno == EPERM || errno == EINVAL));
  CHECK(ioctl(FD, TUNSETIFF, nullptr) == -1);
  CHECK(errno == EFAULT);
  close(FD);

  auto Request = MakeAtEnd(MakeRequest(TunName));
  Request->ifr_flags = IFF_TUN | IFF_NO_PI;
  CheckInChild([&] { return CreateTun(Request); });
}
