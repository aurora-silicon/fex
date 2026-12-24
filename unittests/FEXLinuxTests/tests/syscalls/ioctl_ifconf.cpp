// SIOCGIFCONF: struct ifconf and struct ifreq have other sizes in 32-bit programs.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <net/if.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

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
