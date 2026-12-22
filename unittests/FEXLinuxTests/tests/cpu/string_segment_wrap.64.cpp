// With an address-size prefix, ESI wraps at 4 GiB before the segment base is added. That can be in the middle of a page.

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

constexpr int ARCH_SET_GS = 0x1001;
constexpr uint64_t FourGiB = 1ULL << 32;

TEST_CASE("REPE CMPSB: wrap with GS base") {
  auto* Memory = static_cast<char*>(
    mmap(nullptr, FourGiB + 0x2000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
  REQUIRE(Memory != MAP_FAILED);
  char* GS = Memory + 0x808;

  static char Text[64];
  for (size_t i = 0; i < sizeof(Text); ++i) {
    Text[i] = i + 1;
  }
  // The text goes on behind the 4 GiB, but at the start of the segment is a zero that ends the comparison.
  memcpy(GS + FourGiB - 16, Text, sizeof(Text));
  REQUIRE(syscall(SYS_arch_prctl, ARCH_SET_GS, GS) == 0);

  uint64_t RCX = sizeof(Text), RSI = FourGiB - 16, RDI = reinterpret_cast<uintptr_t>(Text);
  // repe cmps byte ptr gs:[esi], es:[edi]
  __asm volatile(".byte 0x67, 0x65, 0xf3, 0xa6" : "+c"(RCX), "+S"(RSI), "+D"(RDI) : : "cc", "memory");
  CHECK(RCX == 47);
  CHECK(RSI == 1);
  CHECK(RDI == reinterpret_cast<uintptr_t>(Text) + 17);
}
