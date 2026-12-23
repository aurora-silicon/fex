/*
  tests a program that changes the target of a jump while the disk cache has the jump's block. The cache leaves the target out when it
  compares a block with the guest's code, but the block still has to notice when the target changes. Here, nothing but the target is on
  the second page.
*/

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>

// From FEXCore/Utils/SHMStats.h, which only ever appends to these. A guest can't include it, it would need FEX's arch defines.
struct StatsHeader {
  uint8_t Version;
  uint8_t AppType;
  uint16_t ThreadStatsSize;
  char FEXVersion[48];
  uint32_t Head;
};

constexpr size_t DiskCacheHitCountOffset = 8 + 9 * 8;

static const uint8_t* MapStats() {
  // CMake sets these for this test. Without them this isn't running under FEX's test harness.
  if (!getenv("FEX_PROFILESTATS") || !getenv("FEX_DISKCACHE")) {
    return nullptr;
  }

  char Path[64];
  snprintf(Path, sizeof(Path), "/dev/shm/fex-%d-stats", getpid());
  int FD = open(Path, O_RDONLY);
  REQUIRE(FD != -1);

  struct stat Info {};
  REQUIRE(fstat(FD, &Info) == 0);
  auto Stats = static_cast<const uint8_t*>(mmap(nullptr, Info.st_size, PROT_READ, MAP_SHARED, FD, 0));
  close(FD);
  REQUIRE(Stats != MAP_FAILED);
  return Stats;
}

static uint64_t DiskCacheHits(const uint8_t* Stats) {
  auto Header = reinterpret_cast<const StatsHeader*>(Stats);
  uint64_t Count {};
  for (uint32_t Offset = std::atomic_ref(const_cast<uint32_t&>(Header->Head)).load(); Offset;) {
    auto Thread = Stats + Offset;
    Count += std::atomic_ref(*const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(Thread + DiskCacheHitCountOffset))).load();
    Offset = std::atomic_ref(*const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(Thread))).load();
  }
  return Count;
}

TEST_CASE("DiskCache: change a jump target on the next page") {
  const uint8_t* Stats = MapStats();
  const size_t Page = sysconf(_SC_PAGESIZE);
  auto Code = static_cast<uint8_t*>(mmap(nullptr, Page * 2, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Code != MAP_FAILED);
  memset(Code, 0xCC, Page * 2);

  // mov eax, i; ret. Both are in front of the jump, so FEX doesn't translate them with it.
  uint8_t* Targets[] = {Code, Code + 64};
  for (uint32_t i = 0; i < 2; ++i) {
    Targets[i][0] = 0xB8;
    memcpy(Targets[i] + 1, &i, sizeof(i));
    Targets[i][5] = 0xC3;
  }

  // jmp rel32, with the page boundary behind the opcode
  uint8_t* Entry = Code + Page - 1;
  Entry[0] = 0xE9;

  constexpr int Runs = 4;
  const uint64_t HitsBefore = Stats ? DiskCacheHits(Stats) : 0;
  for (int Run = 0; Run < Runs; ++Run) {
    CAPTURE(Run);
    const int Target = Run % 2;
    const int32_t Rel = static_cast<int32_t>(Targets[Target] - (Entry + 5));
    memcpy(Entry + 1, &Rel, sizeof(Rel));
    CHECK(reinterpret_cast<int (*)()>(Entry)() == Target);
  }
  if (Stats) {
    // At most the first run translated the jump.
    CHECK(DiskCacheHits(Stats) - HitsBefore >= Runs - 1);
  }
  munmap(Code, Page * 2);
}
