/*
  tests that FEX runs blocks from the disk cache, with its count of cache hits.
*/

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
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

constexpr size_t PageSize = 4096;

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

// RunCode(Run) runs the code once. Before or after that, it makes FEX drop the translation, so that each run needs it from the disk cache.
template<typename Fn>
static void CheckHits(Fn&& RunCode) {
  const uint8_t* Stats = MapStats();
  // If an earlier start of this test has filled the cache, the test's own code comes from there too and counts as hits. The warm-up runs
  // get that over with. They read the hits as well, so that DiskCacheHits is translated before the runs that matter.
  constexpr int WarmUpRuns = 2;
  // Not more, because FEX translates code in another way once its page has changed four times.
  constexpr int Runs = 2;
  uint64_t Hits[WarmUpRuns + Runs] {};
  for (int Run = 0; Run < WarmUpRuns + Runs; ++Run) {
    CAPTURE(Run);
    RunCode(Run);
    if (Stats) {
      Hits[Run] = DiskCacheHits(Stats);
    }
  }
  if (Stats) {
    CHECK(Hits[WarmUpRuns + Runs - 1] - Hits[WarmUpRuns - 1] >= Runs);
  }
}

// The cache leaves the target of a jump out when it compares a block with the guest's code, but the block still has to notice when the
// target changes. Here, nothing but the target is on the second page.
TEST_CASE("DiskCache: change a jump target on the next page") {
  // Only the pages in use take memory.
  constexpr size_t Pages = 0x4000;
  auto Code = static_cast<uint8_t*>(
    mmap(nullptr, PageSize * Pages, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
  REQUIRE(Code != MAP_FAILED);

  // Where the targets are and what they return is random. An earlier start of this test could have stored the same blocks otherwise, and
  // hits on those would hide that the jump missed.
  uint32_t Random {};
  REQUIRE(getrandom(&Random, sizeof(Random), 0) == sizeof(Random));
  uint8_t* TargetPage = Code + Random % (Pages - 2) * PageSize;

  // mov eax, Random + i; ret. All targets are in front of the jump, so FEX doesn't translate them with it.
  uint8_t* Targets[4];
  for (uint32_t i = 0; i < std::size(Targets); ++i) {
    Targets[i] = TargetPage + i * 64;
    const uint32_t Result = Random + i;
    Targets[i][0] = 0xB8;
    memcpy(Targets[i] + 1, &Result, sizeof(Result));
    Targets[i][5] = 0xC3;
  }

  // jmp rel32, with the page boundary behind the opcode
  uint8_t* Entry = Code + PageSize * (Pages - 1) - 1;
  Entry[0] = 0xE9;

  // Each run has a target of its own, so a hit is from a block that was stored with another target.
  CheckHits([&](int Run) {
    REQUIRE(Run < std::ssize(Targets));
    const int32_t Rel = static_cast<int32_t>(Targets[Run] - (Entry + 5));
    memcpy(Entry + 1, &Rel, sizeof(Rel));
    CHECK(reinterpret_cast<uint32_t (*)()>(Entry)() == Random + Run);
  });
  munmap(Code, PageSize * Pages);
}

// Start of the program in memory, from the linker.
extern "C" char __ehdr_start[];

// Page-aligned, so its page is behind the file's data. The kernel maps zeroed memory for it.
alignas(PageSize) static volatile uint32_t ZeroedData;

// The immediate matters. Without it, FEX calculates the address from the offset in the guest's code, and the cache doesn't check where that
// points. The function has a page of its own, so that mprotect drops nothing else.
__attribute__((naked, noinline, aligned(PageSize))) static void IncrementZeroedData() {
  __asm__("add dword ptr [rip + %c0], 1;"
          "ret;"
          ".balign %c1, 0xCC;"
          :
          : "i"(&ZeroedData), "i"(PageSize));
}

TEST_CASE("DiskCache: code that changes its program's zeroed data") {
  SECTION("Program is mapped once") {}
  SECTION("Start of the program's file is mapped again below it") {
    const int FD = open("/proc/self/exe", O_RDONLY);
    REQUIRE(FD != -1);
    const auto Below = mmap(__ehdr_start - PageSize * 16, PageSize, PROT_READ, MAP_PRIVATE | MAP_FIXED_NOREPLACE, FD, 0);
    close(FD);
    REQUIRE(Below != MAP_FAILED);
  }

  auto CodePage = reinterpret_cast<void*>(&IncrementZeroedData);
  CheckHits([&](int) {
    const uint32_t Before = ZeroedData;
    IncrementZeroedData();
    CHECK(ZeroedData == Before + 1);
    REQUIRE(mprotect(CodePage, PageSize, PROT_READ) == 0);
    REQUIRE(mprotect(CodePage, PageSize, PROT_READ | PROT_EXEC) == 0);
  });
}
