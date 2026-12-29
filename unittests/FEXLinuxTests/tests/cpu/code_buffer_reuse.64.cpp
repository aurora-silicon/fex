// Code that keeps running survives a full code buffer, and code that changed doesn't.
//
// FEX writes translations into a code buffer of a fixed size. When it is full, FEX starts a new, larger one (up to a limit) and
// every block has to be found again. Code that still runs should move to the new buffer instead of being translated again: a game
// that fills the buffer while it plays otherwise stalls while its whole working set is translated again. Whether code moved is
// invisible to the guest other than in speed, so the test reads FEX's own compile count instead of timing anything. Every call
// checks its result, so moving a translation of code that has since changed would fail.
//
// Run it with FEX_INITIALCODEBUFFERSIZE=16777216: the first code buffer is too large to get full otherwise.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// From FEXCore/Utils/SHMStats.h, which only ever appends to these. A guest can't include it, it would need FEX's arch defines.
struct StatsHeader {
  uint8_t Version;
  uint8_t AppType;
  uint16_t ThreadStatsSize;
  char FEXVersion[48];
  uint32_t Head;
};

constexpr size_t JITCountOffset = 8 + 8 * 8;
constexpr size_t JITBytesOffset = 8 + 12 * 8;
constexpr size_t JITReuseCountOffset = 8 + 13 * 8;

static const uint8_t* Stats;

static bool HasStat(size_t StatOffset) {
  return StatOffset + sizeof(uint64_t) <= reinterpret_cast<const StatsHeader*>(Stats)->ThreadStatsSize;
}

static uint64_t SumStat(size_t StatOffset) {
  if (!HasStat(StatOffset)) {
    return 0;
  }
  auto Header = reinterpret_cast<const StatsHeader*>(Stats);
  uint64_t Sum {};
  for (uint32_t Offset = std::atomic_ref(const_cast<uint32_t&>(Header->Head)).load(); Offset;) {
    auto Thread = Stats + Offset;
    Sum += std::atomic_ref(*const_cast<uint64_t*>(reinterpret_cast<const uint64_t*>(Thread + StatOffset))).load();
    Offset = std::atomic_ref(*const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(Thread))).load();
  }
  return Sum;
}

// A function of Count register instructions that returns a value only its Seed decides, so no two are the same code.
static void WriteFunction(uint8_t* Code, uint32_t Seed, int Count) {
  size_t Size = 0;
  // mov eax, Seed
  Code[Size++] = 0xB8;
  memcpy(Code + Size, &Seed, 4);
  Size += 4;
  for (int i = 0; i < Count; ++i) {
    // add eax, imm32
    Code[Size++] = 0x05;
    const uint32_t Imm = Seed * 131 + i;
    memcpy(Code + Size, &Imm, 4);
    Size += 4;
    // xor ecx, eax
    Code[Size++] = 0x31;
    Code[Size++] = 0xC1;
  }
  Code[Size++] = 0xC3;
}

static uint32_t Expected(uint32_t Seed, int Count) {
  uint32_t Value = Seed;
  for (int i = 0; i < Count; ++i) {
    Value += Seed * 131 + i;
  }
  return Value;
}

__attribute__((noinline)) static uint32_t Call(const uint8_t* Code) {
  // Only touches caller saved registers.
  return reinterpret_cast<uint32_t (*)()>(const_cast<uint8_t*>(Code))();
}

static uint8_t* MapCode(size_t Size) {
  auto Code = static_cast<uint8_t*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Code != MAP_FAILED);
  return Code;
}

TEST_CASE("Running code survives a full code buffer") {
  // CMake sets this for this test. Without it this isn't running under FEX's test harness.
  if (!getenv("FEX_PROFILESTATS")) {
    SUCCEED("Needs FEX's compile counts");
    return;
  }

  char Path[64];
  snprintf(Path, sizeof(Path), "/dev/shm/fex-%d-stats", getpid());
  int FD = open(Path, O_RDONLY);
  REQUIRE(FD != -1);
  struct stat Info {};
  REQUIRE(fstat(FD, &Info) == 0);
  Stats = static_cast<const uint8_t*>(mmap(nullptr, Info.st_size, PROT_READ, MAP_SHARED, FD, 0));
  REQUIRE(Stats != MAP_FAILED);

  // The working set: a few functions that keep running.
  constexpr int Hot = 64;
  constexpr int HotLength = 32;
  constexpr size_t HotStride = 1024;
  auto HotCode = MapCode(Hot * HotStride);
  uint32_t HotSeeds[Hot];
  for (int i = 0; i < Hot; ++i) {
    HotSeeds[i] = i;
    WriteFunction(HotCode + i * HotStride, HotSeeds[i], HotLength);
  }
  int WrongResults = 0;
  auto RunHot = [&] {
    for (int i = 0; i < Hot; ++i) {
      WrongResults += Call(HotCode + i * HotStride) != Expected(HotSeeds[i], HotLength);
    }
  };
  // Twice, so the loop and its callees are translated too.
  RunHot();
  RunHot();

  // Code that runs once. Each batch maps its pages again, so it mostly lands where the previous batch's different code was.
  constexpr int Batch = 256;
  constexpr int ColdLength = 280;
  constexpr size_t ColdStride = 2048;
  const size_t ColdSize = Batch * ColdStride;
  uint8_t* ColdCode = MapCode(ColdSize);
  uint32_t Seed = Hot;
  auto RunColdBatch = [&] {
    munmap(ColdCode, ColdSize);
    ColdCode = MapCode(ColdSize);
    for (int i = 0; i < Batch; ++i) {
      WriteFunction(ColdCode + i * ColdStride, Seed, ColdLength);
      WrongResults += Call(ColdCode + i * ColdStride) != Expected(Seed, ColdLength);
      ++Seed;
    }
  };

  // Until enough was translated to fill the first two code buffers (16 MB, then 32 MB).
  const uint64_t BytesAtStart = SumStat(JITBytesOffset);
  const uint64_t ReuseAtStart = SumStat(JITReuseCountOffset);
  uint64_t HotCompiles = 0;
  int Batches = 0;
  while (SumStat(JITBytesOffset) - BytesAtStart < 64 * 1024 * 1024) {
    RunColdBatch();
    const auto Before = SumStat(JITCountOffset);
    RunHot();
    HotCompiles += SumStat(JITCountOffset) - Before;
    ++Batches;
  }

  INFO("Compiles while running " << Hot << " hot functions after each of " << Batches << " batches: " << HotCompiles << ", blocks reused: "
                                 << SumStat(JITReuseCountOffset) - ReuseAtStart);
  CHECK(HotCompiles < Hot);
  if (HasStat(JITReuseCountOffset)) {
    // Otherwise no buffer filled up and nothing was tested.
    CHECK(SumStat(JITReuseCountOffset) - ReuseAtStart >= Hot);
  }

  // Code that changes after the buffer its translation is in was replaced must not come back. Translate the working set in this
  // buffer, fill it without running that code, then change every function before it runs again. A canary that runs after each
  // batch shows when the buffer was replaced: it is copied over then, when it runs or ahead of that.
  auto Canary = MapCode(4096);
  WriteFunction(Canary, 12345, HotLength);
  RunHot();
  Call(Canary);
  // At most as much as the largest code buffer holds, by when the buffer of the working set was replaced.
  const auto BytesBeforeFill = SumStat(JITBytesOffset);
  bool CanaryCopied = false;
  while (!CanaryCopied && SumStat(JITBytesOffset) - BytesBeforeFill < 128 * 1024 * 1024) {
    const auto Before = SumStat(JITReuseCountOffset);
    RunColdBatch();
    WrongResults += Call(Canary) != Expected(12345, HotLength);
    CanaryCopied = SumStat(JITReuseCountOffset) != Before;
  }
  if (HasStat(JITReuseCountOffset)) {
    // FEX copies blocks out of a replaced buffer, so the canary was copied when its buffer was replaced.
    CHECK(CanaryCopied);
  }
  for (int i = 0; i < Hot; ++i) {
    HotSeeds[i] += 1000;
    WriteFunction(HotCode + i * HotStride, HotSeeds[i], HotLength);
  }
  RunHot();
  CHECK(WrongResults == 0);
}
