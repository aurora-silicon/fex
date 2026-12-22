// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/VDSOLayout.h>

#include <cerrno>
#include <cstdint>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

TEST_CASE("VDSOLayout - 32-bit generated code scan aligns on 4K, 16K, and 64K hosts") {
  // Negative control: the legacy hardcoded 0xFFFF'E000 start is misaligned on 16 KiB and 64 KiB hosts
  // and subtracting HostPageSize never reaches 0, causing unsigned underflow.
  CHECK((0xFFFF'E000ULL % 16384ULL) != 0);
  CHECK((0xFFFF'E000ULL % 65536ULL) != 0);

  for (size_t HostPageSize : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    const auto Plan = FEXCore::Utils::ComputeVDSOGeneratedCode32BitScanPlan(HostPageSize);
    REQUIRE(Plan.Valid());
    CHECK(Plan.MapSize == HostPageSize);
    CHECK(Plan.Step == HostPageSize);
    CHECK((Plan.StartHint % HostPageSize) == 0);
    CHECK((Plan.MinAddr % HostPageSize) == 0);
    CHECK(Plan.StartHint + Plan.MapSize <= std::numeric_limits<uint32_t>::max());
    CHECK(Plan.MinAddr >= 16ULL * FEXCore::Utils::FEX_PAGE_SIZE);
  }

  CHECK(FEXCore::Utils::ComputeVDSOGeneratedCode32BitScanPlan(4096).StartHint == 0xFFFF'E000ULL);
  CHECK(FEXCore::Utils::ComputeVDSOGeneratedCode32BitScanPlan(16384).StartHint == 0xFFFF'8000ULL);
  CHECK(FEXCore::Utils::ComputeVDSOGeneratedCode32BitScanPlan(65536).StartHint == 0xFFFE'0000ULL);

  // Invalid / small page sizes clamp safely to 4 KiB.
  CHECK(FEXCore::Utils::NormalizeVDSOHostPageSize(-1L) == FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(FEXCore::Utils::NormalizeVDSOHostPageSize(0L) == FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(FEXCore::Utils::NormalizeVDSOHostPageSize(12288L) == FEXCore::Utils::FEX_PAGE_SIZE);
}

TEST_CASE("VDSOLayout - VDSO thunk scan aligns size and hint to host page size") {
  constexpr size_t MinElf = 52; // sizeof(Elf32_Ehdr)

  // Negative control: 8 KiB VDSO aligned only to 4 KiB yields misaligned hints on 16 KiB / 64 KiB hosts.
  constexpr uint64_t LegacyAligned8K = FEXCore::AlignUp(5000ULL, FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(((1ULL << 47) - LegacyAligned8K) % 16384ULL != 0);
  CHECK(((1ULL << 47) - LegacyAligned8K) % 65536ULL != 0);

  for (size_t HostPageSize : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    for (int64_t FileSize : {int64_t {64}, int64_t {5000}, int64_t {8192}, int64_t {20480}, int64_t {70000}}) {
      for (bool Is64Bit : {true, false}) {
        const auto Plan = FEXCore::Utils::ComputeVDSOThunkScanPlan(Is64Bit, 48, FileSize, MinElf, HostPageSize);
        REQUIRE(Plan.Valid());
        CHECK(Plan.MapSize >= static_cast<uint64_t>(FileSize));
        CHECK((Plan.MapSize % HostPageSize) == 0);
        CHECK((Plan.StartHint % HostPageSize) == 0);
        CHECK((Plan.MinAddr % HostPageSize) == 0);
        CHECK(Plan.Step == HostPageSize);

        if (Is64Bit) {
          CHECK(Plan.StartHint + Plan.MapSize == (1ULL << 47));
        } else {
          CHECK(Plan.StartHint + Plan.MapSize <= std::numeric_limits<uint32_t>::max());
          CHECK(Plan.StartHint + Plan.MapSize == 0x1'0000'0000ULL - HostPageSize);
        }
      }
    }
  }
}

TEST_CASE("VDSOLayout - Rejects lseek errors, undersized files, and oversized mappings") {
  constexpr size_t MinElf = 52;

  // Negative control: lseek() failure (-1) must be rejected instead of wrapping to SIZE_MAX.
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOThunkScanPlan(true, 48, -1, MinElf, 16384).Valid());
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOThunkScanPlan(false, 48, -1, MinElf, 16384).Valid());
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOThunkScanPlan(true, 48, 0, MinElf, 16384).Valid());
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOThunkScanPlan(true, 48, 51, MinElf, 16384).Valid());

  // Overflowing or space-exhausting file sizes fail cleanly.
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOThunkScanPlan(true, 48, std::numeric_limits<int64_t>::max(), MinElf, 16384).Valid());
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOThunkScanPlan(false, 48, 0x1'0000'0000LL, MinElf, 16384).Valid());
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOThunkScanPlan(true, 36, (1LL << 36), MinElf, 16384).Valid());
}

TEST_CASE("VDSOLayout - ScanVDSOTopDown terminates cleanly without underflow") {
  constexpr uint64_t PageSize = 16384;
  const FEXCore::Utils::VDSOTopDownScanPlan Plan {
    .MapSize = PageSize,
    .StartHint = 5 * PageSize,
    .MinAddr = 2 * PageSize,
    .Step = PageSize,
  };

  std::vector<uint64_t> Visited;
  void* Exhausted = FEXCore::Utils::ScanVDSOTopDown(Plan, [&](uint64_t Addr, uint64_t MapSize) -> void* {
    CHECK(MapSize == PageSize);
    CHECK((Addr % PageSize) == 0);
    Visited.push_back(Addr);
    return nullptr;
  });

  CHECK(Exhausted == nullptr);
  REQUIRE(Visited.size() == 4);
  CHECK(Visited[0] == 5 * PageSize);
  CHECK(Visited[1] == 4 * PageSize);
  CHECK(Visited[2] == 3 * PageSize);
  CHECK(Visited[3] == 2 * PageSize);

  // Succeeds when an intermediate address becomes available.
  Visited.clear();
  void* Found = FEXCore::Utils::ScanVDSOTopDown(Plan, [&](uint64_t Addr, uint64_t) -> void* {
    Visited.push_back(Addr);
    if (Addr == 3 * PageSize) {
      return reinterpret_cast<void*>(Addr);
    }
    return nullptr;
  });

  CHECK(Found == reinterpret_cast<void*>(3 * PageSize));
  REQUIRE(Visited.size() == 3);
}

TEST_CASE("VDSOLayout - Kernel MAP_FIXED_NOREPLACE rejects sub-page hints and accepts aligned scan") {
  const size_t HostPageSize = FEXCore::Utils::NormalizeVDSOHostPageSize(sysconf(_SC_PAGESIZE));

  // Reserve a 2-page window so we have a guaranteed-free aligned address and can release the top page.
  void* Window = ::mmap(nullptr, 2 * HostPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Window != MAP_FAILED);
  const auto Base = reinterpret_cast<uint64_t>(Window);
  REQUIRE(::munmap(Window, 2 * HostPageSize) == 0);

  // Sub-host-page-aligned hint fails MAP_FIXED_NOREPLACE with EINVAL.
  errno = 0;
  void* Misaligned = ::mmap(reinterpret_cast<void*>(Base + HostPageSize / 2), HostPageSize, PROT_READ | PROT_WRITE,
                            MAP_FIXED_NOREPLACE | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(Misaligned == MAP_FAILED);
  CHECK(errno == EINVAL);

  // Aligned top-down scan succeeds on the first free host-page-aligned candidate.
  const FEXCore::Utils::VDSOTopDownScanPlan Plan {
    .MapSize = HostPageSize,
    .StartHint = Base + HostPageSize,
    .MinAddr = Base,
    .Step = HostPageSize,
  };
  void* Mapped = FEXCore::Utils::ScanVDSOTopDown(Plan, [&](uint64_t Addr, uint64_t MapSize) -> void* {
    void* Ptr = ::mmap(reinterpret_cast<void*>(Addr), MapSize, PROT_READ | PROT_WRITE,
                       MAP_FIXED_NOREPLACE | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return Ptr == MAP_FAILED ? nullptr : Ptr;
  });
  REQUIRE(Mapped != nullptr);
  CHECK((reinterpret_cast<uint64_t>(Mapped) % HostPageSize) == 0);
  REQUIRE(::munmap(Mapped, HostPageSize) == 0);
}

TEST_CASE("VDSOLayout - NeedsVDSOGeneratedCodePage avoids wasted 64-bit page and preserves 32-bit sigreturn") {
  // Negative control: legacy condition `HasCallbackRet && (!Is64Bit || (HasSig32 && HasRtSig32))`
  // returned false for 64-bit guests (allocating an unused host page on every 64-bit launch)
  // and returned true for 32-bit guests missing sigreturn symbols (skipping fallback generation).
  auto LegacySkip = [](bool Is64Bit, bool HasCb, bool HasSig, bool HasRtSig) {
    return HasCb && (!Is64Bit || (HasSig && HasRtSig));
  };
  CHECK_FALSE(LegacySkip(true, true, false, false));
  CHECK(LegacySkip(false, true, false, false));

  // Fixed policy:
  // 64-bit with __fex_callback_ret resolved needs NO fallback page.
  CHECK_FALSE(FEXCore::Utils::NeedsVDSOGeneratedCodePage(true, true, false, false));
  CHECK_FALSE(FEXCore::Utils::NeedsVDSOGeneratedCodePage(true, true, true, true));
  // 64-bit missing __fex_callback_ret still allocates the fallback page.
  CHECK(FEXCore::Utils::NeedsVDSOGeneratedCodePage(true, false, false, false));

  // 32-bit needs all three trampolines (__fex_callback_ret, __kernel_sigreturn, __kernel_rt_sigreturn).
  CHECK(FEXCore::Utils::NeedsVDSOGeneratedCodePage(false, true, false, false));
  CHECK(FEXCore::Utils::NeedsVDSOGeneratedCodePage(false, true, true, false));
  CHECK(FEXCore::Utils::NeedsVDSOGeneratedCodePage(false, true, false, true));
  CHECK(FEXCore::Utils::NeedsVDSOGeneratedCodePage(false, false, true, true));
  CHECK_FALSE(FEXCore::Utils::NeedsVDSOGeneratedCodePage(false, true, true, true));
}

TEST_CASE("VDSOLayout - ELF range, symbol count, and bounded string helpers prevent SIGFPE and OOB") {
  CHECK(FEXCore::Utils::ValidateVDSOByteRange(4096, 64, 128));
  CHECK(FEXCore::Utils::ValidateVDSOByteRange(4096, 4096, 0));
  CHECK_FALSE(FEXCore::Utils::ValidateVDSOByteRange(4096, 4097, 0));
  CHECK_FALSE(FEXCore::Utils::ValidateVDSOByteRange(4096, 4000, 128));
  CHECK_FALSE(FEXCore::Utils::ValidateVDSOByteRange(4096, std::numeric_limits<uint64_t>::max(), 1));

  // Zero or undersized sh_entsize returns 0 instead of dividing by zero or reading past struct bounds.
  CHECK(FEXCore::Utils::ComputeVDSOSymbolCount(256, 0, 24) == 0);
  CHECK(FEXCore::Utils::ComputeVDSOSymbolCount(256, 16, 24) == 0);
  CHECK(FEXCore::Utils::ComputeVDSOSymbolCount(240, 24, 24) == 10);
  CHECK(FEXCore::Utils::ComputeVDSOSymbolCount(250, 24, 24) == 10);

  // Bounded string table reads reject unterminated tails and out-of-range offsets.
  const char StrTab[] = {'\0', '_', 'v', 'd', 's', 'o', '\0', 'b', 'a', 'd'};
  const auto Ok = FEXCore::Utils::ReadVDSOBoundedString(StrTab, sizeof(StrTab), 1);
  REQUIRE(Ok.has_value());
  CHECK(*Ok == "_vdso");

  CHECK_FALSE(FEXCore::Utils::ReadVDSOBoundedString(nullptr, sizeof(StrTab), 0).has_value());
  CHECK_FALSE(FEXCore::Utils::ReadVDSOBoundedString(StrTab, sizeof(StrTab), sizeof(StrTab)).has_value());
  CHECK_FALSE(FEXCore::Utils::ReadVDSOBoundedString(StrTab, sizeof(StrTab), 7).has_value());
}
