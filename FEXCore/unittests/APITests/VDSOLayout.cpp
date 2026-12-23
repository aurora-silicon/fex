// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/VDSOLayout.h>

#include <cerrno>
#include <cstdint>
#include <elf.h>
#include <limits>
#include <span>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

TEST_CASE("VDSOLayout - Host page size") {
  // Invalid / small page sizes clamp safely to 4 KiB.
  CHECK(FEXCore::Utils::NormalizeVDSOHostPageSize(-1L) == FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(FEXCore::Utils::NormalizeVDSOHostPageSize(0L) == FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(FEXCore::Utils::NormalizeVDSOHostPageSize(12288L) == FEXCore::Utils::FEX_PAGE_SIZE);
}

TEST_CASE("VDSOLayout - VDSO scan aligns size and hint to host page size") {
  // Negative control: 8 KiB VDSO aligned only to 4 KiB yields misaligned hints on 16 KiB / 64 KiB hosts.
  constexpr uint64_t LegacyAligned8K = FEXCore::AlignUp(5000ULL, FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(((1ULL << 47) - LegacyAligned8K) % 16384ULL != 0);
  CHECK(((1ULL << 47) - LegacyAligned8K) % 65536ULL != 0);

  for (size_t HostPageSize : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    for (uint64_t ImageSize : {uint64_t {64}, uint64_t {5000}, uint64_t {8192}, uint64_t {20480}, uint64_t {70000}}) {
      for (bool Is64Bit : {true, false}) {
        const auto Plan = FEXCore::Utils::ComputeVDSOScanPlan(Is64Bit, 48, ImageSize, HostPageSize);
        REQUIRE(Plan.Valid());
        CHECK(Plan.MapSize >= ImageSize);
        CHECK((Plan.MapSize % HostPageSize) == 0);
        CHECK((Plan.StartHint % HostPageSize) == 0);
        CHECK((Plan.MinAddr % HostPageSize) == 0);
        CHECK(Plan.Step == HostPageSize);

        // The last page isn't used with 4 KiB pages, as x86-64 kernels refuse to map it.
        if (Is64Bit) {
          CHECK(Plan.StartHint + Plan.MapSize == (1ULL << 47) - (HostPageSize == 4096 ? HostPageSize : 0));
          if (ImageSize <= 65536) {
            // Not in the range that wine-preloader maps
            CHECK(Plan.StartHint >= 0x7FFFFFFF0000ULL);
          }
        } else {
          CHECK(Plan.StartHint + Plan.MapSize <= std::numeric_limits<uint32_t>::max());
          CHECK(Plan.StartHint + Plan.MapSize == 0x1'0000'0000ULL - HostPageSize);
        }
      }
    }
  }
}

TEST_CASE("VDSOLayout - Rejects empty and oversized mappings") {
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOScanPlan(true, 48, 0, 16384).Valid());

  // Overflowing or space-exhausting sizes fail cleanly.
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOScanPlan(true, 48, std::numeric_limits<uint64_t>::max(), 16384).Valid());
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOScanPlan(false, 48, 0x1'0000'0000ULL, 16384).Valid());
  CHECK_FALSE(FEXCore::Utils::ComputeVDSOScanPlan(true, 36, (1ULL << 36), 16384).Valid());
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
    return reinterpret_cast<void*>(-EEXIST);
  });

  CHECK(Exhausted == reinterpret_cast<void*>(-EEXIST));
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
    return reinterpret_cast<void*>(-EEXIST);
  });

  CHECK(Found == reinterpret_cast<void*>(3 * PageSize));
  REQUIRE(Visited.size() == 3);

  // No other address helps against another error.
  Visited.clear();
  void* NoMemory = FEXCore::Utils::ScanVDSOTopDown(Plan, [&](uint64_t Addr, uint64_t) -> void* {
    Visited.push_back(Addr);
    return reinterpret_cast<void*>(-ENOMEM);
  });

  CHECK(NoMemory == reinterpret_cast<void*>(-ENOMEM));
  CHECK(Visited.size() == 1);

  void* InvalidPlan = FEXCore::Utils::ScanVDSOTopDown({}, [&](uint64_t Addr, uint64_t) { return reinterpret_cast<void*>(Addr); });
  CHECK(InvalidPlan == reinterpret_cast<void*>(-EINVAL));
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
    void* Ptr = ::mmap(reinterpret_cast<void*>(Addr), MapSize, PROT_READ | PROT_WRITE, MAP_FIXED_NOREPLACE | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return Ptr == MAP_FAILED ? reinterpret_cast<void*>(-errno) : Ptr;
  });
  REQUIRE((Mapped == reinterpret_cast<void*>(Base) || Mapped == reinterpret_cast<void*>(Base + HostPageSize)));
  CHECK((reinterpret_cast<uint64_t>(Mapped) % HostPageSize) == 0);
  REQUIRE(::munmap(Mapped, HostPageSize) == 0);
}

TEST_CASE("VDSOLayout - Finds functions of a vDSO whether it was relocated or not") {
  constexpr uint64_t Image = 0x7F71'4711'5000;
  constexpr uint64_t Function = 0x4B8;
  // Where a function is that the image has at this offset, if the image is linked for this address.
  const auto FunctionAddress = [](uint64_t LinkedFor) {
    const Elf64_Phdr Headers[] = {
      {.p_type = PT_PHDR, .p_offset = 0x40, .p_vaddr = LinkedFor + 0x40},
      {.p_type = PT_LOAD, .p_offset = 0, .p_vaddr = LinkedFor},
      {.p_type = PT_DYNAMIC, .p_offset = 0x1A0, .p_vaddr = LinkedFor + 0x1A0},
    };
    const Elf64_Sym Symbol {.st_value = LinkedFor + Function};
    return FEXCore::Utils::ComputeVDSOLoadBias(Image, std::span<const Elf64_Phdr> {Headers}) + Symbol.st_value;
  };

  // Linux
  CHECK(FunctionAddress(0) == Image + Function);
  // QEMU has relocated it to where it is.
  CHECK(FunctionAddress(Image) == Image + Function);
  // Old x86-64 kernels link theirs for this address.
  CHECK(FunctionAddress(0xFFFF'FFFF'FF70'0000) == Image + Function);

  CHECK(FEXCore::Utils::ComputeVDSOLoadBias(Image, std::span<const Elf64_Phdr> {}) == Image);
}

TEST_CASE("VDSOLayout - Symbol count and bounded string helpers prevent SIGFPE and OOB") {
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
