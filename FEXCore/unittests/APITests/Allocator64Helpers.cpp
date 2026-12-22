// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Utils/Allocator/HostAllocator.h"
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/Allocator64Helpers.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <sys/mman.h>
#include <unistd.h>

using namespace FEXCore::Utils::Allocator64;

TEST_CASE("Allocator64: MAP_FIXED range validation protects LiveVMARegion metadata", "[Allocator64]") {
  constexpr uintptr_t Base = 0x2'0000'0000ULL;
  constexpr uint64_t Size = 16ULL * 1024 * 1024;
  constexpr size_t Page16K = 16384;
  constexpr uint64_t ManagedPages = 2; // 32 KiB metadata

  // Overlapping metadata pages must be rejected.
  CHECK_FALSE(IsRangeWithinUsableSlab(Base, Size, ManagedPages, Page16K, Base, Base + Page16K));
  CHECK_FALSE(IsRangeWithinUsableSlab(Base, Size, ManagedPages, Page16K, Base + Page16K, Base + 2 * Page16K));
  CHECK_FALSE(IsRangeWithinUsableSlab(Base, Size, ManagedPages, Page16K, Base + Page16K, Base + 3 * Page16K));

  // Starting right after metadata and staying inside RegionEnd is valid.
  CHECK(IsRangeWithinUsableSlab(Base, Size, ManagedPages, Page16K, Base + 2 * Page16K, Base + 3 * Page16K));
  CHECK(IsRangeWithinUsableSlab(Base, Size, ManagedPages, Page16K, Base + Size - Page16K, Base + Size));

  // Extending past RegionEnd is rejected.
  CHECK_FALSE(IsRangeWithinUsableSlab(Base, Size, ManagedPages, Page16K, Base + Size - Page16K, Base + Size + Page16K));
}

TEST_CASE("Allocator64: Munmap clamping protects metadata and handles cross-region / >16TiB ranges", "[Allocator64]") {
  constexpr uintptr_t Base = 0x2'0000'0000ULL;
  constexpr uint64_t Size = 16ULL * 1024 * 1024;
  constexpr size_t Page16K = 16384;
  constexpr uint64_t ManagedPages = 2;

  // Unmapping exclusively inside metadata produces empty usable overlap.
  CHECK_FALSE(ClampMunmapToUsableSlab(Base, Size, ManagedPages, Page16K, Base, Base + 2 * Page16K).has_value());

  // Unmapping overlapping metadata + 3 usable pages clamps strictly to the 3 usable pages.
  const auto ClampedHead = ClampMunmapToUsableSlab(Base, Size, ManagedPages, Page16K, Base, Base + 5 * Page16K);
  REQUIRE(ClampedHead.has_value());
  CHECK(ClampedHead->Begin == Base + 2 * Page16K);
  CHECK(ClampedHead->End == Base + 5 * Page16K);
  CHECK(ClampedHead->FirstPage == 2ULL);
  CHECK(ClampedHead->PageCount == 3ULL);

  // Unmapping extending past RegionEnd clamps to [Usable, RegionEnd) instead of skipping the region.
  const auto ClampedTail = ClampMunmapToUsableSlab(Base, Size, ManagedPages, Page16K, Base + Size - 2 * Page16K, Base + Size + 4 * Page16K);
  REQUIRE(ClampedTail.has_value());
  CHECK(ClampedTail->Begin == Base + Size - 2 * Page16K);
  CHECK(ClampedTail->End == Base + Size);
  CHECK(ClampedTail->PageCount == 2ULL);

  // >16 TiB slab verifies 64-bit page index without uint32_t truncation.
  constexpr uint64_t HugeSize = 32ULL * 1024 * 1024 * 1024 * 1024; // 32 TiB
  constexpr size_t Page4K = 4096;
  const uintptr_t HighAddr = Base + (20ULL * 1024 * 1024 * 1024 * 1024); // 20 TiB offset (> 2^32 4K pages)
  const auto HugeOverlap = ClampMunmapToUsableSlab(Base, HugeSize, 4096, Page4K, HighAddr, HighAddr + Page4K);
  REQUIRE(HugeOverlap.has_value());
  CHECK(HugeOverlap->FirstPage == (20ULL * 1024 * 1024 * 1024 * 1024) / Page4K);
  CHECK(HugeOverlap->FirstPage > UINT32_MAX);
  CHECK(HugeOverlap->PageCount == 1ULL);
}

TEST_CASE("Allocator64: FindSmallestFittingRegionIndex skips sub-page fragments on 16K hosts", "[Allocator64]") {
  const std::array<size_t, 4> Sizes = {0, 4096, 65536, 16384};
  CHECK(FindSmallestFittingRegionIndex(Sizes, 16384) == 3U);
  CHECK(FindSmallestFittingRegionIndex(Sizes, 32768) == 2U);
  CHECK_FALSE(FindSmallestFittingRegionIndex(Sizes, 131072).has_value());
  CHECK_FALSE(FindSmallestFittingRegionIndex(std::span<const size_t> {}, 4096).has_value());
}

TEST_CASE("Allocator64: live OSAllocator_64Bit protects metadata and unmaps cross-boundary ranges", "[Allocator64]") {
  const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  const size_t ObjectAllocAndSlabSize = 80ULL * 1024 * 1024; // 64 MiB ObjectAlloc + 16 MiB slab
  const size_t SecondSlabSize = 16ULL * 1024 * 1024;

  // Reserve two regions strictly above LOWER_BOUND (4 GiB).
  void* Region1 = ::mmap(reinterpret_cast<void*>(0x4000'0000'0000ULL), ObjectAllocAndSlabSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  void* Region2 = ::mmap(reinterpret_cast<void*>(0x4100'0000'0000ULL), SecondSlabSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Region1 != MAP_FAILED);
  REQUIRE(Region2 != MAP_FAILED);
  REQUIRE(reinterpret_cast<uintptr_t>(Region1) >= 0x1'0000'0000ULL);
  REQUIRE(reinterpret_cast<uintptr_t>(Region2) >= 0x1'0000'0000ULL);

  // Include a sub-page fragment (0 bytes) to verify Create64BitAllocatorWithRegions skips it.
  fextl::vector<FEXCore::Allocator::MemoryRegion> Regions;
  Regions.push_back(FEXCore::Allocator::MemoryRegion {.Ptr = nullptr, .Size = 0});
  Regions.push_back(FEXCore::Allocator::MemoryRegion {.Ptr = Region1, .Size = ObjectAllocAndSlabSize});
  Regions.push_back(FEXCore::Allocator::MemoryRegion {.Ptr = Region2, .Size = SecondSlabSize});

  auto Allocator = Alloc::OSAllocator::Create64BitAllocatorWithRegions(Regions);
  REQUIRE(Allocator != nullptr);

  // First allocation activates a live slab and returns a usable page strictly after metadata.
  void* First = Allocator->Mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(reinterpret_cast<intptr_t>(First) > 0);
  const uintptr_t FirstAddr = reinterpret_cast<uintptr_t>(First);

  // Determine the live slab base containing FirstAddr (either Region1 + 64 MiB or Region2 + PageSize).
  const uintptr_t Slab1Base = reinterpret_cast<uintptr_t>(Region1) + 64ULL * 1024 * 1024;
  const uintptr_t Slab2Base = reinterpret_cast<uintptr_t>(Region2) + PageSize;
  const uintptr_t ActiveBase = (FirstAddr >= Slab1Base && FirstAddr < Slab1Base + 16ULL * 1024 * 1024) ? Slab1Base : Slab2Base;
  REQUIRE(FirstAddr > ActiveBase);

  // 1. MAP_FIXED overlapping LiveVMARegion metadata must fail cleanly without corrupting the slab.
  void* FixedMeta = Allocator->Mmap(reinterpret_cast<void*>(ActiveBase), PageSize, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
  CHECK(reinterpret_cast<intptr_t>(FixedMeta) == -ENOMEM);

  // 2. Munmap starting at ActiveBase (overlapping metadata + First) must NOT crash and MUST free First.
  CHECK(Allocator->Munmap(reinterpret_cast<void*>(ActiveBase), (FirstAddr - ActiveBase) + PageSize) == 0);

  // First must now be free again for MAP_FIXED_NOREPLACE.
  void* Realloc = Allocator->Mmap(First, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  CHECK(Realloc == First);

  // 3. Munmap extending past the slab end must still free Realloc (cross-boundary unmap).
  const uintptr_t ActiveEnd = (ActiveBase == Slab1Base) ? (Slab1Base + 16ULL * 1024 * 1024) : (reinterpret_cast<uintptr_t>(Region2) + SecondSlabSize);
  CHECK(Allocator->Munmap(Realloc, (ActiveEnd - reinterpret_cast<uintptr_t>(Realloc)) + 2 * PageSize) == 0);

  void* ReallocAfterCross = Allocator->Mmap(Realloc, PageSize, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  CHECK(ReallocAfterCross == Realloc);
  CHECK(Allocator->Munmap(ReallocAfterCross, PageSize) == 0);

  // Clean up allocator (intrusively mmap'd) and ObjectAlloc backing region.
  auto* RawAlloc = Allocator.release();
  std::destroy_at(RawAlloc);
  ::munmap(RawAlloc, PageSize);
  ::munmap(Region1, 64ULL * 1024 * 1024);
}
