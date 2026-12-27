// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Utils/Allocator/HostAllocator.h"
#include <FEXCore/Utils/Allocator.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <sys/mman.h>

TEST_CASE("Allocator64: occupied prefix follows replacements and hole reuse", "[Allocator64]") {
  const size_t Page = FEXCore::Allocator::GetHostPageSize();
  constexpr int Flags = MAP_PRIVATE | MAP_ANONYMOUS;
  // One page for the allocator, 64 MiB for its arena, then a single slab.
  const size_t Header = Page + 64 * 1024 * 1024;
  const size_t Size = Header + 521 * Page;
  auto* const Area = static_cast<uint8_t*>(::mmap(nullptr, Size, PROT_NONE, Flags, -1, 0));
  REQUIRE(Area != MAP_FAILED);
  REQUIRE(reinterpret_cast<uintptr_t>(Area) >= 0x1'0000'0000ULL);
  fextl::vector<FEXCore::Allocator::MemoryRegion> Regions {{Area, Size}};
  const auto Release = [=](Alloc::HostAllocator* Allocator) {
    // The allocator owns the slab. Its own storage and arena are intrusive.
    std::destroy_at(Allocator);
    ::munmap(Area, Header);
  };
  std::unique_ptr<Alloc::HostAllocator, decltype(Release)> Allocator {
    Alloc::OSAllocator::Create64BitAllocatorWithRegions(Regions).release(), Release};

  const auto Map = [&](size_t Pages, uint8_t* Address = nullptr, int ExtraFlags = 0) {
    return static_cast<uint8_t*>(Allocator->Mmap(Address, Pages * Page, PROT_READ | PROT_WRITE, Flags | ExtraFlags, -1, 0));
  };
  auto* const Base = Map(256);
  REQUIRE(Base >= Area + Header);
  REQUIRE(Base <= Area + Size - 256 * Page);

  SECTION("Replacing inside the prefix rewinds the cursor without hiding the next free range") {
    REQUIRE(Map(1, Base, MAP_FIXED) == Base);
    REQUIRE(Map(16) == Base + 256 * Page);
    REQUIRE(Map(32, Base + 260 * Page, MAP_FIXED) == Base + 260 * Page);
    REQUIRE(Map(2) == Base + 292 * Page);
    REQUIRE(Allocator->Munmap(Base + 63 * Page, 65 * Page) == 0);
    REQUIRE(Map(1, Base + 255 * Page, MAP_FIXED) == Base + 255 * Page);
    REQUIRE(Map(65) == Base + 63 * Page);
  }

  SECTION("Hints beyond a hole and failed mappings cannot extend the prefix through it") {
    Base[64 * Page] = 42;
    REQUIRE(Allocator->Munmap(Base + 32 * Page, 32 * Page) == 0);
    REQUIRE(Map(4, Base + 300 * Page) == Base + 300 * Page);
    REQUIRE(Map(33, Base + 32 * Page, MAP_FIXED_NOREPLACE) == reinterpret_cast<void*>(-EEXIST));
    REQUIRE(Allocator->Mmap(Base + 32 * Page, 32 * Page, PROT_READ, MAP_PRIVATE | MAP_FIXED, -1, 0) == reinterpret_cast<void*>(-EBADF));
    REQUIRE(Map(1, Base, MAP_FIXED) == Base);
    REQUIRE(Map(32) == Base + 32 * Page);
    CHECK(Base[64 * Page] == 42);
  }

  SECTION("Repeated splits of a full slab reuse exactly the freed pages") {
    const size_t Pages = (Area + Size - Base) / Page;
    REQUIRE(Map(Pages - 256) == Base + 256 * Page);
    constexpr std::array<size_t, 8> Counts {1, 2, 7, 63, 64, 65, 127, 129};
    for (size_t I = 0; I < Pages; ++I) {
      const size_t Count = Counts[I % Counts.size()];
      const size_t Start = I % (Pages - Count + 1);
      CAPTURE(Start, Count);
      auto* const Hole = Base + Start * Page;
      REQUIRE(Allocator->Munmap(Hole, Count * Page - 1) == 0);
      REQUIRE(Allocator->Munmap(Hole, Page) == 0);
      if (Start && I % 2) {
        REQUIRE(Map(1, Base, MAP_FIXED) == Base);
      }
      REQUIRE(Map(Count) == Hole);
      REQUIRE(Map(1) == reinterpret_cast<void*>(-ENOMEM));
    }
  }
}
