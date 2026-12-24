// SPDX-License-Identifier: MIT
#include "Interface/Core/LookupCache.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

using L1Set = FEXCore::LookupCache::L1Set;
using FEXCore::LookupCache;

namespace {
// Where a lookup with a table of NumSets sets looks for Address
size_t Slot(uint64_t Address, size_t NumSets) {
  return LookupCache::HashL1Index(Address) & (NumSets - 1);
}

bool Insert(std::vector<L1Set>& Table, size_t NumSets, uint64_t Address) {
  auto& Set = Table[Slot(Address, NumSets)];
  for (auto& Way : Set.Ways) {
    if (!Way.GuestCode) {
      Way = {Address + 0x1000'0000, Address};
      return true;
    }
  }
  return false;
}

bool Finds(const std::vector<L1Set>& Table, size_t NumSets, uint64_t Address) {
  const auto& Set = Table[Slot(Address, NumSets)];
  for (const auto& Way : Set.Ways) {
    if (Way.GuestCode == Address && Way.HostCode == Address + 0x1000'0000) {
      return true;
    }
  }
  return false;
}
} // namespace

TEST_CASE("LookupCacheL1 - a growing table gets a set for each block, but not more than it can have") {
  constexpr size_t Min = LookupCache::MIN_L1_SETS, Max = LookupCache::MAX_L1_SETS;
  for (size_t NumSets = Min; NumSets <= Max; NumSets *= 2) {
    for (const size_t NumBlocks : {size_t {0}, size_t {1}, Min / 2, Min, Min + 1, Min * 5, Max / 2 + 1, Max, Max + 1, Max * 100}) {
      CAPTURE(NumSets, NumBlocks);
      const auto Grown = LookupCache::GrownL1Sets(NumSets, NumBlocks);
      CHECK(std::has_single_bit(Grown));
      CHECK(Grown >= NumSets);
      CHECK(Grown <= Max);
      CHECK(Grown >= std::min(NumBlocks, Max));
      // Without end only up to eight times the size for all blocks
      CHECK((Grown > NumSets || NumSets == Max || NumSets >= NumBlocks * 8));
      CHECK((Grown == NumSets || Grown <= std::max(Min, NumBlocks * 2) * 8));
    }
  }
  // This many blocks are enough to keep a size, and one less isn't.
  for (size_t NumSets = Min * 16; NumSets <= Max; NumSets *= 2) {
    CAPTURE(NumSets);
    CHECK(LookupCache::GrownL1Sets(NumSets / 2, NumSets / 16 + 1) == NumSets);
    CHECK(LookupCache::GrownL1Sets(NumSets / 2, NumSets / 16) == NumSets / 2);
  }
  for (size_t NumSets = Min * 2; NumSets < Min * 16; NumSets *= 2) {
    CHECK(LookupCache::GrownL1Sets(NumSets / 2, 0) == NumSets);
  }
  CHECK(LookupCache::GrownL1Sets(Min, 0) == Min * 2);
  CHECK(LookupCache::GrownL1Sets(Min * 4, 0) == Min * 8);
  CHECK(LookupCache::GrownL1Sets(Min * 8, 0) == Min * 8);
  CHECK(LookupCache::GrownL1Sets(Min, Min * 5) == Min * 8);
  CHECK(LookupCache::GrownL1Sets(Min * 8, Min * 5) == Min * 16);
  CHECK(LookupCache::GrownL1Sets(Max, Max) == Max);
}

TEST_CASE("LookupCacheL1 - growing keeps every entry where the larger mask looks for it") {
  constexpr size_t NumSets = 64;
  std::vector<L1Set> Table(NumSets * 2);
  std::vector<uint64_t> Addresses;
  // Two entries per set across all sets, half of them with the new mask bit set
  for (uint64_t Address = 0x400000; Addresses.size() < NumSets * LookupCache::L1_WAYS; Address += 0x10) {
    if (Insert(Table, NumSets, Address)) {
      Addresses.push_back(Address);
    }
  }

  LookupCache::GrowL1Table(Table.data(), NumSets);

  size_t Moved = 0;
  for (auto Address : Addresses) {
    CHECK(Finds(Table, NumSets * 2, Address));
    Moved += Slot(Address, NumSets * 2) >= NumSets;
  }
  CHECK(Moved > 0);
  CHECK(Moved < Addresses.size());
  // Nothing is left behind where a lookup or an invalidation under the new mask wouldn't look
  for (size_t i = 0; i < NumSets * 2; ++i) {
    for (const auto& Way : Table[i].Ways) {
      if (Way.GuestCode) {
        CHECK(Slot(Way.GuestCode, NumSets * 2) == i);
      }
    }
  }
}

TEST_CASE("LookupCacheL1 - shrinking keeps the entries of the upper half that have a free way") {
  constexpr size_t NumSets = 64;
  std::vector<L1Set> Table(NumSets * 2);
  // Lower0 and Lower1 fill the lower set; Colliding shares that set after shrinking and is dropped
  const uint64_t Lower0 = 0x400000;
  const auto Shared = Slot(Lower0, NumSets);
  REQUIRE(Slot(Lower0, NumSets * 2) == Shared);
  uint64_t Lower1 = Lower0 + 0x10;
  while (Slot(Lower1, NumSets * 2) != Shared) {
    Lower1 += 0x10;
  }
  uint64_t Colliding = Lower0 + 0x10;
  while (Slot(Colliding, NumSets * 2) != Shared + NumSets) {
    Colliding += 0x10;
  }
  REQUIRE(Insert(Table, NumSets * 2, Lower0));
  REQUIRE(Insert(Table, NumSets * 2, Lower1));
  REQUIRE(Insert(Table, NumSets * 2, Colliding));
  // The rest of the upper half has a free way each after shrinking
  std::vector<uint64_t> Upper;
  for (uint64_t Address = 0x800000; Upper.size() < NumSets / 4; Address += 0x10) {
    const auto Big = Slot(Address, NumSets * 2);
    if (Big >= NumSets && Big != Shared + NumSets && !Table[Big].Ways[0].GuestCode) {
      REQUIRE(Insert(Table, NumSets * 2, Address));
      Upper.push_back(Address);
    }
  }

  LookupCache::ShrinkL1Table(Table.data(), NumSets);

  for (auto Address : Upper) {
    CHECK(Finds(Table, NumSets, Address));
  }
  CHECK(Finds(Table, NumSets, Lower0));
  CHECK(Finds(Table, NumSets, Lower1));
  CHECK_FALSE(Finds(Table, NumSets, Colliding));
}

TEST_CASE("LookupCacheL1 - clearing removes every entry") {
  constexpr size_t NumSets = 64;
  std::vector<L1Set> Table(NumSets);
  std::vector<uint64_t> Addresses;
  for (uint64_t Address = 0x400000; Addresses.size() < NumSets * LookupCache::L1_WAYS; Address += 0x10) {
    if (Insert(Table, NumSets, Address)) {
      Addresses.push_back(Address);
    }
  }

  LookupCache::ClearL1Table(Table.data(), NumSets);

  for (auto Address : Addresses) {
    CHECK_FALSE(Finds(Table, NumSets, Address));
  }
  for (const auto& Set : Table) {
    for (const auto& Way : Set.Ways) {
      CHECK(Way.GuestCode == 0);
      // A lookup that has just read the old GuestCode must not get a null pointer
      CHECK(Way.HostCode != 0);
    }
  }
}
