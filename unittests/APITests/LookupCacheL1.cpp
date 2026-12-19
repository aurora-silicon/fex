// SPDX-License-Identifier: MIT
#include "Interface/Core/LookupCache.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

using Entry = FEXCore::LookupCache::LookupCacheEntry;
using FEXCore::LookupCache;

namespace {
// Where a lookup with a table of Size entries looks for Address
size_t Slot(uint64_t Address, size_t Size) {
  return LookupCache::HashL1Index(Address) & (Size - 1);
}

void Insert(std::vector<Entry>& Table, size_t Size, uint64_t Address) {
  Table[Slot(Address, Size)] = {Address + 0x1000'0000, Address};
}

bool Finds(const std::vector<Entry>& Table, size_t Size, uint64_t Address) {
  const auto& E = Table[Slot(Address, Size)];
  return E.GuestCode == Address && E.HostCode == Address + 0x1000'0000;
}
} // namespace

TEST_CASE("LookupCacheL1 - growing keeps every entry where the larger mask looks for it") {
  constexpr size_t Size = 64;
  std::vector<Entry> Table(Size * 2);
  std::vector<uint64_t> Addresses;
  // One entry per slot, half of them with the new mask bit set
  for (uint64_t Address = 0x400000; Addresses.size() < Size; Address += 0x10) {
    if (!Table[Slot(Address, Size)].GuestCode) {
      Insert(Table, Size, Address);
      Addresses.push_back(Address);
    }
  }

  LookupCache::GrowL1Table(Table.data(), Size);

  size_t Moved = 0;
  for (auto Address : Addresses) {
    CHECK(Finds(Table, Size * 2, Address));
    Moved += Slot(Address, Size * 2) >= Size;
  }
  CHECK(Moved > 0);
  CHECK(Moved < Size);
  // Nothing is left behind where a lookup or an invalidation under the new mask wouldn't look
  for (size_t i = 0; i < Size * 2; ++i) {
    if (Table[i].GuestCode) {
      CHECK(Slot(Table[i].GuestCode, Size * 2) == i);
    }
  }
}

TEST_CASE("LookupCacheL1 - shrinking keeps the entries of the upper half that have a free slot") {
  constexpr size_t Size = 64;
  std::vector<Entry> Table(Size * 2);
  // Lower and Colliding share a slot after shrinking: the lower one stays
  const uint64_t Lower = 0x400000;
  const auto Shared = Slot(Lower, Size);
  REQUIRE(Slot(Lower, Size * 2) == Shared);
  uint64_t Colliding = Lower + 0x10;
  while (Slot(Colliding, Size * 2) != Shared + Size) {
    Colliding += 0x10;
  }
  Insert(Table, Size * 2, Lower);
  Insert(Table, Size * 2, Colliding);
  // The rest of the upper half has a free slot each after shrinking
  std::vector<uint64_t> Upper;
  for (uint64_t Address = 0x800000; Upper.size() < Size / 4; Address += 0x10) {
    const auto Big = Slot(Address, Size * 2);
    if (Big >= Size && Big != Shared + Size && !Table[Big].GuestCode) {
      Insert(Table, Size * 2, Address);
      Upper.push_back(Address);
    }
  }

  LookupCache::ShrinkL1Table(Table.data(), Size);

  for (auto Address : Upper) {
    CHECK(Finds(Table, Size, Address));
  }
  CHECK(Finds(Table, Size, Lower));
  CHECK_FALSE(Finds(Table, Size, Colliding));
}
