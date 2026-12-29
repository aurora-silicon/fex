// SPDX-License-Identifier: MIT
#include "Interface/Core/BlockLinkTable.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <memory_resource>
#include <random>
#include <set>
#include <utility>

using FEXCore::BlockLinkTable;
using FEXCore::Context::ExitFunctionLinkData;

namespace {
// Tells the links apart, as only the address of the function matters here
template<int>
void* Delinker(ExitFunctionLinkData*) {
  return nullptr;
}

struct Links {
  std::pmr::monotonic_buffer_resource Memory;
  BlockLinkTable& Table = *std::pmr::polymorphic_allocator<>(&Memory).new_object<BlockLinkTable>();
  // What should be in Table
  std::set<std::pair<uint64_t, uint64_t>> Expected;

  static ExitFunctionLinkData* Record(uint64_t Number) {
    return reinterpret_cast<ExitFunctionLinkData*>(Number * 8);
  }
  static auto DelinkerOf(uint64_t Number) {
    return Number % 2 ? &Delinker<1> : &Delinker<0>;
  }

  void Add(uint64_t Target, uint64_t Number) {
    REQUIRE(Expected.emplace(Target, Number).second);
    Table.Add(Target, Record(Number), DelinkerOf(Number));
  }

  void Remove(uint64_t Target) {
    std::set<std::pair<uint64_t, uint64_t>> Removed;
    Table.Remove(Target, [&](ExitFunctionLinkData* HostLink, FEXCore::Context::BlockDelinkerFunc Undo) {
      const uint64_t Number = reinterpret_cast<uint64_t>(HostLink) / 8;
      CHECK(Undo == DelinkerOf(Number));
      CHECK(Removed.emplace(Target, Number).second);
    });
    const auto Begin = Expected.lower_bound({Target, 0}), End = Expected.lower_bound({Target + 1, 0});
    CHECK(Removed == std::set(Begin, End));
    Expected.erase(Begin, End);
  }

  void Check() const {
    std::set<std::pair<uint64_t, uint64_t>> Found;
    size_t Position = 0;
    const auto Visit = [&](uint64_t Target, ExitFunctionLinkData* HostLink, FEXCore::Context::BlockDelinkerFunc Undo) {
      const uint64_t Number = reinterpret_cast<uint64_t>(HostLink) / 8;
      CHECK(Undo == DelinkerOf(Number));
      CHECK(Found.emplace(Target, Number).second);
    };
    while (Table.VisitNext(Position, 100, Visit)) {}
    CHECK(Found == Expected);
    CHECK(Table.Size() == Expected.size());
    CHECK(Table.Empty() == Expected.empty());
  }
};
} // namespace

TEST_CASE("BlockLinkTable - an empty table") {
  Links Test;
  Test.Check();
  Test.Remove(0x1000);
  CHECK(!Test.Table.Contains(0x1000, Links::Record(1)));
}

TEST_CASE("BlockLinkTable - many links, some to the same target") {
  Links Test;
  std::mt19937_64 Random {1};
  uint64_t Number = 0;
  for (int Round = 0; Round < 20; ++Round) {
    for (int i = 0; i < 1000; ++i) {
      // Half of the links go to four targets.
      const uint64_t Target = Random() % 2 ? Random() % 4 : Random() % 5000;
      Test.Add(Target, ++Number);
    }
    CHECK(Test.Table.Contains(Test.Expected.begin()->first, Links::Record(Test.Expected.begin()->second)));
    for (int i = 0; i < 50; ++i) {
      Test.Remove(Random() % 5000);
    }
    Test.Remove(Round % 4);
    Test.Check();
  }

  while (!Test.Expected.empty()) {
    Test.Remove(Test.Expected.begin()->first);
  }
  Test.Check();
  Test.Add(1, ++Number);
  Test.Check();
}

TEST_CASE("BlockLinkTable - links that come and go between two steps") {
  Links Test;
  for (uint64_t Number = 0; Number < 1000; ++Number) {
    Test.Add(Number % 100, Number + 1);
  }

  std::set<std::pair<uint64_t, uint64_t>> Seen;
  const auto Visit = [&](uint64_t Target, ExitFunctionLinkData* HostLink, auto) {
    CHECK(Seen.emplace(Target, reinterpret_cast<uint64_t>(HostLink) / 8).second);
  };
  size_t Position = 0;
  CHECK(Test.Table.VisitNext(Position, 500, Visit));
  CHECK(Seen.size() == 500);

  Test.Remove(7);
  Test.Add(100, 2000);
  while (Test.Table.VisitNext(Position, 100, Visit)) {}
  // The first 500 have five links to 7.
  CHECK(Seen.size() == 996);
  CHECK(Seen.contains({100, 2000}));
}

TEST_CASE("BlockLinkTable - a link that is there twice") {
  Links Test;
  Test.Table.Add(1, Links::Record(1), &Delinker<0>);
  Test.Table.Add(1, Links::Record(1), &Delinker<0>);
  CHECK(Test.Table.Size() == 2);

  int NumRemoved = 0;
  Test.Table.Remove(1, [&](ExitFunctionLinkData* HostLink, auto) {
    CHECK(HostLink == Links::Record(1));
    ++NumRemoved;
  });
  CHECK(NumRemoved == 2);
  CHECK(!Test.Table.Contains(1, Links::Record(1)));
  Test.Check();
}
