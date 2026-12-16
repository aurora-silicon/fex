// SPDX-License-Identifier: MIT
#include "Windows/Common/HotSMCPageTracker.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>

namespace {
constexpr uint64_t PageSize = 0x1000;
constexpr uint64_t Window = 1000;
} // namespace

TEST_CASE("HotSMCPageTracker promotes on threshold within sliding window", "[HotSMCPageTracker]") {
  FEX::Windows::HotSMCPageTracker Tracker;
  constexpr uint64_t Page = 0x100000;

  REQUIRE_FALSE(Tracker.RecordFault(Page, 100, Window));
  REQUIRE(Tracker.GetActiveEntries() == 1);
  REQUIRE_FALSE(Tracker.RecordFault(Page, 200, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Page, 500, Window));
  REQUIRE(Tracker.RecordFault(Page, 1100, Window));
  REQUIRE(Tracker.GetActiveEntries() == 0);
}

TEST_CASE("HotSMCPageTracker resets count when window expires", "[HotSMCPageTracker]") {
  FEX::Windows::HotSMCPageTracker Tracker;
  constexpr uint64_t Page = 0x200000;

  REQUIRE_FALSE(Tracker.RecordFault(Page, 100, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Page, 400, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Page, 800, Window));
  // Window elapsed (1101 - 100 > 1000): resets to count 1 rather than promoting.
  REQUIRE_FALSE(Tracker.RecordFault(Page, 1101, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Page, 1200, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Page, 1300, Window));
  REQUIRE(Tracker.RecordFault(Page, 1400, Window));
  REQUIRE(Tracker.GetActiveEntries() == 0);
}

TEST_CASE("HotSMCPageTracker clears tracked pages in unmapped or reprotected range", "[HotSMCPageTracker]") {
  FEX::Windows::HotSMCPageTracker Tracker;
  constexpr uint64_t P0 = 0x300000;
  constexpr uint64_t P1 = 0x301000;
  constexpr uint64_t P2 = 0x302000;

  REQUIRE_FALSE(Tracker.RecordFault(P0, 10, Window));
  REQUIRE_FALSE(Tracker.RecordFault(P1, 20, Window));
  REQUIRE_FALSE(Tracker.RecordFault(P1, 30, Window));
  REQUIRE_FALSE(Tracker.RecordFault(P1, 40, Window));
  REQUIRE_FALSE(Tracker.RecordFault(P2, 50, Window));
  REQUIRE(Tracker.GetActiveEntries() == 3);

  Tracker.ClearRange(P1, P1 + PageSize);
  REQUIRE(Tracker.GetActiveEntries() == 2);

  // P1 was cleared so it needs a full threshold count again.
  REQUIRE_FALSE(Tracker.RecordFault(P1, 60, Window));
  REQUIRE_FALSE(Tracker.RecordFault(P1, 70, Window));
  REQUIRE_FALSE(Tracker.RecordFault(P1, 80, Window));
  REQUIRE(Tracker.RecordFault(P1, 90, Window));
  REQUIRE(Tracker.GetActiveEntries() == 2);

  Tracker.Clear();
  REQUIRE(Tracker.GetActiveEntries() == 0);
}

TEST_CASE("HotSMCPageTracker evicts oldest way in a full 4-way set", "[HotSMCPageTracker]") {
  FEX::Windows::HotSMCPageTracker Tracker;

  // All pages with identical low 21 bits XOR-mix to the same set when stepping by 1 << 21.
  constexpr uint64_t Stride = 1ULL << (12 + 21);
  constexpr uint64_t Base = 0x400000;
  const uint64_t Pages[5] = {
    Base + 0 * Stride, Base + 1 * Stride, Base + 2 * Stride, Base + 3 * Stride, Base + 4 * Stride,
  };

  // Fill all 4 ways with Page[0] oldest (t=10).
  REQUIRE_FALSE(Tracker.RecordFault(Pages[0], 10, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Pages[1], 20, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Pages[2], 30, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Pages[3], 40, Window));
  REQUIRE(Tracker.GetActiveEntries() == 4);

  // Inserting 5th page into same set evicts Pages[0] (oldest), keeping active count at 4.
  REQUIRE_FALSE(Tracker.RecordFault(Pages[4], 50, Window));
  REQUIRE(Tracker.GetActiveEntries() == 4);

  // Pages[1] survived eviction and promotes after 3 more faults.
  REQUIRE_FALSE(Tracker.RecordFault(Pages[1], 60, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Pages[1], 70, Window));
  REQUIRE(Tracker.RecordFault(Pages[1], 80, Window));
  REQUIRE(Tracker.GetActiveEntries() == 3);
}
