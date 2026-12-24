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

TEST_CASE("HotSMCPageTracker evicts oldest way in a full 8-way set", "[HotSMCPageTracker]") {
  FEX::Windows::HotSMCPageTracker Tracker;

  // All pages with identical low 30 page-index bits XOR-mix to the same set when stepping by 1 << (12 + 30).
  constexpr uint64_t Stride = 1ULL << (12 + 30);
  constexpr uint64_t Base = 0x400000;
  constexpr size_t Ways = FEX::Windows::HotSMCPageTracker::TABLE_WAYS;
  uint64_t Pages[Ways + 1];
  for (size_t i = 0; i <= Ways; ++i) {
    Pages[i] = Base + i * Stride;
  }

  // Fill all 8 ways with Pages[0] oldest (t=10).
  for (size_t i = 0; i < Ways; ++i) {
    REQUIRE_FALSE(Tracker.RecordFault(Pages[i], 10 * (i + 1), Window));
  }
  REQUIRE(Tracker.GetActiveEntries() == Ways);

  // Inserting 9th page into same set evicts Pages[0] (oldest), keeping active count at 8.
  REQUIRE_FALSE(Tracker.RecordFault(Pages[Ways], 10 * (Ways + 1), Window));
  REQUIRE(Tracker.GetActiveEntries() == Ways);

  // Pages[1] survived eviction and promotes after 3 more faults.
  REQUIRE_FALSE(Tracker.RecordFault(Pages[1], 100, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Pages[1], 110, Window));
  REQUIRE(Tracker.RecordFault(Pages[1], 120, Window));
  REQUIRE(Tracker.GetActiveEntries() == Ways - 1);
}

TEST_CASE("HotSMCPageTracker promotes 4500+ concurrent RWX pages without thrashing", "[HotSMCPageTracker]") {
  FEX::Windows::HotSMCPageTracker Tracker;

  // Contiguous 4,600-page (~18 MiB) RWX pool: every page must promote with zero evictions.
  constexpr uint64_t ContigBase = 0x6ffff4000000ULL;
  constexpr size_t ContigPages = 4600;
  constexpr uint64_t BigWindow = 100'000;
  uint64_t Now = 1;
  size_t Promoted = 0;
  for (uint8_t Round = 0; Round < FEX::Windows::HotSMCPageTracker::PROMOTION_THRESHOLD; ++Round) {
    for (size_t p = 0; p < ContigPages; ++p) {
      if (Tracker.RecordFault(ContigBase + p * PageSize, Now++, BigWindow)) {
        ++Promoted;
      }
    }
  }
  CHECK(Promoted == ContigPages);
  CHECK(Tracker.GetActiveEntries() == 0);

  // Alternating/scattered 4,500-page RWX pool across non-contiguous gaps:
  // >96% promote on the first 4-fault sweep, and as promoted slots clear the rest converge to 100%.
  constexpr size_t ScatteredPages = 4500;
  std::array<bool, ScatteredPages> IsPromoted {};
  Promoted = 0;
  for (uint8_t Round = 0; Round < FEX::Windows::HotSMCPageTracker::PROMOTION_THRESHOLD; ++Round) {
    for (size_t p = 0; p < ScatteredPages; ++p) {
      const uint64_t Addr = ContigBase + ((p * 7 + (p / 64) * 31) << 12);
      if (Tracker.RecordFault(Addr, Now++, BigWindow)) {
        IsPromoted[p] = true;
        ++Promoted;
      }
    }
  }
  CHECK(Promoted >= 4350);
  // Once promoted pages leave the tracker, remaining pages promote cleanly in one more sweep.
  for (uint8_t Round = 0; Round < FEX::Windows::HotSMCPageTracker::PROMOTION_THRESHOLD; ++Round) {
    for (size_t p = 0; p < ScatteredPages; ++p) {
      if (IsPromoted[p]) {
        continue;
      }
      const uint64_t Addr = ContigBase + ((p * 7 + (p / 64) * 31) << 12);
      if (Tracker.RecordFault(Addr, Now++, BigWindow)) {
        IsPromoted[p] = true;
        ++Promoted;
      }
    }
  }
  CHECK(Promoted == ScatteredPages);
  CHECK(Tracker.GetActiveEntries() == 0);

  // Even a 12-page cyclic storm colliding into a single 8-way set converges to 100% promotion
  // (instead of livelocking forever under pure oldest-way eviction).
  constexpr uint64_t Stride = 1ULL << (12 + 30);
  constexpr size_t CollidingPages = 12;
  std::array<bool, CollidingPages> CollidingPromoted {};
  size_t CollidingCount = 0;
  for (size_t Round = 0; Round < 16 && CollidingCount < CollidingPages; ++Round) {
    for (size_t i = 0; i < CollidingPages; ++i) {
      if (CollidingPromoted[i]) {
        continue;
      }
      if (Tracker.RecordFault(ContigBase + i * Stride, Now++, BigWindow)) {
        CollidingPromoted[i] = true;
        ++CollidingCount;
      }
    }
  }
  CHECK(CollidingCount == CollidingPages);
  CHECK(Tracker.GetActiveEntries() == 0);
}

TEST_CASE("HotSMCPageTracker ClearRange handles small probe, large scan, and edge ranges", "[HotSMCPageTracker]") {
  FEX::Windows::HotSMCPageTracker Tracker;
  constexpr uint64_t Base = 0x80000000ULL;

  // Empty and inverted ranges are safe no-ops.
  Tracker.ClearRange(Base, Base);
  Tracker.ClearRange(Base + PageSize, Base);
  REQUIRE(Tracker.GetActiveEntries() == 0);

  // Populate 600 contiguous pages (exceeds TABLE_SETS / 4 = 256 so we can test both paths).
  for (size_t i = 0; i < 600; ++i) {
    REQUIRE_FALSE(Tracker.RecordFault(Base + i * PageSize, 10 + i, Window));
  }
  REQUIRE(Tracker.GetActiveEntries() == 600);

  // Small unaligned range (probe path): Base + 0x800 .. Base + 0x3800 clears pages 1, 2, 3 (not 0 or 4).
  Tracker.ClearRange(Base + 0x800, Base + 3 * PageSize + 0x800);
  REQUIRE(Tracker.GetActiveEntries() == 597);

  // Large range (full-scan path): clears pages [100, 500) -> 400 pages removed.
  Tracker.ClearRange(Base + 100 * PageSize, Base + 500 * PageSize);
  REQUIRE(Tracker.GetActiveEntries() == 197);

  // Page 0 survived and promotes after 3 more faults; page 200 was cleared and needs 4.
  REQUIRE_FALSE(Tracker.RecordFault(Base, 700, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Base, 701, Window));
  REQUIRE(Tracker.RecordFault(Base, 702, Window));

  REQUIRE_FALSE(Tracker.RecordFault(Base + 200 * PageSize, 710, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Base + 200 * PageSize, 711, Window));
  REQUIRE_FALSE(Tracker.RecordFault(Base + 200 * PageSize, 712, Window));
  REQUIRE(Tracker.RecordFault(Base + 200 * PageSize, 713, Window));
}
