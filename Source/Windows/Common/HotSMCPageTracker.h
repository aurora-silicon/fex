// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/TypeDefines.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace FEX::Windows {

// Bounded 8-way set-associative per-page SMC write-fault tracker used to
// dynamically promote hot self-modifying RWX pages to inline SMC checks.
class HotSMCPageTracker {
public:
  static constexpr uint8_t PROMOTION_THRESHOLD = 2;
  static constexpr size_t TABLE_SETS = 1024;
  static constexpr size_t TABLE_WAYS = 8;
  static constexpr size_t TABLE_ENTRIES = TABLE_SETS * TABLE_WAYS;
  static constexpr size_t MASK_WORDS = TABLE_SETS / 64;
  static_assert(PROMOTION_THRESHOLD <= 0xFFU);
  static_assert((TABLE_SETS % 64) == 0);

  struct Entry {
    // Page-aligned guest address in bits [63:12] and fault count in bits [7:0].
    // Keeps each Entry at 16 bytes so an entire 8-way set fits in one 128-byte cache line
    // and the full 8,192-entry table stays bounded at 128 KiB.
    uint64_t PageAndCount {};
    uint64_t WindowStartTicks {};

    uint64_t PageBase() const {
      return PageAndCount & FEXCore::Utils::FEX_PAGE_MASK;
    }

    uint8_t Count() const {
      return static_cast<uint8_t>(PageAndCount & 0xFFU);
    }

    void Set(uint64_t Page, uint8_t NewCount, uint64_t StartTicks) {
      PageAndCount = (Page & FEXCore::Utils::FEX_PAGE_MASK) | static_cast<uint64_t>(NewCount);
      WindowStartTicks = StartTicks;
    }

    void IncrementCount() {
      ++PageAndCount;
    }
  };
  static_assert(sizeof(Entry) == 16);
  static_assert(sizeof(Entry) * TABLE_WAYS == 128);

  // Records a write fault that invalidated compiled code on PageBase.
  // Returns true when PageBase reaches PROMOTION_THRESHOLD faults within WindowTicks
  // (clearing its tracker slot on promotion).
  bool RecordFault(uint64_t PageBase, uint64_t NowTicks, uint64_t WindowTicks) {
    PageBase &= FEXCore::Utils::FEX_PAGE_MASK;
    const size_t SetIdx = GetSetIndex(PageBase);
    const size_t SetBase = SetIdx * TABLE_WAYS;
    const uint8_t SetCount = SetActiveCount[SetIdx];

    // Fast path: empty set needs no 8-way scan.
    if (SetCount == 0) {
      Table[SetBase].Set(PageBase, 1, NowTicks);
      SetActiveCount[SetIdx] = 1;
      NonEmptySetsMask[SetIdx >> 6] |= (1ULL << (SetIdx & 63));
      ++ActiveEntries;
      return false;
    }

    Entry* EmptySlot = nullptr;
    Entry* ExpiredSlot = nullptr;
    uint64_t OldestExpiredAge = 0;
    const bool TrackExpired = SetCount == TABLE_WAYS;

    for (size_t i = 0; i < TABLE_WAYS; ++i) {
      auto& Slot = Table[SetBase + i];
      const uint8_t SlotCount = Slot.Count();
      if (SlotCount == 0) {
        if (!EmptySlot) {
          EmptySlot = &Slot;
        }
        continue;
      }

      if (Slot.PageBase() == PageBase) {
        if ((NowTicks - Slot.WindowStartTicks) > WindowTicks) {
          Slot.Set(PageBase, 1, NowTicks);
          return false;
        }

        if (static_cast<uint8_t>(SlotCount + 1) >= PROMOTION_THRESHOLD) {
          Slot = {};
          --ActiveEntries;
          if (--SetActiveCount[SetIdx] == 0) {
            NonEmptySetsMask[SetIdx >> 6] &= ~(1ULL << (SetIdx & 63));
          }
          return true;
        }
        Slot.IncrementCount();
        return false;
      }

      if (TrackExpired) {
        const uint64_t Age = NowTicks - Slot.WindowStartTicks;
        if (Age > WindowTicks && (!ExpiredSlot || Age > OldestExpiredAge)) {
          ExpiredSlot = &Slot;
          OldestExpiredAge = Age;
        }
      }
    }

    // Prefer an empty slot, then an expired slot, then the lowest-count slot starting
    // from a pseudo-random rotating cursor so colliding cyclic working sets (>TABLE_WAYS pages)
    // and hot pairs behind cold pages both converge to promotion without FIFO livelocking
    // even when PROMOTION_THRESHOLD == 2 (where every tracked slot has Count() == 1).
    Entry* Target = EmptySlot ? EmptySlot : ExpiredSlot;
    if (!Target) {
      const size_t StartWay = (EvictCursor >> 29) & (TABLE_WAYS - 1);
      EvictCursor = EvictCursor * 1664525U + 1013904223U;
      uint8_t BestCount = 0xFFU;
      for (size_t i = 0; i < TABLE_WAYS; ++i) {
        auto& Slot = Table[SetBase + ((StartWay + i) & (TABLE_WAYS - 1))];
        const uint8_t SlotCount = Slot.Count();
        if (SlotCount < BestCount) {
          BestCount = SlotCount;
          Target = &Slot;
          if (BestCount == 1) {
            break;
          }
        }
      }
    }
    if (Target->Count() == 0) {
      ++ActiveEntries;
      if (SetActiveCount[SetIdx]++ == 0) {
        NonEmptySetsMask[SetIdx >> 6] |= (1ULL << (SetIdx & 63));
      }
    }
    Target->Set(PageBase, 1, NowTicks);
    return false;
  }

  void ClearRange(uint64_t Base, uint64_t End) {
    if (ActiveEntries == 0 || Base >= End) {
      return;
    }
    const uint64_t AlignedBase = Base & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t Span = End - AlignedBase;
    if (Span <= std::numeric_limits<uint64_t>::max() - (FEXCore::Utils::FEX_PAGE_SIZE - 1)) {
      const uint64_t NumPages = (Span + FEXCore::Utils::FEX_PAGE_SIZE - 1) >> FEXCore::Utils::FEX_PAGE_SHIFT;
      if (NumPages <= TABLE_SETS / 4) {
        for (uint64_t i = 0; i < NumPages && ActiveEntries != 0; ++i) {
          const uint64_t Page = AlignedBase + (i << FEXCore::Utils::FEX_PAGE_SHIFT);
          if (Page < Base || Page >= End) {
            continue;
          }
          const size_t SetIdx = GetSetIndex(Page);
          if ((NonEmptySetsMask[SetIdx >> 6] & (1ULL << (SetIdx & 63))) == 0) {
            continue;
          }
          const size_t SetBase = SetIdx * TABLE_WAYS;
          for (size_t Way = 0; Way < TABLE_WAYS; ++Way) {
            auto& Slot = Table[SetBase + Way];
            if (Slot.Count() != 0 && Slot.PageBase() == Page) {
              Slot = {};
              --ActiveEntries;
              if (--SetActiveCount[SetIdx] == 0) {
                NonEmptySetsMask[SetIdx >> 6] &= ~(1ULL << (SetIdx & 63));
              }
              break;
            }
          }
        }
        return;
      }
    }
    // Only scan sets that currently hold at least one tracked entry instead of walking all 128 KiB.
    for (size_t WordIdx = 0; WordIdx < MASK_WORDS && ActiveEntries != 0; ++WordIdx) {
      uint64_t Bits = NonEmptySetsMask[WordIdx];
      while (Bits != 0 && ActiveEntries != 0) {
        const size_t Bit = static_cast<size_t>(std::countr_zero(Bits));
        Bits &= Bits - 1;
        const size_t SetIdx = (WordIdx << 6) | Bit;
        const size_t SetBase = SetIdx * TABLE_WAYS;
        uint8_t Remaining = SetActiveCount[SetIdx];
        for (size_t Way = 0; Way < TABLE_WAYS && Remaining != 0; ++Way) {
          auto& Slot = Table[SetBase + Way];
          if (Slot.Count() != 0) {
            --Remaining;
            const uint64_t Page = Slot.PageBase();
            if (Page >= Base && Page < End) {
              Slot = {};
              --ActiveEntries;
              if (--SetActiveCount[SetIdx] == 0) {
                NonEmptySetsMask[WordIdx] &= ~(1ULL << Bit);
              }
            }
          }
        }
      }
    }
  }

  void Clear() {
    if (ActiveEntries == 0) {
      return;
    }
    for (size_t WordIdx = 0; WordIdx < MASK_WORDS; ++WordIdx) {
      uint64_t Bits = NonEmptySetsMask[WordIdx];
      if (Bits == 0) {
        continue;
      }
      NonEmptySetsMask[WordIdx] = 0;
      while (Bits != 0) {
        const size_t Bit = static_cast<size_t>(std::countr_zero(Bits));
        Bits &= Bits - 1;
        const size_t SetIdx = (WordIdx << 6) | Bit;
        const size_t SetBase = SetIdx * TABLE_WAYS;
        for (size_t Way = 0; Way < TABLE_WAYS; ++Way) {
          Table[SetBase + Way] = {};
        }
        SetActiveCount[SetIdx] = 0;
      }
    }
    ActiveEntries = 0;
  }

  uint32_t GetActiveEntries() const {
    return ActiveEntries;
  }

private:
  static size_t GetSetIndex(uint64_t PageBase) {
    const uint64_t PageIndex = PageBase >> FEXCore::Utils::FEX_PAGE_SHIFT;
    const uint64_t Mixed = PageIndex ^ (PageIndex >> 10) ^ (PageIndex >> 20);
    return static_cast<size_t>(Mixed) & (TABLE_SETS - 1);
  }

  std::array<Entry, TABLE_ENTRIES> Table {};
  std::array<uint64_t, MASK_WORDS> NonEmptySetsMask {};
  std::array<uint8_t, TABLE_SETS> SetActiveCount {};
  uint32_t ActiveEntries {};
  uint32_t EvictCursor {};
};

} // namespace FEX::Windows
