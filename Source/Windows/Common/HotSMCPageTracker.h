// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/TypeDefines.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace FEX::Windows {

// Bounded 4-way set-associative per-page SMC write-fault tracker used to
// dynamically promote hot self-modifying RWX pages to inline SMC checks.
class HotSMCPageTracker {
public:
  static constexpr uint8_t PROMOTION_THRESHOLD = 4;
  static constexpr size_t TABLE_SETS = 128;
  static constexpr size_t TABLE_WAYS = 4;
  static constexpr size_t TABLE_ENTRIES = TABLE_SETS * TABLE_WAYS;

  struct Entry {
    uint64_t PageBase {};
    uint64_t WindowStartTicks {};
    uint8_t Count {};
  };

  // Records a write fault that invalidated compiled code on PageBase.
  // Returns true when PageBase reaches PROMOTION_THRESHOLD faults within WindowTicks
  // (clearing its tracker slot on promotion).
  bool RecordFault(uint64_t PageBase, uint64_t NowTicks, uint64_t WindowTicks) {
    const size_t SetBase = GetSetBase(PageBase);
    Entry* EmptySlot = nullptr;
    Entry* OldestSlot = nullptr;
    uint64_t OldestAge = 0;

    for (size_t i = 0; i < TABLE_WAYS; ++i) {
      auto& Slot = Table[SetBase + i];
      if (Slot.Count == 0) {
        if (!EmptySlot) {
          EmptySlot = &Slot;
        }
        continue;
      }

      if (Slot.PageBase == PageBase) {
        if ((NowTicks - Slot.WindowStartTicks) > WindowTicks) {
          Slot.WindowStartTicks = NowTicks;
          Slot.Count = 1;
          return false;
        }

        if (++Slot.Count >= PROMOTION_THRESHOLD) {
          Slot = {};
          --ActiveEntries;
          return true;
        }
        return false;
      }

      const uint64_t Age = NowTicks - Slot.WindowStartTicks;
      if (!OldestSlot || Age > OldestAge) {
        OldestSlot = &Slot;
        OldestAge = Age;
      }
    }

    Entry* Target = EmptySlot ? EmptySlot : OldestSlot;
    if (Target->Count == 0) {
      ++ActiveEntries;
    }
    Target->PageBase = PageBase;
    Target->WindowStartTicks = NowTicks;
    Target->Count = 1;
    return false;
  }

  void ClearRange(uint64_t Base, uint64_t End) {
    if (ActiveEntries == 0) {
      return;
    }
    for (auto& Slot : Table) {
      if (Slot.Count != 0 && Slot.PageBase >= Base && Slot.PageBase < End) {
        Slot = {};
        --ActiveEntries;
      }
    }
  }

  void Clear() {
    if (ActiveEntries == 0) {
      return;
    }
    Table.fill({});
    ActiveEntries = 0;
  }

  uint32_t GetActiveEntries() const {
    return ActiveEntries;
  }

private:
  static size_t GetSetBase(uint64_t PageBase) {
    const uint64_t PageIndex = PageBase >> FEXCore::Utils::FEX_PAGE_SHIFT;
    const uint64_t Mixed = PageIndex ^ (PageIndex >> 7) ^ (PageIndex >> 14);
    return (static_cast<size_t>(Mixed) & (TABLE_SETS - 1)) * TABLE_WAYS;
  }

  std::array<Entry, TABLE_ENTRIES> Table {};
  uint32_t ActiveEntries {};
};

} // namespace FEX::Windows
