// SPDX-License-Identifier: MIT
#include "Common/SHMStats.h"
#include "git_version.h"

#include <FEXCore/Debug/InternalThreadState.h>

namespace FEX::SHMStats {
void StatAllocBase::SaveHeader(FEXCore::SHMStats::AppType AppType) {
  if (!Base) {
    return;
  }

  Head = reinterpret_cast<FEXCore::SHMStats::ThreadStatsHeader*>(Base);
  Head->Size.store(CurrentSize, std::memory_order_relaxed);
  Head->Version = FEXCore::SHMStats::STATS_VERSION;
  Head->app_type = AppType;
  Head->ThreadStatsSize = sizeof(FEXCore::SHMStats::ThreadStats);

  std::string_view GitString = GIT_DESCRIBE_STRING;
  strncpy(Head->fex_version, GitString.data(), std::min(GitString.size(), sizeof(Head->fex_version)));

  Stats = reinterpret_cast<FEXCore::SHMStats::ThreadStats*>(reinterpret_cast<uint64_t>(Base) + sizeof(FEXCore::SHMStats::ThreadStatsHeader));

  RemainingSlots = TotalSlotsFromSize();
}

bool StatAllocBase::AllocateMoreSlots() {
  if (!Base || !Head || !Stats) {
    return false;
  }

  const uint32_t TargetSize = FEXCore::Utils::WinSyncSHM::ComputeNextStatsSize(CurrentSize, MAX_STATS_SIZE);
  if (TargetSize == 0) {
    return false;
  }

  const auto OriginalSlotCount = TotalSlotsFromSize();
  const uint32_t NewSize = FrontendAllocateSlots(TargetSize);
  if (!FEXCore::Utils::WinSyncSHM::DidStatsAllocationGrow(CurrentSize, NewSize, sizeof(FEXCore::SHMStats::ThreadStatsHeader),
                                                          sizeof(FEXCore::SHMStats::ThreadStats))) {
    return false;
  }

  CurrentSize = NewSize;
  Head->Size.store(CurrentSize, std::memory_order_relaxed);
  RemainingSlots += TotalSlotsFromSize() - OriginalSlotCount;

  return true;
}

FEXCore::SHMStats::ThreadStats* StatAllocBase::AllocateSlot(uint32_t TID) {
  if (!Base || !Head || !Stats) {
    return nullptr;
  }

  if (!RemainingSlots) {
    if (!AllocateMoreSlots()) {
      return nullptr;
    }
  }

  // Find a free slot
  store_memory_barrier();
  FEXCore::SHMStats::ThreadStats* AllocatedSlot {};
  const uint32_t TotalSlots = TotalSlotsFromSize();
  for (size_t i = 0; i < TotalSlots; ++i) {
    if (Stats[i].TID.load(std::memory_order_relaxed) == 0) {
      AllocatedSlot = &Stats[i];
      break;
    }
  }
  if (!AllocatedSlot) {
    RemainingSlots = 0;
    return nullptr;
  }

  --RemainingSlots;

  // Slot might be reused, just zero it now.
  memset(AllocatedSlot, 0, sizeof(*AllocatedSlot));

  // TID != 0 means slot is allocated.
  AllocatedSlot->TID.store(TID, std::memory_order_relaxed);

  // Setup singly-linked list
  if (Head->Head.load(std::memory_order_relaxed) == 0) {
    Head->Head.store(OffsetFromStat(AllocatedSlot), std::memory_order_relaxed);
  } else {
    StatTail->Next.store(OffsetFromStat(AllocatedSlot), std::memory_order_relaxed);
  }

  // Update the tail.
  StatTail = AllocatedSlot;
  return AllocatedSlot;
}

void StatAllocBase::DeallocateSlot(FEXCore::SHMStats::ThreadStats* AllocatedSlot) {
  if (!AllocatedSlot || !Base || !Head || !Stats) {
    return;
  }

  // TID == 0 will signal the reader to ignore this slot & deallocate it!
  AllocatedSlot->TID.store(0, std::memory_order_relaxed);

  store_memory_barrier();

  const auto SlotOffset = OffsetFromStat(AllocatedSlot);
  const auto AllocatedSlotNext = AllocatedSlot->Next.load(std::memory_order_relaxed);

  const bool IsTail = AllocatedSlot == StatTail;

  // Update the linked list.
  if (Head->Head.load(std::memory_order_relaxed) == SlotOffset) {
    Head->Head.store(AllocatedSlotNext, std::memory_order_relaxed);
    if (IsTail) {
      StatTail = nullptr;
    }
  } else {
    const uint32_t TotalSlots = TotalSlotsFromSize();
    for (size_t i = 0; i < TotalSlots; ++i) {
      auto Slot = &Stats[i];
      if (Slot->TID.load(std::memory_order_relaxed) == 0) {
        continue;
      }
      auto NextSlotOffset = Slot->Next.load(std::memory_order_relaxed);

      if (NextSlotOffset == SlotOffset) {
        Slot->Next.store(AllocatedSlotNext, std::memory_order_relaxed);

        if (IsTail) {
          // This slot is now the tail.
          StatTail = Slot;
        }
        break;
      }
    }
  }

  // Clear Next after unlinking so future deallocations cannot match stale links on a freed slot.
  AllocatedSlot->Next.store(0, std::memory_order_relaxed);

  ++RemainingSlots;
}

} // namespace FEX::SHMStats
