// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/WinRuntimeHelpers.h>
#include <atomic>
#include <iterator>
#include <limits>
#include <thread>
#include "SharedMutex.h"
#include <shared_mutex>


namespace FEX::Windows {
/**
 * @brief Emulates memory overcommit of reserved regions with exceptions
 */
class OvercommitTracker {
private:
  // Read-mostly lock-free bounding box kept on its own 128-byte cache line, isolated from
  // OvercommitIntervalsMutex so out-of-range access violations (SMC faults, JIT guard pages,
  // guest AVs) reject without acquiring any lock or bouncing cache lines across cores.
  alignas(128) std::atomic<uint64_t> MinBound {std::numeric_limits<uint64_t>::max()};
  std::atomic<uint64_t> MaxBound {0};
  bool IsWine;

  alignas(128) SharedMutex OvercommitIntervalsMutex;
  FEXCore::IntervalList<uint64_t> OvercommitIntervals;

  void UpdateBoundsLocked() {
    if (OvercommitIntervals.Empty()) {
      MinBound.store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
      MaxBound.store(0, std::memory_order_release);
      return;
    }
    MinBound.store(OvercommitIntervals.begin()->Offset, std::memory_order_release);
    MaxBound.store(std::prev(OvercommitIntervals.end())->End, std::memory_order_release);
  }

public:
  OvercommitTracker(bool IsWine)
    : IsWine {IsWine} { }

  void MarkRange(uint64_t Start, uint64_t Length) {
    uint64_t End = 0;
    if (!FEXCore::WinRuntime::TryMakeOvercommitInterval(Start, Length, End)) {
      return;
    }
    std::unique_lock Lock {OvercommitIntervalsMutex};
    OvercommitIntervals.Insert({Start, End});
    if (Start < MinBound.load(std::memory_order_relaxed)) {
      MinBound.store(Start, std::memory_order_release);
    }
    if (End > MaxBound.load(std::memory_order_relaxed)) {
      MaxBound.store(End, std::memory_order_release);
    }
  }

  void UnmarkRange(uint64_t Start, uint64_t Length) {
    uint64_t End = 0;
    if (!FEXCore::WinRuntime::TryMakeOvercommitInterval(Start, Length, End)) {
      return;
    }
    std::unique_lock Lock {OvercommitIntervalsMutex};
    OvercommitIntervals.Remove({Start, End});
    UpdateBoundsLocked();
  }

  bool HandleAccessViolation(uint64_t FaultAddress) {
    const uint64_t Min = MinBound.load(std::memory_order_acquire);
    const uint64_t Max = MaxBound.load(std::memory_order_acquire);
    if (FaultAddress < Min || FaultAddress >= Max) [[likely]] {
      return false;
    }

    std::shared_lock Lock {OvercommitIntervalsMutex};
    auto Query = OvercommitIntervals.Query(FaultAddress);

    if (Query.Enclosed) {
      if (IsWine) {
        MEMORY_BASIC_INFORMATION Info {};
        if (!NT_SUCCESS(NtQueryVirtualMemory(NtCurrentProcess(), reinterpret_cast<void*>(FaultAddress), MemoryBasicInformation, &Info,
                                             sizeof(Info), nullptr))) {
          return false;
        }
        size_t CommitSize = 0;
        if (!FEXCore::WinRuntime::ComputeWineOvercommitSize(reinterpret_cast<uintptr_t>(Info.AllocationBase),
                                                            reinterpret_cast<uintptr_t>(Info.BaseAddress), Info.RegionSize, CommitSize)) {
          return false;
        }
        return VirtualAlloc(Info.AllocationBase, CommitSize, MEM_COMMIT, PAGE_READWRITE) != nullptr;
      } else {
        static constexpr size_t MaxFaultCommitSize = 1024 * 64;
        uint64_t AlignedFaultAddress = 0;
        size_t CommitSize = 0;
        if (!FEXCore::WinRuntime::ComputeNativeOvercommitSize(FaultAddress, Query.Interval.End, FEXCore::Utils::FEX_PAGE_MASK,
                                                              MaxFaultCommitSize, AlignedFaultAddress, CommitSize)) {
          return false;
        }
        return VirtualAlloc(reinterpret_cast<void*>(AlignedFaultAddress), CommitSize, MEM_COMMIT, PAGE_READWRITE) != nullptr;
      }
    }
    return false;
  }
};
} // namespace FEX::Windows
