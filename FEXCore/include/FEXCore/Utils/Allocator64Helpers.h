// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace FEXCore::Utils::Allocator64 {

struct UsableRange {
  uintptr_t Begin {};
  uintptr_t End {};
  uint64_t FirstPage {};
  uint64_t PageCount {};
};

// Returns true iff [Addr, AddrEnd) lies strictly inside the usable (post-metadata)
// portion of a live slab [RegionBegin + NumManagedPages * HostPageSize, RegionEnd).
constexpr bool IsRangeWithinUsableSlab(uintptr_t RegionBegin, uint64_t RegionSize, uint64_t NumManagedPages, size_t HostPageSize,
                                       uintptr_t Addr, uintptr_t AddrEnd) {
  if (HostPageSize == 0 || AddrEnd <= Addr) {
    return false;
  }
  const uint64_t ManagedBytes = NumManagedPages * HostPageSize;
  if (ManagedBytes >= RegionSize) {
    return false;
  }
  const uintptr_t UsableBegin = RegionBegin + ManagedBytes;
  const uintptr_t RegionEnd = RegionBegin + RegionSize;
  return Addr >= UsableBegin && AddrEnd <= RegionEnd;
}

// Clamps an unmap request [PtrBegin, PtrEnd) to the usable (post-metadata) portion
// of a live slab so Munmap never unmaps LiveVMARegion headers/bitmaps and handles
// requests that partially overlap or span across multiple live slabs.
constexpr std::optional<UsableRange> ClampMunmapToUsableSlab(uintptr_t RegionBegin, uint64_t RegionSize, uint64_t NumManagedPages,
                                                             size_t HostPageSize, uintptr_t PtrBegin, uintptr_t PtrEnd) {
  if (HostPageSize == 0 || PtrEnd <= PtrBegin) {
    return std::nullopt;
  }
  const uint64_t ManagedBytes = NumManagedPages * HostPageSize;
  if (ManagedBytes >= RegionSize) {
    return std::nullopt;
  }
  const uintptr_t UsableBegin = RegionBegin + ManagedBytes;
  const uintptr_t RegionEnd = RegionBegin + RegionSize;

  const uintptr_t OverlapBegin = std::max(PtrBegin, UsableBegin);
  const uintptr_t OverlapEnd = std::min(PtrEnd, RegionEnd);
  if (OverlapEnd <= OverlapBegin) {
    return std::nullopt;
  }

  return UsableRange {
    .Begin = OverlapBegin,
    .End = OverlapEnd,
    .FirstPage = (OverlapBegin - RegionBegin) / HostPageSize,
    .PageCount = (OverlapEnd - OverlapBegin) / HostPageSize,
  };
}

// Picks the smallest region index whose size is at least MinRequiredSize,
// preventing small (< HostPageSize) fragments on 16 KiB / 64 KiB hosts from
// being chosen for the allocator's own host page. Performs zero allocations.
template<typename T, typename SizeGetter>
inline std::optional<size_t> FindSmallestFittingRegionIndex(std::span<const T> Regions, size_t MinRequiredSize, SizeGetter&& GetSize) {
  std::optional<size_t> BestIndex;
  size_t BestSize = 0;
  for (size_t i = 0; i < Regions.size(); ++i) {
    const size_t Size = GetSize(Regions[i]);
    if (Size < MinRequiredSize) {
      continue;
    }
    if (!BestIndex || Size < BestSize) {
      BestIndex = i;
      BestSize = Size;
    }
  }
  return BestIndex;
}

inline std::optional<size_t> FindSmallestFittingRegionIndex(std::span<const size_t> RegionSizes, size_t MinRequiredSize) {
  return FindSmallestFittingRegionIndex<size_t>(RegionSizes, MinRequiredSize, [](size_t Size) { return Size; });
}

} // namespace FEXCore::Utils::Allocator64
