// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace FEXCore::Utils {

struct SBRKGuardLayout {
  uintptr_t GuardAddress {};
  size_t GuardSize {};
  intptr_t InitialDrainStep {};
  bool Valid {false};
};

// Normalizes a sysconf(_SC_PAGESIZE) return value into a valid power-of-two host page size
// at least FEX_PAGE_SIZE (falling back to FEX_PAGE_SIZE on invalid values).
constexpr size_t ResolveSBRKHostPageSize(long SysconfPageSize) {
  if (SysconfPageSize <= 0) {
    return FEX_PAGE_SIZE;
  }
  const size_t PageSize = static_cast<size_t>(SysconfPageSize);
  if (PageSize < FEX_PAGE_SIZE || (PageSize & (PageSize - 1)) != 0) {
    return FEX_PAGE_SIZE;
  }
  return PageSize;
}

// Computes the host-page-aligned guard mapping and initial binary-halving sbrk drain step
// for DisableSBRKAllocations(). Aligning to HostPageSize (4 KiB, 16 KiB, or 64 KiB) ensures
// mmap(..., MAP_FIXED_NOREPLACE) never fails with EINVAL on 16 KiB/64 KiB hosts when sbrk(0)
// is not already host-page-aligned.
constexpr SBRKGuardLayout ComputeSBRKGuardLayout(uintptr_t StartingSBRK, size_t HostPageSize) {
  if (HostPageSize < FEX_PAGE_SIZE || (HostPageSize & (HostPageSize - 1)) != 0) {
    HostPageSize = FEX_PAGE_SIZE;
  }

  constexpr uintptr_t MaxPtr = std::numeric_limits<uintptr_t>::max();
  if (StartingSBRK > MaxPtr - (HostPageSize - 1)) {
    return {};
  }

  const uintptr_t GuardAddress = FEXCore::AlignUp(StartingSBRK, HostPageSize);
  const intptr_t InitialDrainStep = static_cast<intptr_t>(HostPageSize >> 1);
  return {
    .GuardAddress = GuardAddress,
    .GuardSize = HostPageSize,
    .InitialDrainStep = InitialDrainStep,
    .Valid = true,
  };
}

} // namespace FEXCore::Utils
