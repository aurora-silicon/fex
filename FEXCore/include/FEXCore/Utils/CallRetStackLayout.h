// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <cstddef>
#include <cstdint>

namespace FEXCore::Utils {

struct CallRetStackLayout {
  uint64_t AllocationBase;
  uint64_t StackBase;
  uint64_t AllocationEnd;
  uint64_t DefaultLocation;
  size_t GuardSize;
  size_t StackSize;
  size_t TotalAllocSize;
};

// Size each CallRetStack guard region to at least the host page size so that
// CallRetStackBase, the RW stack range, and both PROT_NONE guard regions align
// to host page boundaries on 4 KiB, 16 KiB, and 64 KiB kernels.
constexpr size_t ComputeCallRetStackGuardSize(size_t HostPageSize) {
  return HostPageSize > FEX_PAGE_SIZE ? HostPageSize : FEX_PAGE_SIZE;
}

inline size_t GetCallRetStackGuardSize() {
  return ComputeCallRetStackGuardSize(FEXCore::Allocator::GetHostPageSize());
}

constexpr size_t ComputeCallRetStackAllocSize(size_t HostPageSize,
                                              size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE) {
  const size_t GuardSize = ComputeCallRetStackGuardSize(HostPageSize);
  const size_t AlignedStackSize = FEXCore::AlignUp(StackSize, GuardSize);
  return AlignedStackSize + 2 * GuardSize;
}

constexpr CallRetStackLayout ComputeCallRetStackLayout(uint64_t AllocationBase, size_t HostPageSize,
                                                       size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE) {
  const size_t GuardSize = ComputeCallRetStackGuardSize(HostPageSize);
  const size_t AlignedStackSize = FEXCore::AlignUp(StackSize, GuardSize);
  const uint64_t StackBase = AllocationBase + GuardSize;
  const size_t TotalAllocSize = AlignedStackSize + 2 * GuardSize;
  return {
    .AllocationBase = AllocationBase,
    .StackBase = StackBase,
    .AllocationEnd = AllocationBase + TotalAllocSize,
    .DefaultLocation = StackBase + AlignedStackSize / 4,
    .GuardSize = GuardSize,
    .StackSize = AlignedStackSize,
    .TotalAllocSize = TotalAllocSize,
  };
}

constexpr CallRetStackLayout ComputeCallRetStackLayoutFromBase(uint64_t StackBase, size_t HostPageSize,
                                                               size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE) {
  const size_t GuardSize = ComputeCallRetStackGuardSize(HostPageSize);
  const size_t AlignedStackSize = FEXCore::AlignUp(StackSize, GuardSize);
  const uint64_t AllocationBase = StackBase - GuardSize;
  const size_t TotalAllocSize = AlignedStackSize + 2 * GuardSize;
  return {
    .AllocationBase = AllocationBase,
    .StackBase = StackBase,
    .AllocationEnd = AllocationBase + TotalAllocSize,
    .DefaultLocation = StackBase + AlignedStackSize / 4,
    .GuardSize = GuardSize,
    .StackSize = AlignedStackSize,
    .TotalAllocSize = TotalAllocSize,
  };
}

} // namespace FEXCore::Utils
