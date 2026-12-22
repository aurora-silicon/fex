// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace FEXCore::Utils::WinSyncSHM {

// Computes the usable SHMStats slot count for a mapped buffer of `Size` bytes
// without unsigned underflow when Size is 0 or smaller than header + 2 slots.
constexpr uint32_t SafeTotalSlotsFromSize(uint32_t Size, uint32_t HeaderSize, uint32_t SlotSize) {
  if (SlotSize == 0 || Size <= HeaderSize) {
    return 0;
  }
  const uint32_t RawSlots = (Size - HeaderSize) / SlotSize;
  return RawSlots > 1 ? RawSlots - 1 : 0;
}

// Computes the next SHMStats allocation target size without uint32_t overflow.
// Returns 0 when already at or above MaxSize or when CurrentSize is 0.
constexpr uint32_t ComputeNextStatsSize(uint32_t CurrentSize, uint32_t MaxSize) {
  if (CurrentSize == 0 || CurrentSize >= MaxSize) {
    return 0;
  }
  const uint64_t Doubled = static_cast<uint64_t>(CurrentSize) * 2ULL;
  return static_cast<uint32_t>(std::min<uint64_t>(Doubled, MaxSize));
}

// Validates that a FrontendAllocateSlots result actually grew the buffer.
constexpr bool DidStatsAllocationGrow(uint32_t OldSize, uint32_t NewSize, uint32_t HeaderSize, uint32_t SlotSize) {
  if (NewSize <= OldSize) {
    return false;
  }
  return SafeTotalSlotsFromSize(NewSize, HeaderSize, SlotSize) > SafeTotalSlotsFromSize(OldSize, HeaderSize, SlotSize);
}

// Win32 WaitOnAddress only accepts 1, 2, 4, or 8 byte values.
constexpr bool IsValidWinWaitAddressSize(size_t AddressSize) {
  return AddressSize == 1 || AddressSize == 2 || AddressSize == 4 || AddressSize == 8;
}

// Converts Win32 Sleep(dwMilliseconds) to an NT relative timeout in 100ns units.
// INFINITE (0xFFFFFFFF) maps to INT64_MIN (true infinite wait in NtDelayExecution).
constexpr int64_t ComputeWinSleepTimeout100ns(uint32_t Milliseconds) {
  constexpr uint32_t WinInfinite = 0xFFFFFFFFU;
  if (Milliseconds == WinInfinite) {
    return std::numeric_limits<int64_t>::min();
  }
  return -10000LL * static_cast<int64_t>(Milliseconds);
}

struct ParsedPortabilityEnv {
  bool IsPortable {};
  std::string_view InterpreterPath {};
};

// Safely parses FEX_PORTABLE and LOCALAPPDATA without constructing std::string
// from a nullptr when LOCALAPPDATA is unset.
inline ParsedPortabilityEnv ParseWinPortabilityEnv(const char* PortableEnv, const char* LocalAppDataEnv) {
  if (!PortableEnv || std::strtol(PortableEnv, nullptr, 0) == 0) {
    return {};
  }
  if (!LocalAppDataEnv || LocalAppDataEnv[0] == '\0') {
    return {};
  }
  return ParsedPortabilityEnv {
    .IsPortable = true,
    .InterpreterPath = std::string_view(LocalAppDataEnv),
  };
}

struct CallRetStackBounds {
  bool Valid {};
  uint64_t AllocationBase {};
  uint64_t AllocationEnd {};
  uint64_t DefaultLocation {};
};

// Computes guarded call-ret stack bounds without pointer underflow when
// CallRetStackBase is null or smaller than GuardSize.
constexpr CallRetStackBounds ComputeCallRetStackBounds(uint64_t CallRetStackBase, size_t StackSize, size_t GuardSize) {
  if (CallRetStackBase < GuardSize) {
    return {};
  }
  const uint64_t AllocBase = CallRetStackBase - GuardSize;
  if (CallRetStackBase > std::numeric_limits<uint64_t>::max() - StackSize - GuardSize) {
    return {};
  }
  return CallRetStackBounds {
    .Valid = true,
    .AllocationBase = AllocBase,
    .AllocationEnd = CallRetStackBase + StackSize + GuardSize,
    .DefaultLocation = CallRetStackBase + StackSize / 4,
  };
}

} // namespace FEXCore::Utils::WinSyncSHM
