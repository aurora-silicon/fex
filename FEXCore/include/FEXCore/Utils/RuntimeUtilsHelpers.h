// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

namespace FEXCore::Utils::RuntimeUtils {

// Convert hardware timer ticks to nanoseconds without divide-by-zero or
// intermediate 64-bit multiplication overflow (safe for arbitrary timer
// frequencies and multi-century durations).
inline uint64_t ScaleTicksToNanoseconds(uint64_t Ticks, uint64_t Frequency) {
  if (Frequency == 0) {
    return 0;
  }

  constexpr uint64_t NSPerSec = 1'000'000'000ULL;
  const uint64_t WholeSecs = Ticks / Frequency;
  const uint64_t RemTicks = Ticks % Frequency;

  if (WholeSecs > std::numeric_limits<uint64_t>::max() / NSPerSec) {
    return std::numeric_limits<uint64_t>::max();
  }
  const uint64_t SecsNS = WholeSecs * NSPerSec;

#if defined(__SIZEOF_INT128__)
  const uint64_t RemNS = static_cast<uint64_t>((static_cast<unsigned __int128>(RemTicks) * NSPerSec) / Frequency);
#else
  // Fallback exact split when 128-bit integers are unavailable.
  const uint64_t RemNS =
    (RemTicks <= std::numeric_limits<uint64_t>::max() / NSPerSec) ?
      ((RemTicks * NSPerSec) / Frequency) :
      static_cast<uint64_t>((static_cast<long double>(RemTicks) * static_cast<long double>(NSPerSec)) / static_cast<long double>(Frequency));
#endif

  if (RemNS > std::numeric_limits<uint64_t>::max() - SecsNS) {
    return std::numeric_limits<uint64_t>::max();
  }
  return SecsNS + RemNS;
}

// Saturating subtraction clamped at Floor: max(Value - Delta, Floor) without unsigned underflow.
inline uintptr_t ComputeSubClamped(uintptr_t Value, size_t Delta, uintptr_t Floor) {
  if (Value <= Floor || (Value - Floor) <= Delta) {
    return Floor;
  }
  return Value - Delta;
}

struct StackGrowthResult {
  uintptr_t NewWindowBegin;
  uintptr_t NewGuardBegin;
};

// Compute the grown main-thread stack window and guard start for a fault in [GuardBegin, WindowBegin).
// Guards against zero-sized windows (infinite loop) and unsigned subtraction underflow.
inline std::optional<StackGrowthResult> ComputeGrownStackWindow(uintptr_t FaultAddress, uintptr_t ReserveBegin, uintptr_t WindowBegin,
                                                                uintptr_t WindowEnd, size_t GuardSize, uintptr_t GuardBegin) {
  if (FaultAddress < GuardBegin || FaultAddress >= WindowBegin) {
    return std::nullopt;
  }
  if (WindowEnd <= WindowBegin || ReserveBegin > WindowBegin) {
    return std::nullopt;
  }

  constexpr size_t OneGB = 1ULL << 30;
  const size_t MaxSize = WindowEnd - ReserveBegin;
  const size_t RequiredSize = std::min<size_t>(WindowEnd - FaultAddress, MaxSize);
  size_t NewSize = WindowEnd - WindowBegin;

  while (NewSize < RequiredSize) {
    if (NewSize < OneGB) {
      NewSize = std::min(NewSize * 2, OneGB);
    } else if (OneGB >= MaxSize - NewSize) {
      NewSize = MaxSize;
      break;
    } else {
      NewSize += OneGB;
    }
    if (NewSize >= MaxSize) {
      NewSize = MaxSize;
      break;
    }
  }

  const uintptr_t NewWindowBegin = ComputeSubClamped(WindowEnd, NewSize, ReserveBegin);
  const uintptr_t NewGuardBegin = ComputeSubClamped(NewWindowBegin, GuardSize, ReserveBegin);
  return StackGrowthResult {
    .NewWindowBegin = NewWindowBegin,
    .NewGuardBegin = NewGuardBegin,
  };
}

// Compute the initial main-thread stack window size from RLIMIT_STACK without AlignUp wraparound.
inline size_t ComputeClampedStackWindowSize(uint64_t RLimitCur, uint64_t RLimitInfinity, size_t HostPageSize, size_t RegionSize) {
  const size_t ValidPageSize =
    (HostPageSize >= FEXCore::Utils::FEX_PAGE_SIZE && std::has_single_bit(HostPageSize)) ? HostPageSize : FEXCore::Utils::FEX_PAGE_SIZE;
  constexpr size_t DefaultSize = 1ULL << 26; // 64 MiB

  size_t Size = DefaultSize;
  if (RLimitCur != RLimitInfinity) {
    const uint64_t Mask = static_cast<uint64_t>(ValidPageSize - 1);
    if (RLimitCur > std::numeric_limits<size_t>::max() - Mask) {
      Size = RegionSize;
    } else {
      const size_t Aligned = static_cast<size_t>((RLimitCur + Mask) & ~Mask);
      Size = std::max<size_t>(Aligned, ValidPageSize);
    }
  }

  return std::min(Size, RegionSize);
}

// Overflow-checked allocation size for GDB JIT symbol records.
inline std::optional<size_t> ComputeGDBJITRecordSize(size_t InfoSize, size_t BlockSize, size_t LineEntrySize, size_t NumLines) {
  if (InfoSize > std::numeric_limits<size_t>::max() - BlockSize) {
    return std::nullopt;
  }
  const size_t HeaderSize = InfoSize + BlockSize;
  if (LineEntrySize != 0 && NumLines > (std::numeric_limits<size_t>::max() - HeaderSize) / LineEntrySize) {
    return std::nullopt;
  }
  return HeaderSize + NumLines * LineEntrySize;
}

// Copy Src into Dest and always NUL-terminate Dest (never leaving trailing garbage).
inline void CopyTruncatedCString(std::span<char> Dest, std::string_view Src) {
  if (Dest.empty()) {
    return;
  }
  const size_t CopyLen = std::min(Src.size(), Dest.size() - 1);
  if (CopyLen > 0) {
    std::memcpy(Dest.data(), Src.data(), CopyLen);
  }
  Dest[CopyLen] = '\0';
}

} // namespace FEXCore::Utils::RuntimeUtils
