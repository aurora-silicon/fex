// SPDX-License-Identifier: MIT
#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string_view>

namespace FEXCore::Utils::CommonParsing {

// Parses an unsigned 64-bit hexadecimal integer (with optional 0x/0X prefix)
// strictly within View's bounds without requiring NUL termination.
[[nodiscard]] inline bool ParseHexU64(std::string_view View, uint64_t& Out) noexcept {
  if (View.size() >= 2 && View[0] == '0' && (View[1] == 'x' || View[1] == 'X')) {
    View.remove_prefix(2);
  }
  if (View.empty()) {
    return false;
  }

  uint64_t Value = 0;
  const char* const Begin = View.data();
  const char* const End = Begin + View.size();
  const auto [Ptr, Ec] = std::from_chars(Begin, End, Value, 16);
  if (Ec != std::errc {} || Ptr != End) {
    return false;
  }

  Out = Value;
  return true;
}

// Parses a "<begin>-<end>" half-open hex range strictly within View's bounds,
// rejecting missing separators, invalid/overflowing endpoints, and empty/inverted ranges.
[[nodiscard]] inline bool ParseHexRange(std::string_view View, uint64_t& OutBegin, uint64_t& OutEnd) noexcept {
  const size_t Dash = View.find('-');
  if (Dash == std::string_view::npos || Dash == 0 || Dash + 1 >= View.size()) {
    return false;
  }

  uint64_t Begin = 0;
  uint64_t End = 0;
  if (!ParseHexU64(View.substr(0, Dash), Begin) || !ParseHexU64(View.substr(Dash + 1), End)) {
    return false;
  }
  if (Begin >= End) {
    return false;
  }

  OutBegin = Begin;
  OutEnd = End;
  return true;
}

// Computes BaseAddress + Offset without unsigned wraparound, verifying the
// result lies strictly within [BaseAddress, EndAddress).
[[nodiscard]] constexpr bool ComputeVolatileInstAddress(uint64_t BaseAddress, uint64_t EndAddress, uint64_t Offset,
                                                        uint64_t& OutAddress) noexcept {
  if (BaseAddress >= EndAddress) {
    return false;
  }
  if (Offset >= EndAddress - BaseAddress) {
    return false;
  }
  OutAddress = BaseAddress + Offset;
  return true;
}

// Translates a file-relative volatile range [RangeBegin, RangeEnd) into the
// mapped module range [BaseAddress, EndAddress), avoiding unsigned wraparound
// and allowing ranges ending exactly at FileOffsetEnd.
[[nodiscard]] constexpr bool TranslateVolatileRange(uint64_t BaseAddress, uint64_t EndAddress, uint64_t FileOffset, uint64_t FileOffsetEnd,
                                                    uint64_t RangeBegin, uint64_t RangeEnd, uint64_t& OutBegin, uint64_t& OutEnd) noexcept {
  if (BaseAddress >= EndAddress || RangeBegin >= RangeEnd) {
    return false;
  }
  if (RangeBegin < FileOffset || RangeEnd > FileOffsetEnd) {
    return false;
  }
  const uint64_t RelBegin = RangeBegin - FileOffset;
  const uint64_t RelEnd = RangeEnd - FileOffset;
  const uint64_t Span = EndAddress - BaseAddress;
  if (RelBegin >= Span || RelEnd > Span) {
    return false;
  }
  OutBegin = BaseAddress + RelBegin;
  OutEnd = BaseAddress + RelEnd;
  return true;
}

// Formats "/sys/devices/system/cpu/cpu<CpuIdx>" into Dst with guaranteed
// NUL-termination and no out-of-bounds write.
[[nodiscard]] inline bool FormatCpuSysfsPath(char* Dst, size_t DstSize, uint32_t CpuIdx) noexcept {
  if (!Dst || DstSize == 0) {
    return false;
  }
  const int Written = std::snprintf(Dst, DstSize, "/sys/devices/system/cpu/cpu%u", CpuIdx);
  return Written > 0 && static_cast<size_t>(Written) < DstSize;
}

} // namespace FEXCore::Utils::CommonParsing
