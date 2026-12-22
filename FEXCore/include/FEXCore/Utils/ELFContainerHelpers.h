// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace FEXCore::Utils::ELFContainer {

static constexpr uint32_t MaxSymlinkDepth = 40;

[[nodiscard]] inline bool CheckRange(size_t FileSize, uint64_t Offset, uint64_t Size) {
  return Offset <= FileSize && Size <= (FileSize - Offset);
}

[[nodiscard]] inline bool ValidateTableRange(size_t FileSize, uint64_t Offset, uint64_t Count, uint64_t EntrySize, uint64_t ExpectedEntrySize) {
  if (Count == 0) {
    return true;
  }
  if (EntrySize != ExpectedEntrySize || EntrySize == 0) {
    return false;
  }
  if (Count > (std::numeric_limits<uint64_t>::max() / EntrySize)) {
    return false;
  }
  return CheckRange(FileSize, Offset, Count * EntrySize);
}

[[nodiscard]] inline uint64_t ComputeSectionEntryCount(size_t FileSize, uint64_t Offset, uint64_t SectionSize, uint64_t EntrySize,
                                                       uint64_t MinEntrySize) {
  if (EntrySize == 0 || EntrySize < MinEntrySize) {
    return 0;
  }
  if (!CheckRange(FileSize, Offset, SectionSize)) {
    return 0;
  }
  return SectionSize / EntrySize;
}

[[nodiscard]] inline const char* ReadBoundedCString(const char* FileData, size_t FileSize, uint64_t TableOffset, uint64_t TableSize,
                                                    uint64_t StringOffset) {
  if (!FileData || !CheckRange(FileSize, TableOffset, TableSize) || StringOffset >= TableSize) {
    return nullptr;
  }
  const char* Start = FileData + TableOffset + StringOffset;
  const size_t Remaining = static_cast<size_t>(TableSize - StringOffset);
  if (std::memchr(Start, '\0', Remaining) == nullptr) {
    return nullptr;
  }
  return Start;
}

[[nodiscard]] inline bool ParseEhFrameHdrFdeCount(const char* FileData, size_t FileSize, uint64_t ShOffset, uint64_t ShSize, uint32_t& OutCount) {
  OutCount = 0;
  if (!FileData || ShSize < 12 || !CheckRange(FileSize, ShOffset, ShSize)) {
    return false;
  }
  const auto* Hdr = reinterpret_cast<const uint8_t*>(FileData + ShOffset);
  if (Hdr[0] != 1 || Hdr[1] != 0x1B || Hdr[2] != 0x03 || Hdr[3] != 0x3B) {
    return false;
  }

  uint32_t Count = 0;
  std::memcpy(&Count, Hdr + 8, sizeof(Count));
  const uint64_t MaxEntries = (ShSize - 12) / 8;
  if (Count > MaxEntries) {
    return false;
  }
  OutCount = Count;
  return true;
}

[[nodiscard]] inline bool SymbolContainsAddress(uint64_t SymAddr, uint64_t SymSize, uint64_t QueryAddr) {
  if (QueryAddr < SymAddr) {
    return false;
  }
  if (SymSize == 0) {
    return QueryAddr == SymAddr;
  }
  return (QueryAddr - SymAddr) < SymSize;
}

inline void CalculatePhysMemorySpan(uint64_t MinPhysAddr, uint64_t MaxPhysAddr, uint64_t PageSize, uint64_t BRKSize, uint64_t& OutMin,
                                    uint64_t& OutBRKBase, uint64_t& OutMax, uint64_t& OutSize) {
  if (MinPhysAddr == ~0ULL || MaxPhysAddr < MinPhysAddr) {
    OutMin = 0;
    OutBRKBase = 0;
    OutMax = BRKSize;
    OutSize = BRKSize;
    return;
  }

  const uint64_t Mask = PageSize - 1;
  uint64_t AlignedMax = MaxPhysAddr;
  if (PageSize != 0 && (PageSize & Mask) == 0 && AlignedMax <= (std::numeric_limits<uint64_t>::max() - Mask)) {
    AlignedMax = (AlignedMax + Mask) & ~Mask;
  }
  OutMin = MinPhysAddr;
  OutBRKBase = AlignedMax;
  OutMax = (AlignedMax <= (std::numeric_limits<uint64_t>::max() - BRKSize)) ? (AlignedMax + BRKSize) : std::numeric_limits<uint64_t>::max();
  OutSize = OutMax - OutMin;
}

} // namespace FEXCore::Utils::ELFContainer
