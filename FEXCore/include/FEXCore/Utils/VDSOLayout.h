// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

namespace FEXCore::Utils {

struct VDSOTopDownScanPlan {
  uint64_t MapSize {};
  uint64_t StartHint {};
  uint64_t MinAddr {};
  uint64_t Step {};

  [[nodiscard]]
  constexpr bool Valid() const {
    return MapSize != 0 && Step != 0 && MinAddr != 0 && StartHint >= MinAddr && (StartHint % Step) == 0 && (MapSize % Step) == 0;
  }
};

[[nodiscard]]
constexpr size_t NormalizeVDSOHostPageSize(long RawPageSize) {
  if (RawPageSize <= 0) {
    return FEX_PAGE_SIZE;
  }
  const auto PageSize = static_cast<size_t>(RawPageSize);
  if (PageSize < FEX_PAGE_SIZE || !std::has_single_bit(PageSize)) {
    return FEX_PAGE_SIZE;
  }
  return PageSize;
}

[[nodiscard]]
constexpr size_t NormalizeVDSOHostPageSize(size_t RawPageSize) {
  if (RawPageSize < FEX_PAGE_SIZE || !std::has_single_bit(RawPageSize)) {
    return FEX_PAGE_SIZE;
  }
  return RawPageSize;
}

// Compute a host-page-aligned top-down scan plan for mapping the guest's vDSO.
// Aligns both mapping size and hints to the host page size so MAP_FIXED_NOREPLACE
// never fails with EINVAL on 16 KiB / 64 KiB kernels, and rejects sizes that would
// overflow address-space bounds.
[[nodiscard]]
constexpr VDSOTopDownScanPlan ComputeVDSOScanPlan(bool Is64Bit, uint64_t HostVABits, uint64_t ImageSize, size_t RawHostPageSize) {
  const uint64_t PageSize = NormalizeVDSOHostPageSize(RawHostPageSize);
  if (ImageSize > std::numeric_limits<uint64_t>::max() - (PageSize - 1)) {
    return {};
  }

  const uint64_t MapSize = FEXCore::AlignUp(ImageSize, PageSize);
  if (MapSize == 0) {
    return {};
  }

  uint64_t Top {};
  uint64_t MinAddr {};
  if (Is64Bit) {
    const uint64_t VABits = std::min<uint64_t>(HostVABits, 47);
    if (VABits < 16 || VABits >= 64) {
      return {};
    }
    // x86-64 kernels refuse to map the last page, so it stays free with 4 KiB pages. Larger pages only exist on ARM64. With 64 KiB pages,
    // one page lower would be in the range that wine-preloader maps with MAP_FIXED (0x7FFFFE000000 to 0x7FFFFFFF0000).
    Top = (1ULL << VABits) - (PageSize == FEX_PAGE_SIZE ? PageSize : 0);
    MinAddr = PageSize;
  } else {
    constexpr uint64_t Limit32 = 0x1'0000'0000ULL;
    if (PageSize >= Limit32) {
      return {};
    }
    Top = Limit32 - PageSize;
    MinAddr = std::max<uint64_t>(PageSize, 16ULL * FEX_PAGE_SIZE);
  }

  if (Top <= MinAddr || MapSize > Top - MinAddr) {
    return {};
  }

  const uint64_t StartHint = FEXCore::AlignDown(Top - MapSize, PageSize);
  if (StartHint < MinAddr) {
    return {};
  }

  return {
    .MapSize = MapSize,
    .StartHint = StartHint,
    .MinAddr = MinAddr,
    .Step = PageSize,
  };
}

// Walks [Plan.StartHint, Plan.MinAddr] downward in host-page steps without unsigned underflow.
//
// TryMap and this function return the address or a negative error number, like the system call. Another address only helps if something is
// mapped at this one, which is EEXIST. For any other error it would fail for each of the up to 2^35 addresses.
template<typename TryMapFn>
inline void* ScanVDSOTopDown(const VDSOTopDownScanPlan& Plan, TryMapFn&& TryMap) {
  if (!Plan.Valid()) {
    return reinterpret_cast<void*>(-EINVAL);
  }

  for (uint64_t Addr = Plan.StartHint;; Addr -= Plan.Step) {
    void* const Result = TryMap(Addr, Plan.MapSize);
    if (Result != reinterpret_cast<void*>(-EEXIST) || Addr - Plan.MinAddr < Plan.Step) {
      return Result;
    }
  }
}

// What to add to the address of a symbol in the vDSO at ImageAddress, from its ELF program headers.
//
// The addresses count from the one that the first segment is linked for. That is 0 in the vDSO of Linux. QEMU's user mode has one of its own
// and relocates it when it loads it: the segments and symbols have their real addresses then, and there is nothing to add. The kernel's
// parse_vdso.c does the same calculation.
template<typename ProgramHeader>
[[nodiscard]]
constexpr uint64_t ComputeVDSOLoadBias(uint64_t ImageAddress, std::span<const ProgramHeader> ProgramHeaders) {
  constexpr uint32_t TypeLoad = 1; // PT_LOAD
  for (const auto& Header : ProgramHeaders) {
    if (Header.p_type == TypeLoad) {
      return ImageAddress + Header.p_offset - Header.p_vaddr;
    }
  }
  return ImageAddress;
}

[[nodiscard]]
constexpr size_t ComputeVDSOSymbolCount(uint64_t SectionSize, uint64_t EntSize, size_t MinSymSize) {
  if (EntSize < MinSymSize) {
    return 0;
  }
  return static_cast<size_t>(SectionSize / EntSize);
}

[[nodiscard]]
inline std::optional<std::string_view> ReadVDSOBoundedString(const char* Table, size_t TableSize, uint64_t NameOffset) {
  if (!Table || NameOffset >= TableSize) {
    return std::nullopt;
  }
  const char* Start = Table + NameOffset;
  const size_t MaxLen = TableSize - static_cast<size_t>(NameOffset);
  const void* Nul = std::memchr(Start, '\0', MaxLen);
  if (!Nul) {
    return std::nullopt;
  }
  return std::string_view(Start, static_cast<size_t>(static_cast<const char*>(Nul) - Start));
}

} // namespace FEXCore::Utils
