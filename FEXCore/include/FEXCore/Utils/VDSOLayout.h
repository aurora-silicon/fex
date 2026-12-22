// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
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

// Compute a host-page-aligned top-down scan plan for FEX's 32-bit fallback generated
// sigreturn/callbackret page below 4 GiB. Keeps the top host page reserved (matching
// 0xFFFF'E000 on 4 KiB hosts and staying within MemAllocator32Bit's <= UINT32_MAX limit).
[[nodiscard]]
constexpr VDSOTopDownScanPlan ComputeVDSOGeneratedCode32BitScanPlan(size_t RawHostPageSize) {
  const uint64_t PageSize = NormalizeVDSOHostPageSize(RawHostPageSize);
  constexpr uint64_t Limit32 = 0x1'0000'0000ULL;
  const uint64_t MinAddr = std::max<uint64_t>(PageSize, 16ULL * FEX_PAGE_SIZE);

  if (PageSize > (Limit32 / 4)) {
    return {};
  }

  const uint64_t StartHint = Limit32 - (2 * PageSize);
  if (StartHint < MinAddr) {
    return {};
  }

  return {
    .MapSize = PageSize,
    .StartHint = StartHint,
    .MinAddr = MinAddr,
    .Step = PageSize,
  };
}

// Compute a host-page-aligned top-down scan plan for mapping libVDSO-guest.so.
// Aligns both mapping size and hints to the host page size so MAP_FIXED_NOREPLACE
// never fails with EINVAL on 16 KiB / 64 KiB kernels, and rejects negative lseek sizes
// or sizes that would overflow address-space bounds.
[[nodiscard]]
constexpr VDSOTopDownScanPlan ComputeVDSOThunkScanPlan(bool Is64Bit, uint64_t HostVABits, int64_t FileSize, size_t MinElfHeaderSize,
                                                       size_t RawHostPageSize) {
  if (FileSize < 0 || static_cast<uint64_t>(FileSize) < MinElfHeaderSize) {
    return {};
  }

  const uint64_t PageSize = NormalizeVDSOHostPageSize(RawHostPageSize);
  const uint64_t UnsignedSize = static_cast<uint64_t>(FileSize);
  if (UnsignedSize > std::numeric_limits<uint64_t>::max() - (PageSize - 1)) {
    return {};
  }

  const uint64_t MapSize = FEXCore::AlignUp(UnsignedSize, PageSize);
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
    Top = 1ULL << VABits;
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
template<typename TryMapFn>
inline void* ScanVDSOTopDown(const VDSOTopDownScanPlan& Plan, TryMapFn&& TryMap) {
  if (!Plan.Valid()) {
    return nullptr;
  }

  for (uint64_t Addr = Plan.StartHint;; Addr -= Plan.Step) {
    if (void* Ptr = TryMap(Addr, Plan.MapSize)) {
      return Ptr;
    }
    if (Addr - Plan.MinAddr < Plan.Step) {
      break;
    }
  }

  return nullptr;
}

// Determines whether FEX must allocate its fallback generated-code page for
// __fex_callback_ret and (in 32-bit mode only) __kernel_sigreturn / __kernel_rt_sigreturn.
// 64-bit guests never use the 32-bit sigreturn trampolines, so once __fex_callback_ret
// is already resolved from libVDSO-guest.so no extra anonymous host page is needed.
[[nodiscard]]
constexpr bool NeedsVDSOGeneratedCodePage(bool Is64Bit, bool HasCallbackRet, bool HasSigReturn32, bool HasRtSigReturn32) {
  if (!HasCallbackRet) {
    return true;
  }
  return !Is64Bit && !(HasSigReturn32 && HasRtSigReturn32);
}

[[nodiscard]]
constexpr bool ValidateVDSOByteRange(size_t ImageSize, uint64_t Offset, uint64_t Size) {
  return Offset <= ImageSize && Size <= (ImageSize - Offset);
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
