// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace FEXCore::Utils {

struct SMCPageRange {
  uint64_t Base {};
  uint64_t End {};

  constexpr uint64_t Size() const {
    return End - Base;
  }

  constexpr bool Empty() const {
    return End <= Base;
  }
};

constexpr size_t NormalizeSMCHostPageSize(size_t HostPageSize) {
  if (HostPageSize < FEX_PAGE_SIZE || !std::has_single_bit(HostPageSize)) {
    return FEX_PAGE_SIZE;
  }
  return HostPageSize;
}

constexpr uint64_t AlignDownSMCPage(uint64_t Address, size_t HostPageSize) {
  const uint64_t PageSize = NormalizeSMCHostPageSize(HostPageSize);
  return Address & ~(PageSize - 1ULL);
}

constexpr uint64_t AlignUpSMCPageSize(uint64_t Length, size_t HostPageSize) {
  const uint64_t PageSize = NormalizeSMCHostPageSize(HostPageSize);
  const uint64_t PageMask = PageSize - 1ULL;
  if (Length > std::numeric_limits<uint64_t>::max() - PageMask) {
    return 0;
  }
  return (Length + PageMask) & ~PageMask;
}

constexpr bool IsSMCPageAligned(uint64_t Address, size_t HostPageSize) {
  const uint64_t PageSize = NormalizeSMCHostPageSize(HostPageSize);
  return (Address & (PageSize - 1ULL)) == 0;
}

constexpr SMCPageRange ComputeSMCHostPageRange(uint64_t Start, uint64_t Length, size_t HostPageSize) {
  if (Length == 0) {
    return {};
  }

  const uint64_t PageSize = NormalizeSMCHostPageSize(HostPageSize);
  const uint64_t PageMask = PageSize - 1ULL;
  const uint64_t Base = Start & ~PageMask;

  if (Start > std::numeric_limits<uint64_t>::max() - Length) {
    return {};
  }
  const uint64_t RawEnd = Start + Length;
  if (RawEnd > std::numeric_limits<uint64_t>::max() - PageMask) {
    return {};
  }

  const uint64_t End = (RawEnd + PageMask) & ~PageMask;
  if (End <= Base) {
    return {};
  }
  return {Base, End};
}

constexpr size_t GetSMCFaultTableSetBaseForPageSize(uint64_t PageBase, size_t HostPageSize, size_t NumSets, size_t NumWays) {
  const unsigned PageShift = static_cast<unsigned>(std::countr_zero(NormalizeSMCHostPageSize(HostPageSize)));
  const uint64_t PageNum = PageBase >> PageShift;
  const uint64_t Hash = (PageNum ^ (PageNum >> 16)) * 0x9E3779B97F4A7C15ULL;
  return static_cast<size_t>((Hash >> 57) & (NumSets - 1)) * NumWays;
}

// Walks [ProtBase, ProtBase + Size) aligned outward to HostPageSize and invokes
// EmitProtect(SpanProtBase, SpanSize) for each maximal contiguous run of host pages
// whose corresponding [ExecBase, ExecBase + Size) addresses do not intersect any
// interval in InlineSMCIntervals.
//
// Every emitted span is guaranteed to have host-page-aligned start and positive
// host-page-multiple length, so host mprotect(PROT_READ) never fails with EINVAL
// on 16 KiB / 64 KiB hosts and never re-traps a host page containing an inline-SMC
// guest page.
template<typename EmitFn>
void ForEachNonInlineSMCProtectSpan(uint64_t ExecBase, uint64_t ProtBase, uint64_t Size, size_t HostPageSize,
                                    const FEXCore::IntervalList<uint64_t>& InlineSMCIntervals, EmitFn&& EmitProtect) {
  if (Size == 0) {
    return;
  }

  const uint64_t PageSize = NormalizeSMCHostPageSize(HostPageSize);
  const uint64_t PageMask = PageSize - 1ULL;
  const uint64_t Misalign = ProtBase & PageMask;
  if (ExecBase < Misalign) {
    return;
  }

  const uint64_t AlignedProtBase = ProtBase - Misalign;
  const uint64_t AlignedExecBase = ExecBase - Misalign;

  if (Size > std::numeric_limits<uint64_t>::max() - Misalign) {
    return;
  }
  const uint64_t UnalignedSpan = Size + Misalign;
  const uint64_t AlignedSize = AlignUpSMCPageSize(UnalignedSpan, PageSize);
  if (AlignedSize == 0 || AlignedExecBase > std::numeric_limits<uint64_t>::max() - AlignedSize ||
      AlignedProtBase > std::numeric_limits<uint64_t>::max() - AlignedSize) {
    return;
  }

  for (uint64_t Offset = 0; Offset < AlignedSize;) {
    const uint64_t Remaining = AlignedSize - Offset;
    const uint64_t ExecPos = AlignedExecBase + Offset;
    const auto Query = InlineSMCIntervals.Query(ExecPos);

    if (Query.Enclosed) {
      const uint64_t EnclosedLen = std::min<uint64_t>(Remaining, Query.Size);
      const uint64_t NextOffset = std::min<uint64_t>(AlignedSize, AlignUpSMCPageSize(Offset + EnclosedLen, PageSize));
      Offset = (NextOffset > Offset) ? NextOffset : AlignedSize;
      continue;
    }

    const uint64_t DistToInline = Query.Size ? std::min<uint64_t>(Remaining, Query.Size) : Remaining;
    const uint64_t SafeEnd = (Offset + DistToInline) & ~PageMask;
    if (SafeEnd > Offset) {
      EmitProtect(AlignedProtBase + Offset, SafeEnd - Offset);
      Offset = SafeEnd;
      continue;
    }

    // The upcoming inline-SMC interval begins inside the current host page, so this
    // host page must stay writable. Skip past the inline interval rounded up to a host page.
    const uint64_t IntervalSpan = std::min<uint64_t>(Remaining, Query.Interval.End - ExecPos);
    const uint64_t SkipAligned = AlignUpSMCPageSize(Offset + IntervalSpan, PageSize);
    const uint64_t MinAdvance = std::min<uint64_t>(AlignedSize, Offset + PageSize);
    Offset = (SkipAligned > Offset) ? std::min<uint64_t>(AlignedSize, std::max(SkipAligned, MinAdvance)) : AlignedSize;
  }
}

} // namespace FEXCore::Utils
