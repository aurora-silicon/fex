// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace FEXCore::WinInvalidation {

using Interval = FEXCore::IntervalList<uint64_t>::Interval;

// Overflow-safe saturating end for [Address, Address + Size).
constexpr uint64_t SaturatingRangeEnd(uint64_t Address, uint64_t Size) {
  constexpr uint64_t MaxU64 = std::numeric_limits<uint64_t>::max();
  return Size > (MaxU64 - Address) ? MaxU64 : (Address + Size);
}

// Page-aligns [Address, Address + Size) outward to [AlignedBase, AlignedEnd) without uint64_t wraparound.
// Empty ranges (Size == 0) always return {0, 0}, even when Address is unaligned.
constexpr Interval AlignPageRange(uint64_t Address, uint64_t Size, uint64_t PageSize = FEXCore::Utils::FEX_PAGE_SIZE) {
  if (Size == 0) {
    return {0, 0};
  }

  const uint64_t PageMask = ~(PageSize - 1);
  const uint64_t AlignedBase = Address & PageMask;
  const uint64_t RawEnd = SaturatingRangeEnd(Address, Size);

  constexpr uint64_t MaxU64 = std::numeric_limits<uint64_t>::max();
  const uint64_t Rem = RawEnd & (PageSize - 1);
  uint64_t AlignedEnd = RawEnd;
  if (Rem != 0) {
    const uint64_t Add = PageSize - Rem;
    AlignedEnd = RawEnd > (MaxU64 - Add) ? MaxU64 : (RawEnd + Add);
  }
  return {AlignedBase, AlignedEnd};
}

// Matches Windows wildcard semantics where Address == 0 refers to the entire address space.
constexpr Interval AlignNullWildcardPageRange(uint64_t Address, uint64_t Size, uint64_t PageSize = FEXCore::Utils::FEX_PAGE_SIZE) {
  if (Address == 0) {
    return {0, std::numeric_limits<uint64_t>::max()};
  }
  return AlignPageRange(Address, Size, PageSize);
}

struct PESectionTrackingResult {
  Interval Range {0, 0};
  bool TrackExec {false};
  bool TrackRWX {false};
  bool TrackDEPPromoted {false};
  bool ClearDEPPromoted {false};
};

// Computes page-aligned tracking bounds and classification for a PE section mapped at ImageBase.
// Per PE/COFF loader semantics, sections with VirtualSize == 0 fall back to SizeOfRawData, and
// mapped protection applies to whole pages covering the section.
constexpr PESectionTrackingResult ComputePESectionTracking(uint64_t ImageBase, uint32_t VirtualAddress, uint32_t VirtualSize,
                                                           uint32_t SizeOfRawData, bool HasExec, bool HasRead, bool HasWrite,
                                                           bool DEPDisabled, uint64_t PageSize = FEXCore::Utils::FEX_PAGE_SIZE) {
  const bool EffectiveExec = HasExec || (DEPDisabled && (HasRead || HasWrite));
  if (!EffectiveExec) {
    return {};
  }

  const uint64_t RawSize = VirtualSize ? static_cast<uint64_t>(VirtualSize) : static_cast<uint64_t>(SizeOfRawData);
  if (RawSize == 0) {
    return {};
  }

  constexpr uint64_t MaxU64 = std::numeric_limits<uint64_t>::max();
  if (static_cast<uint64_t>(VirtualAddress) > MaxU64 - ImageBase) {
    return {};
  }

  const Interval Range = AlignPageRange(ImageBase + VirtualAddress, RawSize, PageSize);
  if (Range.Offset == Range.End) {
    return {};
  }

  return {
    .Range = Range,
    .TrackExec = true,
    .TrackRWX = HasWrite,
    .TrackDEPPromoted = DEPDisabled && !HasExec,
    .ClearDEPPromoted = HasExec,
  };
}

struct RWXProtectSubrange {
  uint64_t Start {0};
  uint64_t End {0};
  bool Skip {false};
  bool IsDEPPromoted {false};
};

// Splits [ProtAddress, IntervalEnd) into the largest leading subrange with uniform protection:
// - When SkipInlineSMC is true, pages covered by InlineSMCIntervals are marked Skip.
// - When DEPDisabled is true, splits at DEPPromotedIntervals boundaries so genuine RWX pages
//   and DEP-promoted RW pages never share a single NtProtectVirtualMemory call.
inline RWXProtectSubrange NextRWXProtectSubrange(uint64_t ProtAddress, uint64_t IntervalEnd, bool SkipInlineSMC, bool DEPDisabled,
                                                 const FEXCore::IntervalList<uint64_t>& InlineSMCIntervals,
                                                 const FEXCore::IntervalList<uint64_t>& DEPPromotedIntervals) {
  if (ProtAddress >= IntervalEnd) {
    return {ProtAddress, ProtAddress, true, false};
  }

  uint64_t SubEnd = IntervalEnd;
  if (SkipInlineSMC) {
    const auto InlineQuery = InlineSMCIntervals.Query(ProtAddress);
    if (InlineQuery.Size) {
      SubEnd = std::min(SubEnd, SaturatingRangeEnd(ProtAddress, InlineQuery.Size));
    }
    if (InlineQuery.Enclosed) {
      return {ProtAddress, SubEnd, true, false};
    }
  }

  if (DEPDisabled) {
    const auto DEPQuery = DEPPromotedIntervals.Query(ProtAddress);
    if (DEPQuery.Size) {
      SubEnd = std::min(SubEnd, SaturatingRangeEnd(ProtAddress, DEPQuery.Size));
    }
    return {ProtAddress, SubEnd, false, DEPQuery.Enclosed};
  }

  return {ProtAddress, SubEnd, false, false};
}

struct DataWriteInvalidationSubrange {
  uint64_t Start {0};
  uint64_t End {0};
  bool Skip {false};
};

// Splits [Address, RangeEnd) for data-write / instruction-cache-flush invalidation.
// When SkipInlineSMC is true, subranges fully covered by (RWXIntervals ∩ InlineSMCIntervals)
// are marked Skip because every compiled block on those pages already runs inline ValidateCode.
inline DataWriteInvalidationSubrange NextNonInlineInvalidationSubrange(uint64_t Address, uint64_t RangeEnd, bool SkipInlineSMC,
                                                                       const FEXCore::IntervalList<uint64_t>& RWXIntervals,
                                                                       const FEXCore::IntervalList<uint64_t>& InlineSMCIntervals) {
  if (Address >= RangeEnd) {
    return {Address, Address, true};
  }
  if (!SkipInlineSMC) {
    return {Address, RangeEnd, false};
  }

  const auto RWXQuery = RWXIntervals.Query(Address);
  if (!RWXQuery.Enclosed) {
    const uint64_t SubEnd = RWXQuery.Size ? std::min(RangeEnd, SaturatingRangeEnd(Address, RWXQuery.Size)) : RangeEnd;
    return {Address, SubEnd, false};
  }

  const uint64_t RWXEnd = std::min(RangeEnd, SaturatingRangeEnd(Address, RWXQuery.Size));
  const auto InlineQuery = InlineSMCIntervals.Query(Address);
  if (InlineQuery.Enclosed) {
    const uint64_t InlineEnd = std::min(RangeEnd, SaturatingRangeEnd(Address, InlineQuery.Size));
    return {Address, std::min(RWXEnd, InlineEnd), true};
  }

  const uint64_t SubEnd = InlineQuery.Size ? std::min(RWXEnd, SaturatingRangeEnd(Address, InlineQuery.Size)) : RWXEnd;
  return {Address, SubEnd, false};
}

} // namespace FEXCore::WinInvalidation
