// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace FEXCore::WinInvalidation {

using Interval = FEXCore::IntervalList<uint64_t>::Interval;

// Normalizes a detected host page size to a valid power-of-two >= FEX_PAGE_SIZE.
constexpr uint64_t NormalizeHostPageSize(uint64_t HostPageSize) {
  if (HostPageSize < FEXCore::Utils::FEX_PAGE_SIZE || !std::has_single_bit(HostPageSize)) {
    return FEXCore::Utils::FEX_PAGE_SIZE;
  }
  return HostPageSize;
}

// Probes the Linux host kernel page size via a page-alignment-enforcing callback (such as
// madvise(Addr, Size, MADV_NORMAL), which returns -EINVAL when Addr is not host-page-aligned).
// AlignedBase64K must be 64 KiB-aligned with at least 128 KiB mapped starting at AlignedBase64K.
// Returns the detected power-of-two page size in [4 KiB, 64 KiB], or 0 if probing is inconclusive.
template<typename ProbeFn>
uint64_t ProbeHostPageSize(uint64_t AlignedBase64K, ProbeFn&& Probe) {
  static constexpr uint64_t MaxProbePageSize = 64ULL * 1024;
  if (AlignedBase64K == 0 || (AlignedBase64K & (MaxProbePageSize - 1ULL)) != 0) {
    return 0;
  }

  // Verify the probe actually rejects sub-page misalignment before trusting a positive match.
  if (Probe(AlignedBase64K + 0x100, 0x100)) {
    return 0;
  }

  for (uint64_t Candidate = FEXCore::Utils::FEX_PAGE_SIZE; Candidate <= MaxProbePageSize; Candidate <<= 1) {
    if (Probe(AlignedBase64K + Candidate, Candidate)) {
      return Candidate;
    }
  }
  return 0;
}

// Parses a 64-bit little-endian Linux /proc/self/auxv buffer and returns AT_PAGESZ when valid
// (a power-of-two page size in [4 KiB, 64 KiB]), or 0 if not found / invalid.
inline uint64_t ParseLinuxAuxvPageSize(const uint8_t* Data, size_t Size) {
  static constexpr uint64_t AT_NULL_TAG = 0;
  static constexpr uint64_t AT_PAGESZ_TAG = 6;
  static constexpr uint64_t MaxHostPageSize = 64ULL * 1024;

  if (!Data || Size < sizeof(uint64_t) * 2) {
    return 0;
  }

  const size_t NumEntries = Size / (sizeof(uint64_t) * 2);
  for (size_t i = 0; i < NumEntries; ++i) {
    uint64_t Tag {};
    uint64_t Val {};
    std::memcpy(&Tag, Data + i * 16, sizeof(Tag));
    std::memcpy(&Val, Data + i * 16 + 8, sizeof(Val));
    if (Tag == AT_NULL_TAG) {
      return 0;
    }
    if (Tag == AT_PAGESZ_TAG) {
      if (Val >= FEXCore::Utils::FEX_PAGE_SIZE && Val <= MaxHostPageSize && std::has_single_bit(Val)) {
        return Val;
      }
      return 0;
    }
  }
  return 0;
}

// Overflow-safe saturating end for [Address, Address + Size).
constexpr uint64_t SaturatingRangeEnd(uint64_t Address, uint64_t Size) {
  constexpr uint64_t MaxU64 = std::numeric_limits<uint64_t>::max();
  return Size > (MaxU64 - Address) ? MaxU64 : (Address + Size);
}

// Computes the HostPageSize-aligned host page covering FaultAddress without overflow.
inline Interval ComputeHostAlignedFaultRange(uint64_t FaultAddress, uint64_t HostPageSize) {
  const uint64_t PageSize = NormalizeHostPageSize(HostPageSize);
  const uint64_t HostBase = FaultAddress & ~(PageSize - 1ULL);
  return {HostBase, SaturatingRangeEnd(HostBase, PageSize)};
}

// Returns true iff [Start, End) is non-empty and completely covered by List (handling
// adjacent uncoalesced intervals in IntervalList).
inline bool IsRangeFullyCovered(const FEXCore::IntervalList<uint64_t>& List, uint64_t Start, uint64_t End) {
  if (Start >= End) {
    return false;
  }
  uint64_t Pos = Start;
  while (Pos < End) {
    const auto Query = List.Query(Pos);
    if (!Query.Enclosed || Query.Size == 0) {
      return false;
    }
    const uint64_t Next = SaturatingRangeEnd(Pos, Query.Size);
    if (Next <= Pos) {
      return false;
    }
    Pos = std::min(End, Next);
  }
  return true;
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
//   On hosts where HostPageSize > FEX_PAGE_SIZE, any host page intersecting InlineSMCIntervals
//   is skipped as a whole so trapping a sibling 4 KiB sub-page can never re-trap an inline-SMC page.
// - When DEPDisabled is true, splits at DEPPromotedIntervals boundaries so genuine RWX pages
//   and DEP-promoted RW pages never share a single NtProtectVirtualMemory call.
inline RWXProtectSubrange NextRWXProtectSubrange(
  uint64_t ProtAddress, uint64_t IntervalEnd, bool SkipInlineSMC, bool DEPDisabled, const FEXCore::IntervalList<uint64_t>& InlineSMCIntervals,
  const FEXCore::IntervalList<uint64_t>& DEPPromotedIntervals, uint64_t HostPageSize = FEXCore::Utils::FEX_PAGE_SIZE) {
  if (ProtAddress >= IntervalEnd) {
    return {ProtAddress, ProtAddress, true, false};
  }

  uint64_t SubEnd = IntervalEnd;
  if (SkipInlineSMC) {
    const uint64_t PageSize = NormalizeHostPageSize(HostPageSize);
    if (PageSize <= FEXCore::Utils::FEX_PAGE_SIZE) {
      const auto InlineQuery = InlineSMCIntervals.Query(ProtAddress);
      if (InlineQuery.Size) {
        SubEnd = std::min(SubEnd, SaturatingRangeEnd(ProtAddress, InlineQuery.Size));
      }
      if (InlineQuery.Enclosed) {
        return {ProtAddress, SubEnd, true, false};
      }
    } else {
      const uint64_t PageMask = ~(PageSize - 1ULL);
      const uint64_t HostBase = ProtAddress & PageMask;
      const uint64_t HostEnd = SaturatingRangeEnd(HostBase, PageSize);

      if (InlineSMCIntervals.Intersect({HostBase, HostEnd})) {
        uint64_t SkipEnd = HostEnd;
        const auto InlineQuery = InlineSMCIntervals.Query(HostBase);
        if (InlineQuery.Interval.End > HostBase) {
          const auto AlignedInline = AlignPageRange(InlineQuery.Interval.Offset, InlineQuery.Interval.End - InlineQuery.Interval.Offset, PageSize);
          SkipEnd = std::max(SkipEnd, AlignedInline.End);
        }
        return {ProtAddress, std::min(IntervalEnd, SkipEnd), true, false};
      }

      if (HostEnd < SubEnd) {
        const auto NextQuery = InlineSMCIntervals.Query(HostEnd);
        if (NextQuery.Enclosed) {
          SubEnd = HostEnd;
        } else if (NextQuery.Size) {
          const uint64_t NextInlineHostBase = SaturatingRangeEnd(HostEnd, NextQuery.Size) & PageMask;
          SubEnd = std::min(SubEnd, NextInlineHostBase);
        }
      }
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

// Finds the next maximal contiguous range within [CurPos, RangeEnd) that can safely be write-trapped:
// - When HostPageSize <= FEX_PAGE_SIZE, returns the next RWXIntervals overlap clipped to [CurPos, RangeEnd).
// - When HostPageSize > FEX_PAGE_SIZE, expands outward to HostPageSize boundaries and returns only
//   complete HostPageSize-aligned host pages that are 100% covered by RWXIntervals (handling adjacent
//   uncoalesced intervals). Partial host pages (e.g. RWX code sharing a 16 KiB host page with RW data)
//   are skipped so writable non-RWX sub-pages are never protected read-only.
inline Interval
NextTrappableRWXRange(uint64_t CurPos, uint64_t RangeEnd, uint64_t HostPageSize, const FEXCore::IntervalList<uint64_t>& RWXIntervals) {
  if (CurPos >= RangeEnd) {
    return {RangeEnd, RangeEnd};
  }

  const uint64_t PageSize = NormalizeHostPageSize(HostPageSize);
  if (PageSize <= FEXCore::Utils::FEX_PAGE_SIZE) {
    while (CurPos < RangeEnd) {
      const auto Query = RWXIntervals.Query(CurPos);
      if (Query.Enclosed) {
        return {CurPos, std::min(RangeEnd, SaturatingRangeEnd(CurPos, Query.Size))};
      }
      if (!Query.Size || Query.Size >= RangeEnd - CurPos) {
        return {RangeEnd, RangeEnd};
      }
      CurPos += Query.Size;
    }
    return {RangeEnd, RangeEnd};
  }

  const uint64_t PageMask = ~(PageSize - 1ULL);
  uint64_t Pos = CurPos & PageMask;
  const uint64_t AlignedEnd = AlignPageRange(CurPos, RangeEnd - CurPos, PageSize).End;

  while (Pos < AlignedEnd) {
    const auto Query = RWXIntervals.Query(Pos);
    if (!Query.Enclosed) {
      if (!Query.Size) {
        return {AlignedEnd, AlignedEnd};
      }
      const uint64_t NextRWX = SaturatingRangeEnd(Pos, Query.Size);
      if (NextRWX >= AlignedEnd) {
        return {AlignedEnd, AlignedEnd};
      }
      // If NextRWX begins mid-host-page, [AlignDown(NextRWX), NextRWX) is not in RWXIntervals,
      // so that host page is partial and must be skipped.
      const uint64_t NextHost = (NextRWX & (PageSize - 1ULL)) == 0 ? NextRWX : SaturatingRangeEnd(NextRWX & PageMask, PageSize);
      if (NextHost <= Pos || NextHost >= AlignedEnd) {
        return {AlignedEnd, AlignedEnd};
      }
      Pos = NextHost;
      continue;
    }

    uint64_t CoveredEnd = Pos;
    while (CoveredEnd < AlignedEnd) {
      const auto CQ = RWXIntervals.Query(CoveredEnd);
      if (!CQ.Enclosed || CQ.Size == 0) {
        break;
      }
      const uint64_t Next = std::min(AlignedEnd, SaturatingRangeEnd(CoveredEnd, CQ.Size));
      if (Next <= CoveredEnd) {
        break;
      }
      CoveredEnd = Next;
    }

    const uint64_t FullEnd = CoveredEnd & PageMask;
    if (FullEnd > Pos) {
      return {Pos, FullEnd};
    }

    const uint64_t NextHost = SaturatingRangeEnd(Pos, PageSize);
    if (NextHost <= Pos || NextHost >= AlignedEnd) {
      return {AlignedEnd, AlignedEnd};
    }
    Pos = NextHost;
  }

  return {AlignedEnd, AlignedEnd};
}

struct ExecutableRangeClip {
  uint64_t Base {0};
  uint64_t Size {0};
  bool Writable {false};
  bool NeedsInlineSMCChecks {false};
};

// Clips an executable range [RangeBase, RangeEnd) around Address so that every byte in the returned
// range uniformly either needs inline SMC checks or does not:
// - When HostPageSize <= FEX_PAGE_SIZE, clips strictly to InlineSMCIntervals.
// - When HostPageSize > FEX_PAGE_SIZE, any writable host page that is not completely covered by
//   RWXIntervals (partial/mixed host page) or that intersects InlineSMCIntervals requires inline SMC
//   checks (since Linux/Wine cannot drop PROT_WRITE independently on 4 KiB sub-pages).
inline ExecutableRangeClip ClipExecutableRangeForSMC(
  uint64_t Address, uint64_t RangeBase, uint64_t RangeEnd, bool Writable, bool SMCDetectionDisabled, uint64_t HostPageSize,
  const FEXCore::IntervalList<uint64_t>& RWXIntervals, const FEXCore::IntervalList<uint64_t>& InlineSMCIntervals) {
  if (RangeBase >= RangeEnd) {
    return {};
  }
  if (SMCDetectionDisabled) {
    return {RangeBase, RangeEnd - RangeBase, Writable, false};
  }

  if (!Writable) {
    if (!InlineSMCIntervals.Intersect({RangeBase, RangeEnd})) {
      return {RangeBase, RangeEnd - RangeBase, false, false};
    }
    const auto InlineResult = InlineSMCIntervals.Query(Address);
    const uint64_t ClippedEnd =
      (!InlineResult.Enclosed && InlineResult.Size) ? std::min(RangeEnd, SaturatingRangeEnd(Address, InlineResult.Size)) : RangeEnd;
    return {Address, ClippedEnd - Address, false, false};
  }

  const uint64_t PageSize = NormalizeHostPageSize(HostPageSize);
  if (PageSize <= FEXCore::Utils::FEX_PAGE_SIZE) {
    if (!InlineSMCIntervals.Intersect({RangeBase, RangeEnd})) {
      return {RangeBase, RangeEnd - RangeBase, true, false};
    }
    const auto InlineResult = InlineSMCIntervals.Query(Address);
    if (InlineResult.Enclosed) {
      const uint64_t ClippedBase = std::max(RangeBase, InlineResult.Interval.Offset);
      const uint64_t ClippedEnd = std::min(RangeEnd, InlineResult.Interval.End);
      return {ClippedBase, ClippedEnd - ClippedBase, true, true};
    }
    const uint64_t ClippedEnd = InlineResult.Size ? std::min(RangeEnd, SaturatingRangeEnd(Address, InlineResult.Size)) : RangeEnd;
    return {Address, ClippedEnd - Address, true, false};
  }

  const uint64_t PageMask = ~(PageSize - 1ULL);
  const uint64_t HostBase = Address & PageMask;
  const uint64_t HostEnd = SaturatingRangeEnd(HostBase, PageSize);
  const bool HostPageFullRWX = (HostEnd - HostBase == PageSize) && IsRangeFullyCovered(RWXIntervals, HostBase, HostEnd);
  const bool HostPageIntersectsInline = InlineSMCIntervals.Intersect({HostBase, HostEnd});

  if (!HostPageFullRWX || HostPageIntersectsInline) {
    uint64_t ClippedBase = std::max(RangeBase, HostBase);
    uint64_t ClippedEnd = std::min(RangeEnd, HostEnd);
    const auto InlineResult = InlineSMCIntervals.Query(Address);
    if (InlineResult.Enclosed) {
      const auto AlignedInline = AlignPageRange(InlineResult.Interval.Offset, InlineResult.Interval.End - InlineResult.Interval.Offset, PageSize);
      ClippedBase = std::max(RangeBase, std::min(HostBase, AlignedInline.Offset));
      ClippedEnd = std::min(RangeEnd, std::max(HostEnd, AlignedInline.End));
    }
    return {ClippedBase, ClippedEnd - ClippedBase, true, true};
  }

  uint64_t SafeBase = RangeBase > HostBase ? RangeBase : ((RangeBase & (PageSize - 1ULL)) == 0 ? RangeBase : ((RangeBase & PageMask) + PageSize));
  uint64_t SafeEnd = RangeEnd < HostEnd ? RangeEnd : (RangeEnd & PageMask);

  if (SafeBase < HostBase && InlineSMCIntervals.Intersect({SafeBase, HostBase})) {
    SafeBase = HostBase;
  }
  if (HostEnd < SafeEnd) {
    const auto NextInline = InlineSMCIntervals.Query(HostEnd);
    if (NextInline.Enclosed) {
      SafeEnd = HostEnd;
    } else if (NextInline.Size) {
      const uint64_t NextInlineHostBase = SaturatingRangeEnd(HostEnd, NextInline.Size) & PageMask;
      SafeEnd = std::min(SafeEnd, NextInlineHostBase);
    }
  }

  return {SafeBase, SafeEnd - SafeBase, true, false};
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

  const auto SubEnd = InlineQuery.Size ? std::min(RWXEnd, SaturatingRangeEnd(Address, InlineQuery.Size)) : RWXEnd;
  return {Address, SubEnd, false};
}

// Advances [CurPos, SubEnd) past any leading range already covered by TrappedRWXIntervals,
// returning the next contiguous untrapped subrange {Start, End} (or {SubEnd, SubEnd} if fully trapped).
inline Interval NextUntrappedSubrange(uint64_t CurPos, uint64_t SubEnd, const FEXCore::IntervalList<uint64_t>& TrappedRWXIntervals) {
  while (CurPos < SubEnd) {
    const auto Query = TrappedRWXIntervals.Query(CurPos);
    if (!Query.Enclosed) {
      if (!Query.Size) {
        return {CurPos, SubEnd};
      }
      return {CurPos, std::min(SubEnd, SaturatingRangeEnd(CurPos, Query.Size))};
    }
    if (!Query.Size || Query.Size >= SubEnd - CurPos) {
      return {SubEnd, SubEnd};
    }
    CurPos += Query.Size;
  }
  return {SubEnd, SubEnd};
}

// Returns true iff every byte in [Address, Address + Size) that ProtectRWXIntervalsInternal(..., ForWriteLocked=false)
// would write-trap is already covered by TrappedRWXIntervals (so no NtProtectVirtualMemory call is needed).
inline bool IsRangeAlreadyTrappedForSMC(
  uint64_t Address, uint64_t Size, uint64_t HostPageSize, const FEXCore::IntervalList<uint64_t>& RWXIntervals,
  const FEXCore::IntervalList<uint64_t>& InlineSMCIntervals, const FEXCore::IntervalList<uint64_t>& TrappedRWXIntervals) {
  if (Size == 0) {
    return true;
  }

  const uint64_t PageSize = NormalizeHostPageSize(HostPageSize);
  if (PageSize > FEXCore::Utils::FEX_PAGE_SIZE) {
    const auto HostRange = AlignPageRange(Address, Size, PageSize);
    if (HostRange.Offset == HostRange.End || !RWXIntervals.Intersect(HostRange)) {
      return true;
    }
    if (IsRangeFullyCovered(TrappedRWXIntervals, HostRange.Offset, HostRange.End)) {
      return true;
    }

    for (uint64_t Cur = HostRange.Offset; Cur < HostRange.End;) {
      const auto TrapRange = NextTrappableRWXRange(Cur, HostRange.End, PageSize, RWXIntervals);
      if (TrapRange.Offset >= TrapRange.End) {
        break;
      }
      for (uint64_t ProtAddress = TrapRange.Offset; ProtAddress < TrapRange.End;) {
        // DEPDisabled == false so DEPPromotedIntervals is unused.
        const auto Sub = NextRWXProtectSubrange(ProtAddress, TrapRange.End, true, false, InlineSMCIntervals, InlineSMCIntervals, PageSize);
        if (Sub.End <= Sub.Start) {
          break;
        }
        if (!Sub.Skip && !IsRangeFullyCovered(TrappedRWXIntervals, Sub.Start, Sub.End)) {
          return false;
        }
        ProtAddress = Sub.End;
      }
      Cur = TrapRange.End;
    }
    return true;
  }

  const auto Range = AlignPageRange(Address, Size, FEXCore::Utils::FEX_PAGE_SIZE);
  if (Range.Offset == Range.End || !RWXIntervals.Intersect(Range)) {
    return true;
  }
  if (IsRangeFullyCovered(TrappedRWXIntervals, Range.Offset, Range.End)) {
    return true;
  }

  for (uint64_t Cur = Range.Offset; Cur < Range.End;) {
    const auto Query = RWXIntervals.Query(Cur);
    if (Query.Enclosed) {
      const uint64_t IntervalEnd = std::min(Range.End, SaturatingRangeEnd(Cur, Query.Size));
      for (uint64_t ProtAddress = Cur; ProtAddress < IntervalEnd;) {
        // DEPDisabled == false so DEPPromotedIntervals is unused.
        const auto Sub = NextRWXProtectSubrange(ProtAddress, IntervalEnd, true, false, InlineSMCIntervals, InlineSMCIntervals);
        if (Sub.End <= Sub.Start) {
          break;
        }
        if (!Sub.Skip && !IsRangeFullyCovered(TrappedRWXIntervals, Sub.Start, Sub.End)) {
          return false;
        }
        ProtAddress = Sub.End;
      }
    } else if (!Query.Size) {
      break;
    }
    if (!Query.Size || Query.Size >= Range.End - Cur) {
      break;
    }
    Cur += Query.Size;
  }
  return true;
}

// Windows reserves the 64 KiB slot [0x7FFE0000, 0x7FFF0000) for KUSER_SHARED_DATA (0x7FFE0000..0x7FFE0FFF)
// and adjacent kernel/hypervisor shared data pages. Under Wine, KUSER_SHARED_DATA is allocated as
// MEM_PRIVATE + PAGE_READONLY and overlaid with wineserver's shared mmap whose tick/time fields mutate
// continuously without any guest protection change. Never classify overlapping ranges as immutable read-only.
inline constexpr uint64_t KUserSharedDataBegin = 0x7FFE'0000ULL;
inline constexpr uint64_t KUserSharedDataEnd = 0x7FFF'0000ULL;

constexpr bool OverlapsKUserSharedData(uint64_t Address, uint64_t Size) {
  if (Size == 0) {
    return false;
  }
  const uint64_t End = SaturatingRangeEnd(Address, Size);
  return Address < KUserSharedDataEnd && End > KUserSharedDataBegin;
}

} // namespace FEXCore::WinInvalidation
