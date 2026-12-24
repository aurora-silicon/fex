// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/WinInvalidationHelpers.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace {
using FEXCore::IntervalList;
using FEXCore::Utils::FEX_PAGE_MASK;
using FEXCore::Utils::FEX_PAGE_SIZE;
using namespace FEXCore::WinInvalidation;

struct ProtCall {
  uint64_t Start;
  uint64_t End;
  bool IsDEPPromoted;
};

std::vector<ProtCall> CollectSubranges(uint64_t Start, uint64_t End, bool SkipInlineSMC, bool DEPDisabled,
                                       const IntervalList<uint64_t>& InlineSMC, const IntervalList<uint64_t>& DEPPromoted) {
  std::vector<ProtCall> Calls;
  for (uint64_t Addr = Start; Addr < End;) {
    const auto Sub = NextRWXProtectSubrange(Addr, End, SkipInlineSMC, DEPDisabled, InlineSMC, DEPPromoted);
    REQUIRE(Sub.Start == Addr);
    REQUIRE(Sub.End > Sub.Start);
    REQUIRE(Sub.End <= End);
    if (!Sub.Skip) {
      Calls.push_back({Sub.Start, Sub.End, Sub.IsDEPPromoted});
    }
    Addr = Sub.End;
  }
  return Calls;
}
} // namespace

TEST_CASE("WinInvalidation: AlignPageRange handles empty, unaligned, and saturating ranges", "[WinInvalidation]") {
  // Empty ranges stay empty even for unaligned addresses (legacy formula rounded (0x1004, 0) up to 4096).
  const auto EmptyAligned = AlignPageRange(0x1000, 0);
  CHECK(EmptyAligned.Offset == 0);
  CHECK(EmptyAligned.End == 0);

  const auto EmptyUnaligned = AlignPageRange(0x1004, 0);
  CHECK(EmptyUnaligned.Offset == 0);
  CHECK(EmptyUnaligned.End == 0);

  // Normal unaligned single-page and cross-page spans.
  const auto SingleByte = AlignPageRange(0x1234, 1);
  CHECK(SingleByte.Offset == 0x1000);
  CHECK(SingleByte.End == 0x2000);

  const auto CrossPage = AlignPageRange(0x1FFF, 2);
  CHECK(CrossPage.Offset == 0x1000);
  CHECK(CrossPage.End == 0x3000);

  // Overflow saturation near UINT64_MAX never wraps End below Offset.
  constexpr uint64_t MaxU64 = std::numeric_limits<uint64_t>::max();
  const auto WrapFromHighPage = AlignPageRange(0xFFFF'FFFF'FFFF'F000ULL, 0x2000);
  CHECK(WrapFromHighPage.Offset == 0xFFFF'FFFF'FFFF'F000ULL);
  CHECK(WrapFromHighPage.End == MaxU64);
  CHECK(WrapFromHighPage.Offset < WrapFromHighPage.End);

  const auto WrapFromMaxSize = AlignPageRange(0x1000, MaxU64);
  CHECK(WrapFromMaxSize.Offset == 0x1000);
  CHECK(WrapFromMaxSize.End == MaxU64);
  CHECK(WrapFromMaxSize.Offset < WrapFromMaxSize.End);

  const auto WrapAtLastByte = AlignPageRange(MaxU64, 1);
  CHECK(WrapAtLastByte.Offset == 0xFFFF'FFFF'FFFF'F000ULL);
  CHECK(WrapAtLastByte.End == MaxU64);

  // Verify IntervalList::Intersect and Remove work cleanly with saturated ranges.
  IntervalList<uint64_t> List;
  List.Insert({0x10000, 0x12000});
  List.Insert({0xFFFF'FFFF'FFFF'F000ULL, MaxU64});
  CHECK(List.Intersect(WrapFromMaxSize));
  CHECK(List.Intersect(WrapFromHighPage));
  List.Remove(WrapFromHighPage);
  CHECK_FALSE(List.Intersect(WrapFromHighPage));
  CHECK(List.Query(0x10000).Enclosed);

  // NULL wildcard covers entire address space, non-NULL zero size stays empty.
  const auto NullWild = AlignNullWildcardPageRange(0, 0);
  CHECK(NullWild.Offset == 0);
  CHECK(NullWild.End == MaxU64);

  const auto NonNullZero = AlignNullWildcardPageRange(0x4004, 0);
  CHECK(NonNullZero.Offset == 0);
  CHECK(NonNullZero.End == 0);
}

TEST_CASE("WinInvalidation: ComputePESectionTracking page-aligns sections and handles VirtualSize==0 and DEP", "[WinInvalidation]") {
  constexpr uint64_t ImageBase = 0x1'4000'0000ULL;

  // RWX section with unaligned VirtualSize (0x1234): full mapped pages [Base+0x1000, Base+0x3000) must be tracked
  // so tail bytes [Base+0x2234, Base+0x3000) on the trapped page do not cause unhandled write AVs or NoExec faults.
  const auto RWXUnaligned = ComputePESectionTracking(ImageBase, 0x1000, 0x1234, 0x1400, true, true, true, false);
  REQUIRE(RWXUnaligned.TrackExec);
  CHECK(RWXUnaligned.TrackRWX);
  CHECK_FALSE(RWXUnaligned.TrackDEPPromoted);
  CHECK(RWXUnaligned.ClearDEPPromoted);
  CHECK(RWXUnaligned.Range.Offset == ImageBase + 0x1000);
  CHECK(RWXUnaligned.Range.End == ImageBase + 0x3000);

  IntervalList<uint64_t> RWX;
  RWX.Insert(RWXUnaligned.Range);
  // Tail write inside same page past VirtualSize must be enclosed in RWXIntervals.
  CHECK(RWX.Query(ImageBase + 0x2500).Enclosed);

  // Section with VirtualSize == 0 falls back to SizeOfRawData per PE loader semantics.
  const auto ZeroVSize = ComputePESectionTracking(ImageBase, 0x4000, 0, 0x600, true, true, false, false);
  REQUIRE(ZeroVSize.TrackExec);
  CHECK_FALSE(ZeroVSize.TrackRWX);
  CHECK(ZeroVSize.Range.Offset == ImageBase + 0x4000);
  CHECK(ZeroVSize.Range.End == ImageBase + 0x5000);

  // Both VirtualSize and SizeOfRawData == 0 -> not tracked.
  const auto EmptySection = ComputePESectionTracking(ImageBase, 0x6000, 0, 0, true, true, true, false);
  CHECK_FALSE(EmptySection.TrackExec);

  // Non-executable RW section with DEP enabled -> not tracked.
  const auto DataWithDEP = ComputePESectionTracking(ImageBase, 0x7000, 0x200, 0x200, false, true, true, false);
  CHECK_FALSE(DataWithDEP.TrackExec);

  // Non-executable RW section with DEP disabled -> tracked as DEP-promoted RWX.
  const auto DataNoDEP = ComputePESectionTracking(ImageBase, 0x7000, 0x200, 0x200, false, true, true, true);
  REQUIRE(DataNoDEP.TrackExec);
  CHECK(DataNoDEP.TrackRWX);
  CHECK(DataNoDEP.TrackDEPPromoted);
  CHECK_FALSE(DataNoDEP.ClearDEPPromoted);
  CHECK(DataNoDEP.Range.Offset == ImageBase + 0x7000);
  CHECK(DataNoDEP.Range.End == ImageBase + 0x8000);

  // Non-executable RO section with DEP disabled -> tracked as DEP-promoted non-writable exec.
  const auto RODisabledDEP = ComputePESectionTracking(ImageBase, 0x8000, 0x100, 0x100, false, true, false, true);
  REQUIRE(RODisabledDEP.TrackExec);
  CHECK_FALSE(RODisabledDEP.TrackRWX);
  CHECK(RODisabledDEP.TrackDEPPromoted);
  CHECK(RODisabledDEP.Range.Offset == ImageBase + 0x8000);
  CHECK(RODisabledDEP.Range.End == ImageBase + 0x9000);

  // Overflowing ImageBase + VirtualAddress is rejected safely.
  const auto OverflowRVA = ComputePESectionTracking(std::numeric_limits<uint64_t>::max() - 0x100, 0x1000, 0x100, 0x100, true, true, true, false);
  CHECK_FALSE(OverflowRVA.TrackExec);
}

TEST_CASE("WinInvalidation: NextRWXProtectSubrange splits coalesced RWX and DEP-promoted intervals", "[WinInvalidation]") {
  // Coalesced RWX interval [0x10000, 0x16000):
  // - [0x10000, 0x12000): DEP-promoted RW
  // - [0x12000, 0x13000): genuine RWX
  // - [0x13000, 0x14000): genuine RWX with inline SMC
  // - [0x14000, 0x15000): DEP-promoted RW
  // - [0x15000, 0x16000): genuine RWX
  IntervalList<uint64_t> InlineSMC;
  InlineSMC.Insert({0x13000, 0x14000});

  IntervalList<uint64_t> DEPPromoted;
  DEPPromoted.Insert({0x10000, 0x12000});
  DEPPromoted.Insert({0x14000, 0x15000});

  // Trapping walk (SkipInlineSMC = true, DEPDisabled = true):
  // Every genuine RWX page must stay IsDEPPromoted == false (PAGE_EXECUTE_READ),
  // every DEP-promoted page must get IsDEPPromoted == true (PAGE_READONLY),
  // and inline SMC page [0x13000, 0x14000) must be skipped.
  const auto TrapCalls = CollectSubranges(0x10000, 0x16000, true, true, InlineSMC, DEPPromoted);
  REQUIRE(TrapCalls.size() == 4);
  CHECK(TrapCalls[0].Start == 0x10000);
  CHECK(TrapCalls[0].End == 0x12000);
  CHECK(TrapCalls[0].IsDEPPromoted == true);

  CHECK(TrapCalls[1].Start == 0x12000);
  CHECK(TrapCalls[1].End == 0x13000);
  CHECK(TrapCalls[1].IsDEPPromoted == false);

  CHECK(TrapCalls[2].Start == 0x14000);
  CHECK(TrapCalls[2].End == 0x15000);
  CHECK(TrapCalls[2].IsDEPPromoted == true);

  CHECK(TrapCalls[3].Start == 0x15000);
  CHECK(TrapCalls[3].End == 0x16000);
  CHECK(TrapCalls[3].IsDEPPromoted == false);

  // Untrapping / DisableSMCDetection walk (SkipInlineSMC = false, DEPDisabled = true):
  // Must NOT skip inline SMC pages, and MUST still split at DEP boundaries.
  const auto UntrapCalls = CollectSubranges(0x10000, 0x16000, false, true, InlineSMC, DEPPromoted);
  REQUIRE(UntrapCalls.size() == 4);
  CHECK(UntrapCalls[0].Start == 0x10000);
  CHECK(UntrapCalls[0].End == 0x12000);
  CHECK(UntrapCalls[0].IsDEPPromoted == true);

  CHECK(UntrapCalls[1].Start == 0x12000);
  CHECK(UntrapCalls[1].End == 0x14000);
  CHECK(UntrapCalls[1].IsDEPPromoted == false);

  CHECK(UntrapCalls[2].Start == 0x14000);
  CHECK(UntrapCalls[2].End == 0x15000);
  CHECK(UntrapCalls[2].IsDEPPromoted == true);

  CHECK(UntrapCalls[3].Start == 0x15000);
  CHECK(UntrapCalls[3].End == 0x16000);
  CHECK(UntrapCalls[3].IsDEPPromoted == false);

  // With DEP enabled (DEPDisabled = false), DEP intervals are ignored and only inline SMC splits apply.
  const auto DEPOnCalls = CollectSubranges(0x10000, 0x16000, true, false, InlineSMC, DEPPromoted);
  REQUIRE(DEPOnCalls.size() == 2);
  CHECK(DEPOnCalls[0].Start == 0x10000);
  CHECK(DEPOnCalls[0].End == 0x13000);
  CHECK(DEPOnCalls[0].IsDEPPromoted == false);
  CHECK(DEPOnCalls[1].Start == 0x14000);
  CHECK(DEPOnCalls[1].End == 0x16000);
  CHECK(DEPOnCalls[1].IsDEPPromoted == false);

  // Reverse boundary order: genuine RWX first, then DEP-promoted RW.
  IntervalList<uint64_t> EmptyInline;
  IntervalList<uint64_t> HighDEP;
  HighDEP.Insert({0x22000, 0x24000});
  const auto ReverseCalls = CollectSubranges(0x20000, 0x24000, false, true, EmptyInline, HighDEP);
  REQUIRE(ReverseCalls.size() == 2);
  CHECK(ReverseCalls[0].Start == 0x20000);
  CHECK(ReverseCalls[0].End == 0x22000);
  CHECK(ReverseCalls[0].IsDEPPromoted == false);
  CHECK(ReverseCalls[1].Start == 0x22000);
  CHECK(ReverseCalls[1].End == 0x24000);
  CHECK(ReverseCalls[1].IsDEPPromoted == true);
}

TEST_CASE("WinInvalidation: Negative control demonstrates legacy formula failures", "[WinInvalidation]") {
  // 1. Legacy AlignPageRange in HandleMemoryProtectionNotification rounded (0x1004, 0) up to 4096.
  const uint64_t UnalignedAddr = 0x1004;
  const uint64_t ZeroSize = 0;
  const uint64_t LegacyBase = UnalignedAddr & FEX_PAGE_MASK;
  const uint64_t LegacySize = (UnalignedAddr - LegacyBase + ZeroSize + FEX_PAGE_SIZE - 1) & FEX_PAGE_MASK;
  CHECK(LegacySize == FEX_PAGE_SIZE); // Legacy bug: non-zero page modified on Size == 0!
  CHECK(AlignPageRange(UnalignedAddr, ZeroSize).End == AlignPageRange(UnalignedAddr, ZeroSize).Offset);

  // 2. Legacy IntersectsExecutable / InvalidateAlignedInterval wrapped End < Offset on near-UINT64_MAX spans.
  const uint64_t HighAddr = 0xFFFF'FFFF'FFFF'F000ULL;
  const uint64_t OverSize = 0x2000;
  const uint64_t LegacyWrapBase = HighAddr & FEX_PAGE_MASK;
  const uint64_t LegacyWrapSize =
    std::max(OverSize, (HighAddr - LegacyWrapBase + OverSize + FEX_PAGE_SIZE - 1) & FEX_PAGE_MASK);
  const uint64_t LegacyWrapEnd = LegacyWrapBase + LegacyWrapSize;
  CHECK(LegacyWrapEnd < LegacyWrapBase); // Legacy bug: inverted interval {0xFFFF...F000, 0x1000}!
  const auto FixedWrap = AlignNullWildcardPageRange(HighAddr, OverSize);
  CHECK(FixedWrap.Offset == HighAddr);
  CHECK(FixedWrap.End == std::numeric_limits<uint64_t>::max());

  // 3. Legacy HandleImageMap inserted unaligned {SectionBase, SectionBase + VirtualSize}, missing tail-page writes.
  IntervalList<uint64_t> LegacyRWX;
  const uint64_t SecBase = 0x1'4000'1000ULL;
  const uint32_t UnalignedVSize = 0x1234;
  LegacyRWX.Insert({SecBase, SecBase + UnalignedVSize});
  CHECK_FALSE(LegacyRWX.Query(SecBase + 0x1500).Enclosed); // Legacy bug: tail write on same page misses RWXIntervals!
  const auto FixedSec = ComputePESectionTracking(0x1'4000'0000ULL, 0x1000, UnalignedVSize, 0x1400, true, true, true, false);
  IntervalList<uint64_t> FixedRWX;
  FixedRWX.Insert(FixedSec.Range);
  CHECK(FixedRWX.Query(SecBase + 0x1500).Enclosed);
}

TEST_CASE("IntervalList: Insert coalesces adjacent spans and Remove splits without touching neighbors", "[WinInvalidation]") {
  IntervalList<uint64_t> List;
  constexpr uint64_t Base = 0x1'0000'0000ULL;
  constexpr size_t NumPages = 4500;

  // Insert 4,500 adjacent 4 KiB pages in scattered/alternating order (evens first, then odds).
  for (size_t i = 0; i < NumPages; i += 2) {
    List.Insert({Base + i * FEX_PAGE_SIZE, Base + (i + 1) * FEX_PAGE_SIZE});
  }
  for (size_t i = 1; i < NumPages; i += 2) {
    List.Insert({Base + i * FEX_PAGE_SIZE, Base + (i + 1) * FEX_PAGE_SIZE});
  }

  size_t SpanCount = 0;
  for (const auto& I : List) {
    ++SpanCount;
    CHECK(I.Offset == Base);
    CHECK(I.End == Base + NumPages * FEX_PAGE_SIZE);
  }
  REQUIRE(SpanCount == 1);
  CHECK(List.Query(Base).Enclosed);
  CHECK(List.Query(Base + (NumPages / 2) * FEX_PAGE_SIZE).Enclosed);
  CHECK_FALSE(List.Query(Base + NumPages * FEX_PAGE_SIZE).Enclosed);

  // Removing a single interior page splits into 2 spans.
  const uint64_t Mid = Base + 2000 * FEX_PAGE_SIZE;
  List.Remove({Mid, Mid + FEX_PAGE_SIZE});
  CHECK_FALSE(List.Query(Mid).Enclosed);
  CHECK(List.Query(Mid - FEX_PAGE_SIZE).Enclosed);
  CHECK(List.Query(Mid + FEX_PAGE_SIZE).Enclosed);

  // Removing an adjacent non-overlapping span must not disturb either neighbor.
  List.Remove({Base + NumPages * FEX_PAGE_SIZE, Base + (NumPages + 4) * FEX_PAGE_SIZE});
  CHECK(List.Query(Base + (NumPages - 1) * FEX_PAGE_SIZE).Enclosed);
}

TEST_CASE("WinInvalidation: NextNonInlineInvalidationSubrange skips RWX-inline spans only", "[WinInvalidation]") {
  IntervalList<uint64_t> RWX;
  IntervalList<uint64_t> InlineSMC;

  // Layout across [0x10000, 0x17000):
  // - [0x10000, 0x11000): non-RWX exec (must invalidate)
  // - [0x11000, 0x12000): RWX, not inline (must invalidate)
  // - [0x12000, 0x14000): RWX & inline (MUST SKIP)
  // - [0x14000, 0x15000): RWX, not inline (must invalidate)
  // - [0x15000, 0x16000): non-RWX, inline flag present (must invalidate, not RWX)
  // - [0x16000, 0x17000): RWX & inline (MUST SKIP)
  RWX.Insert({0x11000, 0x15000});
  RWX.Insert({0x16000, 0x17000});
  InlineSMC.Insert({0x12000, 0x14000});
  InlineSMC.Insert({0x15000, 0x17000});

  std::vector<std::pair<uint64_t, uint64_t>> Invalidated;
  for (uint64_t Addr = 0x10000; Addr < 0x17000;) {
    const auto Sub = NextNonInlineInvalidationSubrange(Addr, 0x17000, true, RWX, InlineSMC);
    REQUIRE(Sub.Start == Addr);
    REQUIRE(Sub.End > Sub.Start);
    REQUIRE(Sub.End <= 0x17000);
    if (!Sub.Skip) {
      Invalidated.emplace_back(Sub.Start, Sub.End);
    }
    Addr = Sub.End;
  }

  REQUIRE(Invalidated.size() == 4);
  CHECK(Invalidated[0] == std::pair<uint64_t, uint64_t> {0x10000, 0x11000});
  CHECK(Invalidated[1] == std::pair<uint64_t, uint64_t> {0x11000, 0x12000});
  CHECK(Invalidated[2] == std::pair<uint64_t, uint64_t> {0x14000, 0x15000});
  CHECK(Invalidated[3] == std::pair<uint64_t, uint64_t> {0x15000, 0x16000});

  // With SkipInlineSMC == false, the entire range must be invalidated as a single span.
  const auto FullSub = NextNonInlineInvalidationSubrange(0x10000, 0x17000, false, RWX, InlineSMC);
  CHECK_FALSE(FullSub.Skip);
  CHECK(FullSub.Start == 0x10000);
  CHECK(FullSub.End == 0x17000);
}
