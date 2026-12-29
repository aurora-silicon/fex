// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/WinInvalidationHelpers.h>

#include <array>
#include <cstdint>
#include <cstring>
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

std::vector<ProtCall> CollectSubranges(uint64_t Start, uint64_t End, bool SkipInlineSMC, bool DEPDisabled, const IntervalList<uint64_t>& InlineSMC,
                                       const IntervalList<uint64_t>& DEPPromoted, uint64_t HostPageSize = FEX_PAGE_SIZE) {
  std::vector<ProtCall> Calls;
  for (uint64_t Addr = Start; Addr < End;) {
    const auto Sub = NextRWXProtectSubrange(Addr, End, SkipInlineSMC, DEPDisabled, InlineSMC, DEPPromoted, HostPageSize);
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

std::vector<ProtCall> CollectTrapCalls(uint64_t Address, uint64_t Size, uint64_t HostPageSize, bool DEPDisabled,
                                       const IntervalList<uint64_t>& RWXIntervals, const IntervalList<uint64_t>& InlineSMC,
                                       const IntervalList<uint64_t>& DEPPromoted) {
  std::vector<ProtCall> Calls;
  if (Size == 0) {
    return Calls;
  }
  const uint64_t PageSize = NormalizeHostPageSize(HostPageSize);
  const auto Range = PageSize > FEX_PAGE_SIZE ? AlignPageRange(Address, Size, PageSize) : Interval {Address, SaturatingRangeEnd(Address, Size)};
  for (uint64_t Cur = Range.Offset; Cur < Range.End;) {
    const auto TrapRange = NextTrappableRWXRange(Cur, Range.End, PageSize, RWXIntervals);
    if (TrapRange.Offset >= TrapRange.End) {
      break;
    }
    auto SubCalls = CollectSubranges(TrapRange.Offset, TrapRange.End, true, DEPDisabled, InlineSMC, DEPPromoted, PageSize);
    Calls.insert(Calls.end(), SubCalls.begin(), SubCalls.end());
    Cur = TrapRange.End;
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

TEST_CASE("WinInvalidation: Host page size normalization, madvise probe, and auxv parsing", "[WinInvalidation]") {
  CHECK(NormalizeHostPageSize(0) == FEX_PAGE_SIZE);
  CHECK(NormalizeHostPageSize(1024) == FEX_PAGE_SIZE);
  CHECK(NormalizeHostPageSize(4096) == 4096);
  CHECK(NormalizeHostPageSize(12288) == FEX_PAGE_SIZE);
  CHECK(NormalizeHostPageSize(16384) == 16384);
  CHECK(NormalizeHostPageSize(65536) == 65536);

  constexpr uint64_t Base64K = 0x7FFF'0000'0000ULL;
  for (uint64_t KernelPageSize : {4096ULL, 16384ULL, 65536ULL}) {
    const uint64_t Detected =
      ProbeHostPageSize(Base64K, [KernelPageSize](uint64_t Addr, uint64_t) { return (Addr & (KernelPageSize - 1ULL)) == 0; });
    CHECK(Detected == KernelPageSize);
  }

  // Reject unaligned base, stubbed always-true madvise, and always-failing madvise.
  CHECK(ProbeHostPageSize(0, [](uint64_t, uint64_t) { return true; }) == 0);
  CHECK(ProbeHostPageSize(Base64K + 0x1000, [](uint64_t, uint64_t) { return true; }) == 0);
  CHECK(ProbeHostPageSize(Base64K, [](uint64_t, uint64_t) { return true; }) == 0);
  CHECK(ProbeHostPageSize(Base64K, [](uint64_t, uint64_t) { return false; }) == 0);

  // Linux /proc/self/auxv parsing.
  auto MakeAuxv = [](std::initializer_list<std::pair<uint64_t, uint64_t>> Entries) {
    std::vector<uint8_t> Buf(Entries.size() * 16);
    size_t Off = 0;
    for (auto [Tag, Val] : Entries) {
      std::memcpy(Buf.data() + Off, &Tag, sizeof(Tag));
      std::memcpy(Buf.data() + Off + 8, &Val, sizeof(Val));
      Off += 16;
    }
    return Buf;
  };

  for (uint64_t KernelPageSize : {4096ULL, 16384ULL, 65536ULL}) {
    const auto Buf = MakeAuxv({{3, 0x400040}, {16, 0x1234}, {6, KernelPageSize}, {0, 0}});
    CHECK(ParseLinuxAuxvPageSize(Buf.data(), Buf.size()) == KernelPageSize);
  }

  // AT_NULL stops scanning before a trailing AT_PAGESZ.
  const auto Terminated = MakeAuxv({{3, 0x1000}, {0, 0}, {6, 16384}});
  CHECK(ParseLinuxAuxvPageSize(Terminated.data(), Terminated.size()) == 0);

  // Reject non-power-of-two, too-small, too-large, empty, and truncated buffers.
  const auto BadPow2 = MakeAuxv({{6, 12288}, {0, 0}});
  const auto TooSmall = MakeAuxv({{6, 2048}, {0, 0}});
  const auto TooLarge = MakeAuxv({{6, 131072}, {0, 0}});
  CHECK(ParseLinuxAuxvPageSize(BadPow2.data(), BadPow2.size()) == 0);
  CHECK(ParseLinuxAuxvPageSize(TooSmall.data(), TooSmall.size()) == 0);
  CHECK(ParseLinuxAuxvPageSize(TooLarge.data(), TooLarge.size()) == 0);
  CHECK(ParseLinuxAuxvPageSize(nullptr, 32) == 0);
  CHECK(ParseLinuxAuxvPageSize(BadPow2.data(), 8) == 0);
}

TEST_CASE("WinInvalidation: HostPageSize == 4096 preserves exact 4 KiB SMC behavior", "[WinInvalidation]") {
  constexpr uint64_t PoolBase = 0x1000'0000ULL;
  IntervalList<uint64_t> RWX;
  RWX.Insert({PoolBase + 0x1000, PoolBase + 0x2000}); // Single 4 KiB RWX page adjacent to RW data.

  IntervalList<uint64_t> InlineSMC;
  IntervalList<uint64_t> DEPPromoted;

  // On 4 KiB hosts, a single 4 KiB RWX page is trappable directly without inline SMC.
  const auto Calls = CollectTrapCalls(PoolBase + 0x1000, FEX_PAGE_SIZE, FEX_PAGE_SIZE, false, RWX, InlineSMC, DEPPromoted);
  REQUIRE(Calls.size() == 1);
  CHECK(Calls[0].Start == PoolBase + 0x1000);
  CHECK(Calls[0].End == PoolBase + 0x2000);

  const auto Clip = ClipExecutableRangeForSMC(PoolBase + 0x1000, PoolBase + 0x1000, PoolBase + 0x2000, true, false, FEX_PAGE_SIZE, RWX, InlineSMC);
  CHECK(Clip.Base == PoolBase + 0x1000);
  CHECK(Clip.Size == FEX_PAGE_SIZE);
  CHECK(Clip.Writable);
  CHECK_FALSE(Clip.NeedsInlineSMCChecks);

  // Promoting one 4 KiB page on a 4 KiB host does NOT promote sibling 4 KiB pages.
  RWX.Insert({PoolBase, PoolBase + 0x4000});
  InlineSMC.Insert({PoolBase, PoolBase + 0x1000});
  const auto FaultRange = ComputeHostAlignedFaultRange(PoolBase + 0x234, FEX_PAGE_SIZE);
  CHECK(FaultRange.Offset == PoolBase);
  CHECK(FaultRange.End == PoolBase + 0x1000);

  const auto SiblingCalls = CollectTrapCalls(PoolBase + 0x1000, 0x3000, FEX_PAGE_SIZE, false, RWX, InlineSMC, DEPPromoted);
  REQUIRE(SiblingCalls.size() == 1);
  CHECK(SiblingCalls[0].Start == PoolBase + 0x1000);
  CHECK(SiblingCalls[0].End == PoolBase + 0x4000);

  const auto SiblingClip = ClipExecutableRangeForSMC(PoolBase + 0x1000, PoolBase, PoolBase + 0x4000, true, false, FEX_PAGE_SIZE, RWX, InlineSMC);
  CHECK(SiblingClip.Base == PoolBase + 0x1000);
  CHECK(SiblingClip.Size == 0x3000);
  CHECK_FALSE(SiblingClip.NeedsInlineSMCChecks);
}

TEST_CASE("WinInvalidation: 16 KiB host page expands traps to full RWX host pages and skips promoted host pages", "[WinInvalidation]") {
  constexpr uint64_t HostPageSize = 16384;
  constexpr uint64_t PoolBase = 0x2000'0000ULL;
  constexpr uint64_t PoolSize = 32 * FEX_PAGE_SIZE; // 128 KiB = eight 16 KiB host pages

  IntervalList<uint64_t> RWX;
  RWX.Insert({PoolBase, PoolBase + PoolSize});
  IntervalList<uint64_t> InlineSMC;
  IntervalList<uint64_t> DEPPromoted;

  // 1. Executing a single 4 KiB sub-page (pool + 0x1000) traps all 4 sibling sub-pages [pool, pool + 0x4000)
  // so Wine actually drops Linux PROT_WRITE on the 16 KiB host page.
  const auto TrapPage0 = CollectTrapCalls(PoolBase + 0x1000, FEX_PAGE_SIZE, HostPageSize, false, RWX, InlineSMC, DEPPromoted);
  REQUIRE(TrapPage0.size() == 1);
  CHECK(TrapPage0[0].Start == PoolBase);
  CHECK(TrapPage0[0].End == PoolBase + HostPageSize);

  // Executing pool + 0x14000 while 0x15000..0x17000 are unexecuted traps [pool + 0x14000, pool + 0x18000).
  const auto TrapPage5 = CollectTrapCalls(PoolBase + 0x14000, FEX_PAGE_SIZE, HostPageSize, false, RWX, InlineSMC, DEPPromoted);
  REQUIRE(TrapPage5.size() == 1);
  CHECK(TrapPage5[0].Start == PoolBase + 0x14000);
  CHECK(TrapPage5[0].End == PoolBase + 0x18000);

  // 2. Four separate adjacent uncoalesced 4 KiB RWX intervals still form one complete 16 KiB host page.
  IntervalList<uint64_t> UncoalescedRWX;
  for (uint64_t Off = 0; Off < HostPageSize; Off += FEX_PAGE_SIZE) {
    UncoalescedRWX.Insert({PoolBase + Off, PoolBase + Off + FEX_PAGE_SIZE});
  }
  CHECK(IsRangeFullyCovered(UncoalescedRWX, PoolBase, PoolBase + HostPageSize));
  const auto UncoalescedCalls = CollectTrapCalls(PoolBase + 0x2000, FEX_PAGE_SIZE, HostPageSize, false, UncoalescedRWX, InlineSMC, DEPPromoted);
  REQUIRE(UncoalescedCalls.size() == 1);
  CHECK(UncoalescedCalls[0].Start == PoolBase);
  CHECK(UncoalescedCalls[0].End == PoolBase + HostPageSize);

  // 3. Fault alignment covers the full 16 KiB host page (all 4 sibling 4 KiB sub-pages).
  const auto FaultRange = ComputeHostAlignedFaultRange(PoolBase + 0x5234, HostPageSize);
  CHECK(FaultRange.Offset == PoolBase + 0x4000);
  CHECK(FaultRange.End == PoolBase + 0x8000);

  // 4. Even if InlineSMCIntervals contains only ONE 4 KiB sub-page inside [pool + 0x4000, pool + 0x8000)
  // (e.g. .themida or after a sibling sub-page was toggled RX -> RWX), NextRWXProtectSubrange NEVER re-traps
  // any part of that 16 KiB host page, and ClipExecutableRangeForSMC marks ALL 4 sibling sub-pages inline-SMC.
  InlineSMC.Insert({PoolBase + 0x5000, PoolBase + 0x6000});
  const auto SpanCalls = CollectTrapCalls(PoolBase, 3 * HostPageSize, HostPageSize, false, RWX, InlineSMC, DEPPromoted);
  REQUIRE(SpanCalls.size() == 2);
  CHECK(SpanCalls[0].Start == PoolBase);
  CHECK(SpanCalls[0].End == PoolBase + 0x4000);
  CHECK(SpanCalls[1].Start == PoolBase + 0x8000);
  CHECK(SpanCalls[1].End == PoolBase + 0xC000);

  // Reprotecting a sibling 4 KiB sub-page (pool + 0x4000 or pool + 0x7000) produces ZERO trap calls.
  CHECK(CollectTrapCalls(PoolBase + 0x4000, FEX_PAGE_SIZE, HostPageSize, false, RWX, InlineSMC, DEPPromoted).empty());
  CHECK(CollectTrapCalls(PoolBase + 0x7000, FEX_PAGE_SIZE, HostPageSize, false, RWX, InlineSMC, DEPPromoted).empty());

  // All 4 sub-pages in [pool + 0x4000, pool + 0x8000) get NeedsInlineSMCChecks == true.
  for (uint64_t Off = 0x4000; Off < 0x8000; Off += FEX_PAGE_SIZE) {
    const auto Clip = ClipExecutableRangeForSMC(PoolBase + Off, PoolBase, PoolBase + PoolSize, true, false, HostPageSize, RWX, InlineSMC);
    CHECK(Clip.NeedsInlineSMCChecks);
    CHECK(Clip.Base == PoolBase + 0x4000);
    CHECK(Clip.Size == HostPageSize);
  }

  // Non-inline host pages on both sides of [0x4000, 0x8000) stay non-inline and never bleed into [0x4000, 0x8000).
  const auto BeforeClip = ClipExecutableRangeForSMC(PoolBase + 0x1000, PoolBase, PoolBase + PoolSize, true, false, HostPageSize, RWX, InlineSMC);
  CHECK_FALSE(BeforeClip.NeedsInlineSMCChecks);
  CHECK(BeforeClip.Base == PoolBase);
  CHECK(BeforeClip.Base + BeforeClip.Size == PoolBase + 0x4000);

  const auto AfterClip = ClipExecutableRangeForSMC(PoolBase + 0x8000, PoolBase, PoolBase + PoolSize, true, false, HostPageSize, RWX, InlineSMC);
  CHECK_FALSE(AfterClip.NeedsInlineSMCChecks);
  CHECK(AfterClip.Base == PoolBase + 0x8000);
  CHECK(AfterClip.Base + AfterClip.Size == PoolBase + PoolSize);
}

TEST_CASE("WinInvalidation: 16 KiB mixed RWX + RW data host pages never trap writable data and use inline SMC", "[WinInvalidation]") {
  constexpr uint64_t HostPageSize = 16384;
  constexpr uint64_t Base = 0x3000'0000ULL;

  // Unaligned RWX region [Base + 0x1000, Base + 0x15000):
  // - [Base + 0x0000, Base + 0x4000): partial (Base + 0x0000 is non-RWX RW data / RO header)
  // - [Base + 0x4000, Base + 0x14000): 4 full 16 KiB RWX host pages
  // - [Base + 0x14000, Base + 0x18000): partial (Base + 0x15000..0x18000 is RW data)
  IntervalList<uint64_t> RWX;
  RWX.Insert({Base + 0x1000, Base + 0x15000});
  IntervalList<uint64_t> InlineSMC;
  IntervalList<uint64_t> DEPPromoted;

  // Partial leading host page: NEVER trapped, MUST use inline SMC.
  CHECK(CollectTrapCalls(Base + 0x1000, FEX_PAGE_SIZE, HostPageSize, false, RWX, InlineSMC, DEPPromoted).empty());
  const auto LeadClip = ClipExecutableRangeForSMC(Base + 0x1000, Base + 0x1000, Base + 0x15000, true, false, HostPageSize, RWX, InlineSMC);
  CHECK(LeadClip.NeedsInlineSMCChecks);
  CHECK(LeadClip.Base == Base + 0x1000);
  CHECK(LeadClip.Size == 0x3000);

  // Full middle host pages: trapped as complete 16 KiB host pages, non-inline, clipped strictly to [0x4000, 0x14000).
  const auto FullCalls = CollectTrapCalls(Base + 0x1000, 0x14000, HostPageSize, false, RWX, InlineSMC, DEPPromoted);
  REQUIRE(FullCalls.size() == 1);
  CHECK(FullCalls[0].Start == Base + 0x4000);
  CHECK(FullCalls[0].End == Base + 0x14000);

  const auto MidClip = ClipExecutableRangeForSMC(Base + 0x8000, Base + 0x1000, Base + 0x15000, true, false, HostPageSize, RWX, InlineSMC);
  CHECK_FALSE(MidClip.NeedsInlineSMCChecks);
  CHECK(MidClip.Base == Base + 0x4000);
  CHECK(MidClip.Base + MidClip.Size == Base + 0x14000);

  // Partial trailing host page: NEVER trapped, MUST use inline SMC.
  CHECK(CollectTrapCalls(Base + 0x14000, FEX_PAGE_SIZE, HostPageSize, false, RWX, InlineSMC, DEPPromoted).empty());
  const auto TrailClip = ClipExecutableRangeForSMC(Base + 0x14000, Base + 0x1000, Base + 0x15000, true, false, HostPageSize, RWX, InlineSMC);
  CHECK(TrailClip.NeedsInlineSMCChecks);
  CHECK(TrailClip.Base == Base + 0x14000);
  CHECK(TrailClip.Size == 0x1000);

  // Mixed genuine RWX + DEP-promoted RW filling one complete 16 KiB host page splits DEP protections properly.
  IntervalList<uint64_t> DEPRWX;
  DEPRWX.Insert({Base, Base + HostPageSize});
  DEPPromoted.Insert({Base + 0x2000, Base + 0x4000});
  const auto DEPCalls = CollectTrapCalls(Base, FEX_PAGE_SIZE, HostPageSize, true, DEPRWX, InlineSMC, DEPPromoted);
  REQUIRE(DEPCalls.size() == 2);
  CHECK(DEPCalls[0].Start == Base);
  CHECK(DEPCalls[0].End == Base + 0x2000);
  CHECK_FALSE(DEPCalls[0].IsDEPPromoted);
  CHECK(DEPCalls[1].Start == Base + 0x2000);
  CHECK(DEPCalls[1].End == Base + 0x4000);
  CHECK(DEPCalls[1].IsDEPPromoted);
}

TEST_CASE("WinInvalidation: Simulated 16 KiB Wine mprotect OR-model eliminates silent stale code", "[WinInvalidation]") {
  constexpr uint64_t HostPageSize = 16384;
  constexpr uint64_t PoolBase = 0x4000'0000ULL;
  constexpr size_t NumSubPages = 32; // 32 * 4 KiB = 8 * 16 KiB host pages
  constexpr size_t SubPerHost = HostPageSize / FEX_PAGE_SIZE;

  struct Wine16KSim {
    uint64_t TrackerHostPageSize;
    std::array<bool, NumSubPages> VProtWritable {};
    std::array<uint32_t, NumSubPages> LiveVersion {};
    std::array<bool, NumSubPages> HasCompiled {};
    std::array<uint32_t, NumSubPages> CompiledVersion {};
    std::array<bool, NumSubPages> CompiledInlineSMC {};
    std::array<uint32_t, NumSubPages> FaultCounts {};
    IntervalList<uint64_t> RWX;
    IntervalList<uint64_t> InlineSMC;
    IntervalList<uint64_t> EmptyDEP;
    uint32_t RetrappedPromotedPages {0};

    explicit Wine16KSim(uint64_t PageSize)
      : TrackerHostPageSize {PageSize} {
      VProtWritable.fill(true);
      RWX.Insert({PoolBase, PoolBase + NumSubPages * FEX_PAGE_SIZE});
    }

    // Wine virtual.c:get_unix_prot ORs all 4 KiB sub-pages in the 16 KiB host page.
    bool HostPageIsWritable(size_t SubIdx) const {
      const size_t HostFirst = (SubIdx / SubPerHost) * SubPerHost;
      for (size_t i = 0; i < SubPerHost; ++i) {
        if (VProtWritable[HostFirst + i]) {
          return true;
        }
      }
      return false;
    }

    void CompileAndExecute(size_t SubIdx, uint32_t& StaleExecutions) {
      const uint64_t Addr = PoolBase + SubIdx * FEX_PAGE_SIZE;
      if (!HasCompiled[SubIdx]) {
        const auto TrapCalls = CollectTrapCalls(Addr, FEX_PAGE_SIZE, TrackerHostPageSize, false, RWX, InlineSMC, EmptyDEP);
        for (const auto& Call : TrapCalls) {
          for (uint64_t P = Call.Start; P < Call.End; P += FEX_PAGE_SIZE) {
            const size_t Idx = static_cast<size_t>((P - PoolBase) / FEX_PAGE_SIZE);
            if (InlineSMC.Query(P).Enclosed) {
              ++RetrappedPromotedPages;
            }
            VProtWritable[Idx] = false;
          }
        }
        const auto Clip =
          ClipExecutableRangeForSMC(Addr, PoolBase, PoolBase + NumSubPages * FEX_PAGE_SIZE, true, false, TrackerHostPageSize, RWX, InlineSMC);
        HasCompiled[SubIdx] = true;
        CompiledVersion[SubIdx] = LiveVersion[SubIdx];
        CompiledInlineSMC[SubIdx] = Clip.NeedsInlineSMCChecks;
      }

      if (CompiledVersion[SubIdx] != LiveVersion[SubIdx]) {
        if (CompiledInlineSMC[SubIdx]) {
          // Inline SMC CRC check detects the stale bytes and recompiles.
          CompiledVersion[SubIdx] = LiveVersion[SubIdx];
        } else {
          ++StaleExecutions;
        }
      }
    }

    void SelfModify(size_t SubIdx) {
      const uint64_t Addr = PoolBase + SubIdx * FEX_PAGE_SIZE;
      // If the 16 KiB Linux host page still has PROT_WRITE, the write NEVER faults!
      if (!HostPageIsWritable(SubIdx)) {
        const auto FaultRange = ComputeHostAlignedFaultRange(Addr, TrackerHostPageSize);
        bool Invalidated = false;
        for (uint64_t P = FaultRange.Offset; P < FaultRange.End; P += FEX_PAGE_SIZE) {
          const size_t Idx = static_cast<size_t>((P - PoolBase) / FEX_PAGE_SIZE);
          if (HasCompiled[Idx]) {
            HasCompiled[Idx] = false;
            Invalidated = true;
          }
        }
        const size_t TrackIdx = static_cast<size_t>((FaultRange.Offset - PoolBase) / FEX_PAGE_SIZE);
        if (Invalidated && !InlineSMC.Intersect(FaultRange)) {
          if (++FaultCounts[TrackIdx] >= 4) {
            InlineSMC.Insert(FaultRange);
          }
        }
        for (uint64_t P = FaultRange.Offset; P < FaultRange.End; P += FEX_PAGE_SIZE) {
          const size_t Idx = static_cast<size_t>((P - PoolBase) / FEX_PAGE_SIZE);
          VProtWritable[Idx] = true;
        }
      }
      ++LiveVersion[SubIdx];
    }
  };

  auto RunReproWorkload = [](uint64_t TrackerPageSize) {
    Wine16KSim Sim(TrackerPageSize);
    uint32_t StaleExecutions = 0;

    // 1. Partial-16K-page execution: execute sub-pages 1, 2, 3 (leaving sub-page 0 unexecuted),
    // and sub-page 20 (leaving 21, 22, 23 unexecuted), then modify and re-execute.
    for (int Round = 0; Round < 20; ++Round) {
      for (size_t Pg : {size_t {1}, size_t {2}, size_t {3}, size_t {20}}) {
        Sim.CompileAndExecute(Pg, StaleExecutions);
        Sim.SelfModify(Pg);
        Sim.CompileAndExecute(Pg, StaleExecutions);
      }
    }

    // 2. Full-16K-page execution followed by promotion of sub-page 4 (host page [0x4000, 0x8000)):
    // modify sub-page 4 past promotion threshold while sibling sub-pages 5, 6, 7 are compiled,
    // then modify and execute sibling sub-pages 5, 6, 7.
    for (int Round = 0; Round < 10; ++Round) {
      for (size_t Pg = 4; Pg < 8; ++Pg) {
        Sim.CompileAndExecute(Pg, StaleExecutions);
      }
      Sim.SelfModify(4);
      Sim.CompileAndExecute(4, StaleExecutions);
      for (size_t Pg = 5; Pg < 8; ++Pg) {
        Sim.SelfModify(Pg);
        Sim.CompileAndExecute(Pg, StaleExecutions);
      }
    }

    return std::pair {StaleExecutions, Sim.RetrappedPromotedPages};
  };

  // Negative control: 4 KiB tracking on a 16 KiB Wine host reproduces massive silent stale-code execution.
  const auto [LegacyStale, LegacyRetrapped] = RunReproWorkload(FEX_PAGE_SIZE);
  CHECK(LegacyStale > 100);

  // Fix: 16 KiB host-page tracking achieves ZERO silent stale executions and ZERO re-trapped promoted pages.
  const auto [FixedStale, FixedRetrapped] = RunReproWorkload(HostPageSize);
  CHECK(FixedStale == 0);
  CHECK(FixedRetrapped == 0);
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

TEST_CASE("WinInvalidation: OverlapsKUserSharedData rejects KUSER_SHARED_DATA pages", "[WinInvalidation]") {
  CHECK_FALSE(OverlapsKUserSharedData(0x7FFE'0320ULL, 0));
  CHECK_FALSE(OverlapsKUserSharedData(0x7FFD'F000ULL, 0x1000ULL));
  CHECK_FALSE(OverlapsKUserSharedData(0x7FFD'FFFCULL, 4));
  CHECK_FALSE(OverlapsKUserSharedData(0x7FFF'0000ULL, 0x1000ULL));

  // Direct loads inside KUSER_SHARED_DATA (e.g., TickCountLowDeprecated at 0x7FFE0320).
  CHECK(OverlapsKUserSharedData(0x7FFE'0320ULL, 4));
  CHECK(OverlapsKUserSharedData(0x7FFE'0008ULL, 8));
  CHECK(OverlapsKUserSharedData(0x7FFE'0000ULL, 0x1000ULL));
  CHECK(OverlapsKUserSharedData(0x7FFE'0FFFULL, 1));
  CHECK(OverlapsKUserSharedData(0x7FFE'1000ULL, 0x1000ULL));

  // Ranges straddling either boundary or saturating at UINT64_MAX.
  CHECK(OverlapsKUserSharedData(0x7FFD'FFFCULL, 8));
  CHECK(OverlapsKUserSharedData(0x7FFE'FFFCULL, 8));
  CHECK(OverlapsKUserSharedData(0x7FFD'0000ULL, 0x3'0000ULL));
  CHECK(OverlapsKUserSharedData(0x7FFE'0320ULL, std::numeric_limits<uint64_t>::max()));
}

TEST_CASE("WinInvalidation: NextUntrappedSubrange skips trapped spans cleanly", "[WinInvalidation]") {
  FEXCore::IntervalList<uint64_t> Trapped;
  const auto Full = NextUntrappedSubrange(0x10000, 0x20000, Trapped);
  CHECK(Full.Offset == 0x10000);
  CHECK(Full.End == 0x20000);

  Trapped.Insert({0x10000, 0x14000});
  Trapped.Insert({0x18000, 0x1C000});

  std::vector<Interval> Untrapped;
  for (uint64_t Pos = 0x10000; Pos < 0x20000;) {
    const auto Sub = NextUntrappedSubrange(Pos, 0x20000, Trapped);
    if (Sub.Offset >= Sub.End) {
      break;
    }
    Untrapped.push_back(Sub);
    Pos = Sub.End;
  }
  REQUIRE(Untrapped.size() == 2);
  CHECK(Untrapped[0].Offset == 0x14000);
  CHECK(Untrapped[0].End == 0x18000);
  CHECK(Untrapped[1].Offset == 0x1C000);
  CHECK(Untrapped[1].End == 0x20000);

  // Once the remaining holes are inserted, nothing remains untrapped.
  Trapped.Insert({0x14000, 0x18000});
  Trapped.Insert({0x1C000, 0x20000});
  const auto Empty = NextUntrappedSubrange(0x10000, 0x20000, Trapped);
  CHECK(Empty.Offset == 0x20000);
  CHECK(Empty.End == 0x20000);
}

TEST_CASE("WinInvalidation: IsRangeAlreadyTrappedForSMC handles 4K, 16K, inline SMC, and partial host pages", "[WinInvalidation]") {
  constexpr uint64_t Page4K = 0x1000;
  constexpr uint64_t Page16K = 0x4000;

  FEXCore::IntervalList<uint64_t> RWX;
  FEXCore::IntervalList<uint64_t> InlineSMC;
  FEXCore::IntervalList<uint64_t> Trapped;

  // Empty size and non-RWX ranges require no trap.
  CHECK(IsRangeAlreadyTrappedForSMC(0x10000, 0, Page16K, RWX, InlineSMC, Trapped));
  CHECK(IsRangeAlreadyTrappedForSMC(0x10000, Page4K, Page16K, RWX, InlineSMC, Trapped));
  CHECK(IsRangeAlreadyTrappedForSMC(0x10000, Page4K, Page4K, RWX, InlineSMC, Trapped));

  // 16 KiB host pages: [0x10000..0x1C000) is 3 full RWX host pages; [0x1C000..0x1E000) is a partial 8 KiB RWX page.
  RWX.Insert({0x10000, 0x1E000});
  // Middle 16 KiB host page has one 4 KiB inline-SMC sub-page -> whole host page is skipped for trapping.
  InlineSMC.Insert({0x15000, 0x16000});

  CHECK_FALSE(IsRangeAlreadyTrappedForSMC(0x10000, Page4K, Page16K, RWX, InlineSMC, Trapped));
  // Middle host page (inline SMC) and trailing partial host page require no trap.
  CHECK(IsRangeAlreadyTrappedForSMC(0x14000, Page4K, Page16K, RWX, InlineSMC, Trapped));
  CHECK(IsRangeAlreadyTrappedForSMC(0x16000, Page4K, Page16K, RWX, InlineSMC, Trapped));
  CHECK(IsRangeAlreadyTrappedForSMC(0x1C000, Page4K, Page16K, RWX, InlineSMC, Trapped));

  // Trap the first host page only -> first page is trapped, third is not.
  Trapped.Insert({0x10000, 0x14000});
  CHECK(IsRangeAlreadyTrappedForSMC(0x11000, Page4K, Page16K, RWX, InlineSMC, Trapped));
  CHECK_FALSE(IsRangeAlreadyTrappedForSMC(0x10000, 0xE000, Page16K, RWX, InlineSMC, Trapped));

  // Trap the third host page -> entire [0x10000..0x1E000) needs no NtProtectVirtualMemory call.
  Trapped.Insert({0x18000, 0x1C000});
  CHECK(IsRangeAlreadyTrappedForSMC(0x10000, 0xE000, Page16K, RWX, InlineSMC, Trapped));
  CHECK(IsRangeAlreadyTrappedForSMC(0x19000, Page4K, Page16K, RWX, InlineSMC, Trapped));

  // Untrapping the third host page forces re-trap on 16 KiB host.
  Trapped.Remove({0x18000, 0x1C000});
  CHECK_FALSE(IsRangeAlreadyTrappedForSMC(0x19000, Page4K, Page16K, RWX, InlineSMC, Trapped));

  // 4 KiB host mode: inline-SMC only skips [0x15000..0x16000), sibling pages in [0x14000..0x18000) still require traps.
  CHECK(IsRangeAlreadyTrappedForSMC(0x15000, Page4K, Page4K, RWX, InlineSMC, Trapped));
  CHECK_FALSE(IsRangeAlreadyTrappedForSMC(0x16000, Page4K, Page4K, RWX, InlineSMC, Trapped));
  Trapped.Insert({0x14000, 0x15000});
  Trapped.Insert({0x16000, 0x1E000});
  CHECK(IsRangeAlreadyTrappedForSMC(0x10000, 0xE000, Page4K, RWX, InlineSMC, Trapped));
}
