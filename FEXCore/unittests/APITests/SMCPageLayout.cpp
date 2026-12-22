// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/SMCPageLayout.h>

#include <cstdint>
#include <limits>
#include <set>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
struct ProtectSpan {
  uint64_t Base;
  uint64_t Size;

  bool operator==(const ProtectSpan&) const = default;
};

std::vector<ProtectSpan> CollectSpans(uint64_t ExecBase, uint64_t ProtBase, uint64_t Size, size_t HostPageSize,
                                      const FEXCore::IntervalList<uint64_t>& InlineIntervals) {
  std::vector<ProtectSpan> Spans;
  FEXCore::Utils::ForEachNonInlineSMCProtectSpan(ExecBase, ProtBase, Size, HostPageSize, InlineIntervals,
                                                 [&](uint64_t SpanBase, uint64_t SpanSize) {
                                                   Spans.push_back({SpanBase, SpanSize});
                                                 });
  return Spans;
}
} // namespace

TEST_CASE("SMCPageLayout - Normalization and host-page range alignment") {
  // Negative control: legacy 4 KiB alignment leaves a fault at +0x1000 misaligned on 16 KiB and 64 KiB hosts.
  constexpr uint64_t FaultAddr = 0x1000'5123ULL;
  constexpr uint64_t Legacy4KBase = FaultAddr & FEXCore::Utils::FEX_PAGE_MASK;
  CHECK(Legacy4KBase == 0x1000'5000ULL);
  CHECK((Legacy4KBase % 16384ULL) != 0);
  CHECK((Legacy4KBase % 65536ULL) != 0);

  // Normalization clamps invalid / sub-4K / non-power-of-two values to FEX_PAGE_SIZE.
  CHECK(FEXCore::Utils::NormalizeSMCHostPageSize(0) == 4096);
  CHECK(FEXCore::Utils::NormalizeSMCHostPageSize(2048) == 4096);
  CHECK(FEXCore::Utils::NormalizeSMCHostPageSize(12288) == 4096);
  CHECK(FEXCore::Utils::NormalizeSMCHostPageSize(4096) == 4096);
  CHECK(FEXCore::Utils::NormalizeSMCHostPageSize(16384) == 16384);
  CHECK(FEXCore::Utils::NormalizeSMCHostPageSize(65536) == 65536);

  for (size_t HostPage : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    const uint64_t AlignedFault = FEXCore::Utils::AlignDownSMCPage(FaultAddr, HostPage);
    CHECK(FEXCore::Utils::IsSMCPageAligned(AlignedFault, HostPage));
    CHECK(AlignedFault <= FaultAddr);
    CHECK(FaultAddr < AlignedFault + HostPage);

    const auto Range = FEXCore::Utils::ComputeSMCHostPageRange(FaultAddr, 64, HostPage);
    REQUIRE_FALSE(Range.Empty());
    CHECK(FEXCore::Utils::IsSMCPageAligned(Range.Base, HostPage));
    CHECK(FEXCore::Utils::IsSMCPageAligned(Range.End, HostPage));
    CHECK(Range.Base == AlignedFault);
    CHECK(Range.Size() == HostPage);
  }

  // Exact alignment check for 16 KiB and 64 KiB hosts.
  CHECK(FEXCore::Utils::AlignDownSMCPage(FaultAddr, 16384) == 0x1000'4000ULL);
  CHECK(FEXCore::Utils::AlignDownSMCPage(FaultAddr, 65536) == 0x1000'0000ULL);
  CHECK(FEXCore::Utils::AlignUpSMCPageSize(0, 16384) == 0);
  CHECK(FEXCore::Utils::AlignUpSMCPageSize(4096, 16384) == 16384);
  CHECK(FEXCore::Utils::AlignUpSMCPageSize(16384, 16384) == 16384);
  CHECK(FEXCore::Utils::AlignUpSMCPageSize(16385, 16384) == 32768);

  // Overflow guards.
  CHECK(FEXCore::Utils::AlignUpSMCPageSize(std::numeric_limits<uint64_t>::max() - 10, 16384) == 0);
  CHECK(FEXCore::Utils::ComputeSMCHostPageRange(0x10000, 0, 16384).Empty());
  CHECK(FEXCore::Utils::ComputeSMCHostPageRange(std::numeric_limits<uint64_t>::max() - 0x1000, 0x2000, 16384).Empty());
  CHECK(FEXCore::Utils::ComputeSMCHostPageRange(std::numeric_limits<uint64_t>::max() - 0x2000, 0x1000, 16384).Empty());
}

TEST_CASE("SMCPageLayout - ForEachNonInlineSMCProtectSpan skips host pages touching inline SMC") {
  constexpr size_t Page16K = 16384;
  constexpr uint64_t Base = 0x2000'0000ULL;

  // Case 1: No inline SMC intervals -> single coalesced host-page-aligned span.
  {
    FEXCore::IntervalList<uint64_t> Empty;
    const auto Spans = CollectSpans(Base + 0x1000, Base + 0x1000, 0x1000, Page16K, Empty);
    REQUIRE(Spans.size() == 1);
    CHECK(Spans[0] == ProtectSpan {Base, Page16K});
  }

  // Case 2: 4 KiB inline-SMC guest page inside host page 1 ([Base + 0x4000, Base + 0x8000))
  // must keep the entire host page 1 writable while coalescing host pages 0 and [2, 4).
  {
    FEXCore::IntervalList<uint64_t> Inline;
    Inline.Insert({Base + 0x5000, Base + 0x6000});

    const auto Spans = CollectSpans(Base, Base, 4 * Page16K, Page16K, Inline);
    REQUIRE(Spans.size() == 2);
    CHECK(Spans[0] == ProtectSpan {Base, Page16K});
    CHECK(Spans[1] == ProtectSpan {Base + 2 * Page16K, 2 * Page16K});
  }

  // Case 3: Inline-SMC interval starting at a host page boundary and ending mid-page
  // plus a second inline interval starting inside that same trailing host page.
  {
    FEXCore::IntervalList<uint64_t> Inline;
    Inline.Insert({Base + Page16K, Base + Page16K + 0x1000});
    Inline.Insert({Base + Page16K + 0x2000, Base + 2 * Page16K + 0x1000});

    const auto Spans = CollectSpans(Base, Base, 4 * Page16K, Page16K, Inline);
    REQUIRE(Spans.size() == 2);
    CHECK(Spans[0] == ProtectSpan {Base, Page16K});
    CHECK(Spans[1] == ProtectSpan {Base + 3 * Page16K, Page16K});
  }

  // Case 4: Shared mirror mapping where ProtBase != ExecBase.
  {
    constexpr uint64_t MirrorProtBase = 0x5000'0000ULL;
    FEXCore::IntervalList<uint64_t> Inline;
    Inline.Insert({Base + 2 * Page16K, Base + 3 * Page16K});

    const auto Spans = CollectSpans(Base, MirrorProtBase, 4 * Page16K, Page16K, Inline);
    REQUIRE(Spans.size() == 2);
    CHECK(Spans[0] == ProtectSpan {MirrorProtBase, 2 * Page16K});
    CHECK(Spans[1] == ProtectSpan {MirrorProtBase + 3 * Page16K, Page16K});
  }

  // Case 5: Exhaustive invariant check across 4 KiB, 16 KiB, and 64 KiB host pages.
  for (size_t HostPage : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    FEXCore::IntervalList<uint64_t> Inline;
    Inline.Insert({Base + HostPage + 4096, Base + HostPage + 8192});
    Inline.Insert({Base + 3 * HostPage, Base + 4 * HostPage});

    const uint64_t TotalSize = 6 * HostPage;
    const auto Spans = CollectSpans(Base, Base, TotalSize, HostPage, Inline);
    REQUIRE_FALSE(Spans.empty());

    for (const auto& Span : Spans) {
      CHECK(FEXCore::Utils::IsSMCPageAligned(Span.Base, HostPage));
      CHECK(Span.Size > 0);
      CHECK((Span.Size % HostPage) == 0);
      CHECK_FALSE(Inline.Intersect({Span.Base, Span.Base + Span.Size}));
    }

    // Verify every host page disjoint from Inline is covered by exactly one emitted span.
    for (size_t PageIdx = 0; PageIdx < 6; ++PageIdx) {
      const uint64_t PageStart = Base + PageIdx * HostPage;
      const uint64_t PageEnd = PageStart + HostPage;
      const bool HasInline = Inline.Intersect({PageStart, PageEnd});
      size_t CoverCount = 0;
      for (const auto& Span : Spans) {
        if (PageStart >= Span.Base && PageEnd <= Span.Base + Span.Size) {
          ++CoverCount;
        }
      }
      CHECK(CoverCount == (HasInline ? 0U : 1U));
    }
  }

  // Overflow guard: near-UINT64_MAX spans safely emit nothing.
  {
    FEXCore::IntervalList<uint64_t> Empty;
    CHECK(CollectSpans(std::numeric_limits<uint64_t>::max() - 0x2000, std::numeric_limits<uint64_t>::max() - 0x2000, 0x4000, Page16K, Empty)
            .empty());
  }
}

TEST_CASE("SMCPageLayout - Fault table set hashing distributes consecutive host pages") {
  constexpr size_t NumSets = 128;
  constexpr size_t NumWays = 4;

  for (size_t HostPage : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    std::set<size_t> DistinctSets;
    for (size_t i = 0; i < 64; ++i) {
      const uint64_t PageBase = 0x1'0000'0000ULL + i * HostPage;
      const size_t SetBase = FEXCore::Utils::GetSMCFaultTableSetBaseForPageSize(PageBase, HostPage, NumSets, NumWays);
      CHECK((SetBase % NumWays) == 0);
      CHECK(SetBase < NumSets * NumWays);
      DistinctSets.insert(SetBase / NumWays);
    }
    // 64 consecutive host pages should spread cleanly across many sets (not collapse to a handful).
    CHECK(DistinctSets.size() >= 40);
  }
}

#ifndef _WIN32
TEST_CASE("SMCPageLayout - Live kernel mprotect succeeds for emitted spans and rejects misaligned addresses") {
  const long RawHostPage = ::sysconf(_SC_PAGESIZE);
  REQUIRE(RawHostPage >= 4096);
  const size_t HostPage = FEXCore::Utils::NormalizeSMCHostPageSize(static_cast<size_t>(RawHostPage));

  const size_t TotalSize = 4 * HostPage;
  void* Mapping = ::mmap(nullptr, TotalSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Mapping != MAP_FAILED);

  const uint64_t Base = reinterpret_cast<uint64_t>(Mapping);

  // Negative control: kernel mprotect rejects a non-host-page-aligned address with EINVAL.
  errno = 0;
  CHECK(::mprotect(reinterpret_cast<void*>(Base + 16), HostPage, PROT_READ) == -1);
  CHECK(errno == EINVAL);

  // Mark host page 1 as inline-SMC and verify emitted spans succeed with real mprotect.
  FEXCore::IntervalList<uint64_t> Inline;
  Inline.Insert({Base + HostPage, Base + HostPage + 4096});

  const auto Spans = CollectSpans(Base + 64, Base + 64, TotalSize - 128, HostPage, Inline);
  REQUIRE(Spans.size() == 2);
  for (const auto& Span : Spans) {
    CHECK(::mprotect(reinterpret_cast<void*>(Span.Base), Span.Size, PROT_READ) == 0);
  }

  // Host page 1 must remain writable because it was skipped by ForEachNonInlineSMCProtectSpan.
  volatile auto* InlinePageByte = reinterpret_cast<volatile uint8_t*>(Base + HostPage);
  *InlinePageByte = 0x5A;
  CHECK(*InlinePageByte == 0x5A);

  CHECK(::mprotect(Mapping, TotalSize, PROT_READ | PROT_WRITE) == 0);
  CHECK(::munmap(Mapping, TotalSize) == 0);
}
#endif
