// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"
#include "Utils/crc32.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <atomic>
#include <cerrno>
#include <latch>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace {
class OvercommitHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {};
  }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  void UnmarkOvercommitRange(uint64_t Start, uint64_t Length) override {
    // Stands in for a lookup cache created on another thread right now. If it can get this range,
    // it marks the range as its own and this unmark then removes that mark, so its lazily committed
    // pages fault without being committed.
    auto Ptr = mmap(reinterpret_cast<void*>(Start), Length, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (Ptr == MAP_FAILED) {
      ReservedAtUnmark = errno == EEXIST;
    } else {
      munmap(Ptr, Length);
    }
  }

  bool ReservedAtUnmark {};
};
} // namespace

TEST_CASE("LookupCache - overcommit range is unmarked before it is released") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  delete new FEXCore::LookupCache(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));

  CHECK(Handler.ReservedAtUnmark);
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("GuestToHostMap - AddBlockLink under shared read lock coexists with concurrent readers and delinks cleanly") {
  FEXCore::GuestToHostMap Map;
  std::array<uint64_t, 1> Pages {0x1000};
  {
    auto WLk = Map.AcquireWriteLock();
    for (uint64_t i = 0; i < 64; ++i) {
      Map.AddBlockMapping(0x1000 + i * 16, Pages, reinterpret_cast<void*>(0x20000 + i * 16), WLk);
    }
  }

  static std::atomic<uint64_t> DelinkCount {0};
  DelinkCount.store(0, std::memory_order_relaxed);
  std::atomic<bool> Stop {false};
  std::atomic<uint64_t> ReadHits {0};
  // The linkers wait for the readers. They are quick, and could else be done before a reader has even started.
  std::latch ReadersRunning {2};

  // Concurrent L3 lookup readers
  std::vector<std::thread> Threads;
  for (int r = 0; r < 2; ++r) {
    Threads.emplace_back([&]() {
      ReadersRunning.count_down();
      do {
        auto RLk = Map.AcquireReadLock();
        for (uint64_t i = 0; i < 64; ++i) {
          const auto* Entry = Map.FindBlock(0x1000 + i * 16, RLk);
          if (Entry && Entry->HostCode == 0x20000 + i * 16) {
            ReadHits.fetch_add(1, std::memory_order_relaxed);
          }
        }
      } while (!Stop.load(std::memory_order_relaxed));
    });
  }

  // Concurrent linkers taking ONLY AcquireReadLock() + BlockLinksLock
  for (int l = 0; l < 2; ++l) {
    Threads.emplace_back([&, l]() {
      ReadersRunning.wait();
      for (uint64_t i = 0; i < 64; ++i) {
        auto RLk = Map.AcquireReadLock();
        auto* LinkPtr = reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(0x40000 + (static_cast<uint64_t>(l) << 12) + i * 16);
        Map.AddBlockLink(
          0x1000 + i * 16, LinkPtr,
          [](FEXCore::Context::ExitFunctionLinkData*, bool) -> void* {
            DelinkCount.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
          },
          RLk);
      }
    });
  }

  // Wait for linkers to finish
  Threads[2].join();
  Threads[3].join();
  Stop.store(true, std::memory_order_relaxed);
  Threads[0].join();
  Threads[1].join();

  CHECK(ReadHits.load() > 0);

  // Erase first half, Retire second half: every recorded link (64 * 2 = 128) must be delinked once.
  {
    auto WLk = Map.AcquireWriteLock();
    for (uint64_t i = 0; i < 32; ++i) {
      CHECK(Map.Erase(0x1000 + i * 16, WLk));
    }
    CHECK(DelinkCount.load() == 64);
    // Retire hands the links back for the caller to sever
    for (auto [Record, Delinker] : Map.Retire(WLk, false)) {
      Delinker(Record, false);
    }
  }
  CHECK(DelinkCount.load() == 128);
}

TEST_CASE("LookupCache - 2-way L1 retains colliding pair and invalidates matching ways cleanly") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap Map;
  auto Cache = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  Cache->Shared = &Map;

  const uint64_t SetMask = Cache->GetScaledL1PointerMask() >> FEXCore::ilog2(sizeof(FEXCore::LookupCache::L1Set));
  const uint64_t CollisionStride = (SetMask + 1) << FEXCore::LookupCache::L1_HASH_SHIFT;
  constexpr uint64_t GuestA = 0x0020'0000ULL;
  const uint64_t GuestB = GuestA + CollisionStride;
  REQUIRE((FEXCore::LookupCache::HashL1Index(GuestA) & SetMask) == (FEXCore::LookupCache::HashL1Index(GuestB) & SetMask));

  const std::array<uint64_t, 1> PageA {GuestA & ~0xFFFULL};
  const std::array<uint64_t, 1> PageB {GuestB & ~0xFFFULL};
  auto* Set = &reinterpret_cast<FEXCore::LookupCache::L1Set*>(Cache->GetL1Pointer())[FEXCore::LookupCache::HashL1Index(GuestA) & SetMask];

  {
    auto WLk = Cache->AcquireWriteLock();
    Cache->AddBlockMapping(GuestA, PageA, reinterpret_cast<void*>(0x1111'0000ULL), WLk);
    CHECK(Set->Ways[0].GuestCode == GuestA);
    CHECK(Set->Ways[0].HostCode == 0x1111'0000ULL);
    CHECK(Set->Ways[1].GuestCode == 0);

    // Colliding insert demotes GuestA to Way 1 and places GuestB in Way 0.
    Cache->AddBlockMapping(GuestB, PageB, reinterpret_cast<void*>(0x2222'0000ULL), WLk);
    CHECK(Set->Ways[0].GuestCode == GuestB);
    CHECK(Set->Ways[0].HostCode == 0x2222'0000ULL);
    CHECK(Set->Ways[1].GuestCode == GuestA);
    CHECK(Set->Ways[1].HostCode == 0x1111'0000ULL);

    // InvalidateCache clears Way 1 (GuestA) while leaving Way 0 (GuestB) intact.
    Cache->InvalidateCache(GuestA, WLk);
    CHECK(Set->Ways[0].GuestCode == GuestB);
    CHECK(Set->Ways[1].GuestCode == 0);
  }

  Cache.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

namespace {
bool L1Contains(const FEXCore::LookupCache& Cache, uint64_t GuestAddr, uint64_t ExpectedHost = 0) {
  const uint64_t SetMask = Cache.GetScaledL1PointerMask() >> FEXCore::ilog2(sizeof(FEXCore::LookupCache::L1Set));
  const auto& Set = reinterpret_cast<const FEXCore::LookupCache::L1Set*>(Cache.GetL1Pointer())[FEXCore::LookupCache::HashL1Index(GuestAddr) & SetMask];
  for (const auto& Way : Set.Ways) {
    if (Way.GuestCode == GuestAddr && (ExpectedHost == 0 || Way.HostCode == ExpectedHost)) {
      return true;
    }
  }
  return false;
}
} // namespace

TEST_CASE("LookupCache - InvalidateCacheRange and InvalidateAllCachedCode do not acquire Shared->Lock") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap Map;
  auto Cache = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  Cache->Shared = &Map;

  // Hold Map.Lock exclusively across InvalidateCacheRange and InvalidateAllCachedCode.
  // Either call acquiring Shared->AcquireWriteLock() would immediately self-deadlock.
  {
    auto WLk = Map.AcquireWriteLock();

    CHECK_FALSE(Cache->InvalidateCacheRange(0x10000, 0x1000));
    CHECK_FALSE(Cache->InvalidateCacheRange(0x10000, 0));

    constexpr uint64_t Base = 0x0100'0000ULL;
    const auto AddrOf = [&](uint64_t p) { return Base + (p << 12) + ((p & 0x7FU) << 4); };
    for (uint64_t p = 0; p < 96; ++p) {
      const uint64_t Page = Base + (p << 12);
      const uint64_t Addr = AddrOf(p);
      const std::array<uint64_t, 1> Pages {Page};
      Cache->AddBlockMapping(Addr, Pages, reinterpret_cast<void*>(0x2000'0000ULL + (p << 8)), WLk);
    }

    // Single-page miss on an unrelated page
    CHECK_FALSE(Cache->InvalidateCacheRange(Base + (200ULL << 12), 0x1000));

    // Single-page hit clears only that page
    CHECK(Cache->InvalidateCacheRange(Base + (10ULL << 12), 0x1000));
    CHECK_FALSE(L1Contains(*Cache, AddrOf(10)));
    CHECK(L1Contains(*Cache, AddrOf(11)));
    CHECK_FALSE(Cache->InvalidateCacheRange(Base + (10ULL << 12), 0x1000));

    // Small multi-page invalidation (<= 16 pages)
    CHECK(Cache->InvalidateCacheRange(Base + (20ULL << 12), 8 * 0x1000));
    for (uint64_t p = 20; p < 28; ++p) {
      CHECK_FALSE(L1Contains(*Cache, AddrOf(p)));
    }
    CHECK(L1Contains(*Cache, AddrOf(19)));
    CHECK(L1Contains(*Cache, AddrOf(28)));

    // Large multi-page invalidation (> 16 pages) plus >64 total erases to exercise Bloom rebuild
    CHECK(Cache->InvalidateCacheRange(Base + (30ULL << 12), 60 * 0x1000));
    for (uint64_t p = 30; p < 90; ++p) {
      CHECK_FALSE(L1Contains(*Cache, AddrOf(p)));
    }
    // Surviving pages before and after must still be found and invalidated without false negatives
    CHECK(L1Contains(*Cache, AddrOf(90)));
    CHECK(Cache->InvalidateCacheRange(Base + (90ULL << 12), 0x1000));
    CHECK_FALSE(L1Contains(*Cache, AddrOf(90)));

    // Re-insert a previously erased page and verify Bloom tracks it cleanly
    const uint64_t ReinsertPage = Base + (10ULL << 12);
    const std::array<uint64_t, 1> ReinsertPages {ReinsertPage};
    Cache->AddBlockMapping(ReinsertPage + 0x20, ReinsertPages, reinterpret_cast<void*>(0x3000'0000ULL), WLk);
    CHECK(L1Contains(*Cache, ReinsertPage + 0x20));
    CHECK(Cache->InvalidateCacheRange(ReinsertPage, 0x1000));
    CHECK_FALSE(L1Contains(*Cache, ReinsertPage + 0x20));

    // Overflow-safe length near UINT64_MAX must not wrap
    CHECK_FALSE(Cache->InvalidateCacheRange(std::numeric_limits<uint64_t>::max() - 0x400, 0x2000));

    // InvalidateAllCachedCode drops remaining L1 entries without acquiring Shared->Lock
    REQUIRE(L1Contains(*Cache, AddrOf(95)));
    Cache->InvalidateAllCachedCode();
    CHECK_FALSE(L1Contains(*Cache, AddrOf(95)));

    // Full-range invalidation clears listed pages cleanly
    CHECK(Cache->InvalidateCacheRange(0, ~0ULL));
    CHECK_FALSE(Cache->InvalidateCacheRange(0, ~0ULL));
  }

  Cache.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("LookupCache - MoveToGuestToHostMap cross-page expansion updates Bloom without invalidating iteration") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap OldMap;
  FEXCore::GuestToHostMap NewMap;
  auto Cache = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  Cache->Shared = &OldMap;

  constexpr uint64_t Base = 0x0200'0000ULL;
  const auto AddrOf = [&](uint64_t i) { return Base + (i << 12) + 0x800 + ((i & 0x3FU) << 4); };
  // Seed 64 pages in OldMap, then carry them into NewMap with each block expanded to a new second page
  // (forcing robin_map growth/rehash if cross-page insertion happened mid-iteration).
  {
    auto Snap = fextl::make_unique<FEXCore::GuestToHostMap::CarriedSnapshot>();
    auto OldWLk = OldMap.AcquireWriteLock();
    auto NewWLk = NewMap.AcquireWriteLock();
    for (uint64_t i = 0; i < 64; ++i) {
      const uint64_t PageA = Base + (i << 12);
      const uint64_t PageB = Base + ((i + 1000) << 12);
      const uint64_t Addr = AddrOf(i);
      const std::array<uint64_t, 1> OldPages {PageA};
      Cache->AddBlockMapping(Addr, OldPages, reinterpret_cast<void*>(0x4000'0000ULL + (i << 8)), OldWLk);
      FEXCore::GuestToHostMap::ReusableBlock Block {
        0x4000'0000ULL + (i << 8),
        64,
        {{Addr, 0x4000'0000ULL + (i << 8)}},
        {PageA, PageB},
      };
      NewMap.AddCarriedBlock(Block, 0x5000'0000ULL + (i << 8), NewWLk, Snap.get());
    }
    NewMap.PublishCarriedSnapshot(std::move(Snap), NewWLk);
  }

  // CarriedSnapshot path
  Cache->MoveToGuestToHostMap(NewMap);
  for (uint64_t i = 0; i < 64; ++i) {
    CHECK(L1Contains(*Cache, AddrOf(i), 0x5000'0000ULL + (i << 8)));
  }

  // Invalidating any expanded second page must find and drop the cross-page block
  CHECK(Cache->InvalidateCacheRange(Base + (1032ULL << 12), 0x1000));
  CHECK_FALSE(L1Contains(*Cache, AddrOf(32)));

  // Fallback path (no CarriedSnapshot)
  FEXCore::GuestToHostMap ThirdMap;
  {
    auto ThirdWLk = ThirdMap.AcquireWriteLock();
    for (uint64_t i = 0; i < 64; ++i) {
      if (i == 32) {
        continue;
      }
      const uint64_t PageA = Base + (i << 12);
      const uint64_t PageC = Base + ((i + 2000) << 12);
      const uint64_t Addr = AddrOf(i);
      const std::array<uint64_t, 2> ThirdPages {PageA, PageC};
      ThirdMap.AddBlockMapping(Addr, ThirdPages, reinterpret_cast<void*>(0x6000'0000ULL + (i << 8)), ThirdWLk);
      std::array<uint64_t, 1> Entries {Addr};
      ThirdMap.AddBlockExecutableRange(Entries, PageA, 0x1000, ThirdWLk);
      ThirdMap.AddBlockExecutableRange(Entries, PageC, 0x1000, ThirdWLk);
    }
  }
  Cache->MoveToGuestToHostMap(ThirdMap);
  CHECK(L1Contains(*Cache, AddrOf(10), 0x6000'0000ULL + (10ULL << 8)));
  CHECK(Cache->InvalidateCacheRange(Base + (2010ULL << 12), 0x1000));
  CHECK_FALSE(L1Contains(*Cache, AddrOf(10)));

  Cache.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("LookupCache - concurrent multi-thread invalidation under CodeInvalidationMutex") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  constexpr size_t NumWorkers = 16;
  constexpr uint64_t Base = 0x0400'0000ULL;
  constexpr uint64_t HotPage = Base + (3ULL << 12);

  FEXCore::GuestToHostMap Map;
  FEXCore::Utils::WritePriorityMutex::Mutex CodeInvalidationMutex;
  std::vector<std::unique_ptr<FEXCore::LookupCache>> Caches;
  Caches.reserve(NumWorkers);
  for (size_t i = 0; i < NumWorkers; ++i) {
    auto Cache = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
    Cache->Shared = &Map;
    Caches.push_back(std::move(Cache));
  }

  std::atomic<bool> Stop {false};
  std::atomic<uint64_t> Invalidations {0};
  std::latch WorkersReady {static_cast<ptrdiff_t>(NumWorkers)};
  std::vector<std::thread> Workers;
  Workers.reserve(NumWorkers);

  for (size_t w = 0; w < NumWorkers; ++w) {
    Workers.emplace_back([&, w]() {
      auto& Cache = *Caches[w];
      WorkersReady.count_down();
      uint64_t Iter = 0;
      while (!Stop.load(std::memory_order_relaxed)) {
        std::shared_lock CodeLk(CodeInvalidationMutex);
        const uint64_t Page = (w < 2) ? HotPage : (Base + ((16 + w * 4 + (Iter & 3)) << 12));
        const uint64_t Addr = Page + ((Iter & 7) << 4);
        const std::array<uint64_t, 1> Pages {Page};
        {
          auto WLk = Map.AcquireWriteLock();
          std::array<uint64_t, 1> Entries {Addr};
          Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
          Map.AddBlockMapping(Addr, Pages, reinterpret_cast<void*>(0x7000'0000ULL + (w << 12) + ((Iter & 7) << 4)), WLk);
        }
        Cache.CacheBlockMappingNoLock(Addr, Pages, 0x7000'0000ULL + (w << 12) + ((Iter & 7) << 4), true);
        ++Iter;
      }
    });
  }

  WorkersReady.wait();
  for (uint64_t Round = 0; Round < 200; ++Round) {
    std::lock_guard CodeLk(CodeInvalidationMutex);
    if (Map.InvalidateRange(HotPage, 0x1000)) {
      for (auto& Cache : Caches) {
        Cache->InvalidateCacheRange(HotPage, 0x1000);
      }
      for (size_t w = 0; w < 2; ++w) {
        for (uint64_t k = 0; k < 8; ++k) {
          CHECK_FALSE(L1Contains(*Caches[w], HotPage + (k << 4)));
        }
      }
      Invalidations.fetch_add(1, std::memory_order_relaxed);
    }
  }

  Stop.store(true, std::memory_order_relaxed);
  for (auto& Worker : Workers) {
    Worker.join();
  }
  CHECK(Invalidations.load() > 0);

  Caches.clear();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("LookupCache - single-block invalidation preserves sibling blocks on the same page") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap Map;
  auto CacheA = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  auto CacheB = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  CacheA->Shared = &Map;
  CacheB->Shared = &Map;

  constexpr uint64_t Page1 = 0x0500'0000ULL;
  constexpr uint64_t Page2 = 0x0500'1000ULL;

  // Multi-entry unit U1 spanning Page1 + Page2 with 3 entries, plus sibling unit S1 on Page1
  // and counted unit C1 on Page1.
  constexpr uint64_t U1E0 = Page1 + 0x10;
  constexpr uint64_t U1E1 = Page1 + 0x30;
  constexpr uint64_t U1E2 = Page2 + 0x50;
  constexpr uint64_t U1Begin = 0x7100'0000ULL;

  constexpr uint64_t Sibling1 = Page1 + 0x120;
  constexpr uint64_t Sibling2 = Page1 + 0x240;
  constexpr uint64_t SibBegin = 0x7200'0000ULL;

  constexpr uint64_t CountedRIP = Page1 + 0x360;

  FEXCore::Context::ExitFunctionLinkData LinkDataU1 {.GuestRIP = 0};
  FEXCore::Context::ExitFunctionLinkData LinkDataSib {.GuestRIP = 0};
  const auto CountDelinker = +[](FEXCore::Context::ExitFunctionLinkData* Data, bool) -> void* {
    ++Data->GuestRIP;
    return nullptr;
  };

  {
    auto Snap = fextl::make_unique<FEXCore::GuestToHostMap::CarriedSnapshot>();
    auto WLk = Map.AcquireWriteLock();

    const std::array<uint64_t, 2> U1Pages {Page1, Page2};
    const std::array<uint64_t, 3> U1Entries {U1E0, U1E1, U1E2};
    Map.AddBlockExecutableRange(U1Entries, Page1, 0x1000, WLk);
    Map.AddBlockExecutableRange(U1Entries, Page2, 0x1000, WLk);
    Map.AddBlockMapping(U1E0, U1Pages, reinterpret_cast<void*>(U1Begin), WLk, U1Begin);
    Map.AddBlockMapping(U1E1, U1Pages, reinterpret_cast<void*>(U1Begin + 0x20), WLk, U1Begin);
    Map.AddBlockMapping(U1E2, U1Pages, reinterpret_cast<void*>(U1Begin + 0x40), WLk, U1Begin);
    Map.AddBlockRecord(U1Begin, 0x80, U1Entries, WLk);
    Map.FunctionStarts.emplace(U1E1, U1E0);
    Map.AddBlockLink(U1E1, &LinkDataU1, CountDelinker, WLk);

    const std::array<uint64_t, 1> SibPages {Page1};
    const std::array<uint64_t, 2> SibEntries {Sibling1, Sibling2};
    FEXCore::GuestToHostMap::ReusableBlock SibBlock {
      SibBegin,
      0x60,
      {{Sibling1, SibBegin}, {Sibling2, SibBegin + 0x20}},
      {Page1},
    };
    Map.AddCarriedBlock(SibBlock, SibBegin, WLk, Snap.get());
    Map.AddBlockLink(Sibling1, &LinkDataSib, CountDelinker, WLk);

    const std::array<uint64_t, 1> CountedEntries {CountedRIP};
    Map.AddBlockExecutableRange(CountedEntries, Page1, 0x1000, WLk);
    Map.AddBlockMapping(CountedRIP, SibPages, reinterpret_cast<void*>(0x7300'0000ULL), WLk, 0, true);

    Map.PublishCarriedSnapshot(std::move(Snap), WLk);

    // Cache all entries on CacheA, and only siblings on CacheB.
    for (uint64_t E : U1Entries) {
      CacheA->CacheBlockMappingNoLock(E, U1Pages, U1Begin + (E & 0xFF), true);
    }
    for (uint64_t E : SibEntries) {
      CacheA->CacheBlockMappingNoLock(E, SibPages, SibBegin + (E & 0xFF), true);
      CacheB->CacheBlockMappingNoLock(E, SibPages, SibBegin + (E & 0xFF), true);
    }
    CacheA->CacheBlockMappingNoLock(CountedRIP, SibPages, 0x7300'0000ULL, true);
  }

  // Drop only U1 (multi-entry unit) -> all 3 U1 entries drop & links sever; siblings & counted stay intact.
  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  CHECK(Map.InvalidateBlock(U1E0, U1E2, DroppedEntries, DroppedPages, U1Begin));
  CHECK(LinkDataU1.GuestRIP == 1);
  CHECK(LinkDataSib.GuestRIP == 0);
  CHECK(CacheA->InvalidateCacheEntries(DroppedEntries, DroppedPages));
  CHECK_FALSE(CacheB->InvalidateCacheEntries(DroppedEntries, DroppedPages));

  {
    auto RLk = Map.AcquireReadLock();
    CHECK(Map.FindBlock(U1E0, RLk) == nullptr);
    CHECK(Map.FindBlock(U1E1, RLk) == nullptr);
    CHECK(Map.FindBlock(U1E2, RLk) == nullptr);
    CHECK(Map.FindBlock(Sibling1, RLk) != nullptr);
    CHECK(Map.FindBlock(Sibling2, RLk) != nullptr);
    CHECK(Map.FindBlock(CountedRIP, RLk) != nullptr);
    CHECK(Map.HasCodePage(Page1, RLk));
    CHECK_FALSE(Map.HasCodePage(Page2, RLk));
    CHECK(Map.FunctionStartOf(U1E1) == U1E1);
  }

  CHECK_FALSE(L1Contains(*CacheA, U1E0));
  CHECK_FALSE(L1Contains(*CacheA, U1E1));
  CHECK_FALSE(L1Contains(*CacheA, U1E2));
  CHECK(L1Contains(*CacheA, Sibling1));
  CHECK(L1Contains(*CacheA, Sibling2));
  CHECK(L1Contains(*CacheA, CountedRIP));
  CHECK(L1Contains(*CacheB, Sibling1));
  CHECK(L1Contains(*CacheB, Sibling2));

  // Drop Counted unit (BlockBegin == 0) -> only CountedRIP drops, siblings remain intact.
  DroppedEntries.clear();
  DroppedPages.clear();
  CHECK(Map.InvalidateBlock(CountedRIP, CountedRIP, DroppedEntries, DroppedPages));
  CHECK(CacheA->InvalidateCacheEntries(DroppedEntries, DroppedPages));
  CHECK_FALSE(L1Contains(*CacheA, CountedRIP));
  CHECK(L1Contains(*CacheA, Sibling1));
  CHECK(L1Contains(*CacheA, Sibling2));

  // Retire with KeepForReuse = true and verify single-block invalidation on Reuse tables
  // drops only the targeted reusable unit while preserving sibling reusable units on the same page.
  {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> ExtraEntries {Page1 + 0x480};
    const std::array<uint64_t, 1> ExtraPages {Page1};
    Map.AddBlockExecutableRange(ExtraEntries, Page1, 0x1000, WLk);
    Map.AddBlockMapping(Page1 + 0x480, ExtraPages, reinterpret_cast<void*>(0x7400'0000ULL), WLk, 0x7400'0000ULL);
    Map.AddBlockRecord(0x7400'0000ULL, 0x40, ExtraEntries, WLk);
    (void)Map.Retire(WLk, true);
    Map.LinksSevered(WLk);
  }

  DroppedEntries.clear();
  DroppedPages.clear();
  CHECK(Map.InvalidateBlock(Page1 + 0x480, Page1 + 0x480, DroppedEntries, DroppedPages));
  {
    auto WLk = Map.AcquireWriteLock();
    CHECK_FALSE(Map.TakeReusableBlock(Page1 + 0x480, WLk).has_value());
    auto TakenSib = Map.TakeReusableBlock(Sibling1, WLk);
    REQUIRE(TakenSib.has_value());
    CHECK(TakenSib->Entries.size() == 2);
  }

  // ForceDropL1L2 clears an entry from L1/L2 even when its page is no longer in CachedCodePages.
  CHECK(CacheB->InvalidateCacheEntries(std::array<uint64_t, 1> {Sibling1}, std::array<uint64_t, 1> {Page1 >> 12}, false));
  CHECK_FALSE(L1Contains(*CacheB, Sibling1));
  CHECK(L1Contains(*CacheB, Sibling2));
  CacheB->InvalidateCacheEntries(std::array<uint64_t, 1> {Sibling2}, std::array<uint64_t, 1> {Page2 >> 12}, true);
  CHECK_FALSE(L1Contains(*CacheB, Sibling2));

  CacheA.reset();
  CacheB.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("LookupCache - stale HostBlockBegin does not invalidate a newer replacement block") {
  FEXCore::GuestToHostMap Map;
  constexpr uint64_t Page = 0x0600'0000ULL;
  constexpr uint64_t EntryRIP = Page + 0x40;
  constexpr uint64_t OldBegin = 0x8100'0000ULL;
  constexpr uint64_t NewBegin = 0x8200'0000ULL;

  FEXCore::Context::ExitFunctionLinkData LinkNew {.GuestRIP = 0};
  const auto CountDelinker = +[](FEXCore::Context::ExitFunctionLinkData* Data, bool) -> void* {
    ++Data->GuestRIP;
    return nullptr;
  };

  {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> Entries {EntryRIP};
    const std::array<uint64_t, 1> Pages {Page};
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
    Map.AddBlockMapping(EntryRIP, Pages, reinterpret_cast<void*>(NewBegin), WLk, NewBegin);
    Map.AddBlockRecord(NewBegin, 0x40, Entries, WLk);
    Map.AddBlockLink(EntryRIP, &LinkNew, CountDelinker, WLk);
  }

  // A stale thread failing on OldBegin must NOT destroy NewBegin or sever NewBegin's links.
  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  CHECK_FALSE(Map.InvalidateBlock(EntryRIP, EntryRIP, DroppedEntries, DroppedPages, OldBegin));
  CHECK(DroppedEntries.empty());
  CHECK(LinkNew.GuestRIP == 0);
  {
    auto RLk = Map.AcquireReadLock();
    const auto* Active = Map.FindBlock(EntryRIP, RLk);
    REQUIRE(Active != nullptr);
    CHECK(Active->BlockBegin == NewBegin);
    CHECK(Active->HostCode == NewBegin);
  }

  // Invalidating with the matching NewBegin succeeds and severs its links.
  CHECK(Map.InvalidateBlock(EntryRIP, EntryRIP, DroppedEntries, DroppedPages, NewBegin));
  CHECK(LinkNew.GuestRIP == 1);
  {
    auto RLk = Map.AcquireReadLock();
    CHECK(Map.FindBlock(EntryRIP, RLk) == nullptr);
  }
}

TEST_CASE("LookupCache - SMCVariant parks on InvalidateBlock, reactivates on matching bytes, and purges on InvalidateRange") {
  void* GuestMem = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(GuestMem != MAP_FAILED);

  auto* Code = static_cast<uint8_t*>(GuestMem);
  const uint64_t Page = reinterpret_cast<uint64_t>(GuestMem);
  const uint64_t EntryRIP = Page + 0x20;
  constexpr uint64_t HostA = 0x9100'0000ULL;
  constexpr uint64_t HostB = 0x9200'0000ULL;

  const std::array<uint8_t, 4> BytesA {0xB8, 0x01, 0x00, 0x00};
  const std::array<uint8_t, 4> BytesB {0xB8, 0x02, 0x00, 0x00};
  const uint32_t CrcA = FEXCore::Utils::crc32(BytesA.data(), BytesA.size());
  const uint32_t CrcB = FEXCore::Utils::crc32(BytesB.data(), BytesB.size());

  FEXCore::GuestToHostMap Map;
  const std::array<uint64_t, 1> Entries {EntryRIP};
  const std::array<uint64_t, 1> Pages {Page};

  // Register Variant A and invalidate it via InvalidateBlock -> parks HostA in SMCVariants.
  std::memcpy(Code + 0x20, BytesA.data(), BytesA.size());
  {
    auto WLk = Map.AcquireWriteLock();
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
    Map.AddBlockMapping(EntryRIP, Pages, reinterpret_cast<void*>(HostA), WLk, HostA);
    Map.AddBlockRecord(HostA, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New, EntryRIP, {{0, 4, CrcA}});
  }

  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  CHECK(Map.InvalidateBlock(EntryRIP, EntryRIP, DroppedEntries, DroppedPages, HostA));
  CHECK(Map.SMCVariants.contains(EntryRIP));
  CHECK(Map.TotalSMCVariants == 1);

  // Register Variant B as active.
  std::memcpy(Code + 0x20, BytesB.data(), BytesB.size());
  {
    auto WLk = Map.AcquireWriteLock();
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
    Map.AddBlockMapping(EntryRIP, Pages, reinterpret_cast<void*>(HostB), WLk, HostB);
    Map.AddBlockRecord(HostB, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New, EntryRIP, {{0, 4, CrcB}});
  }

  // Flip guest bytes back to BytesA -> TryActivateSMCVariantLocked restores HostA and parks HostB!
  std::memcpy(Code + 0x20, BytesA.data(), BytesA.size());
  fextl::vector<std::pair<uint64_t, uint64_t>> OutEntries;
  fextl::vector<uint64_t> OutPages;
  {
    auto WLk = Map.AcquireWriteLock();
    CHECK(Map.TryActivateSMCVariantLocked(EntryRIP, EntryRIP, HostB, true, WLk, OutEntries, OutPages));
    REQUIRE(OutEntries.size() == 1);
    CHECK(OutEntries[0].first == EntryRIP);
    CHECK(OutEntries[0].second == HostA);
    const auto ActiveIt = Map.BlockList.find(EntryRIP);
    REQUIRE(ActiveIt != Map.BlockList.end());
    CHECK(ActiveIt->second.BlockBegin == HostA);
  }
  // HostB is now parked in SMCVariants.
  CHECK(Map.SMCVariants.contains(EntryRIP));
  CHECK(Map.TotalSMCVariants == 1);

  // InvalidateRange purges BOTH active blocks and parked SMCVariants + mutation tracking for Page.
  CHECK(Map.InvalidateRange(Page, 0x1000));
  CHECK(Map.SMCVariants.empty());
  CHECK(Map.SMCVariantCodePages.empty());
  CHECK(Map.TotalSMCVariants == 0);
  CHECK_FALSE(Map.IsHotMutatedSMCRIP(EntryRIP));

  munmap(GuestMem, 4096);
}

TEST_CASE("LookupCache - WaitForCarryDone wakes promptly on ClearCarryPending") {
  FEXCore::GuestToHostMap Map;
  Map.CarryPending.store(1, std::memory_order_release);

  std::atomic<bool> Woke {false};
  std::latch Started {1};
  std::thread Waiter([&]() {
    Started.count_down();
    Map.WaitForCarryDone(2000);
    Woke.store(true, std::memory_order_release);
  });

  Started.wait();
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK_FALSE(Woke.load(std::memory_order_acquire));
  Map.ClearCarryPending();
  Waiter.join();
  CHECK(Woke.load(std::memory_order_acquire));
  CHECK(Map.CarryPending.load(std::memory_order_acquire) == 0);
}

TEST_CASE("GuestToHostMap - multi-page InvalidateBlock records other pages in RetiredCodePages") {
  FEXCore::GuestToHostMap Map;

  constexpr uint64_t Page1 = 0x5000'0000ULL;
  constexpr uint64_t Page2 = 0x5000'1000ULL;
  constexpr uint64_t Page3 = 0x5000'2000ULL;
  constexpr uint64_t Page4 = 0x5000'3000ULL;
  constexpr uint64_t Page5 = 0x5000'4000ULL;

  {
    auto WLk = Map.AcquireWriteLock();
    // Multi-page unit U1 spanning Page1 + Page2.
    const std::array<uint64_t, 2> U1Entries {Page1 + 0x100, Page2 + 0x010};
    const std::array<uint64_t, 2> U1Pages {Page1, Page2};
    Map.AddBlockExecutableRange(U1Entries, Page1, 0x1000, WLk);
    Map.AddBlockExecutableRange(U1Entries, Page2, 0x1000, WLk);
    Map.AddBlockMapping(U1Entries[0], U1Pages, reinterpret_cast<void*>(0x8000'0000ULL), WLk, 0x8000'0000ULL);
    Map.AddBlockMapping(U1Entries[1], U1Pages, reinterpret_cast<void*>(0x8000'0020ULL), WLk, 0x8000'0000ULL);
    Map.AddBlockRecord(0x8000'0000ULL, 0x40, U1Entries, WLk);

    // Single-page unit S1 on Page3 only.
    const std::array<uint64_t, 1> S1Entries {Page3 + 0x100};
    const std::array<uint64_t, 1> S1Pages {Page3};
    Map.AddBlockExecutableRange(S1Entries, Page3, 0x1000, WLk);
    Map.AddBlockMapping(S1Entries[0], S1Pages, reinterpret_cast<void*>(0x8100'0000ULL), WLk, 0x8100'0000ULL);
    Map.AddBlockRecord(0x8100'0000ULL, 0x20, S1Entries, WLk);

    // Multi-page unit U2 spanning Page4 + Page5, plus another live block on Page5 before Retire().
    const std::array<uint64_t, 2> U2Entries {Page4 + 0x100, Page5 + 0x010};
    const std::array<uint64_t, 2> U2Pages {Page4, Page5};
    Map.AddBlockExecutableRange(U2Entries, Page4, 0x1000, WLk);
    Map.AddBlockExecutableRange(U2Entries, Page5, 0x1000, WLk);
    Map.AddBlockMapping(U2Entries[0], U2Pages, reinterpret_cast<void*>(0x8200'0000ULL), WLk, 0x8200'0000ULL);
    Map.AddBlockMapping(U2Entries[1], U2Pages, reinterpret_cast<void*>(0x8200'0020ULL), WLk, 0x8200'0000ULL);
    Map.AddBlockRecord(0x8200'0000ULL, 0x40, U2Entries, WLk);

    const std::array<uint64_t, 1> Live5Entries {Page5 + 0x200};
    const std::array<uint64_t, 1> Live5Pages {Page5};
    Map.AddBlockExecutableRange(Live5Entries, Page5, 0x1000, WLk);
    Map.AddBlockMapping(Live5Entries[0], Live5Pages, reinterpret_cast<void*>(0x8300'0000ULL), WLk, 0x8300'0000ULL);
    Map.AddBlockRecord(0x8300'0000ULL, 0x20, Live5Entries, WLk);
  }

  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;

  // Failing check on Page1 drops U1 and records all pages of the multi-page unit (Page1 and Page2) in RetiredCodePages.
  CHECK(Map.InvalidateBlock(Page1 + 0x100, Page1 + 0x100, DroppedEntries, DroppedPages, 0x8000'0000ULL));
  {
    auto RLk = Map.AcquireReadLock();
    CHECK_FALSE(Map.HasCodePage(Page1, RLk));
    CHECK_FALSE(Map.HasCodePage(Page2, RLk));
  }
  CHECK(Map.InvalidateRange(Page1, 0x1000));
  CHECK_FALSE(Map.InvalidateRange(Page1, 0x1000));
  CHECK(Map.InvalidateRange(Page2, 0x1000));
  CHECK_FALSE(Map.InvalidateRange(Page2, 0x1000));

  // Single-page unit S1 on Page3 does NOT add Page3 to RetiredCodePages.
  DroppedEntries.clear();
  DroppedPages.clear();
  CHECK(Map.InvalidateBlock(Page3 + 0x100, Page3 + 0x100, DroppedEntries, DroppedPages, 0x8100'0000ULL));
  CHECK_FALSE(Map.InvalidateRange(Page3, 0x1000));

  // Drop U2 (records Page5), then Retire() while Page5 is still in CodePages: RetiredCodePages stays sorted and deduplicated.
  DroppedEntries.clear();
  DroppedPages.clear();
  CHECK(Map.InvalidateBlock(Page4 + 0x100, Page4 + 0x100, DroppedEntries, DroppedPages, 0x8200'0000ULL));
  {
    auto WLk = Map.AcquireWriteLock();
    (void)Map.Retire(WLk, false);
  }
  CHECK(Map.InvalidateRange(Page5, 0x1000));
  CHECK_FALSE(Map.InvalidateRange(Page5, 0x1000));
}

TEST_CASE("LookupCache - SMC Bloom filters, deferred ICache flushes, and diff-only CodePages activation") {
  FEXCore::GuestToHostMap Map;
  constexpr uint64_t Page = 0x5100'0000ULL;
  constexpr uint64_t EntryRIP = Page + 0x40;
  constexpr uint64_t SiblingRIP = Page + 0x200;
  constexpr uint64_t HostA = 0x9100'0000ULL;
  constexpr uint64_t HostB = 0x9200'0000ULL;
  constexpr uint64_t HostSib = 0x9300'0000ULL;

  // Empty map: both lock-free Bloom pre-filters immediately reject without taking Map.Lock.
  CHECK_FALSE(Map.MayHaveSMCVariant(EntryRIP));
  CHECK_FALSE(Map.MayBeHotMutatedSMCRIP(EntryRIP));

  FEXCore::Context::ExitFunctionLinkData LinkB {.GuestRIP = 0};
  uint64_t FlushedNowCount = 0;
  static uint64_t* GFlushedNowCount = nullptr;
  GFlushedNowCount = &FlushedNowCount;
  const auto RecordDelinker = +[](FEXCore::Context::ExitFunctionLinkData* Data, bool FlushNow) -> void* {
    ++Data->GuestRIP;
    if (FlushNow) {
      ++(*GFlushedNowCount);
    }
    return reinterpret_cast<void*>(0xDEAD'BEE0ULL);
  };

  {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {Page};
    const std::array<uint64_t, 1> SibEntries {SiblingRIP};
    Map.AddBlockExecutableRange(SibEntries, Page, 0x1000, WLk);
    Map.AddBlockMapping(SiblingRIP, Pages, reinterpret_cast<void*>(HostSib), WLk, HostSib);
    Map.AddBlockRecord(HostSib, 0x20, SibEntries, WLk);

    const std::array<uint64_t, 1> Entries {EntryRIP};
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
    Map.AddBlockMapping(EntryRIP, Pages, reinterpret_cast<void*>(HostA), WLk, HostA);
    Map.AddBlockRecord(HostA, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New, EntryRIP, {{0, 3, 0x1234}}, false);
  }

  // Park HostA via InvalidateBlock -> SMCVariant Bloom turns on.
  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  CHECK(Map.InvalidateBlock(EntryRIP, EntryRIP, DroppedEntries, DroppedPages, HostA));
  CHECK(Map.MayHaveSMCVariant(EntryRIP));
  CHECK_FALSE(Map.MayBeHotMutatedSMCRIP(EntryRIP));

  // Install HostB with an incoming link so activation of HostA must sever LinkB and defer ICache flush.
  {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {Page};
    const std::array<uint64_t, 1> Entries {EntryRIP};
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
    Map.AddBlockMapping(EntryRIP, Pages, reinterpret_cast<void*>(HostB), WLk, HostB);
    Map.AddBlockRecord(HostB, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New, EntryRIP, {{0, 3, 0x5678}}, false);
    Map.AddBlockLink(EntryRIP, &LinkB, RecordDelinker, WLk);

    fextl::vector<std::pair<uint64_t, uint64_t>> OutEntries;
    fextl::vector<uint64_t> OutPages;
    fextl::vector<void*> DeferredFlushes;
    REQUIRE(Map.TryActivateSpecificSMCVariantLocked(EntryRIP, EntryRIP, HostA, WLk, OutEntries, OutPages, &DeferredFlushes));
    CHECK(LinkB.GuestRIP == 1);
    CHECK(FlushedNowCount == 0);
    REQUIRE(DeferredFlushes.size() == 1);
    CHECK(DeferredFlushes[0] == reinterpret_cast<void*>(0xDEAD'BEE0ULL));
    // Same-page, same-entry activation must keep CodePages[Page >> 12] intact without duplicating EntryRIP.
    auto PageIt = Map.CodePages.find(Page >> 12);
    REQUIRE(PageIt != Map.CodePages.end());
    CHECK(std::ranges::count(PageIt->second, SiblingRIP) == 1);
    CHECK(std::ranges::count(PageIt->second, EntryRIP) == 1);

    // Reaching HOT_MUTATED_SMC_THRESHOLD sets HotMutatedSMCBloom.
    Map.RecordSMCMutationLocked(EntryRIP, WLk);
    CHECK(Map.MayBeHotMutatedSMCRIP(EntryRIP));
  }
  CHECK(Map.IsHotMutatedSMCRIP(EntryRIP));

  // ClearCache resets both Bloom filters and TotalSMCVariantsAtomic.
  {
    auto WLk = Map.AcquireWriteLock();
    Map.ClearCache(WLk);
  }
  CHECK_FALSE(Map.MayHaveSMCVariant(EntryRIP));
  CHECK_FALSE(Map.MayBeHotMutatedSMCRIP(EntryRIP));
  CHECK_FALSE(Map.IsHotMutatedSMCRIP(EntryRIP));
}

TEST_CASE("LookupCache - MoveToGuestToHostMap during CarryPending skips NewMap lock and PublishCarriedBlocks restores snapshot") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap OldMap;
  FEXCore::GuestToHostMap NewMap;
  auto Cache = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  Cache->Shared = &OldMap;

  constexpr uint64_t Page1 = 0x5200'0000ULL;
  constexpr uint64_t Page2 = 0x5200'1000ULL;
  constexpr uint64_t RIP1 = Page1 + 0x20;
  constexpr uint64_t RIP2 = Page2 + 0x40;
  constexpr uint64_t OldHost1 = 0xA000'0000ULL;
  constexpr uint64_t OldHost2 = 0xA000'1000ULL;
  constexpr uint64_t NewHost1 = 0xB000'0000ULL;
  constexpr uint64_t ExistingHost2 = 0xB000'2000ULL;

  Cache->CacheBlockMappingNoLock(RIP1, std::array<uint64_t, 1> {Page1}, OldHost1, true);
  Cache->CacheBlockMappingNoLock(RIP2, std::array<uint64_t, 1> {Page2}, OldHost2, true);
  REQUIRE(L1Contains(*Cache, RIP1));
  REQUIRE(L1Contains(*Cache, RIP2));

  // Pre-seed NewMap with a non-counted block at RIP2 and set CarryPending = 1.
  NewMap.CarryPending.store(1, std::memory_order_release);
  {
    auto WLk = NewMap.AcquireWriteLock();
    const std::array<uint64_t, 1> E2 {RIP2};
    const std::array<uint64_t, 1> P2 {Page2};
    NewMap.AddBlockExecutableRange(E2, Page2, 0x1000, WLk);
    NewMap.AddBlockMapping(RIP2, P2, reinterpret_cast<void*>(ExistingHost2), WLk, ExistingHost2);
    NewMap.AddBlockRecord(ExistingHost2, 0x40, E2, WLk);

    // Hold NewMap's exclusive WriteLock on THIS thread while calling MoveToGuestToHostMap(NewMap).
    // Any attempt by MoveToGuestToHostMap to acquire NewMap.Lock while CarryPending != 0 would self-deadlock.
    Cache->MoveToGuestToHostMap(NewMap);
  }

  // L1 entries must be dropped immediately while CarryPending == 1, yet CachedCodePages stays for RetargetCarriedCode.
  CHECK_FALSE(L1Contains(*Cache, RIP1));
  CHECK_FALSE(L1Contains(*Cache, RIP2));

  // Publish carried blocks outside-lock snapshot builder, then clear CarryPending and retarget.
  fextl::vector<FEXCore::GuestToHostMap::ReusableBlock> Carried;
  Carried.push_back({OldHost1, 0x40, {{RIP1, OldHost1}}, {Page1}});
  Carried.push_back({OldHost2, 0x40, {{RIP2, OldHost2}}, {Page2}});
  const std::array<uint64_t, 2> NewBegins {NewHost1, 0xB000'3000ULL};
  NewMap.PublishCarriedBlocks(Carried, NewBegins, 2);
  NewMap.ClearCarryPending();

  const auto* Snap = NewMap.GetCarriedSnapshot();
  REQUIRE(Snap != nullptr);
  REQUIRE(Snap->Entries.contains(RIP1));
  REQUIRE(Snap->Entries.contains(RIP2));
  CHECK(Snap->Entries.at(RIP1).HostCode == NewHost1);
  // Pre-existing non-counted entry at RIP2 keeps ExistingHost2 in both BlockList and CarriedSnapshot.
  CHECK(Snap->Entries.at(RIP2).HostCode == ExistingHost2);

  // RetargetCarriedCode repopulates L1 lock-free via CarriedSnapshot (verified again while holding WriteLock).
  {
    auto WLk = NewMap.AcquireWriteLock();
    Cache->RetargetCarriedCode();
  }
  CHECK(L1Contains(*Cache, RIP1));
  CHECK(L1Contains(*Cache, RIP2));

  Cache.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("LookupCache - 16-thread concurrent lookup, compile, SMC variant activation, and turnover") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap Map;
  constexpr size_t NumThreads = 16;
  std::vector<std::unique_ptr<FEXCore::LookupCache>> Caches;
  Caches.reserve(NumThreads);
  for (size_t i = 0; i < NumThreads; ++i) {
    Caches.push_back(std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get())));
    Caches.back()->Shared = &Map;
  }

  constexpr uint64_t BasePage = 0x5300'0000ULL;
  constexpr size_t NumSMC = 16;
  // Seed initial blocks + parked SMC variants for 16 RIPs.
  for (size_t i = 0; i < NumSMC; ++i) {
    const uint64_t Page = BasePage + (i << 12);
    const uint64_t RIP = Page + 0x20;
    const uint64_t HostA = 0xC000'0000ULL + i * 0x100;
    const uint64_t HostB = 0xC100'0000ULL + i * 0x100;
    {
      auto WLk = Map.AcquireWriteLock();
      const std::array<uint64_t, 1> Pages {Page};
      const std::array<uint64_t, 1> Entries {RIP};
      Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
      Map.AddBlockMapping(RIP, Pages, reinterpret_cast<void*>(HostA), WLk, HostA);
      Map.AddBlockRecord(HostA, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New, RIP, {{0, 3, static_cast<uint32_t>(i)}}, false);
    }
    fextl::vector<uint64_t> DE, DP;
    Map.InvalidateBlock(RIP, RIP, DE, DP, HostA);
    {
      auto WLk = Map.AcquireWriteLock();
      const std::array<uint64_t, 1> Pages {Page};
      const std::array<uint64_t, 1> Entries {RIP};
      Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
      Map.AddBlockMapping(RIP, Pages, reinterpret_cast<void*>(HostB), WLk, HostB);
      Map.AddBlockRecord(HostB, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New, RIP, {{0, 3, static_cast<uint32_t>(i + 100)}}, false);
    }
  }

  std::atomic<uint64_t> Activations {0};
  std::atomic<uint64_t> Reads {0};
  std::latch StartLatch {static_cast<ptrdiff_t>(NumThreads)};
  std::vector<std::thread> Workers;
  Workers.reserve(NumThreads);

  for (size_t t = 0; t < NumThreads; ++t) {
    Workers.emplace_back([&, t]() {
      StartLatch.arrive_and_wait();
      if (t < 8) {
        // 8 reader threads pounding FindBlock + Bloom checks concurrently.
        for (size_t iter = 0; iter < 500; ++iter) {
          const uint64_t RIP = BasePage + ((iter % NumSMC) << 12) + 0x20;
          (void)Map.MayHaveSMCVariant(RIP);
          auto RLk = Map.AcquireReadLock();
          if (Map.FindBlock(RIP, RLk) != nullptr) {
            Reads.fetch_add(1, std::memory_order_relaxed);
          }
        }
      } else if (t < 12) {
        // 4 SMC variant activators toggling between HostA <-> HostB via TryActivateSpecificSMCVariantLocked.
        for (size_t iter = 0; iter < 150; ++iter) {
          const size_t idx = (t + iter) % NumSMC;
          const uint64_t RIP = BasePage + (idx << 12) + 0x20;
          const uint64_t TargetBegin = (iter & 1) ? (0xC000'0000ULL + idx * 0x100) : (0xC100'0000ULL + idx * 0x100);
          fextl::vector<std::pair<uint64_t, uint64_t>> OutEntries;
          fextl::vector<uint64_t> OutPages;
          fextl::vector<void*> DeferredFlushes;
          {
            auto WLk = Map.AcquireWriteLock();
            if (Map.TryActivateSpecificSMCVariantLocked(RIP, RIP, TargetBegin, WLk, OutEntries, OutPages, &DeferredFlushes)) {
              Activations.fetch_add(1, std::memory_order_relaxed);
            }
          }
          if (!DeferredFlushes.empty()) {
            FEXCore::GuestToHostMap::FlushDeferredICache(DeferredFlushes);
          }
        }
      } else {
        // 4 compiler threads publishing distinct non-SMC blocks under WriteLock.
        for (size_t iter = 0; iter < 200; ++iter) {
          const uint64_t Page = BasePage + ((64 + t * 8 + (iter % 8)) << 12);
          const uint64_t RIP = Page + (iter * 16);
          const uint64_t Host = 0xD000'0000ULL + (t * 0x10000) + iter * 0x40;
          const std::array<uint64_t, 1> Pages {Page};
          const std::array<uint64_t, 1> Entries {RIP};
          {
            auto WLk = Map.AcquireWriteLock();
            Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
            Map.AddBlockMapping(RIP, Pages, reinterpret_cast<void*>(Host), WLk, Host);
            Map.AddBlockRecord(Host, 0x40, Entries, WLk);
          }
          Caches[t]->CacheBlockMappingNoLock(RIP, Pages, Host, true);
        }
      }
    });
  }

  for (auto& W : Workers) {
    W.join();
  }

  CHECK(Reads.load() > 0);
  CHECK(Activations.load() > 0);

  Caches.clear();
  CTX.reset();
  FEXCore::Config::Shutdown();
}
