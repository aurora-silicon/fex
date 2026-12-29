// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"
#include "Utils/crc32.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/FaultSafeGuestRead.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <latch>
#include <optional>
#include <sys/mman.h>
#include <thread>
#include <vector>
#if defined(ARCHITECTURE_arm64) && defined(__linux__)
#include <csignal>
#include <ucontext.h>
#include <unistd.h>
#endif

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
          [](FEXCore::Context::ExitFunctionLinkData*) -> void* {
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
    fextl::vector<void*> DeferredFlushes;
    for (uint64_t i = 0; i < 32; ++i) {
      CHECK(Map.Erase(0x1000 + i * 16, WLk, DeferredFlushes));
    }
    CHECK(DelinkCount.load() == 64);
    // The links stay until the caller severs them.
    (void)Map.Retire(WLk);
    size_t Position = 0;
    while (Map.SeverLinks(Position, [](void*) {})) {}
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
    NewMap.CarriedStorage = fextl::make_unique<FEXCore::GuestToHostMap::CarriedSnapshot>();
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
      NewMap.AddCarriedBlock(Block, 0x5000'0000ULL + (i << 8), NewWLk, NewMap.CarriedStorage.get());
    }
    NewMap.PublishCarriedSnapshot(NewWLk);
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
  const auto CountDelinker = +[](FEXCore::Context::ExitFunctionLinkData* Data) -> void* {
    ++Data->GuestRIP;
    return nullptr;
  };

  {
    auto Snap = fextl::make_unique<FEXCore::GuestToHostMap::CarriedSnapshot>();
    auto WLk = Map.AcquireWriteLock();
    Map.CarriedStorage = std::move(Snap);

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
    Map.AddCarriedBlock(SibBlock, SibBegin, WLk, Map.CarriedStorage.get());
    Map.AddBlockLink(Sibling1, &LinkDataSib, CountDelinker, WLk);

    const std::array<uint64_t, 1> CountedEntries {CountedRIP};
    Map.AddBlockExecutableRange(CountedEntries, Page1, 0x1000, WLk);
    Map.AddBlockMapping(CountedRIP, SibPages, reinterpret_cast<void*>(0x7300'0000ULL), WLk, 0, true);

    Map.PublishCarriedSnapshot(WLk);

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
    (void)Map.Retire(WLk);
    auto Severed = Map.LinksSevered(WLk);
    (void)Severed;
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
    (void)Map.Retire(WLk);
  }
  CHECK(Map.InvalidateRange(Page5, 0x1000));
  CHECK_FALSE(Map.InvalidateRange(Page5, 0x1000));
}

TEST_CASE("GuestToHostMap - InvalidateBlock with stale HostBlockBegin preserves replacement live unit") {
  FEXCore::GuestToHostMap Map;

  constexpr uint64_t Page1 = 0x6000'0000ULL;
  constexpr uint64_t EntryRIP = Page1 + 0x100;
  constexpr uint64_t FailingRIP = Page1 + 0x120;
  constexpr uint64_t StaleBegin = 0x8400'0000ULL;
  constexpr uint64_t NewEntryBegin = 0x8500'0000ULL;
  constexpr uint64_t NewFailingBegin = 0x8600'0000ULL;

  {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {Page1};

    // Simulate another thread having already invalidated StaleBegin and compiled fresh replacements
    // at both EntryRIP and FailingRIP.
    const std::array<uint64_t, 1> EntryOnly {EntryRIP};
    Map.AddBlockExecutableRange(EntryOnly, Page1, 0x1000, WLk);
    Map.AddBlockMapping(EntryRIP, Pages, reinterpret_cast<void*>(NewEntryBegin), WLk, NewEntryBegin);
    Map.AddBlockRecord(NewEntryBegin, 0x20, EntryOnly, WLk);

    const std::array<uint64_t, 1> FailingOnly {FailingRIP};
    Map.AddBlockExecutableRange(FailingOnly, Page1, 0x1000, WLk);
    Map.AddBlockMapping(FailingRIP, Pages, reinterpret_cast<void*>(NewFailingBegin), WLk, NewFailingBegin);
    Map.AddBlockRecord(NewFailingBegin, 0x20, FailingOnly, WLk);
  }

  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;

  // Late thread exiting StaleBegin must NOT drop either fresh live replacement unit.
  {
    auto RLk = Map.AcquireReadLock();
    CHECK_FALSE(Map.IsBlockPresent(EntryRIP, FailingRIP, StaleBegin, RLk));
    CHECK(Map.IsBlockPresent(EntryRIP, FailingRIP, NewEntryBegin, RLk));
    CHECK(Map.IsBlockPresent(EntryRIP, FailingRIP, 0, RLk));
  }
  CHECK_FALSE(Map.InvalidateBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, StaleBegin));
  CHECK(DroppedEntries.empty());
  {
    auto RLk = Map.AcquireReadLock();
    const auto* EntryBlock = Map.FindBlock(EntryRIP, RLk);
    const auto* FailingBlock = Map.FindBlock(FailingRIP, RLk);
    REQUIRE(EntryBlock != nullptr);
    REQUIRE(FailingBlock != nullptr);
    CHECK(EntryBlock->HostCode == NewEntryBegin);
    CHECK(FailingBlock->HostCode == NewFailingBegin);
  }

  // Matching HostBlockBegin drops only that unit and leaves the other intact.
  CHECK(Map.InvalidateBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, NewEntryBegin));
  {
    auto RLk = Map.AcquireReadLock();
    CHECK(Map.FindBlock(EntryRIP, RLk) == nullptr);
    const auto* FailingBlock = Map.FindBlock(FailingRIP, RLk);
    REQUIRE(FailingBlock != nullptr);
    CHECK(FailingBlock->HostCode == NewFailingBegin);
    CHECK_FALSE(Map.IsBlockPresent(EntryRIP, FailingRIP, NewEntryBegin, RLk));
    CHECK(Map.IsBlockPresent(EntryRIP, FailingRIP, NewFailingBegin, RLk));
  }
}

TEST_CASE("LookupCache - DropStaleCacheEntry preserves live replacement and evicts obsolete entries") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap Map;
  auto Cache = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  Cache->Shared = &Map;

  constexpr uint64_t Page1 = 0x7000'0000ULL;
  constexpr uint64_t RIP1 = Page1 + 0x10;
  constexpr uint64_t RIP2 = Page1 + 0x40;
  constexpr uint64_t OldHost1 = 0x9000'1000ULL;
  constexpr uint64_t NewHost1 = 0x9000'2000ULL;
  constexpr uint64_t OldHost2 = 0x9000'3000ULL;

  const std::array<uint64_t, 1> Pages {Page1};
  Cache->CacheBlockMappingNoLock(RIP1, Pages, OldHost1, false);
  Cache->CacheBlockMappingNoLock(RIP2, Pages, OldHost2, false);
  REQUIRE(Cache->LookupL1(RIP1) == OldHost1);
  REQUIRE(Cache->LookupL1(RIP2) == OldHost2);

  // When LiveHostCode differs from cached OldHost1, RIP1 is dropped from L1/L2.
  Cache->DropStaleCacheEntry(RIP1, NewHost1);
  CHECK(Cache->LookupL1(RIP1) == 0);
  CHECK(Cache->LookupL1(RIP2) == OldHost2);

  // Once L1 holds NewHost1, DropStaleCacheEntry(RIP1, NewHost1) leaves it untouched.
  Cache->CacheBlockMappingNoLock(RIP1, Pages, NewHost1, false);
  Cache->DropStaleCacheEntry(RIP1, NewHost1);
  CHECK(Cache->LookupL1(RIP1) == NewHost1);

  // When LiveHostCode == 0, RIP2 is evicted from L1/L2 and CachedCodePages.
  Cache->DropStaleCacheEntry(RIP2, 0);
  CHECK(Cache->LookupL1(RIP2) == 0);
  CHECK(Cache->LookupL1(RIP1) == NewHost1);

  Cache.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("LookupCache - InlineSMC blocks skip SurvivorSearch carry and preserve InlineSMC origin on reuse") {
  FEXCore::GuestToHostMap Map;

  constexpr uint64_t StaticPage = 0x5000'0000ULL;
  constexpr uint64_t InlinePage = 0x5001'0000ULL;
  constexpr uint64_t StaticRIP = StaticPage + 0x10;
  constexpr uint64_t InlineRIP = InlinePage + 0x20;
  constexpr uint64_t StaticBegin = 0x7000'1000ULL;
  constexpr uint64_t InlineBegin = 0x7000'2000ULL;

  const std::array<uint64_t, 1> StaticPages {StaticPage};
  const std::array<uint64_t, 1> InlinePages {InlinePage};
  const std::array<uint64_t, 1> StaticEntries {StaticRIP};
  const std::array<uint64_t, 1> InlineEntries {InlineRIP};

  {
    auto WLk = Map.AcquireWriteLock();
    Map.AddBlockExecutableRange(StaticEntries, StaticPage, 0x1000, WLk);
    const auto& StaticEntry = Map.AddBlockMapping(StaticRIP, StaticPages, reinterpret_cast<void*>(StaticBegin), WLk, StaticBegin);
    StaticEntry.MarkUsed();
    Map.AddBlockRecord(StaticBegin, 0x40, StaticEntries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New);

    Map.AddBlockExecutableRange(InlineEntries, InlinePage, 0x1000, WLk);
    const auto& InlineEntry = Map.AddBlockMapping(InlineRIP, InlinePages, reinterpret_cast<void*>(InlineBegin), WLk, InlineBegin);
    InlineEntry.MarkUsed();
    Map.AddBlockRecord(InlineBegin, 0x40, InlineEntries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);

    // Even when linked from a carried static block, an InlineSMC target must not be eagerly carried.
    Map.AddBlockLink(
      InlineRIP, reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(StaticBegin + 0x10),
      [](FEXCore::Context::ExitFunctionLinkData*) -> void* { return nullptr; }, WLk);
  }

  FEXCore::GuestToHostMap::SurvivorSearch Search {Map, 0x10000};
  Search.Run([](auto&& Step) { return Step(); });
  REQUIRE(Search.NumFound() == 1);
  const auto Survivors = Search.Take(8, 0x10000);
  REQUIRE(Survivors.Blocks.size() == 1);
  CHECK(Survivors.Blocks[0].Begin == StaticBegin);

  // After retirement, InlineSMC blocks remain lazily reusable and preserve BlockOrigin::InlineSMC
  // so ReuseRetiredBlock does not promote them to BlockOrigin::Reused.
  auto Retired = Map.Retire(Map.AcquireWriteLock());
  (void)Retired;
  {
    auto WLk = Map.AcquireWriteLock();
    auto Reused = Map.TakeReusableBlock(InlineRIP, WLk);
    REQUIRE(Reused.has_value());
    CHECK(Reused->Begin == InlineBegin);
    CHECK(Reused->Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);

    auto StaticReused = Map.TakeReusableBlock(StaticRIP, WLk);
    REQUIRE(StaticReused.has_value());
    CHECK(StaticReused->Origin == FEXCore::GuestToHostMap::BlockOrigin::New);
  }
}

TEST_CASE("GuestToHostMap - SMCVariants enforces bounds, InlineSMC/Used==0, single-entry/single-page guard, and clean purge") {
  FEXCore::GuestToHostMap Map;

  constexpr uint64_t Page1 = 0x5100'0000ULL;
  constexpr uint64_t Page2 = 0x5100'1000ULL;
  constexpr uint64_t RIP1 = Page1 + 0x40;
  constexpr uint64_t RIP2 = Page2 + 0x80;

  const auto InstallSingleInline = [&](uint64_t RIP, uint64_t Page, uint64_t Begin, uint32_t CRC, bool HasLive = false) {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> Entries {RIP};
    const std::array<uint64_t, 1> Pages {Page};
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
    Map.AddBlockMapping(RIP, Pages, reinterpret_cast<void*>(Begin), WLk, Begin);
    fextl::vector<FEXCore::GuestToHostMap::ValidateSpan> Spans {{0, 4, CRC}};
    Map.AddBlockRecord(Begin, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIP, std::move(Spans), HasLive);
  };

  // 1) Park 5 distinct variants at RIP1 -> capped at MAX_SMC_VARIANTS_PER_RIP (4) with FIFO eviction of the oldest.
  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  for (uint64_t i = 0; i < 5; ++i) {
    const uint64_t Begin = 0x8000'0000ULL + (i << 8);
    InstallSingleInline(RIP1, Page1, Begin, static_cast<uint32_t>(0x100 + i));
    DroppedEntries.clear();
    DroppedPages.clear();
    REQUIRE(Map.InvalidateBlock(RIP1, RIP1, DroppedEntries, DroppedPages, Begin));
  }

  CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == FEXCore::GuestToHostMap::MAX_SMC_VARIANTS_PER_RIP);
  CHECK(Map.MayHaveSMCVariant(RIP1));
  CHECK(Map.IsHotMutatedSMCRIP(RIP1));
  {
    auto RLk = Map.AcquireReadLock();
    auto It = Map.SMCVariants.find(RIP1);
    REQUIRE(It != Map.SMCVariants.end());
    REQUIRE(It->second.size() == FEXCore::GuestToHostMap::MAX_SMC_VARIANTS_PER_RIP);
    // Oldest (i == 0, Begin == 0x8000'0000) was evicted; i == 1..4 remain.
    CHECK(It->second.front().BlockBegin == 0x8000'0100ULL);
    CHECK(It->second.back().BlockBegin == 0x8000'0400ULL);
  }

  // 2) Reactivating variant i==2 installs with BlockOrigin::InlineSMC and Used == 0 (excluded from SurvivorSearch).
  uint64_t ActivatedHost = 0;
  uint64_t ActivatedPage = 0;
  fextl::vector<void*> DeferredFlushes;
  {
    auto WLk = Map.AcquireWriteLock();
    REQUIRE(Map.TryActivateSpecificSMCVariantLocked(RIP1, 0x8000'0200ULL, WLk, ActivatedHost, ActivatedPage, DeferredFlushes));
    CHECK(ActivatedHost == 0x8000'0200ULL);
    CHECK(ActivatedPage == Page1);
    auto ActiveIt = Map.BlockList.find(RIP1);
    REQUIRE(ActiveIt != Map.BlockList.end());
    CHECK(ActiveIt->second.Used == 0);
    auto RecIt = Map.Blocks.find(0x8000'0200ULL);
    REQUIRE(RecIt != Map.Blocks.end());
    CHECK(RecIt->second.Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);
    CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 3);
  }
  {
    FEXCore::GuestToHostMap::SurvivorSearch Search {Map, 0x10000};
    Search.Run([](auto&& Step) { return Step(); });
    CHECK(Search.NumFound() == 0);
  }

  // 3) Single-entry/single-page guard: TryActivateSpecificSMCVariantLocked refuses to overwrite:
  //    a) a non-InlineSMC live block, b) a Counted block, c) a multi-entry or multi-page live block.
  {
    auto WLk = Map.AcquireWriteLock();
    // Clear active RIP1 first via Erase
    REQUIRE(Map.Erase(RIP1, WLk, DeferredFlushes));
    // Install a BlockOrigin::New block at RIP1
    const std::array<uint64_t, 1> Entries {RIP1};
    const std::array<uint64_t, 1> Pages {Page1};
    Map.AddBlockExecutableRange(Entries, Page1, 0x1000, WLk);
    Map.AddBlockMapping(RIP1, Pages, reinterpret_cast<void*>(0x8100'0000ULL), WLk, 0x8100'0000ULL);
    Map.AddBlockRecord(0x8100'0000ULL, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New);
    CHECK_FALSE(Map.TryActivateSpecificSMCVariantLocked(RIP1, 0x8000'0300ULL, WLk, ActivatedHost, ActivatedPage, DeferredFlushes));
    // Active block must remain intact with zero orphans.
    REQUIRE(Map.BlockList.contains(RIP1));
    CHECK(Map.BlockList.at(RIP1).HostCode == 0x8100'0000ULL);
    REQUIRE(Map.Blocks.contains(0x8100'0000ULL));

    // Replace with a multi-entry InlineSMC block spanning Page1 + Page2: must also refuse swap!
    REQUIRE(Map.Erase(RIP1, WLk, DeferredFlushes));
    const std::array<uint64_t, 2> MultiEntries {RIP1, Page2 + 0x10};
    const std::array<uint64_t, 2> MultiPages {Page1, Page2};
    Map.AddBlockExecutableRange(MultiEntries, Page1, 0x1000, WLk);
    Map.AddBlockExecutableRange(MultiEntries, Page2, 0x1000, WLk);
    Map.AddBlockMapping(RIP1, MultiPages, reinterpret_cast<void*>(0x8200'0000ULL), WLk, 0x8200'0000ULL);
    Map.AddBlockMapping(Page2 + 0x10, MultiPages, reinterpret_cast<void*>(0x8200'0020ULL), WLk, 0x8200'0000ULL);
    Map.AddBlockRecord(0x8200'0000ULL, 0x60, MultiEntries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIP1,
                       fextl::vector<FEXCore::GuestToHostMap::ValidateSpan> {{0, 4, 0x999}});
    CHECK_FALSE(Map.TryActivateSpecificSMCVariantLocked(RIP1, 0x8000'0300ULL, WLk, ActivatedHost, ActivatedPage, DeferredFlushes));
    CHECK(Map.BlockList.at(RIP1).HostCode == 0x8200'0000ULL);
    CHECK(Map.BlockList.at(Page2 + 0x10).HostCode == 0x8200'0020ULL);
    CHECK(Map.Blocks.contains(0x8200'0000ULL));
    CHECK(Map.CodePages.contains(Page2 >> 12));
  }

  // Invalidating that multi-entry/multi-page block must NOT park it into SMCVariants.
  DroppedEntries.clear();
  DroppedPages.clear();
  REQUIRE(Map.InvalidateBlock(RIP1, RIP1, DroppedEntries, DroppedPages, 0x8200'0000ULL));
  {
    auto RLk = Map.AcquireReadLock();
    auto It = Map.SMCVariants.find(RIP1);
    REQUIRE(It != Map.SMCVariants.end());
    for (const auto& Var : It->second) {
      CHECK(Var.BlockBegin != 0x8200'0000ULL);
    }
  }

  // 4) Park a variant on Page2, then verify InvalidateRange(Page1) drops ONLY Page1 variants and keeps Page2.
  InstallSingleInline(RIP2, Page2, 0x8300'0000ULL, 0x555);
  DroppedEntries.clear();
  DroppedPages.clear();
  REQUIRE(Map.InvalidateBlock(RIP2, RIP2, DroppedEntries, DroppedPages, 0x8300'0000ULL));
  CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 4);

  CHECK(Map.InvalidateRange(Page1, 0x1000));
  CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 1);
  {
    auto RLk = Map.AcquireReadLock();
    CHECK_FALSE(Map.SMCVariants.contains(RIP1));
    CHECK(Map.SMCVariants.contains(RIP2));
    CHECK_FALSE(Map.SMCVariantCodePages.contains(Page1 >> 12));
    CHECK(Map.SMCVariantCodePages.contains(Page2 >> 12));
  }

  // 5) Retire() purges all per-generation SMCVariants, Bloom filter, and atomic counters cleanly,
  //    while preserving the process-wide HotSMCMutationTracker across generations (which is purged
  //    explicitly by InvalidateRange or ClearCache).
  {
    auto WLk = Map.AcquireWriteLock();
    auto Retired = Map.Retire(WLk);
    CHECK(Retired.SMCVariants.contains(RIP2));
  }
  CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 0);
  CHECK_FALSE(Map.MayHaveSMCVariant(RIP1));
  CHECK_FALSE(Map.MayHaveSMCVariant(RIP2));
  CHECK_FALSE(Map.IsHotMutatedSMCRIP(RIP1)); // Purged by InvalidateRange(Page1) above
  CHECK_FALSE(Map.IsHotMutatedSMCRIP(RIP2)); // Only mutated once (< HOT_MUTATED_SMC_THRESHOLD)
  CHECK(Map.GetSMCMutationCount(RIP2) == 1);

  // 6) ClearCache() also purges SMC state cleanly.
  InstallSingleInline(RIP2, Page2, 0x8400'0000ULL, 0x666);
  DroppedEntries.clear();
  DroppedPages.clear();
  REQUIRE(Map.InvalidateBlock(RIP2, RIP2, DroppedEntries, DroppedPages, 0x8400'0000ULL));
  InstallSingleInline(RIP2, Page2, 0x8400'0100ULL, 0x667);
  DroppedEntries.clear();
  DroppedPages.clear();
  REQUIRE(Map.InvalidateBlock(RIP2, RIP2, DroppedEntries, DroppedPages, 0x8400'0100ULL));
  REQUIRE(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 2);
  REQUIRE(Map.IsHotMutatedSMCRIP(RIP2));
  {
    auto WLk = Map.AcquireWriteLock();
    Map.ClearCache(WLk);
  }
  CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 0);
  CHECK_FALSE(Map.MayHaveSMCVariant(RIP2));
  CHECK_FALSE(Map.IsHotMutatedSMCRIP(RIP2));
}

TEST_CASE("GuestToHostMap - MatchesLiveGuestBytes handles chunked spans and rejects short/faulting reads safely") {
  // Multi-chunk (> 256B stack buffer) valid read matches full crc32 bit-for-bit.
  std::array<uint8_t, 600> GuestBytes {};
  for (size_t i = 0; i < GuestBytes.size(); ++i) {
    GuestBytes[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
  }
  const uint64_t BaseRIP = reinterpret_cast<uint64_t>(GuestBytes.data());
  const std::array<FEXCore::GuestToHostMap::ValidateSpan, 2> Spans {
    FEXCore::GuestToHostMap::ValidateSpan {0, 300, FEXCore::Utils::crc32(GuestBytes.data(), 300)},
    FEXCore::GuestToHostMap::ValidateSpan {320, 260, FEXCore::Utils::crc32(GuestBytes.data() + 320, 260)},
  };

  CHECK(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(BaseRIP, Spans, true));

  // Mutating 1 byte inside span 1 must fail.
  GuestBytes[450] ^= 0x01;
  CHECK_FALSE(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(BaseRIP, Spans, true));
  GuestBytes[450] ^= 0x01;
  CHECK(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(BaseRIP, Spans, true));

  // Short read via injected reader (simulating SIGSEGV/PROT_NONE truncation mid-span) returns false safely.
  const auto ShortReader = +[](void* Dst, const void* Src, size_t Size) -> size_t {
    if (Size > 16) {
      std::memcpy(Dst, Src, 16);
      return 16;
    }
    return 0;
  };
  CHECK_FALSE(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(BaseRIP, Spans, true, ShortReader));
  CHECK_FALSE(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(BaseRIP, std::span<const FEXCore::GuestToHostMap::ValidateSpan> {}, true));

#if defined(ARCHITECTURE_arm64) && defined(__linux__)
  // Real PROT_NONE page fault test on ARM64 Linux using FaultSafeGuestRead::TryHandleFault.
  static volatile sig_atomic_t CaughtFaults = 0;
  CaughtFaults = 0;
  struct sigaction SA {};
  struct sigaction OldSegv {};
  SA.sa_sigaction = [](int, siginfo_t*, void* UCtx) {
    auto* UC = reinterpret_cast<ucontext_t*>(UCtx);
    uint64_t PC = UC->uc_mcontext.pc;
    uint64_t X0 = UC->uc_mcontext.regs[0];
    if (FEXCore::FaultSafeGuestRead::TryHandleFault(PC, X0, UC->uc_mcontext.regs[30])) {
      UC->uc_mcontext.pc = PC;
      UC->uc_mcontext.regs[0] = X0;
      CaughtFaults = CaughtFaults + 1;
      return;
    }
    _exit(99);
  };
  SA.sa_flags = SA_SIGINFO;
  REQUIRE(sigaction(SIGSEGV, &SA, &OldSegv) == 0);

  const size_t PageSize = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  auto* ProtNone = static_cast<uint8_t*>(mmap(nullptr, PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(ProtNone != MAP_FAILED);
  const std::array<FEXCore::GuestToHostMap::ValidateSpan, 1> FaultSpan {
    FEXCore::GuestToHostMap::ValidateSpan {0, 8, 0x12345678U},
  };
  CHECK_FALSE(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(reinterpret_cast<uint64_t>(ProtNone), FaultSpan, true));
  CHECK(CaughtFaults > 0);

  munmap(ProtNone, PageSize);
  sigaction(SIGSEGV, &OldSegv, nullptr);
#endif
}

TEST_CASE("GuestToHostMap - concurrent SMCVariants swaps, invalidations, and lock-free Bloom queries") {
  FEXCore::GuestToHostMap Map;
  constexpr uint64_t BasePage = 0x5200'0000ULL;
  constexpr size_t NumPages = 8;
  constexpr size_t NumWorkers = 6;

  std::atomic<bool> Stop {false};
  std::latch Ready {static_cast<ptrdiff_t>(NumWorkers + 1)};
  std::vector<std::thread> Threads;

  // Workers perform lock-free Bloom queries + install/invalidate/swap cycles on distinct RIPs.
  for (size_t w = 0; w < NumWorkers; ++w) {
    Threads.emplace_back([&, w]() {
      Ready.count_down();
      Ready.wait();
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      for (uint64_t iter = 0; iter < 150 && !Stop.load(std::memory_order_relaxed); ++iter) {
        const uint64_t Page = BasePage + ((w + iter) % NumPages) * 0x1000ULL;
        const uint64_t RIP = Page + 0x40 + (w * 0x20);
        const uint64_t Begin = 0x9000'0000ULL + (w << 20) + ((iter & 7) << 8);
        (void)Map.MayHaveSMCVariant(RIP);
        (void)Map.IsHotMutatedSMCRIP(RIP);

        {
          auto WLk = Map.AcquireWriteLock();
          if (!Map.BlockList.contains(RIP)) {
            uint64_t ActHost = 0;
            uint64_t ActPage = 0;
            fextl::vector<void*> DeferredFlushes;
            if (!Map.TryActivateSpecificSMCVariantLocked(RIP, Begin, WLk, ActHost, ActPage, DeferredFlushes)) {
              const std::array<uint64_t, 1> Entries {RIP};
              const std::array<uint64_t, 1> Pages {Page};
              Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
              Map.AddBlockMapping(RIP, Pages, reinterpret_cast<void*>(Begin), WLk, Begin);
              fextl::vector<FEXCore::GuestToHostMap::ValidateSpan> Spans {{0, 4, static_cast<uint32_t>(iter)}};
              Map.AddBlockRecord(Begin, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIP, std::move(Spans));
            }
          }
        }
        DroppedEntries.clear();
        DroppedPages.clear();
        Map.InvalidateBlock(RIP, RIP, DroppedEntries, DroppedPages, Begin);
      }
    });
  }

  // Concurrent range invalidator + Retire thread.
  Threads.emplace_back([&]() {
    Ready.count_down();
    Ready.wait();
    for (uint64_t round = 0; round < 60; ++round) {
      const uint64_t Page = BasePage + (round % NumPages) * 0x1000ULL;
      Map.InvalidateRange(Page, 0x1000);
      if ((round % 20) == 19) {
        auto WLk = Map.AcquireWriteLock();
        (void)Map.Retire(WLk);
      }
    }
    Stop.store(true, std::memory_order_relaxed);
  });

  for (auto& T : Threads) {
    T.join();
  }

  // Final accounting invariant: TotalSMCVariantsAtomic == TotalSMCVariants == sum of variant vectors.
  auto RLk = Map.AcquireReadLock();
  size_t Counted = 0;
  for (const auto& [RIP, Vec] : Map.SMCVariants) {
    CHECK_FALSE(Vec.empty());
    Counted += Vec.size();
  }
  CHECK(Counted == Map.TotalSMCVariants);
  CHECK(Counted == Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire));
}

TEST_CASE("GuestToHostMap - PeekReusableBlock and IsBlockPresent classify InlineSMC and static retired blocks") {
  FEXCore::GuestToHostMap Map;

  alignas(64) std::array<uint8_t, 6> InlineBytes {0xB8, 0x11, 0x00, 0x00, 0x00, 0xC3};
  const uint64_t InlineValidRIP = reinterpret_cast<uint64_t>(InlineBytes.data());
  const uint64_t InlineValidPage = InlineValidRIP & FEXCore::Utils::FEX_PAGE_MASK;
  const uint32_t InlineValidCRC = FEXCore::Utils::crc32(InlineBytes.data(), InlineBytes.size());

  constexpr uint64_t Page = 0x5300'0000ULL;
  constexpr uint64_t StaticRIP = Page + 0x40;
  constexpr uint64_t InlineEmptySpansRIP = Page + 0xC0;
  constexpr uint64_t MissingRIP = Page + 0x100;

  constexpr uint64_t StaticBegin = 0x9100'0000ULL;
  constexpr uint64_t InlineValidBegin = 0x9100'0100ULL;
  constexpr uint64_t InlineEmptyBegin = 0x9100'0200ULL;

  {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {Page};
    const std::array<uint64_t, 1> InlinePages {InlineValidPage};

    const std::array<uint64_t, 1> StaticEntries {StaticRIP};
    Map.AddBlockExecutableRange(StaticEntries, Page, 0x1000, WLk);
    Map.AddBlockMapping(StaticRIP, Pages, reinterpret_cast<void*>(StaticBegin), WLk, StaticBegin);
    Map.AddBlockRecord(StaticBegin, 0x40, StaticEntries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New);

    const std::array<uint64_t, 1> InlineValidEntries {InlineValidRIP};
    Map.AddBlockExecutableRange(InlineValidEntries, InlineValidPage, 0x1000, WLk);
    Map.AddBlockMapping(InlineValidRIP, InlinePages, reinterpret_cast<void*>(InlineValidBegin), WLk, InlineValidBegin);
    fextl::vector<FEXCore::GuestToHostMap::ValidateSpan> Spans {{0, static_cast<uint32_t>(InlineBytes.size()), InlineValidCRC}};
    Map.AddBlockRecord(InlineValidBegin, 0x40, InlineValidEntries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, InlineValidRIP,
                       std::move(Spans));

    // Span-less InlineSMC unit (e.g. multi-block function on a promoted RWX page or SMCChecks=full).
    const std::array<uint64_t, 1> InlineEmptyEntries {InlineEmptySpansRIP};
    Map.AddBlockExecutableRange(InlineEmptyEntries, Page, 0x1000, WLk);
    Map.AddBlockMapping(InlineEmptySpansRIP, Pages, reinterpret_cast<void*>(InlineEmptyBegin), WLk, InlineEmptyBegin);
    Map.AddBlockRecord(InlineEmptyBegin, 0x40, InlineEmptyEntries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, InlineEmptySpansRIP);

    (void)Map.Retire(WLk);
  }

  FEXCore::GuestToHostMap::ReusableBlockPeek InlineValidPeek;
  {
    auto RLk = Map.AcquireReadLock();
    const auto MissingPeek = Map.PeekReusableBlock(MissingRIP, RLk);
    CHECK(MissingPeek.Kind == FEXCore::GuestToHostMap::ReusableBlockPeekKind::Absent);

    const auto StaticPeek = Map.PeekReusableBlock(StaticRIP, RLk);
    CHECK(StaticPeek.Kind == FEXCore::GuestToHostMap::ReusableBlockPeekKind::ReadyToTake);
    CHECK(StaticPeek.BlockBegin == StaticBegin);

    // 1) Retired InlineSMC entry WITH spans: PeekReusableBlock returns ValidateInlineSMC so live guest
    //    bytes are checked outside locks, and IsBlockPresent skips it for a newer generation's HostBlockBegin.
    InlineValidPeek = Map.PeekReusableBlock(InlineValidRIP, RLk);
    CHECK(InlineValidPeek.Kind == FEXCore::GuestToHostMap::ReusableBlockPeekKind::ValidateInlineSMC);
    CHECK(InlineValidPeek.BlockBegin == InlineValidBegin);
    CHECK(InlineValidPeek.UnitEntryRIP == InlineValidRIP);
    REQUIRE(InlineValidPeek.SpanCount == 1);
    CHECK(InlineValidPeek.Spans[0].Length == InlineBytes.size());
    CHECK(InlineValidPeek.Spans[0].CRC == InlineValidCRC);

    // 2) Retired InlineSMC entry WITHOUT spans (e.g. multi-block / SMCChecks=full): PeekReusableBlock
    //    returns ReadyToTake (preserving reuse) and IsBlockPresent does NOT skip it.
    const auto InlineEmptyPeek = Map.PeekReusableBlock(InlineEmptySpansRIP, RLk);
    CHECK(InlineEmptyPeek.Kind == FEXCore::GuestToHostMap::ReusableBlockPeekKind::ReadyToTake);
    CHECK(InlineEmptyPeek.BlockBegin == InlineEmptyBegin);

    constexpr uint64_t NewerGenBegin = 0x9900'0000ULL;
    CHECK_FALSE(Map.IsBlockPresent(InlineValidRIP, InlineValidRIP, NewerGenBegin, RLk));
    CHECK(Map.IsBlockPresent(InlineValidRIP, InlineValidRIP, InlineValidBegin, RLk));
    CHECK(Map.IsBlockPresent(InlineValidRIP, InlineValidRIP, 0, RLk));
    CHECK(Map.IsBlockPresent(InlineEmptySpansRIP, InlineEmptySpansRIP, NewerGenBegin, RLk));
    CHECK(Map.IsBlockPresent(StaticRIP, StaticRIP, NewerGenBegin, RLk));
  }

  // Live-byte validation outside LookupCache locks: unchanged matches (reusable), changed fails (no stale reuse).
  CHECK(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(InlineValidPeek.UnitEntryRIP, InlineValidPeek.View(), true));
  InlineBytes[1] = 0x99;
  CHECK_FALSE(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(InlineValidPeek.UnitEntryRIP, InlineValidPeek.View(), true));
  InlineBytes[1] = 0x11;
  CHECK(FEXCore::GuestToHostMap::MatchesLiveGuestBytes(InlineValidPeek.UnitEntryRIP, InlineValidPeek.View(), true));

  {
    auto WLk = Map.AcquireWriteLock();
    // ExpectedBlockBegin mismatch refuses to take and leaves the block in ReuseBlockList.
    CHECK_FALSE(Map.TakeReusableBlock(InlineValidRIP, WLk, 0xDEAD'BEEFULL).has_value());
    auto Taken = Map.TakeReusableBlock(InlineValidRIP, WLk, InlineValidBegin);
    REQUIRE(Taken.has_value());
    CHECK(Taken->Begin == InlineValidBegin);
    CHECK(Taken->Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);

    // Span-less InlineSMC retired block remains reusable via TakeReusableBlock.
    auto TakenEmpty = Map.TakeReusableBlock(InlineEmptySpansRIP, WLk, InlineEmptyBegin);
    REQUIRE(TakenEmpty.has_value());
    CHECK(TakenEmpty->Begin == InlineEmptyBegin);
    CHECK(TakenEmpty->Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);
  }
}

TEST_CASE("GuestToHostMap - TryInvalidateSingleInlineSMCLocked enforces guards, parks variants, and tracks DroppedCodePages") {
  FEXCore::GuestToHostMap Map;

  constexpr uint64_t Page1 = 0x5400'0000ULL;
  constexpr uint64_t Page2 = 0x5400'1000ULL;
  constexpr uint64_t RIPA = Page1 + 0x40;
  constexpr uint64_t RIPB = Page1 + 0x80;
  constexpr uint64_t RIPFail = Page1 + 0x44;
  constexpr uint64_t BeginA = 0x9200'0000ULL;
  constexpr uint64_t BeginB = 0x9200'0100ULL;
  constexpr uint64_t BeginFail = 0x9200'0200ULL;

  const auto InstallSingleInline = [&](uint64_t RIP, uint64_t Page, uint64_t Begin, uint32_t CRC) {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> Entries {RIP};
    const std::array<uint64_t, 1> Pages {Page};
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, WLk);
    Map.AddBlockMapping(RIP, Pages, reinterpret_cast<void*>(Begin), WLk, Begin);
    fextl::vector<FEXCore::GuestToHostMap::ValidateSpan> Spans {{0, 4, CRC}};
    Map.AddBlockRecord(Begin, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIP, std::move(Spans));
  };

  InstallSingleInline(RIPA, Page1, BeginA, 0x1111);
  InstallSingleInline(RIPB, Page1, BeginB, 0x2222);
  InstallSingleInline(RIPFail, Page1, BeginFail, 0x3333);

  // 1) FailingRIP != EntryRIP on the same page drops only BeginA, preserves sibling RIPB and separate RIPFail block,
  //    parks BeginA in SMCVariants, and bumps SMCMutationCounts.
  uintptr_t LiveFailing = 0;
  fextl::vector<void*> DeferredFlushes;
  {
    auto WLk = Map.AcquireWriteLock();
    const auto Res = Map.TryInvalidateSingleInlineSMCLocked(RIPA, RIPFail, BeginA, WLk, LiveFailing, DeferredFlushes);
    CHECK(Res == FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::Invalidated);
    CHECK(LiveFailing == BeginFail);
    CHECK_FALSE(Map.BlockList.contains(RIPA));
    CHECK_FALSE(Map.Blocks.contains(BeginA));
    CHECK(Map.BlockList.contains(RIPB));
    CHECK(Map.BlockList.contains(RIPFail));
    CHECK(Map.TotalSMCVariants == 1);
    CHECK(Map.GetSMCMutationCount(RIPA) == 1);
    // Always record Page1 in DroppedCodePages even while siblings remain, so a subsequent
    // exclusive InvalidateBlock of those siblings cannot empty CodePages[Page1] and lose the drop record.
    CHECK(Map.DroppedCodePages.contains(Page1 >> 12));

    // 2) Repeating for the already-invalidated BeginA returns AlreadyGone (even after a newer replacement is installed).
    const auto Res2 = Map.TryInvalidateSingleInlineSMCLocked(RIPA, RIPA, BeginA, WLk, LiveFailing, DeferredFlushes);
    CHECK(Res2 == FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::AlreadyGone);
  }

  // 3) Invalidating the remaining blocks on Page1 empties CodePages[Page1] and records Page1 in DroppedCodePages
  //    so a subsequent InvalidateRange(Page1) still reports HadEntries == true.
  {
    auto WLk = Map.AcquireWriteLock();
    CHECK(Map.TryInvalidateSingleInlineSMCLocked(RIPB, RIPB, BeginB, WLk, LiveFailing, DeferredFlushes) ==
          FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::Invalidated);
    CHECK(Map.TryInvalidateSingleInlineSMCLocked(RIPFail, RIPFail, BeginFail, WLk, LiveFailing, DeferredFlushes) ==
          FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::Invalidated);
    CHECK_FALSE(Map.CodePages.contains(Page1 >> 12));
    CHECK(Map.DroppedCodePages.contains(Page1 >> 12));
  }
  CHECK(Map.InvalidateRange(Page1, 0x1000));
  CHECK_FALSE(Map.InvalidateRange(Page1, 0x1000));

  // 4) Guards: non-InlineSMC, multi-page, multi-entry, and cross-page FailingRIP must return NeedsExclusive untouched.
  {
    auto WLk = Map.AcquireWriteLock();
    // Non-InlineSMC block
    const std::array<uint64_t, 1> Entries {RIPA};
    const std::array<uint64_t, 1> Pages {Page1};
    Map.AddBlockExecutableRange(Entries, Page1, 0x1000, WLk);
    Map.AddBlockMapping(RIPA, Pages, reinterpret_cast<void*>(0x9300'0000ULL), WLk, 0x9300'0000ULL);
    Map.AddBlockRecord(0x9300'0000ULL, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::New);
    CHECK(Map.TryInvalidateSingleInlineSMCLocked(RIPA, RIPA, 0x9300'0000ULL, WLk, LiveFailing, DeferredFlushes) ==
          FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::NeedsExclusive);
    CHECK(Map.BlockList.contains(RIPA));
    Map.Erase(RIPA, WLk, DeferredFlushes);
    Map.Blocks.erase(0x9300'0000ULL);

    // Multi-page InlineSMC block
    const std::array<uint64_t, 2> MultiPages {Page1, Page2};
    Map.AddBlockExecutableRange(Entries, Page1, 0x1000, WLk);
    Map.AddBlockExecutableRange(Entries, Page2, 0x1000, WLk);
    Map.AddBlockMapping(RIPA, MultiPages, reinterpret_cast<void*>(0x9300'0100ULL), WLk, 0x9300'0100ULL);
    Map.AddBlockRecord(0x9300'0100ULL, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIPA);
    CHECK(Map.TryInvalidateSingleInlineSMCLocked(RIPA, RIPA, 0x9300'0100ULL, WLk, LiveFailing, DeferredFlushes) ==
          FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::NeedsExclusive);
    CHECK(Map.BlockList.contains(RIPA));
    Map.Erase(RIPA, WLk, DeferredFlushes);
    Map.Blocks.erase(0x9300'0100ULL);

    // Single-page InlineSMC with FailingRIP on a different page
    Map.AddBlockMapping(RIPA, Pages, reinterpret_cast<void*>(0x9300'0200ULL), WLk, 0x9300'0200ULL);
    Map.AddBlockRecord(0x9300'0200ULL, 0x40, Entries, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIPA);
    CHECK(Map.TryInvalidateSingleInlineSMCLocked(RIPA, Page2 + 0x10, 0x9300'0200ULL, WLk, LiveFailing, DeferredFlushes) ==
          FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::NeedsExclusive);
    CHECK(Map.BlockList.contains(RIPA));
  }
}

TEST_CASE("LookupCache - mixed single-entry and multi-entry InlineSMC page preserves DroppedCodePages across exclusive InvalidateBlock") {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap Map;
  auto CacheT1 = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  auto CacheT2 = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  CacheT1->Shared = &Map;
  CacheT2->Shared = &Map;

  constexpr uint64_t PageP = 0x5500'0000ULL;
  constexpr uint64_t RIPA = PageP + 0x40;
  constexpr uint64_t RIPB1 = PageP + 0x80;
  constexpr uint64_t RIPB2 = PageP + 0xA0;
  constexpr uint64_t BeginA = 0x9400'0000ULL;
  constexpr uint64_t BeginB = 0x9400'0100ULL;
  const std::array<uint64_t, 1> Pages {PageP};

  // Step 1: Page P holds unit A (1-entry InlineSMC, cached on T1 and T2) and unit B (2-entry InlineSMC on Page P).
  {
    auto WLk = Map.AcquireWriteLock();
    const std::array<uint64_t, 1> EntriesA {RIPA};
    Map.AddBlockExecutableRange(EntriesA, PageP, 0x1000, WLk);
    Map.AddBlockMapping(RIPA, Pages, reinterpret_cast<void*>(BeginA), WLk, BeginA);
    fextl::vector<FEXCore::GuestToHostMap::ValidateSpan> SpansA {{0, 6, 0x1234'5678U}};
    Map.AddBlockRecord(BeginA, 0x40, EntriesA, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIPA, std::move(SpansA));

    const std::array<uint64_t, 2> EntriesB {RIPB1, RIPB2};
    Map.AddBlockExecutableRange(EntriesB, PageP, 0x1000, WLk);
    Map.AddBlockMapping(RIPB1, Pages, reinterpret_cast<void*>(BeginB), WLk, BeginB);
    Map.AddBlockMapping(RIPB2, Pages, reinterpret_cast<void*>(BeginB + 0x20), WLk, BeginB);
    Map.AddBlockRecord(BeginB, 0x60, EntriesB, WLk, FEXCore::GuestToHostMap::BlockOrigin::InlineSMC, RIPB1);

    CacheT1->CacheBlockMappingNoLock(RIPA, Pages, BeginA, true);
    CacheT2->CacheBlockMappingNoLock(RIPA, Pages, BeginA, true);
    CacheT1->CacheBlockMappingNoLock(RIPB1, Pages, BeginB, true);
    CacheT1->CacheBlockMappingNoLock(RIPB2, Pages, BeginB + 0x20, true);
    CacheT2->CacheBlockMappingNoLock(RIPB1, Pages, BeginB, true);
    CacheT2->CacheBlockMappingNoLock(RIPB2, Pages, BeginB + 0x20, true);
  }
  CHECK(L1Contains(*CacheT1, RIPA, BeginA));
  CHECK(L1Contains(*CacheT2, RIPA, BeginA));
  CHECK_FALSE(Map.DroppedCodePages.contains(PageP >> 12));

  // Step 2: Unit A mutates -> T1 drops A via shared path (cleans only T1; B stays in CodePages[P],
  //         so PageP must still be recorded in DroppedCodePages right away).
  uintptr_t LiveFailing = 0;
  fextl::vector<void*> DeferredFlushes;
  {
    auto WLk = Map.AcquireWriteLock();
    CHECK(Map.TryInvalidateSingleInlineSMCLocked(RIPA, RIPA, BeginA, WLk, LiveFailing, DeferredFlushes) ==
          FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::Invalidated);
    CHECK(Map.CodePages.contains(PageP >> 12));
    CHECK(Map.DroppedCodePages.contains(PageP >> 12));
  }
  CacheT1->DropStaleCacheEntry(RIPA, 0);
  CHECK_FALSE(L1Contains(*CacheT1, RIPA));
  CHECK(L1Contains(*CacheT2, RIPA, BeginA));

  // Step 3: Unit B mutates -> B has 2 entries so it rejects the shared fast path and uses exclusive
  //         InvalidateBlock, emptying CodePages[P] and cleaning only B's entries on T1 & T2.
  {
    auto WLk = Map.AcquireWriteLock();
    CHECK(Map.TryInvalidateSingleInlineSMCLocked(RIPB1, RIPB1, BeginB, WLk, LiveFailing, DeferredFlushes) ==
          FEXCore::GuestToHostMap::SingleInlineSMCInvalidateResult::NeedsExclusive);
  }
  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  CHECK(Map.InvalidateBlock(RIPB1, RIPB1, DroppedEntries, DroppedPages, BeginB));
  CHECK(CacheT1->InvalidateCacheEntries(DroppedEntries, DroppedPages));
  CHECK(CacheT2->InvalidateCacheEntries(DroppedEntries, DroppedPages));
  CHECK_FALSE(Map.CodePages.contains(PageP >> 12));
  CHECK(Map.DroppedCodePages.contains(PageP >> 12));
  // T2 still retains stale A in L1/L2 because Step 2 skipped T2 and Step 3 only dropped B's entries.
  CHECK(L1Contains(*CacheT2, RIPA, BeginA));
  CHECK_FALSE(L1Contains(*CacheT2, RIPB1));
  CHECK_FALSE(L1Contains(*CacheT2, RIPB2));

  // Step 4: Page P is protected or unmapped -> InvalidateRange(P) must return true via DroppedCodePages,
  //         triggering per-thread cache range invalidation that clears T2's stale L1/L2 entry for A.
  const bool HadEntries = Map.InvalidateRange(PageP, 0x1000);
  CHECK(HadEntries);
  if (HadEntries) {
    (void)CacheT1->InvalidateCacheRange(PageP, 0x1000);
    CHECK(CacheT2->InvalidateCacheRange(PageP, 0x1000));
  }
  CHECK_FALSE(L1Contains(*CacheT2, RIPA));
  CHECK_FALSE(Map.DroppedCodePages.contains(PageP >> 12));
  CHECK_FALSE(Map.InvalidateRange(PageP, 0x1000));

  CacheT1.reset();
  CacheT2.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("HotSMCMutationTracker - scales past 16K without Bloom saturation, persists across Retire(), and purges on InvalidateRange") {
  auto SharedTracker = fextl::make_shared<FEXCore::HotSMCMutationTracker>();
  FEXCore::GuestToHostMap Gen1 {SharedTracker};
  FEXCore::GuestToHostMap Gen2 {SharedTracker};

  constexpr uint64_t BaseAddr = 0x6000'0000ULL;
  constexpr size_t NumRIPs = 24'000; // Exceeds legacy 16,384 lockout cap

  // Mutate 24,000 distinct RIPs twice each: every single RIP (including >16,384) must graduate.
  {
    auto WLk = Gen1.AcquireWriteLock();
    for (size_t i = 0; i < NumRIPs; ++i) {
      const uint64_t RIP = BaseAddr + i * 0x10ULL;
      Gen1.RecordSMCMutationLocked(RIP, WLk);
      Gen1.RecordSMCMutationLocked(RIP, WLk);
    }
  }

  CHECK(Gen1.IsHotMutatedSMCRIP(BaseAddr));
  CHECK(Gen1.IsHotMutatedSMCRIP(BaseAddr + (NumRIPs - 1) * 0x10ULL));
  CHECK(Gen2.IsHotMutatedSMCRIP(BaseAddr + (NumRIPs - 1) * 0x10ULL));

  // Verify the 256 KiB HotSMCMutationTracker Bloom filter is NOT saturated after 24K hot RIPs.
  // With 2,097,152 bits and k=2, expected FP rate at 24K entries is ~0.05%; assert < 2%.
  size_t FalsePositives = 0;
  constexpr size_t ProbeCount = 4096;
  for (size_t i = 0; i < ProbeCount; ++i) {
    const uint64_t UnrelatedRIP = 0x7000'0000ULL + i * 0x10ULL;
    if (Gen1.MayHaveHotMutatedSMCRIP(UnrelatedRIP)) {
      ++FalsePositives;
    }
    CHECK_FALSE(Gen1.IsHotMutatedSMCRIP(UnrelatedRIP));
  }
  CHECK(FalsePositives < ProbeCount / 50);

  // Retiring Gen1 MUST NOT clear the process-wide HotSMCMutationTracker.
  {
    auto WLk = Gen1.AcquireWriteLock();
    (void)Gen1.Retire(WLk);
  }
  CHECK(Gen2.IsHotMutatedSMCRIP(BaseAddr));
  CHECK(Gen2.IsHotMutatedSMCRIP(BaseAddr + (NumRIPs - 1) * 0x10ULL));

  // InvalidateRange must purge exact pages even when RIPs are not present in CodePages / SMCVariantCodePages.
  const uint64_t FirstPage = BaseAddr;
  const uint64_t SecondPage = BaseAddr + 0x1000ULL;
  Gen2.InvalidateRange(FirstPage, 0x1000);
  CHECK_FALSE(Gen2.IsHotMutatedSMCRIP(FirstPage));
  CHECK_FALSE(Gen2.IsHotMutatedSMCRIP(FirstPage + 0xFF0ULL));
  CHECK(Gen2.GetSMCMutationCount(FirstPage) == 0);
  CHECK(Gen2.IsHotMutatedSMCRIP(SecondPage));

  // ClearCache purges the entire tracker cleanly.
  {
    auto WLk = Gen2.AcquireWriteLock();
    Gen2.ClearCache(WLk);
  }
  CHECK_FALSE(Gen2.IsHotMutatedSMCRIP(SecondPage));
  CHECK_FALSE(Gen2.MayHaveHotMutatedSMCRIP(SecondPage));
  CHECK(SharedTracker->TrackedCount.load(std::memory_order_acquire) == 0);
}

TEST_CASE("GuestToHostMap - SMCVariants scales past 16K with non-saturated Bloom and EraseSMCVariantsForRIPLocked prunes cleanly") {
  FEXCore::GuestToHostMap Map;
  constexpr uint64_t BasePage = 0x6400'0000ULL;
  constexpr size_t NumRIPs = 20'000; // Exceeds legacy 16,384 cap

  {
    auto WLk = Map.AcquireWriteLock();
    for (size_t i = 0; i < NumRIPs; ++i) {
      const uint64_t Page = BasePage + (i / 16) * 0x1000ULL;
      const uint64_t RIP = Page + (i % 16) * 0x10ULL;
      const uint64_t Begin = 0xA000'0000ULL + i * 0x40ULL;
      FEXCore::GuestToHostMap::BlockRecord Rec {
        .Size = 0x20,
        .Entries = {RIP},
        .Origin = FEXCore::GuestToHostMap::BlockOrigin::InlineSMC,
        .UnitEntryRIP = RIP,
        .ValidateSpans = {{0, 4, static_cast<uint32_t>(i + 1)}},
        .HasLiveSMCCandidate = true,
      };
      Map.ParkSMCVariantLocked(Begin, Rec, Begin, Page, WLk);
    }
  }

  CHECK(Map.TotalSMCVariants == NumRIPs);
  CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == NumRIPs);
  CHECK(Map.MayHaveSMCVariant(BasePage));
  CHECK(Map.MayHaveSMCVariant(BasePage + ((NumRIPs - 1) / 16) * 0x1000ULL + ((NumRIPs - 1) % 16) * 0x10ULL));

  // With 64 KiB (524,288 bits) and k=2, expected FP rate at 20K RIPs is ~0.5%; assert < 5%.
  size_t FalsePositives = 0;
  constexpr size_t ProbeCount = 4096;
  for (size_t i = 0; i < ProbeCount; ++i) {
    const uint64_t UnrelatedRIP = 0x7800'0000ULL + i * 0x10ULL;
    if (Map.MayHaveSMCVariant(UnrelatedRIP)) {
      ++FalsePositives;
    }
  }
  CHECK(FalsePositives < ProbeCount / 20);

  // EraseSMCVariantsForRIPLocked removes a graduated RIP's parked variants and updates totals + page index.
  {
    auto WLk = Map.AcquireWriteLock();
    Map.EraseSMCVariantsForRIPLocked(BasePage, WLk);
    CHECK_FALSE(Map.SMCVariants.contains(BasePage));
    CHECK(Map.TotalSMCVariants == NumRIPs - 1);
    CHECK(Map.TotalSMCVariantsAtomic.load(std::memory_order_acquire) == NumRIPs - 1);
    // Erasing the remaining 15 RIPs on BasePage should remove BasePage from SMCVariantCodePages.
    for (size_t j = 1; j < 16; ++j) {
      Map.EraseSMCVariantsForRIPLocked(BasePage + j * 0x10ULL, WLk);
    }
    CHECK_FALSE(Map.SMCVariantCodePages.contains(BasePage >> 12));
    CHECK(Map.TotalSMCVariants == NumRIPs - 16);
  }
}

TEST_CASE("HotSMCMutationTracker - concurrent mutations, range invalidations, and lock-free MayBeHot/IsHot queries") {
  auto Tracker = fextl::make_shared<FEXCore::HotSMCMutationTracker>();
  constexpr uint64_t BasePage = 0x6800'0000ULL;
  constexpr size_t NumPages = 8;
  constexpr size_t NumWorkers = 6;

  std::atomic<bool> Stop {false};
  std::latch Ready {static_cast<ptrdiff_t>(NumWorkers + 1)};
  std::vector<std::thread> Threads;

  for (size_t w = 0; w < NumWorkers; ++w) {
    Threads.emplace_back([&, w]() {
      Ready.count_down();
      Ready.wait();
      for (uint64_t iter = 0; iter < 500 && !Stop.load(std::memory_order_relaxed); ++iter) {
        const uint64_t RIP = BasePage + ((w + iter) % NumPages) * 0x1000ULL + (w * 0x20ULL);
        Tracker->RecordMutation(RIP);
        (void)Tracker->MayBeHot(RIP);
        (void)Tracker->IsHot(RIP);
        (void)Tracker->GetMutationCount(RIP);
      }
    });
  }

  Threads.emplace_back([&]() {
    Ready.count_down();
    Ready.wait();
    for (uint64_t round = 0; round < 80; ++round) {
      const uint64_t Page = BasePage + (round % NumPages) * 0x1000ULL;
      Tracker->InvalidateRange(Page, 0x1000);
      if ((round % 25) == 24) {
        Tracker->Clear();
      }
    }
    Stop.store(true, std::memory_order_relaxed);
  });

  for (auto& T : Threads) {
    T.join();
  }

  Tracker->Clear();
  CHECK(Tracker->TrackedCount.load(std::memory_order_acquire) == 0);
  CHECK_FALSE(Tracker->HasHotRIPs.load(std::memory_order_acquire));
}

TEST_CASE("GuestToHostMap - BlockEntry 32-byte layout, move semantics, and multi-page integrity") {
  static_assert(sizeof(FEXCore::GuestToHostMap::BlockEntry) == 32);

  using BlockEntry = FEXCore::GuestToHostMap::BlockEntry;

  // 0-page and 1-page entries store pages inline with zero heap allocation.
  {
    BlockEntry Empty(0x1000, {}, 0x1000);
    CHECK(Empty.CodePages().empty());

    const std::array<uint64_t, 1> SinglePage {0x2000'0000ULL};
    BlockEntry One(0x1100, SinglePage, 0x1100, true);
    REQUIRE(One.CodePages().size() == 1);
    CHECK(One.CodePages()[0] == 0x2000'0000ULL);
    CHECK(One.Counted);

    BlockEntry MovedOne(std::move(One));
    REQUIRE(MovedOne.CodePages().size() == 1);
    CHECK(MovedOne.CodePages()[0] == 0x2000'0000ULL);
    CHECK(MovedOne.HostCode == 0x1100);
    CHECK(MovedOne.Counted);
  }

  // Multi-page entry transfers ownership cleanly across move ctor, move assign, self-move, and overwrite.
  {
    const std::array<uint64_t, 5> MultiPages {0x3000'0000ULL, 0x3000'1000ULL, 0x3000'2000ULL, 0x3000'3000ULL, 0x3000'4000ULL};
    const std::array<uint64_t, 1> SinglePage {0x3100'0000ULL};

    BlockEntry A(0x2000, MultiPages, 0x2000);
    A.MarkUsed();
    REQUIRE(A.CodePages().size() == 5);
    CHECK(A.CodePages()[0] == 0x3000'0000ULL);
    CHECK(A.CodePages()[4] == 0x3000'4000ULL);
    CHECK(A.Used == 1);

    BlockEntry B(std::move(A));
    CHECK(A.CodePages().empty());
    REQUIRE(B.CodePages().size() == 5);
    CHECK(B.CodePages()[2] == 0x3000'2000ULL);
    CHECK(B.Used == 1);

    // Move-assign multi-page over inline entry, then self-move, then inline over multi-page.
    BlockEntry C(0x2100, SinglePage, 0x2100);
    C = std::move(B);
    CHECK(B.CodePages().empty());
    REQUIRE(C.CodePages().size() == 5);
    CHECK(C.CodePages()[4] == 0x3000'4000ULL);

    BlockEntry* SelfPtr = &C;
    C = std::move(*SelfPtr);
    REQUIRE(C.CodePages().size() == 5);
    CHECK(C.CodePages()[1] == 0x3000'1000ULL);

    BlockEntry D(0x2200, SinglePage, 0x2200);
    C = std::move(D);
    REQUIRE(C.CodePages().size() == 1);
    CHECK(C.CodePages()[0] == 0x3100'0000ULL);
    CHECK(C.HostCode == 0x2200);
  }

  // Rehash/erase inside GuestToHostMap::BlockList preserves inline and multi-page spans.
  FEXCore::GuestToHostMap Map;
  {
    auto WLk = Map.AcquireWriteLock();
    for (uint64_t i = 0; i < 64; ++i) {
      const uint64_t Base = 0x4000'0000ULL + (i << 14);
      if ((i & 1) == 0) {
        const std::array<uint64_t, 1> Pages {Base};
        Map.AddBlockMapping(Base + 0x10, Pages, reinterpret_cast<void*>(0x8000'0000ULL + i * 0x40), WLk, 0x8000'0000ULL + i * 0x40);
      } else {
        const std::array<uint64_t, 3> Pages {Base, Base + 0x1000ULL, Base + 0x2000ULL};
        Map.AddBlockMapping(Base + 0x20, Pages, reinterpret_cast<void*>(0x8000'0000ULL + i * 0x40), WLk, 0x8000'0000ULL + i * 0x40);
      }
    }
  }
  {
    auto RLk = Map.AcquireReadLock();
    for (uint64_t i = 0; i < 64; ++i) {
      const uint64_t Base = 0x4000'0000ULL + (i << 14);
      const auto* E = Map.FindBlock((i & 1) == 0 ? (Base + 0x10) : (Base + 0x20), RLk);
      REQUIRE(E != nullptr);
      CHECK(E->HostCode == 0x8000'0000ULL + i * 0x40);
      if ((i & 1) == 0) {
        REQUIRE(E->CodePages().size() == 1);
        CHECK(E->CodePages()[0] == Base);
      } else {
        REQUIRE(E->CodePages().size() == 3);
        CHECK(E->CodePages()[0] == Base);
        CHECK(E->CodePages()[2] == Base + 0x2000ULL);
      }
    }
  }
}
