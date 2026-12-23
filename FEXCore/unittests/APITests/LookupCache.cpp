// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"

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
    CHECK(Set->Ways[1].GuestCode != GuestA);
  }

  Cache.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("LookupCache - Address 0 doesn't find an entry that was invalidated") {
  FEXCore::Config::Initialize();
  FEXCore::Config::Load();
  auto CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
  OvercommitHandler Handler;
  CTX->SetSyscallHandler(&Handler);

  FEXCore::GuestToHostMap Map;
  auto Cache = std::make_unique<FEXCore::LookupCache>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  Cache->Shared = &Map;

  // Two addresses that belong in the same set as 0.
  const uint64_t SetMask = Cache->GetScaledL1PointerMask() >> FEXCore::ilog2(sizeof(FEXCore::LookupCache::L1Set));
  const uint64_t GuestA = (SetMask + 1) << FEXCore::LookupCache::L1_HASH_SHIFT;
  const uint64_t GuestB = GuestA * 2;
  REQUIRE((FEXCore::LookupCache::HashL1Index(GuestA) & SetMask) == 0);
  REQUIRE((FEXCore::LookupCache::HashL1Index(GuestB) & SetMask) == 0);
  REQUIRE((FEXCore::LookupCache::HashL1Index(1) & SetMask) != 0);
  auto* Set = reinterpret_cast<FEXCore::LookupCache::L1Set*>(Cache->GetL1Pointer());

  {
    auto WLk = Cache->AcquireWriteLock();
    const std::array<uint64_t, 1> PageA {GuestA};
    const std::array<uint64_t, 1> PageB {GuestB};
    Cache->AddBlockMapping(GuestA, PageA, reinterpret_cast<void*>(0x1111'0000ULL), WLk);
    Cache->AddBlockMapping(GuestB, PageB, reinterpret_cast<void*>(0x2222'0000ULL), WLk);
    Cache->InvalidateCache(GuestA, WLk);
    Cache->InvalidateCache(GuestB, WLk);
    for (const auto& Way : Set->Ways) {
      CHECK((Way.GuestCode != 0 || Way.HostCode == 0));
      CHECK(Way.GuestCode != GuestA);
      CHECK(Way.GuestCode != GuestB);
    }

    // The set still works.
    Cache->AddBlockMapping(GuestA, PageA, reinterpret_cast<void*>(0x3333'0000ULL), WLk);
    CHECK(Set->Ways[0].GuestCode == GuestA);
    CHECK(Set->Ways[0].HostCode == 0x3333'0000ULL);
  }

  Cache.reset();
  CTX.reset();
  FEXCore::Config::Shutdown();
}
