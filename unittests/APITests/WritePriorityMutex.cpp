// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"
#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/WritePriorityMutex.h>

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};
} // namespace

TEST_CASE("WritePriorityMutex - cache-line isolation on ContextImpl and GuestToHostMap") {
  static_assert(alignof(FEXCore::Context::ContextImpl) >= 128);
  static_assert(alignof(FEXCore::GuestToHostMap) >= 128);

  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();

  auto Ctx = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(Ctx.get());
  const auto CodeInvAddr = reinterpret_cast<uintptr_t>(&Impl->CodeInvalidationMutex);
  const auto EntryLocksAddr = reinterpret_cast<uintptr_t>(&Impl->EntryCompileLocks);
  CHECK(CodeInvAddr % 128 == 0);
  CHECK(EntryLocksAddr % 128 == 0);
  CHECK(EntryLocksAddr - CodeInvAddr >= 128);

  auto Map = fextl::make_unique<FEXCore::GuestToHostMap>();
  const auto MapLockAddr = reinterpret_cast<uintptr_t>(&Map->Lock);
  const auto BlockLinksAddr = reinterpret_cast<uintptr_t>(&Map->BlockLinks_mbr);
  CHECK(MapLockAddr % 128 == 0);
  CHECK(BlockLinksAddr % 128 == 0);
  CHECK(BlockLinksAddr - MapLockAddr >= 128);

  Ctx.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("WritePriorityMutex - try_lock_shared succeeds under reader-reader contention") {
  FEXCore::Utils::WritePriorityMutex::Mutex Mutex;
  std::atomic<bool> Start {false};
  std::atomic<uint64_t> TotalAttempts {0};
  std::atomic<uint64_t> TotalFailures {0};

  constexpr unsigned NumThreads = 8;
  constexpr uint64_t Iterations = 50000;

  std::vector<std::thread> Threads;
  Threads.reserve(NumThreads);
  for (unsigned t = 0; t < NumThreads; ++t) {
    Threads.emplace_back([&] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      uint64_t Failures = 0;
      for (uint64_t i = 0; i < Iterations; ++i) {
        // Alternate both shared try-lock paths.
        if (i & 1) {
          if (Mutex.TryLockSharedNoFP()) {
            Mutex.UnlockSharedNoFP();
          } else {
            ++Failures;
          }
        } else if (Mutex.try_lock_shared()) {
          Mutex.unlock_shared();
        } else {
          ++Failures;
        }
      }
      TotalAttempts.fetch_add(Iterations, std::memory_order_relaxed);
      TotalFailures.fetch_add(Failures, std::memory_order_relaxed);
    });
  }

  Start.store(true, std::memory_order_release);
  for (auto& Thread : Threads) {
    Thread.join();
  }

  // Without a writer, losing a CAS to another reader must never fail a shared try-lock.
  CHECK(TotalAttempts.load() == NumThreads * Iterations);
  CHECK(TotalFailures.load() == 0);
}

TEST_CASE("WritePriorityMutex - writer priority blocks try_lock_shared and TryLockSharedNoFP") {
  FEXCore::Utils::WritePriorityMutex::Mutex Mutex;

  // Held exclusively: both shared try-locks fail immediately.
  Mutex.lock();
  CHECK_FALSE(Mutex.try_lock_shared());
  CHECK_FALSE(Mutex.TryLockSharedNoFP());
  Mutex.unlock();

  // Hold shared, spawn a waiting writer, verify new readers are blocked once writer registers.
  Mutex.lock_shared();
  std::atomic<bool> WriterAcquired {false};
  std::thread Writer([&] {
    Mutex.lock();
    WriterAcquired.store(true, std::memory_order_release);
    Mutex.unlock();
  });

  // Spin until writer sets WRITE_WAITER_COUNT_MASK (which causes try_lock_shared to return false).
  bool SawWriterPriority = false;
  for (int i = 0; i < 1000000; ++i) {
    if (!Mutex.try_lock_shared()) {
      SawWriterPriority = true;
      break;
    }
    Mutex.unlock_shared();
    std::this_thread::yield();
  }
  CHECK(SawWriterPriority);
  CHECK_FALSE(Mutex.TryLockSharedNoFP());
  CHECK_FALSE(WriterAcquired.load(std::memory_order_acquire));

  Mutex.unlock_shared();
  Writer.join();
  CHECK(WriterAcquired.load(std::memory_order_acquire));

  // Once writer releases, shared try-locks succeed again.
  CHECK(Mutex.try_lock_shared());
  Mutex.unlock_shared();
  CHECK(Mutex.TryLockSharedNoFP());
  Mutex.UnlockSharedNoFP();
}

TEST_CASE("WritePriorityMutex - concurrent readers and writers preserve mutual exclusion") {
  FEXCore::Utils::WritePriorityMutex::Mutex Mutex;
  std::atomic<int> ActiveReaders {0};
  std::atomic<int> ActiveWriters {0};
  std::atomic<uint64_t> Violations {0};
  std::atomic<uint64_t> SharedData {0};
  std::atomic<bool> Start {false};

  constexpr unsigned NumReaders = 6;
  constexpr unsigned NumWriters = 2;
  constexpr uint64_t ReaderIters = 20000;
  constexpr uint64_t WriterIters = 2000;

  std::vector<std::thread> Threads;
  for (unsigned r = 0; r < NumReaders; ++r) {
    Threads.emplace_back([&, r] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (uint64_t i = 0; i < ReaderIters; ++i) {
        if ((i + r) % 3 == 0 && Mutex.TryLockSharedNoFP()) {
          ActiveReaders.fetch_add(1, std::memory_order_acq_rel);
          if (ActiveWriters.load(std::memory_order_acquire) != 0) {
            Violations.fetch_add(1, std::memory_order_relaxed);
          }
          (void)SharedData.load(std::memory_order_relaxed);
          ActiveReaders.fetch_sub(1, std::memory_order_acq_rel);
          Mutex.UnlockSharedNoFP();
        } else {
          Mutex.lock_shared();
          ActiveReaders.fetch_add(1, std::memory_order_acq_rel);
          if (ActiveWriters.load(std::memory_order_acquire) != 0) {
            Violations.fetch_add(1, std::memory_order_relaxed);
          }
          (void)SharedData.load(std::memory_order_relaxed);
          ActiveReaders.fetch_sub(1, std::memory_order_acq_rel);
          Mutex.unlock_shared();
        }
      }
    });
  }

  for (unsigned w = 0; w < NumWriters; ++w) {
    Threads.emplace_back([&] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (uint64_t i = 0; i < WriterIters; ++i) {
        Mutex.lock();
        const int PrevWriters = ActiveWriters.fetch_add(1, std::memory_order_acq_rel);
        if (PrevWriters != 0 || ActiveReaders.load(std::memory_order_acquire) != 0) {
          Violations.fetch_add(1, std::memory_order_relaxed);
        }
        SharedData.fetch_add(1, std::memory_order_relaxed);
        ActiveWriters.fetch_sub(1, std::memory_order_acq_rel);
        Mutex.unlock();
      }
    });
  }

  Start.store(true, std::memory_order_release);
  for (auto& Thread : Threads) {
    Thread.join();
  }

  CHECK(Violations.load() == 0);
  CHECK(SharedData.load() == NumWriters * WriterIters);
  CHECK(ActiveReaders.load() == 0);
  CHECK(ActiveWriters.load() == 0);
}

TEST_CASE("LookupCache - batched GuestToHostMap write lock registers and invalidates block") {
  auto Map = fextl::make_unique<FEXCore::GuestToHostMap>();
  const std::array<uint64_t, 2> Pages {0x10000, 0x11000};
  const std::array<uint64_t, 2> Entries {0x10000, 0x11020};
  constexpr uint64_t BlockBegin = 0x500000;

  {
    auto WriteLock = Map->AcquireWriteLock();
    for (auto Page : Pages) {
      Map->AddBlockExecutableRange(Entries, Page, FEXCore::Utils::FEX_PAGE_SIZE, WriteLock);
    }
    Map->AddBlockMapping(Entries[0], Pages, reinterpret_cast<void*>(BlockBegin), WriteLock, BlockBegin);
    Map->AddBlockMapping(Entries[1], Pages, reinterpret_cast<void*>(BlockBegin + 0x40), WriteLock, BlockBegin);
    Map->AddBlockRecord(BlockBegin, 0x80, Entries, WriteLock);
  }

  {
    auto ReadLock = Map->AcquireReadLock();
    CHECK(Map->HasCodePage(Pages[0], ReadLock));
    CHECK(Map->HasCodePage(Pages[1], ReadLock));
    const auto* Entry0 = Map->FindBlock(Entries[0], ReadLock);
    const auto* Entry1 = Map->FindBlock(Entries[1], ReadLock);
    REQUIRE(Entry0 != nullptr);
    REQUIRE(Entry1 != nullptr);
    CHECK(Entry0->HostCode == BlockBegin);
    CHECK(Entry1->HostCode == BlockBegin + 0x40);
  }

  CHECK(Map->InvalidateRange(Pages[0], FEXCore::Utils::FEX_PAGE_SIZE));
  CHECK_FALSE(Map->InvalidateRange(0x20000, FEXCore::Utils::FEX_PAGE_SIZE));
  {
    auto ReadLock = Map->AcquireReadLock();
    CHECK_FALSE(Map->HasCodePage(Pages[0], ReadLock));
    CHECK(Map->FindBlock(Entries[0], ReadLock) == nullptr);
    CHECK(Map->FindBlock(Entries[1], ReadLock) == nullptr);
  }
}

TEST_CASE("WritePriorityMutex - UnlockSharedNoFPNeedsWake defers writer wakeup cleanly") {
  FEXCore::Utils::WritePriorityMutex::Mutex Mutex;

  // Uncontended reader unlock needs no writer wakeup.
  REQUIRE(Mutex.TryLockSharedNoFP());
  CHECK_FALSE(Mutex.UnlockSharedNoFPNeedsWake());

  // With a blocked writer waiting, the final NoFP reader reports NeedsWake and WakeWriterAfterNoFP unblocks it.
  REQUIRE(Mutex.TryLockSharedNoFP());
  std::atomic<bool> WriterAcquired {false};
  std::thread Writer([&] {
    Mutex.lock();
    WriterAcquired.store(true, std::memory_order_release);
    Mutex.unlock();
  });

  bool SawWriterWaiting = false;
  for (int i = 0; i < 1000000; ++i) {
    if (!Mutex.TryLockSharedNoFP()) {
      SawWriterWaiting = true;
      break;
    }
    if (Mutex.UnlockSharedNoFPNeedsWake()) {
      Mutex.WakeWriterAfterNoFP();
    }
    std::this_thread::yield();
  }
  CHECK(SawWriterWaiting);
  CHECK_FALSE(WriterAcquired.load(std::memory_order_acquire));

  const bool NeedsWake = Mutex.UnlockSharedNoFPNeedsWake();
  CHECK(NeedsWake);
  Mutex.WakeWriterAfterNoFP();

  Writer.join();
  CHECK(WriterAcquired.load(std::memory_order_acquire));
}

TEST_CASE("WritePriorityMutex - TryLockSharedNoFP deferred wake stress under concurrent readers and writers") {
  FEXCore::Utils::WritePriorityMutex::Mutex Mutex;
  std::atomic<int> ActiveReaders {0};
  std::atomic<int> ActiveWriters {0};
  std::atomic<uint64_t> Violations {0};
  std::atomic<uint64_t> SharedData {0};
  std::atomic<uint64_t> DeferredUndoWakes {0};
  std::atomic<bool> Start {false};

  constexpr unsigned NumReaders = 6;
  constexpr unsigned NumWriters = 2;
  constexpr uint64_t ReaderIters = 25000;
  constexpr uint64_t WriterIters = 2500;

  std::vector<std::thread> Threads;
  for (unsigned r = 0; r < NumReaders; ++r) {
    Threads.emplace_back([&, r] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (uint64_t i = 0; i < ReaderIters; ++i) {
        if ((i + r) % 2 == 0) {
          bool WakeOnUndo = false;
          if (Mutex.TryLockSharedNoFP(&WakeOnUndo)) {
            ActiveReaders.fetch_add(1, std::memory_order_acq_rel);
            if (ActiveWriters.load(std::memory_order_acquire) != 0) {
              Violations.fetch_add(1, std::memory_order_relaxed);
            }
            (void)SharedData.load(std::memory_order_relaxed);
            ActiveReaders.fetch_sub(1, std::memory_order_acq_rel);
            if (Mutex.UnlockSharedNoFPNeedsWake()) {
              Mutex.WakeWriterAfterNoFP();
            }
          } else if (WakeOnUndo) {
            DeferredUndoWakes.fetch_add(1, std::memory_order_relaxed);
            Mutex.WakeWriterAfterNoFP();
          }
        } else if (Mutex.try_lock_shared()) {
          ActiveReaders.fetch_add(1, std::memory_order_acq_rel);
          if (ActiveWriters.load(std::memory_order_acquire) != 0) {
            Violations.fetch_add(1, std::memory_order_relaxed);
          }
          (void)SharedData.load(std::memory_order_relaxed);
          ActiveReaders.fetch_sub(1, std::memory_order_acq_rel);
          Mutex.unlock_shared();
        } else {
          Mutex.lock_shared();
          ActiveReaders.fetch_add(1, std::memory_order_acq_rel);
          if (ActiveWriters.load(std::memory_order_acquire) != 0) {
            Violations.fetch_add(1, std::memory_order_relaxed);
          }
          (void)SharedData.load(std::memory_order_relaxed);
          ActiveReaders.fetch_sub(1, std::memory_order_acq_rel);
          Mutex.unlock_shared();
        }
      }
    });
  }

  for (unsigned w = 0; w < NumWriters; ++w) {
    Threads.emplace_back([&] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (uint64_t i = 0; i < WriterIters; ++i) {
        Mutex.lock();
        const int PrevWriters = ActiveWriters.fetch_add(1, std::memory_order_acq_rel);
        if (PrevWriters != 0 || ActiveReaders.load(std::memory_order_acquire) != 0) {
          Violations.fetch_add(1, std::memory_order_relaxed);
        }
        SharedData.fetch_add(1, std::memory_order_relaxed);
        ActiveWriters.fetch_sub(1, std::memory_order_acq_rel);
        Mutex.unlock();
      }
    });
  }

  Start.store(true, std::memory_order_release);
  for (auto& Thread : Threads) {
    Thread.join();
  }

  CHECK(Violations.load() == 0);
  CHECK(SharedData.load() == NumWriters * WriterIters);
  CHECK(ActiveReaders.load() == 0);
  CHECK(ActiveWriters.load() == 0);
}

TEST_CASE("LookupCache - TryFindBlockNoFP validates inline and multi-page blocks without leaking lock") {
  class DummySignalDelegator final : public FEXCore::SignalDelegator {};
  class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return {0, 0, false};
    }
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
  };

  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");

  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  auto Ctx = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
  Ctx->SetSignalDelegator(&SignalDelegation);
  Ctx->SetSyscallHandler(&SyscallHandler);
  REQUIRE(Ctx->InitCore());

  auto* Thread = Ctx->CreateThread();
  REQUIRE(Thread != nullptr);
  auto& Cache = *Thread->LookupCache;
  auto& Map = *Cache.Shared;

  // Register a 2-page block (<= 4 inline copy fast path) and a 5-page block (> 4 overflow path).
  const std::array<uint64_t, 2> SmallPages {0x400000, 0x401000};
  const std::array<uint64_t, 5> LargePages {0x500000, 0x501000, 0x502000, 0x503000, 0x504000};
  constexpr uint64_t SmallGuest = 0x400010;
  constexpr uint64_t SmallHost = 0x7000'1000;
  constexpr uint64_t LargeGuest = 0x500020;
  constexpr uint64_t LargeHost = 0x7000'2000;

  {
    auto WriteLk = Map.AcquireWriteLock();
    Map.AddBlockMapping(SmallGuest, SmallPages, reinterpret_cast<void*>(SmallHost), WriteLk, SmallHost);
    Map.AddBlockMapping(LargeGuest, LargePages, reinterpret_cast<void*>(LargeHost), WriteLk, LargeHost);
  }

  // First-time blocks not yet in thread-local CachedCodePages must return 0 (no heap alloc in NoFP)
  // and must release Map.Lock cleanly.
  bool WakeLock = false;
  CHECK(Cache.LookupL1(SmallGuest) == 0);
  CHECK(Cache.TryFindBlockNoFP(Thread, SmallGuest, &WakeLock) == 0);
  CHECK_FALSE(WakeLock);
  CHECK(Cache.TryFindBlockNoFP(Thread, LargeGuest, &WakeLock) == 0);
  CHECK_FALSE(WakeLock);

  // Verify Map.Lock is not leaked by acquiring exclusive write lock.
  {
    auto WriteLk = Map.AcquireWriteLock();
  }

  // Populate thread-local CachedCodePages via FindBlock, then clear L1 and test TryFindBlockNoFP L3 hit + L1 refill.
  CHECK(Cache.FindBlock(Thread, SmallGuest) == SmallHost);
  CHECK(Cache.FindBlock(Thread, LargeGuest) == LargeHost);
  CHECK(Cache.LookupL1(SmallGuest) == SmallHost);
  CHECK(Cache.LookupL1(LargeGuest) == LargeHost);

  const size_t NumL1Sets = Cache.GetScaledL1PointerMask() / sizeof(FEXCore::LookupCache::L1Set) + 1;
  FEXCore::LookupCache::ClearL1Table(reinterpret_cast<FEXCore::LookupCache::L1Set*>(Cache.GetL1Pointer()), NumL1Sets);
  CHECK(Cache.LookupL1(SmallGuest) == 0);
  CHECK(Cache.LookupL1(LargeGuest) == 0);

  CHECK(Cache.TryFindBlockNoFP(Thread, SmallGuest, &WakeLock) == SmallHost);
  CHECK_FALSE(WakeLock);
  CHECK(Cache.LookupL1(SmallGuest) == SmallHost);

  CHECK(Cache.TryFindBlockNoFP(Thread, LargeGuest, &WakeLock) == LargeHost);
  CHECK_FALSE(WakeLock);
  CHECK(Cache.LookupL1(LargeGuest) == LargeHost);

  // Verify Map.Lock is cleanly unlocked after both inline and >4-page hits.
  {
    auto WriteLk = Map.AcquireWriteLock();
  }

  Ctx->DestroyThread(Thread);
  Ctx.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("WritePriorityMutex - queued writers cause readers and writers to sleep instead of WFE spin storm") {
  FEXCore::Utils::WritePriorityMutex::Mutex Mutex;
  std::atomic<int> ActiveReaders {0};
  std::atomic<int> ActiveWriters {0};
  std::atomic<uint64_t> Violations {0};
  std::atomic<uint64_t> CompletedReads {0};
  std::atomic<uint64_t> CompletedWrites {0};

  // Hold the write lock while a queued writer and multiple readers arrive.
  // With queued writers present, arriving readers and writers must bail out of WFE cleanly to futex
  // and still wake up with zero missed wakeups or exclusion violations.
  constexpr unsigned NumRounds = 40;
  constexpr unsigned NumReaders = 6;
  constexpr unsigned NumQueuedWriters = 3;

  for (unsigned Round = 0; Round < NumRounds; ++Round) {
    Mutex.lock();
    std::atomic<bool> Release {false};
    std::atomic<unsigned> Entered {0};
    std::vector<std::thread> Waiters;
    Waiters.reserve(NumReaders + NumQueuedWriters);

    for (unsigned w = 0; w < NumQueuedWriters; ++w) {
      Waiters.emplace_back([&] {
        Entered.fetch_add(1, std::memory_order_release);
        Mutex.lock();
        if (ActiveWriters.fetch_add(1, std::memory_order_acq_rel) != 0 || ActiveReaders.load(std::memory_order_acquire) != 0) {
          Violations.fetch_add(1, std::memory_order_relaxed);
        }
        CompletedWrites.fetch_add(1, std::memory_order_relaxed);
        ActiveWriters.fetch_sub(1, std::memory_order_acq_rel);
        Mutex.unlock();
      });
    }

    for (unsigned r = 0; r < NumReaders; ++r) {
      Waiters.emplace_back([&] {
        Entered.fetch_add(1, std::memory_order_release);
        Mutex.lock_shared();
        ActiveReaders.fetch_add(1, std::memory_order_acq_rel);
        if (ActiveWriters.load(std::memory_order_acquire) != 0) {
          Violations.fetch_add(1, std::memory_order_relaxed);
        }
        CompletedReads.fetch_add(1, std::memory_order_relaxed);
        ActiveReaders.fetch_sub(1, std::memory_order_acq_rel);
        Mutex.unlock_shared();
      });
    }

    while (Entered.load(std::memory_order_acquire) < NumReaders + NumQueuedWriters) {
      std::this_thread::yield();
    }
    // Hold the write lock long enough (~300 us) for queued writers and readers to settle on the futex.
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    Release.store(true, std::memory_order_release);
    Mutex.unlock();

    for (auto& T : Waiters) {
      T.join();
    }
  }

  CHECK(Violations.load() == 0);
  CHECK(CompletedWrites.load() == NumRounds * NumQueuedWriters);
  CHECK(CompletedReads.load() == NumRounds * NumReaders);
  CHECK(ActiveReaders.load() == 0);
  CHECK(ActiveWriters.load() == 0);
}

TEST_CASE("WritePriorityMutex - sustained mixed long-write and reader burst stress") {
  FEXCore::Utils::WritePriorityMutex::Mutex Mutex;
  std::atomic<int> ActiveReaders {0};
  std::atomic<int> ActiveWriters {0};
  std::atomic<uint64_t> Violations {0};
  std::atomic<uint64_t> SharedData {0};
  std::atomic<bool> Start {false};

  constexpr unsigned NumReaders = 6;
  constexpr unsigned NumWriters = 4;
  constexpr uint64_t ReaderIters = 15000;
  constexpr uint64_t WriterIters = 400;

  std::vector<std::thread> Threads;
  Threads.reserve(NumReaders + NumWriters);

  for (unsigned r = 0; r < NumReaders; ++r) {
    Threads.emplace_back([&] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (uint64_t i = 0; i < ReaderIters; ++i) {
        Mutex.lock_shared();
        ActiveReaders.fetch_add(1, std::memory_order_acq_rel);
        if (ActiveWriters.load(std::memory_order_acquire) != 0) {
          Violations.fetch_add(1, std::memory_order_relaxed);
        }
        (void)SharedData.load(std::memory_order_relaxed);
        ActiveReaders.fetch_sub(1, std::memory_order_acq_rel);
        Mutex.unlock_shared();
      }
    });
  }

  for (unsigned w = 0; w < NumWriters; ++w) {
    Threads.emplace_back([&, w] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (uint64_t i = 0; i < WriterIters; ++i) {
        Mutex.lock();
        const int PrevWriters = ActiveWriters.fetch_add(1, std::memory_order_acq_rel);
        if (PrevWriters != 0 || ActiveReaders.load(std::memory_order_acquire) != 0) {
          Violations.fetch_add(1, std::memory_order_relaxed);
        }
        // Periodically simulate a longer write critical section (e.g. GuestToHostMap table rehash).
        if ((i & 31U) == 0 && (w & 1U) == 0) {
          const auto Until = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
          while (std::chrono::steady_clock::now() < Until) {
          }
        }
        SharedData.fetch_add(1, std::memory_order_relaxed);
        ActiveWriters.fetch_sub(1, std::memory_order_acq_rel);
        Mutex.unlock();
      }
    });
  }

  Start.store(true, std::memory_order_release);
  for (auto& T : Threads) {
    T.join();
  }

  CHECK(Violations.load() == 0);
  CHECK(SharedData.load() == NumWriters * WriterIters);
  CHECK(ActiveReaders.load() == 0);
  CHECK(ActiveWriters.load() == 0);
}
