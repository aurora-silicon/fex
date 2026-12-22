// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/ThreadManagerHelpers.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>

using namespace FEXCore::Utils::ThreadManager;

TEST_CASE("NormalizeStatAllocPageSize handles sysconf errors and bounds", "[ThreadManager]") {
  constexpr uint32_t Fallback = 4096;
  constexpr uint32_t MaxStats = 128U * 1024U * 1024U;

  // Negative sysconf(_SC_PAGESIZE) must fall back instead of wrapping to UINT32_MAX.
  CHECK(NormalizeStatAllocPageSize(-1L, Fallback, MaxStats) == Fallback);
  CHECK(NormalizeStatAllocPageSize(0L, Fallback, MaxStats) == Fallback);

  // Normal 4 KiB / 16 KiB / 64 KiB host page sizes pass through unchanged.
  CHECK(NormalizeStatAllocPageSize(4096L, Fallback, MaxStats) == 4096U);
  CHECK(NormalizeStatAllocPageSize(16384L, Fallback, MaxStats) == 16384U);
  CHECK(NormalizeStatAllocPageSize(65536L, Fallback, MaxStats) == 65536U);

  // Oversized page sizes clamp to MaxStatsSize.
  CHECK(NormalizeStatAllocPageSize(static_cast<long>(MaxStats) * 2L, Fallback, MaxStats) == MaxStats);
  CHECK(NormalizeStatAllocPageSize(std::numeric_limits<long>::max(), Fallback, MaxStats) == MaxStats);
}

TEST_CASE("CanGrowStatAlloc rejects null base and maxed size", "[ThreadManager]") {
  constexpr uint32_t MaxStats = 128U * 1024U * 1024U;
  int Dummy = 0;

  CHECK_FALSE(CanGrowStatAlloc(nullptr, 0, MaxStats));
  CHECK_FALSE(CanGrowStatAlloc(nullptr, 4096, MaxStats));
  CHECK_FALSE(CanGrowStatAlloc(&Dummy, MaxStats, MaxStats));
  CHECK_FALSE(CanGrowStatAlloc(&Dummy, MaxStats + 4096, MaxStats));
  CHECK(CanGrowStatAlloc(&Dummy, 4096, MaxStats));
  CHECK(CanGrowStatAlloc(&Dummy, 16384, MaxStats));
}

TEST_CASE("ComputeInheritedLDTByteSize and ResolveSegmentArrayLDT", "[ThreadManager]") {
  constexpr size_t EntrySize = 8;
  constexpr size_t MaxEntries = 8192;

  CHECK(ComputeInheritedLDTByteSize(0, EntrySize, MaxEntries) == 0);
  CHECK(ComputeInheritedLDTByteSize(1, 0, MaxEntries) == 0);
  CHECK(ComputeInheritedLDTByteSize(MaxEntries + 1, EntrySize, MaxEntries) == 0);
  CHECK(ComputeInheritedLDTByteSize(std::numeric_limits<size_t>::max(), EntrySize, std::numeric_limits<size_t>::max()) == 0);

  CHECK(ComputeInheritedLDTByteSize(1, EntrySize, MaxEntries) == 8);
  CHECK(ComputeInheritedLDTByteSize(16, EntrySize, MaxEntries) == 128);
  CHECK(ComputeInheritedLDTByteSize(MaxEntries, EntrySize, MaxEntries) == 65536);

  uint64_t GDT[4] {};
  uint64_t LDT[4] {};

  // When a child thread inherits an LDT, segment_arrays[LDT] must point at LDT, not GDT.
  CHECK(ResolveSegmentArrayLDT(LDT, 4, GDT) == LDT);
  CHECK(ResolveSegmentArrayLDT(LDT, 0, GDT) == GDT);
  CHECK(ResolveSegmentArrayLDT<uint64_t>(nullptr, 4, GDT) == GDT);
  CHECK(ResolveSegmentArrayLDT<uint64_t>(nullptr, 0, GDT) == GDT);
}

TEST_CASE("IdleWaitTracker timeout does not self-deadlock and avoids lost wakeups", "[ThreadManager]") {
  IdleWaitTracker Tracker;
  Tracker.Increment();
  REQUIRE(Tracker.LoadCount() == 1);

  // Timeout path: WaitForIdleWithTimeout must release its mutex before invoking
  // OnTimeout and before re-waiting in WaitForIdle (previously self-deadlocked).
  std::atomic<bool> CallbackCalled {false};
  std::thread Worker;
  const bool TimedInTime = Tracker.WaitForIdleWithTimeout(std::chrono::milliseconds(5), [&] {
    CallbackCalled.store(true, std::memory_order_release);
    Worker = std::thread([&] { Tracker.DecrementAndNotify(); });
  });

  if (Worker.joinable()) {
    Worker.join();
  }
  CHECK_FALSE(TimedInTime);
  CHECK(CallbackCalled.load(std::memory_order_acquire));
  CHECK(Tracker.LoadCount() == 0);

  // Immediate idle path: WaitForIdleWithTimeout returns true without invoking OnTimeout.
  bool UnexpectedCallback = false;
  CHECK(Tracker.WaitForIdleWithTimeout(std::chrono::milliseconds(50), [&] { UnexpectedCallback = true; }));
  CHECK_FALSE(UnexpectedCallback);

  // Fork parent/child lock transitions leave Tracker unlocked and consistent.
  Tracker.Increment();
  Tracker.Increment();
  Tracker.LockBeforeFork();
  Tracker.UnlockAfterFork(false);
  CHECK(Tracker.LoadCount() == 2);

  Tracker.LockBeforeFork();
  Tracker.UnlockAfterFork(true);
  CHECK(Tracker.LoadCount() == 1);
  // Verify reinitialized mutex + condvar work for subsequent wait/notify cycles.
  {
    std::thread ChildWorker([&] { Tracker.DecrementAndNotify(); });
    Tracker.WaitForIdle();
    ChildWorker.join();
  }
  CHECK(Tracker.LoadCount() == 0);

  // Verify ThreadSleeping deletion accounting: sleeping threads already
  // decremented in SleepThread(), so deletion must not double-decrement.
  CHECK(ShouldDecrementIdleOnThreadDeletion(false));
  CHECK_FALSE(ShouldDecrementIdleOnThreadDeletion(true));

  Tracker.Increment();
  bool ThreadSleeping = false;
  // Simulate SleepThread() entering sleep and receiving SignalEvent::Stop before waking.
  ThreadSleeping = true;
  Tracker.DecrementAndNotify();
  if (ShouldDecrementIdleOnThreadDeletion(ThreadSleeping)) {
    Tracker.DecrementAndNotify();
  }
  CHECK(Tracker.LoadCount() == 0);

  // Rapid sleep/wake stress test verifying no lost wakeup under concurrent decrement/wait.
  for (int Iter = 0; Iter < 200; ++Iter) {
    Tracker.Increment();
    std::thread Sleeper([&] { Tracker.DecrementAndNotify(); });
    Tracker.WaitForIdle();
    Sleeper.join();
  }
  CHECK(Tracker.LoadCount() == 0);
}
