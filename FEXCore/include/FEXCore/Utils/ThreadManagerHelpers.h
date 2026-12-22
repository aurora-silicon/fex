// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#ifndef _WIN32
#include <cerrno>
#include <ctime>
#include <pthread.h>
#else
#include <condition_variable>
#include <mutex>
#endif

namespace FEXCore::Utils::ThreadManager {

// Normalizes the signed `long` returned by sysconf(_SC_PAGESIZE) into a bounded
// uint32_t initial StatAlloc mapping size. Storing sysconf()'s -1 error return
// directly into uint32_t wraps to UINT32_MAX, which passes `> 0` checks.
[[nodiscard]] constexpr uint32_t NormalizeStatAllocPageSize(long SysconfPageSize, uint32_t FallbackPageSize,
                                                            uint32_t MaxStatsSize) noexcept {
  if (SysconfPageSize <= 0) {
    return std::min(FallbackPageSize, MaxStatsSize);
  }
  const uint64_t PositiveSize = static_cast<uint64_t>(SysconfPageSize);
  if (PositiveSize > MaxStatsSize) {
    return MaxStatsSize;
  }
  return static_cast<uint32_t>(PositiveSize);
}

// Guards StatAlloc::FrontendAllocateSlots against growing when Initialize()
// failed (Base == nullptr) or when CurrentSize already reached MaxStatsSize.
[[nodiscard]] constexpr bool CanGrowStatAlloc(const void* Base, uint32_t CurrentSize, uint32_t MaxStatsSize) noexcept {
  return Base != nullptr && CurrentSize < MaxStatsSize;
}

// Computes the byte size required to clone an inherited LDT table, rejecting
// zero counts, counts exceeding MaxEntries, and multiplication overflow.
[[nodiscard]] constexpr size_t ComputeInheritedLDTByteSize(size_t EntryCount, size_t EntrySize, size_t MaxEntries) noexcept {
  if (EntryCount == 0 || EntrySize == 0 || EntryCount > MaxEntries) {
    return 0;
  }
  if (EntryCount > std::numeric_limits<size_t>::max() / EntrySize) {
    return 0;
  }
  return EntryCount * EntrySize;
}

// Selects the LDT segment-array pointer for a thread's CpuStateFrame: points
// at the thread's private LDT table when present, falling back to the GDT mirror
// when no LDT has been allocated.
template<typename SegmentT>
[[nodiscard]] constexpr SegmentT* ResolveSegmentArrayLDT(SegmentT* InheritedLDT, size_t InheritedCount, SegmentT* GDTFallback) noexcept {
  return (InheritedLDT != nullptr && InheritedCount > 0) ? InheritedLDT : GDTFallback;
}

// Returns whether thread deletion needs to decrement the idle wait refcount.
// Sleeping threads already decremented the refcount in SleepThread().
[[nodiscard]] constexpr bool ShouldDecrementIdleOnThreadDeletion(bool ThreadSleeping) noexcept {
  return !ThreadSleeping;
}

// Synchronizes ThreadManager's idle-thread refcount and condition variable so
// mutations are always published under Mutex (preventing lost wakeups),
// WaitForIdleWithTimeout releases Mutex before invoking callbacks or re-waiting
// (preventing self-deadlock and lock-order inversion), and fork children
// cleanly reinitialize the underlying mutex and condvar instead of unlocking a
// parent-owned mutex or retaining stale condvar waiter state.
class IdleWaitTracker final {
public:
  IdleWaitTracker() {
#ifndef _WIN32
    InitPrimitives();
#endif
  }

  ~IdleWaitTracker() {
#ifndef _WIN32
    pthread_cond_destroy(&CV);
    pthread_mutex_destroy(&Mutex);
#endif
  }

  IdleWaitTracker(const IdleWaitTracker&) = delete;
  IdleWaitTracker& operator=(const IdleWaitTracker&) = delete;
  IdleWaitTracker(IdleWaitTracker&&) = delete;
  IdleWaitTracker& operator=(IdleWaitTracker&&) = delete;

#ifndef _WIN32
  void Increment() {
    pthread_mutex_lock(&Mutex);
    ++RefCount;
    pthread_mutex_unlock(&Mutex);
  }

  void IncrementAndNotify() {
    pthread_mutex_lock(&Mutex);
    ++RefCount;
    pthread_cond_broadcast(&CV);
    pthread_mutex_unlock(&Mutex);
  }

  void DecrementAndNotify() {
    pthread_mutex_lock(&Mutex);
    --RefCount;
    pthread_cond_broadcast(&CV);
    pthread_mutex_unlock(&Mutex);
  }

  void WaitForIdle() {
    pthread_mutex_lock(&Mutex);
    while (RefCount.load(std::memory_order_relaxed) != 0) {
      pthread_cond_wait(&CV, &Mutex);
    }
    pthread_mutex_unlock(&Mutex);
  }

  template<typename Rep, typename Period, typename OnTimeoutFn>
  bool WaitForIdleWithTimeout(std::chrono::duration<Rep, Period> Timeout, OnTimeoutFn&& OnTimeout) {
    bool WaitResult {};
    {
      pthread_mutex_lock(&Mutex);
      const auto ClampedNs = std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::nanoseconds>(Timeout).count());
      struct timespec Deadline {};
      clock_gettime(UseMonotonicClock ? CLOCK_MONOTONIC : CLOCK_REALTIME, &Deadline);
      Deadline.tv_sec += ClampedNs / 1'000'000'000LL;
      Deadline.tv_nsec += ClampedNs % 1'000'000'000LL;
      if (Deadline.tv_nsec >= 1'000'000'000LL) {
        Deadline.tv_sec += 1;
        Deadline.tv_nsec -= 1'000'000'000LL;
      }

      while (RefCount.load(std::memory_order_relaxed) != 0) {
        const int Res = pthread_cond_timedwait(&CV, &Mutex, &Deadline);
        if (Res == ETIMEDOUT) {
          break;
        }
      }
      WaitResult = (RefCount.load(std::memory_order_relaxed) == 0);
      pthread_mutex_unlock(&Mutex);
    }

    if (!WaitResult) {
      OnTimeout();
      WaitForIdle();
    }
    return WaitResult;
  }

  void WaitForCountAtLeast(size_t Target) {
    pthread_mutex_lock(&Mutex);
    while (RefCount.load(std::memory_order_relaxed) < Target) {
      pthread_cond_wait(&CV, &Mutex);
    }
    pthread_mutex_unlock(&Mutex);
  }

  void LockBeforeFork() {
    pthread_mutex_lock(&Mutex);
  }

  void UnlockAfterFork(bool Child) {
    if (Child) {
      // Reinitialize both primitives in the fork child instead of unlocking a
      // parent-owned mutex or leaving stale waiter references in pthread_cond_t.
      InitPrimitives();
      RefCount.store(1, std::memory_order_relaxed);
      return;
    }
    pthread_mutex_unlock(&Mutex);
  }
#else
  void Increment() {
    std::lock_guard lk(Mutex);
    ++RefCount;
  }

  void IncrementAndNotify() {
    {
      std::lock_guard lk(Mutex);
      ++RefCount;
    }
    CV.notify_all();
  }

  void DecrementAndNotify() {
    {
      std::lock_guard lk(Mutex);
      --RefCount;
    }
    CV.notify_all();
  }

  void WaitForIdle() {
    std::unique_lock lk(Mutex);
    CV.wait(lk, [this] { return RefCount.load(std::memory_order_relaxed) == 0; });
  }

  template<typename Rep, typename Period, typename OnTimeoutFn>
  bool WaitForIdleWithTimeout(std::chrono::duration<Rep, Period> Timeout, OnTimeoutFn&& OnTimeout) {
    bool WaitResult {};
    {
      std::unique_lock lk(Mutex);
      WaitResult = CV.wait_for(lk, Timeout, [this] { return RefCount.load(std::memory_order_relaxed) == 0; });
    }

    if (!WaitResult) {
      OnTimeout();
      WaitForIdle();
    }
    return WaitResult;
  }

  void WaitForCountAtLeast(size_t Target) {
    std::unique_lock lk(Mutex);
    CV.wait(lk, [this, Target] { return RefCount.load(std::memory_order_relaxed) >= Target; });
  }

  void LockBeforeFork() {
    Mutex.lock();
  }

  void UnlockAfterFork(bool Child) {
    if (Child) {
      RefCount.store(1, std::memory_order_relaxed);
    }
    Mutex.unlock();
  }
#endif

  [[nodiscard]] uint32_t LoadCount() const noexcept {
    return RefCount.load(std::memory_order_relaxed);
  }

private:
#ifndef _WIN32
  void InitPrimitives() noexcept {
    pthread_mutex_init(&Mutex, nullptr);
    pthread_condattr_t Attr;
    if (pthread_condattr_init(&Attr) == 0) {
      UseMonotonicClock = (pthread_condattr_setclock(&Attr, CLOCK_MONOTONIC) == 0);
      if (pthread_cond_init(&CV, &Attr) != 0) {
        UseMonotonicClock = false;
        pthread_cond_init(&CV, nullptr);
      }
      pthread_condattr_destroy(&Attr);
    } else {
      UseMonotonicClock = false;
      pthread_cond_init(&CV, nullptr);
    }
  }

  pthread_mutex_t Mutex {};
  pthread_cond_t CV {};
  bool UseMonotonicClock {false};
#else
  std::mutex Mutex;
  std::condition_variable CV;
#endif
  std::atomic<uint32_t> RefCount {};
};

} // namespace FEXCore::Utils::ThreadManager
