// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace FEX::Windows::SyncCore {

// Host-independent core for Windows synchronization shims (WaitOnAddress, SRWLOCK,
// CRITICAL_SECTION, CONDITION_VARIABLE). Parameterized over Ops so both the NT runtime
// implementation (Sync.cpp) and Linux multi-threaded unit tests share the exact same
// state machines, hashing, event-pool sharding, and memory ordering.
//
// Ops requirements:
//   using HandleType = ...;
//   static constexpr HandleType NullHandle = ...;
//   static HandleType CreateAutoResetEvent();
//   static void CloseEvent(HandleType Event);
//   static void SignalEvent(HandleType Event);
//   // Returns true if signaled, false on timeout.
//   static bool WaitEvent(HandleType Event, bool HasTimeout, int64_t RelativeTimeout100ns);
//   static void YieldCPU();
//   static uintptr_t CurrentThreadId();
template<typename Ops>
class SyncEngine {
public:
  using HandleType = typename Ops::HandleType;

  // SRW lock state in the low 32 bits of SRWLOCK:
  //   bit 31: exclusive writer holds the lock
  //   bit 30: one or more waiters may be parked on &State
  //   bit 29: an exclusive writer is waiting (blocks new readers from barging)
  //   bits 0..28: active shared reader count
  static constexpr uint32_t SRW_WRITER = 1U << 31;
  static constexpr uint32_t SRW_WAITERS = 1U << 30;
  static constexpr uint32_t SRW_WRITER_WAIT = 1U << 29;
  static constexpr uint32_t SRW_READERS = SRW_WRITER_WAIT - 1;
  static constexpr int SRW_SPINS = 64;
  static constexpr int CS_SPINS = 64;

  // Condition variable state in the low 32 bits of CONDITION_VARIABLE:
  //   bit 31: at least one waiter registered since the last empty-bucket clear
  //   bits 0..30: wake sequence counter
  static constexpr uint32_t CV_HAS_WAITERS = 1U << 31;
  static constexpr uint32_t CV_SEQ_MASK = CV_HAS_WAITERS - 1;

  static constexpr size_t BucketCount = 256;
  static constexpr size_t EventPoolShardCount = 32;
  static constexpr size_t EventPoolShardCapacity = 32; // 32 * 32 = 1024 total pooled events

  constexpr SyncEngine() = default;
  ~SyncEngine() = default;

  void DrainEventPools() {
    for (auto& Shard : EventPools) {
      LockSpin(Shard.Lock);
      while (Shard.Count > 0) {
        HandleType Ev = Shard.Events[--Shard.Count];
        Ops::CloseEvent(Ev);
      }
      UnlockSpin(Shard.Lock);
    }
  }

  // WaitOnAddress semantics: returns false only on timeout. Spurious returns are allowed.
  bool ParkOnAddress(const volatile void* Address, const void* Compare, size_t Size, bool HasTimeout, int64_t RelativeTimeout100ns) {
    // Fast lock-free pre-check before touching the event pool or bucket spinlock.
    if (!AddressMatches(Address, Compare, Size)) [[likely]] {
      return true;
    }
    // Zero-duration poll with matching value times out immediately without event-pool,
    // bucket spinlock, or NT kernel wait syscall overhead.
    if (HasTimeout && RelativeTimeout100ns >= 0) [[unlikely]] {
      return false;
    }
    return ParkOnAddressSlow(Address, Compare, Size, HasTimeout, RelativeTimeout100ns);
  }

  void UnparkAddress(const volatile void* Address, bool All) {
    Bucket& B = GetBucket(Address);
    // Lock-free empty-bucket fast path for WakeByAddressSingle/All (and std::atomic::notify_*).
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (B.WaiterCount.load(std::memory_order_relaxed) == 0) [[likely]] {
      return;
    }
    UnparkBucket(B, Address, All);
  }

  void AcquireSRWLockExclusive(std::atomic<uint32_t>& State) {
    uint32_t Cur = 0;
    if (State.compare_exchange_strong(Cur, SRW_WRITER, std::memory_order_acquire, std::memory_order_relaxed)) [[likely]] {
      return;
    }
    AcquireSRWExclusiveSlow(State, Cur);
  }

  bool TryAcquireSRWLockExclusive(std::atomic<uint32_t>& State) {
    uint32_t Cur = State.load(std::memory_order_relaxed);
    while ((Cur & (SRW_WRITER | SRW_WRITER_WAIT | SRW_READERS)) == 0) {
      if (State.compare_exchange_weak(Cur, Cur | SRW_WRITER, std::memory_order_acquire, std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  void ReleaseSRWLockExclusive(std::atomic<uint32_t>& State) {
    if (State.fetch_and(~(SRW_WRITER | SRW_WAITERS), std::memory_order_release) & SRW_WAITERS) [[unlikely]] {
      UnparkBucket(GetBucket(&State), &State, true);
    }
  }

  void AcquireSRWLockShared(std::atomic<uint32_t>& State) {
    // Wait-free multi-reader fast path: when no writer owns or is waiting on the lock,
    // a single atomic fetch_add(1) avoids CAS retry storms across 150 concurrent readers.
    if ((State.load(std::memory_order_relaxed) & (SRW_WRITER | SRW_WRITER_WAIT)) == 0) [[likely]] {
      const uint32_t Old = State.fetch_add(1, std::memory_order_acquire);
      if ((Old & (SRW_WRITER | SRW_WRITER_WAIT)) == 0) [[likely]] {
        return;
      }
      // Lost race with a writer acquiring or setting SRW_WRITER_WAIT; undo our optimistic increment.
      UndoOptimisticSharedAcquire(State);
    }
    AcquireSRWSharedSlow(State);
  }

  bool TryAcquireSRWLockShared(std::atomic<uint32_t>& State) {
    // Wait-free multi-reader fast path matching AcquireSRWLockShared: eliminates CAS retry
    // loops under concurrent reader contention while keeping a read-only pre-check when
    // a writer holds or is queued on the lock.
    if ((State.load(std::memory_order_relaxed) & (SRW_WRITER | SRW_WRITER_WAIT)) != 0) [[unlikely]] {
      return false;
    }
    const uint32_t Old = State.fetch_add(1, std::memory_order_acquire);
    if ((Old & (SRW_WRITER | SRW_WRITER_WAIT)) == 0) [[likely]] {
      return true;
    }
    UndoOptimisticSharedAcquire(State);
    return false;
  }

  void ReleaseSRWLockShared(std::atomic<uint32_t>& State) {
    const uint32_t Old = State.fetch_sub(1, std::memory_order_release);
    // The last reader out wakes whoever waits; they recheck and set the waiters bit again if they still have to wait.
    if ((Old & SRW_READERS) == 1 && (Old & SRW_WAITERS) && (State.fetch_and(~SRW_WAITERS, std::memory_order_relaxed) & SRW_WAITERS)) [[unlikely]] {
      UnparkBucket(GetBucket(&State), &State, true);
    }
  }

  void EnterCriticalSection(std::atomic<uint32_t>& State, std::atomic<uintptr_t>& Owner, uint32_t& RecursionCount) {
    const uintptr_t Self = Ops::CurrentThreadId();
    if (Owner.load(std::memory_order_relaxed) == Self) [[unlikely]] {
      ++RecursionCount;
      return;
    }
    uint32_t Cur = 0;
    if (!State.compare_exchange_strong(Cur, 1, std::memory_order_acquire, std::memory_order_relaxed)) [[unlikely]] {
      EnterCriticalSectionSlow(State, Cur);
    }
    Owner.store(Self, std::memory_order_relaxed);
    RecursionCount = 1;
  }

  bool TryEnterCriticalSection(std::atomic<uint32_t>& State, std::atomic<uintptr_t>& Owner, uint32_t& RecursionCount) {
    const uintptr_t Self = Ops::CurrentThreadId();
    if (Owner.load(std::memory_order_relaxed) == Self) {
      ++RecursionCount;
      return true;
    }
    uint32_t Cur = 0;
    if (!State.compare_exchange_strong(Cur, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
      return false;
    }
    Owner.store(Self, std::memory_order_relaxed);
    RecursionCount = 1;
    return true;
  }

  void LeaveCriticalSection(std::atomic<uint32_t>& State, std::atomic<uintptr_t>& Owner, uint32_t& RecursionCount) {
    if (--RecursionCount) [[unlikely]] {
      return;
    }
    Owner.store(0, std::memory_order_relaxed);
    if (State.exchange(0, std::memory_order_release) == 2) [[unlikely]] {
      UnparkBucket(GetBucket(&State), &State, false);
    }
  }

  void WakeConditionVariable(std::atomic<uint32_t>& State) {
    WakeConditionVariableImpl(State, false);
  }

  void WakeAllConditionVariable(std::atomic<uint32_t>& State) {
    WakeConditionVariableImpl(State, true);
  }

  bool SleepConditionVariableSRW(std::atomic<uint32_t>& CVState, std::atomic<uint32_t>& SRWState, bool HasTimeout,
                                 int64_t RelativeTimeout100ns, bool Shared) {
    // Zero-timeout poll: preserve Windows SRW release/reacquire semantics without setting
    // a stale CV_HAS_WAITERS bit (which would push the next Wake off its lock-free fast path)
    // or allocating/waiting on a kernel event.
    if (HasTimeout && RelativeTimeout100ns >= 0) [[unlikely]] {
      Shared ? ReleaseSRWLockShared(SRWState) : ReleaseSRWLockExclusive(SRWState);
      Shared ? AcquireSRWLockShared(SRWState) : AcquireSRWLockExclusive(SRWState);
      return false;
    }
    // Register waiter presence while still holding the SRW lock so any subsequent wake sees CV_HAS_WAITERS.
    const uint32_t Cur = CVState.fetch_or(CV_HAS_WAITERS, std::memory_order_seq_cst) | CV_HAS_WAITERS;
    Shared ? ReleaseSRWLockShared(SRWState) : ReleaseSRWLockExclusive(SRWState);
    const bool Woken = ParkOnAddress(&CVState, &Cur, sizeof(Cur), HasTimeout, RelativeTimeout100ns);
    // Do not touch CVState after ParkOnAddress returns: the notifier may destroy the CV once WakeAll completes.
    Shared ? AcquireSRWLockShared(SRWState) : AcquireSRWLockExclusive(SRWState);
    return Woken;
  }

private:
  struct Waiter {
    Waiter* Next;
    Waiter* Prev;
    const volatile void* Address;
    HandleType Event;
    std::atomic<bool> Woken;
  };

  // 128-byte aligned to prevent false sharing on Apple Silicon cache lines.
  struct alignas(128) Bucket {
    std::atomic<uint32_t> Lock {0};
    std::atomic<uint32_t> WaiterCount {0};
    Waiter Head {}; // Circular list; Head.Next is null until first use.
  };

  struct alignas(128) EventPoolShard {
    std::atomic<uint32_t> Lock {0};
    size_t Count {0};
    HandleType Events[EventPoolShardCapacity] {};
  };

  Bucket Buckets[BucketCount] {};
  EventPoolShard EventPools[EventPoolShardCount] {};

  static size_t BucketIndex(const volatile void* Address) noexcept {
    const uint64_t Addr = reinterpret_cast<uintptr_t>(Address);
    const uint64_t Mixed = (Addr ^ (Addr >> 16)) * 0x9E3779B97F4A7C15ULL;
    return static_cast<size_t>(Mixed >> 56);
  }

  static size_t EventShardIndex() noexcept {
    const uint64_t Tid = static_cast<uint64_t>(Ops::CurrentThreadId());
    const uint64_t Mixed = (Tid ^ (Tid >> 4)) * 0x9E3779B97F4A7C15ULL;
    return static_cast<size_t>(Mixed >> 59);
  }

  Bucket& GetBucket(const volatile void* Address) noexcept {
    return Buckets[BucketIndex(Address)];
  }

  static void LockSpin(std::atomic<uint32_t>& Lock) noexcept {
    while (Lock.exchange(1, std::memory_order_acquire)) {
      while (Lock.load(std::memory_order_relaxed)) {
        Ops::YieldCPU();
      }
    }
  }

  static void UnlockSpin(std::atomic<uint32_t>& Lock) noexcept {
    Lock.store(0, std::memory_order_release);
  }

  static void LockBucket(Bucket& B) noexcept {
    LockSpin(B.Lock);
    if (!B.Head.Next) {
      B.Head.Next = B.Head.Prev = &B.Head;
    }
  }

  static void UnlockBucket(Bucket& B) noexcept {
    UnlockSpin(B.Lock);
  }

  static HandleType AcquireEvent(EventPoolShard& Shard) {
    HandleType Event = Ops::NullHandle;
    LockSpin(Shard.Lock);
    if (Shard.Count) {
      Event = Shard.Events[--Shard.Count];
    }
    UnlockSpin(Shard.Lock);
    if (Event == Ops::NullHandle) {
      Event = Ops::CreateAutoResetEvent();
    }
    return Event;
  }

  static void ReleaseEvent(EventPoolShard& Shard, HandleType Event) {
    LockSpin(Shard.Lock);
    const bool Pooled = Shard.Count < EventPoolShardCapacity;
    if (Pooled) {
      Shard.Events[Shard.Count++] = Event;
    }
    UnlockSpin(Shard.Lock);
    if (!Pooled) {
      Ops::CloseEvent(Event);
    }
  }

  [[gnu::noinline, gnu::cold]] bool
  ParkOnAddressSlow(const volatile void* Address, const void* Compare, size_t Size, bool HasTimeout, int64_t RelativeTimeout100ns) {
    Bucket& B = GetBucket(Address);
    EventPoolShard& Shard = EventPools[EventShardIndex()];
    Waiter W;
    W.Address = Address;
    W.Event = AcquireEvent(Shard);
    W.Woken.store(false, std::memory_order_relaxed);

    LockBucket(B);
    // Publish waiter presence before re-checking *Address so lock-free UnparkAddress sees WaiterCount > 0
    // whenever we observe the old value of *Address. All writes to WaiterCount occur under B.Lock, and an
    // explicit seq_cst fence (full DMB ISH on ARM64) provides true Dekker Store-Load ordering with
    // AddressMatches's relaxed load and UnparkAddress's seq_cst fence + relaxed WaiterCount load.
    const uint32_t PrevCount = B.WaiterCount.load(std::memory_order_relaxed);
    B.WaiterCount.store(PrevCount + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!AddressMatches(Address, Compare, Size)) {
      B.WaiterCount.store(PrevCount, std::memory_order_relaxed);
      UnlockBucket(B);
      ReleaseEvent(Shard, W.Event);
      return true;
    }
    W.Prev = B.Head.Prev;
    W.Next = &B.Head;
    B.Head.Prev->Next = &W;
    B.Head.Prev = &W;
    UnlockBucket(B);

    const bool Signaled = Ops::WaitEvent(W.Event, HasTimeout, RelativeTimeout100ns);

    bool Woken = W.Woken.load(std::memory_order_acquire);
    if (!Woken) {
      LockBucket(B);
      Woken = W.Woken.load(std::memory_order_relaxed);
      if (!Woken) {
        W.Prev->Next = W.Next;
        W.Next->Prev = W.Prev;
        B.WaiterCount.store(B.WaiterCount.load(std::memory_order_relaxed) - 1, std::memory_order_relaxed);
      }
      UnlockBucket(B);
    }
    if (Woken && !Signaled) {
      // A waker dequeued us just as the wait timed out and is about to signal; consume that signal
      // so the auto-reset event goes back to the pool unsignaled.
      Ops::WaitEvent(W.Event, false, 0);
    }
    ReleaseEvent(Shard, W.Event);
    return Woken || Signaled;
  }

  static bool AddressMatches(const volatile void* Address, const void* Compare, size_t Size) noexcept {
    switch (Size) {
    case 1: return __atomic_load_n(static_cast<const volatile uint8_t*>(Address), __ATOMIC_RELAXED) == *static_cast<const uint8_t*>(Compare);
    case 2: return __atomic_load_n(static_cast<const volatile uint16_t*>(Address), __ATOMIC_RELAXED) == *static_cast<const uint16_t*>(Compare);
    case 4: return __atomic_load_n(static_cast<const volatile uint32_t*>(Address), __ATOMIC_RELAXED) == *static_cast<const uint32_t*>(Compare);
    case 8: return __atomic_load_n(static_cast<const volatile uint64_t*>(Address), __ATOMIC_RELAXED) == *static_cast<const uint64_t*>(Compare);
    }
    return false;
  }

  [[gnu::noinline, gnu::cold]] void AcquireSRWExclusiveSlow(std::atomic<uint32_t>& State, uint32_t Cur) {
    int Spins = 0;
    for (;;) {
      if ((Cur & (SRW_WRITER | SRW_READERS)) == 0) {
        const uint32_t Next = (Cur & ~SRW_WRITER_WAIT) | SRW_WRITER;
        if (State.compare_exchange_weak(Cur, Next, std::memory_order_acquire, std::memory_order_relaxed)) {
          return;
        }
        continue;
      }
      if (!(Cur & SRW_WRITER_WAIT)) {
        if (!State.compare_exchange_weak(Cur, Cur | SRW_WRITER_WAIT, std::memory_order_relaxed, std::memory_order_relaxed)) {
          continue;
        }
        Cur |= SRW_WRITER_WAIT;
      }
      if (Spins < SRW_SPINS) {
        ++Spins;
        Ops::YieldCPU();
        Cur = State.load(std::memory_order_relaxed);
        continue;
      }
      if (!(Cur & SRW_WAITERS)) {
        if (!State.compare_exchange_weak(Cur, Cur | SRW_WAITERS, std::memory_order_relaxed, std::memory_order_relaxed)) {
          continue;
        }
        Cur |= SRW_WAITERS;
      }
      ParkOnAddress(&State, &Cur, sizeof(Cur), false, 0);
      Cur = State.load(std::memory_order_relaxed);
      Spins = 0;
    }
  }

  void UndoOptimisticSharedAcquire(std::atomic<uint32_t>& State) {
    const uint32_t Prev = State.fetch_sub(1, std::memory_order_release);
    if ((Prev & SRW_READERS) == 1 && (Prev & SRW_WAITERS)) {
      if (State.fetch_and(~SRW_WAITERS, std::memory_order_relaxed) & SRW_WAITERS) {
        UnparkBucket(GetBucket(&State), &State, true);
      }
    }
  }

  [[gnu::noinline, gnu::cold]] void AcquireSRWSharedSlow(std::atomic<uint32_t>& State) {
    uint32_t Cur = State.load(std::memory_order_relaxed);
    int Spins = 0;
    for (;;) {
      if ((Cur & (SRW_WRITER | SRW_WRITER_WAIT)) == 0) {
        // Wait-free reader re-entry after wake prevents CAS storms when a writer wakes many readers.
        const uint32_t Old = State.fetch_add(1, std::memory_order_acquire);
        if ((Old & (SRW_WRITER | SRW_WRITER_WAIT)) == 0) {
          return;
        }
        UndoOptimisticSharedAcquire(State);
        Cur = State.load(std::memory_order_relaxed);
        continue;
      }
      if (Spins < SRW_SPINS) {
        ++Spins;
        Ops::YieldCPU();
        Cur = State.load(std::memory_order_relaxed);
        continue;
      }
      if (!(Cur & SRW_WAITERS)) {
        if (!State.compare_exchange_weak(Cur, Cur | SRW_WAITERS, std::memory_order_relaxed, std::memory_order_relaxed)) {
          continue;
        }
        Cur |= SRW_WAITERS;
      }
      ParkOnAddress(&State, &Cur, sizeof(Cur), false, 0);
      Cur = State.load(std::memory_order_relaxed);
      Spins = 0;
    }
  }

  [[gnu::noinline, gnu::cold]] void UnparkBucket(Bucket& B, const volatile void* Address, bool All) {
    HandleType Events[64];
    bool More;
    do {
      size_t Count = 0;
      More = false;
      LockBucket(B);
      if (B.WaiterCount.load(std::memory_order_relaxed) == 0) {
        UnlockBucket(B);
        return;
      }
      for (Waiter* W = B.Head.Next; W != &B.Head;) {
        Waiter* Next = W->Next;
        if (W->Address == Address) {
          if (Count == std::size(Events)) {
            More = true;
            break;
          }
          W->Prev->Next = W->Next;
          W->Next->Prev = W->Prev;
          Events[Count++] = W->Event;
          // After this store W may go away, so it is not touched again.
          W->Woken.store(true, std::memory_order_release);
          if (!All) {
            break;
          }
        }
        W = Next;
      }
      if (Count) {
        B.WaiterCount.store(B.WaiterCount.load(std::memory_order_relaxed) - static_cast<uint32_t>(Count), std::memory_order_relaxed);
      }
      UnlockBucket(B);
      for (size_t i = 0; i < Count; ++i) {
        Ops::SignalEvent(Events[i]);
      }
    } while (More);
  }

  [[gnu::noinline, gnu::cold]] void EnterCriticalSectionSlow(std::atomic<uint32_t>& State, uint32_t Cur) {
    // Brief adaptive TTAS spin only when held without parked waiters (Cur == 1).
    if (Cur == 1) {
      for (int Spins = 0; Spins < CS_SPINS; ++Spins) {
        Cur = State.load(std::memory_order_relaxed);
        if (Cur == 0) {
          if (State.compare_exchange_weak(Cur, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
            return;
          }
          if (Cur == 2) {
            break;
          }
          Ops::YieldCPU();
          continue;
        }
        if (Cur == 2) {
          break;
        }
        Ops::YieldCPU();
      }
    }

    if (Cur != 2) {
      Cur = State.exchange(2, std::memory_order_acquire);
    }
    while (Cur != 0) {
      const uint32_t Contended = 2;
      ParkOnAddress(&State, &Contended, sizeof(Contended), false, 0);
      Cur = State.exchange(2, std::memory_order_acquire);
    }
  }

  void WakeConditionVariableImpl(std::atomic<uint32_t>& State, bool All) {
    // Lock-free zero-waiter fast path.
    uint32_t Cur = State.load(std::memory_order_seq_cst);
    if ((Cur & CV_HAS_WAITERS) == 0) [[likely]] {
      return;
    }

    for (;;) {
      const uint32_t Next = (Cur & CV_HAS_WAITERS) | ((Cur + 1) & CV_SEQ_MASK);
      if (State.compare_exchange_weak(Cur, Next, std::memory_order_release, std::memory_order_relaxed)) {
        break;
      }
      if ((Cur & CV_HAS_WAITERS) == 0) {
        return;
      }
    }
    UnparkAddressCV(State, All);
  }

  [[gnu::noinline, gnu::cold]] void UnparkAddressCV(std::atomic<uint32_t>& State, bool All) {
    const volatile void* Address = &State;
    Bucket& B = GetBucket(Address);
    HandleType Events[64];
    bool More;
    do {
      size_t Count = 0;
      More = false;
      bool RemainingWaiter = false;
      LockBucket(B);
      for (Waiter* W = B.Head.Next; W != &B.Head;) {
        Waiter* Next = W->Next;
        if (W->Address == Address) {
          if (!All && Count == 1) {
            RemainingWaiter = true;
            break;
          }
          if (Count == std::size(Events)) {
            More = true;
            RemainingWaiter = true;
            break;
          }
          W->Prev->Next = W->Next;
          W->Next->Prev = W->Prev;
          Events[Count++] = W->Event;
          // After this store W may go away once signaled, so it is not touched again.
          W->Woken.store(true, std::memory_order_release);
        }
        W = Next;
      }
      if (Count) {
        B.WaiterCount.store(B.WaiterCount.load(std::memory_order_relaxed) - static_cast<uint32_t>(Count), std::memory_order_relaxed);
      }
      if (!RemainingWaiter) {
        // Clear CV_HAS_WAITERS under BucketLock BEFORE signaling events so the CV is still
        // guaranteed alive and any racing sleeper observes the cleared bit in AddressMatches.
        State.fetch_and(~CV_HAS_WAITERS, std::memory_order_seq_cst);
      }
      UnlockBucket(B);
      for (size_t i = 0; i < Count; ++i) {
        Ops::SignalEvent(Events[i]);
      }
    } while (More);
  }
};

} // namespace FEX::Windows::SyncCore
