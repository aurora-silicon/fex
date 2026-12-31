// SPDX-License-Identifier: MIT
#pragma once
#include <atomic>
#include <cstdint>
#include <limits.h>

#if !defined(_WIN32)
#include <linux/futex.h> /* Definition of FUTEX_* constants */
#include <sys/syscall.h> /* Definition of SYS_* constants */
#include <unistd.h>
#else
#include <synchapi.h>
// Don't pull in all WIN32 headers for INFINITE. Causes too many problems.
#ifndef INFINITE
#define INFINITE 0xffffffff
#endif
#endif

#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/LogManager.h>

#include <FEXCore/Utils/SpinWaitLock.h>

namespace FEXCore::Utils::WritePriorityMutex {

#ifdef ARCHITECTURE_arm64
FEX_DEFAULT_VISIBILITY extern bool SupportsLSEAtomics;
#endif

// A custom mutex that prioritizes exclusive locks.
// In highly contested scenarios, this can help minimize overall contention time.
//
// Features:
//  - Up to 32767 pending exclusive locks ("writers")
//  - Up to 32767 pending shared_locks ("readers")
//  - Low-overhead waiting via WFE with a fallback to futex on timeout
//  - Direct writer->reader hand-off and vice-versa to further reduce overhead
//
// Trade-offs:
//  - No guaranteed order of wake-ups besides prioritizing writers
//  - No support for recursive locking
//  - We can't use FUTEX_LOCK_PI to enable priority inheritance
class Mutex final {
public:
  Mutex() = default;

  // Move-only type
  Mutex(const Mutex&) = delete;
  Mutex& operator=(const Mutex&) = delete;
  Mutex(Mutex&& rhs) = delete;
  Mutex& operator=(Mutex&&) = delete;

  void lock() {
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);

    // Try a non-blocking lock first.
    uint32_t Expected = 0;
    if (AtomicFutex.compare_exchange_strong(Expected, WRITE_OWNED_BIT, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return;
    }

    // Try a quick WFE write-lock only when no writer is already queued on the futex.
    if ((Expected & WRITE_WAITER_COUNT_MASK) == 0 && Attempt_WFE_WriteLock()) {
      return;
    }

    // Still couldn't get it. Start waiting.
    uint32_t Desired {};
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    Expected = AtomicFutex.load(std::memory_order_relaxed);
    do {
      // Increment the number of write waiters.
      Desired = Expected + WRITE_WAITER_INCREMENT;

      LOGMAN_THROW_A_FMT((Desired & WRITE_WAITER_COUNT_MASK) != 0, "Overflow in write-waiters!");
    } while (AtomicFutex.compare_exchange_strong(Expected, Desired, std::memory_order_acq_rel, std::memory_order_acquire) == false);
#else
    // Increment the number of writers waiting. The following loop will attempt to acquire the write-lock while decrementing the waiter count.
    Expected = AtomicFutex.fetch_add(WRITE_WAITER_INCREMENT);
    Desired = Expected + WRITE_WAITER_INCREMENT;
#endif

    // Thread added to waiter list.
    Expected = Desired;

    while (true) {
      bool Sleep = false;

      do {
        if ((Expected & WRITE_OWNED_BIT) == 0 && (Expected & READ_OWNER_COUNT_MASK) == 0) {
          // If not write-owned, and no read-owners, try to acquire.
          LOGMAN_THROW_A_FMT((Expected & WRITE_WAITER_COUNT_MASK) != 0, "Underflow in write-waiters!");

          // Add write-owned bit.
          Desired = Expected | WRITE_OWNED_BIT;

          // Remove ourselves from the wait list.
          Desired -= WRITE_WAITER_INCREMENT;

          Sleep = false;
        } else {
          // Already write-owned or read-locked. Go to sleep.
          Desired = Expected;
          Sleep = true;
          break;
        }

      } while (AtomicFutex.compare_exchange_strong(Expected, Desired, std::memory_order_acq_rel, std::memory_order_acquire) == false);

      if (!Sleep) {
        // Acquired early.
        LOGMAN_THROW_A_FMT((Desired & WRITE_OWNED_BIT) == WRITE_OWNED_BIT, "Somehow acquired a write-lock without it being set!");
        return;
      }

      // Two paths to get here.
      // Desired[31] = 1 (WRITE_OWNED_BIT)
      // OR
      // Desired[15:0] != 0 (READ_OWNER_COUNT_MASK)
      // Meaning that there was already a writer that owned the lock, or reads were owning it.
      // This thread already incremented `WRITE_WAITER_INCREMENT` before this loop.
      // - Linux waits for the full 32-bits to change (With bitset wakeup).
      // - Win32 also waits for the full 32-bits to change (with offset addr on the reader side to reduce stampeding).
      FutexWaitForWriteAvailable(Desired);

      Expected = AtomicFutex.load(std::memory_order_relaxed);
    }
  }

  void lock_shared() {
    // Try an uncontended lock first.
    if (try_lock_shared()) {
      return;
    }

    // Try a quick WFE read-lock.
    if (Attempt_WFE_ReadLock()) {
      return;
    }

    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);

    uint32_t Expected = AtomicFutex.load(std::memory_order_relaxed);
    uint32_t Desired {};

    while (true) {
      bool Sleep = false;
      do {
        if ((Expected & WRITE_OWNED_BIT) == 0 && (Expected & WRITE_WAITER_COUNT_MASK) == 0) {
          // If no write-owner and no write-waiting, try and acquire.

          Desired = Expected + READ_OWNER_INCREMENT;
          LOGMAN_THROW_A_FMT((Desired & READ_OWNER_COUNT_MASK) != 0, "Overflow in read-owners!");
          Sleep = false;
        } else {
          // Waiting for lock to become available. Add to waiters.
          Desired = Expected | READ_WAITER_BIT;
          Sleep = true;
        }
      } while (AtomicFutex.compare_exchange_strong(Expected, Desired, std::memory_order_acq_rel, std::memory_order_acquire) == false);

      if (!Sleep) {
        // Acquired early.
        LOGMAN_THROW_A_FMT((Desired & WRITE_OWNED_BIT) != WRITE_OWNED_BIT, "Somehow read-locked and got a write lock!");
        return;
      }

      // Only one path to get here.
      // Desired[31][29:16] != 0 (Either writer-owned, or writer-waiting)
      // Desired[30][15:0]  == READ_WAIT_BIT and number of read-owners (draining to zero as write-side is set)
      // - Linux waits for full 32-bit futex.
      // - Win32 waits for upper 16-bits to not match (Either zero writer owned, writer-wait is draining, and `READ_WAITER_BIT` changed).
      // Can get some spurious wake-ups which will `or` the `READ_WAITER_BIT` again, which does nothing.
      FutexWaitForReadAvailable(Desired);

      Expected = AtomicFutex.load(std::memory_order_relaxed);
    }
  }

  void unlock() {
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);

    uint32_t Expected = AtomicFutex.load(std::memory_order_relaxed);
    uint32_t Desired {};
    do {
      LOGMAN_THROW_A_FMT((Expected & WRITE_OWNED_BIT) == WRITE_OWNED_BIT, "Trying to write-unlock something not write-locked!");
      // Remove the exclusive lock bit.
      Desired = Expected & ~WRITE_OWNED_BIT;

      // If no more writers, then make sure to clear the read-waiters bit as well.
      if ((Desired & WRITE_WAITER_COUNT_MASK) == 0) {
        Desired &= ~READ_WAITER_BIT;
      }
    } while (AtomicFutex.compare_exchange_strong(Expected, Desired, std::memory_order_acq_rel, std::memory_order_acquire) == false);

    // `Expected` has old value. Containing `READ_WAITER_BIT` which was just masked off, and also `WRITE_WAITER_COUNT_MASK`.
    //
    // Two paths here to be careful about dead-locking other waiters:
    // - If there are any writers waiting, those get priority to wake.
    // - If there are zero writers waiting, and there are read waiters then make sure to wake them all.
    // Failure to send wake events can cause readers to "infinitely" hang! (ignoring spurious wake-up).
    if ((Expected & WRITE_WAITER_COUNT_MASK)) {
      // Handle write-write handoff.
      FutexWakeWriter();
    } else if ((Expected & READ_WAITER_BIT)) {
      // Handle write-reader handoff.
      FutexWakeReaders();
    }
  }

  void unlock_shared() {
    uint32_t Desired {};
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);
    uint32_t Expected = AtomicFutex.load(std::memory_order_relaxed);
    do {
      LOGMAN_THROW_A_FMT((Expected & WRITE_OWNED_BIT) != WRITE_OWNED_BIT, "Trying to read-unlock something write-locked!");
      LOGMAN_THROW_A_FMT((Expected & READ_OWNER_COUNT_MASK) != 0, "Trying to read-unlock something not read-locked!");

      // Decrement the shared counter.
      Desired = Expected - READ_OWNER_INCREMENT;
    } while (AtomicFutex.compare_exchange_strong(Expected, Desired, std::memory_order_acq_rel, std::memory_order_acquire) == false);
#else
    Desired = FetchSubRelease(&Futex, READ_OWNER_INCREMENT) - READ_OWNER_INCREMENT;
#endif

    // Handle read->write handoff if there are any waiting writers, and no readers left.
    // Only one path here but still need to be careful to not dead-lock waiting writers.
    // - If there are waiters /but/ this is not the final unlock_shared, then don't wake writer.
    //   - Writer would wake and immediately sleep again if we woke on every unlock_shared.
    // - If there are waiters and this is the final unlock_shared, then wake a /single/ writer.
    // - We ignore any reader-waiters here as they must wait their turn for writers that are waiting.
    if ((Desired & WRITE_WAITER_COUNT_MASK) && (Desired & READ_OWNER_COUNT_MASK) == 0) {
      FutexWakeWriter();
    }
  }

  bool try_lock() {
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);

    uint32_t Expected = 0;

    // Try and grab the owned bit.
    uint32_t Desired = WRITE_OWNED_BIT;

    // try to CAS immediately.
    return AtomicFutex.compare_exchange_strong(Expected, Desired, std::memory_order_acq_rel, std::memory_order_acquire);
  }

  // Fails only if a writer owns the lock or is waiting for it.
  bool try_lock_shared() {
#ifdef ARCHITECTURE_arm64
    if (HasLSEAtomics()) [[likely]] {
      bool NeedsWake = false;
      if (TryLockSharedSpeculativeLSE(&NeedsWake)) [[likely]] {
        return true;
      }
      if (NeedsWake) [[unlikely]] {
        FutexWakeWriter();
      }
      return false;
    }
#else
    bool NeedsWake = false;
    if (TryLockSharedSpeculative(&NeedsWake)) [[likely]] {
      return true;
    }
    if (NeedsWake) [[unlikely]] {
      FutexWakeWriter();
    }
    return false;
#endif

#ifdef ARCHITECTURE_arm64
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);
    uint32_t Expected = AtomicFutex.load(std::memory_order_relaxed);

    // A failed CAS reloads Expected. Retry until a writer shows up: a CAS that lost only to another reader
    // must not fail the lock. Lock-free, since every failed CAS means another thread's update succeeded.
    while ((Expected & (WRITE_OWNED_BIT | WRITE_WAITER_COUNT_MASK | READ_OWNER_OVERFLOW_GUARD)) == 0) {
      // Try to add reader.
      uint32_t Desired = Expected + READ_OWNER_INCREMENT;
      LOGMAN_THROW_A_FMT((Desired & READ_OWNER_COUNT_MASK) != 0, "Overflow in read-owners!");

      if (AtomicFutex.compare_exchange_strong(Expected, Desired, std::memory_order_acquire, std::memory_order_relaxed)) {
        return true;
      }
    }

    // Exclusively owned or has a list of waiting owners. Can't pass.
    return false;
#endif
  }

  // Non-blocking shared lock without assertions or logging, safe to call from NoFP/NoSIMD code.
  // If OutWakeOnUndo is non-null, any writer wake needed when undoing a speculative acquisition
  // that raced with an arriving writer is reported in *OutWakeOnUndo instead of waking inline.
#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  bool TryLockSharedNoFP(bool* OutWakeOnUndo = nullptr) {
#ifdef ARCHITECTURE_arm64
    if (HasLSEAtomics()) [[likely]] {
      bool NeedsWake = false;
      if (TryLockSharedSpeculativeLSE(&NeedsWake)) [[likely]] {
        return true;
      }
      if (NeedsWake) [[unlikely]] {
        if (OutWakeOnUndo) {
          *OutWakeOnUndo = true;
        } else {
          FutexWakeWriterNoFP();
        }
      }
      return false;
    }

    uint32_t Expected = __atomic_load_n(&Futex, __ATOMIC_RELAXED);

    // Same retry rule as try_lock_shared. Use compiler builtins directly so NoFP
    // callers never emit a call to an out-of-line std::atomic_ref COMDAT instantiation.
    while ((Expected & (WRITE_OWNED_BIT | WRITE_WAITER_COUNT_MASK | READ_OWNER_OVERFLOW_GUARD)) == 0) {
      uint32_t Desired = Expected + READ_OWNER_INCREMENT;

      if (__atomic_compare_exchange_n(&Futex, &Expected, Desired, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        return true;
      }
    }

    return false;
#else
    bool NeedsWake = false;
    if (TryLockSharedSpeculative(&NeedsWake)) [[likely]] {
      return true;
    }
    if (NeedsWake) [[unlikely]] {
      if (OutWakeOnUndo) {
        *OutWakeOnUndo = true;
      } else {
        FutexWakeWriterNoFP();
      }
    }
    return false;
#endif
  }

  // Shared unlock without assertions, logging, or external calls, safe to call from NoFP/NoSIMD code.
  // Returns true if a waiting writer must be woken via WakeWriterAfterNoFP() outside the NoFP section.
#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  bool UnlockSharedNoFPNeedsWake() {
    const uint32_t Desired = FetchSubRelease(&Futex, READ_OWNER_INCREMENT) - READ_OWNER_INCREMENT;
    return (Desired & WRITE_WAITER_COUNT_MASK) && (Desired & READ_OWNER_COUNT_MASK) == 0;
  }

  void WakeWriterAfterNoFP() {
    FutexWakeWriter();
  }

  // Shared unlock without assertions, logging, or libc/PLT calls, safe to call from NoFP/NoSIMD code.
#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  void UnlockSharedNoFP() {
    if (UnlockSharedNoFPNeedsWake()) {
      FutexWakeWriterNoFP();
    }
  }

#if !defined(_WIN32)
  // Initialize the internal mutex object to its default initializer state.
  // Should only ever be used in the child process when a Linux fork() has occured.
  void StealAndDropActiveLocks() {
    Futex = 0;
  }
#endif

private:

#ifdef ARCHITECTURE_arm64
  static inline bool HasLSEAtomics() {
#if defined(__ARM_FEATURE_ATOMICS)
    return true;
#else
    return SupportsLSEAtomics;
#endif
  }

#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  static uint32_t LSEFetchAddAcquire(uint32_t* Addr, uint32_t Inc) {
#if defined(__ARM_FEATURE_ATOMICS)
    return __atomic_fetch_add(Addr, Inc, __ATOMIC_ACQUIRE);
#else
    uint32_t Old;
    __asm__ volatile(
      ".arch_extension lse\n\t"
      "ldadda %w[Inc], %w[Old], [%[Addr]]\n\t"
      ".arch_extension nolse\n\t"
      : [Old] "=&r"(Old)
      : [Inc] "r"(Inc), [Addr] "r"(Addr)
      : "memory");
    return Old;
#endif
  }

#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  static uint32_t LSEFetchAddRelease(uint32_t* Addr, uint32_t Inc) {
#if defined(__ARM_FEATURE_ATOMICS)
    return __atomic_fetch_add(Addr, Inc, __ATOMIC_RELEASE);
#else
    uint32_t Old;
    __asm__ volatile(
      ".arch_extension lse\n\t"
      "ldaddl %w[Inc], %w[Old], [%[Addr]]\n\t"
      ".arch_extension nolse\n\t"
      : [Old] "=&r"(Old)
      : [Inc] "r"(Inc), [Addr] "r"(Addr)
      : "memory");
    return Old;
#endif
  }

  // Wait-free speculative shared lock using ARMv8.1 LSE ldadda.
  // Fails without modifying Futex if a writer is already observed; on a rare race where a writer
  // arrives between the relaxed check and ldadda, undoes the increment via ldaddl and reports
  // whether a waiting writer must be woken.
#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  bool TryLockSharedSpeculativeLSE(bool* OutNeedsWake) {
    const uint32_t Pre = __atomic_load_n(&Futex, __ATOMIC_RELAXED);
    if ((Pre & (WRITE_OWNED_BIT | WRITE_WAITER_COUNT_MASK | READ_OWNER_OVERFLOW_GUARD)) != 0) [[unlikely]] {
      return false;
    }

    const uint32_t Old = LSEFetchAddAcquire(&Futex, READ_OWNER_INCREMENT);
    if ((Old & (WRITE_OWNED_BIT | WRITE_WAITER_COUNT_MASK | READ_OWNER_OVERFLOW_GUARD)) == 0) [[likely]] {
      return true;
    }

    const uint32_t UndoNew = LSEFetchAddRelease(&Futex, static_cast<uint32_t>(-READ_OWNER_INCREMENT)) - READ_OWNER_INCREMENT;
    if ((UndoNew & WRITE_WAITER_COUNT_MASK) && (UndoNew & (WRITE_OWNED_BIT | READ_OWNER_COUNT_MASK)) == 0) {
      *OutNeedsWake = true;
    }
    return false;
  }
#else
#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  bool TryLockSharedSpeculative(bool* OutNeedsWake) {
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);
    const uint32_t Pre = AtomicFutex.load(std::memory_order_relaxed);
    if ((Pre & (WRITE_OWNED_BIT | WRITE_WAITER_COUNT_MASK | READ_OWNER_OVERFLOW_GUARD)) != 0) [[unlikely]] {
      return false;
    }

    const uint32_t Old = AtomicFutex.fetch_add(READ_OWNER_INCREMENT, std::memory_order_acquire);
    if ((Old & (WRITE_OWNED_BIT | WRITE_WAITER_COUNT_MASK | READ_OWNER_OVERFLOW_GUARD)) == 0) [[likely]] {
      return true;
    }

    const uint32_t UndoNew = AtomicFutex.fetch_sub(READ_OWNER_INCREMENT, std::memory_order_release) - READ_OWNER_INCREMENT;
    if ((UndoNew & WRITE_WAITER_COUNT_MASK) && (UndoNew & (WRITE_OWNED_BIT | READ_OWNER_COUNT_MASK)) == 0) {
      *OutNeedsWake = true;
    }
    return false;
  }
#endif

#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  static uint32_t FetchSubRelease(uint32_t* Addr, uint32_t Dec) {
#ifdef ARCHITECTURE_arm64
    if (HasLSEAtomics()) [[likely]] {
      return LSEFetchAddRelease(Addr, static_cast<uint32_t>(-Dec));
    }
    return __atomic_fetch_sub(Addr, Dec, __ATOMIC_RELEASE);
#elif defined(__clang__) || defined(__GNUC__)
    return __atomic_fetch_sub(Addr, Dec, __ATOMIC_RELEASE);
#else
    auto AtomicAddr = std::atomic_ref<uint32_t>(*Addr);
    return AtomicAddr.fetch_sub(Dec, std::memory_order_release);
#endif
  }

#if !defined(_WIN32)
  void FutexWaitForWriteAvailable(uint32_t Expected) {
    ::syscall(SYS_futex, &Futex, FUTEX_PRIVATE_FLAG | FUTEX_WAIT_BITSET, Expected, nullptr, nullptr, FUTEX_BITSET_WAIT_WRITERS);
  }

  // Read-lock waiting for writers to drain out.
  void FutexWaitForReadAvailable(uint32_t Expected) {
    ::syscall(SYS_futex, &Futex, FUTEX_PRIVATE_FLAG | FUTEX_WAIT_BITSET, Expected, nullptr, nullptr, FUTEX_BITSET_WAIT_READERS);
  }

  // Read-Lock or Write-lock unlocked, wake one writer.
  // - Read->Write handoff.
  // - Write->Write handoff.
  void FutexWakeWriter() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ::syscall(SYS_futex, &Futex, FUTEX_PRIVATE_FLAG | FUTEX_WAKE_BITSET, 1, nullptr, nullptr, FUTEX_BITSET_WAIT_WRITERS);
  }

  // Write-lock unlocked, wake read-locks waiting.
  void FutexWakeReaders() {
    // Wake all readers.
    ::syscall(SYS_futex, &Futex, FUTEX_PRIVATE_FLAG | FUTEX_WAKE_BITSET, INT_MAX, nullptr, nullptr, FUTEX_BITSET_WAIT_READERS);
  }

#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  void FutexWakeWriterNoFP() {
#if defined(ARCHITECTURE_arm64)
    register uint64_t x0 __asm__("x0") = reinterpret_cast<uint64_t>(&Futex);
    register uint64_t x1 __asm__("x1") = FUTEX_PRIVATE_FLAG | FUTEX_WAKE_BITSET;
    register uint64_t x2 __asm__("x2") = 1;
    register uint64_t x3 __asm__("x3") = 0;
    register uint64_t x4 __asm__("x4") = 0;
    register uint64_t x5 __asm__("x5") = FUTEX_BITSET_WAIT_WRITERS;
    register uint64_t x8 __asm__("x8") = SYS_futex;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x8) : "memory");
#else
    FutexWakeWriter();
#endif
  }
#else
  // Writers wait for the full 32-bit futex.
  void FutexWaitForWriteAvailable(uint32_t Expected) {
    WaitOnAddress(&Futex, &Expected, sizeof(Futex), INFINITE);
  }

  // Readers wait for Futex bits [31:16] to be zero.
  void FutexWaitForReadAvailable(uint32_t Expected) {
    auto ReadWaiterAddress = reinterpret_cast<uint8_t*>(&Futex) + 2;
    uint16_t smol_Expected = Expected >> 16;
    WaitOnAddress(ReadWaiterAddress, &smol_Expected, sizeof(smol_Expected), INFINITE);
  }

  void FutexWakeWriter() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    WakeByAddressSingle(&Futex);
  }

#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline))
#endif
  void FutexWakeWriterNoFP() {
    FutexWakeWriter();
  }

  void FutexWakeReaders() {
    auto ReadWaiterAddress = reinterpret_cast<uint8_t*>(&Futex) + 2;
    WakeByAddressAll(ReadWaiterAddress);
  }
#endif

  // Reuse the SpinWaitLock WFE implementations for read/write lock acquiring with WFE.
  // Can't reuse the spin-lock directly as some bit-representations are different.
  // WFE-write-lock is less likely to occur the more read-lock threads are participating. Can still occur so good to try.
  // WFE-read-lock is actually quite likely to succeed.
  // Return: true if the lock was acquired.
#ifdef ARCHITECTURE_arm64
  static uint64_t GetWFESpinDuration() {
    // Read CNTFRQ_EL0 directly rather than SpinWaitLock::CycleCounterFrequency to avoid
    // static-initialization-order dependence if contended before dynamic globals run.
    static const uint64_t Duration = []() {
      uint64_t Freq {};
      __asm("mrs %[Res], CNTFRQ_EL0" : [Res] "=r"(Freq));
      return Freq / CYCLECOUNT_DIVISOR;
    }();
    return Duration;
  }
#endif

  bool Attempt_WFE_WriteLock() {
#ifdef ARCHITECTURE_arm64
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);
    uint32_t Expected = AtomicFutex.load(std::memory_order_acquire);
    if ((Expected & WRITE_WAITER_COUNT_MASK) != 0) {
      return false;
    }

    const auto Begin = FEXCore::Utils::SpinWaitLock::GetCycleCounterRelaxed();
    const auto Duration = GetWFESpinDuration();

    // Cap WFE wakeups so sustained reader traffic (which mutates Futex before WRITE_WAITER_INCREMENT
    // is published) exits promptly to set WRITE_WAITER_INCREMENT instead of bouncing ldaxr+wfe for 10 us.
    for (uint32_t Iter = 0; Iter < MAX_WRITE_WFE_ITERS; ++Iter) {
      if (Iter != 0) {
        Expected = AtomicFutex.load(std::memory_order_acquire);
      }
      if (Expected == 0) {
        if (AtomicFutex.compare_exchange_strong(Expected, WRITE_OWNED_BIT, std::memory_order_acq_rel, std::memory_order_acquire)) {
          return true;
        }
      }
      if ((Expected & WRITE_WAITER_COUNT_MASK) != 0) {
        // Another writer is already queued on the futex; join the queue instead of churning WFE.
        break;
      }

      Expected = FEXCore::Utils::SpinWaitLock::LoadExclusive(&Futex);
      if (Expected == 0) {
        if (AtomicFutex.compare_exchange_strong(Expected, WRITE_OWNED_BIT, std::memory_order_acq_rel, std::memory_order_acquire)) {
          return true;
        }
      } else if ((Expected & WRITE_WAITER_COUNT_MASK) == 0) {
        Expected = FEXCore::Utils::SpinWaitLock::WFELoadAtomic(&Futex);
        if (Expected == 0) {
          if (AtomicFutex.compare_exchange_strong(Expected, WRITE_OWNED_BIT, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
          }
        }
      } else {
        __asm__ volatile("clrex" ::: "memory");
      }

      if ((Expected & WRITE_WAITER_COUNT_MASK) != 0) {
        break;
      }

      // Check the spin budget on every iteration: on ARM64 a single quiet WFE can sleep up to the
      // ~100 us event-stream period, so skipping iterations would stretch the wait well past Duration.
      if ((FEXCore::Utils::SpinWaitLock::GetCycleCounterRelaxed() - Begin) >= Duration) {
        break;
      }
    }
#endif

    return false;
  }

  // Return: true if the lock was acquired.
  bool Attempt_WFE_ReadLock() {
#ifdef ARCHITECTURE_arm64
    // Spin on a WFE for a short-amount of time, waiting for write-owned and writer-count to be zero.
    //  - Attempt to acquire read-lock at that point.
    //  - Don't add read-waiters bit on failure, return false.
    auto AtomicFutex = std::atomic_ref<uint32_t>(Futex);
    constexpr uint32_t WRITER_MASK = WRITE_OWNED_BIT | WRITE_WAITER_COUNT_MASK;
    auto ShouldBailToFutex = [](uint32_t Val) {
      // While any writer is queued on the futex, readers cannot acquire until every queued writer
      // wakes, runs, and drains WRITE_WAITER_COUNT_MASK to zero; spinning in WFE only causes monitor
      // wake storms on every writer handoff. Likewise bail if readers are already queued.
      return (Val & WRITE_WAITER_COUNT_MASK) != 0 || ((Val & READ_WAITER_BIT) != 0 && (Val & WRITE_OWNED_BIT) != 0);
    };

    uint32_t Expected = AtomicFutex.load(std::memory_order_acquire);
    if (ShouldBailToFutex(Expected)) {
      return false;
    }

    const auto Begin = FEXCore::Utils::SpinWaitLock::GetCycleCounterRelaxed();
    const auto Duration = GetWFESpinDuration();

    for (uint32_t Iter = 0; Iter < MAX_READ_WFE_ITERS; ++Iter) {
      if (Iter != 0) {
        Expected = AtomicFutex.load(std::memory_order_acquire);
      }
      if ((Expected & WRITER_MASK) == 0) {
        if (try_lock_shared()) {
          return true;
        }
        Expected = AtomicFutex.load(std::memory_order_relaxed);
      }
      if (ShouldBailToFutex(Expected)) {
        break;
      }

      Expected = FEXCore::Utils::SpinWaitLock::LoadExclusive(&Futex);
      if ((Expected & WRITER_MASK) == 0) {
        __asm__ volatile("clrex" ::: "memory");
        if (try_lock_shared()) {
          return true;
        }
        Expected = AtomicFutex.load(std::memory_order_relaxed);
      } else if (!ShouldBailToFutex(Expected)) {
        Expected = FEXCore::Utils::SpinWaitLock::WFELoadAtomic(&Futex);
        if ((Expected & WRITER_MASK) == 0) {
          if (try_lock_shared()) {
            return true;
          }
          Expected = AtomicFutex.load(std::memory_order_relaxed);
        }
      } else {
        __asm__ volatile("clrex" ::: "memory");
      }

      if (ShouldBailToFutex(Expected)) {
        break;
      }

      // Check the spin budget on every iteration so a single quiet WFE cannot stretch past Duration.
      if ((FEXCore::Utils::SpinWaitLock::GetCycleCounterRelaxed() - Begin) >= Duration) {
        break;
      }
    }
#endif

    return false;
  }

  constexpr static uint32_t WRITE_OWNED_BIT = 1U << 31;
  constexpr static uint32_t READ_WAITER_BIT = 1U << 30;
  constexpr static uint32_t WRITE_WAITER_OFFSET = 16;
  constexpr static uint32_t WRITE_WAITER_INCREMENT = 1U << WRITE_WAITER_OFFSET;
  constexpr static uint32_t READ_OWNER_INCREMENT = 1;

  // Count masks
  constexpr static uint32_t WRITE_WAITER_COUNT_MASK = 0x3FFFU << WRITE_WAITER_OFFSET;
  constexpr static uint32_t READ_OWNER_COUNT_MASK = 0xFFFFU;
  // Bit 15 guards against speculative fetch_add overflowing READ_OWNER_COUNT_MASK into WRITE_WAITER_COUNT_MASK
  // (up to 32767 active readers plus 32767 concurrent speculative readers remain strictly within bits [15:0]).
  constexpr static uint32_t READ_OWNER_OVERFLOW_GUARD = 0x8000U;

  // Independent futex bit-set masks.
  // Wait for readers to drain.
  constexpr static uint32_t FUTEX_BITSET_WAIT_READERS = 1U << 0;
  // Wait for writers to drain.
  constexpr static uint32_t FUTEX_BITSET_WAIT_WRITERS = 1U << 1;

  // Bounded WFE spin iteration caps to avoid cache-line thrashing under sustained concurrent traffic.
  constexpr static uint32_t MAX_WRITE_WFE_ITERS = 16;
  constexpr static uint32_t MAX_READ_WFE_ITERS = 64;

  // Only spin on WFE for 0.01ms (10k ns).
  constexpr static uint64_t CYCLECOUNT_DIVISOR = 1'000'000'000ULL / 10'000U;

  // Layout:
  //    Bits[31]: Write-lock bit.
  //    Bits[30]: Read-waiter bit.
  // Bits[29:16]: Write-waiter count.
  //  Bits[15:0]: Read-owner count.
  uint32_t Futex {};
};
} // namespace FEXCore::Utils::WritePriorityMutex
