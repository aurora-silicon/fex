// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <limits>
#include <mutex>
#include <shared_mutex>

namespace FEX::Windows {
// Orders the Wine memory notification hooks against each other and against code invalidation.
//
// The tracker's executable ranges must change in the same order as the memory they mirror: if a free's after-hook ran
// after an allocation that reused the freed range had already been tracked as executable, it would drop that
// allocation's range. A hook pair that may add executable memory therefore holds the order lock exclusively, together
// with ThreadMutex, from its before-hook, ahead of the system call, until its after-hook has updated the tracker.
//
// Every other hook pair can only remove executable ranges, and removals commute, so it holds the order lock shared
// across the system call. Nothing can make memory executable in between, so a range with no executable memory when the
// call returns had none before it either: no translated code or decoder cache entry depends on it, and the after-hook
// leaves both the tracker and ThreadMutex alone. Only a range that does overlap executable memory takes ThreadMutex,
// and only after the system call.
//
// Wine runs each before-hook, system call and after-hook inside one syscall callback, where a thread suspends only
// once the callback is done, so neither lock is held by a suspended thread.
//
// TrackerT provides IsExecutableProt(Prot), IntersectsExecutable(Address, Size), and, called with ThreadMutex held,
// HandleMemoryProtectionNotification(Address, Size, Prot) and InvalidateAlignedInterval(Address, Size, Free).
// Changes to what IsExecutableProt returns must be made under LockExclusive.
template<typename ThreadMutexT>
class MemoryNotifyLock {
public:
  enum class Mode : uint8_t { Shared, Exclusive };

  explicit MemoryNotifyLock(ThreadMutexT& ThreadMutex)
    : ThreadMutex {ThreadMutex} {}

  // For hooks that may add executable memory: executable/exec-intersecting protection changes and image mappings.
  void LockExclusive() {
    OrderMutex.lock();
    ThreadMutex.lock();
  }

  void UnlockExclusive() {
    ThreadMutex.unlock();
    OrderMutex.unlock();
  }

  // NtAllocateVirtualMemory before-hook, with the requested range. ProtIgnored is set for MEM_RESET(_UNDO), which keep
  // the current protection. Returns the mode to pass to EndAlloc.
  template<typename TrackerT>
  Mode BeginAlloc(TrackerT& Tracker, uint64_t Address, uint64_t Size, uint32_t Prot, bool ProtIgnored) {
    OrderMutex.lock_shared();
    // Without an address the allocation gets unused memory. Making executable memory non-executable stays exclusive,
    // so it can't interleave with an SMC fault restoring write access to the same page.
    if (ProtIgnored || (!Tracker.IsExecutableProt(Prot) && (!Address || !Tracker.IntersectsExecutable(Address, Size)))) {
      return Mode::Shared;
    }
    OrderMutex.unlock_shared();
    LockExclusive();
    return Mode::Exclusive;
  }

  // NtAllocateVirtualMemory after-hook, with the allocated range. Apply is set if the allocation succeeded and set Prot.
  template<typename TrackerT>
  void EndAlloc(TrackerT& Tracker, Mode M, uint64_t Address, uint64_t Size, uint32_t Prot, bool Apply) {
    if (M == Mode::Exclusive) {
      if (Apply) {
        Tracker.HandleMemoryProtectionNotification(Address, Size, Prot);
      }
      UnlockExclusive();
      return;
    }

    // Memory released without a notification (by a thread FEX doesn't run) can still be tracked as executable.
    if (Apply && Tracker.IntersectsExecutable(Address, Size)) {
      std::scoped_lock Lock(ThreadMutex);
      Tracker.HandleMemoryProtectionNotification(Address, Size, Prot);
    }
    OrderMutex.unlock_shared();
  }

  // NtFreeVirtualMemory before-hook. The range isn't known yet: a MEM_RELEASE of a whole allocation passes size 0.
  void BeginFree() {
    OrderMutex.lock_shared();
  }

  // NtFreeVirtualMemory after-hook, with the freed range.
  template<typename TrackerT>
  void EndFree(TrackerT& Tracker, uint64_t Address, uint64_t Size, bool Success) {
    if (Success && Tracker.IntersectsExecutable(Address, Size)) {
      std::scoped_lock Lock(ThreadMutex);
      Tracker.InvalidateAlignedInterval(Address, Size, true);
    }
    OrderMutex.unlock_shared();
  }

  // NtProtectVirtualMemory before-hook, with the requested range. Returns the mode to pass to EndProtect.
  template<typename TrackerT>
  Mode BeginProtect(TrackerT& Tracker, uint64_t Address, uint64_t Size, uint32_t Prot) {
    OrderMutex.lock_shared();
    // Non-executable protection changes over memory not tracked as executable cannot add executable memory
    // or affect translated code or ARM64EC fast leaves. Holding OrderMutex shared prevents any concurrent
    // hook from adding executable memory (or toggling DEP) until the system call completes. Making executable
    // memory non-executable stays exclusive so it cannot interleave with an SMC fault restoring write access.
    if (Address && Size && Size <= (std::numeric_limits<uint64_t>::max() - Address) && !Tracker.IsExecutableProt(Prot) &&
        !Tracker.IntersectsExecutable(Address, Size)) {
      return Mode::Shared;
    }
    OrderMutex.unlock_shared();
    LockExclusive();
    return Mode::Exclusive;
  }

  // NtProtectVirtualMemory after-hook, with the protected range. Apply is set if the call succeeded.
  // OnApplyLocked runs under ThreadMutex right before HandleMemoryProtectionNotification when updating.
  template<typename TrackerT, typename OnApplyLockedFn>
  void EndProtect(TrackerT& Tracker, Mode M, uint64_t Address, uint64_t Size, uint32_t Prot, bool Apply,
                  OnApplyLockedFn&& OnApplyLocked) {
    if (M == Mode::Exclusive) {
      if (Apply) {
        OnApplyLocked();
        Tracker.HandleMemoryProtectionNotification(Address, Size, Prot);
      }
      UnlockExclusive();
      return;
    }

    // Defensive check if the kernel/Wine returned a wider range overlapping tracked executable memory.
    if (Apply && Tracker.IntersectsExecutable(Address, Size)) {
      std::scoped_lock Lock(ThreadMutex);
      OnApplyLocked();
      Tracker.HandleMemoryProtectionNotification(Address, Size, Prot);
    }
    OrderMutex.unlock_shared();
  }

  template<typename TrackerT>
  void EndProtect(TrackerT& Tracker, Mode M, uint64_t Address, uint64_t Size, uint32_t Prot, bool Apply) {
    EndProtect(Tracker, M, Address, Size, Prot, Apply, [] {});
  }

  // NtUnmapViewOfSection before-hook. Non-executable, non-image views that do not intersect tracked
  // executable memory stay on the shared OrderMutex fast path (blocking concurrent Protect/MapView/DEP
  // changes until EndUnmap) without acquiring ThreadMutex or CodeInvalidationMutex exclusively.
  // shortcut: a NoExec block that another thread compiles inside the view while it is unmapped on this path survives
  // the unmap; recheck the section in EndUnmap if a guest is ever seen executing a view another thread unmaps.
  template<typename TrackerT, typename OnExclusiveLockedFn>
  Mode BeginUnmap(TrackerT& Tracker, uint64_t Address, OnExclusiveLockedFn&& OnExclusiveLocked) {
    OrderMutex.lock_shared();
    const auto Info = Tracker.QueryContainingSection(Address);
    if (!Info.HasExecutableOrImage && (!Info.SectionSize || !Tracker.IntersectsExecutable(Info.SectionStart, Info.SectionSize))) {
      return Mode::Shared;
    }
    OrderMutex.unlock_shared();
    LockExclusive();
    OnExclusiveLocked();
    return Mode::Exclusive;
  }

  template<typename TrackerT>
  void EndUnmap(TrackerT& Tracker, Mode M) {
    if (M == Mode::Exclusive) {
      Tracker.EndSectionUnmap();
      UnlockExclusive();
      return;
    }
    OrderMutex.unlock_shared();
  }

  // After memory was written behind the JIT's back (NtReadFile). Needs no ordering: code decoded from the range once
  // it is tracked as executable sees the written data, as the write had finished before this check.
  template<typename TrackerT>
  void NotifyWritten(TrackerT& Tracker, uint64_t Address, uint64_t Size) {
    if (Tracker.IntersectsExecutable(Address, Size)) {
      std::scoped_lock Lock(ThreadMutex);
      if constexpr (requires { Tracker.InvalidateDataWriteInterval(Address, Size); }) {
        Tracker.InvalidateDataWriteInterval(Address, Size);
      } else {
        Tracker.InvalidateAlignedInterval(Address, Size, false);
      }
    }
  }

private:
  std::shared_mutex OrderMutex;
  ThreadMutexT& ThreadMutex;
};
} // namespace FEX::Windows
