// SPDX-License-Identifier: MIT
#pragma once

#ifndef _WIN32
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

/**
 * The file descriptors that FEX keeps open while the guest runs.
 *
 * The guest shares FEX's descriptor table but doesn't know about them. Daemons close everything from 3 on, shells use dup2 to put files at
 * numbers of their choice, and some programs close whatever /proc/self/fd lists. Without a guard, FEX would then use whatever file the
 * guest opens next at these numbers.
 *
 * So they move to high numbers, where a guest rarely needs one, and the syscall handlers ask here before they close or replace a
 * descriptor. All of this is lock-free, because the guest can fork at any time.
 */
namespace FEXCore::Utils::OwnFDs {
#ifndef _WIN32
namespace Detail {
  constexpr int Free = -1;
  constexpr int Claimed = -2;

  struct Slot {
    std::atomic<int> FD {Free};
    // Where FEX reads the number, or null if it can't change.
    std::atomic<std::atomic<int>*> Owner {};
  };
  inline std::array<Slot, 32> Slots;

  // No descriptor of FEX has a lower number, so close and dup2 have only one comparison to do for nearly all numbers. Never rises.
  inline std::atomic<unsigned> Lowest {UINT_MAX};

  // 1024 is the usual limit. Higher numbers would need a larger table, which the kernel copies on each fork.
  inline int DupHigh(int FD) {
    rlimit Limit {};
    if (::getrlimit(RLIMIT_NOFILE, &Limit) != 0) {
      return -1;
    }
    const int End = static_cast<int>(std::min<rlim_t>(Limit.rlim_cur, 1024));
    return ::fcntl(FD, F_DUPFD_CLOEXEC, std::max(End - std::min(End / 2, 16), STDERR_FILENO + 1));
  }

  inline void LowerTo(int FD) {
    unsigned Current = Lowest.load(std::memory_order_relaxed);
    while (static_cast<unsigned>(FD) < Current && !Lowest.compare_exchange_weak(Current, FD, std::memory_order_relaxed))
      ;
  }

  inline int Adopt(int FD, std::atomic<int>* Owner) {
    if (FD < 0) {
      return FD;
    }
    if (const int High = DupHigh(FD); High != -1) {
      ::close(FD);
      FD = High;
    }
    if (Owner) {
      Owner->store(FD, std::memory_order_relaxed);
    }
    for (auto& Slot : Slots) {
      int Expected = Free;
      if (Slot.FD.compare_exchange_strong(Expected, Claimed)) {
        LowerTo(FD);
        Slot.Owner.store(Owner);
        Slot.FD.store(FD);
        break;
      }
    }
    return FD;
  }
} // namespace Detail

// Moves the descriptor to a high number, which it returns, and keeps the guest away from it until Release.
[[nodiscard]] inline int Adopt(int FD) {
  return Detail::Adopt(FD, nullptr);
}

// The same for a variable that FEX reads the number from each time. The number can still change if the guest wants it for itself.
inline void Adopt(std::atomic<int>& FD) {
  Detail::Adopt(FD.load(std::memory_order_relaxed), &FD);
}

[[nodiscard]] inline bool Contains(int FD) {
  if (static_cast<unsigned>(FD) < Detail::Lowest.load(std::memory_order_relaxed)) [[likely]] {
    return false;
  }
  return FD >= 0 && std::any_of(Detail::Slots.begin(), Detail::Slots.end(), [FD](const auto& Slot) { return Slot.FD.load() == FD; });
}

// The lowest one in this range, including its ends, or -1.
[[nodiscard]] inline int FirstIn(unsigned First, unsigned Last) {
  unsigned Result = UINT_MAX;
  if (Last >= Detail::Lowest.load(std::memory_order_relaxed)) {
    for (const auto& Slot : Detail::Slots) {
      const int FD = Slot.FD.load();
      if (FD >= 0 && static_cast<unsigned>(FD) >= First && static_cast<unsigned>(FD) <= Last) {
        Result = std::min(Result, static_cast<unsigned>(FD));
      }
    }
  }
  return static_cast<int>(Result);
}

// To be called before closing it.
inline void Release(int FD) {
  if (!Contains(FD)) {
    return;
  }
  for (auto& Slot : Detail::Slots) {
    int Expected = FD;
    if (Slot.FD.compare_exchange_strong(Expected, Detail::Free)) {
      return;
    }
  }
}

enum class MoveResult {
  NotOurs,
  Moved,
  Failed,
};

// Gives up this number, for a dup2 of the guest. After a move, the number still refers to FEX's file until dup2 replaces it or the caller
// closes it. Another thread that has read the number just before the move, but hasn't used it yet, gets the guest's file.
[[nodiscard]] inline MoveResult MoveAway(int FD) {
  if (!Contains(FD)) [[likely]] {
    return MoveResult::NotOurs;
  }
  for (auto& Slot : Detail::Slots) {
    if (Slot.FD.load() != FD) {
      continue;
    }
    auto* Owner = Slot.Owner.load();
    if (!Owner) {
      return MoveResult::Failed;
    }
    int NewFD = Detail::DupHigh(FD);
    if (NewFD == -1) {
      NewFD = ::fcntl(FD, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    }
    if (NewFD == -1) {
      return MoveResult::Failed;
    }
    Detail::LowerTo(NewFD);
    int Expected = FD;
    if (!Slot.FD.compare_exchange_strong(Expected, NewFD)) {
      // Another thread of the guest was faster.
      ::close(NewFD);
      break;
    }
    Owner->store(NewFD, std::memory_order_relaxed);
    return MoveResult::Moved;
  }
  return MoveResult::NotOurs;
}
#else
// The guest has no access to FEX's handles there.
[[nodiscard]] inline int Adopt(int FD) {
  return FD;
}
inline void Release(int) { }
#endif
} // namespace FEXCore::Utils::OwnFDs
