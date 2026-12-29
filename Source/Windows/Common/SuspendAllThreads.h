// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <chrono>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace FEX::Windows {
// Suspends every thread in `Threads` except `Self` and returns once each one has stopped.
// `Suspend(Thread)` requests a suspend and returns an optional handle to wait on; nullopt means the thread was running
// until now and is checked again on the next pass. `Wait(Handle)` blocks until that thread has stopped.
//
// `Mutex` (the lock guarding `Threads`) is held while requesting, so no thread registers mid-pass, but never while
// waiting: a thread inside a Wine syscall callback (InSyscallCallback) suspends cooperatively, only once it leaves the
// callback, and the callback may need `Mutex` first (the memory and file notification hooks). Waiting with `Mutex` held
// deadlocks against such a thread.
template<typename MutexType, typename ThreadMap, typename SuspendFn, typename WaitFn>
void SuspendAllThreads(MutexType& Mutex, const ThreadMap& Threads, typename ThreadMap::key_type Self, SuspendFn Suspend, WaitFn Wait) {
  using HandleType = typename std::invoke_result_t<SuspendFn&, typename ThreadMap::mapped_type>::value_type;

  constexpr auto InitialBackoff = std::chrono::microseconds(500);
  constexpr auto MaxBackoff = std::chrono::microseconds(50'000);
  auto Backoff = InitialBackoff;

  fextl::vector<HandleType> Pending;
  while (true) {
    bool AllSuspended = true;
    {
      std::scoped_lock Lock(Mutex);
      const size_t TargetCount = Threads.size() > 1 ? Threads.size() - 1 : 0;
      if (Pending.capacity() < TargetCount) {
        Pending.reserve(TargetCount);
      }
      for (const auto& [TID, Thread] : Threads) {
        if (TID == Self) {
          continue;
        }

        if (auto Handle = Suspend(Thread)) {
          Pending.push_back(std::move(*Handle));
        } else {
          AllSuspended = false;
        }
      }
    }

    for (const auto& Handle : Pending) {
      Wait(Handle);
    }
    // Close duplicated handles before sleeping while preserving vector capacity across passes.
    Pending.clear();

    if (AllSuspended) {
      return;
    }

    // Let threads that were running catch up before the next pass, backing off exponentially.
    std::this_thread::sleep_for(Backoff);
    Backoff = std::min(Backoff * 2, MaxBackoff);
  }
}
} // namespace FEX::Windows
