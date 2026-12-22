// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <ctime>
#include <limits>
#ifndef _WIN32
#include <linux/futex.h>
#include <sys/syscall.h>
#else
#include <algorithm>
#include <errhandlingapi.h>
#include <synchapi.h>
#include <winerror.h>
#endif
#include <unistd.h>

namespace FEXCore {
namespace detail {
template<class Rep, class Period>
inline struct timespec DurationToTimespec(const std::chrono::duration<Rep, Period>& Time) {
  struct timespec Timeout {};
  if (Time <= std::chrono::duration<Rep, Period>::zero()) {
    return Timeout;
  }

  const auto SecondsDuration = std::chrono::duration_cast<std::chrono::seconds>(Time);
  constexpr auto MaxSec = std::numeric_limits<time_t>::max();
  if (SecondsDuration.count() >= MaxSec) {
    Timeout.tv_sec = MaxSec;
    Timeout.tv_nsec = 0;
  } else {
    Timeout.tv_sec = static_cast<time_t>(SecondsDuration.count());
    auto RemainderNS = std::chrono::duration_cast<std::chrono::nanoseconds>(Time - SecondsDuration).count();
    if (RemainderNS < 0) {
      RemainderNS = 0;
    } else if (RemainderNS >= 1'000'000'000L) {
      RemainderNS = 999'999'999L;
    }
    Timeout.tv_nsec = static_cast<long>(RemainderNS);
  }
  return Timeout;
}

inline std::chrono::steady_clock::time_point
ComputeSaturatedSteadyDeadline(std::chrono::steady_clock::time_point Now, const struct timespec& Timeout) {
  const auto RemainingMax = std::chrono::steady_clock::time_point::max() - Now;
  const auto RemainingMaxSec = std::chrono::duration_cast<std::chrono::seconds>(RemainingMax);
  const auto RemainingMaxNsec = std::chrono::duration_cast<std::chrono::nanoseconds>(RemainingMax - RemainingMaxSec);

  if (static_cast<int64_t>(Timeout.tv_sec) > RemainingMaxSec.count() ||
      (static_cast<int64_t>(Timeout.tv_sec) == RemainingMaxSec.count() &&
       static_cast<int64_t>(Timeout.tv_nsec) >= RemainingMaxNsec.count())) {
    return std::chrono::steady_clock::time_point::max();
  }

  return Now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                 std::chrono::seconds(Timeout.tv_sec) + std::chrono::nanoseconds(Timeout.tv_nsec));
}
} // namespace detail
/**
 * @brief A condition variable that is robust against use of longjmp in signal handlers.
 *
 * This is opposed to common `std::condition_variable` implementations:
 * Longjmp'ing in a signal handler while interrupting a pending `wait_for()`
 * call can leave the condition variable in an invalid state that breaks later
 * uses of that object and may cause hangs as a consequence.
 */
#ifndef _WIN32
class InterruptableConditionVariable final {
public:
  bool Wait(struct timespec* Timeout = nullptr) {
    uint32_t Expected = SIGNALED;
    uint32_t Desired = UNSIGNALED;

    // If the mutex was already signaled then we can early exit
    if (Mutex.compare_exchange_strong(Expected, Desired)) {
      return true;
    }

    if (!Timeout) {
      while (true) {
        constexpr int Op = FUTEX_WAIT | FUTEX_PRIVATE_FLAG;
        // WAIT will keep sleeping on the futex word while it is `val`
        ::syscall(SYS_futex, &Mutex, Op,
                  Desired, // val
                  nullptr, // Timeout/val2
                  nullptr, // Addr2
                  0);      // val3

        Expected = SIGNALED;
        if (Mutex.compare_exchange_strong(Expected, Desired)) {
          return true;
        }
      }
    }

    constexpr long NanosecondsPerSecond = 1'000'000'000L;
    if (Timeout->tv_sec < 0 || Timeout->tv_nsec < 0 || Timeout->tv_nsec >= NanosecondsPerSecond ||
        (Timeout->tv_sec == 0 && Timeout->tv_nsec == 0)) {
      return false;
    }

    // Use an absolute CLOCK_MONOTONIC deadline via FUTEX_WAIT_BITSET so EINTR or
    // spurious wakeups cannot restart the relative timeout from scratch.
    struct timespec AbsDeadline {};
    if (::clock_gettime(CLOCK_MONOTONIC, &AbsDeadline) != 0) {
      return false;
    }

    constexpr time_t MaxSec = std::numeric_limits<time_t>::max();
    long TotalNsec = AbsDeadline.tv_nsec + Timeout->tv_nsec;
    time_t CarrySec = 0;
    if (TotalNsec >= NanosecondsPerSecond) {
      TotalNsec -= NanosecondsPerSecond;
      CarrySec = 1;
    }

    if (Timeout->tv_sec > MaxSec - AbsDeadline.tv_sec ||
        (CarrySec > 0 && AbsDeadline.tv_sec + Timeout->tv_sec > MaxSec - CarrySec)) {
      AbsDeadline.tv_sec = MaxSec;
      AbsDeadline.tv_nsec = NanosecondsPerSecond - 1;
    } else {
      AbsDeadline.tv_sec += Timeout->tv_sec + CarrySec;
      AbsDeadline.tv_nsec = TotalNsec;
    }

    while (true) {
      constexpr int Op = FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG;
      int Result = ::syscall(SYS_futex, &Mutex, Op,
                             Desired,                // val
                             &AbsDeadline,           // absolute CLOCK_MONOTONIC deadline
                             nullptr,                // Addr2
                             FUTEX_BITSET_MATCH_ANY); // val3
      const int Err = errno;

      Expected = SIGNALED;
      if (Mutex.compare_exchange_strong(Expected, Desired)) {
        return true;
      }

      if (Result == -1 && (Err == ETIMEDOUT || Err == EINVAL)) {
        return false;
      }
    }
  }

  template<class Rep, class Period>
  bool WaitFor(const std::chrono::duration<Rep, Period>& time) {
    struct timespec Timeout = detail::DurationToTimespec(time);
    return Wait(&Timeout);
  }

  void NotifyOne() {
    DoNotify(1);
  }

  void NotifyAll() {
    // Maximum number of waiters
    DoNotify(INT_MAX);
  }

private:
  std::atomic<uint32_t> Mutex {};
  constexpr static uint32_t SIGNALED = 1;
  constexpr static uint32_t UNSIGNALED = 0;

  void DoNotify(int Waiters) {
    uint32_t Expected = UNSIGNALED;
    uint32_t Desired = SIGNALED;

    // If the mutex was in an unsignaled state then signal
    if (Mutex.compare_exchange_strong(Expected, Desired)) {
      constexpr int Op = FUTEX_WAKE | FUTEX_PRIVATE_FLAG;

      ::syscall(SYS_futex, &Mutex, Op,
                Waiters, // val - Number of waiters to wake
                0,       // val2
                &Mutex,  // Addr2 - Mutex to do the operation on
                0);      // val3
    }
  }
};
#else
class InterruptableConditionVariable final {
public:
  bool Wait(struct timespec* Timeout = nullptr) {
    uint32_t Expected = SIGNALED;
    uint32_t Desired = UNSIGNALED;

    // If the mutex was already signaled then we can early exit
    if (Mutex.compare_exchange_strong(Expected, Desired)) {
      return true;
    }

    if (!Timeout) {
      while (true) {
        // WaitOnAddress returns when the value at `Address` differs from the value at `CompareAddress`.
        WaitOnAddress(&Mutex, &Desired, 4, INFINITE);

        Expected = SIGNALED;
        if (Mutex.compare_exchange_strong(Expected, Desired)) {
          return true;
        }
      }
    }

    constexpr long NanosecondsPerSecond = 1'000'000'000L;
    if (Timeout->tv_sec < 0 || Timeout->tv_nsec < 0 || Timeout->tv_nsec >= NanosecondsPerSecond ||
        (Timeout->tv_sec == 0 && Timeout->tv_nsec == 0)) {
      return false;
    }

    const auto Deadline = detail::ComputeSaturatedSteadyDeadline(std::chrono::steady_clock::now(), *Timeout);

    while (true) {
      const auto Now = std::chrono::steady_clock::now();
      if (Now >= Deadline) {
        return false;
      }

      const auto RemainingNS = std::chrono::duration_cast<std::chrono::nanoseconds>(Deadline - Now).count();
      const uint64_t RemainingMS = (static_cast<uint64_t>(RemainingNS) + 999'999ULL) / 1'000'000ULL;
      const DWORD WaitMS = static_cast<DWORD>(std::min<uint64_t>(RemainingMS, static_cast<uint64_t>(INFINITE - 1)));

      bool Result = WaitOnAddress(&Mutex, &Desired, 4, WaitMS);

      Expected = SIGNALED;
      if (Mutex.compare_exchange_strong(Expected, Desired)) {
        return true;
      }

      if (!Result && GetLastError() == ERROR_TIMEOUT && std::chrono::steady_clock::now() >= Deadline) {
        return false;
      }
    }
  }

  template<class Rep, class Period>
  bool WaitFor(const std::chrono::duration<Rep, Period>& time) {
    struct timespec Timeout = detail::DurationToTimespec(time);
    return Wait(&Timeout);
  }

  void NotifyOne() {
    DoNotify(false);
  }

  void NotifyAll() {
    // Maximum number of waiters
    DoNotify(true);
  }

private:
  std::atomic<uint32_t> Mutex {};
  constexpr static uint32_t SIGNALED = 1;
  constexpr static uint32_t UNSIGNALED = 0;

  void DoNotify(bool All) {
    uint32_t Expected = UNSIGNALED;
    uint32_t Desired = SIGNALED;

    // If the mutex was in an unsignaled state then signal
    if (Mutex.compare_exchange_strong(Expected, Desired)) {
      if (All) {
        WakeByAddressAll(&Mutex);
      } else {
        WakeByAddressSingle(&Mutex);
      }
    }
  }
};

#endif
} // namespace FEXCore
