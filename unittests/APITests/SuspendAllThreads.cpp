// SPDX-License-Identifier: MIT
#include "Windows/Common/SuspendAllThreads.h"

#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <thread>

namespace {
// A Wine thread inside a syscall callback: its suspend is cooperative, acknowledged only once it leaves the callback.
struct CooperativeThread {
  std::mutex M;
  std::condition_variable CV;
  uint32_t SuspendCount {};
  bool Acked {};
};
} // namespace

TEST_CASE("SuspendAllThreads - callback takes the thread lock before acknowledging") {
  std::recursive_mutex ThreadCreationMutex;
  CooperativeThread Target;
  std::map<uint32_t, CooperativeThread*> Threads {{1, &Target}};
  bool TimedOut = false;

  // The first pass rings the target's doorbell while it is in a long syscall (NtReadFile). The syscall returns during the
  // second pass, and the after-hook (BTCpu64NotifyReadFile) needs ThreadCreationMutex before the thread can acknowledge.
  std::thread Worker([&] {
    {
      std::unique_lock Lock(Target.M);
      Target.CV.wait(Lock, [&] { return Target.SuspendCount >= 2; });
    }
    { std::scoped_lock Lock(ThreadCreationMutex); }
    std::scoped_lock Lock(Target.M);
    Target.Acked = true;
    Target.CV.notify_all();
  });

  FEX::Windows::SuspendAllThreads(
    ThreadCreationMutex, Threads, 0,
    [](CooperativeThread* Thread) -> std::optional<CooperativeThread*> {
      std::scoped_lock Lock(Thread->M);
      const auto Previous = Thread->SuspendCount++;
      Thread->CV.notify_all();
      return Previous ? std::optional {Thread} : std::nullopt;
    },
    [&](CooperativeThread* Thread) {
      std::unique_lock Lock(Thread->M);
      // Bounded so a deadlock fails the test instead of hanging it.
      TimedOut |= !Thread->CV.wait_for(Lock, std::chrono::seconds(5), [&] { return Thread->Acked; });
    });

  Worker.join();
  CHECK_FALSE(TimedOut);
}
