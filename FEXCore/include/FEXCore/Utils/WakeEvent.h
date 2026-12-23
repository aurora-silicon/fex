// SPDX-License-Identifier: MIT
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>

namespace FEXCore {
// Something that one thread waits for. If Set comes first, the next Wait returns at once.
//
// On Windows, a thread that is suspended while it waits for this holds nothing that others need. That isn't true for a condition variable:
// all of them share a few locks there, and a waiting thread takes these before and after it sleeps.
class WakeEvent final {
public:
  WakeEvent();
  ~WakeEvent();

  WakeEvent(const WakeEvent&) = delete;
  WakeEvent& operator=(const WakeEvent&) = delete;

  void Set();
  // Can also return early.
  void Wait(std::optional<std::chrono::steady_clock::time_point> Until);

private:
#ifdef _WIN32
  void* Handle {};
#else
  std::mutex Lock;
  std::condition_variable CV;
  bool IsSet {};
#endif
};
} // namespace FEXCore
