// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/WakeEvent.h>
#include <FEXCore/fextl/deque.h>
#include <FEXCore/fextl/memory.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace FEXCore {

// For a lock whose owner may never run again. Without the lock if Deadline has passed.
template<typename MutexType>
[[nodiscard]]
std::unique_lock<MutexType> TryLockUntil(MutexType& Mutex, std::chrono::steady_clock::time_point Deadline) {
  std::unique_lock<MutexType> Lock {Mutex, std::try_to_lock};
  while (!Lock.owns_lock() && std::chrono::steady_clock::now() < Deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds {1});
    (void)Lock.try_lock();
  }
  return Lock;
}

// A guest that suspends all threads it finds can stop this one only while it waits for work, and for a moment after each item. It holds no
// lock then. An item must not wait for anything that the guest's code has to do first, as SuspendThread waits for the end of the item.
class WorkQueueThread {
public:
  // destroyed after Run()
  struct WorkItem {
    virtual ~WorkItem() = default;
    virtual void Run() = 0;
  };

  WorkQueueThread(FEXCore::Threads::Flags Flags = {}, const char* ThreadName = nullptr);
  ~WorkQueueThread();

  void QueueWork(fextl::unique_ptr<WorkItem> Work);

  // Waits for the running item to finish and holds back the next one until Resume, so that a fork can't copy the state of a
  // half-done item. Items can still be queued. Several threads can pause at once. Each must call Resume once.
  // Destroying the queue still finishes all items.
  void Pause();
  void Resume();

  // Finishes the items in the queue and ends the thread, but waits no longer than until Deadline. Returns whether the thread has
  // ended. If not, it goes on, and the destructor waits for it. Items that are queued after the thread has ended never run.
  bool Finish(std::chrono::steady_clock::time_point Deadline);

private:
  // static function for the ::Thread to refer to
  static void* ThreadEntry(void* Self) {
    static_cast<WorkQueueThread*>(Self)->ThreadProc();
    return nullptr;
  }
  void ThreadProc();

  std::mutex Mutex;
  // For the thread: there is something to do
  WakeEvent WorkEvent;
  // For Pause: it runs no item. For Finish: it has ended
  std::condition_variable IdleCV;
  fextl::deque<fextl::unique_ptr<WorkItem>> Queue;
  bool Stop = false;
  uint32_t Pauses = 0;
  bool Running = false;
  bool Ended = false;

  fextl::unique_ptr<FEXCore::Threads::Thread> Thread;
};
} // namespace FEXCore
