// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/WakeEvent.h>
#include <FEXCore/fextl/deque.h>
#include <FEXCore/fextl/memory.h>

#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace FEXCore {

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
  // For Pause: it runs no item
  std::condition_variable IdleCV;
  fextl::deque<fextl::unique_ptr<WorkItem>> Queue;
  bool Stop = false;
  uint32_t Pauses = 0;
  bool Running = false;

  fextl::unique_ptr<FEXCore::Threads::Thread> Thread;
};
} // namespace FEXCore
