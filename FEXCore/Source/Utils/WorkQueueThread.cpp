// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/WorkQueueThread.h>
#include <FEXCore/Utils/LogManager.h>

#include <optional>

namespace FEXCore {

WorkQueueThread::WorkQueueThread(FEXCore::Threads::Flags ThreadFlags, const char* ThreadName) {
  Thread = FEXCore::Threads::Thread::Create(ThreadEntry, this, ThreadFlags, ThreadName);
}

WorkQueueThread::~WorkQueueThread() {
  {
    std::unique_lock lk {Mutex};
    Stop = true;
  }
  WorkEvent.Set();

  if (Thread && Thread->joinable()) {
    Thread->join(nullptr);
  }
}

void WorkQueueThread::QueueWork(fextl::unique_ptr<WorkItem> Work) {
  bool IsRunning {};
  {
    std::unique_lock lk {Mutex};
    Queue.push_back(std::move(Work));
    IsRunning = Running;
  }
  if (!IsRunning) {
    // After an item, the thread looks for the next one by itself.
    WorkEvent.Set();
  }
}

void WorkQueueThread::Pause() {
  std::unique_lock lk {Mutex};
  ++Pauses;
  IdleCV.wait(lk, [this] { return !Running; });
}

void WorkQueueThread::Resume() {
  {
    std::unique_lock lk {Mutex};
    LOGMAN_THROW_A_FMT(Pauses != 0, "WorkQueueThread resumed without a pause");
    --Pauses;
  }
  WorkEvent.Set();
}

bool WorkQueueThread::Finish(std::chrono::steady_clock::time_point Deadline) {
  if (!Thread || !Thread->joinable()) {
    return true;
  }
  {
    auto lk = TryLockUntil(Mutex, Deadline);
    if (!lk) {
      return false;
    }
    Stop = true;
    WorkEvent.Set();
    if (!IdleCV.wait_until(lk, Deadline, [this] { return Ended; })) {
      return false;
    }
  }
  // It has left its loop, so this doesn't take long.
  Thread->join(nullptr);
  Thread.reset();
  return true;
}

void WorkQueueThread::ThreadProc() {
  // The guest's threads need Mutex and the locks that the items take.
  FEXCore::Threads::Thread::DeferSuspend();
  std::unique_lock lk {Mutex};
  while (true) {
    while (!Stop && (Pauses != 0 || Queue.empty())) {
      lk.unlock();
      FEXCore::Threads::Thread::AllowSuspend();
      WorkEvent.Wait(std::nullopt);
      FEXCore::Threads::Thread::DeferSuspend();
      lk.lock();
    }
    if (Queue.empty()) {
      // nothing to do? must be stopping
      LOGMAN_THROW_A_FMT(Stop, "WorkQueueThread wakes up empty but no Stop?");
      Ended = true;
      IdleCV.notify_all();
      return;
    }

    auto Work = std::move(Queue.front());
    Queue.pop_front();
    Running = true;
    lk.unlock();

    Work->Run();
    // Destroying the item frees memory, which a fork must not interrupt either.
    Work.reset();

    lk.lock();
    Running = false;
    IdleCV.notify_all();
    lk.unlock();

    // There may be more to do for a long time.
    FEXCore::Threads::Thread::AllowSuspend();
    FEXCore::Threads::Thread::DeferSuspend();
    lk.lock();
  }
}

} // namespace FEXCore
