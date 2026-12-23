// SPDX-License-Identifier: MIT
#include "LinuxSyscalls/Utils/Threads.h"

#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/WorkQueueThread.h>

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <utility>

namespace {
// Whether the guest could suspend the queue's thread now, how often that began, and how often it was allowed or deferred twice
std::atomic<bool> CanBeSuspended {true};
std::atomic<uint32_t> NumAllowed {}, NumMisplaced {};
// How many items ran, and how often one did something while the guest could suspend the thread
std::atomic<uint32_t> NumRun {}, NumUnprotected {};

class TestThread final : public FEXCore::Threads::Thread {
public:
  TestThread(FEXCore::Threads::ThreadFunc Func, void* Arg)
    : Handle {Func, Arg} {}
  bool joinable() override {
    return Handle.joinable();
  }
  bool join(void**) override {
    Handle.join();
    return true;
  }
  bool detach() override {
    Handle.detach();
    return true;
  }
  bool IsSelf() override {
    return Handle.get_id() == std::this_thread::get_id();
  }

private:
  std::thread Handle;
};

template<typename T>
bool WaitFor(T Condition) {
  const auto End = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!Condition()) {
    if (std::chrono::steady_clock::now() > End) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}
} // namespace

TEST_CASE("WorkQueueThread - destroying a paused queue finishes its items") {
  struct Item final : FEXCore::WorkQueueThread::WorkItem {
    explicit Item(std::atomic<bool>& Done)
      : Done {Done} {}
    void Run() override {
      Done = true;
    }
    std::atomic<bool>& Done;
  };
  auto StackTracker = FEX::LinuxEmulation::Threads::SetupThreadHandlers();
  std::atomic<bool> Done = false;
  {
    FEXCore::WorkQueueThread Queue;
    Queue.Pause();
    Queue.QueueWork(fextl::make_unique<Item>(Done));
  }
  CHECK(Done);
  FEX::LinuxEmulation::Threads::Shutdown(std::move(StackTracker));
}

TEST_CASE("WorkQueueThread - the guest can suspend the thread between two items, but not during one") {
  struct Item final : FEXCore::WorkQueueThread::WorkItem {
    ~Item() override {
      NumUnprotected += CanBeSuspended;
    }
    void Run() override {
      NumUnprotected += CanBeSuspended;
      ++NumRun;
    }
  };
  FEXCore::Threads::Thread::SetInternalPointers({
    .CreateThread = [](FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags,
                       const char*) -> fextl::unique_ptr<FEXCore::Threads::Thread> { return fextl::make_unique<TestThread>(Func, Arg); },
    .CleanupAfterFork = [] {},
    .DeferSuspend = [] { NumMisplaced += !CanBeSuspended.exchange(false); },
    .AllowSuspend =
      [] {
        ++NumAllowed;
        NumMisplaced += CanBeSuspended.exchange(true);
      },
  });

  constexpr uint32_t NumItems = 20;
  {
    FEXCore::WorkQueueThread Queue;
    // All items are there before the first one runs, so the thread doesn't wait for work between them.
    Queue.Pause();
    for (uint32_t i = 0; i < NumItems; ++i) {
      Queue.QueueWork(fextl::make_unique<Item>());
    }
    // The paused thread waits, which is one of the times.
    REQUIRE(WaitFor([] { return NumAllowed != 0 && CanBeSuspended; }));
    const uint32_t Before = NumAllowed;
    Queue.Resume();
    // Once after each item, and once more while it waits for the next ones
    CHECK(WaitFor([Before] { return NumRun == NumItems && NumAllowed >= Before + NumItems + 1 && CanBeSuspended; }));
  }
  CHECK(NumUnprotected == 0);
  CHECK(NumMisplaced == 0);
}
