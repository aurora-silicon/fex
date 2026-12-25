// SPDX-License-Identifier: MIT
#include "LinuxSyscalls/Utils/Threads.h"

#include <FEXCore/Utils/WorkQueueThread.h>

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <utility>

namespace {
struct Item final : FEXCore::WorkQueueThread::WorkItem {
  explicit Item(std::atomic<bool>& Done)
    : Done {Done} {}
  void Run() override {
    Done = true;
  }
  std::atomic<bool>& Done;
};

struct WaitItem final : FEXCore::WorkQueueThread::WorkItem {
  explicit WaitItem(std::atomic<bool>& Released)
    : Released {Released} {}
  void Run() override {
    Released.wait(false);
  }
  std::atomic<bool>& Released;
};
} // namespace

TEST_CASE("WorkQueueThread - destroying a paused queue finishes its items") {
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

TEST_CASE("WorkQueueThread - finishing a queue has a time limit") {
  auto StackTracker = FEX::LinuxEmulation::Threads::SetupThreadHandlers();
  std::atomic<bool> Released = false;
  std::atomic<bool> Done = false;
  std::atomic<bool> Late = false;
  {
    FEXCore::WorkQueueThread Queue;
    Queue.QueueWork(fextl::make_unique<WaitItem>(Released));
    Queue.QueueWork(fextl::make_unique<Item>(Done));
    CHECK_FALSE(Queue.Finish(std::chrono::steady_clock::now() + std::chrono::milliseconds {50}));
    CHECK_FALSE(Done);

    Released = true;
    Released.notify_all();
    CHECK(Queue.Finish(std::chrono::steady_clock::now() + std::chrono::seconds {30}));
    CHECK(Done);

    // The thread is gone. Neither this nor the destructor waits for it.
    Queue.QueueWork(fextl::make_unique<Item>(Late));
    CHECK(Queue.Finish(std::chrono::steady_clock::now()));
  }
  CHECK_FALSE(Late);
  FEX::LinuxEmulation::Threads::Shutdown(std::move(StackTracker));
}
