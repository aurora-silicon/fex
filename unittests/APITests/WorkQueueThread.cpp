// SPDX-License-Identifier: MIT
#include "LinuxSyscalls/Utils/Threads.h"

#include <FEXCore/Utils/WorkQueueThread.h>

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <utility>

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
