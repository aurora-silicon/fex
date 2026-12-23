// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/deque.h>
#include <FEXCore/fextl/list.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <chrono>
#include <cstddef>
#include <sys/types.h>

namespace FEXCore::Threads {
class Thread;
}

namespace FEX::HLE {
struct ThreadStateObject;
}

namespace FEX::LinuxEmulation::Threads {
/**
 * @brief Size of the stack that this interface creates.
 */
constexpr size_t STACK_SIZE = 8 * 1024 * 1024;
// Stack pool handling
struct StackPoolItem {
  void* Ptr;
  size_t Size;
};

struct DeadStackPoolItem {
  void* Ptr;
  size_t Size;
  bool ReadyToBeReaped;
};

class StackTracker final : public FEXCore::Allocator::FEXAllocOperators {
public:
  void* AllocateStackObject();
  bool* AddStackToDeadPool(void* Ptr);
  void AddStackToLivePool(void* Ptr);
  void RemoveStackFromLivePool(void* Ptr);

  void DeallocateStackObjectImmediately(void* Ptr);

  [[noreturn]]
  void DeallocateStackObjectAndExit(void* Ptr, int Status);

  // Call this right before the calling thread returns to pthreads for good.
  void AddExitingThread();

  void PauseBeforeFork();
  void ResumeAfterFork(bool Child);
  bool TryLockBeforeFork();
  void UnlockAfterFork(bool Child);
  // Call this in the child, before UnlockAfterFork.
  void CleanupAfterFork_PThread();

  void Shutdown();

  // Hold this while pthreads creates a thread. A forked child can't unlock the locks that glibc takes for that.
  FEXCore::ForkableUniqueMutex PThreadMutex {};

private:
  FEXCore::ForkableUniqueMutex DeadStackPoolMutex {};
  FEXCore::ForkableUniqueMutex LiveStackPoolMutex {};

  // A list, as a thread that exits sets ReadyToBeReaped of its item without the lock. Removing other items must not move it.
  fextl::list<DeadStackPoolItem> DeadStackPool {};
  fextl::deque<StackPoolItem> LiveStackPool {};

  struct ExitingThread {
    pid_t TID;
    std::chrono::steady_clock::time_point Start;
  };
  // Threads in glibc's own exit code, which takes the same locks. Guarded by PThreadMutex.
  fextl::vector<ExitingThread> ExitingThreads {};
  void RemoveExitedThreads();
};

/**
 * @brief Waits until no other thread is in pthread_create or in the exit code of glibc, and keeps it so until ResumeAfterFork.
 *
 * Those threads may need any of the locks that a fork takes, so call this before the first of them.
 */
void PauseBeforeFork();
void ResumeAfterFork(bool Child);

/**
 * @brief Locks the stack pools, so that a fork can't copy them while another thread changes them.
 *
 * @return false if another thread uses them. It might wait for a lock that the caller holds, like the one of the allocator.
 */
[[nodiscard]]
bool TryLockBeforeFork();
void UnlockAfterFork(bool Child);

void* GetStackBase(FEXCore::Threads::Thread* ThreadObject);

[[noreturn]]
void LongjumpDeallocateAndExit(FEX::HLE::ThreadStateObject* ThreadObject, int Status);

/**
 * @brief Registers thread creation handlers with FEXCore.
 */
fextl::unique_ptr<StackTracker> SetupThreadHandlers();

/**
 * @brief Cleans up any remaining stack objects in the pools.
 */
void Shutdown(fextl::unique_ptr<StackTracker> STracker);
} // namespace FEX::LinuxEmulation::Threads
