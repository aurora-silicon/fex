// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/memory.h>

namespace FEXCore::Threads {

struct Flags {
  bool LowPriority : 1 {};
  bool Internal    : 1 {};
};

using ThreadFunc = void* (*)(void* user_ptr);

class Thread;
using CreateThreadFunc = fextl::unique_ptr<Thread> (*)(ThreadFunc Func, void* Arg, Flags Flags, const char* ThreadName);
using CleanupAfterForkFunc = void (*)();
using SuspendFunc = void (*)();

struct Pointers {
  CreateThreadFunc CreateThread;
  CleanupAfterForkFunc CleanupAfterFork;
  // Only for frontends where the guest can suspend FEX's threads
  SuspendFunc DeferSuspend {};
  SuspendFunc AllowSuspend {};
};

// API
class Thread {
public:
  virtual ~Thread() = default;
  virtual bool joinable() = 0;
  virtual bool join(void** ret) = 0;
  virtual bool detach() = 0;
  virtual bool IsSelf() = 0;

  /**
   * @name Calls provided API functions
   * @{ */

  // The owner must join the thread, unless the thread detaches itself.
  static fextl::unique_ptr<Thread> Create(ThreadFunc Func, void* Arg, Flags Flags = {}, const char* ThreadName = nullptr);

  static void CleanupAfterFork();

  // On Windows, a program can suspend all threads that it finds in its process, and these include FEX's own. If one of them stops while it
  // holds a lock, the program's threads can wait for that forever. So a thread of FEX calls DeferSuspend first of all, and AllowSuspend
  // only where it holds no lock: around each wait for work (see WakeEvent), and between two pieces of it. The program waits in
  // SuspendThread until then, so a thread that defers must not wait for anything that the program has to do first. A suspend that came
  // meanwhile takes effect in AllowSuspend. Both are only for threads that Create made.
  static void DeferSuspend();
  static void AllowSuspend();

  /**  @} */

  // Set API functions
  static void SetInternalPointers(const Pointers& _Ptrs);
};
} // namespace FEXCore::Threads
