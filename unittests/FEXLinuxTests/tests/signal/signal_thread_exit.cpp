// A thread that exits takes no more signals once its TID is cleared: from then on another thread may free or reuse its stack.
// glibc blocks all signals before a thread exits, so this uses clone directly.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

static std::atomic<int> Slot;
static std::atomic<int> Late;

static void Handler(int) {
  if (Slot.load() == 0) {
    ++Late;
  }
}

static int ExitAtOnce(void*) {
  return 0;
}

TEST_CASE("signal: none after an exiting thread's TID is cleared") {
  constexpr size_t StackSize = 128 * 1024;
  constexpr int Flags =
    CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM | CLONE_PARENT_SETTID | CLONE_CHILD_CLEARTID;

  struct sigaction Action {};
  Action.sa_handler = Handler;
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);

  auto* Stack = static_cast<char*>(mmap(nullptr, StackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Stack != MAP_FAILED);
  auto* SlotPtr = reinterpret_cast<int*>(&Slot);

  int Failed = 0;
  int Sent = 0;
  for (int Round = 0; Round < 2000 && !Failed; ++Round) {
    Slot = -1;
    const int TID = clone(ExitAtOnce, Stack + StackSize, Flags, nullptr, SlotPtr, nullptr, SlotPtr);
    if (TID == -1) {
      Failed = 1;
      break;
    }

    while (Slot.load() != 0) {
    }
    Sent += syscall(SYS_tgkill, getpid(), TID, SIGUSR1) == 0;

    // The next round uses the slot and the stack again.
    while (syscall(SYS_tgkill, getpid(), TID, 0) == 0) {
      sched_yield();
    }
  }

  INFO("signals that found the thread: " << Sent);
  CHECK(Failed == 0);
  CHECK(Late.load() == 0);
  munmap(Stack, StackSize);
}
