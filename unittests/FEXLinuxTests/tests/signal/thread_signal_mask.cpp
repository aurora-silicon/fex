// SPDX-License-Identifier: MIT
// A new thread inherits the signal mask of its creator, including the signals that glibc keeps for itself.
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
// glibc's timer_create(SIGEV_THREAD) and pthread_cancel use this one. sigprocmask and pthread_sigmask leave it out.
constexpr int GLIBC_SIGNAL = 32;

constexpr uint64_t Bit(int Signal) {
  return 1ULL << (Signal - 1);
}

uint64_t SetMask(uint64_t Mask) {
  uint64_t Old {};
  ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &Mask, &Old, sizeof(Mask));
  return Old;
}

uint64_t GetMask() {
  uint64_t Mask {};
  ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, nullptr, &Mask, sizeof(Mask));
  return Mask;
}

struct ThreadData {
  timespec TimeOut {.tv_sec = 20};
  uint64_t WaitFor {};
  uint64_t Mask {};
  long Received {};
  // Memory for a function that the thread changes
  uint8_t* Code {};
  uint32_t Returned[2] {};
  std::atomic<bool> Go {};
  std::atomic<bool> Done {};
};

// Shares the TLS of its creator, which waits meanwhile, so this doesn't look at errno.
int Child(void* Arg) {
  auto Data = static_cast<ThreadData*>(Arg);
  Data->Mask = GetMask();
  if (Data->WaitFor) {
    while (!Data->Go) {
      ::sched_yield();
    }
    Data->Received = ::syscall(SYS_rt_sigtimedwait, &Data->WaitFor, nullptr, &Data->TimeOut, sizeof(uint64_t));
  }
  if (Data->Code) {
    for (uint32_t i = 0; i < 2; ++i) {
      // mov eax, i + 1; ret
      const uint8_t Code[] = {0xB8, static_cast<uint8_t>(i + 1), 0, 0, 0, 0xC3};
      ::memcpy(Data->Code, Code, sizeof(Code));
      Data->Returned[i] = reinterpret_cast<uint32_t (*)()>(Data->Code)();
    }
  }
  Data->Done = true;
  return 0;
}

// pthread_create sets the mask of the new thread again, so this uses clone.
pid_t Start(ThreadData* Data) {
  constexpr size_t STACK_SIZE = 256 * 1024;
  // Not freed: there is no simple way to know that the thread has stopped using it.
  auto Stack = new char[STACK_SIZE];
  return ::clone(Child, Stack + STACK_SIZE, CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM, Data);
}
} // namespace

TEST_CASE("A new thread inherits the signal mask") {
  for (const uint64_t Mask : {uint64_t {0}, ~uint64_t {0}, Bit(GLIBC_SIGNAL), Bit(SIGSEGV), Bit(SIGUSR1) | Bit(GLIBC_SIGNAL + 1)}) {
    ThreadData Data {};
    const uint64_t Old = SetMask(Mask);
    // Without SIGKILL and SIGSTOP
    const uint64_t Expected = GetMask();
    const pid_t TID = Start(&Data);
    while (TID > 0 && !Data.Done) {
      ::usleep(100);
    }
    SetMask(Old);

    REQUIRE(TID > 0);
    CHECK(Expected == (Mask & ~(Bit(SIGKILL) | Bit(SIGSTOP))));
    CHECK(Data.Mask == Expected);
  }
}

TEST_CASE("A new thread that blocks all signals can change its code") {
  constexpr size_t PAGE_SIZE = 4096;
  void* Code = ::mmap(nullptr, PAGE_SIZE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Code != MAP_FAILED);

  ThreadData Data {.Code = static_cast<uint8_t*>(Code)};
  const uint64_t Old = SetMask(~0ULL);
  const pid_t TID = Start(&Data);
  while (TID > 0 && !Data.Done) {
    ::usleep(100);
  }
  SetMask(Old);

  REQUIRE(TID > 0);
  CHECK(Data.Returned[0] == 1);
  CHECK(Data.Returned[1] == 2);
  ::munmap(Code, PAGE_SIZE);
}

TEST_CASE("A signal that a new thread blocks waits for sigtimedwait") {
  for (int Round = 0; Round < 50; ++Round) {
    ThreadData Data {.WaitFor = Bit(GLIBC_SIGNAL)};
    const uint64_t Old = SetMask(~0ULL);
    const pid_t TID = Start(&Data);
    // The default action of this signal would end the process.
    const long Sent = TID > 0 ? ::syscall(SYS_tgkill, ::getpid(), TID, GLIBC_SIGNAL) : -1;
    Data.Go = true;
    while (TID > 0 && !Data.Done) {
      ::usleep(100);
    }
    SetMask(Old);

    REQUIRE(TID > 0);
    REQUIRE(Sent == 0);
    REQUIRE(Data.Received == GLIBC_SIGNAL);
  }
}
