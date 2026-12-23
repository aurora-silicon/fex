// SPDX-License-Identifier: MIT
// Memory that a thread had must not be cleared once somebody else has it.
//
// FEX has a 4 MiB call-return stack for each thread. When a code buffer is full, FEX goes through its list of threads and clears these
// stacks. If a thread that ends unmaps its stack before it leaves this list, FEX clears whatever was mapped there meanwhile. With mremap
// that can be memory of the program, which has contents before the call returns.
//
// This can only fail on hosts with less than 48 bits of address space. With more, FEX has its own memory above 2^47, also these stacks,
// and the program never gets any there. The same can happen to memory of FEX then, but this test doesn't look for that.
//
// So this has threads that end all the time, and threads that move memory of the size of such a stack while a code buffer is replaced.
// Run it with FEX_MAXCODEBUFFERSIZE=16777216: code buffers grow otherwise, and only a few get full.
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef MREMAP_DONTUNMAP
#define MREMAP_DONTUNMAP 4
#endif

namespace {
using Clock = std::chrono::steady_clock;
using std::chrono::microseconds;

std::atomic<bool> Stop;
std::atomic<uint64_t> Calls, Bursts, Started, Moved, Lost, Failed;

uint32_t Random(uint32_t Max) {
  thread_local std::minstd_rand Generator {static_cast<uint32_t>(::syscall(SYS_gettid))};
  return Generator() % Max;
}

uint8_t* MapCode(size_t Size) {
  auto Code = ::mmap(nullptr, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Code != MAP_FAILED);
  return static_cast<uint8_t*>(Code);
}

void Call(const uint8_t* Code) {
  reinterpret_cast<uint32_t (*)()>(const_cast<uint8_t*>(Code))();
}

// Fills code buffers. Each instruction pair of these functions is an entry point of its own, so there is always code that FEX hasn't
// translated yet without writing or mapping any, which would take locks that an ending thread needs.
constexpr size_t PairSize = 7, Pairs = 240, FunctionSize = PairSize * Pairs + 1, Functions = 4096;

void WriteFunctions(uint8_t* Code) {
  for (size_t i = 0; i < Functions; ++i) {
    for (size_t j = 0; j < Pairs; ++j) {
      // add eax, 0x01234567; xor ecx, eax
      memcpy(Code, "\x05\x67\x45\x23\x01\x31\xC1", PairSize);
      Code += PairSize;
    }
    *Code++ = 0xC3; // ret
  }
}

void FillCodeBuffers(const uint8_t* Code) {
  static std::atomic<size_t> Next;
  while (!Stop) {
    const size_t i = Next++ % (Functions * Pairs);
    Call(Code + i / Pairs * FunctionSize + i % Pairs * PairSize);
    ++Calls;
  }
}

// Threads that have run many blocks and are earlier in the list than the ones that end. FEX has more to do for them, so it takes longer
// until it gets to the last ones.
constexpr size_t SmallFunctions = 16384, SmallFunctionSize = 16;

void RunManyBlocks(const uint8_t* Code) {
  while (!Stop) {
    for (size_t i = 0; i < SmallFunctions; ++i) {
      Call(Code + i * SmallFunctionSize);
    }
    ::usleep(2000);
  }
}

// A thread that only sleeps and ends. It needs no new code for that, so it can do it while FEX replaces a code buffer.
struct ShortThread {
  std::atomic<int32_t> TID;
  timespec Life;
  alignas(16) uint8_t Stack[1024];
};

bool Start(ShortThread& Thread) {
  constexpr uint64_t Flags =
    CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM | CLONE_PARENT_SETTID | CLONE_CHILD_CLEARTID;
  Thread.Life = {0, 1000 * static_cast<long>(Random(60'000))};
  Thread.TID = 1;
  int64_t Result;
  register auto ChildTID asm("r10") = &Thread.TID;
  register uint64_t TLS asm("r8") = 0;
  register auto Life asm("r12") = &Thread.Life;
  asm volatile(R"(
    syscall
    test rax, rax
    jnz 1f

    mov eax, 35 # nanosleep
    mov rdi, r12
    xor esi, esi
    syscall
    mov eax, 60 # exit
    xor edi, edi
    syscall
  1:
  )"
               : "=a"(Result)
               : "a"(SYS_clone), "D"(Flags), "S"(Thread.Stack + sizeof(Thread.Stack)), "d"(&Thread.TID), "r"(ChildTID), "r"(TLS), "r"(Life)
               : "rcx", "r11", "cc", "memory");
  if (Result < 0) {
    Thread.TID = 0;
  }
  return Result > 0;
}

void StartShortThreads() {
  static std::array<ShortThread, 64> Threads;
  while (!Stop) {
    for (auto& Thread : Threads) {
      if (Thread.TID == 0) {
        ++(Start(Thread) ? Started : Failed);
      }
    }
    ::usleep(50);
  }
  for (auto& Thread : Threads) {
    while (Thread.TID != 0) {
      ::usleep(1000);
    }
  }
}

// Moves memory that is as large as a call-return stack with its guard pages.
void MoveMemory() {
  constexpr size_t PageSize = 4096, Size = 4 * 1024 * 1024 + 2 * PageSize;
  auto Memory = static_cast<uint8_t*>(::mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (Memory == MAP_FAILED) {
    ++Failed;
    return;
  }
  for (size_t i = 0; i < Size; i += PageSize) {
    const size_t Value = i + 1;
    memcpy(Memory + i, &Value, sizeof(Value));
  }
  for (uint64_t Burst = 0;;) {
    Bursts.wait(Burst);
    Burst = Bursts;
    if (Stop) {
      return;
    }
    auto New = ::mremap(Memory, Size, Size, MREMAP_MAYMOVE | MREMAP_DONTUNMAP, nullptr);
    if (New == MAP_FAILED) {
      ++Failed;
      return;
    }
    ::munmap(Memory, Size);
    Memory = static_cast<uint8_t*>(New);
    ++Moved;
    for (size_t i = 0; i < Size; i += PageSize) {
      size_t Value;
      memcpy(&Value, Memory + i, sizeof(Value));
      Lost += Value != i + 1;
    }
  }
}
} // namespace

TEST_CASE("Memory that moves to where an ended thread had its call-return stack") {
  const auto Code = MapCode(Functions * FunctionSize);
  WriteFunctions(Code);
  const auto SmallCode = MapCode(SmallFunctions * SmallFunctionSize);
  for (size_t i = 0; i < SmallFunctions; ++i) {
    // mov eax, 1; ret
    memcpy(SmallCode + i * SmallFunctionSize, "\xB8\x01\x00\x00\x00\xC3", 6);
  }

  std::vector<std::thread> Threads;
  for (int i = 0; i < 8; ++i) {
    Threads.emplace_back(RunManyBlocks, SmallCode);
  }
  for (int i = 0; i < 3; ++i) {
    Threads.emplace_back(FillCodeBuffers, Code);
  }
  for (int i = 0; i < 8; ++i) {
    Threads.emplace_back(MoveMemory);
  }
  Threads.emplace_back(StartShortThreads);

  // While FEX goes through its list, no code is translated and the calls stop. Wait for that, and then a bit more for threads to end.
  // Only then move memory: from the first mremap on, threads can't end until FEX is done.
  const auto End = Clock::now() + std::chrono::seconds {10};
  auto LastProgress = Clock::now(), LastBurst = LastProgress;
  uint64_t LastCalls = 0;
  microseconds Wait {200};
  while (Clock::now() < End && !Lost && !Failed) {
    const auto Now = Clock::now();
    if (const uint64_t NewCalls = Calls; NewCalls != LastCalls) {
      LastCalls = NewCalls;
      LastProgress = Now;
      // How long FEX takes depends on the machine.
      Wait = microseconds {200 << Random(6)};
    }
    // Now and then also without that, for a CPU that doesn't translate
    if (Now - LastProgress > Wait || Now - LastBurst > std::chrono::milliseconds {500}) {
      ++Bursts;
      Bursts.notify_all();
      ::usleep(5000);
      LastProgress = LastBurst = Clock::now();
    }
  }

  Stop = true;
  ++Bursts;
  Bursts.notify_all();
  for (auto& Thread : Threads) {
    Thread.join();
  }
  printf("%lu functions, %lu threads ended, memory moved %lu times\n", Calls.load(), Started.load(), Moved.load());
  CHECK(Failed == 0);
  CHECK(Lost == 0);
}
