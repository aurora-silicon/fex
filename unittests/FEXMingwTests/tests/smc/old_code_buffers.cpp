/*
  tests threads that wait while other threads run so much new code that FEX replaces its code buffer again and again. The waiting threads
  still have the old buffers, and FEX gives back the memory of those. They have to come back all the same, through each level of calls and
  callbacks, and the memory must not add up.

  With buffers of the usual size this takes much more code. So the memory is only checked with FEX_MAXCODEBUFFERSIZE=16777216.
  SLEEPING_THREADS=300 adds that many threads that sleep in the first buffer, to see what they cost.
*/

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include <windows.h>
#include <psapi.h>

#include <catch2/catch_test_macros.hpp>

namespace {
constexpr size_t MB = 1024 * 1024;

struct Waiter;
uint32_t Go(Waiter& W, int Levels, uint32_t Value);
void CALLBACK WakeWithApc(ULONG_PTR Arg);

struct Waiter {
  // Direct: the function of ntdll, which has a system call instruction of its own. Handler and Fault: an exception handler waits, for an
  // exception that was raised and for one of the code itself. Lock: another thread has it.
  enum Kinds { Plain, Direct, Callback, Apc, Fiber, Handler, Fault, Lock, NUM_KINDS };

  int Kind {};
  int Levels {};
  HANDLE Event {CreateEventA(nullptr, FALSE, FALSE, nullptr)};
  HANDLE Thread {};
  void* OwnFiber {};
  std::atomic<bool> Stop {};
  // How often it has come back, and how often with a wrong result
  std::atomic<uint32_t> Returned {}, Wrong {};
  // An APC ran
  bool Ran {};
  // Fault: the thread can't write to it when it wants to wait
  void* Page {};
  // Lock: the test has it while the thread should wait
  CRITICAL_SECTION Section;
  bool Held {};

  void Take() {
    EnterCriticalSection(&Section);
    Held = true;
  }

  void Wake() {
    if (Kind == Lock) {
      if (Held) {
        LeaveCriticalSection(&Section);
        Held = false;
      }
      if (!Stop) {
        Take();
      }
    } else if (Kind == Apc) {
      QueueUserAPC(WakeWithApc, Thread, reinterpret_cast<ULONG_PTR>(this));
    } else {
      SetEvent(Event);
    }
  }
};

void CALLBACK WakeWithApc(ULONG_PTR Arg) {
  reinterpret_cast<Waiter*>(Arg)->Ran = true;
}

thread_local Waiter* Current;

LONG CALLBACK WaitInHandler(EXCEPTION_POINTERS* Info) {
  const auto& Record = *Info->ExceptionRecord;
  const bool IsFault = Current && Record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION &&
                       Record.ExceptionInformation[1] == reinterpret_cast<ULONG_PTR>(Current->Page);
  if (!IsFault && Record.ExceptionCode != 0xE0001234) {
    return EXCEPTION_CONTINUE_SEARCH;
  }
  WaitForSingleObject(Current->Event, INFINITE);
  if (IsFault) {
    DWORD Old;
    VirtualProtect(Current->Page, 4096, PAGE_READWRITE, &Old);
  }
  return EXCEPTION_CONTINUE_EXECUTION;
}

void CALLBACK WaitInFiber(void* Arg) {
  auto& W = *static_cast<Waiter*>(Arg);
  while (true) {
    WaitForSingleObject(W.Event, INFINITE);
    SwitchToFiber(W.OwnFiber);
  }
}

void Wait(Waiter& W) {
  static const auto NtWait = reinterpret_cast<LONG(NTAPI*)(HANDLE, BOOLEAN, LARGE_INTEGER*)>(
    reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtWaitForSingleObject")));
  switch (W.Kind) {
  case Waiter::Direct: NtWait(W.Event, FALSE, nullptr); break;
  case Waiter::Apc:
    for (W.Ran = false; !W.Ran;) {
      SleepEx(INFINITE, TRUE);
    }
    break;
  case Waiter::Fiber: {
    auto Other = CreateFiber(0, WaitInFiber, &W);
    SwitchToFiber(Other);
    DeleteFiber(Other);
    break;
  }
  case Waiter::Handler: RaiseException(0xE0001234, 0, 0, nullptr); break;
  case Waiter::Fault: {
    DWORD Old;
    VirtualProtect(W.Page, 4096, PAGE_NOACCESS, &Old);
    *static_cast<volatile int*>(W.Page) = 1;
    break;
  }
  case Waiter::Lock:
    EnterCriticalSection(&W.Section);
    LeaveCriticalSection(&W.Section);
    break;
  default: WaitForSingleObject(W.Event, INFINITE);
  }
}

struct Call {
  Waiter* W;
  int Levels;
  uint32_t Value;
};

// The result depends on every level, and none of them is a tail call.
__attribute__((noinline)) uint32_t Next(Waiter& W, int Levels, uint32_t Value) {
  if (Levels == 0) {
    Wait(W);
    return Value;
  }
  return Go(W, Levels - 1, Value * 31 + Levels) ^ (Value + Levels);
}

BOOL CALLBACK NextInCallback(PINIT_ONCE, void* Arg, void**) {
  auto& C = *static_cast<Call*>(Arg);
  C.Value = Next(*C.W, C.Levels, C.Value);
  return TRUE;
}

uint32_t Go(Waiter& W, int Levels, uint32_t Value) {
  if (W.Kind != Waiter::Callback) {
    return Next(W, Levels, Value);
  }
  // Native code between all levels
  Call C {&W, Levels, Value};
  INIT_ONCE Once = INIT_ONCE_STATIC_INIT;
  InitOnceExecuteOnce(&Once, NextInCallback, &C, nullptr);
  return C.Value;
}

uint32_t Expected(int Levels, uint32_t Value) {
  return Levels == 0 ? Value : Expected(Levels - 1, Value * 31 + Levels) ^ (Value + Levels);
}

DWORD WINAPI Run(void* Arg) {
  auto& W = *static_cast<Waiter*>(Arg);
  Current = &W;
  if (W.Kind == Waiter::Fiber) {
    W.OwnFiber = ConvertThreadToFiber(nullptr);
  }
  for (uint32_t i = 1; !W.Stop; ++i) {
    if (Go(W, W.Levels, i) != Expected(W.Levels, i)) {
      ++W.Wrong;
    }
    ++W.Returned;
  }
  return 0;
}

std::unique_ptr<Waiter> Start(int Kind, int Levels) {
  auto W = std::make_unique<Waiter>();
  W->Kind = Kind;
  W->Levels = Levels;
  if (Kind == Waiter::Fault) {
    W->Page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  }
  if (Kind == Waiter::Lock) {
    InitializeCriticalSection(&W->Section);
    W->Take();
  }
  W->Thread = CreateThread(nullptr, 256 * 1024, Run, W.get(), STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
  return W;
}

int64_t Now() {
  LARGE_INTEGER Time;
  QueryPerformanceCounter(&Time);
  return Time.QuadPart;
}

// The longest times that a new function took, translation included. A thread that needs code waits here while a buffer is replaced.
struct Pauses {
  std::atomic<int64_t> Longest {};
  std::atomic<uint32_t> Over2ms {};

  void Add(int64_t Ticks, int64_t Frequency) {
    auto Before = Longest.load();
    while (Ticks > Before && !Longest.compare_exchange_weak(Before, Ticks)) { }
    Over2ms += Ticks > Frequency / 500;
  }
};

// Runs new code once, Size bytes of it, and leaves it at Code. Returns how many of its functions had a wrong result.
uint32_t RunNewCode(uint8_t*& Code, uint32_t Seed, size_t Size, Pauses& Times, int64_t Frequency) {
  constexpr size_t FunctionSize = 1024;
  Code = static_cast<uint8_t*>(VirtualAlloc(nullptr, Size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
  if (!Code) {
    return 1;
  }
  uint32_t Wrong = 0;
  std::vector<uint32_t> Results;
  const uint32_t Arg = Seed;
  for (size_t Offset = 0; Offset < Size; Offset += FunctionSize) {
    auto Out = Code + Offset;
    const auto End = Out + FunctionSize;
    uint32_t Result = Arg;
#ifdef _WIN64
    memcpy(Out, "\x89\xC8", 2); // mov eax, ecx
    Out += 2;
#else
    memcpy(Out, "\x8B\x44\x24\x04", 4); // mov eax, [esp + 4]
    Out += 4;
#endif
    while (End - Out > 12) {
      Seed = Seed * 1664525 + 1013904223;
      const uint32_t Factor = Seed | 1;
      memcpy(Out, "\x69\xC0", 2); // imul eax, eax, Factor
      memcpy(Out + 2, &Factor, 4);
      Out[6] = 0x05; // add eax, Seed
      memcpy(Out + 7, &Seed, 4);
      Out += 11;
      Result = Result * Factor + Seed;
    }
    *Out = 0xC3;
    Results.push_back(Result);
  }
  FlushInstructionCache(GetCurrentProcess(), Code, Size);
  auto Last = Now();
  for (size_t i = 0; i < Results.size(); ++i) {
    Wrong += reinterpret_cast<uint32_t(__cdecl*)(uint32_t)>(Code + i * FunctionSize)(Arg) != Results[i];
    const auto Time = Now();
    Times.Add(Time - Last, Frequency);
    Last = Time;
  }
  return Wrong;
}

// A call that does nothing, but that the compiler has to keep.
__attribute__((noinline)) void DoNothing() {
  asm volatile("");
}

size_t MemoryInUse() {
  PROCESS_MEMORY_COUNTERS Counters {};
  Counters.cb = sizeof(Counters);
  GetProcessMemoryInfo(GetCurrentProcess(), &Counters, sizeof(Counters));
  return Counters.WorkingSetSize;
}
} // namespace

TEST_CASE("Old code buffers: threads that wait") {
  constexpr size_t NumFillers = 4, MaxRounds = 24;
  // The translated code of one round is more than 16 MB
  constexpr size_t RoundSize = 8 * MB;

  // With small buffers, this also checks the memory. That needs some rounds, so a slow machine gets more time for them.
  char Value[32] {};
  GetEnvironmentVariableA("FEX_MAXCODEBUFFERSIZE", Value, sizeof(Value));
  const bool SmallBuffers = atoll(Value) == 16 * MB;
  const DWORD MaxTime = SmallBuffers ? 60'000 : 20'000;

  AddVectoredExceptionHandler(1, WaitInHandler);
  std::vector<std::unique_ptr<Waiter>> Waiters;
  for (int Kind = 0; Kind < Waiter::NUM_KINDS; ++Kind) {
    for (int Levels : {0, 1, 6, 40}) {
      Waiters.push_back(Start(Kind, Levels));
    }
  }

  Value[0] = 0;
  GetEnvironmentVariableA("SLEEPING_THREADS", Value, sizeof(Value));
  for (int i = 0; i < atoi(Value); ++i) {
    Waiters.push_back(Start(Waiter::Plain, 1));
  }
  const auto NumWoken = Waiters.size() - atoi(Value);

  // These go in and out of native code all the time.
  std::atomic<bool> Stop {};
  std::atomic<uint32_t> Wrong {}, Switches {};
  std::vector<std::thread> Busy;
  std::atomic<int> Started {};
  for (int i = 0; i < 3; ++i) {
    Busy.emplace_back([&, i] {
      Waiter W;
      W.Kind = i == 1 ? Waiter::Callback : Waiter::Plain;
      ++Started;
      for (uint32_t Value = 0; !Stop; ++Value) {
        SetEvent(W.Event);
        Wrong += Go(W, 3, Value) != Expected(3, Value);
        ++Switches;
      }
      CloseHandle(W.Event);
    });
  }
  // This one never leaves translated code by itself. It has to call something, or nobody could suspend it: inside of a loop, FEX only looks
  // for a suspend request if the loop has a call. Without one, this test waits forever.
  Busy.emplace_back([&] {
    volatile uint32_t Value = 1;
    ++Started;
    while (!Stop) {
      Value = Value * 31 + 1;
      DoNothing();
    }
  });
  while (Started != static_cast<int>(Busy.size()) || Switches == 0) {
    Sleep(1);
  }

  const auto Begin = GetTickCount();
  const auto Before = MemoryInUse();
  LARGE_INTEGER Frequency;
  QueryPerformanceFrequency(&Frequency);
  Pauses Times;
  std::array<uint8_t*, NumFillers> Code {};
  size_t Rounds = 0;
  uint32_t Woken = 0;
  for (; Rounds < MaxRounds && GetTickCount() - Begin < MaxTime; ++Rounds) {
    // The code of the round before stays until here. When it's freed, FEX empties the call-return stacks of all threads. That must not
    // happen between the replacement of a buffer and the return of a thread that waited, or it would hide an entry that was left there.
    for (auto It : Code) {
      if (It) {
        VirtualFree(It, 0, MEM_RELEASE);
      }
    }

    // In every other round, the busy threads are stopped wherever they are.
    const bool Suspend = Rounds % 2;
    for (auto& Thread : Busy) {
      if (Suspend) {
        CONTEXT Context {};
        Context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
        SuspendThread(Thread.native_handle());
        Wrong += !GetThreadContext(Thread.native_handle(), &Context);
      }
    }

    std::vector<std::thread> Fillers;
    for (size_t i = 0; i < NumFillers; ++i) {
      Fillers.emplace_back(
        [&, i] { Wrong += RunNewCode(Code[i], Rounds * NumFillers + i + 1, RoundSize / NumFillers, Times, Frequency.QuadPart); });
    }
    for (auto& Thread : Fillers) {
      Thread.join();
    }
    for (auto& Thread : Busy) {
      if (Suspend) {
        ResumeThread(Thread.native_handle());
      }
    }

    // Most threads sleep through many buffers, and there are always some that start to wait in this one.
    for (size_t i = Rounds % 5; i < NumWoken; i += 5) {
      if (i % 2) {
        // Whoever looks at a sleeping thread gets its state, whatever happened to its code.
        CONTEXT Context {};
        Context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
        SuspendThread(Waiters[i]->Thread);
        Wrong += !GetThreadContext(Waiters[i]->Thread, &Context);
        ResumeThread(Waiters[i]->Thread);
      }
      Waiters[i]->Wake();
      ++Woken;
    }
    Waiters.push_back(Start(Waiter::Plain, 2));
    Waiters.push_back(Start(Waiter::Callback, 2));
  }
  const auto Time = GetTickCount() - Begin;

  // If all buffers stayed, these alone would have 16 MB for each round. FEX gives them back in a thread of its own, which can still be busy
  // with the last ones.
  const auto Limit = Before + Rounds * 16 * MB * 2 / 3;
  auto After = MemoryInUse();
  for (int i = 0; SmallBuffers && After >= Limit && i < 100; ++i) {
    Sleep(100);
    After = MemoryInUse();
  }

  Stop = true;
  for (auto& Thread : Busy) {
    Thread.join();
  }
  uint32_t Returned = 0;
  for (auto& W : Waiters) {
    W->Stop = true;
    W->Wake();
  }
  const auto Stopped = GetTickCount();
  for (auto& W : Waiters) {
    // The first of all wakes can have come before the thread waited, then it needs another one.
    while (WaitForSingleObject(W->Thread, 1000) == WAIT_TIMEOUT && GetTickCount() - Stopped < 30'000) {
      W->Wake();
    }
    CAPTURE(W->Kind, W->Levels, W->Returned.load());
    CHECK(WaitForSingleObject(W->Thread, 0) == WAIT_OBJECT_0);
    CHECK(W->Wrong == 0);
    Returned += W->Returned;
  }

  printf("%zu rounds in %lu ms, %zu threads woken %u times and back %u times, %u switches, memory in use %zu MB before and %zu MB after\n",
         Rounds, Time, Waiters.size(), Woken, Returned, Switches.load(), Before / MB, After / MB);
  printf("new functions: the slowest took %.1f ms, %u more than 2 ms\n", Times.Longest.load() * 1e3 / Frequency.QuadPart, Times.Over2ms.load());
  CHECK(Wrong == 0);
  CHECK(Returned >= Waiters.size());

  if (SmallBuffers && Rounds >= 16) {
    CHECK(After < Limit);
  } else if (SmallBuffers) {
    printf("the memory wasn't checked: this needs 16 rounds\n");
  }
}
