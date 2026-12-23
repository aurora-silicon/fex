// SPDX-License-Identifier: MIT
// FEX keeps what it set up for a thread that ended and uses it for a new one. The new thread must get nothing else from the old one, and
// must not run code that has changed since.
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
template<typename F>
bool Start(pthread_t* Thread, F& Fn, bool Detached = false, size_t StackSize = 256 * 1024) {
  pthread_attr_t Attr;
  pthread_attr_init(&Attr);
  pthread_attr_setstacksize(&Attr, StackSize);
  pthread_attr_setdetachstate(&Attr, Detached ? PTHREAD_CREATE_DETACHED : PTHREAD_CREATE_JOINABLE);
  const auto Call = [](void* Arg) -> void* {
    (*static_cast<F*>(Arg))();
    return nullptr;
  };
  const bool Result = pthread_create(Thread, &Attr, Call, &Fn) == 0;
  pthread_attr_destroy(&Attr);
  return Result;
}

template<typename F>
bool RunThread(F&& Fn) {
  pthread_t Thread;
  return Start(&Thread, Fn) && pthread_join(Thread, nullptr) == 0;
}

// A page with a function that returns a number
class Function {
public:
  Function() {
    Map();
  }
  ~Function() {
    munmap(Code, Size);
  }

  void Map() {
    Code =
      static_cast<uint8_t*>(mmap(Code, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | (Code ? MAP_FIXED : 0), -1, 0));
    REQUIRE(Code != MAP_FAILED);
  }

  void Set(uint32_t Value) {
    uint8_t Bytes[] = {0xB8, 0, 0, 0, 0, 0xC3}; // mov eax, Value; ret
    memcpy(Bytes + 1, &Value, sizeof(Value));
    memcpy(Code, Bytes, sizeof(Bytes));
  }

  void Protect(int Prot) {
    mprotect(Code, Size, Prot);
  }

  uint32_t operator()() const {
    return reinterpret_cast<uint32_t (*)()>(Code)();
  }

private:
  static constexpr size_t Size = 4096;
  uint8_t* Code {};
};

uint32_t GetMXCSR() {
  uint32_t Value;
  __asm volatile("stmxcsr %0" : "=m"(Value));
  return Value;
}

void SetMXCSR(uint32_t Value) {
  __asm volatile("ldmxcsr %0" : : "m"(Value));
}

uint16_t GetFCW() {
  uint16_t Value;
  __asm volatile("fnstcw %0" : "=m"(Value));
  return Value;
}

void SetFCW(uint16_t Value) {
  __asm volatile("fldcw %0" : : "m"(Value));
}

__attribute__((noinline)) uint32_t CountCalls(uint32_t Depth) {
  const uint32_t Result = Depth > 1 ? CountCalls(Depth - 1) : 0;
  // So that the compiler doesn't make this a loop
  __asm volatile("" : : : "memory");
  return Result + 1;
}

constexpr uint32_t MXCSRRounding = 0x6000;
constexpr uint16_t FCWRounding = 0x0C00;

thread_local int Local = 5;
} // namespace

TEST_CASE("threads: a new thread gets nothing from an ended one") {
  static char AltStack[64 * 1024];
  int Failed = 0;
  for (int i = 0; i < 3000 && !Failed; ++i) {
    const bool Ran = RunThread([&] {
      sigset_t Mask;
      stack_t Stack {};
      Failed |= pthread_sigmask(SIG_SETMASK, nullptr, &Mask) != 0 || sigismember(&Mask, SIGUSR2) ? 1 : 0;
      Failed |= sigaltstack(nullptr, &Stack) != 0 || Stack.ss_flags != SS_DISABLE ? 2 : 0;
      Failed |= Local != 5 ? 4 : 0;
      Failed |= (GetMXCSR() & MXCSRRounding) != 0 ? 8 : 0;
      Failed |= (GetFCW() & FCWRounding) != 0 ? 16 : 0;

      // Leave something behind
      Local = i;
      sigemptyset(&Mask);
      sigaddset(&Mask, SIGUSR2);
      pthread_sigmask(SIG_BLOCK, &Mask, nullptr);
      Stack.ss_sp = AltStack;
      Stack.ss_size = sizeof(AltStack);
      Stack.ss_flags = 0;
      sigaltstack(&Stack, nullptr);
      SetMXCSR(GetMXCSR() | MXCSRRounding);
      SetFCW(GetFCW() | FCWRounding);
    });
    Failed |= Ran ? 0 : 32;
  }
  CHECK(Failed == 0);
}

TEST_CASE("threads: a new thread runs the code that is there now") {
  Function Fn;
  int Failed = 0;
  for (uint32_t i = 0; i < 3000 && !Failed; ++i) {
    switch (i % 4) {
    case 0: break;
    case 1: Fn.Map(); break;
    case 2: Fn.Protect(PROT_READ | PROT_WRITE); break;
    case 3:
      // Change it twice, with nobody to run the first one
      Fn.Set(~i);
      break;
    }
    Fn.Set(i);
    Fn.Protect(PROT_READ | PROT_WRITE | PROT_EXEC);

    uint32_t Results[2] {};
    pthread_t Threads[2];
    auto First = [&] {
      Results[0] = Fn();
    };
    auto Second = [&] {
      Results[1] = Fn();
    };
    if (!Start(&Threads[0], First) || !Start(&Threads[1], Second)) {
      FAIL("Couldn't start a thread");
    }
    pthread_join(Threads[0], nullptr);
    pthread_join(Threads[1], nullptr);
    Failed += Results[0] != i || Results[1] != i;
  }
  CHECK(Failed == 0);
}

TEST_CASE("threads: code changes while threads start and end") {
  Function Fn;
  Fn.Set(0);
  std::atomic<bool> Stop {};
  std::atomic<uint32_t> Written {};
  std::atomic<int> Failed {};
  auto Loop = [&] {
    while (!Stop) {
      const bool Ran = RunThread([&] {
        const uint32_t Before = Written;
        const uint32_t Value = Fn();
        // The writer can be one ahead of what it has told.
        Failed += Value < Before || Value > Written + 1;
      });
      Failed += !Ran;
    }
  };
  pthread_t Threads[2];
  REQUIRE(Start(&Threads[0], Loop));
  REQUIRE(Start(&Threads[1], Loop));
  for (uint32_t i = 1; i < 3000 && !Failed; ++i) {
    // Threads run the code meanwhile, so change only one byte or the whole number at once.
    Fn.Set(i);
    Written = i;
    usleep(20);
  }
  Stop = true;
  pthread_join(Threads[0], nullptr);
  pthread_join(Threads[1], nullptr);
  CHECK(Failed == 0);
}

TEST_CASE("threads: end in a signal handler") {
  struct sigaction Action {};
  Action.sa_handler = [](int) {
    syscall(SYS_exit, 0);
  };
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);

  Function Fn;
  int Failed = 0;
  for (uint32_t i = 0; i < 1000 && !Failed; ++i) {
    Fn.Set(i);
    bool Returned = false;
    Failed += !RunThread([&] {
      Fn();
      pthread_kill(pthread_self(), SIGUSR1);
      Returned = true;
    });
    Failed += Returned;

    uint32_t Result = ~i;
    Failed += !RunThread([&] { Result = Fn(); });
    Failed += Result != i;
  }
  CHECK(Failed == 0);
  signal(SIGUSR1, SIG_DFL);
}

TEST_CASE("threads: some with many nested calls") {
  // FEX keeps track of up to 65,536 of them.
  constexpr uint32_t Depths[] = {100'000, 10, 5'000, 10};
  int Failed = 0;
  for (int i = 0; i < 1000 && !Failed; ++i) {
    const uint32_t Depth = Depths[i % 4];
    uint32_t Result = 0;
    auto Fn = [&] {
      Result = CountCalls(Depth);
    };
    pthread_t Thread;
    Failed += !Start(&Thread, Fn, false, 16 * 1024 * 1024) || pthread_join(Thread, nullptr) != 0 || Result != Depth;
  }
  CHECK(Failed == 0);
}

TEST_CASE("threads: many detached ones at once") {
  constexpr int Count = 20;
  std::atomic<int> Done {};
  auto Work = [&] {
    // Some code that uses the call-return stack
    struct Fibonacci {
      __attribute__((noinline)) static int Get(int n) {
        return n < 2 ? n : Get(n - 1) + Get(n - 2);
      }
    };
    if (Fibonacci::Get(10) == 55) {
      ++Done;
    }
  };
  for (int Round = 0; Round < 100; ++Round) {
    Done = 0;
    int Started = 0;
    for (int i = 0; i < Count; ++i) {
      pthread_t Thread;
      Started += Start(&Thread, Work, true);
    }
    REQUIRE(Started == Count);
    // Fails with a timeout if one is wrong
    for (int i = 0; i < 10'000 && Done != Count; ++i) {
      usleep(1000);
    }
    REQUIRE(Done == Count);
  }
}

TEST_CASE("threads: in a forked child while others start and end") {
  std::atomic<bool> Stop {};
  std::atomic<int> Failed {};
  auto Loop = [&] {
    while (!Stop) {
      Failed += !RunThread([] { });
    }
  };
  pthread_t Threads[2];
  REQUIRE(Start(&Threads[0], Loop));
  REQUIRE(Start(&Threads[1], Loop));

  Function Fn;
  for (uint32_t i = 0; i < 100 && !Failed; ++i) {
    Fn.Set(i);
    uint32_t Result = ~i;
    Failed += !RunThread([&] { Result = Fn(); }) || Result != i;

    const pid_t Child = fork();
    if (Child == 0) {
      alarm(20);
      int Wrong = 0;
      for (uint32_t j = 1000; j < 1010; ++j) {
        Fn.Set(j);
        Wrong += !RunThread([&] { Result = Fn(); }) || Result != j;
      }
      _exit(Wrong);
    }
    int Status = -1;
    Failed += waitpid(Child, &Status, 0) != Child || Status != 0;

    // The child's code isn't ours.
    Failed += !RunThread([&] { Result = Fn(); }) || Result != i;
  }
  Stop = true;
  pthread_join(Threads[0], nullptr);
  pthread_join(Threads[1], nullptr);
  CHECK(Failed == 0);
}
