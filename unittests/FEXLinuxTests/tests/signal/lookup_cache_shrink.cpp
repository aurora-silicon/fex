// SPDX-License-Identifier: MIT
// FEX makes the L1 lookup cache of a thread larger or smaller once per second. When it gets smaller while a signal handler runs, the
// interrupted code still continues with the larger size, as that is part of the state that sigreturn restores.
// CMake switches the L2 lookup cache on for this test. Only then the dispatcher writes to L1 with this size.
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <time.h>

namespace {
// Each function returns its number. They are spread over the whole table, and those behind MANY are only for single lookups.
constexpr uint32_t MANY = 2048;
constexpr uint32_t FEW = 32; // FEX looks at the clock after as many lookups
constexpr uint32_t COUNT = MANY + 2 * FEW;
constexpr size_t STRIDE = 16;

uint8_t* Code;
bool HandlerResult {};

bool Call(uint32_t Begin, uint32_t End) {
  bool Result = true;
  for (uint32_t i = Begin; i < End; ++i) {
    Result &= reinterpret_cast<uint32_t (*)()>(Code + i * STRIDE)() == i;
  }
  return Result;
}

void Sleep() {
  timespec Time {.tv_sec = 1, .tv_nsec = 200'000'000};
  while (nanosleep(&Time, &Time) == -1 && errno == EINTR)
    ;
}

void Handler(int) {
  // Few lookups for more than a second: the table gets smaller.
  Sleep();
  HandlerResult = Call(MANY + FEW, COUNT);
}

void* CompileAll(void*) {
  return Call(0, COUNT) ? Code : nullptr;
}

void* Run(void*) {
  // Another thread has compiled these, so each first call is a lookup in the shared table. Many of them: the table gets larger.
  bool Result = Call(0, MANY);
  Sleep();
  Result &= Call(MANY, MANY + FEW);

  Result &= raise(SIGUSR1) == 0 && HandlerResult;

  Result &= Call(0, COUNT);
  return Result ? Code : nullptr;
}

bool RunThread(void* (*Func)(void*)) {
  pthread_t Thread;
  void* Result {};
  return pthread_create(&Thread, nullptr, Func, nullptr) == 0 && pthread_join(Thread, &Result) == 0 && Result != nullptr;
}
} // namespace

TEST_CASE("lookup cache gets smaller in a signal handler") {
  Code = static_cast<uint8_t*>(mmap(nullptr, COUNT * STRIDE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Code != MAP_FAILED);
  for (uint32_t i = 0; i < COUNT; ++i) {
    uint8_t* Function = Code + i * STRIDE;
    Function[0] = 0xb8; // mov eax, i
    memcpy(Function + 1, &i, sizeof(i));
    Function[5] = 0xc3; // ret
  }
  REQUIRE(mprotect(Code, COUNT * STRIDE, PROT_READ | PROT_EXEC) == 0);

  struct sigaction Action {};
  Action.sa_handler = Handler;
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);

  REQUIRE(RunThread(CompileAll));
  CHECK(RunThread(Run));
}
