// Each thread in FEX has a table for the targets of indirect jumps. It grows when it is too small. If that happens while a signal handler
// runs, translated code must not go back to the old size after the handler: it would keep targets in places where FEX doesn't look when the
// program changes their code, and go on running the old code.

#include <catch2/catch_test_macros.hpp>

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>

namespace {
// The low 16 bits of their addresses are the same, so in the smallest table they share a few places. If all are called in turn, almost
// every call misses.
constexpr size_t NumFunctions = 1000;
constexpr size_t Distance = 64 * 1024;
constexpr size_t MapSize = NumFunctions * Distance;
uint8_t* Code;

void SetResult(size_t i, uint32_t Result) {
  memcpy(Code + i * Distance + 1, &Result, sizeof(Result));
}

__attribute__((noinline)) uint32_t Call(size_t i) {
  return reinterpret_cast<uint32_t (*)()>(Code + i * Distance)();
}

volatile size_t WrongInHandler;

void CallAll(size_t Begin, size_t End) {
  for (size_t i = Begin; i < End; ++i) {
    WrongInHandler = WrongInHandler + (Call(i) != i);
  }
}

void Handler(int) {
  // The first calls translate the functions. The next ones miss, and before they are through, FEX has counted enough misses for a larger table.
  CallAll(0, NumFunctions);
  CallAll(0, NumFunctions);
}
} // namespace

TEST_CASE("Signals: changed code isn't run anymore after a handler during which FEX changed the size of a table") {
  void* Map = mmap(nullptr, MapSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  REQUIRE(Map != MAP_FAILED);
  Code = static_cast<uint8_t*>(Map);
  for (size_t i = 0; i < NumFunctions; ++i) {
    // mov eax, i
    // ret
    Code[i * Distance] = 0xB8;
    SetResult(i, i);
    Code[i * Distance + 5] = 0xC3;
  }

  struct sigaction Action {};
  Action.sa_handler = Handler;
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);
  REQUIRE(raise(SIGUSR1) == 0);
  CHECK(WrongInHandler == 0);

  size_t WrongBefore = 0;
  size_t WrongAfter = 0;
  for (size_t i = 0; i < NumFunctions; ++i) {
    // Puts the function into the table
    WrongBefore += Call(i) != i;
    SetResult(i, i + NumFunctions);
    WrongAfter += Call(i) != i + NumFunctions;
  }
  CHECK(WrongBefore == 0);
  CHECK(WrongAfter == 0);

  munmap(Map, MapSize);
}
