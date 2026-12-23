// Each write with modify_ldt puts the segments of a thread into a new table and unmaps the old one. If a signal handler does that, the
// interrupted code has to use the new table as well.

#include <catch2/catch_test_macros.hpp>

#include <asm/ldt.h>
#include <csignal>
#include <cstdint>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
long WriteLDT() {
  // A data segment for all of the first 4 GB
  user_desc Desc {};
  Desc.entry_number = 0;
  Desc.limit = 0xFFFFF;
  Desc.limit_in_pages = 1;
  Desc.seg_32bit = 1;
  Desc.useable = 1;
  return syscall(SYS_modify_ldt, 0x11, &Desc, sizeof(Desc));
}

// This reads the segment from the table. In 64-bit mode, nothing uses its contents.
__attribute__((noinline)) uint16_t LoadES(uint16_t Selector) {
  uint16_t Result;
  __asm volatile("mov es, %1; mov %0, es;" : "=r"(Result) : "r"(Selector));
  return Result;
}

volatile long HandlerResult;
void Handler(int) {
  HandlerResult = WriteLDT();
}
} // namespace

TEST_CASE("Signals: the LDT can be changed in a handler") {
  if (WriteLDT() != 0) {
    SKIP("no modify_ldt");
  }

  struct sigaction Action {};
  Action.sa_handler = Handler;
  REQUIRE(sigaction(SIGUSR1, &Action, nullptr) == 0);

  // Something else can get the memory of the old table, so try it more than once.
  for (int i = 0; i < 10; ++i) {
    REQUIRE(WriteLDT() == 0);
    HandlerResult = -1;
    REQUIRE(raise(SIGUSR1) == 0);
    REQUIRE(HandlerResult == 0);

    // The first segment of the LDT, for user mode
    constexpr uint16_t Selector = (0 << 3) | (1 << 2) | 3;
    CHECK(LoadES(Selector) == Selector);
    CHECK(LoadES(0) == 0);
  }
}
