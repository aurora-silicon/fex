#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <unistd.h>

// 32-bit programs can make system calls by calling the address in AT_SYSINFO. musl does it for all of them.
static int CallSysinfo(uintptr_t Entry, int Number) {
  int Result;
  __asm volatile("call %[Entry]" : "=a"(Result) : "a"(Number), [Entry] "r"(Entry) : "cc", "memory");
  return Result;
}

TEST_CASE("AT_SYSINFO: system call through the entry point") {
  const uintptr_t Entry = getauxval(AT_SYSINFO);
  REQUIRE(Entry != 0);
  CHECK(CallSysinfo(Entry, SYS_getpid) == getpid());
  CHECK(CallSysinfo(Entry, SYS_getppid) == getppid());
}
