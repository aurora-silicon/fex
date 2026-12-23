// Without a limit for the stack, Linux gives a program another memory layout. It looks for free addresses from the bottom up then, and
// starts far above 4 GiB on 64-bit systems. A 32-bit program still has to get memory in FEX, and has to see the limit that was set for it.

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

// The program that the test starts
TEST_CASE("Unlimited stack: use memory", "[.child]") {
  struct rlimit Limit {};
  REQUIRE(getrlimit(RLIMIT_STACK, &Limit) == 0);
  CHECK(Limit.rlim_cur == RLIM_INFINITY);

  constexpr size_t Size = 1024 * 1024;
  void* Map = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Map != MAP_FAILED);
  memset(Map, 1, Size);
  CHECK(munmap(Map, Size) == 0);

  // Too large for the heap, so malloc needs mmap as well
  constexpr size_t LargeSize = 32 * Size;
  void* Memory = malloc(LargeSize);
  REQUIRE(Memory != nullptr);
  memset(Memory, 1, LargeSize);
  free(Memory);
}

TEST_CASE("Unlimited stack: start a program") {
  struct rlimit Limit {};
  REQUIRE(getrlimit(RLIMIT_STACK, &Limit) == 0);
  if (Limit.rlim_max != RLIM_INFINITY) {
    SKIP("The limit for the stack can't be removed");
  }

  const pid_t Child = fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    // The layout is chosen when a program is started
    Limit.rlim_cur = RLIM_INFINITY;
    if (setrlimit(RLIMIT_STACK, &Limit) == 0) {
      execl("/proc/self/exe", "unlimited_stack", "[child]", nullptr);
    }
    _exit(127);
  }

  int Status {};
  REQUIRE(waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);
}
