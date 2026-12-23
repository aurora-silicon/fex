// x86-64 Linux never gives the last page below 2^47 to a process. A fault there has the error code of an address of the kernel.

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <sys/mman.h>
#include <unistd.h>

TEST_CASE("Last page: mmap doesn't return it") {
  constexpr uintptr_t LastPage = 0x7fff'ffff'f000ULL;
  const size_t PageSize = sysconf(_SC_PAGESIZE);

  // The kernel takes a hint if the place is free.
  void* Ptr = mmap(reinterpret_cast<void*>(LastPage), PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Ptr != MAP_FAILED);
  CHECK(reinterpret_cast<uintptr_t>(Ptr) < LastPage);
  munmap(Ptr, PageSize);
}
