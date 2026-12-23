// Linux maps a file that is shorter than the mapping, even an empty one. Only an access to a page after its end raises SIGBUS.
//
// With its caches, FEX looks for an ELF header in each executable file that is mapped. It can't read that through the mapping then.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

TEST_CASE("mmap: Executable file that is still empty") {
  const int Flags = GENERATE(MAP_SHARED, MAP_PRIVATE);
  CAPTURE(Flags);

  const int FD = memfd_create("empty", MFD_CLOEXEC);
  REQUIRE(FD != -1);
  REQUIRE(fchmod(FD, 0700) == 0);

  void* Map = mmap(nullptr, 4096, PROT_READ, Flags, FD, 0);
  REQUIRE(Map != MAP_FAILED);

  // Once the file has data, the mapping shows it
  constexpr char Data[] = "not an ELF file";
  REQUIRE(pwrite(FD, Data, sizeof(Data), 0) == sizeof(Data));
  CHECK(memcmp(Map, Data, sizeof(Data)) == 0);

  // This waits forever if the first mmap has left FEX's lock locked
  void* Second = mmap(nullptr, 4096, PROT_READ, Flags, FD, 0);
  REQUIRE(Second != MAP_FAILED);
  CHECK(memcmp(Second, Data, sizeof(Data)) == 0);

  CHECK(munmap(Second, 4096) == 0);
  CHECK(munmap(Map, 4096) == 0);
  close(FD);
}
