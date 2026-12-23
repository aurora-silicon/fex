/*
  tests mappings of executable files. With the disk cache, FEX looks for an ELF header if such a file is mapped from its start.
*/

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <unistd.h>
#include <vector>

#include <catch2/catch_test_macros.hpp>

static uint8_t* Map(int FD, size_t Size, off_t Offset) {
  void* File = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_SHARED, FD, Offset);
  REQUIRE(File != MAP_FAILED);
  return static_cast<uint8_t*>(File);
}

// A memfd is executable by default.
TEST_CASE("DiskCache: map an empty file") {
  const size_t Page = sysconf(_SC_PAGESIZE);
  const int FD = memfd_create("empty", 0);
  REQUIRE(FD != -1);
  volatile uint8_t* File = Map(FD, Page, 0);

  // The mapping can be used once the file has grown.
  REQUIRE(ftruncate(FD, Page) == 0);
  File[0] = 42;
  CHECK(File[0] == 42);
  close(FD);
}

TEST_CASE("DiskCache: map an ELF file from its second page first") {
  const size_t Page = sysconf(_SC_PAGESIZE);
  const int Program = open("/proc/self/exe", O_RDONLY);
  REQUIRE(Program != -1);
  const int FD = memfd_create("program", 0);
  REQUIRE(FD != -1);
  REQUIRE(sendfile(FD, Program, nullptr, 2 * Page) == static_cast<ssize_t>(2 * Page));

  std::vector<uint8_t> Expected(Page);
  REQUIRE(pread(FD, Expected.data(), Page, Page) == static_cast<ssize_t>(Page));
  CHECK(memcmp(Map(FD, Page, Page), Expected.data(), Page) == 0);
  close(Program);
  close(FD);
}
