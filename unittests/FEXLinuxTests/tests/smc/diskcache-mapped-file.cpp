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

// Returns a memfd with the first Size bytes of this program, so it starts with an ELF header.
static int CopyProgram(size_t Size) {
  const int Program = open("/proc/self/exe", O_RDONLY);
  REQUIRE(Program != -1);
  const int FD = memfd_create("program", 0);
  REQUIRE(FD != -1);
  REQUIRE(sendfile(FD, Program, nullptr, Size) == static_cast<ssize_t>(Size));
  close(Program);
  return FD;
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
  const int FD = CopyProgram(2 * Page);

  std::vector<uint8_t> Expected(Page);
  REQUIRE(pread(FD, Expected.data(), Page, Page) == static_cast<ssize_t>(Page));
  CHECK(memcmp(Map(FD, Page, Page), Expected.data(), Page) == 0);
  close(FD);
}

// Code changes through a mapping that isn't executable, as in JITs that never map memory writable and executable at once.
TEST_CASE("DiskCache: write code to an ELF file that is mapped twice") {
  const size_t Page = sysconf(_SC_PAGESIZE);
  const int FD = CopyProgram(2 * Page);

  uint8_t* Writable {};
  bool MapForEachWrite = false;
  SECTION("Writable mapping stays") {
    Writable = Map(FD, 2 * Page, 0);
  }
  SECTION("New writable mapping for each write") {
    MapForEachWrite = true;
  }

  void* File = mmap(nullptr, 2 * Page, PROT_READ | PROT_EXEC, MAP_SHARED, FD, 0);
  REQUIRE(File != MAP_FAILED);
  auto Function = reinterpret_cast<int (*)()>(static_cast<uint8_t*>(File) + Page);

  for (uint8_t i = 0; i < 3; ++i) {
    // mov eax, i; ret
    const uint8_t Code[] = {0xB8, i, 0, 0, 0, 0xC3};
    if (MapForEachWrite) {
      Writable = Map(FD, 2 * Page, 0);
    }
    memcpy(Writable + Page, Code, sizeof(Code));
    if (MapForEachWrite) {
      munmap(Writable, 2 * Page);
    }
    CHECK(Function() == i);
  }
  close(FD);
}
