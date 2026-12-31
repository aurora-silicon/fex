// 64-bit programs can have mappings below 4 GiB, with MAP_32BIT or by asking for the address.

#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <sys/mman.h>

namespace {
constexpr int Flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
constexpr size_t PageSize = 4096;
constexpr uintptr_t FourGiB = 0x1'0000'0000;

bool IsMapped(const void* Address) {
  unsigned char Vec;
  return mincore(const_cast<void*>(Address), PageSize, &Vec) == 0;
}
} // namespace

TEST_CASE("munmap of a range that crosses 4 GiB") {
  constexpr size_t Size = 0x40'0000;
  auto Base = reinterpret_cast<char*>(FourGiB - Size / 2);
  char* Ptr = static_cast<char*>(mmap(Base, Size, PROT_READ | PROT_WRITE, Flags | MAP_FIXED_NOREPLACE, -1, 0));
  REQUIRE(Ptr == Base);
  Ptr[0] = Ptr[Size / 2] = Ptr[Size - 1] = 1;

  CHECK(munmap(Ptr, Size) == 0);
  CHECK(!IsMapped(Ptr));
  CHECK(!IsMapped(Ptr + Size / 2));
  CHECK(!IsMapped(Ptr + Size - PageSize));
}

TEST_CASE("munmap of 4 GiB that start at a low address") {
  // Chromium's allocator does this.
  void* Ptr = mmap(reinterpret_cast<void*>(0x1'0000), FourGiB, PROT_NONE, Flags, -1, 0);
  REQUIRE(Ptr != MAP_FAILED);
  CHECK(munmap(Ptr, FourGiB) == 0);
  CHECK(!IsMapped(Ptr));
}

TEST_CASE("munmap rounds the length up") {
  char* Ptr = static_cast<char*>(mmap(nullptr, 3 * PageSize, PROT_READ | PROT_WRITE, Flags | MAP_32BIT, -1, 0));
  REQUIRE(Ptr != MAP_FAILED);
  CHECK(munmap(Ptr, PageSize + 100) == 0);
  CHECK(!IsMapped(Ptr));
  CHECK(!IsMapped(Ptr + PageSize));
  CHECK(IsMapped(Ptr + 2 * PageSize));
  CHECK(munmap(Ptr + 2 * PageSize, 1) == 0);
  CHECK(!IsMapped(Ptr + 2 * PageSize));
}

TEST_CASE("munmap fails for an address or length that isn't valid") {
  char* Ptr = static_cast<char*>(mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, Flags | MAP_32BIT, -1, 0));
  REQUIRE(Ptr != MAP_FAILED);
  errno = 0;
  CHECK(munmap(Ptr + 1, PageSize) == -1);
  CHECK(errno == EINVAL);
  errno = 0;
  CHECK(munmap(Ptr, 0) == -1);
  CHECK(errno == EINVAL);
  CHECK(munmap(Ptr, PageSize) == 0);
}

TEST_CASE("Memory of MAP_32BIT can be used again after munmap") {
  // 8 GiB in total, so it only fits if munmap gives the addresses back.
  constexpr size_t Size = 512 * 1024 * 1024;
  for (int i = 0; i < 16; ++i) {
    char* Ptr = static_cast<char*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE, Flags | MAP_32BIT, -1, 0));
    REQUIRE(Ptr != MAP_FAILED);
    CHECK(reinterpret_cast<uintptr_t>(Ptr) + Size <= 0x8000'0000);
    Ptr[0] = 1;
    // An uneven length for every second one
    CHECK(munmap(Ptr, Size - (i % 2) * 100) == 0);
  }
}

TEST_CASE("Memory of MAP_32BIT can be used again after mremap") {
  // Also 8 GiB in total. The casts are there because Catch2 prints a char* as a string.
  constexpr size_t Size = 512 * 1024 * 1024;

  SECTION("made it smaller") {
    for (int i = 0; i < 16; ++i) {
      CAPTURE(i);
      char* Ptr = static_cast<char*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE, Flags | MAP_32BIT, -1, 0));
      REQUIRE(static_cast<void*>(Ptr) != MAP_FAILED);
      Ptr[0] = 1;
      // An uneven length for every second one
      CHECK(mremap(Ptr, Size, PageSize - (i % 2) * 100, 0) == static_cast<void*>(Ptr));
      CHECK(Ptr[0] == 1);
      CHECK(!IsMapped(Ptr + PageSize));
      CHECK(munmap(Ptr, PageSize) == 0);
    }
  }

  SECTION("moved it") {
    for (int i = 0; i < 16; ++i) {
      CAPTURE(i);
      char* Ptr = static_cast<char*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE, Flags | MAP_32BIT, -1, 0));
      REQUIRE(static_cast<void*>(Ptr) != MAP_FAILED);
      Ptr[0] = 1;
      void* Target = mmap(nullptr, Size, PROT_NONE, Flags, -1, 0);
      REQUIRE(Target != MAP_FAILED);
      REQUIRE(reinterpret_cast<uintptr_t>(Target) >= FourGiB);
      char* Moved = static_cast<char*>(mremap(Ptr, Size, Size, MREMAP_MAYMOVE | MREMAP_FIXED, Target));
      REQUIRE(static_cast<void*>(Moved) == Target);
      CHECK(Moved[0] == 1);
      CHECK(!IsMapped(Ptr));
      CHECK(munmap(Moved, Size) == 0);
    }
  }
}

TEST_CASE("mremap with MREMAP_DONTUNMAP keeps the old addresses of MAP_32BIT in use") {
  constexpr size_t Size = 16 * PageSize;
  char* Ptr = static_cast<char*>(mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
  REQUIRE(static_cast<void*>(Ptr) != MAP_FAILED);
  Ptr[0] = 1;
  char* Moved = static_cast<char*>(mremap(Ptr, Size, Size, MREMAP_MAYMOVE | MREMAP_DONTUNMAP, nullptr));
  REQUIRE(static_cast<void*>(Moved) != MAP_FAILED);
  CHECK(static_cast<void*>(Moved) != Ptr);
  CHECK(Moved[0] == 1);
  CHECK(IsMapped(Ptr));
  CHECK(munmap(Ptr, Size) == 0);
  CHECK(munmap(Moved, Size) == 0);
}
