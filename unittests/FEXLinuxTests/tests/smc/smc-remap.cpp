// mmap, munmap and mremap have to drop translated code whenever a page in their range could run before or after the call, just
// like mprotect (see smc-mprotect). Each case below fails if one of those is missed.

#include <catch2/catch_test_macros.hpp>

#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

constexpr size_t Page = 4096;
constexpr int RX = PROT_READ | PROT_EXEC;
constexpr int RW = PROT_READ | PROT_WRITE;
constexpr int Anon = MAP_PRIVATE | MAP_ANONYMOUS;

static sigjmp_buf JumpBuffer;

static void SegvHandler(int) {
  siglongjmp(JumpBuffer, 1);
}

// Returns what the code at Code returns, or -1 if running it faults.
static int Call(uint8_t* Code) {
  struct sigaction Act {};
  Act.sa_handler = SegvHandler;
  sigaction(SIGSEGV, &Act, nullptr);
  if (sigsetjmp(JumpBuffer, 1)) {
    return -1;
  }
  return reinterpret_cast<int (*)()>(Code)();
}

static uint8_t* Map(size_t Pages, int Prot = RW, void* Fixed = nullptr) {
  auto Code = static_cast<uint8_t*>(mmap(Fixed, Pages * Page, Prot, Anon | (Fixed ? MAP_FIXED : 0), -1, 0));
  REQUIRE(Code != MAP_FAILED);
  return Code;
}

// Maps a page with: mov eax, Value; ret
static uint8_t* MapCode(uint8_t Value, void* Fixed = nullptr) {
  auto Code = Map(1, RW, Fixed);
  const uint8_t Inst[] = {0xB8, Value, 0, 0, 0, 0xC3};
  memcpy(Code, Inst, sizeof(Inst));
  REQUIRE(mprotect(Code, Page, RX) == 0);
  return Code;
}

TEST_CASE("munmap: code faults, and new code at its address runs") {
  auto Code = MapCode(1);
  CHECK(Call(Code) == 1);
  munmap(Code, Page);
  CHECK(Call(Code) == -1);
  MapCode(2, Code);
  CHECK(Call(Code) == 2);
  munmap(Code, Page);
}

TEST_CASE("munmap: a range that starts and ends with data drops the code between") {
  auto Base = Map(3);
  auto Code = MapCode(1, Base + Page);
  CHECK(Call(Code) == 1);
  munmap(Base, 3 * Page);
  CHECK(Call(Code) == -1);
}

TEST_CASE("mmap: data over code faults") {
  auto Code = MapCode(1);
  CHECK(Call(Code) == 1);
  Map(1, RW, Code);
  CHECK(Call(Code) == -1);
  munmap(Code, Page);
}

TEST_CASE("mmap: executable memory over an entry that faulted runs") {
  auto Code = Map(1);
  CHECK(Call(Code) == -1);
  Map(1, RW | PROT_EXEC, Code);
  Code[0] = 0xB8;
  Code[1] = 3;
  Code[5] = 0xC3;
  CHECK(Call(Code) == 3);
  munmap(Code, Page);
}

TEST_CASE("mremap: moved code runs at its new address only") {
  auto Code = MapCode(1);
  auto Target = Map(1, PROT_NONE);
  CHECK(Call(Code) == 1);
  CHECK(Call(Target) == -1);
  REQUIRE(mremap(Code, Page, Page, MREMAP_MAYMOVE | MREMAP_FIXED, Target) == Target);
  CHECK(Call(Code) == -1);
  CHECK(Call(Target) == 1);
  munmap(Target, Page);
}

TEST_CASE("mremap: code moved over other code replaces it") {
  auto Code = MapCode(1);
  auto Target = MapCode(2);
  CHECK(Call(Code) == 1);
  CHECK(Call(Target) == 2);
  REQUIRE(mremap(Code, Page, Page, MREMAP_MAYMOVE | MREMAP_FIXED, Target) == Target);
  CHECK(Call(Target) == 1);
  munmap(Target, Page);
}

TEST_CASE("mremap: data moved over code faults") {
  auto Data = Map(1);
  auto Target = MapCode(2);
  CHECK(Call(Target) == 2);
  REQUIRE(mremap(Data, Page, Page, MREMAP_MAYMOVE | MREMAP_FIXED, Target) == Target);
  CHECK(Call(Target) == -1);
  munmap(Target, Page);
}

TEST_CASE("mremap: an entry that faulted runs once its mapping has grown over it") {
  const int FD = memfd_create("code", 0);
  REQUIRE(FD >= 0);
  const uint8_t Inst[] = {0xB8, 4, 0, 0, 0, 0xC3};
  REQUIRE(ftruncate(FD, 2 * Page) == 0);
  REQUIRE(pwrite(FD, Inst, sizeof(Inst), Page) == sizeof(Inst));

  auto Base = Map(2);
  REQUIRE(mmap(Base, Page, RX, MAP_SHARED | MAP_FIXED, FD, 0) == Base);
  munmap(Base + Page, Page);
  CHECK(Call(Base + Page) == -1);
  REQUIRE(mremap(Base, Page, 2 * Page, 0) == Base);
  CHECK(Call(Base + Page) == 4);
  // And no longer once it has shrunk again.
  REQUIRE(mremap(Base, 2 * Page, Page, 0) == Base);
  CHECK(Call(Base + Page) == -1);
  munmap(Base, Page);
  close(FD);
}
