// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

namespace {
// glibc may implement select via pselect6 and copy the timeout back in userspace.
// Exercise the guest select syscall itself, including a read-only timeout.
#if defined(__i386__)
constexpr long SelectSyscall = SYS__newselect;
#else
constexpr long SelectSyscall = SYS_select;
#endif

uint32_t RunCodePageFn(uint8_t* Page, uint32_t Imm) {
  // mov eax, imm32; ret
  Page[0] = 0xB8;
  std::memcpy(Page + 1, &Imm, sizeof(Imm));
  Page[5] = 0xC3;
  auto Fn = reinterpret_cast<uint32_t (*)()>(Page);
  return Fn();
}
} // namespace

TEST_CASE("select and pselect6 write back fd_set and timeout on an SMC-tracked code page") {
  const long PageSize = ::sysconf(_SC_PAGESIZE);
  REQUIRE(PageSize >= 4096);

  auto* Page = static_cast<uint8_t*>(::mmap(nullptr, static_cast<size_t>(PageSize), PROT_READ | PROT_WRITE | PROT_EXEC,
                                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Page != MAP_FAILED);

  int PipeFDs[2] {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_CLOEXEC) == 0);
  REQUIRE(::write(PipeFDs[1], "S", 1) == 1);

#if defined(__i386__)
  // On 32-bit, FEX translates and writes back both fd_set and timeout via CopyToUser.
  auto* ReadSet = reinterpret_cast<fd_set*>(Page + 256);
#else
  // On 64-bit, the host kernel writes fd_set directly while FEX writes back select timeout via CopyToUser.
  fd_set StackReadSet {};
  auto* ReadSet = &StackReadSet;
#endif
  auto* TV = reinterpret_cast<struct timeval*>(Page + 512);
  auto* TS = reinterpret_cast<struct timespec*>(Page + 768);

  FD_ZERO(ReadSet);
  FD_SET(PipeFDs[0], ReadSet);
  TV->tv_sec = 1;
  TV->tv_usec = 0;

  // Execute code on the RWX page so MTRACK write-protects the page immediately before select.
  REQUIRE(RunCodePageFn(Page, 0x11223344U) == 0x11223344U);
  auto Fn = reinterpret_cast<uint32_t (*)()>(Page);
  REQUIRE(Fn() == 0x11223344U);

  const long SelectRes = ::syscall(SelectSyscall, PipeFDs[0] + 1, ReadSet, nullptr, nullptr, TV);
  REQUIRE(SelectRes == 1);
  CHECK(FD_ISSET(PipeFDs[0], ReadSet));

#if defined(__i386__)
  // Patch and re-execute the code to verify SMC invalidation and re-arm MTRACK protection before pselect6.
  FD_ZERO(ReadSet);
  FD_SET(PipeFDs[0], ReadSet);
  TS->tv_sec = 1;
  TS->tv_nsec = 0;
  REQUIRE(RunCodePageFn(Page, 0x55667788U) == 0x55667788U);
  REQUIRE(Fn() == 0x55667788U);

  const long PSelectRes = ::syscall(SYS_pselect6, PipeFDs[0] + 1, ReadSet, nullptr, nullptr, TS, nullptr);
  REQUIRE(PSelectRes == 1);
  CHECK(FD_ISSET(PipeFDs[0], ReadSet));
#else
  (void)TS;
#endif

  ::close(PipeFDs[0]);
  ::close(PipeFDs[1]);
  REQUIRE(::munmap(Page, static_cast<size_t>(PageSize)) == 0);
}

TEST_CASE("select and pselect6 ignore read-only timeout and return EFAULT on invalid fd_set") {
  const long PageSize = ::sysconf(_SC_PAGESIZE);
  REQUIRE(PageSize >= 4096);

  auto* ROPage = static_cast<uint8_t*>(::mmap(nullptr, static_cast<size_t>(PageSize), PROT_READ | PROT_WRITE,
                                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(ROPage != MAP_FAILED);

  void* NonePage = ::mmap(nullptr, static_cast<size_t>(PageSize), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(NonePage != MAP_FAILED);

  int PipeFDs[2] {-1, -1};
  REQUIRE(::pipe2(PipeFDs, O_CLOEXEC) == 0);
  REQUIRE(::write(PipeFDs[1], "R", 1) == 1);

  auto* ROTV = reinterpret_cast<struct timeval*>(ROPage);
  ROTV->tv_sec = 1;
  ROTV->tv_usec = 500000;

  auto* ROTS = reinterpret_cast<struct timespec*>(ROPage + 64);
  ROTS->tv_sec = 1;
  ROTS->tv_nsec = 500000000;

  auto* ROFDSet = reinterpret_cast<fd_set*>(ROPage + 256);
  FD_ZERO(ROFDSet);
  FD_SET(PipeFDs[0], ROFDSet);

  REQUIRE(::mprotect(ROPage, static_cast<size_t>(PageSize), PROT_READ) == 0);

  fd_set ReadSet {};
  FD_ZERO(&ReadSet);
  FD_SET(PipeFDs[0], &ReadSet);
  const long SelectRes = ::syscall(SelectSyscall, PipeFDs[0] + 1, &ReadSet, nullptr, nullptr, ROTV);
  REQUIRE(SelectRes == 1);
  CHECK(FD_ISSET(PipeFDs[0], &ReadSet));
  CHECK(ROTV->tv_sec == 1);
  CHECK(ROTV->tv_usec == 500000);

  FD_ZERO(&ReadSet);
  FD_SET(PipeFDs[0], &ReadSet);
  const long PSelectRes = ::syscall(SYS_pselect6, PipeFDs[0] + 1, &ReadSet, nullptr, nullptr, ROTS, nullptr);
  REQUIRE(PSelectRes == 1);
  CHECK(FD_ISSET(PipeFDs[0], &ReadSet));
  CHECK(ROTS->tv_sec == 1);
  CHECK(ROTS->tv_nsec == 500000000);

  // Read-only fd_set must return -1/EFAULT without crashing FEX.
  errno = 0;
  struct timeval ZeroTV {0, 0};
  CHECK(::syscall(SelectSyscall, PipeFDs[0] + 1, ROFDSet, nullptr, nullptr, &ZeroTV) == -1);
  CHECK(errno == EFAULT);

  // PROT_NONE fd_set must return -1/EFAULT without crashing FEX.
  errno = 0;
  struct timeval ZeroTV2 {0, 0};
  CHECK(::syscall(SelectSyscall, PipeFDs[0] + 1, reinterpret_cast<fd_set*>(NonePage), nullptr, nullptr, &ZeroTV2) == -1);
  CHECK(errno == EFAULT);

  ::close(PipeFDs[0]);
  ::close(PipeFDs[1]);
  REQUIRE(::munmap(ROPage, static_cast<size_t>(PageSize)) == 0);
  REQUIRE(::munmap(NonePage, static_cast<size_t>(PageSize)) == 0);
}
