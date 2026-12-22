// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/FDSelectCompat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

using namespace FEXCore::Utils::FDSelect;

namespace {
std::atomic<int> gSigUsr1Count {0};

void SigUsr1Handler(int) {
  gSigUsr1Count.fetch_add(1, std::memory_order_relaxed);
}
} // namespace

TEST_CASE("FDSelectCompat: Pack64BitSyscallOffset handles >4GiB and -1 on live preadv/pwritev/preadv2/pwritev2") {
  CHECK(Pack64BitSyscallOffset(0x00000040U, 0x00000001U) == ((1ULL << 32) | 0x40ULL));
  CHECK(Pack64BitSyscallOffset(0xFFFFFFFFU, 0xFFFFFFFFU) == ~0ULL);

  const int fd = ::memfd_create("fex_preadv_offset_test", MFD_CLOEXEC);
  REQUIRE(fd >= 0);

  // Write known bytes at offset 64 so truncation of (4GiB + 64) -> 64 is immediately distinguishable.
  const char LowData[16] = "LOW_OFFSET_DATA";
  REQUIRE(::pwrite(fd, LowData, sizeof(LowData), 64) == static_cast<ssize_t>(sizeof(LowData)));

  const uint32_t HighPosLow = 64U;
  const uint32_t HighPosHigh = 1U; // 4 GiB + 64
  const unsigned long HighOffset = Pack64BitSyscallOffset(HighPosLow, HighPosHigh);

  const char HighData[16] = "HIGH_4GIG_DATA!";
  struct iovec WriteIov {const_cast<char*>(HighData), sizeof(HighData)};
  REQUIRE(::syscall(SYS_pwritev, fd, &WriteIov, 1, HighOffset, 0UL) == static_cast<long>(sizeof(HighData)));

  // Verify offset 64 was NOT overwritten and (4 GiB + 64) reads back HighData via SYS_preadv.
  char LowRead[16] {};
  REQUIRE(::pread(fd, LowRead, sizeof(LowRead), 64) == static_cast<ssize_t>(sizeof(LowRead)));
  CHECK(std::memcmp(LowRead, LowData, sizeof(LowData)) == 0);

  char HighRead[16] {};
  struct iovec ReadIov {HighRead, sizeof(HighRead)};
  REQUIRE(::syscall(SYS_preadv, fd, &ReadIov, 1, HighOffset, 0UL) == static_cast<long>(sizeof(HighRead)));
  CHECK(std::memcmp(HighRead, HighData, sizeof(HighData)) == 0);

  // Verify SYS_pwritev2 and SYS_preadv2 at 4 GiB + 128.
  const unsigned long HighOffset2 = Pack64BitSyscallOffset(128U, 1U);
  const char HighData2[16] = "PWRITEV2_4GIG!!";
  struct iovec WriteIov2 {const_cast<char*>(HighData2), sizeof(HighData2)};
  REQUIRE(::syscall(SYS_pwritev2, fd, &WriteIov2, 1, HighOffset2, 0UL, 0) == static_cast<long>(sizeof(HighData2)));

  char HighRead2[16] {};
  struct iovec ReadIov2 {HighRead2, sizeof(HighRead2)};
  REQUIRE(::syscall(SYS_preadv2, fd, &ReadIov2, 1, HighOffset2, 0UL, 0) == static_cast<long>(sizeof(HighRead2)));
  CHECK(std::memcmp(HighRead2, HighData2, sizeof(HighData2)) == 0);

  // Verify offset == -1 (0xFFFFFFFF, 0xFFFFFFFF) uses and advances the current file offset on preadv2/pwritev2.
  const unsigned long NegOneOffset = Pack64BitSyscallOffset(0xFFFFFFFFU, 0xFFFFFFFFU);
  REQUIRE(::lseek(fd, 0, SEEK_SET) == 0);
  const char CurWrite[12] = "HELLO_WORLD";
  struct iovec CurWriteIov {const_cast<char*>(CurWrite), sizeof(CurWrite)};
  REQUIRE(::syscall(SYS_pwritev2, fd, &CurWriteIov, 1, NegOneOffset, 0UL, 0) == static_cast<long>(sizeof(CurWrite)));
  CHECK(::lseek(fd, 0, SEEK_CUR) == static_cast<off_t>(sizeof(CurWrite)));

  REQUIRE(::lseek(fd, 6, SEEK_SET) == 6);
  char CurRead[6] {};
  struct iovec CurReadIov {CurRead, sizeof(CurRead)};
  REQUIRE(::syscall(SYS_preadv2, fd, &CurReadIov, 1, NegOneOffset, 0UL, 0) == static_cast<long>(sizeof(CurRead)));
  CHECK(std::memcmp(CurRead, "WORLD", sizeof(CurRead)) == 0);
  CHECK(::lseek(fd, 0, SEEK_CUR) == 12);

  ::close(fd);
}

TEST_CASE("FDSelectCompat: fd_set size calculations and 32<->64 bitset conversion preserve trailing bits") {
  CHECK(ComputeFDSet32Words(-1) == 0);
  CHECK(ComputeFDSet32Words(0) == 0);
  CHECK(ComputeFDSet32Words(1) == 1);
  CHECK(ComputeFDSet32Words(32) == 1);
  CHECK(ComputeFDSet32Words(33) == 2);
  CHECK(ComputeFDSet32Words(1024) == 32);
  CHECK(ComputeFDSet32Words(1101) == 35);

  CHECK(ComputeFDSet64Bytes(-1) == 0);
  CHECK(ComputeFDSet64Bytes(0) == 0);
  CHECK(ComputeFDSet64Bytes(1) == 8);
  CHECK(ComputeFDSet64Bytes(64) == 8);
  CHECK(ComputeFDSet64Bytes(65) == 16);
  CHECK(ComputeFDSet64Bytes(1024) == 128);
  CHECK(ComputeFDSet64Bytes(1101) == 144);

  // Convert 37 bits (1 full 32-bit word + 5 bits in word 1) with high sentinel bits set in guest word 1.
  std::array<uint32_t, 2> Guest {0x80000005U, 0xFFFF0015U};
  HostFDSetBuffer Host {};
  ConvertGuest32FDSetToHost(37, Guest.data(), Host);
  REQUIRE(Host.WordCount == 1);
  REQUIRE(Host.DataPtr != nullptr);
  // Bits >= 37 must be masked off in host word.
  CHECK(Host.DataPtr[0] == ((uint64_t {0x15U} << 32) | 0x80000005U));

  // Clear bits 0 and 36 in host, write back to guest: sentinel bits [31:5] in Guest[1] must stay intact.
  Host.DataPtr[0] &= ~((uint64_t {1} << 0) | (uint64_t {1} << 36));
  ConvertHostFDSetToGuest32(37, Host, Guest.data());
  CHECK(Guest[0] == 0x80000004U);
  CHECK(Guest[1] == 0xFFFF0005U);
}

TEST_CASE("FDSelectCompat: nfds = INT_MAX clamps to the descriptor table with trailing PROT_NONE guard page") {
  const long PageSize = ::sysconf(_SC_PAGESIZE);
  REQUIRE(PageSize > 0);
  const size_t GuardedLen = static_cast<size_t>(PageSize) * 2;
  void* Mapping = ::mmap(nullptr, GuardedLen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Mapping != MAP_FAILED);
  auto* Base = static_cast<uint8_t*>(Mapping);
  REQUIRE(::mprotect(Base + PageSize, static_cast<size_t>(PageSize), PROT_NONE) == 0);

  int p[2] {-1, -1};
  REQUIRE(::pipe2(p, O_CLOEXEC) == 0);
  REQUIRE(::write(p[1], "Z", 1) == 1);

  // Closing the high fd in another test does not shrink the kernel's table.
  // Check the clamp independently and end both bitmaps exactly at the guard.
  std::ifstream Status {"/proc/self/status"};
  std::string Key;
  while (Status >> Key && Key != "FDSize:") {
    Status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  int FDSize {};
  REQUIRE(static_cast<bool>(Status >> FDSize));
  REQUIRE(FDSize > p[0]);
  REQUIRE(FDSize % 64 == 0);
  const size_t FDSetBytes = static_cast<size_t>(FDSize) / 8;
  REQUIRE(FDSetBytes <= static_cast<size_t>(PageSize));

  const int ClampedNFDs = ClampSelectNFDs(std::numeric_limits<int>::max());
  REQUIRE(ClampedNFDs == FDSize);
  REQUIRE(ComputeFDSet32Words(ClampedNFDs) * sizeof(uint32_t) == FDSetBytes);
  auto* GuardedGuestRead = reinterpret_cast<uint32_t*>(Base + PageSize - FDSetBytes);
  std::memset(GuardedGuestRead, 0, FDSetBytes);
  GuardedGuestRead[p[0] / 32] = uint32_t {1} << (p[0] & 31);

  HostFDSetBuffer HostRead {};
  ConvertGuest32FDSetToHost(ClampedNFDs, GuardedGuestRead, HostRead);
  CHECK(HostRead.DataPtr == (FDSetBytes <= sizeof(HostRead.StackStorage) ? HostRead.StackStorage.data() : HostRead.HeapStorage.data()));

  struct timespec TS {0, 0};
  const int64_t Res32 = InvokeHostPSelect6(SYS_pselect6, ClampedNFDs, &HostRead, nullptr, nullptr, &TS, nullptr, 0);
  REQUIRE(Res32 == 1);

  ConvertHostFDSetToGuest32(ClampedNFDs, HostRead, GuardedGuestRead);
  CHECK((GuardedGuestRead[p[0] / 32] & (uint32_t {1} << (p[0] & 31))) != 0);

  // Use the same boundary for the native 64-bit syscall.
  auto* Guarded64Read = reinterpret_cast<uint64_t*>(Base + PageSize - FDSetBytes);
  std::memset(Guarded64Read, 0, FDSetBytes);
  Guarded64Read[p[0] / 64] = uint64_t {1} << (p[0] & 63);
  struct timespec TS64 {0, 0};
  const long Res64 = ::syscall(SYS_pselect6, std::numeric_limits<int>::max(), Guarded64Read, nullptr, nullptr, &TS64, nullptr);
  REQUIRE(Res64 == 1);
  CHECK((Guarded64Read[p[0] / 64] & (uint64_t {1} << (p[0] & 63))) != 0);

  ::close(p[0]);
  ::close(p[1]);
  REQUIRE(::munmap(Mapping, GuardedLen) == 0);
}

TEST_CASE("FDSelectCompat: pselect6 supports nfds > FD_SETSIZE (1024) via heap-spilled HostFDSetBuffer") {
  struct rlimit rl {};
  REQUIRE(::getrlimit(RLIMIT_NOFILE, &rl) == 0);
  const rlim_t TargetFD = 1100;
  if (rl.rlim_cur <= TargetFD) {
    REQUIRE(rl.rlim_max > TargetFD);
    struct rlimit raised = rl;
    raised.rlim_cur = std::min<rlim_t>(rl.rlim_max, 2048);
    REQUIRE(::setrlimit(RLIMIT_NOFILE, &raised) == 0);
  }

  int p[2] {-1, -1};
  REQUIRE(::pipe2(p, O_CLOEXEC) == 0);
  const int HighFD = ::dup2(p[0], static_cast<int>(TargetFD));
  REQUIRE(HighFD == static_cast<int>(TargetFD));
  REQUIRE(::write(p[1], "X", 1) == 1);

  const int NFDs = HighFD + 1;
  // ClampSelectNFDs must preserve nfds when HighFD (1100) is genuinely open.
  REQUIRE(ClampSelectNFDs(NFDs) == NFDs);
  const int ClampedMaxWithHighFD = ClampSelectNFDs(std::numeric_limits<int>::max());
  CHECK(ClampedMaxWithHighFD >= NFDs);
  CHECK(ClampedMaxWithHighFD <= 2048);

  const size_t GuestWords = ComputeFDSet32Words(NFDs);
  std::array<uint32_t, 40> GuestRead {};
  REQUIRE(GuestWords <= GuestRead.size());
  // Set HighFD bit plus an out-of-range sentinel bit (>= NFDs) in the last word.
  GuestRead[HighFD / 32] = (uint32_t {1} << (HighFD & 31)) | (uint32_t {1} << ((HighFD + 1) & 31));

  HostFDSetBuffer HostRead {};
  ConvertGuest32FDSetToHost(NFDs, GuestRead.data(), HostRead);
  CHECK(HostRead.WordCount > HostFDSetBuffer::StackWords);
  CHECK(HostRead.DataPtr == HostRead.HeapStorage.data());

  struct timespec TS {0, 0};
  const int64_t Res = InvokeHostPSelect6(SYS_pselect6, NFDs, &HostRead, nullptr, nullptr, &TS, nullptr, 0);
  REQUIRE(Res == 1);

  ConvertHostFDSetToGuest32(NFDs, HostRead, GuestRead.data());
  CHECK((GuestRead[HighFD / 32] & (uint32_t {1} << (HighFD & 31))) != 0);
  // Sentinel bit at HighFD + 1 (>= NFDs) must be preserved.
  CHECK((GuestRead[HighFD / 32] & (uint32_t {1} << ((HighFD + 1) & 31))) != 0);

  ::close(HighFD);
  ::close(p[0]);
  ::close(p[1]);

  // After closing HighFD, FDSize still covers HighFD so Linux core_sys_select returns -EBADF
  // when HighFD's bit is set with nfds > 1024 instead of ignoring the bit and blocking.
  const int ClampedAfterClose = ClampSelectNFDs(NFDs);
  CHECK(ClampedAfterClose == NFDs);
  std::array<uint32_t, 40> ClosedGuestRead {};
  ClosedGuestRead[HighFD / 32] = uint32_t {1} << (HighFD & 31);
  HostFDSetBuffer ClosedHostRead {};
  ConvertGuest32FDSetToHost(ClampedAfterClose, ClosedGuestRead.data(), ClosedHostRead);
  struct timespec ShortTS {0, 1'000'000};
  CHECK(InvokeHostPSelect6(SYS_pselect6, ClampedAfterClose, &ClosedHostRead, nullptr, nullptr, &ShortTS, nullptr, 0) == -EBADF);
}

TEST_CASE("FDSelectCompat: pselect6 with nullptr sigmask preserves blocked signals and validates arguments") {
  CHECK(InvokeHostPSelect6(SYS_pselect6, -1, nullptr, nullptr, nullptr, nullptr, nullptr, 0) == -EINVAL);

  uint64_t DummyMask = 0;
  CHECK(InvokeHostPSelect6(SYS_pselect6, 0, nullptr, nullptr, nullptr, nullptr, &DummyMask, 4) == -EINVAL);
  CHECK(InvokeHostPSelect6(SYS_pselect6, 0, nullptr, nullptr, nullptr, nullptr, &DummyMask, 16) == -EINVAL);

  // Install SIGUSR1 handler and block SIGUSR1, then raise it so it is pending while blocked.
  gSigUsr1Count.store(0, std::memory_order_relaxed);
  struct sigaction OldAct {};
  struct sigaction NewAct {};
  NewAct.sa_handler = SigUsr1Handler;
  sigemptyset(&NewAct.sa_mask);
  NewAct.sa_flags = 0;
  REQUIRE(::sigaction(SIGUSR1, &NewAct, &OldAct) == 0);

  sigset_t OldMask {};
  sigset_t BlockMask {};
  sigemptyset(&BlockMask);
  sigaddset(&BlockMask, SIGUSR1);
  REQUIRE(::sigprocmask(SIG_BLOCK, &BlockMask, &OldMask) == 0);
  REQUIRE(::raise(SIGUSR1) == 0);

  // With Sigmask == nullptr, pselect6 MUST keep SIGUSR1 blocked (no delivery, returns 0 on timeout).
  struct timespec ShortTS {0, 1'000'000}; // 1 ms
  const int64_t ResNoMask = InvokeHostPSelect6(SYS_pselect6, 0, nullptr, nullptr, nullptr, &ShortTS, nullptr, 0);
  CHECK(ResNoMask == 0);
  CHECK(gSigUsr1Count.load(std::memory_order_relaxed) == 0);

  // With an explicit empty Sigmask (unblocking SIGUSR1), pending SIGUSR1 IS delivered and pselect6 returns -EINTR.
  uint64_t EmptyMask = 0;
  struct timespec ShortTS2 {0, 50'000'000}; // 50 ms
  const int64_t ResEmptyMask = InvokeHostPSelect6(SYS_pselect6, 0, nullptr, nullptr, nullptr, &ShortTS2, &EmptyMask, sizeof(EmptyMask));
  CHECK(ResEmptyMask == -EINTR);
  CHECK(gSigUsr1Count.load(std::memory_order_relaxed) == 1);

  // Restore signal mask and handler.
  REQUIRE(::sigprocmask(SIG_SETMASK, &OldMask, nullptr) == 0);
  REQUIRE(::sigaction(SIGUSR1, &OldAct, nullptr) == 0);
}

TEST_CASE("FDSelectCompat: TimevalToTimespec normalizes large tv_usec and rejects negative values") {
  struct timespec TS {};

  struct timeval NegSec {-1, 0};
  CHECK_FALSE(TimevalToTimespec(NegSec, TS));

  struct timeval NegUsec {0, -1};
  CHECK_FALSE(TimevalToTimespec(NegUsec, TS));

  struct timeval LargeUsec {2, 2'500'123};
  REQUIRE(TimevalToTimespec(LargeUsec, TS));
  CHECK(TS.tv_sec == 4);
  CHECK(TS.tv_nsec == 500'123'000);

  struct timeval OverflowTV {std::numeric_limits<decltype(TS.tv_sec)>::max(), 5'000'000};
  REQUIRE(TimevalToTimespec(OverflowTV, TS));
  CHECK(TS.tv_sec == std::numeric_limits<decltype(TS.tv_sec)>::max());
  CHECK(TS.tv_nsec == 999'999'999);
}
