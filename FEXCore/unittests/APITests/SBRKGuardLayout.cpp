// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SBRKGuardLayout.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <cerrno>
#include <cstdint>
#include <limits>
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
using FEXCore::Utils::ComputeSBRKGuardLayout;
using FEXCore::Utils::FEX_PAGE_SIZE;
using FEXCore::Utils::ResolveSBRKHostPageSize;

// Simulates the binary-halving sbrk drain loop up to GuardAddress and returns
// the final brk pointer and number of sbrk calls performed.
std::pair<uintptr_t, size_t> SimulateSBRKDrain(uintptr_t StartingSBRK, uintptr_t GuardAddress, intptr_t InitialStep) {
  uintptr_t Current = StartingSBRK;
  size_t Steps = 0;
  for (intptr_t Inc = InitialStep; Inc != 0; Inc >>= 1) {
    while (true) {
      ++Steps;
      if (Current <= GuardAddress && static_cast<uintptr_t>(Inc) <= GuardAddress - Current) {
        Current += static_cast<uintptr_t>(Inc);
      } else {
        break;
      }
    }
  }
  return {Current, Steps};
}
} // namespace

TEST_CASE("SBRKGuardLayout: ResolveSBRKHostPageSize normalizes valid and invalid values", "[SBRKGuard]") {
  CHECK(ResolveSBRKHostPageSize(4096) == 4096);
  CHECK(ResolveSBRKHostPageSize(16384) == 16384);
  CHECK(ResolveSBRKHostPageSize(65536) == 65536);

  // Invalid or non-power-of-two values fall back cleanly to FEX_PAGE_SIZE.
  CHECK(ResolveSBRKHostPageSize(-1) == FEX_PAGE_SIZE);
  CHECK(ResolveSBRKHostPageSize(0) == FEX_PAGE_SIZE);
  CHECK(ResolveSBRKHostPageSize(1024) == FEX_PAGE_SIZE);
  CHECK(ResolveSBRKHostPageSize(12288) == FEX_PAGE_SIZE);
}

TEST_CASE("SBRKGuardLayout: aligns guard to 4K, 16K, and 64K host pages and drains completely", "[SBRKGuard]") {
  constexpr size_t PageSizes[] = {4096, 16384, 65536};
  constexpr uintptr_t Base = 0x0000'5555'0000'0000ULL;

  for (size_t HostPageSize : PageSizes) {
    const uintptr_t Offsets[] = {0, 1, 17, 1024, 4095, 4096, 4097, HostPageSize / 2, HostPageSize - 1};
    for (uintptr_t Off : Offsets) {
      const uintptr_t Start = Base + Off;
      const auto Layout = ComputeSBRKGuardLayout(Start, HostPageSize);
      REQUIRE(Layout.Valid);
      CHECK(Layout.GuardSize == HostPageSize);
      CHECK((Layout.GuardAddress % HostPageSize) == 0);
      CHECK(Layout.GuardAddress >= Start);
      CHECK(Layout.GuardAddress - Start < HostPageSize);

      const auto [DrainedBRK, Calls] = SimulateSBRKDrain(Start, Layout.GuardAddress, Layout.InitialDrainStep);
      CHECK(DrainedBRK == Layout.GuardAddress);
      // At most 2 calls per bit (1 successful + 1 failing) across log2(HostPageSize) steps.
      CHECK(Calls <= 32);
    }
  }

  // Overflow near UINTPTR_MAX is rejected instead of wrapping GuardAddress to 0.
  constexpr uintptr_t MaxPtr = std::numeric_limits<uintptr_t>::max();
  CHECK_FALSE(ComputeSBRKGuardLayout(MaxPtr - 0x100, 16384).Valid);
  CHECK_FALSE(ComputeSBRKGuardLayout(MaxPtr - 4094, 4096).Valid);
  CHECK(ComputeSBRKGuardLayout(MaxPtr - 4095, 4096).Valid);
  CHECK(ComputeSBRKGuardLayout(MaxPtr - 4095, 4096).GuardAddress == (MaxPtr - 4095));
  CHECK(ComputeSBRKGuardLayout(MaxPtr - 16383, 16384).Valid);
  CHECK(ComputeSBRKGuardLayout(MaxPtr - 16383, 16384).GuardAddress == (MaxPtr - 16383));
}

TEST_CASE("SBRKGuardLayout: Negative control shows legacy 4K alignment fails on 16K/64K hosts", "[SBRKGuard]") {
  constexpr uintptr_t Base = 0x0000'AAAA'0000'0000ULL;

  // On a 16 KiB host, 4 KiB-aligned offsets +0x1000, +0x2000, +0x3000 are NOT 16 KiB aligned.
  for (uintptr_t Off : {0x0100ULL, 0x1000ULL, 0x2000ULL, 0x3000ULL}) {
    const uintptr_t Start = Base + Off;
    const uintptr_t LegacyAligned = FEXCore::AlignUp(Start, FEX_PAGE_SIZE);
    CHECK((LegacyAligned % 16384) != 0); // Legacy bug: MAP_FIXED_NOREPLACE returns EINVAL on 16 KiB hosts!

    const auto Fixed = ComputeSBRKGuardLayout(Start, 16384);
    REQUIRE(Fixed.Valid);
    CHECK((Fixed.GuardAddress % 16384) == 0);
    CHECK(Fixed.GuardAddress == Base + 0x4000);
  }

  // Same for 64 KiB hosts.
  const uintptr_t Start64K = Base + 0x4000;
  CHECK((FEXCore::AlignUp(Start64K, FEX_PAGE_SIZE) % 65536) != 0);
  const auto Fixed64K = ComputeSBRKGuardLayout(Start64K, 65536);
  REQUIRE(Fixed64K.Valid);
  CHECK(Fixed64K.GuardAddress == Base + 0x10000);
}

#ifndef _WIN32
TEST_CASE("SBRKGuardLayout: Live Linux mmap EINVAL negative control and forked sbrk disable/reenable", "[SBRKGuard]") {
  const size_t HostPageSize = ResolveSBRKHostPageSize(::sysconf(_SC_PAGESIZE));

  // Real kernel negative control: MAP_FIXED_NOREPLACE rejects non-host-page-aligned addresses with EINVAL.
  void* Probe = ::mmap(nullptr, HostPageSize * 2, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Probe != MAP_FAILED);
  void* UnalignedTarget = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Probe) + 0x100);
  ::munmap(Probe, HostPageSize * 2);

  errno = 0;
  void* BadMap = ::mmap(UnalignedTarget, HostPageSize, PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE, -1, 0);
  CHECK(BadMap == MAP_FAILED);
  CHECK(errno == EINVAL);

  // Real kernel positive control in an isolated child process: misalign sbrk(0), guard with host page,
  // drain remainder, confirm sbrk(1) fails with ENOMEM, then unmap guard and confirm sbrk succeeds again.
  const pid_t Pid = ::fork();
  REQUIRE(Pid >= 0);
  if (Pid == 0) {
    void* INVALID_PTR = reinterpret_cast<void*>(~0ULL);
    // Deliberately nudge brk to a non-page-aligned offset first.
    if (::sbrk(123) == INVALID_PTR) {
      ::_exit(10);
    }
    void* StartingSBRK = ::sbrk(0);
    const auto Layout = ComputeSBRKGuardLayout(reinterpret_cast<uintptr_t>(StartingSBRK), HostPageSize);
    if (!Layout.Valid) {
      ::_exit(11);
    }
    void* Guard = ::mmap(reinterpret_cast<void*>(Layout.GuardAddress), Layout.GuardSize, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE, -1, 0);
    if (Guard == MAP_FAILED) {
      ::_exit(12);
    }
    for (intptr_t Inc = Layout.InitialDrainStep; Inc != 0; Inc >>= 1) {
      while (::sbrk(Inc) != INVALID_PTR)
        ;
    }
    if (::sbrk(1) != INVALID_PTR) {
      ::_exit(13);
    }
    if (::munmap(Guard, Layout.GuardSize) != 0) {
      ::_exit(14);
    }
    if (::sbrk(16) == INVALID_PTR) {
      ::_exit(15);
    }
    ::_exit(0);
  }

  int Status = 0;
  REQUIRE(::waitpid(Pid, &Status, 0) == Pid);
  REQUIRE(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 0);
}
#endif
