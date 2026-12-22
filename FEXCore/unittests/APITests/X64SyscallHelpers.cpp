// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <FEXCore/Utils/X64SyscallHelpers.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <sys/epoll.h>
#include <sys/ipc.h>
#include <sys/sem.h>

using namespace FEXCore::Utils::X64Syscall;

TEST_CASE("MapPrctlSeccompMode rejects invalid modes instead of enabling strict mode", "[X64Syscall]") {
  CHECK(MapPrctlSeccompMode(1) == std::optional<uint32_t> {0}); // SECCOMP_MODE_STRICT -> SECCOMP_SET_MODE_STRICT
  CHECK(MapPrctlSeccompMode(2) == std::optional<uint32_t> {1}); // SECCOMP_MODE_FILTER -> SECCOMP_SET_MODE_FILTER

  // SECCOMP_MODE_DISABLED (0) and unknown values must not map to SECCOMP_SET_MODE_STRICT (0).
  CHECK(!MapPrctlSeccompMode(0).has_value());
  CHECK(!MapPrctlSeccompMode(3).has_value());
  CHECK(!MapPrctlSeccompMode(99).has_value());
  CHECK(!MapPrctlSeccompMode(std::numeric_limits<unsigned long>::max()).has_value());
}

TEST_CASE("ValidateClone3ArgsSize enforces Linux copy_clone_args_from_user bounds", "[X64Syscall]") {
  CHECK(ValidateClone3ArgsSize(0) == -EINVAL);
  CHECK(ValidateClone3ArgsSize(63) == -EINVAL);
  CHECK(ValidateClone3ArgsSize(64) == 0);
  CHECK(ValidateClone3ArgsSize(88) == 0);
  CHECK(ValidateClone3ArgsSize(4096) == 0);
  CHECK(ValidateClone3ArgsSize(4097) == -E2BIG);
  CHECK(ValidateClone3ArgsSize(std::numeric_limits<size_t>::max()) == -E2BIG);

  constexpr std::array<uint8_t, 8> AllZero {};
  constexpr std::array<uint8_t, 8> NonZero {0, 0, 0, 0, 1, 0, 0, 0};
  CHECK_FALSE(HasNonZeroTrailingBytes(AllZero.data(), AllZero.size()));
  CHECK(HasNonZeroTrailingBytes(NonZero.data(), NonZero.size()));
}

TEST_CASE("LDT entry bounds reject entry_number == MAX_LDT_ENTRIES", "[X64Syscall]") {
  constexpr size_t MaxEntries = 8192;
  constexpr size_t EntrySize = 8;

  CHECK(IsValidLdtEntryNumber(0, MaxEntries));
  CHECK(IsValidLdtEntryNumber(8191, MaxEntries));
  CHECK_FALSE(IsValidLdtEntryNumber(8192, MaxEntries));
  CHECK_FALSE(IsValidLdtEntryNumber(8193, MaxEntries));
  CHECK_FALSE(IsValidLdtEntryNumber(std::numeric_limits<uint32_t>::max(), MaxEntries));

  CHECK(ComputeLdtTableBytes(0, 0, EntrySize, MaxEntries) == 8);
  CHECK(ComputeLdtTableBytes(16, 4, EntrySize, MaxEntries) == 16 * EntrySize);
  CHECK(ComputeLdtTableBytes(0, 8191, EntrySize, MaxEntries) == 8192 * EntrySize);
  CHECK(ComputeLdtTableBytes(0, 8192, EntrySize, MaxEntries) == 0);
}

TEST_CASE("ShouldWaitVForkChild skips wait on failed CloneFork", "[X64Syscall]") {
  CHECK(ShouldWaitVForkChild(true, 1234));
  CHECK_FALSE(ShouldWaitVForkChild(true, -1));
  CHECK_FALSE(ShouldWaitVForkChild(true, 0));
  CHECK_FALSE(ShouldWaitVForkChild(false, 1234));
}

TEST_CASE("ValidateEpollWaitArgs prevents OOM and enforces Linux limits", "[X64Syscall]") {
  // Invalid maxevents
  CHECK(ValidateEpollWaitArgs(0x10000, 0).Errno == -EINVAL);
  CHECK(ValidateEpollWaitArgs(0x10000, -1).Errno == -EINVAL);
  CHECK(ValidateEpollWaitArgs(0x10000, std::numeric_limits<int32_t>::min()).Errno == -EINVAL);
  CHECK(ValidateEpollWaitArgs(0x10000, std::numeric_limits<int32_t>::max()).Errno == -EINVAL);

  constexpr int32_t EpMax = static_cast<int32_t>(std::numeric_limits<int32_t>::max() / sizeof(struct epoll_event));
  CHECK(ValidateEpollWaitArgs(0x10000, EpMax + 1).Errno == -EINVAL);

  // Large valid maxevents is capped for host staging allocation
  const auto LargeCheck = ValidateEpollWaitArgs(0x10000, EpMax);
  CHECK(LargeCheck.Errno == 0);
  CHECK(LargeCheck.EffectiveMaxEvents == MaxHostEpollStagingEvents);

  // Small maxevents passes through unchanged
  const auto SmallCheck = ValidateEpollWaitArgs(0x10000, 32);
  CHECK(SmallCheck.Errno == 0);
  CHECK(SmallCheck.EffectiveMaxEvents == 32);

  // Null pointer allowed here so invalid epfd returns -EBADF and 0-event waits return 0
  const auto NullCheck = ValidateEpollWaitArgs(0, 8);
  CHECK(NullCheck.Errno == 0);
  CHECK(NullCheck.EffectiveMaxEvents == 8);

  // Non-canonical / address-space wrap rejected with -EFAULT
  CHECK(ValidateEpollWaitArgs(X64TaskMax, 1).Errno == -EFAULT);
  CHECK(ValidateEpollWaitArgs(X64TaskMax - 8, 1).Errno == -EFAULT);
  CHECK(ValidateEpollWaitArgs(X64TaskMax - 12, 1).Errno == 0);
}

TEST_CASE("DecodeSemctlCmd strips IPC_64 and IPC_SET does not write back", "[X64Syscall]") {
  CHECK(DecodeSemctlCmd(IPC_STAT) == IPC_STAT);
  CHECK(DecodeSemctlCmd(IPC_STAT | IPC64Flag) == IPC_STAT);
  CHECK(DecodeSemctlCmd(IPC_SET | IPC64Flag) == IPC_SET);
  CHECK(DecodeSemctlCmd(SEM_STAT | IPC64Flag) == SEM_STAT);
  CHECK(DecodeSemctlCmd(SEM_STAT_ANY | IPC64Flag) == SEM_STAT_ANY);
  CHECK(DecodeSemctlCmd(IPC_INFO | IPC64Flag) == IPC_INFO);
  CHECK(DecodeSemctlCmd(SEM_INFO | IPC64Flag) == SEM_INFO);
  CHECK(DecodeSemctlCmd(GETVAL | IPC64Flag) == GETVAL);

  // IPC_SET is input-only; writing back breaks read-only guest buffers.
  CHECK_FALSE(SemctlWritesBackBuffer(IPC_SET));
  CHECK(SemctlWritesBackBuffer(IPC_STAT));
  CHECK(SemctlWritesBackBuffer(SEM_STAT));
  CHECK(SemctlWritesBackBuffer(SEM_STAT_ANY));
  CHECK(SemctlWritesBackBuffer(IPC_INFO));
  CHECK(SemctlWritesBackBuffer(SEM_INFO));
  CHECK_FALSE(SemctlWritesBackBuffer(IPC_RMID));

  CHECK(ShouldWriteBackResult(0));
  CHECK(ShouldWriteBackResult(42));
  CHECK_FALSE(ShouldWriteBackResult(static_cast<uint64_t>(-1)));
}
