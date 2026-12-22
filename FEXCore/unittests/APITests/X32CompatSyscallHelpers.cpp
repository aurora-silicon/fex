// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <FEXCore/Utils/X32CompatSyscallHelpers.h>

#include <cerrno>
#include <cstdint>
#include <limits>
#include <sys/epoll.h>
#include <sys/ipc.h>
#include <sys/sem.h>

using namespace FEXCore::Utils::X32Compat;

TEST_CASE("X32Compat: direct SYS_semctl decodes IPC_64 and strips only IPC_64", "[X32Compat]") {
  // Direct SYS_semctl (#394) always uses IPC_64 layout even when IPC_64 bit is unset.
  const auto StatNoFlag = DecodeSemctlCmd(IPC_STAT, true);
  CHECK(StatNoFlag.BaseCmd == IPC_STAT);
  CHECK(StatNoFlag.UseIPC64);

  const auto StatWithFlag = DecodeSemctlCmd(IPC_STAT | IPC64Flag, true);
  CHECK(StatWithFlag.BaseCmd == IPC_STAT);
  CHECK(StatWithFlag.UseIPC64);

  const auto SetWithFlag = DecodeSemctlCmd(IPC_SET | IPC64Flag, true);
  CHECK(SetWithFlag.BaseCmd == IPC_SET);
  CHECK(SetWithFlag.UseIPC64);

  const auto InfoWithFlag = DecodeSemctlCmd(SEM_INFO | IPC64Flag, true);
  CHECK(InfoWithFlag.BaseCmd == SEM_INFO);
  CHECK(InfoWithFlag.UseIPC64);

  // Unexpected high bits (e.g. 0x200) must not be silently masked away.
  const auto BogusHigh = DecodeSemctlCmd(IPC_STAT | 0x200, true);
  CHECK(BogusHigh.BaseCmd != IPC_STAT);
}

TEST_CASE("X32Compat: SYS_ipc(OP_SEMCTL) distinguishes legacy vs IPC_64 and writeback", "[X32Compat]") {
  const auto OldStat = DecodeSemctlCmd(IPC_STAT, false);
  CHECK(OldStat.BaseCmd == IPC_STAT);
  CHECK(!OldStat.UseIPC64);

  const auto NewStat = DecodeSemctlCmd(IPC_STAT | IPC64Flag, false);
  CHECK(NewStat.BaseCmd == IPC_STAT);
  CHECK(NewStat.UseIPC64);

  CHECK(SemctlUsesArg(IPC_SET));
  CHECK(SemctlUsesArg(IPC_STAT));
  CHECK(SemctlUsesArg(SETVAL));
  CHECK(SemctlUsesArg(GETALL));
  CHECK(SemctlUsesArg(SETALL));
  CHECK(!SemctlUsesArg(IPC_RMID));
  CHECK(!SemctlUsesArg(GETPID));
  CHECK(!SemctlUsesArg(GETVAL));

  // IPC_SET is input-only; it must never write back to a read-only guest buffer.
  CHECK(!SemctlWritesBackBuffer(IPC_SET));
  CHECK(SemctlWritesBackBuffer(IPC_STAT));
  CHECK(SemctlWritesBackBuffer(SEM_STAT));
  CHECK(SemctlWritesBackBuffer(SEM_STAT_ANY));
  CHECK(SemctlWritesBackBuffer(IPC_INFO));
  CHECK(SemctlWritesBackBuffer(SEM_INFO));
}

TEST_CASE("X32Compat: SysV msgsnd/msgrcv reject negative msgsz and bound staging", "[X32Compat]") {
  // Negative guest ssize_t (-1 = 0xFFFFFFFF) must return -EINVAL rather than allocating 4 GiB.
  const auto NegSend = ValidateIpcMsgSize(0xFFFFFFFFU, true, 8192);
  CHECK(NegSend.Errno == -EINVAL);
  CHECK(NegSend.StagingBytes == 0);

  const auto NegRecv = ValidateIpcMsgSize(0x80000000U, false, 8192);
  CHECK(NegRecv.Errno == -EINVAL);
  CHECK(NegRecv.StagingBytes == 0);

  // Zero-byte messages are valid (only 4-byte mtype is transferred).
  const auto ZeroSend = ValidateIpcMsgSize(0, true, 8192);
  CHECK(ZeroSend.Errno == 0);
  CHECK(ZeroSend.StagingBytes == 0);

  // Send above kernel msgmax fails cleanly with -EINVAL.
  const auto TooBigSend = ValidateIpcMsgSize(16384, true, 8192);
  CHECK(TooBigSend.Errno == -EINVAL);
  CHECK(TooBigSend.StagingBytes == 0);

  // Send above MaxHostIpcMsgStagingBytes when kernel msgmax is larger must fail
  // with -ENOMEM rather than silently truncating StagingBytes < Requested.
  const size_t LargeKernelMsgMax = MaxHostIpcMsgStagingBytes * 2;
  const uint32_t AboveStagingCap = static_cast<uint32_t>(MaxHostIpcMsgStagingBytes + 4096);
  const auto OverCapSend = ValidateIpcMsgSize(AboveStagingCap, true, LargeKernelMsgMax);
  CHECK(OverCapSend.Errno == -ENOMEM);
  CHECK(OverCapSend.StagingBytes == 0);

  // Send exactly at MaxHostIpcMsgStagingBytes succeeds with full Requested bytes.
  const auto AtCapSend = ValidateIpcMsgSize(static_cast<uint32_t>(MaxHostIpcMsgStagingBytes), true, LargeKernelMsgMax);
  CHECK(AtCapSend.Errno == 0);
  CHECK(AtCapSend.StagingBytes == MaxHostIpcMsgStagingBytes);

  // Unreadable /proc/sys/kernel/msgmax fallback (default MaxHostIpcMsgStagingBytes)
  // lets sends > 8 KiB pass through to the host kernel instead of artificially failing.
  const auto FallbackSend = ValidateIpcMsgSize(32768, true);
  CHECK(FallbackSend.Errno == 0);
  CHECK(FallbackSend.StagingBytes == 32768);

  // Receive with a large guest buffer caps host staging rather than OOMing.
  const auto HugeRecv = ValidateIpcMsgSize(0x7FFFFFFFU, false, 8192);
  CHECK(HugeRecv.Errno == 0);
  CHECK(HugeRecv.StagingBytes == 8192);

  // Receive with unreadable msgmax fallback still bounds staging to MaxHostIpcMsgStagingBytes.
  const auto FallbackHugeRecv = ValidateIpcMsgSize(0x7FFFFFFFU, false);
  CHECK(FallbackHugeRecv.Errno == 0);
  CHECK(FallbackHugeRecv.StagingBytes == MaxHostIpcMsgStagingBytes);
}

TEST_CASE("X32Compat: epoll_wait validates maxevents, address wrap, and staging cap", "[X32Compat]") {
  // Non-positive or > EP_MAX_EVENTS fails with -EINVAL.
  CHECK(ValidateEpollWaitArgs(0x10000, 0).Errno == -EINVAL);
  CHECK(ValidateEpollWaitArgs(0x10000, -1).Errno == -EINVAL);
  CHECK(ValidateEpollWaitArgs(0x10000, std::numeric_limits<int32_t>::max()).Errno == -EINVAL);

  // Null events pointer is deferred to CopyEpollEventsToGuest so invalid epfds
  // return -EBADF and 0-event waits return 0 (matching Linux do_epoll_wait).
  const auto NullEvents = ValidateEpollWaitArgs(0, 1);
  CHECK(NullEvents.Errno == 0);
  CHECK(NullEvents.EffectiveMaxEvents == 1);

  // 32-bit-wrapping or out-of-range events array still fails with -EFAULT.
  CHECK(ValidateEpollWaitArgs(0xFFFF'FFF8ULL, 1).Errno == -EFAULT);
  CHECK(ValidateEpollWaitArgs(0x1'0000'0000ULL, 1).Errno == -EFAULT);

  // Normal request passes through unchanged.
  const auto Normal = ValidateEpollWaitArgs(0x10000, 32);
  CHECK(Normal.Errno == 0);
  CHECK(Normal.EffectiveMaxEvents == 32);

  // Large valid guest array caps temporary host staging buffer.
  const auto Large = ValidateEpollWaitArgs(0x10000, 1'000'000);
  CHECK(Large.Errno == 0);
  CHECK(Large.EffectiveMaxEvents == MaxHostEpollStagingEvents);
}

TEST_CASE("X32Compat: user range validation and error writeback guard", "[X32Compat]") {
  CHECK(X32UserRangeValid(0, 0));
  CHECK(!X32UserRangeValid(0, 4));
  CHECK(X32UserRangeValid(0xFFFF'FFFCULL, 4));
  CHECK(!X32UserRangeValid(0xFFFF'FFFCULL, 5));
  CHECK(!X32UserRangeValid(0x1'0000'0000ULL, 4));

  CHECK(ShouldWriteBackResult(0));
  CHECK(ShouldWriteBackResult(1));
  CHECK(!ShouldWriteBackResult(static_cast<uint64_t>(-1)));
}
