// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sys/epoll.h>
#include <sys/types.h>

namespace FEXCore::Utils::X64Syscall {

constexpr int32_t IPC64Flag = 0x100;
constexpr uint64_t X64TaskMax = 1ULL << 47;
constexpr size_t X64EpollEventSize = 12;
constexpr int32_t MaxHostEpollStagingEvents = 65536;
constexpr size_t CloneArgsSizeVer0 = 64;
constexpr size_t MaxClone3ArgsSize = 4096;
constexpr size_t MaxExecveArgEntries = 1024 * 1024;

// Linux PR_SET_SECCOMP accepts only SECCOMP_MODE_STRICT (1) and SECCOMP_MODE_FILTER (2),
// mapping them to SECCOMP_SET_MODE_STRICT (0) and SECCOMP_SET_MODE_FILTER (1).
// Any other mode (including 0 = SECCOMP_MODE_DISABLED) must be rejected with -EINVAL
// instead of defaulting to SECCOMP_SET_MODE_STRICT (0).
constexpr std::optional<uint32_t> MapPrctlSeccompMode(unsigned long Mode) {
  constexpr unsigned long ModeStrict = 1;
  constexpr unsigned long ModeFilter = 2;
  constexpr uint32_t SetModeStrict = 0;
  constexpr uint32_t SetModeFilter = 1;

  if (Mode == ModeStrict) {
    return SetModeStrict;
  }
  if (Mode == ModeFilter) {
    return SetModeFilter;
  }
  return std::nullopt;
}

// Matches Linux kernel/fork.c copy_clone_args_from_user() size validation:
// - size < CLONE_ARGS_SIZE_VER0 (64) -> -EINVAL
// - size > PAGE_SIZE (4096) -> -E2BIG
constexpr int32_t ValidateClone3ArgsSize(size_t Size) {
  if (Size < CloneArgsSizeVer0) {
    return -EINVAL;
  }
  if (Size > MaxClone3ArgsSize) {
    return -E2BIG;
  }
  return 0;
}

// Per Linux copy_struct_from_user() semantics, trailing bytes beyond the known
// struct size must all be zero, otherwise return -E2BIG.
constexpr bool HasNonZeroTrailingBytes(const uint8_t* Bytes, size_t Count) {
  for (size_t i = 0; i < Count; ++i) {
    if (Bytes[i] != 0) {
      return true;
    }
  }
  return false;
}

// Linux modify_ldt(2) valid entry indices are [0, LDT_ENTRIES - 1].
constexpr bool IsValidLdtEntryNumber(uint32_t EntryNumber, size_t MaxEntries) {
  return EntryNumber < MaxEntries;
}

// Returns the byte size for the replacement LDT table, or 0 if EntryNumber is out of range.
constexpr size_t ComputeLdtTableBytes(size_t OldEntryCount, uint32_t EntryNumber, size_t EntrySize, size_t MaxEntries) {
  if (!IsValidLdtEntryNumber(EntryNumber, MaxEntries)) {
    return 0;
  }
  const size_t RequiredCount = static_cast<size_t>(EntryNumber) + 1;
  const size_t NewCount = std::max(std::min(OldEntryCount, MaxEntries), RequiredCount);
  return NewCount * EntrySize;
}

// Parent should only wait on the vfork completion pipe when CloneFork actually spawned a child.
constexpr bool ShouldWaitVForkChild(bool IsVFork, pid_t CloneResult) {
  return IsVFork && CloneResult > 0;
}

struct EpollWaitCheck {
  int32_t Errno {};
  int32_t EffectiveMaxEvents {};
};

// Matches Linux fs/eventpoll.c EP_MAX_EVENTS and x86-64 address-space wrap checks
// while capping the temporary host staging buffer to prevent OOM on large guest
// maxevents. Null events pointers are allowed here so invalid epfds still return
// -EBADF and 0-event waits still return 0; CopyEpollEventsToGuest returns -EFAULT
// if any ready events must be copied out.
constexpr EpollWaitCheck ValidateEpollWaitArgs(uint64_t GuestEventsAddr, int32_t MaxEvents) {
  constexpr uint64_t EpMaxEvents = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / sizeof(struct epoll_event);
  if (MaxEvents <= 0 || static_cast<uint64_t>(MaxEvents) > EpMaxEvents) {
    return EpollWaitCheck {.Errno = -EINVAL, .EffectiveMaxEvents = 0};
  }
  const uint64_t GuestBytes = static_cast<uint64_t>(MaxEvents) * X64EpollEventSize;
  if (GuestEventsAddr >= X64TaskMax || GuestBytes > (X64TaskMax - GuestEventsAddr)) {
    return EpollWaitCheck {.Errno = -EFAULT, .EffectiveMaxEvents = 0};
  }
  return EpollWaitCheck {
    .Errno = 0,
    .EffectiveMaxEvents = std::min(MaxEvents, MaxHostEpollStagingEvents),
  };
}

// Matches Linux ipc_parse_version(&cmd) stripping IPC_64 (0x100) before dispatch.
constexpr int32_t DecodeSemctlCmd(int32_t RawCmd) {
  return RawCmd & ~IPC64Flag;
}

// IPC_SET only consumes the user buffer; it must not write back to guest memory.
constexpr bool SemctlWritesBackBuffer(int32_t BaseCmd) {
  constexpr int32_t CmdIpcStat = 2;
  constexpr int32_t CmdIpcInfo = 3;
  constexpr int32_t CmdSemStat = 18;
  constexpr int32_t CmdSemInfo = 19;
  constexpr int32_t CmdSemStatAny = 20;
  switch (BaseCmd) {
  case CmdIpcStat:
  case CmdSemStat:
  case CmdSemStatAny:
  case CmdIpcInfo:
  case CmdSemInfo: return true;
  default: return false;
  }
}

constexpr bool ShouldWriteBackResult(uint64_t SyscallResult) {
  return SyscallResult != static_cast<uint64_t>(-1);
}

} // namespace FEXCore::Utils::X64Syscall
