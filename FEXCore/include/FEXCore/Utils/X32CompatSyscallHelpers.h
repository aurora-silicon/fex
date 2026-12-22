// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sys/epoll.h>
#include <sys/ipc.h>
#include <sys/sem.h>
#include <sys/shm.h>

namespace FEXCore::Utils::X32Compat {

constexpr int32_t IPC64Flag = 0x100;
constexpr uint64_t X32AddressSpaceLimit = 0x1'0000'0000ULL;
constexpr size_t X32EpollEventSize = 12;
constexpr int32_t MaxHostEpollStagingEvents = 65536;
constexpr size_t DefaultIpcMsgMax = 8192;
constexpr size_t MaxHostIpcMsgStagingBytes = 16ULL * 1024 * 1024;

struct DecodedSemctlCmd {
  int32_t BaseCmd {};
  bool UseIPC64 {};
};

// Direct x86-32 SYS_semctl (#394 -> compat_sys_semctl) always uses IPC_64 layout
// and strips IPC_64 from cmd while rejecting any other unexpected high bits.
// Multiplexed SYS_ipc(OP_SEMCTL) (#117 -> compat_ksys_old_semctl) honors IPC_64.
constexpr DecodedSemctlCmd DecodeSemctlCmd(int32_t RawCmd, bool DirectSyscall) {
  return DecodedSemctlCmd {
    .BaseCmd = RawCmd & ~IPC64Flag,
    .UseIPC64 = DirectSyscall || ((RawCmd & IPC64Flag) != 0),
  };
}

// Commands that read the fourth union semun argument (either by value in direct
// SYS_semctl or via pointer dereference in SYS_ipc(OP_SEMCTL)).
constexpr bool SemctlUsesArg(int32_t BaseCmd) {
  switch (BaseCmd) {
  case IPC_SET:
  case IPC_STAT:
  case SEM_STAT:
  case SEM_STAT_ANY:
  case IPC_INFO:
  case SEM_INFO:
  case GETALL:
  case SETALL:
  case SETVAL: return true;
  default: return false;
  }
}

// IPC_SET only consumes the user buffer; it must not write back to guest memory.
constexpr bool SemctlWritesBackBuffer(int32_t BaseCmd) {
  switch (BaseCmd) {
  case IPC_STAT:
  case SEM_STAT:
  case SEM_STAT_ANY:
  case IPC_INFO:
  case SEM_INFO: return true;
  default: return false;
  }
}

// Validates a guest x86-32 range [Addr, Addr + Size) against 32-bit address wrap.
constexpr bool X32UserRangeValid(uint64_t Addr, uint64_t Size) {
  if (Size == 0) {
    return true;
  }
  if (Addr == 0 || Addr >= X32AddressSpaceLimit) {
    return false;
  }
  return Size <= (X32AddressSpaceLimit - Addr);
}

struct IpcMsgSizeCheck {
  int32_t Errno {};
  size_t StagingBytes {};
};

// Validates x86-32 msgsnd/msgrcv msgsz (guest ssize_t zero-extended to uint32_t).
// Rejects negative guest sizes with -EINVAL and caps host staging allocation so
// huge guest sizes cannot OOM the emulator. For sends, never returns success
// with StagingBytes < Requested (no silent truncation).
constexpr IpcMsgSizeCheck ValidateIpcMsgSize(uint32_t RawMsgSz, bool IsSend, size_t KernelMsgMax = MaxHostIpcMsgStagingBytes) {
  const int32_t SignedSize = static_cast<int32_t>(RawMsgSz);
  if (SignedSize < 0) {
    return IpcMsgSizeCheck {.Errno = -EINVAL, .StagingBytes = 0};
  }
  const size_t Requested = static_cast<size_t>(SignedSize);
  if (IsSend) {
    if (Requested > KernelMsgMax) {
      return IpcMsgSizeCheck {.Errno = -EINVAL, .StagingBytes = 0};
    }
    if (Requested > MaxHostIpcMsgStagingBytes) {
      return IpcMsgSizeCheck {.Errno = -ENOMEM, .StagingBytes = 0};
    }
    return IpcMsgSizeCheck {.Errno = 0, .StagingBytes = Requested};
  }
  const size_t SafeKernelMax = std::clamp<size_t>(KernelMsgMax, DefaultIpcMsgMax, MaxHostIpcMsgStagingBytes);
  return IpcMsgSizeCheck {.Errno = 0, .StagingBytes = std::min(Requested, SafeKernelMax)};
}

struct EpollWaitCheck {
  int32_t Errno {};
  int32_t EffectiveMaxEvents {};
};

// Matches Linux fs/eventpoll.c EP_MAX_EVENTS and 32-bit address-space wrap checks
// while capping the temporary host staging buffer to prevent OOM on large guest
// maxevents. Null events pointers are allowed here so invalid epfds still return
// -EBADF and 0-event waits still return 0; CopyEpollEventsToGuest returns -EFAULT
// if any ready events must be copied out.
constexpr EpollWaitCheck ValidateEpollWaitArgs(uint64_t GuestEventsAddr, int32_t MaxEvents) {
  constexpr uint64_t EpMaxEvents = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / sizeof(struct epoll_event);
  if (MaxEvents <= 0 || static_cast<uint64_t>(MaxEvents) > EpMaxEvents) {
    return EpollWaitCheck {.Errno = -EINVAL, .EffectiveMaxEvents = 0};
  }
  const uint64_t GuestBytes = static_cast<uint64_t>(MaxEvents) * X32EpollEventSize;
  if (GuestEventsAddr >= X32AddressSpaceLimit || GuestBytes > (X32AddressSpaceLimit - GuestEventsAddr)) {
    return EpollWaitCheck {.Errno = -EFAULT, .EffectiveMaxEvents = 0};
  }
  return EpollWaitCheck {
    .Errno = 0,
    .EffectiveMaxEvents = std::min(MaxEvents, MaxHostEpollStagingEvents),
  };
}

// Determines whether a syscall result should trigger output-struct writeback.
constexpr bool ShouldWriteBackResult(uint64_t SyscallResult) {
  return SyscallResult != static_cast<uint64_t>(-1);
}

} // namespace FEXCore::Utils::X32Compat
