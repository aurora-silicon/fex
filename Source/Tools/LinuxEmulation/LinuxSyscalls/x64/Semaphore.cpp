// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-64
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/Types.h"

#include <FEXCore/Utils/X64SyscallHelpers.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <linux/sem.h>
#include <stddef.h>
#include <stdint.h>

namespace FEXCore::Core {
struct CpuStateFrame;
}

ARG_TO_STR(FEX::HLE::x64::semun, "%lx")

namespace FEX::HLE::x64 {
void RegisterSemaphore(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X64(semctl, [](FEXCore::Core::CpuStateFrame* Frame, int semid, int semnum, int cmd, FEX::HLE::x64::semun semun) -> uint64_t {
    uint64_t Result {};
    const int BaseCmd = FEXCore::Utils::X64Syscall::DecodeSemctlCmd(cmd);
    switch (BaseCmd) {
    case IPC_SET: {
      if (!semun.buf) {
        return -EFAULT;
      }
      struct semid64_ds buf {};
      FEX::HLE::x64::semid_ds_64 GuestBuf = buf;
      if (!FaultSafeUserMemAccess::TryCopyFromUser(&GuestBuf, semun.buf, sizeof(GuestBuf))) {
        return -EFAULT;
      }
      buf = GuestBuf;
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, BaseCmd, &buf);
      break;
    }
    case SEM_STAT:
    case SEM_STAT_ANY:
    case IPC_STAT: {
      struct semid64_ds buf {};
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, BaseCmd, &buf);
      if (FEXCore::Utils::X64Syscall::ShouldWriteBackResult(Result) && FEXCore::Utils::X64Syscall::SemctlWritesBackBuffer(BaseCmd)) {
        if (!semun.buf) {
          return -EFAULT;
        }
        FEX::HLE::x64::semid_ds_64 GuestBuf = buf;
        if (!FaultSafeUserMemAccess::TryCopyToUser(semun.buf, &GuestBuf, sizeof(GuestBuf))) {
          return -EFAULT;
        }
      }
      break;
    }
    case SEM_INFO:
    case IPC_INFO: {
      struct fex_seminfo si {};
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, BaseCmd, &si);
      if (FEXCore::Utils::X64Syscall::ShouldWriteBackResult(Result) && FEXCore::Utils::X64Syscall::SemctlWritesBackBuffer(BaseCmd)) {
        if (!semun.__buf || !FaultSafeUserMemAccess::TryCopyToUser(semun.__buf, &si, sizeof(si))) {
          return -EFAULT;
        }
      }
      break;
    }
    case GETALL:
    case SETALL: {
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, BaseCmd, semun.array);
      break;
    }
    case SETVAL: {
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, BaseCmd, semun.val);
      break;
    }
    case IPC_RMID:
    case GETPID:
    case GETNCNT:
    case GETZCNT:
    case GETVAL: Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, BaseCmd, semun); break;
    default: return -EINVAL;
    }
    SYSCALL_ERRNO();
  });
}
} // namespace FEX::HLE::x64
