// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-32
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"

#include "LinuxSyscalls/x64/Syscalls.h"

#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/X32CompatSyscallHelpers.h>
#include <FEXCore/fextl/vector.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <errno.h>
#include <fcntl.h>
#include <limits>
#include <string.h>
#include <sys/msg.h>
#include <sys/shm.h>
#include <time.h>
#include <type_traits>
#include <unistd.h>

namespace FEXCore::Core {
struct CpuStateFrame;
}

namespace FEX::HLE::x32 {
// Define the IPC ops
enum IPCOp {
  OP_SEMOP = 1,
  OP_SEMGET = 2,
  OP_SEMCTL = 3,
  OP_SEMTIMEDOP = 4,
  OP_MSGSND = 11,
  OP_MSGRCV = 12,
  OP_MSGGET = 13,
  OP_MSGCTL = 14,
  OP_SHMAT = 21,
  OP_SHMDT = 22,
  OP_SHMGET = 23,
  OP_SHMCTL = 24,
};

struct msgbuf_32 {
  compat_long_t mtype;
  char mtext[1];
};

union semun_32 {
  int32_t val;                          // Value for SETVAL
  compat_ptr<semid_ds_32> buf32;        // struct semid_ds* - Buffer ptr for IPC_STAT, IPC_SET
  compat_ptr<semid_ds_64> buf64;        // struct semid_ds* - Buffer ptr for IPC_STAT, IPC_SET
  uint32_t array;                       // uint16_t array for GETALL, SETALL
  compat_ptr<struct fex_seminfo> __buf; // struct seminfo * - Buffer for IPC_INFO
};

union msgun_32 {
  int32_t val;                      // Value for SETVAL
  compat_ptr<msqid_ds_32> buf32;    // struct msgid_ds* - Buffer ptr for IPC_STAT, IPC_SET
  compat_ptr<msqid_ds_64> buf64;    // struct msgid_ds* - Buffer ptr for IPC_STAT, IPC_SET
  uint32_t array;                   // uint16_t array for GETALL, SETALL
  compat_ptr<struct msginfo> __buf; // struct msginfo * - Buffer for IPC_INFO
};

union shmun_32 {
  int32_t val;                           // Value for SETVAL
  compat_ptr<shmid_ds_32> buf32;         // struct shmid_ds* - Buffer ptr for IPC_STAT, IPC_SET
  compat_ptr<shmid_ds_64> buf64;         // struct shmid_ds* - Buffer ptr for IPC_STAT, IPC_SET
  uint32_t array;                        // uint16_t array for GETALL, SETALL
  compat_ptr<struct shminfo_32> __buf32; // struct shminfo * - Buffer for IPC_INFO
  compat_ptr<struct shminfo_64> __buf64; // struct shminfo * - Buffer for IPC_INFO

  compat_ptr<struct shm_info_32> __buf_info_32; // struct shm_info * - Buffer for SHM_INFO
};

namespace {
  template<typename GuestT, typename HostT>
  bool CopyGuestStructToHost(const void* GuestPtr, HostT& HostOut) {
    alignas(GuestT) unsigned char Raw[sizeof(GuestT)];
    if (!FaultSafeUserMemAccess::TryCopyFromUser(Raw, GuestPtr, sizeof(GuestT))) {
      return false;
    }
    HostOut = *reinterpret_cast<const GuestT*>(Raw);
    return true;
  }

  template<typename GuestT, typename HostT>
  bool CopyHostStructToGuest(void* GuestPtr, const HostT& HostIn) {
    GuestT GuestVal = HostIn;
    return FaultSafeUserMemAccess::TryCopyToUser(GuestPtr, &GuestVal, sizeof(GuestT));
  }

  size_t ReadKernelMsgMax() {
    int FD = ::open("/proc/sys/kernel/msgmax", O_RDONLY | O_CLOEXEC);
    if (FD < 0) {
      return FEXCore::Utils::X32Compat::MaxHostIpcMsgStagingBytes;
    }
    char Buf[32];
    const ssize_t ReadBytes = ::read(FD, Buf, sizeof(Buf) - 1);
    ::close(FD);
    if (ReadBytes <= 0) {
      return FEXCore::Utils::X32Compat::MaxHostIpcMsgStagingBytes;
    }
    size_t Value {};
    const auto [Ptr, Ec] = std::from_chars(Buf, Buf + ReadBytes, Value);
    if (Ec != std::errc {} || Value == 0) {
      return FEXCore::Utils::X32Compat::MaxHostIpcMsgStagingBytes;
    }
    return Value;
  }

  uint64_t HandleX32Semctl(int32_t semid, int32_t semnum, int32_t raw_cmd, uint32_t raw_arg, bool direct_syscall) {
    const auto Decoded = FEXCore::Utils::X32Compat::DecodeSemctlCmd(raw_cmd, direct_syscall);
    const int32_t cmd = Decoded.BaseCmd;
    const bool IPC64 = Decoded.UseIPC64;
    void* const ArgPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(raw_arg));
    uint64_t Result {};

    switch (cmd) {
    case IPC_SET: {
      struct semid64_ds buf {};
      const bool Copied = IPC64 ? CopyGuestStructToHost<semid_ds_64>(ArgPtr, buf) : CopyGuestStructToHost<semid_ds_32>(ArgPtr, buf);
      if (!Copied) {
        return -EFAULT;
      }
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, cmd, &buf);
      break;
    }
    case SEM_STAT:
    case SEM_STAT_ANY:
    case IPC_STAT: {
      struct semid64_ds buf {};
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, cmd, &buf);
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        const bool Copied = IPC64 ? CopyHostStructToGuest<semid_ds_64>(ArgPtr, buf) : CopyHostStructToGuest<semid_ds_32>(ArgPtr, buf);
        if (!Copied) {
          return -EFAULT;
        }
      }
      break;
    }
    case SEM_INFO:
    case IPC_INFO: {
      struct fex_seminfo si {};
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, cmd, &si);
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        if (!FaultSafeUserMemAccess::TryCopyToUser(ArgPtr, &si, sizeof(si))) {
          return -EFAULT;
        }
      }
      break;
    }
    case GETALL:
    case SETALL: {
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, cmd, ArgPtr);
      break;
    }
    case SETVAL: {
      Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, cmd, static_cast<long>(static_cast<int32_t>(raw_arg)));
      break;
    }
    case IPC_RMID:
    case GETPID:
    case GETNCNT:
    case GETZCNT:
    case GETVAL: Result = ::syscall(SYSCALL_DEF(semctl), semid, semnum, cmd); break;
    default: return -EINVAL;
    }
    SYSCALL_ERRNO();
  }
} // namespace

static uint64_t
_ipc(FEXCore::Core::CpuStateFrame* Frame, uint32_t call, uint32_t first, uint32_t second, uint32_t third, uint32_t ptr, uint32_t fifth) {
  uint64_t Result {};

  const int Version = call >> 16;
  call &= 0xffff;

  switch (static_cast<IPCOp>(call)) {
  case OP_SEMOP: {
    Result = ::syscall(SYSCALL_DEF(semop), first, reinterpret_cast<struct sembuf*>(static_cast<uintptr_t>(ptr)), second);
    break;
  }
  case OP_SEMGET: {
    Result = ::syscall(SYSCALL_DEF(semget), first, second, third);
    break;
  }
  case OP_SEMCTL: {
    const auto Decoded = FEXCore::Utils::X32Compat::DecodeSemctlCmd(static_cast<int32_t>(third), false);
    uint32_t RawArg {};
    if (FEXCore::Utils::X32Compat::SemctlUsesArg(Decoded.BaseCmd)) {
      if (!FaultSafeUserMemAccess::TryCopyFromUser(&RawArg, reinterpret_cast<const void*>(static_cast<uintptr_t>(ptr)), sizeof(RawArg))) {
        return -EFAULT;
      }
    }
    return HandleX32Semctl(static_cast<int32_t>(first), static_cast<int32_t>(second), static_cast<int32_t>(third), RawArg, false);
  }
  case OP_SEMTIMEDOP: {
    const void* timeout = reinterpret_cast<const void*>(static_cast<uintptr_t>(fifth));
    struct timespec tp64 {};
    struct timespec* timed_ptr {};
    if (timeout) {
      if (!CopyGuestStructToHost<timespec32>(timeout, tp64)) {
        return -EFAULT;
      }
      timed_ptr = &tp64;
    }

    Result = ::syscall(SYSCALL_DEF(semtimedop), first, reinterpret_cast<struct sembuf*>(static_cast<uintptr_t>(ptr)), second, timed_ptr);
    break;
  }
  case OP_MSGSND: {
    const auto Check = FEXCore::Utils::X32Compat::ValidateIpcMsgSize(second, true, ReadKernelMsgMax());
    if (Check.Errno != 0) {
      return Check.Errno;
    }
    if (!FEXCore::Utils::X32Compat::X32UserRangeValid(ptr, sizeof(compat_long_t) + Check.StagingBytes)) {
      return -EFAULT;
    }

    fextl::vector<uint8_t> Tmp(offsetof(struct msgbuf, mtext) + Check.StagingBytes);
    struct msgbuf* TmpMsg = reinterpret_cast<struct msgbuf*>(Tmp.data());
    compat_long_t GuestMType {};
    const uint8_t* GuestSrc = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr));
    if (!FaultSafeUserMemAccess::TryCopyFromUser(&GuestMType, GuestSrc, sizeof(GuestMType))) {
      return -EFAULT;
    }
    if (Check.StagingBytes != 0 &&
        !FaultSafeUserMemAccess::TryCopyFromUser(TmpMsg->mtext, GuestSrc + sizeof(compat_long_t), Check.StagingBytes)) {
      return -EFAULT;
    }
    TmpMsg->mtype = GuestMType;

    Result = ::syscall(SYSCALL_DEF(msgsnd), first, TmpMsg, Check.StagingBytes, third);
    break;
  }
  case OP_MSGRCV: {
    const auto Check = FEXCore::Utils::X32Compat::ValidateIpcMsgSize(second, false, ReadKernelMsgMax());
    if (Check.Errno != 0) {
      return Check.Errno;
    }

    fextl::vector<uint8_t> Tmp(offsetof(struct msgbuf, mtext) + Check.StagingBytes);
    struct msgbuf* TmpMsg = reinterpret_cast<struct msgbuf*>(Tmp.data());

    uint32_t GuestDestAddr = ptr;
    long MsgTyp = static_cast<int32_t>(fifth);
    if (Version == 0) {
      struct compat_ipc_kludge {
        compat_uptr_t msgp;
        compat_long_t msgtyp;
      };
      compat_ipc_kludge Ipck {};
      if (!FaultSafeUserMemAccess::TryCopyFromUser(&Ipck, reinterpret_cast<const void*>(static_cast<uintptr_t>(ptr)), sizeof(Ipck))) {
        return -EFAULT;
      }
      GuestDestAddr = Ipck.msgp;
      MsgTyp = Ipck.msgtyp;
    }

    Result = ::syscall(SYSCALL_DEF(msgrcv), first, TmpMsg, Check.StagingBytes, MsgTyp, third);
    if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
      const size_t CopyBytes = static_cast<size_t>(Result);
      if (!FEXCore::Utils::X32Compat::X32UserRangeValid(GuestDestAddr, sizeof(compat_long_t) + CopyBytes)) {
        return -EFAULT;
      }
      uint8_t* GuestDst = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(GuestDestAddr));
      const compat_long_t GuestMType = static_cast<compat_long_t>(TmpMsg->mtype);
      if (!FaultSafeUserMemAccess::TryCopyToUser(GuestDst, &GuestMType, sizeof(GuestMType))) {
        return -EFAULT;
      }
      if (CopyBytes != 0 && !FaultSafeUserMemAccess::TryCopyToUser(GuestDst + sizeof(compat_long_t), TmpMsg->mtext, CopyBytes)) {
        return -EFAULT;
      }
    }

    break;
  }
  case OP_MSGGET: {
    Result = ::syscall(SYSCALL_DEF(msgget), first, second);
    break;
  }
  case OP_MSGCTL: {
    const uint32_t msqid = first;
    const auto Decoded = FEXCore::Utils::X32Compat::DecodeSemctlCmd(static_cast<int32_t>(second), false);
    const int32_t cmd = Decoded.BaseCmd;
    const bool IPC64 = Decoded.UseIPC64;
    void* const ArgPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));
    switch (cmd) {
    case IPC_SET: {
      struct msqid64_ds buf {};
      const bool Copied = IPC64 ? CopyGuestStructToHost<msqid_ds_64>(ArgPtr, buf) : CopyGuestStructToHost<msqid_ds_32>(ArgPtr, buf);
      if (!Copied) {
        return -EFAULT;
      }
      Result = ::syscall(SYSCALL_DEF(msgctl), msqid, cmd, &buf);
      break;
    }
    case MSG_STAT:
    case MSG_STAT_ANY:
    case IPC_STAT: {
      struct msqid64_ds buf {};
      Result = ::syscall(SYSCALL_DEF(msgctl), msqid, cmd, &buf);
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        const bool Copied = IPC64 ? CopyHostStructToGuest<msqid_ds_64>(ArgPtr, buf) : CopyHostStructToGuest<msqid_ds_32>(ArgPtr, buf);
        if (!Copied) {
          return -EFAULT;
        }
      }
      break;
    }
    case MSG_INFO:
    case IPC_INFO: {
      struct msginfo mi {};
      Result = ::syscall(SYSCALL_DEF(msgctl), msqid, cmd, reinterpret_cast<struct msqid_ds*>(&mi));
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        if (!FaultSafeUserMemAccess::TryCopyToUser(ArgPtr, &mi, sizeof(mi))) {
          return -EFAULT;
        }
      }
      break;
    }
    case IPC_RMID: Result = ::syscall(SYSCALL_DEF(msgctl), msqid, cmd, nullptr); break;
    default: return -EINVAL;
    }
    break;
  }
  case OP_SHMAT: {
    if (Version == 1) {
      // shmat explicitly doesn't support version 1.
      return -EINVAL;
    }
    const auto ShmResult =
      FEX::HLE::_SyscallHandler->GuestShmat(false, Frame->Thread, first, reinterpret_cast<const void*>(static_cast<uintptr_t>(ptr)), second);
    if (FEX::HLE::HasSyscallError(ShmResult)) {
      return ShmResult;
    }
    const uint32_t Addr32 = static_cast<uint32_t>(ShmResult);
    if (!FaultSafeUserMemAccess::TryCopyToUser(reinterpret_cast<void*>(static_cast<uintptr_t>(third)), &Addr32, sizeof(Addr32))) {
      FEX::HLE::_SyscallHandler->GuestShmdt(false, Frame->Thread, reinterpret_cast<const void*>(ShmResult));
      return -EFAULT;
    }
    return 0;
  }
  case OP_SHMDT: {
    return FEX::HLE::_SyscallHandler->GuestShmdt(false, Frame->Thread, reinterpret_cast<const void*>(static_cast<uintptr_t>(ptr)));
  }
  case OP_SHMGET: {
    Result = ::shmget(first, second, third);
    break;
  }
  case OP_SHMCTL: {
    const int32_t shmid = static_cast<int32_t>(first);
    const auto Decoded = FEXCore::Utils::X32Compat::DecodeSemctlCmd(static_cast<int32_t>(second), false);
    const int32_t cmd = Decoded.BaseCmd;
    const bool IPC64 = Decoded.UseIPC64;
    void* const ArgPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));

    switch (cmd) {
    case IPC_SET: {
      struct shmid64_ds buf {};
      const bool Copied = IPC64 ? CopyGuestStructToHost<shmid_ds_64>(ArgPtr, buf) : CopyGuestStructToHost<shmid_ds_32>(ArgPtr, buf);
      if (!Copied) {
        return -EFAULT;
      }
      Result = ::syscall(SYSCALL_DEF(shmctl), shmid, cmd, &buf);
      break;
    }
    case SHM_STAT:
    case SHM_STAT_ANY:
    case IPC_STAT: {
      struct shmid64_ds buf {};
      Result = ::syscall(SYSCALL_DEF(shmctl), shmid, cmd, &buf);
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        const bool Copied = IPC64 ? CopyHostStructToGuest<shmid_ds_64>(ArgPtr, buf) : CopyHostStructToGuest<shmid_ds_32>(ArgPtr, buf);
        if (!Copied) {
          return -EFAULT;
        }
      }
      break;
    }
    case IPC_INFO: {
      struct shminfo si {};
      Result = ::syscall(SYSCALL_DEF(shmctl), shmid, cmd, reinterpret_cast<struct shmid_ds*>(&si));
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        const bool Copied = IPC64 ? CopyHostStructToGuest<shminfo_64>(ArgPtr, si) : CopyHostStructToGuest<shminfo_32>(ArgPtr, si);
        if (!Copied) {
          return -EFAULT;
        }
      }
      break;
    }
    case SHM_INFO: {
      struct shm_info si {};
      Result = ::syscall(SYSCALL_DEF(shmctl), shmid, cmd, reinterpret_cast<struct shmid_ds*>(&si));
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        // SHM_INFO doesn't follow IPC64 behaviour
        if (!CopyHostStructToGuest<shm_info_32>(ArgPtr, si)) {
          return -EFAULT;
        }
      }
      break;
    }
    case SHM_LOCK:
    case SHM_UNLOCK:
    case IPC_RMID: Result = ::syscall(SYSCALL_DEF(shmctl), shmid, cmd, nullptr); break;

    default: return -EINVAL;
    }
    break;
  }

  default: return -ENOSYS;
  }
  SYSCALL_ERRNO();
}

void RegisterSemaphore(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X32(ipc, _ipc);

  REGISTER_SYSCALL_IMPL_X32(semctl, [](FEXCore::Core::CpuStateFrame* Frame, int semid, int semnum, int cmd, uint32_t arg) -> uint64_t {
    return HandleX32Semctl(semid, semnum, cmd, arg, true);
  });
}
} // namespace FEX::HLE::x32
