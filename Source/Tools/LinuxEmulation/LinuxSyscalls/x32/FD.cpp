// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-32
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x32/IoctlEmulation.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/SyscallsEnum.h"
#include "LinuxSyscalls/x32/Types.h"

#include "LinuxSyscalls/x64/Syscalls.h"

#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/FDSelectCompat.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/X32FDIOFSHelpers.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <string.h>
#include <sys/select.h>
#include <sys/sendfile.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/time.h>
#include <sys/timerfd.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <syscall.h>
#include <time.h>
#include <type_traits>
#include <unistd.h>

ARG_TO_STR(FEX::HLE::x32::compat_ptr<FEX::HLE::x32::sigset_argpack32>, "%lx")

namespace FEXCore::Core {
struct CpuStateFrame;
}

namespace FEX::HLE::x32 {
// Validates an x86-32 iovec array count against Linux UIO_MAXIOV and safely copies
// and converts the 32-bit iovec entries into host 64-bit iovec structs.
static int32_t CopyGuestIovec32(const struct iovec32* GuestIov, uint64_t Count, fextl::vector<iovec>& HostOut) {
  if (const int32_t Err = FEXCore::Utils::X32FDIOFS::ValidateIovCount(Count); Err != 0) {
    return Err;
  }
  const size_t NumEntries = static_cast<size_t>(Count);
  HostOut.clear();
  if (NumEntries == 0) {
    return 0;
  }

  static_assert(sizeof(FEXCore::Utils::X32FDIOFS::RawIovec32) == sizeof(struct iovec32));
  fextl::vector<FEXCore::Utils::X32FDIOFS::RawIovec32> RawEntries(NumEntries);
  if (!FaultSafeUserMemAccess::TryCopyFromUser(RawEntries.data(), GuestIov, NumEntries * sizeof(RawEntries[0]))) {
    return -EFAULT;
  }

  HostOut.reserve(NumEntries);
  for (const auto& Entry : RawEntries) {
    HostOut.push_back(FEXCore::Utils::X32FDIOFS::ConvertRawIovec32(Entry));
  }
  return 0;
}

#ifdef ARCHITECTURE_x86_64
uint32_t ioctl_32(FEXCore::Core::CpuStateFrame*, int fd, uint32_t cmd, uint32_t args) {
  uint32_t Result {};
  __asm volatile("int $0x80;" : "=a"(Result) : "a"(SYSCALL_x86_ioctl), "b"(fd), "c"(cmd), "d"(args) : "memory");
  return Result;
}
#endif
// These are redefined to be their non-64bit tagged value on x86-64
constexpr int OP_GETLK64_32 = 12;
constexpr int OP_SETLK64_32 = 13;
constexpr int OP_SETLKW64_32 = 14;

auto fcntlHandler = [](FEXCore::Core::CpuStateFrame* Frame, int fd, int cmd, uint64_t arg) -> uint64_t {
  // fcntl64 struct directly matches the 64bit fcntl op
  // cmd just needs to be fixed up

  void* lock_arg = (void*)arg;
  struct flock tmp {};
  int old_cmd = cmd;

  switch (old_cmd) {
  case OP_GETLK64_32: {
    cmd = F_GETLK;
    lock_arg = (void*)&tmp;
    FaultSafeUserMemAccess::VerifyIsReadable(reinterpret_cast<void*>(arg), sizeof(flock64_32));
    tmp = *reinterpret_cast<flock64_32*>(arg);
    break;
  }
  case OP_SETLK64_32: {
    cmd = F_SETLK;
    lock_arg = (void*)&tmp;
    FaultSafeUserMemAccess::VerifyIsReadable(reinterpret_cast<void*>(arg), sizeof(flock64_32));
    tmp = *reinterpret_cast<flock64_32*>(arg);
    break;
  }
  case OP_SETLKW64_32: {
    cmd = F_SETLKW;
    lock_arg = (void*)&tmp;
    FaultSafeUserMemAccess::VerifyIsReadable(reinterpret_cast<void*>(arg), sizeof(flock64_32));
    tmp = *reinterpret_cast<flock64_32*>(arg);
    break;
  }
  case F_OFD_SETLK:
  case F_OFD_GETLK:
  case F_OFD_SETLKW: {
    lock_arg = (void*)&tmp;
    FaultSafeUserMemAccess::VerifyIsReadable(reinterpret_cast<void*>(arg), sizeof(flock64_32));
    tmp = *reinterpret_cast<flock64_32*>(arg);
    break;
  }
  case F_GETLK:
  case F_SETLK:
  case F_SETLKW: {
    lock_arg = (void*)&tmp;
    FaultSafeUserMemAccess::VerifyIsReadable(reinterpret_cast<void*>(arg), sizeof(flock_32));
    tmp = *reinterpret_cast<flock_32*>(arg);
    break;
  }

  case F_SETFL: lock_arg = reinterpret_cast<void*>(FEX::HLE::RemapFromX86Flags(arg)); break;
  // Everything else maps directly. Check `COMPAT_SYSCALL_DEFINE3(fcntl64, ...)` entrypoint in the kernel if this changes.
  default: break;
  }

  uint64_t Result = ::fcntl(fd, cmd, lock_arg);

  if (Result != -1) {
    switch (old_cmd) {
    case OP_GETLK64_32: {
      FaultSafeUserMemAccess::VerifyIsWritable(reinterpret_cast<void*>(arg), sizeof(flock64_32));
      *reinterpret_cast<flock64_32*>(arg) = tmp;
      break;
    }
    case F_OFD_GETLK: {
      FaultSafeUserMemAccess::VerifyIsWritable(reinterpret_cast<void*>(arg), sizeof(flock64_32));
      *reinterpret_cast<flock64_32*>(arg) = tmp;
      break;
    }
    case F_GETLK: {
      FaultSafeUserMemAccess::VerifyIsWritable(reinterpret_cast<void*>(arg), sizeof(flock_32));
      *reinterpret_cast<flock_32*>(arg) = tmp;
      break;
    } break;
    case F_DUPFD:
    case F_DUPFD_CLOEXEC:
      FEX::HLE::_SyscallHandler->FM.OnDupFD(fd, static_cast<int>(Result));
      FEX::HLE::x32::CheckAndAddFDDuplication(Frame, fd, Result);
      break;
    case F_GETFL: {
      Result = FEX::HLE::RemapToX86Flags(Result);
      break;
    }
    default: break;
    }
  }
  SYSCALL_ERRNO();
};

auto fcntl32Handler = [](FEXCore::Core::CpuStateFrame* Frame, int fd, int cmd, uint64_t arg) -> uint64_t {
  // fcntl32 handler explicitly blocks these commands.
  switch (cmd) {
  case OP_GETLK64_32:
  case OP_SETLK64_32:
  case OP_SETLKW64_32:
  case F_OFD_GETLK:
  case F_OFD_SETLK:
  case F_OFD_SETLKW: return -EINVAL;
  default: break;
  }

  return fcntlHandler(Frame, fd, cmd, arg);
};

static inline bool FaultSafeCopyFromUser(void* Dest, const void* Src, size_t Size) {
  return FaultSafeUserMemAccess::TryCopyFromUser(Dest, Src, Size);
}

static inline bool FaultSafeCopyToUser(void* Dest, const void* Src, size_t Size) {
  return FaultSafeUserMemAccess::TryCopyToUser(Dest, Src, Size);
}

struct GuestFDSet32Buffer {
  static constexpr size_t StackWords = 32; // 1024 bits (FD_SETSIZE)
  std::array<uint32_t, StackWords> StackStorage {};
  fextl::vector<uint32_t> HeapStorage;
  uint32_t* DataPtr {};

  uint32_t* Allocate(size_t GuestWords) {
    if (GuestWords == 0) {
      DataPtr = nullptr;
    } else if (GuestWords <= StackWords) {
      DataPtr = StackStorage.data();
    } else {
      HeapStorage.resize(GuestWords);
      DataPtr = HeapStorage.data();
    }
    return DataPtr;
  }
};

// Shared helper for 32-bit select, _newselect, pselect6, and pselect6_time64.
static int64_t RunPSelect32(int nfds, fd_set32* readfds, fd_set32* writefds, fd_set32* exceptfds, struct timespec* timeout,
                            const sigset_argpack32* sigmaskpack) {
  if (nfds < 0) {
    return -EINVAL;
  }

  const int ClampedNFDs = FEXCore::Utils::FDSelect::ClampSelectNFDs(nfds);
  const size_t GuestWords = FEXCore::Utils::FDSelect::ComputeFDSet32Words(ClampedNFDs);
  const size_t GuestBytes = GuestWords * sizeof(fd_set32);

  GuestFDSet32Buffer GuestReadCopy {};
  GuestFDSet32Buffer GuestWriteCopy {};
  GuestFDSet32Buffer GuestExceptCopy {};
  FEXCore::Utils::FDSelect::HostFDSetBuffer HostRead {};
  FEXCore::Utils::FDSelect::HostFDSetBuffer HostWrite {};
  FEXCore::Utils::FDSelect::HostFDSetBuffer HostExcept {};

  if (readfds && GuestBytes > 0) {
    uint32_t* Copy = GuestReadCopy.Allocate(GuestWords);
    if (!FaultSafeCopyFromUser(Copy, readfds, GuestBytes)) {
      return -EFAULT;
    }
    FEXCore::Utils::FDSelect::ConvertGuest32FDSetToHost(ClampedNFDs, Copy, HostRead);
  }
  if (writefds && GuestBytes > 0) {
    uint32_t* Copy = GuestWriteCopy.Allocate(GuestWords);
    if (!FaultSafeCopyFromUser(Copy, writefds, GuestBytes)) {
      return -EFAULT;
    }
    FEXCore::Utils::FDSelect::ConvertGuest32FDSetToHost(ClampedNFDs, Copy, HostWrite);
  }
  if (exceptfds && GuestBytes > 0) {
    uint32_t* Copy = GuestExceptCopy.Allocate(GuestWords);
    if (!FaultSafeCopyFromUser(Copy, exceptfds, GuestBytes)) {
      return -EFAULT;
    }
    FEXCore::Utils::FDSelect::ConvertGuest32FDSetToHost(ClampedNFDs, Copy, HostExcept);
  }

  uint64_t GuestMask {};
  const uint64_t* SigmaskPtr = nullptr;
  size_t SigsetSize = 0;

  if (sigmaskpack) {
    struct SigsetArgpack32Snapshot {
      uint32_t sigset;
      compat_size_t size;
    };
    static_assert(sizeof(SigsetArgpack32Snapshot) == sizeof(sigset_argpack32));
    SigsetArgpack32Snapshot Pack {};
    if (!FaultSafeCopyFromUser(&Pack, sigmaskpack, sizeof(Pack))) {
      return -EFAULT;
    }
    if (Pack.sigset) {
      if (Pack.size != sizeof(uint64_t)) {
        return -EINVAL;
      }
      if (!FaultSafeCopyFromUser(&GuestMask, reinterpret_cast<const void*>(static_cast<uintptr_t>(Pack.sigset)), sizeof(GuestMask))) {
        return -EFAULT;
      }
      SigmaskPtr = &GuestMask;
      SigsetSize = Pack.size;
    }
  }

  const int64_t Result = FEXCore::Utils::FDSelect::InvokeHostPSelect6(
    SYSCALL_DEF(pselect6), ClampedNFDs, (readfds && GuestBytes > 0) ? &HostRead : nullptr,
    (writefds && GuestBytes > 0) ? &HostWrite : nullptr, (exceptfds && GuestBytes > 0) ? &HostExcept : nullptr, timeout, SigmaskPtr,
    SigsetSize);

  if (Result >= 0 && GuestBytes > 0) {
    if (readfds) {
      FEXCore::Utils::FDSelect::ConvertHostFDSetToGuest32(ClampedNFDs, HostRead, GuestReadCopy.DataPtr);
      if (!FaultSafeCopyToUser(readfds, GuestReadCopy.DataPtr, GuestBytes)) {
        return -EFAULT;
      }
    }
    if (writefds) {
      FEXCore::Utils::FDSelect::ConvertHostFDSetToGuest32(ClampedNFDs, HostWrite, GuestWriteCopy.DataPtr);
      if (!FaultSafeCopyToUser(writefds, GuestWriteCopy.DataPtr, GuestBytes)) {
        return -EFAULT;
      }
    }
    if (exceptfds) {
      FEXCore::Utils::FDSelect::ConvertHostFDSetToGuest32(ClampedNFDs, HostExcept, GuestExceptCopy.DataPtr);
      if (!FaultSafeCopyToUser(exceptfds, GuestExceptCopy.DataPtr, GuestBytes)) {
        return -EFAULT;
      }
    }
  }

  return Result;
}

auto selectHandler = [](FEXCore::Core::CpuStateFrame* Frame, int nfds, fd_set32* readfds, fd_set32* writefds, fd_set32* exceptfds,
                        struct timeval32* timeout) -> uint64_t {
  struct timespec ts64 {};
  struct timespec* ts_ptr = nullptr;
  if (timeout) {
    struct timeval tv_zero {};
    struct timeval32 tv32 {tv_zero};
    if (!FaultSafeCopyFromUser(&tv32, timeout, sizeof(tv32))) {
      return -EFAULT;
    }
    struct timeval tv64 = tv32;
    if (!FEXCore::Utils::FDSelect::TimevalToTimespec(tv64, ts64)) {
      return -EINVAL;
    }
    ts_ptr = &ts64;
  }

  const int64_t Result = RunPSelect32(nfds, readfds, writefds, exceptfds, ts_ptr, nullptr);
  if (timeout && (Result >= 0 || Result == -EINTR)) {
    struct timeval RemTV {};
    RemTV.tv_sec = ts64.tv_sec;
    RemTV.tv_usec = ts64.tv_nsec / 1'000;
    struct timeval32 RemTV32 {RemTV};
    // Write to user memory can fail if timeout is read-only; kernel ignores this.
    (void)FaultSafeCopyToUser(timeout, &RemTV32, sizeof(RemTV32));
  }
  return static_cast<uint64_t>(Result);
};

void RegisterFD(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X32(ppoll,
                            [](FEXCore::Core::CpuStateFrame* Frame, struct pollfd* fds, nfds_t nfds, timespec32* timeout_ts,
                               const uint64_t* sigmask, size_t sigsetsize) -> uint64_t {
                              // sigsetsize is unused here since it is currently a constant and not exposed through glibc
                              struct timespec tp64 {};
                              struct timespec* timed_ptr {};
                              if (timeout_ts) {
                                struct timespec32 timeout {};
                                if (!FaultSafeCopyFromUser(&timeout, timeout_ts, sizeof(timeout))) {
                                  return -EFAULT;
                                }

                                tp64 = timeout;
                                timed_ptr = &tp64;
                              }

                              uint64_t Result = LastSyscall(Frame, SYSCALL_DEF(ppoll), fds, nfds, timed_ptr, sigmask, sigsetsize);

                              if (timeout_ts) {
                                struct timespec32 timeout {};
                                timeout = tp64;

                                // Write to user memory failed, this can occur if the timeout is defined in read-only memory.
                                // This is okay to happen, kernel continues happily.
                                (void)FaultSafeCopyToUser(timeout_ts, &timeout, sizeof(timeout));
                              }

                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(
    _llseek, [](FEXCore::Core::CpuStateFrame* Frame, uint32_t fd, uint32_t offset_high, uint32_t offset_low, loff_t* result, uint32_t whence) -> uint64_t {
      off_t Offset = static_cast<off_t>((uint64_t(offset_high) << 32) | offset_low);
      if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsLseek(fd, Offset, whence)) {
        if (*Res < 0) {
          return static_cast<uint64_t>(*Res);
        }
        FaultSafeUserMemAccess::VerifyIsWritable(result, sizeof(*result));
        *result = *Res;
        return 0;
      }
      uint64_t Result = lseek(fd, Offset, whence);
      if (Result != -1) {
        FaultSafeUserMemAccess::VerifyIsWritable(result, sizeof(*result));
        *result = Result;
        // On non-error result, llseek returns zero (As the result is returned in pointer).
        return 0;
      }
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(readv, [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec32* iov, int32_t iovcnt) -> uint64_t {
    fextl::vector<iovec> Host_iovec;
    if (const int32_t Err = CopyGuestIovec32(iov, static_cast<uint32_t>(iovcnt), Host_iovec); Err != 0) {
      return static_cast<uint64_t>(Err);
    }
    if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsReadv(fd, Host_iovec.data(), iovcnt)) {
      return static_cast<uint64_t>(*Res);
    }
    uint64_t Result = LastSyscall(Frame, SYSCALL_DEF(readv), fd, Host_iovec.data(), iovcnt);
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(writev, [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec32* iov, int32_t iovcnt) -> uint64_t {
    fextl::vector<iovec> Host_iovec;
    if (const int32_t Err = CopyGuestIovec32(iov, static_cast<uint32_t>(iovcnt), Host_iovec); Err != 0) {
      return static_cast<uint64_t>(Err);
    }
    uint64_t Result = LastSyscall(Frame, SYSCALL_DEF(writev), fd, Host_iovec.data(), iovcnt);
    SYSCALL_ERRNO();
  });

  // These two have 16-bit IDs
  REGISTER_SYSCALL_IMPL_X32(chown, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, uint32_t owner, uint32_t group) -> uint64_t {
    uint64_t Result = ::chown(pathname, FromID16(owner), FromID16(group));
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(lchown, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, uint32_t owner, uint32_t group) -> uint64_t {
    uint64_t Result = ::lchown(pathname, FromID16(owner), FromID16(group));
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(chown32, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, uid_t owner, gid_t group) -> uint64_t {
    uint64_t Result = ::chown(pathname, owner, group);
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(lchown32, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, uid_t owner, gid_t group) -> uint64_t {
    uint64_t Result = ::lchown(pathname, owner, group);
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(oldstat, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, oldstat32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Stat(pathname, &host_stat);
    if (Result != -1) {
      if (host_stat.st_ino > std::numeric_limits<decltype(buf->st_ino)>::max()) {
        return -EOVERFLOW;
      }
      if (host_stat.st_nlink > std::numeric_limits<decltype(buf->st_nlink)>::max()) {
        return -EOVERFLOW;
      }
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));

      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(oldfstat, [](FEXCore::Core::CpuStateFrame* Frame, int fd, oldstat32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = ::fstat(fd, &host_stat);
    if (Result != -1) {
      if (host_stat.st_ino > std::numeric_limits<decltype(buf->st_ino)>::max()) {
        return -EOVERFLOW;
      }
      if (host_stat.st_nlink > std::numeric_limits<decltype(buf->st_nlink)>::max()) {
        return -EOVERFLOW;
      }
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));

      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(oldlstat, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, oldstat32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Lstat(path, &host_stat);
    if (Result != -1) {
      if (host_stat.st_ino > std::numeric_limits<decltype(buf->st_ino)>::max()) {
        return -EOVERFLOW;
      }
      if (host_stat.st_nlink > std::numeric_limits<decltype(buf->st_nlink)>::max()) {
        return -EOVERFLOW;
      }
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));

      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(stat, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, stat32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Stat(pathname, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(fstat, [](FEXCore::Core::CpuStateFrame* Frame, int fd, stat32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = ::fstat(fd, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(lstat, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, stat32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Lstat(path, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(stat64, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, stat64_32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Stat(pathname, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(lstat64, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, stat64_32* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Lstat(path, &host_stat);

    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(fstat64, [](FEXCore::Core::CpuStateFrame* Frame, int fd, stat64_32* buf) -> uint64_t {
    struct stat64 host_stat;
    uint64_t Result = ::fstat64(fd, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(statfs, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, statfs32_32* buf) -> uint64_t {
    struct statfs host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Statfs(path, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(fstatfs, [](FEXCore::Core::CpuStateFrame* Frame, int fd, statfs32_32* buf) -> uint64_t {
    struct statfs host_stat;
    uint64_t Result = ::fstatfs(fd, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(fstatfs64, [](FEXCore::Core::CpuStateFrame* Frame, int fd, size_t sz, struct statfs64_32* buf) -> uint64_t {
    if (sz != sizeof(struct statfs64_32)) {
      return -EINVAL;
    }

    struct statfs64 host_stat;
    uint64_t Result = ::fstatfs64(fd, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(statfs64, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, size_t sz, struct statfs64_32* buf) -> uint64_t {
    if (sz != sizeof(struct statfs64_32)) {
      return -EINVAL;
    }

    struct statfs host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Statfs(path, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }

    SYSCALL_ERRNO();
  });

  // x86 32-bit fcntl syscall has a historical quirk that it uses the same handler as fcntl64
  // This is in direct opposition to all other 32-bit architectures that use the compat_fcntl handler
  // This quirk goes back to the start of the Linux 2.6.12-rc2 git history. Seeing history before
  // that point to see when this quirk happened would be difficult
  //
  // For more reference, the compat_fcntl handler blocks a few commands:
  // - F_GETLK64
  // - F_SETLK64
  // - F_SETLKW64
  // - F_OFD_GETLK
  // - F_OFD_SETLK
  // - F_OFD_SETLKW

  REGISTER_SYSCALL_IMPL_X32(fcntl, fcntl32Handler);
  REGISTER_SYSCALL_IMPL_X32(fcntl64, fcntlHandler);

  REGISTER_SYSCALL_IMPL_X32(dup, [](FEXCore::Core::CpuStateFrame* Frame, int oldfd) -> uint64_t {
    uint64_t Result = ::dup(oldfd);
    if (Result != -1) {
      FEX::HLE::_SyscallHandler->FM.OnDupFD(oldfd, static_cast<int>(Result));
      CheckAndAddFDDuplication(Frame, oldfd, Result);
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(dup2, [](FEXCore::Core::CpuStateFrame* Frame, int oldfd, int newfd) -> uint64_t {
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Dup2(oldfd, newfd);
    if (Result != -1) {
      CheckAndAddFDDuplication(Frame, oldfd, newfd);
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(
    preadv, [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec32* iov, uint32_t iovcnt, uint32_t pos_low, uint32_t pos_high) -> uint64_t {
      fextl::vector<iovec> Host_iovec;
      if (const int32_t Err = CopyGuestIovec32(iov, iovcnt, Host_iovec); Err != 0) {
        return static_cast<uint64_t>(Err);
      }
      const unsigned long HostOffset = FEXCore::Utils::FDSelect::Pack64BitSyscallOffset(pos_low, pos_high);
      const off_t Offset = static_cast<off_t>(HostOffset);
      if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsPreadv(fd, Host_iovec.data(), iovcnt, Offset)) {
        return static_cast<uint64_t>(*Res);
      }

      uint64_t Result = ::syscall(SYSCALL_DEF(preadv), fd, Host_iovec.data(), iovcnt, HostOffset, 0UL);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(
    pwritev, [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec32* iov, uint32_t iovcnt, uint32_t pos_low, uint32_t pos_high) -> uint64_t {
      fextl::vector<iovec> Host_iovec;
      if (const int32_t Err = CopyGuestIovec32(iov, iovcnt, Host_iovec); Err != 0) {
        return static_cast<uint64_t>(Err);
      }
      const unsigned long HostOffset = FEXCore::Utils::FDSelect::Pack64BitSyscallOffset(pos_low, pos_high);

      uint64_t Result = ::syscall(SYSCALL_DEF(pwritev), fd, Host_iovec.data(), iovcnt, HostOffset, 0UL);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(process_vm_readv,
                            [](FEXCore::Core::CpuStateFrame* Frame, pid_t pid, const struct iovec32* local_iov, unsigned long liovcnt,
                               const struct iovec32* remote_iov, unsigned long riovcnt, unsigned long flags) -> uint64_t {
                              fextl::vector<iovec> Host_local_iovec;
                              if (const int32_t Err = CopyGuestIovec32(local_iov, liovcnt, Host_local_iovec); Err != 0) {
                                return static_cast<uint64_t>(Err);
                              }
                              fextl::vector<iovec> Host_remote_iovec;
                              if (const int32_t Err = CopyGuestIovec32(remote_iov, riovcnt, Host_remote_iovec); Err != 0) {
                                return static_cast<uint64_t>(Err);
                              }

                              uint64_t Result =
                                ::process_vm_readv(pid, Host_local_iovec.data(), liovcnt, Host_remote_iovec.data(), riovcnt, flags);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(process_vm_writev,
                            [](FEXCore::Core::CpuStateFrame* Frame, pid_t pid, const struct iovec32* local_iov, unsigned long liovcnt,
                               const struct iovec32* remote_iov, unsigned long riovcnt, unsigned long flags) -> uint64_t {
                              fextl::vector<iovec> Host_local_iovec;
                              if (const int32_t Err = CopyGuestIovec32(local_iov, liovcnt, Host_local_iovec); Err != 0) {
                                return static_cast<uint64_t>(Err);
                              }
                              fextl::vector<iovec> Host_remote_iovec;
                              if (const int32_t Err = CopyGuestIovec32(remote_iov, riovcnt, Host_remote_iovec); Err != 0) {
                                return static_cast<uint64_t>(Err);
                              }

                              uint64_t Result =
                                ::process_vm_writev(pid, Host_local_iovec.data(), liovcnt, Host_remote_iovec.data(), riovcnt, flags);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(preadv2,
                            [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec32* iov, uint32_t iovcnt, uint32_t pos_low,
                               uint32_t pos_high, int flags) -> uint64_t {
                              fextl::vector<iovec> Host_iovec;
                              if (const int32_t Err = CopyGuestIovec32(iov, iovcnt, Host_iovec); Err != 0) {
                                return static_cast<uint64_t>(Err);
                              }
                              const unsigned long HostOffset = FEXCore::Utils::FDSelect::Pack64BitSyscallOffset(pos_low, pos_high);
                              const off_t Offset = static_cast<off_t>(HostOffset);
                              if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsPreadv2(
                                    fd, Host_iovec.data(), iovcnt, Offset, flags)) {
                                return static_cast<uint64_t>(*Res);
                              }

                              uint64_t Result = ::syscall(SYSCALL_DEF(preadv2), fd, Host_iovec.data(), iovcnt, HostOffset, 0UL, flags);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(pwritev2,
                            [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec32* iov, uint32_t iovcnt, uint32_t pos_low,
                               uint32_t pos_high, int flags) -> uint64_t {
                              fextl::vector<iovec> Host_iovec;
                              if (const int32_t Err = CopyGuestIovec32(iov, iovcnt, Host_iovec); Err != 0) {
                                return static_cast<uint64_t>(Err);
                              }
                              const unsigned long HostOffset = FEXCore::Utils::FDSelect::Pack64BitSyscallOffset(pos_low, pos_high);

                              uint64_t Result = ::syscall(SYSCALL_DEF(pwritev2), fd, Host_iovec.data(), iovcnt, HostOffset, 0UL, flags);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(fstatat_64, [](FEXCore::Core::CpuStateFrame* Frame, int dirfd, const char* pathname, stat64_32* buf, int flag) -> uint64_t {
    struct stat64 host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.NewFSStatAt64(dirfd, pathname, &host_stat, flag);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(ioctl, ioctl32);

  REGISTER_SYSCALL_IMPL_X32(getdents, [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* dirp, uint32_t count) -> uint64_t {
    return GetDentsEmulation<true>(fd, reinterpret_cast<FEX::HLE::x32::linux_dirent_32*>(dirp), count);
  });

  REGISTER_SYSCALL_IMPL_X32(getdents64, [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* dirp, uint32_t count) -> uint64_t {
    uint64_t Result = ::syscall(SYSCALL_DEF(getdents64), static_cast<uint64_t>(fd), dirp, static_cast<uint64_t>(count));
    if (Result != -1) {
      // Walk each offset
      // if we are passing the full d_off to the 32bit application then it seems to break things?
      for (size_t i = 0, num = 0; i < Result; ++num) {
        linux_dirent_64* Incoming = (linux_dirent_64*)(reinterpret_cast<uint64_t>(dirp) + i);
        Incoming->d_off = num;
        if (FEX::HLE::_SyscallHandler->FM.IsProtectedFile(fd, Incoming->d_name)) {
          Result -= Incoming->d_reclen;
          memmove(Incoming, (linux_dirent_64*)(reinterpret_cast<uint64_t>(Incoming) + Incoming->d_reclen), Result - i);
          continue;
        }
        i += Incoming->d_reclen;
      }
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(select, [](FEXCore::Core::CpuStateFrame* Frame, compat_select_args* arg) -> uint64_t {
    struct SelectArgsSnapshot {
      int nfds;
      uint32_t readfds;
      uint32_t writefds;
      uint32_t exceptfds;
      uint32_t timeout;
    };
    static_assert(sizeof(SelectArgsSnapshot) == sizeof(compat_select_args));
    SelectArgsSnapshot Args {};
    if (!FaultSafeCopyFromUser(&Args, arg, sizeof(Args))) {
      return -EFAULT;
    }
    return selectHandler(Frame, Args.nfds, reinterpret_cast<fd_set32*>(static_cast<uintptr_t>(Args.readfds)),
                         reinterpret_cast<fd_set32*>(static_cast<uintptr_t>(Args.writefds)),
                         reinterpret_cast<fd_set32*>(static_cast<uintptr_t>(Args.exceptfds)),
                         reinterpret_cast<struct timeval32*>(static_cast<uintptr_t>(Args.timeout)));
  });

  REGISTER_SYSCALL_IMPL_X32(_newselect, selectHandler);

  REGISTER_SYSCALL_IMPL_X32(pselect6,
                            [](FEXCore::Core::CpuStateFrame* Frame, int nfds, fd_set32* readfds, fd_set32* writefds, fd_set32* exceptfds,
                               timespec32* timeout, compat_ptr<sigset_argpack32> sigmaskpack) -> uint64_t {
                              struct timespec tp64 {};
                              struct timespec* tp_ptr = nullptr;
                              if (timeout) {
                                struct timespec32 ts32 {};
                                if (!FaultSafeCopyFromUser(&ts32, timeout, sizeof(ts32))) {
                                  return -EFAULT;
                                }
                                tp64 = ts32;
                                tp_ptr = &tp64;
                              }

                              const int64_t Result = RunPSelect32(nfds, readfds, writefds, exceptfds, tp_ptr, sigmaskpack);
                              if (timeout && (Result >= 0 || Result == -EINTR)) {
                                struct timespec32 RemTS32 {};
                                RemTS32 = tp64;
                                // Write to user memory can fail if timeout is read-only; kernel ignores this.
                                (void)FaultSafeCopyToUser(timeout, &RemTS32, sizeof(RemTS32));
                              }
                              return static_cast<uint64_t>(Result);
                            });

  REGISTER_SYSCALL_IMPL_X32(
    fadvise64, [](FEXCore::Core::CpuStateFrame* Frame, int32_t fd, uint32_t offset_low, uint32_t offset_high, uint32_t len, int advice) -> uint64_t {
      uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
      uint64_t Result = ::syscall(SYSCALL_DEF(fadvise64), fd, Offset, static_cast<uint64_t>(len), advice);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(fadvise64_64,
                            [](FEXCore::Core::CpuStateFrame* Frame, int32_t fd, uint32_t offset_low, uint32_t offset_high, uint32_t len_low,
                               uint32_t len_high, int advice) -> uint64_t {
                              uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
                              uint64_t Len = (uint64_t(len_high) << 32) | len_low;
                              uint64_t Result = ::syscall(SYSCALL_DEF(fadvise64), fd, Offset, Len, advice);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(timerfd_settime,
                            [](FEXCore::Core::CpuStateFrame* Frame, int fd, int flags, const FEX::HLE::x32::old_itimerspec32* new_value,
                               FEX::HLE::x32::old_itimerspec32* old_value) -> uint64_t {
                              SYSCALL_EFAULT_IF_NULL(new_value);
                              FaultSafeUserMemAccess::VerifyIsReadable(new_value, sizeof(*new_value));

                              struct itimerspec new_value_host {};
                              struct itimerspec old_value_host {};
                              struct itimerspec* old_value_host_p {};

                              new_value_host = *new_value;
                              if (old_value) {
                                old_value_host_p = &old_value_host;
                              }

                              // Flags don't need remapped
                              uint64_t Result = ::timerfd_settime(fd, flags, &new_value_host, old_value_host_p);

                              if (Result != -1 && old_value) {
                                FaultSafeUserMemAccess::VerifyIsWritable(old_value, sizeof(*old_value));
                                *old_value = old_value_host;
                              }
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(timerfd_gettime, [](FEXCore::Core::CpuStateFrame* Frame, int fd, FEX::HLE::x32::old_itimerspec32* curr_value) -> uint64_t {
    struct itimerspec Host {};

    uint64_t Result = ::timerfd_gettime(fd, &Host);

    if (Result != -1) {
      FaultSafeUserMemAccess::VerifyIsWritable(curr_value, sizeof(*curr_value));
      *curr_value = Host;
    }

    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(pselect6_time64,
                            [](FEXCore::Core::CpuStateFrame* Frame, int nfds, fd_set32* readfds, fd_set32* writefds, fd_set32* exceptfds,
                               struct timespec* timeout, compat_ptr<sigset_argpack32> sigmaskpack) -> uint64_t {
                              struct timespec tp64 {};
                              struct timespec* tp_ptr = nullptr;
                              if (timeout) {
                                if (!FaultSafeCopyFromUser(&tp64, timeout, sizeof(tp64))) {
                                  return -EFAULT;
                                }
                                // Padding for the program, see GuestTimes64
                                tp64.tv_nsec = static_cast<uint32_t>(tp64.tv_nsec);
                                tp_ptr = &tp64;
                              }

                              const int64_t Result = RunPSelect32(nfds, readfds, writefds, exceptfds, tp_ptr, sigmaskpack);
                              if (timeout && (Result >= 0 || Result == -EINTR)) {
                                // Write to user memory can fail if timeout is read-only; kernel ignores this.
                                (void)FaultSafeCopyToUser(timeout, &tp64, sizeof(tp64));
                              }
                              return static_cast<uint64_t>(Result);
                            });

  REGISTER_SYSCALL_IMPL_X32(sendfile, [](FEXCore::Core::CpuStateFrame* Frame, int out_fd, int in_fd, compat_off_t* offset, size_t count) -> uint64_t {
    static_assert(sizeof(compat_off_t) == sizeof(int32_t));
    off_t Local {};
    off_t* Local_p {};
    size_t EffectiveCount = count;
    if (offset) {
      int32_t GuestOffset {};
      if (!FaultSafeCopyFromUser(&GuestOffset, offset, sizeof(GuestOffset))) {
        return -EFAULT;
      }
      if (const int32_t Err = FEXCore::Utils::X32FDIOFS::ClampSendfile32Count(GuestOffset, count, EffectiveCount); Err != 0) {
        return static_cast<uint64_t>(Err);
      }
      Local = GuestOffset;
      Local_p = &Local;
    }
    uint64_t Result = ::sendfile(out_fd, in_fd, Local_p, EffectiveCount);
    if (Result != -1 && offset) {
      int32_t UpdatedGuestOffset {};
      if (const int32_t Err = FEXCore::Utils::X32FDIOFS::CheckSendfile32ResultOffset(Local, UpdatedGuestOffset); Err != 0) {
        return static_cast<uint64_t>(Err);
      }
      if (!FaultSafeCopyToUser(offset, &UpdatedGuestOffset, sizeof(UpdatedGuestOffset))) {
        return -EFAULT;
      }
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(
    pread_64, [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* buf, uint32_t count, uint32_t offset_low, uint32_t offset_high) -> uint64_t {
      off_t Offset = static_cast<off_t>((uint64_t(offset_high) << 32) | offset_low);
      if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsPread64(fd, buf, count, Offset)) {
        return static_cast<uint64_t>(*Res);
      }
      uint64_t Result = ::pread64(fd, buf, count, Offset);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(
    pwrite_64, [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* buf, uint32_t count, uint32_t offset_low, uint32_t offset_high) -> uint64_t {
      uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
      uint64_t Result = ::pwrite64(fd, buf, count, Offset);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(
    readahead, [](FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t offset_low, uint32_t offset_high, size_t count) -> uint64_t {
      uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
      uint64_t Result = ::readahead(fd, Offset, count);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(sync_file_range,
                            [](FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t offset_low, uint32_t offset_high, uint32_t len_low,
                               uint32_t len_high, unsigned int flags) -> uint64_t {
                              // Flags don't need remapped
                              uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
                              uint64_t Len = (uint64_t(len_high) << 32) | len_low;

                              uint64_t Result = ::syscall(SYSCALL_DEF(sync_file_range), fd, Offset, Len, flags);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(fallocate,
                            [](FEXCore::Core::CpuStateFrame* Frame, int fd, int mode, uint32_t offset_low, uint32_t offset_high,
                               uint32_t len_low, uint32_t len_high) -> uint64_t {
                              uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
                              uint64_t Len = (uint64_t(len_high) << 32) | len_low;

                              uint64_t Result = ::fallocate(fd, mode, Offset, Len);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(fanotify_mark,
                            [](FEXCore::Core::CpuStateFrame* Frame, int fanotify_fd, uint32_t flags, uint32_t mask_low, uint32_t mask_high,
                               int dirfd, const char* pathname) -> uint64_t {
                              uint64_t Mask = (uint64_t(mask_high) << 32) | mask_low;
                              uint64_t Result = ::syscall(SYSCALL_DEF(fanotify_mark), fanotify_fd, flags, Mask, dirfd, pathname);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(
    vmsplice, [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec32* iov, unsigned long nr_segs, unsigned int flags) -> uint64_t {
      fextl::vector<iovec> Host_iovec;
      if (const int32_t Err = CopyGuestIovec32(iov, nr_segs, Host_iovec); Err != 0) {
        return static_cast<uint64_t>(Err);
      }
      uint64_t Result = ::vmsplice(fd, Host_iovec.data(), nr_segs, flags);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(truncate, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, compat_off_t length) -> uint64_t {
    uint64_t Result = ::syscall(SYSCALL_DEF(truncate), path, static_cast<int64_t>(static_cast<int32_t>(length)));
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(ftruncate, [](FEXCore::Core::CpuStateFrame* Frame, int fd, compat_off_t length) -> uint64_t {
    uint64_t Result = ::syscall(SYSCALL_DEF(ftruncate), fd, static_cast<int64_t>(static_cast<int32_t>(length)));
    SYSCALL_ERRNO();
  });
}
} // namespace FEX::HLE::x32
