// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-64
$end_info$
*/

#include "LinuxSyscalls/FileManagement.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/TemporarySigMask.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/Types.h"

#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/FDSelectCompat.h>
#include <FEXCore/Utils/MathUtils.h>

#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/sendfile.h>
#include <sys/timerfd.h>
#include <syscall.h>
#include <time.h>
#include <unistd.h>

namespace FEX::HLE::x64 {
void RegisterFD(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X64(
    select, [](FEXCore::Core::CpuStateFrame* Frame, int nfds, fd_set* readfds, fd_set* writefds, fd_set* exceptfds, struct timeval* timeout) -> uint64_t {
      if (nfds < 0) {
        return -EINVAL;
      }
      struct timespec ts64 {};
      struct timespec* ts_ptr = nullptr;
      if (timeout) {
        struct timeval tv64 {};
        if (!FaultSafeUserMemAccess::TryCopyFromUser(&tv64, timeout, sizeof(tv64))) {
          return -EFAULT;
        }
        if (!FEXCore::Utils::FDSelect::TimevalToTimespec(tv64, ts64)) {
          return -EINVAL;
        }
        ts_ptr = &ts64;
      }
      // Pass nfds and user fd_set pointers directly to raw SYS_pselect6 so the kernel
      // clamps nfds against fdt->max_fds and returns -EFAULT safely without over-probing
      // up to 256 MiB for callers like select(INT_MAX, &small_fd_set, ...).
      const long Result = ::syscall(SYSCALL_DEF(pselect6), nfds, readfds, writefds, exceptfds, ts_ptr, nullptr);
      if (Result == -1) {
        const int SavedErrno = errno;
        if (timeout && SavedErrno == EINTR) {
          struct timeval RemTV {};
          RemTV.tv_sec = ts64.tv_sec;
          RemTV.tv_usec = ts64.tv_nsec / 1'000;
          // Write to user memory can fail if timeout is read-only; kernel ignores this.
          (void)FaultSafeUserMemAccess::TryCopyToUser(timeout, &RemTV, sizeof(RemTV));
        }
        return -SavedErrno;
      }
      if (timeout) {
        struct timeval RemTV {};
        RemTV.tv_sec = ts64.tv_sec;
        RemTV.tv_usec = ts64.tv_nsec / 1'000;
        (void)FaultSafeUserMemAccess::TryCopyToUser(timeout, &RemTV, sizeof(RemTV));
      }
      return static_cast<uint64_t>(Result);
    });

  REGISTER_SYSCALL_IMPL_X64(ppoll,
                            [](FEXCore::Core::CpuStateFrame* Frame, struct pollfd* fds, nfds_t nfds, struct timespec* timeout,
                               const uint64_t* sigmask, size_t sigsetsize) -> uint64_t {
                              const int64_t Result =
                                SyscallWithTemporarySigMask(Frame, sigmask, sigsetsize, [&](const uint64_t* Mask, size_t Size) {
                                  return ::syscall(SYSCALL_DEF(ppoll), fds, nfds, timeout, Mask, Size);
                                });
                              SYSCALL_ERRNO();
                            });

  struct SigSetArgPack {
    const uint64_t* SigSet;
    size_t Size;
  };
  REGISTER_SYSCALL_IMPL_X64(pselect6,
                            [](FEXCore::Core::CpuStateFrame* Frame, int nfds, fd_set* readfds, fd_set* writefds, fd_set* exceptfds,
                               struct timespec* timeout, const SigSetArgPack* sigmaskpack) -> uint64_t {
                              SigSetArgPack Pack {};
                              if (sigmaskpack && !FaultSafeUserMemAccess::TryCopyFromUser(&Pack, sigmaskpack, sizeof(Pack))) {
                                return -EFAULT;
                              }
                              const int64_t Result =
                                SyscallWithTemporarySigMask(Frame, Pack.SigSet, Pack.Size, [&](const uint64_t* Mask, size_t Size) {
                                  const SigSetArgPack HostPack {Mask, Size};
                                  return ::syscall(SYSCALL_DEF(pselect6), nfds, readfds, writefds, exceptfds, timeout, &HostPack);
                                });
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X64(fcntl, [](FEXCore::Core::CpuStateFrame* Frame, int fd, int cmd, uint64_t arg) -> uint64_t {
    uint64_t Result {};
    switch (cmd) {
    case F_GETFL:
      Result = ::fcntl(fd, cmd, arg);
      if (Result != -1) {
        Result = FEX::HLE::RemapToX86Flags(Result);
      }
      break;
    case F_SETFL: Result = ::fcntl(fd, cmd, FEX::HLE::RemapFromX86Flags(arg)); break;
    case F_DUPFD:
    case F_DUPFD_CLOEXEC:
      Result = ::fcntl(fd, cmd, arg);
      if (Result != -1ULL) {
        FEX::HLE::_SyscallHandler->FM.OnDupFD(fd, static_cast<int>(Result));
      }
      break;
    default: Result = ::fcntl(fd, cmd, arg); break;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X64(
    futimesat, [](FEXCore::Core::CpuStateFrame* Frame, int dirfd, const char* pathname, const struct timeval times[2]) -> uint64_t {
      return FEX::HLE::futimesat_compat<timeval>(dirfd, pathname, times);
    });

  REGISTER_SYSCALL_IMPL_X64(stat, [](FEXCore::Core::CpuStateFrame* Frame, const char* pathname, FEX::HLE::x64::guest_stat* buf) -> uint64_t {
    SYSCALL_EFAULT_IF_NULL(pathname);
    FaultSafeUserMemAccess::VerifyIsStringReadableMaxSize(pathname, PATH_MAX);
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Stat(pathname, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X64(fstat, [](FEXCore::Core::CpuStateFrame* Frame, int fd, FEX::HLE::x64::guest_stat* buf) -> uint64_t {
    struct stat host_stat;
    uint64_t Result = ::fstat(fd, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X64(lstat, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, FEX::HLE::x64::guest_stat* buf) -> uint64_t {
    SYSCALL_EFAULT_IF_NULL(path);
    FaultSafeUserMemAccess::VerifyIsStringReadableMaxSize(path, PATH_MAX);
    struct stat host_stat;
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Lstat(path, &host_stat);
    if (Result != -1) {
      SYSCALL_EFAULT_IF_NULL(buf);
      FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
      *buf = host_stat;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X64(
    newfstatat, [](FEXCore::Core::CpuStateFrame* Frame, int dirfd, const char* pathname, FEX::HLE::x64::guest_stat* buf, int flag) -> uint64_t {
      SYSCALL_EFAULT_IF_NULL(pathname);
      FaultSafeUserMemAccess::VerifyIsStringReadableMaxSize(pathname, PATH_MAX);
      struct stat host_stat;
      uint64_t Result = FEX::HLE::_SyscallHandler->FM.NewFSStatAt(dirfd, pathname, &host_stat, flag);
      if (Result != -1) {
        SYSCALL_EFAULT_IF_NULL(buf);
        FaultSafeUserMemAccess::VerifyIsWritable(buf, sizeof(*buf));
        *buf = host_stat;
      }
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X64(getdents, [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* dirp, uint32_t count) -> uint64_t {
    return GetDentsEmulation<false>(fd, reinterpret_cast<FEX::HLE::x64::linux_dirent*>(dirp), count);
  });

  REGISTER_SYSCALL_IMPL_X64(getdents64, [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* dirp, uint32_t count) -> uint64_t {
    uint64_t Result = ::syscall(SYSCALL_DEF(getdents64), static_cast<uint64_t>(fd), dirp, static_cast<uint64_t>(count));
    if (Result != -1) {
      // Check for and hide the RootFS FD
      for (size_t i = 0; i < Result;) {
        linux_dirent_64* Incoming = (linux_dirent_64*)(reinterpret_cast<uint64_t>(dirp) + i);
        if (FEX::HLE::_SyscallHandler->FM.IsProtectedFile(fd, Incoming->d_ino)) {
          Result -= Incoming->d_reclen;
          memmove(Incoming, (linux_dirent_64*)(reinterpret_cast<uint64_t>(Incoming) + Incoming->d_reclen), Result - i);
          continue;
        }
        i += Incoming->d_reclen;
      }
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X64(dup2, [](FEXCore::Core::CpuStateFrame* Frame, int oldfd, int newfd) -> uint64_t {
    uint64_t Result = ::dup2(oldfd, newfd);
    if (Result != -1ULL) {
      FEX::HLE::_SyscallHandler->FM.OnDupFD(oldfd, newfd);
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X64(statfs, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, struct statfs* buf) -> uint64_t {
    SYSCALL_EFAULT_IF_NULL(path);
    FaultSafeUserMemAccess::VerifyIsStringReadableMaxSize(path, PATH_MAX);
    uint64_t Result = FEX::HLE::_SyscallHandler->FM.Statfs(path, buf);
    SYSCALL_ERRNO();
  });
}
} // namespace FEX::HLE::x64
