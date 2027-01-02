// SPDX-License-Identifier: MIT
/*
$info$
meta: LinuxSyscalls|syscalls-shared ~ Syscall implementations shared between x86 and x86-64
tags: LinuxSyscalls|syscalls-shared
$end_info$
*/

#include "LinuxSyscalls/Arm64/SyscallsEnum.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"

#include <FEXCore/Utils/X32ThreadSignalTimeHelpers.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <errno.h>
#include <limits.h>
#include <linux/io_uring.h>
#include <linux/perf_event.h>
#include <linux/userfaultfd.h>
#include <stdint.h>
#include <sys/epoll.h>
#include <thread>
#include <unistd.h>

namespace FEX::HLE {
template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough0(FEXCore::Core::CpuStateFrame* Frame) {
  return LastSyscallRaw(Frame, syscall_num);
}

template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough1(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1) {
  return LastSyscallRaw(Frame, syscall_num, arg1);
}

template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough2(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2) {
  return LastSyscallRaw(Frame, syscall_num, arg1, arg2);
}

template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough3(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2, uint64_t arg3) {
  return LastSyscallRaw(Frame, syscall_num, arg1, arg2, arg3);
}

template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough4(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2, uint64_t arg3, uint64_t arg4) {
  return LastSyscallRaw(Frame, syscall_num, arg1, arg2, arg3, arg4);
}

template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough5(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2, uint64_t arg3, uint64_t arg4, uint64_t arg5) {
  return LastSyscallRaw(Frame, syscall_num, arg1, arg2, arg3, arg4, arg5);
}

template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough6(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2, uint64_t arg3, uint64_t arg4, uint64_t arg5,
                             uint64_t arg6) {
  return LastSyscallRaw(Frame, syscall_num, arg1, arg2, arg3, arg4, arg5, arg6);
}

template<int syscall_num>
requires (syscall_num != -1)
uint64_t SyscallPassthrough7(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2, uint64_t arg3, uint64_t arg4, uint64_t arg5,
                             uint64_t arg6, uint64_t arg7) {
  return LastSyscallRaw(Frame, syscall_num, arg1, arg2, arg3, arg4, arg5, arg6, arg7);
}

#ifdef ARCHITECTURE_arm64
// Opcodes that x86-64 guests can't use, see below.
constexpr static std::array<uint32_t, 4> RefusedIOUringOps = {IORING_OP_EPOLL_CTL, IORING_OP_EPOLL_WAIT, IORING_OP_URING_CMD, IORING_OP_URING_CMD128};

// io_uring for x86-64 guests. The queues are guest memory the kernel reads directly, so FEX can't rewrite
// requests. Every opcode's arguments have the same layout on x86-64 and arm64 except the epoll ones (x86's epoll_event
// is a 12-byte packed struct, 16 bytes elsewhere) and URING_CMD (driver-defined payloads FEX can't know). So each ring
// is created disabled, restricted to every other opcode, then enabled: a forbidden request completes with -EACCES
// instead of corrupting data. A guest that registers its own restrictions gets -EBUSY (one restriction set per ring).
static uint64_t IOUringSetupRestricted(FEXCore::Core::CpuStateFrame* Frame, uint32_t entries, io_uring_params* guest_params) {
  io_uring_params params;
  if (FaultSafeUserMemAccess::CopyFromUser(&params, guest_params, sizeof(params)) == EFAULT) {
    return -EFAULT;
  }
  const uint32_t guest_flags = params.flags;
  if (guest_flags & IORING_SETUP_REGISTERED_FD_ONLY) {
    // No file descriptor comes back to restrict the ring through.
    return -EINVAL;
  }
  params.flags |= IORING_SETUP_R_DISABLED;
  const int fd = ::syscall(SYSCALL_DEF(io_uring_setup), entries, &params);
  if (fd < 0) {
    return -errno;
  }

  // The running kernel may know fewer opcodes than these headers: ask it, it refuses restrictions past its last.
  uint32_t sqe_ops = IORING_OP_LAST;
  alignas(io_uring_probe) std::array<uint8_t, sizeof(io_uring_probe) + 256 * sizeof(io_uring_probe_op)> probe {};
  if (::syscall(SYSCALL_DEF(io_uring_register), fd, IORING_REGISTER_PROBE, probe.data(), 256) == 0) {
    sqe_ops = std::min<uint32_t>(sqe_ops, reinterpret_cast<io_uring_probe*>(probe.data())->last_op + 1);
  }

  int result = -1;
  for (uint32_t register_ops = IORING_REGISTER_LAST; register_ops > 0 && result != 0; --register_ops) {
    std::array<io_uring_restriction, 2 * 256 + 1> res {};
    uint32_t n = 0;
    for (uint32_t op = 0; op < register_ops; ++op) {
      res[n].opcode = IORING_RESTRICTION_REGISTER_OP;
      res[n++].register_op = op;
    }
    for (uint32_t op = 0; op < sqe_ops; ++op) {
      if (std::ranges::find(RefusedIOUringOps, op) != RefusedIOUringOps.end()) {
        continue;
      }
      res[n].opcode = IORING_RESTRICTION_SQE_OP;
      res[n++].sqe_op = op;
    }
    res[n].opcode = IORING_RESTRICTION_SQE_FLAGS_ALLOWED;
    res[n++].sqe_flags = 0xff;
    result = ::syscall(SYSCALL_DEF(io_uring_register), fd, IORING_REGISTER_RESTRICTIONS, res.data(), n);
    if (result != 0 && errno != EINVAL) {
      break;
    }
  }
  if (result != 0 || (!(guest_flags & IORING_SETUP_R_DISABLED) &&
                      ::syscall(SYSCALL_DEF(io_uring_register), fd, IORING_REGISTER_ENABLE_RINGS, nullptr, 0) != 0)) {
    const int err = errno;
    close(fd);
    return -err;
  }

  params.flags = guest_flags;
  // libuv since 1.45 (Node.js has it) takes this feature as its sign for a new enough kernel. It then sends its epoll_ctl
  // calls through the ring and calls abort() if one is refused. Without the feature it closes the ring and uses epoll_ctl.
  params.features &= ~IORING_FEAT_RSRC_TAGS;
  if (FaultSafeUserMemAccess::CopyToUser(guest_params, &params, sizeof(params)) == EFAULT) {
    close(fd);
    return -EFAULT;
  }
  return fd;
}

// The probe tells a guest which opcodes it can use: leave out the ones that its rings refuse.
static uint64_t IOUringRegister(FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t opcode, void* arg, uint32_t nr_args) {
  const uint64_t Result = ::syscall(SYSCALL_DEF(io_uring_register), fd, opcode, arg, nr_args);
  if (Result == 0 && (opcode & ~IORING_REGISTER_USE_REGISTERED_RING) == IORING_REGISTER_PROBE) {
    auto* guest_probe = reinterpret_cast<io_uring_probe*>(arg);
    decltype(guest_probe->ops_len) ops_len;
    if (FaultSafeUserMemAccess::CopyFromUser(&ops_len, &guest_probe->ops_len, sizeof(ops_len)) == EFAULT) {
      return -EFAULT;
    }
    for (const uint32_t op : RefusedIOUringOps) {
      if (op >= ops_len) {
        continue;
      }
      auto* guest_flags = &guest_probe->ops[op].flags;
      uint16_t flags;
      if (FaultSafeUserMemAccess::CopyFromUser(&flags, guest_flags, sizeof(flags)) == EFAULT) {
        return -EFAULT;
      }
      flags &= ~IO_URING_OP_SUPPORTED;
      if (FaultSafeUserMemAccess::CopyToUser(guest_flags, &flags, sizeof(flags)) == EFAULT) {
        return -EFAULT;
      }
    }
  }
  SYSCALL_ERRNO();
}

// perf_event_open for x86-64 guests on arm64. struct perf_event_attr, perf_event_mmap_page, and
// PERF_EVENT_IOC_* share identical layout across x86-64 and arm64, except register/stack sampling
// modes (PERF_SAMPLE_REGS_USER, PERF_SAMPLE_REGS_INTR, PERF_SAMPLE_STACK_USER) whose register masks
// and sampled register/stack payloads are architecture-specific. Copy attr into a private buffer
// (avoiding TOCTOU), reject those modes with -EINVAL, and forward the validated copy to the kernel.
static uint64_t PerfEventOpenFiltered(FEXCore::Core::CpuStateFrame* Frame, perf_event_attr* guest_attr, pid_t pid, int cpu,
                                      int group_fd, unsigned long flags) {
  if (!guest_attr) {
    return -EFAULT;
  }

  uint32_t size {};
  if (FaultSafeUserMemAccess::CopyFromUser(&size, &guest_attr->size, sizeof(size)) == EFAULT) {
    return -EFAULT;
  }

  constexpr size_t X86PageSize = 4096;
  static_assert(PERF_ATTR_SIZE_VER0 <= X86PageSize);

  // Linux perf_copy_attr() rejects sizes outside [PERF_ATTR_SIZE_VER0, PAGE_SIZE] (except 0 -> VER0)
  // with -E2BIG and writes back the kernel's expected struct size into attr->size.
  if ((size != 0 && size < PERF_ATTR_SIZE_VER0) || size > X86PageSize) {
    // Always probe with size=1 (< PERF_ATTR_SIZE_VER0) so the kernel rejects immediately without
    // reading past probe (even on 16 KiB host kernels) and writes its expected struct size back.
    perf_event_attr probe {};
    probe.size = 1;
    const long rc = ::syscall(SYSCALL_DEF(perf_event_open), &probe, pid, cpu, group_fd, flags);
    if (rc < 0) {
      const int err = errno;
      if (err == E2BIG) {
        (void)FaultSafeUserMemAccess::CopyToUser(&guest_attr->size, &probe.size, sizeof(probe.size));
      }
      return -err;
    }
    close(static_cast<int>(rc));
    return -EINVAL;
  }

  const size_t copy_size = size == 0 ? PERF_ATTR_SIZE_VER0 : size;
  alignas(perf_event_attr) std::array<uint8_t, X86PageSize> attr_buf {};
  if (FaultSafeUserMemAccess::CopyFromUser(attr_buf.data(), guest_attr, copy_size) == EFAULT) {
    return -EFAULT;
  }
  // Pin size in the private copy to the validated value to avoid TOCTOU against concurrent guest writes.
  std::memcpy(attr_buf.data() + offsetof(perf_event_attr, size), &size, sizeof(size));

  const auto* attr = reinterpret_cast<const perf_event_attr*>(attr_buf.data());
  constexpr uint64_t UnsupportedSampleTypes = PERF_SAMPLE_REGS_USER | PERF_SAMPLE_REGS_INTR | PERF_SAMPLE_STACK_USER;
  if (attr->sample_type & UnsupportedSampleTypes) {
    return -EINVAL;
  }

  const long rc = ::syscall(SYSCALL_DEF(perf_event_open), attr_buf.data(), pid, cpu, group_fd, flags);
  if (rc < 0) {
    const int err = errno;
    if (err == E2BIG) {
      uint32_t kernel_size {};
      std::memcpy(&kernel_size, attr_buf.data() + offsetof(perf_event_attr, size), sizeof(kernel_size));
      (void)FaultSafeUserMemAccess::CopyToUser(&guest_attr->size, &kernel_size, sizeof(kernel_size));
    }
    return -err;
  }
  return static_cast<uint64_t>(rc);
}
#endif

// These change the rights of the thread that calls them, or its namespaces. FEXCore's own thread would keep the old ones, in the same
// memory as the guest, and with a second thread in the process the kernel refuses some of these calls.
template<int syscall_num>
static uint64_t RightsChange1(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1) {
  Frame->Thread->CTX->PrepareForRightsChange();
  return SyscallPassthrough1<syscall_num>(Frame, arg1);
}

template<int syscall_num>
static uint64_t RightsChange2(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2) {
  Frame->Thread->CTX->PrepareForRightsChange();
  return SyscallPassthrough2<syscall_num>(Frame, arg1, arg2);
}

template<int syscall_num>
static uint64_t RightsChange3(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2, uint64_t arg3) {
  Frame->Thread->CTX->PrepareForRightsChange();
  return SyscallPassthrough3<syscall_num>(Frame, arg1, arg2, arg3);
}

// unshare and setns fail with EINVAL for a user namespace while there is a second thread. One that has just ended can still count, as
// the kernel wakes up pthread_join a moment before it removes the thread.
template<typename F>
static uint64_t ChangeNamespace(FEXCore::Core::CpuStateFrame* Frame, F&& Syscall) {
  const bool ThreadEnded = Frame->Thread->CTX->PrepareForRightsChange();
  uint64_t Result = Syscall();
  for (int Try = 0; Try < 20 && ThreadEnded && Result == static_cast<uint64_t>(-EINVAL); ++Try) {
    std::this_thread::sleep_for(std::chrono::microseconds {500});
    Result = Syscall();
  }
  return Result;
}

static uint64_t Unshare(FEXCore::Core::CpuStateFrame* Frame, uint64_t flags) {
  return ChangeNamespace(Frame, [&] { return SyscallPassthrough1<SYSCALL_DEF(unshare)>(Frame, flags); });
}

static uint64_t SetNS(FEXCore::Core::CpuStateFrame* Frame, uint64_t fd, uint64_t nstype) {
  return ChangeNamespace(Frame, [&] { return SyscallPassthrough2<SYSCALL_DEF(setns)>(Frame, fd, nstype); });
}

// Conservatively exclude signal-sending syscalls from the NoFP direct-passthrough fast path
// so explicit signal dispatch stays on the C++ slow path.
constexpr int16_t DirectPassthroughNumber(int X64SyscallNumber, int Arm64SyscallNumber) {
  if (Arm64SyscallNumber < 0 || Arm64SyscallNumber >= FEX::HLE::Arm64::SYSCALL_Arm64_MAX) {
    return -1;
  }
  switch (X64SyscallNumber) {
  case FEX::HLE::x64::SYSCALL_x64_kill:
  case FEX::HLE::x64::SYSCALL_x64_tkill:
  case FEX::HLE::x64::SYSCALL_x64_tgkill:
  case FEX::HLE::x64::SYSCALL_x64_rt_sigqueueinfo:
  case FEX::HLE::x64::SYSCALL_x64_rt_tgsigqueueinfo:
  case FEX::HLE::x64::SYSCALL_x64_pidfd_send_signal: return -1;
  default: return static_cast<int16_t>(Arm64SyscallNumber);
  }
}

#define REGISTER_PASSTHROUGH_COMMON(name, nargs)                                                                                       \
  do {                                                                                                                                 \
    static_assert(FEX::HLE::x64::SYSCALL_x64_##name >= 0 && FEX::HLE::x64::SYSCALL_x64_##name < FEX::HLE::x64::SYSCALL_x64_MAX);       \
    static_assert(FEX::HLE::Arm64::SYSCALL_Arm64_##name >= 0 && FEX::HLE::Arm64::SYSCALL_Arm64_##name < FEX::HLE::Arm64::SYSCALL_Arm64_MAX); \
    FEX::HLE::x64::RegisterSyscall(Handler, FEX::HLE::x64::SYSCALL_x64_##name, #name, SyscallPassthrough##nargs<SYSCALL_DEF(name)>,    \
                                   DirectPassthroughNumber(FEX::HLE::x64::SYSCALL_x64_##name, FEX::HLE::Arm64::SYSCALL_Arm64_##name)); \
    FEX::HLE::x32::RegisterSyscall(Handler, FEX::HLE::x32::SYSCALL_x86_##name, #name, SyscallPassthrough##nargs<SYSCALL_DEF(name)>);   \
  } while (false)

#define REGISTER_PASSTHROUGH_X64(name, nargs)                                                                                          \
  do {                                                                                                                                 \
    static_assert(x64::SYSCALL_x64_##name >= 0 && x64::SYSCALL_x64_##name < x64::SYSCALL_x64_MAX);                                     \
    static_assert(FEX::HLE::Arm64::SYSCALL_Arm64_##name >= 0 && FEX::HLE::Arm64::SYSCALL_Arm64_##name < FEX::HLE::Arm64::SYSCALL_Arm64_MAX); \
    FEX::HLE::x64::RegisterSyscall(Handler, x64::SYSCALL_x64_##name, #name, SyscallPassthrough##nargs<SYSCALL_DEF(name)>,              \
                                   DirectPassthroughNumber(x64::SYSCALL_x64_##name, FEX::HLE::Arm64::SYSCALL_Arm64_##name));           \
  } while (false)

namespace x32 {
  static uint64_t ToRegister(const struct timespec* Time) {
    return reinterpret_cast<uint64_t>(Time);
  }

  static uint64_t FutexWaitV(FEXCore::Core::CpuStateFrame* Frame, uint64_t waiters, uint64_t count, uint64_t flags,
                             const struct timespec* timeout, uint64_t clock) {
    GuestTimes64 Timeout(timeout);
    return LastSyscallRaw(Frame, SYSCALL_DEF(futex_waitv), waiters, count, flags, ToRegister(Timeout.Get()), clock);
  }

  static uint64_t FutexWait(FEXCore::Core::CpuStateFrame* Frame, uint64_t uaddr, uint64_t val, uint64_t mask, uint64_t flags,
                            const struct timespec* timeout, uint64_t clock) {
    GuestTimes64 Timeout(timeout);
    return LastSyscallRaw(Frame, SYSCALL_DEF(futex_wait), uaddr, val, mask, flags, ToRegister(Timeout.Get()), clock);
  }
} // namespace x32

static void RegisterCommon(FEX::HLE::SyscallHandler* Handler) {
  auto ReadHandler = [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* buf, size_t count) -> uint64_t {
    if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsRead(fd, buf, count)) {
      return static_cast<uint64_t>(*Res);
    }
    return SyscallPassthrough3<SYSCALL_DEF(read)>(Frame, fd, reinterpret_cast<uint64_t>(buf), count);
  };
  FEX::HLE::x64::RegisterSyscall(Handler, FEX::HLE::x64::SYSCALL_x64_read, "read", ReadHandler,
                                 DirectPassthroughNumber(FEX::HLE::x64::SYSCALL_x64_read, FEX::HLE::Arm64::SYSCALL_Arm64_read));
  FEX::HLE::x32::RegisterSyscall(Handler, FEX::HLE::x32::SYSCALL_x86_read, "read", ReadHandler);
  REGISTER_PASSTHROUGH_COMMON(write, 3);
  auto Lseek64Handler = [](FEXCore::Core::CpuStateFrame* Frame, int fd, off_t offset, int whence) -> uint64_t {
    if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsLseek(fd, offset, whence)) {
      return static_cast<uint64_t>(*Res);
    }
    return SyscallPassthrough3<SYSCALL_DEF(lseek)>(Frame, fd, static_cast<uint64_t>(offset), whence);
  };
  auto Lseek32Handler = [](FEXCore::Core::CpuStateFrame* Frame, int fd, int32_t offset, int whence) -> uint64_t {
    const off_t SignedOffset = static_cast<off_t>(offset);
    if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsLseek(fd, SignedOffset, whence)) {
      return static_cast<uint64_t>(*Res);
    }
    return SyscallPassthrough3<SYSCALL_DEF(lseek)>(Frame, fd, static_cast<uint64_t>(SignedOffset), whence);
  };
  FEX::HLE::x64::RegisterSyscall(Handler, FEX::HLE::x64::SYSCALL_x64_lseek, "lseek", Lseek64Handler,
                                 DirectPassthroughNumber(FEX::HLE::x64::SYSCALL_x64_lseek, FEX::HLE::Arm64::SYSCALL_Arm64_lseek));
  FEX::HLE::x32::RegisterSyscall(Handler, FEX::HLE::x32::SYSCALL_x86_lseek, "lseek", Lseek32Handler);
  REGISTER_PASSTHROUGH_COMMON(sched_yield, 0);
  REGISTER_PASSTHROUGH_COMMON(msync, 3);
  REGISTER_PASSTHROUGH_COMMON(mincore, 3);
  REGISTER_PASSTHROUGH_COMMON(shmget, 3);
  REGISTER_PASSTHROUGH_COMMON(shmctl, 3);
  REGISTER_PASSTHROUGH_COMMON(getpid, 0);
  REGISTER_PASSTHROUGH_COMMON(socket, 3);
  REGISTER_PASSTHROUGH_COMMON(connect, 3);
  REGISTER_PASSTHROUGH_COMMON(sendto, 6);
  REGISTER_PASSTHROUGH_COMMON(recvfrom, 6);
  REGISTER_PASSTHROUGH_COMMON(shutdown, 2);
  REGISTER_PASSTHROUGH_COMMON(bind, 3);
  REGISTER_PASSTHROUGH_COMMON(listen, 2);
  REGISTER_PASSTHROUGH_COMMON(getsockname, 3);
  REGISTER_PASSTHROUGH_COMMON(getpeername, 3);
  REGISTER_PASSTHROUGH_COMMON(socketpair, 4);
  // Conservatively keep signal-sending syscall on the C++ slow path.
  REGISTER_SYSCALL_IMPL(kill, SyscallPassthrough2<SYSCALL_DEF(kill)>);
  REGISTER_PASSTHROUGH_COMMON(semget, 3);
  REGISTER_PASSTHROUGH_COMMON(msgget, 2);
  REGISTER_PASSTHROUGH_COMMON(msgsnd, 4);
  REGISTER_PASSTHROUGH_COMMON(msgrcv, 5);
  REGISTER_PASSTHROUGH_COMMON(msgctl, 3);
  REGISTER_PASSTHROUGH_COMMON(flock, 2);
  REGISTER_PASSTHROUGH_COMMON(fsync, 1);
  REGISTER_PASSTHROUGH_COMMON(fdatasync, 1);
  REGISTER_PASSTHROUGH_COMMON(getcwd, 2);
  REGISTER_PASSTHROUGH_COMMON(chdir, 1);
  REGISTER_PASSTHROUGH_COMMON(fchdir, 1);
  REGISTER_PASSTHROUGH_COMMON(fchmod, 2);
  REGISTER_PASSTHROUGH_X64(fchown, 3);
  REGISTER_PASSTHROUGH_COMMON(umask, 1);
  REGISTER_PASSTHROUGH_X64(getuid, 0);
  REGISTER_PASSTHROUGH_COMMON(syslog, 3);
  REGISTER_PASSTHROUGH_X64(getgid, 0);
  REGISTER_SYSCALL_IMPL_X64(setuid, RightsChange1<SYSCALL_DEF(setuid)>);
  REGISTER_SYSCALL_IMPL_X64(setgid, RightsChange1<SYSCALL_DEF(setgid)>);
  REGISTER_PASSTHROUGH_X64(geteuid, 0);
  REGISTER_PASSTHROUGH_X64(getegid, 0);
  // posix_spawn(POSIX_SPAWN_SETSID | POSIX_SPAWN_SETPGROUP) does setsid()
  // then setpgid(0, 0). The kernel returns EPERM because the process is
  // already a session leader, even when the requested group is already in
  // effect. glibc then _exit(127) and the parent can hang on a pipe whose
  // write end is still open in the parent.
  REGISTER_SYSCALL_IMPL(setpgid, [](FEXCore::Core::CpuStateFrame* Frame, uint64_t pid, uint64_t pgid) -> uint64_t {
    uint64_t Result = ::syscall(SYSCALL_DEF(setpgid), pid, pgid);
    if (Result == -1ULL && errno == EPERM) {
      const pid_t self = ::getpid();
      const pid_t target = (pid == 0) ? self : static_cast<pid_t>(pid);
      const pid_t want = (pgid == 0) ? target : static_cast<pid_t>(pgid);
      if (target == self && ::getpgrp() == want && ::getsid(0) == self) {
        return 0;
      }
      return -EPERM;
    }
    SYSCALL_ERRNO();
  });
  REGISTER_PASSTHROUGH_COMMON(getppid, 0);
  REGISTER_PASSTHROUGH_COMMON(setsid, 0);
  REGISTER_SYSCALL_IMPL_X64(setreuid, RightsChange2<SYSCALL_DEF(setreuid)>);
  REGISTER_SYSCALL_IMPL_X64(setregid, RightsChange2<SYSCALL_DEF(setregid)>);
  REGISTER_PASSTHROUGH_X64(getgroups, 2);
  REGISTER_SYSCALL_IMPL_X64(setgroups, RightsChange2<SYSCALL_DEF(setgroups)>);
  REGISTER_SYSCALL_IMPL_X64(setresuid, RightsChange3<SYSCALL_DEF(setresuid)>);
  REGISTER_PASSTHROUGH_X64(getresuid, 3);
  REGISTER_SYSCALL_IMPL_X64(setresgid, RightsChange3<SYSCALL_DEF(setresgid)>);
  REGISTER_PASSTHROUGH_X64(getresgid, 3);
  REGISTER_PASSTHROUGH_COMMON(getpgid, 1);
  REGISTER_SYSCALL_IMPL_X64(setfsuid, RightsChange1<SYSCALL_DEF(setfsuid)>);
  REGISTER_SYSCALL_IMPL_X64(setfsgid, RightsChange1<SYSCALL_DEF(setfsgid)>);
  REGISTER_PASSTHROUGH_COMMON(getsid, 1);
  REGISTER_PASSTHROUGH_COMMON(capget, 2);
  REGISTER_SYSCALL_IMPL(capset, RightsChange2<SYSCALL_DEF(capset)>);
  REGISTER_PASSTHROUGH_COMMON(getpriority, 2);
  REGISTER_PASSTHROUGH_COMMON(setpriority, 3);
  REGISTER_PASSTHROUGH_COMMON(sched_setparam, 2);
  REGISTER_PASSTHROUGH_COMMON(sched_getparam, 2);
  REGISTER_PASSTHROUGH_COMMON(sched_setscheduler, 3);
  REGISTER_PASSTHROUGH_COMMON(sched_getscheduler, 1);
  REGISTER_PASSTHROUGH_COMMON(sched_get_priority_max, 1);
  REGISTER_PASSTHROUGH_COMMON(sched_get_priority_min, 1);
  REGISTER_PASSTHROUGH_COMMON(mlock, 2);
  REGISTER_PASSTHROUGH_COMMON(munlock, 2);
  REGISTER_SYSCALL_IMPL(pivot_root, RightsChange2<SYSCALL_DEF(pivot_root)>);
  REGISTER_SYSCALL_IMPL(chroot, RightsChange1<SYSCALL_DEF(chroot)>);
  REGISTER_PASSTHROUGH_COMMON(sync, 0);
  REGISTER_PASSTHROUGH_COMMON(acct, 1);
  REGISTER_PASSTHROUGH_COMMON(mount, 5);
  REGISTER_PASSTHROUGH_COMMON(umount2, 2);
  REGISTER_PASSTHROUGH_COMMON(swapon, 2);
  REGISTER_PASSTHROUGH_COMMON(swapoff, 1);
  REGISTER_PASSTHROUGH_COMMON(gettid, 0);
  REGISTER_PASSTHROUGH_COMMON(fsetxattr, 5);
  REGISTER_PASSTHROUGH_COMMON(fgetxattr, 4);
  REGISTER_PASSTHROUGH_COMMON(flistxattr, 3);
  REGISTER_PASSTHROUGH_COMMON(fremovexattr, 2);
  // Conservatively keep signal-sending syscall on the C++ slow path.
  REGISTER_SYSCALL_IMPL(tkill, SyscallPassthrough2<SYSCALL_DEF(tkill)>);
  REGISTER_PASSTHROUGH_COMMON(sched_setaffinity, 3);
  REGISTER_PASSTHROUGH_COMMON(sched_getaffinity, 3);
  REGISTER_PASSTHROUGH_COMMON(remap_file_pages, 5);
  REGISTER_PASSTHROUGH_COMMON(timer_getoverrun, 1);
  REGISTER_PASSTHROUGH_COMMON(timer_delete, 1);
  // Conservatively keep signal-sending syscall on the C++ slow path.
  REGISTER_SYSCALL_IMPL(tgkill, SyscallPassthrough3<SYSCALL_DEF(tgkill)>);
  REGISTER_PASSTHROUGH_COMMON(mbind, 6);
  REGISTER_PASSTHROUGH_COMMON(set_mempolicy, 3);
  REGISTER_PASSTHROUGH_COMMON(get_mempolicy, 5);
  REGISTER_PASSTHROUGH_COMMON(mq_unlink, 1);
  REGISTER_PASSTHROUGH_COMMON(add_key, 5);
  REGISTER_PASSTHROUGH_COMMON(request_key, 4);
  REGISTER_PASSTHROUGH_COMMON(keyctl, 5);
  REGISTER_PASSTHROUGH_COMMON(ioprio_set, 2);
  REGISTER_PASSTHROUGH_COMMON(ioprio_get, 3);
  REGISTER_PASSTHROUGH_COMMON(inotify_add_watch, 3);
  REGISTER_PASSTHROUGH_COMMON(inotify_rm_watch, 2);
  REGISTER_PASSTHROUGH_COMMON(migrate_pages, 4);
  REGISTER_PASSTHROUGH_COMMON(mkdirat, 3);
  REGISTER_PASSTHROUGH_COMMON(mknodat, 4);
  REGISTER_PASSTHROUGH_COMMON(fchownat, 5);
  REGISTER_PASSTHROUGH_COMMON(unlinkat, 3);
  REGISTER_PASSTHROUGH_COMMON(renameat, 4);
  REGISTER_PASSTHROUGH_COMMON(linkat, 5);
  REGISTER_PASSTHROUGH_COMMON(symlinkat, 3);
  REGISTER_PASSTHROUGH_COMMON(fchmodat, 3);
  REGISTER_SYSCALL_IMPL(unshare, Unshare);
  REGISTER_PASSTHROUGH_COMMON(splice, 6);
  REGISTER_PASSTHROUGH_COMMON(tee, 4);
  REGISTER_PASSTHROUGH_COMMON(move_pages, 6);
  REGISTER_PASSTHROUGH_COMMON(timerfd_create, 2);
  REGISTER_PASSTHROUGH_COMMON(accept4, 4);
  REGISTER_PASSTHROUGH_COMMON(eventfd2, 2);
  REGISTER_PASSTHROUGH_COMMON(epoll_create1, 1);
  REGISTER_PASSTHROUGH_COMMON(inotify_init1, 1);
  REGISTER_PASSTHROUGH_COMMON(fanotify_init, 2);
  REGISTER_PASSTHROUGH_COMMON(prlimit_64, 4);
  REGISTER_PASSTHROUGH_COMMON(name_to_handle_at, 5);
  REGISTER_PASSTHROUGH_COMMON(open_by_handle_at, 3);
  REGISTER_PASSTHROUGH_COMMON(syncfs, 1);
  REGISTER_SYSCALL_IMPL(setns, SetNS);
  REGISTER_PASSTHROUGH_COMMON(getcpu, 3);
  REGISTER_PASSTHROUGH_COMMON(kcmp, 5);
  REGISTER_PASSTHROUGH_COMMON(sched_setattr, 3);
  REGISTER_PASSTHROUGH_COMMON(sched_getattr, 4);
  REGISTER_PASSTHROUGH_COMMON(renameat2, 5);
  REGISTER_PASSTHROUGH_COMMON(getrandom, 3);
  REGISTER_PASSTHROUGH_COMMON(memfd_create, 2);
  REGISTER_PASSTHROUGH_COMMON(membarrier, 2);
  REGISTER_PASSTHROUGH_COMMON(mlock2, 3);
  REGISTER_PASSTHROUGH_COMMON(copy_file_range, 6);
  REGISTER_PASSTHROUGH_COMMON(pkey_mprotect, 4);
  REGISTER_PASSTHROUGH_COMMON(pkey_alloc, 2);
  REGISTER_PASSTHROUGH_COMMON(pkey_free, 1);
  REGISTER_PASSTHROUGH_COMMON(open_tree, 3);
  REGISTER_PASSTHROUGH_COMMON(move_mount, 5);
  REGISTER_PASSTHROUGH_COMMON(fsopen, 3);
  REGISTER_PASSTHROUGH_COMMON(fsconfig, 5);
  REGISTER_PASSTHROUGH_COMMON(fsmount, 3);
  REGISTER_PASSTHROUGH_COMMON(fspick, 3);
  REGISTER_PASSTHROUGH_COMMON(pidfd_open, 2);
  REGISTER_PASSTHROUGH_COMMON(pidfd_getfd, 3);
  REGISTER_PASSTHROUGH_COMMON(mount_setattr, 5);
  REGISTER_PASSTHROUGH_COMMON(quotactl_fd, 4);
  REGISTER_PASSTHROUGH_COMMON(landlock_create_ruleset, 3);
  REGISTER_PASSTHROUGH_COMMON(landlock_add_rule, 4);
  REGISTER_SYSCALL_IMPL(landlock_restrict_self, RightsChange2<SYSCALL_DEF(landlock_restrict_self)>);
  REGISTER_PASSTHROUGH_COMMON(memfd_secret, 1);
  REGISTER_PASSTHROUGH_COMMON(process_mrelease, 2);
  if (Handler->IsHostKernelVersionAtLeast(5, 16, 0)) {
    REGISTER_PASSTHROUGH_X64(futex_waitv, 5);
    REGISTER_SYSCALL_IMPL_X32(futex_waitv, x32::FutexWaitV);
  } else {
    REGISTER_SYSCALL_IMPL(futex_waitv, UnimplementedSyscallSafe);
  }
  if (Handler->IsHostKernelVersionAtLeast(5, 17, 0)) {
    REGISTER_PASSTHROUGH_COMMON(set_mempolicy_home_node, 4);
  } else {
    REGISTER_SYSCALL_IMPL(set_mempolicy_home_node, UnimplementedSyscallSafe);
  }

  if (Handler->IsHostKernelVersionAtLeast(6, 8, 0)) {
    REGISTER_PASSTHROUGH_COMMON(futex_wake, 4);
    REGISTER_PASSTHROUGH_X64(futex_wait, 6);
    REGISTER_SYSCALL_IMPL_X32(futex_wait, x32::FutexWait);
    REGISTER_PASSTHROUGH_COMMON(futex_requeue, 4);
    REGISTER_PASSTHROUGH_COMMON(statmount, 4);
    REGISTER_PASSTHROUGH_COMMON(listmount, 4);
    REGISTER_PASSTHROUGH_COMMON(lsm_get_self_attr, 4);
    REGISTER_PASSTHROUGH_COMMON(lsm_set_self_attr, 4);
    REGISTER_PASSTHROUGH_COMMON(lsm_list_modules, 3);
  } else {
    REGISTER_SYSCALL_IMPL(futex_wake, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL(futex_wait, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL(futex_requeue, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL(statmount, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL(listmount, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL(lsm_get_self_attr, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL(lsm_set_self_attr, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL(lsm_list_modules, UnimplementedSyscallSafe);
  }
  if (Handler->IsHostKernelVersionAtLeast(6, 10, 0)) {
    REGISTER_PASSTHROUGH_COMMON(mseal, 3);
  } else {
    REGISTER_SYSCALL_IMPL(mseal, UnimplementedSyscallSafe);
  }
}

namespace x64 {
  void RegisterPassthrough(FEX::HLE::SyscallHandler* Handler) {
    RegisterCommon(Handler);
    if (FEXCore::Config::Get_DISABLEIOURING()()) {
      REGISTER_SYSCALL_IMPL_X64(io_uring_setup, UnimplementedSyscallSafe);
      REGISTER_SYSCALL_IMPL_X64(io_uring_enter, UnimplementedSyscallSafe);
      REGISTER_SYSCALL_IMPL_X64(io_uring_register, UnimplementedSyscallSafe);
    } else {
#ifdef ARCHITECTURE_arm64
      REGISTER_SYSCALL_IMPL_X64(io_uring_setup, IOUringSetupRestricted);
      REGISTER_SYSCALL_IMPL_X64(io_uring_register, IOUringRegister);
#else
      REGISTER_SYSCALL_IMPL_X64(io_uring_setup, SyscallPassthrough2<SYSCALL_DEF(io_uring_setup)>);
      REGISTER_PASSTHROUGH_X64(io_uring_register, 4);
#endif
      REGISTER_PASSTHROUGH_X64(io_uring_enter, 6);
    }
    REGISTER_PASSTHROUGH_X64(truncate, 2);
    REGISTER_PASSTHROUGH_X64(ftruncate, 2);
    FEX::HLE::x64::RegisterSyscall(
      Handler, x64::SYSCALL_x64_ioctl, "ioctl",
      [](FEXCore::Core::CpuStateFrame* Frame, int fd, uint64_t request, uint64_t args) -> uint64_t {
        if (_IOC_TYPE(request) == UFFDIO) [[unlikely]] {
          return FEX::HLE::UserfaultfdIoctl(fd, request, args);
        }
        return SyscallPassthrough3<SYSCALL_DEF(ioctl)>(Frame, fd, request, args);
      },
      FEXCore::HLE::SyscallHandler::DIRECT_PASSTHROUGH_IOCTL);
    FEX::HLE::x64::RegisterSyscall(
      Handler, x64::SYSCALL_x64_pread_64, "pread_64",
      [](FEXCore::Core::CpuStateFrame* Frame, int fd, void* buf, size_t count, off_t offset) -> uint64_t {
        if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsPread64(fd, buf, count, offset)) {
          return static_cast<uint64_t>(*Res);
        }
        return SyscallPassthrough4<SYSCALL_DEF(pread_64)>(Frame, fd, reinterpret_cast<uint64_t>(buf), count, static_cast<uint64_t>(offset));
      },
      DirectPassthroughNumber(x64::SYSCALL_x64_pread_64, FEX::HLE::Arm64::SYSCALL_Arm64_pread_64));
    REGISTER_PASSTHROUGH_X64(pwrite_64, 4);
    FEX::HLE::x64::RegisterSyscall(
      Handler, x64::SYSCALL_x64_readv, "readv",
      [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec* iov, int iovcnt) -> uint64_t {
        if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsReadv(fd, iov, iovcnt)) {
          return static_cast<uint64_t>(*Res);
        }
        return SyscallPassthrough3<SYSCALL_DEF(readv)>(Frame, fd, reinterpret_cast<uint64_t>(iov), iovcnt);
      },
      DirectPassthroughNumber(x64::SYSCALL_x64_readv, FEX::HLE::Arm64::SYSCALL_Arm64_readv));
    REGISTER_PASSTHROUGH_X64(writev, 3);
    FEX::HLE::x64::RegisterSyscall(
      Handler, x64::SYSCALL_x64_dup, "dup",
      [](FEXCore::Core::CpuStateFrame* Frame, int oldfd) -> uint64_t {
        uint64_t Result = ::dup(oldfd);
        if (Result != -1ULL) {
          FEX::HLE::_SyscallHandler->FM.OnDupFD(oldfd, static_cast<int>(Result));
        }
        SYSCALL_ERRNO();
      },
      DirectPassthroughNumber(x64::SYSCALL_x64_dup, FEX::HLE::Arm64::SYSCALL_Arm64_dup));
    REGISTER_PASSTHROUGH_X64(nanosleep, 2);
    REGISTER_PASSTHROUGH_X64(getitimer, 2);
    REGISTER_PASSTHROUGH_X64(setitimer, 3);
    REGISTER_PASSTHROUGH_X64(sendfile, 4);
    REGISTER_PASSTHROUGH_X64(accept, 3);
    REGISTER_PASSTHROUGH_X64(sendmsg, 3);
    REGISTER_PASSTHROUGH_X64(recvmsg, 3);
    REGISTER_PASSTHROUGH_X64(setsockopt, 5);
    REGISTER_PASSTHROUGH_X64(getsockopt, 5);
    REGISTER_PASSTHROUGH_X64(wait4, 4);
    REGISTER_PASSTHROUGH_X64(semop, 3);
    REGISTER_PASSTHROUGH_X64(getrlimit, 2);
    REGISTER_PASSTHROUGH_X64(getrusage, 2);
    REGISTER_PASSTHROUGH_X64(sysinfo, 1);
    REGISTER_PASSTHROUGH_X64(times, 1);
    // Conservatively keep signal-sending syscall on the C++ slow path.
    REGISTER_SYSCALL_IMPL_X64(rt_sigqueueinfo, SyscallPassthrough3<SYSCALL_DEF(rt_sigqueueinfo)>);
    REGISTER_PASSTHROUGH_X64(fstatfs, 2);
    REGISTER_PASSTHROUGH_X64(sched_rr_get_interval, 2);
    REGISTER_PASSTHROUGH_X64(mlockall, 1);
    REGISTER_PASSTHROUGH_X64(munlockall, 0);
    REGISTER_PASSTHROUGH_X64(adjtimex, 1);
    REGISTER_PASSTHROUGH_X64(setrlimit, 2);
    REGISTER_PASSTHROUGH_X64(settimeofday, 2);
    REGISTER_PASSTHROUGH_X64(readahead, 3);
    REGISTER_PASSTHROUGH_X64(futex, 6);
    REGISTER_PASSTHROUGH_X64(io_setup, 2);
    REGISTER_PASSTHROUGH_X64(io_destroy, 1);
    REGISTER_PASSTHROUGH_X64(io_submit, 3);
    REGISTER_PASSTHROUGH_X64(io_cancel, 3);
    REGISTER_PASSTHROUGH_X64(io_getevents, 5);
    REGISTER_PASSTHROUGH_X64(semtimedop, 4);
    REGISTER_PASSTHROUGH_X64(timer_create, 3);
    REGISTER_PASSTHROUGH_X64(timer_settime, 4);
    REGISTER_PASSTHROUGH_X64(timer_gettime, 2);
    REGISTER_PASSTHROUGH_X64(clock_settime, 2);
    REGISTER_PASSTHROUGH_X64(clock_gettime, 2);
    REGISTER_PASSTHROUGH_X64(clock_getres, 2);
    REGISTER_PASSTHROUGH_X64(clock_nanosleep, 4);
    REGISTER_PASSTHROUGH_X64(mq_open, 4);
    REGISTER_PASSTHROUGH_X64(mq_timedsend, 5);
    REGISTER_PASSTHROUGH_X64(mq_timedreceive, 5);
    REGISTER_PASSTHROUGH_X64(mq_notify, 2);
    REGISTER_PASSTHROUGH_X64(mq_getsetattr, 3);
    REGISTER_PASSTHROUGH_X64(waitid, 5);
    REGISTER_PASSTHROUGH_X64(pselect6, 6);
    REGISTER_PASSTHROUGH_X64(ppoll, 5);
    REGISTER_PASSTHROUGH_X64(set_robust_list, 2);
    REGISTER_PASSTHROUGH_X64(get_robust_list, 3);
    REGISTER_PASSTHROUGH_X64(sync_file_range, 4);
    REGISTER_PASSTHROUGH_X64(vmsplice, 4);
    REGISTER_PASSTHROUGH_X64(utimensat, 4);
    REGISTER_PASSTHROUGH_X64(fallocate, 4);
    REGISTER_PASSTHROUGH_X64(timerfd_settime, 4);
    REGISTER_PASSTHROUGH_X64(timerfd_gettime, 2);
    REGISTER_PASSTHROUGH_X64(fanotify_mark, 5);
    FEX::HLE::x64::RegisterSyscall(
      Handler, x64::SYSCALL_x64_preadv, "preadv",
      [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec* iov, unsigned long iovcnt, unsigned long pos_l,
         unsigned long pos_h) -> uint64_t {
        if (auto Res = FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsPreadv(fd, iov, iovcnt, static_cast<off_t>(pos_l))) {
          return static_cast<uint64_t>(*Res);
        }
        return SyscallPassthrough5<SYSCALL_DEF(preadv)>(Frame, fd, reinterpret_cast<uint64_t>(iov), iovcnt, pos_l, pos_h);
      },
      DirectPassthroughNumber(x64::SYSCALL_x64_preadv, FEX::HLE::Arm64::SYSCALL_Arm64_preadv));
    REGISTER_PASSTHROUGH_X64(pwritev, 5);
    // Conservatively keep signal-sending syscall on the C++ slow path.
    REGISTER_SYSCALL_IMPL_X64(rt_tgsigqueueinfo, SyscallPassthrough4<SYSCALL_DEF(rt_tgsigqueueinfo)>);
    REGISTER_PASSTHROUGH_X64(recvmmsg, 5);
    REGISTER_PASSTHROUGH_X64(clock_adjtime, 2);
    REGISTER_PASSTHROUGH_X64(sendmmsg, 4);
    REGISTER_PASSTHROUGH_X64(process_vm_readv, 6);
    REGISTER_PASSTHROUGH_X64(process_vm_writev, 6);
    FEX::HLE::x64::RegisterSyscall(
      Handler, x64::SYSCALL_x64_preadv2, "preadv2",
      [](FEXCore::Core::CpuStateFrame* Frame, int fd, const struct iovec* iov, unsigned long iovcnt, unsigned long pos_l,
         unsigned long pos_h, int flags) -> uint64_t {
        if (auto Res =
              FEX::HLE::_SyscallHandler->FM.GetEmulatedFDManager().ProcMapsPreadv2(fd, iov, iovcnt, static_cast<off_t>(pos_l), flags)) {
          return static_cast<uint64_t>(*Res);
        }
        return SyscallPassthrough6<SYSCALL_DEF(preadv2)>(Frame, fd, reinterpret_cast<uint64_t>(iov), iovcnt, pos_l, pos_h, flags);
      },
      DirectPassthroughNumber(x64::SYSCALL_x64_preadv2, FEX::HLE::Arm64::SYSCALL_Arm64_preadv2));
    REGISTER_PASSTHROUGH_X64(pwritev2, 6);
    REGISTER_PASSTHROUGH_X64(io_pgetevents, 6);
    // Conservatively keep signal-sending syscall on the C++ slow path.
    REGISTER_SYSCALL_IMPL_X64(pidfd_send_signal, SyscallPassthrough4<SYSCALL_DEF(pidfd_send_signal)>);
    REGISTER_PASSTHROUGH_X64(process_madvise, 5);
    REGISTER_PASSTHROUGH_X64(fadvise64, 4);
    // union bpf_attr, struct bpf_common_attr, and bpf_*_info use fixed-width fields with identical x86-64/arm64 layout.
    // Pass all 5 arguments so Linux 6.19+/7.x BPF_COMMON_ATTRS works on both direct and C++ fallback paths.
    // Access control delegates to the host kernel (CAP_BPF/CAP_SYS_ADMIN and kernel.unprivileged_bpf_disabled).
    REGISTER_PASSTHROUGH_X64(bpf, 5);
    // struct perf_event_attr, perf_event_mmap_page, and PERF_EVENT_IOC_* share identical x86-64/arm64 layout.
    // On arm64, filter out arch-specific register/stack sampling modes before forwarding to the host kernel.
    // Access control delegates to the host kernel (kernel.perf_event_paranoid, CAP_PERFMON, CAP_SYS_ADMIN).
#ifdef ARCHITECTURE_arm64
    REGISTER_SYSCALL_IMPL_X64(perf_event_open, PerfEventOpenFiltered);
#else
    REGISTER_SYSCALL_IMPL_X64(perf_event_open, SyscallPassthrough5<SYSCALL_DEF(perf_event_open)>);
#endif
    if (Handler->IsHostKernelVersionAtLeast(6, 5, 0)) {
      REGISTER_PASSTHROUGH_X64(cachestat, 4);
    } else {
      REGISTER_SYSCALL_IMPL_X64(cachestat, UnimplementedSyscallSafe);
    }
    if (Handler->IsHostKernelVersionAtLeast(6, 6, 0)) {
      REGISTER_PASSTHROUGH_X64(fchmodat2, 4);
    } else {
      REGISTER_SYSCALL_IMPL_X64(fchmodat2, UnimplementedSyscallSafe);
    }
  }
} // namespace x64

#undef REGISTER_PASSTHROUGH_COMMON
#undef REGISTER_PASSTHROUGH_X64

namespace x32 {
  // The calls without "32" in the name have 16-bit IDs
  template<int syscall_num>
  static uint64_t GetID16(FEXCore::Core::CpuStateFrame* Frame) {
    return ToID16(SyscallPassthrough0<syscall_num>(Frame));
  }

  template<int syscall_num>
  static uint64_t GetResID16(FEXCore::Core::CpuStateFrame* Frame, compat_uid_t* real, compat_uid_t* effective, compat_uid_t* saved) {
    std::array<uint32_t, 3> IDs {};
    const uint64_t Result = LastSyscallRaw(Frame, syscall_num, reinterpret_cast<uint64_t>(&IDs[0]), reinterpret_cast<uint64_t>(&IDs[1]),
                                           reinterpret_cast<uint64_t>(&IDs[2]));
    if (Result != 0) {
      return Result;
    }
    const std::array<compat_uid_t*, 3> Guest {real, effective, saved};
    for (size_t i = 0; i < IDs.size(); ++i) {
      const compat_uid_t ID = ToID16(IDs[i]);
      if (!FaultSafeUserMemAccess::TryCopyToUser(Guest[i], &ID, sizeof(ID))) {
        return -EFAULT;
      }
    }
    return 0;
  }

  template<int syscall_num>
  static uint64_t SetID16(FEXCore::Core::CpuStateFrame* Frame, uint64_t id) {
    return RightsChange1<syscall_num>(Frame, FromID16(id));
  }

  template<int syscall_num>
  static uint64_t SetReID16(FEXCore::Core::CpuStateFrame* Frame, uint64_t real, uint64_t effective) {
    return RightsChange2<syscall_num>(Frame, FromID16(real), FromID16(effective));
  }

  template<int syscall_num>
  static uint64_t SetResID16(FEXCore::Core::CpuStateFrame* Frame, uint64_t real, uint64_t effective, uint64_t saved) {
    return RightsChange3<syscall_num>(Frame, FromID16(real), FromID16(effective), FromID16(saved));
  }

  static uint64_t FChown16(FEXCore::Core::CpuStateFrame* Frame, uint64_t fd, uint64_t owner, uint64_t group) {
    return SyscallPassthrough3<SYSCALL_DEF(fchown)>(Frame, fd, FromID16(owner), FromID16(group));
  }

  static uint64_t GetGroups16(FEXCore::Core::CpuStateFrame* Frame, int size, compat_gid_t* list) {
    // The host refuses a negative size. It never stores more than NGROUPS_MAX.
    fextl::vector<gid_t> Groups(std::clamp(size, 0, NGROUPS_MAX));
    const uint64_t Result = LastSyscallRaw(Frame, SYSCALL_DEF(getgroups), size, reinterpret_cast<uint64_t>(Groups.data()));
    if (size == 0 || Result > -4096ULL) {
      return Result;
    }
    fextl::vector<compat_gid_t> Groups16(Result);
    std::transform(Groups.begin(), Groups.begin() + Result, Groups16.begin(), ToID16);
    return FaultSafeUserMemAccess::TryCopyToUser(list, Groups16.data(), Result * sizeof(compat_gid_t)) ? Result : -EFAULT;
  }

  static uint64_t SetGroups16(FEXCore::Core::CpuStateFrame* Frame, uint32_t size, const compat_gid_t* list) {
    // The host checks the rights first. So it also gets the calls that fail, with an address that is never valid.
    uint64_t HostList = ~0ULL;
    fextl::vector<gid_t> Groups;
    if (size <= NGROUPS_MAX) {
      fextl::vector<compat_gid_t> Groups16(size);
      if (FaultSafeUserMemAccess::TryCopyFromUser(Groups16.data(), list, size * sizeof(compat_gid_t))) {
        Groups.resize(size);
        std::transform(Groups16.begin(), Groups16.end(), Groups.begin(), FromID16);
        HostList = reinterpret_cast<uint64_t>(Groups.data());
      }
    }
    return RightsChange2<SYSCALL_DEF(setgroups)>(Frame, size, HostList);
  }

  static uint64_t ClockSetTime64(FEXCore::Core::CpuStateFrame* Frame, uint64_t clock, const struct timespec* time) {
    GuestTimes64 Time(time);
    return LastSyscallRaw(Frame, SYSCALL_DEF(clock_settime), clock, ToRegister(Time.Get()));
  }

  static uint64_t
  ClockNanosleep64(FEXCore::Core::CpuStateFrame* Frame, uint64_t clock, uint64_t flags, const struct timespec* request, uint64_t remain) {
    GuestTimes64 Request(request);
    return LastSyscallRaw(Frame, SYSCALL_DEF(clock_nanosleep), clock, flags, ToRegister(Request.Get()), remain);
  }

  // For the calls that take two times as the third of four arguments
  template<int syscall_num>
  static uint64_t SetTimes64(FEXCore::Core::CpuStateFrame* Frame, uint64_t arg1, uint64_t arg2, const struct timespec* times, uint64_t arg4) {
    GuestTimes64<2> Times(times);
    return LastSyscallRaw(Frame, syscall_num, arg1, arg2, ToRegister(Times.Get()), arg4);
  }

  static uint64_t
  PPoll64(FEXCore::Core::CpuStateFrame* Frame, uint64_t fds, uint64_t nfds, struct timespec* timeout, uint64_t sigmask, uint64_t sigsetsize) {
    GuestTimes64 Timeout(timeout);
    const uint64_t Result = LastSyscallRaw(Frame, SYSCALL_DEF(ppoll), fds, nfds, ToRegister(Timeout.Get()), sigmask, sigsetsize);
    if (Timeout.HasCopy() && (Result <= -4096ULL || Result == -EINTR)) {
      // The time that is left. As in the kernel, it is no error if the program can't write there.
      (void)FaultSafeUserMemAccess::TryCopyToUser(timeout, Timeout.Get(), sizeof(*timeout));
    }
    return Result;
  }

  template<int syscall_num>
  static uint64_t MessageQueueTimed64(FEXCore::Core::CpuStateFrame* Frame, uint64_t queue, uint64_t message, uint64_t size,
                                      uint64_t priority, const struct timespec* timeout) {
    GuestTimes64 Timeout(timeout);
    return LastSyscallRaw(Frame, syscall_num, queue, message, size, priority, ToRegister(Timeout.Get()));
  }

  static uint64_t SemTimedOp64(FEXCore::Core::CpuStateFrame* Frame, uint64_t semid, uint64_t ops, uint64_t count, const struct timespec* timeout) {
    GuestTimes64 Timeout(timeout);
    return LastSyscallRaw(Frame, SYSCALL_DEF(semtimedop), semid, ops, count, ToRegister(Timeout.Get()));
  }

  static uint64_t Futex64(FEXCore::Core::CpuStateFrame* Frame, uint64_t uaddr, uint64_t op, uint64_t val, const struct timespec* timeout,
                          uint64_t uaddr2, uint64_t val3) {
    if (!FEXCore::Utils::X32Compat::FutexOpTakesTimespec(op)) {
      // For these it is a number, or nothing
      return LastSyscallRaw(Frame, SYSCALL_DEF(futex), uaddr, op, val, ToRegister(timeout), uaddr2, val3);
    }
    GuestTimes64 Timeout(timeout);
    return LastSyscallRaw(Frame, SYSCALL_DEF(futex), uaddr, op, val, ToRegister(Timeout.Get()), uaddr2, val3);
  }

  void RegisterPassthrough(FEX::HLE::SyscallHandler* Handler) {
    RegisterCommon(Handler);
    REGISTER_SYSCALL_IMPL_X32(getuid, GetID16<SYSCALL_DEF(getuid)>);
    REGISTER_SYSCALL_IMPL_X32(getgid, GetID16<SYSCALL_DEF(getgid)>);
    REGISTER_SYSCALL_IMPL_X32(geteuid, GetID16<SYSCALL_DEF(geteuid)>);
    REGISTER_SYSCALL_IMPL_X32(getegid, GetID16<SYSCALL_DEF(getegid)>);
    REGISTER_SYSCALL_IMPL_X32(getresuid, GetResID16<SYSCALL_DEF(getresuid)>);
    REGISTER_SYSCALL_IMPL_X32(getresgid, GetResID16<SYSCALL_DEF(getresgid)>);
    REGISTER_SYSCALL_IMPL_X32(setuid, SetID16<SYSCALL_DEF(setuid)>);
    REGISTER_SYSCALL_IMPL_X32(setgid, SetID16<SYSCALL_DEF(setgid)>);
    REGISTER_SYSCALL_IMPL_X32(setfsuid, SetID16<SYSCALL_DEF(setfsuid)>);
    REGISTER_SYSCALL_IMPL_X32(setfsgid, SetID16<SYSCALL_DEF(setfsgid)>);
    REGISTER_SYSCALL_IMPL_X32(setreuid, SetReID16<SYSCALL_DEF(setreuid)>);
    REGISTER_SYSCALL_IMPL_X32(setregid, SetReID16<SYSCALL_DEF(setregid)>);
    REGISTER_SYSCALL_IMPL_X32(setresuid, SetResID16<SYSCALL_DEF(setresuid)>);
    REGISTER_SYSCALL_IMPL_X32(setresgid, SetResID16<SYSCALL_DEF(setresgid)>);
    REGISTER_SYSCALL_IMPL_X32(getgroups, GetGroups16);
    REGISTER_SYSCALL_IMPL_X32(setgroups, SetGroups16);
    REGISTER_SYSCALL_IMPL_X32(fchown, FChown16);
    // 32-bit guests: iovec, msghdr and pointer-sized fields in the requests differ from arm64's.
    REGISTER_SYSCALL_IMPL_X32(io_uring_setup, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_uring_enter, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_uring_register, UnimplementedSyscallSafe);
    // The same goes for aio: the context, the array of requests and the vectors have 32-bit words.
    REGISTER_SYSCALL_IMPL_X32(io_setup, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_destroy, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_submit, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_cancel, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_getevents, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_pgetevents, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(io_pgetevents_time64, UnimplementedSyscallSafe);
    REGISTER_SYSCALL_IMPL_X32(getuid32, SyscallPassthrough0<SYSCALL_DEF(getuid)>);
    REGISTER_SYSCALL_IMPL_X32(getgid32, SyscallPassthrough0<SYSCALL_DEF(getgid)>);
    REGISTER_SYSCALL_IMPL_X32(geteuid32, SyscallPassthrough0<SYSCALL_DEF(geteuid)>);
    REGISTER_SYSCALL_IMPL_X32(getegid32, SyscallPassthrough0<SYSCALL_DEF(getegid)>);
    REGISTER_SYSCALL_IMPL_X32(setreuid32, RightsChange2<SYSCALL_DEF(setreuid)>);
    REGISTER_SYSCALL_IMPL_X32(setregid32, RightsChange2<SYSCALL_DEF(setregid)>);
    REGISTER_SYSCALL_IMPL_X32(getgroups32, SyscallPassthrough2<SYSCALL_DEF(getgroups)>);
    REGISTER_SYSCALL_IMPL_X32(setgroups32, RightsChange2<SYSCALL_DEF(setgroups)>);
    REGISTER_SYSCALL_IMPL_X32(fchown32, SyscallPassthrough3<SYSCALL_DEF(fchown)>);
    REGISTER_SYSCALL_IMPL_X32(setresuid32, RightsChange3<SYSCALL_DEF(setresuid)>);
    REGISTER_SYSCALL_IMPL_X32(getresuid32, SyscallPassthrough3<SYSCALL_DEF(getresuid)>);
    REGISTER_SYSCALL_IMPL_X32(setresgid32, RightsChange3<SYSCALL_DEF(setresgid)>);
    REGISTER_SYSCALL_IMPL_X32(getresgid32, SyscallPassthrough3<SYSCALL_DEF(getresgid)>);
    REGISTER_SYSCALL_IMPL_X32(setuid32, RightsChange1<SYSCALL_DEF(setuid)>);
    REGISTER_SYSCALL_IMPL_X32(setgid32, RightsChange1<SYSCALL_DEF(setgid)>);
    REGISTER_SYSCALL_IMPL_X32(setfsuid32, RightsChange1<SYSCALL_DEF(setfsuid)>);
    REGISTER_SYSCALL_IMPL_X32(setfsgid32, RightsChange1<SYSCALL_DEF(setfsgid)>);
    REGISTER_SYSCALL_IMPL_X32(sendfile64, SyscallPassthrough4<SYSCALL_DEF(sendfile)>);
    REGISTER_SYSCALL_IMPL_X32(clock_gettime64, SyscallPassthrough2<SYSCALL_DEF(clock_gettime)>);
    REGISTER_SYSCALL_IMPL_X32(clock_settime64, ClockSetTime64);
    REGISTER_SYSCALL_IMPL_X32(clock_adjtime64, SyscallPassthrough2<SYSCALL_DEF(clock_adjtime)>);
    REGISTER_SYSCALL_IMPL_X32(clock_getres_time64, SyscallPassthrough2<SYSCALL_DEF(clock_getres)>);
    REGISTER_SYSCALL_IMPL_X32(clock_nanosleep_time64, ClockNanosleep64);
    REGISTER_SYSCALL_IMPL_X32(timer_gettime64, SyscallPassthrough2<SYSCALL_DEF(timer_gettime)>);
    REGISTER_SYSCALL_IMPL_X32(timer_settime64, SetTimes64<SYSCALL_DEF(timer_settime)>);
    REGISTER_SYSCALL_IMPL_X32(timerfd_gettime64, SyscallPassthrough2<SYSCALL_DEF(timerfd_gettime)>);
    REGISTER_SYSCALL_IMPL_X32(timerfd_settime64, SetTimes64<SYSCALL_DEF(timerfd_settime)>);
    REGISTER_SYSCALL_IMPL_X32(utimensat_time64, SetTimes64<SYSCALL_DEF(utimensat)>);
    REGISTER_SYSCALL_IMPL_X32(ppoll_time64, PPoll64);
    REGISTER_SYSCALL_IMPL_X32(mq_timedsend_time64, MessageQueueTimed64<SYSCALL_DEF(mq_timedsend)>);
    REGISTER_SYSCALL_IMPL_X32(mq_timedreceive_time64, MessageQueueTimed64<SYSCALL_DEF(mq_timedreceive)>);
    REGISTER_SYSCALL_IMPL_X32(semtimedop_time64, SemTimedOp64);
    REGISTER_SYSCALL_IMPL_X32(futex_time64, Futex64);
    REGISTER_SYSCALL_IMPL_X32(sched_rr_get_interval_time64, SyscallPassthrough2<SYSCALL_DEF(sched_rr_get_interval)>);
  }
} // namespace x32
} // namespace FEX::HLE
