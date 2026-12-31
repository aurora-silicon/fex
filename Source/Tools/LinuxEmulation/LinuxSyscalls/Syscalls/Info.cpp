// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-shared
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x32/Syscalls.h"

#include <FEXCore/Utils/LogManager.h>

#include <cstring>
#include <linux/kcmp.h>
#include <linux/seccomp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <syslog.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <sys/klog.h>
#include <sys/personality.h>
#include <sys/ptrace.h>
#include <unistd.h>

#include <git_version.h>

namespace FEX::HLE {
using cap_user_header_t = void*;
using cap_user_data_t = void*;

void RegisterInfo(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL(uname, [](FEXCore::Core::CpuStateFrame* Frame, struct utsname* buf) -> uint64_t {
    if (!buf) {
      return -EFAULT;
    }
    auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

    struct utsname GuestBuf {};
    struct utsname Local {};
    if (::uname(&Local) == 0) {
      memcpy(GuestBuf.nodename, Local.nodename, sizeof(Local.nodename));
      static_assert(sizeof(Local.nodename) <= sizeof(GuestBuf.nodename));
      memcpy(GuestBuf.domainname, Local.domainname, sizeof(Local.domainname));
      static_assert(sizeof(Local.domainname) <= sizeof(GuestBuf.domainname));
    } else {
      strcpy(GuestBuf.nodename, "FEXCore");
      LogMan::Msg::EFmt("Couldn't determine host nodename. Defaulting to '{}'", GuestBuf.nodename);
    }
    strcpy(GuestBuf.sysname, "Linux");
    uint32_t GuestVersion = FEX::HLE::_SyscallHandler->GetGuestKernelVersion();
    if (Thread->persona & UNAME26) {
      // Kernel version converts from 6.x.y to 2.6.60+x.
      GuestVersion = FEX::LinuxVersion::KernelVersion(2, 6, 60 + FEX::LinuxVersion::KernelMinor(GuestVersion));
    }
    snprintf(GuestBuf.release, sizeof(GuestBuf.release), "%d.%d.%d", FEX::LinuxVersion::KernelMajor(GuestVersion),
             FEX::LinuxVersion::KernelMinor(GuestVersion), FEX::LinuxVersion::KernelPatch(GuestVersion));

    const char version[] = "#" GIT_DESCRIBE_STRING " SMP " __DATE__ " " __TIME__;
    strcpy(GuestBuf.version, version);
    static_assert(sizeof(version) <= sizeof(GuestBuf.version), "uname version define became too large!");
    if (Thread->persona & PER_LINUX32) {
      // Tell the guest that we are a 32bit kernel
      strcpy(GuestBuf.machine, "i686");
    } else {
      // Tell the guest that we are a 64bit kernel
      strcpy(GuestBuf.machine, "x86_64");
    }

    if (!FaultSafeUserMemAccess::TryCopyToUser(buf, &GuestBuf, sizeof(GuestBuf))) {
      return -EFAULT;
    }
    return 0;
  });

  REGISTER_SYSCALL_IMPL(
    prlimit_64, [](FEXCore::Core::CpuStateFrame* Frame, pid_t pid, int resource, const struct rlimit* new_limit, struct rlimit* old_limit) -> uint64_t {
      uint64_t Result = ::syscall(SYSCALL_DEF(prlimit_64), pid, resource, new_limit, old_limit);
      // pid can be any thread of this process. GrowMainStack reads the limit of this process, so another process doesn't matter.
      if (Result != -1 && resource == RLIMIT_STACK && new_limit) {
        FEX::HLE::_SyscallHandler->GrowMainStack(Frame->Thread);
      }
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL(personality, [](FEXCore::Core::CpuStateFrame* Frame, uint32_t persona) -> uint64_t {
    auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

    if (persona == ~0U) {
      // Special case, only queries the persona.
      return Thread->persona;
    }

    // Mask off `PER_LINUX32` because AArch64 doesn't support it.
    uint32_t NewPersona = persona & ~PER_LINUX32;

    // This syscall can not physically fail with PER_LINUX32 masked off.
    // It also can not fail on a real x86 kernel.
    (void)::syscall(SYSCALL_DEF(personality), NewPersona);

    // Return the old persona while setting the new one.
    auto OldPersona = Thread->persona;
    Thread->persona = persona;
    if (persona & READ_IMPLIES_EXEC) {
      FEX::HLE::_SyscallHandler->ReadImpliesExecPersona = true;
    }
    if (((OldPersona ^ persona) & READ_IMPLIES_EXEC) != 0) {
      FEX::HLE::_SyscallHandler->TM.InvalidateGuestCodeRange(Thread->Thread, 0, ~0ULL);
    }
    return OldPersona;
  });

  REGISTER_SYSCALL_IMPL(seccomp, [](FEXCore::Core::CpuStateFrame* Frame, unsigned int operation, unsigned int flags, void* args) -> uint64_t {
    return FEX::HLE::_SyscallHandler->SeccompEmulator.Handle(Frame, operation, flags, args);
  });
  REGISTER_SYSCALL_IMPL(
    ptrace, [](FEXCore::Core::CpuStateFrame* Frame, int /*enum __ptrace_request*/ request, pid_t pid, void* addr, void* data) -> uint64_t {
      uint64_t Result {};

      switch (request) {
      case PTRACE_TRACEME:
      case PTRACE_PEEKTEXT:
      case PTRACE_PEEKDATA:
      case PTRACE_POKETEXT:
      case PTRACE_POKEDATA:
      case PTRACE_CONT:
      case PTRACE_ATTACH:
      case PTRACE_DETACH:
      case PTRACE_SETOPTIONS:
        // Passthrough arch-independent ptrace requests.
        Result = ::syscall(SYSCALL_DEF(ptrace), request, pid, addr, data);
        SYSCALL_ERRNO();
      case PTRACE_GETEVENTMSG:
      case PTRACE_GETSIGINFO:
      case PTRACE_SETSIGINFO:
        if (FEX::HLE::_SyscallHandler->Is64BitMode()) {
          // On LP64 x86-64 and AArch64, unsigned long (8 bytes) and siginfo_t
          // (128 bytes, asm-generic/siginfo.h) share identical ABI layouts.
          Result = ::syscall(SYSCALL_DEF(ptrace), request, pid, addr, data);
          SYSCALL_ERRNO();
        }
        break;
      default:
        // Intentionally unsupported: PTRACE_SYSCALL, PTRACE_GETREGSET, and
        // PTRACE_SETREGSET expose host AArch64 syscalls and user_pt_regs (272 B)
        // instead of guest x86-64 syscalls and user_regs_struct (216 B).
        break;
      }
      // We don't support this
      return -EPERM;
    });
}
} // namespace FEX::HLE
