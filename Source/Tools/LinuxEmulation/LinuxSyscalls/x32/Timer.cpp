// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-32
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/Types.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"

#include "LinuxSyscalls/x64/Syscalls.h"

#include <FEXCore/Utils/X32CompatSyscallHelpers.h>

#include <stdint.h>
#include <syscall.h>
#include <sys/time.h>
#include <unistd.h>

namespace FEXCore::Core {
struct CpuStateFrame;
}

ARG_TO_STR(FEX::HLE::x32::compat_ptr<FEX::HLE::x32::sigevent32>, "%lx")

namespace FEX::HLE::x32 {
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
} // namespace

void RegisterTimer(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X32(timer_settime,
                            [](FEXCore::Core::CpuStateFrame* Frame, kernel_timer_t timerid, int flags,
                               const FEX::HLE::x32::old_itimerspec32* new_value, FEX::HLE::x32::old_itimerspec32* old_value) -> uint64_t {
                              itimerspec new_value_host {};
                              itimerspec* new_value_host_p {};
                              itimerspec old_value_host {};
                              itimerspec* old_value_host_p {};

                              if (new_value) {
                                if (!CopyGuestStructToHost<old_itimerspec32>(new_value, new_value_host)) {
                                  return -EFAULT;
                                }
                                new_value_host_p = &new_value_host;
                              }
                              if (old_value) {
                                old_value_host_p = &old_value_host;
                              }
                              uint64_t Result = ::syscall(SYSCALL_DEF(timer_settime), timerid, flags, new_value_host_p, old_value_host_p);
                              if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result) && old_value) {
                                if (!CopyHostStructToGuest<old_itimerspec32>(old_value, old_value_host)) {
                                  return -EFAULT;
                                }
                              }
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(
    timer_gettime, [](FEXCore::Core::CpuStateFrame* Frame, kernel_timer_t timerid, FEX::HLE::x32::old_itimerspec32* curr_value) -> uint64_t {
      itimerspec curr_value_host {};
      uint64_t Result = ::syscall(SYSCALL_DEF(timer_gettime), timerid, curr_value ? &curr_value_host : nullptr);
      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result) && curr_value) {
        if (!CopyHostStructToGuest<old_itimerspec32>(curr_value, curr_value_host)) {
          return -EFAULT;
        }
      }
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(getitimer, [](FEXCore::Core::CpuStateFrame* Frame, int which, FEX::HLE::x32::itimerval32* curr_value) -> uint64_t {
    itimerval val {};
    itimerval* val_p {};
    if (curr_value) {
      val_p = &val;
    }
    uint64_t Result = ::getitimer(which, val_p);
    if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result) && curr_value) {
      if (!CopyHostStructToGuest<itimerval32>(curr_value, val)) {
        return -EFAULT;
      }
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(setitimer,
                            [](FEXCore::Core::CpuStateFrame* Frame, int which, const FEX::HLE::x32::itimerval32* new_value,
                               FEX::HLE::x32::itimerval32* old_value) -> uint64_t {
                              itimerval val {};
                              itimerval old {};
                              itimerval* val_p {};
                              itimerval* old_p {};

                              if (new_value) {
                                if (!CopyGuestStructToHost<itimerval32>(new_value, val)) {
                                  return -EFAULT;
                                }
                                val_p = &val;
                              }

                              if (old_value) {
                                old_p = &old;
                              }

                              uint64_t Result = ::setitimer(which, val_p, old_p);

                              if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result) && old_value) {
                                if (!CopyHostStructToGuest<itimerval32>(old_value, old)) {
                                  return -EFAULT;
                                }
                              }
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(
    timer_create,
    [](FEXCore::Core::CpuStateFrame* Frame, clockid_t clockid, compat_ptr<FEX::HLE::x32::sigevent32> sevp, kernel_timer_t* timerid) -> uint64_t {
      sigevent Host {};
      sigevent* HostPtr {};
      if (sevp) {
        if (!CopyGuestStructToHost<sigevent32>(static_cast<const sigevent32*>(sevp), Host)) {
          return -EFAULT;
        }
        HostPtr = &Host;
      }
      uint64_t Result = ::syscall(SYSCALL_DEF(timer_create), clockid, HostPtr, timerid);
      SYSCALL_ERRNO();
    });
}
} // namespace FEX::HLE::x32
