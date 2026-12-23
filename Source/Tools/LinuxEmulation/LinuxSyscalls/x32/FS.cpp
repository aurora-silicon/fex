// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-32
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/SignalDelegator.h"

#include <FEXCore/Utils/X32FDIOFSHelpers.h>

#include <cerrno>
#include <csignal>
#include <stddef.h>
#include <stdint.h>
#include <sys/mount.h>
#include <unistd.h>

namespace FEX::HLE::x32 {
void RegisterFS(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X32(umount, [](FEXCore::Core::CpuStateFrame* Frame, const char* target) -> uint64_t {
    uint64_t Result = ::umount(target);
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(
    truncate64, [](FEXCore::Core::CpuStateFrame* Frame, const char* path, uint32_t offset_low, uint32_t offset_high) -> uint64_t {
      uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
      uint64_t Result = ::truncate(path, Offset);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(ftruncate64, [](FEXCore::Core::CpuStateFrame* Frame, int fd, uint32_t offset_low, uint32_t offset_high) -> uint64_t {
    uint64_t Offset = (uint64_t(offset_high) << 32) | offset_low;
    uint64_t Result = ::ftruncate(fd, Offset);
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X32(
    sigprocmask, [](FEXCore::Core::CpuStateFrame* Frame, int how, const uint32_t* set, uint32_t* oldset) -> uint64_t {
      auto* Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
      auto* Delegator = FEX::HLE::_SyscallHandler->GetSignalDelegator();

      uint64_t OldMask64 {};
      if (set) {
        uint32_t GuestSet32 {};
        if (!FaultSafeUserMemAccess::TryCopyFromUser(&GuestSet32, set, sizeof(GuestSet32))) {
          return -EFAULT;
        }

        if (!FEXCore::Utils::X32FDIOFS::IsValidSigProcMaskHow(how)) {
          return -EINVAL;
        }

        uint64_t Result = 0;
        if (how == SIG_SETMASK) {
          Delegator->GuestSigProcMask(Thread, 0, nullptr, &OldMask64);
          uint64_t NewMask64 {};
          const int32_t Err = FEXCore::Utils::X32FDIOFS::ComputeLegacySigProcMask64(how, OldMask64, GuestSet32, NewMask64);
          if (Err != 0) {
            return static_cast<uint64_t>(Err);
          }
          Result = Delegator->GuestSigProcMask(Thread, SIG_SETMASK, &NewMask64, &OldMask64, true);
        } else {
          const uint64_t LowMask64 = static_cast<uint64_t>(GuestSet32);
          Result = Delegator->GuestSigProcMask(Thread, how, &LowMask64, &OldMask64, true);
        }

        if (Result != 0) {
          return Result;
        }
      } else {
        Delegator->GuestSigProcMask(Thread, 0, nullptr, &OldMask64);
      }

      if (oldset) {
        const uint32_t OldSet32 = FEXCore::Utils::X32FDIOFS::ExtractLegacyOldSigSet32(OldMask64);
        if (!FaultSafeUserMemAccess::TryCopyToUser(oldset, &OldSet32, sizeof(OldSet32))) {
          return -EFAULT;
        }
      }

      return 0;
    });
}
} // namespace FEX::HLE::x32
