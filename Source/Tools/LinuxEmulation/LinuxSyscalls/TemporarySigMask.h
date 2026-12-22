// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|common
$end_info$
*/

#pragma once

#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace FEX::HLE {
// Runs a host system call that waits with another signal mask, like ppoll. GuestMask is what the guest passed.
// HostCall(const uint64_t* Mask, size_t Size) does the system call with the mask to use instead. It returns like syscall(), and so
// does this. It must not access guest memory other than through the kernel, because SIGSEGV is blocked.
template<typename F>
int64_t SyscallWithTemporarySigMask(FEXCore::Core::CpuStateFrame* Frame, const uint64_t* GuestMask, size_t SigSetSize, F&& HostCall) {
  if (!GuestMask) {
    // Waits with the mask that the thread has. Like the kernel, don't check the size.
    return HostCall(nullptr, SigSetSize);
  }

  if (SigSetSize != sizeof(uint64_t)) {
    errno = EINVAL;
    return -1;
  }

  uint64_t Mask {};
  if (!FaultSafeUserMemAccess::TryCopyFromUser(&Mask, GuestMask, sizeof(Mask))) {
    errno = EFAULT;
    return -1;
  }

  auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
  auto Delegator = FEX::HLE::_SyscallHandler->GetSignalDelegator();

  FEX::HLE::SignalDelegator::TemporarySigMask Temporary;
  int64_t Result = -1;
  int Error = EINTR;
  if (Delegator->BeginTemporarySigMask(Thread, Mask, &Temporary)) {
    Result = HostCall(&Temporary.HostMask, sizeof(Temporary.HostMask));
    Error = errno;
  }
  Delegator->EndTemporarySigMask(Thread, Temporary);
  errno = Error;
  return Result;
}
} // namespace FEX::HLE
