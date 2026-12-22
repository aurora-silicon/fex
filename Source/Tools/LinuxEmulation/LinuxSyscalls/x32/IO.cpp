// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-32
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"

#include <FEXCore/Utils/X32FDIOFSHelpers.h>

#include <cerrno>
#include <linux/aio_abi.h>
#include <stdint.h>
#include <syscall.h>
#include <unistd.h>

namespace FEX::HLE::x32 {
void RegisterIO(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X32(io_getevents,
                            [](FEXCore::Core::CpuStateFrame* Frame, aio_context_t ctx_id, int32_t min_nr, int32_t nr, struct io_event* events,
                               struct timespec32* timeout) -> uint64_t {
                              struct timespec* timeout_ptr {};
                              struct timespec tp64 {};
                              if (timeout) {
                                struct timespec32 tp32 {};
                                if (!FaultSafeUserMemAccess::TryCopyFromUser(&tp32, timeout, sizeof(tp32))) {
                                  return -EFAULT;
                                }
                                tp64 = tp32;
                                timeout_ptr = &tp64;
                              }

                              uint64_t Result = ::syscall(SYSCALL_DEF(io_getevents), ctx_id, FEXCore::Utils::X32FDIOFS::SignExtendCompatLong(min_nr),
                                                          FEXCore::Utils::X32FDIOFS::SignExtendCompatLong(nr), events, timeout_ptr);
                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(io_pgetevents,
                            [](FEXCore::Core::CpuStateFrame* Frame, aio_context_t ctx_id, int32_t min_nr, int32_t nr, struct io_event* events,
                               struct timespec32* timeout, const FEXCore::Utils::X32FDIOFS::CompatAioSigSet32* usig) -> uint64_t {
                              struct timespec* timeout_ptr {};
                              struct timespec tp64 {};
                              if (timeout) {
                                struct timespec32 tp32 {};
                                if (!FaultSafeUserMemAccess::TryCopyFromUser(&tp32, timeout, sizeof(tp32))) {
                                  return -EFAULT;
                                }
                                tp64 = tp32;
                                timeout_ptr = &tp64;
                              }

                              FEXCore::Utils::X32FDIOFS::HostAioSigSet HostSig {};
                              FEXCore::Utils::X32FDIOFS::HostAioSigSet* HostSigPtr {};
                              if (usig) {
                                FEXCore::Utils::X32FDIOFS::CompatAioSigSet32 GuestSig {};
                                if (!FaultSafeUserMemAccess::TryCopyFromUser(&GuestSig, usig, sizeof(GuestSig))) {
                                  return -EFAULT;
                                }
                                HostSig = FEXCore::Utils::X32FDIOFS::TranslateAioSigSet32(GuestSig);
                                HostSigPtr = &HostSig;
                              }

                              uint64_t Result = ::syscall(SYSCALL_DEF(io_pgetevents), ctx_id, FEXCore::Utils::X32FDIOFS::SignExtendCompatLong(min_nr),
                                                          FEXCore::Utils::X32FDIOFS::SignExtendCompatLong(nr), events, timeout_ptr, HostSigPtr);
                              SYSCALL_ERRNO();
                            });

  if (Handler->IsHostKernelVersionAtLeast(5, 1, 0)) {
    REGISTER_SYSCALL_IMPL_X32(io_pgetevents_time64,
                              [](FEXCore::Core::CpuStateFrame* Frame, aio_context_t ctx_id, int32_t min_nr, int32_t nr, struct io_event* events,
                                 const struct timespec* timeout, const FEXCore::Utils::X32FDIOFS::CompatAioSigSet32* usig) -> uint64_t {
                                FEXCore::Utils::X32FDIOFS::HostAioSigSet HostSig {};
                                FEXCore::Utils::X32FDIOFS::HostAioSigSet* HostSigPtr {};
                                if (usig) {
                                  FEXCore::Utils::X32FDIOFS::CompatAioSigSet32 GuestSig {};
                                  if (!FaultSafeUserMemAccess::TryCopyFromUser(&GuestSig, usig, sizeof(GuestSig))) {
                                    return -EFAULT;
                                  }
                                  HostSig = FEXCore::Utils::X32FDIOFS::TranslateAioSigSet32(GuestSig);
                                  HostSigPtr = &HostSig;
                                }

                                uint64_t Result = ::syscall(SYSCALL_DEF(io_pgetevents), ctx_id,
                                                            FEXCore::Utils::X32FDIOFS::SignExtendCompatLong(min_nr),
                                                            FEXCore::Utils::X32FDIOFS::SignExtendCompatLong(nr), events, timeout, HostSigPtr);
                                SYSCALL_ERRNO();
                              });
  }
}
} // namespace FEX::HLE::x32
