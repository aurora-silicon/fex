// SPDX-License-Identifier: MIT
/*
$info$
meta: LinuxSyscalls|syscalls-x86-32 ~ x86-32 specific syscall implementations
tags: LinuxSyscalls|syscalls-x86-32
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/TemporarySigMask.h"
#include "LinuxSyscalls/Types.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Types.h"
#include "LinuxSyscalls/x64/Syscalls.h"

#include <FEXCore/Utils/X32CompatSyscallHelpers.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstdint>
#include <sys/epoll.h>
#include <syscall.h>
#include <time.h>
#include <unistd.h>

ARG_TO_STR(FEX::HLE::x32::compat_ptr<FEX::HLE::x32::epoll_event32>, "%lx")
ARG_TO_STR(FEX::HLE::x32::compat_ptr<struct timespec>, "%lx")

namespace FEXCore::Core {
struct CpuStateFrame;
}

namespace FEX::HLE::x32 {
namespace {
  constexpr size_t StackEventLimit = 64;

  struct EpollEventBuffer {
    std::array<struct epoll_event, StackEventLimit> StackEvents;
    fextl::vector<struct epoll_event> HeapEvents;
    struct epoll_event* Data {};

    explicit EpollEventBuffer(int MaxEvents) {
      if (MaxEvents > 0) {
        if (static_cast<size_t>(MaxEvents) <= StackEvents.size()) {
          Data = StackEvents.data();
        } else {
          HeapEvents.resize(MaxEvents);
          Data = HeapEvents.data();
        }
      }
    }
  };

  bool CopyEpollEventsToGuest(compat_ptr<epoll_event32> GuestEvents, const struct epoll_event* HostEvents, size_t Count) {
    for (size_t i = 0; i < Count; ++i) {
      const epoll_event32 GuestEvent = HostEvents[i];
      if (!FaultSafeUserMemAccess::TryCopyToUser(&GuestEvents[i], &GuestEvent, sizeof(GuestEvent))) {
        return false;
      }
    }
    return true;
  }
} // namespace

void RegisterEpoll(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X32(
    epoll_wait,
    [](FEXCore::Core::CpuStateFrame* Frame, int epfd, compat_ptr<FEX::HLE::x32::epoll_event32> events, int maxevents, int timeout) -> uint64_t {
      const auto Check = FEXCore::Utils::X32Compat::ValidateEpollWaitArgs(events.Ptr, maxevents);
      if (Check.Errno != 0) {
        return Check.Errno;
      }
      EpollEventBuffer Events(Check.EffectiveMaxEvents);
      uint64_t Result = ::syscall(SYSCALL_DEF(epoll_pwait), epfd, Events.Data, Check.EffectiveMaxEvents, timeout, nullptr, 8);

      if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
        if (!CopyEpollEventsToGuest(events, Events.Data, Result)) {
          return -EFAULT;
        }
      }
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(
    epoll_ctl, [](FEXCore::Core::CpuStateFrame* Frame, int epfd, int op, int fd, compat_ptr<FEX::HLE::x32::epoll_event32> event) -> uint64_t {
      struct epoll_event Event {};
      struct epoll_event* EventPtr {};
      if (event) {
        alignas(epoll_event32) unsigned char Raw[sizeof(epoll_event32)];
        if (!FaultSafeUserMemAccess::TryCopyFromUser(Raw, static_cast<const epoll_event32*>(event), sizeof(epoll_event32))) {
          return -EFAULT;
        }
        Event = *reinterpret_cast<const epoll_event32*>(Raw);
        EventPtr = &Event;
      }
      uint64_t Result = ::syscall(SYSCALL_DEF(epoll_ctl), epfd, op, fd, EventPtr);
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X32(epoll_pwait,
                            [](FEXCore::Core::CpuStateFrame* Frame, int epfd, compat_ptr<FEX::HLE::x32::epoll_event32> events, int maxevent,
                               int timeout, const uint64_t* sigmask, size_t sigsetsize) -> uint64_t {
                              const auto Check = FEXCore::Utils::X32Compat::ValidateEpollWaitArgs(events.Ptr, maxevent);
                              if (Check.Errno != 0) {
                                return Check.Errno;
                              }
                              EpollEventBuffer Events(Check.EffectiveMaxEvents);

                              uint64_t Result =
                                SyscallWithTemporarySigMask(Frame, sigmask, sigsetsize, [&](const uint64_t* Mask, size_t Size) {
                                  return ::syscall(SYSCALL_DEF(epoll_pwait), epfd, Events.Data, Check.EffectiveMaxEvents, timeout, Mask, Size);
                                });

                              if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
                                if (!CopyEpollEventsToGuest(events, Events.Data, Result)) {
                                  return -EFAULT;
                                }
                              }

                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X32(epoll_pwait2,
                            [](FEXCore::Core::CpuStateFrame* Frame, int epfd, compat_ptr<FEX::HLE::x32::epoll_event32> events, int maxevent,
                               compat_ptr<struct timespec> timeout, const uint64_t* sigmask, size_t sigsetsize) -> uint64_t {
                              const auto Check = FEXCore::Utils::X32Compat::ValidateEpollWaitArgs(events.Ptr, maxevent);
                              if (Check.Errno != 0) {
                                return Check.Errno;
                              }
                              EpollEventBuffer Events(Check.EffectiveMaxEvents);

                              // Linux x86-32 SYS_epoll_pwait2 (#441) takes a 64-bit __kernel_timespec.
                              struct timespec tp64 {};
                              struct timespec* timed_ptr {};
                              if (timeout) {
                                if (!FaultSafeUserMemAccess::TryCopyFromUser(&tp64, static_cast<const struct timespec*>(timeout), sizeof(tp64))) {
                                  return -EFAULT;
                                }
                                timed_ptr = &tp64;
                              }

                              uint64_t Result =
                                SyscallWithTemporarySigMask(Frame, sigmask, sigsetsize, [&](const uint64_t* Mask, size_t Size) {
                                  return ::syscall(SYSCALL_DEF(epoll_pwait2), epfd, Events.Data, Check.EffectiveMaxEvents, timed_ptr, Mask, Size);
                                });

                              if (FEXCore::Utils::X32Compat::ShouldWriteBackResult(Result)) {
                                if (!CopyEpollEventsToGuest(events, Events.Data, Result)) {
                                  return -EFAULT;
                                }
                              }

                              SYSCALL_ERRNO();
                            });
}
} // namespace FEX::HLE::x32
