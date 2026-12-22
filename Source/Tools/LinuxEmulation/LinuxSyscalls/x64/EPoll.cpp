// SPDX-License-Identifier: MIT
/*
$info$
meta: LinuxSyscalls|syscalls-x86-64 ~ x86-64 specific syscall implementations
tags: LinuxSyscalls|syscalls-x86-64
$end_info$
*/

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/TemporarySigMask.h"
#include "LinuxSyscalls/Types.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/Types.h"

#include <FEXCore/Utils/X64SyscallHelpers.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstdint>
#include <stddef.h>
#include <sys/epoll.h>
#include <syscall.h>
#include <unistd.h>

struct timespec;
namespace FEXCore::Core {
struct CpuStateFrame;
}

namespace FEX::HLE::x64 {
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

  bool CopyEpollEventsToGuest(FEX::HLE::epoll_event_x86* GuestEvents, const struct epoll_event* HostEvents, size_t Count) {
    if (Count > 0 && !GuestEvents) {
      return false;
    }
    for (size_t i = 0; i < Count; ++i) {
      const FEX::HLE::epoll_event_x86 GuestEvent = HostEvents[i];
      if (!FaultSafeUserMemAccess::TryCopyToUser(&GuestEvents[i], &GuestEvent, sizeof(GuestEvent))) {
        return false;
      }
    }
    return true;
  }
} // namespace

void RegisterEpoll(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL_X64(
    epoll_wait, [](FEXCore::Core::CpuStateFrame* Frame, int epfd, FEX::HLE::epoll_event_x86* events, int maxevents, int timeout) -> uint64_t {
      const auto Check = FEXCore::Utils::X64Syscall::ValidateEpollWaitArgs(reinterpret_cast<uint64_t>(events), maxevents);
      if (Check.Errno != 0) {
        return static_cast<uint64_t>(static_cast<int64_t>(Check.Errno));
      }
      EpollEventBuffer Events(Check.EffectiveMaxEvents);
      uint64_t Result = ::syscall(SYSCALL_DEF(epoll_pwait), epfd, Events.Data, Check.EffectiveMaxEvents, timeout, nullptr, 8);

      if (FEXCore::Utils::X64Syscall::ShouldWriteBackResult(Result)) {
        if (!CopyEpollEventsToGuest(events, Events.Data, Result)) {
          return -EFAULT;
        }
      }
      SYSCALL_ERRNO();
    });

  REGISTER_SYSCALL_IMPL_X64(epoll_ctl, [](FEXCore::Core::CpuStateFrame* Frame, int epfd, int op, int fd, FEX::HLE::epoll_event_x86* event) -> uint64_t {
    struct epoll_event Event {};
    struct epoll_event* EventPtr {};
    if (event) {
      FEX::HLE::epoll_event_x86 GuestEvent = Event;
      if (!FaultSafeUserMemAccess::TryCopyFromUser(&GuestEvent, event, sizeof(GuestEvent))) {
        return -EFAULT;
      }
      Event = GuestEvent;
      EventPtr = &Event;
    }
    uint64_t Result = ::syscall(SYSCALL_DEF(epoll_ctl), epfd, op, fd, EventPtr);
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL_X64(epoll_pwait,
                            [](FEXCore::Core::CpuStateFrame* Frame, int epfd, FEX::HLE::epoll_event_x86* events, int maxevent, int timeout,
                               const uint64_t* sigmask, size_t sigsetsize) -> uint64_t {
                              const auto Check = FEXCore::Utils::X64Syscall::ValidateEpollWaitArgs(reinterpret_cast<uint64_t>(events), maxevent);
                              if (Check.Errno != 0) {
                                return static_cast<uint64_t>(static_cast<int64_t>(Check.Errno));
                              }
                              EpollEventBuffer Events(Check.EffectiveMaxEvents);

                              uint64_t Result =
                                SyscallWithTemporarySigMask(Frame, sigmask, sigsetsize, [&](const uint64_t* Mask, size_t Size) {
                                  return ::syscall(SYSCALL_DEF(epoll_pwait), epfd, Events.Data, Check.EffectiveMaxEvents, timeout, Mask, Size);
                                });

                              if (FEXCore::Utils::X64Syscall::ShouldWriteBackResult(Result)) {
                                if (!CopyEpollEventsToGuest(events, Events.Data, Result)) {
                                  return -EFAULT;
                                }
                              }

                              SYSCALL_ERRNO();
                            });

  REGISTER_SYSCALL_IMPL_X64(epoll_pwait2,
                            [](FEXCore::Core::CpuStateFrame* Frame, int epfd, FEX::HLE::epoll_event_x86* events, int maxevent,
                               timespec* timeout, const uint64_t* sigmask, size_t sigsetsize) -> uint64_t {
                              const auto Check = FEXCore::Utils::X64Syscall::ValidateEpollWaitArgs(reinterpret_cast<uint64_t>(events), maxevent);
                              if (Check.Errno != 0) {
                                return static_cast<uint64_t>(static_cast<int64_t>(Check.Errno));
                              }
                              EpollEventBuffer Events(Check.EffectiveMaxEvents);

                              uint64_t Result =
                                SyscallWithTemporarySigMask(Frame, sigmask, sigsetsize, [&](const uint64_t* Mask, size_t Size) {
                                  return ::syscall(SYSCALL_DEF(epoll_pwait2), epfd, Events.Data, Check.EffectiveMaxEvents, timeout, Mask, Size);
                                });

                              if (FEXCore::Utils::X64Syscall::ShouldWriteBackResult(Result)) {
                                if (!CopyEpollEventsToGuest(events, Events.Data, Result)) {
                                  return -EFAULT;
                                }
                              }

                              SYSCALL_ERRNO();
                            });
}
} // namespace FEX::HLE::x64
