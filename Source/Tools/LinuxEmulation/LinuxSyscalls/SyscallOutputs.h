// SPDX-License-Identifier: MIT
/*
$info$
category: LinuxSyscalls ~ Linux syscall emulation, marshaling and passthrough
tags: LinuxSyscalls|common
desc: Which guest memory the kernel can write in each system call
$end_info$
*/
#pragma once

#include "LinuxSyscalls/x32/SyscallsEnum.h"
#include "LinuxSyscalls/x64/SyscallsEnum.h"

#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <type_traits>
#include <unistd.h>

namespace FEX::HLE {
// Guest memory that a system call can have the kernel write
struct SyscallOutput {
  enum class OutputType : uint8_t {
    None,
    // Size bytes
    Fixed,
    // Size bytes for each element. The argument Count has their number.
    Array,
    // The same, but the kernel takes the number as 32 bits. The upper half of the register can have anything.
    Array32,
    // The argument Count points to a uint32_t with the size. No more than Size bytes are written, if that isn't 0.
    SizedByPointer,
    // One bit for each element, in whole words of Size bytes
    BitSet,
    IOVecs,
    Message,
    Messages,
    // It depends on the values of the arguments, see ForEachOutputOfSyscall
    Special,
  };
  OutputType Type {};
  // Numbers of the arguments, from 1 on
  uint8_t Address {};
  uint8_t Count {};
  uint16_t Size {};
};

using SyscallOutputs = std::array<SyscallOutput, 4>;

// The size of sockaddr_storage. The kernel has no longer addresses, but programs can pass any size.
inline constexpr uint16_t MAX_SOCKET_ADDRESS = 128;

// Calls that aren't here don't write guest memory, or only FEX does it, for example for the signal calls, arch_prctl and perf_event_open. A
// store by FEX faults like one by the guest. For some of the calls that are here FEX also gives the kernel a buffer of its own, but not in
// both modes or not for all arguments, and it does no harm to have them.
//
// Not covered:
// - The TID and the pidfd that the kernel stores for a fork. ForkGuest makes their pages writable itself.
// - The buffers of io_uring, also those that are written during io_uring_enter.
// - What the kernel writes after the call: buffers of aio, and robust futexes when a 64-bit thread exits.
// - Addresses in the structures of getsockopt, setsockopt and ptrace.
template<bool Is64Bit>
inline constexpr auto SyscallOutputTable = [] {
  using enum SyscallOutput::OutputType;
  std::array<SyscallOutputs, 512> Table {};
  auto Set = [&Table](int64_t Number64, int64_t Number32, std::initializer_list<SyscallOutput> Outputs) {
    // The number is -1 if there is no such system call
    const int64_t Number = Is64Bit ? Number64 : Number32;
    if (Number >= 0) {
      std::copy(Outputs.begin(), Outputs.end(), Table.at(Number).begin());
    }
  };
  auto Bytes = [](uint8_t Address, uint16_t Size) {
    return SyscallOutput {Fixed, Address, 0, Size};
  };
  auto Elements = [](uint8_t Address, uint8_t Count, uint16_t Size = 1) {
    return SyscallOutput {Array, Address, Count, Size};
  };
  auto Elements32 = [](uint8_t Address, uint8_t Count, uint16_t Size = 1) {
    return SyscallOutput {Array32, Address, Count, Size};
  };
  auto SizedBy = [](uint8_t Address, uint8_t SizeAddress, uint16_t MaxSize = 0) {
    return SyscallOutput {SizedByPointer, Address, SizeAddress, MaxSize};
  };
  constexpr uint16_t WORD = Is64Bit ? 8 : 4;
  // FEX passes some calls of 32-bit programs to the host as they are, and that one has 64-bit words
  constexpr uint16_t HOST_WORD = 8;
  auto Bits = [](uint8_t Address, uint8_t Count) {
    return SyscallOutput {BitSet, Address, Count, WORD};
  };

  constexpr uint16_t TIMESPEC = 2 * WORD;
  constexpr uint16_t TIMESPEC64 = 16;
  constexpr uint16_t ITIMERSPEC = 2 * TIMESPEC;
  constexpr uint16_t RUSAGE = Is64Bit ? 144 : 72;
  constexpr uint16_t STAT = Is64Bit ? 144 : 64;
  constexpr uint16_t STAT64 = 96;
  constexpr uint16_t STATFS = Is64Bit ? 120 : 64;
  constexpr uint16_t TIMEX = Is64Bit ? 208 : 128;
  constexpr uint16_t SIGINFO = 128;
  constexpr uint16_t MMSGHDR = Is64Bit ? 64 : 32;
  // Larger than any structure that the call has
  constexpr uint16_t ANY_STRUCT = 256;

#define SET(name, ...) Set(FEX::HLE::x64::SYSCALL_x64_##name, FEX::HLE::x32::SYSCALL_x86_##name, {__VA_ARGS__})
#define SET_X64(name, ...) Set(FEX::HLE::x64::SYSCALL_x64_##name, -1, {__VA_ARGS__})
  // Files
  SET(read, Elements(2, 3));
  SET(pread_64, Elements(2, 3));
  SET(readv, {IOVecs, 2, 3});
  SET(preadv, {IOVecs, 2, 3});
  SET(preadv2, {IOVecs, 2, 3});
  SET(getdents, Elements32(2, 3));
  SET(getdents64, Elements32(2, 3));
  SET(readdir, Bytes(2, 268));
  SET(_llseek, Bytes(4, 8));
  SET(sendfile, Bytes(3, WORD));
  SET(sendfile64, Bytes(3, 8));
  SET(splice, Bytes(2, 8), Bytes(4, 8));
  SET(copy_file_range, Bytes(2, 8), Bytes(4, 8));
  // Only if the pipe is read. Otherwise these are pages to write, but that is rare enough to not tell it apart.
  SET(vmsplice, {IOVecs, 2, 3});
  SET(ioctl, {Special});
  SET(fcntl, {Special});
  SET(fcntl64, {Special});
  SET(stat, Bytes(2, STAT));
  SET(fstat, Bytes(2, STAT));
  SET(lstat, Bytes(2, STAT));
  SET_X64(newfstatat, Bytes(3, STAT));
  SET(oldstat, Bytes(2, 32));
  SET(oldfstat, Bytes(2, 32));
  SET(oldlstat, Bytes(2, 32));
  SET(stat64, Bytes(2, STAT64));
  SET(fstat64, Bytes(2, STAT64));
  SET(lstat64, Bytes(2, STAT64));
  SET(fstatat_64, Bytes(3, STAT64));
  SET(statx, Bytes(5, 256));
  SET(statfs, Bytes(2, STATFS));
  SET(fstatfs, Bytes(2, STATFS));
  SET(statfs64, Bytes(3, 84));
  SET(fstatfs64, Bytes(3, 84));
  SET(ustat, Bytes(2, 32));
  SET(cachestat, Bytes(3, 40));
  SET(getcwd, Elements(1, 2));
  SET(readlink, Elements32(2, 3));
  SET(readlinkat, Elements32(3, 4));
  SET(getxattr, Elements(3, 4));
  SET(lgetxattr, Elements(3, 4));
  SET(fgetxattr, Elements(3, 4));
  SET(getxattrat, {Special});
  SET(listxattr, Elements(2, 3));
  SET(llistxattr, Elements(2, 3));
  SET(flistxattr, Elements(2, 3));
  SET(listxattrat, Elements(4, 5));
  SET(name_to_handle_at, Bytes(3, 136), Bytes(4, 8));
  SET(lookup_dcookie, Elements(2, 3));
  SET(statmount, Elements(2, 3));
  SET(listmount, Elements(2, 3, 8));
  SET(quotactl, Bytes(4, ANY_STRUCT));
  SET(quotactl_fd, Bytes(4, ANY_STRUCT));
  SET(pipe, Bytes(1, 8));
  SET(pipe2, Bytes(1, 8));
  SET(poll, Elements32(1, 2, 8));
  SET(ppoll, Elements32(1, 2, 8), Bytes(3, TIMESPEC));
  SET(ppoll_time64, Elements32(1, 2, 8), Bytes(3, TIMESPEC64));
  // In 32 bit this gets a pointer to the arguments, and FEX copies the results
  SET_X64(select, Bits(2, 1), Bits(3, 1), Bits(4, 1), Bytes(5, TIMESPEC));
  SET(_newselect, Bits(2, 1), Bits(3, 1), Bits(4, 1), Bytes(5, TIMESPEC));
  SET(pselect6, Bits(2, 1), Bits(3, 1), Bits(4, 1), Bytes(5, TIMESPEC));
  SET(pselect6_time64, Bits(2, 1), Bits(3, 1), Bits(4, 1), Bytes(5, TIMESPEC64));
  SET(epoll_wait, Elements32(2, 3, 12));
  SET(epoll_pwait, Elements32(2, 3, 12));
  SET(epoll_pwait2, Elements32(2, 3, 12));
  SET(io_setup, Bytes(2, HOST_WORD));
  SET(io_submit, {Special});
  SET(io_getevents, Elements(4, 3, 32));
  SET(io_pgetevents, Elements(4, 3, 32));
  SET(io_pgetevents_time64, Elements(4, 3, 32));
  SET(io_cancel, Bytes(3, 32));
  SET(io_uring_setup, Bytes(2, 120));
  SET(io_uring_register, {Special});

  // Sockets
  SET_X64(accept, SizedBy(2, 3, MAX_SOCKET_ADDRESS), Bytes(3, 4));
  SET(accept4, SizedBy(2, 3, MAX_SOCKET_ADDRESS), Bytes(3, 4));
  SET(getsockname, SizedBy(2, 3, MAX_SOCKET_ADDRESS), Bytes(3, 4));
  SET(getpeername, SizedBy(2, 3, MAX_SOCKET_ADDRESS), Bytes(3, 4));
  SET(getsockopt, {Special});
  SET(socketpair, Bytes(4, 8));
  SET(recvfrom, Elements(2, 3), SizedBy(5, 6, MAX_SOCKET_ADDRESS), Bytes(6, 4));
  SET(recvmsg, {Message, 2});
  SET(recvmmsg, {Messages, 2, 3}, Bytes(5, TIMESPEC));
  SET(recvmmsg_time64, {Messages, 2, 3}, Bytes(5, TIMESPEC64));
  // Stores the size of each message in the array
  SET(sendmmsg, Elements32(2, 3, MMSGHDR));
  SET(socketcall, {Special});

  // Memory and processes
  SET(mincore, {Special});
  SET(madvise, {Special});
  SET(process_madvise, {Special});
  SET(get_mempolicy, Bytes(1, 4), {BitSet, 2, 3, HOST_WORD});
  SET(move_pages, Elements(5, 2, 4));
  SET(process_vm_readv, {IOVecs, 2, 3});
  SET(process_vm_writev, {Special});
  SET(wait4, Bytes(2, 4), Bytes(4, RUSAGE));
  SET(waitpid, Bytes(2, 4));
  SET(waitid, Bytes(3, SIGINFO), Bytes(5, RUSAGE));
  SET(getrusage, Bytes(2, RUSAGE));
  SET(getrlimit, Bytes(2, 2 * WORD));
  SET(ugetrlimit, Bytes(2, 2 * WORD));
  SET(prlimit_64, Bytes(4, 16));
  SET(ptrace, Bytes(4, 512));
  SET(prctl, {Special});
  SET(futex, {Special});
  SET(futex_time64, {Special});
  SET(futex_wake, {Special});
  SET(futex_wait, {Special});
  SET(futex_waitv, {Special});
  SET(futex_requeue, {Special});
  SET(get_robust_list, Bytes(2, WORD), Bytes(3, WORD));
  SET(getcpu, Bytes(1, 4), Bytes(2, 4));
  SET(sched_getparam, Bytes(2, 4));
  SET(sched_getattr, Elements32(2, 3));
  // The size that the kernel knows, if the one in the structure is wrong
  SET(sched_setattr, Bytes(2, 4));
  SET(sched_getaffinity, Elements32(3, 2));
  SET(sched_rr_get_interval, Bytes(2, TIMESPEC));
  SET(sched_rr_get_interval_time64, Bytes(2, TIMESPEC64));
  // In 32 bit this would have 2 bytes for each, but the host's call stores 4
  SET(getgroups, Elements32(2, 1, 4));
  SET(getgroups32, Elements32(2, 1, 4));
  SET(getresuid, Bytes(1, 4), Bytes(2, 4), Bytes(3, 4));
  SET(getresgid, Bytes(1, 4), Bytes(2, 4), Bytes(3, 4));
  SET(getresuid32, Bytes(1, 4), Bytes(2, 4), Bytes(3, 4));
  SET(getresgid32, Bytes(1, 4), Bytes(2, 4), Bytes(3, 4));
  SET(capget, Bytes(1, 8), Bytes(2, 24));
  // The version that the kernel knows, if the one in the structure is wrong
  SET(capset, Bytes(1, 4));
  SET(rt_sigtimedwait, Bytes(2, SIGINFO));
  SET(rt_sigtimedwait_time64, Bytes(2, SIGINFO));
  SET(rt_sigpending, Elements(1, 2));

  // Time
  SET(time, Bytes(1, WORD));
  SET(times, Bytes(1, 4 * WORD));
  SET(gettimeofday, Bytes(1, TIMESPEC), Bytes(2, 8));
  SET(clock_gettime, Bytes(2, TIMESPEC));
  SET(clock_gettime64, Bytes(2, TIMESPEC64));
  SET(clock_getres, Bytes(2, TIMESPEC));
  SET(clock_getres_time64, Bytes(2, TIMESPEC64));
  SET(clock_adjtime, Bytes(2, TIMEX));
  SET(clock_adjtime64, Bytes(2, 208));
  SET(adjtimex, Bytes(1, TIMEX));
  SET(nanosleep, Bytes(2, TIMESPEC));
  SET(clock_nanosleep, Bytes(4, TIMESPEC));
  SET(clock_nanosleep_time64, Bytes(4, TIMESPEC64));
  SET(getitimer, Bytes(2, ITIMERSPEC));
  SET(setitimer, Bytes(3, ITIMERSPEC));
  SET(timer_create, Bytes(3, 4));
  SET(timer_gettime, Bytes(2, ITIMERSPEC));
  SET(timer_gettime64, Bytes(2, 2 * TIMESPEC64));
  SET(timer_settime, Bytes(4, ITIMERSPEC));
  SET(timer_settime64, Bytes(4, 2 * TIMESPEC64));
  SET(timerfd_gettime, Bytes(2, ITIMERSPEC));
  SET(timerfd_gettime64, Bytes(2, 2 * TIMESPEC64));
  SET(timerfd_settime, Bytes(4, ITIMERSPEC));
  SET(timerfd_settime64, Bytes(4, 2 * TIMESPEC64));

  // Message queues, semaphores and shared memory
  SET(mq_timedreceive, Elements(2, 3), Bytes(4, 4));
  SET(mq_timedreceive_time64, Elements(2, 3), Bytes(4, 4));
  SET(mq_getsetattr, Bytes(3, 8 * WORD));
  SET(msgrcv, {Special});
  SET(msgctl, Bytes(3, ANY_STRUCT));
  SET(shmctl, Bytes(3, ANY_STRUCT));
  SET(semctl, {Special});
  SET(ipc, {Special});

  // Others
  SET(getrandom, Elements(1, 2));
  SET(uname, Bytes(1, 390));
  SET(olduname, Bytes(1, 325));
  SET(oldolduname, Bytes(1, 45));
  SET(sysinfo, Bytes(1, Is64Bit ? 112 : 64));
  SET(syslog, Elements32(2, 3));
  SET(keyctl, {Special});
  SET(bpf, {Special});
  SET(lsm_get_self_attr, SizedBy(2, 3), Bytes(3, 4));
  SET(lsm_list_modules, SizedBy(1, 2), Bytes(2, 4));
#undef SET_X64
#undef SET
  return Table;
}();

template<bool Is64Bit>
constexpr bool HasSyscallOutputs(uint64_t Number) {
  const auto& Table = SyscallOutputTable<Is64Bit>;
  return Number < Table.size() && Table[Number][0].Type != SyscallOutput::OutputType::None;
}

// Args has the number of the system call and then its arguments. Fn gets the address and the size of the memory, and if the size is known.
// If it isn't, that much is written at most, or in rare cases more.
//
// Structures that say where the output goes are read from guest memory here. The kernel reads them again, so if another thread changes them
// meanwhile, it can write other memory.
template<bool Is64Bit>
void ForEachOutputOfSyscall(const std::array<uint64_t, 7>& Args, auto&& Fn) {
  using enum SyscallOutput::OutputType;
  using Word = std::conditional_t<Is64Bit, uint64_t, uint32_t>;
  struct IOVec {
    Word Address;
    Word Size;
  };
  struct MessageHeader {
    Word Name;
    uint32_t NameSize;
    Word IOVecs;
    Word NumIOVecs;
    Word Control;
    Word ControlSize;
    uint32_t Flags;
  };
  struct MessageAndSize {
    MessageHeader Header;
    uint32_t Size;
  };
  static_assert(sizeof(MessageHeader) == (Is64Bit ? 56 : 28));
  static_assert(sizeof(MessageAndSize) == (Is64Bit ? 64 : 32));
  // As in the kernel
  constexpr uint64_t MAX_ELEMENTS = 1024;
  constexpr uint64_t UNKNOWN_SIZE = 64 * 1024;

  auto Read = [](auto& Value, uint64_t Address) {
    return FEXCore::FaultSafeGuestRead::CopyGuestBytes(&Value, reinterpret_cast<const void*>(Address), sizeof(Value)) == sizeof(Value);
  };
  auto VisitArray = [&](uint64_t Address, uint64_t Count, uint64_t ElementSize) {
    uint64_t Size;
    Fn(Address, __builtin_mul_overflow(Count, ElementSize, &Size) ? ~0ULL : Size, true);
  };
  auto VisitSizedByPointer = [&](uint64_t Address, uint64_t SizeAddress, uint32_t MaxSize) {
    uint32_t Size;
    if (Address != 0 && Read(Size, SizeAddress)) {
      Fn(Address, MaxSize != 0 ? std::min(Size, MaxSize) : Size, true);
    }
  };
  auto VisitBitSet = [&](uint64_t Address, uint64_t Count, uint64_t WordSize) {
    // The kernel doesn't write more than it has file descriptors, but many programs pass a number that is much larger than that.
    const uint64_t WordBits = WordSize * 8;
    const uint64_t Size = (std::min(Count, UNKNOWN_SIZE * 8) + WordBits - 1) / WordBits * WordSize;
    Fn(Address, Size, Count <= MAX_ELEMENTS);
  };
  auto VisitIOVecs = [&](uint64_t Address, uint64_t Count) {
    IOVec Entry;
    for (uint64_t i = 0; i < std::min(Count, MAX_ELEMENTS) && Read(Entry, Address + i * sizeof(Entry)); ++i) {
      Fn(Entry.Address, Entry.Size, true);
    }
  };
  auto VisitMessage = [&](uint64_t Address) {
    MessageHeader Header;
    if (!Read(Header, Address)) {
      return false;
    }
    Fn(Address, sizeof(Header), true);
    // Without an address the sizes don't count and can be anything.
    if (Header.Name != 0) {
      Fn(Header.Name, std::min<uint32_t>(Header.NameSize, MAX_SOCKET_ADDRESS), true);
    }
    if (Header.Control != 0) {
      Fn(Header.Control, Header.ControlSize, true);
    }
    VisitIOVecs(Header.IOVecs, Header.NumIOVecs);
    return true;
  };
  auto VisitMessages = [&](uint64_t Address, uint64_t Count) {
    for (uint64_t i = 0; i < std::min(Count, MAX_ELEMENTS) && VisitMessage(Address + i * sizeof(MessageAndSize)); ++i) {
      // The size follows the header
      Fn(Address + i * sizeof(MessageAndSize), sizeof(MessageAndSize), true);
    }
  };
  auto VisitGetSockOpt = [&](uint32_t Level, uint32_t Name, uint64_t Address, uint64_t SizeAddress) {
    constexpr uint32_t LEVEL_SOCKET = 1;
    constexpr uint32_t GET_FILTER = 26;
    // For this one the size is a number of instructions, which have 8 bytes
    const bool IsFilter = Level == LEVEL_SOCKET && Name == GET_FILTER;
    uint32_t Size;
    if (Address != 0 && Read(Size, SizeAddress)) {
      VisitArray(Address, Size, IsFilter ? 8 : 1);
    }
    Fn(SizeAddress, 4, true);
  };
  // For futex_waitv and the other new calls
  auto VisitFutex = [&](uint64_t Address, uint64_t Flags) {
    constexpr uint64_t FLAG_NUMA = 4;
    constexpr uint64_t FLAG_PRIVATE = 128;
    if (Flags & FLAG_NUMA) {
      // The kernel can store a node behind the value
      Fn(Address, 8, true);
    } else if (!(Flags & FLAG_PRIVATE)) {
      Fn(Address, 4, true);
    }
  };
  // A structure that only the device or the file system knows. Each word in it can be the address of a buffer, and more data can follow it.
  auto VisitUnknownStructure = [&](uint64_t Address, uint64_t Size) {
    if (Address < FEXCore::Utils::FEX_PAGE_SIZE) {
      // Some ioctls take a number
      return;
    }
    std::array<Word, 64> Words;
    const auto Known = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Words.data(), reinterpret_cast<const void*>(Address),
                                                                   std::min<uint64_t>(Size, sizeof(Words)));
    Fn(Address, std::max(Size, UNKNOWN_SIZE), false);
    for (size_t i = 0; i < Known / sizeof(Word); ++i) {
      Fn(Words[i], UNKNOWN_SIZE, false);
    }
  };
  auto VisitSemCtl = [&](uint64_t Command, uint64_t Address) {
    constexpr uint64_t COMMAND_GETALL = 13;
    if ((Command & 0xFF) == COMMAND_GETALL) {
      Fn(Address, UNKNOWN_SIZE, false);
    } else {
      // For the others that isn't an address, or one of a structure
      Fn(Address, 128, true);
    }
  };

  auto VisitSpecial = [&] {
    constexpr uint32_t ADVICE_POPULATE_WRITE = 23;
    // The enums have the same names, but not all numbers. Those that a mode doesn't have are -1, and never match.
    const auto Is = [Number = Args[0]](int64_t Number64, int64_t Number32) {
      return static_cast<int64_t>(Number) == (Is64Bit ? Number64 : Number32);
    };
#define IS(name) Is(FEX::HLE::x64::SYSCALL_x64_##name, FEX::HLE::x32::SYSCALL_x86_##name)
    if (IS(ioctl)) {
      // Old ones don't have the size in their number. The direction in the number is wrong for some drivers, so it doesn't count.
      VisitUnknownStructure(Args[3], _IOC_SIZE(Args[2]) ? _IOC_SIZE(Args[2]) : 128);
    } else if (IS(bpf)) {
      VisitUnknownStructure(Args[2], Args[3]);
    } else if (IS(io_uring_register)) {
      // One structure or an array. The addresses can also be those of buffers, and to register them the kernel has to be able to write them.
      VisitUnknownStructure(Args[3], std::max<uint64_t>(static_cast<uint32_t>(Args[4]) * 16ULL, 128));
    } else if (IS(io_submit)) {
      // The kernel stores a key in each request, and many reads are done before the call returns. This is the host's call in both modes, so
      // the array has 64-bit addresses.
      constexpr uint64_t MAX_REQUESTS = 64 * 1024;
      constexpr uint16_t COMMAND_PREAD = 0;
      constexpr uint16_t COMMAND_PREADV = 7;
      struct {
        uint64_t Data;
        uint32_t Key;
        uint32_t Flags;
        uint16_t Command;
        uint16_t Priority;
        uint32_t FD;
        uint64_t Buffer;
        uint64_t Size;
      } Request;
      static_assert(sizeof(Request) == 40);
      uint64_t Address;
      for (uint64_t i = 0; i < std::min(Args[2], MAX_REQUESTS) && Read(Address, Args[3] + i * sizeof(Address)) && Read(Request, Address); ++i) {
        Fn(Address + offsetof(decltype(Request), Key), sizeof(Request.Key), true);
        if (Request.Command == COMMAND_PREAD) {
          Fn(Request.Buffer, Request.Size, true);
        } else if (Request.Command == COMMAND_PREADV) {
          VisitIOVecs(Request.Buffer, Request.Size);
        }
      }
    } else if (IS(getsockopt)) {
      VisitGetSockOpt(Args[2], Args[3], Args[4], Args[5]);
    } else if (IS(fcntl) || IS(fcntl64)) {
      // The kernel takes the commands of this and the next calls as 32-bit numbers. The upper half of the register can have anything.
      switch (static_cast<uint32_t>(Args[2])) {
      case 5:    // F_GETLK
      case 12:   // F_GETLK64
      case 16:   // F_GETOWN_EX
      case 17:   // F_GETOWNER_UIDS
      case 36:   // F_OFD_GETLK
      case 1035: // F_GET_RW_HINT
      case 1037: // F_GET_FILE_RW_HINT
      case 1039: // F_GETDELEG
        Fn(Args[3], 32, true);
        break;
      default: break;
      }
    } else if (IS(futex) || IS(futex_time64)) {
      constexpr uint64_t COMMAND_MASK = 0x7F;
      constexpr uint64_t FLAG_PRIVATE = 128;
      // To find a futex that isn't marked as private, the kernel needs a page that it can write, even if it only compares the value or
      // wakes threads. Otherwise it returns EFAULT for memory that isn't shared.
      const bool Shared = !(Args[2] & FLAG_PRIVATE);
      bool First = Shared;
      bool Second = false;
      switch (Args[2] & COMMAND_MASK) {
      case 3: // FUTEX_REQUEUE
      case 4: // FUTEX_CMP_REQUEUE
        Second = Shared;
        break;
      case 6:  // FUTEX_LOCK_PI
      case 7:  // FUTEX_UNLOCK_PI
      case 8:  // FUTEX_TRYLOCK_PI
      case 13: // FUTEX_LOCK_PI2
        First = true;
        break;
      case 5:  // FUTEX_WAKE_OP
      case 11: // FUTEX_WAIT_REQUEUE_PI
      case 12: // FUTEX_CMP_REQUEUE_PI
        Second = true;
        break;
      default: break;
      }
      if (First) {
        Fn(Args[1], 4, true);
      }
      if (Second) {
        Fn(Args[5], 4, true);
      }
    } else if (IS(futex_wake) || IS(futex_wait)) {
      VisitFutex(Args[1], Args[4]);
    } else if (IS(futex_waitv) || IS(futex_requeue)) {
      // Has this layout in both modes
      struct {
        uint64_t Value;
        uint64_t Address;
        uint32_t Flags;
        uint32_t Reserved;
      } Waiter;
      constexpr uint32_t MAX_WAITERS = 128;
      const uint32_t Count = IS(futex_requeue) ? 2 : std::min(static_cast<uint32_t>(Args[2]), MAX_WAITERS);
      for (uint32_t i = 0; i < Count && Read(Waiter, Args[1] + i * sizeof(Waiter)); ++i) {
        VisitFutex(Waiter.Address, Waiter.Flags);
      }
    } else if (IS(prctl)) {
      switch (static_cast<uint32_t>(Args[1])) {
      case 2:  // PR_GET_PDEATHSIG
      case 5:  // PR_GET_UNALIGN
      case 9:  // PR_GET_FPEMU
      case 11: // PR_GET_FPEXC
      case 16: // PR_GET_NAME
      case 19: // PR_GET_ENDIAN
      case 25: // PR_GET_TSC
      case 37: // PR_GET_CHILD_SUBREAPER
      case 40: // PR_GET_TID_ADDRESS
        Fn(Args[2], 16, true);
        break;
      case 62: // PR_SCHED_CORE
        Fn(Args[5], 8, true);
        break;
      case 0x41555856: // PR_GET_AUXV
        Fn(Args[2], Args[3], true);
        break;
      default: break;
      }
    } else if (IS(keyctl)) {
      switch (static_cast<uint32_t>(Args[1])) {
      case 6:  // KEYCTL_DESCRIBE
      case 11: // KEYCTL_READ
      case 17: // KEYCTL_GET_SECURITY
      case 23: // KEYCTL_DH_COMPUTE
        Fn(Args[3], Args[4], true);
        break;
      case 24: // KEYCTL_PKEY_QUERY
      case 25: // KEYCTL_PKEY_ENCRYPT
      case 26: // KEYCTL_PKEY_DECRYPT
      case 27: // KEYCTL_PKEY_SIGN
        Fn(Args[5], UNKNOWN_SIZE, false);
        break;
      case 31: // KEYCTL_CAPABILITIES
        Fn(Args[2], Args[3], true);
        break;
      default: break;
      }
    } else if (IS(madvise)) {
      if (static_cast<uint32_t>(Args[3]) == ADVICE_POPULATE_WRITE) {
        Fn(Args[1], Args[2], true);
      }
    } else if (IS(process_madvise)) {
      // If it is this process that is meant
      if (static_cast<uint32_t>(Args[4]) == ADVICE_POPULATE_WRITE) {
        VisitIOVecs(Args[2], Args[3]);
      }
    } else if (IS(process_vm_writev)) {
      // Only if this process is the one that is written. The PID can also be the TID of any of its threads.
      if (::syscall(SYS_tgkill, ::getpid(), static_cast<pid_t>(Args[1]), 0) == 0) {
        VisitIOVecs(Args[4], Args[5]);
      }
    } else if (IS(mincore)) {
      Fn(Args[3], (Args[2] + FEXCore::Utils::FEX_PAGE_SIZE - 1) / FEXCore::Utils::FEX_PAGE_SIZE, true);
    } else if (IS(getxattrat)) {
      struct {
        uint64_t Address;
        uint32_t Size;
        uint32_t Flags;
      } Buffer;
      if (Read(Buffer, Args[5])) {
        Fn(Buffer.Address, Buffer.Size, true);
      }
    } else if (IS(msgrcv)) {
      // The type of the message comes first. This is the host's call in both modes, so the type has 8 bytes.
      VisitArray(Args[2], Args[3], 1);
      Fn(Args[2] + Args[3], 8, true);
    } else if (IS(semctl)) {
      VisitSemCtl(Args[3], Args[4]);
    } else if constexpr (!Is64Bit) {
      if (IS(ipc)) {
        const uint64_t Pointer = Args[5];
        std::array<uint32_t, 2> Inner {};
        switch (Args[1] & 0xFFFF) {
        case 3: // SEMCTL
          if (Read(Inner[0], Pointer)) {
            VisitSemCtl(Args[4], Inner[0]);
          }
          break;
        case 12: // MSGRCV
          if ((Args[1] >> 16) != 0) {
            Fn(Pointer, Args[3] + sizeof(Word), true);
          } else if (Read(Inner, Pointer)) {
            Fn(Inner[0], Args[3] + sizeof(Word), true);
          }
          break;
        case 14: // MSGCTL
        case 24: // SHMCTL
          Fn(Pointer, 128, true);
          break;
        case 21: // SHMAT
          Fn(Args[4], sizeof(Word), true);
          break;
        default: break;
        }
      } else if (IS(socketcall)) {
        std::array<uint32_t, 6> Inner {};
        for (size_t i = 0; i < Inner.size() && Read(Inner[i], Args[2] + i * sizeof(uint32_t)); ++i) { }
        switch (Args[1]) {
        case 5:  // accept
        case 6:  // getsockname
        case 7:  // getpeername
        case 18: // accept4
          VisitSizedByPointer(Inner[1], Inner[2], MAX_SOCKET_ADDRESS);
          Fn(Inner[2], 4, true);
          break;
        case 8: // socketpair
          Fn(Inner[3], 8, true);
          break;
        case 10: // recv
          Fn(Inner[1], Inner[2], true);
          break;
        case 12: // recvfrom
          Fn(Inner[1], Inner[2], true);
          VisitSizedByPointer(Inner[4], Inner[5], MAX_SOCKET_ADDRESS);
          Fn(Inner[5], 4, true);
          break;
        case 15: // getsockopt
          VisitGetSockOpt(Inner[1], Inner[2], Inner[3], Inner[4]);
          break;
        case 17: // recvmsg
          VisitMessage(Inner[1]);
          break;
        case 19: // recvmmsg
          VisitMessages(Inner[1], Inner[2]);
          Fn(Inner[4], 8, true);
          break;
        case 20: // sendmmsg
          VisitArray(Inner[1], Inner[2], sizeof(MessageAndSize));
          break;
        default: break;
        }
      }
    }
#undef IS
  };

  if (!HasSyscallOutputs<Is64Bit>(Args[0])) {
    return;
  }
  for (const auto& Output : SyscallOutputTable<Is64Bit>[Args[0]]) {
    const uint64_t Address = Args[Output.Address];
    const uint64_t Count = Args[Output.Count];
    switch (Output.Type) {
    case None: return;
    case Fixed: Fn(Address, Output.Size, true); break;
    case Array: VisitArray(Address, Count, Output.Size); break;
    case Array32: VisitArray(Address, static_cast<uint32_t>(Count), Output.Size); break;
    case SizedByPointer: VisitSizedByPointer(Address, Count, Output.Size); break;
    case BitSet: VisitBitSet(Address, Count, Output.Size); break;
    case IOVecs: VisitIOVecs(Address, Count); break;
    case Message: VisitMessage(Address); break;
    case Messages: VisitMessages(Address, static_cast<uint32_t>(Count)); break;
    case Special: VisitSpecial(); break;
    }
  }
}
} // namespace FEX::HLE
