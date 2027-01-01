// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-shared
$end_info$
*/

#include "CodeLoader.h"

#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/Syscalls/Thread.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/Thread.h"
#include "LinuxSyscalls/x32/Syscalls.h"
#include "LinuxSyscalls/x32/Thread.h"
#include "LinuxSyscalls/Utils/Threads.h"

#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/Event.h>
#include <FEXCore/Utils/OwnFDs.h>
#include <FEXCore/Utils/SignalDelegatorHelpers.h>
#include <FEXCore/Utils/X64SyscallHelpers.h>

#include <FEXHeaderUtils/Syscalls.h>

#include <atomic>
#include <grp.h>
#include <limits.h>
#include <linux/futex.h>
#include <linux/seccomp.h>
#include <linux/sched.h>
#include <optional>
#include <stdint.h>
#include <sched.h>
#include <sys/personality.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
#include <sys/fsuid.h>

#ifndef PIDFD_THREAD
#define PIDFD_THREAD O_EXCL
#endif

ARG_TO_STR(idtype_t, "%u")

namespace FEX::HLE {

enum TypeOfClone {
  TYPE_CLONE2,
  TYPE_CLONE3,
};

// Gives a new thread or process the stack and the TLS that its creator asked for.
static void SetCloneState(FEXCore::Core::CpuStateFrame* Frame, const clone_args& args) {
  if (args.stack) {
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = args.stack + args.stack_size;
  }

  if (args.flags & CLONE_SETTLS) {
    auto tls = reinterpret_cast<void*>(args.tls);
    if (FEX::HLE::_SyscallHandler->Is64BitMode()) {
      x64::SetThreadArea(Frame, tls);
    } else {
      x32::SetThreadArea(Frame, tls);
    }
  }
}

static void SetChildTID(FEX::HLE::ThreadStateObject* Thread, const clone_args& args, pid_t TID) {
  const uint64_t flags = args.flags;
  auto child_tid = reinterpret_cast<pid_t*>(args.child_tid);

  // Stores the child's TID at child_tid
  if (flags & CLONE_CHILD_SETTID) {
    (void)FaultSafeUserMemAccess::TryCopyToUser(child_tid, &TID, sizeof(TID));
  }

  // When the thread exits, clear the TID at child_tid
  // Additionally wakeup a futex at that address
  // Address /may/ be changed with SET_TID_ADDRESS syscall
  Thread->ThreadInfo.clear_child_tid = flags & CLONE_CHILD_CLEARTID ? child_tid : nullptr;
}

struct ExecutionThreadHandler {
  FEXCore::Context::Context* CTX;
  FEX::HLE::ThreadStateObject* Thread;
  // The guest's signal mask in the thread that creates this one.
  uint64_t SignalMask;
  Event ThreadWaiting {};

  // Pause on thread start handling.
  FEXCore::InterruptableConditionVariable StartRunningCV {};
  FEXCore::InterruptableConditionVariable StartRunningResponse {};
};

static void* ThreadHandler(void* Data) {
  ExecutionThreadHandler* Handler = reinterpret_cast<ExecutionThreadHandler*>(Data);
  auto CTX = Handler->CTX;
  auto Thread = Handler->Thread;

  Thread->ThreadInfo.PID = ::getpid();
  Thread->ThreadInfo.TID = FHU::Syscalls::gettid();
  if (Thread->Thread->ThreadStats) {
    Thread->Thread->ThreadStats->TID.store(Thread->ThreadInfo.TID, std::memory_order_relaxed);
  }

  FEXCore::Allocator::InitializeThread();

  FEX::HLE::_SyscallHandler->RegisterTLSState(Thread);

  // The host's mask isn't the one to inherit: glibc unblocks signal 32 in each thread that it creates, and FEX never lets the host block
  // signals like SIGSEGV. The parent gets our TID after this, so nothing can send us a signal that the guest blocks before.
  FEX::HLE::_SyscallHandler->GetSignalDelegator()->GuestSigProcMask(Thread, SIG_SETMASK, &Handler->SignalMask, nullptr);

  // Now notify the thread that we are initialized
  Handler->ThreadWaiting.NotifyOne();

  Handler->StartRunningCV.Wait();

  // Notify the parent thread that it can continue.
  // Handler is a stack object on the parent thread, and will be invalid after notification.
  Handler->StartRunningResponse.NotifyOne();

  CTX->ExecuteThread(Thread->Thread);
  FEX::HLE::_SyscallHandler->TM.EndLeaveRequests(Thread);
  // Mask all signals before uninstalling TLS and unmapping the signal altstack so an
  // asynchronous signal cannot enter SignalHandlerThunk and fault in GetThreadFromAltStack.
  constexpr uint64_t AllSignals = ~0ULL;
  ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &AllSignals, nullptr, sizeof(AllSignals));
  FEX::HLE::_SyscallHandler->UninstallTLSState(Thread);
  FEX::HLE::_SyscallHandler->TM.DestroyThread(Thread);
  return nullptr;
}

static pid_t CreateNewThread(FEXCore::Core::CpuStateFrame* Frame, const clone_args& args) {
  uint64_t flags = args.flags;
  auto NewThread = [&] {
    // This takes locks that a fork takes too. A guest signal handler must not run meanwhile, as it could fork.
    FEXCore::DeferredSignalRefCountGuard Guard {Frame->Thread};
    return FEX::HLE::_SyscallHandler->TM.CreateThread(&Frame->State, FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame));
  }();

  NewThread->Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
  SetCloneState(NewThread->Thread->CurrentFrame, args);

  // Set us to start just after the syscall instruction
  if (FEX::HLE::_SyscallHandler->Is64BitMode()) {
    x64::AdjustRipForNewThread(NewThread->Thread->CurrentFrame);
  } else {
    x32::AdjustRipForNewThread(NewThread->Thread->CurrentFrame);
  }

  // Initialize a new thread for execution.
  ExecutionThreadHandler Arg {
    .CTX = Frame->Thread->CTX,
    .Thread = NewThread,
    .SignalMask = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame)->SignalInfo.CurrentSignalMask.Val,
  };
  // The new thread can't handle a signal before it has called RegisterTLSState. Like an internal one, it starts with all of them blocked.
  NewThread->ExecutionThread = FEXCore::Threads::Thread::Create(ThreadHandler, &Arg, {.Internal = true});

  if (!NewThread->ExecutionThread->joinable()) {
    // The host couldn't create it, for example because the user has too many threads. A created one is still joinable, as it waits for us.
    FEXCore::DeferredSignalRefCountGuard Guard {Frame->Thread};
    FEX::HLE::_SyscallHandler->TM.TrackThread(NewThread);
    FEX::HLE::_SyscallHandler->TM.DestroyThread(NewThread);
    return -EAGAIN;
  }

  // Wait for the thread to have started.
  Arg.ThreadWaiting.Wait();

  if (FEX::HLE::_SyscallHandler->NeedXIDCheck()) {
    // The first time an application creates a thread, GLIBC installs their SETXID signal handler.
    // FEX needs to capture all signals and defer them to the guest.
    // Once FEX creates its first guest thread, overwrite the GLIBC SETXID handler *again* to ensure
    // FEX maintains control of the signal handler on this signal.
    FEX::HLE::_SyscallHandler->GetSignalDelegator()->CheckXIDHandler();
    FEX::HLE::_SyscallHandler->DisableXIDCheck();
  }

  // The thread can end and free NewThread once it runs, so read this before.
  const pid_t Result = NewThread->ThreadInfo.TID;

  // Stores the new thread's TID at parent_tid
  if (flags & CLONE_PARENT_SETTID) {
    (void)FaultSafeUserMemAccess::TryCopyToUser(reinterpret_cast<pid_t*>(args.parent_tid), &Result, sizeof(Result));
  }

  SetChildTID(NewThread, args, Result);

  if (flags & CLONE_PIDFD) {
    // Use pidfd_open to emulate this flag
    const int pidfd = ::syscall(SYSCALL_DEF(pidfd_open), Result, PIDFD_THREAD);
    if (pidfd == -1) {
      LogMan::Msg::EFmt("Couldn't get pidfd of TID {}. errno={}\n", Result, errno);
    } else if (!FaultSafeUserMemAccess::TryCopyToUser(reinterpret_cast<int*>(args.pidfd), &pidfd, sizeof(pidfd))) {
      ::close(pidfd);
    }
  }

  FEX::HLE::_SyscallHandler->TM.TrackThread(NewThread);

  // Start running the thread
  Arg.StartRunningCV.NotifyOne();

  // Wait for the thread to start running.
  Arg.StartRunningResponse.Wait();

  return Result;
}

// The flags of a process that the kernel handles. FEX handles the others, as far as it can.
static uint64_t HostCloneFlags(uint64_t Flags) {
  uint64_t FEXFlags = CLONE_VM | CLONE_SIGHAND | CLONE_CLEAR_SIGHAND | CLONE_VFORK | CLONE_SETTLS | CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID;
  if (Flags & CLONE_VFORK) {
    // CloneVFork's pipe only works if the parent and the child have their own FD tables.
    FEXFlags |= CLONE_FILES;
  }
  return Flags & ~FEXFlags;
}

// In a vfork child, the write end of the pipe that its parent waits for.
static std::atomic<int> VForkPipe {-1};

// Returns the child's PID, 0 in the child, or a negative errno.
static pid_t CloneFork(TypeOfClone Type, const clone_args& args) {
  auto HostArgs = args;
  HostArgs.flags = HostCloneFlags(HostArgs.flags);
  // The child continues on its copy of this stack.
  HostArgs.stack = 0;
  HostArgs.stack_size = 0;

  const pid_t Result = Type == TYPE_CLONE3 ?
                         ::syscall(SYSCALL_DEF(clone3), &HostArgs, sizeof(HostArgs)) :
                         ::syscall(SYSCALL_DEF(clone), HostArgs.flags | HostArgs.exit_signal, nullptr, HostArgs.parent_tid, nullptr, nullptr);
  if (Result == 0 && !(HostArgs.flags & CLONE_FILES)) {
    // If a vfork child has made this process, its parent doesn't wait for this one.
    if (const int FD = VForkPipe.exchange(-1); FD != -1) {
      FEXCore::Utils::OwnFDs::Release(FD);
      ::close(FD);
    }
  }
  return Result == -1 ? -errno : Result;
}

// Like CloneFork. The parent also gets an FD for WaitForVForkChild. It is the read end of a pipe that the child closes when it exits or calls
// execve.
// FEX can't use `waitpid` for this since the child process may want to use it.
// If we use `waitpid` then the kernel won't return the same data if asked again.
static pid_t CloneVFork(TypeOfClone Type, const clone_args& args, int* WaitFD) {
  int FDs[2];
  if (::pipe2(FDs, O_CLOEXEC) != 0) {
    return -errno;
  }

  const pid_t Result = CloneFork(Type, args);
  // Before another thread can fork and copy these. The child keeps the write end.
  if (Result != 0) {
    ::close(FDs[1]);
  }
  if (Result > 0) {
    // Other threads of the guest still run.
    *WaitFD = FEXCore::Utils::OwnFDs::Adopt(FDs[0]);
  } else {
    ::close(FDs[0]);
  }
  if (Result == 0) {
    // Launchers close everything from 3 on before execve, which must not wake the parent.
    VForkPipe = FDs[1];
    FEXCore::Utils::OwnFDs::Adopt(VForkPipe);
  }
  return Result;
}

// Waits until the vfork child has closed its write end of the pipe.
static void WaitForVForkChild(int FD) {
  pollfd PollFD {.fd = FD, .events = POLLIN, .revents = 0};
  while (::poll(&PollFD, 1, -1) == -1 && errno == EINTR)
    ;
  FEXCore::Utils::OwnFDs::Release(FD);
  ::close(FD);
}

static void SetUpForkedChild(FEXCore::Core::CpuStateFrame* Frame, const clone_args& args) {
  const uint64_t flags = args.flags;
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

  // update the internal TID
  ThreadObject->ThreadInfo.TID = FHU::Syscalls::gettid();
  ThreadObject->ThreadInfo.PID = ::getpid();
  FEX::HLE::_SyscallHandler->FM.UpdatePID(ThreadObject->ThreadInfo.PID);

  // As in the kernel. It keeps the list of a 64-bit process itself.
  ThreadObject->ThreadInfo.robust_list_head = 0;

  SetCloneState(Frame, args);

  if ((flags & (CLONE_VM | CLONE_VFORK)) == CLONE_VM) {
    // As in the kernel, only these children don't keep the alternate signal stack.
    FEXCore::Utils::SignalDelegatorHelpers::DisarmGuestAltStack(ThreadObject->SignalInfo.GuestAltStack);
  }

  if (flags & CLONE_CLEAR_SIGHAND) {
    FEX::HLE::_SyscallHandler->GetSignalDelegator()->ResetGuestSignalHandlers();
  }

  SetChildTID(ThreadObject, args, ThreadObject->ThreadInfo.TID);
}

static uint64_t ForkGuest(FEXCore::Core::CpuStateFrame* Frame, TypeOfClone Type, const clone_args& args) {
  const uint64_t flags = args.flags;
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

  // The kernel stores the TID and the pidfd, as that has to happen before the child runs. It can't write to a page with translated code, so
  // make the page writable here. This can't be done under the fork locks, as the fault handler takes them. If the guest runs code from the
  // same page before the fork, the TID isn't stored, or the clone fails with EFAULT for a pidfd. Another thread can do that, or a handler
  // for a sent SIGSEGV or SIGBUS, which have to stay unblocked for faults.
  constexpr uint64_t AllButFaults = ~((1ULL << (SIGSEGV - 1)) | (1ULL << (SIGBUS - 1)));
  FEX::HLE::ThreadManager::SetSignalMask(AllButFaults);
  if (flags & CLONE_PARENT_SETTID) {
    (void)FaultSafeUserMemAccess::TryMakeWritable(reinterpret_cast<pid_t*>(args.parent_tid));
  }
  if (flags & CLONE_PIDFD) {
    (void)FaultSafeUserMemAccess::TryMakeWritable(reinterpret_cast<int*>(args.pidfd));
  }

  pid_t Result;
  std::optional<FEXCore::DeferredSignalRefCountGuard> ChildSetup;
  {
    FEXCore::ScopedSignalMasker Masker {~0ULL};

    // Just before we fork, we lock all syscall mutexes so that both processes will end up with a locked mutex
    FEX::HLE::_SyscallHandler->LockBeforeFork(Frame->Thread);

    // XXX: We don't currently support a real `vfork`. It behaves like a fork whose parent waits until the child exits or calls execve.
    // If the child has made a process with CLONE_FILES before that, the parent waits for that one too.
    const bool IsVFork = flags & CLONE_VFORK;
    int VForkFD {-1};
    Result = IsVFork ? CloneVFork(Type, args, &VForkFD) : CloneFork(Type, args);

    // Unlock the mutexes on both sides of the fork
    FEX::HLE::_SyscallHandler->UnlockAfterFork(Frame->Thread, Result == 0);

    if (Result == 0) {
      // The parent can already send signals. The guest's handlers must only run once the child is set up.
      ChildSetup.emplace(Frame->Thread);
    } else if (Result > 0 && IsVFork) {
      WaitForVForkChild(VForkFD);
    }
  }

  if (Result == 0) {
    // This writes to the guest's memory, which can fault.
    SetUpForkedChild(Frame, args);
    ChildSetup.reset();
  }

  // Back to the guest's mask. A handler that ran meanwhile may have changed it.
  constexpr uint64_t None {};
  FEX::HLE::_SyscallHandler->GetSignalDelegator()->GuestSigProcMask(ThreadObject, SIG_BLOCK, &None, nullptr);

  // In the child, the rest of the context remains as is, this thread will keep executing
  return Result;
}

// The rules of kernel/fork.c. The kernel never sees the arguments of a thread, and FEX removes some flags of a process.
static bool AreCloneArgsValid(const clone_args& args) {
  const uint64_t Flags = args.flags;
  const auto Exclusive = [Flags](uint64_t A, uint64_t B) {
    return !(Flags & A) || !(Flags & B);
  };
  const auto Requires = [Flags](uint64_t A, uint64_t B) {
    return !(Flags & A) || (Flags & B);
  };

  return (Exclusive(CLONE_PIDFD, CLONE_PARENT_SETTID) || args.pidfd != args.parent_tid) && Requires(CLONE_THREAD, CLONE_SIGHAND) &&
         Requires(CLONE_SIGHAND, CLONE_VM) && Exclusive(CLONE_SIGHAND, CLONE_CLEAR_SIGHAND) && Exclusive(CLONE_FS, CLONE_NEWNS | CLONE_NEWUSER) &&
         Exclusive(CLONE_THREAD, CLONE_NEWUSER | CLONE_NEWPID) && Exclusive(CLONE_PIDFD, CLONE_DETACHED);
}

static uint64_t CloneHandler(FEXCore::Core::CpuStateFrame* Frame, TypeOfClone Type, const clone_args& args) {
  const uint64_t flags = args.flags;

  if (!AreCloneArgsValid(args)) {
    return -EINVAL;
  }

  if (flags & CLONE_SETTLS) {
    if (!FEX::HLE::_SyscallHandler->Is64BitMode()) {
      if (const uint64_t Error = x32::CheckCloneTLS(reinterpret_cast<const void*>(args.tls)); Error != 0) {
        return Error;
      }
    } else if (args.tls >= SyscallHandler::TASK_MAX_64BIT) {
      return -EPERM;
    }
  }

  if (!(flags & CLONE_THREAD)) {
    const uint64_t Copied = flags & ~HostCloneFlags(flags) & (CLONE_VM | CLONE_SIGHAND | CLONE_FILES);
    if (Copied) {
      LogMan::Msg::IFmt("clone: The child gets copies of what these flags share: {:X}", Copied);
    }
    return ForkGuest(Frame, Type, args);
  }

  constexpr uint64_t UNHANDLED_FLAGS = CLONE_VFORK | CLONE_PTRACE | CLONE_NEWNS | CLONE_NEWCGROUP | CLONE_NEWUTS | CLONE_NEWIPC |
                                       CLONE_NEWNET | CLONE_NEWTIME | CLONE_IO | CLONE_INTO_CGROUP;
  if ((flags & UNHANDLED_FLAGS) || args.set_tid_size > 0) {
    LogMan::Msg::IFmt("clone: Ignoring flags {:X} and {} set_tid entries with CLONE_THREAD", flags & UNHANDLED_FLAGS, args.set_tid_size);
  }

  constexpr uint64_t SHARED_FLAGS = CLONE_SYSVSEM | CLONE_FS | CLONE_FILES;
  if ((flags & SHARED_FLAGS) != SHARED_FLAGS) {
    LogMan::Msg::IFmt("clone: CLONE_THREAD without all of the shared resource flags, {:X}", flags);
  }

  if (flags & CLONE_PIDFD) {
    if (!FaultSafeUserMemAccess::TryMakeWritable(reinterpret_cast<int*>(args.pidfd))) {
      return -EFAULT;
    }

    // Fail before there is a thread if the kernel has no pidfds for threads, or if there is no free FD.
    const int Probe = ::syscall(SYSCALL_DEF(pidfd_open), FHU::Syscalls::gettid(), PIDFD_THREAD);
    if (Probe == -1) {
      return -errno;
    }
    ::close(Probe);
  }

  return CreateNewThread(Frame, args);
}

uint64_t Clone2Handler(FEXCore::Core::CpuStateFrame* Frame, uint32_t flags, void* stack, pid_t* parent_tid, pid_t* child_tid, void* tls) {
  // This syscall isn't able to select TIDs or cgroups.
  const clone_args args {
    .flags = flags & ~CSIGNAL,                       // This no longer contains CSIGNAL
    .pidfd = reinterpret_cast<uint64_t>(parent_tid), // For clone, pidfd is duplicated here
    .child_tid = reinterpret_cast<uint64_t>(child_tid),
    .parent_tid = reinterpret_cast<uint64_t>(parent_tid),
    .exit_signal = flags & CSIGNAL,
    .stack = reinterpret_cast<uint64_t>(stack), // The top of the stack, so stack_size stays 0
    .tls = reinterpret_cast<uint64_t>(tls),
  };
  return CloneHandler(Frame, TYPE_CLONE2, args);
}

// As clone3_args_valid in kernel/fork.c. The kernel checks a process again, and may know more flags.
static bool AreClone3ArgsValid(const clone_args& args, size_t size) {
  constexpr uint64_t KnownFlags = 0xffff'ffffULL | CLONE_CLEAR_SIGHAND | CLONE_INTO_CGROUP;
  if ((args.flags & CLONE_THREAD) && (args.flags & ~KnownFlags)) {
    return false;
  }

  if (args.flags & (CLONE_DETACHED | (CSIGNAL & ~CLONE_NEWTIME))) {
    return false;
  }

  if (args.exit_signal > SignalDelegator::MAX_SIGNALS || ((args.flags & (CLONE_THREAD | CLONE_PARENT)) && args.exit_signal != 0)) {
    return false;
  }

  constexpr uint64_t MaxPIDNamespaceLevel = 32;
  if ((args.set_tid == 0) != (args.set_tid_size == 0) || args.set_tid_size > MaxPIDNamespaceLevel) {
    return false;
  }

  if ((args.flags & CLONE_INTO_CGROUP) && (size < CLONE_ARGS_SIZE_VER2 || args.cgroup > INT_MAX)) {
    return false;
  }

  constexpr uint64_t StackMax = SyscallHandler::TASK_MAX_64BIT;
  return (args.stack == 0) == (args.stack_size == 0) && args.stack_size <= StackMax && args.stack <= StackMax - args.stack_size;
}

static uint64_t Clone3Handler(FEXCore::Core::CpuStateFrame* Frame, clone_args* cl_args, size_t size) {
  if (const int32_t SizeErr = FEXCore::Utils::X64Syscall::ValidateClone3ArgsSize(size); SizeErr != 0) {
    return SizeErr;
  }

  clone_args args {};
  const size_t CopySize = std::min(sizeof(clone_args), size);
  if (!FaultSafeUserMemAccess::TryCopyFromUser(&args, cl_args, CopySize)) {
    return -EFAULT;
  }

  if (size > sizeof(clone_args)) {
    const auto* Tail = reinterpret_cast<const uint8_t*>(cl_args) + sizeof(clone_args);
    size_t Remaining = size - sizeof(clone_args);
    uint8_t Chunk[64];
    while (Remaining > 0) {
      const size_t Step = std::min(Remaining, sizeof(Chunk));
      if (!FaultSafeUserMemAccess::TryCopyFromUser(Chunk, Tail, Step)) {
        return -EFAULT;
      }
      if (FEXCore::Utils::X64Syscall::HasNonZeroTrailingBytes(Chunk, Step)) {
        return -E2BIG;
      }
      Tail += Step;
      Remaining -= Step;
    }
  }

  if (!AreClone3ArgsValid(args, size)) {
    return -EINVAL;
  }

  return CloneHandler(Frame, TYPE_CLONE3, args);
}

[[noreturn]]
static void ExitProcess(FEXCore::Core::CpuStateFrame* Frame, int Status) {
  Frame->Thread->CTX->FlushAndCloseCodeMap();

  // Save telemetry if we're exiting.
  FEX::HLE::_SyscallHandler->GetSignalDelegator()->SaveTelemetry();
  FEX::HLE::_SyscallHandler->TM.CleanupForExit();

  ::syscall(SYSCALL_DEF(exit_group), Status);
  // This will never be reached
  std::terminate();
}

void RegisterThread(FEX::HLE::SyscallHandler* Handler) {
  REGISTER_SYSCALL_IMPL(rt_sigreturn, [](FEXCore::Core::CpuStateFrame* Frame) -> uint64_t {
    FEX::HLE::_SyscallHandler->GetSignalDelegator()->HandleSignalHandlerReturn(true);
    FEX_UNREACHABLE;
  });

  REGISTER_SYSCALL_IMPL(
    fork, [](FEXCore::Core::CpuStateFrame* Frame) -> uint64_t { return Clone2Handler(Frame, SIGCHLD, nullptr, nullptr, nullptr, nullptr); });

  REGISTER_SYSCALL_IMPL(vfork, [](FEXCore::Core::CpuStateFrame* Frame) -> uint64_t {
    return Clone2Handler(Frame, CLONE_VFORK | SIGCHLD, nullptr, nullptr, nullptr, nullptr);
  });

  REGISTER_SYSCALL_IMPL(getpgrp, [](FEXCore::Core::CpuStateFrame* Frame) -> uint64_t {
    uint64_t Result = ::getpgrp();
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL(clone3, Clone3Handler);

  REGISTER_SYSCALL_IMPL(exit, [](FEXCore::Core::CpuStateFrame* Frame, int status) -> uint64_t {
    // TLS/DTV teardown is something FEX can't control. Disable glibc checking when we leave a pthread.
    // Since this thread is hard stopping, we can't track the TLS/DTV teardown in FEX's thread handling.
    FEXCore::Allocator::YesIKnowImNotSupposedToUseTheGlibcAllocator::HardDisable();
    auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);

    // Linux delivers no more signals to an exiting thread. Block them before the TID is cleared: from then on a joining thread can
    // free or reuse the guest stack, where a signal's frame would go. This is the guest's mask, so the store below can still fault
    // on a page with translated code.
    constexpr uint64_t AllSignals = ~0ULL;
    FEX::HLE::_SyscallHandler->GetSignalDelegator()->GuestSigProcMask(ThreadObject, SIG_SETMASK, &AllSignals, nullptr);

    // Like the kernel, ignore a slot that can't be written.
    if (int32_t* Slot = ThreadObject->ThreadInfo.clear_child_tid; Slot && FaultSafeUserMemAccess::TryMakeWritable(Slot)) {
      // A joining thread can free the slot once it is 0, so this must be a single store. It isn't a store-release, as the slot can be misaligned.
      std::atomic_thread_fence(std::memory_order_release);
      __atomic_store_n(Slot, 0, __ATOMIC_RELAXED);
      auto Wake = [Slot] {
        return ::syscall(SYSCALL_DEF(futex), Slot, FUTEX_WAKE, ~0ULL, 0, 0, 0);
      };
      // This fails if another thread has run code from the page since the store, as FEX has protected it again then. It has woken nobody in
      // that case, so do it once more. No store here, as the slot can have other data by now. With other threads the page stays writable.
      if (Wake() == -1 && errno == EFAULT &&
          FEX::HLE::_SyscallHandler->TryHandleSMCWriteFault(Frame->Thread, reinterpret_cast<uintptr_t>(Slot), true)) {
        Wake();
      }
    }

    ThreadObject->StatusCode = status;

    if (FEX::HLE::_SyscallHandler->TM.ExitThread(ThreadObject)) {
      ExitProcess(Frame, status);
    }

    FEX::HLE::_SyscallHandler->TM.EndLeaveRequests(ThreadObject);

    // Mask all signals on the host as well before uninstalling TLS and unmapping the signal altstack so an
    // asynchronous signal cannot enter SignalHandlerThunk and fault in GetThreadFromAltStack.
    ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &AllSignals, nullptr, sizeof(AllSignals));

    FEX::HLE::_SyscallHandler->UninstallTLSState(ThreadObject);

    if (ThreadObject->ExecutionThread) {
      // If this is a pthread based execution thread, then there is more work to be done.
      // Delegate final deletion and cleanup to the pthreads Thread management.
      FEX::LinuxEmulation::Threads::LongjumpDeallocateAndExit(ThreadObject, status);
    } else {
      FEX::HLE::_SyscallHandler->TM.DestroyThread(ThreadObject, true);
      ::syscall(SYSCALL_DEF(exit), status);
    }
    // This will never be reached
    std::terminate();
  });

  REGISTER_SYSCALL_IMPL(prctl,
                        [](FEXCore::Core::CpuStateFrame* Frame, int option, unsigned long arg2, unsigned long arg3, unsigned long arg4,
                           unsigned long arg5) -> uint64_t {
                          uint64_t Result {};
#ifndef PR_GET_AUXV
#define PR_GET_AUXV 0x41555856
#endif
#ifndef PR_SET_SYSCALL_USER_DISPATCH
#define PR_SET_SYSCALL_USER_DISPATCH 59
#endif
#ifndef PR_SYS_DISPATCH_OFF
#define PR_SYS_DISPATCH_OFF 0
#endif
#ifndef PR_SYS_DISPATCH_EXCLUSIVE_ON
#define PR_SYS_DISPATCH_EXCLUSIVE_ON 1
#endif
#ifndef PR_SYS_DISPATCH_INCLUSIVE_ON
#define PR_SYS_DISPATCH_INCLUSIVE_ON 2
#endif
                          switch (option) {
                          case PR_SET_SYSCALL_USER_DISPATCH: {
                            auto Thread = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
                            const uint64_t Offset = arg3;
                            const uint64_t Length = arg4;
                            const uint64_t SelectorAddr = arg5;
                            switch (arg2) {
                            case PR_SYS_DISPATCH_OFF:
                              if (Offset || Length || SelectorAddr) {
                                return -EINVAL;
                              }
                              Thread->SyscallUserDispatch = {};
                              Frame->SUDMode = 0;
                              Frame->SUDOffset = 0;
                              Frame->SUDLength = 0;
                              return 0;
                            case PR_SYS_DISPATCH_EXCLUSIVE_ON:
                              if (Offset && Offset + Length <= Offset) {
                                return -EINVAL;
                              }
                              break;
                            case PR_SYS_DISPATCH_INCLUSIVE_ON:
                              if (Length == 0 || Offset + Length <= Offset) {
                                return -EINVAL;
                              }
                              break;
                            default: return -EINVAL;
                            }

                            if (SelectorAddr && SelectorAddr >= SyscallHandler::TASK_MAX_64BIT) {
                              return -EFAULT;
                            }
                            Thread->SyscallUserDispatch.Offset = Offset;
                            Thread->SyscallUserDispatch.Length = Length;
                            Thread->SyscallUserDispatch.Selector = reinterpret_cast<const uint8_t*>(SelectorAddr);
                            Thread->SyscallUserDispatch.Mode = static_cast<uint8_t>(arg2);
                            Thread->SyscallUserDispatch.TrapSignal = 0;
                            Frame->SUDOffset = Offset;
                            Frame->SUDLength = Length;
                            Frame->SUDMode = static_cast<uint8_t>(arg2);
                            return 0;
                          }
                          case PR_SET_SECCOMP: {
                            const auto Operation = FEXCore::Utils::X64Syscall::MapPrctlSeccompMode(arg2);
                            if (!Operation) {
                              return -EINVAL;
                            }

                            // Strict mode has no argument. The seccomp system call wants a null there, but prctl ignores it.
                            void* const Argument = *Operation == SECCOMP_SET_MODE_STRICT ? nullptr : reinterpret_cast<void*>(arg3);
                            return FEX::HLE::_SyscallHandler->SeccompEmulator.Handle(Frame, *Operation, 0, Argument);
                          }
                          case PR_SET_NO_NEW_PRIVS:
                          case PR_SET_SECUREBITS:
                          case PR_CAPBSET_DROP:
                            // See RightsChange1 in Passthrough.cpp. FEX itself applies seccomp filters, and only to the guest's code.
                            Frame->Thread->CTX->PrepareForRightsChange();
                            Result = ::prctl(option, arg2, arg3, arg4, arg5);
                            break;
                          case PR_GET_SECCOMP: return FEX::HLE::_SyscallHandler->SeccompEmulator.GetSeccomp(Frame);
                          case PR_GET_AUXV: {
                            if (arg4 || arg5) {
                              return -EINVAL;
                            }

                            void* addr = reinterpret_cast<void*>(arg2);
                            size_t UserSize = reinterpret_cast<size_t>(arg3);

                            const auto auxv = FEX::HLE::_SyscallHandler->GetCodeLoader()->GetAuxv();
                            const auto auxvBase = auxv.address;
                            const auto auxvSize = auxv.size;
                            if (auxvBase == 0 || auxvSize == 0) {
                              return 0;
                            }

                            const size_t MinSize = std::min(auxvSize, UserSize);
                            if (MinSize > 0) {
                              if (!addr || !FaultSafeUserMemAccess::TryCopyToUser(addr, reinterpret_cast<const void*>(auxvBase), MinSize)) {
                                return -EFAULT;
                              }
                            }

                            // Returns the size of auxv without truncation.
                            return auxvSize;
                          }
                          default: Result = ::prctl(option, arg2, arg3, arg4, arg5); break;
                          }
                          SYSCALL_ERRNO();
                        });

  REGISTER_SYSCALL_IMPL(arch_prctl, [](FEXCore::Core::CpuStateFrame* Frame, int code, unsigned long addr) -> uint64_t {
    uint64_t Result {};
    switch (code) {
    case 0x1001: // ARCH_SET_GS
      if (addr >= SyscallHandler::TASK_MAX_64BIT) {
        // Ignore a non-canonical address
        return -EPERM;
      }
      Frame->State.gs_cached = addr;
      Result = 0;
      break;
    case 0x1002: // ARCH_SET_FS
      if (addr >= SyscallHandler::TASK_MAX_64BIT) {
        // Ignore a non-canonical address
        return -EPERM;
      }
      Frame->State.fs_cached = addr;
      Result = 0;
      break;
    case 0x1003: // ARCH_GET_FS
      if (!addr || !FaultSafeUserMemAccess::TryCopyToUser(reinterpret_cast<void*>(addr), &Frame->State.fs_cached,
                                                          sizeof(Frame->State.fs_cached))) {
        return -EFAULT;
      }
      Result = 0;
      break;
    case 0x1004: // ARCH_GET_GS
      if (!addr || !FaultSafeUserMemAccess::TryCopyToUser(reinterpret_cast<void*>(addr), &Frame->State.gs_cached,
                                                          sizeof(Frame->State.gs_cached))) {
        return -EFAULT;
      }
      Result = 0;
      break;
    case 0x3001:        // ARCH_CET_STATUS
      Result = -EINVAL; // We don't support CET, return EINVAL
      break;
    case 0x1011: // ARCH_GET_CPUID
      return (Frame->State.CoreFlags & FEXCore::Core::CoreFlagsEnum::CPUID_ENABLED) == FEXCore::Core::CoreFlagsEnum::CPUID_ENABLED ? 1 : 0;
    case 0x1012: // ARCH_SET_CPUID
      if (addr == 0) {
        // Disable CPUID (thus enabling CPUID faulting)
        Frame->State.CoreFlags = Frame->State.CoreFlags & ~FEXCore::Core::CoreFlagsEnum::CPUID_ENABLED;
      } else {
        // Enable CPUID (thus disabling CPUID faulting)
        Frame->State.CoreFlags = Frame->State.CoreFlags | FEXCore::Core::CoreFlagsEnum::CPUID_ENABLED;
      }
      return 0;
    default:
      LogMan::Msg::EFmt("Unknown prctl: 0x{:x}", code);
      Result = -EINVAL;
      break;
    }
    SYSCALL_ERRNO();
  });

  REGISTER_SYSCALL_IMPL(set_tid_address, [](FEXCore::Core::CpuStateFrame* Frame, int* tidptr) -> uint64_t {
    auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
    ThreadObject->ThreadInfo.clear_child_tid = tidptr;
    return ThreadObject->ThreadInfo.TID;
  });

  REGISTER_SYSCALL_IMPL(exit_group, [](FEXCore::Core::CpuStateFrame* Frame, int status) -> uint64_t { ExitProcess(Frame, status); });
}
} // namespace FEX::HLE
