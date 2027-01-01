// SPDX-License-Identifier: MIT

#include "LinuxSyscalls/ThreadManager.h"

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Seccomp/SeccompEmulator.h"

#include <FEXHeaderUtils/Syscalls.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/CallRetStackLayout.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/ThreadManagerHelpers.h>
#include <FEXCore/fextl/fmt.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <mutex>
#include <sys/mman.h>
#include <sys/personality.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <git_version.h>
#include <utility>

namespace FEX::HLE {

ThreadManager::StatAlloc::StatAlloc() {
  Initialize();
  SaveHeader(Is64BitMode() ? FEXCore::SHMStats::AppType::LINUX_64 : FEXCore::SHMStats::AppType::LINUX_32);
}

void ThreadManager::StatAlloc::Initialize() {
  if (!ProfileStats()) {
    return;
  }

  int fd = shm_open(fextl::fmt::format("fex-{}-stats", ::getpid()).c_str(), O_CREAT | O_TRUNC | O_RDWR, USER_PERMS);
  if (fd == -1) {
    return;
  }
  CurrentSize = FEXCore::Utils::ThreadManager::NormalizeStatAllocPageSize(sysconf(_SC_PAGESIZE), FEXCore::Utils::FEX_PAGE_SIZE,
                                                                          MAX_STATS_SIZE);

  if (ftruncate(fd, CurrentSize) == -1) {
    LogMan::Msg::EFmt("[StatAlloc] ftruncate failed");
    goto err;
  }

  // Reserve a region of MAX_STATS_SIZE so we can grow the allocation buffer.
  // Number of thread slots when ThreadStatsHeader == 64bytes and ThreadStats == 40bytes:
  // 1 page: 99 slots
  // 1 MB: 26211 slots
  // 128 MB: 3355440 slots
  Base = FEXCore::Allocator::mmap(nullptr, MAX_STATS_SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (Base == MAP_FAILED) {
    LogMan::Msg::EFmt("[StatAlloc] mmap base failed");
    Base = nullptr;
    goto err;
  }

  FEXCore::Allocator::VirtualName("FEXMem_Misc", reinterpret_cast<void*>(Base), MAX_STATS_SIZE);

  // Allocate a small working shared space for now, grow as necessary.
  {
    auto SharedBase = FEXCore::Allocator::mmap(Base, CurrentSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    if (SharedBase == MAP_FAILED) {
      LogMan::Msg::EFmt("[StatAlloc] mmap shm failed");
      FEXCore::Allocator::munmap(Base, MAX_STATS_SIZE);
      Base = nullptr;
      goto err;
    }
  }

err:
  close(fd);
}

uint32_t ThreadManager::StatAlloc::FrontendAllocateSlots(uint32_t NewSize) {
  if (!FEXCore::Utils::ThreadManager::CanGrowStatAlloc(Base, CurrentSize, MAX_STATS_SIZE)) {
    // Allocator wasn't initialized or has reached maximum slots. We can't allocate anymore.
    // New threads won't get stats.
    return CurrentSize;
  }
  NewSize = std::min(MAX_STATS_SIZE, NewSize);

  // When allocating more slots, open the fd without O_TRUNC | O_CREAT.
  int fd = shm_open(fextl::fmt::format("fex-{}-stats", ::getpid()).c_str(), O_RDWR, USER_PERMS);
  if (fd == -1) {
    return CurrentSize;
  }

  if (ftruncate(fd, NewSize) == -1) {
    LogMan::Msg::EFmt("[StatAlloc] ftruncate more failed");
    close(fd);
    return CurrentSize;
  }

  auto SharedBase = FEXCore::Allocator::mmap(Base, NewSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
  if (SharedBase == MAP_FAILED) {
    LogMan::Msg::EFmt("[StatAlloc] allocate more mmap shm failed");
    close(fd);
    return CurrentSize;
  }

  close(fd);
  return NewSize;
}

FEXCore::SHMStats::ThreadStats* ThreadManager::StatAlloc::AllocateSlot(uint32_t TID) {
  auto lk = FEXCore::MaskSignalsAndLockMutex(StatMutex);
  return StatAllocBase::AllocateSlot(TID);
}

void ThreadManager::StatAlloc::DeallocateSlot(FEXCore::SHMStats::ThreadStats* AllocatedSlot) {
  if (!AllocatedSlot) {
    return;
  }

  auto lk = FEXCore::MaskSignalsAndLockMutex(StatMutex);
  StatAllocBase::DeallocateSlot(AllocatedSlot);
}

void ThreadManager::StatAlloc::CleanupForExit() {
  if (!ProfileStats()) {
    return;
  }
  shm_unlink(fextl::fmt::format("fex-{}-stats", ::getpid()).c_str());
}

void ThreadManager::StatAlloc::LockBeforeFork() {
  if (!ProfileStats()) {
    return;
  }
  StatMutex.lock();
}

void ThreadManager::StatAlloc::UnlockAfterFork(FEXCore::Core::InternalThreadState* Thread, bool Child) {
  if (!ProfileStats()) {
    return;
  }

  if (!Child) {
    StatMutex.unlock();
    return;
  }

  StatMutex.StealAndDropActiveLocks();

  // shm_memory ownership is retained by the parent process, so the child must replace it with its own one.
  // Otherwise this process will keep reporting in the original parent thread's stats region.
  if (Base != nullptr) {
    FEXCore::Allocator::munmap(Base, MAX_STATS_SIZE);
  }
  Base = nullptr;
  CurrentSize = 0;
  Head = nullptr;
  Stats = nullptr;
  StatTail = nullptr;
  RemainingSlots = 0;

  Thread->ThreadStats = nullptr;

  Initialize();
  SaveHeader(Is64BitMode() ? FEXCore::SHMStats::AppType::LINUX_64 : FEXCore::SHMStats::AppType::LINUX_32);

  // Update this thread's ThreadStats object
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
  ThreadObject->Thread->ThreadStats = AllocateSlot(ThreadObject->ThreadInfo.TID);
}

uint64_t ThreadManager::SetSignalMask(uint64_t Mask) {
  ::syscall(SYSCALL_DEF(rt_sigprocmask), SIG_SETMASK, &Mask, &Mask, 8);
  return Mask;
}

void ThreadManager::SetThreadName(const char* name) {
  pthread_setname_np(pthread_self(), name);
}

ThreadManager::ParkedThread* ThreadManager::ParkThread(FEXCore::Core::InternalThreadState* Thread) {
  for (auto& Parked : ParkedThreads) {
    if (Parked.Thread) {
      continue;
    }
    if (!CTX->ParkThread(Thread)) {
      return nullptr;
    }
    Parked.Thread = Thread;
    Parked.Ready.store(false, std::memory_order_relaxed);
    Parked.Taken = false;
    return &Parked;
  }
  return nullptr;
}

void ThreadManager::DestroyParkedThreads() {
  for (auto& Parked : ParkedThreads) {
    if (Parked.Thread && !Parked.Taken && Parked.Ready.load(std::memory_order_acquire)) {
      DestroyThreadState(std::exchange(Parked.Thread, nullptr));
    }
  }
}

FEXCore::Core::InternalThreadState* ThreadManager::TakeParkedThread() {
  // The caller defers signals.
  std::lock_guard lk(ThreadCreationMutex);
  for (auto& Parked : ParkedThreads) {
    if (Parked.Thread && !Parked.Taken && Parked.Ready.load(std::memory_order_acquire)) {
      // Code can be invalidated until the new thread runs, so it stays in the list until TrackThread.
      Parked.Taken = true;
      return Parked.Thread;
    }
  }
  return nullptr;
}

void ThreadManager::AllocateCallRetStack(FEXCore::Core::InternalThreadState* Thread) {
  const size_t GuardSize = FEXCore::Utils::GetCallRetStackGuardSize();
  const size_t AllocSize = FEXCore::Utils::ComputeCallRetStackAllocSize(GuardSize);

  // Allocate the call-ret stack with host-page-aligned guard pages on both sides.
  // With MAP_GROWSDOWN the kernel counts this as stack instead of against RLIMIT_DATA. It can't grow, there is no free space below.
  void* AllocPtr = FEXCore::Allocator::mmap(nullptr, AllocSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK | MAP_GROWSDOWN, -1, 0);
  LOGMAN_THROW_A_FMT(AllocPtr != MAP_FAILED, "Failed to mmap call-ret stack (size=0x{:x}, errno={})", AllocSize, errno);
  const auto AllocBase = reinterpret_cast<uint64_t>(AllocPtr);

  FEXCore::Allocator::VirtualName("FEXMem_CallRetStacks", AllocPtr, AllocSize);

  // Disable HUGEPAGE on callret stacks.
  FEXCore::Allocator::VirtualTHPControl(AllocPtr, AllocSize, FEXCore::Allocator::THPControl::Disable);

  // Set the base used for invalidation to the start past the lower guard page
  const auto Layout = FEXCore::Utils::ComputeCallRetStackLayout(AllocBase, GuardSize);
  Thread->CallRetStackBase = reinterpret_cast<void*>(Layout.StackBase);
  const int ProtectRes = ::mprotect(Thread->CallRetStackBase, Layout.StackSize, PROT_READ | PROT_WRITE);
  LOGMAN_THROW_A_FMT(ProtectRes == 0, "Failed to mprotect call-ret stack (base=0x{:x}, size=0x{:x}, errno={})", Layout.StackBase,
                     Layout.StackSize, errno);
}

void ThreadManager::DestroyThreadState(FEXCore::Core::InternalThreadState* Thread) {
  const auto Layout = FEXCore::Utils::ComputeCallRetStackLayoutFromBase(reinterpret_cast<uint64_t>(Thread->CallRetStackBase),
                                                                        FEXCore::Utils::GetCallRetStackGuardSize());
  CTX->DestroyThread(Thread);

  // Free the call-ret stack. Until DestroyThread has taken the thread off its list, replacing a code buffer clears this memory, whoever
  // has it by then.
  FEXCore::Allocator::munmap(reinterpret_cast<void*>(Layout.AllocationBase), Layout.TotalAllocSize);
}

FEX::HLE::ThreadStateObject* ThreadManager::CreateThread(const FEXCore::Core::CPUState* NewThreadState, FEX::HLE::ThreadStateObject* InheritThread) {
  auto ThreadStateObject = new FEX::HLE::ThreadStateObject;

  ThreadStateObject->ThreadInfo.PID = ::getpid();

  ThreadStateObject->ThreadInfo.TID = FHU::Syscalls::gettid();

  if (auto Parked = NewThreadState ? TakeParkedThread() : nullptr) {
    CTX->ResetParkedThread(Parked, *NewThreadState);
    ThreadStateObject->Thread = Parked;
  } else {
    ThreadStateObject->Thread = CTX->CreateThread(NewThreadState);
    AllocateCallRetStack(ThreadStateObject->Thread);
  }
  auto Frame = ThreadStateObject->Thread->CurrentFrame;

  ThreadStateObject->CallRetStackGuardSize = FEXCore::Utils::GetCallRetStackGuardSize();
  Frame->State.callret_sp = ThreadStateObject->GetCallRetStackInfo().DefaultLocation;

  ThreadStateObject->Thread->FrontendPtr = ThreadStateObject;
  if (ProfileStats()) {
    ThreadStateObject->Thread->ThreadStats = Stat.AllocateSlot(ThreadStateObject->ThreadInfo.TID);
  }

  // GDT and LDT are tracked per thread.
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &ThreadStateObject->gdt[0];
  // Mirror LDT to the GDT by default. Not technically correctly, but fixes crashes in unittests.
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &ThreadStateObject->gdt[0];

  if (InheritThread) {
    // If we are inheriting thread data then we inherit both the gdt and ldt arrays.
    // They are then forked from the parent thread.
    static_assert(sizeof(ThreadStateObject->gdt) == (8 * 32));
    memcpy(ThreadStateObject->gdt, InheritThread->gdt, sizeof(ThreadStateObject->gdt));
    if (InheritThread->ldt_entry_count && InheritThread->ldt_entries) {
      const auto new_ldt_size = FEXCore::Utils::ThreadManager::ComputeInheritedLDTByteSize(
        InheritThread->ldt_entry_count, FEX::HLE::SyscallHandler::LDT_ENTRY_SIZE, FEX::HLE::SyscallHandler::MAX_LDT_ENTRIES);
      if (new_ldt_size != 0) {
        void* MappedLDT = FEXCore::Allocator::mmap(nullptr, new_ldt_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (MappedLDT != MAP_FAILED) {
          ThreadStateObject->ldt_entries = reinterpret_cast<FEXCore::Core::CPUState::gdt_segment*>(MappedLDT);
          FEXCore::Allocator::VirtualName("FEXMem_Misc", MappedLDT, new_ldt_size);

          ThreadStateObject->ldt_entry_count = InheritThread->ldt_entry_count;
          memcpy(ThreadStateObject->ldt_entries, InheritThread->ldt_entries, new_ldt_size);
          Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] =
            FEXCore::Utils::ThreadManager::ResolveSegmentArrayLDT(ThreadStateObject->ldt_entries, ThreadStateObject->ldt_entry_count,
                                                                  &ThreadStateObject->gdt[0]);
        } else {
          LogMan::Msg::EFmt("Failed to mmap inherited LDT (size=0x{:x}, errno={})", new_ldt_size, errno);
        }
      }
    }
  } else {
    // Without any thread data to inherit, setup the default gdt.
    // Default code/stack segment selectors match the Linux kernel (with RPL=3: CS=0x33, SS=0x2b).
    Frame->State.cs_idx = (FEXCore::Core::CPUState::DEFAULT_USER_CS << 3) | 3;
    Frame->State.ss_idx = (5 << 3) | 3;
    auto GDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(GDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(GDT, 0xF'FFFFU);
    auto SSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.ss_idx);
    FEXCore::Core::CPUState::SetGDTBase(SSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(SSGDT, 0xF'FFFFU);
    Frame->State.cs_cached =
      FEXCore::Core::CPUState::CalculateGDTBase(*FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx));
    Frame->State.ss_cached =
      FEXCore::Core::CPUState::CalculateGDTBase(*FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.ss_idx));

    if (Is64BitMode()) {
      GDT->L = 1; // L = Long Mode = 64-bit
      GDT->D = 0; // D = Default Operand SIze = Reserved
    } else {
      GDT->L = 0; // L = Long Mode = 32-bit
      GDT->D = 1; // D = Default Operand Size = 32-bit
    }
  }

  if (InheritThread) {
    FEX::HLE::_SyscallHandler->SeccompEmulator.InheritSeccompFilters(InheritThread, ThreadStateObject);
    ThreadStateObject->persona = InheritThread->persona;
  } else {
    ThreadStateObject->persona = ::personality(0xffffffff);
    if (ThreadStateObject->persona & READ_IMPLIES_EXEC) {
      FEX::HLE::_SyscallHandler->ReadImpliesExecPersona = true;
    }
  }

  {
    FEXCore::ScopedSignalMasker SignalMask {~0ULL};
    IdleWait.Increment();
  }
  return ThreadStateObject;
}

bool ThreadManager::ExitThread(FEX::HLE::ThreadStateObject* Thread) {
  auto lk = FEXCore::MaskSignalsAndLockMutex(ThreadCreationMutex);
  // Two threads can get here at the same time, and stay in Threads until later. So the last one is the one that finds all others marked.
  Thread->Exiting = true;
  return std::ranges::all_of(Threads, &ThreadStateObject::Exiting);
}

void ThreadManager::DestroyThread(FEX::HLE::ThreadStateObject* Thread, bool NeedsTLSUninstall) {
  ParkedThread* Parked {};
  {
    // Mask signals on the calling thread rather than using Thread's deferred refcount:
    // DestroyThread runs after UninstallTLSState on exiting threads.
    auto lk = FEXCore::MaskSignalsAndLockMutex(ThreadCreationMutex);
    auto It = std::find(Threads.begin(), Threads.end(), Thread);
    LOGMAN_THROW_A_FMT(It != Threads.end(), "Thread wasn't in Threads");
    Threads.erase(It);
    NumThreads = Threads.size();
    if (Threads.empty()) {
      Thread->Thread->CTX->FlushAndCloseCodeMap();
      // The program ends.
      DestroyParkedThreads();
    } else {
      Parked = ParkThread(Thread->Thread);
    }
  }

  Stat.DeallocateSlot(std::exchange(Thread->Thread->ThreadStats, nullptr));

  HandleThreadDeletion(Thread, NeedsTLSUninstall, Parked);
}

void ThreadManager::StopThread(FEX::HLE::ThreadStateObject* Thread) {
  SignalDelegation->SignalThread(Thread->Thread, SignalEvent::Stop);
}

void ThreadManager::HandleThreadDeletion(FEX::HLE::ThreadStateObject* Thread, bool NeedsTLSUninstall, ParkedThread* Parked) {
  if (Thread->ExecutionThread) {
    if (Thread->ExecutionThread->IsSelf()) {
      // Nobody joins a thread that deletes itself, so pthreads must free it.
      Thread->ExecutionThread->detach();
    } else if (Thread->ExecutionThread->joinable()) {
      Thread->ExecutionThread->join(nullptr);
    }
  }

  if (NeedsTLSUninstall) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    // Sanity check. This can only be called from the owning thread.
    {
      const auto pid = ::getpid();
      const auto tid = FHU::Syscalls::gettid();
      LOGMAN_THROW_A_FMT(Thread->ThreadInfo.PID == pid && Thread->ThreadInfo.TID == tid, "Can't delete TLS data from a different thread!");
    }
#endif
    FEXCore::Allocator::UninstallTLSData(Thread->Thread);
  }

  // If the LDT segment exists then deallocate it.
  if (Thread->ldt_entry_count && Thread->ldt_entries) {
    const auto LDTByteSize = FEXCore::Utils::ThreadManager::ComputeInheritedLDTByteSize(
      Thread->ldt_entry_count, FEX::HLE::SyscallHandler::LDT_ENTRY_SIZE, FEX::HLE::SyscallHandler::MAX_LDT_ENTRIES);
    if (LDTByteSize != 0) {
      FEXCore::Allocator::munmap(Thread->ldt_entries, LDTByteSize);
    }
  }

  const bool ShouldDecrementIdle =
    FEXCore::Utils::ThreadManager::ShouldDecrementIdleOnThreadDeletion(Thread->ThreadSleeping.load(std::memory_order_acquire));

  if (!Parked) {
    DestroyThreadState(Thread->Thread);
  }

  FEX::HLE::_SyscallHandler->SeccompEmulator.FreeSeccompFilters(Thread);

  delete Thread;
  if (Parked) {
    // From here on, a new thread can have it.
    Parked->Ready.store(true, std::memory_order_release);
  }
  if (ShouldDecrementIdle) {
    FEXCore::ScopedSignalMasker SignalMask {~0ULL};
    IdleWait.DecrementAndNotify();
  }
}

void ThreadManager::LeaveInvalidatedBlocks(FEXCore::Core::InternalThreadState* CallingThread) {
  const uint32_t CallingTID = FHU::Syscalls::gettid();

  bool FirstTime = true;
  while (true) {
    {
      auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(ThreadCreationMutex, CallingThread);
      bool AllLeft = true;
      for (auto& Thread : Threads) {
        // A thread that can't handle a fault yet, or anymore, isn't in a block. Its next check would end the process.
        if (Thread->Thread == CallingThread || Thread->ThreadInfo.TID == CallingTID || !Thread->SignalInfo.CanHandleFaults) {
          continue;
        }
        if (FirstTime) {
          SignalDelegation->LeaveBlockAtNextCheck(Thread);
        }
        // A paused thread can sleep for as long as a debugger wants. It leaves the block at its first check after that.
        AllLeft &= !Thread->SignalInfo.LeaveBlock || Thread->IsOutsideOfBlock() || Thread->ThreadSleeping;
      }
      if (AllLeft) {
        return;
      }
    }
    FirstTime = false;

    // Every loop has a check, so this is short. The other thread can need the lock or this processor to get there.
    constexpr timespec Pause {.tv_sec = 0, .tv_nsec = 20'000};
    ::nanosleep(&Pause, nullptr);
  }
}

void ThreadManager::EndLeaveRequests(FEX::HLE::ThreadStateObject* Thread) {
  // LeaveInvalidatedBlocks checks CanHandleFaults and protects the page with this lock held.
  auto lk = FEXCore::MaskSignalsAndLockMutex(ThreadCreationMutex);
  Thread->SignalInfo.CanHandleFaults = false;
  // There can be a request from before. The thread doesn't go back to any block.
  Thread->SignalInfo.LeaveBlock = false;
  SignalDelegation->UpdateInterruptFaultPage(Thread);
}

void ThreadManager::NotifyPause() {
  // Tell all the threads that they should pause
  std::lock_guard lk(ThreadCreationMutex);
  for (auto& Thread : Threads) {
    SignalDelegation->SignalThread(Thread->Thread, SignalEvent::Pause);
  }
}

void ThreadManager::Pause() {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  // Sanity check. This can't be called from an emulation thread.
  {
    const auto pid = ::getpid();
    const auto tid = FHU::Syscalls::gettid();
    std::lock_guard lk(ThreadCreationMutex);
    for (auto& Thread : Threads) {
      LOGMAN_THROW_A_FMT(!(Thread->ThreadInfo.PID == pid && Thread->ThreadInfo.TID == tid), "Can't put threads to sleep from inside "
                                                                                            "emulation thread!");
    }
  }
#endif
  NotifyPause();
  WaitForIdle();
}

void ThreadManager::Run() {
  // Spin up all the threads
  std::lock_guard lk(ThreadCreationMutex);
  for (auto& Thread : Threads) {
    Thread->SignalReason.store(SignalEvent::Return);
  }
}

void ThreadManager::WaitForIdleWithTimeout() {
  // Release IdleWait's mutex before NotifyPause() (which locks ThreadCreationMutex)
  // and before re-waiting, avoiding self-deadlock and lock-order inversion.
  IdleWait.WaitForIdleWithTimeout(std::chrono::milliseconds(1500), [this] { NotifyPause(); });
  Running = false;
}

void ThreadManager::WaitForThreadsToRun() {
  size_t NumThreads {};
  {
    std::lock_guard lk(ThreadCreationMutex);
    NumThreads = Threads.size();
  }

  // Wait for the threads to start up
  IdleWait.WaitForCountAtLeast(NumThreads);

  Running = true;
}

void ThreadManager::Step() {
  LogMan::Msg::AFmt("ThreadManager::Step currently not implemented");
  {
    std::lock_guard lk(ThreadCreationMutex);
    // Walk the threads and tell them to clear their caches
    // Useful when our block size is set to a large number and we need to step a single instruction
    for (auto& Thread : Threads) {
      CTX->ClearCodeCache(Thread->Thread, false);
    }
  }

  // TODO: Set to single step mode.
  Run();
  WaitForThreadsToRun();
  WaitForIdle();
  // TODO: Set back to full running mode.
}

void ThreadManager::Stop(bool IgnoreCurrentThread) {
  pid_t tid = FHU::Syscalls::gettid();
  FEX::HLE::ThreadStateObject* CurrentThread {};

  // Tell all the threads that they should stop
  {
    std::lock_guard lk(ThreadCreationMutex);
    for (auto& Thread : Threads) {
      if (IgnoreCurrentThread && Thread->ThreadInfo.TID == tid) {
        // If we are callign stop from the current thread then we can ignore sending signals to this thread
        // This means that this thread is already gone
      } else if (Thread->ThreadInfo.TID == tid) {
        // We need to save the current thread for last to ensure all threads receive their stop signals
        CurrentThread = Thread;
        continue;
      }

      StopThread(Thread);
    }
  }

  // Stop the current thread now if we aren't ignoring it
  if (CurrentThread) {
    StopThread(CurrentThread);
  }
}

void ThreadManager::SleepThread(FEXCore::Context::Context* CTX, FEXCore::Core::CpuStateFrame* Frame) {
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(Frame);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  // Sanity check. This can only be called from the owning thread.
  {
    const auto pid = ::getpid();
    const auto tid = FHU::Syscalls::gettid();
    LOGMAN_THROW_A_FMT(ThreadObject->ThreadInfo.PID == pid && ThreadObject->ThreadInfo.TID == tid, "Can't delete TLS data from a different "
                                                                                                   "thread!");
  }
#endif

  {
    FEXCore::ScopedSignalMasker SignalMask {~0ULL};
    ThreadObject->ThreadSleeping.store(true, std::memory_order_release);
    IdleWait.DecrementAndNotify();
  }

  // Go to sleep
  ThreadObject->ThreadPaused.Wait();

  {
    FEXCore::ScopedSignalMasker SignalMask {~0ULL};
    ThreadObject->ThreadSleeping.store(false, std::memory_order_release);
    IdleWait.IncrementAndNotify();
  }
}

void ThreadManager::UnpauseThread(FEX::HLE::ThreadStateObject* Thread) {
  Thread->ThreadPaused.NotifyOne();
}

void ThreadManager::LockBeforeFork() {
  ThreadCreationMutex.lock();
  LDTMutex.lock();
  Stat.LockBeforeFork();
  IdleWait.LockBeforeFork();
}

void ThreadManager::UnlockAfterFork(FEXCore::Core::InternalThreadState* LiveThread, bool Child) {
  if (!Child) {
    IdleWait.UnlockAfterFork(false);
    Stat.UnlockAfterFork(LiveThread, false);
    LDTMutex.unlock();
    ThreadCreationMutex.unlock();
    return;
  }

  Stat.UnlockAfterFork(LiveThread, true);

  // This function is called after fork
  // We need to cleanup some of the thread data that is dead
  for (auto& DeadThread : Threads) {
    if (DeadThread->Thread == LiveThread) {
      continue;
    }

    // The fork parent retains ownership of ThreadStats
    DeadThread->Thread->ThreadStats = nullptr;

    // Free dead thread call-ret stack, LDT mapping, and seccomp filters before destroying FEXCore state.
    if (DeadThread->Thread->CallRetStackBase != nullptr) {
      const auto CallRetStackInfo = DeadThread->GetCallRetStackInfo();
      if (CallRetStackInfo.AllocationEnd > CallRetStackInfo.AllocationBase) {
        FEXCore::Allocator::munmap(reinterpret_cast<void*>(CallRetStackInfo.AllocationBase),
                                   CallRetStackInfo.AllocationEnd - CallRetStackInfo.AllocationBase);
      }
    }

    if (DeadThread->ldt_entry_count && DeadThread->ldt_entries) {
      const auto LDTByteSize = FEXCore::Utils::ThreadManager::ComputeInheritedLDTByteSize(
        DeadThread->ldt_entry_count, FEX::HLE::SyscallHandler::LDT_ENTRY_SIZE, FEX::HLE::SyscallHandler::MAX_LDT_ENTRIES);
      if (LDTByteSize != 0) {
        FEXCore::Allocator::munmap(DeadThread->ldt_entries, LDTByteSize);
      }
    }

    FEX::HLE::_SyscallHandler->SeccompEmulator.FreeSeccompFilters(DeadThread);
    CTX->DestroyThread(DeadThread->Thread);
    delete DeadThread;
  }

  // The threads that were just ending or starting with these are gone as well.
  for (auto& Parked : ParkedThreads) {
    if (Parked.Thread) {
      Parked.Thread->ThreadStats = nullptr;
      if (Parked.Taken) {
        // A signal for the thread that was starting with it may have left this protected, see ContextImpl::ParkThread.
        mprotect(reinterpret_cast<void*>(&Parked.Thread->InterruptFaultPage), sizeof(Parked.Thread->InterruptFaultPage), PROT_READ | PROT_WRITE);
      }
      Parked.Taken = false;
      Parked.Ready.store(true, std::memory_order_relaxed);
    }
  }

  // Remove all threads but the live thread from Threads
  Threads.clear();

  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromCPUState(LiveThread->CurrentFrame);
  ThreadObject->SyscallUserDispatch = {};
  LiveThread->CurrentFrame->SUDMode = 0;
  LiveThread->CurrentFrame->SUDOffset = 0;
  LiveThread->CurrentFrame->SUDLength = 0;
  Threads.push_back(ThreadObject);
  NumThreads = Threads.size();

  // POSIX/Linux: a forked child starts with an empty pending signal set.
  ThreadObject->SignalInfo.DeferredSignalFrameCount = 0;
  ThreadObject->SignalInfo.PendingSignals = 0;
  ThreadObject->SignalInfo.InSigSuspend = false;
  ThreadObject->SignalInfo.Delegator->UpdateInterruptFaultPage(ThreadObject);

  // Clean up dead stacks
  FEXCore::Threads::Thread::CleanupAfterFork();

  // We now only have one thread.
  IdleWait.UnlockAfterFork(true);
  LDTMutex.StealAndDropActiveLocks();
  ThreadCreationMutex.StealAndDropActiveLocks();
}

void ThreadManager::WaitForIdle() {
  IdleWait.WaitForIdle();
  Running = false;
}

ThreadManager::~ThreadManager() {
  std::lock_guard lk(ThreadCreationMutex);

  for (auto& Thread : Threads) {
    HandleThreadDeletion(Thread);
  }
  Threads.clear();
  DestroyParkedThreads();
}
} // namespace FEX::HLE
