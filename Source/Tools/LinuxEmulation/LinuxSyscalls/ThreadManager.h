// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|ThreadManager
desc: Frontend thread management
$end_info$
*/

#pragma once

#include "Common/SHMStats.h"

#include "LinuxSyscalls/Types.h"
#include "LinuxSyscalls/x32/IoctlEmulation.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/Utils/CallRetStackLayout.h>
#include <FEXCore/Utils/InterruptableConditionVariable.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/ThreadManagerHelpers.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <sys/stat.h>

#include <signal.h>
#include <linux/seccomp.h>

namespace FEX::HLE {
class SignalDelegator;
class SyscallHandler;
struct SeccompFilterInfo;

enum class SignalEvent : uint32_t {
  Nothing, // If the guest uses our signal we need to know it was errant on our end
  Pause,
  Stop,
  Return,
  ReturnRT,
};

struct UnalignedAccess;

struct ThreadStateObject : public FEXCore::Allocator::FEXAllocOperators {
  struct DeferredSignalState {
    siginfo_t Info;
    int Signal;
    // The guest has blocked the signal, but the mask of the syscall that it has interrupted allows it.
    bool AllowedBySyscall;
    // The mask of the syscall that the signal has ended, if that has one. It is only for the first handler that starts after the syscall.
    std::optional<uint64_t> SyscallMask;
  };
  static constexpr size_t MAX_DEFERRED_SIGNALS = 64;

  FEXCore::Core::InternalThreadState* Thread;

  struct {
    uint32_t PID;
    std::atomic<uint32_t> TID;
    int32_t* clear_child_tid {0};
    uint64_t robust_list_head {0};
  } ThreadInfo {};

  struct {
    SignalDelegator* Delegator {};

    void* AltStackPtr {};
    stack_t GuestAltStack {
      .ss_sp = nullptr,
      .ss_flags = SS_DISABLE, // By default the guest alt stack is disabled
      .ss_size = 0,
    };
    // This is the thread's current signal mask
    FEX::HLE::GuestSAMask CurrentSignalMask {};
    // The mask prior to a suspend
    FEX::HLE::GuestSAMask PreviousSuspendMask {};
    bool InSigSuspend {};

    uint64_t PendingSignals {};

    // The thread's last fault in the form of an x86 CPU. Every signal frame has it, also one of a signal that isn't a fault.
    struct {
      uint32_t TrapNo {};
      uint32_t ErrorCode {};
      uint64_t CR2 {};
    } LastFault {};

    // Queue of thread local signal frames that have been deferred.
    // Fixed-capacity inline storage avoids heap allocation inside a signal handler.
    // The oldest one comes first and is handled first. The host sends signals in the order in which Linux starts their handlers.
    std::array<DeferredSignalState, MAX_DEFERRED_SIGNALS> DeferredSignalFrames {};
    size_t DeferredSignalFrameCount {};

    // The guest code of the block that this thread is in, or read-only memory that it uses, may have changed. The next check for signals in
    // JIT code leaves the block. Other threads can set this, but only this one resets it.
    std::atomic<bool> LeaveBlock {};

    // Set while other threads can make this one leave its block, which needs a signal stack: from the end of
    // SignalDelegator::RegisterTLSState until ThreadManager::EndLeaveRequests. The thread only runs translated code in between.
    std::atomic<bool> CanHandleFaults {};

    // FEX's handlers need SIGSEGV and SIGBUS for faults, but the guest can also send these at any time. One that interrupts another handler
    // has to wait for the end of that, unless this is set. It's set while a handler accesses the guest's memory, and while guest code runs
    // on the stack for signals, which it does after a fault in a handler.
    bool SentFaultsAllowed {};
    // The same for the code that the current handler has interrupted. The handler changes it if the thread goes on with other code.
    bool InterruptedSentFaultsAllowed {};
    // Which of SIGSEGV and SIGBUS are blocked in the current handler, as a signal mask. The kernel blocks the handler's own signal, and the
    // other one is blocked once the guest has sent one that has to wait. This can have too many, but not too few. Only this thread uses it,
    // but its signals can arrive while it's changed.
    std::atomic<uint64_t> BlockedFaults {};

    // Set while SignalDelegator::HandleUnalignedAccess accesses the guest's memory.
    std::atomic<UnalignedAccess*> CurrentUnalignedAccess {};
  } SignalInfo {};

  // Seccomp thread specific data.
  uint32_t SeccompMode {SECCOMP_MODE_DISABLED};
  fextl::vector<FEX::HLE::SeccompFilterInfo*> Filters {};

  // Syscall User Dispatch (PR_SET_SYSCALL_USER_DISPATCH) per-thread state.
  struct {
    uint64_t Offset {};
    uint64_t Length {};
    const uint8_t* Selector {};
    uint8_t Mode {};
    int TrapSignal {};
    bool ReadingSelector {};
  } SyscallUserDispatch {};

  // personality emulation.
  uint32_t persona {};

  FEXCore::Core::NonMovableUniquePtr<FEXCore::Threads::Thread> ExecutionThread;

  // Thread signaling information
  std::atomic<SignalEvent> SignalReason {SignalEvent::Nothing};

  // Thread pause handling
  std::atomic_bool ThreadSleeping {false};
  FEXCore::InterruptableConditionVariable ThreadPaused;

  // GDB signal information
  struct GdbInfoStruct {
    int Signal {};
  };
  std::optional<GdbInfoStruct> GdbInfo;

  // In a system call or a thunk, the thread has left its block, or it does so afterwards without using anything from before. The dispatcher
  // also marks a lookup like this, and the block that it finds starts with a check. ProcessorID only spills a part of the registers and
  // stays in the block.
  bool IsOutsideOfBlock() const {
    constexpr uint64_t ALL_GPRS_SPILLED = 0xFFFF;
    const uint64_t Info = std::atomic_ref(Thread->CurrentFrame->InSyscallInfo).load();
    return (Info & FEXCore::Core::CpuStateFrame::IN_THUNK_CALL) != 0 || (Info & ALL_GPRS_SPILLED) == ALL_GPRS_SPILLED;
  }

  // The same without the lookup. That can return a block which has just been invalidated, so the thread still has to handle LeaveBlock
  // after it.
  bool IsInSyscallOrThunk() const {
    return IsOutsideOfBlock() && (Thread->CurrentFrame->InSyscallInfo & FEXCore::Core::CpuStateFrame::IN_BLOCK_LOOKUP) == 0;
  }

  int StatusCode {};
  // The thread has called SYS_exit. Guarded by ThreadCreationMutex.
  bool Exiting {};

  struct CallRetStackInfo {
    uint64_t AllocationBase;
    uint64_t AllocationEnd;
    uint64_t DefaultLocation;
  };

  size_t CallRetStackGuardSize {FEXCore::Utils::FEX_PAGE_SIZE};

  CallRetStackInfo GetCallRetStackInfo() const {
    const auto Layout = FEXCore::Utils::ComputeCallRetStackLayoutFromBase(
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase), CallRetStackGuardSize);
    // Leave some room from the base for the default location to allow for underflows without constant exceptions
    return {Layout.AllocationBase, Layout.AllocationEnd, Layout.DefaultLocation};
  }

  // GDT and LDT tracking
  FEXCore::Core::CPUState::gdt_segment gdt[32] {};
  size_t ldt_entry_count {};
  FEXCore::Core::CPUState::gdt_segment* ldt_entries {};

  // 32-bit FD cache for DRM handlers.
  fextl::unique_ptr<x32::DRMLRUCacheFDCache> DRMLRUCache {};
};

class ThreadManager final {
public:

  ThreadManager(FEXCore::Context::Context* CTX, FEX::HLE::SignalDelegator* SignalDelegation)
    : CTX {CTX}
    , SignalDelegation {SignalDelegation} {}

  ~ThreadManager();

  class StatAlloc final : public FEX::SHMStats::StatAllocBase {
  public:
    StatAlloc();

    void LockBeforeFork();
    void UnlockAfterFork(FEXCore::Core::InternalThreadState* Thread, bool Child);

    void CleanupForExit();

    FEXCore::SHMStats::ThreadStats* AllocateSlot(uint32_t TID);
    void DeallocateSlot(FEXCore::SHMStats::ThreadStats* AllocatedSlot);

  private:
    void Initialize();

    uint32_t FrontendAllocateSlots(uint32_t NewSize) override;
    FEX_CONFIG_OPT(ProfileStats, PROFILESTATS);
    FEX_CONFIG_OPT(Is64BitMode, IS64BIT_MODE);

    constexpr static int USER_PERMS = S_IRWXU | S_IRWXG | S_IRWXO;
    FEXCore::ForkableUniqueMutex StatMutex;
  };

  void CleanupForExit() {
    Stat.CleanupForExit();
  }

  /**
   * @brief Sets the calling thread's signal mask to the one provided
   *
   * @param Mask The new 64-bit signal mask to set
   *
   * @return The previous signal mask
   */
  static uint64_t SetSignalMask(uint64_t Mask);
  static void SetThreadName(const char* name);

  ///< Returns the ThreadStateObject from a CpuStateFrame object.
  static inline FEX::HLE::ThreadStateObject* GetStateObjectFromCPUState(FEXCore::Core::CpuStateFrame* Frame) {
    return static_cast<FEX::HLE::ThreadStateObject*>(Frame->Thread->FrontendPtr);
  }

  static inline FEX::HLE::ThreadStateObject* GetStateObjectFromFEXCoreThread(FEXCore::Core::InternalThreadState* Thread) {
    return static_cast<FEX::HLE::ThreadStateObject*>(Thread->FrontendPtr);
  }

  FEX::HLE::ThreadStateObject*
  CreateThread(const FEXCore::Core::CPUState* NewThreadState = nullptr, FEX::HLE::ThreadStateObject* InheritThread = nullptr);
  void TrackThread(FEX::HLE::ThreadStateObject* Thread) {
    // Mask signals on the calling thread rather than using Thread's deferred refcount:
    // TrackThread is called from the parent thread in CreateNewThread and before RegisterTLSState.
    auto lk = FEXCore::MaskSignalsAndLockMutex(ThreadCreationMutex);
    Threads.emplace_back(Thread);
    NumThreads = Threads.size();
    for (auto& Parked : ParkedThreads) {
      if (Parked.Thread == Thread->Thread) {
        Parked.Thread = nullptr;
        CTX->UnparkThread(Thread->Thread);
        break;
      }
    }
  }

  /**
   * @brief Call this when a guest thread leaves with SYS_exit, before it is destroyed
   *
   * Linux ends a process with its last thread, but threads of FEX itself would keep it alive.
   *
   * @return If no other guest thread is left. Then the caller has to end the process.
   */
  [[nodiscard]]
  bool ExitThread(FEX::HLE::ThreadStateObject* Thread);

  void DestroyThread(FEX::HLE::ThreadStateObject* Thread, bool NeedsTLSUninstall = false);
  void StopThread(FEX::HLE::ThreadStateObject* Thread);
  void UnpauseThread(FEX::HLE::ThreadStateObject* Thread);

  void Pause();
  void Run();
  void Step();
  void Stop(bool IgnoreCurrentThread = false);

  void WaitForIdle();
  void WaitForIdleWithTimeout();
  void WaitForThreadsToRun();

  void SleepThread(FEXCore::Context::Context* CTX, FEXCore::Core::CpuStateFrame* Frame);

  void LockBeforeFork();
  void UnlockAfterFork(FEXCore::Core::InternalThreadState* Thread, bool Child);

  [[nodiscard]] auto LockLDT() {
    return FEXCore::MaskSignalsAndLockMutex(LDTMutex);
  }

  // Runs Fn with no code being compiled, passing it a function that invalidates the code of one guest range. Ranges invalidated
  // in one call can't get new code until Fn returns.
  // Passing CallingThread == nullptr (early init or inside a SIGSEGV handler) masks signals instead of touching InterruptFaultPage.
  void InvalidateGuestCodeRanges(FEXCore::Core::InternalThreadState* CallingThread, auto&& Fn) {
    // Defer/mask signals before acquiring ThreadCreationMutex so an async signal cannot enter a guest handler
    // while holding ThreadCreationMutex or CodeInvalidationMutex (and so deferred signals fire only after both unlock).
    auto ThreadCreationlk = FEXCore::GuardSignalDeferringSectionWithFallback(ThreadCreationMutex, CallingThread);
    std::lock_guard CodeInvalidationlk(CTX->GetCodeInvalidationMutex());
    Fn([this](uint64_t Start, uint64_t Length) -> bool {
      const bool Invalidated = CTX->InvalidateCodeBuffersCodeRange(Start, Length);
      for (auto& Thread : Threads) {
        CTX->InvalidateThreadCachedCodeRange(Thread->Thread, Start, Length, Invalidated);
      }
      for (auto& Parked : ParkedThreads) {
        if (Parked.Thread) {
          CTX->InvalidateThreadCachedCodeRange(Parked.Thread, Start, Length, Invalidated);
        }
      }
      if (Invalidated) {
        CTX->CountCodeDrop();
      }
      return Invalidated;
    });
  }

  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* CallingThread, uint64_t Start, uint64_t Length) {
    InvalidateGuestCodeRanges(CallingThread, [&](auto&& Invalidate) { Invalidate(Start, Length); });
  }

  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* CallingThread, uint64_t Start, uint64_t Length,
                                FEXCore::Context::CodeRangeInvalidationFn after_callback) {
    InvalidateGuestCodeRanges(CallingThread, [&](auto&& Invalidate) {
      Invalidate(Start, Length);
      // Callback while holding the locks.
      after_callback(Start, Length);
    });
  }

  void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                uint64_t HostBlockBegin = 0) {
    if (CallingThread && HostBlockBegin != 0 && CTX->TryInvalidateInlineSMCBlockLocal(CallingThread, EntryRIP, FailingRIP, HostBlockBegin)) {
      return;
    }
    auto ThreadCreationlk = FEXCore::GuardSignalDeferringSectionWithFallback(ThreadCreationMutex, CallingThread);
    std::lock_guard CodeInvalidationlk(CTX->GetCodeInvalidationMutex());
    fextl::vector<uint64_t> DroppedEntries;
    fextl::vector<uint64_t> DroppedPages;
    const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
    if (!Invalidated) {
      if (CallingThread) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
        if (FailingRIP != EntryRIP) {
          DroppedEntries.push_back(FailingRIP);
          if ((FailingRIP >> 12) != (EntryRIP >> 12)) {
            DroppedPages.push_back(FailingRIP >> 12);
          }
        }
        CTX->InvalidateThreadCachedBlock(CallingThread, DroppedEntries, DroppedPages, true);
      }
      return;
    }
    for (auto& Thread : Threads) {
      CTX->InvalidateThreadCachedBlock(Thread->Thread, DroppedEntries, DroppedPages, Thread->Thread == CallingThread);
    }
    for (auto& Parked : ParkedThreads) {
      if (Parked.Thread) {
        CTX->InvalidateThreadCachedBlock(Parked.Thread, DroppedEntries, DroppedPages, false);
      }
    }
    if (DroppedPages.size() > 1) {
      CTX->CountCodeDrop();
    }
  }

  // Makes all other threads leave the blocks that they are in, and waits until they have. Call it after invalidating these blocks, without
  // any locks. CallingThread can be nullptr, also if a guest thread calls this.
  void LeaveInvalidatedBlocks(FEXCore::Core::InternalThreadState* CallingThread);

  // From here on, LeaveInvalidatedBlocks leaves the calling thread alone. An ending thread calls this before it blocks SIGSEGV or gives up
  // its signal stack, because it can't handle the fault of a check after that.
  void EndLeaveRequests(FEX::HLE::ThreadStateObject* Thread);

  const fextl::vector<FEX::HLE::ThreadStateObject*>* GetThreads() const {
    return &Threads;
  }

  // Unlike with GetThreads, no lock is needed.
  bool HasSeveralThreads() const {
    return NumThreads.load(std::memory_order_relaxed) > 1;
  }

private:
  StatAlloc Stat;
  FEXCore::Context::Context* CTX;
  FEX::HLE::SignalDelegator* SignalDelegation;

  FEXCore::ForkableUniqueMutex ThreadCreationMutex;
  FEXCore::ForkableUniqueMutex LDTMutex;
  fextl::vector<FEX::HLE::ThreadStateObject*> Threads;
  std::atomic<size_t> NumThreads {};

  // FEXCore's states and the call-ret stacks of threads that ended. New threads use them, as it takes long to set these up, and as their
  // caches have the code that threads run when they start and end. That code must stay valid, so invalidation can't skip them.
  // Guarded by ThreadCreationMutex.
  struct ParkedThread {
    FEXCore::Core::InternalThreadState* Thread {};
    // Set by the thread that ended when it no longer uses the state. It doesn't take the mutex for this.
    std::atomic<bool> Ready {};
    // A new thread got it, but isn't in Threads yet.
    bool Taken {};
  };
  // Enough for programs that start one short thread after the other, or a few at once. Each can use some hundred KB.
  static constexpr size_t MAX_PARKED_THREADS = 8;
  std::array<ParkedThread, MAX_PARKED_THREADS> ParkedThreads {};

  // These two need ThreadCreationMutex.
  ParkedThread* ParkThread(FEXCore::Core::InternalThreadState* Thread);
  void DestroyParkedThreads();
  // Returns nullptr if there is none.
  FEXCore::Core::InternalThreadState* TakeParkedThread();

  void AllocateCallRetStack(FEXCore::Core::InternalThreadState* Thread);
  // Also frees the call-ret stack.
  void DestroyThreadState(FEXCore::Core::InternalThreadState* Thread);

  // Thread idling support.
  bool Running {};
  FEXCore::Utils::ThreadManager::IdleWaitTracker IdleWait;

  // Doesn't destroy FEXCore's state if it was parked.
  void HandleThreadDeletion(FEX::HLE::ThreadStateObject* Thread, bool NeedsTLSUninstall = false, ParkedThread* Parked = nullptr);
  void NotifyPause();
  FEX_CONFIG_OPT(ProfileStats, PROFILESTATS);
  FEX_CONFIG_OPT(Is64BitMode, IS64BIT_MODE);
};

} // namespace FEX::HLE
