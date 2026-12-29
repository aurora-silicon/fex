// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include "HotSMCPageTracker.h"
#include "SharedMutex.h"
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <string_view>

namespace FEXCore::Core {
struct InternalThreadState;
}

namespace FEXCore::Context {
class Context;
}

namespace FEX::Windows {
/**
 * @brief Handles SMC and regular code invalidation
 */
class InvalidationTracker {
public:
  InvalidationTracker(FEXCore::Context::Context& CTX, const std::unordered_map<DWORD, FEXCore::Core::InternalThreadState*>& Threads);
  void HandleMemoryProtectionNotification(uint64_t Address, uint64_t Size, ULONG Prot);
  void HandleProcessExecuteFlagsChange(ULONG Flags);
  void HandleImageMap(std::string_view Name, uint64_t Address);
  struct InvalidateContainingSectionResult {
    uint64_t SectionStart;
    uint64_t SectionSize;
  };
  struct ContainingSectionInfo {
    uint64_t SectionStart;
    uint64_t SectionSize;
    bool HasExecutableOrImage;
  };
  ContainingSectionInfo QueryContainingSection(uint64_t Address);
  // With Free set, the section is being unmapped: call EndSectionUnmap once the unmap has returned.
  InvalidateContainingSectionResult InvalidateContainingSection(uint64_t Address, bool Free);
  void EndSectionUnmap();
  void InvalidateAlignedInterval(uint64_t Address, uint64_t Size, bool Free);
  void InvalidateBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                       uint64_t HostBlockBegin = 0);
  void InvalidateDataWriteInterval(uint64_t Address, uint64_t Size);
  void ReprotectRWXIntervals(uint64_t Address, uint64_t Size);
  bool HandleRWXAccessViolation(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint64_t FaultAddress);

  // Unprotects any RWX intervals in the input interval and invalidates code
  // NOTE: CodeInvalidationMutex must be locked when calling this, and if true is returned, kept locked until the write ends.
  bool BeginUntrackedWriteLocked(uint64_t Address, uint64_t Size);

  FEXCore::HLE::ExecutableRangeInfo QueryExecutableRange(uint64_t Address);
  bool IsRangeReadOnly(uint64_t Address, uint64_t Size, uint64_t CodeAddress = 0, bool* SameImageSection = nullptr);

  // Call this before the program gets an execute fault from a NoExec block. If memory that is executable was mapped there since the
  // block was compiled, this drops the block and returns true, and the program has to go on at the same address.
  // NOTE: As for all invalidation, Threads must not change meanwhile.
  bool HandleStaleExecuteFault(FEXCore::Core::CpuStateFrame* Frame);

  // Fast shared-lock pre-check for access violations before taking ThreadCreationMutex.
  bool MayBeRWXFault(uint64_t FaultAddress);

  // Whether memory with protection Prot is executable to the decoder (any readable memory with DEP disabled).
  bool IsExecutableProt(ULONG Prot);
  // Whether any part of the range is executable to the decoder or was refused to it, and so may have translated code,
  // a NoExec block or a decoder cache entry.
  bool IntersectsExecutable(uint64_t Address, uint64_t Size);

  uint64_t GetHostPageSize() const {
    return HostPageSize;
  }

private:
  // NOTE: Must be called with IntervalsLock held.
  void ClearSMCFaultTrackerRangeLocked(uint64_t Base, uint64_t End);
  // NOTE: Must be called with IntervalsLock held.
  void PromoteHostPageToInlineSMCLocked(uint64_t HostBase, uint64_t HostEnd);
  // NOTE: Must be called with IntervalsLock held.
  void UntrapHostPageRWXLocked(uint64_t HostBase, uint64_t HostEnd);
  // NOTE: Must be called with IntervalsLock held.
  bool IsExecutableProtLocked(ULONG Prot) const;

  // QueryExecutableRange with IntervalsLock held.
  FEXCore::HLE::ExecutableRangeInfo QueryExecutableRangeLocked(uint64_t Address);

  // Whether Address is executable to the decoder. Learns the view around it if nothing has announced that one.
  // NOTE: Must be called with IntervalsLock held.
  bool LearnExecutableViewLocked(uint64_t Address);

  // Inserts Interval with the protection Prot if that makes it executable, returns false otherwise.
  // NOTE: Must be called with IntervalsLock held.
  bool InsertIfExecutableLocked(FEXCore::IntervalList<uint64_t>::Interval ProtInterval, ULONG Prot);

  void DetectMonoBackpatcherBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC);
  void DisableSMCDetection();
  void InvalidateIntervalInternal(uint64_t Address, uint64_t Size);
  // NOTE: This assumed CodeInvalidationMutex is locked by the caller
  bool InvalidateIntervalInternalLocked(uint64_t Address, uint64_t Size);

  // NOTE: If ForWriteLocked is true then this assumes CodeInvalidationMutex is locked by the caller,
  // and any code in the range will be invalidated before protection as RWX, otherwise protects as RX if false.
  bool ProtectRWXIntervalsInternal(uint64_t Address, uint64_t Size, bool ForWriteLocked);

  // Returns the correct protection for trapping (removing write) or untrapping (restoring write) an RWX interval.
  // For DEP-promoted regions (originally non-exec), uses PAGE_READONLY/PAGE_READWRITE instead of PAGE_EXECUTE_READ/PAGE_EXECUTE_READWRITE.
  // NOTE: Must be called with IntervalsLock held.
  ULONG GetTrapProt(uint64_t Address) const;
  ULONG GetUntrapProt(uint64_t Address) const;

  // Narrows Range around Address so that it either lies within an inline SMC check interval or doesn't overlap one.
  // NOTE: Must be called with IntervalsLock held.
  FEXCore::HLE::ExecutableRangeInfo ClipToInlineSMCIntervals(uint64_t Address, FEXCore::HLE::ExecutableRangeInfo Range) const;

  // NOTE: Must be called with exclusive IntervalsLock held after mutating RWXIntervals / RefusedIntervals.
  void UpdateHasRWXIntervalsLocked() {
    HasRWXIntervals.store(!RWXIntervals.Empty(), std::memory_order_release);
  }
  void UpdateHasRefusedIntervalsLocked() {
    HasRefusedIntervals.store(!RefusedIntervals.Empty(), std::memory_order_release);
  }

  FEXCore::IntervalList<uint64_t> XIntervals;
  FEXCore::IntervalList<uint64_t> RWXIntervals;
  // Subranges of RWXIntervals currently write-trapped via NtProtectVirtualMemory (PAGE_EXECUTE_READ /
  // PAGE_READONLY). Shared across threads and across CodeBuffer rotations so already-trapped pages
  // skip redundant NtProtectVirtualMemory / host mprotect() calls (mmap_lock write=true).
  // Cleared on any untrap, protection change, promotion, free/unmap, DEP change, or SMC disable.
  // Protected by IntervalsLock.
  FEXCore::IntervalList<uint64_t> TrappedRWXIntervals;
  // Writable code ranges that are never trapped, code from them is validated inline instead.
  FEXCore::IntervalList<uint64_t> InlineSMCIntervals;
  HotSMCPageTracker SMCFaultTracker;
  SharedMutex IntervalsLock;
  FEXCore::Context::Context& CTX;
  const std::unordered_map<DWORD, FEXCore::Core::InternalThreadState*>& Threads;
  std::atomic<bool> SMCDetectionDisabled {false};       // Writes protected by IntervalsLock; lock-free reads allowed
  std::atomic<bool> HasRWXIntervals {false};            // Writes protected by IntervalsLock; lock-free empty fast path
  std::atomic<bool> HasRefusedIntervals {false};        // Writes protected by IntervalsLock; lock-free empty fast path
  std::atomic<bool> DEPDisabled {false};                // Writes protected by IntervalsLock; lock-free reads in IsExecutableProt
  FEXCore::IntervalList<uint64_t> DEPPromotedIntervals; // Protected by IntervalsLock
  // Pages QueryExecutableRange refused. They may hold NoExec blocks until their code is invalidated, also if the page is executable
  // by now, so only remove a page together with that. Protected by IntervalsLock
  FEXCore::IntervalList<uint64_t> RefusedIntervals;
  // Non-executable read-only pages whose bytes were baked into translated blocks (e.g., switch jump tables in .rdata).
  // Protected by IntervalsLock.
  FEXCore::IntervalList<uint64_t> ReadOnlyTableIntervals;
  // The section an in-flight NtUnmapViewOfSection removes; callers serialise unmaps. Protected by IntervalsLock
  FEXCore::IntervalList<uint64_t>::Interval UnmappingSection {};

  bool MonoBackpatcherDetectionPending {false};
  uint64_t MonoBase {0};
  uint64_t MonoEnd {0};
  uint64_t HostPageSize {FEXCore::Utils::FEX_PAGE_SIZE};
};
} // namespace FEX::Windows
