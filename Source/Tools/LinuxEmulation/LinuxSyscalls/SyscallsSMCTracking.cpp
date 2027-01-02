// SPDX-License-Identifier: MIT
/*
$info$
category: LinuxSyscalls ~ Linux syscall emulation, marshaling and passthrough
tags: LinuxSyscalls|common
desc: SMC/MMan Tracking
$end_info$
*/

#include <Common/Config.h>
#include "Common/FDUtils.h"
#include "Common/FEXServerClient.h"
#include "Common/FileMappingBaseAddress.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <linux/fs.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/personality.h>
#include <sys/shm.h>
#include <time.h>
#include <unistd.h>
#include <xxhash.h>

#ifndef PROCMAP_QUERY
#ifndef PROCFS_IOCTL_MAGIC
#define PROCFS_IOCTL_MAGIC 'f'
#endif
enum {
  PROCMAP_QUERY_VMA_READABLE = 0x01,
  PROCMAP_QUERY_VMA_WRITABLE = 0x02,
  PROCMAP_QUERY_VMA_EXECUTABLE = 0x04,
  PROCMAP_QUERY_VMA_SHARED = 0x08,
};
struct procmap_query {
  uint64_t size;
  uint64_t query_flags;
  uint64_t query_addr;
  uint64_t vma_start;
  uint64_t vma_end;
  uint64_t vma_flags;
  uint64_t vma_page_size;
  uint64_t vma_offset;
  uint64_t inode;
  uint32_t dev_major;
  uint32_t dev_minor;
  uint32_t vma_name_size;
  uint32_t build_id_size;
  uint64_t vma_name_addr;
  uint64_t build_id_addr;
};
#define PROCMAP_QUERY _IOWR(PROCFS_IOCTL_MAGIC, 17, struct procmap_query)
#endif

#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/SyscallOutputs.h"
#include "LinuxSyscalls/SignalDelegator.h"

#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/ELFLoaderHelpers.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/OwnFDs.h>
#include <FEXCore/Utils/SMCPageLayout.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/SpinWaitLock.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXHeaderUtils/Filesystem.h>
#include <Linux/Utils/ELFParser.h>

namespace FEX::HLE {
static size_t GetSMCPageSize() {
  return FEXCore::Utils::NormalizeSMCHostPageSize(FEXCore::Allocator::GetHostPageSize());
}

static uint64_t GetSMCFaultClockTicks() {
#ifdef ARCHITECTURE_arm64
  return FEXCore::Utils::SpinWaitLock::GetCycleCounter();
#else
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL + static_cast<uint64_t>(ts.tv_nsec);
#endif
}

static uint64_t GetSMCFaultWindowTicks() {
#ifdef ARCHITECTURE_arm64
  const uint64_t Freq = FEXCore::Utils::SpinWaitLock::CycleCounterFrequency;
  return Freq ? Freq : 1'000'000'000ULL;
#else
  return 1'000'000'000ULL;
#endif
}

static void HandleSegfaultForCodeCacheFinalization(FEXCore::Core::InternalThreadState& Thread, FEXCore::MappedCodeCacheFile& Code,
                                                   uintptr_t FaultAddress) {
  FEXCORE_PROFILE_SCOPED("Load code cache page");
  size_t PageIdx = (reinterpret_cast<std::byte*>(FaultAddress) - Code.CodeBuffer.data()) / FEXCore::Utils::FEX_PAGE_SIZE;

  auto RangeToFinalize = Thread.CTX->GetCodeCache().SelectCodeRangeToFinalize(Code, PageIdx, PageIdx + 1);
  if (!RangeToFinalize.empty()) {
    Thread.CTX->GetCodeCache().FinalizeCodePages(Code, RangeToFinalize);
  }
}

void SyscallHandler::UnprotectSMCPageLocked(FEXCore::Core::InternalThreadState* Thread, uintptr_t MappingBase,
                                            const VMATracking::VMAEntry& VMAEntry, uintptr_t FaultAddress, bool BySyscall) {
  const size_t SMCPageSize = GetSMCPageSize();
  const auto FaultBase = FEXCore::Utils::AlignDownSMCPage(FaultAddress, SMCPageSize);

  // The kernel can write long after this, for example once data arrive. If another thread runs code from the page meanwhile, FEX would
  // protect it again and the system call would fail. So the page has to stay writable, which it does with inline SMC checks.
  // Only called with the locks of InvalidateGuestCodeRanges. They also guard the list of threads, and no code is compiled meanwhile.
  auto MustStayWritable = [&] {
    return BySyscall && TM.GetThreads()->size() > 1;
  };

  auto UnprotectRegionCallback = [this](uintptr_t Start, uintptr_t Length) {
    auto rv = mprotect((void*)Start, Length, PROT_READ | PROT_WRITE);
    LogMan::Throw::AFmt(rv == 0, "mprotect({}, {}) failed", Start, Length);
    // Only now, or a system call could take the page as writable too early.
    std::unique_lock InlineLock(InlineSMCMutex);
    TrappedPages.Remove({Start, Start + Length});
    if (InlineSMCIntervals.Query(Start).Enclosed) {
      PagesWithCode.Remove({Start, Start + Length});
    }
  };

  if (VMAEntry.Flags.Shared) {
    LOGMAN_THROW_A_FMT(VMAEntry.Resource, "VMA tracking error");

    const uint64_t EntryEnd = MappingBase + VMAEntry.Length;
    const uint64_t FaultStart = std::max<uint64_t>(FaultBase, MappingBase);
    const uint64_t FaultEnd = std::min<uint64_t>(FaultBase + SMCPageSize, EntryEnd);
    const uint64_t Offset = FaultStart - MappingBase + VMAEntry.Offset;
    const uint64_t OffsetEnd = Offset + (FaultEnd - FaultStart);

    LOGMAN_THROW_A_FMT(VMAEntry.Resource->VMARoot, "VMA tracking error");

    auto ComputeMirroredRange = [&](const VMATracking::VMAEntry* VMA) {
      const uint64_t OverlapStart = std::max<uint64_t>(Offset, VMA->Offset);
      const uint64_t OverlapEnd = std::min<uint64_t>(OffsetEnd, VMATracking::VMAOffsetEnd(VMA->Offset, VMA->Length));
      const uint64_t MirroredStart = OverlapStart - VMA->Offset + VMA->Base;
      return FEXCore::Utils::ComputeSMCHostPageRange(MirroredStart, OverlapEnd - OverlapStart, SMCPageSize);
    };

    // Flush all mirrors, promote hot pages to inline SMC checks if needed, then remap the page writable in the writable ones,
    // all without code being compiled in between.
    // Otherwise a thread could translate the page again from a mirror that is already flushed, while the writable mirrors are
    // still protected, and keep that translation once they are unprotected: the writes that follow wouldn't fault.
    // Pass nullptr for CallingThread: we are inside the SIGSEGV handler with signals masked by lk above, so we must not
    // use DeferredSignalRefCountGuard (whose store to a PROT_NONE InterruptFaultPage would kill the process with SIGSEGV masked).
    TM.InvalidateGuestCodeRanges(nullptr, [&](auto&& Invalidate) {
      VMATracking::VMAEntry* Mirrors[8];
      size_t NumMirrors = 0;
      bool OverflowedMirrors = false;

      bool Invalidated = false;
      VMATracking.ForEachMirror(*VMAEntry.Resource, Offset, OffsetEnd, [&](VMATracking::VMAEntry* VMA) {
        if (NumMirrors < std::size(Mirrors)) {
          Mirrors[NumMirrors++] = VMA;
        } else {
          OverflowedMirrors = true;
        }
        const auto Range = ComputeMirroredRange(VMA);
        if (!Range.Empty()) {
          Invalidated |= Invalidate(Range.Base, Range.Size());
        }
      });

      auto ForEachMirror = [&](auto&& Fn) {
        if (!OverflowedMirrors) {
          for (size_t i = 0; i < NumMirrors; ++i) {
            Fn(Mirrors[i]);
          }
        } else {
          VMATracking.ForEachMirror(*VMAEntry.Resource, Offset, OffsetEnd, Fn);
        }
      };

      if (SMCChecks == FEXCore::Config::CONFIG_SMC_MTRACK) {
        const uint64_t NowTicks = GetSMCFaultClockTicks();
        const uint64_t WindowTicks = GetSMCFaultWindowTicks();
        std::unique_lock InlineLock(InlineSMCMutex);
        bool Promote = MustStayWritable() || InlineSMCIntervals.Query(FaultBase).Enclosed;
        if (!Promote && Invalidated) {
          Promote = RecordSMCFaultLocked(FaultBase, NowTicks, WindowTicks);
        }
        if (Promote) {
          ForEachMirror([&](VMATracking::VMAEntry* VMA) {
            const auto Range = ComputeMirroredRange(VMA);
            if (!Range.Empty()) {
              InlineSMCIntervals.Insert({Range.Base, Range.End});
              for (uint64_t Page = Range.Base; Page < Range.End; Page += SMCPageSize) {
                EraseSMCFaultPageLocked(Page);
              }
            }
          });
        }
      }

      ForEachMirror([&](VMATracking::VMAEntry* VMA) {
        if (!VMA->Prot.Writable) {
          return;
        }
        const auto Range = ComputeMirroredRange(VMA);
        if (!Range.Empty()) {
          UnprotectRegionCallback(Range.Base, Range.Size());
        }
      });
    });
  } else {
    // Pass nullptr for CallingThread for the same reason as above (inside SIGSEGV handler with signals masked).
    TM.InvalidateGuestCodeRanges(nullptr, [&](auto&& Invalidate) {
      const bool Invalidated = Invalidate(FaultBase, SMCPageSize);
      const bool Promote = MustStayWritable();

      if ((Invalidated || Promote) && SMCChecks == FEXCore::Config::CONFIG_SMC_MTRACK) {
        const uint64_t NowTicks = GetSMCFaultClockTicks();
        const uint64_t WindowTicks = GetSMCFaultWindowTicks();
        std::unique_lock InlineLock(InlineSMCMutex);
        if (Promote || RecordSMCFaultLocked(FaultBase, NowTicks, WindowTicks)) {
          InlineSMCIntervals.Insert({FaultBase, FaultBase + SMCPageSize});
          EraseSMCFaultPageLocked(FaultBase);
        }
      }

      UnprotectRegionCallback(FaultBase, SMCPageSize);
    });
  }

  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedSMCCount, 1);
}

bool SyscallHandler::TryHandleSMCWriteFault(FEXCore::Core::InternalThreadState* Thread, uintptr_t FaultAddress, bool BySyscall) {
  const auto InterruptFaultPage = reinterpret_cast<uintptr_t>(&Thread->InterruptFaultPage);
  if (FaultAddress >= InterruptFaultPage && FaultAddress < InterruptFaultPage + sizeof(Thread->InterruptFaultPage)) {
    return false;
  }

  auto lk = FEXCore::MaskSignalsAndLockMutex<std::shared_lock>(VMATracking.Mutex);
  auto Entry = VMATracking.FindVMAEntry(FaultAddress);
  if (Entry == VMATracking.VMAs.end() || !Entry->second.Prot.Writable) {
    return false;
  }

  UnprotectSMCPageLocked(Thread, Entry->first, Entry->second, FaultAddress, BySyscall);
  return true;
}

// Handles segfaults from:
// - call-ret shadow stack overflow
// - guest-side self-modifying code (SMC)
// - lazy loading of mapped code cache pages
bool SyscallHandler::HandleSegfault(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext) {
  if (static_cast<const siginfo_t*>(info)->si_code <= SI_USER) {
    // Not a fault, but a signal that the program has sent, for example with tgkill. It has no address, and it can arrive at any time. If
    // this thread is just holding VMATracking.Mutex exclusively, locking it again below would fail, and the unlock after that would release
    // the lock that the interrupted code still needs. When that unlocks it as well, the mutex stays locked for good.
    return false;
  }

  const auto FaultAddress = (uintptr_t)((siginfo_t*)info)->si_addr;

  const auto InterruptFaultPage = reinterpret_cast<uintptr_t>(&Thread->InterruptFaultPage);
  if (FaultAddress >= InterruptFaultPage && FaultAddress < InterruptFaultPage + sizeof(Thread->InterruptFaultPage)) {
    // Deferred-signal InterruptFaultPage faults are handled by SignalDelegator::HandleGuestSignal.
    // Return before touching VMATracking.Mutex, which this thread may already hold exclusively when
    // a nested DeferredSignalRefCountGuard exits (e.g. OSAllocator_64Bit::Mmap inside GuestMmap).
    return false;
  }

  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
  auto CallRetStackInfo = ThreadObject->GetCallRetStackInfo();
  if (FaultAddress >= CallRetStackInfo.AllocationBase && FaultAddress < CallRetStackInfo.AllocationEnd) {
    // Reset REG_CALLRET_SP to the default location to allow for underflows/overflows
    ArchHelpers::Context::SetArmReg(ucontext, 25, CallRetStackInfo.DefaultLocation);
    return true;
  }

  {
    // Can't use the deferred signal lock in the SIGSEGV handler.
    // MaskSignalsAndLockMutex's ScopedSignalMasker also disables allocator deferred signals
    // while signals are masked, so any jemalloc -> OSAllocator_64Bit::{Mmap,Munmap} falls back
    // to signal masking instead of faulting on a PROT_NONE InterruptFaultPage.
    auto lk = FEXCore::MaskSignalsAndLockMutex<std::shared_lock>(_SyscallHandler->VMATracking.Mutex);

    auto& VMATracking = _SyscallHandler->VMATracking;

    // If the write spans two pages, they will be flushed one at a time (generating two faults)
    auto Entry = VMATracking.FindVMAEntry(FaultAddress);

    if (Entry == VMATracking.VMAs.end()) {
      // Not a guest page; check mapped code cache pages
      auto* Code = VMATracking.FindMappedCodeCacheByHostAddress(FaultAddress);
      if (!Code) {
        // Untracked address; not handled here
        return false;
      }
      std::lock_guard lk(_SyscallHandler->CodeCachePatchingMutex);
      HandleSegfaultForCodeCacheFinalization(*Thread, *Code, FaultAddress);
      return true;
    }

    // If the mapping wasn't writable, it can't be handled here
    if (!Entry->second.Prot.Writable) {
      return false;
    }

    const size_t SMCPageSize = GetSMCPageSize();
    const auto FaultBase = FEXCore::Utils::AlignDownSMCPage(FaultAddress, SMCPageSize);
    _SyscallHandler->UnprotectSMCPageLocked(Thread, Entry->first, Entry->second, FaultAddress);

    auto CTX = Thread->CTX;
    const uint64_t PC = ArchHelpers::Context::GetPc(ucontext);
    if (CTX->IsAddressInCodeBuffer(Thread, PC) && !CTX->IsCurrentBlockSingleInst(Thread, PC) &&
        CTX->IsAddressInCurrentBlock(Thread, PC, FaultBase, SMCPageSize)) {
      // The block may contain what this store or later ones change, and later ones don't fault anymore, so it has to be left.
      // But x87 and MMX registers and upper halves of YMM registers can have values that only the end of the block stores, and leaving it
      // here would lose them. In that case let the block go on to its next check for signals, where the context has everything. That is
      // before it can run any earlier instruction again. If this store or a later one changes the rest of the block, it can't wait that
      // long. HasPendingState is always false if there can be a later one, or if the address and MaxStoreSize don't show which code this
      // one changes.
      constexpr uint64_t MaxStoreSize = 32;
      const bool ChangesNextInstructions = FaultAddress + MaxStoreSize > CTX->RestoreRIPFromHostPC(Thread, PC) &&
                                           CTX->IsAddressInCurrentBlock(Thread, PC, FaultAddress, MaxStoreSize);
      if (CTX->HasPendingState(Thread, PC) && !ChangesNextInstructions) {
        ThreadObject->SignalInfo.Delegator->LeaveBlockAtNextCheck(ThreadObject);
        return true;
      }

      // Reconstruct the context and repeat the faulting instruction as a single-instruction block, so any SMC it performs is
      // immediately picked up.
      ThreadObject->SignalInfo.Delegator->LeaveBlock(Thread, ucontext, true);
    }

    return true;
  }
}

static size_t GetSMCFaultTableSetBase(uint64_t PageBase, size_t NumSets, size_t NumWays) {
  return FEXCore::Utils::GetSMCFaultTableSetBaseForPageSize(PageBase, GetSMCPageSize(), NumSets, NumWays);
}

void SyscallHandler::EraseSMCFaultPageLocked(uint64_t PageBase) {
  if (ActiveSMCFaultEntries == 0) {
    return;
  }

  static_assert(INLINE_SMC_FAULT_TABLE_SETS == 128);
  const size_t SetBase = GetSMCFaultTableSetBase(PageBase, INLINE_SMC_FAULT_TABLE_SETS, INLINE_SMC_FAULT_TABLE_WAYS);
  for (size_t i = 0; i < INLINE_SMC_FAULT_TABLE_WAYS; ++i) {
    auto& Entry = PageSMCFaultTable[SetBase + i];
    if (Entry.Count != 0 && Entry.PageBase == PageBase) {
      Entry = {};
      --ActiveSMCFaultEntries;
      return;
    }
  }
}

bool SyscallHandler::RecordSMCFaultLocked(uint64_t PageBase, uint64_t NowTicks, uint64_t WindowTicks) {
  if (InlineSMCIntervals.Query(PageBase).Enclosed) {
    return false;
  }

  static_assert(INLINE_SMC_FAULT_TABLE_SETS == 128);
  const size_t SetBase = GetSMCFaultTableSetBase(PageBase, INLINE_SMC_FAULT_TABLE_SETS, INLINE_SMC_FAULT_TABLE_WAYS);

  PageSMCFaultEntry* EmptySlot = nullptr;
  PageSMCFaultEntry* OldestSlot = nullptr;
  uint64_t OldestAge = 0;

  for (size_t i = 0; i < INLINE_SMC_FAULT_TABLE_WAYS; ++i) {
    auto& Entry = PageSMCFaultTable[SetBase + i];
    if (Entry.Count == 0) {
      if (!EmptySlot) {
        EmptySlot = &Entry;
      }
      continue;
    }

    if (Entry.PageBase == PageBase) {
      if ((NowTicks - Entry.WindowStartTicks) > WindowTicks) {
        Entry.WindowStartTicks = NowTicks;
        Entry.Count = 1;
        return false;
      }

      if (++Entry.Count >= INLINE_SMC_PROMOTION_THRESHOLD) {
        Entry = {};
        --ActiveSMCFaultEntries;
        return true;
      }

      return false;
    }

    const uint64_t Age = NowTicks - Entry.WindowStartTicks;
    if (!OldestSlot || Age > OldestAge) {
      OldestSlot = &Entry;
      OldestAge = Age;
    }
  }

  // Prefer an empty slot; otherwise evict the oldest (typically expired) entry in the set.
  PageSMCFaultEntry* Target = EmptySlot ? EmptySlot : OldestSlot;
  if (Target->Count == 0) {
    ++ActiveSMCFaultEntries;
  }
  Target->PageBase = PageBase;
  Target->WindowStartTicks = NowTicks;
  Target->Count = 1;
  return false;
}

FEXCore::HLE::ExecutableRangeInfo
SyscallHandler::ClipToInlineSMCIntervalsLocked(uint64_t Address, FEXCore::HLE::ExecutableRangeInfo Range) const {
  const auto End = Range.Base + Range.Size;
  if (SMCChecks != FEXCore::Config::CONFIG_SMC_MTRACK || !InlineSMCIntervals.Intersect({Range.Base, End})) {
    return Range;
  }

  // The decoder applies the result to the whole range, so it must either need inline checks throughout or nowhere.
  const auto InlineResult = InlineSMCIntervals.Query(Address);
  if (InlineResult.Enclosed) {
    const auto ClippedBase = std::max(Range.Base, InlineResult.Interval.Offset);
    const auto ClippedEnd = std::min(End, InlineResult.Interval.End);
    return {ClippedBase, ClippedEnd - ClippedBase, Range.Writable, true};
  }

  // Do not extend below any preceding inline interval (start at Address) or past the next inline interval.
  const auto ClippedEnd = InlineResult.Size ? std::min(End, Address + InlineResult.Size) : End;
  return {Address, ClippedEnd - Address, Range.Writable, false};
}

void SyscallHandler::AddTrappedPagesLocked(uint64_t Begin, uint64_t End) {
  // The lists don't join neighbours by themselves, and guest JITs have code on many pages in a row.
  auto Insert = [](FEXCore::IntervalList<uint64_t>& Pages, uint64_t Begin, uint64_t End) {
    if (const auto Before = Pages.Query(Begin - 1); Before.Enclosed) {
      Begin = Before.Interval.Offset;
    }
    if (const auto After = Pages.Query(End); After.Enclosed) {
      End = After.Interval.End;
    }
    Pages.Insert({Begin, End});
  };
  Insert(TrappedPages, Begin, End);
  Insert(PagesWithCode, Begin, End);

  const bool First = TrappedPagesEnd == 0;
  TrappedPagesBegin = std::min(TrappedPagesBegin.load(), Begin);
  TrappedPagesEnd = std::max(TrappedPagesEnd.load(), End);
  if (First) {
    StopDirectSyscallsWithOutputs();
  }
}

void SyscallHandler::ProtectNonInlineRangeLocked(uintptr_t ExecBase, uintptr_t ProtBase, uintptr_t Size) {
  const size_t SMCPageSize = GetSMCPageSize();
  auto Protect = [this](uintptr_t SpanProtBase, uintptr_t SpanSize) {
    // First, so that no system call can miss a page that is protected already.
    AddTrappedPagesLocked(SpanProtBase, SpanProtBase + SpanSize);
    int rv = mprotect(reinterpret_cast<void*>(SpanProtBase), SpanSize, PROT_READ);
    LogMan::Throw::AFmt(rv == 0, "mprotect({}, {}) failed", SpanProtBase, SpanSize);
  };
  FEXCore::Utils::ForEachNonInlineSMCProtectSpan(ExecBase, ProtBase, Size, SMCPageSize, InlineSMCIntervals, Protect);
}

void SyscallHandler::ClearInlineSMCState(uintptr_t Base, uintptr_t Size) {
  const size_t SMCPageSize = GetSMCPageSize();
  const auto Range = FEXCore::Utils::ComputeSMCHostPageRange(Base, Size, SMCPageSize);
  if (Range.Empty()) {
    return;
  }

  std::unique_lock InlineLock(InlineSMCMutex);
  if (!InlineSMCIntervals.Empty()) {
    InlineSMCIntervals.Remove({Range.Base, Range.End});
  }
  if (!PagesWithCode.Empty()) {
    TrappedPages.Remove({Range.Base, Range.End});
    PagesWithCode.Remove({Range.Base, Range.End});
  }
  if (ActiveSMCFaultEntries != 0) {
    const uint64_t NumPages = Range.Size() / SMCPageSize;
    if (NumPages <= INLINE_SMC_FAULT_TABLE_SETS / 4) {
      for (uint64_t Page = Range.Base; Page < Range.End; Page += SMCPageSize) {
        EraseSMCFaultPageLocked(Page);
      }
    } else {
      for (auto& Entry : PageSMCFaultTable) {
        if (Entry.Count != 0 && Entry.PageBase >= Range.Base && Entry.PageBase < Range.End) {
          Entry = {};
          --ActiveSMCFaultEntries;
          if (ActiveSMCFaultEntries == 0) {
            break;
          }
        }
      }
    }
  }
}

void SyscallHandler::MarkGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) {
  const auto Range = FEXCore::Utils::ComputeSMCHostPageRange(Start, Length, GetSMCPageSize());
  if (Range.Empty()) {
    return;
  }
  const auto Base = Range.Base;
  const auto Top = Range.End;

  {
    if (SMCChecks != FEXCore::Config::CONFIG_SMC_MTRACK) {
      return;
    }

    auto lk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(VMATracking.Mutex, Thread);
    // Only locked once there is something to protect. Most code isn't writable.
    std::unique_lock InlineLock(InlineSMCMutex, std::defer_lock);
    auto Protect = [&](uint64_t ExecBase, uint64_t ProtBase, uint64_t Size) {
      if (!InlineLock.owns_lock()) {
        InlineLock.lock();
      }
      ProtectNonInlineRangeLocked(ExecBase, ProtBase, Size);
    };
    const bool ReadImpliesExec = Thread && (FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->persona & READ_IMPLIES_EXEC);

    // Find the first mapping at or after the range ends, or ::end().
    // Top points to the address after the end of the range
    auto Mapping = VMATracking.VMAs.lower_bound(Top);

    while (Mapping != VMATracking.VMAs.begin()) {
      Mapping--;

      const auto MapBase = Mapping->first;
      const auto MapTop = MapBase + Mapping->second.Length;

      if (MapTop <= Base) {
        // Mapping ends before the Range start, exit
        break;
      } else {
        const bool Decodable = Mapping->second.Prot.Executable || (ReadImpliesExec && Mapping->second.Prot.Readable);
        if (!Decodable) {
          continue;
        }

        const auto ProtectBase = std::max(MapBase, Base);
        const auto ProtectSize = std::min(MapTop, Top) - ProtectBase;

        if (Mapping->second.Flags.Shared) {
          LOGMAN_THROW_A_FMT(Mapping->second.Resource, "VMA tracking error");

          const auto OffsetBase = ProtectBase - Mapping->first + Mapping->second.Offset;
          const auto OffsetTop = OffsetBase + ProtectSize;

          LOGMAN_THROW_A_FMT(Mapping->second.Resource->VMARoot, "VMA tracking error");

          VMATracking.ForEachMirror(*Mapping->second.Resource, OffsetBase, OffsetTop, [&](VMATracking::VMAEntry* VMA) {
            if (!VMA->Prot.Writable) {
              return;
            }
            const auto VMAOffsetBase = VMA->Offset;
            const auto VMAOffsetTop = VMATracking::VMAOffsetEnd(VMA->Offset, VMA->Length);
            const auto MirroredBase = std::max(VMAOffsetBase, OffsetBase);
            const auto MirroredSize = std::min(OffsetTop, VMAOffsetTop) - MirroredBase;
            const auto ExecBase = MirroredBase - Mapping->second.Offset + Mapping->first;
            const auto ProtBase = MirroredBase - VMAOffsetBase + VMA->Base;

            Protect(ExecBase, ProtBase, MirroredSize);
          });

        } else if (Mapping->second.Prot.Writable) {
          Protect(ProtectBase, ProtectBase, ProtectSize);
        }
      }
    }
  }
}

void SyscallHandler::ProtectNewWritableAliases(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) {
  if (Length == 0 || SMCChecks != FEXCore::Config::CONFIG_SMC_MTRACK) {
    return;
  }

  const auto Range = FEXCore::Utils::ComputeSMCHostPageRange(Start, Length, GetSMCPageSize());
  if (Range.Empty()) {
    return;
  }
  Start = Range.Base;
  const auto Top = Range.End;

  std::unique_lock InlineLock(InlineSMCMutex);
  const bool ReadImpliesExec = Thread && (FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->persona & READ_IMPLIES_EXEC);

  for (auto Mapping = VMATracking.VMAs.lower_bound(Top); Mapping != VMATracking.VMAs.begin();) {
    --Mapping;
    const auto& View = Mapping->second;
    if (View.Base + View.Length <= Start) {
      break;
    }
    if (!View.Flags.Shared || !View.Prot.Writable) {
      continue;
    }
    LOGMAN_THROW_A_FMT(View.Resource, "VMA tracking error");

    const auto ViewBase = std::max(View.Base, Start);
    const auto OffsetBase = ViewBase - View.Base + View.Offset;
    const auto OffsetTop = OffsetBase + (std::min(View.Base + View.Length, Top) - ViewBase);

    // The view's own code (if it is also executable) was invalidated by the mmap or mprotect that made it writable
    VMATracking.ForEachMirror(*View.Resource, OffsetBase, OffsetTop, [&](VMATracking::VMAEntry* VMA) {
      const bool Decodable = VMA->Prot.Executable || (ReadImpliesExec && VMA->Prot.Readable);
      if (VMA == &View || !Decodable) {
        return;
      }

      const auto ProtectOffset = std::max(VMA->Offset, OffsetBase);
      const auto ProtectSize = std::min(VMATracking::VMAOffsetEnd(VMA->Offset, VMA->Length), OffsetTop) - ProtectOffset;
      const auto ExecBase = ProtectOffset - VMA->Offset + VMA->Base;
      const auto ProtectBase = ProtectOffset - View.Offset + View.Base;
      ProtectNonInlineRangeLocked(ExecBase, ProtectBase, ProtectSize);
    });
  }
}

// The first page from Begin on that is trapped, or Begin itself if it is on such a page. If a system call is known to write there, and
// another thread can run code meanwhile, this also finds pages that are writable only until their code runs.
std::optional<uint64_t> SyscallHandler::FindTrappedPageLocked(uint64_t Begin, uint64_t End, bool EndKnown) const {
  if (Begin >= End) {
    return std::nullopt;
  }
  const auto Trapped = (EndKnown && TM.HasSeveralThreads() ? PagesWithCode : TrappedPages).Query(Begin);
  if (Trapped.Enclosed) {
    return Begin;
  }
  if (Trapped.Size == 0 || Trapped.Interval.Offset >= End) {
    return std::nullopt;
  }
  return Trapped.Interval.Offset;
}

// Up to where the guest can write without a gap from Begin on, or up to the end of the first mapping. Not more than End.
// Without a thread, the lock masks signals instead of deferring them.
uint64_t SyscallHandler::FindEndOfWritableMemory(FEXCore::Core::InternalThreadState* Thread, uint64_t Begin, uint64_t End, bool FirstMappingOnly) {
  auto lk = FEXCore::GuardSignalDeferringSectionWithFallback<std::shared_lock>(VMATracking.Mutex, Thread);
  uint64_t Top = Begin;
  for (auto Mapping = VMATracking.FindVMAEntry(Begin); Mapping != VMATracking.VMAs.end(); ++Mapping) {
    if (Mapping->first > Top || !Mapping->second.Prot.Writable) {
      break;
    }
    Top = Mapping->first + Mapping->second.Length;
    if (FirstMappingOnly || Top >= End) {
      break;
    }
  }
  return std::min(Top, End);
}

// Fn gets the address and the end of each part of guest memory that the system call of this thread can have the kernel write, and if the
// end is known. Otherwise the kernel can write as much as that.
void SyscallHandler::ForEachSyscallOutput(FEXCore::Core::CpuStateFrame* Frame, auto&& Fn) const {
  const bool Is64Bit = Is64BitMode();
  std::array<uint64_t, 7> Args;
  for (size_t i = 0; i < Args.size(); ++i) {
    Args[i] = GetArg(Is64Bit, Frame, i);
  }

  auto Visit = [&](uint64_t Address, uint64_t Size, bool SizeKnown) {
    Fn(Address, Size > ~0ULL - Address ? ~0ULL : Address + Size, SizeKnown);
  };
  if (Is64Bit) {
    ForEachOutputOfSyscall<true>(Args, Visit);
  } else {
    ForEachOutputOfSyscall<false>(Args, Visit);
  }
}

// The kernel can't write to a protected page: the system call fails with EFAULT or does less than it was asked for. Repeating it after that
// isn't possible in general. A datagram is lost by then, an eventfd is reset, a child is reaped, and a short count can also mean that there
// is no more data. So do here what a store by the guest would do, before the call.
//
// If there are other threads, the pages get inline SMC checks, so they stay writable while the call waits. That is also done for pages that
// aren't protected now because the guest has stored something there since their code ran. It doesn't help a page that has run no code yet.
// If another thread runs code from it while the call waits, FEX protects it and the call still fails.
//
// Pages that the guest can't write stay as they are, so the results are those of Linux for them.
void SyscallHandler::MakeSyscallOutputsWritable(FEXCore::Core::CpuStateFrame* Frame, bool InSignalHandler) {
  const auto Thread = Frame->Thread;
  // A deferred guest signal would be delivered as soon as the lock is free, but a signal handler of FEX has to end first.
  const auto LockingThread = InSignalHandler ? nullptr : Thread;
  const uint64_t PagesBegin = TrappedPagesBegin.load(std::memory_order_relaxed);
  const uint64_t PagesEnd = TrappedPagesEnd.load(std::memory_order_relaxed);

  struct Output {
    uint64_t Address;
    uint64_t End;
    bool EndKnown;
  };
  // A call with vectors can have more than a thousand. All threads share the lock, so take it once for many of them.
  std::array<Output, 64> Outputs;
  size_t NumOutputs {};

  auto MakeWritable = [&](const Output& Entry) {
    auto FindTrappedPage = [&](uint64_t Begin, uint64_t End) {
      auto InlineLock = FEXCore::GuardSignalDeferringSectionWithFallback<std::shared_lock>(InlineSMCMutex, LockingThread);
      return FindTrappedPageLocked(Begin, End, Entry.EndKnown);
    };

    // The kernel stops at the first page that it can't write, and programs can pass a size that is much larger than the buffer. If the end
    // isn't known, take only the mapping of the address. What follows can be code that has nothing to do with this.
    const uint64_t End = FindEndOfWritableMemory(LockingThread, Entry.Address, Entry.End, !Entry.EndKnown);
    const size_t SMCPageSize = GetSMCPageSize();
    auto Page = FindTrappedPage(std::max(Entry.Address, PagesBegin), End);
    while (Page) {
      // Does nothing if another thread was faster, or if the guest can't write the page.
      // Without a known end most of these pages aren't written. That is no reason to give them inline checks for good.
      TryHandleSMCWriteFault(Thread, *Page, Entry.EndKnown);
      Page = FindTrappedPage(FEXCore::Utils::AlignDownSMCPage(*Page, SMCPageSize) + SMCPageSize, End);
    }
  };

  auto HandleOutputs = [&] {
    // Most have no trapped page. Keep only the others.
    size_t NumTrapped {};
    if (NumOutputs != 0) {
      auto InlineLock = FEXCore::GuardSignalDeferringSectionWithFallback<std::shared_lock>(InlineSMCMutex, LockingThread);
      for (size_t i = 0; i < NumOutputs; ++i) {
        if (FindTrappedPageLocked(std::max(Outputs[i].Address, PagesBegin), Outputs[i].End, Outputs[i].EndKnown)) {
          Outputs[NumTrapped++] = Outputs[i];
        }
      }
    }
    for (size_t i = 0; i < NumTrapped; ++i) {
      MakeWritable(Outputs[i]);
    }
    NumOutputs = 0;
  };

  ForEachSyscallOutput(Frame, [&](uint64_t Address, uint64_t End, bool EndKnown) {
    End = std::min(End, PagesEnd);
    if (std::max(Address, PagesBegin) >= End) {
      return;
    }
    if (NumOutputs == Outputs.size()) {
      HandleOutputs();
    }
    Outputs[NumOutputs++] = {Address, End, EndKnown};
  });
  HandleOutputs();
}

// The handler can have run code from a page that the system call writes to, and FEX protected the page again. The kernel goes on with the
// call without a return to FEX.
void SyscallHandler::ResumeSyscallAfterSignal(FEXCore::Core::CpuStateFrame* Frame) {
  const bool InThunkCall = (Frame->InSyscallInfo & FEXCore::Core::CpuStateFrame::IN_THUNK_CALL) != 0;
  if (!InThunkCall && TrappedPagesEnd.load(std::memory_order_relaxed) != 0) [[unlikely]] {
    MakeSyscallOutputsWritable(Frame, true);
  }
}

void SyscallHandler::InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length) {
  // The memory is the same as before. JIT code can call this, so it mustn't wait until other threads leave their blocks: one of them could
  // wait here, too.
  if (SMCChecks != FEXCore::Config::CONFIG_SMC_NONE) {
    TM.InvalidateGuestCodeRange(Thread, Start, Length);
  }
}

void SyscallHandler::InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                              uint64_t HostBlockBegin) {
  if (SMCChecks != FEXCore::Config::CONFIG_SMC_NONE) {
    TM.InvalidateGuestCodeBlock(Thread, EntryRIP, FailingRIP, HostBlockBegin);
  }
}

bool SyscallHandler::IsReadOnlyRangeUsedLocked(uint64_t Begin, uint64_t End) const {
  return (!ReadOnlyTableIntervals.Empty() && ReadOnlyTableIntervals.Intersect({Begin, End})) ||
         std::ranges::any_of(ReadOnlyInvalidations, [&](const auto& Other) { return Other.Offset < End && Begin < Other.End; });
}

bool SyscallHandler::BeginReadOnlyInvalidation(FEXCore::Core::InternalThreadState* Thread, const ChangedRanges& Ranges) {
  auto InlineLock = FEXCore::GuardSignalDeferringSectionWithFallback(InlineSMCMutex, Thread);
  const auto IsUsed = [this](const ChangedRange& Changed) {
    const auto Range = FEXCore::Utils::ComputeSMCHostPageRange(Changed.Base, Changed.Size, GetSMCPageSize());
    return !Range.Empty() && IsReadOnlyRangeUsedLocked(Range.Base, Range.End);
  };
  if (std::ranges::none_of(Ranges, IsUsed)) {
    return false;
  }

  for (const auto& Changed : Ranges) {
    const auto Range = FEXCore::Utils::ComputeSMCHostPageRange(Changed.Base, Changed.Size, GetSMCPageSize());
    if (!Range.Empty()) {
      ReadOnlyTableIntervals.Remove({Range.Base, Range.End});
      ReadOnlyInvalidations.emplace_back(Range.Base, Range.End);
    }
  }
  return true;
}

void SyscallHandler::EndReadOnlyInvalidation(FEXCore::Core::InternalThreadState* Thread, const ChangedRanges& Ranges) {
  auto InlineLock = FEXCore::GuardSignalDeferringSectionWithFallback(InlineSMCMutex, Thread);
  for (const auto& Changed : Ranges) {
    const auto Range = FEXCore::Utils::ComputeSMCHostPageRange(Changed.Base, Changed.Size, GetSMCPageSize());
    // Another thread can have added the same range. It doesn't matter which one of these goes.
    const auto It =
      std::ranges::find_if(ReadOnlyInvalidations, [&](const auto& Other) { return Other.Offset == Range.Base && Other.End == Range.End; });
    if (!Range.Empty() && It != ReadOnlyInvalidations.end()) {
      ReadOnlyInvalidations.erase(It);
    }
  }
}

static FEXCore::ExecutableFileSectionInfo BuildSectionInfo(const VMATracking::MappedResource& Resource, uint64_t Base, uint64_t Size) {
  return FEXCore::ExecutableFileSectionInfo {*Resource.MappedFile, Resource.FirstVMA()->Base, Base, Base + Size};
}

std::optional<FEXCore::ExecutableFileSectionInfo>
SyscallHandler::LookupExecutableFileSection(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestAddr) {
  auto lk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(VMATracking.Mutex, Thread);

  auto EntryIt = VMATracking.FindVMAEntry(GuestAddr);
  if (EntryIt == VMATracking.VMAs.end() || !EntryIt->second.Resource || !EntryIt->second.Resource->MappedFile) {
    return std::nullopt;
  }

  auto& [MappingBaseAddr, Entry] = *EntryIt;
  return BuildSectionInfo(*Entry.Resource, MappingBaseAddr, Entry.Length);
}

FEXCore::HLE::ExecutableRangeInfo SyscallHandler::QueryGuestExecutableRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) {
  auto lk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(VMATracking.Mutex, Thread);
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);

  auto Entry = VMATracking.FindVMAEntry(Address);
  if (Entry == VMATracking.VMAs.end() ||
      (!Entry->second.Prot.Executable && (!(ThreadObject->persona & READ_IMPLIES_EXEC) || !Entry->second.Prot.Readable))) {
    return {0, 0, false};
  }

  FEXCore::HLE::ExecutableRangeInfo Range {Entry->first, Entry->second.Length, Entry->second.Prot.Writable, false};
  if (SMCChecks != FEXCore::Config::CONFIG_SMC_MTRACK) {
    return Range;
  }

  std::shared_lock InlineLock(InlineSMCMutex);
  return ClipToInlineSMCIntervalsLocked(Address, Range);
}

bool SyscallHandler::IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t Size, uint64_t CodeAddress,
                                          bool* SameImageSection) {
  if (SameImageSection) {
    *SameImageSection = false;
  }
  if (Size == 0 || Address + Size < Address) {
    return false;
  }

  auto lk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(VMATracking.Mutex, Thread);

  VMATracking::MappedResource* CodeResource = nullptr;
  if (CodeAddress != 0) {
    auto CodeEntry = VMATracking.FindVMAEntry(CodeAddress);
    if (CodeEntry != VMATracking.VMAs.end() && CodeEntry->second.Resource && CodeEntry->second.Resource->MappedFile) {
      CodeResource = CodeEntry->second.Resource;
    }
  }

  bool AllSameImage = CodeResource != nullptr;
  const uint64_t End = Address + Size;
  uint64_t Cur = Address;

  while (Cur < End) {
    auto Entry = VMATracking.FindVMAEntry(Cur);
    if (Entry == VMATracking.VMAs.end()) {
      return false;
    }
    const auto& VMA = Entry->second;
    if (!VMA.Prot.Readable || VMA.Prot.Writable || VMA.Flags.Shared) {
      return false;
    }
    if (AllSameImage && (!VMA.Resource || VMA.Resource != CodeResource)) {
      AllSameImage = false;
    }
    const uint64_t EntryEnd = Entry->first + VMA.Length;
    if (EntryEnd <= Cur) {
      return false;
    }
    Cur = std::min(EntryEnd, End);
  }

  const auto PageRange = FEXCore::Utils::ComputeSMCHostPageRange(Address, Size, GetSMCPageSize());
  // Without SMC checks nothing is invalidated, so nothing would ever take the pages out again.
  if (SMCChecks != FEXCore::Config::CONFIG_SMC_NONE && !PageRange.Empty()) {
    std::unique_lock InlineLock(InlineSMCMutex);
    ReadOnlyTableIntervals.Insert({PageRange.Base, PageRange.End});
  }

  if (SameImageSection) {
    *SameImageSection = AllSameImage;
  }
  return true;
}

struct ReadELFHeadersResult {
  fextl::vector<Elf64_Phdr> ProgramHeaders;
  fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> Relocations;
  fextl::vector<uint8_t> BuildID;
  bool HasCodeRelocations;
};

// Only the code cache needs the relocations. Large files have many, so callers can leave them out.
static ReadELFHeadersResult ReadELFHeaders(int FD, bool WithRelocations) {
  char Magic[SELFMAG];
  if (!ELFParser::PreadExact(FD, Magic, sizeof(Magic), 0) || std::memcmp(ELFMAG, Magic, sizeof(Magic)) != 0) {
    // Not an ELF file. ReadElf below would log an error for it.
    return {};
  }

  // Re-open the file with a fresh file descriptor (and let ELFParser close it on return).
  // NOTE: FDs returned by dup() share the same cursor state, so reading from them would have observable side effects.
  auto NewFD = open(fextl::fmt::format("/proc/self/fd/{}", FD).c_str(), O_RDONLY);

  ELFParser Parser;
  if (!Parser.ReadElf(NewFD)) {
    return {};
  }

  fextl::robin_map<uint32_t, FEXCore::GuestRelocationType> Relocations;
  bool HasCodeRelocations = false;
  if (WithRelocations) {
    Relocations = Parser.PopulateRelocations();
    HasCodeRelocations = Parser.HasCodeRelocations();
  }
  auto buildid = Parser.GetBuildID();
  return ReadELFHeadersResult {std::move(Parser.phdrs), std::move(Relocations), buildid, HasCodeRelocations};
}

static fextl::unique_ptr<FEXCore::MappedCodeCacheFile>
LoadCodeCache(FEXCore::Core::InternalThreadState& Thread, VMATracking::VMATracking& VMATracking,
              const FEXCore::ExecutableFileInfo& FileInfo, uint64_t CodeCacheConfigId, uint64_t FileStartVA) {
  auto& CodeCache = Thread.CTX->GetCodeCache();

  auto CacheFilename = fextl::fmt::format("{}cache/{}-{:016x}", FEX::Config::GetCacheDirectory(),
                                          FEXCore::CodeMap::GetBaseFilename(FileInfo, false), CodeCacheConfigId);
  int CacheFD = open(CacheFilename.c_str(), O_RDONLY);
  if (CacheFD == -1) {
    LogMan::Msg::IFmt("Cache file does not exist: {}", CacheFilename);
    return nullptr;
  }

  struct stat buf;
  if (fstat(CacheFD, &buf) != 0) {
    LogMan::Msg::EFmt("Invalid cache file: {}", CacheFilename);
    close(CacheFD);
    return nullptr;
  }

  auto CacheFileSize = static_cast<std::size_t>(buf.st_size);
  auto MappedCache = (std::byte*)FEXCore::Allocator::mmap(nullptr, CacheFileSize, PROT_READ, MAP_PRIVATE, CacheFD, 0);
  close(CacheFD);
  if (!MappedCache || MappedCache == MAP_FAILED) {
    LogMan::Msg::EFmt("Failed to map code cache into memory");
    return nullptr;
  }

  auto Result = CodeCache.LoadCache(std::span {MappedCache, CacheFileSize}, FileInfo, FileStartVA);
  if (!Result) {
    FEXCore::Allocator::munmap(MappedCache, CacheFileSize);
    return nullptr;
  }

  // NOTE: This is synchronized by acquiring VMATracking.Mutex at call site
  CodeCache.RegisterMappedCodeBuffer(*Result);

  return Result;
}

// The emulated CPU has no protection keys, and on such x86 CPUs Linux makes PROT_EXEC memory readable. Arm64 with EPAN maps
// PROT_EXEC alone as execute-only, where the frontend could not read the guest code it translates: a decode fault there
// holds the code invalidation lock into the guest's SIGSEGV handler. So exec implies read on the host, as on that x86.
int SyscallHandler::HostProtection(int prot) {
  return (prot & PROT_EXEC) ? (prot | PROT_READ) : prot;
}

void* SyscallHandler::GuestMmap(bool Is64Bit, FEXCore::Core::InternalThreadState* Thread, void* addr, size_t length, int prot, int flags,
                                int fd, off_t offset) {
  LOGMAN_THROW_A_FMT(Is64Bit || (length >> 32) == 0, "values must fit to 32 bits");

  uint64_t Result;
  const size_t SMCPageSize = GetSMCPageSize();
  const size_t Size = FEXCore::Utils::AlignUpSMCPageSize(length, SMCPageSize);
  std::optional<LateApplyExtendedVolatileMetadata> LateMetadata = std::nullopt;

  std::optional<FEXCore::ExecutableFileSectionInfo> CachedSection;
  bool PendingResourceDeletion;

  {
    // NOTE: Frontend calls this with a nullptr Thread during initialization, but
    //       providing this code with a valid Thread object earlier would allow
    //       us to be more optimal by using GuardSignalDeferringSection instead
    auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(VMATracking.Mutex, Thread);

    bool Map32Bit = !Is64Bit || (flags & FEX::HLE::X86_64_MAP_32BIT);
    if (Map32Bit) {
      Result = (uint64_t)Get32BitAllocator()->Mmap((void*)addr, length, HostProtection(prot), flags, fd, offset);
      if (FEX::HLE::HasSyscallError(Result)) {
        return reinterpret_cast<void*>(Result);
      }
      LOGMAN_THROW_A_FMT(Is64Bit || (Result >> 32) == 0 || (Result >> 32) == 0xFFFFFFFF, "values must fit to 32 bits");
    } else {
      Result = reinterpret_cast<uint64_t>(::mmap(reinterpret_cast<void*>(addr), length, HostProtection(prot), flags, fd, offset));
      if (Result == ~0ULL) {
        return reinterpret_cast<void*>(-errno);
      }
    }

    LateMetadata = TrackMmap(Thread, Result, length, prot, flags, fd, offset, CachedSection);
    ProtectNewWritableAliases(Thread, Result, Size);
    PendingResourceDeletion = VMATracking.HasPendingResourceDeletions();
  }

  InvalidateCodeRangeIfNecessary(Thread, Result, Size, PendingResourceDeletion);

  if (LateMetadata) {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSectionWithFallback(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->AddForceTSOInformation(LateMetadata->VolatileValidRanges, std::move(LateMetadata->VolatileInstructions));
  }

  if (EnableCodeCaching && CachedSection) {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(CTX->GetCodeInvalidationMutex(), Thread);
    Thread->CTX->GetCodeCache().EnableLoadedSection(
      Thread, *static_cast<const VMATracking::ExecutableFileState&>(CachedSection->FileInfo).MappedCache, *CachedSection);
  }

  return reinterpret_cast<void*>(Result);
}

uint64_t SyscallHandler::GuestMunmap(bool Is64Bit, FEXCore::Core::InternalThreadState* Thread, void* addr, uint64_t length) {
  LOGMAN_THROW_A_FMT(Is64Bit || (reinterpret_cast<uintptr_t>(addr) >> 32) == 0, "values must fit to 32 bits: {}", fmt::ptr(addr));
  LOGMAN_THROW_A_FMT(Is64Bit || (length >> 32) == 0, "values must fit to 32 bits");

  uint64_t Result;
  const uint64_t Size = FEXCore::Utils::AlignUpSMCPageSize(length, GetSMCPageSize());
  bool PendingResourceDeletion;

  {
    // Frontend calls this with nullptr Thread during initialization.
    // This is why `GuardSignalDeferringSectionWithFallback` is used here.
    // To be more optimal the frontend should provide this code with a valid Thread object earlier.
    auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(VMATracking.Mutex, Thread);

    if (Is64Bit) {
      // Any mapping of a 64-bit process can lie below 4 GiB, and a range can reach across that. The allocator only has the ones that were
      // made with MAP_32BIT.
      Result = ::munmap(addr, length);
      if (Result == -1) {
        return -errno;
      }
      if (reinterpret_cast<uintptr_t>(addr) < 0x1'0000'0000ULL) {
        Get32BitAllocator()->MarkUnmapped(addr, length);
      }
    } else {
      Result = Get32BitAllocator()->Munmap(addr, length);
      if (FEX::HLE::HasSyscallError(Result)) {
        return Result;
      }
    }
    TrackMunmap(Thread, addr, length);
    PendingResourceDeletion = VMATracking.HasPendingResourceDeletions();
  }
  InvalidateCodeRangeIfNecessary(Thread, reinterpret_cast<uint64_t>(addr), Size, PendingResourceDeletion);

  if (length) {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSectionWithFallback(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->RemoveForceTSOInformation(reinterpret_cast<uint64_t>(addr), length);
  }

  return Result;
}

uint64_t SyscallHandler::GuestMremap(bool Is64Bit, FEXCore::Core::InternalThreadState* Thread, void* old_address, size_t old_size,
                                     size_t new_size, int flags, void* new_address) {
  uint64_t Result {};

  const size_t SMCPageSize = GetSMCPageSize();
  const uint64_t AlignedOldSize = FEXCore::Utils::AlignUpSMCPageSize(old_size, SMCPageSize);
  const uint64_t AlignedNewSize = FEXCore::Utils::AlignUpSMCPageSize(new_size, SMCPageSize);

  {
    auto lk = FEXCore::GuardSignalDeferringSection(VMATracking.Mutex, Thread);
    if (Is64Bit) {
      Result = reinterpret_cast<uint64_t>(::mremap(old_address, old_size, new_size, flags, new_address));
      if (Result == -1) {
        return -errno;
      }
      // Like in GuestMunmap, the allocator has to know which addresses are free again: all old ones after a move, the end after a shrink.
      const uint64_t OldAddress = reinterpret_cast<uint64_t>(old_address);
      const uint64_t KeptSize = Result == OldAddress ? AlignedNewSize : 0;
      if (OldAddress < 0x1'0000'0000ULL && KeptSize < AlignedOldSize && !(flags & MREMAP_DONTUNMAP)) {
        Get32BitAllocator()->MarkUnmapped(reinterpret_cast<void*>(OldAddress + KeptSize), AlignedOldSize - KeptSize);
      }
    } else {
      Result = reinterpret_cast<uint64_t>(Get32BitAllocator()->Mremap(old_address, old_size, new_size, flags, new_address));
      if (FEX::HLE::HasSyscallError(Result)) {
        return Result;
      }
    }
    TrackMremap(Thread, reinterpret_cast<uint64_t>(old_address), old_size, new_size, flags, Result);
    ProtectNewWritableAliases(Thread, Result, AlignedNewSize);
  }

  InvalidateCodeRangeIfNecessaryOnRemap(Thread, reinterpret_cast<uint64_t>(old_address), Result, AlignedOldSize, AlignedNewSize);
  return Result;
}

void SyscallHandler::TriggerGuestLibWrapperCodeCacheLoad(FEXCore::Core::InternalThreadState& Thread, uint64_t AnyAddr) {
  if (!EnableCodeCaching) {
    return;
  }

  // TODO: Instead of deferring the entire cache load, only delay applicance of sha256 relocations!

  auto lk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(VMATracking.Mutex, &Thread);
  auto VMAEntry = VMATracking.FindVMAEntry(reinterpret_cast<uint64_t>(AnyAddr));

  VMAEntry->second.Resource->ForEachVMA([&](VMATracking::VMAEntry* VMA) {
    if (!VMA->Prot.Executable) {
      return;
    }

    auto SectionInfo = BuildSectionInfo(*VMAEntry->second.Resource, VMA->Base, VMA->Length);
    LoadCodeCache(Thread, VMATracking, SectionInfo.FileInfo, CodeCacheConfigId, SectionInfo.FileStartVA);
  });
}

int SyscallHandler::OpenCodeMapFile() {
  // Query from FEXServer whether this is the first instance of this executable; if it is, also enable code dumping!
  FEX_CONFIG_OPT(RootFSPath, ROOTFS);
  FEX_CONFIG_OPT(Multiblock, MULTIBLOCK);
  auto ProgramName = FEXCore::Config::Get(FEXCore::Config::CONFIG_APP_FILENAME);
  LOGMAN_THROW_A_FMT(ProgramName && ProgramName.value()->c_str()[0] == '/', "");

  // Check RootFS first, then the plain path
  auto ProgramFD = open((RootFSPath() + ProgramName.value()->c_str()).c_str(), O_RDONLY);
  if (ProgramFD == -1) {
    ProgramFD = open(ProgramName.value()->c_str(), O_RDONLY);
  }
  if (ProgramFD == -1) {
    return -1;
  }

  int CodeMapFD = FEXServerClient::RequestCodeMapFD(FEXServerClient::GetServerFD(), ProgramFD, Multiblock);
  close(ProgramFD);
  if (CodeMapFD == -1) {
    return -1;
  }

  // Acquire exclusive lock to prevent FEXServer from processing this file eagerly
  [[maybe_unused]] auto ret = flock(CodeMapFD, LOCK_EX);
  LOGMAN_THROW_A_FMT(ret == 0, "Could not lock code map");

  // Ensure the file descriptor is closed on exec
  auto flags = fcntl(CodeMapFD, F_GETFD);
  fcntl(CodeMapFD, F_SETFD, flags | FD_CLOEXEC);
  return FEXCore::Utils::OwnFDs::Adopt(CodeMapFD);
}

struct KernelQueryResult {
  bool Ok;
  uint64_t ChangedEnd;
  bool StoppedAtHole;
};

static bool HostProtMatchesKernel(int HostProt, bool ThreadReadImpliesExec, bool R, bool W, bool X) {
  const bool NeedR = (HostProt & PROT_READ) != 0;
  const bool NeedW = (HostProt & PROT_WRITE) != 0;
  const bool NeedX = (HostProt & PROT_EXEC) != 0;
  if (R != NeedR || W != NeedW) {
    return false;
  }
  if (ThreadReadImpliesExec && NeedR && !NeedX) {
    // Under READ_IMPLIES_EXEC, the kernel adds VM_EXEC to VMAs with VM_MAYEXEC when PROT_READ is requested.
    return true;
  }
  return X == NeedX;
}

static bool OldVMACouldMatchHostProt(const VMATracking::VMAEntry& Entry, int HostProt, bool ThreadReadImpliesExec, bool AnyReadImpliesExec) {
  const auto OldProt = Entry.Prot;
  const bool OldR = OldProt.Readable || OldProt.Executable;
  const bool OldW = OldProt.Writable;
  const bool OldX = OldProt.Executable;
  if (HostProtMatchesKernel(HostProt, ThreadReadImpliesExec, OldR, OldW, OldX)) {
    return true;
  }
  if (ThreadReadImpliesExec && OldProt.Readable && HostProtMatchesKernel(HostProt, ThreadReadImpliesExec, true, OldW, true)) {
    return true;
  }
  // SMC tracking (MarkGuestExecutableRange / ProtectNewWritableAliases) only write-protects
  // decodable writable VMAs or shared writable VMAs (which may alias a decodable mirror).
  const bool CouldBeSMCProtected = OldProt.Writable && (OldProt.Executable || (AnyReadImpliesExec && OldProt.Readable) || Entry.Flags.Shared);
  if (CouldBeSMCProtected && HostProtMatchesKernel(HostProt, ThreadReadImpliesExec, true, false, false)) {
    return true;
  }
  return false;
}

static uint64_t ContiguousTrackedPrefixEnd(const VMATracking::VMATracking& Tracking, uint64_t Base, uint64_t End) {
  auto It = Tracking.FindVMAEntry(Base);
  if (It == Tracking.VMAs.end()) {
    return Base;
  }
  uint64_t Cur = std::min(It->first + It->second.Length, End);
  while (Cur < End) {
    ++It;
    if (It == Tracking.VMAs.end() || It->first != Cur) {
      break;
    }
    Cur = std::min(It->first + It->second.Length, End);
  }
  return Cur;
}

static uint64_t WalkBackAmbiguousPrefix(const VMATracking::VMATracking& Tracking, uint64_t Base, uint64_t Limit, int HostProt,
                                        bool ThreadReadImpliesExec, bool AnyReadImpliesExec) {
  uint64_t Cur = Limit;
  auto It = Tracking.VMAs.lower_bound(Cur);
  while (Cur > Base && It != Tracking.VMAs.begin()) {
    --It;
    const uint64_t VMABase = It->first;
    const uint64_t VMAEnd = VMABase + It->second.Length;
    if (VMAEnd <= Base) {
      break;
    }
    if (!OldVMACouldMatchHostProt(It->second, HostProt, ThreadReadImpliesExec, AnyReadImpliesExec)) {
      break;
    }
    Cur = std::max(Base, VMABase);
  }
  return Cur;
}

static KernelQueryResult
QueryChangedPrefixWithProcmapIoctl(int MapsFD, uint64_t Start, uint64_t End, int HostProt, bool ThreadReadImpliesExec, bool& Unsupported) {
  Unsupported = false;
  uint64_t Cur = Start;
  while (Cur < End) {
    procmap_query Query {};
    Query.size = sizeof(Query);
    Query.query_flags = 0; // Exact covering VMA only; ENOENT on holes.
    Query.query_addr = Cur;

    int Ret;
    do {
      Ret = ::ioctl(MapsFD, PROCMAP_QUERY, &Query);
    } while (Ret == -1 && errno == EINTR);

    if (Ret == -1) {
      if (errno == ENOENT) {
        return {true, Cur, true};
      }
      if (errno == ENOTTY || errno == EINVAL || errno == ENOSYS || errno == EOPNOTSUPP) {
        Unsupported = true;
      }
      return {false, Start, false};
    }

    const bool R = (Query.vma_flags & PROCMAP_QUERY_VMA_READABLE) != 0;
    const bool W = (Query.vma_flags & PROCMAP_QUERY_VMA_WRITABLE) != 0;
    const bool X = (Query.vma_flags & PROCMAP_QUERY_VMA_EXECUTABLE) != 0;
    if (!HostProtMatchesKernel(HostProt, ThreadReadImpliesExec, R, W, X)) {
      return {true, Cur, false};
    }

    if (Query.vma_end <= Cur) {
      return {false, Start, false};
    }
    Cur = std::min<uint64_t>(Query.vma_end, End);
  }
  return {true, Cur, false};
}

// Calls Entry(Begin, End, Permissions) for each mapping in /proc/self/maps, until it returns false. Returns false if the file can't be read.
template<typename F>
static bool ForEachProcMapsEntry(int MapsFD, F&& Entry) {
  char Buf[4096];
  char LinePrefix[128];
  size_t PrefixLen = 0;
  bool SkippingToNewline = false;

  auto ProcessLine = [&](std::string_view Line) -> bool {
    uint64_t VMAStart = 0;
    uint64_t VMAEnd = 0;
    const char* Ptr = Line.data();
    const char* LineEnd = Line.data() + Line.size();
    auto [DashPtr, EC1] = std::from_chars(Ptr, LineEnd, VMAStart, 16);
    if (EC1 != std::errc {} || DashPtr == Ptr || DashPtr >= LineEnd || *DashPtr != '-') {
      return true;
    }
    auto [SpacePtr, EC2] = std::from_chars(DashPtr + 1, LineEnd, VMAEnd, 16);
    if (EC2 != std::errc {} || SpacePtr == DashPtr + 1 || SpacePtr + 4 > LineEnd || *SpacePtr != ' ') {
      return true;
    }
    return Entry(VMAStart, VMAEnd, SpacePtr + 1);
  };

  for (;;) {
    ssize_t N;
    do {
      N = ::read(MapsFD, Buf, sizeof(Buf));
    } while (N == -1 && errno == EINTR);

    if (N < 0) {
      return false;
    }
    if (N == 0) {
      if (!SkippingToNewline && PrefixLen > 0) {
        if (!ProcessLine(std::string_view(LinePrefix, PrefixLen))) {
          return true;
        }
      }
      break;
    }

    size_t Pos = 0;
    const size_t Count = static_cast<size_t>(N);
    while (Pos < Count) {
      if (SkippingToNewline) {
        const char* NL = static_cast<const char*>(std::memchr(Buf + Pos, '\n', Count - Pos));
        if (!NL) {
          Pos = Count;
          break;
        }
        Pos = static_cast<size_t>(NL - Buf) + 1;
        SkippingToNewline = false;
        PrefixLen = 0;
        continue;
      }

      const char* NL = static_cast<const char*>(std::memchr(Buf + Pos, '\n', Count - Pos));
      const size_t ChunkEnd = NL ? static_cast<size_t>(NL - Buf) : Count;
      const size_t ChunkLen = ChunkEnd - Pos;
      const size_t CopyLen = std::min(ChunkLen, sizeof(LinePrefix) - PrefixLen);
      std::memcpy(LinePrefix + PrefixLen, Buf + Pos, CopyLen);
      PrefixLen += CopyLen;

      if (NL) {
        if (!ProcessLine(std::string_view(LinePrefix, PrefixLen))) {
          return true;
        }
        PrefixLen = 0;
        Pos = ChunkEnd + 1;
      } else {
        if (PrefixLen == sizeof(LinePrefix)) {
          if (!ProcessLine(std::string_view(LinePrefix, PrefixLen))) {
            return true;
          }
          PrefixLen = 0;
          SkippingToNewline = true;
        }
        Pos = Count;
      }
    }
  }

  return true;
}

static KernelQueryResult QueryChangedPrefixFromProcMaps(int MapsFD, uint64_t Start, uint64_t End, int HostProt, bool ThreadReadImpliesExec) {
  uint64_t Cur = Start;
  bool Stopped = false;
  bool StoppedAtHole = false;

  const bool Ok = ForEachProcMapsEntry(MapsFD, [&](uint64_t VMAStart, uint64_t VMAEnd, const char* Permissions) {
    if (VMAEnd <= Cur) {
      return true;
    }
    if (VMAStart > Cur) {
      Stopped = StoppedAtHole = true;
      return false;
    }

    const bool R = Permissions[0] == 'r';
    const bool W = Permissions[1] == 'w';
    const bool X = Permissions[2] == 'x';
    if (!HostProtMatchesKernel(HostProt, ThreadReadImpliesExec, R, W, X)) {
      Stopped = true;
      return false;
    }

    Cur = std::min<uint64_t>(VMAEnd, End);
    return Cur < End;
  });

  if (!Ok) {
    return {false, Start, false};
  }
  return {true, Cur, Stopped ? StoppedAtHole : Cur < End};
}

// Linux mprotect applies changes VMA by VMA and stops on the first failing VMA or hole,
// leaving earlier VMAs in [Base, End) already changed. Determine the tracked prefix that
// actually changed after a failed host mprotect.
static uint64_t FindPartialMprotectChangedEnd(const VMATracking::VMATracking& Tracking, uint64_t Base, uint64_t End, uint64_t TrackedEnd,
                                              int HostProt, int Err, bool ThreadReadImpliesExec, bool AnyReadImpliesExec) {
  static std::atomic<bool> ProcmapQueryUnsupported {false};

  KernelQueryResult Res {false, Base, false};
  int MapsFD = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
  if (MapsFD >= 0) {
    if (!ProcmapQueryUnsupported.load(std::memory_order_relaxed)) {
      bool Unsupported = false;
      Res = QueryChangedPrefixWithProcmapIoctl(MapsFD, Base, End, HostProt, ThreadReadImpliesExec, Unsupported);
      if (Unsupported) {
        ProcmapQueryUnsupported.store(true, std::memory_order_relaxed);
        Res = QueryChangedPrefixFromProcMaps(MapsFD, Base, End, HostProt, ThreadReadImpliesExec);
      }
    } else {
      Res = QueryChangedPrefixFromProcMaps(MapsFD, Base, End, HostProt, ThreadReadImpliesExec);
    }
    ::close(MapsFD);
  }

  if (!Res.Ok) {
    // Fallback if /proc/self/maps could not be opened or read (e.g. EMFILE or no /proc):
    // for ENOMEM with a known tracked hole, assume the contiguous tracked prefix changed.
    return (Err == ENOMEM && TrackedEnd < End) ? TrackedEnd : Base;
  }

  const uint64_t ClampedEnd = std::min(Res.ChangedEnd, TrackedEnd);
  // Because mprotect failed, the entire range cannot have succeeded, and a hole only explains ENOMEM.
  // Also, EPERM (e.g. mseal) can reject a VMA whose host permissions already matched HostProt before
  // reaching any later mismatched VMA. Walk back over tracked VMAs whose pre-call host permissions
  // could already have matched HostProt.
  const bool Ambiguous = (Res.ChangedEnd == End && TrackedEnd == End) || (Res.StoppedAtHole && Err != ENOMEM) || Err == EPERM;
  if (Ambiguous) {
    return WalkBackAmbiguousPrefix(Tracking, Base, ClampedEnd, HostProt, ThreadReadImpliesExec, AnyReadImpliesExec);
  }
  return ClampedEnd;
}

std::optional<uint64_t> VMATracking::FindHostMappingBegin(int MapsFD, uint64_t Address, bool UseProcmapQuery) {
  if (MapsFD < 0) {
    return std::nullopt;
  }

  if (UseProcmapQuery) {
    procmap_query Query {};
    Query.size = sizeof(Query);
    Query.query_addr = Address;

    int Ret;
    do {
      Ret = ::ioctl(MapsFD, PROCMAP_QUERY, &Query);
    } while (Ret == -1 && errno == EINTR);
    if (Ret != -1) {
      return Query.vma_start;
    }
    if (errno == ENOENT) {
      return std::nullopt;
    }
  }

  // Linux before 6.11 doesn't have the query.
  if (::lseek(MapsFD, 0, SEEK_SET) != 0) {
    return std::nullopt;
  }
  std::optional<uint64_t> Begin;
  const bool Ok = ForEachProcMapsEntry(MapsFD, [&](uint64_t VMAStart, uint64_t VMAEnd, const char*) {
    if (VMAEnd <= Address) {
      return true;
    }
    if (VMAStart <= Address) {
      Begin = VMAStart;
    }
    return false;
  });
  return Ok ? Begin : std::nullopt;
}

uint64_t VMATracking::MprotectFromTop(int MapsFD, uint64_t Begin, uint64_t End, int HostProt, bool UseProcmapQuery) {
  // One mprotect for the whole range would start at the bottom. If the kernel then refuses a mapping, everything below it has changed.
  const uint64_t PageSize = FEXCore::Allocator::GetHostPageSize();
  uint64_t Changed = std::max(FindHostMappingBegin(MapsFD, End, UseProcmapQuery).value_or(End), Begin);
  while (Changed > Begin) {
    // Without an answer go on with one page. That is slower, but it also stops exactly where the kernel refuses.
    const uint64_t Lower = std::max(FindHostMappingBegin(MapsFD, Changed - 1, UseProcmapQuery).value_or(Changed - PageSize), Begin);
    if (::mprotect(reinterpret_cast<void*>(Lower), Changed - Lower, HostProt) != 0) {
      break;
    }
    Changed = Lower;
  }
  return Changed;
}

uint64_t SyscallHandler::ExtendMainStackMprotect(uint64_t Base, int HostProt) {
  const uint64_t StackBegin = FindMainStackMappingBegin(Base);
  if (StackBegin >= Base) {
    return Base;
  }

  // The kernel has changed everything from the begin of its mapping. The stack can have more than one, because the kernel doesn't merge
  // what GrowMainStack adds in a forked process. If one of them fails, for example because the guest has sealed it, nothing in it or below
  // it has changed, and everything above it has.
  const int MapsFD = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
  const uint64_t Begin = VMATracking::MprotectFromTop(MapsFD, StackBegin, Base, HostProt & ~PROT_GROWSDOWN);
  if (MapsFD >= 0) {
    ::close(MapsFD);
  }
  return Begin;
}

uint64_t SyscallHandler::GuestMprotect(FEXCore::Core::InternalThreadState* Thread, void* addr, size_t len, int prot) {
  auto Base = reinterpret_cast<uint64_t>(addr);
  const int HostProt = HostProtection(prot);

  // The decoder reads guest code only from pages QueryGuestExecutableRange allows. A block covering any other page depends on
  // that page only being unable to run: an entry there raises SIGSEGV, and an instruction stops before it. So invalidation
  // changes nothing unless a page in the range could be decoded before or after this mprotect. Cached code is loaded per
  // file section, without that check.
  const bool ReadImpliesExec = ReadImpliesExecPersona;
  const auto Decodable = [ReadImpliesExec](VMATracking::VMAProt Prot) {
    return Prot.Executable || (ReadImpliesExec && Prot.Readable);
  };
  bool Invalidate = EnableCodeCaching || Decodable(VMATracking::VMAProt::fromProt(prot));

  int Err = 0;
  uint64_t ChangedLen = 0;

  {
    auto lk = FEXCore::GuardSignalDeferringSection(VMATracking.Mutex, Thread);
    const int Result = ::mprotect(addr, len, HostProt);
    if (Result == -1) {
      Err = errno;
    } else if ((prot & PROT_GROWSDOWN) && len != 0) {
      const uint64_t Begin = ExtendMainStackMprotect(Base, HostProt);
      len += Base - Begin;
      Base = Begin;
      addr = reinterpret_cast<void*>(Begin);
    }

    const size_t SMCPageSize = GetSMCPageSize();
    const uint64_t AlignedLen = FEXCore::Utils::AlignUpSMCPageSize(len, SMCPageSize);
    if (Err == 0) {
      ChangedLen = AlignedLen;
    } else if (len != 0 && FEXCore::Utils::IsSMCPageAligned(Base, SMCPageSize) && AlignedLen != 0 && Base + AlignedLen > Base &&
               Err != EINTR && (prot & (PROT_GROWSDOWN | PROT_GROWSUP)) != (PROT_GROWSDOWN | PROT_GROWSUP) &&
               !(Err == EINVAL && (prot & ~(PROT_READ | PROT_WRITE | PROT_EXEC)))) {
      const uint64_t End = Base + AlignedLen;
      const uint64_t TrackedEnd = ContiguousTrackedPrefixEnd(VMATracking, Base, End);
      if (TrackedEnd > Base) {
        const bool ThreadReadImpliesExec =
          Thread && (FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->persona & READ_IMPLIES_EXEC);
        const uint64_t ChangedEnd =
          FindPartialMprotectChangedEnd(VMATracking, Base, End, TrackedEnd, HostProt, Err, ThreadReadImpliesExec, ReadImpliesExec);
        ChangedLen = ChangedEnd - Base;
      }
    }

    if (ChangedLen == 0) {
      return Err ? -Err : 0;
    }

    for (auto It = VMATracking.VMAs.lower_bound(Base + ChangedLen); !Invalidate && It != VMATracking.VMAs.begin();) {
      --It;
      if (It->first + It->second.Length <= Base) {
        break;
      }
      Invalidate = Decodable(It->second.Prot);
    }

    if (!Invalidate) {
      const auto PageRange = FEXCore::Utils::ComputeSMCHostPageRange(Base, ChangedLen, SMCPageSize);
      if (!PageRange.Empty()) {
        std::shared_lock InlineLock(InlineSMCMutex);
        Invalidate = IsReadOnlyRangeUsedLocked(PageRange.Base, PageRange.End);
      }
    }

    TrackMprotect(Thread, addr, ChangedLen, prot);
    if (prot & PROT_WRITE) {
      ProtectNewWritableAliases(Thread, Base, ChangedLen);
    }
  }

  if (Invalidate) {
    InvalidateCodeRangeIfNecessary(Thread, Base, ChangedLen, false);
  }

  // Prepare for delayed code cache load after ld/Wine is done applying relocations.
  // Hooking into mprotect is a reliable heuristic that matches behavior of ld (for ELF) and Wine (for PE).
  // False-positives are avoided by setting RequiresDelayedCacheLoad in TrackMmap only for
  // binaries that we know will go through this path.
  fextl::vector<FEXCore::ExecutableFileSectionInfo> CachedSections;
  if (EnableCodeCaching && (prot & PROT_EXEC) && (prot & PROT_WRITE) == 0) {
    auto lk = FEXCore::GuardSignalDeferringSection(VMATracking.Mutex, Thread);

    auto VMAEntry = VMATracking.FindVMAEntry(Base);
    auto Resource = VMAEntry != VMATracking.VMAs.end() ? VMAEntry->second.Resource : nullptr;
    if (Resource && Resource->MappedFile && Resource->RequiresDelayedCacheLoad) {
      Resource->RequiresDelayedCacheLoad = false;
      LogMan::Msg::IFmt("Triggering delayed cache load for {} after mprotect of {:#x}-{:#x}", Resource->MappedFile->Filename,
                        VMAEntry->first, VMAEntry->first + VMAEntry->second.Length);

      Resource->ForEachVMA([&](VMATracking::VMAEntry* VMA) {
        CachedSections.push_back(BuildSectionInfo(*Resource, VMA->Base, VMA->Length));
      });
    }
  }

  // Trigger delayed cache load. This must be done separately since
  // EnableLoadedSection will call interfaces that acquire the VMATracking mutex.
  for (auto& CachedSection : CachedSections) {
    auto Cache = static_cast<const VMATracking::ExecutableFileState&>(CachedSection.FileInfo).MappedCache.get();
    if (Cache) {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(CTX->GetCodeInvalidationMutex(), Thread);
      Thread->CTX->GetCodeCache().EnableLoadedSection(Thread, *Cache, CachedSection);
    }
  }

  return Err ? -Err : 0;
}

uint64_t SyscallHandler::GuestShmat(bool Is64Bit, FEXCore::Core::InternalThreadState* Thread, int shmid, const void* shmaddr, int shmflg) {
  uint64_t Result;
  uint64_t Length;
  bool PendingResourceDeletion;

  {
    auto lk = FEXCore::GuardSignalDeferringSection(VMATracking.Mutex, Thread);
    if (Is64Bit) {
      Result = reinterpret_cast<uint64_t>(::shmat(shmid, shmaddr, shmflg));
      if (Result == -1) {
        return -errno;
      }
    } else {
      uint32_t Addr;
      Result = Get32BitAllocator()->Shmat(shmid, shmaddr, shmflg, &Addr);
      if (FEX::HLE::HasSyscallError(Result)) {
        return Result;
      }
      Result = Addr;
    }

    shmid_ds stat;

    auto res = shmctl(shmid, IPC_STAT, &stat);
    LOGMAN_THROW_A_FMT(res != -1, "shmctl IPC_STAT failed");

    Length = FEXCore::Utils::AlignUpSMCPageSize(stat.shm_segsz, GetSMCPageSize());
    TrackShmat(Thread, shmid, Result, shmflg, Length);
    ProtectNewWritableAliases(Thread, Result, Length);
    PendingResourceDeletion = VMATracking.HasPendingResourceDeletions();
  }

  InvalidateCodeRangeIfNecessary(Thread, Result, Length, PendingResourceDeletion);
  return Result;
}

uint64_t SyscallHandler::GuestShmdt(bool Is64Bit, FEXCore::Core::InternalThreadState* Thread, const void* shmaddr) {
  uint64_t Result;
  uint64_t Length;
  bool PendingResourceDeletion;
  {
    auto lk = FEXCore::GuardSignalDeferringSection(VMATracking.Mutex, Thread);
    if (Is64Bit) {
      Result = ::shmdt(shmaddr);
      if (Result == -1) {
        return -errno;
      }
    } else {
      Result = Get32BitAllocator()->Shmdt(shmaddr);
      if (FEX::HLE::HasSyscallError(Result)) {
        return Result;
      }
    }

    Length = TrackShmdt(Thread, reinterpret_cast<uintptr_t>(shmaddr));
    PendingResourceDeletion = VMATracking.HasPendingResourceDeletions();
  }

  InvalidateCodeRangeIfNecessary(Thread, reinterpret_cast<uintptr_t>(shmaddr), Length, PendingResourceDeletion);
  return Result;
}

/**
 * Computes a unique identifier for the referenced binary file to be used for
 * generating the code map.
 * This identifier is independent of FEX build/runtime configuration and
 * stable across FEX updates.
 */
static uint64_t ComputeCodeMapId(std::string_view Filename, std::optional<fextl::vector<uint8_t>*> BuildID = std::nullopt) {
  // Use a combination of filename and buildid if it exists.
  // Not all executables have buildid so this isn't an all encompassing solution.
  // `Crypt of the Necrodancer` as an example doesn't have a BuildID on Linux.

  uint64_t Hash = ~0ULL;
  if (!Filename.empty()) {
    Hash = XXH3_64bits(Filename.data(), Filename.size());
  }

  if (BuildID) {
    auto Data = (*BuildID)->data();
    auto Size = (*BuildID)->size();
    if (Size == 8) {
      auto ID64Bit = reinterpret_cast<uint64_t*>(Data);
      Hash ^= *ID64Bit;
    } else {
      Hash ^= XXH3_64bits(Data, Size);
    }
  }
  return Hash;
}

// MMan Tracking
std::optional<SyscallHandler::LateApplyExtendedVolatileMetadata>
SyscallHandler::TrackMmap(FEXCore::Core::InternalThreadState* Thread, uint64_t addr, size_t length, int prot, int flags, int fd,
                          off_t offset, std::optional<FEXCore::ExecutableFileSectionInfo>& CachedSection) {
  const size_t Size = FEXCore::Utils::AlignUpSMCPageSize(length, GetSMCPageSize());
  const auto ProtMapping = VMATracking::VMAProt::fromProt(prot);

  VMATracking::MappedResource* Resource = nullptr;

  std::optional<SyscallHandler::LateApplyExtendedVolatileMetadata> VolatileMetadata = std::nullopt;

  if (!(flags & MAP_ANONYMOUS)) {
    struct stat64 buf;
    fstat64(fd, &buf);

    const VMATracking::MRID mrid {buf.st_dev, buf.st_ino};

    char Tmp[PATH_MAX];
    auto PathLength = FEX::get_fdpath(fd, Tmp);

    auto [ResourceIt, ResourceEnd] = VMATracking.FindResources(mrid);
    bool Inserted = false;
    const bool MappedELFHeaderAgain = ResourceIt != ResourceEnd && offset == 0 && !ResourceIt->second.ProgramHeaders.empty();
    if (ResourceIt == ResourceEnd || MappedELFHeaderAgain) {
      // Create a new MappedResource for previously unseen file and for re-mappings of an ELF header
      ResourceIt = VMATracking.InsertMappedResource(mrid, VMATracking::MappedResource {nullptr, nullptr, 0, {}, {}});
      ResourceIt->second.Iterator = ResourceIt;
      Inserted = true;
    }
    Resource = &ResourceIt->second;

    // Only handle FDs that are backed by regular files that are executable
    if (PathLength != -1 && S_ISREG(buf.st_mode) && (buf.st_mode & S_IXUSR)) {
      // ELF files that are mapped multiple times get a separate MappedResource for each base virtual address
      if ((prot & PROT_READ) && Inserted) {
        Resource->MappedFile = fextl::make_unique<VMATracking::ExecutableFileState>();
        Resource->MappedFile->Filename = fextl::string(Tmp, PathLength);

        // Read ELF headers if applicable and needed for the code cache or the disk cache.
        bool ForCodeCache = EnableCodeCaching;
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
        // Always read what the code cache needs, to test that code.
        ForCodeCache = true;
#endif
        // For performance, skip ELF checks if we're not mapping the file header
        if (offset == 0 && (ForCodeCache || EnableDiskCache)) {
          auto ELFResult = ReadELFHeaders(fd, ForCodeCache);
          Resource->ProgramHeaders = std::move(ELFResult.ProgramHeaders);
          Resource->MappedFile->Relocations = std::move(ELFResult.Relocations);
          Resource->RequiresDelayedCacheLoad = ELFResult.HasCodeRelocations;
          Resource->MappedFile->FileId = ComputeCodeMapId(Resource->MappedFile->Filename, &ELFResult.BuildID);
          Resource->MappedFile->MappedSize =
            FEXCore::Utils::ELFLoader::CalculateDynElfSpan(Resource->ProgramHeaders, FEXCore::Utils::FEX_PAGE_SIZE).value_or(0);

          // GuestRelocationType::Skip indicates to FEXOfflineCompiler that
          // any blocks covered by the relocation may not be cached.
          // At runtime, we can safely drop these relocations.
          for (auto it = Resource->MappedFile->Relocations.begin(); it != Resource->MappedFile->Relocations.end();) {
            if (it->second == FEXCore::GuestRelocationType::Skip) {
              it = Resource->MappedFile->Relocations.erase(it);
            } else {
              ++it;
            }
          }
        } else {
          Resource->MappedFile->FileId = ComputeCodeMapId(Resource->MappedFile->Filename);
        }
      } else if (ResourceIt->second.ProgramHeaders.empty()) {
        // Not an ELF file, so we don't need to distinguish between different base addresses
      } else {
        // Mapped a non-header section of an ELF file.
        // Look up the corresponding MappedResource using the expected base address.

        ResourceIt = std::find_if(ResourceIt, ResourceEnd, [&](const VMATracking::MappedResource::ContainerType::value_type& ResourcePair) {
          auto& Resource = ResourcePair.second;
          auto ExpectedBases = FEXCore::InferMappingBaseAddress(
            Resource.ProgramHeaders, addr, Size, offset,
            (ProtMapping.Executable ? PF_X : 0) | (ProtMapping.Writable ? PF_W : 0) | (ProtMapping.Readable ? PF_R : 0));
          return std::ranges::find(ExpectedBases, Resource.FirstVMA()->Base) != ExpectedBases.end();
        });
        if (ResourceIt == ResourceEnd) {
          // This isn't necessarily a fatal exception. It just means the ELF section isn't a part of the ELF Program headers.
          // Node.js hits this as it maps a section of itself that isn't a part of the program headers.
          LogMan::Msg::IFmt("Warning: Could not find base for file mapping at {:#x} (offset {:#x}): {}", addr, offset,
                            std::string_view(Tmp, PathLength));
        } else {
          Resource = &ResourceIt->second;
        }
      }

      if (Resource->MappedFile) {
        const fextl::string Filename = FHU::Filesystem::GetFilename(Resource->MappedFile->Filename);

        // We now have the filename and the offset in the filename getting mapped.
        // Check for extended volatile metadata.
        auto it = ExtendedMetaData.find(Filename);
        if (it != ExtendedMetaData.end()) {
          SyscallHandler::LateApplyExtendedVolatileMetadata LateMetadata;
          FEX::VolatileMetadata::ApplyFEXExtendedVolatileMetadata(
            it->second, LateMetadata.VolatileInstructions, LateMetadata.VolatileValidRanges, addr, addr + length, offset, offset + length);

          if (!LateMetadata.VolatileInstructions.empty() || !LateMetadata.VolatileValidRanges.Empty()) {
            VolatileMetadata.emplace(std::move(LateMetadata));
          }
        }
      }
    }
  } else if (flags & MAP_SHARED) {
    VMATracking::MRID mrid {VMATracking::SpecialDev::Anon, AnonSharedId++};

    auto [Iter, IterEnd] = VMATracking.FindResources(mrid);
    LOGMAN_THROW_A_FMT(Iter == IterEnd, "VMA tracking error");

    Iter = VMATracking.InsertMappedResource(mrid, VMATracking::MappedResource {nullptr, nullptr, 0, {}, {}});
    Resource = &Iter->second;
    Resource->Iterator = Iter;
  }

  VMATracking.TrackVMARange(CTX, Resource, addr, offset, Size, VMATracking::VMAFlags::fromFlags(flags), VMATracking::VMAProt::fromProt(prot));
  ClearInlineSMCState(addr, Size);

  // Load code cache if present.
  // FEXServer was requested to generate library caches on program launch.
  if (EnableCodeCaching && Resource && Resource->MappedFile && VMATracking::VMAProt::fromProt(prot).Executable) {
    if (!Resource->MappedFile->AttemptedCacheLoad) {
      Resource->MappedFile->MappedCache = LoadCodeCache(*Thread, VMATracking, *Resource->MappedFile, CodeCacheConfigId, Resource->FirstVMA()->Base);
      Resource->MappedFile->AttemptedCacheLoad = true;
    }

    if (!Resource->MappedFile->MappedCache) {
      // No cache present
    } else if (Resource->MappedFile->Filename.ends_with("-guest.so")) {
      // For guest library wrappers, cache loading must be delayed until LoadLib is called.
      // Before that, we can't patch up the SHA256 function identifiers.
      LogMan::Msg::IFmt("Delaying code cache load for {}", Resource->MappedFile->Filename);
    } else if (Thread) {
      if (!Resource->RequiresDelayedCacheLoad) {
        CachedSection.emplace(BuildSectionInfo(*Resource, addr, Size));
      } else {
        LogMan::Msg::IFmt("Delaying code cache load for {} until mprotect {:#x}-{:#x}", Resource->MappedFile->Filename, addr, addr + Size);
      }
    } else {
      // Cache can't be loaded with a thread; skip this for now
      LogMan::Msg::DFmt("Oops, tried caching without a thread: {}", Resource->MappedFile->Filename);
    }
  }

  return VolatileMetadata;
}

void SyscallHandler::AddVirtualPage(FEXCore::Core::InternalThreadState* Thread, uint64_t addr, size_t length, int prot) {
  auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(VMATracking.Mutex, Thread);
  VMATracking.TrackVMARange(CTX, nullptr, addr, 0, length, VMATracking::VMAFlags::fromFlags(MAP_ANONYMOUS | MAP_PRIVATE),
                            VMATracking::VMAProt::fromProt(prot));
  ClearInlineSMCState(addr, length);
}

void SyscallHandler::TrackMunmap(FEXCore::Core::InternalThreadState* Thread, void* addr, size_t length) {
  const uint64_t Size = FEXCore::Utils::AlignUpSMCPageSize(length, GetSMCPageSize());
  VMATracking.DeleteVMARange(CTX, reinterpret_cast<uintptr_t>(addr), Size);
  ClearInlineSMCState(reinterpret_cast<uintptr_t>(addr), Size);
}

void SyscallHandler::TrackMprotect(FEXCore::Core::InternalThreadState* Thread, void* addr, size_t len, int prot) {
  const uint64_t Size = FEXCore::Utils::AlignUpSMCPageSize(len, GetSMCPageSize());
  const auto Prot = VMATracking::VMAProt::fromProt(prot);

  VMATracking.ChangeProtectionFlags(reinterpret_cast<uintptr_t>(addr), Size, Prot);
  {
    // This was undone by the guest's mprotect, also if the memory stays writable and executable.
    std::unique_lock InlineLock(InlineSMCMutex);
    TrappedPages.Remove({reinterpret_cast<uintptr_t>(addr), reinterpret_cast<uintptr_t>(addr) + Size});
  }

  const bool ReadImpliesExec = Thread && (FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->persona & READ_IMPLIES_EXEC);
  const bool EffectiveExec = Prot.Executable || (ReadImpliesExec && Prot.Readable);
  if (!Prot.Writable || !EffectiveExec) {
    ClearInlineSMCState(reinterpret_cast<uintptr_t>(addr), Size);
  }
}

void SyscallHandler::TrackMremap(FEXCore::Core::InternalThreadState* Thread, uint64_t OldAddress, size_t OldSize, size_t NewSize, int flags,
                                 uint64_t NewAddress) {
  const size_t SMCPageSize = GetSMCPageSize();
  OldSize = FEXCore::Utils::AlignUpSMCPageSize(OldSize, SMCPageSize);
  NewSize = FEXCore::Utils::AlignUpSMCPageSize(NewSize, SMCPageSize);

  // The memory keeps the host's protection at its new address, and what is added to it gets the same.
  const bool KeepsProtection = [&] {
    std::shared_lock InlineLock(InlineSMCMutex);
    return TrappedPages.Intersect({OldAddress, OldAddress + std::max(OldSize, SMCPageSize)});
  }();

  const auto OldVMA = VMATracking.FindVMAEntry(OldAddress);
  LOGMAN_THROW_A_FMT(OldVMA != VMATracking.VMAs.end(), "VMA Tracking corruption");

  const auto OldResource = OldVMA->second.Resource;
  const auto OldOffset = OldVMA->second.Offset + OldAddress - OldVMA->first;
  auto OldFlags = OldVMA->second.Flags;
  OldFlags.StackReservation = false;
  const auto OldProt = OldVMA->second.Prot;

  if (OldSize == 0) {
    // Mirror existing mapping
    // must be a shared mapping
    LOGMAN_THROW_A_FMT(OldResource != nullptr, "VMA Tracking error");
    LOGMAN_THROW_A_FMT(OldFlags.Shared, "VMA Tracking error");
    VMATracking.TrackVMARange(CTX, OldResource, NewAddress, OldOffset, NewSize, OldFlags, OldProt);
    ClearInlineSMCState(NewAddress, NewSize);
  } else {

#ifndef MREMAP_DONTUNMAP
// MREMAP_DONTUNMAP is kernel 5.7+ and might not exist
#define MREMAP_DONTUNMAP 4
#endif
    if (!(flags & MREMAP_DONTUNMAP)) {
      VMATracking.DeleteVMARange(CTX, OldAddress, OldSize, OldResource);
    }

    // Make anonymous mapping
    VMATracking.TrackVMARange(CTX, OldResource, NewAddress, OldOffset, NewSize, OldFlags, OldProt);

    if (OldAddress != NewAddress) {
      if (!(flags & MREMAP_DONTUNMAP)) {
        ClearInlineSMCState(OldAddress, OldSize);
      }
      ClearInlineSMCState(NewAddress, NewSize);
    } else if (OldSize > NewSize) {
      ClearInlineSMCState(OldAddress + NewSize, OldSize - NewSize);
    } else if (NewSize > OldSize) {
      ClearInlineSMCState(OldAddress + OldSize, NewSize - OldSize);
    }
  }

  if (KeepsProtection) {
    std::unique_lock InlineLock(InlineSMCMutex);
    AddTrappedPagesLocked(NewAddress, NewAddress + NewSize);
  }
}

void SyscallHandler::TrackShmat(FEXCore::Core::InternalThreadState* Thread, int shmid, uint64_t shmaddr, int shmflg, uint64_t Length) {
  VMATracking::MRID mrid {VMATracking::SpecialDev::SHM, static_cast<uint64_t>(shmid)};

  auto [Iter, IterEnd] = VMATracking.FindResources(mrid);
  if (Iter == IterEnd) {
    Iter = VMATracking.InsertMappedResource(mrid, VMATracking::MappedResource {nullptr, nullptr, Length, {}, {}});
    Iter->second.Iterator = Iter;
  }
  auto Resource = &Iter->second;
  VMATracking.TrackVMARange(CTX, Resource, shmaddr, 0, Length, VMATracking::VMAFlags::fromFlags(MAP_SHARED), VMATracking::VMAProt::fromSHM(shmflg));
  ClearInlineSMCState(shmaddr, Length);
}

uint64_t SyscallHandler::TrackShmdt(FEXCore::Core::InternalThreadState* Thread, uint64_t shmaddr) {
  const uint64_t Length = VMATracking.DeleteSHMRegion(CTX, reinterpret_cast<uintptr_t>(shmaddr));
  if (Length) {
    ClearInlineSMCState(shmaddr, Length);
  }
  return Length;
}

void SyscallHandler::TrackMadvise(FEXCore::Core::InternalThreadState* Thread, uintptr_t Base, uintptr_t Size, int advice) {
  Size = FEXCore::Utils::AlignUpSMCPageSize(Size, GetSMCPageSize());
  {
    auto lk = FEXCore::GuardSignalDeferringSection(VMATracking.Mutex, Thread);
    // TODO
  }
}

} // namespace FEX::HLE
