// SPDX-License-Identifier: MIT

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SpinWaitLock.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/WinInvalidationHelpers.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include "InvalidationTracker.h"
#include <windef.h>
#include <winternl.h>

namespace FEX::Windows {
InvalidationTracker::InvalidationTracker(FEXCore::Context::Context& CTX, const std::unordered_map<DWORD, FEXCore::Core::InternalThreadState*>& Threads)
  : CTX {CTX}
  , Threads {Threads} {
  FEX_CONFIG_OPT(SMCChecks, SMCCHECKS);
  // Full checking validates every block's code before it runs, so it needs no
  // page traps; leaving the pages writable also lets system calls write to them.
  SMCDetectionDisabled = (SMCChecks != FEXCore::Config::CONFIG_SMC_MTRACK);

  MEMORY_BASIC_INFORMATION Info;
  uint64_t Address = 0;

  while (VirtualQuery(reinterpret_cast<LPCVOID>(Address), &Info, sizeof(Info))) {
    uint64_t BaseAddress = reinterpret_cast<uint64_t>(Info.BaseAddress);
    if (Info.State == MEM_COMMIT) {
      HandleMemoryProtectionNotification(BaseAddress, Info.RegionSize, Info.Protect);
    }

    if (Info.RegionSize == 0 || Info.RegionSize > std::numeric_limits<uint64_t>::max() - BaseAddress) {
      break;
    }
    Address = BaseAddress + Info.RegionSize;
  }
}


static uint64_t GetSMCFaultClockTicks() {
#ifdef ARCHITECTURE_arm64
  return FEXCore::Utils::SpinWaitLock::GetCycleCounterRelaxed();
#else
  return 0;
#endif
}

// Keep a 10-second promotion window so large active RWX code pools (thousands of hot pages
// faulting at ~0.5-2 Hz per page) reach PROMOTION_THRESHOLD instead of resetting every second.
static constexpr uint64_t SMC_FAULT_WINDOW_SECONDS = 10;

static uint64_t GetSMCFaultWindowTicks() {
#ifdef ARCHITECTURE_arm64
  const uint64_t Freq = FEXCore::Utils::SpinWaitLock::CycleCounterFrequency;
  return (Freq ? Freq : 1'000'000'000ULL) * SMC_FAULT_WINDOW_SECONDS;
#else
  return 1'000'000'000ULL * SMC_FAULT_WINDOW_SECONDS;
#endif
}

static bool ProtHasExec(ULONG Prot) {
  return (Prot & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) != 0;
}

static bool ProtIsReadable(ULONG Prot) {
  return (Prot & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
                  PAGE_EXECUTE_WRITECOPY)) != 0;
}

static bool ProtIsWritable(ULONG Prot) {
  return (Prot & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) != 0;
}

// Themida keeps data that its protected code writes, and passes to system calls, on the same writable pages as that
// code. System calls fail rather than fault when they write to a trapped page, so code on these pages is validated
// inline instead.
static bool IsInlineSMCCheckSection(const IMAGE_SECTION_HEADER& Section) {
  const std::string_view Name(reinterpret_cast<const char*>(Section.Name),
                              strnlen(reinterpret_cast<const char*>(Section.Name), IMAGE_SIZEOF_SHORT_NAME));
  return Name == ".themida";
}

bool InvalidationTracker::IsExecutableProtLocked(ULONG Prot) const {
  return ProtHasExec(Prot) || (DEPDisabled && ProtIsReadable(Prot));
}

bool InvalidationTracker::IsExecutableProt(ULONG Prot) {
  std::shared_lock Lock(IntervalsLock);
  return IsExecutableProtLocked(Prot);
}

bool InvalidationTracker::IntersectsExecutable(uint64_t Address, uint64_t Size) {
  // Covers at least the range InvalidateAlignedInterval would invalidate.
  const auto Range = FEXCore::WinInvalidation::AlignNullWildcardPageRange(Address, Size);
  if (Range.Offset == Range.End) {
    return false;
  }

  std::shared_lock Lock(IntervalsLock);
  return XIntervals.Intersect(Range) || RefusedIntervals.Intersect(Range);
}

bool InvalidationTracker::InsertIfExecutableLocked(FEXCore::IntervalList<uint64_t>::Interval ProtInterval, ULONG Prot) {
  const bool HasExec = ProtHasExec(Prot);
  const bool EffectiveExec = IsExecutableProtLocked(Prot);
  const bool EffectiveRWX = EffectiveExec && ProtIsWritable(Prot);

  if (!EffectiveExec) {
    return false;
  }

  XIntervals.Insert(ProtInterval);
  if (EffectiveRWX) {
    LogMan::Msg::DFmt("Add SMC interval: {:X} - {:X}", ProtInterval.Offset, ProtInterval.End);
    RWXIntervals.Insert(ProtInterval);
  } else {
    // Preserve InlineSMCIntervals and SMCFaultTracker across RWX <-> RX protection toggles:
    // non-writable ranges ignore InlineSMCIntervals in ClipToInlineSMCIntervals and
    // ProtectRWXIntervalsInternal, while toggling back to RWX avoids re-trapping hot SMC pages.
    // Both are still cleared on free/unmap and DEP re-enable.
    RWXIntervals.Remove(ProtInterval);
  }
  if (DEPDisabled && !HasExec) {
    DEPPromotedIntervals.Insert(ProtInterval);
  } else {
    DEPPromotedIntervals.Remove(ProtInterval);
  }
  return true;
}

void InvalidationTracker::HandleMemoryProtectionNotification(uint64_t Address, uint64_t Size, ULONG Prot) {
  const auto ProtInterval = FEXCore::WinInvalidation::AlignPageRange(Address, Size);
  if (ProtInterval.Offset == ProtInterval.End) {
    return;
  }

  const bool NeedsInvalidate = [&]() {
    std::unique_lock Lock(IntervalsLock);

    // Fast paths avoiding exclusive CodeInvalidationMutex + full-range invalidation:
    // 1. Pure RX -> RX no-ops cannot have been written to, cannot untrap RWX, and cannot hold NOEXEC stubs.
    // 2. When inline SMC checks are active and ProtInterval is already fully covered by
    //    (RWXIntervals ∩ InlineSMCIntervals) with no RefusedIntervals:
    //    - RWX -> RWX no-ops (matching DEP state) change nothing; every block already runs ValidateCode.
    //    - RWX -> RX transitions only tighten permissions; every block compiled while RWX already runs
    //      ValidateCode, so any pre-transition write is caught inline on execution without a full-page wipe.
    const bool HasExec = ProtHasExec(Prot);
    const bool EffectiveExec = IsExecutableProtLocked(Prot);
    const bool EffectiveRWX = EffectiveExec && ProtIsWritable(Prot);
    if (EffectiveExec) {
      const bool WantDEPPromoted = DEPDisabled && !HasExec;
      const auto DEPMatch = [&]() {
        if (WantDEPPromoted) {
          const auto DEPQuery = DEPPromotedIntervals.Query(ProtInterval.Offset);
          return DEPQuery.Enclosed && DEPQuery.Interval.End >= ProtInterval.End;
        }
        return !DEPPromotedIntervals.Intersect(ProtInterval);
      };

      if (!EffectiveRWX) {
        const auto XQuery = XIntervals.Query(ProtInterval.Offset);
        if (XQuery.Enclosed && XQuery.Interval.End >= ProtInterval.End && !RWXIntervals.Intersect(ProtInterval) && DEPMatch()) {
          return false;
        }
      }

      if (!SMCDetectionDisabled && !RefusedIntervals.Intersect(ProtInterval)) {
        const auto RWXQuery = RWXIntervals.Query(ProtInterval.Offset);
        if (RWXQuery.Enclosed && RWXQuery.Interval.End >= ProtInterval.End) {
          const auto InlineQuery = InlineSMCIntervals.Query(ProtInterval.Offset);
          if (InlineQuery.Enclosed && InlineQuery.Interval.End >= ProtInterval.End) {
            if (EffectiveRWX) {
              if (DEPMatch()) {
                return false;
              }
            } else {
              InsertIfExecutableLocked(ProtInterval, Prot);
              return false;
            }
          }
        }
      }
    }

    if (InsertIfExecutableLocked(ProtInterval, Prot)) {
      RefusedIntervals.Remove(ProtInterval);
      return true;
    } else if (XIntervals.Intersect(ProtInterval)) {
      XIntervals.Remove(ProtInterval);
      RWXIntervals.Remove(ProtInterval);
      if (DEPDisabled) {
        DEPPromotedIntervals.Remove(ProtInterval);
      }
      return true;
    }

    return false;
  }();

  if (NeedsInvalidate) {
    // IntervalsLock cannot be held during invalidation
    InvalidateIntervalInternal(ProtInterval.Offset, ProtInterval.End - ProtInterval.Offset);
  }
}

void InvalidationTracker::HandleProcessExecuteFlagsChange(ULONG Flags) {
  const bool DisableDEP = (Flags & MEM_EXECUTE_OPTION_ENABLE) != 0;

  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  std::unique_lock Lock(IntervalsLock);

  if (DisableDEP == DEPDisabled) {
    return;
  }

  DEPDisabled = DisableDEP;

  // All code is invalidated below.
  RefusedIntervals.Clear();

  if (DisableDEP) {
    DEPPromotedIntervals.Clear();

    MEMORY_BASIC_INFORMATION Info;
    uint64_t Address = 0;

    while (VirtualQuery(reinterpret_cast<LPCVOID>(Address), &Info, sizeof(Info))) {
      uint64_t BaseAddress = reinterpret_cast<uint64_t>(Info.BaseAddress);
      if (Info.State == MEM_COMMIT && ProtIsReadable(Info.Protect) && !ProtHasExec(Info.Protect)) {
        const auto ProtInterval = FEXCore::WinInvalidation::AlignPageRange(BaseAddress, Info.RegionSize);
        if (ProtInterval.Offset != ProtInterval.End) {
          XIntervals.Insert(ProtInterval);
          if (ProtIsWritable(Info.Protect)) {
            RWXIntervals.Insert(ProtInterval);
          }
          DEPPromotedIntervals.Insert(ProtInterval);
        }
      }

      if (Info.RegionSize == 0 || Info.RegionSize > std::numeric_limits<uint64_t>::max() - BaseAddress) {
        break;
      }
      Address = BaseAddress + Info.RegionSize;
    }
  } else {
    for (const auto& Interval : DEPPromotedIntervals) {
      XIntervals.Remove(Interval);
      RWXIntervals.Remove(Interval);
      InlineSMCIntervals.Remove(Interval);
      SMCFaultTracker.ClearRange(Interval.Offset, Interval.End);
    }
    DEPPromotedIntervals.Clear();
  }

  // Invalidate all cached code: previously-compiled blocks may contain NoExec stubs for addresses
  // that are now executable (or reference regions whose executability just changed).
  InvalidateIntervalInternalLocked(0, std::numeric_limits<uint64_t>::max());
}

void InvalidationTracker::HandleImageMap(std::string_view Name, uint64_t Address) {
  auto* Nt = RtlImageNtHeader(reinterpret_cast<HMODULE>(Address));
  if (!Nt) {
    return;
  }
  auto* SectionsBegin = IMAGE_FIRST_SECTION(Nt);
  auto* SectionsEnd = SectionsBegin + Nt->FileHeader.NumberOfSections;
  uint64_t LastExecutableSectionEnd = 0;

  {
    std::unique_lock Lock(IntervalsLock);
    for (auto* Section = SectionsBegin; Section != SectionsEnd; Section++) {
      const bool HasExec = (Section->Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
      const bool HasRead = (Section->Characteristics & IMAGE_SCN_MEM_READ) != 0;
      const bool HasWrite = (Section->Characteristics & IMAGE_SCN_MEM_WRITE) != 0;
      const auto Track = FEXCore::WinInvalidation::ComputePESectionTracking(
        Address, Section->VirtualAddress, Section->Misc.VirtualSize, Section->SizeOfRawData, HasExec, HasRead, HasWrite, DEPDisabled);
      if (!Track.TrackExec) {
        continue;
      }

      XIntervals.Insert(Track.Range);
      if (HasExec) {
        LastExecutableSectionEnd = std::max(LastExecutableSectionEnd, Track.Range.End);
      }
      if (Track.TrackDEPPromoted) {
        DEPPromotedIntervals.Insert(Track.Range);
      }
      if (Track.TrackRWX) {
        LogMan::Msg::DFmt("Add image SMC interval: {:X} - {:X}", Track.Range.Offset, Track.Range.End);
        RWXIntervals.Insert(Track.Range);
        if (IsInlineSMCCheckSection(*Section)) {
          LogMan::Msg::DFmt("Add inline SMC check interval: {:X} - {:X}", Track.Range.Offset, Track.Range.End);
          InlineSMCIntervals.Insert(Track.Range);
        }
      }
    }
    // Clear DEPPromotedIntervals in a second pass so genuinely executable sections
    // win on any 4 KiB page shared with a later non-executable section.
    for (auto* Section = SectionsBegin; Section != SectionsEnd; Section++) {
      const bool HasExec = (Section->Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
      const bool HasRead = (Section->Characteristics & IMAGE_SCN_MEM_READ) != 0;
      const bool HasWrite = (Section->Characteristics & IMAGE_SCN_MEM_WRITE) != 0;
      const auto Track = FEXCore::WinInvalidation::ComputePESectionTracking(
        Address, Section->VirtualAddress, Section->Misc.VirtualSize, Section->SizeOfRawData, HasExec, HasRead, HasWrite, DEPDisabled);
      if (Track.ClearDEPPromoted) {
        DEPPromotedIntervals.Remove(Track.Range);
      }
    }
  }

  FEX_CONFIG_OPT(MonoHacks, MONOHACKS);
  if (MonoHacks && (Name == "mono-2.0-bdwgc.dll" || Name == "mono.dll")) {
    FEX_CONFIG_OPT(MaxInst, MAXINST);
    FEX_CONFIG_OPT(Multiblock, MULTIBLOCK);
    if (Multiblock && MaxInst() >= 500) {
      // Require these settings to ensure we can safely hook all SMC sites in a single block
      CTX.MarkMonoDetected();
      MonoBackpatcherDetectionPending = true;
      MonoBase = Address;
      MonoEnd = LastExecutableSectionEnd;
    } else {
      LogMan::Msg::IFmt("Not applying mono hacks, Multiblock with MaxInst >= 500 required");
    }
  }
}

InvalidationTracker::ContainingSectionInfo InvalidationTracker::QueryContainingSection(uint64_t Address) {
  MEMORY_BASIC_INFORMATION Info;
  if (NtQueryVirtualMemory(NtCurrentProcess(), reinterpret_cast<void*>(Address), MemoryBasicInformation, &Info, sizeof(Info), nullptr) ||
      Info.State == MEM_FREE || !Info.AllocationBase) {
    return {Address, 0, false};
  }

  const auto SectionBase = reinterpret_cast<uint64_t>(Info.AllocationBase);
  const auto QueryRegionBase = reinterpret_cast<uint64_t>(Info.BaseAddress);
  auto SectionSize = QueryRegionBase + Info.RegionSize - SectionBase;
  bool HasExecutableOrImage = Info.Type == MEM_IMAGE || IsExecutableProt(Info.Protect);

  uint64_t PrefixAddr = SectionBase;
  while (PrefixAddr < QueryRegionBase) {
    MEMORY_BASIC_INFORMATION PreInfo;
    if (NtQueryVirtualMemory(NtCurrentProcess(), reinterpret_cast<void*>(PrefixAddr), MemoryBasicInformation, &PreInfo, sizeof(PreInfo), nullptr) ||
        reinterpret_cast<uint64_t>(PreInfo.AllocationBase) != SectionBase || PreInfo.RegionSize == 0) {
      break;
    }
    HasExecutableOrImage |= (PreInfo.Type == MEM_IMAGE || IsExecutableProt(PreInfo.Protect));
    PrefixAddr += PreInfo.RegionSize;
  }

  while (!NtQueryVirtualMemory(NtCurrentProcess(), reinterpret_cast<void*>(SectionBase + SectionSize), MemoryBasicInformation, &Info,
                               sizeof(Info), nullptr) &&
         reinterpret_cast<uint64_t>(Info.AllocationBase) == SectionBase && Info.RegionSize != 0) {
    HasExecutableOrImage |= (Info.Type == MEM_IMAGE || IsExecutableProt(Info.Protect));
    SectionSize += Info.RegionSize;
  }

  return {SectionBase, SectionSize, HasExecutableOrImage};
}

InvalidationTracker::InvalidateContainingSectionResult InvalidationTracker::InvalidateContainingSection(uint64_t Address, bool Free) {
  MEMORY_BASIC_INFORMATION Info;
  if (NtQueryVirtualMemory(NtCurrentProcess(), reinterpret_cast<void*>(Address), MemoryBasicInformation, &Info, sizeof(Info), nullptr) ||
      Info.State == MEM_FREE || !Info.AllocationBase) {
    return {Address, 0};
  }

  const auto SectionBase = reinterpret_cast<uint64_t>(Info.AllocationBase);
  auto SectionSize = reinterpret_cast<uint64_t>(Info.BaseAddress) + Info.RegionSize - SectionBase;

  while (!NtQueryVirtualMemory(NtCurrentProcess(), reinterpret_cast<void*>(SectionBase + SectionSize), MemoryBasicInformation, &Info,
                               sizeof(Info), nullptr) &&
         reinterpret_cast<uint64_t>(Info.AllocationBase) == SectionBase && Info.RegionSize != 0) {
    SectionSize += Info.RegionSize;
  }

  // Drop the intervals before invalidating and under the same lock, so a racing compile can't cache code from the range
  // once it has been invalidated. Until EndSectionUnmap, QueryExecutableRange must not learn the view again either.
  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  if (Free) {
    std::unique_lock Lock(IntervalsLock);
    XIntervals.Remove({SectionBase, SectionBase + SectionSize});
    RWXIntervals.Remove({SectionBase, SectionBase + SectionSize});
    InlineSMCIntervals.Remove({SectionBase, SectionBase + SectionSize});
    SMCFaultTracker.ClearRange(SectionBase, SectionBase + SectionSize);
    DEPPromotedIntervals.Remove({SectionBase, SectionBase + SectionSize});
    RefusedIntervals.Remove({SectionBase, SectionBase + SectionSize});
    UnmappingSection = {SectionBase, SectionBase + SectionSize};
  }
  InvalidateIntervalInternalLocked(SectionBase, SectionSize);

  return {SectionBase, SectionSize};
}

void InvalidationTracker::EndSectionUnmap() {
  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  FEXCore::IntervalList<uint64_t>::Interval Section;
  {
    std::unique_lock Lock(IntervalsLock);
    Section = std::exchange(UnmappingSection, {});
  }
  // Drop the NoExec blocks compiled while the view was refused: they are wrong for whatever is mapped here next,
  // and for the view itself if the unmap failed.
  if (Section.End != Section.Offset) {
    InvalidateIntervalInternalLocked(Section.Offset, Section.End - Section.Offset);
  }
}

void InvalidationTracker::InvalidateAlignedInterval(uint64_t Address, uint64_t Size, bool Free) {
  // Match the Windows behaviour when passed a NULL base address.
  const auto Range = FEXCore::WinInvalidation::AlignNullWildcardPageRange(Address, Size);
  if (Range.Offset == Range.End) {
    return;
  }

  // Drop the intervals before invalidating and under the same lock, so a racing compile can't cache code from the range.
  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  if (Free) {
    std::unique_lock Lock(IntervalsLock);
    XIntervals.Remove(Range);
    RWXIntervals.Remove(Range);
    InlineSMCIntervals.Remove(Range);
    SMCFaultTracker.ClearRange(Range.Offset, Range.End);
    DEPPromotedIntervals.Remove(Range);
    RefusedIntervals.Remove(Range);
  }
  InvalidateIntervalInternalLocked(Range.Offset, Range.End - Range.Offset);
}

void InvalidationTracker::InvalidateDataWriteInterval(uint64_t Address, uint64_t Size) {
  const auto Range = FEXCore::WinInvalidation::AlignNullWildcardPageRange(Address, Size);
  if (Range.Offset == Range.End) {
    return;
  }

  if (Address == 0) {
    InvalidateAlignedInterval(Address, Size, false);
    return;
  }

  // Fast path: if the entire flushed/written range is already in (RWXIntervals ∩ InlineSMCIntervals)
  // with inline SMC active and no refused pages, every compiled block on these pages already runs
  // ValidateCode on entry. Skip CodeInvalidationMutex, full-page wipes, and 149-thread CallRetStack flushes.
  {
    std::shared_lock ILock(IntervalsLock);
    if (!SMCDetectionDisabled && !RefusedIntervals.Intersect(Range)) {
      const auto RWXQuery = RWXIntervals.Query(Range.Offset);
      if (RWXQuery.Enclosed && RWXQuery.Interval.End >= Range.End) {
        const auto InlineQuery = InlineSMCIntervals.Query(Range.Offset);
        if (InlineQuery.Enclosed && InlineQuery.Interval.End >= Range.End) {
          return;
        }
      }
    }
  }

  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());

  fextl::vector<FEXCore::IntervalList<uint64_t>::Interval> NonInlineSubranges;
  bool SkipInline = false;
  {
    std::shared_lock ILock(IntervalsLock);
    SkipInline = !SMCDetectionDisabled && !RefusedIntervals.Intersect(Range);
    for (uint64_t Cur = Range.Offset; Cur < Range.End;) {
      const auto Sub =
        FEXCore::WinInvalidation::NextNonInlineInvalidationSubrange(Cur, Range.End, SkipInline, RWXIntervals, InlineSMCIntervals);
      if (Sub.End <= Sub.Start) {
        break;
      }
      if (!Sub.Skip) {
        NonInlineSubranges.emplace_back(Sub.Start, Sub.End);
      }
      Cur = Sub.End;
    }
  }

  if (NonInlineSubranges.empty()) {
    return;
  }

  static constexpr uint64_t MAX_PROMOTE_FLUSH_BYTES = 16 * FEXCore::Utils::FEX_PAGE_SIZE;
  fextl::vector<FEXCore::IntervalList<uint64_t>::Interval> InvalidatedSubranges;
  for (const auto& Sub : NonInlineSubranges) {
    if (InvalidateIntervalInternalLocked(Sub.Offset, Sub.End - Sub.Offset) && (Sub.End - Sub.Offset) <= MAX_PROMOTE_FLUSH_BYTES) {
      InvalidatedSubranges.push_back(Sub);
    }
  }

  // Promote frequently-flushed small RWX ranges to InlineSMCIntervals so subsequent
  // FlushInstructionCache / NotifyMemoryDirty calls hit the lockless fast path above.
  if (!InvalidatedSubranges.empty()) {
    std::unique_lock ILock(IntervalsLock);
    if (!SMCDetectionDisabled) {
      const uint64_t NowTicks = GetSMCFaultClockTicks();
      const uint64_t WindowTicks = GetSMCFaultWindowTicks();
      for (const auto& Sub : InvalidatedSubranges) {
        for (uint64_t PageBase = Sub.Offset; PageBase < Sub.End; PageBase += FEXCore::Utils::FEX_PAGE_SIZE) {
          if (RWXIntervals.Query(PageBase).Enclosed && !InlineSMCIntervals.Query(PageBase).Enclosed &&
              SMCFaultTracker.RecordFault(PageBase, NowTicks, WindowTicks)) {
            InlineSMCIntervals.Insert({PageBase, PageBase + FEXCore::Utils::FEX_PAGE_SIZE});
            const ULONG UntrapProt = GetUntrapProt(PageBase);
            ULONG TmpProt;
            void* TmpAddress = reinterpret_cast<void*>(PageBase);
            SIZE_T TmpSize = FEXCore::Utils::FEX_PAGE_SIZE;
            NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, UntrapProt, &TmpProt);
          }
        }
      }
    }
  }
}

void InvalidationTracker::InvalidateBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                          uint64_t HostBlockBegin) {
  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  const bool Invalidated = CTX.InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
  if (!Invalidated) {
    DroppedEntries.push_back(EntryRIP);
    DroppedPages.push_back(EntryRIP >> 12);
    if (FailingRIP != EntryRIP) {
      DroppedEntries.push_back(FailingRIP);
      if ((FailingRIP >> 12) != (EntryRIP >> 12)) {
        DroppedPages.push_back(FailingRIP >> 12);
      }
    }
    if (CallingThread) {
      CTX.InvalidateThreadCachedBlock(CallingThread, DroppedEntries, DroppedPages, true);
    }
    return;
  }
  for (auto Thread : Threads) {
    CTX.InvalidateThreadCachedBlock(Thread.second, DroppedEntries, DroppedPages, Thread.second == CallingThread);
  }
}

void InvalidationTracker::ReprotectRWXIntervals(uint64_t Address, uint64_t Size) {
  // The decoder protects a page before it reads it, so before it asks whether the page is executable. If this is the first code of a
  // view, its writable pages have to be learnt now. They would stay unprotected otherwise, and writes to this code go unnoticed.
  const bool Known = [&]() {
    std::shared_lock Lock(IntervalsLock);
    return XIntervals.Query(Address).Enclosed;
  }();
  if (!Known) {
    std::unique_lock Lock(IntervalsLock);
    LearnExecutableViewLocked(Address);
  }
  ProtectRWXIntervalsInternal(Address, Size, false);
}

bool InvalidationTracker::HandleRWXAccessViolation(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPc, uint64_t FaultAddress) {
  {
    std::shared_lock Lock(IntervalsLock);
    if (!RWXIntervals.Query(FaultAddress).Enclosed) {
      return false;
    }
  }

  {
    const uint64_t FaultBase = FaultAddress & FEXCore::Utils::FEX_PAGE_MASK;
    std::scoped_lock Lock(CTX.GetCodeInvalidationMutex());

    bool AlreadyInlineSMC = false;
    {
      std::shared_lock ILock(IntervalsLock);
      if (!RWXIntervals.Query(FaultAddress).Enclosed) {
        return false;
      }
      AlreadyInlineSMC = !SMCDetectionDisabled && InlineSMCIntervals.Query(FaultBase).Enclosed;
    }

    // If another thread already promoted and untrapped FaultBase while our fault was in flight,
    // every compiled block on FaultBase already runs inline ValidateCode: skip wiping them.
    const bool Invalidated = AlreadyInlineSMC ? false : InvalidateIntervalInternalLocked(FaultBase, FEXCore::Utils::FEX_PAGE_SIZE);

    {
      std::unique_lock ILock(IntervalsLock);
      if (!RWXIntervals.Query(FaultAddress).Enclosed) {
        return false;
      }

      if (Invalidated && !SMCDetectionDisabled && !InlineSMCIntervals.Query(FaultBase).Enclosed) {
        const uint64_t NowTicks = GetSMCFaultClockTicks();
        const uint64_t WindowTicks = GetSMCFaultWindowTicks();
        if (SMCFaultTracker.RecordFault(FaultBase, NowTicks, WindowTicks)) {
          InlineSMCIntervals.Insert({FaultBase, FaultBase + FEXCore::Utils::FEX_PAGE_SIZE});
        }
      }

      // Invalidate, then unprotect the faulting page with both CodeInvalidationMutex and IntervalsLock
      // held so concurrent VirtualProtect/VirtualFree or DEP changes cannot race with NtProtectVirtualMemory.
      const ULONG UntrapProt = GetUntrapProt(FaultAddress);
      ULONG TmpProt;
      void* TmpAddress = reinterpret_cast<void*>(FaultAddress);
      SIZE_T TmpSize = 1;
      NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, UntrapProt, &TmpProt);
    }
  }

  DetectMonoBackpatcherBlock(Thread, HostPc);
  return true;
}

bool InvalidationTracker::BeginUntrackedWriteLocked(uint64_t Address, uint64_t Size) {
  return ProtectRWXIntervalsInternal(Address, Size, true);
}

FEXCore::HLE::ExecutableRangeInfo InvalidationTracker::QueryExecutableRange(uint64_t Address) {
  {
    std::shared_lock Lock(IntervalsLock);
    if (XIntervals.Query(Address).Enclosed) {
      return QueryExecutableRangeLocked(Address);
    }
  }

  std::unique_lock Lock(IntervalsLock);
  if (LearnExecutableViewLocked(Address)) {
    return QueryExecutableRangeLocked(Address);
  }
  // The decoder caches a NoExec block for a refused address. Mapping a view raises no notification to drop it,
  // so it must be dropped when the memory is freed or unmapped, even on the fast paths for non-executable memory.
  // If nothing was mapped here, HandleStaleExecuteFault drops it once something is.
  // EndSectionUnmap drops those of a view that is being unmapped.
  if (Address < UnmappingSection.Offset || Address >= UnmappingSection.End) {
    const auto Page = Address & FEXCore::Utils::FEX_PAGE_MASK;
    RefusedIntervals.Insert({Page, Page + FEXCore::Utils::FEX_PAGE_SIZE});
  }
  return {};
}

bool InvalidationTracker::HandleStaleExecuteFault(FEXCore::Core::CpuStateFrame* Frame) {
  auto& Fault = Frame->SynchronousFaultData;
  if (!Fault.FaultToTopAndGeneratedException || Fault.Signal != FEXCore::Core::FAULT_SIGSEGV || Fault.TrapNo != FEXCore::X86State::X86_TRAPNO_PF) {
    return false;
  }

  // The first byte that the decoder was refused, and so in the page that QueryExecutableRange remembered.
  const auto Page = (Fault.FaultAddress ? Fault.FaultAddress : Frame->State.rip) & FEXCore::Utils::FEX_PAGE_MASK;
  {
    // Most of these faults are right, so find that out without stopping the threads that compile.
    std::unique_lock Lock(IntervalsLock);
    if (!RefusedIntervals.Query(Page).Enclosed || !LearnExecutableViewLocked(Page)) {
      return false;
    }
  }

  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  {
    // This also makes sure that a block which faults for another reason isn't tried forever.
    std::unique_lock Lock(IntervalsLock);
    RefusedIntervals.Remove({Page, Page + FEXCore::Utils::FEX_PAGE_SIZE});
  }
  InvalidateIntervalInternalLocked(Page, FEXCore::Utils::FEX_PAGE_SIZE);
  Fault.FaultToTopAndGeneratedException = false;
  return true;
}

bool InvalidationTracker::LearnExecutableViewLocked(uint64_t Address) {
  if (XIntervals.Query(Address).Enclosed) {
    return true;
  }
  // Mapping a view of a non-image section raises no protection notification, so an executable view (for example
  // code written through a second, writable view of the same section) is learnt from its page protection here.
  // So is an image that the program maps itself: Wine only announces those that the loader maps.
  // Query under the lock: a protection change notifies under it after changing the pages, so it can't be lost in between.
  // A view that is being unmapped is still visible here, so it is refused until EndSectionUnmap.
  // A guard page is refused so the decoder never trips the guard itself; the guest's fetch faults instead.
  // Writes through another, non-executable view of the section are not seen by SMC detection.
  if (Address >= UnmappingSection.Offset && Address < UnmappingSection.End) {
    return false;
  }
  MEMORY_BASIC_INFORMATION Info;
  if (!VirtualQuery(reinterpret_cast<LPCVOID>(Address), &Info, sizeof(Info)) || Info.State != MEM_COMMIT ||
      (Info.Type != MEM_MAPPED && Info.Type != MEM_IMAGE) || (Info.Protect & PAGE_GUARD)) {
    return false;
  }

  const auto Base = reinterpret_cast<uint64_t>(Info.BaseAddress);
  const auto MappedInterval = FEXCore::WinInvalidation::AlignPageRange(Base, Info.RegionSize);
  return MappedInterval.Offset != MappedInterval.End && InsertIfExecutableLocked(MappedInterval, Info.Protect);
}

FEXCore::HLE::ExecutableRangeInfo InvalidationTracker::QueryExecutableRangeLocked(uint64_t Address) {
  const auto XResult = XIntervals.Query(Address);
  if (!XResult.Enclosed) {
    return {};
  }
  const auto RWXResult = RWXIntervals.Query(Address);
  if (RWXResult.Enclosed) {
    return ClipToInlineSMCIntervals(Address, {RWXResult.Interval.Offset, RWXResult.Interval.End - RWXResult.Interval.Offset, true});
  } else if (RWXResult.Size && RWXResult.Size < XResult.Size) {
    return ClipToInlineSMCIntervals(Address, {XResult.Interval.Offset, RWXResult.Interval.Offset - XResult.Interval.Offset, false});
  }
  return ClipToInlineSMCIntervals(Address, {XResult.Interval.Offset, XResult.Interval.End - XResult.Interval.Offset, false});
}

FEXCore::HLE::ExecutableRangeInfo InvalidationTracker::ClipToInlineSMCIntervals(uint64_t Address, FEXCore::HLE::ExecutableRangeInfo Range) const {
  const auto End = Range.Base + Range.Size;
  if (!Range.Writable || SMCDetectionDisabled || !InlineSMCIntervals.Intersect({Range.Base, End})) {
    return Range;
  }

  // The decoder applies the result to the whole range, so it must either need inline checks throughout or nowhere.
  const auto InlineResult = InlineSMCIntervals.Query(Address);
  if (InlineResult.Enclosed) {
    const auto ClippedBase = std::max(Range.Base, InlineResult.Interval.Offset);
    const auto ClippedEnd = std::min(End, InlineResult.Interval.End);
    return {ClippedBase, ClippedEnd - ClippedBase, true, true};
  }

  // Do not extend below any preceding inline interval (start at Address) or past the next inline interval.
  const auto ClippedEnd = InlineResult.Size ? std::min(End, Address + InlineResult.Size) : End;
  return {Address, ClippedEnd - Address, true};
}

void InvalidationTracker::DetectMonoBackpatcherBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPc) {
  if (!MonoBackpatcherDetectionPending) {
    return;
  }

  if (!CTX.IsAddressInCodeBuffer(Thread, HostPc)) {
    return;
  }

  uint64_t RIP = CTX.RestoreRIPFromHostPC(Thread, HostPc);
  if (!RIP || RIP < MonoBase || RIP >= MonoEnd) {
    return;
  }

  static constexpr uint8_t XChgOp = 0x87;
  if (*reinterpret_cast<uint8_t*>(RIP) != XChgOp && *reinterpret_cast<uint8_t*>(RIP + 1) != XChgOp) {
    return;
  }

  uint64_t BlockEntry = CTX.GetGuestBlockEntry(Thread, HostPc);
  LogMan::Msg::DFmt("Detected mono backpatcher at: {:X}", BlockEntry);
  DisableSMCDetection();
  {
    std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
    CTX.MarkMonoBackpatcherBlock(BlockEntry);
  }
  InvalidateAlignedInterval(BlockEntry, FEXCore::Utils::FEX_PAGE_SIZE, false);
}

void InvalidationTracker::DisableSMCDetection() {
  std::unique_lock Lock(IntervalsLock);
  SMCDetectionDisabled = true;
  uint64_t Address = 0;

  // Reprotect all RWX intervals as writable, splitting at DEPPromotedIntervals boundaries.
  while (true) {
    const auto Query = RWXIntervals.Query(Address);
    if (Query.Enclosed) {
      const auto IntervalEnd = FEXCore::WinInvalidation::SaturatingRangeEnd(Address, Query.Size);
      for (auto ProtAddress = Address; ProtAddress < IntervalEnd;) {
        const auto Sub = FEXCore::WinInvalidation::NextRWXProtectSubrange(ProtAddress, IntervalEnd, false, DEPDisabled,
                                                                           InlineSMCIntervals, DEPPromotedIntervals);
        if (Sub.End <= Sub.Start) {
          break;
        }
        void* TmpAddress = reinterpret_cast<void*>(Sub.Start);
        SIZE_T TmpSize = static_cast<SIZE_T>(Sub.End - Sub.Start);
        ULONG TmpProt;
        NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize,
                               Sub.IsDEPPromoted ? PAGE_READWRITE : PAGE_EXECUTE_READWRITE, &TmpProt);
        ProtAddress = Sub.End;
      }
    }
    if (!Query.Size || Query.Size > std::numeric_limits<uint64_t>::max() - Address) {
      break;
    }
    Address += Query.Size;
  }
}

ULONG InvalidationTracker::GetTrapProt(uint64_t Address) const {
  if (DEPDisabled && DEPPromotedIntervals.Query(Address).Enclosed) {
    return PAGE_READONLY;
  }
  return PAGE_EXECUTE_READ;
}

ULONG InvalidationTracker::GetUntrapProt(uint64_t Address) const {
  if (DEPDisabled && DEPPromotedIntervals.Query(Address).Enclosed) {
    return PAGE_READWRITE;
  }
  return PAGE_EXECUTE_READWRITE;
}

void InvalidationTracker::InvalidateIntervalInternal(uint64_t Address, uint64_t Size) {
  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  InvalidateIntervalInternalLocked(Address, Size);
}

bool InvalidationTracker::InvalidateIntervalInternalLocked(uint64_t Address, uint64_t Size) {
  // NOTE: This assumes CodeInvalidationMutex is locked by the caller.
  // CachedCodePages is always a subset of live CodeBuffers' CodePages, and Frontend::Decoder resets
  // ExecutableRangeBase/End on every SetupDecodeInstructionsAtEntry(), so per-thread cache invalidation
  // (which takes GuestToHostMap::Lock per thread) is only needed if a CodeBuffer invalidated code here.
  if (CTX.InvalidateCodeBuffersCodeRange(Address, Size)) {
    for (auto Thread : Threads) {
      CTX.InvalidateThreadCachedCodeRange(Thread.second, Address, Size);
    }
    CTX.CountCodeDrop();
    return true;
  }
  return false;
}

bool InvalidationTracker::ProtectRWXIntervalsInternal(uint64_t Address, uint64_t Size, bool ForWriteLocked) {
  if (Size == 0) {
    return false;
  }

  const auto End = FEXCore::WinInvalidation::SaturatingRangeEnd(Address, Size);
  std::shared_lock Lock(IntervalsLock);

  if (SMCDetectionDisabled) {
    return false;
  }

  bool HitRWXInterval = false;
  while (Address < End) {
    const auto Query = RWXIntervals.Query(Address);
    if (Query.Enclosed) {
      if (!HitRWXInterval) {
        if (ForWriteLocked) {
          // If we are protecting as writable, then the entire range must be invalidated before any protections are
          // applied and the invalidation mutex must be locked throughout.
          // Do this lazily only when an RWX region is actually hit.
          // NOTE: This assumes CodeInvalidationMutex is locked by the caller
          InvalidateIntervalInternalLocked(Address, End - Address);
        }
        HitRWXInterval = true;
      }
      const auto IntervalEnd = std::min(End, FEXCore::WinInvalidation::SaturatingRangeEnd(Address, Query.Size));
      for (auto ProtAddress = Address; ProtAddress < IntervalEnd;) {
        // Pages that rely on inline code checks are never trapped; split at DEPPromotedIntervals boundaries
        // so coalesced RWX + DEP-promoted intervals receive their respective protections.
        const auto Sub = FEXCore::WinInvalidation::NextRWXProtectSubrange(ProtAddress, IntervalEnd, !ForWriteLocked, DEPDisabled,
                                                                           InlineSMCIntervals, DEPPromotedIntervals);
        if (Sub.End <= Sub.Start) {
          break;
        }
        if (!Sub.Skip) {
          void* TmpAddress = reinterpret_cast<void*>(Sub.Start);
          SIZE_T TmpSize = static_cast<SIZE_T>(Sub.End - Sub.Start);
          ULONG TmpProt;
          const ULONG TargetProt = ForWriteLocked ? (Sub.IsDEPPromoted ? PAGE_READWRITE : PAGE_EXECUTE_READWRITE)
                                                  : (Sub.IsDEPPromoted ? PAGE_READONLY : PAGE_EXECUTE_READ);
          NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, TargetProt, &TmpProt);
        }
        ProtAddress = Sub.End;
      }
    } else if (!Query.Size) {
      // No more regions past `Address` in the interval list
      break;
    }

    if (!Query.Size || Query.Size >= End - Address) {
      break;
    }
    Address += Query.Size;
  }

  return HitRWXInterval;
}

} // namespace FEX::Windows
