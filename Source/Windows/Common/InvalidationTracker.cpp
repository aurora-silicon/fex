// SPDX-License-Identifier: MIT

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SpinWaitLock.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Core/Context.h>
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

static uint64_t GetSMCFaultWindowTicks() {
#ifdef ARCHITECTURE_arm64
  const uint64_t Freq = FEXCore::Utils::SpinWaitLock::CycleCounterFrequency;
  return Freq ? Freq : 1'000'000'000ULL;
#else
  return 1'000'000'000ULL;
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
  if (!Address) {
    Size = std::numeric_limits<uint64_t>::max();
  }
  const auto AlignedBase = Address & FEXCore::Utils::FEX_PAGE_MASK;
  const auto AlignedSize = std::max(Size, (Address - AlignedBase + Size + FEXCore::Utils::FEX_PAGE_SIZE - 1) & FEXCore::Utils::FEX_PAGE_MASK);

  std::shared_lock Lock(IntervalsLock);
  return XIntervals.Intersect({AlignedBase, AlignedBase + AlignedSize}) || RefusedIntervals.Intersect({AlignedBase, AlignedBase + AlignedSize});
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
    RWXIntervals.Remove(ProtInterval);
    InlineSMCIntervals.Remove(ProtInterval);
    SMCFaultTracker.ClearRange(ProtInterval.Offset, ProtInterval.End);
  }
  if (DEPDisabled && !HasExec) {
    DEPPromotedIntervals.Insert(ProtInterval);
  } else {
    DEPPromotedIntervals.Remove(ProtInterval);
  }
  return true;
}

void InvalidationTracker::HandleMemoryProtectionNotification(uint64_t Address, uint64_t Size, ULONG Prot) {
  const auto AlignedBase = Address & FEXCore::Utils::FEX_PAGE_MASK;
  const auto AlignedSize = (Address - AlignedBase + Size + FEXCore::Utils::FEX_PAGE_SIZE - 1) & FEXCore::Utils::FEX_PAGE_MASK;
  if (AlignedSize == 0) {
    return;
  }

  const bool NeedsInvalidate = [&]() {
    std::unique_lock Lock(IntervalsLock);

    FEXCore::IntervalList<uint64_t>::Interval ProtInterval {AlignedBase, AlignedBase + AlignedSize};

    // Pure non-writable executable -> non-writable executable no-ops (e.g. RX -> RX)
    // cannot have been written to, cannot untrap an RWX page, and cannot have cached
    // NOEXEC stubs, so skip acquiring CodeInvalidationMutex exclusively.
    const bool HasExec = ProtHasExec(Prot);
    const bool EffectiveExec = IsExecutableProtLocked(Prot);
    const bool EffectiveRWX = EffectiveExec && ProtIsWritable(Prot);
    if (EffectiveExec && !EffectiveRWX) {
      const auto XQuery = XIntervals.Query(ProtInterval.Offset);
      if (XQuery.Enclosed && XQuery.Interval.End >= ProtInterval.End && !RWXIntervals.Intersect(ProtInterval)) {
        const bool WantDEPPromoted = DEPDisabled && !HasExec;
        const bool DEPMatch = WantDEPPromoted ? ([&]() {
          const auto DEPQuery = DEPPromotedIntervals.Query(ProtInterval.Offset);
          return DEPQuery.Enclosed && DEPQuery.Interval.End >= ProtInterval.End;
        }()) :
                                                !DEPPromotedIntervals.Intersect(ProtInterval);
        if (DEPMatch) {
          return false;
        }
      }
    }

    if (InsertIfExecutableLocked(ProtInterval, Prot)) {
      return true;
    } else if (XIntervals.Intersect(ProtInterval)) {
      XIntervals.Remove(ProtInterval);
      RWXIntervals.Remove(ProtInterval);
      InlineSMCIntervals.Remove(ProtInterval);
      SMCFaultTracker.ClearRange(ProtInterval.Offset, ProtInterval.End);
      if (DEPDisabled) {
        DEPPromotedIntervals.Remove(ProtInterval);
      }
      return true;
    }

    return false;
  }();

  if (NeedsInvalidate) {
    // IntervalsLock cannot be held during invalidation
    InvalidateIntervalInternal(AlignedBase, AlignedSize);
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
        const auto AlignedBase = BaseAddress & FEXCore::Utils::FEX_PAGE_MASK;
        const auto AlignedSize = (BaseAddress - AlignedBase + Info.RegionSize + FEXCore::Utils::FEX_PAGE_SIZE - 1) & FEXCore::Utils::FEX_PAGE_MASK;
        FEXCore::IntervalList<uint64_t>::Interval ProtInterval {AlignedBase, AlignedBase + AlignedSize};

        XIntervals.Insert(ProtInterval);
        if (ProtIsWritable(Info.Protect)) {
          RWXIntervals.Insert(ProtInterval);
        }
        DEPPromotedIntervals.Insert(ProtInterval);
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
  auto* SectionsBegin = IMAGE_FIRST_SECTION(Nt);
  auto* SectionsEnd = SectionsBegin + Nt->FileHeader.NumberOfSections;
  uint64_t LastExecutableSectionEnd = 0;

  for (auto* Section = SectionsBegin; Section != SectionsEnd; Section++) {
    if (Section->Characteristics & IMAGE_SCN_MEM_EXECUTE) {
      std::unique_lock Lock(IntervalsLock);

      uint64_t SectionBase = Address + Section->VirtualAddress;
      uint64_t SectionEnd = SectionBase + Section->Misc.VirtualSize;
      XIntervals.Insert({SectionBase, SectionEnd});
      LastExecutableSectionEnd = std::max(LastExecutableSectionEnd, SectionEnd);
      if (Section->Characteristics & IMAGE_SCN_MEM_WRITE) {
        LogMan::Msg::DFmt("Add image SMC interval: {:X} - {:X}", SectionBase, SectionBase + Section->Misc.VirtualSize);
        RWXIntervals.Insert({SectionBase, SectionBase + Section->Misc.VirtualSize});
        if (IsInlineSMCCheckSection(*Section)) {
          const auto InlineBase = SectionBase & FEXCore::Utils::FEX_PAGE_MASK;
          const auto InlineEnd = FEXCore::AlignUp(SectionEnd, FEXCore::Utils::FEX_PAGE_SIZE);
          LogMan::Msg::DFmt("Add inline SMC check interval: {:X} - {:X}", InlineBase, InlineEnd);
          InlineSMCIntervals.Insert({InlineBase, InlineEnd});
        }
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
  if (!Address) {
    // Match the Windows behaviour when passed a NULL base address.
    Size = std::numeric_limits<uint64_t>::max();
  }

  const auto AlignedBase = Address & FEXCore::Utils::FEX_PAGE_MASK;
  const auto AlignedSize = std::max(Size, (Address - AlignedBase + Size + FEXCore::Utils::FEX_PAGE_SIZE - 1) & FEXCore::Utils::FEX_PAGE_MASK);

  // Drop the intervals before invalidating and under the same lock, so a racing compile can't cache code from the range.
  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  if (Free) {
    std::unique_lock Lock(IntervalsLock);
    XIntervals.Remove({AlignedBase, AlignedBase + AlignedSize});
    RWXIntervals.Remove({AlignedBase, AlignedBase + AlignedSize});
    InlineSMCIntervals.Remove({AlignedBase, AlignedBase + AlignedSize});
    SMCFaultTracker.ClearRange(AlignedBase, AlignedBase + AlignedSize);
    DEPPromotedIntervals.Remove({AlignedBase, AlignedBase + AlignedSize});
    RefusedIntervals.Remove({AlignedBase, AlignedBase + AlignedSize});
  }
  InvalidateIntervalInternalLocked(AlignedBase, AlignedSize);
}

void InvalidationTracker::ReprotectRWXIntervals(uint64_t Address, uint64_t Size) {
  ProtectRWXIntervalsInternal(Address, Size, false);
}

bool InvalidationTracker::HandleRWXAccessViolation(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPc, uint64_t FaultAddress) {
  const auto [NeedsInvalidate, UntrapProt] = [&](uint64_t Address) -> std::pair<bool, ULONG> {
    std::shared_lock Lock(IntervalsLock);
    if (!RWXIntervals.Query(Address).Enclosed) {
      return {false, 0};
    }
    return {true, GetUntrapProt(Address)};
  }(FaultAddress);

  if (NeedsInvalidate) {
    // IntervalsLock cannot be held during invalidation
    {
      const uint64_t FaultBase = FaultAddress & FEXCore::Utils::FEX_PAGE_MASK;
      std::scoped_lock Lock(CTX.GetCodeInvalidationMutex());

      const bool Invalidated = InvalidateIntervalInternalLocked(FaultBase, FEXCore::Utils::FEX_PAGE_SIZE);
      if (Invalidated) {
        const uint64_t NowTicks = GetSMCFaultClockTicks();
        const uint64_t WindowTicks = GetSMCFaultWindowTicks();
        std::unique_lock ILock(IntervalsLock);
        if (!SMCDetectionDisabled && RWXIntervals.Query(FaultBase).Enclosed && !InlineSMCIntervals.Query(FaultBase).Enclosed &&
            SMCFaultTracker.RecordFault(FaultBase, NowTicks, WindowTicks)) {
          InlineSMCIntervals.Insert({FaultBase, FaultBase + FEXCore::Utils::FEX_PAGE_SIZE});
        }
      }

      // Invalidate, then unprotect the faulting page with the compilation lock held to ensure that any racing invalidations are not dropped.
      ULONG TmpProt;
      void* TmpAddress = reinterpret_cast<void*>(FaultAddress);
      SIZE_T TmpSize = 1;
      NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, UntrapProt, &TmpProt);
    }
    DetectMonoBackpatcherBlock(Thread, HostPc);
    return true;
  }
  return false;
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

  // Mapping a view of a non-image section raises no protection notification, so an executable view (for example
  // code written through a second, writable view of the same section) is learnt from its page protection here.
  // Query under the lock: a protection change notifies under it after changing the pages, so it can't be lost in between.
  // A view that is being unmapped is still visible here, so it is refused until EndSectionUnmap.
  // A guard page is refused so the decoder never trips the guard itself; the guest's fetch faults instead.
  // Writes through another, non-executable view of the section are not seen by SMC detection.
  std::unique_lock Lock(IntervalsLock);
  if (XIntervals.Query(Address).Enclosed) {
    return QueryExecutableRangeLocked(Address);
  }
  if (Address >= UnmappingSection.Offset && Address < UnmappingSection.End) {
    return {};
  }
  // The decoder caches a NoExec block for a refused address. Mapping a view raises no notification to drop it,
  // so it must be dropped when the memory is freed or unmapped, even on the fast paths for non-executable memory.
  const auto Refuse = [&]() -> FEXCore::HLE::ExecutableRangeInfo {
    const auto Page = Address & FEXCore::Utils::FEX_PAGE_MASK;
    RefusedIntervals.Insert({Page, Page + FEXCore::Utils::FEX_PAGE_SIZE});
    return {};
  };
  MEMORY_BASIC_INFORMATION Info;
  if (!VirtualQuery(reinterpret_cast<LPCVOID>(Address), &Info, sizeof(Info)) || Info.State != MEM_COMMIT || Info.Type != MEM_MAPPED ||
      (Info.Protect & PAGE_GUARD)) {
    return Refuse();
  }

  const auto Base = reinterpret_cast<uint64_t>(Info.BaseAddress);
  if (!InsertIfExecutableLocked({Base, Base + Info.RegionSize}, Info.Protect)) {
    return Refuse();
  }
  return QueryExecutableRangeLocked(Address);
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
  if (SMCDetectionDisabled || !InlineSMCIntervals.Intersect({Range.Base, End})) {
    return Range;
  }

  // The decoder applies the result to the whole range, so it must either need inline checks throughout or nowhere.
  const auto InlineResult = InlineSMCIntervals.Query(Address);
  if (InlineResult.Enclosed && Range.Writable) {
    const auto ClippedBase = std::max(Range.Base, InlineResult.Interval.Offset);
    const auto ClippedEnd = std::min(End, InlineResult.Interval.End);
    return {ClippedBase, ClippedEnd - ClippedBase, true, true};
  }

  // A non-writable range may begin below writable pages that precede Address, so start at Address.
  const auto ClippedEnd = (!InlineResult.Enclosed && InlineResult.Size) ? std::min(End, Address + InlineResult.Size) : End;
  return {Address, ClippedEnd - Address, Range.Writable};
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

  // Reprotect all RWX intervals as writable
  FEXCore::IntervalList<uint64_t>::QueryResult Query;
  do {
    Query = RWXIntervals.Query(Address);
    if (Query.Enclosed) {
      void* TmpAddress = reinterpret_cast<void*>(Address);
      SIZE_T TmpSize = static_cast<SIZE_T>(Query.Size);
      ULONG TmpProt;
      NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, GetUntrapProt(Address), &TmpProt);
    }
    Address += Query.Size;
  } while (Query.Size);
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
    return true;
  }
  return false;
}

bool InvalidationTracker::ProtectRWXIntervalsInternal(uint64_t Address, uint64_t Size, bool ForWriteLocked) {
  const auto End = Address + Size;
  std::shared_lock Lock(IntervalsLock);

  if (SMCDetectionDisabled) {
    return false;
  }

  bool HitRWXInterval = false;
  do {
    const auto Query = RWXIntervals.Query(Address);
    if (Query.Enclosed) {
      if (!HitRWXInterval) {
        if (ForWriteLocked) {
          // If we are protecting as writable, then the entire range must be invalidated before any protections are
          // applied and the invalidation mutex must be locked throughout.
          // Do this lazily only when an RWX region is actually hit.
          // NOTE: This assumes CodeInvalidationMutex is locked by the caller
          InvalidateIntervalInternalLocked(Address, Size);
        }
        HitRWXInterval = true;
      }
      const auto IntervalEnd = std::min(End, Address + Query.Size);
      for (auto ProtAddress = Address; ProtAddress < IntervalEnd;) {
        // Pages that rely on inline code checks are never trapped
        const auto InlineQuery = ForWriteLocked ? decltype(InlineSMCIntervals)::QueryResult {} : InlineSMCIntervals.Query(ProtAddress);
        const auto ProtEnd = InlineQuery.Size ? std::min(IntervalEnd, ProtAddress + InlineQuery.Size) : IntervalEnd;
        if (!InlineQuery.Enclosed) {
          void* TmpAddress = reinterpret_cast<void*>(ProtAddress);
          SIZE_T TmpSize = static_cast<SIZE_T>(ProtEnd - ProtAddress);
          ULONG TmpProt;
          NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize,
                                 ForWriteLocked ? GetUntrapProt(ProtAddress) : GetTrapProt(ProtAddress), &TmpProt);
        }
        ProtAddress = ProtEnd;
      }
    } else if (!Query.Size) {
      // No more regions past `Address` in the interval list
      break;
    }

    Address += Query.Size;
  } while (Address < End);

  return HitRWXInterval;
}

} // namespace FEX::Windows
