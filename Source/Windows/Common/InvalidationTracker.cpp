// SPDX-License-Identifier: MIT

#include <array>
#include <span>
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
#include "FEXUnixLib.h"
#include "InvalidationTracker.h"
#include <windef.h>
#include <winternl.h>

namespace FEX::Windows {
namespace {
  // Stack-buffered interval list to avoid heap allocations on the common <= 8 subrange flush path.
  template<size_t InlineCap>
  class SmallIntervalList {
  public:
    using Interval = FEXCore::IntervalList<uint64_t>::Interval;

    void PushBack(Interval Val) {
      if (Count < InlineCap && Overflow.empty()) {
        Inline[Count++] = Val;
        return;
      }
      if (Overflow.empty()) {
        Overflow.reserve(InlineCap * 2);
        Overflow.insert(Overflow.end(), Inline.begin(), Inline.begin() + Count);
      }
      Overflow.push_back(Val);
    }

    bool Empty() const {
      return Overflow.empty() ? (Count == 0) : false;
    }

    const Interval* begin() const {
      return Overflow.empty() ? Inline.data() : Overflow.data();
    }
    const Interval* end() const {
      return Overflow.empty() ? (Inline.data() + Count) : (Overflow.data() + Overflow.size());
    }

  private:
    std::array<Interval, InlineCap> Inline {};
    size_t Count {0};
    fextl::vector<Interval> Overflow;
  };
} // namespace

InvalidationTracker::InvalidationTracker(FEXCore::Context::Context& CTX, const std::unordered_map<DWORD, FEXCore::Core::InternalThreadState*>& Threads)
  : CTX {CTX}
  , Threads {Threads}
  , HostPageSize {FEXCore::WinInvalidation::NormalizeHostPageSize(FEX::Windows::UnixLib::DetectHostPageSize())} {
  FEX_CONFIG_OPT(SMCChecks, SMCCHECKS);
  // Full checking validates every block's code before it runs, so it needs no
  // page traps; leaving the pages writable also lets system calls write to them.
  SMCDetectionDisabled.store(SMCChecks != FEXCore::Config::CONFIG_SMC_MTRACK, std::memory_order_release);
  if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE) {
    LogMan::Msg::IFmt("FEX: Windows SMC tracking using host page size {} bytes", HostPageSize);
  }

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
  return ProtHasExec(Prot) || (DEPDisabled.load(std::memory_order_relaxed) && ProtIsReadable(Prot));
}

bool InvalidationTracker::IsExecutableProt(ULONG Prot) {
  return ProtHasExec(Prot) || (DEPDisabled.load(std::memory_order_acquire) && ProtIsReadable(Prot));
}

bool InvalidationTracker::MayBeRWXFault(uint64_t FaultAddress) {
  if (!HasRWXIntervals.load(std::memory_order_acquire)) {
    return false;
  }
  std::shared_lock Lock(IntervalsLock);
  return RWXIntervals.Query(FaultAddress).Enclosed;
}

bool InvalidationTracker::IntersectsExecutable(uint64_t Address, uint64_t Size) {
  // Covers at least the range InvalidateAlignedInterval would invalidate.
  const auto Range = FEXCore::WinInvalidation::AlignNullWildcardPageRange(Address, Size);
  if (Range.Offset == Range.End) {
    return false;
  }

  std::shared_lock Lock(IntervalsLock);
  return XIntervals.Intersect(Range) || RefusedIntervals.Intersect(Range) || ReadOnlyTableIntervals.Intersect(Range);
}

bool InvalidationTracker::IsRangeReadOnly(uint64_t Address, uint64_t Size, uint64_t CodeAddress, bool* SameImageSection) {
  if (SameImageSection) {
    *SameImageSection = false;
  }
  if (Size == 0 || Address + Size < Address) {
    return false;
  }

  const auto TableRange = FEXCore::WinInvalidation::AlignPageRange(Address, Size);
  if (TableRange.Offset == TableRange.End) {
    return false;
  }

  // KUSER_SHARED_DATA (0x7FFE0000..0x7FFE0FFF, inside the reserved 64 KiB [0x7FFE0000, 0x7FFF0000) slot)
  // appears as MEM_PRIVATE + PAGE_READONLY to VirtualQuery under Wine, yet wineserver updates clock and
  // tick fields in place without changing protections. Never treat it as immutable read-only memory.
  if (FEXCore::WinInvalidation::OverlapsKUserSharedData(TableRange.Offset, TableRange.End - TableRange.Offset)) {
    return false;
  }

  // Fast-reject under shared_lock before issuing VirtualQuery syscalls if the range already
  // overlaps tracked RWX, inline-SMC, or an in-flight unmapped section. When SameImageSection
  // is not requested, an already-validated ReadOnlyTableIntervals enclosure returns immediately
  // without issuing VirtualQuery syscalls (entries are purged on any protect/free/unmap/DEP change).
  {
    std::shared_lock Lock(IntervalsLock);
    if (RWXIntervals.Intersect(TableRange) || InlineSMCIntervals.Intersect(TableRange) ||
        (UnmappingSection.End != UnmappingSection.Offset && TableRange.Offset < UnmappingSection.End && TableRange.End > UnmappingSection.Offset)) {
      return false;
    }
    if (!SameImageSection) {
      const auto ROQuery = ReadOnlyTableIntervals.Query(TableRange.Offset);
      if (ROQuery.Enclosed && ROQuery.Interval.End >= TableRange.End) {
        return true;
      }
    }
  }

  // Validate the target data range BEFORE querying CodeAddress so rejected writable/guard/mapped
  // LICM candidates avoid paying a redundant second VirtualQuery syscall on CodeAddress.
  bool AllImage = true;
  void* TargetAllocBase = nullptr;
  bool CodeInTargetRegion = false;
  const uint64_t End = Address + Size;
  uint64_t Cur = Address;
  while (Cur < End) {
    MEMORY_BASIC_INFORMATION Info {};
    if (!VirtualQuery(reinterpret_cast<LPCVOID>(Cur), &Info, sizeof(Info))) {
      return false;
    }
    const ULONG BaseProt = Info.Protect & 0xFF;
    const bool PureReadOnly = (BaseProt == PAGE_READONLY || BaseProt == PAGE_EXECUTE_READ);
    const bool HasSpecialFlags = (Info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0;
    const bool IsPrivateOrImage = (Info.Type == MEM_IMAGE || Info.Type == MEM_PRIVATE);
    if (Info.State != MEM_COMMIT || !PureReadOnly || HasSpecialFlags || !IsPrivateOrImage) {
      return false;
    }
    const uint64_t RegionBase = reinterpret_cast<uint64_t>(Info.BaseAddress);
    const uint64_t RegionEnd = RegionBase + Info.RegionSize;
    if (RegionEnd <= Cur) {
      return false;
    }
    if (SameImageSection && AllImage) {
      if (Info.Type != MEM_IMAGE || Info.AllocationBase == nullptr) {
        AllImage = false;
      } else if (TargetAllocBase == nullptr) {
        TargetAllocBase = Info.AllocationBase;
      } else if (Info.AllocationBase != TargetAllocBase) {
        AllImage = false;
      }
      if (AllImage && CodeAddress >= RegionBase && CodeAddress < RegionEnd) {
        CodeInTargetRegion = true;
      }
    }
    Cur = std::min(RegionEnd, End);
  }

  bool AllSameImage = false;
  if (SameImageSection && CodeAddress != 0 && AllImage && TargetAllocBase != nullptr) {
    if (CodeInTargetRegion) {
      AllSameImage = true;
    } else {
      MEMORY_BASIC_INFORMATION CodeInfo {};
      if (VirtualQuery(reinterpret_cast<LPCVOID>(CodeAddress), &CodeInfo, sizeof(CodeInfo)) && CodeInfo.State == MEM_COMMIT &&
          CodeInfo.Type == MEM_IMAGE && CodeInfo.AllocationBase == TargetAllocBase) {
        AllSameImage = true;
      }
    }
  }

  // Check under shared_lock first so repeated jump-table checks on an already-tracked .rdata page
  // avoid taking exclusive IntervalsLock.
  bool NeedsInsert = false;
  {
    std::shared_lock Lock(IntervalsLock);
    if (RWXIntervals.Intersect(TableRange) || InlineSMCIntervals.Intersect(TableRange) ||
        (UnmappingSection.End != UnmappingSection.Offset && TableRange.Offset < UnmappingSection.End && TableRange.End > UnmappingSection.Offset)) {
      return false;
    }
    const auto XQuery = XIntervals.Query(TableRange.Offset);
    if (!XQuery.Enclosed || XQuery.Interval.End < TableRange.End) {
      const auto ROQuery = ReadOnlyTableIntervals.Query(TableRange.Offset);
      if (!ROQuery.Enclosed || ROQuery.Interval.End < TableRange.End) {
        NeedsInsert = true;
      }
    }
  }

  if (NeedsInsert) {
    std::unique_lock Lock(IntervalsLock);
    // Reject trapped RWX or inline-SMC pages whose host protection may temporarily look read-only.
    if (RWXIntervals.Intersect(TableRange) || InlineSMCIntervals.Intersect(TableRange) ||
        (UnmappingSection.End != UnmappingSection.Offset && TableRange.Offset < UnmappingSection.End && TableRange.End > UnmappingSection.Offset)) {
      return false;
    }
    const auto XQuery = XIntervals.Query(TableRange.Offset);
    if (!XQuery.Enclosed || XQuery.Interval.End < TableRange.End) {
      ReadOnlyTableIntervals.Insert(TableRange);
    }
  }

  if (SameImageSection) {
    *SameImageSection = AllSameImage;
  }
  return true;
}

void InvalidationTracker::ClearSMCFaultTrackerRangeLocked(uint64_t Base, uint64_t End) {
  if (Base >= End) {
    return;
  }
  if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE) {
    const auto HostRange = FEXCore::WinInvalidation::AlignPageRange(Base, End - Base, HostPageSize);
    SMCFaultTracker.ClearRange(HostRange.Offset, HostRange.End);
  } else {
    SMCFaultTracker.ClearRange(Base, End);
  }
}

void InvalidationTracker::PromoteHostPageToInlineSMCLocked(uint64_t HostBase, uint64_t HostEnd) {
  // Promote every RWX sub-page sharing the host page so sibling 4 KiB sub-pages compile with inline
  // SMC checks once PROT_WRITE is kept enabled on this host page, while keeping InlineSMCIntervals
  // a subset of RWXIntervals.
  uint64_t Pos = HostBase;
  while (Pos < HostEnd) {
    const auto Query = RWXIntervals.Query(Pos);
    if (Query.Enclosed) {
      const uint64_t SubEnd = std::min(HostEnd, FEXCore::WinInvalidation::SaturatingRangeEnd(Pos, Query.Size));
      InlineSMCIntervals.Insert({Pos, SubEnd});
    } else if (!Query.Size) {
      break;
    }
    if (!Query.Size || Query.Size >= HostEnd - Pos) {
      break;
    }
    Pos += Query.Size;
  }
}

void InvalidationTracker::UntrapHostPageRWXLocked(uint64_t HostBase, uint64_t HostEnd) {
  // Restore Wine's per-4 KiB vprot on all RWX sub-pages of the host page so sibling sub-pages
  // match the host PROT_WRITE state (and don't remain RX in Wine after promotion).
  uint64_t Pos = HostBase;
  while (Pos < HostEnd) {
    const auto Query = RWXIntervals.Query(Pos);
    if (Query.Enclosed) {
      const uint64_t IntervalEnd = std::min(HostEnd, FEXCore::WinInvalidation::SaturatingRangeEnd(Pos, Query.Size));
      for (uint64_t ProtAddress = Pos; ProtAddress < IntervalEnd;) {
        const auto Sub = FEXCore::WinInvalidation::NextRWXProtectSubrange(ProtAddress, IntervalEnd, false, DEPDisabled, InlineSMCIntervals,
                                                                          DEPPromotedIntervals);
        if (Sub.End <= Sub.Start) {
          break;
        }
        void* TmpAddress = reinterpret_cast<void*>(Sub.Start);
        SIZE_T TmpSize = static_cast<SIZE_T>(Sub.End - Sub.Start);
        ULONG TmpProt;
        NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, Sub.IsDEPPromoted ? PAGE_READWRITE : PAGE_EXECUTE_READWRITE, &TmpProt);
        ProtAddress = Sub.End;
      }
    } else if (!Query.Size) {
      break;
    }
    if (!Query.Size || Query.Size >= HostEnd - Pos) {
      break;
    }
    Pos += Query.Size;
  }
}

bool InvalidationTracker::InsertIfExecutableLocked(FEXCore::IntervalList<uint64_t>::Interval ProtInterval, ULONG Prot) {
  const bool HasExec = ProtHasExec(Prot);
  const bool EffectiveExec = IsExecutableProtLocked(Prot);
  const bool EffectiveRWX = EffectiveExec && ProtIsWritable(Prot);

  if (!EffectiveExec) {
    return false;
  }

  XIntervals.Insert(ProtInterval);
  const auto TrapRemove = HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE ?
                            FEXCore::WinInvalidation::AlignPageRange(ProtInterval.Offset, ProtInterval.End - ProtInterval.Offset, HostPageSize) :
                            ProtInterval;
  TrappedRWXIntervals.Remove(TrapRemove);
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
  UpdateHasRWXIntervalsLocked();
  if (DEPDisabled.load(std::memory_order_relaxed) && !HasExec) {
    DEPPromotedIntervals.Insert(ProtInterval);
  } else if (DEPDisabled.load(std::memory_order_relaxed)) {
    DEPPromotedIntervals.Remove(ProtInterval);
  }
  return true;
}

void InvalidationTracker::HandleMemoryProtectionNotification(uint64_t Address, uint64_t Size, ULONG Prot) {
  const auto ProtInterval = FEXCore::WinInvalidation::AlignPageRange(Address, Size);
  if (ProtInterval.Offset == ProtInterval.End) {
    return;
  }

  // Shared-lock fast path for pure no-op protection notifications (non-executable data pages,
  // RX -> RX no-ops, and inline-SMC RWX -> RWX no-ops). Avoids blocking decoder threads on
  // exclusive IntervalsLock.
  {
    std::shared_lock Lock(IntervalsLock);
    const bool DEPOn = DEPDisabled.load(std::memory_order_relaxed);
    const bool HasExec = ProtHasExec(Prot);
    const bool EffectiveExec = HasExec || (DEPOn && ProtIsReadable(Prot));
    if (!EffectiveExec) {
      if (!XIntervals.Intersect(ProtInterval)) {
        const ULONG BaseProt = Prot & 0xFF;
        const bool StillPureReadOnly = (BaseProt == PAGE_READONLY || BaseProt == PAGE_EXECUTE_READ) && (Prot & (PAGE_GUARD | PAGE_NOACCESS)) == 0;
        if (StillPureReadOnly || !ReadOnlyTableIntervals.Intersect(ProtInterval)) {
          return;
        }
      }
    } else if (!(Prot & PAGE_GUARD)) {
      const bool EffectiveRWX = ProtIsWritable(Prot);
      const bool WantDEPPromoted = DEPOn && !HasExec;
      const auto DEPMatch = [&]() {
        if (!DEPOn) {
          return true;
        }
        if (WantDEPPromoted) {
          const auto DEPQuery = DEPPromotedIntervals.Query(ProtInterval.Offset);
          return DEPQuery.Enclosed && DEPQuery.Interval.End >= ProtInterval.End;
        }
        return !DEPPromotedIntervals.Intersect(ProtInterval);
      };

      if (!EffectiveRWX) {
        const auto XQuery = XIntervals.Query(ProtInterval.Offset);
        if (XQuery.Enclosed && XQuery.Interval.End >= ProtInterval.End && !RWXIntervals.Intersect(ProtInterval) && DEPMatch()) {
          return;
        }
      } else if (!SMCDetectionDisabled.load(std::memory_order_relaxed) && !RefusedIntervals.Intersect(ProtInterval)) {
        const auto RWXQuery = RWXIntervals.Query(ProtInterval.Offset);
        if (RWXQuery.Enclosed && RWXQuery.Interval.End >= ProtInterval.End) {
          const auto InlineQuery = InlineSMCIntervals.Query(ProtInterval.Offset);
          if (InlineQuery.Enclosed && InlineQuery.Interval.End >= ProtInterval.End && DEPMatch()) {
            return;
          }
        }
      }
    }
  }

  auto InvalidateRange = ProtInterval;
  const bool NeedsInvalidate = [&]() {
    std::unique_lock Lock(IntervalsLock);

    // Fast paths avoiding exclusive CodeInvalidationMutex + full-range invalidation:
    // 1. Pure RX -> RX no-ops cannot have been written to, cannot untrap RWX, and cannot hold NOEXEC stubs.
    // 2. When inline SMC checks are active and ProtInterval is already fully covered by
    //    (RWXIntervals ∩ InlineSMCIntervals) with no RefusedIntervals:
    //    - RWX -> RWX no-ops (matching DEP state) change nothing; every block already runs ValidateCode.
    //    - RWX -> RX transitions only tighten permissions; every block compiled while RWX already runs
    //      ValidateCode, so any pre-transition write is caught inline on execution without a full-page wipe.
    const bool DEPOn = DEPDisabled.load(std::memory_order_relaxed);
    const bool HasExec = ProtHasExec(Prot);
    const bool EffectiveExec = IsExecutableProtLocked(Prot);
    const bool EffectiveRWX = EffectiveExec && ProtIsWritable(Prot);
    if (EffectiveExec && !(Prot & PAGE_GUARD)) {
      const bool WantDEPPromoted = DEPOn && !HasExec;
      const auto DEPMatch = [&]() {
        if (!DEPOn) {
          return true;
        }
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

      if (!SMCDetectionDisabled.load(std::memory_order_relaxed) && !RefusedIntervals.Intersect(ProtInterval)) {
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

    if (EffectiveExec) {
      // Capture whether any compiled block, cached NoExec stub, read-only table, or sibling
      // >4 KiB host-page interval could possibly exist in ProtInterval BEFORE inserting it.
      // Fresh executable allocations (VirtualAlloc RWX/RX) and the RW -> RX leg of W^X
      // VirtualProtect toggles (where RX -> RW already removed XIntervals and invalidated)
      // have zero tracked state and can skip global exclusive CodeInvalidationMutex +
      // GuestToHostMap::WriteLock completely.
      const bool HadPriorState = XIntervals.Intersect(ProtInterval) ||
                                 (HasRefusedIntervals.load(std::memory_order_relaxed) && RefusedIntervals.Intersect(ProtInterval)) ||
                                 ReadOnlyTableIntervals.Intersect(ProtInterval) || (Prot & (PAGE_GUARD | PAGE_NOACCESS)) != 0 ||
                                 (UnmappingSection.End != UnmappingSection.Offset && ProtInterval.Offset < UnmappingSection.End &&
                                  ProtInterval.End > UnmappingSection.Offset);
      const bool UseHostPage = HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE;
      const auto HostInterval = UseHostPage ? FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize) : ProtInterval;
      const bool SiblingNeedsInvalidate = UseHostPage && !HadPriorState &&
                                          (EffectiveRWX ? (XIntervals.Intersect(HostInterval) || ReadOnlyTableIntervals.Intersect(HostInterval)) :
                                                          RWXIntervals.Intersect(HostInterval));

      InsertIfExecutableLocked(ProtInterval, Prot);
      if (HadPriorState) {
        RefusedIntervals.Remove(ProtInterval);
        UpdateHasRefusedIntervalsLocked();
        if (ProtIsWritable(Prot) || (Prot & (PAGE_GUARD | PAGE_NOACCESS)) != 0) {
          ReadOnlyTableIntervals.Remove(ProtInterval);
        }
      }
      if (!HadPriorState && !SiblingNeedsInvalidate) {
        return false;
      }
      if (UseHostPage && RWXIntervals.Intersect(HostInterval)) {
        // On > 4 KiB hosts, making any 4 KiB sub-page writable restores Linux PROT_WRITE on
        // the entire host page, and removing a sub-page from RWXIntervals makes the host page
        // partial (requiring inline SMC). Invalidate sibling sub-pages on that host page too.
        InvalidateRange = HostInterval;
      }
      return true;
    } else if (XIntervals.Intersect(ProtInterval)) {
      XIntervals.Remove(ProtInterval);
      RWXIntervals.Remove(ProtInterval);
      TrappedRWXIntervals.Remove(
        HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE ? FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize) : ProtInterval);
      UpdateHasRWXIntervalsLocked();
      if (DEPOn) {
        DEPPromotedIntervals.Remove(ProtInterval);
      }
      ReadOnlyTableIntervals.Remove(ProtInterval);
      if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE) {
        const auto HostInterval = FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize);
        if (RWXIntervals.Intersect(HostInterval)) {
          InvalidateRange = HostInterval;
        }
      }
      return true;
    } else if (ReadOnlyTableIntervals.Intersect(ProtInterval)) {
      const ULONG BaseProt = Prot & 0xFF;
      const bool StillPureReadOnly = (BaseProt == PAGE_READONLY || BaseProt == PAGE_EXECUTE_READ) && (Prot & (PAGE_GUARD | PAGE_NOACCESS)) == 0;
      if (!StillPureReadOnly) {
        ReadOnlyTableIntervals.Remove(ProtInterval);
        if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE) {
          const auto HostInterval = FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize);
          if (RWXIntervals.Intersect(HostInterval)) {
            InvalidateRange = HostInterval;
          }
        }
        return true;
      }
    }

    return false;
  }();

  if (NeedsInvalidate) {
    // IntervalsLock cannot be held during invalidation
    InvalidateIntervalInternal(InvalidateRange.Offset, InvalidateRange.End - InvalidateRange.Offset);
  }
}

void InvalidationTracker::HandleProcessExecuteFlagsChange(ULONG Flags) {
  const bool DisableDEP = (Flags & MEM_EXECUTE_OPTION_ENABLE) != 0;

  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  std::unique_lock Lock(IntervalsLock);

  if (DisableDEP == DEPDisabled.load(std::memory_order_relaxed)) {
    return;
  }

  DEPDisabled.store(DisableDEP, std::memory_order_release);

  // All code is invalidated below.
  RefusedIntervals.Clear();
  UpdateHasRefusedIntervalsLocked();
  ReadOnlyTableIntervals.Clear();
  TrappedRWXIntervals.Clear();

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
      ClearSMCFaultTrackerRangeLocked(Interval.Offset, Interval.End);
    }
    DEPPromotedIntervals.Clear();
  }
  UpdateHasRWXIntervalsLocked();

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
    const bool DEPOn = DEPDisabled.load(std::memory_order_relaxed);
    bool AnyDEPPromoted = false;
    for (auto* Section = SectionsBegin; Section != SectionsEnd; Section++) {
      const bool HasExec = (Section->Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
      const bool HasRead = (Section->Characteristics & IMAGE_SCN_MEM_READ) != 0;
      const bool HasWrite = (Section->Characteristics & IMAGE_SCN_MEM_WRITE) != 0;
      const auto Track = FEXCore::WinInvalidation::ComputePESectionTracking(Address, Section->VirtualAddress, Section->Misc.VirtualSize,
                                                                            Section->SizeOfRawData, HasExec, HasRead, HasWrite, DEPOn);
      if (!Track.TrackExec) {
        continue;
      }

      XIntervals.Insert(Track.Range);
      TrappedRWXIntervals.Remove(HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE ?
                                   FEXCore::WinInvalidation::AlignPageRange(Track.Range.Offset, Track.Range.End - Track.Range.Offset, HostPageSize) :
                                   Track.Range);
      if (HasExec) {
        LastExecutableSectionEnd = std::max(LastExecutableSectionEnd, Track.Range.End);
      }
      if (Track.TrackDEPPromoted) {
        DEPPromotedIntervals.Insert(Track.Range);
        AnyDEPPromoted = true;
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
    UpdateHasRWXIntervalsLocked();
    // Clear DEPPromotedIntervals in a second pass so genuinely executable sections
    // win on any 4 KiB page shared with a later non-executable section.
    if (AnyDEPPromoted || DEPOn) {
      for (auto* Section = SectionsBegin; Section != SectionsEnd; Section++) {
        const bool HasExec = (Section->Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
        const bool HasRead = (Section->Characteristics & IMAGE_SCN_MEM_READ) != 0;
        const bool HasWrite = (Section->Characteristics & IMAGE_SCN_MEM_WRITE) != 0;
        const auto Track = FEXCore::WinInvalidation::ComputePESectionTracking(Address, Section->VirtualAddress, Section->Misc.VirtualSize,
                                                                              Section->SizeOfRawData, HasExec, HasRead, HasWrite, DEPOn);
        if (Track.ClearDEPPromoted) {
          DEPPromotedIntervals.Remove(Track.Range);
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
  while (!HasExecutableOrImage && PrefixAddr < QueryRegionBase) {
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
  uint64_t InvalidateBase = SectionBase;
  uint64_t InvalidateSize = SectionSize;
  if (Free) {
    std::unique_lock Lock(IntervalsLock);
    XIntervals.Remove({SectionBase, SectionBase + SectionSize});
    RWXIntervals.Remove({SectionBase, SectionBase + SectionSize});
    TrappedRWXIntervals.Remove((HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE && SectionSize != 0) ?
                                 FEXCore::WinInvalidation::AlignPageRange(SectionBase, SectionSize, HostPageSize) :
                                 FEXCore::IntervalList<uint64_t>::Interval {SectionBase, SectionBase + SectionSize});
    UpdateHasRWXIntervalsLocked();
    InlineSMCIntervals.Remove({SectionBase, SectionBase + SectionSize});
    ClearSMCFaultTrackerRangeLocked(SectionBase, SectionBase + SectionSize);
    DEPPromotedIntervals.Remove({SectionBase, SectionBase + SectionSize});
    RefusedIntervals.Remove({SectionBase, SectionBase + SectionSize});
    UpdateHasRefusedIntervalsLocked();
    ReadOnlyTableIntervals.Remove({SectionBase, SectionBase + SectionSize});
    UnmappingSection = {SectionBase, SectionBase + SectionSize};
    if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE && SectionSize != 0) {
      const auto HostRange = FEXCore::WinInvalidation::AlignPageRange(SectionBase, SectionSize, HostPageSize);
      if (RWXIntervals.Intersect(HostRange)) {
        InvalidateBase = HostRange.Offset;
        InvalidateSize = HostRange.End - HostRange.Offset;
      }
    }
  }
  InvalidateIntervalInternalLocked(InvalidateBase, InvalidateSize);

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
  auto InvalidateRange = Range;
  if (Free) {
    std::unique_lock Lock(IntervalsLock);
    XIntervals.Remove(Range);
    RWXIntervals.Remove(Range);
    TrappedRWXIntervals.Remove((HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE && Address != 0) ?
                                 FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize) :
                                 Range);
    UpdateHasRWXIntervalsLocked();
    InlineSMCIntervals.Remove(Range);
    ClearSMCFaultTrackerRangeLocked(Range.Offset, Range.End);
    DEPPromotedIntervals.Remove(Range);
    RefusedIntervals.Remove(Range);
    UpdateHasRefusedIntervalsLocked();
    ReadOnlyTableIntervals.Remove(Range);
    if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE && Address != 0) {
      const auto HostRange = FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize);
      if (RWXIntervals.Intersect(HostRange)) {
        InvalidateRange = HostRange;
      }
    }
  }
  InvalidateIntervalInternalLocked(InvalidateRange.Offset, InvalidateRange.End - InvalidateRange.Offset);
}

void InvalidationTracker::InvalidateBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                          uint64_t HostBlockBegin) {
  std::scoped_lock CodeLock(CTX.GetCodeInvalidationMutex());
  fextl::vector<uint64_t> DroppedEntries;
  fextl::vector<uint64_t> DroppedPages;
  const bool Invalidated = CTX.InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
  if (!Invalidated) {
    // Another thread already invalidated this compiled unit (and cleared every thread's caches for it).
    // Only purge the calling thread's own L1/L2 entries so it picks up the replacement without walking
    // all threads or bumping CodeDrops.
    if (CallingThread) {
      std::array<uint64_t, 2> LocalEntries {EntryRIP, FailingRIP};
      const size_t EntryCount = (FailingRIP != EntryRIP) ? 2 : 1;
      std::array<uint64_t, 2> LocalPages {EntryRIP >> 12, FailingRIP >> 12};
      const size_t PageCount = (FailingRIP != EntryRIP && LocalPages[1] != LocalPages[0]) ? 2 : 1;
      CTX.InvalidateThreadCachedBlock(CallingThread, std::span<const uint64_t> {LocalEntries.data(), EntryCount},
                                      std::span<const uint64_t> {LocalPages.data(), PageCount}, true);
    }
    return;
  }

  for (auto Thread : Threads) {
    CTX.InvalidateThreadCachedBlock(Thread.second, DroppedEntries, DroppedPages, Thread.second == CallingThread);
  }
  // Single-page inline-SMC units have ValidateCode at every basic block entry (with CALL terminating
  // blocks and tiny-leaf/retpoline inlining disabled), so neither CallRetStack nor an unlocked L2->L1
  // fill can execute stale guest code. Only bump CodeDrops for multi-page units that may have spanned
  // onto a write-trapped page without ValidateCode.
  if (DroppedPages.size() > 1) {
    CTX.CountCodeDrop();
  }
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
    if (!SMCDetectionDisabled.load(std::memory_order_relaxed) && !RefusedIntervals.Intersect(Range)) {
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

  SmallIntervalList<8> NonInlineSubranges;
  bool SkipInline = false;
  {
    std::shared_lock ILock(IntervalsLock);
    SkipInline = !SMCDetectionDisabled.load(std::memory_order_relaxed) && !RefusedIntervals.Intersect(Range);
    for (uint64_t Cur = Range.Offset; Cur < Range.End;) {
      const auto Sub = FEXCore::WinInvalidation::NextNonInlineInvalidationSubrange(Cur, Range.End, SkipInline, RWXIntervals, InlineSMCIntervals);
      if (Sub.End <= Sub.Start) {
        break;
      }
      if (!Sub.Skip) {
        NonInlineSubranges.PushBack({Sub.Start, Sub.End});
      }
      Cur = Sub.End;
    }
  }

  if (NonInlineSubranges.Empty()) {
    return;
  }

  static constexpr uint64_t MAX_PROMOTE_FLUSH_BYTES = 16 * FEXCore::Utils::FEX_PAGE_SIZE;
  SmallIntervalList<8> InvalidatedSubranges;
  for (const auto& Sub : NonInlineSubranges) {
    if (InvalidateIntervalInternalLocked(Sub.Offset, Sub.End - Sub.Offset) && (Sub.End - Sub.Offset) <= MAX_PROMOTE_FLUSH_BYTES) {
      InvalidatedSubranges.PushBack(Sub);
    }
  }

  // Promote frequently-flushed small RWX ranges to InlineSMCIntervals so subsequent
  // FlushInstructionCache / NotifyMemoryDirty calls hit the lockless fast path above.
  if (!InvalidatedSubranges.Empty()) {
    std::unique_lock ILock(IntervalsLock);
    if (!SMCDetectionDisabled.load(std::memory_order_relaxed)) {
      const uint64_t NowTicks = GetSMCFaultClockTicks();
      const uint64_t WindowTicks = GetSMCFaultWindowTicks();
      if (HostPageSize <= FEXCore::Utils::FEX_PAGE_SIZE) {
        for (const auto& Sub : InvalidatedSubranges) {
          for (uint64_t PageBase = Sub.Offset; PageBase < Sub.End; PageBase += FEXCore::Utils::FEX_PAGE_SIZE) {
            if (RWXIntervals.Query(PageBase).Enclosed && !InlineSMCIntervals.Query(PageBase).Enclosed &&
                SMCFaultTracker.RecordFault(PageBase, NowTicks, WindowTicks)) {
              InlineSMCIntervals.Insert({PageBase, PageBase + FEXCore::Utils::FEX_PAGE_SIZE});
              TrappedRWXIntervals.Remove({PageBase, PageBase + FEXCore::Utils::FEX_PAGE_SIZE});
              const ULONG UntrapProt = GetUntrapProt(PageBase);
              ULONG TmpProt;
              void* TmpAddress = reinterpret_cast<void*>(PageBase);
              SIZE_T TmpSize = FEXCore::Utils::FEX_PAGE_SIZE;
              NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, UntrapProt, &TmpProt);
            }
          }
        }
      } else {
        uint64_t LastHostBase = std::numeric_limits<uint64_t>::max();
        for (const auto& Sub : InvalidatedSubranges) {
          const auto HostSpan = FEXCore::WinInvalidation::AlignPageRange(Sub.Offset, Sub.End - Sub.Offset, HostPageSize);
          for (uint64_t HostBase = HostSpan.Offset; HostBase < HostSpan.End;) {
            const uint64_t HostEnd = FEXCore::WinInvalidation::SaturatingRangeEnd(HostBase, HostPageSize);
            if (HostBase != LastHostBase) {
              LastHostBase = HostBase;
              const FEXCore::IntervalList<uint64_t>::Interval HostPage {HostBase, HostEnd};
              if (RWXIntervals.Intersect(HostPage) && !InlineSMCIntervals.Intersect(HostPage) &&
                  SMCFaultTracker.RecordFault(HostBase, NowTicks, WindowTicks)) {
                // Invalidate all sibling 4 KiB sub-pages on this host page before restoring PROT_WRITE.
                InvalidateIntervalInternalLocked(HostBase, HostEnd - HostBase);
                PromoteHostPageToInlineSMCLocked(HostBase, HostEnd);
                TrappedRWXIntervals.Remove({HostBase, HostEnd});
                UntrapHostPageRWXLocked(HostBase, HostEnd);
              }
            }
            if (HostEnd <= HostBase) {
              break;
            }
            HostBase = HostEnd;
          }
        }
      }
    }
  }
}

void InvalidationTracker::ReprotectRWXIntervals(uint64_t Address, uint64_t Size) {
  // The decoder protects a page before it reads it, so before it asks whether the page is executable. If this is the first code of a
  // view, its writable pages have to be learnt now. They would stay unprotected otherwise, and writes to this code go unnoticed.
  // Combine the XIntervals check and non-RWX short-circuit under a single shared_lock so normal
  // .text decodes do not acquire IntervalsLock twice when HasRWXIntervals is true.
  bool Known = false;
  bool SkipProtect = false;
  {
    std::shared_lock Lock(IntervalsLock);
    Known = XIntervals.Query(Address).Enclosed;
    if (Known) {
      if (Size == 0 || SMCDetectionDisabled.load(std::memory_order_relaxed) || !HasRWXIntervals.load(std::memory_order_relaxed)) {
        SkipProtect = true;
      } else {
        SkipProtect = FEXCore::WinInvalidation::IsRangeAlreadyTrappedForSMC(Address, Size, HostPageSize, RWXIntervals, InlineSMCIntervals,
                                                                            TrappedRWXIntervals);
      }
    }
  }
  if (SkipProtect) {
    return;
  }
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
    const auto FaultHostRange = FEXCore::WinInvalidation::ComputeHostAlignedFaultRange(FaultAddress, HostPageSize);
    const uint64_t FaultHostBase = FaultHostRange.Offset;
    const uint64_t FaultHostEnd = FaultHostRange.End;
    std::scoped_lock Lock(CTX.GetCodeInvalidationMutex());

    bool AlreadyInlineSMC = false;
    {
      std::shared_lock ILock(IntervalsLock);
      if (!RWXIntervals.Query(FaultAddress).Enclosed) {
        return false;
      }
      AlreadyInlineSMC = !SMCDetectionDisabled.load(std::memory_order_relaxed) &&
                         (HostPageSize <= FEXCore::Utils::FEX_PAGE_SIZE ? InlineSMCIntervals.Query(FaultHostBase).Enclosed :
                                                                          InlineSMCIntervals.Intersect(FaultHostRange));
    }

    // Invalidate the full enclosing host page: Wine ORs per-4 KiB sub-page protections when
    // calling host mprotect(), so restoring write access on FaultAddress restores PROT_WRITE
    // across all sibling 4 KiB sub-pages in [FaultHostBase, FaultHostEnd).
    // If another thread already promoted and untrapped FaultHostRange while our fault was in flight,
    // every compiled block on FaultHostRange already runs inline ValidateCode: skip wiping them.
    const bool Invalidated = AlreadyInlineSMC ? false : InvalidateIntervalInternalLocked(FaultHostBase, FaultHostEnd - FaultHostBase);

    const auto UntrapLocked = [&]() {
      // Invalidate, then unprotect the faulting page with both CodeInvalidationMutex and IntervalsLock
      // held so concurrent VirtualProtect/VirtualFree or DEP changes cannot race with NtProtectVirtualMemory.
      if (HostPageSize <= FEXCore::Utils::FEX_PAGE_SIZE) {
        const ULONG UntrapProt = GetUntrapProt(FaultAddress);
        ULONG TmpProt;
        void* TmpAddress = reinterpret_cast<void*>(FaultAddress);
        SIZE_T TmpSize = 1;
        NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, UntrapProt, &TmpProt);
      } else {
        UntrapHostPageRWXLocked(FaultHostBase, FaultHostEnd);
      }
    };

    if (!Invalidated) {
      // No interval-list or fault-tracker mutation needed when already untrapped (e.g., already
      // inline-SMC): shared_lock still excludes VirtualProtect/VirtualFree/DEP writers while
      // allowing concurrent decoder readers. If the page is tracked in TrappedRWXIntervals, take
      // unique_lock to clear it atomically with UntrapLocked().
      bool NeedsClearTrapped = false;
      {
        std::shared_lock ILock(IntervalsLock);
        if (!RWXIntervals.Query(FaultAddress).Enclosed) {
          return false;
        }
        if (TrappedRWXIntervals.Intersect(FaultHostRange)) {
          NeedsClearTrapped = true;
        } else {
          UntrapLocked();
        }
      }
      if (NeedsClearTrapped) {
        std::unique_lock ILock(IntervalsLock);
        if (!RWXIntervals.Query(FaultAddress).Enclosed) {
          return false;
        }
        TrappedRWXIntervals.Remove(FaultHostRange);
        UntrapLocked();
      }
    } else {
      std::unique_lock ILock(IntervalsLock);
      if (!RWXIntervals.Query(FaultAddress).Enclosed) {
        return false;
      }

      if (!SMCDetectionDisabled.load(std::memory_order_relaxed) && !InlineSMCIntervals.Intersect(FaultHostRange)) {
        const uint64_t NowTicks = GetSMCFaultClockTicks();
        const uint64_t WindowTicks = GetSMCFaultWindowTicks();
        if (SMCFaultTracker.RecordFault(FaultHostBase, NowTicks, WindowTicks)) {
          if (HostPageSize <= FEXCore::Utils::FEX_PAGE_SIZE) {
            InlineSMCIntervals.Insert(FaultHostRange);
          } else {
            PromoteHostPageToInlineSMCLocked(FaultHostBase, FaultHostEnd);
          }
        }
      }

      TrappedRWXIntervals.Remove(FaultHostRange);
      UntrapLocked();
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
    UpdateHasRefusedIntervalsLocked();
  }
  return {};
}

bool InvalidationTracker::HandleStaleExecuteFault(FEXCore::Core::CpuStateFrame* Frame) {
  auto& Fault = Frame->SynchronousFaultData;
  if (!Fault.FaultToTopAndGeneratedException || Fault.Signal != FEXCore::Core::FAULT_SIGSEGV || Fault.TrapNo != FEXCore::X86State::X86_TRAPNO_PF) {
    return false;
  }

  if (!HasRefusedIntervals.load(std::memory_order_acquire)) {
    return false;
  }

  // The first byte that the decoder was refused, and so in the page that QueryExecutableRange remembered.
  const auto Page = (Fault.FaultAddress ? Fault.FaultAddress : Frame->State.rip) & FEXCore::Utils::FEX_PAGE_MASK;
  {
    // Most of these faults are right: reject under shared_lock before taking exclusive IntervalsLock.
    std::shared_lock Lock(IntervalsLock);
    if (!RefusedIntervals.Query(Page).Enclosed) {
      return false;
    }
  }
  {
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
    UpdateHasRefusedIntervalsLocked();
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
  if (RWXIntervals.Empty() && InlineSMCIntervals.Empty()) {
    return {XResult.Interval.Offset, XResult.Interval.End - XResult.Interval.Offset, false, false};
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
  const auto Clipped = FEXCore::WinInvalidation::ClipExecutableRangeForSMC(Address, Range.Base, Range.Base + Range.Size, Range.Writable,
                                                                           SMCDetectionDisabled.load(std::memory_order_relaxed),
                                                                           HostPageSize, RWXIntervals, InlineSMCIntervals);
  return {Clipped.Base, Clipped.Size, Clipped.Writable, Clipped.NeedsInlineSMCChecks};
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
  SMCDetectionDisabled.store(true, std::memory_order_release);
  TrappedRWXIntervals.Clear();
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
  if (DEPDisabled.load(std::memory_order_relaxed) && DEPPromotedIntervals.Query(Address).Enclosed) {
    return PAGE_READONLY;
  }
  return PAGE_EXECUTE_READ;
}

ULONG InvalidationTracker::GetUntrapProt(uint64_t Address) const {
  if (DEPDisabled.load(std::memory_order_relaxed) && DEPPromotedIntervals.Query(Address).Enclosed) {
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
  if (Size == 0 || SMCDetectionDisabled.load(std::memory_order_acquire) || !HasRWXIntervals.load(std::memory_order_acquire)) {
    return false;
  }

  const auto End = FEXCore::WinInvalidation::SaturatingRangeEnd(Address, Size);

  if (!ForWriteLocked) {
    // Fast shared-lock check: if the range does not overlap RWX or every trappable page is
    // already write-trapped in TrappedRWXIntervals, avoid exclusive IntervalsLock and
    // NtProtectVirtualMemory completely.
    {
      std::shared_lock Lock(IntervalsLock);
      if (SMCDetectionDisabled.load(std::memory_order_relaxed)) {
        return false;
      }
      const auto CheckRange = HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE ?
                                FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize) :
                                FEXCore::WinInvalidation::AlignPageRange(Address, Size, FEXCore::Utils::FEX_PAGE_SIZE);
      if (CheckRange.Offset == CheckRange.End || !RWXIntervals.Intersect(CheckRange)) {
        return false;
      }
      if (FEXCore::WinInvalidation::IsRangeAlreadyTrappedForSMC(Address, Size, HostPageSize, RWXIntervals, InlineSMCIntervals, TrappedRWXIntervals)) {
        return true;
      }
    }

    std::unique_lock Lock(IntervalsLock);
    if (SMCDetectionDisabled.load(std::memory_order_relaxed)) {
      return false;
    }

    if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE) {
      const auto HostRange = FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize);
      if (HostRange.Offset == HostRange.End || !RWXIntervals.Intersect(HostRange)) {
        return false;
      }

      // On > 4 KiB hosts, Wine computes host mprotect() permissions as the bitwise OR of all
      // 4 KiB sub-pages in each host page. Trap complete RWX host pages together so Linux
      // actually drops PROT_WRITE; partial host pages (e.g. RWX adjacent to RW data) are
      // skipped here and validated inline via ClipExecutableRangeForSMC.
      bool HitRWXInterval = false;
      for (uint64_t Cur = HostRange.Offset; Cur < HostRange.End;) {
        const auto TrapRange = FEXCore::WinInvalidation::NextTrappableRWXRange(Cur, HostRange.End, HostPageSize, RWXIntervals);
        if (TrapRange.Offset >= TrapRange.End) {
          break;
        }
        HitRWXInterval = true;
        for (uint64_t ProtAddress = TrapRange.Offset; ProtAddress < TrapRange.End;) {
          const auto Sub = FEXCore::WinInvalidation::NextRWXProtectSubrange(ProtAddress, TrapRange.End, true, DEPDisabled,
                                                                            InlineSMCIntervals, DEPPromotedIntervals, HostPageSize);
          if (Sub.End <= Sub.Start) {
            break;
          }
          if (!Sub.Skip) {
            for (uint64_t TrapPos = Sub.Start; TrapPos < Sub.End;) {
              const auto Untrapped = FEXCore::WinInvalidation::NextUntrappedSubrange(TrapPos, Sub.End, TrappedRWXIntervals);
              if (Untrapped.Offset >= Untrapped.End) {
                break;
              }
              void* TmpAddress = reinterpret_cast<void*>(Untrapped.Offset);
              SIZE_T TmpSize = static_cast<SIZE_T>(Untrapped.End - Untrapped.Offset);
              ULONG TmpProt;
              const ULONG TargetProt = Sub.IsDEPPromoted ? PAGE_READONLY : PAGE_EXECUTE_READ;
              if (NT_SUCCESS(NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, TargetProt, &TmpProt))) {
                TrappedRWXIntervals.Insert(Untrapped);
              } else {
                // Ensure no partial host page remains marked trapped if a DEP-split sibling failed.
                TrappedRWXIntervals.Remove(
                  FEXCore::WinInvalidation::AlignPageRange(Untrapped.Offset, Untrapped.End - Untrapped.Offset, HostPageSize));
              }
              TrapPos = Untrapped.End;
            }
          }
          ProtAddress = Sub.End;
        }
        Cur = TrapRange.End;
      }
      return HitRWXInterval;
    }

    const auto Aligned = FEXCore::WinInvalidation::AlignPageRange(Address, Size, FEXCore::Utils::FEX_PAGE_SIZE);
    if (Aligned.Offset == Aligned.End) {
      return false;
    }

    bool HitRWXInterval = false;
    uint64_t Cur = Aligned.Offset;
    while (Cur < Aligned.End) {
      const auto Query = RWXIntervals.Query(Cur);
      if (Query.Enclosed) {
        HitRWXInterval = true;
        const auto IntervalEnd = std::min(Aligned.End, FEXCore::WinInvalidation::SaturatingRangeEnd(Cur, Query.Size));
        for (auto ProtAddress = Cur; ProtAddress < IntervalEnd;) {
          const auto Sub = FEXCore::WinInvalidation::NextRWXProtectSubrange(ProtAddress, IntervalEnd, true, DEPDisabled, InlineSMCIntervals,
                                                                            DEPPromotedIntervals);
          if (Sub.End <= Sub.Start) {
            break;
          }
          if (!Sub.Skip) {
            for (uint64_t TrapPos = Sub.Start; TrapPos < Sub.End;) {
              const auto Untrapped = FEXCore::WinInvalidation::NextUntrappedSubrange(TrapPos, Sub.End, TrappedRWXIntervals);
              if (Untrapped.Offset >= Untrapped.End) {
                break;
              }
              void* TmpAddress = reinterpret_cast<void*>(Untrapped.Offset);
              SIZE_T TmpSize = static_cast<SIZE_T>(Untrapped.End - Untrapped.Offset);
              ULONG TmpProt;
              const ULONG TargetProt = Sub.IsDEPPromoted ? PAGE_READONLY : PAGE_EXECUTE_READ;
              if (NT_SUCCESS(NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, TargetProt, &TmpProt))) {
                TrappedRWXIntervals.Insert(Untrapped);
              }
              TrapPos = Untrapped.End;
            }
          }
          ProtAddress = Sub.End;
        }
      } else if (!Query.Size) {
        break;
      }

      if (!Query.Size || Query.Size >= Aligned.End - Cur) {
        break;
      }
      Cur += Query.Size;
    }
    return HitRWXInterval;
  }

  // ForWriteLocked == true: untrap for an untracked write (e.g. NtReadFile).
  // Reject non-RWX buffers under shared_lock before taking unique_lock.
  {
    std::shared_lock Lock(IntervalsLock);
    if (SMCDetectionDisabled.load(std::memory_order_relaxed) || !RWXIntervals.Intersect({Address, End})) {
      return false;
    }
  }

  std::unique_lock Lock(IntervalsLock);
  if (SMCDetectionDisabled.load(std::memory_order_relaxed) || !RWXIntervals.Intersect({Address, End})) {
    return false;
  }

  if (HostPageSize > FEXCore::Utils::FEX_PAGE_SIZE) {
    const auto HostRange = FEXCore::WinInvalidation::AlignPageRange(Address, Size, HostPageSize);
    if (HostRange.Offset == HostRange.End) {
      return false;
    }
    TrappedRWXIntervals.Remove(HostRange);
    InvalidateIntervalInternalLocked(HostRange.Offset, HostRange.End - HostRange.Offset);
    for (uint64_t Cur = HostRange.Offset; Cur < HostRange.End;) {
      const auto Query = RWXIntervals.Query(Cur);
      if (Query.Enclosed) {
        const uint64_t IntervalEnd = std::min(HostRange.End, FEXCore::WinInvalidation::SaturatingRangeEnd(Cur, Query.Size));
        for (uint64_t ProtAddress = Cur; ProtAddress < IntervalEnd;) {
          const auto Sub = FEXCore::WinInvalidation::NextRWXProtectSubrange(ProtAddress, IntervalEnd, false, DEPDisabled,
                                                                            InlineSMCIntervals, DEPPromotedIntervals);
          if (Sub.End <= Sub.Start) {
            break;
          }
          void* TmpAddress = reinterpret_cast<void*>(Sub.Start);
          SIZE_T TmpSize = static_cast<SIZE_T>(Sub.End - Sub.Start);
          ULONG TmpProt;
          const ULONG TargetProt = Sub.IsDEPPromoted ? PAGE_READWRITE : PAGE_EXECUTE_READWRITE;
          NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, TargetProt, &TmpProt);
          ProtAddress = Sub.End;
        }
      } else if (!Query.Size) {
        break;
      }
      if (!Query.Size || Query.Size >= HostRange.End - Cur) {
        break;
      }
      Cur += Query.Size;
    }
    return true;
  }

  TrappedRWXIntervals.Remove(FEXCore::WinInvalidation::AlignPageRange(Address, Size, FEXCore::Utils::FEX_PAGE_SIZE));
  bool HitRWXInterval = false;
  while (Address < End) {
    const auto Query = RWXIntervals.Query(Address);
    if (Query.Enclosed) {
      if (!HitRWXInterval) {
        // If we are protecting as writable, then the entire range must be invalidated before any protections are
        // applied and the invalidation mutex must be locked throughout.
        // Do this lazily only when an RWX region is actually hit.
        // NOTE: This assumes CodeInvalidationMutex is locked by the caller
        InvalidateIntervalInternalLocked(Address, End - Address);
        HitRWXInterval = true;
      }
      const auto IntervalEnd = std::min(End, FEXCore::WinInvalidation::SaturatingRangeEnd(Address, Query.Size));
      for (auto ProtAddress = Address; ProtAddress < IntervalEnd;) {
        // Split at DEPPromotedIntervals boundaries so coalesced RWX + DEP-promoted intervals receive
        // their respective protections.
        const auto Sub = FEXCore::WinInvalidation::NextRWXProtectSubrange(ProtAddress, IntervalEnd, false, DEPDisabled, InlineSMCIntervals,
                                                                          DEPPromotedIntervals);
        if (Sub.End <= Sub.Start) {
          break;
        }
        void* TmpAddress = reinterpret_cast<void*>(Sub.Start);
        SIZE_T TmpSize = static_cast<SIZE_T>(Sub.End - Sub.Start);
        ULONG TmpProt;
        const ULONG TargetProt = Sub.IsDEPPromoted ? PAGE_READWRITE : PAGE_EXECUTE_READWRITE;
        NtProtectVirtualMemory(NtCurrentProcess(), &TmpAddress, &TmpSize, TargetProt, &TmpProt);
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
