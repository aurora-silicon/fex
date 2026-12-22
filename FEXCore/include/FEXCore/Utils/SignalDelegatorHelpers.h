// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/MathUtils.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <signal.h>
#include <sys/mman.h>

#ifndef SS_AUTODISARM
#define SS_AUTODISARM (1U << 31)
#endif

namespace FEXCore::Utils::SignalDelegatorHelpers {

// Linux signal numbers are 1..MAX_SIGNALS (signal 0 and negative values are invalid).
[[nodiscard]]
inline constexpr bool IsValidGuestSignal(int Signal, int MaxSignals) {
  return Signal >= 1 && Signal <= MaxSignals;
}

// Linux rt_sigpending / rt_sigsuspend / rt_sigtimedwait / signalfd4 require sigsetsize == sizeof(uint64_t).
[[nodiscard]]
inline constexpr bool IsValidGuestSigSetSize(size_t SigSetSize) {
  return SigSetSize == sizeof(uint64_t);
}

[[nodiscard]]
inline bool IsValidMmapPtr(const void* Ptr) {
  return Ptr != nullptr && Ptr != MAP_FAILED;
}

struct HostAltStackLayout {
  size_t GuardSize;
  size_t TotalSize;
};

// Compute host-page-aligned altstack sizing and guard page size (supports 4 KiB / 16 KiB / 64 KiB hosts).
[[nodiscard]]
inline constexpr HostAltStackLayout ComputeHostAltStackLayout(size_t HostSigStkSz, size_t HostPageSize) {
  const size_t PageSize = HostPageSize ? HostPageSize : 4096;
  const size_t GuardSize = PageSize;
  const size_t MinTotal = GuardSize * 2;
  const size_t Desired = (HostSigStkSz <= (std::numeric_limits<size_t>::max() / 16)) ? (HostSigStkSz * 16) : MinTotal;
  const size_t TotalSize = FEXCore::AlignUp(std::max(Desired, MinTotal), PageSize);
  return {
    .GuardSize = GuardSize,
    .TotalSize = TotalSize,
  };
}

// Overflow-safe check matching Linux on_sig_stack(sp): sp > ss_sp && sp - ss_sp <= ss_size.
[[nodiscard]]
inline bool IsOnGuestAltStack(uint64_t GuestSP, const stack_t& AltStack) {
  if ((AltStack.ss_flags & SS_DISABLE) != 0 || AltStack.ss_size == 0) {
    return false;
  }
  const uint64_t Base = reinterpret_cast<uint64_t>(AltStack.ss_sp);
  return GuestSP > Base && (GuestSP - Base) <= AltStack.ss_size;
}

// Format guest altstack status for sigaltstack(old_ss) and ucontext.uc_stack.
// Mirrors Linux sas_ss_flags(sp) | current->sas_ss_flags:
// - Disabled altstack -> SS_DISABLE
// - Enabled altstack while currently on it -> SS_ONSTACK | (ss_flags & SS_AUTODISARM)
// - Enabled altstack while not currently on it -> (ss_flags & SS_AUTODISARM) (never SS_DISABLE)
[[nodiscard]]
inline stack_t FormatGuestAltStackStatus(const stack_t& Current, uint64_t GuestSP) {
  stack_t Out {};
  Out.ss_sp = Current.ss_sp;
  Out.ss_size = Current.ss_size;
  if ((Current.ss_flags & SS_DISABLE) != 0 || Current.ss_size == 0) {
    Out.ss_sp = nullptr;
    Out.ss_size = 0;
    Out.ss_flags = SS_DISABLE;
  } else {
    const int AutoDisarm = Current.ss_flags & static_cast<int>(SS_AUTODISARM);
    Out.ss_flags = (IsOnGuestAltStack(GuestSP, Current) ? SS_ONSTACK : 0) | AutoDisarm;
  }
  return Out;
}

inline void DisarmGuestAltStack(stack_t& AltStack) {
  AltStack.ss_sp = nullptr;
  AltStack.ss_size = 0;
  AltStack.ss_flags = SS_DISABLE;
}

// Validate and apply Linux sigaltstack(2) semantics:
// - Does not modify *OldSS when validation fails.
// - Rejects unknown flags, SS_DISABLE combined with SS_ONSTACK/SS_AUTODISARM,
//   changes while executing on the active altstack (-EPERM), and sizes below MinSigStkSz (-ENOMEM).
// - Clears ss_sp/ss_size when SS_DISABLE is set.
[[nodiscard]]
inline int64_t UpdateGuestSigAltStack(stack_t& Current, uint64_t GuestSP, const stack_t* NewSS, stack_t* OldSS, size_t MinSigStkSz) {
  const bool UsingAltStack = IsOnGuestAltStack(GuestSP, Current);
  const stack_t SavedOld = FormatGuestAltStackStatus(Current, GuestSP);

  if (NewSS) {
    if (UsingAltStack) {
      return -EPERM;
    }

    const uint32_t RawFlags = static_cast<uint32_t>(NewSS->ss_flags);
    const uint32_t AutoDisarm = RawFlags & static_cast<uint32_t>(SS_AUTODISARM);
    const uint32_t Mode = RawFlags & ~static_cast<uint32_t>(SS_AUTODISARM);

    if (Mode == static_cast<uint32_t>(SS_DISABLE)) {
      DisarmGuestAltStack(Current);
    } else if (Mode == 0 || Mode == static_cast<uint32_t>(SS_ONSTACK)) {
      if (NewSS->ss_size < MinSigStkSz) {
        return -ENOMEM;
      }
      const uint64_t Base = reinterpret_cast<uint64_t>(NewSS->ss_sp);
      if (std::numeric_limits<uint64_t>::max() - Base < NewSS->ss_size) {
        return -ENOMEM;
      }
      Current.ss_sp = NewSS->ss_sp;
      Current.ss_size = NewSS->ss_size;
      Current.ss_flags = static_cast<int>(AutoDisarm);
    } else {
      return -EINVAL;
    }
  }

  if (OldSS) {
    *OldSS = SavedOld;
  }

  return 0;
}

// Verify that an xstate buffer actually carries valid AVX YMMH state before reading past legacy _libc_fpstate.
[[nodiscard]]
inline constexpr bool HasValidAvxXState(bool SupportsAVX, uint32_t SwReservedMagic1, uint64_t SwReservedXFeatures, uint32_t ExpectedMagic1,
                                        uint64_t FeatureYmm) {
  return SupportsAVX && SwReservedMagic1 == ExpectedMagic1 && (SwReservedXFeatures & FeatureYmm) != 0;
}

} // namespace FEXCore::Utils::SignalDelegatorHelpers
