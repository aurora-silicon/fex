// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace FEX::Windows::ARM64EC {

// Wine's ARM64 KiUserExceptionDispatcher stack layout (dlls/ntdll/unix/signal_arm64.c):
//   0x000: ARM64_NT_CONTEXT (0x390 bytes)
//   0x390: CONTEXT_EX       (0x020 bytes)
//   0x3b0: EXCEPTION_RECORD (0x098 bytes)
//   0x448: uint64_t align   (0x008 bytes)
//   0x450: uint64_t sp      (0x008 bytes)
//   0x458: uint64_t pc      (0x008 bytes)
//   0x460: uint64_t redzone[2] (0x010 bytes)
//   total: 0x470 bytes
inline constexpr size_t WineExcStackLayoutSize = 0x470;
inline constexpr size_t WineExcStackContextExOffset = 0x390;
inline constexpr size_t WineExcStackRecOffset = 0x3b0;
inline constexpr size_t WineExcStackSpOffset = 0x450;
inline constexpr size_t WineExcStackPcOffset = 0x458;
inline constexpr size_t WineExcStackRedzoneOffset = 0x460;

// Require at least 8 KiB of already-committed guest stack headroom below the constructed
// exception frame so KiUserExceptionDispatcher (0x670 xcontext + prepare_exception_arm64ec +
// dispatch_exception) never crosses TEB->Tib.StackLimit into a guard page.
inline constexpr size_t MinDirectDispatchStackHeadroom = 0x2000;

struct DirectDispatchStackCheck {
  bool Allowed {};
  uint64_t TargetSp {};
};

inline constexpr DirectDispatchStackCheck CheckDirectDispatchGuestException(bool FirstChance, bool IsWine, bool HasKiUserExceptionDispatcher,
                                                                            bool BeingDebugged, uint32_t SuspendDoorbell, uint64_t GuestSp,
                                                                            uint64_t StackLimit, uint64_t StackBase) noexcept {
  if (!FirstChance || !IsWine || !HasKiUserExceptionDispatcher || BeingDebugged || SuspendDoorbell != 0) [[unlikely]] {
    return {};
  }
  if (StackBase <= StackLimit || GuestSp > StackBase) [[unlikely]] {
    return {};
  }
  constexpr uint64_t MinRequiredBytes = WineExcStackLayoutSize + MinDirectDispatchStackHeadroom;
  const uint64_t AlignedSp = GuestSp & ~uint64_t {15};
  if (AlignedSp < StackLimit || (AlignedSp - StackLimit) < MinRequiredBytes) [[unlikely]] {
    return {};
  }
  return {true, AlignedSp - WineExcStackLayoutSize};
}

// Mirrors Wine's context_init_empty_xstate(&stack->context, stack->redzone).
template<typename ContextExT>
inline constexpr void InitWineEmptyXState(ContextExT& ContextEx, uint32_t ContextSize, int32_t RedzoneOffsetFromContextEx) noexcept {
  ContextEx.Legacy.Length = ContextSize;
  ContextEx.Legacy.Offset = -static_cast<int32_t>(ContextSize);
  ContextEx.XState.Length = 0;
  ContextEx.XState.Offset = RedzoneOffsetFromContextEx;
  ContextEx.All.Length = ContextSize + static_cast<uint32_t>(RedzoneOffsetFromContextEx);
  ContextEx.All.Offset = -static_cast<int32_t>(ContextSize);
}

// Tracks an already-consistent guest exception directly dispatched to KiUserExceptionDispatcher
// so ResetToConsistentState can skip redundant JIT/CodeBuffer/Invalidation scans when Wine
// calls back from prepare_exception_arm64ec for the exact same guest exception.
struct PendingConsistentExceptionState {
  uint64_t Pc {};
  uint64_t Sp {};
  uint32_t ExceptionCode {};
  bool Active {};

  constexpr void Arm(uint64_t GuestPc, uint64_t GuestSp, uint32_t Code) noexcept {
    Pc = GuestPc;
    Sp = GuestSp;
    ExceptionCode = Code;
    Active = true;
  }

  constexpr void Clear() noexcept {
    Active = false;
  }

  // Always disarms on entry so an intervening nested host exception cannot leave stale state.
  constexpr bool ConsumeIfMatch(uint64_t NativePc, uint64_t NativeSp, uint32_t Code) noexcept {
    if (!Active) [[unlikely]] {
      return false;
    }
    Active = false;
    return ((Pc ^ NativePc) | (Sp ^ NativeSp) | static_cast<uint64_t>(ExceptionCode ^ Code)) == 0;
  }
};

} // namespace FEX::Windows::ARM64EC
