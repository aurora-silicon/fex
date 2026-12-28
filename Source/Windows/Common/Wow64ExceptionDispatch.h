// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace FEX::Windows {

// Exact 32-bit i386 context flags and Wine WOW64 user exception frame geometry
// (see wine dlls/wow64/syscall.c:call_user_exception_dispatcher and dlls/ntdll/exception.c).
inline constexpr uint32_t Wow64ContextAllFlags = 0x0001'003FU;
inline constexpr uint32_t Wow64GuestExceptionEFlagsMask = ~(0x100U | 0x400U | 0x40000U); // Clear TF, DF, AC
inline constexpr uint32_t Wow64ExceptionBreakpointCode = 0x8000'0003U;
inline constexpr uint32_t Wow64ExceptionNoncontinuableFlag = 0x1U;
inline constexpr uint32_t Wow64MaxExceptionParameters = 15U;

inline constexpr uint32_t Wow64ExcContextOffset = 0x58U;
inline constexpr uint32_t Wow64ExcContextSize = 0x2CCU;
inline constexpr uint32_t Wow64ExcContextExSize = 0x18U;
// Wine RtlGetExtendedContextLength(CONTEXT_I386_ALL) = sizeof(I386_CONTEXT) + sizeof(CONTEXT_EX) + 3.
inline constexpr uint32_t Wow64ExcExtendedContextLength = Wow64ExcContextSize + Wow64ExcContextExSize + 3U;
inline constexpr uint32_t Wow64ExcFrameReserve = Wow64ExcContextOffset + Wow64ExcExtendedContextLength;
inline constexpr uint32_t Wow64ExcLayoutSize = Wow64ExcContextOffset + Wow64ExcContextSize + Wow64ExcContextExSize;
// Require at least 8 KiB of already-committed guest stack below the exception frame so
// direct user-mode dispatch never touches an uncommitted guard page.
inline constexpr uint32_t Wow64ExcMinStackHeadroom = 0x2000U;

struct WineContextChunk32 {
  int32_t Offset;
  uint32_t Length;
};

struct WineContextEx32 {
  WineContextChunk32 All;
  WineContextChunk32 Legacy;
  WineContextChunk32 XState;
};

struct WineExceptionRecord32 {
  uint32_t ExceptionCode;
  uint32_t ExceptionFlags;
  uint32_t ExceptionRecord;
  uint32_t ExceptionAddress;
  uint32_t NumberParameters;
  uint32_t ExceptionInformation[Wow64MaxExceptionParameters];
};

static_assert(sizeof(WineContextChunk32) == 0x8);
static_assert(sizeof(WineContextEx32) == Wow64ExcContextExSize);
static_assert(sizeof(WineExceptionRecord32) == 0x50);

template<typename Wow64ContextT>
struct WineWow64ExcStackLayout {
  uint32_t RecPtr;
  uint32_t ContextPtr;
  WineExceptionRecord32 Rec;
  Wow64ContextT Context;
  WineContextEx32 ContextEx;
};

// Matches Wine ntdll RtlInitializeExtendedContext2() for CONTEXT_I386_ALL (without CONTEXT_I386_XSTATE).
inline constexpr void InitWineWow64EmptyXState(WineContextEx32& ContextEx) noexcept {
  constexpr int32_t CtxSize = static_cast<int32_t>(Wow64ExcContextSize);
  ContextEx.All.Offset = -CtxSize;
  ContextEx.All.Length = Wow64ExcContextSize + Wow64ExcContextExSize;
  ContextEx.Legacy.Offset = -CtxSize;
  ContextEx.Legacy.Length = Wow64ExcContextSize;
  ContextEx.XState.Offset = 25;
  ContextEx.XState.Length = 0;
}

struct DirectWow64ExceptionDispatchParams {
  bool FirstChance {};
  bool IsWine {};
  bool BeingDebugged {};
  bool HasNestedExceptionRecord {};
  bool CanonicalDispatcherFrame {};
  uint32_t KiUserExceptionDispatcher32 {};
  uint32_t SuspendDoorbell {};
  uint32_t ExceptionFlags {};
  uint32_t NumberParameters {};
  uint16_t SegSs {};
  uint16_t DefaultSs32 {};
  uint32_t GuestEsp {};
  uint32_t StackBase {};
  uint32_t StackLimit {};
};

struct DirectWow64ExceptionDispatchDecision {
  bool Allowed {};
  uint32_t TargetEsp {};
};

inline constexpr DirectWow64ExceptionDispatchDecision CheckDirectDispatchWow64GuestException(const DirectWow64ExceptionDispatchParams& P) noexcept {
  if (!P.FirstChance || !P.IsWine || P.BeingDebugged || P.HasNestedExceptionRecord || !P.CanonicalDispatcherFrame) [[unlikely]] {
    return {};
  }
  if (P.KiUserExceptionDispatcher32 == 0 || P.SuspendDoorbell != 0) [[unlikely]] {
    return {};
  }
  if ((P.ExceptionFlags & Wow64ExceptionNoncontinuableFlag) != 0 || P.NumberParameters > Wow64MaxExceptionParameters) [[unlikely]] {
    return {};
  }
  if (P.DefaultSs32 == 0 || P.SegSs != P.DefaultSs32) [[unlikely]] {
    return {};
  }
  if (P.StackBase <= P.StackLimit || P.GuestEsp > P.StackBase || P.GuestEsp <= P.StackLimit) [[unlikely]] {
    return {};
  }
  constexpr uint32_t MinRequiredBytes = Wow64ExcFrameReserve + Wow64ExcMinStackHeadroom;
  if ((P.GuestEsp - P.StackLimit) < MinRequiredBytes) [[unlikely]] {
    return {};
  }

  // Since GuestEsp - StackLimit >= Wow64ExcFrameReserve + Wow64ExcMinStackHeadroom (0x2000),
  // aligning TargetEsp down by at most 3 bytes guarantees TargetEsp >= StackLimit.
  const uint32_t TargetEsp = (P.GuestEsp - Wow64ExcFrameReserve) & ~3U;
  if ((TargetEsp - P.StackLimit) < Wow64ExcMinStackHeadroom) [[unlikely]] {
    return {};
  }

  return {
    .Allowed = true,
    .TargetEsp = TargetEsp,
  };
}

// Per-thread cached WOW64 context/TEB/segment metadata to avoid redundant
// RtlWow64GetCurrentCpuArea() calls and GDT repacking on syscall/unixcall boundaries.
struct Wow64ThreadContextCache {
  static constexpr uint16_t InvalidSelector = 0xFFFFU;

  void* WowContext {};
  uint64_t WowTEB {};
  uint16_t CachedFsSelector {InvalidSelector};
  uint16_t DefaultSs32 {};

  [[nodiscard]]
  constexpr bool ShouldRebuildFsGdt(uint16_t SegFs, uint64_t CurrentFsCached) const noexcept {
    return WowTEB == 0 || CachedFsSelector == InvalidSelector || SegFs != CachedFsSelector || CurrentFsCached != WowTEB;
  }

  constexpr void RecordFsGdt(uint16_t SegFs) noexcept {
    CachedFsSelector = SegFs;
  }
};

} // namespace FEX::Windows
