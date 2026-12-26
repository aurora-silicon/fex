// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <type_traits>

namespace FEX::Windows::ARM64EC {
// FPCR bit 1 (AH) and bit 2 (NEP) belong to FEX's internal FEAT_AFP mode.
// Bit 0 (FIZ) mirrors guest MXCSR.DAZ and is preserved across native/EC transitions.
inline constexpr uint32_t FPCR_AFP_MASK = (1U << 2) | (1U << 1);

inline constexpr uint32_t ClearAFPBits(uint32_t FPCR) {
  return FPCR & ~FPCR_AFP_MASK;
}

// Clear FEX's internal FPCR.NEP|AH bits and lazy tracking flag when leaving JIT/dispatcher
// execution (inline SMC redirect, suspend trap, guest exception rethrow, or unexpected JIT fault).
// Must NOT be called on pass-through native exceptions (!IsJIT && !IsDispatcherAddress).
template<typename FPCRType>
inline void ClearLazyAFPStateOnJITExit(FPCRType& FPCR, uint8_t& AFPActive) {
  static_assert(std::is_unsigned_v<FPCRType> && sizeof(FPCRType) >= sizeof(uint32_t));
  FPCR &= ~static_cast<FPCRType>(FPCR_AFP_MASK);
  AFPActive = 0;
}

// Unhandled exceptions exiting ResetToConsistentStateImpl should only clear FEX's internal
// FPCR.NEP|AH bits and AFPActive when the fault originated in JIT or dispatcher code.
// Native pass-through exceptions must leave NativeContext->Fpcr and AFPActive untouched,
// except when AFPActive != 0 (a fault inside a verified NoFP fused native leaf bridge).
inline constexpr bool ShouldClearLazyAFPOnExceptionExit(bool IsJIT, bool IsDispatcherAddress) {
  return IsJIT || IsDispatcherAddress;
}

inline constexpr bool ShouldClearLazyAFPOnNoFPLeafException(bool IsJIT, bool IsDispatcherAddress, uint8_t AFPActive) {
  return !ShouldClearLazyAFPOnExceptionExit(IsJIT, IsDispatcherAddress) && AFPActive != 0;
}

inline void ClearLiveHardwareAFPBits() {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
  uint64_t CurFPCR {};
  __asm__ volatile("mrs %0, fpcr" : "=r"(CurFPCR));
  if ((CurFPCR & FPCR_AFP_MASK) != 0) {
    CurFPCR &= ~uint64_t {FPCR_AFP_MASK};
    __asm__ volatile("msr fpcr, %0" : : "r"(CurFPCR));
  }
#endif
}
} // namespace FEX::Windows::ARM64EC
