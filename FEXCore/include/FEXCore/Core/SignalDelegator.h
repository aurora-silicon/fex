// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <csignal>

namespace FEXCore {
namespace Core {
  struct InternalThreadState;

  enum SignalNumber {
#ifndef _WIN32
    FAULT_SIGSEGV = SIGSEGV,
    FAULT_SIGTRAP = SIGTRAP,
    FAULT_SIGILL = SIGILL,
    FAULT_SIGFPE = SIGFPE,
#else
    FAULT_SIGSEGV = 11,
    FAULT_SIGTRAP = 5,
    FAULT_SIGILL = 4,
    FAULT_SIGFPE = 8,
#endif
  };
} // namespace Core

namespace Detail {
template<unsigned Bits>
constexpr int32_t SignExtendLeafOffset(uint32_t Value) {
  static_assert(Bits > 0 && Bits < 32);
  constexpr uint32_t SignBit = 1U << (Bits - 1U);
  return static_cast<int32_t>((Value ^ SignBit) - SignBit);
}

// Allowed destination registers for pure-integer ARM64EC Direct leaves:
//   - x0..x3 (argument/return scratch)
//   - x8..x12, x15 (ARM64EC caller-saved integer scratch; excludes x13/x14 which hold
//     DirectCallECLeaf fault-replay state, x16/x17 which hold IP0/CallRetSP, x18 TEB,
//     and x19..x30 callee-saved/SRA/LR)
//   - r31 only when encoded as XZR (never SP)
constexpr bool IsAllowedDirectLeafWriteReg(uint32_t Reg, bool Reg31IsXZR) {
  if (Reg == 31U) {
    return Reg31IsXZR;
  }
  return Reg <= 3U || (Reg >= 8U && Reg <= 12U) || Reg == 15U;
}

constexpr bool VerifyArm64ECPureLeafNonBranchInsn(uint32_t Insn) {
  // Allow FPCR-independent scalar FP-to-GPR bit moves from Win64 volatile argument
  // registers (s0..s5 / d0..d5) into an allowed scratch GPR (e.g. CRT _fdclass/_dclass,
  // _fdsign/_dsign, _finitef/_finite, _isnanf/_isnan). These read raw IEEE-754 bits without
  // modifying any vector register or depending on FPCR (AH/NEP/DN/FZ/RMode).
  if ((Insn & 0xFFFFFC00U) == 0x1E260000U || // fmov Wd, Sn
      (Insn & 0xFFFFFC00U) == 0x9E660000U) { // fmov Xd, Dn
    const uint32_t Vn = (Insn >> 5U) & 0x1FU;
    const uint32_t Rd = Insn & 0x1FU;
    return Vn <= 5U && IsAllowedDirectLeafWriteReg(Rd, true);
  }

  // Reject any other FP / SIMD / SVE encoding immediately.
  const uint32_t Op0 = (Insn >> 25U) & 0xFU;
  if ((Op0 & 0x7U) == 0x7U || Op0 == 0x2U) {
    return false;
  }

  // Safe hint / barrier instructions (no register writes, no SP access, no calls/traps).
  if (Insn == 0xD503201FU ||                 // nop
      (Insn & 0xFFFFFF3FU) == 0xD503241FU || // bti / bti c / bti j / bti jc
      (Insn & 0xFFFFF0FFU) == 0xD503305FU || // clrex
      (Insn & 0xFFFFF0FFU) == 0xD503309FU || // dsb
      (Insn & 0xFFFFF0FFU) == 0xD50330BFU || // dmb
      (Insn & 0xFFFFF0FFU) == 0xD50330DFU) { // isb
    return true;
  }

  // PC-relative addressing: ADR / ADRP
  if ((Insn & 0x1F000000U) == 0x10000000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Add/Subtract (immediate): Rn==31 is SP; Rd==31 is SP unless S==1 (ADDS/SUBS -> XZR).
  if ((Insn & 0x1F800000U) == 0x11000000U) {
    const uint32_t Rn = (Insn >> 5U) & 0x1FU;
    const uint32_t Rd = Insn & 0x1FU;
    const bool SetsFlags = ((Insn >> 29U) & 1U) != 0;
    return Rn != 31U && IsAllowedDirectLeafWriteReg(Rd, SetsFlags);
  }

  // Logical (immediate): Rn==31 is XZR; Rd==31 is SP unless opc==3 (ANDS -> XZR).
  if ((Insn & 0x1F800000U) == 0x12000000U) {
    const uint32_t Opc = (Insn >> 29U) & 3U;
    const uint32_t Rd = Insn & 0x1FU;
    return IsAllowedDirectLeafWriteReg(Rd, Opc == 3U);
  }

  // Move wide (immediate): MOVN/MOVZ/MOVK (opc != 1).
  if ((Insn & 0x1F800000U) == 0x12800000U) {
    const uint32_t Opc = (Insn >> 29U) & 3U;
    return Opc != 1U && IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Bitfield: SBFM / BFM / UBFM (opc != 3).
  if ((Insn & 0x1F800000U) == 0x13000000U) {
    const uint32_t Opc = (Insn >> 29U) & 3U;
    return Opc != 3U && IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Extract: EXTR.
  if ((Insn & 0x1F800000U) == 0x13800000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Logical (shifted register): AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS.
  if ((Insn & 0x1F000000U) == 0x0A000000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Add/Subtract (shifted register): Rn/Rm/Rd==31 are XZR.
  if ((Insn & 0x1F200000U) == 0x0B000000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Add/Subtract (extended register): Rn==31 is SP; Rd==31 is SP unless S==1.
  if ((Insn & 0x1F200000U) == 0x0B200000U) {
    const uint32_t Rn = (Insn >> 5U) & 0x1FU;
    const uint32_t Rd = Insn & 0x1FU;
    const bool SetsFlags = ((Insn >> 29U) & 1U) != 0;
    return Rn != 31U && IsAllowedDirectLeafWriteReg(Rd, SetsFlags);
  }

  // Add/Subtract with carry: ADC/ADCS/SBC/SBCS.
  if ((Insn & 0x1FE0FC00U) == 0x1A000000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Conditional compare (register / immediate): writes NZCV only.
  if ((Insn & 0x1FE00C10U) == 0x1A400000U || (Insn & 0x1FE00C10U) == 0x1A400800U) {
    return true;
  }

  // Conditional select: CSEL/CSINC/CSINV/CSNEG (includes CSET/CINC).
  if ((Insn & 0x1FE00800U) == 0x1A800000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Data-processing (2-source): UDIV/SDIV/LSLV/LSRV/ASRV/RORV.
  if ((Insn & 0x5FE00000U) == 0x1AC00000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Data-processing (1-source): RBIT/REV/CLZ/CLS.
  if ((Insn & 0x5FE00000U) == 0x5AC00000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // Data-processing (3-source): MADD/MSUB/SMADDL/UMADDL/SMULH/UMULH.
  if ((Insn & 0x1F000000U) == 0x1B000000U) {
    return IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // GPR Load/Store register (unsigned immediate), V==0 (bit 26 must be 0).
  if ((Insn & 0x3F000000U) == 0x39000000U) {
    const uint32_t Rn = (Insn >> 5U) & 0x1FU;
    if (Rn == 31U) {
      return false;
    }
    const uint32_t Size = (Insn >> 30U) & 3U;
    const uint32_t Opc = (Insn >> 22U) & 3U;
    const bool IsStoreOrPrfm = (Opc == 0U) || (Size == 3U && Opc == 2U);
    return IsStoreOrPrfm || IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  // GPR Load/Store register (unscaled / pre / post / reg-offset / LSE atomic), V==0 (bit 26 must be 0).
  if ((Insn & 0x3F000000U) == 0x38000000U) {
    const uint32_t Rn = (Insn >> 5U) & 0x1FU;
    if (Rn == 31U) {
      return false;
    }
    const uint32_t Rt = Insn & 0x1FU;
    const uint32_t Opc = (Insn >> 22U) & 3U;
    const uint32_t Sub = (Insn >> 10U) & 3U;
    if (((Insn >> 21U) & 1U) != 0) {
      if (Sub == 2U) {
        const uint32_t Size = (Insn >> 30U) & 3U;
        const bool IsStoreOrPrfm = (Opc == 0U) || (Size == 3U && Opc == 2U);
        return IsStoreOrPrfm || IsAllowedDirectLeafWriteReg(Rt, true);
      }
      if (Sub == 0U) {
        if ((Insn & 0x3FFFFC00U) == 0x38BFC000U) {
          return IsAllowedDirectLeafWriteReg(Rt, true); // LDAPR (read-only load-acquireRCpc)
        }
        const uint32_t AtomicOpc = (Insn >> 12U) & 0xFU;
        if (AtomicOpc <= 8U) {
          return IsAllowedDirectLeafWriteReg(Rt, true); // LSE atomic (LDADD..LDUMIN, SWP)
        }
        return false;
      }
      return false;
    }
    if (Sub == 2U) {
      return false; // unprivileged LDTR/STTR
    }
    if ((Sub == 1U || Sub == 3U) && !IsAllowedDirectLeafWriteReg(Rn, false)) {
      return false; // pre/post-index writeback to Rn
    }
    const uint32_t Size = (Insn >> 30U) & 3U;
    const bool IsStoreOrPrfm = (Opc == 0U) || (Size == 3U && Opc == 2U);
    return IsStoreOrPrfm || IsAllowedDirectLeafWriteReg(Rt, true);
  }

  // GPR Load/Store exclusive / load-acquire / store-release / LSE CAS (bit 26 == 0).
  if ((Insn & 0x3F000000U) == 0x08000000U) {
    const uint32_t Rn = (Insn >> 5U) & 0x1FU;
    if (Rn == 31U) {
      return false;
    }
    const uint32_t Rt = Insn & 0x1FU;
    const uint32_t Rs = (Insn >> 16U) & 0x1FU;
    if ((Insn & 0x3FA07C00U) == 0x08A07C00U) {
      return IsAllowedDirectLeafWriteReg(Rs, true); // LSE CAS/CASA/CASL/CASAL
    }
    const bool O2 = ((Insn >> 23U) & 1U) != 0;
    const bool L = ((Insn >> 22U) & 1U) != 0;
    const bool O1 = ((Insn >> 21U) & 1U) != 0;
    const bool O0 = ((Insn >> 15U) & 1U) != 0;
    if (O1) {
      return false;
    }
    if (!O2) {
      return L ? IsAllowedDirectLeafWriteReg(Rt, true) : IsAllowedDirectLeafWriteReg(Rs, true);
    }
    if (O0) {
      return !L || IsAllowedDirectLeafWriteReg(Rt, true); // LDAR / STLR
    }
    return false;
  }

  // GPR Load/Store pair (LDP/STP/LDNP/STNP), V==0.
  if ((Insn & 0x3E000000U) == 0x28000000U) {
    const uint32_t Rn = (Insn >> 5U) & 0x1FU;
    if (Rn == 31U) {
      return false;
    }
    const uint32_t Mode = (Insn >> 23U) & 3U;
    if ((Mode == 1U || Mode == 3U) && !IsAllowedDirectLeafWriteReg(Rn, false)) {
      return false;
    }
    const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
    if (IsLoad) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
      return IsAllowedDirectLeafWriteReg(Rt, true) && IsAllowedDirectLeafWriteReg(Rt2, true);
    }
    return true;
  }

  // GPR Load register (literal), V==0 (bit 26 must be 0).
  if ((Insn & 0x3F000000U) == 0x18000000U) {
    const uint32_t Opc = (Insn >> 30U) & 3U;
    return Opc == 3U || IsAllowedDirectLeafWriteReg(Insn & 0x1FU, true);
  }

  return false;
}
} // namespace Detail

// Bounded runtime ARM64 pure-leaf instruction verifier for DirectCallECLeaf0Arg/1Arg.
// Returns verified byte length (multiple of 4) on success, or 0 if any instruction
// violates pure-GPR leaf invariants (FP/SIMD/SVE, SP access, calls/traps, out-of-range
// branches, disallowed register writes, or missing canonical `ret` within MaxInsns).
inline size_t VerifyArm64ECPureLeaf(const uint32_t* Insns, size_t MaxInsns = 64) {
  if (!Insns || MaxInsns == 0) {
    return 0;
  }

  size_t MaxReachableIdx = 0;
  bool SawRet = false;

  for (size_t Idx = 0; Idx < MaxInsns; ++Idx) {
    const uint32_t Insn = Insns[Idx];
    bool IsUncondTerminator = false;

    if (Insn == 0xD65F03C0U) {
      SawRet = true;
      IsUncondTerminator = true;
    } else if ((Insn & 0xFC000000U) == 0x14000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      MaxReachableIdx = std::max(MaxReachableIdx, static_cast<size_t>(Target));
      IsUncondTerminator = true;
    } else if ((Insn & 0xFF000010U) == 0x54000000U || (Insn & 0x7E000000U) == 0x34000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<19>((Insn >> 5U) & 0x7FFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      MaxReachableIdx = std::max(MaxReachableIdx, static_cast<size_t>(Target));
    } else if ((Insn & 0x7E000000U) == 0x36000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<14>((Insn >> 5U) & 0x3FFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      MaxReachableIdx = std::max(MaxReachableIdx, static_cast<size_t>(Target));
    } else if (!Detail::VerifyArm64ECPureLeafNonBranchInsn(Insn)) {
      return 0;
    }

    if (IsUncondTerminator && Idx >= MaxReachableIdx) {
      return SawRet ? ((Idx + 1) * sizeof(uint32_t)) : 0;
    }
  }

  return 0;
}

// Verify that an ARM64EC RtlReleaseSRWLockExclusive native body matches Wine's
// 64-bit shared_waiters SRW lock layout (64-bit atomic exclusive-lock clear &
// release on lock pointer, upper-32-bit shared_waiters check gating
// RtlWakeAddressAll, direct ret when uncontended, and Wine's +2 owners offset
// for RtlWakeAddressSingle). Rejects stock Wine (32-bit atomic / unconditional
// RtlWakeAddressAll) and non-Wine implementations.
inline size_t VerifyWineReleaseSRWExBody(const uint32_t* Insns, size_t MaxInsns, uint64_t NativeECAddr, uint64_t WakeSingleAddr,
                                         uint64_t WakeAllAddr) {
  if (!Insns || MaxInsns == 0 || (NativeECAddr & 3U) != 0 || WakeSingleAddr == 0 || WakeAllAddr == 0 || WakeSingleAddr == WakeAllAddr) {
    return 0;
  }

  uint32_t LockPtrRegMask = 1U << 0;
  size_t MaxReachableIdx = 0;

  bool SawAtomic64Casal = false;
  bool SawLdaxr64 = false;
  bool SawStlxr64 = false;
  bool SawAtomic32 = false;
  size_t Atomic64Idx = MaxInsns;

  bool SawExclBit0Check = false;
  bool SawOwnersOffset2 = false;
  bool SawUpper32Check = false;
  size_t Upper32CheckIdx = MaxInsns;
  bool SawBranchAfterUpper32 = false;
  bool SawRet = false;
  bool SawWakeSingle = false;
  bool SawWakeAll = false;

  for (size_t Idx = 0; Idx < MaxInsns; ++Idx) {
    const uint32_t Insn = Insns[Idx];
    const uint64_t Pc = NativeECAddr + Idx * sizeof(uint32_t);
    bool IsUncondTerminator = false;

    // Reject indirect branches/calls (br/blr) and exception-generating traps (svc/brk/hlt).
    if ((Insn & 0xFFFFFC1FU) == 0xD61F0000U || (Insn & 0xFFFFFC1FU) == 0xD63F0000U || (Insn & 0xFF000000U) == 0xD4000000U) {
      return 0;
    }

    // Track register copies of x0 (lock pointer): mov Xd, Xm or add Xd, Xn, #0.
    if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd < 31U && Rm < 31U && (LockPtrRegMask & (1U << Rm)) != 0) {
        LockPtrRegMask |= (1U << Rd);
      }
    } else if ((Insn & 0xFFFFFC00U) == 0x91000000U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      if (Rd < 31U && Rn < 31U && (LockPtrRegMask & (1U << Rn)) != 0) {
        LockPtrRegMask |= (1U << Rd);
      }
    }

    // Verify &lock->owners address computation: add Xd, Xn, #2 (offsetof(srw_lock, owners) == 2).
    if ((Insn & 0xFFFFFC00U) == 0x91000800U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      if (Rn < 31U && (LockPtrRegMask & (1U << Rn)) != 0) {
        SawOwnersOffset2 = true;
      }
    }

    // Require 64-bit atomic on lock pointer (casal x OR ldaxr x + stlxr x); reject 32-bit atomics.
    if ((Insn & 0xFFE0FC00U) == 0xC8E0FC00U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      if (Rn < 31U && (LockPtrRegMask & (1U << Rn)) != 0) {
        SawAtomic64Casal = true;
        Atomic64Idx = std::min(Atomic64Idx, Idx);
      }
    } else if ((Insn & 0xFFFFFC00U) == 0xC85FFC00U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      if (Rn < 31U && (LockPtrRegMask & (1U << Rn)) != 0) {
        SawLdaxr64 = true;
      }
    } else if ((Insn & 0xFFE0FC00U) == 0xC800FC00U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      if (Rn < 31U && (LockPtrRegMask & (1U << Rn)) != 0) {
        SawStlxr64 = true;
        Atomic64Idx = std::min(Atomic64Idx, Idx);
      }
    } else if ((Insn & 0xFFA07C00U) == 0x88A07C00U || (Insn & 0xFFFFFC00U) == 0x885FFC00U || (Insn & 0xFFE0FC00U) == 0x8800FC00U) {
      SawAtomic32 = true;
    }

    // Verify bit-0 exclusive_lock test: tbz/tbnz Rt, #0 or tst w*/x*, #1.
    if ((Insn & 0xFEF80000U) == 0x36000000U || (Insn & 0xFFFFFC1FU) == 0x7200001FU || (Insn & 0xFFFFFC1FU) == 0xF240001FU) {
      SawExclBit0Check = true;
    }

    // Verify upper-32-bit shared_waiters check after the 64-bit atomic:
    // lsr Xd, Xn, #32 (ubfm Xd, Xn, #32, #63) or tst Xn, #0xffffffff00000000.
    if (Atomic64Idx < Idx && ((Insn & 0xFFFFFC00U) == 0xD360FC00U || (Insn & 0xFFFFFC1FU) == 0xF2607C1FU)) {
      SawUpper32Check = true;
      Upper32CheckIdx = std::min(Upper32CheckIdx, Idx);
    }

    if (Insn == 0xD65F03C0U) {
      if (Atomic64Idx < Idx) {
        SawRet = true;
      }
      IsUncondTerminator = true;
    } else if ((Insn & 0xFC000000U) == 0x14000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
      const uint64_t TargetAddr = Pc + static_cast<int64_t>(Off) * 4;
      if (TargetAddr == WakeSingleAddr) {
        if (Atomic64Idx < Idx) {
          SawWakeSingle = true;
        }
      } else if (TargetAddr == WakeAllAddr) {
        if (Atomic64Idx < Idx) {
          SawWakeAll = true;
        }
      } else {
        const int64_t Target = static_cast<int64_t>(Idx) + Off;
        if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
          return 0;
        }
        MaxReachableIdx = std::max(MaxReachableIdx, static_cast<size_t>(Target));
      }
      IsUncondTerminator = true;
    } else if ((Insn & 0xFC000000U) == 0x94000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
      const uint64_t TargetAddr = Pc + static_cast<int64_t>(Off) * 4;
      if (TargetAddr == WakeSingleAddr && Atomic64Idx < Idx) {
        SawWakeSingle = true;
      } else if (TargetAddr == WakeAllAddr && Atomic64Idx < Idx) {
        SawWakeAll = true;
      }
    } else if ((Insn & 0xFF000010U) == 0x54000000U || (Insn & 0x7E000000U) == 0x34000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<19>((Insn >> 5U) & 0x7FFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      MaxReachableIdx = std::max(MaxReachableIdx, static_cast<size_t>(Target));
      if (Upper32CheckIdx < Idx) {
        SawBranchAfterUpper32 = true;
      }
    } else if ((Insn & 0x7E000000U) == 0x36000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<14>((Insn >> 5U) & 0x3FFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      MaxReachableIdx = std::max(MaxReachableIdx, static_cast<size_t>(Target));
      if (Upper32CheckIdx < Idx) {
        SawBranchAfterUpper32 = true;
      }
    }

    if (IsUncondTerminator && Idx >= MaxReachableIdx) {
      const bool HasAtomic64 = SawAtomic64Casal || (SawLdaxr64 && SawStlxr64);
      if (HasAtomic64 && !SawAtomic32 && SawExclBit0Check && SawOwnersOffset2 && SawUpper32Check && SawBranchAfterUpper32 && SawRet &&
          SawWakeSingle && SawWakeAll) {
        return (Idx + 1) * sizeof(uint32_t);
      }
      return 0;
    }
  }

  return 0;
}

// Verify that an ARM64EC TlsSetValue native body's fast path (`index < 64`)
// performs ONLY:
//   - optional balanced callee-saved prologue/epilogue (`stp`/`ldp`/`str`/`ldr`/`sub`/`add` on sp)
//   - unsigned `< 64` bounds check (`cmp w0, #63; b.hi slow` / `b.ls fast` or `cmp w0, #64; b.hs slow` / `b.lo fast`)
//   - single 64-bit store of `value` (x1) to `TEB->TlsSlots[index]` (`[x18 + u32(w0)*8 + 0x1480]`)
//   - returns TRUE (`w0 = 1`) with balanced stack and preserved callee-saved registers.
// Rejects any extra memory access, call, trap, second branch, wrong offset/limit, or signed compare
// on the `index < 64` fast path. Returns `(MaxVisitedIdx + 1) * 4` on success, or 0 on rejection.
inline size_t VerifyWineTlsSetValueBody(const uint32_t* Insns, size_t MaxInsns = 96) {
  if (!Insns || MaxInsns < 5) {
    return 0;
  }

  enum class ValKind : uint8_t {
    Unknown = 0,
    Arg0Idx,
    Arg0IdxZeroExt,
    Arg1Val,
    Teb,
    TebPlusIdx8,
    Const1,
    OrigCalleeSaved,
  };

  struct RegVal {
    ValKind Kind {ValKind::Unknown};
    int64_t Offset {};
    uint8_t OrigReg {31};
  };

  enum class FlagsKind : uint8_t {
    None = 0,
    CmpIdx63,
    CmpIdx64,
  };

  std::array<RegVal, 31> Regs {};
  Regs[0] = {ValKind::Arg0Idx, 0, 31};
  Regs[1] = {ValKind::Arg1Val, 0, 31};
  Regs[18] = {ValKind::Teb, 0, 18};
  for (uint8_t r = 19; r <= 30; ++r) {
    Regs[r] = {ValKind::OrigCalleeSaved, 0, r};
  }

  constexpr int64_t MaxFrameBytes = 256;
  constexpr size_t NumStackSlots = static_cast<size_t>(MaxFrameBytes / 8);
  std::array<RegVal, NumStackSlots> StackSlots {};
  std::array<bool, NumStackSlots> StackSlotWritten {};

  auto StoreSlot = [&](int64_t EntrySpRelOff, const RegVal& Val) -> bool {
    if (EntrySpRelOff >= 0 || EntrySpRelOff < -MaxFrameBytes || (EntrySpRelOff & 7) != 0) {
      return false;
    }
    const size_t Slot = static_cast<size_t>((EntrySpRelOff + MaxFrameBytes) / 8);
    StackSlots[Slot] = Val;
    StackSlotWritten[Slot] = true;
    return true;
  };
  auto LoadSlot = [&](int64_t EntrySpRelOff, RegVal& OutVal) -> bool {
    if (EntrySpRelOff >= 0 || EntrySpRelOff < -MaxFrameBytes || (EntrySpRelOff & 7) != 0) {
      return false;
    }
    const size_t Slot = static_cast<size_t>((EntrySpRelOff + MaxFrameBytes) / 8);
    if (!StackSlotWritten[Slot]) {
      return false;
    }
    OutVal = StackSlots[Slot];
    return true;
  };

  constexpr size_t MaxFastPathSteps = 64;
  constexpr int64_t TlsSlotsTebOffset = 0x1480;
  std::array<bool, 128> Visited {};
  const size_t TrackedLimit = std::min(MaxInsns, Visited.size());

  int64_t FrameBytes = 0;
  FlagsKind Flags = FlagsKind::None;
  bool CheckedBounds = false;
  bool DidTlsStore = false;
  size_t Idx = 0;
  size_t MaxVisitedIdx = 0;

  for (size_t Step = 0; Step < MaxFastPathSteps && Idx < MaxInsns; ++Step) {
    if (Idx < TrackedLimit) {
      if (Visited[Idx]) {
        return 0; // Cycle on fast path.
      }
      Visited[Idx] = true;
    }
    MaxVisitedIdx = std::max(MaxVisitedIdx, Idx);
    const uint32_t Insn = Insns[Idx];

    if (Insn == 0xD503201FU || (Insn & 0xFFFFFF3FU) == 0xD503241FU) {
      // nop / bti
      ++Idx;
      continue;
    }

    if (Insn == 0xD65F03C0U) {
      // ret
      if (!CheckedBounds || !DidTlsStore || Regs[0].Kind != ValKind::Const1 || FrameBytes != 0) {
        return 0;
      }
      if (Regs[18].Kind != ValKind::Teb || Regs[18].Offset != 0) {
        return 0;
      }
      for (uint8_t r = 19; r <= 30; ++r) {
        if (Regs[r].Kind != ValKind::OrigCalleeSaved || Regs[r].OrigReg != r) {
          return 0;
        }
      }
      return (MaxVisitedIdx + 1) * sizeof(uint32_t);
    }

    // Unconditional branch: b rel26
    if ((Insn & 0xFC000000U) == 0x14000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      Idx = static_cast<size_t>(Target);
      continue;
    }

    // Conditional branch: b.cond rel19 (only allowed once, for unsigned index < 64 check)
    if ((Insn & 0xFF000010U) == 0x54000000U) {
      if (CheckedBounds || Flags == FlagsKind::None) {
        return 0;
      }
      const uint32_t Cond = Insn & 0xFU;
      const int32_t Off = Detail::SignExtendLeafOffset<19>((Insn >> 5U) & 0x7FFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      int64_t FastNext = -1;
      int64_t SlowTarget = -1;
      if (Flags == FlagsKind::CmpIdx63) {
        if (Cond == 0x8U) { // b.hi slow
          SlowTarget = Target;
          FastNext = static_cast<int64_t>(Idx) + 1;
        } else if (Cond == 0x9U) { // b.ls fast
          FastNext = Target;
          SlowTarget = static_cast<int64_t>(Idx) + 1;
        } else {
          return 0;
        }
      } else {              // CmpIdx64
        if (Cond == 0x2U) { // b.hs slow
          SlowTarget = Target;
          FastNext = static_cast<int64_t>(Idx) + 1;
        } else if (Cond == 0x3U) { // b.lo fast
          FastNext = Target;
          SlowTarget = static_cast<int64_t>(Idx) + 1;
        } else {
          return 0;
        }
      }
      if (SlowTarget < 0 || SlowTarget >= static_cast<int64_t>(MaxInsns) || FastNext < 0 || FastNext >= static_cast<int64_t>(MaxInsns) ||
          SlowTarget == FastNext) {
        return 0;
      }
      CheckedBounds = true;
      Flags = FlagsKind::None;
      Idx = static_cast<size_t>(FastNext);
      continue;
    }

    // cmp wRn, #63 or #64 (subs wzr, wRn, #imm12, sh==0)
    if ((Insn & 0xFFC0001FU) == 0x7100001FU) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Imm12 = (Insn >> 10U) & 0xFFFU;
      if (Rn >= 31U || (Regs[Rn].Kind != ValKind::Arg0Idx && Regs[Rn].Kind != ValKind::Arg0IdxZeroExt)) {
        return 0;
      }
      if (Imm12 == 63U) {
        Flags = FlagsKind::CmpIdx63;
      } else if (Imm12 == 64U) {
        Flags = FlagsKind::CmpIdx64;
      } else {
        return 0;
      }
      ++Idx;
      continue;
    }

    // 64-bit Add/Sub (immediate, S==0): sp adjustment, fp setup, reg copy, or TEB offset add.
    if ((Insn & 0xBF800000U) == 0x91000000U) {
      const bool IsSub = ((Insn >> 30U) & 1U) != 0;
      const bool Shift12 = ((Insn >> 22U) & 1U) != 0;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) << (Shift12 ? 12U : 0U);
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (Rd == 31U && Rn == 31U) {
        if ((Imm & 0xF) != 0) {
          return 0;
        }
        FrameBytes += IsSub ? Imm : -Imm;
        if (FrameBytes < 0 || FrameBytes > MaxFrameBytes) {
          return 0;
        }
      } else if (Rd == 29U && Rn == 31U && !IsSub) {
        Regs[29] = {ValKind::Unknown, 0, 31};
      } else if (Rd < 31U && Rn < 31U && !IsSub) {
        if (Imm == 0) {
          Regs[Rd] = Regs[Rn];
        } else if (Regs[Rn].Kind == ValKind::Teb || Regs[Rn].Kind == ValKind::TebPlusIdx8) {
          Regs[Rd] = {Regs[Rn].Kind, Regs[Rn].Offset + Imm, 31};
        } else {
          return 0;
        }
      } else {
        return 0;
      }
      ++Idx;
      continue;
    }

    // 64-bit mov xRd, xRm (orr xRd, xzr, xRm)
    if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U || Rm >= 31U) {
        return 0;
      }
      Regs[Rd] = Regs[Rm];
      ++Idx;
      continue;
    }

    // 32-bit mov wRd, wRm (orr wRd, wzr, wRm)
    if ((Insn & 0xFFE0FFE0U) == 0x2A0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U || Rm >= 31U) {
        return 0;
      }
      if (Regs[Rm].Kind == ValKind::Arg0Idx || Regs[Rm].Kind == ValKind::Arg0IdxZeroExt) {
        Regs[Rd] = {ValKind::Arg0IdxZeroExt, 0, 31};
      } else if (Regs[Rm].Kind == ValKind::Const1) {
        Regs[Rd] = {ValKind::Const1, 0, 31};
      } else {
        Regs[Rd] = {ValKind::Unknown, 0, 31};
      }
      ++Idx;
      continue;
    }

    // add xRd, xRn, wRm, uxtw #3
    if ((Insn & 0xFFE0FC00U) == 0x8B204C00U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U || Rn >= 31U || Rm >= 31U || Regs[Rn].Kind != ValKind::Teb ||
          (Regs[Rm].Kind != ValKind::Arg0Idx && Regs[Rm].Kind != ValKind::Arg0IdxZeroExt)) {
        return 0;
      }
      Regs[Rd] = {ValKind::TebPlusIdx8, Regs[Rn].Offset, 31};
      ++Idx;
      continue;
    }

    // add xRd, xRn, xRm, lsl #3 (when Rm holds zero-extended 32-bit index)
    if ((Insn & 0xFFE0FC00U) == 0x8B000C00U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U || Rn >= 31U || Rm >= 31U || Regs[Rn].Kind != ValKind::Teb || Regs[Rm].Kind != ValKind::Arg0IdxZeroExt) {
        return 0;
      }
      Regs[Rd] = {ValKind::TebPlusIdx8, Regs[Rn].Offset, 31};
      ++Idx;
      continue;
    }

    // movz wRd/xRd, #1 or orr wRd/xRd, wzr/xzr, #1
    if ((Insn & 0xFFFFFFE0U) == 0x52800020U || (Insn & 0xFFFFFFE0U) == 0xD2800020U || (Insn & 0xFFFFFFE0U) == 0x320003E0U ||
        (Insn & 0xFFFFFFE0U) == 0xB24003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      if (Rd >= 31U) {
        return 0;
      }
      Regs[Rd] = {ValKind::Const1, 0, 31};
      ++Idx;
      continue;
    }

    // 64-bit GPR stp/ldp on sp (prologue/epilogue callee-saved register save/restore).
    if ((Insn & 0xFFC003E0U) == 0xA98003E0U || (Insn & 0xFFC003E0U) == 0xA90003E0U || (Insn & 0xFFC003E0U) == 0xA94003E0U ||
        (Insn & 0xFFC003E0U) == 0xA8C003E0U) {
      const uint32_t Mode = (Insn >> 23U) & 3U;
      const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
      const int64_t ScaledImm = static_cast<int64_t>(Detail::SignExtendLeafOffset<7>((Insn >> 15U) & 0x7FU)) * 8;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
      if (Rt >= 31U || Rt2 >= 31U) {
        return 0;
      }
      if (!IsLoad) {
        if (Mode == 3U) { // pre-index stp
          if (ScaledImm >= 0 || ((-ScaledImm) & 0xF) != 0) {
            return 0;
          }
          FrameBytes += -ScaledImm;
          if (FrameBytes > MaxFrameBytes) {
            return 0;
          }
          if (!StoreSlot(-FrameBytes, Regs[Rt]) || !StoreSlot(-FrameBytes + 8, Regs[Rt2])) {
            return 0;
          }
        } else { // signed-offset stp
          if (ScaledImm < 0 || !StoreSlot(-FrameBytes + ScaledImm, Regs[Rt]) || !StoreSlot(-FrameBytes + ScaledImm + 8, Regs[Rt2])) {
            return 0;
          }
        }
      } else {
        if (Mode == 1U) { // post-index ldp
          if (ScaledImm <= 0 || (ScaledImm & 0xF) != 0 || ScaledImm > FrameBytes) {
            return 0;
          }
          RegVal V1 {};
          RegVal V2 {};
          if (!LoadSlot(-FrameBytes, V1) || !LoadSlot(-FrameBytes + 8, V2)) {
            return 0;
          }
          Regs[Rt] = V1;
          Regs[Rt2] = V2;
          FrameBytes -= ScaledImm;
        } else { // signed-offset ldp
          if (ScaledImm < 0) {
            return 0;
          }
          RegVal V1 {};
          RegVal V2 {};
          if (!LoadSlot(-FrameBytes + ScaledImm, V1) || !LoadSlot(-FrameBytes + ScaledImm + 8, V2)) {
            return 0;
          }
          Regs[Rt] = V1;
          Regs[Rt2] = V2;
        }
      }
      ++Idx;
      continue;
    }

    // 64-bit single-reg str/ldr on sp (prologue/epilogue).
    if ((Insn & 0xFFC003E0U) == 0xF90003E0U || (Insn & 0xFFC003E0U) == 0xF94003E0U) {
      const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 8;
      const uint32_t Rt = Insn & 0x1FU;
      if (Rt >= 31U) {
        return 0;
      }
      if (!IsLoad) {
        if (!StoreSlot(-FrameBytes + Imm, Regs[Rt])) {
          return 0;
        }
      } else {
        RegVal V {};
        if (!LoadSlot(-FrameBytes + Imm, V)) {
          return 0;
        }
        Regs[Rt] = V;
      }
      ++Idx;
      continue;
    }
    if ((Insn & 0xFFE00FE0U) == 0xF8000FE0U) {
      // str xRt, [sp, #simm9]!
      const int64_t Simm9 = Detail::SignExtendLeafOffset<9>((Insn >> 12U) & 0x1FFU);
      const uint32_t Rt = Insn & 0x1FU;
      if (Rt >= 31U || Simm9 >= 0 || ((-Simm9) & 0xF) != 0) {
        return 0;
      }
      FrameBytes += -Simm9;
      if (FrameBytes > MaxFrameBytes || !StoreSlot(-FrameBytes, Regs[Rt])) {
        return 0;
      }
      ++Idx;
      continue;
    }
    if ((Insn & 0xFFE00FE0U) == 0xF84007E0U) {
      // ldr xRt, [sp], #simm9
      const int64_t Simm9 = Detail::SignExtendLeafOffset<9>((Insn >> 12U) & 0x1FFU);
      const uint32_t Rt = Insn & 0x1FU;
      if (Rt >= 31U || Simm9 <= 0 || (Simm9 & 0xF) != 0 || Simm9 > FrameBytes) {
        return 0;
      }
      RegVal V {};
      if (!LoadSlot(-FrameBytes, V)) {
        return 0;
      }
      Regs[Rt] = V;
      FrameBytes -= Simm9;
      ++Idx;
      continue;
    }

    // Single allowed non-SP store: str x1, [xR, #off] writing TEB->TlsSlots[idx] at +0x1480.
    if ((Insn & 0xFFC00000U) == 0xF9000000U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 8;
      if (!CheckedBounds || DidTlsStore || Rt >= 31U || Rn >= 31U || Regs[Rt].Kind != ValKind::Arg1Val ||
          Regs[Rn].Kind != ValKind::TebPlusIdx8 || (Regs[Rn].Offset + Imm) != TlsSlotsTebOffset) {
        return 0;
      }
      DidTlsStore = true;
      ++Idx;
      continue;
    }

    // Alternative form: str x1, [xR, wIdx, uxtw #3] where xR == TEB + 0x1480.
    if ((Insn & 0xFFE0FC00U) == 0xF8205800U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!CheckedBounds || DidTlsStore || Rt >= 31U || Rn >= 31U || Rm >= 31U || Regs[Rt].Kind != ValKind::Arg1Val ||
          Regs[Rn].Kind != ValKind::Teb || Regs[Rn].Offset != TlsSlotsTebOffset ||
          (Regs[Rm].Kind != ValKind::Arg0Idx && Regs[Rm].Kind != ValKind::Arg0IdxZeroExt)) {
        return 0;
      }
      DidTlsStore = true;
      ++Idx;
      continue;
    }

    // Reject any other instruction (calls, indirect branches, traps, FP/SIMD, extra loads/stores, etc.).
    return 0;
  }

  return 0;
}

// Verify that an ARM64EC TlsGetValue native body's fast path (`index < 64`) performs ONLY:
//   - optional balanced callee-saved prologue/epilogue (`stp`/`ldp`/`str`/`ldr`/`sub`/`add` on sp)
//   - unsigned `< 64` bounds check (`cmp w0, #63; b.hi slow` / `b.ls fast` or `cmp w0, #64; b.hs slow` / `b.lo fast`)
//   - single 32-bit zero store to `TEB->LastErrorValue` (`[x18, #0x68]`), either before or after the bounds check
//   - single 64-bit load of `TEB->TlsSlots[index]` (`[x18 + u32(w0)*8 + 0x1480]`) after the bounds check
//   - returns that loaded slot in `x0` with balanced stack and preserved callee-saved registers.
// Rejects any extra memory access, call, trap, second branch, wrong offset/limit/width, or signed compare
// on the `index < 64` fast path. Returns `(MaxVisitedIdx + 1) * 4` on success, or 0 on rejection.
inline size_t VerifyWineTlsGetValueBody(const uint32_t* Insns, size_t MaxInsns = 96) {
  if (!Insns || MaxInsns < 5) {
    return 0;
  }

  enum class ValKind : uint8_t {
    Unknown = 0,
    Arg0Idx,
    Arg0IdxZeroExt,
    Teb,
    TebPlusIdx8,
    Zero,
    TlsSlotVal,
    OrigCalleeSaved,
  };

  struct RegVal {
    ValKind Kind {ValKind::Unknown};
    int64_t Offset {};
    uint8_t OrigReg {31};
  };

  enum class FlagsKind : uint8_t {
    None = 0,
    CmpIdx63,
    CmpIdx64,
  };

  std::array<RegVal, 31> Regs {};
  Regs[0] = {ValKind::Arg0Idx, 0, 31};
  Regs[18] = {ValKind::Teb, 0, 18};
  for (uint8_t r = 19; r <= 30; ++r) {
    Regs[r] = {ValKind::OrigCalleeSaved, 0, r};
  }

  constexpr int64_t MaxFrameBytes = 256;
  constexpr size_t NumStackSlots = static_cast<size_t>(MaxFrameBytes / 8);
  std::array<RegVal, NumStackSlots> StackSlots {};
  std::array<bool, NumStackSlots> StackSlotWritten {};

  auto StoreSlot = [&](int64_t EntrySpRelOff, const RegVal& Val) -> bool {
    if (EntrySpRelOff >= 0 || EntrySpRelOff < -MaxFrameBytes || (EntrySpRelOff & 7) != 0) {
      return false;
    }
    const size_t Slot = static_cast<size_t>((EntrySpRelOff + MaxFrameBytes) / 8);
    StackSlots[Slot] = Val;
    StackSlotWritten[Slot] = true;
    return true;
  };
  auto LoadSlot = [&](int64_t EntrySpRelOff, RegVal& OutVal) -> bool {
    if (EntrySpRelOff >= 0 || EntrySpRelOff < -MaxFrameBytes || (EntrySpRelOff & 7) != 0) {
      return false;
    }
    const size_t Slot = static_cast<size_t>((EntrySpRelOff + MaxFrameBytes) / 8);
    if (!StackSlotWritten[Slot]) {
      return false;
    }
    OutVal = StackSlots[Slot];
    return true;
  };

  constexpr size_t MaxFastPathSteps = 64;
  constexpr int64_t LastErrorTebOffset = 0x68;
  constexpr int64_t TlsSlotsTebOffset = 0x1480;
  std::array<bool, 128> Visited {};
  const size_t TrackedLimit = std::min(MaxInsns, Visited.size());

  int64_t FrameBytes = 0;
  FlagsKind Flags = FlagsKind::None;
  bool CheckedBounds = false;
  bool ClearedLastError = false;
  bool LoadedTlsSlot = false;
  size_t Idx = 0;
  size_t MaxVisitedIdx = 0;

  for (size_t Step = 0; Step < MaxFastPathSteps && Idx < MaxInsns; ++Step) {
    if (Idx < TrackedLimit) {
      if (Visited[Idx]) {
        return 0; // Cycle on fast path.
      }
      Visited[Idx] = true;
    }
    MaxVisitedIdx = std::max(MaxVisitedIdx, Idx);
    const uint32_t Insn = Insns[Idx];

    if (Insn == 0xD503201FU || (Insn & 0xFFFFFF3FU) == 0xD503241FU) {
      // nop / bti
      ++Idx;
      continue;
    }

    if (Insn == 0xD65F03C0U) {
      // ret
      if (!CheckedBounds || !ClearedLastError || !LoadedTlsSlot || Regs[0].Kind != ValKind::TlsSlotVal || FrameBytes != 0) {
        return 0;
      }
      if (Regs[18].Kind != ValKind::Teb || Regs[18].Offset != 0) {
        return 0;
      }
      for (uint8_t r = 19; r <= 30; ++r) {
        if (Regs[r].Kind != ValKind::OrigCalleeSaved || Regs[r].OrigReg != r) {
          return 0;
        }
      }
      return (MaxVisitedIdx + 1) * sizeof(uint32_t);
    }

    // Unconditional branch: b rel26
    if ((Insn & 0xFC000000U) == 0x14000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      Idx = static_cast<size_t>(Target);
      continue;
    }

    // Conditional branch: b.cond rel19 (only allowed once, for unsigned index < 64 check)
    if ((Insn & 0xFF000010U) == 0x54000000U) {
      if (CheckedBounds || Flags == FlagsKind::None) {
        return 0;
      }
      const uint32_t Cond = Insn & 0xFU;
      const int32_t Off = Detail::SignExtendLeafOffset<19>((Insn >> 5U) & 0x7FFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(MaxInsns)) {
        return 0;
      }
      int64_t FastNext = -1;
      int64_t SlowTarget = -1;
      if (Flags == FlagsKind::CmpIdx63) {
        if (Cond == 0x8U) { // b.hi slow
          SlowTarget = Target;
          FastNext = static_cast<int64_t>(Idx) + 1;
        } else if (Cond == 0x9U) { // b.ls fast
          FastNext = Target;
          SlowTarget = static_cast<int64_t>(Idx) + 1;
        } else {
          return 0;
        }
      } else {              // CmpIdx64
        if (Cond == 0x2U) { // b.hs slow
          SlowTarget = Target;
          FastNext = static_cast<int64_t>(Idx) + 1;
        } else if (Cond == 0x3U) { // b.lo fast
          FastNext = Target;
          SlowTarget = static_cast<int64_t>(Idx) + 1;
        } else {
          return 0;
        }
      }
      if (SlowTarget < 0 || SlowTarget >= static_cast<int64_t>(MaxInsns) || FastNext < 0 || FastNext >= static_cast<int64_t>(MaxInsns) ||
          SlowTarget == FastNext) {
        return 0;
      }
      CheckedBounds = true;
      Flags = FlagsKind::None;
      Idx = static_cast<size_t>(FastNext);
      continue;
    }

    // cmp wRn, #63 or #64 (subs wzr, wRn, #imm12, sh==0)
    if ((Insn & 0xFFC0001FU) == 0x7100001FU) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Imm12 = (Insn >> 10U) & 0xFFFU;
      if (Rn >= 31U || (Regs[Rn].Kind != ValKind::Arg0Idx && Regs[Rn].Kind != ValKind::Arg0IdxZeroExt)) {
        return 0;
      }
      if (Imm12 == 63U) {
        Flags = FlagsKind::CmpIdx63;
      } else if (Imm12 == 64U) {
        Flags = FlagsKind::CmpIdx64;
      } else {
        return 0;
      }
      ++Idx;
      continue;
    }

    // 64-bit Add/Sub (immediate, S==0): sp adjustment, fp setup, reg copy, or TEB offset add.
    if ((Insn & 0xBF800000U) == 0x91000000U) {
      const bool IsSub = ((Insn >> 30U) & 1U) != 0;
      const bool Shift12 = ((Insn >> 22U) & 1U) != 0;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) << (Shift12 ? 12U : 0U);
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (Rd == 31U && Rn == 31U) {
        if ((Imm & 0xF) != 0) {
          return 0;
        }
        FrameBytes += IsSub ? Imm : -Imm;
        if (FrameBytes < 0 || FrameBytes > MaxFrameBytes) {
          return 0;
        }
      } else if (Rd == 29U && Rn == 31U && !IsSub) {
        Regs[29] = {ValKind::Unknown, 0, 31};
      } else if (Rd < 31U && Rn < 31U && !IsSub) {
        if (Imm == 0) {
          Regs[Rd] = Regs[Rn];
        } else if (Regs[Rn].Kind == ValKind::Teb || Regs[Rn].Kind == ValKind::TebPlusIdx8) {
          Regs[Rd] = {Regs[Rn].Kind, Regs[Rn].Offset + Imm, 31};
        } else {
          return 0;
        }
      } else {
        return 0;
      }
      ++Idx;
      continue;
    }

    // 64-bit mov xRd, xRm (orr xRd, xzr, xRm)
    if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U) {
        return 0;
      }
      Regs[Rd] = (Rm == 31U) ? RegVal {ValKind::Zero, 0, 31} : Regs[Rm];
      ++Idx;
      continue;
    }

    // 32-bit mov wRd, wRm (orr wRd, wzr, wRm)
    if ((Insn & 0xFFE0FFE0U) == 0x2A0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U) {
        return 0;
      }
      if (Rm == 31U || Regs[Rm].Kind == ValKind::Zero) {
        Regs[Rd] = {ValKind::Zero, 0, 31};
      } else if (Regs[Rm].Kind == ValKind::Arg0Idx || Regs[Rm].Kind == ValKind::Arg0IdxZeroExt) {
        Regs[Rd] = {ValKind::Arg0IdxZeroExt, 0, 31};
      } else {
        Regs[Rd] = {ValKind::Unknown, 0, 31};
      }
      ++Idx;
      continue;
    }

    // movz wRd/xRd, #0
    if ((Insn & 0xFFFFFFE0U) == 0x52800000U || (Insn & 0xFFFFFFE0U) == 0xD2800000U) {
      const uint32_t Rd = Insn & 0x1FU;
      if (Rd >= 31U) {
        return 0;
      }
      Regs[Rd] = {ValKind::Zero, 0, 31};
      ++Idx;
      continue;
    }

    // add xRd, xRn, wRm, uxtw #3
    if ((Insn & 0xFFE0FC00U) == 0x8B204C00U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U || Rn >= 31U || Rm >= 31U || Regs[Rn].Kind != ValKind::Teb ||
          (Regs[Rm].Kind != ValKind::Arg0Idx && Regs[Rm].Kind != ValKind::Arg0IdxZeroExt)) {
        return 0;
      }
      Regs[Rd] = {ValKind::TebPlusIdx8, Regs[Rn].Offset, 31};
      ++Idx;
      continue;
    }

    // add xRd, xRn, xRm, lsl #3 (when Rm holds zero-extended 32-bit index)
    if ((Insn & 0xFFE0FC00U) == 0x8B000C00U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (Rd >= 31U || Rn >= 31U || Rm >= 31U || Regs[Rn].Kind != ValKind::Teb || Regs[Rm].Kind != ValKind::Arg0IdxZeroExt) {
        return 0;
      }
      Regs[Rd] = {ValKind::TebPlusIdx8, Regs[Rn].Offset, 31};
      ++Idx;
      continue;
    }

    // 64-bit GPR stp/ldp on sp (prologue/epilogue callee-saved register save/restore).
    if ((Insn & 0xFFC003E0U) == 0xA98003E0U || (Insn & 0xFFC003E0U) == 0xA90003E0U || (Insn & 0xFFC003E0U) == 0xA94003E0U ||
        (Insn & 0xFFC003E0U) == 0xA8C003E0U) {
      const uint32_t Mode = (Insn >> 23U) & 3U;
      const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
      const int64_t ScaledImm = static_cast<int64_t>(Detail::SignExtendLeafOffset<7>((Insn >> 15U) & 0x7FU)) * 8;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
      if (Rt >= 31U || Rt2 >= 31U) {
        return 0;
      }
      if (!IsLoad) {
        if (Mode == 3U) { // pre-index stp
          if (ScaledImm >= 0 || ((-ScaledImm) & 0xF) != 0) {
            return 0;
          }
          FrameBytes += -ScaledImm;
          if (FrameBytes > MaxFrameBytes) {
            return 0;
          }
          if (!StoreSlot(-FrameBytes, Regs[Rt]) || !StoreSlot(-FrameBytes + 8, Regs[Rt2])) {
            return 0;
          }
        } else { // signed-offset stp
          if (ScaledImm < 0 || !StoreSlot(-FrameBytes + ScaledImm, Regs[Rt]) || !StoreSlot(-FrameBytes + ScaledImm + 8, Regs[Rt2])) {
            return 0;
          }
        }
      } else {
        if (Mode == 1U) { // post-index ldp
          if (ScaledImm <= 0 || (ScaledImm & 0xF) != 0 || ScaledImm > FrameBytes) {
            return 0;
          }
          RegVal V1 {};
          RegVal V2 {};
          if (!LoadSlot(-FrameBytes, V1) || !LoadSlot(-FrameBytes + 8, V2)) {
            return 0;
          }
          Regs[Rt] = V1;
          Regs[Rt2] = V2;
          FrameBytes -= ScaledImm;
        } else { // signed-offset ldp
          if (ScaledImm < 0) {
            return 0;
          }
          RegVal V1 {};
          RegVal V2 {};
          if (!LoadSlot(-FrameBytes + ScaledImm, V1) || !LoadSlot(-FrameBytes + ScaledImm + 8, V2)) {
            return 0;
          }
          Regs[Rt] = V1;
          Regs[Rt2] = V2;
        }
      }
      ++Idx;
      continue;
    }

    // 64-bit single-reg str/ldr on sp (prologue/epilogue).
    if ((Insn & 0xFFC003E0U) == 0xF90003E0U || (Insn & 0xFFC003E0U) == 0xF94003E0U) {
      const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 8;
      const uint32_t Rt = Insn & 0x1FU;
      if (Rt >= 31U) {
        return 0;
      }
      if (!IsLoad) {
        if (!StoreSlot(-FrameBytes + Imm, Regs[Rt])) {
          return 0;
        }
      } else {
        RegVal V {};
        if (!LoadSlot(-FrameBytes + Imm, V)) {
          return 0;
        }
        Regs[Rt] = V;
      }
      ++Idx;
      continue;
    }
    if ((Insn & 0xFFE00FE0U) == 0xF8000FE0U) {
      // str xRt, [sp, #simm9]!
      const int64_t Simm9 = Detail::SignExtendLeafOffset<9>((Insn >> 12U) & 0x1FFU);
      const uint32_t Rt = Insn & 0x1FU;
      if (Rt >= 31U || Simm9 >= 0 || ((-Simm9) & 0xF) != 0) {
        return 0;
      }
      FrameBytes += -Simm9;
      if (FrameBytes > MaxFrameBytes || !StoreSlot(-FrameBytes, Regs[Rt])) {
        return 0;
      }
      ++Idx;
      continue;
    }
    if ((Insn & 0xFFE00FE0U) == 0xF84007E0U) {
      // ldr xRt, [sp], #simm9
      const int64_t Simm9 = Detail::SignExtendLeafOffset<9>((Insn >> 12U) & 0x1FFU);
      const uint32_t Rt = Insn & 0x1FU;
      if (Rt >= 31U || Simm9 <= 0 || (Simm9 & 0xF) != 0 || Simm9 > FrameBytes) {
        return 0;
      }
      RegVal V {};
      if (!LoadSlot(-FrameBytes, V)) {
        return 0;
      }
      Regs[Rt] = V;
      FrameBytes -= Simm9;
      ++Idx;
      continue;
    }

    // Single allowed non-SP store: 32-bit zero store to TEB->LastErrorValue ([TEB + 0x68]).
    if ((Insn & 0xFFC00000U) == 0xB9000000U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 4;
      if (ClearedLastError || Rn >= 31U || Regs[Rn].Kind != ValKind::Teb || (Regs[Rn].Offset + Imm) != LastErrorTebOffset ||
          (Rt != 31U && Regs[Rt].Kind != ValKind::Zero)) {
        return 0;
      }
      ClearedLastError = true;
      ++Idx;
      continue;
    }

    // Single allowed non-SP load: 64-bit ldr xRt, [xR, #off] reading TEB->TlsSlots[idx] at +0x1480.
    if ((Insn & 0xFFC00000U) == 0xF9400000U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 8;
      if (!CheckedBounds || LoadedTlsSlot || Rt >= 31U || Rn >= 31U || Regs[Rn].Kind != ValKind::TebPlusIdx8 ||
          (Regs[Rn].Offset + Imm) != TlsSlotsTebOffset) {
        return 0;
      }
      Regs[Rt] = {ValKind::TlsSlotVal, 0, 31};
      LoadedTlsSlot = true;
      ++Idx;
      continue;
    }

    // Alternative form: ldr xRt, [xR, wIdx, uxtw #3] where xR == TEB + 0x1480.
    if ((Insn & 0xFFE0FC00U) == 0xF8605800U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!CheckedBounds || LoadedTlsSlot || Rt >= 31U || Rn >= 31U || Rm >= 31U || Regs[Rn].Kind != ValKind::Teb ||
          Regs[Rn].Offset != TlsSlotsTebOffset || (Regs[Rm].Kind != ValKind::Arg0Idx && Regs[Rm].Kind != ValKind::Arg0IdxZeroExt)) {
        return 0;
      }
      Regs[Rt] = {ValKind::TlsSlotVal, 0, 31};
      LoadedTlsSlot = true;
      ++Idx;
      continue;
    }

    // Alternative form: ldr xRt, [xR, xIdx, lsl #3] where xR == TEB + 0x1480 and xIdx is zero-extended.
    if ((Insn & 0xFFE0FC00U) == 0xF8607800U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!CheckedBounds || LoadedTlsSlot || Rt >= 31U || Rn >= 31U || Rm >= 31U || Regs[Rn].Kind != ValKind::Teb ||
          Regs[Rn].Offset != TlsSlotsTebOffset || Regs[Rm].Kind != ValKind::Arg0IdxZeroExt) {
        return 0;
      }
      Regs[Rt] = {ValKind::TlsSlotVal, 0, 31};
      LoadedTlsSlot = true;
      ++Idx;
      continue;
    }

    // Reject any other instruction (calls, indirect branches, traps, FP/SIMD, extra loads/stores, etc.).
    return 0;
  }

  return 0;
}

// Verify a straight-line zero-SP pure leaf that loads a single 32-bit unsigned field from
// [TEB + ExpectedTebOffset] into w0 and returns (GetCurrentThreadId +0x48,
// GetCurrentProcessId +0x40, GetLastError / RtlGetLastWin32Error +0x68).
inline size_t VerifyArm64ECTebLoad32Leaf(const uint32_t* Insns, size_t MaxInsns, int64_t ExpectedTebOffset) {
  if (!Insns || MaxInsns < 2 || ExpectedTebOffset < 0 || (ExpectedTebOffset & 3) != 0) {
    return 0;
  }

  enum class ValKind : uint8_t {
    Unknown = 0,
    Teb,
    LoadedVal,
  };
  struct RegVal {
    ValKind Kind {ValKind::Unknown};
    int64_t Offset {};
  };

  std::array<RegVal, 31> Regs {};
  Regs[18] = {ValKind::Teb, 0};
  bool DidLoad = false;
  const size_t Limit = std::min<size_t>(MaxInsns, 16);

  for (size_t Idx = 0; Idx < Limit; ++Idx) {
    const uint32_t Insn = Insns[Idx];
    if (Insn == 0xD503201FU || (Insn & 0xFFFFFF3FU) == 0xD503241FU) {
      continue; // nop / bti
    }
    if (Insn == 0xD65F03C0U) {
      return (DidLoad && Regs[0].Kind == ValKind::LoadedVal && Regs[18].Kind == ValKind::Teb && Regs[18].Offset == 0) ?
               ((Idx + 1) * sizeof(uint32_t)) :
               0;
    }
    // 64-bit mov xRd, xRm
    if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rm >= 31U) {
        return 0;
      }
      Regs[Rd] = Regs[Rm];
      continue;
    }
    // 32-bit mov wRd, wRm
    if ((Insn & 0xFFE0FFE0U) == 0x2A0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rm >= 31U) {
        return 0;
      }
      Regs[Rd] = (Regs[Rm].Kind == ValKind::LoadedVal) ? RegVal {ValKind::LoadedVal, 0} : RegVal {};
      continue;
    }
    // 64-bit add xRd, xRn, #imm (S==0)
    if ((Insn & 0xFF800000U) == 0x91000000U) {
      const bool Shift12 = ((Insn >> 22U) & 1U) != 0;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) << (Shift12 ? 12U : 0U);
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rn >= 31U || Regs[Rn].Kind != ValKind::Teb) {
        return 0;
      }
      Regs[Rd] = {ValKind::Teb, Regs[Rn].Offset + Imm};
      continue;
    }
    // Single 32-bit unsigned load: ldr wRt, [xRn, #imm] or ldur wRt, [xRn, #simm9]
    if ((Insn & 0xFFC00000U) == 0xB9400000U || (Insn & 0xFFE00C00U) == 0xB8400000U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const int64_t Imm = ((Insn & 0xFFC00000U) == 0xB9400000U) ? (static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 4) :
                                                                  static_cast<int64_t>(Detail::SignExtendLeafOffset<9>((Insn >> 12U) & 0x1FFU));
      if (DidLoad || !Detail::IsAllowedDirectLeafWriteReg(Rt, false) || Rn >= 31U || Regs[Rn].Kind != ValKind::Teb ||
          (Regs[Rn].Offset + Imm) != ExpectedTebOffset) {
        return 0;
      }
      Regs[Rt] = {ValKind::LoadedVal, 0};
      DidLoad = true;
      continue;
    }
    return 0;
  }

  return 0;
}

// Verify a straight-line zero-SP pure leaf that stores w0 (arg0) to a single 32-bit field at
// [TEB + ExpectedTebOffset] and returns (SetLastError / RtlSetLastWin32Error +0x68).
inline size_t VerifyArm64ECTebStore32Leaf(const uint32_t* Insns, size_t MaxInsns, int64_t ExpectedTebOffset) {
  if (!Insns || MaxInsns < 2 || ExpectedTebOffset < 0 || (ExpectedTebOffset & 3) != 0) {
    return 0;
  }

  enum class ValKind : uint8_t {
    Unknown = 0,
    Arg0Val,
    Teb,
  };
  struct RegVal {
    ValKind Kind {ValKind::Unknown};
    int64_t Offset {};
  };

  std::array<RegVal, 31> Regs {};
  Regs[0] = {ValKind::Arg0Val, 0};
  Regs[18] = {ValKind::Teb, 0};
  bool DidStore = false;
  const size_t Limit = std::min<size_t>(MaxInsns, 16);

  for (size_t Idx = 0; Idx < Limit; ++Idx) {
    const uint32_t Insn = Insns[Idx];
    if (Insn == 0xD503201FU || (Insn & 0xFFFFFF3FU) == 0xD503241FU) {
      continue; // nop / bti
    }
    if (Insn == 0xD65F03C0U) {
      return (DidStore && Regs[18].Kind == ValKind::Teb && Regs[18].Offset == 0) ? ((Idx + 1) * sizeof(uint32_t)) : 0;
    }
    // 64-bit mov xRd, xRm
    if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rm >= 31U) {
        return 0;
      }
      Regs[Rd] = Regs[Rm];
      continue;
    }
    // 32-bit mov wRd, wRm
    if ((Insn & 0xFFE0FFE0U) == 0x2A0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rm >= 31U) {
        return 0;
      }
      Regs[Rd] = (Regs[Rm].Kind == ValKind::Arg0Val) ? RegVal {ValKind::Arg0Val, 0} : RegVal {};
      continue;
    }
    // 64-bit add xRd, xRn, #imm (S==0)
    if ((Insn & 0xFF800000U) == 0x91000000U) {
      const bool Shift12 = ((Insn >> 22U) & 1U) != 0;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) << (Shift12 ? 12U : 0U);
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rn >= 31U || Regs[Rn].Kind != ValKind::Teb) {
        return 0;
      }
      Regs[Rd] = {ValKind::Teb, Regs[Rn].Offset + Imm};
      continue;
    }
    // Single 32-bit store: str wRt, [xRn, #imm] or stur wRt, [xRn, #simm9]
    if ((Insn & 0xFFC00000U) == 0xB9000000U || (Insn & 0xFFE00C00U) == 0xB8000000U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const int64_t Imm = ((Insn & 0xFFC00000U) == 0xB9000000U) ? (static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 4) :
                                                                  static_cast<int64_t>(Detail::SignExtendLeafOffset<9>((Insn >> 12U) & 0x1FFU));
      if (DidStore || Rt >= 31U || Rn >= 31U || Regs[Rt].Kind != ValKind::Arg0Val || Regs[Rn].Kind != ValKind::Teb ||
          (Regs[Rn].Offset + Imm) != ExpectedTebOffset) {
        return 0;
      }
      DidStore = true;
      continue;
    }
    return 0;
  }

  return 0;
}

// Verify a straight-line zero-memory, zero-SP pure leaf that returns a constant 64-bit value in x0
// (GetCurrentThread = ~1ULL, GetCurrentProcess = ~0ULL).
inline size_t VerifyArm64ECConstRet64Leaf(const uint32_t* Insns, size_t MaxInsns, uint64_t ExpectedValue) {
  if (!Insns || MaxInsns < 2) {
    return 0;
  }

  struct ConstReg {
    bool Known {false};
    uint64_t Val {};
  };

  std::array<ConstReg, 31> Regs {};
  const size_t Limit = std::min<size_t>(MaxInsns, 16);

  for (size_t Idx = 0; Idx < Limit; ++Idx) {
    const uint32_t Insn = Insns[Idx];
    if (Insn == 0xD503201FU || (Insn & 0xFFFFFF3FU) == 0xD503241FU) {
      continue; // nop / bti
    }
    if (Insn == 0xD65F03C0U) {
      return (Regs[0].Known && Regs[0].Val == ExpectedValue) ? ((Idx + 1) * sizeof(uint32_t)) : 0;
    }
    // 64-bit movn xRd, #imm16, lsl #shift
    if ((Insn & 0xFF800000U) == 0x92800000U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Hw = (Insn >> 21U) & 3U;
      const uint64_t Imm16 = (Insn >> 5U) & 0xFFFFU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false)) {
        return 0;
      }
      Regs[Rd] = {true, ~(Imm16 << (Hw * 16U))};
      continue;
    }
    // 64-bit movz xRd, #imm16, lsl #shift
    if ((Insn & 0xFF800000U) == 0xD2800000U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Hw = (Insn >> 21U) & 3U;
      const uint64_t Imm16 = (Insn >> 5U) & 0xFFFFU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false)) {
        return 0;
      }
      Regs[Rd] = {true, Imm16 << (Hw * 16U)};
      continue;
    }
    // 64-bit movk xRd, #imm16, lsl #shift
    if ((Insn & 0xFF800000U) == 0xF2800000U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Hw = (Insn >> 21U) & 3U;
      const uint64_t Imm16 = (Insn >> 5U) & 0xFFFFU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || !Regs[Rd].Known) {
        return 0;
      }
      const uint64_t Mask = uint64_t {0xFFFFU} << (Hw * 16U);
      Regs[Rd].Val = (Regs[Rd].Val & ~Mask) | (Imm16 << (Hw * 16U));
      continue;
    }
    // 64-bit orr xRd, xzr, #0xfffffffffffffffe (alternative encoding for -2)
    if ((Insn & 0xFFFFFFE0U) == 0xB27FFBE0U) {
      const uint32_t Rd = Insn & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false)) {
        return 0;
      }
      Regs[Rd] = {true, ~uint64_t {1}};
      continue;
    }
    // 64-bit mov xRd, xRm (orr xRd, xzr, xRm)
    if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false)) {
        return 0;
      }
      Regs[Rd] = (Rm == 31U) ? ConstReg {true, 0} : Regs[Rm];
      continue;
    }
    // 64-bit mvn xRd, xRm (orn xRd, xzr, xRm)
    if ((Insn & 0xFFE0FFE0U) == 0xAA2003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false)) {
        return 0;
      }
      if (Rm == 31U) {
        Regs[Rd] = {true, ~uint64_t {0}};
      } else if (Regs[Rm].Known) {
        Regs[Rd] = {true, ~Regs[Rm].Val};
      } else {
        return 0;
      }
      continue;
    }
    return 0;
  }

  return 0;
}

// Verify a straight-line zero-SP pure leaf that reads TEB->Peb ([x18, #0x60]) then
// PEB->ProcessHeap ([peb, #0x30]) into x0 and returns (GetProcessHeap).
inline size_t VerifyArm64ECGetProcessHeapLeaf(const uint32_t* Insns, size_t MaxInsns = 16) {
  if (!Insns || MaxInsns < 3) {
    return 0;
  }

  enum class ValKind : uint8_t {
    Unknown = 0,
    Teb,
    Peb,
    ProcessHeap,
  };
  struct RegVal {
    ValKind Kind {ValKind::Unknown};
    int64_t Offset {};
  };

  std::array<RegVal, 31> Regs {};
  Regs[18] = {ValKind::Teb, 0};
  bool LoadedPeb = false;
  bool LoadedHeap = false;
  const size_t Limit = std::min<size_t>(MaxInsns, 16);

  for (size_t Idx = 0; Idx < Limit; ++Idx) {
    const uint32_t Insn = Insns[Idx];
    if (Insn == 0xD503201FU || (Insn & 0xFFFFFF3FU) == 0xD503241FU) {
      continue; // nop / bti
    }
    if (Insn == 0xD65F03C0U) {
      return (LoadedPeb && LoadedHeap && Regs[0].Kind == ValKind::ProcessHeap && Regs[18].Kind == ValKind::Teb && Regs[18].Offset == 0) ?
               ((Idx + 1) * sizeof(uint32_t)) :
               0;
    }
    // 64-bit mov xRd, xRm
    if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rm >= 31U) {
        return 0;
      }
      Regs[Rd] = Regs[Rm];
      continue;
    }
    // 64-bit add xRd, xRn, #imm (S==0)
    if ((Insn & 0xFF800000U) == 0x91000000U) {
      const bool Shift12 = ((Insn >> 22U) & 1U) != 0;
      const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) << (Shift12 ? 12U : 0U);
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (!Detail::IsAllowedDirectLeafWriteReg(Rd, false) || Rn >= 31U || (Regs[Rn].Kind != ValKind::Teb && Regs[Rn].Kind != ValKind::Peb)) {
        return 0;
      }
      Regs[Rd] = {Regs[Rn].Kind, Regs[Rn].Offset + Imm};
      continue;
    }
    // 64-bit unsigned load: ldr xRt, [xRn, #imm] or ldur xRt, [xRn, #simm9]
    if ((Insn & 0xFFC00000U) == 0xF9400000U || (Insn & 0xFFE00C00U) == 0xF8400000U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const int64_t Imm = ((Insn & 0xFFC00000U) == 0xF9400000U) ? (static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 8) :
                                                                  static_cast<int64_t>(Detail::SignExtendLeafOffset<9>((Insn >> 12U) & 0x1FFU));
      if (!Detail::IsAllowedDirectLeafWriteReg(Rt, false) || Rn >= 31U) {
        return 0;
      }
      const int64_t EffectiveOff = Regs[Rn].Offset + Imm;
      if (!LoadedPeb && Regs[Rn].Kind == ValKind::Teb && EffectiveOff == 0x60) {
        Regs[Rt] = {ValKind::Peb, 0};
        LoadedPeb = true;
        continue;
      }
      if (LoadedPeb && !LoadedHeap && Regs[Rn].Kind == ValKind::Peb && EffectiveOff == 0x30) {
        Regs[Rt] = {ValKind::ProcessHeap, 0};
        LoadedHeap = true;
        continue;
      }
      return 0;
    }
    return 0;
  }

  return 0;
}

struct Arm64ECFastLeafAddresses {
  uint64_t DirectCallECLeaf0Arg {};
  uint64_t DirectCallECLeaf1Arg {};
  uint64_t DirectCallECLeafAfterCall {};
  uint64_t DirectCallECLeaf0ArgDirect {};
  uint64_t DirectCallECLeaf1ArgDirect {};
  uint64_t DirectCallECLeaf0ArgDirectAfterCall {};
  uint64_t DirectCallECLeaf1ArgDirectAfterCall {};
  uint64_t DirectCallECLeafSafe {};
  uint64_t DirectCallECLeafWriteX0 {};
  uint64_t DirectCallECLeafWriteX1 {};
  uint64_t DirectCallECLeafSafeAfterCall {};
  uint64_t DirectCallECLeafSafeDirect {};
  uint64_t DirectCallECLeafWriteX0Direct {};
  uint64_t DirectCallECLeafWriteX1Direct {};
  uint64_t DirectCallECLeafSafeDirectAfterCall {};
  uint64_t FastLeafQPC {};
  uint64_t FastLeafQPCFaultPC {};
  uint64_t FastLeafEnterCS {};
  uint64_t FastLeafEnterCSFaultPC {};
  uint64_t FastLeafLeaveCS {};
  uint64_t FastLeafLeaveCSFaultPC {};
  uint64_t FastLeafLeaveCSWriteFaultPC {};
  uint64_t FastLeafLeaveCSRecWriteFaultPC {};
  uint64_t FastLeafAcquireSRWEx {};
  uint64_t FastLeafAcquireSRWExFaultPC {};
  uint64_t FastLeafAcquireSRWSh {};
  uint64_t FastLeafAcquireSRWShFaultPC {};
  uint64_t FastLeafAcquireSRWShCasFaultPC {};
  uint64_t FastLeafReleaseSRWSh {};
  uint64_t FastLeafReleaseSRWShFaultPC {};
  uint64_t FastLeafReleaseSRWShCasFaultPC {};
  uint64_t FastLeafReleaseSRWEx {};
  uint64_t FastLeafReleaseSRWExFaultPC {};
  uint64_t FastLeafTlsSetValue {};
  uint64_t FastLeafTlsGetValue {};
  uint64_t FastLeafGetCurrentThreadId {};
  uint64_t FastLeafGetCurrentProcessId {};
  uint64_t FastLeafGetLastError {};
  uint64_t FastLeafSetLastError {};
  uint64_t FastLeafGetCurrentThread {};
  uint64_t FastLeafGetCurrentProcess {};
  uint64_t FastLeafGetProcessHeap {};
  uint64_t FastLeafMemMove {};
  uint64_t FastLeafMemMoveFaultStart {};
  uint64_t FastLeafMemMoveFaultEnd {};
  uint64_t FastLeafMemSet {};
  uint64_t FastLeafMemSetFaultStart {};
  uint64_t FastLeafMemSetFaultEnd {};
  uint64_t LeafFallbackEC {};
  uint64_t LeafSavedArgsFaultFallbackEC {};
  uint64_t DirectLeafFallbackEC {};
  uint64_t DirectLeafFaultFallbackEC {};
  uint64_t DirectLeafSavedArgsFaultFallbackEC {};
};

template<typename DirectLeafLookupFn>
inline bool TryReplayArm64ECFastLeafFault(const Arm64ECFastLeafAddresses& Addrs, uint64_t& Pc, uint64_t Lr, uint64_t& X0, uint64_t& X9,
                                          uint64_t& X17, uint64_t X13, uint64_t X14, uint64_t SavedCallRetSP, bool InSimulation,
                                          DirectLeafLookupFn&& IsPcInRegisteredDirectLeaf) {
  if (!Addrs.LeafFallbackEC || !Pc) {
    return false;
  }

  if (Pc == Addrs.FastLeafQPCFaultPC || Pc == Addrs.FastLeafEnterCSFaultPC || Pc == Addrs.FastLeafLeaveCSFaultPC ||
      Pc == Addrs.FastLeafLeaveCSWriteFaultPC || Pc == Addrs.FastLeafLeaveCSRecWriteFaultPC || Pc == Addrs.FastLeafAcquireSRWExFaultPC ||
      Pc == Addrs.FastLeafAcquireSRWShFaultPC || Pc == Addrs.FastLeafAcquireSRWShCasFaultPC || Pc == Addrs.FastLeafReleaseSRWShFaultPC ||
      Pc == Addrs.FastLeafReleaseSRWShCasFaultPC || Pc == Addrs.FastLeafReleaseSRWExFaultPC ||
      (Pc >= Addrs.FastLeafMemMoveFaultStart && Pc < Addrs.FastLeafMemMoveFaultEnd) ||
      (Pc >= Addrs.FastLeafMemSetFaultStart && Pc < Addrs.FastLeafMemSetFaultEnd)) {
    Pc = Addrs.LeafFallbackEC;
    return true;
  }

  if (InSimulation && Addrs.DirectCallECLeafAfterCall && Lr == Addrs.DirectCallECLeafAfterCall && X14 != 0 &&
      IsPcInRegisteredDirectLeaf(Pc, X14)) {
    X0 = X13;
    X9 = X14;
    X17 = SavedCallRetSP;
    Pc = Addrs.LeafFallbackEC;
    return true;
  }

  if (InSimulation && Addrs.DirectCallECLeafSafeAfterCall && Addrs.LeafSavedArgsFaultFallbackEC &&
      Lr == Addrs.DirectCallECLeafSafeAfterCall && X14 != 0 && IsPcInRegisteredDirectLeaf(Pc, X14)) {
    X9 = X14;
    X17 = SavedCallRetSP;
    // LeafSavedArgsFaultFallbackEC pops saved {x0, x1, x2, x3} from EmulatorStackBase (+32)
    // and replays via LeafFallbackEC -> ExitFunctionEC.
    Pc = Addrs.LeafSavedArgsFaultFallbackEC;
    return true;
  }

  if (InSimulation && Addrs.DirectLeafFaultFallbackEC && X14 != 0 &&
      ((Addrs.DirectCallECLeaf0ArgDirectAfterCall && Lr == Addrs.DirectCallECLeaf0ArgDirectAfterCall) ||
       (Addrs.DirectCallECLeaf1ArgDirectAfterCall && Lr == Addrs.DirectCallECLeaf1ArgDirectAfterCall)) &&
      IsPcInRegisteredDirectLeaf(Pc, X14)) {
    X0 = X13;
    X9 = X14;
    // DirectCallECLeaf*Direct keeps live REG_CALLRET_SP untouched in X17 (never spilled to
    // State.callret_sp on the hot path); DirectLeafFaultFallbackEC pops caller LR from sp,
    // pushes {GuestReturnRIP, CallerLR} onto X17, and replays through LeafFallbackEC -> ExitFunctionEC.
    Pc = Addrs.DirectLeafFaultFallbackEC;
    return true;
  }

  if (InSimulation && Addrs.DirectCallECLeafSafeDirectAfterCall && Addrs.DirectLeafSavedArgsFaultFallbackEC &&
      Lr == Addrs.DirectCallECLeafSafeDirectAfterCall && X14 != 0 && IsPcInRegisteredDirectLeaf(Pc, X14)) {
    X9 = X14;
    // DirectCallECLeafSafeDirect keeps live REG_CALLRET_SP untouched in X17;
    // DirectLeafSavedArgsFaultFallbackEC pops saved {x0, x1, x2, x3, caller LR} from
    // EmulatorStackBase (+48), pushes {GuestReturnRIP, CallerLR} onto X17, and replays via ExitFunctionEC.
    Pc = Addrs.DirectLeafSavedArgsFaultFallbackEC;
    return true;
  }

  return false;
}

// Replay a fault inside a zero-prior-mutation faultable instruction of an inlined JIT
// ARM64EC fast leaf (InlineQPC or InlineLock). The JIT emits a GuestOpcodes marker mapping
// the faultable instruction window to the native ARM64EC target address (never a JIT-translated
// x86 RIP). At every instruction inside that window x0, x23 (guest RSP with NextRIP at [x23]),
// x17 (CallRetSP), x8 (RAX), and sp (EmulatorStackBase) are untouched and no guest memory has
// been modified, so redirecting to LeafFallbackEC with x9 = NativeECAddr replays cleanly into
// the real native ARM64EC export with exact Windows SEH/VEH semantics.
inline bool TryReplayArm64ECInlineFastLeafFault(const Arm64ECFastLeafAddresses& Addrs, uint64_t& Pc, uint64_t& X9,
                                                uint64_t RestoredGuestRIP, uint64_t NativeECAddr, bool InSimulation, bool IsInCodeBuffer) {
  if (!InSimulation || !IsInCodeBuffer || !Addrs.LeafFallbackEC || !NativeECAddr) {
    return false;
  }
  if (RestoredGuestRIP != NativeECAddr) {
    return false;
  }
  X9 = NativeECAddr;
  Pc = Addrs.LeafFallbackEC;
  return true;
}

inline bool TryReplayArm64ECInlineQPCFault(const Arm64ECFastLeafAddresses& Addrs, uint64_t& Pc, uint64_t& X9, uint64_t RestoredGuestRIP,
                                           uint64_t FastQPCNativeECAddr, bool InSimulation, bool IsInCodeBuffer) {
  return TryReplayArm64ECInlineFastLeafFault(Addrs, Pc, X9, RestoredGuestRIP, FastQPCNativeECAddr, InSimulation, IsInCodeBuffer);
}

struct SignalDelegatorConfig {
  using SRAIndexMapping = std::array<uint8_t, 16>;

  // Dispatcher information
  uint64_t DispatcherBegin;
  uint64_t DispatcherEnd;

  // Dispatcher entrypoint.
  uint64_t AbsoluteLoopTopAddress {};
  uint64_t AbsoluteLoopTopAddressFillSRA {};

  // Signal return pointers.
  uint64_t SignalHandlerReturnAddress {};
  uint64_t SignalHandlerReturnAddressRT {};

  // The svc instruction for syscalls that the dispatcher does without C++ code, and the one that stores the count which defers signals.
  uint64_t DirectSyscallAddress {};
  uint64_t DirectSyscallDeferAddress {};

  // Pause handlers.
  uint64_t PauseReturnInstruction {};
  uint64_t ThreadPauseHandlerAddressSpillSRA {};
  uint64_t ThreadPauseHandlerAddress {};

  // Stop handlers.
  uint64_t ThreadStopHandlerAddressSpillSRA;
  uint64_t ThreadStopHandlerAddress {};

  // SRA information.
  uint16_t SRAGPRCount;
  uint16_t SRAFPRCount;

  // SRA index mapping.
  SRAIndexMapping SRAGPRMapping;
  SRAIndexMapping SRAFPRMapping;

  // ARM64EC fast-leaf stub entry & fault-replay markers (populated on ARM64EC).
  Arm64ECFastLeafAddresses Arm64ECFastLeaves {};
};

class SignalDelegator {
public:
  virtual ~SignalDelegator() = default;

  void SetConfig(const SignalDelegatorConfig& Config) {
    this->Config = Config;
  }

  const SignalDelegatorConfig& GetConfig() const {
    return Config;
  }

  virtual uintptr_t GetThunkCallbackRET() const {
    return 0;
  }

  // Whether the frontend takes signals at the pending interrupt fault checks, which the JIT and dispatcher then emit at
  // guest entry points, intra-block loop back-edge targets, and before syscalls.
  virtual bool NeedsPendingInterruptFaultCheck() const {
    return false;
  }

protected:
  SignalDelegatorConfig Config;
};
} // namespace FEXCore
