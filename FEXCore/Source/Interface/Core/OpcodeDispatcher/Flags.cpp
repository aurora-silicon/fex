// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-to-ir, opcodes|dispatcher-implementations
desc: Handles x86/64 flag generation
$end_info$
*/

#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Utils/LogManager.h>

#include <cstdint>

namespace FEXCore::IR {
void OpDispatchBuilder::ZeroPF_AF() {
  if (APFLG()) {
    SetAPFLGBits(Constant(0), Constant(0));
    return;
  }

  // PF is stored inverted, so invert it when we zero.
  SetRFLAG<FEXCore::X86State::RFLAG_PF_RAW_LOC>(Constant(1));
  SetAF(0);
}

void OpDispatchBuilder::SetPackedRFLAG(bool Lower8, Ref Src, bool PreserveUpper16, bool ForceIF) {
  if (Lower8) {
    // Calculate flags early.
    // This is only a partial overwrite of flags since OF isn't stored here.
    CalculateDeferredFlags();
  }

  // PF and CF are both stored inverted, so hoist the invert.
  auto SrcInverted = _Not(OpSize::i32Bit, Src);

  if (Lower8) {
    // SAHF: only updates CF(0), PF(2), AF(4), ZF(6), SF(7).
    SetRFLAG(SrcInverted, FEXCore::X86State::RFLAG_CF_RAW_LOC, FEXCore::X86State::RFLAG_CF_RAW_LOC, true);

    if (!APFLG()) {
      SetRFLAG(SrcInverted, FEXCore::X86State::RFLAG_PF_RAW_LOC, FEXCore::X86State::RFLAG_PF_RAW_LOC, true);
      // AF is in bit 4 architecturally, and we need to store it to bit 4 of our
      // AF register, with garbage in the other bits. The extract is deferred.
      // We also defer a XOR with the result bit, which is implemented as XOR
      // with PF[4]. But the _Bfe above reliably zeros bit 4 of the PF byte, so
      // that will be a no-op and we get the right result.
      //
      // So we write out the whole flags byte to AF without an extract.
      static_assert(FEXCore::X86State::RFLAG_AF_RAW_LOC == 4);
      SetRFLAG(Src, FEXCore::X86State::RFLAG_AF_RAW_LOC);
    }

    // ZF (bit 6) and SF (bit 7) are adjacent in the same order as ARM64 NZCV Z (bit 30) and N (bit 31).
    static_assert(FEXCore::X86State::RFLAG_ZF_RAW_LOC == 6);
    static_assert(FEXCore::X86State::RFLAG_SF_RAW_LOC == 7);
    if (CTX->HostFeatures.SupportsFlagM) {
      if (NZCVDirty && CachedNZCV) {
        _StoreNZCV(CachedNZCV);
      }
      CachedNZCV = nullptr;
      NZCVDirty = false;
      _RmifNZCV(Src, 4, 0b1100 /* NZcv */);
    } else {
      Ref NZ = _Bfe(OpSize::i64Bit, 2, FEXCore::X86State::RFLAG_ZF_RAW_LOC, Src);
      SetNZCV(_Bfi(OpSize::i32Bit, 2, 30, GetNZCV(), NZ));
    }

    if (APFLG()) {
      SetAPFLGBits(_Bfe(OpSize::i32Bit, 1, FEXCore::X86State::RFLAG_PF_RAW_LOC, Src),
                   _Bfe(OpSize::i32Bit, 1, FEXCore::X86State::RFLAG_AF_RAW_LOC, Src));
    }

    CFInverted = true;
    return;
  }

  // Full EFLAGS write (POPF / IRET): overwrites all of N, Z, C, V (and PF/AF under APFLG).
  if (CTX->HostFeatures.SupportsFlagM) {
    // Discard any dead cached NZCV before overwriting all 4 NZCV bits via RMIF.
    // Keep RMIF + StoreAPFLG on FlagM/Apple Silicon where it beats MSR NZCV.
    HandleNZCVWrite();
    _RmifNZCV(SrcInverted, 63, 0b0010 /* nzCv */);
    static_assert(FEXCore::X86State::RFLAG_ZF_RAW_LOC == 6);
    static_assert(FEXCore::X86State::RFLAG_SF_RAW_LOC == 7);
    _RmifNZCV(Src, 4, 0b1100 /* NZcv */);
    _RmifNZCV(Src, FEXCore::X86State::RFLAG_OF_RAW_LOC, 0b0001 /* nzcV */);
    if (APFLG()) {
      SetAPFLGBits(_Bfe(OpSize::i32Bit, 1, FEXCore::X86State::RFLAG_PF_RAW_LOC, Src),
                   _Bfe(OpSize::i32Bit, 1, FEXCore::X86State::RFLAG_AF_RAW_LOC, Src));
    }
  } else {
    // Non-FlagM: construct NZCV directly without reading old NZCV (no MRS NZCV).
    // Shifting Src left by 24 aligns SF(7)->31, ZF(6)->30, and (with APFLG) PF(2)->26.
    // Hardware MSR NZCV ignores bits outside [31:28] (or [31:26] with APFLG).
    static_assert(FEXCore::X86State::RFLAG_SF_RAW_LOC + 24 == 31);
    static_assert(FEXCore::X86State::RFLAG_ZF_RAW_LOC + 24 == 30);
    static_assert(FEXCore::X86State::RFLAG_PF_RAW_LOC + 24 == APFLG_PF_BIT);
    HandleNZCVWrite();
    Ref NZCV = _Lshl(OpSize::i32Bit, Src, Constant(24));
    NZCV = _Bfi(OpSize::i32Bit, 1, 29, NZCV, SrcInverted);
    NZCV = _Bfi(OpSize::i32Bit, 1, 28, NZCV, _Bfe(OpSize::i32Bit, 1, FEXCore::X86State::RFLAG_OF_RAW_LOC, Src));
    if (APFLG()) {
      NZCV = _Bfi(OpSize::i32Bit, 1, APFLG_AF_BIT, NZCV, _Bfe(OpSize::i32Bit, 1, FEXCore::X86State::RFLAG_AF_RAW_LOC, Src));
    }
    SetNZCV(NZCV);
  }

  if (!APFLG()) {
    SetRFLAG(SrcInverted, FEXCore::X86State::RFLAG_PF_RAW_LOC, FEXCore::X86State::RFLAG_PF_RAW_LOC, true);
    static_assert(FEXCore::X86State::RFLAG_AF_RAW_LOC == 4);
    SetRFLAG(Src, FEXCore::X86State::RFLAG_AF_RAW_LOC);
  }

  SetRFLAG(Src, FEXCore::X86State::RFLAG_TF_RAW_LOC, FEXCore::X86State::RFLAG_TF_RAW_LOC, true);
  SetRFLAG(Src, FEXCore::X86State::RFLAG_DF_RAW_LOC, FEXCore::X86State::RFLAG_DF_RAW_LOC, true);

  // Pack all remaining infrequent EFLAGS bits (IF, IOPL, NT, RF, VM, AC, VIF, VIP, ID)
  // into the 4-byte-aligned 32-bit slot at CPUState::flags[RFLAG_MISC_LOC].
  if (PreserveUpper16) {
    // 16-bit POPF preserves upper bits 16..21 (RF, VM, AC, VIF, VIP, ID).
    Ref OldMisc = _LoadContextGPR(OpSize::i32Bit, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_MISC_LOC));
    Ref LowMisc;
    if (ForceIF) {
      constexpr uint32_t Low16NoIF = FEXCore::X86State::RFLAG_MISC_LOW16_MASK & ~(1U << FEXCore::X86State::RFLAG_IF_LOC);
      static_assert(Low16NoIF == 0x00007000U, "Single ARM64 logical immediate");
      LowMisc = _And(OpSize::i32Bit, Src, _InlineConstant(Low16NoIF));
      LowMisc = _Or(OpSize::i32Bit, LowMisc, _InlineConstant(1U << FEXCore::X86State::RFLAG_IF_LOC));
    } else {
      // Keep bits 14..9 and clear DF(10)/OF(11) with two single-instruction logical immediates.
      constexpr uint32_t Low16Span = 0x00007E00U;
      constexpr uint32_t ClearDFOF = ~0x00000C00U;
      static_assert((Low16Span & ClearDFOF) == FEXCore::X86State::RFLAG_MISC_LOW16_MASK);
      LowMisc = _And(OpSize::i32Bit, Src, _InlineConstant(Low16Span));
      LowMisc = _And(OpSize::i32Bit, LowMisc, _InlineConstant(ClearDFOF));
    }
    Ref Misc = _Bfxil(OpSize::i32Bit, 16, 0, OldMisc, LowMisc);
    _StoreContextGPR(OpSize::i32Bit, Misc, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_MISC_LOC));
  } else {
    constexpr uint32_t ClearBit15 = ~0x00008000U;
    Ref Misc;
    if (ForceIF) {
      // Keep bits 21..12, clear reserved bit 15, and force IF using single-instruction logical immediates.
      constexpr uint32_t MiscHighMask = 0x003FF000U;
      static_assert((MiscHighMask & ClearBit15) == (FEXCore::X86State::RFLAG_MISC_MASK & ~(1U << FEXCore::X86State::RFLAG_IF_LOC)));
      Misc = _And(OpSize::i32Bit, Src, _InlineConstant(MiscHighMask));
      Misc = _And(OpSize::i32Bit, Misc, _InlineConstant(ClearBit15));
      Misc = _Or(OpSize::i32Bit, Misc, _InlineConstant(1U << FEXCore::X86State::RFLAG_IF_LOC));
    } else {
      // Keep bits 21..9 and clear reserved bit 15 and DF(10)/OF(11) using three single-instruction logical immediates.
      constexpr uint32_t MiscFullSpan = 0x003FFE00U;
      constexpr uint32_t ClearDFOF = ~0x00000C00U;
      static_assert((MiscFullSpan & ClearBit15 & ClearDFOF) == FEXCore::X86State::RFLAG_MISC_MASK);
      Misc = _And(OpSize::i32Bit, Src, _InlineConstant(MiscFullSpan));
      Misc = _And(OpSize::i32Bit, Misc, _InlineConstant(ClearBit15));
      Misc = _And(OpSize::i32Bit, Misc, _InlineConstant(ClearDFOF));
    }
    _StoreContextGPR(OpSize::i32Bit, Misc, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_MISC_LOC));
  }

  CFInverted = true;
}

Ref OpDispatchBuilder::GetPackedRFLAG(uint32_t FlagsMask) {
  // Calculate flags early.
  CalculateDeferredFlags();

  // SF/ZF and N/Z are together on both arm64 and x86_64, so we special case that.
  const bool GetNZ = (FlagsMask & (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC)) && (FlagsMask & (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC));
  // With Apple APFLG, SF(31), ZF(30), and PF(26) share the same right shift by 24
  // (31->7, 30->6, 26->2), so extract all three together when PF is in NZCV.
  const bool CombineAPFLGPF = APFLG() && GetNZ && (FlagsMask & (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC)) && !LazyPF;

  // Handle CF first, since it's at bit 0 and hence doesn't need shift or OR.
  LOGMAN_THROW_A_FMT(FlagsMask & (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC), "CF always handled");
  static_assert(FEXCore::X86State::RFLAG_CF_RAW_LOC == 0);

  const uint32_t WantedMiscMask = FlagsMask & FEXCore::X86State::RFLAG_MISC_MASK;
  // When no misc EFLAGS bits are requested (e.g. LAHF) under APFLG+FlagM, NZCV[25:24] is
  // guaranteed 0, so extract SF(7)/ZF(6)/PF(2) via (NZCV >> 24) & ~0x38 and fold CF with CINC.
  const bool FoldAPFLGIntoOriginal = (WantedMiscMask == 0) && CombineAPFLGPF && CTX->HostFeatures.SupportsFlagM;
  Ref Original;
  if (WantedMiscMask != 0) {
    // Load all packed misc EFLAGS bits in one 32-bit load. Bit 0 of packed misc is always 0,
    // so IncrementByCarry folds CF into bit 0 with a single CINC instruction.
    Original = _LoadContextGPR(OpSize::i32Bit, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_MISC_LOC));
    if (WantedMiscMask != FEXCore::X86State::RFLAG_MISC_MASK) {
      Original = _And(OpSize::i32Bit, Original, Constant(WantedMiscMask));
    }
    Original = IncrementByCarry(OpSize::i64Bit, Original);
  } else if (FoldAPFLGIntoOriginal) {
    static_assert(APFLG_PF_BIT == 26);
    static_assert(FEXCore::X86State::RFLAG_PF_RAW_LOC == 2);
    static_assert(FEXCore::X86State::RFLAG_ZF_RAW_LOC == 6);
    static_assert(FEXCore::X86State::RFLAG_SF_RAW_LOC == 7);
    Ref Shifted = _Bfe(OpSize::i32Bit, 8, 24, GetNZCV());
    Original = _And(OpSize::i32Bit, Shifted, _InlineConstant(static_cast<uint32_t>(~0x38U)));
    Original = IncrementByCarry(OpSize::i64Bit, Original);
  } else {
    Original = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);
  }

  if (FlagsMask & (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC)) {
    Original = _Orlshl(OpSize::i64Bit, Original, LoadAF(), FEXCore::X86State::RFLAG_AF_RAW_LOC);
  }

  if (FlagsMask & (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC)) {
    if (APFLG()) {
      if (!CombineAPFLGPF) {
        Original = _Orlshl(OpSize::i64Bit, Original, GetAPFLGBit(APFLG_PF_BIT), FEXCore::X86State::RFLAG_PF_RAW_LOC);
      }
    } else {
      // LoadPFRaw(false, true) leaves architectural PF in bit 0 (upper bits undefined)
      // using eor/eor/eon; BFI inserts strictly bit 0 into bit 2 without an extra mask op.
      Original = _Bfi(OpSize::i64Bit, 1, FEXCore::X86State::RFLAG_PF_RAW_LOC, Original, LoadPFRaw(false, true));
    }
  }

  if (!GetNZ) {
    if (FlagsMask & (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC)) {
      Original = _Orlshl(OpSize::i64Bit, Original, GetRFLAG(FEXCore::X86State::RFLAG_ZF_RAW_LOC), FEXCore::X86State::RFLAG_ZF_RAW_LOC);
    }
    if (FlagsMask & (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC)) {
      Original = _Orlshl(OpSize::i64Bit, Original, GetRFLAG(FEXCore::X86State::RFLAG_SF_RAW_LOC), FEXCore::X86State::RFLAG_SF_RAW_LOC);
    }
  }

  if (FlagsMask & (1U << FEXCore::X86State::RFLAG_TF_RAW_LOC)) {
    // Only bit 0 of flags[RFLAG_TF_RAW_LOC] is architectural TF (bit 1 is active/unblocked TF).
    // BFI inserts only bit 0 without leaking bit 1 into IF (bit 9).
    Original = _Bfi(OpSize::i64Bit, 1, FEXCore::X86State::RFLAG_TF_RAW_LOC, Original, GetRFLAG(FEXCore::X86State::RFLAG_TF_RAW_LOC));
  }

  if (FlagsMask & (1U << FEXCore::X86State::RFLAG_DF_RAW_LOC)) {
    Original = _Orlshl(OpSize::i64Bit, Original, GetRFLAG(FEXCore::X86State::RFLAG_DF_RAW_LOC), FEXCore::X86State::RFLAG_DF_RAW_LOC);
  }

  if (FlagsMask & (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC)) {
    Original = _Orlshl(OpSize::i64Bit, Original, GetRFLAG(FEXCore::X86State::RFLAG_OF_RAW_LOC), FEXCore::X86State::RFLAG_OF_RAW_LOC);
  }

  // OR in the SF/ZF (and under APFLG, PF) flags at the end, allowing the shift to fold with the OR.
  if (GetNZ && !FoldAPFLGIntoOriginal) {
    static_assert(FEXCore::X86State::RFLAG_SF_RAW_LOC == (FEXCore::X86State::RFLAG_ZF_RAW_LOC + 1));
    auto NZCV = GetNZCV();
    if (CombineAPFLGPF) {
      static_assert(APFLG_PF_BIT == 26);
      static_assert(FEXCore::X86State::RFLAG_PF_RAW_LOC == 2);
      static_assert(FEXCore::X86State::RFLAG_ZF_RAW_LOC == 6);
      static_assert(FEXCore::X86State::RFLAG_SF_RAW_LOC == 7);
      if (CTX->HostFeatures.SupportsFlagM) {
        // Under FlagM, NZCV[25:0] is always 0. Mask out C/V/AF (bits 29..27) and fold the
        // right shift by 24 into the OR so PF(26)->2, ZF(30)->6, SF(31)->7 in 2 instructions.
        auto NZP = _And(OpSize::i32Bit, NZCV, _InlineConstant(static_cast<uint32_t>(~(0x7U << 27))));
        Original = _Orlshr(OpSize::i64Bit, Original, NZP, 31 - FEXCore::X86State::RFLAG_SF_RAW_LOC);
      } else {
        // Extract NZCV[31:26] = {N(5), Z(4), C(3), V(2), AF(1), PF(0)}, clear C/V/AF (bits 3..1),
        // then shift left by 2 so PF->2, ZF->6, SF->7.
        auto Top6 = _Bfe(OpSize::i32Bit, 6, APFLG_PF_BIT, NZCV);
        auto NZP = _And(OpSize::i32Bit, Top6, _InlineConstant(static_cast<uint32_t>(~0x0EU)));
        Original = _Orlshl(OpSize::i64Bit, Original, NZP, FEXCore::X86State::RFLAG_PF_RAW_LOC);
      }
    } else {
      auto NZ = _And(OpSize::i64Bit, NZCV, _InlineConstant(0b11u << 30));
      Original = _Orlshr(OpSize::i64Bit, Original, NZ, 31 - FEXCore::X86State::RFLAG_SF_RAW_LOC);
    }
  }

  // The constant is OR'ed in at the end, to avoid a pointless or xzr, #2.
  if ((1U << X86State::RFLAG_RESERVED_LOC) & FlagsMask) {
    Original = _Or(OpSize::i64Bit, Original, _InlineConstant(2));
  }

  return Original;
}

void OpDispatchBuilder::CalculateOF(IR::OpSize SrcSize, Ref Res, Ref Src1, Ref Src2, bool Sub) {
  LOGMAN_THROW_A_FMT(SrcSize >= IR::OpSize::i8Bit && SrcSize <= IR::OpSize::i64Bit, "Invalid size");
  const auto OpSize = SrcSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit;
  const uint64_t SignBit = IR::OpSizeAsBits(SrcSize) - 1;
  Ref Anded = nullptr;

  // For add, OF is set iff the sources have the same sign but the destination
  // sign differs. If we know a source sign, we can simplify the expression: if
  // source 2 is known to be positive, we set OF if source 1 is positive and
  // source 2 is negative. Similarly if source 2 is known negative.
  //
  // For sub, OF is set iff the sources have differing signs and the destination
  // sign matches the second source. If source 2 is known positive, set iff
  // source 1 negative and source 2 positive.
  uint64_t Const;
  if (Src1 == Src2) {
    if (Sub) {
      SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(Constant(0));
      return;
    }
    Anded = _Xor(OpSize, Res, Src1);
  } else if (IsValueConstant(WrapNode(Src2), &Const)) {
    bool Negative = (Const & (1ull << SignBit)) != 0;

    if (Negative ^ Sub) {
      Anded = _Andn(OpSize, Src1, Res);
    } else {
      Anded = _Andn(OpSize, Res, Src1);
    }
  } else {
    auto XorOp1 = _Xor(OpSize, Src1, Src2);
    auto XorOp2 = _Xor(OpSize, Res, Src1);

    if (Sub) {
      Anded = _And(OpSize, XorOp2, XorOp1);
    } else {
      Anded = _Andn(OpSize, XorOp2, XorOp1);
    }
  }

  SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(Anded, SignBit, true);
}

Ref OpDispatchBuilder::LoadPFRaw(bool Mask, bool Invert) {
  if (FloatComparePF) {
    Ref PF = _Bfe(OpSize::i32Bit, 1, 9, FloatComparePF);
    return Invert ? PF : _Xor(OpSize::i32Bit, PF, _InlineConstant(1));
  }

  // Most blocks do not read parity, so PF optimization is gated on this flag.
  CurrentHeader->ReadsParity = true;

  if (APFLG()) {
    // Bottom bit is PF if Invert, else !PF, as for the raw parity below.
    if (!Invert && LazyPFInv) {
      return LazyPFInv;
    }
    Ref PF = GetAPFLGBit(APFLG_PF_BIT);
    return Invert ? PF : _Xor(OpSize::i32Bit, PF, Constant(1));
  }

  // Evaluate parity on the deferred raw value.
  return _Parity(GetRFLAG(FEXCore::X86State::RFLAG_PF_RAW_LOC), Mask, Invert);
}

Ref OpDispatchBuilder::LoadAF() {
  if (APFLG()) {
    return GetAPFLGBit(APFLG_AF_BIT);
  }

  // Read the stored value. This is the XOR of the arguments.
  auto AFWord = GetRFLAG(FEXCore::X86State::RFLAG_AF_RAW_LOC);

  // Read the result, stored for PF.
  auto Result = GetRFLAG(FEXCore::X86State::RFLAG_PF_RAW_LOC);

  // What's left is to XOR and extract. This is the deferred part. We
  // specifically use a 64-bit Xor here as we don't need masking.
  return _Bfe(OpSize::i32Bit, 1, 4, _Xor(OpSize::i64Bit, AFWord, Result));
}

void OpDispatchBuilder::FixupAF() {
  LOGMAN_THROW_A_FMT(!APFLG(), "FixupAF with APFLG");

  // The caller has set a desired value of AF in AF[4], regardless of the value
  // of PF. We need to fixup AF[4] so that we get the right value when we XOR in
  // PF[4] later. The easiest solution is to XOR by PF[4], since:
  //
  //  (AF[4] ^ PF[4]) ^ PF[4] = AF[4]

  auto PFRaw = GetRFLAG(FEXCore::X86State::RFLAG_PF_RAW_LOC);
  auto AFRaw = GetRFLAG(FEXCore::X86State::RFLAG_AF_RAW_LOC);

  // Again 64-bit as masking is more expensive.
  Ref XorRes = _Xor(OpSize::i64Bit, AFRaw, PFRaw);
  SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(XorRes);
}

void OpDispatchBuilder::SetAFAndFixup(Ref AF) {
  if (APFLG()) {
    SetAPFLGBits(nullptr, AF);
    return;
  }

  // We have a value of AF, we shift into AF[4].  We need to fixup AF[4] so that
  // we get the right value when we XOR in PF[4] later. The easiest solution is
  // to XOR by PF[4], since:
  //
  //  (AF[4] ^ PF[4]) ^ PF[4] = AF[4]

  auto PFRaw = GetRFLAG(FEXCore::X86State::RFLAG_PF_RAW_LOC);

  Ref XorRes = _XorShift(OpSize::i32Bit, PFRaw, AF, ShiftType::LSL, 4);
  SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(XorRes);
}

void OpDispatchBuilder::CalculatePF(Ref Res) {
  if (APFLG()) {
    // Not computed by the host: insert PF, and AF if it is pending.
    Ref AF = nullptr;
    if (PendingAF.Src1) {
      Ref X = PendingAF.Src1 == PendingAF.Src2 ? Res : _Xor(OpSize::i64Bit, _Xor(OpSize::i64Bit, PendingAF.Src1, PendingAF.Src2), Res);
      AF = _Bfe(OpSize::i32Bit, 1, 4, X);
      PendingAF = {};
    }

    SetAPFLGBits(_Parity(Res, true, true), AF);
    return;
  }

  // Calculation is entirely deferred until load, just store the 8-bit result.
  SetRFLAG<FEXCore::X86State::RFLAG_PF_RAW_LOC>(Res);
}

void OpDispatchBuilder::CalculatePFAFFromHost(Ref Res) {
  if (APFLG()) {
    // The flag operation left x86 PF and AF in NZCV.
    PendingAF = {};
    DropLazyPFAF();
    return;
  }

  CalculatePF(Res);
}

void OpDispatchBuilder::CalculateAF(Ref Src1, Ref Src2) {
  if (APFLG()) {
    // AF needs the result; CalculatePF (or the host) supplies it.
    PendingAF = {Src1, Src2};
    return;
  }

  // We only care about bit 4 in the subsequent XOR. If we'll XOR with 0,
  // there's no sense XOR'ing at all. If we'll XOR with 1, that's just
  // inverting.
  for (unsigned i = 0; i < 2; ++i) {
    Ref SrcA = i ? Src1 : Src2;
    Ref SrcB = i ? Src2 : Src1;

    uint64_t Const;
    if (IsValueConstant(WrapNode(SrcA), &Const)) {
      if (Const & (1u << 4)) {
        SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(_Not(OpSize::i32Bit, SrcB));
      } else {
        SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(SrcB);
      }

      return;
    }
  }

  // We store the XOR of the arguments. At read time, we XOR with the
  // appropriate bit of the result (available as the PF flag) and extract the
  // appropriate bit. Again 64-bit to avoid masking.
  Ref XorRes = Src1 == Src2 ? Constant(0) : _Xor(OpSize::i64Bit, Src1, Src2);
  SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(XorRes);
}

Ref OpDispatchBuilder::IncrementByCarry(OpSize OpSize, Ref Src) {
  // If CF not inverted, we use .cc since the increment happens when the
  // condition is false. If CF inverted, invert to use .cs. A bit mindbendy.
  return _NZCVSelectIncrement(OpSize, CFInverted ? CondClass::UGE : CondClass::ULT, Src, Src);
}

Ref OpDispatchBuilder::CalculateFlags_ADC(IR::OpSize SrcSize, Ref Src1, Ref Src2) {
  auto OpSize = SrcSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit;
  Ref Res;
  bool PFAFFromHost = false;

  if (SrcSize >= OpSize::i32Bit) {
    CalculateAF(Src1, Src2);
    RectifyCarryInvert(false);
    HandleNZCV_RMW();
    Res = _AdcWithFlags(OpSize, Src1, Src2);
    CFInverted = false;
    PFAFFromHost = true;
  } else if (CTX->HostFeatures.SupportsFlagM) {
    // Sign-extend narrow operands to 32-bit so Res = S1 + S2 + CF fits in
    // [-256, 255] (8-bit) or [-65536, 65535] (16-bit). Then:
    //  - Res[Bits-1:0] is the exact unshifted result.
    //  - SETF8/SETF16 sets exact N, Z, and V (= Res[Bits] ^ Res[Bits-1]).
    //  - Unsigned carry out is a[SignBit] ^ b[SignBit] ^ Res[Bits], so
    //    inverted ARM C is ~(a[SignBit] ^ b[SignBit] ^ Res[Bits]).
    const unsigned Bits = IR::OpSizeAsBits(SrcSize);
    const unsigned SignBit = Bits - 1;
    bool SameSrc = (Src1 == Src2);
    // AH..BH reads each get their own shift, even for ADC AH, AH.
    if (SrcSize == OpSize::i8Bit && !SameSrc) {
      const auto HighByteSource = [this](Ref Value) -> Ref {
        const auto* H = GetOpHeader(WrapNode(Value));
        if (H->Op == OP_LSHR && H->Size == OpSize::i32Bit && IsValueInlineConstant(H->Args[1]) &&
            GetOpHeader(H->Args[1])->C<IR::IROp_InlineConstant>()->Constant == 8) {
          return UnwrapNode(H->Args[0]);
        }
        return nullptr;
      };
      Ref Base1 = HighByteSource(Src1);
      SameSrc = Base1 && Base1 == HighByteSource(Src2);
    }
    uint64_t Const = 0;
    const bool IsConst = !SameSrc && IsValueConstant(WrapNode(Src2), &Const);
    const int64_t S2Const = IsConst ? (Bits == 8 ? static_cast<int8_t>(Const) : static_cast<int16_t>(Const)) : 0;

    // For 2*x + CF, bits [Bits:0] depend only on x[Bits-1:0], even
    // with garbage above the operand. SETF and the carry extraction
    // need no higher bits, so doubling needs no sign extension.
    Ref S1 = SameSrc ? Src1 : _Sbfe(OpSize::i32Bit, Bits, 0, Src1).Node;
    Ref S2 = nullptr;
    Ref XorSrc = nullptr;

    if (SameSrc) {
      if (!APFLG()) {
        CalculateAF(S1, S1);
      }
      HandleNZCV_RMW();
      if (!CFInverted) {
        Res = _Adc(OpSize::i32Bit, S1, S1);
      } else {
        Res = _Add(OpSize::i32Bit, IncrementByCarry(OpSize::i32Bit, S1), S1);
      }
    } else if (IsConst) {
      if (!APFLG()) {
        CalculateAF(S1, Src2);
      }
      HandleNZCV_RMW();
      if (S2Const == 0) {
        Res = IncrementByCarry(OpSize::i32Bit, S1);
      } else if (S2Const == -1) {
        if (!CFInverted) {
          // When C_arm == CF_x86: sbc(S1, 0) = S1 - 0 - (1 - CF_x86) = S1 - 1 + CF_x86.
          Res = _Sbb(OpSize::i32Bit, S1, _InlineConstant(0));
        } else {
          // When C_arm == !CF_x86: csetm(UGE) yields -1 when CF==0 and 0 when CF==1,
          // executing in parallel with S1 sign-extension.
          Ref Delta = _NZCVSelect(OpSize::i32Bit, CondClass::UGE, _InlineConstant(0xFFFF'FFFFULL), _InlineConstant(0));
          Res = _Add(OpSize::i32Bit, S1, Delta);
        }
      } else {
        S2 = Constant(static_cast<uint32_t>(static_cast<int32_t>(S2Const)));
        if (!CFInverted) {
          Res = _Adc(OpSize::i32Bit, S1, S2);
        } else {
          // Compute S2 + CF in parallel with S1 sign-extension so S1 -> Res is 1 cycle.
          Res = _Add(OpSize::i32Bit, S1, IncrementByCarry(OpSize::i32Bit, S2));
        }
      }
    } else {
      S2 = _Sbfe(OpSize::i32Bit, Bits, 0, Src2);
      XorSrc = _Xor(OpSize::i32Bit, S1, S2);
      if (!APFLG()) {
        SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(XorSrc);
      }
      HandleNZCV_RMW();
      if (!CFInverted) {
        Res = _Adc(OpSize::i32Bit, S1, S2);
      } else {
        Res = _Add(OpSize::i32Bit, IncrementByCarry(OpSize::i32Bit, S1), S2);
      }
    }

    if (!APFLG()) {
      CalculatePF(Res);
    }

    _SetSmallNZV(SrcSize, Res);

    if (SameSrc) {
      SetCFInverted(_Not(OpSize::i32Bit, Res), Bits, true);
    } else if (IsConst) {
      Ref CFInv = S2Const < 0 ? _XorShift(OpSize::i32Bit, S1, Res, ShiftType::LSR, 1) : _XornShift(OpSize::i32Bit, S1, Res, ShiftType::LSR, 1);
      SetCFInverted(CFInv, SignBit, true);
    } else {
      Ref CFInv = _XornShift(OpSize::i32Bit, XorSrc, Res, ShiftType::LSR, 1);
      SetCFInverted(CFInv, SignBit, true);
    }

    if (APFLG()) {
      Ref AF;
      if (SameSrc) {
        AF = _Bfe(OpSize::i32Bit, 1, 4, Res);
      } else if (IsConst) {
        Ref X = (Const & (1u << 4)) ? _XornShift(OpSize::i32Bit, S1, Res, ShiftType::LSL, 0) : _Xor(OpSize::i32Bit, S1, Res);
        AF = _Bfe(OpSize::i32Bit, 1, 4, X);
      } else {
        AF = _Bfe(OpSize::i32Bit, 1, 4, _Xor(OpSize::i32Bit, XorSrc, Res));
      }
      SetAPFLGBits(_Parity(Res, true, true), AF);
    }
    return Res;
  } else {
    // Top-align narrow operands into bits [31:Shift] of a 32-bit word:
    //   A_filled = (a << Shift) | Fill,  B_with_cf = (b << Shift) + cf
    // Then 32-bit ADDS produces exact Res = Sum >> Shift, N (= SF), C (= CF_out),
    // and V (= OF) for all (a, b, cf). Only Z needs fixup when cf == 0 and Res == 0.
    // When Src2 is a constant c != Mask and c != (Mask >> 1), ((c << Shift) | Fill) + cf
    // cannot cross 0x7FFFFFFF or 0xFFFFFFFF, so Fill folds into the constant (single movn).
    CalculateAF(Src1, Src2);

    const unsigned Bits = IR::OpSizeAsBits(SrcSize);
    const unsigned Shift = 32 - Bits;
    const uint32_t Mask = (1U << Bits) - 1U;
    const uint32_t Fill = (1U << Shift) - 1U;
    const bool SameSrc = (Src1 == Src2);
    uint64_t Const = 0;
    const bool IsConst = !SameSrc && IsValueConstant(WrapNode(Src2), &Const);
    const uint32_t C = static_cast<uint32_t>(Const) & Mask;
    const bool FoldFillIntoConst = IsConst && C != Mask && C != (Mask >> 1);

    Ref AShifted = _Lshl(OpSize::i32Bit, Src1, Constant(Shift));
    Ref AOp;
    Ref BOp;
    if (FoldFillIntoConst) {
      AOp = AShifted;
      BOp = Constant((C << Shift) | Fill);
    } else {
      AOp = _Or(OpSize::i32Bit, AShifted, _InlineConstant(Fill));
      if (SameSrc) {
        BOp = AShifted;
      } else if (IsConst) {
        BOp = Constant(C << Shift);
      } else {
        BOp = _Lshl(OpSize::i32Bit, Src2, Constant(Shift));
      }
    }

    HandleNZCV_RMW();
    Ref BWithCF = IncrementByCarry(OpSize::i32Bit, BOp);
    Ref Sum = _AddWithFlags(OpSize::i32Bit, AOp, BWithCF);
    Ref SavedNZCV = GetNZCV();
    Res = _Lshr(OpSize::i32Bit, Sum, Constant(Shift));

    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, Res, Constant(0));
    Ref ZeroFlag = _NZCVSelect01(CondClass::EQ);
    SetNZCV(_Bfi(OpSize::i32Bit, 1, 30, SavedNZCV, ZeroFlag));
    CFInverted = false;
  }

  if (PFAFFromHost) {
    CalculatePFAFFromHost(Res);
  } else {
    CalculatePF(Res);
  }
  return Res;
}

Ref OpDispatchBuilder::CalculateFlags_SBB(IR::OpSize SrcSize, Ref Src1, Ref Src2) {
  auto OpSize = SrcSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit;

  Ref Res;
  bool SameSrc = Src1 == Src2;
  // AH..BH reads each get their own shift, even for SBB AH, AH.
  if (SrcSize == OpSize::i8Bit && !SameSrc) {
    const auto HighByteSource = [this](Ref Value) -> Ref {
      const auto* H = GetOpHeader(WrapNode(Value));
      if (H->Op == OP_LSHR && H->Size == OpSize::i32Bit && IsValueInlineConstant(H->Args[1]) &&
          GetOpHeader(H->Args[1])->C<IROp_InlineConstant>()->Constant == 8) {
        return UnwrapNode(H->Args[0]);
      }
      return nullptr;
    };
    const Ref Reg = HighByteSource(Src1);
    SameSrc = Reg && Reg == HighByteSource(Src2);
  }

  // x - x - CF is zero or -1 at every width. SBCS therefore sets the
  // narrow N/Z/C/V directly, and the low byte and nibble borrow also
  // match x86 PF/AF, including when the host supplies them via APFLG.
  if (SrcSize >= OpSize::i32Bit || SameSrc) {
    if (SameSrc) {
      // Only carry is an input. Share the inline zero so CalculateAF also folds the operand XOR to zero.
      Src1 = Src2 = _InlineConstant(0);
    }
    CalculateAF(Src1, Src2);
    // Arm's subtraction has inverted CF from x86, so rectify the input and
    // invert the output.
    RectifyCarryInvert(true);
    HandleNZCV_RMW();
    Res = _SbbWithFlags(OpSize, Src1, Src2);
    CFInverted = true;
    CalculatePFAFFromHost(Res);
    return Res;
  } else if (CTX->HostFeatures.SupportsFlagM) {
    // Sign-extend narrow operands to 32-bit so Res = S1 - S2 - CF fits in
    // [-256, 255] (8-bit) or [-65536, 65535] (16-bit). Then:
    //  - Res[Bits-1:0] is the exact unshifted result.
    //  - SETF8/SETF16 sets exact N, Z, and V (= Res[Bits] ^ Res[Bits-1]).
    //  - Unsigned borrow out is a[SignBit] ^ b[SignBit] ^ Res[Bits], so
    //    inverted ARM C is ~(a[SignBit] ^ b[SignBit] ^ Res[Bits]).
    const unsigned Bits = IR::OpSizeAsBits(SrcSize);
    const unsigned SignBit = Bits - 1;
    uint64_t Const = 0;
    const bool IsConst = IsValueConstant(WrapNode(Src2), &Const);
    const int64_t S2Const = IsConst ? (Bits == 8 ? static_cast<int8_t>(Const) : static_cast<int16_t>(Const)) : 0;

    Ref S1 = nullptr;
    Ref S2 = nullptr;
    Ref XorSrc = nullptr;

    if (IsConst) {
      S1 = _Sbfe(OpSize::i32Bit, Bits, 0, Src1);
      if (!APFLG()) {
        CalculateAF(S1, Src2);
      }
      if (S2Const == 0) {
        RectifyCarryInvert(true);
        HandleNZCV_RMW();
        Res = _Sbb(OpSize::i32Bit, S1, _InlineConstant(0));
      } else if (S2Const == -1) {
        // S1 - (-1) - CF_x86 = S1 + (1 - CF_x86) = S1 + C_arm (when CFInverted).
        HandleNZCV_RMW();
        Res = _NZCVSelectIncrement(OpSize::i32Bit, CFInverted ? CondClass::ULT : CondClass::UGE, S1, S1);
      } else {
        // Materialize S2 in parallel with S1 sign-extension so S1/CF -> sbc is 1 cycle.
        S2 = Constant(static_cast<uint32_t>(static_cast<int32_t>(S2Const)));
        RectifyCarryInvert(true);
        HandleNZCV_RMW();
        Res = _Sbb(OpSize::i32Bit, S1, S2);
      }
    } else {
      S1 = _Sbfe(OpSize::i32Bit, Bits, 0, Src1);
      S2 = _Sbfe(OpSize::i32Bit, Bits, 0, Src2);
      XorSrc = _Xor(OpSize::i32Bit, S1, S2);
      if (!APFLG()) {
        SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(XorSrc);
      }
      RectifyCarryInvert(true);
      HandleNZCV_RMW();
      Res = _Sbb(OpSize::i32Bit, S1, S2);
    }

    if (!APFLG()) {
      CalculatePF(Res);
    }

    _SetSmallNZV(SrcSize, Res);

    if (IsConst) {
      Ref CFInv = S2Const < 0 ? _XorShift(OpSize::i32Bit, S1, Res, ShiftType::LSR, 1) : _XornShift(OpSize::i32Bit, S1, Res, ShiftType::LSR, 1);
      SetCFInverted(CFInv, SignBit, true);
    } else {
      Ref CFInv = _XornShift(OpSize::i32Bit, XorSrc, Res, ShiftType::LSR, 1);
      SetCFInverted(CFInv, SignBit, true);
    }

    if (APFLG()) {
      Ref AF;
      if (IsConst) {
        Ref X = (Const & (1u << 4)) ? _XornShift(OpSize::i32Bit, S1, Res, ShiftType::LSL, 0) : _Xor(OpSize::i32Bit, S1, Res);
        AF = _Bfe(OpSize::i32Bit, 1, 4, X);
      } else {
        AF = _Bfe(OpSize::i32Bit, 1, 4, _Xor(OpSize::i32Bit, XorSrc, Res));
      }
      SetAPFLGBits(_Parity(Res, true, true), AF);
    }
    return Res;
  } else {
    CalculateAF(Src1, Src2);

    const unsigned Bits = IR::OpSizeAsBits(SrcSize);
    const unsigned Shift = 32 - Bits;
    const uint32_t Mask = (1U << Bits) - 1U;
    uint64_t Const = 0;
    const bool IsConst = IsValueConstant(WrapNode(Src2), &Const);

    // Top-align narrow operands into bits [31:Shift] of a 32-bit word:
    //   A_shifted = a << Shift,  B_with_cf = (b << Shift) + cf
    // Then 32-bit SUBS produces exact Res = Diff >> Shift, N (= SF), C (= !CF_out),
    // and V (= OF) for all (a, b, cf). Only Z needs fixup when cf == 1 and Res == 0.
    Ref AShifted = _Lshl(OpSize::i32Bit, Src1, Constant(Shift));
    HandleNZCV_RMW();
    Ref BWithCF;
    if (IsConst) {
      const uint32_t C = static_cast<uint32_t>(Const) & Mask;
      if (C == 0) {
        BWithCF = _NZCVSelect(OpSize::i32Bit, CFInverted ? CondClass::ULT : CondClass::UGE, _InlineConstant(1), _InlineConstant(0));
      } else {
        BWithCF = IncrementByCarry(OpSize::i32Bit, Constant(C << Shift));
      }
    } else {
      BWithCF = IncrementByCarry(OpSize::i32Bit, _Lshl(OpSize::i32Bit, Src2, Constant(Shift)));
    }

    Ref Diff = _SubWithFlags(OpSize::i32Bit, AShifted, BWithCF);
    Ref SavedNZCV = GetNZCV();
    Res = _Lshr(OpSize::i32Bit, Diff, Constant(Shift));

    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, Res, Constant(0));
    Ref ZeroFlag = _NZCVSelect01(CondClass::EQ);
    SetNZCV(_Bfi(OpSize::i32Bit, 1, 30, SavedNZCV, ZeroFlag));
    CFInverted = true;
    CalculatePF(Res);
  }
  return Res;
}

Ref OpDispatchBuilder::CalculateFlags_SUB(IR::OpSize SrcSize, Ref Src1, Ref Src2, bool UpdateCF) {
  // Stash CF before stomping over it
  auto OldCFInv = UpdateCF ? nullptr : GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC, true);

  HandleNZCVWrite();

  CalculateAF(Src1, Src2);

  Ref Res;
  if (SrcSize >= OpSize::i32Bit) {
    // SubWithFlags turns a negative constant into an add of its negation (C
    // and V are unchanged by that), but the host then computes AF from the
    // negated operand. Under APFLG keep the subtract so AF is x86's.
    Res = APFLG() ? _SubWithFlags(SrcSize, Src1, Src2) : SubWithFlags(SrcSize, Src1, Src2);
    CalculatePFAFFromHost(Res);
  } else {
    _SubNZCV(SrcSize, Src1, Src2);
    if (APFLG()) {
      // Narrow SubNZCV sets NZCV via top-aligned shifts, which clobbers
      // APFLG PF/AF. Recompute PF/AF from the unshifted operands; RFCE drops
      // this op when PF/AF are dead or when SubNZCV is promoted to 32-bit.
      _APFLGFromCompare(Src1, Src2, false);
    }
    Res = Sub(OpSize::i32Bit, Src1, Src2);
    if (APFLG()) {
      CalculatePFAFFromHost(Res);
    } else {
      CalculatePF(Res);
    }
  }

  // If we're updating CF, we need it to be inverted because SubNZCV is inverted
  // from x86. If we're not updating CF, we need to restore the CF since we
  // stomped over it.
  if (UpdateCF) {
    CFInverted = true;
  } else {
    SetCFInverted(OldCFInv);
  }

  return Res;
}

Ref OpDispatchBuilder::CalculateFlags_ADD(IR::OpSize SrcSize, Ref Src1, Ref Src2, bool UpdateCF) {
  // Stash CF before stomping over it
  auto OldCFInv = UpdateCF ? nullptr : GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC, true);

  HandleNZCVWrite();

  CalculateAF(Src1, Src2);

  Ref Res;
  if (SrcSize >= OpSize::i32Bit) {
    // As in CalculateFlags_SUB: the add-to-subtract rewrite changes AF.
    Res = APFLG() ? _AddWithFlags(SrcSize, Src1, Src2) : AddWithFlags(SrcSize, Src1, Src2);
    CalculatePFAFFromHost(Res);
  } else {
    _AddNZCV(SrcSize, Src1, Src2);
    if (APFLG()) {
      // As in CalculateFlags_SUB.
      _APFLGFromCompare(Src1, Src2, true);
    }
    Res = Add(OpSize::i32Bit, Src1, Src2);
    if (APFLG()) {
      CalculatePFAFFromHost(Res);
    } else {
      CalculatePF(Res);
    }
  }

  // We stomped over CF while calculation flags, restore it.
  if (UpdateCF) {
    // Adds match between x86 and arm64.
    CFInverted = false;
  } else {
    SetCFInverted(OldCFInv);
  }

  return Res;
}

void OpDispatchBuilder::CalculateFlags_MUL(IR::OpSize SrcSize, Ref Res, Ref High) {
  HandleNZCVWrite();
  InvalidatePF_AF();

  // CF and OF are set iff the full signed product does not fit in SrcSize
  // (i.e. upper bits are not all copies of the SrcSize sign bit).
  switch (SrcSize) {
  case OpSize::i8Bit:
  case OpSize::i16Bit:
    // Full signed product of 8x8 or 16x16 fits in int32_t; compare against
    // its low 8/16 bits sign-extended to 32 bits (`cmp wP, wP, sxtb/sxth`).
    _SubExtNZCV(OpSize::i32Bit, Res, Res, SrcSize, true);
    break;
  case OpSize::i32Bit:
    // Full signed product of 32x32 lives in 64-bit Res (`smull`); compare
    // against its low 32 bits sign-extended to 64 bits (`cmp xP, wP, sxtw`).
    _SubExtNZCV(OpSize::i64Bit, Res, Res, OpSize::i32Bit, true);
    break;
  case OpSize::i64Bit:
    // Full signed product of 64x64 is High:Res; compare High against the sign
    // extension of Res (`cmp xHigh, xRes, asr #63`).
    _SubShiftNZCV(OpSize::i64Bit, High, Res, ShiftType::ASR, 63);
    break;
  default: FEX_UNREACHABLE;
  }

  // If no overflow (EQ), evaluate 0 - 0 -> nZCv (CF_x86 = !C = 0, OF = V = 0).
  // Else (NE), force nzcV (CF_x86 = !C = 1, OF = V = 1). Since SF/ZF are
  // undefined, this matches our inverted-carry convention cleanly.
  auto Zero = _InlineConstant(0);
  _CondSubNZCV(OpSize::i64Bit, Zero, Zero, CondClass::EQ, 0x1 /* nzcV */);
  CFInverted = true;
}

void OpDispatchBuilder::CalculateFlags_UMUL(Ref High, uint32_t HighMask) {
  HandleNZCVWrite();
  InvalidatePF_AF();

  auto Zero = _InlineConstant(0);
  if (HighMask != 0) {
    // 8/16-bit unsigned multiply: test the upper half of the widening 32-bit
    // product directly via a single logical-immediate `tst wP, #HighMask`.
    _TestNZ(OpSize::i32Bit, High, _InlineConstant(HighMask));

    // If upper half is zero (EQ), evaluate 0 - 0 -> nZCv. Else force nzcV.
    _CondSubNZCV(OpSize::i64Bit, Zero, Zero, CondClass::EQ, 0x1 /* nzcV */);
  } else {
    const auto Size = GetOpSize(High);

    // CF and OF are set if the result of the operation can't be fit in to the destination register
    // The result register will be all zero if it can't fit due to how multiplication behaves
    _SubNZCV(Size, High, Zero);

    // If High = 0, then sets to nZCv. Else sets to nzcV. Since SF/ZF undefined,
    // this does what we need.
    _CondSubNZCV(Size, Zero, Zero, CondClass::EQ, 0x1 /* nzcV */);
  }
  CFInverted = true;
}

void OpDispatchBuilder::CalculateFlags_Logical(IR::OpSize SrcSize, Ref Res) {
  InvalidateAF();
  SetNZP_ZeroCV(SrcSize, Res);
}

void OpDispatchBuilder::CalculateFlags_ShiftLeftImmediate(IR::OpSize SrcSize, Ref UnmaskedRes, Ref Src1, uint64_t Shift, bool DoubleWide) {
  // No flags changed if shift is zero
  if (Shift == 0) {
    return;
  }

  const auto SrcSizeBits = IR::OpSizeAsBits(SrcSize);

  if (!DoubleWide && Shift >= SrcSizeBits) {
    // Narrow single-wide shift >= operand width guarantees an all-zero architectural result:
    // SF=0, ZF=1, CF=0, OF=0, PF=1, AF=undefined.
    HandleNZ00Write();
    InvalidateAF();
    auto InlineZero = _InlineConstant(0);
    CalculatePFAFFromHost(_SubWithFlags(OpSize::i32Bit, InlineZero, InlineZero));
    CFInverted = true;
    return;
  }

  if (Shift == 1 && SrcSize >= OpSize::i32Bit) {
    // For 32/64-bit left-shift-by-1 (e.g. SHLD r32/r64, r32/r64, 1), UnmaskedRes = 2*Src1 + UnmaskedRes[0].
    // Evaluating ADCS(Src1, Src1, C = UnmaskedRes[0]) produces exact SF, ZF, CF (non-inverted),
    // OF (= Src1[MSB] ^ UnmaskedRes[MSB]), and APFLG PF in one flag-setting instruction.
    HandleNZCVWrite();
    if (CTX->HostFeatures.SupportsFlagM) {
      _RmifNZCV(UnmaskedRes, 63, 0b0010 /* nzCv */);
    } else {
      Ref CarryBit = _And(OpSize::i32Bit, UnmaskedRes, _InlineConstant(1));
      _SubNZCV(OpSize::i32Bit, CarryBit, _InlineConstant(1));
    }
    _AdcNZCV(SrcSize, Src1, Src1);
    CFInverted = false;
    CalculatePFAFFromHost(UnmaskedRes);
    InvalidateAF();
    return;
  }

  auto OpSize = SrcSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit;

  SetNZ_ZeroCV(SrcSize, UnmaskedRes);

  // CF
  {
    // Extract the last bit shifted in to CF. Shift is already masked, but for
    // 8/16-bit it might be >= SrcSizeBits, in which case CF is cleared. There's
    // nothing to do in that case since we already cleared CF above.
    //
    // - Double-wide shift has UB when shift is GREATER-THAN operand.
    // - Single-wide shift has UB when shift is GREATER-THAN-EQUAL operand.
    const bool ShouldSetCF = DoubleWide ? (Shift <= SrcSizeBits) : (Shift < SrcSizeBits);
    if (ShouldSetCF) {
      SetCFDirect(Src1, SrcSizeBits - Shift, true);
    }
  }

  CalculatePFAFFromHost(UnmaskedRes);
  InvalidateAF();

  // OF
  // In the case of left shift. OF is only set from the result of <Top Source Bit> XOR <Top Result Bit>
  if (Shift == 1) {
    auto Xor = _Xor(OpSize, UnmaskedRes, Src1);
    SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(Xor, SrcSizeBits - 1, true);
  } else {
    // Undefined, we choose to zero as part of SetNZ_ZeroCV
  }
}

Ref OpDispatchBuilder::InvertedCFForShiftRight(IR::OpSize SrcSize, Ref Src, uint64_t Shift) {
  // 8/16-bit results are inserted into the destination, and without APFLG the
  // PF copy needs a register for the result anyway: nothing to save there.
  if (!APFLG() || Shift == 0 || SrcSize < OpSize::i32Bit) {
    return nullptr;
  }

  return _Xor(OpSize::i64Bit, Src, _InlineConstant(1ull << (Shift - 1)));
}

void OpDispatchBuilder::SetCFForShiftRight(Ref Src1, uint64_t Shift, Ref InvertedCF) {
  // Extract the last bit shifted out in to CF
  if (InvertedCF) {
    SetCFInverted(InvertedCF, Shift - 1, true);
  } else {
    SetCFDirect(Src1, Shift - 1, true);
  }
}

void OpDispatchBuilder::CalculateFlags_SignShiftRightImmediate(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift, Ref InvertedCF) {
  // No flags changed if shift is zero
  if (Shift == 0) {
    return;
  }

  // Narrow immediate SAR produces a sign-extended 32-bit value via SBFX, so 32-bit cmp #0
  // matches narrow SF/ZF/PF directly (avoiding narrow shift + APFLG extra test).
  SetNZ_ZeroCV(std::max(SrcSize, OpSize::i32Bit), Res);
  SetCFForShiftRight(Src1, Shift, InvertedCF);

  CalculatePFAFFromHost(Res);
  InvalidateAF();

  // OF
  // Only defined when Shift is 1 else undefined. Only is set if the top bit was set to 1 when
  // shifted So it is set to zero.  In the undefined case we choose to zero as well. Since it was
  // already zeroed there's nothing to do here.
}

void OpDispatchBuilder::CalculateFlags_ShiftRightImmediateCommon(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift, Ref InvertedCF) {
  // Set SF and PF. Clobbers OF, but OF only defined for Shift = 1 where it is
  // set below.
  SetNZ_ZeroCV(SrcSize, Res);
  SetCFForShiftRight(Src1, Shift, InvertedCF);

  CalculatePFAFFromHost(Res);
  InvalidateAF();
}

void OpDispatchBuilder::CalculateFlags_ShiftRightImmediate(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift, Ref InvertedCF) {
  // No flags changed if shift is zero
  if (Shift == 0) {
    return;
  }

  if (Shift == 1 && SrcSize >= OpSize::i32Bit) {
    if (SrcSize == OpSize::i64Bit && CTX->HostFeatures.SupportsFlagM) {
      // For 64-bit shr by 1, bit 0 is shifted into CF (inverted in CFSource = Src1 ^ 1)
      // and bit 63 is shifted into OF (unchanged in CFSource). Rotating right by 63
      // aligns bit 0 -> C (bit 1) and bit 63 -> V (bit 0), setting both in a single RMIF.
      SetNZ_ZeroCV(SrcSize, Res);
      Ref CFSource = InvertedCF ? InvertedCF : _Xor(OpSize::i64Bit, Src1, _InlineConstant(1));
      if (NZCVDirty && CachedNZCV) {
        _StoreNZCV(CachedNZCV);
      }
      CachedNZCV = nullptr;
      NZCVDirty = false;
      _RmifNZCV(CFSource, 63, 0b0011 /* nzCV */);
      CFInverted = true;
      CalculatePFAFFromHost(Res);
      InvalidateAF();
      return;
    }

    if (!CTX->HostFeatures.SupportsFlagM) {
      // On non-FlagM, rotate CFSource = Src1 ^ 1 right by (Bits - 1) so bit 0 (!NewCF)
      // lands in bit 1 and bit (Bits - 1) (NewOF) lands in bit 0, then insert both with one 2-bit BFI.
      const auto Bits = IR::OpSizeAsBits(SrcSize);
      SetNZ_ZeroCV(SrcSize, Res);
      Ref CFSource = InvertedCF ? InvertedCF : _Xor(SrcSize, Src1, _InlineConstant(1));
      Ref CV2 = _Ror(SrcSize, CFSource, Constant(Bits - 1));
      SetNZCV(_Bfi(OpSize::i32Bit, 2, 28, GetNZCV(), CV2));
      CFInverted = true;
      CalculatePFAFFromHost(Res);
      InvalidateAF();
      return;
    }
  }

  // Narrow immediate SHR produces a zero-extended 32-bit value via UBFX (or 0) with sign bit 0,
  // so 32-bit cmp #0 matches narrow SF/ZF/PF directly. (SHRD retains narrow SetNZ_ZeroCV.)
  CalculateFlags_ShiftRightImmediateCommon(std::max(SrcSize, OpSize::i32Bit), Res, Src1, Shift, InvertedCF);

  // OF
  {
    // Only defined when Shift is 1 else undefined
    // Is set to the MSB of the original value, which InvertedCF keeps (it flips bit 0).
    if (Shift == 1) {
      SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(InvertedCF ? InvertedCF : Src1, IR::OpSizeAsBits(SrcSize) - 1, true);
    }
  }
}

void OpDispatchBuilder::CalculateFlags_ShiftRightDoubleImmediate(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift) {
  // No flags changed if shift is zero
  if (Shift == 0) {
    return;
  }

  const auto OpSize = SrcSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit;
  CalculateFlags_ShiftRightImmediateCommon(SrcSize, Res, Src1, Shift);

  // OF
  {
    // Only defined when Shift is 1 else undefined
    // Is set if the MSB bit changes.
    // XOR of Result and Src1
    if (Shift == 1) {
      auto val = _Xor(OpSize, Src1, Res);
      SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(val, IR::OpSizeAsBits(SrcSize) - 1, true);
    }
  }
}

void OpDispatchBuilder::CalculateFlags_ZCNT(IR::OpSize SrcSize, Ref Result) {
  // OF, SF, AF, PF are undefined; ZF = (Result == 0), CF = (Result == Bits).
  // Result is in [0, Bits] where Bits is 16, 32, or 64.
  // SubNZCV(Result, Bits) sets Z=1 iff Result == Bits.
  // CondSubNZCV(Result, 0, NEQ, 0) then sets:
  //   Result == Bits:    NZCV = 0b0000 (N=0, Z=0, C=0 -> x86 CF=1, V=0)
  //   Result == 0:       NZCV = 0b0110 (N=0, Z=1, C=1 -> x86 CF=0, V=0)
  //   0 < Result < Bits: NZCV = 0b0010 (N=0, Z=0, C=1 -> x86 CF=0, V=0)
  HandleNZCVWrite();
  const auto OpSize = SrcSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit;
  const uint64_t Bits = IR::OpSizeAsBits(SrcSize);
  _SubNZCV(OpSize, Result, _InlineConstant(Bits));
  _CondSubNZCV(OpSize, Result, _InlineConstant(0), CondClass::NEQ, 0);
  InvalidatePF_AF();
  CFInverted = true;
}

} // namespace FEXCore::IR
