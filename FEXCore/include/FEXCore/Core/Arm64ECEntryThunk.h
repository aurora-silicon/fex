// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Core/SignalDelegator.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>

namespace FEXCore {

// Standard ARM64EC `$ientry_thunk` shapes that can be executed directly by FEX's
// fused `.seh_proc` entry/return bridges (`ExitFunctionECFused_<Kind>`), eliminating
// the DLL's `$ientry_thunk` indirect branch, GOT load, and global flag check.
//
// `Void4`/`Int4` take 0..4 integer/FP args with no register re-packing (0 stack args).
// `Void5..8`/`Int5..8` additionally load 1..4 64-bit integer stack args from [x4 + 0x20..0x38]
// into x4..x7. `Int*` copies `x0` -> `x8` (RAX) on return; `Void*` does not.
// `VoidFmov*`/`IntFmov*` pack positional x64 XMM1..XMM3 (`s1..s3`/`d1..d3`) into ARM64
// `s0..s2`/`d0..d1` for mixed integer+FP calls (e.g. COM/DX12 methods taking `this` + floats).
// `Sret0..3` handle hidden struct-return (`x8` indirect result pointer from x64 RCX/`x0`,
// preserved in `x19` and returned in x64 RAX/`x8`, shifting 0..3 remaining integer args).
enum class Arm64ECStandardEntryThunkKind : uint8_t {
  None = 0,
  Void4,
  Int4,
  Void5,
  Int5,
  Void6,
  Int6,
  Void7,
  Int7,
  Void8,
  Int8,
  VoidFmovS0S1,
  IntFmovS0S1,
  VoidFmovS0S1_S1S2,
  IntFmovS0S1_S1S2,
  VoidFmovS0S1_S1S2_S2S3,
  IntFmovS0S1_S1S2_S2S3,
  VoidFmovS0S2,
  IntFmovS0S2,
  VoidFmovS0S2_S1S3,
  IntFmovS0S2_S1S3,
  VoidFmovS0S3,
  IntFmovS0S3,
  VoidFmovD0D1,
  IntFmovD0D1,
  VoidFmovD0D1_D1D2,
  VoidFmovD0D2,
  Sret0,
  Sret1,
  Sret2,
  Sret3,
  // Zero-FPCR, zero-QSave variants of Void4..Int8 and Sret0..Sret3 for verified native
  // leaves that execute zero FP instructions and never touch v6..v31 (pure GPR + optional
  // volatile integer AdvSIMD v0..v5, loops, stack frames, multi-writes, and verified
  // same-image direct sub-targets).
  NoFPVoid4,
  NoFPInt4,
  NoFPVoid5,
  NoFPInt5,
  NoFPVoid6,
  NoFPInt6,
  NoFPVoid7,
  NoFPInt7,
  NoFPVoid8,
  NoFPInt8,
  NoFPSret0,
  NoFPSret1,
  NoFPSret2,
  NoFPSret3,
  // Zero-FPCR variants (with full q6..q15 save/restore) of Void4..Int8 and Sret0..Sret3
  // for verified native functions that execute zero FPCR-dependent instructions but may
  // use non-volatile SIMD registers (v6..v31) for integer/bitwise/load/store/memcpy ops.
  NoFPCRVoid4,
  NoFPCRInt4,
  NoFPCRVoid5,
  NoFPCRInt5,
  NoFPCRVoid6,
  NoFPCRInt6,
  NoFPCRVoid7,
  NoFPCRInt7,
  NoFPCRVoid8,
  NoFPCRInt8,
  NoFPCRSret0,
  NoFPCRSret1,
  NoFPCRSret2,
  NoFPCRSret3,
  Count,
};

constexpr size_t ARM64EC_FUSED_ENTRY_COUNT = static_cast<size_t>(Arm64ECStandardEntryThunkKind::Count) - 1;
static_assert(ARM64EC_FUSED_ENTRY_COUNT == 58);

constexpr bool IsNoFPFusedEntryKind(Arm64ECStandardEntryThunkKind Kind) {
  return Kind >= Arm64ECStandardEntryThunkKind::NoFPVoid4 && Kind <= Arm64ECStandardEntryThunkKind::NoFPSret3;
}

constexpr bool IsNoFPCRFusedEntryKind(Arm64ECStandardEntryThunkKind Kind) {
  return Kind >= Arm64ECStandardEntryThunkKind::NoFPCRVoid4 && Kind <= Arm64ECStandardEntryThunkKind::NoFPCRSret3;
}

constexpr bool IsZeroFPCRFusedEntryKind(Arm64ECStandardEntryThunkKind Kind) {
  return IsNoFPFusedEntryKind(Kind) || IsNoFPCRFusedEntryKind(Kind);
}

constexpr Arm64ECStandardEntryThunkKind ToNoFPFusedEntryKind(Arm64ECStandardEntryThunkKind Kind) {
  switch (Kind) {
  case Arm64ECStandardEntryThunkKind::Void4: return Arm64ECStandardEntryThunkKind::NoFPVoid4;
  case Arm64ECStandardEntryThunkKind::Int4: return Arm64ECStandardEntryThunkKind::NoFPInt4;
  case Arm64ECStandardEntryThunkKind::Void5: return Arm64ECStandardEntryThunkKind::NoFPVoid5;
  case Arm64ECStandardEntryThunkKind::Int5: return Arm64ECStandardEntryThunkKind::NoFPInt5;
  case Arm64ECStandardEntryThunkKind::Void6: return Arm64ECStandardEntryThunkKind::NoFPVoid6;
  case Arm64ECStandardEntryThunkKind::Int6: return Arm64ECStandardEntryThunkKind::NoFPInt6;
  case Arm64ECStandardEntryThunkKind::Void7: return Arm64ECStandardEntryThunkKind::NoFPVoid7;
  case Arm64ECStandardEntryThunkKind::Int7: return Arm64ECStandardEntryThunkKind::NoFPInt7;
  case Arm64ECStandardEntryThunkKind::Void8: return Arm64ECStandardEntryThunkKind::NoFPVoid8;
  case Arm64ECStandardEntryThunkKind::Int8: return Arm64ECStandardEntryThunkKind::NoFPInt8;
  case Arm64ECStandardEntryThunkKind::Sret0: return Arm64ECStandardEntryThunkKind::NoFPSret0;
  case Arm64ECStandardEntryThunkKind::Sret1: return Arm64ECStandardEntryThunkKind::NoFPSret1;
  case Arm64ECStandardEntryThunkKind::Sret2: return Arm64ECStandardEntryThunkKind::NoFPSret2;
  case Arm64ECStandardEntryThunkKind::Sret3: return Arm64ECStandardEntryThunkKind::NoFPSret3;
  default: return Arm64ECStandardEntryThunkKind::None;
  }
}

constexpr Arm64ECStandardEntryThunkKind ToNoFPCRFusedEntryKind(Arm64ECStandardEntryThunkKind Kind) {
  switch (Kind) {
  case Arm64ECStandardEntryThunkKind::Void4: return Arm64ECStandardEntryThunkKind::NoFPCRVoid4;
  case Arm64ECStandardEntryThunkKind::Int4: return Arm64ECStandardEntryThunkKind::NoFPCRInt4;
  case Arm64ECStandardEntryThunkKind::Void5: return Arm64ECStandardEntryThunkKind::NoFPCRVoid5;
  case Arm64ECStandardEntryThunkKind::Int5: return Arm64ECStandardEntryThunkKind::NoFPCRInt5;
  case Arm64ECStandardEntryThunkKind::Void6: return Arm64ECStandardEntryThunkKind::NoFPCRVoid6;
  case Arm64ECStandardEntryThunkKind::Int6: return Arm64ECStandardEntryThunkKind::NoFPCRInt6;
  case Arm64ECStandardEntryThunkKind::Void7: return Arm64ECStandardEntryThunkKind::NoFPCRVoid7;
  case Arm64ECStandardEntryThunkKind::Int7: return Arm64ECStandardEntryThunkKind::NoFPCRInt7;
  case Arm64ECStandardEntryThunkKind::Void8: return Arm64ECStandardEntryThunkKind::NoFPCRVoid8;
  case Arm64ECStandardEntryThunkKind::Int8: return Arm64ECStandardEntryThunkKind::NoFPCRInt8;
  case Arm64ECStandardEntryThunkKind::Sret0: return Arm64ECStandardEntryThunkKind::NoFPCRSret0;
  case Arm64ECStandardEntryThunkKind::Sret1: return Arm64ECStandardEntryThunkKind::NoFPCRSret1;
  case Arm64ECStandardEntryThunkKind::Sret2: return Arm64ECStandardEntryThunkKind::NoFPCRSret2;
  case Arm64ECStandardEntryThunkKind::Sret3: return Arm64ECStandardEntryThunkKind::NoFPCRSret3;
  default: return Arm64ECStandardEntryThunkKind::None;
  }
}

constexpr Arm64ECStandardEntryThunkKind BaseFusedEntryKind(Arm64ECStandardEntryThunkKind Kind) {
  switch (Kind) {
  case Arm64ECStandardEntryThunkKind::NoFPVoid4:
  case Arm64ECStandardEntryThunkKind::NoFPCRVoid4: return Arm64ECStandardEntryThunkKind::Void4;
  case Arm64ECStandardEntryThunkKind::NoFPInt4:
  case Arm64ECStandardEntryThunkKind::NoFPCRInt4: return Arm64ECStandardEntryThunkKind::Int4;
  case Arm64ECStandardEntryThunkKind::NoFPVoid5:
  case Arm64ECStandardEntryThunkKind::NoFPCRVoid5: return Arm64ECStandardEntryThunkKind::Void5;
  case Arm64ECStandardEntryThunkKind::NoFPInt5:
  case Arm64ECStandardEntryThunkKind::NoFPCRInt5: return Arm64ECStandardEntryThunkKind::Int5;
  case Arm64ECStandardEntryThunkKind::NoFPVoid6:
  case Arm64ECStandardEntryThunkKind::NoFPCRVoid6: return Arm64ECStandardEntryThunkKind::Void6;
  case Arm64ECStandardEntryThunkKind::NoFPInt6:
  case Arm64ECStandardEntryThunkKind::NoFPCRInt6: return Arm64ECStandardEntryThunkKind::Int6;
  case Arm64ECStandardEntryThunkKind::NoFPVoid7:
  case Arm64ECStandardEntryThunkKind::NoFPCRVoid7: return Arm64ECStandardEntryThunkKind::Void7;
  case Arm64ECStandardEntryThunkKind::NoFPInt7:
  case Arm64ECStandardEntryThunkKind::NoFPCRInt7: return Arm64ECStandardEntryThunkKind::Int7;
  case Arm64ECStandardEntryThunkKind::NoFPVoid8:
  case Arm64ECStandardEntryThunkKind::NoFPCRVoid8: return Arm64ECStandardEntryThunkKind::Void8;
  case Arm64ECStandardEntryThunkKind::NoFPInt8:
  case Arm64ECStandardEntryThunkKind::NoFPCRInt8: return Arm64ECStandardEntryThunkKind::Int8;
  case Arm64ECStandardEntryThunkKind::NoFPSret0:
  case Arm64ECStandardEntryThunkKind::NoFPCRSret0: return Arm64ECStandardEntryThunkKind::Sret0;
  case Arm64ECStandardEntryThunkKind::NoFPSret1:
  case Arm64ECStandardEntryThunkKind::NoFPCRSret1: return Arm64ECStandardEntryThunkKind::Sret1;
  case Arm64ECStandardEntryThunkKind::NoFPSret2:
  case Arm64ECStandardEntryThunkKind::NoFPCRSret2: return Arm64ECStandardEntryThunkKind::Sret2;
  case Arm64ECStandardEntryThunkKind::NoFPSret3:
  case Arm64ECStandardEntryThunkKind::NoFPCRSret3: return Arm64ECStandardEntryThunkKind::Sret3;
  default: return Kind;
  }
}

struct Arm64ECEntryThunkVerification {
  Arm64ECStandardEntryThunkKind Kind {Arm64ECStandardEntryThunkKind::None};
  // Resolved address of the GOT/IAT slot loaded via `adrp`+`ldr` for `__os_arm64x_dispatch_ret`.
  uint64_t GotSlotAddress {};
  // Exact verified byte length of the `$ientry_thunk` (from `stp q6, q7` through `br xDst`).
  uint32_t VerifiedBytes {};
};

namespace Detail {

  constexpr int64_t SignExtendEntryBits(uint64_t Val, unsigned Bits) {
    const uint64_t SignBit = 1ULL << (Bits - 1U);
    const uint64_t Mask = (1ULL << Bits) - 1ULL;
    Val &= Mask;
    return static_cast<int64_t>((Val ^ SignBit) - SignBit);
  }

  constexpr bool IsFusedArgLoadReg(uint32_t Reg) {
    return (Reg >= 4U && Reg <= 8U) || (Reg >= 10U && Reg <= 17U);
  }

} // namespace Detail

// Verifies that the 14 bytes at `Address` are an unmodified, 16-byte aligned ARM64EC
// `.hexpthk` fast-forward sequence:
//   48 8b c4          mov rax, rsp
//   48 89 58 20       mov [rax + 0x20], rbx
//   55                push rbp
//   5d                pop rbp
//   e9 <rel32>        jmp NativeEC
// On match, writes the jump target into `OutTarget` and returns true.
inline bool IsUnmodifiedArm64ECFfs(uint64_t Address, const uint8_t Bytes[14], uint64_t& OutTarget) {
  if (!Bytes || (Address & 0xFULL) != 0) {
    return false;
  }
  static constexpr uint8_t ExpectedPrefix[10] = {0x48, 0x8B, 0xC4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5D, 0xE9};
  if (std::memcmp(Bytes, ExpectedPrefix, sizeof(ExpectedPrefix)) != 0) {
    return false;
  }
  int32_t Rel32 {};
  std::memcpy(&Rel32, Bytes + sizeof(ExpectedPrefix), sizeof(Rel32));
  const int64_t Target = static_cast<int64_t>(Address + 14ULL) + static_cast<int64_t>(Rel32);
  if (Target <= 0) {
    return false;
  }
  OutTarget = static_cast<uint64_t>(Target);
  return true;
}

// Verifies that `Insns[0..MaxInsns)` at `ThunkAddr` is a standard ARM64EC `$ientry_thunk`:
//   - Standard 176-byte q6..q15/fp/lr frame with either 0..4 64-bit stack args OR verified
//     mixed Int+FP `fmov s/d` register packing on `s0..s3`/`d0..d3`, `blr x9`, `adrp+ldr` of
//     `__os_arm64x_dispatch_ret`, optional `mov x8, x0`, exact epilogue, and `br xDst`.
//   - Standard 192-byte q6..q15/x19/fp/lr `sret` frame (`x19=x0, x8=x0`, 0..3 shifted int args
//     `x0..x2 <- x1..x3`), `blr x9`, `adrp+ldr` of `__os_arm64x_dispatch_ret`, `mov x8, x19`,
//     exact epilogue, and `br xDst`.
//
// Rejects HVA/vararg/9+-arg/custom thunks. Callers MUST still verify that
// `*(uint64_t*)Result.GotSlotAddress == &RetToEntryThunk` in either a read-only image page
// or the image's PE CHPE `IMAGE_ARM64EC_METADATA::__os_arm64x_dispatch_ret` slot.
inline Arm64ECEntryThunkVerification VerifyArm64ECEntryThunk(const uint32_t* Insns, size_t MaxInsns, uint64_t ThunkAddr) {
  Arm64ECEntryThunkVerification Fail {};
  if (!Insns || (ThunkAddr & 3ULL) != 0 || MaxInsns < 17) {
    return Fail;
  }

  static constexpr uint32_t Prologue[7] = {
    0xADBA9FE6U, // stp q6,  q7,  [sp, #-176]!
    0xAD0127E8U, // stp q8,  q9,  [sp, #32]
    0xAD022FEAU, // stp q10, q11, [sp, #64]
    0xAD0337ECU, // stp q12, q13, [sp, #96]
    0xAD043FEEU, // stp q14, q15, [sp, #128]
    0xA90A7BFDU, // stp x29, x30, [sp, #160]
    0x910283FDU, // add x29, sp, #160
  };
  static constexpr uint32_t SretPrologue[8] = {
    0xADBA1FE6U, // stp q6,  q7,  [sp, #-192]!
    0xAD0127E8U, // stp q8,  q9,  [sp, #32]
    0xAD022FEAU, // stp q10, q11, [sp, #64]
    0xAD0337ECU, // stp q12, q13, [sp, #96]
    0xAD043FEEU, // stp q14, q15, [sp, #128]
    0xF90053F3U, // str x19, [sp, #160]
    0xA90AFBFDU, // stp x29, x30, [sp, #168]
    0x9102A3FDU, // add x29, sp, #168
  };
  constexpr uint32_t BlrX9 = 0xD63F0120U;

  auto MatchesSeq = [&](const uint32_t* Seq, size_t Len) -> bool {
    if (MaxInsns < Len) {
      return false;
    }
    for (size_t i = 0; i < Len; ++i) {
      if (Insns[i] != Seq[i]) {
        return false;
      }
    }
    return true;
  };

  auto DecodeGotSlot = [&](size_t AdrpIdx, uint32_t AdrpInsn, uint32_t LdrInsn) -> uint64_t {
    const uint64_t AdrpPC = ThunkAddr + AdrpIdx * sizeof(uint32_t);
    const uint64_t Immlo = (AdrpInsn >> 29U) & 0x3U;
    const uint64_t Immhi = (AdrpInsn >> 5U) & 0x7FFFFU;
    const int64_t PageDelta = Detail::SignExtendEntryBits((Immhi << 2U) | Immlo, 21) << 12;
    const uint64_t PageBase = (AdrpPC & ~0xFFFULL) + static_cast<uint64_t>(PageDelta);
    const uint64_t LdrOff = static_cast<uint64_t>((LdrInsn >> 10U) & 0xFFFU) * 8ULL;
    return PageBase + LdrOff;
  };

  // Path A: 192-byte hidden `sret` `$ientry_thunk` (saves x19 at [sp, #160], sets x19=x0 & x8=x0,
  // shifts 0..3 integer args x0..x2 <- x1..x3, restores x8=x19 after `blr x9`).
  if (MatchesSeq(SretPrologue, 8)) {
    enum class SretVal : uint8_t { Unknown = 0, InitX0, InitX1, InitX2, InitX3 };
    std::array<SretVal, 32> SRegs {};
    SRegs[0] = SretVal::InitX0;
    SRegs[1] = SretVal::InitX1;
    SRegs[2] = SretVal::InitX2;
    SRegs[3] = SretVal::InitX3;

    auto IsSretArgReg = [](uint32_t Reg) -> bool {
      return Reg <= 3U || Reg == 8U || Reg == 19U;
    };

    size_t Idx = 8;
    constexpr size_t MaxSretArgInsns = 6;
    size_t ArgInsns = 0;
    while (Idx < MaxInsns && Insns[Idx] != BlrX9) {
      if (ArgInsns >= MaxSretArgInsns) {
        return Fail;
      }
      const uint32_t Insn = Insns[Idx];
      if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
        // mov xRd, xRm
        const uint32_t Rd = Insn & 0x1FU;
        const uint32_t Rm = (Insn >> 16U) & 0x1FU;
        if (!IsSretArgReg(Rd) || !IsSretArgReg(Rm) || SRegs[Rm] == SretVal::Unknown) {
          return Fail;
        }
        SRegs[Rd] = SRegs[Rm];
      } else {
        return Fail;
      }
      ++Idx;
      ++ArgInsns;
    }

    if (Idx >= MaxInsns || Insns[Idx] != BlrX9 || SRegs[19] != SretVal::InitX0 || SRegs[8] != SretVal::InitX0) {
      return Fail;
    }

    Arm64ECStandardEntryThunkKind SretKind = Arm64ECStandardEntryThunkKind::None;
    if (SRegs[0] == SretVal::InitX0 && SRegs[1] == SretVal::InitX1 && SRegs[2] == SretVal::InitX2 && SRegs[3] == SretVal::InitX3) {
      SretKind = Arm64ECStandardEntryThunkKind::Sret0;
    } else if (SRegs[0] == SretVal::InitX1 && SRegs[1] == SretVal::InitX1 && SRegs[2] == SretVal::InitX2 && SRegs[3] == SretVal::InitX3) {
      SretKind = Arm64ECStandardEntryThunkKind::Sret1;
    } else if (SRegs[0] == SretVal::InitX1 && SRegs[1] == SretVal::InitX2 && SRegs[2] == SretVal::InitX2 && SRegs[3] == SretVal::InitX3) {
      SretKind = Arm64ECStandardEntryThunkKind::Sret2;
    } else if (SRegs[0] == SretVal::InitX1 && SRegs[1] == SretVal::InitX2 && SRegs[2] == SretVal::InitX3 && SRegs[3] == SretVal::InitX3) {
      SretKind = Arm64ECStandardEntryThunkKind::Sret3;
    } else {
      return Fail;
    }
    ++Idx; // advance past `blr x9`

    constexpr uint32_t MovX8X19 = 0xAA1303E8U;
    constexpr uint32_t SretEpilogue0 = 0xA94AFBFDU; // ldp x29, x30, [sp, #168]
    bool SawAdrp = false;
    bool SawLdr = false;
    bool SawMovX8X19 = false;
    uint32_t AdrpReg = 31U;
    uint32_t DstReg = 31U;
    size_t AdrpIdx = 0;
    uint32_t AdrpInsn = 0;
    uint32_t LdrInsn = 0;

    while (Idx < MaxInsns && Insns[Idx] != SretEpilogue0) {
      const uint32_t Insn = Insns[Idx];
      if (Insn == MovX8X19) {
        if (SawMovX8X19 || (SawAdrp && !SawLdr && AdrpReg == 8U) || (SawLdr && DstReg == 8U)) {
          return Fail;
        }
        SawMovX8X19 = true;
      } else if (!SawAdrp && (Insn & 0x9F000000U) == 0x90000000U) {
        AdrpReg = Insn & 0x1FU;
        if (AdrpReg == 31U || AdrpReg == 29U || AdrpReg == 30U || AdrpReg == 18U || AdrpReg == 19U) {
          return Fail;
        }
        SawAdrp = true;
        AdrpIdx = Idx;
        AdrpInsn = Insn;
      } else if (SawAdrp && !SawLdr && (Insn & 0xFFC00000U) == 0xF9400000U) {
        const uint32_t Rn = (Insn >> 5U) & 0x1FU;
        DstReg = Insn & 0x1FU;
        if (Rn != AdrpReg || DstReg == 31U || DstReg == 29U || DstReg == 30U || DstReg == 18U || DstReg == 19U) {
          return Fail;
        }
        if (SawMovX8X19 && DstReg == 8U) {
          return Fail;
        }
        SawLdr = true;
        LdrInsn = Insn;
      } else {
        return Fail;
      }
      ++Idx;
    }

    if (!SawAdrp || !SawLdr || !SawMovX8X19 || Idx + 8 > MaxInsns) {
      return Fail;
    }

    static constexpr uint32_t SretEpilogue[7] = {
      0xA94AFBFDU, // ldp x29, x30, [sp, #168]
      0xF94053F3U, // ldr x19, [sp, #160]
      0xAD443FEEU, // ldp q14, q15, [sp, #128]
      0xAD4337ECU, // ldp q12, q13, [sp, #96]
      0xAD422FEAU, // ldp q10, q11, [sp, #64]
      0xAD4127E8U, // ldp q8,  q9,  [sp, #32]
      0xACC61FE6U, // ldp q6,  q7,  [sp], #192
    };
    for (size_t i = 0; i < 7; ++i) {
      if (Insns[Idx + i] != SretEpilogue[i]) {
        return Fail;
      }
    }
    Idx += 7;

    const uint32_t ExpectedBr = 0xD61F0000U | (DstReg << 5U);
    if (Insns[Idx] != ExpectedBr) {
      return Fail;
    }
    ++Idx;

    return Arm64ECEntryThunkVerification {
      .Kind = SretKind,
      .GotSlotAddress = DecodeGotSlot(AdrpIdx, AdrpInsn, LdrInsn),
      .VerifiedBytes = static_cast<uint32_t>(Idx * sizeof(uint32_t)),
    };
  }

  // Path B: Standard 176-byte `$ientry_thunk` (integer stack args OR mixed Int+FP `fmov s/d`).
  if (!MatchesSeq(Prologue, 7)) {
    return Fail;
  }

  // Symbolically track x4..x8 (stack args) OR s0..s3/d0..d3 (`fmov` mixed Int+FP packing) before `blr x9`.
  enum class ArgVal : uint8_t {
    Unknown = 0,
    InitialX4,
    Slot0, // [x4_init + 0x20] -> arg5 (x4)
    Slot1, // [x4_init + 0x28] -> arg6 (x5)
    Slot2, // [x4_init + 0x30] -> arg7 (x6)
    Slot3, // [x4_init + 0x38] -> arg8 (x7)
  };
  std::array<ArgVal, 32> Regs {};
  Regs[4] = ArgVal::InitialX4;

  enum class FpWidth : uint8_t { None = 0, S, D };
  std::array<int8_t, 4> SReg {0, 1, 2, 3};
  std::array<int8_t, 4> DReg {0, 1, 2, 3};
  std::array<FpWidth, 4> FpWritten {};
  bool SawStackArg = false;
  bool SawFmov = false;

  auto OffsetToSlot = [](int64_t ByteOff, ArgVal& OutSlot) -> bool {
    switch (ByteOff) {
    case 0x20: OutSlot = ArgVal::Slot0; return true;
    case 0x28: OutSlot = ArgVal::Slot1; return true;
    case 0x30: OutSlot = ArgVal::Slot2; return true;
    case 0x38: OutSlot = ArgVal::Slot3; return true;
    default: return false;
    }
  };

  size_t Idx = 7;
  constexpr size_t MaxArgLoadInsns = 6;
  size_t ArgInsns = 0;
  while (Idx < MaxInsns && Insns[Idx] != BlrX9) {
    if (ArgInsns >= MaxArgLoadInsns) {
      return Fail;
    }
    const uint32_t Insn = Insns[Idx];
    if ((Insn & 0xFFC00000U) == 0xF9400000U) {
      // ldr xRt, [xRn, #imm12*8]
      if (SawFmov) {
        return Fail;
      }
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const int64_t ByteOff = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 8;
      ArgVal Slot {};
      if (Regs[Rn] != ArgVal::InitialX4 || !Detail::IsFusedArgLoadReg(Rt) || !OffsetToSlot(ByteOff, Slot)) {
        return Fail;
      }
      Regs[Rt] = Slot;
      SawStackArg = true;
    } else if ((Insn & 0xFFC00000U) == 0xA9400000U) {
      // ldp xRt, xRt2, [xRn, #simm7*8] (signed offset, no writeback)
      if (SawFmov) {
        return Fail;
      }
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
      const int64_t ByteOff = Detail::SignExtendEntryBits((Insn >> 15U) & 0x7FU, 7) * 8;
      ArgVal SlotA {}, SlotB {};
      if (Regs[Rn] != ArgVal::InitialX4 || Rt == Rt2 || !Detail::IsFusedArgLoadReg(Rt) || !Detail::IsFusedArgLoadReg(Rt2) ||
          !OffsetToSlot(ByteOff, SlotA) || !OffsetToSlot(ByteOff + 8, SlotB)) {
        return Fail;
      }
      Regs[Rt] = SlotA;
      Regs[Rt2] = SlotB;
      SawStackArg = true;
    } else if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      // mov xRd, xRm (orr xRd, xzr, xRm)
      if (SawFmov) {
        return Fail;
      }
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsFusedArgLoadReg(Rd) || !Detail::IsFusedArgLoadReg(Rm) || Regs[Rm] == ArgVal::Unknown) {
        return Fail;
      }
      Regs[Rd] = Regs[Rm];
      SawStackArg = true;
    } else if ((Insn & 0xFFFFFC00U) == 0x1E204000U) {
      // fmov sRd, sRn (32-bit scalar float register copy)
      if (SawStackArg) {
        return Fail;
      }
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      if (Rd >= 4U || Rn >= 4U || SReg[Rn] < 0 || FpWritten[Rn] == FpWidth::D) {
        return Fail;
      }
      SReg[Rd] = SReg[Rn];
      DReg[Rd] = -1;
      FpWritten[Rd] = FpWidth::S;
      SawFmov = true;
    } else if ((Insn & 0xFFFFFC00U) == 0x1E604000U) {
      // fmov dRd, dRn (64-bit scalar double register copy)
      if (SawStackArg) {
        return Fail;
      }
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      if (Rd >= 4U || Rn >= 4U || DReg[Rn] < 0 || FpWritten[Rn] == FpWidth::S) {
        return Fail;
      }
      DReg[Rd] = DReg[Rn];
      SReg[Rd] = -1;
      FpWritten[Rd] = FpWidth::D;
      SawFmov = true;
    } else {
      return Fail;
    }
    ++Idx;
    ++ArgInsns;
  }

  if (Idx >= MaxInsns || Insns[Idx] != BlrX9) {
    return Fail;
  }

  // Classify stack-arg count (0..4) when not using mixed Int+FP `fmov` packing.
  uint32_t NumStackArgs = 0;
  if (!SawFmov) {
    if (Regs[4] == ArgVal::InitialX4 && Regs[5] == ArgVal::Unknown && Regs[6] == ArgVal::Unknown && Regs[7] == ArgVal::Unknown) {
      NumStackArgs = 0;
    } else {
      static constexpr std::array<ArgVal, 4> ExpectedSlots = {ArgVal::Slot0, ArgVal::Slot1, ArgVal::Slot2, ArgVal::Slot3};
      while (NumStackArgs < 4 && Regs[4 + NumStackArgs] == ExpectedSlots[NumStackArgs]) {
        ++NumStackArgs;
      }
      if (NumStackArgs == 0) {
        return Fail;
      }
      for (uint32_t i = NumStackArgs; i < 4; ++i) {
        if (Regs[4 + i] != ArgVal::Unknown) {
          return Fail;
        }
      }
    }
  }
  ++Idx; // advance past `blr x9`

  // Post-call block before epilogue: `adrp xBase, #page`, `ldr xDst, [xBase, #imm]`,
  // and optional `mov x8, x0` (before `adrp`, between `adrp` and `ldr`, or after `ldr`).
  constexpr uint32_t MovX8X0 = 0xAA0003E8U;
  constexpr uint32_t Epilogue0 = 0xA94A7BFDU; // ldp x29, x30, [sp, #160]
  bool SawAdrp = false;
  bool SawLdr = false;
  bool HasIntRet = false;
  uint32_t AdrpReg = 31U;
  uint32_t DstReg = 31U;
  size_t AdrpIdx = 0;
  uint32_t AdrpInsn = 0;
  uint32_t LdrInsn = 0;

  while (Idx < MaxInsns && Insns[Idx] != Epilogue0) {
    const uint32_t Insn = Insns[Idx];
    if (Insn == MovX8X0) {
      if (HasIntRet) {
        return Fail;
      }
      // Reject if `mov x8, x0` clobbers the live adrp base / branch target, or if `x0` was already clobbered.
      if ((SawAdrp && (!SawLdr && AdrpReg == 8U)) || (SawLdr && DstReg == 8U) || (SawAdrp && AdrpReg == 0U) || (SawLdr && DstReg == 0U)) {
        return Fail;
      }
      HasIntRet = true;
    } else if (!SawAdrp && (Insn & 0x9F000000U) == 0x90000000U) {
      // adrp xRd, #page
      AdrpReg = Insn & 0x1FU;
      if (AdrpReg == 31U || AdrpReg == 29U || AdrpReg == 30U || AdrpReg == 18U) {
        return Fail;
      }
      SawAdrp = true;
      AdrpIdx = Idx;
      AdrpInsn = Insn;
    } else if (SawAdrp && !SawLdr && (Insn & 0xFFC00000U) == 0xF9400000U) {
      // ldr xRt, [xRn, #imm12*8]
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      DstReg = Insn & 0x1FU;
      if (Rn != AdrpReg || DstReg == 31U || DstReg == 29U || DstReg == 30U || DstReg == 18U) {
        return Fail;
      }
      if (HasIntRet && DstReg == 8U) {
        return Fail;
      }
      SawLdr = true;
      LdrInsn = Insn;
    } else {
      return Fail;
    }
    ++Idx;
  }

  if (!SawAdrp || !SawLdr || Idx + 7 > MaxInsns) {
    return Fail;
  }

  static constexpr uint32_t Epilogue[6] = {
    0xA94A7BFDU, // ldp x29, x30, [sp, #160]
    0xAD443FEEU, // ldp q14, q15, [sp, #128]
    0xAD4337ECU, // ldp q12, q13, [sp, #96]
    0xAD422FEAU, // ldp q10, q11, [sp, #64]
    0xAD4127E8U, // ldp q8,  q9,  [sp, #32]
    0xACC59FE6U, // ldp q6,  q7,  [sp], #176
  };
  for (size_t i = 0; i < 6; ++i) {
    if (Insns[Idx + i] != Epilogue[i]) {
      return Fail;
    }
  }
  Idx += 6;

  const uint32_t ExpectedBr = 0xD61F0000U | (DstReg << 5U);
  if (Insns[Idx] != ExpectedBr) {
    return Fail;
  }
  ++Idx;

  Arm64ECStandardEntryThunkKind MatchedKind = Arm64ECStandardEntryThunkKind::None;
  if (SawFmov) {
    const auto MatchW = [&](FpWidth W0, FpWidth W1, FpWidth W2, FpWidth W3) -> bool {
      return FpWritten[0] == W0 && FpWritten[1] == W1 && FpWritten[2] == W2 && FpWritten[3] == W3;
    };
    if (MatchW(FpWidth::S, FpWidth::None, FpWidth::None, FpWidth::None) && SReg[0] == 1) {
      MatchedKind = HasIntRet ? Arm64ECStandardEntryThunkKind::IntFmovS0S1 : Arm64ECStandardEntryThunkKind::VoidFmovS0S1;
    } else if (MatchW(FpWidth::S, FpWidth::S, FpWidth::None, FpWidth::None) && SReg[0] == 1 && SReg[1] == 2) {
      MatchedKind = HasIntRet ? Arm64ECStandardEntryThunkKind::IntFmovS0S1_S1S2 : Arm64ECStandardEntryThunkKind::VoidFmovS0S1_S1S2;
    } else if (MatchW(FpWidth::S, FpWidth::S, FpWidth::S, FpWidth::None) && SReg[0] == 1 && SReg[1] == 2 && SReg[2] == 3) {
      MatchedKind = HasIntRet ? Arm64ECStandardEntryThunkKind::IntFmovS0S1_S1S2_S2S3 : Arm64ECStandardEntryThunkKind::VoidFmovS0S1_S1S2_S2S3;
    } else if (MatchW(FpWidth::S, FpWidth::None, FpWidth::None, FpWidth::None) && SReg[0] == 2) {
      MatchedKind = HasIntRet ? Arm64ECStandardEntryThunkKind::IntFmovS0S2 : Arm64ECStandardEntryThunkKind::VoidFmovS0S2;
    } else if (MatchW(FpWidth::S, FpWidth::S, FpWidth::None, FpWidth::None) && SReg[0] == 2 && SReg[1] == 3) {
      MatchedKind = HasIntRet ? Arm64ECStandardEntryThunkKind::IntFmovS0S2_S1S3 : Arm64ECStandardEntryThunkKind::VoidFmovS0S2_S1S3;
    } else if (MatchW(FpWidth::S, FpWidth::None, FpWidth::None, FpWidth::None) && SReg[0] == 3) {
      MatchedKind = HasIntRet ? Arm64ECStandardEntryThunkKind::IntFmovS0S3 : Arm64ECStandardEntryThunkKind::VoidFmovS0S3;
    } else if (MatchW(FpWidth::D, FpWidth::None, FpWidth::None, FpWidth::None) && DReg[0] == 1) {
      MatchedKind = HasIntRet ? Arm64ECStandardEntryThunkKind::IntFmovD0D1 : Arm64ECStandardEntryThunkKind::VoidFmovD0D1;
    } else if (!HasIntRet && MatchW(FpWidth::D, FpWidth::D, FpWidth::None, FpWidth::None) && DReg[0] == 1 && DReg[1] == 2) {
      MatchedKind = Arm64ECStandardEntryThunkKind::VoidFmovD0D1_D1D2;
    } else if (!HasIntRet && MatchW(FpWidth::D, FpWidth::None, FpWidth::None, FpWidth::None) && DReg[0] == 2) {
      MatchedKind = Arm64ECStandardEntryThunkKind::VoidFmovD0D2;
    } else {
      return Fail;
    }
  } else {
    static constexpr std::array<Arm64ECStandardEntryThunkKind, 10> KindTable = {
      Arm64ECStandardEntryThunkKind::Void4, Arm64ECStandardEntryThunkKind::Int4,  Arm64ECStandardEntryThunkKind::Void5,
      Arm64ECStandardEntryThunkKind::Int5,  Arm64ECStandardEntryThunkKind::Void6, Arm64ECStandardEntryThunkKind::Int6,
      Arm64ECStandardEntryThunkKind::Void7, Arm64ECStandardEntryThunkKind::Int7,  Arm64ECStandardEntryThunkKind::Void8,
      Arm64ECStandardEntryThunkKind::Int8,
    };
    MatchedKind = KindTable[NumStackArgs * 2U + (HasIntRet ? 1U : 0U)];
  }

  return Arm64ECEntryThunkVerification {
    .Kind = MatchedKind,
    .GotSlotAddress = DecodeGotSlot(AdrpIdx, AdrpInsn, LdrInsn),
    .VerifiedBytes = static_cast<uint32_t>(Idx * sizeof(uint32_t)),
  };
}

// Parses a mapped PE32+ image at `ImageBase` via caller-supplied fault-safe reader
// `ReadBytes(uint64_t Addr, void* Dst, size_t Len) -> bool` and extracts the RVA of
// `IMAGE_ARM64EC_METADATA::__os_arm64x_dispatch_ret` into `OutDispatchRetRva`.
//
// Used to authenticate writable (`.data`) `__os_arm64x_dispatch_ret` slots in Wine /
// llvm-mingw ARM64EC DLLs while rejecting arbitrary writable pointers in the image.
template<typename ReadBytesFn>
inline bool ParsePeImageChpeDispatchRetRva(uint64_t ImageBase, ReadBytesFn&& ReadBytes, uint32_t& OutDispatchRetRva) {
  OutDispatchRetRva = 0;
  if (ImageBase == 0) {
    return false;
  }

  constexpr uint32_t DosHeaderSize = 0x40U;
  constexpr uint32_t NtFileHeaderSize = 0x18U;                                           // 4B signature + 20B IMAGE_FILE_HEADER
  constexpr uint32_t OptDataDirOffset = 0x70U;                                           // offsetof(IMAGE_OPTIONAL_HEADER64, DataDirectory)
  constexpr uint32_t LoadConfigDirIdx = 10U;                                             // IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG
  constexpr uint32_t MinOptHeaderSize = OptDataDirOffset + (LoadConfigDirIdx + 1U) * 8U; // 0xC8
  constexpr uint32_t NtHeadersPrefixSize = NtFileHeaderSize + MinOptHeaderSize;          // 0xE0
  constexpr uint32_t LoadConfigChpePtrOffset = 0xC8U; // offsetof(IMAGE_LOAD_CONFIG_DIRECTORY64, CHPEMetadataPointer)
  constexpr uint32_t MinLoadConfigSize = LoadConfigChpePtrOffset + sizeof(uint64_t); // 0xD0
  constexpr uint32_t ChpeDispatchRetOffset = 0x18U; // offsetof(IMAGE_ARM64EC_METADATA, __os_arm64x_dispatch_ret)
  constexpr uint32_t MinChpeMetaSize = ChpeDispatchRetOffset + sizeof(uint32_t); // 0x1C

  uint8_t DosHdr[DosHeaderSize];
  if (!ReadBytes(ImageBase, DosHdr, sizeof(DosHdr))) {
    return false;
  }

  uint16_t DosMagic {};
  uint32_t PeOffset {};
  std::memcpy(&DosMagic, DosHdr + 0x00, sizeof(DosMagic));
  std::memcpy(&PeOffset, DosHdr + 0x3C, sizeof(PeOffset));
  if (DosMagic != 0x5A4DU || PeOffset < DosHeaderSize || PeOffset > (~uint32_t {0} - NtHeadersPrefixSize) ||
      PeOffset > (~uint64_t {0} - ImageBase)) {
    return false;
  }

  uint8_t NtHdr[NtHeadersPrefixSize];
  if (!ReadBytes(ImageBase + PeOffset, NtHdr, sizeof(NtHdr))) {
    return false;
  }

  uint32_t NtSig {};
  uint16_t SizeOfOptHeader {};
  std::memcpy(&NtSig, NtHdr + 0x00, sizeof(NtSig));
  std::memcpy(&SizeOfOptHeader, NtHdr + 0x14, sizeof(SizeOfOptHeader));
  if (NtSig != 0x00004550U || SizeOfOptHeader < MinOptHeaderSize) {
    return false;
  }

  const uint8_t* OptHdr = NtHdr + NtFileHeaderSize;
  uint16_t OptMagic {};
  uint32_t SizeOfImage {};
  uint32_t NumberOfRvaAndSizes {};
  uint32_t LoadConfigRva {};
  uint32_t LoadConfigDirSize {};
  std::memcpy(&OptMagic, OptHdr + 0x00, sizeof(OptMagic));
  std::memcpy(&SizeOfImage, OptHdr + 0x38, sizeof(SizeOfImage));
  std::memcpy(&NumberOfRvaAndSizes, OptHdr + 0x6C, sizeof(NumberOfRvaAndSizes));
  std::memcpy(&LoadConfigRva, OptHdr + OptDataDirOffset + LoadConfigDirIdx * 8U, sizeof(LoadConfigRva));
  std::memcpy(&LoadConfigDirSize, OptHdr + OptDataDirOffset + LoadConfigDirIdx * 8U + 4U, sizeof(LoadConfigDirSize));

  const uint64_t HeadersEnd = uint64_t {PeOffset} + NtFileHeaderSize + SizeOfOptHeader;
  if (OptMagic != 0x020BU || SizeOfImage < HeadersEnd || SizeOfImage > (~uint64_t {0} - ImageBase) ||
      NumberOfRvaAndSizes <= LoadConfigDirIdx || LoadConfigRva == 0 || LoadConfigDirSize < MinLoadConfigSize ||
      LoadConfigRva >= SizeOfImage || (SizeOfImage - LoadConfigRva) < MinLoadConfigSize) {
    return false;
  }

  uint8_t LoadConfig[MinLoadConfigSize];
  if (!ReadBytes(ImageBase + LoadConfigRva, LoadConfig, sizeof(LoadConfig))) {
    return false;
  }

  uint32_t LoadConfigStructSize {};
  uint64_t ChpeMetadataPtr {};
  std::memcpy(&LoadConfigStructSize, LoadConfig + 0x00, sizeof(LoadConfigStructSize));
  std::memcpy(&ChpeMetadataPtr, LoadConfig + LoadConfigChpePtrOffset, sizeof(ChpeMetadataPtr));
  if (LoadConfigStructSize < MinLoadConfigSize || ChpeMetadataPtr <= ImageBase) {
    return false;
  }

  const uint64_t ChpeMetaRva = ChpeMetadataPtr - ImageBase;
  if (ChpeMetaRva >= SizeOfImage || (SizeOfImage - ChpeMetaRva) < MinChpeMetaSize) {
    return false;
  }

  uint8_t ChpeMeta[MinChpeMetaSize];
  if (!ReadBytes(ChpeMetadataPtr, ChpeMeta, sizeof(ChpeMeta))) {
    return false;
  }

  uint32_t ChpeVersion {};
  uint32_t DispatchRetRva {};
  std::memcpy(&ChpeVersion, ChpeMeta + 0x00, sizeof(ChpeVersion));
  std::memcpy(&DispatchRetRva, ChpeMeta + ChpeDispatchRetOffset, sizeof(DispatchRetRva));
  if (ChpeVersion < 1U || DispatchRetRva == 0 || (DispatchRetRva & 7U) != 0 || DispatchRetRva >= SizeOfImage ||
      (SizeOfImage - DispatchRetRva) < sizeof(uint64_t)) {
    return false;
  }

  OutDispatchRetRva = DispatchRetRva;
  return true;
}

// Parses a mapped PE32+ image at `ImageBase` and extracts the RVAs of
// `IMAGE_ARM64EC_METADATA::__os_arm64x_dispatch_icall` (offset 0x20) and
// `IMAGE_ARM64EC_METADATA::__os_arm64x_dispatch_icall_cfg` (offset 0x24).
template<typename ReadBytesFn>
inline bool
ParsePeImageChpeDispatchICallRvas(uint64_t ImageBase, ReadBytesFn&& ReadBytes, uint32_t& OutDispatchICallRva, uint32_t& OutDispatchICallCfgRva) {
  OutDispatchICallRva = 0;
  OutDispatchICallCfgRva = 0;
  if (ImageBase == 0) {
    return false;
  }

  constexpr uint32_t DosHeaderSize = 0x40U;
  constexpr uint32_t NtFileHeaderSize = 0x18U;
  constexpr uint32_t OptDataDirOffset = 0x70U;
  constexpr uint32_t LoadConfigDirIdx = 10U;
  constexpr uint32_t MinOptHeaderSize = OptDataDirOffset + (LoadConfigDirIdx + 1U) * 8U;
  constexpr uint32_t NtHeadersPrefixSize = NtFileHeaderSize + MinOptHeaderSize;
  constexpr uint32_t LoadConfigChpePtrOffset = 0xC8U;
  constexpr uint32_t MinLoadConfigSize = LoadConfigChpePtrOffset + sizeof(uint64_t);
  constexpr uint32_t ChpeDispatchICallOffset = 0x20U;
  constexpr uint32_t ChpeDispatchICallCfgOffset = 0x24U;
  constexpr uint32_t MinChpeMetaSize = ChpeDispatchICallCfgOffset + sizeof(uint32_t); // 0x28

  uint8_t DosHdr[DosHeaderSize];
  if (!ReadBytes(ImageBase, DosHdr, sizeof(DosHdr))) {
    return false;
  }

  uint16_t DosMagic {};
  uint32_t PeOffset {};
  std::memcpy(&DosMagic, DosHdr + 0x00, sizeof(DosMagic));
  std::memcpy(&PeOffset, DosHdr + 0x3C, sizeof(PeOffset));
  if (DosMagic != 0x5A4DU || PeOffset < DosHeaderSize || PeOffset > (~uint32_t {0} - NtHeadersPrefixSize) ||
      PeOffset > (~uint64_t {0} - ImageBase)) {
    return false;
  }

  uint8_t NtHdr[NtHeadersPrefixSize];
  if (!ReadBytes(ImageBase + PeOffset, NtHdr, sizeof(NtHdr))) {
    return false;
  }

  uint32_t NtSig {};
  uint16_t SizeOfOptHeader {};
  std::memcpy(&NtSig, NtHdr + 0x00, sizeof(NtSig));
  std::memcpy(&SizeOfOptHeader, NtHdr + 0x14, sizeof(SizeOfOptHeader));
  if (NtSig != 0x00004550U || SizeOfOptHeader < MinOptHeaderSize) {
    return false;
  }

  const uint8_t* OptHdr = NtHdr + NtFileHeaderSize;
  uint16_t OptMagic {};
  uint32_t SizeOfImage {};
  uint32_t NumberOfRvaAndSizes {};
  uint32_t LoadConfigRva {};
  uint32_t LoadConfigDirSize {};
  std::memcpy(&OptMagic, OptHdr + 0x00, sizeof(OptMagic));
  std::memcpy(&SizeOfImage, OptHdr + 0x38, sizeof(SizeOfImage));
  std::memcpy(&NumberOfRvaAndSizes, OptHdr + 0x6C, sizeof(NumberOfRvaAndSizes));
  std::memcpy(&LoadConfigRva, OptHdr + OptDataDirOffset + LoadConfigDirIdx * 8U, sizeof(LoadConfigRva));
  std::memcpy(&LoadConfigDirSize, OptHdr + OptDataDirOffset + LoadConfigDirIdx * 8U + 4U, sizeof(LoadConfigDirSize));

  const uint64_t HeadersEnd = uint64_t {PeOffset} + NtFileHeaderSize + SizeOfOptHeader;
  if (OptMagic != 0x020BU || SizeOfImage < HeadersEnd || SizeOfImage > (~uint64_t {0} - ImageBase) ||
      NumberOfRvaAndSizes <= LoadConfigDirIdx || LoadConfigRva == 0 || LoadConfigDirSize < MinLoadConfigSize ||
      LoadConfigRva >= SizeOfImage || (SizeOfImage - LoadConfigRva) < MinLoadConfigSize) {
    return false;
  }

  uint8_t LoadConfig[MinLoadConfigSize];
  if (!ReadBytes(ImageBase + LoadConfigRva, LoadConfig, sizeof(LoadConfig))) {
    return false;
  }

  uint32_t LoadConfigStructSize {};
  uint64_t ChpeMetadataPtr {};
  std::memcpy(&LoadConfigStructSize, LoadConfig + 0x00, sizeof(LoadConfigStructSize));
  std::memcpy(&ChpeMetadataPtr, LoadConfig + LoadConfigChpePtrOffset, sizeof(ChpeMetadataPtr));
  if (LoadConfigStructSize < MinLoadConfigSize || ChpeMetadataPtr <= ImageBase) {
    return false;
  }

  const uint64_t ChpeMetaRva = ChpeMetadataPtr - ImageBase;
  if (ChpeMetaRva >= SizeOfImage || (SizeOfImage - ChpeMetaRva) < MinChpeMetaSize) {
    return false;
  }

  uint8_t ChpeMeta[MinChpeMetaSize];
  if (!ReadBytes(ChpeMetadataPtr, ChpeMeta, sizeof(ChpeMeta))) {
    return false;
  }

  uint32_t ChpeVersion {};
  uint32_t DispatchICallRva {};
  uint32_t DispatchICallCfgRva {};
  std::memcpy(&ChpeVersion, ChpeMeta + 0x00, sizeof(ChpeVersion));
  std::memcpy(&DispatchICallRva, ChpeMeta + ChpeDispatchICallOffset, sizeof(DispatchICallRva));
  std::memcpy(&DispatchICallCfgRva, ChpeMeta + ChpeDispatchICallCfgOffset, sizeof(DispatchICallCfgRva));
  if (ChpeVersion < 1U) {
    return false;
  }

  const auto ValidSlotRva = [SizeOfImage](uint32_t Rva) -> bool {
    return (Rva & 7U) == 0 && Rva < SizeOfImage && (SizeOfImage - Rva) >= sizeof(uint64_t);
  };
  if ((DispatchICallRva != 0 && !ValidSlotRva(DispatchICallRva)) || (DispatchICallCfgRva != 0 && !ValidSlotRva(DispatchICallCfgRva)) ||
      (DispatchICallRva == 0 && DispatchICallCfgRva == 0)) {
    return false;
  }
  OutDispatchICallRva = DispatchICallRva;
  OutDispatchICallCfgRva = DispatchICallCfgRva;
  return true;
}

inline bool ParsePeImageChpeDispatchRetRva(const uint8_t* ImageBytes, size_t ImageSize, uint64_t ImageBase, uint32_t& OutDispatchRetRva) {
  OutDispatchRetRva = 0;
  if (!ImageBytes || ImageSize == 0 || ImageBase == 0) {
    return false;
  }
  const auto ReadFromBuf = [ImageBytes, ImageSize, ImageBase](uint64_t Addr, void* Dst, size_t Len) -> bool {
    if (Addr < ImageBase) {
      return false;
    }
    const uint64_t Off = Addr - ImageBase;
    if (Off > ImageSize || Len > ImageSize - Off) {
      return false;
    }
    std::memcpy(Dst, ImageBytes + Off, Len);
    return true;
  };
  return ParsePeImageChpeDispatchRetRva(ImageBase, ReadFromBuf, OutDispatchRetRva);
}

enum class Arm64ECPureLeafSafety : uint8_t {
  Unsafe = 0,
  // Pure GPR DAG leaf with zero user-memory reads/writes (only optional TEB/PC-rel reads).
  // Safe for DirectCallECLeaf0Arg without stack argument spill or guard.
  PureNoUserMem,
  // Pure GPR DAG leaf (<= 64 insns) whose user-memory accesses derive strictly from x0 + const
  // within [0, 32), with at most one store/atomic per path and x1..x3 unmodified at every
  // user-memory access (zero stack spill; guarded by DirectCallECLeaf1Arg).
  PureSinglePtrX0,
  // Pure GPR leaf (<= 128 insns) with arbitrary read-only loads (wide offsets, pointer chasing,
  // register-offset table loads, LDAPR, multi-arg x0..x3) and/or at most one non-straddling
  // write per path (1B store, LSE atomic, or verified bounded LL/SC retry loop), with ZERO
  // memory accesses after any write on any path. Safe for DirectCallECLeafSafe (spills x0..x3).
  PureReadOnlyOrAtomic,
  // Same as PureReadOnlyOrAtomic, plus a single naturally aligned 2/4/8-byte store (never 16B
  // STP x) to x0 + const offset (with zero memory accesses after the store). Safe for
  // DirectCallECLeafWriteX0 (runtime `tst x0, #7` guard + x0..x3 spill).
  PureAlignedWriteX0,
  // Same as PureAlignedWriteX0, targeting x1 + const offset (e.g. COM out-param / getter methods
  // writing a 2/4/8-byte result to `*out`). Safe for DirectCallECLeafWriteX1 (`tst x1, #7`).
  PureAlignedWriteX1,
};

struct Arm64ECPureLeafSafetyResult {
  Arm64ECPureLeafSafety Safety {Arm64ECPureLeafSafety::Unsafe};
  uint32_t VerifiedBytes {};
};

// Strict memory-provenance & fault-replay verifier layered on top of VerifyArm64ECPureLeaf for
// auto-discovering DirectCallECLeaf0Arg/1Arg/Safe/WriteX0/WriteX1 candidates across arbitrary
// MEM_IMAGE DLLs (e.g. d3d12core, dxgi, user32, ucrtbase, game COM/engine DLLs).
inline Arm64ECPureLeafSafetyResult VerifyArm64ECPureLeafSafety(const uint32_t* Insns, size_t MaxInsns = 128) {
  Arm64ECPureLeafSafetyResult Unsafe {};
  if (!Insns || MaxInsns == 0) {
    return Unsafe;
  }
  constexpr size_t MaxAllowedInsns = 128;
  const size_t ClampedMax = MaxInsns > MaxAllowedInsns ? MaxAllowedInsns : MaxInsns;
  const size_t BodyBytes = VerifyArm64ECPureLeaf(Insns, ClampedMax);
  if (BodyBytes == 0) {
    return Unsafe;
  }
  const size_t NumInsns = BodyBytes / sizeof(uint32_t);

  auto IsMemoryInsn = [](uint32_t Insn) -> bool {
    return (Insn & 0x3F000000U) == 0x39000000U || (Insn & 0x3F000000U) == 0x38000000U || (Insn & 0x3F000000U) == 0x08000000U ||
           (Insn & 0x3E000000U) == 0x28000000U || (Insn & 0x3F000000U) == 0x18000000U;
  };
  auto IsSafeHintOrBarrier = [](uint32_t Insn) -> bool {
    return Insn == 0xD503201FU || (Insn & 0xFFFFFF3FU) == 0xD503241FU || (Insn & 0xFFFFF0FFU) == 0xD503305FU ||
           (Insn & 0xFFFFF0FFU) == 0xD503309FU || (Insn & 0xFFFFF0FFU) == 0xD50330BFU || (Insn & 0xFFFFF0FFU) == 0xD50330DFU;
  };
  auto IsCondCmpInsn = [](uint32_t Insn) -> bool {
    return (Insn & 0x1FE00C10U) == 0x1A400000U || (Insn & 0x1FE00C10U) == 0x1A400800U;
  };
  auto IsLdxrInsn = [](uint32_t Insn) -> bool {
    return (Insn & 0x3FFF7C00U) == 0x085F7C00U;
  };
  auto IsStxrInsn = [](uint32_t Insn) -> bool {
    return (Insn & 0x3FE07C00U) == 0x08007C00U;
  };

  struct LlscLoopInfo {
    size_t Header {};
    size_t BackBranch {};
    uint32_t Rn {};
    uint32_t Size {};
    uint32_t ClobberMask {};
  };
  constexpr size_t MaxLlscLoops = 4;
  std::array<LlscLoopInfo, MaxLlscLoops> Loops {};
  size_t LoopCount = 0;

  // Pre-scan all branches: accept strict forward DAG branches plus strictly bounded single-entry
  // ARM64 LL/SC retry loops (`ld[a]xr .. st[l]xr wRs, ..; cbnz wRs, header`, <= 16 instructions,
  // no interior memory instructions, no interior writes to Rn, no overlapping loops).
  for (size_t Idx = 0; Idx < NumInsns; ++Idx) {
    const uint32_t Insn = Insns[Idx];
    if (Insn == 0xD65F03C0U) {
      continue;
    }
    int64_t Target = -1;
    bool IsCbnz = false;
    if ((Insn & 0xFC000000U) == 0x14000000U) {
      Target = static_cast<int64_t>(Idx) + Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
    } else if ((Insn & 0xFF000010U) == 0x54000000U || (Insn & 0x7E000000U) == 0x34000000U) {
      Target = static_cast<int64_t>(Idx) + Detail::SignExtendLeafOffset<19>((Insn >> 5U) & 0x7FFFFU);
      IsCbnz = (Insn & 0x7F000000U) == 0x35000000U;
    } else if ((Insn & 0x7E000000U) == 0x36000000U) {
      Target = static_cast<int64_t>(Idx) + Detail::SignExtendLeafOffset<14>((Insn >> 5U) & 0x3FFFU);
    } else {
      continue;
    }

    if (Target < 0 || Target >= static_cast<int64_t>(NumInsns)) {
      return Unsafe;
    }
    if (Target > static_cast<int64_t>(Idx)) {
      continue; // Forward branch; validated for loop-interior targeting below.
    }

    // Backward branch: permit ONLY a canonical bounded LL/SC retry loop ending with `st[l]xr; cbnz`.
    const size_t Header = static_cast<size_t>(Target);
    if (!IsCbnz || Header >= Idx || (Idx - Header) >= 16 || Idx < 2 || LoopCount >= MaxLlscLoops) {
      return Unsafe;
    }
    const size_t StxrIdx = Idx - 1;
    if (Header >= StxrIdx) {
      return Unsafe;
    }
    for (size_t L = 0; L < LoopCount; ++L) {
      if (Header <= Loops[L].BackBranch && Idx >= Loops[L].Header) {
        return Unsafe; // Reject overlapping or nested loops.
      }
    }

    const uint32_t Ldxr = Insns[Header];
    const uint32_t Stxr = Insns[StxrIdx];
    if (!IsLdxrInsn(Ldxr) || !IsStxrInsn(Stxr)) {
      return Unsafe;
    }
    const uint32_t LdxrSize = (Ldxr >> 30U) & 3U;
    const uint32_t StxrSize = (Stxr >> 30U) & 3U;
    const uint32_t LdxrRn = (Ldxr >> 5U) & 0x1FU;
    const uint32_t StxrRn = (Stxr >> 5U) & 0x1FU;
    const uint32_t LdxrRt = Ldxr & 0x1FU;
    const uint32_t StxrRs = (Stxr >> 16U) & 0x1FU;
    const uint32_t CbnzRt = Insn & 0x1FU;
    if (LdxrSize != StxrSize || LdxrRn != StxrRn || LdxrRn >= 31U || StxrRs >= 31U || StxrRs != CbnzRt || StxrRs == LdxrRn || LdxrRt == LdxrRn) {
      return Unsafe;
    }

    // Verify every interior instruction in (Header, StxrIdx): strictly non-memory ALU / hint /
    // barrier not writing LdxrRn, or forward conditional branch (early CAS-fail exit or intra-loop
    // forward skip strictly past k). Collect the full register clobber mask across [Header, StxrIdx]
    // so the loop header can be pre-widened to the exact multi-iteration fixed point.
    uint32_t ClobberMask = 0;
    if (LdxrRt < 31U) {
      ClobberMask |= (1U << LdxrRt);
    }
    if (StxrRs < 31U) {
      ClobberMask |= (1U << StxrRs);
    }
    for (size_t k = Header + 1; k < StxrIdx; ++k) {
      const uint32_t Mid = Insns[k];
      if (Mid == 0xD65F03C0U || (Mid & 0xFC000000U) == 0x14000000U) {
        return Unsafe;
      }
      if ((Mid & 0xFF000010U) == 0x54000000U || (Mid & 0x7E000000U) == 0x34000000U) {
        const int64_t MidTarget = static_cast<int64_t>(k) + Detail::SignExtendLeafOffset<19>((Mid >> 5U) & 0x7FFFFU);
        if (MidTarget <= static_cast<int64_t>(k) || MidTarget >= static_cast<int64_t>(NumInsns)) {
          return Unsafe;
        }
        continue;
      }
      if ((Mid & 0x7E000000U) == 0x36000000U) {
        const int64_t MidTarget = static_cast<int64_t>(k) + Detail::SignExtendLeafOffset<14>((Mid >> 5U) & 0x3FFFU);
        if (MidTarget <= static_cast<int64_t>(k) || MidTarget >= static_cast<int64_t>(NumInsns)) {
          return Unsafe;
        }
        continue;
      }
      if (IsMemoryInsn(Mid)) {
        return Unsafe;
      }
      if (!IsSafeHintOrBarrier(Mid) && !IsCondCmpInsn(Mid)) {
        const uint32_t Rd = Mid & 0x1FU;
        if (Rd == LdxrRn) {
          return Unsafe;
        }
        if (Rd < 31U) {
          ClobberMask |= (1U << Rd);
        }
      }
    }

    Loops[LoopCount++] = {Header, Idx, LdxrRn, LdxrSize, ClobberMask};
  }

  // Enforce single-entry loops: reject any external branch landing inside (Header, BackBranch].
  if (LoopCount > 0) {
    for (size_t Idx = 0; Idx < NumInsns; ++Idx) {
      const uint32_t Insn = Insns[Idx];
      int64_t Target = -1;
      if ((Insn & 0xFC000000U) == 0x14000000U) {
        Target = static_cast<int64_t>(Idx) + Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
      } else if ((Insn & 0xFF000010U) == 0x54000000U || (Insn & 0x7E000000U) == 0x34000000U) {
        Target = static_cast<int64_t>(Idx) + Detail::SignExtendLeafOffset<19>((Insn >> 5U) & 0x7FFFFU);
      } else if ((Insn & 0x7E000000U) == 0x36000000U) {
        Target = static_cast<int64_t>(Idx) + Detail::SignExtendLeafOffset<14>((Insn >> 5U) & 0x3FFFU);
      } else {
        continue;
      }
      for (size_t L = 0; L < LoopCount; ++L) {
        const bool TargetInInterior = Target > static_cast<int64_t>(Loops[L].Header) && Target <= static_cast<int64_t>(Loops[L].BackBranch);
        const bool SrcInLoop = Idx >= Loops[L].Header && Idx <= Loops[L].BackBranch;
        if (TargetInInterior && !SrcInLoop) {
          return Unsafe;
        }
      }
    }
  }

  auto IsLoopBackBranch = [&](size_t Idx, size_t Target) -> bool {
    for (size_t L = 0; L < LoopCount; ++L) {
      if (Loops[L].BackBranch == Idx && Loops[L].Header == Target) {
        return true;
      }
    }
    return false;
  };
  auto IsInAnyLoop = [&](size_t Idx) -> bool {
    for (size_t L = 0; L < LoopCount; ++L) {
      if (Idx >= Loops[L].Header && Idx <= Loops[L].BackBranch) {
        return true;
      }
    }
    return false;
  };

  enum class ProvKind : uint8_t {
    Bottom = 0,
    X0Const,
    X1Const,
    TebConst,
    PCRel,
    Unknown,
  };
  struct RegProv {
    ProvKind Kind {ProvKind::Bottom};
    int64_t Offset {};

    bool operator==(const RegProv& O) const {
      return Kind == O.Kind && Offset == O.Offset;
    }
  };
  struct FlowState {
    bool Reachable {false};
    bool WrittenMem {false};
    uint8_t DirtyArgMask {}; // bits 1..3 track writes to x1..x3
    std::array<RegProv, 31> Regs {};
  };

  auto JoinProv = [](RegProv A, RegProv B) -> RegProv {
    if (A.Kind == ProvKind::Bottom) {
      return B;
    }
    if (B.Kind == ProvKind::Bottom) {
      return A;
    }
    if (A == B) {
      return A;
    }
    return {ProvKind::Unknown, 0};
  };

  std::array<FlowState, MaxAllowedInsns> States {};
  States[0].Reachable = true;
  for (auto& R : States[0].Regs) {
    R = {ProvKind::Unknown, 0};
  }
  States[0].Regs[0] = {ProvKind::X0Const, 0};
  States[0].Regs[1] = {ProvKind::X1Const, 0};
  States[0].Regs[18] = {ProvKind::TebConst, 0};

  auto FindLoopHeader = [&](size_t Idx) -> const LlscLoopInfo* {
    for (size_t L = 0; L < LoopCount; ++L) {
      if (Loops[L].Header == Idx) {
        return &Loops[L];
      }
    }
    return nullptr;
  };

  auto MergeInto = [&](size_t Target, const FlowState& Out) {
    auto& Dst = States[Target];
    if (!Dst.Reachable) {
      Dst = Out;
      return;
    }
    Dst.WrittenMem |= Out.WrittenMem;
    Dst.DirtyArgMask |= Out.DirtyArgMask;
    for (size_t r = 0; r < 31; ++r) {
      Dst.Regs[r] = JoinProv(Dst.Regs[r], Out.Regs[r]);
    }
  };

  bool CurInLoop = false;
  auto SetReg = [&](FlowState& St, uint32_t Rd, RegProv Val) {
    if (Rd >= 31U) {
      return;
    }
    // Widen any register written inside an LL/SC retry loop to Unknown so repeated retries
    // cannot break offset/alignment provenance after an early exit (LdxrRn is proven unmodified).
    St.Regs[Rd] = CurInLoop ? RegProv {ProvKind::Unknown, 0} : Val;
    if (Rd >= 1U && Rd <= 3U) {
      St.DirtyArgMask |= static_cast<uint8_t>(1U << Rd);
    }
  };

  bool UsesUserMem = false;
  bool LegacySinglePtrX0Ok = (NumInsns <= 64 && LoopCount == 0);
  bool ExtendedOk = true;
  bool NeedsAlignGuardX0 = false;
  bool NeedsAlignGuardX1 = false;
  constexpr int64_t MaxSafeTebOffset = 0x1800;

  // Classify every memory access simultaneously against both:
  //   (1) Legacy PureSinglePtrX0 (zero-spill, [x0, x0+32) single-page guard), and
  //   (2) Extended DirectSafe / DirectWriteX0 / DirectWriteX1 (x0..x3 spilled on EmulatorStackBase,
  //       strict ZERO-memory-after-write invariant, no page-straddling stores).
  auto CheckMemOp = [&](const FlowState& St, uint32_t Rn, int64_t ByteOff, uint32_t AccessSize, bool IsStore, bool IsAtomic,
                        bool IsRegOffset) -> bool {
    if (Rn >= 31U) {
      return false;
    }
    const RegProv Base = St.Regs[Rn];

    // TEB [0, 0x1800) and PC-relative static reads are always non-user-memory.
    if (!IsStore && !IsAtomic && !IsRegOffset) {
      if (Base.Kind == ProvKind::TebConst) {
        const int64_t EffOff = Base.Offset + ByteOff;
        if (EffOff >= 0 && EffOff + static_cast<int64_t>(AccessSize) <= MaxSafeTebOffset) {
          return true;
        }
      }
      if (Base.Kind == ProvKind::PCRel && ByteOff >= 0 && ByteOff <= 0x1000) {
        return true;
      }
    }

    UsesUserMem = true;

    // Track legacy PureSinglePtrX0 eligibility.
    if (LegacySinglePtrX0Ok) {
      const int64_t EffOff = Base.Offset + ByteOff;
      const bool InX0Window = !IsRegOffset && Base.Kind == ProvKind::X0Const && St.DirtyArgMask == 0 && EffOff >= 0 &&
                              EffOff + static_cast<int64_t>(AccessSize) <= 32;
      if (!InX0Window) {
        LegacySinglePtrX0Ok = false;
      } else if (IsStore || IsAtomic) {
        if (St.WrittenMem || (IsAtomic && (EffOff % static_cast<int64_t>(AccessSize)) != 0)) {
          LegacySinglePtrX0Ok = false;
        }
      }
    }

    // Track extended tier eligibility (DirectSafe / DirectWriteX0 / DirectWriteX1).
    if (ExtendedOk) {
      if (St.WrittenMem) {
        // Strict invariant: once a path writes memory, ZERO subsequent memory ops (loads, stores,
        // or atomics) are allowed so no post-write fault can ever trigger a double-commit replay.
        ExtendedOk = false;
      } else if (!IsStore && !IsAtomic) {
        // Pure read-only load (any base, offset, pointer chase, reg-offset, LDAPR): side-effect-free.
      } else if (IsAtomic) {
        // LSE atomic (FEAT_LSE2 single-copy atomic or traps with EXCEPTION_DATATYPE_MISALIGNMENT
        // before modifying memory) or STXR/STLXR (traps before writing if misaligned).
        // Reject provably misaligned constant offsets to avoid hot misalignment replay loops.
        if (!IsRegOffset && (Base.Kind == ProvKind::X0Const || Base.Kind == ProvKind::X1Const)) {
          const int64_t EffOff = Base.Offset + ByteOff;
          if ((static_cast<uint64_t>(EffOff) & (AccessSize - 1ULL)) != 0) {
            ExtendedOk = false;
          }
        }
      } else if (AccessSize == 1U) {
        // 1-byte store (STRB/STLRB) can never straddle a 4 KB page boundary.
      } else if (!IsRegOffset && (AccessSize == 2U || AccessSize == 4U || AccessSize == 8U) &&
                 (Base.Kind == ProvKind::X0Const || Base.Kind == ProvKind::X1Const)) {
        // Naturally aligned 2/4/8-byte store (never 16B STP x) relative to x0 or x1:
        // runtime `tst x0/x1, #7` guarantees (Base + EffOff) % AccessSize == 0 -> zero page straddle.
        const int64_t EffOff = Base.Offset + ByteOff;
        if ((static_cast<uint64_t>(EffOff) & (AccessSize - 1ULL)) == 0) {
          if (Base.Kind == ProvKind::X0Const) {
            NeedsAlignGuardX0 = true;
          } else {
            NeedsAlignGuardX1 = true;
          }
        } else {
          ExtendedOk = false;
        }
      } else {
        ExtendedOk = false;
      }
    }

    return LegacySinglePtrX0Ok || ExtendedOk;
  };

  for (size_t Idx = 0; Idx < NumInsns; ++Idx) {
    const uint32_t Insn = Insns[Idx];

    if (Insn == 0xD65F03C0U) {
      continue; // ret
    }
    if ((Insn & 0xFC000000U) == 0x14000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<26>(Insn & 0x03FFFFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target <= static_cast<int64_t>(Idx) || Target >= static_cast<int64_t>(NumInsns)) {
        return Unsafe;
      }
      if (States[Idx].Reachable) {
        MergeInto(static_cast<size_t>(Target), States[Idx]);
      }
      continue;
    }
    if ((Insn & 0xFF000010U) == 0x54000000U || (Insn & 0x7E000000U) == 0x34000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<19>((Insn >> 5U) & 0x7FFFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target < 0 || Target >= static_cast<int64_t>(NumInsns)) {
        return Unsafe;
      }
      if (Target <= static_cast<int64_t>(Idx)) {
        if (!IsLoopBackBranch(Idx, static_cast<size_t>(Target))) {
          return Unsafe;
        }
        // Verified LL/SC retry back-edge: fallthrough to Idx + 1 carries WrittenMem == true.
        if (States[Idx].Reachable && Idx + 1 < NumInsns) {
          MergeInto(Idx + 1, States[Idx]);
        }
        continue;
      }
      if (States[Idx].Reachable) {
        MergeInto(static_cast<size_t>(Target), States[Idx]);
        if (Idx + 1 < NumInsns) {
          MergeInto(Idx + 1, States[Idx]);
        }
      }
      continue;
    }
    if ((Insn & 0x7E000000U) == 0x36000000U) {
      const int32_t Off = Detail::SignExtendLeafOffset<14>((Insn >> 5U) & 0x3FFFU);
      const int64_t Target = static_cast<int64_t>(Idx) + Off;
      if (Target <= static_cast<int64_t>(Idx) || Target >= static_cast<int64_t>(NumInsns)) {
        return Unsafe;
      }
      if (States[Idx].Reachable) {
        MergeInto(static_cast<size_t>(Target), States[Idx]);
        if (Idx + 1 < NumInsns) {
          MergeInto(Idx + 1, States[Idx]);
        }
      }
      continue;
    }

    if (!States[Idx].Reachable) {
      continue;
    }
    if (const LlscLoopInfo* LoopHdr = FindLoopHeader(Idx)) {
      if (States[Idx].WrittenMem) {
        return Unsafe; // Reject LL/SC loop after an earlier write on any path.
      }
      // Pre-widen all registers clobbered anywhere in [Header, BackBranch] at the loop header
      // so early exits before a later in-loop modification see the exact retry-loop fixed point.
      for (uint32_t r = 0; r < 31U; ++r) {
        if ((LoopHdr->ClobberMask & (1U << r)) != 0) {
          States[Idx].Regs[r] = {ProvKind::Unknown, 0};
        }
      }
      States[Idx].DirtyArgMask |= static_cast<uint8_t>((LoopHdr->ClobberMask >> 0U) & 0x0EU);
    }
    CurInLoop = IsInAnyLoop(Idx);
    FlowState Out = States[Idx];

    // Safe hints / barriers (no register or memory effects).
    if (IsSafeHintOrBarrier(Insn)) {
      // No state change.
    } else if ((Insn & 0x1F000000U) == 0x10000000U) {
      // ADR / ADRP -> PCRel
      SetReg(Out, Insn & 0x1FU, {ProvKind::PCRel, 0});
    } else if ((Insn & 0x1F800000U) == 0x11000000U) {
      // Add/Sub (immediate)
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const bool Is64 = ((Insn >> 31U) & 1U) != 0;
      const bool IsSub = ((Insn >> 30U) & 1U) != 0;
      const uint32_t Shift = (Insn >> 22U) & 3U;
      RegProv Val {ProvKind::Unknown, 0};
      if (Is64 && Shift <= 1U && Rn < 31U) {
        const int64_t Imm = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) << (Shift * 12U);
        const int64_t Delta = IsSub ? -Imm : Imm;
        const RegProv Base = Out.Regs[Rn];
        if (Base.Kind == ProvKind::X0Const || Base.Kind == ProvKind::X1Const || Base.Kind == ProvKind::TebConst) {
          Val = {Base.Kind, Base.Offset + Delta};
        } else if (Base.Kind == ProvKind::PCRel && !IsSub && Imm <= 0x1000) {
          Val = {ProvKind::PCRel, 0};
        }
      }
      SetReg(Out, Rd, Val);
    } else if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      // mov xRd, xRm (orr xRd, xzr, xRm)
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      const RegProv Val = (Rm < 31U) ? Out.Regs[Rm] : RegProv {ProvKind::Unknown, 0};
      SetReg(Out, Rd, Val);
    } else if (IsCondCmpInsn(Insn)) {
      // Conditional compare (writes NZCV only).
    } else if ((Insn & 0x3F000000U) == 0x39000000U) {
      // GPR Load/Store unsigned immediate
      const uint32_t Size = (Insn >> 30U) & 3U;
      const uint32_t AccessSize = 1U << Size;
      const uint32_t Opc = (Insn >> 22U) & 3U;
      const bool IsPrfm = (Size == 3U && Opc == 2U);
      const bool IsStore = (Opc == 0U);
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const int64_t ByteOff = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * static_cast<int64_t>(AccessSize);
      if (!IsPrfm) {
        if (!CheckMemOp(Out, Rn, ByteOff, AccessSize, IsStore, false, false)) {
          return Unsafe;
        }
        if (IsStore) {
          Out.WrittenMem = true;
        } else {
          SetReg(Out, Rt, {ProvKind::Unknown, 0});
        }
      }
    } else if ((Insn & 0x3F000000U) == 0x38000000U) {
      // GPR Load/Store unscaled / pre / post / reg-offset / LDAPR / LSE atomic
      const uint32_t Size = (Insn >> 30U) & 3U;
      const uint32_t AccessSize = 1U << Size;
      const uint32_t Opc = (Insn >> 22U) & 3U;
      const uint32_t Sub = (Insn >> 10U) & 3U;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      if (((Insn >> 21U) & 1U) != 0) {
        if (Sub == 2U) {
          // Register-offset load/store: allow read-only loads and 1B STRB on extended tier; reject 2/4/8B reg-offset stores.
          const bool IsPrfm = (Size == 3U && Opc == 2U);
          const bool IsStore = (Opc == 0U);
          if (!IsPrfm) {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, IsStore, false, true)) {
              return Unsafe;
            }
            if (IsStore) {
              Out.WrittenMem = true;
            } else {
              SetReg(Out, Rt, {ProvKind::Unknown, 0});
            }
          }
        } else if (Sub == 0U) {
          if ((Insn & 0x3FFFFC00U) == 0x38BFC000U) {
            // LDAPR (read-only load-acquireRCpc)
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, false, false)) {
              return Unsafe;
            }
            SetReg(Out, Rt, {ProvKind::Unknown, 0});
          } else {
            // LSE atomic (LDADD..LDUMIN, SWP)
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, true, false)) {
              return Unsafe;
            }
            Out.WrittenMem = true;
            SetReg(Out, Rt, {ProvKind::Unknown, 0});
          }
        } else {
          return Unsafe;
        }
      } else {
        const bool IsPrfm = (Size == 3U && Opc == 2U);
        const bool IsStore = (Opc == 0U);
        const int64_t Simm9 = Detail::SignExtendEntryBits((Insn >> 12U) & 0x1FFU, 9);
        const int64_t ByteOff = (Sub == 1U) ? 0 : Simm9;
        if (!IsPrfm) {
          if (!CheckMemOp(Out, Rn, ByteOff, AccessSize, IsStore, false, false)) {
            return Unsafe;
          }
          if (IsStore) {
            Out.WrittenMem = true;
          } else {
            SetReg(Out, Rt, {ProvKind::Unknown, 0});
          }
        }
        if (Sub == 1U || Sub == 3U) {
          RegProv NewRn {ProvKind::Unknown, 0};
          if (Rn < 31U &&
              (Out.Regs[Rn].Kind == ProvKind::X0Const || Out.Regs[Rn].Kind == ProvKind::X1Const || Out.Regs[Rn].Kind == ProvKind::TebConst)) {
            NewRn = {Out.Regs[Rn].Kind, Out.Regs[Rn].Offset + Simm9};
          }
          SetReg(Out, Rn, NewRn);
        }
      }
    } else if ((Insn & 0x3F000000U) == 0x08000000U) {
      // GPR Load/Store exclusive / load-acquire / store-release / LSE CAS
      const uint32_t Size = (Insn >> 30U) & 3U;
      const uint32_t AccessSize = 1U << Size;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rs = (Insn >> 16U) & 0x1FU;
      if ((Insn & 0x3FA07C00U) == 0x08A07C00U) {
        // LSE CAS/CASA/CASL/CASAL
        if (!CheckMemOp(Out, Rn, 0, AccessSize, false, true, false)) {
          return Unsafe;
        }
        Out.WrittenMem = true;
        SetReg(Out, Rs, {ProvKind::Unknown, 0});
      } else {
        const bool O2 = ((Insn >> 23U) & 1U) != 0;
        const bool L = ((Insn >> 22U) & 1U) != 0;
        if (!O2) {
          if (L) {
            // LDXR/LDAXR: reject provably misaligned constant offsets on X0/X1 (would trap in a loop).
            if (ExtendedOk && (Out.Regs[Rn].Kind == ProvKind::X0Const || Out.Regs[Rn].Kind == ProvKind::X1Const) &&
                (static_cast<uint64_t>(Out.Regs[Rn].Offset) & (AccessSize - 1ULL)) != 0) {
              ExtendedOk = false;
            }
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, false, false)) {
              return Unsafe;
            }
            SetReg(Out, Rt, {ProvKind::Unknown, 0});
          } else {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, true, false)) {
              return Unsafe;
            }
            Out.WrittenMem = true;
            SetReg(Out, Rs, {ProvKind::Unknown, 0});
          }
        } else {
          if (L) {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, false, false)) {
              return Unsafe;
            }
            SetReg(Out, Rt, {ProvKind::Unknown, 0});
          } else {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, true, false, false)) {
              return Unsafe;
            }
            Out.WrittenMem = true;
          }
        }
      }
    } else if ((Insn & 0x3E000000U) == 0x28000000U) {
      // GPR Load/Store pair (LDP/STP/LDNP/STNP)
      const uint32_t Opc = (Insn >> 30U) & 3U;
      const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
      if (Opc == 3U || (Opc == 1U && !IsLoad)) {
        return Unsafe;
      }
      const uint32_t ElemSize = (Opc == 2U) ? 8U : 4U;
      const uint32_t AccessSize = 2U * ElemSize;
      const uint32_t Mode = (Insn >> 23U) & 3U;
      const int64_t Simm7 = Detail::SignExtendEntryBits((Insn >> 15U) & 0x7FU, 7);
      const int64_t ScaledImm = Simm7 * static_cast<int64_t>(ElemSize);
      const int64_t ByteOff = (Mode == 1U) ? 0 : ScaledImm;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
      if (!CheckMemOp(Out, Rn, ByteOff, AccessSize, !IsLoad, false, false)) {
        return Unsafe;
      }
      if (IsLoad) {
        SetReg(Out, Rt, {ProvKind::Unknown, 0});
        SetReg(Out, Rt2, {ProvKind::Unknown, 0});
      } else {
        Out.WrittenMem = true;
      }
      if (Mode == 1U || Mode == 3U) {
        RegProv NewRn {ProvKind::Unknown, 0};
        if (Rn < 31U &&
            (Out.Regs[Rn].Kind == ProvKind::X0Const || Out.Regs[Rn].Kind == ProvKind::X1Const || Out.Regs[Rn].Kind == ProvKind::TebConst)) {
          NewRn = {Out.Regs[Rn].Kind, Out.Regs[Rn].Offset + ScaledImm};
        }
        SetReg(Out, Rn, NewRn);
      }
    } else if ((Insn & 0x3F000000U) == 0x18000000U) {
      // GPR Load register (literal) - PC-relative, no user memory.
      const uint32_t Opc = (Insn >> 30U) & 3U;
      if (Opc != 3U) {
        SetReg(Out, Insn & 0x1FU, {ProvKind::Unknown, 0});
      }
    } else {
      // Any other verified ALU instruction (writes Rd in bits [4:0]).
      SetReg(Out, Insn & 0x1FU, {ProvKind::Unknown, 0});
    }

    if (Idx + 1 < NumInsns) {
      MergeInto(Idx + 1, Out);
    }
  }

  if (!UsesUserMem && LoopCount == 0) {
    return Arm64ECPureLeafSafetyResult {
      .Safety = Arm64ECPureLeafSafety::PureNoUserMem,
      .VerifiedBytes = static_cast<uint32_t>(BodyBytes),
    };
  }
  if (LegacySinglePtrX0Ok) {
    return Arm64ECPureLeafSafetyResult {
      .Safety = Arm64ECPureLeafSafety::PureSinglePtrX0,
      .VerifiedBytes = static_cast<uint32_t>(BodyBytes),
    };
  }
  if (!ExtendedOk || (NeedsAlignGuardX0 && NeedsAlignGuardX1)) {
    return Unsafe;
  }
  Arm64ECPureLeafSafety Safety = Arm64ECPureLeafSafety::PureReadOnlyOrAtomic;
  if (NeedsAlignGuardX0) {
    Safety = Arm64ECPureLeafSafety::PureAlignedWriteX0;
  } else if (NeedsAlignGuardX1) {
    Safety = Arm64ECPureLeafSafety::PureAlignedWriteX1;
  }
  return Arm64ECPureLeafSafetyResult {
    .Safety = Safety,
    .VerifiedBytes = static_cast<uint32_t>(BodyBytes),
  };
}

// Maximum number of bounded tail-jump hops (1-insn `b rel26`, 3-insn `adrp+ldr+br` IAT jump,
// or 5-insn LLD `__icall_helper_arm64ec` Main-IAT fallback for synthetic fast leaves) followed
// when resolving ARM64EC fast leaves.
constexpr size_t ARM64EC_FAST_LEAF_MAX_HOPS = 3;

enum class Arm64ECFastLeafHopKind : uint8_t {
  None = 0,
  DirectBranch,       // 1 insn (4 bytes): `b rel26`
  IatJump,            // 3 insns (12 bytes): `adrp xR; ldr xR, [xR, #off]; br xR`
  IcallHelperIatJump, // 5 insns (20 bytes): `adrp x11; ldr x11; adrp x10; add x10; b __icall_helper_arm64ec`
};

struct Arm64ECFastLeafDecodedHop {
  Arm64ECFastLeafHopKind Kind {Arm64ECFastLeafHopKind::None};
  uint64_t BranchTarget {}; // Resolved target for DirectBranch or __icall_helper_arm64ec for IcallHelperIatJump
  uint64_t IatSlotAddr {};  // Resolved 8-byte IAT slot address for IatJump / IcallHelperIatJump
  uint8_t ScratchReg {31};  // Register clobbered by IatJump (31 for DirectBranch / IcallHelperIatJump)
  uint8_t WrapperBytes {};  // 4 for DirectBranch, 12 for IatJump, 20 for IcallHelperIatJump
};

struct Arm64ECFastLeafHopChain {
  uint64_t EntryAddr {};
  uint64_t ResolvedAddr {};
  uint8_t HopCount {};
  bool ClobbersX0 {};
  uint32_t ClobberedRegMask {};
  std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS> HopTargetAddr {};
  std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS> IatSlotAddr {};
  std::array<uint8_t, ARM64EC_FAST_LEAF_MAX_HOPS> HopSiteBytes {};
  // Populated when an IcallHelperIatJump hop resolves through LLD's __icall_helper_arm64ec
  // Main-IAT fallback (e.g. Wine kernel32 -import stubs when AuxiliaryIAT is unpatched).
  uint64_t TargetFfsAddr {};
  uint64_t IcallHelperAddr {};
  uint64_t IcallCheckSlotAddr {};
};

// Scratch registers safe for a 3-insn `adrp xR; ldr xR, [xR, #off]; br xR` IAT hop executed
// directly by DirectCallECLeaf* (excludes x4..x7, x13/x14 fault-replay regs, x17 CallRetSP,
// x18 TEB, x19..x30 callee-saved/SRA/LR, and sp/xzr). Includes x16 (IP0) for LLD import stubs
// and x0..x3/x8..x12/x15 for LLVM dllimport tail-call wrappers.
constexpr bool IsAllowedFastLeafHopScratchReg(uint32_t Reg) {
  return Reg <= 3U || (Reg >= 8U && Reg <= 12U) || Reg == 15U || Reg == 16U;
}

inline Arm64ECFastLeafDecodedHop DecodeArm64ECFastLeafHop(const uint32_t* Insns, size_t NumInsns, uint64_t Pc) {
  Arm64ECFastLeafDecodedHop None {};
  if (!Insns || NumInsns == 0 || (Pc & 3ULL) != 0) {
    return None;
  }

  const uint32_t Insn0 = Insns[0];
  // 1-insn direct tail branch: `b rel26`
  if ((Insn0 & 0xFC000000U) == 0x14000000U) {
    const int64_t Imm26 = Detail::SignExtendEntryBits(Insn0 & 0x03FFFFFFU, 26);
    if (Imm26 == 0) {
      return None; // Reject self-loop.
    }
    const int64_t Target = static_cast<int64_t>(Pc) + Imm26 * 4;
    if (Target <= 0) {
      return None;
    }
    return Arm64ECFastLeafDecodedHop {
      .Kind = Arm64ECFastLeafHopKind::DirectBranch,
      .BranchTarget = static_cast<uint64_t>(Target),
      .IatSlotAddr = 0,
      .ScratchReg = 31,
      .WrapperBytes = 4,
    };
  }

  // 3-insn IAT tail jump: `adrp xR, page; ldr xR, [xR, #off]; br xR`
  if (NumInsns >= 3 && (Insn0 & 0x9F000000U) == 0x90000000U) {
    const uint32_t Reg = Insn0 & 0x1FU;
    if (!IsAllowedFastLeafHopScratchReg(Reg)) {
      return None;
    }
    const uint32_t Insn1 = Insns[1];
    const uint32_t Insn2 = Insns[2];
    if ((Insn1 & 0xFFC00000U) != 0xF9400000U || (Insn2 & 0xFFFFFC1FU) != 0xD61F0000U) {
      return None;
    }
    const uint32_t LdrRt = Insn1 & 0x1FU;
    const uint32_t LdrRn = (Insn1 >> 5U) & 0x1FU;
    const uint32_t BrRn = (Insn2 >> 5U) & 0x1FU;
    if (LdrRt != Reg || LdrRn != Reg || BrRn != Reg) {
      return None;
    }
    const uint64_t ImmLo = (Insn0 >> 29U) & 0x3U;
    const uint64_t ImmHi = (Insn0 >> 5U) & 0x7FFFFU;
    const int64_t PageOff = Detail::SignExtendEntryBits((ImmHi << 2U) | ImmLo, 21) << 12;
    const uint64_t PageBase = (Pc & ~uint64_t {0xFFFULL}) + static_cast<uint64_t>(PageOff);
    const uint64_t SlotOff = static_cast<uint64_t>((Insn1 >> 10U) & 0xFFFU) * 8ULL;
    const uint64_t SlotAddr = PageBase + SlotOff;
    if (SlotAddr == 0 || SlotAddr < PageBase || (SlotAddr & 7ULL) != 0) {
      return None;
    }
    return Arm64ECFastLeafDecodedHop {
      .Kind = Arm64ECFastLeafHopKind::IatJump,
      .BranchTarget = 0,
      .IatSlotAddr = SlotAddr,
      .ScratchReg = static_cast<uint8_t>(Reg),
      .WrapperBytes = 12,
    };
  }

  return None;
}

// Decodes LLD's 5-instruction ARM64EC Main-IAT fallback stub (reached when AuxiliaryIAT is
// unpatched, e.g. Wine `kernel32.dll` `-import` exports):
//   adrp x11, __imp_<Name>
//   ldr  x11, [x11, #off]
//   adrp x10, <exit_thunk_page>
//   add  x10, x10, #imm12
//   b    __icall_helper_arm64ec
// Only used for synthetic/inline fast leaves (never for Direct0Arg/Direct1Arg).
inline Arm64ECFastLeafDecodedHop DecodeArm64ECIcallHelperFallback(const uint32_t* Insns, size_t NumInsns, uint64_t Pc) {
  Arm64ECFastLeafDecodedHop None {};
  if (!Insns || NumInsns < 5 || (Pc & 3ULL) != 0) {
    return None;
  }
  const uint32_t Insn0 = Insns[0];
  const uint32_t Insn1 = Insns[1];
  const uint32_t Insn2 = Insns[2];
  const uint32_t Insn3 = Insns[3];
  const uint32_t Insn4 = Insns[4];

  if ((Insn0 & 0x9F00001FU) != 0x9000000BU || // adrp x11, #page
      (Insn1 & 0xFFC003FFU) != 0xF940016BU || // ldr  x11, [x11, #imm12*8]
      (Insn2 & 0x9F00001FU) != 0x9000000AU || // adrp x10, #page
      (Insn3 & 0xFFC003FFU) != 0x9100014AU || // add  x10, x10, #imm12
      (Insn4 & 0xFC000000U) != 0x14000000U) { // b    rel26
    return None;
  }

  const uint64_t ImmLo = (Insn0 >> 29U) & 0x3U;
  const uint64_t ImmHi = (Insn0 >> 5U) & 0x7FFFFU;
  const int64_t PageOff = Detail::SignExtendEntryBits((ImmHi << 2U) | ImmLo, 21) << 12;
  const uint64_t PageBase = (Pc & ~uint64_t {0xFFFULL}) + static_cast<uint64_t>(PageOff);
  const uint64_t SlotOff = static_cast<uint64_t>((Insn1 >> 10U) & 0xFFFU) * 8ULL;
  const uint64_t SlotAddr = PageBase + SlotOff;
  if (SlotAddr == 0 || SlotAddr < PageBase || (SlotAddr & 7ULL) != 0) {
    return None;
  }

  const int64_t Imm26 = Detail::SignExtendEntryBits(Insn4 & 0x03FFFFFFU, 26);
  if (Imm26 == 0) {
    return None;
  }
  const int64_t HelperTarget = static_cast<int64_t>(Pc + 16ULL) + Imm26 * 4;
  if (HelperTarget <= 0) {
    return None;
  }

  return Arm64ECFastLeafDecodedHop {
    .Kind = Arm64ECFastLeafHopKind::IcallHelperIatJump,
    .BranchTarget = static_cast<uint64_t>(HelperTarget),
    .IatSlotAddr = SlotAddr,
    .ScratchReg = 31,
    .WrapperBytes = 20,
  };
}

// Verifies the exact 7-instruction (28-byte) `__icall_helper_arm64ec` helper emitted by
// Wine's libwinecrt0 and llvm-mingw:
//   stp x29, x30, [sp, #-0x10]!
//   mov x29, sp
//   adrp x16, __os_arm64x_dispatch_icall
//   ldr  x16, [x16, #off]
//   blr  x16
//   ldp x29, x30, [sp], #0x10
//   br  x11
// On match, writes the decoded `__os_arm64x_dispatch_icall` slot address to `OutCheckSlotAddr`.
inline bool VerifyArm64ECIcallHelper(const uint32_t* Insns, size_t NumInsns, uint64_t HelperPc, uint64_t& OutCheckSlotAddr) {
  OutCheckSlotAddr = 0;
  if (!Insns || NumInsns < 7 || (HelperPc & 3ULL) != 0) {
    return false;
  }
  if (Insns[0] != 0xA9BF7BFDU ||                 // stp x29, x30, [sp, #-0x10]!
      Insns[1] != 0x910003FDU ||                 // mov x29, sp
      (Insns[2] & 0x9F00001FU) != 0x90000010U || // adrp x16, #page
      (Insns[3] & 0xFFC003FFU) != 0xF9400210U || // ldr  x16, [x16, #imm12*8]
      Insns[4] != 0xD63F0200U ||                 // blr x16
      Insns[5] != 0xA8C17BFDU ||                 // ldp x29, x30, [sp], #0x10
      Insns[6] != 0xD61F0160U) {                 // br  x11
    return false;
  }

  const uint64_t AdrpPc = HelperPc + 8ULL;
  const uint64_t ImmLo = (Insns[2] >> 29U) & 0x3U;
  const uint64_t ImmHi = (Insns[2] >> 5U) & 0x7FFFFU;
  const int64_t PageOff = Detail::SignExtendEntryBits((ImmHi << 2U) | ImmLo, 21) << 12;
  const uint64_t PageBase = (AdrpPc & ~uint64_t {0xFFFULL}) + static_cast<uint64_t>(PageOff);
  const uint64_t SlotOff = static_cast<uint64_t>((Insns[3] >> 10U) & 0xFFFU) * 8ULL;
  const uint64_t SlotAddr = PageBase + SlotOff;
  if (SlotAddr == 0 || SlotAddr < PageBase || (SlotAddr & 7ULL) != 0) {
    return false;
  }
  OutCheckSlotAddr = SlotAddr;
  return true;
}

// Follows up to ARM64EC_FAST_LEAF_MAX_HOPS (3) tail-jump hops starting at `EntryAddr`,
// supporting DirectBranch, IatJump, and (when used for synthetic/inline fast leaves)
// LLD's `__icall_helper_arm64ec` Main-IAT fallback -> unmodified 14B `.hexpthk` FFS -> NativeEC.
template<typename ReadExecWordsFn, typename ReadRoIatSlotFn, typename IsValidEcTargetFn, typename ValidateIcallCheckSlotFn, typename CollapseTargetFfsFn>
inline bool ResolveArm64ECFastLeafHopsWithIcallHelper(uint64_t EntryAddr, ReadExecWordsFn&& ReadExecWords, ReadRoIatSlotFn&& ReadRoIatSlot,
                                                      IsValidEcTargetFn&& IsValidEcTarget, ValidateIcallCheckSlotFn&& ValidateIcallCheckSlot,
                                                      CollapseTargetFfsFn&& CollapseTargetFfs, Arm64ECFastLeafHopChain& OutChain) {
  OutChain = {};
  if ((EntryAddr & 3ULL) != 0 || !IsValidEcTarget(EntryAddr)) {
    return false;
  }
  OutChain.EntryAddr = EntryAddr;
  OutChain.ResolvedAddr = EntryAddr;

  for (size_t Hop = 0; Hop < ARM64EC_FAST_LEAF_MAX_HOPS; ++Hop) {
    uint32_t Insns[5] {};
    const size_t Count = ReadExecWords(OutChain.ResolvedAddr, Insns, 5);
    if (Count == 0) {
      return false;
    }

    auto Decoded = DecodeArm64ECFastLeafHop(Insns, Count, OutChain.ResolvedAddr);
    if (Decoded.Kind == Arm64ECFastLeafHopKind::None) {
      Decoded = DecodeArm64ECIcallHelperFallback(Insns, Count, OutChain.ResolvedAddr);
    }
    if (Decoded.Kind == Arm64ECFastLeafHopKind::None) {
      return true;
    }

    uint64_t NextTarget = 0;
    if (Decoded.Kind == Arm64ECFastLeafHopKind::DirectBranch) {
      NextTarget = Decoded.BranchTarget;
    } else if (Decoded.Kind == Arm64ECFastLeafHopKind::IatJump) {
      if (!ReadRoIatSlot(Decoded.IatSlotAddr, NextTarget)) {
        return false;
      }
    } else {
      // IcallHelperIatJump: allow at most one per chain so tracking fields stay exact.
      if (OutChain.IcallHelperAddr != 0 || !IsValidEcTarget(Decoded.BranchTarget)) {
        return false;
      }
      uint32_t HelperInsns[7] {};
      const size_t HelperCount = ReadExecWords(Decoded.BranchTarget, HelperInsns, 7);
      uint64_t CheckSlotAddr = 0;
      if (!VerifyArm64ECIcallHelper(HelperInsns, HelperCount, Decoded.BranchTarget, CheckSlotAddr) ||
          !ValidateIcallCheckSlot(Decoded.BranchTarget, CheckSlotAddr)) {
        return false;
      }
      uint64_t RawTarget = 0;
      if (!ReadRoIatSlot(Decoded.IatSlotAddr, RawTarget)) {
        return false;
      }
      uint64_t TargetFfs = 0;
      if (IsValidEcTarget(RawTarget)) {
        NextTarget = RawTarget;
      } else if (CollapseTargetFfs(RawTarget, NextTarget)) {
        TargetFfs = RawTarget;
      } else {
        return false;
      }
      OutChain.IcallHelperAddr = Decoded.BranchTarget;
      OutChain.IcallCheckSlotAddr = CheckSlotAddr;
      OutChain.TargetFfsAddr = TargetFfs;
      OutChain.ClobberedRegMask |= (1U << 10) | (1U << 11) | (1U << 16);
    }

    if (NextTarget == OutChain.EntryAddr) {
      return false; // Reject cycle.
    }
    for (uint8_t prev = 0; prev < OutChain.HopCount; ++prev) {
      if (NextTarget == OutChain.HopTargetAddr[prev]) {
        return false; // Reject cycle.
      }
    }
    if (!IsValidEcTarget(NextTarget)) {
      return false;
    }

    OutChain.HopTargetAddr[Hop] = NextTarget;
    OutChain.IatSlotAddr[Hop] = Decoded.IatSlotAddr;
    OutChain.HopSiteBytes[Hop] = Decoded.WrapperBytes;
    if (Decoded.Kind == Arm64ECFastLeafHopKind::IatJump) {
      OutChain.ClobberedRegMask |= (1U << Decoded.ScratchReg);
      if (Decoded.ScratchReg == 0) {
        OutChain.ClobbersX0 = true;
      }
    }
    OutChain.HopCount = static_cast<uint8_t>(Hop + 1);
    OutChain.ResolvedAddr = NextTarget;
  }

  // After following ARM64EC_FAST_LEAF_MAX_HOPS hops, reject if the resolved address is still another hop.
  uint32_t FinalInsns[5] {};
  const size_t FinalCount = ReadExecWords(OutChain.ResolvedAddr, FinalInsns, 5);
  if (FinalCount == 0) {
    return false;
  }
  if (DecodeArm64ECFastLeafHop(FinalInsns, FinalCount, OutChain.ResolvedAddr).Kind != Arm64ECFastLeafHopKind::None ||
      DecodeArm64ECIcallHelperFallback(FinalInsns, FinalCount, OutChain.ResolvedAddr).Kind != Arm64ECFastLeafHopKind::None) {
    return false;
  }
  return true;
}

// Follows up to ARM64EC_FAST_LEAF_MAX_HOPS (3) direct tail-jump hops (`b` / `adrp+ldr+br`)
// starting at `EntryAddr` (never accepts `__icall_helper_arm64ec` Main-IAT fallbacks; safe for
// Direct0Arg/Direct1Arg leaves executed directly via `blr x9`).
// Returns false if a decoded hop points to an invalid/writable IAT slot, an invalid/non-EC target,
// a cycle, or exceeds the 3-hop bound (a 4th hop at the resolved address).
// Returns true with `OutChain.HopCount == 0` when `EntryAddr` is already a non-hop body.
template<typename ReadExecCodeFn, typename ReadRoIatSlotFn, typename IsValidEcTargetFn>
inline bool ResolveArm64ECFastLeafHops(uint64_t EntryAddr, ReadExecCodeFn&& ReadExecCode, ReadRoIatSlotFn&& ReadRoIatSlot,
                                       IsValidEcTargetFn&& IsValidEcTarget, Arm64ECFastLeafHopChain& OutChain) {
  OutChain = {};
  if ((EntryAddr & 3ULL) != 0 || !IsValidEcTarget(EntryAddr)) {
    return false;
  }
  OutChain.EntryAddr = EntryAddr;
  OutChain.ResolvedAddr = EntryAddr;

  for (size_t Hop = 0; Hop < ARM64EC_FAST_LEAF_MAX_HOPS; ++Hop) {
    uint32_t Insns[3] {};
    const size_t Count = ReadExecCode(OutChain.ResolvedAddr, Insns);
    if (Count == 0) {
      return false;
    }
    const auto Decoded = DecodeArm64ECFastLeafHop(Insns, Count, OutChain.ResolvedAddr);
    if (Decoded.Kind == Arm64ECFastLeafHopKind::None) {
      return true;
    }

    uint64_t NextTarget = 0;
    if (Decoded.Kind == Arm64ECFastLeafHopKind::DirectBranch) {
      NextTarget = Decoded.BranchTarget;
    } else {
      if (!ReadRoIatSlot(Decoded.IatSlotAddr, NextTarget)) {
        return false;
      }
    }

    if (NextTarget == OutChain.EntryAddr) {
      return false; // Reject cycle.
    }
    for (uint8_t prev = 0; prev < OutChain.HopCount; ++prev) {
      if (NextTarget == OutChain.HopTargetAddr[prev]) {
        return false; // Reject cycle.
      }
    }
    if (!IsValidEcTarget(NextTarget)) {
      return false;
    }

    OutChain.HopTargetAddr[Hop] = NextTarget;
    OutChain.IatSlotAddr[Hop] = Decoded.IatSlotAddr;
    OutChain.HopSiteBytes[Hop] = Decoded.WrapperBytes;
    if (Decoded.Kind == Arm64ECFastLeafHopKind::IatJump) {
      OutChain.ClobberedRegMask |= (1U << Decoded.ScratchReg);
      if (Decoded.ScratchReg == 0) {
        OutChain.ClobbersX0 = true;
      }
    }
    OutChain.HopCount = static_cast<uint8_t>(Hop + 1);
    OutChain.ResolvedAddr = NextTarget;
  }

  // After following ARM64EC_FAST_LEAF_MAX_HOPS hops, reject if the resolved address is still another hop.
  uint32_t FinalInsns[3] {};
  const size_t FinalCount = ReadExecCode(OutChain.ResolvedAddr, FinalInsns);
  if (FinalCount == 0) {
    return false;
  }
  if (DecodeArm64ECFastLeafHop(FinalInsns, FinalCount, OutChain.ResolvedAddr).Kind != Arm64ECFastLeafHopKind::None) {
    return false;
  }
  return true;
}

struct Arm64ECFastLeafRangeMatch {
  bool FFSHit {};
  bool WrapperHit {};
  bool IatHit {};
  bool TargetHit {};

  constexpr bool AnyNativeOrHopHit() const {
    return WrapperHit || IatHit || TargetHit;
  }
  constexpr bool AnyHit() const {
    return FFSHit || AnyNativeOrHopHit();
  }
};

// Page-granularity overlap check across every code/IAT range owned by a (0..3)-hop fast-leaf entry:
// FFS (14 bytes), entry wrapper site, intermediate hop sites, IAT slot(s) (8 bytes each), optional
// `__icall_helper_arm64ec` (28 bytes), CHPE check slot (8 bytes), target FFS (14 bytes), and
// resolved target body (`ResolvedBodyBytes`).
inline Arm64ECFastLeafRangeMatch MatchArm64ECFastLeafRanges(
  uint64_t FFSAddr, uint64_t EntryAddr, uint64_t ResolvedAddr, uint32_t ResolvedBodyBytes, uint8_t HopCount,
  const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopTargetAddr, const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& IatSlotAddr,
  const std::array<uint8_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopSiteBytes, uint64_t RangeStart, uint64_t RangeSize, uint64_t PageSize = 4096,
  uint64_t TargetFfsAddr = 0, uint64_t IcallHelperAddr = 0, uint64_t IcallCheckSlotAddr = 0) {
  Arm64ECFastLeafRangeMatch Result {};
  if (RangeSize == 0 || PageSize == 0 || (PageSize & (PageSize - 1)) != 0) {
    return Result;
  }

  const uint64_t PageMask = ~(PageSize - 1ULL);
  const auto AlignPageRange = [PageSize, PageMask](uint64_t Addr, uint64_t Len) -> std::pair<uint64_t, uint64_t> {
    const uint64_t SafeLen = Len ? Len : 1;
    const uint64_t Start = Addr & PageMask;
    const uint64_t RawEnd = Addr + SafeLen;
    if (RawEnd < Addr || RawEnd > (~uint64_t {0} - (PageSize - 1ULL))) {
      return {Start, ~uint64_t {0}};
    }
    return {Start, (RawEnd + PageSize - 1ULL) & PageMask};
  };
  const auto Overlaps = [&](uint64_t Addr, uint64_t Len, const std::pair<uint64_t, uint64_t>& Query) -> bool {
    const auto [A, B] = AlignPageRange(Addr, Len);
    return A < Query.second && B > Query.first;
  };

  const auto QueryRange = AlignPageRange(RangeStart, RangeSize);
  const uint32_t BodyLen = ResolvedBodyBytes ? ResolvedBodyBytes : 4U;

  if (FFSAddr != 0 && Overlaps(FFSAddr, 14, QueryRange)) {
    Result.FFSHit = true;
  }

  if (HopCount == 0) {
    if (EntryAddr != 0 && Overlaps(EntryAddr, BodyLen, QueryRange)) {
      Result.WrapperHit = true;
      Result.TargetHit = true;
    }
    return Result;
  }

  const uint8_t ClampedHops = HopCount > ARM64EC_FAST_LEAF_MAX_HOPS ? static_cast<uint8_t>(ARM64EC_FAST_LEAF_MAX_HOPS) : HopCount;
  if (EntryAddr != 0 && Overlaps(EntryAddr, HopSiteBytes[0] ? HopSiteBytes[0] : 4U, QueryRange)) {
    Result.WrapperHit = true;
  }
  for (uint8_t h = 0; h < ClampedHops; ++h) {
    if (IatSlotAddr[h] != 0 && Overlaps(IatSlotAddr[h], sizeof(uint64_t), QueryRange)) {
      Result.IatHit = true;
    }
    if (h + 1 < ClampedHops && HopTargetAddr[h] != 0 && Overlaps(HopTargetAddr[h], HopSiteBytes[h + 1] ? HopSiteBytes[h + 1] : 4U, QueryRange)) {
      Result.TargetHit = true;
    }
  }
  if (IcallHelperAddr != 0 && Overlaps(IcallHelperAddr, 28, QueryRange)) {
    Result.WrapperHit = true;
  }
  if (IcallCheckSlotAddr != 0 && Overlaps(IcallCheckSlotAddr, sizeof(uint64_t), QueryRange)) {
    Result.IatHit = true;
  }
  if (TargetFfsAddr != 0 && Overlaps(TargetFfsAddr, 14, QueryRange)) {
    Result.TargetHit = true;
  }
  if (ResolvedAddr != 0 && Overlaps(ResolvedAddr, BodyLen, QueryRange)) {
    Result.TargetHit = true;
  }
  return Result;
}

// Checks whether a faulting `Pc` lies inside either the resolved direct-leaf body or any hop
// wrapper instruction belonging to a registered (0..3)-hop direct leaf entry.
inline bool IsPcInArm64ECFastLeafChain(uint64_t Pc, uint64_t EntryAddr, uint64_t ResolvedAddr, uint32_t VerifiedBodySize, uint8_t HopCount,
                                       const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopTargetAddr,
                                       const std::array<uint8_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopSiteBytes) {
  if (VerifiedBodySize == 0) {
    return false;
  }
  if (Pc >= ResolvedAddr && Pc < ResolvedAddr + VerifiedBodySize) {
    return true;
  }
  if (HopCount == 0) {
    return false;
  }
  const uint8_t ClampedHops = HopCount > ARM64EC_FAST_LEAF_MAX_HOPS ? static_cast<uint8_t>(ARM64EC_FAST_LEAF_MAX_HOPS) : HopCount;
  if (HopSiteBytes[0] != 0 && Pc >= EntryAddr && Pc < EntryAddr + HopSiteBytes[0]) {
    return true;
  }
  for (uint8_t h = 1; h < ClampedHops; ++h) {
    if (HopSiteBytes[h] != 0 && Pc >= HopTargetAddr[h - 1] && Pc < HopTargetAddr[h - 1] + HopSiteBytes[h]) {
      return true;
    }
  }
  return false;
}

// Attempts a 1-hop ARM64EC `.hexpthk` fast-forward sequence collapse for an already-devirtualized
// read-only IAT/GOT target. Verifies that `TargetRIP` is 16-byte aligned, in canonical 47-bit user
// space, not already ARM64EC code, resides in a read-only non-writable executable range, and holds
// an unmodified 14-byte `.hexpthk` FFS jumping to a canonical ARM64EC target.
template<typename IsEcCodeFn, typename IsReadOnlyExecFn, typename ReadBytesFn>
inline bool TryCollapseArm64ECFfsHop(uint64_t TargetRIP, IsEcCodeFn&& IsEcCode, IsReadOnlyExecFn&& IsReadOnlyExec, ReadBytesFn&& ReadBytes,
                                     uint64_t& OutNativeEC) {
  constexpr size_t FFSLength = 14;
  constexpr uint64_t MaxUserAddr = 1ULL << 47;
  if (TargetRIP == 0 || (TargetRIP & 0xFULL) != 0 || TargetRIP >= MaxUserAddr || MaxUserAddr - TargetRIP < FFSLength) {
    return false;
  }
  if (IsEcCode(TargetRIP)) {
    return false;
  }
  if (!IsReadOnlyExec(TargetRIP, FFSLength)) {
    return false;
  }
  uint8_t FFSBytes[FFSLength];
  if (!ReadBytes(TargetRIP, FFSBytes, FFSLength)) {
    return false;
  }
  uint64_t NativeEC {};
  if (!IsUnmodifiedArm64ECFfs(TargetRIP, FFSBytes, NativeEC) || NativeEC == 0 || NativeEC >= MaxUserAddr || !IsEcCode(NativeEC)) {
    return false;
  }
  OutNativeEC = NativeEC;
  return true;
}

struct Arm64ECFfsCollapseResult {
  uint64_t NativeEC {};
  uint64_t FfsAddr {};
  // Non-zero when collapsed through a 6-byte x64 `ff 25 <rel32>` (`jmpq *[RO IAT]`) thunk
  // (e.g. Wine `kernel32!SetLastError` -> RO IAT -> `ntdll!RtlSetLastWin32Error` FFS).
  uint64_t IatThunkAddr {};
  uint64_t IatSlotAddr {};
};

// Collapses either:
//  1. A direct 16B-aligned 14-byte `.hexpthk` FFS -> NativeEC, OR
//  2. A 6-byte read-only x64 `ff 25 <rel32>` import thunk -> read-only 8-byte IAT slot ->
//     16B-aligned 14-byte `.hexpthk` FFS -> NativeEC.
// Returns every intermediate address in `OutResult` so callers record all touched pages in CodePages.
template<typename IsEcCodeFn, typename IsReadOnlyExecFn, typename IsReadOnlyDataFn, typename ReadBytesFn>
inline bool
TryCollapseArm64ECFfsOrImportThunkHop(uint64_t TargetRIP, IsEcCodeFn&& IsEcCode, IsReadOnlyExecFn&& IsReadOnlyExec,
                                      IsReadOnlyDataFn&& IsReadOnlyData, ReadBytesFn&& ReadBytes, Arm64ECFfsCollapseResult& OutResult) {
  OutResult = {};
  uint64_t NativeEC {};
  if (TryCollapseArm64ECFfsHop(TargetRIP, IsEcCode, IsReadOnlyExec, ReadBytes, NativeEC)) {
    OutResult.NativeEC = NativeEC;
    OutResult.FfsAddr = TargetRIP;
    return true;
  }

  constexpr size_t JmpThunkLen = 6;
  constexpr uint64_t MaxUserAddr = 1ULL << 47;
  if (TargetRIP == 0 || TargetRIP >= MaxUserAddr || (MaxUserAddr - TargetRIP) < JmpThunkLen) {
    return false;
  }
  if (IsEcCode(TargetRIP) || !IsReadOnlyExec(TargetRIP, JmpThunkLen)) {
    return false;
  }
  uint8_t ThunkBytes[JmpThunkLen];
  if (!ReadBytes(TargetRIP, ThunkBytes, JmpThunkLen) || ThunkBytes[0] != 0xFFU || ThunkBytes[1] != 0x25U) {
    return false;
  }

  int32_t Disp32 {};
  std::memcpy(&Disp32, ThunkBytes + 2, sizeof(Disp32));
  const int64_t SlotSigned = static_cast<int64_t>(TargetRIP + JmpThunkLen) + static_cast<int64_t>(Disp32);
  if (SlotSigned <= 0) {
    return false;
  }
  const uint64_t SlotAddr = static_cast<uint64_t>(SlotSigned);
  if (SlotAddr >= MaxUserAddr || (MaxUserAddr - SlotAddr) < sizeof(uint64_t) || !IsReadOnlyData(SlotAddr, sizeof(uint64_t))) {
    return false;
  }

  uint64_t FfsAddr {};
  if (!ReadBytes(SlotAddr, reinterpret_cast<uint8_t*>(&FfsAddr), sizeof(FfsAddr))) {
    return false;
  }
  if (!TryCollapseArm64ECFfsHop(FfsAddr, IsEcCode, IsReadOnlyExec, ReadBytes, NativeEC)) {
    return false;
  }

  OutResult.NativeEC = NativeEC;
  OutResult.FfsAddr = FfsAddr;
  OutResult.IatThunkAddr = TargetRIP;
  OutResult.IatSlotAddr = SlotAddr;
  return true;
}

// Appends every deduplicated page start covering `[Addr, Addr + Size)` into `Pages[0..Count)`.
// Returns false if `Pages` lacks capacity (callers must fail closed when tracking overflows).
inline bool AddArm64ECTrackedPageRange(uint64_t Addr, uint64_t Size, std::span<uint64_t> Pages, size_t& Count, uint64_t PageSize = 4096) {
  if (Size == 0 || PageSize == 0 || (PageSize & (PageSize - 1ULL)) != 0) {
    return false;
  }
  const uint64_t LastByte = Addr + (Size - 1ULL);
  if (LastByte < Addr) {
    return false;
  }
  const uint64_t PageMask = ~(PageSize - 1ULL);
  const uint64_t StartPage = Addr & PageMask;
  const uint64_t EndPage = LastByte & PageMask;
  for (uint64_t Page = StartPage;; Page += PageSize) {
    bool Seen = false;
    for (size_t i = 0; i < Count; ++i) {
      if (Pages[i] == Page) {
        Seen = true;
        break;
      }
    }
    if (!Seen) {
      if (Count >= Pages.size()) {
        return false;
      }
      Pages[Count++] = Page;
    }
    if (Page == EndPage) {
      break;
    }
  }
  return true;
}

// Collects every deduplicated page start owned by a (0..3)-hop fast-leaf entry (optional FFS,
// wrapper entry site, intermediate hop sites, RO IAT slots, optional `__icall_helper_arm64ec` /
// CHPE check slot / target FFS, and verified resolved target body).
inline bool CollectArm64ECFastLeafChainPages(
  uint64_t FFSAddr, uint64_t EntryAddr, uint64_t ResolvedAddr, uint32_t ResolvedBodyBytes, uint8_t HopCount,
  const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopTargetAddr, const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& IatSlotAddr,
  const std::array<uint8_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopSiteBytes, std::span<uint64_t> OutPages, size_t& OutCount,
  uint64_t PageSize = 4096, uint64_t TargetFfsAddr = 0, uint64_t IcallHelperAddr = 0, uint64_t IcallCheckSlotAddr = 0) {
  const uint32_t BodyLen = ResolvedBodyBytes ? ResolvedBodyBytes : 4U;
  if (FFSAddr != 0 && !AddArm64ECTrackedPageRange(FFSAddr, 14, OutPages, OutCount, PageSize)) {
    return false;
  }
  if (HopCount == 0) {
    if (EntryAddr != 0 && !AddArm64ECTrackedPageRange(EntryAddr, BodyLen, OutPages, OutCount, PageSize)) {
      return false;
    }
    return true;
  }

  const uint8_t ClampedHops = HopCount > ARM64EC_FAST_LEAF_MAX_HOPS ? static_cast<uint8_t>(ARM64EC_FAST_LEAF_MAX_HOPS) : HopCount;
  if (EntryAddr != 0 && !AddArm64ECTrackedPageRange(EntryAddr, HopSiteBytes[0] ? HopSiteBytes[0] : 4U, OutPages, OutCount, PageSize)) {
    return false;
  }
  for (uint8_t h = 0; h < ClampedHops; ++h) {
    if (IatSlotAddr[h] != 0 && !AddArm64ECTrackedPageRange(IatSlotAddr[h], sizeof(uint64_t), OutPages, OutCount, PageSize)) {
      return false;
    }
    if (h + 1 < ClampedHops && HopTargetAddr[h] != 0 &&
        !AddArm64ECTrackedPageRange(HopTargetAddr[h], HopSiteBytes[h + 1] ? HopSiteBytes[h + 1] : 4U, OutPages, OutCount, PageSize)) {
      return false;
    }
  }
  if (IcallHelperAddr != 0 && !AddArm64ECTrackedPageRange(IcallHelperAddr, 28, OutPages, OutCount, PageSize)) {
    return false;
  }
  if (IcallCheckSlotAddr != 0 && !AddArm64ECTrackedPageRange(IcallCheckSlotAddr, sizeof(uint64_t), OutPages, OutCount, PageSize)) {
    return false;
  }
  if (TargetFfsAddr != 0 && !AddArm64ECTrackedPageRange(TargetFfsAddr, 14, OutPages, OutCount, PageSize)) {
    return false;
  }
  if (ResolvedAddr != 0 && !AddArm64ECTrackedPageRange(ResolvedAddr, BodyLen, OutPages, OutCount, PageSize)) {
    return false;
  }
  return true;
}

// Collects every deduplicated page start required for cross-image ARM64EC entry-thunk validation:
// `[NativeECAddr - 4, NativeECAddr + 4)`, `[EntryThunk, EntryThunk + EntryThunkBytes)`, and
// optionally `[GotSlotAddr, GotSlotAddr + 8)` when `GotSlotAddr != 0`.
inline bool CollectArm64ECEntryThunkPages(uint64_t NativeECAddr, uint64_t EntryThunk, uint32_t EntryThunkBytes, uint64_t GotSlotAddr,
                                          std::span<uint64_t> OutPages, size_t& OutCount, uint64_t PageSize = 4096) {
  if (NativeECAddr < 4) {
    return false;
  }
  if (!AddArm64ECTrackedPageRange(NativeECAddr - 4, 8, OutPages, OutCount, PageSize)) {
    return false;
  }
  if (EntryThunk != 0 && !AddArm64ECTrackedPageRange(EntryThunk, EntryThunkBytes ? EntryThunkBytes : 4U, OutPages, OutCount, PageSize)) {
    return false;
  }
  if (GotSlotAddr != 0 && !AddArm64ECTrackedPageRange(GotSlotAddr, sizeof(uint64_t), OutPages, OutCount, PageSize)) {
    return false;
  }
  return true;
}

struct Arm64ECNoFPLeafResult {
  static constexpr size_t MAX_SUBTARGETS = 2;

  bool Verified {false};
  uint32_t VerifiedBytes {};
  uint8_t SubTargetCount {};
  std::array<uint64_t, MAX_SUBTARGETS> SubTargets {};
};

struct Arm64ECNoFPCRBodyResult {
  static constexpr size_t MAX_SUBTARGETS = 16;

  bool Verified {false};
  // True if any verified instruction accesses v6..v31 (requires q6..q15 save/restore via
  // `ExitFunctionECFusedNoFPCR_*`); false allows `ExitFunctionECFusedNoFP_*` (zero QSave).
  bool NeedsQSave {false};
  uint32_t VerifiedBytes {};
  uint8_t SubTargetCount {};
  std::array<uint64_t, MAX_SUBTARGETS> SubTargets {};
};

namespace Detail {

  // Allows general GPR writes permitted by the ARM64EC ABI inside a native function executed via
  // `ExitFunctionECFusedNoFP_*` (InSimulation == 0, guest SP with native `.seh_proc` frame).
  // Rejects TEB (`x18`), all ARM64EC-disallowed GPRs (`x13`, `x14`, `x23`, `x24`, `x28`), and
  // frame/link pointers (`x29`, `x30`) unless explicitly permitted on stack-frame instructions
  // (preventing GPR-only fiber/coroutine `mov sp, xN` or `ldr x30, [x0]; ret` control-flow escapes).
  constexpr bool IsAllowedNoFPLeafGPRWrite(uint32_t Reg, bool AllowSP, bool AllowZero, bool AllowFP = false, bool AllowLR = false) {
    if (Reg == 31U) {
      return AllowSP || AllowZero;
    }
    if (Reg == 29U) {
      return AllowFP;
    }
    if (Reg == 30U) {
      return AllowLR;
    }
    return Reg != 13U && Reg != 14U && Reg != 18U && Reg != 23U && Reg != 24U && Reg != 28U;
  }

  // Strict default-deny verifier for non-branch ARM64 instructions permitted inside a
  // zero-FPCR fused bridge (`ExitFunctionECFusedNoFPCR_*` or `ExitFunctionECFusedNoFP_*`).
  //
  // Guarantees hardware invariant 1 (NoFPCR):
  //   Zero instructions whose semantics depend on `FPCR.NEP` or `FPCR.AH` (or touch FP state
  //   / `FPCR` / `FPSR`): only pure GPR integer/memory ops, `DC ZVA`, GPR<->FPR `FMOV`,
  //   SIMD memory ops, and pure integer non-saturating AdvSIMD ops are accepted.
  //
  // Reports hardware invariant 2 (NoQSave) via `OutTouchesNonVolatileSIMD`:
  //   Set to true whenever any SIMD register operand is `>= 6` (`v6..v31`). When false across
  //   the entire verified call graph, `q6..q15` save/restore elision (`ExitFunctionECFusedNoFP_*`)
  //   is 100% exact; when true, `ExitFunctionECFusedNoFPCR_*` preserves `q6..q15` while still
  //   eliding `mrs`/`msr fpcr`.
  constexpr bool VerifyArm64ECNoFPCRNonBranchInsn(uint32_t Insn, bool& OutTouchesNonVolatileSIMD) {
    OutTouchesNonVolatileSIMD = false;
    // Safe hints, memory barriers, and DC ZVA (used by optimized memset).
    // Rejects MRS/MSR, traps (SVC/BRK/HLT/UDF), and wait hints (WFE/WFI).
    if (Insn == 0xD503201FU ||                    // NOP
        Insn == 0xD503203FU ||                    // YIELD
        Insn == 0xD503229FU ||                    // CSDB
        (Insn & 0xFFFFFF3FU) == 0xD503241FU ||    // BTI
        (Insn & 0xFFFFF0FFU) == 0xD503305FU ||    // CLREX
        (Insn & 0xFFFFF0FFU) == 0xD503309FU ||    // DSB
        (Insn & 0xFFFFF0FFU) == 0xD50330BFU ||    // DMB
        (Insn & 0xFFFFF0FFU) == 0xD50330DFU ||    // ISB
        (Insn & 0xFFFFFFE0U) == 0xD50B7420U) {    // DC ZVA, Xt
      return true;
    }

    // PC-rel addressing: ADR / ADRP.
    if ((Insn & 0x1F000000U) == 0x10000000U) {
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Add/Subtract (immediate): Rn==31 is SP; Rd==31 is SP (S==0) or XZR (S==1).
    // Permit SP adjustments only from SP/FP (`sub/add sp, sp, #imm`, `mov sp, x29`) and FP setup
    // only from SP (`mov x29, sp`, `add x29, sp, #imm`) to block fiber/coroutine stack switches.
    if ((Insn & 0x1F800000U) == 0x11000000U) {
      const bool SetsFlags = ((Insn >> 29U) & 1U) != 0;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const bool AllowSP = !SetsFlags && (Rn == 31U || Rn == 29U);
      const bool AllowFP = !SetsFlags && Rn == 31U;
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, AllowSP, SetsFlags, AllowFP, false);
    }

    // Logical (immediate): Rn==31 is XZR; Rd==31 is SP unless opc==3 (ANDS -> XZR).
    // Reject SP writes (cannot derive from SP since Rn==31 is XZR in Logical immediate).
    if ((Insn & 0x1F800000U) == 0x12000000U) {
      const uint32_t Opc = (Insn >> 29U) & 3U;
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, Opc == 3U);
    }

    // Move wide (immediate): MOVN/MOVZ/MOVK (opc != 1).
    if ((Insn & 0x1F800000U) == 0x12800000U) {
      const uint32_t Opc = (Insn >> 29U) & 3U;
      return Opc != 1U && IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Bitfield: SBFM / BFM / UBFM (opc != 3).
    if ((Insn & 0x1F800000U) == 0x13000000U) {
      const uint32_t Opc = (Insn >> 29U) & 3U;
      return Opc != 3U && IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Extract: EXTR (op21 == 0, o0 == 0).
    if ((Insn & 0x7FA00000U) == 0x13800000U) {
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Logical (shifted register): AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS.
    if ((Insn & 0x1F000000U) == 0x0A000000U) {
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Add/Subtract (shifted register).
    if ((Insn & 0x1F200000U) == 0x0B000000U) {
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Add/Subtract (extended register): Rn==31 is SP; Rd==31 is SP (S==0) or XZR (S==1).
    if ((Insn & 0x1F200000U) == 0x0B200000U) {
      const bool SetsFlags = ((Insn >> 29U) & 1U) != 0;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, !SetsFlags && Rn == 31U, SetsFlags);
    }

    // Add/Subtract with carry: ADC/ADCS/SBC/SBCS.
    if ((Insn & 0x1FE0FC00U) == 0x1A000000U) {
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Conditional compare (register / immediate): writes NZCV only.
    if ((Insn & 0x1FE00C10U) == 0x1A400000U || (Insn & 0x1FE00C10U) == 0x1A400800U) {
      return true;
    }

    // Conditional select: CSEL/CSINC/CSINV/CSNEG.
    if ((Insn & 0x1FE00800U) == 0x1A800000U) {
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Data-processing (2-source): UDIV/SDIV/LSLV/LSRV/ASRV/RORV/CRC32 (exclude PACGA opcode==0x0C).
    if ((Insn & 0x5FE00000U) == 0x1AC00000U) {
      const uint32_t Opcode = (Insn >> 10U) & 0x3FU;
      return Opcode != 0x0CU && IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Data-processing (1-source): RBIT/REV16/REV32/REV/CLZ/CLS (exclude PAC opcode2 != 0).
    if ((Insn & 0x5FE00000U) == 0x5AC00000U) {
      const uint32_t Opcode2 = (Insn >> 16U) & 0x1FU;
      const uint32_t Opcode = (Insn >> 10U) & 0x3FU;
      return Opcode2 == 0U && Opcode <= 5U && IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // Data-processing (3-source): MADD/MSUB/SMADDL/SMSUBL/SMULH/UMADDL/UMSUBL/UMULH (op54 == 00).
    if ((Insn & 0x7F000000U) == 0x1B000000U) {
      return IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // GPR Load/Store register (unsigned immediate), V==0 (SP base permitted; FP/LR restore from SP/FP).
    if ((Insn & 0x3F000000U) == 0x39000000U) {
      const uint32_t Size = (Insn >> 30U) & 3U;
      const uint32_t Opc = (Insn >> 22U) & 3U;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const bool IsStoreOrPrfm = (Opc == 0U) || (Size == 3U && Opc == 2U);
      const bool AllowFrameRestore = (Size == 3U && Opc == 1U);
      return IsStoreOrPrfm ||
             IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true, AllowFrameRestore && Rn == 31U,
                                       AllowFrameRestore && (Rn == 31U || Rn == 29U));
    }

    // GPR Load/Store register (unscaled / pre / post / reg-offset / LSE atomic), V==0.
    if ((Insn & 0x3F000000U) == 0x38000000U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Opc = (Insn >> 22U) & 3U;
      const uint32_t Sub = (Insn >> 10U) & 3U;
      if (((Insn >> 21U) & 1U) != 0) {
        if (Sub == 2U) {
          const uint32_t Size = (Insn >> 30U) & 3U;
          const bool IsStoreOrPrfm = (Opc == 0U) || (Size == 3U && Opc == 2U);
          return IsStoreOrPrfm || IsAllowedNoFPLeafGPRWrite(Rt, false, true);
        }
        if (Sub == 0U) {
          if ((Insn & 0x3FFFFC00U) == 0x38BFC000U) {
            return IsAllowedNoFPLeafGPRWrite(Rt, false, true); // LDAPR
          }
          const uint32_t AtomicOpc = (Insn >> 12U) & 0xFU;
          if (AtomicOpc <= 8U) {
            return IsAllowedNoFPLeafGPRWrite(Rt, false, true); // LSE atomic (LDADD..LDUMIN, SWP)
          }
          return false;
        }
        return false;
      }
      if (Sub == 2U) {
        return false; // unprivileged LDTR/STTR
      }
      if ((Sub == 1U || Sub == 3U) && !IsAllowedNoFPLeafGPRWrite(Rn, true, false)) {
        return false;
      }
      const uint32_t Size = (Insn >> 30U) & 3U;
      const bool IsStoreOrPrfm = (Opc == 0U) || (Size == 3U && Opc == 2U);
      const bool AllowFrameRestore = (Size == 3U && Opc == 1U);
      return IsStoreOrPrfm ||
             IsAllowedNoFPLeafGPRWrite(Rt, false, true, AllowFrameRestore && Rn == 31U, AllowFrameRestore && (Rn == 31U || Rn == 29U));
    }

    // GPR Load/Store exclusive / load-acquire / store-release / LSE CAS, V==0.
    if ((Insn & 0x3F000000U) == 0x08000000U) {
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rs = (Insn >> 16U) & 0x1FU;
      if ((Insn & 0x3FA07C00U) == 0x08A07C00U) {
        return IsAllowedNoFPLeafGPRWrite(Rs, false, true); // LSE CAS*
      }
      const bool O2 = ((Insn >> 23U) & 1U) != 0;
      const bool L = ((Insn >> 22U) & 1U) != 0;
      const bool O1 = ((Insn >> 21U) & 1U) != 0;
      const bool O0 = ((Insn >> 15U) & 1U) != 0;
      if (O1) {
        return false;
      }
      if (!O2) {
        return L ? IsAllowedNoFPLeafGPRWrite(Rt, false, true) : IsAllowedNoFPLeafGPRWrite(Rs, false, true);
      }
      if (O0) {
        return !L || IsAllowedNoFPLeafGPRWrite(Rt, false, true); // LDAR / STLR
      }
      return false;
    }

    // GPR Load/Store pair (LDP/STP/LDNP/STNP), V==0 (SP base and pre/post-index permitted;
    // 64-bit FP/LR epilogue restores allowed only from SP/FP).
    if ((Insn & 0x3E000000U) == 0x28000000U) {
      const uint32_t Opc = (Insn >> 30U) & 3U;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Mode = (Insn >> 23U) & 3U;
      if ((Mode == 1U || Mode == 3U) && !IsAllowedNoFPLeafGPRWrite(Rn, true, false)) {
        return false;
      }
      const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
      if (IsLoad) {
        const uint32_t Rt = Insn & 0x1FU;
        const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
        const bool AllowFrameRestore = (Opc == 2U);
        const bool AllowFP = AllowFrameRestore && Rn == 31U;
        const bool AllowLR = AllowFrameRestore && (Rn == 31U || Rn == 29U);
        return IsAllowedNoFPLeafGPRWrite(Rt, false, true, AllowFP, AllowLR) &&
               IsAllowedNoFPLeafGPRWrite(Rt2, false, true, AllowFP, AllowLR);
      }
      return true;
    }

    // GPR Load register (literal), V==0.
    if ((Insn & 0x3F000000U) == 0x18000000U) {
      const uint32_t Opc = (Insn >> 30U) & 3U;
      return Opc == 3U || IsAllowedNoFPLeafGPRWrite(Insn & 0x1FU, false, true);
    }

    // SIMD Load/Store register (unsigned immediate), V==1.
    if ((Insn & 0x3F000000U) == 0x3D000000U) {
      const uint32_t Size = (Insn >> 30U) & 3U;
      const uint32_t Opc = (Insn >> 22U) & 3U;
      const uint32_t Rt = Insn & 0x1FU;
      const bool ValidWidth = (Opc <= 1U) || (Size == 0U && (Opc == 2U || Opc == 3U));
      if (!ValidWidth) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rt > 5U;
      return true;
    }

    // SIMD Load/Store register (unscaled / pre / post / reg-offset), V==1.
    if ((Insn & 0x3F000000U) == 0x3C000000U) {
      const uint32_t Size = (Insn >> 30U) & 3U;
      const uint32_t Opc = (Insn >> 22U) & 3U;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Sub = (Insn >> 10U) & 3U;
      const bool ValidWidth = (Opc <= 1U) || (Size == 0U && (Opc == 2U || Opc == 3U));
      if (!ValidWidth) {
        return false;
      }
      if (((Insn >> 21U) & 1U) != 0) {
        if (Sub != 2U) {
          return false;
        }
        OutTouchesNonVolatileSIMD = Rt > 5U;
        return true; // register offset
      }
      if (Sub == 2U) {
        return false;
      }
      if ((Sub == 1U || Sub == 3U) && !IsAllowedNoFPLeafGPRWrite(Rn, true, false)) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rt > 5U;
      return true;
    }

    // SIMD Load/Store pair (LDP/STP/LDNP/STNP S/D/Q), V==1.
    if ((Insn & 0x3E000000U) == 0x2C000000U) {
      const uint32_t Opc = (Insn >> 30U) & 3U;
      const uint32_t Mode = (Insn >> 23U) & 3U;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
      if (Opc == 3U) {
        return false;
      }
      if ((Mode == 1U || Mode == 3U) && !IsAllowedNoFPLeafGPRWrite(Rn, true, false)) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rt > 5U || Rt2 > 5U;
      return true;
    }

    // SIMD Load register (literal S/D/Q), V==1.
    if ((Insn & 0x3F000000U) == 0x1C000000U) {
      const uint32_t Opc = (Insn >> 30U) & 3U;
      const uint32_t Rt = Insn & 0x1FU;
      if (Opc == 3U) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rt > 5U;
      return true;
    }

    // AdvSIMD load/store multiple structures (LD1..4 / ST1..4).
    if ((Insn & 0xBFBF0000U) == 0x0C000000U || (Insn & 0xBFA00000U) == 0x0C800000U) {
      const uint32_t Opc = (Insn >> 12U) & 0xFU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      uint32_t NumRegs = 0;
      switch (Opc) {
      case 0x7U: NumRegs = 1U; break;
      case 0xAU:
      case 0x8U: NumRegs = 2U; break;
      case 0x6U:
      case 0x4U: NumRegs = 3U; break;
      case 0x2U:
      case 0x0U: NumRegs = 4U; break;
      default: return false;
      }
      if (((Insn >> 23U) & 1U) != 0 && !IsAllowedNoFPLeafGPRWrite(Rn, true, false)) {
        return false;
      }
      OutTouchesNonVolatileSIMD = (Rt + NumRegs) > 6U;
      return true;
    }

    // AdvSIMD load single structure and replicate (LD1R, S==0).
    if ((Insn & 0xBFFFF000U) == 0x0D40C000U || (Insn & 0xBFE0F000U) == 0x0DC0C000U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      if (((Insn >> 23U) & 1U) != 0 && !IsAllowedNoFPLeafGPRWrite(Rn, true, false)) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rt > 5U;
      return true;
    }

    // FMOV (general-purpose <-> SIMD register ONLY; never FP-reg or FP-imm FMOV).
    {
      const uint32_t Top = Insn & 0xFFFFFC00U;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (Top == 0x1E260000U || Top == 0x9E660000U || Top == 0x9EAE0000U) {
        if (!IsAllowedNoFPLeafGPRWrite(Rd, false, true)) {
          return false;
        }
        OutTouchesNonVolatileSIMD = Rn > 5U;
        return true;
      }
      if (Top == 0x1E270000U || Top == 0x9E670000U || Top == 0x9EAF0000U) {
        OutTouchesNonVolatileSIMD = Rd > 5U;
        return true;
      }
    }

    // AdvSIMD modified immediate (MOVI/MVNI/ORR-imm/BIC-imm; reject cmode == 0xF FMOV).
    if ((Insn & 0x9FF80C00U) == 0x0F000400U) {
      const uint32_t Cmode = (Insn >> 12U) & 0xFU;
      const uint32_t Rd = Insn & 0x1FU;
      if (Cmode == 0xFU) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rd > 5U;
      return true;
    }

    // AdvSIMD vector shift by immediate (pure integer non-saturating only; rejects SCVTF/UCVTF/FCVTZ*).
    if ((Insn & 0x9F800400U) == 0x0F000400U && (((Insn >> 19U) & 0xFU) != 0U)) {
      const uint32_t U = (Insn >> 29U) & 1U;
      const uint32_t Opcode = (Insn >> 11U) & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      const bool ValidOp = Opcode == 0x00U || Opcode == 0x02U || Opcode == 0x04U || Opcode == 0x06U || (Opcode == 0x08U && U == 1U) ||
                           Opcode == 0x0AU || (Opcode == 0x10U && U == 0U) || Opcode == 0x14U;
      if (!ValidOp) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rn > 5U || Rd > 5U;
      return true;
    }

    // AdvSIMD copy (DUP/INS/SMOV/UMOV).
    if ((Insn & 0xBFE0FC00U) == 0x0E000400U || (Insn & 0xFFE0FC00U) == 0x5E000400U || (Insn & 0xFFE08400U) == 0x6E000400U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      OutTouchesNonVolatileSIMD = Rn > 5U || Rd > 5U;
      return true; // DUP (element/scalar), INS (element)
    }
    if ((Insn & 0xBFE0FC00U) == 0x0E000C00U || (Insn & 0xFFE0FC00U) == 0x4E001C00U) {
      OutTouchesNonVolatileSIMD = (Insn & 0x1FU) > 5U;
      return true; // DUP (general), INS (general): Rn is GPR
    }
    if ((Insn & 0xBFE0FC00U) == 0x0E002C00U || (Insn & 0xBFE0FC00U) == 0x0E003C00U) {
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (!IsAllowedNoFPLeafGPRWrite(Rd, false, true)) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rn > 5U;
      return true; // SMOV / UMOV
    }

    // AdvSIMD three-same (pure integer non-saturating only; rejects all FADD/FMUL/FMULX/FCM*/FMAX*/FMIN*).
    if ((Insn & 0x9F200400U) == 0x0E200400U) {
      const uint32_t U = (Insn >> 29U) & 1U;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      const uint32_t Opcode = (Insn >> 11U) & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      bool ValidOp = false;
      switch (Opcode) {
      case 0x03U: // AND/BIC/ORR/ORN/EOR/BSL/BIT/BIF
      case 0x06U: // CMGT/CMHI
      case 0x07U: // CMGE/CMHS
      case 0x08U: // SSHL/USHL
      case 0x0CU: // SMAX/UMAX
      case 0x0DU: // SMIN/UMIN
      case 0x10U: // ADD/SUB
      case 0x11U: // CMTST/CMEQ
      case 0x12U: // MLA/MLS
      case 0x13U: // MUL/PMUL
      case 0x14U: // SMAXP/UMAXP
      case 0x15U: // SMINP/UMINP
        ValidOp = true;
        break;
      case 0x17U: // ADDP (U==0 only)
        ValidOp = (U == 0U);
        break;
      default: break;
      }
      if (!ValidOp) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rd > 5U || Rn > 5U || Rm > 5U;
      return true;
    }

    // AdvSIMD across-lanes (pure integer SADDLV/UADDLV/SMAXV/UMAXV/SMINV/UMINV/ADDV; rejects FMAXV/FMINV).
    if ((Insn & 0x9F3E0C00U) == 0x0E300800U) {
      const uint32_t U = (Insn >> 29U) & 1U;
      const uint32_t Opcode = (Insn >> 12U) & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (!(Opcode == 0x03U || Opcode == 0x0AU || Opcode == 0x1AU || (Opcode == 0x1BU && U == 0U))) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rd > 5U || Rn > 5U;
      return true;
    }

    // AdvSIMD two-reg misc (pure integer REV64/REV32/REV16/SADDLP/UADDLP/CLS/CLZ/CNT/NOT/SADALP/UADALP/CM* #0/ABS/NEG/XTN;
    // rejects all FP two-reg ops 0x0C..0x1F).
    if ((Insn & 0x9F3E0C00U) == 0x0E200800U) {
      const uint32_t U = (Insn >> 29U) & 1U;
      const uint32_t Opcode = (Insn >> 12U) & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      bool ValidOp = false;
      switch (Opcode) {
      case 0x00U: // REV64 / REV32
      case 0x02U: // SADDLP / UADDLP
      case 0x04U: // CLS / CLZ
      case 0x05U: // CNT / NOT (MVN)
      case 0x06U: // SADALP / UADALP
      case 0x08U: // CMGT #0 / CMGE #0
      case 0x09U: // CMEQ #0 / CMLE #0
      case 0x0BU: // ABS / NEG
        ValidOp = true;
        break;
      case 0x01U: // REV16 (U==0)
      case 0x0AU: // CMLT #0 (U==0)
      case 0x12U: // XTN (U==0)
        ValidOp = (U == 0U);
        break;
      default: break;
      }
      if (!ValidOp) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rd > 5U || Rn > 5U;
      return true;
    }

    // AdvSIMD permute (UZP1/UZP2/TRN1/TRN2/ZIP1/ZIP2).
    if ((Insn & 0xBF208C00U) == 0x0E000800U) {
      const uint32_t Opcode = (Insn >> 12U) & 0x7U;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      if (!(Opcode == 1U || Opcode == 2U || Opcode == 3U || Opcode == 5U || Opcode == 6U || Opcode == 7U)) {
        return false;
      }
      OutTouchesNonVolatileSIMD = Rd > 5U || Rn > 5U || Rm > 5U;
      return true;
    }

    // AdvSIMD EXT.
    if ((Insn & 0xBFE08400U) == 0x2E000000U) {
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      OutTouchesNonVolatileSIMD = Rd > 5U || Rn > 5U || Rm > 5U;
      return true;
    }

    // AdvSIMD TBL / TBX.
    if ((Insn & 0xBFE08C00U) == 0x0E000000U) {
      const uint32_t Len = ((Insn >> 13U) & 3U) + 1U;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rd = Insn & 0x1FU;
      OutTouchesNonVolatileSIMD = Rd > 5U || Rm > 5U || (Rn + Len) > 6U;
      return true;
    }

    return false;
  }

  constexpr bool VerifyArm64ECNoFPLeafNonBranchInsn(uint32_t Insn) {
    bool TouchesNonVolatileSIMD = false;
    return VerifyArm64ECNoFPCRNonBranchInsn(Insn, TouchesNonVolatileSIMD) && !TouchesNonVolatileSIMD;
  }

} // namespace Detail

// Bounded runtime ARM64 verifier for zero-FPCR fused native bridges (`ExitFunctionECFusedNoFP_*`
// and `ExitFunctionECFusedNoFPCR_*`).
//
// Accepts up to `MaxInsns` (clamped to 1024 = 4096 bytes) of pure integer + non-saturating
// integer AdvSIMD ARM64 code including loops, stack frames, multi-writes, `DC ZVA`, and
// (when `AllowSubTargets` is true) up to 16 deduplicated direct `bl rel26` / out-of-range
// tail `b rel26` sub-targets for bounded same-image BFS verification by the caller.
// Sets `Result.NeedsQSave = true` if any instruction accesses `v6..v31`; when false across
// the entire verified call graph, the caller may use `ExitFunctionECFusedNoFP_*` (zero QSave),
// otherwise `ExitFunctionECFusedNoFPCR_*` (preserves `q6..q15`, skips `msr fpcr`).
// Rejects all FP / FPCR-dependent instructions, all `MRS`/`MSR`/traps/SVE, all indirect
// branches (`br`/`blr`/`ret xN`), and any write to `x18` or ARM64EC-disallowed GPRs.
inline Arm64ECNoFPCRBodyResult VerifyArm64ECNoFPCRBody(const uint32_t* Insns, size_t MaxInsns, uint64_t BodyPc = 0,
                                                       bool AllowSubTargets = true) {
  Arm64ECNoFPCRBodyResult Fail {};
  if (!Insns || MaxInsns == 0 || (BodyPc & 3ULL) != 0) {
    return Fail;
  }
  constexpr size_t MaxAllowedInsns = 1024;
  constexpr uint64_t MaxUserAddr = 1ULL << 47;
  const size_t Limit = MaxInsns > MaxAllowedInsns ? MaxAllowedInsns : MaxInsns;

  Arm64ECNoFPCRBodyResult Result {};
  size_t MaxReachableIdx = 0;
  bool SawExit = false;

  auto RecordSubTarget = [&](size_t Idx, int64_t OffsetInsns) -> bool {
    if (!AllowSubTargets || BodyPc == 0) {
      return false;
    }
    const int64_t ByteDelta = (static_cast<int64_t>(Idx) + OffsetInsns) * 4;
    if (ByteDelta < 0 && static_cast<uint64_t>(-ByteDelta) > BodyPc) {
      return false;
    }
    const uint64_t TargetAddr = static_cast<uint64_t>(static_cast<int64_t>(BodyPc) + ByteDelta);
    if (TargetAddr == 0 || (TargetAddr & 3ULL) != 0 || TargetAddr >= MaxUserAddr) {
      return false;
    }
    if (TargetAddr == BodyPc) {
      return true; // Direct self-recursion: already being verified.
    }
    for (uint8_t i = 0; i < Result.SubTargetCount; ++i) {
      if (Result.SubTargets[i] == TargetAddr) {
        return true;
      }
    }
    if (Result.SubTargetCount >= Arm64ECNoFPCRBodyResult::MAX_SUBTARGETS) {
      return false;
    }
    Result.SubTargets[Result.SubTargetCount++] = TargetAddr;
    return true;
  };

  for (size_t Idx = 0; Idx < Limit; ++Idx) {
    const uint32_t Insn = Insns[Idx];

    // RET (x30 only).
    if (Insn == 0xD65F03C0U) {
      SawExit = true;
      if (Idx >= MaxReachableIdx) {
        Result.Verified = true;
        Result.VerifiedBytes = static_cast<uint32_t>((Idx + 1U) * sizeof(uint32_t));
        return Result;
      }
      continue;
    }

    // Unconditional branch: B rel26 (internal loop/block branch or out-of-range tail call).
    if ((Insn & 0xFC000000U) == 0x14000000U) {
      const int64_t OffsetInsns = Detail::SignExtendEntryBits(Insn & 0x03FFFFFFU, 26);
      const int64_t TargetIdx = static_cast<int64_t>(Idx) + OffsetInsns;
      if (TargetIdx >= 0 && TargetIdx < static_cast<int64_t>(Limit)) {
        if (static_cast<size_t>(TargetIdx) > MaxReachableIdx) {
          MaxReachableIdx = static_cast<size_t>(TargetIdx);
        }
        if (Idx >= MaxReachableIdx) {
          if (!SawExit) {
            return Fail; // Reject closed loop with zero exits.
          }
          Result.Verified = true;
          Result.VerifiedBytes = static_cast<uint32_t>((Idx + 1U) * sizeof(uint32_t));
          return Result;
        }
        continue;
      }
      if (!RecordSubTarget(Idx, OffsetInsns)) {
        return Fail;
      }
      SawExit = true;
      if (Idx >= MaxReachableIdx) {
        Result.Verified = true;
        Result.VerifiedBytes = static_cast<uint32_t>((Idx + 1U) * sizeof(uint32_t));
        return Result;
      }
      continue;
    }

    // Direct call: BL rel26 (same-image verified sub-target only; never counts as exit).
    if ((Insn & 0xFC000000U) == 0x94000000U) {
      const int64_t OffsetInsns = Detail::SignExtendEntryBits(Insn & 0x03FFFFFFU, 26);
      if (!RecordSubTarget(Idx, OffsetInsns)) {
        return Fail;
      }
      continue;
    }

    // Conditional branches: B.cond / CBZ / CBNZ (19-bit) / TBZ / TBNZ (14-bit).
    if ((Insn & 0xFF000010U) == 0x54000000U || (Insn & 0x7E000000U) == 0x34000000U) {
      const int64_t TargetIdx = static_cast<int64_t>(Idx) + Detail::SignExtendEntryBits((Insn >> 5U) & 0x7FFFFU, 19);
      if (TargetIdx < 0 || TargetIdx >= static_cast<int64_t>(Limit)) {
        return Fail;
      }
      if (static_cast<size_t>(TargetIdx) > MaxReachableIdx) {
        MaxReachableIdx = static_cast<size_t>(TargetIdx);
      }
      continue;
    }
    if ((Insn & 0x7E000000U) == 0x36000000U) {
      const int64_t TargetIdx = static_cast<int64_t>(Idx) + Detail::SignExtendEntryBits((Insn >> 5U) & 0x3FFFU, 14);
      if (TargetIdx < 0 || TargetIdx >= static_cast<int64_t>(Limit)) {
        return Fail;
      }
      if (static_cast<size_t>(TargetIdx) > MaxReachableIdx) {
        MaxReachableIdx = static_cast<size_t>(TargetIdx);
      }
      continue;
    }

    bool TouchesNonVolatileSIMD = false;
    if (!Detail::VerifyArm64ECNoFPCRNonBranchInsn(Insn, TouchesNonVolatileSIMD)) {
      return Fail;
    }
    Result.NeedsQSave |= TouchesNonVolatileSIMD;
  }

  return Fail;
}

// Bounded runtime ARM64 verifier for zero-FPCR, zero-QSave fused native leaf bridges
// (`ExitFunctionECFusedNoFP_*`).
//
// Accepts up to `MaxInsns` (clamped to 256 = 1024 bytes) of pure integer + volatile AdvSIMD
// (`v0..v5` only) ARM64 code including loops, stack frames, multi-writes, `DC ZVA`, and
// (when `AllowSubTargets` is true) up to 2 direct `bl rel26` / out-of-range tail `b rel26`
// sub-targets that the caller must independently verify with `AllowSubTargets = false`.
// Rejects all FP instructions, all `v6..v31` accesses, all `MRS`/`MSR`/traps/SVE, all indirect
// branches (`br`/`blr`/`ret xN`), and any write to `x18` or ARM64EC-disallowed GPRs.
inline Arm64ECNoFPLeafResult VerifyArm64ECNoFPLeaf(const uint32_t* Insns, size_t MaxInsns, uint64_t BodyPc = 0, bool AllowSubTargets = true) {
  Arm64ECNoFPLeafResult Fail {};
  if (!Insns || MaxInsns == 0 || (BodyPc & 3ULL) != 0) {
    return Fail;
  }
  constexpr size_t MaxAllowedInsns = 256;
  constexpr uint64_t MaxUserAddr = 1ULL << 47;
  const size_t Limit = MaxInsns > MaxAllowedInsns ? MaxAllowedInsns : MaxInsns;

  Arm64ECNoFPLeafResult Result {};
  size_t MaxReachableIdx = 0;
  bool SawExit = false;

  auto RecordSubTarget = [&](size_t Idx, int64_t OffsetInsns) -> bool {
    if (!AllowSubTargets || BodyPc == 0) {
      return false;
    }
    const int64_t ByteDelta = (static_cast<int64_t>(Idx) + OffsetInsns) * 4;
    if (ByteDelta < 0 && static_cast<uint64_t>(-ByteDelta) > BodyPc) {
      return false;
    }
    const uint64_t TargetAddr = static_cast<uint64_t>(static_cast<int64_t>(BodyPc) + ByteDelta);
    if (TargetAddr == 0 || TargetAddr == BodyPc || (TargetAddr & 3ULL) != 0 || TargetAddr >= MaxUserAddr) {
      return false;
    }
    for (uint8_t i = 0; i < Result.SubTargetCount; ++i) {
      if (Result.SubTargets[i] == TargetAddr) {
        return true;
      }
    }
    if (Result.SubTargetCount >= Arm64ECNoFPLeafResult::MAX_SUBTARGETS) {
      return false;
    }
    Result.SubTargets[Result.SubTargetCount++] = TargetAddr;
    return true;
  };

  for (size_t Idx = 0; Idx < Limit; ++Idx) {
    const uint32_t Insn = Insns[Idx];

    // RET (x30 only).
    if (Insn == 0xD65F03C0U) {
      SawExit = true;
      if (Idx >= MaxReachableIdx) {
        Result.Verified = true;
        Result.VerifiedBytes = static_cast<uint32_t>((Idx + 1U) * sizeof(uint32_t));
        return Result;
      }
      continue;
    }

    // Unconditional branch: B rel26 (internal loop/block branch or out-of-range tail call).
    if ((Insn & 0xFC000000U) == 0x14000000U) {
      const int64_t OffsetInsns = Detail::SignExtendEntryBits(Insn & 0x03FFFFFFU, 26);
      const int64_t TargetIdx = static_cast<int64_t>(Idx) + OffsetInsns;
      if (TargetIdx >= 0 && TargetIdx < static_cast<int64_t>(Limit)) {
        if (static_cast<size_t>(TargetIdx) > MaxReachableIdx) {
          MaxReachableIdx = static_cast<size_t>(TargetIdx);
        }
        if (Idx >= MaxReachableIdx) {
          if (!SawExit) {
            return Fail; // Reject closed loop with zero exits.
          }
          Result.Verified = true;
          Result.VerifiedBytes = static_cast<uint32_t>((Idx + 1U) * sizeof(uint32_t));
          return Result;
        }
        continue;
      }
      if (!RecordSubTarget(Idx, OffsetInsns)) {
        return Fail;
      }
      SawExit = true;
      if (Idx >= MaxReachableIdx) {
        Result.Verified = true;
        Result.VerifiedBytes = static_cast<uint32_t>((Idx + 1U) * sizeof(uint32_t));
        return Result;
      }
      continue;
    }

    // Direct call: BL rel26 (depth-1 verified sub-target only; never counts as exit).
    if ((Insn & 0xFC000000U) == 0x94000000U) {
      const int64_t OffsetInsns = Detail::SignExtendEntryBits(Insn & 0x03FFFFFFU, 26);
      if (!RecordSubTarget(Idx, OffsetInsns)) {
        return Fail;
      }
      continue;
    }

    // Conditional branches: B.cond / CBZ / CBNZ (19-bit) / TBZ / TBNZ (14-bit).
    if ((Insn & 0xFF000010U) == 0x54000000U || (Insn & 0x7E000000U) == 0x34000000U) {
      const int64_t TargetIdx = static_cast<int64_t>(Idx) + Detail::SignExtendEntryBits((Insn >> 5U) & 0x7FFFFU, 19);
      if (TargetIdx < 0 || TargetIdx >= static_cast<int64_t>(Limit)) {
        return Fail;
      }
      if (static_cast<size_t>(TargetIdx) > MaxReachableIdx) {
        MaxReachableIdx = static_cast<size_t>(TargetIdx);
      }
      continue;
    }
    if ((Insn & 0x7E000000U) == 0x36000000U) {
      const int64_t TargetIdx = static_cast<int64_t>(Idx) + Detail::SignExtendEntryBits((Insn >> 5U) & 0x3FFFU, 14);
      if (TargetIdx < 0 || TargetIdx >= static_cast<int64_t>(Limit)) {
        return Fail;
      }
      if (static_cast<size_t>(TargetIdx) > MaxReachableIdx) {
        MaxReachableIdx = static_cast<size_t>(TargetIdx);
      }
      continue;
    }

    if (!Detail::VerifyArm64ECNoFPLeafNonBranchInsn(Insn)) {
      return Fail;
    }
  }

  return Fail;
}

// Collects every deduplicated page start owned by a verified NoFP fused leaf chain:
// wrapper/hop sites, RO IAT slots, resolved body, and all verified depth-1 sub-target bodies.
inline bool CollectArm64ECNoFPLeafPages(const Arm64ECFastLeafHopChain& Chain, uint32_t ResolvedBodyBytes, uint8_t SubTargetCount,
                                        const std::array<uint64_t, Arm64ECNoFPLeafResult::MAX_SUBTARGETS>& SubTargets,
                                        const std::array<uint32_t, Arm64ECNoFPLeafResult::MAX_SUBTARGETS>& SubTargetBytes,
                                        std::span<uint64_t> OutPages, size_t& OutCount, uint64_t PageSize = 4096) {
  if (!CollectArm64ECFastLeafChainPages(0, Chain.EntryAddr, Chain.ResolvedAddr, ResolvedBodyBytes, Chain.HopCount, Chain.HopTargetAddr,
                                        Chain.IatSlotAddr, Chain.HopSiteBytes, OutPages, OutCount, PageSize)) {
    return false;
  }
  const uint8_t ClampedSubs =
    SubTargetCount > Arm64ECNoFPLeafResult::MAX_SUBTARGETS ? static_cast<uint8_t>(Arm64ECNoFPLeafResult::MAX_SUBTARGETS) : SubTargetCount;
  for (uint8_t i = 0; i < ClampedSubs; ++i) {
    if (SubTargets[i] != 0 && !AddArm64ECTrackedPageRange(SubTargets[i], SubTargetBytes[i] ? SubTargetBytes[i] : 4U, OutPages, OutCount, PageSize)) {
      return false;
    }
  }
  return true;
}

} // namespace FEXCore
