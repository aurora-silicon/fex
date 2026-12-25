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
// `Void4`/`Int4` take 0..4 integer args in x0..x3 (0 stack args).
// `Void5..8`/`Int5..8` additionally load 1..4 64-bit integer stack args from [x4 + 0x20..0x38]
// into x4..x7. `Int*` copies `x0` -> `x8` (RAX) on return; `Void*` does not.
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
  Count,
};

constexpr size_t ARM64EC_FUSED_ENTRY_COUNT = static_cast<size_t>(Arm64ECStandardEntryThunkKind::Count) - 1;
static_assert(ARM64EC_FUSED_ENTRY_COUNT == 10);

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

// Verifies that `Insns[0..MaxInsns)` at `ThunkAddr` is a standard integer/void ARM64EC
// `$ientry_thunk` (0..4 register args + 0..4 64-bit stack args, exact 176-byte q6..q15/fp/lr
// frame, `blr x9`, `adrp+ldr` of `__os_arm64x_dispatch_ret`, optional `mov x8, x0`,
// exact epilogue, and `br xDst`).
//
// Rejects float/double/XMM/HVA/sret/vararg/9+-arg/custom thunks. Callers MUST still verify
// that `*(uint64_t*)Result.GotSlotAddress == &RetToEntryThunk` in either a read-only image page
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
  for (size_t i = 0; i < 7; ++i) {
    if (Insns[i] != Prologue[i]) {
      return Fail;
    }
  }

  // Symbolically track x4..x8 before `blr x9` to accept both LLVM (`ldp x8, x5, [x4, #0x20];
  // ...; mov x4, x8`) and direct (`ldr`/`ldp` into x4..x7) stack-arg marshaling sequences.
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
  constexpr uint32_t BlrX9 = 0xD63F0120U;
  constexpr size_t MaxArgLoadInsns = 6;
  size_t ArgInsns = 0;
  while (Idx < MaxInsns && Insns[Idx] != BlrX9) {
    if (ArgInsns >= MaxArgLoadInsns) {
      return Fail;
    }
    const uint32_t Insn = Insns[Idx];
    if ((Insn & 0xFFC00000U) == 0xF9400000U) {
      // ldr xRt, [xRn, #imm12*8]
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const int64_t ByteOff = static_cast<int64_t>((Insn >> 10U) & 0xFFFU) * 8;
      ArgVal Slot {};
      if (Regs[Rn] != ArgVal::InitialX4 || !Detail::IsFusedArgLoadReg(Rt) || !OffsetToSlot(ByteOff, Slot)) {
        return Fail;
      }
      Regs[Rt] = Slot;
    } else if ((Insn & 0xFFC00000U) == 0xA9400000U) {
      // ldp xRt, xRt2, [xRn, #simm7*8] (signed offset, no writeback)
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
    } else if ((Insn & 0xFFE0FFE0U) == 0xAA0003E0U) {
      // mov xRd, xRm (orr xRd, xzr, xRm)
      const uint32_t Rd = Insn & 0x1FU;
      const uint32_t Rm = (Insn >> 16U) & 0x1FU;
      if (!Detail::IsFusedArgLoadReg(Rd) || !Detail::IsFusedArgLoadReg(Rm) || Regs[Rm] == ArgVal::Unknown) {
        return Fail;
      }
      Regs[Rd] = Regs[Rm];
    } else {
      return Fail;
    }
    ++Idx;
    ++ArgInsns;
  }

  if (Idx >= MaxInsns || Insns[Idx] != BlrX9) {
    return Fail;
  }

  // Classify stack-arg count (0..4) from final symbolic values of x4..x7.
  uint32_t NumStackArgs = 0;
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

  // Decode GOT slot address from `adrp` + `ldr`.
  const uint64_t AdrpPC = ThunkAddr + AdrpIdx * sizeof(uint32_t);
  const uint64_t Immlo = (AdrpInsn >> 29U) & 0x3U;
  const uint64_t Immhi = (AdrpInsn >> 5U) & 0x7FFFFU;
  const int64_t PageDelta = Detail::SignExtendEntryBits((Immhi << 2U) | Immlo, 21) << 12;
  const uint64_t PageBase = (AdrpPC & ~0xFFFULL) + static_cast<uint64_t>(PageDelta);
  const uint64_t LdrOff = static_cast<uint64_t>((LdrInsn >> 10U) & 0xFFFU) * 8ULL;

  static constexpr std::array<Arm64ECStandardEntryThunkKind, 10> KindTable = {
    Arm64ECStandardEntryThunkKind::Void4, Arm64ECStandardEntryThunkKind::Int4,  Arm64ECStandardEntryThunkKind::Void5,
    Arm64ECStandardEntryThunkKind::Int5,  Arm64ECStandardEntryThunkKind::Void6, Arm64ECStandardEntryThunkKind::Int6,
    Arm64ECStandardEntryThunkKind::Void7, Arm64ECStandardEntryThunkKind::Int7,  Arm64ECStandardEntryThunkKind::Void8,
    Arm64ECStandardEntryThunkKind::Int8,
  };

  return Arm64ECEntryThunkVerification {
    .Kind = KindTable[NumStackArgs * 2U + (HasIntRet ? 1U : 0U)],
    .GotSlotAddress = PageBase + LdrOff,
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
  // Safe for DirectCallECLeaf0Arg without page-straddle guard.
  PureNoUserMem,
  // Pure GPR DAG leaf whose user-memory accesses derive strictly from x0 + const within
  // [0, 32), with at most one store/atomic per path and x1..x3 unmodified at every user-memory
  // access (so fault replay via DirectCallECLeaf1Arg is exact and side-effect-free).
  PureSinglePtrX0,
};

struct Arm64ECPureLeafSafetyResult {
  Arm64ECPureLeafSafety Safety {Arm64ECPureLeafSafety::Unsafe};
  uint32_t VerifiedBytes {};
};

// Strict memory-provenance verifier layered on top of VerifyArm64ECPureLeaf for auto-discovering
// DirectCallECLeaf0Arg / DirectCallECLeaf1Arg candidates across arbitrary MEM_IMAGE DLLs.
inline Arm64ECPureLeafSafetyResult VerifyArm64ECPureLeafSafety(const uint32_t* Insns, size_t MaxInsns = 64) {
  Arm64ECPureLeafSafetyResult Unsafe {};
  if (!Insns || MaxInsns == 0) {
    return Unsafe;
  }
  const size_t ClampedMax = MaxInsns > 64 ? 64 : MaxInsns;
  const size_t BodyBytes = VerifyArm64ECPureLeaf(Insns, ClampedMax);
  if (BodyBytes == 0) {
    return Unsafe;
  }
  const size_t NumInsns = BodyBytes / sizeof(uint32_t);

  enum class ProvKind : uint8_t {
    Bottom = 0,
    X0Const,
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

  std::array<FlowState, 64> States {};
  States[0].Reachable = true;
  for (auto& R : States[0].Regs) {
    R = {ProvKind::Unknown, 0};
  }
  States[0].Regs[0] = {ProvKind::X0Const, 0};
  States[0].Regs[18] = {ProvKind::TebConst, 0};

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

  auto SetReg = [](FlowState& St, uint32_t Rd, RegProv Val) {
    if (Rd >= 31U) {
      return;
    }
    St.Regs[Rd] = Val;
    if (Rd >= 1U && Rd <= 3U) {
      St.DirtyArgMask |= static_cast<uint8_t>(1U << Rd);
    }
  };

  bool UsesX0Mem = false;
  constexpr int64_t MaxSafeTebOffset = 0x1800;

  auto CheckMemOp = [&](const FlowState& St, uint32_t Rn, int64_t ByteOff, uint32_t AccessSize, bool IsStore, bool IsAtomic) -> bool {
    if (Rn >= 31U) {
      return false;
    }
    const RegProv Base = St.Regs[Rn];
    if (IsStore || IsAtomic) {
      // Stores and atomics are only permitted on x0 + [0, 32), at most once per path,
      // and only while x1..x3 are unmodified so fault replay is exact.
      if (Base.Kind != ProvKind::X0Const || St.WrittenMem || St.DirtyArgMask != 0) {
        return false;
      }
      const int64_t EffOff = Base.Offset + ByteOff;
      if (EffOff < 0 || EffOff + static_cast<int64_t>(AccessSize) > 32) {
        return false;
      }
      if (IsAtomic && (EffOff % static_cast<int64_t>(AccessSize)) != 0) {
        return false;
      }
      UsesX0Mem = true;
      return true;
    }

    // Pure load: allow TEB [0, 0x1800), PC-relative static read, or x0 + [0, 32).
    if (Base.Kind == ProvKind::TebConst) {
      const int64_t EffOff = Base.Offset + ByteOff;
      return EffOff >= 0 && EffOff + static_cast<int64_t>(AccessSize) <= MaxSafeTebOffset;
    }
    if (Base.Kind == ProvKind::PCRel) {
      return ByteOff >= 0 && ByteOff <= 0x1000;
    }
    if (Base.Kind == ProvKind::X0Const) {
      if (St.DirtyArgMask != 0) {
        return false;
      }
      const int64_t EffOff = Base.Offset + ByteOff;
      if (EffOff < 0 || EffOff + static_cast<int64_t>(AccessSize) > 32) {
        return false;
      }
      UsesX0Mem = true;
      return true;
    }
    return false;
  };

  for (size_t Idx = 0; Idx < NumInsns; ++Idx) {
    const uint32_t Insn = Insns[Idx];

    // Enforce strict forward-only DAG (reject any backward branch so direct leaves have
    // strictly bounded O(1) runtime with no unbounded spin loops and exact single-pass flow).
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
    FlowState Out = States[Idx];

    // Safe hints / barriers (no register or memory effects).
    if (Insn == 0xD503201FU || (Insn & 0xFFFFF0FFU) == 0xD503305FU || (Insn & 0xFFFFF0FFU) == 0xD503309FU ||
        (Insn & 0xFFFFF0FFU) == 0xD50330BFU || (Insn & 0xFFFFF0FFU) == 0xD50330DFU) {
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
        if (Base.Kind == ProvKind::X0Const || Base.Kind == ProvKind::TebConst) {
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
    } else if ((Insn & 0x1FE00C10U) == 0x1A400000U || (Insn & 0x1FE00C10U) == 0x1A400800U) {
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
        if (!CheckMemOp(Out, Rn, ByteOff, AccessSize, IsStore, false)) {
          return Unsafe;
        }
        if (IsStore) {
          Out.WrittenMem = true;
        } else {
          SetReg(Out, Rt, {ProvKind::Unknown, 0});
        }
      }
    } else if ((Insn & 0x3F000000U) == 0x38000000U) {
      // GPR Load/Store unscaled / pre / post / reg-offset / LSE atomic
      const uint32_t Size = (Insn >> 30U) & 3U;
      const uint32_t AccessSize = 1U << Size;
      const uint32_t Opc = (Insn >> 22U) & 3U;
      const uint32_t Sub = (Insn >> 10U) & 3U;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      if (((Insn >> 21U) & 1U) != 0) {
        if (Sub != 0U) {
          return Unsafe; // Reject register-offset loads/stores
        }
        // LSE atomic (ldadd*/swp*/ldclr*/ldeor*/ldset*/...)
        if (!CheckMemOp(Out, Rn, 0, AccessSize, false, true)) {
          return Unsafe;
        }
        Out.WrittenMem = true;
        SetReg(Out, Rt, {ProvKind::Unknown, 0});
      } else {
        const bool IsPrfm = (Size == 3U && Opc == 2U);
        const bool IsStore = (Opc == 0U);
        const int64_t Simm9 = Detail::SignExtendEntryBits((Insn >> 12U) & 0x1FFU, 9);
        const int64_t ByteOff = (Sub == 1U) ? 0 : Simm9;
        if (!IsPrfm) {
          if (!CheckMemOp(Out, Rn, ByteOff, AccessSize, IsStore, false)) {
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
          if (Rn < 31U && (Out.Regs[Rn].Kind == ProvKind::X0Const || Out.Regs[Rn].Kind == ProvKind::TebConst)) {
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
        if (!CheckMemOp(Out, Rn, 0, AccessSize, false, true)) {
          return Unsafe;
        }
        Out.WrittenMem = true;
        SetReg(Out, Rs, {ProvKind::Unknown, 0});
      } else {
        const bool O2 = ((Insn >> 23U) & 1U) != 0;
        const bool L = ((Insn >> 22U) & 1U) != 0;
        if (!O2) {
          if (L) {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, false)) {
              return Unsafe;
            }
            SetReg(Out, Rt, {ProvKind::Unknown, 0});
          } else {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, true)) {
              return Unsafe;
            }
            Out.WrittenMem = true;
            SetReg(Out, Rs, {ProvKind::Unknown, 0});
          }
        } else {
          if (L) {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, false, false)) {
              return Unsafe;
            }
            SetReg(Out, Rt, {ProvKind::Unknown, 0});
          } else {
            if (!CheckMemOp(Out, Rn, 0, AccessSize, true, false)) {
              return Unsafe;
            }
            Out.WrittenMem = true;
          }
        }
      }
    } else if ((Insn & 0x3E000000U) == 0x28000000U) {
      // GPR Load/Store pair (LDP/STP/LDNP/STNP)
      const uint32_t Opc = (Insn >> 30U) & 3U;
      const uint32_t ElemSize = (Opc == 2U) ? 8U : 4U;
      const uint32_t AccessSize = 2U * ElemSize;
      const uint32_t Mode = (Insn >> 23U) & 3U;
      const bool IsLoad = ((Insn >> 22U) & 1U) != 0;
      const int64_t Simm7 = Detail::SignExtendEntryBits((Insn >> 15U) & 0x7FU, 7);
      const int64_t ScaledImm = Simm7 * static_cast<int64_t>(ElemSize);
      const int64_t ByteOff = (Mode == 1U) ? 0 : ScaledImm;
      const uint32_t Rn = (Insn >> 5U) & 0x1FU;
      const uint32_t Rt = Insn & 0x1FU;
      const uint32_t Rt2 = (Insn >> 10U) & 0x1FU;
      if (!CheckMemOp(Out, Rn, ByteOff, AccessSize, !IsLoad, false)) {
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
        if (Rn < 31U && (Out.Regs[Rn].Kind == ProvKind::X0Const || Out.Regs[Rn].Kind == ProvKind::TebConst)) {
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

  return Arm64ECPureLeafSafetyResult {
    .Safety = UsesX0Mem ? Arm64ECPureLeafSafety::PureSinglePtrX0 : Arm64ECPureLeafSafety::PureNoUserMem,
    .VerifiedBytes = static_cast<uint32_t>(BodyBytes),
  };
}

// Maximum number of bounded tail-jump hops (1-insn `b rel26` or 3-insn `adrp+ldr+br` IAT jump)
// followed when resolving ARM64EC fast leaves.
constexpr size_t ARM64EC_FAST_LEAF_MAX_HOPS = 2;

enum class Arm64ECFastLeafHopKind : uint8_t {
  None = 0,
  DirectBranch, // 1 insn (4 bytes): `b rel26`
  IatJump,      // 3 insns (12 bytes): `adrp xR; ldr xR, [xR, #off]; br xR`
};

struct Arm64ECFastLeafDecodedHop {
  Arm64ECFastLeafHopKind Kind {Arm64ECFastLeafHopKind::None};
  uint64_t BranchTarget {}; // Resolved target for DirectBranch (0 for IatJump)
  uint64_t IatSlotAddr {};  // Resolved 8-byte IAT slot address for IatJump (0 for DirectBranch)
  uint8_t ScratchReg {31};  // Register clobbered by IatJump (31 for DirectBranch)
  uint8_t WrapperBytes {};  // 4 for DirectBranch, 12 for IatJump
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

// Follows up to ARM64EC_FAST_LEAF_MAX_HOPS (2) tail-jump hops starting at `EntryAddr`.
// Returns false if a decoded hop points to an invalid/writable IAT slot, an invalid/non-EC target,
// a cycle, or exceeds the 2-hop bound (a 3rd hop at the resolved address).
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

    if (NextTarget == OutChain.EntryAddr || (OutChain.HopCount > 0 && NextTarget == OutChain.HopTargetAddr[0])) {
      return false; // Reject cycle.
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

  // After following 2 hops, reject if the resolved address is still another hop (3+ hop chain).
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

// Page-granularity overlap check across every code/IAT range owned by a (0..2)-hop fast-leaf entry:
// FFS (14 bytes), entry wrapper site, intermediate hop site, IAT slot(s) (8 bytes each), and
// resolved target body (`ResolvedBodyBytes`).
inline Arm64ECFastLeafRangeMatch MatchArm64ECFastLeafRanges(
  uint64_t FFSAddr, uint64_t EntryAddr, uint64_t ResolvedAddr, uint32_t ResolvedBodyBytes, uint8_t HopCount,
  const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopTargetAddr, const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& IatSlotAddr,
  const std::array<uint8_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopSiteBytes, uint64_t RangeStart, uint64_t RangeSize, uint64_t PageSize = 4096) {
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
  if (ResolvedAddr != 0 && Overlaps(ResolvedAddr, BodyLen, QueryRange)) {
    Result.TargetHit = true;
  }
  return Result;
}

// Checks whether a faulting `Pc` lies inside either the resolved direct-leaf body or any hop
// wrapper instruction belonging to a registered (0..2)-hop direct leaf entry.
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
  if (ClampedHops > 1 && HopSiteBytes[1] != 0 && Pc >= HopTargetAddr[0] && Pc < HopTargetAddr[0] + HopSiteBytes[1]) {
    return true;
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

// Collects every deduplicated page start owned by a (0..2)-hop fast-leaf entry (optional FFS,
// wrapper entry site, intermediate hop sites, RO IAT slots, and verified resolved target body).
inline bool CollectArm64ECFastLeafChainPages(uint64_t FFSAddr, uint64_t EntryAddr, uint64_t ResolvedAddr, uint32_t ResolvedBodyBytes,
                                             uint8_t HopCount, const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopTargetAddr,
                                             const std::array<uint64_t, ARM64EC_FAST_LEAF_MAX_HOPS>& IatSlotAddr,
                                             const std::array<uint8_t, ARM64EC_FAST_LEAF_MAX_HOPS>& HopSiteBytes,
                                             std::span<uint64_t> OutPages, size_t& OutCount, uint64_t PageSize = 4096) {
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

} // namespace FEXCore
