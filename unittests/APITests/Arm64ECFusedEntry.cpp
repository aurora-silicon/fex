// SPDX-License-Identifier: MIT
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/Arm64ECEntryThunk.h>
#include <FEXCore/Core/CoreState.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <tuple>
#include <vector>

namespace {
using FEXCore::Arm64ECPureLeafSafety;
using FEXCore::Arm64ECStandardEntryThunkKind;
using FEXCore::IsUnmodifiedArm64ECFfs;
using FEXCore::ParsePeImageChpeDispatchRetRva;
using FEXCore::VerifyArm64ECEntryThunk;
using FEXCore::VerifyArm64ECPureLeafSafety;

// Helper to encode `adrp xRd, #page_delta` (PageDelta must be a multiple of 4096).
uint32_t EncodeAdrp(uint32_t Rd, int64_t PageDelta) {
  const int64_t Imm21 = PageDelta >> 12;
  const uint32_t Immlo = static_cast<uint32_t>(Imm21 & 3);
  const uint32_t Immhi = static_cast<uint32_t>((Imm21 >> 2) & 0x7FFFF);
  return 0x90000000U | (Immlo << 29U) | (Immhi << 5U) | (Rd & 0x1FU);
}

uint32_t EncodeLdrUImm64(uint32_t Rt, uint32_t Rn, uint32_t ByteOff) {
  return 0xF9400000U | (((ByteOff / 8U) & 0xFFFU) << 10U) | ((Rn & 0x1FU) << 5U) | (Rt & 0x1FU);
}

uint32_t EncodeLdpSImm64(uint32_t Rt, uint32_t Rt2, uint32_t Rn, int32_t ByteOff) {
  const uint32_t Imm7 = static_cast<uint32_t>((ByteOff / 8) & 0x7F);
  return 0xA9400000U | (Imm7 << 15U) | ((Rt2 & 0x1FU) << 10U) | ((Rn & 0x1FU) << 5U) | (Rt & 0x1FU);
}

uint32_t EncodeMovReg64(uint32_t Rd, uint32_t Rm) {
  return 0xAA0003E0U | ((Rm & 0x1FU) << 16U) | (Rd & 0x1FU);
}

uint32_t EncodeBr(uint32_t Rn) {
  return 0xD61F0000U | ((Rn & 0x1FU) << 5U);
}

uint32_t EncodeFmovS(uint32_t Rd, uint32_t Rn) {
  return 0x1E204000U | ((Rn & 0x1FU) << 5U) | (Rd & 0x1FU);
}

uint32_t EncodeFmovD(uint32_t Rd, uint32_t Rn) {
  return 0x1E604000U | ((Rn & 0x1FU) << 5U) | (Rd & 0x1FU);
}

std::vector<uint32_t> BuildSretEntryThunk(uint64_t ThunkAddr, uint64_t GotSlotAddr, const std::vector<uint32_t>& PreMoves, uint32_t AdrpReg,
                                          uint32_t DstReg, int MovRetPos = 2) {
  std::vector<uint32_t> Code = {
    0xADBA1FE6U, // stp q6,  q7,  [sp, #-192]!
    0xAD0127E8U, // stp q8,  q9,  [sp, #32]
    0xAD022FEAU, // stp q10, q11, [sp, #64]
    0xAD0337ECU, // stp q12, q13, [sp, #96]
    0xAD043FEEU, // stp q14, q15, [sp, #128]
    0xF90053F3U, // str x19,      [sp, #160]
    0xA90AFBFDU, // stp x29, x30, [sp, #168]
    0x9102A3FDU, // add x29, sp, #168
  };
  for (uint32_t W : PreMoves) {
    Code.push_back(W);
  }
  Code.push_back(0xD63F0120U); // blr x9

  if (MovRetPos == 0) {
    Code.push_back(0xAA1303E8U); // mov x8, x19
  }
  const uint64_t AdrpPC = ThunkAddr + Code.size() * 4ULL;
  const int64_t PageDelta = static_cast<int64_t>((GotSlotAddr & ~0xFFFULL) - (AdrpPC & ~0xFFFULL));
  Code.push_back(EncodeAdrp(AdrpReg, PageDelta));
  if (MovRetPos == 1) {
    Code.push_back(0xAA1303E8U); // mov x8, x19
  }
  Code.push_back(EncodeLdrUImm64(DstReg, AdrpReg, static_cast<uint32_t>(GotSlotAddr & 0xFFFULL)));
  if (MovRetPos == 2) {
    Code.push_back(0xAA1303E8U); // mov x8, x19
  }

  Code.push_back(0xA94AFBFDU); // ldp x29, x30, [sp, #168]
  Code.push_back(0xF94053F3U); // ldr x19,      [sp, #160]
  Code.push_back(0xAD443FEEU); // ldp q14, q15, [sp, #128]
  Code.push_back(0xAD4337ECU); // ldp q12, q13, [sp, #96]
  Code.push_back(0xAD422FEAU); // ldp q10, q11, [sp, #64]
  Code.push_back(0xAD4127E8U); // ldp q8,  q9,  [sp, #32]
  Code.push_back(0xACC61FE6U); // ldp q6,  q7,  [sp], #192
  Code.push_back(EncodeBr(DstReg));
  return Code;
}

std::vector<uint32_t> BuildStandardEntryThunk(uint64_t ThunkAddr, uint64_t GotSlotAddr, const std::vector<uint32_t>& ArgLoads, bool CopyRet,
                                              uint32_t AdrpReg, uint32_t DstReg, int MovRetPos = 0) {
  std::vector<uint32_t> Code = {
    0xADBA9FE6U, // stp q6,  q7,  [sp, #-176]!
    0xAD0127E8U, // stp q8,  q9,  [sp, #32]
    0xAD022FEAU, // stp q10, q11, [sp, #64]
    0xAD0337ECU, // stp q12, q13, [sp, #96]
    0xAD043FEEU, // stp q14, q15, [sp, #128]
    0xA90A7BFDU, // stp x29, x30, [sp, #160]
    0x910283FDU, // add x29, sp, #160
  };
  for (uint32_t W : ArgLoads) {
    Code.push_back(W);
  }
  Code.push_back(0xD63F0120U); // blr x9

  if (CopyRet && MovRetPos == 0) {
    Code.push_back(0xAA0003E8U); // mov x8, x0
  }
  const uint64_t AdrpPC = ThunkAddr + Code.size() * 4ULL;
  const int64_t PageDelta = static_cast<int64_t>((GotSlotAddr & ~0xFFFULL) - (AdrpPC & ~0xFFFULL));
  Code.push_back(EncodeAdrp(AdrpReg, PageDelta));
  if (CopyRet && MovRetPos == 1) {
    Code.push_back(0xAA0003E8U); // mov x8, x0
  }
  Code.push_back(EncodeLdrUImm64(DstReg, AdrpReg, static_cast<uint32_t>(GotSlotAddr & 0xFFFULL)));
  if (CopyRet && MovRetPos == 2) {
    Code.push_back(0xAA0003E8U); // mov x8, x0
  }

  Code.push_back(0xA94A7BFDU); // ldp x29, x30, [sp, #160]
  Code.push_back(0xAD443FEEU); // ldp q14, q15, [sp, #128]
  Code.push_back(0xAD4337ECU); // ldp q12, q13, [sp, #96]
  Code.push_back(0xAD422FEAU); // ldp q10, q11, [sp, #64]
  Code.push_back(0xAD4127E8U); // ldp q8,  q9,  [sp, #32]
  Code.push_back(0xACC59FE6U); // ldp q6,  q7,  [sp], #176
  Code.push_back(EncodeBr(DstReg));
  return Code;
}
} // namespace

TEST_CASE("Arm64ECEntryThunk - Verify all 10 standard LLVM and direct stack-arg shapes") {
  constexpr uint64_t ThunkAddr = 0x0000'0001'8001'2340ULL;
  constexpr uint64_t PosGotSlot = 0x0000'0001'8090'D458ULL;
  constexpr uint64_t NegGotSlot = 0x0000'0001'7FFF'0120ULL;

  struct CaseSpec {
    Arm64ECStandardEntryThunkKind Expected;
    std::vector<uint32_t> ArgLoads;
    bool CopyRet;
    uint32_t AdrpReg;
    uint32_t DstReg;
    uint64_t GotSlot;
    int MovRetPos;
  };

  const std::vector<CaseSpec> Cases = {
    // Real LLVM ARM64EC encodings observed in d3d12core.dll:
    {Arm64ECStandardEntryThunkKind::Void4, {}, false, 0, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int4, {}, true, 1, 1, PosGotSlot, 1},
    {Arm64ECStandardEntryThunkKind::Void5, {EncodeLdrUImm64(4, 4, 0x20)}, false, 0, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int5, {EncodeLdrUImm64(4, 4, 0x20)}, true, 1, 1, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Void6, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeMovReg64(4, 8)}, false, 0, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int6, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeMovReg64(4, 8)}, true, 1, 1, PosGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Void7, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdrUImm64(6, 4, 0x30), EncodeMovReg64(4, 8)}, false, 0, 0, NegGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int7, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdrUImm64(6, 4, 0x30), EncodeMovReg64(4, 8)}, true, 1, 1, NegGotSlot, 1},
    {Arm64ECStandardEntryThunkKind::Void8, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdpSImm64(6, 7, 4, 0x30), EncodeMovReg64(4, 8)}, false, 0, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int8, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdpSImm64(6, 7, 4, 0x30), EncodeMovReg64(4, 8)}, true, 1, 1, PosGotSlot, 0},
    // Direct non-temp stack-arg shapes:
    {Arm64ECStandardEntryThunkKind::Int6, {EncodeLdpSImm64(4, 5, 4, 0x20)}, true, 16, 16, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int7, {EncodeLdrUImm64(6, 4, 0x30), EncodeLdpSImm64(4, 5, 4, 0x20)}, true, 16, 16, PosGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Void8, {EncodeLdpSImm64(6, 7, 4, 0x30), EncodeLdpSImm64(4, 5, 4, 0x20)}, false, 16, 16, NegGotSlot, 0},
    // Exact Wine / llvm-mingw ARM64EC encodings (`adrp x8; ldr x0/x1, [x8, #off]; mov x8, x0; ...; br x0/x1`):
    {Arm64ECStandardEntryThunkKind::Void4, {}, false, 8, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int4, {}, true, 8, 1, PosGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Void5, {EncodeLdrUImm64(4, 4, 0x20)}, false, 8, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int5, {EncodeLdrUImm64(4, 4, 0x20)}, true, 8, 1, PosGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Void6, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeMovReg64(4, 8)}, false, 8, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int6, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeMovReg64(4, 8)}, true, 8, 1, PosGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Void7, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdrUImm64(6, 4, 0x30), EncodeMovReg64(4, 8)}, false, 8, 0, NegGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int7, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdrUImm64(6, 4, 0x30), EncodeMovReg64(4, 8)}, true, 8, 1, NegGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Void8, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdpSImm64(6, 7, 4, 0x30), EncodeMovReg64(4, 8)}, false, 8, 0, PosGotSlot, 0},
    {Arm64ECStandardEntryThunkKind::Int8, {EncodeLdpSImm64(8, 5, 4, 0x20), EncodeLdpSImm64(6, 7, 4, 0x30), EncodeMovReg64(4, 8)}, true, 8, 1, PosGotSlot, 2},
    // Scratch-base stack-arg shapes (`mov x16, x4; ldp/ldr ..., [x16, #0x20/0x30]`):
    {Arm64ECStandardEntryThunkKind::Int6, {EncodeMovReg64(16, 4), EncodeLdpSImm64(4, 5, 16, 0x20)}, true, 8, 1, PosGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Int7, {EncodeMovReg64(16, 4), EncodeLdpSImm64(4, 5, 16, 0x20), EncodeLdrUImm64(6, 16, 0x30)}, true, 8, 1, PosGotSlot, 2},
    {Arm64ECStandardEntryThunkKind::Int8, {EncodeMovReg64(16, 4), EncodeLdpSImm64(4, 5, 16, 0x20), EncodeLdpSImm64(6, 7, 16, 0x30)}, true, 8, 1, PosGotSlot, 2},
    // `mov x8, x0` before `adrp x0` is valid because `x0` is copied before clobber:
    {Arm64ECStandardEntryThunkKind::Int4, {}, true, 0, 0, PosGotSlot, 0},
  };

  for (const auto& C : Cases) {
    const auto Code = BuildStandardEntryThunk(ThunkAddr, C.GotSlot, C.ArgLoads, C.CopyRet, C.AdrpReg, C.DstReg, C.MovRetPos);
    const auto Res = VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr);
    CHECK(Res.Kind == C.Expected);
    CHECK(Res.GotSlotAddress == C.GotSlot);
    CHECK(Res.VerifiedBytes == Code.size() * sizeof(uint32_t));
  }
}

TEST_CASE("Arm64ECEntryThunk - Reject non-standard, float, sret, clobbered, and corrupt thunks") {
  constexpr uint64_t ThunkAddr = 0x0000'0001'8002'0000ULL;
  constexpr uint64_t GotSlot = 0x0000'0001'8090'D458ULL;

  // 1. Float/XMM stack arg load (`ldr d4, [x4, #0x20]` = 0xFD401084)
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {0xFD401084U}, false, 0, 0);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 2. sret (`mov x8, x0` before `blr x9`)
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {0xAA0003E8U}, false, 0, 0);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 3. Gap in stack args (loads x5 without x4)
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {EncodeLdrUImm64(5, 4, 0x28)}, true, 1, 1);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 4. 9th arg offset [x4, #0x40]
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {EncodeLdrUImm64(4, 4, 0x40)}, true, 1, 1);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 5. Broken overwrite order (`ldp x4, x5, [x4, #0x20]; ldp x6, x7, [x4, #0x30]` clobbers x4 before 2nd load)
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {EncodeLdpSImm64(4, 5, 4, 0x20), EncodeLdpSImm64(6, 7, 4, 0x30)}, true, 1, 1);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 6. `mov x8, x0` after `adrp x0` (clobbered return value!)
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {}, true, 0, 0, /*MovRetPos=*/1);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 7. `mov x8, x0` after `ldr x8` (clobbered branch target!)
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {}, true, 1, 8, /*MovRetPos=*/2);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 8. Mismatched `br` register
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {}, false, 0, 0);
    Code.back() = EncodeBr(1);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
  // 9. Corrupt prologue or truncated buffer or misaligned ThunkAddr
  {
    auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, {}, false, 0, 0);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size() - 1, ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr + 2).Kind == Arm64ECStandardEntryThunkKind::None);
    Code[0] ^= 1U;
    CHECK(VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
}

TEST_CASE("Arm64ECEntryThunk - Verify all 16 mixed Int+FP and 4 Sret0..3 entry thunk shapes") {
  constexpr uint64_t ThunkAddr = 0x0000'0001'8003'1000ULL;
  constexpr uint64_t GotSlot = 0x0000'0001'8090'D458ULL;

  struct FpCase {
    Arm64ECStandardEntryThunkKind Expected;
    std::vector<uint32_t> Moves;
    bool CopyRet;
  };
  const std::vector<FpCase> FpCases = {
    {Arm64ECStandardEntryThunkKind::VoidFmovS0S1, {EncodeFmovS(0, 1)}, false},
    {Arm64ECStandardEntryThunkKind::IntFmovS0S1, {EncodeFmovS(0, 1)}, true},
    {Arm64ECStandardEntryThunkKind::VoidFmovS0S1_S1S2, {EncodeFmovS(0, 1), EncodeFmovS(1, 2)}, false},
    {Arm64ECStandardEntryThunkKind::IntFmovS0S1_S1S2, {EncodeFmovS(0, 1), EncodeFmovS(1, 2)}, true},
    {Arm64ECStandardEntryThunkKind::VoidFmovS0S1_S1S2_S2S3, {EncodeFmovS(0, 1), EncodeFmovS(1, 2), EncodeFmovS(2, 3)}, false},
    {Arm64ECStandardEntryThunkKind::IntFmovS0S1_S1S2_S2S3, {EncodeFmovS(0, 1), EncodeFmovS(1, 2), EncodeFmovS(2, 3)}, true},
    {Arm64ECStandardEntryThunkKind::VoidFmovS0S2, {EncodeFmovS(0, 2)}, false},
    {Arm64ECStandardEntryThunkKind::IntFmovS0S2, {EncodeFmovS(0, 2)}, true},
    // Both forward and reverse emit orders observed from arm64ec-w64-mingw32-clang -O2:
    {Arm64ECStandardEntryThunkKind::VoidFmovS0S2_S1S3, {EncodeFmovS(0, 2), EncodeFmovS(1, 3)}, false},
    {Arm64ECStandardEntryThunkKind::VoidFmovS0S2_S1S3, {EncodeFmovS(1, 3), EncodeFmovS(0, 2)}, false},
    {Arm64ECStandardEntryThunkKind::IntFmovS0S2_S1S3, {EncodeFmovS(1, 3), EncodeFmovS(0, 2)}, true},
    {Arm64ECStandardEntryThunkKind::VoidFmovS0S3, {EncodeFmovS(0, 3)}, false},
    {Arm64ECStandardEntryThunkKind::IntFmovS0S3, {EncodeFmovS(0, 3)}, true},
    {Arm64ECStandardEntryThunkKind::VoidFmovD0D1, {EncodeFmovD(0, 1)}, false},
    {Arm64ECStandardEntryThunkKind::IntFmovD0D1, {EncodeFmovD(0, 1)}, true},
    {Arm64ECStandardEntryThunkKind::VoidFmovD0D1_D1D2, {EncodeFmovD(0, 1), EncodeFmovD(1, 2)}, false},
    {Arm64ECStandardEntryThunkKind::VoidFmovD0D2, {EncodeFmovD(0, 2)}, false},
  };
  for (const auto& C : FpCases) {
    const auto Code = BuildStandardEntryThunk(ThunkAddr, GotSlot, C.Moves, C.CopyRet, 8, C.CopyRet ? 1U : 0U, C.CopyRet ? 2 : 0);
    const auto Res = VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr);
    CHECK(Res.Kind == C.Expected);
    CHECK(Res.GotSlotAddress == GotSlot);
    CHECK(Res.VerifiedBytes == Code.size() * sizeof(uint32_t));
  }

  // Reject mixed S+D widths, mixed stack arg + fmov, unmapped fmov sets, and unsupported IntFmovD0D2.
  {
    auto MixedWidth = BuildStandardEntryThunk(ThunkAddr, GotSlot, {EncodeFmovS(0, 1), EncodeFmovD(1, 2)}, false, 8, 0);
    CHECK(VerifyArm64ECEntryThunk(MixedWidth.data(), MixedWidth.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
    auto MixedStackFp = BuildStandardEntryThunk(ThunkAddr, GotSlot, {EncodeLdrUImm64(4, 4, 0x20), EncodeFmovS(0, 1)}, false, 8, 0);
    CHECK(VerifyArm64ECEntryThunk(MixedStackFp.data(), MixedStackFp.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
    auto BadOrder = BuildStandardEntryThunk(ThunkAddr, GotSlot, {EncodeFmovS(1, 2), EncodeFmovS(0, 1)}, false, 8, 0);
    CHECK(VerifyArm64ECEntryThunk(BadOrder.data(), BadOrder.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
    auto UnsupportedIntD0D2 = BuildStandardEntryThunk(ThunkAddr, GotSlot, {EncodeFmovD(0, 2)}, true, 8, 1, 2);
    CHECK(VerifyArm64ECEntryThunk(UnsupportedIntD0D2.data(), UnsupportedIntD0D2.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }

  // All 4 hidden sret shapes matching real arm64ec-w64-mingw32-clang -O2 `.wowthk$aa` output:
  struct SretCase {
    Arm64ECStandardEntryThunkKind Expected;
    std::vector<uint32_t> Moves;
    int MovRetPos;
  };
  const std::vector<SretCase> SretCases = {
    {Arm64ECStandardEntryThunkKind::Sret0, {EncodeMovReg64(8, 0), EncodeMovReg64(19, 0)}, 2},
    {Arm64ECStandardEntryThunkKind::Sret0, {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0)}, 0},
    {Arm64ECStandardEntryThunkKind::Sret1, {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0), EncodeMovReg64(0, 1)}, 2},
    {Arm64ECStandardEntryThunkKind::Sret2, {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0), EncodeMovReg64(0, 1), EncodeMovReg64(1, 2)}, 2},
    {Arm64ECStandardEntryThunkKind::Sret3,
     {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0), EncodeMovReg64(0, 1), EncodeMovReg64(1, 2), EncodeMovReg64(2, 3)},
     2},
  };
  for (const auto& C : SretCases) {
    const auto Code = BuildSretEntryThunk(ThunkAddr, GotSlot, C.Moves, 8, 0, C.MovRetPos);
    const auto Res = VerifyArm64ECEntryThunk(Code.data(), Code.size(), ThunkAddr);
    CHECK(Res.Kind == C.Expected);
    CHECK(Res.GotSlotAddress == GotSlot);
    CHECK(Res.VerifiedBytes == Code.size() * sizeof(uint32_t));
  }

  // Reject malformed sret thunks: skipped arg shift, missing x19 save, missing `mov x8, x19`,
  // clobbered `x8` by `ldr x8` after `mov x8, x19`, or broken prologue.
  {
    auto SkippedShift = BuildSretEntryThunk(ThunkAddr, GotSlot, {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0), EncodeMovReg64(1, 2)}, 8, 0);
    CHECK(VerifyArm64ECEntryThunk(SkippedShift.data(), SkippedShift.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);

    auto NoX19 = BuildSretEntryThunk(ThunkAddr, GotSlot, {EncodeMovReg64(8, 0), EncodeMovReg64(0, 1)}, 8, 0);
    CHECK(VerifyArm64ECEntryThunk(NoX19.data(), NoX19.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);

    auto NoMovRet = BuildSretEntryThunk(ThunkAddr, GotSlot, {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0), EncodeMovReg64(0, 1)}, 8, 0, -1);
    CHECK(VerifyArm64ECEntryThunk(NoMovRet.data(), NoMovRet.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);

    auto ClobberX8After = BuildSretEntryThunk(ThunkAddr, GotSlot, {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0), EncodeMovReg64(0, 1)}, 1, 8, 0);
    CHECK(VerifyArm64ECEntryThunk(ClobberX8After.data(), ClobberX8After.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);

    auto BadPrologue = BuildSretEntryThunk(ThunkAddr, GotSlot, {EncodeMovReg64(19, 0), EncodeMovReg64(8, 0)}, 8, 0);
    BadPrologue[5] ^= 1U; // Corrupt `str x19, [sp, #160]`
    CHECK(VerifyArm64ECEntryThunk(BadPrologue.data(), BadPrologue.size(), ThunkAddr).Kind == Arm64ECStandardEntryThunkKind::None);
  }
}

TEST_CASE("Arm64ECEntryThunk - IsUnmodifiedArm64ECFfs validation") {
  auto MakeFFS = [](int32_t Rel32) {
    std::array<uint8_t, 14> Bytes = {0x48, 0x8B, 0xC4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5D, 0xE9, 0, 0, 0, 0};
    std::memcpy(Bytes.data() + 10, &Rel32, sizeof(Rel32));
    return Bytes;
  };

  uint64_t Target = 0;
  const auto PosBytes = MakeFFS(0x0012'3452);
  CHECK(IsUnmodifiedArm64ECFfs(0x0000'0001'807D'5000ULL, PosBytes.data(), Target));
  CHECK(Target == 0x0000'0001'807D'5000ULL + 14 + 0x0012'3452ULL);

  const auto NegBytes = MakeFFS(-0x0004'000E);
  CHECK(IsUnmodifiedArm64ECFfs(0x0000'0001'807D'5010ULL, NegBytes.data(), Target));
  CHECK(Target == 0x0000'0001'807D'5010ULL + 14 - 0x0004'000EULL);

  // Misaligned addresses rejected
  CHECK_FALSE(IsUnmodifiedArm64ECFfs(0x0000'0001'807D'5004ULL, PosBytes.data(), Target));
  CHECK_FALSE(IsUnmodifiedArm64ECFfs(0x0000'0001'807D'5008ULL, PosBytes.data(), Target));

  // Patched prefix rejected (Detours/overlay `e9` hook, `cc` int3, `90` nop)
  auto Patched = PosBytes;
  Patched[0] = 0xE9;
  CHECK_FALSE(IsUnmodifiedArm64ECFfs(0x0000'0001'807D'5000ULL, Patched.data(), Target));
  Patched[0] = 0xCC;
  CHECK_FALSE(IsUnmodifiedArm64ECFfs(0x0000'0001'807D'5000ULL, Patched.data(), Target));
}

TEST_CASE("Arm64ECEntryThunk - ParsePeImageChpeDispatchRetRva") {
  auto WriteU16 = [](std::vector<uint8_t>& Buf, size_t Off, uint16_t Val) {
    std::memcpy(Buf.data() + Off, &Val, sizeof(Val));
  };
  auto WriteU32 = [](std::vector<uint8_t>& Buf, size_t Off, uint32_t Val) {
    std::memcpy(Buf.data() + Off, &Val, sizeof(Val));
  };
  auto WriteU64 = [](std::vector<uint8_t>& Buf, size_t Off, uint64_t Val) {
    std::memcpy(Buf.data() + Off, &Val, sizeof(Val));
  };

  constexpr uint32_t PeOff = 0x80U;
  constexpr uint32_t OptOff = PeOff + 0x18U;
  constexpr uint32_t LoadCfgRva = 0x2000U;
  constexpr uint32_t ChpeRva = 0x2200U;
  constexpr uint32_t DispatchRetRva = 0x5018U;
  constexpr uint32_t ImageSize = 0x8000U;

  auto MakePeImage = [&](uint64_t ImageBase, uint32_t LoadCfgSize, uint32_t ChpeVersion) {
    std::vector<uint8_t> Img(ImageSize, 0);
    // DOS header
    WriteU16(Img, 0x00, 0x5A4DU);
    WriteU32(Img, 0x3C, PeOff);
    // NT signature + IMAGE_FILE_HEADER
    WriteU32(Img, PeOff + 0x00, 0x00004550U);
    WriteU16(Img, PeOff + 0x14, 0x00F0U); // SizeOfOptionalHeader (PE32+ standard 240B)
    // IMAGE_OPTIONAL_HEADER64
    WriteU16(Img, OptOff + 0x00, 0x020BU); // PE32+
    WriteU32(Img, OptOff + 0x38, ImageSize);
    WriteU32(Img, OptOff + 0x6C, 16U); // NumberOfRvaAndSizes
    // DataDirectory[10] = IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG
    WriteU32(Img, OptOff + 0x70 + 10U * 8U, LoadCfgRva);
    WriteU32(Img, OptOff + 0x70 + 10U * 8U + 4U, LoadCfgSize);
    // IMAGE_LOAD_CONFIG_DIRECTORY64
    WriteU32(Img, LoadCfgRva + 0x00, LoadCfgSize);
    WriteU64(Img, LoadCfgRva + 0xC8, ImageBase + ChpeRva);
    // IMAGE_ARM64EC_METADATA
    WriteU32(Img, ChpeRva + 0x00, ChpeVersion);
    WriteU32(Img, ChpeRva + 0x18, DispatchRetRva);
    return Img;
  };

  // 1. Valid Wine ARM64EC DLL (CHPE v2, LoadConfig 0x140, .data __os_arm64x_dispatch_ret slot).
  {
    constexpr uint64_t WineBase = 0x0000'6FFF'F000'0000ULL;
    const auto Img = MakePeImage(WineBase, 0x140U, 2U);
    uint32_t ParsedRva = 0;
    CHECK(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), WineBase, ParsedRva));
    CHECK(ParsedRva == DispatchRetRva);
    CHECK(WineBase + ParsedRva == WineBase + DispatchRetRva);
    CHECK(WineBase + ParsedRva != WineBase + DispatchRetRva + 8U);
  }

  // 2. Valid llvm-mingw ARM64EC DLL (CHPE v1, LoadConfig 0x138, relocated non-default base).
  {
    constexpr uint64_t RelocBase = 0x0000'7FFE'1234'0000ULL;
    const auto Img = MakePeImage(RelocBase, 0x138U, 1U);
    uint32_t ParsedRva = 0;
    CHECK(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), RelocBase, ParsedRva));
    CHECK(ParsedRva == DispatchRetRva);
  }

  // 3. Reject invalid DOS header, bad/small/wrapping e_lfanew, and null/zero args.
  {
    constexpr uint64_t Base = 0x0000'0001'8000'0000ULL;
    uint32_t ParsedRva = 0xDEADU;
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(nullptr, ImageSize, Base, ParsedRva));
    CHECK(ParsedRva == 0);

    auto Img = MakePeImage(Base, 0x140U, 2U);
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), 0, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU16(Img, 0x00, 0x4D5AU); // Wrong DOS magic
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, 0x3C, 0x20U); // e_lfanew overlaps DOS header
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, 0x3C, 0xFFFF'FF80U); // e_lfanew overflows 32-bit add
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, 0x3C, ImageSize - 0x40U); // NT header extends past image
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));
  }

  // 4. Reject invalid NT signature, PE32 (0x010B), small OptionalHeader, too few data directories, and bad LoadConfig directory.
  {
    constexpr uint64_t Base = 0x0000'0001'8000'0000ULL;
    uint32_t ParsedRva = 0;

    auto Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, PeOff + 0x00, 0x0000454EU); // Bad NT signature
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU16(Img, OptOff + 0x00, 0x010BU); // PE32 instead of PE32+
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU16(Img, PeOff + 0x14, 0x00C0U); // SizeOfOptionalHeader < 0xC8
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, OptOff + 0x6C, 10U); // NumberOfRvaAndSizes <= 10
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, OptOff + 0x70 + 10U * 8U, 0U); // Zero LoadConfig RVA
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, OptOff + 0x70 + 10U * 8U + 4U, 0xC8U); // LoadConfigDirSize < 0xD0
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, OptOff + 0x70 + 10U * 8U, ImageSize - 0x40U); // LoadConfig straddles SizeOfImage
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));
  }

  // 5. Reject short LoadConfig.Size, invalid CHPEMetadataPointer, CHPE Version == 0, and bad __os_arm64x_dispatch_ret RVA.
  {
    constexpr uint64_t Base = 0x0000'0001'8000'0000ULL;
    uint32_t ParsedRva = 0;

    auto Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, LoadCfgRva + 0x00, 0xC8U); // LoadConfig.Size < 0xD0
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU64(Img, LoadCfgRva + 0xC8, 0ULL); // Null CHPEMetadataPointer
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU64(Img, LoadCfgRva + 0xC8, Base); // CHPEMetadataPointer == ImageBase (RVA 0)
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU64(Img, LoadCfgRva + 0xC8, Base - 0x1000ULL); // Below ImageBase
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU64(Img, LoadCfgRva + 0xC8, Base + ImageSize - 0x10U); // CHPE metadata straddles SizeOfImage
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 0U); // Version == 0
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, ChpeRva + 0x18, 0U); // Zero dispatch_ret RVA
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, ChpeRva + 0x18, DispatchRetRva + 4U); // Misaligned (non-8B) dispatch_ret RVA
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));

    Img = MakePeImage(Base, 0x140U, 2U);
    WriteU32(Img, ChpeRva + 0x18, ImageSize - 4U); // dispatch_ret 8B slot extends past SizeOfImage
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), Img.size(), Base, ParsedRva));
  }

  // 6. Truncated buffer and fault-injecting ReadBytes callback failing at each of the 4 reads.
  {
    constexpr uint64_t Base = 0x0000'0001'8000'0000ULL;
    const auto Img = MakePeImage(Base, 0x140U, 2U);
    uint32_t ParsedRva = 0;

    // Truncated right before CHPE metadata ends.
    CHECK_FALSE(ParsePeImageChpeDispatchRetRva(Img.data(), ChpeRva + 0x18U, Base, ParsedRva));

    // Inject fault on each of the 4 sequential reads (0=DOS, 1=NT, 2=LoadConfig, 3=CHPE); succeed when FailOnRead == 4.
    for (int FailOnRead = 0; FailOnRead <= 4; ++FailOnRead) {
      int ReadIdx = 0;
      auto FaultingReader = [&](uint64_t Addr, void* Dst, size_t Len) -> bool {
        if (ReadIdx++ == FailOnRead) {
          return false;
        }
        if (Addr < Base || Addr - Base > Img.size() || Len > Img.size() - (Addr - Base)) {
          return false;
        }
        std::memcpy(Dst, Img.data() + (Addr - Base), Len);
        return true;
      };
      ParsedRva = 0xBADU;
      const bool Ok = ParsePeImageChpeDispatchRetRva(Base, FaultingReader, ParsedRva);
      if (FailOnRead < 4) {
        CHECK_FALSE(Ok);
        CHECK(ParsedRva == 0);
      } else {
        CHECK(Ok);
        CHECK(ParsedRva == DispatchRetRva);
      }
    }
  }
}

TEST_CASE("Arm64ECEntryThunk - VerifyArm64ECPureLeafSafety memory provenance") {
  // 1. PureNoUserMem: #d3d12_device_GetNodeCount (`mov w0, #1; ret`)
  {
    const uint32_t Code[] = {0x52800020U, 0xD65F03C0U};
    const auto Res = VerifyArm64ECPureLeafSafety(Code, 2);
    CHECK(Res.Safety == Arm64ECPureLeafSafety::PureNoUserMem);
    CHECK(Res.VerifiedBytes == 8);
  }
  // 2. PureNoUserMem: TEB direct load (`ldr x0, [x18, #0x30]; ret`)
  {
    const uint32_t Code[] = {0xF9401A40U, 0xD65F03C0U};
    const auto Res = VerifyArm64ECPureLeafSafety(Code, 2);
    CHECK(Res.Safety == Arm64ECPureLeafSafety::PureNoUserMem);
  }
  // 3. PureNoUserMem: PC-relative static read (`adrp x8, #0; ldr w0, [x8, #0x10]; ret`)
  {
    const uint32_t Code[] = {0x90000008U, 0xB9401100U, 0xD65F03C0U};
    const auto Res = VerifyArm64ECPureLeafSafety(Code, 3);
    CHECK(Res.Safety == Arm64ECPureLeafSafety::PureNoUserMem);
  }
  // 4. PureSinglePtrX0: #d3d12_device_factory_AddRef
  //    add x8, x0, #0x10; mov w9, #1; ldaddal w9, w8, [x8]; add w0, w8, #1; ret
  {
    const uint32_t Code[] = {0x91004008U, 0x52800029U, 0xB8E90108U, 0x11000500U, 0xD65F03C0U};
    const auto Res = VerifyArm64ECPureLeafSafety(Code, 5);
    CHECK(Res.Safety == Arm64ECPureLeafSafety::PureSinglePtrX0);
    CHECK(Res.VerifiedBytes == 20);
  }
  // 5. PureSinglePtrX0: #d3d12_command_list_GetType (`ldr w0, [x0, #0x14]; ret`)
  {
    const uint32_t Code[] = {0xB9401400U, 0xD65F03C0U};
    const auto Res = VerifyArm64ECPureLeafSafety(Code, 2);
    CHECK(Res.Safety == Arm64ECPureLeafSafety::PureSinglePtrX0);
  }
  // 6. PureSinglePtrX0: #d3d12_device_factory_SetFlags (`str w1, [x0, #0x14]; mov w0, wzr; ret`)
  {
    const uint32_t Code[] = {0xB9001401U, 0x2A1F03E0U, 0xD65F03C0U};
    const auto Res = VerifyArm64ECPureLeafSafety(Code, 3);
    CHECK(Res.Safety == Arm64ECPureLeafSafety::PureSinglePtrX0);
  }
  // 7. Extended PureReadOnlyOrAtomic: wide-offset LSE atomic (`add x8, x0, #0x30; ldaddal w9, w8, [x8]; ret`)
  {
    const uint32_t Code[] = {0x9100C008U, 0x52800029U, 0xB8E90108U, 0x11000500U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(Code, 5).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
  }
  // 8. 8-byte load in [24, 32) stays legacy PureSinglePtrX0; unaligned wide read (`ldur x0, [x0, #0x1c]`) upgrades to PureReadOnlyOrAtomic;
  //    unaligned 8-byte store (`stur x1, [x0, #0x1c]`) stays Unsafe.
  {
    const uint32_t OkCode[] = {0xF9400C00U, 0xD65F03C0U};   // ldr x0, [x0, #0x18] -> [24, 32)
    const uint32_t ReadWide[] = {0xF841C000U, 0xD65F03C0U}; // ldur x0, [x0, #0x1c] -> read-only
    const uint32_t BadStore[] = {0xF801C001U, 0xD65F03C0U}; // stur x1, [x0, #0x1c] -> misaligned store!
    CHECK(VerifyArm64ECPureLeafSafety(OkCode, 2).Safety == Arm64ECPureLeafSafety::PureSinglePtrX0);
    CHECK(VerifyArm64ECPureLeafSafety(ReadWide, 2).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
    CHECK(VerifyArm64ECPureLeafSafety(BadStore, 2).Safety == Arm64ECPureLeafSafety::Unsafe);
  }
  // 9. Extended PureReadOnlyOrAtomic: dereferencing x1 read-only (`ldr w0, [x1, #0x04]; ret`)
  {
    const uint32_t Code[] = {0xB9400420U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(Code, 2).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
  }
  // 10. Extended PureReadOnlyOrAtomic: pointer chasing from x0 or TEB (`ldr x8, [x0]; ldr w0, [x8]; ret`)
  {
    const uint32_t ChaseX0[] = {0xF9400008U, 0xB9400100U, 0xD65F03C0U};
    const uint32_t ChaseTeb[] = {0xF9403248U, 0xB9400100U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(ChaseX0, 3).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
    CHECK(VerifyArm64ECPureLeafSafety(ChaseTeb, 3).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
  }
  // 11. Reject: two stores on same path (`str w1, [x0, #0x08]; str w2, [x0, #0x10]; ret`)
  {
    const uint32_t Code[] = {0xB9000801U, 0xB9001002U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(Code, 3).Safety == Arm64ECPureLeafSafety::Unsafe);
  }
  // 12. Extended PureReadOnlyOrAtomic: clobbering x1 before faulting x0 read (spilled x0..x3 restores x1 cleanly!)
  {
    const uint32_t Code[] = {0x52800021U, 0xB9400400U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(Code, 3).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
  }
  // 13. Reject: provably misaligned atomic (`add x8, x0, #0x02; ldaddal w9, w8, [x8]; ret`)
  {
    const uint32_t Code[] = {0x91000808U, 0xB8E90108U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(Code, 3).Safety == Arm64ECPureLeafSafety::Unsafe);
  }
  // 14. Extended PureReadOnlyOrAtomic: real arm64ec-w64-mingw32-clang -O2 LL/SC AddRef loop (+0x48)
  {
    const uint32_t Code[] = {0x91012008U, 0x885FFD09U, 0x11000520U, 0x8809FD00U, 0x35FFFFA9U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(Code, 6).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
  }
  // 15. Extended PureReadOnlyOrAtomic: register-offset read-only table load (`ldr w0, [x0, x1, lsl #2]; ret`) & LDAPR
  {
    const uint32_t RegOffLoad[] = {0xB8617800U, 0xD65F03C0U};
    const uint32_t LdapRX0[] = {0xB8BFC000U, 0xD65F03C0U}; // ldapr w0, [x0] -> fits [0, 32) single-ptr tier
    const uint32_t LdapRX1[] = {0xB8BFC020U, 0xD65F03C0U}; // ldapr w0, [x1] -> extended read-only tier
    CHECK(VerifyArm64ECPureLeafSafety(RegOffLoad, 2).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
    CHECK(VerifyArm64ECPureLeafSafety(LdapRX0, 2).Safety == Arm64ECPureLeafSafety::PureSinglePtrX0);
    CHECK(VerifyArm64ECPureLeafSafety(LdapRX1, 2).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);
  }
  // 16. Real arm64ec-w64-mingw32-clang -O2 COM methods: PureAlignedWriteX0, PureAlignedWriteX1, 1B STRB, 8B STP w, and 96-insn DAG.
  {
    // com_set_flags: str w1, [x0, #0x4c]; ret -> PureAlignedWriteX0
    const uint32_t SetFlags[] = {0xB9004C01U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(SetFlags, 2).Safety == Arm64ECPureLeafSafety::PureAlignedWriteX0);

    // com_get_cpu_handle: ldr x8, [x0, #0x58]; mov x0, x1; str x8, [x1]; ret -> PureAlignedWriteX1
    const uint32_t GetCpuHandle[] = {0xF9402C08U, 0xAA0103E0U, 0xF9000028U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(GetCpuHandle, 4).Safety == Arm64ECPureLeafSafety::PureAlignedWriteX1);

    // 1-byte store to unknown/pointer-chased base never straddles a page -> PureReadOnlyOrAtomic
    const uint32_t StrbChase[] = {0xF9403008U, 0x39000101U, 0xD65F03C0U}; // ldr x8, [x0, #0x60]; strb w1, [x8]; ret
    CHECK(VerifyArm64ECPureLeafSafety(StrbChase, 3).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);

    // 8-byte aligned STP of two 32-bit regs to x0 + 0x40 -> PureAlignedWriteX0 (single 8B atomic-aligned span)
    const uint32_t StpW[] = {0x29080C02U, 0xD65F03C0U}; // stp w2, w3, [x0, #0x40]; ret
    CHECK(VerifyArm64ECPureLeafSafety(StpW, 2).Safety == Arm64ECPureLeafSafety::PureAlignedWriteX0);

    // 96-insn read-only DAG (> 64, <= 128) accepted as PureReadOnlyOrAtomic; 129-insn leaf rejected.
    std::vector<uint32_t> LongDag(96, 0xD503201FU); // nops
    LongDag[0] = 0xF9402800U;                       // ldr x0, [x0, #0x50]
    LongDag.back() = 0xD65F03C0U;                   // ret
    CHECK(VerifyArm64ECPureLeafSafety(LongDag.data(), LongDag.size()).Safety == Arm64ECPureLeafSafety::PureReadOnlyOrAtomic);

    std::vector<uint32_t> TooLong(129, 0xD503201FU);
    TooLong.back() = 0xD65F03C0U;
    CHECK(VerifyArm64ECPureLeafSafety(TooLong.data(), TooLong.size()).Safety == Arm64ECPureLeafSafety::Unsafe);
  }
  // 17. Adversarial negatives: MUST all stay Unsafe.
  {
    // 16-byte STP x2, x3, [x0, #0x40] can straddle a 4 KB page even when x0 is 8-byte aligned!
    const uint32_t StpX[] = {0xA9040C02U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(StpX, 2).Safety == Arm64ECPureLeafSafety::Unsafe);

    // Memory load AFTER a store on extended tier (post-write fault would double-commit!)
    const uint32_t LoadAfterStore[] = {0xB9004001U, 0xB9404800U, 0xD65F03C0U}; // str w1, [x0, #0x40]; ldr w0, [x0, #0x48]; ret
    CHECK(VerifyArm64ECPureLeafSafety(LoadAfterStore, 3).Safety == Arm64ECPureLeafSafety::Unsafe);

    // 4-byte store to pointer-chased base (unknown runtime alignment)
    const uint32_t ChaseStore4B[] = {0xF9402008U, 0xB9000101U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(ChaseStore4B, 3).Safety == Arm64ECPureLeafSafety::Unsafe);

    // 4-byte register-offset store
    const uint32_t RegOffStore4B[] = {0xB8217802U, 0xD65F03C0U}; // str w2, [x0, x1, lsl #2]; ret
    CHECK(VerifyArm64ECPureLeafSafety(RegOffStore4B, 2).Safety == Arm64ECPureLeafSafety::Unsafe);

    // Dual X0Const + X1Const aligned write diamond (cannot guard both x0 and x1 in a single tier)
    const uint32_t DualX0X1[] = {
      0x34000062U, // cbz w2, +3 (idx 3)
      0xB9004003U, // str w3, [x0, #0x40]
      0xD65F03C0U, // ret
      0xB9004023U, // str w3, [x1, #0x40]
      0xD65F03C0U, // ret
    };
    CHECK(VerifyArm64ECPureLeafSafety(DualX0X1, 5).Safety == Arm64ECPureLeafSafety::Unsafe);

    // Unallocated LSE atomic (opc > 8)
    const uint32_t BadLse[] = {0xB8E9A108U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(BadLse, 2).Safety == Arm64ECPureLeafSafety::Unsafe);

    // Non-LL/SC backward loop (`subs w0, w0, #1; b.ne -4; ret`)
    const uint32_t PlainLoop[] = {0x71000400U, 0x54FFFFE1U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(PlainLoop, 3).Safety == Arm64ECPureLeafSafety::Unsafe);

    // LL/SC loop modifying Rn (`add x8, x8, #4` inside loop)
    const uint32_t MutateRnLoop[] = {0x91012008U, 0x885FFD09U, 0x91001108U, 0x8809FD00U, 0x35FFFFA9U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(MutateRnLoop, 6).Safety == Arm64ECPureLeafSafety::Unsafe);

    // LL/SC loop with interior memory load
    const uint32_t InteriorLoadLoop[] = {0x91012008U, 0x885FFD09U, 0xB940000AU, 0x8809FD0AU, 0x35FFFFA9U, 0xD65F03C0U};
    CHECK(VerifyArm64ECPureLeafSafety(InteriorLoadLoop, 6).Safety == Arm64ECPureLeafSafety::Unsafe);

    // External branch jumping into LL/SC loop interior
    const uint32_t MidEntryLoop[] = {
      0x34000062U, // cbz w2, +3 (lands on add w0 inside loop!)
      0x91012008U, // add x8, x0, #0x48
      0x885FFD09U, // ldaxr w9, [x8]
      0x11000520U, // add w0, w9, #1
      0x8809FD00U, // stlxr w9, w0, [x8]
      0x35FFFFA9U, // cbnz w9, -12
      0xD65F03C0U, // ret
    };
    CHECK(VerifyArm64ECPureLeafSafety(MidEntryLoop, 7).Safety == Arm64ECPureLeafSafety::Unsafe);

    // Adversarial LL/SC loop that modifies x1 AFTER an early-exit branch to `str x9, [x1]`:
    // pre-widening LoopClobberMask at Header must widen x1 to Unknown before the early exit!
    const uint32_t ClobberBeforeEarlyExit[] = {
      0x885FFC09U, // 0: ldaxr w9, [x0]
      0x350000C9U, // 1: cbnz w9, +6 (idx 7)
      0x91000421U, // 2: add x1, x1, #1 (misaligns x1 on retry iteration!)
      0x880AFC02U, // 3: stlxr w10, w2, [x0]
      0x35FFFF8AU, // 4: cbnz w10, -16 (idx 0)
      0xD65F03C0U, // 5: ret
      0xD503201FU, // 6: nop
      0xF9000029U, // 7: str x9, [x1]  <-- MUST be rejected because x1 is widened at Header!
      0xD65F03C0U, // 8: ret
    };
    CHECK(VerifyArm64ECPureLeafSafety(ClobberBeforeEarlyExit, 9).Safety == Arm64ECPureLeafSafety::Unsafe);
  }
}

#ifdef VIXL_SIMULATOR
namespace {
struct alignas(64) MockCpuArea {
  uint8_t InSimulation {};       // +0x00
  uint8_t Pad0[7] {};            // +0x01
  uint64_t EmulatorStackBase {}; // +0x08
  uint64_t Pad1[4] {};           // +0x10..0x2f
  uint64_t EmulatorData0 {};     // +0x30 (CpuStateFrame*)
};
static_assert(offsetof(MockCpuArea, InSimulation) == 0x0);
static_assert(offsetof(MockCpuArea, EmulatorStackBase) == 0x8);
static_assert(offsetof(MockCpuArea, EmulatorData0) == 0x30);

struct alignas(64) MockStateFrame {
  uint8_t Pad0[0xB0] {};
  uint64_t CallRetSP {}; // +0xB0
  uint8_t Pad1[0x530 - 0xB8] {};
  uint32_t SuspendDoorbell {}; // +0x530
  uint8_t AFPActive {};        // +0x534
  uint8_t Pad2[3] {};
  uint64_t StateRIP {};           // +0x538
  uint64_t ExitFunctionEC {};     // +0x540
  uint64_t DispatcherLoopTop {};  // +0x548
  uint64_t ExitFunctionECRet {};  // +0x550
  uint64_t DirectCallLeaf1Arg {}; // +0x558
};
static_assert(offsetof(MockStateFrame, CallRetSP) == 0xB0);
static_assert(offsetof(MockStateFrame, SuspendDoorbell) == 0x530);
static_assert(offsetof(MockStateFrame, AFPActive) == 0x534);

struct alignas(64) MockEC_TEB {
  uint8_t Pad[0x1788] {};
  uint64_t ChpeV2CpuAreaInfo {}; // +0x1788
};
static_assert(offsetof(MockEC_TEB, ChpeV2CpuAreaInfo) == 0x1788);

class CountingECSimulator final : public vixl::aarch64::Simulator {
public:
  explicit CountingECSimulator(vixl::aarch64::Decoder* Decoder)
    : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
    DisableGCSCheck();
  }

  uint64_t ExecutedInsns {};
  uint64_t IndirectBranches {};
  uint64_t FpcrWrites {};
  uint64_t SimulatedFPCR {};
  bool SawAFPActiveClearedBeforeInSimZero {true};
  uint64_t WatchAreaAddr {};
  uint64_t WatchStateAddr {};

  void ResetCounters() {
    ExecutedInsns = 0;
    IndirectBranches = 0;
    FpcrWrites = 0;
    SawAFPActiveClearedBeforeInSimZero = true;
  }

  void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
    const uint32_t Bits = instr->GetInstructionBits();
    ++ExecutedInsns;

    // Count indirect branches: BR (0xD61F0000), BLR (0xD63F0000), RET (0xD65F0000)
    if ((Bits & 0xFFFFFC1FU) == 0xD61F0000U || (Bits & 0xFFFFFC1FU) == 0xD63F0000U || (Bits & 0xFFFFFC1FU) == 0xD65F0000U) {
      ++IndirectBranches;
    }

    // Intercept mrs xRt, fpcr (0xD53B4400 | Rt) and msr fpcr, xRt (0xD51B4400 | Rt)
    // so we can verify exact AFP bit masking (bits 2:1 cleared, bit 0 + rounding preserved).
    if ((Bits & 0xFFFFFFE0U) == 0xD53B4400U) {
      WriteXRegister(Bits & 0x1FU, SimulatedFPCR);
      return;
    }
    if ((Bits & 0xFFFFFFE0U) == 0xD51B4400U) {
      SimulatedFPCR = ReadXRegister(Bits & 0x1FU);
      ++FpcrWrites;
      return;
    }

    // Check AFP -> InSimulation ordering when `strb wzr, [xBase, #0]` clears InSimulation.
    if (WatchAreaAddr != 0 && WatchStateAddr != 0 && (Bits & 0xFFFFFC1FU) == 0x3900001FU) {
      const uint32_t Rn = (Bits >> 5U) & 0x1FU;
      if (ReadXRegister(Rn) == WatchAreaAddr) {
        const auto* St = reinterpret_cast<const MockStateFrame*>(WatchStateAddr);
        if (St->AFPActive != 0 || (SimulatedFPCR & 6ULL) != 0) {
          SawAFPActiveClearedBeforeInSimZero = false;
        }
      }
    }

    vixl::aarch64::Simulator::Visit(metadata, instr);
  }
};

struct FusedBoundaryHarness {
  static constexpr size_t CodeBufSize = 32768;
  static constexpr uint64_t GuestReturnRIP = 0x0000'7FF6'2233'4455ULL;

  enum class Outcome : uint64_t {
    None = 0,
    FastReturnHit = 1,
    SuspendPoint = 2,
    SuspendResumePoint = 3,
    CheckTargetEC = 4,
    ExitFuncECReturnSlow = 5,
    ExitReturnToECFast = 6,
  };

  uint8_t* CodeBuf {};
  uint64_t SentinelFastReturnHit {};
  uint64_t SentinelSuspendPoint {};
  uint64_t SentinelSuspendResumePoint {};
  uint64_t SentinelCheckTargetEC {};
  uint64_t SentinelExitFuncECReturnSlow {};
  uint64_t SentinelExitReturnToECFast {};
  uint64_t FusedFastReturnPC {};
  std::array<uint64_t, 10> FusedStubPC {};
  uint64_t InlineExitReturnToECPC {};
  uint64_t OldExitReturnToECPC {};
  uint64_t OldExitFuncECReturnPC {};
  uint64_t BaselineFfsInt4PC {};
  uint64_t BaselineFfsInt6PC {};
  uint64_t BaselineFfsInt8PC {};
  uint64_t ElidedFfsInt4PC {};
  uint64_t ElidedFfsInt6PC {};
  uint64_t ElidedFfsInt8PC {};
  uint64_t ElidedFfsAutoLeafPC {};
  uint64_t NativeTargetSumArgsPC {};
  uint64_t NativeTargetFiberSwapPC {};
  uint64_t NativeTargetAddRefPC {};
  uint64_t DirectCallLeaf1ArgPC {};

  MockStateFrame Frame {};
  MockStateFrame FiberFrame {};
  MockCpuArea CpuArea {};
  MockEC_TEB Teb {};
  std::array<uint64_t, 64> GuestStack {};
  std::array<uint64_t, 64> EmuStack {};
  std::array<uint64_t, 32> CallRetStack {};
  std::array<uint64_t, 32> FiberCallRetStack {};
  uint32_t RetToEntryFlag {1};
  uint64_t DispatchRetGotSlot {};
  uint64_t ObservedArgs[8] {};
  struct alignas(64) MockComObject {
    uint64_t Vtbl {};
    uint64_t Pad {};
    uint32_t RefCount {1}; // +0x10
    uint32_t Flags {};
  } ComObj {};

  FusedBoundaryHarness() {
    CodeBuf = static_cast<uint8_t*>(mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    ARMEmitter::Emitter Emit(CodeBuf, CodeBufSize);
    using namespace ARMEmitter;
    const auto Align16 = [&]() {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
    };
    const auto EmitBranchTo = [&](uint64_t TargetPC) {
      const int64_t Diff = static_cast<int64_t>(TargetPC) - Emit.GetCursorAddress<int64_t>();
      Emit.b(static_cast<uint32_t>(Diff >> 2));
    };
    const auto EmitSentinel = [&](Outcome Out) -> uint64_t {
      Align16();
      const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
      Emit.movz(Size::i64Bit, Reg::r20, static_cast<uint16_t>(Out));
      Emit.br(XReg::x21); // Return directly to VIXL end-of-simulation PC
      return PC;
    };

    SentinelFastReturnHit = EmitSentinel(Outcome::FastReturnHit);
    SentinelSuspendPoint = EmitSentinel(Outcome::SuspendPoint);
    SentinelSuspendResumePoint = EmitSentinel(Outcome::SuspendResumePoint);
    SentinelCheckTargetEC = EmitSentinel(Outcome::CheckTargetEC);
    SentinelExitFuncECReturnSlow = EmitSentinel(Outcome::ExitFuncECReturnSlow);
    SentinelExitReturnToECFast = EmitSentinel(Outcome::ExitReturnToECFast);

    // Emit native callee #1: saves x0..x7 into ObservedArgs, clobbers q6..q15 & x28, returns sum(x0..x7) in x0.
    Align16();
    NativeTargetSumArgsPC = Emit.GetCursorAddress<uint64_t>();
    {
      const uint64_t ObsAddr = reinterpret_cast<uint64_t>(ObservedArgs);
      Emit.movz(Size::i64Bit, Reg::r10, static_cast<uint16_t>(ObsAddr & 0xFFFF));
      Emit.movk(Size::i64Bit, Reg::r10, static_cast<uint16_t>((ObsAddr >> 16) & 0xFFFF), 16);
      Emit.movk(Size::i64Bit, Reg::r10, static_cast<uint16_t>((ObsAddr >> 32) & 0xFFFF), 32);
      Emit.movk(Size::i64Bit, Reg::r10, static_cast<uint16_t>((ObsAddr >> 48) & 0xFFFF), 48);
      Emit.stp<IndexType::OFFSET>(XReg::x0, XReg::x1, XReg::x10, 0);
      Emit.stp<IndexType::OFFSET>(XReg::x2, XReg::x3, XReg::x10, 16);
      Emit.stp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x10, 32);
      Emit.stp<IndexType::OFFSET>(XReg::x6, XReg::x7, XReg::x10, 48);
      // Clobber q6..q15 and x28 to prove fused bridge preserves q6..q15 and reloads STATE from TEB.
      Emit.movi(SubRegSize::i8Bit, VReg::v6.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v7.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v8.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v9.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v10.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v11.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v12.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v13.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v14.Q(), 0xFF);
      Emit.movi(SubRegSize::i8Bit, VReg::v15.Q(), 0xFF);
      Emit.movz(Size::i64Bit, Reg::r28, 0xDEAD);
      Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r1);
      Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r2);
      Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r3);
      Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r4);
      Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r5);
      Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r6);
      Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r7);
      Emit.ret();
    }

    // Emit native callee #2: simulates SwitchToFiber by updating TEB->ChpeV2CpuAreaInfo->EmulatorData[0] = &FiberFrame.
    Align16();
    NativeTargetFiberSwapPC = Emit.GetCursorAddress<uint64_t>();
    {
      const uint64_t FiberAddr = reinterpret_cast<uint64_t>(&FiberFrame);
      Emit.ldr(XReg::x10, XReg::x18, 0x1788);
      Emit.movz(Size::i64Bit, Reg::r11, static_cast<uint16_t>(FiberAddr & 0xFFFF));
      Emit.movk(Size::i64Bit, Reg::r11, static_cast<uint16_t>((FiberAddr >> 16) & 0xFFFF), 16);
      Emit.movk(Size::i64Bit, Reg::r11, static_cast<uint16_t>((FiberAddr >> 32) & 0xFFFF), 32);
      Emit.movk(Size::i64Bit, Reg::r11, static_cast<uint16_t>((FiberAddr >> 48) & 0xFFFF), 48);
      Emit.str(XReg::x11, XReg::x10, 0x30);
      Emit.movz(Size::i64Bit, Reg::r28, 0xBEEF);
      Emit.movz(Size::i64Bit, Reg::r0, 0x77);
      Emit.ret();
    }

    // Emit native callee #3: exact #d3d12_device_factory_AddRef machine code (5 instructions).
    Align16();
    NativeTargetAddRefPC = Emit.GetCursorAddress<uint64_t>();
    Emit.dc32(0x91004008U); // add x8, x0, #0x10
    Emit.dc32(0x52800029U); // mov w9, #1
    Emit.dc32(0xB8E90108U); // ldaddal w9, w8, [x8]
    Emit.dc32(0x11000500U); // add w0, w8, #1
    Emit.dc32(0xD65F03C0U); // ret

    // Emit DirectCallECLeaf1Arg from real FEXCore Arm64ECFastLeaves.h.
    {
      const FEXCore::CPU::Arm64ECFastLeafOffsets Offsets {
        .SuspendDoorbell = offsetof(MockStateFrame, SuspendDoorbell),
        .CallRetSP = offsetof(MockStateFrame, CallRetSP),
        .StateRIP = offsetof(MockStateFrame, StateRIP),
        .ExitFunctionEC = offsetof(MockStateFrame, ExitFunctionEC),
        .DispatcherLoopTop = offsetof(MockStateFrame, DispatcherLoopTop),
        .WineQpcArm64Info = 0,
      };
      const auto LeafAddrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, Offsets, /*SupportsAtomics=*/true);
      DirectCallLeaf1ArgPC = LeafAddrs.DirectCallECLeaf1Arg;
    }

    // Emit ExitFunctionECFusedFastReturn matching Module.S instruction-for-instruction.
    Align16();
    FusedFastReturnPC = Emit.GetCursorAddress<uint64_t>();
    BiDirectionalLabel l_FusedFastReturn;
    ForwardLabel l_FusedRetSlow;
    (void)Emit.Bind(&l_FusedFastReturn);
    Emit.ldr(XReg::x15, XReg::x18, 0x1788);
    (void)Emit.cbz(Size::i64Bit, Reg::r15, &l_FusedRetSlow);
    Emit.ldr(XReg::x16, XReg::x15, 0x30);
    Emit.ldr(XReg::x10, XReg::x15, 0x8);
    (void)Emit.cbz(Size::i64Bit, Reg::r16, &l_FusedRetSlow);
    Emit.ldr(XReg::x17, XReg::x16, 0xB0);
    Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x17, 0);
    Emit.sub(Size::i64Bit, Reg::r11, Reg::r11, Reg::r30);
    (void)Emit.cbnz(Size::i64Bit, Reg::r11, &l_FusedRetSlow);
    (void)Emit.cbz(Size::i64Bit, Reg::r12, &l_FusedRetSlow);
    Emit.movz(Size::i32Bit, Reg::r11, 1);
    Emit.strb(WReg::w11, XReg::x15, 0);
    Emit.mov(XReg::x28, XReg::x16);
    Emit.add(Size::i64Bit, Reg::r23, Reg::rsp, 0);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r10, 0);
    Emit.mov(XReg::x10, XReg::x30);
    Emit.add(Size::i64Bit, Reg::r17, Reg::r17, 0x10);
    Emit.ret(XReg::x12);
    (void)Emit.Bind(&l_FusedRetSlow);
    Emit.mov(XReg::x9, XReg::x30);
    EmitBranchTo(SentinelCheckTargetEC);

    // Emit all 10 ExitFunctionECFused_<Kind> stubs matching Module.S instruction-for-instruction.
    for (size_t Idx = 0; Idx < 10; ++Idx) {
      const uint32_t Arity = 4U + static_cast<uint32_t>(Idx / 2U);
      const bool CopyRet = (Idx & 1U) != 0;
      Align16();
      FusedStubPC[Idx] = Emit.GetCursorAddress<uint64_t>();
      ForwardLabel l_NoAFP;
      Emit.ldrb(WReg::w17, XReg::x28, 0x534);
      Emit.ldr(XReg::x16, XReg::x18, 0x1788);
      (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
      Emit.mrs(Reg::r17, SystemRegister::FPCR);
      Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
      Emit.msr(SystemRegister::FPCR, Reg::r17);
      Emit.strb(WReg::zr, XReg::x28, 0x534);
      (void)Emit.Bind(&l_NoAFP);
      Emit.strb(WReg::zr, XReg::x16, 0);
      Emit.ldr(WReg::w17, XReg::x28, 0x530);
      {
        ForwardLabel l_NoSusp;
        (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoSusp);
        EmitBranchTo(SentinelSuspendPoint);
        (void)Emit.Bind(&l_NoSusp);
      }
      Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
      {
        ForwardLabel l_Aligned;
        (void)Emit.tbnz(Reg::r4, 3, &l_Aligned);
        EmitBranchTo(SentinelSuspendResumePoint);
        (void)Emit.Bind(&l_Aligned);
      }
      Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
      Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);

      // Exact `.seh_proc` body matching Module.S:
      Emit.dc32(0xADBA9FE6U); // stp q6,  q7,  [sp, #-176]!
      Emit.dc32(0xAD0127E8U); // stp q8,  q9,  [sp, #32]
      Emit.dc32(0xAD022FEAU); // stp q10, q11, [sp, #64]
      Emit.dc32(0xAD0337ECU); // stp q12, q13, [sp, #96]
      Emit.dc32(0xAD043FEEU); // stp q14, q15, [sp, #128]
      Emit.dc32(0xA90A7BFDU); // stp x29, x30, [sp, #160]
      Emit.dc32(0x910283FDU); // add x29, sp, #160
      if (Arity == 5) {
        Emit.ldr(XReg::x4, XReg::x4, 0x20);
      } else if (Arity == 6) {
        Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
      } else if (Arity == 7) {
        Emit.ldr(XReg::x6, XReg::x4, 0x30);
        Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
      } else if (Arity == 8) {
        Emit.ldp<IndexType::OFFSET>(XReg::x6, XReg::x7, XReg::x4, 0x30);
        Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
      }
      Emit.blr(XReg::x9);
      if (CopyRet) {
        Emit.mov(XReg::x8, XReg::x0);
      }
      Emit.dc32(0xA94A7BFDU); // ldp x29, x30, [sp, #160]
      Emit.dc32(0xAD443FEEU); // ldp q14, q15, [sp, #128]
      Emit.dc32(0xAD4337ECU); // ldp q12, q13, [sp, #96]
      Emit.dc32(0xAD422FEAU); // ldp q10, q11, [sp, #64]
      Emit.dc32(0xAD4127E8U); // ldp q8,  q9,  [sp, #32]
      Emit.dc32(0xACC59FE6U); // ldp q6,  q7,  [sp], #176
      (void)Emit.b(&l_FusedFastReturn);
    }

    // Emit Old ExitFunctionECReturn + Old l_ExitReturnToEC + New inlined l_ExitReturnToEC (LazyAFP)
    Align16();
    OldExitFuncECReturnPC = Emit.GetCursorAddress<uint64_t>();
    {
      ForwardLabel l_NoAFP;
      Emit.ldrb(WReg::w17, XReg::x28, 0x534);
      Emit.ldr(XReg::x16, XReg::x18, 0x1788);
      (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
      Emit.mrs(Reg::r17, SystemRegister::FPCR);
      Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
      Emit.msr(SystemRegister::FPCR, Reg::r17);
      Emit.strb(WReg::zr, XReg::x28, 0x534);
      (void)Emit.Bind(&l_NoAFP);
      Emit.strb(WReg::zr, XReg::x16, 0);
      Emit.ldr(WReg::w17, XReg::x28, 0x530);
      ForwardLabel l_NoSusp;
      (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoSusp);
      EmitBranchTo(SentinelSuspendPoint);
      (void)Emit.Bind(&l_NoSusp);
      Emit.ret(XReg::x9);
    }

    Align16();
    OldExitReturnToECPC = Emit.GetCursorAddress<uint64_t>();
    Emit.mov(XReg::x9, XReg::x10);
    Emit.str(XReg::x17, XReg::x28, 0xB0);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r23, 0);
    Emit.ldr(XReg::x11, XReg::x28, offsetof(MockStateFrame, ExitFunctionECRet));
    Emit.br(XReg::x11);

    Align16();
    InlineExitReturnToECPC = Emit.GetCursorAddress<uint64_t>();
    {
      ForwardLabel l_Cold;
      Emit.mov(XReg::x9, XReg::x10);
      Emit.str(XReg::x17, XReg::x28, 0xB0);
      Emit.add(Size::i64Bit, Reg::rsp, Reg::r23, 0);
      Emit.ldrb(WReg::w12, XReg::x28, 0x534);
      Emit.ldr(XReg::x11, XReg::x18, 0x1788);
      (void)Emit.cbnz(Size::i32Bit, Reg::r12, &l_Cold);
      Emit.strb(WReg::zr, XReg::x11, 0);
      Emit.ldr(WReg::w12, XReg::x28, 0x530);
      (void)Emit.cbnz(Size::i32Bit, Reg::r12, &l_Cold);
      Emit.ret(XReg::x9);
      (void)Emit.Bind(&l_Cold);
      Emit.ldr(XReg::x11, XReg::x28, offsetof(MockStateFrame, ExitFunctionECRet));
      Emit.br(XReg::x11);
    }

    // Emit Baseline path (origin/main: 16-insn FFS + 11-insn ExitFunctionECDirect + $ientry_thunk + 22-insn RetToEntryThunk)
    // and Optimized elided FFS wrappers for accurate instruction-count microbenchmarking.
    Align16();
    const uint64_t RetToEntryPC = Emit.GetCursorAddress<uint64_t>();
    {
      ForwardLabel l_Miss;
      Emit.mov(XReg::x9, XReg::x30);
      Emit.ldr(XReg::x15, XReg::x18, 0x1788);
      // 2-insn global flag load (`adrp + ldr`) matching Module.S RetToEntryThunk:
      const uint64_t FlagAddr = reinterpret_cast<uint64_t>(&RetToEntryFlag);
      Emit.ldr(XReg::x10, XReg::x15, 0x30); // placeholder slot
      // Actually load from real RetToEntryFlag via absolute in x10? To keep exact 2 insns (`adrp+ldr`),
      // place RetToEntryFlag in CodeBuf? Even simpler: 1 `adr` + 1 `ldr w10, [x10]` = exact 2 insns!
      // Rewind the placeholder and emit `adr x10, #flag; ldr w10, [x10]; cbz w10, miss`:
      Emit.SetCursorOffset(Emit.GetCursorOffset() - 4);
      ForwardLabel l_FlagWord;
      ForwardLabel l_AfterFlagWord;
      (void)Emit.adr(XReg::x10, &l_FlagWord);
      Emit.ldr(WReg::w10, XReg::x10, 0);
      (void)Emit.cbz(Size::i32Bit, Reg::r10, &l_Miss);
      (void)Emit.cbz(Size::i64Bit, Reg::r15, &l_Miss);
      Emit.ldr(XReg::x16, XReg::x15, 0x30);
      Emit.ldr(XReg::x10, XReg::x15, 0x8);
      (void)Emit.cbz(Size::i64Bit, Reg::r16, &l_Miss);
      Emit.ldr(XReg::x17, XReg::x16, 0xB0);
      Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x17, 0);
      Emit.sub(Size::i64Bit, Reg::r11, Reg::r11, Reg::r9);
      (void)Emit.cbnz(Size::i64Bit, Reg::r11, &l_Miss);
      (void)Emit.cbz(Size::i64Bit, Reg::r12, &l_Miss);
      Emit.movz(Size::i32Bit, Reg::r11, 1);
      Emit.strb(WReg::w11, XReg::x15, 0);
      Emit.mov(XReg::x28, XReg::x16);
      Emit.add(Size::i64Bit, Reg::r23, Reg::rsp, 0);
      Emit.add(Size::i64Bit, Reg::rsp, Reg::r10, 0);
      Emit.mov(XReg::x10, XReg::x9);
      Emit.add(Size::i64Bit, Reg::r17, Reg::r17, 0x10);
      Emit.ret(XReg::x12);
      (void)Emit.Bind(&l_Miss);
      EmitBranchTo(SentinelCheckTargetEC);
      (void)Emit.Bind(&l_FlagWord);
      Emit.dc32(1);
      (void)FlagAddr;
      (void)l_AfterFlagWord;
    }

    // Reserve a GOT slot inside CodeBuf holding RetToEntryPC so `adr`+`ldr` takes exact 2 insns like `adrp`+`ldr`.
    Align16();
    const uint64_t GotSlotInBuf = Emit.GetCursorAddress<uint64_t>();
    Emit.dc64(RetToEntryPC);
    DispatchRetGotSlot = GotSlotInBuf;

    auto EmitBaselineEntryThunk = [&](uint32_t Arity) -> uint64_t {
      Align16();
      const uint64_t ThunkPC = Emit.GetCursorAddress<uint64_t>();
      Emit.dc32(0xADBA9FE6U);
      Emit.dc32(0xAD0127E8U);
      Emit.dc32(0xAD022FEAU);
      Emit.dc32(0xAD0337ECU);
      Emit.dc32(0xAD043FEEU);
      Emit.dc32(0xA90A7BFDU);
      Emit.dc32(0x910283FDU);
      if (Arity == 6) {
        Emit.dc32(EncodeLdpSImm64(8, 5, 4, 0x20));
        Emit.dc32(EncodeMovReg64(4, 8));
      } else if (Arity == 8) {
        Emit.dc32(EncodeLdpSImm64(8, 5, 4, 0x20));
        Emit.dc32(EncodeLdpSImm64(6, 7, 4, 0x30));
        Emit.dc32(EncodeMovReg64(4, 8));
      }
      Emit.blr(XReg::x9);
      // 2-insn GOT load (`adrp`+`ldr`, modeled as `adr`+`ldr` to GotSlotInBuf) + `mov x8, x0`
      const int64_t GotRel = static_cast<int64_t>(GotSlotInBuf) - Emit.GetCursorAddress<int64_t>();
      Emit.dc32(0x10000001U | ((static_cast<uint32_t>(GotRel) & 3U) << 29U) | (((static_cast<uint32_t>(GotRel >> 2) & 0x7FFFFU)) << 5U));
      Emit.mov(XReg::x8, XReg::x0);
      Emit.ldr(XReg::x1, XReg::x1, 0);
      Emit.dc32(0xA94A7BFDU);
      Emit.dc32(0xAD443FEEU);
      Emit.dc32(0xAD4337ECU);
      Emit.dc32(0xAD422FEAU);
      Emit.dc32(0xAD4127E8U);
      Emit.dc32(0xACC59FE6U);
      Emit.br(XReg::x1);
      return ThunkPC;
    };

    const uint64_t ThunkInt4PC = EmitBaselineEntryThunk(4);
    const uint64_t ThunkInt6PC = EmitBaselineEntryThunk(6);
    const uint64_t ThunkInt8PC = EmitBaselineEntryThunk(8);

    Align16();
    const uint64_t ExitFuncECDirectPC = Emit.GetCursorAddress<uint64_t>();
    {
      ForwardLabel l_NoAFP;
      Emit.ldrb(WReg::w17, XReg::x28, 0x534);
      Emit.ldr(XReg::x16, XReg::x18, 0x1788);
      (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
      Emit.mrs(Reg::r17, SystemRegister::FPCR);
      Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
      Emit.msr(SystemRegister::FPCR, Reg::r17);
      Emit.strb(WReg::zr, XReg::x28, 0x534);
      (void)Emit.Bind(&l_NoAFP);
      Emit.strb(WReg::zr, XReg::x16, 0);
      Emit.ldr(WReg::w17, XReg::x28, 0x530);
      ForwardLabel l_NoSusp;
      (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoSusp);
      EmitBranchTo(SentinelSuspendPoint);
      (void)Emit.Bind(&l_NoSusp);
      Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
      Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
      Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
      Emit.br(XReg::x10);
    }

    auto EmitBaselineFfs = [&](uint64_t NativeTarget, uint64_t ThunkTarget) -> uint64_t {
      Align16();
      const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
      // Exact 16-insn baseline .hexpthk FFS JIT block on origin/main:
      // 2 insns: SuspendDoorbell check
      ForwardLabel l_NoSusp;
      Emit.ldr(WReg::w10, XReg::x28, 0x530);
      (void)Emit.cbz(Size::i32Bit, Reg::r10, &l_NoSusp);
      EmitBranchTo(SentinelSuspendPoint);
      (void)Emit.Bind(&l_NoSusp);
      // 6 insns: mov rax, rsp; mov [rax+0x20], rbx; push rbp; pop rbp
      Emit.mov(XReg::x8, XReg::x23);
      Emit.str(XReg::x27, XReg::x8, 0x20);
      Emit.sub(Size::i64Bit, Reg::r10, Reg::r23, 8);
      Emit.str(XReg::x29, XReg::x10, 0);
      Emit.ldr(XReg::x29, XReg::x10, 0);
      Emit.add(Size::i64Bit, Reg::r23, Reg::r10, 8);
      // 8 insns: ExitFunctionECDirect setup (callret_sp, sp, 2-insn PC-rel x9, 2-insn x10 delta, ldr, br)
      Emit.str(XReg::x17, XReg::x28, 0xB0);
      Emit.add(Size::i64Bit, Reg::rsp, Reg::r23, 0);
      // 2-insn native RIP move (`adrp+add`, modeled here with `adr` + `nop` for exact 2-insn count)
      const int64_t RelTarget = static_cast<int64_t>(NativeTarget) - Emit.GetCursorAddress<int64_t>();
      Emit.dc32(0x10000009U | ((static_cast<uint32_t>(RelTarget) & 3U) << 29U) | (((static_cast<uint32_t>(RelTarget >> 2) & 0x7FFFFU)) << 5U));
      Emit.nop();
      // 2-insn x10 = ThunkTarget (`add + add`, modeled via `adr` + `nop` for exact 2-insn count)
      const int64_t RelThunk = static_cast<int64_t>(ThunkTarget) - Emit.GetCursorAddress<int64_t>();
      Emit.dc32(0x1000000AU | ((static_cast<uint32_t>(RelThunk) & 3U) << 29U) | (((static_cast<uint32_t>(RelThunk >> 2) & 0x7FFFFU)) << 5U));
      Emit.nop();
      Emit.ldr(XReg::x11, XReg::x28, offsetof(MockStateFrame, ExitFunctionEC));
      Emit.br(XReg::x11);
      return PC;
    };

    auto EmitElidedFfsFused = [&](uint64_t NativeTarget, uint64_t FusedPC) -> uint64_t {
      Align16();
      const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
      // Exact 6-insn elided .hexpthk FFS JIT block (0 SuspendDoorbell, 0 hotpatch shim, 0 x10 delta):
      Emit.str(XReg::x17, XReg::x28, 0xB0);
      Emit.add(Size::i64Bit, Reg::rsp, Reg::r23, 0);
      const int64_t RelTarget = static_cast<int64_t>(NativeTarget) - Emit.GetCursorAddress<int64_t>();
      Emit.dc32(0x10000009U | ((static_cast<uint32_t>(RelTarget) & 3U) << 29U) | (((static_cast<uint32_t>(RelTarget >> 2) & 0x7FFFFU)) << 5U));
      Emit.nop();
      const int64_t RelStub = static_cast<int64_t>(FusedPC) - Emit.GetCursorAddress<int64_t>();
      Emit.dc32(0x1000000BU | ((static_cast<uint32_t>(RelStub) & 3U) << 29U) | (((static_cast<uint32_t>(RelStub >> 2) & 0x7FFFFU)) << 5U));
      Emit.br(XReg::x11);
      return PC;
    };

    Frame.ExitFunctionEC = ExitFuncECDirectPC;
    BaselineFfsInt4PC = EmitBaselineFfs(NativeTargetSumArgsPC, ThunkInt4PC);
    BaselineFfsInt6PC = EmitBaselineFfs(NativeTargetSumArgsPC, ThunkInt6PC);
    BaselineFfsInt8PC = EmitBaselineFfs(NativeTargetSumArgsPC, ThunkInt8PC);
    ElidedFfsInt4PC = EmitElidedFfsFused(NativeTargetSumArgsPC, FusedStubPC[1]);
    ElidedFfsInt6PC = EmitElidedFfsFused(NativeTargetSumArgsPC, FusedStubPC[5]);
    ElidedFfsInt8PC = EmitElidedFfsFused(NativeTargetSumArgsPC, FusedStubPC[9]);

    // Exact 4-insn elided .hexpthk FFS JIT block for auto-discovered DirectCallECLeaf1Arg:
    Align16();
    ElidedFfsAutoLeafPC = Emit.GetCursorAddress<uint64_t>();
    {
      const int64_t RelTarget = static_cast<int64_t>(NativeTargetAddRefPC) - Emit.GetCursorAddress<int64_t>();
      Emit.dc32(0x10000009U | ((static_cast<uint32_t>(RelTarget) & 3U) << 29U) | (((static_cast<uint32_t>(RelTarget >> 2) & 0x7FFFFU)) << 5U));
      Emit.nop();
      Emit.ldr(XReg::x11, XReg::x28, offsetof(MockStateFrame, DirectCallLeaf1Arg));
      Emit.br(XReg::x11);
    }

    Frame.ExitFunctionECRet = OldExitFuncECReturnPC;
    Frame.DirectCallLeaf1Arg = DirectCallLeaf1ArgPC;
  }

  ~FusedBoundaryHarness() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
    }
  }

  void SetupState(CountingECSimulator& Sim, bool AlignedGuestSP = true) {
    CpuArea = {};
    CpuArea.InSimulation = 1;
    CpuArea.EmulatorStackBase = reinterpret_cast<uint64_t>(&EmuStack[EmuStack.size() - 8]);
    CpuArea.EmulatorData0 = reinterpret_cast<uint64_t>(&Frame);
    Teb = {};
    Teb.ChpeV2CpuAreaInfo = reinterpret_cast<uint64_t>(&CpuArea);

    Frame.SuspendDoorbell = 0;
    Frame.AFPActive = 0;
    Frame.StateRIP = 0;
    Frame.ExitFunctionECRet = OldExitFuncECReturnPC;
    Frame.DirectCallLeaf1Arg = DirectCallLeaf1ArgPC;

    CallRetStack.fill(0);
    CallRetStack[8] = GuestReturnRIP;
    CallRetStack[9] = SentinelFastReturnHit;
    Frame.CallRetSP = reinterpret_cast<uint64_t>(&CallRetStack[8]);

    FiberFrame = {};
    FiberCallRetStack.fill(0);
    FiberCallRetStack[8] = GuestReturnRIP;
    FiberCallRetStack[9] = SentinelFastReturnHit;
    FiberFrame.CallRetSP = reinterpret_cast<uint64_t>(&FiberCallRetStack[8]);

    GuestStack.fill(0);
    // Win64 entry SP is 8 mod 16 (after x64 CALL pushed 8-byte GuestReturnRIP).
    // GuestStack is 8-byte aligned; pick an index where address % 16 == 8 (or 0 if misaligned test).
    size_t BaseIdx = 40;
    const bool AddrMod16Is8 = (reinterpret_cast<uintptr_t>(&GuestStack[BaseIdx]) & 0xFU) == 8U;
    if (AlignedGuestSP != AddrMod16Is8) {
      ++BaseIdx;
    }
    GuestStack[BaseIdx + 0] = GuestReturnRIP; // [sp + 0x00] = Return RIP
    GuestStack[BaseIdx + 5] = 0x50005ULL;     // [sp + 0x28] = arg5 ([x4 + 0x20] after pop)
    GuestStack[BaseIdx + 6] = 0x60006ULL;     // [sp + 0x30] = arg6 ([x4 + 0x28] after pop)
    GuestStack[BaseIdx + 7] = 0x70007ULL;     // [sp + 0x38] = arg7 ([x4 + 0x30] after pop)
    GuestStack[BaseIdx + 8] = 0x80008ULL;     // [sp + 0x40] = arg8 ([x4 + 0x38] after pop)

    Sim.ResetState();
    Sim.ResetCounters();
    Sim.SimulatedFPCR = 0x0040'0001ULL; // Rounding=RP (bits 23:22=01) + FIZ (bit 0)
    Sim.WatchAreaAddr = reinterpret_cast<uint64_t>(&CpuArea);
    Sim.WatchStateAddr = reinterpret_cast<uint64_t>(&Frame);

    Sim.WriteXRegister(0, 0x10001ULL);
    Sim.WriteXRegister(1, 0x20002ULL);
    Sim.WriteXRegister(2, 0x30003ULL);
    Sim.WriteXRegister(3, 0x40004ULL);
    Sim.WriteXRegister(4, 0xAAAA'AAAAULL);
    Sim.WriteXRegister(5, 0xBBBB'BBBBULL);
    Sim.WriteXRegister(6, 0xCCCC'CCCCULL);
    Sim.WriteXRegister(7, 0xDDDD'DDDDULL);
    Sim.WriteXRegister(8, 0x1234'5678'9ABC'DEF0ULL); // Sentinel RAX
    Sim.WriteXRegister(17, Frame.CallRetSP);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&Teb));
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, reinterpret_cast<uint64_t>(&GuestStack[BaseIdx]));
    Sim.WriteXRegister(27, 0x7777'8888ULL);
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    Sim.WriteXRegister(29, 0x5555'6666ULL);
    Sim.WriteSp(CpuArea.EmulatorStackBase);

    // Seed distinctive patterns in q6..q15 to verify full 128-bit preservation.
    for (unsigned v = 6; v <= 15; ++v) {
      const uint64_t Lo = 0x1111'0000'0000'0000ULL | (uint64_t {v} << 8) | 1ULL;
      const uint64_t Hi = 0x2222'0000'0000'0000ULL | (uint64_t {v} << 8) | 2ULL;
      vixl::aarch64::Simulator::qreg_t Q {};
      std::memcpy(&Q.val[0], &Lo, sizeof(Lo));
      std::memcpy(&Q.val[8], &Hi, sizeof(Hi));
      Sim.WriteQRegister(v, Q);
    }
  }
};

uint64_t ReadSpU64(const CountingECSimulator& Sim) {
  return static_cast<uint64_t>(Sim.ReadXRegister(31, vixl::aarch64::Reg31IsStackPointer));
}

uint64_t ReadQRegLane64(const CountingECSimulator& Sim, unsigned v, size_t Lane) {
  const auto Q = Sim.ReadQRegister(v);
  uint64_t Val {};
  std::memcpy(&Val, &Q.val[Lane * 8], sizeof(Val));
  return Val;
}
} // namespace

TEST_CASE("Arm64ECFusedEntry - VIXL functional verification of all 10 fused stubs and edge cases") {
  FusedBoundaryHarness H;
  vixl::aarch64::Decoder Dec;
  CountingECSimulator Sim(&Dec);

  // 1. All 10 arity/return-kind combinations (`Void4..Int8`):
  for (size_t Idx = 0; Idx < 10; ++Idx) {
    const uint32_t Arity = 4U + static_cast<uint32_t>(Idx / 2U);
    const bool CopyRet = (Idx & 1U) != 0;

    H.SetupState(Sim);
    const uint64_t EntryGuestSP = Sim.ReadXRegister(23);
    Sim.WriteSp(EntryGuestSP); // Stub entry expects sp = guest RSP
    Sim.WriteXRegister(9, H.NativeTargetSumArgsPC);
    std::memset(H.ObservedArgs, 0, sizeof(H.ObservedArgs));

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.FusedStubPC[Idx]));

    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::FastReturnHit));
    CHECK(H.CpuArea.InSimulation == 1);
    CHECK(Sim.ReadXRegister(28) == reinterpret_cast<uint64_t>(&H.Frame));
    CHECK(Sim.ReadXRegister(23) == EntryGuestSP + 8);
    CHECK(ReadSpU64(Sim) == H.CpuArea.EmulatorStackBase);
    CHECK(Sim.ReadXRegister(17) == reinterpret_cast<uint64_t>(&H.CallRetStack[10]));
    CHECK(Sim.ReadXRegister(10) == FusedBoundaryHarness::GuestReturnRIP);
    CHECK(Sim.ReadXRegister(29) == 0x5555'6666ULL);
    CHECK(H.ObservedArgs[0] == 0x10001ULL);
    CHECK(H.ObservedArgs[1] == 0x20002ULL);
    CHECK(H.ObservedArgs[2] == 0x30003ULL);
    CHECK(H.ObservedArgs[3] == 0x40004ULL);
    if (Arity >= 5) {
      CHECK(H.ObservedArgs[4] == 0x50005ULL);
    }
    if (Arity >= 6) {
      CHECK(H.ObservedArgs[5] == 0x60006ULL);
    }
    if (Arity >= 7) {
      CHECK(H.ObservedArgs[6] == 0x70007ULL);
    }
    if (Arity >= 8) {
      CHECK(H.ObservedArgs[7] == 0x80008ULL);
    }

    uint64_t ExpectedSum = 0;
    for (uint32_t i = 0; i < 8; ++i) {
      ExpectedSum += H.ObservedArgs[i];
    }
    if (CopyRet) {
      CHECK(Sim.ReadXRegister(8) == ExpectedSum);
    } else {
      CHECK(Sim.ReadXRegister(8) == 0x1234'5678'9ABC'DEF0ULL);
    }

    for (unsigned v = 6; v <= 15; ++v) {
      CHECK(ReadQRegLane64(Sim, v, 0) == (0x1111'0000'0000'0000ULL | (uint64_t {v} << 8) | 1ULL));
      CHECK(ReadQRegLane64(Sim, v, 1) == (0x2222'0000'0000'0000ULL | (uint64_t {v} << 8) | 2ULL));
    }
    CHECK(Sim.FpcrWrites == 0);
  }

  // 2. LazyAFP active: clears FPCR.NEP|AH while preserving FIZ + rounding, BEFORE InSimulation = 0.
  {
    H.SetupState(Sim);
    H.Frame.AFPActive = 1;
    Sim.SimulatedFPCR = 0x00C0'0007ULL; // RZ (bits 23:22=11) + NEP|AH|FIZ (bits 2:0=111)
    Sim.WriteSp(Sim.ReadXRegister(23));
    Sim.WriteXRegister(9, H.NativeTargetSumArgsPC);

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.FusedStubPC[1]));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::FastReturnHit));
    CHECK(H.Frame.AFPActive == 0);
    CHECK(Sim.SimulatedFPCR == 0x00C0'0001ULL); // NEP|AH cleared, RZ + FIZ preserved
    CHECK(Sim.FpcrWrites == 1);
    CHECK(Sim.SawAFPActiveClearedBeforeInSimZero);
  }

  // 3. SuspendDoorbell != 0 traps to ExitFunctionSuspendPoint with InSimulation == 0.
  {
    H.SetupState(Sim);
    H.Frame.SuspendDoorbell = 1;
    const uint64_t EntryGuestSP = Sim.ReadXRegister(23);
    Sim.WriteSp(EntryGuestSP);
    Sim.WriteXRegister(9, H.NativeTargetSumArgsPC);

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.FusedStubPC[1]));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::SuspendPoint));
    CHECK(H.CpuArea.InSimulation == 0);
    CHECK(Sim.ReadXRegister(9) == H.NativeTargetSumArgsPC);
    CHECK(ReadSpU64(Sim) == EntryGuestSP);
  }

  // 4. Misaligned 8-byte guest SP falls back cleanly to ExitFunctionSuspendResumePoint.
  {
    H.SetupState(Sim, /*AlignedGuestSP=*/false);
    const uint64_t EntryGuestSP = Sim.ReadXRegister(23);
    Sim.WriteSp(EntryGuestSP);
    Sim.WriteXRegister(9, H.NativeTargetSumArgsPC);

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.FusedStubPC[1]));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::SuspendResumePoint));
    CHECK(H.CpuArea.InSimulation == 0);
    CHECK(Sim.ReadXRegister(9) == H.NativeTargetSumArgsPC);
    CHECK(ReadSpU64(Sim) == EntryGuestSP);
  }

  // 5. CallRetStack miss AND zero-HostRetPC guard route to check_target_ec with x9 == GuestReturnRIP.
  for (int Mode = 0; Mode < 2; ++Mode) {
    H.SetupState(Sim);
    if (Mode == 0) {
      H.CallRetStack[8] = 0xDEAD'BEEFULL; // RIP mismatch
    } else {
      H.CallRetStack[9] = 0; // Cleared slot {GuestRIP, 0}
    }
    Sim.WriteSp(Sim.ReadXRegister(23));
    Sim.WriteXRegister(9, H.NativeTargetSumArgsPC);

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.FusedStubPC[1]));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::CheckTargetEC));
    CHECK(H.CpuArea.InSimulation == 0);
    CHECK(Sim.ReadXRegister(9) == FusedBoundaryHarness::GuestReturnRIP);
  }

  // 6. SwitchToFiber: native callee swaps TEB->ChpeV2CpuAreaInfo->EmulatorData[0] to FiberFrame;
  //    ExitFunctionECFusedFastReturn reloads x28 = &FiberFrame and pops FiberCallRetStack!
  {
    H.SetupState(Sim);
    Sim.WriteSp(Sim.ReadXRegister(23));
    Sim.WriteXRegister(9, H.NativeTargetFiberSwapPC);

    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.FusedStubPC[1]));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::FastReturnHit));
    CHECK(Sim.ReadXRegister(28) == reinterpret_cast<uint64_t>(&H.FiberFrame));
    CHECK(Sim.ReadXRegister(17) == reinterpret_cast<uint64_t>(&H.FiberCallRetStack[10]));
    CHECK(Sim.ReadXRegister(8) == 0x77ULL);
  }

  // 7. Inlined Dispatcher::l_ExitReturnToEC (fast path, cold AFPActive=1, cold SuspendDoorbell=1).
  {
    H.SetupState(Sim);
    Sim.WriteXRegister(10, H.SentinelExitReturnToECFast);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.InlineExitReturnToECPC));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::ExitReturnToECFast));
    CHECK(H.CpuArea.InSimulation == 0);
    CHECK(Sim.IndirectBranches == 2); // 1 `ret x9` + 1 sentinel `br x21`
    CHECK(Sim.FpcrWrites == 0);

    H.SetupState(Sim);
    H.Frame.AFPActive = 1;
    Sim.SimulatedFPCR = 0x0040'0007ULL;
    Sim.WriteXRegister(10, H.SentinelExitReturnToECFast);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.InlineExitReturnToECPC));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::ExitReturnToECFast));
    CHECK(H.Frame.AFPActive == 0);
    CHECK(Sim.SimulatedFPCR == 0x0040'0001ULL);
    CHECK(Sim.FpcrWrites == 1);
    CHECK(Sim.SawAFPActiveClearedBeforeInSimZero);

    H.SetupState(Sim);
    H.Frame.SuspendDoorbell = 1;
    Sim.WriteXRegister(10, H.SentinelExitReturnToECFast);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(H.InlineExitReturnToECPC));
    CHECK(Sim.ReadXRegister(20) == static_cast<uint64_t>(FusedBoundaryHarness::Outcome::SuspendPoint));
    CHECK(H.CpuArea.InSimulation == 0);
  }
}

TEST_CASE("Arm64ECFusedEntry - VIXL instruction-count microbenchmark (before vs after)") {
  FusedBoundaryHarness H;
  vixl::aarch64::Decoder Dec;
  CountingECSimulator Sim(&Dec);

  struct Metrics {
    uint64_t Insns {};
    uint64_t IndBranches {};
  };

  auto Measure = [&](uint64_t StartPC, uint64_t X0Override = 0, uint64_t X10Override = 0) -> Metrics {
    H.SetupState(Sim);
    if (X0Override) {
      Sim.WriteXRegister(0, X0Override);
    }
    if (X10Override) {
      Sim.WriteXRegister(10, X10Override);
    }
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(StartPC));
    // Subtract 2 sentinel instructions (`movz x20; br x21`) and 1 sentinel indirect branch.
    return {Sim.ExecutedInsns - 2, Sim.IndirectBranches - 1};
  };

  // NativeTargetSumArgsPC executes 27 insns (incl. `ret`); subtract native callee body to isolate pure boundary overhead.
  constexpr uint64_t SumBodyInsns = 27;
  constexpr uint64_t SumBodyIndBranches = 1;

  const auto Base4 = Measure(H.BaselineFfsInt4PC);
  const auto Opt4 = Measure(H.ElidedFfsInt4PC);
  const auto Base6 = Measure(H.BaselineFfsInt6PC);
  const auto Opt6 = Measure(H.ElidedFfsInt6PC);
  const auto Base8 = Measure(H.BaselineFfsInt8PC);
  const auto Opt8 = Measure(H.ElidedFfsInt8PC);

  H.ComObj.RefCount = 41;
  const auto AutoLeaf = Measure(H.ElidedFfsAutoLeafPC, reinterpret_cast<uint64_t>(&H.ComObj));
  CHECK(H.ComObj.RefCount == 42);
  CHECK(Sim.ReadXRegister(8) == 42);

  const auto BaseCbRet = Measure(H.OldExitReturnToECPC, 0, H.SentinelExitReturnToECFast);
  const auto OptCbRet = Measure(H.InlineExitReturnToECPC, 0, H.SentinelExitReturnToECFast);

  const uint64_t Base4Ovh = Base4.Insns - SumBodyInsns;
  const uint64_t Opt4Ovh = Opt4.Insns - SumBodyInsns;
  const uint64_t Base6Ovh = Base6.Insns - SumBodyInsns;
  const uint64_t Opt6Ovh = Opt6.Insns - SumBodyInsns;
  const uint64_t Base8Ovh = Base8.Insns - SumBodyInsns;
  const uint64_t Opt8Ovh = Opt8.Insns - SumBodyInsns;
  const uint64_t AutoLeafOvh = AutoLeaf.Insns - 5; // #d3d12_device_factory_AddRef body is 5 insns

  std::printf("\n[Arm64ECFusedEntry VIXL Benchmark]\n"
              "  Int4 export boundary:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu indirect branches\n"
              "  Int6 export boundary:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu indirect branches\n"
              "  Int8 export boundary:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu indirect branches\n"
              "  COM AddRef auto-leaf:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu indirect branches\n"
              "  Callback ExitReturnEC:  %2llu -> %2llu insns (%+.1f%%), %llu -> %llu indirect branches\n",
              static_cast<unsigned long long>(Base4Ovh), static_cast<unsigned long long>(Opt4Ovh),
              (static_cast<double>(Opt4Ovh) - static_cast<double>(Base4Ovh)) * 100.0 / static_cast<double>(Base4Ovh),
              static_cast<unsigned long long>(Base4.IndBranches - SumBodyIndBranches),
              static_cast<unsigned long long>(Opt4.IndBranches - SumBodyIndBranches), static_cast<unsigned long long>(Base6Ovh),
              static_cast<unsigned long long>(Opt6Ovh),
              (static_cast<double>(Opt6Ovh) - static_cast<double>(Base6Ovh)) * 100.0 / static_cast<double>(Base6Ovh),
              static_cast<unsigned long long>(Base6.IndBranches - SumBodyIndBranches),
              static_cast<unsigned long long>(Opt6.IndBranches - SumBodyIndBranches), static_cast<unsigned long long>(Base8Ovh),
              static_cast<unsigned long long>(Opt8Ovh),
              (static_cast<double>(Opt8Ovh) - static_cast<double>(Base8Ovh)) * 100.0 / static_cast<double>(Base8Ovh),
              static_cast<unsigned long long>(Base8.IndBranches - SumBodyIndBranches),
              static_cast<unsigned long long>(Opt8.IndBranches - SumBodyIndBranches), static_cast<unsigned long long>(Base4Ovh),
              static_cast<unsigned long long>(AutoLeafOvh),
              (static_cast<double>(AutoLeafOvh) - static_cast<double>(Base4Ovh)) * 100.0 / static_cast<double>(Base4Ovh),
              static_cast<unsigned long long>(Base4.IndBranches - SumBodyIndBranches), static_cast<unsigned long long>(AutoLeaf.IndBranches - 1),
              static_cast<unsigned long long>(BaseCbRet.Insns), static_cast<unsigned long long>(OptCbRet.Insns),
              (static_cast<double>(OptCbRet.Insns) - static_cast<double>(BaseCbRet.Insns)) * 100.0 / static_cast<double>(BaseCbRet.Insns),
              static_cast<unsigned long long>(BaseCbRet.IndBranches), static_cast<unsigned long long>(OptCbRet.IndBranches));

  // Verify exact instruction and indirect-branch reductions on every path:
  //   Int4: -16 insns (66 -> 50, -24.2%), -2 indirect branches (5 -> 3)
  //   Int6: -17 insns (68 -> 51, -25.0%), -2 indirect branches (5 -> 3)
  //   Int8: -17 insns (69 -> 52, -24.6%), -2 indirect branches (5 -> 3)
  //   Auto-leaf: -44 insns (66 -> 22, -66.7%), -2 indirect branches (5 -> 3)
  //   Callback ExitReturnEC: -2 insns (12 -> 10, -16.7%), -1 indirect branch (2 -> 1)
  CHECK(Opt4Ovh <= Base4Ovh - 16);
  CHECK(Opt6Ovh <= Base6Ovh - 17);
  CHECK(Opt8Ovh <= Base8Ovh - 17);
  CHECK((Opt4.IndBranches - SumBodyIndBranches) == (Base4.IndBranches - SumBodyIndBranches) - 2);
  CHECK((Opt6.IndBranches - SumBodyIndBranches) == (Base6.IndBranches - SumBodyIndBranches) - 2);
  CHECK((Opt8.IndBranches - SumBodyIndBranches) == (Base8.IndBranches - SumBodyIndBranches) - 2);
  CHECK(AutoLeafOvh <= Base4Ovh / 2);
  CHECK(OptCbRet.Insns < BaseCbRet.Insns);
  CHECK(OptCbRet.IndBranches == BaseCbRet.IndBranches - 1);
}

TEST_CASE("Arm64ECFusedEntry - Expanded zero-FPCR leaves & Mixed-FP / Sret fused bridges (VIXL correctness & AFP benchmark)") {
  // End-to-end VIXL functional verification + quantitative benchmark with AFPActive == 1 (active x86 FP state)
  // using real arm64ec-w64-mingw32-clang -O2 compiled COM/DX12 leaf bodies and mixed-FP/sret entry thunks.
  using namespace ARMEmitter;
  constexpr size_t BufSize = 32768;
  uint8_t* Buf = static_cast<uint8_t*>(mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Buf != MAP_FAILED);

  struct alignas(64) BenchComObj {
    uint64_t Vtbl {};
    uint8_t Pad[0x40] {};
    uint32_t RefCount {10};                        // +0x48
    uint32_t Flags {0};                            // +0x4c
    uint64_t GpuVa {0x0000'DEAD'BEEF'0000ULL};     // +0x50
    uint64_t CpuHandle {0x0000'CAFE'BABE'1234ULL}; // +0x58
  };
  static_assert(offsetof(BenchComObj, RefCount) == 0x48);
  static_assert(offsetof(BenchComObj, GpuVa) == 0x50);
  static_assert(offsetof(BenchComObj, CpuHandle) == 0x58);

  MockStateFrame Frame {};
  MockCpuArea CpuArea {};
  MockEC_TEB Teb {};
  std::array<uint64_t, 64> GuestStack {};
  std::array<uint64_t, 64> EmuStack {};
  std::array<uint64_t, 32> CallRetStack {};
  uint64_t OutHandle {};
  std::array<uint64_t, 4> OutDesc {};
  float ObservedFloat0 {};
  float ObservedFloat1 {};
  double ObservedDouble0 {};

  ARMEmitter::Emitter Emit(Buf, BufSize);
  const auto Align16 = [&]() {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
  };
  const auto EmitMov64 = [&](XRegister Dst, uint64_t Val) {
    Emit.movz(Size::i64Bit, Dst.R(), static_cast<uint16_t>(Val & 0xFFFF));
    Emit.movk(Size::i64Bit, Dst.R(), static_cast<uint16_t>((Val >> 16) & 0xFFFF), 16);
    Emit.movk(Size::i64Bit, Dst.R(), static_cast<uint16_t>((Val >> 32) & 0xFFFF), 32);
    Emit.movk(Size::i64Bit, Dst.R(), static_cast<uint16_t>((Val >> 48) & 0xFFFF), 48);
  };

  Align16();
  const uint64_t SentinelDonePC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(Size::i64Bit, Reg::r20, 1);
  Emit.br(XReg::x21);

  Align16();
  const uint64_t SentinelMissPC = Emit.GetCursorAddress<uint64_t>();
  Emit.movz(Size::i64Bit, Reg::r20, 2);
  Emit.br(XReg::x21);

  // Real FastLeaf stubs from Arm64ECFastLeaves.h:
  const FEXCore::CPU::Arm64ECFastLeafOffsets LeafOffsets {
    .SuspendDoorbell = offsetof(MockStateFrame, SuspendDoorbell),
    .CallRetSP = offsetof(MockStateFrame, CallRetSP),
    .StateRIP = offsetof(MockStateFrame, StateRIP),
    .ExitFunctionEC = offsetof(MockStateFrame, ExitFunctionEC),
    .DispatcherLoopTop = offsetof(MockStateFrame, DispatcherLoopTop),
    .WineQpcArm64Info = 0,
  };
  const auto LeafAddrs = FEXCore::CPU::EmitArm64ECFastLeaves(Emit, LeafOffsets, /*SupportsAtomics=*/true);

  // Real clang -O2 COM leaf #1: com_addref (+0x48 LL/SC) -> PureReadOnlyOrAtomic
  Align16();
  const uint64_t ComAddRefPC = Emit.GetCursorAddress<uint64_t>();
  Emit.dc32(0x91012008U); // add x8, x0, #0x48
  Emit.dc32(0x885FFD09U); // ldaxr w9, [x8]
  Emit.dc32(0x11000520U); // add w0, w9, #1
  Emit.dc32(0x8809FD00U); // stlxr w9, w0, [x8]
  Emit.dc32(0x35FFFFA9U); // cbnz w9, -12
  Emit.dc32(0xD65F03C0U); // ret

  // Real clang -O2 COM leaf #2: com_get_gpu_va (+0x50) -> PureReadOnlyOrAtomic
  Align16();
  const uint64_t ComGetGpuVaPC = Emit.GetCursorAddress<uint64_t>();
  Emit.dc32(0xF9402800U); // ldr x0, [x0, #0x50]
  Emit.dc32(0xD65F03C0U); // ret

  // Real clang -O2 COM leaf #3: com_get_cpu_handle (+0x58 -> [x1]) -> PureAlignedWriteX1
  Align16();
  const uint64_t ComGetCpuHandlePC = Emit.GetCursorAddress<uint64_t>();
  Emit.dc32(0xF9402C08U); // ldr x8, [x0, #0x58]
  Emit.dc32(0xAA0103E0U); // mov x0, x1
  Emit.dc32(0xF9000028U); // str x8, [x1]
  Emit.dc32(0xD65F03C0U); // ret

  // Mixed Int+FP callee: stores s0, s1 into ObservedFloat0/1, clobbers q6, returns (x0 + x1) in x0.
  Align16();
  const uint64_t MixedFpCalleePC = Emit.GetCursorAddress<uint64_t>();
  EmitMov64(XReg::x10, reinterpret_cast<uint64_t>(&ObservedFloat0));
  Emit.str(VReg::v0.S(), XReg::x10, 0);
  EmitMov64(XReg::x10, reinterpret_cast<uint64_t>(&ObservedFloat1));
  Emit.str(VReg::v1.S(), XReg::x10, 0);
  Emit.movi(SubRegSize::i8Bit, VReg::v6.Q(), 0xEE);
  Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r1);
  Emit.ret();

  // Double mixed Int+FP callee: stores d0 into ObservedDouble0, clobbers q6.
  Align16();
  const uint64_t MixedDoubleCalleePC = Emit.GetCursorAddress<uint64_t>();
  EmitMov64(XReg::x10, reinterpret_cast<uint64_t>(&ObservedDouble0));
  Emit.str(VReg::v0.D(), XReg::x10, 0);
  Emit.movi(SubRegSize::i8Bit, VReg::v6.Q(), 0xDD);
  Emit.ret();

  // Sret3 callee: writes {x0, x1, x2, 0x9999} into [x8], clobbers x0..x3, q6, x28.
  Align16();
  const uint64_t SretCalleePC = Emit.GetCursorAddress<uint64_t>();
  Emit.stp<IndexType::OFFSET>(XReg::x0, XReg::x1, XReg::x8, 0);
  Emit.movz(Size::i64Bit, Reg::r10, 0x9999);
  Emit.stp<IndexType::OFFSET>(XReg::x2, XReg::x10, XReg::x8, 16);
  Emit.movz(Size::i64Bit, Reg::r0, 0xBAD0);
  Emit.movz(Size::i64Bit, Reg::r1, 0xBAD1);
  Emit.movz(Size::i64Bit, Reg::r2, 0xBAD2);
  Emit.movz(Size::i64Bit, Reg::r28, 0xDEAD);
  Emit.movi(SubRegSize::i8Bit, VReg::v6.Q(), 0xCC);
  Emit.ret();

  // Shared ExitFunctionECFusedFastReturn matching Module.S:
  Align16();
  BiDirectionalLabel l_FusedRet;
  ForwardLabel l_FusedRetMiss;
  (void)Emit.Bind(&l_FusedRet);
  Emit.ldr(XReg::x15, XReg::x18, 0x1788);
  (void)Emit.cbz(Size::i64Bit, Reg::r15, &l_FusedRetMiss);
  Emit.ldr(XReg::x16, XReg::x15, 0x30);
  Emit.ldr(XReg::x10, XReg::x15, 0x8);
  (void)Emit.cbz(Size::i64Bit, Reg::r16, &l_FusedRetMiss);
  Emit.ldr(XReg::x17, XReg::x16, 0xB0);
  Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x17, 0);
  Emit.sub(Size::i64Bit, Reg::r11, Reg::r11, Reg::r30);
  (void)Emit.cbnz(Size::i64Bit, Reg::r11, &l_FusedRetMiss);
  (void)Emit.cbz(Size::i64Bit, Reg::r12, &l_FusedRetMiss);
  Emit.movz(Size::i32Bit, Reg::r11, 1);
  Emit.strb(WReg::w11, XReg::x15, 0);
  Emit.mov(XReg::x28, XReg::x16);
  Emit.add(Size::i64Bit, Reg::r23, Reg::rsp, 0);
  Emit.add(Size::i64Bit, Reg::rsp, Reg::r10, 0);
  Emit.mov(XReg::x10, XReg::x30);
  Emit.add(Size::i64Bit, Reg::r17, Reg::r17, 0x10);
  Emit.ret(XReg::x12);
  (void)Emit.Bind(&l_FusedRetMiss);
  EmitMov64(XReg::x16, SentinelMissPC);
  Emit.br(XReg::x16);

  // Baseline RetToEntryThunk + GOT slot + ExitFunctionECDirect for apples-to-apples mixed-FP / sret comparison:
  Align16();
  const uint64_t RetToEntryPC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.mov(XReg::x9, XReg::x30);
    Emit.ldr(XReg::x15, XReg::x18, 0x1788);
    ForwardLabel l_Flag;
    (void)Emit.adr(XReg::x10, &l_Flag);
    Emit.ldr(WReg::w10, XReg::x10, 0);
    Emit.ldr(XReg::x16, XReg::x15, 0x30);
    Emit.ldr(XReg::x10, XReg::x15, 0x8);
    Emit.ldr(XReg::x17, XReg::x16, 0xB0);
    Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x17, 0);
    Emit.sub(Size::i64Bit, Reg::r11, Reg::r11, Reg::r9);
    Emit.movz(Size::i32Bit, Reg::r11, 1);
    Emit.strb(WReg::w11, XReg::x15, 0);
    Emit.mov(XReg::x28, XReg::x16);
    Emit.add(Size::i64Bit, Reg::r23, Reg::rsp, 0);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r10, 0);
    Emit.mov(XReg::x10, XReg::x9);
    Emit.add(Size::i64Bit, Reg::r17, Reg::r17, 0x10);
    Emit.ret(XReg::x12);
    (void)Emit.Bind(&l_Flag);
    Emit.dc32(1);
  }
  Align16();
  const uint64_t GotSlotInBuf = Emit.GetCursorAddress<uint64_t>();
  Emit.dc64(RetToEntryPC);

  Align16();
  const uint64_t ExitDirectPC = Emit.GetCursorAddress<uint64_t>();
  {
    ForwardLabel l_NoAFP;
    Emit.ldrb(WReg::w17, XReg::x28, 0x534);
    Emit.ldr(XReg::x16, XReg::x18, 0x1788);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
    Emit.mrs(Reg::r17, SystemRegister::FPCR);
    Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
    Emit.msr(SystemRegister::FPCR, Reg::r17);
    Emit.strb(WReg::zr, XReg::x28, 0x534);
    (void)Emit.Bind(&l_NoAFP);
    Emit.strb(WReg::zr, XReg::x16, 0);
    Emit.ldr(WReg::w17, XReg::x28, 0x530);
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    Emit.br(XReg::x10);
  }

  // Emit baseline unfused $ientry_thunks (Mixed Int+FP IntFmovS0S2_S1S3 & Sret3)
  Align16();
  const uint64_t BaselineMixedFpThunkPC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.dc32(0xADBA9FE6U);
    Emit.dc32(0xAD0127E8U);
    Emit.dc32(0xAD022FEAU);
    Emit.dc32(0xAD0337ECU);
    Emit.dc32(0xAD043FEEU);
    Emit.dc32(0xA90A7BFDU);
    Emit.dc32(0x910283FDU);
    Emit.dc32(EncodeFmovS(1, 3));
    Emit.dc32(EncodeFmovS(0, 2));
    Emit.blr(XReg::x9);
    const int64_t GotRel = static_cast<int64_t>(GotSlotInBuf) - Emit.GetCursorAddress<int64_t>();
    Emit.dc32(0x10000001U | ((static_cast<uint32_t>(GotRel) & 3U) << 29U) | (((static_cast<uint32_t>(GotRel >> 2) & 0x7FFFFU)) << 5U));
    Emit.mov(XReg::x8, XReg::x0);
    Emit.ldr(XReg::x1, XReg::x1, 0);
    Emit.dc32(0xA94A7BFDU);
    Emit.dc32(0xAD443FEEU);
    Emit.dc32(0xAD4337ECU);
    Emit.dc32(0xAD422FEAU);
    Emit.dc32(0xAD4127E8U);
    Emit.dc32(0xACC59FE6U);
    Emit.br(XReg::x1);
  }

  Align16();
  const uint64_t BaselineSret3ThunkPC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.dc32(0xADBA1FE6U);
    Emit.dc32(0xAD0127E8U);
    Emit.dc32(0xAD022FEAU);
    Emit.dc32(0xAD0337ECU);
    Emit.dc32(0xAD043FEEU);
    Emit.dc32(0xF90053F3U);
    Emit.dc32(0xA90AFBFDU);
    Emit.dc32(0x9102A3FDU);
    Emit.mov(XReg::x19, XReg::x0);
    Emit.mov(XReg::x8, XReg::x0);
    Emit.mov(XReg::x0, XReg::x1);
    Emit.mov(XReg::x1, XReg::x2);
    Emit.mov(XReg::x2, XReg::x3);
    Emit.blr(XReg::x9);
    const int64_t GotRel = static_cast<int64_t>(GotSlotInBuf) - Emit.GetCursorAddress<int64_t>();
    Emit.dc32(0x10000001U | ((static_cast<uint32_t>(GotRel) & 3U) << 29U) | (((static_cast<uint32_t>(GotRel >> 2) & 0x7FFFFU)) << 5U));
    Emit.ldr(XReg::x0, XReg::x1, 0);
    Emit.mov(XReg::x8, XReg::x19);
    Emit.dc32(0xA94AFBFDU);
    Emit.dc32(0xF94053F3U);
    Emit.dc32(0xAD443FEEU);
    Emit.dc32(0xAD4337ECU);
    Emit.dc32(0xAD422FEAU);
    Emit.dc32(0xAD4127E8U);
    Emit.dc32(0xACC61FE6U);
    Emit.br(XReg::x0);
  }

  // Emit fused stubs matching Module.S for Int4, IntFmovS0S2_S1S3, VoidFmovD0D1, and Sret3:
  auto EmitFused176Stub = [&](const std::vector<uint32_t>& PreInsns, bool CopyRet) -> uint64_t {
    Align16();
    const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
    ForwardLabel l_NoAFP;
    Emit.ldrb(WReg::w17, XReg::x28, 0x534);
    Emit.ldr(XReg::x16, XReg::x18, 0x1788);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
    Emit.mrs(Reg::r17, SystemRegister::FPCR);
    Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
    Emit.msr(SystemRegister::FPCR, Reg::r17);
    Emit.strb(WReg::zr, XReg::x28, 0x534);
    (void)Emit.Bind(&l_NoAFP);
    Emit.strb(WReg::zr, XReg::x16, 0);
    Emit.ldr(WReg::w17, XReg::x28, 0x530);
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    Emit.dc32(0xADBA9FE6U);
    Emit.dc32(0xAD0127E8U);
    Emit.dc32(0xAD022FEAU);
    Emit.dc32(0xAD0337ECU);
    Emit.dc32(0xAD043FEEU);
    Emit.dc32(0xA90A7BFDU);
    Emit.dc32(0x910283FDU);
    for (uint32_t W : PreInsns) {
      Emit.dc32(W);
    }
    Emit.blr(XReg::x9);
    if (CopyRet) {
      Emit.mov(XReg::x8, XReg::x0);
    }
    Emit.dc32(0xA94A7BFDU);
    Emit.dc32(0xAD443FEEU);
    Emit.dc32(0xAD4337ECU);
    Emit.dc32(0xAD422FEAU);
    Emit.dc32(0xAD4127E8U);
    Emit.dc32(0xACC59FE6U);
    (void)Emit.b(&l_FusedRet);
    return PC;
  };

  auto EmitFusedSretStub = [&](uint32_t RegArgs) -> uint64_t {
    Align16();
    const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
    ForwardLabel l_NoAFP;
    Emit.ldrb(WReg::w17, XReg::x28, 0x534);
    Emit.ldr(XReg::x16, XReg::x18, 0x1788);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
    Emit.mrs(Reg::r17, SystemRegister::FPCR);
    Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
    Emit.msr(SystemRegister::FPCR, Reg::r17);
    Emit.strb(WReg::zr, XReg::x28, 0x534);
    (void)Emit.Bind(&l_NoAFP);
    Emit.strb(WReg::zr, XReg::x16, 0);
    Emit.ldr(WReg::w17, XReg::x28, 0x530);
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    Emit.dc32(0xADBA1FE6U);
    Emit.dc32(0xAD0127E8U);
    Emit.dc32(0xAD022FEAU);
    Emit.dc32(0xAD0337ECU);
    Emit.dc32(0xAD043FEEU);
    Emit.dc32(0xF90053F3U);
    Emit.dc32(0xA90AFBFDU);
    Emit.dc32(0x9102A3FDU);
    Emit.mov(XReg::x19, XReg::x0);
    Emit.mov(XReg::x8, XReg::x0);
    if (RegArgs >= 1) {
      Emit.mov(XReg::x0, XReg::x1);
    }
    if (RegArgs >= 2) {
      Emit.mov(XReg::x1, XReg::x2);
    }
    if (RegArgs >= 3) {
      Emit.mov(XReg::x2, XReg::x3);
    }
    Emit.blr(XReg::x9);
    Emit.mov(XReg::x8, XReg::x19);
    Emit.dc32(0xA94AFBFDU);
    Emit.dc32(0xF94053F3U);
    Emit.dc32(0xAD443FEEU);
    Emit.dc32(0xAD4337ECU);
    Emit.dc32(0xAD422FEAU);
    Emit.dc32(0xAD4127E8U);
    Emit.dc32(0xACC61FE6U);
    (void)Emit.b(&l_FusedRet);
    return PC;
  };

  const uint64_t FusedInt4PC = EmitFused176Stub({}, true);
  const uint64_t FusedIntFmovS0S2_S1S3PC = EmitFused176Stub({EncodeFmovS(0, 2), EncodeFmovS(1, 3)}, true);
  const uint64_t FusedVoidFmovD0D1PC = EmitFused176Stub({EncodeFmovD(0, 1)}, false);
  const uint64_t FusedSret3PC = EmitFusedSretStub(3);

  // Direct-call site helper for DirectCallECLeaf*Direct benchmarking:
  Align16();
  const uint64_t DirectCallBenchSitePC = Emit.GetCursorAddress<uint64_t>();
  Emit.blr(XReg::x11);
  Emit.movz(Size::i64Bit, Reg::r20, 1);
  Emit.br(XReg::x21);

  vixl::aarch64::Decoder Dec;
  CountingECSimulator Sim(&Dec);

  auto InitSim = [&](bool OnGuestStack, bool WithAFP) {
    CpuArea = {};
    CpuArea.InSimulation = 1;
    CpuArea.EmulatorStackBase = reinterpret_cast<uint64_t>(&EmuStack[EmuStack.size() - 8]);
    CpuArea.EmulatorData0 = reinterpret_cast<uint64_t>(&Frame);
    Teb = {};
    Teb.ChpeV2CpuAreaInfo = reinterpret_cast<uint64_t>(&CpuArea);

    Frame = {};
    Frame.AFPActive = WithAFP ? 1 : 0;
    CallRetStack.fill(0);
    CallRetStack[8] = FusedBoundaryHarness::GuestReturnRIP;
    CallRetStack[9] = SentinelDonePC;
    Frame.CallRetSP = reinterpret_cast<uint64_t>(&CallRetStack[8]);

    GuestStack.fill(0);
    size_t Idx = 40;
    if ((reinterpret_cast<uintptr_t>(&GuestStack[Idx]) & 0xFU) != 8U) {
      ++Idx;
    }
    GuestStack[Idx] = FusedBoundaryHarness::GuestReturnRIP;

    Sim.ResetState();
    Sim.ResetCounters();
    Sim.SimulatedFPCR = WithAFP ? 0x00C0'0007ULL : 0x0040'0001ULL;
    Sim.WatchAreaAddr = reinterpret_cast<uint64_t>(&CpuArea);
    Sim.WatchStateAddr = reinterpret_cast<uint64_t>(&Frame);
    Sim.WriteXRegister(17, Frame.CallRetSP);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&Teb));
    Sim.WriteXRegister(19, 0x1919'1919'1919'1919ULL);
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, reinterpret_cast<uint64_t>(&GuestStack[Idx]));
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    Sim.WriteSp(OnGuestStack ? reinterpret_cast<uint64_t>(&GuestStack[Idx]) : CpuArea.EmulatorStackBase);

    vixl::aarch64::Simulator::qreg_t Q {};
    const uint64_t Lo = 0x1122334455667788ULL;
    const uint64_t Hi = 0x99AABBCCDDEEFF00ULL;
    std::memcpy(&Q.val[0], &Lo, 8);
    std::memcpy(&Q.val[8], &Hi, 8);
    Sim.WriteQRegister(6, Q);
  };

  // 1. Functional + AFP verification of Mixed Int+FP fused stubs (`IntFmovS0S2_S1S3`, `VoidFmovD0D1`)
  {
    InitSim(/*OnGuestStack=*/true, /*WithAFP=*/true);
    Sim.WriteXRegister(0, 100);
    Sim.WriteXRegister(1, 200);
    Sim.WriteXRegister(9, MixedFpCalleePC);
    Sim.WriteSRegister(2, 3.5f);
    Sim.WriteSRegister(3, -7.25f);
    ObservedFloat0 = 0.0f;
    ObservedFloat1 = 0.0f;
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(FusedIntFmovS0S2_S1S3PC));
    CHECK(Sim.ReadXRegister(20) == 1);
    CHECK(Sim.ReadXRegister(8) == 300);
    CHECK(ObservedFloat0 == 3.5f);
    CHECK(ObservedFloat1 == -7.25f);
    CHECK(ReadQRegLane64(Sim, 6, 0) == 0x1122334455667788ULL);
    CHECK(ReadQRegLane64(Sim, 6, 1) == 0x99AABBCCDDEEFF00ULL);
    CHECK(Frame.AFPActive == 0);
    CHECK(Sim.SimulatedFPCR == 0x00C0'0001ULL);
    CHECK(Sim.FpcrWrites == 1);
    CHECK(Sim.SawAFPActiveClearedBeforeInSimZero);

    InitSim(/*OnGuestStack=*/true, /*WithAFP=*/false);
    Sim.WriteXRegister(8, 0x5555'6666ULL);
    Sim.WriteXRegister(9, MixedDoubleCalleePC);
    Sim.WriteDRegister(1, 42.125);
    ObservedDouble0 = 0.0;
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(FusedVoidFmovD0D1PC));
    CHECK(Sim.ReadXRegister(20) == 1);
    CHECK(Sim.ReadXRegister(8) == 0x5555'6666ULL); // Void return preserves RAX!
    CHECK(ObservedDouble0 == 42.125);
    CHECK(ReadQRegLane64(Sim, 6, 0) == 0x1122334455667788ULL);
    CHECK(Sim.FpcrWrites == 0);
  }

  // 2. Functional + AFP verification of Sret3 fused stub (192B frame, x19 preserved, x8 returns sret ptr)
  {
    InitSim(/*OnGuestStack=*/true, /*WithAFP=*/true);
    OutDesc.fill(0);
    Sim.WriteXRegister(0, reinterpret_cast<uint64_t>(OutDesc.data()));
    Sim.WriteXRegister(1, 0xAAA1ULL);
    Sim.WriteXRegister(2, 0xBBB2ULL);
    Sim.WriteXRegister(3, 0xCCC3ULL);
    Sim.WriteXRegister(9, SretCalleePC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(FusedSret3PC));
    CHECK(Sim.ReadXRegister(20) == 1);
    CHECK(Sim.ReadXRegister(8) == reinterpret_cast<uint64_t>(OutDesc.data()));
    CHECK(Sim.ReadXRegister(19) == 0x1919'1919'1919'1919ULL); // Callee-saved x19 preserved!
    CHECK(OutDesc[0] == 0xAAA1ULL);
    CHECK(OutDesc[1] == 0xBBB2ULL);
    CHECK(OutDesc[2] == 0xCCC3ULL);
    CHECK(OutDesc[3] == 0x9999ULL);
    CHECK(ReadQRegLane64(Sim, 6, 0) == 0x1122334455667788ULL);
    CHECK(Frame.AFPActive == 0);
    CHECK(Sim.FpcrWrites == 1);
    CHECK(Sim.SawAFPActiveClearedBeforeInSimZero);
  }

  // 3. Quantitative VIXL Microbenchmark (with AFPActive == 1 active x86 FP state!)
  BenchComObj Obj {};
  struct BenchRow {
    uint64_t Insns {};
    uint64_t IndBr {};
    uint64_t Fpcr {};
  };

  auto BenchFusedOrBase = [&](uint64_t EntryPC, uint64_t CalleePC, uint64_t ThunkPC, uint64_t A0, uint64_t A1, uint64_t A2 = 0,
                              uint64_t A3 = 0) -> BenchRow {
    InitSim(/*OnGuestStack=*/true, /*WithAFP=*/true);
    Sim.WriteXRegister(0, A0);
    Sim.WriteXRegister(1, A1);
    Sim.WriteXRegister(2, A2);
    Sim.WriteXRegister(3, A3);
    Sim.WriteXRegister(9, CalleePC);
    Sim.WriteXRegister(10, ThunkPC);
    Sim.WriteSRegister(2, 1.5f);
    Sim.WriteSRegister(3, 2.5f);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPC));
    REQUIRE(Sim.ReadXRegister(20) == 1);
    return {Sim.ExecutedInsns - 2, Sim.IndirectBranches - 1, Sim.FpcrWrites};
  };

  auto BenchLeaf = [&](uint64_t StubPC, uint64_t CalleePC, uint64_t A0, uint64_t A1, bool IsDirect) -> BenchRow {
    InitSim(/*OnGuestStack=*/false, /*WithAFP=*/true);
    Sim.WriteXRegister(0, A0);
    Sim.WriteXRegister(1, A1);
    Sim.WriteXRegister(9, CalleePC);
    Sim.WriteXRegister(11, StubPC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(IsDirect ? DirectCallBenchSitePC : StubPC));
    REQUIRE(Sim.ReadXRegister(20) == 1);
    // DirectCallBenchSitePC adds 1 `blr x11` + 2 sentinel insns (2 ind-br incl. sentinel); indirect adds 2 sentinel insns (1 ind-br).
    const uint64_t SubInsns = IsDirect ? 3 : 2;
    const uint64_t SubBr = IsDirect ? 2 : 1;
    CHECK(Frame.AFPActive == 1); // Zero AFP teardown!
    return {Sim.ExecutedInsns - SubInsns, Sim.IndirectBranches - SubBr, Sim.FpcrWrites};
  };

  const auto BaseAddRef = BenchFusedOrBase(FusedInt4PC, ComAddRefPC, 0, reinterpret_cast<uint64_t>(&Obj), 0);
  const auto SafeAddRefInd = BenchLeaf(LeafAddrs.DirectCallECLeafSafe, ComAddRefPC, reinterpret_cast<uint64_t>(&Obj), 0, false);
  const auto SafeAddRefDir = BenchLeaf(LeafAddrs.DirectCallECLeafSafeDirect, ComAddRefPC, reinterpret_cast<uint64_t>(&Obj), 0, true);

  const auto BaseGpuVa = BenchFusedOrBase(FusedInt4PC, ComGetGpuVaPC, 0, reinterpret_cast<uint64_t>(&Obj), 0);
  const auto SafeGpuVaInd = BenchLeaf(LeafAddrs.DirectCallECLeafSafe, ComGetGpuVaPC, reinterpret_cast<uint64_t>(&Obj), 0, false);
  const auto SafeGpuVaDir = BenchLeaf(LeafAddrs.DirectCallECLeafSafeDirect, ComGetGpuVaPC, reinterpret_cast<uint64_t>(&Obj), 0, true);

  const auto BaseCpuHdl =
    BenchFusedOrBase(FusedInt4PC, ComGetCpuHandlePC, 0, reinterpret_cast<uint64_t>(&Obj), reinterpret_cast<uint64_t>(&OutHandle));
  const auto WriteX1Ind = BenchLeaf(LeafAddrs.DirectCallECLeafWriteX1, ComGetCpuHandlePC, reinterpret_cast<uint64_t>(&Obj),
                                    reinterpret_cast<uint64_t>(&OutHandle), false);
  const auto WriteX1Dir = BenchLeaf(LeafAddrs.DirectCallECLeafWriteX1Direct, ComGetCpuHandlePC, reinterpret_cast<uint64_t>(&Obj),
                                    reinterpret_cast<uint64_t>(&OutHandle), true);

  const auto BaseMixedFp = BenchFusedOrBase(ExitDirectPC, MixedFpCalleePC, BaselineMixedFpThunkPC, 10, 20);
  const auto OptMixedFp = BenchFusedOrBase(FusedIntFmovS0S2_S1S3PC, MixedFpCalleePC, 0, 10, 20);

  const auto BaseSret3 = BenchFusedOrBase(ExitDirectPC, SretCalleePC, BaselineSret3ThunkPC, reinterpret_cast<uint64_t>(OutDesc.data()), 1, 2, 3);
  const auto OptSret3 = BenchFusedOrBase(FusedSret3PC, SretCalleePC, 0, reinterpret_cast<uint64_t>(OutDesc.data()), 1, 2, 3);

  std::fprintf(
    stderr,
    "\n[Arm64EC Expanded Zero-FPCR Leaves & Mixed-FP / Sret Bridges VIXL Benchmark (AFPActive=1)]\n"
    "  COM AddRef (+0x48 LL/SC) indirect:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu ind-br, %llu -> %llu msr fpcr\n"
    "  COM AddRef (+0x48 LL/SC) direct:     %2llu -> %2llu insns (%+.1f%%), %llu -> %llu ind-br, %llu -> %llu msr fpcr\n"
    "  COM GetGPUVirtualAddress (+0x50):    %2llu -> %2llu insns (%+.1f%%), %llu -> %llu ind-br, %llu -> %llu msr fpcr (direct: %2llu)\n"
    "  COM GetCPUDescHandle (+0x58->[x1]):  %2llu -> %2llu insns (%+.1f%%), %llu -> %llu ind-br, %llu -> %llu msr fpcr (direct: %2llu)\n"
    "  Mixed Int+FP (IntFmovS0S2_S1S3):     %2llu -> %2llu insns (%+.1f%%), %llu -> %llu ind-br\n"
    "  Hidden sret (Sret3, 192B frame):     %2llu -> %2llu insns (%+.1f%%), %llu -> %llu ind-br\n",
    static_cast<unsigned long long>(BaseAddRef.Insns), static_cast<unsigned long long>(SafeAddRefInd.Insns),
    (static_cast<double>(SafeAddRefInd.Insns) - static_cast<double>(BaseAddRef.Insns)) * 100.0 / static_cast<double>(BaseAddRef.Insns),
    static_cast<unsigned long long>(BaseAddRef.IndBr), static_cast<unsigned long long>(SafeAddRefInd.IndBr),
    static_cast<unsigned long long>(BaseAddRef.Fpcr), static_cast<unsigned long long>(SafeAddRefInd.Fpcr),
    static_cast<unsigned long long>(BaseAddRef.Insns), static_cast<unsigned long long>(SafeAddRefDir.Insns),
    (static_cast<double>(SafeAddRefDir.Insns) - static_cast<double>(BaseAddRef.Insns)) * 100.0 / static_cast<double>(BaseAddRef.Insns),
    static_cast<unsigned long long>(BaseAddRef.IndBr), static_cast<unsigned long long>(SafeAddRefDir.IndBr),
    static_cast<unsigned long long>(BaseAddRef.Fpcr), static_cast<unsigned long long>(SafeAddRefDir.Fpcr),
    static_cast<unsigned long long>(BaseGpuVa.Insns), static_cast<unsigned long long>(SafeGpuVaInd.Insns),
    (static_cast<double>(SafeGpuVaInd.Insns) - static_cast<double>(BaseGpuVa.Insns)) * 100.0 / static_cast<double>(BaseGpuVa.Insns),
    static_cast<unsigned long long>(BaseGpuVa.IndBr), static_cast<unsigned long long>(SafeGpuVaInd.IndBr),
    static_cast<unsigned long long>(BaseGpuVa.Fpcr), static_cast<unsigned long long>(SafeGpuVaInd.Fpcr),
    static_cast<unsigned long long>(SafeGpuVaDir.Insns), static_cast<unsigned long long>(BaseCpuHdl.Insns),
    static_cast<unsigned long long>(WriteX1Ind.Insns),
    (static_cast<double>(WriteX1Ind.Insns) - static_cast<double>(BaseCpuHdl.Insns)) * 100.0 / static_cast<double>(BaseCpuHdl.Insns),
    static_cast<unsigned long long>(BaseCpuHdl.IndBr), static_cast<unsigned long long>(WriteX1Ind.IndBr),
    static_cast<unsigned long long>(BaseCpuHdl.Fpcr), static_cast<unsigned long long>(WriteX1Ind.Fpcr),
    static_cast<unsigned long long>(WriteX1Dir.Insns), static_cast<unsigned long long>(BaseMixedFp.Insns),
    static_cast<unsigned long long>(OptMixedFp.Insns),
    (static_cast<double>(OptMixedFp.Insns) - static_cast<double>(BaseMixedFp.Insns)) * 100.0 / static_cast<double>(BaseMixedFp.Insns),
    static_cast<unsigned long long>(BaseMixedFp.IndBr), static_cast<unsigned long long>(OptMixedFp.IndBr),
    static_cast<unsigned long long>(BaseSret3.Insns), static_cast<unsigned long long>(OptSret3.Insns),
    (static_cast<double>(OptSret3.Insns) - static_cast<double>(BaseSret3.Insns)) * 100.0 / static_cast<double>(BaseSret3.Insns),
    static_cast<unsigned long long>(BaseSret3.IndBr), static_cast<unsigned long long>(OptSret3.IndBr));

  CHECK(BaseAddRef.Fpcr == 1);
  CHECK(SafeAddRefInd.Fpcr == 0);
  CHECK(SafeAddRefDir.Fpcr == 0);
  CHECK(SafeAddRefInd.Insns <= BaseAddRef.Insns - 25);
  CHECK(SafeAddRefDir.Insns <= BaseAddRef.Insns - 30);

  CHECK(SafeGpuVaInd.Fpcr == 0);
  CHECK(SafeGpuVaDir.Fpcr == 0);
  CHECK(SafeGpuVaInd.Insns <= BaseGpuVa.Insns - 25);

  CHECK(WriteX1Ind.Fpcr == 0);
  CHECK(WriteX1Dir.Fpcr == 0);
  CHECK(WriteX1Ind.Insns <= BaseCpuHdl.Insns - 24);

  CHECK(OptMixedFp.Insns < BaseMixedFp.Insns);
  CHECK(OptMixedFp.IndBr == BaseMixedFp.IndBr - 2);
  CHECK(OptSret3.Insns < BaseSret3.Insns);
  CHECK(OptSret3.IndBr == BaseSret3.IndBr - 2);

  munmap(Buf, BufSize);
}
#endif

TEST_CASE("Arm64EC NoFP fused leaf kind helpers & page collection") {
  using FEXCore::Arm64ECStandardEntryThunkKind;
  using FEXCore::BaseFusedEntryKind;
  using FEXCore::IsNoFPCRFusedEntryKind;
  using FEXCore::IsNoFPFusedEntryKind;
  using FEXCore::IsZeroFPCRFusedEntryKind;
  using FEXCore::ToNoFPCRFusedEntryKind;
  using FEXCore::ToNoFPFusedEntryKind;

  static_assert(FEXCore::ARM64EC_FUSED_ENTRY_COUNT == 58);

  const std::tuple<Arm64ECStandardEntryThunkKind, Arm64ECStandardEntryThunkKind, Arm64ECStandardEntryThunkKind> Triples[] = {
    {Arm64ECStandardEntryThunkKind::Void4, Arm64ECStandardEntryThunkKind::NoFPVoid4, Arm64ECStandardEntryThunkKind::NoFPCRVoid4},
    {Arm64ECStandardEntryThunkKind::Int4, Arm64ECStandardEntryThunkKind::NoFPInt4, Arm64ECStandardEntryThunkKind::NoFPCRInt4},
    {Arm64ECStandardEntryThunkKind::Void5, Arm64ECStandardEntryThunkKind::NoFPVoid5, Arm64ECStandardEntryThunkKind::NoFPCRVoid5},
    {Arm64ECStandardEntryThunkKind::Int5, Arm64ECStandardEntryThunkKind::NoFPInt5, Arm64ECStandardEntryThunkKind::NoFPCRInt5},
    {Arm64ECStandardEntryThunkKind::Void6, Arm64ECStandardEntryThunkKind::NoFPVoid6, Arm64ECStandardEntryThunkKind::NoFPCRVoid6},
    {Arm64ECStandardEntryThunkKind::Int6, Arm64ECStandardEntryThunkKind::NoFPInt6, Arm64ECStandardEntryThunkKind::NoFPCRInt6},
    {Arm64ECStandardEntryThunkKind::Void7, Arm64ECStandardEntryThunkKind::NoFPVoid7, Arm64ECStandardEntryThunkKind::NoFPCRVoid7},
    {Arm64ECStandardEntryThunkKind::Int7, Arm64ECStandardEntryThunkKind::NoFPInt7, Arm64ECStandardEntryThunkKind::NoFPCRInt7},
    {Arm64ECStandardEntryThunkKind::Void8, Arm64ECStandardEntryThunkKind::NoFPVoid8, Arm64ECStandardEntryThunkKind::NoFPCRVoid8},
    {Arm64ECStandardEntryThunkKind::Int8, Arm64ECStandardEntryThunkKind::NoFPInt8, Arm64ECStandardEntryThunkKind::NoFPCRInt8},
    {Arm64ECStandardEntryThunkKind::Sret0, Arm64ECStandardEntryThunkKind::NoFPSret0, Arm64ECStandardEntryThunkKind::NoFPCRSret0},
    {Arm64ECStandardEntryThunkKind::Sret1, Arm64ECStandardEntryThunkKind::NoFPSret1, Arm64ECStandardEntryThunkKind::NoFPCRSret1},
    {Arm64ECStandardEntryThunkKind::Sret2, Arm64ECStandardEntryThunkKind::NoFPSret2, Arm64ECStandardEntryThunkKind::NoFPCRSret2},
    {Arm64ECStandardEntryThunkKind::Sret3, Arm64ECStandardEntryThunkKind::NoFPSret3, Arm64ECStandardEntryThunkKind::NoFPCRSret3},
  };
  for (const auto [Base, NoFP, NoFPCR] : Triples) {
    CHECK_FALSE(IsNoFPFusedEntryKind(Base));
    CHECK_FALSE(IsNoFPCRFusedEntryKind(Base));
    CHECK_FALSE(IsZeroFPCRFusedEntryKind(Base));
    CHECK(IsNoFPFusedEntryKind(NoFP));
    CHECK_FALSE(IsNoFPCRFusedEntryKind(NoFP));
    CHECK(IsZeroFPCRFusedEntryKind(NoFP));
    CHECK_FALSE(IsNoFPFusedEntryKind(NoFPCR));
    CHECK(IsNoFPCRFusedEntryKind(NoFPCR));
    CHECK(IsZeroFPCRFusedEntryKind(NoFPCR));
    CHECK(ToNoFPFusedEntryKind(Base) == NoFP);
    CHECK(ToNoFPFusedEntryKind(NoFP) == Arm64ECStandardEntryThunkKind::None);
    CHECK(ToNoFPFusedEntryKind(NoFPCR) == Arm64ECStandardEntryThunkKind::None);
    CHECK(ToNoFPCRFusedEntryKind(Base) == NoFPCR);
    CHECK(ToNoFPCRFusedEntryKind(NoFP) == Arm64ECStandardEntryThunkKind::None);
    CHECK(ToNoFPCRFusedEntryKind(NoFPCR) == Arm64ECStandardEntryThunkKind::None);
    CHECK(BaseFusedEntryKind(NoFP) == Base);
    CHECK(BaseFusedEntryKind(NoFPCR) == Base);
    CHECK(BaseFusedEntryKind(Base) == Base);
  }

  // Mixed Int+FP thunks and None must never promote to NoFP or NoFPCR.
  for (const auto FpKind : {
         Arm64ECStandardEntryThunkKind::None,
         Arm64ECStandardEntryThunkKind::VoidFmovS0S1,
         Arm64ECStandardEntryThunkKind::IntFmovS0S1,
         Arm64ECStandardEntryThunkKind::VoidFmovS0S1_S1S2_S2S3,
         Arm64ECStandardEntryThunkKind::IntFmovS0S2_S1S3,
         Arm64ECStandardEntryThunkKind::IntFmovD0D1,
         Arm64ECStandardEntryThunkKind::VoidFmovD0D2,
       }) {
    CHECK_FALSE(IsNoFPFusedEntryKind(FpKind));
    CHECK_FALSE(IsNoFPCRFusedEntryKind(FpKind));
    CHECK_FALSE(IsZeroFPCRFusedEntryKind(FpKind));
    CHECK(ToNoFPFusedEntryKind(FpKind) == Arm64ECStandardEntryThunkKind::None);
    CHECK(ToNoFPCRFusedEntryKind(FpKind) == Arm64ECStandardEntryThunkKind::None);
    CHECK(BaseFusedEntryKind(FpKind) == FpKind);
  }

  // Verify deduplicated page collection across hop wrapper, RO IAT, straddling body, and 2 sub-targets.
  FEXCore::Arm64ECFastLeafHopChain Chain {};
  Chain.EntryAddr = 0x1000'1000ULL;
  Chain.HopCount = 1;
  Chain.HopSiteBytes[0] = 12;
  Chain.IatSlotAddr[0] = 0x1000'5008ULL;
  Chain.HopTargetAddr[0] = 0x2000'1FF0ULL;
  Chain.ResolvedAddr = 0x2000'1FF0ULL; // straddles 0x20001000 and 0x20002000
  const std::array<uint64_t, 2> SubTargets {0x2000'4000ULL, 0x2000'6000ULL};
  const std::array<uint32_t, 2> SubBytes {32U, 16U};
  std::array<uint64_t, 12> Pages {};
  size_t PageCount = 0;
  REQUIRE(FEXCore::CollectArm64ECNoFPLeafPages(Chain, /*ResolvedBodyBytes=*/64U, 2, SubTargets, SubBytes, Pages, PageCount));
  CHECK(PageCount == 6); // 0x10001000, 0x10005000, 0x20001000, 0x20002000, 0x20004000, 0x20006000

  // Capacity overflow must fail closed.
  std::array<uint64_t, 4> SmallPages {};
  size_t SmallCount = 0;
  CHECK_FALSE(FEXCore::CollectArm64ECNoFPLeafPages(Chain, 64U, 2, SubTargets, SubBytes, SmallPages, SmallCount));
}

TEST_CASE("Arm64EC VerifyArm64ECNoFPLeaf - positive & adversarial negative cases") {
  constexpr uint64_t BasePc = 0x0000'7FF8'1000'4000ULL;
  constexpr uint32_t kRet = 0xD65F03C0U;

  SECTION("Accepts real memcpy/memset/strlen/memcmp AdvSIMD v0..v5 loops, DC ZVA, and stack frames") {
    // memcpy loop using q0/q1 (rejected by VerifyArm64ECPureLeafSafety due to loops + AdvSIMD + multi-write).
    const std::vector<uint32_t> MemcpyLoop {
      0xF100405FU, // cmp x2, #16
      0x540000C3U, // b.lo +24 -> idx 7 (ret)
      0x3CC10420U, // ldr q0, [x1], #16
      0x3C810400U, // str q0, [x0], #16
      0xF1004042U, // subs x2, x2, #16
      0xF100405FU, // cmp x2, #16
      0x54FFFF82U, // b.hs -16 -> idx 2
      kRet,        // ret
    };
    CHECK(FEXCore::VerifyArm64ECPureLeafSafety(MemcpyLoop.data(), MemcpyLoop.size()).Safety == FEXCore::Arm64ECPureLeafSafety::Unsafe);
    const auto MemcpyRes = FEXCore::VerifyArm64ECNoFPLeaf(MemcpyLoop.data(), MemcpyLoop.size(), BasePc);
    CHECK(MemcpyRes.Verified);
    CHECK(MemcpyRes.VerifiedBytes == MemcpyLoop.size() * 4U);
    CHECK(MemcpyRes.SubTargetCount == 0);

    // memset with dup v0.16b, w8 + stp q0, q0 + dc zva + integer AdvSIMD ops strictly in v0..v5.
    const std::vector<uint32_t> AdvSimdKitchenSink {
      0xA9BE7BFDU, // stp x29, x30, [sp, #-32]!
      0xA90153F3U, // stp x19, x20, [sp, #16]
      0x910003FDU, // mov x29, sp
      0xD50B7420U, // dc zva, x0
      0x4E010D00U, // dup v0.16b, w8
      0x4E010420U, // dup v0.16b, v1.b[0]
      0x5E010420U, // mov b0, v1.b[0]
      0x4E031C40U, // ins v0.b[1], w2
      0x6E031420U, // ins v0.b[1], v1.b[2]
      0x0E013C20U, // umov w0, v1.b[0]
      0x4E022C20U, // smov x0, v1.h[0]
      0x4F00E400U, // movi v0.16b, #0
      0x6F00E400U, // movi v0.2d, #0
      0x6F000400U, // mvni v0.4s, #0
      0x1E270020U, // fmov s0, w1
      0x1E260020U, // fmov w0, s1
      0x9E670020U, // fmov d0, x1
      0x9E660020U, // fmov x0, d1
      0x9EAF0020U, // fmov v0.d[1], x1
      0x9EAE0020U, // fmov x0, v1.d[1]
      0x4E228420U, // add v0.16b, v1.16b, v2.16b
      0x6EE28420U, // sub v0.2d, v1.2d, v2.2d
      0x4E221C20U, // and v0.16b, v1.16b, v2.16b
      0x4EA21C20U, // orr v0.16b, v1.16b, v2.16b
      0x6E221C20U, // eor v0.16b, v1.16b, v2.16b
      0x6E621C20U, // bsl v0.16b, v1.16b, v2.16b
      0x6E228C20U, // cmeq v0.16b, v1.16b, v2.16b
      0x4E209820U, // cmeq v0.16b, v1.16b, #0
      0x4E208820U, // cmgt v0.16b, v1.16b, #0
      0x6E208820U, // cmge v0.16b, v1.16b, #0
      0x4E20A820U, // cmlt v0.16b, v1.16b, #0
      0x6E209820U, // cmle v0.16b, v1.16b, #0
      0x6E31A820U, // uminv b0, v1.16b
      0x6E30A820U, // umaxv b0, v1.16b
      0x4E31B820U, // addv b0, v1.16b
      0x4EE2BC20U, // addp v0.2d, v1.2d, v2.2d
      0x4F445420U, // shl v0.2d, v1.2d, #4
      0x6F0D0420U, // ushr v0.16b, v1.16b, #3
      0x0F0C8420U, // shrn v0.8b, v1.8h, #4
      0x6E205820U, // mvn v0.16b, v1.16b
      0x4E205820U, // cnt v0.16b, v1.16b
      0x4E200820U, // rev64 v0.16b, v1.16b
      0x0E212820U, // xtn v0.8b, v1.8h
      0x4E021820U, // uzp1 v0.16b, v1.16b, v2.16b
      0x4E027820U, // zip2 v0.16b, v1.16b, v2.16b
      0x6E022020U, // ext v0.16b, v1.16b, v2.16b, #4
      0x4E032020U, // tbl v0.16b, {v1.16b, v2.16b}, v3.16b
      0x4CDFA000U, // ld1 {v0.16b, v1.16b}, [x0], #32
      0x4C9FA000U, // st1 {v0.16b, v1.16b}, [x0], #32
      0x4D40C000U, // ld1r {v0.16b}, [x0]
      0x3DC00420U, // ldr q0, [x1, #16]
      0x3C810400U, // str q0, [x0], #16
      0xAD810400U, // stp q0, q1, [x0, #32]!
      0x6CC107E0U, // ldp d0, d1, [sp], #16
      0xA94153F3U, // ldp x19, x20, [sp, #16]
      0xD10043FFU, // sub sp, sp, #16
      0x910003BFU, // mov sp, x29
      0xF94007BEU, // ldr x30, [x29, #8]
      0xA8C27BFDU, // ldp x29, x30, [sp], #32
      kRet,
    };
    const auto SinkRes = FEXCore::VerifyArm64ECNoFPLeaf(AdvSimdKitchenSink.data(), AdvSimdKitchenSink.size(), BasePc);
    CHECK(SinkRes.Verified);
    CHECK(SinkRes.VerifiedBytes == AdvSimdKitchenSink.size() * 4U);
  }

  SECTION("Tracks up to 2 deduplicated depth-1 direct bl / out-of-range tail b sub-targets") {
    // bl +0x1000 (offset +1024 insns), bl +0x1000 (duplicate), b -0x800 (offset -512 insns).
    const uint32_t BlHelperA = 0x94000000U | (1024U & 0x03FFFFFFU);
    const uint32_t BlHelperA2 = 0x94000000U | (1023U & 0x03FFFFFFU); // same target from idx 1
    const uint32_t TailBHelperB = 0x14000000U | (static_cast<uint32_t>(-512) & 0x03FFFFFFU);
    const std::vector<uint32_t> WithSubTargets {BlHelperA, BlHelperA2, TailBHelperB};
    const auto Res = FEXCore::VerifyArm64ECNoFPLeaf(WithSubTargets.data(), WithSubTargets.size(), BasePc, /*AllowSubTargets=*/true);
    CHECK(Res.Verified);
    CHECK(Res.VerifiedBytes == 12U);
    CHECK(Res.SubTargetCount == 2);
    CHECK(Res.SubTargets[0] == BasePc + 1024ULL * 4ULL);
    CHECK(Res.SubTargets[1] == BasePc + 8ULL - 512ULL * 4ULL);

    // Must reject sub-targets when AllowSubTargets == false (depth-1 verification).
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(WithSubTargets.data(), WithSubTargets.size(), BasePc, /*AllowSubTargets=*/false).Verified);

    // Must reject > 2 distinct sub-targets.
    const uint32_t BlHelperC = 0x94000000U | (2048U & 0x03FFFFFFU);
    const std::vector<uint32_t> TooManySubs {BlHelperA, BlHelperC, TailBHelperB};
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(TooManySubs.data(), TooManySubs.size(), BasePc, /*AllowSubTargets=*/true).Verified);

    // Must reject `bl` with no `ret` or tail `b` exit.
    const std::vector<uint32_t> BlNoExit {BlHelperA, 0xD503201FU};
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(BlNoExit.data(), BlNoExit.size(), BasePc, /*AllowSubTargets=*/true).Verified);
  }

  SECTION("Rejects EVERY FP instruction, v6..v31 access, system/trap/indirect/SVE, and disallowed GPR write") {
    struct BadInsnCase {
      const char* Name;
      uint32_t Insn;
    };
    const BadInsnCase Cases[] = {
      {"fadd s0,s1,s2", 0x1E222820U},
      {"fsub d0,d1,d2", 0x1E623820U},
      {"fmul s0,s1,s2", 0x1E220820U},
      {"fdiv s0,s1,s2", 0x1E221820U},
      {"fmadd s0,s1,s2,s3", 0x1F020C20U},
      {"fmin s0,s1,s2", 0x1E225820U},
      {"fcmp s0,s1", 0x1E212000U},
      {"scvtf s0,w0", 0x1E220000U},
      {"ucvtf d0,x0", 0x9E630000U},
      {"fcvtzs w0,s0", 0x1E380000U},
      {"fcvt d0,s0", 0x1E22C000U},
      {"frintn s0,s1", 0x1E244020U},
      {"fsqrt s0,s1", 0x1E21C020U},
      {"fabs s0,s1", 0x1E20C020U},
      {"fneg d0,d1", 0x1E614020U},
      {"fmov s0,s1", 0x1E204020U},
      {"fmov d0,d1", 0x1E604020U},
      {"fmov s0,#1.0", 0x1E2E1000U},
      {"fadd v0.4s", 0x4E22D420U},
      {"fmulx v0.4s", 0x4E22DC20U},
      {"fcmeq v0.4s", 0x4E22E420U},
      {"fmaxv s0,v1.4s", 0x6E30F820U},
      {"fmov v0.4s,#1.0", 0x4F03F600U},
      {"fmov v0.2d,#1.0", 0x6F03F600U},
      {"scvtf v0.4s,#4", 0x4F3CE420U},
      {"fcvtzs v0.4s,#4", 0x4F3CFC20U},
      {"fcvtns v0.4s", 0x4E21A820U},
      {"ldr q6,[x0]", 0x3DC00006U},
      {"str q6,[x0]", 0x3D800006U},
      {"stp q5,q6,[x0]", 0xAD001805U},
      {"ldp q0,q6,[sp]", 0xAD401BE0U},
      {"ld1 {v4..v6},[x0]", 0x4C406004U},
      {"ld1r {v6},[x0]", 0x4D40C006U},
      {"ld2r {v5,v6},[x0]", 0x4D60C005U},
      {"ld3r {v5..v7},[x0]", 0x4D40E005U},
      {"ld1r invalid S=1", 0x4D40D005U},
      {"dup v6.16b,w0", 0x4E010C06U},
      {"add v6,v0,v1", 0x4E218406U},
      {"add v0,v6,v1", 0x4E2184C0U},
      {"add v0,v0,v6", 0x4E268400U},
      {"movi v6.16b,#0", 0x4F00E406U},
      {"tbl v0,{v5,v6},v1", 0x4E0120A0U},
      {"fmov d6,x0", 0x9E670006U},
      {"fmov x0,d6", 0x9E6600C0U},
      {"ldr q16,[x0]", 0x3DC00010U},
      {"mrs x0,fpcr", 0xD53B4400U},
      {"msr fpcr,x0", 0xD51B4400U},
      {"svc #0", 0xD4000001U},
      {"brk #0", 0xD4200000U},
      {"hlt #0", 0xD4400000U},
      {"udf #0", 0x00000000U},
      {"br x16", 0xD61F0200U},
      {"blr x16", 0xD63F0200U},
      {"ret x1", 0xD65F0020U},
      {"wfe", 0xD503205FU},
      {"wfi", 0xD503207FU},
      {"sve add z0,z1,z2", 0x04A20020U},
      {"add x18,x0,#1", 0x91000412U},
      {"add x13,x0,#1", 0x9100040DU},
      {"add x14,x0,#1", 0x9100040EU},
      {"add x23,x0,#1", 0x91000417U},
      {"add x24,x0,#1", 0x91000418U},
      {"add x28,x0,#1", 0x9100041CU},
      {"ldr x18,[x0]", 0xF9400012U},
      {"ldp x0,x23,[sp]", 0xA9405FE0U},
      {"umov w18,v0.b[0]", 0x0E013C12U},
      {"fmov x28,d0", 0x9E66001CU},
      {"str x0,[x18],#8", 0xF8008640U},
      {"ldr x30,[x0,#0x50]", 0xF940281EU},
      {"adrp x30,#0", 0x9000001EU},
      {"mov x30,x1", 0xAA0103FEU},
      {"mov sp,x0", 0x9100001FU},
      {"mov x29,x0", 0x9100001DU},
      {"and sp,x0,#~15", 0x927CE01FU},
      {"pacga x0,x1,x2", 0x9AC23020U},
    };
    for (const auto& Case : Cases) {
      INFO("Must reject: " << Case.Name);
      const uint32_t Seq[2] {Case.Insn, kRet};
      CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(Seq, 2, BasePc).Verified);
    }

    // Closed loop with zero exit must fail.
    const uint32_t InfLoop[2] {0x91000400U, 0x17FFFFFFU}; // add x0,x0,#1; b -4
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(InfLoop, 2, BasePc).Verified);

    // >256 instructions without ret must fail.
    std::vector<uint32_t> TooLong(257, 0xD503201FU);
    TooLong.back() = kRet;
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(TooLong.data(), TooLong.size(), BasePc).Verified);

    // Conditional branch out of range must fail.
    const uint32_t BadCond[2] {0xB4000200U, kRet}; // cbz x0, +64 (past end)
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(BadCond, 2, BasePc).Verified);
  }
}

TEST_CASE("Arm64EC VerifyArm64ECNoFPCRBody - separates NoFPCR from NoQSave and widens limits") {
  constexpr uint64_t BasePc = 0x0000'7FF8'1000'4000ULL;
  constexpr uint32_t kRet = 0xD65F03C0U;

  SECTION("Volatile-only v0..v5 SIMD reports Verified=true, NeedsQSave=false") {
    const uint32_t Seq[] {
      0x3DC00000U, // ldr q0, [x0]
      0x4E218400U, // add v0.16b, v0.16b, v1.16b
      0x3D800000U, // str q0, [x0]
      kRet,
    };
    const auto Res = FEXCore::VerifyArm64ECNoFPCRBody(Seq, std::size(Seq), BasePc);
    CHECK(Res.Verified);
    CHECK_FALSE(Res.NeedsQSave);
    CHECK(Res.VerifiedBytes == sizeof(Seq));
  }

  SECTION("Non-volatile v6..v31 integer/memory SIMD reports Verified=true, NeedsQSave=true") {
    struct QSaveCase {
      const char* Name;
      uint32_t Insn;
    };
    const QSaveCase Cases[] = {
      {"ldr q6,[x0]", 0x3DC00006U},
      {"str q6,[x0]", 0x3D800006U},
      {"stp q5,q6,[x0]", 0xAD001805U},
      {"ldp q0,q6,[sp]", 0xAD401BE0U},
      {"ld1 {v4..v6},[x0]", 0x4C406004U},
      {"ld1r {v6},[x0]", 0x4D40C006U},
      {"dup v6.16b,w0", 0x4E010C06U},
      {"add v6,v0,v1", 0x4E218406U},
      {"add v0,v6,v1", 0x4E2184C0U},
      {"add v0,v0,v6", 0x4E268400U},
      {"movi v6.16b,#0", 0x4F00E406U},
      {"tbl v0,{v5,v6},v1", 0x4E0120A0U},
      {"fmov d6,x0", 0x9E670006U},
      {"fmov x0,d6", 0x9E6600C0U},
      {"ldr q16,[x0]", 0x3DC00010U},
    };
    for (const auto& Case : Cases) {
      INFO("Must classify as NoFPCR + NeedsQSave: " << Case.Name);
      const uint32_t Seq[2] {Case.Insn, kRet};
      const auto Res = FEXCore::VerifyArm64ECNoFPCRBody(Seq, 2, BasePc);
      CHECK(Res.Verified);
      CHECK(Res.NeedsQSave);
      // Strict NoFPLeaf must still reject it.
      CHECK_FALSE(FEXCore::VerifyArm64ECNoFPLeaf(Seq, 2, BasePc).Verified);
    }
  }

  SECTION("Rejects EVERY FP / FPCR-sensitive / system / trap / indirect / SVE instruction even in NoFPCR mode") {
    struct BadFPCRCase {
      const char* Name;
      uint32_t Insn;
    };
    const BadFPCRCase Cases[] = {
      {"fadd s0,s1,s2", 0x1E222820U},
      {"fsub d6,d7,d8", 0x1E6838E6U},
      {"fmul s0,s1,s2", 0x1E220820U},
      {"fdiv d0,d1,d2", 0x1E621820U},
      {"fmadd s0,s1,s2,s3", 0x1F020C20U},
      {"fmax s0,s1,s2", 0x1E224820U},
      {"fmin s0,s1,s2", 0x1E225820U},
      {"fcmp s0,s1", 0x1E212000U},
      {"scvtf s0,w0", 0x1E220000U},
      {"ucvtf d0,x0", 0x9E630000U},
      {"fcvtzs w0,s0", 0x1E380000U},
      {"fcvt d0,s0", 0x1E22C000U},
      {"frintn s0,s1", 0x1E244020U},
      {"fsqrt s0,s1", 0x1E21C020U},
      {"fabs s0,s1", 0x1E20C020U},
      {"fneg d0,d1", 0x1E614020U},
      {"fmov s0,s1", 0x1E204020U},
      {"fmov d6,d7", 0x1E6040E6U},
      {"fmov s0,#1.0", 0x1E2E1000U},
      {"fadd v6.4s,v7.4s,v8.4s", 0x4E28D4E6U},
      {"fmla v0.4s,v1.4s,v2.4s", 0x4E22CC20U},
      {"fmulx v0.4s,v1.4s,v2.4s", 0x4E22DC20U},
      {"fcmeq v0.4s,v1.4s,v2.4s", 0x4E22E420U},
      {"fmaxv s0,v1.4s", 0x6E30F820U},
      {"fmov v0.4s,#1.0", 0x4F03F600U},
      {"scvtf v0.4s,#4", 0x4F3CE420U},
      {"fcvtzs v0.4s,#4", 0x4F3CFC20U},
      {"fcvtns v0.4s,v1.4s", 0x4E21A820U},
      {"sqadd v0.16b,v1.16b,v2.16b", 0x4E220C20U},
      {"mrs x0,fpcr", 0xD53B4400U},
      {"msr fpcr,x0", 0xD51B4400U},
      {"mrs x0,fpsr", 0xD53B4420U},
      {"msr fpsr,x0", 0xD51B4420U},
      {"svc #0", 0xD4000001U},
      {"brk #0", 0xD4200000U},
      {"blr x16", 0xD63F0200U},
      {"br x16", 0xD61F0200U},
      {"ret x1", 0xD65F0020U},
      {"sve add z0,z1,z2", 0x04A20020U},
      {"add x18,x0,#1", 0x91000412U},
    };
    for (const auto& Case : Cases) {
      INFO("Must reject in NoFPCR: " << Case.Name);
      const uint32_t Seq[2] {Case.Insn, kRet};
      CHECK_FALSE(FEXCore::VerifyArm64ECNoFPCRBody(Seq, 2, BasePc).Verified);
    }
  }

  SECTION("Supports widened body length (up to 1024 insns) and up to 16 deduplicated sub-targets + self-recursion") {
    std::vector<uint32_t> Medium(512, 0xD503201FU);
    Medium.back() = kRet;
    const auto MedRes = FEXCore::VerifyArm64ECNoFPCRBody(Medium.data(), Medium.size(), BasePc);
    CHECK(MedRes.Verified);
    CHECK_FALSE(MedRes.NeedsQSave);
    CHECK(MedRes.VerifiedBytes == 512U * 4U);

    // >1024 instructions without ret must fail.
    std::vector<uint32_t> TooLong(1025, 0xD503201FU);
    TooLong.back() = kRet;
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPCRBody(TooLong.data(), TooLong.size(), BasePc).Verified);

    // 16 distinct bl sub-targets + duplicate + self-recursion bl BasePc must succeed.
    std::vector<uint32_t> ManyCalls;
    for (int32_t i = 0; i < 16; ++i) {
      const int32_t OffsetInsns = 2048 + i * 64 - static_cast<int32_t>(ManyCalls.size());
      ManyCalls.push_back(0x94000000U | (static_cast<uint32_t>(OffsetInsns) & 0x03FFFFFFU));
    }
    // Duplicate of sub-target 0
    ManyCalls.push_back(0x94000000U | (static_cast<uint32_t>(2048 - static_cast<int32_t>(ManyCalls.size())) & 0x03FFFFFFU));
    // Direct self-recursion: bl BasePc
    ManyCalls.push_back(0x94000000U | (static_cast<uint32_t>(-static_cast<int32_t>(ManyCalls.size())) & 0x03FFFFFFU));
    ManyCalls.push_back(kRet);
    const auto ManyRes = FEXCore::VerifyArm64ECNoFPCRBody(ManyCalls.data(), ManyCalls.size(), BasePc, /*AllowSubTargets=*/true);
    CHECK(ManyRes.Verified);
    CHECK(ManyRes.SubTargetCount == 16);

    // 17th distinct sub-target must fail.
    ManyCalls.pop_back();
    ManyCalls.push_back(0x94000000U | (static_cast<uint32_t>(4096 - static_cast<int32_t>(ManyCalls.size())) & 0x03FFFFFFU));
    ManyCalls.push_back(kRet);
    CHECK_FALSE(FEXCore::VerifyArm64ECNoFPCRBody(ManyCalls.data(), ManyCalls.size(), BasePc, /*AllowSubTargets=*/true).Verified);
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("Arm64EC ExitFunctionECFusedNoFP_* - VIXL functional, cold-path & benchmark verification") {
  using namespace ARMEmitter;

  constexpr size_t BufSize = 64 * 1024;
  uint8_t* Buf = static_cast<uint8_t*>(mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Buf != MAP_FAILED);

  ARMEmitter::Emitter Emit(Buf, BufSize);
  const auto Align16 = [&]() {
    while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
      Emit.nop();
    }
  };
  const auto EmitBranchTo = [&](uint64_t TargetPC) {
    const int64_t Diff = static_cast<int64_t>(TargetPC) - Emit.GetCursorAddress<int64_t>();
    Emit.b(static_cast<uint32_t>(Diff >> 2));
  };
  const auto EmitSentinel = [&](uint16_t Tag) -> uint64_t {
    Align16();
    const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
    Emit.movz(Size::i64Bit, Reg::r20, Tag);
    Emit.br(XReg::x21);
    return PC;
  };

  constexpr uint16_t kOutFastRet = 1;
  constexpr uint16_t kOutSuspend = 2;
  constexpr uint16_t kOutMisaligned = 3;
  constexpr uint16_t kOutCheckTargetEC = 4;

  const uint64_t SentinelFastRet = EmitSentinel(kOutFastRet);
  const uint64_t SentinelSuspend = EmitSentinel(kOutSuspend);
  const uint64_t SentinelMisaligned = EmitSentinel(kOutMisaligned);
  const uint64_t SentinelCheckTargetEC = EmitSentinel(kOutCheckTargetEC);

  // Shared ExitFunctionECFusedFastReturn matching Module.S (with AFP cleanup in fused_ret_slow).
  Align16();
  const uint64_t FusedFastRetPC = Emit.GetCursorAddress<uint64_t>();
  BiDirectionalLabel l_FusedFastRet;
  ForwardLabel l_FusedRetSlow;
  (void)Emit.Bind(&l_FusedFastRet);
  Emit.ldr(XReg::x15, XReg::x18, 0x1788);
  (void)Emit.cbz(Size::i64Bit, Reg::r15, &l_FusedRetSlow);
  Emit.ldr(XReg::x16, XReg::x15, 0x30);
  Emit.ldr(XReg::x10, XReg::x15, 0x8);
  (void)Emit.cbz(Size::i64Bit, Reg::r16, &l_FusedRetSlow);
  Emit.ldr(XReg::x17, XReg::x16, 0xB0);
  Emit.ldp<IndexType::OFFSET>(XReg::x11, XReg::x12, XReg::x17, 0);
  Emit.sub(Size::i64Bit, Reg::r11, Reg::r11, Reg::r30);
  (void)Emit.cbnz(Size::i64Bit, Reg::r11, &l_FusedRetSlow);
  (void)Emit.cbz(Size::i64Bit, Reg::r12, &l_FusedRetSlow);
  Emit.str(XReg::x16, XReg::x16, 0xB8);
  Emit.movz(Size::i32Bit, Reg::r11, 1);
  Emit.strb(WReg::w11, XReg::x15, 0);
  Emit.mov(XReg::x28, XReg::x16);
  Emit.add(Size::i64Bit, Reg::r23, Reg::rsp, 0);
  Emit.add(Size::i64Bit, Reg::rsp, Reg::r10, 0);
  Emit.mov(XReg::x10, XReg::x30);
  Emit.add(Size::i64Bit, Reg::r17, Reg::r17, 0x10);
  Emit.ret(XReg::x12);
  (void)Emit.Bind(&l_FusedRetSlow);
  {
    ForwardLabel l_DoneSlowAFP;
    (void)Emit.cbz(Size::i64Bit, Reg::r15, &l_DoneSlowAFP);
    (void)Emit.cbz(Size::i64Bit, Reg::r16, &l_DoneSlowAFP);
    Emit.ldrb(WReg::w17, XReg::x16, 0x534);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_DoneSlowAFP);
    Emit.mrs(Reg::r17, SystemRegister::FPCR);
    Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
    Emit.msr(SystemRegister::FPCR, Reg::r17);
    Emit.strb(WReg::zr, XReg::x16, 0x534);
    (void)Emit.Bind(&l_DoneSlowAFP);
  }
  Emit.mov(XReg::x9, XReg::x30);
  EmitBranchTo(SentinelCheckTargetEC);

  // Cold ExitFunctionNoFPSuspendPoint & ExitFunctionNoFPMisaligned matching Module.S.
  Align16();
  const uint64_t NoFPSuspendPC = Emit.GetCursorAddress<uint64_t>();
  {
    ForwardLabel l_NoAFP;
    Emit.ldrb(WReg::w17, XReg::x28, 0x534);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
    Emit.mrs(Reg::r17, SystemRegister::FPCR);
    Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
    Emit.msr(SystemRegister::FPCR, Reg::r17);
    Emit.strb(WReg::zr, XReg::x28, 0x534);
    (void)Emit.Bind(&l_NoAFP);
    EmitBranchTo(SentinelSuspend);
  }

  Align16();
  const uint64_t NoFPMisalignedPC = Emit.GetCursorAddress<uint64_t>();
  {
    ForwardLabel l_NoAFP;
    Emit.ldrb(WReg::w17, XReg::x28, 0x534);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
    Emit.mrs(Reg::r17, SystemRegister::FPCR);
    Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
    Emit.msr(SystemRegister::FPCR, Reg::r17);
    Emit.strb(WReg::zr, XReg::x28, 0x534);
    (void)Emit.Bind(&l_NoAFP);
    EmitBranchTo(SentinelMisaligned);
  }

  auto EmitStdFused = [&](uint32_t Arity, bool CopyRet, bool IsSret, uint32_t SretShifts) -> uint64_t {
    Align16();
    const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
    ForwardLabel l_NoAFP, l_NoSusp, l_Aligned;
    Emit.ldrb(WReg::w17, XReg::x28, 0x534);
    Emit.ldr(XReg::x16, XReg::x18, 0x1788);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoAFP);
    Emit.mrs(Reg::r17, SystemRegister::FPCR);
    Emit.and_(Size::i64Bit, Reg::r17, Reg::r17, ~uint64_t {6});
    Emit.msr(SystemRegister::FPCR, Reg::r17);
    Emit.strb(WReg::zr, XReg::x28, 0x534);
    (void)Emit.Bind(&l_NoAFP);
    Emit.strb(WReg::zr, XReg::x16, 0);
    Emit.ldr(WReg::w17, XReg::x28, 0x530);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoSusp);
    EmitBranchTo(SentinelSuspend);
    (void)Emit.Bind(&l_NoSusp);
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    (void)Emit.tbnz(Reg::r4, 3, &l_Aligned);
    EmitBranchTo(SentinelMisaligned);
    (void)Emit.Bind(&l_Aligned);
    Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    if (IsSret) {
      Emit.stp<IndexType::PRE>(QReg::q6, QReg::q7, XReg::rsp, -192);
      Emit.stp<IndexType::OFFSET>(QReg::q8, QReg::q9, XReg::rsp, 32);
      Emit.stp<IndexType::OFFSET>(QReg::q10, QReg::q11, XReg::rsp, 64);
      Emit.stp<IndexType::OFFSET>(QReg::q12, QReg::q13, XReg::rsp, 96);
      Emit.stp<IndexType::OFFSET>(QReg::q14, QReg::q15, XReg::rsp, 128);
      Emit.str(XReg::x19, XReg::rsp, 160);
      Emit.stp<IndexType::OFFSET>(XReg::x29, XReg::x30, XReg::rsp, 168);
      Emit.add(Size::i64Bit, Reg::r29, Reg::rsp, 168);
      Emit.mov(XReg::x19, XReg::x0);
      Emit.mov(XReg::x8, XReg::x0);
      if (SretShifts >= 1) {
        Emit.mov(XReg::x0, XReg::x1);
      }
      if (SretShifts >= 2) {
        Emit.mov(XReg::x1, XReg::x2);
      }
      if (SretShifts >= 3) {
        Emit.mov(XReg::x2, XReg::x3);
      }
      Emit.blr(XReg::x9);
      Emit.mov(XReg::x8, XReg::x19);
      Emit.ldp<IndexType::OFFSET>(XReg::x29, XReg::x30, XReg::rsp, 168);
      Emit.ldr(XReg::x19, XReg::rsp, 160);
      Emit.ldp<IndexType::OFFSET>(QReg::q14, QReg::q15, XReg::rsp, 128);
      Emit.ldp<IndexType::OFFSET>(QReg::q12, QReg::q13, XReg::rsp, 96);
      Emit.ldp<IndexType::OFFSET>(QReg::q10, QReg::q11, XReg::rsp, 64);
      Emit.ldp<IndexType::OFFSET>(QReg::q8, QReg::q9, XReg::rsp, 32);
      Emit.ldp<IndexType::POST>(QReg::q6, QReg::q7, XReg::rsp, 192);
    } else {
      Emit.stp<IndexType::PRE>(QReg::q6, QReg::q7, XReg::rsp, -176);
      Emit.stp<IndexType::OFFSET>(QReg::q8, QReg::q9, XReg::rsp, 32);
      Emit.stp<IndexType::OFFSET>(QReg::q10, QReg::q11, XReg::rsp, 64);
      Emit.stp<IndexType::OFFSET>(QReg::q12, QReg::q13, XReg::rsp, 96);
      Emit.stp<IndexType::OFFSET>(QReg::q14, QReg::q15, XReg::rsp, 128);
      Emit.stp<IndexType::OFFSET>(XReg::x29, XReg::x30, XReg::rsp, 160);
      Emit.add(Size::i64Bit, Reg::r29, Reg::rsp, 160);
      if (Arity == 6) {
        Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
      } else if (Arity == 8) {
        Emit.ldp<IndexType::OFFSET>(XReg::x6, XReg::x7, XReg::x4, 0x30);
        Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
      }
      Emit.blr(XReg::x9);
      if (CopyRet) {
        Emit.mov(XReg::x8, XReg::x0);
      }
      Emit.ldp<IndexType::OFFSET>(XReg::x29, XReg::x30, XReg::rsp, 160);
      Emit.ldp<IndexType::OFFSET>(QReg::q14, QReg::q15, XReg::rsp, 128);
      Emit.ldp<IndexType::OFFSET>(QReg::q12, QReg::q13, XReg::rsp, 96);
      Emit.ldp<IndexType::OFFSET>(QReg::q10, QReg::q11, XReg::rsp, 64);
      Emit.ldp<IndexType::OFFSET>(QReg::q8, QReg::q9, XReg::rsp, 32);
      Emit.ldp<IndexType::POST>(QReg::q6, QReg::q7, XReg::rsp, 176);
    }
    (void)Emit.b(&l_FusedFastRet);
    return PC;
  };

  auto EmitNoFPFused = [&](uint32_t Arity, bool CopyRet, bool IsSret, uint32_t SretShifts) -> uint64_t {
    Align16();
    const uint64_t PC = Emit.GetCursorAddress<uint64_t>();
    ForwardLabel l_NoSusp, l_Aligned;
    Emit.ldr(XReg::x16, XReg::x18, 0x1788);
    Emit.strb(WReg::zr, XReg::x16, 0);
    Emit.ldr(WReg::w17, XReg::x28, 0x530);
    (void)Emit.cbz(Size::i32Bit, Reg::r17, &l_NoSusp);
    EmitBranchTo(NoFPSuspendPC);
    (void)Emit.Bind(&l_NoSusp);
    Emit.add(Size::i64Bit, Reg::r4, Reg::rsp, 0);
    (void)Emit.tbnz(Reg::r4, 3, &l_Aligned);
    EmitBranchTo(NoFPMisalignedPC);
    (void)Emit.Bind(&l_Aligned);
    Emit.ldr<IndexType::POST>(XReg::x30, XReg::x4, 8);
    Emit.add(Size::i64Bit, Reg::rsp, Reg::r4, 0);
    if (IsSret) {
      Emit.stp<IndexType::PRE>(XReg::x29, XReg::x30, XReg::rsp, -32);
      Emit.str(XReg::x19, XReg::rsp, 16);
      Emit.add(Size::i64Bit, Reg::r29, Reg::rsp, 0);
      Emit.mov(XReg::x19, XReg::x0);
      Emit.mov(XReg::x8, XReg::x0);
      if (SretShifts >= 1) {
        Emit.mov(XReg::x0, XReg::x1);
      }
      if (SretShifts >= 2) {
        Emit.mov(XReg::x1, XReg::x2);
      }
      if (SretShifts >= 3) {
        Emit.mov(XReg::x2, XReg::x3);
      }
      Emit.blr(XReg::x9);
      Emit.mov(XReg::x8, XReg::x19);
      Emit.ldr(XReg::x19, XReg::rsp, 16);
      Emit.ldp<IndexType::POST>(XReg::x29, XReg::x30, XReg::rsp, 32);
    } else {
      Emit.stp<IndexType::PRE>(XReg::x29, XReg::x30, XReg::rsp, -16);
      Emit.add(Size::i64Bit, Reg::r29, Reg::rsp, 0);
      if (Arity == 6) {
        Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
      } else if (Arity == 8) {
        Emit.ldp<IndexType::OFFSET>(XReg::x6, XReg::x7, XReg::x4, 0x30);
        Emit.ldp<IndexType::OFFSET>(XReg::x4, XReg::x5, XReg::x4, 0x20);
      }
      Emit.blr(XReg::x9);
      if (CopyRet) {
        Emit.mov(XReg::x8, XReg::x0);
      }
      Emit.ldp<IndexType::POST>(XReg::x29, XReg::x30, XReg::rsp, 16);
    }
    (void)Emit.b(&l_FusedFastRet);
    return PC;
  };

  const uint64_t StdInt4PC = EmitStdFused(4, true, false, 0);
  const uint64_t NoFPInt4PC = EmitNoFPFused(4, true, false, 0);
  const uint64_t StdVoid6PC = EmitStdFused(6, false, false, 0);
  const uint64_t NoFPVoid6PC = EmitNoFPFused(6, false, false, 0);
  const uint64_t StdInt8PC = EmitStdFused(8, true, false, 0);
  const uint64_t NoFPInt8PC = EmitNoFPFused(8, true, false, 0);
  const uint64_t StdSret1PC = EmitStdFused(4, false, true, 1);
  const uint64_t NoFPSret1PC = EmitNoFPFused(4, false, true, 1);

  // Representative real native callees (ALL rejected by VerifyArm64ECPureLeafSafety, ALL accepted by VerifyArm64ECNoFPLeaf!).
  // 1) memcpy(dst, src, len): AdvSIMD 16B loop using q0, returning dst in x0.
  Align16();
  const uint64_t MemcpyPC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.mov(XReg::x3, XReg::x0);
    BiDirectionalLabel l_Loop;
    ForwardLabel l_Done;
    (void)Emit.cbz(Size::i64Bit, Reg::r2, &l_Done);
    (void)Emit.Bind(&l_Loop);
    Emit.ldr<IndexType::POST>(QReg::q0, XReg::x1, 16);
    Emit.str<IndexType::POST>(QReg::q0, XReg::x3, 16);
    Emit.subs(Size::i64Bit, Reg::r2, Reg::r2, 16);
    (void)Emit.b(Condition::CC_NE, &l_Loop);
    (void)Emit.Bind(&l_Done);
    Emit.ret();
  }
  const size_t MemcpyWords = (Emit.GetCursorAddress<uint64_t>() - MemcpyPC) / 4;
  CHECK(FEXCore::VerifyArm64ECPureLeafSafety(reinterpret_cast<const uint32_t*>(MemcpyPC), MemcpyWords).Safety ==
        FEXCore::Arm64ECPureLeafSafety::Unsafe);
  CHECK(FEXCore::VerifyArm64ECNoFPLeaf(reinterpret_cast<const uint32_t*>(MemcpyPC), MemcpyWords, MemcpyPC).Verified);

  // 2) memset(dst, byte, len): dup v0.16b, w1 + stp q0, q0 32B loop, returning dst in x0.
  Align16();
  const uint64_t MemsetPC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.mov(XReg::x3, XReg::x0);
    Emit.dc32(0x4E010C20U); // dup v0.16b, w1
    BiDirectionalLabel l_Loop;
    ForwardLabel l_Done;
    (void)Emit.cbz(Size::i64Bit, Reg::r2, &l_Done);
    (void)Emit.Bind(&l_Loop);
    Emit.stp<IndexType::POST>(QReg::q0, QReg::q0, XReg::x3, 32);
    Emit.subs(Size::i64Bit, Reg::r2, Reg::r2, 32);
    (void)Emit.b(Condition::CC_NE, &l_Loop);
    (void)Emit.Bind(&l_Done);
    Emit.ret();
  }
  const size_t MemsetWords = (Emit.GetCursorAddress<uint64_t>() - MemsetPC) / 4;
  CHECK(FEXCore::VerifyArm64ECPureLeafSafety(reinterpret_cast<const uint32_t*>(MemsetPC), MemsetWords).Safety ==
        FEXCore::Arm64ECPureLeafSafety::Unsafe);
  CHECK(FEXCore::VerifyArm64ECNoFPLeaf(reinterpret_cast<const uint32_t*>(MemsetPC), MemsetWords, MemsetPC).Verified);

  // 3) 6-arg DrawIndexedInstanced(cmdlist, idxCount, instCount, startIdx, baseVtx, startInst) with stack frame.
  Align16();
  const uint64_t Draw6PC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.stp<IndexType::PRE>(XReg::x29, XReg::x30, XReg::rsp, -32);
    Emit.stp<IndexType::OFFSET>(XReg::x19, XReg::x20, XReg::rsp, 16);
    Emit.add(Size::i64Bit, Reg::r29, Reg::rsp, 0);
    Emit.mov(XReg::x19, XReg::x0);
    Emit.ldr(XReg::x20, XReg::x19, 0); // cmdbuf write cursor
    Emit.stp<IndexType::OFFSET>(XReg::x1, XReg::x2, XReg::x20, 0);
    Emit.stp<IndexType::OFFSET>(XReg::x3, XReg::x4, XReg::x20, 16);
    Emit.str(XReg::x5, XReg::x20, 32);
    Emit.add(Size::i64Bit, Reg::r20, Reg::r20, 40);
    Emit.str(XReg::x20, XReg::x19, 0);
    Emit.ldp<IndexType::OFFSET>(XReg::x19, XReg::x20, XReg::rsp, 16);
    Emit.ldp<IndexType::POST>(XReg::x29, XReg::x30, XReg::rsp, 32);
    Emit.ret();
  }
  const size_t Draw6Words = (Emit.GetCursorAddress<uint64_t>() - Draw6PC) / 4;
  CHECK(FEXCore::VerifyArm64ECPureLeafSafety(reinterpret_cast<const uint32_t*>(Draw6PC), Draw6Words).Safety ==
        FEXCore::Arm64ECPureLeafSafety::Unsafe);
  CHECK(FEXCore::VerifyArm64ECNoFPLeaf(reinterpret_cast<const uint32_t*>(Draw6PC), Draw6Words, Draw6PC).Verified);

  // 4) Sret1 get_bounds(out_sret in x8, src_ptr in x0): loads 2x 16B vectors into v0/v1, adds in v2, stores to [x8].
  Align16();
  const uint64_t SretBoundsPC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.ldp<IndexType::OFFSET>(QReg::q0, QReg::q1, XReg::x0, 0);
    Emit.dc32(0x4EE18402U); // add v2.2d, v0.2d, v1.2d
    Emit.stp<IndexType::OFFSET>(QReg::q0, QReg::q2, XReg::x8, 0);
    Emit.ret();
  }
  const size_t SretBoundsWords = (Emit.GetCursorAddress<uint64_t>() - SretBoundsPC) / 4;
  CHECK(FEXCore::VerifyArm64ECPureLeafSafety(reinterpret_cast<const uint32_t*>(SretBoundsPC), SretBoundsWords).Safety ==
        FEXCore::Arm64ECPureLeafSafety::Unsafe);
  CHECK(FEXCore::VerifyArm64ECNoFPLeaf(reinterpret_cast<const uint32_t*>(SretBoundsPC), SretBoundsWords, SretBoundsPC).Verified);

  // 5) 8-arg integer sum (uses x0..x7 + stack frame).
  Align16();
  const uint64_t Sum8PC = Emit.GetCursorAddress<uint64_t>();
  {
    Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r1);
    Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r2);
    Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r3);
    Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r4);
    Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r5);
    Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r6);
    Emit.add(Size::i64Bit, Reg::r0, Reg::r0, Reg::r7);
    Emit.ret();
  }
  const size_t Sum8Words = (Emit.GetCursorAddress<uint64_t>() - Sum8PC) / 4;
  CHECK(FEXCore::VerifyArm64ECNoFPLeaf(reinterpret_cast<const uint32_t*>(Sum8PC), Sum8Words, Sum8PC).Verified);

  MockStateFrame Frame {};
  MockCpuArea CpuArea {};
  MockEC_TEB Teb {};
  std::array<uint64_t, 64> GuestStack {};
  std::array<uint64_t, 64> EmuStack {};
  std::array<uint64_t, 32> CallRetStack {};

  vixl::aarch64::Decoder Decoder;
  CountingECSimulator Sim(&Decoder);

  auto InitSim = [&](bool WithAFP, bool MisalignedSP = false, bool Suspend = false, bool CallRetMiss = false, bool NullCpuArea = false) {
    CpuArea = {};
    CpuArea.InSimulation = 1;
    CpuArea.EmulatorStackBase = reinterpret_cast<uint64_t>(&EmuStack[48]);
    CpuArea.EmulatorData0 = reinterpret_cast<uint64_t>(&Frame);
    Teb = {};
    Teb.ChpeV2CpuAreaInfo = NullCpuArea ? 0 : reinterpret_cast<uint64_t>(&CpuArea);

    Frame = {};
    Frame.SuspendDoorbell = Suspend ? 1 : 0;
    Frame.AFPActive = WithAFP ? 1 : 0;
    CallRetStack.fill(0);
    CallRetStack[8] = CallRetMiss ? (FusedBoundaryHarness::GuestReturnRIP + 0x100) : FusedBoundaryHarness::GuestReturnRIP;
    CallRetStack[9] = SentinelFastRet;
    Frame.CallRetSP = reinterpret_cast<uint64_t>(&CallRetStack[8]);

    GuestStack.fill(0);
    size_t Idx = 40;
    const uintptr_t WantMod = MisalignedSP ? 0U : 8U;
    if ((reinterpret_cast<uintptr_t>(&GuestStack[Idx]) & 0xFU) != WantMod) {
      ++Idx;
    }
    GuestStack[Idx] = FusedBoundaryHarness::GuestReturnRIP;
    // Populate Win64 stack args at [x4 + 0x20..0x38] (after 8B retaddr pop -> [Idx+5..Idx+8]).
    GuestStack[Idx + 5] = 50; // arg5 (x4)
    GuestStack[Idx + 6] = 60; // arg6 (x5)
    GuestStack[Idx + 7] = 70; // arg7 (x6)
    GuestStack[Idx + 8] = 80; // arg8 (x7)

    Sim.ResetState();
    Sim.ResetCounters();
    Sim.SimulatedFPCR = WithAFP ? 0x00C0'0007ULL : 0x0040'0001ULL;
    Sim.WatchAreaAddr = reinterpret_cast<uint64_t>(&CpuArea);
    Sim.WatchStateAddr = reinterpret_cast<uint64_t>(&Frame);
    Sim.WriteXRegister(17, Frame.CallRetSP);
    Sim.WriteXRegister(18, reinterpret_cast<uint64_t>(&Teb));
    Sim.WriteXRegister(19, 0x1919'1919'1919'1919ULL);
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(23, reinterpret_cast<uint64_t>(&GuestStack[Idx]));
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(&Frame));
    Sim.WriteSp(reinterpret_cast<uint64_t>(&GuestStack[Idx]));

    for (unsigned q = 6; q <= 15; ++q) {
      vixl::aarch64::Simulator::qreg_t Q {};
      const uint64_t Lo = 0xAA00'0000'0000'0000ULL | q;
      const uint64_t Hi = 0xBB00'0000'0000'0000ULL | (q * 17U);
      std::memcpy(&Q.val[0], &Lo, 8);
      std::memcpy(&Q.val[8], &Hi, 8);
      Sim.WriteQRegister(q, Q);
    }
  };

  auto CheckQ6ToQ15Preserved = [&]() {
    for (unsigned q = 6; q <= 15; ++q) {
      CHECK(ReadQRegLane64(Sim, q, 0) == (0xAA00'0000'0000'0000ULL | q));
      CHECK(ReadQRegLane64(Sim, q, 1) == (0xBB00'0000'0000'0000ULL | (q * 17U)));
    }
  };

  struct BenchRow {
    uint64_t Insns {};
    uint64_t Fpcr {};
  };

  // 1. Functional + BEFORE/AFTER benchmark: memcpy(64B)
  alignas(16) std::array<uint8_t, 64> SrcBuf {};
  alignas(16) std::array<uint8_t, 64> DstBuf {};
  for (size_t i = 0; i < 64; ++i) {
    SrcBuf[i] = static_cast<uint8_t>(0x30U + i);
  }
  auto RunMemcpy = [&](uint64_t BridgePC, bool ExpectAFPKept) -> BenchRow {
    DstBuf.fill(0);
    InitSim(/*WithAFP=*/true);
    Sim.WriteXRegister(0, reinterpret_cast<uint64_t>(DstBuf.data()));
    Sim.WriteXRegister(1, reinterpret_cast<uint64_t>(SrcBuf.data()));
    Sim.WriteXRegister(2, 64);
    Sim.WriteXRegister(9, MemcpyPC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(BridgePC));
    REQUIRE(Sim.ReadXRegister(20) == kOutFastRet);
    CHECK(Sim.ReadXRegister(8) == reinterpret_cast<uint64_t>(DstBuf.data()));
    CHECK(DstBuf == SrcBuf);
    CheckQ6ToQ15Preserved();
    CHECK(Frame.AFPActive == (ExpectAFPKept ? 1 : 0));
    CHECK(Sim.SimulatedFPCR == (ExpectAFPKept ? 0x00C0'0007ULL : 0x00C0'0001ULL));
    return {Sim.ExecutedInsns - 2, Sim.FpcrWrites};
  };
  const auto BaseMemcpy = RunMemcpy(StdInt4PC, false);
  const auto OptMemcpy = RunMemcpy(NoFPInt4PC, true);

  // 2. Functional + BEFORE/AFTER benchmark: memset(64B)
  auto RunMemset = [&](uint64_t BridgePC, bool ExpectAFPKept) -> BenchRow {
    DstBuf.fill(0);
    InitSim(/*WithAFP=*/true);
    Sim.WriteXRegister(0, reinterpret_cast<uint64_t>(DstBuf.data()));
    Sim.WriteXRegister(1, 0x5AU);
    Sim.WriteXRegister(2, 64);
    Sim.WriteXRegister(9, MemsetPC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(BridgePC));
    REQUIRE(Sim.ReadXRegister(20) == kOutFastRet);
    CHECK(Sim.ReadXRegister(8) == reinterpret_cast<uint64_t>(DstBuf.data()));
    for (uint8_t B : DstBuf) {
      CHECK(B == 0x5AU);
    }
    CheckQ6ToQ15Preserved();
    CHECK(Frame.AFPActive == (ExpectAFPKept ? 1 : 0));
    return {Sim.ExecutedInsns - 2, Sim.FpcrWrites};
  };
  const auto BaseMemset = RunMemset(StdInt4PC, false);
  const auto OptMemset = RunMemset(NoFPInt4PC, true);

  // 3. Functional + BEFORE/AFTER benchmark: 6-arg DrawIndexedInstanced (`Void6` -> `NoFPVoid6`)
  alignas(16) std::array<uint64_t, 8> CmdStorage {};
  struct CmdList {
    uint64_t* Cursor {};
  } List {};
  auto RunDraw6 = [&](uint64_t BridgePC, bool ExpectAFPKept) -> BenchRow {
    CmdStorage.fill(0);
    List.Cursor = CmdStorage.data();
    InitSim(/*WithAFP=*/true);
    Sim.WriteXRegister(0, reinterpret_cast<uint64_t>(&List));
    Sim.WriteXRegister(1, 100);
    Sim.WriteXRegister(2, 2);
    Sim.WriteXRegister(3, 300);
    Sim.WriteXRegister(8, 0xDEAD'BEEFULL); // Void return must preserve RAX (x8)!
    Sim.WriteXRegister(9, Draw6PC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(BridgePC));
    REQUIRE(Sim.ReadXRegister(20) == kOutFastRet);
    CHECK(Sim.ReadXRegister(8) == 0xDEAD'BEEFULL);
    CHECK(Sim.ReadXRegister(19) == 0x1919'1919'1919'1919ULL);
    CHECK(CmdStorage[0] == 100);
    CHECK(CmdStorage[1] == 2);
    CHECK(CmdStorage[2] == 300);
    CHECK(CmdStorage[3] == 50); // stack arg 5
    CHECK(CmdStorage[4] == 60); // stack arg 6
    CHECK(List.Cursor == CmdStorage.data() + 5);
    CheckQ6ToQ15Preserved();
    CHECK(Frame.AFPActive == (ExpectAFPKept ? 1 : 0));
    return {Sim.ExecutedInsns - 2, Sim.FpcrWrites};
  };
  const auto BaseDraw6 = RunDraw6(StdVoid6PC, false);
  const auto OptDraw6 = RunDraw6(NoFPVoid6PC, true);

  // 4. Functional + BEFORE/AFTER benchmark: Sret1 bounds (`Sret1` -> `NoFPSret1`)
  alignas(16) std::array<uint64_t, 4> BoundsIn {10, 20, 30, 40};
  alignas(16) std::array<uint64_t, 4> BoundsOut {};
  auto RunSret1 = [&](uint64_t BridgePC, bool ExpectAFPKept) -> BenchRow {
    BoundsOut.fill(0);
    InitSim(/*WithAFP=*/true);
    Sim.WriteXRegister(0, reinterpret_cast<uint64_t>(BoundsOut.data()));
    Sim.WriteXRegister(1, reinterpret_cast<uint64_t>(BoundsIn.data()));
    Sim.WriteXRegister(9, SretBoundsPC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(BridgePC));
    REQUIRE(Sim.ReadXRegister(20) == kOutFastRet);
    CHECK(Sim.ReadXRegister(8) == reinterpret_cast<uint64_t>(BoundsOut.data()));
    CHECK(Sim.ReadXRegister(19) == 0x1919'1919'1919'1919ULL);
    CHECK(BoundsOut[0] == 10);
    CHECK(BoundsOut[1] == 20);
    CHECK(BoundsOut[2] == 40);
    CHECK(BoundsOut[3] == 60);
    CheckQ6ToQ15Preserved();
    CHECK(Frame.AFPActive == (ExpectAFPKept ? 1 : 0));
    return {Sim.ExecutedInsns - 2, Sim.FpcrWrites};
  };
  const auto BaseSret1 = RunSret1(StdSret1PC, false);
  const auto OptSret1 = RunSret1(NoFPSret1PC, true);

  // 5. Functional + BEFORE/AFTER benchmark: 8-arg integer sum (`Int8` -> `NoFPInt8`)
  auto RunSum8 = [&](uint64_t BridgePC, bool ExpectAFPKept) -> BenchRow {
    InitSim(/*WithAFP=*/true);
    Sim.WriteXRegister(0, 10);
    Sim.WriteXRegister(1, 20);
    Sim.WriteXRegister(2, 30);
    Sim.WriteXRegister(3, 40);
    Sim.WriteXRegister(9, Sum8PC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(BridgePC));
    REQUIRE(Sim.ReadXRegister(20) == kOutFastRet);
    CHECK(Sim.ReadXRegister(8) == 360); // 10+20+30+40+50+60+70+80
    CheckQ6ToQ15Preserved();
    CHECK(Frame.AFPActive == (ExpectAFPKept ? 1 : 0));
    return {Sim.ExecutedInsns - 2, Sim.FpcrWrites};
  };
  const auto BaseSum8 = RunSum8(StdInt8PC, false);
  const auto OptSum8 = RunSum8(NoFPInt8PC, true);

  // 6. Cold-path FPCR sanitization checks (SuspendDoorbell, Misaligned SP, CallRetStack miss, NULL CpuArea)
  {
    // SuspendDoorbell == 1
    InitSim(/*WithAFP=*/true, /*MisalignedSP=*/false, /*Suspend=*/true);
    Sim.WriteXRegister(9, Sum8PC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(NoFPInt8PC));
    CHECK(Sim.ReadXRegister(20) == kOutSuspend);
    CHECK(CpuArea.InSimulation == 0);
    CHECK(Frame.AFPActive == 0);
    CHECK(Sim.SimulatedFPCR == 0x00C0'0001ULL);
    CHECK(Sim.FpcrWrites == 1);

    // Misaligned guest SP
    InitSim(/*WithAFP=*/true, /*MisalignedSP=*/true, /*Suspend=*/false);
    Sim.WriteXRegister(9, Sum8PC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(NoFPInt8PC));
    CHECK(Sim.ReadXRegister(20) == kOutMisaligned);
    CHECK(Frame.AFPActive == 0);
    CHECK(Sim.SimulatedFPCR == 0x00C0'0001ULL);
    CHECK(Sim.FpcrWrites == 1);

    // CallRetStack miss -> fused_ret_slow clears FPCR.NEP|AH + AFPActive before check_target_ec!
    InitSim(/*WithAFP=*/true, /*MisalignedSP=*/false, /*Suspend=*/false, /*CallRetMiss=*/true);
    Sim.WriteXRegister(0, 1);
    Sim.WriteXRegister(1, 2);
    Sim.WriteXRegister(2, 3);
    Sim.WriteXRegister(3, 4);
    Sim.WriteXRegister(9, Sum8PC);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(NoFPInt8PC));
    CHECK(Sim.ReadXRegister(20) == kOutCheckTargetEC);
    CHECK(Sim.ReadXRegister(9) == FusedBoundaryHarness::GuestReturnRIP);
    CHECK(Sim.ReadXRegister(8) == 270); // 1+2+3+4+50+60+70+80
    CHECK(Frame.AFPActive == 0);
    CHECK(Sim.SimulatedFPCR == 0x00C0'0001ULL);
    CHECK(Sim.FpcrWrites == 1);

    // CallRetStack miss with NULL CpuArea (x15 == 0) in ExitFunctionECFusedFastReturn must NOT crash.
    InitSim(/*WithAFP=*/false, /*MisalignedSP=*/false, /*Suspend=*/false, /*CallRetMiss=*/true, /*NullCpuArea=*/true);
    Sim.WriteXRegister(30, FusedBoundaryHarness::GuestReturnRIP);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(FusedFastRetPC));
    CHECK(Sim.ReadXRegister(20) == kOutCheckTargetEC);
    CHECK(Sim.ReadXRegister(9) == FusedBoundaryHarness::GuestReturnRIP);
  }

  std::fprintf(
    stderr,
    "\n[Arm64EC Zero-FPCR, Zero-QSave NoFP Fused Bridges VIXL Benchmark (AFPActive=1)]\n"
    "  memcpy(64B, AdvSIMD loop)     NoFPInt4:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu msr fpcr, 10 -> 0 Q-reg stack ops (-320B)\n"
    "  memset(64B, dup+stp q0 loop)  NoFPInt4:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu msr fpcr, 10 -> 0 Q-reg stack ops (-320B)\n"
    "  DrawIndexedInstanced (6 args) NoFPVoid6:  %2llu -> %2llu insns (%+.1f%%), %llu -> %llu msr fpcr, 10 -> 0 Q-reg stack ops (-320B)\n"
    "  Sret1 GetBounds (AdvSIMD v2)  NoFPSret1:  %2llu -> %2llu insns (%+.1f%%), %llu -> %llu msr fpcr, 10 -> 0 Q-reg stack ops (-320B)\n"
    "  8-arg integer sum             NoFPInt8:   %2llu -> %2llu insns (%+.1f%%), %llu -> %llu msr fpcr, 10 -> 0 Q-reg stack ops (-320B)\n",
    static_cast<unsigned long long>(BaseMemcpy.Insns), static_cast<unsigned long long>(OptMemcpy.Insns),
    (static_cast<double>(OptMemcpy.Insns) - static_cast<double>(BaseMemcpy.Insns)) * 100.0 / static_cast<double>(BaseMemcpy.Insns),
    static_cast<unsigned long long>(BaseMemcpy.Fpcr), static_cast<unsigned long long>(OptMemcpy.Fpcr),
    static_cast<unsigned long long>(BaseMemset.Insns), static_cast<unsigned long long>(OptMemset.Insns),
    (static_cast<double>(OptMemset.Insns) - static_cast<double>(BaseMemset.Insns)) * 100.0 / static_cast<double>(BaseMemset.Insns),
    static_cast<unsigned long long>(BaseMemset.Fpcr), static_cast<unsigned long long>(OptMemset.Fpcr),
    static_cast<unsigned long long>(BaseDraw6.Insns), static_cast<unsigned long long>(OptDraw6.Insns),
    (static_cast<double>(OptDraw6.Insns) - static_cast<double>(BaseDraw6.Insns)) * 100.0 / static_cast<double>(BaseDraw6.Insns),
    static_cast<unsigned long long>(BaseDraw6.Fpcr), static_cast<unsigned long long>(OptDraw6.Fpcr),
    static_cast<unsigned long long>(BaseSret1.Insns), static_cast<unsigned long long>(OptSret1.Insns),
    (static_cast<double>(OptSret1.Insns) - static_cast<double>(BaseSret1.Insns)) * 100.0 / static_cast<double>(BaseSret1.Insns),
    static_cast<unsigned long long>(BaseSret1.Fpcr), static_cast<unsigned long long>(OptSret1.Fpcr),
    static_cast<unsigned long long>(BaseSum8.Insns), static_cast<unsigned long long>(OptSum8.Insns),
    (static_cast<double>(OptSum8.Insns) - static_cast<double>(BaseSum8.Insns)) * 100.0 / static_cast<double>(BaseSum8.Insns),
    static_cast<unsigned long long>(BaseSum8.Fpcr), static_cast<unsigned long long>(OptSum8.Fpcr));

  // Every NoFP bridge must save >= 16 dynamic instructions AND drop msr fpcr 1 -> 0!
  CHECK(BaseMemcpy.Fpcr == 1);
  CHECK(OptMemcpy.Fpcr == 0);
  CHECK(OptMemcpy.Insns <= BaseMemcpy.Insns - 16);

  CHECK(BaseMemset.Fpcr == 1);
  CHECK(OptMemset.Fpcr == 0);
  CHECK(OptMemset.Insns <= BaseMemset.Insns - 16);

  CHECK(BaseDraw6.Fpcr == 1);
  CHECK(OptDraw6.Fpcr == 0);
  CHECK(OptDraw6.Insns <= BaseDraw6.Insns - 16);

  CHECK(BaseSret1.Fpcr == 1);
  CHECK(OptSret1.Fpcr == 0);
  CHECK(OptSret1.Insns <= BaseSret1.Insns - 16);

  CHECK(BaseSum8.Fpcr == 1);
  CHECK(OptSum8.Fpcr == 0);
  CHECK(OptSum8.Insns <= BaseSum8.Insns - 16);

  munmap(Buf, BufSize);
}
#endif
