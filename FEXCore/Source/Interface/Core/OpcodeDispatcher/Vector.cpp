// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-to-ir, opcodes|dispatcher-implementations
desc: Handles x86/64 Vector instructions to IR
$end_info$
*/

#include "Interface/Context/Context.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/Interpreter/Fallbacks/VectorFallbacks.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Utils/LogManager.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iterator>
#include <stddef.h>

namespace FEXCore::IR {
#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

static bool FitsSVEBroadcastOffset(int64_t Offset, IR::OpSize DstSize, IR::OpSize ElementSize) {
  if (ElementSize == IR::OpSize::i128Bit) {
    return DstSize == IR::OpSize::i256Bit && (Offset & 15) == 0 && Offset >= -128 && Offset <= 112;
  }
  const int64_t ESize = static_cast<int64_t>(IR::OpSizeToSize(ElementSize));
  return Offset >= 0 && (Offset % ESize) == 0 && Offset <= 63 * ESize;
}

bool OpDispatchBuilder::IsZeroOffsetBaseOnlyMem(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand) const {
  if ((Op->Flags & (X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE)) != 0) {
    return false;
  }
  if (Operand.IsGPRDirect()) {
    return true;
  }
  if (Operand.IsGPRIndirect()) {
    return !Operand.Data.GPRIndirect.PatchableDisp && Operand.Data.GPRIndirect.Displacement == 0;
  }
  if (Operand.IsSIB()) {
    return !Operand.Data.SIB.PatchableDisp && Operand.Data.SIB.Base != X86State::REG_INVALID &&
           Operand.Data.SIB.Index == X86State::REG_INVALID && Operand.Data.SIB.Offset == 0;
  }
  return false;
}

bool OpDispatchBuilder::IsSVEBroadcastOffsetFoldable(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand,
                                                     IR::OpSize DstSize, IR::OpSize ElementSize) const {
  const bool CanUseSVEOffset = DstSize == OpSize::i256Bit ? CTX->HostFeatures.SupportsSVE256() : CTX->HostFeatures.SupportsSVE128();
  if (!CanUseSVEOffset || (Op->Flags & (X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE)) != 0) {
    return false;
  }
  if (Operand.IsGPRDirect()) {
    return true;
  }
  if (Operand.IsGPRIndirect() && !Operand.Data.GPRIndirect.PatchableDisp) {
    return FitsSVEBroadcastOffset(static_cast<int32_t>(Operand.Data.GPRIndirect.Displacement), DstSize, ElementSize);
  }
  if (Operand.IsSIB() && !Operand.Data.SIB.PatchableDisp && Operand.Data.SIB.Base != X86State::REG_INVALID &&
      Operand.Data.SIB.Index == X86State::REG_INVALID) {
    return FitsSVEBroadcastOffset(static_cast<int32_t>(Operand.Data.SIB.Offset), DstSize, ElementSize);
  }
  return false;
}

Ref OpDispatchBuilder::EmitBroadcastFromMem(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize DstSize,
                                            IR::OpSize ElementSize) {
  const bool CanUseSVEOffset = DstSize == OpSize::i256Bit ? CTX->HostFeatures.SupportsSVE256() : CTX->HostFeatures.SupportsSVE128();
  if (CanUseSVEOffset) {
    const AddressMode A = DecodeAddress(Op, Operand, MemoryAccessType::DEFAULT, true);
    if (!A.Segment && A.AddrSize == GetGPROpSize() && (A.HasBase() || A.HasIndex()) && A.Offset != 0 &&
        FitsSVEBroadcastOffset(A.Offset, DstSize, ElementSize)) {
      AddressMode B = A;
      B.Offset = 0;
      const auto CacheCtx = MakeAddrCacheContext();
      Ref Base = LoadEffectiveAddress(this, B, GetGPROpSize(), true, false, &CacheCtx);
      return _VBroadcastFromMem(DstSize, ElementSize, Base, static_cast<int16_t>(A.Offset));
    }
  }
  Ref Address = MakeSegmentAddress(Op, Operand, GetGPROpSize());
  return _VBroadcastFromMem(DstSize, ElementSize, Address, 0);
}

std::pair<Ref, int16_t> OpDispatchBuilder::SelectSVENonTemporalAddress(
  const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize AccessSize, bool IsLoad) {
  const int64_t VL = static_cast<int64_t>(CTX->HostFeatures.SVEVectorLengthInBytes);
  if (VL != 0) {
    const AddressMode A = DecodeAddress(Op, Operand, MemoryAccessType::STREAM, IsLoad);
    if (!A.Segment && A.AddrSize == GetGPROpSize() && (A.HasBase() || A.HasIndex()) && A.Offset != 0 && (A.Offset % VL) == 0) {
      const int64_t Scaled = A.Offset / VL;
      if (Scaled >= -8 && Scaled <= 7) {
        AddressMode B = A;
        B.Offset = 0;
        const auto CacheCtx = MakeAddrCacheContext();
        Ref Base = LoadEffectiveAddress(this, B, GetGPROpSize(), true, false, &CacheCtx);
        return {Base, static_cast<int16_t>(A.Offset)};
      }
    }
  }
  return {MakeSegmentAddress(Op, Operand), 0};
}

Ref OpDispatchBuilder::TryEmitExtendVectorMemLoad(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand,
                                                  IR::OpSize DstSize, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed) {
  if ((DstSize == OpSize::i256Bit && CTX->HostFeatures.SupportsSVE256()) || (DstSize == OpSize::i128Bit && CTX->HostFeatures.SupportsSVE128())) {
    Ref Addr = MakeSegmentAddress(Op, Operand);
    return _VLoadVectorExtend(DstSize, ElementSize, DstElementSize, Signed, Addr, Invalid(), MemOffsetType::SXTX, 1);
  }
  if (!CTX->HostFeatures.SupportsSVE() && DstSize == OpSize::i128Bit && !Signed && ElementSize == OpSize::i8Bit && DstElementSize == OpSize::i64Bit) {
    // AdvSIMD 128-bit (V)PMOVZXBQ xmm, m16: ldrh + ins + bic (3 insts instead of ldrh + 3x uxtl = 4 insts).
    // Uses regular ldrh (+ dmb ishld when Vector TSO is active), so full ldrh addressing modes fold cleanly.
    const AddressMode A = DecodeAddress(Op, Operand, MemoryAccessType::DEFAULT, true);
    const auto B = SelectAddressModeCached(A, GetGPROpSize(), CTX->HostFeatures.SupportsTSOImm9, false, true, OpSize::i16Bit, true);
    return _VLoadVectorExtend(OpSize::i128Bit, OpSize::i8Bit, OpSize::i64Bit, false, B.Base, B.Index, B.IndexType, B.IndexScale);
  }
  return nullptr;
}

void OpDispatchBuilder::MOVVectorAlignedOp(OpcodeArgs) {
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    // Nop
    return;
  }
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
}

void OpDispatchBuilder::MOVVectorUnalignedOp(OpcodeArgs) {
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    // Nop
    return;
  }
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit});
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
}

void OpDispatchBuilder::MOVVectorUnalignedNoNopOp(OpcodeArgs) {
  // Moves to same register might have secondary-effects and can't convert to a nop.
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit});
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
}

void OpDispatchBuilder::MOVVectorNTOp(OpcodeArgs, bool IsAVX) {
  const auto Size = OpSizeFromDst(Op);

  if (Op->Dest.IsGPR() && Size >= OpSize::i128Bit) {
    ///< MOVNTDQA load non-temporal comes from SSE4.1 and is extended by AVX/AVX2.
    Ref Src {};
    if (!CTX->HostFeatures.SupportsSVE128() && Size == OpSize::i128Bit) {
      Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], Size, Op->Flags, {.Align = OpSize::i8Bit, .AccessType = MemoryAccessType::STREAM});
    } else {
      const auto [SrcAddr, Offset] = SelectSVENonTemporalAddress(Op, Op->Src[0], Size, true);
      Src = _VLoadNonTemporal(Size, SrcAddr, Offset);
    }

    if (IsAVX) {
      StoreResultFPR(Op, Src, OpSize::i8Bit, MemoryAccessType::STREAM);
    } else {
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src, OpSize::i8Bit, MemoryAccessType::STREAM);
    }
  } else if (Op->Dest.IsGPR()) {
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit, .AccessType = MemoryAccessType::STREAM});

    if (IsAVX) {
      StoreResultFPR(Op, Src, OpSize::i8Bit, MemoryAccessType::STREAM);
    } else {
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src, OpSize::i8Bit, MemoryAccessType::STREAM);
    }
  } else {
    LOGMAN_THROW_A_FMT(!Op->Dest.IsGPR(), "Destination can't be GPR for non-temporal stores");
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit, .AccessType = MemoryAccessType::STREAM});
    if (Size < OpSize::i128Bit || (!CTX->HostFeatures.SupportsSVE128() && Size == OpSize::i128Bit)) {
      // Normal streaming store if less than 128-bit or without SVE128 stnt1b.
      // XMM Scalar 32-bit and 64-bit comes from SSE4a MOVNTSS, MOVNTSD
      // MMX 64-bit comes from MOVNTQ
      StoreResultFPR(Op, Src, OpSize::i8Bit, MemoryAccessType::STREAM);
    } else {
      const auto [Dest, Offset] = SelectSVENonTemporalAddress(Op, Op->Dest, Size, false);

      // Single store non-temporal for larger operations.
      _VStoreNonTemporal(Size, Src, Dest, Offset);
    }
  }
}

void OpDispatchBuilder::VMOVAPS_VMOVAPDOp(OpcodeArgs) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  if (!Is128Bit && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    // 256-bit self-move is an architectural no-op.
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  if (Is128Bit && Op->Dest.IsGPR()) {
    Src = VZeroExtendOperand(OpSize::i128Bit, Op->Src[0], Src);
  }
  StoreResultFPR(Op, Src);
}

void OpDispatchBuilder::VMOVUPS_VMOVUPDOp(OpcodeArgs) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  if (!Is128Bit && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    // 256-bit self-move is an architectural no-op.
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit});

  if (Is128Bit && Op->Dest.IsGPR()) {
    Src = VZeroExtendOperand(OpSize::i128Bit, Op->Src[0], Src);
  }
  StoreResultFPR(Op, Src, OpSize::i8Bit);
}

void OpDispatchBuilder::MOVHPDOp(OpcodeArgs) {
  if (Op->Dest.IsGPR()) {
    if (Op->Src[0].IsGPR()) {
      // MOVLHPS between two vector registers.
      Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
      Ref Dest = LoadSourceFPR_WithOpSize(Op, Op->Dest, OpSize::i128Bit, Op->Flags);
      auto Result = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 0, Dest, Src);
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
    } else {
      // If the destination is a GPR then the source is memory
      // xmm1[127:64] = src
      Ref Dest = LoadSourceFPR_WithOpSize(Op, Op->Dest, OpSize::i128Bit, Op->Flags);
      Ref Result {};
      if (!IsZeroOffsetBaseOnlyMem(Op, Op->Src[0])) {
        Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i64Bit, Op->Flags);
        Result = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 0, Dest, Src);
      } else {
        Ref Src = MakeSegmentAddress(Op, Op->Src[0]);
        Result = _VLoadVectorElement(OpSize::i128Bit, OpSize::i64Bit, Dest, 1, Src);
      }
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
    }
  } else {
    // In this case memory is the destination and the high bits of the XMM are source
    // Mem64 = xmm1[127:64]
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Ref Dest = MakeSegmentAddress(Op, Op->Dest);
    _VStoreVectorElement(OpSize::i128Bit, OpSize::i64Bit, Src, 1, Dest);
  }
}

void OpDispatchBuilder::VMOVHPOp(OpcodeArgs) {
  if (Op->Dest.IsGPR()) {
    Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i128Bit, .AllowUpperGarbage = true});
    Ref Result {};
    if (!Op->Src[1].IsGPR()) {
      if (Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR && IsZeroOffsetBaseOnlyMem(Op, Op->Src[1])) {
        Ref Addr = MakeSegmentAddress(Op, Op->Src[1]);
        Result = _VLoadVectorElement(OpSize::i128Bit, OpSize::i64Bit, Src1, 1, Addr);
      } else {
        Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i64Bit, Op->Flags, {.Align = OpSize::i64Bit, .AllowUpperGarbage = true});
        Result = _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1, Src2);
      }
    } else {
      Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags, {.Align = OpSize::i64Bit, .AllowUpperGarbage = true});
      Result = _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1, Src2);
    }

    StoreResultFPR(Op, Result);
  } else {
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i128Bit});
    Ref Dest = MakeSegmentAddress(Op, Op->Dest);
    _VStoreVectorElement(OpSize::i128Bit, OpSize::i64Bit, Src, 1, Dest);
  }
}

void OpDispatchBuilder::MOVLPOp(OpcodeArgs) {
  if (Op->Dest.IsGPR()) {
    // xmm, xmm is movhlps special case
    if (Op->Src[0].IsGPR()) {
      Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i128Bit});
      Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags, {.Align = OpSize::i128Bit});
      auto Result = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 0, 1, Dest, Src);
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result, OpSize::i128Bit);
    } else {
      const auto DstSize = OpSizeFromDst(Op);
      Ref Dest = LoadSourceFPR_WithOpSize(Op, Op->Dest, DstSize, Op->Flags);
      Ref Result {};
      if (!IsZeroOffsetBaseOnlyMem(Op, Op->Src[0])) {
        Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i64Bit, Op->Flags);
        Result = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 0, 0, Dest, Src);
      } else {
        Ref Src = MakeSegmentAddress(Op, Op->Src[0]);
        Result = _VLoadVectorElement(OpSize::i128Bit, OpSize::i64Bit, Dest, 0, Src);
      }
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
    }
  } else {
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i64Bit});
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src, OpSize::i64Bit, OpSize::i64Bit);
  }
}

void OpDispatchBuilder::VMOVLPOp(OpcodeArgs) {
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i128Bit});

  if (!Op->Dest.IsGPR()) {
    ///< VMOVLPS/PD mem64, xmm1
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src1, OpSize::i64Bit, OpSize::i64Bit);
  } else if (!Op->Src[1].IsGPR()) {
    ///< VMOVLPS/PD xmm1, xmm2, mem64
    // Bits[63:0] come from Src2[63:0]
    // Bits[127:64] come from Src1[127:64]
    Ref Result {};
    if (Op->Dest.Data.GPR.GPR != Op->Src[0].Data.GPR.GPR) {
      // Load strictly 8 bytes (m64) to avoid reading past the architectural operand width.
      Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i64Bit, Op->Flags, {.Align = OpSize::i64Bit});
      Result = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, Src2, Src1);
    } else if (!IsZeroOffsetBaseOnlyMem(Op, Op->Src[1])) {
      Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i64Bit, Op->Flags, {.Align = OpSize::i64Bit});
      Result = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 0, 0, Src1, Src2);
    } else {
      Ref Addr = MakeSegmentAddress(Op, Op->Src[1]);
      Result = _VLoadVectorElement(OpSize::i128Bit, OpSize::i64Bit, Src1, 0, Addr);
    }
    StoreResultFPR(Op, Result);
  } else {
    ///< VMOVHLPS/PD xmm1, xmm2, xmm3
    // Dest[63:0] = Src2[127:64], Dest[127:64] = Src1[127:64]: single non-destructive zip2.2d.
    Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags, {.Align = OpSize::i128Bit});
    Ref Result = _VZip2(OpSize::i128Bit, OpSize::i64Bit, Src2, Src1);
    StoreResultFPR(Op, Result);
  }
}

void OpDispatchBuilder::VMOVSHDUPOp(OpcodeArgs, bool IsAVX) {
  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = _VTrn2(SrcSize, OpSize::i32Bit, Src, Src);

  if (IsAVX) {
    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

void OpDispatchBuilder::VMOVSLDUPOp(OpcodeArgs, bool IsAVX) {
  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = _VTrn(SrcSize, OpSize::i32Bit, Src, Src);

  if (IsAVX) {
    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

void OpDispatchBuilder::MOVScalarOpImpl(OpcodeArgs, IR::OpSize ElementSize) {
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR()) {
    // MOVSS/SD xmm1, xmm1 is an architectural no-op (preserves all bits including YMM upper lanes).
    if (Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
      return;
    }
    // MOVSS/SD xmm1, xmm2
    Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    auto Result = _VInsElement(OpSize::i128Bit, ElementSize, 0, 0, Dest, Src);
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  } else if (Op->Dest.IsGPR()) {
    // MOVSS/SD xmm1, mem32/mem64
    // xmm1[127:0] <- zext(mem32/mem64)
    Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], ElementSize, Op->Flags);
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
  } else {
    // MOVSS/SD mem32/mem64, xmm1
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src, ElementSize);
  }
}

void OpDispatchBuilder::MOVSSOp(OpcodeArgs) {
  MOVScalarOpImpl(Op, OpSize::i32Bit);
}

void OpDispatchBuilder::MOVSDOp(OpcodeArgs) {
  MOVScalarOpImpl(Op, OpSize::i64Bit);
}

void OpDispatchBuilder::VMOVScalarOpImpl(OpcodeArgs, IR::OpSize ElementSize) {
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    // VMOVSS/SD xmm1, xmm2, xmm2 is a 128-bit move with upper YMM bits zeroed.
    if (Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
      Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
      StoreResultFPR(Op, _VMov(OpSize::i128Bit, Src1));
      return;
    }
    // VMOVSS/SD xmm1, xmm2, xmm3
    Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
    Ref Result = _VInsElement(OpSize::i128Bit, ElementSize, 0, 0, Src1, Src2);
    StoreResultFPR(Op, Result);
  } else if (Op->Dest.IsGPR()) {
    // VMOVSS/SD xmm1, mem32/mem64
    Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[1], ElementSize, Op->Flags);
    StoreResultFPR(Op, Src);
  } else {
    // VMOVSS/SD mem32/mem64, xmm1
    Ref Src = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src, ElementSize);
  }
}

void OpDispatchBuilder::VMOVSDOp(OpcodeArgs) {
  VMOVScalarOpImpl(Op, OpSize::i64Bit);
}

void OpDispatchBuilder::VMOVSSOp(OpcodeArgs) {
  VMOVScalarOpImpl(Op, OpSize::i32Bit);
}

void OpDispatchBuilder::VectorALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);

  // Integer/bitwise self-operand simplifications (never fold FP ops because FEAT_AFP flushes denormals).
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    switch (IROp) {
    case OP_VSUB:
    case OP_VSQSUB:
    case OP_VUQSUB:
    case OP_VCMPGT: StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size)); return;
    case OP_VAND:
    case OP_VOR:
    case OP_VSMIN:
    case OP_VSMAX:
    case OP_VUMIN:
    case OP_VUMAX:
    case OP_VURAVG:
      if (Size >= OpSize::i128Bit) {
        return;
      }
      break;
    default: break;
    }
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);

  // Integer/bitwise known-zero and known-all-ones algebraic folds (128-bit+ only; never fold FP ops).
  // Note: leave OP_VXOR against all-ones to RFCE::FoldVectorBitwise so dead killed all-ones producers are also swept.
  if (Size >= OpSize::i128Bit) {
    const bool DestZero = IsVectorKnownZero(Dest);
    const bool SrcZero = IsVectorKnownZero(Src);
    const bool DestOnes = Size == OpSize::i128Bit && IsVectorKnownAllOnes(Dest);
    const bool SrcOnes = Size == OpSize::i128Bit && IsVectorKnownAllOnes(Src);

    switch (IROp) {
    case OP_VXOR:
      if (SrcZero) {
        return;
      }
      if (DestZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
        return;
      }
      break;
    case OP_VAND:
      if (DestZero || SrcZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
        return;
      }
      if (SrcOnes) {
        return;
      }
      if (DestOnes) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
        return;
      }
      break;
    case OP_VOR:
      if (DestOnes || SrcOnes) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, _VectorImm(Size, OpSize::i8Bit, 0xFF));
        return;
      }
      if (SrcZero) {
        return;
      }
      if (DestZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
        return;
      }
      break;
    case OP_VADD:
    case OP_VSQADD:
    case OP_VUQADD:
    case OP_VUMAX:
      if (SrcZero) {
        return;
      }
      if (DestZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
        return;
      }
      break;
    case OP_VSUB:
      if (SrcZero) {
        return;
      }
      if (DestZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, _VNeg(Size, ElementSize, Src));
        return;
      }
      break;
    case OP_VSQSUB:
      if (SrcZero) {
        return;
      }
      break;
    case OP_VUQSUB:
      if (SrcZero) {
        return;
      }
      if (DestZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
        return;
      }
      break;
    case OP_VMUL:
    case OP_VUMIN:
      if (DestZero || SrcZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
        return;
      }
      break;
    case OP_VCMPEQ:
      if (SrcZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, _VCMPEQZ(Size, ElementSize, Dest));
        return;
      }
      if (DestZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, _VCMPEQZ(Size, ElementSize, Src));
        return;
      }
      break;
    case OP_VCMPGT:
      if (SrcZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, _VCMPGTZ(Size, ElementSize, Dest));
        return;
      }
      if (DestZero) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, _VCMPLTZ(Size, ElementSize, Src));
        return;
      }
      break;
    default: break;
    }
  }

  if ((IROp == OP_VOR || IROp == OP_VXOR) && Size == OpSize::i128Bit && GetGuestVectorLength() == OpSize::i128Bit && Op->Dest.IsGPR() &&
      Op->Src[0].IsGPR()) {
    const int32_t DestIdx = VectorOperandIndex(Op->Dest);
    const int32_t SrcIdx = VectorOperandIndex(Op->Src[0]);
    if (DestIdx >= FPR0Index && SrcIdx >= FPR0Index) {
      if (Ref Fused = TryEmitBitwiseSelectLow(Op, DestIdx - FPR0Index, DestIdx - FPR0Index, SrcIdx - FPR0Index, Dest, Src)) {
        StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Fused);
        return;
      }
    }
  }

  DeriveOp(ALUOp, IROp, _VAdd(Size, ElementSize, Dest, Src));

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, ALUOp);
}

void OpDispatchBuilder::VectorXOROp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  // Special case for vector xor with itself being the optimal way for x86 to zero vector registers.
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    const auto ZeroRegister = LoadZeroVector(Size);
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, ZeroRegister);
    return;
  }

  ///< Regular code path
  VectorALUOp(Op, OP_VXOR, Size);
}

void OpDispatchBuilder::AVXVectorALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);
  auto Passthrough = [&](Ref Val) {
    return Size == OpSize::i128Bit ? _VMov(OpSize::i128Bit, Val) : Val;
  };

  // Integer/bitwise self-operand simplifications (never fold FP ops because FEAT_AFP flushes denormals).
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    switch (IROp) {
    case OP_VSUB:
    case OP_VSQSUB:
    case OP_VUQSUB:
    case OP_VCMPGT: StoreResultFPR(Op, LoadZeroVector(Size)); return;
    case OP_VAND:
    case OP_VOR:
    case OP_VSMIN:
    case OP_VSMAX:
    case OP_VUMIN:
    case OP_VUMAX:
    case OP_VURAVG: {
      Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
      StoreResultFPR(Op, Passthrough(Src1));
      return;
    }
    default: break;
    }
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  // Integer/bitwise known-zero and known-all-ones algebraic folds (never fold FP ops).
  // Note: leave OP_VXOR against all-ones to RFCE::FoldVectorBitwise so dead killed all-ones producers are also swept.
  {
    const bool Src1Zero = IsVectorKnownZero(Src1);
    const bool Src2Zero = IsVectorKnownZero(Src2);
    const bool Src1Ones = Size == OpSize::i128Bit && IsVectorKnownAllOnes(Src1);
    const bool Src2Ones = Size == OpSize::i128Bit && IsVectorKnownAllOnes(Src2);

    switch (IROp) {
    case OP_VXOR:
      if (Src2Zero) {
        StoreResultFPR(Op, Passthrough(Src1));
        return;
      }
      if (Src1Zero) {
        StoreResultFPR(Op, Passthrough(Src2));
        return;
      }
      break;
    case OP_VAND:
      if (Src1Zero || Src2Zero) {
        StoreResultFPR(Op, LoadZeroVector(Size));
        return;
      }
      if (Src2Ones) {
        StoreResultFPR(Op, Passthrough(Src1));
        return;
      }
      if (Src1Ones) {
        StoreResultFPR(Op, Passthrough(Src2));
        return;
      }
      break;
    case OP_VOR:
      if (Src1Ones || Src2Ones) {
        StoreResultFPR(Op, _VectorImm(Size, OpSize::i8Bit, 0xFF));
        return;
      }
      if (Src2Zero) {
        StoreResultFPR(Op, Passthrough(Src1));
        return;
      }
      if (Src1Zero) {
        StoreResultFPR(Op, Passthrough(Src2));
        return;
      }
      break;
    case OP_VADD:
    case OP_VSQADD:
    case OP_VUQADD:
    case OP_VUMAX:
      if (Src2Zero) {
        StoreResultFPR(Op, Passthrough(Src1));
        return;
      }
      if (Src1Zero) {
        StoreResultFPR(Op, Passthrough(Src2));
        return;
      }
      break;
    case OP_VSUB:
      if (Src2Zero) {
        StoreResultFPR(Op, Passthrough(Src1));
        return;
      }
      if (Src1Zero) {
        StoreResultFPR(Op, _VNeg(Size, ElementSize, Src2));
        return;
      }
      break;
    case OP_VSQSUB:
      if (Src2Zero) {
        StoreResultFPR(Op, Passthrough(Src1));
        return;
      }
      break;
    case OP_VUQSUB:
      if (Src2Zero) {
        StoreResultFPR(Op, Passthrough(Src1));
        return;
      }
      if (Src1Zero) {
        StoreResultFPR(Op, LoadZeroVector(Size));
        return;
      }
      break;
    case OP_VMUL:
    case OP_VUMIN:
      if (Src1Zero || Src2Zero) {
        StoreResultFPR(Op, LoadZeroVector(Size));
        return;
      }
      break;
    case OP_VCMPEQ:
      if (Src2Zero) {
        StoreResultFPR(Op, _VCMPEQZ(Size, ElementSize, Src1));
        return;
      }
      if (Src1Zero) {
        StoreResultFPR(Op, _VCMPEQZ(Size, ElementSize, Src2));
        return;
      }
      break;
    case OP_VCMPGT:
      if (Src2Zero) {
        StoreResultFPR(Op, _VCMPGTZ(Size, ElementSize, Src1));
        return;
      }
      if (Src1Zero) {
        StoreResultFPR(Op, _VCMPLTZ(Size, ElementSize, Src2));
        return;
      }
      break;
    default: break;
    }
  }

  if ((IROp == OP_VOR || IROp == OP_VXOR) && Size == OpSize::i128Bit && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    const int32_t DestIdx = VectorOperandIndex(Op->Dest);
    const int32_t Src0Idx = VectorOperandIndex(Op->Src[0]);
    const int32_t Src1Idx = VectorOperandIndex(Op->Src[1]);
    if (DestIdx >= FPR0Index && Src0Idx >= FPR0Index && Src1Idx >= FPR0Index) {
      if (Ref Fused = TryEmitBitwiseSelectLow(Op, DestIdx - FPR0Index, Src0Idx - FPR0Index, Src1Idx - FPR0Index, Src1, Src2)) {
        if (GetGuestVectorLength() == OpSize::i256Bit && GetOpHeader(WrapNode(Fused))->Size != OpSize::i128Bit) {
          Fused = _VMov(OpSize::i128Bit, Fused);
        }
        StoreResultFPR(Op, Fused);
        return;
      }
    }
  }

  DeriveOp(ALUOp, IROp, _VAdd(Size, ElementSize, Src1, Src2));

  StoreResultFPR(Op, ALUOp);
}

void OpDispatchBuilder::AVXVectorXOROp(OpcodeArgs) {
  // Special case for vector xor with itself being the optimal way for x86 to zero vector registers.
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    const auto DstSize = OpSizeFromDst(Op);
    const auto ZeroRegister = LoadZeroVector(DstSize);
    StoreResultFPR(Op, ZeroRegister);
    return;
  }

  ///< Regular code path
  AVXVectorALUOp(Op, OP_VXOR, OpSize::i128Bit);
}

void OpDispatchBuilder::VectorALUROp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);
  if (IROp == OP_VANDN && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);

  if (IROp == OP_VANDN && Size >= OpSize::i128Bit) {
    // VAndn(Src, Dest) = Src & ~Dest.
    if (IsVectorKnownZero(Src) || (Size == OpSize::i128Bit && IsVectorKnownAllOnes(Dest))) {
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
      return;
    }
    if (IsVectorKnownZero(Dest)) {
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
      return;
    }
    if (Size == OpSize::i128Bit && IsVectorKnownAllOnes(Src)) {
      StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, _VNot(Size, Dest));
      return;
    }
  }

  DeriveOp(ALUOp, IROp, _VAdd(Size, ElementSize, Src, Dest));

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, ALUOp);
}

Ref OpDispatchBuilder::VectorScalarInsertALUOpImpl(OpcodeArgs, IROps IROp, IR::OpSize DstSize, IR::OpSize ElementSize,
                                                   const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op,
                                                   bool ZeroUpperBits) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, DstSize, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Src2Op, SrcSize, Op->Flags, {.AllowUpperGarbage = true});

  // If OpSize == ElementSize then it only does the lower scalar op
  DeriveOp(ALUOp, IROp, _VFAddScalarInsert(DstSize, ElementSize, Src1, Src2, ZeroUpperBits));
  return ALUOp;
}

void OpDispatchBuilder::VectorScalarInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto DstSize = GetGuestVectorLength();
  auto Result = VectorScalarInsertALUOpImpl(Op, IROp, DstSize, ElementSize, Op->Dest, Op->Src[0], false);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::AVXVectorScalarInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto DstSize = GetGuestVectorLength();
  auto Result = VectorScalarInsertALUOpImpl(Op, IROp, DstSize, ElementSize, Op->Src[0], Op->Src[1], true);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

Ref OpDispatchBuilder::VectorScalarUnaryInsertALUOpImpl(OpcodeArgs, IROps IROp, IR::OpSize DstSize, IR::OpSize ElementSize,
                                                        const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op,
                                                        bool ZeroUpperBits) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, DstSize, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Src2Op, SrcSize, Op->Flags, {.AllowUpperGarbage = true});

  // If OpSize == ElementSize then it only does the lower scalar op
  DeriveOp(ALUOp, IROp, _VFSqrtScalarInsert(DstSize, ElementSize, Src1, Src2, ZeroUpperBits));
  return ALUOp;
}

void OpDispatchBuilder::VectorScalarUnaryInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto DstSize = GetGuestVectorLength();
  auto Result = VectorScalarUnaryInsertALUOpImpl(Op, IROp, DstSize, ElementSize, Op->Dest, Op->Src[0], false);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::AVXVectorScalarUnaryInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto DstSize = GetGuestVectorLength();
  auto Result = VectorScalarUnaryInsertALUOpImpl(Op, IROp, DstSize, ElementSize, Op->Src[0], Op->Src[1], true);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::InsertMMX_To_XMM_Vector_CVT_Int_To_Float(OpcodeArgs) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto DstSize = GetGuestVectorLength();
  const auto SrcSize = Op->Src[0].IsGPR() ? OpSize::i64Bit : OpSizeFromSrc(Op);

  Ref Dest = LoadSourceFPR_WithOpSize(Op, Op->Dest, DstSize, Op->Flags);
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);

  // Always 32-bit.
  const auto ElementSize = OpSize::i32Bit;
  // Always signed
  Dest = _VSToFVectorInsert(DstSize, ElementSize, ElementSize, Dest, Src, true, false);

  StoreResultFPR_WithOpSize(Op, Op->Dest, Dest, DstSize);
}

Ref OpDispatchBuilder::InsertCVTGPR_To_FPRImpl(OpcodeArgs, IR::OpSize DstSize, IR::OpSize DstElementSize, const X86Tables::DecodedOperand& Src1Op,
                                               const X86Tables::DecodedOperand& Src2Op, bool ZeroUpperBits) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, DstSize, Op->Flags);

  if (Src2Op.IsGPR()) {
    // If the source is a GPR then convert directly from the GPR.
    auto Src2 = LoadSourceGPR_WithOpSize(Op, Src2Op, GetGPROpSize(), Op->Flags);
    return _VSToFGPRInsert(DstSize, DstElementSize, SrcSize, Src1, Src2, ZeroUpperBits);
  } else if (SrcSize != DstElementSize) {
    // If the source is from memory but the Source size and destination size aren't the same,
    // then it is more optimal to load in to a GPR and convert between GPR->FPR.
    // ARM GPR->FPR conversion supports different size source and destinations while FPR->FPR doesn't.
    auto Src2 = LoadSourceGPR(Op, Src2Op, Op->Flags);
    return _VSToFGPRInsert(DstSize, DstElementSize, SrcSize, Src1, Src2, ZeroUpperBits);
  }

  // In the case of cvtsi2s{s,d} where the source and destination are the same size,
  // then it is more optimal to load in to the FPR register directly and convert there.
  auto Src2 = LoadSourceFPR(Op, Src2Op, Op->Flags);
  // Always signed
  return _VSToFVectorInsert(DstSize, DstElementSize, DstElementSize, Src1, Src2, false, ZeroUpperBits);
}

void OpDispatchBuilder::InsertCVTGPR_To_FPR(OpcodeArgs, IR::OpSize DstElementSize) {
  const auto DstSize = GetGuestVectorLength();
  auto Result = InsertCVTGPR_To_FPRImpl(Op, DstSize, DstElementSize, Op->Dest, Op->Src[0], false);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::AVXInsertCVTGPR_To_FPR(OpcodeArgs, IR::OpSize DstElementSize) {
  const auto DstSize = GetGuestVectorLength();
  Ref Result = InsertCVTGPR_To_FPRImpl(Op, DstSize, DstElementSize, Op->Src[0], Op->Src[1], true);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

Ref OpDispatchBuilder::InsertScalar_CVT_Float_To_FloatImpl(OpcodeArgs, IR::OpSize DstSize, IR::OpSize DstElementSize,
                                                           IR::OpSize SrcElementSize, const X86Tables::DecodedOperand& Src1Op,
                                                           const X86Tables::DecodedOperand& Src2Op, bool ZeroUpperBits) {

  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = Src2Op.IsGPR() ? OpSize::i128Bit : SrcElementSize;

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, DstSize, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Src2Op, SrcSize, Op->Flags, {.AllowUpperGarbage = true});

  return _VFToFScalarInsert(DstSize, DstElementSize, SrcElementSize, Src1, Src2, ZeroUpperBits);
}

void OpDispatchBuilder::InsertScalar_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize) {
  const auto DstSize = GetGuestVectorLength();
  Ref Result = InsertScalar_CVT_Float_To_FloatImpl(Op, DstSize, DstElementSize, SrcElementSize, Op->Dest, Op->Src[0], false);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::AVXInsertScalar_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize) {
  const auto DstSize = GetGuestVectorLength();
  Ref Result = InsertScalar_CVT_Float_To_FloatImpl(Op, DstSize, DstElementSize, SrcElementSize, Op->Src[0], Op->Src[1], true);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

RoundMode OpDispatchBuilder::TranslateRoundType(uint8_t Mode) {
  const uint64_t RoundControlSource = (Mode >> 2) & 1;
  uint64_t RoundControl = Mode & 0b11;

  static constexpr std::array SourceModes = {
    RoundMode::Nearest,
    RoundMode::NegInfinity,
    RoundMode::PosInfinity,
    RoundMode::TowardsZero,
  };

  return RoundControlSource ? RoundMode::Host : SourceModes[RoundControl];
}

Ref OpDispatchBuilder::InsertScalarRoundImpl(OpcodeArgs, IR::OpSize DstSize, IR::OpSize ElementSize, const X86Tables::DecodedOperand& Src1Op,
                                             const X86Tables::DecodedOperand& Src2Op, uint64_t Mode, bool ZeroUpperBits) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, DstSize, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Src2Op, SrcSize, Op->Flags, {.AllowUpperGarbage = true});

  const auto SourceMode = TranslateRoundType(Mode);
  auto ALUOp = _VFToIScalarInsert(DstSize, ElementSize, Src1, Src2, SourceMode, ZeroUpperBits);

  return ALUOp;
}

void OpDispatchBuilder::InsertScalarRound(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t Mode = Op->Src[1].Literal();
  const auto DstSize = GetGuestVectorLength();

  Ref Result = InsertScalarRoundImpl(Op, DstSize, ElementSize, Op->Dest, Op->Src[0], Mode, false);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::AVXInsertScalarRound(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t Mode = Op->Src[2].Literal();
  const auto DstSize = GetGuestVectorLength();

  Ref Result = InsertScalarRoundImpl(Op, DstSize, ElementSize, Op->Src[0], Op->Src[1], Mode, true);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

Ref OpDispatchBuilder::InsertScalarFCMPOpImpl(OpSize Size, IR::OpSize OpDstSize, IR::OpSize ElementSize, Ref Src1, Ref Src2,
                                              uint8_t CompType, bool ZeroUpperBits) {
  switch (static_cast<VectorCompareType>(CompType)) {
  case VectorCompareType::EQ_OQ:
  case VectorCompareType::EQ_OS: return _VFCMPScalarInsert(Size, ElementSize, Src1, Src2, FloatCompareOp::EQ, ZeroUpperBits);
  case VectorCompareType::LT_OS: // GT(Swapped operand)
  case VectorCompareType::LT_OQ: return _VFCMPScalarInsert(Size, ElementSize, Src1, Src2, FloatCompareOp::LT, ZeroUpperBits);
  case VectorCompareType::LE_OS: // GE(Swapped operand)
  case VectorCompareType::LE_OQ: return _VFCMPScalarInsert(Size, ElementSize, Src1, Src2, FloatCompareOp::LE, ZeroUpperBits);
  case VectorCompareType::UNORD_Q:
  case VectorCompareType::UNORD_S: return _VFCMPScalarInsert(Size, ElementSize, Src1, Src2, FloatCompareOp::UNO, ZeroUpperBits);
  case VectorCompareType::NEQ_UQ:
  case VectorCompareType::NEQ_US: return _VFCMPScalarInsert(Size, ElementSize, Src1, Src2, FloatCompareOp::NEQ, ZeroUpperBits);
  case VectorCompareType::NLT_US: // NGT(Swapped operand)
  case VectorCompareType::NLT_UQ: {
    Ref Result = _VFCMPLT(ElementSize, ElementSize, Src1, Src2);
    Result = _VNot(ElementSize, Result);
    // Insert the lower bits
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::NLE_US: // NGE(Swapped operand)
  case VectorCompareType::NLE_UQ: {
    Ref Result = _VFCMPLE(ElementSize, ElementSize, Src1, Src2);
    Result = _VNot(ElementSize, Result);
    // Insert the lower bits
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::ORD_Q:
  case VectorCompareType::ORD_S: return _VFCMPScalarInsert(Size, ElementSize, Src1, Src2, FloatCompareOp::ORD, ZeroUpperBits);
  case VectorCompareType::NGT_UQ:
  case VectorCompareType::NGT_US: {
    Ref Result = _VFCMPLT(ElementSize, ElementSize, Src2, Src1);
    Result = _VNot(ElementSize, Result);
    // Insert the lower bits
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::NGE_UQ:
  case VectorCompareType::NGE_US: {
    Ref Result = _VFCMPLE(ElementSize, ElementSize, Src2, Src1);
    Result = _VNot(ElementSize, Result);
    // Insert the lower bits
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::GT_OQ:
  case VectorCompareType::GT_OS: {
    Ref Result = _VFCMPLT(ElementSize, ElementSize, Src2, Src1);
    // Insert the lower bits
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::GE_OQ:
  case VectorCompareType::GE_OS: {
    Ref Result = _VFCMPLE(ElementSize, ElementSize, Src2, Src1);
    // Insert the lower bits
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::EQ_UQ:
  case VectorCompareType::EQ_US: {
    // True iff a == b or unordered: equivalent to !((a < b) | (b < a)) in IEEE-754 (including ±0, Inf, NaN, DAZ).
    Ref Less = _VFCMPLT(ElementSize, ElementSize, Src1, Src2);
    Ref Greater = _VFCMPLT(ElementSize, ElementSize, Src2, Src1);
    Ref Result = _VNot(OpSize::i64Bit, _VOr(OpSize::i64Bit, Less, Greater));
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::NEQ_OQ:
  case VectorCompareType::NEQ_OS: {
    // True iff ordered and a != b: equivalent to (a < b) | (b < a) in IEEE-754 (including ±0, Inf, NaN, DAZ).
    Ref Less = _VFCMPLT(ElementSize, ElementSize, Src1, Src2);
    Ref Greater = _VFCMPLT(ElementSize, ElementSize, Src2, Src1);
    Ref Result = _VOr(OpSize::i64Bit, Less, Greater);
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, Result);
  }
  case VectorCompareType::FALSE_OQ:
  case VectorCompareType::FALSE_OS: return _VInsGPR(OpDstSize, ElementSize, 0, Src1, _InlineConstant(0));
  case VectorCompareType::TRUE_UQ:
  case VectorCompareType::TRUE_US:
    return _VInsElement(OpDstSize, ElementSize, 0, 0, Src1, _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF, 0));
  }
  FEX_UNREACHABLE;
}

void OpDispatchBuilder::InsertScalarFCMPOp(OpcodeArgs, IR::OpSize ElementSize) {
  const uint8_t CompType = Op->Src[1].Literal() & 0b111;
  const auto DstSize = GetGuestVectorLength();
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Op->Dest, DstSize, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags, {.AllowUpperGarbage = true});

  Ref Result = InsertScalarFCMPOpImpl(DstSize, OpSizeFromDst(Op), ElementSize, Src1, Src2, CompType, false);

  // ARM doesn't have any instructions that handle the semantics of NLT and NLE directly.
  // In fact, these are the two SSE compatison types where we cannot use VFCMPScalarInsert
  // to handle them. They need to be handled separately due to negation. So, to avoid
  // making all other comparison types suffer, we can just special case these two for insertion.
  //
  // All other comparison types do insertion as part of their behavior, so these can go down
  // the non-insertion path.
  const auto VCompType = VectorCompareType {CompType};
  if (VCompType == VectorCompareType::NLT_US || VCompType == VectorCompareType::NLE_US) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  } else {
    StoreResultFPR(Op, Result);
  }
}

void OpDispatchBuilder::AVXInsertScalarFCMPOp(OpcodeArgs, IR::OpSize ElementSize) {
  const uint8_t CompType = Op->Src[2].Literal() & 0b11111;
  const auto DstSize = GetGuestVectorLength();
  const auto SrcSize = OpSizeFromSrc(Op);

  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], DstSize, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], SrcSize, Op->Flags, {.AllowUpperGarbage = true});

  Ref Result = InsertScalarFCMPOpImpl(DstSize, OpSizeFromDst(Op), ElementSize, Src1, Src2, CompType, true);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::RSqrt3DNowOp(OpcodeArgs, bool Duplicate) {
  const auto Size = OpSizeFromSrc(Op);
  const auto ElementSize = OpSize::i32Bit;

  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], Size, Op->Flags);

  // For the sqrt reciprocal in 3DNow!, if the source is negative,
  // then the result has the same sign as the source but the result is always calculated
  // as if the source was positive.
  Ref AbsSrc = _VFAbs(Size, ElementSize, Src);
  Ref PosRSqrt = _VFRSqrtPrecision(Size, ElementSize, AbsSrc);
  Ref Result = _VFCopySign(Size, ElementSize, PosRSqrt, Src);

  if (Duplicate) {
    Result = _VDupElement(Size, ElementSize, Result, 0);
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VectorUnaryOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  // In the event of a scalar operation and a vector source, then
  // we can specify the entire vector length in order to avoid
  // unnecessary sign extension on the element to be operated on.
  // In the event of a memory operand, we load the exact element size.
  const auto Size = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], Size, Op->Flags);

  DeriveOp(ALUOp, IROp, _VFSqrt(Size, ElementSize, Src));

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, ALUOp);
}

void OpDispatchBuilder::AVXVectorUnaryOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  // In the event of a scalar operation and a vector source, then
  // we can specify the entire vector length in order to avoid
  // unnecessary sign extension on the element to be operated on.
  // In the event of a memory operand, we load the exact element size.
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);

  DeriveOp(ALUOp, IROp, _VFSqrt(SrcSize, ElementSize, Src));

  // NOTE: We don't need to clear the upper lanes here, since the
  //       IR ops make use of 128-bit AdvSimd for 128-bit cases,
  //       which, on hardware with SVE, zero-extends as part of
  //       storing into the destination.

  StoreResultFPR(Op, ALUOp);
}

void OpDispatchBuilder::VectorUnaryDuplicateOpImpl(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  DeriveOp(ALUOp, IROp, _VFSqrt(ElementSize, ElementSize, Src));

  // Duplicate the lower bits
  auto Result = _VDupElement(Size, ElementSize, ALUOp, 0);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VectorUnaryDuplicateOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  VectorUnaryDuplicateOpImpl(Op, IROp, ElementSize);
}

void OpDispatchBuilder::MOVQOp(OpcodeArgs, VectorOpType VectorType) {
  const auto SrcSize = Op->Src[0].IsGPR() ? OpSize::i128Bit : OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  // This instruction is a bit special that if the destination is a register then it'll ZEXT the 64bit source to 128bit
  if (Op->Dest.IsGPR()) {
    const auto gpr = Op->Dest.Data.GPR.GPR;
    const auto gprIndex = gpr - X86State::REG_XMM_0;

    auto Reg = VZeroExtendOperand(OpSize::i64Bit, Op->Src[0], Src);
    StoreXMMRegister_WithAVXInsert(VectorType, gprIndex, Reg);
  } else {
    // This is simple, just store the result
    StoreResultFPR(Op, Src);
  }
}

void OpDispatchBuilder::MOVQMMXOp(OpcodeArgs) {
  // Partial store into bottom 64-bits, leave the upper bits unaffected.
  if (MMXState == MMXState_X87) {
    ChgStateX87_MMX();
  }
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit});
  StoreResultFPR(Op, Src, OpSize::i8Bit);
}

void OpDispatchBuilder::MOVMSKOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  if (IsVectorKnownZero(Src)) {
    StoreResultGPR_WithOpSize(Op, Op->Dest, Constant(0), GetGPROpSize());
    return;
  }
  if (Size == OpSize::i128Bit && IsVectorKnownAllOnes(Src)) {
    StoreResultGPR_WithOpSize(Op, Op->Dest, Constant(ElementSize == OpSize::i32Bit ? 0xFULL : 0x3ULL), GetGPROpSize());
    return;
  }

  const auto F32Handler = [this](Ref Input, OpSize VecSize) {
    // Turn each 32-bit sign bit into a canonical 32-bit mask (elided when already canonical),
    // then narrow each 64-bit pair right by 31 so [s0, s1] sit at bits [0..1] and [s2, s3] at [32..33].
    Ref Mask = GetCanonicalMaskWidth(Input) >= OpSize::i32Bit ? Input : _VCMPLTZ(VecSize, OpSize::i32Bit, Input);
    Ref Narrow = _VUShrNI(VecSize, OpSize::i64Bit, Mask, 31);
    Ref GPR = _VExtractToGPR(VecSize, OpSize::i64Bit, Narrow, 0);
    GPR = _Bfi(OpSize::i64Bit, 2, 30, GPR, GPR);
    return _Bfe(OpSize::i64Bit, 4, 30, GPR);
  };

  const auto F64Handler = [this](Ref Input, OpSize VecSize) -> Ref {
    // UnZip2 the 64-bit elements as 32-bit to get the sign bits closer.
    // Sign bits are now in bit positions 31 and 63 after this.
    const bool Canonical = GetCanonicalMaskWidth(Input) >= OpSize::i64Bit;
    Input = _VUnZip2(VecSize, OpSize::i32Bit, Input, Input);
    // Extract the low 64-bits to GPR in one move.
    Ref GPR = _VExtractToGPR(VecSize, OpSize::i64Bit, Input, 0);
    if (Canonical) {
      // Every bit of each 32-bit half equals its sign bit, so bit 31 = s0 and bit 32 = s1.
      return _Bfe(OpSize::i64Bit, 2, 31, GPR);
    }
    // BFI the sign bit in 31 in to 62.
    // Inserting the full lower 32-bits offset 31 so the sign bit ends up at offset 63.
    GPR = _Bfi(OpSize::i64Bit, 32, 31, GPR, GPR);
    // Shift right to only get the two sign bits we care about.
    return _Lshr(OpSize::i64Bit, GPR, Constant(62));
  };

  if (Size == OpSize::i128Bit) {
    Ref GPR = ElementSize == OpSize::i32Bit ? F32Handler(Src, Size) : F64Handler(Src, Size);
    StoreResultGPR_WithOpSize(Op, Op->Dest, GPR, GetGPROpSize());
  } else {
    Ref UpperLane = _VDupElement(Size, OpSize::i128Bit, Src, 1);
    Ref Result {};

    if (ElementSize == OpSize::i32Bit) {
      // UnZip2 all 8 upper 16-bit halves, then their 8 top bytes into the lower
      // 64 bits so the 8 sign bits sit at positions 7, 15, ..., 63.
      Ref Fused = _VUnZip2(OpSize::i128Bit, OpSize::i16Bit, Src, UpperLane);
      Fused = _VUnZip2(OpSize::i128Bit, OpSize::i8Bit, Fused, Fused);
      Ref GPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Fused, 0);
      GPR = _And(OpSize::i64Bit, GPR, Constant(0x8080'8080'8080'8080ULL));
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 7);
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 14);
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 28);
      Result = _Bfe(OpSize::i64Bit, 8, 7, GPR);
    } else {
      Ref Fused = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src, UpperLane);
      Result = F32Handler(Fused, OpSize::i128Bit);
    }
    StoreResultGPR_WithOpSize(Op, Op->Dest, Result, GetGPROpSize());
  }
}

void OpDispatchBuilder::MOVMSKOpOne(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is256Bit = SrcSize == OpSize::i256Bit;
  const auto ExtractSize = Is256Bit ? OpSize::i32Bit : OpSize::i16Bit;

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  if (IsVectorKnownZero(Src)) {
    StoreResultGPR(Op, Constant(0));
    return;
  }
  if (SrcSize == OpSize::i128Bit && IsVectorKnownAllOnes(Src)) {
    StoreResultGPR(Op, Constant(0xFFFF));
    return;
  }

  const auto MaskWidth = GetCanonicalMaskWidth(Src);
  if (SrcSize == OpSize::i128Bit && MaskWidth >= OpSize::i32Bit) {
    // Each byte in a comparison lane has the same sign. A qword mask
    // needs just the two bytes straddling the lane boundary. For dwords,
    // narrow four identical-bit groups from 32 to 16 to 8 to 4 bits.
    Ref Packed = Src;
    if (MaskWidth == OpSize::i64Bit) {
      Packed = _VExtr(SrcSize, OpSize::i8Bit, Src, Src, 7);
    } else if (MaskWidth == OpSize::i32Bit) {
      Packed = _VUShrNI(SrcSize, OpSize::i64Bit, Src, 16);
      Packed = _VUShrNI(SrcSize, OpSize::i32Bit, Packed, 8);
      Packed = _VUShrNI(SrcSize, OpSize::i16Bit, Packed, 4);
    }
    StoreResultGPR(Op, _VExtractToGPR(SrcSize, OpSize::i16Bit, Packed, 0));
    return;
  }

  Ref VMask = LoadAndCacheNamedVectorConstant(SrcSize, NAMED_VECTOR_MOVMASKB);
  Ref Mask = MaskWidth >= OpSize::i8Bit ? Src : _VCMPLTZ(SrcSize, OpSize::i8Bit, Src);
  auto VAnd = _VAnd(SrcSize, Mask, VMask);

  if (SrcSize == OpSize::i64Bit) {
    // 64-bit VAnd zeroes bits [127:64], so a single 16-byte addv sums all 8 bit-weight lanes.
    auto Sum = _VAddV(OpSize::i128Bit, OpSize::i8Bit, VAnd);
    auto Result = _VExtractToGPR(OpSize::i128Bit, OpSize::i8Bit, Sum, 0);
    StoreResultGPR(Op, Result);
    return;
  }

  // Since we also handle the MM MOVMSKB here too,
  // we need to clamp the lower bound.
  const auto VAdd1Size = std::max(SrcSize, OpSize::i128Bit);
  const auto VAdd2Size = std::max(SrcSize >> 1, OpSize::i64Bit);

  auto VAdd1 = _VAddP(VAdd1Size, OpSize::i8Bit, VAnd, VAnd);
  auto VAdd2 = _VAddP(VAdd2Size, OpSize::i8Bit, VAdd1, VAdd1);
  auto VAdd3 = _VAddP(OpSize::i64Bit, OpSize::i8Bit, VAdd2, VAdd2);

  auto Result = _VExtractToGPR(SrcSize, ExtractSize, VAdd3, 0);

  StoreResultGPR(Op, Result);
}

void OpDispatchBuilder::PUNPCKLOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  auto ALUOp = _VZip(Size, ElementSize, Dest, Src);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, ALUOp);
}

void OpDispatchBuilder::VPUNPCKLOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result {};
  if (Is128Bit) {
    Result = _VZip(SrcSize, ElementSize, Src1, Src2);
  } else {
    Ref ZipLo = _VZip(SrcSize, ElementSize, Src1, Src2);
    Ref ZipHi = _VZip2(SrcSize, ElementSize, Src1, Src2);

    Result = _VInsElement(SrcSize, OpSize::i128Bit, 1, 0, ZipLo, ZipHi);
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PUNPCKHOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  auto ALUOp = _VZip2(Size, ElementSize, Dest, Src);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, ALUOp);
}

void OpDispatchBuilder::VPUNPCKHOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result {};
  if (Is128Bit) {
    Result = _VZip2(SrcSize, ElementSize, Src1, Src2);
  } else {
    Ref ZipLo = _VZip(SrcSize, ElementSize, Src1, Src2);
    Ref ZipHi = _VZip2(SrcSize, ElementSize, Src1, Src2);

    Result = _VInsElement(SrcSize, OpSize::i128Bit, 0, 1, ZipHi, ZipLo);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::GeneratePSHUFBMask(IR::OpSize SrcSize) {
  // PSHUFB doesn't 100% match VTBL behaviour
  // VTBL will set the element zero if the index is greater than
  // the number of elements in the array
  //
  // Bit 7 is the only bit that is supposed to set elements to zero with PSHUFB
  // Mask the selection bits and top bit correctly
  // Bits [6:4] is reserved for 128-bit/256-bit
  // Bits [6:3] is reserved for 64-bit
  const uint8_t MaskImm = SrcSize == OpSize::i64Bit ? 0b1000'0111 : 0b1000'1111;

  // Code with one PSHUFB usually has several, so load the mask once per block.
  Ref& Mask = CachedPSHUFBMask[FEXCore::ilog2(IR::OpSizeToSize(SrcSize))];
  if (!Mask) {
    Mask = _VectorImm(SrcSize, OpSize::i8Bit, MaskImm);
    HasCachedPSHUFBMask = true;
  }
  return Mask;
}

Ref OpDispatchBuilder::PSHUFBOpImpl(IR::OpSize SrcSize, Ref Src1, Ref Src2, Ref MaskVector) {
  const auto Is256Bit = SrcSize == OpSize::i256Bit;

  // We perform the 256-bit version as two 128-bit operations due to
  // the lane splitting behavior, so cap the maximum size at 16.
  const auto SanitizedSrcSize = std::min(SrcSize, OpSize::i128Bit);

  if (IsVectorKnownZero(Src1) || (!Is256Bit && IsVectorKnownAllOnes(Src2))) {
    // Shuffling an all-zero table or indexing with every sign bit set produces zero.
    return LoadZeroVector(SrcSize);
  }

  if (IsVectorKnownZero(Src2)) {
    // All-zero selector broadcasts byte 0 of each 128-bit (or 64-bit MMX) lane.
    Ref Low = _VDupElement(SanitizedSrcSize, OpSize::i8Bit, Src1, 0);
    if (!Is256Bit) {
      return Low;
    }
    Ref HighSrc1 = _VDupElement(SrcSize, OpSize::i128Bit, Src1, 1);
    Ref High = _VDupElement(SanitizedSrcSize, OpSize::i8Bit, HighSrc1, 0);
    return _VInsElement(SrcSize, OpSize::i128Bit, 1, 0, Low, High);
  }

  if (SrcSize == OpSize::i128Bit) {
    // Every lookup returns 0xff unless the selector is negative as a signed byte.
    if (IsVectorKnownAllOnes(Src1)) {
      return _VCMPGT(SrcSize, OpSize::i8Bit, Src2, Src1);
    }
    // A comparison mask already contains only 0 (byte zero) and 0xff (out of range).
    if (IsByteMask(Src2)) {
      return _VTBL1(SrcSize, Src1, Src2);
    }
  }

  Ref MaskedIndices = _VAnd(SrcSize, Src2, MaskVector);

  Ref Low = _VTBL1(SanitizedSrcSize, Src1, MaskedIndices);
  if (!Is256Bit) {
    return Low;
  }

  Ref HighSrc1 = _VDupElement(SrcSize, OpSize::i128Bit, Src1, 1);
  Ref High = _VTBL1(SanitizedSrcSize, HighSrc1, MaskedIndices);
  return _VInsElement(SrcSize, OpSize::i128Bit, 1, 0, Low, High);
}

void OpDispatchBuilder::PSHUFBOp(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref Result = PSHUFBOpImpl(SrcSize, Src1, Src2, GeneratePSHUFBMask(SrcSize));
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSHUFBOp(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = PSHUFBOpImpl(SrcSize, Src1, Src2, GeneratePSHUFBMask(SrcSize));
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PShufWLane(IR::OpSize Size, FEXCore::IR::IndexNamedVectorConstant IndexConstant, bool LowLane, Ref IncomingLane,
                                  uint8_t Shuffle) {
  constexpr auto IdentityCopy = 0b11'10'01'00;

  const bool Is128BitLane = Size == OpSize::i128Bit;
  const auto NumElements = IR::NumElements(Size, IR::OpSize::i16Bit);
  const auto HalfNumElements = NumElements >> 1;
  const auto Base = LowLane ? 0U : HalfNumElements;

  // Combine a 128-bit vector whose low and high 64-bit halves are identical
  // with the untouched half of IncomingLane.
  const auto MergeDup = [&](Ref Dup) -> Ref {
    if (!Is128BitLane) {
      return Dup;
    }
    if (LowLane) {
      // DUP goes low, Source goes high.
      return _VTrn2(Size, OpSize::i64Bit, Dup, IncomingLane);
    }
    // Source goes low, DUP goes high.
    return _VTrn(Size, OpSize::i64Bit, IncomingLane, Dup);
  };

  // Combine a permuted 128-bit vector whose matching 64-bit half holds the
  // shuffled elements with the untouched half of IncomingLane.
  // Keeping IncomingLane as DestVector emits 2 instructions for in-place
  // Dst == Src (including the high lane of 256-bit AVX128) and 3 for Dst != Src.
  const auto MergeHalf = [&](Ref Perm) -> Ref {
    if (!Is128BitLane) {
      return Perm;
    }
    if (LowLane) {
      return _VInsElement(Size, OpSize::i64Bit, 0, 0, IncomingLane, Perm);
    }
    return _VInsElement(Size, OpSize::i64Bit, 1, 1, IncomingLane, Perm);
  };

  switch (Shuffle) {
  case IdentityCopy: {
    // Special case identity copy.
    return IncomingLane;
  }
  case 0b00'00'00'00:
  case 0b01'01'01'01:
  case 0b10'10'10'10:
  case 0b11'11'11'11: {
    // Special case element duplicate and broadcast to low or high 64-bits.
    Ref Dup = _VDupElement(Size, OpSize::i16Bit, IncomingLane, Base + (Shuffle & 0b11));
    return MergeDup(Dup);
  }
  case 0b01'00'01'00:
  case 0b11'10'11'10: {
    // Duplicate low or high 32-bit pair across the 64-bit half.
    const auto PairIdx = (LowLane ? 0U : 2U) + (Shuffle == 0b11'10'11'10 ? 1U : 0U);
    Ref Dup = _VDupElement(Size, OpSize::i32Bit, IncomingLane, PairIdx);
    return MergeDup(Dup);
  }
  case 0b10'11'00'01: {
    // Swap adjacent 16-bit elements within each 32-bit word: [w1, w0, w3, w2].
    return MergeHalf(_VRev32(Size, OpSize::i16Bit, IncomingLane));
  }
  case 0b00'01'10'11: {
    // Reverse all four 16-bit elements within the 64-bit half: [w3, w2, w1, w0].
    return MergeHalf(_VRev64(Size, OpSize::i16Bit, IncomingLane));
  }
  case 0b01'00'11'10: {
    // Swap the two 32-bit halves within the 64-bit half: [w2, w3, w0, w1].
    return MergeHalf(_VRev64(Size, OpSize::i32Bit, IncomingLane));
  }
  case 0b01'01'00'00: {
    // Duplicate lower two 16-bit elements: [w0, w0, w1, w1].
    if (LowLane) {
      return MergeHalf(_VZip(Size, OpSize::i16Bit, IncomingLane, IncomingLane));
    }
    Ref Zip = _VZip2(Size, OpSize::i16Bit, IncomingLane, IncomingLane);
    return _VTrn(Size, OpSize::i64Bit, IncomingLane, Zip);
  }
  case 0b11'11'10'10: {
    // Duplicate upper two 16-bit elements: [w2, w2, w3, w3].
    if (LowLane) {
      if (!Is128BitLane) {
        return _VZip2(Size, OpSize::i16Bit, IncomingLane, IncomingLane);
      }
      Ref Zip = _VZip(Size, OpSize::i16Bit, IncomingLane, IncomingLane);
      return _VTrn2(Size, OpSize::i64Bit, Zip, IncomingLane);
    }
    return MergeHalf(_VZip2(Size, OpSize::i16Bit, IncomingLane, IncomingLane));
  }
  case 0b10'10'00'00: {
    // Duplicate even 16-bit elements: [w0, w0, w2, w2].
    return MergeHalf(_VTrn(Size, OpSize::i16Bit, IncomingLane, IncomingLane));
  }
  case 0b11'11'01'01: {
    // Duplicate odd 16-bit elements: [w1, w1, w3, w3].
    return MergeHalf(_VTrn2(Size, OpSize::i16Bit, IncomingLane, IncomingLane));
  }
  case 0b10'00'10'00: {
    // Even 16-bit elements broadcast: [w0, w2, w0, w2] (1-op on 64-bit MMX PSHUFW; 128-bit uses cached TBL).
    if (LowLane && !Is128BitLane) {
      return _VUnZip(OpSize::i64Bit, OpSize::i16Bit, IncomingLane, IncomingLane);
    }
    break;
  }
  case 0b11'01'11'01: {
    // Odd 16-bit elements broadcast: [w1, w3, w1, w3] (1-op on 64-bit MMX PSHUFW; 128-bit uses cached TBL).
    if (LowLane && !Is128BitLane) {
      return _VUnZip2(OpSize::i64Bit, OpSize::i16Bit, IncomingLane, IncomingLane);
    }
    break;
  }
  case 0b00'11'10'01: {
    // Rotate low 4 16-bit elements right by 1 word: [w1, w2, w3, w0] (1-op on 64-bit MMX PSHUFW).
    if (LowLane && !Is128BitLane) {
      return _VExtr(OpSize::i64Bit, OpSize::i8Bit, IncomingLane, IncomingLane, 2);
    }
    break;
  }
  case 0b10'01'00'11: {
    // Rotate low 4 16-bit elements left by 1 word: [w3, w0, w1, w2] (1-op on 64-bit MMX PSHUFW).
    if (LowLane && !Is128BitLane) {
      return _VExtr(OpSize::i64Bit, OpSize::i8Bit, IncomingLane, IncomingLane, 6);
    }
    break;
  }
  // Single-element self-inserts (3 of 4 lanes are identity).
  case 0b11'10'01'01:
  case 0b11'10'01'10:
  case 0b11'10'01'11: return _VInsElement(Size, OpSize::i16Bit, Base + 0, Base + (Shuffle & 0b11), IncomingLane, IncomingLane);
  case 0b11'10'00'00:
  case 0b11'10'10'00:
  case 0b11'10'11'00: return _VInsElement(Size, OpSize::i16Bit, Base + 1, Base + ((Shuffle >> 2) & 0b11), IncomingLane, IncomingLane);
  case 0b11'00'01'00:
  case 0b11'01'01'00:
  case 0b11'11'01'00: return _VInsElement(Size, OpSize::i16Bit, Base + 2, Base + ((Shuffle >> 4) & 0b11), IncomingLane, IncomingLane);
  case 0b00'10'01'00:
  case 0b01'10'01'00:
  case 0b10'10'01'00: return _VInsElement(Size, OpSize::i16Bit, Base + 3, Base + ((Shuffle >> 6) & 0b11), IncomingLane, IncomingLane);
  default: break;
  }
  // PSHUFLW needs to scale index by 16.
  // PSHUFHW needs to scale index by 16.
  // PSHUFW (mmx) also needs to scale by 16 to get correct low element.
  auto LookupIndexes = LoadAndCacheIndexedNamedVectorConstant(Size, IndexConstant, Shuffle * 16);
  return _VTBL1(Size, IncomingLane, LookupIndexes);
}

void OpDispatchBuilder::PSHUFW8ByteOp(OpcodeArgs) {
  uint8_t Shuffle = Op->Src[1].Literal();
  const auto Size = OpSizeFromSrc(Op);
  const auto TBLIndex = FEXCore::IR::INDEXED_NAMED_VECTOR_PSHUFLW;
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  // Single MMX 64-bit shuffle. Shuffle selector can fit full selection.
  Ref Dest {};
  switch (Shuffle) {
  // Single-instruction shuffle operations.
  case 0b00'00'00'00: Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0); break;
  case 0b00'01'10'11: Dest = _VRev64(OpSize::i64Bit, OpSize::i16Bit, Src); break;
  case 0b00'10'01'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Src, Src); break;
  case 0b01'00'01'00: Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src); break;
  case 0b00'11'10'01: Dest = _VExtr(OpSize::i64Bit, OpSize::i16Bit, Src, Src, 1); break;
  case 0b01'00'11'10: Dest = _VRev64(OpSize::i64Bit, OpSize::i32Bit, Src); break;
  case 0b01'01'00'00: Dest = _VZip(OpSize::i64Bit, OpSize::i16Bit, Src, Src); break;
  case 0b01'01'01'01: Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1); break;
  case 0b01'10'01'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Src, Src); break;
  case 0b10'00'10'00: Dest = _VUnZip(OpSize::i64Bit, OpSize::i16Bit, Src, Src); break;
  case 0b10'01'00'11: Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Src, 6); break;
  case 0b10'10'00'00: Dest = _VTrn(OpSize::i64Bit, OpSize::i16Bit, Src, Src); break;
  case 0b10'10'01'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Src, Src); break;
  case 0b10'10'10'10: Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2); break;
  case 0b10'11'00'01: Dest = _VRev32(OpSize::i64Bit, OpSize::i16Bit, Src); break;
  case 0b11'00'01'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Src, Src); break;
  case 0b11'01'01'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Src, Src); break;
  case 0b11'01'11'01: Dest = _VUnZip2(OpSize::i64Bit, OpSize::i16Bit, Src, Src); break;
  case 0b11'10'00'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Src, Src); break;
  case 0b11'10'01'00: Dest = Src; break;
  case 0b11'10'01'01: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Src, Src); break;
  case 0b11'10'01'10: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Src, Src); break;
  case 0b11'10'01'11: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src); break;
  case 0b11'10'10'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Src, Src); break;
  case 0b11'10'11'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Src, Src); break;
  case 0b11'10'11'10: Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1); break;
  case 0b11'11'01'00: Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Src, Src); break;
  case 0b11'11'01'01: Dest = _VTrn2(OpSize::i64Bit, OpSize::i16Bit, Src, Src); break;
  case 0b11'11'10'10: Dest = _VZip2(OpSize::i64Bit, OpSize::i16Bit, Src, Src); break;
  case 0b11'11'11'11: Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3); break;
  // Two instruction shuffle operations.
  case 0b00'00'00'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Dest, Src);
    break;
  case 0b00'00'00'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Dest, Src);
    break;
  case 0b00'00'00'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Dest, Src);
    break;
  case 0b00'00'01'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 1, Dest, Src);
    break;
  case 0b00'00'10'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Dest, Src);
    break;
  case 0b00'00'11'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Dest, Src);
    break;
  case 0b00'00'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i32Bit, 0, 1, Dest, Src);
    break;
  case 0b00'01'00'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b00'01'00'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 0);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i16Bit, Dest, Dest, 1);
    break;
  case 0b00'01'00'11:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Dest, Src, 6);
    break;
  case 0b00'01'01'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'01'01'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i16Bit, Src, Dest, 1);
    break;
  case 0b00'10'00'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 2, Dest, Src);
    break;
  case 0b00'10'00'10:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Src, Src);
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Dest, 1);
    break;
  case 0b00'10'01'01:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'10'01'10:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'10'01'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'10'10'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'10'10'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i16Bit, Src, Dest, 1);
    break;
  case 0b00'10'11'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'10'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'11'00'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Dest, Src);
    break;
  case 0b00'11'01'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Src);
    break;
  case 0b00'11'10'11:
    Dest = _VZip2(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i16Bit, Src, Dest, 1);
    break;
  case 0b00'11'11'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i16Bit, Src, Dest, 1);
    break;
  case 0b01'00'00'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Src);
    break;
  case 0b01'00'00'10:
    Dest = _VRev64(OpSize::i64Bit, OpSize::i32Bit, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Dest, Src);
    break;
  case 0b01'00'01'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Src);
    break;
  case 0b01'00'01'10:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Dest, Src);
    break;
  case 0b01'00'01'11:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Dest, Src);
    break;
  case 0b01'00'10'00:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Dest, Src);
    break;
  case 0b01'00'10'01:
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Src, 2);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Src);
    break;
  case 0b01'00'10'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Src);
    break;
  case 0b01'00'11'00:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Dest, Src);
    break;
  case 0b01'00'11'01:
    Dest = _VRev64(OpSize::i64Bit, OpSize::i32Bit, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Dest, Src);
    break;
  case 0b01'00'11'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Src);
    break;
  case 0b01'01'00'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Dest, Src);
    break;
  case 0b01'01'01'00:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b01'01'01'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Dest, Src);
    break;
  case 0b01'01'01'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Dest, Src);
    break;
  case 0b01'01'10'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Dest, Src);
    break;
  case 0b01'01'11'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Dest, Src);
    break;
  case 0b01'01'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i32Bit, 0, 1, Dest, Src);
    break;
  case 0b01'10'00'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Dest, Src);
    break;
  case 0b01'10'01'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 2, Dest, Src);
    break;
  case 0b01'10'01'10:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Src, Src);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Dest);
    break;
  case 0b01'10'01'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Dest, Src);
    break;
  case 0b01'10'10'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Dest, Src);
    break;
  case 0b01'10'10'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Dest, Src);
    break;
  case 0b01'10'11'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Dest, Src);
    break;
  case 0b01'10'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Dest, Src);
    break;
  case 0b01'11'01'00:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Dest, Src);
    break;
  case 0b01'11'01'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Dest, Src);
    break;
  case 0b01'11'01'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Dest);
    break;
  case 0b01'11'10'01:
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Dest);
    break;
  case 0b01'11'11'10:
    Dest = _VRev64(OpSize::i64Bit, OpSize::i32Bit, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Dest);
    break;
  case 0b01'11'11'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 1, Dest, Src);
    break;
  case 0b10'00'00'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b10'00'01'00:
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b10'00'10'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Dest, Src);
    break;
  case 0b10'00'11'10:
    Dest = _VRev64(OpSize::i64Bit, OpSize::i32Bit, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 0, Dest, Dest);
    break;
  case 0b10'01'00'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Dest, 6);
    break;
  case 0b10'01'00'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Dest, 6);
    break;
  case 0b10'01'00'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Dest, 6);
    break;
  case 0b10'01'01'00:
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Src, 6);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i32Bit, 0, 0, Dest, Src);
    break;
  case 0b10'01'01'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b10'01'10'01:
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Src, 2);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Dest);
    break;
  case 0b10'01'10'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b10'01'11'10:
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Src, 6);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i32Bit, 0, 1, Dest, Src);
    break;
  case 0b10'10'00'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Dest, Src);
    break;
  case 0b10'10'01'01:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b10'10'01'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 1, Dest, Src);
    break;
  case 0b10'10'01'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b10'10'10'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 0, Dest, Src);
    break;
  case 0b10'10'10'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Dest, Src);
    break;
  case 0b10'10'10'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Dest, Src, 6);
    break;
  case 0b10'10'11'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b10'10'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Dest, Src);
    break;
  case 0b10'11'01'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b10'11'10'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Dest, Src);
    break;
  case 0b10'11'10'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1);
    Dest = _VExtr(OpSize::i64Bit, OpSize::i16Bit, Dest, Dest, 1);
    break;
  case 0b10'11'11'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 2, Dest, Src);
    break;
  case 0b11'00'00'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 0);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 3, Dest, Src);
    break;
  case 0b11'00'01'01:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Dest, Src);
    break;
  case 0b11'00'01'10:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Dest, Src);
    break;
  case 0b11'00'01'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Dest, Src);
    break;
  case 0b11'00'10'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Dest, Src);
    break;
  case 0b11'00'11'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Src, Src);
    Dest = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Dest);
    break;
  case 0b11'00'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Dest, Src);
    break;
  case 0b11'00'11'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 0, Dest, Src);
    break;
  case 0b11'01'00'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b11'01'01'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 3, Dest, Src);
    break;
  case 0b11'01'01'10:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b11'01'01'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b11'01'10'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b11'01'11'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b11'01'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b11'01'11'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 1, Dest, Src);
    break;
  case 0b11'10'00'01:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Dest, Src);
    break;
  case 0b11'10'00'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Dest, Src);
    break;
  case 0b11'10'00'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Dest, Src);
    break;
  case 0b11'10'10'01:
    Dest = _VExtr(OpSize::i64Bit, OpSize::i8Bit, Src, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i32Bit, 1, 1, Dest, Src);
    break;
  case 0b11'10'10'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 2);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 3, 3, Dest, Src);
    break;
  case 0b11'10'10'11:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 3, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Dest, Src);
    break;
  case 0b11'10'11'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Src, 1);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Dest, Src);
    break;
  case 0b11'10'11'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 2, Dest, Src);
    break;
  case 0b11'11'00'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Dest, Src);
    break;
  case 0b11'11'00'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 0, Dest, Src);
    break;
  case 0b11'11'01'10:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Dest, Src);
    break;
  case 0b11'11'01'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 1, Dest, Src);
    break;
  case 0b11'11'10'00:
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Src, Src);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 2, 3, Dest, Src);
    break;
  case 0b11'11'10'11:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 1, 2, Dest, Src);
    break;
  case 0b11'11'11'00:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 0, Dest, Src);
    break;
  case 0b11'11'11'01:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 1, Dest, Src);
    break;
  case 0b11'11'11'10:
    Dest = _VDupElement(OpSize::i64Bit, OpSize::i16Bit, Src, 3);
    Dest = _VInsElement(OpSize::i64Bit, OpSize::i16Bit, 0, 2, Dest, Src);
    break;
  default:
    auto LookupIndexes = LoadAndCacheIndexedNamedVectorConstant(Size, TBLIndex, Shuffle * 16);
    Dest = _VTBL1(Size, Src, LookupIndexes);
    break;
  }
  StoreResultFPR(Op, Dest);
}

void OpDispatchBuilder::PSHUFWOp(OpcodeArgs, bool Low) {
  uint16_t Shuffle = Op->Src[1].Literal();
  const auto Size = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const auto IndexedVectorConstant = Low ? FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFLW :
                                           FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFHW;

  Ref Dest = PShufWLane(Size, IndexedVectorConstant, Low, Src, Shuffle);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Dest);
}

Ref OpDispatchBuilder::Single128Bit4ByteVectorShuffle(Ref Src, uint8_t Shuffle) {
  constexpr auto IdentityCopy = 0b11'10'01'00;

  // TODO: There can be more optimized copies here.
  switch (Shuffle) {
  case IdentityCopy: {
    // Special case identity copy.
    return Src;
  }
  case 0b00'00'00'00:
  case 0b01'01'01'01:
  case 0b10'10'10'10:
  case 0b11'11'11'11: {
    // Special case element duplicate and broadcast to low or high 64-bits.
    return _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, Shuffle & 0b11);
  }
  // Shuffles that change one element. The common ones are 0xE8, which compilers use to narrow
  // 64-bit elements to 32 bits, and 0xE5, which moves element 1 down to read it as a scalar.
  case 0b11'10'01'01:
  case 0b11'10'01'10:
  case 0b11'10'01'11: return _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, Shuffle & 0b11, Src, Src);
  case 0b11'10'00'00:
  case 0b11'10'10'00:
  case 0b11'10'11'00: return _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, (Shuffle >> 2) & 0b11, Src, Src);
  case 0b11'00'01'00:
  case 0b11'01'01'00:
  case 0b11'11'01'00: return _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 2, (Shuffle >> 4) & 0b11, Src, Src);
  case 0b00'10'01'00:
  case 0b01'10'01'00:
  case 0b10'10'01'00: return _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 3, (Shuffle >> 6) & 0b11, Src, Src);
  case 0b00'00'01'00:
  case 0b01'01'01'00: {
    // Low 64-bits preserved, high 64-bits broadcast from selected element.
    auto Dup = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, (Shuffle >> 4) & 0b11);
    return _VZip(OpSize::i128Bit, OpSize::i64Bit, Src, Dup);
  }
  case 0b00'00'01'01: {
    // Reverse bottom two elements and broadcast each to a 64-bit half.
    Ref Tmp = _VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 8);
  }
  case 0b00'00'10'10: {
    // 0 0 2 2, rotated by two elements.
    Ref Tmp = _VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 2);
  }
  case 0b00'00'11'10: {
    // First element duplicated and shifted in to the top.
    auto Dup = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, 0);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Dup, Src, 2);
  }
  case 0b00'00'11'11: {
    // Broadcast top element to low 64-bits and bottom element to high 64-bits.
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 12);
    return _VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b00'01'00'01: {
    ///< Weird reversed low elements and broadcast
    Ref Tmp = _VRev64(OpSize::i128Bit, OpSize::i32Bit, Src);
    return _VZip(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b00'01'01'00: {
    ///< Weird reverse low two elements in to high half
    Ref Tmp = _VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b00'01'10'11: {
    // Inverse elements
    Ref Tmp = _VRev64(OpSize::i128Bit, OpSize::i32Bit, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 2);
  }
  case 0b00'10'00'10: {
    ///< Weird reversed even elements and broadcast
    Ref Tmp = _VUnZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b00'10'10'00: {
    // 0 0 2 2 0 1 2 3 from element one on.
    Ref Tmp = _VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Src, Tmp, 1);
  }
  case 0b00'11'00'11: {
    ///< Weird Low plus high element reversed and broadcast
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    return _VZip2(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b00'11'10'01:
    ///< Vector rotate - One element
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
  case 0b00'11'11'00: {
    // Weird reversed low and high elements in upper half of the register
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = _VZip2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b01'00'00'00:
  case 0b01'00'01'01:
  case 0b01'00'10'10:
  case 0b01'00'11'11: {
    // Low 64-bits broadcast from selected element, high 64-bits from low 64-bits.
    auto Dup = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, Shuffle & 0b11);
    return _VZip(OpSize::i128Bit, OpSize::i64Bit, Dup, Src);
  }
  case 0b01'00'00'01: {
    ///< Weird duplicate bottom two elements, then rotate in the low half
    Ref Tmp = _VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b01'00'01'00:
    ///< Duplicate bottom 64-bits
    return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src, 0);
  case 0b01'00'11'10:
    ///< Vector rotate - Two elements
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 8);
  case 0b01'01'00'00: {
    // Zip with self.
    // Dest[0] = Src[0]
    // Dest[1] = Src[0]
    // Dest[2] = Src[1]
    // Dest[3] = Src[1]
    return _VZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  }
  case 0b01'01'10'10: {
    // 2 1 2 3, low elements duplicated.
    Ref Tmp = _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 2, Src, Src);
    return _VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b01'01'11'10:
  case 0b10'10'11'10:
  case 0b11'11'11'10: {
    // Low 64-bits from high 64-bits, high 64-bits broadcast from selected element.
    auto Dup = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, (Shuffle >> 4) & 0b11);
    return _VZip2(OpSize::i128Bit, OpSize::i64Bit, Src, Dup);
  }
  case 0b01'01'11'11: {
    // 1 1 3 3, rotated by two elements.
    Ref Tmp = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 2);
  }
  case 0b01'10'01'10: {
    // 2 1 2 3, low 64 bits duplicated.
    Ref Tmp = _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 2, Src, Src);
    return _VZip(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b01'10'10'01: {
    ///< Weird middle elements swizzle plus broadcast and reverse
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = _VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b01'11'01'11: {
    ///< Weird reversed odd elements and broadcast
    Ref Tmp = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b01'11'11'01: {
    // 1 1 3 3, rotated by one element.
    Ref Tmp = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 1);
  }
  case 0b10'00'00'10: {
    // 0 0 2 2, rotated by three elements.
    Ref Tmp = _VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp, 3);
  }
  case 0b10'00'10'00:
    ///< Even elements broadcast
    return _VUnZip(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b10'01'00'11:
    ///< Vector rotate - Three elements
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 12);

  case 0b10'01'01'10: {
    ///< Weird odd elements swizzle plus broadcast and reverse
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = _VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b10'01'10'01: {
    ///< Middle two elements broadcast
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    return _VZip(OpSize::i128Bit, OpSize::i64Bit, Tmp, Tmp);
  }
  case 0b10'10'00'00:
    // Duplicate the even elements.
    return _VTrn(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b10'10'01'01: {
    ///< Broadcast middle elements to each half of the register
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    return _VZip(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b10'10'11'11: {
    ///< Reverse top two elements and broadcast to each half of the register
    Ref Tmp = _VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 8);
  }
  case 0b10'11'00'01: {
    // Reverse each 64-bit lane.
    return _VRev64(OpSize::i128Bit, OpSize::i32Bit, Src);
  }
  case 0b10'11'10'11: {
    ///< Weird top two elements reverse and broadcast
    Ref Tmp = _VZip2(OpSize::i128Bit, OpSize::i64Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b10'11'11'10: {
    ///< Weird move top two elements to bottom and reverse in the top half
    Ref Tmp = _VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b11'00'00'11: {
    ///< Weird low plus high elements swizzle plus broadcast and reverse
    Ref Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 4);
    Tmp = _VZip2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 4);
  }
  case 0b11'00'11'00: {
    // 0 0 2 3, odd elements twice.
    Ref Tmp = _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, 0, Src, Src);
    return _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b11'01'01'11: {
    // 0 1 2 3 1 1 3 3 from element three on.
    Ref Tmp = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i32Bit, Tmp, Src, 3);
  }
  case 0b11'01'11'01:
    ///< Odd elements broadcast
    return _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b11'10'10'10:
  case 0b11'10'11'11: {
    // Low 64-bits broadcast from selected element, high 64-bits preserved.
    auto Dup = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src, Shuffle & 0b11);
    return _VZip2(OpSize::i128Bit, OpSize::i64Bit, Dup, Src);
  }
  case 0b11'10'10'11: {
    ///< Rotate top two elements in to bottom half of the register
    Ref Tmp = _VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 12);
  }
  case 0b11'10'11'10:
    ///< Duplicate Top 64-bits
    return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src, 1);
  case 0b11'11'00'00: {
    // 0 0 2 3, odd elements duplicated.
    Ref Tmp = _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, 0, Src, Src);
    return _VTrn2(OpSize::i128Bit, OpSize::i32Bit, Tmp, Tmp);
  }
  case 0b11'11'01'01:
    // Duplicate the odd elements.
    return _VTrn2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  case 0b11'11'10'10:
    ///< Broadcast top two elements to each half of the register
    return _VZip2(OpSize::i128Bit, OpSize::i32Bit, Src, Src);
  default: {
    // PSHUFD needs to scale index by 16.
    auto LookupIndexes =
      LoadAndCacheIndexedNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD, Shuffle * 16);
    return _VTBL1(OpSize::i128Bit, Src, LookupIndexes);
  }
  }
}

void OpDispatchBuilder::PSHUFDOp(OpcodeArgs) {
  uint16_t Shuffle = Op->Src[1].Literal();
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Single128Bit4ByteVectorShuffle(Src, Shuffle));
}

void OpDispatchBuilder::VPSHUFWOp(OpcodeArgs, IR::OpSize ElementSize, bool Low) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is256Bit = SrcSize == OpSize::i256Bit;
  const auto Shuffle = Op->Src[1].Literal();

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result {};

  if (ElementSize == OpSize::i16Bit) {
    // Note/TODO: Ideally we would handle both lanes at once instead of
    //            doing the 256-bit case as two separate 128-bit operations.
    const auto ShuffleConst =
      Low ? IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFLW : IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFHW;

    if (Is256Bit) {
      auto UpperLane = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src, 1);

      auto ResultHi = PShufWLane(OpSize::i128Bit, ShuffleConst, Low, UpperLane, Shuffle);
      auto ResultLo = PShufWLane(OpSize::i128Bit, ShuffleConst, Low, Src, Shuffle);

      Result = _VInsElement(SrcSize, OpSize::i128Bit, 1, 0, ResultLo, ResultHi);
    } else {
      Result = PShufWLane(SrcSize, ShuffleConst, Low, Src, Shuffle);
    }
  } else {
    if (Is256Bit) {
      auto UpperLane = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src, 1);

      auto ResultHi = Single128Bit4ByteVectorShuffle(UpperLane, Shuffle);
      auto ResultLo = Single128Bit4ByteVectorShuffle(Src, Shuffle);

      Result = _VInsElement(SrcSize, OpSize::i128Bit, 1, 0, ResultLo, ResultHi);
    } else {
      Result = Single128Bit4ByteVectorShuffle(Src, Shuffle);
    }
  }

  if (!Is256Bit && Shuffle == 0b11'10'01'00) {
    // Necessary in the event of an identity shuffle, since the register
    // remains untouched in this case, and we need to truncate.
    Result = _VMov(OpSize::i128Bit, Result);
  }

  StoreResultFPR(Op, Result);
}

namespace {
  // SHUFPS immediates that take exactly two permutes, found with a search over all pairs of them. This beats TBL2, which needs a table
  // from memory and its sources in consecutive registers: up to five instructions.
  enum class Permute : uint8_t { Zip, Zip2, UnZip, UnZip2, Trn, Trn2, ZipWide, Zip2Wide, Ext4, Ext8, Ext12, Rev64, Dup0, Dup1, Dup2, Dup3 };
  enum class Src : uint8_t { LHS, RHS, Tmp };
  struct TwoStepShuffle {
    uint8_t Shuffle;
    // Tmp = First(FirstLow, FirstHigh)
    Permute First;
    Src FirstLow, FirstHigh;
    // Result = Second(SecondLow, SecondHigh)
    Permute Second;
    Src SecondLow, SecondHigh;
  };
  // Sorted by the immediate.
  constexpr TwoStepShuffle TwoStepShuffles[] = {
    {0x00, Permute::Zip, Src::LHS, Src::RHS, Permute::Zip, Src::Tmp, Src::Tmp},
    {0x08, Permute::UnZip, Src::RHS, Src::RHS, Permute::UnZip, Src::LHS, Src::Tmp},
    {0x0a, Permute::Ext4, Src::LHS, Src::RHS, Permute::Trn2, Src::Tmp, Src::Tmp},
    {0x0d, Permute::Dup0, Src::RHS, Src::RHS, Permute::UnZip2, Src::LHS, Src::Tmp},
    {0x0f, Permute::Ext4, Src::LHS, Src::RHS, Permute::Zip2, Src::Tmp, Src::Tmp},
    {0x11, Permute::ZipWide, Src::LHS, Src::RHS, Permute::Rev64, Src::Tmp, Src::Tmp},
    {0x1b, Permute::Ext8, Src::LHS, Src::RHS, Permute::Rev64, Src::Tmp, Src::Tmp},
    {0x22, Permute::UnZip, Src::LHS, Src::RHS, Permute::Rev64, Src::Tmp, Src::Tmp},
    {0x28, Permute::Ext8, Src::RHS, Src::RHS, Permute::UnZip, Src::LHS, Src::Tmp},
    {0x2d, Permute::Ext4, Src::RHS, Src::RHS, Permute::UnZip2, Src::LHS, Src::Tmp},
    {0x48, Permute::UnZip, Src::LHS, Src::LHS, Permute::ZipWide, Src::Tmp, Src::RHS},
    {0x4d, Permute::UnZip2, Src::LHS, Src::LHS, Permute::ZipWide, Src::Tmp, Src::RHS},
    {0x55, Permute::Zip, Src::LHS, Src::RHS, Permute::Zip2, Src::Tmp, Src::Tmp},
    {0x58, Permute::UnZip2, Src::RHS, Src::RHS, Permute::UnZip, Src::LHS, Src::Tmp},
    {0x5d, Permute::ZipWide, Src::RHS, Src::RHS, Permute::UnZip2, Src::LHS, Src::Tmp},
    {0x5f, Permute::Ext8, Src::LHS, Src::RHS, Permute::Trn2, Src::Tmp, Src::Tmp},
    {0x77, Permute::UnZip2, Src::LHS, Src::RHS, Permute::Rev64, Src::Tmp, Src::Tmp},
    {0x78, Permute::Ext12, Src::RHS, Src::RHS, Permute::UnZip, Src::LHS, Src::Tmp},
    {0x7d, Permute::Ext8, Src::RHS, Src::RHS, Permute::UnZip2, Src::LHS, Src::Tmp},
    {0x80, Permute::UnZip, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x82, Permute::Ext8, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x84, Permute::Zip, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x85, Permute::UnZip2, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x87, Permute::Ext12, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x8a, Permute::Zip2Wide, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x8d, Permute::Rev64, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x8e, Permute::Zip2, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0x8f, Permute::Dup3, Src::LHS, Src::LHS, Permute::UnZip, Src::Tmp, Src::RHS},
    {0xa8, Permute::Zip2Wide, Src::RHS, Src::RHS, Permute::UnZip, Src::LHS, Src::Tmp},
    {0xaa, Permute::Zip2, Src::LHS, Src::RHS, Permute::Zip, Src::Tmp, Src::Tmp},
    {0xad, Permute::UnZip, Src::RHS, Src::RHS, Permute::UnZip2, Src::LHS, Src::Tmp},
    {0xbb, Permute::Zip2Wide, Src::LHS, Src::RHS, Permute::Rev64, Src::Tmp, Src::Tmp},
    {0xd0, Permute::Dup0, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xd2, Permute::Ext4, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xd4, Permute::Zip, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xd5, Permute::ZipWide, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xd7, Permute::Ext8, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xd8, Permute::Rev64, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xda, Permute::UnZip, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xde, Permute::Zip2, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xdf, Permute::UnZip2, Src::LHS, Src::LHS, Permute::UnZip2, Src::Tmp, Src::RHS},
    {0xe8, Permute::UnZip, Src::LHS, Src::LHS, Permute::Zip2Wide, Src::Tmp, Src::RHS},
    {0xed, Permute::UnZip2, Src::LHS, Src::LHS, Permute::Zip2Wide, Src::Tmp, Src::RHS},
    {0xf8, Permute::Dup3, Src::RHS, Src::RHS, Permute::UnZip, Src::LHS, Src::Tmp},
    {0xfd, Permute::UnZip2, Src::RHS, Src::RHS, Permute::UnZip2, Src::LHS, Src::Tmp},
    {0xff, Permute::Zip2, Src::LHS, Src::RHS, Permute::Zip2, Src::Tmp, Src::Tmp},
  };
  static_assert(std::ranges::is_sorted(TwoStepShuffles, {}, &TwoStepShuffle::Shuffle));
} // namespace

Ref OpDispatchBuilder::SHUFOpImpl(IR::OpSize DstSize, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint8_t Shuffle) {
  // Since 256-bit variants and up don't lane cross, we can construct
  // everything in terms of the 128-variant, as each lane is essentially
  // its own 128-bit segment.
  const bool Is256Bit = DstSize == OpSize::i256Bit;

  const auto SingleLane = [&](Ref LHS, Ref RHS, uint32_t LaneShuffle) -> Ref {
    if (LHS == RHS) {
      if (ElementSize == OpSize::i32Bit) {
        return Single128Bit4ByteVectorShuffle(LHS, LaneShuffle);
      }
      switch (LaneShuffle & 0b11) {
      case 0b00:
      case 0b11: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, LHS, LaneShuffle & 1);
      case 0b01: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, LHS, LHS, 8);
      case 0b10: return LHS;
      default: FEX_UNREACHABLE;
      }
    }
    if (ElementSize == OpSize::i32Bit) {
      // We can shuffle optimally in a lot of cases.
      // TODO: We can optimize more of these cases.
      switch (LaneShuffle) {
      case 0b01'00'01'00:
        // Combining of low 64-bits.
        // Dest[63:0]   = Src1[63:0]
        // Dest[127:64] = Src2[63:0]
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, LHS, RHS);
      case 0b11'10'11'10:
        // Combining of high 64-bits.
        // Dest[63:0]   = Src1[127:64]
        // Dest[127:64] = Src2[127:64]
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, LHS, RHS);
      case 0b11'10'01'00:
        // Mixing Low and high elements
        // Dest[63:0]   = Src1[63:0]
        // Dest[127:64] = Src2[127:64]
        return _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, LHS, RHS);
      case 0b01'00'11'10:
        // Mixing Low and high elements, inverse of above
        // Dest[63:0]   = Src1[127:64]
        // Dest[127:64] = Src2[63:0]
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, LHS, 8);
      case 0b10'00'10'00:
        // Mixing even elements.
        // Dest[31:0]   = Src1[31:0]
        // Dest[63:32]  = Src1[95:64]
        // Dest[95:64]  = Src2[31:0]
        // Dest[127:96] = Src2[95:64]
        return _VUnZip(OpSize::i128Bit, ElementSize, LHS, RHS);
      case 0b11'01'11'01:
        // Mixing odd elements.
        // Dest[31:0]   = Src1[63:32]
        // Dest[63:32]  = Src1[127:96]
        // Dest[95:64]  = Src2[63:32]
        // Dest[127:96] = Src2[127:96]
        return _VUnZip2(OpSize::i128Bit, ElementSize, LHS, RHS);
      case 0b11'10'00'00:
      case 0b11'10'01'01:
      case 0b11'10'10'10:
      case 0b11'10'11'11: {
        // Bottom elements duplicated, Top 64-bits inserted
        auto DupLHS = _VDupElement(OpSize::i128Bit, ElementSize, LHS, LaneShuffle & 0b11);
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, DupLHS, RHS);
      }
      case 0b01'00'00'00:
      case 0b01'00'01'01:
      case 0b01'00'10'10:
      case 0b01'00'11'11: {
        // Bottom elements duplicated, Bottom 64-bits inserted
        auto DupLHS = _VDupElement(OpSize::i128Bit, ElementSize, LHS, LaneShuffle & 0b11);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, DupLHS, RHS);
      }
      case 0b00'00'01'00:
      case 0b01'01'01'00:
      case 0b10'10'01'00:
      case 0b11'11'01'00: {
        // Top elements duplicated, Bottom 64-bits inserted
        auto DupRHS = _VDupElement(OpSize::i128Bit, ElementSize, RHS, (LaneShuffle >> 4) & 0b11);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, LHS, DupRHS);
      }
      case 0b00'00'11'10:
      case 0b01'01'11'10:
      case 0b10'10'11'10:
      case 0b11'11'11'10: {
        // Top elements duplicated, Top 64-bits inserted
        auto DupRHS = _VDupElement(OpSize::i128Bit, ElementSize, RHS, (LaneShuffle >> 4) & 0b11);
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, LHS, DupRHS);
      }
      case 0b01'00'01'11: {
        // TODO: This doesn't generate optimal code.
        // RA doesn't understand that Src1 is dead after VInsElement due to SRA class differences.
        // With RA fixes this would be 2 instructions.
        // Odd elements inverted, Low 64-bits inserted
        auto InsLHS = _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 3, LHS, LHS);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, InsLHS, RHS);
      }
      case 0b11'10'01'11: {
        // TODO: This doesn't generate optimal code.
        // RA doesn't understand that Src1 is dead after VInsElement due to SRA class differences.
        // With RA fixes this would be 2 instructions.
        // Odd elements inverted, Top 64-bits inserted
        auto InsLHS = _VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 3, LHS, LHS);
        return _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, InsLHS, RHS);
      }
      case 0b01'00'00'01: {
        // Lower 32-bit elements inverted, low 64-bits inserted
        auto RevLHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, LHS);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, RevLHS, RHS);
      }
      case 0b11'10'00'01: {
        // TODO: This doesn't generate optimal code.
        // RA doesn't understand that Src1 is dead after VInsElement due to SRA class differences.
        // With RA fixes this would be 2 instructions.
        // Lower 32-bit elements inverted, Top 64-bits inserted
        auto RevLHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, LHS);
        return _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, RevLHS, RHS);
      }
      case 0b01'00'10'11: {
        // Upper 32-bit elements of LHS inverted, low 64-bits of RHS inserted: [a3, a2, b0, b1]
        auto RevLHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, LHS);
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, RevLHS, 8);
      }
      case 0b11'10'10'11: {
        // Upper 32-bit elements of LHS inverted, high 64-bits of RHS inserted: [a3, a2, b2, b3]
        auto RevLHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, LHS);
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, RevLHS, RHS);
      }
      case 0b00'01'01'00: {
        // Low 64-bits of LHS, lower 32-bit elements of RHS inverted: [a0, a1, b1, b0]
        auto RevRHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, RHS);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, LHS, RevRHS);
      }
      case 0b00'01'11'10: {
        // High 64-bits of LHS, lower 32-bit elements of RHS inverted: [a2, a3, b1, b0]
        auto RevRHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, RHS);
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, RevRHS, LHS, 8);
      }
      case 0b10'11'01'00: {
        // Low 64-bits of LHS, upper 32-bit elements of RHS inverted: [a0, a1, b3, b2]
        auto RevRHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, RHS);
        return _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, LHS, RevRHS);
      }
      case 0b10'11'11'10: {
        // High 64-bits of LHS, upper 32-bit elements of RHS inverted: [a2, a3, b3, b2]
        auto RevRHS = _VRev64(OpSize::i128Bit, OpSize::i32Bit, RHS);
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, LHS, RevRHS);
      }
      case 0b01'00'10'01: {
        // Middle 64-bits of LHS, low 64-bits of RHS: [a1, a2, b0, b1]
        auto ExtLHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, LHS, LHS, 4);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, ExtLHS, RHS);
      }
      case 0b11'10'10'01: {
        // Middle 64-bits of LHS, high 64-bits of RHS: [a1, a2, b2, b3]
        auto ExtLHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, LHS, LHS, 12);
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, ExtLHS, RHS);
      }
      case 0b01'00'00'11: {
        // Wrapped outer elements of LHS, low 64-bits of RHS: [a3, a0, b0, b1]
        auto ExtLHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, LHS, LHS, 4);
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, ExtLHS, 8);
      }
      case 0b11'10'00'11: {
        // Wrapped outer elements of LHS, high 64-bits of RHS: [a3, a0, b2, b3]
        auto ExtLHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, LHS, LHS, 4);
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, ExtLHS, RHS);
      }
      case 0b10'01'01'00: {
        // Low 64-bits of LHS, middle 64-bits of RHS: [a0, a1, b1, b2]
        auto ExtRHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, RHS, 4);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, LHS, ExtRHS);
      }
      case 0b10'01'11'10: {
        // High 64-bits of LHS, middle 64-bits of RHS: [a2, a3, b1, b2]
        auto ExtRHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, RHS, 4);
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, ExtRHS, LHS, 8);
      }
      case 0b00'11'01'00: {
        // Low 64-bits of LHS, wrapped outer elements of RHS: [a0, a1, b3, b0]
        auto ExtRHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, RHS, 12);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, LHS, ExtRHS);
      }
      case 0b00'11'11'10: {
        // High 64-bits of LHS, wrapped outer elements of RHS: [a2, a3, b3, b0]
        auto ExtRHS = _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, RHS, 4);
        return _VZip2(OpSize::i128Bit, OpSize::i64Bit, LHS, ExtRHS);
      }
      case 0b00'00'01'01:
      case 0b01'01'00'00:
      case 0b01'01'10'10:
      case 0b10'10'00'00:
      case 0b10'10'01'01:
      case 0b10'10'11'11:
      case 0b11'11'00'00:
      case 0b11'11'01'01:
      case 0b11'11'10'10: {
        // Duplicate element in upper and lower across each 64-bit segment.
        auto DupSrc1 = _VDupElement(OpSize::i128Bit, ElementSize, LHS, LaneShuffle & 0b11);
        auto DupSrc2 = _VDupElement(OpSize::i128Bit, ElementSize, RHS, (LaneShuffle >> 4) & 0b11);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, DupSrc1, DupSrc2);
      }
      default:
        const auto TwoStep = std::ranges::lower_bound(TwoStepShuffles, LaneShuffle, {}, &TwoStepShuffle::Shuffle);
        if (TwoStep != std::end(TwoStepShuffles) && TwoStep->Shuffle == LaneShuffle) {
          Ref Values[] = {LHS, RHS, nullptr};
          auto Step = [&](Permute Op, Src LowSrc, Src HighSrc) -> Ref {
            constexpr auto Size = OpSize::i128Bit;
            Ref Low = Values[FEXCore::ToUnderlying(LowSrc)];
            Ref High = Values[FEXCore::ToUnderlying(HighSrc)];
            switch (Op) {
            case Permute::Zip: return _VZip(Size, OpSize::i32Bit, Low, High);
            case Permute::Zip2: return _VZip2(Size, OpSize::i32Bit, Low, High);
            case Permute::UnZip: return _VUnZip(Size, OpSize::i32Bit, Low, High);
            case Permute::UnZip2: return _VUnZip2(Size, OpSize::i32Bit, Low, High);
            case Permute::Trn: return _VTrn(Size, OpSize::i32Bit, Low, High);
            case Permute::Trn2: return _VTrn2(Size, OpSize::i32Bit, Low, High);
            case Permute::ZipWide: return _VZip(Size, OpSize::i64Bit, Low, High);
            case Permute::Zip2Wide: return _VZip2(Size, OpSize::i64Bit, Low, High);
            case Permute::Ext4: return _VExtr(Size, OpSize::i8Bit, High, Low, 4);
            case Permute::Ext8: return _VExtr(Size, OpSize::i8Bit, High, Low, 8);
            case Permute::Ext12: return _VExtr(Size, OpSize::i8Bit, High, Low, 12);
            case Permute::Rev64: return _VRev64(Size, OpSize::i32Bit, Low);
            case Permute::Dup0:
            case Permute::Dup1:
            case Permute::Dup2:
            case Permute::Dup3:
              return _VDupElement(Size, OpSize::i32Bit, Low, FEXCore::ToUnderlying(Op) - FEXCore::ToUnderlying(Permute::Dup0));
            }
            FEX_UNREACHABLE;
          };
          Values[2] = Step(TwoStep->First, TwoStep->FirstLow, TwoStep->FirstHigh);
          return Step(TwoStep->Second, TwoStep->SecondLow, TwoStep->SecondHigh);
        }

        // Use a TBL2 operation to handle this implementation.
        auto LookupIndexes = LoadAndCacheIndexedNamedVectorConstant(
          OpSize::i128Bit, FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_SHUFPS, LaneShuffle * 16);
        return _VTBL2(OpSize::i128Bit, LHS, RHS, LookupIndexes);
      }
    } else {
      switch (LaneShuffle & 0b11) {
      case 0b00:
        // Low 64-bits of each source interleaved.
        return _VZip(OpSize::i128Bit, ElementSize, LHS, RHS);
      case 0b01:
        // Upper 64-bits of Src1 in lower bits
        // Lower 64-bits of Src2 in upper bits.
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, RHS, LHS, 8);
      case 0b10:
        // Lower 32-bits of Src1 in lower bits.
        // Upper 64-bits of Src2 in upper bits.
        return _VInsElement(OpSize::i128Bit, ElementSize, 1, 1, LHS, RHS);
      case 0b11:
        // Upper 64-bits of each source interleaved.
        return _VZip2(OpSize::i128Bit, ElementSize, LHS, RHS);
      default: FEX_UNREACHABLE;
      }
    }
  };

  if (Is256Bit) {
    if (ElementSize == OpSize::i64Bit) {
      if (Shuffle == 0) {
        return _VTrn(DstSize, ElementSize, Src1, Src2);
      }
      if (Shuffle == 0b1111) {
        return _VTrn2(DstSize, ElementSize, Src1, Src2);
      }
    }

    const auto SameSources = Src1 == Src2;
    auto UpperLaneLHS = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src1, 1);
    auto UpperLaneRHS = SameSources ? UpperLaneLHS : _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src2, 1);

    // VSHUFPS uses the full immediate for each lane, where as VSHUFPD
    // uses pairs for each operation.
    const auto LowerShuffle = ElementSize == OpSize::i32Bit ? Shuffle : Shuffle & 0b11;
    const auto UpperShuffle = ElementSize == OpSize::i32Bit ? Shuffle : (Shuffle >> 2) & 0b11;

    auto Lower = SingleLane(Src1, Src2, LowerShuffle);
    auto Upper = SingleLane(UpperLaneLHS, UpperLaneRHS, UpperShuffle);

    return _VInsElement(OpSize::i256Bit, OpSize::i128Bit, 1, 0, Lower, Upper);
  } else {
    return SingleLane(Src1, Src2, Shuffle);
  }
}

void OpDispatchBuilder::SHUFOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Src1Node = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2Node = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  uint8_t Shuffle = Op->Src[1].Literal();

  Ref Result = SHUFOpImpl(OpSizeFromDst(Op), ElementSize, Src1Node, Src2Node, Shuffle);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VSHUFOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);
  Ref Src1Node = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2Node = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  uint8_t Shuffle = Op->Src[2].Literal();

  Ref Result = SHUFOpImpl(DstSize, ElementSize, Src1Node, Src2Node, Shuffle);
  if (DstSize == OpSize::i128Bit && Result == Src1Node) {
    // Identity shuffle left the register untouched; explicitly zero upper AVX bits.
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VANDNOp(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);

  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    StoreResultFPR(Op, LoadZeroVector(SrcSize));
    return;
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  // VAndn(Src2, Src1) = Src2 & ~Src1.
  if (IsVectorKnownZero(Src2) || (SrcSize == OpSize::i128Bit && IsVectorKnownAllOnes(Src1))) {
    StoreResultFPR(Op, LoadZeroVector(SrcSize));
    return;
  }
  if (IsVectorKnownZero(Src1)) {
    StoreResultFPR(Op, SrcSize == OpSize::i128Bit ? _VMov(OpSize::i128Bit, Src2) : Src2);
    return;
  }
  if (SrcSize == OpSize::i128Bit && IsVectorKnownAllOnes(Src2)) {
    StoreResultFPR(Op, _VNot(SrcSize, Src1));
    return;
  }

  Ref Dest = _VAndn(SrcSize, Src2, Src1);

  StoreResultFPR(Op, Dest);
}

void OpDispatchBuilder::VHADDPOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is256Bit = SrcSize == OpSize::i256Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  if (Is256Bit) {
    Ref Even = _VUnZip(SrcSize, ElementSize, Src1, Src2);
    Ref Odd = _VUnZip2(SrcSize, ElementSize, Src1, Src2);
    Ref Res = IROp == IROps::OP_VFADDP ? _VFAdd(SrcSize, ElementSize, Even, Odd) : _VAdd(SrcSize, ElementSize, Even, Odd);
    Ref High = Src1 == Src2 ? Res : _VDupElement(SrcSize, OpSize::i128Bit, Res, 1);
    StoreResultFPR(Op, _VZip(SrcSize, OpSize::i64Bit, Res, High));
    return;
  }

  DeriveOp(Res, IROp, _VFAddP(SrcSize, ElementSize, Src1, Src2));
  StoreResultFPR(Op, Res);
}

void OpDispatchBuilder::VBROADCASTOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);
  Ref Result {};

  if (Op->Src[0].IsGPR()) {
    Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Result = _VDupElement(DstSize, ElementSize, Src, 0);
  } else {
    Result = EmitBroadcastFromMem(Op, Op->Src[0], DstSize, ElementSize);
  }

  // No need to zero-extend result, since implementations
  // use zero extending AdvSIMD or zeroing SVE loads internally.

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PINSROpImpl(OpcodeArgs, IR::OpSize ElementSize, const X86Tables::DecodedOperand& Src1Op,
                                   const X86Tables::DecodedOperand& Src2Op, const X86Tables::DecodedOperand& Imm) {
  const auto Size = OpSizeFromDst(Op);
  const auto NumElements = IR::NumElements(Size, ElementSize);
  const uint64_t Index = Imm.Literal() & (NumElements - 1);
  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, Size, Op->Flags);

  if (Size == OpSize::i128Bit && Index == 0 && IsVectorKnownZero(Src1)) {
    if (Src2Op.IsGPR()) {
      if (ElementSize >= OpSize::i32Bit) {
        // Single fmov s/d, w/x zero-extends [VL-1:ElementSize] without materializing a zero vector.
        auto Src2 = LoadSourceGPR_WithOpSize(Op, Src2Op, GetGPROpSize(), Op->Flags);
        return _VCastFromGPR(Size, ElementSize, Src2);
      }
    } else {
      // Scalar FPR memory load (ldr b/h/s/d) zero-extends [VL-1:ElementSize] and folds addressing.
      return LoadSourceFPR_WithOpSize(Op, Src2Op, ElementSize, Op->Flags);
    }
  }

  if (Src2Op.IsGPR()) {
    // If the source is a GPR then convert directly from the GPR.
    auto Src2 = LoadSourceGPR_WithOpSize(Op, Src2Op, GetGPROpSize(), Op->Flags);
    return _VInsGPR(Size, ElementSize, Index, Src1, Src2);
  }

  if (Size == OpSize::i128Bit && ElementSize == OpSize::i64Bit && Op->Dest.IsGPR() && Src1Op.IsGPR() &&
      Op->Dest.Data.GPR.GPR != Src1Op.Data.GPR.GPR) {
    // 3-op 64-bit lane insert from memory: fold addressing into scalar FPR load.
    Ref Loaded = LoadSourceFPR_WithOpSize(Op, Src2Op, OpSize::i64Bit, Op->Flags);
    if (Index == 1) {
      return _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1, Loaded);
    }
    return _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, Loaded, Src1);
  }

  if (!IsZeroOffsetBaseOnlyMem(Op, Src2Op)) {
    Ref Loaded = LoadSourceFPR_WithOpSize(Op, Src2Op, ElementSize, Op->Flags);
    if (Size == OpSize::i128Bit && ElementSize == OpSize::i64Bit && Index == 1) {
      return _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1, Loaded);
    }
    return _VInsElement(Size, ElementSize, Index, 0, Src1, Loaded);
  }

  // If loading from memory then we only load the element size
  Ref Src2 = MakeSegmentAddress(Op, Src2Op);
  return _VLoadVectorElement(Size, ElementSize, Src1, Index, Src2);
}

void OpDispatchBuilder::PINSROp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Result = PINSROpImpl(Op, ElementSize, Op->Dest, Op->Src[0], Op->Src[1]);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPINSRBWOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Result = PINSROpImpl(Op, ElementSize, Op->Src[0], Op->Src[1], Op->Src[2]);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VPINSRDQOp(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Result = PINSROpImpl(Op, SrcSize, Op->Src[0], Op->Src[1], Op->Src[2]);
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::InsertPSOpImpl(OpcodeArgs, const X86Tables::DecodedOperand& Src1, const X86Tables::DecodedOperand& Src2,
                                      const X86Tables::DecodedOperand& Imm) {
  const uint8_t ImmValue = Imm.Literal();
  uint8_t CountS = (ImmValue >> 6);
  const uint8_t CountD = (ImmValue >> 4) & 0b11;
  const uint8_t ZMask = ImmValue & 0xF;

  const auto DstSize = OpSizeFromDst(Op);

  if (ZMask == 0xF) {
    return LoadZeroVector(DstSize);
  }

  const uint8_t KeepMask = (~ZMask) & 0xF;
  const bool SelfSameLane = Src1.IsGPR() && Src2.IsGPR() && Src1.Data.GPR.GPR == Src2.Data.GPR.GPR && CountD == CountS;
  const bool DoInsert = (ZMask & (1 << CountD)) == 0 && !SelfSameLane;

  auto LoadSrc2 = [&]() -> Ref {
    if (Src2.IsGPR()) {
      return LoadSourceFPR(Op, Src2, Op->Flags);
    }
    // If loading from memory then CountS is forced to zero.
    CountS = 0;
    return LoadSourceFPR_WithOpSize(Op, Src2, OpSize::i32Bit, Op->Flags);
  };

  // Single surviving lane: avoid loading Src1 when CountD is that lane, and avoid per-lane zeroing.
  if (std::has_single_bit(KeepMask)) {
    const uint8_t Survive = std::countr_zero(KeepMask);
    if (Survive == CountD && !SelfSameLane) {
      Ref Src = LoadSrc2();
      if (CountD == 0) {
        if (!Src2.IsGPR()) {
          // 32-bit memory load already zero-extends upper bits to 128-bit (and VL on SVE).
          return Src;
        }
        return _VDupElement(OpSize::i32Bit, OpSize::i32Bit, Src, CountS);
      }
      return _VInsElement(DstSize, OpSize::i32Bit, CountD, CountS, LoadZeroVector(DstSize), Src);
    }
    Ref Src1Node = LoadSourceFPR_WithOpSize(Op, Src1, DstSize, Op->Flags);
    if (Survive == 0) {
      return _VMov(OpSize::i32Bit, Src1Node);
    }
    return _VInsElement(DstSize, OpSize::i32Bit, Survive, Survive, LoadZeroVector(DstSize), Src1Node);
  }

  Ref Dest = LoadSourceFPR_WithOpSize(Op, Src1, DstSize, Op->Flags);

  // If Dest is already known zero, every non-inserted lane is already zero so ZMask is redundant.
  if (IsVectorKnownZero(Dest)) {
    if (!DoInsert) {
      return LoadZeroVector(DstSize);
    }
    Ref Src = LoadSrc2();
    if (CountD == 0) {
      if (!Src2.IsGPR()) {
        return Src;
      }
      return _VDupElement(OpSize::i32Bit, OpSize::i32Bit, Src, CountS);
    }
    return _VInsElement(DstSize, OpSize::i32Bit, CountD, CountS, Dest, Src);
  }

  // Upper 64 bits zeroed: handle via 64-bit AdvSIMD ops (unconditionally zero-extends [127:64]).
  if (ZMask == 0b1100) {
    if (!DoInsert) {
      return _VMov(OpSize::i64Bit, Dest);
    }
    Ref Src = LoadSrc2();
    if (CountD == 1 && CountS == 0) {
      return _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Src);
    }
    if (CountD == 0 && CountS == 1) {
      return _VZip2(OpSize::i64Bit, OpSize::i32Bit, Src, Dest);
    }
    Dest = _VMov(OpSize::i64Bit, Dest);
    return _VInsElement(DstSize, OpSize::i32Bit, CountD, CountS, Dest, Src);
  }

  // Insert into lane 2 and zero lane 3 (`[a0, a1, b[CountS], 0]`): scalar 32-bit extract/load
  // already zero-extends bits [63:32], so one non-destructive zip1.2d combines [a0, a1] with [b, 0].
  if (ZMask == 0b1000 && CountD == 2) {
    Ref Src = LoadSrc2();
    Ref ZeroExt = !Src2.IsGPR() ? Src :
                  CountS == 0   ? _VMov(OpSize::i32Bit, Src) :
                                  _VDupElement(OpSize::i32Bit, OpSize::i32Bit, Src, CountS);
    return _VZip(DstSize, OpSize::i64Bit, Dest, ZeroExt);
  }

  // Insert into lane 0 and zero lane 1 (`[b[CountS], 0, a2, a3]`): insert Dest's upper 64 bits
  // into the fresh zero-extended scalar temporary (zero register copies even out-of-place).
  if (ZMask == 0b0010 && CountD == 0) {
    Ref Src = LoadSrc2();
    Ref ZeroExt = !Src2.IsGPR() ? Src :
                  CountS == 0   ? _VMov(OpSize::i32Bit, Src) :
                                  _VDupElement(OpSize::i32Bit, OpSize::i32Bit, Src, CountS);
    return _VInsElement(DstSize, OpSize::i64Bit, 1, 1, ZeroExt, Dest);
  }

  // Alternating zeroed lanes (`0b1010` keeps even lanes 0 & 2; `0b0101` keeps odd lanes 1 & 3):
  // non-destructive trn1/trn2 with Zero avoids out-of-place copies and double `ins wzr`.
  if (ZMask == 0b1010 || ZMask == 0b0101) {
    Ref Src = DoInsert ? LoadSrc2() : nullptr;
    Ref Zero = LoadZeroVector(DstSize);
    Ref Masked = ZMask == 0b1010 ? _VTrn(DstSize, OpSize::i32Bit, Dest, Zero) : _VTrn2(DstSize, OpSize::i32Bit, Zero, Dest);
    return DoInsert ? _VInsElement(DstSize, OpSize::i32Bit, CountD, CountS, Masked, Src) : Masked;
  }

  if (ZMask == 0 && !Src2.IsGPR() && IsZeroOffsetBaseOnlyMem(Op, Src2)) {
    Ref Addr = MakeSegmentAddress(Op, Src2);
    return _VLoadVectorElement(DstSize, OpSize::i32Bit, Dest, CountD, Addr);
  }

  if (DoInsert) {
    Ref Src = LoadSrc2();
    Dest = _VInsElement(DstSize, OpSize::i32Bit, CountD, CountS, Dest, Src);
  }

  if (ZMask == 0b0011) {
    return _VInsGPR(DstSize, OpSize::i64Bit, 0, Dest, _InlineConstant(0));
  }

  if (ZMask) {
    auto Zero = _InlineConstant(0);
    for (size_t i = 0; i < 4; ++i) {
      if ((ZMask & (1 << i)) != 0) {
        Dest = _VInsGPR(DstSize, OpSize::i32Bit, i, Dest, Zero);
      }
    }
  }

  return Dest;
}

void OpDispatchBuilder::InsertPSOp(OpcodeArgs) {
  const uint8_t ImmValue = Op->Src[1].Literal();
  const uint8_t CountS = ImmValue >> 6;
  const uint8_t CountD = (ImmValue >> 4) & 0b11;
  const uint8_t ZMask = ImmValue & 0xF;
  if (ZMask == 0 && CountD == CountS && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    return;
  }
  Ref Result = InsertPSOpImpl(Op, Op->Dest, Op->Src[0], Op->Src[1]);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VINSERTPSOp(OpcodeArgs) {
  const uint8_t ImmValue = Op->Src[2].Literal();
  const uint8_t CountS = ImmValue >> 6;
  const uint8_t CountD = (ImmValue >> 4) & 0b11;
  const uint8_t ZMask = ImmValue & 0xF;
  if (ZMask == 0 && CountD == CountS && Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    Ref Src1 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i128Bit, Op->Flags);
    StoreResultFPR(Op, _VMov(OpSize::i128Bit, Src1));
    return;
  }
  Ref Result = InsertPSOpImpl(Op, Op->Src[0], Op->Src[1], Op->Src[2]);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PExtrOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  uint64_t Index = Op->Src[1].Literal();

  // Fixup of 32-bit element size.
  // When the element size is 32-bit then it can be overriden as 64-bit because the encoding of PEXTRD/PEXTRQ
  // is the same except that REX.W or VEX.W is set to 1. Incredibly frustrating.
  // Use the destination size as the element size in this case.
  auto OverridenElementSize = ElementSize;
  if (ElementSize == OpSize::i32Bit) {
    OverridenElementSize = DstSize;
  }

  // AVX version only operates on 128-bit.
  const uint8_t NumElements = IR::NumElements(std::min(OpSizeFromSrc(Op), OpSize::i128Bit), OverridenElementSize);
  Index &= NumElements - 1;

  if (Op->Dest.IsGPR()) {
    const auto GPRSize = GetGPROpSize();
    // Extract already zero extends the result.
    Ref Result = _VExtractToGPR(OpSize::i128Bit, OverridenElementSize, Src, Index);
    StoreResultGPR_WithOpSize(Op, Op->Dest, Result, GPRSize);
    return;
  }

  // If we are storing to memory then we store the size of the element extracted
  if (Index == 0) {
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src, OverridenElementSize, OpSize::i8Bit);
    return;
  }

  Ref Dest = MakeSegmentAddress(Op, Op->Dest);
  _VStoreVectorElement(OpSize::i128Bit, OverridenElementSize, Src, Index, Dest);
}

void OpDispatchBuilder::VEXTRACT128Op(OpcodeArgs) {
  const auto DstIsXMM = Op->Dest.IsGPR();
  const auto StoreSize = DstIsXMM ? OpSize::i256Bit : OpSize::i128Bit;
  const auto Selector = Op->Src[1].Literal() & 0b1;

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  // A selector of zero is the same as doing a 128-bit vector move.
  if (Selector == 0) {
    Ref Result = DstIsXMM ? _VMov(OpSize::i128Bit, Src) : Src;
    StoreResultFPR_WithOpSize(Op, Op->Dest, Result, StoreSize);
    return;
  }

  // Otherwise replicate the element and only store the first 128-bits.
  Ref Result = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src, Selector);
  if (DstIsXMM) {
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, StoreSize);
}

Ref OpDispatchBuilder::PSIGNImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src1, Ref Src2) {
  const auto Size = OpSizeFromSrc(Op);
  if (Src1 == Src2) {
    // PSIGN(x, x) negates strictly negative lanes and preserves zero/positive lanes,
    // which is bit-identical to two's-complement ABS (including INT_MIN -> INT_MIN).
    return _VAbs(Size, ElementSize, Src1);
  }

  Ref Control = _VSQSHL(Size, ElementSize, Src2, IR::OpSizeAsBits(ElementSize) - 1);
  Control = _VSRSHR(Size, ElementSize, Control, IR::OpSizeAsBits(ElementSize) - 1);
  return _VMul(Size, ElementSize, Src1, Control);
}

void OpDispatchBuilder::PSIGN(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Res = PSIGNImpl(Op, ElementSize, Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Res);
}

void OpDispatchBuilder::VPSIGN(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Res = PSIGNImpl(Op, ElementSize, Src1, Src2);

  StoreResultFPR(Op, Res);
}

Ref OpDispatchBuilder::PSRLDOpImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, Ref ShiftVec) {
  const auto Size = OpSizeFromSrc(Op);

  // Incoming element size for the shift source is always 8
  return _VUShrSWide(Size, ElementSize, Src, ShiftVec);
}

void OpDispatchBuilder::PSRLDOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PSRLDOpImpl(Op, ElementSize, Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSRLDOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Shift = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = PSRLDOpImpl(Op, ElementSize, Src, Shift);

  if (Is128Bit) {
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PSRLI(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t ShiftConstant = Op->Src[1].Literal();
  if (ShiftConstant == 0) [[unlikely]] {
    // Nothing to do, value is already in Dest.
    return;
  }

  const auto Size = OpSizeFromSrc(Op);
  if (ShiftConstant >= IR::OpSizeAsBits(ElementSize)) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
    return;
  }

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  if (Size >= OpSize::i128Bit && IsVectorKnownZero(Dest)) {
    return;
  }
  // PCMPEQ followed by PSRLW/PSRLD commonly builds a small splat (e.g. 1 for PMADDWD).
  const auto Bits = IR::OpSizeAsBits(ElementSize);
  Ref Shift;
  if (Size == OpSize::i128Bit && ElementSize <= OpSize::i32Bit && Bits - ShiftConstant <= 8 && IsVectorKnownAllOnes(Dest)) {
    Shift = _VectorImm(Size, ElementSize, (1U << (Bits - ShiftConstant)) - 1);
  } else {
    Shift = _VUShrI(Size, ElementSize, Dest, ShiftConstant);
  }
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Shift);
}

void OpDispatchBuilder::VPSRLIOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;
  const uint64_t ShiftConstant = Op->Src[1].Literal();

  if (ShiftConstant >= IR::OpSizeAsBits(ElementSize)) {
    StoreResultFPR(Op, LoadZeroVector(Size));
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  if (IsVectorKnownZero(Src)) {
    StoreResultFPR(Op, LoadZeroVector(Size));
    return;
  }

  Ref Result = Src;

  if (ShiftConstant != 0) [[likely]] {
    Result = _VUShrI(Size, ElementSize, Src, ShiftConstant);
  } else {
    if (Is128Bit) {
      Result = _VMov(OpSize::i128Bit, Result);
    }
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PSLLIImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, uint64_t Shift) {
  if (Shift == 0) [[unlikely]] {
    // If zero-shift then just return the source.
    return Src;
  }
  const auto Size = OpSizeFromSrc(Op);
  if (Shift >= IR::OpSizeAsBits(ElementSize)) {
    return LoadZeroVector(Size);
  }
  return _VShlI(Size, ElementSize, Src, Shift);
}

void OpDispatchBuilder::PSLLI(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t ShiftConstant = Op->Src[1].Literal();
  if (ShiftConstant == 0) [[unlikely]] {
    // Nothing to do, value is already in Dest.
    return;
  }

  const auto Size = OpSizeFromSrc(Op);
  if (ShiftConstant >= IR::OpSizeAsBits(ElementSize)) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
    return;
  }

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  if (Size >= OpSize::i128Bit && IsVectorKnownZero(Dest)) {
    return;
  }
  Ref Result = PSLLIImpl(Op, ElementSize, Dest, ShiftConstant);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSLLIOp(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t ShiftConstant = Op->Src[1].Literal();
  const auto Size = OpSizeFromSrc(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;

  if (ShiftConstant >= IR::OpSizeAsBits(ElementSize)) {
    StoreResultFPR(Op, LoadZeroVector(Size));
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  if (IsVectorKnownZero(Src)) {
    StoreResultFPR(Op, LoadZeroVector(Size));
    return;
  }
  Ref Result = PSLLIImpl(Op, ElementSize, Src, ShiftConstant);
  if (ShiftConstant == 0 && Is128Bit) {
    Result = _VMov(OpSize::i128Bit, Result);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PSLLImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, Ref ShiftVec) {
  const auto Size = OpSizeFromDst(Op);

  // Incoming element size for the shift source is always 8
  return _VUShlSWide(Size, ElementSize, Src, ShiftVec);
}

void OpDispatchBuilder::PSLL(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PSLLImpl(Op, ElementSize, Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSLLOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i128Bit, Op->Flags);
  Ref Result = PSLLImpl(Op, ElementSize, Src1, Src2);

  if (Is128Bit) {
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PSRAOpImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, Ref ShiftVec) {
  const auto Size = OpSizeFromDst(Op);

  // Incoming element size for the shift source is always 8
  return _VSShrSWide(Size, ElementSize, Src, ShiftVec);
}

void OpDispatchBuilder::PSRAOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PSRAOpImpl(Op, ElementSize, Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSRAOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = PSRAOpImpl(Op, ElementSize, Src1, Src2);

  if (Is128Bit) {
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PSRLDQ(OpcodeArgs) {
  const uint64_t Shift = Op->Src[1].Literal();
  if (Shift == 0) [[unlikely]] {
    // Nothing to do, value is already in Dest.
    return;
  }

  const auto Size = OpSizeFromDst(Op);
  if (Shift >= IR::OpSizeToSize(Size)) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
    return;
  }

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  if (IsVectorKnownZero(Dest)) {
    return;
  }
  Ref Result {};

  if (Size == OpSize::i128Bit && (Shift == 8 || Shift == 12 || Shift == 14 || Shift == 15)) {
    Result = _VExtr(Size, OpSize::i8Bit, Dest, Dest, 16 + Shift);
  } else {
    Result = LoadZeroVector(Size);
    Result = _VExtr(Size, OpSize::i8Bit, Result, Dest, Shift);
  }
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSRLDQOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is128Bit = DstSize == OpSize::i128Bit;
  const uint64_t Shift = Op->Src[1].Literal();

  if (Shift >= Core::CPUState::XMM_SSE_REG_SIZE) {
    StoreResultFPR(Op, LoadZeroVector(DstSize));
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  if (IsVectorKnownZero(Src)) {
    StoreResultFPR(Op, LoadZeroVector(DstSize));
    return;
  }

  Ref Result {};
  if (Shift == 0) [[unlikely]] {
    if (Is128Bit) {
      Result = _VMov(OpSize::i128Bit, Src);
    } else {
      Result = Src;
    }
  } else {
    if (Is128Bit) {
      if (Shift == 8 || Shift == 12 || Shift == 14 || Shift == 15) {
        Result = _VExtr(DstSize, OpSize::i8Bit, Src, Src, 16 + Shift);
      } else {
        Result = LoadZeroVector(DstSize);
        Result = _VExtr(DstSize, OpSize::i8Bit, Result, Src, Shift);
      }
    } else {
      Result = LoadZeroVector(DstSize);
      Ref ResultBottom = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Result, Src, Shift);
      Ref ResultTop = _VExtr(DstSize, OpSize::i8Bit, Result, Src, 16 + Shift);

      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, ResultBottom, ResultTop);
    }
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PSLLDQ(OpcodeArgs) {
  const uint64_t Shift = Op->Src[1].Literal();
  if (Shift == 0) [[unlikely]] {
    // Nothing to do, value is already in Dest.
    return;
  }

  const auto Size = OpSizeFromDst(Op);
  if (Shift >= IR::OpSizeToSize(Size)) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
    return;
  }

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  if (IsVectorKnownZero(Dest)) {
    return;
  }
  Ref Result = LoadZeroVector(Size);
  Result = _VExtr(Size, OpSize::i8Bit, Dest, Result, IR::OpSizeToSize(Size) - Shift);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSLLDQOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto DstSizeInt = IR::OpSizeToSize(DstSize);
  const auto Is128Bit = DstSize == OpSize::i128Bit;
  const uint64_t Shift = Op->Src[1].Literal();

  if (Shift >= Core::CPUState::XMM_SSE_REG_SIZE) {
    StoreResultFPR(Op, LoadZeroVector(DstSize));
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  if (IsVectorKnownZero(Src)) {
    StoreResultFPR(Op, LoadZeroVector(DstSize));
    return;
  }

  Ref Result = Src;

  if (Shift == 0) {
    if (Is128Bit) {
      Result = _VMov(OpSize::i128Bit, Result);
    }
  } else {
    Result = LoadZeroVector(DstSize);
    if (Is128Bit) {
      Result = _VExtr(DstSize, OpSize::i8Bit, Src, Result, DstSizeInt - Shift);
    } else {
      Ref ResultBottom = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Result, 16 - Shift);
      Ref ResultTop = _VExtr(DstSize, OpSize::i8Bit, Src, Result, DstSizeInt - Shift);

      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, ResultBottom, ResultTop);
    }
  }
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PSRAIOp(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t Shift = Op->Src[1].Literal();
  if (Shift == 0) [[unlikely]] {
    // Nothing to do, value is already in Dest.
    return;
  }

  const auto Size = OpSizeFromDst(Op);

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  if (IsVectorKnownZero(Dest) || (Size == OpSize::i128Bit && IsVectorKnownAllOnes(Dest))) {
    // Arithmetic right shift of all-zeros or all-ones is the identity for every shift count.
    return;
  }

  Ref Result = _VSShrI(Size, ElementSize, Dest, Shift);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSRAIOp(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t Shift = Op->Src[1].Literal();
  const auto Size = OpSizeFromDst(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = Src;

  if (IsVectorKnownZero(Src)) {
    Result = LoadZeroVector(Size);
  } else if (Shift != 0 && !(Is128Bit && IsVectorKnownAllOnes(Src))) [[likely]] {
    Result = _VSShrI(Size, ElementSize, Src, Shift);
  } else {
    if (Is128Bit) {
      Result = _VMov(OpSize::i128Bit, Result);
    }
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::AVXVariableShiftImpl(OpcodeArgs, IROps IROp) {
  const auto DstSize = OpSizeFromDst(Op);
  // VEX.W selects the element size, also in 32-bit mode where the decoded source size ignores it.
  const auto SrcSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  Ref Vector = LoadSourceFPR_WithOpSize(Op, Op->Src[0], DstSize, Op->Flags);
  Ref ShiftVector = LoadSourceFPR_WithOpSize(Op, Op->Src[1], DstSize, Op->Flags);

  DeriveOp(Shift, IROp, _VUShr(DstSize, SrcSize, Vector, ShiftVector, true));

  StoreResultFPR(Op, Shift);
}

void OpDispatchBuilder::VPSLLVOp(OpcodeArgs) {
  AVXVariableShiftImpl(Op, IROps::OP_VUSHL);
}

void OpDispatchBuilder::VPSRAVDOp(OpcodeArgs) {
  AVXVariableShiftImpl(Op, IROps::OP_VSSHR);
}

void OpDispatchBuilder::VPSRLVOp(OpcodeArgs) {
  AVXVariableShiftImpl(Op, IROps::OP_VUSHR);
}

void OpDispatchBuilder::MOVDDUPOp(OpcodeArgs) {
  // If loading a vector, use the full size, so we don't
  // unnecessarily zero extend the vector. Otherwise, if
  // memory, then we want to load the element size exactly.
  const auto ElemSize = OpSizeFromSrc(Op);
  if (!Op->Src[0].IsGPR() && (IsZeroOffsetBaseOnlyMem(Op, Op->Src[0]) || IsSVEBroadcastOffsetFoldable(Op, Op->Src[0], OpSize::i128Bit, ElemSize))) {
    Ref Res = EmitBroadcastFromMem(Op, Op->Src[0], OpSize::i128Bit, ElemSize);
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Res);
    return;
  }

  const auto SrcSize = Op->Src[0].IsGPR() ? OpSize::i128Bit : ElemSize;
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  Ref Res = _VDupElement(OpSize::i128Bit, ElemSize, Src, 0);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Res);
}

void OpDispatchBuilder::VMOVDDUPOp(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto IsSrcGPR = Op->Src[0].IsGPR();
  const auto Is256Bit = SrcSize == OpSize::i256Bit;

  if (!Is256Bit && !IsSrcGPR &&
      (IsZeroOffsetBaseOnlyMem(Op, Op->Src[0]) || IsSVEBroadcastOffsetFoldable(Op, Op->Src[0], OpSize::i128Bit, OpSize::i64Bit))) {
    Ref Res = EmitBroadcastFromMem(Op, Op->Src[0], OpSize::i128Bit, OpSize::i64Bit);
    StoreResultFPR(Op, Res);
    return;
  }

  const auto MemSize = Is256Bit ? OpSize::i256Bit : OpSize::i64Bit;

  const auto LoadSize = IsSrcGPR ? SrcSize : MemSize;
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], LoadSize, Op->Flags);

  Ref Res {};
  if (Is256Bit) {
    Res = _VTrn(SrcSize, OpSize::i64Bit, Src, Src);
  } else {
    Res = _VDupElement(SrcSize, OpSize::i64Bit, Src, 0);
  }

  StoreResultFPR(Op, Res);
}

Ref OpDispatchBuilder::CVTGPR_To_FPRImpl(OpcodeArgs, IR::OpSize DstElementSize, const X86Tables::DecodedOperand& Src1Op,
                                         const X86Tables::DecodedOperand& Src2Op) {
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, OpSize::i128Bit, Op->Flags);
  Ref Converted {};
  if (Src2Op.IsGPR()) {
    // If the source is a GPR then convert directly from the GPR.
    auto Src2 = LoadSourceGPR_WithOpSize(Op, Src2Op, GetGPROpSize(), Op->Flags);
    Converted = _Float_FromGPR_S(DstElementSize, SrcSize, Src2);
  } else if (SrcSize != DstElementSize) {
    // If the source is from memory but the Source size and destination size aren't the same,
    // then it is more optimal to load in to a GPR and convert between GPR->FPR.
    // ARM GPR->FPR conversion supports different size source and destinations while FPR->FPR doesn't.
    auto Src2 = LoadSourceGPR(Op, Src2Op, Op->Flags);
    Converted = _Float_FromGPR_S(DstElementSize, SrcSize, Src2);
  } else {
    // In the case of cvtsi2s{s,d} where the source and destination are the same size,
    // then it is more optimal to load in to the FPR register directly and convert there.
    auto Src2 = LoadSourceFPR(Op, Src2Op, Op->Flags);
    Converted = _Vector_SToF(SrcSize, SrcSize, Src2);
  }

  return _VInsElement(OpSize::i128Bit, DstElementSize, 0, 0, Src1, Converted);
}

Ref OpDispatchBuilder::CVTFPR_To_GPRImpl(OpcodeArgs, Ref Src, IR::OpSize SrcElementSize, bool HostRoundingMode) {
  // Source Element size is determined by instruction
  // GPR size is determined by REX.W
  // But instruction does not support 16bit register operands
  const auto GPRSize = std::max(OpSize::i32Bit, OpSizeFromDst(Op));

  if (CTX->HostFeatures.SupportsFRINTTS) {
    // When we have FRINTTS, this is a two-step process. First, we round to the
    // right integer (where _Vector_FToISized matches x86 semantics), then just
    // convert that to a GPR.
    Src = _Vector_FToISized(SrcElementSize, SrcElementSize, Src, HostRoundingMode, GPRSize);
    return _Float_ToGPR_ZS(GPRSize, SrcElementSize, Src);
  } else {
    // When we lack hardware support, we need a bit of a convoluted sequence of
    // fixups before before and after conversion to emulate x86 semantics.
    if (HostRoundingMode) {
      Src = _Vector_FToI(SrcElementSize, SrcElementSize, Src, RoundMode::Host);
    }

    Ref Converted = _Float_ToGPR_ZS(GPRSize, SrcElementSize, Src);

    bool Dst32 = GPRSize == OpSize::i32Bit;
    Ref MaxI = Dst32 ? Constant(0x80000000) : Constant(0x8000000000000000);
    Ref MaxF = LoadAndCacheNamedVectorConstant(SrcElementSize, (SrcElementSize == OpSize::i32Bit) ?
                                                                 (Dst32 ? NAMED_VECTOR_CVTMAX_F32_I32 : NAMED_VECTOR_CVTMAX_F32_I64) :
                                                                 (Dst32 ? NAMED_VECTOR_CVTMAX_F64_I32 : NAMED_VECTOR_CVTMAX_F64_I64));
    return _Select(GPRSize, SrcElementSize, CondClass::FGT, MaxF, Src, Converted, MaxI);
  }
}

void OpDispatchBuilder::CVTFPR_To_GPR(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode) {
  // If loading a vector, use the full size, so we don't
  // unnecessarily zero extend the vector. Otherwise, if
  // memory, then we want to load the element size exactly.
  const auto SrcSize = Op->Src[0].IsGPR() ? OpSize::i128Bit : SrcElementSize;
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  Ref Result = CVTFPR_To_GPRImpl(Op, Src, SrcElementSize, HostRoundingMode);

  const auto DestSize = std::max(OpSize::i32Bit, OpSizeFromDst(Op));
  StoreResultGPR_WithOpSize(Op, Op->Dest, Result, DestSize);
}

Ref OpDispatchBuilder::Vector_CVT_Int_To_FloatImpl(OpcodeArgs, IR::OpSize SrcElementSize, bool Widen) {
  const auto Size = OpSizeFromDst(Op);

  Ref Src = [&] {
    if (Widen) {
      // If loading a vector, use the full size, so we don't
      // unnecessarily zero extend the vector. Otherwise, if
      // memory, then we want to load the element size exactly.
      const auto LoadSize = Op->Src[0].IsGPR() ? OpSize::i128Bit : IR::SizeToOpSize(8 * (IR::OpSizeToSize(Size) / 16));
      return LoadSourceFPR_WithOpSize(Op, Op->Src[0], LoadSize, Op->Flags);
    } else {
      return LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    }
  }();

  auto ElementSize = SrcElementSize;
  if (Widen) {
    Src = _VSXTL(Size, ElementSize, Src);
    ElementSize = ElementSize << 1;
  }

  return _Vector_SToF(Size, ElementSize, Src);
}

void OpDispatchBuilder::Vector_CVT_Int_To_Float(OpcodeArgs, IR::OpSize SrcElementSize, bool Widen, bool IsAVX) {
  Ref Result = Vector_CVT_Int_To_FloatImpl(Op, SrcElementSize, Widen);

  if (IsAVX) {
    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

Ref OpDispatchBuilder::Vector_CVT_Float_To_Int32Impl(OpcodeArgs, IR::OpSize DstSize, Ref Src, IR::OpSize SrcSize, IR::OpSize SrcElementSize,
                                                     bool HostRoundingMode, bool ZeroUpperHalf) {
  if (CTX->HostFeatures.SupportsFRINTTS) {
    if (SrcSize == OpSize::i256Bit && SrcElementSize == OpSize::i64Bit) {
      // Extract the upper 128-bit lane first so low-half AdvSIMD ops can reuse Src in place.
      // UZP1 packs all four 32-bit lanes into Dst[127:0] and zeroes [255:128].
      Ref SrcHigh = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src, 1);
      Ref LowRounded = _Vector_FToISized(OpSize::i128Bit, OpSize::i64Bit, Src, HostRoundingMode, OpSize::i32Bit);
      Ref LowInt = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, LowRounded);
      Ref HighRounded = _Vector_FToISized(OpSize::i128Bit, OpSize::i64Bit, SrcHigh, HostRoundingMode, OpSize::i32Bit);
      Ref HighInt = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, HighRounded);
      return _VUnZip(OpSize::i128Bit, OpSize::i32Bit, LowInt, HighInt);
    }

    // If we have FRINTTS, this is the usual 2-step
    Src = _Vector_FToISized(SrcSize, SrcElementSize, Src, HostRoundingMode, OpSize::i32Bit);
    Ref Dst = _Vector_FToZS(SrcSize, SrcElementSize, Src);
    if (SrcElementSize == OpSize::i32Bit) {
      // Return 32-bit result as-is
      return Dst;
    } else {
      // Down step from 64-bit ints to 32-bit ints
      return _VUShrNI(DstSize, SrcElementSize, Dst, 0);
    }
  } else {
    // Otherwise, we have to do all the fixups, but vectorized.
    if (HostRoundingMode) {
      Src = _Vector_FToI(SrcSize, SrcElementSize, Src, RoundMode::Host);
    }

    OpSize OverflowConstSize = ZeroUpperHalf && SrcElementSize == OpSize::i64Bit ? DstSize / 2 : DstSize;
    Ref MaxI = LoadAndCacheNamedVectorConstant(OverflowConstSize, NAMED_VECTOR_CVTMAX_I32);
    Ref Converted {}, Cmp {};
    if (SrcElementSize == OpSize::i64Bit) {
      Ref MaxF = LoadAndCacheNamedVectorConstant(SrcSize, NAMED_VECTOR_CVTMAX_F64_I32);
      if (SrcSize == OpSize::i256Bit) {
        // 128-bit BSL below writes all 4 narrowed i32 lanes and zeroes [255:128], so
        // Vector_F64ToI32 doesn't need an extra mov and Cmp can narrow with a single UZP1.
        Converted = _Vector_F64ToI32(DstSize, Src, RoundMode::TowardsZero, false);
        Cmp = _VFCMPGT(SrcSize, OpSize::i64Bit, MaxF, Src);
        Cmp = _VUnZip(SrcSize, OpSize::i32Bit, Cmp, Cmp);
        return _VBSL(OpSize::i128Bit, Cmp, Converted, MaxI);
      }

      Converted = _Vector_F64ToI32(DstSize, Src, RoundMode::TowardsZero, ZeroUpperHalf);

      Cmp = _VFCMPGT(SrcSize, OpSize::i64Bit, MaxF, Src);
      Cmp = _VUShrNI(DstSize, OpSize::i64Bit, Cmp, 32);
    } else {
      Ref MaxF = LoadAndCacheNamedVectorConstant(DstSize, NAMED_VECTOR_CVTMAX_F32_I32);
      Converted = _Vector_FToZS(DstSize, OpSize::i32Bit, Src);
      Cmp = _VFCMPGT(DstSize, OpSize::i32Bit, MaxF, Src);
    }
    return _VBSL(DstSize, Cmp, Converted, MaxI);
  }
}

void OpDispatchBuilder::Vector_CVT_Float_To_Int(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode, bool IsAVX) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto SrcSize = OpSizeFromSrc(Op);

  if (IsAVX && SrcSize == OpSize::i256Bit && SrcElementSize == OpSize::i64Bit && CTX->HostFeatures.SupportsFRINTTS && !Op->Src[0].IsGPR()) {
    const AddressMode A = DecodeAddress(Op, Op->Src[0], MemoryAccessType::DEFAULT, true /* IsLoad */);
    auto Src = _LoadMemPairFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit);
    Ref LowRounded = _Vector_FToISized(OpSize::i128Bit, OpSize::i64Bit, Src.Low, HostRoundingMode, OpSize::i32Bit);
    Ref LowInt = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, LowRounded);
    Ref HighRounded = _Vector_FToISized(OpSize::i128Bit, OpSize::i64Bit, Src.High, HostRoundingMode, OpSize::i32Bit);
    Ref HighInt = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, HighRounded);
    StoreResultFPR(Op, _VUnZip(OpSize::i128Bit, OpSize::i32Bit, LowInt, HighInt));
    return;
  }

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = Vector_CVT_Float_To_Int32Impl(Op, DstSize, Src, SrcSize, SrcElementSize, HostRoundingMode, true);

  if (IsAVX) {
    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

Ref OpDispatchBuilder::Scalar_CVT_Float_To_FloatImpl(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize,
                                                     const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op) {
  // In the case of vectors, we can just specify the full vector length,
  // so that we don't unnecessarily zero-extend the entire vector.
  // Otherwise, if it's a memory load, then we only want to load its exact size.
  const auto Src2Size = Src2Op.IsGPR() ? OpSize::i128Bit : SrcElementSize;

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Src1Op, OpSize::i128Bit, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Src2Op, Src2Size, Op->Flags);

  Ref Converted = _Float_FToF(DstElementSize, SrcElementSize, Src2);

  return _VInsElement(OpSize::i128Bit, DstElementSize, 0, 0, Src1, Converted);
}

void OpDispatchBuilder::Vector_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize, bool IsAVX) {
  const auto SrcSize = OpSizeFromSrc(Op);

  const auto IsFloatSrc = SrcElementSize == OpSize::i32Bit;
  const auto Is128Bit = SrcSize == OpSize::i128Bit;

  if (IsAVX && !IsFloatSrc && !Is128Bit && !Op->Src[0].IsGPR()) {
    // VCVTPD2PS xmm, m256: pair-load both 128-bit halves and narrow directly with FCVTN + FCVTN2
    // (which also zeroes [255:128]).
    const AddressMode A = DecodeAddress(Op, Op->Src[0], MemoryAccessType::DEFAULT, true /* IsLoad */);
    auto Src = _LoadMemPairFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit);
    Ref Result = _Vector_FToF(OpSize::i128Bit, OpSize::i32Bit, Src.Low, OpSize::i64Bit);
    Result = _VFCVTN2(OpSize::i128Bit, OpSize::i64Bit, Result, Src.High);
    StoreResultFPR(Op, Result);
    return;
  }

  const auto LoadSize = IsFloatSrc && !Op->Src[0].IsGPR() ? (SrcSize >> 1) : SrcSize;

  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], LoadSize, Op->Flags);

  Ref Result {};
  if (DstElementSize > SrcElementSize) {
    Result = _Vector_FToF(SrcSize, SrcElementSize << 1, Src, SrcElementSize);
  } else {
    Result = _Vector_FToF(SrcSize, SrcElementSize >> 1, Src, SrcElementSize);
  }

  if (IsAVX) {
    if (!IsFloatSrc && !Is128Bit) {
      // VCVTPD2PS path
      Result = _VMov(OpSize::i128Bit, Result);
    }

    StoreResultFPR(Op, Result);
  } else {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  }
}

void OpDispatchBuilder::MMX_To_XMM_Vector_CVT_Int_To_Float(OpcodeArgs) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  // Always 32-bit.
  auto ElementSize = OpSize::i32Bit;
  const auto DstSize = OpSizeFromDst(Op);

  Src = _VSXTL(DstSize, ElementSize, Src);
  ElementSize = ElementSize << 1;

  // Always signed
  Src = _Vector_SToF(DstSize, ElementSize, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
}

void OpDispatchBuilder::XMM_To_MMX_Vector_CVT_Float_To_Int(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode) {
  // This function causes a change in MMX state from X87 to MMX
  if (MMXState == MMXState_X87) {
    ChgStateX87_MMX();
  }

  // If loading a vector, use the full size, so we don't
  // unnecessarily zero extend the vector. Otherwise, if
  // memory, then we want to load the element size exactly.
  const auto SrcSize = Op->Src[0].IsGPR() ? OpSize::i128Bit : OpSizeFromSrc(Op);
  const auto DstSize = OpSizeFromDst(Op);
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  Ref Result = Vector_CVT_Float_To_Int32Impl(Op, DstSize, Src, SrcSize, SrcElementSize, HostRoundingMode, false /* TODO? */);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::MASKMOVOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref MaskSrc = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  // Mask only cares about the top bit of each byte
  MaskSrc = _VCMPLTZ(Size, OpSize::i8Bit, MaskSrc);

  // Vector that will overwrite byte elements.
  Ref VectorSrc = LoadSourceFPR(Op, Op->Dest, Op->Flags);

  // RDI source (DS prefix by default)
  auto MemDest = MakeSegmentAddress(X86State::REG_RDI, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX);

  Ref XMMReg = _LoadMemFPR(Size, MemDest, OpSize::i8Bit);

  // If the Mask element high bit is set then overwrite the element with the source, else keep the memory variant
  XMMReg = _VBSL(Size, MaskSrc, VectorSrc, XMMReg);
  _StoreMemFPR(Size, MemDest, XMMReg, OpSize::i8Bit);
}

void OpDispatchBuilder::VMASKMOVOpImpl(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DataSize, bool IsStore,
                                       const X86Tables::DecodedOperand& MaskOp, const X86Tables::DecodedOperand& DataOp) {

  const auto MakeAddress = [this, Op](const X86Tables::DecodedOperand& Data) {
    return MakeSegmentAddress(Op, Data, GetGPROpSize());
  };

  Ref Mask = LoadSourceFPR_WithOpSize(Op, MaskOp, DataSize, Op->Flags);

  if (IsStore) {
    Ref Data = LoadSourceFPR_WithOpSize(Op, DataOp, DataSize, Op->Flags);
    Ref Address = MakeAddress(Op->Dest);
    _VStoreVectorMasked(DataSize, ElementSize, Mask, Data, Address, Invalid(), MemOffsetType::SXTX, 1);
  } else {
    const auto Is128Bit = GetDstSize(Op) == Core::CPUState::XMM_SSE_REG_SIZE;

    Ref Address = MakeAddress(DataOp);
    Ref Result = _VLoadVectorMasked(DataSize, ElementSize, Mask, Address, Invalid(), MemOffsetType::SXTX, 1);

    if (Is128Bit) {
      Result = _VMov(OpSize::i128Bit, Result);
    }
    StoreResultFPR(Op, Result);
  }
}

void OpDispatchBuilder::VMASKMOVOp(OpcodeArgs, IR::OpSize ElementSize, bool IsStore) {
  VMASKMOVOpImpl(Op, ElementSize, OpSizeFromDst(Op), IsStore, Op->Src[0], Op->Src[1]);
}

void OpDispatchBuilder::VPMASKMOVOp(OpcodeArgs, bool IsStore) {
  // VEX.W selects the element size, also in 32-bit mode where the decoded source size ignores it.
  const auto ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;
  VMASKMOVOpImpl(Op, ElementSize, OpSizeFromDst(Op), IsStore, Op->Src[0], Op->Src[1]);
}

void OpDispatchBuilder::MOVBetweenGPR_FPR(OpcodeArgs, VectorOpType VectorType) {
  if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= FEXCore::X86State::REG_XMM_0) {
    Ref Result {};
    if (Op->Src[0].IsGPR()) {
      // Loading from GPR and moving to Vector.
      Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], GetGPROpSize(), Op->Flags);

      const auto SrcSize = std::max(OpSize::i32Bit, OpSizeFromSrc(Op));
      // zext to 128bit
      Result = _VCastFromGPR(OpSize::i128Bit, SrcSize, Src);
    } else {
      // Loading from Memory as a scalar. Zero extend

      const auto SrcSize = std::max(OpSize::i32Bit, OpSizeFromSrc(Op));
      Result = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
    }

    StoreResult_WithAVXInsert(VectorType, RegClass::FPR, Op, Result);
  } else {
    const bool IsXMM = Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= FEXCore::X86State::REG_XMM_0 &&
                       Op->Src[0].Data.GPR.GPR <= FEXCore::X86State::REG_XMM_15;
    Ref Src = IsXMM ? LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i128Bit, Op->Flags) : LoadSourceFPR(Op, Op->Src[0], Op->Flags);

    if (Op->Dest.IsGPR()) {
      const auto DstSize = std::max(OpSize::i32Bit, OpSizeFromDst(Op));

      // Extract element from GPR. Zero extending in the process.
      Src = _VExtractToGPR(IsXMM ? OpSize::i128Bit : OpSizeFromSrc(Op), DstSize, Src, 0);
      StoreResultGPR_WithOpSize(Op, Op->Dest, Src, DstSize);
    } else {
      const auto DstSize = std::max(OpSize::i32Bit, OpSizeFromDst(Op));

      // Storing first element to memory with full offset/index folding and Vector TSO handling.
      StoreResultFPR_WithOpSize(Op, Op->Dest, Src, DstSize, OpSize::i8Bit);
    }
  }
}

Ref OpDispatchBuilder::VFCMPOpImpl(OpSize Size, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint8_t CompType) {
  switch (static_cast<VectorCompareType>(CompType)) {
  case VectorCompareType::EQ_OQ:
  case VectorCompareType::EQ_OS: return _VFCMPEQ(Size, ElementSize, Src1, Src2);
  case VectorCompareType::LT_OS: // GT(Swapped operand)
  case VectorCompareType::LT_OQ: return _VFCMPLT(Size, ElementSize, Src1, Src2);
  case VectorCompareType::LE_OS: // GE(Swapped operand)
  case VectorCompareType::LE_OQ: return _VFCMPLE(Size, ElementSize, Src1, Src2);
  case VectorCompareType::UNORD_Q:
  case VectorCompareType::UNORD_S: return _VFCMPUNO(Size, ElementSize, Src1, Src2);
  case VectorCompareType::NEQ_UQ:
  case VectorCompareType::NEQ_US: return _VFCMPNEQ(Size, ElementSize, Src1, Src2);
  case VectorCompareType::NLT_US: // NGT(Swapped operand)
  case VectorCompareType::NLT_UQ: {
    Ref Result = _VFCMPLT(Size, ElementSize, Src1, Src2);
    return _VNot(Size, Result);
  }
  case VectorCompareType::NLE_US: // NGE(Swapped operand)
  case VectorCompareType::NLE_UQ: {
    Ref Result = _VFCMPLE(Size, ElementSize, Src1, Src2);
    return _VNot(Size, Result);
  }
  case VectorCompareType::ORD_Q:
  case VectorCompareType::ORD_S: return _VFCMPORD(Size, ElementSize, Src1, Src2);
  case VectorCompareType::NGT_UQ:
  case VectorCompareType::NGT_US: {
    Ref Result = _VFCMPLT(Size, ElementSize, Src2, Src1);
    return _VNot(Size, Result);
  }
  case VectorCompareType::NGE_UQ:
  case VectorCompareType::NGE_US: {
    Ref Result = _VFCMPLE(Size, ElementSize, Src2, Src1);
    return _VNot(Size, Result);
  }
  case VectorCompareType::GT_OQ:
  case VectorCompareType::GT_OS: return _VFCMPLT(Size, ElementSize, Src2, Src1);
  case VectorCompareType::GE_OQ:
  case VectorCompareType::GE_OS: return _VFCMPLE(Size, ElementSize, Src2, Src1);
  case VectorCompareType::EQ_UQ:
  case VectorCompareType::EQ_US: {
    // Unordered or equal is the exact complement of ordered not-equal: ~((a < b) | (b < a)).
    Ref Less = _VFCMPLT(Size, ElementSize, Src1, Src2);
    Ref Greater = _VFCMPLT(Size, ElementSize, Src2, Src1);
    return _VNot(Size, _VOr(Size, Less, Greater));
  }
  case VectorCompareType::NEQ_OQ:
  case VectorCompareType::NEQ_OS: {
    // Ordered and not-equal holds iff (a < b) | (b < a); both are false when either operand is NaN.
    Ref Less = _VFCMPLT(Size, ElementSize, Src1, Src2);
    Ref Greater = _VFCMPLT(Size, ElementSize, Src2, Src1);
    return _VOr(Size, Less, Greater);
  }
  case VectorCompareType::FALSE_OQ:
  case VectorCompareType::FALSE_OS: return LoadZeroVector(Size);
  case VectorCompareType::TRUE_UQ:
  case VectorCompareType::TRUE_US: return _VectorImm(Size, OpSize::i8Bit, -1, 0);
  }
  FEX_UNREACHABLE;
}

void OpDispatchBuilder::VFCMPOp(OpcodeArgs, IR::OpSize ElementSize) {
  // No need for zero-extending in the scalar case, since
  // all we need is an insert at the end of the operation.
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto DstSize = OpSizeFromDst(Op);

  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  Ref Dest = LoadSourceFPR_WithOpSize(Op, Op->Dest, DstSize, Op->Flags);
  const uint8_t CompType = Op->Src[1].Literal();

  Ref Result = VFCMPOpImpl(OpSizeFromSrc(Op), ElementSize, Dest, Src, CompType & 0b111);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::AVXVFCMPOp(OpcodeArgs, IR::OpSize ElementSize) {
  // No need for zero-extending in the scalar case, since
  // all we need is an insert at the end of the operation.
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto DstSize = OpSizeFromDst(Op);
  const uint8_t CompType = Op->Src[2].Literal();

  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], DstSize, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], SrcSize, Op->Flags);
  Ref Result = VFCMPOpImpl(OpSizeFromSrc(Op), ElementSize, Src1, Src2, CompType & 0b11111);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::FXSaveOp(OpcodeArgs) {
  LeaveBlockAtOnce();
  Ref Mem = MakeSegmentAddress(Op, Op->Dest);

  SaveX87State(Op, Mem);
  if (ReducedPrecisionMode) {
    // SaveX87State splits the IR block in ReducedPrecisionMode, so rematerialize Mem
    // to avoid cross-block SSA liveness.
    Mem = MakeSegmentAddress(Op, Op->Dest);
  }
  SaveSSEState(Mem);
  SaveMXCSRState(Mem);
}

void OpDispatchBuilder::XSaveOp(OpcodeArgs) {
  XSaveOpImpl(Op);
}

Ref OpDispatchBuilder::XSaveBase(X86Tables::DecodedOp Op) {
  return MakeSegmentAddress(Op, Op->Dest);
}

void OpDispatchBuilder::XSaveOpImpl(OpcodeArgs) {
  // NOTE: Mask should be EAX and EDX concatenated, but we only need to test
  //       for features that are in the lower 32 bits, so EAX only is sufficient.
  const auto OpSize = GetGPROpSize();

  // This doesn't need LeaveBlockAtOnce. All stores are in IR blocks that begin in here. The jumps to them have written earlier state to the
  // context, and the first store in each marks the instruction again, without PendingState.
  const auto StoreIfFlagSet = [this, OpSize](uint32_t BitIndex, auto fn, uint32_t FieldSize = 1) {
    Ref Mask = LoadGPRRegister(X86State::REG_RAX);
    Ref BitFlag = _Bfe(OpSize, FieldSize, BitIndex, Mask);
    auto CondJump_ = CondJump(BitFlag, CondClass::NEQ);

    auto StoreBlock = CreateNewCodeBlockAfter(GetCurrentBlock());
    SetTrueJumpTarget(CondJump_, StoreBlock);
    SetCurrentCodeBlock(StoreBlock);
    StartNewBlock();
    { fn(); }
    auto Jump_ = Jump();
    auto NextJumpTarget = CreateNewCodeBlockAfter(GetCurrentBlock());
    SetJumpTarget(Jump_, NextJumpTarget);
    SetFalseJumpTarget(CondJump_, NextJumpTarget);
    SetCurrentCodeBlock(NextJumpTarget);
    StartNewBlock();
  };

  // x87
  {
    StoreIfFlagSet(0, [this, Op] { SaveX87State(Op, XSaveBase(Op)); });
  }
  // SSE
  {
    StoreIfFlagSet(1, [this, Op] { SaveSSEState(XSaveBase(Op)); });
  }
  // AVX
  if (CTX->HostFeatures.SupportsAVX()) {
    StoreIfFlagSet(2, [this, Op] { std::invoke(SaveAVXStateFunc, this, XSaveBase(Op)); });
  }

  // We need to save MXCSR and MXCSR_MASK if either SSE or AVX are requested to be saved
  {
    StoreIfFlagSet(1, [this, Op] { SaveMXCSRState(XSaveBase(Op)); }, 2);
  }

  // Update XSTATE_BV region of the XSAVE header
  {
    Ref Base = XSaveBase(Op);

    // NOTE: We currently only support the first 3 bits (x87, SSE, and AVX)
    Ref Mask = LoadGPRRegister(X86State::REG_RAX);
    Ref RequestedFeatures = _Bfe(OpSize, 3, 0, Mask);

    // XSTATE_BV section of the header is 8 bytes in size, but we only really
    // care about setting at most 3 bits in the first byte. We zero out the rest.
    _StoreMemGPR(OpSize::i64Bit, RequestedFeatures, Base, Constant(512), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  }
}

void OpDispatchBuilder::SaveX87State(OpcodeArgs, Ref MemBase) {
  FlushX87FlagCache(false);
  _SyncStackToSlow();

  // Saves 512bytes to the memory location provided
  // Header changes depending on if REX.W is set or not
  if (Op->Flags & X86Tables::DecodeFlags::FLAG_REX_WIDENING) {
    // BYTE | 0 1 | 2 3 | 4   | 5     | 6 7 | 8 9 | a b | c d | e f |
    // ------------------------------------------
    //   00 | FCW | FSW | FTW | <R>   | FOP | FIP                   |
    //   16 | FDP                           | MXCSR     | MXCSR_MASK|
  } else {
    // BYTE | 0 1 | 2 3 | 4   | 5     | 6 7 | 8 9 | a b | c d | e f |
    // ------------------------------------------
    //   00 | FCW | FSW | FTW | <R>   | FOP | FIP[31:0] | FCS | <R> |
    //   16 | FDP[31:0] | FDS         | <R> | MXCSR     | MXCSR_MASK|
  }

  {
    auto FCW = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
    _StoreMemGPR(OpSize::i16Bit, MemBase, FCW, OpSize::i16Bit);
  }

  { _StoreMemGPR(OpSize::i16Bit, ReconstructFSW_Helper(), MemBase, Constant(2), OpSize::i16Bit, MemOffsetType::SXTX, 1); }

  {
    auto FIPSize = Op->Flags & X86Tables::DecodeFlags::FLAG_REX_WIDENING ? OpSize::i64Bit : OpSize::i32Bit;
    auto FIP = _LoadContextGPR(OpSize::i64Bit, offsetof(FEXCore::Core::CPUState, FIP));
    _StoreMemGPR(FIPSize, FIP, MemBase, Constant(8), FIPSize, MemOffsetType::SXTX, 1);
  }

  {
    // Abridged FTW
    auto FTW = _LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
    _StoreMemGPR(OpSize::i8Bit, FTW, MemBase, Constant(4), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  }

  // BYTE | 0 1 | 2 3 | 4   | 5     | 6 7 | 8 9 | a b | c d | e f |
  // ------------------------------------------
  //   32 | ST0/MM0                             | <R>
  //   48 | ST1/MM1                             | <R>
  //   64 | ST2/MM2                             | <R>
  //   80 | ST3/MM3                             | <R>
  //   96 | ST4/MM4                             | <R>
  //  112 | ST5/MM5                             | <R>
  //  128 | ST6/MM6                             | <R>
  //  144 | ST7/MM7                             | <R>
  //  160 | XMM0
  //  173 | XMM1
  //  192 | XMM2
  //  208 | XMM3
  //  224 | XMM4
  //  240 | XMM5
  //  256 | XMM6
  //  272 | XMM7
  //  288 | 64BitMode ? <R> : XMM8
  //  304 | 64BitMode ? <R> : XMM9
  //  320 | 64BitMode ? <R> : XMM10
  //  336 | 64BitMode ? <R> : XMM11
  //  352 | 64BitMode ? <R> : XMM12
  //  368 | 64BitMode ? <R> : XMM13
  //  384 | 64BitMode ? <R> : XMM14
  //  400 | 64BitMode ? <R> : XMM15
  //  416 | <R>
  //  432 | <R>
  //  448 | <R>
  //  464 | Available
  //  480 | Available
  //  496 | Available
  // FCW: x87 FPU control word
  // FSW: x87 FPU status word
  // FTW: x87 FPU Tag word (Abridged)
  // FOP: x87 FPU opcode. Lower 11 bits of the opcode
  // FIP: x87 FPU instructyion pointer offset
  // FCS: x87 FPU instruction pointer selector. If CPUID_0000_0007_0000_00000:EBX[bit 13] = 1 then this is deprecated and stores as 0
  // FDP: x87 FPU instruction operand (data) pointer offset
  // FDS: x87 FPU instruction operand (data) pointer selector. Same deprecation as FCS
  // MXCSR: If OSFXSR bit in CR4 is not set then this may not be saved
  // MXCSR_MASK: Mask for writes to the MXCSR register
  // If OSFXSR bit in CR4 is not set than FXSAVE /may/ not save the XMM registers
  // This is implementation dependent
  //
  // x87 registers are stored rotated depending on the current TOP.
  if (ReducedPrecisionMode) {
    // Fast-path all-zero x87 state: under X87ReducedPrecision all 8 slots live in mm[i][0].
    // Bitwise OR-reducing mm[0..7][0] guarantees every slot is +0.0 (rejecting -0.0 and any
    // freed non-zero slot regardless of FTW/TOP), matching 8x F80CVTTo(+0.0) -> 16 zero bytes.
    Ref M0 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 0 * 16);
    Ref M1 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 1 * 16);
    Ref M2 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 2 * 16);
    Ref M3 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 3 * 16);
    Ref M4 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 4 * 16);
    Ref M5 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 5 * 16);
    Ref M6 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 6 * 16);
    Ref M7 = _LoadContextGPR(OpSize::i64Bit, MMBaseOffset() + 7 * 16);

    Ref Or01 = _Or(OpSize::i64Bit, M0, M1);
    Ref Or23 = _Or(OpSize::i64Bit, M2, M3);
    Ref Or45 = _Or(OpSize::i64Bit, M4, M5);
    Ref Or67 = _Or(OpSize::i64Bit, M6, M7);
    Ref Or03 = _Or(OpSize::i64Bit, Or01, Or23);
    Ref Or47 = _Or(OpSize::i64Bit, Or45, Or67);
    Ref AnyNonZero = _Or(OpSize::i64Bit, Or03, Or47);

    auto ZeroBlock = CreateNewCodeBlockAfter(GetCurrentBlock());
    auto SlowBlock = CreateNewCodeBlockAfter(ZeroBlock);
    auto ExitBlock = CreateNewCodeBlockAfter(SlowBlock);

    auto CondJump_ = CondJump(AnyNonZero, CondClass::NEQ);
    SetTrueJumpTarget(CondJump_, SlowBlock);
    SetFalseJumpTarget(CondJump_, ZeroBlock);

    SetCurrentCodeBlock(ZeroBlock);
    StartNewBlock();
    {
      Ref Base = MakeSegmentAddress(Op, Op->Dest);
      Ref ZeroVec = LoadZeroVector(OpSize::i128Bit);
      for (uint32_t j = 0; j < Core::CPUState::NUM_MMS / 2; ++j) {
        _StoreMemPairFPR(OpSize::i128Bit, ZeroVec, ZeroVec, Base, 32 + 32 * j);
      }
      Jump(ExitBlock);
    }

    SetCurrentCodeBlock(SlowBlock);
    StartNewBlock();
    {
      Ref Base = MakeSegmentAddress(Op, Op->Dest);
      Ref Top = GetX87Top();
      auto SevenConst = Constant(7);
      for (uint32_t i = 0; i < Core::CPUState::NUM_MMS; ++i) {
        Ref data = _LoadContextFPRIndexed(Top, OpSize::i64Bit, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
        data = _F80CVTTo(data, OpSize::i64Bit);
        _StoreMemFPR(OpSize::i128Bit, data, Base, Constant(16 * i + 32), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Top = _And(OpSize::i32Bit, Add(OpSize::i32Bit, Top, 1), SevenConst);
      }
      Jump(ExitBlock);
    }

    SetCurrentCodeBlock(ExitBlock);
    StartNewBlock();
  } else {
    Ref Top = GetX87Top();
    auto SevenConst = Constant(7);
    for (uint32_t i = 0; i < Core::CPUState::NUM_MMS; ++i) {
      Ref data = _LoadContextFPRIndexed(Top, OpSize::i128Bit, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
      _StoreMemFPR(OpSize::i128Bit, data, MemBase, Constant(16 * i + 32), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Top = _And(OpSize::i32Bit, Add(OpSize::i32Bit, Top, 1), SevenConst);
    }
  }
}

void OpDispatchBuilder::SaveSSEState(Ref MemBase) {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  for (uint32_t i = 0; i < NumRegs; i += 2) {
    _StoreMemPairFPR(OpSize::i128Bit, LoadXMMRegister(i), LoadXMMRegister(i + 1), MemBase, i * 16 + 160);
  }
}

void OpDispatchBuilder::SaveMXCSRState(Ref MemBase) {
  // Store MXCSR and the mask for all bits.
  _StoreMemPairGPR(OpSize::i32Bit, GetMXCSR(), Constant(0xFFFF), MemBase, 24);
}

void OpDispatchBuilder::SaveAVXState(Ref MemBase) {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  for (uint32_t i = 0; i < NumRegs; i += 2) {
    Ref Upper0 = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, LoadXMMRegister(i + 0), 1);
    Ref Upper1 = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, LoadXMMRegister(i + 1), 1);

    _StoreMemPairFPR(OpSize::i128Bit, Upper0, Upper1, MemBase, i * 16 + 576);
  }
}

Ref OpDispatchBuilder::GetMXCSR() {
  Ref MXCSR = _LoadContextGPR(OpSize::i32Bit, offsetof(FEXCore::Core::CPUState, mxcsr));
  // Mask out unsupported bits
  // Keeps FZ, RC, exception masks, DAZ and the sticky exception flags, which only change when the guest writes them
  MXCSR = _And(OpSize::i32Bit, MXCSR, Constant(0xFFFF));
  return MXCSR;
}

void OpDispatchBuilder::FXRStoreOp(OpcodeArgs) {
  Ref Mem = MakeSegmentAddress(Op, Op->Src[0]);

  RestoreX87State(Op, Mem);
  RestoreSSEState(Mem);

  Ref MXCSR = _LoadMemGPR(OpSize::i32Bit, Mem, Constant(24), OpSize::i32Bit, MemOffsetType::SXTX, 1);
  RestoreMXCSRState(MXCSR);
}

void OpDispatchBuilder::XRstorOpImpl(OpcodeArgs) {
  const auto OpSize = GetGPROpSize();

  // If a bit in our XSTATE_BV is set, then we restore from that region of the XSAVE area,
  // otherwise, if not set, then we need to set the relevant data the bit corresponds to
  // to it's defined initial configuration.
  const auto RestoreIfFlagSetOrDefault = [this, Op, OpSize](uint32_t BitIndex, auto restore_fn, auto default_fn, uint32_t FieldSize = 1) {
    // Set up base address for the XSAVE region to restore from, and also read
    // the XSTATE_BV bit flags out of the XSTATE header.
    //
    // Note: we rematerialize Base/Mask in each block to avoid crossblock
    // liveness.
    Ref Base = XSaveBase(Op);
    Ref Mask = _LoadMemGPR(OpSize::i64Bit, Base, Constant(512), OpSize::i64Bit, MemOffsetType::SXTX, 1);

    Ref BitFlag = _Bfe(OpSize, FieldSize, BitIndex, Mask);
    auto CondJump_ = CondJump(BitFlag, CondClass::NEQ);

    auto RestoreBlock = CreateNewCodeBlockAfter(GetCurrentBlock());
    SetTrueJumpTarget(CondJump_, RestoreBlock);
    SetCurrentCodeBlock(RestoreBlock);
    StartNewBlock();
    { restore_fn(); }
    auto RestoreExitJump = Jump();
    auto DefaultBlock = CreateNewCodeBlockAfter(RestoreBlock);
    auto ExitBlock = CreateNewCodeBlockAfter(DefaultBlock);
    SetJumpTarget(RestoreExitJump, ExitBlock);
    SetFalseJumpTarget(CondJump_, DefaultBlock);
    SetCurrentCodeBlock(DefaultBlock);
    StartNewBlock();
    { default_fn(); }
    auto DefaultExitJump = Jump();
    SetJumpTarget(DefaultExitJump, ExitBlock);
    SetCurrentCodeBlock(ExitBlock);
    StartNewBlock();
  };

  // x87
  {
    RestoreIfFlagSetOrDefault(0, [this, Op] { RestoreX87State(Op, XSaveBase(Op)); }, [this, Op] { DefaultX87State(Op); });
  }
  // SSE
  {
    RestoreIfFlagSetOrDefault(1, [this, Op] { RestoreSSEState(XSaveBase(Op)); }, [this] { DefaultSSEState(); });
  }
  // AVX
  if (CTX->HostFeatures.SupportsAVX()) {
    RestoreIfFlagSetOrDefault(
      2, [this, Op] { std::invoke(RestoreAVXStateFunc, this, XSaveBase(Op)); }, [this] { std::invoke(DefaultAVXStateFunc, this); });
  }

  {
    // We need to restore the MXCSR if either SSE or AVX are requested to be saved
    RestoreIfFlagSetOrDefault(
      1,
      [this, Op] {
        Ref Base = XSaveBase(Op);
        Ref MXCSR = _LoadMemGPR(OpSize::i32Bit, Base, Constant(24), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        RestoreMXCSRState(MXCSR);
      },
      [] { /* Intentionally do nothing*/ }, 2);
  }
}

void OpDispatchBuilder::RestoreX87State(OpcodeArgs, Ref MemBase) {
  _StackForceSlow();

  auto NewFCW = _LoadMemGPR(OpSize::i16Bit, MemBase, OpSize::i16Bit);
  _StoreContextGPR(OpSize::i16Bit, NewFCW, offsetof(FEXCore::Core::CPUState, FCW));

  Ref Top {};
  {
    auto NewFSW = _LoadMemGPR(OpSize::i16Bit, MemBase, Constant(2), OpSize::i16Bit, MemOffsetType::SXTX, 1);
    Top = ReconstructX87StateFromFSW_Helper(NewFSW);
  }

  {
    auto FIPSize = Op->Flags & X86Tables::DecodeFlags::FLAG_REX_WIDENING ? OpSize::i64Bit : OpSize::i32Bit;
    auto FIP = _LoadMemGPR(FIPSize, MemBase, Constant(8), FIPSize, MemOffsetType::SXTX, 1);
    _StoreContextGPR(OpSize::i64Bit, FIP, offsetof(FEXCore::Core::CPUState, FIP));
  }

  {
    // Abridged FTW
    auto NewFTW = _LoadMemGPR(OpSize::i8Bit, MemBase, Constant(4), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    _StoreContextGPR(OpSize::i8Bit, NewFTW, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
  }

  auto SevenConst = Constant(7);
  auto low = Constant(~0ULL);
  auto high = Constant(0xFFFF);
  Ref Mask = _VLoadTwoGPRs(low, high);
  const auto StoreSize = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  for (uint32_t i = 0; i < Core::CPUState::NUM_MMS; ++i) {
    Ref Reg = _LoadMemFPR(OpSize::i128Bit, MemBase, Constant(16 * i + 32), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    // Mask off the top bits
    Reg = _VAnd(OpSize::i128Bit, Reg, Mask);
    if (ReducedPrecisionMode) {
      // Convert to double precision
      Reg = _F80CVT(OpSize::i64Bit, Reg);
    }
    _StoreContextFPRIndexed(Reg, Top, StoreSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
    Top = _And(OpSize::i32Bit, Add(OpSize::i32Bit, Top, 1), SevenConst);
  }
}

void OpDispatchBuilder::RestoreSSEState(Ref MemBase) {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  for (uint32_t i = 0; i < NumRegs; i += 2) {
    auto XMMRegs = LoadMemPairFPR(OpSize::i128Bit, MemBase, i * 16 + 160);

    StoreXMMRegister(i, XMMRegs.Low);
    StoreXMMRegister(i + 1, XMMRegs.High);
  }
}

void OpDispatchBuilder::RestoreMXCSRState(Ref MXCSR) {
  // Mask out unsupported bits
  MXCSR = _And(OpSize::i32Bit, MXCSR, Constant(0xFFFF));

  _StoreContextGPR(OpSize::i32Bit, MXCSR, offsetof(FEXCore::Core::CPUState, mxcsr));
  // We only support the rounding mode and FTZ bit being set
  Ref RoundingMode = _Bfe(OpSize::i32Bit, 3, 13, MXCSR);
  _SetRoundingMode(RoundingMode, true, MXCSR);
}

void OpDispatchBuilder::RestoreAVXState(Ref MemBase) {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  for (uint32_t i = 0; i < NumRegs; i += 2) {
    Ref XMMReg0 = LoadXMMRegister(i + 0);
    Ref XMMReg1 = LoadXMMRegister(i + 1);
    auto YMMHRegs = LoadMemPairFPR(OpSize::i128Bit, MemBase, i * 16 + 576);
    StoreXMMRegister(i + 0, _VInsElement(OpSize::i256Bit, OpSize::i128Bit, 1, 0, XMMReg0, YMMHRegs.Low));
    StoreXMMRegister(i + 1, _VInsElement(OpSize::i256Bit, OpSize::i128Bit, 1, 0, XMMReg1, YMMHRegs.High));
  }
}

void OpDispatchBuilder::DefaultX87State(OpcodeArgs) {
  // We can piggy-back on FNINIT's implementation, since
  // it performs the same behavior as required by XRSTOR for resetting flags
  FNINIT(Op);

  // On top of resetting the flags to a default state, we also need to clear
  // all of the ST0-7/MM0-7 registers to zero.
  Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);
  for (uint32_t i = 0; i < Core::CPUState::NUM_MMS; ++i) {
    _StoreContextFPR(OpSize::i128Bit, ZeroVector, MMBaseOffset() + i * 16);
  }
}

void OpDispatchBuilder::DefaultSSEState() {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);
  for (uint32_t i = 0; i < NumRegs; ++i) {
    StoreXMMRegister(i, ZeroVector);
  }
}

void OpDispatchBuilder::DefaultAVXState() {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  for (uint32_t i = 0; i < NumRegs; i++) {
    Ref Reg = LoadXMMRegister(i);
    Ref Dst = _VMov(OpSize::i128Bit, Reg);
    StoreXMMRegister(i, Dst);
  }
}

Ref OpDispatchBuilder::PALIGNROpImpl(OpcodeArgs, const X86Tables::DecodedOperand& Src1, const X86Tables::DecodedOperand& Src2,
                                     const X86Tables::DecodedOperand& Imm, bool IsAVX) {
  // For the 256-bit case we handle it as pairs of 128-bit halves.
  const auto DstSize = OpSizeFromDst(Op);
  const auto SanitizedDstSize = std::min(DstSize, OpSize::i128Bit);
  const auto LaneBytes = IR::OpSizeToSize(SanitizedDstSize);

  const auto Is256Bit = DstSize == OpSize::i256Bit;
  const auto Index = Imm.Literal();

  Ref Src2Node = LoadSourceFPR(Op, Src2, Op->Flags);
  if (Index == 0) {
    if (IsAVX && !Is256Bit) {
      // 128-bit AVX needs to zero the upper bits.
      return _VMov(OpSize::i128Bit, Src2Node);
    } else {
      return Src2Node;
    }
  }
  Ref Src1Node = LoadSourceFPR(Op, Src1, Op->Flags);

  if (Index >= (LaneBytes * 2)) {
    // If the immediate is greater than both vectors combined then it zeroes the vector
    return LoadZeroVector(DstSize);
  }

  if (Index == LaneBytes) {
    if (IsAVX && !Is256Bit) {
      return _VMov(OpSize::i128Bit, Src1Node);
    } else {
      return Src1Node;
    }
  }

  Ref Low = _VExtr(SanitizedDstSize, OpSize::i8Bit, Src1Node, Src2Node, Index);
  if (!Is256Bit) {
    return Low;
  }

  Ref HighSrc1 = _VDupElement(DstSize, OpSize::i128Bit, Src1Node, 1);
  Ref HighSrc2 = Index > LaneBytes ? HighSrc1 : _VDupElement(DstSize, OpSize::i128Bit, Src2Node, 1);
  Ref High = _VExtr(SanitizedDstSize, OpSize::i8Bit, HighSrc1, HighSrc2, Index);
  return _VInsElement(DstSize, OpSize::i128Bit, 1, 0, Low, High);
}

void OpDispatchBuilder::PAlignrOp(OpcodeArgs) {
  Ref Result = PALIGNROpImpl(Op, Op->Dest, Op->Src[0], Op->Src[1], false);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPALIGNROp(OpcodeArgs) {
  Ref Result = PALIGNROpImpl(Op, Op->Src[0], Op->Src[1], Op->Src[2], true);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::UCOMISxOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = Op->Src[0].IsGPR() ? OpSize::i128Bit : ElementSize;
  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Op->Dest, OpSize::i128Bit, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);

  Comiss(ElementSize, Src1, Src2);
}

void OpDispatchBuilder::LDMXCSR(OpcodeArgs) {
  Ref Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, OpSize::i32Bit, Op->Flags);
  RestoreMXCSRState(Dest);
}

void OpDispatchBuilder::STMXCSR(OpcodeArgs) {
  StoreResultGPR_WithOpSize(Op, Op->Dest, GetMXCSR(), OpSize::i32Bit);
}

void OpDispatchBuilder::PACKUSOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const auto Size = OpSizeFromSrc(Op);
  Ref Result;
  if (Size == OpSize::i128Bit && GetCanonicalMaskWidth(Src) >= ElementSize) {
    // Signed 0 and -1 both saturate to unsigned zero. SQXTUN clears the upper half.
    Result = GetCanonicalMaskWidth(Dest) >= ElementSize ? LoadZeroVector(Size) : _VSQXTUN(Size, ElementSize, Dest);
  } else {
    Result = _VSQXTUNPair(Size, ElementSize, Dest, Src);
  }

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPACKUSOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  if (Is256Bit) {
    Ref Low = _VSQXTUN(DstSize, ElementSize, Src1);
    Ref High = Src1 == Src2 ? Low : _VSQXTUN(DstSize, ElementSize, Src2);
    StoreResultFPR(Op, _VZip(DstSize, OpSize::i64Bit, Low, High));
    return;
  }

  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Result;
  if (SrcSize == OpSize::i128Bit && GetCanonicalMaskWidth(Src2) >= ElementSize) {
    // Signed 0 and -1 both saturate to unsigned zero. SQXTUN clears the upper half.
    Result = GetCanonicalMaskWidth(Src1) >= ElementSize ? LoadZeroVector(SrcSize) : _VSQXTUN(SrcSize, ElementSize, Src1);
  } else {
    Result = _VSQXTUNPair(SrcSize, ElementSize, Src1, Src2);
  }
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PACKSSOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  const auto Size = OpSizeFromSrc(Op);
  Ref Result;
  if (Size == OpSize::i128Bit && GetCanonicalMaskWidth(Src) >= ElementSize && GetCanonicalMaskWidth(Dest) >= ElementSize) {
    // Signed narrowing preserves 0 and -1. Take the low half of each lane in one instruction.
    Result = _VUnZip(Size, ElementSize >> 1, Dest, Src);
  } else if (Size == OpSize::i128Bit && IsVectorKnownZero(Src)) {
    Result = _VSQXTN(Size, ElementSize, Dest);
  } else {
    Result = _VSQXTNPair(Size, ElementSize, Dest, Src);
  }

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPACKSSOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  if (Is256Bit) {
    Ref Low = _VSQXTN(DstSize, ElementSize, Src1);
    Ref High = Src1 == Src2 ? Low : _VSQXTN(DstSize, ElementSize, Src2);
    StoreResultFPR(Op, _VZip(DstSize, OpSize::i64Bit, Low, High));
    return;
  }

  Ref Result = _VSQXTNPair(OpSizeFromSrc(Op), ElementSize, Src1, Src2);
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PMULLOpImpl(OpSize Size, IR::OpSize ElementSize, bool Signed, Ref Src1, Ref Src2) {
  if (IsVectorKnownZero(Src1) || IsVectorKnownZero(Src2)) {
    return LoadZeroVector(Size == OpSize::i64Bit ? OpSize::i128Bit : Size);
  }

  if (Size == OpSize::i64Bit) {
    if (Signed) {
      return _VSMull(OpSize::i128Bit, ElementSize, Src1, Src2);
    } else {
      return _VUMull(OpSize::i128Bit, ElementSize, Src1, Src2);
    }
  } else {
    auto InsSrc1 = _VUnZip(Size, ElementSize, Src1, Src1);
    auto InsSrc2 = Src1 == Src2 ? InsSrc1 : _VUnZip(Size, ElementSize, Src2, Src2);

    if (Signed) {
      return _VSMull(Size, ElementSize, InsSrc1, InsSrc2);
    } else {
      return _VUMull(Size, ElementSize, InsSrc1, InsSrc2);
    }
  }
}

void OpDispatchBuilder::PMULLOp(OpcodeArgs, IR::OpSize ElementSize, bool Signed) {
  const bool SelfOp = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = SelfOp ? Src1 : LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Res = PMULLOpImpl(OpSizeFromSrc(Op), ElementSize, Signed, Src1, Src2);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Res);
}

void OpDispatchBuilder::VPMULLOp(OpcodeArgs, IR::OpSize ElementSize, bool Signed) {
  const bool SelfOp = Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = SelfOp ? Src1 : LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = PMULLOpImpl(OpSizeFromSrc(Op), ElementSize, Signed, Src1, Src2);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::MOVQ2DQ(OpcodeArgs, bool ToXMM) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  // This instruction is a bit special in that if the source is MMX then it zexts to 128bit
  if (ToXMM) {
    // The value of an MMX register written earlier in the block can have anything in its upper 64 bits, so clear them here.
    Src = _VMov(OpSize::i64Bit, Src);
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
  } else {
    // This is simple, just store the result
    StoreResultFPR(Op, Src);
  }
}

Ref OpDispatchBuilder::ADDSUBPOpImpl(OpSize Size, IR::OpSize ElementSize, Ref Src1, Ref Src2) {
  if (CTX->HostFeatures.SupportsFCMA) {
    if (ElementSize == OpSize::i32Bit) {
      auto Swizzle = _VRev64(Size, OpSize::i32Bit, Src2);
      return _VFCADD(Size, ElementSize, Src1, Swizzle, 90);
    } else if (Size == OpSize::i256Bit) {
      // SVE EXT would rotate across the 128-bit lane boundary. Swap each pair of doubles independently.
      Ref Odd = _VTrn2(Size, ElementSize, Src2, Src2);
      Ref Swizzle = _VTrn(Size, ElementSize, Odd, Src2);
      return _VFCADD(Size, ElementSize, Src1, Swizzle, 90);
    } else {
      auto Swizzle = _VExtr(Size, OpSize::i8Bit, Src2, Src2, 8);
      return _VFCADD(Size, ElementSize, Src1, Swizzle, 90);
    }
  } else {
    auto ConstantEOR =
      LoadAndCacheNamedVectorConstant(Size, ElementSize == OpSize::i32Bit ? NAMED_VECTOR_PADDSUBPS_INVERT : NAMED_VECTOR_PADDSUBPD_INVERT);
    auto InvertedSource = _VXor(Size, Src2, ConstantEOR);
    return _VFAdd(Size, ElementSize, Src1, InvertedSource);
  }
}

void OpDispatchBuilder::ADDSUBPOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = ADDSUBPOpImpl(OpSizeFromSrc(Op), ElementSize, Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VADDSUBPOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = ADDSUBPOpImpl(OpSizeFromSrc(Op), ElementSize, Src1, Src2);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PFNACCOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  auto DestUnzip = _VUnZip(Size, OpSize::i32Bit, Dest, Src);
  auto SrcUnzip = _VUnZip2(Size, OpSize::i32Bit, Dest, Src);
  auto Result = _VFSub(Size, OpSize::i32Bit, DestUnzip, SrcUnzip);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PFPNACCOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref ResAdd {};
  Ref ResSub {};
  auto UpperSubDest = _VDupElement(Size, OpSize::i32Bit, Dest, 1);

  ResSub = _VFSub(OpSize::i32Bit, OpSize::i32Bit, Dest, UpperSubDest);
  ResAdd = _VFAddP(Size, OpSize::i32Bit, Src, Src);

  auto Result = _VInsElement(OpSize::i64Bit, OpSize::i32Bit, 1, 0, ResSub, ResAdd);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PSWAPDOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  auto Result = _VRev64(Size, OpSize::i32Bit, Src);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PI2FWOp(OpcodeArgs) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  const auto Size = OpSizeFromDst(Op);

  // We now need to transpose the lower 16-bits of each element together
  // Only needing to move the upper element down in this case
  Src = _VUnZip(Size, OpSize::i16Bit, Src, Src);

  // Now we need to sign extend the 16bit value to 32-bit
  Src = _VSXTL(Size, OpSize::i16Bit, Src);

  // int32_t to float
  Src = _Vector_SToF(Size, OpSize::i32Bit, Src);

  StoreResultFPR_WithOpSize(Op, Op->Dest, Src, Size);
}

void OpDispatchBuilder::PF2IWOp(OpcodeArgs) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  const auto Size = OpSizeFromDst(Op);

  // Float to int32_t
  Src = _Vector_FToZS(Size, OpSize::i32Bit, Src);

  // Truncate the 32-bit integers to 16-bit
  // Saturate values outside the 16-bit range to smallest and largest 16-bit values
  Src = _VSQXTN(Size, OpSize::i32Bit, Src);

  // Now we need to sign extend the 16bit value to 32-bit
  Src = _VSXTL(Size, OpSize::i16Bit, Src);
  StoreResultFPR_WithOpSize(Op, Op->Dest, Src, Size);
}

void OpDispatchBuilder::PF2IDOp(OpcodeArgs) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  const auto Size = OpSizeFromDst(Op);

  Src = _Vector_FToZS(Size, OpSize::i32Bit, Src);

  StoreResultFPR_WithOpSize(Op, Op->Dest, Src, Size);
}

void OpDispatchBuilder::PMULHRWOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref Res {};

  // Implementation is more efficient for 8byte registers
  // Multiplies 4 16bit values in to 4 32bit values
  Res = _VSMull(Size << 1, OpSize::i16Bit, Dest, Src);

  // Load 0x0000_8000 in to each 32-bit element.
  Ref VConstant = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0x80, 8);

  Res = _VAdd(Size << 1, OpSize::i32Bit, Res, VConstant);

  // Now shift and narrow to convert 32-bit values to 16bit, storing the top 16bits
  Res = _VUShrNI(Size << 1, OpSize::i32Bit, Res, 16);

  StoreResultFPR(Op, Res);
}

void OpDispatchBuilder::VPFCMPOp(OpcodeArgs, uint8_t CompType) {
  const auto Size = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Dest = LoadSourceFPR_WithOpSize(Op, Op->Dest, OpSizeFromDst(Op), Op->Flags);

  Ref Result {};
  // This maps 1:1 to an AArch64 NEON Op
  // auto ALUOp = _VCMPGT(Size, 4, Dest, Src);
  switch (CompType) {
  case 0x00: // EQ
    Result = _VFCMPEQ(Size, OpSize::i32Bit, Dest, Src);
    break;
  case 0x01: // GE(Swapped operand)
    Result = _VFCMPLE(Size, OpSize::i32Bit, Src, Dest);
    break;
  case 0x02: // GT
    Result = _VFCMPGT(Size, OpSize::i32Bit, Dest, Src);
    break;
  default: LOGMAN_MSG_A_FMT("Unknown Comparison type: {}", CompType); break;
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PMADDWDOpImpl(IR::OpSize Size, Ref Src1, Ref Src2) {
  if (Size == OpSize::i128Bit) {
    if (IsVectorKnownZero(Src1) || IsVectorKnownZero(Src2)) {
      return LoadZeroVector(Size);
    }
    // A word splat of +1 is a horizontal sum. Only follow a reload of the
    // current XMM value, never the definition of a subsequently reused register.
    const auto IsOne = [&](Ref Value) {
      const auto* H = GetOpHeader(WrapNode(Value));
      if (H->Op == OP_LOADREGISTER) {
        const auto* Load = H->C<IROp_LoadRegister>();
        if (Load->Class != RegClass::FPR || Load->Reg >= 16) {
          return false;
        }
        const auto Index = FPR0Index + Load->Reg;
        if (RegCache.Value[Index] != Value || !RegCache.LastDef[Index]) {
          return false;
        }
        H = GetOpHeader(WrapNode(RegCache.LastDef[Index]));
      }
      if (H->Op != OP_VECTORIMM || H->Size != OpSize::i128Bit || H->ElementSize != OpSize::i16Bit) {
        return false;
      }
      const auto* Imm = H->C<IROp_VectorImm>();
      return Imm->Immediate == 1 && !Imm->ShiftAmount && !Imm->Do64BitExpansion;
    };
    if (IsOne(Src2)) {
      return _VSAddLP(Size, OpSize::i16Bit, Src1);
    }
    if (IsOne(Src1)) {
      return _VSAddLP(Size, OpSize::i16Bit, Src2);
    }
    const bool NegateFirst = IsVectorKnownAllOnes(Src2);
    if (NegateFirst || IsVectorKnownAllOnes(Src1)) {
      // Widen before negating so a pair of INT16_MIN values gives +65536.
      return _VNeg(Size, OpSize::i32Bit, _VSAddLP(Size, OpSize::i16Bit, NegateFirst ? Src1 : Src2));
    }
  }

  // This is a pretty curious operation
  // Does two MADD operations across 4 16bit signed integers and accumulates to 32bit integers in the destination
  //
  // x86 PMADDWD: xmm1, xmm2
  //              xmm1[31:0]  = (xmm1[15:0] * xmm2[15:0]) + (xmm1[31:16] * xmm2[31:16])
  //              xmm1[63:32] = (xmm1[47:32] * xmm2[47:32]) + (xmm1[63:48] * xmm2[63:48])
  //              etc.. for larger registers

  if (Size == OpSize::i64Bit) {
    // MMX widens 4x i16 into 4x i32 (128-bit) and pairwise-adds into the lower 2x i32 lanes.
    // Keep both ops at i128Bit so spills/evictions preserve all four products and both 32-bit results.
    auto MullResult = _VSMull(OpSize::i128Bit, OpSize::i16Bit, Src1, Src2);
    return _VAddP(OpSize::i128Bit, OpSize::i32Bit, MullResult, MullResult);
  }

  if (Size == OpSize::i256Bit) {
    // SVE256 lacks a direct pairwise-add-after-widening-mul; two 128-bit AdvSIMD halves and a merge
    // emit 10 instructions (9 for Src1 == Src2) vs 11 for the SVE256 unpack/zip sequence.
    auto HalfMadd = [&](Ref A, Ref B) -> Ref {
      auto Lower = _VSMull(OpSize::i128Bit, OpSize::i16Bit, A, B);
      auto Upper = _VSMull2(OpSize::i128Bit, OpSize::i16Bit, A, B);
      return _VAddP(OpSize::i128Bit, OpSize::i32Bit, Lower, Upper);
    };
    auto High1 = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src1, 1);
    auto High2 = Src1 == Src2 ? High1 : _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src2, 1);
    auto Low = HalfMadd(Src1, Src2);
    auto High = HalfMadd(High1, High2);
    return _VInsElement(OpSize::i256Bit, OpSize::i128Bit, 1, 0, Low, High);
  }

  auto Lower = _VSMull(Size, OpSize::i16Bit, Src1, Src2);
  auto Upper = _VSMull2(Size, OpSize::i16Bit, Src1, Src2);

  // [15:0 ] + [31:16], [32:47 ] + [63:48  ], [79:64] + [95:80], [111:96] + [127:112]
  return _VAddP(Size, OpSize::i32Bit, Lower, Upper);
}

bool OpDispatchBuilder::RemoveOverwrittenStore(Ref Value, int32_t XMM) {
  if (Value->GetUses() != 1) {
    return false;
  }

  constexpr uint32_t MaxNodes = 128;
  const Ref End = GetWriteCursor();
  Ref Store {};
  Ref Node = Value;
  for (uint32_t i = 0; Node != End; ++i) {
    if (i == MaxNodes || Node->Header.Next.IsInvalid()) {
      return false;
    }
    Node = UnwrapNode(Node->Header.Next);
    const auto* Header = GetOpHeader(WrapNode(Node));

    switch (Header->Op) {
    // These are marked as having side effects, but they don't emit code.
    case OP_GUESTOPCODE:
    case OP_INLINECONSTANT: break;
    case OP_STOREREGISTER:
      if (Node->Reg == PhysicalRegister(RegClass::FPRFixed, XMM).Raw) {
        if (Header->C<IR::IROp_StoreRegister>()->Value != WrapNode(Value)) {
          return false;
        }
        Store = Node;
      }
      break;
    case OP_LOADREGISTER: {
      // The number of uses doesn't matter. The register cache can hold the load as the upper half of a YMM register or as an MMX register,
      // and it only stores those at the end of the block.
      const auto* Load = Header->C<IR::IROp_LoadRegister>();
      if (Store && Load->Class == RegClass::FPR && Load->Reg == static_cast<uint32_t>(XMM)) {
        return false;
      }
      break;
    }
    // These read guest memory, so a signal frame could show the register.
    case OP_VBROADCASTFROMMEM:
    case OP_LOADMEMX87SVEOPTPREDICATE: return false;
    default:
      if (IR::HasSideEffects(Header->Op)) {
        return false;
      }
      break;
    }
  }

  if (!Store) {
    return false;
  }
  if (Store == End) {
    SetWriteCursor(UnwrapNode(Store->Header.Previous));
  }
  Remove(Store);
  return true;
}

bool OpDispatchBuilder::HasManyDotProducts(OpcodeArgs, int32_t Bytes, int32_t Words, uint32_t HasProducts) const {
  // An inlined function isn't part of the guest block.
  if (GuestBlock.empty() || Op < &GuestBlock.front() || Op > &GuestBlock.back()) {
    return false;
  }

  // The check takes about as long as it saves in two uses.
  constexpr uint32_t MinUses = 3;
  constexpr size_t MaxDistance = 256;
  const auto XMM = [](const X86Tables::DecodedOperand& Operand) {
    return VectorOperandIndex(Operand) - FPR0Index;
  };
  const auto Following = GuestBlock.subspan(Op - &GuestBlock.front());
  uint32_t Uses {};
  for (const auto& Inst : Following.first(std::min(Following.size(), MaxDistance))) {
    if (!Inst.TableInfo) {
      continue;
    }
    const auto Handler = Inst.TableInfo->OpcodeDispatcher.OpDispatch;
    const bool IsVEX = Handler == &OpDispatchBuilder::AVX128_VPMADDWD || Handler == &OpDispatchBuilder::AVX128_VPMADDUBSW;
    const int32_t Dest = XMM(Inst.Dest);
    const int32_t Src1 = IsVEX ? XMM(Inst.Src[0]) : Dest;
    const int32_t Src2 = XMM(Inst.Src[IsVEX ? 1 : 0]);

    bool WritesProducts = false;
    if (Handler == &OpDispatchBuilder::PMADDWD || Handler == &OpDispatchBuilder::AVX128_VPMADDWD) {
      const int32_t Products = Src2 == Words ? Src1 : Src1 == Words ? Src2 : -1;
      if (Products >= 0 && Products == Dest && ((HasProducts >> Products) & 1) != 0 && ++Uses == MinUses) {
        return true;
      }
    } else if (Handler == &OpDispatchBuilder::PMADDUBSW || Handler == &OpDispatchBuilder::AVX128_VPMADDUBSW) {
      WritesProducts = Src2 == Bytes;
    }

    if (Dest >= 0) {
      if (Dest == Bytes || Dest == Words) {
        return false;
      }
      HasProducts = (HasProducts & ~(1U << Dest)) | (uint32_t(WritesProducts) << Dest);
    }
  }
  return false;
}

OpDispatchBuilder::ProductOperands OpDispatchBuilder::GetProductOperands(Ref ProductSum) {
  if (Ref Even = GetArgIfOp(ProductSum, OP_VMADDUBS, 1)) {
    return {.Vector = GetArgIfOp(ProductSum, OP_VMADDUBS, 0), .Bytes = Even, .Part = VectorPart::EvenS8Extended};
  }
  Ref Odd = GetArgIfOp(ProductSum, OP_VSQRDMLAH, 2);
  return {.Vector = GetArgIfOp(GetArgIfOp(Odd, OP_VMUL, 0), OP_VUSHRI, 0), .Bytes = GetArgIfOp(Odd, OP_VMUL, 1), .Part = VectorPart::OddS8};
}

bool OpDispatchBuilder::PMADDWDAsDotProduct(OpcodeArgs, const X86Tables::DecodedOperand& Products, const X86Tables::DecodedOperand& Words,
                                            bool Is256Bit, RefPair* Result) {
  const int32_t ProductsIndex = VectorOperandIndex(Products);
  const int32_t WordsIndex = VectorOperandIndex(Words);
  if (!CTX->HostFeatures.SupportsI8MM || WordsIndex < 0 || WordsIndex == ProductsIndex || VectorOperandIndex(Op->Dest) != ProductsIndex ||
      !FindVectorPart(ProductsIndex, VectorPart::ProductSum)) {
    return false;
  }

  constexpr int32_t HighOffset = AVXHigh0Index - FPR0Index;
  const uint32_t Halves = Is256Bit ? 2 : 1;

  // The upper half of the result of PMADDUBSW is only stored at the end of the block, so it has no uses yet unless an instruction read it.
  std::array<ProductOperands, 2> Operands {};
  for (uint32_t i = 0; i < Halves; ++i) {
    Ref ProductSum = FindVectorPart(ProductsIndex + i * HighOffset, VectorPart::ProductSum);
    Operands[i] = GetProductOperands(ProductSum);
    if (!Operands[i].Vector || !Operands[i].Bytes || (i == 1 && ProductSum->GetUses() != 0)) {
      return false;
    }
  }
  // The register with the signed bytes must not have changed since.
  const auto IsBytes = [&](const ProductOperands& Product, int32_t Index) {
    return Product.Bytes && FindVectorPart(Index, Product.Part) == Product.Bytes;
  };
  int32_t BytesIndex = FPR0Index;
  while (!IsBytes(Operands[0], BytesIndex) || (Is256Bit && !IsBytes(Operands[1], BytesIndex + HighOffset))) {
    if (++BytesIndex > FPR15Index) {
      return false;
    }
  }

  // Once per block and register, check if a pair of products could saturate and if all words are one.
  const auto IsMissing = [&](int32_t Index, uint32_t Half, VectorPart Part) {
    return Half < Halves && !FindVectorPart(Index + Half * HighOffset, Part);
  };
  const std::array<bool, 2> CheckWords {IsMissing(WordsIndex, 0, VectorPart::NotOnes), IsMissing(WordsIndex, 1, VectorPart::NotOnes)};
  if (IsMissing(BytesIndex, 0, VectorPart::MaySaturate) || IsMissing(BytesIndex, 1, VectorPart::MaySaturate) || CheckWords[0] || CheckWords[1]) {
    uint32_t HasProducts {};
    for (int32_t Index = FPR0Index; Index <= FPR15Index; ++Index) {
      HasProducts |= uint32_t(IsBytes(GetProductOperands(FindVectorPart(Index, VectorPart::ProductSum)), BytesIndex)) << (Index - FPR0Index);
    }
    if (!HasManyDotProducts(Op, BytesIndex - FPR0Index, WordsIndex - FPR0Index, HasProducts)) {
      return false;
    }
  }

  // Nothing is emitted before this, and it is the last condition.
  if (!RemoveOverwrittenStore(FindVectorPart(ProductsIndex, VectorPart::ProductSum), ProductsIndex - FPR0Index)) {
    return false;
  }

  CheckPMADDUBSWSaturation(BytesIndex, Is256Bit);

  const auto Size = OpSize::i128Bit;
  const auto Load = [&](int32_t Index, uint32_t Half) {
    return AVX128_LoadXMMRegister(Index - FPR0Index, Half != 0);
  };
  if (CheckWords[0] || CheckWords[1]) {
    Ref Ones = _VectorImm(Size, OpSize::i16Bit, 1);
    Ref Difference {};
    for (uint32_t i = 0; i < Halves; ++i) {
      if (CheckWords[i]) {
        Ref Half = _VXor(Size, Load(WordsIndex, i), Ones);
        Difference = Difference ? _VOr(Size, Difference, Half) : Half;
      }
    }
    Ref NotOnes = _VExtractToGPR(Size, OpSize::i32Bit, _VUMaxV(Size, OpSize::i32Bit, Difference), 0);
    for (uint32_t i = 0; i < Halves; ++i) {
      if (CheckWords[i]) {
        SetVectorPart(WordsIndex + i * HighOffset, VectorPart::NotOnes, NotOnes);
      }
    }
  }

  std::array<Ref, 2> Results {};
  for (uint32_t i = 0; i < Halves; ++i) {
    Ref MaySaturate = FindVectorPart(BytesIndex + i * HighOffset, VectorPart::MaySaturate);
    Ref NotOnes = FindVectorPart(WordsIndex + i * HighOffset, VectorPart::NotOnes);
    // Both halves of a YMM register and most instructions of a loop use the same pair of checks.
    if (DotProductCheck.MaySaturate != MaySaturate || DotProductCheck.NotOnes != NotOnes) {
      DotProductCheck = {MaySaturate, NotOnes, _Or(OpSize::i32Bit, MaySaturate, NotOnes)};
    }
    Results[i] = _VMAddUBSWD(Operands[i].Vector, Load(BytesIndex, i), Load(WordsIndex, i), DotProductCheck.Either);
  }
  *Result = {.Low = Results[0], .High = Results[1]};
  return true;
}

void OpDispatchBuilder::PMADDWD(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  RefPair DotProduct {};
  if (Size == OpSize::i128Bit && PMADDWDAsDotProduct(Op, Op->Dest, Op->Src[0], false, &DotProduct)) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, DotProduct.Low);
    return;
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref Result = PMADDWDOpImpl(Size, Src1, Src2);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPMADDWDOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = PMADDWDOpImpl(Size, Src1, Src2);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::CheckPMADDUBSWSaturation(int32_t LowIndex, bool CheckHigh) {
  constexpr int32_t HighOffset = AVXHigh0Index - FPR0Index;
  const auto Size = OpSize::i128Bit;
  const std::array<bool, 2> Needed {!FindVectorPart(LowIndex, VectorPart::MaySaturate),
                                    CheckHigh && !FindVectorPart(LowIndex + HighOffset, VectorPart::MaySaturate)};

  // A pair can't saturate if the sum of its magnitudes is at most 128, as 255 * 128 < 32768. No sum is above 256.
  Ref Sums {};
  for (uint32_t i = 0; i < Needed.size(); ++i) {
    if (Needed[i]) {
      Ref Half = _VUAddLP(Size, OpSize::i8Bit, _VAbs(Size, OpSize::i8Bit, AVX128_LoadXMMRegister(LowIndex - FPR0Index, i != 0)));
      Sums = Sums ? _VUMax(Size, OpSize::i16Bit, Sums, Half) : Half;
    }
  }
  if (!Sums) {
    return;
  }
  Ref MaxSum = _VExtractToGPR(Size, OpSize::i16Bit, _VUMaxV(Size, OpSize::i16Bit, Sums), 0);
  Ref MaySaturate = _Lshr(OpSize::i32Bit, Add(OpSize::i32Bit, MaxSum, 127), Constant(8));
  for (uint32_t i = 0; i < Needed.size(); ++i) {
    if (Needed[i]) {
      SetVectorPart(LowIndex + i * HighOffset, VectorPart::MaySaturate, MaySaturate);
    }
  }
}

void OpDispatchBuilder::CheckPMADDUBSWCoefficients(OpcodeArgs, const X86Tables::DecodedOperand& Coefficients, bool Is256Bit) {
  const int32_t LowIndex = VectorOperandIndex(Coefficients);
  if (LowIndex < 0 || (FindVectorPart(LowIndex, VectorPart::MaySaturate) &&
                       (!Is256Bit || FindVectorPart(VectorOperandIndex(Coefficients, true), VectorPart::MaySaturate)))) {
    return;
  }

  // An inlined function isn't part of the guest block.
  if (GuestBlock.empty() || Op < &GuestBlock.front() || Op > &GuestBlock.back()) {
    return;
  }

  // The check and the split take about as long as they save in three uses. So look for at least four before the next write.
  constexpr uint32_t MinUses = 4;
  constexpr size_t MaxDistance = 256;
  const auto IsCoefficients = [&](const X86Tables::DecodedOperand& Operand) {
    return Operand.IsGPR() && Operand.Data.GPR.GPR == Coefficients.Data.GPR.GPR;
  };
  const size_t CoefficientsSrc = &Coefficients - Op->Src;
  const auto Following = GuestBlock.subspan(Op - &GuestBlock.front());
  uint32_t Uses {};
  for (const auto& Inst : Following.first(std::min(Following.size(), MaxDistance))) {
    if (Inst.TableInfo == Op->TableInfo && IsCoefficients(Inst.Src[CoefficientsSrc])) {
      ++Uses;
    }
    if (Uses == MinUses || IsCoefficients(Inst.Dest)) {
      break;
    }
  }
  if (Uses == MinUses) {
    CheckPMADDUBSWSaturation(LowIndex, Is256Bit);
  }
}

Ref OpDispatchBuilder::PMADDUBSWOpImpl(IR::OpSize Size, Ref Src1, Ref Src2, int32_t Src1Index, int32_t Src2Index) {
  if (Size == OpSize::i64Bit) {
    const auto MultSize = Size << 1;
    // 64bit is more efficient

    // Src1 is unsigned
    auto Src1_16b = _VUXTL(MultSize, OpSize::i8Bit, Src1); // [7:0 ], [15:8], [23:16], [31:24], [39:32], [47:40], [55:48], [63:56]

    // Src2 is signed
    auto Src2_16b = _VSXTL(MultSize, OpSize::i8Bit, Src2); // [7:0 ], [15:8], [23:16], [31:24], [39:32], [47:40], [55:48], [63:56]

    auto ResMul_L = _VSMull(MultSize, OpSize::i16Bit, Src1_16b, Src2_16b);
    auto ResMul_H = _VSMull2(MultSize, OpSize::i16Bit, Src1_16b, Src2_16b);

    // Now add pairwise across the vector
    auto ResAdd = _VAddP(MultSize, OpSize::i32Bit, ResMul_L, ResMul_H);

    // Add saturate back down to 16bit
    return _VSQXTN(MultSize, OpSize::i32Bit, ResAdd);
  }

  if (Size == OpSize::i128Bit) {
    if (IsVectorKnownZero(Src1) || IsVectorKnownZero(Src2)) {
      return LoadZeroVector(Size);
    }

    // Src1 is unsigned and Src2 signed. Multiply the odd and the even bytes on their own. Then both products are already in the
    // 16-bit lane that the saturating add needs, and no unzip is necessary.
    const auto Half = OpSize::i16Bit;

    if (Ref MaySaturate = FindVectorPart(Src2Index, VectorPart::MaySaturate)) {
      const auto Shifted = [&] {
        return GetVectorPart(Src2Index, VectorPart::EvenS8, [&] { return _VShlI(Size, Half, Src2, 8); });
      };
      Ref Even = GetVectorPart(Src2Index, VectorPart::EvenS8Extended, [&] { return _VSShrI(Size, Half, Shifted(), 8); });
      Ref OddMinusEven =
        GetVectorPart(Src2Index, VectorPart::OddMinusEvenS8, [&] { return _VSub(Size, Half, _VSShrI(Size, Half, Src2, 8), Shifted()); });
      return _VMAddUBS(Src1, Even, OddMinusEven, MaySaturate);
    }

    Ref OddU8 = GetVectorPart(Src1Index, VectorPart::OddU8, [&] { return _VUShrI(Size, Half, Src1, 8); });
    Ref OddS8 = GetVectorPart(Src2Index, VectorPart::OddS8, [&] { return _VSShrI(Size, Half, Src2, 8); });
    Ref EvenU8 = GetVectorPart(Src1Index, VectorPart::EvenU8, [&] { return _VUShrI(Size, Half, _VShlI(Size, Half, Src1, 8), 1); });
    Ref EvenS8 = GetVectorPart(Src2Index, VectorPart::EvenS8, [&] { return _VShlI(Size, Half, Src2, 8); });

    // SQDMULH and SQRDMLAH use (2 * x * y) >> 16. With x = u8 << 7 and y = s8 << 8 that is u8 * s8 exactly, and rounding changes
    // nothing. It can't saturate, because x is never negative.
    Ref Odd = _VMul(Size, Half, OddU8, OddS8);
    if (CTX->HostFeatures.SupportsRDM) {
      return _VSQRDMLAH(Half, EvenU8, EvenS8, Odd);
    }
    return _VSQAdd(Size, Half, _VSQDMulH(Size, Half, EvenU8, EvenS8), Odd);
  }

  // Src1 is unsigned
  auto Src1_16b_L = _VUXTL(Size, OpSize::i8Bit, Src1); // [7:0 ], [15:8], [23:16], [31:24], [39:32], [47:40], [55:48], [63:56]
  auto Src2_16b_L = _VSXTL(Size, OpSize::i8Bit, Src2); // [7:0 ], [15:8], [23:16], [31:24], [39:32], [47:40], [55:48], [63:56]
  auto ResMul_L = _VMul(Size, OpSize::i16Bit, Src1_16b_L, Src2_16b_L);

  // Src2 is signed
  auto Src1_16b_H = _VUXTL2(Size, OpSize::i8Bit, Src1); // Offset to +64bits [7:0 ], [15:8], [23:16], [31:24], [39:32], [47:40], [55:48], [63:56]
  auto Src2_16b_H = _VSXTL2(Size, OpSize::i8Bit, Src2); // Offset to +64bits [7:0 ], [15:8], [23:16], [31:24], [39:32], [47:40], [55:48], [63:56]
  auto ResMul_L_H = _VMul(Size, OpSize::i16Bit, Src1_16b_H, Src2_16b_H);

  auto TmpZip1 = _VUnZip(Size, OpSize::i16Bit, ResMul_L, ResMul_L_H);
  auto TmpZip2 = _VUnZip2(Size, OpSize::i16Bit, ResMul_L, ResMul_L_H);

  return _VSQAdd(Size, OpSize::i16Bit, TmpZip1, TmpZip2);
}

void OpDispatchBuilder::PMADDUBSW(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  if (Size == OpSize::i128Bit) {
    CheckPMADDUBSWCoefficients(Op, Op->Src[0], false);
  }
  Ref Result = PMADDUBSWOpImpl(Size, Src1, Src2, VectorOperandIndex(Op->Dest), VectorOperandIndex(Op->Src[0]));
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
  SetProductSum(Op->Dest, false);
}

void OpDispatchBuilder::VPMADDUBSWOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = PMADDUBSWOpImpl(Size, Src1, Src2, VectorOperandIndex(Op->Src[0]), VectorOperandIndex(Op->Src[1]));
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::VPDPBUSDOpImpl(IR::OpSize Size, Ref Acc, Ref Src1, Ref Src2, bool Saturating) {
  // Does four 8-bit unsigned * signed byte multiplies per 32-bit element, sums them and accumulates in to the destination

  if (CTX->HostFeatures.SupportsI8MM) {
    // The I8MM extension maps onto VPDP* almost directly.
    if (!Saturating) {
      return _VUSDot(Size, Acc, Src1, Src2);
    }

    auto DotProduct = _VUSDot(Size, LoadZeroVector(Size), Src1, Src2);
    return _VSQAdd(Size, OpSize::i32Bit, Acc, DotProduct);
  }

  if (CTX->HostFeatures.SupportsDotProd) {
    // VSDOT takes signed bytes, so bias unsigned Src1 by -128 via XOR 0x80.
    auto SignBit = _VectorImm(Size, OpSize::i8Bit, 0x80);
    auto Src1Signed = _VXor(Size, Src1, SignBit);

    if (Saturating) {
      // Reuse SignBit (-128 as s8): sum(u * s) = sum(u' * s) - sdot(0, s, -128).
      // Eliminates the 0x40 constant and cuts 3 sdot -> 2 sdot; |NegCorr| <= 65536 and |DotProduct| <= 130560
      // are strictly overflow-free in signed i32 before saturating accumulation into Acc.
      auto NegCorr = _VSDot(Size, LoadZeroVector(Size), Src2, SignBit);
      auto PosCorr = _VNeg(Size, OpSize::i32Bit, NegCorr);
      auto DotProduct = _VSDot(Size, PosCorr, Src1Signed, Src2);
      return _VSQAdd(Size, OpSize::i32Bit, Acc, DotProduct);
    }

    // Non-saturating accumulates directly into Acc in-place (6 insns vs 7 with separate VSub).
    auto SixtyFour = _VectorImm(Size, OpSize::i8Bit, 0x40);
    auto DotProduct = _VSDot(Size, Acc, Src1Signed, Src2);
    DotProduct = _VSDot(Size, DotProduct, Src2, SixtyFour);
    return _VSDot(Size, DotProduct, Src2, SixtyFour);
  }

  // Naive software implementation.
  auto Even = _VUnZip(Size, OpSize::i16Bit, Src1, Src2);
  auto Even1_16b = _VUXTL(Size, OpSize::i8Bit, Even);
  auto Even2_16b = _VSXTL2(Size, OpSize::i8Bit, Even);
  auto ResMul_Even = _VMul(Size, OpSize::i16Bit, Even1_16b, Even2_16b);

  auto Odd = _VUnZip2(Size, OpSize::i16Bit, Src1, Src2);
  auto Odd1_16b = _VUXTL(Size, OpSize::i8Bit, Odd);
  auto Odd2_16b = _VSXTL2(Size, OpSize::i8Bit, Odd);
  auto ResMul_Odd = _VMul(Size, OpSize::i16Bit, Odd1_16b, Odd2_16b);

  if (Saturating) {
    auto DotProduct = _VSAdALP(Size, OpSize::i16Bit, _VSAddLP(Size, OpSize::i16Bit, ResMul_Even), ResMul_Odd);
    return _VSQAdd(Size, OpSize::i32Bit, Acc, DotProduct);
  }
  return _VSAdALP(Size, OpSize::i16Bit, _VSAdALP(Size, OpSize::i16Bit, Acc, ResMul_Even), ResMul_Odd);
}

Ref OpDispatchBuilder::VPDPWSSDOpImpl(IR::OpSize Size, Ref Acc, Ref Src1, Ref Src2, bool Saturating) {
  auto DotProduct = PMADDWDOpImpl(Size, Src1, Src2);
  if (!Saturating) {
    return _VAdd(Size, OpSize::i32Bit, Acc, DotProduct);
  }

  auto NegDotProduct = _VNeg(Size, OpSize::i32Bit, DotProduct);
  return _VSQSub(Size, OpSize::i32Bit, Acc, NegDotProduct);
}

void OpDispatchBuilder::VPDPBUSDOp(OpcodeArgs, bool Saturating) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Acc = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = VPDPBUSDOpImpl(Size, Acc, Src1, Src2, Saturating);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VPDPWSSDOp(OpcodeArgs, bool Saturating) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Acc = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = VPDPWSSDOpImpl(Size, Acc, Src1, Src2, Saturating);
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PMULHWOpImpl(OpcodeArgs, bool Signed, Ref Src1, Ref Src2) {
  const auto Size = OpSizeFromSrc(Op);
  if (Signed) {
    return _VSMulH(Size, OpSize::i16Bit, Src1, Src2);
  } else {
    return _VUMulH(Size, OpSize::i16Bit, Src1, Src2);
  }
}

void OpDispatchBuilder::PMULHW(OpcodeArgs, bool Signed) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PMULHWOpImpl(Op, Signed, Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPMULHWOp(OpcodeArgs, bool Signed) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  Ref Dest = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = PMULHWOpImpl(Op, Signed, Dest, Src);

  if (Is128Bit) {
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PMULHRSWOpImpl(OpSize Size, Ref Src1, Ref Src2) {
  if (Size == OpSize::i64Bit) {
    // Implementation is more efficient for 8byte registers
    Ref Res = _VSMull(Size << 1, OpSize::i16Bit, Src1, Src2);
    return _VRSHRN(Size << 1, OpSize::i32Bit, Res, 15);
  } else {
    Ref ResultLow = _VSMull(Size, OpSize::i16Bit, Src1, Src2);
    Ref ResultHigh = _VSMull2(Size, OpSize::i16Bit, Src1, Src2);
    return _VRSHRNPair(Size, OpSize::i32Bit, ResultLow, ResultHigh, 15);
  }
}

void OpDispatchBuilder::PMULHRSW(OpcodeArgs) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PMULHRSWOpImpl(OpSizeFromSrc(Op), Dest, Src);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPMULHRSWOp(OpcodeArgs) {
  Ref Dest = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = PMULHRSWOpImpl(OpSizeFromSrc(Op), Dest, Src);

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::HSUBPOpImpl(OpSize SrcSize, IR::OpSize ElementSize, Ref Src1, Ref Src2) {
  auto Even = _VUnZip(SrcSize, ElementSize, Src1, Src2);
  auto Odd = _VUnZip2(SrcSize, ElementSize, Src1, Src2);
  return _VFSub(SrcSize, ElementSize, Even, Odd);
}

void OpDispatchBuilder::HSUBP(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = HSUBPOpImpl(OpSizeFromSrc(Op), ElementSize, Src1, Src2);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VHSUBPOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = HSUBPOpImpl(OpSizeFromSrc(Op), ElementSize, Src1, Src2);
  if (Is256Bit) {
    Ref High = Src1 == Src2 ? Result : _VDupElement(DstSize, OpSize::i128Bit, Result, 1);
    Result = _VZip(DstSize, OpSize::i64Bit, Result, High);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PHSUBOpImpl(OpSize Size, Ref Src1, Ref Src2, IR::OpSize ElementSize) {
  auto Even = _VUnZip(Size, ElementSize, Src1, Src2);
  auto Odd = _VUnZip2(Size, ElementSize, Src1, Src2);
  return _VSub(Size, ElementSize, Even, Odd);
}

void OpDispatchBuilder::PHSUB(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PHSUBOpImpl(OpSizeFromSrc(Op), Src1, Src2, ElementSize);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPHSUBOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = PHSUBOpImpl(OpSizeFromSrc(Op), Src1, Src2, ElementSize);
  if (Is256Bit) {
    Ref High = Src1 == Src2 ? Result : _VDupElement(DstSize, OpSize::i128Bit, Result, 1);
    Result = _VZip(DstSize, OpSize::i64Bit, Result, High);
  }
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PHADDSOpImpl(OpSize Size, Ref Src1, Ref Src2) {
  const auto ElementSize = OpSize::i16Bit;

  auto Even = _VUnZip(Size, ElementSize, Src1, Src2);
  auto Odd = _VUnZip2(Size, ElementSize, Src1, Src2);

  // Saturate back down to the result
  return _VSQAdd(Size, ElementSize, Even, Odd);
}

void OpDispatchBuilder::PHADDS(OpcodeArgs) {
  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref Result = PHADDSOpImpl(OpSizeFromSrc(Op), Src1, Src2);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPHADDSWOp(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is256Bit = SrcSize == OpSize::i256Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = PHADDSOpImpl(OpSizeFromSrc(Op), Src1, Src2);
  if (Is256Bit) {
    Ref High = Src1 == Src2 ? Result : _VDupElement(SrcSize, OpSize::i128Bit, Result, 1);
    Result = _VZip(SrcSize, OpSize::i64Bit, Result, High);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PHSUBSOpImpl(OpSize Size, Ref Src1, Ref Src2) {
  const auto ElementSize = OpSize::i16Bit;

  auto Even = _VUnZip(Size, ElementSize, Src1, Src2);
  auto Odd = _VUnZip2(Size, ElementSize, Src1, Src2);

  // Saturate back down to the result
  return _VSQSub(Size, ElementSize, Even, Odd);
}

void OpDispatchBuilder::PHSUBS(OpcodeArgs) {
  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PHSUBSOpImpl(OpSizeFromSrc(Op), Src1, Src2);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPHSUBSWOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  Ref Result = PHSUBSOpImpl(OpSizeFromSrc(Op), Src1, Src2);

  if (Is256Bit) {
    Ref High = Src1 == Src2 ? Result : _VDupElement(DstSize, OpSize::i128Bit, Result, 1);
    Result = _VZip(DstSize, OpSize::i64Bit, Result, High);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::PSADBWOpImpl(IR::OpSize Size, Ref Src1, Ref Src2) {
  if (Src1 == Src2) {
    return LoadZeroVector(Size);
  }

  if (Size == OpSize::i64Bit) {
    auto Diff = _VUABDL(OpSize::i128Bit, OpSize::i8Bit, Src1, Src2);
    return _VAddV(OpSize::i128Bit, OpSize::i16Bit, Diff);
  }

  if (Size == OpSize::i128Bit) {
    const bool Src1Zero = IsVectorKnownZero(Src1);
    const bool Src2Zero = IsVectorKnownZero(Src2);
    if (Src1Zero || Src2Zero) {
      // |x - 0| == x for unsigned bytes: skip uabd and sum pairwise directly via 3x uaddlp.
      Ref NonZero = Src1Zero ? Src2 : Src1;
      Ref Sum16 = _VUAddLP(OpSize::i128Bit, OpSize::i8Bit, NonZero);
      Ref Sum32 = _VUAddLP(OpSize::i128Bit, OpSize::i16Bit, Sum16);
      return _VUAddLP(OpSize::i128Bit, OpSize::i32Bit, Sum32);
    }
  }

  return _VUSAD8(Size, Src1, Src2);
}

void OpDispatchBuilder::PSADBW(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  const bool SelfOp = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;

  if (SelfOp) {
    StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, LoadZeroVector(Size));
    return;
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = PSADBWOpImpl(Size, Src1, Src2);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VPSADBWOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  const bool SelfOp = Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;

  if (SelfOp) {
    StoreResultFPR(Op, LoadZeroVector(Size));
    return;
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = PSADBWOpImpl(Size, Src1, Src2);
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::ExtendVectorElementsImpl(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed) {
  const auto DstSize = OpSizeFromDst(Op);

  if (!Op->Src[0].IsGPR()) {
    if (Ref Fused = TryEmitExtendVectorMemLoad(Op, Op->Src[0], DstSize, ElementSize, DstElementSize, Signed)) {
      return Fused;
    }
  }

  const auto GetSrc = [&] {
    if (Op->Src[0].IsGPR()) {
      return LoadSourceFPR_WithOpSize(Op, Op->Src[0], DstSize, Op->Flags);
    } else {
      // For memory operands the 256-bit variant loads twice the size specified in the table.
      const auto Is256Bit = DstSize == OpSize::i256Bit;
      const auto SrcSize = OpSizeFromSrc(Op);
      const auto LoadSize = Is256Bit ? IR::SizeToOpSize(IR::OpSizeToSize(SrcSize) * 2) : SrcSize;

      return LoadSourceFPR_WithOpSize(Op, Op->Src[0], LoadSize, Op->Flags);
    }
  };

  Ref Src = GetSrc();
  Ref Result {Src};

  for (auto CurrentElementSize = ElementSize; CurrentElementSize != DstElementSize; CurrentElementSize = CurrentElementSize << 1) {
    if (Signed) {
      Result = _VSXTL(DstSize, CurrentElementSize, Result);
    } else {
      Result = _VUXTL(DstSize, CurrentElementSize, Result);
    }
  }

  return Result;
}

void OpDispatchBuilder::AVXExtendVectorElements(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed) {
  Ref Result = ExtendVectorElementsImpl(Op, ElementSize, DstElementSize, Signed);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::ExtendVectorElements(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed) {
  Ref Result = ExtendVectorElementsImpl(Op, ElementSize, DstElementSize, Signed);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

Ref OpDispatchBuilder::VectorRoundImpl(OpSize Size, IR::OpSize ElementSize, Ref Src, uint64_t Mode) {
  return _Vector_FToI(Size, ElementSize, Src, TranslateRoundType(Mode));
}

void OpDispatchBuilder::VectorRound(OpcodeArgs, IR::OpSize ElementSize) {
  // No need to zero extend the vector in the event we have a
  // scalar source, especially since it's only inserted into another vector.
  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);

  const uint64_t Mode = Op->Src[1].Literal();
  Src = VectorRoundImpl(OpSizeFromDst(Op), ElementSize, Src, Mode);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Src);
}

void OpDispatchBuilder::AVXVectorRound(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Mode = Op->Src[1].Literal();

  // No need to zero extend the vector in the event we have a
  // scalar source, especially since it's only inserted into another vector.
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  Ref Result = VectorRoundImpl(OpSizeFromDst(Op), ElementSize, Src, Mode);

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::VectorBlendImpl(OpSize Size, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint8_t Selector) {
  if (Src1 == Src2) {
    return Src1;
  }
  if (ElementSize == OpSize::i32Bit) {
    Selector &= 0b1111;
    switch (Selector) {
    case 0b0000:
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src1[127:96]
      // Copy
      return Src1;
    case 0b0001:
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src1[127:96]
      return _VInsElement(Size, ElementSize, 0, 0, Src1, Src2);
    case 0b0010:
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src1[127:96]
      return _VInsElement(Size, ElementSize, 1, 1, Src1, Src2);
    case 0b0011:
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src1[127:96]
      return _VInsElement(Size, OpSize::i64Bit, 0, 0, Src1, Src2);
    case 0b0100:
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src1[127:96]
      return _VInsElement(Size, ElementSize, 2, 2, Src1, Src2);
    case 0b0101: {
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src1[127:96]
      // Rotate the elements of the incoming source so they end up in the correct location.
      // Then trn2 keeps the destination results in the expected location.
      auto Temp = _VRev64(Size, OpSize::i32Bit, Src2);
      return _VTrn2(Size, ElementSize, Temp, Src1);
    }
    case 0b0110: {
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src1[127:96]
      auto Mask = LoadAndCacheNamedVectorConstant(Size, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_BLENDPS_0110B);
      return _VBlendMask(Size, Src1, Src2, Mask);
    }
    case 0b0111:
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src1[127:96]
      return _VInsElement(Size, ElementSize, 3, 3, Src2, Src1);
    case 0b1000:
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src2[127:96]
      return _VInsElement(Size, ElementSize, 3, 3, Src1, Src2);
    case 0b1001: {
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src2[127:96]
      auto Mask = LoadAndCacheNamedVectorConstant(Size, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_BLENDPS_1001B);
      return _VBlendMask(Size, Src1, Src2, Mask);
    }
    case 0b1010: {
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src2[127:96]
      // Rotate the elements of the incoming destination so they end up in the correct location.
      // Then trn2 keeps the source results in the expected location.
      auto Temp = _VRev64(Size, OpSize::i32Bit, Src1);
      return _VTrn2(Size, ElementSize, Temp, Src2);
    }
    case 0b1011:
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src1[95:64]
      // Dest[127:96] = Src2[127:96]
      return _VInsElement(Size, ElementSize, 2, 2, Src2, Src1);
    case 0b1100:
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src2[127:96]
      return _VInsElement(Size, OpSize::i64Bit, 1, 1, Src1, Src2);
    case 0b1101:
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src1[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src2[127:96]
      return _VInsElement(Size, ElementSize, 1, 1, Src2, Src1);
    case 0b1110:
      // Dest[31:0]   = Src1[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src2[127:96]
      return _VInsElement(Size, ElementSize, 0, 0, Src2, Src1);
    case 0b1111:
      // Dest[31:0]   = Src2[31:0]
      // Dest[63:32]  = Src2[63:32]
      // Dest[95:64]  = Src2[95:64]
      // Dest[127:96] = Src2[127:96]
      // Copy
      return Src2;
    default: break;
    }
  } else if (ElementSize == OpSize::i64Bit) {
    Selector &= 0b11;
    switch (Selector) {
    case 0b00:
      // No-op
      return Src1;
    case 0b01:
      // Dest[63:0]   = Src2[63:0]
      // Dest[127:64] = Src1[127:64]
      return _VInsElement(Size, ElementSize, 0, 0, Src1, Src2);
    case 0b10:
      // Dest[63:0]   = Src1[63:0]
      // Dest[127:64] = Src2[127:64]
      return _VInsElement(Size, ElementSize, 1, 1, Src1, Src2);
    case 0b11:
      // Copy
      return Src2;
    }
  } else {
    ///< Zero instruction copies
    switch (Selector) {
    case 0b0000'0000: return Src1;
    case 0b1111'1111: return Src2;
    default: break;
    }

    ///< Single instruction implementation
    switch (Selector) {
    case 0b0000'0001:
    case 0b0000'0010:
    case 0b0000'0100:
    case 0b0000'1000:
    case 0b0001'0000:
    case 0b0010'0000:
    case 0b0100'0000:
    case 0b1000'0000: {
      // Single 16-bit element insert.
      const auto Element = FEXCore::ilog2(Selector);
      return _VInsElement(Size, ElementSize, Element, Element, Src1, Src2);
    }
    case 0b1111'1110:
    case 0b1111'1101:
    case 0b1111'1011:
    case 0b1111'0111:
    case 0b1110'1111:
    case 0b1101'1111:
    case 0b1011'1111:
    case 0b0111'1111: {
      // Single 16-bit element insert, inverted
      uint8_t SelectorInvert = ~Selector;
      const auto Element = FEXCore::ilog2(SelectorInvert);
      return _VInsElement(Size, ElementSize, Element, Element, Src2, Src1);
    }
    case 0b0000'0011:
    case 0b0000'1100:
    case 0b0011'0000:
    case 0b1100'0000: {
      // Single 32-bit element insert.
      const auto Element = std::countr_zero(Selector) / 2;
      return _VInsElement(Size, OpSize::i32Bit, Element, Element, Src1, Src2);
    }
    case 0b1111'1100:
    case 0b1111'0011:
    case 0b1100'1111:
    case 0b0011'1111: {
      // Single 32-bit element insert, inverted
      uint8_t SelectorInvert = ~Selector;
      const auto Element = std::countr_zero(SelectorInvert) / 2;
      return _VInsElement(Size, OpSize::i32Bit, Element, Element, Src2, Src1);
    }
    case 0b0000'1111:
    case 0b1111'0000: {
      // Single 64-bit element insert.
      const auto Element = std::countr_zero(Selector) / 4;
      return _VInsElement(Size, OpSize::i64Bit, Element, Element, Src1, Src2);
    }
    default: break;
    }

    ///< Two instruction implementation
    switch (Selector) {
    ///< Fancy double VExtr
    case 0b0'0'0'0'0'1'1'1: {
      auto Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src2, Src1, 6);
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 10);
    }
    case 0b0'0'0'1'1'1'1'1: {
      auto Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src2, Src1, 10);
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 6);
    }
    case 0b1'1'1'0'0'0'0'0: {
      auto Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src1, Src2, 10);
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 6);
    }
    case 0b1'1'1'1'1'0'0'0: {
      auto Tmp = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src1, Src2, 6);
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Tmp, Tmp, 10);
    }
    case 0b0'1'0'1'0'1'0'1: {
      auto Tmp = _VRev32(Size, OpSize::i16Bit, Src2);
      return _VTrn2(Size, OpSize::i16Bit, Tmp, Src1);
    }
    case 0b1'0'1'0'1'0'1'0: {
      auto Tmp = _VRev32(Size, OpSize::i16Bit, Src1);
      return _VTrn2(Size, OpSize::i16Bit, Tmp, Src2);
    }
    case 0b0'0'1'1'0'0'1'1: {
      auto Tmp = _VRev64(Size, OpSize::i32Bit, Src2);
      return _VTrn2(Size, OpSize::i32Bit, Tmp, Src1);
    }
    case 0b1'1'0'0'1'1'0'0: {
      auto Tmp = _VRev64(Size, OpSize::i32Bit, Src1);
      return _VTrn2(Size, OpSize::i32Bit, Tmp, Src2);
    }
    default: break;
    }

    // TODO: There are some of these swizzles that can be more optimal.
    // NamedConstant + VBlendMask is quite quick already.
    // Implement more if it becomes relevant.
    auto Mask =
      LoadAndCacheIndexedNamedVectorConstant(Size, FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PBLENDW, Selector * 16);
    return _VBlendMask(Size, Src1, Src2, Mask);
  }

  FEX_UNREACHABLE;
}

void OpDispatchBuilder::VectorBlend(OpcodeArgs, IR::OpSize ElementSize) {
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    return;
  }
  uint8_t Select = Op->Src[1].Literal();

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Dest = VectorBlendImpl(OpSize::i128Bit, ElementSize, Dest, Src, Select);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Dest);
}

Ref OpDispatchBuilder::EmitVariableBlend(IR::OpSize Size, IR::OpSize ElementSize, Ref Mask, int32_t MaskCacheIndex, Ref SrcTrue, Ref SrcFalse) {
  auto IsKnownZero = [&](Ref Node, int32_t CacheIndex) -> bool {
    if (CacheIndex >= AVXHigh0Index && RegCache.Value[CacheIndex] == Node) {
      const uint32_t Slot = static_cast<uint32_t>(CacheIndex - FPR0Index);
      if (((RegCache.VectorZeroValid >> Slot) & 1U) != 0) {
        return true;
      }
    }
    return IsVectorKnownZero(Node);
  };

  auto IsKnownAllOnes = [&](Ref Node, int32_t CacheIndex) -> bool {
    if (CacheIndex >= AVXHigh0Index && RegCache.Value[CacheIndex] == Node) {
      const uint32_t Slot = static_cast<uint32_t>(CacheIndex - FPR0Index);
      if (((RegCache.VectorAllOnesValid >> Slot) & 1U) != 0) {
        return true;
      }
    }
    return IsVectorKnownAllOnes(Node);
  };

  if (SrcTrue == SrcFalse || IsKnownZero(Mask, MaskCacheIndex)) {
    return SrcFalse;
  }
  if (IsKnownAllOnes(Mask, MaskCacheIndex)) {
    return SrcTrue;
  }

  const bool TrueZero = IsVectorKnownZero(SrcTrue);
  const bool FalseZero = IsVectorKnownZero(SrcFalse);
  if (TrueZero && FalseZero) {
    return LoadZeroVector(Size);
  }

  IR::OpSize CanonWidth = GetCanonicalMaskWidth(Mask);
  if (MaskCacheIndex >= AVXHigh0Index && RegCache.Value[MaskCacheIndex] == Mask) {
    const uint32_t Slot = static_cast<uint32_t>(MaskCacheIndex - FPR0Index);
    if (((RegCache.CanonMaskValid >> Slot) & 1U) != 0) {
      CanonWidth = std::max(CanonWidth, RegCache.CanonMaskWidth[Slot]);
    }
  }

  // Each element is selected by the high bit of that element size:
  // Dest[ElementIdx] = Mask[ElementIdx][HighBit] ? SrcTrue : SrcFalse.
  // When Mask is already canonical at ElementSize (all-0 or all-1 per lane), skip sshr.
  // Otherwise reuse a cached sign-extended mask for this register/element width if unchanged.
  Ref EffectiveMask = Mask;
  if (CanonWidth < ElementSize) {
    VectorPart Part = VectorPart::Count;
    switch (ElementSize) {
    case OpSize::i8Bit: Part = VectorPart::BlendMask8; break;
    case OpSize::i32Bit: Part = VectorPart::BlendMask32; break;
    case OpSize::i64Bit: Part = VectorPart::BlendMask64; break;
    default: break;
    }

    Ref Cached = Part != VectorPart::Count ? FindVectorPart(MaskCacheIndex, Part) : nullptr;
    if (Cached && GetOpHeader(WrapNode(Cached))->Size == Size) {
      EffectiveMask = Cached;
    } else {
      EffectiveMask = _VSShrI(Size, ElementSize, Mask, IR::OpSizeAsBits(ElementSize) - 1);
      if (MaskCacheIndex >= 0 && Part != VectorPart::Count) {
        SetVectorPart(MaskCacheIndex, Part, EffectiveMask);
      }
    }
  }

  if (TrueZero) {
    return _VAndn(Size, SrcFalse, EffectiveMask);
  }
  if (FalseZero) {
    return _VAnd(Size, SrcTrue, EffectiveMask);
  }
  return _VBSL(Size, EffectiveMask, SrcTrue, SrcFalse);
}

bool OpDispatchBuilder::IsXMMKilledBeforeReadInGuestBlock(OpcodeArgs, int32_t XMM) const {
  if (XMM < 0 || XMM >= 16 || GuestBlock.empty() || Op < &GuestBlock.front() || Op >= &GuestBlock.back()) {
    return false;
  }

  const uint8_t TargetGPR = static_cast<uint8_t>(X86State::REG_XMM_0 + XMM);
  const auto Following = GuestBlock.subspan(static_cast<size_t>(Op - &GuestBlock.front()) + 1);
  constexpr size_t MaxLookahead = 32;

  auto HasMemoryOperand = [](const X86Tables::DecodedInst& Inst) {
    auto IsMem = [](const X86Tables::DecodedOperand& Operand) {
      return !Operand.IsNone() && !Operand.IsGPR() && !Operand.IsLiteral();
    };
    return IsMem(Inst.Dest) || IsMem(Inst.Src[0]) || IsMem(Inst.Src[1]) || IsMem(Inst.Src[2]);
  };

  auto ReadsTargetXMM = [TargetGPR](const X86Tables::DecodedInst& Inst) {
    auto IsTarget = [TargetGPR](const X86Tables::DecodedOperand& Operand) {
      return Operand.IsGPR() && Operand.Data.GPR.GPR == TargetGPR;
    };
    return IsTarget(Inst.Src[0]) || IsTarget(Inst.Src[1]) || IsTarget(Inst.Src[2]);
  };

  for (const auto& Inst : Following.first(std::min(Following.size(), MaxLookahead))) {
    if (!Inst.TableInfo || HasMemoryOperand(Inst)) {
      return false;
    }

    const auto Flags = Inst.TableInfo->Flags;
    if (Flags & (X86Tables::InstFlags::FLAGS_BLOCK_END | X86Tables::InstFlags::FLAGS_SETS_RIP | X86Tables::InstFlags::FLAGS_CALL |
                 X86Tables::InstFlags::FLAGS_DEBUG_MEM_ACCESS)) {
      return false;
    }

    // VEX 4th-operand immediate-encoded mask register (vblendvps/vblendvpd/vpblendvb).
    if (Inst.Src[2].IsLiteral()) {
      const int32_t ImmReg = static_cast<int32_t>((Inst.Src[2].Literal() >> 4) & (Is64BitMode ? 0b1111 : 0b111));
      if (ImmReg == XMM) {
        return false;
      }
    }

    const auto Handler = Inst.TableInfo->OpcodeDispatcher.OpDispatch;
    const bool DestIsTarget = Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == TargetGPR;

    // Conservative guard for legacy SSE4.1 instructions that implicitly read XMM0.
    if (XMM == 0 && !DestIsTarget && (Flags & X86Tables::InstFlags::FLAGS_XMM_FLAGS) &&
        (Flags & X86Tables::InstFlags::FLAGS_VEX_SRC_MASK) == X86Tables::InstFlags::FLAGS_VEX_NO_OPERAND) {
      return false;
    }

    if (DestIsTarget) {
      if ((Handler == &OpDispatchBuilder::VectorXOROp && Inst.Src[0].IsGPR() && Inst.Src[0].Data.GPR.GPR == TargetGPR) ||
          ((Handler == &OpDispatchBuilder::AVXVectorXOROp || Handler == &OpDispatchBuilder::AVX128_VectorXOR) && Inst.Src[0].IsGPR() &&
           Inst.Src[1].IsGPR() && Inst.Src[0].Data.GPR.GPR == Inst.Src[1].Data.GPR.GPR)) {
        return true;
      }
      if (ReadsTargetXMM(Inst)) {
        return false;
      }
      if (Handler == &OpDispatchBuilder::AVX128_VMOVAPS || Handler == &OpDispatchBuilder::AVX128_VANDN ||
          Handler == &OpDispatchBuilder::AVX128_VectorXOR || Handler == &OpDispatchBuilder::VANDNOp || Handler == &OpDispatchBuilder::AVXVectorXOROp ||
          Handler == &OpDispatchBuilder::MOVVectorAlignedOp || Handler == &OpDispatchBuilder::MOVVectorUnalignedOp) {
        return true;
      }
      // VEX map 1 (0F) 3-operand pure register ops never read Dest (excludes map 2 FMA3/VPDP/gather/maskmov).
      if (Inst.OP < 0x400 && (Flags & X86Tables::InstFlags::FLAGS_VEX_SRC_MASK) == X86Tables::InstFlags::FLAGS_VEX_1ST_SRC &&
          Inst.Src[0].IsGPR() && Inst.Src[1].IsGPR()) {
        return true;
      }
      return false;
    }

    if (ReadsTargetXMM(Inst)) {
      return false;
    }
  }
  return false;
}

Ref OpDispatchBuilder::TryEmitBitwiseSelectLow(OpcodeArgs, int32_t DestXMM, int32_t Src0XMM, int32_t Src1XMM, Ref Src0Load, Ref Src1Load) {
  if (DestXMM < 0 || DestXMM >= 16 || Src0XMM < 0 || Src0XMM >= 16 || Src1XMM < 0 || Src1XMM >= 16 || Src0XMM == Src1XMM ||
      (DestXMM != Src0XMM && DestXMM != Src1XMM)) {
    return nullptr;
  }
  if (!Src0Load || !Src1Load || Src0Load->GetUses() != 0 || Src1Load->GetUses() != 0) {
    return nullptr;
  }

  auto IsFPRLoadOf = [this](Ref Node, int32_t Reg) {
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op != OP_LOADREGISTER) {
      return false;
    }
    const auto* Load = Hdr->C<IR::IROp_LoadRegister>();
    return Load->Class == RegClass::FPR && Load->Reg == static_cast<uint32_t>(Reg);
  };
  if (!IsFPRLoadOf(Src0Load, Src0XMM) || !IsFPRLoadOf(Src1Load, Src1XMM)) {
    return nullptr;
  }

  const int32_t KilledXMM = DestXMM;
  const int32_t OtherXMM = DestXMM == Src0XMM ? Src1XMM : Src0XMM;
  Ref KilledLoad = DestXMM == Src0XMM ? Src0Load : Src1Load;
  Ref OtherLoad = DestXMM == Src0XMM ? Src1Load : Src0Load;

  Ref KilledDef = RegCache.LastDef[FPR0Index + KilledXMM];
  Ref OtherDef = RegCache.LastDef[FPR0Index + OtherXMM];
  if (!KilledDef || !OtherDef || KilledDef == OtherDef || KilledDef->GetUses() != 1) {
    return nullptr;
  }

  const auto* KilledHdr = GetOpHeader(WrapNode(KilledDef));
  const auto* OtherHdr = GetOpHeader(WrapNode(OtherDef));
  if (KilledHdr->Size != OpSize::i128Bit || OtherHdr->Size != OpSize::i128Bit) {
    return nullptr;
  }

  const IROps KilledOp = KilledHdr->Op;
  const IROps OtherOp = OtherHdr->Op;
  if (!((KilledOp == OP_VAND && OtherOp == OP_VANDN) || (KilledOp == OP_VANDN && OtherOp == OP_VAND))) {
    return nullptr;
  }

  // Defer to RFCE::FoldVectorBitwise when OtherXMM is also killed before any read/fault,
  // so RFCE can delete both AND and ANDN (3 -> 1/2 insns) rather than only partial-fusing.
  if (OtherDef->GetUses() == 1 && IsXMMKilledBeforeReadInGuestBlock(Op, OtherXMM)) {
    return nullptr;
  }

  const auto* AndHdr = KilledOp == OP_VAND ? KilledHdr : OtherHdr;
  const auto* AndnHdr = KilledOp == OP_VANDN ? KilledHdr : OtherHdr;

  auto IsNonFaultingOp = [](IROps CheckOp) -> bool {
    switch (CheckOp) {
    case OP_GUESTOPCODE:
    case OP_INLINECONSTANT:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER: return true;
    case OP_VBROADCASTFROMMEM:
    case OP_LOADMEMX87SVEOPTPREDICATE: return false;
    default: return !IR::HasSideEffects(CheckOp) && !IR::CanFault(CheckOp);
    }
  };

  auto IsReadOnlyMemLoad = [](IROps CheckOp) -> bool {
    switch (CheckOp) {
    case OP_LOADMEM:
    case OP_LOADMEMTSO:
    case OP_LOADMEMSIGNED:
    case OP_LOADMEMPAIR:
    case OP_VLOADVECTORELEMENT:
    case OP_VLOADVECTORMASKED:
    case OP_VLOADVECTORMASKEDPAIR:
    case OP_VBROADCASTFROMMEM: return true;
    default: return false;
    }
  };

  auto NoFPRStoreBetween = [this, &IsNonFaultingOp, &IsReadOnlyMemLoad](Ref FromNode, Ref ToNode, uint8_t PhysRaw, Ref IgnoreStore,
                                                                        bool AllowLoads) -> bool {
    Ref Cursor = FromNode;
    constexpr uint32_t MaxWalkNodes = 64;
    for (uint32_t Steps = 0; Steps < MaxWalkNodes; ++Steps) {
      if (Cursor == ToNode) {
        return true;
      }
      if (Cursor->Header.Next.IsInvalid()) {
        return false;
      }
      Cursor = UnwrapNode(Cursor->Header.Next);
      const IROps StepOp = GetOpHeader(WrapNode(Cursor))->Op;
      if (StepOp == OP_STOREREGISTER && Cursor != IgnoreStore && Cursor->Reg == PhysRaw) {
        return false;
      }
      if (!IsNonFaultingOp(StepOp) && !(AllowLoads && IsReadOnlyMemLoad(StepOp))) {
        return false;
      }
    }
    return false;
  };

  // Unlike TraceXMMValue, this only returns a load that can replace Node, so the register still has to have the value.
  auto ResolveCopySource = [this, &IsNonFaultingOp, &IsReadOnlyMemLoad, &NoFPRStoreBetween](Ref Node) -> Ref {
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op != OP_LOADREGISTER) {
      return Node;
    }
    const auto* Load = Hdr->C<IR::IROp_LoadRegister>();
    if (Load->Class != RegClass::FPR || Load->Reg >= 16) {
      return Node;
    }
    const uint8_t PhysRaw = PhysicalRegister(RegClass::FPRFixed, Load->Reg).Raw;
    Ref Cursor = Node;
    for (uint32_t Steps = 0; Steps < 16 && !Cursor->Header.Previous.IsInvalid(); ++Steps) {
      Cursor = UnwrapNode(Cursor->Header.Previous);
      const auto* CurHdr = GetOpHeader(WrapNode(Cursor));
      if (CurHdr->Op == OP_STOREREGISTER && Cursor->Reg == PhysRaw) {
        Ref Stored = UnwrapNode(CurHdr->C<IR::IROp_StoreRegister>()->Value);
        const auto* StoredHdr = GetOpHeader(WrapNode(Stored));
        if (StoredHdr->Op == OP_LOADREGISTER) {
          const auto* StoredLoad = StoredHdr->C<IR::IROp_LoadRegister>();
          if (StoredLoad->Class == RegClass::FPR && StoredLoad->Reg < 16 && StoredLoad->Reg != Load->Reg &&
              NoFPRStoreBetween(Stored, Node, PhysicalRegister(RegClass::FPRFixed, StoredLoad->Reg).Raw, nullptr, true)) {
            return Stored;
          }
        }
        return Node;
      }
      if (!IsNonFaultingOp(CurHdr->Op) && !IsReadOnlyMemLoad(CurHdr->Op)) {
        return Node;
      }
    }
    return Node;
  };

  auto DirectSameMask = [this, &NoFPRStoreBetween](Ref A, Ref B, Ref& OutBest) -> bool {
    if (A == B) {
      OutBest = A;
      return true;
    }
    const auto* AHdr = GetOpHeader(WrapNode(A));
    const auto* BHdr = GetOpHeader(WrapNode(B));
    if (AHdr->Op == OP_LOADREGISTER && BHdr->Op == OP_LOADREGISTER) {
      const auto* AL = AHdr->C<IR::IROp_LoadRegister>();
      const auto* BL = BHdr->C<IR::IROp_LoadRegister>();
      if (AL->Class == RegClass::FPR && BL->Class == RegClass::FPR && AL->Reg < 16 && AL->Reg == BL->Reg) {
        const uint32_t AID = WrapNode(A).ID().Value;
        const uint32_t BID = WrapNode(B).ID().Value;
        Ref Earlier = AID < BID ? A : B;
        Ref Later = AID < BID ? B : A;
        if (NoFPRStoreBetween(Earlier, Later, PhysicalRegister(RegClass::FPRFixed, AL->Reg).Raw, nullptr, true)) {
          OutBest = Later;
          return true;
        }
      }
    }
    return false;
  };

  auto MatchMask = [&](Ref A, Ref B, Ref& OutBest) -> bool {
    if (DirectSameMask(A, B, OutBest)) {
      return true;
    }
    Ref ResA = ResolveCopySource(A);
    Ref ResB = ResolveCopySource(B);
    if (ResA != A && DirectSameMask(ResA, B, OutBest)) {
      return true;
    }
    if (ResB != B && DirectSameMask(A, ResB, OutBest)) {
      return true;
    }
    if (ResA != A && ResB != B && DirectSameMask(ResA, ResB, OutBest)) {
      return true;
    }
    return false;
  };

  // VAndn(Vector1, Vector2) = Vector1 & ~Vector2.
  Ref PullFalse = UnwrapNode(AndnHdr->Args[0]);
  Ref AndnMask = UnwrapNode(AndnHdr->Args[1]);
  Ref AndArg0 = UnwrapNode(AndHdr->Args[0]);
  Ref AndArg1 = UnwrapNode(AndHdr->Args[1]);
  Ref PullMask = nullptr;
  Ref PullTrue = nullptr;
  if (MatchMask(AndArg0, AndnMask, PullMask)) {
    PullTrue = AndArg1;
  } else if (MatchMask(AndArg1, AndnMask, PullMask)) {
    PullTrue = AndArg0;
  } else {
    return nullptr;
  }

  // Locate the sole StoreRegister of KilledDef.
  const uint8_t KilledPhysRaw = PhysicalRegister(RegClass::FPRFixed, KilledXMM).Raw;
  Ref KilledStore = nullptr;
  {
    Ref Scan = KilledDef;
    for (uint32_t Steps = 0; Steps < 16 && !Scan->Header.Next.IsInvalid(); ++Steps) {
      Scan = UnwrapNode(Scan->Header.Next);
      const auto* ScanHdr = GetOpHeader(WrapNode(Scan));
      if (ScanHdr->Op == OP_STOREREGISTER && Scan->Reg == KilledPhysRaw && ScanHdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(KilledDef)) {
        KilledStore = Scan;
        break;
      }
      if (!IsNonFaultingOp(ScanHdr->Op)) {
        break;
      }
    }
  }
  if (!KilledStore) {
    return nullptr;
  }

  // Verify no faulting ops, no other reads of KilledXMM (except KilledLoad), and no other stores
  // to KilledXMM (except KilledStore) appear between KilledDef and the current write cursor.
  const Ref End = GetWriteCursor();
  {
    Ref Cursor = KilledDef;
    bool Safe = false;
    for (uint32_t Steps = 0; Steps < 64; ++Steps) {
      if (Cursor == End) {
        Safe = true;
        break;
      }
      if (Cursor->Header.Next.IsInvalid()) {
        break;
      }
      Cursor = UnwrapNode(Cursor->Header.Next);
      const auto* CurHdr = GetOpHeader(WrapNode(Cursor));
      if (!IsNonFaultingOp(CurHdr->Op)) {
        break;
      }
      if (CurHdr->Op == OP_LOADREGISTER) {
        const auto* Load = CurHdr->C<IR::IROp_LoadRegister>();
        if (Cursor != KilledLoad && Load->Class == RegClass::FPR && Load->Reg == static_cast<uint32_t>(KilledXMM)) {
          break;
        }
      } else if (CurHdr->Op == OP_STOREREGISTER && Cursor != KilledStore && Cursor->Reg == KilledPhysRaw) {
        break;
      }
    }
    if (!Safe) {
      return nullptr;
    }
  }

  // Verify every pulled operand is still live and un-clobbered at the current write cursor.
  auto CanPullOperand = [&](Ref Node) -> bool {
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op == OP_LOADCONTEXT || Hdr->Op == OP_LOADCONTEXTINDEXED) {
      return false;
    }
    if (Hdr->Op != OP_LOADREGISTER) {
      return true;
    }
    const auto* Load = Hdr->C<IR::IROp_LoadRegister>();
    if (Load->Class != RegClass::FPR || Load->Reg >= 16) {
      return false;
    }
    return NoFPRStoreBetween(Node, End, PhysicalRegister(RegClass::FPRFixed, Load->Reg).Raw, KilledStore, true);
  };
  if (!CanPullOperand(PullMask) || !CanPullOperand(PullTrue) || !CanPullOperand(PullFalse)) {
    return nullptr;
  }

  auto RefreshFixedFPRLoad = [this](Ref Node) -> Ref {
    const auto* Hdr = GetOpHeader(WrapNode(Node));
    if (Hdr->Op == OP_LOADREGISTER) {
      const auto* Load = Hdr->C<IR::IROp_LoadRegister>();
      if (Load->Class == RegClass::FPR) {
        return LoadXMMRegister(Load->Reg);
      }
    }
    return Node;
  };

  // Invalidate KilledXMM's cached metadata before computing Result so deleting KilledStore
  // can never leak KilledDef's canonical-mask/zero/all-ones flags onto a refreshed load of KilledXMM.
  {
    const uint32_t KilledSlotBit = 1U << static_cast<uint32_t>(KilledXMM);
    RegCache.CanonMaskValid &= ~KilledSlotBit;
    RegCache.VectorZeroValid &= ~KilledSlotBit;
    RegCache.VectorAllOnesValid &= ~KilledSlotBit;
    InvalidateVectorParts(FPR0Index + KilledXMM);
  }

  Ref FreshMask = RefreshFixedFPRLoad(PullMask);
  Ref FreshTrue = RefreshFixedFPRLoad(PullTrue);
  Ref FreshFalse = RefreshFixedFPRLoad(PullFalse);

  Ref Result = nullptr;
  if (FreshTrue == FreshFalse || IsVectorKnownZero(FreshMask)) {
    Result = FreshFalse;
  } else if (IsVectorKnownAllOnes(FreshMask)) {
    Result = FreshTrue;
  } else if (IsVectorKnownZero(FreshTrue) && IsVectorKnownZero(FreshFalse)) {
    Result = LoadZeroVector(OpSize::i128Bit);
  } else if (IsVectorKnownZero(FreshTrue)) {
    Result = _VAndn(OpSize::i128Bit, FreshFalse, FreshMask);
  } else if (IsVectorKnownZero(FreshFalse)) {
    Result = _VAnd(OpSize::i128Bit, FreshTrue, FreshMask);
  } else {
    Result = _VBSL(OpSize::i128Bit, FreshMask, FreshTrue, FreshFalse);
  }

  auto SafeRemove = [this](Ref N) {
    if (GetWriteCursor() == N) {
      SetWriteCursor(UnwrapNode(N->Header.Previous));
    }
    Remove(N);
  };

  if (KilledLoad != Result && KilledLoad->GetUses() == 0) {
    const uint32_t RegIndex = FPR0Index + KilledXMM;
    if (RegCache.Value[RegIndex] == KilledLoad) {
      RegCache.Cached &= ~(1ull << RegIndex);
      RegCache.Value[RegIndex] = nullptr;
    }
    SafeRemove(KilledLoad);
  }
  if (OtherLoad != Result && OtherLoad->GetUses() == 0) {
    const uint32_t RegIndex = FPR0Index + OtherXMM;
    if (RegCache.Value[RegIndex] == OtherLoad) {
      RegCache.Cached &= ~(1ull << RegIndex);
      RegCache.Value[RegIndex] = nullptr;
    }
    SafeRemove(OtherLoad);
  }

  Ref OldArg0 = UnwrapNode(KilledHdr->Args[0]);
  Ref OldArg1 = UnwrapNode(KilledHdr->Args[1]);
  SafeRemove(KilledStore);
  ClearRegCacheDefReferences(KilledDef);
  SafeRemove(KilledDef);

  if (GetOpHeader(WrapNode(OldArg0))->Op == OP_LOADREGISTER && OldArg0 != Result && OldArg0->GetUses() == 0) {
    SafeRemove(OldArg0);
  }
  if (OldArg1 != OldArg0 && GetOpHeader(WrapNode(OldArg1))->Op == OP_LOADREGISTER && OldArg1 != Result && OldArg1->GetUses() == 0) {
    SafeRemove(OldArg1);
  }

  return Result;
}

Ref OpDispatchBuilder::TryEmitBitwiseSelectHigh(int32_t DestXMM, int32_t Src0XMM, int32_t Src1XMM, Ref Src0High, Ref Src1High) {
  if (DestXMM < 0 || DestXMM >= 16 || Src0XMM < 0 || Src0XMM >= 16 || Src1XMM < 0 || Src1XMM >= 16 || Src0XMM == Src1XMM ||
      (DestXMM != Src0XMM && DestXMM != Src1XMM)) {
    return nullptr;
  }
  if (!Src0High || !Src1High || Src0High == Src1High) {
    return nullptr;
  }

  Ref KilledHigh = DestXMM == Src0XMM ? Src0High : Src1High;
  Ref OtherHigh = DestXMM == Src0XMM ? Src1High : Src0High;
  if (KilledHigh->GetUses() != 0) {
    return nullptr;
  }

  for (int32_t k = 0; k < 16; ++k) {
    if (k != DestXMM && (RegCache.Cached & (1ull << (AVXHigh0Index + k))) && RegCache.Value[AVXHigh0Index + k] == KilledHigh) {
      return nullptr;
    }
  }

  const auto* KilledHdr = GetOpHeader(WrapNode(KilledHigh));
  const auto* OtherHdr = GetOpHeader(WrapNode(OtherHigh));
  if (KilledHdr->Size != OpSize::i128Bit || OtherHdr->Size != OpSize::i128Bit) {
    return nullptr;
  }

  const IROps KilledOp = KilledHdr->Op;
  const IROps OtherOp = OtherHdr->Op;
  if (!((KilledOp == OP_VAND && OtherOp == OP_VANDN) || (KilledOp == OP_VANDN && OtherOp == OP_VAND))) {
    return nullptr;
  }

  const auto* AndHdr = KilledOp == OP_VAND ? KilledHdr : OtherHdr;
  const auto* AndnHdr = KilledOp == OP_VANDN ? KilledHdr : OtherHdr;

  Ref FalseNode = UnwrapNode(AndnHdr->Args[0]);
  Ref MaskNode = UnwrapNode(AndnHdr->Args[1]);
  Ref AndArg0 = UnwrapNode(AndHdr->Args[0]);
  Ref AndArg1 = UnwrapNode(AndHdr->Args[1]);
  Ref TrueNode = nullptr;
  if (AndArg0 == MaskNode) {
    TrueNode = AndArg1;
  } else if (AndArg1 == MaskNode) {
    TrueNode = AndArg0;
  } else {
    return nullptr;
  }

  // Guard against VINSERTF128 aliasing a low-half fixed FPR LoadRegister in AVXHigh.
  if (GetOpHeader(WrapNode(MaskNode))->Op == OP_LOADREGISTER || GetOpHeader(WrapNode(TrueNode))->Op == OP_LOADREGISTER ||
      GetOpHeader(WrapNode(FalseNode))->Op == OP_LOADREGISTER) {
    return nullptr;
  }

  // Verify only non-faulting ops lie between KilledHigh and the current write cursor.
  const Ref End = GetWriteCursor();
  Ref Cursor = KilledHigh;
  bool NonFaulting = false;
  for (uint32_t Steps = 0; Steps < 64; ++Steps) {
    if (Cursor == End) {
      NonFaulting = true;
      break;
    }
    if (Cursor->Header.Next.IsInvalid()) {
      break;
    }
    Cursor = UnwrapNode(Cursor->Header.Next);
    const IROps StepOp = GetOpHeader(WrapNode(Cursor))->Op;
    if (StepOp != OP_GUESTOPCODE && StepOp != OP_INLINECONSTANT && StepOp != OP_LOADREGISTER && StepOp != OP_STOREREGISTER &&
        (StepOp == OP_VBROADCASTFROMMEM || StepOp == OP_LOADMEMX87SVEOPTPREDICATE || IR::HasSideEffects(StepOp) || IR::CanFault(StepOp))) {
      break;
    }
  }
  if (!NonFaulting) {
    return nullptr;
  }

  Ref Result = nullptr;
  if (TrueNode == FalseNode || IsVectorKnownZero(MaskNode)) {
    Result = FalseNode;
  } else if (IsVectorKnownAllOnes(MaskNode)) {
    Result = TrueNode;
  } else if (IsVectorKnownZero(TrueNode) && IsVectorKnownZero(FalseNode)) {
    Result = LoadZeroVector(OpSize::i128Bit);
  } else if (IsVectorKnownZero(TrueNode)) {
    Result = _VAndn(OpSize::i128Bit, FalseNode, MaskNode);
  } else if (IsVectorKnownZero(FalseNode)) {
    Result = _VAnd(OpSize::i128Bit, TrueNode, MaskNode);
  } else {
    Result = _VBSL(OpSize::i128Bit, MaskNode, TrueNode, FalseNode);
  }

  if (GetWriteCursor() == KilledHigh) {
    SetWriteCursor(UnwrapNode(KilledHigh->Header.Previous));
  }
  ClearRegCacheDefReferences(KilledHigh);
  Remove(KilledHigh);
  return Result;
}

void OpDispatchBuilder::VectorVariableBlend(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  auto Mask = LoadXMMRegister(0);
  auto Result = EmitVariableBlend(Size, ElementSize, Mask, FPR0Index + 0, Src, Dest);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::AVXVectorVariableBlend(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  // Mask register is encoded within bits [7:4] of the selector. 32-bit code has only eight registers, and the CPU ignores bit 7.
  const auto Src3Selector = Op->Src[2].Literal();
  const uint8_t MaskReg = (Src3Selector >> 4) & (Is64BitMode ? 0b1111 : 0b111);
  Ref Mask = LoadXMMRegister(MaskReg);

  Ref Result = EmitVariableBlend(SrcSize, ElementSize, Mask, FPR0Index + MaskReg, Src2, Src1);
  if (SrcSize == OpSize::i128Bit && GetGuestVectorLength() == OpSize::i256Bit && (Result == Src1 || Result == Src2)) {
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::PTestOpImpl(OpSize Size, Ref Dest, Ref Src) {
  if (IsVectorKnownZero(Src)) {
    // Dest & 0 == 0 (ZF=1) and ~Dest & 0 == 0 (CF=1); SF=OF=AF=PF=0.
    // Comparing zero with zero sets both Z and C directly.
    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0));
    CFInverted = false;
    ZeroPF_AF();
    return;
  }

  if (Dest == Src || (Size == OpSize::i128Bit && IsVectorKnownAllOnes(Dest))) {
    // Self-test (or ~0 & Src): Dest & Src == Src, and ~Dest & Src == 0 unconditionally.
    // Therefore ZF = (Src == 0), CF = 1, SF = OF = AF = PF = 0.
    // Test1 is zero-extended from 16 bits (bit 31 == 0), so tst sets N=0 (SF=0),
    // Z=(Test1==0), C=0 (with CFInverted=true -> x86 CF=1), and V=0 (OF=0) directly.
    Ref Test1 = _VUMaxV(Size, OpSize::i16Bit, Src);
    Test1 = _VExtractToGPR(Size, OpSize::i16Bit, Test1, 0);
    HandleNZCVWrite();
    _TestNZ(OpSize::i32Bit, Test1, Test1);
    CFInverted = true;
    ZeroPF_AF();
    return;
  }

  if (IsVectorKnownZero(Dest)) {
    // 0 & Src == 0 (ZF=1), ~0 & Src == Src (CF = (Src == 0)); SF=OF=AF=PF=0.
    // cmp Test2, #1 sets UGE iff Test2 != 0; ccmp wzr, #0, #4, hs yields nZCv (CF=0)
    // when Test2 != 0 and nZcv (CF=1) when Test2 == 0, without MSR NZCV.
    Ref Test2 = _VUMaxV(Size, OpSize::i16Bit, Src);
    Test2 = _VExtractToGPR(Size, OpSize::i16Bit, Test2, 0);
    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, Test2, _InlineConstant(1));
    _CondSubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0), CondClass::UGE, 0b0100 /* nZcv */);
    CFInverted = true;
    ZeroPF_AF();
    return;
  }

  const bool SrcKnownAllOnes = Size == OpSize::i128Bit && IsVectorKnownAllOnes(Src);
  Ref Test1 = SrcKnownAllOnes ? Dest : _VAnd(Size, Dest, Src);
  Ref Test2 = SrcKnownAllOnes ? _VNot(Size, Dest) : _VAndn(Size, Src, Dest);

  if (Size == OpSize::i128Bit) {
    // Reduce both 128-bit vectors into lanes 0 and 1 of one 64-bit value via pairwise u32 max,
    // convert non-canonical lanes to all-1s (non-zero) / 0 (zero), and transfer once to GPR.
    Ref Pair = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Test1, Test2);
    Ref Reduced = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Pair, Pair);
    // Dword masks reduce to 0 or ~0 without CMTST (RFCE SimplifySingleHalfVectorTests also
    // matches the canonical CMTST-free form).
    const bool Canonical = GetCanonicalMaskWidth(Dest) >= OpSize::i32Bit && GetCanonicalMaskWidth(Src) >= OpSize::i32Bit;
    Ref NonZero = Canonical ? Reduced : _VCMPTST(OpSize::i128Bit, OpSize::i32Bit, Reduced, Reduced);
    Ref Both = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, NonZero, 0);

    if (CTX->HostFeatures.SupportsFlagM) {
      // Low 32 bits are 0xFFFFFFFF iff Test1 != 0, else 0: tst w, #1 sets N=0 (SF=0),
      // Z=(Test1==0), C=0, and V=0 (OF=0). Bit 63 is 1 iff Test2 != 0 (x86 CF=0),
      // matching FEX's inverted CF convention directly without cfinv.
      HandleNZCVWrite();
      _TestNZ(OpSize::i32Bit, Both, _InlineConstant(1));
      SetCFInverted(Both, 63, true);
    } else {
      // Both = 0x{Test2?FFFFFFFF:0}_{Test1?FFFFFFFF:0}. Adding 2^32 iff Test2 != 0 wraps the
      // upper 32 bits to 0 with carry=1 (CF=0) while preserving low 32 bits for Z=(Test1==0),
      // leaving N=0 and V=0 in all four cases without MRS/MSR NZCV.
      Ref CarryAdd = _And(OpSize::i64Bit, Both, _InlineConstant(1ULL << 32));
      HandleNZCVWrite();
      _AddNZCV(OpSize::i64Bit, Both, CarryAdd);
      CFInverted = true;
    }
    ZeroPF_AF();
    return;
  }

  // Element size must be less than 32-bit for the sign bit tricks on Test1.
  Test1 = _VUMaxV(Size, OpSize::i16Bit, Test1);
  Test2 = _VUMaxV(Size, OpSize::i16Bit, Test2);

  Test1 = _VExtractToGPR(Size, OpSize::i16Bit, Test1, 0);
  Test2 = _VExtractToGPR(Size, OpSize::i16Bit, Test2, 0);

  if (CTX->HostFeatures.SupportsFlagM) {
    Test2 = To01(OpSize::i64Bit, Test2);

    // Careful, these flags are different between {V,}PTEST and VTESTP{S,D}
    // Set ZF according to Test1. SF will be zeroed since we do a 32-bit test on
    // the results of a 16-bit value from the UMaxV, so the 32-bit sign bit is
    // cleared even if the 16-bit scalars were negative.
    SetNZ_ZeroCV(OpSize::i32Bit, Test1);
    SetCFInverted(Test2);
  } else {
    // Test1 in [0, 65535], Mask = (Test2 != 0) ? -1 : 0.
    // Mask + (Test1 - Mask) = Test1 with C=(Test2 != 0), Z=(Test1 == 0), N=0, V=0.
    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, Test2, _InlineConstant(0));
    Ref Mask = _NZCVSelect(OpSize::i32Bit, CondClass::NEQ, _InlineConstant(~0ULL), _InlineConstant(0));
    Ref Sum = _Sub(OpSize::i32Bit, Test1, Mask);
    _AddNZCV(OpSize::i32Bit, Mask, Sum);
    CFInverted = true;
  }
  ZeroPF_AF();
}

void OpDispatchBuilder::PTestOp(OpcodeArgs) {
  const bool SelfTest = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = SelfTest ? Dest : LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  PTestOpImpl(OpSizeFromSrc(Op), Dest, Src);
}

void OpDispatchBuilder::VTESTOpImpl(OpSize SrcSize, IR::OpSize ElementSize, Ref Src1, Ref Src2) {
  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i32Bit || ElementSize == IR::OpSize::i64Bit, "Unexpected VTESTP element size");

  if (IsVectorKnownZero(Src2)) {
    // Both signbit masks are zero: ZF=1, CF=1, SF=OF=AF=PF=0.
    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0));
    CFInverted = false;
    ZeroPF_AF();
    return;
  }

  // Unsigned element max preserves the MSB as the logical OR of input sign bits:
  // max_u32(a, b) >= 0x80000000 iff (a >= 0x80000000 || b >= 0x80000000), and
  // analogously for 64-bit elements on SVE256. For 128-bit 64-bit elements, unzipping
  // the odd 32-bit halves brings each double's sign bit into bit 31 of a 32-bit lane.
  if (Src1 == Src2 || (SrcSize == OpSize::i128Bit && IsVectorKnownAllOnes(Src1))) {
    // Self-test (or ~0 & Src2): ZfVec == Src2, and CfVec == 0 unconditionally -> CF = 1.
    if (SrcSize == OpSize::i128Bit) {
      Ref Max {};
      if (ElementSize == OpSize::i32Bit) {
        Max = _VUMaxV(OpSize::i128Bit, OpSize::i32Bit, Src2);
      } else {
        Ref Hi32 = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src2, Src2);
        Max = _VUMaxP(OpSize::i64Bit, OpSize::i32Bit, Hi32, Hi32);
      }
      Ref GPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i32Bit, Max, 0);
      // 64-bit tst against bit 31 guarantees bit 63 == 0 (SF=0, OF=0) and sets C=0 (-> CF=1).
      HandleNZCVWrite();
      _TestNZ(OpSize::i64Bit, GPR, _InlineConstant(1ull << 31));
      CFInverted = true;
      ZeroPF_AF();
      return;
    }

    Ref Max = _VUMaxV(SrcSize, ElementSize, Src2);
    Ref GPR = _VExtractToGPR(SrcSize, ElementSize, Max, 0);
    HandleNZCVWrite();
    if (ElementSize == OpSize::i32Bit) {
      _TestNZ(OpSize::i64Bit, GPR, _InlineConstant(1ull << 31));
    } else {
      Ref SignBit = _Lshr(OpSize::i64Bit, GPR, _InlineConstant(63));
      _TestNZ(OpSize::i64Bit, SignBit, SignBit);
    }
    CFInverted = true;
    ZeroPF_AF();
    return;
  }

  if (IsVectorKnownZero(Src1)) {
    // ZfVec == 0 (ZF=1), CfVec == Src2 (CF = no sign bits set in Src2); SF=OF=AF=PF=0.
    Ref GPR {};
    unsigned SignBitIdx = 31;
    if (SrcSize == OpSize::i128Bit) {
      Ref Max {};
      if (ElementSize == OpSize::i32Bit) {
        Max = _VUMaxV(OpSize::i128Bit, OpSize::i32Bit, Src2);
      } else {
        Ref Hi32 = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src2, Src2);
        Max = _VUMaxP(OpSize::i64Bit, OpSize::i32Bit, Hi32, Hi32);
      }
      GPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i32Bit, Max, 0);
    } else {
      Ref Max = _VUMaxV(SrcSize, ElementSize, Src2);
      GPR = _VExtractToGPR(SrcSize, ElementSize, Max, 0);
      SignBitIdx = ElementSize == OpSize::i32Bit ? 31 : 63;
    }
    HandleNZCVWrite();
    _TestNZ(OpSize::i64Bit, GPR, _InlineConstant(1ull << SignBitIdx));
    _CondSubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0), CondClass::NEQ, 0b0100 /* nZcv */);
    CFInverted = true;
    ZeroPF_AF();
    return;
  }

  Ref ZfVec = _VAnd(SrcSize, Src2, Src1);
  Ref CfVec = _VAndn(SrcSize, Src2, Src1);

  if (SrcSize == OpSize::i128Bit) {
    // Pack ZfVec's reduced sign bit into lane 0 (bit 31) and CfVec's into lane 1 (bit 63)
    // so both cross SIMD->GPR in a single 64-bit fmov (and compose with DFCE single-half folding).
    Ref Pair = (ElementSize == OpSize::i32Bit) ? _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec) :
                                                 _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec);
    Ref Reduced = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Pair, Pair);

    if (CTX->HostFeatures.SupportsFlagM) {
      Ref Both = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Reduced, 0);
      HandleNZCVWrite();
      _TestNZ(OpSize::i64Bit, Both, _InlineConstant(1ull << 31));
      SetCFInverted(Both, 63, true);
    } else {
      // Broadcast each lane's sign bit to 0xFFFFFFFF/0 via sshr #31, then synthesize
      // N=0, Z=(Zf==0), C=(Cf!=0), V=0 via and+cmn without MRS/MSR NZCV.
      Ref SignMask = _VSShrI(OpSize::i128Bit, OpSize::i32Bit, Reduced, 31);
      Ref Both = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, SignMask, 0);
      Ref CarryAdd = _And(OpSize::i64Bit, Both, _InlineConstant(1ULL << 32));
      HandleNZCVWrite();
      _AddNZCV(OpSize::i64Bit, Both, CarryAdd);
      CFInverted = true;
    }
    ZeroPF_AF();
    return;
  }

  // Keep Zf and Cf reductions independent on SVE256 so DFCE + DCE eliminate dead halves directly.
  Ref ZfMax = _VUMaxV(SrcSize, ElementSize, ZfVec);
  Ref CfMax = _VUMaxV(SrcSize, ElementSize, CfVec);

  Ref ZfGPR = _VExtractToGPR(SrcSize, ElementSize, ZfMax, 0);
  Ref CfGPR = _VExtractToGPR(SrcSize, ElementSize, CfMax, 0);

  if (CTX->HostFeatures.SupportsFlagM) {
    HandleNZCVWrite();
    if (ElementSize == OpSize::i32Bit) {
      _TestNZ(OpSize::i64Bit, ZfGPR, _InlineConstant(1ull << 31));
      SetCFInverted(CfGPR, 31, true);
    } else {
      Ref ZfBit = _Lshr(OpSize::i64Bit, ZfGPR, _InlineConstant(63));
      _TestNZ(OpSize::i64Bit, ZfBit, ZfBit);
      SetCFInverted(CfGPR, 63, true);
    }
  } else {
    // ZfBit in {0, 1}, CfMask in {0, -1}: CfMask + (ZfBit - CfMask) = ZfBit with
    // C=(CfMask != 0), Z=(ZfBit == 0), N=0, V=0 in 4 instructions without MRS/MSR NZCV.
    const auto Shift = ElementSize == OpSize::i32Bit ? 31U : 63U;
    Ref ZfBit = _Lshr(ElementSize, ZfGPR, _InlineConstant(Shift));
    Ref CfMask = _Ashr(ElementSize, CfGPR, _InlineConstant(Shift));
    Ref Sum = _Sub(ElementSize, ZfBit, CfMask);
    HandleNZCVWrite();
    _AddNZCV(ElementSize, CfMask, Sum);
    CFInverted = true;
  }
  ZeroPF_AF();
}

void OpDispatchBuilder::VTESTPOp(OpcodeArgs, IR::OpSize ElementSize) {
  const bool SelfTest = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = SelfTest ? Src1 : LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  VTESTOpImpl(OpSizeFromSrc(Op), ElementSize, Src1, Src2);
}

Ref OpDispatchBuilder::PHMINPOSUWOpImpl(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  // Setup a vector swizzle
  // Initially load a 64-bit mask of immediates
  // Then zero-extend that to 128-bit mask with the immediates in the lower 16-bits of each element
  auto ConstantSwizzle = LoadAndCacheNamedVectorConstant(Size, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U16_INDEX);

  // We now need to zip the vector sources together to become two uint32x4_t vectors
  // Upper:
  // [127:96]: ([127:112] << 16) | (7)
  // [95:64] : ([111:96]  << 16) | (6)
  // [63:32] : ([95:80]   << 16) | (5)
  // [31:0]  : ([79:64]   << 16) | (4)

  // Lower:
  // [127:96]: ([63:48] << 16) | (3)
  // [95:64] : ([47:32] << 16) | (2)
  // [63:32] : ([31:16] << 16) | (1)
  // [31:0]  : ([15:0]  << 16) | (0)

  auto ZipLower = _VZip(Size, OpSize::i16Bit, ConstantSwizzle, Src);
  auto ZipUpper = _VZip2(Size, OpSize::i16Bit, ConstantSwizzle, Src);
  // The elements are now 32-bit between two vectors.
  auto MinBetween = _VUMin(Size, OpSize::i32Bit, ZipLower, ZipUpper);

  // Now do a horizontal vector minimum
  auto Min = _VUMinV(Size, OpSize::i32Bit, MinBetween);

  // We now have a value in the bottom 32-bits in the order of:
  // [31:0]: (Src[<Min>] << 16) | <Index>
  // This instruction wants it in the form of:
  // [31:0]: (<Index> << 16) | Src[<Min>]
  // Rev32 does this for us
  return _VRev32(Size, OpSize::i16Bit, Min);
}

void OpDispatchBuilder::PHMINPOSUWOp(OpcodeArgs) {
  Ref Result = PHMINPOSUWOpImpl(Op);
  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::AVXPHMINPOSUWOp(OpcodeArgs) {
  Ref Result = PHMINPOSUWOpImpl(Op);
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::DPPOpImpl(IR::OpSize DstSize, Ref Src1, Ref Src2, uint8_t Mask, IR::OpSize ElementSize) {
  const auto SizeMask = [ElementSize]() {
    if (ElementSize == OpSize::i32Bit) {
      return 0b1111;
    }
    return 0b11;
  }();

  const uint8_t SrcMask = (Mask >> 4) & SizeMask;
  const uint8_t DstMask = Mask & SizeMask;

  Ref ZeroVec {};
  auto GetZeroVec = [&]() {
    if (!ZeroVec) {
      ZeroVec = LoadZeroVector(DstSize);
    }
    return ZeroVec;
  };
  if (SrcMask == 0 || DstMask == 0) {
    // What are you even doing here? Go away.
    return GetZeroVec();
  }

  // First step is to do an FMUL and zero any lanes excluded by SrcMask.
  Ref Temp {};
  bool SingleLaneReduction = false;
  if (DstSize == OpSize::i128Bit && ElementSize == OpSize::i32Bit) {
    if (SrcMask == 0b0011) {
      // 2D dot product: 64-bit fmul v.2s computes lanes 0..1 and architecturally zeroes lanes 2..3
      // (even under FEAT_AFP, where 64-bit AdvSIMD ops still zero [127:64]).
      Temp = _VFMul(OpSize::i64Bit, OpSize::i32Bit, Src1, Src2);
    } else if (std::has_single_bit(SrcMask)) {
      // Single active lane: extract to lane 0 with zeroed upper lanes, then add +0.0f via scalar faddp
      // to preserve exact IEEE-754 -0.0 / NaN semantics across all rounding modes in 1 reduction insn.
      const uint32_t ActiveLane = std::countr_zero(SrcMask);
      Temp = _VFMul(ActiveLane < 2 ? OpSize::i64Bit : OpSize::i128Bit, OpSize::i32Bit, Src1, Src2);
      Temp = _VDupElement(OpSize::i32Bit, OpSize::i32Bit, Temp, ActiveLane);
      SingleLaneReduction = true;
    } else {
      Temp = _VFMul(OpSize::i128Bit, OpSize::i32Bit, Src1, Src2);
      switch (SrcMask) {
      case 0b1111: break;
      case 0b0111:
      case 0b1011:
      case 0b1101:
      case 0b1110: {
        const uint32_t ExcludedLane = std::countr_zero(static_cast<uint8_t>(~SrcMask));
        Temp = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, ExcludedLane, Temp, _InlineConstant(0));
        break;
      }
      case 0b1100: Temp = _VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 0, Temp, _InlineConstant(0)); break;
      case 0b0101: Temp = _VTrn(OpSize::i128Bit, OpSize::i32Bit, Temp, GetZeroVec()); break;
      case 0b1010: Temp = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, GetZeroVec(), Temp); break;
      case 0b0110:
        Temp = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 0, Temp, _InlineConstant(0));
        Temp = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 3, Temp, _InlineConstant(0));
        break;
      case 0b1001:
        Temp = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 1, Temp, _InlineConstant(0));
        Temp = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 2, Temp, _InlineConstant(0));
        break;
      default: FEX_UNREACHABLE;
      }
    }
  } else if (DstSize == OpSize::i128Bit && ElementSize == OpSize::i64Bit) {
    Temp = _VFMul(OpSize::i128Bit, OpSize::i64Bit, Src1, Src2);
    switch (SrcMask) {
    case 0b11: break;
    case 0b01: Temp = _VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 1, Temp, _InlineConstant(0)); break;
    case 0b10: Temp = _VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 0, Temp, _InlineConstant(0)); break;
    default: FEX_UNREACHABLE;
    }
  } else {
    const auto NamedIndexMask = [ElementSize]() {
      if (ElementSize == OpSize::i32Bit) {
        return FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPS_MASK;
      }

      return FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPD_MASK;
    }();

    Temp = _VFMul(DstSize, ElementSize, Src1, Src2);

    // Now mask results based on IndexMask.
    if (SrcMask != SizeMask) {
      auto InputMask = LoadAndCacheIndexedNamedVectorConstant(DstSize, NamedIndexMask, SrcMask * 16);
      Temp = _VAnd(DstSize, Temp, InputMask);
    }
  }

  // Now do a float reduction (also preserves IEEE-754 +0.0 / NaN semantics across all masks).
  Temp = _VFAddV(SingleLaneReduction ? OpSize::i64Bit : DstSize, ElementSize, Temp);

  // Now using the destination mask we choose where the result ends up
  // It can duplicate and zero results
  if (ElementSize == OpSize::i64Bit) {
    switch (DstMask) {
    case 0b01:
      // Dest[63:0] = Result
      // Dest[127:64] = Zero
      if (DstSize == OpSize::i128Bit) {
        // _VFAddV architecturally zeroes bits [VL-1:64] (ASIMD scalar faddp / SVE faddv).
        return Temp;
      }
      return _VZip(DstSize, ElementSize, Temp, GetZeroVec());
    case 0b10:
      // Dest[63:0] = Zero
      // Dest[127:64] = Result
      if (DstSize == OpSize::i128Bit) {
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Temp, Temp, 8);
      }
      return _VZip(DstSize, ElementSize, GetZeroVec(), Temp);
    case 0b11:
      // Broadcast
      // Dest[63:0] = Result
      // Dest[127:64] = Result
      return _VDupElement(DstSize, ElementSize, Temp, 0);
    case 0:
    default: LOGMAN_MSG_A_FMT("Unsupported");
    }
  } else {
    auto BadPath = [&]() {
      Ref Result = GetZeroVec();

      for (size_t i = 0; i < IR::NumElements(DstSize, ElementSize); ++i) {
        const auto Bit = 1U << (i % 4);

        if ((DstMask & Bit) != 0) {
          Result = _VInsElement(DstSize, ElementSize, i, 0, Result, Temp);
        }
      }

      return Result;
    };
    switch (DstMask) {
    case 0b0001:
      // Dest[31:0]   = Result
      // Dest[63:32]  = Zero
      // Dest[95:64]  = Zero
      // Dest[127:96] = Zero
      if (DstSize == OpSize::i128Bit) {
        // _VFAddV architecturally zeroes bits [VL-1:32] (ASIMD scalar faddp / SVE faddv).
        return Temp;
      }
      return _VZip(DstSize, ElementSize, Temp, GetZeroVec());
    case 0b0010:
      // Dest[31:0]   = Zero
      // Dest[63:32]  = Result
      // Dest[95:64]  = Zero
      // Dest[127:96] = Zero
      if (DstSize == OpSize::i128Bit) {
        return _VRev64(OpSize::i128Bit, OpSize::i32Bit, Temp);
      }
      return _VZip(DstSize >> 1, ElementSize, GetZeroVec(), Temp);
    case 0b0011:
      // Dest[31:0]   = Result
      // Dest[63:32]  = Result
      // Dest[95:64]  = Zero
      // Dest[127:96] = Zero
      return _VDupElement(DstSize >> 1, ElementSize, Temp, 0);
    case 0b0100:
      // Dest[31:0]   = Zero
      // Dest[63:32]  = Zero
      // Dest[95:64]  = Result
      // Dest[127:96] = Zero
      if (DstSize == OpSize::i128Bit) {
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Temp, Temp, 8);
      }
      return _VZip(DstSize, OpSize::i64Bit, GetZeroVec(), Temp);
    case 0b0101:
      // Dest[31:0]   = Result
      // Dest[63:32]  = Zero
      // Dest[95:64]  = Result
      // Dest[127:96] = Zero
      return _VZip(DstSize, OpSize::i64Bit, Temp, Temp);
    case 0b0110:
      // Dest[31:0]   = Zero
      // Dest[63:32]  = Result
      // Dest[95:64]  = Result
      // Dest[127:96] = Zero
      if (DstSize == OpSize::i128Bit) {
        Ref Pair = _VDupElement(OpSize::i64Bit, ElementSize, Temp, 0);
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Pair, Pair, 12);
      }
      return BadPath();
    case 0b0111:
      // Dest[31:0]   = Result
      // Dest[63:32]  = Result
      // Dest[95:64]  = Result
      // Dest[127:96] = Zero
      Temp = _VDupElement(DstSize, ElementSize, Temp, 0);
      return DstSize == OpSize::i128Bit ? _VInsGPR(DstSize, ElementSize, 3, Temp, _InlineConstant(0)) :
                                          _VInsElement(DstSize, ElementSize, 3, 0, Temp, GetZeroVec());
    case 0b1000:
      // Dest[31:0]   = Zero
      // Dest[63:32]  = Zero
      // Dest[95:64]  = Zero
      // Dest[127:96] = Result
      if (DstSize == OpSize::i128Bit) {
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Temp, Temp, 4);
      }
      return _VExtr(DstSize, OpSize::i8Bit, Temp, GetZeroVec(), 4);
    case 0b1001:
      // Dest[31:0]   = Result
      // Dest[63:32]  = Zero
      // Dest[95:64]  = Zero
      // Dest[127:96] = Result
      if (DstSize == OpSize::i128Bit) {
        return _VInsElement(OpSize::i128Bit, ElementSize, 3, 0, Temp, Temp);
      }
      return BadPath();
    case 0b1010:
      // Dest[31:0]   = Zero
      // Dest[63:32]  = Result
      // Dest[95:64]  = Zero
      // Dest[127:96] = Result
      if (DstSize == OpSize::i128Bit) {
        Ref Rev = _VRev64(OpSize::i128Bit, OpSize::i32Bit, Temp);
        return _VZip(OpSize::i128Bit, OpSize::i64Bit, Rev, Rev);
      }
      Temp = _VDupElement(DstSize, ElementSize, Temp, 0);
      return _VZip(DstSize, OpSize::i32Bit, GetZeroVec(), Temp);
    case 0b1011:
      // Dest[31:0]   = Result
      // Dest[63:32]  = Result
      // Dest[95:64]  = Zero
      // Dest[127:96] = Result
      Temp = _VDupElement(DstSize, ElementSize, Temp, 0);
      return DstSize == OpSize::i128Bit ? _VInsGPR(DstSize, ElementSize, 2, Temp, _InlineConstant(0)) :
                                          _VInsElement(DstSize, ElementSize, 2, 0, Temp, GetZeroVec());
    case 0b1100:
      // Dest[31:0]   = Zero
      // Dest[63:32]  = Zero
      // Dest[95:64]  = Result
      // Dest[127:96] = Result
      if (DstSize == OpSize::i128Bit) {
        Ref Pair = _VDupElement(OpSize::i64Bit, ElementSize, Temp, 0);
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Pair, Pair, 8);
      }
      Temp = _VDupElement(DstSize, ElementSize, Temp, 0);
      return _VZip(DstSize, OpSize::i64Bit, GetZeroVec(), Temp);
    case 0b1101:
      // Dest[31:0]   = Result
      // Dest[63:32]  = Zero
      // Dest[95:64]  = Result
      // Dest[127:96] = Result
      Temp = _VDupElement(DstSize, ElementSize, Temp, 0);
      return DstSize == OpSize::i128Bit ? _VInsGPR(DstSize, ElementSize, 1, Temp, _InlineConstant(0)) :
                                          _VInsElement(DstSize, ElementSize, 1, 0, Temp, GetZeroVec());
    case 0b1110:
      // Dest[31:0]   = Zero
      // Dest[63:32]  = Result
      // Dest[95:64]  = Result
      // Dest[127:96] = Result
      Temp = _VDupElement(DstSize, ElementSize, Temp, 0);
      return DstSize == OpSize::i128Bit ? _VInsGPR(DstSize, ElementSize, 0, Temp, _InlineConstant(0)) :
                                          _VInsElement(DstSize, ElementSize, 0, 0, Temp, GetZeroVec());
    case 0b1111:
      // Broadcast
      // Dest[31:0]   = Result
      // Dest[63:32]  = Result
      // Dest[95:64]  = Result
      // Dest[127:96] = Result
      return _VDupElement(DstSize, ElementSize, Temp, 0);
    case 0:
    default: LOGMAN_MSG_A_FMT("Unsupported");
    }
  }
  FEX_UNREACHABLE;
}

void OpDispatchBuilder::DPPOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = DPPOpImpl(OpSizeFromDst(Op), Dest, Src, Op->Src[1].Literal(), ElementSize);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

Ref OpDispatchBuilder::VDPPSOpImpl(OpcodeArgs, const X86Tables::DecodedOperand& Src1, const X86Tables::DecodedOperand& Src2,
                                   const X86Tables::DecodedOperand& Imm) {
  constexpr auto ElementSize = OpSize::i32Bit;
  const uint8_t Mask = Imm.Literal();
  const uint8_t SrcMask = Mask >> 4;
  const uint8_t DstMask = Mask & 0xF;

  const auto DstSize = OpSizeFromDst(Op);
  if (SrcMask == 0 || DstMask == 0) {
    return LoadZeroVector(DstSize);
  }

  Ref Src1V = LoadSourceFPR(Op, Src1, Op->Flags);
  Ref Src2V = LoadSourceFPR(Op, Src2, Op->Flags);

  // Compute both 128-bit lanes' elementwise products in a single 256-bit fmul, then
  // independently mask, reduce, and scatter each 128-bit lane.
  Ref Prod = _VFMul(DstSize, ElementSize, Src1V, Src2V);
  Ref HighProd = _VDupElement(DstSize, OpSize::i128Bit, Prod, 1);

  Ref ZeroVec128 {};
  auto GetZeroVec128 = [&]() {
    if (!ZeroVec128) {
      ZeroVec128 = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVec128;
  };

  auto ReduceLane = [&](Ref LaneProd) -> Ref {
    Ref Masked = LaneProd;
    switch (SrcMask) {
    case 0b1111: break;
    case 0b0111:
    case 0b1011:
    case 0b1101:
    case 0b1110: {
      const uint32_t ExcludedLane = std::countr_zero(static_cast<uint8_t>(~SrcMask));
      Masked = _VInsGPR(OpSize::i128Bit, ElementSize, ExcludedLane, Masked, _InlineConstant(0));
      break;
    }
    case 0b0011: Masked = _VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 1, Masked, _InlineConstant(0)); break;
    case 0b1100: Masked = _VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 0, Masked, _InlineConstant(0)); break;
    case 0b0101: Masked = _VTrn(OpSize::i128Bit, ElementSize, Masked, GetZeroVec128()); break;
    case 0b1010: Masked = _VTrn2(OpSize::i128Bit, ElementSize, GetZeroVec128(), Masked); break;
    case 0b0110:
      Masked = _VInsGPR(OpSize::i128Bit, ElementSize, 0, Masked, _InlineConstant(0));
      Masked = _VInsGPR(OpSize::i128Bit, ElementSize, 3, Masked, _InlineConstant(0));
      break;
    case 0b1001:
      Masked = _VInsGPR(OpSize::i128Bit, ElementSize, 1, Masked, _InlineConstant(0));
      Masked = _VInsGPR(OpSize::i128Bit, ElementSize, 2, Masked, _InlineConstant(0));
      break;
    case 0b0001:
    case 0b0010:
    case 0b0100:
    case 0b1000: {
      const uint32_t ActiveLane = std::countr_zero(SrcMask);
      Masked = _VDupElement(OpSize::i32Bit, ElementSize, Masked, ActiveLane);
      return _VFAddV(OpSize::i64Bit, ElementSize, Masked);
    }
    default: FEX_UNREACHABLE;
    }
    return _VFAddV(OpSize::i128Bit, ElementSize, Masked);
  };

  auto ScatterLane = [&](Ref Sum, bool BroadcastFull256) -> Ref {
    switch (DstMask) {
    case 0b0001: return Sum;
    case 0b0010: return _VRev64(OpSize::i128Bit, ElementSize, Sum);
    case 0b0011: return _VDupElement(OpSize::i64Bit, ElementSize, Sum, 0);
    case 0b0100: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Sum, Sum, 8);
    case 0b0101: return _VZip(OpSize::i128Bit, OpSize::i64Bit, Sum, Sum);
    case 0b0110: {
      Ref Pair = _VDupElement(OpSize::i64Bit, ElementSize, Sum, 0);
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Pair, Pair, 12);
    }
    case 0b0111: {
      Ref Dup = _VDupElement(OpSize::i128Bit, ElementSize, Sum, 0);
      return _VInsGPR(OpSize::i128Bit, ElementSize, 3, Dup, _InlineConstant(0));
    }
    case 0b1000: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Sum, Sum, 4);
    case 0b1001: return _VInsElement(OpSize::i128Bit, ElementSize, 3, 0, Sum, Sum);
    case 0b1010: {
      Ref Rev = _VRev64(OpSize::i128Bit, ElementSize, Sum);
      return _VZip(OpSize::i128Bit, OpSize::i64Bit, Rev, Rev);
    }
    case 0b1011: {
      Ref Dup = _VDupElement(OpSize::i128Bit, ElementSize, Sum, 0);
      return _VInsGPR(OpSize::i128Bit, ElementSize, 2, Dup, _InlineConstant(0));
    }
    case 0b1100: {
      Ref Pair = _VDupElement(OpSize::i64Bit, ElementSize, Sum, 0);
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Pair, Pair, 8);
    }
    case 0b1101: {
      Ref Dup = _VDupElement(OpSize::i128Bit, ElementSize, Sum, 0);
      return _VInsGPR(OpSize::i128Bit, ElementSize, 1, Dup, _InlineConstant(0));
    }
    case 0b1110: {
      Ref Dup = _VDupElement(OpSize::i128Bit, ElementSize, Sum, 0);
      return _VInsGPR(OpSize::i128Bit, ElementSize, 0, Dup, _InlineConstant(0));
    }
    case 0b1111: return _VDupElement(BroadcastFull256 ? DstSize : OpSize::i128Bit, ElementSize, Sum, 0);
    default: FEX_UNREACHABLE;
    }
  };

  Ref Low = ScatterLane(ReduceLane(Prod), false);
  Ref High = ScatterLane(ReduceLane(HighProd), true);
  // For DstMask == 0b1111, High is already broadcast across all 256 bits so lane 1 matches directly (single sel).
  return _VInsElement(DstSize, OpSize::i128Bit, 1, DstMask == 0b1111 ? 1 : 0, Low, High);
}

void OpDispatchBuilder::VDPPOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);

  Ref Result {};
  if (ElementSize == OpSize::i32Bit && DstSize == OpSize::i256Bit) {
    // 256-bit DPPS isn't handled by the 128-bit solution.
    Result = VDPPSOpImpl(Op, Op->Src[0], Op->Src[1], Op->Src[2]);
  } else {
    Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

    Result = DPPOpImpl(DstSize, Src1, Src2, Op->Src[2].Literal(), ElementSize);
  }

  // We don't need to emit a _VMov to clear the upper lane, since every 128-bit return path
  // in DPPOpImpl writes a 128-bit/scalar ASIMD or SVE faddv result that architecturally zeroes [VL-1:128].
  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::MPSADBWOpImpl(IR::OpSize SrcSize, Ref Src1, Ref Src2, uint8_t Select) {
  if (SrcSize == OpSize::i128Bit) {
    constexpr auto Size = OpSize::i128Bit;
    if (IsVectorKnownZero(Src1)) {
      // Every window is zero. Sum each group of four reference bytes and
      // broadcast the selected sum (at most 1020) from its low halfword.
      Ref Pairs = _VUAddLP(Size, OpSize::i8Bit, Src2);
      Ref Groups = _VUAddLP(Size, OpSize::i16Bit, Pairs);
      return _VDupElement(Size, OpSize::i16Bit, Groups, (Select & 3) * 2);
    }
    if (IsVectorKnownZero(Src2)) {
      // With a zero reference, form all adjacent byte sums, then add the
      // sums two positions apart for the eight overlapping four-byte windows.
      Ref Even = _VUAddLP(Size, OpSize::i8Bit, Src1);
      Ref Odd = _VUAddLP(Size, OpSize::i8Bit, _VExtr(Size, OpSize::i8Bit, Src1, Src1, 1));
      Ref Pairs = _VZip(Size, OpSize::i16Bit, Even, Odd);
      Ref High = _VZip2(Size, OpSize::i16Bit, Even, Odd);
      const uint8_t Start = Select & 4;
      Ref Low = Start ? _VExtr(Size, OpSize::i16Bit, High, Pairs, Start) : Pairs;
      return _VAdd(Size, OpSize::i16Bit, Low, _VExtr(Size, OpSize::i16Bit, High, Pairs, Start + 2));
    }
  }

  const auto LaneHelper = [this](uint32_t Selector_Src1, uint32_t Selector_Src2, Ref Src1, Ref Src2) {
    // Lane i (0..7) computes sum_{j=0..3} |Src1.b[Selector_Src1 + i + j] - Src2.b[Selector_Src2*4 + j]|.
    // Broadcast each of the 4 reference bytes into 8B and accumulate the 4 shifted
    // windows in a 2-wide balanced UABDL+UABAL tree + VAdd (max sum = 4*255 = 1020),
    // keeping critical-path depth to 2 UABDL/UABAL + 1 VAdd.
    // Compute the shifted Src1 windows first so Src1 is dead at Acc0/Acc1 and Dst coalesces cleanly.
    const uint8_t BBase = Selector_Src2 * 4;
    Ref A0 = Selector_Src1 ? _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src1, Src1, Selector_Src1 + 0) : Src1;
    Ref A1 = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src1, Src1, Selector_Src1 + 1);
    Ref A2 = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src1, Src1, Selector_Src1 + 2);
    Ref A3 = _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src1, Src1, Selector_Src1 + 3);

    Ref B0 = _VDupElement(OpSize::i64Bit, OpSize::i8Bit, Src2, BBase + 0);
    Ref Acc0 = _VUABDL(OpSize::i128Bit, OpSize::i8Bit, A0, B0);
    Ref B1 = _VDupElement(OpSize::i64Bit, OpSize::i8Bit, Src2, BBase + 1);
    Acc0 = _VUABAL(OpSize::i128Bit, OpSize::i8Bit, Acc0, A1, B1);
    Ref B2 = _VDupElement(OpSize::i64Bit, OpSize::i8Bit, Src2, BBase + 2);
    Ref Acc1 = _VUABDL(OpSize::i128Bit, OpSize::i8Bit, A2, B2);
    Ref B3 = _VDupElement(OpSize::i64Bit, OpSize::i8Bit, Src2, BBase + 3);
    Acc1 = _VUABAL(OpSize::i128Bit, OpSize::i8Bit, Acc1, A3, B3);
    return _VAdd(OpSize::i128Bit, OpSize::i16Bit, Acc0, Acc1);
  };

  const auto Is128Bit = SrcSize == OpSize::i128Bit;

  // Src1 needs to be in byte offset
  const uint8_t Select_Src1_Low = ((Select & 0b100) >> 2) * 32 / 8;
  const uint8_t Select_Src2_Low = Select & 0b11;

  Ref Lower = LaneHelper(Select_Src1_Low, Select_Src2_Low, Src1, Src2);
  if (Is128Bit) {
    return Lower;
  }

  const uint8_t Select_Src1_High = ((Select & 0b100000) >> 5) * 32 / 8;
  const uint8_t Select_Src2_High = (Select & 0b11000) >> 3;

  Ref UpperSrc1 = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src1, 1);
  Ref UpperSrc2 = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src2, 1);
  Ref Upper = LaneHelper(Select_Src1_High, Select_Src2_High, UpperSrc1, UpperSrc2);
  return _VInsElement(OpSize::i256Bit, OpSize::i128Bit, 1, 0, Lower, Upper);
}

void OpDispatchBuilder::MPSADBWOp(OpcodeArgs) {
  const uint8_t Select = Op->Src[1].Literal();
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src1 = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result = MPSADBWOpImpl(SrcSize, Src1, Src2, Select);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::VMPSADBWOp(OpcodeArgs) {
  const uint8_t Select = Op->Src[2].Literal();
  const auto SrcSize = OpSizeFromSrc(Op);
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = MPSADBWOpImpl(SrcSize, Src1, Src2, Select);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VINSERTOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i128Bit, Op->Flags);

  const auto Selector = Op->Src[2].Literal() & 1;
  Ref Result = _VInsElement(DstSize, OpSize::i128Bit, Selector, 0, Src1, Src2);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VCVTPH2PSOp(OpcodeArgs) {
  // In the event that a memory operand is used as the source operand,
  // the access width will always be half the size of the destination vector width
  // (i.e. 128-bit vector -> 64-bit mem, 256-bit vector -> 128-bit mem)
  const auto DstSize = OpSizeFromDst(Op);
  const auto SrcLoadSize = Op->Src[0].IsGPR() ? DstSize : IR::SizeToOpSize(IR::OpSizeToSize(DstSize) / 2);

  Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcLoadSize, Op->Flags);
  Ref Result = _Vector_FToF(DstSize, OpSize::i32Bit, Src, OpSize::i16Bit);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VCVTPS2PHOp(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto StoreSize = Op->Dest.IsGPR() ? OpSize::i128Bit : IR::SizeToOpSize(IR::OpSizeToSize(SrcSize) / 2);

  const auto Imm8 = Op->Src[1].Literal();
  const auto UseMXCSR = (Imm8 & 0b100) != 0;

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref Result = nullptr;
  if (UseMXCSR) {
    Result = _Vector_FToF(SrcSize, OpSize::i16Bit, Src, OpSize::i32Bit);
  } else {
    // No ARM float conversion instructions allow passing in
    // a rounding mode as an immediate. All of them depend on
    // the RM field in the FPCR. And so! We have to do some ugly
    // rounding mode shuffling.
    const auto NewRMode = Imm8 & 0b11;
    Ref SavedFPCR = _PushRoundingMode(NewRMode);

    Result = _Vector_FToF(SrcSize, OpSize::i16Bit, Src, OpSize::i32Bit);
    _PopRoundingMode(SavedFPCR);
  }

  // We need to eliminate upper junk if we're storing into a register with
  // a 256-bit source (VCVTPS2PH's destination for registers is an XMM).
  if (Op->Src[0].IsGPR() && SrcSize == OpSize::i256Bit) {
    Result = _VMov(OpSize::i128Bit, Result);
  }

  StoreResultFPR_WithOpSize(Op, Op->Dest, Result, StoreSize);
}

void OpDispatchBuilder::VPERM2Op(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  const auto Selector = Op->Src[2].Literal();
  const bool LowZero = (Selector & 0b00001000) != 0;
  const bool HighZero = (Selector & 0b10000000) != 0;
  const uint8_t LowSel = Selector & 0b11;
  const uint8_t HighSel = (Selector >> 4) & 0b11;

  Ref Result {};
  if (LowZero && HighZero) {
    Result = LoadZeroVector(DstSize);
  } else if (HighZero) {
    Ref LowSrc = LowSel < 2 ? Src1 : Src2;
    if ((LowSel & 1) == 0) {
      Result = _VMov(OpSize::i128Bit, LowSrc);
    } else {
      Result = _VMov(OpSize::i128Bit, _VDupElement(DstSize, OpSize::i128Bit, LowSrc, 1));
    }
  } else if (LowZero) {
    Ref Zero = LoadZeroVector(DstSize);
    Ref HighSrc = HighSel < 2 ? Src1 : Src2;
    Result = _VInsElement(DstSize, OpSize::i128Bit, 1, HighSel & 1, Zero, HighSrc);
  } else {
    Ref LowSrc = LowSel < 2 ? Src1 : Src2;
    Ref HighSrc = HighSel < 2 ? Src1 : Src2;
    const uint32_t LowIdx = LowSel & 1;
    const uint32_t HighIdx = HighSel & 1;

    if (LowSrc == HighSrc && LowIdx == HighIdx) {
      Result = _VDupElement(DstSize, OpSize::i128Bit, LowSrc, LowIdx);
    } else if (LowSrc == HighSrc && LowIdx == 0 && HighIdx == 1) {
      Result = LowSrc;
    } else if (LowIdx == 0 && HighIdx == 1) {
      // Low lane already in position 0, high lane already in position 1 -> single SVE sel.
      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 1, LowSrc, HighSrc);
    } else if (LowIdx == 1 && HighIdx == 0) {
      // Swap/cross lanes via 16-byte SVE ext ([HighSrc[0], LowSrc[1]]).
      Result = _VExtr(DstSize, OpSize::i8Bit, HighSrc, LowSrc, 16);
    } else if (LowIdx == 0) {
      // HighIdx == 0: keep LowSrc[0] in lane 0, insert HighSrc[0] into lane 1.
      Result = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, LowSrc, HighSrc);
    } else {
      // LowIdx == 1 && HighIdx == 1: keep HighSrc[1] in lane 1, insert LowSrc[1] into lane 0.
      Result = _VInsElement(DstSize, OpSize::i128Bit, 0, 1, HighSrc, LowSrc);
    }
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::VPERMDIndices(OpSize DstSize, Ref Indices, Ref IndexMask, Ref Repeating3210) {
  // Get rid of any junk unrelated to the relevant selector index bits (bits [2:0])
  Ref SanitizedIndices = _VAnd(DstSize, Indices, IndexMask);

  // Build up the broadcasted index mask. e.g. On x86-64, the selector index
  // is always in the lower 3 bits of a 32-bit element. However, in order to
  // build up a vector we can use with the ARMv8 TBL instruction, we need the
  // selector index for each particular element to be within each byte of the
  // 32-bit element.
  //
  // We can do this by TRN-ing the selector index vector twice. Once using byte elements
  // then once more using half-word elements.
  //
  // The first pass creates the half-word elements, and then the second pass uses those
  // halfword elements to place the indices in the top part of the 32-bit element.
  //
  // e.g. Consider a selector vector with indices in 32-bit elements like:
  //
  // ╔═══════════╗╔═══════════╗╔═══════════╗╔═══════════╗╔═══════════╗╔═══════════╗╔═══════════╗╔═══════════╗
  // ║     4     ║║     1     ║║     2     ║║     6     ║║     7     ║║     0     ║║     3     ║║     5     ║
  // ╚═══════════╝╚═══════════╝╚═══════════╝╚═══════════╝╚═══════════╝╚═══════════╝╚═══════════╝╚═══════════╝
  //
  // TRNing once using byte elements by itself will create a vector with 8-bit elements like:
  // ╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗
  // ║ 0 ║║ 0 ║║ 4 ║║ 4 ║║ 0 ║║ 0 ║║ 1 ║║ 1 ║║ 0 ║║ 0 ║║ 2 ║║ 2 ║║ 0 ║║ 0 ║║ 6 ║║ 6 ║║ 0 ║║ 0 ║║ 7 ║║ 7 ║║ 0 ║║ 0 ║║ 0 ║║ 0 ║║ 0 ║║ 0 ║║ 3 ║║ 3 ║║ 0 ║║ 0 ║║ 5 ║║ 5 ║
  // ╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝
  //
  // TRNing once using half-word elements by itself will then transform the vector into:
  // ╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗╔═══╗
  // ║ 4 ║║ 4 ║║ 4 ║║ 4 ║║ 1 ║║ 1 ║║ 1 ║║ 1 ║║ 2 ║║ 2 ║║ 2 ║║ 2 ║║ 6 ║║ 6 ║║ 6 ║║ 6 ║║ 7 ║║ 7 ║║ 7 ║║ 7 ║║ 0 ║║ 0 ║║ 0 ║║ 0 ║║ 3 ║║ 3 ║║ 3 ║║ 3 ║║ 5 ║║ 5 ║║ 5 ║║ 5 ║
  // ╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝╚═══╝
  //
  // Cool! We now have everything we need to take this further.

  Ref IndexTrn1 = _VTrn(DstSize, OpSize::i8Bit, SanitizedIndices, SanitizedIndices);
  Ref IndexTrn2 = _VTrn(DstSize, OpSize::i16Bit, IndexTrn1, IndexTrn1);

  // Now that we have the indices set up, now we need to multiply each
  // element by 4 to convert the elements into byte indices rather than
  // 32-bit word indices.
  //
  // e.g. We turn our vector into:
  // ╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗
  // ║ 16 ║║ 16 ║║ 16 ║║ 16 ║║ 4  ║║ 4  ║║ 4  ║║ 4  ║║ 8  ║║ 8  ║║ 8  ║║ 8  ║║ 24 ║║ 24 ║║ 24 ║║ 24 ║║ 28 ║║ 28 ║║ 28 ║║ 28 ║║ 0  ║║ 0  ║║ 00 ║║ 0  ║║ 12 ║║ 12 ║║ 12 ║║ 12 ║║ 20 ║║ 20 ║║ 20 ║║ 20 ║
  // ╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝
  //
  Ref ShiftedIndices = _VShlI(DstSize, OpSize::i8Bit, IndexTrn2, 2);

  // Now we need to add a byte vector containing [3, 2, 1, 0] repeating for the
  // entire length of it, to the index register, so that we specify the bytes
  // that make up the entire word in the source register.
  //
  // e.g. Our vector finally looks like so:
  //
  // ╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗╔════╗
  // ║ 19 ║║ 18 ║║ 17 ║║ 16 ║║ 7  ║║ 6  ║║ 5  ║║ 4  ║║ 11 ║║ 10 ║║ 9  ║║ 8  ║║ 27 ║║ 26 ║║ 25 ║║ 24 ║║ 31 ║║ 30 ║║ 29 ║║ 28 ║║ 3  ║║ 2  ║║ 01 ║║ 0  ║║ 15 ║║ 14 ║║ 13 ║║ 12 ║║ 23 ║║ 22 ║║ 21 ║║ 20 ║
  // ╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝╚════╝
  //
  // Which finally lets us permute the source vector and be done with everything.
  return _VAdd(DstSize, OpSize::i8Bit, ShiftedIndices, Repeating3210);
}

void OpDispatchBuilder::VPERMDOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);

  Ref Indices = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  // Get rid of any junk unrelated to the relevant selector index bits (bits [2:0])
  Ref IndexMask = _VectorImm(DstSize, OpSize::i32Bit, 0b111);

  Ref AddConst = Constant(0x03020100);
  Ref Repeating3210 = _VDupFromGPR(DstSize, OpSize::i32Bit, AddConst);
  Ref FinalIndices = VPERMDIndices(OpSizeFromDst(Op), Indices, IndexMask, Repeating3210);

  // Now lets finally shuffle this bad boy around.
  Ref Result = _VTBL1(DstSize, Src, FinalIndices);

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VPERMQOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  const uint8_t Selector = static_cast<uint8_t>(Op->Src[1].Literal());
  Ref Result {};

  switch (Selector) {
  case 0b11'10'01'00: Result = Src; break;
  case 0b00'00'00'00:
  case 0b01'01'01'01:
  case 0b10'10'10'10:
  case 0b11'11'11'11: Result = _VDupElement(DstSize, OpSize::i64Bit, Src, Selector & 0b11); break;
  case 0b01'01'00'00: Result = _VZip(DstSize, OpSize::i64Bit, Src, Src); break;
  case 0b11'11'10'10: Result = _VZip2(DstSize, OpSize::i64Bit, Src, Src); break;
  case 0b10'00'10'00: Result = _VUnZip(DstSize, OpSize::i64Bit, Src, Src); break;
  case 0b11'01'11'01: Result = _VUnZip2(DstSize, OpSize::i64Bit, Src, Src); break;
  case 0b10'10'00'00: Result = _VTrn(DstSize, OpSize::i64Bit, Src, Src); break;
  case 0b11'11'01'01: Result = _VTrn2(DstSize, OpSize::i64Bit, Src, Src); break;
  case 0b01'00'01'00: Result = _VDupElement(DstSize, OpSize::i128Bit, Src, 0); break;
  case 0b11'10'11'10: Result = _VDupElement(DstSize, OpSize::i128Bit, Src, 1); break;
  case 0b00'11'10'01: Result = _VExtr(DstSize, OpSize::i8Bit, Src, Src, 8); break;
  case 0b01'00'11'10: Result = _VExtr(DstSize, OpSize::i8Bit, Src, Src, 16); break;
  case 0b10'01'00'11: Result = _VExtr(DstSize, OpSize::i8Bit, Src, Src, 24); break;
  default: {
    // Construct each 128-bit half via 128-bit AdvSIMD ops from Lo = Src[127:0] and
    // lazily extracted Hi = Src[255:128], then combine with a single 128-bit SVE insert.
    // This bounds every 256-bit selector to <= 6 instructions instead of per-lane SVE BSL loops.
    const uint32_t s0 = Selector & 0b11;
    const uint32_t s1 = (Selector >> 2) & 0b11;
    const uint32_t s2 = (Selector >> 4) & 0b11;
    const uint32_t s3 = (Selector >> 6) & 0b11;

    Ref Hi {};
    auto GetHi = [&]() -> Ref {
      if (!Hi) {
        Hi = _VDupElement(DstSize, OpSize::i128Bit, Src, 1);
      }
      return Hi;
    };

    Ref Dup[4] {};
    auto GetDup = [&](uint32_t Idx) -> Ref {
      if (!Dup[Idx]) {
        Dup[Idx] = _VDupElement(DstSize, OpSize::i64Bit, Src, Idx);
      }
      return Dup[Idx];
    };

    // Build a 128-bit pair (A, B). When PreferInLane1 is true and the returned Ref is
    // 256-bit with (A, B) already placed in lane 1, InLane1 is set to true so the final
    // VInsElement(1, 1) emits a single SVE SEL with no extra 128-bit DUP.
    auto BuildHalf = [&](uint32_t A, uint32_t B, bool PreferInLane1) -> std::pair<Ref, bool> {
      if (A == 0 && B == 1) {
        return {Src, false};
      }
      if (A == 2 && B == 3) {
        return PreferInLane1 ? std::pair {Src, true} : std::pair {GetHi(), true};
      }
      if (A == B) {
        return {GetDup(A), true};
      }
      if (Dup[A]) {
        Ref D = Dup[A];
        if (B == 0) {
          return {_VZip(OpSize::i128Bit, OpSize::i64Bit, D, Src), false};
        }
        if (B == 1) {
          return {_VZip2(OpSize::i128Bit, OpSize::i64Bit, D, Src), false};
        }
        if (B == 2) {
          return {_VZip(OpSize::i128Bit, OpSize::i64Bit, D, GetHi()), false};
        }
        return {_VZip2(OpSize::i128Bit, OpSize::i64Bit, D, GetHi()), false};
      }
      if (Dup[B]) {
        Ref D = Dup[B];
        if (A == 0) {
          return {_VZip(OpSize::i128Bit, OpSize::i64Bit, Src, D), false};
        }
        if (A == 1) {
          return {_VZip2(OpSize::i128Bit, OpSize::i64Bit, Src, D), false};
        }
        if (A == 2) {
          return {_VZip(OpSize::i128Bit, OpSize::i64Bit, GetHi(), D), false};
        }
        return {_VZip2(OpSize::i128Bit, OpSize::i64Bit, GetHi(), D), false};
      }
      if (A == 1 && B == 0) {
        return {_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 8), false};
      }
      if (A == 3 && B == 2) {
        Ref H = GetHi();
        return {_VExtr(OpSize::i128Bit, OpSize::i8Bit, H, H, 8), false};
      }
      if (A == 0 && B == 2) {
        return {_VZip(OpSize::i128Bit, OpSize::i64Bit, Src, GetHi()), false};
      }
      if (A == 2 && B == 0) {
        return {_VZip(OpSize::i128Bit, OpSize::i64Bit, GetHi(), Src), false};
      }
      if (A == 1 && B == 3) {
        return {_VZip2(OpSize::i128Bit, OpSize::i64Bit, Src, GetHi()), false};
      }
      if (A == 3 && B == 1) {
        return {_VZip2(OpSize::i128Bit, OpSize::i64Bit, GetHi(), Src), false};
      }
      if (A == 1 && B == 2) {
        return {_VExtr(OpSize::i128Bit, OpSize::i8Bit, GetHi(), Src, 8), false};
      }
      if (A == 3 && B == 0) {
        return {_VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, GetHi(), 8), false};
      }
      if (A == 0 && B == 3) {
        return {_VZip(OpSize::i128Bit, OpSize::i64Bit, Src, GetDup(3)), false};
      }
      // Remaining pair: A == 2 && B == 1.
      return {_VZip2(OpSize::i128Bit, OpSize::i64Bit, GetDup(2), Src), false};
    };

    if (s0 == s2 && s1 == s3) {
      auto [Half, InLane1] = BuildHalf(s0, s1, false);
      Result = InLane1 ? Half : _VDupElement(DstSize, OpSize::i128Bit, Half, 0);
      break;
    }

    Ref Low {};
    Ref High {};
    bool HighInLane1 = false;
    if (s2 == s3) {
      std::tie(High, HighInLane1) = BuildHalf(s2, s3, true);
      Low = BuildHalf(s0, s1, false).first;
    } else {
      Low = BuildHalf(s0, s1, false).first;
      std::tie(High, HighInLane1) = BuildHalf(s2, s3, true);
    }

    Result = _VInsElement(DstSize, OpSize::i128Bit, 1, HighInLane1 ? 1 : 0, Low, High);
    break;
  }
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::VBLENDOpImpl(IR::OpSize VecSize, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint64_t Selector) {
  if (Src1 == Src2) {
    return VecSize == OpSize::i128Bit ? _VMov(OpSize::i128Bit, Src1) : Src1;
  }
  if (VecSize == OpSize::i256Bit) {
    return _VBlendImm(VecSize, ElementSize, Src1, Src2, Selector);
  }

  const auto ElementsPerLane = uint32_t(IR::NumElements(OpSize::i128Bit, ElementSize));
  const auto Mask = (1U << ElementsPerLane) - 1;
  const auto MaskedSelector = static_cast<uint8_t>(Selector & Mask);

  if (MaskedSelector == 0) {
    // 128-bit VEX blend instructions must zero the upper 128 bits of YMM.
    return _VMov(OpSize::i128Bit, Src1);
  }
  if (MaskedSelector == Mask) {
    return _VMov(OpSize::i128Bit, Src2);
  }

  if (ElementSize == OpSize::i64Bit) {
    return VectorBlendImpl(OpSize::i128Bit, ElementSize, Src1, Src2, MaskedSelector);
  }

  if (ElementSize == OpSize::i32Bit) {
    switch (MaskedSelector) {
    case 0b0110:
    case 0b1001:
      // Keep the register-only two-insert path rather than loading a constant mask.
      break;
    default: return VectorBlendImpl(OpSize::i128Bit, ElementSize, Src1, Src2, MaskedSelector);
    }
  } else if (ElementSize == OpSize::i16Bit) {
    switch (MaskedSelector) {
    case 0b0000'0011:
    case 0b0000'1100:
    case 0b0011'0000:
    case 0b1100'0000:
    case 0b1111'1100:
    case 0b1111'0011:
    case 0b1100'1111:
    case 0b0011'1111:
    case 0b0000'1111:
    case 0b1111'0000:
    case 0b0000'0111:
    case 0b0001'1111:
    case 0b1110'0000:
    case 0b1111'1000:
    case 0b0101'0101:
    case 0b1010'1010:
    case 0b0011'0011:
    case 0b1100'1100: return VectorBlendImpl(OpSize::i128Bit, ElementSize, Src1, Src2, MaskedSelector);
    default: break;
    }
  }

  // Determine which mask portion has the higher population count so we use
  // that source as the base and insert only the differing elements from the other.
  const auto NumSrc2Bits = uint32_t(std::popcount(MaskedSelector));
  const auto NumSrc1Bits = ElementsPerLane - NumSrc2Bits;
  const auto IsUsingSrc1 = NumSrc1Bits >= NumSrc2Bits;
  Ref Result = IsUsingSrc1 ? Src1 : Src2;
  Ref Source = IsUsingSrc1 ? Src2 : Src1;
  const uint32_t DiffMask = IsUsingSrc1 ? MaskedSelector : (~MaskedSelector & Mask);

  if (ElementSize == OpSize::i16Bit) {
    for (int i = 0; i < 8;) {
      if ((i & 1) == 0 && ((DiffMask >> i) & 0b11U) == 0b11U) {
        Result = _VInsElement(VecSize, OpSize::i32Bit, i / 2, i / 2, Result, Source);
        i += 2;
      } else {
        if ((DiffMask >> i) & 1U) {
          Result = _VInsElement(VecSize, OpSize::i16Bit, i, i, Result, Source);
        }
        ++i;
      }
    }
    return Result;
  }

  for (int i = 0; i < int(ElementsPerLane); i++) {
    if ((DiffMask >> i) & 1U) {
      Result = _VInsElement(VecSize, ElementSize, i, i, Result, Source);
    }
  }

  return Result;
}

void OpDispatchBuilder::VBLENDPDOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;
  const auto SelectorMask = Is256Bit ? 0b1111U : 0b11U;
  const auto Selector = Op->Src[2].Literal() & SelectorMask;

  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    StoreResultFPR(Op, Is256Bit ? Src1 : _VMov(OpSize::i128Bit, Src1));
    return;
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  if (Selector == 0) {
    Ref Result = Is256Bit ? Src1 : _VMov(OpSize::i128Bit, Src1);
    StoreResultFPR(Op, Result);
    return;
  }
  // Only the first four bits of the 8-bit immediate are used, so only check them.
  if ((Selector == 0b11 && !Is256Bit) || Selector == 0b1111) {
    Ref Result = Is256Bit ? Src2 : _VMov(OpSize::i128Bit, Src2);
    StoreResultFPR(Op, Result);
    return;
  }

  Ref Result = VBLENDOpImpl(DstSize, OpSize::i64Bit, Src1, Src2, Selector);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VPBLENDDOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;
  const auto SelectorMask = Is256Bit ? 0b1111'1111U : 0b1111U;
  const auto Selector = Op->Src[2].Literal() & SelectorMask;

  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    StoreResultFPR(Op, Is256Bit ? Src1 : _VMov(OpSize::i128Bit, Src1));
    return;
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  // Each bit in the selector chooses between Src1 and Src2.
  // If a bit is set, then we select it's corresponding 32-bit element from Src2
  // If a bit is not set, then we select it's corresponding 32-bit element from Src1

  // Cases where we can exit out early, since the selector is indicating a copy
  // of an entire input vector. Unlikely to occur, since it's slower than
  // just an equivalent vector move instruction. but just in case something
  // silly is happening, we have your back.

  if (Selector == 0) {
    Ref Result = Is256Bit ? Src1 : _VMov(OpSize::i128Bit, Src1);
    StoreResultFPR(Op, Result);
    return;
  }
  if (Selector == 0xFF && Is256Bit) {
    StoreResultFPR(Op, Src2);
    return;
  }
  // The only bits we care about from the 8-bit immediate for 128-bit operations
  // are the first four bits. We do a bitwise check here to catch cases where
  // silliness is going on and the upper bits are being set even when they'll
  // be ignored
  if (Selector == 0xF && !Is256Bit) {
    StoreResultFPR(Op, _VMov(OpSize::i128Bit, Src2));
    return;
  }

  Ref Result = VBLENDOpImpl(DstSize, OpSize::i32Bit, Src1, Src2, Selector);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VPBLENDWOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is128Bit = DstSize == OpSize::i128Bit;
  const auto Selector = Op->Src[2].Literal();

  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    StoreResultFPR(Op, Is128Bit ? _VMov(OpSize::i128Bit, Src1) : Src1);
    return;
  }

  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  if (Selector == 0) {
    Ref Result = Is128Bit ? _VMov(OpSize::i128Bit, Src1) : Src1;
    StoreResultFPR(Op, Result);
    return;
  }
  if (Selector == 0xFF) {
    Ref Result = Is128Bit ? _VMov(OpSize::i128Bit, Src2) : Src2;
    StoreResultFPR(Op, Result);
    return;
  }

  // 256-bit VPBLENDW acts as if the 8-bit selector values were also applied
  // to the upper bits, so we can just replicate the bits by forming a 16-bit
  // imm for the helper function to use.
  const auto NewSelector = Selector << 8 | Selector;

  Ref Result = VBLENDOpImpl(DstSize, OpSize::i16Bit, Src1, Src2, NewSelector);
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VZEROOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto IsVZEROALL = DstSize == OpSize::i256Bit;
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  if (IsVZEROALL) {
    // NOTE: Despite the name being VZEROALL, this will still only ever
    //       zero out up to the first 16 registers (even on AVX-512, where we have 32 registers)

    for (uint32_t i = 0; i < NumRegs; i++) {
      // Explicitly not caching named vector zero. This ensures that every register gets movi #0.0 directly.
      Ref ZeroVector = LoadUncachedZeroVector(DstSize);
      StoreXMMRegister(i, ZeroVector);
    }
  } else {
    // Likewise, VZEROUPPER will only ever zero only up to the first 16 registers

    for (uint32_t i = 0; i < NumRegs; i++) {
      Ref Reg = LoadXMMRegister(i);
      Ref Dst = _VMov(OpSize::i128Bit, Reg);
      StoreXMMRegister(i, Dst);
    }
  }
}

void OpDispatchBuilder::VPERMILImmOp(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is256Bit = DstSize == OpSize::i256Bit;
  const auto Selector = Op->Src[1].Literal() & 0xFF;

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result {};

  if (ElementSize == OpSize::i64Bit) {
    Result = SHUFOpImpl(DstSize, ElementSize, Src, Src, Selector);
  } else {
    if (Is256Bit) {
      auto UpperLane = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src, 1);

      auto Upper = Single128Bit4ByteVectorShuffle(UpperLane, Selector);
      auto Lower = Single128Bit4ByteVectorShuffle(Src, Selector);

      Result = _VInsElement(OpSize::i256Bit, OpSize::i128Bit, 1, 0, Lower, Upper);
    } else {
      Result = Single128Bit4ByteVectorShuffle(Src, Selector);
    }
  }

  if (!Is256Bit && Result == Src) {
    // Identity shuffle left the register untouched; explicitly zero upper AVX bits.
    Result = _VMov(OpSize::i128Bit, Result);
  }

  StoreResultFPR(Op, Result);
}

Ref OpDispatchBuilder::VPERMILRegOpImpl(OpSize DstSize, IR::OpSize ElementSize, Ref Src, Ref Indices) {
  const auto Is256Bit = DstSize == OpSize::i256Bit;
  const auto IsPD = ElementSize == OpSize::i64Bit;

  if (IsVectorKnownZero(Indices)) {
    if (!Is256Bit) {
      return _VDupElement(OpSize::i128Bit, ElementSize, Src, 0);
    }
    if (IsPD) {
      return _VTrn(OpSize::i256Bit, OpSize::i64Bit, Src, Src);
    }
  }
  if (!Is256Bit && IsVectorKnownAllOnes(Indices)) {
    return _VDupElement(OpSize::i128Bit, ElementSize, Src, IsPD ? 1 : 3);
  }

  if (IsPD) {
    // VPERMILPD selects lane 0 or 1 within each 128-bit half via bit 1 of each 64-bit control element.
    if (!Is256Bit) {
      Ref Shifted = _VShlI(OpSize::i128Bit, OpSize::i64Bit, Indices, 62);
      Ref Lane0 = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src, 0);
      Ref Lane1 = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src, 1);
      Ref Mask = _VCMPLTZ(OpSize::i128Bit, OpSize::i64Bit, Shifted);
      return _VBSL(OpSize::i128Bit, Mask, Lane1, Lane0);
    }

    // On 256-bit SVE, trn1/trn2 duplicate even [d0, d0, d2, d2] and odd [d1, d1, d3, d3]
    // lanes within each 128-bit half without constructing a 32-byte TBL index vector.
    Ref Shifted = _VShlI(OpSize::i256Bit, OpSize::i64Bit, Indices, 62);
    Ref Mask = _VSShrI(OpSize::i256Bit, OpSize::i64Bit, Shifted, 63);
    Ref Lane0 = _VTrn(OpSize::i256Bit, OpSize::i64Bit, Src, Src);
    Ref Lane1 = _VTrn2(OpSize::i256Bit, OpSize::i64Bit, Src, Src);
    return _VBSL(OpSize::i256Bit, Mask, Lane1, Lane0);
  }

  if (!Is256Bit) {
    // VPERMILPS selects 32-bit lanes k in [0..3] via bits [1:0] of each control element.
    // Since 4*k + 3 <= 15 < 256, k * 0x04040404 + 0x03020100 builds all four byte indices
    // [4k, 4k+1, 4k+2, 4k+3] per 32-bit lane with no inter-byte carry.
    Ref IndexMask = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0b11);
    Ref Mul4 = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 4);
    Ref Repeating3210 = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PERM_U32_BYTE_OFFSETS);
    Ref Sanitized = _VAnd(OpSize::i128Bit, Indices, IndexMask);
    Ref ByteIndices = _VMLA(OpSize::i32Bit, Sanitized, Mul4, Repeating3210);
    return _VTBL1(OpSize::i128Bit, Src, ByteIndices);
  }

  // NOTE: See implementation of VPERMD for the gist of what we do to make this work.
  //
  //       The only difference here is that we need to add 16 to the upper lane
  //       before doing the final addition to build up the indices for TBL.
  Ref IndexMask = _VectorImm(DstSize, ElementSize, 0b11);
  Ref SanitizedIndices = _VAnd(DstSize, Indices, IndexMask);

  Ref IndexTrn1 = _VTrn(DstSize, OpSize::i8Bit, SanitizedIndices, SanitizedIndices);
  Ref IndexTrn2 = _VTrn(DstSize, OpSize::i16Bit, IndexTrn1, IndexTrn1);
  Ref ShiftedIndices = _VShlI(DstSize, OpSize::i8Bit, IndexTrn2, 2);

  Ref VectorConst = _VDupFromGPR(DstSize, ElementSize, Constant(0x03020100));
  const auto ZeroRegister = LoadZeroVector(DstSize);
  Ref Vector16 = _VInsElement(DstSize, OpSize::i128Bit, 1, 0, ZeroRegister, _VectorImm(DstSize, OpSize::i8Bit, 16));
  Ref IndexOffsets = _VAdd(DstSize, OpSize::i8Bit, VectorConst, Vector16);
  Ref FinalIndices = _VAdd(DstSize, OpSize::i8Bit, IndexOffsets, ShiftedIndices);

  return _VTBL1(DstSize, Src, FinalIndices);
}

void OpDispatchBuilder::VPERMILRegOp(OpcodeArgs, IR::OpSize ElementSize) {
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Indices = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result = VPERMILRegOpImpl(OpSizeFromDst(Op), ElementSize, Src, Indices);
  StoreResultFPR(Op, Result);
}

// Packs a 128-bit vector comparison mask (0x00/0xFF per byte or 0x0000/0xFFFF per word)
// into a 64-bit GPR mask with 4 identical bits per byte lane (shrn #4) or 8 identical bits
// per word lane (xtn).
Ref OpDispatchBuilder::PCMPXSTRXPackMask(OpSize ElementSize, Ref VectorMask) {
  const uint8_t Shift = ElementSize == OpSize::i16Bit ? 0 : 4;
  Ref Narrow = _VUShrNI(OpSize::i128Bit, OpSize::i16Bit, VectorMask, Shift);
  return _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Narrow, 0);
}

// Expands a 64-bit packed mask (4 bits/byte or 8 bits/word) back into a 128-bit
// per-lane 0x00/0xFF (i8) or 0x0000/0xFFFF (i16) vector mask.
Ref OpDispatchBuilder::PCMPXSTRXExpandMask(OpSize ElementSize, Ref PackedMask) {
  Ref Packed = _VCastFromGPR(OpSize::i128Bit, OpSize::i64Bit, PackedMask);
  if (ElementSize == OpSize::i16Bit) {
    return _VSXTL(OpSize::i128Bit, OpSize::i8Bit, Packed);
  }
  Ref LowNibbles = _VShlI(OpSize::i128Bit, OpSize::i8Bit, Packed, 4);
  Ref Interleaved = _VZip(OpSize::i128Bit, OpSize::i8Bit, LowNibbles, Packed);
  return _VCMPLTZ(OpSize::i128Bit, OpSize::i8Bit, Interleaved);
}

namespace {
  uint64_t SignedAbsLength(OpSize LengthSize, uint64_t RawVal) {
    if (LengthSize == OpSize::i32Bit) {
      const int32_t SignedVal = static_cast<int32_t>(RawVal);
      return SignedVal < 0 ? (0ULL - static_cast<uint64_t>(static_cast<int64_t>(SignedVal))) : static_cast<uint64_t>(SignedVal);
    }
    const int64_t SignedVal = static_cast<int64_t>(RawVal);
    return SignedVal < 0 ? (0ULL - static_cast<uint64_t>(SignedVal)) : static_cast<uint64_t>(SignedVal);
  }
} // namespace

// Computes the 64-bit packed invalid-lane mask for an implicit-length (NUL-terminated) string:
// lanes strictly before the first NUL are 0, and lanes from the first NUL onward are all 1s.
// Bit 63 is 1 iff the string contains at least one NUL element.
Ref OpDispatchBuilder::PCMPXSTRXImplicitInvalidMask(OpSize ElementSize, Ref Src) {
  const auto* Hdr = GetOpHeader(WrapNode(Src));
  if (Hdr->Op == OP_LOADNAMEDVECTORCONSTANT && Hdr->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
    return Constant(~0ULL);
  }
  Ref NullMask = PCMPXSTRXPackMask(ElementSize, _VCMPEQZ(OpSize::i128Bit, ElementSize, Src));
  return _Or(OpSize::i64Bit, _Neg(OpSize::i64Bit, NullMask), NullMask);
}

// Computes the 64-bit packed invalid-lane mask for an explicit-length string:
// lanes < min(|RawLength|, NumElements) are 0, and remaining lanes are all 1s.
// Bit 63 is 1 iff |RawLength| < NumElements. Pure (no NZCV), constant-folded, and LICM-hoistable.
Ref OpDispatchBuilder::PCMPXSTRXExplicitInvalidMask(OpSize ElementSize, OpSize LengthSize, Ref RawLength) {
  const uint32_t NumElements = IR::NumElements(OpSize::i128Bit, ElementSize);
  const uint32_t LogN = ElementSize == OpSize::i16Bit ? 3 : 4;
  const uint32_t ShiftLog = ElementSize == OpSize::i16Bit ? 3 : 2;

  uint64_t ConstVal {};
  bool IsConst = IsValueConstant(WrapNode(RawLength), &ConstVal);
  if (!IsConst) {
    const auto* Hdr = GetOpHeader(WrapNode(RawLength));
    if (Hdr->Op == OP_BFE) {
      const auto* Bfe = Hdr->C<IROp_Bfe>();
      if (Bfe->lsb == 0 && Bfe->Width == 32 && IsValueConstant(Bfe->Src, &ConstVal)) {
        ConstVal &= 0xFFFF'FFFFULL;
        IsConst = true;
      }
    }
  }
  if (IsConst) {
    const uint64_t AbsVal = SignedAbsLength(LengthSize, ConstVal);
    return Constant(AbsVal < NumElements ? (~0ULL << (AbsVal << ShiftLog)) : 0ULL);
  }

  Ref AbsLength {};
  if (CTX->HostFeatures.SupportsCSSC) {
    AbsLength = _Abs(LengthSize, RawLength);
  } else {
    const uint32_t SignShift = IR::OpSizeAsBits(LengthSize) - 1;
    Ref MaskXor = _XorShift(LengthSize, RawLength, RawLength, ShiftType::ASR, SignShift);
    AbsLength = _SubShift(LengthSize, MaskXor, RawLength, ShiftType::ASR, SignShift);
  }

  // Diff[63] == 1 iff AbsLength < NumElements (exact for all signed inputs including INT_MIN).
  Ref Diff = LengthSize == OpSize::i32Bit ? _Sub(OpSize::i64Bit, AbsLength, _InlineConstant(NumElements)) :
                                            _Sub(OpSize::i64Bit, _Lshr(OpSize::i64Bit, AbsLength, Constant(LogN)), _InlineConstant(1));
  Ref ValidMask = _Ashr(OpSize::i64Bit, Diff, Constant(63));
  Ref Shift = _Lshl(OpSize::i64Bit, AbsLength, Constant(ShiftLog));
  return _Lshl(OpSize::i64Bit, ValidMask, Shift);
}

// Computes the 128-bit valid-lane vector mask (0xFF/0xFFFF for valid lanes, 0 for invalid)
// for an implicit-length string purely in NEON. OutFlagWord[63] == 1 iff a NUL element exists.
Ref OpDispatchBuilder::PCMPXSTRXImplicitValidVec(OpSize ElementSize, Ref Src, Ref Indices, Ref& OutFlagWord, bool& OutAllInvalid) {
  const auto* Hdr = GetOpHeader(WrapNode(Src));
  if (Hdr->Op == OP_LOADNAMEDVECTORCONSTANT && Hdr->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
    OutAllInvalid = true;
    OutFlagWord = Constant(~0ULL);
    return LoadZeroVector(OpSize::i128Bit);
  }
  OutAllInvalid = false;

  const uint32_t NumElements = IR::NumElements(OpSize::i128Bit, ElementSize);
  Ref Nulls = _VCMPEQZ(OpSize::i128Bit, ElementSize, Src);
  // NUL lanes keep their index (0..N-1); non-NUL lanes saturate to 0xFF/0xFFFF (> N-1 unsigned).
  Ref FirstNull = _VUMinV(OpSize::i128Bit, ElementSize, _VOrn(OpSize::i128Bit, Indices, Nulls));
  Ref FirstNullGPR = _VExtractToGPR(OpSize::i128Bit, ElementSize, FirstNull, 0);
  OutFlagWord = _Sub(OpSize::i64Bit, FirstNullGPR, _InlineConstant(NumElements));
  return _VUCMPGT(OpSize::i128Bit, ElementSize, _VDupElement(OpSize::i128Bit, ElementSize, FirstNull, 0), Indices);
}

// Computes the 128-bit valid-lane vector mask for an explicit-length string using pure,
// non-flag, LICM-hoistable ops. OutFlagWord[63] == 1 iff |RawLength| < NumElements.
Ref OpDispatchBuilder::PCMPXSTRXExplicitValidVec(OpSize ElementSize, OpSize LengthSize, Ref RawLength, Ref Indices, Ref& OutFlagWord,
                                                 bool& OutAllValid, bool& OutAllInvalid) {
  const uint32_t NumElements = IR::NumElements(OpSize::i128Bit, ElementSize);
  const uint32_t LogN = ElementSize == OpSize::i16Bit ? 3 : 4;

  uint64_t ConstVal {};
  bool IsConst = IsValueConstant(WrapNode(RawLength), &ConstVal);
  if (!IsConst) {
    const auto* Hdr = GetOpHeader(WrapNode(RawLength));
    if (Hdr->Op == OP_BFE) {
      const auto* Bfe = Hdr->C<IROp_Bfe>();
      if (Bfe->lsb == 0 && Bfe->Width == 32 && IsValueConstant(Bfe->Src, &ConstVal)) {
        ConstVal &= 0xFFFF'FFFFULL;
        IsConst = true;
      }
    }
  }
  if (IsConst) {
    const uint64_t AbsVal = SignedAbsLength(LengthSize, ConstVal);
    if (AbsVal >= NumElements) {
      OutAllValid = true;
      OutAllInvalid = false;
      OutFlagWord = Constant(0);
      return nullptr;
    }
    if (AbsVal == 0) {
      OutAllValid = false;
      OutAllInvalid = true;
      OutFlagWord = Constant(~0ULL);
      return LoadZeroVector(OpSize::i128Bit);
    }
    OutAllValid = false;
    OutAllInvalid = false;
    OutFlagWord = Constant(~0ULL);
    return _VUCMPGT(OpSize::i128Bit, ElementSize, _VectorImm(OpSize::i128Bit, ElementSize, AbsVal), Indices);
  }

  OutAllValid = false;
  OutAllInvalid = false;

  Ref AbsLength {};
  if (CTX->HostFeatures.SupportsCSSC) {
    AbsLength = _Abs(LengthSize, RawLength);
  } else {
    const uint32_t SignShift = IR::OpSizeAsBits(LengthSize) - 1;
    Ref MaskXor = _XorShift(LengthSize, RawLength, RawLength, ShiftType::ASR, SignShift);
    AbsLength = _SubShift(LengthSize, MaskXor, RawLength, ShiftType::ASR, SignShift);
  }

  Ref Diff = LengthSize == OpSize::i32Bit ? _Sub(OpSize::i64Bit, AbsLength, _InlineConstant(NumElements)) :
                                            _Sub(OpSize::i64Bit, _Lshr(OpSize::i64Bit, AbsLength, Constant(LogN)), _InlineConstant(1));
  OutFlagWord = Diff;

  Ref SatLen {};
  if (CTX->HostFeatures.SupportsCSSC) {
    SatLen = _UMin(LengthSize, AbsLength, _InlineConstant(NumElements));
  } else {
    // When AbsLength < NumElements, ShortMask is ~0 so SatLen = AbsLength; otherwise
    // ShortMask is 0 so SatLen = ~0 (low element 0xFF/0xFFFF, strictly > all Indices unsigned).
    Ref ShortMask = _Ashr(OpSize::i64Bit, Diff, Constant(63));
    SatLen = _Ornror(OpSize::i64Bit, AbsLength, ShortMask, 0);
  }
  return _VUCMPGT(OpSize::i128Bit, ElementSize, _VDupFromGPR(OpSize::i128Bit, ElementSize, SatLen), Indices);
}

void OpDispatchBuilder::PCMPXSTRXOpImpl(OpcodeArgs, bool IsExplicit, bool IsMask, bool IsAVX) {
  const uint16_t Control = Op->Src[1].Literal();

  // NOTE: Unlike most other SSE/AVX instructions, the SSE4.2 string and text
  //       instructions do *not* require memory operands to be aligned on a 16 byte
  //       boundary (see "Other Exceptions" descriptions for the relevant
  //       instructions in the Intel Software Development Manual).
  //
  //       So, we specify Src2 as having an alignment of 1 to indicate this.
  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Op->Dest, OpSize::i128Bit, Op->Flags);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i128Bit, Op->Flags, {.Align = OpSize::i8Bit});

  // Parse the immediate control bits.
  // See section 4.1 in Intel SDM for details.
  const auto Format = static_cast<CPU::SourceData>(Control & 0b11);
  const auto Aggregation = static_cast<CPU::AggregationOp>((Control >> 2) & 0b11);
  const auto Polarity = static_cast<CPU::Polarity>((Control >> 4) & 0b11);
  const bool OutputSelection = (Control & (1 << 6)) != 0;

  // Helper constants
  const bool IsWords = Format == CPU::SourceData::U16 || Format == CPU::SourceData::S16;
  const bool IsSigned = Format == CPU::SourceData::S8 || Format == CPU::SourceData::S16;
  const auto ElementSize = IsWords ? OpSize::i16Bit : OpSize::i8Bit;
  const uint32_t NumElements = IR::NumElements(OpSize::i128Bit, ElementSize);
  const uint32_t ShiftLog = IsWords ? 3 : 2;
  const uint32_t ShiftStep = IsWords ? 8 : 4;
  const auto LengthSize = OpSizeFromSrc(Op);

  auto SanitizeSrc1 = [&](Ref Src1InvalidMask, bool Inv1IsConstZero) -> Ref {
    if (Inv1IsConstZero) {
      return Src1;
    }
    Ref Inv1Vec = PCMPXSTRXExpandMask(ElementSize, Src1InvalidMask);
    Ref Elem0 = _VDupElement(OpSize::i128Bit, ElementSize, Src1, 0);
    return _VBSL(OpSize::i128Bit, Inv1Vec, Elem0, Src1);
  };

  // Paired 2-wide NEON reduction for i16 EqualAny: keeps peak dynamic FPRs at 5 so LICM can
  // hoist all 8 lane broadcasts into pinned registers with zero internal branches.
  auto EqualAnyWordsVec = [&](Ref SanitizedSrc1) -> Ref {
    Ref Acc {};
    for (uint32_t i = 0; i < 8; i += 2) {
      Ref E0 = _VDupElement(OpSize::i128Bit, OpSize::i16Bit, SanitizedSrc1, i);
      Ref M0 = _VCMPEQ(OpSize::i128Bit, OpSize::i16Bit, Src2, E0);
      Ref E1 = _VDupElement(OpSize::i128Bit, OpSize::i16Bit, SanitizedSrc1, i + 1);
      Ref M1 = _VCMPEQ(OpSize::i128Bit, OpSize::i16Bit, Src2, E1);
      Ref Pair = _VOr(OpSize::i128Bit, M0, M1);
      Acc = Acc ? _VOr(OpSize::i128Bit, Acc, Pair) : Pair;
    }
    return Acc;
  };

  Ref MatchesForFlags {};
  Ref Src1FlagWord {};
  Ref Src2FlagWord {};
  bool MatchesZeroTested = false;

  // PCMP*STRM for EqualEach/EqualAny/Ranges stays purely in NEON with zero SIMD<->GPR round-trips
  // when flags are dead. PCMP*STRI and EqualOrdered use the packed 64-bit GPR mask domain.
  if (IsMask && Aggregation != CPU::AggregationOp::EqualOrdered) {
    Ref Indices =
      LoadAndCacheNamedVectorConstant(OpSize::i128Bit, IsWords ? NAMED_VECTOR_INCREMENTAL_U16_INDEX : NAMED_VECTOR_INCREMENTAL_U8_INDEX);

    bool Valid2AllValid = false;
    bool Valid2AllInvalid = false;
    Ref Valid2Vec {};
    if (IsExplicit) {
      Valid2Vec = PCMPXSTRXExplicitValidVec(ElementSize, LengthSize, LoadGPRRegister(X86State::REG_RDX), Indices, Src2FlagWord,
                                            Valid2AllValid, Valid2AllInvalid);
    } else {
      Valid2Vec = PCMPXSTRXImplicitValidVec(ElementSize, Src2, Indices, Src2FlagWord, Valid2AllInvalid);
    }

    auto ApplyVecPolarity = [&](Ref RawVec) -> Ref {
      if (Valid2AllInvalid) {
        return Polarity == CPU::Polarity::Negative ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) : LoadZeroVector(OpSize::i128Bit);
      }
      if (Valid2AllValid) {
        return (Polarity == CPU::Polarity::Negative || Polarity == CPU::Polarity::NegativeMasked) ? _VNot(OpSize::i128Bit, RawVec) : RawVec;
      }
      if (Polarity == CPU::Polarity::Negative) {
        return _VNot(OpSize::i128Bit, _VAnd(OpSize::i128Bit, RawVec, Valid2Vec));
      }
      if (Polarity == CPU::Polarity::NegativeMasked) {
        return _VAndn(OpSize::i128Bit, Valid2Vec, RawVec);
      }
      return _VAnd(OpSize::i128Bit, RawVec, Valid2Vec);
    };

    Ref VecMatches {};
    switch (Aggregation) {
    case CPU::AggregationOp::EqualEach: {
      bool Valid1AllValid = false;
      bool Valid1AllInvalid = false;
      Ref Valid1Vec {};
      if (IsExplicit) {
        Valid1Vec = PCMPXSTRXExplicitValidVec(ElementSize, LengthSize, LoadGPRRegister(X86State::REG_RAX), Indices, Src1FlagWord,
                                              Valid1AllValid, Valid1AllInvalid);
      } else {
        Valid1Vec = PCMPXSTRXImplicitValidVec(ElementSize, Src1, Indices, Src1FlagWord, Valid1AllInvalid);
      }

      if (Valid1AllValid && Valid2AllValid) {
        Ref Equal = _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2);
        VecMatches = (Polarity == CPU::Polarity::Negative || Polarity == CPU::Polarity::NegativeMasked) ? _VNot(OpSize::i128Bit, Equal) : Equal;
      } else if (Valid1AllInvalid) {
        if (Polarity == CPU::Polarity::NegativeMasked) {
          VecMatches = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
        } else if (Polarity == CPU::Polarity::Negative) {
          VecMatches = Valid2AllValid ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) : Valid2Vec;
        } else {
          VecMatches = Valid2AllValid   ? LoadZeroVector(OpSize::i128Bit) :
                       Valid2AllInvalid ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) :
                                          _VNot(OpSize::i128Bit, Valid2Vec);
        }
      } else if (Valid2AllInvalid) {
        if (Polarity == CPU::Polarity::Negative) {
          VecMatches = Valid1AllValid ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) : Valid1Vec;
        } else {
          VecMatches = Valid1AllValid ? LoadZeroVector(OpSize::i128Bit) : _VNot(OpSize::i128Bit, Valid1Vec);
        }
      } else if (Valid1AllValid) {
        Ref Equal = _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2);
        if (Polarity == CPU::Polarity::Negative) {
          VecMatches = _VNot(OpSize::i128Bit, _VAnd(OpSize::i128Bit, Equal, Valid2Vec));
        } else if (Polarity == CPU::Polarity::NegativeMasked) {
          VecMatches = _VAndn(OpSize::i128Bit, Valid2Vec, Equal);
        } else {
          VecMatches = _VAnd(OpSize::i128Bit, Equal, Valid2Vec);
        }
      } else if (Valid2AllValid) {
        Ref Equal = _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2);
        Ref Match = _VAnd(OpSize::i128Bit, Equal, Valid1Vec);
        VecMatches = (Polarity == CPU::Polarity::Negative || Polarity == CPU::Polarity::NegativeMasked) ? _VNot(OpSize::i128Bit, Match) : Match;
      } else {
        Ref Equal = _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2);
        if (Polarity == CPU::Polarity::Negative) {
          // (V1 & ~Equal) | (V1 ^ V2)
          VecMatches = _VOr(OpSize::i128Bit, _VAndn(OpSize::i128Bit, Valid1Vec, Equal), _VXor(OpSize::i128Bit, Valid1Vec, Valid2Vec));
        } else if (Polarity == CPU::Polarity::NegativeMasked) {
          // (V2 & ~Equal) | ~V1
          VecMatches = _VOrn(OpSize::i128Bit, _VAndn(OpSize::i128Bit, Valid2Vec, Equal), Valid1Vec);
        } else {
          // (Equal | ~V1) & ~(V1 ^ V2)
          VecMatches = _VAndn(OpSize::i128Bit, _VOrn(OpSize::i128Bit, Equal, Valid1Vec), _VXor(OpSize::i128Bit, Valid1Vec, Valid2Vec));
        }
      }
      break;
    }
    case CPU::AggregationOp::EqualAny: {
      Ref RawVec {};
      if (IsWords) {
        bool Valid1AllValid = false;
        bool Valid1AllInvalid = false;
        Ref Valid1Vec = IsExplicit ? PCMPXSTRXExplicitValidVec(OpSize::i16Bit, LengthSize, LoadGPRRegister(X86State::REG_RAX), Indices,
                                                               Src1FlagWord, Valid1AllValid, Valid1AllInvalid) :
                                     PCMPXSTRXImplicitValidVec(OpSize::i16Bit, Src1, Indices, Src1FlagWord, Valid1AllInvalid);
        if (Valid1AllInvalid) {
          RawVec = LoadZeroVector(OpSize::i128Bit);
        } else {
          Ref SanitizedSrc1 =
            Valid1AllValid ? Src1 : _VBSL(OpSize::i128Bit, Valid1Vec, Src1, _VDupElement(OpSize::i128Bit, OpSize::i16Bit, Src1, 0));
          RawVec = EqualAnyWordsVec(SanitizedSrc1);
          if (!Valid1AllValid) {
            RawVec = _VAnd(OpSize::i128Bit, RawVec, _VDupElement(OpSize::i128Bit, OpSize::i16Bit, Valid1Vec, 0));
          }
        }
      } else if (!IsExplicit) {
        bool Valid1AllInvalid = false;
        Ref Valid1Vec = PCMPXSTRXImplicitValidVec(OpSize::i8Bit, Src1, Indices, Src1FlagWord, Valid1AllInvalid);
        if (Valid1AllInvalid) {
          RawVec = LoadZeroVector(OpSize::i128Bit);
        } else {
          Ref SanitizedSrc1 = _VBSL(OpSize::i128Bit, Valid1Vec, Src1, _VDupElement(OpSize::i128Bit, OpSize::i8Bit, Src1, 0));
          Ref Src1InvalidMask = _Not(OpSize::i64Bit, PCMPXSTRXPackMask(OpSize::i8Bit, Valid1Vec));
          Src1FlagWord = Src1InvalidMask;
          RawVec = _AllocateFPR(OpSize::i128Bit, OpSize::i8Bit);
          Ref Temp = _AllocateFPR(OpSize::i128Bit, OpSize::i8Bit);
          _VStringEqualAny(OpSize::i8Bit, SanitizedSrc1, Src2, Src1InvalidMask, RawVec, Temp);
        }
      } else {
        Ref Src1InvalidMask = PCMPXSTRXExplicitInvalidMask(OpSize::i8Bit, LengthSize, LoadGPRRegister(X86State::REG_RAX));
        Src1FlagWord = Src1InvalidMask;

        uint64_t Inv1Const {};
        const bool Inv1IsConst = IsValueConstant(WrapNode(Src1InvalidMask), &Inv1Const);
        if (Inv1IsConst && Inv1Const == ~0ULL) {
          RawVec = LoadZeroVector(OpSize::i128Bit);
        } else {
          const bool Inv1IsZero = Inv1IsConst && Inv1Const == 0ULL;
          Ref SanitizedSrc1 = SanitizeSrc1(Src1InvalidMask, Inv1IsZero);
          RawVec = _AllocateFPR(OpSize::i128Bit, OpSize::i8Bit);
          Ref Temp = _AllocateFPR(OpSize::i128Bit, OpSize::i8Bit);
          _VStringEqualAny(OpSize::i8Bit, SanitizedSrc1, Src2, Src1InvalidMask, RawVec, Temp);
        }
      }
      VecMatches = ApplyVecPolarity(RawVec);
      break;
    }
    case CPU::AggregationOp::Ranges: {
      Ref Src1InvalidMask = IsExplicit ? PCMPXSTRXExplicitInvalidMask(ElementSize, LengthSize, LoadGPRRegister(X86State::REG_RAX)) :
                                         PCMPXSTRXImplicitInvalidMask(ElementSize, Src1);
      Src1FlagWord = Src1InvalidMask;

      uint64_t Inv1Const {};
      const bool Inv1IsConst = IsValueConstant(WrapNode(Src1InvalidMask), &Inv1Const);
      Ref RawVec {};
      if (Inv1IsConst && ((Inv1Const >> ShiftStep) & 1ULL) != 0) {
        RawVec = LoadZeroVector(OpSize::i128Bit);
      } else {
        RawVec = _AllocateFPR(OpSize::i128Bit, ElementSize);
        Ref Temp = _AllocateFPR(OpSize::i128Bit, ElementSize);
        _VStringRanges(ElementSize, Src1, Src2, Src1InvalidMask, IsSigned, RawVec, Temp);
      }
      VecMatches = ApplyVecPolarity(RawVec);
      break;
    }
    case CPU::AggregationOp::EqualOrdered: FEX_UNREACHABLE;
    }

    Ref Result {};
    if (OutputSelection) {
      Result = VecMatches;
      MatchesForFlags = PCMPXSTRXPackMask(ElementSize, VecMatches);
    } else {
      Ref BitPositions = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_MOVMASKB);
      if (IsWords) {
        Ref Narrow = _VUShrNI(OpSize::i128Bit, OpSize::i16Bit, VecMatches, 0);
        Ref Weighted = _VAnd(OpSize::i64Bit, Narrow, BitPositions);
        Result = _VAddV(OpSize::i128Bit, OpSize::i8Bit, Weighted);
      } else {
        Ref Zero = LoadZeroVector(OpSize::i128Bit);
        Ref Weighted = _VAnd(OpSize::i128Bit, VecMatches, BitPositions);
        Result = _VAddP(OpSize::i128Bit, OpSize::i8Bit, Weighted, Zero);
        Result = _VAddP(OpSize::i128Bit, OpSize::i8Bit, Result, Zero);
        Result = _VAddP(OpSize::i128Bit, OpSize::i8Bit, Result, Zero);
      }
      MatchesForFlags = _VExtractToGPR(OpSize::i128Bit, IsWords ? OpSize::i8Bit : OpSize::i16Bit, Result, 0);
    }
    StoreXMMRegister_WithAVXInsert(IsAVX ? VectorOpType::AVX : VectorOpType::SSE, 0, Result);
  } else {
    // Compute 64-bit packed invalid-lane masks (4 bits/lane for i8, 8 bits/lane for i16).
    // Bit 63 of Src1InvalidMask / Src2InvalidMask directly equals SF / ZF.
    Ref Src1InvalidMask {};
    Ref Src2InvalidMask {};
    if (IsExplicit) {
      Src1InvalidMask = PCMPXSTRXExplicitInvalidMask(ElementSize, LengthSize, LoadGPRRegister(X86State::REG_RAX));
      Src2InvalidMask = PCMPXSTRXExplicitInvalidMask(ElementSize, LengthSize, LoadGPRRegister(X86State::REG_RDX));
    } else {
      Src1InvalidMask = PCMPXSTRXImplicitInvalidMask(ElementSize, Src1);
      Src2InvalidMask = PCMPXSTRXImplicitInvalidMask(ElementSize, Src2);
    }
    Src1FlagWord = Src1InvalidMask;
    Src2FlagWord = Src2InvalidMask;

    uint64_t Inv1Const {};
    uint64_t Inv2Const {};
    const bool Inv1IsConst = IsValueConstant(WrapNode(Src1InvalidMask), &Inv1Const);
    const bool Inv2IsConst = IsValueConstant(WrapNode(Src2InvalidMask), &Inv2Const);
    const bool Inv1IsZero = Inv1IsConst && Inv1Const == 0ULL;
    const bool Inv1IsAllOnes = Inv1IsConst && Inv1Const == ~0ULL;
    const bool Inv2IsZero = Inv2IsConst && Inv2Const == 0ULL;
    const bool Inv2IsAllOnes = Inv2IsConst && Inv2Const == ~0ULL;

    auto ApplyGPRPolarity = [&](Ref RawMatches, Ref EffectiveInv2, bool EffInv2Zero, bool EffInv2AllOnes) -> Ref {
      if (EffInv2AllOnes) {
        return Polarity == CPU::Polarity::Negative ? Constant(~0ULL) : Constant(0ULL);
      }
      if (EffInv2Zero) {
        return (Polarity == CPU::Polarity::Negative || Polarity == CPU::Polarity::NegativeMasked) ? _Not(OpSize::i64Bit, RawMatches) : RawMatches;
      }
      if (Polarity == CPU::Polarity::Negative) {
        // ~(Raw & ~Inv2) == Inv2 | ~Raw
        return _Ornror(OpSize::i64Bit, EffectiveInv2, RawMatches, 0);
      }
      if (Polarity == CPU::Polarity::NegativeMasked) {
        // (Raw & ~Inv2) ^ ~Inv2 == ~(Raw | Inv2)
        return _Not(OpSize::i64Bit, _Or(OpSize::i64Bit, RawMatches, EffectiveInv2));
      }
      // Raw & ~Inv2
      return _Andn(OpSize::i64Bit, RawMatches, EffectiveInv2);
    };

    Ref Matches {};
    switch (Aggregation) {
    case CPU::AggregationOp::EqualAny: {
      if (Inv1IsAllOnes) {
        if (Polarity == CPU::Polarity::Negative) {
          Matches = Constant(~0ULL);
        } else if (Polarity == CPU::Polarity::NegativeMasked) {
          Matches = Inv2IsAllOnes ? Constant(0ULL) : (Inv2IsZero ? Constant(~0ULL) : _Not(OpSize::i64Bit, Src2InvalidMask));
        } else {
          Matches = Constant(0ULL);
        }
      } else if (IsWords) {
        Ref SanitizedSrc1 = SanitizeSrc1(Src1InvalidMask, Inv1IsZero);
        Ref RawMatches = PCMPXSTRXPackMask(OpSize::i16Bit, EqualAnyWordsVec(SanitizedSrc1));
        if (Inv1IsZero) {
          Matches = ApplyGPRPolarity(RawMatches, Src2InvalidMask, Inv2IsZero, Inv2IsAllOnes);
        } else {
          Ref Src1EmptyMask = _Sbfe(OpSize::i64Bit, 1, 0, Src1InvalidMask);
          if (Polarity == CPU::Polarity::NegativeMasked) {
            Ref MaskedRaw = _Andn(OpSize::i64Bit, RawMatches, Src1EmptyMask);
            Matches = ApplyGPRPolarity(MaskedRaw, Src2InvalidMask, Inv2IsZero, Inv2IsAllOnes);
          } else {
            Ref EffectiveInv2 =
              Inv2IsZero ? Src1EmptyMask : (Inv2IsAllOnes ? Src2InvalidMask : _Or(OpSize::i64Bit, Src1EmptyMask, Src2InvalidMask));
            Matches = ApplyGPRPolarity(RawMatches, EffectiveInv2, false, Inv2IsAllOnes);
          }
        }
      } else {
        Ref SanitizedSrc1 = SanitizeSrc1(Src1InvalidMask, Inv1IsZero);
        Ref RawVec = _AllocateFPR(OpSize::i128Bit, OpSize::i8Bit);
        Ref Temp = _AllocateFPR(OpSize::i128Bit, OpSize::i8Bit);
        _VStringEqualAny(OpSize::i8Bit, SanitizedSrc1, Src2, Src1InvalidMask, RawVec, Temp);
        Ref RawMatches = PCMPXSTRXPackMask(OpSize::i8Bit, RawVec);
        Matches = ApplyGPRPolarity(RawMatches, Src2InvalidMask, Inv2IsZero, Inv2IsAllOnes);
      }
      break;
    }
    case CPU::AggregationOp::Ranges: {
      if (Inv1IsConst && ((Inv1Const >> ShiftStep) & 1ULL) != 0) {
        if (Polarity == CPU::Polarity::Negative) {
          Matches = Constant(~0ULL);
        } else if (Polarity == CPU::Polarity::NegativeMasked) {
          Matches = Inv2IsAllOnes ? Constant(0ULL) : (Inv2IsZero ? Constant(~0ULL) : _Not(OpSize::i64Bit, Src2InvalidMask));
        } else {
          Matches = Constant(0ULL);
        }
      } else {
        Ref RawVec = _AllocateFPR(OpSize::i128Bit, ElementSize);
        Ref Temp = _AllocateFPR(OpSize::i128Bit, ElementSize);
        _VStringRanges(ElementSize, Src1, Src2, Src1InvalidMask, IsSigned, RawVec, Temp);
        Ref RawMatches = PCMPXSTRXPackMask(ElementSize, RawVec);
        Matches = ApplyGPRPolarity(RawMatches, Src2InvalidMask, Inv2IsZero, Inv2IsAllOnes);
      }
      break;
    }
    case CPU::AggregationOp::EqualEach: {
      if (Inv1IsZero && Inv2IsZero) {
        Ref Equal = PCMPXSTRXPackMask(ElementSize, _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2));
        Matches = (Polarity == CPU::Polarity::Negative || Polarity == CPU::Polarity::NegativeMasked) ? _Not(OpSize::i64Bit, Equal) : Equal;
      } else if (Inv1IsAllOnes) {
        if (Polarity == CPU::Polarity::NegativeMasked) {
          Matches = Constant(~0ULL);
        } else if (Polarity == CPU::Polarity::Negative) {
          Matches = Inv2IsAllOnes ? Constant(0ULL) : (Inv2IsZero ? Constant(~0ULL) : _Not(OpSize::i64Bit, Src2InvalidMask));
        } else {
          Matches = Src2InvalidMask;
        }
      } else if (Inv2IsAllOnes) {
        if (Polarity == CPU::Polarity::Negative) {
          Matches = Inv1IsZero ? Constant(~0ULL) : _Not(OpSize::i64Bit, Src1InvalidMask);
        } else {
          Matches = Src1InvalidMask;
        }
      } else if (Inv1IsZero) {
        Ref Equal = PCMPXSTRXPackMask(ElementSize, _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2));
        Matches = ApplyGPRPolarity(Equal, Src2InvalidMask, false, false);
      } else if (Inv2IsZero) {
        Ref Equal = PCMPXSTRXPackMask(ElementSize, _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2));
        if (Polarity == CPU::Polarity::Negative || Polarity == CPU::Polarity::NegativeMasked) {
          Matches = _Ornror(OpSize::i64Bit, Src1InvalidMask, Equal, 0);
        } else {
          Matches = _Andn(OpSize::i64Bit, Equal, Src1InvalidMask);
        }
      } else {
        Ref Equal = PCMPXSTRXPackMask(ElementSize, _VCMPEQ(OpSize::i128Bit, ElementSize, Src1, Src2));
        if (Polarity == CPU::Polarity::Negative) {
          // ~((Equal | Inv1) & ~(Inv1 ^ Inv2)) == (Inv1 ^ Inv2) | ~(Equal | Inv1)
          Matches =
            _Ornror(OpSize::i64Bit, _Xor(OpSize::i64Bit, Src1InvalidMask, Src2InvalidMask), _Or(OpSize::i64Bit, Equal, Src1InvalidMask), 0);
        } else if (Polarity == CPU::Polarity::NegativeMasked) {
          // IntRes1 ^ ~Inv2 == Inv1 | ~(Equal | Inv2)
          Matches = _Ornror(OpSize::i64Bit, Src1InvalidMask, _Or(OpSize::i64Bit, Equal, Src2InvalidMask), 0);
        } else {
          // (Equal | Inv1) & ~(Inv1 ^ Inv2)
          Matches = _Andn(OpSize::i64Bit, _Or(OpSize::i64Bit, Equal, Src1InvalidMask), _Xor(OpSize::i64Bit, Src1InvalidMask, Src2InvalidMask));
        }
      }
      break;
    }
    case CPU::AggregationOp::EqualOrdered: {
      Ref RawMatches = _VStringEqualOrdered(ElementSize, Src1, Src2, Src1InvalidMask, Src2InvalidMask);
      if (Polarity == CPU::Polarity::Negative) {
        Matches = _Not(OpSize::i64Bit, RawMatches);
      } else if (Polarity == CPU::Polarity::NegativeMasked) {
        if (Inv2IsZero) {
          Matches = _Not(OpSize::i64Bit, RawMatches);
        } else if (Inv2IsAllOnes) {
          Matches = RawMatches;
        } else {
          // Raw ^ ~Inv2
          Matches = _XornShift(OpSize::i64Bit, RawMatches, Src2InvalidMask);
        }
      } else {
        Matches = RawMatches;
      }
      break;
    }
    }

    MatchesForFlags = Matches;

    if (IsMask) {
      // EqualOrdered + IsMask: expand or collapse the packed 64-bit mask into XMM0.
      Ref Result {};
      if (OutputSelection) {
        Result = PCMPXSTRXExpandMask(ElementSize, Matches);
      } else if (IsWords) {
        Ref BitPositions = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_MOVMASKB);
        Ref Packed = _VCastFromGPR(OpSize::i128Bit, OpSize::i64Bit, Matches);
        Ref Weighted = _VAnd(OpSize::i64Bit, Packed, BitPositions);
        Result = _VAddV(OpSize::i128Bit, OpSize::i8Bit, Weighted);
      } else {
        // Each 4-bit nibble of Matches is 0x0 or 0xF, so bits 4..3 of every byte carry
        // an adjacent pair of result bits (saving one mask+shift stage and uxth).
        Ref BitMask = _And(OpSize::i64Bit, Matches, Constant(0x1818'1818'1818'1818ULL));
        BitMask = _Orlshr(OpSize::i64Bit, BitMask, BitMask, 6);
        BitMask = _And(OpSize::i64Bit, BitMask, Constant(0x0078'0078'0078'0078ULL));
        BitMask = _Orlshr(OpSize::i64Bit, BitMask, BitMask, 12);
        BitMask = _Orlshr(OpSize::i64Bit, BitMask, BitMask, 24);
        BitMask = _Bfe(OpSize::i64Bit, 16, 3, BitMask);
        Result = _VCastFromGPR(OpSize::i128Bit, OpSize::i32Bit, BitMask);
      }
      StoreXMMRegister_WithAVXInsert(IsAVX ? VectorOpType::AVX : VectorOpType::SSE, 0, Result);
    } else {
      // PCMPESTRI and PCMPISTRI return either the LSB or MSB matching index (or NumElements if none).
      Ref Result {};
      if (OutputSelection) {
        Ref ClzIdx = _Lshr(OpSize::i64Bit, _CountLeadingZeroes(OpSize::i64Bit, Matches), Constant(ShiftLog));
        Ref HighIdx = _Xor(OpSize::i64Bit, ClzIdx, Constant(NumElements - 1));
        HandleNZCVWrite();
        _SubNZCV(OpSize::i64Bit, _InlineConstant(0), Matches);
        MatchesZeroTested = true;
        Result = _NZCVSelect(OpSize::i64Bit, CondClass::EQ, ClzIdx, HighIdx);
      } else {
        Result = _Lshr(OpSize::i64Bit, _FindTrailingZeroes(OpSize::i64Bit, Matches), Constant(ShiftLog));
      }

      // Result is in [0, NumElements], already zero-extended to 64 bits.
      StoreGPRRegister(X86State::REG_RCX, Result);
    }
  }

  // Flags:
  //   CF = (IntRes2 != 0) -> inverted host C = (MatchesForFlags == 0)
  //   OF = IntRes2[0]     -> host V = MatchesForFlags[0]
  //   ZF = Src2 invalid   -> host Z = Src2FlagWord[63]
  //   SF = Src1 invalid   -> host N = Src1FlagWord[63]
  //   PF = 0, AF = 0
  if (CTX->HostFeatures.SupportsFlagM) {
    if (!MatchesZeroTested) {
      HandleNZCVWrite();
      _SubNZCV(OpSize::i64Bit, _InlineConstant(0), MatchesForFlags);
    }
    uint64_t MatchConst {};
    uint64_t Src2FlagConst {};
    uint64_t Src1FlagConst {};
    const bool MatchBit0Zero = IsValueConstant(WrapNode(MatchesForFlags), &MatchConst) && (MatchConst & 1ULL) == 0;
    const bool Src2Bit63Zero = IsValueConstant(WrapNode(Src2FlagWord), &Src2FlagConst) && (Src2FlagConst >> 63) == 0;
    const bool Src1Bit63Zero = IsValueConstant(WrapNode(Src1FlagWord), &Src1FlagConst) && (Src1FlagConst >> 63) == 0;

    if (!MatchBit0Zero) {
      _RmifNZCV(MatchesForFlags, 0, 1);
    }
    if (Src2Bit63Zero && Src1Bit63Zero) {
      _RmifNZCV(_InlineConstant(0), 0, 12 | (MatchBit0Zero ? 1 : 0));
    } else {
      if (MatchBit0Zero) {
        _RmifNZCV(_InlineConstant(0), 0, 1);
      }
      _RmifNZCV(Src2Bit63Zero ? _InlineConstant(0) : Src2FlagWord, Src2Bit63Zero ? 0 : 61, 4);
      _RmifNZCV(Src1Bit63Zero ? _InlineConstant(0) : Src1FlagWord, Src1Bit63Zero ? 0 : 60, 8);
    }
  } else {
    Ref NCF = MatchesZeroTested ? _NZCVSelect(OpSize::i64Bit, CondClass::EQ, _InlineConstant(1), _InlineConstant(0)) :
                                  Select01(OpSize::i64Bit, CondClass::EQ, MatchesForFlags, Constant(0));
    Ref NZCV = _Bfi(OpSize::i64Bit, 1, 28, _Lshl(OpSize::i64Bit, NCF, Constant(29)), MatchesForFlags);
    Ref ZF = _Lshr(OpSize::i64Bit, Src2FlagWord, Constant(63));
    Ref SF = _Lshr(OpSize::i64Bit, Src1FlagWord, Constant(63));
    NZCV = _Orlshl(OpSize::i64Bit, NZCV, ZF, 30);
    NZCV = _Orlshl(OpSize::i64Bit, NZCV, SF, 31);
    SetNZCV(NZCV);
  }
  CFInverted = true;
  ZeroPF_AF();
}

void OpDispatchBuilder::VPCMPESTRIOp(OpcodeArgs, bool IsAVX) {
  PCMPXSTRXOpImpl(Op, true, false, IsAVX);
}
void OpDispatchBuilder::VPCMPESTRMOp(OpcodeArgs, bool IsAVX) {
  PCMPXSTRXOpImpl(Op, true, true, IsAVX);
}
void OpDispatchBuilder::VPCMPISTRIOp(OpcodeArgs, bool IsAVX) {
  PCMPXSTRXOpImpl(Op, false, false, IsAVX);
}
void OpDispatchBuilder::VPCMPISTRMOp(OpcodeArgs, bool IsAVX) {
  PCMPXSTRXOpImpl(Op, false, true, IsAVX);
}

void OpDispatchBuilder::VFMAImpl(OpcodeArgs, IROps IROp, bool Scalar, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx) {
  const auto Size = OpSizeFromDst(Op);
  const auto Is256Bit = Size == OpSize::i256Bit;

  const OpSize ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  Ref Dest = LoadSourceFPR_WithOpSize(Op, Op->Dest, Size, Op->Flags);
  Ref Src1 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], Size, Op->Flags);
  Ref Src2 {};
  if (Op->Src[1].IsGPR()) {
    Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], Size, Op->Flags);
  } else {
    Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
  }

  Ref Sources[3] = {
    Dest,
    Src1,
    Src2,
  };

  if (Scalar) {
    const auto ScalarOp = [IROp]() -> IROps {
      switch (IROp) {
      case IROps::OP_VFMLA: return IROps::OP_VFMLASCALARINSERT;
      case IROps::OP_VFMLS: return IROps::OP_VFMLSSCALARINSERT;
      case IROps::OP_VFNMLA: return IROps::OP_VFNMLASCALARINSERT;
      case IROps::OP_VFNMLS: return IROps::OP_VFNMLSSCALARINSERT;
      default: FEX_UNREACHABLE;
      }
    }();
    // VFScalarFMAOperation merges [127:ElementSize] from Dest and zeroes [VL-1:128] on all paths.
    DeriveOp(Result, ScalarOp,
             _VFMLAScalarInsert(OpSize::i128Bit, ElementSize, Dest, Sources[Src1Idx - 1], Sources[Src2Idx - 1], Sources[AddendIdx - 1]));
    StoreResultFPR(Op, Result);
    return;
  }

  DeriveOp(FMAResult, IROp, _VFMLA(Size, ElementSize, Sources[Src1Idx - 1], Sources[Src2Idx - 1], Sources[AddendIdx - 1]));
  Ref Result = FMAResult;

  // On SVE256, 128-bit VFMLS/VFNMLS use predicated SVE merging ops which preserve [255:128],
  // whereas 128-bit VFMLA/VFNMLA emit AdvSIMD Q ops which architecturally zero [VL-1:128].
  if (!Is256Bit && CTX->HostFeatures.SupportsSVE256() && (IROp == IROps::OP_VFMLS || IROp == IROps::OP_VFNMLS)) {
    Result = _VMov(OpSize::i128Bit, Result);
  }
  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::VFMAddSubImpl(OpcodeArgs, bool AddSub, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx) {
  const auto Size = OpSizeFromDst(Op);

  const OpSize ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src1 = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Sources[3] = {
    Dest,
    Src1,
    Src2,
  };

  Ref ConstantEOR {};
  if (AddSub) {
    ConstantEOR =
      LoadAndCacheNamedVectorConstant(Size, ElementSize == OpSize::i32Bit ? NAMED_VECTOR_PADDSUBPS_INVERT : NAMED_VECTOR_PADDSUBPD_INVERT);
  } else {
    ConstantEOR =
      LoadAndCacheNamedVectorConstant(Size, ElementSize == OpSize::i32Bit ? NAMED_VECTOR_PSUBADDPS_INVERT : NAMED_VECTOR_PSUBADDPD_INVERT);
  }

  auto InvertedSourc = _VXor(Size, Sources[AddendIdx - 1], ConstantEOR);

  // 128-bit _VFMLA always emits AdvSIMD fmla v.4s/2d, which architecturally zeroes [VL-1:128].
  Ref Result = _VFMLA(Size, ElementSize, Sources[Src1Idx - 1], Sources[Src2Idx - 1], InvertedSourc);
  StoreResultFPR(Op, Result);
}

OpSize OpDispatchBuilder::GetGatherAddressSize(const X86Tables::DecodedOp& Op) const {
  // See AddSegmentToVSIB
  const bool HasSegment = (Op->Flags & X86Tables::DecodeFlags::FLAG_SEGMENTS) != 0;
  return Is64BitMode && HasSegment ? OpSize::i64Bit : GetAddressSize(Op->Flags);
}

void OpDispatchBuilder::AddSegmentToVSIB(const X86Tables::DecodedOp& Op, RefVSIB* A, OpSize AddrElementSize) {
  Ref Segment = GetSegment(Op->Flags);
  if (!Segment) {
    return;
  }

  if (GetGatherAddressSize(Op) == GetAddressSize(Op->Flags)) {
    // The segment base can be a part of the base address, because the order of the additions doesn't matter.
    A->BaseAddr = A->BaseAddr ? Add(OpSize::i64Bit, A->BaseAddr, Segment) : Segment;
    return;
  }

  // The address size prefix in 64-bit code truncates each offset to 32 bits, and the 64-bit segment base is added after that. The gather
  // operations can only truncate the whole sum. So calculate the truncated offsets here, and let them add the segment with 64 bits.
  const auto VectorSize = GetGuestVectorLength();

  // They sign-extend 32-bit indexes. So move the offsets from [0, 4GB) to [-2GB, 2GB), and the segment base the other way.
  const int64_t Bias = AddrElementSize == OpSize::i32Bit ? 0x8000'0000LL : 0;
  const int64_t Displacement = A->Displacement - Bias;
  Ref Offset = A->BaseAddr ? Add(OpSize::i64Bit, A->BaseAddr, Displacement) : Constant(Displacement);
  Offset = _VDupFromGPR(VectorSize, OpSize::i32Bit, Offset);

  const auto Truncate = [&](Ref Index) -> Ref {
    if (A->Scale != 1) {
      Index = _VShlI(VectorSize, OpSize::i32Bit, Index, FEXCore::ilog2(A->Scale));
    }
    Index = _VAdd(VectorSize, OpSize::i32Bit, Index, Offset);
    if (AddrElementSize == OpSize::i64Bit) {
      // Clear the upper half of each offset.
      Index = _VTrn(VectorSize, OpSize::i32Bit, Index, LoadZeroVector(VectorSize));
    }
    return Index;
  };

  A->Low = Truncate(A->Low);
  if (A->High && A->High != Invalid()) {
    A->High = Truncate(A->High);
  }
  A->BaseAddr = Bias ? Add(OpSize::i64Bit, Segment, Bias) : Segment;
  A->Displacement = 0;
  A->Scale = 1;
}

OpDispatchBuilder::RefVSIB OpDispatchBuilder::LoadVSIB(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand,
                                                       uint32_t Flags, OpSize AddrElementSize) {
  const bool IsVSIB = (Op->Flags & X86Tables::DecodeFlags::FLAG_VSIB_BYTE) != 0;
  LOGMAN_THROW_A_FMT((Operand.IsSIB() || Operand.IsSIBRelocation()) && IsVSIB, "Trying to load VSIB for something that isn't the correct "
                                                                               "type!");

  // VSIB is a very special case which has a ton of encoded data.
  // Get it in a format we can reason about.

  const auto Index_gpr = Operand.Data.SIB.Index;
  const auto Base_gpr = Operand.Data.SIB.Base;
  LOGMAN_THROW_A_FMT(Index_gpr >= FEXCore::X86State::REG_XMM_0 && Index_gpr <= FEXCore::X86State::REG_XMM_15, "must be AVX reg");
  LOGMAN_THROW_A_FMT(Base_gpr == FEXCore::X86State::REG_INVALID || (Base_gpr >= FEXCore::X86State::REG_RAX && Base_gpr <= FEXCore::X86State::REG_R15),
                     "Base must be a GPR.");
  const auto Index_XMM_gpr = Index_gpr - X86State::REG_XMM_0;

  OpDispatchBuilder::RefVSIB A {
    .Low = LoadXMMRegister(Index_XMM_gpr),
    .BaseAddr = Base_gpr != FEXCore::X86State::REG_INVALID ? LoadGPRRegister(Base_gpr, OpSize::i64Bit, 0, false) : nullptr,
    .Scale = Operand.Data.SIB.Scale,
  };

  if (Operand.IsSIBRelocation()) {
    auto EPOffset = _EntrypointOffset(OpSize::i64Bit, Operand.Data.SIB.Offset);
    if (A.BaseAddr) {
      A.BaseAddr = Add(OpSize::i64Bit, EPOffset, A.BaseAddr);
    } else {
      A.BaseAddr = EPOffset;
    }
  } else {
    A.Displacement = static_cast<int32_t>(Operand.Data.SIB.Offset);
  }

  AddSegmentToVSIB(Op, &A, AddrElementSize);
  return A;
}

void OpDispatchBuilder::VPGATHER(OpcodeArgs, OpSize AddrElementSize) {
  LOGMAN_THROW_A_FMT(AddrElementSize == OpSize::i32Bit || AddrElementSize == OpSize::i64Bit, "Unknown address element size");

  const auto Size = OpSizeFromDst(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;
  const auto AddrSize = GetGatherAddressSize(Op);

  ///< Element size is determined by W flag.
  const OpSize ElementLoadSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  // We only need the high address register if the number of data elements is more than what the low half can consume.
  // But also the number of address elements is clamped by the destination size as well.
  const size_t NumDataElements = IR::NumElements(Size, ElementLoadSize);
  const size_t NumAddrElementBytes = std::min<size_t>(IR::OpSizeToSize(Size), (NumDataElements * IR::OpSizeToSize(AddrElementSize)));
  const bool Needs128BitHighAddrBytes = NumAddrElementBytes > IR::OpSizeToSize(OpSize::i128Bit);

  auto VSIB = LoadVSIB(Op, Op->Src[0], Op->Flags, AddrElementSize);

  const bool SupportsSVELoad = (VSIB.Scale == 1 || VSIB.Scale == IR::OpSizeToSize(AddrElementSize)) && (AddrElementSize == ElementLoadSize);

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Mask = LoadSourceFPR(Op, Op->Src[1], Op->Flags);

  Ref Result {};
  if (!SupportsSVELoad) {
    // We need to go down the fallback path in the case that we don't hit the backend's SVE mode.
    RefPair Dest128 {
      .Low = Dest,
      .High = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Dest, 1),
    };

    RefPair Mask128 {
      .Low = Mask,
      .High = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Mask, 1),
    };

    RefVSIB VSIB128 = VSIB;
    VSIB128.High = Invalid();

    if (Needs128BitHighAddrBytes) {
      if (Is128Bit) {
        ///< A bit careful for the VSIB index register duplicating.
        VSIB128.High = VSIB128.Low;
      } else {
        VSIB128.High = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, VSIB128.Low, 1);
      }
    }

    auto Result128 = AVX128_VPGatherImpl(Op, Size, ElementLoadSize, AddrElementSize, Dest128, Mask128, VSIB128);
    // The registers are current split, need to merge them.
    Result = _VInsElement(OpSize::i256Bit, OpSize::i128Bit, 1, 0, Result128.Low, Result128.High);
  } else {
    ///< Calculate the full operation.
    ///< BaseAddr doesn't need to exist, calculate that here.
    Ref BaseAddr = VSIB.BaseAddr;
    if (BaseAddr && VSIB.Displacement) {
      BaseAddr = Add(OpSize::i64Bit, BaseAddr, VSIB.Displacement);
    } else if (VSIB.Displacement) {
      BaseAddr = Constant(VSIB.Displacement);
    } else if (!BaseAddr) {
      BaseAddr = Invalid();
    }

    Result =
      _VLoadVectorGatherMasked(Size, ElementLoadSize, Dest, Mask, BaseAddr, VSIB.Low, Invalid(), AddrElementSize, VSIB.Scale, 0, 0, AddrSize);
  }

  if (Is128Bit) {
    if (AddrElementSize == OpSize::i64Bit && ElementLoadSize == OpSize::i32Bit) {
      // Special case for the 128-bit gather load using 64-bit address indexes with 32-bit results.
      // Only loads two 32-bit elements in to the lower 64-bits of the first destination.
      // Bits [255:65] all become zero.
      Result = _VMov(OpSize::i64Bit, Result);
    } else {
      Result = _VMov(OpSize::i128Bit, Result);
    }
  } else {
    if (AddrElementSize == OpSize::i64Bit && ElementLoadSize == OpSize::i32Bit) {
      // If we only fetched 128-bits worth of data then the upper-result is all zero.
      Result = _VMov(OpSize::i128Bit, Result);
    }
  }

  StoreResultFPR(Op, Result);

  ///< Assume non-faulting behaviour and clear the mask register.
  auto Zero = LoadZeroVector(Size);
  StoreResultFPR_WithOpSize(Op, Op->Src[1], Zero, Size);
}

void OpDispatchBuilder::Extrq_imm(OpcodeArgs) {
  const uint8_t MaskWidth = Op->Src[1].Literal() & 0x3F;
  const uint8_t Shift = (Op->Src[1].Literal() >> 8) & 0x3F;

  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Result {};
  if (MaskWidth == 0 || Shift + MaskWidth >= 64) {
    // 64-bit AdvSIMD ushr/fmov zeros [127:64] directly without materializing a mask.
    Result = Shift > 0 ? _VUShrI(OpSize::i64Bit, OpSize::i64Bit, Dest, Shift) : _VMov(OpSize::i64Bit, Dest);
  } else {
    // Extract bits [Shift + MaskWidth - 1 : Shift] in two AdvSIMD shifts, zeroing [127:64].
    Result = _VShlI(OpSize::i64Bit, OpSize::i64Bit, Dest, 64 - (Shift + MaskWidth));
    Result = _VUShrI(OpSize::i64Bit, OpSize::i64Bit, Result, 64 - MaskWidth);
  }

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::Insertq_imm(OpcodeArgs) {
  const uint8_t MaskWidth = Op->Src[1].Literal() & 0x3F;
  const uint8_t Shift = (Op->Src[1].Literal() >> 8) & 0x3F;

  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
  Ref Result {};
  if (MaskWidth == 0 && Shift == 0) {
    Result = _VMov(OpSize::i64Bit, Src);
  } else {
    Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
    if (MaskWidth == 32 && Shift == 32) {
      // [Dest[31:0], Src[31:0], 0, 0] in a single 64-bit AdvSIMD zip1.2s.
      Result = _VZip(OpSize::i64Bit, OpSize::i32Bit, Dest, Src);
    } else {
      const uint8_t EffWidth = std::min<uint8_t>(MaskWidth == 0 ? 64 : MaskWidth, 64 - Shift);
      Ref DestGPR = _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, Dest, 0);
      Ref SrcGPR = Dest == Src ? DestGPR : _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, Src, 0);
      Ref Inserted = _Bfi(OpSize::i64Bit, EffWidth, Shift, DestGPR, SrcGPR);
      Result = _VCastFromGPR(OpSize::i128Bit, OpSize::i64Bit, Inserted);
    }
  }

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::Extrq(OpcodeArgs) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  // Bits[5:0] = width (0 -> 64), Bits[13:8] = shift.
  // ARM64 64-bit LSRV masks shift counts mod 64 and MaskGenerateFromBitWidth uses (-Width) mod 64,
  // so neither field requires explicit & 0x3F masking.
  Ref DestGPR = _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, Dest, 0);
  Ref SrcGPR = Dest == Src ? DestGPR : _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, Src, 0);
  Ref Shift = _Lshr(OpSize::i64Bit, SrcGPR, _InlineConstant(8));
  Ref Shifted = _Lshr(OpSize::i64Bit, DestGPR, Shift);
  Ref Masked = _And(OpSize::i64Bit, Shifted, _MaskGenerateFromBitWidth(SrcGPR));
  Ref Result = _VCastFromGPR(OpSize::i128Bit, OpSize::i64Bit, Masked);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::Insertq(OpcodeArgs) {
  Ref Dest = LoadSourceFPR(Op, Op->Dest, Op->Flags);
  Ref Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  // Selector lives in Src[127:64]: Bits[5:0] = width (0 -> 64), Bits[13:8] = shift.
  // Both 64-bit LSLV and MaskGenerateFromBitWidth naturally operate mod 64.
  Ref DestGPR = _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, Dest, 0);
  Ref SrcGPR = Dest == Src ? DestGPR : _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, Src, 0);
  Ref SelectorGPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Src, 1);
  Ref Shift = _Lshr(OpSize::i64Bit, SelectorGPR, _InlineConstant(8));
  Ref SrcMask = _MaskGenerateFromBitWidth(SelectorGPR);
  Ref SrcData = _Lshl(OpSize::i64Bit, _And(OpSize::i64Bit, SrcGPR, SrcMask), Shift);
  Ref DestMask = _Lshl(OpSize::i64Bit, SrcMask, Shift);
  Ref Merged = _Or(OpSize::i64Bit, _Andn(OpSize::i64Bit, DestGPR, DestMask), SrcData);
  Ref Result = _VCastFromGPR(OpSize::i128Bit, OpSize::i64Bit, Merged);

  StoreResult_WithAVXInsert(VectorOpType::SSE, RegClass::FPR, Op, Result);
}

void OpDispatchBuilder::AVXVBCSTNEBF162PS(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);

  Ref Src {};
  if (IsZeroOffsetBaseOnlyMem(Op, Op->Src[0]) || IsSVEBroadcastOffsetFoldable(Op, Op->Src[0], DstSize, OpSize::i16Bit)) {
    // Load and broadcast strictly 2 bytes (m16), then shift each 32-bit lane left by 16.
    Src = EmitBroadcastFromMem(Op, Op->Src[0], DstSize, OpSize::i16Bit);
    Src = _VShlI(DstSize, OpSize::i32Bit, Src, 16);
  } else {
    // Load strictly 2 bytes (m16) to match the architectural operand width.
    Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i16Bit, Op->Flags);
    Src = _VShlI(OpSize::i128Bit, OpSize::i32Bit, Src, 16);
    Src = _VDupElement(DstSize, OpSize::i32Bit, Src, 0);
  }

  StoreResultFPR(Op, Src);
}

void OpDispatchBuilder::AVXVBCSTNESH2PS(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);

  // VBCSTNESH2PS always takes a 16-bit memory source (m16).
  auto Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i16Bit, Op->Flags);

  // float16 is converted to fp32 and broadcast through the vector.
  Src = _Float_FToF(OpSize::i32Bit, OpSize::i16Bit, Src);
  Src = _VDupElement(DstSize, OpSize::i32Bit, Src, 0);

  StoreResultFPR(Op, Src);
}

void OpDispatchBuilder::AVXVCVTNEEPH2PS(OpcodeArgs, bool Even) {
  const auto DstSize = OpSizeFromDst(Op);

  auto Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  if (DstSize == OpSize::i256Bit && CTX->HostFeatures.SupportsSVE256()) {
    // SVE FCVT (H->S) converts even halfword lanes directly; SVE2 FCVTLT converts odd halfword lanes directly.
    Src = _Vector_FToFInterleaved(DstSize, OpSize::i32Bit, Src, OpSize::i16Bit, !Even);
  } else {
    if (Even) {
      Src = _VUnZip(DstSize, OpSize::i16Bit, Src, Src);
    } else {
      Src = _VUnZip2(DstSize, OpSize::i16Bit, Src, Src);
    }
    Src = _Vector_FToF(DstSize, OpSize::i32Bit, Src, OpSize::i16Bit);
  }

  StoreResultFPR(Op, Src);
}

void OpDispatchBuilder::AVXVCVTNEEBF162PS(OpcodeArgs, bool Even) {
  const auto DstSize = OpSizeFromDst(Op);
  auto Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);

  Ref Result {};
  if (Even) {
    // For even lanes, left shift each 32-bit element by 16.
    Result = _VShlI(DstSize, OpSize::i32Bit, Src, 16);
  } else if (DstSize == OpSize::i256Bit && CTX->HostFeatures.SupportsSVE256()) {
    // For odd lanes on SVE256, mask off the lower 16 bits of each 32-bit element in one SVE immediate AND.
    Result = _VAndImm(DstSize, OpSize::i32Bit, Src, 0xFFFF'0000U);
  } else {
    // 128-bit AdvSIMD path: mask off the lower 16 bits with a parallel movi + and (zeroes [VL-1:128]).
    Ref Mask = _VectorImm(OpSize::i128Bit, OpSize::i64Bit, 0b1100'1100, 0, true);
    Result = _VAnd(OpSize::i128Bit, Src, Mask);
  }

  StoreResultFPR(Op, Result);
}

void OpDispatchBuilder::AVXVCVTNEPS2BF16(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto Is128Bit = DstSize == OpSize::i128Bit;

  // Convert 4 or 8 32-bit floats in to bfloat16.
  // This instruction only operates with rounding mode set to `Rounds to Nearest (even)`.
  Ref Result {};
  if (Is128Bit) {
    auto Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    // Just do the operation in the lower half of the register.
    Result = _VBFCVTN(OpSize::i128Bit, Src);
  } else if (!Op->Src[0].IsGPR()) {
    const AddressMode A = DecodeAddress(Op, Op->Src[0], MemoryAccessType::DEFAULT, true /* IsLoad */);
    auto Src = _LoadMemPairFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit);
    auto ResultLow = _VBFCVTN(OpSize::i128Bit, Src.Low);
    Result = _VBFCVTN2(OpSize::i128Bit, ResultLow, Src.High);
  } else {
    auto Src = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    // Split the operation in to two and recombine.
    Ref UpperLane = _VDupElement(OpSize::i256Bit, OpSize::i128Bit, Src, 1);
    auto ResultLow = _VBFCVTN(OpSize::i128Bit, Src);
    Result = _VBFCVTN2(OpSize::i128Bit, ResultLow, UpperLane);
  }

  StoreResultFPR(Op, Result);
}

} // namespace FEXCore::IR
