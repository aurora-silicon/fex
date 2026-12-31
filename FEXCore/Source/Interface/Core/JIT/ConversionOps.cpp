// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Context/Context.h"

#include <bit>

namespace FEXCore::CPU {
namespace {
  // Forwarding a lane can leave a fixed-register write directly before
  // its replacement. These broadcasts overwrite the entire register,
  // read no vector inputs and cannot fault. Don't cross guest boundaries.
  bool OverwrittenByBroadcast(const IR::IRListView* IR, IR::Ref Node) {
    if (Node->Header.Next.IsInvalid()) {
      return false;
    }
    const auto Next = IR->GetNode(Node->Header.Next);
    if (Next->Reg != Node->Reg) {
      return false;
    }
    const auto* Op = IR->GetOp<IR::IROp_Header>(Next);
    return (Op->Op == IR::OP_VDUPFROMGPR || Op->Op == IR::OP_VECTORIMM) && (Op->Size == IR::OpSize::i128Bit || Op->Size == IR::OpSize::i256Bit);
  }

  constexpr bool IsMovi64Imm(uint64_t Val) {
    for (unsigned i = 0; i < 8; ++i) {
      const uint8_t Byte = static_cast<uint8_t>(Val >> (i * 8));
      if (Byte != 0x00 && Byte != 0xFF) {
        return false;
      }
    }
    return true;
  }

  constexpr bool IsFP32Imm8Bits(uint32_t Bits) {
    if ((Bits & 0x0007'FFFFU) != 0) {
      return false;
    }
    const uint32_t ExpHi = (Bits >> 25) & 0x3FU;
    return ExpHi == 0b100000U || ExpHi == 0b011111U;
  }

  constexpr bool IsFP64Imm8Bits(uint64_t Bits) {
    if ((Bits & 0x0000'FFFF'FFFF'FFFFULL) != 0) {
      return false;
    }
    const uint64_t ExpHi = (Bits >> 54) & 0x1FFULL;
    return ExpHi == 0b100000000ULL || ExpHi == 0b011111111ULL;
  }

  bool TryEmitAdvSIMDConstDupQ(Arm64Emitter& Emitter, IR::OpSize ElementSize, ARMEmitter::VRegister Dst, uint64_t Val, bool Emit) {
    switch (ElementSize) {
    case IR::OpSize::i8Bit:
      if (Emit) {
        Emitter.movi(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), Val & 0xFFU);
      }
      return true;
    case IR::OpSize::i16Bit: {
      const uint16_t V = static_cast<uint16_t>(Val);
      if ((V & 0xFFU) == (V >> 8)) {
        if (Emit) {
          Emitter.movi(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), V & 0xFFU);
        }
        return true;
      }
      if ((V & 0xFF00U) == 0) {
        if (Emit) {
          Emitter.movi(ARMEmitter::SubRegSize::i16Bit, Dst.Q(), V, 0);
        }
        return true;
      }
      if ((V & 0x00FFU) == 0) {
        if (Emit) {
          Emitter.movi(ARMEmitter::SubRegSize::i16Bit, Dst.Q(), V >> 8, 8);
        }
        return true;
      }
      return false;
    }
    case IR::OpSize::i32Bit: {
      const uint32_t V = static_cast<uint32_t>(Val);
      if ((V & 0xFFFFU) == (V >> 16) && TryEmitAdvSIMDConstDupQ(Emitter, IR::OpSize::i16Bit, Dst, V, Emit)) {
        return true;
      }
      for (uint16_t Shift = 0; Shift < 32; Shift += 8) {
        if ((V & ~(0xFFU << Shift)) == 0) {
          if (Emit) {
            Emitter.movi(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), (V >> Shift) & 0xFFU, Shift);
          }
          return true;
        }
      }
      if (IsFP32Imm8Bits(V)) {
        if (Emit) {
          Emitter.fmov(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), std::bit_cast<float>(V));
        }
        return true;
      }
      return false;
    }
    case IR::OpSize::i64Bit: {
      if (IsMovi64Imm(Val)) {
        if (Emit) {
          Emitter.movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Val);
        }
        return true;
      }
      if ((Val & 0xFFFF'FFFFULL) == (Val >> 32) && TryEmitAdvSIMDConstDupQ(Emitter, IR::OpSize::i32Bit, Dst, Val, Emit)) {
        return true;
      }
      if (IsFP64Imm8Bits(Val)) {
        if (Emit) {
          Emitter.fmov(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), static_cast<float>(std::bit_cast<double>(Val)));
        }
        return true;
      }
      return false;
    }
    default: return false;
    }
  }

  bool TryEmitSVEConstDupZ(Arm64Emitter& Emitter, IR::OpSize ElementSize, ARMEmitter::VRegister Dst, uint64_t Val, bool Emit) {
    switch (ElementSize) {
    case IR::OpSize::i8Bit:
      if (Emit) {
        Emitter.dup_imm(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), static_cast<int8_t>(Val));
      }
      return true;
    case IR::OpSize::i16Bit: {
      const uint16_t V = static_cast<uint16_t>(Val);
      if ((V & 0xFFU) == (V >> 8)) {
        if (Emit) {
          Emitter.dup_imm(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), static_cast<int8_t>(V));
        }
        return true;
      }
      const int16_t S16 = static_cast<int16_t>(V);
      if ((S16 >= -128 && S16 <= 127) || ((S16 & 0xFF) == 0)) {
        if (Emit) {
          Emitter.dup_imm(ARMEmitter::SubRegSize::i16Bit, Dst.Z(), S16);
        }
        return true;
      }
      if (ARMEmitter::Emitter::IsImmLogical(V, 16)) {
        if (Emit) {
          Emitter.dupm(ARMEmitter::SubRegSize::i16Bit, Dst.Z(), V);
        }
        return true;
      }
      return false;
    }
    case IR::OpSize::i32Bit: {
      const uint32_t V = static_cast<uint32_t>(Val);
      if ((V & 0xFFFFU) == (V >> 16) && TryEmitSVEConstDupZ(Emitter, IR::OpSize::i16Bit, Dst, V, Emit)) {
        return true;
      }
      const int32_t S32 = static_cast<int32_t>(V);
      if ((S32 >= -128 && S32 <= 127) || (S32 >= -32768 && S32 <= 32512 && (S32 & 0xFF) == 0)) {
        if (Emit) {
          Emitter.dup_imm(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), S32);
        }
        return true;
      }
      if (IsFP32Imm8Bits(V)) {
        if (Emit) {
          Emitter.fdup(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), std::bit_cast<float>(V));
        }
        return true;
      }
      if (ARMEmitter::Emitter::IsImmLogical(V, 32)) {
        if (Emit) {
          Emitter.dupm(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), V);
        }
        return true;
      }
      return false;
    }
    case IR::OpSize::i64Bit: {
      if ((Val & 0xFFFF'FFFFULL) == (Val >> 32) && TryEmitSVEConstDupZ(Emitter, IR::OpSize::i32Bit, Dst, Val, Emit)) {
        return true;
      }
      const int64_t S64 = static_cast<int64_t>(Val);
      if ((S64 >= -128 && S64 <= 127) || (S64 >= -32768 && S64 <= 32512 && (S64 & 0xFF) == 0)) {
        if (Emit) {
          Emitter.dup_imm(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), static_cast<int32_t>(S64));
        }
        return true;
      }
      if (IsFP64Imm8Bits(Val)) {
        if (Emit) {
          Emitter.fdup(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), static_cast<float>(std::bit_cast<double>(Val)));
        }
        return true;
      }
      if (ARMEmitter::Emitter::IsImmLogical(Val, 64)) {
        if (Emit) {
          Emitter.dupm(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Val);
        }
        return true;
      }
      return false;
    }
    default: return false;
    }
  }

  unsigned CountLoadConstBasicInsns(uint64_t Val, unsigned Bits) {
    if (Bits == 64U && (Val >> 32) == 0) {
      Bits = 32U;
    }
    const uint64_t Mask = Bits == 64U ? ~0ULL : 0xFFFF'FFFFULL;
    const uint64_t V = Val & Mask;
    if (V <= 0xFFFFULL || ARMEmitter::Emitter::IsImmLogical(V, Bits)) {
      return 1U;
    }
    const unsigned Chunks = Bits / 16U;
    unsigned NonZero = 0;
    unsigned NonOnes = 0;
    for (unsigned i = 0; i < Chunks; ++i) {
      const uint16_t Part = static_cast<uint16_t>(V >> (i * 16U));
      if (Part != 0) {
        ++NonZero;
      }
      if (Part != 0xFFFFU) {
        ++NonOnes;
      }
    }
    return std::min(NonZero, NonOnes);
  }
} // namespace

bool Arm64JITCore::TryFuseDeadConstantConversionOp(IR::Ref ConstNode, IR::Ref ConsumerNode, bool Emit) {
  const auto* ConstOp = IR->GetOp<IR::IROp_Header>(ConstNode);
  if (ConstOp->Op != IR::OP_CONSTANT || ConstOp->C<IR::IROp_Constant>()->Pad != IR::ConstPad::NoPad) {
    return false;
  }
  const auto ConstReg = IR::PhysicalRegister(ConstNode);
  if (ConstReg.AsRegClass() != IR::RegClass::GPR) {
    return false;
  }

  const uint64_t ConstVal = ConstOp->C<IR::IROp_Constant>()->Constant;
  const auto* ConsumerOp = IR->GetOp<IR::IROp_Header>(ConsumerNode);

  switch (ConsumerOp->Op) {
  case IR::OP_VCASTFROMGPR: {
    const auto* Op = ConsumerOp->C<IR::IROp_VCastFromGPR>();
    if (IsInlineConstant(Op->Src) || IR::PhysicalRegister(Op->Src) != ConstReg || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }

    const auto Dst = GetVReg(ConsumerNode);
    switch (Op->Header.ElementSize) {
    case IR::OpSize::i8Bit:
    case IR::OpSize::i16Bit: {
      const uint64_t Masked = ConstVal & ((1ULL << IR::OpSizeAsBits(Op->Header.ElementSize)) - 1ULL);
      if (Emit) {
        if (IsMovi64Imm(Masked)) {
          movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), Masked);
        } else {
          LoadConstant(ARMEmitter::Size::i32Bit, TMP1, Masked);
          fmov(ARMEmitter::Size::i32Bit, Dst.S(), TMP1);
        }
      }
      return true;
    }
    case IR::OpSize::i32Bit: {
      const uint32_t V = static_cast<uint32_t>(ConstVal);
      if (IsMovi64Imm(V)) {
        if (Emit) {
          movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), V);
        }
        return true;
      }
      if (IsFP32Imm8Bits(V)) {
        if (Emit) {
          fmov(ARMEmitter::ScalarRegSize::i32Bit, Dst, std::bit_cast<float>(V));
        }
        return true;
      }
      if ((ConstVal >> 32) != 0 && CountLoadConstBasicInsns(V, 32U) < CountLoadConstBasicInsns(ConstVal, 64U)) {
        if (Emit) {
          LoadConstant(ARMEmitter::Size::i32Bit, TMP1, V);
          fmov(ARMEmitter::Size::i32Bit, Dst.S(), TMP1);
        }
        return true;
      }
      return false;
    }
    case IR::OpSize::i64Bit:
      if (IsMovi64Imm(ConstVal)) {
        if (Emit) {
          movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), ConstVal);
        }
        return true;
      }
      if (IsFP64Imm8Bits(ConstVal)) {
        if (Emit) {
          fmov(ARMEmitter::ScalarRegSize::i64Bit, Dst, static_cast<float>(std::bit_cast<double>(ConstVal)));
        }
        return true;
      }
      return false;
    default: return false;
    }
  }
  case IR::OP_VDUPFROMGPR: {
    const auto* Op = ConsumerOp->C<IR::IROp_VDupFromGPR>();
    if (IsInlineConstant(Op->Src) || IR::PhysicalRegister(Op->Src) != ConstReg || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    const auto Dst = GetVReg(ConsumerNode);
    if (HostSupportsSVE256 && ConsumerOp->Size == IR::OpSize::i256Bit) {
      if (TryEmitSVEConstDupZ(*this, Op->Header.ElementSize, Dst, ConstVal, Emit)) {
        return true;
      }
    } else if (TryEmitAdvSIMDConstDupQ(*this, Op->Header.ElementSize, Dst, ConstVal, Emit)) {
      return true;
    }
    if (Op->Header.ElementSize < IR::OpSize::i64Bit) {
      const unsigned ElemBits = IR::OpSizeAsBits(Op->Header.ElementSize);
      const uint64_t Masked = ConstVal & ((1ULL << ElemBits) - 1ULL);
      if ((ConstVal >> ElemBits) != 0 && CountLoadConstBasicInsns(Masked, 32U) < CountLoadConstBasicInsns(ConstVal, 64U)) {
        if (Emit) {
          LoadConstant(ARMEmitter::Size::i32Bit, TMP1, Masked);
          const auto SubEmitSize = ConvertSubRegSize8(ConsumerOp);
          if (HostSupportsSVE256 && ConsumerOp->Size == IR::OpSize::i256Bit) {
            dup(SubEmitSize, Dst.Z(), TMP1);
          } else {
            dup(SubEmitSize, Dst.Q(), TMP1);
          }
        }
        return true;
      }
    }
    return false;
  }
  case IR::OP_VLOADTWOGPRS: {
    const auto* Op = ConsumerOp->C<IR::IROp_VLoadTwoGPRs>();
    const bool LowerIsConst = !IsInlineConstant(Op->Lower) && IR::PhysicalRegister(Op->Lower) == ConstReg;
    const bool UpperIsConst = !IsInlineConstant(Op->Upper) && IR::PhysicalRegister(Op->Upper) == ConstReg;
    if (!LowerIsConst && !UpperIsConst) {
      return false;
    }

    const auto Dst = GetVReg(ConsumerNode);
    if (LowerIsConst && UpperIsConst) {
      if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 2)) {
        return false;
      }
      return TryEmitAdvSIMDConstDupQ(*this, IR::OpSize::i64Bit, Dst, ConstVal, Emit);
    }

    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (UpperIsConst) {
      if (ConstVal == 0) {
        if (Emit) {
          // FMOV Dd, Xn zeroes bits [127:64].
          fmov(ARMEmitter::Size::i64Bit, Dst.D(), GetReg(Op->Lower));
        }
        return true;
      }
      if (TryEmitAdvSIMDConstDupQ(*this, IR::OpSize::i64Bit, Dst, ConstVal, /*Emit=*/false)) {
        if (Emit) {
          (void)TryEmitAdvSIMDConstDupQ(*this, IR::OpSize::i64Bit, Dst, ConstVal, /*Emit=*/true);
          ins(ARMEmitter::SubRegSize::i64Bit, Dst, 0, GetReg(Op->Lower));
        }
        return true;
      }
      return false;
    }

    if (IsMovi64Imm(ConstVal)) {
      if (Emit) {
        movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), ConstVal);
        fmov(ARMEmitter::Size::i64Bit, Dst.D(), GetReg(Op->Upper), true);
      }
      return true;
    }
    if (IsFP64Imm8Bits(ConstVal)) {
      if (Emit) {
        fmov(ARMEmitter::ScalarRegSize::i64Bit, Dst, static_cast<float>(std::bit_cast<double>(ConstVal)));
        fmov(ARMEmitter::Size::i64Bit, Dst.D(), GetReg(Op->Upper), true);
      }
      return true;
    }
    return false;
  }
  case IR::OP_VINSGPR: {
    const auto* Op = ConsumerOp->C<IR::IROp_VInsGPR>();
    if (IsInlineConstant(Op->Src) || IR::PhysicalRegister(Op->Src) != ConstReg || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    const unsigned ElemBits = IR::OpSizeAsBits(Op->Header.ElementSize);
    const uint64_t ElemMask = Op->Header.ElementSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << ElemBits) - 1ULL);
    const uint64_t Masked = ConstVal & ElemMask;
    if (Masked == 0) {
      if (Emit) {
        EmitVInsGPR(ConsumerOp, ConsumerNode, ARMEmitter::Reg::zr);
      }
      return true;
    }
    if (Op->Header.ElementSize < IR::OpSize::i64Bit && (ConstVal >> ElemBits) != 0 &&
        CountLoadConstBasicInsns(Masked, 32U) < CountLoadConstBasicInsns(ConstVal, 64U)) {
      if (Emit) {
        LoadConstant(ARMEmitter::Size::i32Bit, TMP1, Masked);
        EmitVInsGPR(ConsumerOp, ConsumerNode, TMP1.R());
      }
      return true;
    }
    return false;
  }
  case IR::OP_FLOAT_FROMGPR_S: {
    const auto* Op = ConsumerOp->C<IR::IROp_Float_FromGPR_S>();
    if (IsInlineConstant(Op->Src) || IR::PhysicalRegister(Op->Src) != ConstReg || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    const int64_t SignedVal =
      Op->SrcElementSize == IR::OpSize::i32Bit ? static_cast<int64_t>(static_cast<int32_t>(ConstVal)) : static_cast<int64_t>(ConstVal);
    const auto Dst = GetVReg(ConsumerNode);
    const auto DstSize = Op->Header.ElementSize;
    if (SignedVal == 0 && (DstSize == IR::OpSize::i16Bit || DstSize == IR::OpSize::i32Bit || DstSize == IR::OpSize::i64Bit)) {
      if (Emit) {
        movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), 0);
      }
      return true;
    }
    // Every integer in [-31, 31] \ {0} is exact in IEEE 754 float/double under all rounding modes
    // and encodes directly as an ARM64 FP8 immediate, avoiding GPR->FP crossing and SCVTF latency.
    if (SignedVal >= -31 && SignedVal <= 31 && (DstSize == IR::OpSize::i32Bit || DstSize == IR::OpSize::i64Bit)) {
      if (Emit) {
        const auto ScalarSize = DstSize == IR::OpSize::i64Bit ? ARMEmitter::ScalarRegSize::i64Bit : ARMEmitter::ScalarRegSize::i32Bit;
        fmov(ScalarSize, Dst, static_cast<float>(SignedVal));
      }
      return true;
    }
    // Exact IEEE 754 integer bit-pattern materialization when the FP bit pattern takes strictly
    // fewer instructions than ConstVal, avoiding SCVTF latency and LazyAFP activation.
    if (SignedVal != 0 && (DstSize == IR::OpSize::i32Bit || DstSize == IR::OpSize::i64Bit)) {
      const uint64_t AbsVal = SignedVal < 0 ? (0ULL - static_cast<uint64_t>(SignedVal)) : static_cast<uint64_t>(SignedVal);
      const unsigned SigBits = 64U - static_cast<unsigned>(std::countl_zero(AbsVal)) - static_cast<unsigned>(std::countr_zero(AbsVal));
      const unsigned OrigInsns = CountLoadConstBasicInsns(ConstVal, 64U);
      if (DstSize == IR::OpSize::i32Bit && SigBits <= 24U) {
        const uint32_t FBits = std::bit_cast<uint32_t>(static_cast<float>(SignedVal));
        if (CountLoadConstBasicInsns(FBits, 32U) < OrigInsns) {
          if (Emit) {
            LoadConstant(ARMEmitter::Size::i32Bit, TMP1, FBits);
            fmov(ARMEmitter::Size::i32Bit, Dst.S(), TMP1);
          }
          return true;
        }
      } else if (DstSize == IR::OpSize::i64Bit && SigBits <= 53U) {
        const uint64_t DBits = std::bit_cast<uint64_t>(static_cast<double>(SignedVal));
        if (CountLoadConstBasicInsns(DBits, 64U) < OrigInsns) {
          if (Emit) {
            LoadConstant(ARMEmitter::Size::i64Bit, TMP1, DBits);
            fmov(ARMEmitter::Size::i64Bit, Dst.D(), TMP1);
          }
          return true;
        }
      }
    }
    if (Op->SrcElementSize == IR::OpSize::i32Bit && (ConstVal >> 32) != 0 &&
        (DstSize == IR::OpSize::i16Bit || DstSize == IR::OpSize::i32Bit || DstSize == IR::OpSize::i64Bit)) {
      const uint32_t V32 = static_cast<uint32_t>(ConstVal);
      if (CountLoadConstBasicInsns(V32, 32U) < CountLoadConstBasicInsns(ConstVal, 64U)) {
        if (Emit) {
          EnsureAFPActive();
          LoadConstant(ARMEmitter::Size::i32Bit, TMP1, V32);
          switch (DstSize) {
          case IR::OpSize::i16Bit: scvtf(ARMEmitter::Size::i32Bit, Dst.H(), TMP1); break;
          case IR::OpSize::i32Bit: scvtf(ARMEmitter::Size::i32Bit, Dst.S(), TMP1); break;
          case IR::OpSize::i64Bit: scvtf(ARMEmitter::Size::i32Bit, Dst.D(), TMP1); break;
          default: break;
          }
        }
        return true;
      }
    }
    return false;
  }
  case IR::OP_FLOAT_F64TOIWITHMODE: {
    const auto* Op = ConsumerOp->C<IR::IROp_Float_F64ToIWithMode>();
    if (IsInlineConstant(Op->RoundMode) || IR::PhysicalRegister(Op->RoundMode) != ConstReg ||
        !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      EnsureAFPActive();
      const auto Dst = GetVReg(ConsumerNode).D();
      const auto Scalar = GetVReg(Op->Scalar).D();
      switch (ConstVal & 3ULL) {
      case 0: frintn(Dst, Scalar); break;
      case 1: frintm(Dst, Scalar); break;
      case 2: frintp(Dst, Scalar); break;
      case 3: frintz(Dst, Scalar); break;
      }
    }
    return true;
  }
  default: return false;
  }
}

void Arm64JITCore::EmitVInsGPR(const IR::IROp_Header* IROp, IR::Ref Node, ARMEmitter::Register Src) {
  const auto Op = IROp->C<IR::IROp_VInsGPR>();
  const auto OpSize = IROp->Size;

  const auto DestIdx = Op->DestIdx;
  const auto ElementSize = Op->Header.ElementSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubEmitSize = ConvertSubRegSize8(IROp);
  const auto ElementsPer128Bit = IR::NumElements(IR::OpSize::i128Bit, ElementSize);

  const auto Dst = GetVReg(Node);
  const auto DestVector = GetVReg(Op->DestVector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto ElementSizeBits = IR::OpSizeAsBits(ElementSize);
    const auto Offset = ElementSizeBits * DestIdx;

    const auto SSEBitSize = Core::CPUState::XMM_SSE_REG_SIZE * 8;
    const auto InUpperLane = Offset >= SSEBitSize;

    // Extract the upper 128-bit lane first so Dst == DestVector is safe in both branches.
    dup(ARMEmitter::SubRegSize::i128Bit, VTMP1.Z(), DestVector.Z(), 1);

    if (InUpperLane) {
      if (Dst != DestVector) {
        mov(Dst.Z(), DestVector.Z());
      }
      if (ElementSize == IR::OpSize::i64Bit && DestIdx == 3 && Src == ARMEmitter::Reg::zr) {
        mov(VTMP1.D(), VTMP1.D());
      } else {
        ins(SubEmitSize, VTMP1, DestIdx - ElementsPer128Bit, Src);
      }
      splice<ARMEmitter::OpType::Destructive>(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), PRED_TMP_16B, Dst.Z(), VTMP1.Z());
    } else {
      if (ElementSize == IR::OpSize::i64Bit && DestIdx == 1 && Src == ARMEmitter::Reg::zr) {
        mov(Dst.D(), DestVector.D());
      } else {
        if (Dst != DestVector) {
          mov(Dst.Q(), DestVector.Q());
        }
        ins(SubEmitSize, Dst, DestIdx, Src);
      }
      splice<ARMEmitter::OpType::Destructive>(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), PRED_TMP_16B, Dst.Z(), VTMP1.Z());
    }
  } else if (OpSize == IR::OpSize::i128Bit && ElementSize == IR::OpSize::i64Bit && DestIdx == 1 && Src == ARMEmitter::Reg::zr) {
    // Clearing the upper 64-bit lane of a 128-bit vector is a single 64-bit AdvSIMD move
    // (orr Vd.8b, Vn.8b, Vn.8b unconditionally zeroes bits [127:64], even when Dst == DestVector).
    mov(Dst.D(), DestVector.D());
  } else if (OpSize == IR::OpSize::i128Bit && ElementSize == IR::OpSize::i64Bit && DestIdx == 0 && Src == ARMEmitter::Reg::zr && Dst != DestVector) {
    // Clearing the lower 64-bit lane when Dst != DestVector stays purely in the AdvSIMD domain.
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), 0);
    ins(ARMEmitter::SubRegSize::i64Bit, Dst, 1, DestVector, 1);
  } else {
    // No need to move if Dst and DestVector alias one another.
    if (Dst != DestVector) {
      mov(Dst.Q(), DestVector.Q());
    }
    ins(SubEmitSize, Dst, DestIdx, Src);
  }
}

DEF_OP(VInsGPR) {
  if (OverwrittenByBroadcast(IR, Node)) {
    return;
  }
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantConversionOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_VInsGPR>();
  EmitVInsGPR(IROp, Node, GetZeroableReg(Op->Src));
}

DEF_OP(VCastFromGPR) {
  if (OverwrittenByBroadcast(IR, Node)) {
    return;
  }
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantConversionOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }

  auto Op = IROp->C<IR::IROp_VCastFromGPR>();
  auto Dst = GetVReg(Node);
  auto Src = GetReg(Op->Src);

  switch (Op->Header.ElementSize) {
  case IR::OpSize::i8Bit:
    uxtb(ARMEmitter::Size::i32Bit, TMP1, Src);
    fmov(ARMEmitter::Size::i32Bit, Dst.S(), TMP1);
    break;
  case IR::OpSize::i16Bit:
    uxth(ARMEmitter::Size::i32Bit, TMP1, Src);
    fmov(ARMEmitter::Size::i32Bit, Dst.S(), TMP1);
    break;
  case IR::OpSize::i32Bit: fmov(ARMEmitter::Size::i32Bit, Dst.S(), Src); break;
  case IR::OpSize::i64Bit: fmov(ARMEmitter::Size::i64Bit, Dst.D(), Src); break;
  default: LOGMAN_MSG_A_FMT("Unknown castGPR element size: {}", Op->Header.ElementSize);
  }
}

DEF_OP(VLoadTwoGPRs) {
  if (OverwrittenByBroadcast(IR, Node)) {
    return;
  }
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantConversionOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }

  const auto Op = IROp->C<IR::IROp_VLoadTwoGPRs>();

  const auto Dst = GetVReg(Node);
  const auto SrcLower = GetReg(Op->Lower);
  const auto SrcUpper = GetReg(Op->Upper);
  if (SrcLower == SrcUpper) {
    dup(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), SrcLower);
    return;
  }
  fmov(ARMEmitter::Size::i64Bit, Dst.D(), SrcLower);
  fmov(ARMEmitter::Size::i64Bit, Dst.D(), SrcUpper, true);
}

DEF_OP(VDupFromGPR) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantConversionOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }

  const auto Op = IROp->C<IR::IROp_VDupFromGPR>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto Src = GetReg(Op->Src);

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubEmitSize = ConvertSubRegSize8(IROp);

  if (HostSupportsSVE256 && Is256Bit) {
    dup(SubEmitSize, Dst.Z(), Src);
  } else {
    dup(SubEmitSize, Dst.Q(), Src);
  }
}

DEF_OP(Float_FromGPR_S) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantConversionOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Float_FromGPR_S>();

  const uint16_t ElementSize = IR::OpSizeToSize(Op->Header.ElementSize);
  const uint16_t Conv = (ElementSize << 8) | IR::OpSizeToSize(Op->SrcElementSize);

  auto Dst = GetVReg(Node);
  auto Src = GetReg(Op->Src);

  switch (Conv) {
  case 0x0204: { // Half <- int32_t
    scvtf(ARMEmitter::Size::i32Bit, Dst.H(), Src);
    break;
  }
  case 0x0208: { // Half <- int64_t
    scvtf(ARMEmitter::Size::i64Bit, Dst.H(), Src);
    break;
  }
  case 0x0404: { // Float <- int32_t
    scvtf(ARMEmitter::Size::i32Bit, Dst.S(), Src);
    break;
  }
  case 0x0408: { // Float <- int64_t
    scvtf(ARMEmitter::Size::i64Bit, Dst.S(), Src);
    break;
  }
  case 0x0804: { // Double <- int32_t
    scvtf(ARMEmitter::Size::i32Bit, Dst.D(), Src);
    break;
  }
  case 0x0808: { // Double <- int64_t
    scvtf(ARMEmitter::Size::i64Bit, Dst.D(), Src);
    break;
  }
  default:
    LOGMAN_MSG_A_FMT("Unhandled conversion mask: Mask=0x{:04x}, ElementSize={}, SrcElementSize={}", Conv, ElementSize, Op->SrcElementSize);
    break;
  }
}

DEF_OP(Float_F64ToIWithMode) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantConversionOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Float_F64ToIWithMode>();

  const auto Dst = GetVReg(Node).D();
  const auto Scalar = GetVReg(Op->Scalar).D();
  const auto Mode = GetReg(Op->RoundMode);

  // 0: nearest, 1: down, 2: up, 3: truncate
  // One place in the guest code nearly always uses the same mode, so the branches predict well. Truncation is the usual one.
  // The host flags hold guest flags here and have to survive.
  ARMEmitter::ForwardLabel NearestOrDown, Up, Nearest, Done;
  (void)tbz(Mode, 1, &NearestOrDown);
  (void)tbz(Mode, 0, &Up);
  frintz(Dst, Scalar);
  (void)b(&Done);
  (void)Bind(&Up);
  frintp(Dst, Scalar);
  (void)b(&Done);
  (void)Bind(&NearestOrDown);
  (void)tbz(Mode, 0, &Nearest);
  frintm(Dst, Scalar);
  (void)b(&Done);
  (void)Bind(&Nearest);
  frintn(Dst, Scalar);
  (void)Bind(&Done);
}

DEF_OP(Float_FToF) {
  EnsureAFPActive();
  auto Op = IROp->C<IR::IROp_Float_FToF>();
  const uint16_t Conv = (IR::OpSizeToSize(Op->Header.ElementSize) << 8) | IR::OpSizeToSize(Op->SrcElementSize);

  auto Dst = GetVReg(Node);
  auto Src = GetVReg(Op->Scalar);

  switch (Conv) {
  case 0x0204: { // Half <- Float
    fcvt(Dst.H(), Src.S());
    break;
  }
  case 0x0208: { // Half <- Double
    fcvt(Dst.H(), Src.D());
    break;
  }
  case 0x0402: { // Float <- Half
    fcvt(Dst.S(), Src.H());
    break;
  }
  case 0x0802: { // Double <- Half
    fcvt(Dst.D(), Src.H());
    break;
  }
  case 0x0804: { // Double <- Float
    fcvt(Dst.D(), Src.S());
    break;
  }
  case 0x0408: { // Float <- Double
    fcvt(Dst.S(), Src.D());
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unknown FCVT sizes: 0x{:x}", Conv);
  }
}

DEF_OP(Vector_SToF) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Vector_SToF>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubEmitSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B;
    scvtf(Dst.Z(), SubEmitSize, Mask.Merging(), Vector.Z(), SubEmitSize);
  } else {
    if (OpSize == ElementSize) {
      if (ElementSize == IR::OpSize::i64Bit) {
        scvtf(ARMEmitter::ScalarRegSize::i64Bit, Dst.D(), Vector.D());
      } else if (ElementSize == IR::OpSize::i32Bit) {
        scvtf(ARMEmitter::ScalarRegSize::i32Bit, Dst.S(), Vector.S());
      } else {
        scvtf(ARMEmitter::ScalarRegSize::i16Bit, Dst.H(), Vector.H());
      }
    } else {
      if (OpSize == IR::OpSize::i64Bit) {
        scvtf(SubEmitSize, Dst.D(), Vector.D());
      } else {
        scvtf(SubEmitSize, Dst.Q(), Vector.Q());
      }
    }
  }
}

DEF_OP(Vector_FToZS) {
  const auto Op = IROp->C<IR::IROp_Vector_FToZS>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubEmitSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  // Packed 64/128-bit NEON fcvtzs writes all lanes and does not depend on FPCR.AH/NEP.
  // Retain the AFP guard for scalar-in-vector (FPCR.NEP=1) and unverified SVE256 forms.
  if (OpSize == ElementSize || Is256Bit) {
    EnsureAFPActive();
  }
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B;
    fcvtzs(Dst.Z(), SubEmitSize, Mask.Merging(), Vector.Z(), SubEmitSize);
  } else {
    if (OpSize == ElementSize) {
      if (ElementSize == IR::OpSize::i64Bit) {
        fcvtzs(ARMEmitter::ScalarRegSize::i64Bit, Dst.D(), Vector.D());
      } else if (ElementSize == IR::OpSize::i32Bit) {
        fcvtzs(ARMEmitter::ScalarRegSize::i32Bit, Dst.S(), Vector.S());
      } else {
        fcvtzs(ARMEmitter::ScalarRegSize::i16Bit, Dst.H(), Vector.H());
      }
    } else {
      if (OpSize == IR::OpSize::i64Bit) {
        fcvtzs(SubEmitSize, Dst.D(), Vector.D());
      } else {
        fcvtzs(SubEmitSize, Dst.Q(), Vector.Q());
      }
    }
  }
}

DEF_OP(Vector_FToF) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Vector_FToF>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubEmitSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Conv = (IR::OpSizeToSize(ElementSize) << 8) | IR::OpSizeToSize(Op->SrcElementSize);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    // Curiously, FCVTLT and FCVTNT have no bottom variants,
    // and also interesting is that FCVTLT will iterate the
    // source vector by accessing each odd element and storing
    // them consecutively in the destination.
    //
    // FCVTNT is somewhat like the opposite. It will read each
    // consecutive element, but store each result into every odd
    // element in the destination vector.
    //
    // We need to undo the behavior of FCVTNT with UZP2. In the case
    // of FCVTLT, we instead need to set the vector up with ZIP1, so
    // that the elements will be processed correctly.

    const auto Mask = PRED_TMP_32B.Merging();

    switch (Conv) {
    case 0x0402: { // Float <- Half
      zip1(ARMEmitter::SubRegSize::i16Bit, Dst.Z(), Vector.Z(), Vector.Z());
      fcvtlt(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Mask, Dst.Z());
      break;
    }
    case 0x0804: { // Double <- Float
      zip1(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Vector.Z(), Vector.Z());
      fcvtlt(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Dst.Z());
      break;
    }
    case 0x0204: { // Half <- Float
      fcvtnt(ARMEmitter::SubRegSize::i16Bit, Dst.Z(), Mask, Vector.Z());
      uzp2(ARMEmitter::SubRegSize::i16Bit, Dst.Z(), Dst.Z(), Dst.Z());
      break;
    }
    case 0x0408: { // Float <- Double
      fcvtnt(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Mask, Vector.Z());
      uzp2(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Dst.Z(), Dst.Z());
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unknown Vector_FToF Type : 0x{:04x}", Conv); break;
    }
  } else {
    switch (Conv) {
    case 0x0402:   // Float <- Half
    case 0x0804: { // Double <- Float
      fcvtl(SubEmitSize, Dst.D(), Vector.D());
      break;
    }
    case 0x0204:   // Half <- Float
    case 0x0408: { // Float <- Double
      fcvtn(SubEmitSize, Dst.D(), Vector.D());
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unknown Vector_FToF Type : 0x{:04x}", Conv); break;
    }
  }
}

DEF_OP(Vector_FToFInterleaved) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Vector_FToFInterleaved>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(Is256Bit ? HostSupportsSVE256 : (HostSupportsSVE128 && !HostSupportsSVE256), "Need SVE support matching OpSize in {}", __func__);
  LOGMAN_THROW_A_FMT(Op->Header.ElementSize == IR::OpSize::i32Bit && Op->SrcElementSize == IR::OpSize::i16Bit, "Unsupported sizes in {}", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto Mask = Is256Bit ? PRED_TMP_32B.Merging() : PRED_TMP_16B.Merging();
  if (Op->Odd) {
    fcvtlt(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Mask, Vector.Z());
  } else {
    fcvt(ARMEmitter::SubRegSize::i32Bit, ARMEmitter::SubRegSize::i16Bit, Dst.Z(), Mask, Vector.Z());
  }
}

DEF_OP(VFCVTL2) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCVTL2>();

  const auto SubEmitSize = ConvertSubRegSize248(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  fcvtl2(SubEmitSize, Dst.D(), Vector.D());
}

DEF_OP(VFCVTN2) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCVTN2>();

  const auto SubEmitSize = ConvertSubRegSize248(IROp);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (Dst == VectorLower) {
    fcvtn2(SubEmitSize, Dst.Q(), VectorUpper.Q());
  } else if (Dst != VectorUpper) {
    mov(Dst.Q(), VectorLower.Q());
    fcvtn2(SubEmitSize, Dst.Q(), VectorUpper.Q());
  } else {
    fcvtn(SubEmitSize, VTMP1.D(), VectorUpper.D());
    zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VectorLower.Q(), VTMP1.Q());
  }
}

DEF_OP(VBFCVTN) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsBF16, "Need BF16 for VBFCVTN");
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VBFCVTN>();

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  bfcvtn(Dst.Q(), Vector.Q());
}

DEF_OP(VBFCVTN2) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsBF16, "Need BF16 for VBFCVTN");
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VBFCVTN2>();

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (Dst == VectorLower) {
    bfcvtn2(Dst.Q(), VectorUpper.Q());
  } else if (Dst != VectorUpper) {
    mov(Dst.Q(), VectorLower.Q());
    bfcvtn2(Dst.Q(), VectorUpper.Q());
  } else {
    bfcvtn(VTMP1.Q(), VectorUpper.Q());
    zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VectorLower.Q(), VTMP1.Q());
  }
}

DEF_OP(Vector_FToI) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Vector_FToI>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubEmitSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    switch (Op->Round) {
    case IR::RoundMode::Nearest: frintn(SubEmitSize, Dst.Z(), Mask, Vector.Z()); break;
    case IR::RoundMode::NegInfinity: frintm(SubEmitSize, Dst.Z(), Mask, Vector.Z()); break;
    case IR::RoundMode::PosInfinity: frintp(SubEmitSize, Dst.Z(), Mask, Vector.Z()); break;
    case IR::RoundMode::TowardsZero: frintz(SubEmitSize, Dst.Z(), Mask, Vector.Z()); break;
    case IR::RoundMode::Host: frinti(SubEmitSize, Dst.Z(), Mask, Vector.Z()); break;
    }
  } else {
    const auto IsScalar = ElementSize == OpSize;

    if (IsScalar) {
// Since we have multiple overloads of the same name (e.g.
// frinti having AdvSIMD, AdvSIMD scalar, and an SVE version),
// we can't just use a lambda without some seriously ugly casting.
// This is fairly self-contained otherwise.
#define ROUNDING_FN(name)                         \
  if (ElementSize == IR::OpSize::i16Bit) {        \
    name(Dst.H(), Vector.H());                    \
  } else if (ElementSize == IR::OpSize::i32Bit) { \
    name(Dst.S(), Vector.S());                    \
  } else if (ElementSize == IR::OpSize::i64Bit) { \
    name(Dst.D(), Vector.D());                    \
  } else {                                        \
    FEX_UNREACHABLE;                              \
  }

      switch (Op->Round) {
      case IR::RoundMode::Nearest: ROUNDING_FN(frintn); break;
      case IR::RoundMode::NegInfinity: ROUNDING_FN(frintm); break;
      case IR::RoundMode::PosInfinity: ROUNDING_FN(frintp); break;
      case IR::RoundMode::TowardsZero: ROUNDING_FN(frintz); break;
      case IR::RoundMode::Host: ROUNDING_FN(frinti); break;
      }

#undef ROUNDING_FN
    } else {
      switch (Op->Round) {
      case IR::RoundMode::Nearest: frintn(SubEmitSize, Dst.Q(), Vector.Q()); break;
      case IR::RoundMode::NegInfinity: frintm(SubEmitSize, Dst.Q(), Vector.Q()); break;
      case IR::RoundMode::PosInfinity: frintp(SubEmitSize, Dst.Q(), Vector.Q()); break;
      case IR::RoundMode::TowardsZero: frintz(SubEmitSize, Dst.Q(), Vector.Q()); break;
      case IR::RoundMode::Host: frinti(SubEmitSize, Dst.Q(), Vector.Q()); break;
      }
    }
  }
}

DEF_OP(Vector_FToISized) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Vector_FToISized>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubEmitSize = ConvertSubRegSize248(IROp);
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsFRINTTS, "Need FRINTTS for Vector_FToISized");

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (Is256Bit) {
    // FRINT32/64 has no SVE form, so round each 128-bit half with AdvSIMD and recombine.
    // Extract the upper half first so Dst == Vector is safe.
    dup(ARMEmitter::SubRegSize::i128Bit, VTMP1.Z(), Vector.Z(), 1);
    if (Op->IntSize == IR::OpSize::i64Bit) {
      if (Op->HostRound) {
        frint64x(SubEmitSize, Dst.Q(), Vector.Q());
        frint64x(SubEmitSize, VTMP1.Q(), VTMP1.Q());
      } else {
        frint64z(SubEmitSize, Dst.Q(), Vector.Q());
        frint64z(SubEmitSize, VTMP1.Q(), VTMP1.Q());
      }
    } else {
      if (Op->HostRound) {
        frint32x(SubEmitSize, Dst.Q(), Vector.Q());
        frint32x(SubEmitSize, VTMP1.Q(), VTMP1.Q());
      } else {
        frint32z(SubEmitSize, Dst.Q(), Vector.Q());
        frint32z(SubEmitSize, VTMP1.Q(), VTMP1.Q());
      }
    }
    splice<ARMEmitter::OpType::Destructive>(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), PRED_TMP_16B, Dst.Z(), VTMP1.Z());
  } else if (ElementSize == OpSize) {
// See above
#define ROUNDING_FN(name)                         \
  if (ElementSize == IR::OpSize::i32Bit) {        \
    name(Dst.S(), Vector.S());                    \
  } else if (ElementSize == IR::OpSize::i64Bit) { \
    name(Dst.D(), Vector.D());                    \
  } else {                                        \
    FEX_UNREACHABLE;                              \
  }

    if (Op->IntSize == IR::OpSize::i64Bit) {
      if (Op->HostRound) {
        ROUNDING_FN(frint64x);
      } else {
        ROUNDING_FN(frint64z);
      }
    } else {
      if (Op->HostRound) {
        ROUNDING_FN(frint32x);
      } else {
        ROUNDING_FN(frint32z);
      }
    }

#undef ROUNDING_FN
  } else if (OpSize == IR::OpSize::i64Bit) {
    if (Op->IntSize == IR::OpSize::i64Bit) {
      if (Op->HostRound) {
        frint64x(SubEmitSize, Dst.D(), Vector.D());
      } else {
        frint64z(SubEmitSize, Dst.D(), Vector.D());
      }
    } else {
      if (Op->HostRound) {
        frint32x(SubEmitSize, Dst.D(), Vector.D());
      } else {
        frint32z(SubEmitSize, Dst.D(), Vector.D());
      }
    }
  } else {
    if (Op->IntSize == IR::OpSize::i64Bit) {
      if (Op->HostRound) {
        frint64x(SubEmitSize, Dst.Q(), Vector.Q());
      } else {
        frint64z(SubEmitSize, Dst.Q(), Vector.Q());
      }
    } else {
      if (Op->HostRound) {
        frint32x(SubEmitSize, Dst.Q(), Vector.Q());
      } else {
        frint32z(SubEmitSize, Dst.Q(), Vector.Q());
      }
    }
  }
}

DEF_OP(Vector_F64ToI32) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_Vector_F64ToI32>();
  const auto OpSize = IROp->Size;
  const auto Round = Op->Round;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();
    // First step is to round the f64 values to integrals (frint*)
    // Then convert to integers using fcvtzs.
    auto CVTReg = Dst.Z();
    switch (Round) {
    case IR::RoundMode::Nearest: frintn(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Vector.Z()); break;
    case IR::RoundMode::NegInfinity: frintm(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Vector.Z()); break;
    case IR::RoundMode::PosInfinity: frintp(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Vector.Z()); break;
    case IR::RoundMode::TowardsZero: CVTReg = Vector.Z(); break;
    case IR::RoundMode::Host: frinti(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Vector.Z()); break;
    }

    fcvtzs(Dst.Z(), ARMEmitter::SubRegSize::i32Bit, Mask, CVTReg, ARMEmitter::SubRegSize::i64Bit);

    ///< Fixup format of register that fcvtzs returns.
    uzp1(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Dst.Z(), Dst.Z());
    if (Op->EnsureZeroUpperHalf) {
      ///< Match CVTPD2DQ/CVTTPD2DQ behaviour if necessary by zeroing the upper bits here.
      if (Is256Bit) {
        mov(Dst.Q(), Dst.Q());
      } else {
        mov(Dst.D(), Dst.D());
      }
    }
  } else {
    ///< Convert f64 directly to i64 using single-instruction AdvSIMD rounding conversion where available.
    switch (Round) {
    case IR::RoundMode::Nearest: fcvtns(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Vector.Q()); break;
    case IR::RoundMode::NegInfinity: fcvtms(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Vector.Q()); break;
    case IR::RoundMode::PosInfinity: fcvtps(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Vector.Q()); break;
    case IR::RoundMode::TowardsZero: fcvtzs(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Vector.Q()); break;
    case IR::RoundMode::Host:
      frinti(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Vector.Q());
      fcvtzs(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Dst.Q());
      break;
    }

    ///< Saturating narrow i64 -> i32
    ///
    ///< The caller(Vector_CVT_Float_To_Int32Impl) only fixes up positive overflow:
    ///< it tests MaxF > Src (MaxF = 2^31) and swaps in CVTMAX_I32 (0x80000000) where
    ///< the test fails.
    ///
    ///< Sources below INT32_MIN are handled by sqxtn:
    ///< ARM saturates to INT32_MIN, which is 0x80000000 the same value as
    ///< x86's integer-indefinite value.
    sqxtn(ARMEmitter::SubRegSize::i32Bit, Dst.D(), Dst.D());
  }
}

} // namespace FEXCore::CPU
