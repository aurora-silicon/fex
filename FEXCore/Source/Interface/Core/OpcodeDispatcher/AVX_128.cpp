// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-to-ir, opcodes|dispatcher-implementations
desc: Handles x86/64 AVX instructions to 128-bit IR
$end_info$
*/

#include "Interface/Core/X86Tables/X86Tables.h"

#include <FEXCore/Utils/LogManager.h>
#include "Interface/Core/OpcodeDispatcher.h"

#include <array>
#include <bit>
#include <cstdint>
#include <tuple>
#include <utility>

namespace FEXCore::IR {
class OrderedNode;

namespace {
  template<typename RegCacheT, typename EmitterT>
  bool HasSameCachedYMMHalves(const RegCacheT& RegCache, EmitterT* Emit, uint32_t LowIdx, uint32_t HighIdx, uint32_t XMM) {
    const uint64_t HighBit = 1ULL << HighIdx;
    if ((RegCache.Cached & HighBit) == 0 || (RegCache.Partial & HighBit) != 0) {
      return false;
    }
    const Ref HighDef = RegCache.LastDef[HighIdx];
    if (HighDef == nullptr || RegCache.Value[HighIdx] != HighDef) {
      return false;
    }
    const Ref LowDef = RegCache.LastDef[LowIdx];
    if (LowDef != nullptr && LowDef == HighDef) {
      return true;
    }
    if (!LowDef || RegCache.LastDefIndex[LowIdx] < RegCache.LastDefIndex[HighIdx]) {
      const auto* Hdr = Emit->GetOpHeader(Emit->WrapNode(HighDef));
      if (Hdr->Op == OP_LOADREGISTER && Hdr->Size == OpSize::i128Bit) {
        const auto* LoadOp = Hdr->template C<IR::IROp_LoadRegister>();
        return LoadOp->Class == RegClass::FPR && LoadOp->Reg == XMM;
      }
    }
    return false;
  }
} // namespace

#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

OpDispatchBuilder::RefPair OpDispatchBuilder::AVX128_LoadSource_WithOpSize(
  const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, uint32_t Flags, bool NeedsHigh, MemoryAccessType AccessType) {

  if (Operand.IsGPR()) {
    const auto gpr = Operand.Data.GPR.GPR;
    LOGMAN_THROW_A_FMT(gpr >= FEXCore::X86State::REG_XMM_0 && gpr <= FEXCore::X86State::REG_XMM_15, "must be AVX reg");
    const auto gprIndex = gpr - X86State::REG_XMM_0;
    return {
      .Low = AVX128_LoadXMMRegister(gprIndex, false),
      .High = NeedsHigh ? AVX128_LoadXMMRegister(gprIndex, true) : nullptr,
    };
  } else {
    LOGMAN_THROW_A_FMT(IsOperandMem(Operand, true), "only memory sources");

    if (Operand.IsSIB()) {
      const bool IsVSIB = (Op->Flags & X86Tables::DecodeFlags::FLAG_VSIB_BYTE) != 0;
      LOGMAN_THROW_A_FMT(!IsVSIB, "VSIB uses LoadVSIB instead");
    }

    const AddressMode A = DecodeAddress(Op, Operand, AccessType, true /* IsLoad */);
    if (NeedsHigh) {
      return _LoadMemPairFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit);
    } else {
      return {.Low = _LoadMemFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit)};
    }
  }
}

OpDispatchBuilder::RefVSIB OpDispatchBuilder::AVX128_LoadVSIB(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand,
                                                              uint32_t Flags, OpSize AddrElementSize, bool NeedsHigh) {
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
    .Low = AVX128_LoadXMMRegister(Index_XMM_gpr, false),
    .High = NeedsHigh ? AVX128_LoadXMMRegister(Index_XMM_gpr, true) : Invalid(),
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

void OpDispatchBuilder::AVX128_StoreResult_WithOpSize(FEXCore::X86Tables::DecodedOp Op, const FEXCore::X86Tables::DecodedOperand& Operand,
                                                      const RefPair Src, MemoryAccessType AccessType) {
  if (Operand.IsGPR()) {
    const auto gpr = Operand.Data.GPR.GPR;
    LOGMAN_THROW_A_FMT(gpr >= FEXCore::X86State::REG_XMM_0 && gpr <= FEXCore::X86State::REG_XMM_15, "expected AVX register");
    const auto gprIndex = gpr - X86State::REG_XMM_0;

    if (Src.Low) {
      AVX128_StoreXMMRegister(gprIndex, Src.Low, false);
    }

    if (Src.High) {
      AVX128_StoreXMMRegister(gprIndex, Src.High, true);
    }
  } else {
    AddressMode A = DecodeAddress(Op, Operand, AccessType, false /* IsLoad */);

    if (Src.High) {
      _StoreMemPairFPRAutoTSO(OpSize::i128Bit, A, Src.Low, Src.High, OpSize::i8Bit);
    } else {
      _StoreMemFPRAutoTSO(OpSize::i128Bit, A, Src.Low, OpSize::i8Bit);
    }
  }
}

Ref OpDispatchBuilder::AVX128_LoadXMMRegister(uint32_t XMM, bool High) {
  if (High) {
    const uint8_t Index = AVXHigh0Index + XMM;
    const uint64_t Bit = 1ULL << Index;
    if (!(RegCache.Cached & Bit) && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0) {
      RecordAVXHighUse(Index);
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      RegCache.Value[Index] = Zero;
      RegCache.Cached |= Bit;
      RegCache.Partial &= ~Bit;
      return Zero;
    }
    return LoadContext(Index);
  } else {
    return LoadXMMRegister(XMM);
  }
}

void OpDispatchBuilder::AVX128_StoreXMMRegister(uint32_t XMM, const Ref Src, bool High) {
  if (High) {
    const uint8_t Index = AVXHigh0Index + XMM;
    const uint64_t Bit = 1ULL << Index;
    if (((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0 && (RegCache.Written & Bit) == 0 && IsVectorKnownZero(Src)) {
      // CPUState.avx_high[XMM] already holds zero in memory; keep it cleanly zeroed without dirtying RegCache.
      return;
    }
    StoreContext(Index, Src);
  } else {
    StoreXMMRegister(XMM, Src);
  }
}

void OpDispatchBuilder::AVX128_VMOVAPS(OpcodeArgs) {
  // Reg <- Mem or Reg <- Reg
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    if (!Is128Bit) {
      // 256-bit self-move is an architectural no-op.
      return;
    }
    // 128-bit self-move only zeroes the upper 128 bits.
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
    return;
  }

  if (Is128Bit) {
    // Zero upper 128-bits
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);

    ///< Zero upper bits when destination is GPR.
    if (Op->Dest.IsGPR()) {
      Src.High = LoadZeroVector(OpSize::i128Bit);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
  } else {
    // Copy or memory load
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
  }
}

void OpDispatchBuilder::AVX128_VMOVScalarImpl(OpcodeArgs, IR::OpSize ElementSize) {
  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    // VMOVSS/SD xmm1, xmm2, xmm3
    // Lower 128-bits are merged
    // Upper 128-bits are zero'd
    if (Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
      Ref High = LoadZeroVector(OpSize::i128Bit);
      if (Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
        AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = High});
        return;
      }
      auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Src1.Low, .High = High});
      return;
    }
    auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
    auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);
    Ref Result = _VInsElement(OpSize::i128Bit, ElementSize, 0, 0, Src1.Low, Src2.Low);
    auto High = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result, .High = High});
  } else if (Op->Dest.IsGPR()) {
    // VMOVSS/SD xmm1, mem32/mem64
    Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[1], ElementSize, Op->Flags);
    auto High = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Src, .High = High});
  } else {
    // VMOVSS/SD mem32/mem64, xmm1
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src.Low, ElementSize);
  }
}

void OpDispatchBuilder::AVX128_VMOVSD(OpcodeArgs) {
  AVX128_VMOVScalarImpl(Op, OpSize::i64Bit);
}

void OpDispatchBuilder::AVX128_VMOVSS(OpcodeArgs) {
  AVX128_VMOVScalarImpl(Op, OpSize::i32Bit);
}

void OpDispatchBuilder::AVX128_VectorALU(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    switch (IROp) {
    case IR::OP_VCMPEQ: {
      Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      RefPair Result {.Low = AllOnes, .High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : AllOnes};
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
    case IR::OP_VXOR:
    case IR::OP_VSUB:
    case IR::OP_VSQSUB:
    case IR::OP_VUQSUB:
    case IR::OP_VCMPGT: {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    case IR::OP_VAND:
    case IR::OP_VOR:
    case IR::OP_VSMIN:
    case IR::OP_VUMIN:
    case IR::OP_VSMAX:
    case IR::OP_VUMAX:
    case IR::OP_VURAVG: {
      if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
        if (!Is128Bit) {
          return;
        }
        AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
        return;
      }
      auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
      if (Is128Bit) {
        Src.High = LoadZeroVector(OpSize::i128Bit);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
      return;
    }
    default: break;
    }
  }

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<HalfKnown, HalfKnown> {
    if (!Operand.IsGPR()) {
      return {};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    return {Low, High};
  };

  enum class HalfFold : uint8_t {
    None,
    Zero,
    AllOnes,
    CopySrc1,
    CopySrc2,
    NotSrc1,
    NotSrc2,
    NegSrc1,
    NegSrc2,
    CmpEqZSrc1,
    CmpEqZSrc2,
    CmpGtZSrc1,
    CmpLtZSrc2,
  };

  auto ClassifyFold = [IROp](HalfKnown K1, HalfKnown K2) -> HalfFold {
    if (!K1.Zero && !K1.AllOnes && !K2.Zero && !K2.AllOnes) {
      return HalfFold::None;
    }
    switch (IROp) {
    case IR::OP_VCMPEQ:
      if ((K1.Zero && K2.Zero) || (K1.AllOnes && K2.AllOnes)) {
        return HalfFold::AllOnes;
      }
      if ((K1.Zero && K2.AllOnes) || (K1.AllOnes && K2.Zero)) {
        return HalfFold::Zero;
      }
      if (K2.Zero) {
        return HalfFold::CmpEqZSrc1;
      }
      if (K1.Zero) {
        return HalfFold::CmpEqZSrc2;
      }
      return HalfFold::None;
    case IR::OP_VCMPGT:
      if ((K1.Zero && K2.Zero) || (K1.AllOnes && K2.AllOnes) || (K1.AllOnes && K2.Zero)) {
        return HalfFold::Zero;
      }
      if (K1.Zero && K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      if (K2.Zero) {
        return HalfFold::CmpGtZSrc1;
      }
      if (K1.Zero) {
        return HalfFold::CmpLtZSrc2;
      }
      return HalfFold::None;
    case IR::OP_VXOR:
      if ((K1.Zero && K2.Zero) || (K1.AllOnes && K2.AllOnes)) {
        return HalfFold::Zero;
      }
      if ((K1.Zero && K2.AllOnes) || (K1.AllOnes && K2.Zero)) {
        return HalfFold::AllOnes;
      }
      if (K2.Zero) {
        return HalfFold::CopySrc1;
      }
      if (K1.Zero) {
        return HalfFold::CopySrc2;
      }
      if (K2.AllOnes) {
        return HalfFold::NotSrc1;
      }
      if (K1.AllOnes) {
        return HalfFold::NotSrc2;
      }
      return HalfFold::None;
    case IR::OP_VAND:
      if (K1.Zero || K2.Zero) {
        return HalfFold::Zero;
      }
      if (K1.AllOnes && K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      if (K2.AllOnes) {
        return HalfFold::CopySrc1;
      }
      if (K1.AllOnes) {
        return HalfFold::CopySrc2;
      }
      return HalfFold::None;
    case IR::OP_VOR:
      if (K1.AllOnes || K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K2.Zero) {
        return HalfFold::CopySrc1;
      }
      if (K1.Zero) {
        return HalfFold::CopySrc2;
      }
      return HalfFold::None;
    case IR::OP_VADD:
    case IR::OP_VUQADD:
    case IR::OP_VSQADD:
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K2.Zero) {
        return HalfFold::CopySrc1;
      }
      if (K1.Zero) {
        return HalfFold::CopySrc2;
      }
      return HalfFold::None;
    case IR::OP_VSUB:
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K2.Zero) {
        return HalfFold::CopySrc1;
      }
      if (K1.Zero) {
        return HalfFold::NegSrc2;
      }
      return HalfFold::None;
    case IR::OP_VSQSUB:
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K2.Zero) {
        return HalfFold::CopySrc1;
      }
      return HalfFold::None;
    case IR::OP_VUQSUB:
      if (K1.Zero) {
        return HalfFold::Zero;
      }
      if (K2.Zero) {
        return HalfFold::CopySrc1;
      }
      return HalfFold::None;
    case IR::OP_VMUL:
      if (K1.Zero || K2.Zero) {
        return HalfFold::Zero;
      }
      if (K2.AllOnes) {
        return HalfFold::NegSrc1;
      }
      if (K1.AllOnes) {
        return HalfFold::NegSrc2;
      }
      return HalfFold::None;
    case IR::OP_VUMIN:
      if (K1.Zero || K2.Zero) {
        return HalfFold::Zero;
      }
      if (K1.AllOnes && K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      if (K2.AllOnes) {
        return HalfFold::CopySrc1;
      }
      if (K1.AllOnes) {
        return HalfFold::CopySrc2;
      }
      return HalfFold::None;
    case IR::OP_VUMAX:
      if (K1.AllOnes || K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K2.Zero) {
        return HalfFold::CopySrc1;
      }
      if (K1.Zero) {
        return HalfFold::CopySrc2;
      }
      return HalfFold::None;
    case IR::OP_VSMIN:
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K1.AllOnes && K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      if ((K1.Zero && K2.AllOnes) || (K1.AllOnes && K2.Zero)) {
        return HalfFold::AllOnes;
      }
      return HalfFold::None;
    case IR::OP_VSMAX:
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K1.AllOnes && K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      if ((K1.Zero && K2.AllOnes) || (K1.AllOnes && K2.Zero)) {
        return HalfFold::Zero;
      }
      return HalfFold::None;
    case IR::OP_VURAVG:
      if (K1.Zero && K2.Zero) {
        return HalfFold::Zero;
      }
      if (K1.AllOnes && K2.AllOnes) {
        return HalfFold::AllOnes;
      }
      return HalfFold::None;
    default: return HalfFold::None;
    }
  };

  auto FoldNeedsSrc1 = [](HalfFold F) {
    return F == HalfFold::None || F == HalfFold::CopySrc1 || F == HalfFold::NotSrc1 || F == HalfFold::NegSrc1 ||
           F == HalfFold::CmpEqZSrc1 || F == HalfFold::CmpGtZSrc1;
  };
  auto FoldNeedsSrc2 = [](HalfFold F) {
    return F == HalfFold::None || F == HalfFold::CopySrc2 || F == HalfFold::NotSrc2 || F == HalfFold::NegSrc2 ||
           F == HalfFold::CmpEqZSrc2 || F == HalfFold::CmpLtZSrc2;
  };

  auto HasSameHalves = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> bool {
    if (Is128Bit || !Operand.IsGPR()) {
      return false;
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
  };

  const auto [Src0LowKnown, Src0HighKnown] = QueryKnown(Op->Src[0]);
  const auto [Src1LowKnown, Src1HighKnown] = QueryKnown(Op->Src[1]);
  const HalfFold LowFold = ClassifyFold(Src0LowKnown, Src1LowKnown);
  const HalfFold HighFold = Is128Bit ? HalfFold::Zero : ClassifyFold(Src0HighKnown, Src1HighKnown);

  const bool DestIsSrc0 = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  const bool DestIsSrc1 = Op->Dest.IsGPR() && Op->Src[1].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;
  const bool KeepLow = (LowFold == HalfFold::CopySrc1 && DestIsSrc0) || (LowFold == HalfFold::CopySrc2 && DestIsSrc1);
  const bool KeepHigh = !Is128Bit && ((HighFold == HalfFold::CopySrc1 && DestIsSrc0) || (HighFold == HalfFold::CopySrc2 && DestIsSrc1));
  const bool ReuseLowForHigh =
    !Is128Bit && !KeepLow && !KeepHigh && LowFold == HighFold && HasSameHalves(Op->Src[0]) && HasSameHalves(Op->Src[1]);

  // Always load memory operands in full to preserve page fault semantics.
  const bool NeedSrc0Low = !Op->Src[0].IsGPR() || (!KeepLow && FoldNeedsSrc1(LowFold));
  const bool NeedSrc0High = !Is128Bit && (!Op->Src[0].IsGPR() || (!KeepHigh && !ReuseLowForHigh && FoldNeedsSrc1(HighFold)));
  const bool NeedSrc1Low = !Op->Src[1].IsGPR() || (!KeepLow && FoldNeedsSrc2(LowFold));
  const bool NeedSrc1High = !Is128Bit && (!Op->Src[1].IsGPR() || (!KeepHigh && !ReuseLowForHigh && FoldNeedsSrc2(HighFold)));

  auto LoadOptional = [this, Op, Is128Bit](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!Operand.IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, !Is128Bit);
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {
      .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
      .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
    };
  };

  auto Src1 = LoadOptional(Op->Src[0], NeedSrc0Low, NeedSrc0High);
  auto Src2 = LoadOptional(Op->Src[1], NeedSrc1Low, NeedSrc1High);

  if (KeepLow && KeepHigh) {
    return;
  }

  const bool TryBitwiseSelect = (IROp == OP_VOR || IROp == OP_VXOR) && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Src[1].IsGPR();
  int32_t DestXMM = -1;
  int32_t Src0XMM = -1;
  int32_t Src1XMM = -1;
  if (TryBitwiseSelect) {
    const int32_t DestIdx = VectorOperandIndex(Op->Dest);
    const int32_t Src0Idx = VectorOperandIndex(Op->Src[0]);
    const int32_t Src1Idx = VectorOperandIndex(Op->Src[1]);
    if (DestIdx >= FPR0Index && Src0Idx >= FPR0Index && Src1Idx >= FPR0Index) {
      DestXMM = DestIdx - FPR0Index;
      Src0XMM = Src0Idx - FPR0Index;
      Src1XMM = Src1Idx - FPR0Index;
    }
  }

  Ref CachedAllOnes {};
  auto GetAllOnes = [this, &CachedAllOnes]() {
    if (!CachedAllOnes) {
      CachedAllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return CachedAllOnes;
  };

  auto EmitFolded = [&](HalfFold Fold, Ref Lhs, Ref Rhs) -> Ref {
    switch (Fold) {
    case HalfFold::Zero: return LoadZeroVector(OpSize::i128Bit);
    case HalfFold::AllOnes: return GetAllOnes();
    case HalfFold::CopySrc1: return Lhs;
    case HalfFold::CopySrc2: return Rhs;
    case HalfFold::NotSrc1: return _VNot(OpSize::i128Bit, Lhs);
    case HalfFold::NotSrc2: return _VNot(OpSize::i128Bit, Rhs);
    case HalfFold::NegSrc1: return _VNeg(OpSize::i128Bit, ElementSize, Lhs);
    case HalfFold::NegSrc2: return _VNeg(OpSize::i128Bit, ElementSize, Rhs);
    case HalfFold::CmpEqZSrc1: return _VCMPEQZ(OpSize::i128Bit, ElementSize, Lhs);
    case HalfFold::CmpEqZSrc2: return _VCMPEQZ(OpSize::i128Bit, ElementSize, Rhs);
    case HalfFold::CmpGtZSrc1: return _VCMPGTZ(OpSize::i128Bit, ElementSize, Lhs);
    case HalfFold::CmpLtZSrc2: return _VCMPLTZ(OpSize::i128Bit, ElementSize, Rhs);
    case HalfFold::None: return nullptr;
    }
    return nullptr;
  };

  Ref Result_Low {};
  if (!KeepLow) {
    Result_Low = EmitFolded(LowFold, Src1.Low, Src2.Low);
    if (!Result_Low && DestXMM >= 0) {
      Result_Low = TryEmitBitwiseSelectLow(Op, DestXMM, Src0XMM, Src1XMM, Src1.Low, Src2.Low);
    }
    if (!Result_Low) {
      DeriveOp(LowOp, IROp, _VAdd(OpSize::i128Bit, ElementSize, Src1.Low, Src2.Low));
      Result_Low = LowOp;
    }
  }

  if (Is128Bit) {
    auto High = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = High});
  } else {
    Ref Result_High {};
    if (ReuseLowForHigh) {
      Result_High = Result_Low;
    } else if (!KeepHigh) {
      Result_High = EmitFolded(HighFold, Src1.High, Src2.High);
      if (!Result_High && DestXMM >= 0) {
        Result_High = TryEmitBitwiseSelectHigh(DestXMM, Src0XMM, Src1XMM, Src1.High, Src2.High);
      }
      if (!Result_High) {
        DeriveOp(HighOp, IROp, _VAdd(OpSize::i128Bit, ElementSize, Src1.High, Src2.High));
        Result_High = HighOp;
      }
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_High});
  }
}

void OpDispatchBuilder::AVX128_VectorUnary(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    const bool HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    if (IROp == OP_VABS && (LowZero || HighZero)) {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      Ref Result_Low = LowZero ? Zero : nullptr;
      Ref Result_High = (Is128Bit || HighZero) ? Zero : nullptr;
      if (!Result_Low) {
        Ref LowSrc = AVX128_LoadXMMRegister(SrcXMM, false);
        DeriveOp(LowRes, IROp, _VFSqrt(OpSize::i128Bit, ElementSize, LowSrc));
        Result_Low = LowRes;
      }
      if (!Result_High) {
        Ref HighSrc = AVX128_LoadXMMRegister(SrcXMM, true);
        DeriveOp(HighRes, IROp, _VFSqrt(OpSize::i128Bit, ElementSize, HighSrc));
        Result_High = HighRes;
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_High});
      return;
    }

    if (!Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM)) {
      Ref LowSrc = AVX128_LoadXMMRegister(SrcXMM, false);
      DeriveOp(Result_Low, IROp, _VFSqrt(OpSize::i128Bit, ElementSize, LowSrc));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_Low});
      return;
    }
  }

  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  DeriveOp(Result_Low, IROp, _VFSqrt(OpSize::i128Bit, ElementSize, Src.Low));

  if (Is128Bit) {
    auto High = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = High});
  } else {
    DeriveOp(Result_High, IROp, _VFSqrt(OpSize::i128Bit, ElementSize, Src.High));
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_High});
  }
}

void OpDispatchBuilder::AVX128_VectorUnaryImpl(OpcodeArgs, IR::OpSize SrcSize, IR::OpSize ElementSize,
                                               std::function<Ref(IR::OpSize ElementSize, Ref Src)> Helper) {
  const auto Is128Bit = SrcSize == OpSize::i128Bit;

  if (!Is128Bit && Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    if (HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM)) {
      Ref LowSrc = AVX128_LoadXMMRegister(SrcXMM, false);
      Ref Result_Low = Helper(ElementSize, LowSrc);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_Low});
      return;
    }
  }

  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  RefPair Result {};
  Result.Low = Helper(ElementSize, Src.Low);

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = Helper(ElementSize, Src.High);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VectorBinaryImpl(OpcodeArgs, IR::OpSize SrcSize, IR::OpSize ElementSize,
                                                std::function<Ref(IR::OpSize ElementSize, Ref Src1, Ref Src2)> Helper) {
  const auto Is128Bit = SrcSize == OpSize::i128Bit;

  if (!Is128Bit && Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    auto HasSameHalves = [this](const X86Tables::DecodedOperand& Operand) -> bool {
      const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    };
    if (HasSameHalves(Op->Src[0]) && HasSameHalves(Op->Src[1])) {
      Ref Src1Low = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, false);
      Ref Src2Low = AVX128_LoadXMMRegister(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0, false);
      Ref Result_Low = Helper(ElementSize, Src1Low, Src2Low);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_Low});
      return;
    }
  }

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
  RefPair Result {};
  Result.Low = Helper(ElementSize, Src1.Low, Src2.Low);

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = Helper(ElementSize, Src1.High, Src2.High);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VectorBinaryPartsImpl(OpcodeArgs,
                                                     std::function<Ref(Ref Src1, Ref Src2, int32_t Src1Index, int32_t Src2Index)> Helper) {
  const auto Is128Bit = OpSizeFromDst(Op) == OpSize::i128Bit;

  if (!Is128Bit && Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    auto HasSameHalves = [this](const X86Tables::DecodedOperand& Operand) -> bool {
      const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    };
    if (HasSameHalves(Op->Src[0]) && HasSameHalves(Op->Src[1])) {
      Ref Src1Low = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, false);
      Ref Src2Low = AVX128_LoadXMMRegister(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0, false);
      Ref Result_Low = Helper(Src1Low, Src2Low, VectorOperandIndex(Op->Src[0]), VectorOperandIndex(Op->Src[1]));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_Low});
      return;
    }
  }

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
  RefPair Result {};
  Result.Low = Helper(Src1.Low, Src2.Low, VectorOperandIndex(Op->Src[0]), VectorOperandIndex(Op->Src[1]));

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = Helper(Src1.High, Src2.High, VectorOperandIndex(Op->Src[0], true), VectorOperandIndex(Op->Src[1], true));
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VectorTrinaryImpl(OpcodeArgs, IR::OpSize SrcSize, IR::OpSize ElementSize, Ref Src3,
                                                 std::function<Ref(IR::OpSize ElementSize, Ref Src1, Ref Src2, Ref Src3)> Helper) {
  const auto Is128Bit = SrcSize == OpSize::i128Bit;

  if (!Is128Bit && Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    auto HasSameHalves = [this](const X86Tables::DecodedOperand& Operand) -> bool {
      const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    };
    if (HasSameHalves(Op->Src[0]) && HasSameHalves(Op->Src[1])) {
      Ref Src1Low = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, false);
      Ref Src2Low = AVX128_LoadXMMRegister(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0, false);
      Ref Result_Low = Helper(ElementSize, Src1Low, Src2Low, Src3);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_Low});
      return;
    }
  }

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
  RefPair Result {};
  Result.Low = Helper(ElementSize, Src1.Low, Src2.Low, Src3);

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = Helper(ElementSize, Src1.High, Src2.High, Src3);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VectorShiftWideImpl(OpcodeArgs, IR::OpSize ElementSize, IROps IROp) {
  const auto Is128Bit = GetSrcSize(Op) == Core::CPUState::XMM_SSE_REG_SIZE;

  bool Src1LowZero = false;
  bool Src1HighZero = false;
  bool Src1LowAllOnes = false;
  bool Src1HighAllOnes = false;
  bool Src1IdenticalHalves = false;
  if (Op->Src[0].IsGPR()) {
    const uint32_t Src1XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + Src1XMM)) & 1ULL) != 0;
    Src1LowZero = ((RegCache.VectorZeroValid >> Src1XMM) & 1U) != 0;
    Src1HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + Src1XMM)) & 1U) != 0;
    Src1LowAllOnes = IROp == OP_VSSHRSWIDE && ((RegCache.VectorAllOnesValid >> Src1XMM) & 1U) != 0;
    Src1HighAllOnes = IROp == OP_VSSHRSWIDE && HighCached && ((RegCache.VectorAllOnesValid >> (16U + Src1XMM)) & 1U) != 0;
    Src1IdenticalHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + Src1XMM, AVXHigh0Index + Src1XMM, Src1XMM);

    const bool LowConst = Src1LowZero || Src1LowAllOnes;
    const bool HighConst = Is128Bit || Src1HighZero || Src1HighAllOnes;
    if (LowConst && HighConst) {
      if (!Op->Src[1].IsGPR()) {
        (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);
      }
      Ref Zero = (Src1LowZero || Is128Bit || Src1HighZero) ? LoadZeroVector(OpSize::i128Bit) : nullptr;
      Ref AllOnes = (Src1LowAllOnes || Src1HighAllOnes) ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) : nullptr;
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Src1LowAllOnes ? AllOnes : Zero, .High = Src1HighAllOnes ? AllOnes : Zero});
      return;
    }
  }

  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);
  const bool ShiftZero = IsVectorKnownZero(Src2.Low);
  const bool ShiftAllOnes = IsVectorKnownAllOnes(Src2.Low);

  if (ShiftZero) {
    if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
      if (!Is128Bit) {
        return;
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
      return;
    }
    auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    if (Is128Bit) {
      Src1.High = LoadZeroVector(OpSize::i128Bit);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src1);
    return;
  }

  if (ShiftAllOnes) {
    if (IROp != OP_VSSHRSWIDE) {
      if (!Op->Src[0].IsGPR()) {
        (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
      }
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    const uint64_t MaxShift = IR::OpSizeAsBits(ElementSize) - 1;
    RefPair Result {};
    if (Src1IdenticalHalves) {
      Ref LowSrc = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, false);
      Result.Low = _VSShrI(OpSize::i128Bit, ElementSize, LowSrc, MaxShift);
      Result.High = Result.Low;
    } else {
      auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit && !Src1HighZero && !Src1HighAllOnes);
      Result.Low = Src1LowZero ? LoadZeroVector(OpSize::i128Bit) :
                                 (Src1LowAllOnes ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) :
                                                   _VSShrI(OpSize::i128Bit, ElementSize, Src1.Low, MaxShift));
      Result.High = Is128Bit || Src1HighZero ? LoadZeroVector(OpSize::i128Bit) :
                                               (Src1HighAllOnes ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) :
                                                                  _VSShrI(OpSize::i128Bit, ElementSize, Src1.High, MaxShift));
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  const bool NeedLow = !Src1LowZero && !Src1LowAllOnes;
  const bool NeedHigh = !Is128Bit && !Src1HighZero && !Src1HighAllOnes && !Src1IdenticalHalves;
  RefPair Src1 {};
  if (Op->Src[0].IsGPR()) {
    const uint32_t Src1XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    Src1.Low = NeedLow ? AVX128_LoadXMMRegister(Src1XMM, false) : nullptr;
    Src1.High = NeedHigh ? AVX128_LoadXMMRegister(Src1XMM, true) : nullptr;
  } else {
    Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  }

  RefPair Result {};
  if (NeedLow && NeedHigh && !CTX->HostFeatures.SupportsSVE128()) {
    // Hoist the 64-bit unsigned shift count saturation, sign negation, and element broadcast once
    // across both 128-bit halves of a 256-bit AdvSIMD shift.
    // uqshl #57 + ushr #57 clamps any 64-bit unsigned shift count into [0, 127], which fits in
    // ARMv8 USHL/SSHL's signed 8-bit shift count (both +127 and -127 fit in int8_t without overflow)
    // and saturates all 16/32/64-bit x86 shifts identically to clamping at 64.
    Ref Clamped = _VUShrI(OpSize::i128Bit, OpSize::i64Bit, _VUQSHL(OpSize::i128Bit, OpSize::i64Bit, Src2.Low, 57), 57);
    if (IROp != OP_VUSHLSWIDE) {
      Clamped = _VNeg(OpSize::i128Bit, OpSize::i8Bit, Clamped);
    }
    Ref ShiftVec = _VDupElement(OpSize::i128Bit, OpSize::i8Bit, Clamped, 0);

    if (IROp == OP_VSSHRSWIDE) {
      Result.Low = _VSShl(OpSize::i128Bit, ElementSize, Src1.Low, ShiftVec);
      Result.High = _VSShl(OpSize::i128Bit, ElementSize, Src1.High, ShiftVec);
    } else {
      Result.Low = _VUShl(OpSize::i128Bit, ElementSize, Src1.Low, ShiftVec, false);
      Result.High = _VUShl(OpSize::i128Bit, ElementSize, Src1.High, ShiftVec, false);
    }

    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  // Incoming element size for the shift source is always 8-bytes in the lower register.
  if (NeedLow) {
    DeriveOp(Low, IROp, _VUShrSWide(OpSize::i128Bit, ElementSize, Src1.Low, Src2.Low));
    Result.Low = Low;
  } else {
    Result.Low = Src1LowAllOnes ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) : LoadZeroVector(OpSize::i128Bit);
  }

  if (Is128Bit || Src1HighZero) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else if (Src1HighAllOnes) {
    Result.High = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
  } else if (Src1IdenticalHalves) {
    Result.High = Result.Low;
  } else {
    DeriveOp(High, IROp, _VUShrSWide(OpSize::i128Bit, ElementSize, Src1.High, Src2.Low));
    Result.High = High;
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VectorShiftImmImpl(OpcodeArgs, IR::OpSize ElementSize, IROps IROp) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;
  uint64_t ShiftConstant = Op->Src[1].Literal();
  const uint64_t BitWidth = IR::OpSizeAsBits(ElementSize);

  if (ShiftConstant == 0) [[unlikely]] {
    if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
      if (!Is128Bit) {
        return;
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
      return;
    }
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    if (Is128Bit) {
      Src.High = LoadZeroVector(OpSize::i128Bit);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
    return;
  }

  if (ShiftConstant >= BitWidth) {
    if (IROp == OP_VSHLI || IROp == OP_VUSHRI) {
      if (!Op->Src[0].IsGPR()) {
        (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
      }
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    if (IROp == OP_VSSHRI) {
      // Saturate arithmetic right-shift counts to BitWidth - 1 so GetCanonicalMaskWidth recognizes them.
      ShiftConstant = BitWidth - 1;
    }
  }

  bool LowZero = false;
  bool HighZero = false;
  bool LowAllOnes = false;
  bool HighAllOnes = false;
  bool IdenticalHalves = false;
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    LowAllOnes = IROp == OP_VSSHRI && ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    HighAllOnes = IROp == OP_VSSHRI && HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;
    IdenticalHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM);
  }

  const bool NeedLow = !LowZero && !LowAllOnes;
  const bool NeedHigh = !Is128Bit && !HighZero && !HighAllOnes && !IdenticalHalves;
  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    Src.Low = NeedLow ? AVX128_LoadXMMRegister(SrcXMM, false) : nullptr;
    Src.High = NeedHigh ? AVX128_LoadXMMRegister(SrcXMM, true) : nullptr;
  } else {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  }

  RefPair Result {};
  if (NeedLow) {
    DeriveOp(Low, IROp, _VUShrI(OpSize::i128Bit, ElementSize, Src.Low, ShiftConstant));
    Result.Low = Low;
  } else {
    Result.Low = LowAllOnes ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) : LoadZeroVector(OpSize::i128Bit);
  }

  if (Is128Bit || HighZero) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else if (HighAllOnes) {
    Result.High = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
  } else if (IdenticalHalves) {
    Result.High = Result.Low;
  } else {
    DeriveOp(High, IROp, _VUShrI(OpSize::i128Bit, ElementSize, Src.High, ShiftConstant));
    Result.High = High;
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VectorXOR(OpcodeArgs) {
  // Special case for vector xor with itself being the optimal way for x86 to zero vector registers.
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, AVX128_Zext(LoadZeroVector(OpSize::i128Bit)));
    return;
  }

  ///< Regular code path
  AVX128_VectorALU(Op, OP_VXOR, OpSize::i128Bit);
}

void OpDispatchBuilder::AVX128_VZERO(OpcodeArgs) {
  const auto DstSize = GetDstSize(Op);
  const auto IsVZEROALL = DstSize == Core::CPUState::XMM_AVX_REG_SIZE;
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  if (IsVZEROALL) {
    // NOTE: Despite the name being VZEROALL, this will still only ever
    //       zero out up to the first 16 registers (even on AVX-512, where we have 32 registers)
    for (uint32_t i = 0; i < NumRegs; i++) {
      // Explicitly not caching named vector zero. This ensures that every register gets movi #0.0 directly.
      Ref ZeroVector = LoadUncachedZeroVector(OpSize::i128Bit);
      AVX128_StoreXMMRegister(i, ZeroVector, false);
    }
  }

  const uint32_t HighZeroMask = (1U << NumRegs) - 1U;
  const uint32_t HighWrittenMask = static_cast<uint32_t>((RegCache.Written >> AVXHigh0Index) & HighZeroMask);
  const uint32_t HighCleanZeroMask = (RegCache.VectorZeroValid >> 16U) & HighZeroMask & ~HighWrittenMask;
  if (HighCleanZeroMask == HighZeroMask) {
    return;
  }

  // VZEROUPPER/VZEROALL only ever zero up to the first NumRegs upper halves.
  for (uint32_t i = 0; i < NumRegs; ++i) {
    InvalidateReg(AVXHigh0Index + i);
  }
  RegCache.Partial &= ~(static_cast<uint64_t>(HighZeroMask) << AVXHigh0Index);
  CurrentHeader->HasAVXHigh = true;
  _ContextClear(offsetof(FEXCore::Core::CPUState, avx_high), sizeof(FEXCore::Core::CPUState::avx_high[0]) * NumRegs);

  const uint32_t Watermark = DualListData.ListSize() / sizeof(OrderedNode);
  RegCache.VectorZeroValid |= HighZeroMask << 16U;
  for (uint32_t i = 0; i < NumRegs; ++i) {
    RegCache.VectorZeroSince[16U + i] = Watermark;
  }
}

void OpDispatchBuilder::AVX128_MOVVectorNT(OpcodeArgs) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  if (Op->Dest.IsGPR()) {
    ///< MOVNTDQA load non-temporal comes from SSE4.1 and is extended by AVX/AVX2.
    if (!CTX->HostFeatures.SupportsSVE128()) {
      // Without SVE128 ldnt1b, VLoadNonTemporal lowers to ordinary ldr q; route through
      // STREAM-typed AVX128_LoadSource_WithOpSize for full offset/index folding and ldp q pairing.
      auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit, MemoryAccessType::STREAM);
      if (Is128Bit) {
        Src.High = LoadZeroVector(OpSize::i128Bit);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
    } else {
      RefPair Src {};
      if (Is128Bit) {
        const auto [SrcAddr, Offset] = SelectSVENonTemporalAddress(Op, Op->Src[0], OpSize::i128Bit, true);
        Src.Low = _VLoadNonTemporal(OpSize::i128Bit, SrcAddr, Offset);
        Src.High = LoadZeroVector(OpSize::i128Bit);
      } else {
        const auto [SrcAddr, Offset] = SelectSVENonTemporalAddress(Op, Op->Src[0], OpSize::i128Bit, true);
        const int64_t VL = static_cast<int64_t>(CTX->HostFeatures.SVEVectorLengthInBytes);
        if (VL == 16 && (Offset + 16) <= 7 * VL) {
          Src.Low = _VLoadNonTemporal(OpSize::i128Bit, SrcAddr, Offset);
          Src.High = _VLoadNonTemporal(OpSize::i128Bit, SrcAddr, static_cast<int16_t>(Offset + 16));
        } else {
          Ref BaseAddr = Offset == 0 ? SrcAddr : MakeSegmentAddress(Op, Op->Src[0]);
          Src.Low = _VLoadNonTemporal(OpSize::i128Bit, BaseAddr, 0);
          Src.High = _VLoadNonTemporal(OpSize::i128Bit, BaseAddr, 16);
        }
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
    }
  } else {
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit, MemoryAccessType::STREAM);

    if (Is128Bit) {
      if (!CTX->HostFeatures.SupportsSVE128()) {
        // Without SVE128 stnt1b, VStoreNonTemporal lowers to ordinary str q; use STREAM store
        // so displaced and indexed addressing fold directly.
        AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src, MemoryAccessType::STREAM);
      } else {
        const auto [Dest, Offset] = SelectSVENonTemporalAddress(Op, Op->Dest, OpSize::i128Bit, false);
        _VStoreNonTemporal(OpSize::i128Bit, Src.Low, Dest, Offset);
      }
    } else {
      // For a 256-bit store, use a non-temporal store pair (stnp q) with pair offset/anchor folding.
      const AddressMode A = DecodeAddress(Op, Op->Dest, MemoryAccessType::STREAM, false);
      if (!A.Segment) {
        const auto B = SelectPairAddressMode(A, OpSize::i128Bit);
        _VStoreNonTemporalPair(OpSize::i128Bit, Src.Low, Src.High, B.Base, static_cast<int16_t>(B.Offset));
      } else {
        Ref Dest = MakeSegmentAddress(Op, Op->Dest);
        _VStoreNonTemporalPair(OpSize::i128Bit, Src.Low, Src.High, Dest, 0);
      }
    }
  }
}

void OpDispatchBuilder::AVX128_MOVQ(OpcodeArgs) {
  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  } else {
    Src.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i64Bit, Op->Flags);
  }

  // This instruction is a bit special that if the destination is a register then it'll ZEXT the 64bit source to 256bit
  if (Op->Dest.IsGPR()) {
    // Zero bits [127:64] as well.
    Src.Low = VZeroExtendOperand(OpSize::i64Bit, Op->Src[0], Src.Low);
    Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);
    Src.High = ZeroVector;
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
  } else {
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src.Low, OpSize::i64Bit, OpSize::i64Bit);
  }
}

void OpDispatchBuilder::AVX128_VMOVLP(OpcodeArgs) {
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);

  if (!Op->Dest.IsGPR()) {
    ///< VMOVLPS/PD mem64, xmm1
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src1.Low, OpSize::i64Bit, OpSize::i64Bit);
  } else if (!Op->Src[1].IsGPR()) {
    ///< VMOVLPS/PD xmm1, xmm2, mem64
    // Bits[63:0] come from Src2[63:0]
    // Bits[127:64] come from Src1[127:64]
    Ref Result_Low {};
    if (Op->Dest.Data.GPR.GPR != Op->Src[0].Data.GPR.GPR) {
      // 3-op non-destructive form: load m64 directly with full offset/index folding and insert Src1[127:64].
      Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i64Bit, Op->Flags);
      Result_Low = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, Src2, Src1.Low);
    } else if (!IsZeroOffsetBaseOnlyMem(Op, Op->Src[1])) {
      Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i64Bit, Op->Flags);
      Result_Low = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 0, 0, Src1.Low, Src2);
    } else {
      auto Src2 = MakeSegmentAddress(Op, Op->Src[1]);
      Result_Low = _VLoadVectorElement(OpSize::i128Bit, OpSize::i64Bit, Src1.Low, 0, Src2);
    }
    Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);

    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = ZeroVector});
  } else {
    ///< VMOVHLPS/PD xmm1, xmm2, xmm3
    auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);

    Ref Result_Low = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 0, 1, Src1.Low, Src2.Low);
    Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);

    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = ZeroVector});
  }
}

void OpDispatchBuilder::AVX128_VMOVHP(OpcodeArgs) {
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);

  if (!Op->Dest.IsGPR()) {
    ///< VMOVHPS/PD mem64, xmm1
    // Need to store Bits[127:64]. Use a vector element store.
    auto Dest = MakeSegmentAddress(Op, Op->Dest);
    _VStoreVectorElement(OpSize::i128Bit, OpSize::i64Bit, Src1.Low, 1, Dest);
  } else if (!Op->Src[1].IsGPR()) {
    ///< VMOVHPS/PD xmm2, xmm1, mem64
    // Bits[63:0] come from Src1[63:0]
    // Bits[127:64] come from Src2[63:0]
    Ref Result_Low {};
    if (Op->Dest.Data.GPR.GPR != Op->Src[0].Data.GPR.GPR || !IsZeroOffsetBaseOnlyMem(Op, Op->Src[1])) {
      Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], OpSize::i64Bit, Op->Flags);
      Result_Low = _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1.Low, Src2);
    } else {
      auto Src2 = MakeSegmentAddress(Op, Op->Src[1]);
      Result_Low = _VLoadVectorElement(OpSize::i128Bit, OpSize::i64Bit, Src1.Low, 1, Src2);
    }
    Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);

    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = ZeroVector});
  } else {
    // VMOVLHPS xmm1, xmm2, xmm3
    auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);

    Ref Result_Low = _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1.Low, Src2.Low);
    Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);

    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = ZeroVector});
  }
}

void OpDispatchBuilder::AVX128_VMOVDDUP(OpcodeArgs) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  const auto IsSrcGPR = Op->Src[0].IsGPR();

  if (Is128Bit && !IsSrcGPR &&
      (IsZeroOffsetBaseOnlyMem(Op, Op->Src[0]) || IsSVEBroadcastOffsetFoldable(Op, Op->Src[0], OpSize::i128Bit, OpSize::i64Bit))) {
    Ref Result_Low = EmitBroadcastFromMem(Op, Op->Src[0], OpSize::i128Bit, OpSize::i64Bit);
    Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = ZeroVector});
    return;
  }

  if (IsSrcGPR) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    const bool LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    const bool LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    const bool HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    const bool HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;
    const bool IdenticalHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM);

    if (LowZero || LowAllOnes || HighZero || HighAllOnes || IdenticalHalves) {
      RefPair Result {};
      if (LowZero) {
        Result.Low = LoadZeroVector(OpSize::i128Bit);
      } else if (LowAllOnes) {
        Result.Low = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      } else {
        Result.Low = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, AVX128_LoadXMMRegister(SrcXMM, false), 0);
      }

      if (Is128Bit || HighZero) {
        Result.High = LoadZeroVector(OpSize::i128Bit);
      } else if (HighAllOnes) {
        Result.High = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      } else if (IdenticalHalves) {
        Result.High = Result.Low;
      } else {
        Result.High = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, AVX128_LoadXMMRegister(SrcXMM, true), 0);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }

  RefPair Src {};
  if (IsSrcGPR) {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  } else {
    // Accesses from memory are a little weird.
    // 128-bit operation only loads 8-bytes.
    // 256-bit operation loads a full 32-bytes.
    if (Is128Bit) {
      Src.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i64Bit, Op->Flags);
    } else {
      Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true);
    }
  }

  if (Is128Bit) {
    // Duplicate Src[63:0] in to low 128-bits
    auto Result_Low = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src.Low, 0);
    Ref ZeroVector = LoadZeroVector(OpSize::i128Bit);

    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = ZeroVector});
  } else {
    // Duplicate Src.Low[63:0] in to low 128-bits
    auto Result_Low = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src.Low, 0);
    // Duplicate Src.High[63:0] in to high 128-bits
    auto Result_High = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src.High, 0);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_High});
  }
}

void OpDispatchBuilder::AVX128_VMOVSLDUP(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    const bool LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    const bool LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    const bool HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    const bool HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;
    if (LowZero || LowAllOnes || HighZero || HighAllOnes) {
      RefPair Result {};
      if (LowZero) {
        Result.Low = LoadZeroVector(OpSize::i128Bit);
      } else if (LowAllOnes) {
        Result.Low = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      } else {
        Ref LowSrc = AVX128_LoadXMMRegister(SrcXMM, false);
        Result.Low = _VTrn(OpSize::i128Bit, OpSize::i32Bit, LowSrc, LowSrc);
      }
      if (Is128Bit || HighZero) {
        Result.High = LoadZeroVector(OpSize::i128Bit);
      } else if (HighAllOnes) {
        Result.High = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      } else {
        Ref HighSrc = AVX128_LoadXMMRegister(SrcXMM, true);
        Result.High = _VTrn(OpSize::i128Bit, OpSize::i32Bit, HighSrc, HighSrc);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }
  AVX128_VectorUnaryImpl(Op, SrcSize, OpSize::i32Bit,
                         [this](IR::OpSize ElementSize, Ref Src) { return _VTrn(OpSize::i128Bit, ElementSize, Src, Src); });
}

void OpDispatchBuilder::AVX128_VMOVSHDUP(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    const bool LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    const bool LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    const bool HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    const bool HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;
    if (LowZero || LowAllOnes || HighZero || HighAllOnes) {
      RefPair Result {};
      if (LowZero) {
        Result.Low = LoadZeroVector(OpSize::i128Bit);
      } else if (LowAllOnes) {
        Result.Low = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      } else {
        Ref LowSrc = AVX128_LoadXMMRegister(SrcXMM, false);
        Result.Low = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, LowSrc, LowSrc);
      }
      if (Is128Bit || HighZero) {
        Result.High = LoadZeroVector(OpSize::i128Bit);
      } else if (HighAllOnes) {
        Result.High = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      } else {
        Ref HighSrc = AVX128_LoadXMMRegister(SrcXMM, true);
        Result.High = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, HighSrc, HighSrc);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }
  AVX128_VectorUnaryImpl(Op, SrcSize, OpSize::i32Bit,
                         [this](IR::OpSize ElementSize, Ref Src) { return _VTrn2(OpSize::i128Bit, ElementSize, Src, Src); });
}

void OpDispatchBuilder::AVX128_VBROADCAST(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;
  RefPair Src {};

  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    if (((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0) {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    if (((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0) {
      Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = AllOnes, .High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : AllOnes});
      return;
    }
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
    if (ElementSize != OpSize::i128Bit) {
      // Only duplicate if not VBROADCASTF128.
      Src.Low = _VDupElement(OpSize::i128Bit, ElementSize, Src.Low, 0);
    }
  } else if (ElementSize == OpSize::i128Bit) {
    // 128-bit memory broadcast (VBROADCASTF128/VBROADCASTI128) loads one 128-bit vector
    // and copies it to both halves; use normal FPR load for full offset/index folding.
    Src.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i128Bit, Op->Flags);
  } else {
    Src.Low = EmitBroadcastFromMem(Op, Op->Src[0], OpSize::i128Bit, ElementSize);
  }

  if (Is128Bit) {
    Src.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Src.High = Src.Low;
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
}

void OpDispatchBuilder::AVX128_VPUNPCKL(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    const uint32_t X1 = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const uint32_t X2 = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool H1C = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + X1)) & 1ULL) != 0;
    const bool H2C = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + X2)) & 1ULL) != 0;
    const bool LowZero = (((RegCache.VectorZeroValid >> X1) & 1U) != 0) && (((RegCache.VectorZeroValid >> X2) & 1U) != 0);
    const bool LowAllOnes = (((RegCache.VectorAllOnesValid >> X1) & 1U) != 0) && (((RegCache.VectorAllOnesValid >> X2) & 1U) != 0);
    const bool HighZero =
      !Is128Bit && (((RegCache.VectorZeroValid >> (16U + X1)) & 1U) != 0) && (((RegCache.VectorZeroValid >> (16U + X2)) & 1U) != 0);
    const bool HighAllOnes = !Is128Bit && H1C && H2C && (((RegCache.VectorAllOnesValid >> (16U + X1)) & 1U) != 0) &&
                             (((RegCache.VectorAllOnesValid >> (16U + X2)) & 1U) != 0);
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + X1, AVXHigh0Index + X1, X1) &&
                            HasSameCachedYMMHalves(RegCache, this, FPR0Index + X2, AVXHigh0Index + X2, X2);
    if (LowZero || LowAllOnes || HighZero || HighAllOnes || SameHalves) {
      RefPair Result {};
      Result.Low = LowZero ?
                     LoadZeroVector(OpSize::i128Bit) :
                     (LowAllOnes ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) :
                                   _VZip(OpSize::i128Bit, ElementSize, AVX128_LoadXMMRegister(X1, false), AVX128_LoadXMMRegister(X2, false)));
      Result.High =
        Is128Bit || HighZero ?
          LoadZeroVector(OpSize::i128Bit) :
          (HighAllOnes ?
             _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) :
             (SameHalves ? Result.Low : _VZip(OpSize::i128Bit, ElementSize, AVX128_LoadXMMRegister(X1, true), AVX128_LoadXMMRegister(X2, true))));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }
  AVX128_VectorBinaryImpl(Op, SrcSize, ElementSize,
                          [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) { return _VZip(OpSize::i128Bit, _ElementSize, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_VPUNPCKH(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR()) {
    const uint32_t X1 = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const uint32_t X2 = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool H1C = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + X1)) & 1ULL) != 0;
    const bool H2C = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + X2)) & 1ULL) != 0;
    const bool LowZero = (((RegCache.VectorZeroValid >> X1) & 1U) != 0) && (((RegCache.VectorZeroValid >> X2) & 1U) != 0);
    const bool LowAllOnes = (((RegCache.VectorAllOnesValid >> X1) & 1U) != 0) && (((RegCache.VectorAllOnesValid >> X2) & 1U) != 0);
    const bool HighZero =
      !Is128Bit && (((RegCache.VectorZeroValid >> (16U + X1)) & 1U) != 0) && (((RegCache.VectorZeroValid >> (16U + X2)) & 1U) != 0);
    const bool HighAllOnes = !Is128Bit && H1C && H2C && (((RegCache.VectorAllOnesValid >> (16U + X1)) & 1U) != 0) &&
                             (((RegCache.VectorAllOnesValid >> (16U + X2)) & 1U) != 0);
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + X1, AVXHigh0Index + X1, X1) &&
                            HasSameCachedYMMHalves(RegCache, this, FPR0Index + X2, AVXHigh0Index + X2, X2);
    if (LowZero || LowAllOnes || HighZero || HighAllOnes || SameHalves) {
      RefPair Result {};
      Result.Low = LowZero ?
                     LoadZeroVector(OpSize::i128Bit) :
                     (LowAllOnes ? _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) :
                                   _VZip2(OpSize::i128Bit, ElementSize, AVX128_LoadXMMRegister(X1, false), AVX128_LoadXMMRegister(X2, false)));
      Result.High =
        Is128Bit || HighZero ?
          LoadZeroVector(OpSize::i128Bit) :
          (HighAllOnes ?
             _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF) :
             (SameHalves ? Result.Low : _VZip2(OpSize::i128Bit, ElementSize, AVX128_LoadXMMRegister(X1, true), AVX128_LoadXMMRegister(X2, true))));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }
  AVX128_VectorBinaryImpl(Op, SrcSize, ElementSize,
                          [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) { return _VZip2(OpSize::i128Bit, _ElementSize, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_MOVVectorUnaligned(OpcodeArgs) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    if (!Is128Bit) {
      // Nop
      return;
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
    return;
  }

  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);

  if (Is128Bit) {
    Src.High = LoadZeroVector(OpSize::i128Bit);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
}

void OpDispatchBuilder::AVX128_InsertCVTGPR_To_FPR(OpcodeArgs, IR::OpSize DstElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto DstSize = OpSizeFromDst(Op);

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);

  RefPair Result {};

  if (Op->Src[1].IsGPR()) {
    // If the source is a GPR then convert directly from the GPR.
    auto Src2 = LoadSourceGPR_WithOpSize(Op, Op->Src[1], GetGPROpSize(), Op->Flags);
    Result.Low = _VSToFGPRInsert(OpSize::i128Bit, DstElementSize, SrcSize, Src1.Low, Src2, false);
  } else if (SrcSize != DstElementSize) {
    // If the source is from memory but the Source size and destination size aren't the same,
    // then it is more optimal to load in to a GPR and convert between GPR->FPR.
    // ARM GPR->FPR conversion supports different size source and destinations while FPR->FPR doesn't.
    auto Src2 = LoadSourceGPR(Op, Op->Src[1], Op->Flags);
    Result.Low = _VSToFGPRInsert(DstSize, DstElementSize, SrcSize, Src1.Low, Src2, false);
  } else {
    // In the case of cvtsi2s{s,d} where the source and destination are the same size,
    // then it is more optimal to load in to the FPR register directly and convert there.
    auto Src2 = LoadSourceFPR(Op, Op->Src[1], Op->Flags);
    // Always signed
    Result.Low = _VSToFVectorInsert(DstSize, DstElementSize, DstElementSize, Src1.Low, Src2, false, false);
  }

  const auto Is128Bit = DstSize == OpSize::i128Bit;
  LOGMAN_THROW_A_FMT(Is128Bit, "Programming Error: This should never occur!");
  Result.High = LoadZeroVector(OpSize::i128Bit);

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_CVTFPR_To_GPR(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode) {
  // If loading a vector, use the full size, so we don't
  // unnecessarily zero extend the vector. Otherwise, if
  // memory, then we want to load the element size exactly.
  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  } else {
    Src.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcElementSize, Op->Flags);
  }

  Ref Result = CVTFPR_To_GPRImpl(Op, Src.Low, SrcElementSize, HostRoundingMode);
  StoreResultGPR(Op, Result);
}

void OpDispatchBuilder::AVX128_VANDN(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;

  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<HalfKnown, HalfKnown> {
    if (!Operand.IsGPR()) {
      return {};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    return {Low, High};
  };

  enum class AndnFold : uint8_t {
    None,
    Zero,
    AllOnes,
    CopySrc2,
    NotSrc1,
  };
  auto Classify = [](HalfKnown K1, HalfKnown K2) -> AndnFold {
    if (K1.AllOnes || K2.Zero) {
      return AndnFold::Zero;
    }
    if (K1.Zero && K2.AllOnes) {
      return AndnFold::AllOnes;
    }
    if (K1.Zero) {
      return AndnFold::CopySrc2;
    }
    if (K2.AllOnes) {
      return AndnFold::NotSrc1;
    }
    return AndnFold::None;
  };

  const auto [S1Low, S1High] = QueryKnown(Op->Src[0]);
  const auto [S2Low, S2High] = QueryKnown(Op->Src[1]);
  const AndnFold LowFold = Classify(S1Low, S2Low);
  const AndnFold HighFold = Is128Bit ? AndnFold::Zero : Classify(S1High, S2High);

  const bool DestIsSrc1 = Op->Dest.IsGPR() && Op->Src[1].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;
  const bool KeepLow = LowFold == AndnFold::CopySrc2 && DestIsSrc1;
  const bool KeepHigh = !Is128Bit && HighFold == AndnFold::CopySrc2 && DestIsSrc1;

  auto NeedsS1 = [](AndnFold F) {
    return F == AndnFold::None || F == AndnFold::NotSrc1;
  };
  auto NeedsS2 = [](AndnFold F) {
    return F == AndnFold::None || F == AndnFold::CopySrc2;
  };

  const bool NeedS1Low = !Op->Src[0].IsGPR() || (!KeepLow && NeedsS1(LowFold));
  const bool NeedS1High = !Is128Bit && (!Op->Src[0].IsGPR() || (!KeepHigh && NeedsS1(HighFold)));
  const bool NeedS2Low = !Op->Src[1].IsGPR() || (!KeepLow && NeedsS2(LowFold));
  const bool NeedS2High = !Is128Bit && (!Op->Src[1].IsGPR() || (!KeepHigh && NeedsS2(HighFold)));

  auto LoadOptional = [this, Op, Is128Bit](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!Operand.IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, !Is128Bit);
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {
      .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
      .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
    };
  };

  auto Src1 = LoadOptional(Op->Src[0], NeedS1Low, NeedS1High);
  auto Src2 = LoadOptional(Op->Src[1], NeedS2Low, NeedS2High);

  if (KeepLow && KeepHigh) {
    return;
  }

  Ref CachedAllOnes {};
  auto GetAllOnes = [this, &CachedAllOnes]() {
    if (!CachedAllOnes) {
      CachedAllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return CachedAllOnes;
  };

  auto EmitHalf = [&](AndnFold Fold, Ref S1, Ref S2) -> Ref {
    switch (Fold) {
    case AndnFold::Zero: return LoadZeroVector(OpSize::i128Bit);
    case AndnFold::AllOnes: return GetAllOnes();
    case AndnFold::CopySrc2: return S2;
    case AndnFold::NotSrc1: return _VNot(OpSize::i128Bit, S1);
    case AndnFold::None: return _VAndn(OpSize::i128Bit, S2, S1);
    }
    return nullptr;
  };

  RefPair Result {};
  if (!KeepLow) {
    Result.Low = EmitHalf(LowFold, Src1.Low, Src2.Low);
  }
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else if (!KeepHigh) {
    Result.High = EmitHalf(HighFold, Src1.High, Src2.High);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPACKSS(OpcodeArgs, IR::OpSize ElementSize) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromSrc(Op), ElementSize, [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) -> Ref {
    if (IsVectorKnownZero(Src1) && IsVectorKnownZero(Src2)) {
      return LoadZeroVector(OpSize::i128Bit);
    }
    if (GetCanonicalMaskWidth(Src1) >= _ElementSize && GetCanonicalMaskWidth(Src2) >= _ElementSize) {
      // Signed narrowing preserves 0 and -1. Take the low half of each lane in one instruction.
      return _VUnZip(OpSize::i128Bit, _ElementSize >> 1, Src1, Src2);
    }
    if (IsVectorKnownZero(Src2)) {
      // SQXTN clears the upper 64 bits.
      return _VSQXTN(OpSize::i128Bit, _ElementSize, Src1);
    }
    return _VSQXTNPair(OpSize::i128Bit, _ElementSize, Src1, Src2);
  });
}

void OpDispatchBuilder::AVX128_VPACKUS(OpcodeArgs, IR::OpSize ElementSize) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromSrc(Op), ElementSize, [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) -> Ref {
    if (GetCanonicalMaskWidth(Src2) >= _ElementSize) {
      // Signed 0 and -1 both saturate to unsigned zero. SQXTUN clears the upper 64 bits.
      return GetCanonicalMaskWidth(Src1) >= _ElementSize ? LoadZeroVector(OpSize::i128Bit) : _VSQXTUN(OpSize::i128Bit, _ElementSize, Src1);
    }
    return _VSQXTUNPair(OpSize::i128Bit, _ElementSize, Src1, Src2);
  });
}

Ref OpDispatchBuilder::AVX128_PSIGNImpl(IR::OpSize ElementSize, Ref Src1, Ref Src2) {
  if (IsVectorKnownZero(Src1) || IsVectorKnownZero(Src2)) {
    return LoadZeroVector(OpSize::i128Bit);
  }
  if (IsVectorKnownAllOnes(Src2)) {
    return _VNeg(OpSize::i128Bit, ElementSize, Src1);
  }
  if (Src1 == Src2) {
    // PSIGN(x, x) negates strictly negative lanes and preserves zero/positive lanes,
    // which is bit-identical to two's-complement ABS (including INT_MIN -> INT_MIN).
    return _VAbs(OpSize::i128Bit, ElementSize, Src1);
  }

  Ref Control = _VSQSHL(OpSize::i128Bit, ElementSize, Src2, IR::OpSizeAsBits(ElementSize) - 1);
  Control = _VSRSHR(OpSize::i128Bit, ElementSize, Control, IR::OpSizeAsBits(ElementSize) - 1);
  return _VMul(OpSize::i128Bit, ElementSize, Src1, Control);
}

void OpDispatchBuilder::AVX128_VPSIGN(OpcodeArgs, IR::OpSize ElementSize) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromSrc(Op), ElementSize,
                          [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) { return AVX128_PSIGNImpl(_ElementSize, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_UCOMISx(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = Op->Src[0].IsGPR() ? OpSize::i128Bit : ElementSize;

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, false);

  RefPair Src2 {};

  // Careful here, if the source is from a GPR then we want to load the full 128-bit lower half.
  // If it is memory then we only want to load the element size.
  if (Op->Src[0].IsGPR()) {
    Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  } else {
    Src2.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  }

  Comiss(ElementSize, Src1.Low, Src2.Low);
}

void OpDispatchBuilder::AVX128_VectorScalarInsertALU(OpcodeArgs, FEXCore::IR::IROps IROp, IR::OpSize ElementSize) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = OpSizeFromSrc(Op);

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  RefPair Src2 {};
  if (Op->Src[1].IsGPR()) {
    Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);
  } else {
    Src2.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[1], SrcSize, Op->Flags);
  }

  // If OpSize == ElementSize then it only does the lower scalar op
  DeriveOp(Result_Low, IROp, _VFAddScalarInsert(OpSize::i128Bit, ElementSize, Src1.Low, Src2.Low, false));
  auto High = LoadZeroVector(OpSize::i128Bit);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = High});
}

void OpDispatchBuilder::AVX128_VFCMP(OpcodeArgs, IR::OpSize ElementSize) {
  const uint8_t CompType = Op->Src[2].Literal() & 0b11111u;
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  const auto CmpKind = static_cast<VectorCompareType>(CompType);

  if (CmpKind == VectorCompareType::FALSE_OQ || CmpKind == VectorCompareType::FALSE_OS) {
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  if (CmpKind == VectorCompareType::TRUE_UQ || CmpKind == VectorCompareType::TRUE_US) {
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = AllOnes, .High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : AllOnes});
    return;
  }

  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    switch (CmpKind) {
    case VectorCompareType::LT_OS:
    case VectorCompareType::LT_OQ:
    case VectorCompareType::GT_OS:
    case VectorCompareType::GT_OQ:
    case VectorCompareType::NEQ_OQ:
    case VectorCompareType::NEQ_OS: {
      // Strictly ordered inequality with self is always false (even for NaN).
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    case VectorCompareType::NLT_US:
    case VectorCompareType::NLT_UQ:
    case VectorCompareType::NGT_US:
    case VectorCompareType::NGT_UQ:
    case VectorCompareType::EQ_UQ:
    case VectorCompareType::EQ_US: {
      // Complement of strict ordered inequality with self is always true (even for NaN).
      Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = AllOnes, .High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : AllOnes});
      return;
    }
    case VectorCompareType::EQ_OQ:
    case VectorCompareType::EQ_OS:
    case VectorCompareType::LE_OS:
    case VectorCompareType::LE_OQ:
    case VectorCompareType::GE_OS:
    case VectorCompareType::GE_OQ:
    case VectorCompareType::ORD_Q:
    case VectorCompareType::ORD_S: {
      // Ordered self-comparison holds iff the lane is not NaN, which is a single fcmeq(x, x).
      const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM);
      auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit && !SameHalves);
      RefPair Result {};
      Result.Low = _VFCMPEQ(OpSize::i128Bit, ElementSize, Src.Low, Src.Low);
      Result.High =
        Is128Bit ? LoadZeroVector(OpSize::i128Bit) : (SameHalves ? Result.Low : _VFCMPEQ(OpSize::i128Bit, ElementSize, Src.High, Src.High));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
    case VectorCompareType::UNORD_Q:
    case VectorCompareType::UNORD_S:
    case VectorCompareType::NEQ_UQ:
    case VectorCompareType::NEQ_US:
    case VectorCompareType::NLE_US:
    case VectorCompareType::NLE_UQ:
    case VectorCompareType::NGE_US:
    case VectorCompareType::NGE_UQ: {
      // Unordered self-comparison holds iff the lane is NaN: ~fcmeq(x, x).
      const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM);
      auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit && !SameHalves);
      RefPair Result {};
      Result.Low = _VNot(OpSize::i128Bit, _VFCMPEQ(OpSize::i128Bit, ElementSize, Src.Low, Src.Low));
      Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) :
                               (SameHalves ? Result.Low : _VNot(OpSize::i128Bit, _VFCMPEQ(OpSize::i128Bit, ElementSize, Src.High, Src.High)));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
    default: break;
    }
  }

  AVX128_VectorBinaryImpl(Op, SrcSize, ElementSize, [this, CompType](IR::OpSize _ElementSize, Ref Src1, Ref Src2) {
    return VFCMPOpImpl(OpSize::i128Bit, _ElementSize, Src1, Src2, CompType);
  });
}

void OpDispatchBuilder::AVX128_InsertScalarFCMP(OpcodeArgs, IR::OpSize ElementSize) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = OpSizeFromSrc(Op);

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  RefPair Src2 {};

  if (Op->Src[1].IsGPR()) {
    Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);
  } else {
    Src2.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[1], SrcSize, Op->Flags);
  }

  const uint8_t CompType = Op->Src[2].Literal();

  RefPair Result {};
  Result.Low = InsertScalarFCMPOpImpl(OpSize::i128Bit, OpSize::i128Bit, ElementSize, Src1.Low, Src2.Low, CompType & 0b11111, false);
  Result.High = LoadZeroVector(OpSize::i128Bit);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_MOVBetweenGPR_FPR(OpcodeArgs) {
  if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= FEXCore::X86State::REG_XMM_0) {
    ///< XMM <- Reg/Mem

    RefPair Result {};
    if (Op->Src[0].IsGPR()) {
      // Loading from GPR and moving to Vector.
      Ref Src = LoadSourceFPR_WithOpSize(Op, Op->Src[0], GetGPROpSize(), Op->Flags);
      // zext to 128bit
      Result.Low = _VCastFromGPR(OpSize::i128Bit, OpSizeFromSrc(Op), Src);
    } else {
      // Loading from Memory as a scalar. Zero extend
      Result.Low = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    }

    Result.High = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
  } else {
    ///< Reg/Mem <- XMM
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);

    if (Op->Dest.IsGPR()) {
      auto ElementSize = OpSizeFromDst(Op);
      // Extract element from GPR. Zero extending in the process.
      Src.Low = _VExtractToGPR(OpSizeFromSrc(Op), ElementSize, Src.Low, 0);
      StoreResultGPR(Op, Op->Dest, Src.Low);
    } else {
      // Storing first element to memory with full offset/index folding and Vector TSO handling.
      StoreResultFPR_WithOpSize(Op, Op->Dest, Src.Low, OpSizeFromDst(Op), OpSize::i8Bit);
    }
  }
}

void OpDispatchBuilder::AVX128_PExtr(OpcodeArgs, IR::OpSize ElementSize) {
  const auto DstSize = OpSizeFromDst(Op);

  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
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
    Ref Result = _VExtractToGPR(OpSize::i128Bit, OverridenElementSize, Src.Low, Index);
    StoreResultGPR_WithOpSize(Op, Op->Dest, Result, GPRSize);
    return;
  }

  // If we are storing to memory then we store the size of the element extracted
  if (Index == 0) {
    StoreResultFPR_WithOpSize(Op, Op->Dest, Src.Low, OverridenElementSize, OpSize::i8Bit);
    return;
  }

  Ref Dest = MakeSegmentAddress(Op, Op->Dest);
  _VStoreVectorElement(OpSize::i128Bit, OverridenElementSize, Src.Low, Index, Dest);
}

void OpDispatchBuilder::AVX128_ExtendVectorElements(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed) {
  const auto DstSize = OpSizeFromDst(Op);

  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    if (((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0) {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    if (Signed && ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0) {
      Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      AVX128_StoreResult_WithOpSize(
        Op, Op->Dest, RefPair {.Low = AllOnes, .High = DstSize == OpSize::i128Bit ? LoadZeroVector(OpSize::i128Bit) : AllOnes});
      return;
    }
  }

  if (!Op->Src[0].IsGPR() && DstSize == OpSize::i128Bit) {
    if (Ref Fused = TryEmitExtendVectorMemLoad(Op, Op->Src[0], DstSize, ElementSize, DstElementSize, Signed)) {
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Fused, .High = LoadZeroVector(OpSize::i128Bit)});
      return;
    }
  }

  const auto GetSrc = [&] {
    if (Op->Src[0].IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false).Low;
    } else {
      // For memory operands the 256-bit variant loads twice the size specified in the table.
      const auto Is256Bit = DstSize == OpSize::i256Bit;
      const auto SrcSize = OpSizeFromSrc(Op);
      const auto LoadSize = Is256Bit ? IR::SizeToOpSize(IR::OpSizeToSize(SrcSize) * 2) : SrcSize;

      return LoadSourceFPR_WithOpSize(Op, Op->Src[0], LoadSize, Op->Flags);
    }
  };

  auto Transform = [=, this](Ref Src) {
    for (auto CurrentElementSize = ElementSize; CurrentElementSize != DstElementSize; CurrentElementSize = CurrentElementSize << 1) {
      if (Signed) {
        Src = _VSXTL(OpSize::i128Bit, CurrentElementSize, Src);
      } else {
        Src = _VUXTL(OpSize::i128Bit, CurrentElementSize, Src);
      }
    }
    return Src;
  };

  Ref Src = GetSrc();
  RefPair Result {};

  if (DstSize == OpSize::i128Bit) {
    // 128-bit operation is easy, it stays within the single register.
    Result.Low = Transform(Src);
    // Regular zero-extending semantics.
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else if (!CTX->HostFeatures.SupportsSVE128()) {
    // Widen in a single 128-bit register until the penultimate element size, where all
    // 256-bit destination elements fill 128 bits, then split once via AdvSIMD SXTL/SXTL2
    // or UXTL/UXTL2. Guarded on !SupportsSVE128 because SVE128 lowers V{S,U}XTL2 to
    // {S,U}UNPKHI, which unpacks the upper half of the full SVE vector register rather than [127:64].
    const auto SplitElementSize = IR::SizeToOpSize(IR::OpSizeToSize(DstElementSize) >> 1);
    for (auto CurrentElementSize = ElementSize; CurrentElementSize != SplitElementSize; CurrentElementSize = CurrentElementSize << 1) {
      Src = Signed ? _VSXTL(OpSize::i128Bit, CurrentElementSize, Src) : _VUXTL(OpSize::i128Bit, CurrentElementSize, Src);
    }
    // The upper half comes first, so that the lower half is the last reader of the source and can
    // replace it in place. "vpmovzxbw ymm0, xmm0" is the usual form.
    if (Signed) {
      Result.High = _VSXTL2(OpSize::i128Bit, SplitElementSize, Src);
      Result.Low = _VSXTL(OpSize::i128Bit, SplitElementSize, Src);
    } else {
      Result.High = _VUXTL2(OpSize::i128Bit, SplitElementSize, Src);
      Result.Low = _VUXTL(OpSize::i128Bit, SplitElementSize, Src);
    }
  } else {
    // 256-bit operation on SVE128: split the incoming source between lower and upper registers.
    size_t TotalElementCount = IR::NumElements(OpSize::i256Bit, DstElementSize);
    size_t TotalElementsToSplitSize = (TotalElementCount / 2) * IR::OpSizeToSize(ElementSize);

    Ref SrcHigh = _VDupElement(OpSize::i128Bit, IR::SizeToOpSize(TotalElementsToSplitSize), Src, 1);
    Result.Low = Transform(Src);
    Result.High = Transform(SrcHigh);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_MOVMSK(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  const uint64_t LowAllMask = ElementSize == OpSize::i64Bit ? 0x3ULL : 0xFULL;
  const uint32_t HighShift = ElementSize == OpSize::i64Bit ? 2U : 4U;

  bool LowZero = false;
  bool LowAllOnes = false;
  bool HighZero = false;
  bool HighAllOnes = false;
  bool HighCached = false;
  int32_t SrcXMM = -1;
  if (Op->Src[0].IsGPR()) {
    SrcXMM = static_cast<int32_t>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0);
    LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;

    if (Is128Bit) {
      if (LowZero || LowAllOnes) {
        StoreResultGPR_WithOpSize(Op, Op->Dest, Constant(LowAllOnes ? LowAllMask : 0ULL), GetGPROpSize());
        return;
      }
    } else if ((LowZero || LowAllOnes) && (HighZero || HighAllOnes)) {
      const uint64_t Val = (LowAllOnes ? LowAllMask : 0ULL) | (HighAllOnes ? (LowAllMask << HighShift) : 0ULL);
      StoreResultGPR_WithOpSize(Op, Op->Dest, Constant(Val), GetGPROpSize());
      return;
    }
  }

  const bool NeedLow = !LowZero && !LowAllOnes;
  const bool NeedHigh = !Is128Bit && !HighZero && !HighAllOnes;
  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    if (NeedLow) {
      Src.Low = AVX128_LoadXMMRegister(static_cast<uint32_t>(SrcXMM), false);
    }
    if (NeedHigh) {
      Src.High = AVX128_LoadXMMRegister(static_cast<uint32_t>(SrcXMM), true);
    }
  } else {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, NeedHigh);
  }

  auto QueryCanonWidth = [this, SrcXMM, HighCached](Ref Node, bool High) -> IR::OpSize {
    IR::OpSize Width = GetCanonicalMaskWidth(Node);
    if (SrcXMM >= 0) {
      if (!High && ((RegCache.CanonMaskValid >> SrcXMM) & 1U) != 0) {
        Width = std::max(Width, RegCache.CanonMaskWidth[SrcXMM]);
      } else if (High && HighCached && ((RegCache.CanonMaskValid >> (16U + SrcXMM)) & 1U) != 0) {
        Width = std::max(Width, RegCache.CanonMaskWidth[16U + SrcXMM]);
      }
    }
    return Width;
  };

  auto Mask8Byte = [this](Ref SrcHalf, bool Canonical) -> Ref {
    // UnZip2 the 64-bit elements as 32-bit to bring both sign bits into bits 31 and 63.
    SrcHalf = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, SrcHalf, SrcHalf);
    Ref GPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, SrcHalf, 0);
    if (Canonical) {
      // Canonical masks replicate the sign bit across every bit of each 32-bit half,
      // so bits 31 and 32 already hold sign0 and sign1 contiguously.
      return _Bfe(OpSize::i64Bit, 2, 31, GPR);
    }
    // BFI the sign bit in 31 into 62 so bits [63:62] hold {sign1, sign0}.
    GPR = _Bfi(OpSize::i64Bit, 32, 31, GPR, GPR);
    return _Lshr(OpSize::i64Bit, GPR, Constant(62));
  };

  auto Mask4Byte = [this](Ref SrcHalf, bool Canonical) -> Ref {
    // Canonicalize each 32-bit lane to all-0/all-1 (skipped when already canonical),
    // then narrow with shrn.2s #31 so bits 0, 1, 32, 33 hold the 4 sign bits and fold in GPR.
    Ref Mask = Canonical ? SrcHalf : _VCMPLTZ(OpSize::i128Bit, OpSize::i32Bit, SrcHalf);
    Ref Narrow = _VUShrNI(OpSize::i128Bit, OpSize::i64Bit, Mask, 31);
    Ref GPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Narrow, 0);
    GPR = _Bfi(OpSize::i64Bit, 2, 30, GPR, GPR);
    return _Bfe(OpSize::i64Bit, 4, 30, GPR);
  };

  const IR::OpSize LowCanon = NeedLow ? QueryCanonWidth(Src.Low, false) : OpSize::iUnsized;
  const IR::OpSize HighCanon = NeedHigh ? QueryCanonWidth(Src.High, true) : OpSize::iUnsized;

  Ref GPR {};
  if (!NeedHigh) {
    GPR = ElementSize == OpSize::i64Bit ? Mask8Byte(Src.Low, LowCanon >= OpSize::i32Bit) : Mask4Byte(Src.Low, LowCanon >= OpSize::i32Bit);
    if (HighAllOnes) {
      GPR = _Or(OpSize::i64Bit, GPR, Constant(LowAllMask << HighShift));
    }
  } else if (!NeedLow) {
    GPR = ElementSize == OpSize::i64Bit ? Mask8Byte(Src.High, HighCanon >= OpSize::i32Bit) : Mask4Byte(Src.High, HighCanon >= OpSize::i32Bit);
    GPR = _Lshl(OpSize::i64Bit, GPR, Constant(HighShift));
    if (LowAllOnes) {
      GPR = _Or(OpSize::i64Bit, GPR, Constant(LowAllMask));
    }
  } else if (ElementSize == OpSize::i32Bit) {
    if (LowCanon >= OpSize::i16Bit && HighCanon >= OpSize::i16Bit) {
      // Canonical 256-bit mask: uzp2.8h collects 8 canonical 16-bit halves, shrn.4h #15
      // packs each adjacent pair {s_{2k+1}, s_{2k}} into bits [1:0] of each 16-bit lane,
      // saving one shift-or fold step on the critical path.
      Ref Fused = _VUnZip2(OpSize::i128Bit, OpSize::i16Bit, Src.Low, Src.High);
      Ref Narrow = _VUShrNI(OpSize::i128Bit, OpSize::i32Bit, Fused, 15);
      GPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Narrow, 0);
      GPR = _And(OpSize::i64Bit, GPR, Constant(0x0003'0003'0003'0003ULL));
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 14);
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 28);
      GPR = _And(OpSize::i64Bit, GPR, Constant(0xFFULL));
    } else {
      // UnZip2 all 8 upper 16-bit halves, then their 8 top bytes into the lower
      // 64 bits so the 8 sign bits sit at positions 7, 15, ..., 63.
      Ref Fused = _VUnZip2(OpSize::i128Bit, OpSize::i16Bit, Src.Low, Src.High);
      Fused = _VUnZip2(OpSize::i128Bit, OpSize::i8Bit, Fused, Fused);
      GPR = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Fused, 0);
      GPR = _And(OpSize::i64Bit, GPR, Constant(0x8080'8080'8080'8080ULL));
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 7);
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 14);
      GPR = _Orlshr(OpSize::i64Bit, GPR, GPR, 28);
      GPR = _Bfe(OpSize::i64Bit, 8, 7, GPR);
    }
  } else {
    const bool BothCanon = LowCanon >= OpSize::i32Bit && HighCanon >= OpSize::i32Bit;
    GPR = Mask4Byte(_VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src.Low, Src.High), BothCanon);
  }
  StoreResultGPR_WithOpSize(Op, Op->Dest, GPR, GetGPROpSize());
}

void OpDispatchBuilder::AVX128_MOVMSKB(OpcodeArgs) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  bool LowZero = false;
  bool LowAllOnes = false;
  bool HighZero = false;
  bool HighAllOnes = false;
  bool HighCached = false;
  int32_t SrcXMM = -1;
  if (Op->Src[0].IsGPR()) {
    SrcXMM = static_cast<int32_t>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0);
    LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;

    if (Is128Bit) {
      if (LowZero || LowAllOnes) {
        StoreResultGPR(Op, Constant(LowAllOnes ? 0xFFFFULL : 0ULL));
        return;
      }
    } else if ((LowZero || LowAllOnes) && (HighZero || HighAllOnes)) {
      const uint64_t Val = (LowAllOnes ? 0xFFFFULL : 0ULL) | (HighAllOnes ? 0xFFFF'0000ULL : 0ULL);
      StoreResultGPR(Op, Constant(Val));
      return;
    }
  }

  const bool NeedLow = !LowZero && !LowAllOnes;
  const bool NeedHigh = !Is128Bit && !HighZero && !HighAllOnes;
  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    if (NeedLow) {
      Src.Low = AVX128_LoadXMMRegister(static_cast<uint32_t>(SrcXMM), false);
    }
    if (NeedHigh) {
      Src.High = AVX128_LoadXMMRegister(static_cast<uint32_t>(SrcXMM), true);
    }
  } else {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, NeedHigh);
  }
  Ref VMask = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_MOVMASKB);

  auto LowToByteMask = [this, SrcXMM](Ref Low) {
    if (SrcXMM >= 0 && ((RegCache.CanonMaskValid >> SrcXMM) & 1U) != 0 && RegCache.CanonMaskWidth[SrcXMM] >= OpSize::i8Bit) {
      return Low;
    }
    return SignToByteMask(OpSize::i128Bit, Low);
  };

  auto HighToByteMask = [this, SrcXMM, HighCached](Ref High) {
    if (SrcXMM >= 0 && HighCached && ((RegCache.CanonMaskValid >> (16U + SrcXMM)) & 1U) != 0 &&
        RegCache.CanonMaskWidth[16U + SrcXMM] >= OpSize::i8Bit) {
      return High;
    }
    return SignToByteMask(OpSize::i128Bit, High);
  };

  // Feed constant halves directly into the reduction. The weights in VMask sum to
  // 0xff per eight bytes, so an all-ones half needs no AND. Keeping the low half
  // in the first ADDP puts the high result in bits 31:16 without scalar fixups.
  Ref Low = LowZero ? LoadZeroVector(OpSize::i128Bit) : LowAllOnes ? VMask : _VAnd(OpSize::i128Bit, LowToByteMask(Src.Low), VMask);
  Ref High = NeedHigh ? _VAnd(OpSize::i128Bit, HighToByteMask(Src.High), VMask) : HighAllOnes ? VMask : Low;
  auto VAdd1 = _VAddP(OpSize::i128Bit, OpSize::i8Bit, Low, High);
  auto VAdd2 = _VAddP(OpSize::i128Bit, OpSize::i8Bit, VAdd1, VAdd1);
  auto VAdd3 = _VAddP(OpSize::i64Bit, OpSize::i8Bit, VAdd2, VAdd2);
  auto Result = _VExtractToGPR(OpSize::i128Bit, Is128Bit || HighZero ? OpSize::i16Bit : OpSize::i32Bit, VAdd3, 0);
  StoreResultGPR(Op, Result);
}

void OpDispatchBuilder::AVX128_PINSRImpl(OpcodeArgs, IR::OpSize ElementSize, const X86Tables::DecodedOperand& Src1Op,
                                         const X86Tables::DecodedOperand& Src2Op, const X86Tables::DecodedOperand& Imm) {
  const auto NumElements = IR::NumElements(OpSize::i128Bit, ElementSize);
  const uint64_t Index = Imm.Literal() & (NumElements - 1);
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Src1Op, Op->Flags, false);

  RefPair Result {};

  if (Src2Op.IsGPR()) {
    // If the source is a GPR then convert directly from the GPR.
    auto Src2 = LoadSourceGPR_WithOpSize(Op, Src2Op, GetGPROpSize(), Op->Flags);
    Result.Low = _VInsGPR(OpSize::i128Bit, ElementSize, Index, Src1.Low, Src2);
  } else if (ElementSize == OpSize::i64Bit && Op->Dest.Data.GPR.GPR != Src1Op.Data.GPR.GPR) {
    // 3-op 64-bit lane insert from memory: load m64 directly with offset/index folding.
    Ref Loaded = LoadSourceFPR_WithOpSize(Op, Src2Op, OpSize::i64Bit, Op->Flags);
    if (Index == 1) {
      Result.Low = _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1.Low, Loaded);
    } else {
      Result.Low = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, Loaded, Src1.Low);
    }
  } else if (!IsZeroOffsetBaseOnlyMem(Op, Src2Op)) {
    // Displaced/indexed memory operand: fold addressing into scalar FPR load + lane insert.
    Ref Loaded = LoadSourceFPR_WithOpSize(Op, Src2Op, ElementSize, Op->Flags);
    if (ElementSize == OpSize::i64Bit && Index == 1) {
      Result.Low = _VZip(OpSize::i128Bit, OpSize::i64Bit, Src1.Low, Loaded);
    } else {
      Result.Low = _VInsElement(OpSize::i128Bit, ElementSize, Index, 0, Src1.Low, Loaded);
    }
  } else {
    // If loading from memory then we only load the element size
    auto Src2 = MakeSegmentAddress(Op, Src2Op);
    Result.Low = _VLoadVectorElement(OpSize::i128Bit, ElementSize, Src1.Low, Index, Src2);
  }

  Result.High = LoadZeroVector(OpSize::i128Bit);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPINSRB(OpcodeArgs) {
  AVX128_PINSRImpl(Op, OpSize::i8Bit, Op->Src[0], Op->Src[1], Op->Src[2]);
}

void OpDispatchBuilder::AVX128_VPINSRW(OpcodeArgs) {
  AVX128_PINSRImpl(Op, OpSize::i16Bit, Op->Src[0], Op->Src[1], Op->Src[2]);
}

void OpDispatchBuilder::AVX128_VPINSRDQ(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  AVX128_PINSRImpl(Op, SrcSize, Op->Src[0], Op->Src[1], Op->Src[2]);
}

void OpDispatchBuilder::AVX128_VariableShiftImpl(OpcodeArgs, IROps IROp) {
  const auto DstSize = OpSizeFromDst(Op);
  // VEX.W selects the element size, also in 32-bit mode where the decoded source size ignores it.
  const auto ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  auto TryFoldHalf = [this, IROp, ElementSize](Ref Data, Ref Count) -> Ref {
    if (IsVectorKnownZero(Data)) {
      return LoadZeroVector(OpSize::i128Bit);
    }
    if (IsVectorKnownZero(Count)) {
      return Data;
    }
    if (IsVectorKnownAllOnes(Count)) {
      if (IROp == OP_VSSHR) {
        return _VSShrI(OpSize::i128Bit, ElementSize, Data, IR::OpSizeAsBits(ElementSize) - 1);
      }
      return LoadZeroVector(OpSize::i128Bit);
    }
    return nullptr;
  };

  if (DstSize == OpSize::i128Bit) {
    AVX128_VectorBinaryImpl(Op, DstSize, ElementSize, [this, IROp, &TryFoldHalf](IR::OpSize ElemSize, Ref Src1, Ref Src2) -> Ref {
      if (Ref Folded = TryFoldHalf(Src1, Src2)) {
        return Folded;
      }
      DeriveOp(Shift, IROp, _VUShr(OpSize::i128Bit, ElemSize, Src1, Src2, true));
      return Shift;
    });
    return;
  }

  auto HasSameHalves = [this](const X86Tables::DecodedOperand& Operand) -> bool {
    if (!Operand.IsGPR()) {
      return false;
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
  };

  const bool Src1Same = HasSameHalves(Op->Src[0]);
  const bool Src2Same = HasSameHalves(Op->Src[1]);

  if (Src1Same && Src2Same) {
    Ref Src1Low = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, false);
    Ref Src2Low = AVX128_LoadXMMRegister(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0, false);
    Ref Low = TryFoldHalf(Src1Low, Src2Low);
    if (!Low) {
      DeriveOp(LowShift, IROp, _VUShr(OpSize::i128Bit, ElementSize, Src1Low, Src2Low, true));
      Low = LowShift;
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = Low});
    return;
  }

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Src1Same);
  if (Src1Same) {
    Src1.High = Src1.Low;
  }
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Src2Same);
  if (Src2Same) {
    Src2.High = Src2.Low;
  }

  Ref Low = TryFoldHalf(Src1.Low, Src2.Low);
  Ref High = TryFoldHalf(Src1.High, Src2.High);
  if (Low && High) {
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = High});
    return;
  }

  if (Src2Same && !Low && !High && !CTX->HostFeatures.SupportsSVE128()) {
    // Hoist shift-count clamping (and sign negation for right shifts) once across both halves
    // when shift counts are repeated (e.g. vpbroadcastd/vpbroadcastq into vps{ll,rl,ra}v{d,q}).
    Ref ShiftVec {};
    if (ElementSize == OpSize::i32Bit) {
      const uint64_t MaxShift = IROp == OP_VSSHR ? IR::OpSizeAsBits(ElementSize) - 1 : IR::OpSizeAsBits(ElementSize);
      Ref MaxVec = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, static_cast<uint8_t>(MaxShift));
      ShiftVec = _VUMin(OpSize::i128Bit, OpSize::i32Bit, Src2.Low, MaxVec);
    } else {
      ShiftVec = _VUShrI(OpSize::i128Bit, OpSize::i64Bit, _VUQSHL(OpSize::i128Bit, OpSize::i64Bit, Src2.Low, 57), 57);
    }
    if (IROp != OP_VUSHL) {
      ShiftVec = _VNeg(OpSize::i128Bit, ElementSize, ShiftVec);
    }
    if (IROp == OP_VSSHR) {
      Low = _VSShl(OpSize::i128Bit, ElementSize, Src1.Low, ShiftVec);
      High = _VSShl(OpSize::i128Bit, ElementSize, Src1.High, ShiftVec);
    } else {
      Low = _VUShl(OpSize::i128Bit, ElementSize, Src1.Low, ShiftVec, false);
      High = _VUShl(OpSize::i128Bit, ElementSize, Src1.High, ShiftVec, false);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = High});
    return;
  }

  if (ElementSize == OpSize::i32Bit) {
    // Hoist the 32-bit saturation limit vector once across both 128-bit halves instead of
    // materializing it separately inside each lane's range-checked shift.
    const uint64_t MaxShift = IROp == OP_VSSHR ? IR::OpSizeAsBits(ElementSize) - 1 : IR::OpSizeAsBits(ElementSize);
    Ref MaxVec = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, static_cast<uint8_t>(MaxShift));
    Ref ClampedShared {};
    if (Src2Same && !Low && !High) {
      ClampedShared = _VUMin(OpSize::i128Bit, OpSize::i32Bit, Src2.Low, MaxVec);
    }
    if (!Low) {
      Ref ClampedLow = ClampedShared ? ClampedShared : _VUMin(OpSize::i128Bit, OpSize::i32Bit, Src2.Low, MaxVec);
      DeriveOp(LowShift, IROp, _VUShr(OpSize::i128Bit, ElementSize, Src1.Low, ClampedLow, false));
      Low = LowShift;
    }
    if (!High) {
      Ref ClampedHigh = ClampedShared ? ClampedShared : _VUMin(OpSize::i128Bit, OpSize::i32Bit, Src2.High, MaxVec);
      DeriveOp(HighShift, IROp, _VUShr(OpSize::i128Bit, ElementSize, Src1.High, ClampedHigh, false));
      High = HighShift;
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = High});
    return;
  }

  // For 64-bit elements, let each half use the 2-instruction uqshl #57 + ushr #57 clamp directly
  // instead of a GPR->SIMD broadcast + cmhi + bsl sequence.
  if (!Low) {
    DeriveOp(LowShift, IROp, _VUShr(OpSize::i128Bit, ElementSize, Src1.Low, Src2.Low, true));
    Low = LowShift;
  }
  if (!High) {
    DeriveOp(HighShift, IROp, _VUShr(OpSize::i128Bit, ElementSize, Src1.High, Src2.High, true));
    High = HighShift;
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = High});
}

void OpDispatchBuilder::AVX128_ShiftDoubleImm(OpcodeArgs, ShiftDirection Dir) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;
  const bool Right = Dir == ShiftDirection::RIGHT;

  const uint64_t Shift = Op->Src[1].Literal();
  if (Shift == 0) [[unlikely]] {
    if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
      if (!Is128Bit) {
        return;
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
      return;
    }
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    if (Is128Bit) {
      Src.High = LoadZeroVector(OpSize::i128Bit);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
    return;
  }

  if (Shift >= Core::CPUState::XMM_SSE_REG_SIZE) {
    if (!Op->Src[0].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  const uint64_t ExtrShift = Right ? Shift : IR::OpSizeToSize(OpSize::i128Bit) - Shift;
  bool LowZero = false;
  bool HighZero = false;
  bool SameHalves = false;
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    if (LowZero && (Is128Bit || HighZero)) {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    if (!Is128Bit && !LowZero && !HighZero) {
      SameHalves = HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM);
    }
  }

  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    if (!LowZero) {
      Src.Low = AVX128_LoadXMMRegister(SrcXMM, false);
    }
    if (!Is128Bit && !HighZero && !SameHalves) {
      Src.High = AVX128_LoadXMMRegister(SrcXMM, true);
    }
  } else {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  }

  Ref ZeroVector {};
  auto GetZero = [&]() {
    if (!ZeroVector) {
      ZeroVector = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVector;
  };

  auto EmitHalf = [&](Ref Half) -> Ref {
    if (Right && (Shift == 8 || Shift == 12 || Shift == 14 || Shift == 15)) {
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Half, Half, 16 + Shift);
    }
    Ref Zero = GetZero();
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Right ? Zero : Half, Right ? Half : Zero, ExtrShift);
  };

  RefPair Result {};
  Result.Low = LowZero ? GetZero() : EmitHalf(Src.Low);
  if (Is128Bit || HighZero) {
    Result.High = GetZero();
  } else if (SameHalves) {
    Result.High = Result.Low;
  } else {
    Result.High = EmitHalf(Src.High);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VINSERT(OpcodeArgs) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;
  const auto Selector = Op->Src[2].Literal() & 1;

  const bool DestIsSrc1 = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  if (Selector == 0) {
    // Insert into Low bits; High comes from Src1.High (or zero if 128-bit).
    const bool KeepHigh = !Is128Bit && DestIsSrc1;
    if (KeepHigh && Op->Src[1].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
      return;
    }

    RefPair Result {};
    if (Is128Bit) {
      Result.High = LoadZeroVector(OpSize::i128Bit);
    } else if (!KeepHigh) {
      if (Op->Src[0].IsGPR()) {
        Result.High = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, true);
      } else {
        Result.High = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true).High;
      }
    }
    Result.Low = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false).Low;
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
  } else {
    // Insert into High bits; Low comes from Src1.Low.
    RefPair Result {};
    if (!DestIsSrc1) {
      Result.Low = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false).Low;
    }
    Result.High = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false).Low;
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
  }
}

void OpDispatchBuilder::AVX128_VINSERTPS(OpcodeArgs) {
  Ref Result = InsertPSOpImpl(Op, Op->Src[0], Op->Src[1], Op->Src[2]);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, AVX128_Zext(Result));
}

void OpDispatchBuilder::AVX128_VPHSUB(OpcodeArgs, IR::OpSize ElementSize) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromDst(Op), ElementSize, [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) {
    return PHSUBOpImpl(OpSize::i128Bit, Src1, Src2, _ElementSize);
  });
}

void OpDispatchBuilder::AVX128_VPHSUBSW(OpcodeArgs) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromDst(Op), OpSize::i16Bit,
                          [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) { return PHSUBSOpImpl(OpSize::i128Bit, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_VADDSUBP(OpcodeArgs, IR::OpSize ElementSize) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromDst(Op), ElementSize, [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) {
    return ADDSUBPOpImpl(OpSize::i128Bit, _ElementSize, Src1, Src2);
  });
}

void OpDispatchBuilder::AVX128_VPMULL(OpcodeArgs, IR::OpSize ElementSize, bool Signed) {
  LOGMAN_THROW_A_FMT(ElementSize == OpSize::i32Bit, "Currently only handles 32-bit -> 64-bit");
  const auto DstSize = OpSizeFromDst(Op);
  const bool Is128Bit = DstSize == OpSize::i128Bit;

  auto QueryZero = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<bool, bool> {
    if (!Operand.IsGPR()) {
      return {false, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const bool LowZero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0;
    const bool HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0;
    return {LowZero, HighZero};
  };

  const auto [S1LowZero, S1HighZero] = QueryZero(Op->Src[0]);
  const auto [S2LowZero, S2HighZero] = QueryZero(Op->Src[1]);
  const bool LowZero = S1LowZero || S2LowZero;
  const bool HighZero = Is128Bit || S1HighZero || S2HighZero;

  if (LowZero && HighZero) {
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  if (Is128Bit) {
    AVX128_VectorBinaryImpl(Op, DstSize, ElementSize, [&](IR::OpSize _ElementSize, Ref Src1, Ref Src2) -> Ref {
      return PMULLOpImpl(OpSize::i128Bit, _ElementSize, Signed, Src1, Src2);
    });
    return;
  }

  if (LowZero || HighZero) {
    const auto Src1XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    RefPair Src1 {
      .Low = !LowZero ? AVX128_LoadXMMRegister(Src1XMM, false) : nullptr,
      .High = !HighZero ? AVX128_LoadXMMRegister(Src1XMM, true) : nullptr,
    };
    RefPair Src2 {};
    if (Op->Src[1].IsGPR()) {
      const auto Src2XMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
      Src2.Low = !LowZero ? AVX128_LoadXMMRegister(Src2XMM, false) : nullptr;
      Src2.High = !HighZero ? AVX128_LoadXMMRegister(Src2XMM, true) : nullptr;
    } else {
      Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, true);
    }

    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    RefPair Result {
      .Low = LowZero ? Zero : PMULLOpImpl(OpSize::i128Bit, ElementSize, Signed, Src1.Low, Src2.Low),
      .High = HighZero ? Zero : PMULLOpImpl(OpSize::i128Bit, ElementSize, Signed, Src1.High, Src2.High),
    };
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  const bool SelfOp = Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;
  auto HasSameHalves = [this](const X86Tables::DecodedOperand& Operand) -> bool {
    if (!Operand.IsGPR()) {
      return false;
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
  };
  const bool Src1Same = HasSameHalves(Op->Src[0]);
  const bool Src2Same = HasSameHalves(Op->Src[1]);

  if (Src1Same && Src2Same) {
    Ref Src1Low = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, false);
    Ref Src2Low = SelfOp ? Src1Low : AVX128_LoadXMMRegister(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0, false);
    Ref Result_Low = PMULLOpImpl(OpSize::i128Bit, ElementSize, Signed, Src1Low, Src2Low);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Result_Low, .High = Result_Low});
    return;
  }

  auto IsUniform32 = [this](Ref V) -> bool {
    if (!V) {
      return false;
    }
    if (IsVectorKnownZero(V) || IsVectorKnownAllOnes(V)) {
      return true;
    }
    const auto* Hdr = GetOpHeader(WrapNode(V));
    if (Hdr->Size != OpSize::i128Bit) {
      return false;
    }
    if (Hdr->Op == OP_VDUPELEMENT || Hdr->Op == OP_VDUPFROMGPR || Hdr->Op == OP_VECTORIMM || Hdr->Op == OP_VBROADCASTFROMMEM) {
      return Hdr->ElementSize <= OpSize::i32Bit;
    }
    return false;
  };

  auto LoadEvenSrc = [&](const X86Tables::DecodedOperand& Operand, bool SameHalves) -> Ref {
    if (SameHalves) {
      const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      const Ref HighVal = RegCache.Value[AVXHigh0Index + XMM];
      const Ref LowDef = RegCache.LastDef[FPR0Index + XMM];
      const bool Uniform = IsUniform32(HighVal) || IsUniform32(LowDef);
      Ref Low = AVX128_LoadXMMRegister(XMM, false);
      return Uniform ? Low : _VUnZip(OpSize::i128Bit, ElementSize, Low, Low);
    }
    auto Src = AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, true);
    return _VUnZip(OpSize::i128Bit, ElementSize, Src.Low, Src.High);
  };

  // Pack all four even 32-bit lanes across both 128-bit halves with one UZP1 per distinct operand
  // (or reuse a uniform 32-bit broadcast directly), then compute both 64-bit product halves via {U,S}MULL and {U,S}MULL2.
  Ref EvenSrc1 = LoadEvenSrc(Op->Src[0], Src1Same);
  Ref EvenSrc2 = SelfOp ? EvenSrc1 : LoadEvenSrc(Op->Src[1], Src2Same);

  RefPair Result {};
  if (Signed) {
    Result.Low = _VSMull(OpSize::i128Bit, ElementSize, EvenSrc1, EvenSrc2);
    Result.High = _VSMull2(OpSize::i128Bit, ElementSize, EvenSrc1, EvenSrc2);
  } else {
    Result.Low = _VUMull(OpSize::i128Bit, ElementSize, EvenSrc1, EvenSrc2);
    Result.High = _VUMull2(OpSize::i128Bit, ElementSize, EvenSrc1, EvenSrc2);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPMULHRSW(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const bool Is128Bit = DstSize == OpSize::i128Bit;
  auto QueryZero = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<bool, bool> {
    if (!Operand.IsGPR()) {
      return {false, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {((RegCache.VectorZeroValid >> XMM) & 1U) != 0, !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0};
  };

  const auto [S1LowZero, S1HighZero] = QueryZero(Op->Src[0]);
  const auto [S2LowZero, S2HighZero] = QueryZero(Op->Src[1]);
  const bool LowZero = S1LowZero || S2LowZero;
  const bool HighZero = Is128Bit || S1HighZero || S2HighZero;

  if (LowZero || (!Is128Bit && HighZero)) {
    RefPair Src1 {};
    if (Op->Src[0].IsGPR()) {
      const uint32_t XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      Src1.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src1.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    }
    RefPair Src2 {};
    if (Op->Src[1].IsGPR()) {
      const uint32_t XMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
      Src2.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src2.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    RefPair Result {
      .Low = LowZero ? Zero : PMULHRSWOpImpl(OpSize::i128Bit, Src1.Low, Src2.Low),
      .High = HighZero ? Zero : PMULHRSWOpImpl(OpSize::i128Bit, Src1.High, Src2.High),
    };
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  AVX128_VectorBinaryImpl(Op, DstSize, OpSize::i16Bit,
                          [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) -> Ref { return PMULHRSWOpImpl(OpSize::i128Bit, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_VPMULHW(OpcodeArgs, bool Signed) {
  const auto DstSize = OpSizeFromDst(Op);
  const bool Is128Bit = DstSize == OpSize::i128Bit;
  auto QueryZero = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<bool, bool> {
    if (!Operand.IsGPR()) {
      return {false, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {((RegCache.VectorZeroValid >> XMM) & 1U) != 0, !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0};
  };

  const auto [S1LowZero, S1HighZero] = QueryZero(Op->Src[0]);
  const auto [S2LowZero, S2HighZero] = QueryZero(Op->Src[1]);
  const bool LowZero = S1LowZero || S2LowZero;
  const bool HighZero = Is128Bit || S1HighZero || S2HighZero;

  if (LowZero || (!Is128Bit && HighZero)) {
    RefPair Src1 {};
    if (Op->Src[0].IsGPR()) {
      const uint32_t XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      Src1.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src1.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    }
    RefPair Src2 {};
    if (Op->Src[1].IsGPR()) {
      const uint32_t XMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
      Src2.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src2.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    auto MulHalf = [&](Ref L, Ref R) -> Ref {
      return Signed ? _VSMulH(OpSize::i128Bit, OpSize::i16Bit, L, R) : _VUMulH(OpSize::i128Bit, OpSize::i16Bit, L, R);
    };
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    RefPair Result {
      .Low = LowZero ? Zero : MulHalf(Src1.Low, Src2.Low),
      .High = HighZero ? Zero : MulHalf(Src1.High, Src2.High),
    };
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  AVX128_VectorBinaryImpl(Op, DstSize, OpSize::i16Bit, [&](IR::OpSize _ElementSize, Ref Src1, Ref Src2) -> Ref {
    if (Signed) {
      return _VSMulH(OpSize::i128Bit, _ElementSize, Src1, Src2);
    } else {
      return _VUMulH(OpSize::i128Bit, _ElementSize, Src1, Src2);
    }
  });
}

void OpDispatchBuilder::AVX128_InsertScalar_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize) {
  // Gotta be careful with this operation.
  // It inserts in to the lowest element, retaining the remainder of the lower 128-bits.
  // Then zero extends the top 128-bit.
  const auto SrcSize = Op->Src[1].IsGPR() ? OpSize::i128Bit : SrcElementSize;
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  Ref Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], SrcSize, Op->Flags, {.AllowUpperGarbage = true});

  Ref Result = _VFToFScalarInsert(OpSize::i128Bit, DstElementSize, SrcElementSize, Src1.Low, Src2, false);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, AVX128_Zext(Result));
}

void OpDispatchBuilder::AVX128_Vector_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto DstSize = OpSizeFromDst(Op);

  const auto IsFloatSrc = SrcElementSize == OpSize::i32Bit;
  auto Is128BitSrc = SrcSize == OpSize::i128Bit;
  auto Is128BitDst = DstSize == OpSize::i128Bit;

  ///< Decompose correctly.
  if (DstElementSize > SrcElementSize && !Is128BitDst) {
    Is128BitSrc = true;
  } else if (SrcElementSize > DstElementSize && !Is128BitSrc) {
    Is128BitDst = true;
  }

  const auto LoadSize = IsFloatSrc && !Op->Src[0].IsGPR() ? IR::SizeToOpSize(IR::OpSizeToSize(SrcSize) / 2) : SrcSize;

  RefPair Src {};
  if (Op->Src[0].IsGPR() || LoadSize >= OpSize::i128Bit) {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128BitSrc);
  } else {
    // Handle 64-bit memory source.
    // In the case of cvtps2pd xmm, m64.
    Src.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], LoadSize, Op->Flags);
  }

  RefPair Result {};

  auto TransformLow = [&](Ref Src) -> Ref {
    return _Vector_FToF(OpSize::i128Bit, DstElementSize, Src, SrcElementSize);
  };

  auto TransformHigh = [&](Ref Src) -> Ref {
    return _VFCVTL2(OpSize::i128Bit, SrcElementSize, Src);
  };

  if (Is128BitSrc) {
    if (Is128BitDst) {
      // cvtps2pd xmm, xmm or cvtpd2ps xmm, xmm
      Result.Low = TransformLow(Src.Low);
    } else {
      LOGMAN_THROW_A_FMT(DstElementSize > SrcElementSize, "cvtpd2ps ymm, xmm doesn't exist");

      // cvtps2pd ymm, xmm: compute upper half first so Dst == Src coalesces Result.Low in-place.
      Result.High = TransformHigh(Src.Low);
      Result.Low = TransformLow(Src.Low);
    }
  } else {
    // 256-bit src
    LOGMAN_THROW_A_FMT(Is128BitDst, "Not real: cvt{ps2pd,pd2ps} ymm, ymm");
    LOGMAN_THROW_A_FMT(DstElementSize < SrcElementSize, "cvtps2pd xmm, ymm doesn't exist");

    // cvtpd2ps xmm, ymm
    Result.Low = TransformLow(Src.Low);
    Result.Low = _VFCVTN2(OpSize::i128Bit, SrcElementSize, Result.Low, Src.High);
  }

  if (Is128BitDst) {
    Result = AVX128_Zext(Result.Low);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_Vector_CVT_Float_To_Int(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode) {
  const auto SrcSize = GetSrcSize(Op);

  const auto Is128BitSrc = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  // VCVTPD2DQ/VCVTTPD2DQ only use the bottom lane, even for the 256-bit version.
  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128BitSrc);
  RefPair Result {};

  if (!Is128BitSrc && SrcElementSize == OpSize::i64Bit) {
    if (CTX->HostFeatures.SupportsFRINTTS) {
      // Both halves convert f64 -> i64 in [INT32_MIN, INT32_MAX] via frint32{x,z} + fcvtzs.
      // Pack all four 32-bit lanes in one UZP1 instead of XTN + XTN + ZIP1.
      Ref LowRounded = _Vector_FToISized(OpSize::i128Bit, OpSize::i64Bit, Src.Low, HostRoundingMode, OpSize::i32Bit);
      Ref LowInt = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, LowRounded);
      Ref HighRounded = _Vector_FToISized(OpSize::i128Bit, OpSize::i64Bit, Src.High, HostRoundingMode, OpSize::i32Bit);
      Ref HighInt = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, HighRounded);
      Result = AVX128_Zext(_VUnZip(OpSize::i128Bit, OpSize::i32Bit, LowInt, HighInt));
    } else {
      // Non-FRINTTS 256-bit f64 -> i32x4: narrow both halves in one SQXTN+SQXTN2 pair,
      // pack both 64-bit comparison masks in one UZP1, and run a single 128-bit BSL.
      Ref LowSrc = HostRoundingMode ? _Vector_FToI(OpSize::i128Bit, OpSize::i64Bit, Src.Low, RoundMode::Host) : Src.Low;
      Ref HighSrc = HostRoundingMode ? _Vector_FToI(OpSize::i128Bit, OpSize::i64Bit, Src.High, RoundMode::Host) : Src.High;
      Ref MaxI = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_CVTMAX_I32);
      Ref MaxF = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_CVTMAX_F64_I32);
      Ref LowInt64 = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, LowSrc);
      Ref HighInt64 = _Vector_FToZS(OpSize::i128Bit, OpSize::i64Bit, HighSrc);
      Ref Converted = _VSQXTNPair(OpSize::i128Bit, OpSize::i64Bit, LowInt64, HighInt64);
      Ref CmpLow = _VFCMPGT(OpSize::i128Bit, OpSize::i64Bit, MaxF, LowSrc);
      Ref CmpHigh = _VFCMPGT(OpSize::i128Bit, OpSize::i64Bit, MaxF, HighSrc);
      Ref Cmp = _VUnZip(OpSize::i128Bit, OpSize::i32Bit, CmpLow, CmpHigh);
      Result = AVX128_Zext(_VBSL(OpSize::i128Bit, Cmp, Converted, MaxI));
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  Result.Low = Vector_CVT_Float_To_Int32Impl(Op, OpSize::i128Bit, Src.Low, OpSize::i128Bit, SrcElementSize, HostRoundingMode, Is128BitSrc);
  if (Is128BitSrc) {
    // Zero the upper 128-bit lane of the result.
    Result = AVX128_Zext(Result.Low);
  } else {
    Result.High = Vector_CVT_Float_To_Int32Impl(Op, OpSize::i128Bit, Src.High, OpSize::i128Bit, SrcElementSize, HostRoundingMode, false);
    // Also convert the upper 128-bit lane
    if (SrcElementSize == OpSize::i64Bit) {
      // Zip the two halves together in to the lower 128-bits
      Result.Low = _VZip(OpSize::i128Bit, OpSize::i64Bit, Result.Low, Result.High);

      // Zero the upper 128-bit lane of the result.
      Result = AVX128_Zext(Result.Low);
    }
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_Vector_CVT_Int_To_Float(OpcodeArgs, IR::OpSize SrcElementSize, bool Widen) {
  const auto Size = OpSizeFromDst(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;

  RefPair Src = [&] {
    if (Widen && !Op->Src[0].IsGPR()) {
      // If loading a vector, use the full size, so we don't
      // unnecessarily zero extend the vector. Otherwise, if
      // memory, then we want to load the element size exactly.
      const auto LoadSize = IR::SizeToOpSize(8 * (IR::OpSizeToSize(Size) / 16));
      return RefPair {.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], LoadSize, Op->Flags)};
    } else {
      return AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit && !Widen);
    }
  }();

  auto Convert = [&](Ref Src, IROps Op) -> Ref {
    auto ElementSize = SrcElementSize;
    if (Widen) {
      DeriveOp(Extended, Op, _VSXTL(OpSize::i128Bit, ElementSize, Src));
      Src = Extended;
      ElementSize = ElementSize << 1;
    }

    return _Vector_SToF(OpSize::i128Bit, ElementSize, Src);
  };

  RefPair Result {};
  if (Is128Bit) {
    Result = AVX128_Zext(Convert(Src.Low, IROps::OP_VSXTL));
  } else if (Widen) {
    // Compute upper half first so Dst == Src coalesces Result.Low in-place.
    Result.High = Convert(Src.Low, IROps::OP_VSXTL2);
    Result.Low = Convert(Src.Low, IROps::OP_VSXTL);
  } else {
    Result.Low = Convert(Src.Low, IROps::OP_VSXTL);
    Result.High = Convert(Src.High, IROps::OP_VSXTL);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VEXTRACT128(OpcodeArgs) {
  const auto DstIsXMM = Op->Dest.IsGPR();
  const auto Selector = Op->Src[1].Literal() & 0b1;

  if (Selector == 0 && DstIsXMM && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    // Low half is already in Dest; only zero the upper 128 bits.
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
    return;
  }

  RefPair Result {};
  if (Selector == 0) {
    Result.Low = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false).Low;
  } else if (Op->Src[0].IsGPR()) {
    Result.Low = AVX128_LoadXMMRegister(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0, true);
  } else {
    Result.Low = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true).High;
  }

  if (DstIsXMM) {
    // Only zero the upper-half when destination is XMM, otherwise this is a memory store.
    Result = AVX128_Zext(Result.Low);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VAESImc(OpcodeArgs) {
  ///< 128-bit only.
  AVX128_VectorUnaryImpl(Op, OpSize::i128Bit, OpSize::i128Bit,
                         [this](IR::OpSize, Ref Src) { return IsVectorKnownZero(Src) ? LoadZeroVector(OpSize::i128Bit) : _VAESImc(Src); });
}

void OpDispatchBuilder::AVX128_VAESEnc(OpcodeArgs) {
  const auto Is128Bit = OpSizeFromDst(Op) == OpSize::i128Bit;
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                        static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                        -1;
  const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const int KeyXMM = (Op->Src[1].IsGPR() && Op->Src[1].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[1].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const bool SameHalves = !Is128Bit && SrcXMM >= 0 && KeyXMM >= 0 &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM) &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + KeyXMM, AVXHigh0Index + KeyXMM, KeyXMM);
  if (SameHalves) {
    Ref Src1Low = AVX128_LoadXMMRegister(SrcXMM, false);
    Ref Src2Low = SrcXMM == KeyXMM ? Src1Low : AVX128_LoadXMMRegister(KeyXMM, false);
    if (DestXMM >= 0) {
      // DestXMM's high half is unconditionally overwritten below, so clear its cached ref first to
      // let EmitFusedAESRound elide an in-place same-halves producer when unaliased elsewhere.
      RegCache.Cached &= ~(1ull << (AVXHigh0Index + DestXMM));
      RegCache.Value[AVXHigh0Index + DestXMM] = nullptr;
    }
    Ref Low = EmitFusedAESRound(OP_VAESENC, Src1Low, Src2Low, DestXMM, true, SrcXMM);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = Low});
    return;
  }
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
  const int HighDestXMM = (DestXMM >= 0 && Op->Src[1].IsGPR()) ? DestXMM : -1;
  RefPair Result {};
  Result.Low = EmitFusedAESRound(OP_VAESENC, Src1.Low, Src2.Low, DestXMM, true, SrcXMM);
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = EmitFusedAESRoundHigh(OP_VAESENC, Src1.High, Src2.High, HighDestXMM);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VAESEncLast(OpcodeArgs) {
  const auto Is128Bit = OpSizeFromDst(Op) == OpSize::i128Bit;
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                        static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                        -1;
  const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const int KeyXMM = (Op->Src[1].IsGPR() && Op->Src[1].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[1].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const bool SameHalves = !Is128Bit && SrcXMM >= 0 && KeyXMM >= 0 &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM) &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + KeyXMM, AVXHigh0Index + KeyXMM, KeyXMM);
  if (SameHalves) {
    Ref Src1Low = AVX128_LoadXMMRegister(SrcXMM, false);
    Ref Src2Low = SrcXMM == KeyXMM ? Src1Low : AVX128_LoadXMMRegister(KeyXMM, false);
    if (DestXMM >= 0) {
      RegCache.Cached &= ~(1ull << (AVXHigh0Index + DestXMM));
      RegCache.Value[AVXHigh0Index + DestXMM] = nullptr;
    }
    Ref Low = EmitFusedAESRound(OP_VAESENCLAST, Src1Low, Src2Low, DestXMM, true, SrcXMM);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = Low});
    return;
  }
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
  const int HighDestXMM = (DestXMM >= 0 && Op->Src[1].IsGPR()) ? DestXMM : -1;
  RefPair Result {};
  Result.Low = EmitFusedAESRound(OP_VAESENCLAST, Src1.Low, Src2.Low, DestXMM, true, SrcXMM);
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = EmitFusedAESRoundHigh(OP_VAESENCLAST, Src1.High, Src2.High, HighDestXMM);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VAESDec(OpcodeArgs) {
  const auto Is128Bit = OpSizeFromDst(Op) == OpSize::i128Bit;
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                        static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                        -1;
  const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const int KeyXMM = (Op->Src[1].IsGPR() && Op->Src[1].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[1].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const bool SameHalves = !Is128Bit && SrcXMM >= 0 && KeyXMM >= 0 &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM) &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + KeyXMM, AVXHigh0Index + KeyXMM, KeyXMM);
  if (SameHalves) {
    Ref Src1Low = AVX128_LoadXMMRegister(SrcXMM, false);
    Ref Src2Low = SrcXMM == KeyXMM ? Src1Low : AVX128_LoadXMMRegister(KeyXMM, false);
    if (DestXMM >= 0) {
      RegCache.Cached &= ~(1ull << (AVXHigh0Index + DestXMM));
      RegCache.Value[AVXHigh0Index + DestXMM] = nullptr;
    }
    Ref Low = EmitFusedAESRound(OP_VAESDEC, Src1Low, Src2Low, DestXMM, true, SrcXMM);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = Low});
    return;
  }
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
  const int HighDestXMM = (DestXMM >= 0 && Op->Src[1].IsGPR()) ? DestXMM : -1;
  RefPair Result {};
  Result.Low = EmitFusedAESRound(OP_VAESDEC, Src1.Low, Src2.Low, DestXMM, true, SrcXMM);
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = EmitFusedAESRoundHigh(OP_VAESDEC, Src1.High, Src2.High, HighDestXMM);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VAESDecLast(OpcodeArgs) {
  const auto Is128Bit = OpSizeFromDst(Op) == OpSize::i128Bit;
  const int DestXMM = (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15) ?
                        static_cast<int>(Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0) :
                        -1;
  const int SrcXMM = (Op->Src[0].IsGPR() && Op->Src[0].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[0].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const int KeyXMM = (Op->Src[1].IsGPR() && Op->Src[1].Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Src[1].Data.GPR.GPR <= X86State::REG_XMM_15) ?
                       static_cast<int>(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0) :
                       -1;
  const bool SameHalves = !Is128Bit && SrcXMM >= 0 && KeyXMM >= 0 &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM) &&
                          HasSameCachedYMMHalves(RegCache, this, FPR0Index + KeyXMM, AVXHigh0Index + KeyXMM, KeyXMM);
  if (SameHalves) {
    Ref Src1Low = AVX128_LoadXMMRegister(SrcXMM, false);
    Ref Src2Low = SrcXMM == KeyXMM ? Src1Low : AVX128_LoadXMMRegister(KeyXMM, false);
    if (DestXMM >= 0) {
      RegCache.Cached &= ~(1ull << (AVXHigh0Index + DestXMM));
      RegCache.Value[AVXHigh0Index + DestXMM] = nullptr;
    }
    Ref Low = EmitFusedAESRound(OP_VAESDECLAST, Src1Low, Src2Low, DestXMM, true, SrcXMM);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = Low});
    return;
  }
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
  const int HighDestXMM = (DestXMM >= 0 && Op->Src[1].IsGPR()) ? DestXMM : -1;
  RefPair Result {};
  Result.Low = EmitFusedAESRound(OP_VAESDECLAST, Src1.Low, Src2.Low, DestXMM, true, SrcXMM);
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = EmitFusedAESRoundHigh(OP_VAESDECLAST, Src1.High, Src2.High, HighDestXMM);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VAESKeyGenAssist(OpcodeArgs) {
  ///< 128-bit only.
  const uint64_t RCON = Op->Src[1].Literal();
  AVX128_VectorUnaryImpl(Op, OpSize::i128Bit, OpSize::i128Bit, [this, RCON](IR::OpSize, Ref Src) -> Ref {
    if (IsVectorKnownZero(Src)) {
      // SubWord(0) is uniform, so RotWord and the lane shuffle are identities.
      Ref SubWord = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x63);
      if (!RCON) {
        return SubWord;
      }
      if (RCON == 0xFF) {
        Ref RoundConstant = _VectorImm(OpSize::i128Bit, OpSize::i64Bit, 0xFF, 32);
        return _VXor(OpSize::i128Bit, SubWord, RoundConstant);
      }
      Ref RoundConstant = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, RCON);
      return _VXor(OpSize::i128Bit, SubWord, _VShlI(OpSize::i128Bit, OpSize::i64Bit, RoundConstant, 32));
    }
    auto ZeroRegister = LoadZeroVector(OpSize::i128Bit);
    auto KeyGenSwizzle = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_AESKEYGENASSIST_SWIZZLE);
    return _VAESKeyGenAssist(Src, KeyGenSwizzle, ZeroRegister, RCON);
  });
}

void OpDispatchBuilder::AVX128_VPCMPESTRI(OpcodeArgs) {
  PCMPXSTRXOpImpl(Op, true, false, true);

  ///< Does not zero anything.
}

void OpDispatchBuilder::AVX128_VPCMPESTRM(OpcodeArgs) {
  PCMPXSTRXOpImpl(Op, true, true, true);

  ///< Zero the upper 128-bits of hardcoded YMM0
  AVX128_StoreXMMRegister(0, LoadZeroVector(OpSize::i128Bit), true);
}

void OpDispatchBuilder::AVX128_VPCMPISTRI(OpcodeArgs) {
  PCMPXSTRXOpImpl(Op, false, false, true);

  ///< Does not zero anything.
}

void OpDispatchBuilder::AVX128_VPCMPISTRM(OpcodeArgs) {
  PCMPXSTRXOpImpl(Op, false, true, true);

  ///< Zero the upper 128-bits of hardcoded YMM0
  AVX128_StoreXMMRegister(0, LoadZeroVector(OpSize::i128Bit), true);
}

void OpDispatchBuilder::AVX128_PHMINPOSUW(OpcodeArgs) {
  Ref Result = PHMINPOSUWOpImpl(Op);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, AVX128_Zext(Result));
}

void OpDispatchBuilder::AVX128_VectorRound(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);
  const auto Mode = Op->Src[1].Literal();

  AVX128_VectorUnaryImpl(Op, Size, ElementSize,
                         [this, Mode](IR::OpSize ElementSize, Ref Src) { return VectorRoundImpl(OpSize::i128Bit, ElementSize, Src, Mode); });
}

void OpDispatchBuilder::AVX128_InsertScalarRound(OpcodeArgs, IR::OpSize ElementSize) {
  // We load the full vector width when dealing with a source vector,
  // so that we don't do any unnecessary zero extension to the scalar
  // element that we're going to operate on.
  const auto SrcSize = OpSizeFromSrc(Op);

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  RefPair Src2 {};
  if (Op->Src[1].IsGPR()) {
    Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false);
  } else {
    Src2.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[1], SrcSize, Op->Flags);
  }

  // If OpSize == ElementSize then it only does the lower scalar op
  const auto SourceMode = TranslateRoundType(Op->Src[2].Literal());

  Ref Result = _VFToIScalarInsert(OpSize::i128Bit, ElementSize, Src1.Low, Src2.Low, SourceMode, false);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, AVX128_Zext(Result));
}

void OpDispatchBuilder::AVX128_VDPP(OpcodeArgs, IR::OpSize ElementSize) {
  const uint64_t Literal = Op->Src[2].Literal();
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  const uint8_t SizeMask = ElementSize == OpSize::i32Bit ? 0b1111 : 0b11;
  const uint8_t SrcMask = (Literal >> 4) & SizeMask;
  const uint8_t DstMask = Literal & SizeMask;

  if (SrcMask == 0 || DstMask == 0) {
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  if (!Is128Bit && ElementSize == OpSize::i32Bit) {
    // Fuse both 128-bit halves of 256-bit VDPPS into a single pairwise faddp.4s reduction tree
    // when the destination mask benefits from packed [dotL, dotH, dotL, dotH] (or [dotL, 0, dotH, 0]
    // for single-lane SrcMask). Exact IEEE-754 tree order (a0+a1)+(a2+a3) is preserved.
    const bool FusedDstMask = DstMask == 0b1111 || DstMask == 0b0011 || DstMask == 0b0111 || DstMask == 0b1011 || DstMask == 0b1101 ||
                              DstMask == 0b1110 || DstMask == 0b0110 || DstMask == 0b1100 || DstMask == 0b0101 || DstMask == 0b1010;
    if (FusedDstMask) {
      auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true);
      auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, true);

      Ref ZeroVec {};
      auto GetZero = [&]() {
        if (!ZeroVec) {
          ZeroVec = LoadZeroVector(OpSize::i128Bit);
        }
        return ZeroVec;
      };

      const bool SingleLane = std::has_single_bit(SrcMask);
      Ref Dots {};
      if (SingleLane) {
        const uint32_t ActiveLane = std::countr_zero(SrcMask);
        const OpSize MulSize = ActiveLane < 2 ? OpSize::i64Bit : OpSize::i128Bit;
        Ref ActL = _VDupElement(OpSize::i32Bit, OpSize::i32Bit, _VFMul(MulSize, OpSize::i32Bit, Src1.Low, Src2.Low), ActiveLane);
        Ref ActH = _VDupElement(OpSize::i32Bit, OpSize::i32Bit, _VFMul(MulSize, OpSize::i32Bit, Src1.High, Src2.High), ActiveLane);
        // [a_k + +0.0f, +0.0f, b_k + +0.0f, +0.0f]
        Dots = _VFAddP(OpSize::i128Bit, OpSize::i32Bit, ActL, ActH);
      } else {
        auto MaskMulHalf = [&](Ref A, Ref B) -> Ref {
          if (SrcMask == 0b0011) {
            return _VFMul(OpSize::i64Bit, OpSize::i32Bit, A, B);
          }
          Ref Prod = _VFMul(OpSize::i128Bit, OpSize::i32Bit, A, B);
          switch (SrcMask) {
          case 0b1111: return Prod;
          case 0b0111:
          case 0b1011:
          case 0b1101:
          case 0b1110: {
            const uint32_t ExcludedLane = std::countr_zero(static_cast<uint8_t>(~SrcMask));
            return _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, ExcludedLane, Prod, _InlineConstant(0));
          }
          case 0b1100: return _VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 0, Prod, _InlineConstant(0));
          case 0b0101: return _VTrn(OpSize::i128Bit, OpSize::i32Bit, Prod, GetZero());
          case 0b1010: return _VTrn2(OpSize::i128Bit, OpSize::i32Bit, GetZero(), Prod);
          case 0b0110:
            Prod = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 0, Prod, _InlineConstant(0));
            return _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 3, Prod, _InlineConstant(0));
          case 0b1001:
            Prod = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 1, Prod, _InlineConstant(0));
            return _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 2, Prod, _InlineConstant(0));
          default: FEX_UNREACHABLE;
          }
        };

        Ref MulL = MaskMulHalf(Src1.Low, Src2.Low);
        Ref MulH = MaskMulHalf(Src1.High, Src2.High);
        Ref Pair = _VFAddP(OpSize::i128Bit, OpSize::i32Bit, MulL, MulH);
        // [(a0+a1)+(a2+a3), (b0+b1)+(b2+b3), (a0+a1)+(a2+a3), (b0+b1)+(b2+b3)]
        Dots = _VFAddP(OpSize::i128Bit, OpSize::i32Bit, Pair, Pair);
      }

      const uint8_t LowIdx = 0;
      const uint8_t HighIdx = SingleLane ? 2 : 1;
      RefPair Result {};

      switch (DstMask) {
      case 0b1111:
        Result.High = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Dots, HighIdx);
        Result.Low = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Dots, LowIdx);
        break;
      case 0b0011:
        Result.High = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Dots, HighIdx);
        Result.Low = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Dots, LowIdx);
        break;
      case 0b0111:
      case 0b1011:
      case 0b1101:
      case 0b1110: {
        const uint32_t ExcludedLane = std::countr_zero(static_cast<uint8_t>(~DstMask));
        Result.High = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, ExcludedLane, _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Dots, HighIdx),
                               _InlineConstant(0));
        Result.Low = _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, ExcludedLane, _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Dots, LowIdx),
                              _InlineConstant(0));
        break;
      }
      case 0b0110:
      case 0b1100: {
        const uint8_t Shift = DstMask == 0b0110 ? 12 : 8;
        Ref PairH = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Dots, HighIdx);
        Result.High = _VExtr(OpSize::i128Bit, OpSize::i8Bit, PairH, PairH, Shift);
        Ref PairL = _VDupElement(OpSize::i64Bit, OpSize::i32Bit, Dots, LowIdx);
        Result.Low = _VExtr(OpSize::i128Bit, OpSize::i8Bit, PairL, PairL, Shift);
        break;
      }
      case 0b0101:
        if (SingleLane) {
          Result.High = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Dots, 1);
          Result.Low = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Dots, 0);
        } else {
          Ref Zero = GetZero();
          Result.High = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, Dots, Zero);
          Result.Low = _VTrn(OpSize::i128Bit, OpSize::i32Bit, Dots, Zero);
        }
        break;
      case 0b1010:
        if (SingleLane) {
          Ref Rev = _VRev64(OpSize::i128Bit, OpSize::i32Bit, Dots);
          Result.High = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Rev, 1);
          Result.Low = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Rev, 0);
        } else {
          Ref Zero = GetZero();
          Result.High = _VTrn2(OpSize::i128Bit, OpSize::i32Bit, Zero, Dots);
          Result.Low = _VTrn(OpSize::i128Bit, OpSize::i32Bit, Zero, Dots);
        }
        break;
      default: FEX_UNREACHABLE;
      }

      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }

  AVX128_VectorBinaryImpl(Op, SrcSize, ElementSize, [this, Literal](IR::OpSize ElementSize, Ref Src1, Ref Src2) {
    return DPPOpImpl(OpSize::i128Bit, Src1, Src2, Literal, ElementSize);
  });
}

void OpDispatchBuilder::AVX128_VPERMQ(OpcodeArgs) {
  ///< Only ever 256-bit.
  const auto Selector = Op->Src[1].Literal();
  uint8_t SelectorLow = Selector & 0b1111;
  uint8_t SelectorHigh = (Selector >> 4) & 0b1111;

  bool SameHalves = false;
  bool LowZero = false;
  bool LowAllOnes = false;
  bool HighZero = false;
  bool HighAllOnes = false;
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    const bool HighCached = ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    HighZero = ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;
    SameHalves = HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM);
    if (SameHalves) {
      SelectorLow &= 0b01'01;
      SelectorHigh &= 0b01'01;
    }
  }

  const bool DestIsSrc = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  const bool KeepLow = DestIsSrc && SelectorLow == 0b01'00;
  const bool KeepHigh = DestIsSrc && (SelectorHigh == 0b11'10 || (SameHalves && SelectorHigh == 0b01'00));

  if (KeepLow && KeepHigh) {
    return;
  }

  auto IsLaneZero = [LowZero, HighZero](uint8_t Lane) {
    return Lane < 2 ? LowZero : HighZero;
  };
  auto IsLaneAllOnes = [LowAllOnes, HighAllOnes](uint8_t Lane) {
    return Lane < 2 ? LowAllOnes : HighAllOnes;
  };
  auto IsHalfConst = [&](uint8_t Sel) {
    const uint8_t L0 = Sel & 0b11;
    const uint8_t L1 = (Sel >> 2) & 0b11;
    return (IsLaneZero(L0) && IsLaneZero(L1)) || (IsLaneAllOnes(L0) && IsLaneAllOnes(L1));
  };
  auto NeedsLow = [&](uint8_t Sel) {
    if (IsHalfConst(Sel) || LowZero) {
      return false;
    }
    return (Sel & 0b0010) == 0 || (Sel & 0b1000) == 0;
  };
  auto NeedsHigh = [&](uint8_t Sel) {
    if (IsHalfConst(Sel) || HighZero) {
      return false;
    }
    return (Sel & 0b0010) != 0 || (Sel & 0b1000) != 0;
  };
  const bool NeedLow = !Op->Src[0].IsGPR() || (!KeepLow && NeedsLow(SelectorLow)) || (!KeepHigh && NeedsLow(SelectorHigh));
  const bool NeedHigh = !Op->Src[0].IsGPR() || (!KeepLow && NeedsHigh(SelectorLow)) || (!KeepHigh && NeedsHigh(SelectorHigh));

  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    const auto SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    Src.Low = NeedLow ? AVX128_LoadXMMRegister(SrcXMM, false) : nullptr;
    Src.High = NeedHigh ? AVX128_LoadXMMRegister(SrcXMM, true) : nullptr;
  } else {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true);
  }

  Ref ZeroVec {};
  auto GetZero = [&]() {
    if (!ZeroVec) {
      ZeroVec = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVec;
  };
  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  RefPair Result {};

  // Crack the operation in to two halves and implement per half
  auto SelectLane = [&](uint8_t Sel, RefPair Src) -> Ref {
    LOGMAN_THROW_A_FMT(Sel < 16, "Selector too large!");

    const uint8_t L0 = Sel & 0b11;
    const uint8_t L1 = (Sel >> 2) & 0b11;
    const bool Z0 = IsLaneZero(L0);
    const bool Z1 = IsLaneZero(L1);
    if (Z0 && Z1) {
      return GetZero();
    }
    if (IsLaneAllOnes(L0) && IsLaneAllOnes(L1)) {
      return GetAllOnes();
    }
    if (!Z0 && Z1) {
      Ref Half = L0 < 2 ? Src.Low : Src.High;
      return (L0 & 1) == 0 ? _VMov(OpSize::i64Bit, Half) : _VExtr(OpSize::i128Bit, OpSize::i8Bit, Half, Half, 24);
    }
    if (Z0 && !Z1) {
      Ref Half = L1 < 2 ? Src.Low : Src.High;
      return (L1 & 1) == 0 ? _VZip(OpSize::i128Bit, OpSize::i64Bit, GetZero(), Half) : _VTrn2(OpSize::i128Bit, OpSize::i64Bit, GetZero(), Half);
    }

    switch (Sel) {
    case 0b00'00: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src.Low, 0);
    case 0b00'01: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src.Low, Src.Low, 8);
    case 0b00'10: return _VZip(OpSize::i128Bit, OpSize::i64Bit, Src.High, Src.Low);
    case 0b00'11: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src.Low, Src.High, 8);
    case 0b01'00: return Src.Low;
    case 0b01'01: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src.Low, 1);
    case 0b01'10: return _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, Src.High, Src.Low);
    case 0b01'11: return _VTrn2(OpSize::i128Bit, OpSize::i64Bit, Src.High, Src.Low);
    case 0b10'00: return _VZip(OpSize::i128Bit, OpSize::i64Bit, Src.Low, Src.High);
    case 0b10'01: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src.High, Src.Low, 8);
    case 0b10'10: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src.High, 0);
    case 0b10'11: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src.High, Src.High, 8);
    case 0b11'00: return _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 1, 1, Src.Low, Src.High);
    case 0b11'01: return _VTrn2(OpSize::i128Bit, OpSize::i64Bit, Src.Low, Src.High);
    case 0b11'10: return Src.High;
    case 0b11'11: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src.High, 1);
    default: FEX_UNREACHABLE;
    }
  };

  // The upper half comes first, so that the lower half can replace the source in place. "vpermq ymm0, ymm0, 0xd8"
  // after a pack is the usual form.
  Result.High = KeepHigh ? nullptr : SelectLane(SelectorHigh, Src);
  Result.Low = KeepLow ? nullptr : ((SelectorLow == SelectorHigh && !KeepHigh) ? Result.High : SelectLane(SelectorLow, Src));

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPSHUFW(OpcodeArgs, bool Low) {
  const auto Shuffle = static_cast<uint8_t>(Op->Src[1].Literal());
  const auto SrcSize = OpSizeFromSrc(Op);
  const bool Is128Bit = SrcSize == OpSize::i128Bit;
  if (Shuffle == 0xE4 && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    if (!Is128Bit) {
      return;
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
    return;
  }

  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    const bool LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    const bool HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    const bool HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;
    if (LowZero || LowAllOnes || (!Is128Bit && (HighZero || HighAllOnes))) {
      const auto IndexedVectorConstant = Low ? FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFLW :
                                               FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFHW;
      Ref Zero {};
      auto GetZero = [&]() {
        if (!Zero) {
          Zero = LoadZeroVector(OpSize::i128Bit);
        }
        return Zero;
      };
      Ref AllOnes {};
      auto GetAllOnes = [&]() {
        if (!AllOnes) {
          AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
        }
        return AllOnes;
      };
      RefPair Result {};
      if (LowZero) {
        Result.Low = GetZero();
      } else if (LowAllOnes) {
        Result.Low = GetAllOnes();
      } else {
        Result.Low = PShufWLane(OpSize::i128Bit, IndexedVectorConstant, Low, AVX128_LoadXMMRegister(SrcXMM, false), Shuffle);
      }

      if (Is128Bit || HighZero) {
        Result.High = GetZero();
      } else if (HighAllOnes) {
        Result.High = GetAllOnes();
      } else {
        Result.High = PShufWLane(OpSize::i128Bit, IndexedVectorConstant, Low, AVX128_LoadXMMRegister(SrcXMM, true), Shuffle);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }

  struct DataPacking {
    OpDispatchBuilder* This;
    uint8_t Shuffle;
    bool Low;
  };

  DataPacking Pack {
    .This = this,
    .Shuffle = Shuffle,
    .Low = Low,
  };

  AVX128_VectorUnaryImpl(Op, SrcSize, OpSize::i16Bit, [Pack](IR::OpSize, Ref Src) {
    const auto IndexedVectorConstant = Pack.Low ? FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFLW :
                                                  FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFHW;

    return Pack.This->PShufWLane(OpSize::i128Bit, IndexedVectorConstant, Pack.Low, Src, Pack.Shuffle);
  });
}

void OpDispatchBuilder::AVX128_VSHUF(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;
  const auto Shuffle = Op->Src[2].Literal();

  if (Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR &&
      Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    if (ElementSize == OpSize::i32Bit) {
      if ((Shuffle & 0xFF) == 0xE4) {
        if (!Is128Bit) {
          return;
        }
        AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
        return;
      }
    } else {
      const uint8_t LowSel = Shuffle & 0b11;
      const uint8_t HighSel = (Shuffle >> 2) & 0b11;
      const bool KeepLow = LowSel == 0b10;
      const bool KeepHigh = !Is128Bit && HighSel == 0b10;
      if (KeepLow && KeepHigh) {
        return;
      }
      if (KeepLow || KeepHigh) {
        const auto SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
        RefPair Result {};
        if (!KeepLow) {
          Ref LowSrc = AVX128_LoadXMMRegister(SrcXMM, false);
          Result.Low = SHUFOpImpl(OpSize::i128Bit, ElementSize, LowSrc, LowSrc, LowSel);
        }
        if (Is128Bit) {
          Result.High = LoadZeroVector(OpSize::i128Bit);
        } else if (!KeepHigh) {
          Ref HighSrc = AVX128_LoadXMMRegister(SrcXMM, true);
          Result.High = SHUFOpImpl(OpSize::i128Bit, ElementSize, HighSrc, HighSrc, HighSel);
        }
        AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
        return;
      }
    }
  }

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::tuple<HalfKnown, HalfKnown, bool> {
    if (!Operand.IsGPR()) {
      return {{}, {}, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    return {Low, High, SameHalves};
  };

  const auto [S1Low, S1High, S1Same] = QueryKnown(Op->Src[0]);
  const auto [S2Low, S2High, S2Same] = QueryKnown(Op->Src[1]);

  const uint8_t LowSel = static_cast<uint8_t>(ElementSize == OpSize::i32Bit ? (Shuffle & 0xFFU) : (Shuffle & 0b11U));
  const uint8_t HighSel = static_cast<uint8_t>(ElementSize == OpSize::i32Bit ? (Shuffle & 0xFFU) : ((Shuffle >> 2) & 0b11U));
  const bool ReuseLowForHigh = !Is128Bit && S1Same && S2Same && (ElementSize == OpSize::i32Bit || LowSel == HighSel);

  const bool LowBothConst = (S1Low.Zero && S2Low.Zero) || (S1Low.AllOnes && S2Low.AllOnes);
  const bool HighBothConst = !Is128Bit && ((S1High.Zero && S2High.Zero) || (S1High.AllOnes && S2High.AllOnes));

  const bool NeedSrc1Low = !Op->Src[0].IsGPR() || (!LowBothConst && !S1Low.Zero);
  const bool NeedSrc1High = !Is128Bit && (!Op->Src[0].IsGPR() || (!ReuseLowForHigh && !HighBothConst && !S1High.Zero));
  const bool NeedSrc2Low = !Op->Src[1].IsGPR() || (!LowBothConst && !S2Low.Zero);
  const bool NeedSrc2High = !Is128Bit && (!Op->Src[1].IsGPR() || (!ReuseLowForHigh && !HighBothConst && !S2High.Zero));

  auto LoadOptional = [this, Op, Is128Bit](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!NeedLow && !NeedHigh) {
      return {};
    }
    if (!Operand.IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, !Is128Bit);
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {
      .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
      .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
    };
  };

  auto Src1 = LoadOptional(Op->Src[0], NeedSrc1Low, NeedSrc1High);
  auto Src2 = LoadOptional(Op->Src[1], NeedSrc2Low, NeedSrc2High);

  Ref ZeroVec {};
  auto GetZero = [&]() {
    if (!ZeroVec) {
      ZeroVec = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVec;
  };
  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  auto EmitShufHalf = [&](Ref S1, Ref S2, HalfKnown K1, HalfKnown K2, uint8_t Sel) -> Ref {
    if (K1.Zero && K2.Zero) {
      return GetZero();
    }
    if (K1.AllOnes && K2.AllOnes) {
      return GetAllOnes();
    }
    if (ElementSize == OpSize::i64Bit) {
      if (K2.Zero) {
        return (Sel & 1U) == 0 ? _VMov(OpSize::i64Bit, S1) : _VExtr(OpSize::i128Bit, OpSize::i8Bit, S1, S1, 24);
      }
      if (K1.Zero) {
        return (Sel & 2U) == 0 ? _VZip(OpSize::i128Bit, OpSize::i64Bit, GetZero(), S2) : _VTrn2(OpSize::i128Bit, OpSize::i64Bit, GetZero(), S2);
      }
      return SHUFOpImpl(OpSize::i128Bit, ElementSize, S1, S2, Sel);
    }

    return SHUFOpImpl(OpSize::i128Bit, ElementSize, S1 ? S1 : GetZero(), S2 ? S2 : GetZero(), Sel);
  };

  RefPair Result {};
  Result.Low = EmitShufHalf(Src1.Low, Src2.Low, S1Low, S2Low, LowSel);

  if (Is128Bit) {
    Result.High = GetZero();
  } else if (ReuseLowForHigh) {
    Result.High = Result.Low;
  } else {
    Result.High = EmitShufHalf(Src1.High, Src2.High, S1High, S2High, HighSel);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPERMILImm(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;

  const auto Selector = Op->Src[1].Literal() & 0xFF;
  const bool DestIsSrc = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;

  bool LowZero = false;
  bool LowAllOnes = false;
  bool HighZero = false;
  bool HighAllOnes = false;
  bool SameHalves = false;
  if (Op->Src[0].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    LowZero = ((RegCache.VectorZeroValid >> SrcXMM) & 1U) != 0;
    LowAllOnes = ((RegCache.VectorAllOnesValid >> SrcXMM) & 1U) != 0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + SrcXMM)) & 1ULL) != 0;
    HighZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + SrcXMM)) & 1U) != 0;
    HighAllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + SrcXMM)) & 1U) != 0;
    if (!Is128Bit && HighCached) {
      SameHalves = HasSameCachedYMMHalves(RegCache, this, FPR0Index + SrcXMM, AVXHigh0Index + SrcXMM, SrcXMM);
    }
  }

  Ref ZeroVec {};
  auto GetZero = [&]() {
    if (!ZeroVec) {
      ZeroVec = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVec;
  };
  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  RefPair Result {};

  if (ElementSize == OpSize::i64Bit) {
    const uint8_t LowSel = Selector & 0b11;
    const uint8_t HighSel = (Selector >> 2) & 0b11;
    const bool LowConst = LowZero || LowAllOnes;
    const bool HighConst = HighZero || HighAllOnes;
    const bool KeepLow = DestIsSrc && (LowSel == 0b10 || LowConst);
    const bool KeepHigh = !Is128Bit && DestIsSrc && (HighSel == 0b10 || HighConst);

    if (KeepLow && KeepHigh) {
      return;
    }

    auto DoSwizzle64 = [this](Ref Src, uint8_t Sel) -> Ref {
      switch (Sel) {
      case 0b00:
      case 0b11: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, Src, Sel & 1);
      case 0b01: return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Src, Src, 8);
      case 0b10: return Src;
      default: FEX_UNREACHABLE;
      }
    };

    const bool ReuseLowForHigh = !Is128Bit && SameHalves && !KeepLow && !KeepHigh && LowSel == HighSel && !LowConst;
    RefPair Src {};
    if (Op->Src[0].IsGPR()) {
      const auto SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      Src.Low = (KeepLow || LowConst) ? nullptr : AVX128_LoadXMMRegister(SrcXMM, false);
      Src.High = (!Is128Bit && !KeepHigh && !HighConst && !ReuseLowForHigh) ? AVX128_LoadXMMRegister(SrcXMM, true) : nullptr;
    } else {
      Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    }

    if (!KeepLow) {
      Result.Low = LowZero ? GetZero() : (LowAllOnes ? GetAllOnes() : DoSwizzle64(Src.Low, LowSel));
    }
    if (Is128Bit) {
      Result.High = GetZero();
    } else if (!KeepHigh) {
      if (HighZero) {
        Result.High = GetZero();
      } else if (HighAllOnes) {
        Result.High = GetAllOnes();
      } else if (ReuseLowForHigh) {
        Result.High = Result.Low;
      } else {
        Result.High = DoSwizzle64(Src.High, HighSel);
      }
    }
  } else {
    const bool LowConst = LowZero || LowAllOnes;
    const bool HighConst = HighZero || HighAllOnes;
    const bool KeepLow = DestIsSrc && (Selector == 0xE4 || LowConst);
    const bool KeepHigh = !Is128Bit && DestIsSrc && (Selector == 0xE4 || HighConst);

    if (KeepLow && KeepHigh) {
      return;
    }

    const bool ReuseLowForHigh = !Is128Bit && SameHalves && !KeepLow && !KeepHigh && !LowConst;
    RefPair Src {};
    if (Op->Src[0].IsGPR()) {
      const auto SrcXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      Src.Low = (KeepLow || LowConst) ? nullptr : AVX128_LoadXMMRegister(SrcXMM, false);
      Src.High = (!Is128Bit && !KeepHigh && !HighConst && !ReuseLowForHigh) ? AVX128_LoadXMMRegister(SrcXMM, true) : nullptr;
    } else {
      Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    }

    if (!KeepLow) {
      Result.Low = LowZero ? GetZero() : (LowAllOnes ? GetAllOnes() : Single128Bit4ByteVectorShuffle(Src.Low, Selector));
    }
    if (Is128Bit) {
      Result.High = GetZero();
    } else if (!KeepHigh) {
      if (HighZero) {
        Result.High = GetZero();
      } else if (HighAllOnes) {
        Result.High = GetAllOnes();
      } else if (ReuseLowForHigh) {
        Result.High = Result.Low;
      } else {
        Result.High = Single128Bit4ByteVectorShuffle(Src.High, Selector);
      }
    }
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VHADDP(OpcodeArgs, IROps IROp, IR::OpSize ElementSize) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromSrc(Op), ElementSize, [&](IR::OpSize ElementSize, Ref Src1, Ref Src2) {
    DeriveOp(Res, IROp, _VFAddP(OpSize::i128Bit, ElementSize, Src1, Src2));
    return Res;
  });
}

void OpDispatchBuilder::AVX128_VPHADDSW(OpcodeArgs) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromDst(Op), OpSize::i16Bit,
                          [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) { return PHADDSOpImpl(OpSize::i128Bit, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_VPMADDUBSW(OpcodeArgs) {
  const bool Is256Bit = OpSizeFromDst(Op) == OpSize::i256Bit;
  auto QueryZero = [this, Is256Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<bool, bool> {
    if (!Operand.IsGPR()) {
      return {false, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {((RegCache.VectorZeroValid >> XMM) & 1U) != 0, Is256Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0};
  };

  const auto [S1LowZero, S1HighZero] = QueryZero(Op->Src[0]);
  const auto [S2LowZero, S2HighZero] = QueryZero(Op->Src[1]);
  const bool LowZero = S1LowZero || S2LowZero;
  const bool HighZero = !Is256Bit || S1HighZero || S2HighZero;

  CheckPMADDUBSWCoefficients(Op, Op->Src[1], Is256Bit);

  if (LowZero || (Is256Bit && HighZero)) {
    RefPair Src1 {};
    if (Op->Src[0].IsGPR()) {
      const uint32_t XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      Src1.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src1.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, Is256Bit);
    }
    RefPair Src2 {};
    if (Op->Src[1].IsGPR()) {
      const uint32_t XMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
      Src2.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src2.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, Is256Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    RefPair Result {
      .Low = LowZero ? Zero : PMADDUBSWOpImpl(OpSize::i128Bit, Src1.Low, Src2.Low, VectorOperandIndex(Op->Src[0]), VectorOperandIndex(Op->Src[1])),
      .High = HighZero ? Zero :
                         PMADDUBSWOpImpl(OpSize::i128Bit, Src1.High, Src2.High, VectorOperandIndex(Op->Src[0], true),
                                         VectorOperandIndex(Op->Src[1], true)),
    };
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    if (!LowZero) {
      SetProductSum(Op->Dest, false);
    }
    if (Is256Bit && !HighZero) {
      SetProductSum(Op->Dest, true);
    }
    return;
  }

  AVX128_VectorBinaryPartsImpl(Op, [this](Ref Src1, Ref Src2, int32_t Src1Index, int32_t Src2Index) {
    return PMADDUBSWOpImpl(OpSize::i128Bit, Src1, Src2, Src1Index, Src2Index);
  });
  SetProductSum(Op->Dest, false);
  if (Is256Bit) {
    SetProductSum(Op->Dest, true);
  }
}

void OpDispatchBuilder::AVX128_VPMADDWD(OpcodeArgs) {
  const bool Is256Bit = OpSizeFromDst(Op) == OpSize::i256Bit;
  auto QueryZero = [this, Is256Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<bool, bool> {
    if (!Operand.IsGPR()) {
      return {false, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {((RegCache.VectorZeroValid >> XMM) & 1U) != 0, Is256Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0};
  };

  const auto [S1LowZero, S1HighZero] = QueryZero(Op->Src[0]);
  const auto [S2LowZero, S2HighZero] = QueryZero(Op->Src[1]);
  const bool LowZero = S1LowZero || S2LowZero;
  const bool HighZero = !Is256Bit || S1HighZero || S2HighZero;

  if (LowZero && HighZero) {
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, Is256Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  RefPair DotProduct {};
  if (PMADDWDAsDotProduct(Op, Op->Src[0], Op->Src[1], Is256Bit, &DotProduct) ||
      PMADDWDAsDotProduct(Op, Op->Src[1], Op->Src[0], Is256Bit, &DotProduct)) {
    if (!Is256Bit) {
      DotProduct.High = LoadZeroVector(OpSize::i128Bit);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, DotProduct);
    return;
  }

  if (LowZero || (Is256Bit && HighZero)) {
    RefPair Src1 {};
    if (Op->Src[0].IsGPR()) {
      const uint32_t XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      Src1.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src1.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, Is256Bit);
    }
    RefPair Src2 {};
    if (Op->Src[1].IsGPR()) {
      const uint32_t XMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
      Src2.Low = !LowZero ? AVX128_LoadXMMRegister(XMM, false) : nullptr;
      Src2.High = !HighZero ? AVX128_LoadXMMRegister(XMM, true) : nullptr;
    } else {
      Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, Is256Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    RefPair Result {
      .Low = LowZero ? Zero : PMADDWDOpImpl(OpSize::i128Bit, Src1.Low, Src2.Low),
      .High = HighZero ? Zero : PMADDWDOpImpl(OpSize::i128Bit, Src1.High, Src2.High),
    };
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  AVX128_VectorBinaryImpl(Op, OpSizeFromDst(Op), OpSize::i128Bit,
                          [this](IR::OpSize _ElementSize, Ref Src1, Ref Src2) { return PMADDWDOpImpl(OpSize::i128Bit, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_VPDPImpl(OpcodeArgs, std::function<Ref(Ref Acc, Ref Src1, Ref Src2)> Helper) {
  const auto Size = OpSizeFromDst(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;

  auto QueryZero = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<bool, bool> {
    if (!Operand.IsGPR()) {
      return {false, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {((RegCache.VectorZeroValid >> XMM) & 1U) != 0, !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0};
  };

  const auto [S1LowZero, S1HighZero] = QueryZero(Op->Src[0]);
  const auto [S2LowZero, S2HighZero] = QueryZero(Op->Src[1]);
  const bool LowZero = S1LowZero || S2LowZero;
  const bool HighZero = Is128Bit || S1HighZero || S2HighZero;

  if (LowZero && HighZero) {
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    if (!Is128Bit) {
      return;
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
    return;
  }

  auto LoadOptional = [this, Op, Is128Bit](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!Operand.IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, !Is128Bit);
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {
      .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
      .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
    };
  };

  const bool NeedLow = !LowZero;
  const bool NeedHigh = !Is128Bit && !HighZero;
  auto Acc = LoadOptional(Op->Dest, NeedLow, NeedHigh);
  auto Src1 = LoadOptional(Op->Src[0], NeedLow, NeedHigh);
  auto Src2 = LoadOptional(Op->Src[1], NeedLow, NeedHigh);

  RefPair Result {};
  if (NeedLow) {
    Result.Low = Helper(Acc.Low, Src1.Low, Src2.Low);
  }
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else if (NeedHigh) {
    Result.High = Helper(Acc.High, Src1.High, Src2.High);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPDPBUSD(OpcodeArgs, bool Saturating) {
  if (!CTX->HostFeatures.SupportsI8MM && CTX->HostFeatures.SupportsDotProd && OpSizeFromDst(Op) == OpSize::i256Bit) {
    auto QueryZero = [this](const X86Tables::DecodedOperand& Operand) -> std::pair<bool, bool> {
      if (!Operand.IsGPR()) {
        return {false, false};
      }
      const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return {((RegCache.VectorZeroValid >> XMM) & 1U) != 0, ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0};
    };
    const auto [S1LowZero, S1HighZero] = QueryZero(Op->Src[0]);
    const auto [S2LowZero, S2HighZero] = QueryZero(Op->Src[1]);
    const bool LowZero = S1LowZero || S2LowZero;
    const bool HighZero = S1HighZero || S2HighZero;

    if (LowZero && HighZero) {
      if (!Op->Src[1].IsGPR()) {
        (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, true);
      }
      return;
    }

    auto LoadOptional = [this, Op](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
      if (!Operand.IsGPR()) {
        return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, true);
      }
      const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return {
        .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
        .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
      };
    };

    const bool NeedLow = !LowZero;
    const bool NeedHigh = !HighZero;
    auto Acc = LoadOptional(Op->Dest, NeedLow, NeedHigh);
    auto Src1 = LoadOptional(Op->Src[0], NeedLow, NeedHigh);
    auto Src2 = LoadOptional(Op->Src[1], NeedLow, NeedHigh);

    Ref SignFlip = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x80);

    if (Saturating) {
      // Hoist only the 0x80 sign-flip vector: sdot(0, s2, -128) followed by neg computes
      // +128 * sum(s2) (bounded by +-65536, overflow-free), avoiding a second bias constant
      // and replacing two sdot ops with faster single-cycle negs before sqadd.
      auto DotSatHalf = [&](Ref AccHalf, Ref S1, Ref S2) -> Ref {
        Ref S1Signed = _VXor(OpSize::i128Bit, S1, SignFlip);
        Ref NegCorr = _VSDot(OpSize::i128Bit, LoadUncachedZeroVector(OpSize::i128Bit), S2, SignFlip);
        Ref PosCorr = _VNeg(OpSize::i128Bit, OpSize::i32Bit, NegCorr);
        Ref Dot = _VSDot(OpSize::i128Bit, PosCorr, S1Signed, S2);
        return _VSQAdd(OpSize::i128Bit, OpSize::i32Bit, AccHalf, Dot);
      };

      RefPair Result {};
      if (NeedLow) {
        Result.Low = DotSatHalf(Acc.Low, Src1.Low, Src2.Low);
      }
      if (NeedHigh) {
        Result.High = DotSatHalf(Acc.High, Src1.High, Src2.High);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }

    // Hoist the 0x80 sign-flip and 0x40 bias vectors once across both 128-bit halves.
    Ref SixtyFour = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x40);
    auto DotHalf = [&](Ref AccHalf, Ref S1, Ref S2) -> Ref {
      Ref S1Signed = _VXor(OpSize::i128Bit, S1, SignFlip);
      Ref Dot = _VSDot(OpSize::i128Bit, AccHalf, S2, SixtyFour);
      Dot = _VSDot(OpSize::i128Bit, Dot, S2, SixtyFour);
      return _VSDot(OpSize::i128Bit, Dot, S1Signed, S2);
    };

    RefPair Result {};
    if (NeedLow) {
      Result.Low = DotHalf(Acc.Low, Src1.Low, Src2.Low);
    }
    if (NeedHigh) {
      Result.High = DotHalf(Acc.High, Src1.High, Src2.High);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    return;
  }

  if (Saturating && !CTX->HostFeatures.SupportsI8MM && !CTX->HostFeatures.SupportsDotProd && !CTX->HostFeatures.SupportsSVE128()) {
    // Direct low/high widening via UXTL/SXTL + UXTL2/SXTL2 avoids two UZP pre-shuffles and lets
    // low and high byte-pair chains execute in parallel before one ADDP + SQADD.
    AVX128_VPDPImpl(Op, [this](Ref Acc, Ref Src1, Ref Src2) {
      Ref LowProd =
        _VMul(OpSize::i128Bit, OpSize::i16Bit, _VUXTL(OpSize::i128Bit, OpSize::i8Bit, Src1), _VSXTL(OpSize::i128Bit, OpSize::i8Bit, Src2));
      Ref LowSum = _VSAddLP(OpSize::i128Bit, OpSize::i16Bit, LowProd);
      Ref HighProd =
        _VMul(OpSize::i128Bit, OpSize::i16Bit, _VUXTL2(OpSize::i128Bit, OpSize::i8Bit, Src1), _VSXTL2(OpSize::i128Bit, OpSize::i8Bit, Src2));
      Ref HighSum = _VSAddLP(OpSize::i128Bit, OpSize::i16Bit, HighProd);
      Ref DotProduct = _VAddP(OpSize::i128Bit, OpSize::i32Bit, LowSum, HighSum);
      return _VSQAdd(OpSize::i128Bit, OpSize::i32Bit, Acc, DotProduct);
    });
    return;
  }

  AVX128_VPDPImpl(Op,
                  [this, Saturating](Ref Acc, Ref Src1, Ref Src2) { return VPDPBUSDOpImpl(OpSize::i128Bit, Acc, Src1, Src2, Saturating); });
}

void OpDispatchBuilder::AVX128_VPDPWSSD(OpcodeArgs, bool Saturating) {
  AVX128_VPDPImpl(Op,
                  [this, Saturating](Ref Acc, Ref Src1, Ref Src2) { return VPDPWSSDOpImpl(OpSize::i128Bit, Acc, Src1, Src2, Saturating); });
}

void OpDispatchBuilder::AVX128_VBLEND(OpcodeArgs, IR::OpSize ElementSize) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128Bit = SrcSize == OpSize::i128Bit;
  const uint64_t Selector = Op->Src[2].Literal();

  // Self-operand blend always yields the source register.
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
      if (!Is128Bit) {
        return;
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
      return;
    }
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    if (Is128Bit) {
      Src.High = LoadZeroVector(OpSize::i128Bit);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
    return;
  }

  ///< High Selector shift depends on element size:
  /// i16Bit: Reuses same bits, no shift
  /// i32Bit: Shift by 4
  /// i64Bit: Shift by 2
  const uint64_t SelectorShift = ElementSize == OpSize::i64Bit ? 2 : ElementSize == OpSize::i32Bit ? 4 : 0;
  const uint8_t LaneMask = ElementSize == OpSize::i64Bit ? 0b11U : ElementSize == OpSize::i32Bit ? 0b1111U : 0xFFU;
  const uint8_t LowSel = static_cast<uint8_t>(Selector & LaneMask);
  const uint8_t HighSel = static_cast<uint8_t>((Selector >> SelectorShift) & LaneMask);

  const bool DestIsSrc1 = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  const bool DestIsSrc2 = Op->Dest.IsGPR() && Op->Src[1].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::tuple<HalfKnown, HalfKnown, bool> {
    if (!Operand.IsGPR()) {
      return {{}, {}, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    return {Low, High, SameHalves};
  };

  const auto [S1Low, S1High, S1Same] = QueryKnown(Op->Src[0]);
  const auto [S2Low, S2High, S2Same] = QueryKnown(Op->Src[1]);
  const bool LowBothZero = S1Low.Zero && S2Low.Zero;
  const bool LowBothAllOnes = S1Low.AllOnes && S2Low.AllOnes;
  const bool LowBothConst = LowBothZero || LowBothAllOnes;
  const bool HighBothZero = !Is128Bit && S1High.Zero && S2High.Zero;
  const bool HighBothAllOnes = !Is128Bit && S1High.AllOnes && S2High.AllOnes;
  const bool HighBothConst = HighBothZero || HighBothAllOnes;

  const bool KeepLow = (LowSel == 0 && DestIsSrc1) || (LowSel == LaneMask && DestIsSrc2) || (LowBothConst && (DestIsSrc1 || DestIsSrc2));
  const bool KeepHigh =
    !Is128Bit && ((HighSel == 0 && DestIsSrc1) || (HighSel == LaneMask && DestIsSrc2) || (HighBothConst && (DestIsSrc1 || DestIsSrc2)));
  const bool ReuseLowForHigh = !Is128Bit && LowSel == HighSel && S1Same && S2Same && !KeepLow && !KeepHigh && !LowBothConst && !HighBothConst;

  const bool NeedSrc1Low = !Op->Src[0].IsGPR() || (!LowBothConst && LowSel != LaneMask && !KeepLow && !S1Low.Zero);
  const bool NeedSrc1High =
    !Is128Bit && (!Op->Src[0].IsGPR() || (!ReuseLowForHigh && !HighBothConst && HighSel != LaneMask && !KeepHigh && !S1High.Zero));
  const bool NeedSrc2Low = !Op->Src[1].IsGPR() || (!LowBothConst && LowSel != 0 && !KeepLow && !S2Low.Zero);
  const bool NeedSrc2High =
    !Is128Bit && (!Op->Src[1].IsGPR() || (!ReuseLowForHigh && !HighBothConst && HighSel != 0 && !KeepHigh && !S2High.Zero));

  auto LoadBlendSource = [&](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!NeedLow && !NeedHigh) {
      return {};
    }
    if (Operand.IsGPR()) {
      const auto XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return {
        .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
        .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
      };
    }
    return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, NeedHigh);
  };

  auto Src1 = LoadBlendSource(Op->Src[0], NeedSrc1Low, NeedSrc1High);
  auto Src2 = LoadBlendSource(Op->Src[1], NeedSrc2Low, NeedSrc2High);

  if (KeepLow && KeepHigh) {
    return;
  }

  RefPair Result {};

  // A zero input turns a destructive three-input blend into AND or BIC.
  auto BlendMasked = [this](Ref A, Ref B, HalfKnown KnownA, HalfKnown KnownB, Ref Mask) -> Ref {
    if (KnownA.Zero) {
      return _VAnd(OpSize::i128Bit, B, Mask);
    }
    if (KnownB.Zero) {
      return _VAndn(OpSize::i128Bit, A, Mask);
    }
    return _VBlendMask(OpSize::i128Bit, A, B, Mask);
  };

  if (!Is128Bit && ElementSize == OpSize::i32Bit && !LowBothConst && !HighBothConst) {
    if ((LowSel == 0b0110 && HighSel == 0b1001) || (LowSel == 0b1001 && HighSel == 0b0110)) {
      // Share one NAMED_VECTOR_BLENDPS_0110B constant across both halves by swapping operands on the 0b1001 half.
      Ref Mask = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_BLENDPS_0110B);
      Result.High = HighSel == 0b0110 ? BlendMasked(Src1.High, Src2.High, S1High, S2High, Mask) :
                                        BlendMasked(Src2.High, Src1.High, S2High, S1High, Mask);
      Result.Low = LowSel == 0b0110 ? BlendMasked(Src1.Low, Src2.Low, S1Low, S2Low, Mask) : BlendMasked(Src2.Low, Src1.Low, S2Low, S1Low, Mask);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
    if ((LowSel == 0b0101 || LowSel == 0b1010) && (HighSel == 0b0101 || HighSel == 0b1010)) {
      // Share one zero-memory movi.2d mask across both halves instead of two rev64+trn2 pairs.
      const uint8_t ByteMask = LowSel == 0b0101 ? 0b0000'1111U : 0b1111'0000U;
      Ref Mask = _VectorImm(OpSize::i128Bit, OpSize::i64Bit, ByteMask, 0, true);
      Result.Low = BlendMasked(Src1.Low, Src2.Low, S1Low, S2Low, Mask);
      Result.High = ReuseLowForHigh ? Result.Low :
                                      (HighSel == LowSel ? BlendMasked(Src1.High, Src2.High, S1High, S2High, Mask) :
                                                           BlendMasked(Src2.High, Src1.High, S2High, S1High, Mask));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }

  if (ElementSize == OpSize::i16Bit && !LowBothConst && !HighBothConst && LowSel != 0x00 && LowSel != 0xFF && (LowSel & 0xFU) == (LowSel >> 4)) {
    const bool HasTwoInsnRegPath = LowSel == 0x33 || LowSel == 0x55 || LowSel == 0xAA || LowSel == 0xCC;
    const bool LowZeroFast = S1Low.Zero != S2Low.Zero;
    if (!Is128Bit || !HasTwoInsnRegPath || LowZeroFast) {
      // Periodic 4-word vpblendw masks fit directly in a single movi.2d immediate, eliminating
      // indexed constant memory loads and beating two rev+trn2 pairs on 256-bit blends (and
      // beating movi 0 + rev + trn2 on 128-bit when one operand is known zero).
      const uint8_t ByteMask = ((LowSel & 0b0001) ? 0b0000'0011U : 0U) | ((LowSel & 0b0010) ? 0b0000'1100U : 0U) |
                               ((LowSel & 0b0100) ? 0b0011'0000U : 0U) | ((LowSel & 0b1000) ? 0b1100'0000U : 0U);
      Ref Mask = _VectorImm(OpSize::i128Bit, OpSize::i64Bit, ByteMask, 0, true);
      Result.Low = BlendMasked(Src1.Low, Src2.Low, S1Low, S2Low, Mask);
      Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) :
                               (ReuseLowForHigh ? Result.Low : BlendMasked(Src1.High, Src2.High, S1High, S2High, Mask));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
      return;
    }
  }

  Ref ZeroVec {};
  auto GetZero = [&]() {
    if (!ZeroVec) {
      ZeroVec = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVec;
  };
  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  auto EmitBlendHalf = [&](Ref A, Ref B, HalfKnown KnownA, HalfKnown KnownB, uint8_t Sel) -> Ref {
    if (KnownA.Zero != KnownB.Zero) {
      Ref Active = KnownA.Zero ? B : A;
      const uint8_t ActiveMask = KnownA.Zero ? Sel : static_cast<uint8_t>((~Sel) & LaneMask);
      if (ActiveMask == 0) {
        return GetZero();
      }
      if (ActiveMask == LaneMask) {
        return Active;
      }

      if (ElementSize == OpSize::i64Bit) {
        return ActiveMask == 0b01U ? _VMov(OpSize::i64Bit, Active) : _VTrn2(OpSize::i128Bit, OpSize::i64Bit, GetZero(), Active);
      }
      if (ElementSize == OpSize::i32Bit) {
        switch (ActiveMask) {
        case 0b0011U: return _VMov(OpSize::i64Bit, Active);
        case 0b1100U: return _VTrn2(OpSize::i128Bit, OpSize::i64Bit, GetZero(), Active);
        case 0b0001U: return _VDupElement(OpSize::i32Bit, OpSize::i32Bit, Active, 0);
        case 0b1110U:
        case 0b1101U:
        case 0b1011U:
        case 0b0111U: {
          const uint8_t ZeroLane = static_cast<uint8_t>(std::countr_zero(static_cast<uint8_t>((~ActiveMask) & 0xFU)));
          return _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, ZeroLane, Active, _InlineConstant(0));
        }
        case 0b0101U:
        case 0b1010U: {
          const uint8_t ByteMask = ActiveMask == 0b0101U ? 0b0000'1111U : 0b1111'0000U;
          return _VAnd(OpSize::i128Bit, Active, _VectorImm(OpSize::i128Bit, OpSize::i64Bit, ByteMask, 0, true));
        }
        case 0b0110U:
        case 0b1001U: {
          Ref Mask = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_BLENDPS_0110B);
          return ActiveMask == 0b0110U ? _VAnd(OpSize::i128Bit, Active, Mask) : _VAndn(OpSize::i128Bit, Active, Mask);
        }
        default: break;
        }
      } else {
        // OpSize::i16Bit
        if (ActiveMask == 0x0FU) {
          return _VMov(OpSize::i64Bit, Active);
        }
        if (ActiveMask == 0xF0U) {
          return _VTrn2(OpSize::i128Bit, OpSize::i64Bit, GetZero(), Active);
        }
        if (ActiveMask == 0x01U) {
          return _VDupElement(OpSize::i16Bit, OpSize::i16Bit, Active, 0);
        }
        if (ActiveMask == 0x03U) {
          return _VDupElement(OpSize::i32Bit, OpSize::i32Bit, Active, 0);
        }
        const uint8_t ZeroBits = static_cast<uint8_t>((~ActiveMask) & 0xFFU);
        if (std::has_single_bit(ZeroBits)) {
          return _VInsGPR(OpSize::i128Bit, OpSize::i16Bit, static_cast<uint8_t>(std::countr_zero(ZeroBits)), Active, _InlineConstant(0));
        }
        if (ZeroBits == 0x03U || ZeroBits == 0x0CU || ZeroBits == 0x30U || ZeroBits == 0xC0U) {
          return _VInsGPR(OpSize::i128Bit, OpSize::i32Bit, static_cast<uint8_t>(std::countr_zero(ZeroBits) / 2), Active, _InlineConstant(0));
        }
        if (!std::has_single_bit(ActiveMask) && ActiveMask != 0x0CU && ActiveMask != 0x30U && ActiveMask != 0xC0U) {
          Ref Mask = LoadAndCacheIndexedNamedVectorConstant(OpSize::i128Bit,
                                                            FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PBLENDW, Sel * 16);
          return BlendMasked(A, B, KnownA, KnownB, Mask);
        }
      }
    }
    return VectorBlendImpl(OpSize::i128Bit, ElementSize, KnownA.Zero ? GetZero() : A, KnownB.Zero ? GetZero() : B, Sel);
  };

  if (!KeepLow) {
    if (LowBothZero) {
      Result.Low = GetZero();
    } else if (LowBothAllOnes) {
      Result.Low = GetAllOnes();
    } else {
      Result.Low = EmitBlendHalf(Src1.Low, Src2.Low, S1Low, S2Low, LowSel);
    }
  }

  if (Is128Bit) {
    Result.High = GetZero();
  } else if (!KeepHigh) {
    if (HighBothZero) {
      Result.High = GetZero();
    } else if (HighBothAllOnes) {
      Result.High = GetAllOnes();
    } else if (ReuseLowForHigh) {
      Result.High = Result.Low;
    } else {
      Result.High = EmitBlendHalf(Src1.High, Src2.High, S1High, S2High, HighSel);
    }
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VHSUBP(OpcodeArgs, IR::OpSize ElementSize) {
  AVX128_VectorBinaryImpl(Op, OpSizeFromDst(Op), ElementSize,
                          [&](IR::OpSize, Ref Src1, Ref Src2) { return HSUBPOpImpl(OpSize::i128Bit, ElementSize, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_VPSHUFB(OpcodeArgs) {
  const auto Is128Bit = OpSizeFromDst(Op) == OpSize::i128Bit;

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::tuple<HalfKnown, HalfKnown, bool> {
    if (!Operand.IsGPR()) {
      return {{}, {}, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    return {Low, High, SameHalves};
  };

  const auto [S1Low, S1High, S1Same] = QueryKnown(Op->Src[0]);
  const auto [S2Low, S2High, S2Same] = QueryKnown(Op->Src[1]);

  enum class ShufFold : uint8_t { None, Zero, DupByte0 };
  auto Classify = [](HalfKnown Data, HalfKnown Mask) -> ShufFold {
    if (Data.Zero || Mask.AllOnes) {
      return ShufFold::Zero;
    }
    if (Mask.Zero) {
      return ShufFold::DupByte0;
    }
    return ShufFold::None;
  };

  const ShufFold LowFold = Classify(S1Low, S2Low);
  const ShufFold HighFold = Is128Bit ? ShufFold::Zero : Classify(S1High, S2High);
  const bool ReuseLowForHigh = !Is128Bit && LowFold == HighFold && S1Same && S2Same;

  // Preserve memory fault semantics whenever Src2 is memory.
  const bool NeedS1Low = LowFold != ShufFold::Zero;
  const bool NeedS1High = !Is128Bit && !ReuseLowForHigh && HighFold != ShufFold::Zero;
  const bool NeedS2Low = !Op->Src[1].IsGPR() || LowFold == ShufFold::None;
  const bool NeedS2High = !Is128Bit && (!Op->Src[1].IsGPR() || (!ReuseLowForHigh && HighFold == ShufFold::None));

  auto LoadOptional = [this, Op, Is128Bit](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!Operand.IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, !Is128Bit);
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {
      .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
      .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
    };
  };

  auto Src1 = LoadOptional(Op->Src[0], NeedS1Low, NeedS1High);
  auto Src2 = LoadOptional(Op->Src[1], NeedS2Low, NeedS2High);

  Ref MaskVector {};
  if (LowFold == ShufFold::None || (!Is128Bit && !ReuseLowForHigh && HighFold == ShufFold::None)) {
    MaskVector = GeneratePSHUFBMask(OpSize::i128Bit);
  }

  auto EmitHalf = [&](ShufFold Fold, Ref Data, Ref Mask) -> Ref {
    switch (Fold) {
    case ShufFold::Zero: return LoadZeroVector(OpSize::i128Bit);
    case ShufFold::DupByte0: return _VDupElement(OpSize::i128Bit, OpSize::i8Bit, Data, 0);
    case ShufFold::None: return PSHUFBOpImpl(OpSize::i128Bit, Data, Mask, MaskVector);
    }
    return nullptr;
  };

  RefPair Result {};
  Result.Low = EmitHalf(LowFold, Src1.Low, Src2.Low);
  Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : (ReuseLowForHigh ? Result.Low : EmitHalf(HighFold, Src1.High, Src2.High));
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPSADBW(OpcodeArgs) {
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    // |x - x| == 0 unconditionally for every byte lane.
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  AVX128_VectorBinaryImpl(Op, OpSizeFromDst(Op), OpSize::i8Bit,
                          [this](IR::OpSize, Ref Src1, Ref Src2) { return PSADBWOpImpl(OpSize::i128Bit, Src1, Src2); });
}

void OpDispatchBuilder::AVX128_VMPSADBW(OpcodeArgs) {
  const auto SrcSize = GetSrcSize(Op);
  const auto Is128Bit = SrcSize == Core::CPUState::XMM_SSE_REG_SIZE;
  const uint64_t Selector = Op->Src[2].Literal();

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);

  RefPair Result {};
  Result.Low = MPSADBWOpImpl(OpSize::i128Bit, Src1.Low, Src2.Low, Selector);

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = MPSADBWOpImpl(OpSize::i128Bit, Src1.High, Src2.High, Selector >> 3);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPALIGNR(OpcodeArgs) {
  const auto Index = Op->Src[2].Literal();
  const auto Size = OpSizeFromDst(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;

  if (Index >= 32) {
    // Preserve memory fault semantics if Src2 is memory; otherwise avoid loading unused upper lanes.
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  if (Index == 0 && Op->Dest.IsGPR() && Op->Src[1].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    if (!Is128Bit) {
      return;
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
    return;
  }

  if (Index == 16 && Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    if (!Op->Src[1].IsGPR()) {
      (void)AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit);
    }
    if (!Is128Bit) {
      return;
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
    return;
  }

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::tuple<HalfKnown, HalfKnown, bool> {
    if (!Operand.IsGPR()) {
      return {{}, {}, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    return {Low, High, SameHalves};
  };

  const auto [S1Low, S1High, S1Same] = QueryKnown(Op->Src[0]);
  const auto [S2Low, S2High, S2Same] = QueryKnown(Op->Src[1]);

  const bool ReuseLowForHigh = !Is128Bit && ((Index == 0 && S2Same) || (Index >= 16 && S1Same) || (Index > 0 && Index < 16 && S1Same && S2Same));

  auto HalfResultConst = [Index](HalfKnown K1, HalfKnown K2) -> std::pair<bool, bool> {
    if (Index == 0) {
      return {K2.Zero, K2.AllOnes};
    }
    if (Index == 16) {
      return {K1.Zero, K1.AllOnes};
    }
    if (Index > 16) {
      return {K1.Zero, false};
    }
    return {K1.Zero && K2.Zero, K1.AllOnes && K2.AllOnes};
  };
  const auto [LowOutZero, LowOutAllOnes] = HalfResultConst(S1Low, S2Low);
  const auto [HighOutZero, HighOutAllOnes] = Is128Bit ? std::pair {true, false} : HalfResultConst(S1High, S2High);
  const bool LowConst = LowOutZero || LowOutAllOnes;
  const bool HighConst = HighOutZero || HighOutAllOnes;

  const bool NeedS1Low = !Op->Src[0].IsGPR() || (!LowConst && Index > 0 && !S1Low.Zero);
  const bool NeedS1High = !Is128Bit && (!Op->Src[0].IsGPR() || (!ReuseLowForHigh && !HighConst && Index > 0 && !S1High.Zero));
  const bool NeedS2Low = !Op->Src[1].IsGPR() || (!LowConst && Index < 16 && !S2Low.Zero);
  const bool NeedS2High = !Is128Bit && (!Op->Src[1].IsGPR() || (!ReuseLowForHigh && !HighConst && Index < 16 && !S2High.Zero));

  auto LoadOptional = [this, Op, Is128Bit](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!NeedLow && !NeedHigh) {
      return {};
    }
    if (!Operand.IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, !Is128Bit);
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {
      .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
      .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
    };
  };

  RefPair Src1 = LoadOptional(Op->Src[0], NeedS1Low, NeedS1High);
  RefPair Src2 = LoadOptional(Op->Src[1], NeedS2Low, NeedS2High);

  Ref ZeroVec {};
  auto GetZero = [&]() {
    if (!ZeroVec) {
      ZeroVec = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVec;
  };
  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  auto AlignLane = [&, Index](Ref LowSrc, Ref HighSrc, HalfKnown K1, HalfKnown K2) -> Ref {
    const auto [OutZero, OutAllOnes] = HalfResultConst(K1, K2);
    if (OutZero) {
      return GetZero();
    }
    if (OutAllOnes) {
      return GetAllOnes();
    }
    if (Index == 0) {
      return HighSrc;
    }
    if (Index == 16) {
      return LowSrc;
    }
    if (Index > 16) {
      if (Index == 24 || Index == 28 || Index == 30 || Index == 31) {
        return _VExtr(OpSize::i128Bit, OpSize::i8Bit, LowSrc, LowSrc, Index);
      }
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, GetZero(), LowSrc, Index - 16);
    }
    if (K1.Zero && (Index == 8 || Index == 12 || Index == 14 || Index == 15)) {
      return _VExtr(OpSize::i128Bit, OpSize::i8Bit, HighSrc, HighSrc, 16 + Index);
    }
    Ref Upper = K1.Zero ? GetZero() : LowSrc;
    Ref Lower = K2.Zero ? GetZero() : HighSrc;
    return _VExtr(OpSize::i128Bit, OpSize::i8Bit, Upper, Lower, Index);
  };

  RefPair Result {};
  Result.Low = AlignLane(Src1.Low, Src2.Low, S1Low, S2Low);
  Result.High = Is128Bit ? GetZero() : (ReuseLowForHigh ? Result.Low : AlignLane(Src1.High, Src2.High, S1High, S2High));
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VMASKMOVImpl(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstSize, bool IsStore,
                                            const X86Tables::DecodedOperand& MaskOp, const X86Tables::DecodedOperand& DataOp) {
  const auto Is128Bit = DstSize == OpSize::i128Bit;

  bool SkipLow = false;
  bool SkipHigh = Is128Bit;
  bool AllOnesLow = false;
  bool AllOnesHigh = false;
  if (MaskOp.IsGPR()) {
    const uint32_t MaskXMM = MaskOp.Data.GPR.GPR - X86State::REG_XMM_0;
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + MaskXMM)) & 1ULL) != 0;
    SkipLow = ((RegCache.VectorZeroValid >> MaskXMM) & 1U) != 0;
    SkipHigh = Is128Bit || ((RegCache.VectorZeroValid >> (16U + MaskXMM)) & 1U) != 0;
    AllOnesLow = ((RegCache.VectorAllOnesValid >> MaskXMM) & 1U) != 0;
    AllOnesHigh = HighCached && ((RegCache.VectorAllOnesValid >> (16U + MaskXMM)) & 1U) != 0;
  }

  RefPair Mask {};
  const bool NeedMaskLow = !SkipLow && !AllOnesLow;
  const bool NeedMaskHigh = !SkipHigh && !AllOnesHigh;
  if (NeedMaskLow || NeedMaskHigh) {
    if (MaskOp.IsGPR()) {
      const uint32_t MaskXMM = MaskOp.Data.GPR.GPR - X86State::REG_XMM_0;
      if (NeedMaskLow) {
        Mask.Low = AVX128_LoadXMMRegister(MaskXMM, false);
        SkipLow = IsVectorKnownZero(Mask.Low);
        AllOnesLow = !SkipLow && IsVectorKnownAllOnes(Mask.Low);
      }
      if (NeedMaskHigh) {
        Mask.High = AVX128_LoadXMMRegister(MaskXMM, true);
        SkipHigh = IsVectorKnownZero(Mask.High);
        AllOnesHigh = !SkipHigh && IsVectorKnownAllOnes(Mask.High);
      }
    } else {
      Mask = AVX128_LoadSource_WithOpSize(Op, MaskOp, Op->Flags, !Is128Bit);
      SkipLow = IsVectorKnownZero(Mask.Low);
      AllOnesLow = !SkipLow && IsVectorKnownAllOnes(Mask.Low);
      SkipHigh = Is128Bit || IsVectorKnownZero(Mask.High);
      AllOnesHigh = !SkipHigh && IsVectorKnownAllOnes(Mask.High);
    }
  }

  // A masked-off lane must never touch memory. An XMM write to the mask,
  // for example, disables the entire high half of a subsequent YMM access.
  if (SkipLow && SkipHigh) {
    if (!IsStore) {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, {.Low = Zero, .High = Zero});
    }
    return;
  }

  // When every active half has an all-ones mask, lower directly to unmasked vector load/store
  // (single ldr/str or ldp/stp without masked runtime branches).
  if (AllOnesLow && (Is128Bit || AllOnesHigh)) {
    if (IsStore) {
      auto Data = AVX128_LoadSource_WithOpSize(Op, DataOp, Op->Flags, !Is128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Data);
    } else {
      auto Result = AVX128_LoadSource_WithOpSize(Op, DataOp, Op->Flags, !Is128Bit);
      if (Is128Bit) {
        Result.High = LoadZeroVector(OpSize::i128Bit);
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    }
    return;
  }

  if ((AllOnesLow && SkipHigh) || (SkipLow && AllOnesHigh)) {
    AddressMode A = DecodeAddress(Op, IsStore ? Op->Dest : DataOp, MemoryAccessType::DEFAULT, !IsStore);
    if (SkipLow) {
      A.Offset += 16;
    }
    if (IsStore) {
      Ref HalfData {};
      if (DataOp.IsGPR()) {
        HalfData = AVX128_LoadXMMRegister(DataOp.Data.GPR.GPR - X86State::REG_XMM_0, SkipLow);
      } else {
        auto Data = AVX128_LoadSource_WithOpSize(Op, DataOp, Op->Flags, SkipLow);
        HalfData = SkipLow ? Data.High : Data.Low;
      }
      _StoreMemFPRAutoTSO(OpSize::i128Bit, A, HalfData, OpSize::i8Bit);
    } else {
      Ref Loaded = _LoadMemFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit);
      // Materialize zero only after the potentially faulting load.
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      RefPair Result = SkipLow ? RefPair {.Low = Zero, .High = Loaded} : RefPair {.Low = Loaded, .High = Zero};
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    }
    return;
  }

  const bool DynamicLow = !SkipLow && !AllOnesLow;
  const bool DynamicHigh = !SkipHigh && !AllOnesHigh;
  const bool UsePair = DynamicLow && DynamicHigh && !CTX->HostFeatures.SupportsSVE();

  if (IsStore) {
    RefPair Data {};
    if (DataOp.IsGPR()) {
      const uint32_t DataXMM = DataOp.Data.GPR.GPR - X86State::REG_XMM_0;
      if (!SkipLow) {
        Data.Low = AVX128_LoadXMMRegister(DataXMM, false);
      }
      if (!SkipHigh) {
        Data.High = AVX128_LoadXMMRegister(DataXMM, true);
      }
    } else {
      Data = AVX128_LoadSource_WithOpSize(Op, DataOp, Op->Flags, !SkipHigh);
    }
    if (UsePair) {
      auto Address = MakeSegmentAddress(Op, Op->Dest, GetGPROpSize());
      _VStoreVectorMaskedPair(OpSize::i128Bit, ElementSize, Mask.Low, Mask.High, Data.Low, Data.High, Address);
    } else {
      Ref Address {};
      auto GetAddress = [&]() {
        if (!Address) {
          Address = MakeSegmentAddress(Op, Op->Dest, GetGPROpSize());
        }
        return Address;
      };
      if (AllOnesLow) {
        AddressMode A = DecodeAddress(Op, Op->Dest, MemoryAccessType::DEFAULT, false);
        _StoreMemFPRAutoTSO(OpSize::i128Bit, A, Data.Low, OpSize::i8Bit);
      } else if (DynamicLow) {
        _VStoreVectorMasked(OpSize::i128Bit, ElementSize, Mask.Low, Data.Low, GetAddress(), Invalid(), MemOffsetType::SXTX, 1);
      }
      if (AllOnesHigh) {
        AddressMode A = DecodeAddress(Op, Op->Dest, MemoryAccessType::DEFAULT, false);
        A.Offset += 16;
        _StoreMemFPRAutoTSO(OpSize::i128Bit, A, Data.High, OpSize::i8Bit);
      } else if (DynamicHigh) {
        _VStoreVectorMasked(OpSize::i128Bit, ElementSize, Mask.High, Data.High, GetAddress(), _InlineConstant(16), MemOffsetType::SXTX, 1);
      }
    }
  } else {
    RefPair Result {};
    if (UsePair) {
      auto Address = MakeSegmentAddress(Op, DataOp, GetGPROpSize());
      Result = AllocatePair(RegClass::FPR, OpSize::i128Bit);
      _VLoadVectorMaskedPair(OpSize::i128Bit, ElementSize, Mask.Low, Mask.High, Address, Result.Low, Result.High);
    } else {
      Ref Address {};
      auto GetAddress = [&]() {
        if (!Address) {
          Address = MakeSegmentAddress(Op, DataOp, GetGPROpSize());
        }
        return Address;
      };
      if (AllOnesLow) {
        AddressMode A = DecodeAddress(Op, DataOp, MemoryAccessType::DEFAULT, true);
        Result.Low = _LoadMemFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit);
      } else if (DynamicLow) {
        Result.Low = _VLoadVectorMasked(OpSize::i128Bit, ElementSize, Mask.Low, GetAddress(), Invalid(), MemOffsetType::SXTX, 1);
      }
      if (AllOnesHigh) {
        AddressMode A = DecodeAddress(Op, DataOp, MemoryAccessType::DEFAULT, true);
        A.Offset += 16;
        Result.High = _LoadMemFPRAutoTSO(OpSize::i128Bit, A, OpSize::i8Bit);
      } else if (DynamicHigh) {
        Result.High = _VLoadVectorMasked(OpSize::i128Bit, ElementSize, Mask.High, GetAddress(), _InlineConstant(16), MemOffsetType::SXTX, 1);
      }
      // Materialize zero only after the last potentially faulting load.
      if (SkipLow) {
        Result.Low = LoadZeroVector(OpSize::i128Bit);
      }
      if (SkipHigh) {
        Result.High = LoadZeroVector(OpSize::i128Bit);
      }
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
  }
}

void OpDispatchBuilder::AVX128_VPMASKMOV(OpcodeArgs, bool IsStore) {
  // VEX.W selects the element size, also in 32-bit mode where the decoded source size ignores it.
  const auto ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;
  AVX128_VMASKMOVImpl(Op, ElementSize, OpSizeFromDst(Op), IsStore, Op->Src[0], Op->Src[1]);
}

void OpDispatchBuilder::AVX128_VMASKMOV(OpcodeArgs, IR::OpSize ElementSize, bool IsStore) {
  AVX128_VMASKMOVImpl(Op, ElementSize, OpSizeFromDst(Op), IsStore, Op->Src[0], Op->Src[1]);
}

void OpDispatchBuilder::AVX128_MASKMOV(OpcodeArgs) {
  ///< This instruction only supports 128-bit.
  const auto Size = OpSizeFromSrc(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;

  auto MaskSrc = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);

  // Mask only cares about the top bit of each byte
  MaskSrc.Low = SignToByteMask(Size, MaskSrc.Low);

  // Vector that will overwrite byte elements.
  auto VectorSrc = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, !Is128Bit);

  // RDI source (DS prefix by default)
  auto MemDest = MakeSegmentAddress(X86State::REG_RDI, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX);

  Ref XMMReg = _LoadMemFPR(Size, MemDest, OpSize::i8Bit);

  // If the Mask element high bit is set then overwrite the element with the source, else keep the memory variant
  XMMReg = _VBSL(Size, MaskSrc.Low, VectorSrc.Low, XMMReg);
  _StoreMemFPR(Size, MemDest, XMMReg, OpSize::i8Bit);
}

void OpDispatchBuilder::AVX128_VectorVariableBlend(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Size = OpSizeFromSrc(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;
  const auto Src3Selector = Op->Src[2].Literal();

  // Self-operand variable blend yields Src1 regardless of mask bits.
  if (Op->Src[0].IsGPR() && Op->Src[1].IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Src[1].Data.GPR.GPR) {
    if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
      if (!Is128Bit) {
        return;
      }
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = LoadZeroVector(OpSize::i128Bit)});
      return;
    }
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
    if (Is128Bit) {
      Src.High = LoadZeroVector(OpSize::i128Bit);
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Src);
    return;
  }

  // 32-bit code has only eight registers, and the CPU ignores bit 7.
  const uint8_t MaskRegister = (Src3Selector >> 4) & (Is64BitMode ? 0b1111 : 0b111);
  const bool LowMaskZero = ((RegCache.VectorZeroValid >> MaskRegister) & 1U) != 0;
  const bool LowMaskAllOnes = ((RegCache.VectorAllOnesValid >> MaskRegister) & 1U) != 0;
  const bool HighMaskCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + MaskRegister)) & 1ULL) != 0;
  const bool HighMaskZero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + MaskRegister)) & 1U) != 0;
  const bool HighMaskAllOnes = HighMaskCached && ((RegCache.VectorAllOnesValid >> (16U + MaskRegister)) & 1U) != 0;
  const bool MaskSame = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + MaskRegister, AVXHigh0Index + MaskRegister, MaskRegister);

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::tuple<HalfKnown, HalfKnown, bool> {
    if (!Operand.IsGPR()) {
      return {{}, {}, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    return {Low, High, SameHalves};
  };

  const auto [S1Low, S1High, S1Same] = QueryKnown(Op->Src[0]);
  const auto [S2Low, S2High, S2Same] = QueryKnown(Op->Src[1]);
  const bool LowBothZero = S1Low.Zero && S2Low.Zero;
  const bool LowBothAllOnes = S1Low.AllOnes && S2Low.AllOnes;
  const bool LowBothConst = LowBothZero || LowBothAllOnes;
  const bool HighBothZero = !Is128Bit && S1High.Zero && S2High.Zero;
  const bool HighBothAllOnes = !Is128Bit && S1High.AllOnes && S2High.AllOnes;
  const bool HighBothConst = HighBothZero || HighBothAllOnes;

  const bool DestIsSrc1 = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  const bool DestIsSrc2 = Op->Dest.IsGPR() && Op->Src[1].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;
  const bool KeepLow = (LowMaskZero && DestIsSrc1) || (LowMaskAllOnes && DestIsSrc2) || (LowBothConst && (DestIsSrc1 || DestIsSrc2));
  const bool KeepHigh =
    !Is128Bit && ((HighMaskZero && DestIsSrc1) || (HighMaskAllOnes && DestIsSrc2) || (HighBothConst && (DestIsSrc1 || DestIsSrc2)));
  const bool ReuseLowForHigh = !Is128Bit && !KeepLow && !KeepHigh && !LowBothConst && !HighBothConst && !LowMaskZero && !LowMaskAllOnes &&
                               !HighMaskZero && !HighMaskAllOnes && S1Same && S2Same && MaskSame;

  const bool NeedSrc1Low = !Op->Src[0].IsGPR() || (!LowBothConst && !LowMaskAllOnes && !KeepLow);
  const bool NeedSrc1High = !Is128Bit && (!Op->Src[0].IsGPR() || (!ReuseLowForHigh && !HighBothConst && !HighMaskAllOnes && !KeepHigh));
  const bool NeedSrc2Low = !Op->Src[1].IsGPR() || (!LowBothConst && !LowMaskZero && !KeepLow);
  const bool NeedSrc2High = !Is128Bit && (!Op->Src[1].IsGPR() || (!ReuseLowForHigh && !HighBothConst && !HighMaskZero && !KeepHigh));

  auto LoadBlendSource = [&](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!NeedLow && !NeedHigh) {
      return {};
    }
    if (Operand.IsGPR()) {
      const auto XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return {
        .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
        .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
      };
    }
    return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, NeedHigh);
  };

  auto Src1 = LoadBlendSource(Op->Src[0], NeedSrc1Low, NeedSrc1High);
  auto Src2 = LoadBlendSource(Op->Src[1], NeedSrc2Low, NeedSrc2High);

  if (KeepLow && KeepHigh) {
    return;
  }

  RefPair Mask {};
  if (!KeepLow && !LowBothConst && !LowMaskZero && !LowMaskAllOnes) {
    Mask.Low = AVX128_LoadXMMRegister(MaskRegister, false);
  }
  if (!Is128Bit && !KeepHigh && !ReuseLowForHigh && !HighBothConst && !HighMaskZero && !HighMaskAllOnes) {
    Mask.High = AVX128_LoadXMMRegister(MaskRegister, true);
  }

  Ref ZeroVec {};
  auto GetZero = [&]() {
    if (!ZeroVec) {
      ZeroVec = LoadZeroVector(OpSize::i128Bit);
    }
    return ZeroVec;
  };
  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  RefPair Result {};
  if (!KeepLow) {
    if (LowBothZero) {
      Result.Low = GetZero();
    } else if (LowBothAllOnes) {
      Result.Low = GetAllOnes();
    } else if (LowMaskZero) {
      Result.Low = Src1.Low;
    } else if (LowMaskAllOnes) {
      Result.Low = Src2.Low;
    } else {
      Result.Low = EmitVariableBlend(OpSize::i128Bit, ElementSize, Mask.Low, FPR0Index + MaskRegister, Src2.Low, Src1.Low);
    }
  }

  if (Is128Bit) {
    Result.High = GetZero();
  } else if (!KeepHigh) {
    if (HighBothZero) {
      Result.High = GetZero();
    } else if (HighBothAllOnes) {
      Result.High = GetAllOnes();
    } else if (HighMaskZero) {
      Result.High = Src1.High;
    } else if (HighMaskAllOnes) {
      Result.High = Src2.High;
    } else if (ReuseLowForHigh) {
      Result.High = Result.Low;
    } else {
      Result.High = EmitVariableBlend(OpSize::i128Bit, ElementSize, Mask.High, AVXHigh0Index + MaskRegister, Src2.High, Src1.High);
    }
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_SaveAVXState(Ref MemBase) {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  for (uint32_t i = 0; i < NumRegs; i += 2) {
    RefPair Pair = LoadContextPair(OpSize::i128Bit, AVXHigh0Index + i);
    _StoreMemPairFPR(OpSize::i128Bit, Pair.Low, Pair.High, MemBase, i * 16 + 576);
  }
}

void OpDispatchBuilder::AVX128_RestoreAVXState(Ref MemBase) {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  for (uint32_t i = 0; i < NumRegs; i += 2) {
    auto YMMHRegs = LoadMemPairFPR(OpSize::i128Bit, MemBase, i * 16 + 576);

    AVX128_StoreXMMRegister(i, YMMHRegs.Low, true);
    AVX128_StoreXMMRegister(i + 1, YMMHRegs.High, true);
  }
}

void OpDispatchBuilder::AVX128_DefaultAVXState() {
  const auto NumRegs = Is64BitMode ? 16U : 8U;

  auto ZeroRegister = LoadZeroVector(OpSize::i128Bit);
  for (uint32_t i = 0; i < NumRegs; i++) {
    AVX128_StoreXMMRegister(i, ZeroRegister, true);
  }
}

void OpDispatchBuilder::AVX128_VPERM2(OpcodeArgs) {
  const auto Selector = Op->Src[2].Literal();
  const bool LowActive = (Selector & 0b00001000) == 0;
  const bool HighActive = (Selector & 0b10000000) == 0;
  uint8_t LowSel = Selector & 0b11;
  uint8_t HighSel = (Selector >> 4) & 0b11;

  auto HasSameHalves = [this](const X86Tables::DecodedOperand& Operand) -> bool {
    if (!Operand.IsGPR()) {
      return false;
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
  };
  const bool Src1Same = HasSameHalves(Op->Src[0]);
  const bool Src2Same = HasSameHalves(Op->Src[1]);
  if (Src1Same) {
    if (LowSel == 1) {
      LowSel = 0;
    }
    if (HighSel == 1) {
      HighSel = 0;
    }
  }
  if (Src2Same) {
    if (LowSel == 3) {
      LowSel = 2;
    }
    if (HighSel == 3) {
      HighSel = 2;
    }
  }

  const bool DestIsSrc1 = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  const bool DestIsSrc2 = Op->Dest.IsGPR() && Op->Src[1].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[1].Data.GPR.GPR;
  bool KeepLow = LowActive && ((LowSel == 0 && DestIsSrc1) || (LowSel == 2 && DestIsSrc2));
  bool KeepHigh = HighActive && (((HighSel == 1 || (HighSel == 0 && Src1Same)) && DestIsSrc1) ||
                                 ((HighSel == 3 || (HighSel == 2 && Src2Same)) && DestIsSrc2));
  if (Op->Dest.IsGPR()) {
    const uint32_t DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    if (!LowActive && ((RegCache.VectorZeroValid >> DestXMM) & 1U) != 0) {
      KeepLow = true;
    }
    if (!HighActive && ((RegCache.VectorZeroValid >> (16U + DestXMM)) & 1U) != 0 && (RegCache.Written & (1ULL << (AVXHigh0Index + DestXMM))) == 0) {
      KeepHigh = true;
    }
  }

  const bool LowNeed = LowActive && !KeepLow;
  const bool HighNeed = HighActive && !KeepHigh;

  const bool NeedSrc1Low = !Op->Src[0].IsGPR() || (LowNeed && LowSel == 0) || (HighNeed && HighSel == 0);
  const bool NeedSrc1High = !Op->Src[0].IsGPR() || (LowNeed && LowSel == 1) || (HighNeed && HighSel == 1);
  const bool NeedSrc2Low = !Op->Src[1].IsGPR() || (LowNeed && LowSel == 2) || (HighNeed && HighSel == 2);
  const bool NeedSrc2High = !Op->Src[1].IsGPR() || (LowNeed && LowSel == 3) || (HighNeed && HighSel == 3);

  auto LoadPermSource = [&](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!NeedLow && !NeedHigh) {
      return {};
    }
    if (Operand.IsGPR()) {
      const auto XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
      return {
        .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
        .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
      };
    }
    return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, true);
  };

  auto Src1 = LoadPermSource(Op->Src[0], NeedSrc1Low, NeedSrc1High);
  auto Src2 = LoadPermSource(Op->Src[1], NeedSrc2Low, NeedSrc2High);

  if (KeepLow && KeepHigh) {
    return;
  }

  Ref Elements[4] = {Src1.Low, Src1.High, Src2.Low, Src2.High};
  Ref Zero {};
  auto GetZero = [&]() {
    if (!Zero) {
      Zero = LoadZeroVector(OpSize::i128Bit);
    }
    return Zero;
  };

  RefPair Result {};
  if (!KeepLow) {
    Result.Low = LowActive ? Elements[LowSel] : GetZero();
  }
  if (!KeepHigh) {
    Result.High = HighActive ? Elements[HighSel] : GetZero();
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VTESTP(OpcodeArgs, IR::OpSize ElementSize) {
  LOGMAN_THROW_A_FMT(ElementSize == OpSize::i32Bit || ElementSize == OpSize::i64Bit, "Unexpected VTESTP element size");
  const auto Size = GetSrcSize(Op);
  const auto Is128Bit = Size == Core::CPUState::XMM_SSE_REG_SIZE;

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<HalfKnown, HalfKnown> {
    if (!Operand.IsGPR()) {
      return {};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    return {Low, High};
  };

  const auto [S1Low, S1High] = QueryKnown(Op->Dest);
  const auto [S2Low, S2High] = QueryKnown(Op->Src[0]);

  // If SRC is completely known zero (GPR only), sign(DEST & 0) == 0 and sign(~DEST & 0) == 0 -> ZF=1, CF=1.
  if (S2Low.Zero && (Is128Bit || S2High.Zero)) {
    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0));
    CFInverted = false;
    ZeroPF_AF();
    return;
  }

  auto ReduceSingleSignBit31 = [this, ElementSize](Ref Low, Ref High) -> Ref {
    Ref Max {};
    if (ElementSize == OpSize::i32Bit) {
      Ref Combined = High ? _VOr(OpSize::i128Bit, Low, High) : Low;
      Max = _VUMaxV(OpSize::i128Bit, OpSize::i32Bit, Combined);
    } else if (!High) {
      Ref Hi32 = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Low, Low);
      Max = _VUMaxP(OpSize::i64Bit, OpSize::i32Bit, Hi32, Hi32);
    } else {
      Ref Hi32 = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Low, High);
      Max = _VUMaxV(OpSize::i128Bit, OpSize::i32Bit, Hi32);
    }
    return _VExtractToGPR(OpSize::i128Bit, OpSize::i32Bit, Max, 0);
  };

  const bool SelfTest = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;
  const bool Src1AllOnes = S1Low.AllOnes && (Is128Bit || S1High.AllOnes);
  const bool Src1AllZero = S1Low.Zero && (Is128Bit || S1High.Zero);

  // Unsigned 32-bit max preserves bit 31 as the logical OR of input sign bits:
  // max_u32(a, b) >= 0x80000000 iff (a >= 0x80000000 || b >= 0x80000000).
  // For 64-bit elements, unzipping the odd 32-bit halves brings each double's
  // sign bit (bit 63) into bit 31 of a 32-bit lane.
  if (SelfTest || Src1AllOnes) {
    // Self-test (or ~0 & Src2): Dest & Src2 == Src2, and ~Dest & Src2 == 0 unconditionally -> CF = 1.
    const auto& ActiveOp = SelfTest ? Op->Dest : Op->Src[0];
    const bool ActiveLowZero = SelfTest ? S1Low.Zero : S2Low.Zero;
    const bool ActiveHighZero = Is128Bit || (SelfTest ? S1High.Zero : S2High.Zero);
    Ref Low {};
    Ref High {};
    if (ActiveOp.IsGPR()) {
      const uint32_t XMM = ActiveOp.Data.GPR.GPR - X86State::REG_XMM_0;
      if (!ActiveLowZero) {
        Low = AVX128_LoadXMMRegister(XMM, false);
      }
      if (!ActiveHighZero) {
        High = AVX128_LoadXMMRegister(XMM, true);
      }
    } else {
      auto Loaded = AVX128_LoadSource_WithOpSize(Op, ActiveOp, Op->Flags, !Is128Bit);
      Low = Loaded.Low;
      High = Loaded.High;
    }

    if (!Low && !High) {
      HandleNZCVWrite();
      _SubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0));
      CFInverted = false;
      ZeroPF_AF();
      return;
    }
    if (!Low) {
      Low = High;
      High = nullptr;
    }

    Ref GPR = ReduceSingleSignBit31(Low, High);
    // 64-bit tst against bit 31 clears bit 63 (N=0, SF=0), sets Z=(sign bits all 0),
    // and sets C=0 (with CFInverted=true -> x86 CF=1) and V=0 (OF=0) in one instruction.
    HandleNZCVWrite();
    _TestNZ(OpSize::i64Bit, GPR, _InlineConstant(1ull << 31));
    CFInverted = true;
    ZeroPF_AF();
    return;
  }

  if (Src1AllZero) {
    // 0 & Src2 == 0 (ZF = 1), ~0 & Src2 == Src2 (CF = (sign bits of Src2 all 0)).
    Ref Low {};
    Ref High {};
    if (Op->Src[0].IsGPR()) {
      const uint32_t XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
      if (!S2Low.Zero) {
        Low = AVX128_LoadXMMRegister(XMM, false);
      }
      if (!Is128Bit && !S2High.Zero) {
        High = AVX128_LoadXMMRegister(XMM, true);
      }
    } else {
      auto Loaded = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);
      Low = Loaded.Low;
      High = Loaded.High;
    }
    if (!Low) {
      Low = High;
      High = nullptr;
    }

    Ref GPR = ReduceSingleSignBit31(Low, High);
    HandleNZCVWrite();
    if (CTX->HostFeatures.SupportsFlagM) {
      // Write the fixed flags separately so a carry-only consumer needs just RMIF.
      _SubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0));
      SetCFInverted(GPR, 31, true);
    } else {
      _TestNZ(OpSize::i64Bit, GPR, _InlineConstant(1ull << 31));
      _CondSubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0), CondClass::NEQ, 0b0100 /* nZcv */);
      CFInverted = true;
    }
    ZeroPF_AF();
    return;
  }

  // Collapse 256-bit VTESTP to a single 128-bit half when the other half of GPR SRC is known zero.
  const bool SingleLowOnly = !Is128Bit && S2High.Zero;
  const bool SingleHighOnly = !Is128Bit && S2Low.Zero;
  const bool Src2AllOnes = S2Low.AllOnes && (Is128Bit || S2High.AllOnes);

  auto EmitPairFlags = [this](Ref Pair) {
    Ref Reduced = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Pair, Pair);
    Ref Both = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Reduced, 0);

    // 64-bit tst against bit 31 guarantees bit 63 is 0 (SF=0, OF=0) while setting ZF=(bit31 == 0)
    // without shifting bit 31 down first.
    HandleNZCVWrite();
    _TestNZ(OpSize::i64Bit, Both, _InlineConstant(1ull << 31));
    SetCFInverted(Both, 63, true);
    ZeroPF_AF();
  };

  if (SingleLowOnly || SingleHighOnly) {
    const uint32_t S1XMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const uint32_t S2XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool UseHigh = SingleHighOnly;
    Ref S1Half = AVX128_LoadXMMRegister(S1XMM, UseHigh);
    Ref S2Half = AVX128_LoadXMMRegister(S2XMM, UseHigh);
    Ref ZfVec = _VAnd(OpSize::i128Bit, S2Half, S1Half);
    Ref CfVec = _VAndn(OpSize::i128Bit, S2Half, S1Half);
    Ref Pair = ElementSize == OpSize::i32Bit ? _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec) :
                                               _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec);
    EmitPairFlags(Pair);
    return;
  }

  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, !Is128Bit);

  if (Src2AllOnes) {
    // SRC == ~0: Dest & ~0 == Dest, and ~Dest & ~0 == ~Dest; skip loading SRC entirely.
    Ref Pair {};
    if (!Is128Bit && ElementSize == OpSize::i64Bit) {
      Ref Packed1 = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src1.Low, Src1.High);
      Ref CfVec = _VNot(OpSize::i128Bit, Packed1);
      Pair = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Packed1, CfVec);
    } else if (!Is128Bit) {
      // De Morgan: (~Low | ~High) == ~(Low & High).
      Ref ZfVec = _VOr(OpSize::i128Bit, Src1.Low, Src1.High);
      Ref CfVec = _VNot(OpSize::i128Bit, _VAnd(OpSize::i128Bit, Src1.Low, Src1.High));
      Pair = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec);
    } else {
      Ref ZfVec = Src1.Low;
      Ref CfVec = _VNot(OpSize::i128Bit, Src1.Low);
      Pair = ElementSize == OpSize::i32Bit ? _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec) :
                                             _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec);
    }
    EmitPairFlags(Pair);
    return;
  }

  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);

  // Pack ZfVec's reduced sign bit into lane 0 (bit 31) and CfVec's into lane 1 (bit 63)
  // so both cross SIMD->GPR in a single 64-bit fmov.
  Ref Pair {};
  if (!Is128Bit && ElementSize == OpSize::i64Bit) {
    // Pack the four upper 32-bit halves (containing all four double sign bits in bit 31)
    // before AND/BIC so both 128-bit halves share one AND, one BIC, and one UMAXP chain.
    Ref Packed1 = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src1.Low, Src1.High);
    Ref Packed2 = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, Src2.Low, Src2.High);
    Ref ZfVec = _VAnd(OpSize::i128Bit, Packed2, Packed1);
    Ref CfVec = _VAndn(OpSize::i128Bit, Packed2, Packed1);
    Pair = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec);
  } else {
    Ref ZfVec = _VAnd(OpSize::i128Bit, Src2.Low, Src1.Low);
    Ref CfVec = _VAndn(OpSize::i128Bit, Src2.Low, Src1.Low);
    if (!Is128Bit) {
      // Merge both 128-bit halves with OR before sign-bit reduction so they share one reduction.
      ZfVec = _VOr(OpSize::i128Bit, ZfVec, _VAnd(OpSize::i128Bit, Src2.High, Src1.High));
      CfVec = _VOr(OpSize::i128Bit, CfVec, _VAndn(OpSize::i128Bit, Src2.High, Src1.High));
    }

    if (ElementSize == OpSize::i32Bit) {
      Pair = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec);
    } else {
      Pair = _VUnZip2(OpSize::i128Bit, OpSize::i32Bit, ZfVec, CfVec);
    }
  }
  EmitPairFlags(Pair);
}

void OpDispatchBuilder::AVX128_PTest(OpcodeArgs) {
  const auto Size = GetSrcSize(Op);
  const auto Is128Bit = Size == Core::CPUState::XMM_SSE_REG_SIZE;

  const bool SelfTest = Op->Dest.IsGPR() && Op->Src[0].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR;

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::pair<HalfKnown, HalfKnown> {
    if (!Operand.IsGPR()) {
      return {};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    return {Low, High};
  };

  const auto [S1Low, S1High] = QueryKnown(Op->Dest);
  const auto [S2Low, S2High] = QueryKnown(Op->Src[0]);

  if (Is128Bit) {
    if (S2Low.Zero) {
      HandleNZCVWrite();
      _SubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0));
      CFInverted = false;
      ZeroPF_AF();
      return;
    }
    if (SelfTest || S1Low.AllOnes) {
      auto Active = AVX128_LoadSource_WithOpSize(Op, SelfTest ? Op->Dest : Op->Src[0], Op->Flags, false);
      PTestOpImpl(OpSize::i128Bit, Active.Low, Active.Low);
      return;
    }
    if (S1Low.Zero) {
      auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
      PTestOpImpl(OpSize::i128Bit, LoadZeroVector(OpSize::i128Bit), Src2.Low);
      return;
    }
    auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, false);
    auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
    PTestOpImpl(OpSize::i128Bit, Src1.Low, Src2.Low);
    return;
  }

  if (S2Low.Zero && S2High.Zero) {
    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, _InlineConstant(0), _InlineConstant(0));
    CFInverted = false;
    ZeroPF_AF();
    return;
  }

  if (S2High.Zero) {
    const uint32_t S1XMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const uint32_t S2XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    PTestOpImpl(OpSize::i128Bit, AVX128_LoadXMMRegister(S1XMM, false), AVX128_LoadXMMRegister(S2XMM, false));
    return;
  }

  if (S2Low.Zero) {
    const uint32_t S1XMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const uint32_t S2XMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    PTestOpImpl(OpSize::i128Bit, AVX128_LoadXMMRegister(S1XMM, true), AVX128_LoadXMMRegister(S2XMM, true));
    return;
  }

  if (SelfTest || (S1Low.AllOnes && S1High.AllOnes)) {
    auto Active = AVX128_LoadSource_WithOpSize(Op, SelfTest ? Op->Dest : Op->Src[0], Op->Flags, true);
    Ref Combined = _VOr(OpSize::i128Bit, Active.Low, Active.High);
    PTestOpImpl(OpSize::i128Bit, Combined, Combined);
    return;
  }

  if (S1Low.Zero && S1High.Zero) {
    auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true);
    Ref Combined = _VOr(OpSize::i128Bit, Src2.Low, Src2.High);
    PTestOpImpl(OpSize::i128Bit, LoadZeroVector(OpSize::i128Bit), Combined);
    return;
  }

  Ref Test1 {};
  Ref Test2 {};
  if (S2Low.AllOnes && S2High.AllOnes) {
    // SRC == ~0: (Low | High) tests any bit set, and ~(Low & High) tests any bit clear.
    auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, true);
    Test1 = _VOr(OpSize::i128Bit, Src1.Low, Src1.High);
    Test2 = _VNot(OpSize::i128Bit, _VAnd(OpSize::i128Bit, Src1.Low, Src1.High));
  } else {
    const bool NeedS1Low = !S1Low.Zero && !S1Low.AllOnes;
    const bool NeedS1High = !S1High.Zero && !S1High.AllOnes;
    const uint32_t S1XMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    RefPair Src1 {
      .Low = NeedS1Low ? AVX128_LoadXMMRegister(S1XMM, false) : nullptr,
      .High = NeedS1High ? AVX128_LoadXMMRegister(S1XMM, true) : nullptr,
    };
    auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true);

    Ref T1Low = S1Low.Zero ? nullptr : (S1Low.AllOnes ? Src2.Low : _VAnd(OpSize::i128Bit, Src1.Low, Src2.Low));
    Ref T1High = S1High.Zero ? nullptr : (S1High.AllOnes ? Src2.High : _VAnd(OpSize::i128Bit, Src1.High, Src2.High));
    Test1 = (T1Low && T1High) ? _VOr(OpSize::i128Bit, T1Low, T1High) : (T1Low ? T1Low : T1High);

    Ref T2Low = S1Low.AllOnes ? nullptr : (S1Low.Zero ? Src2.Low : _VAndn(OpSize::i128Bit, Src2.Low, Src1.Low));
    Ref T2High = S1High.AllOnes ? nullptr : (S1High.Zero ? Src2.High : _VAndn(OpSize::i128Bit, Src2.High, Src1.High));
    Test2 = (T2Low && T2High) ? _VOr(OpSize::i128Bit, T2Low, T2High) : (T2Low ? T2Low : T2High);
  }

  // Reduce both 128-bit vectors into lanes 0 and 1 of one 64-bit value via pairwise u32 max,
  // convert each lane to all-1s (non-zero) / 0 (zero) via cmtst, and transfer once to GPR.
  Ref Pair = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Test1, Test2);
  Ref Reduced = _VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Pair, Pair);
  Ref NonZero = _VCMPTST(OpSize::i128Bit, OpSize::i32Bit, Reduced, Reduced);
  Ref Both = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, NonZero, 0);

  // Low 32 bits are 0xFFFFFFFF iff Test1 != 0 else 0: tst w, #1 sets N=0 (SF=0),
  // Z=(Test1==0), C=0, V=0 (OF=0). Bit 63 is 1 iff Test2 != 0 (x86 CF=0),
  // matching FEX's inverted CF convention directly without cfinv.
  HandleNZCVWrite();
  _TestNZ(OpSize::i32Bit, Both, _InlineConstant(1));
  SetCFInverted(Both, 63, true);
  ZeroPF_AF();
}

void OpDispatchBuilder::AVX128_VPERMILReg(OpcodeArgs, IR::OpSize ElementSize) {
  const auto Is128Bit = OpSizeFromSrc(Op) == OpSize::i128Bit;

  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> std::tuple<HalfKnown, HalfKnown, bool> {
    if (!Operand.IsGPR()) {
      return {{}, {}, false};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = !Is128Bit && ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = !Is128Bit && ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    const bool SameHalves = !Is128Bit && HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
    return {Low, High, SameHalves};
  };

  const auto [SrcLowK, SrcHighK, SrcSame] = QueryKnown(Op->Src[0]);
  const auto [IdxLowK, IdxHighK, IdxSame] = QueryKnown(Op->Src[1]);

  enum class PermFold : uint8_t { None, Zero, AllOnes, DupFirst, DupLast };
  auto Classify = [](HalfKnown SrcK, HalfKnown IdxK) -> PermFold {
    if (SrcK.Zero) {
      return PermFold::Zero;
    }
    if (SrcK.AllOnes) {
      return PermFold::AllOnes;
    }
    if (IdxK.Zero) {
      return PermFold::DupFirst;
    }
    if (IdxK.AllOnes) {
      return PermFold::DupLast;
    }
    return PermFold::None;
  };

  const PermFold LowFold = Classify(SrcLowK, IdxLowK);
  const PermFold HighFold = Is128Bit ? PermFold::Zero : Classify(SrcHighK, IdxHighK);
  const bool ReuseLowForHigh = !Is128Bit && LowFold == HighFold && SrcSame && IdxSame;

  const bool NeedSrcLow = LowFold != PermFold::Zero && LowFold != PermFold::AllOnes;
  const bool NeedSrcHigh = !Is128Bit && !ReuseLowForHigh && HighFold != PermFold::Zero && HighFold != PermFold::AllOnes;
  const bool NeedIdxLow = !Op->Src[1].IsGPR() || LowFold == PermFold::None;
  const bool NeedIdxHigh = !Is128Bit && (!Op->Src[1].IsGPR() || (!ReuseLowForHigh && HighFold == PermFold::None));

  auto LoadOptional = [this, Op, Is128Bit](const X86Tables::DecodedOperand& Operand, bool NeedLow, bool NeedHigh) -> RefPair {
    if (!Operand.IsGPR()) {
      return AVX128_LoadSource_WithOpSize(Op, Operand, Op->Flags, !Is128Bit);
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return {
      .Low = NeedLow ? AVX128_LoadXMMRegister(XMM, false) : nullptr,
      .High = NeedHigh ? AVX128_LoadXMMRegister(XMM, true) : nullptr,
    };
  };

  auto Src = LoadOptional(Op->Src[0], NeedSrcLow, NeedSrcHigh);
  auto Indices = LoadOptional(Op->Src[1], NeedIdxLow, NeedIdxHigh);

  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  const uint8_t LastIdx = ElementSize == OpSize::i64Bit ? 1 : 3;
  RefPair Result {};
  if (ElementSize == OpSize::i64Bit) {
    // VPERMILPD selects lane 0 or 1 within each 128-bit half via bit 1 of each 64-bit control element.
    // Shifting bit 1 to the sign bit and using CMLT #0 + DUP + BSL avoids constructing 16-byte TBL masks.
    // Emit DUPs before CMLT so SrcLane is dead before Mask is defined, letting Dst == Src coalesce
    // directly into Mask/BSL without a scratch move.
    auto PermLanePD = [this, &GetAllOnes, LastIdx](PermFold Fold, Ref SrcLane, Ref IdxLane) -> Ref {
      switch (Fold) {
      case PermFold::Zero: return LoadZeroVector(OpSize::i128Bit);
      case PermFold::AllOnes: return GetAllOnes();
      case PermFold::DupFirst: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, SrcLane, 0);
      case PermFold::DupLast: return _VDupElement(OpSize::i128Bit, OpSize::i64Bit, SrcLane, LastIdx);
      case PermFold::None: {
        Ref Shifted = _VShlI(OpSize::i128Bit, OpSize::i64Bit, IdxLane, 62);
        Ref Lane0 = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, SrcLane, 0);
        Ref Lane1 = _VDupElement(OpSize::i128Bit, OpSize::i64Bit, SrcLane, 1);
        Ref Mask = _VCMPLTZ(OpSize::i128Bit, OpSize::i64Bit, Shifted);
        return _VBSL(OpSize::i128Bit, Mask, Lane1, Lane0);
      }
      }
      return nullptr;
    };

    Result.Low = PermLanePD(LowFold, Src.Low, Indices.Low);
    Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : (ReuseLowForHigh ? Result.Low : PermLanePD(HighFold, Src.High, Indices.High));
  } else {
    // VPERMILPS selects 32-bit lanes k in [0..3] via bits [1:0] of each control element.
    // Since 4*k + 3 <= 15 < 256, k * 0x04040404 + 0x03020100 builds all four byte indices
    // [4k, 4k+1, 4k+2, 4k+3] per 32-bit lane with no inter-byte carry.
    Ref IndexMask {};
    Ref Mul4 {};
    Ref Repeating3210 {};
    if (LowFold == PermFold::None || (!Is128Bit && !ReuseLowForHigh && HighFold == PermFold::None)) {
      IndexMask = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0b11);
      Mul4 = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 4);
      Repeating3210 = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PERM_U32_BYTE_OFFSETS);
    }

    auto PermLanePS = [this, &GetAllOnes, IndexMask, Mul4, Repeating3210, LastIdx](PermFold Fold, Ref SrcLane, Ref IdxLane) -> Ref {
      switch (Fold) {
      case PermFold::Zero: return LoadZeroVector(OpSize::i128Bit);
      case PermFold::AllOnes: return GetAllOnes();
      case PermFold::DupFirst: return _VDupElement(OpSize::i128Bit, OpSize::i32Bit, SrcLane, 0);
      case PermFold::DupLast: return _VDupElement(OpSize::i128Bit, OpSize::i32Bit, SrcLane, LastIdx);
      case PermFold::None: {
        Ref Sanitized = _VAnd(OpSize::i128Bit, IdxLane, IndexMask);
        Ref ByteIndices = _VMLA(OpSize::i32Bit, Sanitized, Mul4, Repeating3210);
        return _VTBL1(OpSize::i128Bit, SrcLane, ByteIndices);
      }
      }
      return nullptr;
    };

    Result.Low = PermLanePS(LowFold, Src.Low, Indices.Low);
    Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : (ReuseLowForHigh ? Result.Low : PermLanePS(HighFold, Src.High, Indices.High));
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPERMD(OpcodeArgs) {
  // Only 256-bit
  struct HalfKnown {
    bool Zero = false;
    bool AllOnes = false;
  };
  auto QueryKnown = [this](const X86Tables::DecodedOperand& Operand) -> std::pair<HalfKnown, HalfKnown> {
    if (!Operand.IsGPR()) {
      return {};
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    const HalfKnown Low {
      .Zero = ((RegCache.VectorZeroValid >> XMM) & 1U) != 0,
      .AllOnes = ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0,
    };
    const bool HighCached = ((RegCache.Cached >> (AVXHigh0Index + XMM)) & 1ULL) != 0;
    const HalfKnown High {
      .Zero = ((RegCache.VectorZeroValid >> (16U + XMM)) & 1U) != 0,
      .AllOnes = HighCached && ((RegCache.VectorAllOnesValid >> (16U + XMM)) & 1U) != 0,
    };
    return {Low, High};
  };

  const auto [IdxLowK, IdxHighK] = QueryKnown(Op->Src[0]);
  const auto [SrcLowK, SrcHighK] = QueryKnown(Op->Src[1]);

  if (SrcLowK.Zero && SrcHighK.Zero) {
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
    return;
  }

  if (SrcLowK.AllOnes && SrcHighK.AllOnes) {
    Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = AllOnes, .High = AllOnes});
    return;
  }

  if (IdxLowK.Zero && IdxHighK.Zero) {
    // All 8 indices select element 0 of Src.Low. Preserve memory fault if Src is memory.
    if (SrcLowK.Zero) {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    if (SrcLowK.AllOnes) {
      Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = AllOnes, .High = AllOnes});
      return;
    }
    auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Op->Src[1].IsGPR());
    Ref Dup0 = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src.Low, 0);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Dup0, .High = Dup0});
    return;
  }

  if (IdxLowK.AllOnes && IdxHighK.AllOnes) {
    // All 8 indices have bits [2:0] == 7, selecting element 3 of Src.High.
    if (SrcHighK.Zero) {
      Ref Zero = LoadZeroVector(OpSize::i128Bit);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Zero, .High = Zero});
      return;
    }
    if (SrcHighK.AllOnes) {
      Ref AllOnes = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = AllOnes, .High = AllOnes});
      return;
    }
    Ref SrcHigh {};
    if (Op->Src[1].IsGPR()) {
      SrcHigh = AVX128_LoadXMMRegister(Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0, true);
    } else {
      SrcHigh = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, true).High;
    }
    Ref Dup7 = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, SrcHigh, 3);
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Dup7, .High = Dup7});
    return;
  }

  const bool LowConst = IdxLowK.Zero || IdxLowK.AllOnes;
  const bool HighConst = IdxHighK.Zero || IdxHighK.AllOnes;

  // Per-instruction SRA flushes replace the low half with a fresh LoadRegister.
  // Matching non-null definitions prove the two halves still have the same value.
  auto HasRepeatedHalves = [this](const X86Tables::DecodedOperand& Operand) {
    const int Low = VectorOperandIndex(Operand);
    return Low >= 0 && RegCache.LastDef[Low] && RegCache.LastDef[Low] == RegCache.LastDef[VectorOperandIndex(Operand, true)];
  };
  const bool RepeatedTable = HasRepeatedHalves(Op->Src[1]);
  const bool RepeatedIndices = !LowConst && !HighConst && HasRepeatedHalves(Op->Src[0]);
  const bool OnlyLowTable = !RepeatedTable && SrcHighK.Zero && !SrcLowK.Zero;

  // Load the table before the indices so its upper half can be allocated
  // next to a scratch register for TBL without copying both registers.
  RefPair Src {};
  if (Op->Src[1].IsGPR()) {
    const uint32_t SrcXMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool NeedSrcLow = (!LowConst || !HighConst) || (!SrcLowK.Zero && (IdxLowK.Zero || IdxHighK.Zero));
    const bool NeedSrcHigh = !RepeatedTable && !SrcHighK.Zero && (!LowConst || !HighConst || IdxLowK.AllOnes || IdxHighK.AllOnes);
    Src.Low = NeedSrcLow ? (SrcLowK.Zero ? LoadZeroVector(OpSize::i128Bit) : AVX128_LoadXMMRegister(SrcXMM, false)) : nullptr;
    Src.High = RepeatedTable ? Src.Low : (NeedSrcHigh ? AVX128_LoadXMMRegister(SrcXMM, true) : nullptr);
  } else {
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, true);
  }
  RefPair Indices {};
  if (Op->Src[0].IsGPR()) {
    const uint32_t IdxXMM = Op->Src[0].Data.GPR.GPR - X86State::REG_XMM_0;
    if (!LowConst) {
      Indices.Low = AVX128_LoadXMMRegister(IdxXMM, false);
    }
    if (!HighConst && !RepeatedIndices) {
      Indices.High = AVX128_LoadXMMRegister(IdxXMM, true);
    }
  } else {
    Indices = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, true);
  }

  // VPERMD/VPERMPS select 32-bit lanes k in [0..7] via bits [2:0] of each control element.
  // Since 4*k + 3 <= 31 < 256, k * 0x04040404 + 0x03020100 builds the four byte indices
  // [4k, 4k+1, 4k+2, 4k+3] per 32-bit lane without TRN/SHL chains or GPR constant setup.
  // A repeated table wraps at four elements. For a zero upper half, retain the full indices
  // and let VTBL1 zero out-of-range byte lookups.
  Ref FinalLow {};
  Ref FinalHigh {};
  if (!LowConst || !HighConst) {
    Ref IndexMask = _VectorImm(OpSize::i128Bit, OpSize::i32Bit, RepeatedTable ? 0b11 : 0b111);
    Ref Mul4 = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 4);
    Ref Repeating3210 = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PERM_U32_BYTE_OFFSETS);

    auto BuildIndices = [this, IndexMask, Mul4, Repeating3210](Ref IdxLane) {
      Ref Sanitized = _VAnd(OpSize::i128Bit, IdxLane, IndexMask);
      return _VMLA(OpSize::i32Bit, Sanitized, Mul4, Repeating3210);
    };

    // Compute needed index vectors before emitting VTBL2 lookups so dual lookups remain adjacent
    // and reuse the same staged table registers. Emit Result.High first so
    // Src.Low dies at Result.Low and Dst == Src coalesces directly without a trailing move.
    FinalLow = LowConst ? nullptr : BuildIndices(Indices.Low);
    FinalHigh = HighConst ? nullptr : (RepeatedIndices ? FinalLow : BuildIndices(Indices.High));
  }

  Ref AllOnesVec {};
  auto GetAllOnes = [&]() {
    if (!AllOnesVec) {
      AllOnesVec = _VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0xFF);
    }
    return AllOnesVec;
  };

  auto Lookup = [&](HalfKnown Known, Ref Final) -> Ref {
    if (Known.Zero) {
      if (SrcLowK.Zero) {
        return LoadZeroVector(OpSize::i128Bit);
      }
      if (SrcLowK.AllOnes) {
        return GetAllOnes();
      }
      return _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src.Low, 0);
    }
    if (Known.AllOnes) {
      if (SrcHighK.Zero) {
        return LoadZeroVector(OpSize::i128Bit);
      }
      if (SrcHighK.AllOnes) {
        return GetAllOnes();
      }
      return _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src.High, 3);
    }
    if (RepeatedTable || OnlyLowTable) {
      return _VTBL1(OpSize::i128Bit, Src.Low, Final);
    }
    return _VTBL2(OpSize::i128Bit, Src.Low, Src.High, Final);
  };

  RefPair Result {};
  Result.High = Lookup(IdxHighK, FinalHigh);
  Result.Low = RepeatedIndices ? Result.High : Lookup(IdxLowK, FinalLow);

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VPCLMULQDQ(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsPMULL_128Bit) {
    UnimplementedOp(Op);
    return;
  }

  const auto Selector = static_cast<uint8_t>(Op->Src[2].Literal());

  AVX128_VectorBinaryPartsImpl(Op, [this, Selector](Ref Src1, Ref Src2, int32_t Src1Index, int32_t Src2Index) {
    return EmitPCLMUL128(Src1, Src2, Selector, Src1Index, Src2Index);
  });
}

// FMA differences between AArch64 and x86 make this really confusing to remember how things match.
// Here's a little guide for remembering how these instructions related across the architectures.
//
///< AArch64 Vector FMA behaviour
// FMLA vd, vn, vm
// - vd = (vn * vm) + vd
// FMLS vd, vn, vm
// - vd = (-vn * vm) + vd
//
// SVE ONLY! No FNMLA or FNMLS variants until SVE!
// FMLA zda, pg/m, zn, zm - Ignore predicate here
// - zda = (zn * zm) + zda
// FMLS zda, pg/m, zn, zm - Ignore predicate here
// - zda = (-zn * zm) + zda
// FNMLA zda, pg/m, zn, zm - Ignore predicate here
// - zda = (-zn * zm) - zda
// FNMLS zda, pg/m, zn, zm - Ignore predicate here
// - zda = (zn * zm) - zda
//
///< AArch64 Scalar FMA behaviour (FMA4 versions!)
// All variants support 16-bit, 32-bit, and 64-bit.
// FMADD d, n, m, a
// - d = (n * m) + a
// FMSUB d, n, m, a
// - d = (-n * m) + a
// FNMADD d, n, m, a
// - d = (-n * m) - a
// FNMSUB d, n, m, a
// - d = (n * m) - a
//
///< x86 FMA behaviour
// ## Packed variants
// - VFMADD{PD,PS}suffix src1, src2, src3/mem
// - 132 - src1 = (src1 * src3) + src2
// - 213 - src1 = (src2 * src1) + src3
// - 231 - src1 = (src2 * src3) + src1
//   ^ Matches ARM FMLA
//
// - VFMSUB{PD,PS}suffix src1, src2, src3/mem
// - 132 - src1 = (src1 * src3) - src2
// - 213 - src1 = (src2 * src1) - src3
// - 231 - src1 = (src2 * src3) - src1
//   ^ Matches ARM FMLA with addend negated first
//   ^ Or just SVE FNMLS
//   ^ or scalar FNMSUB
//
// - VFNMADD{PD,PS}suffix src1, src2, src3/mem
// - 132 - src1 = (-src1 * src3) + src2
// - 213 - src1 = (-src2 * src1) + src3
// - 231 - src1 = (-src2 * src3) + src1
//   ^ Matches ARM FMLS behaviour! (REALLY CONFUSINGLY NAMED!)
//   ^ Or Scalar FMSUB
//
// - VFNMSUB{PD,PS}suffix src1, src2, src3/mem
// - 132 - src1 = (-src1 * src3) - src2
// - 213 - src1 = (-src2 * src1) - src3
// - 231 - src1 = (-src2 * src3) - src1
//   ^ Matches ARM FMLS behaviour with addend negated first! (REALLY CONFUSINGLY NAMED!)
//   ^ Or just SVE FNMLA
//   ^ Or scalar FNMADD
//
// - VFNMADDSUB{PD,PS}suffix src1, src2, src3/mem
// - 132 - src1.odd  = (src1.odd  * src3.odd)  + src2.odd
//       - src1.even = (src1.even * src3.even) - src2.even
// - 213 - src1.odd  = (src2.odd  * src1.odd)  + src3.odd
//       - src1.even = (src2.even * src1.even) - src3.even
// - 231 - src1.odd  = (src2.odd  * src3.odd)  + src1.odd
//       - src1.even = (src2.even * src3.even) - src1.even
//   ^ Matches ARM FMLA behaviour with addend.even negated first!
//
// - VFNMSUBADD{PD,PS}suffix src1, src2, src3/mem
// - 132 - src1.odd  = (src1.odd  * src3.odd)  - src2.odd
//       - src1.even = (src1.even * src3.even) + src2.even
// - 213 - src1.odd  = (src2.odd  * src1.odd)  - src3.odd
//       - src1.even = (src2.even * src1.even) + src3.even
// - 231 - src1.odd  = (src2.odd  * src3.odd)  - src1.odd
//       - src1.even = (src2.even * src3.even) + src1.even
//   ^ Matches ARM FMLA behaviour with addend.odd negated first!
//
// As shown only the 231 suffixed instructions matches AArch64 behaviour.
// FEX will insert moves to transpose the vectors to match AArch64 behaviour for 132 and 213 variants.

void OpDispatchBuilder::AVX128_VFMAImpl(OpcodeArgs, IROps IROp, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx) {
  const auto Size = GetDstSize(Op);
  const auto Is128Bit = Size == Core::CPUState::XMM_SSE_REG_SIZE;

  const OpSize ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  auto HasSameHalves = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> bool {
    if (Is128Bit || !Operand.IsGPR()) {
      return false;
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
  };
  const bool AllSameHalves = !Is128Bit && HasSameHalves(Op->Dest) && HasSameHalves(Op->Src[0]) && HasSameHalves(Op->Src[1]);

  auto Dest = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, !Is128Bit && !AllSameHalves);
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit && !AllSameHalves);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit && !AllSameHalves);

  RefPair Sources[3] = {Dest, Src1, Src2};

  RefPair Result {};
  DeriveOp(Result_Low, IROp, _VFMLA(OpSize::i128Bit, ElementSize, Sources[Src1Idx - 1].Low, Sources[Src2Idx - 1].Low, Sources[AddendIdx - 1].Low));
  Result.Low = Result_Low;
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else if (AllSameHalves) {
    Result.High = Result.Low;
  } else {
    DeriveOp(Result_High, IROp,
             _VFMLA(OpSize::i128Bit, ElementSize, Sources[Src1Idx - 1].High, Sources[Src2Idx - 1].High, Sources[AddendIdx - 1].High));
    Result.High = Result_High;
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VFMAScalarImpl(OpcodeArgs, IROps IROp, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx) {
  const OpSize ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  auto Dest = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, false).Low;
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false).Low;
  Ref Src2 {};
  if (Op->Src[1].IsGPR()) {
    Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, false).Low;
  } else {
    Src2 = LoadSourceFPR_WithOpSize(Op, Op->Src[1], ElementSize, Op->Flags);
  }

  Ref Sources[3] = {Dest, Src1, Src2};

  DeriveOp(Result_Low, IROp,
           _VFMLAScalarInsert(OpSize::i128Bit, ElementSize, Dest, Sources[Src1Idx - 1], Sources[Src2Idx - 1], Sources[AddendIdx - 1]));
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, AVX128_Zext(Result_Low));
}

void OpDispatchBuilder::AVX128_VFMAddSubImpl(OpcodeArgs, bool AddSub, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx) {
  const auto Size = GetDstSize(Op);
  const auto Is128Bit = Size == Core::CPUState::XMM_SSE_REG_SIZE;

  const OpSize ElementSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;

  auto HasSameHalves = [this, Is128Bit](const X86Tables::DecodedOperand& Operand) -> bool {
    if (Is128Bit || !Operand.IsGPR()) {
      return false;
    }
    const uint32_t XMM = Operand.Data.GPR.GPR - X86State::REG_XMM_0;
    return HasSameCachedYMMHalves(RegCache, this, FPR0Index + XMM, AVXHigh0Index + XMM, XMM);
  };
  const bool AllSameHalves = !Is128Bit && HasSameHalves(Op->Dest) && HasSameHalves(Op->Src[0]) && HasSameHalves(Op->Src[1]);

  auto Dest = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, !Is128Bit && !AllSameHalves);
  auto Src1 = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit && !AllSameHalves);
  auto Src2 = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, !Is128Bit && !AllSameHalves);

  RefPair Sources[3] = {
    Dest,
    Src1,
    Src2,
  };

  RefPair Result {};

  Ref ConstantEOR {};
  if (AddSub) {
    ConstantEOR = LoadAndCacheNamedVectorConstant(
      OpSize::i128Bit, ElementSize == OpSize::i32Bit ? NAMED_VECTOR_PADDSUBPS_INVERT : NAMED_VECTOR_PADDSUBPD_INVERT);
  } else {
    ConstantEOR = LoadAndCacheNamedVectorConstant(
      OpSize::i128Bit, ElementSize == OpSize::i32Bit ? NAMED_VECTOR_PSUBADDPS_INVERT : NAMED_VECTOR_PSUBADDPD_INVERT);
  }
  auto InvertedSourceLow = _VXor(OpSize::i128Bit, Sources[AddendIdx - 1].Low, ConstantEOR);

  Result.Low = _VFMLA(OpSize::i128Bit, ElementSize, Sources[Src1Idx - 1].Low, Sources[Src2Idx - 1].Low, InvertedSourceLow);
  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else if (AllSameHalves) {
    Result.High = Result.Low;
  } else {
    auto InvertedSourceHigh = _VXor(OpSize::i128Bit, Sources[AddendIdx - 1].High, ConstantEOR);
    Result.High = _VFMLA(OpSize::i128Bit, ElementSize, Sources[Src1Idx - 1].High, Sources[Src2Idx - 1].High, InvertedSourceHigh);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

OpDispatchBuilder::RefPair OpDispatchBuilder::AVX128_VPGatherImpl(OpcodeArgs, OpSize Size, OpSize ElementLoadSize, OpSize AddrElementSize,
                                                                  RefPair Dest, RefPair Mask, RefVSIB VSIB, bool MaskAllOnesLow,
                                                                  bool MaskAllOnesHigh) {
  LOGMAN_THROW_A_FMT(AddrElementSize == OpSize::i32Bit || AddrElementSize == OpSize::i64Bit, "Unknown address element size");
  const auto Is128Bit = Size == OpSize::i128Bit;

  ///< BaseAddr doesn't need to exist, calculate that here.
  Ref BaseAddr = VSIB.BaseAddr;
  if (BaseAddr && VSIB.Displacement) {
    BaseAddr = Add(OpSize::i64Bit, BaseAddr, VSIB.Displacement);
  } else if (VSIB.Displacement) {
    BaseAddr = Constant(VSIB.Displacement);
  } else if (!BaseAddr) {
    BaseAddr = Invalid();
  }

  if (CTX->HostFeatures.SupportsSVE128()) {
    if (ElementLoadSize == OpSize::i64Bit && AddrElementSize == OpSize::i32Bit) {
      // In the case that FEX is loading double the amount of data than the number of address bits then we can optimize this case.
      // For 256-bits of data we need to sign extend all four 32-bit address elements to be 64-bit.
      // For 128-bits of data we only need to sign extend the lower two 32-bit address elements.
      LOGMAN_THROW_A_FMT(VSIB.High == Invalid(), "Need to not have a high VSIB source");

      if (!Is128Bit) {
        VSIB.High = _VSSHLL2(OpSize::i128Bit, OpSize::i32Bit, VSIB.Low, FEXCore::ilog2(VSIB.Scale));
      }
      VSIB.Low = _VSSHLL(OpSize::i128Bit, OpSize::i32Bit, VSIB.Low, FEXCore::ilog2(VSIB.Scale));

      ///< Set the scale to one now that it has been prescaled as well.
      VSIB.Scale = 1;

      // Set the address element size to 64-bit now that the elements are extended.
      AddrElementSize = OpSize::i64Bit;
    } else if (ElementLoadSize == OpSize::i64Bit && AddrElementSize == OpSize::i64Bit && (VSIB.Scale == 2 || VSIB.Scale == 4)) {
      // SVE gather instructions don't support scaling their vector elements by anything other than 1 or the address element size.
      // Pre-scale 64-bit addresses in the case that scale doesn't match in-order to hit SVE code paths more frequently.
      // Only hit this path if the host supports SVE. Otherwise it's a degradation for the ASIMD codepath.
      VSIB.Low = _VShlI(OpSize::i128Bit, OpSize::i64Bit, VSIB.Low, FEXCore::ilog2(VSIB.Scale));
      if (!Is128Bit) {
        VSIB.High = _VShlI(OpSize::i128Bit, OpSize::i64Bit, VSIB.High, FEXCore::ilog2(VSIB.Scale));
      }
      ///< Set the scale to one now that it has been prescaled.
      VSIB.Scale = 1;
    }
  }

  const auto AddrSize = GetGatherAddressSize(Op);

  if (!Is128Bit && !CTX->HostFeatures.SupportsSVE() && MaskAllOnesLow == MaskAllOnesHigh &&
      !(AddrElementSize == OpSize::i64Bit && ElementLoadSize == OpSize::i32Bit)) {
    RefPair Result = AllocatePair(RegClass::FPR, OpSize::i128Bit);
    _VLoadVectorGatherMaskedPair(OpSize::i128Bit, ElementLoadSize, Dest.Low, Dest.High, Mask.Low, Mask.High, BaseAddr, VSIB.Low, VSIB.High,
                                 AddrElementSize, VSIB.Scale, AddrSize, MaskAllOnesLow, Result.Low, Result.High);
    return Result;
  }

  RefPair Result {};
  ///< Calculate the low-half.
  Result.Low = _VLoadVectorGatherMasked(OpSize::i128Bit, ElementLoadSize, Dest.Low, Mask.Low, BaseAddr, VSIB.Low, VSIB.High,
                                        AddrElementSize, VSIB.Scale, 0, 0, AddrSize, MaskAllOnesLow);

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    RefPair AddrAddressing {};

    Ref DestReg = Dest.High;
    Ref MaskReg = Mask.High;
    bool MaskAllOnes = MaskAllOnesHigh;
    uint8_t IndexElementOffset {};
    uint8_t DataElementOffset {};
    if (AddrElementSize == ElementLoadSize) {
      // If the address size matches the loading element size then it will be fetching at the same rate between low and high
      AddrAddressing.Low = VSIB.High;
      AddrAddressing.High = Invalid();
    } else if (AddrElementSize == OpSize::i32Bit && ElementLoadSize == OpSize::i64Bit) {
      // If the address element size if half the size of the Element load size then we need to start fetching half-way through the low register.
      AddrAddressing.Low = VSIB.Low;
      AddrAddressing.High = VSIB.High;
      IndexElementOffset = IR::NumElements(OpSize::i128Bit, AddrElementSize) / 2;
    } else if (AddrElementSize == OpSize::i64Bit && ElementLoadSize == OpSize::i32Bit) {
      AddrAddressing.Low = VSIB.High;
      AddrAddressing.High = Invalid();
      DestReg = Result.Low; ///< Start mixing with the low register.
      MaskReg = Mask.Low;   ///< Mask starts with the low mask here.
      MaskAllOnes = MaskAllOnesLow;
      IndexElementOffset = 0;
      DataElementOffset = IR::NumElements(OpSize::i128Bit, ElementLoadSize) / 2;
    }

    ///< Calculate the high-half.
    auto ResultHigh =
      _VLoadVectorGatherMasked(OpSize::i128Bit, ElementLoadSize, DestReg, MaskReg, BaseAddr, AddrAddressing.Low, AddrAddressing.High,
                               AddrElementSize, VSIB.Scale, DataElementOffset, IndexElementOffset, AddrSize, MaskAllOnes);

    if (AddrElementSize == OpSize::i64Bit && ElementLoadSize == OpSize::i32Bit) {
      // If we only fetched 128-bits worth of data then the upper-result is all zero.
      Result = AVX128_Zext(ResultHigh);
    } else {
      Result.High = ResultHigh;
    }
  }

  return Result;
}

OpDispatchBuilder::RefPair OpDispatchBuilder::AVX128_VPGatherQPSImpl(OpcodeArgs, Ref Dest, Ref Mask, RefVSIB VSIB, bool MaskAllOnes) {

  ///< BaseAddr doesn't need to exist, calculate that here.
  Ref BaseAddr = VSIB.BaseAddr;
  if (BaseAddr && VSIB.Displacement) {
    BaseAddr = Add(OpSize::i64Bit, BaseAddr, VSIB.Displacement);
  } else if (VSIB.Displacement) {
    BaseAddr = Constant(VSIB.Displacement);
  } else if (!BaseAddr) {
    BaseAddr = Invalid();
  }

  bool NeedsSVEScale = (VSIB.Scale == 2 || VSIB.Scale == 8) || (BaseAddr == Invalid() && VSIB.Scale != 1);

  if (CTX->HostFeatures.SupportsSVE128() && NeedsSVEScale) {
    // SVE gather instructions don't support scaling their vector elements by anything other than 1 or the address element size.
    // Pre-scale 64-bit addresses in the case that scale doesn't match in-order to hit SVE code paths more frequently.
    // Only hit this path if the host supports SVE. Otherwise it's a degradation for the ASIMD codepath.
    VSIB.Low = _VShlI(OpSize::i128Bit, OpSize::i64Bit, VSIB.Low, FEXCore::ilog2(VSIB.Scale));
    if (VSIB.High != Invalid()) {
      VSIB.High = _VShlI(OpSize::i128Bit, OpSize::i64Bit, VSIB.High, FEXCore::ilog2(VSIB.Scale));
    }
    ///< Set the scale to one now that it has been prescaled.
    VSIB.Scale = 1;
  }

  RefPair Result {};

  const auto AddrSize = GetGatherAddressSize(Op);

  ///< Calculate the low-half.
  Result.Low =
    _VLoadVectorGatherMaskedQPS(OpSize::i128Bit, OpSize::i32Bit, Dest, Mask, BaseAddr, VSIB.Low, VSIB.High, VSIB.Scale, AddrSize, MaskAllOnes);
  Result.High = LoadZeroVector(OpSize::i128Bit);

  return Result;
}

void OpDispatchBuilder::AVX128_VPGATHER(OpcodeArgs, OpSize AddrElementSize) {

  const auto Size = OpSizeFromDst(Op);
  const auto Is128Bit = Size == OpSize::i128Bit;

  ///< Element size is determined by W flag.
  const OpSize ElementLoadSize = Op->Flags & X86Tables::DecodeFlags::FLAG_OPTION_AVX_W ? OpSize::i64Bit : OpSize::i32Bit;
  const bool IsQPS = AddrElementSize == OpSize::i64Bit && ElementLoadSize == OpSize::i32Bit;
  const bool UsesHighData = !Is128Bit && !IsQPS;

  // We only need the high address register if the number of data elements is more than what the low half can consume.
  // But also the number of address elements is clamped by the destination size as well.
  const size_t NumDataElements = IR::NumElements(Size, ElementLoadSize);
  const size_t NumAddrElementBytes = std::min<size_t>(IR::OpSizeToSize(Size), (NumDataElements * IR::OpSizeToSize(AddrElementSize)));
  const bool NeedsHighAddrBytes = NumAddrElementBytes > IR::OpSizeToSize(OpSize::i128Bit);

  // Check if the mask was computed from an all-ones or all-zero idiom before loading Dest/VSIB.
  bool MaskAllOnesLow = false;
  bool MaskAllOnesHigh = false;
  bool MaskZeroLow = false;
  bool MaskZeroHigh = false;
  if (Op->Src[1].IsGPR()) {
    const auto MaskXMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
    const bool HighCached = UsesHighData && ((RegCache.Cached >> (AVXHigh0Index + MaskXMM)) & 1ULL) != 0;

    const Ref LowDef = RegCache.LastDef[FPR0Index + MaskXMM];
    const Ref HighDef = RegCache.LastDef[AVXHigh0Index + MaskXMM];

    MaskAllOnesLow = ((RegCache.VectorAllOnesValid >> MaskXMM) & 1U) != 0 || (LowDef && IsValueVectorAllOnes(WrapNode(LowDef)));
    MaskAllOnesHigh = UsesHighData && HighCached &&
                      (((RegCache.VectorAllOnesValid >> (16U + MaskXMM)) & 1U) != 0 || (HighDef && IsValueVectorAllOnes(WrapNode(HighDef))));
    MaskZeroLow = ((RegCache.VectorZeroValid >> MaskXMM) & 1U) != 0;
    MaskZeroHigh = UsesHighData && ((RegCache.VectorZeroValid >> (16U + MaskXMM)) & 1U) != 0;
  }

  // All active mask lanes known zero: zero memory accesses (never faults), clear mask, and apply SDM destination zeroing.
  if (Op->Dest.IsGPR() && Op->Src[1].IsGPR() && MaskZeroLow && (!UsesHighData || MaskZeroHigh)) {
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    if (Is128Bit && IsQPS) {
      // 128-bit VPGATHERQD/VGATHERQPS preserves Dest[63:0] and unconditionally zeroes Dest[MAXVL-1:64].
      const uint32_t DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
      Ref Low = ((RegCache.VectorZeroValid >> DestXMM) & 1U) != 0 ? nullptr : _VMov(OpSize::i64Bit, AVX128_LoadXMMRegister(DestXMM, false));
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = Low, .High = Zero});
    } else if (Is128Bit || IsQPS) {
      // 128-bit non-QPS and 256-bit QPS preserve Dest.Low and zero Dest.High.
      AVX128_StoreResult_WithOpSize(Op, Op->Dest, RefPair {.Low = nullptr, .High = Zero});
    }
    AVX128_StoreResult_WithOpSize(Op, Op->Src[1], RefPair {.Low = Zero, .High = Zero});
    return;
  }

  // 256-bit AdvSIMD non-QPS gather with exactly one half masked out: gather only the active 128-bit half.
  if (UsesHighData && !CTX->HostFeatures.SupportsSVE() && Op->Dest.IsGPR() && Op->Src[1].IsGPR() && (MaskZeroLow != MaskZeroHigh)) {
    const uint32_t DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    const uint32_t MaskXMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
    auto VSIB = AVX128_LoadVSIB(Op, Op->Src[0], Op->Flags, AddrElementSize, NeedsHighAddrBytes && !MaskZeroHigh);

    Ref BaseAddr = VSIB.BaseAddr;
    if (BaseAddr && VSIB.Displacement) {
      BaseAddr = Add(OpSize::i64Bit, BaseAddr, VSIB.Displacement);
    } else if (VSIB.Displacement) {
      BaseAddr = Constant(VSIB.Displacement);
    } else if (!BaseAddr) {
      BaseAddr = Invalid();
    }

    const auto AddrSize = GetGatherAddressSize(Op);
    RefPair Result {};
    if (MaskZeroHigh) {
      Ref DestLow = MaskAllOnesLow ? Invalid() : AVX128_LoadXMMRegister(DestXMM, false);
      Ref MaskLow = MaskAllOnesLow ? Invalid() : AVX128_LoadXMMRegister(MaskXMM, false);
      Result.Low = _VLoadVectorGatherMasked(OpSize::i128Bit, ElementLoadSize, DestLow, MaskLow, BaseAddr, VSIB.Low, Invalid(),
                                            AddrElementSize, VSIB.Scale, 0, 0, AddrSize, MaskAllOnesLow);
    } else {
      Ref DestHigh = MaskAllOnesHigh ? Invalid() : AVX128_LoadXMMRegister(DestXMM, true);
      Ref MaskHigh = MaskAllOnesHigh ? Invalid() : AVX128_LoadXMMRegister(MaskXMM, true);
      const bool SplitLowIndices = AddrElementSize == OpSize::i32Bit && ElementLoadSize == OpSize::i64Bit;
      Ref AddrLow = SplitLowIndices ? VSIB.Low : VSIB.High;
      const uint8_t IndexElementOffset = SplitLowIndices ? (IR::NumElements(OpSize::i128Bit, AddrElementSize) / 2) : 0;
      Result.High = _VLoadVectorGatherMasked(OpSize::i128Bit, ElementLoadSize, DestHigh, MaskHigh, BaseAddr, AddrLow, Invalid(),
                                             AddrElementSize, VSIB.Scale, 0, IndexElementOffset, AddrSize, MaskAllOnesHigh);
    }

    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
    Ref Zero = LoadZeroVector(OpSize::i128Bit);
    AVX128_StoreResult_WithOpSize(Op, Op->Src[1], RefPair {.Low = Zero, .High = Zero});
    return;
  }

  RefPair Dest {};
  if (Op->Dest.IsGPR()) {
    const auto DestXMM = Op->Dest.Data.GPR.GPR - X86State::REG_XMM_0;
    Dest.Low = MaskAllOnesLow ? Invalid() : AVX128_LoadXMMRegister(DestXMM, false);
    if (UsesHighData) {
      Dest.High = MaskAllOnesHigh ? Invalid() : AVX128_LoadXMMRegister(DestXMM, true);
    }
  } else {
    Dest = AVX128_LoadSource_WithOpSize(Op, Op->Dest, Op->Flags, UsesHighData);
  }
  auto VSIB = AVX128_LoadVSIB(Op, Op->Src[0], Op->Flags, AddrElementSize, NeedsHighAddrBytes);
  RefPair Mask {};
  if (Op->Src[1].IsGPR()) {
    const auto MaskXMM = Op->Src[1].Data.GPR.GPR - X86State::REG_XMM_0;
    Mask.Low = MaskAllOnesLow ? Invalid() : AVX128_LoadXMMRegister(MaskXMM, false);
    if (UsesHighData) {
      Mask.High = MaskAllOnesHigh ? Invalid() : AVX128_LoadXMMRegister(MaskXMM, true);
    }
  } else {
    Mask = AVX128_LoadSource_WithOpSize(Op, Op->Src[1], Op->Flags, UsesHighData);
  }

  bool NeedsSVEScale = (VSIB.Scale == 2 || VSIB.Scale == 8) || (VSIB.BaseAddr == Invalid() && VSIB.Scale != 1);

  const bool NeedsExplicitSVEPath =
    CTX->HostFeatures.SupportsSVE128() && AddrElementSize == OpSize::i32Bit && ElementLoadSize == OpSize::i32Bit && NeedsSVEScale;

  RefPair Result {};
  if (NeedsExplicitSVEPath) {
    // Special case for VGATHERDPS/VPGATHERDD (32-bit addresses loading 32-bit elements) that can't use the SVE codepath.
    // The problem is due to the scale not matching SVE limitations, we need to prescale the addresses to be 64-bit.
    auto ScaleVSIBHalf = [this](Ref VSIB, Ref BaseAddr, int32_t Displacement, uint8_t Scale) -> RefVSIB {
      RefVSIB Result {};
      Result.High = _VSSHLL2(OpSize::i128Bit, OpSize::i32Bit, VSIB, FEXCore::ilog2(Scale));
      Result.Low = _VSSHLL(OpSize::i128Bit, OpSize::i32Bit, VSIB, FEXCore::ilog2(Scale));

      Result.Displacement = Displacement;
      Result.BaseAddr = BaseAddr;

      ///< Set the scale to one now that it has been prescaled as well.
      Result.Scale = 1;
      return Result;
    };

    RefVSIB VSIBLow = ScaleVSIBHalf(VSIB.Low, VSIB.BaseAddr, VSIB.Displacement, VSIB.Scale);
    RefVSIB VSIBHigh {};

    if (NeedsHighAddrBytes) {
      VSIBHigh = ScaleVSIBHalf(VSIB.High, VSIB.BaseAddr, VSIB.Displacement, VSIB.Scale);
    }

    ///< AddressElementSize is now OpSize::i64Bit
    Result = AVX128_VPGatherQPSImpl(Op, Dest.Low, Mask.Low, VSIBLow, MaskAllOnesLow);
    if (NeedsHighAddrBytes) {
      auto Res = AVX128_VPGatherQPSImpl(Op, Dest.High, Mask.High, VSIBHigh, MaskAllOnesHigh);
      Result.High = Res.Low;
    }
  } else if (IsQPS) {
    Result = AVX128_VPGatherQPSImpl(Op, Dest.Low, Mask.Low, VSIB, MaskAllOnesLow);
  } else {
    Result = AVX128_VPGatherImpl(Op, Size, ElementLoadSize, AddrElementSize, Dest, Mask, VSIB, MaskAllOnesLow, MaskAllOnesHigh);
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);

  ///< Assume non-faulting behaviour and clear the mask register.
  RefPair ZeroPair {};
  ZeroPair.Low = LoadZeroVector(OpSize::i128Bit);
  ZeroPair.High = ZeroPair.Low;
  AVX128_StoreResult_WithOpSize(Op, Op->Src[1], ZeroPair);
}

void OpDispatchBuilder::AVX128_VCVTPH2PS(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto SrcSize = IR::SizeToOpSize(IR::OpSizeToSize(DstSize) / 2);
  const auto Is128BitSrc = SrcSize == OpSize::i128Bit;
  const auto Is128BitDst = DstSize == OpSize::i128Bit;

  RefPair Src {};
  if (Op->Src[0].IsGPR()) {
    // VCVTPH2PS always reads at most the lower 128-bit XMM register.
    Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, false);
  } else {
    // In the event that a memory operand is used as the source operand,
    // the access width will always be half the size of the destination vector width
    // (i.e. 128-bit vector -> 64-bit mem, 256-bit vector -> 128-bit mem)
    Src.Low = LoadSourceFPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  }

  RefPair Result {};
  if (Is128BitSrc) {
    // Compute upper half first so Dst == Src (vcvtph2ps ymm0, xmm0) coalesces Result.Low in-place.
    Result.High = _VFCVTL2(OpSize::i128Bit, OpSize::i16Bit, Src.Low);
  }
  Result.Low = _Vector_FToF(OpSize::i128Bit, OpSize::i32Bit, Src.Low, OpSize::i16Bit);

  if (Is128BitDst) {
    Result = AVX128_Zext(Result.Low);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VCVTPS2PH(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128BitSrc = SrcSize == OpSize::i128Bit;
  const auto StoreSize = Op->Dest.IsGPR() ? OpSize::i128Bit : IR::SizeToOpSize(IR::OpSizeToSize(SrcSize) / 2);

  const auto Imm8 = Op->Src[1].Literal();
  const auto UseMXCSR = (Imm8 & 0b100) != 0;

  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128BitSrc);

  RefPair Result {};

  Ref OldFPCR {};
  if (!UseMXCSR) {
    // No ARM float conversion instructions allow passing in
    // a rounding mode as an immediate. All of them depend on
    // the RM field in the FPCR. And so! We have to do some ugly
    // rounding mode shuffling.
    const auto NewRMode = Imm8 & 0b11;
    OldFPCR = _PushRoundingMode(NewRMode);
  }

  Result.Low = _Vector_FToF(OpSize::i128Bit, OpSize::i16Bit, Src.Low, OpSize::i32Bit);
  if (!Is128BitSrc) {
    Result.Low = _VFCVTN2(OpSize::i128Bit, OpSize::i32Bit, Result.Low, Src.High);
  }

  if (!UseMXCSR) {
    _PopRoundingMode(OldFPCR);
  }

  // We need to zero the upper 128 bits if we're storing into a register
  if (Op->Dest.IsGPR()) {
    Result = AVX128_Zext(Result.Low);
  }

  if (!Op->Dest.IsGPR()) {
    StoreResultFPR_WithOpSize(Op, Op->Dest, Result.Low, StoreSize);
  } else {
    AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
  }
}

void OpDispatchBuilder::AVX128_VBCSTNEBF162PS(OpcodeArgs) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  Ref Src1 {};
  if (IsZeroOffsetBaseOnlyMem(Op, Op->Src[0]) || IsSVEBroadcastOffsetFoldable(Op, Op->Src[0], OpSize::i128Bit, OpSize::i16Bit)) {
    // Broadcast m16 directly into all 16-bit lanes then shift each 32-bit lane left by 16
    // (moving the duplicated bfloat16 from [15:0] to [31:16] and zeroing [15:0]).
    Src1 = EmitBroadcastFromMem(Op, Op->Src[0], OpSize::i128Bit, OpSize::i16Bit);
    Src1 = _VShlI(OpSize::i128Bit, OpSize::i32Bit, Src1, 16);
  } else {
    Src1 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i16Bit, Op->Flags);
    // bfloat16 is converted to fp32 and broadcast through the vector.
    // bfloat16->float32 is left-shift by 16.
    Src1 = _VShlI(OpSize::i128Bit, OpSize::i32Bit, Src1, 16);
    Src1 = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src1, 0);
  }

  RefPair Result {};
  Result.Low = Src1;

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = Result.Low;
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VBCSTNESH2PS(OpcodeArgs) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  auto Src1 = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::i16Bit, Op->Flags);

  // float16 is converted to fp32 and broadcast through the vector.
  Src1 = _Float_FToF(OpSize::i32Bit, OpSize::i16Bit, Src1);
  Src1 = _VDupElement(OpSize::i128Bit, OpSize::i32Bit, Src1, 0);

  RefPair Result {};
  Result.Low = Src1;

  if (Is128Bit) {
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    Result.High = Result.Low;
  }
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VCVTNEEBF162PS(OpcodeArgs, bool Even) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);

  RefPair Result {};

  if (Even) {
    // Even elements: left shift each 32-bit lane by 16.
    Result.Low = _VShlI(OpSize::i128Bit, OpSize::i32Bit, Src.Low, 16);
    Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : _VShlI(OpSize::i128Bit, OpSize::i32Bit, Src.High, 16);
  } else if (CTX->HostFeatures.SupportsSVE128()) {
    // Odd elements on SVE128: mask off lower 16 bits in one immediate AND.
    Result.Low = _VAndImm(OpSize::i128Bit, OpSize::i32Bit, Src.Low, 0xFFFF'0000U);
    Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : _VAndImm(OpSize::i128Bit, OpSize::i32Bit, Src.High, 0xFFFF'0000U);
  } else {
    // Odd elements on AdvSIMD: share one movi mask across both halves and AND in parallel with loads.
    Ref Mask = _VectorImm(OpSize::i128Bit, OpSize::i64Bit, 0b1100'1100, 0, true);
    Result.Low = _VAnd(OpSize::i128Bit, Src.Low, Mask);
    Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) : _VAnd(OpSize::i128Bit, Src.High, Mask);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VCVTNEEPH2PS(OpcodeArgs, bool Even) {
  const auto DstSize = GetDstSize(Op);
  const auto Is128Bit = DstSize == Core::CPUState::XMM_SSE_REG_SIZE;

  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128Bit);

  RefPair Result {};

  if (CTX->HostFeatures.SupportsSVE128()) {
    Result.Low = _Vector_FToFInterleaved(OpSize::i128Bit, OpSize::i32Bit, Src.Low, OpSize::i16Bit, !Even);
    Result.High = Is128Bit ? LoadZeroVector(OpSize::i128Bit) :
                             _Vector_FToFInterleaved(OpSize::i128Bit, OpSize::i32Bit, Src.High, OpSize::i16Bit, !Even);
  } else if (Is128Bit) {
    Ref Packed = Even ? _VUnZip(OpSize::i128Bit, OpSize::i16Bit, Src.Low, Src.Low) : _VUnZip2(OpSize::i128Bit, OpSize::i16Bit, Src.Low, Src.Low);
    Result.Low = _Vector_FToF(OpSize::i128Bit, OpSize::i32Bit, Packed, OpSize::i16Bit);
    Result.High = LoadZeroVector(OpSize::i128Bit);
  } else {
    // Pack even or odd halfwords from both 128-bit halves into one register, then widen both halves in parallel.
    Ref Packed =
      Even ? _VUnZip(OpSize::i128Bit, OpSize::i16Bit, Src.Low, Src.High) : _VUnZip2(OpSize::i128Bit, OpSize::i16Bit, Src.Low, Src.High);
    Result.High = _VFCVTL2(OpSize::i128Bit, OpSize::i16Bit, Packed);
    Result.Low = _Vector_FToF(OpSize::i128Bit, OpSize::i32Bit, Packed, OpSize::i16Bit);
  }

  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

void OpDispatchBuilder::AVX128_VCVTNEPS2BF16(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto Is128BitSrc = SrcSize == OpSize::i128Bit;
  auto Src = AVX128_LoadSource_WithOpSize(Op, Op->Src[0], Op->Flags, !Is128BitSrc);

  // Convert 4 or 8 32-bits floats in to bfloat16.
  // This instruction only operates with rounding mode set to `Rounds to Nearest (even)`.

  RefPair Result {};
  Result.Low = _VBFCVTN(OpSize::i128Bit, Src.Low);
  if (!Is128BitSrc) {
    Result.Low = _VBFCVTN2(OpSize::i128Bit, Result.Low, Src.High);
  }

  Result.High = LoadZeroVector(OpSize::i128Bit);
  AVX128_StoreResult_WithOpSize(Op, Op->Dest, Result);
}

} // namespace FEXCore::IR
