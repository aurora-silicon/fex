// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/JITClass.h"

#include <FEXCore/Utils/MathUtils.h>

#include <bit>

namespace FEXCore::CPU {

#define DEF_UNOP(FEXOp, ARMOp, ScalarCase, NeedsAFP)                                                                                \
  DEF_OP(FEXOp) {                                                                                                                   \
    if constexpr (NeedsAFP) {                                                                                                       \
      EnsureAFPActive();                                                                                                            \
    }                                                                                                                               \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                    \
    const auto OpSize = IROp->Size;                                                                                                 \
                                                                                                                                    \
    const auto ElementSize = Op->Header.ElementSize;                                                                                \
    const auto Is256Bit = OpSize == IR::OpSize::i256Bit;                                                                            \
    LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__); \
    const auto SubRegSize = ConvertSubRegSize8(IROp);                                                                               \
                                                                                                                                    \
    const auto Dst = GetVReg(Node);                                                                                                 \
    const auto Src = GetVReg(Op->Vector);                                                                                           \
                                                                                                                                    \
    if (HostSupportsSVE256 && Is256Bit) {                                                                                           \
      ARMOp(SubRegSize, Dst.Z(), PRED_TMP_32B.Merging(), Src.Z());                                                                  \
    } else {                                                                                                                        \
      if (ElementSize == OpSize && ScalarCase) {                                                                                    \
        ARMOp(SubRegSize, Dst.D(), Src.D());                                                                                        \
      } else {                                                                                                                      \
        ARMOp(SubRegSize, Dst.Q(), Src.Q());                                                                                        \
      }                                                                                                                             \
    }                                                                                                                               \
  }

#define DEF_BITOP(FEXOp, ARMOp, IsIdempotent, IsSelfZero)                                                                           \
  DEF_OP(FEXOp) {                                                                                                                   \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                    \
    const auto OpSize = IROp->Size;                                                                                                 \
    const auto Is256Bit = OpSize == IR::OpSize::i256Bit;                                                                            \
    const auto Is128Bit = OpSize == IR::OpSize::i128Bit;                                                                            \
    LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__); \
                                                                                                                                    \
    const auto Dst = GetVReg(Node);                                                                                                 \
    const auto Vector1 = GetVReg(Op->Vector1);                                                                                      \
    const auto Vector2 = GetVReg(Op->Vector2);                                                                                      \
                                                                                                                                    \
    if (Vector1 == Vector2) {                                                                                                       \
      if constexpr (IsSelfZero) {                                                                                                   \
        movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);                                                                           \
        return;                                                                                                                     \
      } else if constexpr (IsIdempotent) {                                                                                          \
        if (HostSupportsSVE256 && Is256Bit) {                                                                                       \
          if (Dst != Vector1) {                                                                                                     \
            mov(Dst.Z(), Vector1.Z());                                                                                              \
          }                                                                                                                         \
        } else if (Is128Bit) {                                                                                                      \
          if (HostSupportsSVE256 || Dst != Vector1) {                                                                               \
            mov(Dst.Q(), Vector1.Q());                                                                                              \
          }                                                                                                                         \
        } else {                                                                                                                    \
          mov(Dst.D(), Vector1.D());                                                                                                \
        }                                                                                                                           \
        return;                                                                                                                     \
      }                                                                                                                             \
    }                                                                                                                               \
                                                                                                                                    \
    if (HostSupportsSVE256 && Is256Bit) {                                                                                           \
      ARMOp(Dst.Z(), Vector1.Z(), Vector2.Z());                                                                                     \
    } else if (Is128Bit) {                                                                                                          \
      ARMOp(Dst.Q(), Vector1.Q(), Vector2.Q());                                                                                     \
    } else {                                                                                                                        \
      ARMOp(Dst.D(), Vector1.D(), Vector2.D());                                                                                     \
    }                                                                                                                               \
  }

#define DEF_BINOP(FEXOp, ARMOp)                                                                                                     \
  DEF_OP(FEXOp) {                                                                                                                   \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                    \
    const auto OpSize = IROp->Size;                                                                                                 \
                                                                                                                                    \
    const auto Is256Bit = OpSize == IR::OpSize::i256Bit;                                                                            \
    LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__); \
    const auto SubRegSize = ConvertSubRegSize8(IROp);                                                                               \
                                                                                                                                    \
    const auto Dst = GetVReg(Node);                                                                                                 \
    const auto Vector1 = GetVReg(Op->Vector1);                                                                                      \
    const auto Vector2 = GetVReg(Op->Vector2);                                                                                      \
                                                                                                                                    \
    if (HostSupportsSVE256 && Is256Bit) {                                                                                           \
      ARMOp(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());                                                                         \
    } else {                                                                                                                        \
      ARMOp(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());                                                                         \
    }                                                                                                                               \
  }

#define DEF_ZIPOP(FEXOp, ARMOp)                                                                                                     \
  DEF_OP(FEXOp) {                                                                                                                   \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                    \
    const auto OpSize = IROp->Size;                                                                                                 \
                                                                                                                                    \
    const auto SubRegSize = ConvertSubRegSize8(IROp);                                                                               \
    const auto Is256Bit = OpSize == IR::OpSize::i256Bit;                                                                            \
    LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__); \
                                                                                                                                    \
    const auto Dst = GetVReg(Node);                                                                                                 \
    const auto VectorLower = GetVReg(Op->VectorLower);                                                                              \
    const auto VectorUpper = GetVReg(Op->VectorUpper);                                                                              \
                                                                                                                                    \
    if (HostSupportsSVE256 && Is256Bit) {                                                                                           \
      ARMOp(SubRegSize, Dst.Z(), VectorLower.Z(), VectorUpper.Z());                                                                 \
    } else {                                                                                                                        \
      if (OpSize == IR::OpSize::i64Bit) {                                                                                           \
        ARMOp(SubRegSize, Dst.D(), VectorLower.D(), VectorUpper.D());                                                               \
      } else {                                                                                                                      \
        ARMOp(SubRegSize, Dst.Q(), VectorLower.Q(), VectorUpper.Q());                                                               \
      }                                                                                                                             \
    }                                                                                                                               \
  }

#define DEF_FUNOP(FEXOp, ARMOp, NeedsAFP)                                                                                           \
  DEF_OP(FEXOp) {                                                                                                                   \
    if constexpr (NeedsAFP) {                                                                                                       \
      EnsureAFPActive();                                                                                                            \
    }                                                                                                                               \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                    \
    const auto OpSize = IROp->Size;                                                                                                 \
                                                                                                                                    \
    const auto ElementSize = Op->Header.ElementSize;                                                                                \
    const auto SubRegSize = ConvertSubRegSize248(IROp);                                                                             \
    const auto Is256Bit = OpSize == IR::OpSize::i256Bit;                                                                            \
    LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__); \
                                                                                                                                    \
    const auto Dst = GetVReg(Node);                                                                                                 \
    const auto Src = GetVReg(Op->Vector);                                                                                           \
                                                                                                                                    \
    if (HostSupportsSVE256 && Is256Bit) {                                                                                           \
      ARMOp(SubRegSize, Dst.Z(), PRED_TMP_32B.Merging(), Src.Z());                                                                  \
    } else {                                                                                                                        \
      if (ElementSize == OpSize) {                                                                                                  \
        switch (ElementSize) {                                                                                                      \
        case IR::OpSize::i16Bit: {                                                                                                  \
          ARMOp(Dst.H(), Src.H());                                                                                                  \
          break;                                                                                                                    \
        }                                                                                                                           \
        case IR::OpSize::i32Bit: {                                                                                                  \
          ARMOp(Dst.S(), Src.S());                                                                                                  \
          break;                                                                                                                    \
        }                                                                                                                           \
        case IR::OpSize::i64Bit: {                                                                                                  \
          ARMOp(Dst.D(), Src.D());                                                                                                  \
          break;                                                                                                                    \
        }                                                                                                                           \
        default: break;                                                                                                             \
        }                                                                                                                           \
      } else {                                                                                                                      \
        ARMOp(SubRegSize, Dst.Q(), Src.Q());                                                                                        \
      }                                                                                                                             \
    }                                                                                                                               \
  }

#define DEF_FBINOP(FEXOp, ARMOp)                                                                                                    \
  DEF_OP(FEXOp) {                                                                                                                   \
    EnsureAFPActive();                                                                                                              \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                    \
    const auto OpSize = IROp->Size;                                                                                                 \
                                                                                                                                    \
    const auto ElementSize = Op->Header.ElementSize;                                                                                \
    const auto SubRegSize = ConvertSubRegSize248(IROp);                                                                             \
    const auto Is256Bit = OpSize == IR::OpSize::i256Bit;                                                                            \
    LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__); \
    const auto IsScalar = ElementSize == OpSize;                                                                                    \
                                                                                                                                    \
    const auto Dst = GetVReg(Node);                                                                                                 \
    const auto Vector1 = GetVReg(Op->Vector1);                                                                                      \
    const auto Vector2 = GetVReg(Op->Vector2);                                                                                      \
                                                                                                                                    \
    if (HostSupportsSVE256 && Is256Bit) {                                                                                           \
      ARMOp(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());                                                                         \
    } else {                                                                                                                        \
      if (IsScalar) {                                                                                                               \
        switch (ElementSize) {                                                                                                      \
        case IR::OpSize::i16Bit: {                                                                                                  \
          ARMOp(Dst.H(), Vector1.H(), Vector2.H());                                                                                 \
          break;                                                                                                                    \
        }                                                                                                                           \
        case IR::OpSize::i32Bit: {                                                                                                  \
          ARMOp(Dst.S(), Vector1.S(), Vector2.S());                                                                                 \
          break;                                                                                                                    \
        }                                                                                                                           \
        case IR::OpSize::i64Bit: {                                                                                                  \
          ARMOp(Dst.D(), Vector1.D(), Vector2.D());                                                                                 \
          break;                                                                                                                    \
        }                                                                                                                           \
        default: break;                                                                                                             \
        }                                                                                                                           \
      } else if (OpSize == IR::OpSize::i64Bit) {                                                                                    \
        ARMOp(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());                                                                       \
      } else {                                                                                                                      \
        ARMOp(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());                                                                       \
      }                                                                                                                             \
    }                                                                                                                               \
  }

#define DEF_FBINOP_SCALAR_INSERT(FEXOp, ARMOp)                                                                                \
  DEF_OP(FEXOp) {                                                                                                             \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                              \
    const auto ElementSize = Op->Header.ElementSize;                                                                          \
    const auto SubRegSize = ConvertSubRegSizePair248(IROp);                                                                   \
                                                                                                                              \
    auto ScalarEmit = [this, SubRegSize](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2) { \
      ARMOp(SubRegSize.Scalar, Dst, Src1, Src2);                                                                              \
    };                                                                                                                        \
                                                                                                                              \
    const auto Dst = GetVReg(Node);                                                                                           \
    const auto Vector1 = GetVReg(Op->Vector1);                                                                                \
    const auto Vector2 = GetVReg(Op->Vector2);                                                                                \
                                                                                                                              \
    VFScalarOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector1, Vector2);                         \
  }

#define DEF_FMAOP_SCALAR_INSERT(FEXOp, ARMOp)                                                                                \
  DEF_OP(FEXOp) {                                                                                                            \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                             \
    const auto ElementSize = Op->Header.ElementSize;                                                                         \
                                                                                                                             \
    auto ScalarEmit = [this, ElementSize](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2, \
                                          ARMEmitter::VRegister Src3) {                                                      \
      if (ElementSize == IR::OpSize::i16Bit) {                                                                               \
        ARMOp(Dst.H(), Src1.H(), Src2.H(), Src3.H());                                                                        \
      } else if (ElementSize == IR::OpSize::i32Bit) {                                                                        \
        ARMOp(Dst.S(), Src1.S(), Src2.S(), Src3.S());                                                                        \
      } else if (ElementSize == IR::OpSize::i64Bit) {                                                                        \
        ARMOp(Dst.D(), Src1.D(), Src2.D(), Src3.D());                                                                        \
      }                                                                                                                      \
    };                                                                                                                       \
                                                                                                                             \
    const auto Dst = GetVReg(Node);                                                                                          \
    const auto Upper = GetVReg(Op->Upper);                                                                                   \
    const auto Vector1 = GetVReg(Op->Vector1);                                                                               \
    const auto Vector2 = GetVReg(Op->Vector2);                                                                               \
    const auto Addend = GetVReg(Op->Addend);                                                                                 \
                                                                                                                             \
    VFScalarFMAOperation(IROp->Size, ElementSize, ScalarEmit, Dst, Upper, Vector1, Vector2, Addend);                         \
  }

DEF_UNOP(VAbs, abs, true, false)
DEF_UNOP(VPopcount, cnt, true, false)
DEF_UNOP(VNeg, neg, false, false)
DEF_UNOP(VFNeg, fneg, false, true)

DEF_BITOP(VAnd, and_, true, false)
DEF_BITOP(VAndn, bic, false, true)
DEF_BITOP(VOr, orr, true, false)
DEF_BITOP(VXor, eor, false, true)

DEF_OP(VEor3) {
  LOGMAN_THROW_A_FMT(HostSupportsSHA3, "Need FEAT_SHA3 for {}", __func__);
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "Unsupported size {} in {}", IROp->Size, __func__);

  const auto Op = IROp->C<IR::IROp_VEor3>();
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Vector3 = GetVReg(Op->Vector3);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 || Dst != Vector3) {
      mov(Dst.Q(), Vector3.Q());
    }
    return;
  }
  if (Vector1 == Vector3) {
    if (HostSupportsSVE256 || Dst != Vector2) {
      mov(Dst.Q(), Vector2.Q());
    }
    return;
  }
  if (Vector2 == Vector3) {
    if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  eor3(Dst, Vector1, Vector2, Vector3);
}

DEF_OP(VBcax) {
  LOGMAN_THROW_A_FMT(HostSupportsSHA3, "Need FEAT_SHA3 for {}", __func__);
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "Unsupported size {} in {}", IROp->Size, __func__);

  const auto Op = IROp->C<IR::IROp_VBcax>();
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Vector3 = GetVReg(Op->Vector3);

  if (Vector2 == Vector3) {
    // V1 ^ (V2 & ~V2) == V1.
    if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }
  if (Vector1 == Vector2) {
    // V1 ^ (V1 & ~V3) == V1 & V3.
    and_(Dst.Q(), Vector1.Q(), Vector3.Q());
    return;
  }
  if (Vector1 == Vector3) {
    // V3 ^ (V2 & ~V3) == V2 | V3.
    orr(Dst.Q(), Vector2.Q(), Vector3.Q());
    return;
  }

  bcax(Dst, Vector1, Vector2, Vector3);
}

DEF_OP(VBlendMask) {
  const auto Op = IROp->C<IR::IROp_VBlendMask>();
  const auto Dst = GetVReg(Node);
  const auto VectorFalse = GetVReg(Op->VectorFalse);
  const auto VectorTrue = GetVReg(Op->VectorTrue);
  const auto VectorMask = GetVReg(Op->VectorMask);

  if (VectorTrue == VectorFalse) {
    if (HostSupportsSVE256 || Dst != VectorFalse) {
      mov(Dst.Q(), VectorFalse.Q());
    }
    return;
  }

  if (VectorMask == VectorTrue) {
    // (M & M) | (~M & F) == M | F
    orr(Dst.Q(), VectorMask.Q(), VectorFalse.Q());
    return;
  }

  if (VectorMask == VectorFalse) {
    // (M & T) | (~M & M) == M & T
    and_(Dst.Q(), VectorMask.Q(), VectorTrue.Q());
    return;
  }

  if (Dst == VectorMask) {
    bsl(Dst.Q(), VectorTrue.Q(), VectorFalse.Q());
  } else if (Dst == VectorTrue) {
    bif(Dst.Q(), VectorFalse.Q(), VectorMask.Q());
  } else {
    if (Dst != VectorFalse) {
      mov(Dst.Q(), VectorFalse.Q());
    }
    bit(Dst.Q(), VectorTrue.Q(), VectorMask.Q());
  }
}

DEF_OP(VUABD) {
  const auto Op = IROp->C<IR::IROp_VUABD>();
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  if (Vector1 == Vector2) {
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
    return;
  }
  uabd(ConvertSubRegSize8(IROp), Dst.Q(), Vector1.Q(), Vector2.Q());
}

DEF_OP(VSQDMulH) {
  const auto Op = IROp->C<IR::IROp_VSQDMulH>();
  sqdmulh(ConvertSubRegSize8(IROp), GetVReg(Node).Q(), GetVReg(Op->Vector1).Q(), GetVReg(Op->Vector2).Q());
}

DEF_BINOP(VAdd, add)
DEF_OP(VSub) {
  const auto Op = IROp->C<IR::IROp_VSub>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    sub(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());
  } else {
    sub(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
  }
}
#define DEF_BINOP_SELFZERO(FEXOp, ARMOp)                                                                                            \
  DEF_OP(FEXOp) {                                                                                                                   \
    const auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                    \
    const auto OpSize = IROp->Size;                                                                                                 \
                                                                                                                                    \
    const auto Is256Bit = OpSize == IR::OpSize::i256Bit;                                                                            \
    LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__); \
    const auto SubRegSize = ConvertSubRegSize8(IROp);                                                                               \
                                                                                                                                    \
    const auto Dst = GetVReg(Node);                                                                                                 \
    const auto Vector1 = GetVReg(Op->Vector1);                                                                                      \
    const auto Vector2 = GetVReg(Op->Vector2);                                                                                      \
                                                                                                                                    \
    if (Vector1 == Vector2) {                                                                                                       \
      movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);                                                                             \
      return;                                                                                                                       \
    }                                                                                                                               \
                                                                                                                                    \
    if (HostSupportsSVE256 && Is256Bit) {                                                                                           \
      ARMOp(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());                                                                         \
    } else {                                                                                                                        \
      ARMOp(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());                                                                         \
    }                                                                                                                               \
  }

DEF_BINOP(VUQAdd, uqadd)
DEF_BINOP_SELFZERO(VUQSub, uqsub)
DEF_BINOP(VSQAdd, sqadd)
DEF_BINOP_SELFZERO(VSQSub, sqsub)

DEF_ZIPOP(VZip, zip1)
DEF_ZIPOP(VZip2, zip2)
DEF_ZIPOP(VUnZip, uzp1)
DEF_ZIPOP(VUnZip2, uzp2)
DEF_ZIPOP(VTrn, trn1)
DEF_ZIPOP(VTrn2, trn2)

DEF_FUNOP(VFSqrt, fsqrt, true)
DEF_FUNOP(VFAbs, fabs, true)

DEF_FBINOP(VFAdd, fadd)
DEF_FBINOP(VFSub, fsub)
DEF_FBINOP(VFMul, fmul)

DEF_FBINOP_SCALAR_INSERT(VFAddScalarInsert, fadd)
DEF_FBINOP_SCALAR_INSERT(VFSubScalarInsert, fsub)
DEF_FBINOP_SCALAR_INSERT(VFMulScalarInsert, fmul)
DEF_FBINOP_SCALAR_INSERT(VFDivScalarInsert, fdiv)

DEF_FMAOP_SCALAR_INSERT(VFMLAScalarInsert, fmadd)
DEF_FMAOP_SCALAR_INSERT(VFMLSScalarInsert, fnmsub)
DEF_FMAOP_SCALAR_INSERT(VFNMLAScalarInsert, fmsub)
DEF_FMAOP_SCALAR_INSERT(VFNMLSScalarInsert, fnmadd)

void Arm64JITCore::VFScalarFMAOperation(IR::OpSize OpSize, IR::OpSize ElementSize, ScalarFMAOpCaller ScalarEmit, ARMEmitter::VRegister Dst,
                                        ARMEmitter::VRegister Upper, ARMEmitter::VRegister Vector1, ARMEmitter::VRegister Vector2,
                                        ARMEmitter::VRegister Addend) {
  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i16Bit || ElementSize == IR::OpSize::i32Bit || ElementSize == IR::OpSize::i64Bit, "Invalid "
                                                                                                                                  "size");
  EnsureAFPActive();
  if (OpSize == ElementSize) {
    // Upper bits are either known zero (without FEAT_AFP, scalar ops zero them) or proven dead.
    ScalarEmit(Dst, Vector1, Vector2, Addend);
    return;
  }

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "256-bit unsupported", __func__);

  if (HostSupportsAFP && Upper == Addend) {
    // Under FEAT_AFP (FPCR.NEP == 1), 3-input scalar FMA copies upper bits [127:esize] directly from Va (Addend).
    ScalarEmit(Dst, Vector1, Vector2, Addend);
    return;
  }

  const auto SubRegSize = ARMEmitter::ToVectorSizePair(ElementSize == IR::OpSize::i16Bit ? ARMEmitter::SubRegSize::i16Bit :
                                                       ElementSize == IR::OpSize::i32Bit ? ARMEmitter::SubRegSize::i32Bit :
                                                                                           ARMEmitter::SubRegSize::i64Bit);

  if (ElementSize == IR::OpSize::i64Bit && Dst != Upper) {
    // One insert of the upper half replaces a move and an insert of the result.
    ScalarEmit(Dst, Vector1, Vector2, Addend);
    ins(SubRegSize.Vector, Dst.Q(), 1, Upper.Q(), 1);
    return;
  }

  // Either AFP is unavailable or Upper != Addend; emit into a temporary first so Dst aliasing inputs cannot clobber them.
  ScalarEmit(VTMP1, Vector1, Vector2, Addend);
  if (Dst != Upper) {
    mov(Dst.Q(), Upper.Q());
  }
  ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
}

// VFScalarOperation performs the operation described through ScalarEmit between Vector1 and Vector2,
// storing it into Dst. This is a scalar operation, so the only lowest element of each vector is used for the operation.
// The result is stored into the destination. The untouched bits of the destination come from Vector1, unless it's a 256 vector
// and ZeroUpperBits is true, in which case the upper bits are zero.
void Arm64JITCore::VFScalarOperation(IR::OpSize OpSize, IR::OpSize ElementSize, bool ZeroUpperBits, ScalarBinaryOpCaller ScalarEmit,
                                     ARMEmitter::VRegister Dst, ARMEmitter::VRegister Vector1, ARMEmitter::VRegister Vector2,
                                     bool HardwareMergesUpper) {
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  LOGMAN_THROW_A_FMT(Is256Bit || !ZeroUpperBits, "128-bit operation doesn't support ZeroUpperBits in {}", __func__);

  // Bit of a tricky detail.
  // The upper bits of the destination comes from Vector1.
  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i16Bit || ElementSize == IR::OpSize::i32Bit || ElementSize == IR::OpSize::i64Bit, "Invalid "
                                                                                                                                  "size");
  EnsureAFPActive();
  if (OpSize == ElementSize) {
    // Upper bits are either known zero (without FEAT_AFP, scalar ops zero them) or proven dead.
    ScalarEmit(Dst, Vector1, Vector2);
    return;
  }

  if (HostSupportsAFP && HardwareMergesUpper && (!Is256Bit || ZeroUpperBits)) {
    // Under FEAT_AFP (FPCR.NEP == 1), supported 2-input scalar FP ops copy upper bits [127:esize]
    // directly from Vector1 into Dst (and zero [VL-1:128] on SVE), regardless of register aliasing.
    ScalarEmit(Dst, Vector1, Vector2);
    return;
  }

  const auto SubRegSize = ARMEmitter::ToVectorSizePair(ElementSize == IR::OpSize::i16Bit ? ARMEmitter::SubRegSize::i16Bit :
                                                       ElementSize == IR::OpSize::i32Bit ? ARMEmitter::SubRegSize::i32Bit :
                                                                                           ARMEmitter::SubRegSize::i64Bit);

  constexpr auto Predicate = ARMEmitter::PReg::p0;

  if (!HostSupportsAFP && (!Is256Bit || ZeroUpperBits) && ElementSize == IR::OpSize::i64Bit && Dst != Vector1) {
    // One insert of the upper half replaces a move and an insert of the result.
    // ScalarEmit writes Dst last, so it may alias Vector2.
    // On SVE256 with ZeroUpperBits, the AdvSIMD INS also zeroes Z[Dst][VL-1:128].
    ScalarEmit(Dst, Vector1, Vector2);
    ins(SubRegSize.Vector, Dst.Q(), 1, Vector1.Q(), 1);
    return;
  }

  if (Dst == Vector1) {
    if (ZeroUpperBits) {
      // When zeroing the upper 128-bits we just use an ASIMD move.
      mov(Dst.Q(), Vector1.Q());
    }

    if (HostSupportsAFP) {
      // If the host CPU supports AFP then scalar does an insert without modifying upper bits.
      ScalarEmit(Dst, Vector1, Vector2);
    } else {
      // If AFP is unsupported then the operation result goes in to a temporary.
      // and then it gets inserted.
      ScalarEmit(VTMP1, Vector1, Vector2);
      if (!ZeroUpperBits && Is256Bit) {
        ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
        mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
      } else {
        ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
      }
    }
  } else if (Dst != Vector2) { // Dst different from both Vector1 and Vector2
    if (Is256Bit && !ZeroUpperBits) {
      mov(Dst.Z(), Vector1.Z());
    } else {
      mov(Dst.Q(), Vector1.Q());
    }

    if (HostSupportsAFP) {
      ScalarEmit(Dst, Vector1, Vector2);
    } else {
      ScalarEmit(VTMP1, Vector1, Vector2);
      if (!ZeroUpperBits && Is256Bit) {
        ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
        mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
      } else {
        ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
      }
    }
  } else { // Dst same as Vector2

    ScalarEmit(VTMP1, Vector1, Vector2);

    if (!ZeroUpperBits && Is256Bit) {
      mov(Dst.Z(), Vector1.Z());
      ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
      mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
    } else {
      mov(Dst.Q(), Vector1.Q());
      ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
    }
  }
}

// Similarly to VFScalarOperation it performs the operation described through ScalarEmit operating on Vector2.
// However the result of the scalar operation is inserted into Vector1 and moved to Destination.
// The untouched bits of the destination come from Vector1, unless it's a 256 vector
// and ZeroUpperBits is true, in which case the upper bits are zero.
void Arm64JITCore::VFScalarUnaryOperation(IR::OpSize OpSize, IR::OpSize ElementSize, bool ZeroUpperBits, ScalarUnaryOpCaller ScalarEmit,
                                          ARMEmitter::VRegister Dst, ARMEmitter::VRegister Vector1,
                                          std::variant<ARMEmitter::VRegister, ARMEmitter::Register> Vector2) {
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  LOGMAN_THROW_A_FMT(Is256Bit || !ZeroUpperBits, "128-bit operation doesn't support ZeroUpperBits in {}", __func__);

  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i16Bit || ElementSize == IR::OpSize::i32Bit || ElementSize == IR::OpSize::i64Bit, "Invalid "
                                                                                                                                  "size");
  EnsureAFPActive();
  if (OpSize == ElementSize) {
    // Upper bits are either known zero (without FEAT_AFP, scalar ops zero them) or proven dead.
    ScalarEmit(Dst, Vector2);
    return;
  }

  const auto SubRegSize = ARMEmitter::ToVectorSizePair(ElementSize == IR::OpSize::i16Bit ? ARMEmitter::SubRegSize::i16Bit :
                                                       ElementSize == IR::OpSize::i32Bit ? ARMEmitter::SubRegSize::i32Bit :
                                                                                           ARMEmitter::SubRegSize::i64Bit);

  constexpr auto Predicate = ARMEmitter::PReg::p0;
  bool DstOverlapsVector2 = false;
  if (const auto* Vector2Reg = std::get_if<ARMEmitter::VRegister>(&Vector2)) {
    DstOverlapsVector2 = Dst == *Vector2Reg;
  }

  if ((!Is256Bit || ZeroUpperBits) && ElementSize == IR::OpSize::i64Bit && Dst != Vector1 && (!HostSupportsAFP || DstOverlapsVector2)) {
    // One insert of the upper half replaces a move and an insert of the result.
    // ScalarEmit writes Dst last, so it may alias Vector2.
    // On SVE256 with ZeroUpperBits, the AdvSIMD INS also zeroes Z[Dst][VL-1:128].
    ScalarEmit(Dst, Vector2);
    ins(SubRegSize.Vector, Dst.Q(), 1, Vector1.Q(), 1);
    return;
  }

  if (Dst == Vector1) {
    if (HostSupportsAFP) { // or Dst (here Dst == Vector1)
      // Under FEAT_AFP, scalar writes V[Dst, 128] (preserving [127:esize] and zeroing [VL-1:128] on SVE).
      ScalarEmit(Dst, Vector2);
    } else {
      // If AFP is unsupported then the operation result goes in to a temporary.
      // and then it gets inserted (AdvSIMD INS also zeroes [VL-1:128] when ZeroUpperBits is true).
      ScalarEmit(VTMP1, Vector2);
      if (!ZeroUpperBits && Is256Bit) {
        ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
        mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
      } else {
        ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
      }
    }
  } else if (!DstOverlapsVector2) {
    if (!ZeroUpperBits && Is256Bit) {
      mov(Dst.Z(), Vector1.Z());
    } else {
      mov(Dst.Q(), Vector1.Q());
    }

    if (HostSupportsAFP) {
      ScalarEmit(Dst, Vector2);
    } else {
      ScalarEmit(VTMP1, Vector2);
      if (!ZeroUpperBits && Is256Bit) {
        ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
        mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
      } else {
        ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
      }
    }
  } else {
    // Destination intersects Vector2, can't do anything optimal in this case.
    // Do the scalar operation first and then move and insert.
    ScalarEmit(VTMP1, Vector2);

    if (!ZeroUpperBits && Is256Bit) {
      mov(Dst.Z(), Vector1.Z());
      ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
      mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
    } else {
      mov(Dst.Q(), Vector1.Q());
      ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
    }
  }
}

DEF_OP(VFMinScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFMinScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);

  auto ScalarEmit = [this, SubRegSize](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2) {
    if (HostSupportsAFP) {
      // AFP.AH lets fmin behave like x86 min
      fmin(SubRegSize.Scalar, Dst, Src1, Src2);
    } else {
      // Only take the first operand if it is strictly less. Otherwise take
      // the second. This emulates all the weird x86 rules for signed zero and
      // NaNs. No, they're not IEEE-754 semantics.
      fcmp(SubRegSize.Scalar, Src1, Src2);
      fcsel(SubRegSize.Scalar, Dst, Src1, Src2, ARMEmitter::Condition::CC_MI);
    }
  };

  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (!HostSupportsAFP && Vector1 == Vector2) {
    // Without FEAT_AFP, fcmp(x, x) + fcsel(x, x) always selects Vector1 unchanged (preserving NaN/-0.0).
    if (IROp->Size == ElementSize) {
      fmov(SubRegSize.Scalar, Dst, Vector1);
    } else if (HostSupportsSVE256 && IROp->Size == IR::OpSize::i256Bit && !Op->ZeroUpperBits) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  VFScalarOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector1, Vector2);
}

DEF_OP(VFMaxScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFMaxScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);

  // AFP can make this more optimal.
  auto ScalarEmit = [this, SubRegSize](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2) {
    if (HostSupportsAFP) {
      // AFP.AH lets fmax behave like x86 max
      fmax(SubRegSize.Scalar, Dst, Src1, Src2);
    } else {
      // Only take the first operand if it is strictly greater. See fmin.
      fcmp(SubRegSize.Scalar, Src1, Src2);
      fcsel(SubRegSize.Scalar, Dst, Src1, Src2, ARMEmitter::Condition::CC_GT);
    }
  };

  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (!HostSupportsAFP && Vector1 == Vector2) {
    // Without FEAT_AFP, fcmp(x, x) + fcsel(x, x) always selects Vector1 unchanged (preserving NaN/-0.0).
    if (IROp->Size == ElementSize) {
      fmov(SubRegSize.Scalar, Dst, Vector1);
    } else if (HostSupportsSVE256 && IROp->Size == IR::OpSize::i256Bit && !Op->ZeroUpperBits) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  VFScalarOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector1, Vector2);
}

DEF_OP(VFSqrtScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFSqrtScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);

  auto ScalarEmit = [this, SubRegSize](ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);
    fsqrt(SubRegSize.Scalar, Dst, Src);
  };

  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  VFScalarUnaryOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector1, Vector2);
}

DEF_OP(VFRSqrtScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFRSqrtScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const bool Is256Bit = IROp->Size == IR::OpSize::i256Bit;
  const bool IsScalar = IROp->Size == ElementSize;
  const bool UpperOverwrittenByIns = (!Is256Bit || Op->ZeroUpperBits) && ElementSize == IR::OpSize::i64Bit && Dst != Vector1 && Dst == Vector2;
  auto ScalarEmit = [this, SubRegSize, IsScalar, UpperOverwrittenByIns](ARMEmitter::VRegister Dst,
                                                                        std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);

    fmov(SubRegSize.Scalar, VTMP1.Q(), 1.0f);
    fsqrt(SubRegSize.Scalar, VTMP2, Src);
    // When VFScalarUnaryOperation writes into VTMP1 (or overwrites upper bits via INS immediately),
    // skip preserving upper bits in Dst to avoid a redundant self-insert or dead INS.
    if (HostSupportsAFP && !IsScalar && !UpperOverwrittenByIns && Dst != VTMP1) {
      fdiv(SubRegSize.Scalar, VTMP1, VTMP1, VTMP2);
      ins(SubRegSize.Vector, Dst, 0, VTMP1, 0);
    } else {
      fdiv(SubRegSize.Scalar, Dst, VTMP1, VTMP2);
    }
  };

  auto ScalarEmitRPRES = [this, SubRegSize](ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);
    frsqrte(SubRegSize.Scalar, Dst.D(), Src.D());
  };

  std::array<ScalarUnaryOpCaller, 2> Handlers = {
    ScalarEmit,
    ScalarEmitRPRES,
  };
  const auto HandlerIndex = ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES ? 1 : 0;

  VFScalarUnaryOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, Handlers[HandlerIndex], Dst, Vector1, Vector2);
}

DEF_OP(VFRecpScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFRecpScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const bool Is256Bit = IROp->Size == IR::OpSize::i256Bit;
  const bool IsScalar = IROp->Size == ElementSize;
  const bool UpperOverwrittenByIns = (!Is256Bit || Op->ZeroUpperBits) && ElementSize == IR::OpSize::i64Bit && Dst != Vector1 && Dst == Vector2;
  auto ScalarEmit = [this, SubRegSize, IsScalar, UpperOverwrittenByIns](ARMEmitter::VRegister Dst,
                                                                        std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);

    fmov(SubRegSize.Scalar, VTMP1.Q(), 1.0f);
    // When VFScalarUnaryOperation writes into VTMP1 (or overwrites upper bits via INS immediately),
    // skip preserving upper bits in Dst to avoid a redundant self-insert or dead INS.
    if (HostSupportsAFP && !IsScalar && !UpperOverwrittenByIns && Dst != VTMP1) {
      fdiv(SubRegSize.Scalar, VTMP1, VTMP1, Src);
      ins(SubRegSize.Vector, Dst, 0, VTMP1, 0);
    } else {
      fdiv(SubRegSize.Scalar, Dst, VTMP1, Src);
    }
  };

  auto ScalarEmitRPRES = [this, SubRegSize](ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);
    frecpe(SubRegSize.Scalar, Dst, Src);
  };

  std::array<ScalarUnaryOpCaller, 2> Handlers = {
    ScalarEmit,
    ScalarEmitRPRES,
  };
  const auto HandlerIndex = ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES ? 1 : 0;

  VFScalarUnaryOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, Handlers[HandlerIndex], Dst, Vector1, Vector2);
}

DEF_OP(VFToFScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFToFScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const uint16_t Conv = (IR::OpSizeToSize(Op->Header.ElementSize) << 8) | IR::OpSizeToSize(Op->SrcElementSize);

  auto ScalarEmit = [this, Conv](ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);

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
  };

  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  VFScalarUnaryOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector1, Vector2);
}

DEF_OP(VSToFVectorInsert) {
  const auto Op = IROp->C<IR::IROp_VSToFVectorInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto HasTwoElements = Op->HasTwoElements;

  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i32Bit || ElementSize == IR::OpSize::i64Bit, "Invalid size");
  if (HasTwoElements) {
    LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i32Bit, "Can't have two elements for 8-byte size");
  }

  auto ScalarEmit = [this, ElementSize, HasTwoElements](ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);
    if (ElementSize == IR::OpSize::i32Bit) {
      if (HasTwoElements) {
        scvtf(ARMEmitter::SubRegSize::i32Bit, Dst.D(), Src.D());
      } else {
        scvtf(ARMEmitter::ScalarRegSize::i32Bit, Dst.S(), Src.S());
      }
    } else {
      scvtf(ARMEmitter::ScalarRegSize::i64Bit, Dst.D(), Src.D());
    }
  };

  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  // Claim the element size is 8-bytes.
  // Might be scalar 8-byte (cvtsi2ss xmm0, rax)
  // Might be vector i32v2 (cvtpi2ps xmm0, mm0)
  if (!HasTwoElements) {
    VFScalarUnaryOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector1, Vector2);
    return;
  }

  // Dealing with the odd case of this being actually a vector operation rather than scalar.
  EnsureAFPActive();
  const auto Is256Bit = IROp->Size == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  constexpr auto Predicate = ARMEmitter::PReg::p0;

  if (!Op->ZeroUpperBits && Is256Bit) {
    ScalarEmit(VTMP1, Vector2);
    if (Dst != Vector1) {
      mov(Dst.Z(), Vector1.Z());
    }
    ptrue(ARMEmitter::SubRegSize::i64Bit, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
    mov(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Predicate.Merging(), VTMP1.Z());
  } else if (Dst != Vector1) {
    // Convert directly into Dst (safe even when Dst == Vector2), then insert the upper 64 bits.
    // On SVE256 with ZeroUpperBits, AdvSIMD INS also zeroes Z[Dst][VL-1:128].
    ScalarEmit(Dst, Vector2);
    ins(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 1, Vector1.Q(), 1);
  } else {
    ScalarEmit(VTMP1, Vector2);
    ins(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0, VTMP1.Q(), 0);
  }
}

DEF_OP(VSToFGPRInsert) {
  const auto Op = IROp->C<IR::IROp_VSToFGPRInsert>();

  const auto ElementSize = Op->Header.ElementSize;
  const uint16_t Conv = (IR::OpSizeToSize(ElementSize) << 8) | IR::OpSizeToSize(Op->SrcElementSize);

  auto ScalarEmit = [this, Conv](ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::Register>(&SrcVar);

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
    default: LOGMAN_MSG_A_FMT("Unhandled conversion mask: Mask=0x{:04x}", Conv); break;
    }
  };


  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto GPR = GetReg(Op->Src);

  VFScalarUnaryOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector, GPR);
}

DEF_OP(VFToIScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFToIScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto RoundMode = Op->Round;

  auto ScalarEmit = [this, SubRegSize, RoundMode](ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar) {
    auto Src = *std::get_if<ARMEmitter::VRegister>(&SrcVar);

    switch (RoundMode) {
    case IR::RoundMode::Nearest: frintn(SubRegSize.Scalar, Dst, Src); break;
    case IR::RoundMode::NegInfinity: frintm(SubRegSize.Scalar, Dst, Src); break;
    case IR::RoundMode::PosInfinity: frintp(SubRegSize.Scalar, Dst, Src); break;
    case IR::RoundMode::TowardsZero: frintz(SubRegSize.Scalar, Dst, Src); break;
    case IR::RoundMode::Host: frinti(SubRegSize.Scalar, Dst, Src); break;
    }
  };

  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  VFScalarUnaryOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, ScalarEmit, Dst, Vector1, Vector2);
}

DEF_OP(VFCMPScalarInsert) {
  const auto Op = IROp->C<IR::IROp_VFCMPScalarInsert>();
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);

  const auto ZeroUpperBits = Op->ZeroUpperBits;
  const auto Is256Bit = IROp->Size == IR::OpSize::i256Bit;
  const auto IsScalar = IROp->Size == ElementSize;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  LOGMAN_THROW_A_FMT(Is256Bit || !ZeroUpperBits, "128-bit operation doesn't support ZeroUpperBits in {}", __func__);

  auto ScalarEmitEQ = [this, SubRegSize](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2) {
    switch (SubRegSize.Scalar) {
    case ARMEmitter::ScalarRegSize::i16Bit: {
      fcmeq(Dst.H(), Src2.H(), Src1.H());
      break;
    }
    case ARMEmitter::ScalarRegSize::i32Bit:
    case ARMEmitter::ScalarRegSize::i64Bit: fcmeq(SubRegSize.Scalar, Dst, Src2, Src1); break;
    default: break;
    }
  };
  auto ScalarEmitLT = [this, SubRegSize](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2) {
    switch (SubRegSize.Scalar) {
    case ARMEmitter::ScalarRegSize::i16Bit: {
      fcmgt(Dst.H(), Src2.H(), Src1.H());
      break;
    }
    case ARMEmitter::ScalarRegSize::i32Bit:
    case ARMEmitter::ScalarRegSize::i64Bit: fcmgt(SubRegSize.Scalar, Dst, Src2, Src1); break;
    default: break;
    }
  };
  auto ScalarEmitLE = [this, SubRegSize](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2) {
    switch (SubRegSize.Scalar) {
    case ARMEmitter::ScalarRegSize::i16Bit: {
      fcmge(Dst.H(), Src2.H(), Src1.H());
      break;
    }
    case ARMEmitter::ScalarRegSize::i32Bit:
    case ARMEmitter::ScalarRegSize::i64Bit: fcmge(SubRegSize.Scalar, Dst, Src2, Src1); break;
    default: break;
    }
  };
  auto ScalarEmitUNO = [this, SubRegSize, ZeroUpperBits, Is256Bit, IsScalar](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1,
                                                                             ARMEmitter::VRegister Src2) {
    switch (SubRegSize.Scalar) {
    case ARMEmitter::ScalarRegSize::i16Bit: {
      fcmge(VTMP1.H(), Src1.H(), Src2.H());
      fcmgt(VTMP2.H(), Src2.H(), Src1.H());
      break;
    }
    case ARMEmitter::ScalarRegSize::i32Bit:
    case ARMEmitter::ScalarRegSize::i64Bit:
      fcmge(SubRegSize.Scalar, VTMP1, Src1, Src2);
      fcmgt(SubRegSize.Scalar, VTMP2, Src2, Src1);
      break;
    default: break;
    }
    // fcmge(a, b) and fcmgt(b, a) are mutually exclusive masks (0 or ~0), so they are equal
    // iff both are 0 (unordered). Compare at ElementSize so upper lanes under FPCR.NEP cannot interfere.
    auto EmitEqMask = [this, SubRegSize](ARMEmitter::VRegister Out) {
      if (SubRegSize.Scalar == ARMEmitter::ScalarRegSize::i64Bit) {
        cmeq(ARMEmitter::ScalarRegSize::i64Bit, Out, VTMP1, VTMP2);
      } else {
        cmeq(SubRegSize.Vector, Out.D(), VTMP1.D(), VTMP2.D());
      }
    };

    if (IsScalar) {
      EmitEqMask(Dst);
      return;
    }

    // If the destination is a temporary then it is going to do an insert after the operation.
    // This means this operation can avoid a redundant insert in this case.
    const bool DstIsTemp = Dst == VTMP1;

    EmitEqMask(VTMP1);

    if (!DstIsTemp) {
      // If the destination doesn't overlap VTMP1, then we need to insert the final result.
      // This only happens in the case that the host supports AFP, or if there is nothing to insert into.
      if (!ZeroUpperBits && Is256Bit) {
        constexpr auto Predicate = ARMEmitter::PReg::p0;
        ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
        mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
      } else {
        ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
      }
    }
  };
  auto ScalarEmitNEQ = [this, SubRegSize, ZeroUpperBits, Is256Bit, IsScalar](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1,
                                                                             ARMEmitter::VRegister Src2) {
    if (IsScalar) {
      switch (SubRegSize.Scalar) {
      case ARMEmitter::ScalarRegSize::i16Bit: fcmeq(Dst.H(), Src2.H(), Src1.H()); break;
      case ARMEmitter::ScalarRegSize::i32Bit:
      case ARMEmitter::ScalarRegSize::i64Bit: fcmeq(SubRegSize.Scalar, Dst, Src2, Src1); break;
      default: break;
      }
      mvn(ARMEmitter::SubRegSize::i8Bit, Dst.D(), Dst.D());
      return;
    }
    switch (SubRegSize.Scalar) {
    case ARMEmitter::ScalarRegSize::i16Bit: {
      fcmeq(VTMP1.H(), Src2.H(), Src1.H());
      break;
    }
    case ARMEmitter::ScalarRegSize::i32Bit:
    case ARMEmitter::ScalarRegSize::i64Bit: fcmeq(SubRegSize.Scalar, VTMP1, Src2, Src1); break;
    default: break;
    }
    // If the destination is a temporary then it is going to do an insert after the operation.
    // This means this operation can avoid a redundant insert in this case.
    const bool DstIsTemp = Dst == VTMP1;

    // Invert directly in VTMP1.
    mvn(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());

    if (!DstIsTemp) {
      // If the destination doesn't overlap VTMP1, then we need to insert the final result.
      // This only happens in the case that the host supports AFP, or if there is nothing to insert into.
      if (!ZeroUpperBits && Is256Bit) {
        constexpr auto Predicate = ARMEmitter::PReg::p0;
        ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
        mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
      } else {
        ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
      }
    }
  };
  auto ScalarEmitORD = [this, SubRegSize, ZeroUpperBits, Is256Bit, IsScalar](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1,
                                                                             ARMEmitter::VRegister Src2) {
    switch (SubRegSize.Scalar) {
    case ARMEmitter::ScalarRegSize::i16Bit: {
      fcmge(VTMP1.H(), Src1.H(), Src2.H());
      fcmgt(VTMP2.H(), Src2.H(), Src1.H());
      break;
    }
    case ARMEmitter::ScalarRegSize::i32Bit:
    case ARMEmitter::ScalarRegSize::i64Bit:
      fcmge(SubRegSize.Scalar, VTMP1, Src1, Src2);
      fcmgt(SubRegSize.Scalar, VTMP2, Src2, Src1);
      break;
    default: break;
    }
    if (IsScalar) {
      orr(Dst.D(), VTMP1.D(), VTMP2.D());
      return;
    }
    // If the destination is a temporary then it is going to do an insert after the operation.
    // This means this operation can avoid a redundant insert in this case.
    const bool DstIsTemp = Dst == VTMP1;

    // Combine results directly in VTMP1.
    orr(VTMP1.D(), VTMP1.D(), VTMP2.D());

    if (!DstIsTemp) {
      // If the destination doesn't overlap VTMP1, then we need to insert the final result.
      // This only happens in the case that the host supports AFP, or if there is nothing to insert into.
      if (!ZeroUpperBits && Is256Bit) {
        constexpr auto Predicate = ARMEmitter::PReg::p0;
        ptrue(SubRegSize.Vector, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
        mov(SubRegSize.Vector, Dst.Z(), Predicate.Merging(), VTMP1.Z());
      } else {
        ins(SubRegSize.Vector, Dst.Q(), 0, VTMP1.Q(), 0);
      }
    }
  };

  std::array<ScalarBinaryOpCaller, 6> Funcs = {{
    ScalarEmitEQ,
    ScalarEmitLT,
    ScalarEmitLE,
    ScalarEmitUNO,
    ScalarEmitNEQ,
    ScalarEmitORD,
  }};

  // Bit of a tricky detail.
  // The upper bits of the destination comes from the first source.
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  // Self-compare fast paths: x < x is always false (0), x is ordered with itself iff x == x (not NaN),
  // and unordered with itself iff !(x == x).
  if (!HostSupportsAFP && Vector1 == Vector2 && Op->Op == IR::FloatCompareOp::LT) {
    if (IsScalar) {
      movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
      return;
    }
    if (!Is256Bit || ZeroUpperBits) {
      if (Dst != Vector1) {
        mov(Dst.Q(), Vector1.Q());
      }
      // On SVE256 with ZeroUpperBits, AdvSIMD INS also architecturally zeroes Z[Dst][VL-1:128].
      ins(SubRegSize.Vector, Dst, 0, ARMEmitter::Reg::zr);
      return;
    }
  }

  const auto EffectiveOp = (Vector1 == Vector2 && Op->Op == IR::FloatCompareOp::ORD) ? IR::FloatCompareOp::EQ :
                           (Vector1 == Vector2 && Op->Op == IR::FloatCompareOp::UNO) ? IR::FloatCompareOp::NEQ :
                                                                                       Op->Op;

  if (!IsScalar && ElementSize == IR::OpSize::i64Bit && Dst != Vector1 && (!Is256Bit || ZeroUpperBits)) {
    if (EffectiveOp == IR::FloatCompareOp::NEQ) {
      EnsureAFPActive();
      fcmeq(SubRegSize.Scalar, Dst, Vector2, Vector1);
      mvn(ARMEmitter::SubRegSize::i8Bit, Dst.D(), Dst.D());
      ins(SubRegSize.Vector, Dst.Q(), 1, Vector1.Q(), 1);
      return;
    }
    if (EffectiveOp == IR::FloatCompareOp::ORD) {
      EnsureAFPActive();
      fcmge(SubRegSize.Scalar, VTMP1, Vector1, Vector2);
      fcmgt(SubRegSize.Scalar, VTMP2, Vector2, Vector1);
      orr(Dst.D(), VTMP1.D(), VTMP2.D());
      ins(SubRegSize.Vector, Dst.Q(), 1, Vector1.Q(), 1);
      return;
    }
    if (EffectiveOp == IR::FloatCompareOp::UNO) {
      EnsureAFPActive();
      fcmge(SubRegSize.Scalar, VTMP1, Vector1, Vector2);
      fcmgt(SubRegSize.Scalar, VTMP2, Vector2, Vector1);
      cmeq(ARMEmitter::ScalarRegSize::i64Bit, Dst, VTMP1, VTMP2);
      ins(SubRegSize.Vector, Dst.Q(), 1, Vector1.Q(), 1);
      return;
    }
  }

  // EQ/LT/LE (and self-ORD mapped to EQ) emit a single scalar FCMEQ/FCMGT/FCMGE with Src1 as Vm,
  // which copies upper bits [127:esize] from Vm under FPCR.NEP == 1. UNO/NEQ/ORD compute into VTMP1/VTMP2 and insert.
  const bool HardwareMergesUpper =
    EffectiveOp == IR::FloatCompareOp::EQ || EffectiveOp == IR::FloatCompareOp::LT || EffectiveOp == IR::FloatCompareOp::LE;

  VFScalarOperation(IROp->Size, ElementSize, Op->ZeroUpperBits, Funcs[FEXCore::ToUnderlying(EffectiveOp)], Dst, Vector1, Vector2,
                    HardwareMergesUpper);
}

DEF_OP(VectorImm) {
  const auto Op = IROp->C<IR::IROp_VectorImm>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  if (Op->Do64BitExpansion) {
    LOGMAN_THROW_A_FMT(!Is256Bit, "64-bit expansion unsupported on 256-bit operations.");
  }
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);

  if (HostSupportsSVE256 && Is256Bit) {
    LOGMAN_THROW_A_FMT(Op->ShiftAmount == 0, "SVE VectorImm doesn't support a shift");
    if (ElementSize > IR::OpSize::i8Bit && (Op->Immediate & 0x80)) {
      if (IsImmLogical(Op->Immediate, IR::OpSizeAsBits(ElementSize))) {
        dupm(SubRegSize, Dst.Z(), Op->Immediate);
      } else {
        // SVE dup uses sign extension where VectorImm wants zext
        LoadConstant(ARMEmitter::Size::i64Bit, TMP1, Op->Immediate);
        dup(SubRegSize, Dst.Z(), TMP1);
      }
    } else {
      dup_imm(SubRegSize, Dst.Z(), static_cast<int8_t>(Op->Immediate));
    }
  } else {
    if (!Op->Do64BitExpansion && ElementSize == IR::OpSize::i64Bit) {
      const uint64_t Val = static_cast<uint64_t>(Op->Immediate) << Op->ShiftAmount;
      const uint32_t ByteShift = Val != 0 ? (static_cast<uint32_t>(std::countr_zero(Val)) & ~7U) : 0;
      const uint64_t ByteVal = Val >> ByteShift;
      if (Val == 0 || (Op->Immediate == 0xFF && (Op->ShiftAmount & 7) == 0)) {
        // Pure-SIMD 64-bit MOVI encodes any value whose bytes are each 0x00 or 0xFF.
        movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Val);
      } else if (ByteVal <= 0xFF) {
        // Pure-SIMD synthesis for any single-byte 64-bit constant: replicate the shifted byte
        // into both 32-bit halves with MOVI.4S, then shift into the target 32-bit half with USHR/SHL.2D.
        if (ByteShift < 32) {
          movi(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), ByteVal, ByteShift);
          ushr(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Dst.Q(), 32);
        } else {
          movi(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), ByteVal, ByteShift - 32);
          shl(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Dst.Q(), 32);
        }
      } else {
        // movi with 64bit element size doesn't do what we want here
        LoadConstant(ARMEmitter::Size::i64Bit, TMP1, Val);
        dup(SubRegSize, Dst.Q(), TMP1.R());
      }
    } else {
      uint64_t Imm = Op->Immediate;
      if (Op->Do64BitExpansion) {
        // Need to manually expand the immediate for this case.
        Imm = 0;
        for (size_t i = 0; i < 8; ++i) {
          if ((Op->Immediate >> i) & 1) {
            Imm |= (0xFFULL << (i * 8));
          }
        }
      }
      movi(SubRegSize, Dst.Q(), Imm, Op->ShiftAmount);
    }
  }
}

DEF_OP(LoadNamedVectorConstant) {
  const auto Op = IROp->C<IR::IROp_LoadNamedVectorConstant>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const bool CanUseSVEFullWidth =
    (OpSize == IR::OpSize::i256Bit && HostSupportsSVE256) || (OpSize == IR::OpSize::i128Bit && HostSupportsSVE128 && !HostSupportsSVE256);

  switch (Op->Constant) {
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO: movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0); return;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_I32:
    if (OpSize == IR::OpSize::i256Bit && HostSupportsSVE256) {
      dupm(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), 0x8000'0000U);
      return;
    } else if (OpSize == IR::OpSize::i128Bit) {
      movi(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), 0x80, 24);
      return;
    } else if (OpSize == IR::OpSize::i64Bit || OpSize == IR::OpSize::i32Bit) {
      movi(ARMEmitter::SubRegSize::i32Bit, Dst.D(), 0x80, 24);
      return;
    }
    break;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_I64:
    if (CanUseSVEFullWidth) {
      dupm(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), 0x8000'0000'0000'0000ULL);
      return;
    }
    break;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PADDSUBPS_INVERT:
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PADDSUBPS_INVERT_UPPER:
    if (CanUseSVEFullWidth) {
      dupm(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), 0x0000'0000'8000'0000ULL);
      return;
    }
    break;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PSUBADDPS_INVERT:
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_PSUBADDPS_INVERT_UPPER:
    if (CanUseSVEFullWidth) {
      dupm(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), 0x8000'0000'0000'0000ULL);
      return;
    }
    break;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U16_INDEX:
    if (CanUseSVEFullWidth) {
      index(ARMEmitter::SubRegSize::i16Bit, Dst.Z(), 0, 1);
      return;
    }
    break;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_INCREMENTAL_U8_INDEX:
    if (OpSize == IR::OpSize::i128Bit && HostSupportsSVE128 && !HostSupportsSVE256) {
      index(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), 0, 1);
      return;
    }
    break;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I32:
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I32_UPPER:
    if (OpSize == IR::OpSize::i128Bit) {
      movi(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), 0x4F, 24);
      return;
    } else if (OpSize == IR::OpSize::i64Bit || OpSize == IR::OpSize::i32Bit) {
      movi(ARMEmitter::SubRegSize::i32Bit, Dst.D(), 0x4F, 24);
      return;
    }
    break;
  case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I64:
    if (OpSize == IR::OpSize::i128Bit) {
      movi(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), 0x5F, 24);
      return;
    } else if (OpSize == IR::OpSize::i64Bit || OpSize == IR::OpSize::i32Bit) {
      movi(ARMEmitter::SubRegSize::i32Bit, Dst.D(), 0x5F, 24);
      return;
    }
    break;
  default:
    // Intentionally doing nothing.
    break;
  }

  if (HostSupportsSVE128) {
    switch (Op->Constant) {
    case FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_MOVMSKPS_SHIFT: index(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), 0, 1); return;
    default:
      // Intentionally doing nothing.
      break;
    }
  }
  // Load the pointer.
  auto GenerateMemOperand = [this](IR::OpSize OpSize, uint32_t NamedConstant, ARMEmitter::Register Base) {
    const auto ConstantOffset = ARRAY_OFFSETOF(FEXCore::Core::CpuStateFrame, Pointers.NamedVectorConstants, NamedConstant);

    if (ConstantOffset <= 255 || // Unscaled 9-bit signed
        ((ConstantOffset & (IR::OpSizeToSize(OpSize) - 1)) == 0 &&
         FEXCore::DividePow2(ConstantOffset, IR::OpSizeToSize(OpSize)) <= 4095)) /* 12-bit unsigned scaled */ {
      return ARMEmitter::ExtendedMemOperand(Base.X(), ARMEmitter::IndexType::OFFSET, ConstantOffset);
    }

    ldr(TMP1, STATE_PTR_IDX(CpuStateFrame, Pointers.NamedVectorConstantPointers, NamedConstant));
    return ARMEmitter::ExtendedMemOperand(TMP1, ARMEmitter::IndexType::OFFSET, 0);
  };

  if (OpSize == IR::OpSize::i256Bit) {
    // Handle SVE 32-byte variant upfront.
    ldr(TMP1, STATE_PTR_IDX(CpuStateFrame, Pointers.NamedVectorConstantPointers, Op->Constant));
    ld1b<ARMEmitter::SubRegSize::i8Bit>(Dst.Z(), PRED_TMP_32B.Zeroing(), TMP1, 0);
    return;
  }

  auto MemOperand = GenerateMemOperand(OpSize, Op->Constant, STATE);
  switch (OpSize) {
  case IR::OpSize::i8Bit: ldrb(Dst, MemOperand); break;
  case IR::OpSize::i16Bit: ldrh(Dst, MemOperand); break;
  case IR::OpSize::i32Bit: ldr(Dst.S(), MemOperand); break;
  case IR::OpSize::i64Bit: ldr(Dst.D(), MemOperand); break;
  case IR::OpSize::i128Bit: ldr(Dst.Q(), MemOperand); break;
  default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, OpSize); break;
  }
}
DEF_OP(LoadNamedVectorIndexedConstant) {
  const auto Op = IROp->C<IR::IROp_LoadNamedVectorIndexedConstant>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);

  // Materialize 64-bit / 128-bit word-mask LUT entries (DPPS_MASK, DPPD_MASK, PBLENDW) without
  // the 2-load pointer chase (ldr ptr + ldr q). Symmetric and low-half masks take 1 movi;
  // asymmetric 128-bit masks take 2 pure-SIMD instructions (movi d + zip1 .16b) with 0 loads.
  if ((OpSize == IR::OpSize::i128Bit || OpSize == IR::OpSize::i64Bit) && (Op->Index & 0xF) == 0) {
    const uint32_t Entry = Op->Index >> 4;
    uint8_t WordMask = 0;
    bool HasWordMask = false;

    switch (Op->Constant) {
    case FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPS_MASK:
      if (Entry < 16) {
        WordMask = static_cast<uint8_t>(
          ((Entry & 0x1U) ? 0x03U : 0U) | ((Entry & 0x2U) ? 0x0CU : 0U) | ((Entry & 0x4U) ? 0x30U : 0U) | ((Entry & 0x8U) ? 0xC0U : 0U));
        HasWordMask = true;
      }
      break;
    case FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_DPPD_MASK:
      if (Entry < 4) {
        WordMask = static_cast<uint8_t>(((Entry & 0x1U) ? 0x0FU : 0U) | ((Entry & 0x2U) ? 0xF0U : 0U));
        HasWordMask = true;
      }
      break;
    case FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PBLENDW:
      if (Entry < 256) {
        WordMask = static_cast<uint8_t>(Entry);
        HasWordMask = true;
      }
      break;
    default: break;
    }

    if (HasWordMask) {
      constexpr auto ExpandWordMask64 = [](uint8_t Nibble) -> uint64_t {
        uint64_t Mask = 0;
        for (size_t i = 0; i < 4; ++i) {
          if (Nibble & (1U << i)) {
            Mask |= 0xFFFFULL << (i * 16);
          }
        }
        return Mask;
      };
      constexpr auto ExpandByteMask64 = [](uint8_t ByteBits) -> uint64_t {
        uint64_t Mask = 0;
        for (size_t i = 0; i < 8; ++i) {
          if (ByteBits & (1U << i)) {
            Mask |= 0xFFULL << (i * 8);
          }
        }
        return Mask;
      };

      const uint8_t Lo4 = WordMask & 0xFU;
      const uint8_t Hi4 = (WordMask >> 4) & 0xFU;

      if (OpSize == IR::OpSize::i64Bit) {
        movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), ExpandWordMask64(Lo4));
        return;
      }

      if (Lo4 == Hi4) {
        movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), ExpandWordMask64(Lo4));
        return;
      }
      if (Hi4 == 0) {
        movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), ExpandWordMask64(Lo4));
        return;
      }

      movi(ARMEmitter::SubRegSize::i64Bit, Dst.D(), ExpandByteMask64(WordMask));
      zip1(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), Dst.Q(), Dst.Q());
      return;
    }
  }

  // Load the pointer.
  ldr(TMP1, STATE_PTR_IDX(CpuStateFrame, Pointers.IndexedNamedVectorConstantPointers, Op->Constant));

  switch (OpSize) {
  case IR::OpSize::i8Bit: ldrb(Dst, TMP1, Op->Index); break;
  case IR::OpSize::i16Bit: ldrh(Dst, TMP1, Op->Index); break;
  case IR::OpSize::i32Bit: ldr(Dst.S(), TMP1, Op->Index); break;
  case IR::OpSize::i64Bit: ldr(Dst.D(), TMP1, Op->Index); break;
  case IR::OpSize::i128Bit: ldr(Dst.Q(), TMP1, Op->Index); break;
  case IR::OpSize::i256Bit: {
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, Op->Index);
    ld1b<ARMEmitter::SubRegSize::i8Bit>(Dst.Z(), PRED_TMP_32B.Zeroing(), TMP1, 0);
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, OpSize); break;
  }
}

DEF_OP(VMov) {
  const auto Op = IROp->C<IR::IROp_VMov>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto Source = GetVReg(Op->Source);

  switch (OpSize) {
  case IR::OpSize::i8Bit: {
    dup(ARMEmitter::ScalarRegSize::i8Bit, Dst, Source, 0);
    break;
  }
  case IR::OpSize::i16Bit: {
    dup(ARMEmitter::ScalarRegSize::i16Bit, Dst, Source, 0);
    break;
  }
  case IR::OpSize::i32Bit: {
    dup(ARMEmitter::ScalarRegSize::i32Bit, Dst, Source, 0);
    break;
  }
  case IR::OpSize::i64Bit: {
    mov(Dst.D(), Source.D());
    break;
  }
  case IR::OpSize::i128Bit: {
    if (HostSupportsSVE256 || Dst.Idx() != Source.Idx()) {
      mov(Dst.Q(), Source.Q());
    }
    break;
  }
  case IR::OpSize::i256Bit: {
    // NOTE: If, in the distant future we support larger moves, or registers
    //       (*cough* AVX-512 *cough*) make sure to change this to treat
    //       256-bit moves with zero extending behavior instead of doing only
    //       a regular SVE move into a 512-bit register.
    if (Dst.Idx() != Source.Idx()) {
      mov(Dst.Z(), Source.Z());
    }
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unknown Op Size: {}", OpSize); break;
  }
}

DEF_OP(VAddP) {
  const auto Op = IROp->C<IR::IROp_VAddP>();
  const auto OpSize = IROp->Size;
  const auto IsScalar = OpSize == IR::OpSize::i64Bit;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();

    // SVE ADDP is a destructive operation, so we need a temporary if
    // the destination and the lower vector don't alias.
    auto LHS = Dst;
    if (Dst != VectorLower) {
      movprfx(VTMP1.Z(), VectorLower.Z());
      LHS = VTMP1;
    }

    // Unlike Adv. SIMD's version of ADDP, which acts like it concats the
    // upper vector onto the end of the lower vector and then performs
    // pairwise addition, the SVE version actually interleaves the
    // results of the pairwise addition (gross!), so we need to undo that.
    addp(SubRegSize, LHS.Z(), Pred, LHS.Z(), VectorUpper.Z());

    if (VectorLower == VectorUpper) {
      // Even and odd pairwise sums are identical when both inputs are equal, so UZP1 already
      // packs both halves into Dst without needing UZP2 + SPLICE.
      uzp1(SubRegSize, Dst.Z(), LHS.Z(), LHS.Z());
    } else {
      // Extract the upper half first, since Dst may alias the LHS.
      uzp2(SubRegSize, VTMP2.Z(), LHS.Z(), LHS.Z());
      uzp1(SubRegSize, Dst.Z(), LHS.Z(), LHS.Z());

      // Merge upper half with lower half.
      splice<ARMEmitter::OpType::Destructive>(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), PRED_TMP_16B, Dst.Z(), VTMP2.Z());
    }
  } else {
    if (IsScalar) {
      addp(SubRegSize, Dst.D(), VectorLower.D(), VectorUpper.D());
    } else {
      addp(SubRegSize, Dst.Q(), VectorLower.Q(), VectorUpper.Q());
    }
  }
}

DEF_OP(VUMaxP) {
  const auto Op = IROp->C<IR::IROp_VUMaxP>();
  const auto OpSize = IROp->Size;
  const auto IsScalar = OpSize == IR::OpSize::i64Bit;
  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i64Bit || OpSize == IR::OpSize::i128Bit, "Unsupported {} size: {}", __func__, OpSize);
  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (IsScalar) {
    umaxp(SubRegSize, Dst.D(), VectorLower.D(), VectorUpper.D());
  } else {
    umaxp(SubRegSize, Dst.Q(), VectorLower.Q(), VectorUpper.Q());
  }
}

DEF_OP(VOrn) {
  const auto Op = IROp->C<IR::IROp_VOrn>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 && Is256Bit) {
      dup_imm(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), -1);
    } else if (Is128Bit) {
      movi(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), 0xFF);
    } else {
      movi(ARMEmitter::SubRegSize::i8Bit, Dst.D(), 0xFF);
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    if (Dst == Vector1) {
      bsl2n(Dst.Z(), Dst.Z(), Vector2.Z(), Dst.Z());
    } else if (Dst == Vector2) {
      const auto Pred = PRED_TMP_32B.Merging();
      not_(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), Pred, Dst.Z());
      orr(Dst.Z(), Vector1.Z(), Dst.Z());
    } else {
      movprfx(Dst.Z(), Vector1.Z());
      bsl2n(Dst.Z(), Dst.Z(), Vector2.Z(), Vector1.Z());
    }
  } else if (Is128Bit) {
    orn(Dst.Q(), Vector1.Q(), Vector2.Q());
  } else {
    orn(Dst.D(), Vector1.D(), Vector2.D());
  }
}

DEF_OP(VFAddV) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFAddV>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (OpSize == IR::OpSize::i64Bit) {
    LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i32Bit, "Only 32-bit element size supported for 64-bit VFAddV");
    faddp(ARMEmitter::ScalarRegSize::i32Bit, Dst, Vector);
    return;
  }

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit || OpSize == IR::OpSize::i256Bit, "Only AVX and SSE size supported");
  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();
    faddv(SubRegSize.Vector, Dst, Pred, Vector.Z());
  } else if (HostSupportsSVE128) {
    const auto Pred = PRED_TMP_16B.Merging();
    faddv(SubRegSize.Vector, Dst, Pred, Vector.Z());
  } else {
    // ASIMD doesn't support faddv, need to use multiple faddp to match behaviour.
    if (ElementSize == IR::OpSize::i32Bit) {
      faddp(SubRegSize.Vector, Dst.Q(), Vector.Q(), Vector.Q());
      faddp(SubRegSize.Scalar, Dst, Dst);
    } else {
      faddp(SubRegSize.Scalar, Dst, Vector);
    }
  }
}

DEF_OP(VAddV) {
  const auto Op = IROp->C<IR::IROp_VAddV>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    if (ElementSize == IR::OpSize::i64Bit) {
      const auto Mask = PRED_TMP_32B.Zeroing();
      uaddv(SubRegSize.Vector, Dst.D(), Mask, Vector.Z());
    } else {
      // UADDV accumulates into a 64-bit scalar D register; scalar DUP copies lane 0 at ElementSize
      // and architecturally zeroes all upper bits [VL-1:esize] to match AdvSIMD ADDV wrapping.
      uaddv(SubRegSize.Vector, Dst.D(), PRED_TMP_32B, Vector.Z());
      dup(SubRegSize.Scalar, Dst, Dst, 0);
    }
  } else {
    if (ElementSize == IR::OpSize::i64Bit) {
      addp(SubRegSize.Scalar, Dst, Vector);
    } else {
      addv(SubRegSize.Vector, Dst.Q(), Vector.Q());
    }
  }
}

DEF_OP(VUMinV) {
  const auto Op = IROp->C<IR::IROp_VUMinV>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B;
    uminv(SubRegSize, Dst, Pred, Vector.Z());
  } else {
    // Vector
    uminv(SubRegSize, Dst.Q(), Vector.Q());
  }
}

DEF_OP(VUMaxV) {
  const auto Op = IROp->C<IR::IROp_VUMaxV>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B;
    umaxv(SubRegSize, Dst, Pred, Vector.Z());
  } else {
    // Vector
    umaxv(SubRegSize, Dst.Q(), Vector.Q());
  }
}

DEF_OP(VURAvg) {
  const auto Op = IROp->C<IR::IROp_VURAvg>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    // Unsigned rounding average (x + x + 1) >> 1 == x unconditionally.
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    // Trivial cases where we already have source data to be averaged in
    // the destination register. We can just do the operation in place.
    if (Dst == Vector1) {
      urhadd(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
    } else if (Dst == Vector2) {
      urhadd(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector1.Z());
    } else {
      // SVE URHADD is a destructive operation, but we know that
      // we don't have any source/destination aliasing happening here
      // so we can safely move one of the source operands into the destination.
      movprfx(Dst.Z(), Vector1.Z());
      urhadd(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
    }
  } else {
    urhadd(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
  }
}

DEF_OP(VFAddP) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFAddP>();
  const auto OpSize = IROp->Size;

  const auto IsScalar = OpSize == IR::OpSize::i64Bit;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubRegSize = ConvertSubRegSize248(IROp);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();

    // SVE FADDP is a destructive operation, so we need a temporary if
    // the destination and the lower vector don't alias.
    auto LHS = Dst;
    if (Dst != VectorLower) {
      movprfx(VTMP1.Z(), VectorLower.Z());
      LHS = VTMP1;
    }

    // Unlike Adv. SIMD's version of FADDP, which acts like it concats the
    // upper vector onto the end of the lower vector and then performs
    // pairwise addition, the SVE version actually interleaves the
    // results of the pairwise addition (gross!), so we need to undo that.
    faddp(SubRegSize, LHS.Z(), Pred, LHS.Z(), VectorUpper.Z());

    if (VectorLower == VectorUpper) {
      // Even and odd pairwise sums are identical when both inputs are equal, so UZP1 already
      // packs both halves into Dst without needing UZP2 + SPLICE.
      uzp1(SubRegSize, Dst.Z(), LHS.Z(), LHS.Z());
    } else {
      // Extract the upper half first, since Dst may alias LHS.
      uzp2(SubRegSize, VTMP2.Z(), LHS.Z(), LHS.Z());
      uzp1(SubRegSize, Dst.Z(), LHS.Z(), LHS.Z());

      // Merge upper half with lower half.
      splice<ARMEmitter::OpType::Destructive>(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), PRED_TMP_16B, Dst.Z(), VTMP2.Z());
    }
  } else if (IsScalar) {
    faddp(SubRegSize, Dst.D(), VectorLower.D(), VectorUpper.D());
  } else {
    faddp(SubRegSize, Dst.Q(), VectorLower.Q(), VectorUpper.Q());
  }
}

DEF_OP(VFDiv) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFDiv>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    if (Dst == Vector1) {
      // Trivial case where we already have source data to be divided in the
      // destination register. We can just divide by Vector2 and be done with it.
      fdiv(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
    } else if (Dst == Vector2) {
      // Reversed divide computes Vector1 / Dst in place without a temporary.
      fdivr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector1.Z());
    } else {
      // If no registers alias the destination, then we can move directly
      // into the destination and then divide.
      movprfx(Dst.Z(), Vector1.Z());
      fdiv(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
    }
  } else {
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fdiv(Dst.H(), Vector1.H(), Vector2.H());
        break;
      }
      case IR::OpSize::i32Bit: {
        fdiv(Dst.S(), Vector1.S(), Vector2.S());
        break;
      }
      case IR::OpSize::i64Bit: {
        fdiv(Dst.D(), Vector1.D(), Vector2.D());
        break;
      }
      default: break;
      }
    } else {
      fdiv(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
    }
  }
}

DEF_OP(VFMin) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFMin>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  // NOTE: We don't directly use FMIN** here for any of the implementations,
  //       because it has undesirable NaN handling behavior (it sets
  //       entries either to the incoming NaN value*, or the default NaN
  //       depending on FPCR flags set). We want behavior that sets NaN
  //       entries to zero for the comparison result.
  //
  // * - Not exactly (differs slightly with SNaNs), but close enough for the explanation
  // ** - Unless the host supports AFP.AH, which allows FMIN/FMAX to select the second source element as expected of x86.

  if (!HostSupportsAFP && Vector1 == Vector2) {
    // Without FEAT_AFP, fcmgt + bit/bif (or SVE fcmgt + sel) never flushes input denormals and
    // always selects the second operand unmodified (including NaNs and signed zeroes). Under
    // FEAT_AFP, fall through to fmin so MXCSR DAZ denormal-to-zero flushing is preserved.
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else {
      LOGMAN_THROW_A_FMT(!IsScalar, "should use VFMinScalarInsert instead");
      if (HostSupportsSVE256 || Dst != Vector1) {
        mov(Dst.Q(), Vector1.Q());
      }
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B;
    const auto ComparePred = ARMEmitter::PReg::p0;

    // Select Vector1 where Vector1 < Vector2 (i.e. Vector2 > Vector1), else Vector2
    // (preserving x86 NaN and +/-0.0 semantics where the second operand wins).
    fcmgt(SubRegSize, ComparePred, Mask.Zeroing(), Vector2.Z(), Vector1.Z());
    sel(SubRegSize, Dst.Z(), ComparePred, Vector1.Z(), Vector2.Z());
  } else {
    LOGMAN_THROW_A_FMT(!IsScalar, "should use VFMinScalarInsert instead");

    if (HostSupportsAFP) {
      // AFP.AH lets fmin behave like x86 min
      fmin(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
      return;
    }

    if (Dst == Vector1) {
      // Destination is already Vector1, need to insert Vector2 on false.
      fcmgt(SubRegSize, VTMP1.Q(), Vector2.Q(), Vector1.Q());
      bif(Dst.Q(), Vector2.Q(), VTMP1.Q());
    } else if (Dst == Vector2) {
      // Destination is already Vector2, Invert arguments and insert Vector1 on false.
      fcmgt(SubRegSize, VTMP1.Q(), Vector2.Q(), Vector1.Q());
      bit(Dst.Q(), Vector1.Q(), VTMP1.Q());
    } else {
      // Dst is not either source, need a move. Keep fcmgt into VTMP1 + 0-cycle mov + bif
      // rather than fcmgt Dst + bsl Dst so the late comparison mask feeds bif's Rm operand
      // instead of a back-to-back tied-Rd bsl dependency.
      fcmgt(SubRegSize, VTMP1.Q(), Vector2.Q(), Vector1.Q());
      mov(Dst.Q(), Vector1.Q());
      bif(Dst.Q(), Vector2.Q(), VTMP1.Q());
    }
  }
}

DEF_OP(VFMax) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFMax>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  // NOTE: See VFMin implementation for reasons why we
  //       don't just use FMAX/FMIN for these implementations.

  if (!HostSupportsAFP && Vector1 == Vector2) {
    // Without FEAT_AFP, fcmgt + bit/bif (or SVE fcmgt + sel) never flushes input denormals and
    // always selects the second operand unmodified (including NaNs and signed zeroes). Under
    // FEAT_AFP, fall through to fmax so MXCSR DAZ denormal-to-zero flushing is preserved.
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else {
      LOGMAN_THROW_A_FMT(!IsScalar, "should use VFMaxScalarInsert instead");
      if (HostSupportsSVE256 || Dst != Vector1) {
        mov(Dst.Q(), Vector1.Q());
      }
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B;
    const auto ComparePred = ARMEmitter::PReg::p0;

    // Select Vector1 where Vector1 > Vector2, else Vector2
    // (preserving x86 NaN and +/-0.0 semantics where the second operand wins).
    fcmgt(SubRegSize, ComparePred, Mask.Zeroing(), Vector1.Z(), Vector2.Z());
    sel(SubRegSize, Dst.Z(), ComparePred, Vector1.Z(), Vector2.Z());
  } else {
    LOGMAN_THROW_A_FMT(!IsScalar, "should use VFMaxScalarInsert instead");

    if (HostSupportsAFP) {
      // AFP.AH lets fmax behave like x86 max
      fmax(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
      return;
    }

    if (Dst == Vector1) {
      // Destination is already Vector1, need to insert Vector2 on true.
      fcmgt(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
      bif(Dst.Q(), Vector2.Q(), VTMP1.Q());
    } else if (Dst == Vector2) {
      // Destination is already Vector2, Invert arguments and insert Vector1 on true.
      fcmgt(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
      bit(Dst.Q(), Vector1.Q(), VTMP1.Q());
    } else {
      // Dst is not either source, need a move. Keep fcmgt into VTMP1 + 0-cycle mov + bif
      // rather than fcmgt Dst + bsl Dst so the late comparison mask feeds bif's Rm operand
      // instead of a back-to-back tied-Rd bsl dependency.
      fcmgt(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
      mov(Dst.Q(), Vector1.Q());
      bif(Dst.Q(), Vector2.Q(), VTMP1.Q());
    }
  }
}

DEF_OP(VFRecp) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFRecp>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = Op->Header.ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();

    if (ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES) {
      // RPRES gives enough precision for this.
      frecpe(SubRegSize.Vector, Dst.Z(), Vector.Z());
      return;
    }

    if (Dst != Vector) {
      fmov(SubRegSize.Vector, Dst.Z(), 1.0);
      fdiv(SubRegSize.Vector, Dst.Z(), Pred, Dst.Z(), Vector.Z());
    } else {
      fmov(SubRegSize.Vector, VTMP1.Z(), 1.0);
      fdivr(SubRegSize.Vector, Dst.Z(), Pred, Dst.Z(), VTMP1.Z());
    }
  } else {
    if (IsScalar) {
      if (ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES) {
        // RPRES gives enough precision for this.
        frecpe(SubRegSize.Scalar, Dst.S(), Vector.S());
        return;
      }

      fmov(SubRegSize.Scalar, VTMP1.Q(), 1.0f);
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fdiv(Dst.H(), VTMP1.H(), Vector.H());
        break;
      }
      case IR::OpSize::i32Bit: {
        fdiv(Dst.S(), VTMP1.S(), Vector.S());
        break;
      }
      case IR::OpSize::i64Bit: {
        fdiv(Dst.D(), VTMP1.D(), Vector.D());
        break;
      }
      default: {
        LOGMAN_MSG_A_FMT("Unexpected ElementSize for {}", __func__);
        FEX_UNREACHABLE;
      }
      }
    } else {
      if (ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES) {
        // RPRES gives enough precision for this.
        if (OpSize == IR::OpSize::i64Bit) {
          frecpe(SubRegSize.Vector, Dst.D(), Vector.D());
        } else {
          frecpe(SubRegSize.Vector, Dst.Q(), Vector.Q());
        }
        return;
      }

      fmov(SubRegSize.Vector, VTMP1.Q(), 1.0f);
      fdiv(SubRegSize.Vector, Dst.Q(), VTMP1.Q(), Vector.Q());
    }
  }
}

DEF_OP(VFRecpPrecision) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFRecpPrecision>();
  const auto OpSize = IROp->Size;
  const auto ElementSize = Op->Header.ElementSize;

  LOGMAN_THROW_A_FMT((OpSize == IR::OpSize::i64Bit || OpSize == IR::OpSize::i32Bit) && ElementSize == IR::OpSize::i32Bit,
                     "Unexpected sizes for operation.", __func__);

  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = OpSize == ElementSize;

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (IsScalar) {
    if (ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES) {
      // Not enough precision so we need to improve it with frecps
      frecpe(SubRegSize.Scalar, VTMP1.S(), Vector.S());
      frecps(SubRegSize.Scalar, VTMP2.S(), VTMP1.S(), Vector.S());
      fmul(SubRegSize.Scalar, Dst.S(), VTMP1.S(), VTMP2.S());
      return;
    }

    fmov(SubRegSize.Scalar, VTMP1.Q(), 1.0f);
    // Element size is known to be 32bits
    fdiv(Dst.S(), VTMP1.S(), Vector.S());
  } else { // Vector operation - Opsize 64bits, elementsize 32bits
    if (HostSupportsRPRES) {
      frecpe(SubRegSize.Vector, VTMP1.D(), Vector.D());
      frecps(SubRegSize.Vector, VTMP2.D(), VTMP1.D(), Vector.D());
      fmul(SubRegSize.Vector, Dst.D(), VTMP1.D(), VTMP2.D());
      return;
    }

    // No RPRES, so normal division
    fmov(SubRegSize.Vector, VTMP1.Q(), 1.0f);
    fdiv(SubRegSize.Vector, Dst.Q(), VTMP1.Q(), Vector.Q());
  }
}

DEF_OP(VFRSqrt) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFRSqrt>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();
    if (ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES) {
      // RPRES gives enough precision for this.
      frsqrte(SubRegSize.Vector, Dst.Z(), Vector.Z());
      return;
    }

    fsqrt(SubRegSize.Vector, VTMP1.Z(), Pred, Vector.Z());
    fmov(SubRegSize.Vector, Dst.Z(), 1.0);
    fdiv(SubRegSize.Vector, Dst.Z(), Pred, Dst.Z(), VTMP1.Z());
  } else {
    if (IsScalar) {
      if (ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES) {
        // RPRES gives enough precision for this.
        frsqrte(SubRegSize.Scalar, Dst.S(), Vector.S());
        return;
      }

      fmov(SubRegSize.Scalar, VTMP1.Q(), 1.0);
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fsqrt(VTMP2.H(), Vector.H());
        fdiv(Dst.H(), VTMP1.H(), VTMP2.H());
        break;
      }
      case IR::OpSize::i32Bit: {
        fsqrt(VTMP2.S(), Vector.S());
        fdiv(Dst.S(), VTMP1.S(), VTMP2.S());
        break;
      }
      case IR::OpSize::i64Bit: {
        fsqrt(VTMP2.D(), Vector.D());
        fdiv(Dst.D(), VTMP1.D(), VTMP2.D());
        break;
      }
      default: break;
      }
    } else {
      if (ElementSize == IR::OpSize::i32Bit && HostSupportsRPRES) {
        // RPRES gives enough precision for this.
        if (OpSize == IR::OpSize::i64Bit) {
          frsqrte(SubRegSize.Vector, Dst.D(), Vector.D());
        } else {
          frsqrte(SubRegSize.Vector, Dst.Q(), Vector.Q());
        }
        return;
      }

      fmov(SubRegSize.Vector, VTMP1.Q(), 1.0);
      fsqrt(SubRegSize.Vector, VTMP2.Q(), Vector.Q());
      fdiv(SubRegSize.Vector, Dst.Q(), VTMP1.Q(), VTMP2.Q());
    }
  }
}

DEF_OP(VFRSqrtPrecision) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFRSqrtPrecision>();
  const auto OpSize = IROp->Size;
  const auto ElementSize = Op->Header.ElementSize;


  LOGMAN_THROW_A_FMT((OpSize == IR::OpSize::i64Bit || OpSize == IR::OpSize::i32Bit) && ElementSize == IR::OpSize::i32Bit,
                     "Unexpected sizes for operation.", __func__);

  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (IsScalar) {
    if (HostSupportsRPRES) {
      frsqrte(SubRegSize.Scalar, VTMP1.S(), Vector.S());
      // Improve initial estimate which is not good enough.
      fmul(SubRegSize.Scalar, VTMP2.S(), VTMP1.S(), VTMP1.S());
      frsqrts(SubRegSize.Scalar, VTMP2.S(), VTMP2.S(), Vector.S());
      fmul(SubRegSize.Scalar, Dst.S(), VTMP1.S(), VTMP2.S());
      return;
    }

    fmov(SubRegSize.Scalar, VTMP1.Q(), 1.0);
    // element size is known to be 32bits
    fsqrt(VTMP2.S(), Vector.S());
    fdiv(Dst.S(), VTMP1.S(), VTMP2.S());
  } else {
    if (HostSupportsRPRES) {
      frsqrte(SubRegSize.Vector, VTMP1.D(), Vector.D());
      // Improve initial estimate which is not good enough.
      fmul(SubRegSize.Vector, VTMP2.D(), VTMP1.D(), VTMP1.D());
      frsqrts(SubRegSize.Vector, VTMP2.D(), VTMP2.D(), Vector.D());
      fmul(SubRegSize.Vector, Dst.D(), VTMP1.D(), VTMP2.D());
      return;
    }
    fmov(SubRegSize.Vector, VTMP1.Q(), 1.0);
    fsqrt(SubRegSize.Vector, VTMP2.Q(), Vector.Q());
    fdiv(SubRegSize.Vector, Dst.Q(), VTMP1.Q(), VTMP2.Q());
  }
}

DEF_OP(VNot) {
  const auto Op = IROp->C<IR::IROp_VNot>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    not_(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), PRED_TMP_32B.Merging(), Vector.Z());
  } else {
    mvn(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), Vector.Q());
  }
}

DEF_OP(VUMin) {
  const auto Op = IROp->C<IR::IROp_VUMin>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();

    // In any case where the destination aliases one of the source vectors
    // then we can just perform the UMIN in place.
    if (Dst == Vector1) {
      umin(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    } else if (Dst == Vector2) {
      umin(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector1.Z());
    } else {
      // SVE UMIN is a destructive operation, but we know nothing is
      // aliasing the destination by this point, so we can move into
      // the destination without needing a temporary.
      movprfx(Dst.Z(), Vector1.Z());
      umin(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    }
  } else {
    switch (ElementSize) {
    case IR::OpSize::i8Bit:
    case IR::OpSize::i16Bit:
    case IR::OpSize::i32Bit: {
      umin(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
      break;
    }
    case IR::OpSize::i64Bit: {
      if (Dst != Vector1 && Dst != Vector2) {
        cmhi(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
        bsl(Dst.Q(), Vector2.Q(), Vector1.Q());
      } else if (Dst == Vector1) {
        cmhi(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bit(Dst.Q(), Vector2.Q(), VTMP1.Q());
      } else {
        cmhi(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bif(Dst.Q(), Vector1.Q(), VTMP1.Q());
      }
      break;
    }
    default: break;
    }
  }
}

DEF_OP(VSMin) {
  const auto Op = IROp->C<IR::IROp_VSMin>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();

    // In any case where the destination aliases one of the source vectors
    // then we can just perform the SMIN in place.
    if (Dst == Vector1) {
      smin(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    } else if (Dst == Vector2) {
      smin(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector1.Z());
    } else {
      // SVE SMIN is a destructive operation, but we know nothing is
      // aliasing the destination by this point, so we can move into
      // the destination without needing a temporary.
      movprfx(Dst.Z(), Vector1.Z());
      smin(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    }
  } else {
    switch (ElementSize) {
    case IR::OpSize::i8Bit:
    case IR::OpSize::i16Bit:
    case IR::OpSize::i32Bit: {
      smin(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
      break;
    }
    case IR::OpSize::i64Bit: {
      if (Dst != Vector1 && Dst != Vector2) {
        cmgt(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
        bsl(Dst.Q(), Vector2.Q(), Vector1.Q());
      } else if (Dst == Vector1) {
        cmgt(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bit(Dst.Q(), Vector2.Q(), VTMP1.Q());
      } else {
        cmgt(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bif(Dst.Q(), Vector1.Q(), VTMP1.Q());
      }
      break;
    }
    default: break;
    }
  }
}

DEF_OP(VUMax) {
  const auto Op = IROp->C<IR::IROp_VUMax>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();

    // In any case where the destination aliases one of the source vectors
    // then we can just perform the UMAX in place.
    if (Dst == Vector1) {
      umax(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    } else if (Dst == Vector2) {
      umax(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector1.Z());
    } else {
      // SVE UMAX is a destructive operation, but we know nothing is
      // aliasing the destination by this point, so we can move into
      // the destination without needing a temporary.
      movprfx(Dst.Z(), Vector1.Z());
      umax(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    }
  } else {
    switch (ElementSize) {
    case IR::OpSize::i8Bit:
    case IR::OpSize::i16Bit:
    case IR::OpSize::i32Bit: {
      umax(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
      break;
    }
    case IR::OpSize::i64Bit: {
      if (Dst != Vector1 && Dst != Vector2) {
        cmhi(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
        bsl(Dst.Q(), Vector1.Q(), Vector2.Q());
      } else if (Dst == Vector1) {
        cmhi(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bif(Dst.Q(), Vector2.Q(), VTMP1.Q());
      } else {
        cmhi(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bit(Dst.Q(), Vector1.Q(), VTMP1.Q());
      }
      break;
    }
    default: break;
    }
  }
}

DEF_OP(VSMax) {
  const auto Op = IROp->C<IR::IROp_VSMax>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Vector1) {
        mov(Dst.Z(), Vector1.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Vector1) {
      mov(Dst.Q(), Vector1.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Pred = PRED_TMP_32B.Merging();

    // In any case where the destination aliases one of the source vectors
    // then we can just perform the SMAX in place.
    if (Dst == Vector1) {
      smax(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    } else if (Dst == Vector2) {
      smax(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector1.Z());
    } else {
      // SVE SMAX is a destructive operation, but we know nothing is
      // aliasing the destination by this point, so we can move into
      // the destination without needing a temporary.
      movprfx(Dst.Z(), Vector1.Z());
      smax(SubRegSize, Dst.Z(), Pred, Dst.Z(), Vector2.Z());
    }
  } else {
    switch (ElementSize) {
    case IR::OpSize::i8Bit:
    case IR::OpSize::i16Bit:
    case IR::OpSize::i32Bit: {
      smax(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
      break;
    }
    case IR::OpSize::i64Bit: {
      if (Dst != Vector1 && Dst != Vector2) {
        cmgt(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
        bsl(Dst.Q(), Vector1.Q(), Vector2.Q());
      } else if (Dst == Vector1) {
        cmgt(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bif(Dst.Q(), Vector2.Q(), VTMP1.Q());
      } else {
        cmgt(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
        bit(Dst.Q(), Vector1.Q(), VTMP1.Q());
      }
      break;
    }
    default: break;
    }
  }
}

DEF_OP(VBSL) {
  const auto Op = IROp->C<IR::IROp_VBSL>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;

  const auto Dst = GetVReg(Node);
  const auto VectorFalse = GetVReg(Op->VectorFalse);
  const auto VectorTrue = GetVReg(Op->VectorTrue);
  const auto VectorMask = GetVReg(Op->VectorMask);

  if (VectorTrue == VectorFalse) {
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != VectorFalse) {
        mov(Dst.Z(), VectorFalse.Z());
      }
    } else if (OpSize == IR::OpSize::i64Bit) {
      mov(Dst.D(), VectorFalse.D());
    } else if (HostSupportsSVE256 || Dst != VectorFalse) {
      mov(Dst.Q(), VectorFalse.Q());
    }
    return;
  }

  if (VectorMask == VectorTrue) {
    // (M & M) | (~M & F) == M | F: non-destructive 3-operand ORR avoids MOV/MOVPRFX on non-aliasing Dst.
    if (HostSupportsSVE256 && Is256Bit) {
      orr(Dst.Z(), VectorMask.Z(), VectorFalse.Z());
    } else if (OpSize == IR::OpSize::i64Bit) {
      orr(Dst.D(), VectorMask.D(), VectorFalse.D());
    } else {
      orr(Dst.Q(), VectorMask.Q(), VectorFalse.Q());
    }
    return;
  }

  if (VectorMask == VectorFalse) {
    // (M & T) | (~M & M) == M & T: non-destructive 3-operand AND avoids MOV/MOVPRFX on non-aliasing Dst.
    if (HostSupportsSVE256 && Is256Bit) {
      and_(Dst.Z(), VectorMask.Z(), VectorTrue.Z());
    } else if (OpSize == IR::OpSize::i64Bit) {
      and_(Dst.D(), VectorMask.D(), VectorTrue.D());
    } else {
      and_(Dst.Q(), VectorMask.Q(), VectorTrue.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    // NOTE: Slight parameter difference from ASIMD
    //       ASIMD -> BSL Mask, True, False
    //       SVE   -> BSL True, True, False, Mask
    //       ASIMD -> BIT True, False, Mask
    //       ASIMD -> BIF False, True, Mask
    if (Dst == VectorTrue) {
      // Trivial case where we can perform the operation in place.
      bsl(Dst.Z(), Dst.Z(), VectorFalse.Z(), VectorMask.Z());
    } else if (Dst != VectorFalse && Dst != VectorMask) {
      movprfx(Dst.Z(), VectorTrue.Z());
      bsl(Dst.Z(), Dst.Z(), VectorFalse.Z(), VectorMask.Z());
    } else {
      movprfx(VTMP1.Z(), VectorTrue.Z());
      bsl(VTMP1.Z(), VTMP1.Z(), VectorFalse.Z(), VectorMask.Z());
      mov(Dst.Z(), VTMP1.Z());
    }
  } else if (!HostSupportsSVE256 && HostSupportsSVE128 && Is128Bit && Dst != VectorFalse && Dst != VectorTrue && Dst != VectorMask) {
    // Needs to move but SVE movprfx+bsl is slightly more efficient than ASIMD mov+bsl on CPUs that support
    // movprfx fusion and NOT zero-cycle vector register moves.
    movprfx(Dst.Z(), VectorTrue.Z());
    bsl(Dst.Z(), Dst.Z(), VectorFalse.Z(), VectorMask.Z());
  } else {
    if (VectorMask == Dst) {
      // Can use BSL without any moves.
      if (OpSize == IR::OpSize::i64Bit) {
        bsl(Dst.D(), VectorTrue.D(), VectorFalse.D());
      } else {
        bsl(Dst.Q(), VectorTrue.Q(), VectorFalse.Q());
      }
    } else if (VectorTrue == Dst) {
      // Can use BIF without any moves.
      if (OpSize == IR::OpSize::i64Bit) {
        bif(Dst.D(), VectorFalse.D(), VectorMask.D());
      } else {
        bif(Dst.Q(), VectorFalse.Q(), VectorMask.Q());
      }
    } else if (VectorFalse == Dst) {
      // Can use BIT without any moves.
      if (OpSize == IR::OpSize::i64Bit) {
        bit(Dst.D(), VectorTrue.D(), VectorMask.D());
      } else {
        bit(Dst.Q(), VectorTrue.Q(), VectorMask.Q());
      }
    } else {
      // Seed Dst from VectorFalse and use BIT so the freshly computed VectorMask stays off the tied-Rd rename path.
      if (OpSize == IR::OpSize::i64Bit) {
        mov(Dst.D(), VectorFalse.D());
        bit(Dst.D(), VectorTrue.D(), VectorMask.D());
      } else {
        mov(Dst.Q(), VectorFalse.Q());
        bit(Dst.Q(), VectorTrue.Q(), VectorMask.Q());
      }
    }
  }
}

DEF_OP(VCMPEQ) {
  const auto Op = IROp->C<IR::IROp_VCMPEQ>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 && Is256Bit) {
      dup_imm(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), -1);
    } else if (IsScalar) {
      movi(ARMEmitter::SubRegSize::i8Bit, Dst.D(), 0xFF);
    } else {
      movi(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), 0xFF);
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    // Avoid SVE predicate compare (which clobbers NZCV): (v1 == v2) iff (v1 ^ v2) == 0.
    // CNOT maps 0 -> 1 and non-zero -> 0, then NEG turns 1 -> -1 (~0).
    const auto Mask = PRED_TMP_32B.Merging();
    eor(Dst.Z(), Vector1.Z(), Vector2.Z());
    cnot(SubRegSize.Vector, Dst.Z(), Mask, Dst.Z());
    neg(SubRegSize.Vector, Dst.Z(), Mask, Dst.Z());
  } else {
    if (IsScalar) {
      cmeq(SubRegSize.Scalar, Dst, Vector1, Vector2);
    } else {
      cmeq(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector2.Q());
    }
  }
}

DEF_OP(VCMPEQZ) {
  const auto Op = IROp->C<IR::IROp_VCMPEQZ>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    // Avoid SVE predicate compare (which clobbers NZCV): CNOT maps 0 -> 1, non-zero -> 0; NEG maps 1 -> -1 (~0).
    const auto Mask = PRED_TMP_32B.Merging();
    cnot(SubRegSize.Vector, Dst.Z(), Mask, Vector.Z());
    neg(SubRegSize.Vector, Dst.Z(), Mask, Dst.Z());
  } else {
    if (IsScalar) {
      cmeq(SubRegSize.Scalar, Dst, Vector);
    } else {
      cmeq(SubRegSize.Vector, Dst.Q(), Vector.Q());
    }
  }
}

DEF_OP(VCMPTST) {
  const auto Op = IROp->C<IR::IROp_VCMPTST>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  LOGMAN_THROW_A_FMT(OpSize != IR::OpSize::i256Bit, "VCMPTST is AdvSIMD-only (<= 128-bit)");

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (IsScalar) {
    cmtst(SubRegSize.Scalar, Dst, Vector1, Vector2);
  } else if (OpSize == IR::OpSize::i64Bit) {
    cmtst(SubRegSize.Vector, Dst.D(), Vector1.D(), Vector2.D());
  } else {
    cmtst(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector2.Q());
  }
}

DEF_OP(VCMPGT) {
  const auto Op = IROp->C<IR::IROp_VCMPGT>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    // Signed saturating subtraction sat(v2 - v1) is strictly negative iff v1 > v2 for all signed
    // values (including INT_MIN/INT_MAX). Broadcast the sign bit with ASR without touching NZCV.
    sqsub(SubRegSize.Vector, Dst.Z(), Vector2.Z(), Vector1.Z());
    asr(SubRegSize.Vector, Dst.Z(), Dst.Z(), IR::OpSizeAsBits(ElementSize) - 1);
  } else {
    if (IsScalar) {
      cmgt(SubRegSize.Scalar, Dst, Vector1, Vector2);
    } else {
      cmgt(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector2.Q());
    }
  }
}

DEF_OP(VUCMPGT) {
  const auto Op = IROp->C<IR::IROp_VUCMPGT>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    // Unsigned saturating subtraction uqsub(v1, v2) is > 0 iff v1 > v2; clamping to 1 and negating
    // produces -1 (~0) on true and 0 on false without touching NZCV.
    uqsub(SubRegSize.Vector, Dst.Z(), Vector1.Z(), Vector2.Z());
    umin(SubRegSize.Vector, Dst.Z(), Dst.Z(), 1);
    neg(SubRegSize.Vector, Dst.Z(), PRED_TMP_32B.Merging(), Dst.Z());
  } else {
    if (IsScalar) {
      cmhi(SubRegSize.Scalar, Dst, Vector1, Vector2);
    } else {
      cmhi(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector2.Q());
    }
  }
}

DEF_OP(VCMPGTZ) {
  const auto Op = IROp->C<IR::IROp_VCMPGTZ>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    // Signed saturating negation maps v > 0 to negative, v == 0 to 0, and v < 0 (including INT_MIN -> INT_MAX)
    // to positive. Broadcasting the sign bit with ASR avoids predicate compare and NZCV save/restore.
    sqneg(SubRegSize.Vector, Dst.Z(), PRED_TMP_32B.Merging(), Vector.Z());
    asr(SubRegSize.Vector, Dst.Z(), Dst.Z(), IR::OpSizeAsBits(ElementSize) - 1);
  } else {
    if (IsScalar) {
      cmgt(SubRegSize.Scalar, Dst, Vector);
    } else {
      cmgt(SubRegSize.Vector, Dst.Q(), Vector.Q());
    }
  }
}

DEF_OP(VCMPLTZ) {
  const auto Op = IROp->C<IR::IROp_VCMPLTZ>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair16(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    // Signed less-than-zero is simply arithmetic sign-bit replication, avoiding NZCV save/restore.
    asr(SubRegSize.Vector, Dst.Z(), Vector.Z(), IR::OpSizeAsBits(ElementSize) - 1);
  } else {
    if (IsScalar) {
      cmlt(SubRegSize.Scalar, Dst, Vector);
    } else {
      cmlt(SubRegSize.Vector, Dst.Q(), Vector.Q());
    }
  }
}

DEF_OP(VFCMPEQ) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCMPEQ>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    fcmeq(SubRegSize.Vector, ComparePred, Mask, Vector1.Z(), Vector2.Z());
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else {
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fcmeq(Dst.H(), Vector1.H(), Vector2.H());
        break;
      }
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit: fcmeq(SubRegSize.Scalar, Dst, Vector1, Vector2); break;
      default: break;
      }
    } else {
      fcmeq(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector2.Q());
    }
  }
}

DEF_OP(VFCMPNEQ) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCMPNEQ>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    fcmne(SubRegSize.Vector, ComparePred, Mask, Vector1.Z(), Vector2.Z());
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else {
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fcmeq(Dst.H(), Vector1.H(), Vector2.H());
        break;
      }
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit: fcmeq(SubRegSize.Scalar, Dst, Vector1, Vector2); break;
      default: break;
      }
      mvn(ARMEmitter::SubRegSize::i8Bit, Dst.D(), Dst.D());
    } else {
      fcmeq(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector2.Q());
      mvn(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), Dst.Q());
    }
  }
}

DEF_OP(VFCMPLT) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCMPLT>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    // No floating-point value (including NaN or infinity) is strictly less than itself.
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    fcmgt(SubRegSize.Vector, ComparePred, Mask, Vector2.Z(), Vector1.Z());
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else {
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fcmgt(Dst.H(), Vector2.H(), Vector1.H());
        break;
      }
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit: fcmgt(SubRegSize.Scalar, Dst, Vector2, Vector1); break;
      default: break;
      }
    } else {
      fcmgt(SubRegSize.Vector, Dst.Q(), Vector2.Q(), Vector1.Q());
    }
  }
}

DEF_OP(VFCMPGT) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCMPGT>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    // No floating-point value (including NaN or infinity) is strictly greater than itself.
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    fcmgt(SubRegSize.Vector, ComparePred, Mask, Vector1.Z(), Vector2.Z());
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else {
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fcmgt(Dst.H(), Vector1.H(), Vector2.H());
        break;
      }
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit: fcmgt(SubRegSize.Scalar, Dst, Vector1, Vector2); break;
      default: break;
      }
    } else {
      fcmgt(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector2.Q());
    }
  }
}

DEF_OP(VFCMPLE) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCMPLE>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    fcmge(SubRegSize.Vector, ComparePred, Mask, Vector2.Z(), Vector1.Z());
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else {
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fcmge(Dst.H(), Vector2.H(), Vector1.H());
        break;
      }
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit: fcmge(SubRegSize.Scalar, Dst, Vector2, Vector1); break;
      default: break;
      }
    } else {
      fcmge(SubRegSize.Vector, Dst.Q(), Vector2.Q(), Vector1.Q());
    }
  }
}

DEF_OP(VFCMPORD) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCMPORD>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    if (Vector1 == Vector2) {
      // A floating-point value is ordered with itself iff it compares equal to itself (not NaN).
      fcmeq(SubRegSize.Vector, ComparePred, Mask, Vector1.Z(), Vector1.Z());
    } else {
      // Compare for unordered, then invert the predicate to select ordered elements.
      fcmuo(SubRegSize.Vector, ComparePred, Mask, Vector1.Z(), Vector2.Z());
      not_(ComparePred, Mask, ComparePred);
    }
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else if (Vector1 == Vector2) {
    // A floating-point value is ordered with itself iff it compares equal to itself (not NaN).
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: fcmeq(Dst.H(), Vector1.H(), Vector1.H()); break;
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit: fcmeq(SubRegSize.Scalar, Dst, Vector1, Vector1); break;
      default: break;
      }
    } else {
      fcmeq(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector1.Q());
    }
  } else {
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fcmge(VTMP1.H(), Vector1.H(), Vector2.H());
        fcmgt(VTMP2.H(), Vector2.H(), Vector1.H());
        orr(Dst.D(), VTMP1.D(), VTMP2.D());
        break;
      }
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit:
        fcmge(SubRegSize.Scalar, VTMP1, Vector1, Vector2);
        fcmgt(SubRegSize.Scalar, VTMP2, Vector2, Vector1);
        orr(Dst.D(), VTMP1.D(), VTMP2.D());
        break;
      default: break;
      }
    } else {
      fcmge(SubRegSize.Vector, VTMP1.Q(), Vector1.Q(), Vector2.Q());
      fcmgt(SubRegSize.Vector, VTMP2.Q(), Vector2.Q(), Vector1.Q());
      orr(Dst.Q(), VTMP1.Q(), VTMP2.Q());
    }
  }
}

DEF_OP(VFCMPUNO) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCMPUNO>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  const auto IsScalar = ElementSize == OpSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    fcmuo(SubRegSize.Vector, ComparePred, Mask, Vector1.Z(), Vector2.Z());
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else if (Vector1 == Vector2) {
    // A floating-point value is unordered with itself iff it is NaN (!(x == x)).
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: fcmeq(Dst.H(), Vector1.H(), Vector1.H()); break;
      case IR::OpSize::i32Bit:
      case IR::OpSize::i64Bit: fcmeq(SubRegSize.Scalar, Dst, Vector1, Vector1); break;
      default: break;
      }
      mvn(ARMEmitter::SubRegSize::i8Bit, Dst.D(), Dst.D());
    } else {
      fcmeq(SubRegSize.Vector, Dst.Q(), Vector1.Q(), Vector1.Q());
      mvn(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), Dst.Q());
    }
  } else if (HostSupportsSVE128 && !HostSupportsSVE256 && OpSize == IR::OpSize::i128Bit) {
    const auto Mask = PRED_TMP_16B.Zeroing();
    const auto ComparePred = ARMEmitter::PReg::p0;

    fcmuo(SubRegSize.Vector, ComparePred, Mask, Vector1.Z(), Vector2.Z());
    mov_imm(SubRegSize.Vector, Dst.Z(), ComparePred.Zeroing(), -1);
  } else {
    // fcmge(a, b) and fcmgt(b, a) are mutually exclusive masks (0 or ~0), so they are equal
    // iff both are 0 (unordered). Using CMEQ replaces ORR + MVN (4 -> 3 instructions).
    if (IsScalar) {
      switch (ElementSize) {
      case IR::OpSize::i16Bit: {
        fcmge(VTMP1.H(), Vector1.H(), Vector2.H());
        fcmgt(VTMP2.H(), Vector2.H(), Vector1.H());
        cmeq(SubRegSize.Vector, Dst.D(), VTMP1.D(), VTMP2.D());
        break;
      }
      case IR::OpSize::i32Bit:
        fcmge(SubRegSize.Scalar, VTMP1, Vector1, Vector2);
        fcmgt(SubRegSize.Scalar, VTMP2, Vector2, Vector1);
        cmeq(SubRegSize.Vector, Dst.D(), VTMP1.D(), VTMP2.D());
        break;
      case IR::OpSize::i64Bit:
        fcmge(SubRegSize.Scalar, VTMP1, Vector1, Vector2);
        fcmgt(SubRegSize.Scalar, VTMP2, Vector2, Vector1);
        cmeq(ARMEmitter::ScalarRegSize::i64Bit, Dst, VTMP1, VTMP2);
        break;
      default: break;
      }
    } else {
      fcmge(SubRegSize.Vector, VTMP1.Q(), Vector1.Q(), Vector2.Q());
      fcmgt(SubRegSize.Vector, VTMP2.Q(), Vector2.Q(), Vector1.Q());
      cmeq(SubRegSize.Vector, Dst.Q(), VTMP1.Q(), VTMP2.Q());
    }
  }
}

DEF_OP(VUShl) {
  const auto Op = IROp->C<IR::IROp_VUShl>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = IROp->ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto MaxShift = IR::OpSizeAsBits(ElementSize);

  const auto Dst = GetVReg(Node);
  auto ShiftVector = GetVReg(Op->ShiftVector);
  const auto Vector = GetVReg(Op->Vector);
  const auto RangeCheck = Op->RangeCheck;

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    if (RangeCheck) {
      if (Dst != Vector) {
        if (Dst != ShiftVector) {
          movprfx(Dst.Z(), ShiftVector.Z());
        }
        umin(SubRegSize, Dst.Z(), Dst.Z(), MaxShift);
        lslr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
      } else {
        movprfx(VTMP2.Z(), ShiftVector.Z());
        umin(SubRegSize, VTMP2.Z(), VTMP2.Z(), MaxShift);
        lsl(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP2.Z());
      }
      return;
    }

    if (Dst == Vector) {
      lsl(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftVector.Z());
    } else if (Dst == ShiftVector) {
      lslr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
    } else {
      movprfx(Dst.Z(), Vector.Z());
      lsl(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftVector.Z());
    }
  } else if (HostSupportsSVE128 && !HostSupportsSVE256 && OpSize == IR::OpSize::i128Bit && RangeCheck && Dst == ShiftVector && Dst != Vector) {
    // Only use SVE128 when RangeCheck is set (unsigned shift counts); !RangeCheck may carry signed AdvSIMD shifts.
    const auto Mask = PRED_TMP_16B.Merging();
    umin(SubRegSize, Dst.Z(), Dst.Z(), MaxShift);
    lslr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
  } else {
    if (RangeCheck) {
      if (ElementSize < IR::OpSize::i64Bit) {
        movi(SubRegSize, VTMP1.Q(), MaxShift);
        umin(SubRegSize, VTMP1.Q(), VTMP1.Q(), ShiftVector.Q());
      } else {
        // Unsigned saturating shift left by 57 then logical right by 57 clamps any 64-bit
        // unsigned shift count into [0, 127], avoiding GPR->SIMD transfers and cmhi+bif.
        uqshl(SubRegSize, VTMP1.Q(), ShiftVector.Q(), 57);
        ushr(SubRegSize, VTMP1.Q(), VTMP1.Q(), 57);
      }
      ShiftVector = VTMP1;
    }

    ushl(SubRegSize, Dst.Q(), Vector.Q(), ShiftVector.Q());
  }
}

DEF_OP(VSShl) {
  const auto Op = IROp->C<IR::IROp_VSShl>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize8(IROp);
  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "VSShl only supports 128-bit AdvSIMD");

  const auto Dst = GetVReg(Node);
  const auto ShiftVector = GetVReg(Op->ShiftVector);
  const auto Vector = GetVReg(Op->Vector);

  sshl(SubRegSize, Dst.Q(), Vector.Q(), ShiftVector.Q());
}

DEF_OP(VUShr) {
  const auto Op = IROp->C<IR::IROp_VUShr>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = IROp->ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto MaxShift = IR::OpSizeAsBits(ElementSize);

  const auto Dst = GetVReg(Node);
  auto ShiftVector = GetVReg(Op->ShiftVector);
  const auto Vector = GetVReg(Op->Vector);
  const auto RangeCheck = Op->RangeCheck;

  const bool UseSVE128 =
    HostSupportsSVE128 && !HostSupportsSVE256 && OpSize == IR::OpSize::i128Bit && (RangeCheck || Dst == Vector || Dst == ShiftVector);

  if ((HostSupportsSVE256 && Is256Bit) || UseSVE128) {
    const auto Mask = Is256Bit ? PRED_TMP_32B.Merging() : PRED_TMP_16B.Merging();

    if (RangeCheck) {
      if (Dst != Vector) {
        if (Dst != ShiftVector) {
          movprfx(Dst.Z(), ShiftVector.Z());
        }
        umin(SubRegSize, Dst.Z(), Dst.Z(), MaxShift);
        lsrr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
      } else {
        movprfx(VTMP2.Z(), ShiftVector.Z());
        umin(SubRegSize, VTMP2.Z(), VTMP2.Z(), MaxShift);
        lsr(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP2.Z());
      }
      return;
    }

    if (Dst == Vector) {
      lsr(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftVector.Z());
    } else if (Dst == ShiftVector) {
      lsrr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
    } else {
      movprfx(Dst.Z(), Vector.Z());
      lsr(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftVector.Z());
    }
  } else {
    if (RangeCheck) {
      if (ElementSize < IR::OpSize::i64Bit) {
        movi(SubRegSize, VTMP1.Q(), MaxShift);
        umin(SubRegSize, VTMP1.Q(), VTMP1.Q(), ShiftVector.Q());
      } else {
        // Unsigned saturating shift left by 57 then logical right by 57 clamps any 64-bit
        // unsigned shift count into [0, 127], avoiding GPR->SIMD transfers and cmhi+bif.
        uqshl(SubRegSize, VTMP1.Q(), ShiftVector.Q(), 57);
        ushr(SubRegSize, VTMP1.Q(), VTMP1.Q(), 57);
      }
      ShiftVector = VTMP1;
    }

    // Need to invert shift values to perform a right shift with USHL
    // (USHR only has an immediate variant).
    neg(SubRegSize, VTMP1.Q(), ShiftVector.Q());
    ushl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
  }
}

DEF_OP(VSShr) {
  const auto Op = IROp->C<IR::IROp_VSShr>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = IROp->ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto MaxShift = IR::OpSizeAsBits(ElementSize) - 1;
  const auto RangeCheck = Op->RangeCheck;

  const auto Dst = GetVReg(Node);
  auto ShiftVector = GetVReg(Op->ShiftVector);
  const auto Vector = GetVReg(Op->Vector);

  const bool UseSVE128 =
    HostSupportsSVE128 && !HostSupportsSVE256 && OpSize == IR::OpSize::i128Bit && (RangeCheck || Dst == Vector || Dst == ShiftVector);

  if ((HostSupportsSVE256 && Is256Bit) || UseSVE128) {
    const auto Mask = Is256Bit ? PRED_TMP_32B.Merging() : PRED_TMP_16B.Merging();

    if (RangeCheck) {
      if (Dst != Vector) {
        if (Dst != ShiftVector) {
          movprfx(Dst.Z(), ShiftVector.Z());
        }
        umin(SubRegSize, Dst.Z(), Dst.Z(), MaxShift);
        asrr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
      } else {
        movprfx(VTMP1.Z(), ShiftVector.Z());
        umin(SubRegSize, VTMP1.Z(), VTMP1.Z(), MaxShift);
        asr(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP1.Z());
      }
      return;
    }

    if (Dst == Vector) {
      asr(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftVector.Z());
    } else if (Dst == ShiftVector) {
      asrr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
    } else {
      movprfx(Dst.Z(), Vector.Z());
      asr(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftVector.Z());
    }
  } else {
    if (RangeCheck) {
      if (ElementSize < IR::OpSize::i64Bit) {
        movi(SubRegSize, VTMP1.Q(), MaxShift);
        umin(SubRegSize, VTMP1.Q(), VTMP1.Q(), ShiftVector.Q());
      } else {
        // Unsigned saturating shift left by 57 then logical right by 57 clamps any 64-bit
        // unsigned shift count into [0, 127], avoiding GPR->SIMD transfers and cmhi+bif.
        uqshl(SubRegSize, VTMP1.Q(), ShiftVector.Q(), 57);
        ushr(SubRegSize, VTMP1.Q(), VTMP1.Q(), 57);
      }
      ShiftVector = VTMP1;
    }

    // Need to invert shift values to perform a right shift with SSHL
    // (SSHR only has an immediate variant).
    neg(SubRegSize, VTMP1.Q(), ShiftVector.Q());
    sshl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
  }
}

DEF_OP(VUShlS) {
  const auto Op = IROp->C<IR::IROp_VUShlS>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto ShiftScalar = GetVReg(Op->ShiftScalar);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    // NOTE: SVE LSL is a destructive operation, so we need to
    //       move the vector into the destination if they don't
    //       already alias.
    dup(SubRegSize, VTMP1.Z(), ShiftScalar.Z(), 0);
    if (Dst != Vector) {
      movprfx(Dst.Z(), Vector.Z());
    }
    lsl(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP1.Z());
  } else {
    dup(SubRegSize, VTMP1.Q(), ShiftScalar.Q(), 0);
    ushl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
  }
}

DEF_OP(VUShrS) {
  const auto Op = IROp->C<IR::IROp_VUShrS>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto ShiftScalar = GetVReg(Op->ShiftScalar);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    // NOTE: SVE LSR is a destructive operation, so we need to
    //       move the vector into the destination if they don't
    //       already alias.
    dup(SubRegSize, VTMP1.Z(), ShiftScalar.Z(), 0);
    if (Dst != Vector) {
      movprfx(Dst.Z(), Vector.Z());
    }
    lsr(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP1.Z());
  } else {
    dup(SubRegSize, VTMP1.Q(), ShiftScalar.Q(), 0);
    neg(SubRegSize, VTMP1.Q(), VTMP1.Q());
    ushl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
  }
}

DEF_OP(VUShrSWide) {
  const auto Op = IROp->C<IR::IROp_VUShrSWide>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto ShiftScalar = GetVReg(Op->ShiftScalar);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), ShiftScalar.Z(), 0);
    if (ElementSize == IR::OpSize::i64Bit) {
      const auto Mask = PRED_TMP_32B.Merging();

      if (Dst != Vector) {
        // NOTE: SVE LSR is a destructive operation.
        movprfx(Dst.Z(), Vector.Z());
      }
      lsr(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP1.Z());
    } else {
      lsr_wide(SubRegSize, Dst.Z(), Vector.Z(), VTMP1.Z());
    }
  } else if (HostSupportsSVE128) {
    const auto Mask = PRED_TMP_16B.Merging();

    auto ShiftRegister = ShiftScalar;
    if (OpSize > IR::OpSize::i64Bit) {
      // SVE wide shifts don't need to duplicate the low bits unless the OpSize is 16-bytes
      // Slightly more optimal for 8-byte opsize.
      dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), ShiftScalar.Z(), 0);
      ShiftRegister = VTMP1;
    }

    if (!HostSupportsSVE256 && ElementSize != IR::OpSize::i64Bit) {
      lsr_wide(SubRegSize, Dst.Z(), Vector.Z(), ShiftRegister.Z());
    } else if (ElementSize == IR::OpSize::i64Bit && Dst == ShiftRegister && Dst != Vector) {
      lsrr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
    } else {
      if (Dst == ShiftRegister && Dst != Vector) {
        // If destination aliases the shift vector then we need to move it temporarily.
        mov(VTMP1.Z(), ShiftRegister.Z());
        ShiftRegister = VTMP1;
      }

      if (Dst != Vector) {
        // NOTE: SVE LSR is a destructive operation.
        movprfx(Dst.Z(), Vector.Z());
      }
      if (ElementSize == IR::OpSize::i64Bit) {
        lsr(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftRegister.Z());
      } else {
        lsr_wide(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftRegister.Z());
      }
    }
  } else {
    // uqshl + ushr of 57-bits leaves 7-bits remaining.
    // This saturates the 64-bit shift value from an arbitrary 64-bit length
    // variable to maximum of 0x7F.
    // This allows the shift to fit within the width of the signed 8-bits
    // that ASIMD's vector shift requires.
    uqshl(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, ShiftScalar, 57);
    ushr(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP1, 57);
    if (OpSize == IR::OpSize::i64Bit && ElementSize == IR::OpSize::i64Bit) {
      neg(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP1);
      ushl(ARMEmitter::ScalarRegSize::i64Bit, Dst, Vector, VTMP1);
    } else {
      dup(SubRegSize, VTMP1.Q(), VTMP1.Q(), 0);
      neg(SubRegSize, VTMP1.Q(), VTMP1.Q());
      ushl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
    }
  }
}

DEF_OP(VSShrSWide) {
  const auto Op = IROp->C<IR::IROp_VSShrSWide>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto ShiftScalar = GetVReg(Op->ShiftScalar);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), ShiftScalar.Z(), 0);
    if (ElementSize == IR::OpSize::i64Bit) {
      const auto Mask = PRED_TMP_32B.Merging();

      if (Dst != Vector) {
        // NOTE: SVE ASR is a destructive operation.
        movprfx(Dst.Z(), Vector.Z());
      }
      asr(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP1.Z());
    } else {
      asr_wide(SubRegSize, Dst.Z(), Vector.Z(), VTMP1.Z());
    }
  } else if (HostSupportsSVE128) {
    const auto Mask = PRED_TMP_16B.Merging();

    auto ShiftRegister = ShiftScalar;
    if (OpSize > IR::OpSize::i64Bit) {
      // SVE wide shifts don't need to duplicate the low bits unless the OpSize is 16-bytes
      // Slightly more optimal for 8-byte opsize.
      dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), ShiftScalar.Z(), 0);
      ShiftRegister = VTMP1;
    }

    if (!HostSupportsSVE256 && ElementSize != IR::OpSize::i64Bit) {
      asr_wide(SubRegSize, Dst.Z(), Vector.Z(), ShiftRegister.Z());
    } else if (ElementSize == IR::OpSize::i64Bit && Dst == ShiftRegister && Dst != Vector) {
      asrr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
    } else {
      if (Dst == ShiftRegister && Dst != Vector) {
        // If destination aliases the shift vector then we need to move it temporarily.
        mov(VTMP1.Z(), ShiftRegister.Z());
        ShiftRegister = VTMP1;
      }

      if (Dst != Vector) {
        // NOTE: SVE ASR is a destructive operation.
        movprfx(Dst.Z(), Vector.Z());
      }
      if (ElementSize == IR::OpSize::i64Bit) {
        asr(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftRegister.Z());
      } else {
        asr_wide(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftRegister.Z());
      }
    }
  } else {
    // uqshl + ushr of 57-bits leaves 7-bits remaining.
    // This saturates the 64-bit shift value from an arbitrary 64-bit length
    // variable to maximum of 0x7F.
    // This allows the shift to fit within the width of the signed 8-bits
    // that ASIMD's vector shift requires.
    uqshl(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, ShiftScalar, 57);
    ushr(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP1, 57);
    if (OpSize == IR::OpSize::i64Bit && ElementSize == IR::OpSize::i64Bit) {
      neg(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP1);
      sshl(ARMEmitter::ScalarRegSize::i64Bit, Dst, Vector, VTMP1);
    } else {
      dup(SubRegSize, VTMP1.Q(), VTMP1.Q(), 0);
      neg(SubRegSize, VTMP1.Q(), VTMP1.Q());
      sshl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
    }
  }
}

DEF_OP(VUShlSWide) {
  const auto Op = IROp->C<IR::IROp_VUShlSWide>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto ShiftScalar = GetVReg(Op->ShiftScalar);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), ShiftScalar.Z(), 0);
    if (ElementSize == IR::OpSize::i64Bit) {
      const auto Mask = PRED_TMP_32B.Merging();

      if (Dst != Vector) {
        // NOTE: SVE LSL is a destructive operation.
        movprfx(Dst.Z(), Vector.Z());
      }
      lsl(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP1.Z());
    } else {
      lsl_wide(SubRegSize, Dst.Z(), Vector.Z(), VTMP1.Z());
    }
  } else if (HostSupportsSVE128) {
    const auto Mask = PRED_TMP_16B.Merging();

    auto ShiftRegister = ShiftScalar;
    if (OpSize > IR::OpSize::i64Bit) {
      // SVE wide shifts don't need to duplicate the low bits unless the OpSize is 16-bytes
      // Slightly more optimal for 8-byte opsize.
      dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), ShiftScalar.Z(), 0);
      ShiftRegister = VTMP1;
    }

    if (!HostSupportsSVE256 && ElementSize != IR::OpSize::i64Bit) {
      lsl_wide(SubRegSize, Dst.Z(), Vector.Z(), ShiftRegister.Z());
    } else if (ElementSize == IR::OpSize::i64Bit && Dst == ShiftRegister && Dst != Vector) {
      lslr(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector.Z());
    } else {
      if (Dst == ShiftRegister && Dst != Vector) {
        // If destination aliases the shift vector then we need to move it temporarily.
        mov(VTMP1.Z(), ShiftRegister.Z());
        ShiftRegister = VTMP1;
      }

      if (Dst != Vector) {
        // NOTE: SVE LSL is a destructive operation.
        movprfx(Dst.Z(), Vector.Z());
      }
      if (ElementSize == IR::OpSize::i64Bit) {
        lsl(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftRegister.Z());
      } else {
        lsl_wide(SubRegSize, Dst.Z(), Mask, Dst.Z(), ShiftRegister.Z());
      }
    }
  } else {
    // uqshl + ushr of 57-bits leaves 7-bits remaining.
    // This saturates the 64-bit shift value from an arbitrary 64-bit length
    // variable to maximum of 0x7F.
    // This allows the shift to fit within the width of the signed 8-bits
    // that ASIMD's vector shift requires.
    uqshl(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, ShiftScalar, 57);
    ushr(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP1, 57);
    if (OpSize == IR::OpSize::i64Bit && ElementSize == IR::OpSize::i64Bit) {
      ushl(ARMEmitter::ScalarRegSize::i64Bit, Dst, Vector, VTMP1);
    } else {
      dup(SubRegSize, VTMP1.Q(), VTMP1.Q(), 0);
      ushl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
    }
  }
}

DEF_OP(VSShrS) {
  const auto Op = IROp->C<IR::IROp_VSShrS>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto ShiftScalar = GetVReg(Op->ShiftScalar);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    // NOTE: SVE ASR is a destructive operation, so we need to
    //       move the vector into the destination if they don't
    //       already alias.
    dup(SubRegSize, VTMP1.Z(), ShiftScalar.Z(), 0);
    if (Dst != Vector) {
      movprfx(Dst.Z(), Vector.Z());
    }
    asr(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP1.Z());
  } else {
    dup(SubRegSize, VTMP1.Q(), ShiftScalar.Q(), 0);
    neg(SubRegSize, VTMP1.Q(), VTMP1.Q());
    sshl(SubRegSize, Dst.Q(), Vector.Q(), VTMP1.Q());
  }
}

DEF_OP(VInsElement) {
  const auto Op = IROp->C<IR::IROp_VInsElement>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize16(IROp);

  const uint32_t DestIdx = Op->DestIdx;
  const uint32_t SrcIdx = Op->SrcIdx;

  const auto Dst = GetVReg(Node);
  const auto SrcVector = GetVReg(Op->SrcVector);
  auto Reg = GetVReg(Op->DestVector);

  if (SrcVector == Reg && DestIdx == SrcIdx) {
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != Reg) {
        mov(Dst.Z(), Reg.Z());
      }
    } else if (HostSupportsSVE256 || Dst != Reg) {
      mov(Dst.Q(), Reg.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    constexpr auto Predicate = ARMEmitter::PReg::p0;

    if (ElementSize == IR::OpSize::i128Bit) {
      if (SrcIdx != DestIdx) {
        dup(SubRegSize, VTMP2.Z(), SrcVector.Z(), SrcIdx);
      }
      const auto Source = SrcIdx == DestIdx ? SrcVector : VTMP2;
      if (DestIdx == 0) {
        sel(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), PRED_TMP_16B, Source.Z(), Reg.Z());
      } else {
        sel(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), PRED_TMP_16B, Reg.Z(), Source.Z());
      }
    } else if (DestIdx == 0) {
      // Lane 0 can be selected directly via PTRUE VL1 without touching NZCV.
      const auto Source = SrcIdx == 0 ? SrcVector : VTMP2;
      if (SrcIdx != 0) {
        dup(SubRegSize, VTMP2.Z(), SrcVector.Z(), SrcIdx);
      }
      ptrue(SubRegSize, Predicate, ARMEmitter::PredicatePattern::SVE_VL1);
      sel(SubRegSize, Dst.Z(), Predicate, Source.Z(), Reg.Z());
    } else {
      // Build an element mask for lane DestIdx without clobbering NZCV:
      // VTMP1[i] = (i == DestIdx) ? 1 : 0 via index + cnot, then BSL merges the lane.
      const auto Mask = PRED_TMP_32B.Merging();
      if (DestIdx <= 16) {
        index(SubRegSize, VTMP1.Z(), -static_cast<int32_t>(DestIdx), 1);
      } else {
        index(SubRegSize, VTMP1.Z(), -16, 1);
        sub(SubRegSize, VTMP1.Z(), VTMP1.Z(), DestIdx - 16);
      }
      cnot(SubRegSize, VTMP1.Z(), Mask, VTMP1.Z());

      if (Dst == Reg) {
        // Invert lane mask (0 at DestIdx, -1 elsewhere) so BSL selects Source at DestIdx and keeps Reg elsewhere.
        sub(SubRegSize, VTMP1.Z(), VTMP1.Z(), 1);
        const auto Source = SrcIdx == DestIdx ? SrcVector : VTMP2;
        if (SrcIdx != DestIdx) {
          dup(SubRegSize, VTMP2.Z(), SrcVector.Z(), SrcIdx);
        }
        bsl(Dst.Z(), Dst.Z(), Source.Z(), VTMP1.Z());
      } else {
        neg(SubRegSize, VTMP1.Z(), Mask, VTMP1.Z());
        if (SrcIdx != DestIdx) {
          dup(SubRegSize, Dst.Z(), SrcVector.Z(), SrcIdx);
        } else if (Dst != SrcVector) {
          movprfx(Dst.Z(), SrcVector.Z());
        }
        bsl(Dst.Z(), Dst.Z(), Reg.Z(), VTMP1.Z());
      }
    }
  } else {
    if (OpSize == IR::OpSize::i64Bit && ElementSize == IR::OpSize::i32Bit && Dst != Reg) {
      if (DestIdx == 1 && SrcIdx == 0) {
        zip1(ARMEmitter::SubRegSize::i32Bit, Dst.D(), Reg.D(), SrcVector.D());
        return;
      }
      if (DestIdx == 0 && SrcIdx == 1) {
        zip2(ARMEmitter::SubRegSize::i32Bit, Dst.D(), SrcVector.D(), Reg.D());
        return;
      }
      if (Dst == SrcVector && DestIdx == SrcIdx) {
        ins(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), DestIdx ^ 1, Reg.Q(), DestIdx ^ 1);
        return;
      }
    }

    if (OpSize == IR::OpSize::i64Bit && ElementSize == IR::OpSize::i16Bit && Dst == SrcVector && Dst != Reg && DestIdx == SrcIdx) {
      // The selected halfword is already in place. Copy the other word and the adjacent halfword.
      const uint32_t OtherHalf = DestIdx < 2 ? 1 : 0;
      ins(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), OtherHalf, Reg.Q(), OtherHalf);
      ins(ARMEmitter::SubRegSize::i16Bit, Dst.Q(), DestIdx ^ 1, Reg.Q(), DestIdx ^ 1);
      return;
    }

    if (OpSize == IR::OpSize::i128Bit && Dst != Reg) {
      if (ElementSize == IR::OpSize::i64Bit) {
        if (DestIdx == 1 && SrcIdx == 0) {
          zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Reg.Q(), SrcVector.Q());
          return;
        }
        if (DestIdx == 0 && SrcIdx == 1) {
          zip2(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), SrcVector.Q(), Reg.Q());
          return;
        }
        if (Dst == SrcVector && DestIdx == SrcIdx) {
          ins(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), DestIdx ^ 1, Reg.Q(), DestIdx ^ 1);
          return;
        }
      } else if (ElementSize == IR::OpSize::i32Bit && Dst == SrcVector && DestIdx == SrcIdx) {
        // Dst already holds the selected 32-bit element; copy the other 64-bit half and sibling lane from Reg.
        const uint32_t OtherHalf = DestIdx < 2 ? 1 : 0;
        ins(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), OtherHalf, Reg.Q(), OtherHalf);
        ins(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), DestIdx ^ 1, Reg.Q(), DestIdx ^ 1);
        return;
      }
    }

    // If nothing aliases the destination, then we can just
    // move the DestVector over and directly insert.
    if (Dst != Reg && Dst != SrcVector) {
      mov(Dst.Q(), Reg.Q());
      ins(SubRegSize, Dst.Q(), DestIdx, SrcVector.Q(), SrcIdx);
      return;
    }

    // If our vector data to insert into is within a register
    // that aliases the destination, then we can avoid using a
    // temporary and just perform the insert.
    //
    // Otherwise, if the source vector to select from aliases
    // the destination, then we hit the worst case where we
    // need to use a temporary to avoid clobbering data.
    if (Dst != Reg) {
      mov(VTMP1.Q(), Reg.Q());
      Reg = VTMP1;
    }

    ins(SubRegSize, Reg.Q(), DestIdx, SrcVector.Q(), SrcIdx);

    if (Dst != Reg) {
      mov(Dst.Q(), Reg.Q());
    }
  }
}

DEF_OP(VDupElement) {
  const auto Op = IROp->C<IR::IROp_VDupElement>();
  const auto OpSize = IROp->Size;

  const auto Index = Op->Index;
  const auto SubRegSize = ConvertSubRegSize16(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    dup(SubRegSize, Dst.Z(), Vector.Z(), Index);
  } else if (OpSize == Op->Header.ElementSize && OpSize < IR::OpSize::i64Bit) {
    const auto ScalarSize = OpSize == IR::OpSize::i8Bit  ? ARMEmitter::ScalarRegSize::i8Bit :
                            OpSize == IR::OpSize::i16Bit ? ARMEmitter::ScalarRegSize::i16Bit :
                                                           ARMEmitter::ScalarRegSize::i32Bit;
    dup(ScalarSize, Dst, Vector, Index);
  } else {
    if (Is128Bit) {
      dup(SubRegSize, Dst.Q(), Vector.Q(), Index);
    } else {
      dup(SubRegSize, Dst.D(), Vector.D(), Index);
    }
  }
}

DEF_OP(VExtr) {
  const auto Op = IROp->C<IR::IROp_VExtr>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  // AArch64 ext op has bit arrangement as [Vm:Vn] so arguments need to be swapped
  const auto Dst = GetVReg(Node);
  auto UpperBits = GetVReg(Op->VectorLower);
  auto LowerBits = GetVReg(Op->VectorUpper);

  const auto ElementSize = Op->Header.ElementSize;
  auto Index = Op->Index;

  if (Index >= IR::OpSizeToSize(OpSize)) {
    // Upper bits have moved in to the lower bits
    LowerBits = UpperBits;
    Index -= IR::OpSizeToSize(OpSize);

    if (Index == 0) {
      if (HostSupportsSVE256 && Is256Bit) {
        if (Dst != LowerBits) {
          mov(Dst.Z(), LowerBits.Z());
        }
      } else if (OpSize == IR::OpSize::i64Bit) {
        mov(Dst.D(), LowerBits.D());
      } else if (HostSupportsSVE256 || Dst != LowerBits) {
        mov(Dst.Q(), LowerBits.Q());
      }
      return;
    }

    const auto CopyFromByte = Index * IR::OpSizeToSize(ElementSize);
    if (!Is256Bit) {
      // Scalar element DUP copies the trailing element into lane 0 and architecturally zeroes all upper bits.
      if (OpSize == IR::OpSize::i128Bit) {
        switch (CopyFromByte) {
        case 8: dup(ARMEmitter::ScalarRegSize::i64Bit, Dst, LowerBits, 1); return;
        case 12: dup(ARMEmitter::ScalarRegSize::i32Bit, Dst, LowerBits, 3); return;
        case 14: dup(ARMEmitter::ScalarRegSize::i16Bit, Dst, LowerBits, 7); return;
        case 15: dup(ARMEmitter::ScalarRegSize::i8Bit, Dst, LowerBits, 15); return;
        default: break;
        }
      } else if (OpSize == IR::OpSize::i64Bit) {
        switch (CopyFromByte) {
        case 4: dup(ARMEmitter::ScalarRegSize::i32Bit, Dst, LowerBits, 1); return;
        case 6: dup(ARMEmitter::ScalarRegSize::i16Bit, Dst, LowerBits, 3); return;
        case 7: dup(ARMEmitter::ScalarRegSize::i8Bit, Dst, LowerBits, 7); return;
        default: break;
        }
      }
    }

    // Upper bits are all now zero
    UpperBits = VTMP1;
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  }

  const auto CopyFromByte = Index * IR::OpSizeToSize(ElementSize);

  if (CopyFromByte == 0) {
    if (HostSupportsSVE256 && Is256Bit) {
      if (Dst != LowerBits) {
        mov(Dst.Z(), LowerBits.Z());
      }
    } else if (OpSize == IR::OpSize::i64Bit) {
      mov(Dst.D(), LowerBits.D());
    } else if (HostSupportsSVE256 || Dst != LowerBits) {
      mov(Dst.Q(), LowerBits.Q());
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    if (Dst == LowerBits) {
      // Trivial case where we don't need to do any moves
      ext<ARMEmitter::OpType::Destructive>(Dst.Z(), Dst.Z(), UpperBits.Z(), CopyFromByte);
    } else if (Dst == UpperBits) {
      movprfx(VTMP2.Z(), LowerBits.Z());
      ext<ARMEmitter::OpType::Destructive>(VTMP2.Z(), VTMP2.Z(), UpperBits.Z(), CopyFromByte);
      mov(Dst.Z(), VTMP2.Z());
    } else {
      // No registers alias the destination, so we can safely move into it.
      movprfx(Dst.Z(), LowerBits.Z());
      ext<ARMEmitter::OpType::Destructive>(Dst.Z(), Dst.Z(), UpperBits.Z(), CopyFromByte);
    }
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      ext(Dst.D(), LowerBits.D(), UpperBits.D(), CopyFromByte);
    } else {
      ext(Dst.Q(), LowerBits.Q(), UpperBits.Q(), CopyFromByte);
    }
  }
}

DEF_OP(VUShrI) {
  const auto Op = IROp->C<IR::IROp_VUShrI>();
  const auto OpSize = IROp->Size;

  const auto BitShift = Op->BitShift;
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (BitShift >= IR::OpSizeAsBits(ElementSize)) {
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
  } else {
    if (HostSupportsSVE256 && Is256Bit) {
      if (BitShift == 0) {
        if (Dst != Vector) {
          mov(Dst.Z(), Vector.Z());
        }
      } else {
        lsr(SubRegSize, Dst.Z(), Vector.Z(), BitShift);
      }
    } else if (OpSize == IR::OpSize::i64Bit) {
      if (BitShift == 0) {
        mov(Dst.D(), Vector.D());
      } else if (ElementSize == IR::OpSize::i64Bit) {
        ushr(ARMEmitter::ScalarRegSize::i64Bit, Dst, Vector, BitShift);
      } else {
        ushr(SubRegSize, Dst.D(), Vector.D(), BitShift);
      }
    } else {
      if (BitShift == 0) {
        if (HostSupportsSVE256 || Dst != Vector) {
          mov(Dst.Q(), Vector.Q());
        }
      } else {
        ushr(SubRegSize, Dst.Q(), Vector.Q(), BitShift);
      }
    }
  }
}

DEF_OP(VSShrI) {
  const auto Op = IROp->C<IR::IROp_VSShrI>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  LOGMAN_THROW_A_FMT(ElementSize >= IR::OpSize::i8Bit && ElementSize <= IR::OpSize::i64Bit, "Invalid element size");
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Shift = std::min<uint8_t>(IR::OpSizeAsBits(ElementSize) - 1, Op->BitShift);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    if (Shift == 0) {
      if (Dst != Vector) {
        mov(Dst.Z(), Vector.Z());
      }
    } else {
      asr(SubRegSize, Dst.Z(), Vector.Z(), Shift);
    }
  } else if (OpSize == IR::OpSize::i64Bit) {
    if (Shift == 0) {
      mov(Dst.D(), Vector.D());
    } else if (ElementSize == IR::OpSize::i64Bit) {
      sshr(ARMEmitter::ScalarRegSize::i64Bit, Dst, Vector, Shift);
    } else {
      sshr(SubRegSize, Dst.D(), Vector.D(), Shift);
    }
  } else {
    if (Shift == 0) {
      if (HostSupportsSVE256 || Dst != Vector) {
        mov(Dst.Q(), Vector.Q());
      }
    } else {
      sshr(SubRegSize, Dst.Q(), Vector.Q(), Shift);
    }
  }
}

DEF_OP(VShlI) {
  const auto Op = IROp->C<IR::IROp_VShlI>();
  const auto OpSize = IROp->Size;

  const auto BitShift = Op->BitShift;
  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (BitShift >= IR::OpSizeAsBits(ElementSize)) {
    movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
  } else {
    if (HostSupportsSVE256 && Is256Bit) {
      if (BitShift == 0) {
        if (Dst != Vector) {
          mov(Dst.Z(), Vector.Z());
        }
      } else {
        lsl(SubRegSize, Dst.Z(), Vector.Z(), BitShift);
      }
    } else if (OpSize == IR::OpSize::i64Bit) {
      if (BitShift == 0) {
        mov(Dst.D(), Vector.D());
      } else if (ElementSize == IR::OpSize::i64Bit) {
        shl(ARMEmitter::ScalarRegSize::i64Bit, Dst, Vector, BitShift);
      } else {
        shl(SubRegSize, Dst.D(), Vector.D(), BitShift);
      }
    } else {
      if (BitShift == 0) {
        if (HostSupportsSVE256 || Dst != Vector) {
          mov(Dst.Q(), Vector.Q());
        }
      } else {
        shl(SubRegSize, Dst.Q(), Vector.Q(), BitShift);
      }
    }
  }
}

DEF_OP(VUShrNI) {
  const auto Op = IROp->C<IR::IROp_VUShrNI>();
  const auto OpSize = IROp->Size;

  const auto BitShift = Op->BitShift;
  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    if (BitShift == 0) {
      mov_imm(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), 0);
      uzp1(SubRegSize, Dst.Z(), Vector.Z(), VTMP1.Z());
    } else {
      shrnb(SubRegSize, Dst.Z(), Vector.Z(), BitShift);
      uzp1(SubRegSize, Dst.Z(), Dst.Z(), Dst.Z());
    }
  } else {
    if (BitShift == 0) {
      xtn(SubRegSize, Dst.D(), Vector.D());
    } else {
      shrn(SubRegSize, Dst.D(), Vector.D(), BitShift);
    }
  }
}

DEF_OP(VUShrNI2) {
  const auto Op = IROp->C<IR::IROp_VUShrNI2>();
  const auto OpSize = IROp->Size;

  const auto BitShift = Op->BitShift;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_16B;

    shrnb(SubRegSize, VTMP2.Z(), VectorUpper.Z(), BitShift);
    uzp1(SubRegSize, VTMP2.Z(), VTMP2.Z(), VTMP2.Z());

    if (Dst != VectorLower) {
      movprfx(Dst.Z(), VectorLower.Z());
    }
    splice<ARMEmitter::OpType::Destructive>(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP2.Z());
  } else {
    if (Dst == VectorLower) {
      shrn2(SubRegSize, Dst.Q(), VectorUpper.Q(), BitShift);
    } else if (Dst != VectorUpper) {
      mov(Dst.Q(), VectorLower.Q());
      shrn2(SubRegSize, Dst.Q(), VectorUpper.Q(), BitShift);
    } else {
      shrn(SubRegSize, VTMP1.D(), VectorUpper.D(), BitShift);
      zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VectorLower.Q(), VTMP1.Q());
    }
  }
}

DEF_OP(VRSHRN) {
  const auto Op = IROp->C<IR::IROp_VRSHRN>();
  const auto OpSize = IROp->Size;

  const auto BitShift = Op->BitShift;
  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    rshrnb(SubRegSize, Dst.Z(), Vector.Z(), BitShift);
    uzp1(SubRegSize, Dst.Z(), Dst.Z(), Dst.Z());
  } else {
    rshrn(SubRegSize, Dst.D(), Vector.D(), BitShift);
  }
}

DEF_OP(VRSHRNPair) {
  const auto Op = IROp->C<IR::IROp_VRSHRNPair>();
  const auto OpSize = IROp->Size;

  const auto BitShift = Op->BitShift;
  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    if (VectorLower == VectorUpper) {
      rshrnb(SubRegSize, Dst.Z(), VectorLower.Z(), BitShift);
      uzp1(SubRegSize, Dst.Z(), Dst.Z(), Dst.Z());
      return;
    }
    rshrnb(SubRegSize, VTMP1.Z(), VectorLower.Z(), BitShift);
    rshrnb(SubRegSize, VTMP2.Z(), VectorUpper.Z(), BitShift);
    uzp1(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    if (VectorLower == VectorUpper) {
      rshrn(SubRegSize, Dst.D(), VectorLower.D(), BitShift);
      dup(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Dst.Q(), 0);
      return;
    }
    if (Dst == VectorUpper) {
      // RSHRN writes the lower half and would destroy the upper input.
      mov(VTMP1.Q(), VectorUpper.Q());
      VectorUpper = VTMP1;
    }

    rshrn(SubRegSize, Dst.D(), VectorLower.D(), BitShift);
    rshrn2(SubRegSize, Dst.Q(), VectorUpper.Q(), BitShift);
  }
}

DEF_OP(VSXTL) {
  const auto Op = IROp->C<IR::IROp_VSXTL>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if ((HostSupportsSVE128 && !Is256Bit && !HostSupportsSVE256) || (HostSupportsSVE256 && Is256Bit)) {
    sunpklo(SubRegSize, Dst.Z(), Vector.Z());
  } else {
    sxtl(SubRegSize, Dst.D(), Vector.D());
  }
}

DEF_OP(VSXTL2) {
  const auto Op = IROp->C<IR::IROp_VSXTL2>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if ((HostSupportsSVE128 && !Is256Bit && !HostSupportsSVE256) || (HostSupportsSVE256 && Is256Bit)) {
    sunpkhi(SubRegSize, Dst.Z(), Vector.Z());
  } else {
    sxtl2(SubRegSize, Dst.Q(), Vector.Q());
  }
}

DEF_OP(VSSHLL) {
  const auto Op = IROp->C<IR::IROp_VSSHLL>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto BitShift = Op->BitShift;
  LOGMAN_THROW_A_FMT(BitShift < IR::OpSizeAsBits(IROp->ElementSize / 2), "Bitshift size too large for source element size: {} < {}",
                     BitShift, IR::OpSizeAsBits(IROp->ElementSize / 2));

  if (Is256Bit) {
    sunpklo(SubRegSize, Dst.Z(), Vector.Z());
    lsl(SubRegSize, Dst.Z(), Dst.Z(), BitShift);
  } else {
    sshll(SubRegSize, Dst.D(), Vector.D(), BitShift);
  }
}

DEF_OP(VSSHLL2) {
  const auto Op = IROp->C<IR::IROp_VSSHLL2>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto BitShift = Op->BitShift;
  LOGMAN_THROW_A_FMT(BitShift < IR::OpSizeAsBits(IROp->ElementSize / 2), "Bitshift size too large for source element size: {} < {}",
                     BitShift, IR::OpSizeAsBits(IROp->ElementSize / 2));

  if (Is256Bit) {
    sunpkhi(SubRegSize, Dst.Z(), Vector.Z());
    lsl(SubRegSize, Dst.Z(), Dst.Z(), BitShift);
  } else {
    sshll2(SubRegSize, Dst.Q(), Vector.Q(), BitShift);
  }
}

DEF_OP(VUXTL) {
  const auto Op = IROp->C<IR::IROp_VUXTL>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if ((HostSupportsSVE128 && !Is256Bit && !HostSupportsSVE256) || (HostSupportsSVE256 && Is256Bit)) {
    uunpklo(SubRegSize, Dst.Z(), Vector.Z());
  } else {
    uxtl(SubRegSize, Dst.D(), Vector.D());
  }
}

DEF_OP(VUXTL2) {
  const auto Op = IROp->C<IR::IROp_VUXTL2>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if ((HostSupportsSVE128 && !Is256Bit && !HostSupportsSVE256) || (HostSupportsSVE256 && Is256Bit)) {
    uunpkhi(SubRegSize, Dst.Z(), Vector.Z());
  } else {
    uxtl2(SubRegSize, Dst.Q(), Vector.Q());
  }
}

DEF_OP(VSQXTN) {
  const auto Op = IROp->C<IR::IROp_VSQXTN>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    // Note that SVE SQXTNB and SQXTNT are a tad different
    // in behavior compared to most other [name]B and [name]T
    // instructions.
    //
    // Most other bottom and top instructions operate
    // on even (bottom) or odd (top) elements and store each
    // result into the next subsequent element in the destination
    // vector
    //
    // SQXTNB and SQXTNT will operate on the same elements regardless
    // of which one is chosen, but will instead place results from
    // the operation into either each subsequent even (bottom) element
    // or odd (top) element. However the bottom instruction will zero the
    // odd elements out in the destination vector, while the top instruction
    // will leave the even elements alone (in a behavior similar to Adv.SIMD's
    // SQXTN/SQXTN2 instructions).
    //
    // e.g. consider this 64-bit (for brevity) vector with four 16-bit elements:
    //
    // ╔═══════════╗╔═══════════╗╔═══════════╗╔═══════════╗
    // ║  Value 3  ║║  Value 2  ║║  Value 1  ║║  Value 0  ║
    // ╚═══════════╝╚═══════════╝╚═══════════╝╚═══════════╝
    //
    // SQXTNB Dst.VnB, Src.VnH will result in:
    //
    // ╔═════╗╔═════╗╔═════╗╔═════╗╔═════╗╔═════╗╔═════╗╔═════╗
    // ║  0  ║║ V3  ║║  0  ║║ V2  ║║  0  ║║ V1  ║║  0  ║║ V0  ║
    // ╚═════╝╚═════╝╚═════╝╚═════╝╚═════╝╚═════╝╚═════╝╚═════╝
    //
    // This is kind of convenient, considering we only need
    // to use the bottom variant and then concatenate all the
    // even elements with SVE UZP1.

    sqxtnb(SubRegSize, Dst.Z(), Vector.Z());
    uzp1(SubRegSize, Dst.Z(), Dst.Z(), Dst.Z());
  } else {
    sqxtn(SubRegSize, Dst, Vector);
  }
}

DEF_OP(VSQXTN2) {
  const auto Op = IROp->C<IR::IROp_VSQXTN2>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    // We use the 16 byte mask due to how SPLICE works. We only
    // want to get at the first 16 bytes in the lower vector, so
    // that SPLICE will then begin copying the first 16 bytes
    // from the upper vector and begin placing them after the
    // previously copied lower 16 bytes.
    const auto Mask = PRED_TMP_16B;

    sqxtnb(SubRegSize, VTMP2.Z(), VectorUpper.Z());
    uzp1(SubRegSize, VTMP2.Z(), VTMP2.Z(), VTMP2.Z());

    // Need to use the destructive variant of SPLICE, since
    // the constructive variant requires a register list, and
    // we can't guarantee VectorLower and VectorUpper will always
    // have consecutive indexes with one another.
    if (Dst != VectorLower) {
      movprfx(Dst.Z(), VectorLower.Z());
    }
    splice<ARMEmitter::OpType::Destructive>(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP2.Z());
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      sqxtn(SubRegSize, VTMP2, VectorUpper);
      if (Dst != VectorLower) {
        zip1(ARMEmitter::SubRegSize::i32Bit, Dst.D(), VectorLower.D(), VTMP2.D());
      } else {
        ins(ARMEmitter::SubRegSize::i32Bit, Dst, 1, VTMP2, 0);
      }
    } else {
      if (Dst == VectorLower) {
        sqxtn2(SubRegSize, VectorLower, VectorUpper);
      } else if (Dst != VectorUpper) {
        mov(Dst.Q(), VectorLower.Q());
        sqxtn2(SubRegSize, Dst, VectorUpper);
      } else {
        sqxtn(SubRegSize, VTMP1, VectorUpper);
        zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VectorLower.Q(), VTMP1.Q());
      }
    }
  }
}

DEF_OP(VSQXTNPair) {
  const auto Op = IROp->C<IR::IROp_VSQXTNPair>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    // SQXTNB places narrowed results in the even lanes, so a single UZP1
    // packs VectorLower into the lower half and VectorUpper into the upper half.
    if (VectorLower == VectorUpper) {
      sqxtnb(SubRegSize, Dst.Z(), VectorLower.Z());
      uzp1(SubRegSize, Dst.Z(), Dst.Z(), Dst.Z());
      return;
    }
    sqxtnb(SubRegSize, VTMP1.Z(), VectorLower.Z());
    sqxtnb(SubRegSize, VTMP2.Z(), VectorUpper.Z());
    uzp1(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VectorLower.Q(), VectorUpper.Q());
      sqxtn(SubRegSize, Dst, Dst);
    } else {
      if (VectorLower == VectorUpper) {
        sqxtn(SubRegSize, Dst, VectorLower);
        dup(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Dst.Q(), 0);
        return;
      }
      if (Dst == VectorUpper) {
        // If the destination overlaps the upper then we need to move it temporarily.
        mov(VTMP1.Q(), VectorUpper.Q());
        VectorUpper = VTMP1;
      }
      sqxtn(SubRegSize, Dst, VectorLower);
      sqxtn2(SubRegSize, Dst, VectorUpper);
    }
  }
}

DEF_OP(VSQXTUN) {
  const auto Op = IROp->C<IR::IROp_VSQXTUN>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    sqxtunb(SubRegSize, Dst.Z(), Vector.Z());
    uzp1(SubRegSize, Dst.Z(), Dst.Z(), Dst.Z());
  } else {
    sqxtun(SubRegSize, Dst, Vector);
  }
}

DEF_OP(VSQXTUN2) {
  const auto Op = IROp->C<IR::IROp_VSQXTUN2>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  const auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    // NOTE: See VSQXTN2 implementation for an in-depth explanation
    //       of everything going on here.

    const auto Mask = PRED_TMP_16B;

    sqxtunb(SubRegSize, VTMP2.Z(), VectorUpper.Z());
    uzp1(SubRegSize, VTMP2.Z(), VTMP2.Z(), VTMP2.Z());

    if (Dst != VectorLower) {
      movprfx(Dst.Z(), VectorLower.Z());
    }
    splice<ARMEmitter::OpType::Destructive>(SubRegSize, Dst.Z(), Mask, Dst.Z(), VTMP2.Z());
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      sqxtun(SubRegSize, VTMP2, VectorUpper);
      if (Dst != VectorLower) {
        zip1(ARMEmitter::SubRegSize::i32Bit, Dst.D(), VectorLower.D(), VTMP2.D());
      } else {
        ins(ARMEmitter::SubRegSize::i32Bit, Dst, 1, VTMP2, 0);
      }
    } else {
      if (Dst == VectorLower) {
        sqxtun2(SubRegSize, VectorLower, VectorUpper);
      } else if (Dst != VectorUpper) {
        mov(Dst.Q(), VectorLower.Q());
        sqxtun2(SubRegSize, Dst, VectorUpper);
      } else {
        sqxtun(SubRegSize, VTMP1, VectorUpper);
        zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VectorLower.Q(), VTMP1.Q());
      }
    }
  }
}

DEF_OP(VSQXTUNPair) {
  const auto Op = IROp->C<IR::IROp_VSQXTUNPair>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto VectorLower = GetVReg(Op->VectorLower);
  auto VectorUpper = GetVReg(Op->VectorUpper);

  if (HostSupportsSVE256 && Is256Bit) {
    // SQXTUNB places narrowed results in the even lanes, so a single UZP1
    // packs VectorLower into the lower half and VectorUpper into the upper half.
    if (VectorLower == VectorUpper) {
      sqxtunb(SubRegSize, Dst.Z(), VectorLower.Z());
      uzp1(SubRegSize, Dst.Z(), Dst.Z(), Dst.Z());
      return;
    }
    sqxtunb(SubRegSize, VTMP1.Z(), VectorLower.Z());
    sqxtunb(SubRegSize, VTMP2.Z(), VectorUpper.Z());
    uzp1(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VectorLower.Q(), VectorUpper.Q());
      sqxtun(SubRegSize, Dst, Dst);
    } else {
      if (VectorLower == VectorUpper) {
        sqxtun(SubRegSize, Dst, VectorLower);
        dup(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), Dst.Q(), 0);
        return;
      }
      if (Dst == VectorUpper) {
        // If the destination overlaps the upper then we need to move it temporarily.
        mov(VTMP1.Q(), VectorUpper.Q());
        VectorUpper = VTMP1;
      }
      sqxtun(SubRegSize, Dst, VectorLower);
      sqxtun2(SubRegSize, Dst, VectorUpper);
    }
  }
}

DEF_OP(VSRSHR) {
  const auto Op = IROp->C<IR::IROp_VSRSHR>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubRegSize = ConvertSubRegSize16(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto BitShift = Op->BitShift;

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();
    // SVE SRSHR is destructive, so lets set up the destination
    // in the event we Dst and Vector don't alias.
    if (Dst != Vector) {
      movprfx(Dst.Z(), Vector.Z());
    }
    srshr(SubRegSize, Dst.Z(), Mask, Dst.Z(), BitShift);
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      srshr(SubRegSize, Dst.D(), Vector.D(), BitShift);
    } else {
      srshr(SubRegSize, Dst.Q(), Vector.Q(), BitShift);
    }
  }
}

DEF_OP(VSQSHL) {
  const auto Op = IROp->C<IR::IROp_VSQSHL>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto BitShift = Op->BitShift;

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();
    // SVE SQSHL is destructive, so lets set up the destination
    // in the event Dst and Vector don't alias
    if (Dst != Vector) {
      movprfx(Dst.Z(), Vector.Z());
    }
    sqshl(SubRegSize, Dst.Z(), Mask, Dst.Z(), BitShift);
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      sqshl(SubRegSize, Dst.D(), Vector.D(), BitShift);
    } else {
      sqshl(SubRegSize, Dst.Q(), Vector.Q(), BitShift);
    }
  }
}

DEF_OP(VUQSHL) {
  const auto Op = IROp->C<IR::IROp_VUQSHL>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto BitShift = Op->BitShift;

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();
    if (Dst != Vector) {
      movprfx(Dst.Z(), Vector.Z());
    }
    uqshl(SubRegSize, Dst.Z(), Mask, Dst.Z(), BitShift);
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      uqshl(SubRegSize, Dst.D(), Vector.D(), BitShift);
    } else {
      uqshl(SubRegSize, Dst.Q(), Vector.Q(), BitShift);
    }
  }
}

DEF_OP(VMul) {
  const auto Op = IROp->C<IR::IROp_VMul>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto SubRegSize = ConvertSubRegSize16(IROp);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    mul(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());
  } else {
    mul(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
  }
}

DEF_OP(VUSDot) {
  ///< Dest = Acc + dot(Vector1 (unsigned 8-bit), Vector2 (signed 8-bit))
  // Matches:
  // - SVE    - USDOT
  // - ASIMD  - USDOT
  const auto Op = IROp->C<IR::IROp_VUSDot>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Acc = GetVReg(Op->Acc);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  // USDOT accumulates in to its destination register,
  // so we need to emit a move if Acc != Dst
  ARMEmitter::VRegister DestTmp = Dst;
  if (Dst != Acc) {
    if (Dst != Vector1 && Dst != Vector2) {
      DestTmp = Dst;
    } else {
      DestTmp = VTMP1;
    }
  }

  if (HostSupportsSVE256 && Is256Bit) {
    if (Dst != Acc) {
      mov(DestTmp.Z(), Acc.Z());
    }

    usdot(DestTmp.Z(), Vector1.Z(), Vector2.Z());
    if (Dst != DestTmp) {
      mov(Dst.Z(), DestTmp.Z());
    }
  } else {
    if (Dst != Acc) {
      mov(DestTmp.Q(), Acc.Q());
    }

    usdot(DestTmp.Q(), Vector1.Q(), Vector2.Q());
    if (Dst != DestTmp) {
      mov(Dst.Q(), DestTmp.Q());
    }
  }
}

DEF_OP(VSDot) {
  ///< Dest = Acc + dot(Vector1 (signed 8-bit), Vector2 (signed 8-bit))
  // Matches:
  // - SVE    - SDOT
  // - ASIMD  - SDOT
  const auto Op = IROp->C<IR::IROp_VSDot>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Acc = GetVReg(Op->Acc);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  // SDOT accumulates in to its destination register,
  // so we need to emit a move if Acc != Dst
  ARMEmitter::VRegister DestTmp = Dst;
  if (Dst != Acc) {
    if (Dst != Vector1 && Dst != Vector2) {
      DestTmp = Dst;
    } else {
      DestTmp = VTMP1;
    }
  }

  if (HostSupportsSVE256 && Is256Bit) {
    if (Dst != Acc) {
      mov(DestTmp.Z(), Acc.Z());
    }

    sdot(ARMEmitter::SubRegSize::i32Bit, DestTmp.Z(), Vector1.Z(), Vector2.Z());
    if (Dst != DestTmp) {
      mov(Dst.Z(), DestTmp.Z());
    }
  } else {
    if (Dst != Acc) {
      mov(DestTmp.Q(), Acc.Q());
    }

    sdot(ARMEmitter::SubRegSize::i32Bit, DestTmp.Q(), Vector1.Q(), Vector2.Q());
    if (Dst != DestTmp) {
      mov(Dst.Q(), DestTmp.Q());
    }
  }
}

DEF_OP(VUAddLP) {
  const auto Op = IROp->C<IR::IROp_VUAddLP>();
  uaddlp(ConvertSubRegSize248(IROp), GetVReg(Node).Q(), GetVReg(Op->Vector).Q());
}

DEF_OP(VMAddUBS) {
  const auto Op = IROp->C<IR::IROp_VMAddUBS>();
  constexpr auto Half = ARMEmitter::SubRegSize::i16Bit;
  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto Even = GetVReg(Op->Even);
  const auto OddMinusEven = GetVReg(Op->OddMinusEven);

  auto& Stub = AddOpStub(&Arm64JITCore::EmitVMAddUBSStub, IROp, Node);
  cbnz_OrRestart(ARMEmitter::Size::i32Bit, GetReg(Op->MaySaturate), &Stub.ColdLabel);

  // With a = a0 + (a1 << 8) in each 16-bit element, a * c0 + a1 * (c1 - (c0 << 8)) = a0 * c0 + a1 * c1.
  ushr(Half, VTMP1.Q(), Vector.Q(), 8);
  if (Even == OddMinusEven) {
    // a * Even + (a >> 8) * Even == (a + (a >> 8)) * Even (mod 2^16).
    add(Half, VTMP1.Q(), VTMP1.Q(), Vector.Q());
    mul(Half, Dst.Q(), VTMP1.Q(), Even.Q());
  } else if (Vector == OddMinusEven) {
    // a * Even + (a >> 8) * a == a * (Even + (a >> 8)) (mod 2^16).
    add(Half, VTMP1.Q(), VTMP1.Q(), Even.Q());
    mul(Half, Dst.Q(), Vector.Q(), VTMP1.Q());
  } else if (Dst == OddMinusEven) {
    // Commute the products so OddMinusEven (Dst) is consumed first without a VTMP2 bounce.
    mul(Half, Dst.Q(), VTMP1.Q(), Dst.Q());
    mla(Half, Dst.Q(), Vector.Q(), Even.Q());
  } else {
    mul(Half, Dst.Q(), Vector.Q(), Even.Q());
    mla(Half, Dst.Q(), VTMP1.Q(), OddMinusEven.Q());
  }
  BindOrRestart(&Stub.ResumeLabel);
}

DEF_OP(VMAddUBSWD) {
  const auto Op = IROp->C<IR::IROp_VMAddUBSWD>();
  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto Bytes = GetVReg(Op->Bytes);

  auto& Stub = AddOpStub(&Arm64JITCore::EmitVMAddUBSWDStub, IROp, Node);
  cbnz_OrRestart(ARMEmitter::Size::i32Bit, GetReg(Op->NotDotProduct), &Stub.ColdLabel);

  const auto Sum = Dst == Vector || Dst == Bytes ? VTMP1 : Dst;
  movi(ARMEmitter::SubRegSize::i64Bit, Sum.Q(), 0);
  usdot(Sum.Q(), Vector.Q(), Bytes.Q());
  if (Sum != Dst) {
    mov(Dst.Q(), Sum.Q());
  }
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EmitVMAddUBSStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VMAddUBS>();
  constexpr auto Half = ARMEmitter::SubRegSize::i16Bit;
  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto Even = GetVReg(Op->Even);

  // VTMP1 = the odd products. Each product fits in 16 bits.
  shl(Half, VTMP1.Q(), Even.Q(), 8);
  add(Half, VTMP1.Q(), VTMP1.Q(), GetVReg(Op->OddMinusEven).Q());
  ushr(Half, VTMP2.Q(), Vector.Q(), 8);
  mul(Half, VTMP1.Q(), VTMP1.Q(), VTMP2.Q());

  // VTMP2 = the even products
  shl(Half, VTMP2.Q(), Vector.Q(), 8);
  ushr(Half, VTMP2.Q(), VTMP2.Q(), 8);
  mul(Half, VTMP2.Q(), VTMP2.Q(), Even.Q());

  sqadd(Half, Dst.Q(), VTMP1.Q(), VTMP2.Q());
}

void Arm64JITCore::EmitVMAddUBSWDStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VMAddUBSWD>();
  constexpr auto Half = ARMEmitter::SubRegSize::i16Bit;
  constexpr auto Word = ARMEmitter::SubRegSize::i32Bit;
  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);
  const auto Bytes = GetVReg(Op->Bytes);
  const auto Words = GetVReg(Op->Words);

  // PMADDUBSW needs a third temporary register. That is Dst, so keep Words elsewhere if it is in the same register.
  if (Dst == Words) {
    umov<ARMEmitter::SubRegSize::i64Bit>(TMP1, Words, 0);
    umov<ARMEmitter::SubRegSize::i64Bit>(TMP2, Words, 1);
  }

  // VTMP1 = the odd products
  ushr(Half, VTMP1.Q(), Vector.Q(), 8);
  sshr(Half, VTMP2.Q(), Bytes.Q(), 8);
  mul(Half, VTMP1.Q(), VTMP1.Q(), VTMP2.Q());

  // VTMP2 = the even products: (2 * (u8 << 7) * (s8 << 8)) >> 16. Dst may be Vector or Bytes, which aren't needed any more after this.
  shl(Half, VTMP2.Q(), Vector.Q(), 8);
  ushr(Half, VTMP2.Q(), VTMP2.Q(), 1);
  shl(Half, Dst.Q(), Bytes.Q(), 8);
  sqdmulh(Half, VTMP2.Q(), VTMP2.Q(), Dst.Q());

  sqadd(Half, VTMP1.Q(), VTMP1.Q(), VTMP2.Q());

  if (Dst == Words) {
    fmov(ARMEmitter::Size::i64Bit, Dst.D(), TMP1);
    fmov(ARMEmitter::Size::i64Bit, Dst, TMP2, true);
  }

  // PMADDWD
  smull2(Word, VTMP2.Q(), VTMP1.Q(), Words.Q());
  smull(Word, VTMP1.D(), VTMP1.D(), Words.D());
  addp(Word, Dst.Q(), VTMP1.Q(), VTMP2.Q());
}

DEF_OP(VSAddLP) {
  const auto Op = IROp->C<IR::IROp_VSAddLP>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    // SVE only has the accumulating form, so accumulate in to a zeroed register.
    // Zero a temporary instead if Dst aliases the source.
    const auto DestTmp = Dst == Vector ? VTMP1 : Dst;
    dup_imm(SubRegSize, DestTmp.Z(), 0);
    sadalp(SubRegSize, DestTmp.Z(), PRED_TMP_32B.Merging(), Vector.Z());
    if (Dst != DestTmp) {
      mov(Dst.Z(), DestTmp.Z());
    }
  } else {
    saddlp(SubRegSize, Dst.Q(), Vector.Q());
  }
}

DEF_OP(VSAdALP) {
  const auto Op = IROp->C<IR::IROp_VSAdALP>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Acc = GetVReg(Op->Acc);
  const auto Vector = GetVReg(Op->Vector);

  // SADALP accumulates in to its destination register,
  // so we need to emit a move if Acc != Dst
  ARMEmitter::VRegister DestTmp = Dst;
  if (Dst != Acc) {
    DestTmp = Dst != Vector ? Dst : VTMP1;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    if (Dst != Acc) {
      mov(DestTmp.Z(), Acc.Z());
    }

    sadalp(SubRegSize, DestTmp.Z(), PRED_TMP_32B.Merging(), Vector.Z());
    if (Dst != DestTmp) {
      mov(Dst.Z(), DestTmp.Z());
    }
  } else {
    if (Dst != Acc && Dst == Vector) {
      // ASIMD has the non-accumulating form, which is cheaper than shuffling through a temporary.
      saddlp(SubRegSize, VTMP1.Q(), Vector.Q());
      add(SubRegSize, Dst.Q(), Acc.Q(), VTMP1.Q());
      return;
    }

    if (Dst != Acc) {
      mov(Dst.Q(), Acc.Q());
    }

    sadalp(SubRegSize, Dst.Q(), Vector.Q());
  }
}

DEF_OP(VUMull) {
  const auto Op = IROp->C<IR::IROp_VUMull>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    umullb(SubRegSize, VTMP1.Z(), Vector1.Z(), Vector2.Z());
    umullt(SubRegSize, VTMP2.Z(), Vector1.Z(), Vector2.Z());
    zip1(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    umull(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
  }
}

DEF_OP(VSMull) {
  const auto Op = IROp->C<IR::IROp_VSMull>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    smullb(SubRegSize, VTMP1.Z(), Vector1.Z(), Vector2.Z());
    smullt(SubRegSize, VTMP2.Z(), Vector1.Z(), Vector2.Z());
    zip1(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    smull(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
  }
}

DEF_OP(VUMull2) {
  const auto Op = IROp->C<IR::IROp_VUMull2>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    umullb(SubRegSize, VTMP1.Z(), Vector1.Z(), Vector2.Z());
    umullt(SubRegSize, VTMP2.Z(), Vector1.Z(), Vector2.Z());
    zip2(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    umull2(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
  }
}

DEF_OP(VSMull2) {
  const auto Op = IROp->C<IR::IROp_VSMull2>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (HostSupportsSVE256 && Is256Bit) {
    smullb(SubRegSize, VTMP1.Z(), Vector1.Z(), Vector2.Z());
    smullt(SubRegSize, VTMP2.Z(), Vector1.Z(), Vector2.Z());
    zip2(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    smull2(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
  }
}

DEF_OP(VUMulH) {
  const auto Op = IROp->C<IR::IROp_VUMulH>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  const auto SubRegSizeLarger = ElementSize == IR::OpSize::i8Bit  ? ARMEmitter::SubRegSize::i16Bit :
                                ElementSize == IR::OpSize::i16Bit ? ARMEmitter::SubRegSize::i32Bit :
                                ElementSize == IR::OpSize::i32Bit ? ARMEmitter::SubRegSize::i64Bit :
                                                                    ARMEmitter::SubRegSize::i8Bit;

  if (HostSupportsSVE256 && Is256Bit) {
    umulh(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());
  } else if (HostSupportsSVE128 && Is128Bit) {
    if (HostSupportsSVE256) {
      // Do predicated to ensure upper-bits get zero as expected
      const auto Mask = PRED_TMP_16B.Merging();

      if (Dst == Vector1) {
        umulh(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
      } else if (Dst == Vector2) {
        umulh(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector1.Z());
      } else {
        // Destination register doesn't overlap either source.
        // NOTE: SVE umulh (predicated) is a destructive operation.
        movprfx(Dst.Z(), Vector1.Z());
        umulh(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
      }
    } else {
      umulh(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());
    }
  } else if (OpSize == IR::OpSize::i64Bit) {
    umull(SubRegSizeLarger, Dst.D(), Vector1.D(), Vector2.D());
    shrn(SubRegSize, Dst.D(), Dst.D(), IR::OpSizeAsBits(ElementSize));
  } else {
    // ASIMD doesn't have a umulh. Need to emulate.
    umull2(SubRegSizeLarger, VTMP1.Q(), Vector1.Q(), Vector2.Q());
    umull(SubRegSizeLarger, Dst.D(), Vector1.D(), Vector2.D());
    uzp2(SubRegSize, Dst.Q(), Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSMulH) {
  const auto Op = IROp->C<IR::IROp_VSMulH>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  const auto SubRegSizeLarger = ElementSize == IR::OpSize::i8Bit  ? ARMEmitter::SubRegSize::i16Bit :
                                ElementSize == IR::OpSize::i16Bit ? ARMEmitter::SubRegSize::i32Bit :
                                ElementSize == IR::OpSize::i32Bit ? ARMEmitter::SubRegSize::i64Bit :
                                                                    ARMEmitter::SubRegSize::i8Bit;

  if (HostSupportsSVE256 && Is256Bit) {
    smulh(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());
  } else if (HostSupportsSVE128 && Is128Bit) {
    if (HostSupportsSVE256) {
      // Do predicated to ensure upper-bits get zero as expected
      const auto Mask = PRED_TMP_16B.Merging();

      if (Dst == Vector1) {
        smulh(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
      } else if (Dst == Vector2) {
        smulh(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector1.Z());
      } else {
        // Destination register doesn't overlap either source.
        // NOTE: SVE umulh (predicated) is a destructive operation.
        movprfx(Dst.Z(), Vector1.Z());
        smulh(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z());
      }
    } else {
      smulh(SubRegSize, Dst.Z(), Vector1.Z(), Vector2.Z());
    }
  } else if (OpSize == IR::OpSize::i64Bit) {
    smull(SubRegSizeLarger, Dst.D(), Vector1.D(), Vector2.D());
    shrn(SubRegSize, Dst.D(), Dst.D(), IR::OpSizeAsBits(ElementSize));
  } else {
    // ASIMD doesn't have a umulh. Need to emulate.
    smull2(SubRegSizeLarger, VTMP1.Q(), Vector1.Q(), Vector2.Q());
    smull(SubRegSizeLarger, Dst.D(), Vector1.D(), Vector2.D());
    uzp2(SubRegSize, Dst.Q(), Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VUABDL) {
  const auto Op = IROp->C<IR::IROp_VUABDL>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 && Is256Bit) {
      dup_imm(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), 0);
    } else {
      movi(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), 0);
    }
    return;
  }

  if (HostSupportsSVE256 && Is256Bit) {
    // To mimic the behavior of AdvSIMD UABDL, we need to get the
    // absolute difference of the even elements (UADBLB), get the
    // absolute difference of the odd elemenets (UABDLT), then
    // interleave the results in both vectors together.

    uabdlb(SubRegSize, VTMP1.Z(), Vector1.Z(), Vector2.Z());
    uabdlt(SubRegSize, VTMP2.Z(), Vector1.Z(), Vector2.Z());
    zip1(SubRegSize, Dst.Z(), VTMP1.Z(), VTMP2.Z());
  } else {
    uabdl(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
  }
}

DEF_OP(VUABAL) {
  const auto Op = IROp->C<IR::IROp_VUABAL>();
  const auto SubRegSize = ConvertSubRegSize248(IROp);

  const auto Dst = GetVReg(Node);
  const auto Acc = GetVReg(Op->Acc);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    if (HostSupportsSVE256 || Dst != Acc) {
      mov(Dst.Q(), Acc.Q());
    }
    return;
  }

  if (Dst == Acc) {
    uabal(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
  } else if (Dst != Vector1 && Dst != Vector2) {
    mov(Dst.Q(), Acc.Q());
    uabal(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
  } else {
    uabdl(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
    add(SubRegSize, Dst.Q(), Dst.Q(), Acc.Q());
  }
}

DEF_OP(VUSAD8) {
  using ARMEmitter::SubRegSize;
  const auto Op = IROp->C<IR::IROp_VUSAD8>();
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  if (Vector1 == Vector2) {
    // |x - x| == 0 unconditionally for every byte lane (AdvSIMD MOVI also zeroes Z[Dst][VL-1:128]).
    movi(SubRegSize::i64Bit, Dst.Q(), 0);
    return;
  }

  if (IROp->Size == IR::OpSize::i256Bit) {
    LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
    // Sum even and odd byte differences into adjacent pairs before reducing.
    // Keep both sources intact until UABALT, even when Dst aliases an input.
    uabdlb(SubRegSize::i16Bit, VTMP1.Z(), Vector1.Z(), Vector2.Z());
    uabalt(SubRegSize::i16Bit, VTMP1.Z(), Vector1.Z(), Vector2.Z());
    dup_imm(SubRegSize::i32Bit, VTMP2.Z(), 0);
    uadalp(SubRegSize::i32Bit, VTMP2.Z(), PRED_TMP_32B.Merging(), VTMP1.Z());
    dup_imm(SubRegSize::i64Bit, Dst.Z(), 0);
    uadalp(SubRegSize::i64Bit, Dst.Z(), PRED_TMP_32B.Merging(), VTMP2.Z());
  } else {
    // |a - b| fits in a byte. Widen at each pairwise sum, keeping the two
    // groups of eight bytes independent and zero-extending each sum to 64 bits.
    uabd(SubRegSize::i8Bit, Dst.Q(), Vector1.Q(), Vector2.Q());
    uaddlp(SubRegSize::i16Bit, Dst.Q(), Dst.Q());
    uaddlp(SubRegSize::i32Bit, Dst.Q(), Dst.Q());
    uaddlp(SubRegSize::i64Bit, Dst.Q(), Dst.Q());
  }
}

DEF_OP(VTBL1) {
  const auto Op = IROp->C<IR::IROp_VTBL1>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto VectorIndices = GetVReg(Op->VectorIndices);
  const auto VectorTable = GetVReg(Op->VectorTable);

  switch (OpSize) {
  case IR::OpSize::i64Bit: {
    tbl(Dst.D(), VectorTable.Q(), VectorIndices.D());
    break;
  }
  case IR::OpSize::i128Bit: {
    tbl(Dst.Q(), VectorTable.Q(), VectorIndices.Q());
    break;
  }
  case IR::OpSize::i256Bit: {
    LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Host does not support SVE. Cannot perform 256-bit table lookup");

    tbl(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), VectorTable.Z(), VectorIndices.Z());
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unknown OpSize: {}", OpSize); break;
  }
}

DEF_OP(VTBL2) {
  const bool PrevTableCached = VTBL2TableCached;
  VTBL2TableCached = false;

  const auto Op = IROp->C<IR::IROp_VTBL2>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto VectorIndices = GetVReg(Op->VectorIndices);
  auto VectorTable1 = GetVReg(Op->VectorTable1);
  auto VectorTable2 = GetVReg(Op->VectorTable2);

  if (!ARMEmitter::AreVectorsSequential(VectorTable1, VectorTable2)) {
    const bool ReuseCachedTable = PrevTableCached && VTBL2CachedOpSize == OpSize && VTBL2CachedTable1 == VectorTable1 &&
                                  VTBL2CachedTable2 == VectorTable2 && VTBL2CachedDst != VectorTable1 && VTBL2CachedDst != VectorTable2;
    // If a source borders the scratch pair, keep it in place. The choice of
    // registers depends only on the original table pair, also on a cache hit.
    static_assert(ARMEmitter::AreVectorsSequential(VTMP1, VTMP2));
    auto First = VTMP1;
    auto Second = VTMP2;
    if (OpSize != IR::OpSize::i256Bit) {
      if (ARMEmitter::AreVectorsSequential(VectorTable1, VTMP1)) {
        First = VectorTable1;
        Second = VTMP1;
      } else if (ARMEmitter::AreVectorsSequential(VTMP2, VectorTable2)) {
        First = VTMP2;
        Second = VectorTable2;
      }
    }
    if (!ReuseCachedTable) {
      if (OpSize == IR::OpSize::i256Bit) {
        mov(First.Z(), VectorTable1.Z());
        mov(Second.Z(), VectorTable2.Z());
      } else {
        if (First != VectorTable1) {
          mov(First.Q(), VectorTable1.Q());
        }
        if (Second != VectorTable2) {
          mov(Second.Q(), VectorTable2.Q());
        }
      }
    }

    VTBL2TableCached = true;
    VTBL2CachedOpSize = OpSize;
    VTBL2CachedTable1 = VectorTable1;
    VTBL2CachedTable2 = VectorTable2;
    VTBL2CachedDst = Dst;
    VectorTable1 = First;
    VectorTable2 = Second;
  }

  switch (OpSize) {
  case IR::OpSize::i64Bit: {
    tbl(Dst.D(), VectorTable1.Q(), VectorTable2.Q(), VectorIndices.D());
    break;
  }
  case IR::OpSize::i128Bit: {
    tbl(Dst.Q(), VectorTable1.Q(), VectorTable2.Q(), VectorIndices.Q());
    break;
  }
  case IR::OpSize::i256Bit: {
    LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Host does not support SVE. Cannot perform 256-bit table lookup");

    tbl(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), VectorTable1.Z(), VectorTable2.Z(), VectorIndices.Z());
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unknown OpSize: {}", OpSize); break;
  }
}

DEF_OP(VTBX1) {
  const auto Op = IROp->C<IR::IROp_VTBX1>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto VectorSrcDst = GetVReg(Op->VectorSrcDst);
  const auto VectorIndices = GetVReg(Op->VectorIndices);
  const auto VectorTable = GetVReg(Op->VectorTable);

  if (Dst != VectorSrcDst) {
    const bool DirectDst = Dst != VectorTable && Dst != VectorIndices;
    const auto TmpDst = DirectDst ? Dst : VTMP1;
    switch (OpSize) {
    case IR::OpSize::i64Bit: {
      mov(TmpDst.D(), VectorSrcDst.D());
      tbx(TmpDst.D(), VectorTable.Q(), VectorIndices.D());
      if (!DirectDst) {
        mov(Dst.D(), VTMP1.D());
      }
      break;
    }
    case IR::OpSize::i128Bit: {
      mov(TmpDst.Q(), VectorSrcDst.Q());
      tbx(TmpDst.Q(), VectorTable.Q(), VectorIndices.Q());
      if (!DirectDst) {
        mov(Dst.Q(), VTMP1.Q());
      }
      break;
    }
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Host does not support SVE. Cannot perform 256-bit table lookup");
      mov(TmpDst.Z(), VectorSrcDst.Z());
      tbx(ARMEmitter::SubRegSize::i8Bit, TmpDst.Z(), VectorTable.Z(), VectorIndices.Z());
      if (!DirectDst) {
        mov(Dst.Z(), VTMP1.Z());
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unknown OpSize: {}", OpSize); break;
    }
  } else {
    switch (OpSize) {
    case IR::OpSize::i64Bit: {
      tbx(VectorSrcDst.D(), VectorTable.Q(), VectorIndices.D());
      break;
    }
    case IR::OpSize::i128Bit: {
      tbx(VectorSrcDst.Q(), VectorTable.Q(), VectorIndices.Q());
      break;
    }
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Host does not support SVE. Cannot perform 256-bit table lookup");

      tbx(ARMEmitter::SubRegSize::i8Bit, VectorSrcDst.Z(), VectorTable.Z(), VectorIndices.Z());
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unknown OpSize: {}", OpSize); break;
    }
  }
}

DEF_OP(VRev32) {
  const auto Op = IROp->C<IR::IROp_VRev32>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i8Bit || ElementSize == IR::OpSize::i16Bit, "Invalid size");
  const auto SubRegSize = ElementSize == IR::OpSize::i8Bit ? ARMEmitter::SubRegSize::i8Bit : ARMEmitter::SubRegSize::i16Bit;

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    switch (ElementSize) {
    case IR::OpSize::i8Bit: {
      revb(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Mask, Vector.Z());
      break;
    }
    case IR::OpSize::i16Bit: {
      revh(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), Mask, Vector.Z());
      break;
    }
    default: LOGMAN_MSG_A_FMT("Invalid Element Size: {}", ElementSize); break;
    }
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      rev32(SubRegSize, Dst.D(), Vector.D());
    } else {
      rev32(SubRegSize, Dst.Q(), Vector.Q());
    }
  }
}


DEF_OP(VRev64) {
  const auto Op = IROp->C<IR::IROp_VRev64>();
  const auto OpSize = IROp->Size;

  const auto ElementSize = Op->Header.ElementSize;
  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    switch (ElementSize) {
    case IR::OpSize::i8Bit: {
      revb(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Vector.Z());
      break;
    }
    case IR::OpSize::i16Bit: {
      revh(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Vector.Z());
      break;
    }
    case IR::OpSize::i32Bit: {
      revw(ARMEmitter::SubRegSize::i64Bit, Dst.Z(), Mask, Vector.Z());
      break;
    }
    default: LOGMAN_MSG_A_FMT("Invalid Element Size: {}", ElementSize); break;
    }
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      rev64(SubRegSize, Dst.D(), Vector.D());
    } else {
      rev64(SubRegSize, Dst.Q(), Vector.Q());
    }
  }
}

DEF_OP(VFCADD) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFCADD>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);

  LOGMAN_THROW_A_FMT(Op->Rotate == 90 || Op->Rotate == 270, "Invalidate Rotate");
  const auto Rotate = Op->Rotate == 90 ? ARMEmitter::Rotation::ROTATE_90 : ARMEmitter::Rotation::ROTATE_270;

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();

    if (Dst == Vector1) {
      // Trivial case where we already have first vector in the destination
      // register. We can just do the operation in place.
      fcadd(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z(), Rotate);
    } else if (Dst == Vector2) {
      // SVE FCADD is a destructive operation, so we need
      // a temporary for performing operations.
      movprfx(VTMP1.Z(), Vector1.Z());
      fcadd(SubRegSize, VTMP1.Z(), Mask, VTMP1.Z(), Vector2.Z(), Rotate);
      mov(Dst.Z(), VTMP1.Z());
    } else {
      // We have no source/dest aliasing, so we can move into the destination.
      movprfx(Dst.Z(), Vector1.Z());
      fcadd(SubRegSize, Dst.Z(), Mask, Dst.Z(), Vector2.Z(), Rotate);
    }
  } else {
    if (OpSize == IR::OpSize::i64Bit) {
      fcadd(SubRegSize, Dst.D(), Vector1.D(), Vector2.D(), Rotate);
    } else {
      fcadd(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q(), Rotate);
    }
  }
}

DEF_OP(VMulElement) {
  const auto Op = IROp->C<IR::IROp_VMulElement>();
  mul(ARMEmitter::SubRegSize::i32Bit, GetVReg(Node).Q(), GetVReg(Op->Vector1).Q(), GetVReg(Op->Vector2).Q(), Op->Index);
}

DEF_OP(VFMulElement) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFMulElement>();
  fmul(ConvertSubRegSize248(IROp), GetVReg(Node).Q(), GetVReg(Op->Vector1).Q(), GetVReg(Op->Vector2).Q(), Op->Index);
}

DEF_OP(VFMLAElement) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFMLAElement>();
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (HostSupportsSVE128 && !HostSupportsSVE256 && Dst != Addend && (Dst == Vector1 || Dst == Vector2)) {
    const auto Mask = PRED_TMP_16B.Merging();
    if (Dst == Vector1) {
      dup(SubRegSize, VTMP2.Q(), Vector2.Q(), Op->Index);
      fmad(SubRegSize, Dst.Z(), Mask, VTMP2.Z(), Addend.Z());
    } else {
      dup(SubRegSize, Dst.Q(), Vector2.Q(), Op->Index);
      fmad(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Addend.Z());
    }
    return;
  }

  // FMLA reads its destination. Don't overwrite either multiplicand when seeding the accumulator.
  const auto Acc = Dst != Addend && (Dst == Vector1 || Dst == Vector2) ? VTMP1 : Dst;
  if (Acc != Addend) {
    mov(Acc.Q(), Addend.Q());
  }
  fmla(SubRegSize, Acc.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
  if (Dst != Acc) {
    mov(Dst.Q(), Acc.Q());
  }
}

DEF_OP(VFNMLAElement) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFNMLAElement>();
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (HostSupportsSVE128 && !HostSupportsSVE256 && Dst != Addend && (Dst == Vector1 || Dst == Vector2)) {
    const auto Mask = PRED_TMP_16B.Merging();
    if (Dst == Vector1) {
      dup(SubRegSize, VTMP2.Q(), Vector2.Q(), Op->Index);
      fmsb(SubRegSize, Dst.Z(), Mask, VTMP2.Z(), Addend.Z());
    } else {
      dup(SubRegSize, Dst.Q(), Vector2.Q(), Op->Index);
      fmsb(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Addend.Z());
    }
    return;
  }

  // FMLS reads its destination. Don't overwrite either multiplicand when seeding the accumulator.
  const auto Acc = Dst != Addend && (Dst == Vector1 || Dst == Vector2) ? VTMP1 : Dst;
  if (Acc != Addend) {
    mov(Acc.Q(), Addend.Q());
  }
  fmls(SubRegSize, Acc.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
  if (Dst != Acc) {
    mov(Dst.Q(), Acc.Q());
  }
}

DEF_OP(VFMLSElement) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFMLSElement>();
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (HostSupportsSVE128) {
    const auto Mask = PRED_TMP_16B.Merging();
    if (Dst == Addend) {
      dup(SubRegSize, VTMP2.Q(), Vector2.Q(), Op->Index);
      fnmls(SubRegSize, Dst.Z(), Mask, Vector1.Z(), VTMP2.Z());
    } else if (Dst == Vector1) {
      dup(SubRegSize, VTMP2.Q(), Vector2.Q(), Op->Index);
      fnmsb(SubRegSize, Dst.Z(), Mask, VTMP2.Z(), Addend.Z());
    } else {
      dup(SubRegSize, Dst.Q(), Vector2.Q(), Op->Index);
      fnmsb(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Addend.Z());
    }
    return;
  }

  // ASIMD negates Addend into Acc before FMLA, so Acc cannot alias either multiplicand.
  const auto Acc = (Dst == Vector1 || Dst == Vector2) ? VTMP1 : Dst;
  fneg(SubRegSize, Acc.Q(), Addend.Q());
  fmla(SubRegSize, Acc.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
  if (Dst != Acc) {
    mov(Dst.Q(), Acc.Q());
  }
}

DEF_OP(VFNMLSElement) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFNMLSElement>();
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (HostSupportsSVE128) {
    const auto Mask = PRED_TMP_16B.Merging();
    if (Dst == Addend) {
      dup(SubRegSize, VTMP2.Q(), Vector2.Q(), Op->Index);
      fnmla(SubRegSize, Dst.Z(), Mask, Vector1.Z(), VTMP2.Z());
    } else if (Dst == Vector1) {
      dup(SubRegSize, VTMP2.Q(), Vector2.Q(), Op->Index);
      fnmad(SubRegSize, Dst.Z(), Mask, VTMP2.Z(), Addend.Z());
    } else {
      dup(SubRegSize, Dst.Q(), Vector2.Q(), Op->Index);
      fnmad(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Addend.Z());
    }
    return;
  }

  // ASIMD negates Addend into Acc before FMLS, so Acc cannot alias either multiplicand.
  const auto Acc = (Dst == Vector1 || Dst == Vector2) ? VTMP1 : Dst;
  fneg(SubRegSize, Acc.Q(), Addend.Q());
  fmls(SubRegSize, Acc.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
  if (Dst != Acc) {
    mov(Dst.Q(), Acc.Q());
  }
}

DEF_OP(VSQRDMLAH) {
  const auto Op = IROp->C<IR::IROp_VSQRDMLAH>();
  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (Dst != Addend && (Dst == Vector1 || Dst == Vector2)) {
    mov(VTMP1.Q(), Addend.Q());
    sqrdmlah(SubRegSize, VTMP1.Q(), Vector1.Q(), Vector2.Q());
    mov(Dst.Q(), VTMP1.Q());
    return;
  }

  if (Dst != Addend) {
    mov(Dst.Q(), Addend.Q());
  }
  sqrdmlah(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
}

DEF_OP(VMLA) {
  const auto Op = IROp->C<IR::IROp_VMLA>();
  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (Dst != Addend) {
    mul(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
    add(SubRegSize, Dst.Q(), Dst.Q(), Addend.Q());
    return;
  }

  mla(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
}

DEF_OP(VMLS) {
  const auto Op = IROp->C<IR::IROp_VMLS>();
  const auto SubRegSize = ConvertSubRegSize4(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (Dst != Addend) {
    mul(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
    sub(SubRegSize, Dst.Q(), Addend.Q(), Dst.Q());
    return;
  }

  mls(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
}

DEF_OP(VSMLAL) {
  const auto Op = IROp->C<IR::IROp_VSMLAL>();
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (Dst != Addend && (Dst == Vector1 || Dst == Vector2)) {
    smull(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
    add(SubRegSize, Dst.Q(), Dst.Q(), Addend.Q());
    return;
  }

  if (Dst != Addend) {
    mov(Dst.Q(), Addend.Q());
  }
  smlal(SubRegSize, Dst.D(), Vector1.D(), Vector2.D());
}

DEF_OP(VSMLAL2) {
  const auto Op = IROp->C<IR::IROp_VSMLAL2>();
  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (Dst != Addend && (Dst == Vector1 || Dst == Vector2)) {
    smull2(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
    add(SubRegSize, Dst.Q(), Dst.Q(), Addend.Q());
    return;
  }

  if (Dst != Addend) {
    mov(Dst.Q(), Addend.Q());
  }
  smlal2(SubRegSize, Dst.Q(), Vector1.Q(), Vector2.Q());
}

DEF_OP(VMLAElement) {
  const auto Op = IROp->C<IR::IROp_VMLAElement>();
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (Dst != Addend && (Dst == Vector1 || Dst == Vector2)) {
    mul(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
    add(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), Dst.Q(), Addend.Q());
    return;
  }

  if (Dst != Addend) {
    mov(Dst.Q(), Addend.Q());
  }
  mla(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
}

DEF_OP(VMLSElement) {
  const auto Op = IROp->C<IR::IROp_VMLSElement>();
  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto Addend = GetVReg(Op->Addend);

  if (Dst != Addend && (Dst == Vector1 || Dst == Vector2)) {
    mul(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
    sub(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), Addend.Q(), Dst.Q());
    return;
  }

  if (Dst != Addend) {
    mov(Dst.Q(), Addend.Q());
  }
  mls(ARMEmitter::SubRegSize::i32Bit, Dst.Q(), Vector1.Q(), Vector2.Q(), Op->Index);
}

DEF_OP(VFMLA) {
  ///< Dest = (Vector1 * Vector2) + Addend
  // Matches:
  // - SVE    - FMLA
  // - ASIMD  - FMLA
  // - Scalar - FMADD
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFMLA>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto VectorAddend = GetVReg(Op->Addend);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();
    if (Dst == VectorAddend) {
      fmla(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    } else if (Dst == Vector1) {
      fmad(SubRegSize, Dst.Z(), Mask, Vector2.Z(), VectorAddend.Z());
    } else if (Dst == Vector2) {
      fmad(SubRegSize, Dst.Z(), Mask, Vector1.Z(), VectorAddend.Z());
    } else {
      movprfx(Dst.Z(), VectorAddend.Z());
      fmla(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    }
  } else if (HostSupportsSVE128 && !HostSupportsSVE256 && OpSize == IR::OpSize::i128Bit && Dst != VectorAddend &&
             (Dst == Vector1 || Dst == Vector2)) {
    const auto Mask = PRED_TMP_16B.Merging();
    fmad(SubRegSize, Dst.Z(), Mask, (Dst == Vector1 ? Vector2 : Vector1).Z(), VectorAddend.Z());
  } else {
    if (IROp->ElementSize == OpSize) {
      if (IROp->ElementSize == IR::OpSize::i16Bit) {
        fmadd(Dst.H(), Vector1.H(), Vector2.H(), VectorAddend.H());
      } else if (IROp->ElementSize == IR::OpSize::i32Bit) {
        fmadd(Dst.S(), Vector1.S(), Vector2.S(), VectorAddend.S());
      } else if (IROp->ElementSize == IR::OpSize::i64Bit) {
        fmadd(Dst.D(), Vector1.D(), Vector2.D(), VectorAddend.D());
      }
      return;
    }
    ARMEmitter::VRegister DestTmp = Dst;
    if (Dst != VectorAddend) {
      if (Dst != Vector1 && Dst != Vector2) {
        DestTmp = Dst;
      } else {
        DestTmp = VTMP1;
      }
      mov(DestTmp.Q(), VectorAddend.Q());
    }
    if (OpSize == IR::OpSize::i128Bit) {
      fmla(SubRegSize, DestTmp.Q(), Vector1.Q(), Vector2.Q());
    } else {
      fmla(SubRegSize, DestTmp.D(), Vector1.D(), Vector2.D());
    }

    if (Dst != DestTmp) {
      mov(Dst.Q(), DestTmp.Q());
    }
  }
}

DEF_OP(VFMLS) {
  ///< Dest = (Vector1 * Vector2) - Addend
  // Matches:
  // - SVE    - FNMLS
  // - ASIMD  - FMLA (With negated addend)
  // - Scalar - FNMSUB
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFMLS>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto VectorAddend = GetVReg(Op->Addend);

  if ((HostSupportsSVE256 && Is256Bit) || (HostSupportsSVE128 && Is128Bit)) {
    const auto Mask = Is256Bit ? PRED_TMP_32B.Merging() : PRED_TMP_16B.Merging();
    if (Dst == VectorAddend) {
      fnmls(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    } else if (Dst == Vector1) {
      fnmsb(SubRegSize, Dst.Z(), Mask, Vector2.Z(), VectorAddend.Z());
    } else if (Dst == Vector2) {
      fnmsb(SubRegSize, Dst.Z(), Mask, Vector1.Z(), VectorAddend.Z());
    } else {
      movprfx(Dst.Z(), VectorAddend.Z());
      fnmls(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    }
  } else {
    if (IROp->ElementSize == OpSize) {
      if (IROp->ElementSize == IR::OpSize::i16Bit) {
        fnmsub(Dst.H(), Vector1.H(), Vector2.H(), VectorAddend.H());
      } else if (IROp->ElementSize == IR::OpSize::i32Bit) {
        fnmsub(Dst.S(), Vector1.S(), Vector2.S(), VectorAddend.S());
      } else if (IROp->ElementSize == IR::OpSize::i64Bit) {
        fnmsub(Dst.D(), Vector1.D(), Vector2.D(), VectorAddend.D());
      }
      return;
    }

    // Addend needs to get negated to match correct behaviour here.
    ARMEmitter::VRegister DestTmp = Dst;
    if (Dst == Vector1 || Dst == Vector2) {
      DestTmp = VTMP1;
    }

    if (Is128Bit) {
      fneg(SubRegSize, DestTmp.Q(), VectorAddend.Q());
      fmla(SubRegSize, DestTmp.Q(), Vector1.Q(), Vector2.Q());
    } else {
      fneg(SubRegSize, DestTmp.D(), VectorAddend.D());
      fmla(SubRegSize, DestTmp.D(), Vector1.D(), Vector2.D());
    }

    if (DestTmp != Dst) {
      if (Is128Bit) {
        mov(Dst.Q(), DestTmp.Q());
      } else {
        mov(Dst.D(), DestTmp.D());
      }
    }
  }
}

DEF_OP(VFNMLA) {
  ///< Dest = (-Vector1 * Vector2) + Addend
  // Matches:
  // - SVE    - FMLS
  // - ASIMD  - FMLS
  // - Scalar - FMSUB
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFNMLA>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto VectorAddend = GetVReg(Op->Addend);

  if (HostSupportsSVE256 && Is256Bit) {
    const auto Mask = PRED_TMP_32B.Merging();
    if (Dst == VectorAddend) {
      fmls(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    } else if (Dst == Vector1) {
      fmsb(SubRegSize, Dst.Z(), Mask, Vector2.Z(), VectorAddend.Z());
    } else if (Dst == Vector2) {
      fmsb(SubRegSize, Dst.Z(), Mask, Vector1.Z(), VectorAddend.Z());
    } else {
      movprfx(Dst.Z(), VectorAddend.Z());
      fmls(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    }
  } else if (HostSupportsSVE128 && !HostSupportsSVE256 && OpSize == IR::OpSize::i128Bit && Dst != VectorAddend &&
             (Dst == Vector1 || Dst == Vector2)) {
    const auto Mask = PRED_TMP_16B.Merging();
    fmsb(SubRegSize, Dst.Z(), Mask, (Dst == Vector1 ? Vector2 : Vector1).Z(), VectorAddend.Z());
  } else {
    if (IROp->ElementSize == OpSize) {
      if (IROp->ElementSize == IR::OpSize::i16Bit) {
        fmsub(Dst.H(), Vector1.H(), Vector2.H(), VectorAddend.H());
      } else if (IROp->ElementSize == IR::OpSize::i32Bit) {
        fmsub(Dst.S(), Vector1.S(), Vector2.S(), VectorAddend.S());
      } else if (IROp->ElementSize == IR::OpSize::i64Bit) {
        fmsub(Dst.D(), Vector1.D(), Vector2.D(), VectorAddend.D());
      }
      return;
    }

    ARMEmitter::VRegister DestTmp = Dst;
    if (Dst != VectorAddend) {
      if (Dst != Vector1 && Dst != Vector2) {
        DestTmp = Dst;
      } else {
        DestTmp = VTMP1;
      }
      mov(DestTmp.Q(), VectorAddend.Q());
    }
    if (OpSize == IR::OpSize::i128Bit) {
      fmls(SubRegSize, DestTmp.Q(), Vector1.Q(), Vector2.Q());
    } else {
      fmls(SubRegSize, DestTmp.D(), Vector1.D(), Vector2.D());
    }

    if (Dst != DestTmp) {
      mov(Dst.Q(), DestTmp.Q());
    }
  }
}

DEF_OP(VFNMLS) {
  ///< Dest = (-Vector1 * Vector2) - Addend
  // Matches:
  // - SVE    - FNMLA
  // - ASIMD  - FMLS (With Negated addend)
  // - Scalar - FNMADD

  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_VFNMLS>();
  const auto OpSize = IROp->Size;

  const auto SubRegSize = ConvertSubRegSize248(IROp);
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;

  const auto Dst = GetVReg(Node);
  const auto Vector1 = GetVReg(Op->Vector1);
  const auto Vector2 = GetVReg(Op->Vector2);
  const auto VectorAddend = GetVReg(Op->Addend);

  if ((HostSupportsSVE256 && Is256Bit) || (HostSupportsSVE128 && Is128Bit)) {
    const auto Mask = Is256Bit ? PRED_TMP_32B.Merging() : PRED_TMP_16B.Merging();
    if (Dst == VectorAddend) {
      fnmla(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    } else if (Dst == Vector1) {
      fnmad(SubRegSize, Dst.Z(), Mask, Vector2.Z(), VectorAddend.Z());
    } else if (Dst == Vector2) {
      fnmad(SubRegSize, Dst.Z(), Mask, Vector1.Z(), VectorAddend.Z());
    } else {
      movprfx(Dst.Z(), VectorAddend.Z());
      fnmla(SubRegSize, Dst.Z(), Mask, Vector1.Z(), Vector2.Z());
    }
  } else {
    if (IROp->ElementSize == OpSize) {
      if (IROp->ElementSize == IR::OpSize::i16Bit) {
        fnmadd(Dst.H(), Vector1.H(), Vector2.H(), VectorAddend.H());
      } else if (IROp->ElementSize == IR::OpSize::i32Bit) {
        fnmadd(Dst.S(), Vector1.S(), Vector2.S(), VectorAddend.S());
      } else if (IROp->ElementSize == IR::OpSize::i64Bit) {
        fnmadd(Dst.D(), Vector1.D(), Vector2.D(), VectorAddend.D());
      }
      return;
    }

    // Addend needs to get negated to match correct behaviour here.
    ARMEmitter::VRegister DestTmp = Dst;
    if (Dst == Vector1 || Dst == Vector2) {
      DestTmp = VTMP1;
    }

    if (Is128Bit) {
      fneg(SubRegSize, DestTmp.Q(), VectorAddend.Q());
      fmls(SubRegSize, DestTmp.Q(), Vector1.Q(), Vector2.Q());
    } else {
      fneg(SubRegSize, DestTmp.D(), VectorAddend.D());
      fmls(SubRegSize, DestTmp.D(), Vector1.D(), Vector2.D());
    }

    if (DestTmp != Dst) {
      if (Is128Bit) {
        mov(Dst.Q(), DestTmp.Q());
      } else {
        mov(Dst.D(), DestTmp.D());
      }
    }
  }
}

DEF_OP(VBlendImm) {
  LOGMAN_THROW_A_FMT(HostSupportsSVE128 || HostSupportsSVE256, "Host must support SVE to use {}", __func__);

  auto Op = IROp->C<IR::IROp_VBlendImm>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto ElementSize = IROp->ElementSize;
  const auto Selector = Op->Selector;

  const auto GoverningPredicate = Is256Bit ? PRED_TMP_32B : PRED_TMP_16B;

  const auto Dst = GetVReg(Node);
  const auto LHS = GetVReg(Op->LHS);
  const auto RHS = GetVReg(Op->RHS);
  const auto DstIsNonAliasing = Dst != LHS && Dst != RHS;

  // Silly case where two blending sources are the same.
  if (LHS == RHS) {
    if (DstIsNonAliasing) {
      mov(SubRegSize, Dst.Z(), GoverningPredicate.Merging(), LHS.Z());
    }
    return;
  }

  // We'll need to expand our selector to match its predicate equivalent.
  // The lowest bit of each predicate element being set to 1 signifies
  // that it's enabled.
  const auto MakePredicateMask = [ElementSize, Is256Bit, OpSize](uint16_t Imm) {
    if (ElementSize == IR::OpSize::i8Bit) {
      // Since we use a u16 selector, we have enough bits for every byte in a
      // 128-bit lane, so we don't need to do anything here except replicate the
      // bits in the event of 256-bit.
      return Is256Bit ? uint32_t(Imm) << 16 | Imm : Imm;
    }

    uint32_t Mask = 0;
    const auto DataSize = IR::OpSizeToSize(ElementSize);
    const auto NumElements = IR::NumElements(OpSize, ElementSize);
    for (uint32_t i = 0; i < NumElements; i++) {
      if (((Imm >> i) & 1) != 0) {
        Mask |= 1U << (DataSize * i);
      }
    }
    return Mask;
  };

  // Our predicate that we'll be firing our constructed bitmask into.
  constexpr auto Predicate = ARMEmitter::PReg::p0.Merging();

  // TODO: We can completely eliminate this via PMOV in SVE2.1
  ARMEmitter::ForwardLabel AfterLabel;
  ARMEmitter::BackwardLabel ConstantLabel;
  (void)b(&AfterLabel);
  (void)Bind(&ConstantLabel);
  const auto PredicateMask = MakePredicateMask(Selector);
  if (Dst == RHS) {
    dc32(~PredicateMask);
  } else {
    dc32(PredicateMask);
  }
  (void)Bind(&AfterLabel);
  (void)adr(TMP1, &ConstantLabel);
  ldr(Predicate, TMP1);

  if (Dst == LHS) {
    mov(SubRegSize, LHS.Z(), Predicate, RHS.Z());
  } else if (Dst == RHS) {
    mov(SubRegSize, RHS.Z(), Predicate, LHS.Z());
  } else if (Is256Bit || !HostSupportsSVE256) {
    sel(SubRegSize, Dst.Z(), Predicate, RHS.Z(), LHS.Z());
  } else {
    mov(SubRegSize, Dst.Z(), GoverningPredicate.Merging(), LHS.Z());
    mov(SubRegSize, Dst.Z(), Predicate, RHS.Z());
  }
}

DEF_OP(VXar) {
  LOGMAN_THROW_A_FMT(HostSupportsSVE128 || HostSupportsSVE256, "Host must support SVE to use {}", __func__);

  auto Op = IROp->C<IR::IROp_VXar>();
  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto ElementSizeBits = IR::OpSizeAsBits(IROp->ElementSize);

  const auto Dst = GetVReg(Node);
  const auto LHS = GetVReg(Op->LHS);
  const auto RHS = GetVReg(Op->RHS);
  const auto Rotate = Op->Rotate;
  LOGMAN_THROW_A_FMT(Rotate >= 1 && Rotate <= ElementSizeBits, "Rotate immediate must be within [1, {}]", ElementSizeBits);

  if (Dst == LHS) {
    xar(SubRegSize, Dst.Z(), RHS.Z(), Rotate);
  } else if (Dst == RHS) {
    xar(SubRegSize, Dst.Z(), LHS.Z(), Rotate);
  } else {
    movprfx(Dst.Z(), LHS.Z());
    xar(SubRegSize, Dst.Z(), RHS.Z(), Rotate);
  }
}

DEF_OP(VFCopySign) {
  auto Op = IROp->C<IR::IROp_VFCopySign>();
  const auto OpSize = IROp->Size;
  const auto SubRegSize = ConvertSubRegSize248(IROp);

  const auto Dst = GetVReg(Node);
  const auto Magnitude = GetVReg(Op->Vector1);
  const auto Sign = GetVReg(Op->Vector2);

  if (Magnitude == Sign) {
    if (OpSize == IR::OpSize::i64Bit) {
      mov(Dst.D(), Magnitude.D());
    } else if (HostSupportsSVE256 || Dst != Magnitude) {
      mov(Dst.Q(), Magnitude.Q());
    }
    return;
  }

  // Similar in semantics to C's copysignf.
  switch (OpSize) {
  case IR::OpSize::i64Bit:
    if (Dst == Magnitude) {
      movi(SubRegSize, VTMP1.D(), 0x80, 24);
      bit(Dst.D(), Sign.D(), VTMP1.D());
    } else if (Dst == Sign) {
      movi(SubRegSize, VTMP1.D(), 0x80, 24);
      bif(Dst.D(), Magnitude.D(), VTMP1.D());
    } else {
      movi(SubRegSize, Dst.D(), 0x80, 24);
      bsl(Dst.D(), Sign.D(), Magnitude.D());
    }
    break;
  case IR::OpSize::i128Bit:
    if (Dst == Magnitude) {
      movi(SubRegSize, VTMP1.Q(), 0x80, 24);
      bit(Dst.Q(), Sign.Q(), VTMP1.Q());
    } else if (Dst == Sign) {
      movi(SubRegSize, VTMP1.Q(), 0x80, 24);
      bif(Dst.Q(), Magnitude.Q(), VTMP1.Q());
    } else {
      movi(SubRegSize, Dst.Q(), 0x80, 24);
      bsl(Dst.Q(), Sign.Q(), Magnitude.Q());
    }
    break;
  default: LOGMAN_MSG_A_FMT("Unsupported element size for operation {}", __func__); FEX_UNREACHABLE;
  }
}

DEF_OP(F64FPREM) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64FPREM>();
  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src1.D());
  fmov(VTMP2.D(), Src2.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64FPREMHandler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  // The handler's out-of-range fallback calls ABIHandler (SpillStaticRegs/FillStaticRegs), clearing AFPActive.
  InvalidateBlockAFPEnsured();
}

DEF_OP(F64FPREM1) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64FPREM1>();
  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src1.D());
  fmov(VTMP2.D(), Src2.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64FPREM1Handler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

DEF_OP(F64SIN) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64SIN>();
  const auto Src = GetVReg(Op->Src);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64SinHandler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

DEF_OP(F64COS) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64COS>();
  const auto Src = GetVReg(Op->Src);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64CosHandler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

DEF_OP(F64TAN) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64TAN>();
  const auto Src = GetVReg(Op->Src);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64TanHandler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

// Src1=y(ST1), Src2=x(ST0). Marshal into VTMP1/VTMP2 and dispatch the shared handler.
DEF_OP(F64ATAN) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64ATAN>();
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src1.D());
  fmov(VTMP2.D(), Src2.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64AtanHandler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

// Src=x(ST0), Src2=y(ST1). Marshal into VTMP1/VTMP2 and dispatch the shared handler.
DEF_OP(F64FYL2X) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64FYL2X>();
  const auto Src = GetVReg(Op->Src);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src.D());
  fmov(VTMP2.D(), Src2.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64FYL2XHandler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

// Src=x(ST0), Src2=y(ST1). Marshal into VTMP1/VTMP2 and dispatch the shared handler.
DEF_OP(F64FYL2XP1) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64FYL2XP1>();
  const auto Src = GetVReg(Op->Src);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src.D());
  fmov(VTMP2.D(), Src2.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64FYL2XP1Handler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

DEF_OP(F64SCALE) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64SCALE>();
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src1.D());
  fmov(VTMP2.D(), Src2.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64ScaleHandler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

DEF_OP(F64F2XM1) {
  EnsureAFPActive();
  const auto Op = IROp->C<IR::IROp_F64F2XM1>();
  const auto Src = GetVReg(Op->Src);
  const auto Dst = GetVReg(Node);
  const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);

  fmov(VTMP1.D(), Src.D());
  ldr(TMP1, STATE_PTR(CpuStateFrame, Pointers.F64F2XM1Handler));
  if (NeedSaveLR) {
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  }
  blr(TMP1);
  if (NeedSaveLR) {
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  }
  fmov(Dst.D(), VTMP1.D());
  InvalidateBlockAFPEnsured();
}

DEF_OP(VStringEqualAny) {
  const auto Op = IROp->C<IR::IROp_VStringEqualAny>();
  const auto Acc = GetVReg(Op->OutMatches);
  const auto Tmp = GetVReg(Op->OutTemp);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Inv1 = GetReg(Op->Inv1);

  constexpr auto Byte = ARMEmitter::SubRegSize::i8Bit;

  ARMEmitter::ForwardLabel Done;

  // Src1 is sanitized so invalid lanes duplicate Src1[0], making extra lanes within a chunk
  // idempotent under OR. Inv1 has 4 identical bits per byte lane, so bit 4*k is 1 iff len <= k.
  movi(ARMEmitter::SubRegSize::i64Bit, Acc.Q(), 0);
  (void)tbnz(Inv1, 0, &Done);

  // Lanes 0..1
  dup(Byte, VTMP1.Q(), Src1.Q(), 0);
  dup(Byte, VTMP2.Q(), Src1.Q(), 1);
  cmeq(Byte, VTMP1.Q(), Src2.Q(), VTMP1.Q());
  cmeq(Byte, VTMP2.Q(), Src2.Q(), VTMP2.Q());
  orr(Acc.Q(), VTMP1.Q(), VTMP2.Q());
  (void)tbnz(Inv1, 8, &Done);

  // Lanes 2..3
  dup(Byte, VTMP1.Q(), Src1.Q(), 2);
  dup(Byte, VTMP2.Q(), Src1.Q(), 3);
  cmeq(Byte, VTMP1.Q(), Src2.Q(), VTMP1.Q());
  cmeq(Byte, VTMP2.Q(), Src2.Q(), VTMP2.Q());
  orr(Tmp.Q(), VTMP1.Q(), VTMP2.Q());
  orr(Acc.Q(), Acc.Q(), Tmp.Q());
  (void)tbnz(Inv1, 16, &Done);

  auto EmitQuad = [&](uint32_t Base) {
    dup(Byte, VTMP1.Q(), Src1.Q(), Base + 0);
    dup(Byte, VTMP2.Q(), Src1.Q(), Base + 1);
    cmeq(Byte, VTMP1.Q(), Src2.Q(), VTMP1.Q());
    cmeq(Byte, VTMP2.Q(), Src2.Q(), VTMP2.Q());
    orr(Tmp.Q(), VTMP1.Q(), VTMP2.Q());

    dup(Byte, VTMP1.Q(), Src1.Q(), Base + 2);
    dup(Byte, VTMP2.Q(), Src1.Q(), Base + 3);
    cmeq(Byte, VTMP1.Q(), Src2.Q(), VTMP1.Q());
    cmeq(Byte, VTMP2.Q(), Src2.Q(), VTMP2.Q());
    orr(VTMP1.Q(), VTMP1.Q(), VTMP2.Q());

    orr(Tmp.Q(), Tmp.Q(), VTMP1.Q());
    orr(Acc.Q(), Acc.Q(), Tmp.Q());
  };

  // Lanes 4..7
  EmitQuad(4);
  (void)tbnz(Inv1, 32, &Done);

  // Lanes 8..11
  EmitQuad(8);
  (void)tbnz(Inv1, 48, &Done);

  // Lanes 12..15
  EmitQuad(12);

  (void)Bind(&Done);
}

DEF_OP(VStringRanges) {
  const auto Op = IROp->C<IR::IROp_VStringRanges>();
  const auto ElementSize = Op->Header.ElementSize;
  const bool IsWords = ElementSize == IR::OpSize::i16Bit;
  const auto SubRegSize = IsWords ? ARMEmitter::SubRegSize::i16Bit : ARMEmitter::SubRegSize::i8Bit;
  const uint32_t ShiftStep = IsWords ? 8 : 4;
  const uint32_t NumRanges = IsWords ? 4 : 8;

  const auto Acc = GetVReg(Op->OutMatches);
  const auto Tmp = GetVReg(Op->OutTemp);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Inv1 = GetReg(Op->Inv1);

  ARMEmitter::ForwardLabel Done;

  // Range k = [Src1[2k], Src1[2k+1]] is valid iff lane (2k+1) is valid, i.e.,
  // bit ShiftStep * (2k+1) of Inv1 is 0.
  movi(ARMEmitter::SubRegSize::i64Bit, Acc.Q(), 0);
  for (uint32_t k = 0; k < NumRanges; ++k) {
    (void)tbnz(Inv1, ShiftStep * (2 * k + 1), &Done);
    dup(SubRegSize, VTMP1.Q(), Src1.Q(), 2 * k);
    dup(SubRegSize, VTMP2.Q(), Src1.Q(), 2 * k + 1);
    if (Op->IsSigned) {
      cmge(SubRegSize, VTMP1.Q(), Src2.Q(), VTMP1.Q());
      cmge(SubRegSize, VTMP2.Q(), VTMP2.Q(), Src2.Q());
    } else {
      cmhs(SubRegSize, VTMP1.Q(), Src2.Q(), VTMP1.Q());
      cmhs(SubRegSize, VTMP2.Q(), VTMP2.Q(), Src2.Q());
    }
    if (k == 0) {
      and_(Acc.Q(), VTMP1.Q(), VTMP2.Q());
    } else {
      and_(Tmp.Q(), VTMP1.Q(), VTMP2.Q());
      orr(Acc.Q(), Acc.Q(), Tmp.Q());
    }
  }

  (void)Bind(&Done);
}

DEF_OP(VStringEqualOrdered) {
  const auto Op = IROp->C<IR::IROp_VStringEqualOrdered>();
  const auto ElementSize = Op->Header.ElementSize;
  const bool IsWords = ElementSize == IR::OpSize::i16Bit;
  const auto SubRegSize = IsWords ? ARMEmitter::SubRegSize::i16Bit : ARMEmitter::SubRegSize::i8Bit;
  const uint32_t ElemBytes = IsWords ? 2 : 1;
  const uint32_t ShiftStep = IsWords ? 8 : 4;

  const auto Dst = GetReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Inv1 = GetReg(Op->Inv1);
  const auto Inv2 = GetReg(Op->Inv2);

  // Dst may alias Inv1 or Inv2. Read Inv1 before writing Acc, and keep Acc
  // in TMP4 when Dst == Inv2 so Inv2 remains intact across the loop.
  const auto Acc = (Dst == Inv2) ? TMP4 : Dst;

  ARMEmitter::ForwardLabel Done;
  ARMEmitter::BackwardLabel Loop;

  mvn(ARMEmitter::Size::i64Bit, TMP2, Inv1);
  mvn(ARMEmitter::Size::i64Bit, Acc, ARMEmitter::Reg::zr);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &Done);

  mov(VTMP2.Q(), Src1.Q());
  mov(ARMEmitter::Size::i64Bit, TMP1, 0);

  (void)Bind(&Loop);
  dup(SubRegSize, VTMP1.Q(), VTMP2.Q(), 0);
  ext(VTMP2.Q(), VTMP2.Q(), VTMP2.Q(), ElemBytes);
  cmeq(SubRegSize, VTMP1.Q(), Src2.Q(), VTMP1.Q());
  if (IsWords) {
    xtn(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
  } else {
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D(), 4);
  }
  fmov(ARMEmitter::Size::i64Bit, TMP3, VTMP1.D());
  orn(ARMEmitter::Size::i64Bit, TMP3, Inv2, TMP3);
  lsrv(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP1);
  add(ARMEmitter::Size::i64Bit, TMP1, TMP1, ShiftStep);
  bic(ARMEmitter::Size::i64Bit, Acc, Acc, TMP3);
  lsr(ARMEmitter::Size::i64Bit, TMP2, TMP2, ShiftStep);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &Loop);

  (void)Bind(&Done);
  if (Acc != Dst) {
    mov(ARMEmitter::Size::i64Bit, Dst, Acc);
  }
}

DEF_OP(VAndImm) {
  const auto Op = IROp->C<IR::IROp_VAndImm>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(Is256Bit ? HostSupportsSVE256 : (HostSupportsSVE128 && !HostSupportsSVE256), "Need SVE support matching OpSize in {}", __func__);

  const auto SubRegSize = ConvertSubRegSize8(IROp);
  const auto Dst = GetVReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  if (Dst != Vector) {
    movprfx(Dst.Z(), Vector.Z());
  }
  and_imm(SubRegSize, Dst.Z(), Dst.Z(), Op->Immediate);
}

} // namespace FEXCore::CPU
