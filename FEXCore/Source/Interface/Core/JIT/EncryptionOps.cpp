// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Core/JIT/JITClass.h"

#include <optional>

namespace FEXCore::CPU {

DEF_OP(VAESImc) {
  auto Op = IROp->C<IR::IROp_VAESImc>();
  aesimc(GetVReg(Node), GetVReg(Op->Vector));
}

template<bool Decrypt, bool Last>
static void EmitAESRound(Arm64Emitter& Emit, ARMEmitter::VRegister Dst, ARMEmitter::VRegister State, ARMEmitter::VRegister PreXor,
                         std::optional<ARMEmitter::VRegister> Key) {
  // Keep the trailing key intact if it aliases the destination.
  const auto Tmp = Key && Dst == *Key ? VTMP1 : Dst;
  if (State == PreXor) {
    // Equal inputs cancel in AESE/AESD: SubBytes(0) is uniform (0x63 enc / 0x52 dec),
    // so ShiftRows and MixColumns (and their inverses) leave all bytes unchanged.
    Emit.movi(ARMEmitter::SubRegSize::i8Bit, Tmp.Q(), Decrypt ? 0x52 : 0x63);
    if (Key) {
      Emit.eor(Dst.Q(), Tmp.Q(), Key->Q());
    }
    return;
  }
  // Either XOR input can be the destructive operand of AESE/AESD.
  const auto Other = Tmp == PreXor ? State : PreXor;
  if (Tmp != State && Tmp != PreXor) {
    Emit.mov(Tmp.Q(), State.Q());
  }
  if constexpr (Decrypt) {
    Emit.aesd(Tmp.Q(), Other.Q());
    if constexpr (!Last) {
      Emit.aesimc(Tmp.Q(), Tmp.Q());
    }
  } else {
    Emit.aese(Tmp.Q(), Other.Q());
    if constexpr (!Last) {
      Emit.aesmc(Tmp.Q(), Tmp.Q());
    }
  }
  if (Key) {
    Emit.eor(Dst.Q(), Tmp.Q(), Key->Q());
  }
}

DEF_OP(VAESEnc) {
  const auto Op = IROp->C<IR::IROp_VAESEnc>();
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");
  EmitAESRound<false, false>(*this, GetVReg(Node), GetVReg(Op->State), GetVReg(Op->ZeroReg),
                             Op->Key.IsInvalid() ? std::nullopt : std::optional {GetVReg(Op->Key)});
}

DEF_OP(VAESEncLast) {
  const auto Op = IROp->C<IR::IROp_VAESEncLast>();
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");
  EmitAESRound<false, true>(*this, GetVReg(Node), GetVReg(Op->State), GetVReg(Op->ZeroReg),
                            Op->Key.IsInvalid() ? std::nullopt : std::optional {GetVReg(Op->Key)});
}

DEF_OP(VAESDec) {
  const auto Op = IROp->C<IR::IROp_VAESDec>();
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");
  EmitAESRound<true, false>(*this, GetVReg(Node), GetVReg(Op->State), GetVReg(Op->ZeroReg),
                            Op->Key.IsInvalid() ? std::nullopt : std::optional {GetVReg(Op->Key)});
}

DEF_OP(VAESDecLast) {
  const auto Op = IROp->C<IR::IROp_VAESDecLast>();
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");
  EmitAESRound<true, true>(*this, GetVReg(Node), GetVReg(Op->State), GetVReg(Op->ZeroReg),
                           Op->Key.IsInvalid() ? std::nullopt : std::optional {GetVReg(Op->Key)});
}

DEF_OP(VAESKeyGenAssist) {
  auto Op = IROp->C<IR::IROp_VAESKeyGenAssist>();
  const auto Dst = GetVReg(Node);
  const auto Src = GetVReg(Op->Src);
  const auto Swizzle = GetVReg(Op->KeyGenTBLSwizzle);
  const auto ZeroReg = GetVReg(Op->ZeroReg);

  if (Src == ZeroReg) {
    // Equal inputs cancel in AESE: SubBytes(0) is uniform 0x63, so the TBL swizzle is an identity.
    movi(ARMEmitter::SubRegSize::i8Bit, Dst.Q(), 0x63);
  } else if (Dst == Swizzle) {
    mov(VTMP1.Q(), Src.Q());
    aese(VTMP1, ZeroReg.Q());
    tbl(Dst.Q(), VTMP1.Q(), Swizzle.Q());
  } else if (Dst == ZeroReg) {
    // AESE is commutative in (Src, ZeroReg); avoid copying either input.
    aese(Dst, Src.Q());
    tbl(Dst.Q(), Dst.Q(), Swizzle.Q());
  } else {
    if (Dst != Src) {
      mov(Dst.Q(), Src.Q());
    }
    aese(Dst, ZeroReg.Q());
    tbl(Dst.Q(), Dst.Q(), Swizzle.Q());
  }

  // Now EOR in the RCON
  if (Op->RCON == 0xFF) {
    // Single 64-bit AdvSIMD immediate replicates 0x000000FF00000000 across both lanes with zero GPR->SIMD crossing.
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP2.Q(), 0x000000FF00000000ULL);
    eor(Dst.Q(), Dst.Q(), VTMP2.Q());
  } else if (Op->RCON) {
    // Pure AdvSIMD {0, RCON, 0, RCON} avoids a GPR->SIMD crossing and TMP1 clobber.
    movi(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), Op->RCON);
    shl(ARMEmitter::SubRegSize::i64Bit, VTMP2.Q(), VTMP2.Q(), 32);
    eor(Dst.Q(), Dst.Q(), VTMP2.Q());
  }
}

DEF_OP(CRC32) {
  auto Op = IROp->C<IR::IROp_CRC32>();

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);
  const auto Src2 = GetReg(Op->Src2);

  switch (Op->SrcSize) {
  case IR::OpSize::i8Bit: crc32cb(Dst.W(), Src1.W(), Src2.W()); break;
  case IR::OpSize::i16Bit: crc32ch(Dst.W(), Src1.W(), Src2.W()); break;
  case IR::OpSize::i32Bit: crc32cw(Dst.W(), Src1.W(), Src2.W()); break;
  case IR::OpSize::i64Bit: crc32cx(Dst.X(), Src1.X(), Src2.X()); break;
  default: LOGMAN_MSG_A_FMT("Unknown CRC32 size: {}", Op->SrcSize);
  }
}

DEF_OP(VSha1H) {
  auto Op = IROp->C<IR::IROp_VSha1H>();

  const auto Dst = GetVReg(Node);
  const auto Src = GetVReg(Op->Src);

  sha1h(Dst.S(), Src.S());
}

// Emit a destructive 2-operand vector op `Op(Acc, Src2)` where `Dst` receives `Op(Src1, Src2)`.
// When `Dst == Src2` and `Dst != Src1`, move the aliased input into VTMP1 before writing `Dst`
// so both register moves execute in parallel ahead of the crypto op (zero post-op serial copy).
template<typename EmitFn>
static void
EmitDestructiveCrypto2(Arm64Emitter& Emit, ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2, EmitFn&& Op) {
  if (Dst == Src1) {
    Op(Dst, Src2);
  } else if (Dst != Src2) {
    Emit.mov(Dst.Q(), Src1.Q());
    Op(Dst, Src2);
  } else {
    Emit.mov(VTMP1.Q(), Src2.Q());
    Emit.mov(Dst.Q(), Src1.Q());
    Op(Dst, VTMP1);
  }
}

// Emit a destructive 3-operand vector op `Op(Acc, Src2, Src3)` where `Dst` receives `Op(Src1, Src2, Src3)`.
// When `Dst != Src1` aliases `Src2` and/or `Src3`, save the aliased non-accumulator input into VTMP1
// and copy `Src1` directly into `Dst` ahead of the op so no serial move follows the crypto unit.
template<typename EmitFn>
static void EmitDestructiveCrypto3(Arm64Emitter& Emit, ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2,
                                   ARMEmitter::VRegister Src3, EmitFn&& Op) {
  if (Dst == Src1) {
    Op(Dst, Src2, Src3);
  } else if (Dst != Src2 && Dst != Src3) {
    Emit.mov(Dst.Q(), Src1.Q());
    Op(Dst, Src2, Src3);
  } else {
    Emit.mov(VTMP1.Q(), Dst.Q());
    Emit.mov(Dst.Q(), Src1.Q());
    Op(Dst, Dst == Src2 ? VTMP1 : Src2, Dst == Src3 ? VTMP1 : Src3);
  }
}

DEF_OP(VSha1C) {
  auto Op = IROp->C<IR::IROp_VSha1C>();
  EmitDestructiveCrypto3(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2), GetVReg(Op->Src3),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2, ARMEmitter::VRegister S3) { sha1c(D, S2.S(), S3); });
}

DEF_OP(VSha1M) {
  auto Op = IROp->C<IR::IROp_VSha1M>();
  EmitDestructiveCrypto3(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2), GetVReg(Op->Src3),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2, ARMEmitter::VRegister S3) { sha1m(D, S2.S(), S3); });
}

DEF_OP(VSha1P) {
  auto Op = IROp->C<IR::IROp_VSha1P>();
  EmitDestructiveCrypto3(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2), GetVReg(Op->Src3),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2, ARMEmitter::VRegister S3) { sha1p(D, S2.S(), S3); });
}

DEF_OP(VSha1SU0) {
  auto Op = IROp->C<IR::IROp_VSha1SU0>();
  EmitDestructiveCrypto3(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2), GetVReg(Op->Src3),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2, ARMEmitter::VRegister S3) { sha1su0(D, S2, S3); });
}

DEF_OP(VSha1SU1) {
  auto Op = IROp->C<IR::IROp_VSha1SU1>();
  EmitDestructiveCrypto2(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2) { sha1su1(D, S2); });
}

DEF_OP(VSha256H) {
  auto Op = IROp->C<IR::IROp_VSha256H>();
  EmitDestructiveCrypto3(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2), GetVReg(Op->Src3),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2, ARMEmitter::VRegister S3) { sha256h(D, S2, S3); });
}

DEF_OP(VSha256H2) {
  auto Op = IROp->C<IR::IROp_VSha256H2>();
  EmitDestructiveCrypto3(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2), GetVReg(Op->Src3),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2, ARMEmitter::VRegister S3) { sha256h2(D, S2, S3); });
}

DEF_OP(VSha256U0) {
  auto Op = IROp->C<IR::IROp_VSha256U0>();
  EmitDestructiveCrypto2(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->Src2),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister S2) { sha256su0(D, S2); });
}

DEF_OP(VSha256U1) {
  auto Op = IROp->C<IR::IROp_VSha256U1>();
  EmitDestructiveCrypto3(*this, GetVReg(Node), GetVReg(Op->Src1), GetVReg(Op->SrcPrev), GetVReg(Op->Src2),
                         [this](ARMEmitter::VRegister D, ARMEmitter::VRegister SPrev, ARMEmitter::VRegister S2) { sha256su1(D, SPrev, S2); });
}

DEF_OP(PCLMUL) {
  const auto Op = IROp->C<IR::IROp_PCLMUL>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);

  if (HostSupportsSVE256 && Is256Bit) {
    switch (Op->Selector) {
    case 0b00000000: {
      pmullb(ARMEmitter::SubRegSize::i128Bit, Dst.Z(), Src1.Z(), Src2.Z());
      break;
    }
    case 0b00000001: {
      trn2(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), Src1.Z(), Src1.Z());
      pmullb(ARMEmitter::SubRegSize::i128Bit, Dst.Z(), VTMP1.Z(), Src2.Z());
      break;
    }
    case 0b00010000:
      trn2(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), Src2.Z(), Src2.Z());
      pmullb(ARMEmitter::SubRegSize::i128Bit, Dst.Z(), Src1.Z(), VTMP1.Z());
      break;
    case 0b00010001: {
      pmullt(ARMEmitter::SubRegSize::i128Bit, Dst.Z(), Src1.Z(), Src2.Z());
      break;
    }
    default: {
      LOGMAN_MSG_A_FMT("Unknown PCLMUL selector: {}", Op->Selector);
      break;
    }
    }
  } else {
    switch (Op->Selector) {
    case 0b00000000: {
      pmull(ARMEmitter::SubRegSize::i128Bit, Dst.D(), Src1.D(), Src2.D());
      break;
    }
    case 0b00000001: {
      dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), Src1.Q(), 1);
      pmull(ARMEmitter::SubRegSize::i128Bit, Dst.D(), VTMP1.D(), Src2.D());
      break;
    }
    case 0b00010000: {
      dup(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), Src2.Q(), 1);
      pmull(ARMEmitter::SubRegSize::i128Bit, Dst.D(), VTMP1.D(), Src1.D());
      break;
    }
    case 0b00010001: {
      pmull2(ARMEmitter::SubRegSize::i128Bit, Dst.Q(), Src1.Q(), Src2.Q());
      break;
    }
    default: {
      LOGMAN_MSG_A_FMT("Unknown PCLMUL selector: {}", Op->Selector);
      break;
    }
    }
  }
}

} // namespace FEXCore::CPU
