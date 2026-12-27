// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Core/JIT/JITClass.h"

namespace FEXCore::CPU {

DEF_OP(VAESImc) {
  auto Op = IROp->C<IR::IROp_VAESImc>();
  aesimc(GetVReg(Node), GetVReg(Op->Vector));
}

DEF_OP(VAESEnc) {
  const auto Op = IROp->C<IR::IROp_VAESEnc>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto State = GetVReg(Op->State);
  const auto PreXor = GetVReg(Op->ZeroReg);

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");

  if (Op->Key.IsInvalid()) {
    if (Dst == State) {
      aese(Dst.Q(), PreXor.Q());
      aesmc(Dst.Q(), Dst.Q());
    } else if (Dst == PreXor) {
      aese(Dst.Q(), State.Q());
      aesmc(Dst.Q(), Dst.Q());
    } else {
      mov(Dst.Q(), State.Q());
      aese(Dst.Q(), PreXor.Q());
      aesmc(Dst.Q(), Dst.Q());
    }
    return;
  }

  const auto Key = GetVReg(Op->Key);
  if (Dst == State && Dst != Key) {
    // Optimal case in which Dst already contains the starting state.
    aese(Dst.Q(), PreXor.Q());
    aesmc(Dst.Q(), Dst.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else if (Dst == PreXor && Dst != Key) {
    // AESE is commutative in (State, PreXor).
    aese(Dst.Q(), State.Q());
    aesmc(Dst.Q(), Dst.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else {
    mov(VTMP1.Q(), State.Q());
    aese(VTMP1, PreXor.Q());
    aesmc(VTMP1, VTMP1);
    eor(Dst.Q(), VTMP1.Q(), Key.Q());
  }
}

DEF_OP(VAESEncLast) {
  const auto Op = IROp->C<IR::IROp_VAESEncLast>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto State = GetVReg(Op->State);
  const auto PreXor = GetVReg(Op->ZeroReg);

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");

  if (Op->Key.IsInvalid()) {
    if (Dst == State) {
      aese(Dst.Q(), PreXor.Q());
    } else if (Dst == PreXor) {
      aese(Dst.Q(), State.Q());
    } else {
      mov(Dst.Q(), State.Q());
      aese(Dst.Q(), PreXor.Q());
    }
    return;
  }

  const auto Key = GetVReg(Op->Key);
  if (Dst == State && Dst != Key) {
    // Optimal case in which Dst already contains the starting state.
    aese(Dst.Q(), PreXor.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else if (Dst == PreXor && Dst != Key) {
    aese(Dst.Q(), State.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else {
    mov(VTMP1.Q(), State.Q());
    aese(VTMP1, PreXor.Q());
    eor(Dst.Q(), VTMP1.Q(), Key.Q());
  }
}

DEF_OP(VAESDec) {
  const auto Op = IROp->C<IR::IROp_VAESDec>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto State = GetVReg(Op->State);
  const auto PreXor = GetVReg(Op->ZeroReg);

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");

  if (Op->Key.IsInvalid()) {
    if (Dst == State) {
      aesd(Dst.Q(), PreXor.Q());
      aesimc(Dst.Q(), Dst.Q());
    } else if (Dst == PreXor) {
      aesd(Dst.Q(), State.Q());
      aesimc(Dst.Q(), Dst.Q());
    } else {
      mov(Dst.Q(), State.Q());
      aesd(Dst.Q(), PreXor.Q());
      aesimc(Dst.Q(), Dst.Q());
    }
    return;
  }

  const auto Key = GetVReg(Op->Key);
  if (Dst == State && Dst != Key) {
    // Optimal case in which Dst already contains the starting state.
    aesd(Dst.Q(), PreXor.Q());
    aesimc(Dst.Q(), Dst.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else if (Dst == PreXor && Dst != Key) {
    aesd(Dst.Q(), State.Q());
    aesimc(Dst.Q(), Dst.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else {
    mov(VTMP1.Q(), State.Q());
    aesd(VTMP1, PreXor.Q());
    aesimc(VTMP1, VTMP1);
    eor(Dst.Q(), VTMP1.Q(), Key.Q());
  }
}

DEF_OP(VAESDecLast) {
  const auto Op = IROp->C<IR::IROp_VAESDecLast>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetVReg(Node);
  const auto State = GetVReg(Op->State);
  const auto PreXor = GetVReg(Op->ZeroReg);

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Currently only supports 128-bit operations.");

  if (Op->Key.IsInvalid()) {
    if (Dst == State) {
      aesd(Dst.Q(), PreXor.Q());
    } else if (Dst == PreXor) {
      aesd(Dst.Q(), State.Q());
    } else {
      mov(Dst.Q(), State.Q());
      aesd(Dst.Q(), PreXor.Q());
    }
    return;
  }

  const auto Key = GetVReg(Op->Key);
  if (Dst == State && Dst != Key) {
    // Optimal case in which Dst already contains the starting state.
    aesd(Dst.Q(), PreXor.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else if (Dst == PreXor && Dst != Key) {
    aesd(Dst.Q(), State.Q());
    eor(Dst.Q(), Dst.Q(), Key.Q());
  } else {
    mov(VTMP1.Q(), State.Q());
    aesd(VTMP1, PreXor.Q());
    eor(Dst.Q(), VTMP1.Q(), Key.Q());
  }
}

DEF_OP(VAESKeyGenAssist) {
  auto Op = IROp->C<IR::IROp_VAESKeyGenAssist>();
  const auto Dst = GetVReg(Node);
  const auto Src = GetVReg(Op->Src);
  const auto Swizzle = GetVReg(Op->KeyGenTBLSwizzle);
  const auto ZeroReg = GetVReg(Op->ZeroReg);

  if (Dst == Swizzle) {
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

DEF_OP(VSha1C) {
  auto Op = IROp->C<IR::IROp_VSha1C>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Src3 = GetVReg(Op->Src3);

  if (Dst == Src1) {
    sha1c(Dst, Src2.S(), Src3);
  } else if (Dst != Src2 && Dst != Src3) {
    mov(Dst.Q(), Src1.Q());
    sha1c(Dst, Src2.S(), Src3);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha1c(VTMP1, Src2.S(), Src3);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha1M) {
  auto Op = IROp->C<IR::IROp_VSha1M>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Src3 = GetVReg(Op->Src3);

  if (Dst == Src1) {
    sha1m(Dst, Src2.S(), Src3);
  } else if (Dst != Src2 && Dst != Src3) {
    mov(Dst.Q(), Src1.Q());
    sha1m(Dst, Src2.S(), Src3);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha1m(VTMP1, Src2.S(), Src3);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha1P) {
  auto Op = IROp->C<IR::IROp_VSha1P>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Src3 = GetVReg(Op->Src3);

  if (Dst == Src1) {
    sha1p(Dst, Src2.S(), Src3);
  } else if (Dst != Src2 && Dst != Src3) {
    mov(Dst.Q(), Src1.Q());
    sha1p(Dst, Src2.S(), Src3);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha1p(VTMP1, Src2.S(), Src3);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha1SU0) {
  auto Op = IROp->C<IR::IROp_VSha1SU0>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Src3 = GetVReg(Op->Src3);

  if (Dst == Src1) {
    sha1su0(Dst, Src2, Src3);
  } else if (Dst != Src2 && Dst != Src3) {
    mov(Dst.Q(), Src1.Q());
    sha1su0(Dst, Src2, Src3);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha1su0(VTMP1, Src2, Src3);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha1SU1) {
  auto Op = IROp->C<IR::IROp_VSha1SU1>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);

  if (Dst == Src1) {
    sha1su1(Dst, Src2);
  } else if (Dst != Src2) {
    mov(Dst.Q(), Src1.Q());
    sha1su1(Dst, Src2);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha1su1(VTMP1, Src2);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha256H) {
  auto Op = IROp->C<IR::IROp_VSha256H>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Src3 = GetVReg(Op->Src3);

  if (Dst == Src1) {
    sha256h(Dst, Src2, Src3);
  } else if (Dst != Src2 && Dst != Src3) {
    mov(Dst.Q(), Src1.Q());
    sha256h(Dst, Src2, Src3);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha256h(VTMP1, Src2, Src3);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha256H2) {
  auto Op = IROp->C<IR::IROp_VSha256H2>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);
  const auto Src3 = GetVReg(Op->Src3);

  if (Dst == Src1) {
    sha256h2(Dst, Src2, Src3);
  } else if (Dst != Src2 && Dst != Src3) {
    mov(Dst.Q(), Src1.Q());
    sha256h2(Dst, Src2, Src3);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha256h2(VTMP1, Src2, Src3);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha256U0) {
  auto Op = IROp->C<IR::IROp_VSha256U0>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);

  if (Dst == Src1) {
    sha256su0(Dst, Src2);
  } else if (Dst != Src2) {
    mov(Dst.Q(), Src1.Q());
    sha256su0(Dst, Src2);
  } else {
    mov(VTMP1.Q(), Src1.Q());
    sha256su0(VTMP1, Src2);
    mov(Dst.Q(), VTMP1.Q());
  }
}

DEF_OP(VSha256U1) {
  auto Op = IROp->C<IR::IROp_VSha256U1>();

  const auto Dst = GetVReg(Node);
  const auto Src1 = GetVReg(Op->Src1);
  const auto Src2 = GetVReg(Op->Src2);

  if (!Op->SrcPrev.IsInvalid()) {
    const auto SrcPrev = GetVReg(Op->SrcPrev);
    if (Dst == Src1) {
      sha256su1(Dst, SrcPrev, Src2);
    } else if (Dst != SrcPrev && Dst != Src2) {
      mov(Dst.Q(), Src1.Q());
      sha256su1(Dst, SrcPrev, Src2);
    } else {
      mov(VTMP1.Q(), Src1.Q());
      sha256su1(VTMP1, SrcPrev, Src2);
      mov(Dst.Q(), VTMP1.Q());
    }
    return;
  }

  // SHA256SU1(Vd=Src1, Vn=0, Vm={0, 0, Src2[2], Src2[3]}) computes
  // exact x86 SHA256MSG2(Src1, Src2) without pre-rotating Src1.
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  zip2(ARMEmitter::SubRegSize::i64Bit, VTMP2.Q(), VTMP1.Q(), Src2.Q());
  if (Dst != Src1) {
    mov(Dst.Q(), Src1.Q());
  }
  sha256su1(Dst, VTMP1, VTMP2);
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
