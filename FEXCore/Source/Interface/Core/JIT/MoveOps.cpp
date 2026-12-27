// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Core/JIT/JITClass.h"

namespace FEXCore::CPU {
DEF_OP(Copy) {
  auto Op = IROp->C<IR::IROp_Copy>();
  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Source);
  if (Dst != Src) {
    mov(ARMEmitter::Size::i64Bit, Dst, Src);
  }
}

DEF_OP(RMWHandle) {
  const auto Dst = GetReg(Node);
  const auto Src = GetReg(IROp->Args[0]);
  if (Dst != Src) {
    mov(ARMEmitter::Size::i64Bit, Dst, Src);
  }
}

} // namespace FEXCore::CPU
