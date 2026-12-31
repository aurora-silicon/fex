// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "FEXCore/Core/X86Enums.h"
#include "FEXCore/Utils/LogManager.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/CPUID.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/IR/RegisterAllocationData.h"
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/MathUtils.h>

#include <utility>

namespace FEXCore::CPU {

namespace {
  // Returns true iff a non-zero 24-bit positive immediate requires 2+ instructions in LoadConstant
  // (neither a single movz, movz lsl #16, nor a 64-bit contiguous bitmask logical immediate).
  constexpr bool NeedsMultiInsnLoadConstant24(uint64_t Val) {
    if ((Val & ~0xFFFFULL) == 0 || (Val & ~0xFFFF0000ULL) == 0) {
      return false;
    }
    const uint64_t Sum = Val + (Val & (~Val + 1));
    return (Sum & (Sum - 1)) != 0;
  }

  ARMEmitter::ExtendedMemOperand NarrowSpillOperand(Arm64Emitter& Emit, uint32_t Offset, uint32_t MaxOffset, bool SplitSlotPage) {
    if (Offset <= MaxOffset) {
      return {ARMEmitter::XReg::rsp, ARMEmitter::IndexType::OFFSET, static_cast<int32_t>(Offset)};
    }
    if (SplitSlotPage) {
      Emit.add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, Offset & 0xFFF000U);
      return {TMP1, ARMEmitter::IndexType::OFFSET, static_cast<int32_t>(Offset & 0xFFFU)};
    }
    Emit.LoadConstant(ARMEmitter::Size::i64Bit, TMP1, Offset);
    return {ARMEmitter::XReg::rsp, TMP1};
  }

  void EmitAddConst64(Arm64Emitter& Emit, ARMEmitter::Register Dst, ARMEmitter::Register Base, uint64_t Offset, ARMEmitter::Register Scratch) {
    LOGMAN_THROW_A_FMT(Base != ARMEmitter::Reg::rsp && (Dst != Base || Scratch != Base), "Invalid register aliasing in EmitAddConst64");
    if (Offset == 0) {
      if (Dst != Base) {
        Emit.mov(Dst.X(), Base.X());
      }
      return;
    }
    if (ARMEmitter::IsImmAddSub(Offset)) {
      Emit.add(ARMEmitter::Size::i64Bit, Dst, Base, static_cast<uint32_t>(Offset));
      return;
    }
    const uint64_t NegOffset = ~Offset + 1;
    if (ARMEmitter::IsImmAddSub(NegOffset)) {
      Emit.sub(ARMEmitter::Size::i64Bit, Dst, Base, static_cast<uint32_t>(NegOffset));
      return;
    }
    if (Offset <= 0xFFFFFFULL && NeedsMultiInsnLoadConstant24(Offset)) {
      Emit.add(ARMEmitter::Size::i64Bit, Dst, Base, static_cast<uint32_t>(Offset & 0xFFF000U));
      Emit.add(ARMEmitter::Size::i64Bit, Dst, Dst, static_cast<uint32_t>(Offset & 0xFFFU));
      return;
    }
    if (NegOffset <= 0xFFFFFFULL && NegOffset > 0x10000ULL && NeedsMultiInsnLoadConstant24(NegOffset - 1)) {
      Emit.sub(ARMEmitter::Size::i64Bit, Dst, Base, static_cast<uint32_t>(NegOffset & 0xFFF000U));
      Emit.sub(ARMEmitter::Size::i64Bit, Dst, Dst, static_cast<uint32_t>(NegOffset & 0xFFFU));
      return;
    }
    Emit.LoadConstant(ARMEmitter::Size::i64Bit, Scratch, Offset);
    Emit.add(ARMEmitter::Size::i64Bit, Dst.X(), Base.X(), Scratch.X());
  }

  void EmitQWordConstMem(Arm64Emitter& Emit, ARMEmitter::VRegister Reg, ARMEmitter::Register Base, uint64_t Offset,
                         ARMEmitter::Register Tmp, bool IsStore) {
    const auto SignedOffset = static_cast<int64_t>(Offset);
    if ((Offset & 15) == 0 && Offset <= 65520) {
      if (IsStore) {
        Emit.str(Reg.Q(), Base, Offset);
      } else {
        Emit.ldr(Reg.Q(), Base, Offset);
      }
      return;
    }
    if (SignedOffset >= -256 && SignedOffset <= 255) {
      if (IsStore) {
        Emit.stur(Reg.Q(), Base, static_cast<int32_t>(SignedOffset));
      } else {
        Emit.ldur(Reg.Q(), Base, static_cast<int32_t>(SignedOffset));
      }
      return;
    }
    if (Offset > 4095 && Offset <= 0xFFFFFFULL) {
      const uint32_t Hi = static_cast<uint32_t>(Offset & 0xFFF000U);
      const uint32_t Lo = static_cast<uint32_t>(Offset & 0xFFFU);
      if ((Lo & 15) == 0) {
        Emit.add(ARMEmitter::Size::i64Bit, Tmp, Base, Hi);
        if (IsStore) {
          Emit.str(Reg.Q(), Tmp, Lo);
        } else {
          Emit.ldr(Reg.Q(), Tmp, Lo);
        }
        return;
      }
      if (Lo <= 255) {
        Emit.add(ARMEmitter::Size::i64Bit, Tmp, Base, Hi);
        if (IsStore) {
          Emit.stur(Reg.Q(), Tmp, static_cast<int32_t>(Lo));
        } else {
          Emit.ldur(Reg.Q(), Tmp, static_cast<int32_t>(Lo));
        }
        return;
      }
      if (Lo >= 4096 - 256 && Hi <= 0xFFE000U) {
        Emit.add(ARMEmitter::Size::i64Bit, Tmp, Base, Hi + 4096);
        if (IsStore) {
          Emit.stur(Reg.Q(), Tmp, static_cast<int32_t>(Lo) - 4096);
        } else {
          Emit.ldur(Reg.Q(), Tmp, static_cast<int32_t>(Lo) - 4096);
        }
        return;
      }
    } else if (SignedOffset < -256) {
      const uint64_t NegOffset = ~Offset + 1;
      if (NegOffset <= 0xFFFFFFULL) {
        const uint32_t Hi = static_cast<uint32_t>(NegOffset & 0xFFF000U);
        const uint32_t Lo = static_cast<uint32_t>(NegOffset & 0xFFFU);
        if (Hi != 0 && Lo == 0) {
          Emit.sub(ARMEmitter::Size::i64Bit, Tmp, Base, Hi);
          if (IsStore) {
            Emit.str(Reg.Q(), Tmp, 0);
          } else {
            Emit.ldr(Reg.Q(), Tmp, 0);
          }
          return;
        }
        if (Hi != 0 && Lo <= 256) {
          Emit.sub(ARMEmitter::Size::i64Bit, Tmp, Base, Hi);
          if (IsStore) {
            Emit.stur(Reg.Q(), Tmp, -static_cast<int32_t>(Lo));
          } else {
            Emit.ldur(Reg.Q(), Tmp, -static_cast<int32_t>(Lo));
          }
          return;
        }
        if ((Lo & 15) == 0 && Hi <= 0xFFE000U) {
          Emit.sub(ARMEmitter::Size::i64Bit, Tmp, Base, Hi + 4096);
          if (IsStore) {
            Emit.str(Reg.Q(), Tmp, 4096 - Lo);
          } else {
            Emit.ldr(Reg.Q(), Tmp, 4096 - Lo);
          }
          return;
        }
        if (Lo >= 4096 - 255 && Hi <= 0xFFE000U) {
          Emit.sub(ARMEmitter::Size::i64Bit, Tmp, Base, Hi + 4096);
          if (IsStore) {
            Emit.stur(Reg.Q(), Tmp, 4096 - static_cast<int32_t>(Lo));
          } else {
            Emit.ldur(Reg.Q(), Tmp, 4096 - static_cast<int32_t>(Lo));
          }
          return;
        }
      }
    }
    EmitAddConst64(Emit, Tmp, Base, Offset, Tmp);
    if (IsStore) {
      Emit.str(Reg.Q(), Tmp, 0);
    } else {
      Emit.ldr(Reg.Q(), Tmp, 0);
    }
  }

  void EmitSVE256ConstMem(Arm64Emitter& Emit, uint32_t VL, ARMEmitter::VRegister Reg, ARMEmitter::Register Base, int64_t SignedOffset,
                          ARMEmitter::Register Tmp, bool IsStore, bool PreferPredicatedImm4) {
    const int64_t VLSigned = static_cast<int64_t>(VL);
    if (VLSigned > 0 && (SignedOffset % VLSigned) == 0) {
      const int64_t Index = SignedOffset / VLSigned;
      if (PreferPredicatedImm4 && Index >= -8 && Index <= 7) {
        if (IsStore) {
          Emit.st1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B, Base, static_cast<int32_t>(Index));
        } else {
          Emit.ld1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B.Zeroing(), Base, static_cast<int32_t>(Index));
        }
        return;
      }
      if (VL == 32 && Index >= -256 && Index <= 255) {
        // Unpredicated LDR/STR (vector) transfers exact VL bytes (32 bytes here) with signed
        // imm9 * VL offset. Restricted strictly to architectural VL == 32 so wider SVE hosts
        // never access past 32 bytes.
        if (IsStore) {
          Emit.str(Reg.Z(), Base.X(), static_cast<int32_t>(Index));
        } else {
          Emit.ldr(Reg.Z(), Base.X(), static_cast<int32_t>(Index));
        }
        return;
      }
      if (Index >= -8 && Index <= 7) {
        if (IsStore) {
          Emit.st1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B, Base, static_cast<int32_t>(Index));
        } else {
          Emit.ld1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B.Zeroing(), Base, static_cast<int32_t>(Index));
        }
        return;
      }
      const uint64_t AbsOffset = SignedOffset >= 0 ? static_cast<uint64_t>(SignedOffset) : (~static_cast<uint64_t>(SignedOffset) + 1);
      const bool MultiInsn = SignedOffset >= 0 ?
                               (AbsOffset <= 0xFFFFFFULL && NeedsMultiInsnLoadConstant24(AbsOffset)) :
                               (AbsOffset <= 0xFFFFFFULL && AbsOffset > 0x10000ULL && NeedsMultiInsnLoadConstant24(AbsOffset - 1));
      if (MultiInsn) {
        const uint32_t PageHi = static_cast<uint32_t>(AbsOffset & 0xFFF000U);
        const int64_t Rem = SignedOffset >= 0 ? static_cast<int64_t>(AbsOffset & 0xFFFU) : -static_cast<int64_t>(AbsOffset & 0xFFFU);
        if ((Rem % VLSigned) == 0) {
          const int64_t RemIndex = Rem / VLSigned;
          if (VL == 32 && RemIndex >= -256 && RemIndex <= 255) {
            if (SignedOffset >= 0) {
              Emit.add(ARMEmitter::Size::i64Bit, Tmp, Base, PageHi);
            } else {
              Emit.sub(ARMEmitter::Size::i64Bit, Tmp, Base, PageHi);
            }
            if (IsStore) {
              Emit.str(Reg.Z(), Tmp.X(), static_cast<int32_t>(RemIndex));
            } else {
              Emit.ldr(Reg.Z(), Tmp.X(), static_cast<int32_t>(RemIndex));
            }
            return;
          }
          if (RemIndex >= -8 && RemIndex <= 7) {
            if (SignedOffset >= 0) {
              Emit.add(ARMEmitter::Size::i64Bit, Tmp, Base, PageHi);
            } else {
              Emit.sub(ARMEmitter::Size::i64Bit, Tmp, Base, PageHi);
            }
            if (IsStore) {
              Emit.st1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B, Tmp, static_cast<int32_t>(RemIndex));
            } else {
              Emit.ld1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B.Zeroing(), Tmp, static_cast<int32_t>(RemIndex));
            }
            return;
          }
        }
      }
    }

    Emit.LoadConstant(ARMEmitter::Size::i64Bit, Tmp, static_cast<uint64_t>(SignedOffset));
    if (IsStore) {
      Emit.st1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B, Base, Tmp);
    } else {
      Emit.ld1b<ARMEmitter::SubRegSize::i8Bit>(Reg.Z(), PRED_TMP_32B.Zeroing(), Base, Tmp);
    }
  }
} // namespace

DEF_OP(LoadContext) {
  const auto Op = IROp->C<IR::IROp_LoadContext>();
  const auto OpSize = IROp->Size;

  if (Op->Class == IR::RegClass::GPR) {
    auto Dst = GetReg(Node);

    switch (OpSize) {
    case IR::OpSize::i8Bit: ldrb(Dst, STATE, Op->Offset); break;
    case IR::OpSize::i16Bit: ldrh(Dst, STATE, Op->Offset); break;
    case IR::OpSize::i32Bit: ldr(Dst.W(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: ldr(Dst.X(), STATE, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadContext size: {}", OpSize); break;
    }
  } else {
    auto Dst = GetVReg(Node);

    switch (OpSize) {
    case IR::OpSize::i8Bit: ldrb(Dst, STATE, Op->Offset); break;
    case IR::OpSize::i16Bit: ldrh(Dst, STATE, Op->Offset); break;
    case IR::OpSize::i32Bit: ldr(Dst.S(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: ldr(Dst.D(), STATE, Op->Offset); break;
    case IR::OpSize::i128Bit: ldr(Dst.Q(), STATE, Op->Offset); break;
    case IR::OpSize::i256Bit:
      EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Dst, STATE, Op->Offset, TMP1, /*IsStore=*/false,
                         /*PreferPredicatedImm4=*/false);
      break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadContext size: {}", OpSize); break;
    }
  }
}

DEF_OP(LoadContextPair) {
  const auto Op = IROp->C<IR::IROp_LoadContextPair>();

  if (Op->Class == IR::RegClass::GPR) {
    const auto Dst1 = GetReg(Op->OutValue1);
    const auto Dst2 = GetReg(Op->OutValue2);

    switch (IROp->Size) {
    case IR::OpSize::i32Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.W(), Dst2.W(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.X(), Dst2.X(), STATE, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadMemPair size: {}", IROp->Size); break;
    }
  } else {
    const auto Dst1 = GetVReg(Op->OutValue1);
    const auto Dst2 = GetVReg(Op->OutValue2);

    switch (IROp->Size) {
    case IR::OpSize::i32Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.S(), Dst2.S(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.D(), Dst2.D(), STATE, Op->Offset); break;
    case IR::OpSize::i128Bit: LoadVectorPair(Dst1, Dst2, STATE.R(), Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadMemPair size: {}", IROp->Size); break;
    }
  }
}

static uint16_t AvxHighSlotMaskForRange(uint32_t Offset, uint32_t AccessBytes) {
  constexpr uint32_t AvxHighStart = offsetof(FEXCore::Core::CPUState, avx_high);
  constexpr uint32_t AvxHighEnd = AvxHighStart + sizeof(FEXCore::Core::CPUState::avx_high);
  if (AccessBytes == 0 || Offset >= AvxHighEnd || Offset + AccessBytes <= AvxHighStart) {
    return 0;
  }
  const uint32_t Begin = std::max(Offset, AvxHighStart) - AvxHighStart;
  const uint32_t End = std::min(Offset + AccessBytes, AvxHighEnd) - AvxHighStart;
  const uint32_t FirstSlot = Begin / 16U;
  const uint32_t LastSlot = (End - 1U) / 16U;
  uint16_t Mask = 0;
  for (uint32_t Slot = FirstSlot; Slot <= LastSlot; ++Slot) {
    Mask |= static_cast<uint16_t>(1U << Slot);
  }
  return Mask;
}

DEF_OP(StoreContext) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StoreContext>();
  const auto OpSize = IROp->Size;

  if (!HostSupportsAVX256) {
    const uint16_t SlotMask = AvxHighSlotMaskForRange(Op->Offset, IR::OpSizeToSize(OpSize));
    if (SlotMask != 0) {
      bool KnownZero = false;
      if (Op->Class == IR::RegClass::GPR) {
        uint64_t Const {};
        KnownZero = IsInlineConstant(Op->Value, &Const) && Const == 0;
      }
      if (!KnownZero) {
        MarkAvxHighDirty(SlotMask);
      }
    }
  }

  if (Op->Class == IR::RegClass::GPR) {
    auto Src = GetZeroableReg(Op->Value);

    switch (OpSize) {
    case IR::OpSize::i8Bit: strb(Src, STATE, Op->Offset); break;
    case IR::OpSize::i16Bit: strh(Src, STATE, Op->Offset); break;
    case IR::OpSize::i32Bit: str(Src.W(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: str(Src.X(), STATE, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreContext size: {}", OpSize); break;
    }
  } else {
    const auto Src = GetVReg(Op->Value);

    switch (OpSize) {
    case IR::OpSize::i8Bit: strb(Src, STATE, Op->Offset); break;
    case IR::OpSize::i16Bit: strh(Src, STATE, Op->Offset); break;
    case IR::OpSize::i32Bit: str(Src.S(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: str(Src.D(), STATE, Op->Offset); break;
    case IR::OpSize::i128Bit: str(Src.Q(), STATE, Op->Offset); break;
    case IR::OpSize::i256Bit:
      EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Src, STATE, Op->Offset, TMP1, /*IsStore=*/true,
                         /*PreferPredicatedImm4=*/false);
      break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreContext size: {}", OpSize); break;
    }
  }
}

DEF_OP(StoreContextPair) {
  const auto Op = IROp->C<IR::IROp_StoreContextPair>();
  const auto OpSize = IROp->Size;

  if (!HostSupportsAVX256) {
    const uint32_t ElemBytes = IR::OpSizeToSize(OpSize);
    auto IsKnownZero = [&](IR::OrderedNodeWrapper Val) -> bool {
      if (Op->Class == IR::RegClass::GPR) {
        uint64_t Const {};
        return IsInlineConstant(Val, &Const) && Const == 0;
      }
      return false;
    };
    uint16_t SlotMask = 0;
    if (!IsKnownZero(Op->Value1)) {
      SlotMask |= AvxHighSlotMaskForRange(Op->Offset, ElemBytes);
    }
    if (!IsKnownZero(Op->Value2)) {
      SlotMask |= AvxHighSlotMaskForRange(Op->Offset + ElemBytes, ElemBytes);
    }
    if (SlotMask != 0) {
      MarkAvxHighDirty(SlotMask);
    }
  }

  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }

  if (Op->Class == IR::RegClass::GPR) {
    auto Src1 = GetZeroableReg(Op->Value1);
    auto Src2 = GetZeroableReg(Op->Value2);

    switch (OpSize) {
    case IR::OpSize::i32Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.W(), Src2.W(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.X(), Src2.X(), STATE, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreContext size: {}", OpSize); break;
    }
  } else {
    const auto Src1 = GetVReg(Op->Value1);
    const auto Src2 = GetVReg(Op->Value2);

    switch (OpSize) {
    case IR::OpSize::i32Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.S(), Src2.S(), STATE, Op->Offset); break;
    case IR::OpSize::i64Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.D(), Src2.D(), STATE, Op->Offset); break;
    case IR::OpSize::i128Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.Q(), Src2.Q(), STATE, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreContextPair size: {}", OpSize); break;
    }
  }
}

DEF_OP(LoadRegister) {
  const auto Op = IROp->C<IR::IROp_LoadRegister>();

  if (Op->Class == IR::RegClass::GPR) {
    LOGMAN_THROW_A_FMT(Op->Reg < StaticRegisters.size(), "out of range reg");

    mov(GetReg(Node).X(), StaticRegisters[Op->Reg].X());
  } else if (Op->Class == IR::RegClass::FPR) {
    const auto regSize = HostSupportsAVX256 ? IR::OpSize::i256Bit : IR::OpSize::i128Bit;
    LOGMAN_THROW_A_FMT(IROp->Size == regSize, "expected sized");

    const auto guest = GetVReg(IR::PhysicalRegister(IR::RegClass::FPRFixed, Op->Reg));
    const auto host = GetVReg(Node);

    if (HostSupportsAVX256) {
      mov(ARMEmitter::SubRegSize::i64Bit, host.Z(), PRED_TMP_32B.Merging(), guest.Z());
    } else {
      mov(host.Q(), guest.Q());
    }
  } else {
    LOGMAN_THROW_A_FMT(false, "Unhandled Op->Class {}", Op->Class);
  }
}

DEF_OP(LoadPF) {
  const auto reg = StaticRegisters[StaticRegisters.size() - 2];

  if (GetReg(Node).Idx() != reg.Idx()) {
    mov(GetReg(Node).X(), reg.X());
  }
}

DEF_OP(LoadAF) {
  const auto reg = StaticRegisters[StaticRegisters.size() - 1];

  if (GetReg(Node).Idx() != reg.Idx()) {
    mov(GetReg(Node).X(), reg.X());
  }
}

DEF_OP(StoreRegister) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StoreRegister>();
  const auto Reg = IR::PhysicalRegister(Node);
  const auto RegClass = Reg.AsRegClass();

  if (RegClass == IR::RegClass::GPRFixed) {
    // Always use 64-bit, it's faster. Upper bits ignored for 32-bit mode.
    const auto Dst = GetReg(Reg);
    const auto Src = GetReg(Op->Value);
    if (Dst != Src) {
      mov(ARMEmitter::Size::i64Bit, Dst, Src);
    }
  } else if (RegClass == IR::RegClass::FPRFixed) {
    const auto regSize = HostSupportsAVX256 ? IR::OpSize::i256Bit : IR::OpSize::i128Bit;
    LOGMAN_THROW_A_FMT(IROp->Size == regSize, "expected sized");

    const auto guest = GetVReg(Reg);
    const auto host = GetVReg(Op->Value);

    if (HostSupportsAVX256) {
      mov(ARMEmitter::SubRegSize::i64Bit, guest.Z(), PRED_TMP_32B.Merging(), host.Z());
    } else {
      mov(guest.Q(), host.Q());
    }
  } else {
    LOGMAN_THROW_A_FMT(false, "Unhandled Op->Class {}", RegClass);
  }
}

DEF_OP(StorePF) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StorePF>();
  const auto reg = StaticRegisters[StaticRegisters.size() - 2];
  const auto Src = GetReg(Op->Value);

  if (Src.Idx() != reg.Idx()) {
    // Always use 64-bit, it's faster. Upper bits ignored for 32-bit mode.
    mov(ARMEmitter::Size::i64Bit, reg, Src);
  }
}

DEF_OP(StoreAF) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StoreAF>();
  const auto reg = StaticRegisters[StaticRegisters.size() - 1];
  const auto Src = GetReg(Op->Value);

  if (Src.Idx() != reg.Idx()) {
    // Always use 64-bit, it's faster. Upper bits ignored for 32-bit mode.
    mov(ARMEmitter::Size::i64Bit, reg, Src);
  }
}

DEF_OP(LoadContextIndexed) {
  const auto Op = IROp->C<IR::IROp_LoadContextIndexed>();
  const auto OpSize = IROp->Size;

  const auto Index = GetReg(Op->Index);

  if (Op->Class == IR::RegClass::GPR) {
    switch (Op->Stride) {
    case 1:
    case 2:
    case 4:
    case 8: {
      add(ARMEmitter::Size::i64Bit, TMP1, STATE, Index, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(Op->Stride));
      const auto Dst = GetReg(Node);
      switch (OpSize) {
      case IR::OpSize::i8Bit: ldrb(Dst, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i16Bit: ldrh(Dst, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i32Bit: ldr(Dst.W(), TMP1, Op->BaseOffset); break;
      case IR::OpSize::i64Bit: ldr(Dst.X(), TMP1, Op->BaseOffset); break;
      default: LOGMAN_MSG_A_FMT("Unhandled LoadContextIndexed size: {}", OpSize); break;
      }
      break;
    }
    case 16: LOGMAN_MSG_A_FMT("Invalid Class load of size 16"); break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadContextIndexed stride: {}", Op->Stride); break;
    }
  } else {
    switch (Op->Stride) {
    case 1:
    case 2:
    case 4:
    case 8:
    case 16:
    case 32: {
      add(ARMEmitter::Size::i64Bit, TMP1, STATE, Index, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(Op->Stride));
      const auto Dst = GetVReg(Node);

      switch (OpSize) {
      case IR::OpSize::i8Bit: ldrb(Dst, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i16Bit: ldrh(Dst, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i32Bit: ldr(Dst.S(), TMP1, Op->BaseOffset); break;
      case IR::OpSize::i64Bit: ldr(Dst.D(), TMP1, Op->BaseOffset); break;
      case IR::OpSize::i128Bit:
        if (Op->BaseOffset % 16 == 0) {
          ldr(Dst.Q(), TMP1, Op->BaseOffset);
        } else if (Op->BaseOffset <= 255) {
          ldur(Dst.Q(), TMP1, Op->BaseOffset);
        } else {
          EmitAddConst64(*this, TMP1, TMP1, Op->BaseOffset, TMP2);
          ldur(Dst.Q(), TMP1);
        }
        break;
      case IR::OpSize::i256Bit:
        EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Dst, TMP1, Op->BaseOffset, TMP2, /*IsStore=*/false,
                           /*PreferPredicatedImm4=*/false);
        break;
      default: LOGMAN_MSG_A_FMT("Unhandled LoadContextIndexed size: {}", OpSize); break;
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled LoadContextIndexed stride: {}", Op->Stride); break;
    }
  }
}

DEF_OP(StoreContextIndexed) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StoreContextIndexed>();
  const auto OpSize = IROp->Size;

  if (!HostSupportsAVX256) {
    constexpr uint32_t AvxHighStart = offsetof(FEXCore::Core::CPUState, avx_high);
    constexpr uint32_t AvxHighEnd = AvxHighStart + sizeof(FEXCore::Core::CPUState::avx_high);
    if (Op->BaseOffset >= AvxHighStart && Op->BaseOffset < AvxHighEnd) {
      MarkAvxHighDirty(0xFFFFU);
    }
  }

  const auto Index = GetReg(Op->Index);

  if (Op->Class == IR::RegClass::GPR) {
    const auto Value = GetZeroableReg(Op->Value);

    switch (Op->Stride) {
    case 1:
    case 2:
    case 4:
    case 8: {
      add(ARMEmitter::Size::i64Bit, TMP1, STATE, Index, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(Op->Stride));

      switch (OpSize) {
      case IR::OpSize::i8Bit: strb(Value, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i16Bit: strh(Value, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i32Bit: str(Value.W(), TMP1, Op->BaseOffset); break;
      case IR::OpSize::i64Bit: str(Value.X(), TMP1, Op->BaseOffset); break;
      default: LOGMAN_MSG_A_FMT("Unhandled StoreContextIndexed size: {}", OpSize); break;
      }
      break;
    }
    case 16: LOGMAN_MSG_A_FMT("Invalid Class store of size 16"); break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreContextIndexed stride: {}", Op->Stride); break;
    }
  } else {
    const auto Value = GetVReg(Op->Value);

    switch (Op->Stride) {
    case 1:
    case 2:
    case 4:
    case 8:
    case 16:
    case 32: {
      add(ARMEmitter::Size::i64Bit, TMP1, STATE, Index, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(Op->Stride));

      switch (OpSize) {
      case IR::OpSize::i8Bit: strb(Value, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i16Bit: strh(Value, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i32Bit: str(Value.S(), TMP1, Op->BaseOffset); break;
      case IR::OpSize::i64Bit: str(Value.D(), TMP1, Op->BaseOffset); break;
      case IR::OpSize::i128Bit:
        if (Op->BaseOffset % 16 == 0) {
          str(Value.Q(), TMP1, Op->BaseOffset);
        } else if (Op->BaseOffset <= 255) {
          stur(Value.Q(), TMP1, Op->BaseOffset);
        } else {
          EmitAddConst64(*this, TMP1, TMP1, Op->BaseOffset, TMP2);
          stur(Value.Q(), TMP1);
        }
        break;
      case IR::OpSize::i256Bit:
        EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Value, TMP1, Op->BaseOffset, TMP2, /*IsStore=*/true,
                           /*PreferPredicatedImm4=*/false);
        break;
      default: LOGMAN_MSG_A_FMT("Unhandled StoreContextIndexed size: {}", OpSize); break;
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled StoreContextIndexed stride: {}", Op->Stride); break;
    }
  }
}

DEF_OP(FormContextAddress) {
  const auto Op = IROp->C<IR::IROp_FormContextAddress>();
  const auto Index = GetReg(Op->Index);
  const auto Dst = GetReg(Node);

  switch (Op->Stride) {
  case 1:
  case 2:
  case 4:
  case 8:
  case 16:
  case 32: {
    add(ARMEmitter::Size::i64Bit, Dst, STATE, Index, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(Op->Stride));
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unhandled FormContextAddress stride: {}", Op->Stride); break;
  }
}

DEF_OP(SpillRegister) {
  const auto Op = IROp->C<IR::IROp_SpillRegister>();
  const auto OpSize = IROp->Size;
  const uint32_t SlotOffset = Op->Slot * GetSpillSlotSize();
  const bool SplitSlotPage = SlotOffset <= 0xFFFFFFU && NeedsMultiInsnLoadConstant24(SlotOffset);

  if (Op->Class == IR::RegClass::GPR) {
    const auto Src = GetReg(Op->Value);
    switch (OpSize) {
    case IR::OpSize::i8Bit: {
      if (SlotOffset > LSByteMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          strb(Src, TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          strb(Src, ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        strb(Src, ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i16Bit: {
      if (SlotOffset > LSHalfMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          strh(Src, TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          strh(Src, ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        strh(Src, ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i32Bit: {
      if (SlotOffset > LSWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          str(Src.W(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          str(Src.W(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        str(Src.W(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i64Bit: {
      if (SlotOffset > LSDWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          str(Src.X(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          str(Src.X(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        str(Src.X(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled SpillRegister size: {}", OpSize); break;
    }
  } else if (Op->Class == FEXCore::IR::RegClass::FPR) {
    const auto Src = GetVReg(Op->Value);

    switch (OpSize) {
    case IR::OpSize::i8Bit: strb(Src, NarrowSpillOperand(*this, SlotOffset, LSByteMaxUnsignedOffset, SplitSlotPage)); break;
    case IR::OpSize::i16Bit: strh(Src, NarrowSpillOperand(*this, SlotOffset, LSHalfMaxUnsignedOffset, SplitSlotPage)); break;
    case IR::OpSize::i32Bit: {
      if (SlotOffset > LSWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          str(Src.S(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          str(Src.S(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        str(Src.S(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i64Bit: {
      if (SlotOffset > LSDWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          str(Src.D(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          str(Src.D(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        str(Src.D(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i128Bit: {
      if (SlotOffset > LSQWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          str(Src.Q(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          str(Src.Q(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        str(Src.Q(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "256-bit spill slot requires SVE256");
      EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Src, ARMEmitter::Reg::rsp, SlotOffset, TMP3, /*IsStore=*/true,
                         /*PreferPredicatedImm4=*/false);
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled SpillRegister size: {}", OpSize); break;
    }
  } else {
    LOGMAN_MSG_A_FMT("Unhandled SpillRegister class: {}", Op->Class);
  }
}

DEF_OP(SpillRegisterPair) {
  const auto Op = IROp->C<IR::IROp_SpillRegisterPair>();
  const auto OpSize = IROp->Size;
  LOGMAN_THROW_A_FMT(!HostSupportsSVE256, "SpillRegisterPair requires 16-byte spill slots");
  LOGMAN_THROW_A_FMT(Op->Class == IR::RegClass::FPR && OpSize == IR::OpSize::i128Bit, "Unhandled SpillRegisterPair class/size: {}/{}",
                     Op->Class, OpSize);
  const uint32_t SlotOffset = Op->Slot * GetSpillSlotSize();
  LOGMAN_THROW_A_FMT((SlotOffset & 15U) == 0 && SlotOffset <= 63U * 16U, "SpillRegisterPair offset out of range: {}", SlotOffset);

  const auto Src1 = GetVReg(Op->Value1);
  const auto Src2 = GetVReg(Op->Value2);
  stp<ARMEmitter::IndexType::OFFSET>(Src1.Q(), Src2.Q(), ARMEmitter::Reg::rsp, SlotOffset);
}

DEF_OP(FillRegister) {
  const auto Op = IROp->C<IR::IROp_FillRegister>();
  const auto OpSize = IROp->Size;
  const uint32_t SlotOffset = Op->Slot * GetSpillSlotSize();
  const bool SplitSlotPage = SlotOffset <= 0xFFFFFFU && NeedsMultiInsnLoadConstant24(SlotOffset);

  if (Op->Class == IR::RegClass::GPR) {
    const auto Dst = GetReg(Node);
    switch (OpSize) {
    case IR::OpSize::i8Bit: {
      if (SlotOffset > LSByteMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          ldrb(Dst, TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          ldrb(Dst, ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        ldrb(Dst, ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i16Bit: {
      if (SlotOffset > LSHalfMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          ldrh(Dst, TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          ldrh(Dst, ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        ldrh(Dst, ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i32Bit: {
      if (SlotOffset > LSWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          ldr(Dst.W(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          ldr(Dst.W(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        ldr(Dst.W(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i64Bit: {
      if (SlotOffset > LSDWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          ldr(Dst.X(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          ldr(Dst.X(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        ldr(Dst.X(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled FillRegister size: {}", OpSize); break;
    }
  } else if (Op->Class == FEXCore::IR::RegClass::FPR) {
    const auto Dst = GetVReg(Node);

    switch (OpSize) {
    case IR::OpSize::i8Bit: ldrb(Dst, NarrowSpillOperand(*this, SlotOffset, LSByteMaxUnsignedOffset, SplitSlotPage)); break;
    case IR::OpSize::i16Bit: ldrh(Dst, NarrowSpillOperand(*this, SlotOffset, LSHalfMaxUnsignedOffset, SplitSlotPage)); break;
    case IR::OpSize::i32Bit: {
      if (SlotOffset > LSWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          ldr(Dst.S(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          ldr(Dst.S(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        ldr(Dst.S(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i64Bit: {
      if (SlotOffset > LSDWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          ldr(Dst.D(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          ldr(Dst.D(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        ldr(Dst.D(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i128Bit: {
      if (SlotOffset > LSQWordMaxUnsignedOffset) {
        if (SplitSlotPage) {
          add(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::rsp, SlotOffset & 0xFFF000U);
          ldr(Dst.Q(), TMP1, SlotOffset & 0xFFFU);
        } else {
          LoadConstant(ARMEmitter::Size::i64Bit, TMP1, SlotOffset);
          ldr(Dst.Q(), ARMEmitter::Reg::rsp, TMP1.R(), ARMEmitter::ExtendedType::LSL_64, 0);
        }
      } else {
        ldr(Dst.Q(), ARMEmitter::Reg::rsp, SlotOffset);
      }
      break;
    }
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "256-bit fill slot requires SVE256");
      EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Dst, ARMEmitter::Reg::rsp, SlotOffset, TMP3, /*IsStore=*/false,
                         /*PreferPredicatedImm4=*/false);
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled FillRegister size: {}", OpSize); break;
    }
  } else {
    LOGMAN_MSG_A_FMT("Unhandled FillRegister class: {}", Op->Class);
  }
}

DEF_OP(FillRegisterPair) {
  const auto Op = IROp->C<IR::IROp_FillRegisterPair>();
  const auto OpSize = IROp->Size;
  LOGMAN_THROW_A_FMT(!HostSupportsSVE256, "FillRegisterPair requires 16-byte spill slots");
  LOGMAN_THROW_A_FMT(Op->Class == IR::RegClass::FPR && OpSize == IR::OpSize::i128Bit, "Unhandled FillRegisterPair class/size: {}/{}",
                     Op->Class, OpSize);
  const uint32_t SlotOffset = Op->Slot * GetSpillSlotSize();
  LOGMAN_THROW_A_FMT((SlotOffset & 15U) == 0 && SlotOffset <= 63U * 16U, "FillRegisterPair offset out of range: {}", SlotOffset);

  const auto Dst1 = GetVReg(Op->OutValue1);
  const auto Dst2 = GetVReg(Op->OutValue2);
  LOGMAN_THROW_A_FMT(Dst1 != Dst2, "FillRegisterPair requires distinct destination registers");
  LoadVectorPair(Dst1, Dst2, ARMEmitter::Reg::rsp, SlotOffset);
}

DEF_OP(LoadNZCV) {
  auto Dst = GetReg(Node);

  mrs(Dst, ARMEmitter::SystemRegister::NZCV);
}

DEF_OP(APFLGFromCompare) {
  auto Op = IROp->C<IR::IROp_APFLGFromCompare>();

  APFLGFixNarrowCompare(Op->IsAdd, GetZeroableReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(LoadNZCVOnly) {
  mrs(GetReg(Node), ARMEmitter::SystemRegister::NZCV);
}

DEF_OP(StoreNZCV) {
  auto Op = IROp->C<IR::IROp_StoreNZCV>();

  msr(ARMEmitter::SystemRegister::NZCV, GetReg(Op->Value));
}

DEF_OP(StoreAPFLG) {
  auto Op = IROp->C<IR::IROp_StoreAPFLG>();

  // (!PF) - (AF << 2) borrows across bit 3 exactly when AF is set.
  // The low byte is 0x00 or 0xfc for even parity and 0x01 or 0xfd for odd.
  // RMIF restores NZCV without disturbing the computed PF and AF.
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);

  uint64_t AFConst {};
  const bool ZeroAF = (Op->Mask & 2) && IsInlineConstant(Op->AF, &AFConst) && AFConst == 0;
  ARMEmitter::Register AF = TMP3;
  if (!(Op->Mask & 2)) {
    ubfx(ARMEmitter::Size::i32Bit, TMP3, TMP1, 27, 1);
  } else if (!ZeroAF) {
    AF = GetReg(Op->AF);
  }

  uint64_t PFConst {};
  ARMEmitter::Register PFInv = TMP2;
  if ((Op->Mask & 1) && IsInlineConstant(Op->PF, &PFConst)) {
    const bool PFIsZero = (Op->Mask & 4) ? (PFConst != 0) : (PFConst == 0);
    if (PFIsZero) {
      movz(ARMEmitter::Size::i32Bit, TMP2, 1);
    } else {
      PFInv = ARMEmitter::Reg::zr;
    }
  } else {
    if (Op->Mask & 1) {
      PFInv = GetReg(Op->PF);
    } else {
      ubfx(ARMEmitter::Size::i32Bit, TMP2, TMP1, 26, 1);
    }
    if (!(Op->Mask & 4)) {
      eor(ARMEmitter::Size::i32Bit, TMP2, PFInv, 1);
      PFInv = TMP2;
    }
  }

  if (!ZeroAF) {
    cmp(ARMEmitter::Size::i32Bit, PFInv, AF, ARMEmitter::ShiftType::LSL, 2);
  } else if (PFInv == ARMEmitter::Reg::zr) {
    // CMP (immediate) would interpret register 31 as WSP.
    cmp(ARMEmitter::Size::i32Bit, PFInv, ARMEmitter::Reg::zr);
  } else {
    cmp(ARMEmitter::Size::i32Bit, PFInv, 0);
  }
  rmif(TMP1, 28, 0xf);
}

DEF_OP(LoadDF) {
  auto Dst = GetReg(Node);
  auto Flag = X86State::RFLAG_DF_RAW_LOC;

  // DF needs sign extension to turn 0x1/0xFF into 1/-1
  ldrsb(Dst.X(), STATE, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, Flag));
}

DEF_OP(ContextClear) {
  auto Op = IROp->C<IR::IROp_ContextClear>();
  if (!HostSupportsAVX256) {
    constexpr uint32_t AvxHighStart = offsetof(FEXCore::Core::CPUState, avx_high);
    constexpr uint32_t AvxHighEnd = AvxHighStart + sizeof(FEXCore::Core::CPUState::avx_high);
    if (Op->Offset >= AvxHighStart && Op->Offset + Op->Size <= AvxHighEnd) {
      EmitClearAvxHigh(AvxHighSlotMaskForRange(Op->Offset, Op->Size));
      return;
    }
  }
  EmitContextClearStores(Op->Offset, Op->Size);
}

DEF_OP(ClearAvxHigh) {
  const auto Op = IROp->C<IR::IROp_ClearAvxHigh>();
  EmitClearAvxHigh(Op->Mask);
}

DEF_OP(MarkAvxHighDirty) {
  const auto Op = IROp->C<IR::IROp_MarkAvxHighDirty>();
  MarkAvxHighDirty(Op->Mask);
}

ARMEmitter::ExtendedMemOperand Arm64JITCore::GenerateMemOperand(
  IR::OpSize AccessSize, ARMEmitter::Register Base, IR::OrderedNodeWrapper Offset, IR::MemOffsetType OffsetType, uint8_t OffsetScale) {
  if (Offset.IsInvalid()) {
    return ARMEmitter::ExtendedMemOperand(Base.X(), ARMEmitter::IndexType::OFFSET, 0);
  } else {
    if (OffsetScale != 1 && OffsetScale != IR::OpSizeToSize(AccessSize)) {
      LOGMAN_MSG_A_FMT("Unhandled GenerateMemOperand OffsetScale: {}", OffsetScale);
    }
    uint64_t Const;
    if (IsInlineConstant(Offset, &Const)) {
      return ARMEmitter::ExtendedMemOperand(Base.X(), ARMEmitter::IndexType::OFFSET, Const);
    } else {
      auto RegOffset = GetReg(Offset);
      switch (OffsetType) {
      case IR::MemOffsetType::SXTX:
        return ARMEmitter::ExtendedMemOperand(Base.X(), RegOffset.X(), ARMEmitter::ExtendedType::SXTX, FEXCore::ilog2(OffsetScale));
      case IR::MemOffsetType::UXTW:
        return ARMEmitter::ExtendedMemOperand(Base.X(), RegOffset.X(), ARMEmitter::ExtendedType::UXTW, FEXCore::ilog2(OffsetScale));
      case IR::MemOffsetType::SXTW:
        return ARMEmitter::ExtendedMemOperand(Base.X(), RegOffset.X(), ARMEmitter::ExtendedType::SXTW, FEXCore::ilog2(OffsetScale));
      default: LOGMAN_MSG_A_FMT("Unhandled GenerateMemOperand OffsetType: {}", OffsetType); break;
      }
    }
  }

  FEX_UNREACHABLE;
}

ARMEmitter::Register Arm64JITCore::ApplyMemOperand(IR::OpSize AccessSize, ARMEmitter::Register Base, ARMEmitter::Register Tmp,
                                                   IR::OrderedNodeWrapper Offset, IR::MemOffsetType OffsetType, uint8_t OffsetScale) {
  if (Offset.IsInvalid()) {
    return Base;
  }

  if (OffsetScale != 1 && OffsetScale != IR::OpSizeToSize(AccessSize)) {
    LOGMAN_MSG_A_FMT("Unhandled OffsetScale: {}", OffsetScale);
  }

  uint64_t Const;
  if (IsInlineConstant(Offset, &Const)) {
    const uint64_t ScaledConst = Const << FEXCore::ilog2(OffsetScale);
    if (ScaledConst == 0) {
      return Base;
    }
    EmitAddConst64(*this, Tmp, Base, ScaledConst, Tmp);
  } else {
    auto RegOffset = GetReg(Offset);
    switch (OffsetType) {
    case IR::MemOffsetType::SXTX:
      add(ARMEmitter::Size::i64Bit, Tmp, Base, RegOffset, ARMEmitter::ExtendedType::SXTX, FEXCore::ilog2(OffsetScale));
      break;

    case IR::MemOffsetType::UXTW:
      add(ARMEmitter::Size::i64Bit, Tmp, Base, RegOffset, ARMEmitter::ExtendedType::UXTW, FEXCore::ilog2(OffsetScale));
      break;

    case IR::MemOffsetType::SXTW:
      add(ARMEmitter::Size::i64Bit, Tmp, Base, RegOffset, ARMEmitter::ExtendedType::SXTW, FEXCore::ilog2(OffsetScale));
      break;

    default: LOGMAN_MSG_A_FMT("Unhandled OffsetType: {}", OffsetType); break;
    }
  }
  return Tmp;
}

ARMEmitter::SVEMemOperand Arm64JITCore::GenerateSVEMemOperand(
  IR::OpSize ElementSize, ARMEmitter::Register Base, IR::OrderedNodeWrapper Offset, IR::MemOffsetType OffsetType, uint8_t OffsetScale) {
  if (Offset.IsInvalid()) {
    return ARMEmitter::SVEMemOperand(Base.X(), 0);
  }

  uint64_t Const {};
  const bool IsConstant = IsInlineConstant(Offset, &Const);
  if (IsConstant) {
    if (Const == 0) {
      return ARMEmitter::SVEMemOperand(Base.X(), 0);
    }

    // MUL VL uses the full architectural VL even when the predicate limits
    // the transfer to 16 or 32 bytes. Only fold exact signed imm4 multiples.
    const int64_t VL = CTX->HostFeatures.SVEVectorLengthInBytes;
    const auto SignedConst = static_cast<int64_t>(Const);
    if (VL && SignedConst % VL == 0) {
      const auto Index = SignedConst / VL;
      if (Index >= -8 && Index <= 7) {
        return ARMEmitter::SVEMemOperand(Base.X(), static_cast<uint64_t>(Index));
      }
    }
  }

  // Register offsets on LD1H/W/D and ST1H/W/D are scaled by the element
  // size. Form the byte address first for these masked accesses.
  if (ElementSize != IR::OpSize::i8Bit) {
    return ARMEmitter::SVEMemOperand(ApplyMemOperand(ElementSize, Base, TMP1, Offset, OffsetType, OffsetScale).X(), 0);
  }

  if (IsConstant) {
    LoadConstant(ARMEmitter::Size::i64Bit, TMP1, Const);
    return ARMEmitter::SVEMemOperand(Base.X(), TMP1);
  }

  LOGMAN_THROW_A_FMT(OffsetType == IR::MemOffsetType::SXTX, "Currently only the default offset type (SXTX) is supported.");
  return ARMEmitter::SVEMemOperand(Base.X(), GetReg(Offset).X());
}

DEF_OP(LoadMem) {
  const auto Op = IROp->C<IR::IROp_LoadMem>();
  const auto OpSize = IROp->Size;

  const auto MemReg = GetReg(Op->Addr);
  const auto MemSrc = GenerateMemOperand(OpSize, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);

  if (Op->Class == IR::RegClass::GPR) {
    const auto Dst = GetReg(Node);

    switch (OpSize) {
    case IR::OpSize::i8Bit: ldrb(Dst, MemSrc); break;
    case IR::OpSize::i16Bit: ldrh(Dst, MemSrc); break;
    case IR::OpSize::i32Bit: ldr(Dst.W(), MemSrc); break;
    case IR::OpSize::i64Bit: ldr(Dst.X(), MemSrc); break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadMem size: {}", OpSize); break;
    }
  } else {
    const auto Dst = GetVReg(Node);

    switch (OpSize) {
    case IR::OpSize::i8Bit: ldrb(Dst, MemSrc); break;
    case IR::OpSize::i16Bit: ldrh(Dst, MemSrc); break;
    case IR::OpSize::i32Bit: ldr(Dst.S(), MemSrc); break;
    case IR::OpSize::i64Bit: ldr(Dst.D(), MemSrc); break;
    case IR::OpSize::i128Bit: ldr(Dst.Q(), MemSrc); break;
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
      uint64_t Const {};
      if (!Op->Offset.IsInvalid() && IsInlineConstant(Op->Offset, &Const)) {
        EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Dst, MemReg, static_cast<int64_t>(Const), TMP1,
                           /*IsStore=*/false, /*PreferPredicatedImm4=*/true);
      } else {
        const auto Operand = GenerateSVEMemOperand(IR::OpSize::i8Bit, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
        ld1b<ARMEmitter::SubRegSize::i8Bit>(Dst.Z(), PRED_TMP_32B.Zeroing(), Operand);
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled LoadMem size: {}", OpSize); break;
    }
  }
}

DEF_OP(LoadMemSigned) {
  const auto Op = IROp->C<IR::IROp_LoadMemSigned>();
  const auto LoadSize = Op->LoadSize;
  const auto DestSize = IROp->Size;

  const auto MemReg = GetReg(Op->Addr);
  const auto MemSrc = GenerateMemOperand(LoadSize, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
  const auto Dst = GetReg(Node);
  const bool Wide = DestSize == IR::OpSize::i64Bit;

  switch (LoadSize) {
  case IR::OpSize::i8Bit:
    if (Wide) {
      ldrsb(Dst.X(), MemSrc);
    } else {
      ldrsb(Dst.W(), MemSrc);
    }
    break;
  case IR::OpSize::i16Bit:
    if (Wide) {
      ldrsh(Dst.X(), MemSrc);
    } else {
      ldrsh(Dst.W(), MemSrc);
    }
    break;
  case IR::OpSize::i32Bit:
    LOGMAN_THROW_A_FMT(Wide, "LoadMemSigned i32Bit requires 64-bit destination");
    ldrsw(Dst.X(), MemSrc);
    break;
  default: LOGMAN_MSG_A_FMT("Unhandled LoadMemSigned size: {}", LoadSize); break;
  }
}

DEF_OP(LoadMemPair) {
  const auto Op = IROp->C<IR::IROp_LoadMemPair>();
  const auto Addr = GetReg(Op->Addr);

  if (Op->Class == IR::RegClass::GPR) {
    const auto Dst1 = GetReg(Op->OutValue1);
    const auto Dst2 = GetReg(Op->OutValue2);

    switch (IROp->Size) {
    case IR::OpSize::i32Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.W(), Dst2.W(), Addr, Op->Offset); break;
    case IR::OpSize::i64Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.X(), Dst2.X(), Addr, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadMemPair size: {}", IROp->Size); break;
    }
  } else {
    const auto Dst1 = GetVReg(Op->OutValue1);
    const auto Dst2 = GetVReg(Op->OutValue2);

    switch (IROp->Size) {
    case IR::OpSize::i32Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.S(), Dst2.S(), Addr, Op->Offset); break;
    case IR::OpSize::i64Bit: ldp<ARMEmitter::IndexType::OFFSET>(Dst1.D(), Dst2.D(), Addr, Op->Offset); break;
    case IR::OpSize::i128Bit: LoadVectorPair(Dst1, Dst2, Addr, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled LoadMemPair size: {}", IROp->Size); break;
    }
  }
}

DEF_OP(LoadMemTSO) {
  const auto Op = IROp->C<IR::IROp_LoadMemTSO>();
  const auto OpSize = IROp->Size;

  const auto MemReg = GetReg(Op->Addr);

  if (Op->Class == IR::RegClass::GPR) {
    LOGMAN_THROW_A_FMT(Op->Offset.IsInvalid() || CTX->HostFeatures.SupportsTSOImm9, "unexpected offset");
    LOGMAN_THROW_A_FMT(Op->OffsetScale == 1, "unexpected offset scale");
    LOGMAN_THROW_A_FMT(Op->OffsetType == IR::MemOffsetType::SXTX, "unexpected offset type");
  }

  if (CTX->HostFeatures.SupportsTSOImm9 && Op->Class == IR::RegClass::GPR) {
    const auto Dst = GetReg(Node);
    uint64_t Offset = 0;
    if (!Op->Offset.IsInvalid()) {
      bool IsInline = IsInlineConstant(Op->Offset, &Offset);
      LOGMAN_THROW_A_FMT(IsInline, "expected immediate");
    }

    if (OpSize == IR::OpSize::i8Bit) {
      // 8bit load is always aligned to natural alignment
      const auto Dst = GetReg(Node);
      ldapurb(Dst, MemReg, Offset);
    } else {
      switch (OpSize) {
      case IR::OpSize::i16Bit: ldapurh(Dst, MemReg, Offset); break;
      case IR::OpSize::i32Bit: ldapur(Dst.W(), MemReg, Offset); break;
      case IR::OpSize::i64Bit: ldapur(Dst.X(), MemReg, Offset); break;
      default: LOGMAN_MSG_A_FMT("Unhandled LoadMemTSO size: {}", OpSize); break;
      }
      // Half-barrier once back-patched.
      nop();
    }
  } else if (CTX->HostFeatures.SupportsRCPC && Op->Class == IR::RegClass::GPR) {
    const auto Dst = GetReg(Node);
    if (OpSize == IR::OpSize::i8Bit) {
      // 8bit load is always aligned to natural alignment
      ldaprb(Dst.W(), MemReg);
    } else {
      switch (OpSize) {
      case IR::OpSize::i16Bit: ldaprh(Dst.W(), MemReg); break;
      case IR::OpSize::i32Bit: ldapr(Dst.W(), MemReg); break;
      case IR::OpSize::i64Bit: ldapr(Dst.X(), MemReg); break;
      default: LOGMAN_MSG_A_FMT("Unhandled LoadMemTSO size: {}", OpSize); break;
      }
      // Half-barrier once back-patched.
      nop();
    }
  } else if (Op->Class == IR::RegClass::GPR) {
    const auto Dst = GetReg(Node);
    if (OpSize == IR::OpSize::i8Bit) {
      // 8bit load is always aligned to natural alignment
      ldarb(Dst, MemReg);
    } else {
      switch (OpSize) {
      case IR::OpSize::i16Bit: ldarh(Dst, MemReg); break;
      case IR::OpSize::i32Bit: ldar(Dst.W(), MemReg); break;
      case IR::OpSize::i64Bit: ldar(Dst.X(), MemReg); break;
      default: LOGMAN_MSG_A_FMT("Unhandled LoadMemTSO size: {}", OpSize); break;
      }
      // Half-barrier once back-patched.
      nop();
    }
  } else {
    const auto Dst = GetVReg(Node);
    const auto MemSrc = GenerateMemOperand(OpSize, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
    switch (OpSize) {
    case IR::OpSize::i8Bit: ldrb(Dst, MemSrc); break;
    case IR::OpSize::i16Bit: ldrh(Dst, MemSrc); break;
    case IR::OpSize::i32Bit: ldr(Dst.S(), MemSrc); break;
    case IR::OpSize::i64Bit: ldr(Dst.D(), MemSrc); break;
    case IR::OpSize::i128Bit: ldr(Dst.Q(), MemSrc); break;
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
      uint64_t Const {};
      if (!Op->Offset.IsInvalid() && IsInlineConstant(Op->Offset, &Const)) {
        EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Dst, MemReg, static_cast<int64_t>(Const), TMP1,
                           /*IsStore=*/false, /*PreferPredicatedImm4=*/true);
      } else {
        const auto MemSrc = GenerateSVEMemOperand(IR::OpSize::i8Bit, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
        ld1b<ARMEmitter::SubRegSize::i8Bit>(Dst.Z(), PRED_TMP_32B.Zeroing(), MemSrc);
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled LoadMemTSO size: {}", OpSize); break;
    }
    // OP_LOADMEMTSO is only emitted when FPR TSO is required (either VectorTSOEnabled
    // or an explicit ForceEnabled volatile access). Always emit the acquire half-barrier.
    dmb(ARMEmitter::BarrierScope::ISHLD);
  }
}

void Arm64JITCore::EmitMaskedLoad128Cold(IR::OpSize ElementSize, ARMEmitter::VRegister TempDst, ARMEmitter::VRegister MaskReg,
                                         ARMEmitter::Register BaseAddr, uint64_t BaseOffset, bool MaskPrepackedInTMP3, bool CheckHalfAllOnes) {
  const bool Is32 = ElementSize == IR::OpSize::i32Bit;
  // Pack lane sign bits into TMP3 using VTMP2 (safe even when TempDst == VTMP2 because VTMP2 is
  // overwritten only after TMP3 is populated, leaving VTMP1 intact across paired 256-bit halves).
  if (!MaskPrepackedInTMP3) {
    if (Is32) {
      // Lane i sign bit sits at bit (16 * i + 15) in TMP3.
      uzp2(ARMEmitter::SubRegSize::i16Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
    } else {
      // Lane 0 sign bit sits at bit 31, lane 1 sign bit sits at bit 63 in TMP3.
      uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
    }
    fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
  }

  const uint64_t SignMask = Is32 ? 0x8000'8000'8000'8000ULL : 0x8000'0000'8000'0000ULL;
  ARMEmitter::ForwardLabel HalfDone {};
  movi(ARMEmitter::SubRegSize::i64Bit, TempDst.Q(), 0);
  and_(ARMEmitter::Size::i64Bit, TMP1, TMP3, SignMask);
  // All-zeroes fast path: zero memory accesses.
  (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &HalfDone);

  if (CheckHalfAllOnes) {
    // Per-half all-ones fast path for 256-bit partial masks (e.g. loop tails with >= 4 active lanes).
    ARMEmitter::ForwardLabel NotAllOnes {};
    eor(ARMEmitter::Size::i64Bit, TMP2, TMP1, SignMask);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &NotAllOnes);
    EmitQWordConstMem(*this, TempDst, BaseAddr, BaseOffset, TMP2, /*IsStore=*/false);
    (void)b(&HalfDone);
    (void)Bind(&NotAllOnes);
  }

  // Immediate-offset per-lane masked loads without chained address increments.
  auto AddrReg = BaseAddr;
  uint64_t ImmBase = BaseOffset;
  const uint64_t ElemBytes = Is32 ? 4 : 8;
  const uint64_t MaxScaledImm = Is32 ? 16380 : 32760;
  if ((ImmBase & (ElemBytes - 1)) != 0 || ImmBase > MaxScaledImm - (16 - ElemBytes)) {
    EmitAddConst64(*this, TMP2, BaseAddr, ImmBase, TMP2);
    AddrReg = TMP2;
    ImmBase = 0;
  }

  const size_t NumElements = Is32 ? 4 : 2;
  for (size_t i = 0; i < NumElements; ++i) {
    ARMEmitter::ForwardLabel Skip {};
    const uint32_t SignBit = Is32 ? (16 * i + 15) : (32 * i + 31);
    (void)tbz(TMP3, SignBit, &Skip);
    if (i == 0) {
      if (Is32) {
        // Zero-extends upper 96 bits, preserving zeroed lanes 1..3.
        ldr(TempDst.S(), AddrReg, ImmBase);
      } else {
        // Zero-extends upper 64 bits, preserving zeroed lane 1.
        ldr(TempDst.D(), AddrReg, ImmBase);
      }
    } else if (Is32) {
      ldr(TMP1.W(), AddrReg, ImmBase + i * 4);
      ins(ARMEmitter::SubRegSize::i32Bit, TempDst, i, TMP1.R());
    } else {
      ldr(TMP1, AddrReg, ImmBase + i * 8);
      fmov(ARMEmitter::Size::i64Bit, TempDst, TMP1.R(), true);
    }
    (void)Bind(&Skip);
  }

  (void)Bind(&HalfDone);
}

void Arm64JITCore::EmitMaskedStore128Cold(IR::OpSize ElementSize, ARMEmitter::VRegister DataReg, ARMEmitter::VRegister MaskReg,
                                          ARMEmitter::Register BaseAddr, uint64_t BaseOffset, bool MaskPrepackedInTMP3, bool CheckHalfAllOnes) {
  const bool Is32 = ElementSize == IR::OpSize::i32Bit;
  if (!MaskPrepackedInTMP3) {
    if (Is32) {
      uzp2(ARMEmitter::SubRegSize::i16Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
    } else {
      uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
    }
    fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
  }

  const uint64_t SignMask = Is32 ? 0x8000'8000'8000'8000ULL : 0x8000'0000'8000'0000ULL;
  ARMEmitter::ForwardLabel HalfDone {};
  and_(ARMEmitter::Size::i64Bit, TMP1, TMP3, SignMask);
  // All-zeroes fast path: skip all stores immediately.
  (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &HalfDone);

  if (CheckHalfAllOnes) {
    ARMEmitter::ForwardLabel NotAllOnes {};
    eor(ARMEmitter::Size::i64Bit, TMP2, TMP1, SignMask);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &NotAllOnes);
    EmitQWordConstMem(*this, DataReg, BaseAddr, BaseOffset, TMP2, /*IsStore=*/true);
    (void)b(&HalfDone);
    (void)Bind(&NotAllOnes);
  }

  // Immediate-offset per-lane masked stores in ascending lane order (zero chained adds).
  auto AddrReg = BaseAddr;
  uint64_t ImmBase = BaseOffset;
  const uint64_t ElemBytes = Is32 ? 4 : 8;
  const uint64_t MaxScaledImm = Is32 ? 16380 : 32760;
  if ((ImmBase & (ElemBytes - 1)) != 0 || ImmBase > MaxScaledImm - (16 - ElemBytes)) {
    EmitAddConst64(*this, TMP2, BaseAddr, ImmBase, TMP2);
    AddrReg = TMP2;
    ImmBase = 0;
  }

  if (!Is32) {
    // The all-zero and all-active cases have already branched away.
    ARMEmitter::ForwardLabel Lane1Only {};
    (void)tbz(TMP3, 31, &Lane1Only);
    str(DataReg.D(), AddrReg, ImmBase);
    (void)b(&HalfDone);
    (void)Bind(&Lane1Only);
    dup(ARMEmitter::ScalarRegSize::i64Bit, VTMP2, DataReg, 1);
    str(VTMP2.D(), AddrReg, ImmBase + 8);
  } else {
    for (size_t i = 0; i < 4; ++i) {
      ARMEmitter::ForwardLabel Skip {};
      (void)tbz(TMP3, 16 * i + 15, &Skip);
      if (i == 0) {
        str(DataReg.S(), AddrReg, ImmBase);
      } else {
        // Extract directly into a scalar SIMD register for the store.
        dup(ARMEmitter::ScalarRegSize::i32Bit, VTMP2, DataReg, i);
        str(VTMP2.S(), AddrReg, ImmBase + i * 4);
      }
      (void)Bind(&Skip);
    }
  }

  (void)Bind(&HalfDone);
}

void Arm64JITCore::EmitVLoadVectorMaskedStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorMasked>();
  const auto Dst = GetVReg(Node);
  const auto MaskReg = GetVReg(Op->Mask);
  const auto MemReg = GetReg(Op->Addr);

  uint64_t Const = 0;
  if (!Op->Offset.IsInvalid()) {
    const bool IsConst = IsInlineConstant(Op->Offset, &Const);
    LOGMAN_THROW_A_FMT(IsConst, "Complex addressing requested and not supported!");
  }

  // Keep architectural SRA destinations untouched if an active lane faults.
  const bool DstIsFixed = IR::PhysicalRegister(Node).AsRegClass() == IR::RegClass::FPRFixed;
  const auto TempDst = DstIsFixed ? VTMP1 : Dst;
  const bool MaskPrepacked = IROp->ElementSize == IR::OpSize::i64Bit;
  EmitMaskedLoad128Cold(IROp->ElementSize, TempDst, MaskReg, MemReg, Const, MaskPrepacked, /*CheckHalfAllOnes=*/false);
  if (DstIsFixed) {
    mov(Dst.Q(), TempDst.Q());
  }
}

namespace {
  // In both paths defer architectural writes until the last access succeeds.
  // LDP also needs distinct targets even if one of the two outputs is dead.
  auto MaskedPairLoadTargets(const IR::IROp_VLoadVectorMaskedPair* Op, ARMEmitter::VRegister Dst1, ARMEmitter::VRegister Dst2) {
    const bool Stage1 = Dst1 == Dst2 || IR::PhysicalRegister(Op->OutValue1).AsRegClass() == IR::RegClass::FPRFixed;
    const bool Stage2 = Dst1 == Dst2 || IR::PhysicalRegister(Op->OutValue2).AsRegClass() == IR::RegClass::FPRFixed;
    return std::pair {Stage1 ? VTMP1 : Dst1, Stage2 ? VTMP2 : Dst2};
  }
} // namespace

void Arm64JITCore::EmitVLoadVectorMaskedPairStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorMaskedPair>();
  const auto Dst1 = GetVReg(Op->OutValue1);
  const auto Dst2 = GetVReg(Op->OutValue2);
  const auto Mask1 = GetVReg(Op->Mask1);
  const auto Mask2 = GetVReg(Op->Mask2);
  const auto MemReg = GetReg(Op->Addr);

  // Capture both masks before either destination can overwrite them. The
  // 64-bit fast path already packed VTMP2, which survives the low-half load.
  if (IROp->ElementSize == IR::OpSize::i32Bit) {
    uzp2(ARMEmitter::SubRegSize::i16Bit, VTMP2.Q(), Mask1.Q(), Mask2.Q());
  }

  const auto [LoadDst1, LoadDst2] = MaskedPairLoadTargets(Op, Dst1, Dst2);
  fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
  EmitMaskedLoad128Cold(IROp->ElementSize, LoadDst1, Mask1, MemReg, 0, /*MaskPrepackedInTMP3=*/true, /*CheckHalfAllOnes=*/true);
  fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2, true);
  EmitMaskedLoad128Cold(IROp->ElementSize, LoadDst2, Mask2, MemReg, 16, /*MaskPrepackedInTMP3=*/true, /*CheckHalfAllOnes=*/true);
  if (LoadDst1 != Dst1) {
    mov(Dst1.Q(), LoadDst1.Q());
  }
  if (LoadDst2 != Dst2) {
    mov(Dst2.Q(), LoadDst2.Q());
  }
}

void Arm64JITCore::EmitVStoreVectorMaskedStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VStoreVectorMasked>();
  const auto RegData = GetVReg(Op->Data);
  const auto MaskReg = GetVReg(Op->Mask);
  const auto MemReg = GetReg(Op->Addr);

  uint64_t Const = 0;
  if (!Op->Offset.IsInvalid()) {
    const bool IsConst = IsInlineConstant(Op->Offset, &Const);
    LOGMAN_THROW_A_FMT(IsConst, "Complex addressing requested and not supported!");
  }

  const bool MaskPrepacked = IROp->ElementSize == IR::OpSize::i64Bit;
  EmitMaskedStore128Cold(IROp->ElementSize, RegData, MaskReg, MemReg, Const, MaskPrepacked, /*CheckHalfAllOnes=*/false);
}

void Arm64JITCore::EmitVStoreVectorMaskedPairStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VStoreVectorMaskedPair>();
  const auto Data1 = GetVReg(Op->Data1);
  const auto Data2 = GetVReg(Op->Data2);
  const auto Mask1 = GetVReg(Op->Mask1);
  const auto Mask2 = GetVReg(Op->Mask2);
  const auto MemReg = GetReg(Op->Addr);

  const bool Is32 = IROp->ElementSize == IR::OpSize::i32Bit;
  if (Is32) {
    uzp2(ARMEmitter::SubRegSize::i16Bit, VTMP2.Q(), Mask1.Q(), Mask2.Q());
  }
  // For i64Bit, VStoreVectorMaskedPair already packed both halves into VTMP2 via uzp2.
  fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
  fmov(ARMEmitter::Size::i64Bit, TMP4.R(), VTMP2, true);

  const uint64_t SignMask = Is32 ? 0x8000'8000'8000'8000ULL : 0x8000'0000'8000'0000ULL;
  orr(ARMEmitter::Size::i64Bit, TMP1, TMP3, TMP4);
  and_(ARMEmitter::Size::i64Bit, TMP1, TMP1, SignMask);
  cbz_OrRestart(ARMEmitter::Size::i64Bit, TMP1, &CurrentOpStub->ResumeLabel);

  EmitMaskedStore128Cold(IROp->ElementSize, Data1, Mask1, MemReg, 0, /*MaskPrepackedInTMP3=*/true, /*CheckHalfAllOnes=*/true);
  mov(TMP3, TMP4);
  EmitMaskedStore128Cold(IROp->ElementSize, Data2, Mask2, MemReg, 16, /*MaskPrepackedInTMP3=*/true, /*CheckHalfAllOnes=*/true);
}

DEF_OP(VLoadVectorMasked) {

  const auto Op = IROp->C<IR::IROp_VLoadVectorMasked>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto CMPPredicate = ARMEmitter::PReg::p0;
  const auto GoverningPredicate = Is256Bit ? PRED_TMP_32B : PRED_TMP_16B;

  const auto Dst = GetVReg(Node);
  const auto MaskReg = GetVReg(Op->Mask);
  const auto MemReg = GetReg(Op->Addr);

  if (HostSupportsSVE128 || HostSupportsSVE256) {
    const auto MemSrc = GenerateSVEMemOperand(IROp->ElementSize, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);

    // Check if the sign bit is set for the given element size.
    cmplt(SubRegSize, CMPPredicate, GoverningPredicate.Zeroing(), MaskReg.Z(), 0);

    switch (IROp->ElementSize) {
    case IR::OpSize::i8Bit: {
      ld1b<ARMEmitter::SubRegSize::i8Bit>(Dst.Z(), CMPPredicate.Zeroing(), MemSrc);
      break;
    }
    case IR::OpSize::i16Bit: {
      ld1h<ARMEmitter::SubRegSize::i16Bit>(Dst.Z(), CMPPredicate.Zeroing(), MemSrc);
      break;
    }
    case IR::OpSize::i32Bit: {
      ld1w<ARMEmitter::SubRegSize::i32Bit>(Dst.Z(), CMPPredicate.Zeroing(), MemSrc);
      break;
    }
    case IR::OpSize::i64Bit: {
      ld1d(Dst.Z(), CMPPredicate.Zeroing(), MemSrc);
      break;
    }
    default: break;
    }
  } else if (IROp->ElementSize == IR::OpSize::i32Bit || IROp->ElementSize == IR::OpSize::i64Bit) {
    LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Only supports 128-bit without SVE256");

    uint64_t Const = 0;
    if (!Op->Offset.IsInvalid()) {
      const bool IsConst = IsInlineConstant(Op->Offset, &Const);
      LOGMAN_THROW_A_FMT(IsConst, "Complex addressing requested and not supported!");
    }

    auto& Stub = AddOpStub(&Arm64JITCore::EmitVLoadVectorMaskedStub, IROp, Node);
    if (IROp->ElementSize == IR::OpSize::i32Bit) {
      // Signed max across 4xi32 is negative iff every lane has sign bit == 1.
      smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), MaskReg.Q());
      fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
      tbz_OrRestart(TMP1, 31, &Stub.ColdLabel);
    } else {
      // Pack upper 32 bits of both 64-bit lanes into TMP3 (kept live into the cold stub).
      uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
      and_(ARMEmitter::Size::i64Bit, TMP1, TMP3, TMP3, ARMEmitter::ShiftType::LSR, 32);
      tbz_OrRestart(TMP1, 31, &Stub.ColdLabel);
    }

    // All-ones fast path: single 128-bit vector load (fault-atomic even if Dst is FPRFixed or Dst == MaskReg).
    EmitQWordConstMem(*this, Dst, MemReg, Const, TMP2, /*IsStore=*/false);
    BindOrRestart(&Stub.ResumeLabel);
  } else {
    const auto PerformMove = [this](IR::OpSize ElementSize, const ARMEmitter::Register Dst, const ARMEmitter::VRegister Vector, int index) {
      switch (ElementSize) {
      case IR::OpSize::i8Bit: umov<ARMEmitter::SubRegSize::i8Bit>(Dst, Vector, index); break;
      case IR::OpSize::i16Bit: umov<ARMEmitter::SubRegSize::i16Bit>(Dst, Vector, index); break;
      case IR::OpSize::i32Bit: umov<ARMEmitter::SubRegSize::i32Bit>(Dst, Vector, index); break;
      case IR::OpSize::i64Bit: umov<ARMEmitter::SubRegSize::i64Bit>(Dst, Vector, index); break;
      default: LOGMAN_MSG_A_FMT("Unhandled ExtractElementSize: {}", ElementSize); break;
      }
    };

    LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Only supports 128-bit without SVE256");
    size_t NumElements = IR::NumElements(IROp->Size, IROp->ElementSize);
    const bool DstIsFixed = IR::PhysicalRegister(Node).AsRegClass() == IR::RegClass::FPRFixed;
    const bool NeedsTempDst = DstIsFixed || Dst == MaskReg;
    auto TempDst = NeedsTempDst ? VTMP1 : Dst;
    auto WorkingReg = TMP1;
    auto TempMemReg = MemReg;
    movi(ARMEmitter::SubRegSize::i64Bit, TempDst.Q(), 0);
    uint64_t Const {};
    if (Op->Offset.IsInvalid()) {
      // Intentional no-op.
    } else if (IsInlineConstant(Op->Offset, &Const)) {
      if (Const != 0) {
        TempMemReg = TMP2;
        EmitAddConst64(*this, TMP2, MemReg, Const, TMP2);
      }
    } else {
      LOGMAN_MSG_A_FMT("Complex addressing requested and not supported!");
    }

    const uint64_t ElementSizeInBits = IR::OpSizeAsBits(IROp->ElementSize);
    for (size_t i = 0; i < NumElements; ++i) {
      ARMEmitter::ForwardLabel Skip {};
      PerformMove(IROp->ElementSize, WorkingReg, MaskReg, i);
      (void)tbz(WorkingReg, ElementSizeInBits - 1, &Skip);
      switch (IROp->ElementSize) {
      case IR::OpSize::i8Bit: ld1<ARMEmitter::SubRegSize::i8Bit>(TempDst.Q(), i, TempMemReg); break;
      case IR::OpSize::i16Bit: ld1<ARMEmitter::SubRegSize::i16Bit>(TempDst.Q(), i, TempMemReg); break;
      case IR::OpSize::i128Bit: ldr(TempDst.Q(), TempMemReg, 0); break;
      default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, IROp->ElementSize); return;
      }

      (void)Bind(&Skip);

      if ((i + 1) != NumElements) {
        auto WorkingReg = TempMemReg;
        TempMemReg = TMP2;
        add(ARMEmitter::Size::i64Bit, TempMemReg, WorkingReg, IR::OpSizeToSize(IROp->ElementSize));
      }
    }

    if (NeedsTempDst) {
      mov(Dst.Q(), TempDst.Q());
    }
  }
}

DEF_OP(VLoadVectorMaskedPair) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorMaskedPair>();
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "VLoadVectorMaskedPair expects 128-bit pair halves");
  LOGMAN_THROW_A_FMT(IROp->ElementSize == IR::OpSize::i32Bit || IROp->ElementSize == IR::OpSize::i64Bit, "VLoadVectorMaskedPair only "
                                                                                                         "supports 32/64-bit elements");

  const auto Dst1 = GetVReg(Op->OutValue1);
  const auto Dst2 = GetVReg(Op->OutValue2);
  const auto Mask1 = GetVReg(Op->Mask1);
  const auto Mask2 = GetVReg(Op->Mask2);
  const auto MemReg = GetReg(Op->Addr);

  auto& Stub = AddOpStub(&Arm64JITCore::EmitVLoadVectorMaskedPairStub, IROp, Node);
  if (IROp->ElementSize == IR::OpSize::i32Bit) {
    // Signed max across all 8 i32 mask lanes is negative iff all 8 sign bits are 1.
    smax(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), Mask1.Q(), Mask2.Q());
    smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP1.Q());
  } else {
    // Keep the packed i64 mask in VTMP2 for the partial-load path.
    uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), Mask1.Q(), Mask2.Q());
    smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP2.Q());
  }
  fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
  tbz_OrRestart(TMP1, 31, &Stub.ColdLabel);

  const auto [LoadDst1, LoadDst2] = MaskedPairLoadTargets(Op, Dst1, Dst2);
  LoadVectorPair(LoadDst1, LoadDst2, MemReg, 0);
  if (LoadDst1 != Dst1) {
    mov(Dst1.Q(), LoadDst1.Q());
  }
  if (LoadDst2 != Dst2) {
    mov(Dst2.Q(), LoadDst2.Q());
  }
  BindOrRestart(&Stub.ResumeLabel);
}

DEF_OP(VStoreVectorMasked) {
  const auto Op = IROp->C<IR::IROp_VStoreVectorMasked>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  const auto SubRegSize = ConvertSubRegSize8(IROp);

  const auto CMPPredicate = ARMEmitter::PReg::p0;
  const auto GoverningPredicate = Is256Bit ? PRED_TMP_32B : PRED_TMP_16B;

  const auto RegData = GetVReg(Op->Data);
  const auto MaskReg = GetVReg(Op->Mask);
  const auto MemReg = GetReg(Op->Addr);
  if (HostSupportsSVE128 || HostSupportsSVE256) {
    const auto MemDst = GenerateSVEMemOperand(IROp->ElementSize, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);

    // Check if the sign bit is set for the given element size.
    cmplt(SubRegSize, CMPPredicate, GoverningPredicate.Zeroing(), MaskReg.Z(), 0);

    switch (IROp->ElementSize) {
    case IR::OpSize::i8Bit: {
      st1b<ARMEmitter::SubRegSize::i8Bit>(RegData.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    case IR::OpSize::i16Bit: {
      st1h<ARMEmitter::SubRegSize::i16Bit>(RegData.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    case IR::OpSize::i32Bit: {
      st1w<ARMEmitter::SubRegSize::i32Bit>(RegData.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    case IR::OpSize::i64Bit: {
      st1d(RegData.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    default: break;
    }
  } else if (IROp->ElementSize == IR::OpSize::i32Bit || IROp->ElementSize == IR::OpSize::i64Bit) {
    LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Only supports 128-bit without SVE256");

    uint64_t Const = 0;
    if (!Op->Offset.IsInvalid()) {
      const bool IsConst = IsInlineConstant(Op->Offset, &Const);
      LOGMAN_THROW_A_FMT(IsConst, "Complex addressing requested and not supported!");
    }

    auto& Stub = AddOpStub(&Arm64JITCore::EmitVStoreVectorMaskedStub, IROp, Node);
    if (IROp->ElementSize == IR::OpSize::i32Bit) {
      smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), MaskReg.Q());
      fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
      tbz_OrRestart(TMP1, 31, &Stub.ColdLabel);
    } else {
      uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
      and_(ARMEmitter::Size::i64Bit, TMP1, TMP3, TMP3, ARMEmitter::ShiftType::LSR, 32);
      tbz_OrRestart(TMP1, 31, &Stub.ColdLabel);
    }

    // All-ones fast path: single 128-bit vector store.
    EmitQWordConstMem(*this, RegData, MemReg, Const, TMP2, /*IsStore=*/true);
    BindOrRestart(&Stub.ResumeLabel);
  } else {
    const auto PerformMove = [this](IR::OpSize ElementSize, const ARMEmitter::Register Dst, const ARMEmitter::VRegister Vector, int index) {
      switch (ElementSize) {
      case IR::OpSize::i8Bit: umov<ARMEmitter::SubRegSize::i8Bit>(Dst, Vector, index); break;
      case IR::OpSize::i16Bit: umov<ARMEmitter::SubRegSize::i16Bit>(Dst, Vector, index); break;
      case IR::OpSize::i32Bit: umov<ARMEmitter::SubRegSize::i32Bit>(Dst, Vector, index); break;
      case IR::OpSize::i64Bit: umov<ARMEmitter::SubRegSize::i64Bit>(Dst, Vector, index); break;
      default: LOGMAN_MSG_A_FMT("Unhandled ExtractElementSize: {}", ElementSize); break;
      }
    };

    LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i128Bit, "Only supports 128-bit without SVE256");
    size_t NumElements = IR::NumElements(IROp->Size, IROp->ElementSize);
    auto WorkingReg = TMP1;
    auto TempMemReg = MemReg;

    uint64_t Const {};
    if (Op->Offset.IsInvalid()) {
      // Intentional no-op.
    } else if (IsInlineConstant(Op->Offset, &Const)) {
      if (Const != 0) {
        TempMemReg = TMP2;
        EmitAddConst64(*this, TMP2, MemReg, Const, TMP2);
      }
    } else {
      LOGMAN_MSG_A_FMT("Complex addressing requested and not supported!");
    }

    const uint64_t ElementSizeInBits = IR::OpSizeAsBits(IROp->ElementSize);
    for (size_t i = 0; i < NumElements; ++i) {
      ARMEmitter::ForwardLabel Skip {};
      PerformMove(IROp->ElementSize, WorkingReg, MaskReg, i);
      (void)tbz(WorkingReg, ElementSizeInBits - 1, &Skip);
      switch (IROp->ElementSize) {
      case IR::OpSize::i8Bit: st1<ARMEmitter::SubRegSize::i8Bit>(RegData.Q(), i, TempMemReg); break;
      case IR::OpSize::i16Bit: st1<ARMEmitter::SubRegSize::i16Bit>(RegData.Q(), i, TempMemReg); break;
      case IR::OpSize::i128Bit: str(RegData.Q(), TempMemReg, 0); break;
      default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, IROp->ElementSize); return;
      }

      (void)Bind(&Skip);

      if ((i + 1) != NumElements) {
        auto WorkingReg = TempMemReg;
        TempMemReg = TMP2;
        add(ARMEmitter::Size::i64Bit, TempMemReg, WorkingReg, IR::OpSizeToSize(IROp->ElementSize));
      }
    }
  }
}

DEF_OP(VStoreVectorMaskedPair) {
  const auto Op = IROp->C<IR::IROp_VStoreVectorMaskedPair>();
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "VStoreVectorMaskedPair expects 128-bit pair halves");
  LOGMAN_THROW_A_FMT(IROp->ElementSize == IR::OpSize::i32Bit || IROp->ElementSize == IR::OpSize::i64Bit, "VStoreVectorMaskedPair only "
                                                                                                         "supports 32/64-bit elements");

  const auto Data1 = GetVReg(Op->Data1);
  const auto Data2 = GetVReg(Op->Data2);
  const auto Mask1 = GetVReg(Op->Mask1);
  const auto Mask2 = GetVReg(Op->Mask2);
  const auto MemReg = GetReg(Op->Addr);

  auto& Stub = AddOpStub(&Arm64JITCore::EmitVStoreVectorMaskedPairStub, IROp, Node);
  if (IROp->ElementSize == IR::OpSize::i32Bit) {
    smax(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), Mask1.Q(), Mask2.Q());
    smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP1.Q());
  } else {
    uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), Mask1.Q(), Mask2.Q());
    smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP2.Q());
  }
  fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
  tbz_OrRestart(TMP1, 31, &Stub.ColdLabel);

  // All-ones fast path: single 256-bit vector pair store preserving ascending x86-TSO visibility.
  stp<ARMEmitter::IndexType::OFFSET>(Data1.Q(), Data2.Q(), MemReg, 0);
  BindOrRestart(&Stub.ResumeLabel);
}

namespace {
  ARMEmitter::ExtendedMemOperand GatherAddress(Arm64Emitter& Emit, IR::OpSize ElementSize, std::optional<ARMEmitter::Register> BaseAddr,
                                               ARMEmitter::Register IdxReg, IR::OpSize VectorIndexSize, uint8_t OffsetScale, IR::OpSize AddrSize) {
    const uint32_t Shift = FEXCore::ilog2(OffsetScale);
    const size_t ElemBytes = IR::OpSizeToSize(ElementSize);

    // SXTW uses the low 32 bits, even when IdxReg also holds the next index.
    if (BaseAddr.has_value() && AddrSize == IR::OpSize::i64Bit && (OffsetScale == 1 || OffsetScale == ElemBytes)) {
      const auto ExtType = VectorIndexSize == IR::OpSize::i32Bit ? ARMEmitter::ExtendedType::SXTW : ARMEmitter::ExtendedType::LSL_64;
      return {BaseAddr->X(), IdxReg.X(), ExtType, Shift};
    }

    if (BaseAddr.has_value()) {
      const auto AddSize = AddrSize == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
      if (VectorIndexSize == IR::OpSize::i32Bit) {
        Emit.add(AddSize, IdxReg, *BaseAddr, IdxReg, ARMEmitter::ExtendedType::SXTW, Shift);
      } else {
        Emit.add(AddSize, IdxReg, *BaseAddr, IdxReg, ARMEmitter::ShiftType::LSL, Shift);
      }
    } else {
      if (AddrSize == IR::OpSize::i32Bit) {
        Emit.lsl(ARMEmitter::Size::i32Bit, IdxReg, IdxReg, Shift);
      } else if (VectorIndexSize == IR::OpSize::i32Bit) {
        Emit.sbfiz(ARMEmitter::Size::i64Bit, IdxReg, IdxReg, Shift, 32);
      } else if (Shift != 0) {
        Emit.lsl(ARMEmitter::Size::i64Bit, IdxReg, IdxReg, Shift);
      }
    }

    return {IdxReg.X(), ARMEmitter::IndexType::OFFSET};
  }

  // All four lanes are active. Consume both index vectors before committing the
  // destination on the last load, so an earlier fault leaves it untouched.
  void EmitGather4x32(Arm64Emitter& Emit, ARMEmitter::VRegister Dst, std::optional<ARMEmitter::Register> BaseAddr, ARMEmitter::VRegister IndexLow,
                      std::optional<ARMEmitter::VRegister> IndexHigh, IR::OpSize IndexSize, uint8_t Scale, IR::OpSize AddrSize) {
    LOGMAN_THROW_A_FMT(Dst != VTMP1 && Dst != VTMP2, "EmitGather4x32 requires Dst distinct from VTMP1/VTMP2");
    const auto Address = [&](ARMEmitter::Register Idx) {
      return GatherAddress(Emit, IR::OpSize::i32Bit, BaseAddr, Idx, IndexSize, Scale, AddrSize);
    };
    Emit.fmov(ARMEmitter::Size::i64Bit, TMP1.R(), IndexLow.D());
    if (IndexSize == IR::OpSize::i32Bit) {
      Emit.fmov(ARMEmitter::Size::i64Bit, TMP3.R(), IndexLow, true);
      Emit.lsr(ARMEmitter::Size::i64Bit, TMP2, TMP1, 32);
    } else {
      Emit.fmov(ARMEmitter::Size::i64Bit, TMP2.R(), IndexLow, true);
    }
    Emit.ldr(VTMP1.S(), Address(TMP1));
    Emit.ldr(VTMP2.S(), Address(TMP2));
    if (IndexSize == IR::OpSize::i32Bit) {
      Emit.lsr(ARMEmitter::Size::i64Bit, TMP1, TMP3, 32);
    } else {
      Emit.fmov(ARMEmitter::Size::i64Bit, TMP1.R(), IndexHigh->D());
      Emit.fmov(ARMEmitter::Size::i64Bit, TMP2.R(), *IndexHigh, true);
    }
    Emit.zip1(ARMEmitter::SubRegSize::i32Bit, VTMP1.D(), VTMP1.D(), VTMP2.D());
    Emit.ldr(VTMP2.S(), Address(IndexSize == IR::OpSize::i32Bit ? TMP3 : TMP1));
    Emit.ldr(Dst.S(), Address(IndexSize == IR::OpSize::i32Bit ? TMP1 : TMP2));
    Emit.zip1(ARMEmitter::SubRegSize::i32Bit, Dst.D(), VTMP2.D(), Dst.D());
    Emit.zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VTMP1.Q(), Dst.Q());
  }

} // namespace

void Arm64JITCore::EmitGatherLoadScalar(IR::OpSize ElementSize, ARMEmitter::Register DestReg, std::optional<ARMEmitter::Register> BaseAddr,
                                        ARMEmitter::Register IdxReg, IR::OpSize VectorIndexSize, uint8_t OffsetScale, IR::OpSize AddrSize) {
  const auto Address = GatherAddress(*this, ElementSize, BaseAddr, IdxReg, VectorIndexSize, OffsetScale, AddrSize);
  if (ElementSize == IR::OpSize::i32Bit) {
    ldr(DestReg.W(), Address);
  } else {
    ldr(DestReg.X(), Address);
  }
}

void Arm64JITCore::EmitGather128Fast(IR::OpSize ElementSize, ARMEmitter::VRegister Dst, std::optional<ARMEmitter::Register> BaseAddr,
                                     ARMEmitter::VRegister VectorIndexLow, std::optional<ARMEmitter::VRegister> VectorIndexHigh,
                                     IR::OpSize VectorIndexSize, size_t IndexElementOffsetStart, uint8_t OffsetScale, IR::OpSize AddrSize,
                                     size_t NumDataElements) {
  if (NumDataElements == 4) {
    // A fully active half inside a partial gather may still have the other
    // half's mask in VTMP2 or staged data in VTMP1. Use only GPR scratch.
    if (VectorIndexSize == IR::OpSize::i32Bit) {
      // Halve SIMD->GPR crossings: 2x 64-bit fmov + 2x lsr #32 instead of 4x smov.
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexLow.D());
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VectorIndexLow, true);
      lsr(ARMEmitter::Size::i64Bit, TMP2, TMP1, 32);
      lsr(ARMEmitter::Size::i64Bit, TMP4, TMP3, 32);
    } else {
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexLow.D());
      fmov(ARMEmitter::Size::i64Bit, TMP2.R(), VectorIndexLow, true);
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VectorIndexHigh->D());
      fmov(ARMEmitter::Size::i64Bit, TMP4.R(), *VectorIndexHigh, true);
    }

    EmitGatherLoadScalar(IR::OpSize::i32Bit, TMP1, BaseAddr, TMP1, VectorIndexSize, OffsetScale, AddrSize);
    EmitGatherLoadScalar(IR::OpSize::i32Bit, TMP2, BaseAddr, TMP2, VectorIndexSize, OffsetScale, AddrSize);
    EmitGatherLoadScalar(IR::OpSize::i32Bit, TMP3, BaseAddr, TMP3, VectorIndexSize, OffsetScale, AddrSize);
    EmitGatherLoadScalar(IR::OpSize::i32Bit, TMP4, BaseAddr, TMP4, VectorIndexSize, OffsetScale, AddrSize);

    // Pack 4x32-bit results into 2x64-bit GPRs -> only 2 GPR->SIMD transfers into Dst.
    bfi(ARMEmitter::Size::i64Bit, TMP1, TMP2, 32, 32);
    bfi(ARMEmitter::Size::i64Bit, TMP3, TMP4, 32, 32);
    fmov(ARMEmitter::Size::i64Bit, Dst.D(), TMP1.R());
    fmov(ARMEmitter::Size::i64Bit, Dst, TMP3.R(), true);
  } else {
    // 2 elements: either 2 x i64 (vpgatherdq/vpgatherqq) or 2 x i32 (128-bit vpgatherqd/vgatherqps).
    if (VectorIndexSize == IR::OpSize::i32Bit) {
      // Single 64-bit SIMD->GPR transfer fetches both 32-bit indices (IndexElementOffsetStart is 0 or 2).
      const bool UpperHalf = IndexElementOffsetStart >= 2;
      if (UpperHalf) {
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexLow, true);
      } else {
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexLow.D());
      }
      lsr(ARMEmitter::Size::i64Bit, TMP2, TMP1, 32);
    } else {
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexLow.D());
      fmov(ARMEmitter::Size::i64Bit, TMP2.R(), VectorIndexLow, true);
    }

    if (Dst != VTMP2) {
      // The first lane stays in scratch until the final load succeeds. A
      // 64-bit ZIP1 also clears the upper half for 128-bit VGATHERQPS.
      const auto Address = [&](ARMEmitter::Register Idx) {
        return GatherAddress(*this, ElementSize, BaseAddr, Idx, VectorIndexSize, OffsetScale, AddrSize);
      };
      if (ElementSize == IR::OpSize::i64Bit) {
        ldr(VTMP2.D(), Address(TMP1));
        ldr(Dst.D(), Address(TMP2));
        zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), VTMP2.Q(), Dst.Q());
      } else {
        ldr(VTMP2.S(), Address(TMP1));
        ldr(Dst.S(), Address(TMP2));
        zip1(ARMEmitter::SubRegSize::i32Bit, Dst.D(), VTMP2.D(), Dst.D());
      }
      return;
    }

    EmitGatherLoadScalar(ElementSize, TMP1, BaseAddr, TMP1, VectorIndexSize, OffsetScale, AddrSize);
    EmitGatherLoadScalar(ElementSize, TMP2, BaseAddr, TMP2, VectorIndexSize, OffsetScale, AddrSize);

    if (ElementSize == IR::OpSize::i64Bit) {
      fmov(ARMEmitter::Size::i64Bit, Dst.D(), TMP1.R());
      fmov(ARMEmitter::Size::i64Bit, Dst, TMP2.R(), true);
    } else {
      // 2 x i32 into lower 64 bits (upper 64 bits zeroed by scalar fmov).
      bfi(ARMEmitter::Size::i64Bit, TMP1, TMP2, 32, 32);
      fmov(ARMEmitter::Size::i64Bit, Dst.D(), TMP1.R());
    }
  }
}

void Arm64JITCore::EmitGather128Cold(
  IR::OpSize ElementSize, ARMEmitter::VRegister Dst, bool DstIsFixed, ARMEmitter::VRegister IncomingDst,
  std::optional<ARMEmitter::Register> BaseAddr, ARMEmitter::VRegister VectorIndexLow, std::optional<ARMEmitter::VRegister> VectorIndexHigh,
  ARMEmitter::VRegister MaskReg, IR::OpSize VectorIndexSize, size_t IndexElementOffsetStart, uint8_t OffsetScale, IR::OpSize AddrSize,
  size_t NumDataElements, bool MaskPrepackedInTMP3, bool CheckHalfAllOnes, bool ZeroUpper64, bool Use3VRegAllOnes) {
  if (!MaskPrepackedInTMP3) {
    // Pack lane sign bits into TMP3 using VTMP2 (safe even when Dst == VTMP2 because VTMP2 is
    // overwritten only after TMP3 is populated, leaving VTMP1 intact across paired 256-bit halves).
    if (NumDataElements == 4) {
      // Lane i sign bit sits at bit (16 * i + 15) in TMP3.
      uzp2(ARMEmitter::SubRegSize::i16Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
    } else if (ElementSize == IR::OpSize::i64Bit) {
      // Lane 0 sign bit sits at bit 31, lane 1 sign bit sits at bit 63 in TMP3.
      uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), MaskReg.Q(), MaskReg.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
    } else {
      // 2 x i32 (128-bit QPS): lane 0 sign bit at bit 31, lane 1 sign bit at bit 63.
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), MaskReg.D());
    }
  }

  const uint64_t SignMask = (NumDataElements == 4) ? 0x8000'8000'8000'8000ULL : 0x8000'0000'8000'0000ULL;
  ARMEmitter::ForwardLabel GatherDone {};
  ARMEmitter::ForwardLabel HasActiveLane {};
  and_(ARMEmitter::Size::i64Bit, TMP1, TMP3, SignMask);
  // All-zeroes fast path: preserve IncomingDst with zero memory accesses.
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &HasActiveLane);
  if (ZeroUpper64) {
    // 128-bit VGATHERQPS/VPGATHERQD always zeroes bits [127:64].
    mov(Dst.D(), IncomingDst.D());
  } else if (Dst != IncomingDst) {
    mov(Dst.Q(), IncomingDst.Q());
  }
  (void)b(&GatherDone);
  (void)Bind(&HasActiveLane);

  if (CheckHalfAllOnes) {
    // Per-half all-ones fast path for 256-bit partial masks (e.g. loop tails with >= 4 active lanes).
    ARMEmitter::ForwardLabel NotAllOnes {};
    eor(ARMEmitter::Size::i64Bit, TMP2, TMP1, SignMask);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &NotAllOnes);
    if (Use3VRegAllOnes && NumDataElements == 4 && Dst != VTMP1 && Dst != VTMP2) {
      EmitGather4x32(*this, Dst, BaseAddr, VectorIndexLow, VectorIndexHigh, VectorIndexSize, OffsetScale, AddrSize);
    } else {
      EmitGather128Fast(ElementSize, Dst, BaseAddr, VectorIndexLow, VectorIndexHigh, VectorIndexSize, IndexElementOffsetStart, OffsetScale,
                        AddrSize, NumDataElements);
    }
    (void)b(&GatherDone);
    (void)Bind(&NotAllOnes);
  }

  // Preserve architectural SRA destinations untouched if an active lane faults, and avoid
  // clobbering live Mask/Index inputs while iterating over remaining lanes.
  const bool NeedsDestTmp = DstIsFixed || (!MaskPrepackedInTMP3 && Dst == MaskReg) || Dst == VectorIndexLow ||
                            (VectorIndexHigh.has_value() && Dst == *VectorIndexHigh);
  const auto ResultReg = NeedsDestTmp ? VTMP1 : Dst;
  if (ZeroUpper64) {
    mov(ResultReg.D(), IncomingDst.D());
  } else if (ResultReg != IncomingDst) {
    mov(ResultReg.Q(), IncomingDst.Q());
  }

  for (size_t i = 0, IndexElement = IndexElementOffsetStart; i < NumDataElements; ++i, ++IndexElement) {
    ARMEmitter::ForwardLabel Skip {};
    const uint32_t SignBit = (NumDataElements == 4) ? (16 * i + 15) : (32 * i + 31);
    (void)tbz(TMP3, SignBit, &Skip);

    if (VectorIndexSize == IR::OpSize::i32Bit) {
      umov<ARMEmitter::SubRegSize::i32Bit>(TMP1, VectorIndexLow, IndexElement);
    } else if (IndexElement >= 2) {
      if (IndexElement == 2) {
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexHigh->D());
      } else {
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), *VectorIndexHigh, true);
      }
    } else if (IndexElement == 0) {
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexLow.D());
    } else {
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VectorIndexLow, true);
    }

    EmitGatherLoadScalar(ElementSize, TMP1, BaseAddr, TMP1, VectorIndexSize, OffsetScale, AddrSize);

    if (ElementSize == IR::OpSize::i32Bit) {
      ins(ARMEmitter::SubRegSize::i32Bit, ResultReg, i, TMP1.R());
    } else if (i == 0) {
      ins(ARMEmitter::SubRegSize::i64Bit, ResultReg, 0, TMP1.R());
    } else {
      fmov(ARMEmitter::Size::i64Bit, ResultReg, TMP1.R(), true);
    }

    (void)Bind(&Skip);
  }

  if (NeedsDestTmp) {
    mov(Dst.Q(), ResultReg.Q());
  }
  (void)Bind(&GatherDone);
}

void Arm64JITCore::EmitVLoadVectorGatherMaskedStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorGatherMasked>();
  const auto Dst = GetVReg(Node);
  const bool DstIsFixed = IR::PhysicalRegister(Node).AsRegClass() == IR::RegClass::FPRFixed;
  const auto IncomingDst = GetVReg(Op->Incoming);
  const auto MaskReg = GetVReg(Op->Mask);
  std::optional<ARMEmitter::Register> BaseAddr = !Op->AddrBase.IsInvalid() ? std::make_optional(GetReg(Op->AddrBase)) : std::nullopt;
  const auto VectorIndexLow = GetVReg(Op->VectorIndexLow);
  std::optional<ARMEmitter::VRegister> VectorIndexHigh =
    !Op->VectorIndexHigh.IsInvalid() ? std::make_optional(GetVReg(Op->VectorIndexHigh)) : std::nullopt;

  const size_t NumAddrElements = (VectorIndexHigh.has_value() ? 32 : 16) / IR::OpSizeToSize(Op->VectorIndexElementSize);
  const size_t NumDataElements = std::min<size_t>(16 / IR::OpSizeToSize(IROp->ElementSize), NumAddrElements);
  const bool MaskPrepacked = NumDataElements == 2;
  const bool ZeroUpper64 = NumDataElements == 2 && IROp->ElementSize == IR::OpSize::i32Bit;

  EmitGather128Cold(IROp->ElementSize, Dst, DstIsFixed, IncomingDst, BaseAddr, VectorIndexLow, VectorIndexHigh, MaskReg,
                    Op->VectorIndexElementSize, Op->IndexElementOffsetStart, Op->OffsetScale, Op->AddrSize, NumDataElements, MaskPrepacked,
                    /*CheckHalfAllOnes=*/false, ZeroUpper64);
}

void Arm64JITCore::EmitVLoadVectorGatherMaskedPairStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorGatherMaskedPair>();
  const auto ElementSize = IROp->ElementSize;
  const auto VectorIndexSize = Op->VectorIndexElementSize;
  const auto Dst1 = GetVReg(Op->OutValue1);
  const auto Dst2 = GetVReg(Op->OutValue2);
  const auto Incoming1 = GetVReg(Op->Incoming1);
  const auto Incoming2 = GetVReg(Op->Incoming2);
  const auto Mask1 = GetVReg(Op->Mask1);
  const auto Mask2 = GetVReg(Op->Mask2);
  std::optional<ARMEmitter::Register> BaseAddr = !Op->AddrBase.IsInvalid() ? std::make_optional(GetReg(Op->AddrBase)) : std::nullopt;
  const auto VectorIndexLow = GetVReg(Op->VectorIndexLow);
  std::optional<ARMEmitter::VRegister> VectorIndexHigh =
    !Op->VectorIndexHigh.IsInvalid() ? std::make_optional(GetVReg(Op->VectorIndexHigh)) : std::nullopt;

  const size_t NumDataElements = 16 / IR::OpSizeToSize(ElementSize);
  const bool SplitLowIndex = VectorIndexSize == IR::OpSize::i32Bit && ElementSize == IR::OpSize::i64Bit;
  LOGMAN_THROW_A_FMT(SplitLowIndex || VectorIndexHigh.has_value(), "VLoadVectorGatherMaskedPair requires VectorIndexHigh");
  const auto Half1IndexLow = SplitLowIndex ? VectorIndexLow : *VectorIndexHigh;
  const size_t Half1IndexOffset = SplitLowIndex ? 2 : 0;

  // Stage Half 0 into VTMP1 only when Dst1 is architectural (FPRFixed, so a Half 1 fault leaves
  // it untouched) or aliases Half 0/Half 1 inputs or Dst2. Half 1 runs after Half 0 completes, so
  // it can write directly into Dst2 unless Dst2 is architectural or aliases Dst1/Half1IndexLow.
  const bool Dst1IsFixed = IR::PhysicalRegister(Op->OutValue1).AsRegClass() == IR::RegClass::FPRFixed;
  const bool Dst2IsFixed = IR::PhysicalRegister(Op->OutValue2).AsRegClass() == IR::RegClass::FPRFixed;
  const bool Stage1Needed = Dst1IsFixed || Dst1 == Dst2 || Dst1 == Incoming2 || Dst1 == VectorIndexLow || Dst1 == Half1IndexLow;
  const bool Stage2Needed = Dst2IsFixed || Dst2 == Dst1 || Dst2 == Half1IndexLow;
  const auto Stage1 = Stage1Needed ? VTMP1 : Dst1;
  const auto Stage2 = Stage2Needed ? VTMP2 : Dst2;

  const auto EmitAllZeroPairCopy = [&]() {
    if (Dst1 == Incoming2 && Dst2 == Incoming1) {
      if (Dst1 != Dst2) {
        mov(VTMP1.Q(), Incoming1.Q());
        mov(Dst2.Q(), Incoming2.Q());
        mov(Dst1.Q(), VTMP1.Q());
      }
    } else if (Dst1 == Incoming2) {
      if (Dst2 != Incoming2) {
        mov(Dst2.Q(), Incoming2.Q());
      }
      if (Dst1 != Incoming1) {
        mov(Dst1.Q(), Incoming1.Q());
      }
    } else {
      if (Dst1 != Incoming1) {
        mov(Dst1.Q(), Incoming1.Q());
      }
      if (Dst2 != Incoming2) {
        mov(Dst2.Q(), Incoming2.Q());
      }
    }
  };

  ARMEmitter::ForwardLabel AllZero {};

  if (ElementSize == IR::OpSize::i64Bit) {
    // Inline VLoadVectorGatherMaskedPair already packed upper 32 bits of all 4 i64 mask lanes
    // into VTMP2 via uzp2(i32Bit, VTMP2, Mask1, Mask2): D[0] = Half 0, D[1] = Half 1.
    constexpr uint64_t SignMask = 0x8000'0000'8000'0000ULL;
    fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
    fmov(ARMEmitter::Size::i64Bit, TMP4.R(), VTMP2, true);
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP3, TMP4);
    and_(ARMEmitter::Size::i64Bit, TMP1, TMP1, SignMask);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &AllZero);

    // Mixed 4-lane scalar gather with zero per-half all-ones checks and zero redundant uzp2s.
    // Initialize Stage1 before Half 0 and Stage2 after Half 0 so Dst2 == VectorIndexLow is safe.
    if (Stage1 != Incoming1) {
      mov(Stage1.Q(), Incoming1.Q());
    }

    auto EmitI64Lane = [&](ARMEmitter::XRegister MaskGPR, uint32_t SignBit, ARMEmitter::XRegister ScratchGPR, ARMEmitter::VRegister IdxVec,
                           size_t IdxElem, ARMEmitter::VRegister OutVec, size_t OutLane) {
      ARMEmitter::ForwardLabel Skip {};
      (void)tbz(MaskGPR, SignBit, &Skip);
      if (VectorIndexSize == IR::OpSize::i32Bit) {
        umov<ARMEmitter::SubRegSize::i32Bit>(ScratchGPR, IdxVec, IdxElem);
      } else if (IdxElem == 0) {
        fmov(ARMEmitter::Size::i64Bit, ScratchGPR.R(), IdxVec.D());
      } else {
        fmov(ARMEmitter::Size::i64Bit, ScratchGPR.R(), IdxVec, true);
      }
      EmitGatherLoadScalar(IR::OpSize::i64Bit, ScratchGPR, BaseAddr, ScratchGPR, VectorIndexSize, Op->OffsetScale, Op->AddrSize);
      if (OutLane == 0) {
        ins(ARMEmitter::SubRegSize::i64Bit, OutVec, 0, ScratchGPR.R());
      } else {
        fmov(ARMEmitter::Size::i64Bit, OutVec, ScratchGPR.R(), true);
      }
      (void)Bind(&Skip);
    };

    EmitI64Lane(TMP3, 31, TMP1, VectorIndexLow, 0, Stage1, 0);
    EmitI64Lane(TMP3, 63, TMP1, VectorIndexLow, 1, Stage1, 1);

    if (Stage2 != Incoming2) {
      mov(Stage2.Q(), Incoming2.Q());
    }

    EmitI64Lane(TMP4, 31, TMP2, Half1IndexLow, Half1IndexOffset, Stage2, 0);
    EmitI64Lane(TMP4, 63, TMP2, Half1IndexLow, Half1IndexOffset + 1, Stage2, 1);
  } else {
    // Pack all 8 i32 lane sign bits across both halves in one uzp2 into VTMP2:
    // D[0] = Half 0 (bits 15, 31, 47, 63), D[1] = Half 1 (bits 15, 31, 47, 63).
    constexpr uint64_t SignMask = 0x8000'8000'8000'8000ULL;
    uzp2(ARMEmitter::SubRegSize::i16Bit, VTMP2.Q(), Mask1.Q(), Mask2.Q());
    fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
    fmov(ARMEmitter::Size::i64Bit, TMP4.R(), VTMP2, true);
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP3, TMP4);
    and_(ARMEmitter::Size::i64Bit, TMP1, TMP1, SignMask);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &AllZero);

    // Half 0 uses prepacked TMP3 and never touches VTMP2, preserving VTMP2.D[1] for Half 1.
    EmitGather128Cold(ElementSize, Stage1, /*DstIsFixed=*/false, Incoming1, BaseAddr, VectorIndexLow, std::nullopt, Mask1, VectorIndexSize,
                      0, Op->OffsetScale, Op->AddrSize, NumDataElements, /*MaskPrepackedInTMP3=*/true, /*CheckHalfAllOnes=*/true,
                      /*ZeroUpper64=*/false);
    // Extract Half 1's prepacked mask before Stage2 (which may be VTMP2) is written.
    fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2, true);
    EmitGather128Cold(ElementSize, Stage2, /*DstIsFixed=*/false, Incoming2, BaseAddr, Half1IndexLow, std::nullopt, Mask2, VectorIndexSize,
                      Half1IndexOffset, Op->OffsetScale, Op->AddrSize, NumDataElements, /*MaskPrepackedInTMP3=*/true,
                      /*CheckHalfAllOnes=*/true, /*ZeroUpper64=*/false, /*Use3VRegAllOnes=*/!Stage1Needed && !Stage2Needed);
  }

  if (Stage1Needed) {
    mov(Dst1.Q(), VTMP1.Q());
  }
  if (Stage2Needed) {
    mov(Dst2.Q(), VTMP2.Q());
  }
  b_OrRestart(&CurrentOpStub->ResumeLabel);

  (void)Bind(&AllZero);
  EmitAllZeroPairCopy();
}

void Arm64JITCore::EmitVLoadVectorGatherMaskedQPSStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorGatherMaskedQPS>();
  const auto Dst = GetVReg(Node);
  const bool DstIsFixed = IR::PhysicalRegister(Node).AsRegClass() == IR::RegClass::FPRFixed;
  const auto IncomingDst = GetVReg(Op->Incoming);
  const auto MaskReg = GetVReg(Op->MaskReg);
  std::optional<ARMEmitter::Register> BaseAddr = !Op->AddrBase.IsInvalid() ? std::make_optional(GetReg(Op->AddrBase)) : std::nullopt;
  const auto VectorIndexLow = GetVReg(Op->VectorIndexLow);
  std::optional<ARMEmitter::VRegister> VectorIndexHigh =
    !Op->VectorIndexHigh.IsInvalid() ? std::make_optional(GetVReg(Op->VectorIndexHigh)) : std::nullopt;

  const size_t NumDataElements = VectorIndexHigh.has_value() ? 4 : 2;
  const bool MaskPrepacked = NumDataElements == 2;
  const bool ZeroUpper64 = !VectorIndexHigh.has_value();

  EmitGather128Cold(IR::OpSize::i32Bit, Dst, DstIsFixed, IncomingDst, BaseAddr, VectorIndexLow, VectorIndexHigh, MaskReg, IR::OpSize::i64Bit,
                    0, Op->OffsetScale, Op->AddrSize, NumDataElements, MaskPrepacked, /*CheckHalfAllOnes=*/false, ZeroUpper64);
}

void Arm64JITCore::Emulate128BitGather(IR::OpSize Size, IR::OpSize ElementSize, ARMEmitter::VRegister Dst,
                                       std::optional<ARMEmitter::VRegister> IncomingDst, std::optional<ARMEmitter::Register> BaseAddr,
                                       ARMEmitter::VRegister VectorIndexLow, std::optional<ARMEmitter::VRegister> VectorIndexHigh,
                                       std::optional<ARMEmitter::VRegister> MaskReg, IR::OpSize VectorIndexSize, size_t DataElementOffsetStart,
                                       size_t IndexElementOffsetStart, uint8_t OffsetScale, IR::OpSize AddrSize, bool MaskAllOnes) {
  LOGMAN_THROW_A_FMT(ElementSize >= IR::OpSize::i8Bit && ElementSize <= IR::OpSize::i64Bit, "Invalid element size");
  LOGMAN_THROW_A_FMT(MaskAllOnes || MaskReg.has_value(), "Emulate128BitGather requires MaskReg when !MaskAllOnes");

  const auto PerformSMove = [this](IR::OpSize ElementSize, const ARMEmitter::Register Dst, const ARMEmitter::VRegister Vector, int index) {
    switch (ElementSize) {
    case IR::OpSize::i8Bit: smov<ARMEmitter::SubRegSize::i8Bit>(Dst.X(), Vector, index); break;
    case IR::OpSize::i16Bit: smov<ARMEmitter::SubRegSize::i16Bit>(Dst.X(), Vector, index); break;
    case IR::OpSize::i32Bit: smov<ARMEmitter::SubRegSize::i32Bit>(Dst.X(), Vector, index); break;
    case IR::OpSize::i64Bit: umov<ARMEmitter::SubRegSize::i64Bit>(Dst.X(), Vector, index); break;
    default: LOGMAN_MSG_A_FMT("Unhandled ExtractElementSize: {}", ElementSize); break;
    }
  };

  const auto PerformMove = [this](IR::OpSize ElementSize, const ARMEmitter::Register Dst, const ARMEmitter::VRegister Vector, int index) {
    switch (ElementSize) {
    case IR::OpSize::i8Bit: umov<ARMEmitter::SubRegSize::i8Bit>(Dst, Vector, index); break;
    case IR::OpSize::i16Bit: umov<ARMEmitter::SubRegSize::i16Bit>(Dst, Vector, index); break;
    case IR::OpSize::i32Bit: umov<ARMEmitter::SubRegSize::i32Bit>(Dst, Vector, index); break;
    case IR::OpSize::i64Bit: umov<ARMEmitter::SubRegSize::i64Bit>(Dst, Vector, index); break;
    default: LOGMAN_MSG_A_FMT("Unhandled ExtractElementSize: {}", ElementSize); break;
    }
  };

  const bool NeedsDestTmp = (!MaskAllOnes && MaskReg.has_value() && Dst == *MaskReg) || Dst == VectorIndexLow ||
                            (VectorIndexHigh.has_value() && Dst == *VectorIndexHigh);

  size_t NumAddrElements = (VectorIndexHigh.has_value() ? 32 : 16) / IR::OpSizeToSize(VectorIndexSize);
  size_t NumDataElements = std::min<size_t>(IR::OpSizeToSize(Size) / IR::OpSizeToSize(ElementSize), NumAddrElements);

  size_t IndexElementsSizeBytes = NumAddrElements * IR::OpSizeToSize(VectorIndexSize);
  if (IndexElementsSizeBytes > 16) {
    LOGMAN_THROW_A_FMT(VectorIndexHigh.has_value(), "Need High vector index register!");
  }

  auto ResultReg = NeedsDestTmp ? VTMP1 : Dst;
  auto WorkingReg = TMP1;
  auto TempMemReg = TMP2;
  const uint64_t ElementSizeInBits = IR::OpSizeToSize(ElementSize) * 8;
  const bool ZeroUpper64 = DataElementOffsetStart == 0 && NumDataElements == 2 && ElementSize == IR::OpSize::i32Bit;

  if (ZeroUpper64) {
    if (!MaskAllOnes && IncomingDst.has_value()) {
      mov(ResultReg.D(), IncomingDst->D());
    } else {
      movi(ARMEmitter::SubRegSize::i64Bit, ResultReg.Q(), 0);
    }
  } else if (IncomingDst.has_value() && (!MaskAllOnes || DataElementOffsetStart != 0) && (ResultReg != *IncomingDst)) {
    mov(ResultReg.Q(), IncomingDst->Q());
  }

  for (size_t i = DataElementOffsetStart, IndexElement = IndexElementOffsetStart; i < NumDataElements; ++i, ++IndexElement) {
    ARMEmitter::ForwardLabel Skip {};
    if (!MaskAllOnes) {
      PerformMove(ElementSize, WorkingReg, *MaskReg, i);
      (void)tbz(WorkingReg, ElementSizeInBits - 1, &Skip);
    }

    if ((IndexElement * IR::OpSizeToSize(VectorIndexSize)) >= 16) {
      PerformSMove(VectorIndexSize, WorkingReg, *VectorIndexHigh, IndexElement - (16 / IR::OpSizeToSize(VectorIndexSize)));
    } else {
      PerformSMove(VectorIndexSize, WorkingReg, VectorIndexLow, IndexElement);
    }

    if (BaseAddr.has_value()) {
      if (VectorIndexSize == IR::OpSize::i32Bit) {
        add(ConvertSize(AddrSize), TempMemReg, *BaseAddr, WorkingReg, ARMEmitter::ExtendedType::SXTW, FEXCore::ilog2(OffsetScale));
      } else {
        add(ConvertSize(AddrSize), TempMemReg, *BaseAddr, WorkingReg, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(OffsetScale));
      }
    } else {
      if (AddrSize == IR::OpSize::i32Bit) {
        lsl(ARMEmitter::Size::i32Bit, TempMemReg, WorkingReg, FEXCore::ilog2(OffsetScale));
      } else if (VectorIndexSize == IR::OpSize::i32Bit) {
        sbfiz(ARMEmitter::Size::i64Bit, TempMemReg, WorkingReg, FEXCore::ilog2(OffsetScale), 32);
      } else {
        lsl(ARMEmitter::Size::i64Bit, TempMemReg, WorkingReg, FEXCore::ilog2(OffsetScale));
      }
    }

    switch (ElementSize) {
    case IR::OpSize::i8Bit: ld1<ARMEmitter::SubRegSize::i8Bit>(ResultReg.Q(), i, TempMemReg); break;
    case IR::OpSize::i16Bit: ld1<ARMEmitter::SubRegSize::i16Bit>(ResultReg.Q(), i, TempMemReg); break;
    case IR::OpSize::i32Bit: ld1<ARMEmitter::SubRegSize::i32Bit>(ResultReg.Q(), i, TempMemReg); break;
    case IR::OpSize::i64Bit: ld1<ARMEmitter::SubRegSize::i64Bit>(ResultReg.Q(), i, TempMemReg); break;
    case IR::OpSize::i128Bit: ldr(ResultReg.Q(), TempMemReg, 0); break;
    default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ElementSize); FEX_UNREACHABLE;
    }

    (void)Bind(&Skip);
  }

  if (NeedsDestTmp) {
    mov(Dst.Q(), ResultReg.Q());
  }
}

DEF_OP(VLoadVectorGatherMasked) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorGatherMasked>();
  const auto OpSize = IROp->Size;

  const auto VectorIndexSize = Op->VectorIndexElementSize;
  const auto OffsetScale = Op->OffsetScale;
  const auto DataElementOffsetStart = Op->DataElementOffsetStart;
  const auto IndexElementOffsetStart = Op->IndexElementOffsetStart;

  ///< This IR operation handles discontiguous masked gather loadstore instructions. Some things to note about its behaviour.
  ///  - VSIB behaviour is mostly entirely exposed in the IR operation directly.
  ///    - Displacement is the only value missing as that can be added directly to AddrBase.
  ///  - VectorIndex{Low,High} contains the index offsets for each element getting loaded.
  ///     - These element sizes are decoupled from the resulting element size. These can be 32-bit or 64-bit.
  ///     - When the element size is 32-bit then the value is zero-extended to the full 64-bit address calculation
  ///     - When loading a 128-bit result with 64-bit VectorIndex Elements, this requires the use of both VectorIndexLow and VectorIndexHigh
  ///     to get enough pointers.
  ///  - When VectorIndexElementSize and OffsetScale matches Arm64 SVE behaviour then the operation becomes more optimal
  ///     - When the behaviour doesn't match then it gets decomposed to ASIMD style masked load.
  ///  - AddrBase also doesn't need to exist
  ///     - If the instruction is using 64-bit vector indexing or 32-bit addresses where the top-bit isn't set then this is valid!
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetVReg(Node);
  std::optional<ARMEmitter::VRegister> IncomingDst = !Op->Incoming.IsInvalid() ? std::make_optional(GetVReg(Op->Incoming)) : std::nullopt;
  LOGMAN_THROW_A_FMT(Op->MaskAllOnes || IncomingDst.has_value(), "VLoadVectorGatherMasked requires Incoming when !MaskAllOnes");

  std::optional<ARMEmitter::VRegister> MaskReg = !Op->Mask.IsInvalid() ? std::make_optional(GetVReg(Op->Mask)) : std::nullopt;
  LOGMAN_THROW_A_FMT(Op->MaskAllOnes || MaskReg.has_value(), "VLoadVectorGatherMasked requires Mask when !MaskAllOnes");
  std::optional<ARMEmitter::Register> BaseAddr = !Op->AddrBase.IsInvalid() ? std::make_optional(GetReg(Op->AddrBase)) : std::nullopt;
  const auto VectorIndexLow = GetVReg(Op->VectorIndexLow);
  std::optional<ARMEmitter::VRegister> VectorIndexHigh =
    !Op->VectorIndexHigh.IsInvalid() ? std::make_optional(GetVReg(Op->VectorIndexHigh)) : std::nullopt;

  ///< If the host supports SVE and the offset scale matches SVE limitations then it can do an SVE style load.
  const bool SupportsSVELoad = (HostSupportsSVE128 || HostSupportsSVE256) &&
                               (OffsetScale == 1 || OffsetScale == IR::OpSizeToSize(VectorIndexSize)) &&
                               VectorIndexSize == IROp->ElementSize && Op->AddrSize == IR::OpSize::i64Bit;

  if (SupportsSVELoad) {
    uint8_t SVEScale = FEXCore::ilog2(OffsetScale);
    ARMEmitter::SVEModType ModType = ARMEmitter::SVEModType::MOD_NONE;
    if (VectorIndexSize == IR::OpSize::i32Bit) {
      ModType = ARMEmitter::SVEModType::MOD_SXTW;
    } else if (VectorIndexSize == IR::OpSize::i64Bit && OffsetScale != 1) {
      ModType = ARMEmitter::SVEModType::MOD_LSL;
    }

    const auto SubRegSize = ConvertSubRegSize8(IROp);

    const auto GoverningPredicate = Is256Bit ? PRED_TMP_32B : PRED_TMP_16B;

    // A mask known to be all-ones loads every element straight into the destination under the governing predicate.
    const ARMEmitter::PRegister CMPPredicate = Op->MaskAllOnes ? GoverningPredicate : ARMEmitter::PReg::p0;
    auto TempDst = Op->MaskAllOnes ? Dst : VTMP1;
    if (!Op->MaskAllOnes) {
      // Check if the sign bit is set for the given element size.
      cmplt(SubRegSize, CMPPredicate, GoverningPredicate.Zeroing(), MaskReg->Z(), 0);
    }

    // No need to load a temporary register in the case that we weren't provided a base address and there is no scaling.
    ARMEmitter::SVEMemOperand MemDst {ARMEmitter::SVEMemOperand(VectorIndexLow.Z(), 0)};
    if (BaseAddr.has_value() || OffsetScale != 1) {
      ARMEmitter::Register AddrReg = TMP1;
      if (BaseAddr.has_value()) {
        AddrReg = GetReg(Op->AddrBase);
      } else {
        ///< OpcodeDispatcher didn't provide a Base address while SVE requires one.
        LoadConstant(ARMEmitter::Size::i64Bit, AddrReg, 0);
      }
      MemDst = ARMEmitter::SVEMemOperand(AddrReg.X(), VectorIndexLow.Z(), ModType, SVEScale);
    }

    switch (IROp->ElementSize) {
    case IR::OpSize::i8Bit: {
      ld1b<ARMEmitter::SubRegSize::i8Bit>(TempDst.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    case IR::OpSize::i16Bit: {
      ld1h<ARMEmitter::SubRegSize::i16Bit>(TempDst.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    case IR::OpSize::i32Bit: {
      ld1w<ARMEmitter::SubRegSize::i32Bit>(TempDst.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    case IR::OpSize::i64Bit: {
      ld1d(TempDst.Z(), CMPPredicate.Zeroing(), MemDst);
      break;
    }
    default: break;
    }

    if (!Op->MaskAllOnes) {
      ///< Merge elements based on predicate.
      sel(SubRegSize, Dst.Z(), CMPPredicate, TempDst.Z(), IncomingDst->Z());
    }
  } else {
    LOGMAN_THROW_A_FMT(!Is256Bit, "Can't emulate this gather load in the backend! Programming error!");
    const size_t NumAddrElements = (VectorIndexHigh.has_value() ? 32 : 16) / IR::OpSizeToSize(VectorIndexSize);
    const size_t NumDataElements = std::min<size_t>(IR::OpSizeToSize(OpSize) / IR::OpSizeToSize(IROp->ElementSize), NumAddrElements);
    const bool CanUseFastPath =
      OpSize == IR::OpSize::i128Bit && (IROp->ElementSize == IR::OpSize::i32Bit || IROp->ElementSize == IR::OpSize::i64Bit) &&
      DataElementOffsetStart == 0 && (VectorIndexSize == IR::OpSize::i32Bit || VectorIndexSize == IR::OpSize::i64Bit) &&
      (NumDataElements == 2 || NumDataElements == 4) && (IndexElementOffsetStart & 1) == 0 &&
      (VectorIndexSize == IR::OpSize::i32Bit ? (IndexElementOffsetStart + NumDataElements <= 4) : (IndexElementOffsetStart == 0));

    if (CanUseFastPath) {
      PendingOpStub* Stub = nullptr;
      if (!Op->MaskAllOnes) {
        Stub = &AddOpStub(&Arm64JITCore::EmitVLoadVectorGatherMaskedStub, IROp, Node);
        if (NumDataElements == 4) {
          smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), MaskReg->Q());
          fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
          tbz_OrRestart(TMP1, 31, &Stub->ColdLabel);
        } else {
          if (IROp->ElementSize == IR::OpSize::i64Bit) {
            uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), MaskReg->Q(), MaskReg->Q());
            fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VTMP2.D());
          } else {
            fmov(ARMEmitter::Size::i64Bit, TMP3.R(), MaskReg->D());
          }
          and_(ARMEmitter::Size::i64Bit, TMP1, TMP3, TMP3, ARMEmitter::ShiftType::LSR, 32);
          tbz_OrRestart(TMP1, 31, &Stub->ColdLabel);
        }
      }

      if (NumDataElements == 4) {
        EmitGather4x32(*this, Dst, BaseAddr, VectorIndexLow, VectorIndexHigh, VectorIndexSize, OffsetScale, Op->AddrSize);
      } else {
        EmitGather128Fast(IROp->ElementSize, Dst, BaseAddr, VectorIndexLow, VectorIndexHigh, VectorIndexSize, IndexElementOffsetStart,
                          OffsetScale, Op->AddrSize, NumDataElements);
      }

      if (Stub) {
        BindOrRestart(&Stub->ResumeLabel);
      }
    } else {
      Emulate128BitGather(IROp->Size, IROp->ElementSize, Dst, IncomingDst, BaseAddr, VectorIndexLow, VectorIndexHigh, MaskReg,
                          VectorIndexSize, DataElementOffsetStart, IndexElementOffsetStart, OffsetScale, Op->AddrSize, Op->MaskAllOnes);
    }
  }
}

DEF_OP(VLoadVectorGatherMaskedPair) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorGatherMaskedPair>();
  const auto ElementSize = IROp->ElementSize;
  const auto VectorIndexSize = Op->VectorIndexElementSize;
  LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i128Bit, "VLoadVectorGatherMaskedPair expects 128-bit pair halves");
  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i32Bit || ElementSize == IR::OpSize::i64Bit, "VLoadVectorGatherMaskedPair only supports "
                                                                                             "32/64-bit elements");

  const auto Dst1 = GetVReg(Op->OutValue1);
  const auto Dst2 = GetVReg(Op->OutValue2);
  std::optional<ARMEmitter::VRegister> Mask1 = !Op->Mask1.IsInvalid() ? std::make_optional(GetVReg(Op->Mask1)) : std::nullopt;
  std::optional<ARMEmitter::VRegister> Mask2 = !Op->Mask2.IsInvalid() ? std::make_optional(GetVReg(Op->Mask2)) : std::nullopt;
  std::optional<ARMEmitter::Register> BaseAddr = !Op->AddrBase.IsInvalid() ? std::make_optional(GetReg(Op->AddrBase)) : std::nullopt;
  const auto VectorIndexLow = GetVReg(Op->VectorIndexLow);
  std::optional<ARMEmitter::VRegister> VectorIndexHigh =
    !Op->VectorIndexHigh.IsInvalid() ? std::make_optional(GetVReg(Op->VectorIndexHigh)) : std::nullopt;

  const size_t NumDataElements = 16 / IR::OpSizeToSize(ElementSize);
  const bool SplitLowIndex = VectorIndexSize == IR::OpSize::i32Bit && ElementSize == IR::OpSize::i64Bit;
  LOGMAN_THROW_A_FMT(SplitLowIndex || VectorIndexHigh.has_value(), "VLoadVectorGatherMaskedPair requires VectorIndexHigh");
  const auto Half1IndexLow = SplitLowIndex ? VectorIndexLow : *VectorIndexHigh;
  const size_t Half1IndexOffset = SplitLowIndex ? 2 : 0;

  PendingOpStub* Stub = nullptr;
  if (!Op->MaskAllOnes) {
    LOGMAN_THROW_A_FMT(!Op->Incoming1.IsInvalid() && !Op->Incoming2.IsInvalid() && Mask1.has_value() && Mask2.has_value(),
                       "VLoadVectorGatherMaskedPair requires Incoming1/Incoming2/Mask1/Mask2 when !MaskAllOnes");
    Stub = &AddOpStub(&Arm64JITCore::EmitVLoadVectorGatherMaskedPairStub, IROp, Node);
    if (ElementSize == IR::OpSize::i32Bit) {
      // Signed max across all 8 i32 mask lanes is negative iff all 8 sign bits are 1.
      smax(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), Mask1->Q(), Mask2->Q());
      smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP1.Q());
    } else {
      // Pack upper 32 bits of all 4 i64 mask lanes into VTMP2.4s so the cold stub can reuse
      // the prepacked mask directly (D[0] = Half 0, D[1] = Half 1) with zero redundant uzp2s.
      uzp2(ARMEmitter::SubRegSize::i32Bit, VTMP2.Q(), Mask1->Q(), Mask2->Q());
      smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP2.Q());
    }
    fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
    tbz_OrRestart(TMP1, 31, &Stub->ColdLabel);
  }

  // Stage Half 0 into VTMP1 if Dst1 is an architectural FPRFixed register (so any fault in
  // Half 1 leaves it untouched) or aliases Half 1's index or destination.
  // Fixed Dst2 is written only after its final load succeeds.
  const bool Dst1IsFixed = IR::PhysicalRegister(Op->OutValue1).AsRegClass() == IR::RegClass::FPRFixed;
  const bool Dst2IsFixed = IR::PhysicalRegister(Op->OutValue2).AsRegClass() == IR::RegClass::FPRFixed;
  const bool Dst1NeedsTmp = Dst1IsFixed || Dst1 == Dst2 || Dst1 == Half1IndexLow;
  const bool Dst2NeedsTmp = Dst1 == Dst2;
  const auto StageDst1 = Dst1NeedsTmp ? VTMP1 : Dst1;
  const auto StageDst2 = Dst2NeedsTmp ? VTMP2 : Dst2;

  // A pair produces eight dwords or four qwords. Qword indices with dword
  // results use VLoadVectorGatherMaskedQPS and a single result register.
  LOGMAN_THROW_A_FMT(NumDataElements != 4 || VectorIndexSize == IR::OpSize::i32Bit, "Expected dword indices for paired dword gathers");
  auto EmitHalf = [&](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Index, size_t IndexOffset, bool CanClobberVTMP1, bool IsFixed) {
    if (NumDataElements == 4 && CanClobberVTMP1 && Dst != VTMP1 && Dst != VTMP2) {
      EmitGather4x32(*this, Dst, BaseAddr, Index, std::nullopt, VectorIndexSize, Op->OffsetScale, Op->AddrSize);
      return;
    }
    if (NumDataElements == 4 && !IsFixed && Dst != VTMP2) {
      // Pack lanes 0:1 with ZIP1 and 2:3 with BFI in parallel when only two
      // vector registers are available. Both indices are read before overwriting
      // Dst, which must be scratch until all loads have succeeded.
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), Index.D());
      fmov(ARMEmitter::Size::i64Bit, TMP3.R(), Index, true);
      lsr(ARMEmitter::Size::i64Bit, TMP2, TMP1, 32);
      lsr(ARMEmitter::Size::i64Bit, TMP4, TMP3, 32);
      ldr(Dst.S(), GatherAddress(*this, ElementSize, BaseAddr, TMP1, VectorIndexSize, Op->OffsetScale, Op->AddrSize));
      ldr(VTMP2.S(), GatherAddress(*this, ElementSize, BaseAddr, TMP2, VectorIndexSize, Op->OffsetScale, Op->AddrSize));
      EmitGatherLoadScalar(ElementSize, TMP3, BaseAddr, TMP3, VectorIndexSize, Op->OffsetScale, Op->AddrSize);
      EmitGatherLoadScalar(ElementSize, TMP4, BaseAddr, TMP4, VectorIndexSize, Op->OffsetScale, Op->AddrSize);
      zip1(ARMEmitter::SubRegSize::i32Bit, Dst.D(), Dst.D(), VTMP2.D());
      bfi(ARMEmitter::Size::i64Bit, TMP3, TMP4, 32, 32);
      fmov(ARMEmitter::Size::i64Bit, Dst, TMP3.R(), true);
      return;
    }
    EmitGather128Fast(ElementSize, Dst, BaseAddr, Index, std::nullopt, VectorIndexSize, IndexOffset, Op->OffsetScale, Op->AddrSize, NumDataElements);
  };

  EmitHalf(StageDst1, VectorIndexLow, 0, /*CanClobberVTMP1=*/true, /*IsFixed=*/false);
  EmitHalf(StageDst2, Half1IndexLow, Half1IndexOffset, /*CanClobberVTMP1=*/!Dst1NeedsTmp, Dst2IsFixed && !Dst2NeedsTmp);

  if (Dst1NeedsTmp) {
    mov(Dst1.Q(), StageDst1.Q());
  }
  if (Dst2NeedsTmp) {
    mov(Dst2.Q(), StageDst2.Q());
  }
  if (Stub) {
    BindOrRestart(&Stub->ResumeLabel);
  }
}

DEF_OP(VLoadVectorGatherMaskedQPS) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorGatherMaskedQPS>();

  /// This instruction behaves similarly to the non-QPS version except for some STRICT limitations
  /// - Only supports 32-bit element data size!
  /// - Only supports 64-bit element address size!
  /// - Only masks elements based on 32-bit element data size! (NOT ADDR SIZE!)
  /// - Optimally uses SVE's `ld1w {zt.D}` variant instruction!
  /// - Only outputs a single 128-bit result, while consuming 128-bit or 256-bit of address indexes!
  /// - Matches VGATHERQPS/VPGATHERQD behaviour!
  const auto OffsetScale = Op->OffsetScale;
  const auto Dst = GetVReg(Node);
  std::optional<ARMEmitter::VRegister> IncomingDst = !Op->Incoming.IsInvalid() ? std::make_optional(GetVReg(Op->Incoming)) : std::nullopt;
  LOGMAN_THROW_A_FMT(Op->MaskAllOnes || IncomingDst.has_value(), "VLoadVectorGatherMaskedQPS requires Incoming when !MaskAllOnes");

  std::optional<ARMEmitter::VRegister> MaskReg = !Op->MaskReg.IsInvalid() ? std::make_optional(GetVReg(Op->MaskReg)) : std::nullopt;
  LOGMAN_THROW_A_FMT(Op->MaskAllOnes || MaskReg.has_value(), "VLoadVectorGatherMaskedQPS requires MaskReg when !MaskAllOnes");
  std::optional<ARMEmitter::Register> BaseAddr = !Op->AddrBase.IsInvalid() ? std::make_optional(GetReg(Op->AddrBase)) : std::nullopt;
  const auto VectorIndexLow = GetVReg(Op->VectorIndexLow);
  std::optional<ARMEmitter::VRegister> VectorIndexHigh =
    !Op->VectorIndexHigh.IsInvalid() ? std::make_optional(GetVReg(Op->VectorIndexHigh)) : std::nullopt;

  ///< If the host supports SVE and the offset scale matches SVE limitations then it can do an SVE style load.
  const bool SupportsSVELoad = HostSupportsSVE128 && (OffsetScale == 1 || OffsetScale == 4) && Op->AddrSize == IR::OpSize::i64Bit;

  if (SupportsSVELoad) {
    ARMEmitter::SVEModType ModType = ARMEmitter::SVEModType::MOD_NONE;
    if (OffsetScale != 1) {
      ModType = ARMEmitter::SVEModType::MOD_LSL;
    }

    const auto CMPPredicate = ARMEmitter::PReg::p0;
    // A mask known to be all-ones loads every element under the governing predicate and narrows straight into the destination.
    const ARMEmitter::PRegister CMPPredicate2 = Op->MaskAllOnes ? PRED_TMP_16B : ARMEmitter::PReg::p1;

    const auto GoverningPredicate = PRED_TMP_16B;

    if (!Op->MaskAllOnes) {
      // Check if the sign bit is set for the given element size.
      // This will set the predicate bits for elements [0, 1, 2, 3]
      // We then use punpklo to extend the low results to be for 64-bit elements.
      cmplt(ARMEmitter::SubRegSize::i32Bit, CMPPredicate, GoverningPredicate.Zeroing(), MaskReg->Z(), 0);
      punpklo(CMPPredicate2, CMPPredicate);
    }
    auto TempDst = VTMP1;
    const auto NarrowDst = Op->MaskAllOnes ? Dst : TempDst;

    if (!BaseAddr.has_value() && OffsetScale != 1) {
      ///< OpcodeDispatcher didn't provide a Base address while SVE requires one.
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, 0);
      BaseAddr = TMP1;
    }

    auto GatherExtend = [this](ARMEmitter::VRegister Dst, std::optional<ARMEmitter::Register> BaseAddr, ARMEmitter::VRegister VectorIndex,
                               ARMEmitter::PRegister CMPPredicate, ARMEmitter::SVEModType ModType, uint8_t OffsetScale) {
      // No need to load a temporary register in the case that we weren't provided a base address and there is no scaling.
      uint8_t SVEScale = FEXCore::ilog2(OffsetScale);
      ARMEmitter::SVEMemOperand MemDst {ARMEmitter::SVEMemOperand(VectorIndex.Z(), 0)};
      if (BaseAddr.has_value()) {
        MemDst = ARMEmitter::SVEMemOperand(BaseAddr->X(), VectorIndex.Z(), ModType, SVEScale);
      }

      ld1w<ARMEmitter::SubRegSize::i64Bit>(Dst.Z(), CMPPredicate.Zeroing(), MemDst);
    };

    GatherExtend(TempDst, BaseAddr, VectorIndexLow, CMPPredicate2, ModType, OffsetScale);

    if (VectorIndexHigh.has_value()) {
      if (!Op->MaskAllOnes) {
        punpkhi(CMPPredicate2, CMPPredicate);
      }
      GatherExtend(VTMP2, BaseAddr, *VectorIndexHigh, CMPPredicate2, ModType, OffsetScale);
      // Move elements to the lower half.
      uzp1(ARMEmitter::SubRegSize::i32Bit, NarrowDst.Q(), TempDst.Q(), VTMP2.Q());
    } else {
      // Move elements to the lower half (xtn zeroes bits [127:64]).
      xtn(ARMEmitter::SubRegSize::i32Bit, NarrowDst.Q(), TempDst.Q());
    }
    if (!Op->MaskAllOnes) {
      ///< Merge elements based on predicate.
      sel(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), CMPPredicate, TempDst.Z(), IncomingDst->Z());
      if (!VectorIndexHigh.has_value()) {
        // 128-bit VGATHERQPS/VPGATHERQD always zeroes bits [127:64].
        mov(Dst.D(), Dst.D());
      }
    }
  } else {
    const size_t NumDataElements = VectorIndexHigh.has_value() ? 4 : 2;
    PendingOpStub* Stub = nullptr;
    if (!Op->MaskAllOnes) {
      Stub = &AddOpStub(&Arm64JITCore::EmitVLoadVectorGatherMaskedQPSStub, IROp, Node);
      if (NumDataElements == 4) {
        smaxv(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), MaskReg->Q());
        fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
        tbz_OrRestart(TMP1, 31, &Stub->ColdLabel);
      } else {
        // 128-bit QPS only uses mask lanes 0 and 1 (bits 31 and 63 of MaskReg->D[0]).
        fmov(ARMEmitter::Size::i64Bit, TMP3.R(), MaskReg->D());
        and_(ARMEmitter::Size::i64Bit, TMP1, TMP3, TMP3, ARMEmitter::ShiftType::LSR, 32);
        tbz_OrRestart(TMP1, 31, &Stub->ColdLabel);
      }
    }

    if (NumDataElements == 4) {
      EmitGather4x32(*this, Dst, BaseAddr, VectorIndexLow, VectorIndexHigh, IR::OpSize::i64Bit, OffsetScale, Op->AddrSize);
    } else {
      EmitGather128Fast(IR::OpSize::i32Bit, Dst, BaseAddr, VectorIndexLow, VectorIndexHigh, IR::OpSize::i64Bit, 0, OffsetScale,
                        Op->AddrSize, NumDataElements);
    }

    if (Stub) {
      BindOrRestart(&Stub->ResumeLabel);
    }
  }
}

DEF_OP(VLoadVectorElement) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorElement>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  const auto ElementSize = IROp->ElementSize;

  const auto Dst = GetVReg(Node);
  const auto DstSrc = GetVReg(Op->DstSrc);
  const auto MemReg = GetReg(Op->Addr);

  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i8Bit || ElementSize == IR::OpSize::i16Bit || ElementSize == IR::OpSize::i32Bit ||
                       ElementSize == IR::OpSize::i64Bit || ElementSize == IR::OpSize::i128Bit,
                     "Invalid element "
                     "size");

  if (Is256Bit) {
    LOGMAN_MSG_A_FMT("Unsupported 256-bit VLoadVectorElement");
  } else if (Dst != DstSrc && ElementSize == IR::OpSize::i64Bit) {
    if (Op->Index == 0) {
      // The only faulting instruction writes Dst, and the upper lane is still available in DstSrc.
      ldr(Dst.D(), MemReg);
      ins(ARMEmitter::SubRegSize::i64Bit, Dst, 1, DstSrc, 1);
    } else {
      // Load into VTMP1 before writing Dst so a faulting load preserves architectural Dst.
      ldr(VTMP1.D(), MemReg);
      zip1(ARMEmitter::SubRegSize::i64Bit, Dst.Q(), DstSrc.Q(), VTMP1.Q());
    }
  } else if (Dst != DstSrc && ElementSize != IR::OpSize::i128Bit && IR::PhysicalRegister(Node).AsRegClass() == IR::RegClass::FPRFixed) {
    // Load into VTMP1 before writing Dst so a faulting load preserves architectural Dst.
    ARMEmitter::SubRegSize SubSize {};
    switch (ElementSize) {
    case IR::OpSize::i8Bit:
      ldrb(VTMP1, MemReg);
      SubSize = ARMEmitter::SubRegSize::i8Bit;
      break;
    case IR::OpSize::i16Bit:
      ldrh(VTMP1, MemReg);
      SubSize = ARMEmitter::SubRegSize::i16Bit;
      break;
    case IR::OpSize::i32Bit:
      ldr(VTMP1.S(), MemReg);
      SubSize = ARMEmitter::SubRegSize::i32Bit;
      break;
    default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ElementSize); return;
    }
    mov(Dst.Q(), DstSrc.Q());
    ins(SubSize, Dst, Op->Index, VTMP1, 0);
  } else {
    // Only non-architectural destinations can be copied before a faulting lane load.
    if (Dst != DstSrc && ElementSize != IR::OpSize::i128Bit) {
      mov(Dst.Q(), DstSrc.Q());
    }
    switch (ElementSize) {
    case IR::OpSize::i8Bit: ld1<ARMEmitter::SubRegSize::i8Bit>(Dst.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i16Bit: ld1<ARMEmitter::SubRegSize::i16Bit>(Dst.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i32Bit: ld1<ARMEmitter::SubRegSize::i32Bit>(Dst.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i64Bit: ld1<ARMEmitter::SubRegSize::i64Bit>(Dst.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i128Bit: ldr(Dst.Q(), MemReg); break;
    default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ElementSize); return;
    }
  }

  // Emit a half-barrier if TSO is enabled.
  if (CTX->IsVectorAtomicTSOEnabled()) {
    dmb(ARMEmitter::BarrierScope::ISHLD);
  }
}

DEF_OP(VStoreVectorElement) {
  const auto Op = IROp->C<IR::IROp_VStoreVectorElement>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  const auto ElementSize = IROp->ElementSize;

  const auto Value = GetVReg(Op->Value);
  const auto MemReg = GetReg(Op->Addr);

  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i8Bit || ElementSize == IR::OpSize::i16Bit || ElementSize == IR::OpSize::i32Bit ||
                       ElementSize == IR::OpSize::i64Bit || ElementSize == IR::OpSize::i128Bit,
                     "Invalid element "
                     "size");

  // Emit a half-barrier if TSO is enabled.
  if (CTX->IsVectorAtomicTSOEnabled()) {
    dmb(ARMEmitter::BarrierScope::ISH);
  }

  if (Is256Bit) {
    LOGMAN_MSG_A_FMT("Unsupported 256-bit {}", __func__);
  } else if (Op->Index == 0) {
    // Lane zero is directly addressable as a scalar register.
    switch (ElementSize) {
    case IR::OpSize::i8Bit: strb(Value, MemReg); break;
    case IR::OpSize::i16Bit: strh(Value, MemReg); break;
    case IR::OpSize::i32Bit: str(Value.S(), MemReg); break;
    case IR::OpSize::i64Bit: str(Value.D(), MemReg); break;
    case IR::OpSize::i128Bit: str(Value.Q(), MemReg); break;
    default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ElementSize); return;
    }
  } else {
    switch (ElementSize) {
    case IR::OpSize::i8Bit: st1<ARMEmitter::SubRegSize::i8Bit>(Value.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i16Bit: st1<ARMEmitter::SubRegSize::i16Bit>(Value.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i32Bit: st1<ARMEmitter::SubRegSize::i32Bit>(Value.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i64Bit: st1<ARMEmitter::SubRegSize::i64Bit>(Value.Q(), Op->Index, MemReg); break;
    case IR::OpSize::i128Bit: str(Value.Q(), MemReg); break;
    default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ElementSize); return;
    }
  }
}

DEF_OP(VBroadcastFromMem) {
  const auto Op = IROp->C<IR::IROp_VBroadcastFromMem>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  const auto ElementSize = IROp->ElementSize;

  const auto Dst = GetVReg(Node);
  const auto MemReg = GetReg(Op->Address);

  LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i8Bit || ElementSize == IR::OpSize::i16Bit || ElementSize == IR::OpSize::i32Bit ||
                       ElementSize == IR::OpSize::i64Bit || ElementSize == IR::OpSize::i128Bit,
                     "Invalid element "
                     "size");

  if ((Is256Bit && HostSupportsSVE256) || (!Is256Bit && Op->Offset != 0 && HostSupportsSVE128)) {
    const auto GoverningPredicate = Is256Bit ? PRED_TMP_32B.Zeroing() : PRED_TMP_16B.Zeroing();

    switch (ElementSize) {
    case IR::OpSize::i8Bit:
      ld1rb(ARMEmitter::SubRegSize::i8Bit, Dst.Z(), GoverningPredicate, MemReg, static_cast<uint32_t>(Op->Offset));
      break;
    case IR::OpSize::i16Bit:
      ld1rh(ARMEmitter::SubRegSize::i16Bit, Dst.Z(), GoverningPredicate, MemReg, static_cast<uint32_t>(Op->Offset));
      break;
    case IR::OpSize::i32Bit:
      ld1rw(ARMEmitter::SubRegSize::i32Bit, Dst.Z(), GoverningPredicate, MemReg, static_cast<uint32_t>(Op->Offset));
      break;
    case IR::OpSize::i64Bit: ld1rd(Dst.Z(), GoverningPredicate, MemReg, static_cast<uint32_t>(Op->Offset)); break;
    case IR::OpSize::i128Bit: ld1rqb(Dst.Z(), GoverningPredicate, MemReg, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled VBroadcastFromMem size: {}", ElementSize); return;
    }
  } else {
    LOGMAN_THROW_A_FMT(Op->Offset == 0, "Non-SVE VBroadcastFromMem requires zero offset");
    switch (ElementSize) {
    case IR::OpSize::i8Bit: ld1r<ARMEmitter::SubRegSize::i8Bit>(Dst.Q(), MemReg); break;
    case IR::OpSize::i16Bit: ld1r<ARMEmitter::SubRegSize::i16Bit>(Dst.Q(), MemReg); break;
    case IR::OpSize::i32Bit: ld1r<ARMEmitter::SubRegSize::i32Bit>(Dst.Q(), MemReg); break;
    case IR::OpSize::i64Bit: ld1r<ARMEmitter::SubRegSize::i64Bit>(Dst.Q(), MemReg); break;
    case IR::OpSize::i128Bit:
      // Normal load, like ld1rqb with 128-bit regs.
      ldr(Dst.Q(), MemReg);
      break;
    default: LOGMAN_MSG_A_FMT("Unhandled VBroadcastFromMem size: {}", ElementSize); return;
    }
  }

  // Emit a half-barrier if TSO is enabled.
  if (CTX->IsVectorAtomicTSOEnabled()) {
    dmb(ARMEmitter::BarrierScope::ISHLD);
  }
}

DEF_OP(VLoadVectorExtend) {
  const auto Op = IROp->C<IR::IROp_VLoadVectorExtend>();
  const auto OpSize = IROp->Size;
  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  const auto SrcElementSize = IROp->ElementSize;
  const auto DstElementSize = Op->DstElementSize;

  const auto Dst = GetVReg(Node);
  const auto MemReg = GetReg(Op->Addr);

  if ((Is256Bit && HostSupportsSVE256) || (!Is256Bit && HostSupportsSVE128)) {
    LOGMAN_THROW_A_FMT(Op->Offset.IsInvalid(), "SVE VLoadVectorExtend expects pre-computed base address");
    const auto GoverningPredicate = Is256Bit ? PRED_TMP_32B.Zeroing() : PRED_TMP_16B.Zeroing();

    if (Op->Signed) {
      if (SrcElementSize == IR::OpSize::i8Bit && DstElementSize == IR::OpSize::i16Bit) {
        ld1sb<ARMEmitter::SubRegSize::i16Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i8Bit && DstElementSize == IR::OpSize::i32Bit) {
        ld1sb<ARMEmitter::SubRegSize::i32Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i8Bit && DstElementSize == IR::OpSize::i64Bit) {
        ld1sb<ARMEmitter::SubRegSize::i64Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i16Bit && DstElementSize == IR::OpSize::i32Bit) {
        ld1sh<ARMEmitter::SubRegSize::i32Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i16Bit && DstElementSize == IR::OpSize::i64Bit) {
        ld1sh<ARMEmitter::SubRegSize::i64Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i32Bit && DstElementSize == IR::OpSize::i64Bit) {
        ld1sw(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else {
        LOGMAN_MSG_A_FMT("Unhandled signed VLoadVectorExtend: {} -> {}", SrcElementSize, DstElementSize);
        return;
      }
    } else {
      if (SrcElementSize == IR::OpSize::i8Bit && DstElementSize == IR::OpSize::i16Bit) {
        ld1b<ARMEmitter::SubRegSize::i16Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i8Bit && DstElementSize == IR::OpSize::i32Bit) {
        ld1b<ARMEmitter::SubRegSize::i32Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i8Bit && DstElementSize == IR::OpSize::i64Bit) {
        ld1b<ARMEmitter::SubRegSize::i64Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i16Bit && DstElementSize == IR::OpSize::i32Bit) {
        ld1h<ARMEmitter::SubRegSize::i32Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i16Bit && DstElementSize == IR::OpSize::i64Bit) {
        ld1h<ARMEmitter::SubRegSize::i64Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else if (SrcElementSize == IR::OpSize::i32Bit && DstElementSize == IR::OpSize::i64Bit) {
        ld1w<ARMEmitter::SubRegSize::i64Bit>(Dst.Z(), GoverningPredicate, MemReg, 0);
      } else {
        LOGMAN_MSG_A_FMT("Unhandled unsigned VLoadVectorExtend: {} -> {}", SrcElementSize, DstElementSize);
        return;
      }
    }
  } else {
    // AdvSIMD fast-path for 128-bit (V)PMOVZXBQ xmm, m16:
    // ldrh zeroes [127:16], ins copies byte 1 to lane 1 (byte 8), bic clears byte 1.
    LOGMAN_THROW_A_FMT(!Is256Bit && !Op->Signed && SrcElementSize == IR::OpSize::i8Bit && DstElementSize == IR::OpSize::i64Bit, "Unsupporte"
                                                                                                                                "d AdvSIMD "
                                                                                                                                "VLoadVecto"
                                                                                                                                "rExtend");
    const auto MemSrc = GenerateMemOperand(IR::OpSize::i16Bit, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
    ldrh(Dst, MemSrc);
    ins(ARMEmitter::SubRegSize::i8Bit, Dst, 8, Dst, 1);
    bic(ARMEmitter::SubRegSize::i16Bit, Dst.Q(), 0xFF, 8);
  }

  // Emit a half-barrier if TSO is enabled.
  if (CTX->IsVectorAtomicTSOEnabled()) {
    dmb(ARMEmitter::BarrierScope::ISHLD);
  }
}

DEF_OP(Push) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_Push>();
  const auto ValueSize = IR::OpSizeToSize(Op->ValueSize);
  auto Src = GetZeroableReg(Op->Value);
  const auto AddrSrc = GetReg(Op->Addr);
  const auto Dst = GetReg(Node);
  const auto AddrOpSize = IROp->Size == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  // Use unindexed STUR + SUB when Dst != AddrSrc and either Dst == Src (cannot overwrite Src
  // before storing) or Src == AddrSrc (saves a copy and avoids TMP1 clobber / writeback UB).
  // When Dst == AddrSrc && Src == AddrSrc (hot `push rsp` / `push esp`), keep zero-latency
  // MOV to TMP1 + pre-index STR writeback instead of STUR + dependent SUB on the SP chain.
  const bool UseUnindexedSub = Dst != AddrSrc && (Dst == Src || Src == AddrSrc);
  if (!UseUnindexedSub && Dst != AddrSrc) {
    // RA constraints would let this always be true.
    mov(AddrOpSize, Dst, AddrSrc);
  }

  if (!UseUnindexedSub && Src == AddrSrc) {
    // If the data source is the address source then we need to do some additional work.
    // This is because it is undefined behaviour to do a writeback on store operation where dest == src.
    // In the case of writeback where the source is the address there are multiple behaviours.
    // - SIGILL - Apple Silicon Behaviour
    // - Stores original value - Cortex behaviour
    // - Stores value after pre-index adjust - VIXL simulator behaviour.
    // - Undefined value stored
    // - Undefined behaviour(!)

    // In this path Src overlaps both AddrSrc and Dst.
    // Move the data to a temporary and store from there instead.
    mov(TMP1, Src.X());
    Src = TMP1;
  }

  if (UseUnindexedSub) {
    switch (ValueSize) {
    case 1: {
      sturb(Src.W(), AddrSrc, -ValueSize);
      break;
    }
    case 2: {
      sturh(Src.W(), AddrSrc, -ValueSize);
      break;
    }
    case 4: {
      stur(Src.W(), AddrSrc, -ValueSize);
      break;
    }
    case 8: {
      stur(Src.X(), AddrSrc, -ValueSize);
      break;
    }
    default: {
      LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ValueSize);
      break;
    }
    }

    sub(AddrOpSize, Dst, AddrSrc, ValueSize);
  } else {
    switch (ValueSize) {
    case 1: {
      strb<ARMEmitter::IndexType::PRE>(Src.W(), Dst, -ValueSize);
      break;
    }
    case 2: {
      strh<ARMEmitter::IndexType::PRE>(Src.W(), Dst, -ValueSize);
      break;
    }
    case 4: {
      str<ARMEmitter::IndexType::PRE>(Src.W(), Dst, -ValueSize);
      break;
    }
    case 8: {
      str<ARMEmitter::IndexType::PRE>(Src.X(), Dst, -ValueSize);
      break;
    }
    default: {
      LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ValueSize);
      break;
    }
    }
  }
}

DEF_OP(PushTwo) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_PushTwo>();
  const auto ValueSize = IR::OpSizeToSize(Op->ValueSize);
  auto Src1 = GetZeroableReg(Op->Value1);
  auto Src2 = GetZeroableReg(Op->Value2);
  const auto Dst = GetReg(Op->Addr);

  switch (ValueSize) {
  case 4: {
    stp<ARMEmitter::IndexType::PRE>(Src1.W(), Src2.W(), Dst, -2 * ValueSize);
    break;
  }
  case 8: {
    stp<ARMEmitter::IndexType::PRE>(Src1.X(), Src2.X(), Dst, -2 * ValueSize);
    break;
  }
  default: {
    LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, ValueSize);
    break;
  }
  }
}

DEF_OP(Pop) {
  const auto Op = IROp->C<IR::IROp_Pop>();
  const auto Size = IR::OpSizeToSize(Op->Size);
  const auto Addr = GetReg(Op->InoutAddr);
  const auto Dst = GetReg(Op->OutValue);

  LOGMAN_THROW_A_FMT(Dst != Addr, "Invalid");

  switch (Size) {
  case 1: {
    ldrb<ARMEmitter::IndexType::POST>(Dst.W(), Addr, Size);
    break;
  }
  case 2: {
    ldrh<ARMEmitter::IndexType::POST>(Dst.W(), Addr, Size);
    break;
  }
  case 4: {
    ldr<ARMEmitter::IndexType::POST>(Dst.W(), Addr, Size);
    break;
  }
  case 8: {
    ldr<ARMEmitter::IndexType::POST>(Dst.X(), Addr, Size);
    break;
  }
  default: {
    LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, Op->Size);
    break;
  }
  }
}

DEF_OP(PopTwo) {
  const auto Op = IROp->C<IR::IROp_PopTwo>();
  const auto Size = IR::OpSizeToSize(Op->Size);
  const auto Addr = GetReg(Op->InoutAddr);
  auto Dst1 = GetReg(Op->OutValue1);
  const auto Dst2 = GetReg(Op->OutValue2);

  // ldp x, x is invalid. Explicitly discard the first destination to encode.
  if (Dst1 == Dst2) {
    Dst1 = ARMEmitter::Reg::zr;
  }

  LOGMAN_THROW_A_FMT(Dst1 != Addr && Dst2 != Addr, "Invalid");
  LOGMAN_THROW_A_FMT(Dst1 != Dst2, "Invalid");

  switch (Size) {
  case 4: {
    ldp<ARMEmitter::IndexType::POST>(Dst1.W(), Dst2.W(), Addr, 2 * Size);
    break;
  }
  case 8: {
    ldp<ARMEmitter::IndexType::POST>(Dst1.X(), Dst2.X(), Addr, 2 * Size);
    break;
  }
  default: {
    LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, Op->Size);
    break;
  }
  }
}

DEF_OP(StoreMem) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StoreMem>();
  const auto OpSize = IROp->Size;

  const auto MemReg = GetReg(Op->Addr);
  const auto MemSrc = GenerateMemOperand(OpSize, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);

  if (Op->Class == IR::RegClass::GPR) {
    const auto Src = GetZeroableReg(Op->Value);
    switch (OpSize) {
    case IR::OpSize::i8Bit: strb(Src, MemSrc); break;
    case IR::OpSize::i16Bit: strh(Src, MemSrc); break;
    case IR::OpSize::i32Bit: str(Src.W(), MemSrc); break;
    case IR::OpSize::i64Bit: str(Src.X(), MemSrc); break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreMem size: {}", OpSize); break;
    }
  } else {
    const auto Src = GetVReg(Op->Value);

    switch (OpSize) {
    case IR::OpSize::i8Bit: {
      strb(Src, MemSrc);
      break;
    }
    case IR::OpSize::i16Bit: {
      strh(Src, MemSrc);
      break;
    }
    case IR::OpSize::i32Bit: {
      str(Src.S(), MemSrc);
      break;
    }
    case IR::OpSize::i64Bit: {
      str(Src.D(), MemSrc);
      break;
    }
    case IR::OpSize::i128Bit: {
      str(Src.Q(), MemSrc);
      break;
    }
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
      uint64_t Const {};
      if (!Op->Offset.IsInvalid() && IsInlineConstant(Op->Offset, &Const)) {
        EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Src, MemReg, static_cast<int64_t>(Const), TMP1,
                           /*IsStore=*/true, /*PreferPredicatedImm4=*/true);
      } else {
        const auto MemSrc = GenerateSVEMemOperand(IR::OpSize::i8Bit, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
        st1b<ARMEmitter::SubRegSize::i8Bit>(Src.Z(), PRED_TMP_32B, MemSrc);
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled StoreMem size: {}", OpSize); break;
    }
  }
}

DEF_OP(StoreMemX87SVEOptPredicate) {
  const auto Op = IROp->C<IR::IROp_StoreMemX87SVEOptPredicate>();
  const auto Predicate = PRED_X87_SVEOPT;

  LOGMAN_THROW_A_FMT(HostSupportsSVE128 || HostSupportsSVE256, "StoreMemX87SVEOptPredicate needs SVE support");

  const auto RegData = GetVReg(Op->Value);
  const auto MemReg = GetReg(Op->Addr);
  const auto MemDst = ARMEmitter::SVEMemOperand(MemReg.X(), 0);

  switch (IROp->ElementSize) {
  case IR::OpSize::i8Bit: {
    st1b<ARMEmitter::SubRegSize::i8Bit>(RegData.Z(), Predicate, MemDst);
    break;
  }
  case IR::OpSize::i16Bit: {
    st1h<ARMEmitter::SubRegSize::i16Bit>(RegData.Z(), Predicate, MemDst);
    break;
  }
  case IR::OpSize::i32Bit: {
    st1w<ARMEmitter::SubRegSize::i32Bit>(RegData.Z(), Predicate, MemDst);
    break;
  }
  case IR::OpSize::i64Bit: {
    st1d(RegData.Z(), Predicate, MemDst);
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unhandled {} element size: {}", __func__, IROp->ElementSize); break;
  }
}

DEF_OP(LoadMemX87SVEOptPredicate) {
  const auto Op = IROp->C<IR::IROp_LoadMemX87SVEOptPredicate>();
  const auto Dst = GetVReg(Node);
  const auto Predicate = PRED_X87_SVEOPT;
  const auto MemReg = GetReg(Op->Addr);

  LOGMAN_THROW_A_FMT(HostSupportsSVE128 || HostSupportsSVE256, "LoadMemX87SVEOptPredicate needs SVE support");

  const auto MemDst = ARMEmitter::SVEMemOperand(MemReg.X(), 0);

  switch (IROp->ElementSize) {
  case IR::OpSize::i8Bit: {
    ld1b<ARMEmitter::SubRegSize::i8Bit>(Dst.Z(), Predicate.Zeroing(), MemDst);
    break;
  }
  case IR::OpSize::i16Bit: {
    ld1h<ARMEmitter::SubRegSize::i16Bit>(Dst.Z(), Predicate.Zeroing(), MemDst);
    break;
  }
  case IR::OpSize::i32Bit: {
    ld1w<ARMEmitter::SubRegSize::i32Bit>(Dst.Z(), Predicate.Zeroing(), MemDst);
    break;
  }
  case IR::OpSize::i64Bit: {
    ld1d(Dst.Z(), Predicate.Zeroing(), MemDst);
    break;
  }
  default: LOGMAN_MSG_A_FMT("Unhandled {} element size: {}", __func__, IROp->ElementSize); break;
  }
}

DEF_OP(StoreMemPair) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StoreMemPair>();
  const auto OpSize = IROp->Size;
  const auto Addr = GetReg(Op->Addr);

  if (Op->Class == IR::RegClass::GPR) {
    const auto Src1 = GetZeroableReg(Op->Value1);
    const auto Src2 = GetZeroableReg(Op->Value2);
    switch (OpSize) {
    case IR::OpSize::i32Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.W(), Src2.W(), Addr, Op->Offset); break;
    case IR::OpSize::i64Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.X(), Src2.X(), Addr, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreMem size: {}", OpSize); break;
    }
  } else {
    const auto Src1 = GetVReg(Op->Value1);
    const auto Src2 = GetVReg(Op->Value2);

    switch (OpSize) {
    case IR::OpSize::i32Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.S(), Src2.S(), Addr, Op->Offset); break;
    case IR::OpSize::i64Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.D(), Src2.D(), Addr, Op->Offset); break;
    case IR::OpSize::i128Bit: stp<ARMEmitter::IndexType::OFFSET>(Src1.Q(), Src2.Q(), Addr, Op->Offset); break;
    default: LOGMAN_MSG_A_FMT("Unhandled StoreMemPair size: {}", OpSize); break;
    }
  }
}

DEF_OP(StoreMemTSO) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  const auto Op = IROp->C<IR::IROp_StoreMemTSO>();
  const auto OpSize = IROp->Size;

  const auto MemReg = GetReg(Op->Addr);

  if (Op->Class == IR::RegClass::GPR) {
    LOGMAN_THROW_A_FMT(Op->Offset.IsInvalid() || CTX->HostFeatures.SupportsTSOImm9, "unexpected offset");
    LOGMAN_THROW_A_FMT(Op->OffsetScale == 1, "unexpected offset scale");
    LOGMAN_THROW_A_FMT(Op->OffsetType == IR::MemOffsetType::SXTX, "unexpected offset type");
  }

  if (CTX->HostFeatures.SupportsTSOImm9 && Op->Class == IR::RegClass::GPR) {
    const auto Src = GetZeroableReg(Op->Value);
    uint64_t Offset = 0;
    if (!Op->Offset.IsInvalid()) {
      bool IsInline = IsInlineConstant(Op->Offset, &Offset);
      LOGMAN_THROW_A_FMT(IsInline, "expected immediate");
    }

    if (OpSize == IR::OpSize::i8Bit) {
      // 8bit load is always aligned to natural alignment
      stlurb(Src, MemReg, Offset);
    } else {
      // Half-barrier once back-patched.
      nop();
      switch (OpSize) {
      case IR::OpSize::i16Bit: stlurh(Src, MemReg, Offset); break;
      case IR::OpSize::i32Bit: stlur(Src.W(), MemReg, Offset); break;
      case IR::OpSize::i64Bit: stlur(Src.X(), MemReg, Offset); break;
      default: LOGMAN_MSG_A_FMT("Unhandled StoreMemTSO size: {}", OpSize); break;
      }
    }
  } else if (Op->Class == IR::RegClass::GPR) {
    const auto Src = GetZeroableReg(Op->Value);

    if (OpSize == IR::OpSize::i8Bit) {
      // 8bit load is always aligned to natural alignment
      stlrb(Src, MemReg);
    } else {
      // Half-barrier once back-patched.
      nop();
      switch (OpSize) {
      case IR::OpSize::i16Bit: stlrh(Src, MemReg); break;
      case IR::OpSize::i32Bit: stlr(Src.W(), MemReg); break;
      case IR::OpSize::i64Bit: stlr(Src.X(), MemReg); break;
      default: LOGMAN_MSG_A_FMT("Unhandled StoreMemTSO size: {}", OpSize); break;
      }
    }
  } else {
    // OP_STOREMEMTSO is only emitted when FPR TSO is required (either VectorTSOEnabled
    // or an explicit ForceEnabled volatile access). Always emit the release half-barrier.
    dmb(ARMEmitter::BarrierScope::ISH);
    const auto Src = GetVReg(Op->Value);
    const auto MemSrc = GenerateMemOperand(OpSize, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
    switch (OpSize) {
    case IR::OpSize::i8Bit: strb(Src, MemSrc); break;
    case IR::OpSize::i16Bit: strh(Src, MemSrc); break;
    case IR::OpSize::i32Bit: str(Src.S(), MemSrc); break;
    case IR::OpSize::i64Bit: str(Src.D(), MemSrc); break;
    case IR::OpSize::i128Bit: str(Src.Q(), MemSrc); break;
    case IR::OpSize::i256Bit: {
      LOGMAN_THROW_A_FMT(HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
      uint64_t Const {};
      if (!Op->Offset.IsInvalid() && IsInlineConstant(Op->Offset, &Const)) {
        EmitSVE256ConstMem(*this, CTX->HostFeatures.SVEVectorLengthInBytes, Src, MemReg, static_cast<int64_t>(Const), TMP1,
                           /*IsStore=*/true, /*PreferPredicatedImm4=*/true);
      } else {
        const auto Operand = GenerateSVEMemOperand(IR::OpSize::i8Bit, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);
        st1b<ARMEmitter::SubRegSize::i8Bit>(Src.Z(), PRED_TMP_32B, Operand);
      }
      break;
    }
    default: LOGMAN_MSG_A_FMT("Unhandled StoreMemTSO size: {}", OpSize); break;
    }
  }
}

void Arm64JITCore::EmitMemSetBody(const IR::IROp_Header* IROp, IR::Ref Node, int32_t Direction) {
  const auto Op = IROp->C<IR::IROp_MemSet>();

  const bool IsAtomic = CTX->IsMemcpyAtomicTSOEnabled();
  const auto Size = IR::OpSizeToSize(Op->Size);
  const auto Shift = FEXCore::ilog2(Size);
  const auto MemReg = GetReg(Op->Addr);
  const auto Value = GetZeroableReg(Op->Value);
  uint64_t ConstLen {};
  const bool LengthIsInline = IsInlineConstant(Op->Length, &ConstLen);
  const auto Length = LengthIsInline ? ARMEmitter::Reg::r0 : GetReg(Op->Length);
  const auto Dst = GetReg(Node);

  const int32_t SizeDirection = static_cast<int32_t>(Size) * Direction;
  const bool IsBackwards = Direction == -1;

  auto SetupTMP2 = [&](uint32_t ImmOffset = 0) {
    if (Op->Prefix.IsInvalid()) {
      if (ImmOffset != 0) {
        add(ARMEmitter::Size::i64Bit, TMP2, MemReg, ImmOffset);
      } else {
        mov(TMP2, MemReg.X());
      }
    } else {
      const auto Prefix = GetReg(Op->Prefix);
      add(TMP2, Prefix.X(), MemReg.X());
      if (ImmOffset != 0) {
        add(ARMEmitter::Size::i64Bit, TMP2, TMP2, ImmOffset);
      }
    }
  };

  auto MemStoreTSO = [this](auto ValueReg, uint32_t OpSize, int32_t Step) {
    if (OpSize == 1) {
      // 8bit store is always aligned to natural alignment
      stlrb(ValueReg.W(), TMP2);
    } else {
      nop();
      switch (OpSize) {
      case 2: stlrh(ValueReg.W(), TMP2); break;
      case 4: stlr(ValueReg.W(), TMP2); break;
      case 8: stlr(ValueReg.X(), TMP2); break;
      default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, Step); break;
      }
    }

    if (Step >= 0) {
      add(ARMEmitter::Size::i64Bit, TMP2, TMP2, OpSize);
    } else {
      sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, OpSize);
    }
  };

  const auto SubRegSize = Size == 1 ? ARMEmitter::SubRegSize::i8Bit :
                          Size == 2 ? ARMEmitter::SubRegSize::i16Bit :
                          Size == 4 ? ARMEmitter::SubRegSize::i32Bit :
                          Size == 8 ? ARMEmitter::SubRegSize::i64Bit :
                                      ARMEmitter::SubRegSize::i8Bit;

  // Sets the result to the final address written depending on
  // whether or not the memset is forwards or backwards.
  const auto MakeFinalAddress = [&] {
    if (LengthIsInline) {
      const uint64_t ByteDelta = ConstLen << Shift;
      if (ByteDelta == 0) {
        if (Dst != MemReg) {
          mov(Dst.X(), MemReg.X());
        }
      } else if (ARMEmitter::IsImmAddSub(ByteDelta)) {
        if (IsBackwards) {
          sub(ARMEmitter::Size::i64Bit, Dst, MemReg, static_cast<uint32_t>(ByteDelta));
        } else {
          add(ARMEmitter::Size::i64Bit, Dst, MemReg, static_cast<uint32_t>(ByteDelta));
        }
      } else if (ByteDelta <= 0xFFFFFFULL && NeedsMultiInsnLoadConstant24(ByteDelta)) {
        const uint32_t Hi = static_cast<uint32_t>(ByteDelta & 0xFFF000U);
        const uint32_t Lo = static_cast<uint32_t>(ByteDelta & 0xFFFU);
        if (IsBackwards) {
          sub(ARMEmitter::Size::i64Bit, Dst, MemReg, Hi);
          sub(ARMEmitter::Size::i64Bit, Dst, Dst, Lo);
        } else {
          add(ARMEmitter::Size::i64Bit, Dst, MemReg, Hi);
          add(ARMEmitter::Size::i64Bit, Dst, Dst, Lo);
        }
      } else {
        LoadConstant(ARMEmitter::Size::i64Bit, TMP3, ByteDelta);
        if (IsBackwards) {
          sub(Dst.X(), MemReg.X(), TMP3);
        } else {
          add(Dst.X(), MemReg.X(), TMP3);
        }
      }
      return;
    }

    if (IsBackwards) {
      switch (Size) {
      case 1: sub(Dst.X(), MemReg.X(), Length.X()); break;
      case 2:
      case 4:
      case 8: sub(Dst.X(), MemReg.X(), Length.X(), ARMEmitter::ShiftType::LSL, Shift); break;
      default: LOGMAN_MSG_A_FMT("Unhandled MemSet size: {}", Size); break;
      }
    } else {
      switch (Size) {
      case 1: add(Dst.X(), MemReg.X(), Length.X()); break;
      case 2:
      case 4:
      case 8: add(Dst.X(), MemReg.X(), Length.X(), ARMEmitter::ShiftType::LSL, Shift); break;
      default: LOGMAN_MSG_A_FMT("Unhandled MemSet size: {}", Size); break;
      }
    }
  };

  if (LengthIsInline && ConstLen == 0) {
    MakeFinalAddress();
    return;
  }

  ARMEmitter::ForwardLabel DoneInternal {};

  if (IsAtomic) {
    SetupTMP2();
    if (LengthIsInline) {
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, ConstLen);
    } else {
      mov(TMP1, Length.X());
      (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &DoneInternal);
    }

    ARMEmitter::BackwardLabel AgainInternal {};
    (void)Bind(&AgainInternal);
    MemStoreTSO(Value, Size, SizeDirection);
    sub(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &AgainInternal);

    (void)Bind(&DoneInternal);
    MakeFinalAddress();
    return;
  }

  const bool HasSmallConstLen = LengthIsInline && ConstLen <= (1ULL << 56);
  if (HasSmallConstLen) {
    const uint64_t TotalBytes = ConstLen * Size;

    if (TotalBytes <= 128) {
      // For 8B/12B 32-bit non-zero fills (rep stosd x2/x3), GPR stp w, w avoids dup + GPR->SIMD crossing.
      const bool UseGprWordPair = Size == 4 && Value != ARMEmitter::Reg::zr && (TotalBytes == 8 || TotalBytes == 12);
      const bool UseVec =
        !UseGprWordPair && (Value == ARMEmitter::Reg::zr ? (TotalBytes >= 64) : (TotalBytes >= 64 || (Size < 8 && TotalBytes > Size)));
      if (UseVec) {
        if (Value == ARMEmitter::Reg::zr) {
          movi(ARMEmitter::SubRegSize::i64Bit, VTMP2.Q(), 0);
        } else {
          dup(SubRegSize, VTMP2.Q(), Value);
        }
      }

      uint32_t Rem = static_cast<uint32_t>(TotalBytes);
      if (!IsBackwards) {
        ARMEmitter::Register Base = MemReg;
        if (!Op->Prefix.IsInvalid()) {
          add(TMP2, GetReg(Op->Prefix).X(), MemReg.X());
          Base = TMP2;
        }
        uint32_t Off = 0;
        while (Rem >= 32) {
          if (UseVec) {
            stp<ARMEmitter::IndexType::OFFSET>(VTMP2.Q(), VTMP2.Q(), Base, Off);
          } else {
            stp<ARMEmitter::IndexType::OFFSET>(Value.X(), Value.X(), Base, Off);
            stp<ARMEmitter::IndexType::OFFSET>(Value.X(), Value.X(), Base, Off + 16);
          }
          Off += 32;
          Rem -= 32;
        }
        if (Rem >= 16) {
          if (UseVec) {
            str(VTMP2.Q(), Base, Off);
          } else {
            stp<ARMEmitter::IndexType::OFFSET>(Value.X(), Value.X(), Base, Off);
          }
          Off += 16;
          Rem -= 16;
        }
        if (Rem >= 8) {
          if (UseGprWordPair) {
            stp<ARMEmitter::IndexType::OFFSET>(Value.W(), Value.W(), Base, Off);
          } else if (Size == 8 || Value == ARMEmitter::Reg::zr) {
            str(Value.X(), Base, Off);
          } else {
            str(VTMP2.D(), Base, Off);
          }
          Off += 8;
          Rem -= 8;
        }
        if (Rem >= 4) {
          if (Size == 4 || Value == ARMEmitter::Reg::zr) {
            str(Value.W(), Base, Off);
          } else {
            str(VTMP2.S(), Base, Off);
          }
          Off += 4;
          Rem -= 4;
        }
        if (Rem >= 2) {
          if (Size == 2 || Value == ARMEmitter::Reg::zr) {
            strh(Value.W(), Base, Off);
          } else {
            strh(VTMP2, Base, Off);
          }
          Off += 2;
          Rem -= 2;
        }
        if (Rem >= 1) {
          strb(Value.W(), Base, Off);
        }
      } else {
        SetupTMP2(Size);
        while (Rem >= 32) {
          if (UseVec) {
            stp<ARMEmitter::IndexType::PRE>(VTMP2.Q(), VTMP2.Q(), TMP2, -32);
          } else {
            stp<ARMEmitter::IndexType::PRE>(Value.X(), Value.X(), TMP2, -16);
            stp<ARMEmitter::IndexType::PRE>(Value.X(), Value.X(), TMP2, -16);
          }
          Rem -= 32;
        }
        if (Rem >= 16) {
          if (UseVec) {
            str<ARMEmitter::IndexType::PRE>(VTMP2.Q(), TMP2, -16);
          } else {
            stp<ARMEmitter::IndexType::PRE>(Value.X(), Value.X(), TMP2, -16);
          }
          Rem -= 16;
        }
        if (Rem >= 8) {
          if (UseGprWordPair) {
            stp<ARMEmitter::IndexType::PRE>(Value.W(), Value.W(), TMP2, -8);
          } else if (Size == 8 || Value == ARMEmitter::Reg::zr) {
            str<ARMEmitter::IndexType::PRE>(Value.X(), TMP2, -8);
          } else {
            str<ARMEmitter::IndexType::PRE>(VTMP2.D(), TMP2, -8);
          }
          Rem -= 8;
        }
        if (Rem >= 4) {
          if (Size == 4 || Value == ARMEmitter::Reg::zr) {
            str<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -4);
          } else {
            str<ARMEmitter::IndexType::PRE>(VTMP2.S(), TMP2, -4);
          }
          Rem -= 4;
        }
        if (Rem >= 2) {
          if (Size == 2 || Value == ARMEmitter::Reg::zr) {
            strh<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -2);
          } else {
            strh<ARMEmitter::IndexType::PRE>(VTMP2, TMP2, -2);
          }
          Rem -= 2;
        }
        if (Rem >= 1) {
          strb<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -1);
        }
      }

      MakeFinalAddress();
      return;
    }

    if (CTX->HostFeatures.SupportsMOPS && (SubRegSize == ARMEmitter::SubRegSize::i8Bit || Value == ARMEmitter::Reg::zr)) {
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, TotalBytes);
      if (IsBackwards) {
        const uint64_t BackDelta = TotalBytes - Size;
        if (Op->Prefix.IsInvalid()) {
          if (ARMEmitter::IsImmAddSub(BackDelta)) {
            sub(ARMEmitter::Size::i64Bit, TMP2, MemReg, static_cast<uint32_t>(BackDelta));
          } else {
            sub(TMP2, MemReg.X(), TMP1);
            add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
          }
        } else {
          SetupTMP2();
          if (ARMEmitter::IsImmAddSub(BackDelta)) {
            sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, static_cast<uint32_t>(BackDelta));
          } else {
            sub(TMP2, TMP2, TMP1);
            add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
          }
        }
      } else {
        SetupTMP2();
      }
      mrs(TMP3, ARMEmitter::SystemRegister::NZCV);
      setp(TMP2, TMP1, Value.X());
      setm(TMP2, TMP1, Value.X());
      sete(TMP2, TMP1, Value.X());
      msr(ARMEmitter::SystemRegister::NZCV, TMP3);
      MakeFinalAddress();
      return;
    }

    SetupTMP2(IsBackwards ? Size : 0);
    if (Value == ARMEmitter::Reg::zr) {
      movi(ARMEmitter::SubRegSize::i64Bit, VTMP2.Q(), 0);
    } else {
      dup(SubRegSize, VTMP2.Q(), Value);
    }

    LoadConstant(ARMEmitter::Size::i64Bit, TMP3, TotalBytes / 64);
    ARMEmitter::BackwardLabel Loop64 {};
    (void)Bind(&Loop64);
    if (IsBackwards) {
      stp<ARMEmitter::IndexType::PRE>(VTMP2.Q(), VTMP2.Q(), TMP2, -32);
      stp<ARMEmitter::IndexType::PRE>(VTMP2.Q(), VTMP2.Q(), TMP2, -32);
    } else {
      stp<ARMEmitter::IndexType::POST>(VTMP2.Q(), VTMP2.Q(), TMP2, 32);
      stp<ARMEmitter::IndexType::POST>(VTMP2.Q(), VTMP2.Q(), TMP2, 32);
    }
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &Loop64);

    const uint32_t Rem = static_cast<uint32_t>(TotalBytes % 64);
    if (!IsBackwards) {
      uint32_t Off = 0;
      if (Rem & 32) {
        stp<ARMEmitter::IndexType::OFFSET>(VTMP2.Q(), VTMP2.Q(), TMP2, Off);
        Off += 32;
      }
      if (Rem & 16) {
        str(VTMP2.Q(), TMP2, Off);
        Off += 16;
      }
      if (Rem & 8) {
        if (Size == 8 || Value == ARMEmitter::Reg::zr) {
          str(Value.X(), TMP2, Off);
        } else {
          str(VTMP2.D(), TMP2, Off);
        }
        Off += 8;
      }
      if (Rem & 4) {
        if (Size == 4 || Value == ARMEmitter::Reg::zr) {
          str(Value.W(), TMP2, Off);
        } else {
          str(VTMP2.S(), TMP2, Off);
        }
        Off += 4;
      }
      if (Rem & 2) {
        if (Size == 2 || Value == ARMEmitter::Reg::zr) {
          strh(Value.W(), TMP2, Off);
        } else {
          strh(VTMP2, TMP2, Off);
        }
        Off += 2;
      }
      if (Rem & 1) {
        strb(Value.W(), TMP2, Off);
      }
    } else {
      if (Rem & 32) {
        stp<ARMEmitter::IndexType::PRE>(VTMP2.Q(), VTMP2.Q(), TMP2, -32);
      }
      if (Rem & 16) {
        str<ARMEmitter::IndexType::PRE>(VTMP2.Q(), TMP2, -16);
      }
      if (Rem & 8) {
        if (Size == 8 || Value == ARMEmitter::Reg::zr) {
          str<ARMEmitter::IndexType::PRE>(Value.X(), TMP2, -8);
        } else {
          str<ARMEmitter::IndexType::PRE>(VTMP2.D(), TMP2, -8);
        }
      }
      if (Rem & 4) {
        if (Size == 4 || Value == ARMEmitter::Reg::zr) {
          str<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -4);
        } else {
          str<ARMEmitter::IndexType::PRE>(VTMP2.S(), TMP2, -4);
        }
      }
      if (Rem & 2) {
        if (Size == 2 || Value == ARMEmitter::Reg::zr) {
          strh<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -2);
        } else {
          strh<ARMEmitter::IndexType::PRE>(VTMP2, TMP2, -2);
        }
      }
      if (Rem & 1) {
        strb<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -1);
      }
    }

    MakeFinalAddress();
    return;
  }

  // Early exit if zero count.
  if (!LengthIsInline) {
    (void)cbz(ARMEmitter::Size::i64Bit, Length, &DoneInternal);
  }

  if (CTX->HostFeatures.SupportsMOPS) {
    const bool Is8Bit = SubRegSize == ARMEmitter::SubRegSize::i8Bit;

    // We can handle 8-bit memsets and any other size that happens
    // to be using an inlined zero value (resulting in the use of ZR).
    //
    // NOTE:
    // Strictly speaking, this can also be trivially expanded to handle other sizes
    // that happen to use any value that could fit inside a byte if the need
    // arises. This does increase branching and code generation, however, since
    // we'd still need to emit the fallback in the event a value for a larger size
    // falls outside the range of a byte instead of only generating the MOPS code.
    if (Is8Bit || Value == ARMEmitter::Reg::zr) {
      if (LengthIsInline) {
        LoadConstant(ARMEmitter::Size::i64Bit, TMP1, Is8Bit ? ConstLen : (ConstLen << FEXCore::ToUnderlying(SubRegSize)));
      } else if (!Is8Bit) {
        // Scale non-byte zeroing count directly into TMP1 (e.g. 64-bit count * 8).
        lsl(ARMEmitter::Size::i64Bit, TMP1, Length, FEXCore::ToUnderlying(SubRegSize));
      } else {
        mov(TMP1, Length.X());
      }

      // If backwards, adjust the starting address because set{p, m, e} memset forwards:
      // (address - count) + element size.
      if (IsBackwards && Op->Prefix.IsInvalid()) {
        sub(TMP2, MemReg.X(), TMP1);
        add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
      } else {
        SetupTMP2();
        if (IsBackwards) {
          sub(TMP2, TMP2, TMP1);
          add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
        }
      }

      // Unfortunately set operations fiddle with NZCV, so we need to preserve it.
      mrs(TMP3, ARMEmitter::SystemRegister::NZCV);
      setp(TMP2, TMP1, Value.X());
      setm(TMP2, TMP1, Value.X());
      sete(TMP2, TMP1, Value.X());
      msr(ARMEmitter::SystemRegister::NZCV, TMP3);

      (void)Bind(&DoneInternal);
      MakeFinalAddress();
      return;
    }
  }

  // For backwards fills, advance TMP2 to the exclusive high end of the first element so
  // pre-indexed stores walk monotonically downward in exact x86 DF=1 order.
  SetupTMP2(IsBackwards ? Size : 0);

  ARMEmitter::Register LenReg = Length;
  if (LengthIsInline) {
    LoadConstant(ARMEmitter::Size::i64Bit, TMP1, ConstLen);
    LenReg = TMP1.R();
  }

  // Replicate fill value into VTMP2 (use zero-latency movi when Value is zero).
  if (Value == ARMEmitter::Reg::zr) {
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP2.Q(), 0);
  } else {
    dup(SubRegSize, VTMP2.Q(), Value);
  }

  // Main 64-byte loop.
  ARMEmitter::ForwardLabel Tail64 {};
  ARMEmitter::BackwardLabel Loop64 {};
  lsr(ARMEmitter::Size::i64Bit, TMP3, LenReg, 6 - Shift);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &Tail64);

  (void)Bind(&Loop64);
  if (IsBackwards) {
    stp<ARMEmitter::IndexType::PRE>(VTMP2.Q(), VTMP2.Q(), TMP2, -32);
    stp<ARMEmitter::IndexType::PRE>(VTMP2.Q(), VTMP2.Q(), TMP2, -32);
  } else {
    stp<ARMEmitter::IndexType::POST>(VTMP2.Q(), VTMP2.Q(), TMP2, 32);
    stp<ARMEmitter::IndexType::POST>(VTMP2.Q(), VTMP2.Q(), TMP2, 32);
  }
  sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &Loop64);

  // Fast exit for exact 64-byte multiples (skip all tail checks without touching NZCV).
  and_(ARMEmitter::Size::i64Bit, TMP3, LenReg, (64 / Size) - 1);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &DoneInternal);

  (void)Bind(&Tail64);

  // Monotonic power-of-two tail decomposition for the remaining 0..(64 - Size) bytes:
  // every byte is written exactly once in direction order with zero NZCV clobbers.
  {
    ARMEmitter::ForwardLabel Skip32 {};
    (void)tbz(LenReg, 5 - Shift, &Skip32);
    if (IsBackwards) {
      stp<ARMEmitter::IndexType::PRE>(VTMP2.Q(), VTMP2.Q(), TMP2, -32);
    } else {
      stp<ARMEmitter::IndexType::POST>(VTMP2.Q(), VTMP2.Q(), TMP2, 32);
    }
    (void)Bind(&Skip32);
  }

  {
    ARMEmitter::ForwardLabel Skip16 {};
    (void)tbz(LenReg, 4 - Shift, &Skip16);
    if (IsBackwards) {
      str<ARMEmitter::IndexType::PRE>(VTMP2.Q(), TMP2, -16);
    } else {
      str<ARMEmitter::IndexType::POST>(VTMP2.Q(), TMP2, 16);
    }
    (void)Bind(&Skip16);
  }

  {
    ARMEmitter::ForwardLabel Skip8 {};
    (void)tbz(LenReg, 3 - Shift, &Skip8);
    if (IsBackwards) {
      if (Size == 8 || Value == ARMEmitter::Reg::zr) {
        str<ARMEmitter::IndexType::PRE>(Value.X(), TMP2, -8);
      } else {
        str<ARMEmitter::IndexType::PRE>(VTMP2.D(), TMP2, -8);
      }
    } else if (Size == 8) {
      str(Value.X(), TMP2, 0);
    } else if (Value == ARMEmitter::Reg::zr) {
      str<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::zr, TMP2, 8);
    } else {
      str<ARMEmitter::IndexType::POST>(VTMP2.D(), TMP2, 8);
    }
    (void)Bind(&Skip8);
  }

  if (Size <= 4) {
    ARMEmitter::ForwardLabel Skip4 {};
    (void)tbz(LenReg, 2 - Shift, &Skip4);
    if (IsBackwards) {
      if (Size == 4 || Value == ARMEmitter::Reg::zr) {
        str<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -4);
      } else {
        str<ARMEmitter::IndexType::PRE>(VTMP2.S(), TMP2, -4);
      }
    } else if (Size == 4) {
      str(Value.W(), TMP2, 0);
    } else if (Value == ARMEmitter::Reg::zr) {
      str<ARMEmitter::IndexType::POST>(ARMEmitter::WReg::zr, TMP2, 4);
    } else {
      str<ARMEmitter::IndexType::POST>(VTMP2.S(), TMP2, 4);
    }
    (void)Bind(&Skip4);
  }

  if (Size <= 2) {
    ARMEmitter::ForwardLabel Skip2 {};
    (void)tbz(LenReg, 1 - Shift, &Skip2);
    if (IsBackwards) {
      if (Size == 2 || Value == ARMEmitter::Reg::zr) {
        strh<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -2);
      } else {
        strh<ARMEmitter::IndexType::PRE>(VTMP2, TMP2, -2);
      }
    } else if (Size == 2) {
      strh(Value.W(), TMP2, 0);
    } else if (Value == ARMEmitter::Reg::zr) {
      strh<ARMEmitter::IndexType::POST>(ARMEmitter::Reg::zr, TMP2, 2);
    } else {
      strh<ARMEmitter::IndexType::POST>(VTMP2, TMP2, 2);
    }
    (void)Bind(&Skip2);
  }

  if (Size == 1) {
    ARMEmitter::ForwardLabel Skip1 {};
    (void)tbz(LenReg, 0, &Skip1);
    if (IsBackwards) {
      strb<ARMEmitter::IndexType::PRE>(Value.W(), TMP2, -1);
    } else {
      strb(Value.W(), TMP2, 0);
    }
    (void)Bind(&Skip1);
  }

  (void)Bind(&DoneInternal);
  MakeFinalAddress();
}

void Arm64JITCore::EmitMemSetBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  EmitMemSetBody(IROp, Node, -1);
}

DEF_OP(MemSet) {
  const auto Op = IROp->C<IR::IROp_MemSet>();

  uint64_t DirectionConstant;
  const bool DirectionIsInline = IsInlineConstant(Op->Direction, &DirectionConstant);
  ARMEmitter::Register DirectionReg = ARMEmitter::Reg::r0;
  if (!DirectionIsInline) {
    DirectionReg = GetReg(Op->Direction);
  }

  // If Direction > 0 then:
  //   MemReg is incremented (by size)
  // else:
  //   MemReg is decremented (by size)
  //
  // Counter is decremented regardless.

  if (DirectionIsInline) {
    LOGMAN_THROW_A_FMT(DirectionConstant == 1 || DirectionConstant == -1, "unexpected direction");
    EmitMemSetBody(IROp, Node, static_cast<int32_t>(DirectionConstant));
  } else {
    const size_t DF1StubIdx = PendingOpStubs.size();
    AddOpStub(&Arm64JITCore::EmitMemSetBackwardStub, IROp, Node);
    tbnz_OrRestart(DirectionReg, 1, &PendingOpStubs[DF1StubIdx].ColdLabel);

    EmitMemSetBody(IROp, Node, 1);

    BindOrRestart(&PendingOpStubs[DF1StubIdx].ResumeLabel);
  }
}

void Arm64JITCore::EmitMemCpyOverlapBody(const IR::IROp_Header* IROp, int32_t Direction) {
  const auto Op = IROp->C<IR::IROp_MemCpy>();
  const auto Size = IR::OpSizeToSize(Op->Size);
  const auto Shift = FEXCore::ilog2(Size);
  const bool IsBackwards = Direction == -1;
  const int32_t SizeDirection = static_cast<int32_t>(Size) * Direction;

  uint64_t ConstLen {};
  if (IsInlineConstant(Op->Length, &ConstLen)) {
    LoadConstant(ARMEmitter::Size::i64Bit, TMP1, ConstLen);
  } else {
    mov(TMP1, GetReg(Op->Length).X());
  }
  mov(TMP2, GetReg(Op->Dest).X());
  mov(TMP3, GetReg(Op->Src).X());

  auto CopyElem = [this](uint32_t OpSize, int32_t Step) {
    switch (OpSize) {
    case 1:
      ldrb<ARMEmitter::IndexType::POST>(TMP4.W(), TMP3, Step);
      strb<ARMEmitter::IndexType::POST>(TMP4.W(), TMP2, Step);
      break;
    case 2:
      ldrh<ARMEmitter::IndexType::POST>(TMP4.W(), TMP3, Step);
      strh<ARMEmitter::IndexType::POST>(TMP4.W(), TMP2, Step);
      break;
    case 4:
      ldr<ARMEmitter::IndexType::POST>(TMP4.W(), TMP3, Step);
      str<ARMEmitter::IndexType::POST>(TMP4.W(), TMP2, Step);
      break;
    case 8:
      ldr<ARMEmitter::IndexType::POST>(TMP4, TMP3, Step);
      str<ARMEmitter::IndexType::POST>(TMP4, TMP2, Step);
      break;
    default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, OpSize); break;
    }
  };

  auto EmitSub16Tail = [&](uint32_t MaxTailWidth) {
    if (MaxTailWidth >= 8) {
      ARMEmitter::ForwardLabel Skip8 {};
      (void)tbz(TMP1, 3 - Shift, &Skip8);
      if (IsBackwards) {
        ldr<ARMEmitter::IndexType::PRE>(TMP4, TMP3, -8);
        str<ARMEmitter::IndexType::PRE>(TMP4, TMP2, -8);
      } else if (Size == 8) {
        ldr(TMP4, TMP3, 0);
        str(TMP4, TMP2, 0);
      } else {
        ldr<ARMEmitter::IndexType::POST>(TMP4, TMP3, 8);
        str<ARMEmitter::IndexType::POST>(TMP4, TMP2, 8);
      }
      (void)Bind(&Skip8);
    }

    if (MaxTailWidth >= 4 && Size <= 4) {
      ARMEmitter::ForwardLabel Skip4 {};
      (void)tbz(TMP1, 2 - Shift, &Skip4);
      if (IsBackwards) {
        ldr<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP3, -4);
        str<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP2, -4);
      } else if (Size == 4) {
        ldr(TMP4.W(), TMP3, 0);
        str(TMP4.W(), TMP2, 0);
      } else {
        ldr<ARMEmitter::IndexType::POST>(TMP4.W(), TMP3, 4);
        str<ARMEmitter::IndexType::POST>(TMP4.W(), TMP2, 4);
      }
      (void)Bind(&Skip4);
    }

    if (MaxTailWidth >= 2 && Size <= 2) {
      ARMEmitter::ForwardLabel Skip2 {};
      (void)tbz(TMP1, 1 - Shift, &Skip2);
      if (IsBackwards) {
        ldrh<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP3, -2);
        strh<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP2, -2);
      } else if (Size == 2) {
        ldrh(TMP4.W(), TMP3, 0);
        strh(TMP4.W(), TMP2, 0);
      } else {
        ldrh<ARMEmitter::IndexType::POST>(TMP4.W(), TMP3, 2);
        strh<ARMEmitter::IndexType::POST>(TMP4.W(), TMP2, 2);
      }
      (void)Bind(&Skip2);
    }

    if (Size == 1) {
      ARMEmitter::ForwardLabel Skip1 {};
      (void)tbz(TMP1, 0, &Skip1);
      if (IsBackwards) {
        ldrb<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP3, -1);
        strb<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP2, -1);
      } else {
        ldrb(TMP4.W(), TMP3, 0);
        strb(TMP4.W(), TMP2, 0);
      }
      (void)Bind(&Skip1);
    }
  };

  ARMEmitter::ForwardLabel Path16 {};
  ARMEmitter::ForwardLabel LessThan16 {};
  ARMEmitter::ForwardLabel ScalarLoop {};
  ARMEmitter::ForwardLabel DoneOverlap {};

  // Entry precondition: 0 <= DirectedDiff < 32 and TMP1 > 0.
  if (IsBackwards) {
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP3, TMP2); // Src - Dest
  } else {
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP2, TMP3); // Dest - Src
  }

  // DirectedDiff == 0 (self-copy) or 16 <= DirectedDiff < 32: 16B chunks preserve exact x86 semantics.
  (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &Path16);
  (void)tbz(TMP4, 4, &LessThan16);

  (void)Bind(&Path16);
  if (IsBackwards) {
    add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, Size);
  }
  {
    ARMEmitter::ForwardLabel Tail16 {};
    ARMEmitter::BackwardLabel Loop16 {};
    lsr(ARMEmitter::Size::i64Bit, TMP4, TMP1, 4 - Shift);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &Tail16);
    (void)Bind(&Loop16);
    if (IsBackwards) {
      ldr<ARMEmitter::IndexType::PRE>(VTMP1.Q(), TMP3, -16);
      str<ARMEmitter::IndexType::PRE>(VTMP1.Q(), TMP2, -16);
    } else {
      ldr<ARMEmitter::IndexType::POST>(VTMP1.Q(), TMP3, 16);
      str<ARMEmitter::IndexType::POST>(VTMP1.Q(), TMP2, 16);
    }
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &Loop16);
    (void)Bind(&Tail16);
  }
  EmitSub16Tail(8);
  (void)b(&DoneOverlap);

  (void)Bind(&LessThan16);
  if (Size < 8) {
    // 8 <= DirectedDiff < 16: 8B chunks preserve exact x86 semantics.
    (void)tbz(TMP4, 3, &ScalarLoop);
    if (IsBackwards) {
      add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
      add(ARMEmitter::Size::i64Bit, TMP3, TMP3, Size);
    }
    {
      ARMEmitter::ForwardLabel Tail8 {};
      ARMEmitter::BackwardLabel Loop8 {};
      lsr(ARMEmitter::Size::i64Bit, TMP4, TMP1, 3 - Shift);
      (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &Tail8);
      (void)Bind(&Loop8);
      if (IsBackwards) {
        ldr<ARMEmitter::IndexType::PRE>(VTMP1.D(), TMP3, -8);
        str<ARMEmitter::IndexType::PRE>(VTMP1.D(), TMP2, -8);
      } else {
        ldr<ARMEmitter::IndexType::POST>(VTMP1.D(), TMP3, 8);
        str<ARMEmitter::IndexType::POST>(VTMP1.D(), TMP2, 8);
      }
      sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, 1);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &Loop8);
      (void)Bind(&Tail8);
    }
    EmitSub16Tail(4);
    (void)b(&DoneOverlap);
  }

  (void)Bind(&ScalarLoop);
  {
    ARMEmitter::BackwardLabel AgainScalar {};
    (void)Bind(&AgainScalar);
    CopyElem(Size, SizeDirection);
    sub(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &AgainScalar);
  }

  (void)Bind(&DoneOverlap);
}

void Arm64JITCore::EmitMemCpyBody(const IR::IROp_Header* IROp, IR::Ref Node, int32_t Direction, bool OutlineOverlap) {
  const auto Op = IROp->C<IR::IROp_MemCpy>();

  const bool IsAtomic = CTX->IsMemcpyAtomicTSOEnabled();
  const auto Size = IR::OpSizeToSize(Op->Size);
  const auto Shift = FEXCore::ilog2(Size);
  const auto MemRegDest = GetReg(Op->Dest);
  const auto MemRegSrc = GetReg(Op->Src);
  uint64_t ConstLen {};
  const bool LengthIsInline = IsInlineConstant(Op->Length, &ConstLen);
  const auto Length = LengthIsInline ? ARMEmitter::Reg::r0 : GetReg(Op->Length);
  const auto Dst0 = GetReg(Op->OutDstAddress);
  const auto Dst1 = GetReg(Op->OutSrcAddress);

  const int32_t SizeDirection = static_cast<int32_t>(Size) * Direction;
  const bool IsBackwards = Direction == -1;

  auto MemCpyTSO = [this](uint32_t OpSize, int32_t Step) {
    if (CTX->HostFeatures.SupportsRCPC) {
      if (OpSize == 1) {
        // 8bit load is always aligned to natural alignment
        ldaprb(TMP4.W(), TMP3);
        stlrb(TMP4.W(), TMP2);
      } else {
        switch (OpSize) {
        case 2: ldaprh(TMP4.W(), TMP3); break;
        case 4: ldapr(TMP4.W(), TMP3); break;
        case 8: ldapr(TMP4, TMP3); break;
        default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, Step); break;
        }

        // Placeholders for backpatching barriers (one per load/store)
        nop();
        nop();

        switch (OpSize) {
        case 2: stlrh(TMP4.W(), TMP2); break;
        case 4: stlr(TMP4.W(), TMP2); break;
        case 8: stlr(TMP4, TMP2); break;
        default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, Step); break;
        }
      }
    } else {
      if (OpSize == 1) {
        // 8bit load is always aligned to natural alignment
        ldarb(TMP4.W(), TMP3);
        stlrb(TMP4.W(), TMP2);
      } else {
        switch (OpSize) {
        case 2: ldarh(TMP4.W(), TMP3); break;
        case 4: ldar(TMP4.W(), TMP3); break;
        case 8: ldar(TMP4, TMP3); break;
        default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, Step); break;
        }

        // Placeholders for backpatching barriers (one per load/store)
        nop();
        nop();

        switch (OpSize) {
        case 2: stlrh(TMP4.W(), TMP2); break;
        case 4: stlr(TMP4.W(), TMP2); break;
        case 8: stlr(TMP4, TMP2); break;
        default: LOGMAN_MSG_A_FMT("Unhandled {} size: {}", __func__, Step); break;
        }
      }
    }

    if (Step >= 0) {
      add(ARMEmitter::Size::i64Bit, TMP2, TMP2, OpSize);
      add(ARMEmitter::Size::i64Bit, TMP3, TMP3, OpSize);
    } else {
      sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, OpSize);
      sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, OpSize);
    }
  };

  auto EmitUpdateAddr = [&](ARMEmitter::Register Out, ARMEmitter::Register Base, ARMEmitter::Register Len) {
    if (IsBackwards) {
      switch (Size) {
      case 1: sub(Out.X(), Base.X(), Len.X()); break;
      case 2:
      case 4:
      case 8: sub(Out.X(), Base.X(), Len.X(), ARMEmitter::ShiftType::LSL, Shift); break;
      default: LOGMAN_MSG_A_FMT("Unhandled MemCpy size: {}", Size); break;
      }
    } else {
      switch (Size) {
      case 1: add(Out.X(), Base.X(), Len.X()); break;
      case 2:
      case 4:
      case 8: add(Out.X(), Base.X(), Len.X(), ARMEmitter::ShiftType::LSL, Shift); break;
      default: LOGMAN_MSG_A_FMT("Unhandled MemCpy size: {}", Size); break;
      }
    }
  };

  auto FinalizeAddresses = [&] {
    if (LengthIsInline) {
      const uint64_t ByteDelta = ConstLen << Shift;
      const bool FitsAddSub = ARMEmitter::IsImmAddSub(ByteDelta);
      auto EmitConstDelta = [&](ARMEmitter::Register Out, ARMEmitter::Register Base) {
        if (ByteDelta == 0) {
          if (Out != Base) {
            mov(Out.X(), Base.X());
          }
        } else if (FitsAddSub) {
          if (IsBackwards) {
            sub(ARMEmitter::Size::i64Bit, Out, Base, static_cast<uint32_t>(ByteDelta));
          } else {
            add(ARMEmitter::Size::i64Bit, Out, Base, static_cast<uint32_t>(ByteDelta));
          }
        } else {
          if (IsBackwards) {
            sub(Out.X(), Base.X(), TMP4);
          } else {
            add(Out.X(), Base.X(), TMP4);
          }
        }
      };
      if (ByteDelta != 0 && !FitsAddSub) {
        LoadConstant(ARMEmitter::Size::i64Bit, TMP4, ByteDelta);
      }
      if (Dst0 != MemRegSrc) {
        EmitConstDelta(Dst0, MemRegDest);
        EmitConstDelta(Dst1, MemRegSrc);
      } else if (Dst1 != MemRegDest && Dst0 != Dst1) {
        EmitConstDelta(Dst1, MemRegSrc);
        EmitConstDelta(Dst0, MemRegDest);
      } else {
        mov(TMP1, MemRegDest.X());
        mov(TMP2, MemRegSrc.X());
        EmitConstDelta(Dst0, TMP1.R());
        EmitConstDelta(Dst1, TMP2.R());
      }
      return;
    }

    if (Dst0 != MemRegSrc && Dst0 != Length) {
      EmitUpdateAddr(Dst0, MemRegDest, Length);
      EmitUpdateAddr(Dst1, MemRegSrc, Length);
    } else if (Dst1 != MemRegDest && Dst1 != Length && Dst0 != Dst1) {
      EmitUpdateAddr(Dst1, MemRegSrc, Length);
      EmitUpdateAddr(Dst0, MemRegDest, Length);
    } else {
      // Needs to use temporaries just in case of overwrite
      mov(TMP1, MemRegDest.X());
      mov(TMP2, MemRegSrc.X());
      mov(TMP3, Length.X());
      EmitUpdateAddr(Dst0, TMP1.R(), TMP3.R());
      EmitUpdateAddr(Dst1, TMP2.R(), TMP3.R());
    }
  };

  auto Copy32 = [&] {
    if (IsBackwards) {
      if (!CTX->HostFeatures.HasSlowVectorPairLoads) {
        ldp<ARMEmitter::IndexType::PRE>(VTMP1.Q(), VTMP2.Q(), TMP3, -32);
      } else {
        sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 32);
        ldr(VTMP1.Q(), TMP3, 0);
        ldr(VTMP2.Q(), TMP3, 16);
      }
      stp<ARMEmitter::IndexType::PRE>(VTMP1.Q(), VTMP2.Q(), TMP2, -32);
    } else {
      LoadVectorPairPostIndex(VTMP1, VTMP2, TMP3.R(), 32);
      stp<ARMEmitter::IndexType::POST>(VTMP1.Q(), VTMP2.Q(), TMP2, 32);
    }
  };

  auto Copy64 = [&] {
    if (!CTX->HostFeatures.HasSlowVectorPairLoads) {
      Copy32();
      Copy32();
      return;
    }
    // Fuse the two 32-byte source pointer updates into one +/-64 update while preserving
    // chunk store-before-next-load overlap safety and identical fault ordering.
    if (IsBackwards) {
      sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 64);
      ldr(VTMP1.Q(), TMP3, 32);
      ldr(VTMP2.Q(), TMP3, 48);
      stp<ARMEmitter::IndexType::PRE>(VTMP1.Q(), VTMP2.Q(), TMP2, -32);
      ldr(VTMP1.Q(), TMP3, 0);
      ldr(VTMP2.Q(), TMP3, 16);
      stp<ARMEmitter::IndexType::PRE>(VTMP1.Q(), VTMP2.Q(), TMP2, -32);
    } else {
      ldr(VTMP1.Q(), TMP3, 0);
      ldr(VTMP2.Q(), TMP3, 16);
      stp<ARMEmitter::IndexType::POST>(VTMP1.Q(), VTMP2.Q(), TMP2, 32);
      ldr(VTMP1.Q(), TMP3, 32);
      ldr(VTMP2.Q(), TMP3, 48);
      add(ARMEmitter::Size::i64Bit, TMP3, TMP3, 64);
      stp<ARMEmitter::IndexType::POST>(VTMP1.Q(), VTMP2.Q(), TMP2, 32);
    }
  };

  if (LengthIsInline && ConstLen == 0) {
    FinalizeAddresses();
    return;
  }

  ARMEmitter::ForwardLabel DoneInternal {};

  if (IsAtomic) {
    if (LengthIsInline) {
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, ConstLen);
    } else {
      mov(TMP1, Length.X());
      (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &DoneInternal);
    }
    mov(TMP2, MemRegDest.X());
    mov(TMP3, MemRegSrc.X());

    ARMEmitter::BackwardLabel AgainInternal {};
    (void)Bind(&AgainInternal);
    MemCpyTSO(Size, SizeDirection);
    sub(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &AgainInternal);

    (void)Bind(&DoneInternal);
    FinalizeAddresses();
    return;
  }

  const bool HasSmallConstLen = LengthIsInline && ConstLen <= (1ULL << 56);
  if (HasSmallConstLen) {
    const uint64_t TotalBytes = ConstLen * Size;

    // Single element: load-before-store preserves exact semantics even with overlapping addresses.
    if (ConstLen == 1) {
      switch (Size) {
      case 1:
        ldrb(TMP4.W(), MemRegSrc, 0);
        strb(TMP4.W(), MemRegDest, 0);
        break;
      case 2:
        ldrh(TMP4.W(), MemRegSrc, 0);
        strh(TMP4.W(), MemRegDest, 0);
        break;
      case 4:
        ldr(TMP4.W(), MemRegSrc, 0);
        str(TMP4.W(), MemRegDest, 0);
        break;
      case 8:
        ldr(TMP4, MemRegSrc, 0);
        str(TMP4, MemRegDest, 0);
        break;
      default: LOGMAN_MSG_A_FMT("Unhandled MemCpy size: {}", Size); break;
      }
      FinalizeAddresses();
      return;
    }

    if (TotalBytes <= 128) {
      const uint32_t OverlapShift = TotalBytes >= 32 ? 5 : TotalBytes >= 16 ? 4 : TotalBytes >= 8 ? 3 : TotalBytes >= 4 ? 2 : 1;
      if (IsBackwards) {
        sub(ARMEmitter::Size::i64Bit, TMP4, MemRegSrc, MemRegDest);
      } else {
        sub(ARMEmitter::Size::i64Bit, TMP4, MemRegDest, MemRegSrc);
      }
      lsr(ARMEmitter::Size::i64Bit, TMP4, TMP4, OverlapShift);

      ARMEmitter::ForwardLabel InlineOverlapLabel {};
      size_t OverlapStubIdx = 0;
      if (OutlineOverlap) {
        OverlapStubIdx = PendingOpStubs.size();
        AddOpStub(IsBackwards ? &Arm64JITCore::EmitMemCpyBackwardOverlapStub : &Arm64JITCore::EmitMemCpyForwardOverlapStub, IROp, Node);
        cbz_OrRestart(ARMEmitter::Size::i64Bit, TMP4, &PendingOpStubs[OverlapStubIdx].ColdLabel);
      } else {
        (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &InlineOverlapLabel);
      }

      uint32_t Rem = static_cast<uint32_t>(TotalBytes);
      if (!IsBackwards) {
        uint32_t Off = 0;
        while (Rem >= 32) {
          LoadVectorPair(VTMP1, VTMP2, MemRegSrc, Off);
          stp<ARMEmitter::IndexType::OFFSET>(VTMP1.Q(), VTMP2.Q(), MemRegDest, Off);
          Off += 32;
          Rem -= 32;
        }
        if (Rem >= 16) {
          ldr(VTMP1.Q(), MemRegSrc, Off);
          str(VTMP1.Q(), MemRegDest, Off);
          Off += 16;
          Rem -= 16;
        }
        if (Rem >= 8) {
          ldr(TMP4, MemRegSrc, Off);
          str(TMP4, MemRegDest, Off);
          Off += 8;
          Rem -= 8;
        }
        if (Rem >= 4) {
          ldr(TMP4.W(), MemRegSrc, Off);
          str(TMP4.W(), MemRegDest, Off);
          Off += 4;
          Rem -= 4;
        }
        if (Rem >= 2) {
          ldrh(TMP4.W(), MemRegSrc, Off);
          strh(TMP4.W(), MemRegDest, Off);
          Off += 2;
          Rem -= 2;
        }
        if (Rem >= 1) {
          ldrb(TMP4.W(), MemRegSrc, Off);
          strb(TMP4.W(), MemRegDest, Off);
        }
      } else {
        ARMEmitter::Register BaseDest = MemRegDest;
        ARMEmitter::Register BaseSrc = MemRegSrc;
        int32_t Off = static_cast<int32_t>(Size);
        if (TotalBytes >= 32) {
          add(ARMEmitter::Size::i64Bit, TMP2, MemRegDest.X(), Size);
          add(ARMEmitter::Size::i64Bit, TMP3, MemRegSrc.X(), Size);
          BaseDest = TMP2;
          BaseSrc = TMP3;
          Off = 0;
        }
        while (Rem >= 32) {
          Off -= 32;
          LoadVectorPair(VTMP1, VTMP2, BaseSrc, Off);
          stp<ARMEmitter::IndexType::OFFSET>(VTMP1.Q(), VTMP2.Q(), BaseDest, Off);
          Rem -= 32;
        }
        if (Rem >= 16) {
          Off -= 16;
          ldur(VTMP1.Q(), BaseSrc, Off);
          stur(VTMP1.Q(), BaseDest, Off);
          Rem -= 16;
        }
        if (Rem >= 8) {
          Off -= 8;
          ldur(TMP4, BaseSrc, Off);
          stur(TMP4, BaseDest, Off);
          Rem -= 8;
        }
        if (Rem >= 4) {
          Off -= 4;
          ldur(TMP4.W(), BaseSrc, Off);
          stur(TMP4.W(), BaseDest, Off);
          Rem -= 4;
        }
        if (Rem >= 2) {
          Off -= 2;
          ldurh(TMP4.W(), BaseSrc, Off);
          sturh(TMP4.W(), BaseDest, Off);
          Rem -= 2;
        }
        if (Rem >= 1) {
          Off -= 1;
          ldurb(TMP4.W(), BaseSrc, Off);
          sturb(TMP4.W(), BaseDest, Off);
        }
      }

      if (!OutlineOverlap) {
        (void)b(&DoneInternal);
        (void)Bind(&InlineOverlapLabel);
        EmitMemCpyOverlapBody(IROp, Direction);
        (void)Bind(&DoneInternal);
      } else {
        BindOrRestart(&PendingOpStubs[OverlapStubIdx].ResumeLabel);
      }
      FinalizeAddresses();
      return;
    }

    if (CTX->HostFeatures.SupportsMOPS && ARMEmitter::IsImmAddSub(TotalBytes)) {
      ARMEmitter::ForwardLabel OverlapCase {};
      mrs(TMP4, ARMEmitter::SystemRegister::NZCV);
      sub(ARMEmitter::Size::i64Bit, TMP1, MemRegDest, MemRegSrc);
      cmp(ARMEmitter::Size::i64Bit, TMP1, static_cast<uint32_t>(TotalBytes));
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, TotalBytes);
      if (CTX->HostFeatures.SupportsHBC) {
        (void)bc(ARMEmitter::Condition::CC_LT, &OverlapCase);
      } else {
        (void)b(ARMEmitter::Condition::CC_LT, &OverlapCase);
      }
      if (IsBackwards) {
        const uint64_t BackDelta = TotalBytes - Size;
        if (ARMEmitter::IsImmAddSub(BackDelta)) {
          sub(ARMEmitter::Size::i64Bit, TMP2, MemRegDest, static_cast<uint32_t>(BackDelta));
          sub(ARMEmitter::Size::i64Bit, TMP3, MemRegSrc, static_cast<uint32_t>(BackDelta));
        } else {
          sub(ARMEmitter::Size::i64Bit, TMP2, MemRegDest, TMP1);
          sub(ARMEmitter::Size::i64Bit, TMP3, MemRegSrc, TMP1);
          add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
          add(ARMEmitter::Size::i64Bit, TMP3, TMP3, Size);
        }
      } else {
        mov(TMP2, MemRegDest.X());
        mov(TMP3, MemRegSrc.X());
      }
      cpyfp(TMP2, TMP3, TMP1);
      cpyfm(TMP2, TMP3, TMP1);
      cpyfe(TMP2, TMP3, TMP1);
      msr(ARMEmitter::SystemRegister::NZCV, TMP4);
      (void)b(&DoneInternal);
      (void)Bind(&OverlapCase);
      msr(ARMEmitter::SystemRegister::NZCV, TMP4);
    }

    if (IsBackwards) {
      sub(ARMEmitter::Size::i64Bit, TMP4, MemRegSrc, MemRegDest);
    } else {
      sub(ARMEmitter::Size::i64Bit, TMP4, MemRegDest, MemRegSrc);
    }
    lsr(ARMEmitter::Size::i64Bit, TMP4, TMP4, 5);

    ARMEmitter::ForwardLabel InlineOverlapLabel {};
    size_t OverlapStubIdx = 0;
    if (OutlineOverlap) {
      OverlapStubIdx = PendingOpStubs.size();
      AddOpStub(IsBackwards ? &Arm64JITCore::EmitMemCpyBackwardOverlapStub : &Arm64JITCore::EmitMemCpyForwardOverlapStub, IROp, Node);
      cbz_OrRestart(ARMEmitter::Size::i64Bit, TMP4, &PendingOpStubs[OverlapStubIdx].ColdLabel);
    } else {
      (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &InlineOverlapLabel);
    }

    if (IsBackwards) {
      add(ARMEmitter::Size::i64Bit, TMP2, MemRegDest.X(), Size);
      add(ARMEmitter::Size::i64Bit, TMP3, MemRegSrc.X(), Size);
    } else {
      mov(TMP2, MemRegDest.X());
      mov(TMP3, MemRegSrc.X());
    }

    LoadConstant(ARMEmitter::Size::i64Bit, TMP4, TotalBytes / 64);
    ARMEmitter::BackwardLabel Loop64 {};
    (void)Bind(&Loop64);
    Copy64();
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &Loop64);

    const uint32_t Rem = static_cast<uint32_t>(TotalBytes % 64);
    if (!IsBackwards) {
      uint32_t Off = 0;
      if (Rem & 32) {
        LoadVectorPair(VTMP1, VTMP2, TMP3.R(), Off);
        stp<ARMEmitter::IndexType::OFFSET>(VTMP1.Q(), VTMP2.Q(), TMP2, Off);
        Off += 32;
      }
      if (Rem & 16) {
        ldr(VTMP1.Q(), TMP3, Off);
        str(VTMP1.Q(), TMP2, Off);
        Off += 16;
      }
      if (Rem & 8) {
        ldr(TMP4, TMP3, Off);
        str(TMP4, TMP2, Off);
        Off += 8;
      }
      if (Rem & 4) {
        ldr(TMP4.W(), TMP3, Off);
        str(TMP4.W(), TMP2, Off);
        Off += 4;
      }
      if (Rem & 2) {
        ldrh(TMP4.W(), TMP3, Off);
        strh(TMP4.W(), TMP2, Off);
        Off += 2;
      }
      if (Rem & 1) {
        ldrb(TMP4.W(), TMP3, Off);
        strb(TMP4.W(), TMP2, Off);
      }
    } else {
      int32_t Off = 0;
      if (Rem & 32) {
        Off -= 32;
        LoadVectorPair(VTMP1, VTMP2, TMP3.R(), Off);
        stp<ARMEmitter::IndexType::OFFSET>(VTMP1.Q(), VTMP2.Q(), TMP2, Off);
      }
      if (Rem & 16) {
        Off -= 16;
        ldur(VTMP1.Q(), TMP3, Off);
        stur(VTMP1.Q(), TMP2, Off);
      }
      if (Rem & 8) {
        Off -= 8;
        ldur(TMP4, TMP3, Off);
        stur(TMP4, TMP2, Off);
      }
      if (Rem & 4) {
        Off -= 4;
        ldur(TMP4.W(), TMP3, Off);
        stur(TMP4.W(), TMP2, Off);
      }
      if (Rem & 2) {
        Off -= 2;
        ldurh(TMP4.W(), TMP3, Off);
        sturh(TMP4.W(), TMP2, Off);
      }
      if (Rem & 1) {
        Off -= 1;
        ldurb(TMP4.W(), TMP3, Off);
        sturb(TMP4.W(), TMP2, Off);
      }
    }

    if (!OutlineOverlap) {
      (void)b(&DoneInternal);
      (void)Bind(&InlineOverlapLabel);
      EmitMemCpyOverlapBody(IROp, Direction);
    }

    (void)Bind(&DoneInternal);
    if (OutlineOverlap) {
      BindOrRestart(&PendingOpStubs[OverlapStubIdx].ResumeLabel);
    }
    FinalizeAddresses();
    return;
  }

  // Early exit if zero count.
  if (!LengthIsInline) {
    (void)cbz(ARMEmitter::Size::i64Bit, Length, &DoneInternal);
  }
  mov(TMP2, MemRegDest.X());
  mov(TMP3, MemRegSrc.X());

  if (CTX->HostFeatures.SupportsMOPS && !LengthIsInline) {
    // In the event we have an overlap (gross), we need to fall back
    // to the non-mops copy handler. Since the overlap check needs to
    // make use of NZCV, we need to save it. This can be avoided with
    // ARMv9.6+'s FEAT_CMPBR, but alas, we don't have access to that right now.
    ARMEmitter::ForwardLabel OverlapCase {};
    mrs(TMP4, ARMEmitter::SystemRegister::NZCV);
    sub(ARMEmitter::Size::i64Bit, TMP1, TMP2, TMP3);
    // Length counts elements, while the distance is in bytes.
    cmp(ARMEmitter::Size::i64Bit, TMP1, Length.X(), ARMEmitter::ShiftType::LSL, Shift);
    // Materialize byte count directly into TMP1 before the branch (LSL/MOV preserve NZCV).
    if (Size > 1) {
      lsl(ARMEmitter::Size::i64Bit, TMP1, Length, Shift);
    } else {
      mov(TMP1, Length.X());
    }
    if (CTX->HostFeatures.SupportsHBC) {
      (void)bc(ARMEmitter::Condition::CC_LT, &OverlapCase);
    } else {
      (void)b(ARMEmitter::Condition::CC_LT, &OverlapCase);
    }

    // Adjust addresses so that we treat the backward copy as a forward copy.
    if (IsBackwards) {
      sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1);
      sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP1);
      add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
      add(ARMEmitter::Size::i64Bit, TMP3, TMP3, Size);
    }

    // Unfortunately copy operations fiddle with NZCV, so we need to preserve it.
    cpyfp(TMP2, TMP3, TMP1);
    cpyfm(TMP2, TMP3, TMP1);
    cpyfe(TMP2, TMP3, TMP1);
    msr(ARMEmitter::SystemRegister::NZCV, TMP4);

    (void)b(&DoneInternal);

    // Turns out we overlap and need to fall back. Make sure to restore NZCV.
    (void)Bind(&OverlapCase);
    msr(ARMEmitter::SystemRegister::NZCV, TMP4);
  }

  // Directional overlap guard: for DF=0, monotonic chunks up to 32B are exact whenever
  // (uint64_t)(Dest - Src) >= 32 (covering disjoint buffers and all Dest < Src);
  // for DF=1, whenever (uint64_t)(Src - Dest) >= 32 (covering disjoint and all Dest > Src).
  if (IsBackwards) {
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP3, TMP2);
  } else {
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP2, TMP3);
  }
  lsr(ARMEmitter::Size::i64Bit, TMP4, TMP4, 5);

  ARMEmitter::ForwardLabel InlineOverlapLabel {};
  size_t OverlapStubIdx = 0;
  if (OutlineOverlap) {
    OverlapStubIdx = PendingOpStubs.size();
    AddOpStub(IsBackwards ? &Arm64JITCore::EmitMemCpyBackwardOverlapStub : &Arm64JITCore::EmitMemCpyForwardOverlapStub, IROp, Node);
    cbz_OrRestart(ARMEmitter::Size::i64Bit, TMP4, &PendingOpStubs[OverlapStubIdx].ColdLabel);
  } else {
    (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &InlineOverlapLabel);
  }

  ARMEmitter::Register LenReg = Length;
  if (LengthIsInline) {
    LoadConstant(ARMEmitter::Size::i64Bit, TMP1, ConstLen);
    LenReg = TMP1.R();
  }

  if (IsBackwards) {
    add(ARMEmitter::Size::i64Bit, TMP2, TMP2, Size);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, Size);
  }

  // Main 64-byte loop (two 32-byte chunks; each 32-byte store completes before the next load).
  ARMEmitter::ForwardLabel Tail64 {};
  ARMEmitter::BackwardLabel Loop64 {};
  lsr(ARMEmitter::Size::i64Bit, TMP4, LenReg, 6 - Shift);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &Tail64);

  (void)Bind(&Loop64);
  Copy64();
  sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, 1);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP4, &Loop64);

  // Fast exit for exact 64-byte multiples (skip all tail checks without touching NZCV).
  and_(ARMEmitter::Size::i64Bit, TMP4, LenReg, (64 / Size) - 1);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &DoneInternal);

  (void)Bind(&Tail64);

  // Monotonic power-of-two tail decomposition for the remaining 0..(64 - Size) bytes.
  {
    ARMEmitter::ForwardLabel Skip32 {};
    (void)tbz(LenReg, 5 - Shift, &Skip32);
    Copy32();
    (void)Bind(&Skip32);
  }

  {
    ARMEmitter::ForwardLabel Skip16 {};
    (void)tbz(LenReg, 4 - Shift, &Skip16);
    if (IsBackwards) {
      ldr<ARMEmitter::IndexType::PRE>(VTMP1.Q(), TMP3, -16);
      str<ARMEmitter::IndexType::PRE>(VTMP1.Q(), TMP2, -16);
    } else {
      ldr<ARMEmitter::IndexType::POST>(VTMP1.Q(), TMP3, 16);
      str<ARMEmitter::IndexType::POST>(VTMP1.Q(), TMP2, 16);
    }
    (void)Bind(&Skip16);
  }

  {
    ARMEmitter::ForwardLabel Skip8 {};
    (void)tbz(LenReg, 3 - Shift, &Skip8);
    if (IsBackwards) {
      ldr<ARMEmitter::IndexType::PRE>(TMP4, TMP3, -8);
      str<ARMEmitter::IndexType::PRE>(TMP4, TMP2, -8);
    } else if (Size == 8) {
      ldr(TMP4, TMP3, 0);
      str(TMP4, TMP2, 0);
    } else {
      ldr<ARMEmitter::IndexType::POST>(TMP4, TMP3, 8);
      str<ARMEmitter::IndexType::POST>(TMP4, TMP2, 8);
    }
    (void)Bind(&Skip8);
  }

  if (Size <= 4) {
    ARMEmitter::ForwardLabel Skip4 {};
    (void)tbz(LenReg, 2 - Shift, &Skip4);
    if (IsBackwards) {
      ldr<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP3, -4);
      str<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP2, -4);
    } else if (Size == 4) {
      ldr(TMP4.W(), TMP3, 0);
      str(TMP4.W(), TMP2, 0);
    } else {
      ldr<ARMEmitter::IndexType::POST>(TMP4.W(), TMP3, 4);
      str<ARMEmitter::IndexType::POST>(TMP4.W(), TMP2, 4);
    }
    (void)Bind(&Skip4);
  }

  if (Size <= 2) {
    ARMEmitter::ForwardLabel Skip2 {};
    (void)tbz(LenReg, 1 - Shift, &Skip2);
    if (IsBackwards) {
      ldrh<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP3, -2);
      strh<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP2, -2);
    } else if (Size == 2) {
      ldrh(TMP4.W(), TMP3, 0);
      strh(TMP4.W(), TMP2, 0);
    } else {
      ldrh<ARMEmitter::IndexType::POST>(TMP4.W(), TMP3, 2);
      strh<ARMEmitter::IndexType::POST>(TMP4.W(), TMP2, 2);
    }
    (void)Bind(&Skip2);
  }

  if (Size == 1) {
    ARMEmitter::ForwardLabel Skip1 {};
    (void)tbz(LenReg, 0, &Skip1);
    if (IsBackwards) {
      ldrb<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP3, -1);
      strb<ARMEmitter::IndexType::PRE>(TMP4.W(), TMP2, -1);
    } else {
      ldrb(TMP4.W(), TMP3, 0);
      strb(TMP4.W(), TMP2, 0);
    }
    (void)Bind(&Skip1);
  }

  if (!OutlineOverlap) {
    (void)b(&DoneInternal);
    (void)Bind(&InlineOverlapLabel);
    EmitMemCpyOverlapBody(IROp, Direction);
  }

  (void)Bind(&DoneInternal);
  if (OutlineOverlap) {
    BindOrRestart(&PendingOpStubs[OverlapStubIdx].ResumeLabel);
  }

  FinalizeAddresses();
}

void Arm64JITCore::EmitMemCpyBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  EmitMemCpyBody(IROp, Node, -1, /*OutlineOverlap=*/false);
}

void Arm64JITCore::EmitMemCpyForwardOverlapStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  EmitMemCpyOverlapBody(IROp, 1);
}

void Arm64JITCore::EmitMemCpyBackwardOverlapStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  EmitMemCpyOverlapBody(IROp, -1);
}

DEF_OP(MemCpy) {
  const auto Op = IROp->C<IR::IROp_MemCpy>();

  uint64_t DirectionConstant;
  const bool DirectionIsInline = IsInlineConstant(Op->Direction, &DirectionConstant);
  ARMEmitter::Register DirectionReg = ARMEmitter::Reg::r0;
  if (!DirectionIsInline) {
    DirectionReg = GetReg(Op->Direction);
  }

  // If Direction > 0 then:
  //   MemRegDest is incremented (by size)
  //   MemRegSrc is incremented (by size)
  // else:
  //   MemRegDest is decremented (by size)
  //   MemRegSrc is decremented (by size)
  //
  // Counter is decremented regardless.

  if (DirectionIsInline) {
    LOGMAN_THROW_A_FMT(DirectionConstant == 1 || DirectionConstant == -1, "unexpected direction");
    EmitMemCpyBody(IROp, Node, static_cast<int32_t>(DirectionConstant), /*OutlineOverlap=*/true);
  } else {
    const size_t DF1StubIdx = PendingOpStubs.size();
    AddOpStub(&Arm64JITCore::EmitMemCpyBackwardStub, IROp, Node);
    tbnz_OrRestart(DirectionReg, 1, &PendingOpStubs[DF1StubIdx].ColdLabel);

    EmitMemCpyBody(IROp, Node, 1, /*OutlineOverlap=*/true);

    BindOrRestart(&PendingOpStubs[DF1StubIdx].ResumeLabel);
  }
}

DEF_OP(CacheLineClear) {
  if (!CTX->HostFeatures.SupportsCacheMaintenanceOps) {
    dmb(ARMEmitter::BarrierScope::SY);
    return;
  }

  auto Op = IROp->C<IR::IROp_CacheLineClear>();

  auto MemReg = GetReg(Op->Addr);

  // Clear dcache only
  // icache doesn't matter here since the guest application shouldn't be calling clflush on JIT code.
  // check host cacheline size again x86_64 size to ensure at least 64 bytes are cleaned
  if (CTX->HostFeatures.DCacheSize() >= 64U) {
    dc(ARMEmitter::DataCacheOperation::CIVAC, MemReg);
  } else {
    auto CurrentWorkingReg = MemReg.X();
    for (size_t i = 0; i < std::max(1U, 64U / CTX->HostFeatures.DCacheSize()); ++i) {
      dc(ARMEmitter::DataCacheOperation::CIVAC, CurrentWorkingReg);
      add(ARMEmitter::Size::i64Bit, TMP1, CurrentWorkingReg, CTX->HostFeatures.DCacheSize());
      CurrentWorkingReg = TMP1;
    }
  }

  if (Op->Serialize) {
    // If requested, serialized all of the data cache operations.
    dsb(ARMEmitter::BarrierScope::ISH);
  }
}

DEF_OP(CacheLineClean) {
  if (!CTX->HostFeatures.SupportsCacheMaintenanceOps) {
    dmb(ARMEmitter::BarrierScope::ST);
    return;
  }

  auto Op = IROp->C<IR::IROp_CacheLineClean>();

  auto MemReg = GetReg(Op->Addr);

  // Clean dcache only
  // check host cacheline size again x86_64 size to ensure at least 64 bytes are cleaned
  if (CTX->HostFeatures.DCacheSize() >= 64U) {
    dc(ARMEmitter::DataCacheOperation::CVAC, MemReg);
  } else {
    auto CurrentWorkingReg = MemReg.X();
    for (size_t i = 0; i < std::max(1U, 64U / CTX->HostFeatures.DCacheSize()); ++i) {
      dc(ARMEmitter::DataCacheOperation::CVAC, CurrentWorkingReg);
      add(ARMEmitter::Size::i64Bit, TMP1, CurrentWorkingReg, CTX->HostFeatures.DCacheSize());
      CurrentWorkingReg = TMP1;
    }
  }
}

DEF_OP(CacheLineZero) {
  auto Op = IROp->C<IR::IROp_CacheLineZero>();

  auto MemReg = GetReg(Op->Addr);

  if (CTX->HostFeatures.SupportsCLZERO) {
    // We can use this instruction directly
    dc(ARMEmitter::DataCacheOperation::ZVA, MemReg);
  } else {
    // Align to the guest cache line and zero 32 bytes per non-temporal pair.
    static_assert(CPUIDEmu::CACHELINE_SIZE % 32 == 0);
    and_(ARMEmitter::Size::i64Bit, TMP1, MemReg, ~(CPUIDEmu::CACHELINE_SIZE - 1));
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    for (size_t i = 0; i < CPUIDEmu::CACHELINE_SIZE; i += 32) {
      stnp(VTMP1.Q(), VTMP1.Q(), TMP1, i);
    }
  }
}

DEF_OP(Prefetch) {
  auto Op = IROp->C<IR::IROp_Prefetch>();
  const auto MemReg = GetReg(Op->Addr);

  // Access size is only ever handled as 8-byte. Even though it is accesssed as a cacheline.
  const auto MemSrc = GenerateMemOperand(IR::OpSize::i64Bit, MemReg, Op->Offset, Op->OffsetType, Op->OffsetScale);

  size_t LUT = (Op->Stream ? 1 : 0) | ((Op->CacheLevel - 1) << 1) | (Op->ForStore ? 1U << 3 : 0);

  constexpr static std::array<ARMEmitter::Prefetch, 14> PrefetchType = {
    ARMEmitter::Prefetch::PLDL1KEEP,
    ARMEmitter::Prefetch::PLDL1STRM,

    ARMEmitter::Prefetch::PLDL2KEEP,
    ARMEmitter::Prefetch::PLDL2STRM,

    ARMEmitter::Prefetch::PLDL3KEEP,
    ARMEmitter::Prefetch::PLDL3STRM,

    // Gap of two.
    // 0b0'11'0
    ARMEmitter::Prefetch::PLDL1STRM,
    // 0b0'11'1
    ARMEmitter::Prefetch::PLDL1STRM,

    ARMEmitter::Prefetch::PSTL1KEEP,
    ARMEmitter::Prefetch::PSTL1STRM,

    ARMEmitter::Prefetch::PSTL2KEEP,
    ARMEmitter::Prefetch::PSTL2STRM,

    ARMEmitter::Prefetch::PSTL3KEEP,
    ARMEmitter::Prefetch::PSTL3STRM,
  };

  prfm(PrefetchType[LUT], MemSrc);
}

DEF_OP(VStoreNonTemporal) {
  const auto Op = IROp->C<IR::IROp_VStoreNonTemporal>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;

  const auto Value = GetVReg(Op->Value);
  const auto MemReg = GetReg(Op->Addr);
  const auto Offset = Op->Offset;

  auto EmitSVEStoreNT = [&](ARMEmitter::PRegisterZero GoverningPredicate) {
    const int64_t SignedOffset = Offset;
    const int64_t VL = static_cast<int64_t>(CTX->HostFeatures.SVEVectorLengthInBytes);
    if (SignedOffset == 0 || (VL > 0 && (SignedOffset % VL) == 0 && (SignedOffset / VL) >= -8 && (SignedOffset / VL) <= 7)) {
      const auto OffsetScaled = SignedOffset == 0 ? 0 : static_cast<int32_t>(SignedOffset / VL);
      stnt1b(Value.Z(), GoverningPredicate, MemReg, OffsetScaled);
    } else if (SignedOffset > 0 && ARMEmitter::IsImmAddSub(static_cast<uint64_t>(SignedOffset))) {
      add(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(SignedOffset));
      stnt1b(Value.Z(), GoverningPredicate, TMP1, 0);
    } else if (SignedOffset < 0 && ARMEmitter::IsImmAddSub(static_cast<uint64_t>(-SignedOffset))) {
      sub(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(-SignedOffset));
      stnt1b(Value.Z(), GoverningPredicate, TMP1, 0);
    } else {
      if (VL > 0 && (SignedOffset % VL) == 0) {
        const int64_t Page = SignedOffset >= 0 ? ((SignedOffset + 2048) & ~4095LL) : -(((-SignedOffset) + 2048) & ~4095LL);
        const int64_t Rem = SignedOffset - Page;
        const uint64_t AbsPage = Page >= 0 ? static_cast<uint64_t>(Page) : static_cast<uint64_t>(-Page);
        if (AbsPage != 0 && ARMEmitter::IsImmAddSub(AbsPage) && (Rem % VL) == 0 && (Rem / VL) >= -8 && (Rem / VL) <= 7) {
          if (Page >= 0) {
            add(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(AbsPage));
          } else {
            sub(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(AbsPage));
          }
          stnt1b(Value.Z(), GoverningPredicate, TMP1, static_cast<int32_t>(Rem / VL));
          return;
        }
      }
      EmitAddConst64(*this, TMP1, MemReg, static_cast<uint64_t>(SignedOffset), TMP1);
      stnt1b(Value.Z(), GoverningPredicate, TMP1, 0);
    }
  };

  if (Is256Bit) {
    EmitSVEStoreNT(PRED_TMP_32B.Zeroing());
  } else if (Is128Bit && HostSupportsSVE128) {
    EmitSVEStoreNT(PRED_TMP_16B.Zeroing());
  } else {
    // Treat the non-temporal store as a regular vector store in this case for compatibility
    EmitQWordConstMem(*this, Value, MemReg, static_cast<uint64_t>(static_cast<int64_t>(Offset)), TMP1, /*IsStore=*/true);
  }
}

DEF_OP(VStoreNonTemporalPair) {
  const auto Op = IROp->C<IR::IROp_VStoreNonTemporalPair>();
  const auto OpSize = IROp->Size;

  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;
  LOGMAN_THROW_A_FMT(Is128Bit, "This IR operation only operates at 128-bit wide");

  const auto ValueLow = GetVReg(Op->ValueLow);
  const auto ValueHigh = GetVReg(Op->ValueHigh);

  const auto MemReg = GetReg(Op->Addr);
  const auto Offset = Op->Offset;

  stnp(ValueLow.Q(), ValueHigh.Q(), MemReg, Offset);
}

DEF_OP(VLoadNonTemporal) {
  const auto Op = IROp->C<IR::IROp_VLoadNonTemporal>();
  const auto OpSize = IROp->Size;

  const auto Is256Bit = OpSize == IR::OpSize::i256Bit;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);
  const auto Is128Bit = OpSize == IR::OpSize::i128Bit;

  const auto Dst = GetVReg(Node);
  const auto MemReg = GetReg(Op->Addr);
  const auto Offset = Op->Offset;

  auto EmitSVELoadNT = [&](ARMEmitter::PRegisterZero GoverningPredicate) {
    const int64_t SignedOffset = Offset;
    const int64_t VL = static_cast<int64_t>(CTX->HostFeatures.SVEVectorLengthInBytes);
    if (SignedOffset == 0 || (VL > 0 && (SignedOffset % VL) == 0 && (SignedOffset / VL) >= -8 && (SignedOffset / VL) <= 7)) {
      const auto OffsetScaled = SignedOffset == 0 ? 0 : static_cast<int32_t>(SignedOffset / VL);
      ldnt1b(Dst.Z(), GoverningPredicate, MemReg, OffsetScaled);
    } else if (SignedOffset > 0 && ARMEmitter::IsImmAddSub(static_cast<uint64_t>(SignedOffset))) {
      add(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(SignedOffset));
      ldnt1b(Dst.Z(), GoverningPredicate, TMP1, 0);
    } else if (SignedOffset < 0 && ARMEmitter::IsImmAddSub(static_cast<uint64_t>(-SignedOffset))) {
      sub(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(-SignedOffset));
      ldnt1b(Dst.Z(), GoverningPredicate, TMP1, 0);
    } else {
      if (VL > 0 && (SignedOffset % VL) == 0) {
        const int64_t Page = SignedOffset >= 0 ? ((SignedOffset + 2048) & ~4095LL) : -(((-SignedOffset) + 2048) & ~4095LL);
        const int64_t Rem = SignedOffset - Page;
        const uint64_t AbsPage = Page >= 0 ? static_cast<uint64_t>(Page) : static_cast<uint64_t>(-Page);
        if (AbsPage != 0 && ARMEmitter::IsImmAddSub(AbsPage) && (Rem % VL) == 0 && (Rem / VL) >= -8 && (Rem / VL) <= 7) {
          if (Page >= 0) {
            add(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(AbsPage));
          } else {
            sub(ARMEmitter::Size::i64Bit, TMP1, MemReg, static_cast<uint32_t>(AbsPage));
          }
          ldnt1b(Dst.Z(), GoverningPredicate, TMP1, static_cast<int32_t>(Rem / VL));
          return;
        }
      }
      EmitAddConst64(*this, TMP1, MemReg, static_cast<uint64_t>(SignedOffset), TMP1);
      ldnt1b(Dst.Z(), GoverningPredicate, TMP1, 0);
    }
  };

  if (Is256Bit) {
    EmitSVELoadNT(PRED_TMP_32B.Zeroing());
  } else if (Is128Bit && HostSupportsSVE128) {
    EmitSVELoadNT(PRED_TMP_16B.Zeroing());
  } else {
    // Treat the non-temporal load as a regular vector load in this case for compatibility
    EmitQWordConstMem(*this, Dst, MemReg, static_cast<uint64_t>(static_cast<int64_t>(Offset)), TMP1, /*IsStore=*/false);
  }
}

} // namespace FEXCore::CPU
