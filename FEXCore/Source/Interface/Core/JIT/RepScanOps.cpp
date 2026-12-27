// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Context/Context.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <algorithm>
#include <array>

namespace FEXCore::CPU {

namespace {

  // Scans the entire post-RA multiblock IR unit for unpinned dynamic FPRs that are never
  // referenced anywhere in the unit. Those scratch registers carry no architectural or
  // live SSA state and can be freely used inside self-contained vector scan stubs.
  size_t FindFreeDynamicFPRs(const IR::IRListView* IR, std::span<const ARMEmitter::VRegister> GeneralFPRegisters,
                             size_t NumStaticFPRegisters, ARMEmitter::VRegister* Out, size_t Wanted) {
    if (!IR->PostRA() || GeneralFPRegisters.empty() || Wanted == 0) {
      return 0;
    }

    const size_t NumDyn = GeneralFPRegisters.size();
    LOGMAN_THROW_A_FMT(NumDyn <= 32, "Too many dynamic FPRs");

    uint32_t UsedMask = 0;
    uint32_t MaxPinned = 0;

    auto MarkPhysReg = [&](IR::PhysicalRegister Phys) {
      const auto Class = Phys.AsRegClass();
      if (Class == IR::RegClass::FPR) {
        if (Phys.Reg < NumDyn) {
          UsedMask |= (1U << Phys.Reg);
        }
      } else if (Class == IR::RegClass::FPRFixed && Phys.Reg >= NumStaticFPRegisters) {
        const size_t Pin = Phys.Reg - NumStaticFPRegisters;
        if (Pin < NumDyn) {
          UsedMask |= (1U << (NumDyn - 1 - Pin));
        }
      }
    };

    for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
      const auto* BlockOp = BlockHeader->C<IR::IROp_CodeBlock>();
      MaxPinned = std::max<uint32_t>(MaxPinned, BlockOp->NumPinnedFPRs);
      const uint64_t PinnedSlots = BlockOp->PinnedFPRSlots;
      uint32_t SlotCount = 0;
      while (SlotCount < IR::MaxPinnedFPRs && ((PinnedSlots >> (SlotCount * 8)) & 0xFFU) != 0) {
        ++SlotCount;
      }
      MaxPinned = std::max<uint32_t>(MaxPinned, SlotCount);

      for (auto [OpNode, OpHeader] : IR->GetCode(BlockNode)) {
        if (OpHeader->Op == IR::OP_GUESTOPCODE || OpHeader->Op == IR::OP_INLINECONSTANT || OpHeader->Op == IR::OP_INLINEENTRYPOINTOFFSET) {
          continue;
        }
        if (IR::GetHasDest(OpHeader->Op)) {
          MarkPhysReg(IR::PhysicalRegister(OpNode));
        }
        const int NumArgs = IR::GetRAArgs(OpHeader->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = OpHeader->Args[s];
          if (Arg.IsImmediate()) {
            MarkPhysReg(IR::PhysicalRegister(Arg));
          }
        }
        if (OpHeader->Op == IR::OP_LOADREGISTER) {
          const auto* LoadOp = OpHeader->C<IR::IROp_LoadRegister>();
          if (LoadOp->Class == IR::RegClass::FPR) {
            MarkPhysReg(IR::PhysicalRegister(IR::RegClass::FPRFixed, LoadOp->Reg));
          }
        } else if (OpHeader->Op == IR::OP_STOREREGISTER) {
          MarkPhysReg(IR::PhysicalRegister(OpNode));
        }
      }
    }

    const size_t UnpinnedLimit = MaxPinned < NumDyn ? (NumDyn - MaxPinned) : 0;
    size_t Found = 0;
    for (size_t i = 0; i < UnpinnedLimit && Found < Wanted; ++i) {
      if ((UsedMask & (1U << i)) == 0) {
        const auto VReg = GeneralFPRegisters[i];
        LOGMAN_THROW_A_FMT(VReg != VTMP1 && VReg != VTMP2, "Dynamic FPR aliases vector temporaries");
        Out[Found++] = VReg;
      }
    }
    return Found;
  }

constexpr ARMEmitter::SubRegSize OpSizeToSubRegSize(uint32_t ElemBytes) {
  switch (ElemBytes) {
  case 1: return ARMEmitter::SubRegSize::i8Bit;
  case 2: return ARMEmitter::SubRegSize::i16Bit;
  case 4: return ARMEmitter::SubRegSize::i32Bit;
  case 8: return ARMEmitter::SubRegSize::i64Bit;
  default: FEX_UNREACHABLE;
  }
}

void EmitLoadElem(Arm64JITCore& JIT, uint32_t ElemBytes, ARMEmitter::Register Dst, ARMEmitter::Register Base) {
  switch (ElemBytes) {
  case 1: JIT.ldrb(Dst.W(), Base, 0); break;
  case 2: JIT.ldrh(Dst.W(), Base, 0); break;
  case 4: JIT.ldr(Dst.W(), Base, 0); break;
  case 8: JIT.ldr(Dst.X(), Base, 0); break;
  default: FEX_UNREACHABLE;
  }
}

void EmitLoadElemIndexed(Arm64JITCore& JIT, uint32_t ElemBytes, ARMEmitter::Register Dst, ARMEmitter::Register Base, ARMEmitter::Register Index) {
  switch (ElemBytes) {
  case 1: JIT.ldrb(Dst.W(), Base, Index, ARMEmitter::ExtendedType::LSL_64, false); break;
  case 2: JIT.ldrh(Dst.W(), Base, Index, ARMEmitter::ExtendedType::LSL_64, 1); break;
  case 4: JIT.ldr(Dst.W(), Base, Index, ARMEmitter::ExtendedType::LSL_64, 2); break;
  case 8: JIT.ldr(Dst.X(), Base, Index, ARMEmitter::ExtendedType::LSL_64, 3); break;
  default: FEX_UNREACHABLE;
  }
}

void EmitLoadElemPrev(Arm64JITCore& JIT, uint32_t ElemBytes, ARMEmitter::Register Dst, ARMEmitter::Register Base) {
  switch (ElemBytes) {
  case 1: JIT.ldurb(Dst.W(), Base, -1); break;
  case 2: JIT.ldurh(Dst.W(), Base, -2); break;
  case 4: JIT.ldur(Dst.W(), Base, -4); break;
  case 8: JIT.ldur(Dst.X(), Base, -8); break;
  default: FEX_UNREACHABLE;
  }
}

ARMEmitter::Register EmitPrepareScasCmpVal(Arm64JITCore& JIT, uint32_t ElemBytes, ARMEmitter::Register Value) {
  if (Value == ARMEmitter::Reg::zr) {
    return ARMEmitter::Reg::zr;
  }
  if (ElemBytes == 1) {
    JIT.uxtb(ARMEmitter::Size::i32Bit, TMP4, Value);
    return TMP4;
  }
  if (ElemBytes == 2) {
    JIT.uxth(ARMEmitter::Size::i32Bit, TMP4, Value);
    return TMP4;
  }
  return Value;
}

void EmitScasScalarLoop(Arm64JITCore& JIT, uint32_t ElemBytes, bool REPE, int32_t Step, ARMEmitter::Register Value,
                        ARMEmitter::Register Addr, ARMEmitter::Register Length, ARMEmitter::Register LastMem) {
  const auto CmpSize = ElemBytes == 8 ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  const auto CmpVal = EmitPrepareScasCmpVal(JIT, ElemBytes, Value);

  ARMEmitter::BackwardLabel Loop {};
  (void)JIT.Bind(&Loop);
  // Load before updating Addr so a data abort leaves architectural RDI untouched on all ARMv8 CPUs.
  EmitLoadElem(JIT, ElemBytes, LastMem, Addr);
  if (Step < 0) {
    JIT.sub(ARMEmitter::Size::i64Bit, Addr, Addr, ElemBytes);
  } else {
    JIT.add(ARMEmitter::Size::i64Bit, Addr, Addr, ElemBytes);
  }
  JIT.subs(ARMEmitter::Size::i64Bit, Length, Length, 1);
  JIT.ccmp(CmpSize, CmpVal, LastMem, REPE ? ARMEmitter::StatusFlags::None : ARMEmitter::StatusFlags::Flag_Z, ARMEmitter::Condition::CC_NE);
  (void)JIT.b(REPE ? ARMEmitter::Condition::CC_EQ : ARMEmitter::Condition::CC_NE, &Loop);
}

void EmitCmpsScalarLoop(Arm64JITCore& JIT, uint32_t ElemBytes, bool REPE, bool Backward, ARMEmitter::Register DstAddr,
                        ARMEmitter::Register SrcAddr, ARMEmitter::Register Length, ARMEmitter::Register LastSrc,
                        ARMEmitter::Register LastDst) {
  const auto CmpSize = ElemBytes == 8 ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  ARMEmitter::BackwardLabel Loop {};
  (void)JIT.Bind(&Loop);
  // Load both operands before mutating either pointer so a fault on SrcAddr leaves DstAddr intact.
  EmitLoadElem(JIT, ElemBytes, LastDst, DstAddr);
  EmitLoadElem(JIT, ElemBytes, LastSrc, SrcAddr);
  if (Backward) {
    JIT.sub(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, ElemBytes);
    JIT.sub(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, ElemBytes);
  } else {
    JIT.add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, ElemBytes);
    JIT.add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, ElemBytes);
  }
  JIT.subs(ARMEmitter::Size::i64Bit, Length, Length, 1);
  JIT.ccmp(CmpSize, LastSrc, LastDst, REPE ? ARMEmitter::StatusFlags::None : ARMEmitter::StatusFlags::Flag_Z, ARMEmitter::Condition::CC_NE);
  (void)JIT.b(REPE ? ARMEmitter::Condition::CC_EQ : ARMEmitter::Condition::CC_NE, &Loop);
}

} // namespace

DEF_OP(RepScas) {
  const auto Op = IROp->C<IR::IROp_RepScas>();
  const uint32_t ElemBytes = IR::OpSizeToSize(Op->Size);
  const uint32_t Log2Size = FEXCore::ilog2(ElemBytes);
  const uint32_t Log2Lanes = 4 - Log2Size;
  const bool REPE = Op->REPE;

  const auto Value = GetZeroableReg(Op->Value);
  const auto Addr = GetReg(Op->InoutAddr);
  const auto Length = GetReg(Op->InoutLength);
  const auto LastMem = GetReg(Op->OutLastMem);

  LOGMAN_THROW_A_FMT(Addr != Length && Addr != LastMem && Length != LastMem && (Value == ARMEmitter::Reg::zr || LastMem != Value), "RepScas"
                                                                                                                                   " regist"
                                                                                                                                   "er "
                                                                                                                                   "aliasin"
                                                                                                                                   "g");

  uint64_t DirConst {};
  const bool DirIsInline = IsInlineConstant(Op->Direction, &DirConst);
  const bool AlwaysBackward = DirIsInline && static_cast<int64_t>(DirConst) < 0;
  const bool AlwaysForward = DirIsInline && static_cast<int64_t>(DirConst) > 0;

  if (AlwaysBackward) {
    EmitScasScalarLoop(*this, ElemBytes, REPE, -static_cast<int32_t>(ElemBytes), Value, Addr, Length, LastMem);
    return;
  }

  size_t BwdStubIdx = 0;
  if (!AlwaysForward) {
    BwdStubIdx = PendingOpStubs.size();
    AddOpStub(&Arm64JITCore::EmitRepScasBackwardStub, IROp, Node);
  }
  const size_t VecStubIdx = PendingOpStubs.size();
  AddOpStub(&Arm64JITCore::EmitRepScasVectorStub, IROp, Node);

  if (!AlwaysForward) {
    const auto DirectionReg = GetReg(Op->Direction);
    LOGMAN_THROW_A_FMT(DirectionReg != Addr && DirectionReg != Length && DirectionReg != LastMem, "RepScas Direction aliasing");
    tbnz_OrRestart(DirectionReg, 63, &PendingOpStubs[BwdStubIdx].ColdLabel);
  }

  // Unsigned Length >= Lanes check (safe for all uint64_t including UINT64_MAX) without clobbering NZCV.
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, Log2Lanes);
  cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP1, &PendingOpStubs[VecStubIdx].ColdLabel);

  // Short-buffer inline forward scalar path (1 <= Length < Lanes).
  EmitScasScalarLoop(*this, ElemBytes, REPE, static_cast<int32_t>(ElemBytes), Value, Addr, Length, LastMem);

  (void)Bind(&PendingOpStubs[VecStubIdx].ResumeLabel);
  if (!AlwaysForward) {
    (void)Bind(&PendingOpStubs[BwdStubIdx].ResumeLabel);
  }
}

void Arm64JITCore::EmitRepScasBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_RepScas>();
  const uint32_t ElemBytes = IR::OpSizeToSize(Op->Size);

  EmitScasScalarLoop(*this, ElemBytes, Op->REPE, -static_cast<int32_t>(ElemBytes), GetZeroableReg(Op->Value), GetReg(Op->InoutAddr),
                     GetReg(Op->InoutLength), GetReg(Op->OutLastMem));
}

void Arm64JITCore::EmitRepScasVectorStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_RepScas>();
  const uint32_t ElemBytes = IR::OpSizeToSize(Op->Size);
  const uint32_t Log2Size = FEXCore::ilog2(ElemBytes);
  const uint32_t Log2Lanes = 4 - Log2Size;
  const bool REPE = Op->REPE;
  const auto SubRegSize = OpSizeToSubRegSize(ElemBytes);
  const auto CmpSize = ElemBytes == 8 ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  const auto Value = GetZeroableReg(Op->Value);
  const bool ZeroVal = Value == ARMEmitter::Reg::zr;
  const bool UseZeroScan = ZeroVal && !REPE && ElemBytes <= 4;
  const bool UseZeroRepe = ZeroVal && REPE;
  const bool Use32B = UseZeroScan || UseZeroRepe;
  const auto Addr = GetReg(Op->InoutAddr);
  const auto Length = GetReg(Op->InoutLength);
  const auto LastMem = GetReg(Op->OutLastMem);

  // Discover unused dynamic FPRs across the multiblock IR unit to unlock a 64B/iter
  // unrolled vector loop (zero reloads and zero FoundRace on match) for all scan modes.
  std::array<ARMEmitter::VRegister, 5> FreeFPRs {VTMP1, VTMP1, VTMP1, VTMP1, VTMP1};
  const size_t NeededFor64B = ZeroVal ? 4 : 5;
  const bool Use64B = FindFreeDynamicFPRs(IR, GeneralFPRegisters, StaticFPRegisters.size(), FreeFPRs.data(), NeededFor64B) == NeededFor64B;
  const auto VA = Use64B ? FreeFPRs[0] : VTMP1;
  const auto VB = Use64B ? FreeFPRs[1] : VTMP2;
  const auto VR0 = Use64B ? FreeFPRs[2] : VTMP1;
  const auto VR1 = Use64B ? FreeFPRs[3] : VTMP2;
  const auto VNeedle = (Use64B && !ZeroVal) ? FreeFPRs[4] : VTMP1;

  // Broadcast non-zero search element across VNeedle/VTMP1 without touching NZCV.
  // ZeroVal uses zero-compare / umin+uminv / orr+umaxp directly, freeing VTMP1.
  if (!ZeroVal) {
    dup(SubRegSize, VNeedle.Q(), Value);
  }

  ARMEmitter::BiDirectionalLabel OuterLoop {};
  ARMEmitter::BackwardLabel VecLoop {};
  ARMEmitter::ForwardLabel Try32FromRem {};
  ARMEmitter::ForwardLabel Try16 {};
  ARMEmitter::ForwardLabel VecLoop16Only {};
  ARMEmitter::ForwardLabel PageChunksDone {};
  ARMEmitter::ForwardLabel VecLoopReady {};
  ARMEmitter::ForwardLabel PageBridgeScalar {};
  ARMEmitter::ForwardLabel TailScalar {};
  ARMEmitter::ForwardLabel VecExhausted {};
  ARMEmitter::ForwardLabel Found64 {};
  ARMEmitter::ForwardLabel FoundChunk2 {};
  ARMEmitter::ForwardLabel Found32 {};
  ARMEmitter::ForwardLabel FoundRace {};
  ARMEmitter::ForwardLabel Found {};
  ARMEmitter::ForwardLabel FoundMaskReady {};
  ARMEmitter::ForwardLabel Done {};

  (void)Bind(&OuterLoop);
  // Entry invariant: TMP1 == (Length >> Log2Lanes) in [1 .. 2^63 - 1], NZCV untouched before chunk 0 load.
  // Compute SafeBytes = 4096 - (Addr & 0xFFF) in [1 .. 4096] without clobbering NZCV.
  and_(ARMEmitter::Size::i64Bit, TMP2, Addr, 0xFFF);
  movz(ARMEmitter::Size::i64Bit, TMP3, 4096);
  sub(ARMEmitter::Size::i64Bit, TMP2, TMP3, TMP2);
  lsr(ARMEmitter::Size::i64Bit, TMP3, TMP2, 4);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageBridgeScalar);

  // Compute VecChunks = min(TMP1, SafeVecChunks) in [1 .. 256] without clobbering NZCV.
  // Because Log2Lanes >= 1, TMP1 <= UINT64_MAX >> 1 < 2^63, so (TMP1 - TMP3) never overflows signed 64-bit.
  if (CTX->HostFeatures.SupportsCSSC) {
    umin(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP1);
  } else {
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP1, TMP3);
    (void)tbz(TMP4, 63, &VecLoopReady);
    mov(ARMEmitter::Size::i64Bit, TMP3, TMP1);
    (void)Bind(&VecLoopReady);
  }

  // Save VecChunks in TMP4 so VecLoop avoids decrementing Length every chunk.
  // Chunk 0 executes with Length untouched (fault-atomic); subsequent chunks stay within the same validated 4 KiB page.
  mov(ARMEmitter::Size::i64Bit, TMP4, TMP3);
  if (Use64B) {
    // 64B/iter unrolled vector scan for all modes (zero/non-zero, REPE/REPNZ, 1/2/4/8B).
    // All 4 16B chunks stay live across the reduction so Found64 extracts the exact match
    // directly from registers with zero memory reloads and zero FoundRace.
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP3, 3);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, ~3ULL);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &Try32FromRem);

    (void)Bind(&VecLoop);
    LoadVectorPair(VTMP1, VTMP2, Addr, 0);
    LoadVectorPair(VA, VB, Addr, 32);
    if (UseZeroScan) {
      umin(SubRegSize, VR0.Q(), VTMP1.Q(), VTMP2.Q());
      umin(SubRegSize, VR1.Q(), VA.Q(), VB.Q());
      umin(SubRegSize, VR0.Q(), VR0.Q(), VR1.Q());
      uminv(SubRegSize, VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VR0.S());
      (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &Found64);
    } else if (UseZeroRepe) {
      orr(VR0.Q(), VTMP1.Q(), VTMP2.Q());
      orr(VR1.Q(), VA.Q(), VB.Q());
      orr(VR0.Q(), VR0.Q(), VR1.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found64);
    } else {
      if (ZeroVal) {
        // 64-bit REPNZ zero scan (uminv has no 64-bit form).
        cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q());
        cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
        cmeq(SubRegSize, VA.Q(), VA.Q());
        cmeq(SubRegSize, VB.Q(), VB.Q());
      } else if (!REPE) {
        cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q(), VNeedle.Q());
        cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q(), VNeedle.Q());
        cmeq(SubRegSize, VA.Q(), VA.Q(), VNeedle.Q());
        cmeq(SubRegSize, VB.Q(), VB.Q(), VNeedle.Q());
      } else {
        eor(VTMP1.Q(), VTMP1.Q(), VNeedle.Q());
        eor(VTMP2.Q(), VTMP2.Q(), VNeedle.Q());
        eor(VA.Q(), VA.Q(), VNeedle.Q());
        eor(VB.Q(), VB.Q(), VNeedle.Q());
      }
      orr(VR0.Q(), VTMP1.Q(), VTMP2.Q());
      orr(VR1.Q(), VA.Q(), VB.Q());
      orr(VR0.Q(), VR0.Q(), VR1.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found64);
    }
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 64);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 4);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &VecLoop);

    (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &PageChunksDone);
    (void)Bind(&Try32FromRem);
    // TMP2 holds 1..3 remaining 16B chunks; copy into TMP3 to preserve FoundChunk2/FoundMaskReady invariant.
    mov(ARMEmitter::Size::i64Bit, TMP3, TMP2);
    (void)tbz(TMP3, 1, &Try16);
    LoadVectorPair(VA, VB, Addr, 0);
    if (UseZeroScan) {
      umin(SubRegSize, VR0.Q(), VA.Q(), VB.Q());
      uminv(SubRegSize, VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VR0.S());
      (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &FoundChunk2);
    } else if (UseZeroRepe) {
      orr(VR0.Q(), VA.Q(), VB.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundChunk2);
    } else {
      if (ZeroVal) {
        cmeq(SubRegSize, VA.Q(), VA.Q());
        cmeq(SubRegSize, VB.Q(), VB.Q());
      } else if (!REPE) {
        cmeq(SubRegSize, VA.Q(), VA.Q(), VNeedle.Q());
        cmeq(SubRegSize, VB.Q(), VB.Q(), VNeedle.Q());
      } else {
        eor(VA.Q(), VA.Q(), VNeedle.Q());
        eor(VB.Q(), VB.Q(), VNeedle.Q());
      }
      orr(VR0.Q(), VA.Q(), VB.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundChunk2);
    }
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 32);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 2);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageChunksDone);

    (void)Bind(&Try16);
    // Exactly 1 remaining 16B chunk (TMP3 == 1).
    ldr(VTMP2.Q(), Addr, 0);
    if (ZeroVal) {
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    } else {
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q(), VNeedle.Q());
    }
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    if (REPE) {
      mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
    }
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    (void)Bind(&PageChunksDone);
  } else if (Use32B) {
    // Fallback 32B/iter unrolled zero-scan/zero-skip when fewer than 4 dynamic FPRs are free.
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP3, 1);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, ~1ULL);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &VecLoop16Only);

    (void)Bind(&VecLoop);
    LoadVectorPair(VTMP1, VTMP2, Addr, 0);
    if (UseZeroScan) {
      umin(SubRegSize, VTMP1.Q(), VTMP1.Q(), VTMP2.Q());
      uminv(SubRegSize, VTMP1.Q(), VTMP1.Q());
      fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VTMP1.S());
      (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &Found32);
    } else {
      orr(VTMP1.Q(), VTMP1.Q(), VTMP2.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP1.Q(), VTMP1.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP1.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found32);
    }
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 32);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 2);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &VecLoop);

    (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &PageChunksDone);
    (void)Bind(&VecLoop16Only);
    movz(ARMEmitter::Size::i64Bit, TMP3, 1);
    ldr(VTMP2.Q(), Addr, 0);
    if (UseZeroScan) {
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
      shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    } else {
      umaxp(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP2.Q(), VTMP2.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP1.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found);
    }
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    (void)Bind(&PageChunksDone);
  } else {
    (void)Bind(&VecLoop);
    // 16B offset-0 load stays strictly inside the current 4 KiB page and never mutates Addr on fault.
    ldr(VTMP2.Q(), Addr, 0);
    if (ZeroVal) {
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    } else {
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q(), VTMP1.Q());
    }
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    if (REPE) {
      mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
    }
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &VecLoop);
  }

  // Page/chunk run completed with no stop trigger: commit all completed chunks to Length once.
  sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
  (void)cbz(ARMEmitter::Size::i64Bit, Length, &VecExhausted);
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, Log2Lanes);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &OuterLoop);
  (void)b(&TailScalar);

  (void)Bind(&VecExhausted);
  // Recover the final compared element from the just-loaded 16B chunk.
  EmitLoadElemPrev(*this, ElemBytes, LastMem, Addr);
  (void)b(&Done);

  if (Use64B) {
    auto EmitChunkMask = [&](ARMEmitter::VRegister V) {
      if (UseZeroScan) {
        cmeq(SubRegSize, V.Q(), V.Q());
        shrn(ARMEmitter::SubRegSize::i8Bit, V.D(), V.D(), 4);
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), V.D());
      } else if (UseZeroRepe || REPE) {
        // V holds raw loaded data (ZeroVal REPE) or XOR diff against VNeedle (!ZeroVal REPE).
        cmeq(SubRegSize, V.Q(), V.Q());
        shrn(ARMEmitter::SubRegSize::i8Bit, V.D(), V.D(), 4);
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), V.D());
        mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
      } else {
        // V already holds the cmeq match mask from VecLoop/Try32FromRem.
        shrn(ARMEmitter::SubRegSize::i8Bit, V.D(), V.D(), 4);
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), V.D());
      }
    };

    (void)Bind(&Found64);
    // Restore total remaining 16B chunks (including this 64B group) into TMP3.
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    EmitChunkMask(VTMP1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);

    EmitChunkMask(VTMP2);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);

    (void)Bind(&FoundChunk2);
    EmitChunkMask(VA);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);

    // Chunks 0..2 had no stop trigger, so VB is guaranteed to produce a non-zero mask.
    EmitChunkMask(VB);
  } else if (Use32B) {
    (void)Bind(&Found32);
    // Restore total remaining 16B chunks (including this 32B pair) into TMP3.
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    // Check first 16B half [Addr, #0] first; if none, scan second 16B half already in VTMP2.
    ldr(VTMP1.Q(), Addr, 0);
    cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q());
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP1.D());
    if (UseZeroRepe) {
      mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
    }
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    if (UseZeroRepe) {
      mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
    }
    (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &FoundRace);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    (void)b(&FoundMaskReady);

    (void)Bind(&FoundRace);
    // Concurrent store cleared the stop trigger before reload; commit prior chunks and rescan from Addr.
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    lsr(ARMEmitter::Size::i64Bit, TMP1, Length, Log2Lanes);
    (void)b(&OuterLoop);
  }

  if (!Use64B && UseZeroRepe) {
    (void)Bind(&Found);
    // Zero REPE (VecLoop16Only): VTMP2 already holds the unmodified non-zero 16B chunk.
    // Compute element-width mismatch nibble mask in TMP1.
    cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  }

  (void)Bind(&FoundMaskReady);
  // Commit chunks completed prior to the matching chunk (TMP4 - TMP3) before subtracting intra-chunk lane index.
  sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
  sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
  if (CTX->HostFeatures.SupportsCSSC) {
    ctz(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  } else {
    rbit(ARMEmitter::Size::i64Bit, TMP1, TMP1);
    clz(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  }
  lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, 2 + Log2Size);
  if (!REPE) {
    // REPNZ matched Value: commit exact matched value and advance by (lane + 1) in one step.
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    if (Log2Size == 0) {
      add(ARMEmitter::Size::i64Bit, Addr, Addr, TMP1);
    } else {
      add(ARMEmitter::Size::i64Bit, Addr, Addr, TMP1, ARMEmitter::ShiftType::LSL, Log2Size);
    }
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP1);
    if (ZeroVal) {
      mov(ARMEmitter::Size::i64Bit, LastMem, ARMEmitter::Reg::zr);
    } else {
      switch (ElemBytes) {
      case 1: uxtb(ARMEmitter::Size::i32Bit, LastMem, Value); break;
      case 2: uxth(ARMEmitter::Size::i32Bit, LastMem, Value); break;
      case 4: mov(ARMEmitter::Size::i32Bit, LastMem, Value); break;
      case 8: mov(ARMEmitter::Size::i64Bit, LastMem, Value); break;
      default: FEX_UNREACHABLE;
      }
    }
  } else {
    EmitLoadElemIndexed(*this, ElemBytes, LastMem, Addr, TMP1);
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    if (Log2Size == 0) {
      add(ARMEmitter::Size::i64Bit, Addr, Addr, TMP1);
    } else {
      add(ARMEmitter::Size::i64Bit, Addr, Addr, TMP1, ARMEmitter::ShiftType::LSL, Log2Size);
    }
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP1);
  }
  (void)b(&Done);

  (void)Bind(&PageBridgeScalar);
  // SafeBytes (TMP2) is in [1 .. 15] and Length >= Lanes.
  // Run BridgeCount = ceil(SafeBytes / ElemBytes) in [1 .. Lanes] scalar iterations to safely cross the page boundary.
  if (ElemBytes == 1) {
    mov(ARMEmitter::Size::i64Bit, TMP3, TMP2);
  } else {
    add(ARMEmitter::Size::i64Bit, TMP3, TMP2, ElemBytes - 1);
    lsr(ARMEmitter::Size::i64Bit, TMP3, TMP3, Log2Size);
  }
  {
    const auto CmpVal = EmitPrepareScasCmpVal(*this, ElemBytes, Value);
    ARMEmitter::BackwardLabel BridgeLoop {};
    (void)Bind(&BridgeLoop);
    EmitLoadElem(*this, ElemBytes, LastMem, Addr);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, ElemBytes);
    sub(ARMEmitter::Size::i64Bit, Length, Length, 1);
    subs(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    ccmp(CmpSize, CmpVal, LastMem, REPE ? ARMEmitter::StatusFlags::None : ARMEmitter::StatusFlags::Flag_Z, ARMEmitter::Condition::CC_NE);
    (void)b(REPE ? ARMEmitter::Condition::CC_EQ : ARMEmitter::Condition::CC_NE, &BridgeLoop);
    cmp(CmpSize, CmpVal, LastMem);
    (void)b(REPE ? ARMEmitter::Condition::CC_NE : ARMEmitter::Condition::CC_EQ, &Done);
  }
  (void)cbz(ARMEmitter::Size::i64Bit, Length, &Done);
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, Log2Lanes);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &OuterLoop);

  // Remaining tail (1 <= Length < Lanes).
  (void)Bind(&TailScalar);
  EmitScasScalarLoop(*this, ElemBytes, REPE, static_cast<int32_t>(ElemBytes), Value, Addr, Length, LastMem);

  (void)Bind(&Done);
}

DEF_OP(RepCmps) {
  const auto Op = IROp->C<IR::IROp_RepCmps>();
  const uint32_t ElemBytes = IR::OpSizeToSize(Op->Size);
  const uint32_t Log2Size = FEXCore::ilog2(ElemBytes);
  const uint32_t Log2Lanes = 4 - Log2Size;
  const bool REPE = Op->REPE;

  const auto DstAddr = GetReg(Op->InoutDstAddr);
  const auto SrcAddr = GetReg(Op->InoutSrcAddr);
  const auto Length = GetReg(Op->InoutLength);
  const auto LastSrc = GetReg(Op->OutLastSrc);
  const auto LastDst = GetReg(Op->OutLastDst);

  LOGMAN_THROW_A_FMT(DstAddr != SrcAddr && DstAddr != Length && DstAddr != LastSrc && DstAddr != LastDst && SrcAddr != Length &&
                       SrcAddr != LastSrc && SrcAddr != LastDst && Length != LastSrc && Length != LastDst && LastSrc != LastDst,
                     "RepCmps register aliasing");

  uint64_t DirConst {};
  const bool DirIsInline = IsInlineConstant(Op->Direction, &DirConst);
  const bool AlwaysBackward = DirIsInline && static_cast<int64_t>(DirConst) < 0;
  const bool AlwaysForward = DirIsInline && static_cast<int64_t>(DirConst) > 0;

  if (AlwaysBackward) {
    EmitCmpsScalarLoop(*this, ElemBytes, REPE, true, DstAddr, SrcAddr, Length, LastSrc, LastDst);
    return;
  }

  size_t BwdStubIdx = 0;
  if (!AlwaysForward) {
    BwdStubIdx = PendingOpStubs.size();
    AddOpStub(&Arm64JITCore::EmitRepCmpsBackwardStub, IROp, Node);
  }
  const size_t VecStubIdx = PendingOpStubs.size();
  AddOpStub(&Arm64JITCore::EmitRepCmpsVectorStub, IROp, Node);

  if (!AlwaysForward) {
    const auto DirectionReg = GetReg(Op->Direction);
    LOGMAN_THROW_A_FMT(DirectionReg != DstAddr && DirectionReg != SrcAddr && DirectionReg != Length && DirectionReg != LastSrc &&
                         DirectionReg != LastDst,
                       "RepCmps Direction aliasing");
    tbnz_OrRestart(DirectionReg, 63, &PendingOpStubs[BwdStubIdx].ColdLabel);
  }

  // Unsigned Length >= Lanes check (safe for all uint64_t including UINT64_MAX) without clobbering NZCV.
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, Log2Lanes);
  cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP1, &PendingOpStubs[VecStubIdx].ColdLabel);

  // Short-buffer inline forward scalar path (1 <= Length < Lanes).
  EmitCmpsScalarLoop(*this, ElemBytes, REPE, false, DstAddr, SrcAddr, Length, LastSrc, LastDst);

  (void)Bind(&PendingOpStubs[VecStubIdx].ResumeLabel);
  if (!AlwaysForward) {
    (void)Bind(&PendingOpStubs[BwdStubIdx].ResumeLabel);
  }
}

void Arm64JITCore::EmitRepCmpsBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_RepCmps>();
  const uint32_t ElemBytes = IR::OpSizeToSize(Op->Size);

  EmitCmpsScalarLoop(*this, ElemBytes, Op->REPE, true, GetReg(Op->InoutDstAddr), GetReg(Op->InoutSrcAddr), GetReg(Op->InoutLength),
                     GetReg(Op->OutLastSrc), GetReg(Op->OutLastDst));
}

void Arm64JITCore::EmitRepCmpsVectorStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_RepCmps>();
  const uint32_t ElemBytes = IR::OpSizeToSize(Op->Size);
  const uint32_t Log2Size = FEXCore::ilog2(ElemBytes);
  const uint32_t Log2Lanes = 4 - Log2Size;
  const bool REPE = Op->REPE;
  const auto SubRegSize = OpSizeToSubRegSize(ElemBytes);
  const auto CmpSize = ElemBytes == 8 ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  const auto DstAddr = GetReg(Op->InoutDstAddr);
  const auto SrcAddr = GetReg(Op->InoutSrcAddr);
  const auto Length = GetReg(Op->InoutLength);
  const auto LastSrc = GetReg(Op->OutLastSrc);
  const auto LastDst = GetReg(Op->OutLastDst);

  // Discover 4 unused dynamic FPRs across the multiblock IR unit to unlock a 64B/iter
  // unrolled comparison loop (4x ldp + 4x eor/cmeq, zero reloads on match).
  std::array<ARMEmitter::VRegister, 4> FreeFPRs {VTMP1, VTMP1, VTMP1, VTMP1};
  const bool Use64B = FindFreeDynamicFPRs(IR, GeneralFPRegisters, StaticFPRegisters.size(), FreeFPRs.data(), 4) == 4;
  const auto VA = Use64B ? FreeFPRs[0] : VTMP1;
  const auto VB = Use64B ? FreeFPRs[1] : VTMP2;
  const auto VR0 = Use64B ? FreeFPRs[2] : VTMP1;
  const auto VR1 = Use64B ? FreeFPRs[3] : VTMP2;

  ARMEmitter::BiDirectionalLabel OuterLoop {};
  ARMEmitter::BackwardLabel VecLoop {};
  ARMEmitter::ForwardLabel Try32FromRem {};
  ARMEmitter::ForwardLabel Try16 {};
  ARMEmitter::ForwardLabel PageChunksDone {};
  ARMEmitter::ForwardLabel MaxOffsetReady {};
  ARMEmitter::ForwardLabel VecLoopReady {};
  ARMEmitter::ForwardLabel PageBridgeScalar {};
  ARMEmitter::ForwardLabel TailScalar {};
  ARMEmitter::ForwardLabel VecExhausted {};
  ARMEmitter::ForwardLabel Found64 {};
  ARMEmitter::ForwardLabel FoundChunk2 {};
  ARMEmitter::ForwardLabel Found {};
  ARMEmitter::ForwardLabel Done {};

  (void)Bind(&OuterLoop);
  // Entry invariant: TMP1 == (Length >> Log2Lanes) in [1 .. 2^63 - 1], NZCV untouched before chunk 0 loads.
  // SafeBytes = 4096 - max(DstAddr & 0xFFF, SrcAddr & 0xFFF) in [1 .. 4096], without clobbering NZCV.
  and_(ARMEmitter::Size::i64Bit, TMP4, DstAddr, 0xFFF);
  and_(ARMEmitter::Size::i64Bit, TMP2, SrcAddr, 0xFFF);
  if (CTX->HostFeatures.SupportsCSSC) {
    umax(ARMEmitter::Size::i64Bit, TMP2, TMP4, TMP2);
  } else {
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP4, TMP2);
    (void)tbnz(TMP3, 63, &MaxOffsetReady);
    mov(ARMEmitter::Size::i64Bit, TMP2, TMP4);
    (void)Bind(&MaxOffsetReady);
  }
  movz(ARMEmitter::Size::i64Bit, TMP3, 4096);
  sub(ARMEmitter::Size::i64Bit, TMP2, TMP3, TMP2);
  lsr(ARMEmitter::Size::i64Bit, TMP3, TMP2, 4);
  (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageBridgeScalar);

  // VecChunks = min(TMP1, SafeVecChunks) in [1 .. 256] without clobbering NZCV.
  // Because Log2Lanes >= 1, TMP1 <= UINT64_MAX >> 1 < 2^63, so (TMP1 - TMP3) never overflows signed 64-bit.
  if (CTX->HostFeatures.SupportsCSSC) {
    umin(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP1);
  } else {
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP1, TMP3);
    (void)tbz(TMP4, 63, &VecLoopReady);
    mov(ARMEmitter::Size::i64Bit, TMP3, TMP1);
    (void)Bind(&VecLoopReady);
  }

  // Save VecChunks in TMP4 so VecLoop avoids decrementing Length every chunk.
  // Chunk 0 executes with Length untouched (fault-atomic); subsequent chunks stay within the same validated 4 KiB pages.
  mov(ARMEmitter::Size::i64Bit, TMP4, TMP3);
  if (Use64B) {
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP3, 3);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, ~3ULL);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &Try32FromRem);

    (void)Bind(&VecLoop);
    // Load [DstAddr, #0..31] and [SrcAddr, #0..31] first so any page fault happens before pointer mutation.
    LoadVectorPair(VTMP1, VTMP2, DstAddr, 0);
    LoadVectorPair(VR0, VR1, SrcAddr, 0);
    if (REPE) {
      eor(VTMP1.Q(), VTMP1.Q(), VR0.Q());
      eor(VTMP2.Q(), VTMP2.Q(), VR1.Q());
    } else {
      cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q(), VR0.Q());
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q(), VR1.Q());
    }
    LoadVectorPair(VA, VB, DstAddr, 32);
    LoadVectorPair(VR0, VR1, SrcAddr, 32);
    if (REPE) {
      eor(VA.Q(), VA.Q(), VR0.Q());
      eor(VB.Q(), VB.Q(), VR1.Q());
    } else {
      cmeq(SubRegSize, VA.Q(), VA.Q(), VR0.Q());
      cmeq(SubRegSize, VB.Q(), VB.Q(), VR1.Q());
    }
    orr(VR0.Q(), VTMP1.Q(), VTMP2.Q());
    orr(VR1.Q(), VA.Q(), VB.Q());
    orr(VR0.Q(), VR0.Q(), VR1.Q());
    umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found64);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 64);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 64);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 4);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &VecLoop);

    (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &PageChunksDone);
    (void)Bind(&Try32FromRem);
    mov(ARMEmitter::Size::i64Bit, TMP3, TMP2);
    (void)tbz(TMP3, 1, &Try16);
    LoadVectorPair(VA, VB, DstAddr, 0);
    LoadVectorPair(VR0, VR1, SrcAddr, 0);
    if (REPE) {
      eor(VA.Q(), VA.Q(), VR0.Q());
      eor(VB.Q(), VB.Q(), VR1.Q());
    } else {
      cmeq(SubRegSize, VA.Q(), VA.Q(), VR0.Q());
      cmeq(SubRegSize, VB.Q(), VB.Q(), VR1.Q());
    }
    orr(VR0.Q(), VA.Q(), VB.Q());
    umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundChunk2);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 32);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 32);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 2);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageChunksDone);

    (void)Bind(&Try16);
    // Exactly 1 remaining 16B chunk (TMP3 == 1).
    ldr(VTMP1.Q(), DstAddr, 0);
    ldr(VTMP2.Q(), SrcAddr, 0);
    cmeq(SubRegSize, VTMP2.Q(), VTMP1.Q(), VTMP2.Q());
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    if (REPE) {
      mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
    }
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 16);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 16);
    (void)Bind(&PageChunksDone);
  } else {
    (void)Bind(&VecLoop);
    // Load both 16B vectors before updating either pointer (100% page-safe and fault-atomic).
    ldr(VTMP1.Q(), DstAddr, 0);
    ldr(VTMP2.Q(), SrcAddr, 0);
    if (REPE) {
      // Keep exact bytewise XOR diff in VTMP2 so Found never needs to reload vectors.
      eor(VTMP2.Q(), VTMP1.Q(), VTMP2.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP2.Q(), VTMP2.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP1.D());
    } else {
      cmeq(SubRegSize, VTMP2.Q(), VTMP1.Q(), VTMP2.Q());
      shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    }
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 16);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &VecLoop);
  }

  // Page/chunk run completed with no stop trigger: commit all completed chunks to Length once.
  sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
  (void)cbz(ARMEmitter::Size::i64Bit, Length, &VecExhausted);
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, Log2Lanes);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &OuterLoop);
  (void)b(&TailScalar);

  (void)Bind(&VecExhausted);
  // Recover the final compared pair from the just-loaded 16B chunks.
  EmitLoadElemPrev(*this, ElemBytes, LastDst, DstAddr);
  EmitLoadElemPrev(*this, ElemBytes, LastSrc, SrcAddr);
  (void)b(&Done);

  if (Use64B) {
    auto EmitCmpsChunkMask = [&](ARMEmitter::VRegister V) {
      if (REPE) {
        cmeq(SubRegSize, V.Q(), V.Q());
        shrn(ARMEmitter::SubRegSize::i8Bit, V.D(), V.D(), 4);
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), V.D());
        mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
      } else {
        shrn(ARMEmitter::SubRegSize::i8Bit, V.D(), V.D(), 4);
        fmov(ARMEmitter::Size::i64Bit, TMP1.R(), V.D());
      }
    };

    (void)Bind(&Found64);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    EmitCmpsChunkMask(VTMP1);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 16);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);

    EmitCmpsChunkMask(VTMP2);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 16);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);

    (void)Bind(&FoundChunk2);
    EmitCmpsChunkMask(VA);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 16);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 16);
    sub(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);

    // Chunks 0..2 had no stop trigger, so VB is guaranteed to produce a non-zero mask.
    EmitCmpsChunkMask(VB);
  }

  (void)Bind(&Found);
  // Commit chunks completed prior to the matching chunk (TMP4 - TMP3) before subtracting intra-chunk lane index.
  sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
  sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
  if (!Use64B && REPE) {
    // Convert XOR diff in VTMP2 into an element-width mismatch nibble mask in TMP1 (guaranteed != 0).
    cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  }
  if (CTX->HostFeatures.SupportsCSSC) {
    ctz(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  } else {
    rbit(ARMEmitter::Size::i64Bit, TMP1, TMP1);
    clz(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  }
  lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, 2 + Log2Size);
  EmitLoadElemIndexed(*this, ElemBytes, LastDst, DstAddr, TMP1);
  EmitLoadElemIndexed(*this, ElemBytes, LastSrc, SrcAddr, TMP1);
  add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
  if (Log2Size == 0) {
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, TMP1);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, TMP1);
  } else {
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, TMP1, ARMEmitter::ShiftType::LSL, Log2Size);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, TMP1, ARMEmitter::ShiftType::LSL, Log2Size);
  }
  sub(ARMEmitter::Size::i64Bit, Length, Length, TMP1);
  (void)b(&Done);

  (void)Bind(&PageBridgeScalar);
  // SafeBytes (TMP2) is in [1 .. 15] and Length >= Lanes.
  if (ElemBytes == 1) {
    mov(ARMEmitter::Size::i64Bit, TMP3, TMP2);
  } else {
    add(ARMEmitter::Size::i64Bit, TMP3, TMP2, ElemBytes - 1);
    lsr(ARMEmitter::Size::i64Bit, TMP3, TMP3, Log2Size);
  }
  {
    ARMEmitter::BackwardLabel BridgeLoop {};
    (void)Bind(&BridgeLoop);
    EmitLoadElem(*this, ElemBytes, LastDst, DstAddr);
    EmitLoadElem(*this, ElemBytes, LastSrc, SrcAddr);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, ElemBytes);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, ElemBytes);
    sub(ARMEmitter::Size::i64Bit, Length, Length, 1);
    subs(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    ccmp(CmpSize, LastSrc, LastDst, REPE ? ARMEmitter::StatusFlags::None : ARMEmitter::StatusFlags::Flag_Z, ARMEmitter::Condition::CC_NE);
    (void)b(REPE ? ARMEmitter::Condition::CC_EQ : ARMEmitter::Condition::CC_NE, &BridgeLoop);
    cmp(CmpSize, LastSrc, LastDst);
    (void)b(REPE ? ARMEmitter::Condition::CC_NE : ARMEmitter::Condition::CC_EQ, &Done);
  }
  (void)cbz(ARMEmitter::Size::i64Bit, Length, &Done);
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, Log2Lanes);
  (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &OuterLoop);

  // Remaining tail (1 <= Length < Lanes).
  (void)Bind(&TailScalar);
  EmitCmpsScalarLoop(*this, ElemBytes, REPE, false, DstAddr, SrcAddr, Length, LastSrc, LastDst);

  (void)Bind(&Done);
}

} // namespace FEXCore::CPU
