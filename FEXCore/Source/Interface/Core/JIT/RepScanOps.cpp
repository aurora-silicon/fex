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
#include <initializer_list>

namespace FEXCore::CPU {

namespace {

  // Discovers unpinned dynamic FPRs that are dead at Node so self-contained vector scan stubs
  // can use them without spilling. A dynamic FPR is unusable only if it is reserved for pinned
  // vector state, read before redefined after Node in Node's block, or (in multiblock units) has
  // an upward-exposed use in any block (which soundly protects cross-block/LICM-hoisted FPRs).
  size_t FindFreeDynamicFPRs(const IR::IRListView* IR, IR::Ref Node, bool HasMultipleBlocks, uint64_t CurrentPinnedSlots,
                             std::span<const ARMEmitter::VRegister> GeneralFPRegisters, size_t NumStaticFPRegisters,
                             ARMEmitter::VRegister* Out, size_t Wanted) {
    if (!IR->PostRA() || GeneralFPRegisters.empty() || Wanted == 0) {
      return 0;
    }

    const size_t NumDyn = GeneralFPRegisters.size();
    LOGMAN_THROW_A_FMT(NumDyn <= 32, "Too many dynamic FPRs");

    auto CountPinnedSlots = [](uint64_t PinnedSlots) -> uint32_t {
      uint32_t SlotCount = 0;
      while (SlotCount < IR::MaxPinnedFPRs && ((PinnedSlots >> (SlotCount * 8)) & 0xFFU) != 0) {
        ++SlotCount;
      }
      return SlotCount;
    };

    uint32_t MaxPinned = CountPinnedSlots(CurrentPinnedSlots);
    for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
      const auto* BlockOp = BlockHeader->C<IR::IROp_CodeBlock>();
      MaxPinned = std::max<uint32_t>(MaxPinned, BlockOp->NumPinnedFPRs);
      MaxPinned = std::max<uint32_t>(MaxPinned, CountPinnedSlots(BlockOp->PinnedFPRSlots));
    }

    const size_t UnpinnedLimit = MaxPinned < NumDyn ? (NumDyn - MaxPinned) : 0;
    if (UnpinnedLimit == 0) {
      return 0;
    }

    auto PhysToDynBit = [&](IR::PhysicalRegister Phys) -> uint32_t {
      const auto Class = Phys.AsRegClass();
      if (Class == IR::RegClass::FPR) {
        if (Phys.Reg < NumDyn) {
          return 1U << Phys.Reg;
        }
      } else if (Class == IR::RegClass::FPRFixed && Phys.Reg >= NumStaticFPRegisters) {
        const size_t Pin = Phys.Reg - NumStaticFPRegisters;
        if (Pin < NumDyn) {
          return 1U << (NumDyn - 1 - Pin);
        }
      }
      return 0;
    };

    uint32_t LiveMask = 0;
    auto ScanRange = [&](IR::OrderedNodeWrapper CurWrap) {
      uint32_t DefinedMask = 0;
      auto MarkUsePhys = [&](IR::PhysicalRegister Phys) {
        const uint32_t Bit = PhysToDynBit(Phys);
        if (Bit != 0 && (DefinedMask & Bit) == 0) {
          LiveMask |= Bit;
        }
      };
      auto MarkUseArg = [&](IR::OrderedNodeWrapper Arg) {
        if (Arg.IsImmediate()) {
          MarkUsePhys(IR::PhysicalRegister(Arg));
        }
      };
      auto MarkDefPhys = [&](IR::PhysicalRegister Phys) {
        DefinedMask |= PhysToDynBit(Phys);
      };
      auto MarkDefArg = [&](IR::OrderedNodeWrapper Arg) {
        if (Arg.IsImmediate()) {
          MarkDefPhys(IR::PhysicalRegister(Arg));
        }
      };

      for (; !CurWrap.IsInvalid();) {
        IR::Ref CurNode = IR->GetNode(CurWrap);
        CurWrap = CurNode->Header.Next;
        const auto* CurOp = IR->GetOp<IR::IROp_Header>(CurNode);
        const auto OpCode = CurOp->Op;
        if (OpCode == IR::OP_ENDBLOCK) {
          break;
        }
        if (OpCode == IR::OP_GUESTOPCODE || OpCode == IR::OP_INLINECONSTANT || OpCode == IR::OP_INLINEENTRYPOINTOFFSET ||
            OpCode == IR::OP_INVALIDATEFLAGS) {
          continue;
        }

        switch (OpCode) {
        case IR::OP_LOADREGISTER: {
          const auto* LoadOp = CurOp->C<IR::IROp_LoadRegister>();
          if (LoadOp->Class == IR::RegClass::FPR) {
            MarkUsePhys(IR::PhysicalRegister(IR::RegClass::FPRFixed, LoadOp->Reg));
          }
          MarkDefPhys(IR::PhysicalRegister(CurNode));
          continue;
        }
        case IR::OP_STOREREGISTER: {
          MarkUseArg(CurOp->Args[0]);
          MarkDefPhys(IR::PhysicalRegister(CurNode));
          continue;
        }
        case IR::OP_LOADCONTEXTPAIR: {
          const auto* Op = CurOp->C<IR::IROp_LoadContextPair>();
          MarkDefArg(Op->OutValue1);
          MarkDefArg(Op->OutValue2);
          continue;
        }
        case IR::OP_FILLREGISTERPAIR: {
          const auto* Op = CurOp->C<IR::IROp_FillRegisterPair>();
          MarkDefArg(Op->OutValue1);
          MarkDefArg(Op->OutValue2);
          continue;
        }
        case IR::OP_LOADMEMPAIR: {
          const auto* Op = CurOp->C<IR::IROp_LoadMemPair>();
          MarkUseArg(Op->Addr);
          MarkDefArg(Op->OutValue1);
          MarkDefArg(Op->OutValue2);
          continue;
        }
        case IR::OP_VLOADVECTORMASKEDPAIR: {
          const auto* Op = CurOp->C<IR::IROp_VLoadVectorMaskedPair>();
          MarkUseArg(Op->Mask1);
          MarkUseArg(Op->Mask2);
          MarkUseArg(Op->Addr);
          MarkDefArg(Op->OutValue1);
          MarkDefArg(Op->OutValue2);
          continue;
        }
        case IR::OP_VLOADVECTORGATHERMASKEDPAIR: {
          const auto* Op = CurOp->C<IR::IROp_VLoadVectorGatherMaskedPair>();
          MarkUseArg(Op->Incoming1);
          MarkUseArg(Op->Incoming2);
          MarkUseArg(Op->Mask1);
          MarkUseArg(Op->Mask2);
          MarkUseArg(Op->AddrBase);
          MarkUseArg(Op->VectorIndexLow);
          MarkUseArg(Op->VectorIndexHigh);
          MarkDefArg(Op->OutValue1);
          MarkDefArg(Op->OutValue2);
          continue;
        }
        case IR::OP_VSTRINGEQUALANY: {
          const auto* Op = CurOp->C<IR::IROp_VStringEqualAny>();
          MarkUseArg(Op->Src1);
          MarkUseArg(Op->Src2);
          MarkUseArg(Op->Inv1);
          MarkDefArg(Op->OutMatches);
          MarkDefArg(Op->OutTemp);
          continue;
        }
        case IR::OP_VSTRINGRANGES: {
          const auto* Op = CurOp->C<IR::IROp_VStringRanges>();
          MarkUseArg(Op->Src1);
          MarkUseArg(Op->Src2);
          MarkUseArg(Op->Inv1);
          MarkDefArg(Op->OutMatches);
          MarkDefArg(Op->OutTemp);
          continue;
        }
        case IR::OP_F64SINCOS: {
          const auto* Op = CurOp->C<IR::IROp_F64SINCOS>();
          MarkUseArg(Op->Src);
          MarkDefArg(Op->OutSin);
          MarkDefArg(Op->OutCos);
          continue;
        }
        case IR::OP_F80SINCOS: {
          const auto* Op = CurOp->C<IR::IROp_F80SINCOS>();
          MarkUseArg(Op->X80Src);
          MarkDefArg(Op->OutSin);
          MarkDefArg(Op->OutCos);
          continue;
        }
        default: break;
        }

        const int NumArgs = IR::GetRAArgs(OpCode);
        for (int s = 0; s < NumArgs; ++s) {
          MarkUseArg(CurOp->Args[s]);
        }
        if (IR::GetHasDest(OpCode)) {
          MarkDefPhys(IR::PhysicalRegister(CurNode));
        }
      }
    };

    ScanRange(Node->Header.Next);
    if (HasMultipleBlocks) {
      for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
        const auto* BlockOp = BlockHeader->C<IR::IROp_CodeBlock>();
        ScanRange(BlockOp->Begin);
      }
    }

    size_t Found = 0;
    for (size_t i = 0; i < UnpinnedLimit && Found < Wanted; ++i) {
      if ((LiveMask & (1U << i)) == 0) {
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

void EmitScasAssignValue(Arm64JITCore& JIT, uint32_t ElemBytes, bool ZeroVal, ARMEmitter::Register Dst, ARMEmitter::Register Value) {
  if (ZeroVal) {
    JIT.mov(ARMEmitter::Size::i64Bit, Dst, ARMEmitter::Reg::zr);
  } else {
    switch (ElemBytes) {
    case 1: JIT.uxtb(ARMEmitter::Size::i32Bit, Dst, Value); break;
    case 2: JIT.uxth(ARMEmitter::Size::i32Bit, Dst, Value); break;
    case 4: JIT.mov(ARMEmitter::Size::i32Bit, Dst, Value); break;
    case 8: JIT.mov(ARMEmitter::Size::i64Bit, Dst, Value); break;
    default: FEX_UNREACHABLE;
    }
  }
}

// Convert a 32-byte difference pair (REPE && ElemBytes > 1) into a 64-bit nibble mask
// (one nibble per 2-byte pair) without reloading memory.
void EmitScanPairMask(Arm64JITCore& JIT, ARMEmitter::VRegister V0, ARMEmitter::VRegister V1, ARMEmitter::Register Dst) {
  const auto Byte = ARMEmitter::SubRegSize::i8Bit;
  JIT.umaxp(Byte, V0.Q(), V0.Q(), V1.Q());
  JIT.cmtst(Byte, V0.Q(), V0.Q(), V0.Q());
  JIT.shrn(Byte, V0.D(), V0.D(), 4);
  JIT.fmov(ARMEmitter::Size::i64Bit, Dst, V0.D());
}

// Branchlessly extract the first non-zero 16-byte chunk mask from (V0, V1) into TMP1
// and the winning chunk index (0 or 1) into TMP2. Clobbers TMP1..TMP3, V0, V1, and NZCV.
void EmitScanHit2Branchless(Arm64JITCore& JIT, uint32_t ElemBytes, bool REPE, bool ZeroScan, ARMEmitter::VRegister V0, ARMEmitter::VRegister V1) {
  const auto Byte = ARMEmitter::SubRegSize::i8Bit;
  if (REPE) {
    JIT.cmtst(Byte, V0.Q(), V0.Q(), V0.Q());
    JIT.cmtst(Byte, V1.Q(), V1.Q(), V1.Q());
  } else if (ZeroScan) {
    const auto SubRegSize = OpSizeToSubRegSize(ElemBytes);
    JIT.cmeq(SubRegSize, V0.Q(), V0.Q());
    JIT.cmeq(SubRegSize, V1.Q(), V1.Q());
  }
  JIT.shrn(Byte, V0.D(), V0.D(), 4);
  JIT.shrn(Byte, V1.D(), V1.D(), 4);
  JIT.fmov(ARMEmitter::Size::i64Bit, TMP1.R(), V0.D());
  JIT.fmov(ARMEmitter::Size::i64Bit, TMP3.R(), V1.D());
  JIT.cmp(ARMEmitter::Size::i64Bit, TMP1, 0);
  JIT.csel(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3, ARMEmitter::Condition::CC_NE);
  JIT.cset(ARMEmitter::Size::i64Bit, TMP2, ARMEmitter::Condition::CC_EQ);
}

// Branchlessly extract the first non-zero chunk/pair mask across the 64-byte scan
// (VTMP1, VTMP2, VA, VB) into TMP1 and its 64-bit mask index into TMP2 (0..1 for PairBytes,
// 0..3 otherwise). Eliminates up to 3 data-dependent branches on variable-length matches.
// Clobbers TMP1..TMP4, VTMP1, VTMP2, VA, VB, and NZCV.
void EmitScanHit4Branchless(Arm64JITCore& JIT, uint32_t ElemBytes, bool REPE, bool ZeroScan, ARMEmitter::VRegister VA, ARMEmitter::VRegister VB) {
  const auto Byte = ARMEmitter::SubRegSize::i8Bit;
  if (REPE && ElemBytes > 1) {
    EmitScanPairMask(JIT, VTMP1, VTMP2, TMP1);
    EmitScanPairMask(JIT, VA, VB, TMP3);
    JIT.cmp(ARMEmitter::Size::i64Bit, TMP1, 0);
    JIT.csel(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3, ARMEmitter::Condition::CC_NE);
    JIT.cset(ARMEmitter::Size::i64Bit, TMP2, ARMEmitter::Condition::CC_EQ);
    return;
  }

  if (REPE) {
    JIT.cmtst(Byte, VTMP1.Q(), VTMP1.Q(), VTMP1.Q());
    JIT.cmtst(Byte, VTMP2.Q(), VTMP2.Q(), VTMP2.Q());
    JIT.cmtst(Byte, VA.Q(), VA.Q(), VA.Q());
    JIT.cmtst(Byte, VB.Q(), VB.Q(), VB.Q());
  } else if (ZeroScan) {
    const auto SubRegSize = OpSizeToSubRegSize(ElemBytes);
    JIT.cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q());
    JIT.cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    JIT.cmeq(SubRegSize, VA.Q(), VA.Q());
    JIT.cmeq(SubRegSize, VB.Q(), VB.Q());
  }
  JIT.shrn(Byte, VTMP1.D(), VTMP1.D(), 4);
  JIT.shrn(Byte, VTMP2.D(), VTMP2.D(), 4);
  JIT.shrn(Byte, VA.D(), VA.D(), 4);
  JIT.shrn(Byte, VB.D(), VB.D(), 4);
  JIT.fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP1.D());
  JIT.fmov(ARMEmitter::Size::i64Bit, TMP2.R(), VTMP2.D());
  JIT.fmov(ARMEmitter::Size::i64Bit, TMP3.R(), VA.D());
  JIT.fmov(ARMEmitter::Size::i64Bit, TMP4.R(), VB.D());

  // Parallel 2-level branchless priority select across chunks 0..3.
  JIT.cmp(ARMEmitter::Size::i64Bit, TMP1, 0);
  JIT.csel(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2, ARMEmitter::Condition::CC_NE);
  JIT.cset(ARMEmitter::Size::i64Bit, TMP2, ARMEmitter::Condition::CC_EQ);

  JIT.cmp(ARMEmitter::Size::i64Bit, TMP3, 0);
  JIT.csel(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP4, ARMEmitter::Condition::CC_NE);
  JIT.cset(ARMEmitter::Size::i64Bit, TMP4, ARMEmitter::Condition::CC_EQ);
  JIT.add(ARMEmitter::Size::i64Bit, TMP4, TMP4, 2);

  JIT.cmp(ARMEmitter::Size::i64Bit, TMP1, 0);
  JIT.csel(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3, ARMEmitter::Condition::CC_NE);
  JIT.csel(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP4, ARMEmitter::Condition::CC_NE);
}

void EmitCtz64(Arm64JITCore& JIT, bool SupportsCSSC, ARMEmitter::Register Reg) {
  if (SupportsCSSC) {
    JIT.ctz(ARMEmitter::Size::i64Bit, Reg, Reg);
  } else {
    JIT.rbit(ARMEmitter::Size::i64Bit, Reg, Reg);
    JIT.clz(ARMEmitter::Size::i64Bit, Reg, Reg);
  }
}

void EmitScanTailMask(Arm64JITCore& JIT, bool REPE, bool PairBytes) {
  if (PairBytes) {
    // Both bytes in each halfword of the equality mask agree. Duplicate
    // the even bytes so the first hit uses the same layout as EmitScanHit.
    JIT.uzp1(ARMEmitter::SubRegSize::i8Bit, VTMP2.Q(), VTMP2.Q(), VTMP2.Q());
  }
  JIT.shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
  JIT.fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
  if (REPE) {
    JIT.mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  }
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

  // Unsigned Length >= VectorEntryThreshold check (safe for all uint64_t including UINT64_MAX)
  // without clobbering NZCV. Byte and word scans enter the vector stub at >= 8 bytes so 8..15B
  // buffers take the 8-byte fast path instead of an 8..15-iteration scalar loop.
  const uint32_t DispatchShift = ElemBytes <= 2 ? (Log2Lanes - 1) : Log2Lanes;
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, DispatchShift);
  cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP1, &PendingOpStubs[VecStubIdx].ColdLabel);

  // Short-buffer inline forward scalar path.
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
  const auto Addr = GetReg(Op->InoutAddr);
  const auto Length = GetReg(Op->InoutLength);
  const auto LastMem = GetReg(Op->OutLastMem);

  // Discover dead unpinned dynamic FPRs to select the highest scan tier:
  //  - Use64B: 3/4 free FPRs (ZeroVal) or 4/5 free FPRs (!ZeroVal) -> 64B/iter (2x ldp), branchless hit
  //  - Use32BReload: < 3 free FPRs on zero byte/word/dword scans or zero REPE -> existing 32B/iter loop
  //  - Use32BNoReload: 2..3 free FPRs (!ZeroVal) or 1..2 free FPRs (64-bit zero REPNZ) -> 32B/iter (1x ldp), branchless hit
  //  - 16B fallback: 0..1 free FPRs on non-zero scans -> 16B/iter
  std::array<ARMEmitter::VRegister, 5> FreeFPRs {VTMP1, VTMP1, VTMP1, VTMP1, VTMP1};
  const size_t WantedFPRs = ZeroVal ? 4 : 5;
  const size_t NumFreeFPRs = FindFreeDynamicFPRs(IR, Node, HasMultipleBlocks, CurrentPinnedSlots, GeneralFPRegisters,
                                                 StaticFPRegisters.size(), FreeFPRs.data(), WantedFPRs);
  const bool Use64B = NumFreeFPRs >= (ZeroVal ? 3 : 4);
  const bool HasVR1 = NumFreeFPRs >= WantedFPRs;
  const bool Use32BReload = !Use64B && (UseZeroScan || UseZeroRepe);
  const bool Use32BNoReload = !Use64B && !Use32BReload && NumFreeFPRs >= (ZeroVal ? 1 : 2);
  const bool PairBytes = (Use64B || Use32BNoReload) && REPE && ElemBytes > 1;
  const uint32_t MaskShift = (PairBytes ? 1 : 2) + Log2Size;
  const uint32_t ChunkElemShift = 6 - MaskShift;
  const bool HasMultiMask = Use64B || (Use32BNoReload && !PairBytes);
  const bool SupportTry8 = ElemBytes <= 2;

  const auto VA = Use64B ? FreeFPRs[0] : VTMP1;
  const auto VB = Use64B ? FreeFPRs[1] : VTMP2;
  const auto VR0 = Use64B ? FreeFPRs[2] : (Use32BNoReload ? FreeFPRs[ZeroVal ? 0 : 1] : VTMP1);
  const auto VR1 = (Use64B && HasVR1) ? FreeFPRs[3] : VR0;
  const auto VNeedle = ZeroVal ? VTMP1 : (Use64B ? FreeFPRs[HasVR1 ? 4 : 3] : (Use32BNoReload ? FreeFPRs[0] : VTMP1));

  ARMEmitter::BiDirectionalLabel OuterLoop {};
  ARMEmitter::BackwardLabel VecLoop {};
  ARMEmitter::ForwardLabel Try32FromRem {};
  ARMEmitter::ForwardLabel Try16 {};
  ARMEmitter::ForwardLabel VecLoop16Only {};
  ARMEmitter::ForwardLabel PageChunksDone {};
  ARMEmitter::ForwardLabel VecLoopReady {};
  ARMEmitter::ForwardLabel PageBridgeScalar {};
  ARMEmitter::ForwardLabel Try8 {};
  ARMEmitter::ForwardLabel TailScalar {};
  ARMEmitter::BiDirectionalLabel VecExhausted {};
  ARMEmitter::ForwardLabel Found64 {};
  ARMEmitter::ForwardLabel FoundChunk2 {};
  ARMEmitter::ForwardLabel Found32 {};
  ARMEmitter::ForwardLabel FoundRace {};
  ARMEmitter::ForwardLabel Found {};
  ARMEmitter::ForwardLabel FoundMaskReady {};
  ARMEmitter::BiDirectionalLabel FoundMultiMask {};
  ARMEmitter::BiDirectionalLabel FoundSingleMask {};
  ARMEmitter::BiDirectionalLabel FoundCtz {};
  ARMEmitter::BackwardLabel Found8 {};
  ARMEmitter::ForwardLabel Done {};

  if (SupportTry8) {
    // Entry TMP1 == Length >> (Log2Lanes - 1) >= 1; shift once more for 16B chunks.
    // When 0, 8..15 bytes remain -> jump straight to the pure-GPR SWAR 8-byte fast path
    // before broadcasting VNeedle so short scans never touch NEON.
    lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &Try8);
  }

  // Broadcast non-zero search element across VNeedle/VTMP1 without touching NZCV.
  // ZeroVal uses zero-compare / umin+uminv / orr+umaxp directly, freeing VTMP1.
  if (!ZeroVal) {
    dup(SubRegSize, VNeedle.Q(), Value);
  }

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
    // branchlessly from registers with zero memory reloads and zero FoundRace.
    // Keep the tail count in TMP3 so it is ready for either tail or a hit.
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP3, ~3ULL);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, 3);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &Try32FromRem);

    (void)Bind(&VecLoop);
    LoadVectorPair(VTMP1, VTMP2, Addr, 0);
    LoadVectorPair(VA, VB, Addr, 32);
    if (UseZeroScan) {
      umin(SubRegSize, VR0.Q(), VTMP1.Q(), VTMP2.Q());
      if (HasVR1) {
        umin(SubRegSize, VR1.Q(), VA.Q(), VB.Q());
        umin(SubRegSize, VR0.Q(), VR0.Q(), VR1.Q());
      } else {
        umin(SubRegSize, VR0.Q(), VR0.Q(), VA.Q());
        umin(SubRegSize, VR0.Q(), VR0.Q(), VB.Q());
      }
      uminv(SubRegSize, VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VR0.S());
      (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &Found64);
    } else if (UseZeroRepe) {
      orr(VR0.Q(), VTMP1.Q(), VTMP2.Q());
      if (HasVR1) {
        orr(VR1.Q(), VA.Q(), VB.Q());
        orr(VR0.Q(), VR0.Q(), VR1.Q());
      } else {
        orr(VR0.Q(), VR0.Q(), VA.Q());
        orr(VR0.Q(), VR0.Q(), VB.Q());
      }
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
      if (HasVR1) {
        orr(VR1.Q(), VA.Q(), VB.Q());
        orr(VR0.Q(), VR0.Q(), VR1.Q());
      } else {
        orr(VR0.Q(), VR0.Q(), VA.Q());
        orr(VR0.Q(), VR0.Q(), VB.Q());
      }
      umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found64);
    }
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 64);
    sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 4);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &VecLoop);

    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageChunksDone);
    (void)Bind(&Try32FromRem);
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
    EmitScanTailMask(*this, REPE, PairBytes);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    (void)Bind(&PageChunksDone);
  } else if (Use32BNoReload) {
    // 32B/iter unrolled scan under moderate FPR pressure: retains VTMP1/VTMP2 across the
    // reduction in VR0 for zero-reload branchless hit extraction in all scan modes.
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP3, ~1ULL);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &Try16);

    (void)Bind(&VecLoop);
    LoadVectorPair(VTMP1, VTMP2, Addr, 0);
    if (UseZeroScan) {
      umin(SubRegSize, VR0.Q(), VTMP1.Q(), VTMP2.Q());
      uminv(SubRegSize, VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i32Bit, TMP1.R(), VR0.S());
      (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &FoundChunk2);
    } else if (UseZeroRepe) {
      orr(VR0.Q(), VTMP1.Q(), VTMP2.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundChunk2);
    } else {
      if (ZeroVal) {
        cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q());
        cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
      } else if (!REPE) {
        cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q(), VNeedle.Q());
        cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q(), VNeedle.Q());
      } else {
        eor(VTMP1.Q(), VTMP1.Q(), VNeedle.Q());
        eor(VTMP2.Q(), VTMP2.Q(), VNeedle.Q());
      }
      orr(VR0.Q(), VTMP1.Q(), VTMP2.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundChunk2);
    }
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 32);
    sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 2);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &VecLoop);

    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageChunksDone);
    (void)Bind(&Try16);
    // Exactly 1 remaining 16B chunk (TMP3 == 1).
    ldr(VTMP2.Q(), Addr, 0);
    if (ZeroVal) {
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    } else {
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q(), VNeedle.Q());
    }
    EmitScanTailMask(*this, REPE, PairBytes);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 16);
    (void)Bind(&PageChunksDone);
  } else if (Use32BReload) {
    // Fallback 32B/iter unrolled zero-scan/zero-skip when 0 dynamic FPRs are free.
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
  if (SupportTry8) {
    (void)tbnz(Length, Log2Lanes - 1, &Try8);
  }
  (void)b(&TailScalar);

  (void)Bind(&VecExhausted);
  if (REPE) {
    // REPE exhausted Length without mismatching, so the final compared element equals Value.
    EmitScasAssignValue(*this, ElemBytes, ZeroVal, LastMem, Value);
  } else {
    // Recover the final compared element from the just-loaded chunk for exact subtraction flags.
    EmitLoadElemPrev(*this, ElemBytes, LastMem, Addr);
  }
  (void)b(&Done);

  auto EmitScasFoundCommit = [&]() {
    if (!REPE) {
      // REPNZ matched Value: commit exact matched value and advance by (lane + 1) in one step.
      add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
      if (Log2Size == 0) {
        add(ARMEmitter::Size::i64Bit, Addr, Addr, TMP1);
      } else {
        add(ARMEmitter::Size::i64Bit, Addr, Addr, TMP1, ARMEmitter::ShiftType::LSL, Log2Size);
      }
      sub(ARMEmitter::Size::i64Bit, Length, Length, TMP1);
      EmitScasAssignValue(*this, ElemBytes, ZeroVal, LastMem, Value);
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
  };

  if (Use64B) {
    // Primary 64B hit falls straight through FoundMultiMask -> FoundCtz -> commit with zero branches.
    (void)Bind(&Found64);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    EmitScanHit4Branchless(*this, ElemBytes, REPE, UseZeroScan, VA, VB);
  } else if (Use32BNoReload && !PairBytes) {
    // Primary 32B hit falls straight through FoundMultiMask -> FoundCtz -> commit with zero branches.
    (void)Bind(&FoundChunk2);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    EmitScanHit2Branchless(*this, ElemBytes, REPE, UseZeroScan, VTMP1, VTMP2);
  }

  if (HasMultiMask) {
    (void)Bind(&FoundMultiMask);
    lsl(ARMEmitter::Size::i64Bit, TMP3, TMP2, ChunkElemShift);
    if (SupportTry8) {
      movz(ARMEmitter::Size::i64Bit, TMP2, MaskShift);
    }
    (void)Bind(&FoundCtz);
    EmitCtz64(*this, CTX->HostFeatures.SupportsCSSC, TMP1);
    if (SupportTry8) {
      lsrv(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
    } else {
      lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, MaskShift);
    }
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3);
    EmitScasFoundCommit();
    (void)b(&Done);
  }

  if (Use64B) {
    (void)Bind(&FoundChunk2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    if (PairBytes) {
      EmitScanPairMask(*this, VA, VB, TMP1);
      (void)b(&FoundSingleMask);
    } else {
      EmitScanHit2Branchless(*this, ElemBytes, REPE, UseZeroScan, VA, VB);
      (void)b(&FoundMultiMask);
    }
  } else if (Use32BNoReload && PairBytes) {
    (void)Bind(&FoundChunk2);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    EmitScanPairMask(*this, VTMP1, VTMP2, TMP1);
    (void)b(&FoundSingleMask);
  } else if (Use32BReload) {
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

  if (Use32BReload && UseZeroRepe) {
    (void)Bind(&Found);
    // Zero REPE (VecLoop16Only): VTMP2 already holds the unmodified non-zero 16B chunk.
    // Compute element-width mismatch nibble mask in TMP1.
    cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  }

  (void)Bind(&FoundMaskReady);
  // Commit the chunks before this mask. CTZ counts four bits per byte, or four per halfword when PairBytes is set.
  sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
  sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
  (void)Bind(&FoundSingleMask);
  if (SupportTry8) {
    movz(ARMEmitter::Size::i64Bit, TMP2, MaskShift);
  }
  if (HasMultiMask) {
    mov(ARMEmitter::Size::i64Bit, TMP3, ARMEmitter::Reg::zr);
    (void)b(&FoundCtz);
  } else {
    (void)Bind(&FoundCtz);
    EmitCtz64(*this, CTX->HostFeatures.SupportsCSSC, TMP1);
    if (SupportTry8) {
      lsrv(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
    } else {
      lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, MaskShift);
    }
    EmitScasFoundCommit();
    (void)b(&Done);
  }

  if (SupportTry8) {
    (void)Bind(&Found8);
    movz(ARMEmitter::Size::i64Bit, TMP2, 3 + Log2Size);
    if (HasMultiMask) {
      mov(ARMEmitter::Size::i64Bit, TMP3, ARMEmitter::Reg::zr);
    }
    (void)b(&FoundCtz);
  }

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

  if (SupportTry8) {
    (void)tbz(Length, Log2Lanes - 1, &TailScalar);
    (void)Bind(&Try8);
    // 8-byte pure-GPR SWAR fast path for 8..15B buffers and post-vector-loop tails.
    // Avoids NEON loads, cmeq, and FPR->GPR fmov latency while remaining 100% fault-atomic.
    // [Addr, #0..7] stays inside the current 4 KiB page iff ((Addr & 0xFFF) + 7) < 4096 (bit 12 == 0).
    and_(ARMEmitter::Size::i64Bit, TMP2, Addr, 0xFFF);
    add(ARMEmitter::Size::i64Bit, TMP2, TMP2, 7);
    (void)tbnz(TMP2, 12, &TailScalar);
    const uint64_t LoOnes = ElemBytes == 1 ? 0x0101'0101'0101'0101ULL : 0x0001'0001'0001'0001ULL;
    const uint64_t HiBits = ElemBytes == 1 ? 0x8080'8080'8080'8080ULL : 0x8000'8000'8000'8000ULL;
    if (REPE && ZeroVal) {
      ldr(TMP1, Addr, 0);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found8);
    } else if (!REPE && ZeroVal) {
      ldr(TMP1, Addr, 0);
      orr(ARMEmitter::Size::i64Bit, TMP2, ARMEmitter::Reg::zr, LoOnes);
      sub(ARMEmitter::Size::i64Bit, TMP2, TMP1, TMP2);
      bic(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1);
      and_(ARMEmitter::Size::i64Bit, TMP1, TMP2, HiBits);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found8);
    } else {
      ldr(TMP1, Addr, 0);
      if (ElemBytes == 1) {
        uxtb(ARMEmitter::Size::i32Bit, TMP3, Value);
      } else {
        uxth(ARMEmitter::Size::i32Bit, TMP3, Value);
      }
      orr(ARMEmitter::Size::i64Bit, TMP2, ARMEmitter::Reg::zr, LoOnes);
      mul(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
      eor(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3);
      if (!REPE) {
        sub(ARMEmitter::Size::i64Bit, TMP2, TMP1, TMP2);
        bic(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1);
        and_(ARMEmitter::Size::i64Bit, TMP1, TMP2, HiBits);
      }
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found8);
    }
    add(ARMEmitter::Size::i64Bit, Addr, Addr, 8);
    sub(ARMEmitter::Size::i64Bit, Length, Length, 8 >> Log2Size);
    (void)cbz(ARMEmitter::Size::i64Bit, Length, &VecExhausted);
  }

  // Remaining tail (1 <= Length < 8 bytes for byte/word, or 1 <= Length < Lanes for dword/qword).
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

  // Unsigned Length >= VectorEntryThreshold check (safe for all uint64_t including UINT64_MAX)
  // without clobbering NZCV. Byte and word compares enter the vector stub at >= 8 bytes so 8..15B
  // buffers take the 8-byte fast path instead of an 8..15-iteration scalar loop.
  const uint32_t DispatchShift = ElemBytes <= 2 ? (Log2Lanes - 1) : Log2Lanes;
  lsr(ARMEmitter::Size::i64Bit, TMP1, Length, DispatchShift);
  cbnz_OrRestart(ARMEmitter::Size::i64Bit, TMP1, &PendingOpStubs[VecStubIdx].ColdLabel);

  // Short-buffer inline forward scalar path.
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

  // Discover dead unpinned dynamic FPRs to select the highest zero-reload comparison tier:
  //  - Use64B (4 free FPRs): 64B/iter (4x ldp), branchless hit extraction
  //  - Use32BNoReload (2..3 free FPRs): 32B/iter (2x ldp), branchless hit extraction
  //  - 16B fallback (0..1 free FPRs): 16B/iter
  std::array<ARMEmitter::VRegister, 4> FreeFPRs {VTMP1, VTMP1, VTMP1, VTMP1};
  const size_t NumFreeFPRs =
    FindFreeDynamicFPRs(IR, Node, HasMultipleBlocks, CurrentPinnedSlots, GeneralFPRegisters, StaticFPRegisters.size(), FreeFPRs.data(), 4);
  const bool Use64B = NumFreeFPRs == 4;
  const bool Use32BNoReload = !Use64B && NumFreeFPRs >= 2;
  const bool PairBytes = (Use64B || Use32BNoReload) && REPE && ElemBytes > 1;
  const uint32_t MaskShift = (PairBytes ? 1 : 2) + Log2Size;
  const uint32_t ChunkElemShift = 6 - MaskShift;
  const bool HasMultiMask = Use64B || (Use32BNoReload && !PairBytes);
  const bool SupportTry8 = ElemBytes <= 2;
  const auto VA = Use64B ? FreeFPRs[0] : VTMP1;
  const auto VB = Use64B ? FreeFPRs[1] : VTMP2;
  const auto VR0 = Use64B ? FreeFPRs[2] : (Use32BNoReload ? FreeFPRs[0] : VTMP1);
  const auto VR1 = Use64B ? FreeFPRs[3] : (Use32BNoReload ? FreeFPRs[1] : VTMP2);

  ARMEmitter::BiDirectionalLabel OuterLoop {};
  ARMEmitter::BackwardLabel VecLoop {};
  ARMEmitter::ForwardLabel Try32FromRem {};
  ARMEmitter::ForwardLabel Try16 {};
  ARMEmitter::ForwardLabel PageChunksDone {};
  ARMEmitter::ForwardLabel MaxOffsetReady {};
  ARMEmitter::ForwardLabel VecLoopReady {};
  ARMEmitter::ForwardLabel PageBridgeScalar {};
  ARMEmitter::ForwardLabel Try8 {};
  ARMEmitter::ForwardLabel TailScalar {};
  ARMEmitter::BiDirectionalLabel VecExhausted {};
  ARMEmitter::ForwardLabel Found64 {};
  ARMEmitter::ForwardLabel FoundChunk2 {};
  ARMEmitter::ForwardLabel FoundMaskReady {};
  ARMEmitter::BiDirectionalLabel FoundMultiMask {};
  ARMEmitter::BiDirectionalLabel FoundSingleMask {};
  ARMEmitter::BiDirectionalLabel FoundCtz {};
  ARMEmitter::BackwardLabel Found8 {};
  ARMEmitter::ForwardLabel Done {};

  if (SupportTry8) {
    // Entry TMP1 == Length >> (Log2Lanes - 1) >= 1; shift once more for 16B chunks.
    // When 0, 8..15 bytes remain -> jump straight to the pure-GPR SWAR 8-byte fast path.
    lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &Try8);
  }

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
    // Keep the tail count in TMP3 so it is ready for either tail or a hit.
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP3, ~3ULL);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, 3);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &Try32FromRem);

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
    sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 4);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &VecLoop);

    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageChunksDone);
    (void)Bind(&Try32FromRem);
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
    EmitScanTailMask(*this, REPE, PairBytes);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 16);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 16);
    (void)Bind(&PageChunksDone);
  } else if (Use32BNoReload) {
    // 32B/iter unrolled compare under moderate FPR pressure (2..3 free dynamic FPRs).
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP3, ~1ULL);
    and_(ARMEmitter::Size::i64Bit, TMP3, TMP3, 1);
    (void)cbz(ARMEmitter::Size::i64Bit, TMP2, &Try16);

    (void)Bind(&VecLoop);
    LoadVectorPair(VTMP1, VTMP2, DstAddr, 0);
    LoadVectorPair(VR0, VR1, SrcAddr, 0);
    if (REPE) {
      eor(VTMP1.Q(), VTMP1.Q(), VR0.Q());
      eor(VTMP2.Q(), VTMP2.Q(), VR1.Q());
    } else {
      cmeq(SubRegSize, VTMP1.Q(), VTMP1.Q(), VR0.Q());
      cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q(), VR1.Q());
    }
    orr(VR0.Q(), VTMP1.Q(), VTMP2.Q());
    umaxp(ARMEmitter::SubRegSize::i32Bit, VR0.Q(), VR0.Q(), VR0.Q());
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VR0.D());
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundChunk2);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 32);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 32);
    sub(ARMEmitter::Size::i64Bit, TMP2, TMP2, 2);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP2, &VecLoop);

    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &PageChunksDone);
    (void)Bind(&Try16);
    // Exactly 1 remaining 16B chunk (TMP3 == 1).
    ldr(VTMP1.Q(), DstAddr, 0);
    ldr(VTMP2.Q(), SrcAddr, 0);
    cmeq(SubRegSize, VTMP2.Q(), VTMP1.Q(), VTMP2.Q());
    EmitScanTailMask(*this, REPE, PairBytes);
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 16);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 16);
    (void)Bind(&PageChunksDone);
  } else {
    (void)Bind(&VecLoop);
    // Load both 16B vectors before updating either pointer (100% page-safe and fault-atomic).
    ldr(VTMP1.Q(), DstAddr, 0);
    ldr(VTMP2.Q(), SrcAddr, 0);
    if (REPE) {
      // Keep exact bytewise XOR diff in VTMP2 so FoundMaskReady never needs to reload vectors.
      eor(VTMP2.Q(), VTMP1.Q(), VTMP2.Q());
      umaxp(ARMEmitter::SubRegSize::i32Bit, VTMP1.Q(), VTMP2.Q(), VTMP2.Q());
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP1.D());
    } else {
      cmeq(SubRegSize, VTMP2.Q(), VTMP1.Q(), VTMP2.Q());
      shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
      fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    }
    (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &FoundMaskReady);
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
  if (SupportTry8) {
    (void)tbnz(Length, Log2Lanes - 1, &Try8);
  }
  (void)b(&TailScalar);

  (void)Bind(&VecExhausted);
  EmitLoadElemPrev(*this, ElemBytes, LastDst, DstAddr);
  if (REPE) {
    // REPE exhausted Length with all compared pairs equal, so LastSrc == LastDst.
    mov(CmpSize, LastSrc, LastDst);
  } else {
    EmitLoadElemPrev(*this, ElemBytes, LastSrc, SrcAddr);
  }
  (void)b(&Done);

  auto EmitCmpsFoundCommit = [&]() {
    EmitLoadElemIndexed(*this, ElemBytes, LastDst, DstAddr, TMP1);
    if (!REPE) {
      // REPNE stopped on an equal element pair, so LastSrc == LastDst.
      mov(CmpSize, LastSrc, LastDst);
    } else {
      EmitLoadElemIndexed(*this, ElemBytes, LastSrc, SrcAddr, TMP1);
    }
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);
    if (Log2Size == 0) {
      add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, TMP1);
      add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, TMP1);
    } else {
      add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, TMP1, ARMEmitter::ShiftType::LSL, Log2Size);
      add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, TMP1, ARMEmitter::ShiftType::LSL, Log2Size);
    }
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP1);
  };

  if (Use64B) {
    (void)Bind(&Found64);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    EmitScanHit4Branchless(*this, ElemBytes, REPE, false, VA, VB);
  } else if (Use32BNoReload && !PairBytes) {
    (void)Bind(&FoundChunk2);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    EmitScanHit2Branchless(*this, ElemBytes, REPE, false, VTMP1, VTMP2);
  }

  if (HasMultiMask) {
    (void)Bind(&FoundMultiMask);
    lsl(ARMEmitter::Size::i64Bit, TMP3, TMP2, ChunkElemShift);
    if (SupportTry8) {
      movz(ARMEmitter::Size::i64Bit, TMP2, MaskShift);
    }
    (void)Bind(&FoundCtz);
    EmitCtz64(*this, CTX->HostFeatures.SupportsCSSC, TMP1);
    if (SupportTry8) {
      lsrv(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
    } else {
      lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, MaskShift);
    }
    add(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3);
    EmitCmpsFoundCommit();
    (void)b(&Done);
  }

  if (Use64B) {
    (void)Bind(&FoundChunk2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    if (PairBytes) {
      EmitScanPairMask(*this, VA, VB, TMP1);
      (void)b(&FoundSingleMask);
    } else {
      EmitScanHit2Branchless(*this, ElemBytes, REPE, false, VA, VB);
      (void)b(&FoundMultiMask);
    }
  } else if (Use32BNoReload && PairBytes) {
    (void)Bind(&FoundChunk2);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, TMP2);
    sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
    sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
    EmitScanPairMask(*this, VTMP1, VTMP2, TMP1);
    (void)b(&FoundSingleMask);
  }

  (void)Bind(&FoundMaskReady);
  // Commit the chunks before this mask. CTZ counts four bits per byte, or four per halfword when PairBytes is set.
  sub(ARMEmitter::Size::i64Bit, TMP4, TMP4, TMP3);
  sub(ARMEmitter::Size::i64Bit, Length, Length, TMP4, ARMEmitter::ShiftType::LSL, Log2Lanes);
  if (!Use64B && !Use32BNoReload && REPE) {
    // Convert XOR diff in VTMP2 into an element-width mismatch nibble mask in TMP1 (guaranteed != 0).
    cmeq(SubRegSize, VTMP2.Q(), VTMP2.Q());
    shrn(ARMEmitter::SubRegSize::i8Bit, VTMP2.D(), VTMP2.D(), 4);
    fmov(ARMEmitter::Size::i64Bit, TMP1.R(), VTMP2.D());
    mvn(ARMEmitter::Size::i64Bit, TMP1, TMP1);
  }
  (void)Bind(&FoundSingleMask);
  if (SupportTry8) {
    movz(ARMEmitter::Size::i64Bit, TMP2, MaskShift);
  }
  if (HasMultiMask) {
    mov(ARMEmitter::Size::i64Bit, TMP3, ARMEmitter::Reg::zr);
    (void)b(&FoundCtz);
  } else {
    (void)Bind(&FoundCtz);
    EmitCtz64(*this, CTX->HostFeatures.SupportsCSSC, TMP1);
    if (SupportTry8) {
      lsrv(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
    } else {
      lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, MaskShift);
    }
    EmitCmpsFoundCommit();
    (void)b(&Done);
  }

  if (SupportTry8) {
    (void)Bind(&Found8);
    movz(ARMEmitter::Size::i64Bit, TMP2, 3 + Log2Size);
    if (HasMultiMask) {
      mov(ARMEmitter::Size::i64Bit, TMP3, ARMEmitter::Reg::zr);
    }
    (void)b(&FoundCtz);
  }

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

  if (SupportTry8) {
    (void)tbz(Length, Log2Lanes - 1, &TailScalar);
    (void)Bind(&Try8);
    // 8-byte fast path for 8..15B buffers and post-vector-loop tails.
    // Both 8-byte loads stay within their current 4 KiB pages iff ((Addr & 0xFFF) + 7) < 4096.
    and_(ARMEmitter::Size::i64Bit, TMP2, DstAddr, 0xFFF);
    and_(ARMEmitter::Size::i64Bit, TMP3, SrcAddr, 0xFFF);
    add(ARMEmitter::Size::i64Bit, TMP2, TMP2, 7);
    add(ARMEmitter::Size::i64Bit, TMP3, TMP3, 7);
    orr(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP3);
    (void)tbnz(TMP2, 12, &TailScalar);
    if (REPE) {
      // Pure 64-bit GPR compare: zero FPR->GPR fmov latency, fault-atomic before pointer updates.
      ldr(TMP1, DstAddr, 0);
      ldr(TMP2, SrcAddr, 0);
      eor(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found8);
    } else {
      // Pure 64-bit GPR SWAR equal-element detection: ((d - LoOnes) & ~d) & HiBits where d = dst ^ src.
      const uint64_t LoOnes = ElemBytes == 1 ? 0x0101'0101'0101'0101ULL : 0x0001'0001'0001'0001ULL;
      const uint64_t HiBits = ElemBytes == 1 ? 0x8080'8080'8080'8080ULL : 0x8000'8000'8000'8000ULL;
      ldr(TMP1, DstAddr, 0);
      ldr(TMP2, SrcAddr, 0);
      orr(ARMEmitter::Size::i64Bit, TMP3, ARMEmitter::Reg::zr, LoOnes);
      eor(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
      sub(ARMEmitter::Size::i64Bit, TMP2, TMP1, TMP3);
      bic(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP1);
      and_(ARMEmitter::Size::i64Bit, TMP1, TMP2, HiBits);
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP1, &Found8);
    }
    add(ARMEmitter::Size::i64Bit, DstAddr, DstAddr, 8);
    add(ARMEmitter::Size::i64Bit, SrcAddr, SrcAddr, 8);
    sub(ARMEmitter::Size::i64Bit, Length, Length, 8 >> Log2Size);
    (void)cbz(ARMEmitter::Size::i64Bit, Length, &VecExhausted);
  }

  // Remaining tail (1 <= Length < 8 bytes for byte/word, or 1 <= Length < Lanes for dword/qword).
  (void)Bind(&TailScalar);
  EmitCmpsScalarLoop(*this, ElemBytes, REPE, false, DstAddr, SrcAddr, Length, LastSrc, LastDst);

  (void)Bind(&Done);
}

} // namespace FEXCore::CPU
