// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/JITClass.h"

namespace FEXCore::CPU {

namespace {

  enum class RegLiveness {
    Live,
    Killed,
    ReachedEnd,
  };

  // Complete table of all post-RA physical-register writes (kept identical to MiscOps.cpp).
  // Covers single-dest ops (GetHasDest, including OP_PUSH/OP_MEMSET/OP_STOREREGISTER),
  // every multi-dest/in-place op in IR.json (including OP_MEMCPY/OP_PUSHTWO), fixed flag
  // writes, and conservative block/call clobbers.
  bool OpWritesPhysReg(const IR::IROp_Header* CurOp, IR::Ref CurNode, IR::PhysicalRegister TargetReg) {
    const auto Matches = [TargetReg](IR::OrderedNodeWrapper Arg) {
      return Arg.IsImmediate() && IR::PhysicalRegister(Arg) == TargetReg;
    };
    if (IR::GetHasDest(CurOp->Op) && IR::PhysicalRegister(CurNode) == TargetReg) {
      return true;
    }
    switch (CurOp->Op) {
    case IR::OP_STOREREGISTER: return IR::PhysicalRegister(CurNode) == TargetReg;
    case IR::OP_LOADCONTEXTPAIR: {
      const auto* Op = CurOp->C<IR::IROp_LoadContextPair>();
      return Matches(Op->OutValue1) || Matches(Op->OutValue2);
    }
    case IR::OP_FILLREGISTERPAIR: {
      const auto* Op = CurOp->C<IR::IROp_FillRegisterPair>();
      return Matches(Op->OutValue1) || Matches(Op->OutValue2);
    }
    case IR::OP_LOADMEMPAIR: {
      const auto* Op = CurOp->C<IR::IROp_LoadMemPair>();
      return Matches(Op->OutValue1) || Matches(Op->OutValue2);
    }
    case IR::OP_VLOADVECTORMASKEDPAIR: {
      const auto* Op = CurOp->C<IR::IROp_VLoadVectorMaskedPair>();
      return Matches(Op->OutValue1) || Matches(Op->OutValue2);
    }
    case IR::OP_VLOADVECTORGATHERMASKEDPAIR: {
      const auto* Op = CurOp->C<IR::IROp_VLoadVectorGatherMaskedPair>();
      return Matches(Op->OutValue1) || Matches(Op->OutValue2);
    }
    case IR::OP_POP: {
      const auto* Op = CurOp->C<IR::IROp_Pop>();
      return Matches(Op->InoutAddr) || Matches(Op->OutValue);
    }
    case IR::OP_POPTWO: {
      const auto* Op = CurOp->C<IR::IROp_PopTwo>();
      return Matches(Op->InoutAddr) || Matches(Op->OutValue1) || Matches(Op->OutValue2);
    }
    case IR::OP_PUSHTWO: {
      const auto* Op = CurOp->C<IR::IROp_PushTwo>();
      return Matches(Op->Addr);
    }
    case IR::OP_MEMCPY: {
      const auto* Op = CurOp->C<IR::IROp_MemCpy>();
      return Matches(Op->OutDstAddress) || Matches(Op->OutSrcAddress);
    }
    case IR::OP_REPSCAS: {
      const auto* Op = CurOp->C<IR::IROp_RepScas>();
      return Matches(Op->InoutAddr) || Matches(Op->InoutLength) || Matches(Op->OutLastMem);
    }
    case IR::OP_REPCMPS: {
      const auto* Op = CurOp->C<IR::IROp_RepCmps>();
      return Matches(Op->InoutDstAddr) || Matches(Op->InoutSrcAddr) || Matches(Op->InoutLength) || Matches(Op->OutLastSrc) ||
             Matches(Op->OutLastDst);
    }
    case IR::OP_XGETBV: {
      const auto* Op = CurOp->C<IR::IROp_XGetBV>();
      return Matches(Op->OutEAX) || Matches(Op->OutEDX);
    }
    case IR::OP_DIV: {
      const auto* Op = CurOp->C<IR::IROp_Div>();
      return Matches(Op->OutQuotient) || Matches(Op->OutRemainder);
    }
    case IR::OP_UDIV: {
      const auto* Op = CurOp->C<IR::IROp_UDiv>();
      return Matches(Op->OutQuotient) || Matches(Op->OutRemainder);
    }
    case IR::OP_CASPAIR: {
      const auto* Op = CurOp->C<IR::IROp_CASPair>();
      return Matches(Op->OutLo) || Matches(Op->OutHi);
    }
    case IR::OP_VSTRINGEQUALANY: {
      const auto* Op = CurOp->C<IR::IROp_VStringEqualAny>();
      return Matches(Op->OutMatches) || Matches(Op->OutTemp);
    }
    case IR::OP_VSTRINGRANGES: {
      const auto* Op = CurOp->C<IR::IROp_VStringRanges>();
      return Matches(Op->OutMatches) || Matches(Op->OutTemp);
    }
    case IR::OP_F64SINCOS: {
      const auto* Op = CurOp->C<IR::IROp_F64SINCOS>();
      return Matches(Op->OutSin) || Matches(Op->OutCos);
    }
    case IR::OP_F80SINCOS: {
      const auto* Op = CurOp->C<IR::IROp_F80SINCOS>();
      return Matches(Op->OutSin) || Matches(Op->OutCos);
    }
    case IR::OP_STOREPF:
    case IR::OP_STOREAF:
    case IR::OP_STOREAPFLG:
    case IR::OP_APFLGFROMCOMPARE: return TargetReg.AsRegClass() == IR::RegClass::GPRFixed;
    case IR::OP_SYSCALL:
    case IR::OP_CPUID:
    case IR::OP_THUNK:
    case IR::OP_BREAK:
    case IR::OP_CALLBACKRETURN:
    case IR::OP_EXITFUNCTION: return true;
    default: return false;
    }
  }

  RegLiveness ScanBlockForGPRLiveness(const IR::IRListView* IR, IR::OrderedNodeWrapper CurWrap, IR::PhysicalRegister TargetReg) {
    const auto Matches = [TargetReg](IR::OrderedNodeWrapper Arg) {
      return Arg.IsImmediate() && IR::PhysicalRegister(Arg) == TargetReg;
    };

    for (; !CurWrap.IsInvalid();) {
      IR::Ref CurNode = IR->GetNode(CurWrap);
      CurWrap = CurNode->Header.Next;
      const auto* CurOp = IR->GetOp<IR::IROp_Header>(CurNode);
      const auto OpCode = CurOp->Op;
      if (OpCode == IR::OP_ENDBLOCK) {
        return RegLiveness::ReachedEnd;
      }
      if (OpCode == IR::OP_GUESTOPCODE || OpCode == IR::OP_INLINECONSTANT || OpCode == IR::OP_INLINEENTRYPOINTOFFSET ||
          OpCode == IR::OP_INVALIDATEFLAGS) {
        continue;
      }

      switch (OpCode) {
      case IR::OP_LOADCONTEXTPAIR: {
        const auto* Op = CurOp->C<IR::IROp_LoadContextPair>();
        if (Matches(Op->OutValue1) || Matches(Op->OutValue2)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_FILLREGISTERPAIR: {
        const auto* Op = CurOp->C<IR::IROp_FillRegisterPair>();
        if (Matches(Op->OutValue1) || Matches(Op->OutValue2)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_LOADMEMPAIR: {
        const auto* Op = CurOp->C<IR::IROp_LoadMemPair>();
        if (Matches(Op->Addr)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutValue1) || Matches(Op->OutValue2)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_POP: {
        const auto* Op = CurOp->C<IR::IROp_Pop>();
        if (Matches(Op->InoutAddr)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutValue)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_POPTWO: {
        const auto* Op = CurOp->C<IR::IROp_PopTwo>();
        if (Matches(Op->InoutAddr)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutValue1) || Matches(Op->OutValue2)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_PUSHTWO: {
        const auto* Op = CurOp->C<IR::IROp_PushTwo>();
        if (Matches(Op->Value1) || Matches(Op->Value2) || Matches(Op->Addr)) {
          return RegLiveness::Live;
        }
        continue;
      }
      case IR::OP_MEMCPY: {
        const auto* Op = CurOp->C<IR::IROp_MemCpy>();
        if (Matches(Op->Dest) || Matches(Op->Src) || Matches(Op->Length) || Matches(Op->Direction)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutDstAddress) || Matches(Op->OutSrcAddress)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_REPSCAS: {
        const auto* Op = CurOp->C<IR::IROp_RepScas>();
        if (Matches(Op->Value) || Matches(Op->InoutAddr) || Matches(Op->InoutLength) || Matches(Op->Direction)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutLastMem)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_REPCMPS: {
        const auto* Op = CurOp->C<IR::IROp_RepCmps>();
        if (Matches(Op->InoutDstAddr) || Matches(Op->InoutSrcAddr) || Matches(Op->InoutLength) || Matches(Op->Direction)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutLastSrc) || Matches(Op->OutLastDst)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_XGETBV: {
        const auto* Op = CurOp->C<IR::IROp_XGetBV>();
        if (Matches(Op->Function)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutEAX) || Matches(Op->OutEDX)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_DIV: {
        const auto* Op = CurOp->C<IR::IROp_Div>();
        if (Matches(Op->Lower) || Matches(Op->Upper) || Matches(Op->Divisor)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutQuotient) || Matches(Op->OutRemainder)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_UDIV: {
        const auto* Op = CurOp->C<IR::IROp_UDiv>();
        if (Matches(Op->Lower) || Matches(Op->Upper) || Matches(Op->Divisor)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutQuotient) || Matches(Op->OutRemainder)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      case IR::OP_CASPAIR: {
        const auto* Op = CurOp->C<IR::IROp_CASPair>();
        if (Matches(Op->ExpectedLo) || Matches(Op->ExpectedHi) || Matches(Op->DesiredLo) || Matches(Op->DesiredHi) || Matches(Op->Addr)) {
          return RegLiveness::Live;
        }
        if (Matches(Op->OutLo) || Matches(Op->OutHi)) {
          return RegLiveness::Killed;
        }
        continue;
      }
      default: break;
      }

      const int NumArgs = IR::GetRAArgs(OpCode);
      for (int s = 0; s < NumArgs; ++s) {
        if (Matches(CurOp->Args[s])) {
          return RegLiveness::Live;
        }
      }

      if (IR::GetHasDest(OpCode) && IR::PhysicalRegister(CurNode) == TargetReg) {
        return RegLiveness::Killed;
      }
    }

    return RegLiveness::ReachedEnd;
  }

  // Returns true iff TargetReg is a dynamic GPR (RegClass::GPR, never GPRFixed) with no
  // remaining read after AfterNode (sound for both single-block and multiblock IR).
  bool IsDynamicGPRDeadAfter(const IR::IRListView* IR, bool HasMultipleBlocks, IR::Ref AfterNode, IR::PhysicalRegister TargetReg) {
    if (!IR->PostRA() || TargetReg.IsInvalid() || TargetReg.AsRegClass() != IR::RegClass::GPR) {
      return false;
    }

    const auto LocalState = ScanBlockForGPRLiveness(IR, AfterNode->Header.Next, TargetReg);
    if (LocalState == RegLiveness::Live) {
      return false;
    }
    if (LocalState == RegLiveness::Killed || !HasMultipleBlocks) {
      return true;
    }

    // Reached end of block in multiblock IR: verify no block has an upward-exposed read of TargetReg.
    for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
      const auto* BlockOp = BlockHeader->C<IR::IROp_CodeBlock>();
      if (ScanBlockForGPRLiveness(IR, BlockOp->Begin, TargetReg) == RegLiveness::Live) {
        return false;
      }
    }
    return true;
  }

  bool FindPrecedingConstValue(const IR::IRListView* IR, IR::Ref Node, IR::PhysicalRegister TargetReg, uint64_t* OutValue) {
    if (!IR->PostRA() || TargetReg.IsInvalid() || TargetReg.AsRegClass() != IR::RegClass::GPR) {
      return false;
    }
    auto PrevWrap = Node->Header.Previous;
    for (uint32_t Steps = 0; Steps < 8 && !PrevWrap.IsInvalid(); ++Steps) {
      IR::Ref PrevNode = IR->GetNode(PrevWrap);
      const auto* PrevOp = IR->GetOp<IR::IROp_Header>(PrevNode);
      if (PrevOp->Op == IR::OP_BEGINBLOCK) {
        return false;
      }
      if (PrevOp->Op == IR::OP_CONSTANT && IR::PhysicalRegister(PrevNode) == TargetReg) {
        const auto* Constant = PrevOp->C<IR::IROp_Constant>();
        if (Constant->Pad != IR::ConstPad::NoPad) {
          return false;
        }
        *OutValue = Constant->Constant;
        return true;
      }
      if (OpWritesPhysReg(PrevOp, PrevNode, TargetReg)) {
        return false;
      }
      PrevWrap = PrevNode->Header.Previous;
    }
    return false;
  }

} // namespace

DEF_OP(CASPair) {
  auto Op = IROp->C<IR::IROp_CASPair>();
  LOGMAN_THROW_A_FMT(IROp->ElementSize == IR::OpSize::i32Bit || IROp->ElementSize == IR::OpSize::i64Bit, "Wrong element size");
  // Size is the size of each pair element
  auto Dst0 = GetReg(Op->OutLo);
  auto Dst1 = GetReg(Op->OutHi);
  auto Expected0 = GetReg(Op->ExpectedLo);
  auto Expected1 = GetReg(Op->ExpectedHi);
  auto Desired0 = GetReg(Op->DesiredLo);
  auto Desired1 = GetReg(Op->DesiredHi);
  auto MemSrc = GetReg(Op->Addr);

  const auto EmitSize = IROp->ElementSize == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  if (CTX->HostFeatures.SupportsAtomics) {
    // RA has heuristics to try to pair sources, but we need to handle the cases
    // where they fail. We do so by moving to temporaries. Note we use 64-bit
    // moves here even for 32-bit cmpxchg, for the Firestorm register renamer.
    if (Desired1.Idx() != (Desired0.Idx() + 1) || Desired0.Idx() & 1) {
      mov(ARMEmitter::Size::i64Bit, TMP1, Desired0);
      mov(ARMEmitter::Size::i64Bit, TMP2, Desired1);
      Desired0 = TMP1;
      Desired1 = TMP2;
    }

    const bool DstIsEvenOddPair = (Dst1.Idx() == (Dst0.Idx() + 1)) && ((Dst0.Idx() & 1) == 0);
    const bool DstPreMoveAliasesInputs = (Dst0 != Expected0 && (Dst0 == Desired0 || Dst0 == Desired1 || Dst0 == MemSrc)) ||
                                         (Dst1 != Expected1 && (Dst1 == Desired0 || Dst1 == Desired1 || Dst1 == MemSrc));
    const bool Out0Dead = Op->OutLo.IsImmediate() && IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Op->OutLo));
    const bool Out1Dead = Op->OutHi.IsImmediate() && IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Op->OutHi));
    const bool ExpectedIsEvenOddPair = (Expected1.Idx() == (Expected0.Idx() + 1)) && ((Expected0.Idx() & 1) == 0);
    const bool ExpectedCanOverwrite =
      ExpectedIsEvenOddPair &&
      (Expected0 == Dst0 || Expected0 == Dst1 ||
       (Op->ExpectedLo.IsImmediate() && IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Op->ExpectedLo)))) &&
      (Expected1 == Dst0 || Expected1 == Dst1 ||
       (Op->ExpectedHi.IsImmediate() && IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Op->ExpectedHi))));

    auto CaspalDst0 = Dst0;
    auto CaspalDst1 = Dst1;
    if (DstIsEvenOddPair && !DstPreMoveAliasesInputs) {
      if (ExpectedCanOverwrite && Out0Dead && Out1Dead && (Dst0 != Expected0 || Dst1 != Expected1)) {
        // Both outputs are dead dynamic GPRs: run caspal in place in Expected0:Expected1 (0 pre/post moves).
        CaspalDst0 = Expected0;
        CaspalDst1 = Expected1;
      }
    } else if (ExpectedCanOverwrite) {
      // Dst0:Dst1 is not a usable even-odd pair (e.g. ARM64EC RAX:RDX = x8:x27) or pre-moves would
      // alias Desired/MemSrc; run caspal directly in dead/overwritten Expected0:Expected1 to skip both pre-moves.
      CaspalDst0 = Expected0;
      CaspalDst1 = Expected1;
    } else {
      CaspalDst0 = TMP3;
      CaspalDst1 = TMP4;
    }

    // Skip moves when RA already coalesced OutLo/OutHi in place with ExpectedLo/ExpectedHi
    // (e.g. RAX:RDX -> x4:x5). Keep 64-bit moves for the Firestorm register renamer.
    if (CaspalDst0 == Expected1) {
      if (CaspalDst1 == Expected0) {
        mov(ARMEmitter::Size::i64Bit, TMP3, Expected0);
        mov(ARMEmitter::Size::i64Bit, CaspalDst1, Expected1);
        mov(ARMEmitter::Size::i64Bit, CaspalDst0, TMP3);
      } else {
        mov(ARMEmitter::Size::i64Bit, CaspalDst1, Expected1);
        mov(ARMEmitter::Size::i64Bit, CaspalDst0, Expected0);
      }
    } else {
      if (CaspalDst0 != Expected0) {
        mov(ARMEmitter::Size::i64Bit, CaspalDst0, Expected0);
      }
      if (CaspalDst1 != Expected1) {
        mov(ARMEmitter::Size::i64Bit, CaspalDst1, Expected1);
      }
    }
    caspal(EmitSize, CaspalDst0, CaspalDst1, Desired0, Desired1, MemSrc);

    const bool NeedCopy0 = CaspalDst0 != Dst0 && !Out0Dead;
    const bool NeedCopy1 = CaspalDst1 != Dst1 && !Out1Dead;
    if (NeedCopy0 && NeedCopy1) {
      if (Dst0 == CaspalDst1) {
        if (Dst1 == CaspalDst0) {
          mov(ARMEmitter::Size::i64Bit, TMP3, CaspalDst0);
          mov(ARMEmitter::Size::i64Bit, Dst1, CaspalDst1);
          mov(ARMEmitter::Size::i64Bit, Dst0, TMP3);
        } else {
          mov(ARMEmitter::Size::i64Bit, Dst1, CaspalDst1);
          mov(ARMEmitter::Size::i64Bit, Dst0, CaspalDst0);
        }
      } else {
        mov(ARMEmitter::Size::i64Bit, Dst0, CaspalDst0);
        mov(ARMEmitter::Size::i64Bit, Dst1, CaspalDst1);
      }
    } else if (NeedCopy0) {
      mov(ARMEmitter::Size::i64Bit, Dst0, CaspalDst0);
    } else if (NeedCopy1) {
      mov(ARMEmitter::Size::i64Bit, Dst1, CaspalDst1);
    }
  } else {
    // Save NZCV so we don't have to mark this op as clobbering NZCV (the
    // SupportsAtomics does not clobber atomics and this !SupportsAtomics path
    // is so slow it's not worth the complexity of splitting the IR op.). We
    // clobber NZCV inside the hot loop and we can't replace cmp/ccmp/b.ne with
    // something NZCV-preserving without requiring an extra instruction.
    mrs(TMP1, ARMEmitter::SystemRegister::NZCV);

    ARMEmitter::BackwardLabel LoopTop;
    ARMEmitter::ForwardLabel LoopNotExpected;
    ARMEmitter::ForwardLabel LoopExpected;
    (void)Bind(&LoopTop);

    // This instruction sequence must be synced with HandleCASPAL_Armv8.
    ldaxp(EmitSize, TMP2, TMP3, MemSrc);
    cmp(EmitSize, TMP2, Expected0);
    ccmp(EmitSize, TMP3, Expected1, ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_EQ);
    (void)b(ARMEmitter::Condition::CC_NE, &LoopNotExpected);
    stlxp(EmitSize, TMP2, Desired0, Desired1, MemSrc);
    (void)cbnz(EmitSize, TMP2, &LoopTop);
    mov(EmitSize, Dst0, Expected0);
    mov(EmitSize, Dst1, Expected1);

    (void)b(&LoopExpected);

    (void)Bind(&LoopNotExpected);
    mov(EmitSize, Dst0, TMP2.R());
    mov(EmitSize, Dst1, TMP3.R());
    // exclusive monitor needs to be cleared here
    // Might have hit the case where ldaxr was hit but stlxr wasn't
    clrex();
    (void)Bind(&LoopExpected);

    // Restore
    msr(ARMEmitter::SystemRegister::NZCV, TMP1);
  }
}

DEF_OP(CAS) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_CAS>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);
  // DataSrc = *Src1
  // if (DataSrc == Src3) { *Src1 == Src2; } Src2 = DataSrc
  // This will write to memory! Careful!

  auto Expected = GetReg(Op->Expected);
  auto Desired = GetZeroableReg(Op->Desired);
  auto MemSrc = GetReg(Op->Addr);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    // Use 64-bit moves for 0-cycle register renaming; casal ignores upper bits of Expected
    // for 8/16/32-bit widths and zero-extends the loaded result into the full 64-bit register.
    // When Dst == Expected, no pre-move is emitted so MemSrc and Desired cannot be clobbered
    // before casal reads them (ARMv8.1 LSE casal permits Rs == Rn and Rs == Rt).
    if (Dst == Expected) {
      casal(SubEmitSize, Dst, Desired, MemSrc);
    } else {
      const bool DstDead = IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node));
      const bool ExpectedDead =
        Op->Expected.IsImmediate() && IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Op->Expected));
      if (ExpectedDead && (DstDead || Dst == MemSrc || Dst == Desired)) {
        // Execute casal directly in dead Expected (0 pre-moves); copy out only if Dst is live.
        casal(SubEmitSize, Expected, Desired, MemSrc);
        if (!DstDead) {
          mov(ARMEmitter::Size::i64Bit, Dst, Expected);
        }
      } else if (Dst != MemSrc && Dst != Desired) {
        mov(ARMEmitter::Size::i64Bit, Dst, Expected);
        casal(SubEmitSize, Dst, Desired, MemSrc);
      } else {
        mov(ARMEmitter::Size::i64Bit, TMP2, Expected);
        casal(SubEmitSize, TMP2, Desired, MemSrc);
        if (!DstDead) {
          mov(ARMEmitter::Size::i64Bit, Dst, TMP2.R());
        }
      }
    }
  } else {
    const bool DstDead = IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node));
    auto LoadDst = (Dst != MemSrc && Dst != Expected && Dst != Desired) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    ARMEmitter::ForwardLabel LoopNotExpected;
    ARMEmitter::ForwardLabel LoopExpected;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    if (IROp->Size == IR::OpSize::i8Bit) {
      cmp(EmitSize, LoadDst, Expected, ARMEmitter::ExtendedType::UXTB, 0);
    } else if (IROp->Size == IR::OpSize::i16Bit) {
      cmp(EmitSize, LoadDst, Expected, ARMEmitter::ExtendedType::UXTH, 0);
    } else {
      cmp(EmitSize, LoadDst, Expected);
    }
    (void)b(ARMEmitter::Condition::CC_NE, &LoopNotExpected);
    stlxr(SubEmitSize, TMP3, Desired, MemSrc);
    (void)cbnz(EmitSize, TMP3, &LoopTop);
    // LoadDst holds the zero-extended value loaded by ldaxr (equal to Expected in the low bits).
    if (LoadDst != Dst && !DstDead) {
      mov(EmitSize, Dst, LoadDst);
    }
    (void)b(&LoopExpected);

    (void)Bind(&LoopNotExpected);
    if (LoadDst != Dst && !DstDead) {
      mov(EmitSize, Dst, LoadDst);
    }
    // exclusive monitor needs to be cleared here
    // Might have hit the case where ldaxr was hit but stlxr wasn't
    clrex();
    (void)Bind(&LoopExpected);
  }
}

DEF_OP(AtomicSwap) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AtomicSwap>();
  const auto OpSize = IROp->Size;
  LOGMAN_THROW_A_FMT(
    OpSize == IR::OpSize::i64Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i8Bit, "Unexpecte"
                                                                                                                                 "d CAS "
                                                                                                                                 "size");

  auto MemSrc = GetReg(Op->Addr);
  auto Src = GetZeroableReg(Op->Value);

  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = OpSize == IR::OpSize::i64Bit ? ARMEmitter::SubRegSize::i64Bit :
                           OpSize == IR::OpSize::i32Bit ? ARMEmitter::SubRegSize::i32Bit :
                           OpSize == IR::OpSize::i16Bit ? ARMEmitter::SubRegSize::i16Bit :
                                                          ARMEmitter::SubRegSize::i8Bit;

  auto Dst = GetReg(Node);
  if (CTX->HostFeatures.SupportsAtomics) {
    ldswpal(SubEmitSize, Src, Dst, MemSrc);
  } else {
    // Load directly into Dst when it does not alias MemSrc or Src; ldaxr{b,h,w,x} already zero-extends.
    auto LoadDst = (Dst != MemSrc && Dst != Src) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    stlxr(SubEmitSize, TMP4, Src, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(AtomicFetchAdd) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AtomicFetchAdd>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);

  auto MemSrc = GetReg(Op->Addr);
  auto Src = GetZeroableReg(Op->Value);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    ldaddal(SubEmitSize, Src, Dst, MemSrc);
  } else {
    auto LoadDst = (Dst != MemSrc && Dst != Src) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    add(EmitSize, TMP3, LoadDst, Src);
    stlxr(SubEmitSize, TMP4, TMP3, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(AtomicFetchSub) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AtomicFetchSub>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);

  auto MemSrc = GetReg(Op->Addr);
  auto Src = GetZeroableReg(Op->Value);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    const uint64_t WidthMask = IROp->Size == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(IROp->Size)) - 1ULL);
    uint64_t ConstVal {};
    const bool Known = Op->Value.IsImmediate() && FindPrecedingConstValue(IR, Node, IR::PhysicalRegister(Op->Value), &ConstVal);
    // Zero and the sign bit are their own negation modulo the access width.
    // Only change the addend: LDADDAL must retain a real result register for acquire.
    if (Src == ARMEmitter::Reg::zr || (Known && (ConstVal & WidthMask) == 0)) {
      ldaddal(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc);
    } else if (Known && (ConstVal & WidthMask) == (WidthMask >> 1) + 1) {
      ldaddal(SubEmitSize, Src, Dst, MemSrc);
    } else {
      neg(EmitSize, TMP2, Src);
      ldaddal(SubEmitSize, TMP2, Dst, MemSrc);
    }
  } else {
    auto LoadDst = (Dst != MemSrc && Dst != Src) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    sub(EmitSize, TMP3, LoadDst, Src);
    stlxr(SubEmitSize, TMP4, TMP3, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(AtomicFetchAnd) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AtomicFetchAnd>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);

  auto MemSrc = GetReg(Op->Addr);
  auto Src = GetZeroableReg(Op->Value);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    const uint64_t WidthMask = IROp->Size == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(IROp->Size)) - 1ULL);
    uint64_t ConstVal {};
    const bool IsAllOnes = Op->Value.IsImmediate() && FindPrecedingConstValue(IR, Node, IR::PhysicalRegister(Op->Value), &ConstVal) &&
                           (ConstVal & WidthMask) == WidthMask;
    if (IsAllOnes) {
      // Atomic fetch-and(~0) == atomic fetch-clr(0) with full Acquire-Release ordering, dropping mvn.
      ldclral(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc);
    } else {
      mvn(EmitSize, TMP2, Src);
      ldclral(SubEmitSize, TMP2, Dst, MemSrc);
    }
  } else {
    auto LoadDst = (Dst != MemSrc && Dst != Src) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    and_(EmitSize, TMP3, LoadDst, Src);
    stlxr(SubEmitSize, TMP4, TMP3, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(AtomicFetchCLR) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AtomicFetchCLR>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);

  auto MemSrc = GetReg(Op->Addr);
  auto Src = GetZeroableReg(Op->Value);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    ldclral(SubEmitSize, Src, Dst, MemSrc);
  } else {
    auto LoadDst = (Dst != MemSrc && Dst != Src) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    bic(EmitSize, TMP3, LoadDst, Src);
    stlxr(SubEmitSize, TMP4, TMP3, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(AtomicFetchOr) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AtomicFetchOr>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);

  auto MemSrc = GetReg(Op->Addr);
  auto Src = GetZeroableReg(Op->Value);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    ldsetal(SubEmitSize, Src, Dst, MemSrc);
  } else {
    auto LoadDst = (Dst != MemSrc && Dst != Src) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    orr(EmitSize, TMP3, LoadDst, Src);
    stlxr(SubEmitSize, TMP4, TMP3, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(AtomicFetchXor) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AtomicFetchXor>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);

  auto MemSrc = GetReg(Op->Addr);
  auto Src = GetZeroableReg(Op->Value);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    ldeoral(SubEmitSize, Src, Dst, MemSrc);
  } else {
    auto LoadDst = (Dst != MemSrc && Dst != Src) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    eor(EmitSize, TMP3, LoadDst, Src);
    stlxr(SubEmitSize, TMP4, TMP3, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(AtomicFetchNeg) {
  auto Op = IROp->C<IR::IROp_AtomicFetchNeg>();
  const auto EmitSize = ConvertSize(IROp);
  const auto SubEmitSize = ConvertSubRegSize8(IROp->Size);

  auto MemSrc = GetReg(Op->Addr);
  auto Dst = GetReg(Node);

  if (CTX->HostFeatures.SupportsAtomics) {
    // Use a CAS loop to avoid needing to emulate unaligned LLSC atomics.
    // Accumulate directly into Dst when it does not alias MemSrc to save a trailing move.
    // Because TMP3 == -old_Cur and both old_Cur and the zero-extended casal result live in
    // [0, 2^k - 1] (mod 2^32 for 8/16/32-bit, mod 2^64 for 64-bit), (Cur + TMP3) == 0 iff
    // the CAS succeeded — saving a register copy per iteration without touching NZCV.
    auto Cur = (Dst != MemSrc) ? Dst : TMP2.R();
    ldr(SubEmitSize, Cur, MemSrc);
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    neg(EmitSize, TMP3, Cur);
    casal(SubEmitSize, Cur, TMP3, MemSrc);
    add(EmitSize, TMP3, Cur, TMP3);
    (void)cbnz(EmitSize, TMP3, &LoopTop);
    if (Cur != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, Cur);
    }
  } else {
    auto LoadDst = (Dst != MemSrc) ? Dst : TMP2.R();
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(SubEmitSize, LoadDst, MemSrc);
    neg(EmitSize, TMP3, LoadDst);
    stlxr(SubEmitSize, TMP4, TMP3, MemSrc);
    (void)cbnz(EmitSize, TMP4, &LoopTop);
    if (LoadDst != Dst && !IsDynamicGPRDeadAfter(IR, HasMultipleBlocks, Node, IR::PhysicalRegister(Node))) {
      mov(EmitSize, Dst, LoadDst);
    }
  }
}

DEF_OP(TelemetrySetValue) {
#ifndef FEX_DISABLE_TELEMETRY
  auto Op = IROp->C<IR::IROp_TelemetrySetValue>();
  auto Src = GetReg(Op->Value);

  ldr(TMP2, STATE_PTR_IDX(CpuStateFrame, Pointers.TelemetryValueAddresses, Op->TelemetryValueIndex));

  // Cortex fuses cmp+cset.
  cmp(ARMEmitter::Size::i32Bit, Src, 0);
  cset(ARMEmitter::Size::i32Bit, TMP1, ARMEmitter::Condition::CC_NE);

  if (CTX->HostFeatures.SupportsAtomics) {
    stsetl(ARMEmitter::SubRegSize::i64Bit, TMP1, TMP2);
  } else {
    ARMEmitter::BackwardLabel LoopTop;
    (void)Bind(&LoopTop);
    ldaxr(ARMEmitter::SubRegSize::i64Bit, TMP3, TMP2);
    orr(ARMEmitter::Size::i32Bit, TMP3, TMP3, Src);
    stlxr(ARMEmitter::SubRegSize::i64Bit, TMP4, TMP3, TMP2);
    (void)cbnz(ARMEmitter::Size::i32Bit, TMP4, &LoopTop);
  }
#endif
}

} // namespace FEXCore::CPU
