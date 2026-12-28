// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#ifndef _WIN32
#include <syscall.h>
#endif

#include "Interface/Context/Context.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Core/JIT/LazyAFPAnalysis.h"
#include "Interface/Core/JIT/WFETClamp.h"

#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/EnumUtils.h>

#include <optional>
#include <span>

namespace FEXCore::CPU {

namespace {

  bool IsSafeBetweenRoundingChain(IR::IROps Op) {
    // Strictly non-faulting, non-FP, non-rounding, non-branching ops that neither read
    // FPCR.RMode nor alter LazyAFP state or control flow.
    switch (Op) {
    case IR::OP_GUESTOPCODE:
    case IR::OP_INLINECONSTANT:
    case IR::OP_INLINEENTRYPOINTOFFSET:
    case IR::OP_INVALIDATEFLAGS:
    case IR::OP_LOADCONTEXT:
    case IR::OP_STORECONTEXT:
    case IR::OP_LOADCONTEXTPAIR:
    case IR::OP_STORECONTEXTPAIR:
    case IR::OP_CONTEXTCLEAR:
    case IR::OP_LOADREGISTER:
    case IR::OP_STOREREGISTER:
    case IR::OP_LOADNAMEDVECTORCONSTANT:
    case IR::OP_COPY:
    case IR::OP_CONSTANT:
    case IR::OP_ADD:
    case IR::OP_SUB:
    case IR::OP_AND:
    case IR::OP_ANDN:
    case IR::OP_OR:
    case IR::OP_XOR:
    case IR::OP_ADDSHIFT:
    case IR::OP_SUBSHIFT:
    case IR::OP_ANDSHIFT:
    case IR::OP_XORSHIFT:
    case IR::OP_XORNSHIFT:
    case IR::OP_ORLSHL:
    case IR::OP_ORLSHR:
    case IR::OP_ORNROR:
    case IR::OP_LSHL:
    case IR::OP_LSHR:
    case IR::OP_ASHR:
    case IR::OP_ROR:
    case IR::OP_EXTR:
    case IR::OP_BFE:
    case IR::OP_SBFE:
    case IR::OP_BFI:
    case IR::OP_BFXIL:
    case IR::OP_NOT:
    case IR::OP_REV:
    case IR::OP_RBIT:
    case IR::OP_MUL:
    case IR::OP_UMUL:
    case IR::OP_UMULL:
    case IR::OP_SMULL:
    case IR::OP_MULADD:
    case IR::OP_MULSUB:
    case IR::OP_VMOV:
    case IR::OP_VAND:
    case IR::OP_VANDN:
    case IR::OP_VOR:
    case IR::OP_VXOR:
    case IR::OP_VNOT:
    case IR::OP_VBSL:
    case IR::OP_VCASTFROMGPR:
    case IR::OP_VDUPFROMGPR:
    case IR::OP_VLOADTWOGPRS:
    case IR::OP_VECTORIMM:
    case IR::OP_VZIP:
    case IR::OP_VZIP2:
    case IR::OP_VUNZIP:
    case IR::OP_VUNZIP2:
    case IR::OP_VTRN:
    case IR::OP_VTRN2:
    case IR::OP_VREV32:
    case IR::OP_VREV64:
    case IR::OP_VUSHR:
    case IR::OP_VSSHR:
    case IR::OP_VSHLI:
    case IR::OP_VUSHRI:
    case IR::OP_VSSHRI:
    case IR::OP_VEXTR:
    case IR::OP_VINSELEMENT:
    case IR::OP_VINSGPR:
    case IR::OP_VEXTRACTTOGPR:
    case IR::OP_VDUPELEMENT: return true;
    default: return false;
    }
  }

  // Complete table of all post-RA physical-register writes (kept identical to AtomicOps.cpp).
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

  bool HasMatchingPopWithinWindow(const IR::IRListView* IR, IR::Ref PushNode, IR::PhysicalRegister DestReg) {
    auto NextWrap = PushNode->Header.Next;
    for (uint32_t Steps = 0; Steps < 8 && !NextWrap.IsInvalid(); ++Steps) {
      auto NextNode = IR->GetNode(NextWrap);
      const auto* NextOp = IR->GetOp<IR::IROp_Header>(NextNode);
      if (NextOp->Op == IR::OP_POPROUNDINGMODE) {
        const auto FPCRArg = NextOp->C<IR::IROp_PopRoundingMode>()->FPCR;
        return FPCRArg.IsImmediate() && IR::PhysicalRegister(FPCRArg) == DestReg;
      }
      // The cold restore stub relies on AFP staying active from the save to
      // the restore, including every pair in a fused chain.
      if (NextOp->Op == IR::OP_ENDBLOCK || NextOp->Op == IR::OP_SPILLREGISTER || NextOp->Op == IR::OP_PUSHROUNDINGMODE ||
          NextOp->Op == IR::OP_SETROUNDINGMODE || LazyAFPOps[NextOp->Op].Effect == LazyAFPAnalysis::Effect::Disables ||
          OpWritesPhysReg(NextOp, NextNode, DestReg)) {
        return false;
      }
      NextWrap = NextNode->Header.Next;
    }
    return false;
  }

  std::optional<uint8_t> FindPairedPushBefore(const IR::IRListView* IR, IR::Ref PopNode, IR::PhysicalRegister SavedReg) {
    if (!IR->PostRA() || SavedReg.IsInvalid()) {
      return std::nullopt;
    }
    auto PrevWrap = PopNode->Header.Previous;
    for (uint32_t Steps = 0; Steps < 32 && !PrevWrap.IsInvalid(); ++Steps) {
      auto PrevNode = IR->GetNode(PrevWrap);
      const auto* PrevOp = IR->GetOp<IR::IROp_Header>(PrevNode);
      if (PrevOp->Op == IR::OP_PUSHROUNDINGMODE) {
        if (IR::PhysicalRegister(PrevNode) == SavedReg) {
          return PrevOp->C<IR::IROp_PushRoundingMode>()->RoundMode;
        }
        return std::nullopt;
      }
      if (PrevOp->Op == IR::OP_BEGINBLOCK || PrevOp->Op == IR::OP_POPROUNDINGMODE || PrevOp->Op == IR::OP_SETROUNDINGMODE ||
          LazyAFPOps[PrevOp->Op].Effect == LazyAFPAnalysis::Effect::Disables || OpWritesPhysReg(PrevOp, PrevNode, SavedReg)) {
        return std::nullopt;
      }
      PrevWrap = PrevNode->Header.Previous;
    }
    return std::nullopt;
  }

  IR::Ref FindChainedPushAfter(const IR::IRListView* IR, IR::Ref PopNode, uint8_t Mode, IR::PhysicalRegister SavedReg, bool RequireSkipStubWindow) {
    if (!IR->PostRA() || SavedReg.IsInvalid()) {
      return nullptr;
    }
    auto NextWrap = PopNode->Header.Next;
    for (uint32_t Steps = 0; Steps < 24 && !NextWrap.IsInvalid(); ++Steps) {
      auto NextNode = IR->GetNode(NextWrap);
      const auto* NextOp = IR->GetOp<IR::IROp_Header>(NextNode);
      if (NextOp->Op == IR::OP_PUSHROUNDINGMODE) {
        if (NextOp->C<IR::IROp_PushRoundingMode>()->RoundMode != Mode) {
          return nullptr;
        }
        if (RequireSkipStubWindow && !HasMatchingPopWithinWindow(IR, NextNode, IR::PhysicalRegister(NextNode))) {
          return nullptr;
        }
        return NextNode;
      }
      if (!IsSafeBetweenRoundingChain(NextOp->Op) || OpWritesPhysReg(NextOp, NextNode, SavedReg)) {
        return nullptr;
      }
      NextWrap = NextNode->Header.Next;
    }
    return nullptr;
  }

  IR::PhysicalRegister FindFusedPopBefore(const IR::IRListView* IR, IR::Ref PushNode, uint8_t Mode, bool RequireSkipStubWindow) {
    if (!IR->PostRA()) {
      return IR::PhysicalRegister::Invalid();
    }
    auto PrevWrap = PushNode->Header.Previous;
    for (uint32_t Steps = 0; Steps < 24 && !PrevWrap.IsInvalid(); ++Steps) {
      auto PrevNode = IR->GetNode(PrevWrap);
      const auto* PrevOp = IR->GetOp<IR::IROp_Header>(PrevNode);
      if (PrevOp->Op == IR::OP_POPROUNDINGMODE) {
        const auto FPCRArg = PrevOp->C<IR::IROp_PopRoundingMode>()->FPCR;
        if (!FPCRArg.IsImmediate()) {
          return IR::PhysicalRegister::Invalid();
        }
        const IR::PhysicalRegister SavedReg(FPCRArg);
        const auto PrevMode = FindPairedPushBefore(IR, PrevNode, SavedReg);
        if (PrevMode.has_value() && *PrevMode == Mode && FindChainedPushAfter(IR, PrevNode, Mode, SavedReg, RequireSkipStubWindow) == PushNode) {
          return SavedReg;
        }
        return IR::PhysicalRegister::Invalid();
      }
      if (!IsSafeBetweenRoundingChain(PrevOp->Op)) {
        return IR::PhysicalRegister::Invalid();
      }
      PrevWrap = PrevNode->Header.Previous;
    }
    return IR::PhysicalRegister::Invalid();
  }

  // Returns true if any caller-saved dynamic GPR or any dynamic FPR (including pinned FPRs)
  // may be live across Node's runtime call. Sound for both single-block and multiblock IR.
  bool HasLiveCallerSavedDynamicRegsAcrossOp(const IR::IRListView* IR, bool HasMultipleBlocks, std::span<const ARMEmitter::Register> GeneralRegisters,
                                             std::span<const ARMEmitter::Register> GeneralRegistersNotPreserved, IR::Ref Node) {
    if (!IR->PostRA()) {
      return true;
    }

    uint32_t NonPreservedGPRMask = 0;
    for (size_t i = 0; i < GeneralRegisters.size(); ++i) {
      for (const auto& NotPreserved : GeneralRegistersNotPreserved) {
        if (GeneralRegisters[i] == NotPreserved) {
          NonPreservedGPRMask |= (1U << i);
          break;
        }
      }
    }

    // Pinned FPRs occupy the tail of GeneralFPRegisters and remain live across blocks/ops.
    for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
      const auto* BlockOp = BlockHeader->C<IR::IROp_CodeBlock>();
      if (BlockOp->NumPinnedFPRs != 0 || BlockOp->PinnedFPRSlots != 0) {
        return true;
      }
    }

    auto ScanRange = [&](IR::OrderedNodeWrapper CurWrap, uint32_t DefinedDynGPR, uint32_t DefinedDynFPR) -> bool {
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

        auto CheckArgUse = [&](IR::OrderedNodeWrapper Arg) -> bool {
          if (!Arg.IsImmediate()) {
            return false;
          }
          const IR::PhysicalRegister Reg(Arg);
          const auto Class = Reg.AsRegClass();
          if (Class == IR::RegClass::GPR) {
            const uint32_t Bit = 1U << Reg.Reg;
            return (NonPreservedGPRMask & Bit) != 0 && (DefinedDynGPR & Bit) == 0;
          }
          if (Class == IR::RegClass::FPR) {
            const uint32_t Bit = 1U << Reg.Reg;
            return (DefinedDynFPR & Bit) == 0;
          }
          return false;
        };

        auto MarkArgDef = [&](IR::OrderedNodeWrapper Arg) {
          if (!Arg.IsImmediate()) {
            return;
          }
          const IR::PhysicalRegister Reg(Arg);
          const auto Class = Reg.AsRegClass();
          if (Class == IR::RegClass::GPR) {
            DefinedDynGPR |= (1U << Reg.Reg);
          } else if (Class == IR::RegClass::FPR) {
            DefinedDynFPR |= (1U << Reg.Reg);
          }
        };

        switch (OpCode) {
        case IR::OP_LOADCONTEXTPAIR: {
          const auto* Op = CurOp->C<IR::IROp_LoadContextPair>();
          MarkArgDef(Op->OutValue1);
          MarkArgDef(Op->OutValue2);
          continue;
        }
        case IR::OP_FILLREGISTERPAIR: {
          const auto* Op = CurOp->C<IR::IROp_FillRegisterPair>();
          MarkArgDef(Op->OutValue1);
          MarkArgDef(Op->OutValue2);
          continue;
        }
        case IR::OP_LOADMEMPAIR: {
          const auto* Op = CurOp->C<IR::IROp_LoadMemPair>();
          if (CheckArgUse(Op->Addr)) {
            return true;
          }
          MarkArgDef(Op->OutValue1);
          MarkArgDef(Op->OutValue2);
          continue;
        }
        case IR::OP_POP: {
          const auto* Op = CurOp->C<IR::IROp_Pop>();
          if (CheckArgUse(Op->InoutAddr)) {
            return true;
          }
          MarkArgDef(Op->OutValue);
          continue;
        }
        case IR::OP_POPTWO: {
          const auto* Op = CurOp->C<IR::IROp_PopTwo>();
          if (CheckArgUse(Op->InoutAddr)) {
            return true;
          }
          MarkArgDef(Op->OutValue1);
          MarkArgDef(Op->OutValue2);
          continue;
        }
        case IR::OP_PUSHTWO: {
          const auto* Op = CurOp->C<IR::IROp_PushTwo>();
          if (CheckArgUse(Op->Value1) || CheckArgUse(Op->Value2) || CheckArgUse(Op->Addr)) {
            return true;
          }
          continue;
        }
        case IR::OP_MEMCPY: {
          const auto* Op = CurOp->C<IR::IROp_MemCpy>();
          if (CheckArgUse(Op->Dest) || CheckArgUse(Op->Src) || CheckArgUse(Op->Length) || CheckArgUse(Op->Direction)) {
            return true;
          }
          MarkArgDef(Op->OutDstAddress);
          MarkArgDef(Op->OutSrcAddress);
          continue;
        }
        case IR::OP_REPSCAS: {
          const auto* Op = CurOp->C<IR::IROp_RepScas>();
          if (CheckArgUse(Op->Value) || CheckArgUse(Op->InoutAddr) || CheckArgUse(Op->InoutLength) || CheckArgUse(Op->Direction)) {
            return true;
          }
          MarkArgDef(Op->OutLastMem);
          continue;
        }
        case IR::OP_REPCMPS: {
          const auto* Op = CurOp->C<IR::IROp_RepCmps>();
          if (CheckArgUse(Op->InoutDstAddr) || CheckArgUse(Op->InoutSrcAddr) || CheckArgUse(Op->InoutLength) || CheckArgUse(Op->Direction)) {
            return true;
          }
          MarkArgDef(Op->OutLastSrc);
          MarkArgDef(Op->OutLastDst);
          continue;
        }
        case IR::OP_VLOADVECTORMASKEDPAIR: {
          const auto* Op = CurOp->C<IR::IROp_VLoadVectorMaskedPair>();
          if (CheckArgUse(Op->Mask1) || CheckArgUse(Op->Mask2) || CheckArgUse(Op->Addr)) {
            return true;
          }
          MarkArgDef(Op->OutValue1);
          MarkArgDef(Op->OutValue2);
          continue;
        }
        case IR::OP_VLOADVECTORGATHERMASKEDPAIR: {
          const auto* Op = CurOp->C<IR::IROp_VLoadVectorGatherMaskedPair>();
          if (CheckArgUse(Op->Incoming1) || CheckArgUse(Op->Incoming2) || CheckArgUse(Op->Mask1) || CheckArgUse(Op->Mask2) ||
              CheckArgUse(Op->AddrBase) || CheckArgUse(Op->VectorIndexLow) || CheckArgUse(Op->VectorIndexHigh)) {
            return true;
          }
          MarkArgDef(Op->OutValue1);
          MarkArgDef(Op->OutValue2);
          continue;
        }
        case IR::OP_VSTRINGEQUALANY: {
          const auto* Op = CurOp->C<IR::IROp_VStringEqualAny>();
          if (CheckArgUse(Op->Src1) || CheckArgUse(Op->Src2) || CheckArgUse(Op->Inv1)) {
            return true;
          }
          MarkArgDef(Op->OutMatches);
          MarkArgDef(Op->OutTemp);
          continue;
        }
        case IR::OP_VSTRINGRANGES: {
          const auto* Op = CurOp->C<IR::IROp_VStringRanges>();
          if (CheckArgUse(Op->Src1) || CheckArgUse(Op->Src2) || CheckArgUse(Op->Inv1)) {
            return true;
          }
          MarkArgDef(Op->OutMatches);
          MarkArgDef(Op->OutTemp);
          continue;
        }
        case IR::OP_F64SINCOS: {
          const auto* Op = CurOp->C<IR::IROp_F64SINCOS>();
          if (CheckArgUse(Op->Src)) {
            return true;
          }
          MarkArgDef(Op->OutSin);
          MarkArgDef(Op->OutCos);
          continue;
        }
        case IR::OP_F80SINCOS: {
          const auto* Op = CurOp->C<IR::IROp_F80SINCOS>();
          if (CheckArgUse(Op->X80Src)) {
            return true;
          }
          MarkArgDef(Op->OutSin);
          MarkArgDef(Op->OutCos);
          continue;
        }
        case IR::OP_XGETBV: {
          const auto* Op = CurOp->C<IR::IROp_XGetBV>();
          if (CheckArgUse(Op->Function)) {
            return true;
          }
          MarkArgDef(Op->OutEAX);
          MarkArgDef(Op->OutEDX);
          continue;
        }
        case IR::OP_DIV: {
          const auto* Op = CurOp->C<IR::IROp_Div>();
          if (CheckArgUse(Op->Lower) || CheckArgUse(Op->Upper) || CheckArgUse(Op->Divisor)) {
            return true;
          }
          MarkArgDef(Op->OutQuotient);
          MarkArgDef(Op->OutRemainder);
          continue;
        }
        case IR::OP_UDIV: {
          const auto* Op = CurOp->C<IR::IROp_UDiv>();
          if (CheckArgUse(Op->Lower) || CheckArgUse(Op->Upper) || CheckArgUse(Op->Divisor)) {
            return true;
          }
          MarkArgDef(Op->OutQuotient);
          MarkArgDef(Op->OutRemainder);
          continue;
        }
        case IR::OP_CASPAIR: {
          const auto* Op = CurOp->C<IR::IROp_CASPair>();
          if (CheckArgUse(Op->ExpectedLo) || CheckArgUse(Op->ExpectedHi) || CheckArgUse(Op->DesiredLo) || CheckArgUse(Op->DesiredHi) ||
              CheckArgUse(Op->Addr)) {
            return true;
          }
          MarkArgDef(Op->OutLo);
          MarkArgDef(Op->OutHi);
          continue;
        }
        default: break;
        }

        const int NumArgs = IR::GetRAArgs(OpCode);
        for (int s = 0; s < NumArgs; ++s) {
          if (CheckArgUse(CurOp->Args[s])) {
            return true;
          }
        }

        if (IR::GetHasDest(OpCode)) {
          const IR::PhysicalRegister Dst(CurNode);
          const auto Class = Dst.AsRegClass();
          if (Class == IR::RegClass::GPR) {
            DefinedDynGPR |= (1U << Dst.Reg);
          } else if (Class == IR::RegClass::FPR) {
            DefinedDynFPR |= (1U << Dst.Reg);
          }
        }
      }
      return false;
    };

    // Node writes its own destination register after the runtime call returns, so its own
    // destination does not need to be preserved across the call in the current block.
    uint32_t InitialDynGPR = 0;
    const auto* CurOp = IR->GetOp<IR::IROp_Header>(Node);
    if (IR::GetHasDest(CurOp->Op)) {
      const IR::PhysicalRegister Dst(Node);
      if (Dst.AsRegClass() == IR::RegClass::GPR) {
        InitialDynGPR |= (1U << Dst.Reg);
      }
    }

    if (ScanRange(Node->Header.Next, InitialDynGPR, 0)) {
      return true;
    }

    if (HasMultipleBlocks) {
      for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
        const auto* BlockOp = BlockHeader->C<IR::IROp_CodeBlock>();
        if (ScanRange(BlockOp->Begin, 0, 0)) {
          return true;
        }
      }
    }

    return false;
  }

} // namespace

DEF_OP(WFET) {
  auto Op = IROp->C<IR::IROp_WFET>();
  const auto Dst = GetReg(Node);
  const auto Lower = GetReg(Op->Lower);
  const auto Upper = GetReg(Op->Upper);

  // Combine EDX:EAX into the 64-bit unsigned target TSC (upper 32 bits ignored)
  // and scale back to ARM64 CNTVCT_EL0 counter ticks in one step when TSCScale != 0.
  const uint64_t TSCScale = CTX->Config.TSCScale;
  if (TSCScale == 0) {
    mov(ARMEmitter::Size::i64Bit, TMP1, Lower);
    bfi(ARMEmitter::Size::i64Bit, TMP1, Upper, 32, 32);
  } else if (TSCScale < 32) {
    ubfx(ARMEmitter::Size::i64Bit, TMP1, Lower, static_cast<uint32_t>(TSCScale), static_cast<uint32_t>(32 - TSCScale));
    bfi(ARMEmitter::Size::i64Bit, TMP1, Upper, static_cast<uint32_t>(32 - TSCScale), 32);
  } else if (TSCScale < 64) {
    ubfx(ARMEmitter::Size::i64Bit, TMP1, Upper, static_cast<uint32_t>(TSCScale - 32), static_cast<uint32_t>(64 - TSCScale));
  } else {
    movz(ARMEmitter::Size::i64Bit, TMP1, 0);
  }

  auto ReadCounter = [this](ARMEmitter::Register Reg) {
    if (CTX->HostFeatures.SupportsECV) {
      mrs(Reg, ARMEmitter::SystemRegister::CNTVCTSS_EL0);
    } else {
      isb();
      mrs(Reg, ARMEmitter::SystemRegister::CNTVCT_EL0);
    }
  };

  // Clamp wait duration to an IA32_UMWAIT_CONTROL-compatible OS max-time window so
  // large or UINT64_MAX deadlines never hang WFET indefinitely.
  const uint64_t MaxCntDelta = GetWFETMaxCounterDelta(TSCScale);
  const bool MaxCntIsImm12 = MaxCntDelta <= 0xFFFULL;

  ARMEmitter::ForwardLabel Done;
  ARMEmitter::ForwardLabel Unclamped;

  // Default result: CF = 0 (not terminated by OS max-time limit).
  movz(ARMEmitter::Size::i32Bit, Dst, 0);

  // Read current virtual counter into TMP2.
  ReadCounter(TMP2);

  // Delta = TargetCnt - NowCnt. Skip waiting if TargetCnt <= NowCnt (unsigned).
  subs(ARMEmitter::Size::i64Bit, TMP3, TMP1, TMP2);
  (void)b(ARMEmitter::Condition::CC_LS, &Done);

  // Compare Delta against MaxCntDelta.
  if (MaxCntIsImm12) {
    cmp(ARMEmitter::Size::i64Bit, TMP3, static_cast<uint32_t>(MaxCntDelta));
  } else {
    LoadConstant(ARMEmitter::Size::i64Bit, TMP4, MaxCntDelta);
    cmp(ARMEmitter::Size::i64Bit, TMP3, TMP4);
  }
  (void)b(ARMEmitter::Condition::CC_LS, &Unclamped);

  // Clamped to OS deadline: Delta > MaxCntDelta implies NowCnt + MaxCntDelta < TargetCnt <= UINT64_MAX.
  if (MaxCntIsImm12) {
    add(ARMEmitter::Size::i64Bit, TMP1, TMP2, static_cast<uint32_t>(MaxCntDelta));
  } else {
    add(ARMEmitter::Size::i64Bit, TMP1, TMP2, TMP4);
  }
  clrex();
  wfet(TMP1);

  // Intel SDM: CF = 1 iff clamped to OS deadline and counter reached or exceeded it on wake.
  ReadCounter(TMP2);
  cmp(ARMEmitter::Size::i64Bit, TMP2, TMP1);
  cset(ARMEmitter::Size::i32Bit, Dst, ARMEmitter::Condition::CC_HS);
  (void)b(&Done);

  (void)Bind(&Unclamped);
  // Clear the exclusive monitor so it can't spuriously wake up with that event.
  clrex();
  wfet(TMP1);

  (void)Bind(&Done);
}

DEF_OP(Fence) {
  auto Op = IROp->C<IR::IROp_Fence>();
  switch (Op->Fence) {
  case IR::FenceType::Load: dmb(ARMEmitter::BarrierScope::ISHLD); break;
  case IR::FenceType::LoadStore: dmb(ARMEmitter::BarrierScope::ISH); break;
  case IR::FenceType::Store: dmb(ARMEmitter::BarrierScope::ISHST); break;
  case IR::FenceType::Inst: isb(); break;
  default: LOGMAN_MSG_A_FMT("Unknown Fence: {}", Op->Fence); break;
  }
}

DEF_OP(Break) {
  auto Op = IROp->C<IR::IROp_Break>();

  // First we must reset the stack
  ResetStack();

  StoreSynchronousFaultData(Op->Reason, GetZeroableReg(Op->FaultAddress));

  if (CTX->HostFeatures.ProcessFeatures.SupportsFaultFreeSynchronousFaults) {
    ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SynchronousFault));
    br(TMP1);
  } else {
    switch (Op->Reason.Signal) {
    case Core::FAULT_SIGILL:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGILL));
      br(TMP1);
      break;
    case Core::FAULT_SIGTRAP:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGTRAP));
      br(TMP1);
      break;
    case Core::FAULT_SIGSEGV:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGSEGV));
      br(TMP1);
      break;
    default:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGTRAP));
      br(TMP1);
      break;
    }
  }
}

DEF_OP(SetRoundingMode) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SetRoundingMode>();

  // Remap x86 rounding mode (RN=00, RM=01, RP=10, RZ=11) to ARM64 FPCR.RMode
  // (RN=00, RP=01, RM=10, RZ=11) by swapping bits [1:0].
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::Nearest) == 0);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::NegInfinity) == 1);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::PosInfinity) == 2);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::TowardsZero) == 3);

  // VIXL simulator doesn't support anything beyond ties-to-even rounding; without SetDAZ nothing in FPCR changes.
  if (!Op->SetDAZ && !CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    return;
  }

  // Compute TMP3 = (old_FPCR ^ new_FPCR) masked strictly to the updated FPCR bits (with upper 32 bits 0).
  // Writing FPCR is expensive even when unchanged and most writes are no-ops, so EmitSetRoundingModeStub
  // applies TMP1 ^= TMP3 and executes msr FPCR out of line. Do not touch NZCV because host flags may hold
  // live guest flags here.
  auto& Stub = AddOpStub(&Arm64JITCore::EmitSetRoundingModeStub, IROp, Node);

  if (Op->SetDAZ) {
    // Only MXCSR updates carry FTZ (FPCR.FZ, bit 24) and DAZ (FPCR.FIZ, bit 0); x87 control word
    // updates must only change FPCR.RMode and preserve existing FTZ/DAZ state.
    uint64_t ConstRoundMode = 0;
    if (IsInlineConstant(Op->RoundMode, &ConstRoundMode)) {
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
        const uint32_t ArmBits = static_cast<uint32_t>((ConstRoundMode & 4ULL) | ((ConstRoundMode & 1ULL) << 1) | ((ConstRoundMode >> 1) & 1ULL));
        if (ArmBits == 0) {
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 7U << 22);
        } else if (ArmBits == 5) {
          // 0b101 << 22 is two non-contiguous bits; toggle FTZ (bit 24) and RMode[0] (bit 22) without a register load.
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, 4U << 22);
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 22);
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
        } else {
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, static_cast<uint64_t>(ArmBits) << 22);
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
        }
      } else {
        if ((ConstRoundMode & 4ULL) != 0) {
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, 1U << 24);
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 24);
        } else {
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 1U << 24);
        }
      }
    } else {
      auto Src = GetReg(Op->RoundMode);
      if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
        // rbit places {R0, R1} in TMP2[31:30]; bfxil places FTZ (Src[2]) in TMP2[0].
        // ROR #8 aligns {FTZ, R0, R1} directly to FPCR[24:22].
        rbit(ARMEmitter::Size::i32Bit, TMP2, Src);
        bfxil(ARMEmitter::Size::i32Bit, TMP2, Src, 2, 1);
        mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
        eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, TMP2, ARMEmitter::ShiftType::ROR, 8);
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
      } else {
        mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
        eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, Src, ARMEmitter::ShiftType::LSL, 22);
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 24);
      }
    }

    if (HostSupportsAFP) {
      // Compare FPCR.FIZ (bit 0) against MXCSR.DAZ (bit 6) and insert diff into TMP3[0].
      uint64_t ConstMXCSR = 0;
      if (IsInlineConstant(Op->MXCSR, &ConstMXCSR)) {
        if ((ConstMXCSR & (1ULL << 6)) != 0) {
          eor(ARMEmitter::Size::i32Bit, TMP2, TMP1, 1);
          bfxil(ARMEmitter::Size::i32Bit, TMP3, TMP2, 0, 1);
        } else {
          bfxil(ARMEmitter::Size::i32Bit, TMP3, TMP1, 0, 1);
        }
      } else {
        auto MXCSR = GetReg(Op->MXCSR);
        eor(ARMEmitter::Size::i32Bit, TMP2, TMP1, MXCSR, ARMEmitter::ShiftType::LSR, 6);
        bfxil(ARMEmitter::Size::i32Bit, TMP3, TMP2, 0, 1);
      }
    }
  } else {
    uint64_t ConstRoundMode = 0;
    if (IsInlineConstant(Op->RoundMode, &ConstRoundMode)) {
      const uint32_t ArmRMode = static_cast<uint32_t>(((ConstRoundMode & 1ULL) << 1) | ((ConstRoundMode >> 1) & 1ULL));
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      if (ArmRMode == 0) {
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 3U << 22);
      } else {
        eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, static_cast<uint64_t>(ArmRMode) << 22);
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 3U << 22);
      }
    } else {
      // rbit places {R0, R1} in TMP2[31:30]; LSR #8 aligns them to FPCR[23:22].
      auto Src = GetReg(Op->RoundMode);
      rbit(ARMEmitter::Size::i32Bit, TMP2, Src);
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, TMP2, ARMEmitter::ShiftType::LSR, 8);
      and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 3U << 22);
    }
  }

  cbnz_OrRestart(ARMEmitter::Size::i32Bit, TMP3, &Stub.ColdLabel);
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EmitSetRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  // TMP1 = current FPCR, TMP3 = differing bits (old ^ new) with upper 32 bits zero.
  eor(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3);
  msr(ARMEmitter::SystemRegister::FPCR, TMP1);
}

DEF_OP(PushRoundingMode) {
  auto Op = IROp->C<IR::IROp_PushRoundingMode>();
  auto Dest = GetReg(Node);

  // Activate lazy AFP before saving FPCR so SavedFPCR carries NEP|AH == 1 and PopRoundingMode does
  // not turn AFP off mid-block before subsequent FP ops.
  EnsureAFPActive();

  // vixl simulator doesn't support anything beyond ties-to-even rounding; PopRoundingMode also returns early.
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    return;
  }

  // If the immediately preceding PopRoundingMode fused with this PushRoundingMode (same rounding mode,
  // separated only by non-faulting non-FP ops), FPCR is already in Op->RoundMode; forward the saved FPCR
  // without issuing another mrs/msr fpcr pair.
  const bool InSkipStub = RoundingSkipStubReg != ARMEmitter::Reg::zr;
  const auto FusedPopReg = FindFusedPopBefore(IR, Node, Op->RoundMode, InSkipStub);
  if (!FusedPopReg.IsInvalid()) {
    const auto PrevSaved = GetReg(FusedPopReg);
    if (!InSkipStub || PrevSaved == RoundingSkipStubReg) {
      if (Dest != PrevSaved) {
        mov(ARMEmitter::Size::i64Bit, Dest, PrevSaved);
      }
      if (InSkipStub) {
        RoundingSkipStubReg = Dest;
      }
      return;
    }
  }

  const bool CanUseSkipStub = Op->RoundMode != 3 && HasMatchingPopWithinWindow(IR, Node, IR::PhysicalRegister(Node));

  if (CanUseSkipStub) {
    // Fast path when FPCR.RMode already matches Op->RoundMode: avoid both serializing msr FPCR writes
    // and preserve host NZCV (live guest flags may cross vcvtps2ph).
    // Mode 0 (RN) keeps Dest == 0 on match so PopRoundingMode uses cbnz (avoids Apple Silicon mrs->tbnz penalty).
    // Modes 1/2 (RM/RP) test bits 22/23 directly with tbz/tbnz (-1 insn vs ubfx+sub+cbnz) and tag bit 63 (RES0) in the stub.
    RoundingSkipStubReg = Dest;
    RoundingSkipStubUsesBit63 = (Op->RoundMode != 0);
    auto& Stub = AddOpStub(&Arm64JITCore::EmitPushRoundingModeStub, IROp, Node);
    if (Op->RoundMode == 0) {
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      and_(ARMEmitter::Size::i64Bit, Dest, TMP1, 3ULL << 22);
      cbnz_OrRestart(ARMEmitter::Size::i64Bit, Dest, &Stub.ColdLabel);
    } else if (Op->RoundMode == 1) {
      // NegInfinity (ARM RMode = 0b10: bit 23 = 1, bit 22 = 0)
      mrs(Dest, ARMEmitter::SystemRegister::FPCR);
      tbz_OrRestart(Dest, 23, &Stub.ColdLabel);
      tbnz_OrRestart(Dest, 22, &Stub.ColdLabel);
    } else {
      LOGMAN_THROW_A_FMT(Op->RoundMode == 2, "expect a valid round mode");
      // PosInfinity (ARM RMode = 0b01: bit 23 = 0, bit 22 = 1)
      mrs(Dest, ARMEmitter::SystemRegister::FPCR);
      tbz_OrRestart(Dest, 22, &Stub.ColdLabel);
      tbnz_OrRestart(Dest, 23, &Stub.ColdLabel);
    }
    BindOrRestart(&Stub.ResumeLabel);
    return;
  }

  RoundingSkipStubReg = ARMEmitter::Reg::zr;
  RoundingSkipStubUsesBit63 = false;

  // Save the old rounding mode (Mode 3 / TowardsZero stays inline to avoid 4 taken cold-stub
  // branches under default RN MXCSR).
  mrs(Dest, ARMEmitter::SystemRegister::FPCR);

  // Insert the rounding flags, reversing the mode bits as above
  if (Op->RoundMode == 3) {
    orr(ARMEmitter::Size::i64Bit, TMP1, Dest, 3 << 22);
  } else if (Op->RoundMode == 0) {
    and_(ARMEmitter::Size::i64Bit, TMP1, Dest, ~(3 << 22));
  } else {
    LOGMAN_THROW_A_FMT(Op->RoundMode == 1 || Op->RoundMode == 2, "expect a valid round mode");

    and_(ARMEmitter::Size::i64Bit, TMP1, Dest, ~(3 << 22));
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, (Op->RoundMode == 2 ? 1 : 2) << 22);
  }

  // Now save the new FPCR
  msr(ARMEmitter::SystemRegister::FPCR, TMP1);
}

void Arm64JITCore::EmitPushRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  auto Op = IROp->C<IR::IROp_PushRoundingMode>();
  auto Dest = GetReg(Node);
  if (Op->RoundMode == 0) {
    // TMP1 holds the original FPCR value read in PushRoundingMode (with non-zero RMode bits [23:22],
    // so Dest = TMP1 is guaranteed non-zero).
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP1, ~(3ULL << 22));
    msr(ARMEmitter::SystemRegister::FPCR, TMP2);
    mov(ARMEmitter::Size::i64Bit, Dest, TMP1);
  } else {
    // Dest holds the original FPCR value read in PushRoundingMode (with bit 63 == 0).
    LOGMAN_THROW_A_FMT(Op->RoundMode == 1 || Op->RoundMode == 2, "expect a valid round mode");
    const uint64_t ArmRMode = (Op->RoundMode == 2 ? 1ULL : 2ULL);
    and_(ARMEmitter::Size::i64Bit, TMP1, Dest, ~(3ULL << 22));
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, ArmRMode << 22);
    msr(ARMEmitter::SystemRegister::FPCR, TMP1);
    // Tag bit 63 (RES0 in FPCR) so PopRoundingMode knows FPCR was modified.
    orr(ARMEmitter::Size::i64Bit, Dest, Dest, 1ULL << 63);
  }
}

DEF_OP(PopRoundingMode) {
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    return;
  }

  auto Op = IROp->C<IR::IROp_PopRoundingMode>();
  auto SavedFPCR = GetReg(Op->FPCR);
  const auto SavedPhysReg = Op->FPCR.IsImmediate() ? IR::PhysicalRegister(Op->FPCR) : IR::PhysicalRegister::Invalid();
  const auto PairedMode = FindPairedPushBefore(IR, Node, SavedPhysReg);
  const bool InSkipStub = SavedFPCR == RoundingSkipStubReg && RoundingSkipStubReg != ARMEmitter::Reg::zr;

  // Fuse back-to-back PopRoundingMode + PushRoundingMode(same RoundMode) separated only by
  // non-faulting, non-FP ops: leave FPCR in PairedMode and keep RoundingSkipStubReg live for the chained push.
  if (PairedMode.has_value() && (InSkipStub || RoundingSkipStubReg == ARMEmitter::Reg::zr) &&
      FindChainedPushAfter(IR, Node, *PairedMode, SavedPhysReg, InSkipStub) != nullptr) {
    return;
  }

  if (InSkipStub) {
    const bool UsesBit63 = RoundingSkipStubUsesBit63;
    RoundingSkipStubReg = ARMEmitter::Reg::zr;
    RoundingSkipStubUsesBit63 = false;
    auto& Stub = AddOpStub(&Arm64JITCore::EmitPopRoundingModeStub, IROp, Node);
    if (UsesBit63) {
      tbnz_OrRestart(SavedFPCR, 63, &Stub.ColdLabel);
    } else {
      cbnz_OrRestart(ARMEmitter::Size::i64Bit, SavedFPCR, &Stub.ColdLabel);
    }
    BindOrRestart(&Stub.ResumeLabel);
    return;
  }

  // When paired with a PushRoundingMode in the same block with BlockAFPEnsured still active,
  // PushRoundingMode ran EnsureAFPActive() before reading SavedFPCR, so AFPActive is already
  // non-zero and SavedFPCR already carries NEP|AH == 0b11; skip the redundant AFPActive writes.
  const bool NeedSyncAFP = HostLazyAFP && !(BlockAFPEnsured && PairedMode.has_value());
  if (NeedSyncAFP) {
    movz(ARMEmitter::Size::i32Bit, TMP1, 1);
    strb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  }
  msr(ARMEmitter::SystemRegister::FPCR, SavedFPCR);
  if (NeedSyncAFP) {
    and_(ARMEmitter::Size::i64Bit, TMP1, SavedFPCR, (1U << 2) | (1U << 1));
    strb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  }
}

void Arm64JITCore::EmitPopRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  auto Op = IROp->C<IR::IROp_PopRoundingMode>();
  auto SavedFPCR = GetReg(Op->FPCR);
  and_(ARMEmitter::Size::i64Bit, TMP1, SavedFPCR, ~(1ULL << 63));
  // PushRoundingMode ensured AFP before saving FPCR. HasMatchingPopWithinWindow
  // excludes calls that disable it, so NEP and AH are unchanged on both paths.
  msr(ARMEmitter::SystemRegister::FPCR, TMP1);
}

DEF_OP(Print) {
  auto Op = IROp->C<IR::IROp_Print>();

  PushDynamicRegs(TMP1);
  SpillStaticRegs(TMP1);

  if (IsGPR(Op->Value)) {
    mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, GetReg(Op->Value));
    ldr(ARMEmitter::XReg::x3, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.PrintValue));
  } else {
    fmov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, GetVReg(Op->Value), false);
    fmov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, GetVReg(Op->Value), true);
    ldr(ARMEmitter::XReg::x3, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.PrintVectorValue));
  }

  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    if (IsGPR(Op->Value)) {
      GenerateIndirectRuntimeCall<void, uint64_t>(ARMEmitter::Reg::r3);
    } else {
      GenerateIndirectRuntimeCall<void, uint64_t, uint64_t>(ARMEmitter::Reg::r3);
    }
  } else {
    blr(ARMEmitter::Reg::r3);
  }

  FillStaticRegs();
  InvalidateBlockAFPEnsured();
  PopDynamicRegs();
}

DEF_OP(PrintMsg) {
  auto Op = IROp->C<IR::IROp_PrintMsg>();

  PushDynamicRegs(TMP1);
  SpillStaticRegs(TMP1);

  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, reinterpret_cast<uintptr_t>(Op->Value));
  ldr(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.PrintMsgValue));

  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<void, uint64_t>(ARMEmitter::Reg::r1);
  } else {
    blr(ARMEmitter::Reg::r1);
  }

  FillStaticRegs();
  InvalidateBlockAFPEnsured();
  PopDynamicRegs();
}

DEF_OP(ProcessorID) {
  if (CTX->HostFeatures.SupportsCPUIndexInTPIDRRO) {
    mrs(GetReg(Node), ARMEmitter::SystemRegister::TPIDRRO_EL0);
    return;
  }
#ifdef _WIN32
  else {
    // If on Windows and TPIDRRO isn't supported (like in wine), then this is a programming error.
    ERROR_AND_DIE_FMT("Unsupported");
  }
#else
  // We always need to spill x8 since we can't know if it is live at this SSA location
  uint32_t SpillMask = 1U << 8;

  // Ordering is incredibly important here
  // We must spill any overlapping registers first THEN claim we are in a syscall without invalidating state at all
  // Only spill the registers that intersect with our usage
  SpillStaticRegs(TMP1, {
                          .GPRSpillMask = SpillMask,
                          .FPRs = false,
                        });

  // Now that we are spilled, store in the state that we are in a syscall
  // Still without overwriting registers that matter
  // 16bit LoadConstant to be a single instruction
  // We must always spill at least one register (x8) so this value always has a bit set
  // This gives the signal handler a value to check to see if we are in a syscall at all
  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, SpillMask & 0xFFFF);
  str(ARMEmitter::XReg::x0, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

  // Allocate some temporary space for storing the uint32_t CPU and Node IDs
  sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 16);

  // Load the getcpu syscall number
#if defined(ARCHITECTURE_x86_64)
  // Just to ensure the syscall number doesn't change if compiled for an x86_64 host.
  constexpr auto GetCPUSyscallNum = 0xa8;
#else
  constexpr auto GetCPUSyscallNum = SYS_getcpu;
#endif
  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r8, GetCPUSyscallNum);

  // CPU pointer in x0
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::rsp, 0);
  // Node in x1
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, ARMEmitter::Reg::rsp, 4);

  svc(0);
  // On updated signal mask we can receive a signal RIGHT HERE

  // Load the values returned by the kernel and deallocate stack space.
  ldp<ARMEmitter::IndexType::POST>(ARMEmitter::WReg::w0, ARMEmitter::WReg::w1, ARMEmitter::Reg::rsp, 16);

  // Now that we are done in the syscall we need to carefully peel back the state
  // First unspill the registers from before

  FillStaticRegs({
    .OptionalReg = ARMEmitter::Reg::r8,
    .OptionalReg2 = ARMEmitter::Reg::r2,
    .GPRFillMask = SpillMask,
    .FPRs = false,
  });
  InvalidateBlockAFPEnsured();

  // Now the registers we've spilled are back in their original host registers
  // We can safely claim we are no longer in a syscall
  str(ARMEmitter::XReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

  // Now store the result in the destination in the expected format
  // uint32_t Res = (node << 12) | cpu;
  // CPU is in w0
  // Node is in w1
  orr(ARMEmitter::Size::i64Bit, GetReg(Node), ARMEmitter::Reg::r0, ARMEmitter::Reg::r1, ARMEmitter::ShiftType::LSL, 12);
#endif
}

DEF_OP(RDRAND) {
  auto Op = IROp->C<IR::IROp_RDRAND>();

  if (CTX->HostFeatures.SupportsRAND) {
    mrs(GetReg(Node), Op->GetReseeded ? ARMEmitter::SystemRegister::RNDRRS : ARMEmitter::SystemRegister::RNDR);
    return;
  }

  // Software fallback, call the host RNG generator.
  // RDRANDFallback is a pure integer helper (getrandom syscall on Linux, SplitMix64 on Win32)
  // that never reads or modifies FPCR, and OP_RDRAND overwrites NZCV via tst below.
  // Only push dynamic registers if any caller-saved dynamic GPR or dynamic FPR is live across
  // the call, and spill only caller-saved static GPRs (skipping callee-saved static GPRs and FPCR).
  const bool NeedPushDynamicRegs =
    HasLiveCallerSavedDynamicRegsAcrossOp(IR, HasMultipleBlocks, GeneralRegisters, GeneralRegistersNotPreserved, Node);
  if (NeedPushDynamicRegs) {
    PushDynamicRegs(TMP4);
  }
#ifdef ARCHITECTURE_arm64ec
  // On ARM64EC without APFLG, REG_PF (r9) is caller-saved while REG_AF (r24) is callee-saved,
  // and SpillStaticRegs/FillStaticRegs require spilling PF and AF together with NZCV.
  const bool NeedSavePFAF = !CTX->HostFeatures.SupportsAPFLG;
  const uint32_t GPRMask = CALLER_GPR_MASK | (NeedSavePFAF ? ((1U << REG_PF.Idx()) | (1U << REG_AF.Idx())) : 0U);
#else
  const bool NeedSavePFAF = false;
  const uint32_t GPRMask = CALLER_GPR_MASK;
#endif
  SpillStaticRegs(TMP4, {
                          .GPRSpillMask = GPRMask,
                          .FPRs = true,
                          .NZCV = NeedSavePFAF,
                          .FPCR = false,
                        });

  // x0 = Reseed
  // x1 = Generator
  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, Op->GetReseeded ? 1 : 0);
  ldr(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.RDRANDFallback));

  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<__uint128_t, uint64_t>(ARMEmitter::Reg::r1);
  } else {
    blr(ARMEmitter::Reg::r1);
  }

  if (!TMP_ABIARGS) {
    mov(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::r0);
    mov(ARMEmitter::Size::i64Bit, TMP2, ARMEmitter::Reg::r1);
  }

  FillStaticRegs({
    .GPRFillMask = GPRMask,
    .FPRs = true,
    .NZCV = NeedSavePFAF,
    .FPCR = false,
  });
  if (NeedPushDynamicRegs) {
    PopDynamicRegs();
  }

  // Results are in TMP1, TMP2 (x0, x1 when TMP_ABIARGS is true).
  // std::optional<uint64_t>: value in TMP1, engaged flag in the low byte of TMP2. Match the hardware behaviour of setting Z when
  // no number was produced.
  mov(ARMEmitter::Size::i64Bit, GetReg(Node), TMP1);
  tst(ARMEmitter::Size::i64Bit, TMP2, 0xFF);
}

DEF_OP(Yield) {
  yield();
}

DEF_OP(MonoBackpatcherWrite) {
  auto Op = IROp->C<IR::IROp_MonoBackpatcherWrite>();

  mov(ARMEmitter::Size::i64Bit, TMP3, GetReg(Op->Addr));
  mov(ARMEmitter::Size::i64Bit, TMP4, GetReg(Op->Value));

  PushDynamicRegs(TMP1);
  SpillStaticRegs(TMP1);

  mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, STATE.R());
  mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, IR::OpSizeToSize(Op->Size));

  if (!TMP_ABIARGS) {
    mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r2, TMP3);
    mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r3, TMP4);
  }

#ifdef ARCHITECTURE_arm64ec
  ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
  LoadConstant(ARMEmitter::Size::i32Bit, TMP1, 1);
  strb(TMP1.W(), TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
#endif

  ldr(ARMEmitter::XReg::x4, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.MonoBackpatcherWrite));
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<void, void*, uint8_t, uint64_t, uint64_t>(ARMEmitter::Reg::r4);
  } else {
    blr(ARMEmitter::Reg::r4);
  }

#ifdef ARCHITECTURE_arm64ec
  ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
  strb(ARMEmitter::WReg::zr, TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
#endif

  FillStaticRegs();
  InvalidateBlockAFPEnsured();
  PopDynamicRegs();
}

} // namespace FEXCore::CPU
