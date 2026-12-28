// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-to-ir, opcodes|dispatcher-implementations
desc: Handles x86/64 x87 to IR
$end_info$
*/

#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/IR/IR.h"
#include "Interface/Core/Addressing.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/FPState.h>

#include <algorithm>
#include <optional>
#include <stddef.h>
#include <stdint.h>

namespace FEXCore::IR {
class OrderedNode;
#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

namespace {

  constexpr bool RangesOverlap(uint32_t OffA, uint32_t SizeA, uint32_t OffB, uint32_t SizeB) {
    return SizeA != 0 && SizeB != 0 && OffA < (OffB + SizeB) && OffB < (OffA + SizeA);
  }

  bool TryGetConstValue(const IRListView& CurrentIR, OrderedNodeWrapper Wrap, uint64_t& OutVal) {
    if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
      return false;
    }
    const auto* H = CurrentIR.GetOp<IROp_Header>(Wrap);
    if (H->Op == OP_CONSTANT) {
      OutVal = H->C<IROp_Constant>()->Constant;
      return true;
    }
    if (H->Op == OP_INLINECONSTANT) {
      OutVal = H->C<IROp_InlineConstant>()->Constant;
      return true;
    }
    return false;
  }

  bool IsSRAGPRLoad(const IROp_Header* H, uint32_t& OutReg) {
    if (H->Op != OP_LOADREGISTER) {
      return false;
    }
    const auto* Op = H->C<IROp_LoadRegister>();
    if ((Op->Class == RegClass::GPR || Op->Class == RegClass::GPRFixed) && Op->Reg < 16U) {
      OutReg = Op->Reg;
      return true;
    }
    return false;
  }

  bool IsSRAGPRStore(Ref Node, const IROp_Header* H, uint32_t& OutReg) {
    if (H->Op != OP_STOREREGISTER) {
      return false;
    }
    const auto Phys = PhysicalRegister(Node);
    if ((Phys.AsRegClass() == RegClass::GPRFixed || Phys.AsRegClass() == RegClass::GPR) && Phys.Reg < 16U) {
      OutReg = Phys.Reg;
      return true;
    }
    return false;
  }

  Ref FindLastSRAGPRStoreBefore(const IRListView& CurrentIR, Ref LoadRegNode, uint32_t Reg) {
    if (!LoadRegNode || LoadRegNode->Header.Previous.IsInvalid()) {
      return nullptr;
    }
    uint32_t ScanCount = 0;
    for (Ref Node = CurrentIR.GetNode(LoadRegNode->Header.Previous); Node != nullptr && ScanCount < 64; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BEGINBLOCK || H->Op == OP_SYSCALL || H->Op == OP_THUNK || H->Op == OP_BREAK || H->Op == OP_CALLBACKRETURN) {
        return nullptr;
      }
      uint32_t StoreReg = 0;
      if (IsSRAGPRStore(Node, H, StoreReg) && StoreReg == Reg) {
        const auto* StoreOp = H->C<IROp_StoreRegister>();
        if (StoreOp->Value.IsInvalid() || StoreOp->Value.IsImmediate()) {
          return nullptr;
        }
        return CurrentIR.GetNode(StoreOp->Value);
      }
      if (Node->Header.Previous.IsInvalid()) {
        return nullptr;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return nullptr;
  }

  Ref ResolveSafeReusedGPRValue(OpDispatchBuilder& Emit, const IRListView& CurrentIR, Ref Val, uint32_t WrittenSRAGPRMask) {
    if (!Val) {
      return nullptr;
    }
    const auto* ValH = CurrentIR.GetOp<IROp_Header>(Val);
    if (ValH->Op == OP_INLINECONSTANT) {
      return Emit.Constant(ValH->C<IROp_InlineConstant>()->Constant);
    }
    if (ValH->Op == OP_LOADREGISTER) {
      uint32_t ValReg = 0;
      if (IsSRAGPRLoad(ValH, ValReg) && (WrittenSRAGPRMask & (1U << ValReg)) == 0) {
        return Emit._LoadRegister(ValReg, RegClass::GPR, ValH->Size);
      }
      return nullptr;
    }
    if (ValH->Op == OP_LOADPF || ValH->Op == OP_LOADAF || ValH->Op == OP_LOADNZCV || ValH->Op == OP_LOADNZCVONLY ||
        !PhysicalRegister(Val).IsInvalid()) {
      return nullptr;
    }
    return Val;
  }

  void ComputeKnownBits32(const IRListView& CurrentIR, Ref Node, uint32_t& KnownZero, uint32_t& KnownOne, uint32_t Depth = 0) {
    KnownZero = 0;
    KnownOne = 0;
    if (!Node || Depth > 16) {
      return;
    }
    const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
    switch (H->Op) {
    case OP_CONSTANT: {
      const uint32_t V = static_cast<uint32_t>(H->C<IROp_Constant>()->Constant);
      KnownOne = V;
      KnownZero = ~V;
      return;
    }
    case OP_INLINECONSTANT: {
      const uint32_t V = static_cast<uint32_t>(H->C<IROp_InlineConstant>()->Constant);
      KnownOne = V;
      KnownZero = ~V;
      return;
    }
    case OP_OR: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownOne = O1 | O2;
      KnownZero = Z1 & Z2;
      return;
    }
    case OP_AND:
    case OP_ANDWITHFLAGS: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownZero = Z1 | Z2;
      KnownOne = O1 & O2;
      return;
    }
    case OP_ANDN:
    case OP_ANDNWITHFLAGS: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownZero = Z1 | O2;
      KnownOne = O1 & Z2;
      return;
    }
    case OP_XOR: {
      uint32_t Z1, O1, Z2, O2;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[1]), Z2, O2, Depth + 1);
      KnownZero = (Z1 & Z2) | (O1 & O2);
      KnownOne = (Z1 & O2) | (O1 & Z2);
      return;
    }
    case OP_NOT: {
      uint32_t Z1, O1;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[0]), Z1, O1, Depth + 1);
      KnownZero = O1;
      KnownOne = Z1;
      return;
    }
    case OP_BFE: {
      const auto* Op = H->C<IROp_Bfe>();
      if (Op->Width == 0) {
        return;
      }
      if (Op->lsb < 32) {
        uint32_t SZ, SO;
        ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(Op->Src), SZ, SO, Depth + 1);
        const uint32_t Avail = std::min<uint32_t>(Op->Width, 32U - Op->lsb);
        const uint32_t SrcMask = Avail >= 32U ? ~0U : ((1U << Avail) - 1U);
        KnownOne = (SO >> Op->lsb) & SrcMask;
        KnownZero = (SZ >> Op->lsb) & SrcMask;
      }
      if (Op->Width < 32U) {
        KnownZero |= ~((1U << Op->Width) - 1U);
      }
      return;
    }
    case OP_BFI: {
      const auto* Op = H->C<IROp_Bfi>();
      if (Op->Width == 0) {
        return;
      }
      uint32_t DZ, DO;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(Op->Dest), DZ, DO, Depth + 1);
      if (Op->lsb >= 32) {
        KnownZero = DZ;
        KnownOne = DO;
        return;
      }
      uint32_t SZ, SO;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(Op->Src), SZ, SO, Depth + 1);
      const uint32_t Avail = std::min<uint32_t>(Op->Width, 32U - Op->lsb);
      const uint32_t FieldMask = (Avail >= 32U ? ~0U : ((1U << Avail) - 1U)) << Op->lsb;
      KnownZero = (DZ & ~FieldMask) | ((SZ << Op->lsb) & FieldMask);
      KnownOne = (DO & ~FieldMask) | ((SO << Op->lsb) & FieldMask);
      return;
    }
    case OP_BFXIL: {
      const auto* Op = H->C<IROp_Bfxil>();
      if (Op->Width == 0) {
        return;
      }
      uint32_t DZ, DO;
      ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(Op->Dest), DZ, DO, Depth + 1);
      const uint32_t LowMask = Op->Width >= 32U ? ~0U : ((1U << Op->Width) - 1U);
      KnownZero = DZ & ~LowMask;
      KnownOne = DO & ~LowMask;
      if (Op->lsb < 32) {
        uint32_t SZ, SO;
        ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(Op->Src), SZ, SO, Depth + 1);
        const uint32_t Avail = std::min<uint32_t>(Op->Width, 32U - Op->lsb);
        const uint32_t SrcMask = Avail >= 32U ? ~0U : ((1U << Avail) - 1U);
        KnownZero |= (SZ >> Op->lsb) & SrcMask;
        KnownOne |= (SO >> Op->lsb) & SrcMask;
      }
      return;
    }
    case OP_LSHL: {
      uint64_t ShiftVal {};
      if (TryGetConstValue(CurrentIR, H->Args[1], ShiftVal) && ShiftVal < 32U) {
        uint32_t SZ, SO;
        ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[0]), SZ, SO, Depth + 1);
        const uint32_t S = static_cast<uint32_t>(ShiftVal);
        KnownOne = SO << S;
        KnownZero = (SZ << S) | (S == 0 ? 0U : ((1U << S) - 1U));
      }
      return;
    }
    case OP_LSHR: {
      uint64_t ShiftVal {};
      if (TryGetConstValue(CurrentIR, H->Args[1], ShiftVal) && ShiftVal < 32U) {
        uint32_t SZ, SO;
        ComputeKnownBits32(CurrentIR, CurrentIR.GetNode(H->Args[0]), SZ, SO, Depth + 1);
        const uint32_t S = static_cast<uint32_t>(ShiftVal);
        const uint32_t LowMask = S == 0 ? ~0U : ((1U << (32U - S)) - 1U);
        KnownOne = (SO >> S) & LowMask;
        KnownZero = (SZ >> S) & LowMask;
        if (H->Size == OpSize::i32Bit && S != 0) {
          KnownZero |= ~LowMask;
        }
      }
      return;
    }
    case OP_LOADREGISTER: {
      uint32_t Reg = 0;
      if (IsSRAGPRLoad(H, Reg)) {
        if (Ref Stored = FindLastSRAGPRStoreBefore(CurrentIR, Node, Reg)) {
          ComputeKnownBits32(CurrentIR, Stored, KnownZero, KnownOne, Depth + 1);
        }
      }
      return;
    }
    case OP_LOADMEM:
    case OP_LOADMEMTSO:
    case OP_LOADCONTEXT: {
      if (H->Size == OpSize::i8Bit) {
        KnownZero = 0xFFFF'FF00U;
      } else if (H->Size == OpSize::i16Bit) {
        KnownZero = 0xFFFF'0000U;
      }
      return;
    }
    default: return;
    }
  }

  std::optional<uint32_t> GetKnownFCWRoundingMode(const IRListView& CurrentIR, Ref FCW) {
    uint32_t KnownZero = 0;
    uint32_t KnownOne = 0;
    ComputeKnownBits32(CurrentIR, FCW, KnownZero, KnownOne);
    if (((KnownZero | KnownOne) & 0x0C00U) == 0x0C00U) {
      return (KnownOne >> 10) & 3U;
    }
    return std::nullopt;
  }

  std::optional<uint32_t> GetKnownRoundingModeArg(const IRListView& CurrentIR, Ref Mode) {
    uint32_t KnownZero = 0;
    uint32_t KnownOne = 0;
    ComputeKnownBits32(CurrentIR, Mode, KnownZero, KnownOne);
    if (((KnownZero | KnownOne) & 3U) == 3U) {
      return KnownOne & 3U;
    }
    return std::nullopt;
  }

  constexpr RoundMode MapX86RoundMode(uint32_t RC) {
    switch (RC & 3U) {
    case 0: return RoundMode::Nearest;
    case 1: return RoundMode::NegInfinity;
    case 2: return RoundMode::PosInfinity;
    default: return RoundMode::TowardsZero;
    }
  }

  bool SameFCWRoundingMode(const IRListView& CurrentIR, Ref A, Ref B) {
    if (A == B) {
      return true;
    }
    const auto RCA = GetKnownFCWRoundingMode(CurrentIR, A);
    const auto RCB = GetKnownFCWRoundingMode(CurrentIR, B);
    return RCA.has_value() && RCB.has_value() && *RCA == *RCB;
  }

  bool IsHostRoundingF64(const IROp_Header* H) {
    return H->Op == OP_VECTOR_FTOI && H->Size == OpSize::i64Bit && H->ElementSize == OpSize::i64Bit &&
           H->C<IROp_Vector_FToI>()->Round == RoundMode::Host;
  }

  // Pre-stack-lowering equivalent of X87RoundingModeElimination::IgnoresRounding.
  bool IgnoresRoundingPreStack(const IROp_Header* H) {
    switch (H->Op) {
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_LOADCONTEXT:
    case OP_LOADCONTEXTPAIR:
    case OP_LOADCONTEXTINDEXED:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_LOADMEM:
    case OP_LOADMEMSIGNED:
    case OP_LOADMEMPAIR:
    case OP_LOADMEMTSO:
    case OP_STOREMEM:
    case OP_STOREMEMPAIR:
    case OP_STOREMEMTSO:
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_POP:
    case OP_POPTWO:
    case OP_VMOV:
    case OP_VECTOR_FTOZS:
    case OP_FLOAT_TOGPR_ZS:
    case OP_ADDNZCV:
    case OP_ADDWITHFLAGS:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    // Virtual x87 stack ops that do not perform host-rounded arithmetic/conversion.
    case OP_READSTACKVALUE:
    case OP_POPSTACKDESTROY:
    case OP_PUSHSTACK:
    case OP_COPYPUSHSTACK:
    case OP_F80STACKXCHANGE:
    case OP_STORESTACKTOSTACK:
    case OP_INCSTACKTOP:
    case OP_DECSTACKTOP:
    case OP_INVALIDATESTACK:
    case OP_READSTACKTOP:
    case OP_STACKVALIDTAG:
    case OP_SYNCSTACKTOSLOW:
    case OP_F80STACKCHANGESIGN:
    case OP_F80STACKABS:
    case OP_F80CMPSTACK:
    case OP_F80CMPVALUE:
    case OP_F80STACKTEST:
    case OP_F80VBSLSTACK: return true;
    case OP_STORESTACKMEM: {
      const auto* Store = H->C<IROp_StoreStackMem>();
      return Store->StoreSize == Store->SourceSize;
    }
    case OP_VECTOR_FTOI: return H->C<IROp_Vector_FToI>()->Round != RoundMode::Host;
    case OP_FLOAT_FTOF: return H->Size > H->C<IROp_Float_FToF>()->SrcElementSize;
    // Explicitly reject GPR-returning ops that consult host rounding mode or softfloat.
    case OP_F80CVTINT:
    case OP_F80CMP: return false;
    default: return !LoweredX87(H->Op) && H->Op < OP_F64ATAN && GetRegClass(H->Op) == RegClass::GPR && !HasSideEffects(H->Op);
    }
  }

  bool TryExtractMemAddrConstOff(const IRListView& CurrentIR, OrderedNodeWrapper AddrWrap, OrderedNodeWrapper OffWrap,
                                 MemOffsetType OffType, uint8_t OffScale, Ref& OutAddr, int64_t& OutOff) {
    if (AddrWrap.IsInvalid() || AddrWrap.IsImmediate()) {
      return false;
    }
    Ref Base = CurrentIR.GetNode(AddrWrap);
    int64_t TotalOff = 0;
    if (!OffWrap.IsInvalid()) {
      if (OffType != MemOffsetType::SXTX) {
        return false;
      }
      uint64_t RawOff = 0;
      if (!TryGetConstValue(CurrentIR, OffWrap, RawOff)) {
        return false;
      }
      int64_t Scaled = 0;
      if (__builtin_mul_overflow(static_cast<int64_t>(RawOff), static_cast<int64_t>(OffScale), &Scaled)) {
        return false;
      }
      TotalOff = Scaled;
    }

    // Peel one constant-offset Add/Sub on the base (e.g. large frame offsets or non-SIMM9 TSO accesses).
    const auto* BaseH = CurrentIR.GetOp<IROp_Header>(Base);
    if ((BaseH->Op == OP_ADD || BaseH->Op == OP_SUB) && (BaseH->Size == OpSize::i64Bit || BaseH->Size == OpSize::i32Bit)) {
      uint64_t Imm = 0;
      if (TryGetConstValue(CurrentIR, BaseH->Args[1], Imm) && !BaseH->Args[0].IsInvalid() && !BaseH->Args[0].IsImmediate()) {
        int64_t SignedImm = (BaseH->Size == OpSize::i32Bit) ? static_cast<int64_t>(static_cast<int32_t>(Imm)) : static_cast<int64_t>(Imm);
        if (BaseH->Op == OP_SUB) {
          if (SignedImm == INT64_MIN) {
            return false;
          }
          SignedImm = -SignedImm;
        }
        int64_t Sum = 0;
        if (__builtin_add_overflow(TotalOff, SignedImm, &Sum)) {
          return false;
        }
        Base = CurrentIR.GetNode(BaseH->Args[0]);
        TotalOff = Sum;
      }
    }

    // Keep offsets within +/-1 GiB so disjointness holds identically under both 32-bit and 64-bit addressing.
    if (TotalOff < -0x4000'0000LL || TotalOff > 0x4000'0000LL) {
      return false;
    }
    OutAddr = Base;
    OutOff = TotalOff;
    return true;
  }

  bool IsForwardingPreservingOp(const IROp_Header* H) {
    if (!HasSideEffects(H->Op) && !CodeMayChange(H->Op)) {
      return true;
    }
    if (LoweredX87(H->Op) && H->Op != OP_STORESTACKMEM && H->Op != OP_STACKFORCESLOW) {
      return true;
    }
    switch (H->Op) {
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_LOADCONTEXT:
    case OP_LOADCONTEXTPAIR:
    case OP_LOADCONTEXTINDEXED:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_CONTEXTCLEAR:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_SETROUNDINGMODE:
    case OP_ADDNZCV:
    case OP_ADDWITHFLAGS:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_FCMP:
    case OP_LOADMEM:
    case OP_LOADMEMTSO:
    case OP_LOADMEMSIGNED:
    case OP_LOADMEMPAIR: return true;
    default: return false;
    }
  }

  // Forward a fresh 16-bit FLDCW load from a matching same-block store when all intervening
  // guest memory stores are provably disjoint.
  Ref TryForwardLoadedFCW(OpDispatchBuilder& Emit, Ref LoadNode) {
    if (!LoadNode || LoadNode->GetUses() != 0) {
      return nullptr;
    }
    const auto CurrentIR = Emit.ViewIR();
    const auto* LoadH = CurrentIR.GetOp<IROp_Header>(LoadNode);
    if ((LoadH->Op != OP_LOADMEM && LoadH->Op != OP_LOADMEMTSO) || LoadH->Size != OpSize::i16Bit) {
      return nullptr;
    }

    RegClass LoadClass {};
    OrderedNodeWrapper LoadAddrWrap {}, LoadOffWrap {};
    MemOffsetType LoadOffType {};
    uint8_t LoadOffScale = 1;
    if (LoadH->Op == OP_LOADMEM) {
      const auto* Op = LoadH->C<IROp_LoadMem>();
      LoadClass = Op->Class;
      LoadAddrWrap = Op->Addr;
      LoadOffWrap = Op->Offset;
      LoadOffType = Op->OffsetType;
      LoadOffScale = Op->OffsetScale;
    } else {
      const auto* Op = LoadH->C<IROp_LoadMemTSO>();
      LoadClass = Op->Class;
      LoadAddrWrap = Op->Addr;
      LoadOffWrap = Op->Offset;
      LoadOffType = Op->OffsetType;
      LoadOffScale = Op->OffsetScale;
    }
    if (LoadClass != RegClass::GPR) {
      return nullptr;
    }

    Ref LoadAddr = nullptr;
    int64_t LoadOff = 0;
    if (!TryExtractMemAddrConstOff(CurrentIR, LoadAddrWrap, LoadOffWrap, LoadOffType, LoadOffScale, LoadAddr, LoadOff)) {
      return nullptr;
    }

    const auto* LoadAddrH = CurrentIR.GetOp<IROp_Header>(LoadAddr);
    uint32_t LoadBaseReg = 0;
    const bool HasLoadBaseReg = IsSRAGPRLoad(LoadAddrH, LoadBaseReg);
    const OpSize LoadBaseSize = LoadAddrH->Size;

    if (LoadNode->Header.Previous.IsInvalid()) {
      return nullptr;
    }

    uint32_t WrittenSRAGPRMask = 0;
    auto IsSameBaseAddr = [&](Ref StoreAddr) -> bool {
      if (StoreAddr == LoadAddr) {
        return true;
      }
      if (!HasLoadBaseReg || (WrittenSRAGPRMask & (1U << LoadBaseReg)) != 0) {
        return false;
      }
      const auto* StoreAddrH = CurrentIR.GetOp<IROp_Header>(StoreAddr);
      uint32_t StoreBaseReg = 0;
      return StoreAddrH->Size == LoadBaseSize && IsSRAGPRLoad(StoreAddrH, StoreBaseReg) && StoreBaseReg == LoadBaseReg;
    };

    uint32_t ScanCount = 0;
    for (Ref Node = CurrentIR.GetNode(LoadNode->Header.Previous); Node != nullptr && ScanCount < 96; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BEGINBLOCK) {
        return nullptr;
      }

      uint32_t StoreReg = 0;
      if (IsSRAGPRStore(Node, H, StoreReg)) {
        WrittenSRAGPRMask |= (1U << StoreReg);
      }

      if (H->Op == OP_STOREMEM || H->Op == OP_STOREMEMTSO) {
        bool ToContext = false;
        RegClass StoreClass {};
        OrderedNodeWrapper StoreValWrap {}, StoreAddrWrap {}, StoreOffWrap {};
        MemOffsetType StoreOffType {};
        uint8_t StoreOffScale = 1;
        if (H->Op == OP_STOREMEM) {
          const auto* Op = H->C<IROp_StoreMem>();
          ToContext = Op->ToContext;
          StoreClass = Op->Class;
          StoreValWrap = Op->Value;
          StoreAddrWrap = Op->Addr;
          StoreOffWrap = Op->Offset;
          StoreOffType = Op->OffsetType;
          StoreOffScale = Op->OffsetScale;
        } else {
          const auto* Op = H->C<IROp_StoreMemTSO>();
          StoreClass = Op->Class;
          StoreValWrap = Op->Value;
          StoreAddrWrap = Op->Addr;
          StoreOffWrap = Op->Offset;
          StoreOffType = Op->OffsetType;
          StoreOffScale = Op->OffsetScale;
        }

        if (!ToContext) {
          Ref StoreAddr = nullptr;
          int64_t StoreOff = 0;
          const uint32_t StoreBytes = OpSizeToSize(H->Size);
          if (StoreBytes == 0 || StoreBytes > 32 ||
              !TryExtractMemAddrConstOff(CurrentIR, StoreAddrWrap, StoreOffWrap, StoreOffType, StoreOffScale, StoreAddr, StoreOff) ||
              !IsSameBaseAddr(StoreAddr)) {
            return nullptr;
          }
          if (StoreOff == LoadOff && StoreBytes == 2 && StoreClass == RegClass::GPR) {
            return ResolveSafeReusedGPRValue(Emit, CurrentIR, CurrentIR.GetNode(StoreValWrap), WrittenSRAGPRMask);
          }
          if (!(StoreOff + static_cast<int64_t>(StoreBytes) <= LoadOff || LoadOff + 2 <= StoreOff)) {
            return nullptr;
          }
        }
      } else if (H->Op == OP_STORESTACKMEM) {
        const auto* Op = H->C<IROp_StoreStackMem>();
        Ref StoreAddr = nullptr;
        int64_t StoreOff = 0;
        const uint32_t StoreBytes = OpSizeToSize(Op->StoreSize);
        if (StoreBytes == 0 || StoreBytes > 32 ||
            !TryExtractMemAddrConstOff(CurrentIR, Op->Addr, Op->Offset, Op->OffsetType, Op->OffsetScale, StoreAddr, StoreOff) ||
            !IsSameBaseAddr(StoreAddr)) {
          return nullptr;
        }
        if (!(StoreOff + static_cast<int64_t>(StoreBytes) <= LoadOff || LoadOff + 2 <= StoreOff)) {
          return nullptr;
        }
      } else if (!IsForwardingPreservingOp(H)) {
        return nullptr;
      }

      if (Node->Header.Previous.IsInvalid()) {
        return nullptr;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return nullptr;
  }

  Ref GetCachedFCW(OpDispatchBuilder& Emit) {
    Ref Cursor = Emit.GetWriteCursor();
    if (!Emit.GetCurrentBlock() || !Cursor) {
      return nullptr;
    }
    const auto CurrentIR = Emit.ViewIR();
    constexpr uint32_t FCWOffset = offsetof(FEXCore::Core::CPUState, FCW);
    constexpr uint32_t FCWSize = sizeof(FEXCore::Core::CPUState::FCW);

    uint32_t WrittenSRAGPRMask = 0;
    uint32_t ScanCount = 0;
    for (Ref Node = Cursor; Node != nullptr && ScanCount < 128; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BEGINBLOCK) {
        return nullptr;
      }
      uint32_t StoreReg = 0;
      if (IsSRAGPRStore(Node, H, StoreReg)) {
        WrittenSRAGPRMask |= (1U << StoreReg);
      }
      if (H->Op == OP_STORECONTEXT) {
        const auto* Op = H->C<IROp_StoreContext>();
        if (Op->Offset == FCWOffset && H->Size == OpSize::i16Bit && Op->Class == RegClass::GPR) {
          return ResolveSafeReusedGPRValue(Emit, CurrentIR, CurrentIR.GetNode(Op->Value), WrittenSRAGPRMask);
        }
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size), FCWOffset, FCWSize)) {
          return nullptr;
        }
      } else if (H->Op == OP_LOADCONTEXT) {
        const auto* Op = H->C<IROp_LoadContext>();
        if (Op->Offset == FCWOffset && H->Size == OpSize::i16Bit && Op->Class == RegClass::GPR) {
          return Node;
        }
      } else if (H->Op == OP_STORECONTEXTPAIR) {
        const auto* Op = H->C<IROp_StoreContextPair>();
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size) * 2U, FCWOffset, FCWSize)) {
          return nullptr;
        }
      } else if (H->Op == OP_CONTEXTCLEAR) {
        const auto* Op = H->C<IROp_ContextClear>();
        if (RangesOverlap(Op->Offset, Op->Size, FCWOffset, FCWSize)) {
          return nullptr;
        }
      } else if (H->Op == OP_STORECONTEXTINDEXED || H->Op == OP_SYSCALL || H->Op == OP_THUNK || H->Op == OP_BREAK || H->Op == OP_CALLBACKRETURN) {
        return nullptr;
      }

      if (Node->Header.Previous.IsInvalid()) {
        return nullptr;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return nullptr;
  }

  // Find the FCW value active immediately before StartNode (must not cross any rounding-mode change).
  Ref FindActiveFCWBefore(const IRListView& CurrentIR, Ref StartNode) {
    if (!StartNode || StartNode->Header.Previous.IsInvalid()) {
      return nullptr;
    }
    constexpr uint32_t FCWOffset = offsetof(FEXCore::Core::CPUState, FCW);
    constexpr uint32_t FCWSize = sizeof(FEXCore::Core::CPUState::FCW);

    uint32_t ScanCount = 0;
    for (Ref Node = CurrentIR.GetNode(StartNode->Header.Previous); Node != nullptr && ScanCount < 128; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BEGINBLOCK || H->Op == OP_SETROUNDINGMODE || H->Op == OP_PUSHROUNDINGMODE || H->Op == OP_POPROUNDINGMODE ||
          H->Op == OP_SYSCALL || H->Op == OP_THUNK || H->Op == OP_BREAK || H->Op == OP_CALLBACKRETURN || H->Op == OP_STORECONTEXTINDEXED) {
        return nullptr;
      }
      if (H->Op == OP_GUESTOPCODE && H->C<IROp_GuestOpcode>()->RoundingInFCW) {
        // An earlier rounding-mode bracket was already rewritten before StartNode, so a prior
        // StoreContext(FCW) inside that bracket no longer reflects the active host FPCR mode.
        return nullptr;
      }
      if (H->Op == OP_STORECONTEXT) {
        const auto* Op = H->C<IROp_StoreContext>();
        if (Op->Offset == FCWOffset && H->Size == OpSize::i16Bit && Op->Class == RegClass::GPR) {
          return CurrentIR.GetNode(Op->Value);
        }
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size), FCWOffset, FCWSize)) {
          return nullptr;
        }
      } else if (H->Op == OP_LOADCONTEXT) {
        const auto* Op = H->C<IROp_LoadContext>();
        if (Op->Offset == FCWOffset && H->Size == OpSize::i16Bit && Op->Class == RegClass::GPR) {
          return Node;
        }
      } else if (H->Op == OP_STORECONTEXTPAIR) {
        const auto* Op = H->C<IROp_StoreContextPair>();
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size) * 2U, FCWOffset, FCWSize)) {
          return nullptr;
        }
      } else if (H->Op == OP_CONTEXTCLEAR) {
        const auto* Op = H->C<IROp_ContextClear>();
        if (RangesOverlap(Op->Offset, Op->Size, FCWOffset, FCWSize)) {
          return nullptr;
        }
      }

      if (Node->Header.Previous.IsInvalid()) {
        return nullptr;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return nullptr;
  }

  std::optional<uint32_t> FindActiveKnownRMBefore(const IRListView& CurrentIR, Ref StartNode, Ref PrevFCW) {
    if (PrevFCW) {
      if (const auto RC = GetKnownFCWRoundingMode(CurrentIR, PrevFCW)) {
        return RC;
      }
    }
    if (!StartNode || StartNode->Header.Previous.IsInvalid()) {
      return std::nullopt;
    }
    uint32_t ScanCount = 0;
    for (Ref Node = CurrentIR.GetNode(StartNode->Header.Previous); Node != nullptr && ScanCount < 128; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BEGINBLOCK || H->Op == OP_PUSHROUNDINGMODE || H->Op == OP_POPROUNDINGMODE || H->Op == OP_SYSCALL ||
          H->Op == OP_THUNK || H->Op == OP_BREAK || H->Op == OP_CALLBACKRETURN) {
        return std::nullopt;
      }
      if (H->Op == OP_SETROUNDINGMODE) {
        const auto* Op = H->C<IROp_SetRoundingMode>();
        if (Op->SetDAZ) {
          return std::nullopt;
        }
        return GetKnownRoundingModeArg(CurrentIR, CurrentIR.GetNode(Op->RoundMode));
      }
      if (Node->Header.Previous.IsInvalid()) {
        return std::nullopt;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return std::nullopt;
  }

  void FindPendingRoundingChange(OpDispatchBuilder& Emit, Ref& OutChange1, bool& OutAllBetweenSafe) {
    OutChange1 = nullptr;
    OutAllBetweenSafe = true;
    Ref Cursor = Emit.GetWriteCursor();
    if (!Emit.GetCurrentBlock() || !Cursor) {
      return;
    }
    const auto CurrentIR = Emit.ViewIR();
    uint32_t ScanCount = 0;
    for (Ref Node = Cursor; Node != nullptr && ScanCount < 128; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BEGINBLOCK) {
        return;
      }
      if (H->Op == OP_SETROUNDINGMODE) {
        if (!H->C<IROp_SetRoundingMode>()->SetDAZ) {
          OutChange1 = Node;
        }
        return;
      }
      if (H->Op == OP_PUSHROUNDINGMODE || H->Op == OP_POPROUNDINGMODE || H->Op == OP_SYSCALL || H->Op == OP_THUNK || H->Op == OP_BREAK ||
          H->Op == OP_CALLBACKRETURN) {
        return;
      }
      if (!IsHostRoundingF64(H) && !IgnoresRoundingPreStack(H)) {
        OutAllBetweenSafe = false;
      }
      if (Node->Header.Previous.IsInvalid()) {
        return;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
  }

  bool IsOnlyUsedByTruncToInt(const IRListView& CurrentIR, Ref FToINode, Ref LastNode) {
    const uint32_t ExpectedUses = FToINode->GetUses();
    if (ExpectedUses == 0 || FToINode == LastNode) {
      return false;
    }
    const uint32_t TargetOff = CurrentIR.WrapNode(FToINode).NodeOffset;
    uint32_t FoundUses = 0;
    auto It = CurrentIR.at(FToINode);
    ++It;
    while (true) {
      auto [Node, Op] = It();
      const uint8_t NumArgs = IR::GetArgs(Op->Op);
      for (uint8_t i = 0; i < NumArgs; ++i) {
        if (Op->Args[i].NodeOffset == TargetOff) {
          if (Op->Op != OP_VECTOR_FTOZS && Op->Op != OP_FLOAT_TOGPR_ZS) {
            return false;
          }
          ++FoundUses;
        }
      }
      if (Node == LastNode) {
        break;
      }
      ++It;
    }
    return FoundUses == ExpectedUses;
  }

  void RewriteBracketHostRoundings(OpDispatchBuilder& Emit, Ref Change1, Ref Change1Mode, std::optional<uint32_t> KnownRC, Ref& CursorToKeep) {
    const auto CurrentIR = Emit.ViewIR();
    auto It = CurrentIR.at(Change1);
    while (true) {
      auto [Node, Op] = It();
      const bool IsLast = (Node == CursorToKeep);
      auto NextIt = It;
      if (!IsLast) {
        ++NextIt;
      }

      if (Node != Change1) {
        if (IsHostRoundingF64(Op)) {
          Ref Vec = CurrentIR.GetNode(Op->C<IROp_Vector_FToI>()->Vector);
          if (KnownRC.has_value()) {
            if (*KnownRC == 3U && IsOnlyUsedByTruncToInt(CurrentIR, Node, CursorToKeep)) {
              Emit.ReplaceUsesWithAfter(Node, Vec, Node);
              if (Node == CursorToKeep) {
                CursorToKeep = CurrentIR.GetNode(Node->Header.Previous);
              }
              Emit.Remove(Node);
            } else {
              Op->CW<IROp_Vector_FToI>()->Round = MapX86RoundMode(*KnownRC);
            }
          } else {
            Emit.SetWriteCursorBefore(Node);
            Ref Rounded = Emit._Float_F64ToIWithMode(Vec, Change1Mode);
            Emit.ReplaceUsesWithAfter(Node, Rounded, Node);
            if (Node == CursorToKeep) {
              CursorToKeep = Rounded;
            }
            Emit.Remove(Node);
          }
        } else if (Op->Op == OP_GUESTOPCODE) {
          Op->CW<IROp_GuestOpcode>()->RoundingInFCW = true;
        }
      }

      if (IsLast) {
        break;
      }
      It = NextIt;
    }
  }

  // Returns the exact x87 stack TOP (0..7) if an earlier FNINIT (OP_INITSTACK) in the current
  // block established TOP = 0 and all subsequent ops have statically known stack deltas.
  std::optional<uint8_t> GetKnownX87TopInBlock(OpDispatchBuilder& Emit) {
    Ref Cursor = Emit.GetWriteCursor();
    if (!Emit.GetCurrentBlock() || !Cursor) {
      return std::nullopt;
    }
    const auto CurrentIR = Emit.ViewIR();
    constexpr uint32_t TopLoc = ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_TOP_LOC);

    uint8_t Delta = 0;
    uint32_t ScanCount = 0;
    for (Ref Node = Cursor; Node != nullptr && ScanCount < 128; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      switch (H->Op) {
      case OP_INITSTACK: return static_cast<uint8_t>(Delta & 7U);
      case OP_BEGINBLOCK:
      case OP_STACKFORCESLOW:
      case OP_STORECONTEXTINDEXED:
      case OP_SYSCALL:
      case OP_THUNK:
      case OP_BREAK:
      case OP_CALLBACKRETURN: return std::nullopt;
      case OP_PUSHSTACK:
      case OP_COPYPUSHSTACK:
      case OP_F80PTANSTACK:
      case OP_F80SINCOSSTACK:
      case OP_DECSTACKTOP: Delta = static_cast<uint8_t>((Delta - 1U) & 7U); break;
      case OP_POPSTACKDESTROY:
      case OP_INCSTACKTOP:
      case OP_F80FYL2XSTACK:
      case OP_F80FYL2XP1STACK:
      case OP_F80ATANSTACK: Delta = static_cast<uint8_t>((Delta + 1U) & 7U); break;
      case OP_STORECONTEXT: {
        const auto* Op = H->C<IROp_StoreContext>();
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size), TopLoc, 1)) {
          return std::nullopt;
        }
        break;
      }
      case OP_STORECONTEXTPAIR: {
        const auto* Op = H->C<IROp_StoreContextPair>();
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size) * 2U, TopLoc, 1)) {
          return std::nullopt;
        }
        break;
      }
      case OP_CONTEXTCLEAR: {
        const auto* Op = H->C<IROp_ContextClear>();
        if (RangesOverlap(Op->Offset, Op->Size, TopLoc, 1)) {
          return std::nullopt;
        }
        break;
      }
      default: break;
      }

      if (Node->Header.Previous.IsInvalid()) {
        return std::nullopt;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return std::nullopt;
  }

  // Returns true iff ST(0) is provably tagged VALID by an earlier stack push in the current block.
  bool IsX87Slot0KnownValidInBlock(OpDispatchBuilder& Emit) {
    Ref Cursor = Emit.GetWriteCursor();
    if (!Emit.GetCurrentBlock() || !Cursor) {
      return false;
    }
    const auto CurrentIR = Emit.ViewIR();
    constexpr uint32_t TopLoc = ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_TOP_LOC);
    constexpr uint32_t FTWLoc = offsetof(FEXCore::Core::CPUState, AbridgedFTW);

    uint8_t Slot = 0;
    uint32_t ScanCount = 0;
    for (Ref Node = Cursor; Node != nullptr && ScanCount < 128; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      switch (H->Op) {
      case OP_BEGINBLOCK:
      case OP_INITSTACK:
      case OP_STACKFORCESLOW:
      case OP_SYNCSTACKTOSLOW:
      case OP_STORECONTEXTINDEXED:
      case OP_SYSCALL:
      case OP_THUNK:
      case OP_BREAK:
      case OP_CALLBACKRETURN: return false;
      case OP_PUSHSTACK:
      case OP_COPYPUSHSTACK:
      case OP_F80PTANSTACK:
      case OP_F80SINCOSSTACK:
        if (Slot == 0) {
          return true;
        }
        Slot = static_cast<uint8_t>((Slot - 1U) & 7U);
        break;
      case OP_POPSTACKDESTROY:
      case OP_F80FYL2XSTACK:
      case OP_F80FYL2XP1STACK:
      case OP_F80ATANSTACK:
        Slot = static_cast<uint8_t>((Slot + 1U) & 7U);
        if (Slot == 0) {
          return false;
        }
        break;
      case OP_INCSTACKTOP: Slot = static_cast<uint8_t>((Slot + 1U) & 7U); break;
      case OP_DECSTACKTOP: Slot = static_cast<uint8_t>((Slot - 1U) & 7U); break;
      case OP_F80STACKXCHANGE: {
        const uint8_t Off = H->C<IROp_F80StackXchange>()->SrcStack & 7U;
        if (Off != 0) {
          if (Slot == 0) {
            Slot = Off;
          } else if (Slot == Off) {
            Slot = 0;
          }
        }
        break;
      }
      case OP_INVALIDATESTACK: {
        const uint8_t Loc = H->C<IROp_ReadStackValue>()->StackLocation;
        if (Loc == 0xFF || (Loc & 7U) == Slot) {
          return false;
        }
        break;
      }
      case OP_STORECONTEXT: {
        const auto* Op = H->C<IROp_StoreContext>();
        const uint32_t Sz = OpSizeToSize(H->Size);
        if (RangesOverlap(Op->Offset, Sz, TopLoc, 1) || RangesOverlap(Op->Offset, Sz, FTWLoc, 1)) {
          return false;
        }
        break;
      }
      case OP_STORECONTEXTPAIR: {
        const auto* Op = H->C<IROp_StoreContextPair>();
        const uint32_t Sz = OpSizeToSize(H->Size) * 2U;
        if (RangesOverlap(Op->Offset, Sz, TopLoc, 1) || RangesOverlap(Op->Offset, Sz, FTWLoc, 1)) {
          return false;
        }
        break;
      }
      case OP_CONTEXTCLEAR: {
        const auto* Op = H->C<IROp_ContextClear>();
        if (RangesOverlap(Op->Offset, Op->Size, TopLoc, 1) || RangesOverlap(Op->Offset, Op->Size, FTWLoc, 1)) {
          return false;
        }
        break;
      }
      default: break;
      }

      if (Node->Header.Previous.IsInvalid()) {
        return false;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return false;
  }

  // Returns true iff an op may modify CPUState::flags[X87FLAG_IE_LOC] via softfloat fallback.
  bool MayModifyX87IE(const IROp_Header* H, bool ReducedPrecisionMode) {
    switch (H->Op) {
    case OP_SYSCALL:
    case OP_THUNK:
    case OP_BREAK:
    case OP_CALLBACKRETURN:
    case OP_STORECONTEXTINDEXED:
    case OP_STACKFORCESLOW: return true;
    case OP_F80STACKXCHANGE:
    case OP_F80STACKCHANGESIGN:
    case OP_F80STACKABS:
    case OP_F80VBSLSTACK:
    case OP_F80CVTTOINT:
    case OP_PUSHSTACK:
    case OP_COPYPUSHSTACK:
    case OP_POPSTACKDESTROY:
    case OP_READSTACKVALUE:
    case OP_STORESTACKTOSTACK:
    case OP_INCSTACKTOP:
    case OP_DECSTACKTOP:
    case OP_INVALIDATESTACK:
    case OP_INITSTACK:
    case OP_READSTACKTOP:
    case OP_STACKVALIDTAG:
    case OP_SYNCSTACKTOSLOW: return false;
    case OP_STORESTACKMEM: {
      const auto* Op = H->C<IROp_StoreStackMem>();
      return ReducedPrecisionMode ? (Op->StoreSize == OpSize::f80Bit) : (Op->StoreSize != OpSize::f80Bit);
    }
    case OP_F80ADDSTACK:
    case OP_F80SUBSTACK:
    case OP_F80MULSTACK:
    case OP_F80DIVSTACK:
    case OP_F80ADDVALUE:
    case OP_F80SUBVALUE:
    case OP_F80SUBRVALUE:
    case OP_F80MULVALUE:
    case OP_F80DIVVALUE:
    case OP_F80DIVRVALUE:
    case OP_F80SQRTSTACK:
    case OP_F80ROUNDSTACK:
    case OP_F80CMPSTACK:
    case OP_F80CMPVALUE:
    case OP_F80STACKTEST: return !ReducedPrecisionMode;
    default: return LoweredX87(H->Op) || H->Op >= OP_F64ATAN;
    }
  }

  // Returns true iff CPUState::flags[X87FLAG_IE_LOC] was cleared to 0 earlier in the current
  // block (via FNINIT/FNCLEX) with no intervening op that could set it.
  bool IsX87IEKnownZeroInBlock(OpDispatchBuilder& Emit, bool ReducedPrecisionMode) {
    Ref Cursor = Emit.GetWriteCursor();
    if (!Emit.GetCurrentBlock() || !Cursor) {
      return false;
    }
    const auto CurrentIR = Emit.ViewIR();
    constexpr uint32_t IEOffset = ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_IE_LOC);

    uint32_t ScanCount = 0;
    for (Ref Node = Cursor; Node != nullptr && ScanCount < 128; ++ScanCount) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BEGINBLOCK) {
        return false;
      }
      if (H->Op == OP_STORECONTEXT) {
        const auto* Op = H->C<IROp_StoreContext>();
        if (Op->Offset == IEOffset && H->Size == OpSize::i8Bit && Op->Class == RegClass::GPR) {
          uint64_t Val = 1;
          return TryGetConstValue(CurrentIR, Op->Value, Val) && Val == 0;
        }
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size), IEOffset, 1)) {
          return false;
        }
      } else if (H->Op == OP_STORECONTEXTPAIR) {
        const auto* Op = H->C<IROp_StoreContextPair>();
        if (RangesOverlap(Op->Offset, OpSizeToSize(H->Size) * 2U, IEOffset, 1)) {
          return false;
        }
      } else if (H->Op == OP_CONTEXTCLEAR) {
        const auto* Op = H->C<IROp_ContextClear>();
        if (RangesOverlap(Op->Offset, Op->Size, IEOffset, 1)) {
          return false;
        }
      } else if (MayModifyX87IE(H, ReducedPrecisionMode)) {
        return false;
      }

      if (Node->Header.Previous.IsInvalid()) {
        return false;
      }
      Node = CurrentIR.GetNode(Node->Header.Previous);
    }
    return false;
  }

} // namespace

Ref OpDispatchBuilder::GetX87Top() {
  // Yes, we are storing 3 bits in a single flag register.
  // Deal with it
  return _LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
}

void OpDispatchBuilder::SetX87FTW(Ref FTW) {
  _StackForceSlow(); // Invalidate x87 FTW register cache

  // For the output, we want a 1-bit for each pair not equal to 11 (Empty).
  static_assert(static_cast<uint8_t>(FPState::X87Tag::Empty) == 0b11);

  // Make even bits 1 if the pair is equal to 11, and 0 otherwise.
  FTW = _AndShift(OpSize::i32Bit, FTW, FTW, ShiftType::LSR, 1);

  // Invert FTW and clear the odd bits. Even bits are 1 if the pair
  // is not equal to 11, and odd bits are 0.
  FTW = _Andn(OpSize::i32Bit, Constant(0x55555555), FTW);

  // All that's left is to compact away the odd bits. That is a Morton
  // deinterleave operation, which has a standard solution. See
  // https://stackoverflow.com/questions/3137266/how-to-de-interleave-bits-unmortonizing
  FTW = _And(OpSize::i32Bit, _Orlshr(OpSize::i32Bit, FTW, FTW, 1), Constant(0x33333333));
  FTW = _And(OpSize::i32Bit, _Orlshr(OpSize::i32Bit, FTW, FTW, 2), Constant(0x0f0f0f0f));
  FTW = _Orlshr(OpSize::i32Bit, FTW, FTW, 4);

  // ...and that's it. StoreContext implicitly does the final masking.
  _StoreContextGPR(OpSize::i8Bit, FTW, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
}

void OpDispatchBuilder::SetX87Top(Ref Value) {
  _StoreContextGPR(OpSize::i8Bit, Value, offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
}

// Float LoaD operation with memory operand
void OpDispatchBuilder::FLD(OpcodeArgs, IR::OpSize Width) {
  Ref Data = LoadSourceFPR_WithOpSize(Op, Op->Src[0], Width, Op->Flags);
  Ref ConvertedData = Data;
  // Convert to 80bit float
  if (Width == OpSize::i32Bit || Width == OpSize::i64Bit) {
    ConvertedData = _F80CVTTo(Data, Width);
  }
  _PushStack(ConvertedData, Data, Width);
  StoreX87FIP(Op);
}

// Float LoaD operation with memory operand
void OpDispatchBuilder::FLDFromStack(OpcodeArgs) {
  _CopyPushStack(Op->OP & 7);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FBLD(OpcodeArgs) {
  // Read from memory
  Ref Data = LoadSourceFPR_WithOpSize(Op, Op->Src[0], OpSize::f80Bit, Op->Flags);
  Ref ConvertedData = _F80BCDLoad(Data);
  _PushStack(ConvertedData, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FBSTP(OpcodeArgs) {
  Ref converted = _F80BCDStore(_ReadStackValue(0));
  StoreResultFPR_WithOpSize(Op, Op->Dest, converted, OpSize::f80Bit, OpSize::i8Bit);
  _PopStackDestroy();
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FLD_Const(OpcodeArgs, NamedVectorConstant K) {
  // Update TOP
  Ref Data = LoadAndCacheNamedVectorConstant(OpSize::i128Bit, K);
  _PushStack(Data, Data, OpSize::f80Bit);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FILD(OpcodeArgs) {
  const auto ReadWidth = OpSizeFromSrc(Op);
  // Read from memory
  Ref Data = LoadSourceGPR_WithOpSize(Op, Op->Src[0], ReadWidth, Op->Flags);

  // Sign extend to 64bits
  if (ReadWidth != OpSize::i64Bit) {
    Data = _Sbfe(OpSize::i64Bit, IR::OpSizeAsBits(ReadWidth), 0, Data);
  }

  // We're about to clobber flags to grab the sign, so save NZCV.
  SaveNZCV();

  // Extract sign+bias base and make integer absolute
  auto zero = _InlineConstant(0);
  _SubNZCV(OpSize::i64Bit, Data, zero);
  auto sign_bias = _NZCVSelect(OpSize::i64Bit, CondClass::SLT, Constant(0x8000 | (0x3fff + 63)), Constant(0x3fff + 63));
  auto absolute = _Neg(OpSize::i64Bit, Data, CondClass::MI);

  // left justify the absolute integer
  auto shift = _CountLeadingZeroes(OpSize::i64Bit, absolute);
  auto shifted = _Lshl(OpSize::i64Bit, absolute, shift);

  // Since shift is in [0, 63] for non-zero Data, subtracting shift from (sign | 0x403E)
  // never borrows across bit 15, yielding (sign | (0x403E - shift)) directly.
  // Data == 0 iff absolute == 0, so reuse the NZCV flags already set by _SubNZCV above.
  auto adjusted_upper = Sub(OpSize::i64Bit, sign_bias, shift);
  auto upper = _NZCVSelect(OpSize::i64Bit, CondClass::NEQ, adjusted_upper, zero);

  Ref ConvertedData = _VLoadTwoGPRs(shifted, upper);
  _PushStack(ConvertedData, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FST(OpcodeArgs, IR::OpSize Width) {
  LOGMAN_THROW_A_FMT(Width == OpSize::i32Bit || Width == OpSize::i64Bit || Width == OpSize::f80Bit, "Invalid store width for FST");
  const auto SourceSize = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::f80Bit;
  AddressMode A = DecodeAddress(Op, Op->Dest, MemoryAccessType::DEFAULT, false);

  A = SelectAddressModeCached(A, GetGPROpSize(), CTX->HostFeatures.SupportsTSOImm9, false, false, Width);
  _StoreStackMem(SourceSize, Width, A.Base, A.Index, OpSize::iInvalid, A.IndexType, A.IndexScale);

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FSTToStack(OpcodeArgs) {
  const uint8_t Offset = Op->OP & 7;
  const bool Pop = (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0;
  if (Offset != 0 || !Pop) {
    _StoreStackToStack(Offset);
  }

  if (Pop) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

// Store integer to memory (possibly with truncation)
void OpDispatchBuilder::FIST(OpcodeArgs, bool Truncate) {
  const auto Size = OpSizeFromSrc(Op);
  Ref Data = _ReadStackValue(0);

  Data = _F80CVTInt(Size, Data, Truncate);

  StoreResultGPR_WithOpSize(Op, Op->Dest, Data, Size, OpSize::i8Bit,
                            CTX->IsVectorAtomicTSOEnabled() ? MemoryAccessType::DEFAULT : MemoryAccessType::NONTSO);

  if ((Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FADD(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) { // Implicit argument case
    auto Offset = Op->OP & 7;
    auto St0 = 0;
    if (ResInST0 == OpResult::RES_STI) {
      _F80AddStack(Offset, St0);
    } else {
      _F80AddStack(St0, Offset);
    }
    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref Arg {};
  if (Integer) {
    Arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTToInt(Arg, Width);
  } else {
    Arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTTo(Arg, Width);
  }

  // top of stack is at offset zero
  _F80AddValue(0, Arg);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FMUL(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) { // Implicit argument case
    auto offset = Op->OP & 7;
    auto st0 = 0;
    if (ResInST0 == OpResult::RES_STI) {
      _F80MulStack(offset, st0);
    } else {
      _F80MulStack(st0, offset);
    }
    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref arg {};
  if (Integer) {
    arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTToInt(arg, Width);
  } else {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTTo(arg, Width);
  }

  // top of stack is at offset zero
  _F80MulValue(0, arg);

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FDIV(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) {
    const uint8_t Offset = Op->OP & 7;
    const uint8_t St0 = 0;
    const uint8_t Result = (ResInST0 == OpResult::RES_STI) ? Offset : St0;

    if (Reverse ^ (ResInST0 == OpResult::RES_STI)) {
      _F80DivStack(Result, Offset, St0);
    } else {
      _F80DivStack(Result, St0, Offset);
    }

    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref arg {};
  if (Integer) {
    arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTToInt(arg, Width);
  } else {
    arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    arg = _F80CVTTo(arg, Width);
  }

  // top of stack is at offset zero
  if (Reverse) {
    _F80DivRValue(arg, 0);
  } else {
    _F80DivValue(0, arg);
  }

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FSUB(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpDispatchBuilder::OpResult ResInST0) {
  if (Op->Src[0].IsNone()) {
    const auto Offset = Op->OP & 7;
    const auto St0 = 0;
    const auto Result = (ResInST0 == OpResult::RES_STI) ? Offset : St0;

    if (Reverse ^ (ResInST0 == OpResult::RES_STI)) {
      _F80SubStack(Result, Offset, St0);
    } else {
      _F80SubStack(Result, St0, Offset);
    }

    if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
      _PopStackDestroy();
    }
    StoreX87FIP(Op);
    return;
  }

  LOGMAN_THROW_A_FMT(Width != OpSize::f80Bit, "No 80-bit floats from memory");
  // We have one memory argument
  Ref Arg {};
  if (Integer) {
    Arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTToInt(Arg, Width);
  } else {
    Arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
    Arg = _F80CVTTo(Arg, Width);
  }

  // top of stack is at offset zero
  if (Reverse) {
    _F80SubRValue(Arg, 0);
  } else {
    _F80SubValue(0, Arg);
  }

  if (Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

Ref OpDispatchBuilder::GetX87FTW_Helper() {
  // AbridgedFTWIndex has 1-bit per slot (8 slots). Duplicate each bit to get
  // 2-bits per slot (16-bit result). Duplicating bits is equivalent to
  // Morton interleaving a number with itself. To interleave efficiently two
  // bytes, we use the well-known bit twiddling algorithm:
  //
  // https://graphics.stanford.edu/~seander/bithacks.html#InterleaveBMN
  Ref X = _LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
  X = _Orlshl(OpSize::i32Bit, X, X, 4);
  X = _And(OpSize::i32Bit, X, Constant(0x0f0f0f0f));
  X = _Orlshl(OpSize::i32Bit, X, X, 2);
  X = _And(OpSize::i32Bit, X, Constant(0x33333333));
  X = _Orlshl(OpSize::i32Bit, X, X, 1);
  X = _And(OpSize::i32Bit, X, Constant(0x55555555));
  X = _Orlshl(OpSize::i32Bit, X, X, 1);

  // The above sequence sets valid to 11 and empty to 00, so invert to finalize.
  static_assert(static_cast<uint8_t>(FPState::X87Tag::Valid) == 0b00);
  static_assert(static_cast<uint8_t>(FPState::X87Tag::Empty) == 0b11);
  return _Xor(OpSize::i32Bit, X, Constant(0xffff));
}

void OpDispatchBuilder::X87FNSTENV(OpcodeArgs) {


  // 14 bytes for 16bit
  // 2 Bytes : FCW
  // 2 Bytes : FSW
  // 2 bytes : FTW
  // 2 bytes : Instruction offset
  // 2 bytes : Instruction CS selector
  // 2 bytes : Data offset
  // 2 bytes : Data selector

  // 28 bytes for 32bit
  // 4 bytes : FCW
  // 4 bytes : FSW
  // 4 bytes : FTW
  // 4 bytes : Instruction pointer
  // 2 bytes : Instruction pointer selector
  // 2 bytes : Opcode
  // 4 bytes : data pointer offset
  // 4 bytes : data pointer selector

  // Before we store anything we need to sync our stack and cached condition flags.
  FlushX87FlagCache(false);
  _SyncStackToSlow();

  const auto Size = OpSizeFromSrc(Op);
  Ref Mem = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.LoadData = false});
  Mem = AppendSegmentOffset(Mem, Op->Flags);

  {
    Ref FCW = GetCachedFCW(*this);
    if (FCW && Size == OpSize::i32Bit) {
      uint32_t KnownZero = 0;
      uint32_t KnownOne = 0;
      ComputeKnownBits32(ViewIR(), FCW, KnownZero, KnownOne);
      if ((KnownZero & 0xFFFF'0000U) != 0xFFFF'0000U) {
        FCW = _Bfe(OpSize::i32Bit, 16, 0, FCW);
      }
    }
    if (!FCW) {
      FCW = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
    }
    _StoreMemGPR(Size, Mem, FCW, Size);
  }

  { _StoreMemGPR(Size, ReconstructFSW_Helper(), Mem, Constant(IR::OpSizeToSize(Size) * 1), Size, MemOffsetType::SXTX, 1); }

  {
    // FTW
    _StoreMemGPR(Size, GetX87FTW_Helper(), Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction Offset
    auto FIP = _LoadContextGPR(OpSize::i64Bit, offsetof(FEXCore::Core::CPUState, FIP));
    _StoreMemGPR(Size, FIP, Mem, Constant(IR::OpSizeToSize(Size) * 3), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction CS selector (+ Opcode), Data pointer offset, and Data pointer selector are all 0.
    // For 32-bit env, emit three 32-bit zero stores so the pair pass folds FIP+0 and 0+0 into two stp ops.
    // For 16-bit env (no 16-bit stp on ARM64), coalesce the first two 16-bit zeros into one 32-bit store.
    if (Size == OpSize::i16Bit) {
      _StoreMemGPR(OpSize::i32Bit, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 4), Size, MemOffsetType::SXTX, 1);
      _StoreMemGPR(OpSize::i16Bit, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 6), Size, MemOffsetType::SXTX, 1);
    } else {
      _StoreMemGPR(Size, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 4), Size, MemOffsetType::SXTX, 1);
      _StoreMemGPR(Size, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 5), Size, MemOffsetType::SXTX, 1);
      _StoreMemGPR(Size, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 6), Size, MemOffsetType::SXTX, 1);
    }
  }
}

Ref OpDispatchBuilder::ReconstructX87StateFromFSW_Helper(Ref FSW) {
  static_assert(FEXCore::X86State::X87FLAG_C1_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 1);
  static_assert(FEXCore::X86State::X87FLAG_C2_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 2);
  static_assert(FEXCore::X86State::X87FLAG_TOP_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 3);
  static_assert((ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC) % 4) == 0);

  auto Top = _Bfe(OpSize::i32Bit, 3, 11, FSW);

  // Unpack C0/C1/C2 (FSW[10:8]) into bytes 0..2 and TOP into byte 3 in one 32-bit store.
  // Multiplying 3-bit B = (b2<<2)|(b1<<1)|b0 by 0x4081 (1 + 2^7 + 2^14) places b0 at bit 0,
  // b1 at bit 8, and b2 at bit 16 with zero carries between bytes.
  X87FlagCache.CachedMask &= static_cast<uint8_t>(~0b0111);
  X87FlagCache.DirtyMask &= static_cast<uint8_t>(~0b0111);
  X87FlagCache.ConstZeroMask &= static_cast<uint8_t>(~0b0111);
  X87FlagCache.Value[0] = nullptr;
  X87FlagCache.Value[1] = nullptr;
  X87FlagCache.Value[2] = nullptr;

  Ref C012 = _Bfe(OpSize::i32Bit, 3, 8, FSW);
  Ref Scattered = _And(OpSize::i32Bit, _Mul(OpSize::i32Bit, C012, Constant(0x4081U)), Constant(0x0101'0101U));
  Ref Packed = _Orlshl(OpSize::i32Bit, Scattered, Top, 24);
  _StoreContextGPR(OpSize::i32Bit, Packed, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC));

  auto C3 = _Bfe(OpSize::i32Bit, 1, 14, FSW);
  auto IE = _Bfe(OpSize::i32Bit, 1, 0, FSW);

  SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(C3);
  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(IE);
  return Top;
}

void OpDispatchBuilder::SetX87ControlWord(Ref NewFCW) {
  if (ReducedPrecisionMode) {
    const auto CurrentIR = ViewIR();
    const auto NewKnownRC = GetKnownFCWRoundingMode(CurrentIR, NewFCW);

    Ref Change1 = nullptr;
    bool AllBetweenSafe = true;
    FindPendingRoundingChange(*this, Change1, AllBetweenSafe);

    if (Change1 != nullptr && AllBetweenSafe) {
      const auto* Change1Op = CurrentIR.GetOp<IROp_SetRoundingMode>(Change1);
      Ref Change1Mode = CurrentIR.GetNode(Change1Op->RoundMode);
      const auto Change1KnownRC = GetKnownRoundingModeArg(CurrentIR, Change1Mode);

      Ref PrevFCW = FindActiveFCWBefore(CurrentIR, Change1);
      const auto PrevKnownRC = FindActiveKnownRMBefore(CurrentIR, Change1, PrevFCW);
      const bool RestoresPrevRM = (PrevFCW != nullptr && SameFCWRoundingMode(CurrentIR, NewFCW, PrevFCW)) ||
                                  (NewKnownRC.has_value() && PrevKnownRC.has_value() && *NewKnownRC == *PrevKnownRC);

      // Rewrite a rounding-mode bracket when either NewFCW restores the pre-bracket mode (eliminating
      // both SetRoundingMode ops) or Change1's rounding mode is statically known (replacing the 4-way
      // Float_F64ToIWithMode branch with a direct frintn/m/p/z or 0 insns for RZ->fcvtzs).
      if (RestoresPrevRM || Change1KnownRC.has_value()) {
        Ref Cursor = GetWriteCursor();
        RewriteBracketHostRoundings(*this, Change1, Change1Mode, Change1KnownRC, Cursor);
        SetWriteCursor(Cursor);
        if (GetWriteCursor() == Change1) {
          SetWriteCursorBefore(Change1);
        }
        Remove(Change1);
        if (!RestoresPrevRM) {
          Ref RoundingMode = NewKnownRC.has_value() ? Ref(_InlineConstant(*NewKnownRC)) : _Bfe(OpSize::i32Bit, 2, 10, NewFCW);
          _SetRoundingMode(RoundingMode, false, RoundingMode);
        }
        _StoreContextGPR(OpSize::i16Bit, NewFCW, offsetof(FEXCore::Core::CPUState, FCW));
        return;
      }
    }

    if (Change1 != nullptr) {
      // Skip a redundant SetRoundingMode when an in-block SetRoundingMode already established the same RC.
      const auto* Change1Op = CurrentIR.GetOp<IROp_SetRoundingMode>(Change1);
      const auto Change1KnownRC = GetKnownRoundingModeArg(CurrentIR, CurrentIR.GetNode(Change1Op->RoundMode));
      Ref CurFCW = GetCachedFCW(*this);
      const bool MatchesActiveRM = (NewKnownRC.has_value() && Change1KnownRC.has_value() && *NewKnownRC == *Change1KnownRC) ||
                                   (CurFCW != nullptr && SameFCWRoundingMode(CurrentIR, NewFCW, CurFCW));
      if (MatchesActiveRM) {
        _StoreContextGPR(OpSize::i16Bit, NewFCW, offsetof(FEXCore::Core::CPUState, FCW));
        return;
      }
    }

    // ignore the rounding precision, we're always 64-bit in F64.
    // extract rounding mode (bits [11:10]; bit 12 is x87 Infinity Control, not FTZ).
    Ref roundingMode = NewKnownRC.has_value() ? Ref(_InlineConstant(*NewKnownRC)) : _Bfe(OpSize::i32Bit, 2, 10, NewFCW);
    _SetRoundingMode(roundingMode, false, roundingMode);
  }
  _StoreContextGPR(OpSize::i16Bit, NewFCW, offsetof(FEXCore::Core::CPUState, FCW));
}

void OpDispatchBuilder::X87LDENV(OpcodeArgs) {
  _StackForceSlow();

  const auto Size = OpSizeFromSrc(Op);
  Ref Mem = MakeSegmentAddress(Op, Op->Src[0]);

  // Load all words that this uses first, so that nothing has changed if a load faults.
  auto NewFCW = _LoadMemGPR(OpSize::i16Bit, Mem, OpSize::i16Bit);
  auto NewFSW = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size)), Size, MemOffsetType::SXTX, 1);
  auto NewFTW = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1);

  SetX87ControlWord(NewFCW);

  ReconstructX87StateFromFSW_Helper(NewFSW);
  SetX87FTW(NewFTW);
}

void OpDispatchBuilder::X87FNSAVE(OpcodeArgs) {
  LeaveBlockAtOnce();
  FlushX87FlagCache(false);
  Ref Top = _SyncStackToSlow();

  // 14 bytes for 16bit
  // 2 Bytes : FCW
  // 2 Bytes : FSW
  // 2 bytes : FTW
  // 2 bytes : Instruction offset
  // 2 bytes : Instruction CS selector
  // 2 bytes : Data offset
  // 2 bytes : Data selector

  // 28 bytes for 32bit
  // 4 bytes : FCW
  // 4 bytes : FSW
  // 4 bytes : FTW
  // 4 bytes : Instruction pointer
  // 2 bytes : instruction pointer selector
  // 2 bytes : Opcode
  // 4 bytes : data pointer offset
  // 4 bytes : data pointer selector
  const auto Size = OpSizeFromDst(Op);
  Ref Mem = MakeSegmentAddress(Op, Op->Dest);
  {
    Ref FCW = GetCachedFCW(*this);
    if (FCW && Size == OpSize::i32Bit) {
      uint32_t KnownZero = 0;
      uint32_t KnownOne = 0;
      ComputeKnownBits32(ViewIR(), FCW, KnownZero, KnownOne);
      if ((KnownZero & 0xFFFF'0000U) != 0xFFFF'0000U) {
        FCW = _Bfe(OpSize::i32Bit, 16, 0, FCW);
      }
    }
    if (!FCW) {
      FCW = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
    }
    _StoreMemGPR(Size, Mem, FCW, Size);
  }

  { _StoreMemGPR(Size, ReconstructFSW_Helper(Top), Mem, Constant(IR::OpSizeToSize(Size) * 1), Size, MemOffsetType::SXTX, 1); }

  {
    // FTW
    _StoreMemGPR(Size, GetX87FTW_Helper(), Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction Offset
    auto FIP = _LoadContextGPR(OpSize::i64Bit, offsetof(FEXCore::Core::CPUState, FIP));
    _StoreMemGPR(Size, FIP, Mem, Constant(IR::OpSizeToSize(Size) * 3), Size, MemOffsetType::SXTX, 1);
  }

  {
    // Instruction CS selector (+ Opcode), Data pointer offset, and Data pointer selector are all 0.
    // For 32-bit env, emit three 32-bit zero stores so the pair pass folds FIP+0 and 0+0 into two stp ops.
    // For 16-bit env (no 16-bit stp on ARM64), coalesce the first two 16-bit zeros into one 32-bit store.
    if (Size == OpSize::i16Bit) {
      _StoreMemGPR(OpSize::i32Bit, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 4), Size, MemOffsetType::SXTX, 1);
      _StoreMemGPR(OpSize::i16Bit, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 6), Size, MemOffsetType::SXTX, 1);
    } else {
      _StoreMemGPR(Size, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 4), Size, MemOffsetType::SXTX, 1);
      _StoreMemGPR(Size, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 5), Size, MemOffsetType::SXTX, 1);
      _StoreMemGPR(Size, _InlineConstant(0), Mem, Constant(IR::OpSizeToSize(Size) * 6), Size, MemOffsetType::SXTX, 1);
    }
  }

  auto SevenConst = Constant(7);
  const auto LoadSize = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  for (int i = 0; i < 7; ++i) {
    Ref data = _LoadContextFPRIndexed(Top, LoadSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
    if (ReducedPrecisionMode) {
      data = _F80CVTTo(data, OpSize::i64Bit);
    }
    _StoreMemFPR(OpSize::i128Bit, data, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * i)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Top = _And(OpSize::i32Bit, Add(OpSize::i32Bit, Top, 1), SevenConst);
  }

  // The final st(7) needs a bit of special handling here
  Ref data = _LoadContextFPRIndexed(Top, LoadSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
  if (ReducedPrecisionMode) {
    data = _F80CVTTo(data, OpSize::i64Bit);
  }
  // ST7 broken in to two parts
  // Lower 64bits [63:0]
  // upper 16 bits [79:64]
  _StoreMemFPR(OpSize::i64Bit, data, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (7 * 10)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  auto topBytes = _VDupElement(OpSize::i128Bit, OpSize::i16Bit, data, 4);
  _StoreMemFPR(OpSize::i16Bit, topBytes, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (7 * 10) + 8), OpSize::i8Bit, MemOffsetType::SXTX, 1);

  // reset to default
  FNINIT(Op);
}

void OpDispatchBuilder::X87FRSTOR(OpcodeArgs) {
  _StackForceSlow();
  const auto Size = OpSizeFromSrc(Op);
  Ref Mem = MakeSegmentAddress(Op, Op->Src[0]);

  auto NewFCW = _LoadMemGPR(OpSize::i16Bit, Mem, OpSize::i16Bit);
  SetX87ControlWord(NewFCW);

  auto NewFSW = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 1), Size, MemOffsetType::SXTX, 1);
  Ref Top = ReconstructX87StateFromFSW_Helper(NewFSW);
  {
    // FTW
    SetX87FTW(_LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 2), Size, MemOffsetType::SXTX, 1));
  }

  {
    // FIP
    auto FIP = _LoadMemGPR(Size, Mem, Constant(IR::OpSizeToSize(Size) * 3), Size, MemOffsetType::SXTX, 1);
    _StoreContextGPR(OpSize::i64Bit, FIP, offsetof(FEXCore::Core::CPUState, FIP));
  }

  auto SevenConst = Constant(7);
  Ref Mask {};
  if (!ReducedPrecisionMode) {
    auto low = Constant(~0ULL);
    auto high = Constant(0xFFFF);
    Mask = _VLoadTwoGPRs(low, high);
  }
  const auto StoreSize = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  for (int i = 0; i < 7; ++i) {
    Ref Reg = _LoadMemFPR(OpSize::i128Bit, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * i)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    if (ReducedPrecisionMode) {
      // _F80CVT only reads bits [79:0], so masking bits [127:80] is redundant in reduced-precision mode.
      Reg = _F80CVT(OpSize::i64Bit, Reg);
    } else {
      // Mask off the top bits
      Reg = _VAnd(OpSize::i128Bit, Reg, Mask);
    }
    _StoreContextFPRIndexed(Reg, Top, StoreSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));

    Top = _And(OpSize::i32Bit, Add(OpSize::i32Bit, Top, 1), SevenConst);
  }

  // The final st(7) needs a bit of special handling here
  // ST7 broken in to two parts
  // Lower 64bits [63:0]
  // upper 16 bits [79:64]
  Ref Reg = _LoadMemFPR(OpSize::i64Bit, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * 7)), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  Ref RegHigh = _LoadMemFPR(OpSize::i16Bit, Mem, Constant((IR::OpSizeToSize(Size) * 7) + (10 * 7) + 8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
  Reg = _VInsElement(OpSize::i128Bit, OpSize::i16Bit, 4, 0, Reg, RegHigh);
  if (ReducedPrecisionMode) {
    Reg = _F80CVT(OpSize::i64Bit, Reg); // Convert to double precision
  }
  _StoreContextFPRIndexed(Reg, Top, StoreSize, MMBaseOffset(), IR::OpSizeToSize(OpSize::i128Bit));
}

// Load / Store Control Word
void OpDispatchBuilder::X87FSTCW(OpcodeArgs) {
  Ref FCW = GetCachedFCW(*this);
  if (!FCW) {
    FCW = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
  }
  StoreResultGPR(Op, FCW);
}

void OpDispatchBuilder::X87FLDCW(OpcodeArgs) {
  // The virtual x87 stack can stay in registers: its values are already rounded, and the stack pass lowers every
  // operation in place, so each one reads the control word that is current at its position in the block.
  // Values that were popped aren't written back, here as anywhere else. A CPU keeps them in the empty register, where MMX instructions
  // can read them. Getting that right would take a store for each pop.
  Ref NewFCW = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
  if (!(Op->Flags & (X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE))) {
    if (Ref Forwarded = TryForwardLoadedFCW(*this, NewFCW)) {
      if (GetWriteCursor() == NewFCW) {
        SetWriteCursorBefore(NewFCW);
      }
      Remove(NewFCW);
      NewFCW = Forwarded;
    }
  }
  SetX87ControlWord(NewFCW);
}

void OpDispatchBuilder::FXCH(OpcodeArgs) {
  uint8_t Offset = Op->OP & 7;
  // fxch st0, st0 is for us essentially a nop
  if (Offset != 0) {
    _F80StackXchange(Offset);
  }
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FYL2X(OpcodeArgs, bool IsFYL2XP1) {
  if (IsFYL2XP1) {
    _F80FYL2XP1Stack();
  } else {
    _F80FYL2XStack();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FCOMI(OpcodeArgs, IR::OpSize Width, bool Integer, OpDispatchBuilder::FCOMIFlags WhichFlags, bool PopTwice) {
  Ref arg {};
  Ref b {};

  Ref Res {};
  bool IEWasZero = false;
  if (Op->Src[0].IsNone()) {
    // Implicit arg
    IEWasZero = IsX87IEKnownZeroInBlock(*this, ReducedPrecisionMode);
    uint8_t Offset = Op->OP & 7;
    Res = _F80CmpStack(Offset);
  } else {
    if (Width == OpSize::i16Bit || Width == OpSize::i32Bit || Width == OpSize::i64Bit) {
      // Memory arg
      if (Integer) {
        arg = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
        b = _F80CVTToInt(arg, Width);
      } else {
        arg = LoadSourceFPR(Op, Op->Src[0], Op->Flags);
        b = _F80CVTTo(arg, Width);
      }
    } else {
      FEX_UNREACHABLE;
    }
    IEWasZero = IsX87IEKnownZeroInBlock(*this, ReducedPrecisionMode);
    Res = _F80CmpValue(b);
  }

  Ref HostFlag_Unordered = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_UNORDERED, Res);

  if (WhichFlags == FCOMIFlags::FLAGS_X87) {
    // EmitF80Cmp and OpHandlers<OP_F80CMP> already set LT and EQ on unordered,
    // so the extracted bits directly yield C0, C2, and C3.
    Ref HostFlag_CF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_LT, Res);
    Ref HostFlag_ZF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_EQ, Res);
    SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(HostFlag_CF);
    SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
    SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(HostFlag_Unordered);
    SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(HostFlag_ZF);
  } else {
    // Res packs bits: [0]=CF, [1]=ZF, [2]=0 (SF), [3]=Unordered (PF), [63:4]=0.
    // Inverting bit 0 matches the CFInverted ABI directly: [0]=!CF, [1]=ZF, [2]=0, [63]=0.
    static_assert(FCMP_FLAG_LT == 0);
    static_assert(FCMP_FLAG_EQ == 1);
    static_assert(FCMP_FLAG_UNORDERED == 3);
    HandleNZCVWrite();
    Ref Inv = _Xor(OpSize::i32Bit, Res, _InlineConstant(1));
    if (CTX->HostFeatures.SupportsFlagM) {
      _RmifNZCV(Inv, 63, 0b1111 /* NZCV */);
    } else {
      SetNZCV(_Lshl(OpSize::i32Bit, Inv, Constant(29)));
    }
    CFInverted = true;

    if (APFLG()) {
      SetAPFLGBits(HostFlag_Unordered, Constant(0));
    } else {
      // PF is stored inverted, so invert from the host flag.
      auto PF = _Xor(OpSize::i32Bit, HostFlag_Unordered, Constant(1));
      SetRFLAG<FEXCore::X86State::RFLAG_PF_RAW_LOC>(PF);
      SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(Constant(0));
    }
  }

  // Set Invalid Operation flag when unordered (NaN comparison)
  // The x87 exception flags are sticky. Preserve earlier result unless IE is known 0.
  if (IEWasZero) {
    SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(HostFlag_Unordered);
  } else {
    SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(_Or(OpSize::i32Bit, GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC), HostFlag_Unordered));
  }

  if (WhichFlags == FCOMIFlags::FLAGS_RFLAGS) {
    // SetRFLAG(X87FLAG_IE_LOC) drops FloatCompareFlags even though NZCV/PF/AF hold the exact
    // float-compare invariant (PF == (ZF && CF), SF=OF=AF=0, CFInverted=true).
    FloatCompareFlags = true;
  }

  if (PopTwice) {
    _PopStackDestroy();
    _PopStackDestroy();
  } else if ((Op->TableInfo->Flags & X86Tables::InstFlags::FLAGS_POP) != 0) {
    _PopStackDestroy();
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::FTST(OpcodeArgs) {
  const bool IEWasZero = IsX87IEKnownZeroInBlock(*this, ReducedPrecisionMode);
  Ref Res = _F80StackTest(0);

  Ref HostFlag_CF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_LT, Res);
  Ref HostFlag_ZF = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_EQ, Res);
  Ref HostFlag_Unordered = _Bfe(OpSize::i32Bit, 1, FCMP_FLAG_UNORDERED, Res);

  SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(HostFlag_CF);
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
  SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(HostFlag_Unordered);
  SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(HostFlag_ZF);

  // Set Invalid Operation flag when unordered (NaN comparison)
  // The x87 exception flags are sticky. Preserve earlier result unless IE is known 0.
  if (IEWasZero) {
    SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(HostFlag_Unordered);
  } else {
    SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(_Or(OpSize::i32Bit, GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC), HostFlag_Unordered));
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87OpHelper(OpcodeArgs, FEXCore::IR::IROps IROp, bool ZeroC2) {
  if (ReducedPrecisionMode && IROp == OP_F80ROUNDSTACK && IsX87Slot0KnownValidInBlock(*this)) {
    // Expose FRNDINT's host rounding op directly in IR when inside an open FLDCW bracket
    // (either with a known rounding mode or a saved pre-bracket FCW) so the closing FLDCW
    // can specialize it to a direct frintn/m/p/z and eliminate both FPCR updates.
    Ref Change1 = nullptr;
    bool AllBetweenSafe = true;
    FindPendingRoundingChange(*this, Change1, AllBetweenSafe);
    if (Change1 != nullptr && AllBetweenSafe) {
      const auto CurrentIR = ViewIR();
      const auto* Change1Op = CurrentIR.GetOp<IROp_SetRoundingMode>(Change1);
      const bool HasKnownRC = GetKnownRoundingModeArg(CurrentIR, CurrentIR.GetNode(Change1Op->RoundMode)).has_value();
      if (HasKnownRC || FindActiveFCWBefore(CurrentIR, Change1) != nullptr) {
        Ref Val = _ReadStackValue(0);
        Ref Rounded = _Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, Val, RoundMode::Host);
        _PopStackDestroy();
        _PushStack(Rounded, Invalid(), OpSize::iInvalid);
        if (ZeroC2) {
          SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(Constant(0));
        }
        StoreX87FIP(Op);
        return;
      }
    }
  }
  if (IROp == OP_F80FPREMSTACK || IROp == OP_F80FPREM1STACK) {
    // FPREM/FPREM1 helpers write C0/C1/C3 directly to CpuState::flags.
    FlushX87FlagCache(true);
  }
  DeriveOp(Result, IROp, _F80SCALEStack());
  if (ZeroC2) {
    SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(Constant(0));
  }
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87ModifySTP(OpcodeArgs, bool Inc) {
  if (Inc) {
    _IncStackTop();
  } else {
    _DecStackTop();
  }

  // C1 set to 0
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
  StoreX87FIP(Op);
}

// Operations dealing with loading and storing environment pieces

// Reconstruct as a constant the Status Word of the FPU.
// We only track stack top and each of the code conditions (C flags)
// Top is 3 bits at bit 11.
// C0 is 1 bit at bit 8.
// C1 is 1 bit at bit 9.
// C2 is 1 bit at bit 10.
// C3 is 1 bit at bit 14.
// Optionally we can pass a pre calculated value for Top, otherwise we calculate it
// during the function runtime.
Ref OpDispatchBuilder::ReconstructFSW_Helper(Ref T) {
  auto Top = T ? T : GetX87Top();
  const bool HasC0 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C0_LOC);
  const bool HasC1 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C1_LOC);
  const bool HasC2 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C2_LOC);
  const bool HasC3 = !IsX87FlagKnownZero(FEXCore::X86State::X87FLAG_C3_LOC);
  const bool HasIE = !IsX87IEKnownZeroInBlock(*this, ReducedPrecisionMode);

  const auto CurrentIR = ViewIR();
  uint64_t ConstTopVal {};
  const bool HasConstTop = TryGetConstValue(CurrentIR, WrapNode(Top), ConstTopVal);
  const uint64_t ShiftedConstTop = (ConstTopVal & 7ULL) << 11;

  // When all C0..C3 are known zero (e.g. after fninit), no subsequent OR chain exists,
  // so fold IE | (Top << 11) directly into one shifted OR (or just Top << 11 / constant).
  if (!HasC0 && !HasC1 && !HasC2 && !HasC3) {
    if (!HasIE) {
      return HasConstTop ? Constant(ShiftedConstTop) : _Lshl(OpSize::i64Bit, Top, Constant(11));
    }
    auto IE = GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC);
    if (HasConstTop) {
      return ShiftedConstTop == 0 ? IE : _Or(OpSize::i64Bit, IE, Constant(ShiftedConstTop));
    }
    return _Orlshl(OpSize::i64Bit, IE, Top, 11);
  }

  // Otherwise start from Top << 11 (or nullptr when Top is statically 0 so the first flag
  // shift initializes FSW directly without materializing a zero register) and merge IE at the
  // end so the uncached IE load overlaps with the C0..C3 shift-OR chain.
  Ref FSW = HasConstTop ? (ShiftedConstTop == 0 ? nullptr : Constant(ShiftedConstTop)) : _Lshl(OpSize::i64Bit, Top, Constant(11));

  auto MergeShifted = [&](Ref Val, uint8_t Shift) {
    if (!FSW) {
      FSW = _Lshl(OpSize::i64Bit, Val, Constant(Shift));
    } else {
      FSW = _Orlshl(OpSize::i64Bit, FSW, Val, Shift);
    }
  };

  // We must construct the FSW from our various bits (skipping C0..C3 known to be zero)
  if (HasC0) {
    auto C0 = GetRFLAG(FEXCore::X86State::X87FLAG_C0_LOC);
    MergeShifted(C0, 8);
  }

  if (HasC1) {
    auto C1 = GetRFLAG(FEXCore::X86State::X87FLAG_C1_LOC);
    MergeShifted(C1, 9);
  }

  if (HasC2) {
    auto C2 = GetRFLAG(FEXCore::X86State::X87FLAG_C2_LOC);
    MergeShifted(C2, 10);
  }

  if (HasC3) {
    auto C3 = GetRFLAG(FEXCore::X86State::X87FLAG_C3_LOC);
    MergeShifted(C3, 14);
  }

  if (HasIE) {
    auto IE = GetRFLAG(FEXCore::X86State::X87FLAG_IE_LOC);
    FSW = _Or(OpSize::i64Bit, FSW, IE);
  }

  return FSW;
}

// Store Status Word
// There's no load Status Word instruction but you can load it through frstor
// or fldenv.
void OpDispatchBuilder::X87FNSTSW(OpcodeArgs, bool DestRAX) {
  if (DestRAX) {
    const auto KnownTop = GetKnownX87TopInBlock(*this);
    Ref TopValue = KnownTop.has_value() ? Constant(*KnownTop) : _ReadStackTop();
    Ref StatusWord = ReconstructFSW_Helper(TopValue);
    StoreGPRRegister(X86State::REG_RAX, StatusWord, OpSize::i16Bit);
  } else {
    // Memory-destination fnstsw can fault on an SMC-protected page and trigger
    // LeaveBlock (especially when another store follows in the same block), so
    // materialize dirty x87 condition flags and the virtual stack before storing.
    FlushX87FlagCache(false);
    const auto KnownTop = GetKnownX87TopInBlock(*this);
    Ref TopValue = _SyncStackToSlow();
    Ref StatusWord = ReconstructFSW_Helper(KnownTop.has_value() ? Constant(*KnownTop) : TopValue);
    StoreResultGPR(Op, StatusWord);
  }
}

void OpDispatchBuilder::FNCLEX(OpcodeArgs) {
  if (IsX87IEKnownZeroInBlock(*this, ReducedPrecisionMode)) {
    return;
  }
  // Clear the exception flag bit
  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(_InlineConstant(0));
}

void OpDispatchBuilder::FNINIT(OpcodeArgs) {
  _SyncStackToSlow(); // Invalidate x87 register caches

  auto Zero = Constant(0);

  if (ReducedPrecisionMode) {
    _SetRoundingMode(Zero, false, Zero);
  }

  // Init FCW to 0x037F
  auto NewFCW = Constant(0x037F);
  _StoreContextGPR(OpSize::i16Bit, NewFCW, offsetof(FEXCore::Core::CPUState, FCW));

  static_assert(FEXCore::X86State::X87FLAG_C1_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 1);
  static_assert(FEXCore::X86State::X87FLAG_C2_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 2);
  static_assert(FEXCore::X86State::X87FLAG_TOP_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 3);
  static_assert(FEXCore::X86State::X87FLAG_C3_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 6);
  static_assert(FEXCore::X86State::X87FLAG_B_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 7);
  static_assert((ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC) % 8) == 0);

  // Clear C0, C1, C2, TOP, C3, and B in one aligned 64-bit zero store, and keep
  // C0..C3 cached as clean constant zeros for any subsequent same-block reads.
  _StoreContextGPR(OpSize::i64Bit, _InlineConstant(0), ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC));
  X87FlagCache.CachedMask = 0x0F;
  X87FlagCache.DirtyMask = 0;
  X87FlagCache.ConstZeroMask = 0x0F;
  X87FlagCache.Value.fill(Zero);

  // Tags all get marked as invalid
  _StoreContextGPR(OpSize::i8Bit, _InlineConstant(0), offsetof(FEXCore::Core::CPUState, AbridgedFTW));

  // Reinits the simulated stack
  _InitStack();

  SetRFLAG<FEXCore::X86State::X87FLAG_IE_LOC>(_InlineConstant(0));

  // fninit resets the FIP.
  _StoreContextGPR(OpSize::i64Bit, _InlineConstant(0), offsetof(FEXCore::Core::CPUState, FIP));
}

void OpDispatchBuilder::X87FFREE(OpcodeArgs) {
  _InvalidateStack(Op->OP & 7);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87EMMS(OpcodeArgs) {
  // Tags all get set to 0b11
  _InvalidateStack(0xff);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FCMOV(OpcodeArgs) {
  const uint8_t SrcOffset = Op->OP & 7;
  if (SrcOffset == 0) {
    // fcmovcc st0, st0 never modifies st0, TOP, tags, or condition flags.
    StoreX87FIP(Op);
    return;
  }

  uint16_t Opcode = Op->OP & 0b1111'1111'1000;
  uint8_t CC = 0;

  switch (Opcode) {
  case 0x3'C0:
    CC = 0x3; // JNC
    break;
  case 0x2'C0:
    CC = 0x2; // JC
    break;
  case 0x2'C8:
    CC = 0x4; // JE
    break;
  case 0x3'C8:
    CC = 0x5; // JNE
    break;
  case 0x2'D0:
    CC = 0x6; // JNA
    break;
  case 0x3'D0:
    CC = 0x7; // JA
    break;
  case 0x2'D8:
    CC = 0xA; // JP
    break;
  case 0x3'D8:
    CC = 0xB; // JNP
    break;
  default: LOGMAN_MSG_A_FMT("Unhandled FCMOV op: 0x{:x}", Opcode); break;
  }

  const bool IsParityCC = (CC == 0xA || CC == 0xB);
  if (IsParityCC && FloatCompareFlags) {
    // Float compares (FCOMI/FUCOMI/UCOMIS*/COMIS*) set PF == (ZF && CF), so JP/JNP can be
    // evaluated directly from host Z/C without reading PF or materializing a parity tree.
    // X87StackOptimization folds this 2-select mask into two scalar FCSELs (and narrows to f32
    // when both stack operands are exact f32 values).
    CalculateDeferredFlags(true);
    const CondClass CondCF = CFInverted ? CondClass::ULT : CondClass::UGE;
    Ref AllOnes = _InlineConstant(~0ULL);
    Ref Zero = _InlineConstant(0);
    Ref Mask {};
    if (CC == 0xA) {
      Ref CFMask = _NZCVSelect(OpSize::i64Bit, CondCF, AllOnes, Zero);
      Mask = _NZCVSelect(OpSize::i64Bit, CondClass::EQ, CFMask, Zero);
    } else {
      Ref NCFMask = _NZCVSelect(OpSize::i64Bit, CondCF, Zero, AllOnes);
      Mask = _NZCVSelect(OpSize::i64Bit, CondClass::EQ, NCFMask, AllOnes);
    }
    Ref VecCond = _VDupFromGPR(OpSize::i128Bit, OpSize::i64Bit, Mask);
    _F80VBSLStack(OpSize::i128Bit, VecCond, SrcOffset, 0);
    StoreX87FIP(Op);
    return;
  }

  // Only JP/JNP inspect PF; the other FCMOV conditions only read CF/ZF.
  CalculateDeferredFlags(!IsParityCC);

  Ref VecCond = _VDupFromGPR(OpSize::i128Bit, OpSize::i64Bit, SelectCC0All1(CC));
  _F80VBSLStack(OpSize::i128Bit, VecCond, SrcOffset, 0);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FXAM(OpcodeArgs) {
  auto a = _ReadStackValue(0);
  Ref Value = ReducedPrecisionMode ? _VExtractToGPR(OpSize::i64Bit, OpSize::i64Bit, a, 0) : _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, a, 1);

  // Extract the sign bit, which goes in C1
  Ref Result = ReducedPrecisionMode ? _Bfe(OpSize::i64Bit, 1, 63, Value) : _Bfe(OpSize::i64Bit, 1, 15, Value);
  SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Result);

  // Set C3, C2, C0 directly from the SDM FXAM class table:
  // +----------------------+----+----+----+
  // | Class                | C3 | C2 | C0 |
  // +----------------------+----+----+----+
  // | Unsupported          | 0  | 0  | 0  |
  // | NaN                  | 0  | 0  | 1  |
  // | Normal finite number | 0  | 1  | 0  |
  // | Infinity             | 0  | 1  | 1  |
  // | Zero                 | 1  | 0  | 0  |
  // | Empty                | 1  | 0  | 1  |
  // | Denormal number      | 1  | 1  | 0  |
  // +----------------------+----+----+----+
  Ref C0NoEmpty {};
  Ref C2IfValid {};
  Ref C3NoEmpty {};

  if (ReducedPrecisionMode) {
    // 64-bit floats cannot represent x87 denormals or unsupported encodings.
    // With NoSignBit = Value[62:0] (non-negative in signed 64-bit) and ExpMask = 0x7FF0_0000_0000_0000:
    //   Zero:   NoSignBit == 0              -> C3=1, C2=0, C0=0
    //   Normal: 0 < NoSignBit < ExpMask     -> C3=0, C2=1, C0=0
    //   Inf:    NoSignBit == ExpMask        -> C3=0, C2=1, C0=1
    //   NaN:    NoSignBit > ExpMask         -> C3=0, C2=0, C0=1
    SaveNZCV();
    constexpr uint64_t ExponentMask = 0x7FF0'0000'0000'0000ULL;
    Ref NoSignBit = _Bfe(OpSize::i64Bit, 63, 0, Value);
    _SubNZCV(OpSize::i64Bit, NoSignBit, Constant(ExponentMask));
    C0NoEmpty = _NZCVSelect01(CondClass::UGE);
    // If NoSignBit <= ExpMask, compare against 0; otherwise (NaN) force N=1,Z=0,V=0 so EQ=0 and SGT=0.
    _CondSubNZCV(OpSize::i64Bit, NoSignBit, _InlineConstant(0), CondClass::ULE, 0x8 /* Nzcv */);
    C3NoEmpty = _NZCVSelect01(CondClass::EQ);
    C2IfValid = _NZCVSelect01(CondClass::SGT);
  } else {
    // 80-bit extended precision:
    //   Zero | Denormal       <=> Exp == 0
    //   Inf  | NaN            <=> Exp == 0x7FFF && Mantissa >= (1ULL << 63)
    //   NaN                   <=> Exp == 0x7FFF && Mantissa >  (1ULL << 63)
    //   Inf | Denorm | Normal <=> (Exp == 0 && Mantissa != 0) || (JBit && !NaN)
    SaveNZCV();
    Ref Mantissa = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, a, 0);
    Ref JBit = _Bfe(OpSize::i64Bit, 1, 63, Mantissa);
    // Shifting Value[14:0] into bits [31:17] drops the sign bit and lets Exp == 0x7FFF
    // be tested with a single shifted-immediate CMN (+0x20000 wraps to 0 iff Exp == 0x7FFF).
    Ref ShiftedExp = _Lshl(OpSize::i32Bit, Value, Constant(17));

    _SubNZCV(OpSize::i32Bit, ShiftedExp, _InlineConstant(0));
    C3NoEmpty = _NZCVSelect01(CondClass::EQ);
    // If Exp == 0, compare Mantissa with 0; else force Z=1 so C2PreNaN selects JBit.
    // When Exp == 0 && Mantissa == 0, JBit is 0 so EQ selects 0; when Mantissa != 0, NEQ yields 0 + 1 = 1.
    _CondSubNZCV(OpSize::i64Bit, Mantissa, _InlineConstant(0), CondClass::EQ, 0x4 /* nZcv */);
    Ref C2PreNaN = _NZCVSelectIncrement(OpSize::i64Bit, CondClass::EQ, JBit, _InlineConstant(0));

    _AddNZCV(OpSize::i32Bit, ShiftedExp, Constant(0x20000));
    // If Exp == 0x7FFF, compare Mantissa with (1ULL << 63); else force NZCV=0 (C=0,Z=0 -> UGE=0, ULE=1).
    _CondSubNZCV(OpSize::i64Bit, Mantissa, Constant(1ULL << 63), CondClass::EQ, 0x0 /* nzcv */);
    C0NoEmpty = _NZCVSelect01(CondClass::UGE);
    C2IfValid = _NZCVSelect(OpSize::i64Bit, CondClass::ULE, C2PreNaN, _InlineConstant(0));
  }

  // If st(0) is provably valid in the current block, skip the empty-slot tag check and selects.
  Ref C0 = C0NoEmpty;
  Ref C2 = C2IfValid;
  Ref C3 = C3NoEmpty;
  if (!IsX87Slot0KnownValidInBlock(*this)) {
    // Defer reading the stack valid tag until after the flag comparisons above so
    // NotEmpty does not stay live across peak GPR pressure.
    Ref NotEmpty = _StackValidTag(0);
    _TestNZ(OpSize::i32Bit, NotEmpty, _InlineConstant(1));
    C0 = _NZCVSelectIncrement(OpSize::i64Bit, CondClass::NEQ, C0NoEmpty, _InlineConstant(0));
    C2 = _NZCVSelect(OpSize::i64Bit, CondClass::NEQ, C2IfValid, _InlineConstant(0));
    C3 = _NZCVSelectIncrement(OpSize::i64Bit, CondClass::NEQ, C3NoEmpty, _InlineConstant(0));
  }

  SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(C0);
  SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(C2);
  SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(C3);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87FXTRACT(OpcodeArgs) {
  auto Top = _ReadStackValue(0);

  _PopStackDestroy();
  auto Exp = _F80XTRACT_EXP(Top);
  auto Sig = _F80XTRACT_SIG(Top);
  _PushStack(Exp, Invalid(), OpSize::iInvalid);
  _PushStack(Sig, Invalid(), OpSize::iInvalid);
  StoreX87FIP(Op);
}

void OpDispatchBuilder::X87NOP(OpcodeArgs) {
  StoreX87FIP(Op);
}

} // namespace FEXCore::IR
