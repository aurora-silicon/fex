// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Intra- and cross-block x86-TSO-safe store-to-load forwarding and redundant load elimination
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>

namespace FEXCore::IR {

namespace {

  constexpr size_t MaxSRAGPRs = 16;
  constexpr size_t MaxSRAFPRs = 32;
  constexpr size_t MaxCacheEntries = 16;
  constexpr uint32_t MaxMergePreds = 8;
  constexpr uint32_t MaxCrossBlockBlocks = 4096;
  constexpr int64_t MaxBoundedDisp = 0x40000000LL; // +/- 1 GiB (cannot wrap mod 2^64 across <= 32-byte accesses)

  // Conservative dynamic register headroom caps below ARM64 x64 RA pools (6 dynamic GPRs, 14 dynamic FPRs)
  // so live-range extensions never induce new register allocator spills.
  constexpr uint16_t MaxLiveGPRBudget = 4;
  constexpr uint16_t MaxLiveFPRBudget = 10;
  constexpr uint32_t MaxGPRLiveRangeExt = 64;
  constexpr uint32_t MaxFPRLiveRangeExt = 128;

  enum OpTrait : uint8_t {
    TRAIT_LOAD = 1U << 0,
    TRAIT_STORE = 1U << 1,
    TRAIT_PURE = 1U << 2,
    TRAIT_CACHE_PRESERVING = 1U << 3,
    TRAIT_SRA = 1U << 4,
    TRAIT_DSE_PRESERVING = 1U << 5,
  };

  // Pure-marked ops that still lower to host runtime calls or non-trivial state reads and
  // therefore must conservatively break pending dead-store / ProvenWritable windows.
  constexpr bool IsNonDSEPureOp(IROps Op) {
    switch (Op) {
    case OP_PROCESSORID:
    case OP_F64ATAN:
    case OP_F64FPREM:
    case OP_F64FPREM1:
    case OP_F64SCALE:
    case OP_F64F2XM1:
    case OP_F64FYL2X:
    case OP_F64FYL2XP1:
    case OP_F64TAN:
    case OP_F64SIN:
    case OP_F64COS:
    case OP_READSTACKVALUE:
    case OP_STACKVALIDTAG:
    case OP_F80ADD:
    case OP_F80SUB:
    case OP_F80MUL:
    case OP_F80DIV:
    case OP_F80ATAN:
    case OP_F80SCALE:
    case OP_F80CVT:
    case OP_F80CVTINT:
    case OP_F80CVTTO:
    case OP_F80CVTTOINT:
    case OP_F80ROUND:
    case OP_F80F2XM1:
    case OP_F80TAN:
    case OP_F80SIN:
    case OP_F80COS:
    case OP_F80SQRT:
    case OP_F80XTRACT_EXP:
    case OP_F80XTRACT_SIG:
    case OP_F80STACKTEST:
    case OP_F80CMPSTACK:
    case OP_F80CMP:
    case OP_F80BCDLOAD:
    case OP_F80BCDSTORE:
    case OP_F80FYL2X:
    case OP_F80FYL2XP1: return true;
    default: return false;
    }
  }

  // Side-effecting ops that neither fault, touch guest memory, transfer control, nor invoke
  // host runtime helpers, so an in-block pending store / ProvenWritable window remains unobservable.
  constexpr bool IsDSEPreservingSideEffectOp(IROps Op) {
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_LOADCONTEXTPAIR:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_CONTEXTCLEAR:
    case OP_SPILLREGISTER:
    case OP_APFLGFROMCOMPARE:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_RMWHANDLE:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_ADDWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_SUBWITHFLAGS:
    case OP_CMPPAIRZ:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_FCMP:
    case OP_VSTRINGEQUALANY:
    case OP_VSTRINGRANGES: return true;
    default: return false;
    }
  }

  constexpr bool IsCachePreservingSideEffectOp(IROps Op) {
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_SWITCHJUMP:
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_LOADCONTEXTPAIR:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_CONTEXTCLEAR:
    case OP_SPILLREGISTER:
    case OP_APFLGFROMCOMPARE:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_RMWHANDLE:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_PREFETCH:
    case OP_TELEMETRYSETVALUE:
    case OP_ADDWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_SUBWITHFLAGS:
    case OP_CMPPAIRZ:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_FCMP:
    case OP_F64SINCOS:
    case OP_VSTRINGEQUALANY:
    case OP_VSTRINGRANGES: return true;
    default: return false;
    }
  }

  // Non-cache-preserving ops that execute memory/fence/atomic operations without calling into host
  // runtime handlers that could spill/reload modified SRA registers.
  constexpr bool IsSRAPreservingBarrierOp(IROps Op) {
    switch (Op) {
    case OP_FENCE:
    case OP_CAS:
    case OP_CASPAIR:
    case OP_ATOMICSWAP:
    case OP_ATOMICFETCHADD:
    case OP_ATOMICFETCHSUB:
    case OP_ATOMICFETCHAND:
    case OP_ATOMICFETCHCLR:
    case OP_ATOMICFETCHOR:
    case OP_ATOMICFETCHXOR:
    case OP_ATOMICFETCHNEG:
    case OP_POP:
    case OP_POPTWO:
    case OP_VLOADNONTEMPORAL:
    case OP_VSTORENONTEMPORAL:
    case OP_VSTORENONTEMPORALPAIR: return true;
    default: return false;
    }
  }

  constexpr auto OpTraits = [] {
    std::array<uint8_t, OP_LAST + 1> Ret {};
    for (size_t Op = 0; Op < Ret.size(); ++Op) {
      const auto IROp = IROps(Op);
      const bool HasSE = IR::HasSideEffects_[Op];
      const bool CanFlt = IR::CanFault_[Op];
      const bool CodeChg = IR::CodeMayChange_[Op];
      const bool KeepUn = IR::KeepUnused_[Op];

      if (!HasSE && !CanFlt && !CodeChg && !KeepUn && IR::IRDest[Op] && IROp != OP_INLINECONSTANT && IROp != OP_INLINEENTRYPOINTOFFSET) {
        Ret[Op] |= TRAIT_PURE;
      }

      // Any op that neither faults, modifies code/memory, nor has unknown side effects preserves the cache.
      if (!CanFlt && !CodeChg && (!HasSE || IsCachePreservingSideEffectOp(IROp))) {
        Ret[Op] |= TRAIT_CACHE_PRESERVING;
      }

      // Stricter subset for pending-store DSE & ProvenWritable windows: excludes control flow,
      // prefetch/telemetry, and host-call softfloat/math helpers.
      if (!CanFlt && !CodeChg && !IsNonDSEPureOp(IROp) && (!HasSE || IsDSEPreservingSideEffectOp(IROp))) {
        Ret[Op] |= TRAIT_DSE_PRESERVING;
      }
    }

    for (auto Op : {OP_LOADMEM, OP_LOADMEMTSO, OP_LOADMEMSIGNED, OP_LOADMEMPAIR, OP_VBROADCASTFROMMEM}) {
      Ret[Op] |= TRAIT_LOAD;
    }
    for (auto Op : {OP_STOREMEM, OP_STOREMEMTSO, OP_STOREMEMPAIR, OP_PUSH}) {
      Ret[Op] |= TRAIT_STORE;
    }
    for (auto Op : {OP_LOADREGISTER, OP_STOREREGISTER}) {
      Ret[Op] |= TRAIT_SRA;
    }
    return Ret;
  }();

  constexpr bool IsSingleInsnConst(uint64_t Val) {
    auto HasAtMostOneNonZeroHalf = [](uint64_t V) {
      const uint32_t NonZero = ((V & 0x000000000000FFFFULL) != 0) + ((V & 0x00000000FFFF0000ULL) != 0) +
                               ((V & 0x0000FFFF00000000ULL) != 0) + ((V & 0xFFFF000000000000ULL) != 0);
      return NonZero <= 1;
    };
    if (HasAtMostOneNonZeroHalf(Val) || HasAtMostOneNonZeroHalf(~Val)) {
      return true;
    }
    // 32-bit movn (writes W register, zero-extending upper 32 bits).
    if ((Val >> 32) == 0) {
      const uint32_t Inv32 = ~static_cast<uint32_t>(Val);
      if ((Inv32 & 0xFFFF0000U) == 0 || (Inv32 & 0x0000FFFFU) == 0) {
        return true;
      }
    }
    return false;
  }

  constexpr uint64_t LowBitsMask(uint32_t Bits) {
    return (Bits >= 64) ? ~0ULL : ((1ULL << Bits) - 1ULL);
  }

  constexpr uint64_t SignExtendBits(uint64_t Val, uint32_t FromBits, OpSize DestSize) {
    const uint64_t Masked = Val & LowBitsMask(FromBits);
    const uint64_t SignBit = 1ULL << (FromBits - 1);
    const uint64_t Extended64 = (Masked ^ SignBit) - SignBit;
    return (DestSize == OpSize::i32Bit) ? static_cast<uint64_t>(static_cast<uint32_t>(Extended64)) : Extended64;
  }

  constexpr bool IsValidLoadMemImmOffset(int64_t Off, uint32_t ElemBytes) {
    if (Off >= -256 && Off <= 255) {
      return true;
    }
    return Off >= 0 && ElemBytes > 0 && (Off % static_cast<int64_t>(ElemBytes)) == 0 && (Off / static_cast<int64_t>(ElemBytes)) <= 4095;
  }

  bool IsValidMemAccessSize(RegClass Class, OpSize Size, bool SupportsSVE256) {
    if (Class == RegClass::GPR) {
      return Size == OpSize::i8Bit || Size == OpSize::i16Bit || Size == OpSize::i32Bit || Size == OpSize::i64Bit;
    }
    if (Class == RegClass::FPR) {
      return Size == OpSize::i8Bit || Size == OpSize::i16Bit || Size == OpSize::i32Bit || Size == OpSize::i64Bit ||
             Size == OpSize::i128Bit || (SupportsSVE256 && Size == OpSize::i256Bit);
    }
    return false;
  }

  bool IsValidOffsetScale(uint8_t Scale) {
    return Scale == 1 || Scale == 2 || Scale == 4 || Scale == 8 || Scale == 16;
  }

  bool IsValidOffsetType(MemOffsetType Type) {
    return Type == MemOffsetType::SXTX || Type == MemOffsetType::UXTW || Type == MemOffsetType::SXTW;
  }

  bool SafeAddDisp(int64_t A, int64_t B, int64_t& Out) {
    if (__builtin_add_overflow(A, B, &Out)) {
      return false;
    }
    return Out >= -MaxBoundedDisp && Out <= MaxBoundedDisp;
  }

  bool TryGetAnyConst(const IRListView& CurrentIR, OrderedNodeWrapper Arg, uint64_t& OutVal, bool* OutIsInline = nullptr) {
    if (Arg.IsInvalid() || Arg.IsImmediate()) {
      return false;
    }
    const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
    if (H->Op == OP_INLINECONSTANT) {
      OutVal = H->C<IROp_InlineConstant>()->Constant;
      if (OutIsInline) {
        *OutIsInline = true;
      }
      return true;
    }
    if (H->Op == OP_CONSTANT) {
      OutVal = H->C<IROp_Constant>()->Constant;
      if (OutIsInline) {
        *OutIsInline = false;
      }
      return true;
    }
    return false;
  }

  bool IsSRAGPRLoad(const IROp_Header* Op, uint32_t& OutReg) {
    if (Op->Op != OP_LOADREGISTER) {
      return false;
    }
    const auto* LoadOp = Op->C<IROp_LoadRegister>();
    if ((LoadOp->Class == RegClass::GPR || LoadOp->Class == RegClass::GPRFixed) && LoadOp->Reg < MaxSRAGPRs) {
      OutReg = LoadOp->Reg;
      return true;
    }
    return false;
  }

  bool IsSRAFPRLoad(const IROp_Header* Op, uint32_t& OutReg) {
    if (Op->Op != OP_LOADREGISTER) {
      return false;
    }
    const auto* LoadOp = Op->C<IROp_LoadRegister>();
    if ((LoadOp->Class == RegClass::FPR || LoadOp->Class == RegClass::FPRFixed) && LoadOp->Reg < MaxSRAFPRs) {
      OutReg = LoadOp->Reg;
      return true;
    }
    return false;
  }

  bool IsSRAGPRStore(Ref Node, const IROp_Header* Op, uint32_t& OutReg) {
    if (Op->Op != OP_STOREREGISTER) {
      return false;
    }
    const auto Phys = PhysicalRegister(Node);
    if ((Phys.AsRegClass() == RegClass::GPRFixed || Phys.AsRegClass() == RegClass::GPR) && Phys.Reg < MaxSRAGPRs) {
      OutReg = Phys.Reg;
      return true;
    }
    return false;
  }

  bool IsSRAFPRStore(Ref Node, const IROp_Header* Op, uint32_t& OutReg) {
    if (Op->Op != OP_STOREREGISTER) {
      return false;
    }
    const auto Phys = PhysicalRegister(Node);
    if ((Phys.AsRegClass() == RegClass::FPRFixed || Phys.AsRegClass() == RegClass::FPR) && Phys.Reg < MaxSRAFPRs) {
      OutReg = Phys.Reg;
      return true;
    }
    return false;
  }

  RegClass GetDynamicDefRegClass(const IROp_Header* Op) {
    if (!IR::IRDest[Op->Op] || Op->Op == OP_INLINECONSTANT || Op->Op == OP_INLINEENTRYPOINTOFFSET || Op->Op == OP_LOADREGISTER ||
        Op->Op == OP_STOREREGISTER) {
      return RegClass::Invalid;
    }
    const RegClass C = IR::GetRegClass(Op->Op);
    if (C == RegClass::GPR || C == RegClass::FPR) {
      return C;
    }
    if (C == RegClass::Complex) {
      switch (Op->Op) {
      case OP_LOADMEM: return Op->C<IROp_LoadMem>()->Class;
      case OP_LOADMEMTSO: return Op->C<IROp_LoadMemTSO>()->Class;
      case OP_LOADCONTEXT: return Op->C<IROp_LoadContext>()->Class;
      case OP_LOADCONTEXTINDEXED: return Op->C<IROp_LoadContextIndexed>()->Class;
      case OP_FILLREGISTER: return Op->C<IROp_FillRegister>()->Class;
      default: return RegClass::Invalid;
      }
    }
    return RegClass::Invalid;
  }

  // Checks whether a specific use (UserOp, ArgIdx) of an FPR node strictly produces the same
  // result when LoadMem(LoadSize) is replaced by an Entry with EntryKnownZeroAboveBits,
  // even when FEAT_AFP (FPCR.NEP == 1) is active.
  bool FPRUseOnlyReadsLowBits(const IROp_Header* UserOp, uint8_t ArgIdx, OpSize LoadSize, uint16_t EntryKnownZeroAboveBits, bool SupportsAFP) {
    switch (UserOp->Op) {
    case OP_STOREMEM: {
      const auto* Op = UserOp->C<IROp_StoreMem>();
      return Op->Class == RegClass::FPR && ArgIdx == IROp_StoreMem::Value_Index && UserOp->Size <= LoadSize;
    }
    case OP_STOREMEMTSO: {
      const auto* Op = UserOp->C<IROp_StoreMemTSO>();
      return Op->Class == RegClass::FPR && ArgIdx == IROp_StoreMemTSO::Value_Index && UserOp->Size <= LoadSize;
    }
    case OP_STOREMEMPAIR: {
      const auto* Op = UserOp->C<IROp_StoreMemPair>();
      return Op->Class == RegClass::FPR && (ArgIdx == IROp_StoreMemPair::Value1_Index || ArgIdx == IROp_StoreMemPair::Value2_Index) &&
             UserOp->Size <= LoadSize;
    }
    case OP_STORECONTEXT: {
      const auto* Op = UserOp->C<IROp_StoreContext>();
      return Op->Class == RegClass::FPR && ArgIdx == IROp_StoreContext::Value_Index && UserOp->Size <= LoadSize;
    }
    case OP_STORECONTEXTINDEXED: {
      const auto* Op = UserOp->C<IROp_StoreContextIndexed>();
      return Op->Class == RegClass::FPR && ArgIdx == IROp_StoreContextIndexed::Value_Index && UserOp->Size <= LoadSize;
    }
    case OP_STORECONTEXTPAIR: {
      const auto* Op = UserOp->C<IROp_StoreContextPair>();
      return Op->Class == RegClass::FPR &&
             (ArgIdx == IROp_StoreContextPair::Value1_Index || ArgIdx == IROp_StoreContextPair::Value2_Index) && UserOp->Size <= LoadSize;
    }
    case OP_VMOV: return ArgIdx == IROp_VMov::Source_Index && UserOp->Size <= LoadSize;
    case OP_FCMP: {
      const auto* Op = UserOp->C<IROp_FCmp>();
      return (ArgIdx == IROp_FCmp::Scalar1_Index || ArgIdx == IROp_FCmp::Scalar2_Index) && Op->ElementSize <= LoadSize;
    }
    case OP_FLOAT_TOGPR_ZS: {
      const auto* Op = UserOp->C<IROp_Float_ToGPR_ZS>();
      return ArgIdx == IROp_Float_ToGPR_ZS::Scalar_Index && Op->SrcElementSize <= LoadSize;
    }
    case OP_FLOAT_FTOF: {
      const auto* Op = UserOp->C<IROp_Float_FToF>();
      if (ArgIdx != IROp_Float_FToF::Scalar_Index || Op->SrcElementSize > LoadSize) {
        return false;
      }
      if (!SupportsAFP) {
        return true;
      }
      // Under FEAT_AFP (FPCR.NEP == 1), scalar fcvt writes [DstBits-1:0] from Src[SrcBits-1:0]
      // and copies Src[127:DstBits] to Dst[127:DstBits]. Replacing LoadMem(LoadSize) with Entry
      // produces bit-identical results whenever Entry[127:max(DstBits, LoadBits)] is already zero.
      const uint16_t PreserveAbove = static_cast<uint16_t>(std::max(IR::OpSizeAsBits(UserOp->ElementSize), IR::OpSizeAsBits(LoadSize)));
      return EntryKnownZeroAboveBits <= PreserveAbove;
    }
    case OP_F80CVTTO: {
      const auto* Op = UserOp->C<IROp_F80CVTTo>();
      return ArgIdx == IROp_F80CVTTo::X80Src_Index && Op->SrcSize <= LoadSize;
    }
    case OP_VEXTRACTTOGPR: {
      const auto* Op = UserOp->C<IROp_VExtractToGPR>();
      return ArgIdx == IROp_VExtractToGPR::Vector_Index && Op->Index == 0 && UserOp->Size <= LoadSize && UserOp->ElementSize <= LoadSize;
    }
    case OP_VINSELEMENT: {
      const auto* Op = UserOp->C<IROp_VInsElement>();
      return ArgIdx == IROp_VInsElement::SrcVector_Index && Op->SrcIdx == 0 && UserOp->ElementSize <= LoadSize;
    }
    case OP_VFADD:
    case OP_VFSUB:
    case OP_VFMUL:
    case OP_VFDIV: {
      if (UserOp->Size != UserOp->ElementSize || UserOp->ElementSize > LoadSize) {
        return false;
      }
      if (ArgIdx == 1) {
        return true;
      }
      if (ArgIdx == 0) {
        if (!SupportsAFP) {
          return true;
        }
        const uint16_t PreserveAbove = static_cast<uint16_t>(std::max(IR::OpSizeAsBits(UserOp->ElementSize), IR::OpSizeAsBits(LoadSize)));
        return EntryKnownZeroAboveBits <= PreserveAbove;
      }
      return false;
    }
    case OP_VFSQRT:
    case OP_VFABS:
    case OP_VFRSQRT:
    case OP_VFRECP: {
      if (UserOp->Size != UserOp->ElementSize || ArgIdx != 0 || UserOp->ElementSize > LoadSize) {
        return false;
      }
      if (!SupportsAFP) {
        return true;
      }
      const uint16_t PreserveAbove = static_cast<uint16_t>(std::max(IR::OpSizeAsBits(UserOp->ElementSize), IR::OpSizeAsBits(LoadSize)));
      return EntryKnownZeroAboveBits <= PreserveAbove;
    }
    case OP_VFMLA:
    case OP_VFMLS:
    case OP_VFNMLA:
    case OP_VFNMLS: {
      if (UserOp->Size != UserOp->ElementSize || UserOp->ElementSize > LoadSize) {
        return false;
      }
      if (ArgIdx == 0 || ArgIdx == 1) {
        return true;
      }
      if (ArgIdx == 2) {
        if (!SupportsAFP) {
          return true;
        }
        const uint16_t PreserveAbove = static_cast<uint16_t>(std::max(IR::OpSizeAsBits(UserOp->ElementSize), IR::OpSizeAsBits(LoadSize)));
        return EntryKnownZeroAboveBits <= PreserveAbove;
      }
      return false;
    }
    case OP_VFADDSCALARINSERT:
    case OP_VFSUBSCALARINSERT:
    case OP_VFMULSCALARINSERT:
    case OP_VFDIVSCALARINSERT:
    case OP_VFMINSCALARINSERT:
    case OP_VFMAXSCALARINSERT: {
      if (UserOp->ElementSize > LoadSize) {
        return false;
      }
      if (ArgIdx == 1) {
        return true;
      }
      if (ArgIdx == 0 && UserOp->Size == UserOp->ElementSize) {
        if (!SupportsAFP) {
          return true;
        }
        const uint16_t PreserveAbove = static_cast<uint16_t>(std::max(IR::OpSizeAsBits(UserOp->ElementSize), IR::OpSizeAsBits(LoadSize)));
        return EntryKnownZeroAboveBits <= PreserveAbove;
      }
      return false;
    }
    case OP_VFSQRTSCALARINSERT:
    case OP_VFRSQRTSCALARINSERT:
    case OP_VFRECPSCALARINSERT:
    case OP_VFTOISCALARINSERT:
    case OP_VFCMPSCALARINSERT: return ArgIdx == 1 && UserOp->ElementSize <= LoadSize;
    case OP_VFTOFSCALARINSERT: {
      const auto* Op = UserOp->C<IROp_VFToFScalarInsert>();
      return ArgIdx == IROp_VFToFScalarInsert::Vector2_Index && Op->SrcElementSize <= LoadSize;
    }
    case OP_VFMLASCALARINSERT:
    case OP_VFMLSSCALARINSERT:
    case OP_VFNMLASCALARINSERT:
    case OP_VFNMLSSCALARINSERT: {
      // Arg 0 is Upper (upper lanes copied into Dst). Args 1..3 only read lane 0,
      // and if LoadNode were also Arg 0, the loop over all Args catches and rejects it.
      // When narrowed to scalar (Size == ElementSize) under FEAT_AFP, Arg 3 (Addend/Va)
      // supplies upper bits [127:ElementSize].
      if (ArgIdx < 1 || ArgIdx > 3 || UserOp->ElementSize > LoadSize) {
        return false;
      }
      if (ArgIdx == 3 && UserOp->Size == UserOp->ElementSize && SupportsAFP) {
        const uint16_t PreserveAbove = static_cast<uint16_t>(std::max(IR::OpSizeAsBits(UserOp->ElementSize), IR::OpSizeAsBits(LoadSize)));
        return EntryKnownZeroAboveBits <= PreserveAbove;
      }
      return true;
    }
    default: return false;
    }
  }

  enum class BaseKind : uint8_t {
    Invalid,
    SRAGPR,
    Entrypoint,
    SSANode,
  };

  struct LinearBase {
    BaseKind Kind {BaseKind::Invalid};
    uint32_t BaseKey {0};    // SRAGPR: Reg; SSANode: NodeID; Entrypoint: 0
    uint32_t SRAVersion {0}; // Snapshot version for SRAGPR
    int64_t Disp {0};        // Signed byte displacement
  };

  struct MemAddr {
    BaseKind Kind {BaseKind::Invalid};
    uint32_t BaseKey {0};
    uint32_t SRAVersion {0};
    int64_t Disp {0};
    bool Is32BitWrap {false};
    bool HasDynamicOffset {false};
    uint32_t DynOffsetID {0};
    uint32_t DynOffsetSRAVersion {0};
    MemOffsetType DynOffsetType {MemOffsetType::SXTX};
    uint8_t DynOffsetScale {1};

    [[nodiscard]]
    bool IsValid() const {
      return Kind != BaseKind::Invalid;
    }

    [[nodiscard]]
    bool SameBase(const MemAddr& Other) const {
      return Kind == Other.Kind && BaseKey == Other.BaseKey && SRAVersion == Other.SRAVersion && Is32BitWrap == Other.Is32BitWrap;
    }

    [[nodiscard]]
    bool SameDynOffset(const MemAddr& Other) const {
      if (HasDynamicOffset != Other.HasDynamicOffset) {
        return false;
      }
      if (!HasDynamicOffset) {
        return true;
      }
      return DynOffsetID == Other.DynOffsetID && DynOffsetSRAVersion == Other.DynOffsetSRAVersion && DynOffsetType == Other.DynOffsetType &&
             DynOffsetScale == Other.DynOffsetScale;
    }
  };

  bool SameExactAddr(const MemAddr& A, const MemAddr& B) {
    return A.IsValid() && B.IsValid() && A.SameBase(B) && A.Disp == B.Disp && A.SameDynOffset(B);
  }

  bool IsStackAddr(const MemAddr& Addr) {
    // Fixed RSP/ESP stack slot (32-bit wrapped stack addresses are only eligible for
    // same-width DSE, enforced by the caller's StoreBytes == PendingStore.Bytes guard).
    return Addr.IsValid() && Addr.Kind == BaseKind::SRAGPR && Addr.BaseKey == X86State::REG_RSP && !Addr.HasDynamicOffset;
  }

  bool IsStackBaseExpr(const IRListView& CurrentIR, OrderedNodeWrapper NodeWrap) {
    OrderedNodeWrapper Cur = NodeWrap;
    for (unsigned Depth = 0; Depth < 4 && !Cur.IsInvalid() && !Cur.IsImmediate(); ++Depth) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Cur);
      uint32_t Reg = 0;
      if (IsSRAGPRLoad(H, Reg)) {
        return Reg == X86State::REG_RSP;
      }
      if (H->Op == OP_COPY) {
        Cur = H->C<IROp_Copy>()->Source;
        continue;
      }
      if (H->Op == OP_PUSH && (H->Size == OpSize::i64Bit || H->Size == OpSize::i32Bit)) {
        Cur = H->C<IROp_Push>()->Addr;
        continue;
      }
      if ((H->Op == OP_ADD || H->Op == OP_ADDWITHFLAGS || H->Op == OP_SUB || H->Op == OP_SUBWITHFLAGS) &&
          (H->Size == OpSize::i64Bit || H->Size == OpSize::i32Bit)) {
        uint64_t C = 0;
        if (TryGetAnyConst(CurrentIR, H->Args[1], C)) {
          Cur = H->Args[0];
          continue;
        }
        if ((H->Op == OP_ADD || H->Op == OP_ADDWITHFLAGS) && TryGetAnyConst(CurrentIR, H->Args[0], C)) {
          Cur = H->Args[1];
          continue;
        }
      }
      if (H->Op == OP_AND && (H->Size == OpSize::i64Bit || H->Size == OpSize::i32Bit)) {
        const auto IsStackAlignMask = [&](uint64_t C) {
          const uint64_t Inv = H->Size == OpSize::i32Bit ? static_cast<uint64_t>(~static_cast<uint32_t>(C)) : ~C;
          return Inv < 4096ULL && (Inv & (Inv + 1ULL)) == 0ULL;
        };
        uint64_t C = 0;
        if (TryGetAnyConst(CurrentIR, H->Args[1], C) && IsStackAlignMask(C)) {
          Cur = H->Args[0];
          continue;
        }
        if (TryGetAnyConst(CurrentIR, H->Args[0], C) && IsStackAlignMask(C)) {
          Cur = H->Args[1];
          continue;
        }
      }
      break;
    }
    return false;
  }

  bool IsStackStoreAddr(const IRListView& CurrentIR, const MemAddr& Addr, OrderedNodeWrapper AddrWrap) {
    return IsStackAddr(Addr) || (Addr.IsValid() && !Addr.HasDynamicOffset && IsStackBaseExpr(CurrentIR, AddrWrap));
  }

  struct CacheEntry {
    MemAddr Addr {};
    OpSize Size {OpSize::iInvalid};
    RegClass Class {RegClass::Invalid};
    Ref ValueNode {nullptr};
    uint32_t ValueNodeID {0};
    bool IsTSO {false};
    bool ProvenWritable {false};
    bool IsConst {false};
    bool IsInlineConst {false};
    bool IsEntrypointOffset {false};
    bool IsPrivatePush {false};
    uint64_t ConstVal {0};
    uint16_t KnownZeroAboveBits {256};
    uint8_t KnownSignExtFromBits {0};
    OpSize KnownSignExtDestSize {OpSize::iInvalid};
    // Optional live SRA register currently holding the exact value of this entry.
    RegClass ValueSRAClass {RegClass::Invalid};
    uint32_t ValueSRAReg {0};
    uint32_t ValueSRAVersion {0};
    OpSize ValueSRASize {OpSize::iInvalid};
    // True when ValueNode was resolved from a StoreRegister backing an SRA LoadRegister.
    bool WasResolvedFromSRA {false};
    // Non-invalid only for entries inserted by OP_VBROADCASTFROMMEM: records the broadcast vector
    // width while Size records the actual memory element width read.
    OpSize BroadcastSize {OpSize::iInvalid};
  };

  // Both forwarding and redundant writeback elimination need the entire access to
  // be covered by one entry. Wrapped 32-bit addresses can only share a start:
  // adding a byte offset to the host address would miss a wrap through zero.
  bool ContainsAccess(const CacheEntry& E, const MemAddr& Addr, uint32_t Bytes, uint32_t& ByteDelta) {
    if (!E.Addr.SameBase(Addr) || !E.Addr.SameDynOffset(Addr) || Addr.Disp < E.Addr.Disp) {
      return false;
    }
    const int64_t Delta = Addr.Disp - E.Addr.Disp;
    if ((Addr.Is32BitWrap && Delta != 0) || Delta + Bytes > IR::OpSizeToSize(E.Size)) {
      return false;
    }
    ByteDelta = static_cast<uint32_t>(Delta);
    return true;
  }

  struct PendingStoreEntry {
    Ref StoreNode {nullptr};
    MemAddr Addr {};
    uint32_t Bytes {0};
    uint32_t ProvenWritableBytes {0};
  };

  constexpr size_t MaxPendingSRACopyReads = 8;

  struct PendingSRACopyEntry {
    Ref StoreNode {nullptr};
    Ref SrcLoadNode {nullptr};
    Ref PreStoreSrcLoad {nullptr};
    uint32_t SrcReg {0};
    uint32_t SrcVersion {0};
    OpSize Size {OpSize::iInvalid};
    uint8_t NumReads {0};
    std::array<Ref, MaxPendingSRACopyReads> Reads {};
  };

  // Canonicalizes commutative [Base + Index*1 + Disp] (SXTX, Scale=1, !Is32BitWrap)
  // so [rdi + rcx + 4], [rcx + rdi + 4], and LoadMem(Add(rdi, 4), rcx, Scale=1)
  // all map to the identical canonical MemAddr.
  void CanonicalizeCommutativeDynAddr(MemAddr& Addr) {
    if (!Addr.IsValid() || !Addr.HasDynamicOffset || Addr.Is32BitWrap || Addr.DynOffsetScale != 1 ||
        Addr.DynOffsetType != MemOffsetType::SXTX || Addr.Kind == BaseKind::Entrypoint) {
      return;
    }
    const uint8_t BaseRank = (Addr.Kind == BaseKind::SRAGPR) ? 0U : 1U;
    const uint8_t DynRank = (Addr.DynOffsetSRAVersion != 0) ? 0U : 1U;
    const bool Swap = (DynRank < BaseRank) ||
                      (DynRank == BaseRank &&
                       (Addr.DynOffsetID < Addr.BaseKey || (Addr.DynOffsetID == Addr.BaseKey && Addr.DynOffsetSRAVersion < Addr.SRAVersion)));
    if (Swap) {
      const BaseKind OldKind = Addr.Kind;
      const uint32_t OldKey = Addr.BaseKey;
      const uint32_t OldVer = Addr.SRAVersion;
      Addr.Kind = (Addr.DynOffsetSRAVersion != 0) ? BaseKind::SRAGPR : BaseKind::SSANode;
      Addr.BaseKey = Addr.DynOffsetID;
      Addr.SRAVersion = Addr.DynOffsetSRAVersion;
      Addr.DynOffsetID = OldKey;
      Addr.DynOffsetSRAVersion = (OldKind == BaseKind::SRAGPR) ? OldVer : 0;
    }
  }

  // Returns true if two memory accesses are PROVABLY non-overlapping.
  bool ProvablyDisjoint(const MemAddr& A, uint32_t ABytes, const MemAddr& B, uint32_t BBytes) {
    if (!A.IsValid() || !B.IsValid() || !A.SameBase(B) || !A.SameDynOffset(B)) {
      return false;
    }
    if (A.Is32BitWrap) {
      if (A.HasDynamicOffset) {
        return false;
      }
      // Modular 32-bit range disjointness: holds for all 32-bit base values, even across wraparound.
      const uint32_t D1 = static_cast<uint32_t>(A.Disp);
      const uint32_t D2 = static_cast<uint32_t>(B.Disp);
      return static_cast<uint32_t>(D2 - D1) >= ABytes && static_cast<uint32_t>(D1 - D2) >= BBytes;
    }
    // Both Disps are bounded within +/- MaxBoundedDisp (1 GiB) and sizes <= 32, and both
    // accesses share the exact same 64-bit anchor (Base + Ext(DynOffset)*Scale mod 2^64),
    // so integer range comparison is exact mod 2^64 for every 64-bit anchor value.
    return (A.Disp + static_cast<int64_t>(ABytes) <= B.Disp) || (B.Disp + static_cast<int64_t>(BBytes) <= A.Disp);
  }

  class LocalMemoryForwardingPass final : public Pass {
  public:
    LocalMemoryForwardingPass(bool SupportsSVE256, bool SupportsAFP)
      : SupportsSVE256(SupportsSVE256)
      , SupportsAFP(SupportsAFP) { }

    void Run(IREmitter* IREmit) override;

  private:
    const bool SupportsSVE256;
    const bool SupportsAFP;
    bool FragmentSawTSO {false};

    uint32_t GlobalOpIdx {1};
    uint32_t BlockStamp {1};
    uint32_t NextSRAVersion {1};

    struct NodeMeta {
      uint32_t DefOpIdx {0};
      uint32_t LastUseOpIdx {0};
      uint32_t UseStamp {0};
      uint16_t UseCount {0};
      uint16_t SRAInfoIdx {0xFFFFU};
    };

    struct SRALoadMeta {
      uint32_t Version {0};
      uint16_t KnownZeroAboveBits {256};
      LinearBase Base {};
    };

    static constexpr uint16_t InvalidSRAIdx = 0xFFFFU;

    fextl::vector<NodeMeta> Nodes;
    fextl::vector<SRALoadMeta> SRALoads;

    struct DynamicDefEntry {
      uint32_t ID;
      uint32_t LocalDefIdx;
      RegClass Class;
    };

    // Per-block dynamic live-register pressure arrays (indexed by local op index 0..BlockOpCount-1).
    fextl::vector<DynamicDefEntry> DynamicDefs;
    fextl::vector<int32_t> LiveGPRDelta;
    fextl::vector<int32_t> LiveFPRDelta;
    fextl::vector<uint16_t> LiveGPR;
    fextl::vector<uint16_t> LiveFPR;

    std::array<uint32_t, MaxSRAGPRs> GPRVersion {};
    std::array<uint32_t, MaxSRAFPRs> FPRVersion {};
    std::array<uint16_t, MaxSRAGPRs> GPRKnownZeroAboveBits {};
    std::array<uint16_t, MaxSRAFPRs> FPRKnownZeroAboveBits {};
    std::array<LinearBase, MaxSRAGPRs> GPRLinearBase {};

    // Per-block live SRA LoadRegister and most-recent StoreRegister SSA tracking.
    std::array<Ref, MaxSRAGPRs> CurrentBlockSRAGPRNode {};
    std::array<uint32_t, MaxSRAGPRs> CurrentBlockSRAGPRVersion {};
    std::array<OpSize, MaxSRAGPRs> CurrentBlockSRAGPRSize {};
    std::array<Ref, MaxSRAFPRs> CurrentBlockSRAFPRNode {};
    std::array<uint32_t, MaxSRAFPRs> CurrentBlockSRAFPRVersion {};
    std::array<OpSize, MaxSRAFPRs> CurrentBlockSRAFPRSize {};
    uint32_t EmittedSRAGPRMask {0};
    uint32_t EmittedSRAFPRMask {0};
    std::array<Ref, MaxSRAGPRs> GPRCurrentValNode {};
    std::array<Ref, MaxSRAGPRs> GPRCurrentRawValNode {};
    std::array<uint32_t, MaxSRAGPRs> GPRCurrentValID {};
    std::array<OpSize, MaxSRAGPRs> GPRCurrentValSize {};
    std::array<Ref, MaxSRAFPRs> FPRCurrentValNode {};
    std::array<Ref, MaxSRAFPRs> FPRCurrentRawValNode {};
    std::array<uint32_t, MaxSRAFPRs> FPRCurrentValID {};
    std::array<OpSize, MaxSRAFPRs> FPRCurrentValSize {};
    uint32_t PFCurrentValID {0};
    uint32_t PFCurrentStoreOpIdx {0};
    uint32_t AFCurrentValID {0};
    uint32_t AFCurrentStoreOpIdx {0};
    fextl::vector<uint32_t> PFClobberOpIndices;
    fextl::vector<uint32_t> AFClobberOpIndices;

    std::array<CacheEntry, MaxCacheEntries> Cache {};
    uint8_t NumCacheEntries {0};
    PendingStoreEntry PendingStore {};
    std::array<PendingSRACopyEntry, MaxSRAGPRs> PendingSRACopies {};
    uint32_t PendingSRACopyMask {0};

    uint32_t CurrentBlockStartOpIdx {0};
    uint32_t CurrentBlockOpCount {0};

    struct CFGBlock {
      Ref Node {nullptr};
      IROp_Header* Header {nullptr};
      uint32_t SuccBegin {0};
      uint32_t SuccCount {0};
      uint32_t PredBegin {0};
      uint32_t PredCount {0};
      bool HasUnknownPred {false};
      bool HasSwitchTablePred {false};
      bool Processed {false};
    };

    struct BlockExitState {
      std::array<uint32_t, MaxSRAGPRs> GPRVersion {};
      std::array<uint32_t, MaxSRAFPRs> FPRVersion {};
      std::array<uint16_t, MaxSRAGPRs> GPRKnownZeroAboveBits {};
      std::array<uint16_t, MaxSRAFPRs> FPRKnownZeroAboveBits {};
      uint32_t CacheBegin {0};
      uint8_t CacheCount {0};
    };

    struct DfsFrame {
      uint32_t BlockID {0};
      uint32_t NextSucc {0};
    };

    // Reusable multi-block CFG and exit-state buffers.
    fextl::vector<CFGBlock> CFGBlocks;
    fextl::vector<uint32_t> SuccEdges;
    fextl::vector<uint32_t> PredEdges;
    fextl::vector<uint32_t> PredWriteCursor;
    fextl::vector<uint8_t> Visited;
    fextl::vector<DfsFrame> DfsStack;
    fextl::vector<uint32_t> RPOOrder;
    fextl::vector<BlockExitState> ExitStates;
    fextl::vector<CacheEntry> ExitCacheEntries;
    fextl::vector<Ref> DeadTerminalBlocks;

    void ResetPerBlockSRATracking() {
      CurrentBlockSRAGPRNode.fill(nullptr);
      CurrentBlockSRAGPRVersion.fill(0);
      CurrentBlockSRAGPRSize.fill(OpSize::iInvalid);
      CurrentBlockSRAFPRNode.fill(nullptr);
      CurrentBlockSRAFPRVersion.fill(0);
      CurrentBlockSRAFPRSize.fill(OpSize::iInvalid);
      EmittedSRAGPRMask = 0;
      EmittedSRAFPRMask = 0;
      GPRCurrentValNode.fill(nullptr);
      GPRCurrentRawValNode.fill(nullptr);
      GPRCurrentValID.fill(0);
      GPRCurrentValSize.fill(OpSize::iInvalid);
      FPRCurrentValNode.fill(nullptr);
      FPRCurrentRawValNode.fill(nullptr);
      FPRCurrentValID.fill(0);
      FPRCurrentValSize.fill(OpSize::iInvalid);
      PFCurrentValID = 0;
      PFCurrentStoreOpIdx = 0;
      AFCurrentValID = 0;
      AFCurrentStoreOpIdx = 0;
      ClearAllPendingSRACopies();
    }

    bool IsValueLiveInPFAF(const IRListView& CurrentIR, Ref ValNode, uint32_t ValID, uint32_t TargetEndOpIdx) const {
      if (!ValNode || ValID == 0 || ValID >= Nodes.size() || Nodes[ValID].DefOpIdx < CurrentBlockStartOpIdx) {
        return false;
      }
      const auto* ValH = CurrentIR.GetOp<IROp_Header>(ValNode);
      if (ValH->Op == OP_LOADREGISTER) {
        return false;
      }
      if (PFCurrentValID == ValID) {
        const auto It = std::upper_bound(PFClobberOpIndices.begin(), PFClobberOpIndices.end(), PFCurrentStoreOpIdx);
        if (It == PFClobberOpIndices.end() || *It > TargetEndOpIdx) {
          return true;
        }
      }
      if (AFCurrentValID == ValID) {
        const auto It = std::upper_bound(AFClobberOpIndices.begin(), AFClobberOpIndices.end(), AFCurrentStoreOpIdx);
        if (It == AFClobberOpIndices.end() || *It > TargetEndOpIdx) {
          return true;
        }
      }
      return false;
    }

    void InvalidateAllSRAState(uint16_t FullFPRBits) {
      for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
        GPRVersion[r] = NextSRAVersion++;
        GPRKnownZeroAboveBits[r] = 64;
        GPRLinearBase[r] = LinearBase {
          .Kind = BaseKind::SRAGPR,
          .BaseKey = r,
          .SRAVersion = GPRVersion[r],
          .Disp = 0,
        };
      }
      for (uint32_t r = 0; r < MaxSRAFPRs; ++r) {
        FPRVersion[r] = NextSRAVersion++;
        FPRKnownZeroAboveBits[r] = FullFPRBits;
      }
      ResetPerBlockSRATracking();
    }

    bool IsValidSRARegSize(RegClass Class, OpSize RegSize) const {
      if (Class == RegClass::GPR) {
        return RegSize == OpSize::i32Bit || RegSize == OpSize::i64Bit;
      }
      if (Class == RegClass::FPR) {
        return RegSize == OpSize::i128Bit || (SupportsSVE256 && RegSize == OpSize::i256Bit);
      }
      return false;
    }

    bool HasLiveValueSRA(const CacheEntry& E) const {
      if (E.ValueSRAClass == RegClass::GPR) {
        return E.ValueSRAReg < MaxSRAGPRs && E.ValueSRAVersion != 0 && E.ValueSRAVersion == GPRVersion[E.ValueSRAReg] &&
               IsValidSRARegSize(RegClass::GPR, E.ValueSRASize);
      }
      if (E.ValueSRAClass == RegClass::FPR) {
        return E.ValueSRAReg < MaxSRAFPRs && E.ValueSRAVersion != 0 && E.ValueSRAVersion == FPRVersion[E.ValueSRAReg] &&
               IsValidSRARegSize(RegClass::FPR, E.ValueSRASize);
      }
      return false;
    }

    void EnsureNodeTables(size_t MinSize) {
      if (MinSize > Nodes.size()) {
        const size_t NewSize = std::max(MinSize, Nodes.size() * 2 + 64);
        Nodes.resize(NewSize);
      }
    }

    const SRALoadMeta* GetSRALoadMeta(uint32_t ID) const {
      if (ID >= Nodes.size()) {
        return nullptr;
      }
      const auto& N = Nodes[ID];
      if (N.DefOpIdx < CurrentBlockStartOpIdx || N.SRAInfoIdx == InvalidSRAIdx) {
        return nullptr;
      }
      return &SRALoads[N.SRAInfoIdx];
    }

    void ClearCache() {
      NumCacheEntries = 0;
    }

    void ClearPendingSRACopy(uint32_t Reg) {
      if ((PendingSRACopyMask & (1U << Reg)) != 0) {
        PendingSRACopyMask &= ~(1U << Reg);
        PendingSRACopies[Reg] = {};
      }
    }

    void ClearAllPendingSRACopies() {
      if (PendingSRACopyMask == 0) {
        return;
      }
      uint32_t Mask = PendingSRACopyMask;
      while (Mask != 0) {
        const uint32_t Reg = static_cast<uint32_t>(std::countr_zero(Mask));
        PendingSRACopies[Reg] = {};
        Mask &= Mask - 1;
      }
      PendingSRACopyMask = 0;
    }

    void ClearPendingSRACopiesReading(uint32_t SrcReg) {
      uint32_t Mask = PendingSRACopyMask;
      while (Mask != 0) {
        const uint32_t Reg = static_cast<uint32_t>(std::countr_zero(Mask));
        if (PendingSRACopies[Reg].SrcReg == SrcReg) {
          PendingSRACopyMask &= ~(1U << Reg);
          PendingSRACopies[Reg] = {};
        }
        Mask &= Mask - 1;
      }
    }

    void ClearPendingStore() {
      PendingStore = {};
      ClearAllPendingSRACopies();
    }

    void ClearProvenWritable() {
      for (uint8_t i = 0; i < NumCacheEntries; ++i) {
        Cache[i].ProvenWritable = false;
      }
    }

    // Intervening hardware loads invalidate all shared-memory x86-TSO entries while preserving
    // thread-private CALL return-address pushes (OP_PUSH of OP_ENTRYPOINTOFFSET), which are still
    // evicted by any potentially-aliasing store or memory barrier.
    void ClearCacheForInterveningLoad() {
      uint8_t WriteIdx = 0;
      for (uint8_t i = 0; i < NumCacheEntries; ++i) {
        if (Cache[i].IsPrivatePush) {
          if (WriteIdx != i) {
            Cache[WriteIdx] = Cache[i];
          }
          Cache[WriteIdx].ProvenWritable = false;
          ++WriteIdx;
        }
      }
      NumCacheEntries = WriteIdx;
    }

    void InvalidateAliasingEntries(const MemAddr& StoreAddr, uint32_t StoreBytes) {
      if (!StoreAddr.IsValid()) {
        ClearCache();
        return;
      }

      uint8_t WriteIdx = 0;
      for (uint8_t i = 0; i < NumCacheEntries; ++i) {
        const auto& E = Cache[i];
        if (ProvablyDisjoint(E.Addr, IR::OpSizeToSize(E.Size), StoreAddr, StoreBytes)) {
          if (WriteIdx != i) {
            Cache[WriteIdx] = E;
          }
          ++WriteIdx;
        }
      }
      NumCacheEntries = WriteIdx;
    }

    void InsertCacheEntry(const CacheEntry& Entry) {
      if (!Entry.Addr.IsValid() || (!Entry.ValueNode && !Entry.IsConst && !Entry.IsEntrypointOffset && Entry.ValueSRAClass == RegClass::Invalid)) {
        return;
      }
      if (NumCacheEntries == MaxCacheEntries) {
        for (uint8_t i = 1; i < MaxCacheEntries; ++i) {
          Cache[i - 1] = Cache[i];
        }
        NumCacheEntries = MaxCacheEntries - 1;
      }
      Cache[NumCacheEntries++] = Entry;
    }

    uint16_t ComputeGPRKnownZeroAboveBits(const IRListView& CurrentIR, Ref Node, unsigned Depth = 0) const {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      switch (H->Op) {
      case OP_CONSTANT: {
        const uint64_t V = H->C<IROp_Constant>()->Constant;
        return V == 0 ? 0 : static_cast<uint16_t>(64 - std::countl_zero(V));
      }
      case OP_INLINECONSTANT: {
        const uint64_t V = H->C<IROp_InlineConstant>()->Constant;
        return V == 0 ? 0 : static_cast<uint16_t>(64 - std::countl_zero(V));
      }
      case OP_COPY: {
        const uint16_t SizeBits = H->Size == OpSize::i32Bit ? 32 : 64;
        if (Depth < 4) {
          const auto Src = H->C<IROp_Copy>()->Source;
          if (!Src.IsInvalid() && !Src.IsImmediate()) {
            return std::min<uint16_t>(SizeBits, ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(Src), Depth + 1));
          }
        }
        return SizeBits;
      }
      case OP_LOADREGISTER: {
        if (const auto* M = GetSRALoadMeta(CurrentIR.GetID(Node).Value); M && M->KnownZeroAboveBits <= 64) {
          return M->KnownZeroAboveBits;
        }
        return 64;
      }
      case OP_LOADMEM:
      case OP_LOADMEMTSO:
      case OP_LOADCONTEXT:
      case OP_LOADCONTEXTINDEXED:
      case OP_VEXTRACTTOGPR:
      case OP_CAS:
      case OP_ATOMICSWAP:
      case OP_ATOMICFETCHADD:
      case OP_ATOMICFETCHSUB:
      case OP_ATOMICFETCHAND:
      case OP_ATOMICFETCHCLR:
      case OP_ATOMICFETCHOR:
      case OP_ATOMICFETCHXOR: return static_cast<uint16_t>(IR::OpSizeAsBits(H->Size));
      case OP_LOADMEMSIGNED:
      case OP_SBFE: return H->Size == OpSize::i32Bit ? 32 : 64;
      case OP_BFE: {
        const auto* Bfe = H->C<IROp_Bfe>();
        const uint32_t SizeBits = IR::OpSizeAsBits(H->Size);
        return static_cast<uint16_t>(std::min<uint32_t>(SizeBits, Bfe->Width));
      }
      case OP_AND: {
        uint16_t Upper = (H->Size == OpSize::i32Bit) ? 32 : 64;
        uint64_t Mask = 0;
        if (TryGetAnyConst(CurrentIR, H->Args[1], Mask) || TryGetAnyConst(CurrentIR, H->Args[0], Mask)) {
          if (H->Size == OpSize::i32Bit) {
            Mask &= 0xFFFFFFFFULL;
          }
          const uint16_t MaskBits = Mask == 0 ? 0 : static_cast<uint16_t>(64 - std::countl_zero(Mask));
          Upper = std::min(Upper, MaskBits);
        }
        if (Depth < 3 && !H->Args[0].IsInvalid() && !H->Args[0].IsImmediate() && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
          Upper = std::min<uint16_t>(Upper, ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(H->Args[0]), Depth + 1));
          Upper = std::min<uint16_t>(Upper, ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(H->Args[1]), Depth + 1));
        }
        return Upper;
      }
      case OP_OR:
      case OP_XOR: {
        const uint16_t SizeBits = H->Size == OpSize::i32Bit ? 32 : 64;
        if (Depth < 3 && !H->Args[0].IsInvalid() && !H->Args[0].IsImmediate() && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
          const uint16_t A = ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(H->Args[0]), Depth + 1);
          const uint16_t B = ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(H->Args[1]), Depth + 1);
          return std::min<uint16_t>(SizeBits, std::max(A, B));
        }
        return SizeBits;
      }
      case OP_LSHR: {
        const uint16_t SizeBits = H->Size == OpSize::i32Bit ? 32 : 64;
        uint64_t Shift = 0;
        if (TryGetAnyConst(CurrentIR, H->Args[1], Shift)) {
          const uint16_t EffShift = static_cast<uint16_t>(Shift & (SizeBits - 1U));
          uint16_t SrcBits = SizeBits;
          if (Depth < 3 && !H->Args[0].IsInvalid() && !H->Args[0].IsImmediate()) {
            SrcBits = std::min<uint16_t>(SizeBits, ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(H->Args[0]), Depth + 1));
          }
          return SrcBits > EffShift ? static_cast<uint16_t>(SrcBits - EffShift) : 0;
        }
        return SizeBits;
      }
      case OP_SELECT: {
        const uint16_t SizeBits = H->Size == OpSize::i32Bit ? 32 : 64;
        if (Depth < 3) {
          const auto* Sel = H->C<IROp_Select>();
          if (!Sel->TrueVal.IsInvalid() && !Sel->TrueVal.IsImmediate() && !Sel->FalseVal.IsInvalid() && !Sel->FalseVal.IsImmediate()) {
            const uint16_t T = ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(Sel->TrueVal), Depth + 1);
            const uint16_t F = ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(Sel->FalseVal), Depth + 1);
            return std::min<uint16_t>(SizeBits, std::max(T, F));
          }
        }
        return SizeBits;
      }
      case OP_NZCVSELECT: {
        const uint16_t SizeBits = H->Size == OpSize::i32Bit ? 32 : 64;
        if (Depth < 3) {
          const auto* Sel = H->C<IROp_NZCVSelect>();
          if (!Sel->TrueVal.IsInvalid() && !Sel->TrueVal.IsImmediate() && !Sel->FalseVal.IsInvalid() && !Sel->FalseVal.IsImmediate()) {
            const uint16_t T = ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(Sel->TrueVal), Depth + 1);
            const uint16_t F = ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(Sel->FalseVal), Depth + 1);
            return std::min<uint16_t>(SizeBits, std::max(T, F));
          }
        }
        return SizeBits;
      }
      case OP_PARITY: return H->C<IROp_Parity>()->Mask ? 1 : 32;
      case OP_CRC32: return H->C<IROp_CRC32>()->SrcSize <= OpSize::i32Bit ? 32 : 64;
      case OP_FLOAT_TOGPR_ZS: return H->Size <= OpSize::i32Bit ? 32 : 64;
      case OP_ANDN:
      case OP_ANDSHIFT: {
        uint16_t Upper = (H->Size == OpSize::i32Bit) ? 32 : 64;
        if (Depth < 3 && !H->Args[0].IsInvalid() && !H->Args[0].IsImmediate()) {
          Upper = std::min<uint16_t>(Upper, ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(H->Args[0]), Depth + 1));
        }
        return Upper;
      }
      case OP_ADD:
      case OP_SUB:
      case OP_NOT:
      case OP_NEG:
      case OP_MUL:
      case OP_UMUL:
      case OP_MULH:
      case OP_UMULH:
      case OP_MULADD:
      case OP_MULSUB:
      case OP_LSHL:
      case OP_ASHR:
      case OP_ROR:
      case OP_ADDSHIFT:
      case OP_SUBSHIFT:
      case OP_XORSHIFT:
      case OP_XORNSHIFT:
      case OP_ORLSHL:
      case OP_ORLSHR:
      case OP_ORNROR:
      case OP_ADC:
      case OP_SBB:
      case OP_ADCZERO:
      case OP_ADDWITHFLAGS:
      case OP_SUBWITHFLAGS:
      case OP_ANDWITHFLAGS:
      case OP_ANDNWITHFLAGS:
      case OP_ADCWITHFLAGS:
      case OP_ADCZEROWITHFLAGS:
      case OP_SBBWITHFLAGS:
      case OP_NZCVSELECTINCREMENT:
      case OP_BFI:
      case OP_BFXIL:
      case OP_EXTR:
      case OP_SMIN:
      case OP_SMAX:
      case OP_UMIN:
      case OP_UMAX:
      case OP_ABS:
      case OP_POPCOUNT:
      case OP_FINDLSB:
      case OP_FINDMSB:
      case OP_FINDTRAILINGZEROES:
      case OP_COUNTLEADINGZEROES:
      case OP_REV:
      case OP_RBIT:
      case OP_PDEP:
      case OP_PEXT: return H->Size == OpSize::i32Bit ? 32 : 64;
      default: return 64;
      }
    }

    uint16_t ComputeFPRKnownZeroAboveBits(const IRListView& CurrentIR, Ref Node, unsigned Depth = 0) const {
      const uint16_t FullWidth = SupportsSVE256 ? 256 : 128;
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      const auto ScalarAFPKnownZero = [&](uint16_t DstBits, OrderedNodeWrapper NEPSrc) -> uint16_t {
        if (!SupportsAFP) {
          return DstBits;
        }
        // Under FEAT_AFP (FPCR.NEP == 1), scalar FP instructions copy NEPSrc[127:DstBits]
        // into Dst[127:DstBits] and zero [VL-1:128].
        if (Depth < 4 && !NEPSrc.IsInvalid() && !NEPSrc.IsImmediate()) {
          const uint16_t SrcBits = ComputeFPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(NEPSrc), Depth + 1);
          return std::min<uint16_t>(128, std::max(DstBits, SrcBits));
        }
        return 128;
      };
      const auto Insert128KnownZero = [&](uint16_t ElemBits, OrderedNodeWrapper UpperSrc) -> uint16_t {
        if (!SupportsSVE256 && Depth < 4 && !UpperSrc.IsInvalid() && !UpperSrc.IsImmediate()) {
          const uint16_t SrcBits = ComputeFPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(UpperSrc), Depth + 1);
          return std::min<uint16_t>(128, std::max(ElemBits, SrcBits));
        }
        return 128;
      };
      switch (H->Op) {
      case OP_LOADREGISTER: {
        if (const auto* M = GetSRALoadMeta(CurrentIR.GetID(Node).Value); M && M->KnownZeroAboveBits <= FullWidth) {
          return M->KnownZeroAboveBits;
        }
        return FullWidth;
      }
      case OP_LOADMEM:
      case OP_LOADMEMTSO:
      case OP_LOADCONTEXT:
      case OP_LOADCONTEXTINDEXED:
      case OP_VMOV: return static_cast<uint16_t>(IR::OpSizeAsBits(H->Size));
      case OP_VDUPELEMENT: return static_cast<uint16_t>(std::min<uint32_t>(FullWidth, IR::OpSizeAsBits(H->Size)));
      case OP_VDUPFROMGPR:
      case OP_VBROADCASTFROMMEM: return H->Size == OpSize::i256Bit ? FullWidth : 128;
      case OP_VLOADTWOGPRS: return 128;
      case OP_VINSGPR: {
        if (H->Size == OpSize::i256Bit) {
          return FullWidth;
        }
        const auto* Ins = H->C<IROp_VInsGPR>();
        const uint16_t ElemBits = static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize));
        if (H->Size == OpSize::i128Bit && H->ElementSize == OpSize::i64Bit && Ins->DestIdx == 1 && !Ins->Src.IsInvalid() &&
            !Ins->Src.IsImmediate() && Depth < 4 && ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(Ins->Src), Depth + 1) == 0) {
          return 64;
        }
        const uint16_t HighBit = static_cast<uint16_t>(std::min<uint32_t>(128U, (static_cast<uint32_t>(Ins->DestIdx) + 1U) * ElemBits));
        return Insert128KnownZero(HighBit, Ins->DestVector);
      }
      case OP_VEXTR: return H->Size == OpSize::i64Bit ? 64 : (H->Size == OpSize::i256Bit ? FullWidth : 128);
      case OP_VCASTFROMGPR: return static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize));
      case OP_FLOAT_FROMGPR_S:
        // ARM64 scalar scvtf takes a GPR source (no FP Vn), so it zeroes bits [VL-1 : ElementSize].
        return static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize));
      case OP_FLOAT_FTOF:
        return ScalarAFPKnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->C<IROp_Float_FToF>()->Scalar);
      case OP_VFADD:
      case OP_VFSUB:
      case OP_VFMUL:
      case OP_VFDIV:
      case OP_VFSQRT:
      case OP_VFABS:
      case OP_VFRSQRT:
      case OP_VFRECP:
        if (H->Size == H->ElementSize) {
          return ScalarAFPKnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[0]);
        }
        return H->Size == OpSize::i256Bit ? FullWidth : 128;
      case OP_VFMLA:
      case OP_VFMLS:
      case OP_VFNMLA:
      case OP_VFNMLS:
        if (H->Size == H->ElementSize) {
          return ScalarAFPKnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[2]);
        }
        return H->Size == OpSize::i256Bit ? FullWidth : 128;
      case OP_LOADNAMEDVECTORCONSTANT:
        if (H->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
          return 0;
        }
        return H->Size == OpSize::i256Bit ? FullWidth : 128;
      case OP_VECTORIMM:
        if (H->C<IROp_VectorImm>()->Immediate == 0) {
          return 0;
        }
        return H->Size == OpSize::i256Bit ? FullWidth : 128;
      case OP_VXOR:
        if (H->Args[0].ID() == H->Args[1].ID()) {
          return 0;
        }
        return H->Size == OpSize::i256Bit ? FullWidth : 128;
      case OP_VFADDSCALARINSERT:
      case OP_VFSUBSCALARINSERT:
      case OP_VFMULSCALARINSERT:
      case OP_VFDIVSCALARINSERT:
      case OP_VFMINSCALARINSERT:
      case OP_VFMAXSCALARINSERT:
        if (H->Size == H->ElementSize) {
          return ScalarAFPKnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[0]);
        }
        return H->Size == OpSize::i256Bit ? FullWidth : Insert128KnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[0]);
      case OP_VFSQRTSCALARINSERT:
      case OP_VFRSQRTSCALARINSERT:
      case OP_VFRECPSCALARINSERT:
        if (H->Size == H->ElementSize) {
          // Narrowed unary scalar insert reads Args[1] (Vector2) as the scalar input.
          return ScalarAFPKnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[1]);
        }
        return H->Size == OpSize::i256Bit ? FullWidth : Insert128KnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[0]);
      case OP_VFMLASCALARINSERT:
      case OP_VFMLSSCALARINSERT:
      case OP_VFNMLASCALARINSERT:
      case OP_VFNMLSSCALARINSERT:
        if (H->Size == H->ElementSize) {
          // Narrowed scalar FMA copies upper bits from Args[3] (Addend/Va) under FEAT_AFP.
          return ScalarAFPKnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[3]);
        }
        return H->Size == OpSize::i256Bit ? FullWidth : Insert128KnownZero(static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize)), H->Args[0]);
      default: return FullWidth;
      }
    }

    LinearBase ResolveLinearBase64(const IRListView& CurrentIR, OrderedNodeWrapper NodeWrap) const {
      if (NodeWrap.IsInvalid() || NodeWrap.IsImmediate()) {
        return {};
      }

      int64_t Disp = 0;
      OrderedNodeWrapper Cur = NodeWrap;
      for (unsigned Depth = 0; Depth < 4; ++Depth) {
        const auto* H = CurrentIR.GetOp<IROp_Header>(Cur);
        const uint32_t CurID = Cur.ID().Value;

        if (H->Op == OP_FORMCONTEXTADDRESS) {
          return {};
        }

        if (H->Op == OP_COPY) {
          Cur = H->C<IROp_Copy>()->Source;
          continue;
        }

        if (H->Op == OP_PUSH && (H->Size == OpSize::i64Bit || H->Size == OpSize::i32Bit)) {
          const auto* PushOp = H->C<IROp_Push>();
          const uint32_t ValueBytes = IR::OpSizeToSize(PushOp->ValueSize);
          if (!SafeAddDisp(Disp, -static_cast<int64_t>(ValueBytes), Disp)) {
            return {};
          }
          Cur = PushOp->Addr;
          continue;
        }

        if ((H->Op == OP_ADD || H->Op == OP_ADDWITHFLAGS) && H->Size == OpSize::i64Bit) {
          uint64_t C = 0;
          if (TryGetAnyConst(CurrentIR, H->Args[1], C)) {
            if (!SafeAddDisp(Disp, static_cast<int64_t>(C), Disp)) {
              return {};
            }
            Cur = H->Args[0];
            continue;
          }
          if (TryGetAnyConst(CurrentIR, H->Args[0], C)) {
            if (!SafeAddDisp(Disp, static_cast<int64_t>(C), Disp)) {
              return {};
            }
            Cur = H->Args[1];
            continue;
          }
        } else if ((H->Op == OP_SUB || H->Op == OP_SUBWITHFLAGS) && H->Size == OpSize::i64Bit) {
          uint64_t C = 0;
          if (TryGetAnyConst(CurrentIR, H->Args[1], C)) {
            const int64_t SignedC = static_cast<int64_t>(C);
            if (SignedC == std::numeric_limits<int64_t>::min()) {
              return {};
            }
            if (!SafeAddDisp(Disp, -SignedC, Disp)) {
              return {};
            }
            Cur = H->Args[0];
            continue;
          }
        }

        if (H->Op == OP_ENTRYPOINTOFFSET && H->Size == OpSize::i64Bit) {
          int64_t Combined = 0;
          if (!SafeAddDisp(Disp, static_cast<int64_t>(H->C<IROp_EntrypointOffset>()->Offset), Combined)) {
            return {};
          }
          return LinearBase {
            .Kind = BaseKind::Entrypoint,
            .BaseKey = 0,
            .SRAVersion = 0,
            .Disp = Combined,
          };
        }

        uint32_t Reg = 0;
        if (IsSRAGPRLoad(H, Reg)) {
          if (const auto* M = GetSRALoadMeta(CurID); M && M->Base.Kind != BaseKind::Invalid) {
            LinearBase Base = M->Base;
            int64_t Combined = 0;
            if (!SafeAddDisp(Base.Disp, Disp, Combined)) {
              return {};
            }
            Base.Disp = Combined;
            return Base;
          }
        }

        return LinearBase {
          .Kind = BaseKind::SSANode,
          .BaseKey = CurID,
          .SRAVersion = 0,
          .Disp = Disp,
        };
      }

      return LinearBase {
        .Kind = BaseKind::SSANode,
        .BaseKey = Cur.ID().Value,
        .SRAVersion = 0,
        .Disp = Disp,
      };
    }

    bool ResolveDynOffset64(const IRListView& CurrentIR, OrderedNodeWrapper OffsetWrap, MemOffsetType OffsetType, uint8_t OffsetScale,
                            uint32_t& OutDynID, uint32_t& OutDynVer, MemOffsetType& OutDynType, uint8_t& OutDynScale, int64_t& InOutDisp) const {
      if (OffsetWrap.IsInvalid() || OffsetWrap.IsImmediate() || !IsValidOffsetType(OffsetType) || !IsValidOffsetScale(OffsetScale)) {
        return false;
      }

      OrderedNodeWrapper Cur = OffsetWrap;
      MemOffsetType Type = OffsetType;
      for (unsigned Depth = 0; Depth < 4; ++Depth) {
        const auto* H = CurrentIR.GetOp<IROp_Header>(Cur);
        if (H->Op == OP_FORMCONTEXTADDRESS) {
          return false;
        }
        if (H->Op == OP_COPY && (H->Size == OpSize::i64Bit || (Type != MemOffsetType::SXTX && H->Size >= OpSize::i32Bit))) {
          const auto Src = H->C<IROp_Copy>()->Source;
          if (!Src.IsInvalid() && !Src.IsImmediate()) {
            Cur = Src;
            continue;
          }
        }
        if (Type == MemOffsetType::SXTX && H->Size == OpSize::i64Bit) {
          if (H->Op == OP_BFE) {
            const auto* Bfe = H->C<IROp_Bfe>();
            if (Bfe->lsb == 0 && Bfe->Width == 32 && !Bfe->Src.IsInvalid() && !Bfe->Src.IsImmediate()) {
              Cur = Bfe->Src;
              Type = MemOffsetType::UXTW;
              continue;
            }
          } else if (H->Op == OP_SBFE) {
            const auto* Sbfe = H->C<IROp_Sbfe>();
            if (Sbfe->lsb == 0 && Sbfe->Width == 32 && !Sbfe->Src.IsInvalid() && !Sbfe->Src.IsImmediate()) {
              Cur = Sbfe->Src;
              Type = MemOffsetType::SXTW;
              continue;
            }
          }
        }
        break;
      }

      const auto* CurH = CurrentIR.GetOp<IROp_Header>(Cur);
      if (CurH->Op == OP_FORMCONTEXTADDRESS) {
        return false;
      }

      if (Type == MemOffsetType::SXTX) {
        const LinearBase LB = ResolveLinearBase64(CurrentIR, Cur);
        if (LB.Kind == BaseKind::SRAGPR || LB.Kind == BaseKind::SSANode) {
          int64_t ScaledDisp = 0;
          int64_t NewDisp = 0;
          if (!__builtin_mul_overflow(LB.Disp, static_cast<int64_t>(OffsetScale), &ScaledDisp) && SafeAddDisp(InOutDisp, ScaledDisp, NewDisp)) {
            InOutDisp = NewDisp;
            OutDynID = LB.BaseKey;
            OutDynVer = (LB.Kind == BaseKind::SRAGPR) ? LB.SRAVersion : 0;
            OutDynType = MemOffsetType::SXTX;
            OutDynScale = OffsetScale;
            return true;
          }
        }
      }

      OutDynID = Cur.ID().Value;
      OutDynVer = 0;
      uint32_t OffReg = 0;
      if (IsSRAGPRLoad(CurH, OffReg) && (CurH->Size == OpSize::i64Bit || Type != MemOffsetType::SXTX)) {
        if (const auto* M = GetSRALoadMeta(Cur.ID().Value); M && M->Version != 0) {
          if (M->Base.Kind == BaseKind::SRAGPR && M->Base.Disp == 0) {
            OutDynID = M->Base.BaseKey;
            OutDynVer = M->Base.SRAVersion;
          } else {
            OutDynID = OffReg;
            OutDynVer = M->Version;
          }
        }
      }
      OutDynType = Type;
      OutDynScale = OffsetScale;
      return true;
    }

    MemAddr ResolveAddress(const IRListView& CurrentIR, OrderedNodeWrapper AddrWrap, OrderedNodeWrapper OffsetWrap,
                           MemOffsetType OffsetType, uint8_t OffsetScale, int64_t ExtraDisp = 0) const {
      if (AddrWrap.IsInvalid() || AddrWrap.IsImmediate()) {
        return {};
      }

      MemAddr Result {};
      int64_t TotalDisp = 0;
      if (!SafeAddDisp(0, ExtraDisp, TotalDisp)) {
        return {};
      }

      if (!OffsetWrap.IsInvalid()) {
        if (OffsetWrap.IsImmediate()) {
          return {};
        }
        const auto* OffH = CurrentIR.GetOp<IROp_Header>(OffsetWrap);
        if (OffH->Op == OP_INLINECONSTANT) {
          // InlineConstant offsets on LoadMem/StoreMem are pre-scaled byte displacements.
          const int64_t Imm = static_cast<int64_t>(OffH->C<IROp_InlineConstant>()->Constant);
          if (!SafeAddDisp(TotalDisp, Imm, TotalDisp)) {
            return {};
          }
        } else if (OffH->Op == OP_CONSTANT) {
          if (!IsValidOffsetType(OffsetType) || !IsValidOffsetScale(OffsetScale)) {
            return {};
          }
          const uint64_t Raw = OffH->C<IROp_Constant>()->Constant;
          int64_t Extended = 0;
          switch (OffsetType) {
          case MemOffsetType::SXTX: Extended = static_cast<int64_t>(Raw); break;
          case MemOffsetType::UXTW: Extended = static_cast<int64_t>(static_cast<uint32_t>(Raw)); break;
          case MemOffsetType::SXTW: Extended = static_cast<int64_t>(static_cast<int32_t>(Raw)); break;
          default: return {};
          }
          int64_t Scaled = 0;
          if (__builtin_mul_overflow(Extended, static_cast<int64_t>(OffsetScale), &Scaled)) {
            return {};
          }
          if (!SafeAddDisp(TotalDisp, Scaled, TotalDisp)) {
            return {};
          }
        } else {
          if (!ResolveDynOffset64(CurrentIR, OffsetWrap, OffsetType, OffsetScale, Result.DynOffsetID, Result.DynOffsetSRAVersion,
                                  Result.DynOffsetType, Result.DynOffsetScale, TotalDisp)) {
            return {};
          }
          Result.HasDynamicOffset = true;
        }
      }

      // Handle chains of 32-bit wrapped base+const addresses (e.g. 32-bit TSO frames [ebp-0x200]
      // or chained 32-bit add/sub ops) only when no additional 64-bit MemOffset or dynamic offset
      // is added on top.
      if (!Result.HasDynamicOffset && TotalDisp == 0) {
        OrderedNodeWrapper Cur = AddrWrap;
        uint32_t Delta32 = 0;
        bool Matched32 = false;
        for (unsigned Depth = 0; Depth < 4 && !Cur.IsInvalid() && !Cur.IsImmediate(); ++Depth) {
          const auto* CurH = CurrentIR.GetOp<IROp_Header>(Cur);
          if (CurH->Op == OP_COPY) {
            Cur = CurH->C<IROp_Copy>()->Source;
            continue;
          }
          if (CurH->Size != OpSize::i32Bit) {
            break;
          }
          uint64_t C = 0;
          if ((CurH->Op == OP_ADD || CurH->Op == OP_ADDWITHFLAGS) && TryGetAnyConst(CurrentIR, CurH->Args[1], C)) {
            Delta32 += static_cast<uint32_t>(C);
            Cur = CurH->Args[0];
            Matched32 = true;
            continue;
          }
          if ((CurH->Op == OP_ADD || CurH->Op == OP_ADDWITHFLAGS) && TryGetAnyConst(CurrentIR, CurH->Args[0], C)) {
            Delta32 += static_cast<uint32_t>(C);
            Cur = CurH->Args[1];
            Matched32 = true;
            continue;
          }
          if ((CurH->Op == OP_SUB || CurH->Op == OP_SUBWITHFLAGS) && TryGetAnyConst(CurrentIR, CurH->Args[1], C)) {
            Delta32 -= static_cast<uint32_t>(C);
            Cur = CurH->Args[0];
            Matched32 = true;
            continue;
          }
          break;
        }
        if (Matched32 && !Cur.IsInvalid() && !Cur.IsImmediate()) {
          const auto* InnerH = CurrentIR.GetOp<IROp_Header>(Cur);
          if (InnerH->Op != OP_FORMCONTEXTADDRESS) {
            uint32_t Reg = 0;
            const uint32_t InnerID = Cur.ID().Value;
            if (IsSRAGPRLoad(InnerH, Reg)) {
              if (const auto* M = GetSRALoadMeta(InnerID); M && M->Base.Kind == BaseKind::SRAGPR) {
                Result.Kind = BaseKind::SRAGPR;
                Result.BaseKey = M->Base.BaseKey;
                Result.SRAVersion = M->Base.SRAVersion;
                Delta32 += static_cast<uint32_t>(M->Base.Disp);
              } else if (M && M->Version != 0) {
                Result.Kind = BaseKind::SRAGPR;
                Result.BaseKey = Reg;
                Result.SRAVersion = M->Version;
              } else {
                Result.Kind = BaseKind::SSANode;
                Result.BaseKey = InnerID;
                Result.SRAVersion = 0;
              }
            } else {
              Result.Kind = BaseKind::SSANode;
              Result.BaseKey = InnerID;
              Result.SRAVersion = 0;
            }
            Result.Disp = static_cast<int64_t>(Delta32);
            Result.Is32BitWrap = true;
            return Result;
          }
        }
      }

      const LinearBase Base = ResolveLinearBase64(CurrentIR, AddrWrap);
      if (Base.Kind == BaseKind::Invalid) {
        return {};
      }
      int64_t Combined = 0;
      if (!SafeAddDisp(Base.Disp, TotalDisp, Combined)) {
        return {};
      }

      // Peel one 64-bit affine [Base + Index*Scale] term from AddShift(LSL) or 2-reg Add
      // so consecutive indexed struct/array accesses ([rdi+rcx*scale+0], [rdi+rcx*scale+4])
      // share a single canonical (Base, DynOffset, Scale) anchor.
      if (!Result.HasDynamicOffset && Base.Kind == BaseKind::SSANode && Base.BaseKey != 0) {
        OrderedNodeWrapper StopWrap {};
        StopWrap.NodeOffset = static_cast<uint32_t>(Base.BaseKey * sizeof(OrderedNode));
        const auto* StopH = CurrentIR.GetOp<IROp_Header>(StopWrap);

        OrderedNodeWrapper BaseArg {};
        OrderedNodeWrapper IdxArg {};
        uint8_t AffineScale = 1;
        bool MatchedAffine = false;

        if (StopH->Op == OP_ADDSHIFT && StopH->Size == OpSize::i64Bit) {
          const auto* AddSh = StopH->C<IROp_AddShift>();
          if (AddSh->Shift == ShiftType::LSL && AddSh->ShiftAmount <= 4 && !AddSh->Src1.IsInvalid() && !AddSh->Src1.IsImmediate() &&
              !AddSh->Src2.IsInvalid() && !AddSh->Src2.IsImmediate()) {
            BaseArg = AddSh->Src1;
            IdxArg = AddSh->Src2;
            AffineScale = static_cast<uint8_t>(1U << AddSh->ShiftAmount);
            MatchedAffine = true;
          }
        } else if ((StopH->Op == OP_ADD || StopH->Op == OP_ADDWITHFLAGS) && StopH->Size == OpSize::i64Bit && !StopH->Args[0].IsInvalid() &&
                   !StopH->Args[0].IsImmediate() && !StopH->Args[1].IsInvalid() && !StopH->Args[1].IsImmediate()) {
          auto TryPeelConstLshl = [&](OrderedNodeWrapper Arg, OrderedNodeWrapper& OutIdx, uint8_t& OutScale) -> bool {
            const auto* AH = CurrentIR.GetOp<IROp_Header>(Arg);
            if (AH->Op == OP_LSHL && AH->Size == OpSize::i64Bit && !AH->Args[0].IsInvalid() && !AH->Args[0].IsImmediate()) {
              uint64_t Sh = 0;
              if (TryGetAnyConst(CurrentIR, AH->Args[1], Sh) && Sh >= 1 && Sh <= 4) {
                OutIdx = AH->Args[0];
                OutScale = static_cast<uint8_t>(1U << Sh);
                return true;
              }
            }
            return false;
          };
          auto Is32BitExt = [&](OrderedNodeWrapper Arg) -> bool {
            const auto* AH = CurrentIR.GetOp<IROp_Header>(Arg);
            if (AH->Size != OpSize::i64Bit) {
              return false;
            }
            if (AH->Op == OP_BFE) {
              const auto* Bfe = AH->C<IROp_Bfe>();
              return Bfe->lsb == 0 && Bfe->Width == 32;
            }
            if (AH->Op == OP_SBFE) {
              const auto* Sbfe = AH->C<IROp_Sbfe>();
              return Sbfe->lsb == 0 && Sbfe->Width == 32;
            }
            return false;
          };

          if (TryPeelConstLshl(StopH->Args[1], IdxArg, AffineScale)) {
            BaseArg = StopH->Args[0];
            MatchedAffine = true;
          } else if (TryPeelConstLshl(StopH->Args[0], IdxArg, AffineScale)) {
            BaseArg = StopH->Args[1];
            MatchedAffine = true;
          } else if (Is32BitExt(StopH->Args[1]) && !Is32BitExt(StopH->Args[0])) {
            BaseArg = StopH->Args[0];
            IdxArg = StopH->Args[1];
            AffineScale = 1;
            MatchedAffine = true;
          } else if (Is32BitExt(StopH->Args[0]) && !Is32BitExt(StopH->Args[1])) {
            BaseArg = StopH->Args[1];
            IdxArg = StopH->Args[0];
            AffineScale = 1;
            MatchedAffine = true;
          } else {
            const auto* A1H = CurrentIR.GetOp<IROp_Header>(StopH->Args[1]);
            if (A1H->Op == OP_ENTRYPOINTOFFSET) {
              BaseArg = StopH->Args[1];
              IdxArg = StopH->Args[0];
            } else {
              BaseArg = StopH->Args[0];
              IdxArg = StopH->Args[1];
            }
            AffineScale = 1;
            MatchedAffine = true;
          }
        }

        if (MatchedAffine) {
          const LinearBase AffineBase = ResolveLinearBase64(CurrentIR, BaseArg);
          int64_t AffineDisp = Combined;
          uint32_t DynID = 0;
          uint32_t DynVer = 0;
          MemOffsetType DynType = MemOffsetType::SXTX;
          uint8_t DynScale = 1;
          if (AffineBase.Kind != BaseKind::Invalid && SafeAddDisp(AffineDisp, AffineBase.Disp, AffineDisp) &&
              ResolveDynOffset64(CurrentIR, IdxArg, MemOffsetType::SXTX, AffineScale, DynID, DynVer, DynType, DynScale, AffineDisp)) {
            Result.Kind = AffineBase.Kind;
            Result.BaseKey = AffineBase.BaseKey;
            Result.SRAVersion = AffineBase.SRAVersion;
            Result.Disp = AffineDisp;
            Result.HasDynamicOffset = true;
            Result.DynOffsetID = DynID;
            Result.DynOffsetSRAVersion = DynVer;
            Result.DynOffsetType = DynType;
            Result.DynOffsetScale = DynScale;
            CanonicalizeCommutativeDynAddr(Result);
            return Result;
          }
        }
      }

      Result.Kind = Base.Kind;
      Result.BaseKey = Base.BaseKey;
      Result.SRAVersion = Base.SRAVersion;
      Result.Disp = Combined;
      CanonicalizeCommutativeDynAddr(Result);
      return Result;
    }

    bool AllFPRUsesOnlyReadLowBits(const IRListView& CurrentIR, Ref LoadNode, uint32_t ExpectedUsesAfter, NodeIterator SearchStart,
                                   OpSize LoadSize, uint16_t EntryKnownZeroAboveBits) const {
      if (ExpectedUsesAfter == 0) {
        return true;
      }
      const NodeID LoadID = CurrentIR.GetID(LoadNode);
      if (LoadID.Value >= Nodes.size() || Nodes[LoadID.Value].UseStamp != BlockStamp || Nodes[LoadID.Value].UseCount < ExpectedUsesAfter) {
        return false;
      }
      uint32_t SeenUses = 0;
      for (auto It = SearchStart; It != CurrentIR.end(); ++It) {
        auto [Node, Op] = It();
        const uint8_t NumArgs = IR::GetArgs(Op->Op);
        for (uint8_t i = 0; i < NumArgs; ++i) {
          if (Op->Args[i].ID() == LoadID) {
            if (!FPRUseOnlyReadsLowBits(Op, i, LoadSize, EntryKnownZeroAboveBits, SupportsAFP)) {
              return false;
            }
            ++SeenUses;
          }
        }
        if (SeenUses == ExpectedUsesAfter) {
          return true;
        }
      }
      return false;
    }

    bool PressureWithinBudget(RegClass Class, uint32_t StartGlobalIdx, uint32_t EndGlobalIdx, uint16_t BudgetOverride = 0) const {
      if (EndGlobalIdx <= StartGlobalIdx || StartGlobalIdx < CurrentBlockStartOpIdx) {
        return true;
      }
      const uint32_t StartLocal = StartGlobalIdx - CurrentBlockStartOpIdx;
      const uint32_t EndLocal = std::min<uint32_t>(EndGlobalIdx - CurrentBlockStartOpIdx, CurrentBlockOpCount);
      const auto& LiveVec = (Class == RegClass::GPR) ? LiveGPR : LiveFPR;
      const uint16_t Budget = std::max<uint16_t>((Class == RegClass::GPR) ? MaxLiveGPRBudget : MaxLiveFPRBudget, BudgetOverride);
      for (uint32_t k = StartLocal; k < EndLocal; ++k) {
        if (LiveVec[k] + 1 > Budget) {
          return false;
        }
      }
      return true;
    }

    void AddPressureRange(RegClass Class, uint32_t StartGlobalIdx, uint32_t EndGlobalIdx) {
      if (EndGlobalIdx <= StartGlobalIdx || StartGlobalIdx < CurrentBlockStartOpIdx) {
        return;
      }
      const uint32_t StartLocal = StartGlobalIdx - CurrentBlockStartOpIdx;
      const uint32_t EndLocal = std::min<uint32_t>(EndGlobalIdx - CurrentBlockStartOpIdx, CurrentBlockOpCount);
      auto& LiveVec = (Class == RegClass::GPR) ? LiveGPR : LiveFPR;
      for (uint32_t k = StartLocal; k < EndLocal; ++k) {
        ++LiveVec[k];
      }
    }

    void SubPressureRange(RegClass Class, uint32_t StartGlobalIdx, uint32_t EndGlobalIdx) {
      if (EndGlobalIdx <= StartGlobalIdx || StartGlobalIdx < CurrentBlockStartOpIdx) {
        return;
      }
      const uint32_t StartLocal = StartGlobalIdx - CurrentBlockStartOpIdx;
      const uint32_t EndLocal = std::min<uint32_t>(EndGlobalIdx - CurrentBlockStartOpIdx, CurrentBlockOpCount);
      auto& LiveVec = (Class == RegClass::GPR) ? LiveGPR : LiveFPR;
      for (uint32_t k = StartLocal; k < EndLocal; ++k) {
        if (LiveVec[k] > 0) {
          --LiveVec[k];
        }
      }
    }

    // Checks if extending Entry's local SSA ValueNode to TargetEndOpIdx is acceptable under dynamic
    // register-pressure and SRA-coalescing guards. Does NOT mutate tracking state; call
    // CommitLiveRangeExtension on hit.
    // When ReplacesSameClassLoad is true (DirectValue forwarding), eliminating the LoadMem frees
    // one same-class dynamic register over [CurrentOpIdx, TargetEndOpIdx), so net pressure only
    // increases over [ValLastUse, min(TargetEndOpIdx, CurrentOpIdx)).
    bool CanExtendValue(const IRListView& CurrentIR, const CacheEntry& Entry, uint32_t CurrentOpIdx, uint32_t TargetEndOpIdx,
                        uint32_t& OutPressureStartIdx, bool ReplacesSameClassLoad = false) const {
      OutPressureStartIdx = TargetEndOpIdx;
      if (!Entry.ValueNode) {
        return false;
      }
      if (Entry.IsConst) {
        return true;
      }

      const uint32_t ValID = Entry.ValueNodeID;
      const uint32_t ValDefIdx = (ValID < Nodes.size()) ? Nodes[ValID].DefOpIdx : 0;
      const uint32_t ValLastUse = (ValID < Nodes.size()) ? Nodes[ValID].LastUseOpIdx : 0;
      if (ValDefIdx < CurrentBlockStartOpIdx || ValLastUse < CurrentBlockStartOpIdx) {
        return false;
      }

      if (ValLastUse >= TargetEndOpIdx) {
        // Already live at or past TargetEndOpIdx: zero extra register pressure.
        return true;
      }

      const auto* ValH = CurrentIR.GetOp<IROp_Header>(Entry.ValueNode);
      bool IsUnmodifiedSRA = false;
      bool IsOverwrittenSRA = false;
      uint32_t SRAReg = 0;
      if (Entry.Class == RegClass::GPR && IsSRAGPRLoad(ValH, SRAReg)) {
        const auto* M = GetSRALoadMeta(ValID);
        if (M && M->Version != 0 && M->Version == GPRVersion[SRAReg]) {
          IsUnmodifiedSRA = true;
        } else {
          IsOverwrittenSRA = true;
        }
      } else if (Entry.Class == RegClass::FPR && IsSRAFPRLoad(ValH, SRAReg)) {
        const auto* M = GetSRALoadMeta(ValID);
        if (M && M->Version != 0 && M->Version == FPRVersion[SRAReg]) {
          IsUnmodifiedSRA = true;
        } else {
          IsOverwrittenSRA = true;
        }
      }

      if (IsUnmodifiedSRA) {
        // Coalesces into fixed SRA register at CurrentOpIdx (zero dynamic register pressure, zero extra mov).
        return true;
      }

      if (Entry.Class == RegClass::GPR && IsValueLiveInPFAF(CurrentIR, Entry.ValueNode, ValID, TargetEndOpIdx)) {
        // Value is already tied to a live fixed PF/AF SRA register through TargetEndOpIdx:
        // zero dynamic register pressure and zero coalescing penalty even if its GPR was overwritten.
        return true;
      }

      if (IsOverwrittenSRA || Entry.WasResolvedFromSRA) {
        // Extending across an SRA overwrite breaks coalescing and forces RegisterAllocationPass to
        // materialize a temporary copy (often +1..+2 mov instructions replacing 1 load). Values
        // resolved from an SRA StoreRegister may still forward when already live past TargetEndOpIdx
        // or rematerializable as a single-instruction constant (handled before CanExtendValue).
        return false;
      }

      const uint32_t MaxDist = (Entry.Class == RegClass::GPR) ? MaxGPRLiveRangeExt : MaxFPRLiveRangeExt;
      const uint32_t Distance = (CurrentOpIdx > ValLastUse) ? (CurrentOpIdx - ValLastUse) : 0;
      if (Distance > MaxDist) {
        return false;
      }

      const uint32_t CheckEndOpIdx = ReplacesSameClassLoad ? std::min(TargetEndOpIdx, CurrentOpIdx) : TargetEndOpIdx;
      uint16_t BudgetOverride = 0;
      if (ReplacesSameClassLoad && TargetEndOpIdx > CurrentOpIdx && Distance <= 4 && CurrentOpIdx >= CurrentBlockStartOpIdx) {
        const uint32_t CurLocal = CurrentOpIdx - CurrentBlockStartOpIdx;
        if (CurLocal < CurrentBlockOpCount) {
          // For an immediate/near-immediate same-class store->load replacement, keeping Entry live
          // across the short gap without exceeding the pressure already present at the load itself
          // never raises peak register pressure in the block.
          const auto& LiveVec = (Entry.Class == RegClass::GPR) ? LiveGPR : LiveFPR;
          BudgetOverride = LiveVec[CurLocal];
        }
      }
      if (!PressureWithinBudget(Entry.Class, ValLastUse, CheckEndOpIdx, BudgetOverride)) {
        return false;
      }

      OutPressureStartIdx = ValLastUse;
      return true;
    }

    // Checks if Entry's value can be sourced either via its local SSA ValueNode (preferred when
    // intra-block and within register-pressure budget) or via a live SRA register (zero dynamic
    // register pressure; works both intra-block over budget and cross-block).
    bool CanSourceEntryValue(const IRListView& CurrentIR, const CacheEntry& Entry, uint32_t CurrentOpIdx, uint32_t TargetEndOpIdx,
                             bool& OutUseSRA, uint32_t& OutPressureStartIdx, bool ReplacesSameClassLoad = false) const {
      OutUseSRA = false;
      OutPressureStartIdx = TargetEndOpIdx;
      if (Entry.ValueNode != nullptr) {
        if (Entry.IsConst && !Entry.WasResolvedFromSRA) {
          return true;
        }
        const uint32_t ValID = Entry.ValueNodeID;
        if (ValID < Nodes.size() && Nodes[ValID].DefOpIdx >= CurrentBlockStartOpIdx && Nodes[ValID].LastUseOpIdx >= TargetEndOpIdx) {
          // Local SSA value is already live across TargetEndOpIdx: zero extension and zero new ops.
          return true;
        }
        if (HasLiveValueSRA(Entry)) {
          // Prefer a live SRA register over extending a local SSA live range: zero dynamic register
          // pressure and avoids conflicting with intervening LoadRegister ops of the same SRA reg.
          OutUseSRA = true;
          OutPressureStartIdx = TargetEndOpIdx;
          return true;
        }
        if (CanExtendValue(CurrentIR, Entry, CurrentOpIdx, TargetEndOpIdx, OutPressureStartIdx, ReplacesSameClassLoad)) {
          return true;
        }
        return false;
      }
      if (HasLiveValueSRA(Entry)) {
        OutUseSRA = true;
        OutPressureStartIdx = TargetEndOpIdx;
        return true;
      }
      return false;
    }

    void CommitLiveRangeExtension(const CacheEntry& Entry, uint32_t PressureStartIdx, uint32_t NewLastUse,
                                  uint32_t ReplacedLoadStartIdx = std::numeric_limits<uint32_t>::max(), uint32_t ReplacedLoadEndIdx = 0) {
      if (Entry.IsConst || !Entry.ValueNode) {
        return;
      }
      const uint32_t ValID = Entry.ValueNodeID;
      EnsureNodeTables(ValID + 1);
      const uint32_t EffectiveStart = std::max(PressureStartIdx, Nodes[ValID].LastUseOpIdx);
      if (ReplacedLoadEndIdx > ReplacedLoadStartIdx) {
        // Exact net delta when replacing a same-class load over [ReplacedLoadStartIdx, ReplacedLoadEndIdx):
        // +1 on [EffectiveStart, NewLastUse) minus [ReplacedLoadStartIdx, ReplacedLoadEndIdx),
        // -1 on [ReplacedLoadStartIdx, min(EffectiveStart, ReplacedLoadEndIdx)).
        if (NewLastUse > EffectiveStart) {
          AddPressureRange(Entry.Class, EffectiveStart, std::min(NewLastUse, ReplacedLoadStartIdx));
          if (NewLastUse > ReplacedLoadEndIdx) {
            AddPressureRange(Entry.Class, std::max(EffectiveStart, ReplacedLoadEndIdx), NewLastUse);
          }
        }
        SubPressureRange(Entry.Class, ReplacedLoadStartIdx, std::min(EffectiveStart, ReplacedLoadEndIdx));
      } else if (NewLastUse > EffectiveStart) {
        AddPressureRange(Entry.Class, EffectiveStart, NewLastUse);
      }
      if (NewLastUse > Nodes[ValID].LastUseOpIdx) {
        Nodes[ValID].LastUseOpIdx = NewLastUse;
      }
    }

    enum class SourceMode : uint8_t {
      None,
      LocalSSA,
      LiveSRA,
      NewConst,
    };

    struct SourceSpec {
      const CacheEntry* Entry {nullptr};
      SourceMode Mode {SourceMode::None};
      uint32_t PressureStartIdx {0};
      uint64_t ConstVal {0};
    };

    bool CanSourceEntryAsReg(const IRListView& CurrentIR, const CacheEntry& E, uint32_t CurrentOpIdx, uint32_t TargetEndOpIdx,
                             SourceSpec& OutSpec) const {
      OutSpec = SourceSpec {.Entry = &E, .Mode = SourceMode::None, .PressureStartIdx = TargetEndOpIdx, .ConstVal = 0};

      if (E.Class == RegClass::GPR && E.IsConst) {
        if (!E.WasResolvedFromSRA && E.ValueNode != nullptr && !E.IsInlineConst) {
          OutSpec.Mode = SourceMode::LocalSSA;
          return true;
        }
        if (HasLiveValueSRA(E)) {
          OutSpec.Mode = SourceMode::LiveSRA;
          return true;
        }
        return false;
      }

      if (E.IsInlineConst && !HasLiveValueSRA(E)) {
        return false;
      }

      bool UseSRA = false;
      uint32_t PStart = TargetEndOpIdx;
      if (!CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, TargetEndOpIdx, UseSRA, PStart)) {
        return false;
      }
      if (!UseSRA && E.ValueNode != nullptr) {
        const auto* ValH = CurrentIR.GetOp<IROp_Header>(E.ValueNode);
        if (ValH->Op == OP_INLINECONSTANT || ValH->Op == OP_INLINEENTRYPOINTOFFSET) {
          return false;
        }
      }
      OutSpec.Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA;
      OutSpec.PressureStartIdx = PStart;
      return true;
    }

    struct LiveRangeExt {
      RegClass Class {RegClass::Invalid};
      uint32_t ValueNodeID {0};
      uint32_t StartIdx {0};
      uint32_t EndIdx {0};
    };

    bool CheckCombinedPressure(const LiveRangeExt* Exts, size_t NumExts, uint32_t CurrentOpIdx, uint16_t ExtraTempGPR) const {
      // Deduplicate extensions targeting the same SSA ValueNodeID.
      std::array<LiveRangeExt, 4> Unique {};
      size_t NumUnique = 0;
      uint32_t MinStart = std::numeric_limits<uint32_t>::max();
      uint32_t MaxEnd = 0;

      for (size_t i = 0; i < NumExts; ++i) {
        const auto& E = Exts[i];
        if (E.Class == RegClass::Invalid || E.EndIdx <= E.StartIdx || E.StartIdx < CurrentBlockStartOpIdx) {
          continue;
        }
        bool Merged = false;
        for (size_t j = 0; j < NumUnique; ++j) {
          if (Unique[j].Class == E.Class && Unique[j].ValueNodeID == E.ValueNodeID) {
            Unique[j].StartIdx = std::min(Unique[j].StartIdx, E.StartIdx);
            Unique[j].EndIdx = std::max(Unique[j].EndIdx, E.EndIdx);
            Merged = true;
            break;
          }
        }
        if (!Merged && NumUnique < Unique.size()) {
          Unique[NumUnique++] = E;
        }
        MinStart = std::min(MinStart, E.StartIdx);
        MaxEnd = std::max(MaxEnd, E.EndIdx);
      }

      if (NumUnique > 0) {
        const uint32_t SLocal = MinStart - CurrentBlockStartOpIdx;
        const uint32_t ELocal = std::min<uint32_t>(MaxEnd - CurrentBlockStartOpIdx, CurrentBlockOpCount);
        for (uint32_t k = SLocal; k < ELocal; ++k) {
          const uint32_t GlobalK = CurrentBlockStartOpIdx + k;
          uint16_t AddGPR = 0;
          uint16_t AddFPR = 0;
          for (size_t j = 0; j < NumUnique; ++j) {
            if (GlobalK >= Unique[j].StartIdx && GlobalK < Unique[j].EndIdx) {
              if (Unique[j].Class == RegClass::GPR) {
                ++AddGPR;
              } else {
                ++AddFPR;
              }
            }
          }
          if (AddGPR > 0 && LiveGPR[k] + AddGPR > MaxLiveGPRBudget) {
            return false;
          }
          if (AddFPR > 0 && LiveFPR[k] + AddFPR > MaxLiveFPRBudget) {
            return false;
          }
        }
      }

      if (ExtraTempGPR > 0 && CurrentOpIdx >= CurrentBlockStartOpIdx) {
        const uint32_t CurLocal = CurrentOpIdx - CurrentBlockStartOpIdx;
        if (CurLocal < CurrentBlockOpCount) {
          uint16_t AddGPRAtCur = ExtraTempGPR;
          for (size_t j = 0; j < NumUnique; ++j) {
            if (Unique[j].Class == RegClass::GPR && CurrentOpIdx >= Unique[j].StartIdx && CurrentOpIdx < Unique[j].EndIdx) {
              ++AddGPRAtCur;
            }
          }
          if (LiveGPR[CurLocal] + AddGPRAtCur > MaxLiveGPRBudget) {
            return false;
          }
        }
      }
      return true;
    }

    enum class ForwardAction : uint8_t {
      None,
      DirectValue,
      NewConstant,
      NewEntrypointOffset,
      EmitBfe,
      EmitSbfe,
      EmitVMov,
      EmitZeroVector,
      EmitVCastFromGPR,
      EmitVExtractToGPR,
      EmitVDupFromGPR,
      EmitVDupElement,
    };

    // True iff LoadNode has a single in-block user: a 64-bit Sub/Xor comparing it against an
    // EntrypointOffset with the exact same ExpectedOffset, feeding a non-NZCV CondJump against 0.
    // Forwarding an EntrypointOffset in this case lets the entire verified-return guard fold away.
    bool IsOnlyUsedBySameEntrypointCompare(const IRListView& CurrentIR, Ref LoadNode, uint32_t ExpectedUsesAfter, NodeIterator AfterLoadIt,
                                           uint64_t ExpectedOffset) const {
      if (!LoadNode || ExpectedUsesAfter != 1) {
        return false;
      }
      const NodeID LoadID = CurrentIR.GetID(LoadNode);
      for (auto It = AfterLoadIt; It != CurrentIR.end(); ++It) {
        auto [UseNode, UseOp] = It();
        const uint8_t NumArgs = IR::GetArgs(UseOp->Op);
        for (uint8_t a = 0; a < NumArgs; ++a) {
          if (UseOp->Args[a].ID() != LoadID) {
            continue;
          }
          if ((UseOp->Op != OP_SUB && UseOp->Op != OP_XOR) || UseOp->Size != OpSize::i64Bit || UseNode->GetUses() != 1) {
            return false;
          }
          const auto OtherArg = UseOp->Args[1 - a];
          if (OtherArg.IsInvalid() || OtherArg.IsImmediate()) {
            return false;
          }
          const auto* OtherH = CurrentIR.GetOp<IROp_Header>(OtherArg);
          if (OtherH->Op != OP_ENTRYPOINTOFFSET || OtherH->Size != OpSize::i64Bit || OtherH->C<IROp_EntrypointOffset>()->Offset != ExpectedOffset) {
            return false;
          }
          const NodeID CmpID = CurrentIR.GetID(UseNode);
          auto NextUseIt = It;
          ++NextUseIt;
          for (; NextUseIt != CurrentIR.end(); ++NextUseIt) {
            auto [JNode, JOp] = NextUseIt();
            if (JOp->Op == OP_CONDJUMP) {
              const auto* CJ = JOp->C<IROp_CondJump>();
              uint64_t Cmp2Val = 0;
              return !CJ->FromNZCV && (CJ->Cond == CondClass::NEQ || CJ->Cond == CondClass::EQ) && CJ->CompareSize == OpSize::i64Bit &&
                     CJ->Cmp1.ID() == CmpID && TryGetAnyConst(CurrentIR, CJ->Cmp2, Cmp2Val) && Cmp2Val == 0;
            }
            const uint8_t JArgs = IR::GetArgs(JOp->Op);
            for (uint8_t j = 0; j < JArgs; ++j) {
              if (JOp->Args[j].ID() == CmpID) {
                return false;
              }
            }
          }
          return false;
        }
      }
      return false;
    }

    struct ForwardPlan {
      ForwardAction Action {ForwardAction::None};
      SourceSpec Src1 {};
      uint64_t ConstVal {0};
      OpSize OpSizeArg {OpSize::iInvalid};
      OpSize ElemSizeArg {OpSize::iInvalid};
      OpSize SignedDestSize {OpSize::iInvalid};
      uint8_t Width {0};
      uint8_t Lsb {0};
      uint8_t ElemIdx {0};
      uint8_t ExtraTempGPR {0};
    };

    void CollectPlanPressureExts(const ForwardPlan& Plan, uint32_t CurrentOpIdx, uint32_t /*LoadLastUse*/, LiveRangeExt* OutExts,
                                 size_t& InOutCount, size_t MaxExts, uint16_t& InOutTempGPR) const {
      // Both DirectValue (replaces a same-class load over [CurrentOpIdx, LoadLastUse)) and Emit*
      // plans (read Src1 at CurrentOpIdx) only increase pressure up to CurrentOpIdx.
      const uint32_t Src1End = CurrentOpIdx;
      const SourceSpec& S = Plan.Src1;
      if (S.Mode == SourceMode::LocalSSA && S.Entry != nullptr && !S.Entry->IsConst && S.Entry->ValueNode != nullptr &&
          Src1End > S.PressureStartIdx && InOutCount < MaxExts) {
        OutExts[InOutCount++] = LiveRangeExt {
          .Class = S.Entry->Class,
          .ValueNodeID = S.Entry->ValueNodeID,
          .StartIdx = S.PressureStartIdx,
          .EndIdx = Src1End,
        };
      }
      InOutTempGPR = static_cast<uint16_t>(InOutTempGPR + Plan.ExtraTempGPR);
    }

    ForwardPlan FindForwardPlan(const IRListView& CurrentIR, const MemAddr& LoadAddr, RegClass LoadClass, OpSize LoadSize, bool LoadIsTSO,
                                bool IsSigned, OpSize SignedDestSize, Ref LoadNode, uint32_t ExpectedUsesAfter, NodeIterator AfterLoadIt,
                                uint32_t CurrentOpIdx, uint32_t LoadLastUse) const {
      if (!LoadAddr.IsValid()) {
        return {};
      }

      const uint32_t LoadBytes = IR::OpSizeToSize(LoadSize);
      const uint32_t LoadBits = IR::OpSizeAsBits(LoadSize);
      const uint32_t DirectTargetEnd = std::max(CurrentOpIdx, LoadLastUse);

      // Search newest-to-oldest (most recent matching entry first).
      for (int i = static_cast<int>(NumCacheEntries) - 1; i >= 0; --i) {
        const CacheEntry& E = Cache[i];
        if (LoadIsTSO && !E.IsTSO) {
          continue;
        }
        uint32_t ByteDelta = 0;
        if (!ContainsAccess(E, LoadAddr, LoadBytes, ByteDelta)) {
          continue;
        }

        const uint8_t BitOffset = static_cast<uint8_t>(ByteDelta * 8);

        // Same-class GPR -> GPR.
        if (LoadClass == RegClass::GPR && E.Class == RegClass::GPR) {
          if (IsSigned) {
            if (E.IsConst) {
              const uint64_t Shifted = (BitOffset >= 64) ? 0ULL : (E.ConstVal >> BitOffset);
              const uint64_t SExt = SignExtendBits(Shifted, LoadBits, SignedDestSize);
              if (!E.WasResolvedFromSRA && E.ValueNode != nullptr && !E.IsInlineConst && BitOffset == 0 && SExt == E.ConstVal) {
                return ForwardPlan {
                  .Action = ForwardAction::DirectValue,
                  .Src1 = SourceSpec {.Entry = &E, .Mode = SourceMode::LocalSSA, .PressureStartIdx = DirectTargetEnd},
                };
              }
              if (IsSingleInsnConst(SExt)) {
                return ForwardPlan {.Action = ForwardAction::NewConstant, .ConstVal = SExt};
              }
              if (E.IsInlineConst && !HasLiveValueSRA(E)) {
                continue;
              }
            }

            if (E.KnownZeroAboveBits <= BitOffset) {
              return ForwardPlan {.Action = ForwardAction::NewConstant, .ConstVal = 0};
            }

            // A wider field already contains copies of the same sign bit.
            // The destination width still matters: W writes clear the high word.
            if (BitOffset == 0 && E.KnownSignExtFromBits != 0 && E.KnownSignExtFromBits <= LoadBits && E.KnownSignExtDestSize == SignedDestSize) {
              bool UseSRA = false;
              uint32_t PStart = DirectTargetEnd;
              if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, UseSRA, PStart, /*ReplacesSameClassLoad=*/true)) {
                return ForwardPlan {
                  .Action = ForwardAction::DirectValue,
                  .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
                };
              }
              continue;
            }

            if (SignedDestSize == OpSize::i32Bit && static_cast<uint32_t>(BitOffset) + LoadBits > 32) {
              continue;
            }

            bool UseSRA = false;
            uint32_t PStart = CurrentOpIdx;
            if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, UseSRA, PStart)) {
              return ForwardPlan {
                .Action = ForwardAction::EmitSbfe,
                .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
                .OpSizeArg = SignedDestSize,
                .Width = static_cast<uint8_t>(LoadBits),
                .Lsb = BitOffset,
              };
            }
            continue;
          }

          // Unsigned / normal GPR load.
          if (E.IsEntrypointOffset && BitOffset == 0 && LoadSize == OpSize::i64Bit && E.Size == OpSize::i64Bit &&
              IsOnlyUsedBySameEntrypointCompare(CurrentIR, LoadNode, ExpectedUsesAfter, AfterLoadIt, E.ConstVal)) {
            return ForwardPlan {.Action = ForwardAction::NewEntrypointOffset, .ConstVal = E.ConstVal};
          }

          if (E.IsConst) {
            const uint64_t Shifted = (BitOffset >= 64) ? 0ULL : (E.ConstVal >> BitOffset);
            const uint64_t Masked = Shifted & LowBitsMask(LoadBits);
            if (!E.WasResolvedFromSRA && E.ValueNode != nullptr && !E.IsInlineConst && BitOffset == 0 && Masked == E.ConstVal) {
              return ForwardPlan {
                .Action = ForwardAction::DirectValue,
                .Src1 = SourceSpec {.Entry = &E, .Mode = SourceMode::LocalSSA, .PressureStartIdx = DirectTargetEnd},
              };
            }
            if (IsSingleInsnConst(Masked)) {
              return ForwardPlan {.Action = ForwardAction::NewConstant, .ConstVal = Masked};
            }
            if (E.IsInlineConst && !HasLiveValueSRA(E)) {
              continue;
            }
          }

          if (E.KnownZeroAboveBits <= BitOffset) {
            return ForwardPlan {.Action = ForwardAction::NewConstant, .ConstVal = 0};
          }

          if (BitOffset == 0 && E.KnownZeroAboveBits <= LoadBits) {
            bool UseSRA = false;
            uint32_t PStart = DirectTargetEnd;
            if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, UseSRA, PStart, /*ReplacesSameClassLoad=*/true)) {
              return ForwardPlan {
                .Action = ForwardAction::DirectValue,
                .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
              };
            }
            continue;
          }

          bool UseSRA = false;
          uint32_t PStart = CurrentOpIdx;
          if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, UseSRA, PStart)) {
            return ForwardPlan {
              .Action = ForwardAction::EmitBfe,
              .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
              .OpSizeArg = OpSize::i64Bit,
              .Width = static_cast<uint8_t>(LoadBits),
              .Lsb = BitOffset,
            };
          }
          continue;
        }

        // The zeroed tail needs no sub-vector extract. Only extend this to
        // nonzero offsets in the local, non-TSO writable window so we keep
        // ordered reloads and their barriers intact.
        if (LoadClass == RegClass::FPR && E.Class == RegClass::FPR) {
          if (E.KnownZeroAboveBits <= BitOffset && (ByteDelta == 0 || E.ProvenWritable)) {
            return ForwardPlan {.Action = ForwardAction::EmitZeroVector};
          }
          if (ByteDelta != 0) {
            continue;
          }

          const uint16_t MaxArchBits = SupportsSVE256 ? 256 : 128;
          const bool UpperClean = (E.KnownZeroAboveBits <= LoadBits) || (LoadBits >= MaxArchBits);
          if (UpperClean) {
            bool UseSRA = false;
            uint32_t PStart = DirectTargetEnd;
            if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, UseSRA, PStart, /*ReplacesSameClassLoad=*/true)) {
              return ForwardPlan {
                .Action = ForwardAction::DirectValue,
                .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
              };
            }
            continue;
          }

          // Upper lanes may be dirty: check if all consumers strictly preserve result bits.
          if (LoadNode && AllFPRUsesOnlyReadLowBits(CurrentIR, LoadNode, ExpectedUsesAfter, AfterLoadIt, LoadSize, E.KnownZeroAboveBits)) {
            bool UseSRA = false;
            uint32_t PStart = DirectTargetEnd;
            if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, UseSRA, PStart, /*ReplacesSameClassLoad=*/true)) {
              return ForwardPlan {
                .Action = ForwardAction::DirectValue,
                .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
              };
            }
            continue;
          }

          // Single-instruction VMov zero-extension is available for i64Bit (mov dD, dS)
          // and i128Bit on SVE256 (mov qD, qS).
          if (LoadSize == OpSize::i64Bit || (SupportsSVE256 && LoadSize == OpSize::i128Bit)) {
            bool UseSRA = false;
            uint32_t PStart = CurrentOpIdx;
            if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, UseSRA, PStart)) {
              return ForwardPlan {
                .Action = ForwardAction::EmitVMov,
                .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
                .OpSizeArg = LoadSize,
              };
            }
          }
          continue;
        }

        // Cross-class GPR -> FPR (32-bit / 64-bit FPR load).
        if (LoadClass == RegClass::FPR && E.Class == RegClass::GPR) {
          if (LoadSize != OpSize::i32Bit && LoadSize != OpSize::i64Bit) {
            continue;
          }

          if (E.IsConst) {
            const uint64_t Shifted = (BitOffset >= 64) ? 0ULL : (E.ConstVal >> BitOffset);
            const uint64_t Masked = Shifted & LowBitsMask(LoadBits);
            if (Masked == 0) {
              return ForwardPlan {.Action = ForwardAction::EmitZeroVector};
            }
            if (BitOffset == 0 && !E.WasResolvedFromSRA && E.ValueNode != nullptr && !E.IsInlineConst) {
              return ForwardPlan {
                .Action = ForwardAction::EmitVCastFromGPR,
                .Src1 = SourceSpec {.Entry = &E, .Mode = SourceMode::LocalSSA, .PressureStartIdx = CurrentOpIdx},
                .OpSizeArg = LoadSize,
              };
            }
            if (BitOffset == 0 && HasLiveValueSRA(E)) {
              return ForwardPlan {
                .Action = ForwardAction::EmitVCastFromGPR,
                .Src1 = SourceSpec {.Entry = &E, .Mode = SourceMode::LiveSRA, .PressureStartIdx = CurrentOpIdx},
                .OpSizeArg = LoadSize,
              };
            }
            if (IsSingleInsnConst(Masked)) {
              ForwardPlan Cand {
                .Action = ForwardAction::EmitVCastFromGPR,
                .Src1 = SourceSpec {.Entry = &E, .Mode = SourceMode::NewConst, .PressureStartIdx = CurrentOpIdx, .ConstVal = Masked},
                .OpSizeArg = LoadSize,
                .ExtraTempGPR = 1,
              };
              std::array<LiveRangeExt, 1> Exts {};
              size_t NumExts = 0;
              uint16_t TempGPR = 0;
              CollectPlanPressureExts(Cand, CurrentOpIdx, LoadLastUse, Exts.data(), NumExts, Exts.size(), TempGPR);
              if (CheckCombinedPressure(Exts.data(), NumExts, CurrentOpIdx, TempGPR)) {
                return Cand;
              }
              continue;
            }
            if (E.IsInlineConst && !HasLiveValueSRA(E)) {
              continue;
            }
          }

          if (E.KnownZeroAboveBits <= BitOffset) {
            return ForwardPlan {.Action = ForwardAction::EmitZeroVector};
          }

          SourceSpec SrcSpec {};
          if (!CanSourceEntryAsReg(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, SrcSpec)) {
            continue;
          }

          ForwardPlan Cand {
            .Action = ForwardAction::EmitVCastFromGPR,
            .Src1 = SrcSpec,
            .OpSizeArg = LoadSize,
            .Width = static_cast<uint8_t>(LoadBits),
            .Lsb = BitOffset,
            .ExtraTempGPR = static_cast<uint8_t>(BitOffset > 0 ? 1 : 0),
          };
          std::array<LiveRangeExt, 1> Exts {};
          size_t NumExts = 0;
          uint16_t TempGPR = 0;
          CollectPlanPressureExts(Cand, CurrentOpIdx, LoadLastUse, Exts.data(), NumExts, Exts.size(), TempGPR);
          if (CheckCombinedPressure(Exts.data(), NumExts, CurrentOpIdx, TempGPR)) {
            return Cand;
          }
          continue;
        }

        // Cross-class FPR -> GPR (8/16/32/64-bit unsigned and signed loads within the lower 128-bit AdvSIMD lane).
        if (LoadClass == RegClass::GPR && E.Class == RegClass::FPR) {
          if ((ByteDelta % LoadBytes) != 0 || (ByteDelta + LoadBytes) > 16) {
            continue;
          }
          if (IsSigned && ((SignedDestSize != OpSize::i32Bit && SignedDestSize != OpSize::i64Bit) || LoadBits > IR::OpSizeAsBits(SignedDestSize))) {
            continue;
          }

          if (E.KnownZeroAboveBits <= BitOffset) {
            return ForwardPlan {.Action = ForwardAction::NewConstant, .ConstVal = 0};
          }

          bool UseSRA = false;
          uint32_t PStart = CurrentOpIdx;
          if (!CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, UseSRA, PStart)) {
            continue;
          }

          return ForwardPlan {
            .Action = ForwardAction::EmitVExtractToGPR,
            .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
            .OpSizeArg = LoadSize,
            .SignedDestSize = (IsSigned && LoadBits < IR::OpSizeAsBits(SignedDestSize)) ? SignedDestSize : OpSize::iInvalid,
            .Width = static_cast<uint8_t>(LoadBits),
            .ElemIdx = static_cast<uint8_t>(ByteDelta / LoadBytes),
          };
        }
      }

      return {};
    }

    ForwardPlan FindBroadcastForwardPlan(const IRListView& CurrentIR, const MemAddr& LoadAddr, OrderedNodeWrapper AddrWrap, OpSize VecSize,
                                         OpSize ElemSize, uint32_t CurrentOpIdx, uint32_t LoadLastUse) const {
      if (!LoadAddr.IsValid()) {
        return {};
      }

      const uint32_t ElemBytes = IR::OpSizeToSize(ElemSize);
      const uint32_t ElemBits = IR::OpSizeAsBits(ElemSize);
      const uint32_t DirectTargetEnd = std::max(CurrentOpIdx, LoadLastUse);
      const bool IsStack = IsStackStoreAddr(CurrentIR, LoadAddr, AddrWrap);

      for (int i = static_cast<int>(NumCacheEntries) - 1; i >= 0; --i) {
        const CacheEntry& E = Cache[i];
        // Under Software TSO, VBroadcastFromMem may emit dmb(ISHLD): preserve barrier strength
        // unless the entry is TSO, another VBroadcastFromMem, or a thread-private stack slot.
        if (FragmentSawTSO && !E.IsTSO && E.BroadcastSize == OpSize::iInvalid && !IsStack) {
          continue;
        }
        uint32_t ByteDelta = 0;
        if (!ContainsAccess(E, LoadAddr, ElemBytes, ByteDelta)) {
          continue;
        }
        const uint32_t BitOffset = ByteDelta * 8U;

        if (E.Class == RegClass::GPR) {
          if (ElemSize > OpSize::i64Bit) {
            continue;
          }
          if (E.IsConst) {
            const uint64_t Shifted = (BitOffset >= 64) ? 0ULL : (E.ConstVal >> BitOffset);
            if ((Shifted & LowBitsMask(ElemBits)) == 0) {
              return ForwardPlan {.Action = ForwardAction::EmitZeroVector, .OpSizeArg = VecSize};
            }
          }
          if (E.KnownZeroAboveBits <= BitOffset) {
            return ForwardPlan {.Action = ForwardAction::EmitZeroVector, .OpSizeArg = VecSize};
          }
          if (ByteDelta == 0) {
            SourceSpec SrcSpec {};
            if (CanSourceEntryAsReg(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, SrcSpec)) {
              return ForwardPlan {
                .Action = ForwardAction::EmitVDupFromGPR,
                .Src1 = SrcSpec,
                .OpSizeArg = VecSize,
                .ElemSizeArg = ElemSize,
              };
            }
          }
          continue;
        }

        if (E.Class == RegClass::FPR) {
          if (E.BroadcastSize == VecSize && E.Size == ElemSize && ByteDelta == 0) {
            bool UseSRA = false;
            uint32_t PStart = DirectTargetEnd;
            if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, UseSRA, PStart, /*ReplacesSameClassLoad=*/true) &&
                (!UseSRA || E.ValueSRASize >= VecSize)) {
              return ForwardPlan {
                .Action = ForwardAction::DirectValue,
                .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
              };
            }
            continue;
          }

          if (E.KnownZeroAboveBits <= BitOffset) {
            return ForwardPlan {.Action = ForwardAction::EmitZeroVector, .OpSizeArg = VecSize};
          }

          if (VecSize == OpSize::i128Bit && ElemSize == OpSize::i128Bit) {
            if (ByteDelta != 0) {
              continue;
            }
            const uint16_t MaxArchBits = SupportsSVE256 ? 256 : 128;
            if (E.KnownZeroAboveBits <= 128 || MaxArchBits == 128) {
              bool UseSRA = false;
              uint32_t PStart = DirectTargetEnd;
              if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, UseSRA, PStart, /*ReplacesSameClassLoad=*/true)) {
                return ForwardPlan {
                  .Action = ForwardAction::DirectValue,
                  .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
                };
              }
            } else if (SupportsSVE256) {
              bool UseSRA = false;
              uint32_t PStart = CurrentOpIdx;
              if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, UseSRA, PStart)) {
                return ForwardPlan {
                  .Action = ForwardAction::EmitVMov,
                  .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
                  .OpSizeArg = OpSize::i128Bit,
                };
              }
            }
            continue;
          }

          const uint32_t MaxIndexableBytes = (SupportsSVE256 && VecSize == OpSize::i256Bit) ? 64U : 16U;
          if (ElemSize < VecSize && (ByteDelta % ElemBytes) == 0 && (ByteDelta + ElemBytes) <= MaxIndexableBytes) {
            bool UseSRA = false;
            uint32_t PStart = CurrentOpIdx;
            if (CanSourceEntryValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, UseSRA, PStart)) {
              return ForwardPlan {
                .Action = ForwardAction::EmitVDupElement,
                .Src1 = SourceSpec {.Entry = &E, .Mode = UseSRA ? SourceMode::LiveSRA : SourceMode::LocalSSA, .PressureStartIdx = PStart},
                .OpSizeArg = VecSize,
                .ElemSizeArg = ElemSize,
                .ElemIdx = static_cast<uint8_t>(ByteDelta / ElemBytes),
              };
            }
          }
        }
      }

      return {};
    }

    Ref MaterializeEntrySource(IREmitter* IREmit, const IRListView& CurrentIR, const SourceSpec& Spec, Ref InsertBeforeNode,
                               uint32_t CurrentOpIdx, uint32_t SourceEndOpIdx,
                               uint32_t ReplacedLoadStartIdx = std::numeric_limits<uint32_t>::max(), uint32_t ReplacedLoadEndIdx = 0) {
      if (Spec.Mode == SourceMode::NewConst) {
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Ref ConstNode = IREmit->_Constant(static_cast<int64_t>(Spec.ConstVal)).Node;
        const uint32_t NewID = CurrentIR.GetID(ConstNode).Value;
        EnsureNodeTables(NewID + 1);
        Nodes[NewID].DefOpIdx = CurrentOpIdx;
        Nodes[NewID].LastUseOpIdx = std::max(CurrentOpIdx, SourceEndOpIdx);
        Nodes[NewID].UseStamp = 0;
        Nodes[NewID].UseCount = 0;
        Nodes[NewID].SRAInfoIdx = InvalidSRAIdx;
        return ConstNode;
      }

      const CacheEntry& E = *Spec.Entry;
      if (Spec.Mode == SourceMode::LocalSSA) {
        CommitLiveRangeExtension(E, Spec.PressureStartIdx, SourceEndOpIdx, ReplacedLoadStartIdx, ReplacedLoadEndIdx);
        return E.ValueNode;
      }

      if (ReplacedLoadEndIdx > ReplacedLoadStartIdx) {
        // DirectValue sourced from a live fixed SRA register frees the replaced load's dynamic register.
        SubPressureRange(E.Class, ReplacedLoadStartIdx, ReplacedLoadEndIdx);
      }

      const uint32_t Reg = E.ValueSRAReg;
      const RegClass Class = E.ValueSRAClass;
      const OpSize RegSize = E.ValueSRASize;
      const uint32_t CurVer = (Class == RegClass::GPR) ? GPRVersion[Reg] : FPRVersion[Reg];

      if (Class == RegClass::GPR) {
        // Forwarding emits or extends a read of Reg outside the linear TRAIT_SRA scan;
        // fail closed so no pending dead-copy elimination can bypass this read.
        ClearPendingSRACopy(Reg);
      }

      // Reuse an already-live LoadRegister in this block at the same SRA version & size
      // so RegisterAllocationPass does not emit a redundant EvictSRAReg copy.
      Ref Existing = (Class == RegClass::GPR) ? CurrentBlockSRAGPRNode[Reg] : CurrentBlockSRAFPRNode[Reg];
      const uint32_t ExistingVer = (Class == RegClass::GPR) ? CurrentBlockSRAGPRVersion[Reg] : CurrentBlockSRAFPRVersion[Reg];
      const OpSize ExistingSize = (Class == RegClass::GPR) ? CurrentBlockSRAGPRSize[Reg] : CurrentBlockSRAFPRSize[Reg];
      if (Existing != nullptr && ExistingVer == CurVer && ExistingSize == RegSize) {
        const uint32_t ExistingID = CurrentIR.GetID(Existing).Value;
        if (ExistingID < Nodes.size() && Nodes[ExistingID].DefOpIdx >= CurrentBlockStartOpIdx && Nodes[ExistingID].LastUseOpIdx >= CurrentOpIdx) {
          if (SourceEndOpIdx > Nodes[ExistingID].LastUseOpIdx) {
            Nodes[ExistingID].LastUseOpIdx = SourceEndOpIdx;
          }
          return Existing;
        }
      }

      IREmit->SetWriteCursorBefore(InsertBeforeNode);
      Ref SRANode = IREmit->_LoadRegister(Reg, Class, RegSize).Node;
      const uint32_t NewID = CurrentIR.GetID(SRANode).Value;
      EnsureNodeTables(NewID + 1);
      Nodes[NewID].DefOpIdx = CurrentOpIdx;
      Nodes[NewID].LastUseOpIdx = std::max(CurrentOpIdx, SourceEndOpIdx);
      Nodes[NewID].UseStamp = 0;
      Nodes[NewID].UseCount = 0;
      Nodes[NewID].SRAInfoIdx = InvalidSRAIdx;
      if (SRALoads.size() < InvalidSRAIdx) {
        Nodes[NewID].SRAInfoIdx = static_cast<uint16_t>(SRALoads.size());
        if (Class == RegClass::GPR) {
          SRALoads.push_back(SRALoadMeta {
            .Version = GPRVersion[Reg],
            .KnownZeroAboveBits = GPRKnownZeroAboveBits[Reg],
            .Base = GPRLinearBase[Reg],
          });
        } else {
          SRALoads.push_back(SRALoadMeta {
            .Version = FPRVersion[Reg],
            .KnownZeroAboveBits = FPRKnownZeroAboveBits[Reg],
          });
        }
      }
      if (Class == RegClass::GPR) {
        CurrentBlockSRAGPRNode[Reg] = SRANode;
        CurrentBlockSRAGPRVersion[Reg] = CurVer;
        CurrentBlockSRAGPRSize[Reg] = RegSize;
        EmittedSRAGPRMask |= (1U << Reg);
      } else {
        CurrentBlockSRAFPRNode[Reg] = SRANode;
        CurrentBlockSRAFPRVersion[Reg] = CurVer;
        CurrentBlockSRAFPRSize[Reg] = RegSize;
        EmittedSRAFPRMask |= (1U << Reg);
      }
      return SRANode;
    }

    Ref MaterializeForward(IREmitter* IREmit, const IRListView& CurrentIR, IROp_CodeBlock* Block, const ForwardPlan& Plan,
                           Ref InsertBeforeNode, uint32_t CurrentOpIdx, uint32_t LoadLastUse) {
      Ref Replacement = nullptr;
      auto RecordNewOpMeta = [&](Ref Node, uint32_t EndUseOpIdx) {
        const uint32_t ID = CurrentIR.GetID(Node).Value;
        EnsureNodeTables(ID + 1);
        Nodes[ID].DefOpIdx = CurrentOpIdx;
        Nodes[ID].LastUseOpIdx = std::max(CurrentOpIdx, EndUseOpIdx);
        Nodes[ID].UseStamp = 0;
        Nodes[ID].UseCount = 0;
        Nodes[ID].SRAInfoIdx = InvalidSRAIdx;
      };

      switch (Plan.Action) {
      case ForwardAction::DirectValue:
        Replacement = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx,
                                             std::max(CurrentOpIdx, LoadLastUse), CurrentOpIdx, LoadLastUse);
        break;
      case ForwardAction::NewConstant:
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_Constant(static_cast<int64_t>(Plan.ConstVal)).Node;
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      case ForwardAction::NewEntrypointOffset:
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_EntrypointOffset(OpSize::i64Bit, static_cast<int64_t>(Plan.ConstVal)).Node;
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      case ForwardAction::EmitBfe: {
        Ref SrcNode = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx, CurrentOpIdx);
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_Bfe(Plan.OpSizeArg, Plan.Width, Plan.Lsb, SrcNode).Node;
        if (Plan.Lsb == 0) {
          Block->PartialRegFlags |= 0x01U;
          CurrentIR.GetHeader()->HasPartialRegCandidate = true;
        }
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      }
      case ForwardAction::EmitSbfe: {
        Ref SrcNode = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx, CurrentOpIdx);
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_Sbfe(Plan.OpSizeArg, Plan.Width, Plan.Lsb, SrcNode).Node;
        if (Plan.Lsb == 0) {
          Block->PartialRegFlags |= 0x01U;
          CurrentIR.GetHeader()->HasPartialRegCandidate = true;
        }
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      }
      case ForwardAction::EmitVMov: {
        Ref SrcNode = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx, CurrentOpIdx);
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_VMov(Plan.OpSizeArg, SrcNode).Node;
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      }
      case ForwardAction::EmitZeroVector: {
        const OpSize ZeroSize = (Plan.OpSizeArg != OpSize::iInvalid) ? Plan.OpSizeArg : OpSize::i128Bit;
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_LoadNamedVectorConstant(ZeroSize, NamedVectorConstant::NAMED_VECTOR_ZERO).Node;
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      }
      case ForwardAction::EmitVCastFromGPR: {
        Ref SrcNode = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx, CurrentOpIdx);
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        if (Plan.Lsb > 0) {
          SrcNode = IREmit->_Bfe(OpSize::i64Bit, Plan.Width, Plan.Lsb, SrcNode).Node;
          RecordNewOpMeta(SrcNode, CurrentOpIdx);
        }
        Replacement = IREmit->_VCastFromGPR(Plan.OpSizeArg, Plan.OpSizeArg, SrcNode).Node;
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      }
      case ForwardAction::EmitVExtractToGPR: {
        Ref SrcNode = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx, CurrentOpIdx);
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Ref Extracted = IREmit->_VExtractToGPR(OpSize::i128Bit, Plan.OpSizeArg, SrcNode, Plan.ElemIdx).Node;
        if (Plan.SignedDestSize != OpSize::iInvalid) {
          RecordNewOpMeta(Extracted, CurrentOpIdx);
          Replacement = IREmit->_Sbfe(Plan.SignedDestSize, Plan.Width, 0, Extracted).Node;
          Block->PartialRegFlags |= 0x01U;
          CurrentIR.GetHeader()->HasPartialRegCandidate = true;
          RecordNewOpMeta(Replacement, LoadLastUse);
        } else {
          Replacement = Extracted;
          RecordNewOpMeta(Replacement, LoadLastUse);
        }
        break;
      }
      case ForwardAction::EmitVDupFromGPR: {
        Ref SrcNode = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx, CurrentOpIdx);
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_VDupFromGPR(Plan.OpSizeArg, Plan.ElemSizeArg, SrcNode).Node;
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      }
      case ForwardAction::EmitVDupElement: {
        Ref SrcNode = MaterializeEntrySource(IREmit, CurrentIR, Plan.Src1, InsertBeforeNode, CurrentOpIdx, CurrentOpIdx);
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_VDupElement(Plan.OpSizeArg, Plan.ElemSizeArg, SrcNode, Plan.ElemIdx).Node;
        RecordNewOpMeta(Replacement, LoadLastUse);
        break;
      }
      case ForwardAction::None: break;
      }
      return Replacement;
    }

    static void ReplaceUsesInBlock(IREmitter* IREmit, const IRListView& CurrentIR, Ref OldNode, Ref NewNode, NodeIterator StartIt) {
      if (OldNode->GetUses() == 0) {
        return;
      }
      const NodeID OldID = CurrentIR.GetID(OldNode);
      for (auto It = StartIt; It != CurrentIR.end(); ++It) {
        auto [Node, Op] = It();
        const uint8_t NumArgs = IR::GetArgs(Op->Op);
        for (uint8_t i = 0; i < NumArgs; ++i) {
          if (Op->Args[i].ID() == OldID) {
            IREmit->ReplaceNodeArgument(Node, i, NewNode);
            if (OldNode->GetUses() == 0) {
              return;
            }
          }
        }
      }
    }

    static bool AllUsesInBlock(const IRListView& CurrentIR, Ref TargetNode, uint32_t ExpectedUsesAfter, NodeIterator StartIt) {
      if (ExpectedUsesAfter == 0) {
        return true;
      }
      const NodeID TargetID = CurrentIR.GetID(TargetNode);
      uint32_t Count = 0;
      for (auto It = StartIt; It != CurrentIR.end(); ++It) {
        auto [Node, Op] = It();
        const uint8_t NumArgs = IR::GetArgs(Op->Op);
        for (uint8_t i = 0; i < NumArgs; ++i) {
          if (Op->Args[i].ID() == TargetID) {
            ++Count;
            if (Count == ExpectedUsesAfter) {
              return true;
            }
          }
        }
      }
      return false;
    }

    static void RemoveDeadPureCodeInBlock(IREmitter* IREmit, const IRListView& CurrentIR, Ref BlockNode) {
      const auto* Block = CurrentIR.GetOp<IROp_CodeBlock>(BlockNode);
      const auto Begin = CurrentIR.at(Block->Begin);
      for (auto It = CurrentIR.at(Block->Last); It != Begin;) {
        auto Prev = It;
        --Prev;
        const auto [CodeNode, IROp] = It();
        if ((OpTraits[IROp->Op] & TRAIT_PURE) && CodeNode->GetUses() == 0) {
          IREmit->Remove(CodeNode);
        }
        It = Prev;
      }
    }

    struct CanonValue {
      RegClass Class {RegClass::Invalid};
      uint32_t NodeID {0};
      bool IsConst {false};
      uint64_t ConstVal {0};
      uint16_t KnownZeroAboveBits {256};
      bool IsEntrypointOffset {false};
      uint64_t EntrypointOffset {0};
      RegClass SRAClass {RegClass::Invalid};
      uint32_t SRAReg {0};
      uint32_t SRAVersion {0};
      OpSize SRASize {OpSize::iInvalid};
    };

    CanonValue CanonicalizeStoreValue(const IRListView& CurrentIR, RegClass Class, OpSize StoreSize, Ref ValNode) const {
      CanonValue Res {};
      if (!ValNode) {
        return Res;
      }

      const uint32_t StoreBits = IR::OpSizeAsBits(StoreSize);
      RegClass CurClass = Class;
      Ref Cur = ValNode;
      Res.KnownZeroAboveBits =
        (CurClass == RegClass::GPR) ? ComputeGPRKnownZeroAboveBits(CurrentIR, Cur) : ComputeFPRKnownZeroAboveBits(CurrentIR, Cur);

      for (unsigned Depth = 0; Depth < 6; ++Depth) {
        const auto* H = CurrentIR.GetOp<IROp_Header>(Cur);
        const uint32_t CurID = CurrentIR.GetID(Cur).Value;
        const uint16_t CurZero =
          (CurClass == RegClass::GPR) ? ComputeGPRKnownZeroAboveBits(CurrentIR, Cur) : ComputeFPRKnownZeroAboveBits(CurrentIR, Cur);
        Res.KnownZeroAboveBits = std::min(Res.KnownZeroAboveBits, CurZero);

        if (CurClass == RegClass::GPR) {
          uint64_t CVal = 0;
          if (TryGetAnyConst(CurrentIR, CurrentIR.WrapNode(Cur), CVal)) {
            Res.Class = CurClass;
            Res.NodeID = CurID;
            Res.IsConst = true;
            Res.ConstVal = CVal;
            return Res;
          }
          if (H->Op == OP_ENTRYPOINTOFFSET && H->Size == OpSize::i64Bit && StoreSize == OpSize::i64Bit) {
            Res.Class = CurClass;
            Res.NodeID = CurID;
            Res.IsEntrypointOffset = true;
            Res.EntrypointOffset = H->C<IROp_EntrypointOffset>()->Offset;
            return Res;
          }
        }

        if (H->Op == OP_COPY && H->Size >= StoreSize) {
          const auto Src = H->C<IROp_Copy>()->Source;
          if (!Src.IsInvalid() && !Src.IsImmediate()) {
            Cur = CurrentIR.GetNode(Src);
            continue;
          }
        } else if (CurClass == RegClass::GPR && (H->Op == OP_BFE || H->Op == OP_SBFE)) {
          const uint8_t Lsb = (H->Op == OP_BFE) ? H->C<IROp_Bfe>()->lsb : H->C<IROp_Sbfe>()->lsb;
          const uint8_t Width = (H->Op == OP_BFE) ? H->C<IROp_Bfe>()->Width : H->C<IROp_Sbfe>()->Width;
          const auto Src = (H->Op == OP_BFE) ? H->C<IROp_Bfe>()->Src : H->C<IROp_Sbfe>()->Src;
          if (Lsb == 0 && Width >= StoreBits && IR::OpSizeAsBits(H->Size) >= StoreBits && !Src.IsInvalid() && !Src.IsImmediate()) {
            Cur = CurrentIR.GetNode(Src);
            continue;
          }
        } else if (CurClass == RegClass::FPR && H->Op == OP_VMOV && H->Size >= StoreSize) {
          const auto Src = H->C<IROp_VMov>()->Source;
          if (!Src.IsInvalid() && !Src.IsImmediate()) {
            Cur = CurrentIR.GetNode(Src);
            continue;
          }
        } else if (CurClass == RegClass::FPR && H->Op == OP_VDUPELEMENT && H->ElementSize >= StoreSize && H->Size >= StoreSize) {
          const auto* Dup = H->C<IROp_VDupElement>();
          if (Dup->Index == 0 && !Dup->Vector.IsInvalid() && !Dup->Vector.IsImmediate()) {
            Cur = CurrentIR.GetNode(Dup->Vector);
            continue;
          }
        } else if (CurClass == RegClass::FPR && H->Op == OP_VDUPFROMGPR && H->ElementSize >= StoreSize && H->Size >= StoreSize) {
          const auto Src = H->C<IROp_VDupFromGPR>()->Src;
          if (!Src.IsInvalid() && !Src.IsImmediate()) {
            Cur = CurrentIR.GetNode(Src);
            CurClass = RegClass::GPR;
            continue;
          }
        } else if (CurClass == RegClass::FPR && H->Op == OP_VCASTFROMGPR && H->ElementSize >= StoreSize && H->Size >= StoreSize) {
          const auto Src = H->C<IROp_VCastFromGPR>()->Src;
          if (!Src.IsInvalid() && !Src.IsImmediate()) {
            Cur = CurrentIR.GetNode(Src);
            CurClass = RegClass::GPR;
            continue;
          }
        } else if (CurClass == RegClass::GPR && H->Op == OP_VEXTRACTTOGPR) {
          const auto* Ext = H->C<IROp_VExtractToGPR>();
          if (Ext->Index == 0 && H->ElementSize >= StoreSize && !Ext->Vector.IsInvalid() && !Ext->Vector.IsImmediate()) {
            Cur = CurrentIR.GetNode(Ext->Vector);
            CurClass = RegClass::FPR;
            continue;
          }
        } else if (H->Op == OP_LOADREGISTER && H->Size >= StoreSize) {
          uint32_t Reg = 0;
          if (CurClass == RegClass::GPR && IsSRAGPRLoad(H, Reg)) {
            if (const auto* M = GetSRALoadMeta(CurID); M && M->Version != 0) {
              Res.SRAClass = RegClass::GPR;
              Res.SRAReg = Reg;
              Res.SRAVersion = M->Version;
              Res.SRASize = H->Size;
              if (M->Version == GPRVersion[Reg]) {
                if (GPRCurrentValNode[Reg] != nullptr && GPRCurrentValSize[Reg] >= StoreSize) {
                  Cur = GPRCurrentValNode[Reg];
                  continue;
                }
                if (GPRCurrentRawValNode[Reg] != nullptr && GPRCurrentValSize[Reg] >= StoreSize) {
                  Cur = GPRCurrentRawValNode[Reg];
                  continue;
                }
                if (GPRCurrentValID[Reg] != 0 && GPRCurrentValSize[Reg] >= StoreSize) {
                  Res.Class = CurClass;
                  Res.NodeID = GPRCurrentValID[Reg];
                  return Res;
                }
              }
            }
          } else if (CurClass == RegClass::FPR && IsSRAFPRLoad(H, Reg)) {
            if (const auto* M = GetSRALoadMeta(CurID); M && M->Version != 0) {
              Res.SRAClass = RegClass::FPR;
              Res.SRAReg = Reg;
              Res.SRAVersion = M->Version;
              Res.SRASize = H->Size;
              if (M->Version == FPRVersion[Reg]) {
                if (FPRCurrentValNode[Reg] != nullptr && FPRCurrentValSize[Reg] >= StoreSize) {
                  Cur = FPRCurrentValNode[Reg];
                  continue;
                }
                if (FPRCurrentRawValNode[Reg] != nullptr && FPRCurrentValSize[Reg] >= StoreSize) {
                  Cur = FPRCurrentRawValNode[Reg];
                  continue;
                }
                if (FPRCurrentValID[Reg] != 0 && FPRCurrentValSize[Reg] >= StoreSize) {
                  Res.Class = CurClass;
                  Res.NodeID = FPRCurrentValID[Reg];
                  return Res;
                }
              }
            }
          }
        }
        break;
      }

      Res.Class = CurClass;
      Res.NodeID = CurrentIR.GetID(Cur).Value;
      return Res;
    }

    bool ExactSameBits(const IRListView& CurrentIR, const CacheEntry& E, OpSize StoreSize, RegClass StoreClass, Ref StoreValNode) const {
      const uint32_t StoreBits = IR::OpSizeAsBits(StoreSize);
      const uint64_t Mask = LowBitsMask(StoreBits);

      const CanonValue StoreCanon = CanonicalizeStoreValue(CurrentIR, StoreClass, StoreSize, StoreValNode);
      CanonValue EntryCanon = E.ValueNode ? CanonicalizeStoreValue(CurrentIR, E.Class, StoreSize, E.ValueNode) : CanonValue {};
      EntryCanon.KnownZeroAboveBits = std::min(EntryCanon.KnownZeroAboveBits, E.KnownZeroAboveBits);
      if (E.IsConst && !EntryCanon.IsConst) {
        EntryCanon.IsConst = true;
        EntryCanon.ConstVal = E.ConstVal;
      }
      if (E.IsEntrypointOffset && !EntryCanon.IsEntrypointOffset && StoreSize == OpSize::i64Bit) {
        EntryCanon.IsEntrypointOffset = true;
        EntryCanon.EntrypointOffset = E.ConstVal;
      }

      const bool EntryIsZero =
        (EntryCanon.KnownZeroAboveBits == 0) || (EntryCanon.IsConst && StoreBits <= 64 && (EntryCanon.ConstVal & Mask) == 0);
      const bool StoreIsZero =
        (StoreCanon.KnownZeroAboveBits == 0) || (StoreCanon.IsConst && StoreBits <= 64 && (StoreCanon.ConstVal & Mask) == 0);
      if (EntryIsZero && StoreIsZero) {
        return true;
      }

      if (StoreBits <= 64 && EntryCanon.IsConst && StoreCanon.IsConst && ((EntryCanon.ConstVal & Mask) == (StoreCanon.ConstVal & Mask))) {
        return true;
      }

      if (StoreSize == OpSize::i64Bit && EntryCanon.IsEntrypointOffset && StoreCanon.IsEntrypointOffset &&
          EntryCanon.EntrypointOffset == StoreCanon.EntrypointOffset) {
        return true;
      }

      if (HasLiveValueSRA(E) && E.ValueSRASize >= StoreSize && StoreCanon.SRAClass == E.ValueSRAClass &&
          StoreCanon.SRAReg == E.ValueSRAReg && StoreCanon.SRAVersion == E.ValueSRAVersion && StoreCanon.SRASize >= StoreSize) {
        return true;
      }

      if (EntryCanon.SRAClass != RegClass::Invalid && EntryCanon.SRASize >= StoreSize && StoreCanon.SRAClass == EntryCanon.SRAClass &&
          StoreCanon.SRAReg == EntryCanon.SRAReg && StoreCanon.SRAVersion == EntryCanon.SRAVersion && StoreCanon.SRASize >= StoreSize) {
        return true;
      }

      if (EntryCanon.Class == StoreCanon.Class && EntryCanon.NodeID != 0 && EntryCanon.NodeID == StoreCanon.NodeID) {
        return true;
      }

      return false;
    }

    // A narrow writeback at a nonzero offset must reproduce the corresponding
    // little-endian field of the original value.
    bool SameStoredField(const IRListView& CurrentIR, const CacheEntry& E, uint32_t ByteDelta, OpSize StoreSize, RegClass StoreClass,
                         Ref StoreValNode) const {
      const uint32_t BitOffset = ByteDelta * 8;
      const uint32_t Bits = IR::OpSizeAsBits(StoreSize);
      const auto Value = CanonicalizeStoreValue(CurrentIR, StoreClass, StoreSize, StoreValNode);
      if (E.KnownZeroAboveBits <= BitOffset) {
        return Value.KnownZeroAboveBits == 0 || (Value.IsConst && (Value.ConstVal & LowBitsMask(Bits)) == 0);
      }
      if (E.IsConst && Value.IsConst && BitOffset < 64) {
        return ((E.ConstVal >> BitOffset) & LowBitsMask(Bits)) == (Value.ConstVal & LowBitsMask(Bits));
      }
      if (Value.Class != RegClass::GPR || !Value.NodeID) {
        return false;
      }

      // Look through the same register copies and low-bit truncations as the
      // exact-address case, then prove the extract source matches the wide store.
      const auto* H = CurrentIR.GetOp<IROp_Header>(OrderedNodeWrapper::WrapOffset(Value.NodeID * sizeof(OrderedNode)));
      OrderedNodeWrapper Src {};
      if (E.Class == RegClass::GPR && (H->Op == OP_BFE || H->Op == OP_SBFE)) {
        const auto Lsb = H->Op == OP_BFE ? H->C<IROp_Bfe>()->lsb : H->C<IROp_Sbfe>()->lsb;
        const auto Width = H->Op == OP_BFE ? H->C<IROp_Bfe>()->Width : H->C<IROp_Sbfe>()->Width;
        if (Lsb != BitOffset || Width < Bits) {
          return false;
        }
        Src = H->Args[0];
      } else if (E.Class == RegClass::GPR && (H->Op == OP_LSHR || H->Op == OP_ASHR)) {
        uint64_t Shift;
        if (BitOffset + Bits > IR::OpSizeAsBits(H->Size) || !TryGetAnyConst(CurrentIR, H->Args[1], Shift) || Shift != BitOffset) {
          return false;
        }
        Src = H->Args[0];
      } else if (E.Class == RegClass::FPR && H->Op == OP_VEXTRACTTOGPR) {
        const auto* Extract = H->C<IROp_VExtractToGPR>();
        if (H->ElementSize < StoreSize || Extract->Index * IR::OpSizeToSize(H->ElementSize) != ByteDelta) {
          return false;
        }
        Src = Extract->Vector;
      } else {
        return false;
      }
      return !Src.IsInvalid() && !Src.IsImmediate() && ExactSameBits(CurrentIR, E, E.Size, E.Class, CurrentIR.GetNode(Src));
    }

    bool HasRedundantWritableStore(const IRListView& CurrentIR, const MemAddr& StoreAddr, OpSize StoreSize, RegClass StoreClass,
                                   Ref StoreValNode) const {
      if (!StoreAddr.IsValid() || !StoreValNode) {
        return false;
      }
      const uint32_t StoreBytes = IR::OpSizeToSize(StoreSize);
      for (int i = static_cast<int>(NumCacheEntries) - 1; i >= 0; --i) {
        const CacheEntry& E = Cache[i];
        if (!E.ProvenWritable || E.IsTSO) {
          continue;
        }
        uint32_t ByteDelta = 0;
        if (!ContainsAccess(E, StoreAddr, StoreBytes, ByteDelta)) {
          continue;
        }
        if (ByteDelta == 0 ? ExactSameBits(CurrentIR, E, StoreSize, StoreClass, StoreValNode) :
                             SameStoredField(CurrentIR, E, ByteDelta, StoreSize, StoreClass, StoreValNode)) {
          return true;
        }
      }
      return false;
    }

    CacheEntry MakeValueCacheEntry(const IRListView& CurrentIR, const MemAddr& Addr, OpSize Size, RegClass Class, Ref ValNode, bool IsTSO,
                                   bool ProvenWritable = false) const {
      CacheEntry Entry {};
      Entry.Addr = Addr;
      Entry.Size = Size;
      Entry.Class = Class;
      Entry.ValueNode = ValNode;
      Entry.ValueNodeID = CurrentIR.GetID(ValNode).Value;
      Entry.IsTSO = IsTSO;
      Entry.ProvenWritable = ProvenWritable && !IsTSO;

      const auto* ValH = CurrentIR.GetOp<IROp_Header>(ValNode);
      if (Class == RegClass::GPR) {
        bool IsInline = false;
        uint64_t CVal = 0;
        if (TryGetAnyConst(CurrentIR, CurrentIR.WrapNode(ValNode), CVal, &IsInline)) {
          Entry.IsConst = true;
          Entry.IsInlineConst = IsInline;
          Entry.ConstVal = CVal;
        } else if (ValH->Op == OP_ENTRYPOINTOFFSET && ValH->Size == OpSize::i64Bit && Size == OpSize::i64Bit) {
          Entry.IsEntrypointOffset = true;
          Entry.ConstVal = ValH->C<IROp_EntrypointOffset>()->Offset;
        }
        Entry.KnownZeroAboveBits = ComputeGPRKnownZeroAboveBits(CurrentIR, ValNode);
        uint32_t SRAReg = 0;
        if (IsSRAGPRLoad(ValH, SRAReg) && IsValidSRARegSize(RegClass::GPR, ValH->Size) && ValH->Size >= Size) {
          if (const auto* M = GetSRALoadMeta(Entry.ValueNodeID); M && M->Version != 0 && M->Version == GPRVersion[SRAReg]) {
            Entry.ValueSRAClass = RegClass::GPR;
            Entry.ValueSRAReg = SRAReg;
            Entry.ValueSRAVersion = M->Version;
            Entry.ValueSRASize = ValH->Size;

            // Attach the backing same-block non-SRA SSA value (if any) so reloads after an
            // overwrite of SRAReg can still forward when the value is already live past the reload
            // (e.g. deferred PF/AF or multi-use ALU values) or is a single-instruction constant.
            if (Ref BackNode = GPRCurrentValNode[SRAReg];
                BackNode != nullptr && GPRCurrentValSize[SRAReg] == ValH->Size && GPRCurrentValSize[SRAReg] >= Size) {
              Entry.ValueNode = BackNode;
              Entry.ValueNodeID = GPRCurrentValID[SRAReg];
              Entry.WasResolvedFromSRA = true;
              bool BackInline = false;
              uint64_t BackConst = 0;
              if (TryGetAnyConst(CurrentIR, CurrentIR.WrapNode(BackNode), BackConst, &BackInline)) {
                Entry.IsConst = true;
                Entry.IsInlineConst = BackInline;
                Entry.ConstVal = BackConst;
              }
              Entry.KnownZeroAboveBits = std::min(Entry.KnownZeroAboveBits, ComputeGPRKnownZeroAboveBits(CurrentIR, BackNode));
            }
          }
        }
        // Record the actual producer after resolving any backing register.
        // SBFE sign-extends its result regardless of the source bit position.
        const auto* Producer = Entry.WasResolvedFromSRA ? CurrentIR.GetOp<IROp_Header>(Entry.ValueNode) : ValH;
        if (Producer->Op == OP_LOADMEMSIGNED) {
          Entry.KnownSignExtFromBits = static_cast<uint8_t>(IR::OpSizeAsBits(Producer->C<IROp_LoadMemSigned>()->LoadSize));
          Entry.KnownSignExtDestSize = Producer->Size;
        } else if (Producer->Op == OP_SBFE) {
          Entry.KnownSignExtFromBits = Producer->C<IROp_Sbfe>()->Width;
          Entry.KnownSignExtDestSize = Producer->Size;
        }
        if (Entry.ValueSRAClass == RegClass::Invalid) {
          for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
            if (GPRCurrentValID[r] == Entry.ValueNodeID && IsValidSRARegSize(RegClass::GPR, GPRCurrentValSize[r]) && GPRCurrentValSize[r] >= Size) {
              Entry.ValueSRAClass = RegClass::GPR;
              Entry.ValueSRAReg = r;
              Entry.ValueSRAVersion = GPRVersion[r];
              Entry.ValueSRASize = GPRCurrentValSize[r];
              break;
            }
          }
        }
      } else {
        Entry.KnownZeroAboveBits = ComputeFPRKnownZeroAboveBits(CurrentIR, ValNode);

        uint32_t SRAReg = 0;
        if (IsSRAFPRLoad(ValH, SRAReg) && IsValidSRARegSize(RegClass::FPR, ValH->Size) && ValH->Size >= Size) {
          if (const auto* M = GetSRALoadMeta(Entry.ValueNodeID); M && M->Version != 0 && M->Version == FPRVersion[SRAReg]) {
            Entry.ValueSRAClass = RegClass::FPR;
            Entry.ValueSRAReg = SRAReg;
            Entry.ValueSRAVersion = M->Version;
            Entry.ValueSRASize = ValH->Size;

            if (Ref BackNode = FPRCurrentValNode[SRAReg];
                BackNode != nullptr && FPRCurrentValSize[SRAReg] == ValH->Size && FPRCurrentValSize[SRAReg] >= Size) {
              Entry.ValueNode = BackNode;
              Entry.ValueNodeID = FPRCurrentValID[SRAReg];
              Entry.WasResolvedFromSRA = true;
              Entry.KnownZeroAboveBits = std::min(Entry.KnownZeroAboveBits, ComputeFPRKnownZeroAboveBits(CurrentIR, BackNode));
            }
          }
        }
        if (Entry.ValueSRAClass == RegClass::Invalid) {
          for (uint32_t r = 0; r < MaxSRAFPRs; ++r) {
            if (FPRCurrentValID[r] == Entry.ValueNodeID && IsValidSRARegSize(RegClass::FPR, FPRCurrentValSize[r]) && FPRCurrentValSize[r] >= Size) {
              Entry.ValueSRAClass = RegClass::FPR;
              Entry.ValueSRAReg = r;
              Entry.ValueSRAVersion = FPRVersion[r];
              Entry.ValueSRASize = FPRCurrentValSize[r];
              break;
            }
          }
        }
      }
      return Entry;
    }

    void InitFreshEntryState(uint16_t FullFPRBits) {
      ClearCache();
      InvalidateAllSRAState(FullFPRBits);
    }

    void InitBlockEntryStateFromCFG(uint32_t BlockID, uint16_t FullFPRBits) {
      const auto& B = CFGBlocks[BlockID];
      if (B.HasUnknownPred || B.PredCount == 0 || B.PredCount > MaxMergePreds) {
        InitFreshEntryState(FullFPRBits);
        return;
      }

      for (uint32_t i = 0; i < B.PredCount; ++i) {
        const uint32_t PredID = PredEdges[B.PredBegin + i];
        if (!CFGBlocks[PredID].Processed) {
          // Back-edge (loop header) or unprocessed predecessor: start with fresh state.
          InitFreshEntryState(FullFPRBits);
          return;
        }
      }

      ResetPerBlockSRATracking();

      if (B.PredCount == 1) {
        const auto& PredExit = ExitStates[PredEdges[B.PredBegin]];
        GPRVersion = PredExit.GPRVersion;
        FPRVersion = PredExit.FPRVersion;
        GPRKnownZeroAboveBits = PredExit.GPRKnownZeroAboveBits;
        FPRKnownZeroAboveBits = PredExit.FPRKnownZeroAboveBits;
        for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
          GPRLinearBase[r] = LinearBase {
            .Kind = BaseKind::SRAGPR,
            .BaseKey = r,
            .SRAVersion = GPRVersion[r],
            .Disp = 0,
          };
        }
        NumCacheEntries = std::min<uint8_t>(PredExit.CacheCount, MaxCacheEntries);
        for (uint8_t i = 0; i < NumCacheEntries; ++i) {
          Cache[i] = ExitCacheEntries[PredExit.CacheBegin + i];
          Cache[i].ProvenWritable = false;
        }
        return;
      }

      // Acyclic merge (2..MaxMergePreds processed predecessors):
      // Keep SRA versions that agree across all predecessors and intersect exit caches.
      const auto& FirstExit = ExitStates[PredEdges[B.PredBegin]];
      for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
        const uint32_t FirstVer = FirstExit.GPRVersion[r];
        uint16_t MaxKnownZero = FirstExit.GPRKnownZeroAboveBits[r];
        bool AllSame = true;
        for (uint32_t p = 1; p < B.PredCount; ++p) {
          const auto& PE = ExitStates[PredEdges[B.PredBegin + p]];
          if (PE.GPRVersion[r] != FirstVer) {
            AllSame = false;
          }
          MaxKnownZero = std::max(MaxKnownZero, PE.GPRKnownZeroAboveBits[r]);
        }
        GPRVersion[r] = AllSame ? FirstVer : NextSRAVersion++;
        GPRKnownZeroAboveBits[r] = MaxKnownZero;
        GPRLinearBase[r] = LinearBase {
          .Kind = BaseKind::SRAGPR,
          .BaseKey = r,
          .SRAVersion = GPRVersion[r],
          .Disp = 0,
        };
      }
      for (uint32_t r = 0; r < MaxSRAFPRs; ++r) {
        const uint32_t FirstVer = FirstExit.FPRVersion[r];
        uint16_t MaxKnownZero = FirstExit.FPRKnownZeroAboveBits[r];
        bool AllSame = true;
        for (uint32_t p = 1; p < B.PredCount; ++p) {
          const auto& PE = ExitStates[PredEdges[B.PredBegin + p]];
          if (PE.FPRVersion[r] != FirstVer) {
            AllSame = false;
          }
          MaxKnownZero = std::max(MaxKnownZero, PE.FPRKnownZeroAboveBits[r]);
        }
        FPRVersion[r] = AllSame ? FirstVer : NextSRAVersion++;
        FPRKnownZeroAboveBits[r] = MaxKnownZero;
      }

      ClearCache();
      for (uint8_t idx = 0; idx < FirstExit.CacheCount; ++idx) {
        const CacheEntry& E0 = ExitCacheEntries[FirstExit.CacheBegin + idx];
        if (E0.Addr.HasDynamicOffset) {
          if (E0.Addr.Is32BitWrap || E0.Addr.DynOffsetSRAVersion == 0 || E0.Addr.DynOffsetID >= MaxSRAGPRs ||
              E0.Addr.DynOffsetSRAVersion != GPRVersion[E0.Addr.DynOffsetID]) {
            continue;
          }
        }
        if (E0.Addr.Kind == BaseKind::SRAGPR) {
          if (E0.Addr.BaseKey >= MaxSRAGPRs || E0.Addr.SRAVersion != GPRVersion[E0.Addr.BaseKey]) {
            continue;
          }
        } else if (E0.Addr.Kind != BaseKind::Entrypoint) {
          continue;
        }

        bool MergedIsConst = E0.IsConst;
        bool MergedIsEntrypointOffset = E0.IsEntrypointOffset;
        bool MergedIsPrivatePush = E0.IsPrivatePush;
        bool MergedHasSRA = HasLiveValueSRA(E0);
        if (!MergedIsConst && !MergedIsEntrypointOffset && !MergedHasSRA) {
          continue;
        }

        bool MergedIsTSO = E0.IsTSO;
        uint16_t MergedKnownZero = E0.KnownZeroAboveBits;
        uint8_t MergedSExtFrom = E0.KnownSignExtFromBits;
        OpSize MergedSExtDest = E0.KnownSignExtDestSize;
        OpSize MergedBroadcastSize = E0.BroadcastSize;

        bool MatchedAll = true;
        for (uint32_t p = 1; p < B.PredCount; ++p) {
          const auto& PE = ExitStates[PredEdges[B.PredBegin + p]];
          bool FoundMatch = false;
          for (uint8_t j = 0; j < PE.CacheCount; ++j) {
            const CacheEntry& Ei = ExitCacheEntries[PE.CacheBegin + j];
            if (Ei.Addr.Kind != E0.Addr.Kind || Ei.Addr.BaseKey != E0.Addr.BaseKey || Ei.Addr.SRAVersion != E0.Addr.SRAVersion ||
                Ei.Addr.Disp != E0.Addr.Disp || Ei.Addr.Is32BitWrap != E0.Addr.Is32BitWrap || !Ei.Addr.SameDynOffset(E0.Addr) ||
                Ei.Size != E0.Size || Ei.Class != E0.Class) {
              continue;
            }
            const bool ConstMatch = MergedIsConst && Ei.IsConst && Ei.ConstVal == E0.ConstVal;
            const bool EntrypointMatch = MergedIsEntrypointOffset && Ei.IsEntrypointOffset && Ei.ConstVal == E0.ConstVal;
            const bool SRAMatch = MergedHasSRA && Ei.ValueSRAClass == E0.ValueSRAClass && Ei.ValueSRAReg == E0.ValueSRAReg &&
                                  Ei.ValueSRAVersion == E0.ValueSRAVersion && Ei.ValueSRASize == E0.ValueSRASize;
            if (!ConstMatch && !EntrypointMatch && !SRAMatch) {
              continue;
            }

            MergedIsConst = ConstMatch;
            MergedIsEntrypointOffset = EntrypointMatch;
            MergedIsPrivatePush = MergedIsPrivatePush && EntrypointMatch && Ei.IsPrivatePush;
            MergedHasSRA = SRAMatch;
            MergedIsTSO = MergedIsTSO && Ei.IsTSO;
            MergedKnownZero = std::max(MergedKnownZero, Ei.KnownZeroAboveBits);
            if (MergedSExtFrom != Ei.KnownSignExtFromBits || MergedSExtDest != Ei.KnownSignExtDestSize) {
              MergedSExtFrom = 0;
              MergedSExtDest = OpSize::iInvalid;
            }
            if (MergedBroadcastSize != Ei.BroadcastSize) {
              MergedBroadcastSize = OpSize::iInvalid;
            }
            FoundMatch = true;
            break;
          }
          if (!FoundMatch || (!MergedIsConst && !MergedIsEntrypointOffset && !MergedHasSRA)) {
            MatchedAll = false;
            break;
          }
        }

        if (MatchedAll && (MergedIsConst || MergedIsEntrypointOffset || MergedHasSRA)) {
          CacheEntry Merged = E0;
          Merged.ValueNode = nullptr;
          Merged.ValueNodeID = 0;
          Merged.IsInlineConst = false;
          Merged.IsTSO = MergedIsTSO;
          Merged.ProvenWritable = false;
          Merged.IsConst = MergedIsConst;
          Merged.IsEntrypointOffset = MergedIsEntrypointOffset;
          Merged.IsPrivatePush = MergedIsPrivatePush;
          Merged.KnownZeroAboveBits = MergedKnownZero;
          Merged.KnownSignExtFromBits = MergedSExtFrom;
          Merged.KnownSignExtDestSize = MergedSExtDest;
          Merged.BroadcastSize = MergedBroadcastSize;
          if (!MergedHasSRA) {
            Merged.ValueSRAClass = RegClass::Invalid;
            Merged.ValueSRAReg = 0;
            Merged.ValueSRAVersion = 0;
            Merged.ValueSRASize = OpSize::iInvalid;
            Merged.BroadcastSize = OpSize::iInvalid;
          } else if (Merged.BroadcastSize != OpSize::iInvalid && Merged.ValueSRASize < Merged.BroadcastSize) {
            Merged.BroadcastSize = OpSize::iInvalid;
          }
          InsertCacheEntry(Merged);
        }
      }
    }

    bool TryRebaseBaseToExit(const MemAddr& InAddr, MemAddr& OutAddr) const {
      if (!InAddr.IsValid()) {
        return false;
      }
      if (InAddr.Kind == BaseKind::Entrypoint) {
        if (InAddr.Is32BitWrap) {
          return false;
        }
        OutAddr = InAddr;
        return true;
      }
      if (InAddr.Kind == BaseKind::SRAGPR) {
        const uint32_t BaseReg = InAddr.BaseKey;
        if (BaseReg >= MaxSRAGPRs) {
          return false;
        }
        if (InAddr.SRAVersion == GPRVersion[BaseReg]) {
          OutAddr = InAddr;
          return true;
        }
        // Rebase across constant 64-bit adjustments to the same base register (e.g. sub rsp, 0x28 / push).
        const auto& SameLB = GPRLinearBase[BaseReg];
        if (!InAddr.Is32BitWrap && SameLB.Kind == BaseKind::SRAGPR && SameLB.BaseKey == BaseReg && SameLB.SRAVersion == InAddr.SRAVersion &&
            SameLB.Disp != std::numeric_limits<int64_t>::min()) {
          int64_t NewDisp = 0;
          if (SafeAddDisp(InAddr.Disp, -SameLB.Disp, NewDisp)) {
            OutAddr = InAddr;
            OutAddr.SRAVersion = GPRVersion[BaseReg];
            OutAddr.Disp = NewDisp;
            return true;
          }
        }
        // Or rebase onto another live SRA GPR holding a linear offset of the original base.
        for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
          if (r == BaseReg) {
            continue;
          }
          const auto& LB = GPRLinearBase[r];
          if (LB.Kind == BaseKind::SRAGPR && LB.BaseKey == BaseReg && LB.SRAVersion == InAddr.SRAVersion) {
            if (InAddr.Is32BitWrap) {
              if (LB.Disp == 0) {
                OutAddr = InAddr;
                OutAddr.BaseKey = r;
                OutAddr.SRAVersion = GPRVersion[r];
                return true;
              }
            } else if (LB.Disp != std::numeric_limits<int64_t>::min()) {
              int64_t NewDisp = 0;
              if (SafeAddDisp(InAddr.Disp, -LB.Disp, NewDisp)) {
                OutAddr = InAddr;
                OutAddr.BaseKey = r;
                OutAddr.SRAVersion = GPRVersion[r];
                OutAddr.Disp = NewDisp;
                return true;
              }
            }
          }
        }
        return false;
      }
      if (InAddr.Kind == BaseKind::SSANode) {
        // Local SSA pointer (e.g. LoadMem result in RegCache) flushed to an SRA GPR before block exit.
        for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
          const auto& LB = GPRLinearBase[r];
          if (LB.Kind == BaseKind::SSANode && LB.BaseKey == InAddr.BaseKey) {
            if (InAddr.Is32BitWrap) {
              if (LB.Disp == 0) {
                OutAddr = InAddr;
                OutAddr.Kind = BaseKind::SRAGPR;
                OutAddr.BaseKey = r;
                OutAddr.SRAVersion = GPRVersion[r];
                return true;
              }
            } else if (LB.Disp != std::numeric_limits<int64_t>::min()) {
              int64_t NewDisp = 0;
              if (SafeAddDisp(InAddr.Disp, -LB.Disp, NewDisp)) {
                OutAddr = InAddr;
                OutAddr.Kind = BaseKind::SRAGPR;
                OutAddr.BaseKey = r;
                OutAddr.SRAVersion = GPRVersion[r];
                OutAddr.Disp = NewDisp;
                return true;
              }
            }
          }
        }
        return false;
      }
      return false;
    }

    bool TryRebaseAddrToExit(const MemAddr& InAddr, MemAddr& OutAddr) const {
      if (!TryRebaseBaseToExit(InAddr, OutAddr)) {
        return false;
      }
      if (!InAddr.HasDynamicOffset) {
        return true;
      }
      if (InAddr.Is32BitWrap) {
        return false;
      }

      // Rebase the index independently. Extending a 32-bit index must happen
      // before scaling, so only a full-width index can absorb a displacement.
      const MemAddr Index {
        .Kind = InAddr.DynOffsetSRAVersion ? BaseKind::SRAGPR : BaseKind::SSANode,
        .BaseKey = InAddr.DynOffsetID,
        .SRAVersion = InAddr.DynOffsetSRAVersion,
        .Is32BitWrap = InAddr.DynOffsetType != MemOffsetType::SXTX,
      };
      MemAddr ExitIndex {};
      if (!TryRebaseBaseToExit(Index, ExitIndex)) {
        return false;
      }
      int64_t ScaledDisp = 0;
      if (__builtin_mul_overflow(ExitIndex.Disp, static_cast<int64_t>(InAddr.DynOffsetScale), &ScaledDisp) ||
          !SafeAddDisp(OutAddr.Disp, ScaledDisp, OutAddr.Disp)) {
        return false;
      }
      OutAddr.DynOffsetID = ExitIndex.BaseKey;
      OutAddr.DynOffsetSRAVersion = ExitIndex.SRAVersion;
      CanonicalizeCommutativeDynAddr(OutAddr);
      return true;
    }

    void SaveBlockExitState(uint32_t BlockID) {
      auto& Exit = ExitStates[BlockID];
      Exit.GPRVersion = GPRVersion;
      Exit.FPRVersion = FPRVersion;
      Exit.GPRKnownZeroAboveBits = GPRKnownZeroAboveBits;
      Exit.FPRKnownZeroAboveBits = FPRKnownZeroAboveBits;
      Exit.CacheBegin = static_cast<uint32_t>(ExitCacheEntries.size());
      uint8_t SavedCount = 0;

      for (uint8_t i = 0; i < NumCacheEntries; ++i) {
        const CacheEntry& E = Cache[i];
        MemAddr RebasedAddr {};
        if (!TryRebaseAddrToExit(E.Addr, RebasedAddr)) {
          continue;
        }
        const bool LiveSRA = HasLiveValueSRA(E);
        if (!E.IsConst && !E.IsEntrypointOffset && !LiveSRA) {
          continue;
        }
        // Do not propagate a private CALL push past a block exit once RSP has popped above it.
        if (E.IsPrivatePush && RebasedAddr.Kind == BaseKind::SRAGPR && RebasedAddr.Disp < 0) {
          continue;
        }

        CacheEntry Saved = E;
        Saved.Addr = RebasedAddr;
        Saved.ValueNode = nullptr;
        Saved.ValueNodeID = 0;
        Saved.IsInlineConst = false;
        Saved.ProvenWritable = false;
        if (!LiveSRA) {
          Saved.ValueSRAClass = RegClass::Invalid;
          Saved.ValueSRAReg = 0;
          Saved.ValueSRAVersion = 0;
          Saved.ValueSRASize = OpSize::iInvalid;
          Saved.BroadcastSize = OpSize::iInvalid;
        } else if (Saved.BroadcastSize != OpSize::iInvalid && Saved.ValueSRASize < Saved.BroadcastSize) {
          Saved.BroadcastSize = OpSize::iInvalid;
        }
        ExitCacheEntries.push_back(Saved);
        ++SavedCount;
      }
      Exit.CacheCount = SavedCount;
    }

    void ProcessBlock(IREmitter* IREmit, Ref BlockNode, IROp_Header* BlockHeader, uint32_t BlockOpCount, bool NeedsFullForwarding,
                      uint16_t FullFPRBits) {
      auto CurrentIR = IREmit->ViewIR();

      ClearPendingStore();
      ClearProvenWritable();

      ++BlockStamp;
      const uint32_t BlockStartOpIdx = GlobalOpIdx;
      GlobalOpIdx += BlockOpCount + 1;
      CurrentBlockStartOpIdx = BlockStartOpIdx;
      CurrentBlockOpCount = BlockOpCount;

      EnsureNodeTables(CurrentIR.GetSSACount() + 64);
      SRALoads.clear();

      if (NeedsFullForwarding) {
        // Pre-scan the block once to record def/last-use op indices, block use counts, and dynamic register-pressure profiles.
        DynamicDefs.clear();
        PFClobberOpIndices.clear();
        AFClobberOpIndices.clear();
        uint32_t OpIdx = BlockStartOpIdx;
        uint32_t LocalIdx = 0;
        for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
          const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
          auto& Meta = Nodes[ID];
          Meta.DefOpIdx = OpIdx;
          Meta.LastUseOpIdx = OpIdx;
          Meta.SRAInfoIdx = InvalidSRAIdx;
          if (IROp->Op == OP_STOREPF || IROp->Op == OP_LOADPF) {
            PFClobberOpIndices.push_back(OpIdx);
          } else if (IROp->Op == OP_STOREAF || IROp->Op == OP_LOADAF) {
            AFClobberOpIndices.push_back(OpIdx);
          } else if (
            !(OpTraits[IROp->Op] & (TRAIT_CACHE_PRESERVING | TRAIT_SRA | TRAIT_STORE | TRAIT_LOAD)) && !IsSRAPreservingBarrierOp(IROp->Op)) {
            PFClobberOpIndices.push_back(OpIdx);
            AFClobberOpIndices.push_back(OpIdx);
          }
          const RegClass DefClass = GetDynamicDefRegClass(IROp);
          if (DefClass != RegClass::Invalid) {
            DynamicDefs.push_back(DynamicDefEntry {.ID = ID, .LocalDefIdx = LocalIdx, .Class = DefClass});
          }
          const uint8_t NumArgs = IR::GetArgs(IROp->Op);
          for (uint8_t i = 0; i < NumArgs; ++i) {
            const auto Arg = IROp->Args[i];
            if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
              auto& ArgMeta = Nodes[Arg.ID().Value];
              ArgMeta.LastUseOpIdx = OpIdx;
              if (ArgMeta.UseStamp != BlockStamp) {
                ArgMeta.UseStamp = BlockStamp;
                ArgMeta.UseCount = 1;
              } else if (ArgMeta.UseCount < 0xFFFFU) {
                ++ArgMeta.UseCount;
              }
            }
          }
          ++OpIdx;
          ++LocalIdx;
        }

        LiveGPRDelta.assign(BlockOpCount + 1, 0);
        LiveFPRDelta.assign(BlockOpCount + 1, 0);
        for (const auto& D : DynamicDefs) {
          const uint32_t UIdx = Nodes[D.ID].LastUseOpIdx - BlockStartOpIdx;
          if (UIdx > D.LocalDefIdx && UIdx <= BlockOpCount) {
            if (D.Class == RegClass::GPR) {
              ++LiveGPRDelta[D.LocalDefIdx];
              --LiveGPRDelta[UIdx];
            } else {
              ++LiveFPRDelta[D.LocalDefIdx];
              --LiveFPRDelta[UIdx];
            }
          }
        }

        LiveGPR.resize(BlockOpCount);
        LiveFPR.resize(BlockOpCount);
        int32_t CurGPR = 0;
        int32_t CurFPR = 0;
        for (uint32_t k = 0; k < BlockOpCount; ++k) {
          CurGPR += LiveGPRDelta[k];
          CurFPR += LiveFPRDelta[k];
          LiveGPR[k] = static_cast<uint16_t>(std::max<int32_t>(0, CurGPR));
          LiveFPR[k] = static_cast<uint16_t>(std::max<int32_t>(0, CurFPR));
        }
      }

      bool BlockModified = false;
      uint32_t CurrentOpIdx = BlockStartOpIdx;
      const auto CodeRange = CurrentIR.GetCode(BlockNode);
      for (auto It = CodeRange.begin(); It != CodeRange.end();) {
        auto NextIt = It;
        ++NextIt;
        const uint32_t OpIdx = CurrentOpIdx++;
        auto [CodeNode, IROp] = It();
        const IROps OpCode = IROp->Op;
        const uint8_t Trait = OpTraits[OpCode];

        // Track SRA register loads and stores for linear-base resolution, upper-bit state,
        // SRA-backed cache entries, and coalescing guards.
        if (Trait & TRAIT_SRA) {
          uint32_t Reg = 0;
          if (IsSRAGPRLoad(IROp, Reg)) {
            const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
            if (NeedsFullForwarding && (EmittedSRAGPRMask & (1U << Reg)) != 0 && CurrentBlockSRAGPRNode[Reg] != nullptr &&
                CurrentBlockSRAGPRVersion[Reg] == GPRVersion[Reg] && CurrentBlockSRAGPRSize[Reg] == IROp->Size) {
              const Ref Existing = CurrentBlockSRAGPRNode[Reg];
              const uint32_t ExistingID = CurrentIR.GetID(Existing).Value;
              const uint32_t TotalUses = CodeNode->GetUses();
              const bool UsesAllInBlock =
                (TotalUses == 0) || (ID < Nodes.size() && Nodes[ID].UseStamp == BlockStamp && Nodes[ID].UseCount == TotalUses);
              if (UsesAllInBlock && ExistingID < Nodes.size() && Nodes[ExistingID].LastUseOpIdx >= OpIdx) {
                if (TotalUses > 0) {
                  ReplaceUsesInBlock(IREmit, CurrentIR, CodeNode, Existing, NextIt);
                  Nodes[ExistingID].LastUseOpIdx = std::max(Nodes[ExistingID].LastUseOpIdx, Nodes[ID].LastUseOpIdx);
                }
                IREmit->Remove(CodeNode);
                BlockModified = true;
                It = NextIt;
                continue;
              }
            }
            if (!NeedsFullForwarding) {
              Nodes[ID].DefOpIdx = OpIdx;
              Nodes[ID].LastUseOpIdx = OpIdx;
              Nodes[ID].SRAInfoIdx = InvalidSRAIdx;
            }
            if (SRALoads.size() < InvalidSRAIdx) {
              Nodes[ID].SRAInfoIdx = static_cast<uint16_t>(SRALoads.size());
              SRALoads.push_back(SRALoadMeta {
                .Version = GPRVersion[Reg],
                .KnownZeroAboveBits = GPRKnownZeroAboveBits[Reg],
                .Base = GPRLinearBase[Reg],
              });
            }
            if (NeedsFullForwarding && IsValidSRARegSize(RegClass::GPR, IROp->Size)) {
              const Ref OldNode = CurrentBlockSRAGPRNode[Reg];
              const bool ReplaceTracked = (OldNode == nullptr) || (CurrentBlockSRAGPRVersion[Reg] != GPRVersion[Reg]) ||
                                          (CurrentBlockSRAGPRSize[Reg] != IROp->Size) ||
                                          (Nodes[CurrentIR.GetID(OldNode).Value].LastUseOpIdx < OpIdx) ||
                                          (Nodes[ID].LastUseOpIdx >= Nodes[CurrentIR.GetID(OldNode).Value].LastUseOpIdx);
              if (ReplaceTracked) {
                CurrentBlockSRAGPRNode[Reg] = CodeNode;
                CurrentBlockSRAGPRVersion[Reg] = GPRVersion[Reg];
                CurrentBlockSRAGPRSize[Reg] = IROp->Size;
                EmittedSRAGPRMask &= ~(1U << Reg);
              }
            }
            if (NeedsFullForwarding && (PendingSRACopyMask & (1U << Reg)) != 0) {
              auto& Copy = PendingSRACopies[Reg];
              const uint32_t TotalUses = CodeNode->GetUses();
              const bool UsesAllInBlock =
                (TotalUses == 0) || (ID < Nodes.size() && Nodes[ID].UseStamp == BlockStamp && Nodes[ID].UseCount == TotalUses);
              if (UsesAllInBlock && ID < Nodes.size() && IsValidSRARegSize(RegClass::GPR, IROp->Size) && IROp->Size <= Copy.Size &&
                  GPRVersion[Copy.SrcReg] == Copy.SrcVersion && Copy.NumReads < MaxPendingSRACopyReads) {
                Copy.Reads[Copy.NumReads++] = CodeNode;
              } else {
                ClearPendingSRACopy(Reg);
              }
            }
          } else if (IsSRAFPRLoad(IROp, Reg)) {
            const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
            if (NeedsFullForwarding && (EmittedSRAFPRMask & (1U << Reg)) != 0 && CurrentBlockSRAFPRNode[Reg] != nullptr &&
                CurrentBlockSRAFPRVersion[Reg] == FPRVersion[Reg] && CurrentBlockSRAFPRSize[Reg] == IROp->Size) {
              const Ref Existing = CurrentBlockSRAFPRNode[Reg];
              const uint32_t ExistingID = CurrentIR.GetID(Existing).Value;
              const uint32_t TotalUses = CodeNode->GetUses();
              const bool UsesAllInBlock =
                (TotalUses == 0) || (ID < Nodes.size() && Nodes[ID].UseStamp == BlockStamp && Nodes[ID].UseCount == TotalUses);
              if (UsesAllInBlock && ExistingID < Nodes.size() && Nodes[ExistingID].LastUseOpIdx >= OpIdx) {
                if (TotalUses > 0) {
                  ReplaceUsesInBlock(IREmit, CurrentIR, CodeNode, Existing, NextIt);
                  Nodes[ExistingID].LastUseOpIdx = std::max(Nodes[ExistingID].LastUseOpIdx, Nodes[ID].LastUseOpIdx);
                }
                IREmit->Remove(CodeNode);
                BlockModified = true;
                It = NextIt;
                continue;
              }
            }
            if (!NeedsFullForwarding) {
              Nodes[ID].DefOpIdx = OpIdx;
              Nodes[ID].LastUseOpIdx = OpIdx;
              Nodes[ID].SRAInfoIdx = InvalidSRAIdx;
            }
            if (SRALoads.size() < InvalidSRAIdx) {
              Nodes[ID].SRAInfoIdx = static_cast<uint16_t>(SRALoads.size());
              SRALoads.push_back(SRALoadMeta {
                .Version = FPRVersion[Reg],
                .KnownZeroAboveBits = FPRKnownZeroAboveBits[Reg],
              });
            }
            if (NeedsFullForwarding && IsValidSRARegSize(RegClass::FPR, IROp->Size)) {
              const Ref OldNode = CurrentBlockSRAFPRNode[Reg];
              const bool ReplaceTracked = (OldNode == nullptr) || (CurrentBlockSRAFPRVersion[Reg] != FPRVersion[Reg]) ||
                                          (CurrentBlockSRAFPRSize[Reg] != IROp->Size) ||
                                          (Nodes[CurrentIR.GetID(OldNode).Value].LastUseOpIdx < OpIdx) ||
                                          (Nodes[ID].LastUseOpIdx >= Nodes[CurrentIR.GetID(OldNode).Value].LastUseOpIdx);
              if (ReplaceTracked) {
                CurrentBlockSRAFPRNode[Reg] = CodeNode;
                CurrentBlockSRAFPRVersion[Reg] = FPRVersion[Reg];
                CurrentBlockSRAFPRSize[Reg] = IROp->Size;
                EmittedSRAFPRMask &= ~(1U << Reg);
              }
            }
          } else if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
            const auto* StoreOp = IROp->C<IROp_StoreRegister>();
            bool ValidVal = !StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate();
            uint32_t ValID = ValidVal ? StoreOp->Value.ID().Value : 0;
            Ref ValNode = ValidVal ? CurrentIR.GetNode(StoreOp->Value) : nullptr;
            const IROp_Header* ValH = ValNode ? CurrentIR.GetOp<IROp_Header>(ValNode) : nullptr;
            const bool ValidStoreSize = IsValidSRARegSize(RegClass::GPR, IROp->Size);

            uint32_t SelfLoadReg = 0;
            bool IsNoOpSelfStore = false;
            if (ValH && IsSRAGPRLoad(ValH, SelfLoadReg) && SelfLoadReg == Reg && ValH->Size == IROp->Size) {
              if (const auto* M = GetSRALoadMeta(ValID); M && M->Version != 0 && M->Version == GPRVersion[Reg]) {
                IsNoOpSelfStore = true;
              }
            }

            if (IsNoOpSelfStore) {
              ClearPendingSRACopy(Reg);
            } else {
              // If Reg holds an intra-block SRA GPR copy (`Reg = SrcReg`) that is fully overwritten
              // here with zero intervening faulting/memory/side-effecting ops and every read of Reg
              // ends by this op, redirect those reads to SrcReg and delete the dead copy store.
              if (NeedsFullForwarding && (PendingSRACopyMask & (1U << Reg)) != 0) {
                const auto Copy = PendingSRACopies[Reg];
                ClearPendingSRACopy(Reg);

                bool CanEliminateCopy = ValidStoreSize && IROp->Size >= Copy.Size && Copy.StoreNode != nullptr &&
                                        Copy.StoreNode->GetUses() == 0 && Copy.SrcReg != Reg && GPRVersion[Copy.SrcReg] == Copy.SrcVersion;
                for (uint8_t i = 0; CanEliminateCopy && i < Copy.NumReads; ++i) {
                  const Ref ReadNode = Copy.Reads[i];
                  const uint32_t ReadID = CurrentIR.GetID(ReadNode).Value;
                  if (ReadID >= Nodes.size() || Nodes[ReadID].LastUseOpIdx > OpIdx) {
                    CanEliminateCopy = false;
                  }
                }

                if (CanEliminateCopy) {
                  auto AfterStoreIt = CurrentIR.at(CurrentIR.WrapNode(Copy.StoreNode));
                  ++AfterStoreIt;

                  for (uint8_t i = 0; i < Copy.NumReads; ++i) {
                    const Ref ReadNode = Copy.Reads[i];
                    const uint32_t ReadID = CurrentIR.GetID(ReadNode).Value;
                    auto* ReadH = CurrentIR.GetOp<IROp_Header>(ReadNode);
                    ReadH->CW<IROp_LoadRegister>()->Reg = Copy.SrcReg;
                    if (Nodes[ReadID].SRAInfoIdx != InvalidSRAIdx) {
                      SRALoads[Nodes[ReadID].SRAInfoIdx] = SRALoadMeta {
                        .Version = GPRVersion[Copy.SrcReg],
                        .KnownZeroAboveBits = GPRKnownZeroAboveBits[Copy.SrcReg],
                        .Base = GPRLinearBase[Copy.SrcReg],
                      };
                    }
                  }
                  if (Copy.NumReads > 0) {
                    ClearPendingSRACopy(Copy.SrcReg);
                  }
                  IREmit->Remove(Copy.StoreNode);
                  if (Copy.SrcLoadNode != nullptr && CurrentBlockSRAGPRNode[Copy.SrcReg] == Copy.SrcLoadNode && Copy.SrcLoadNode->GetUses() == 0) {
                    CurrentBlockSRAGPRNode[Copy.SrcReg] = nullptr;
                    CurrentBlockSRAGPRVersion[Copy.SrcReg] = 0;
                    CurrentBlockSRAGPRSize[Copy.SrcReg] = OpSize::iInvalid;
                    EmittedSRAGPRMask &= ~(1U << Copy.SrcReg);
                  }

                  // Coalesce overlapping LoadRegister(Copy.SrcReg) nodes across the copy window
                  // so RegisterAllocationPass does not emit an EvictSRAReg copy when a rewritten
                  // read overlaps an existing LoadRegister of Copy.SrcReg.
                  if (Copy.NumReads > 0) {
                    Ref LiveAnchor = nullptr;
                    uint32_t LiveAnchorID = 0;
                    if (Copy.PreStoreSrcLoad != nullptr && Copy.PreStoreSrcLoad->GetUses() > 0) {
                      const uint32_t PreID = CurrentIR.GetID(Copy.PreStoreSrcLoad).Value;
                      if (PreID < Nodes.size() && Nodes[PreID].DefOpIdx >= CurrentBlockStartOpIdx) {
                        LiveAnchor = Copy.PreStoreSrcLoad;
                        LiveAnchorID = PreID;
                      }
                    }

                    for (auto WalkIt = AfterStoreIt; WalkIt != CurrentIR.end();) {
                      auto WalkNext = WalkIt;
                      ++WalkNext;
                      auto [WalkNode, WalkOp] = WalkIt();
                      if (WalkNode == CodeNode) {
                        break;
                      }
                      uint32_t WalkReg = 0;
                      if (IsSRAGPRLoad(WalkOp, WalkReg) && WalkReg == Copy.SrcReg && WalkOp->Size == Copy.Size) {
                        const uint32_t WalkID = CurrentIR.GetID(WalkNode).Value;
                        if (WalkID < Nodes.size() && Nodes[WalkID].DefOpIdx >= CurrentBlockStartOpIdx) {
                          if (LiveAnchor != nullptr && Nodes[LiveAnchorID].LastUseOpIdx >= Nodes[WalkID].DefOpIdx) {
                            if (AllUsesInBlock(CurrentIR, WalkNode, WalkNode->GetUses(), WalkNext)) {
                              if (WalkNode->GetUses() > 0) {
                                ReplaceUsesInBlock(IREmit, CurrentIR, WalkNode, LiveAnchor, WalkNext);
                                Nodes[LiveAnchorID].LastUseOpIdx = std::max(Nodes[LiveAnchorID].LastUseOpIdx, Nodes[WalkID].LastUseOpIdx);
                              }
                              if (CurrentBlockSRAGPRNode[Copy.SrcReg] == WalkNode) {
                                CurrentBlockSRAGPRNode[Copy.SrcReg] = LiveAnchor;
                                EmittedSRAGPRMask &= ~(1U << Copy.SrcReg);
                              }
                              for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
                                if (GPRCurrentRawValNode[r] == WalkNode) {
                                  GPRCurrentRawValNode[r] = LiveAnchor;
                                  if (GPRCurrentValNode[r] == nullptr && GPRCurrentValID[r] == WalkID) {
                                    GPRCurrentValID[r] = LiveAnchorID;
                                  }
                                }
                                if ((PendingSRACopyMask & (1U << r)) != 0) {
                                  if (PendingSRACopies[r].SrcLoadNode == WalkNode) {
                                    PendingSRACopies[r].SrcLoadNode = LiveAnchor;
                                  }
                                  if (PendingSRACopies[r].PreStoreSrcLoad == WalkNode) {
                                    PendingSRACopies[r].PreStoreSrcLoad = LiveAnchor;
                                  }
                                }
                              }
                              IREmit->Remove(WalkNode);
                              WalkIt = WalkNext;
                              continue;
                            }
                          }
                          if (WalkNode->GetUses() > 0) {
                            LiveAnchor = WalkNode;
                            LiveAnchorID = WalkID;
                          }
                        }
                      }
                      WalkIt = WalkNext;
                    }

                    // Re-read StoreOp->Value in case coalescing replaced it.
                    ValidVal = !StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate();
                    ValID = ValidVal ? StoreOp->Value.ID().Value : 0;
                    ValNode = ValidVal ? CurrentIR.GetNode(StoreOp->Value) : nullptr;
                    ValH = ValNode ? CurrentIR.GetOp<IROp_Header>(ValNode) : nullptr;
                  }

                  BlockModified = true;
                }
              }

              ClearPendingSRACopiesReading(Reg);

              LinearBase NewBase = ResolveLinearBase64(CurrentIR, StoreOp->Value);
              uint16_t NewKnownZero = 64;
              if (ValNode) {
                NewKnownZero = ComputeGPRKnownZeroAboveBits(CurrentIR, ValNode);
              }
              Ref BackingNode = nullptr;
              uint32_t BackingID = 0;
              OpSize BackingSize = OpSize::iInvalid;
              if (ValidVal && ValidStoreSize) {
                uint32_t SrcReg = 0;
                if (IsSRAGPRLoad(ValH, SrcReg)) {
                  if (const auto* M = GetSRALoadMeta(ValID); M && M->Version != 0 && M->Version == GPRVersion[SrcReg] &&
                                                             GPRCurrentValNode[SrcReg] != nullptr &&
                                                             GPRCurrentValSize[SrcReg] == ValH->Size && ValH->Size >= IROp->Size) {
                    BackingNode = GPRCurrentValNode[SrcReg];
                    BackingID = GPRCurrentValID[SrcReg];
                    BackingSize = IROp->Size;
                  }
                } else if (ValH->Op != OP_INLINECONSTANT && ValH->Op != OP_INLINEENTRYPOINTOFFSET && ValID < Nodes.size() &&
                           Nodes[ValID].DefOpIdx >= CurrentBlockStartOpIdx) {
                  BackingNode = ValNode;
                  BackingID = ValID;
                  BackingSize = IROp->Size;
                }
              }

              GPRVersion[Reg] = NextSRAVersion++;
              GPRKnownZeroAboveBits[Reg] = NewKnownZero;
              CurrentBlockSRAGPRNode[Reg] = nullptr;
              CurrentBlockSRAGPRVersion[Reg] = 0;
              CurrentBlockSRAGPRSize[Reg] = OpSize::iInvalid;
              EmittedSRAGPRMask &= ~(1U << Reg);
              GPRCurrentValNode[Reg] = BackingNode;
              GPRCurrentRawValNode[Reg] = (ValidVal && ValidStoreSize) ? ValNode : nullptr;
              GPRCurrentValID[Reg] = BackingNode ? BackingID : ((ValidVal && ValidStoreSize) ? ValID : 0);
              GPRCurrentValSize[Reg] = BackingNode ? BackingSize : ((ValidVal && ValidStoreSize) ? IROp->Size : OpSize::iInvalid);
              if (NewBase.Kind != BaseKind::Invalid) {
                GPRLinearBase[Reg] = NewBase;
              } else {
                GPRLinearBase[Reg] = LinearBase {
                  .Kind = BaseKind::SRAGPR,
                  .BaseKey = Reg,
                  .SRAVersion = GPRVersion[Reg],
                  .Disp = 0,
                };
              }

              // Version bump above already invalidated any other entry backed by Reg's old value.
              // Attach Reg's new version to entries whose ValueNode was just stored into Reg,
              // and re-back any entry whose old Reg was overwritten if another GPR still holds it.
              const uint32_t EffectiveValID = GPRCurrentValID[Reg];
              for (uint8_t i = 0; i < NumCacheEntries; ++i) {
                auto& E = Cache[i];
                if (E.Class != RegClass::GPR || E.ValueNode == nullptr || HasLiveValueSRA(E)) {
                  continue;
                }
                if (EffectiveValID != 0 && ValidStoreSize && E.ValueNodeID == EffectiveValID && IROp->Size >= E.Size) {
                  E.ValueSRAClass = RegClass::GPR;
                  E.ValueSRAReg = Reg;
                  E.ValueSRAVersion = GPRVersion[Reg];
                  E.ValueSRASize = IROp->Size;
                } else if (E.ValueSRAClass == RegClass::GPR && E.ValueSRAReg == Reg) {
                  E.ValueSRAClass = RegClass::Invalid;
                  E.ValueSRAReg = 0;
                  E.ValueSRAVersion = 0;
                  E.ValueSRASize = OpSize::iInvalid;
                  for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
                    if (GPRCurrentValID[r] == E.ValueNodeID && IsValidSRARegSize(RegClass::GPR, GPRCurrentValSize[r]) &&
                        GPRCurrentValSize[r] >= E.Size) {
                      E.ValueSRAClass = RegClass::GPR;
                      E.ValueSRAReg = r;
                      E.ValueSRAVersion = GPRVersion[r];
                      E.ValueSRASize = GPRCurrentValSize[r];
                      break;
                    }
                  }
                }
              }

              if (NeedsFullForwarding && ValidVal && ValidStoreSize && CodeNode->GetUses() == 0) {
                uint32_t SrcReg = 0;
                if (IsSRAGPRLoad(ValH, SrcReg) && SrcReg != Reg && ValH->Size == IROp->Size) {
                  if (const auto* M = GetSRALoadMeta(ValID); M && M->Version != 0 && M->Version == GPRVersion[SrcReg]) {
                    Ref PreStoreSrcLoad = nullptr;
                    if (CurrentBlockSRAGPRNode[SrcReg] != nullptr && CurrentBlockSRAGPRVersion[SrcReg] == GPRVersion[SrcReg] &&
                        CurrentBlockSRAGPRSize[SrcReg] == IROp->Size) {
                      const uint32_t PreID = CurrentIR.GetID(CurrentBlockSRAGPRNode[SrcReg]).Value;
                      if (PreID < Nodes.size() && Nodes[PreID].LastUseOpIdx > OpIdx) {
                        PreStoreSrcLoad = CurrentBlockSRAGPRNode[SrcReg];
                      }
                    }
                    if (PreStoreSrcLoad == nullptr && ValID < Nodes.size() && Nodes[ValID].LastUseOpIdx > OpIdx) {
                      PreStoreSrcLoad = ValNode;
                    }
                    PendingSRACopies[Reg] = PendingSRACopyEntry {
                      .StoreNode = CodeNode,
                      .SrcLoadNode = ValNode,
                      .PreStoreSrcLoad = PreStoreSrcLoad,
                      .SrcReg = SrcReg,
                      .SrcVersion = M->Version,
                      .Size = IROp->Size,
                      .NumReads = 0,
                    };
                    PendingSRACopyMask |= (1U << Reg);
                  }
                }
              }
            }
          } else if (IsSRAFPRStore(CodeNode, IROp, Reg)) {
            const auto* StoreOp = IROp->C<IROp_StoreRegister>();
            const bool ValidVal = !StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate();
            const uint32_t ValID = ValidVal ? StoreOp->Value.ID().Value : 0;
            const Ref ValNode = ValidVal ? CurrentIR.GetNode(StoreOp->Value) : nullptr;
            const IROp_Header* ValH = ValNode ? CurrentIR.GetOp<IROp_Header>(ValNode) : nullptr;
            const bool ValidStoreSize = IsValidSRARegSize(RegClass::FPR, IROp->Size);

            uint32_t SelfLoadReg = 0;
            bool IsNoOpSelfStore = false;
            if (ValH && IsSRAFPRLoad(ValH, SelfLoadReg) && SelfLoadReg == Reg && ValH->Size == IROp->Size) {
              if (const auto* M = GetSRALoadMeta(ValID); M && M->Version != 0 && M->Version == FPRVersion[Reg]) {
                IsNoOpSelfStore = true;
              }
            }

            if (!IsNoOpSelfStore) {
              uint16_t NewKnownZero = FullFPRBits;
              if (ValNode) {
                NewKnownZero = ComputeFPRKnownZeroAboveBits(CurrentIR, ValNode);
              }
              Ref BackingNode = nullptr;
              uint32_t BackingID = 0;
              OpSize BackingSize = OpSize::iInvalid;
              if (ValidVal && ValidStoreSize) {
                uint32_t SrcReg = 0;
                if (IsSRAFPRLoad(ValH, SrcReg)) {
                  if (const auto* M = GetSRALoadMeta(ValID); M && M->Version != 0 && M->Version == FPRVersion[SrcReg] &&
                                                             FPRCurrentValNode[SrcReg] != nullptr &&
                                                             FPRCurrentValSize[SrcReg] == ValH->Size && ValH->Size >= IROp->Size) {
                    BackingNode = FPRCurrentValNode[SrcReg];
                    BackingID = FPRCurrentValID[SrcReg];
                    BackingSize = IROp->Size;
                  }
                } else if (ValID < Nodes.size() && Nodes[ValID].DefOpIdx >= CurrentBlockStartOpIdx) {
                  BackingNode = ValNode;
                  BackingID = ValID;
                  BackingSize = IROp->Size;
                }
              }

              FPRVersion[Reg] = NextSRAVersion++;
              FPRKnownZeroAboveBits[Reg] = NewKnownZero;
              CurrentBlockSRAFPRNode[Reg] = nullptr;
              CurrentBlockSRAFPRVersion[Reg] = 0;
              CurrentBlockSRAFPRSize[Reg] = OpSize::iInvalid;
              EmittedSRAFPRMask &= ~(1U << Reg);
              FPRCurrentValNode[Reg] = BackingNode;
              FPRCurrentRawValNode[Reg] = (ValidVal && ValidStoreSize) ? ValNode : nullptr;
              FPRCurrentValID[Reg] = BackingNode ? BackingID : ((ValidVal && ValidStoreSize) ? ValID : 0);
              FPRCurrentValSize[Reg] = BackingNode ? BackingSize : ((ValidVal && ValidStoreSize) ? IROp->Size : OpSize::iInvalid);

              const uint32_t EffectiveValID = FPRCurrentValID[Reg];
              for (uint8_t i = 0; i < NumCacheEntries; ++i) {
                auto& E = Cache[i];
                if (E.Class != RegClass::FPR || E.ValueNode == nullptr || HasLiveValueSRA(E)) {
                  continue;
                }
                if (EffectiveValID != 0 && ValidStoreSize && E.ValueNodeID == EffectiveValID && IROp->Size >= E.Size) {
                  E.ValueSRAClass = RegClass::FPR;
                  E.ValueSRAReg = Reg;
                  E.ValueSRAVersion = FPRVersion[Reg];
                  E.ValueSRASize = IROp->Size;
                } else if (E.ValueSRAClass == RegClass::FPR && E.ValueSRAReg == Reg) {
                  E.ValueSRAClass = RegClass::Invalid;
                  E.ValueSRAReg = 0;
                  E.ValueSRAVersion = 0;
                  E.ValueSRASize = OpSize::iInvalid;
                  for (uint32_t r = 0; r < MaxSRAFPRs; ++r) {
                    if (FPRCurrentValID[r] == E.ValueNodeID && IsValidSRARegSize(RegClass::FPR, FPRCurrentValSize[r]) &&
                        FPRCurrentValSize[r] >= E.Size) {
                      E.ValueSRAClass = RegClass::FPR;
                      E.ValueSRAReg = r;
                      E.ValueSRAVersion = FPRVersion[r];
                      E.ValueSRASize = FPRCurrentValSize[r];
                      break;
                    }
                  }
                }
              }
            }
          }
          It = NextIt;
          continue;
        }

        if (Trait & TRAIT_STORE) {
          if (OpCode == OP_STOREMEM || OpCode == OP_STOREMEMTSO) {
            const bool IsTSO = (OpCode == OP_STOREMEMTSO);
            RegClass Class = RegClass::Invalid;
            OrderedNodeWrapper ValueWrap {};
            OrderedNodeWrapper AddrWrap {};
            OrderedNodeWrapper OffsetWrap {};
            MemOffsetType OffsetType = MemOffsetType::SXTX;
            uint8_t OffsetScale = 1;
            bool ToContext = false;

            if (IsTSO) {
              const auto* Op = IROp->C<IROp_StoreMemTSO>();
              Class = Op->Class;
              ValueWrap = Op->Value;
              AddrWrap = Op->Addr;
              OffsetWrap = Op->Offset;
              OffsetType = Op->OffsetType;
              OffsetScale = Op->OffsetScale;
            } else {
              const auto* Op = IROp->C<IROp_StoreMem>();
              Class = Op->Class;
              ValueWrap = Op->Value;
              AddrWrap = Op->Addr;
              OffsetWrap = Op->Offset;
              OffsetType = Op->OffsetType;
              OffsetScale = Op->OffsetScale;
              ToContext = Op->ToContext;
            }

            if (ToContext || !IsValidMemAccessSize(Class, IROp->Size, SupportsSVE256)) {
              ClearPendingStore();
              ClearCache();
              It = NextIt;
              continue;
            }

            const MemAddr StoreAddr = ResolveAddress(CurrentIR, AddrWrap, OffsetWrap, OffsetType, OffsetScale);
            const uint32_t StoreBytes = IR::OpSizeToSize(IROp->Size);
            Ref ValNode = (!ValueWrap.IsInvalid() && !ValueWrap.IsImmediate()) ? CurrentIR.GetNode(ValueWrap) : nullptr;
            uint32_t NewPendingProvenBytes = 0;

            if (!IsTSO && NeedsFullForwarding && StoreAddr.IsValid() && ValNode != nullptr) {
              // Redundant same-value re-store elimination: only when an earlier intra-block non-TSO
              // store already proved write permission and zero intervening memory/faulting ops occurred.
              if (HasRedundantWritableStore(CurrentIR, StoreAddr, IROp->Size, Class, ValNode)) {
                IREmit->Remove(CodeNode);
                BlockModified = true;
                It = NextIt;
                continue;
              }

              // Compute the maximum width at StoreAddr already proven writable by a surviving
              // non-TSO store in the current uninterrupted window.
              uint32_t PriorProvenBytes = 0;
              for (uint8_t i = 0; i < NumCacheEntries; ++i) {
                const CacheEntry& E = Cache[i];
                if (E.ProvenWritable && !E.IsTSO && SameExactAddr(StoreAddr, E.Addr)) {
                  PriorProvenBytes = std::max<uint32_t>(PriorProvenBytes, IR::OpSizeToSize(E.Size));
                }
              }

              // Intra-block overwritten-store DSE: delete an immediately preceding non-TSO StoreMem
              // at the exact same address when this store completely overwrites every byte it wrote
              // with zero intervening faulting, memory, barrier, or side-effecting ops.
              // To preserve exact SEH/SIGSEGV fault order and pre-fault memory bytes on non-stack
              // addresses (and across widening stores), require either an earlier surviving store
              // in this window that already proved write permission for all StoreBytes, or a
              // same-width RSP-based stack store.
              bool EliminatedPending = false;
              const uint32_t EliminatedPendingProvenBytes = PendingStore.ProvenWritableBytes;
              if (PendingStore.StoreNode != nullptr && SameExactAddr(StoreAddr, PendingStore.Addr) && StoreBytes >= PendingStore.Bytes &&
                  (StoreBytes == PendingStore.Bytes || !StoreAddr.Is32BitWrap)) {
                const bool CanEliminatePending = (PendingStore.ProvenWritableBytes >= StoreBytes) ||
                                                 (IsStackStoreAddr(CurrentIR, StoreAddr, AddrWrap) && StoreBytes == PendingStore.Bytes);
                if (CanEliminatePending) {
                  IREmit->Remove(PendingStore.StoreNode);
                  EliminatedPending = true;
                  BlockModified = true;
                }
              }

              // If PendingStore was eliminated, it did not survive to prove write permission;
              // inherit only the proof from surviving stores that preceded it. Otherwise
              // PendingStore (or an earlier StoreMemPair) survived, so PriorProvenBytes comes
              // strictly from surviving stores in this window.
              if (EliminatedPending) {
                NewPendingProvenBytes = EliminatedPendingProvenBytes;
              } else {
                NewPendingProvenBytes = PriorProvenBytes;
                if (PendingStore.StoreNode != nullptr && SameExactAddr(StoreAddr, PendingStore.Addr)) {
                  NewPendingProvenBytes = std::max(NewPendingProvenBytes, PendingStore.ProvenWritableBytes);
                }
              }
            }

            ClearPendingStore();
            ClearProvenWritable();
            InvalidateAliasingEntries(StoreAddr, StoreBytes);

            if (StoreAddr.IsValid() && ValNode != nullptr) {
              InsertCacheEntry(MakeValueCacheEntry(CurrentIR, StoreAddr, IROp->Size, Class, ValNode, IsTSO, /*ProvenWritable=*/!IsTSO));
            }
            if (!IsTSO && NeedsFullForwarding && StoreAddr.IsValid()) {
              PendingStore = PendingStoreEntry {
                .StoreNode = CodeNode,
                .Addr = StoreAddr,
                .Bytes = StoreBytes,
                .ProvenWritableBytes = NewPendingProvenBytes,
              };
            }
          } else if (OpCode == OP_STOREMEMPAIR) {
            const auto* Op = IROp->C<IROp_StoreMemPair>();
            ClearPendingStore();
            ClearProvenWritable();
            if (!IsValidMemAccessSize(Op->Class, IROp->Size, SupportsSVE256)) {
              ClearCache();
              It = NextIt;
              continue;
            }
            const int64_t PairOff = static_cast<int64_t>(static_cast<int32_t>(Op->Offset));
            const uint32_t ElemBytes = IR::OpSizeToSize(IROp->Size);
            const MemAddr Addr1 = ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1, PairOff);
            const MemAddr Addr2 =
              ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1, PairOff + static_cast<int64_t>(ElemBytes));

            if (!Addr1.IsValid() || !Addr2.IsValid()) {
              ClearCache();
            } else {
              InvalidateAliasingEntries(Addr1, ElemBytes * 2);
              if (!Op->Value1.IsInvalid() && !Op->Value1.IsImmediate()) {
                InsertCacheEntry(MakeValueCacheEntry(CurrentIR, Addr1, IROp->Size, Op->Class, CurrentIR.GetNode(Op->Value1), false,
                                                     /*ProvenWritable=*/true));
              }
              if (!Op->Value2.IsInvalid() && !Op->Value2.IsImmediate()) {
                InsertCacheEntry(MakeValueCacheEntry(CurrentIR, Addr2, IROp->Size, Op->Class, CurrentIR.GetNode(Op->Value2), false,
                                                     /*ProvenWritable=*/true));
              }
            }
          } else if (OpCode == OP_PUSH) {
            const auto* Op = IROp->C<IROp_Push>();
            ClearPendingStore();
            ClearProvenWritable();
            if ((IROp->Size != OpSize::i64Bit && IROp->Size != OpSize::i32Bit) ||
                !IsValidMemAccessSize(RegClass::GPR, Op->ValueSize, SupportsSVE256)) {
              ClearCache();
              It = NextIt;
              continue;
            }
            const uint32_t ValueBytes = IR::OpSizeToSize(Op->ValueSize);
            const MemAddr StoreAddr =
              ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1, -static_cast<int64_t>(ValueBytes));
            InvalidateAliasingEntries(StoreAddr, ValueBytes);
            if (StoreAddr.IsValid() && !Op->Value.IsInvalid() && !Op->Value.IsImmediate()) {
              CacheEntry PushEntry = MakeValueCacheEntry(CurrentIR, StoreAddr, Op->ValueSize, RegClass::GPR, CurrentIR.GetNode(Op->Value), false,
                                                         /*ProvenWritable=*/false);
              if (PushEntry.IsEntrypointOffset) {
                PushEntry.IsPrivatePush = true;
              }
              InsertCacheEntry(PushEntry);
            }
          } else {
            ClearPendingStore();
            ClearCache();
          }

          It = NextIt;
          continue;
        }

        if (Trait & TRAIT_LOAD) {
          if (OpCode == OP_LOADMEM || OpCode == OP_LOADMEMTSO || OpCode == OP_LOADMEMSIGNED) {
            const bool IsTSO = (OpCode == OP_LOADMEMTSO);
            const bool IsSigned = (OpCode == OP_LOADMEMSIGNED);
            RegClass Class = RegClass::GPR;
            OpSize LoadSize = IROp->Size;
            OpSize SignedDestSize = OpSize::iInvalid;
            OrderedNodeWrapper AddrWrap {};
            OrderedNodeWrapper OffsetWrap {};
            MemOffsetType OffsetType = MemOffsetType::SXTX;
            uint8_t OffsetScale = 1;

            if (OpCode == OP_LOADMEM) {
              const auto* Op = IROp->C<IROp_LoadMem>();
              Class = Op->Class;
              AddrWrap = Op->Addr;
              OffsetWrap = Op->Offset;
              OffsetType = Op->OffsetType;
              OffsetScale = Op->OffsetScale;
            } else if (OpCode == OP_LOADMEMTSO) {
              const auto* Op = IROp->C<IROp_LoadMemTSO>();
              Class = Op->Class;
              AddrWrap = Op->Addr;
              OffsetWrap = Op->Offset;
              OffsetType = Op->OffsetType;
              OffsetScale = Op->OffsetScale;
            } else {
              const auto* Op = IROp->C<IROp_LoadMemSigned>();
              Class = RegClass::GPR;
              LoadSize = Op->LoadSize;
              SignedDestSize = IROp->Size;
              AddrWrap = Op->Addr;
              OffsetWrap = Op->Offset;
              OffsetType = Op->OffsetType;
              OffsetScale = Op->OffsetScale;
            }

            if (!IsValidMemAccessSize(Class, LoadSize, SupportsSVE256)) {
              ClearPendingStore();
              ClearCache();
              It = NextIt;
              continue;
            }

            const MemAddr LoadAddr = ResolveAddress(CurrentIR, AddrWrap, OffsetWrap, OffsetType, OffsetScale);
            ForwardPlan Plan {};
            uint32_t LoadLastUse = OpIdx;
            uint32_t TotalUses = 0;

            if (NeedsFullForwarding) {
              const uint32_t LoadID = CurrentIR.GetID(CodeNode).Value;
              LoadLastUse = (LoadID < Nodes.size()) ? Nodes[LoadID].LastUseOpIdx : OpIdx;
              TotalUses = CodeNode->GetUses();
              const bool UsesAllInBlock =
                (TotalUses == 0) || (LoadID < Nodes.size() && Nodes[LoadID].UseStamp == BlockStamp && Nodes[LoadID].UseCount == TotalUses);
              if (UsesAllInBlock) {
                Plan = FindForwardPlan(CurrentIR, LoadAddr, Class, LoadSize, IsTSO, IsSigned, SignedDestSize, CodeNode, TotalUses, NextIt,
                                       OpIdx, LoadLastUse);
              }
            }

            if (Plan.Action != ForwardAction::None) {
              if (TotalUses > 0) {
                Ref Replacement = MaterializeForward(IREmit, CurrentIR, BlockHeader->CW<IROp_CodeBlock>(), Plan, CodeNode, OpIdx, LoadLastUse);
                ReplaceUsesInBlock(IREmit, CurrentIR, CodeNode, Replacement, NextIt);
              }
              IREmit->Remove(CodeNode);
              BlockModified = true;
              // Eliminated load executed no hardware read, so cache remains intact under x86-TSO.
            } else {
              // Intervening non-matching hardware load MUST invalidate all prior shared-memory entries
              // under x86-TSO (prevents seqlock / CoRR / W->R->R ordering violations), while keeping
              // thread-private CALL return-address pushes intact until an aliasing store or barrier.
              ClearPendingStore();
              ClearProvenWritable();
              ClearCacheForInterveningLoad();
              if (LoadAddr.IsValid()) {
                InsertCacheEntry(MakeValueCacheEntry(CurrentIR, LoadAddr, LoadSize, Class, CodeNode, IsTSO, /*ProvenWritable=*/false));
              }
            }
          } else if (OpCode == OP_LOADMEMPAIR) {
            const auto* Op = IROp->C<IROp_LoadMemPair>();
            bool HandledPair = false;
            if (NeedsFullForwarding && IsValidMemAccessSize(Op->Class, IROp->Size, SupportsSVE256) && !Op->OutValue1.IsInvalid() &&
                !Op->OutValue2.IsInvalid() && Op->OutValue1.ID() != Op->OutValue2.ID()) {
              Ref Out1 = CurrentIR.GetNode(Op->OutValue1);
              Ref Out2 = CurrentIR.GetNode(Op->OutValue2);
              const auto Out1Op = CurrentIR.GetOp<IROp_Header>(Out1)->Op;
              const auto Out2Op = CurrentIR.GetOp<IROp_Header>(Out2)->Op;
              const bool OutputsAreAlloc =
                (Out1Op == OP_ALLOCATEGPR || Out1Op == OP_ALLOCATEFPR) && (Out2Op == OP_ALLOCATEGPR || Out2Op == OP_ALLOCATEFPR);

              const uint32_t Out1ID = CurrentIR.GetID(Out1).Value;
              const uint32_t Out2ID = CurrentIR.GetID(Out2).Value;
              const bool Out1CountOK = Out1ID < Nodes.size() && Nodes[Out1ID].UseStamp == BlockStamp && Nodes[Out1ID].UseCount == Out1->GetUses();
              const bool Out2CountOK = Out2ID < Nodes.size() && Nodes[Out2ID].UseStamp == BlockStamp && Nodes[Out2ID].UseCount == Out2->GetUses();

              if (OutputsAreAlloc && Out1->GetUses() >= 1 && Out2->GetUses() >= 1 && Out1CountOK && Out2CountOK &&
                  AllUsesInBlock(CurrentIR, Out1, Out1->GetUses() - 1, NextIt) && AllUsesInBlock(CurrentIR, Out2, Out2->GetUses() - 1, NextIt)) {
                const int64_t PairOff = static_cast<int64_t>(static_cast<int32_t>(Op->Offset));
                const uint32_t ElemBytes = IR::OpSizeToSize(IROp->Size);
                const MemAddr Addr1 = ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1, PairOff);
                const MemAddr Addr2 = ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1,
                                                     PairOff + static_cast<int64_t>(ElemBytes));

                const uint32_t Out1LastUse = (Out1ID < Nodes.size()) ? Nodes[Out1ID].LastUseOpIdx : OpIdx;
                const uint32_t Out2LastUse = (Out2ID < Nodes.size()) ? Nodes[Out2ID].LastUseOpIdx : OpIdx;

                const ForwardPlan Plan1 = FindForwardPlan(CurrentIR, Addr1, Op->Class, IROp->Size, false, false, OpSize::iInvalid, Out1,
                                                          Out1->GetUses() - 1, NextIt, OpIdx, Out1LastUse);
                const ForwardPlan Plan2 = FindForwardPlan(CurrentIR, Addr2, Op->Class, IROp->Size, false, false, OpSize::iInvalid, Out2,
                                                          Out2->GetUses() - 1, NextIt, OpIdx, Out2LastUse);

                bool PlansOK = (Plan1.Action != ForwardAction::None && Plan2.Action != ForwardAction::None);
                if (PlansOK) {
                  // Verify combined GPR and FPR pressure across all distinct live-range extensions
                  // and any temporary GPRs required by both halves of LoadMemPair.
                  std::array<LiveRangeExt, 4> Exts {};
                  size_t NumExts = 0;
                  uint16_t TempGPR = 0;
                  if (Out1->GetUses() > 1) {
                    CollectPlanPressureExts(Plan1, OpIdx, Out1LastUse, Exts.data(), NumExts, Exts.size(), TempGPR);
                  }
                  if (Out2->GetUses() > 1) {
                    CollectPlanPressureExts(Plan2, OpIdx, Out2LastUse, Exts.data(), NumExts, Exts.size(), TempGPR);
                  }
                  PlansOK = CheckCombinedPressure(Exts.data(), NumExts, OpIdx, TempGPR);
                }

                if (PlansOK) {
                  auto* BlockOp = BlockHeader->CW<IROp_CodeBlock>();
                  if (Out1->GetUses() > 1) {
                    Ref Rep1 = MaterializeForward(IREmit, CurrentIR, BlockOp, Plan1, CodeNode, OpIdx, Out1LastUse);
                    ReplaceUsesInBlock(IREmit, CurrentIR, Out1, Rep1, NextIt);
                  }
                  if (Out2->GetUses() > 1) {
                    Ref Rep2 = MaterializeForward(IREmit, CurrentIR, BlockOp, Plan2, CodeNode, OpIdx, Out2LastUse);
                    ReplaceUsesInBlock(IREmit, CurrentIR, Out2, Rep2, NextIt);
                  }
                  IREmit->Remove(CodeNode);
                  BlockModified = true;
                  HandledPair = true;
                } else if (((Plan1.Action != ForwardAction::None) != (Plan2.Action != ForwardAction::None)) && IROp->Size >= OpSize::i32Bit &&
                           IROp->Size <= OpSize::i128Bit && !Op->Addr.IsInvalid() && !Op->Addr.IsImmediate()) {
                  // Single-half LoadMemPair forwarding: replace LoadMemPair with 1 forwarded half
                  // (requiring zero extra ops) + 1 single LoadMem for the uncached half when its
                  // byte offset encodes cleanly into ARM64 ldr/ldur.
                  const bool FirstCached = (Plan1.Action != ForwardAction::None);
                  const ForwardPlan& FwdPlan = FirstCached ? Plan1 : Plan2;
                  Ref FwdOut = FirstCached ? Out1 : Out2;
                  Ref UncachedOut = FirstCached ? Out2 : Out1;
                  const uint32_t FwdLastUse = FirstCached ? Out1LastUse : Out2LastUse;
                  const uint32_t UncachedLastUse = FirstCached ? Out2LastUse : Out1LastUse;
                  const int64_t UncachedOff = FirstCached ? (PairOff + static_cast<int64_t>(ElemBytes)) : PairOff;
                  const MemAddr& UncachedAddr = FirstCached ? Addr2 : Addr1;
                  const bool FwdHalfDead = (FwdOut->GetUses() == 1);
                  const bool FwdZeroExtra = (FwdPlan.Action == ForwardAction::DirectValue);

                  if ((FwdHalfDead || FwdZeroExtra) && IsValidLoadMemImmOffset(UncachedOff, ElemBytes)) {
                    bool SplitOK = true;
                    if (!FwdHalfDead) {
                      std::array<LiveRangeExt, 2> Exts {};
                      size_t NumExts = 0;
                      uint16_t TempGPR = 0;
                      CollectPlanPressureExts(FwdPlan, OpIdx, FwdLastUse, Exts.data(), NumExts, Exts.size(), TempGPR);
                      SplitOK = CheckCombinedPressure(Exts.data(), NumExts, OpIdx, TempGPR);
                    }
                    if (SplitOK) {
                      auto* BlockOp = BlockHeader->CW<IROp_CodeBlock>();
                      if (!FwdHalfDead) {
                        Ref Rep = MaterializeForward(IREmit, CurrentIR, BlockOp, FwdPlan, CodeNode, OpIdx, FwdLastUse);
                        ReplaceUsesInBlock(IREmit, CurrentIR, FwdOut, Rep, NextIt);
                      }
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref OffNode = IREmit->Invalid();
                      if (UncachedOff != 0) {
                        OffNode = IREmit->_InlineConstant(UncachedOff).Node;
                        const uint32_t OffID = CurrentIR.GetID(OffNode).Value;
                        EnsureNodeTables(OffID + 1);
                        Nodes[OffID] =
                          NodeMeta {.DefOpIdx = OpIdx, .LastUseOpIdx = OpIdx, .UseStamp = 0, .UseCount = 0, .SRAInfoIdx = InvalidSRAIdx};
                      }
                      Ref NewLoad =
                        IREmit->_LoadMem(Op->Class, IROp->Size, CurrentIR.GetNode(Op->Addr), OffNode, OpSize::i8Bit, MemOffsetType::SXTX, 1).Node;
                      const uint32_t NewLoadID = CurrentIR.GetID(NewLoad).Value;
                      EnsureNodeTables(NewLoadID + 1);
                      Nodes[NewLoadID] = NodeMeta {
                        .DefOpIdx = OpIdx, .LastUseOpIdx = std::max(OpIdx, UncachedLastUse), .UseStamp = 0, .UseCount = 0, .SRAInfoIdx = InvalidSRAIdx};
                      if (UncachedOut->GetUses() > 1) {
                        ReplaceUsesInBlock(IREmit, CurrentIR, UncachedOut, NewLoad, NextIt);
                      }
                      IREmit->Remove(CodeNode);
                      BlockModified = true;
                      HandledPair = true;
                      ClearPendingStore();
                      ClearProvenWritable();
                      ClearCacheForInterveningLoad();
                      if (UncachedAddr.IsValid()) {
                        InsertCacheEntry(
                          MakeValueCacheEntry(CurrentIR, UncachedAddr, IROp->Size, Op->Class, NewLoad, false, /*ProvenWritable=*/false));
                      }
                    }
                  }
                }
              }
            }

            if (!HandledPair) {
              // ARM64 ldp does not order its two halves relative to each other: invalidate and do not cache either half.
              ClearPendingStore();
              ClearProvenWritable();
              ClearCacheForInterveningLoad();
            }
          } else if (OpCode == OP_VBROADCASTFROMMEM) {
            const auto* Op = IROp->C<IROp_VBroadcastFromMem>();
            const OpSize VecSize = IROp->Size;
            const OpSize ElemSize = IROp->ElementSize;
            const bool ValidVecSize = (VecSize == OpSize::i128Bit) || (SupportsSVE256 && VecSize == OpSize::i256Bit);
            const bool ValidElemSize = (ElemSize == OpSize::i8Bit || ElemSize == OpSize::i16Bit || ElemSize == OpSize::i32Bit ||
                                        ElemSize == OpSize::i64Bit || ElemSize == OpSize::i128Bit) &&
                                       (ElemSize <= VecSize);
            if (!ValidVecSize || !ValidElemSize) {
              ClearPendingStore();
              ClearCache();
              It = NextIt;
              continue;
            }

            const MemAddr LoadAddr =
              ResolveAddress(CurrentIR, Op->Address, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1, static_cast<int64_t>(Op->Offset));
            ForwardPlan Plan {};
            uint32_t LoadLastUse = OpIdx;
            uint32_t TotalUses = 0;

            if (NeedsFullForwarding) {
              const uint32_t LoadID = CurrentIR.GetID(CodeNode).Value;
              LoadLastUse = (LoadID < Nodes.size()) ? Nodes[LoadID].LastUseOpIdx : OpIdx;
              TotalUses = CodeNode->GetUses();
              const bool UsesAllInBlock =
                (TotalUses == 0) || (LoadID < Nodes.size() && Nodes[LoadID].UseStamp == BlockStamp && Nodes[LoadID].UseCount == TotalUses);
              if (UsesAllInBlock) {
                Plan = FindBroadcastForwardPlan(CurrentIR, LoadAddr, Op->Address, VecSize, ElemSize, OpIdx, LoadLastUse);
              }
            }

            if (Plan.Action != ForwardAction::None) {
              if (TotalUses > 0) {
                Ref Replacement = MaterializeForward(IREmit, CurrentIR, BlockHeader->CW<IROp_CodeBlock>(), Plan, CodeNode, OpIdx, LoadLastUse);
                ReplaceUsesInBlock(IREmit, CurrentIR, CodeNode, Replacement, NextIt);
              }
              IREmit->Remove(CodeNode);
              BlockModified = true;
            } else {
              ClearPendingStore();
              ClearProvenWritable();
              ClearCacheForInterveningLoad();
              if (LoadAddr.IsValid()) {
                CacheEntry Entry =
                  MakeValueCacheEntry(CurrentIR, LoadAddr, ElemSize, RegClass::FPR, CodeNode, /*IsTSO=*/false, /*ProvenWritable=*/false);
                Entry.KnownZeroAboveBits = FullFPRBits;
                Entry.BroadcastSize = VecSize;
                InsertCacheEntry(Entry);
              }
            }
          } else {
            ClearPendingStore();
            ClearCache();
          }

          It = NextIt;
          continue;
        }

        if (OpCode == OP_STOREPF) {
          const auto* StoreOp = IROp->C<IROp_StorePF>();
          PFCurrentValID = 0;
          PFCurrentStoreOpIdx = OpIdx;
          if (!StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate()) {
            const uint32_t ValID = StoreOp->Value.ID().Value;
            const auto* ValH = CurrentIR.GetOp<IROp_Header>(StoreOp->Value);
            if (ValH->Op != OP_LOADREGISTER && ValH->Op != OP_INLINECONSTANT && ValH->Op != OP_INLINEENTRYPOINTOFFSET) {
              PFCurrentValID = ValID;
            }
          }
          It = NextIt;
          continue;
        }

        if (OpCode == OP_STOREAF) {
          const auto* StoreOp = IROp->C<IROp_StoreAF>();
          AFCurrentValID = 0;
          AFCurrentStoreOpIdx = OpIdx;
          if (!StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate()) {
            const uint32_t ValID = StoreOp->Value.ID().Value;
            const auto* ValH = CurrentIR.GetOp<IROp_Header>(StoreOp->Value);
            if (ValH->Op != OP_LOADREGISTER && ValH->Op != OP_INLINECONSTANT && ValH->Op != OP_INLINEENTRYPOINTOFFSET) {
              AFCurrentValID = ValID;
            }
          }
          It = NextIt;
          continue;
        }

        if (NeedsFullForwarding && OpCode == OP_CONDJUMP) {
          const auto* CJ = IROp->C<IROp_CondJump>();
          uint64_t Cmp2Val = 0;
          if (!CJ->FromNZCV && (CJ->Cond == CondClass::NEQ || CJ->Cond == CondClass::EQ) && !CJ->Cmp1.IsInvalid() &&
              !CJ->Cmp1.IsImmediate() && TryGetAnyConst(CurrentIR, CJ->Cmp2, Cmp2Val) && Cmp2Val == 0) {
            const auto* CmpH = CurrentIR.GetOp<IROp_Header>(CJ->Cmp1);
            if ((CmpH->Op == OP_SUB || CmpH->Op == OP_XOR) && CmpH->Size == CJ->CompareSize && !CmpH->Args[0].IsInvalid() &&
                !CmpH->Args[0].IsImmediate() && !CmpH->Args[1].IsInvalid() && !CmpH->Args[1].IsImmediate()) {
              bool ProvablyEqual = (CmpH->Args[0].ID() == CmpH->Args[1].ID());
              if (!ProvablyEqual) {
                const auto* A0 = CurrentIR.GetOp<IROp_Header>(CmpH->Args[0]);
                const auto* A1 = CurrentIR.GetOp<IROp_Header>(CmpH->Args[1]);
                if (A0->Op == OP_ENTRYPOINTOFFSET && A1->Op == OP_ENTRYPOINTOFFSET && A0->Size == A1->Size &&
                    A0->C<IROp_EntrypointOffset>()->Offset == A1->C<IROp_EntrypointOffset>()->Offset) {
                  ProvablyEqual = true;
                } else {
                  uint64_t V0 = 0, V1 = 0;
                  if (TryGetAnyConst(CurrentIR, CmpH->Args[0], V0) && TryGetAnyConst(CurrentIR, CmpH->Args[1], V1) && V0 == V1) {
                    ProvablyEqual = true;
                  }
                }
              }
              if (ProvablyEqual) {
                // Diff == 0 always: NEQ takes FalseBlock, EQ takes TrueBlock.
                const OrderedNodeWrapper TakenWrap = (CJ->Cond == CondClass::NEQ) ? CJ->FalseBlock : CJ->TrueBlock;
                const OrderedNodeWrapper SkippedWrap = (CJ->Cond == CondClass::NEQ) ? CJ->TrueBlock : CJ->FalseBlock;
                Ref SkippedNode =
                  (!SkippedWrap.IsInvalid() && !SkippedWrap.IsImmediate() && SkippedWrap != TakenWrap) ? CurrentIR.GetNode(SkippedWrap) : nullptr;
                IREmit->SetWriteCursorBefore(CodeNode);
                IREmit->_Jump(CurrentIR.GetNode(TakenWrap));
                IREmit->Remove(CodeNode);
                if (SkippedNode && SkippedNode->GetUses() == 2 && !CFGBlocks.empty()) {
                  const auto* SkippedHdr = CurrentIR.GetOp<IROp_Header>(SkippedNode);
                  if (SkippedHdr->Op == OP_CODEBLOCK) {
                    const auto* SkippedBlock = SkippedHdr->C<IROp_CodeBlock>();
                    const uint32_t SkippedID = SkippedBlock->ID;
                    if (SkippedID < CFGBlocks.size() && SkippedBlock->EntryPoint == 0 && !CFGBlocks[SkippedID].HasUnknownPred &&
                        !CFGBlocks[SkippedID].HasSwitchTablePred && CFGBlocks[SkippedID].SuccCount == 0 &&
                        std::ranges::find(DeadTerminalBlocks, SkippedNode) == DeadTerminalBlocks.end()) {
                      DeadTerminalBlocks.push_back(SkippedNode);
                    }
                  }
                }
                ClearPendingStore();
                ClearProvenWritable();
                BlockModified = true;
                It = NextIt;
                continue;
              }
            }
          }
        }

        if (PendingSRACopyMask != 0) {
          // Preserve in-place tied-source coalescing (e.g. Bfi/RMWHandle) when a pending
          // copy destination feeds a destructive tied operand.
          const int TiedIdx = (OpCode == OP_RMWHANDLE) ? 0 : IR::TiedSource_[OpCode];
          if (TiedIdx >= 0 && TiedIdx < IR::GetArgs(OpCode)) {
            const auto TiedArg = IROp->Args[TiedIdx];
            if (!TiedArg.IsInvalid() && !TiedArg.IsImmediate()) {
              const Ref TiedNode = CurrentIR.GetNode(TiedArg);
              uint32_t Mask = PendingSRACopyMask;
              while (Mask != 0) {
                const uint32_t Reg = static_cast<uint32_t>(std::countr_zero(Mask));
                const auto& Copy = PendingSRACopies[Reg];
                for (uint8_t i = 0; i < Copy.NumReads; ++i) {
                  if (Copy.Reads[i] == TiedNode) {
                    ClearPendingSRACopy(Reg);
                    break;
                  }
                }
                Mask &= Mask - 1;
              }
            }
          } else if (EmittedSRAGPRMask && (Trait & TRAIT_PURE) && IR::GetRegClass(OpCode) == RegClass::GPR) {
            // A forwarded load can become a fixed-register copy whose destination is
            // live out. Keep the architectural write, but let an untied ALU operation
            // read the original fixed register without waiting for the copy.
            for (uint8_t i = 0; i < IR::GetArgs(OpCode); ++i) {
              const auto Arg = IROp->Args[i];
              if (Arg.IsInvalid() || Arg.IsImmediate()) {
                continue;
              }
              const auto* Read = CurrentIR.GetOp<IROp_Header>(Arg);
              uint32_t Reg;
              if (!IsSRAGPRLoad(Read, Reg) || !(PendingSRACopyMask & (1U << Reg))) {
                continue;
              }
              const auto& Copy = PendingSRACopies[Reg];
              const uint32_t Src = Copy.SrcReg;
              if (Copy.NumReads == 1 && Copy.Reads[0] == CurrentIR.GetNode(Arg) && Copy.Reads[0]->GetUses() == 1 &&
                  (EmittedSRAGPRMask & (1U << Src)) && CurrentBlockSRAGPRNode[Src] == Copy.SrcLoadNode &&
                  GPRVersion[Src] == Copy.SrcVersion && Read->Size == Copy.Size) {
                IREmit->ReplaceNodeArgument(CodeNode, i, Copy.SrcLoadNode);
                auto& LastUse = Nodes[CurrentIR.GetID(Copy.SrcLoadNode).Value].LastUseOpIdx;
                LastUse = std::max(LastUse, OpIdx);
                BlockModified = true;
              }
            }
          }
        }

        if (!(Trait & TRAIT_DSE_PRESERVING)) {
          ClearPendingStore();
          ClearProvenWritable();
        }

        // Any op not explicitly proven cache-preserving (fences, atomics, syscalls, thunks,
        // masked/gather/non-temporal memory ops, exits, etc.) invalidates the cache.
        if (!(Trait & TRAIT_CACHE_PRESERVING)) {
          ClearCache();
          if (!IsSRAPreservingBarrierOp(OpCode)) {
            InvalidateAllSRAState(FullFPRBits);
          }
        }

        It = NextIt;
      }

      if (BlockModified) {
        RemoveDeadPureCodeInBlock(IREmit, CurrentIR, BlockNode);
      }
    }
  };

  void LocalMemoryForwardingPass::Run(IREmitter* IREmit) {
    FEXCORE_PROFILE_SCOPED("PassManager::LocalMemoryForwarding");

    auto CurrentIR = IREmit->ViewIR();

    // Guard monotonic stamp counters against 32-bit wraparound.
    if (GlobalOpIdx > 0xE0000000U || BlockStamp > 0xE0000000U) {
      std::fill(Nodes.begin(), Nodes.end(), NodeMeta {});
      GlobalOpIdx = 1;
      BlockStamp = 1;
    }
    if (NextSRAVersion > 0xE0000000U) {
      NextSRAVersion = 1;
    }

    const uint16_t FullFPRBits = SupportsSVE256 ? 256 : 128;

    uint32_t ActualBlockCount = 0;
    uint32_t MaxBlockID = 0;
    uint32_t EntryBlockID = 0;
    Ref SingleBlockNode = nullptr;
    IROp_Header* SingleBlockHeader = nullptr;

    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      const uint32_t ID = BlockHeader->C<IROp_CodeBlock>()->ID;
      if (ActualBlockCount == 0) {
        EntryBlockID = ID;
        SingleBlockNode = BlockNode;
        SingleBlockHeader = BlockHeader;
      }
      MaxBlockID = std::max(MaxBlockID, ID);
      ++ActualBlockCount;
    }

    if (ActualBlockCount == 0) {
      return;
    }

    // Fast path for single-block IR (zero CFG / exit-state overhead).
    FragmentSawTSO = false;
    DeadTerminalBlocks.clear();
    if (ActualBlockCount == 1) {
      CFGBlocks.clear();
      uint32_t NumLoads = 0;
      uint32_t NumStores = 0;
      uint32_t BlockOpCount = 0;
      for (auto [CodeNode, IROp] : CurrentIR.GetCode(SingleBlockNode)) {
        const uint8_t Trait = OpTraits[IROp->Op];
        NumLoads += (Trait & TRAIT_LOAD) != 0;
        NumStores += (Trait & TRAIT_STORE) != 0;
        if (IROp->Op == OP_LOADMEMTSO || IROp->Op == OP_STOREMEMTSO) {
          FragmentSawTSO = true;
        }
        ++BlockOpCount;
      }
      if ((NumLoads + NumStores) < 2) {
        return;
      }
      InitFreshEntryState(FullFPRBits);
      ProcessBlock(IREmit, SingleBlockNode, SingleBlockHeader, BlockOpCount, /*NeedsFullForwarding=*/true, FullFPRBits);
      return;
    }

    const uint32_t NumBlockIDs = MaxBlockID + 1;
    if (NumBlockIDs > MaxCrossBlockBlocks) {
      CFGBlocks.clear();
      // Fallback to intra-block-only processing on pathologically huge block counts.
      for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
        uint32_t NumLoads = 0;
        uint32_t NumStores = 0;
        uint32_t BlockOpCount = 0;
        for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
          const uint8_t Trait = OpTraits[IROp->Op];
          NumLoads += (Trait & TRAIT_LOAD) != 0;
          NumStores += (Trait & TRAIT_STORE) != 0;
          if (IROp->Op == OP_LOADMEMTSO || IROp->Op == OP_STOREMEMTSO) {
            FragmentSawTSO = true;
          }
          ++BlockOpCount;
        }
        if ((NumLoads + NumStores) < 2) {
          continue;
        }
        InitFreshEntryState(FullFPRBits);
        ProcessBlock(IREmit, BlockNode, BlockHeader, BlockOpCount, /*NeedsFullForwarding=*/true, FullFPRBits);
      }
      return;
    }

    // Build lightweight CFG for multi-block acyclic propagation.
    CFGBlocks.assign(NumBlockIDs, CFGBlock {});
    SuccEdges.clear();
    ExitStates.assign(NumBlockIDs, BlockExitState {});
    ExitCacheEntries.clear();

    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BlockIROp->ID;
      CFGBlocks[ID].Node = BlockNode;
      CFGBlocks[ID].Header = BlockHeader;
      if (ID == EntryBlockID || BlockIROp->EntryPoint != 0) {
        CFGBlocks[ID].HasUnknownPred = true;
      }
    }

    bool MalformedCFG = false;
    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t SrcID = BlockIROp->ID;
      auto& SrcBlock = CFGBlocks[SrcID];
      SrcBlock.SuccBegin = static_cast<uint32_t>(SuccEdges.size());

      if (BlockIROp->Begin.IsInvalid() || BlockIROp->Last.IsInvalid() || BlockIROp->Last == BlockIROp->Begin) {
        continue;
      }

      auto LastIt = CurrentIR.at(BlockIROp->Last);
      auto [LastNode, LastOp] = LastIt();
      if (LastOp->Op == OP_ENDBLOCK) {
        if (LastIt == CurrentIR.at(BlockIROp->Begin)) {
          continue;
        }
        --LastIt;
      }
      auto [ExitNode, ExitOp] = LastIt();

      auto AddSucc = [&](OrderedNodeWrapper TargetWrap, bool IsSwitchTableTarget = false) {
        if (TargetWrap.IsInvalid() || TargetWrap.IsImmediate()) {
          return;
        }
        const auto* TargetHdr = CurrentIR.GetOp<IROp_Header>(TargetWrap);
        if (TargetHdr->Op != OP_CODEBLOCK) {
          MalformedCFG = true;
          return;
        }
        const uint32_t DstID = TargetHdr->C<IROp_CodeBlock>()->ID;
        if (DstID >= NumBlockIDs || CFGBlocks[DstID].Node == nullptr) {
          MalformedCFG = true;
          return;
        }
        if (IsSwitchTableTarget) {
          CFGBlocks[DstID].HasSwitchTablePred = true;
        }
        for (uint32_t i = SrcBlock.SuccBegin; i < SuccEdges.size(); ++i) {
          if (SuccEdges[i] == DstID) {
            return;
          }
        }
        SuccEdges.push_back(DstID);
        ++CFGBlocks[DstID].PredCount;
      };

      if (ExitOp->Op == OP_JUMP) {
        AddSucc(ExitOp->C<IROp_Jump>()->TargetBlock);
      } else if (ExitOp->Op == OP_CONDJUMP) {
        const auto* CondOp = ExitOp->C<IROp_CondJump>();
        AddSucc(CondOp->TrueBlock);
        AddSucc(CondOp->FalseBlock);
      } else if (ExitOp->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = ExitOp->C<IROp_SwitchJump>();
        const size_t Offset = SwitchOp->TableOffset;
        const size_t Bytes = static_cast<size_t>(SwitchOp->Count) * sizeof(OrderedNodeWrapper);
        if (SwitchOp->Count >= 2 && SwitchOp->Count <= 64 && (Offset % alignof(OrderedNodeWrapper)) == 0 &&
            Offset <= CurrentIR.GetDataSize() && Bytes <= CurrentIR.GetDataSize() - Offset) {
          AddSucc(SwitchOp->FallbackBlock);
          for (const auto Target : CurrentIR.GetSwitchJumpTargets(SwitchOp)) {
            AddSucc(Target, /*IsSwitchTableTarget=*/true);
          }
        } else {
          MalformedCFG = true;
        }
      } else if (ExitOp->Op == OP_EXITFUNCTION) {
        const auto* ExitFn = ExitOp->C<IROp_ExitFunction>();
        if (!ExitFn->CallReturnBlock.IsInvalid() && !ExitFn->CallReturnBlock.IsImmediate()) {
          const auto* RetHdr = CurrentIR.GetOp<IROp_Header>(ExitFn->CallReturnBlock);
          if (RetHdr->Op == OP_CODEBLOCK) {
            const uint32_t RetID = RetHdr->C<IROp_CodeBlock>()->ID;
            if (RetID < NumBlockIDs && CFGBlocks[RetID].Node != nullptr) {
              CFGBlocks[RetID].HasUnknownPred = true;
            }
          }
        }
      }

      SrcBlock.SuccCount = static_cast<uint32_t>(SuccEdges.size()) - SrcBlock.SuccBegin;
    }

    if (MalformedCFG) {
      for (uint32_t ID = 0; ID < NumBlockIDs; ++ID) {
        CFGBlocks[ID].HasUnknownPred = true;
      }
    }

    // Build flat predecessor adjacency lists.
    uint32_t TotalPredEdges = 0;
    PredWriteCursor.resize(NumBlockIDs);
    for (uint32_t ID = 0; ID < NumBlockIDs; ++ID) {
      CFGBlocks[ID].PredBegin = TotalPredEdges;
      PredWriteCursor[ID] = TotalPredEdges;
      TotalPredEdges += CFGBlocks[ID].PredCount;
    }
    PredEdges.resize(TotalPredEdges);
    for (uint32_t SrcID = 0; SrcID < NumBlockIDs; ++SrcID) {
      const auto& SrcBlock = CFGBlocks[SrcID];
      for (uint32_t i = 0; i < SrcBlock.SuccCount; ++i) {
        const uint32_t DstID = SuccEdges[SrcBlock.SuccBegin + i];
        PredEdges[PredWriteCursor[DstID]++] = SrcID;
      }
    }

    // Compute Reverse Post-Order across entry, secondary entry/call-return roots, and any remaining blocks.
    Visited.assign(NumBlockIDs, 0);
    DfsStack.clear();
    RPOOrder.clear();
    RPOOrder.reserve(ActualBlockCount);

    auto RunDFS = [&](uint32_t StartID) {
      if (StartID >= NumBlockIDs || CFGBlocks[StartID].Node == nullptr || Visited[StartID]) {
        return;
      }
      Visited[StartID] = 1;
      DfsStack.push_back(DfsFrame {.BlockID = StartID, .NextSucc = 0});
      while (!DfsStack.empty()) {
        auto& Frame = DfsStack.back();
        const auto& B = CFGBlocks[Frame.BlockID];
        if (Frame.NextSucc < B.SuccCount) {
          const uint32_t SuccID = SuccEdges[B.SuccBegin + Frame.NextSucc++];
          if (!Visited[SuccID]) {
            Visited[SuccID] = 1;
            DfsStack.push_back(DfsFrame {.BlockID = SuccID, .NextSucc = 0});
          }
        } else {
          RPOOrder.push_back(Frame.BlockID);
          DfsStack.pop_back();
        }
      }
    };

    RunDFS(EntryBlockID);
    for (uint32_t ID = 0; ID < NumBlockIDs; ++ID) {
      if (CFGBlocks[ID].Node != nullptr && CFGBlocks[ID].HasUnknownPred) {
        RunDFS(ID);
      }
    }
    for (uint32_t ID = 0; ID < NumBlockIDs; ++ID) {
      if (CFGBlocks[ID].Node != nullptr && !Visited[ID]) {
        RunDFS(ID);
      }
    }
    std::reverse(RPOOrder.begin(), RPOOrder.end());

    // Process blocks in RPO, propagating x86-TSO-safe SRA-backed and constant cache entries.
    for (const uint32_t BlockID : RPOOrder) {
      auto& B = CFGBlocks[BlockID];
      if (!DeadTerminalBlocks.empty() && std::ranges::find(DeadTerminalBlocks, B.Node) != DeadTerminalBlocks.end()) {
        continue;
      }
      InitBlockEntryStateFromCFG(BlockID, FullFPRBits);

      auto ViewNow = IREmit->ViewIR();
      uint32_t NumLoads = 0;
      uint32_t NumStores = 0;
      uint32_t BlockOpCount = 0;
      for (auto [CodeNode, IROp] : ViewNow.GetCode(B.Node)) {
        const uint8_t Trait = OpTraits[IROp->Op];
        NumLoads += (Trait & TRAIT_LOAD) != 0;
        NumStores += (Trait & TRAIT_STORE) != 0;
        if (IROp->Op == OP_LOADMEMTSO || IROp->Op == OP_STOREMEMTSO) {
          FragmentSawTSO = true;
        }
        ++BlockOpCount;
      }

      const bool EntryCacheEmpty = (NumCacheEntries == 0);
      const bool NeedsFullForwarding = ((NumLoads + NumStores) >= 2) || (NumLoads > 0 && !EntryCacheEmpty);
      const bool HasSuccessors = (B.SuccCount > 0);

      if (NeedsFullForwarding || HasSuccessors) {
        ProcessBlock(IREmit, B.Node, B.Header, BlockOpCount, NeedsFullForwarding, FullFPRBits);
      }

      if (HasSuccessors) {
        SaveBlockExitState(BlockID);
      }
      B.Processed = true;
    }

    if (!DeadTerminalBlocks.empty()) {
      bool UnlinkedAny = false;
      for (Ref DeadNode : DeadTerminalBlocks) {
        if (DeadNode && DeadNode->GetUses() == 2) {
          IREmit->UnlinkDeadCodeBlock(DeadNode);
          UnlinkedAny = true;
        }
      }
      if (UnlinkedAny) {
        IREmit->CompactCodeBlockIDs();
      }
    }
  }

} // namespace

fextl::unique_ptr<Pass> CreateLocalMemoryForwardingPass(bool SupportsSVE256, bool SupportsAFP) {
  return fextl::make_unique<LocalMemoryForwardingPass>(SupportsSVE256, SupportsAFP);
}

} // namespace FEXCore::IR
