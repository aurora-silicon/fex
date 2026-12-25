// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Intra-block x86-TSO-safe store-to-load forwarding and redundant load elimination
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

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
  };

  constexpr bool IsCachePreservingSideEffectOp(IROps Op) {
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
    case OP_ANDWITHFLAGS:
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
    }

    for (auto Op : {OP_LOADMEM, OP_LOADMEMTSO, OP_LOADMEMSIGNED, OP_LOADMEMPAIR}) {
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

  // Checks whether a specific use (UserOp, ArgIdx) of an FPR node strictly observes
  // only bits [LoadBits - 1 : 0], even when FEAT_AFP (FPCR.NEP == 1) is active.
  bool FPRUseOnlyReadsLowBits(const IROp_Header* UserOp, uint8_t ArgIdx, OpSize LoadSize) {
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
    case OP_VEXTRACTTOGPR: {
      const auto* Op = UserOp->C<IROp_VExtractToGPR>();
      return ArgIdx == IROp_VExtractToGPR::Vector_Index && Op->Index == 0 && UserOp->Size <= LoadSize && UserOp->ElementSize <= LoadSize;
    }
    case OP_VINSELEMENT: {
      const auto* Op = UserOp->C<IROp_VInsElement>();
      return ArgIdx == IROp_VInsElement::SrcVector_Index && Op->SrcIdx == 0 && UserOp->ElementSize <= LoadSize;
    }
    case OP_VFADDSCALARINSERT:
    case OP_VFSUBSCALARINSERT:
    case OP_VFMULSCALARINSERT:
    case OP_VFDIVSCALARINSERT:
    case OP_VFMINSCALARINSERT:
    case OP_VFMAXSCALARINSERT:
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
    case OP_VFNMLSSCALARINSERT:
      // Arg 0 is Upper (upper lanes copied into Dst). Args 1..3 only read lane 0,
      // and if LoadNode were also Arg 0, the loop over all Args catches and rejects it.
      return (ArgIdx >= 1 && ArgIdx <= 3) && UserOp->ElementSize <= LoadSize;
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
  };

  struct CacheEntry {
    MemAddr Addr {};
    OpSize Size {OpSize::iInvalid};
    RegClass Class {RegClass::Invalid};
    Ref ValueNode {nullptr};
    uint32_t ValueNodeID {0};
    bool IsTSO {false};
    bool IsConst {false};
    bool IsInlineConst {false};
    uint64_t ConstVal {0};
    uint16_t KnownZeroAboveBits {256};
    uint8_t KnownSignExtFromBits {0};
    OpSize KnownSignExtDestSize {OpSize::iInvalid};
  };

  // Returns true if two memory accesses are PROVABLY non-overlapping.
  bool ProvablyDisjoint(const MemAddr& A, uint32_t ABytes, const MemAddr& B, uint32_t BBytes) {
    if (!A.IsValid() || !B.IsValid() || !A.SameBase(B)) {
      return false;
    }
    if (A.HasDynamicOffset || B.HasDynamicOffset) {
      return false;
    }
    if (A.Is32BitWrap) {
      // Modular 32-bit range disjointness: holds for all 32-bit base values, even across wraparound.
      const uint32_t D1 = static_cast<uint32_t>(A.Disp);
      const uint32_t D2 = static_cast<uint32_t>(B.Disp);
      return static_cast<uint32_t>(D2 - D1) >= ABytes && static_cast<uint32_t>(D1 - D2) >= BBytes;
    }
    // Both Disps are bounded within +/- MaxBoundedDisp (1 GiB) and sizes <= 32, so integer
    // range comparison is exact mod 2^64 for every 64-bit base value.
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

    std::array<CacheEntry, MaxCacheEntries> Cache {};
    uint8_t NumCacheEntries {0};

    uint32_t CurrentBlockStartOpIdx {0};
    uint32_t CurrentBlockOpCount {0};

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

    void InvalidateAliasingEntries(const MemAddr& StoreAddr, uint32_t StoreBytes) {
      if (!StoreAddr.IsValid() || StoreAddr.HasDynamicOffset) {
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
      if (!Entry.Addr.IsValid() || !Entry.ValueNode) {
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

    uint16_t ComputeGPRKnownZeroAboveBits(const IRListView& CurrentIR, Ref Node) const {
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
      case OP_VEXTRACTTOGPR: return static_cast<uint16_t>(IR::OpSizeAsBits(H->Size));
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
        return Upper;
      }
      case OP_ADD:
      case OP_SUB:
      case OP_OR:
      case OP_XOR:
      case OP_NOT:
      case OP_NEG:
      case OP_MUL:
      case OP_UMUL:
      case OP_LSHL:
      case OP_LSHR:
      case OP_ASHR:
      case OP_ROR:
      case OP_ADDSHIFT:
      case OP_SUBSHIFT:
      case OP_ANDSHIFT:
      case OP_XORSHIFT:
      case OP_XORNSHIFT:
      case OP_ORLSHL:
      case OP_ORLSHR:
      case OP_ANDN:
      case OP_ADC:
      case OP_SBB:
      case OP_ADCZERO:
      case OP_ADDWITHFLAGS:
      case OP_SUBWITHFLAGS:
      case OP_ANDWITHFLAGS:
      case OP_ADCWITHFLAGS:
      case OP_ADCZEROWITHFLAGS:
      case OP_SBBWITHFLAGS:
      case OP_SELECT:
      case OP_NZCVSELECT:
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

    uint16_t ComputeFPRKnownZeroAboveBits(const IRListView& CurrentIR, Ref Node) const {
      const uint16_t FullWidth = SupportsSVE256 ? 256 : 128;
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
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
      case OP_VCASTFROMGPR: return static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize));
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
      case OP_VFSQRTSCALARINSERT:
      case OP_VFRSQRTSCALARINSERT:
      case OP_VFRECPSCALARINSERT:
        if (!SupportsAFP && H->Size == H->ElementSize) {
          return static_cast<uint16_t>(IR::OpSizeAsBits(H->ElementSize));
        }
        return H->Size == OpSize::i256Bit ? FullWidth : 128;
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

        if (H->Op == OP_PUSH && H->Size == OpSize::i64Bit) {
          const auto* PushOp = H->C<IROp_Push>();
          const uint32_t ValueBytes = IR::OpSizeToSize(PushOp->ValueSize);
          if (!SafeAddDisp(Disp, -static_cast<int64_t>(ValueBytes), Disp)) {
            return {};
          }
          Cur = PushOp->Addr;
          continue;
        }

        if (H->Op == OP_ADD && H->Size == OpSize::i64Bit) {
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
        } else if (H->Op == OP_SUB && H->Size == OpSize::i64Bit) {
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
          if (!IsValidOffsetType(OffsetType) || !IsValidOffsetScale(OffsetScale)) {
            return {};
          }
          Result.HasDynamicOffset = true;
          Result.DynOffsetID = OffsetWrap.ID().Value;
          Result.DynOffsetType = OffsetType;
          Result.DynOffsetScale = OffsetScale;
        }
      }

      // Handle 32-bit wrapped base+const addresses (e.g. 32-bit TSO frames [ebp-0x200])
      // only when no additional 64-bit MemOffset or dynamic offset is added on top.
      const auto* AddrH = CurrentIR.GetOp<IROp_Header>(AddrWrap);
      if (!Result.HasDynamicOffset && TotalDisp == 0 && (AddrH->Op == OP_ADD || AddrH->Op == OP_SUB) && AddrH->Size == OpSize::i32Bit) {
        uint64_t C = 0;
        OrderedNodeWrapper Inner {};
        int32_t Delta32 = 0;
        bool Matched32 = false;
        if (AddrH->Op == OP_ADD && TryGetAnyConst(CurrentIR, AddrH->Args[1], C)) {
          Inner = AddrH->Args[0];
          Delta32 = static_cast<int32_t>(static_cast<uint32_t>(C));
          Matched32 = true;
        } else if (AddrH->Op == OP_ADD && TryGetAnyConst(CurrentIR, AddrH->Args[0], C)) {
          Inner = AddrH->Args[1];
          Delta32 = static_cast<int32_t>(static_cast<uint32_t>(C));
          Matched32 = true;
        } else if (AddrH->Op == OP_SUB && TryGetAnyConst(CurrentIR, AddrH->Args[1], C)) {
          Inner = AddrH->Args[0];
          Delta32 = static_cast<int32_t>(-static_cast<uint32_t>(C));
          Matched32 = true;
        }
        if (Matched32 && !Inner.IsInvalid() && !Inner.IsImmediate()) {
          const auto* InnerH = CurrentIR.GetOp<IROp_Header>(Inner);
          if (InnerH->Op != OP_FORMCONTEXTADDRESS) {
            uint32_t Reg = 0;
            const uint32_t InnerID = Inner.ID().Value;
            if (IsSRAGPRLoad(InnerH, Reg)) {
              if (const auto* M = GetSRALoadMeta(InnerID); M && M->Base.Kind == BaseKind::SRAGPR && M->Base.Disp == 0) {
                Result.Kind = BaseKind::SRAGPR;
                Result.BaseKey = M->Base.BaseKey;
                Result.SRAVersion = M->Base.SRAVersion;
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
            Result.Disp = static_cast<int64_t>(static_cast<uint32_t>(Delta32));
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
      Result.Kind = Base.Kind;
      Result.BaseKey = Base.BaseKey;
      Result.SRAVersion = Base.SRAVersion;
      Result.Disp = Combined;
      return Result;
    }

    bool AllFPRUsesOnlyReadLowBits(const IRListView& CurrentIR, Ref LoadNode, uint32_t ExpectedUsesAfter, NodeIterator SearchStart,
                                   OpSize LoadSize) const {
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
            if (!FPRUseOnlyReadsLowBits(Op, i, LoadSize)) {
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

    bool PressureWithinBudget(RegClass Class, uint32_t StartGlobalIdx, uint32_t EndGlobalIdx) const {
      if (EndGlobalIdx <= StartGlobalIdx || StartGlobalIdx < CurrentBlockStartOpIdx) {
        return true;
      }
      const uint32_t StartLocal = StartGlobalIdx - CurrentBlockStartOpIdx;
      const uint32_t EndLocal = std::min<uint32_t>(EndGlobalIdx - CurrentBlockStartOpIdx, CurrentBlockOpCount);
      const auto& LiveVec = (Class == RegClass::GPR) ? LiveGPR : LiveFPR;
      const uint16_t Budget = (Class == RegClass::GPR) ? MaxLiveGPRBudget : MaxLiveFPRBudget;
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

    // Checks if extending Entry's value to TargetEndOpIdx is acceptable under dynamic register-pressure
    // and SRA-coalescing guards. Does NOT mutate tracking state; call CommitLiveRangeExtension on hit.
    bool CanExtendValue(const IRListView& CurrentIR, const CacheEntry& Entry, uint32_t CurrentOpIdx, uint32_t TargetEndOpIdx,
                        uint32_t& OutPressureStartIdx) const {
      OutPressureStartIdx = TargetEndOpIdx;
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

      if (IsOverwrittenSRA) {
        // Extending across an SRA overwrite breaks coalescing and forces RegisterAllocationPass to
        // materialize a temporary copy (often +1..+2 mov instructions replacing 1 load).
        return false;
      }

      const uint32_t MaxDist = (Entry.Class == RegClass::GPR) ? MaxGPRLiveRangeExt : MaxFPRLiveRangeExt;
      const uint32_t Distance = (CurrentOpIdx > ValLastUse) ? (CurrentOpIdx - ValLastUse) : 0;
      if (Distance > MaxDist) {
        return false;
      }

      if (!PressureWithinBudget(Entry.Class, ValLastUse, TargetEndOpIdx)) {
        return false;
      }

      OutPressureStartIdx = ValLastUse;
      return true;
    }

    void CommitLiveRangeExtension(const CacheEntry& Entry, uint32_t PressureStartIdx, uint32_t NewLastUse) {
      if (Entry.IsConst) {
        return;
      }
      const uint32_t ValID = Entry.ValueNodeID;
      EnsureNodeTables(ValID + 1);
      if (NewLastUse > PressureStartIdx) {
        AddPressureRange(Entry.Class, PressureStartIdx, NewLastUse);
      }
      if (NewLastUse > Nodes[ValID].LastUseOpIdx) {
        Nodes[ValID].LastUseOpIdx = NewLastUse;
      }
    }

    enum class ForwardAction : uint8_t {
      None,
      DirectValue,
      NewConstant,
      EmitBfe,
      EmitSbfe,
      EmitVMov,
    };

    struct ForwardPlan {
      ForwardAction Action {ForwardAction::None};
      const CacheEntry* Entry {nullptr};
      uint64_t ConstVal {0};
      OpSize OpSizeArg {OpSize::iInvalid};
      uint8_t Width {0};
      uint8_t Lsb {0};
      uint32_t PressureStartIdx {0};
    };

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
        if (E.Class != LoadClass) {
          continue;
        }
        if (LoadIsTSO && !E.IsTSO) {
          continue;
        }
        if (!E.Addr.SameBase(LoadAddr)) {
          continue;
        }

        uint32_t ByteDelta = 0;
        if (LoadAddr.HasDynamicOffset || E.Addr.HasDynamicOffset) {
          if (!LoadAddr.HasDynamicOffset || !E.Addr.HasDynamicOffset || LoadAddr.DynOffsetID != E.Addr.DynOffsetID ||
              LoadAddr.DynOffsetType != E.Addr.DynOffsetType || LoadAddr.DynOffsetScale != E.Addr.DynOffsetScale ||
              LoadAddr.Disp != E.Addr.Disp || E.Size != LoadSize) {
            continue;
          }
        } else if (LoadAddr.Is32BitWrap) {
          if (LoadAddr.Disp != E.Addr.Disp || E.Size != LoadSize) {
            continue;
          }
        } else {
          const uint32_t EntryBytes = IR::OpSizeToSize(E.Size);
          if (LoadClass == RegClass::GPR) {
            if (LoadAddr.Disp < E.Addr.Disp ||
                (LoadAddr.Disp + static_cast<int64_t>(LoadBytes)) > (E.Addr.Disp + static_cast<int64_t>(EntryBytes))) {
              continue;
            }
            ByteDelta = static_cast<uint32_t>(LoadAddr.Disp - E.Addr.Disp);
          } else {
            // FPR: only match at offset 0 (same Disp, LoadBytes <= EntryBytes).
            if (LoadAddr.Disp != E.Addr.Disp || LoadBytes > EntryBytes) {
              continue;
            }
          }
        }

        const uint8_t BitOffset = static_cast<uint8_t>(ByteDelta * 8);

        if (LoadClass == RegClass::GPR) {
          if (IsSigned) {
            if (E.IsConst) {
              const uint64_t Shifted = (BitOffset >= 64) ? 0ULL : (E.ConstVal >> BitOffset);
              const uint64_t SExt = SignExtendBits(Shifted, LoadBits, SignedDestSize);
              if (!E.IsInlineConst && BitOffset == 0 && SExt == E.ConstVal) {
                return ForwardPlan {.Action = ForwardAction::DirectValue, .Entry = &E, .PressureStartIdx = DirectTargetEnd};
              }
              if (IsSingleInsnConst(SExt)) {
                return ForwardPlan {.Action = ForwardAction::NewConstant, .Entry = &E, .ConstVal = SExt};
              }
              if (E.IsInlineConst) {
                continue;
              }
            }

            if (BitOffset == 0 && E.KnownSignExtFromBits == LoadBits && E.KnownSignExtDestSize == SignedDestSize) {
              uint32_t PStart = DirectTargetEnd;
              if (CanExtendValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, PStart)) {
                return ForwardPlan {.Action = ForwardAction::DirectValue, .Entry = &E, .PressureStartIdx = PStart};
              }
              continue;
            }

            if (SignedDestSize == OpSize::i32Bit && static_cast<uint32_t>(BitOffset) + LoadBits > 32) {
              continue;
            }

            uint32_t PStart = CurrentOpIdx;
            if (CanExtendValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, PStart)) {
              return ForwardPlan {
                .Action = ForwardAction::EmitSbfe,
                .Entry = &E,
                .OpSizeArg = SignedDestSize,
                .Width = static_cast<uint8_t>(LoadBits),
                .Lsb = BitOffset,
                .PressureStartIdx = PStart,
              };
            }
            continue;
          }

          // Unsigned / normal GPR load.
          if (E.IsConst) {
            const uint64_t Shifted = (BitOffset >= 64) ? 0ULL : (E.ConstVal >> BitOffset);
            const uint64_t Masked = Shifted & LowBitsMask(LoadBits);
            if (!E.IsInlineConst && BitOffset == 0 && Masked == E.ConstVal) {
              return ForwardPlan {.Action = ForwardAction::DirectValue, .Entry = &E, .PressureStartIdx = DirectTargetEnd};
            }
            if (IsSingleInsnConst(Masked)) {
              return ForwardPlan {.Action = ForwardAction::NewConstant, .Entry = &E, .ConstVal = Masked};
            }
            if (E.IsInlineConst) {
              continue;
            }
          }

          if (BitOffset == 0 && E.KnownZeroAboveBits <= LoadBits) {
            uint32_t PStart = DirectTargetEnd;
            if (CanExtendValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, PStart)) {
              return ForwardPlan {.Action = ForwardAction::DirectValue, .Entry = &E, .PressureStartIdx = PStart};
            }
            continue;
          }

          uint32_t PStart = CurrentOpIdx;
          if (CanExtendValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, PStart)) {
            return ForwardPlan {
              .Action = ForwardAction::EmitBfe,
              .Entry = &E,
              .OpSizeArg = OpSize::i64Bit,
              .Width = static_cast<uint8_t>(LoadBits),
              .Lsb = BitOffset,
              .PressureStartIdx = PStart,
            };
          }
          continue;
        } else {
          // FPR load.
          const uint16_t MaxArchBits = SupportsSVE256 ? 256 : 128;
          const bool UpperClean = (E.KnownZeroAboveBits <= LoadBits) || (LoadBits >= MaxArchBits);
          if (UpperClean) {
            uint32_t PStart = DirectTargetEnd;
            if (CanExtendValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, PStart)) {
              return ForwardPlan {.Action = ForwardAction::DirectValue, .Entry = &E, .PressureStartIdx = PStart};
            }
            continue;
          }

          // Upper lanes may be dirty: check if all consumers strictly read low LoadBits.
          if (LoadNode && AllFPRUsesOnlyReadLowBits(CurrentIR, LoadNode, ExpectedUsesAfter, AfterLoadIt, LoadSize)) {
            uint32_t PStart = DirectTargetEnd;
            if (CanExtendValue(CurrentIR, E, CurrentOpIdx, DirectTargetEnd, PStart)) {
              return ForwardPlan {.Action = ForwardAction::DirectValue, .Entry = &E, .PressureStartIdx = PStart};
            }
            continue;
          }

          // Single-instruction VMov zero-extension is available for i64Bit (mov dD, dS)
          // and i128Bit on SVE256 (mov qD, qS). Sub-64-bit VMov emits 2-3 insns (movi+ins),
          // so skip forwarding when upper lanes of a <= 32-bit FPR load are observed.
          if (LoadSize == OpSize::i64Bit || (SupportsSVE256 && LoadSize == OpSize::i128Bit)) {
            uint32_t PStart = CurrentOpIdx;
            if (CanExtendValue(CurrentIR, E, CurrentOpIdx, CurrentOpIdx, PStart)) {
              return ForwardPlan {
                .Action = ForwardAction::EmitVMov,
                .Entry = &E,
                .OpSizeArg = LoadSize,
                .PressureStartIdx = PStart,
              };
            }
          }
          continue;
        }
      }

      return {};
    }

    Ref MaterializeForward(IREmitter* IREmit, const IRListView& CurrentIR, IROp_CodeBlock* Block, const ForwardPlan& Plan,
                           Ref InsertBeforeNode, uint32_t CurrentOpIdx, uint32_t LoadLastUse) {
      Ref Replacement = nullptr;
      switch (Plan.Action) {
      case ForwardAction::DirectValue:
        Replacement = Plan.Entry->ValueNode;
        CommitLiveRangeExtension(*Plan.Entry, Plan.PressureStartIdx, std::max(CurrentOpIdx, LoadLastUse));
        break;
      case ForwardAction::NewConstant:
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_Constant(static_cast<int64_t>(Plan.ConstVal)).Node;
        break;
      case ForwardAction::EmitBfe:
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_Bfe(Plan.OpSizeArg, Plan.Width, Plan.Lsb, Plan.Entry->ValueNode).Node;
        if (Plan.Lsb == 0) {
          Block->PartialRegFlags |= 0x01U;
          CurrentIR.GetHeader()->HasPartialRegCandidate = true;
        }
        CommitLiveRangeExtension(*Plan.Entry, Plan.PressureStartIdx, CurrentOpIdx);
        break;
      case ForwardAction::EmitSbfe:
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_Sbfe(Plan.OpSizeArg, Plan.Width, Plan.Lsb, Plan.Entry->ValueNode).Node;
        if (Plan.Lsb == 0) {
          Block->PartialRegFlags |= 0x01U;
          CurrentIR.GetHeader()->HasPartialRegCandidate = true;
        }
        CommitLiveRangeExtension(*Plan.Entry, Plan.PressureStartIdx, CurrentOpIdx);
        break;
      case ForwardAction::EmitVMov:
        IREmit->SetWriteCursorBefore(InsertBeforeNode);
        Replacement = IREmit->_VMov(Plan.OpSizeArg, Plan.Entry->ValueNode).Node;
        CommitLiveRangeExtension(*Plan.Entry, Plan.PressureStartIdx, CurrentOpIdx);
        break;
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

    CacheEntry MakeValueCacheEntry(const IRListView& CurrentIR, const MemAddr& Addr, OpSize Size, RegClass Class, Ref ValNode, bool IsTSO) const {
      CacheEntry Entry {};
      Entry.Addr = Addr;
      Entry.Size = Size;
      Entry.Class = Class;
      Entry.ValueNode = ValNode;
      Entry.ValueNodeID = CurrentIR.GetID(ValNode).Value;
      Entry.IsTSO = IsTSO;

      if (Class == RegClass::GPR) {
        bool IsInline = false;
        uint64_t CVal = 0;
        if (TryGetAnyConst(CurrentIR, CurrentIR.WrapNode(ValNode), CVal, &IsInline)) {
          Entry.IsConst = true;
          Entry.IsInlineConst = IsInline;
          Entry.ConstVal = CVal;
        }
        Entry.KnownZeroAboveBits = ComputeGPRKnownZeroAboveBits(CurrentIR, ValNode);
        const auto* ValH = CurrentIR.GetOp<IROp_Header>(ValNode);
        if (ValH->Op == OP_LOADMEMSIGNED) {
          Entry.KnownSignExtFromBits = static_cast<uint8_t>(IR::OpSizeAsBits(ValH->C<IROp_LoadMemSigned>()->LoadSize));
          Entry.KnownSignExtDestSize = ValH->Size;
        } else if (ValH->Op == OP_SBFE && ValH->C<IROp_Sbfe>()->lsb == 0) {
          Entry.KnownSignExtFromBits = ValH->C<IROp_Sbfe>()->Width;
          Entry.KnownSignExtDestSize = ValH->Size;
        }
      } else {
        Entry.KnownZeroAboveBits = ComputeFPRKnownZeroAboveBits(CurrentIR, ValNode);
      }
      return Entry;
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

    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      // Fast skip for blocks without at least one load and two memory ops.
      uint32_t NumLoads = 0;
      uint32_t NumStores = 0;
      uint32_t BlockOpCount = 0;
      for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
        const uint8_t Trait = OpTraits[IROp->Op];
        NumLoads += (Trait & TRAIT_LOAD) != 0;
        NumStores += (Trait & TRAIT_STORE) != 0;
        ++BlockOpCount;
      }
      if (NumLoads == 0 || (NumLoads + NumStores) < 2) {
        continue;
      }

      ++BlockStamp;
      const uint32_t BlockStartOpIdx = GlobalOpIdx;
      GlobalOpIdx += BlockOpCount + 1;
      CurrentBlockStartOpIdx = BlockStartOpIdx;
      CurrentBlockOpCount = BlockOpCount;

      // Pre-scan the block once to record def/last-use op indices, block use counts, and dynamic register-pressure profiles.
      {
        EnsureNodeTables(CurrentIR.GetSSACount() + 64);
        DynamicDefs.clear();
        SRALoads.clear();
        uint32_t OpIdx = BlockStartOpIdx;
        uint32_t LocalIdx = 0;
        for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
          const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
          auto& Meta = Nodes[ID];
          Meta.DefOpIdx = OpIdx;
          Meta.LastUseOpIdx = OpIdx;
          Meta.SRAInfoIdx = InvalidSRAIdx;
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

      // Reset per-block state (strictly intra-block analysis).
      ClearCache();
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

        // Track SRA register loads and stores for linear-base resolution, upper-bit state, and coalescing guards.
        if (Trait & TRAIT_SRA) {
          uint32_t Reg = 0;
          if (IsSRAGPRLoad(IROp, Reg)) {
            const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
            if (SRALoads.size() < InvalidSRAIdx) {
              Nodes[ID].SRAInfoIdx = static_cast<uint16_t>(SRALoads.size());
              SRALoads.push_back(SRALoadMeta {
                .Version = GPRVersion[Reg],
                .KnownZeroAboveBits = GPRKnownZeroAboveBits[Reg],
                .Base = GPRLinearBase[Reg],
              });
            }
          } else if (IsSRAFPRLoad(IROp, Reg)) {
            const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
            if (SRALoads.size() < InvalidSRAIdx) {
              Nodes[ID].SRAInfoIdx = static_cast<uint16_t>(SRALoads.size());
              SRALoads.push_back(SRALoadMeta {
                .Version = FPRVersion[Reg],
                .KnownZeroAboveBits = FPRKnownZeroAboveBits[Reg],
              });
            }
          } else if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
            const auto* StoreOp = IROp->C<IROp_StoreRegister>();
            LinearBase NewBase = ResolveLinearBase64(CurrentIR, StoreOp->Value);
            uint16_t NewKnownZero = 64;
            if (!StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate()) {
              NewKnownZero = ComputeGPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(StoreOp->Value));
            }
            GPRVersion[Reg] = NextSRAVersion++;
            GPRKnownZeroAboveBits[Reg] = NewKnownZero;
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
          } else if (IsSRAFPRStore(CodeNode, IROp, Reg)) {
            const auto* StoreOp = IROp->C<IROp_StoreRegister>();
            uint16_t NewKnownZero = FullFPRBits;
            if (!StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate()) {
              NewKnownZero = ComputeFPRKnownZeroAboveBits(CurrentIR, CurrentIR.GetNode(StoreOp->Value));
            }
            FPRVersion[Reg] = NextSRAVersion++;
            FPRKnownZeroAboveBits[Reg] = NewKnownZero;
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
              ClearCache();
              It = NextIt;
              continue;
            }

            const MemAddr StoreAddr = ResolveAddress(CurrentIR, AddrWrap, OffsetWrap, OffsetType, OffsetScale);
            const uint32_t StoreBytes = IR::OpSizeToSize(IROp->Size);
            InvalidateAliasingEntries(StoreAddr, StoreBytes);

            if (StoreAddr.IsValid() && !ValueWrap.IsInvalid() && !ValueWrap.IsImmediate()) {
              Ref ValNode = CurrentIR.GetNode(ValueWrap);
              InsertCacheEntry(MakeValueCacheEntry(CurrentIR, StoreAddr, IROp->Size, Class, ValNode, IsTSO));
            }
          } else if (OpCode == OP_STOREMEMPAIR) {
            const auto* Op = IROp->C<IROp_StoreMemPair>();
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
                InsertCacheEntry(MakeValueCacheEntry(CurrentIR, Addr1, IROp->Size, Op->Class, CurrentIR.GetNode(Op->Value1), false));
              }
              if (!Op->Value2.IsInvalid() && !Op->Value2.IsImmediate()) {
                InsertCacheEntry(MakeValueCacheEntry(CurrentIR, Addr2, IROp->Size, Op->Class, CurrentIR.GetNode(Op->Value2), false));
              }
            }
          } else if (OpCode == OP_PUSH) {
            const auto* Op = IROp->C<IROp_Push>();
            if (IROp->Size != OpSize::i64Bit || !IsValidMemAccessSize(RegClass::GPR, Op->ValueSize, SupportsSVE256)) {
              ClearCache();
              It = NextIt;
              continue;
            }
            const uint32_t ValueBytes = IR::OpSizeToSize(Op->ValueSize);
            const MemAddr StoreAddr =
              ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1, -static_cast<int64_t>(ValueBytes));
            InvalidateAliasingEntries(StoreAddr, ValueBytes);
            if (StoreAddr.IsValid() && !Op->Value.IsInvalid() && !Op->Value.IsImmediate()) {
              InsertCacheEntry(MakeValueCacheEntry(CurrentIR, StoreAddr, Op->ValueSize, RegClass::GPR, CurrentIR.GetNode(Op->Value), false));
            }
          } else {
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
              ClearCache();
              It = NextIt;
              continue;
            }

            const uint32_t LoadID = CurrentIR.GetID(CodeNode).Value;
            const uint32_t LoadLastUse = (LoadID < Nodes.size()) ? Nodes[LoadID].LastUseOpIdx : OpIdx;
            const uint32_t TotalUses = CodeNode->GetUses();
            const bool UsesAllInBlock =
              (TotalUses == 0) || (LoadID < Nodes.size() && Nodes[LoadID].UseStamp == BlockStamp && Nodes[LoadID].UseCount == TotalUses);
            const MemAddr LoadAddr = ResolveAddress(CurrentIR, AddrWrap, OffsetWrap, OffsetType, OffsetScale);
            const ForwardPlan Plan = UsesAllInBlock ? FindForwardPlan(CurrentIR, LoadAddr, Class, LoadSize, IsTSO, IsSigned, SignedDestSize,
                                                                      CodeNode, TotalUses, NextIt, OpIdx, LoadLastUse) :
                                                      ForwardPlan {};

            if (Plan.Action != ForwardAction::None) {
              if (TotalUses > 0) {
                Ref Replacement = MaterializeForward(IREmit, CurrentIR, BlockHeader->CW<IROp_CodeBlock>(), Plan, CodeNode, OpIdx, LoadLastUse);
                ReplaceUsesInBlock(IREmit, CurrentIR, CodeNode, Replacement, NextIt);
              }
              IREmit->Remove(CodeNode);
              BlockModified = true;
              // Eliminated load executed no hardware read, so cache remains intact under x86-TSO.
            } else {
              // Intervening non-matching hardware load MUST invalidate all prior entries under x86-TSO
              // (prevents seqlock / CoRR / W->R->R ordering violations).
              ClearCache();
              if (LoadAddr.IsValid()) {
                InsertCacheEntry(MakeValueCacheEntry(CurrentIR, LoadAddr, LoadSize, Class, CodeNode, IsTSO));
              }
            }
          } else if (OpCode == OP_LOADMEMPAIR) {
            const auto* Op = IROp->C<IROp_LoadMemPair>();
            bool EliminatedPair = false;
            if (IsValidMemAccessSize(Op->Class, IROp->Size, SupportsSVE256) && !Op->OutValue1.IsInvalid() && !Op->OutValue2.IsInvalid() &&
                Op->OutValue1.ID() != Op->OutValue2.ID()) {
              Ref Out1 = CurrentIR.GetNode(Op->OutValue1);
              Ref Out2 = CurrentIR.GetNode(Op->OutValue2);
              const auto Out1Op = CurrentIR.GetOp<IROp_Header>(Out1)->Op;
              const auto Out2Op = CurrentIR.GetOp<IROp_Header>(Out2)->Op;
              const bool OutputsAreAlloc =
                (Out1Op == OP_ALLOCATEGPR || Out1Op == OP_ALLOCATEFPR) && (Out2Op == OP_ALLOCATEGPR || Out2Op == OP_ALLOCATEFPR);

              if (OutputsAreAlloc && Out1->GetUses() >= 1 && Out2->GetUses() >= 1 &&
                  AllUsesInBlock(CurrentIR, Out1, Out1->GetUses() - 1, NextIt) && AllUsesInBlock(CurrentIR, Out2, Out2->GetUses() - 1, NextIt)) {
                const int64_t PairOff = static_cast<int64_t>(static_cast<int32_t>(Op->Offset));
                const uint32_t ElemBytes = IR::OpSizeToSize(IROp->Size);
                const MemAddr Addr1 = ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1, PairOff);
                const MemAddr Addr2 = ResolveAddress(CurrentIR, Op->Addr, OrderedNodeWrapper {}, MemOffsetType::SXTX, 1,
                                                     PairOff + static_cast<int64_t>(ElemBytes));

                const uint32_t Out1ID = CurrentIR.GetID(Out1).Value;
                const uint32_t Out2ID = CurrentIR.GetID(Out2).Value;
                const uint32_t Out1LastUse = (Out1ID < Nodes.size()) ? Nodes[Out1ID].LastUseOpIdx : OpIdx;
                const uint32_t Out2LastUse = (Out2ID < Nodes.size()) ? Nodes[Out2ID].LastUseOpIdx : OpIdx;

                const ForwardPlan Plan1 = FindForwardPlan(CurrentIR, Addr1, Op->Class, IROp->Size, false, false, OpSize::iInvalid, Out1,
                                                          Out1->GetUses() - 1, NextIt, OpIdx, Out1LastUse);
                const ForwardPlan Plan2 = FindForwardPlan(CurrentIR, Addr2, Op->Class, IROp->Size, false, false, OpSize::iInvalid, Out2,
                                                          Out2->GetUses() - 1, NextIt, OpIdx, Out2LastUse);

                bool PlansOK = (Plan1.Action != ForwardAction::None && Plan2.Action != ForwardAction::None);
                if (PlansOK) {
                  // Verify combined pressure when both halves extend distinct live ranges.
                  const uint32_t End1 = (Plan1.Action == ForwardAction::DirectValue) ? std::max(OpIdx, Out1LastUse) : OpIdx;
                  const uint32_t End2 = (Plan2.Action == ForwardAction::DirectValue) ? std::max(OpIdx, Out2LastUse) : OpIdx;
                  const bool Ext1 = !Plan1.Entry->IsConst && End1 > Plan1.PressureStartIdx;
                  const bool Ext2 = !Plan2.Entry->IsConst && End2 > Plan2.PressureStartIdx && Plan2.Entry->ValueNodeID != Plan1.Entry->ValueNodeID;
                  if (Ext1 && Ext2) {
                    const uint32_t OverlapStart = std::max(Plan1.PressureStartIdx, Plan2.PressureStartIdx);
                    const uint32_t OverlapEnd = std::min(End1, End2);
                    if (OverlapEnd > OverlapStart && OverlapStart >= CurrentBlockStartOpIdx) {
                      const uint32_t SLocal = OverlapStart - CurrentBlockStartOpIdx;
                      const uint32_t ELocal = std::min<uint32_t>(OverlapEnd - CurrentBlockStartOpIdx, CurrentBlockOpCount);
                      const auto& LiveVec = (Op->Class == RegClass::GPR) ? LiveGPR : LiveFPR;
                      const uint16_t Budget = (Op->Class == RegClass::GPR) ? MaxLiveGPRBudget : MaxLiveFPRBudget;
                      for (uint32_t k = SLocal; k < ELocal; ++k) {
                        if (LiveVec[k] + 2 > Budget) {
                          PlansOK = false;
                          break;
                        }
                      }
                    }
                  }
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
                  EliminatedPair = true;
                }
              }
            }

            if (!EliminatedPair) {
              // ARM64 ldp does not order its two halves relative to each other: invalidate and do not cache either half.
              ClearCache();
            }
          } else {
            ClearCache();
          }

          It = NextIt;
          continue;
        }

        // Any op not explicitly proven cache-preserving (fences, atomics, syscalls, thunks,
        // masked/gather/non-temporal memory ops, branches, etc.) invalidates the cache.
        if (!(Trait & TRAIT_CACHE_PRESERVING)) {
          ClearCache();
        }

        It = NextIt;
      }

      if (BlockModified) {
        RemoveDeadPureCodeInBlock(IREmit, CurrentIR, BlockNode);
      }
    }
  }

} // namespace

fextl::unique_ptr<Pass> CreateLocalMemoryForwardingPass(bool SupportsSVE256, bool SupportsAFP) {
  return fextl::make_unique<LocalMemoryForwardingPass>(SupportsSVE256, SupportsAFP);
}

} // namespace FEXCore::IR
