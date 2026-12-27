// SPDX-License-Identifier: MIT
#include "Interface/Core/Addressing.h"

#include "Interface/IR/IREmitter.h"
#include "FEXCore/Utils/LogManager.h"
#include "FEXCore/Utils/MathUtils.h"
#include "Interface/IR/IR.h"

#include <algorithm>
#include <limits>

namespace FEXCore::IR {

static bool FitsImmAddSub(int64_t Offset) {
  if (Offset == 0 || Offset == std::numeric_limits<int64_t>::min()) {
    return false;
  }
  const uint64_t Abs = Offset < 0 ? -static_cast<uint64_t>(Offset) : static_cast<uint64_t>(Offset);
  return Abs <= 0xFFFULL || ((Abs & 0xFFFULL) == 0 && (Abs >> 12) <= 0xFFFULL);
}

// Only called for cacheable, segment-free 64-bit addresses with a real base
// register and either a real index or no index.
static AddrBaseCache::AnchorKey MakeAddressAnchorKey(const AddressMode& A, const AddrBaseCache& Cache) {
  return {
    .BaseVer = Cache.GPRVersion[A.BaseGPR],
    .IndexVer = A.HasIndex() ? Cache.GPRVersion[A.IndexGPR] : 0U,
    .BaseGPR = A.BaseGPR,
    .IndexGPR = A.IndexGPR,
    .IndexScale = A.HasIndex() ? A.IndexScale : uint8_t {1},
    .GPRSize = OpSize::i64Bit,
    .AnchorOffset = A.Offset,
  };
}

template<typename FitsImm>
static Ref LookupDisplacedSIB(const AddressMode& A, const AddrCacheContext* Ctx, FitsImm Fits, int64_t& Residual) {
  if (!A.Cacheable || !A.HasIndex() || A.Segment || A.AddrSize != OpSize::i64Bit || !Ctx || !Ctx->Cache || !Ctx->Cache->AnchorCount ||
      A.BaseGPR >= Ctx->Cache->GPRVersion.size() || A.IndexGPR >= Ctx->Cache->GPRVersion.size()) {
    return nullptr;
  }
  return Ctx->Cache->LookupAnchorInRange(MakeAddressAnchorKey(A, *Ctx->Cache), A.Offset, Ctx->InstIndex, Fits, Residual);
}

Ref LoadEffectiveAddress(IREmitter* IREmit, const AddressMode& A, IR::OpSize GPRSize, bool AddSegmentBase, bool AllowUpperGarbage,
                         const AddrCacheContext* CacheCtx) {
  auto FitsAddSubOrZero = [](int64_t Offset) {
    return Offset == 0 || FitsImmAddSub(Offset);
  };

  if (!A.Base && A.BaseGPR == AddressMode::RIPAnchorGPR) {
    // RIP-relative anchor lookup for LEA / fallback address calculation.
    // On cache hit within ADD/SUB immediate range (including exact match), reuse the
    // cached anchor with 0 or 1 instruction instead of a 3-instruction EntrypointOffset;
    // on miss, emit the exact EntrypointOffset directly and cache it as a target anchor
    // so subsequent nearby LEAs and loads/stores reuse it with zero single-miss overhead.
    Ref Base = nullptr;
    int64_t Residual = A.Offset;
    const int64_t TargetOffset = A.RIPAnchorOffset + A.Offset;
    if (CacheCtx && CacheCtx->Cache && A.Cacheable && GPRSize == OpSize::i64Bit) {
      const AddrBaseCache::AnchorKey Key {
        .BaseVer = 0,
        .BaseGPR = AddressMode::RIPAnchorGPR,
        .GPRSize = GPRSize,
        .AnchorOffset = A.RIPAnchorOffset,
      };
      int64_t HitResidual = 0;
      if (Ref Anchor = CacheCtx->Cache->LookupRIPAnchorInRange(Key, TargetOffset, CacheCtx->InstIndex, FitsAddSubOrZero, HitResidual)) {
        Base = Anchor;
        Residual = HitResidual;
      } else {
        Base = IREmit->_EntrypointOffset(GPRSize, TargetOffset);
        AddrBaseCache::AnchorKey TargetKey = Key;
        TargetKey.AnchorOffset = TargetOffset;
        CacheCtx->Cache->InsertRIPAnchor(TargetKey, Base, CacheCtx->InstIndex);
        Residual = 0;
      }
    } else {
      Base = IREmit->_EntrypointOffset(GPRSize, TargetOffset);
      Residual = 0;
    }

    AddressMode Resolved = A;
    Resolved.Base = Base;
    Resolved.BaseGPR = AddressMode::InvalidGPR;
    Resolved.Offset = Residual;
    Resolved.Cacheable = false;
    return LoadEffectiveAddress(IREmit, Resolved, GPRSize, AddSegmentBase, AllowUpperGarbage, CacheCtx);
  }

  const bool HasSeg = AddSegmentBase && A.Segment != nullptr;
  const bool HasBase = A.HasBase();
  const bool HasIndex = A.HasIndex();
  const bool IsNonTrivial = (HasBase && HasIndex) || (HasIndex && A.IndexScale != 1) || ((HasBase || HasIndex) && HasSeg);

  AddrCacheKey Key {};
  const bool UseCache = CacheCtx && CacheCtx->Cache && A.Cacheable && IsNonTrivial;
  const bool NeedCacheLookup = UseCache && (CacheCtx->Cache->Count != 0) && (A.Offset == 0 || A.AddrSize == GPRSize);
  const bool NeedCacheInsert = UseCache && A.Offset == 0 && !(AllowUpperGarbage && A.AddrSize < GPRSize);
  if (NeedCacheLookup || NeedCacheInsert) {
    Key = AddrCacheKey {
      .BaseVer = A.BaseGPR < CacheCtx->Cache->GPRVersion.size() ? CacheCtx->Cache->GPRVersion[A.BaseGPR] : 0U,
      .IndexVer = A.IndexGPR < CacheCtx->Cache->GPRVersion.size() ? CacheCtx->Cache->GPRVersion[A.IndexGPR] : 0U,
      .SegVer = HasSeg ? CacheCtx->Cache->SegVersion : 0U,
      .BaseGPR = A.BaseGPR,
      .IndexGPR = A.IndexGPR,
      .IndexScale = HasIndex ? A.IndexScale : uint8_t {1},
      .SegmentPrefix = HasSeg ? A.SegmentPrefix : uint8_t {0},
      .AddrSize = A.AddrSize,
      .GPRSize = GPRSize,
    };

    if (NeedCacheLookup) {
      if (Ref Hit = CacheCtx->Cache->Lookup(Key, CacheCtx->InstIndex)) {
        return A.Offset == 0 ? Hit : IREmit->Add(GPRSize, Hit, A.Offset);
      }
    }
  }

  // A displaced LEA already computes a useful anchor. Keep the first address
  // unchanged and reuse it for nearby displacements that need only ADD/SUB.
  // Do not reuse across address-size wrapping or segment addition.
  // A single-base displacement is worth caching only when it takes more than
  // an immediate ADD/SUB. Keep the normal stack and field access path cheap.
  const bool CacheDisplacement = A.Offset != 0 && A.Cacheable && !HasSeg && A.AddrSize == OpSize::i64Bit && GPRSize == OpSize::i64Bit &&
                                 CacheCtx && CacheCtx->Cache && A.BaseGPR < CacheCtx->Cache->GPRVersion.size() &&
                                 (HasIndex ? A.IndexGPR < CacheCtx->Cache->GPRVersion.size() : !FitsImmAddSub(A.Offset));
  AddrBaseCache::AnchorKey AnchorKey {};
  if (CacheDisplacement) {
    AnchorKey = MakeAddressAnchorKey(A, *CacheCtx->Cache);
    int64_t Residual {};
    if (Ref Hit = CacheCtx->Cache->LookupAnchorInRange(AnchorKey, A.Offset, CacheCtx->InstIndex, FitsAddSubOrZero, Residual)) {
      return Residual == 0 ? Hit : IREmit->Add(GPRSize, Hit, Residual);
    }
  }

  Ref Base = A.Base;
  if (!Base && A.BaseGPR != AddressMode::InvalidGPR) {
    LOGMAN_THROW_A_FMT(CacheCtx && CacheCtx->LoadGPR, "Deferred BaseGPR requires CacheCtx");
    Base = CacheCtx->LoadGPR(CacheCtx->Ctx, A.BaseGPR, GPRSize);
  }

  Ref Index = A.Index;
  if (!Index && A.IndexGPR != AddressMode::InvalidGPR) {
    LOGMAN_THROW_A_FMT(CacheCtx && CacheCtx->LoadGPR, "Deferred IndexGPR requires CacheCtx");
    Index = CacheCtx->LoadGPR(CacheCtx->Ctx, A.IndexGPR, GPRSize);
  }

  // When a 64-bit guest uses a 32-bit address-size override (0x67), ARM64 32-bit ALU ops
  // architecturally zero-extend bits [63:32], eliminating a trailing 32-bit BFE whenever
  // at least one ALU op produces the effective address.
  const bool Narrow32In64 = (A.AddrSize == OpSize::i32Bit && GPRSize == OpSize::i64Bit);
  const OpSize CalcSize = Narrow32In64 ? OpSize::i32Bit : GPRSize;
  bool Emitted32BitALU = false;
  Ref Tmp = Base;

  if (!Base && !Index) {
    if (A.Offset) {
      uint64_t Off = static_cast<uint64_t>(A.Offset);
      if ((A.AddrSize < GPRSize) && !AllowUpperGarbage) {
        const uint32_t Bits = IR::OpSizeAsBits(A.AddrSize);
        Off &= (1ULL << Bits) - 1ULL;
      }
      if (HasSeg) {
        // Put the segment base in Src1 so IREmit->Add folds small/negative immediates into ADD/SUB #imm.
        Ref Result = Off ? IREmit->Add(GPRSize, A.Segment, Off) : A.Segment;
        if (NeedCacheInsert) {
          CacheCtx->Cache->Insert(Key, Result, CacheCtx->InstIndex);
        }
        return Result;
      }
      Tmp = IREmit->Constant(Off);
    }
  } else {
    if (!Tmp && Index && A.IndexScale == 1) {
      // Put Index in Src1 before adding Offset so IREmit->Add folds immediates instead of Constant + Add.
      Tmp = Index;
      if (A.Offset) {
        Tmp = IREmit->Add(CalcSize, Tmp, static_cast<uint64_t>(A.Offset));
        Emitted32BitALU = Narrow32In64;
      }
    } else {
      if (A.Offset) {
        if (Tmp) {
          Tmp = IREmit->Add(CalcSize, Tmp, static_cast<uint64_t>(A.Offset));
          Emitted32BitALU = Narrow32In64;
        } else {
          const uint64_t Off = Narrow32In64 ? static_cast<uint32_t>(A.Offset) : static_cast<uint64_t>(A.Offset);
          Tmp = IREmit->Constant(Off);
        }
      }

      if (Index) {
        if (A.IndexScale != 1) {
          const uint32_t Log2 = FEXCore::ilog2(A.IndexScale);

          if (Tmp) {
            Tmp = IREmit->_AddShift(CalcSize, Tmp, Index, ShiftType::LSL, Log2);
          } else {
            Tmp = IREmit->_Lshl(CalcSize, Index, IREmit->_InlineConstant(Log2));
          }
          Emitted32BitALU = Narrow32In64;
        } else {
          if (Tmp) {
            Tmp = IREmit->Add(CalcSize, Tmp, Index);
            Emitted32BitALU = Narrow32In64;
          } else {
            Tmp = Index;
          }
        }
      }
    }

    // For 64-bit AddrSize can be 32-bit or 64-bit
    // For 32-bit AddrSize can be 32-bit or 16-bit
    //
    // If the AddrSize is not the GPRSize then we need to clear the upper bits
    // unless a 32-bit ALU op already zero-extended bits [63:32].
    if ((A.AddrSize < GPRSize) && !AllowUpperGarbage && Tmp && !Emitted32BitALU) {
      const uint32_t Bits = IR::OpSizeAsBits(A.AddrSize);
      Tmp = IREmit->_Bfe(GPRSize, Bits, 0, Tmp);
    }
  }

  if (HasSeg) {
    Tmp = Tmp ? IREmit->Add(GPRSize, Tmp, A.Segment) : A.Segment;
  }

  Ref Result = Tmp ?: IREmit->Constant(0);
  if (NeedCacheInsert) {
    CacheCtx->Cache->Insert(Key, Result, CacheCtx->InstIndex);
  } else if (CacheDisplacement) {
    CacheCtx->Cache->InsertAnchor(AnchorKey, Result, CacheCtx->InstIndex);
  }

  return Result;
}

AddressMode SelectAddressMode(IREmitter* IREmit, const AddressMode& A, IR::OpSize GPRSize, bool HostSupportsTSOImm9, bool AtomicTSO,
                              bool Vector, IR::OpSize AccessSize, const AddrCacheContext* CacheCtx, bool AllowInlineOffset) {
  const auto Is32Bit = GPRSize == OpSize::i32Bit;
  const auto GPRSizeMatchesAddrSize = A.AddrSize == GPRSize;
  if (!GPRSizeMatchesAddrSize) [[unlikely]] {
    // If address size doesn't match GPR size then no optimizations can occur.
    return {
      .Base = LoadEffectiveAddress(IREmit, A, GPRSize, true, false, CacheCtx),
      .Index = IREmit->Invalid(),
    };
  }

  const auto AccessSizeAsImm = OpSizeToSize(AccessSize);
  const uint64_t MaxUnsignedScaledOffset = static_cast<uint64_t>(AccessSizeAsImm) * 4095ULL;
  const bool OffsetIn32BitGuardZone = !Is32Bit || (A.Offset > -16384 && A.Offset < 16384);
  const bool OffsetIsSIMM9 = A.Offset && A.Offset >= -256 && A.Offset <= 255;
  const bool OffsetIsUnsignedScaled = A.Offset > 0 && OffsetIn32BitGuardZone && (A.Offset & (AccessSizeAsImm - 1)) == 0 &&
                                      static_cast<uint64_t>(A.Offset) <= MaxUnsignedScaledOffset;
  const bool GPRAtomicTSO = AtomicTSO && !Vector;
  const bool OffsetFolds = (GPRAtomicTSO && HostSupportsTSOImm9 && OffsetIsSIMM9) || (!GPRAtomicTSO && (OffsetIsSIMM9 || OffsetIsUnsignedScaled));

  auto MakeFoldedOffset = [&](int64_t Off) -> Ref {
    return AllowInlineOffset ? Ref(IREmit->_InlineConstant(Off)) : IREmit->Constant(Off);
  };

  // Fast path for the most common addressing forms: [base] and [base + imm] with no index or segment.
  // Avoids copying AddressMode and dispatching through LoadEffectiveAddress.
  if (!A.HasIndex() && !A.Segment && (A.Base || A.BaseGPR < AddressMode::RIPAnchorGPR)) [[likely]] {
    if (A.Offset == 0) {
      Ref Base = A.Base ? A.Base : CacheCtx->LoadGPR(CacheCtx->Ctx, A.BaseGPR, GPRSize);
      return {
        .Base = Base,
        .Index = IREmit->Invalid(),
      };
    }
    if (OffsetFolds) {
      Ref Base = A.Base ? A.Base : CacheCtx->LoadGPR(CacheCtx->Ctx, A.BaseGPR, GPRSize);
      return {
        .Base = Base,
        .Index = MakeFoldedOffset(A.Offset),
        .IndexType = MemOffsetType::SXTX,
        .IndexScale = 1,
      };
    }
  }

  // Loadstore rules:
  // Non-TSO GPR:
  // * LDR/STR:   [Reg]
  // * LDR/STR:   [Reg + Reg, {Shift <AccessSize>}]
  //   * Can't use with 32-bit
  // * LDR/STR:   [Reg + [0,4095] * <AccessSize>]
  //   * Imm must be smaller than 16k with 32-bit
  // * LDUR/STUR: [Reg + [-256, 255]]
  //
  // TSO GPR:
  // * ARMv8.0:
  //  LDAR/STLR: [Reg]
  // * FEAT_LRCPC:
  //  LDAPR: [Reg]
  // * FEAT_LRCPC2:
  //  LDAPUR/STLUR: [Reg + [-256, 255]]
  //
  // Non-TSO Vector:
  // * LDR/STR: [Reg + [0,4095] * <AccessSize>]
  // * LDUR/STUR: [Reg + [-256,255]]
  //
  // TSO Vector:
  // * ARMv8.0:
  //   Just DMB + previous
  // * FEAT_LRCPC3 (Unsupported by FEXCore currently):
  //   LDAPUR/STLUR: [Reg + [-256,255]]

  auto FitsRawMemImm = [&](int64_t Offset) -> bool {
    if (Offset == 0) {
      return true;
    }
    const bool IsSIMM9 = Offset >= -256 && Offset <= 255;
    if (GPRAtomicTSO) {
      return HostSupportsTSOImm9 && IsSIMM9;
    }
    const bool IsUnsignedScaled =
      Offset > 0 && (Offset & (AccessSizeAsImm - 1)) == 0 && static_cast<uint64_t>(Offset) <= MaxUnsignedScaledOffset;
    return IsSIMM9 || IsUnsignedScaled;
  };
  auto FitsMemImm = [&](int64_t Offset) -> bool {
    if (Is32Bit && (Offset <= -16384 || Offset >= 16384)) {
      return false;
    }
    return FitsRawMemImm(Offset);
  };
  const bool CanUseAnchor = !GPRAtomicTSO || (HostSupportsTSOImm9 && AccessSize <= OpSize::i64Bit);

  // 32-bit constant absolute addressing (e.g. mov eax, [0x00481010]) anchor folding & caching.
  // Reuses the 2-entry static-anchor cache (unused for RIP-relative in 32-bit mode) so globals
  // never evict base+offset stack/struct anchors. Because both Anchor and Target are unsigned
  // 32-bit constants >= 0x10000 with Anchor + Residual == Target <= 0xFFFF'FFFF, the 64-bit
  // address computation [Anchor, #Residual] cannot wrap around 32-bit bounds.
  if (Is32Bit && !A.HasBase() && !A.HasIndex() && !A.Segment && A.Offset != 0 && AccessSize <= OpSize::i128Bit) {
    const uint32_t Addr = static_cast<uint32_t>(A.Offset);
    if (Addr >= 0x10000U) {
      const AddrBaseCache::AnchorKey BaseKey {
        .BaseVer = 0,
        .BaseGPR = AddressMode::Abs32AnchorGPR,
        .GPRSize = GPRSize,
        .AnchorOffset = 0,
      };
      const int64_t Target = static_cast<int64_t>(Addr);
      if (CacheCtx && CacheCtx->Cache && A.Cacheable) {
        int64_t HitResidual = 0;
        if (Ref Anchor = CacheCtx->Cache->LookupRIPAnchorInRange(BaseKey, Target, CacheCtx->InstIndex, FitsRawMemImm, HitResidual)) {
          return {
            .Base = Anchor,
            .Index = HitResidual != 0 ? MakeFoldedOffset(HitResidual) : IREmit->Invalid(),
            .IndexType = MemOffsetType::SXTX,
            .IndexScale = 1,
          };
        }
      }

      // Fast 1-instruction 64 KiB aligned anchor (`movz w, #hi, lsl #16`) when the low 16 bits
      // fold directly into the ARM64 load/store immediate: cuts single global accesses 3 -> 2 insns.
      const uint32_t HiAnchor = Addr & ~0xFFFFU;
      const int64_t LoResidual = static_cast<int64_t>(Addr & 0xFFFFU);
      if (FitsRawMemImm(LoResidual)) {
        Ref Anchor = IREmit->Constant(HiAnchor);
        if (CacheCtx && CacheCtx->Cache && A.Cacheable) {
          AddrBaseCache::AnchorKey Key = BaseKey;
          Key.AnchorOffset = static_cast<int64_t>(HiAnchor);
          CacheCtx->Cache->InsertRIPAnchor(Key, Anchor, CacheCtx->InstIndex);
        }
        return {
          .Base = Anchor,
          .Index = LoResidual != 0 ? MakeFoldedOffset(LoResidual) : IREmit->Invalid(),
          .IndexType = MemOffsetType::SXTX,
          .IndexScale = 1,
        };
      }

      // Fallback aligned window anchor (2 insns mov+movk on miss = 0 regression vs baseline,
      // 1-insn hit for all subsequent accesses within the window).
      if (CanUseAnchor && CacheCtx && CacheCtx->Cache && A.Cacheable) {
        uint32_t WindowAnchor = 0;
        if (!GPRAtomicTSO && (Addr & (AccessSizeAsImm - 1)) == 0) {
          const uint32_t WindowSize = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(AccessSizeAsImm) * 4096ULL, 0x10000ULL));
          WindowAnchor = Addr & ~(WindowSize - 1U);
        } else {
          WindowAnchor = Addr & ~0xFFU;
        }
        const int64_t Residual = static_cast<int64_t>(Addr - WindowAnchor);
        if (WindowAnchor >= 0x10000U && FitsRawMemImm(Residual)) {
          Ref Anchor = IREmit->Constant(WindowAnchor);
          AddrBaseCache::AnchorKey Key = BaseKey;
          Key.AnchorOffset = static_cast<int64_t>(WindowAnchor);
          CacheCtx->Cache->InsertRIPAnchor(Key, Anchor, CacheCtx->InstIndex);
          return {
            .Base = Anchor,
            .Index = Residual != 0 ? MakeFoldedOffset(Residual) : IREmit->Invalid(),
            .IndexType = MemOffsetType::SXTX,
            .IndexScale = 1,
          };
        }
      }
    }
  }

  // 4 KB page-aligned RIP-relative anchor caching for 64-bit IAT/global loads & stores.
  // Because page-aligned relocation shifts Entry by multiples of 4096, PageResidual = (TargetAddr & 0xFFF)
  // is relocation-invariant. On a miss, only split when PageResidual folds directly into [anchor, #imm]
  // (0 extra instructions vs exact EntrypointOffset); on a hit, every subsequent access within immediate
  // range of a live RIP anchor drops from 3-insn mov/movk/movk + ldr (4 insns) to 1-insn ldr [anchor, #imm]
  // (or add + ldr = 2 insns for same-page unaligned/TSO residuals).
  if (!A.Base && A.BaseGPR == AddressMode::RIPAnchorGPR && !Is32Bit && GPRSizeMatchesAddrSize && !A.HasIndex() && !A.Segment &&
      CacheCtx && CacheCtx->Cache && A.Cacheable) {
    const AddrBaseCache::AnchorKey Key {
      .BaseVer = 0,
      .BaseGPR = AddressMode::RIPAnchorGPR,
      .GPRSize = GPRSize,
      .AnchorOffset = A.RIPAnchorOffset,
    };
    const int64_t TargetOffset = A.RIPAnchorOffset + A.Offset;
    int64_t HitResidual = 0;
    if (Ref Anchor = CacheCtx->Cache->LookupRIPAnchorInRange(Key, TargetOffset, CacheCtx->InstIndex, FitsMemImm, HitResidual)) {
      return {
        .Base = Anchor,
        .Index = HitResidual != 0 ? MakeFoldedOffset(HitResidual) : IREmit->Invalid(),
        .IndexType = MemOffsetType::SXTX,
        .IndexScale = 1,
      };
    }
    if (Ref Anchor = CacheCtx->Cache->LookupRIPAnchor(Key, CacheCtx->InstIndex)) {
      Ref Addr = IREmit->Add(GPRSize, Anchor, static_cast<uint64_t>(A.Offset));
      AddrBaseCache::AnchorKey TargetKey = Key;
      TargetKey.AnchorOffset = TargetOffset;
      CacheCtx->Cache->InsertRIPAnchor(TargetKey, Addr, CacheCtx->InstIndex);
      return {
        .Base = Addr,
        .Index = IREmit->Invalid(),
      };
    }
    if (FitsMemImm(A.Offset)) {
      Ref Anchor = IREmit->_EntrypointOffset(GPRSize, A.RIPAnchorOffset);
      CacheCtx->Cache->InsertRIPAnchor(Key, Anchor, CacheCtx->InstIndex);
      return {
        .Base = Anchor,
        .Index = A.Offset != 0 ? MakeFoldedOffset(A.Offset) : IREmit->Invalid(),
        .IndexType = MemOffsetType::SXTX,
        .IndexScale = 1,
      };
    }
    Ref Addr = IREmit->_EntrypointOffset(GPRSize, TargetOffset);
    AddrBaseCache::AnchorKey TargetKey = Key;
    TargetKey.AnchorOffset = TargetOffset;
    CacheCtx->Cache->InsertRIPAnchor(TargetKey, Addr, CacheCtx->InstIndex);
    return {
      .Base = Addr,
      .Index = IREmit->Invalid(),
    };
  }

  if (OffsetFolds) {
    // An earlier displaced LEA may already include the scaled index. Check
    // the residual against this instruction's encoding before peeling it off.
    int64_t Residual {};
    if (Ref Base = LookupDisplacedSIB(A, CacheCtx, FitsMemImm, Residual)) {
      return {
        .Base = Base,
        .Index = Residual ? MakeFoldedOffset(Residual) : IREmit->Invalid(),
        .IndexType = MemOffsetType::SXTX,
        .IndexScale = 1,
      };
    }
    // Peel off the offset
    AddressMode B = A;
    B.Offset = 0;

    return {
      .Base = LoadEffectiveAddress(IREmit, B, GPRSize, true /* AddSegmentBase */, false, CacheCtx),
      .Index = MakeFoldedOffset(A.Offset),
      .IndexType = MemOffsetType::SXTX,
      .IndexScale = 1,
    };
  }

  // Anchor caching for large/negative offsets on single-base, SIB (base + index*scale),
  // and segment-prefixed addresses (both 64-bit and 32-bit; 32-bit strictly enforces the
  // (-16384, +16384) guard-zone bound on every residual while wrapping the anchor modulo 2^32):
  // 0. Range-based hit: reuse any live cached anchor for the same base/index/segment whose
  //    residual directly folds into the ARM64 load/store immediate.
  // 1. 256-byte aligned anchor + SIMM9 residual [0, 255] when the anchor fits a 1-instruction
  //    ADD/SUB immediate (non-TSO <= 16B and LRCPC2 TSO GPR <= 8B).
  // 2. Access-size scaled-window anchor (4 KiB..64 KiB, clamped to 16 KiB on 32-bit, aligned to
  //    a 4 KiB multiple so ADD/SUB imm12<<12 stays 1 instruction, falling back to 4 KiB at the
  //    +-16 MiB boundary) + aligned unsigned-scaled residual for aligned non-TSO offsets.
  // 3. 4 KiB page-boundary anchor + negative SIMM9 residual [-256, -1] for offsets just below
  //    a 4 KiB multiple (e.g. [rbp - 0x1008] or unaligned [rbx + 0x1FF4]) on both non-TSO and
  //    LRCPC2 TSO, reusing the same 4 KiB anchor across the page boundary.
  const bool OffsetAlreadyFolds = GPRAtomicTSO ? (HostSupportsTSOImm9 && OffsetIsSIMM9) : (OffsetIsSIMM9 || OffsetIsUnsignedScaled);
  const bool HasAnyComponent = A.HasBase() || A.HasIndex() || A.Segment != nullptr;
  if (CanUseAnchor && GPRSizeMatchesAddrSize && !OffsetAlreadyFolds && A.Offset != 0 && HasAnyComponent && AccessSize <= OpSize::i128Bit &&
      CacheCtx && CacheCtx->Cache && A.Cacheable) {
    const bool HasValidBase = !A.HasBase() || A.BaseGPR < CacheCtx->Cache->GPRVersion.size();
    const bool HasValidIndex = !A.HasIndex() || A.IndexGPR < CacheCtx->Cache->GPRVersion.size();
    const bool HasValidSeg = !A.Segment || A.SegmentPrefix != 0;
    if (HasValidBase && HasValidIndex && HasValidSeg) {
      const AddrBaseCache::AnchorKey BaseKey {
        .BaseVer = A.HasBase() ? CacheCtx->Cache->GPRVersion[A.BaseGPR] : 0U,
        .IndexVer = A.HasIndex() ? CacheCtx->Cache->GPRVersion[A.IndexGPR] : 0U,
        .SegVer = A.Segment ? CacheCtx->Cache->SegVersion : 0U,
        .BaseGPR = A.HasBase() ? A.BaseGPR : AddressMode::InvalidGPR,
        .IndexGPR = A.HasIndex() ? A.IndexGPR : AddressMode::InvalidGPR,
        .IndexScale = A.HasIndex() ? A.IndexScale : uint8_t {1},
        .SegmentPrefix = A.Segment ? A.SegmentPrefix : uint8_t {0},
        .GPRSize = GPRSize,
        .AnchorOffset = 0,
      };

      int64_t HitResidual = 0;
      if (Ref HitAnchor = CacheCtx->Cache->LookupAnchorInRange(BaseKey, A.Offset, CacheCtx->InstIndex, FitsMemImm, HitResidual)) {
        return {
          .Base = HitAnchor,
          .Index = HitResidual != 0 ? MakeFoldedOffset(HitResidual) : IREmit->Invalid(),
          .IndexType = MemOffsetType::SXTX,
          .IndexScale = 1,
        };
      }

      constexpr int64_t MaxPageAnchorOffset = 0xFFF000LL;

      int64_t AnchorOffset = 0;
      int64_t Residual = 0;

      // Tier 1: 256-byte aligned anchor with SIMM9 residual in [0, 255].
      const int64_t Anchor256 = A.Offset & ~0xFFLL;
      const int64_t MaxTier2Residual =
        Is32Bit ? std::min<int64_t>(static_cast<int64_t>(AccessSizeAsImm) * 4095LL, 16384LL - static_cast<int64_t>(AccessSizeAsImm)) :
                  static_cast<int64_t>(AccessSizeAsImm) * 4095LL;
      if (FitsImmAddSub(Anchor256)) {
        AnchorOffset = Anchor256;
        Residual = A.Offset - AnchorOffset;
      } else if (!GPRAtomicTSO && (A.Offset & (AccessSizeAsImm - 1)) == 0 && A.Offset >= -MaxPageAnchorOffset &&
                 A.Offset <= (MaxPageAnchorOffset + MaxTier2Residual)) {
        // Tier 2: Access-size scaled-window anchor (4 KiB..64 KiB, clamped to 16 KiB on 32-bit)
        // with aligned unsigned-scaled residual, falling back to 4 KiB page alignment near +-16 MiB.
        const int64_t WindowSize = Is32Bit ? std::min<int64_t>(static_cast<int64_t>(AccessSizeAsImm) * 4096LL, 16384LL) :
                                             static_cast<int64_t>(AccessSizeAsImm) * 4096LL;
        const int64_t WindowMask = WindowSize - 1;
        const int64_t WindowAnchor = A.Offset & ~WindowMask;
        if (FitsImmAddSub(WindowAnchor) && FitsMemImm(A.Offset - WindowAnchor)) {
          AnchorOffset = WindowAnchor;
          Residual = A.Offset - AnchorOffset;
        } else {
          const int64_t PageAnchor = A.Offset & ~0xFFFLL;
          if (FitsImmAddSub(PageAnchor) && FitsMemImm(A.Offset - PageAnchor)) {
            AnchorOffset = PageAnchor;
            Residual = A.Offset - AnchorOffset;
          }
        }
      } else if (A.Offset >= -(MaxPageAnchorOffset + 256) && A.Offset <= (MaxPageAnchorOffset - 1) && (A.Offset & 0xFFFLL) >= 0xF00LL) {
        // Tier 3: 4 KiB page-boundary anchor with negative SIMM9 residual in [-256, -1].
        const int64_t BoundaryAnchor = (A.Offset & ~0xFFFLL) + 0x1000LL;
        if (FitsImmAddSub(BoundaryAnchor)) {
          AnchorOffset = BoundaryAnchor;
          Residual = A.Offset - AnchorOffset;
        }
      } else if (GPRAtomicTSO && HostSupportsTSOImm9 && !A.HasIndex()) {
        // Tier 4 (LRCPC2 GPR TSO fallback): for mid-page/large/negative offsets (e.g.
        // struct fields at +0x1100 or Windows TEB TLS gs:[0x1480]), anchor at the exact
        // offset (identical IR to LoadEffectiveAddress on a single miss) so subsequent
        // TSO accesses within [-256, +255] fold into 1-instruction ldapur/stlur [anc, #imm].
        AnchorOffset = A.Offset;
        Residual = 0;
      }

      if (AnchorOffset != 0) {
        AddrBaseCache::AnchorKey Key = BaseKey;
        Key.AnchorOffset = AnchorOffset;

        Ref BaseAddr = nullptr;
        if (!A.HasIndex() && !A.Segment) {
          BaseAddr = A.Base;
          if (!BaseAddr) {
            LOGMAN_THROW_A_FMT(CacheCtx->LoadGPR, "Deferred BaseGPR requires CacheCtx->LoadGPR");
            BaseAddr = CacheCtx->LoadGPR(CacheCtx->Ctx, A.BaseGPR, GPRSize);
          }
        } else {
          AddressMode B = A;
          B.Offset = 0;
          BaseAddr = LoadEffectiveAddress(IREmit, B, GPRSize, true /* AddSegmentBase */, false, CacheCtx);
        }
        Ref Anchor = IREmit->Add(GPRSize, BaseAddr, static_cast<uint64_t>(AnchorOffset));
        CacheCtx->Cache->InsertAnchor(Key, Anchor, CacheCtx->InstIndex);

        return {
          .Base = Anchor,
          .Index = Residual != 0 ? MakeFoldedOffset(Residual) : IREmit->Invalid(),
          .IndexType = MemOffsetType::SXTX,
          .IndexScale = 1,
        };
      }
    }
  }

  if (GPRAtomicTSO) {
    // GPR atomic TSO only supports base-only or SIMM9 offsets.
  } else if (!Is32Bit && A.HasBase() && (A.HasIndex() || A.Segment) && !A.Offset && (A.IndexScale == 1 || A.IndexScale == AccessSizeAsImm)) {
    AddressMode B = A;
    if (!B.Base && B.BaseGPR != AddressMode::InvalidGPR) {
      LOGMAN_THROW_A_FMT(CacheCtx && CacheCtx->LoadGPR, "Deferred BaseGPR requires CacheCtx");
      B.Base = CacheCtx->LoadGPR(CacheCtx->Ctx, B.BaseGPR, GPRSize);
    }
    if (!B.Index && B.IndexGPR != AddressMode::InvalidGPR) {
      LOGMAN_THROW_A_FMT(CacheCtx && CacheCtx->LoadGPR, "Deferred IndexGPR requires CacheCtx");
      B.Index = CacheCtx->LoadGPR(CacheCtx->Ctx, B.IndexGPR, GPRSize);
    }

    // ScaledRegisterLoadstore
    if (B.Index && B.Segment) {
      B.Base = IREmit->Add(GPRSize, B.Base, B.Segment);
    } else if (B.Segment) {
      B.Index = B.Segment;
      B.IndexScale = 1;
    }

    return B;
  } else if (!Is32Bit && !A.HasBase() && A.HasIndex() && (A.IndexScale == 1 || A.IndexScale == AccessSizeAsImm)) {
    if (A.Segment && !A.Offset) {
      // Fold [seg + index*scale] directly into ARM64 [xSeg, xIdx, lsl #s].
      Ref Index = A.Index;
      if (!Index && A.IndexGPR != AddressMode::InvalidGPR) {
        LOGMAN_THROW_A_FMT(CacheCtx && CacheCtx->LoadGPR, "Deferred IndexGPR requires CacheCtx");
        Index = CacheCtx->LoadGPR(CacheCtx->Ctx, A.IndexGPR, GPRSize);
      }
      return {
        .Base = A.Segment,
        .Index = Index,
        .IndexType = MemOffsetType::SXTX,
        .IndexScale = A.IndexScale,
      };
    }
    if (!A.Segment && A.Offset != 0) {
      // Fold [index*scale + disp] directly into ARM64 [xConst, xIdx, lsl #s], eliminating
      // AddShift and keeping Constant(Offset) LICM-hoistable in hot loops.
      Ref Index = A.Index;
      if (!Index && A.IndexGPR != AddressMode::InvalidGPR) {
        LOGMAN_THROW_A_FMT(CacheCtx && CacheCtx->LoadGPR, "Deferred IndexGPR requires CacheCtx");
        Index = CacheCtx->LoadGPR(CacheCtx->Ctx, A.IndexGPR, GPRSize);
      }
      return {
        .Base = IREmit->Constant(static_cast<uint64_t>(A.Offset)),
        .Index = Index,
        .IndexType = MemOffsetType::SXTX,
        .IndexScale = A.IndexScale,
      };
    }
  }

  if (Vector || !AtomicTSO) {
    if ((A.HasBase() || A.Segment) && A.Offset) {
      const bool Const_16K = A.Offset > -16384 && A.Offset < 16384 && GPRSizeMatchesAddrSize && Is32Bit;

      if (!Is32Bit || Const_16K) {
        // Peel off the offset
        AddressMode B = A;
        B.Offset = 0;

        return {
          .Base = LoadEffectiveAddress(IREmit, B, GPRSize, true /* AddSegmentBase */, false, CacheCtx),
          .Index = IREmit->Constant(A.Offset),
          .IndexType = MemOffsetType::SXTX,
          .IndexScale = 1,
        };
      }
    }
  }

  // Fallback on software address calculation
  return {
    .Base = LoadEffectiveAddress(IREmit, A, GPRSize, true, false, CacheCtx),
    .Index = IREmit->Invalid(),
  };
}

AddressMode SelectPairAddressMode(IREmitter* IREmit, const AddressMode& A, IR::OpSize GPRSize, IR::OpSize AccessSize,
                                  const AddrCacheContext* CacheCtx) {
  LOGMAN_THROW_A_FMT(AccessSize != IR::OpSize::iUnsized, "Invalid size!");
  const int64_t SizeInt = static_cast<int64_t>(IR::OpSizeToSize(AccessSize));
  auto FitsPairImm = [&](int64_t Offset) -> bool {
    if ((Offset % SizeInt) != 0) {
      return false;
    }
    const int64_t OffsetEl = Offset / SizeInt;
    return OffsetEl >= -64 && OffsetEl < 64;
  };

  const bool Is32Bit = GPRSize == OpSize::i32Bit;

  // 64-bit RIP-relative pair anchor caching: reuse live 4 KiB page anchors or prior
  // RIP-relative pair targets within [-64*SizeInt, +63*SizeInt] so contiguous 256-bit
  // constant/table loads share a single EntrypointOffset.
  if (!A.Base && A.BaseGPR == AddressMode::RIPAnchorGPR && !Is32Bit && A.AddrSize == GPRSize && !A.HasIndex() && !A.Segment && CacheCtx &&
      CacheCtx->Cache && A.Cacheable) {
    const AddrBaseCache::AnchorKey PageKey {
      .BaseVer = 0,
      .BaseGPR = AddressMode::RIPAnchorGPR,
      .GPRSize = GPRSize,
      .AnchorOffset = A.RIPAnchorOffset,
    };
    const int64_t TargetOffset = A.RIPAnchorOffset + A.Offset;
    int64_t HitResidual = 0;
    if (Ref Anchor = CacheCtx->Cache->LookupRIPAnchorInRange(PageKey, TargetOffset, CacheCtx->InstIndex, FitsPairImm, HitResidual)) {
      return {
        .Base = Anchor,
        .Offset = HitResidual,
      };
    }
    if (FitsPairImm(A.Offset)) {
      Ref Anchor = CacheCtx->Cache->LookupRIPAnchor(PageKey, CacheCtx->InstIndex);
      if (!Anchor) {
        Anchor = IREmit->_EntrypointOffset(GPRSize, A.RIPAnchorOffset);
        CacheCtx->Cache->InsertRIPAnchor(PageKey, Anchor, CacheCtx->InstIndex);
      }
      return {
        .Base = Anchor,
        .Offset = A.Offset,
      };
    }
    AddrBaseCache::AnchorKey TargetKey = PageKey;
    TargetKey.AnchorOffset = TargetOffset;
    Ref Anchor = CacheCtx->Cache->LookupRIPAnchor(PageKey, CacheCtx->InstIndex);
    if (Anchor) {
      Anchor = IREmit->Add(GPRSize, Anchor, static_cast<uint64_t>(A.Offset));
    } else {
      Anchor = IREmit->_EntrypointOffset(GPRSize, TargetOffset);
    }
    CacheCtx->Cache->InsertRIPAnchor(TargetKey, Anchor, CacheCtx->InstIndex);
    return {
      .Base = Anchor,
      .Offset = 0,
    };
  }

  if ((A.Offset == 0 || A.AddrSize == GPRSize) && FitsPairImm(A.Offset)) {
    int64_t Residual {};
    if (Ref Base = LookupDisplacedSIB(A, CacheCtx, FitsPairImm, Residual)) {
      return {.Base = Base, .Offset = Residual};
    }
    AddressMode B = A;
    B.Offset = 0;
    return {
      .Base = LoadEffectiveAddress(IREmit, B, GPRSize, true, false, CacheCtx),
      .Offset = A.Offset,
    };
  }

  if (!Is32Bit && A.AddrSize == GPRSize && A.Offset != 0 && (A.HasBase() || A.HasIndex() || A.Segment != nullptr) && CacheCtx &&
      CacheCtx->Cache && A.Cacheable) {
    const bool HasValidBase = !A.HasBase() || A.BaseGPR < CacheCtx->Cache->GPRVersion.size();
    const bool HasValidIndex = !A.HasIndex() || A.IndexGPR < CacheCtx->Cache->GPRVersion.size();
    const bool HasValidSeg = !A.Segment || A.SegmentPrefix != 0;
    if (HasValidBase && HasValidIndex && HasValidSeg) {
      const AddrBaseCache::AnchorKey BaseKey {
        .BaseVer = A.HasBase() ? CacheCtx->Cache->GPRVersion[A.BaseGPR] : 0U,
        .IndexVer = A.HasIndex() ? CacheCtx->Cache->GPRVersion[A.IndexGPR] : 0U,
        .SegVer = A.Segment ? CacheCtx->Cache->SegVersion : 0U,
        .BaseGPR = A.HasBase() ? A.BaseGPR : AddressMode::InvalidGPR,
        .IndexGPR = A.HasIndex() ? A.IndexGPR : AddressMode::InvalidGPR,
        .IndexScale = A.HasIndex() ? A.IndexScale : uint8_t {1},
        .SegmentPrefix = A.Segment ? A.SegmentPrefix : uint8_t {0},
        .GPRSize = GPRSize,
        .AnchorOffset = 0,
      };

      int64_t HitResidual = 0;
      if (Ref HitAnchor = CacheCtx->Cache->LookupAnchorInRange(BaseKey, A.Offset, CacheCtx->InstIndex, FitsPairImm, HitResidual)) {
        return {
          .Base = HitAnchor,
          .Offset = HitResidual,
        };
      }

      int64_t AnchorOffset = 0;
      int64_t Residual = 0;
      if ((A.Offset % SizeInt) == 0) {
        const int64_t WindowAnchor = A.Offset & ~(64LL * SizeInt - 1);
        if (FitsImmAddSub(WindowAnchor) && FitsPairImm(A.Offset - WindowAnchor)) {
          AnchorOffset = WindowAnchor;
          Residual = A.Offset - AnchorOffset;
        } else if (FitsImmAddSub(A.Offset)) {
          AnchorOffset = A.Offset;
          Residual = 0;
        } else {
          const int64_t PageAnchor = A.Offset & ~0xFFFLL;
          const int64_t NextPageAnchor = PageAnchor + 0x1000LL;
          if (FitsImmAddSub(PageAnchor) && FitsPairImm(A.Offset - PageAnchor)) {
            AnchorOffset = PageAnchor;
            Residual = A.Offset - AnchorOffset;
          } else if (FitsImmAddSub(NextPageAnchor) && FitsPairImm(A.Offset - NextPageAnchor)) {
            // Next 4 KiB page boundary with negative pair residual in [-64*SizeInt, -SizeInt]:
            // cuts even a single access in [0x1C00..0x1FF0] from mov+add+ldp to add #imm<<12 + ldp.
            AnchorOffset = NextPageAnchor;
            Residual = A.Offset - AnchorOffset;
          } else if (!A.HasIndex()) {
            // Fallback exact-offset anchor: identical IR to LoadEffectiveAddress on a single miss,
            // and 1-instruction ldp/stp hits for all subsequent accesses within [-64*SizeInt, +63*SizeInt].
            AnchorOffset = A.Offset;
            Residual = 0;
          }
        }
      } else if (FitsImmAddSub(A.Offset) || !A.HasIndex()) {
        // Anchor directly at the unaligned offset so subsequent pair accesses at the same
        // alignment residue within [-64*SizeInt, +63*SizeInt] reuse one shared base register.
        AnchorOffset = A.Offset;
        Residual = 0;
      }

      if (AnchorOffset != 0) {
        AddrBaseCache::AnchorKey Key = BaseKey;
        Key.AnchorOffset = AnchorOffset;

        Ref BaseAddr = nullptr;
        if (!A.HasIndex() && !A.Segment) {
          BaseAddr = A.Base;
          if (!BaseAddr) {
            LOGMAN_THROW_A_FMT(CacheCtx->LoadGPR, "Deferred BaseGPR requires CacheCtx->LoadGPR");
            BaseAddr = CacheCtx->LoadGPR(CacheCtx->Ctx, A.BaseGPR, GPRSize);
          }
        } else {
          AddressMode B = A;
          B.Offset = 0;
          BaseAddr = LoadEffectiveAddress(IREmit, B, GPRSize, true, false, CacheCtx);
        }
        Ref Anchor = IREmit->Add(GPRSize, BaseAddr, static_cast<uint64_t>(AnchorOffset));
        CacheCtx->Cache->InsertAnchor(Key, Anchor, CacheCtx->InstIndex);
        return {
          .Base = Anchor,
          .Offset = Residual,
        };
      }
    }
  }

  return {
    .Base = LoadEffectiveAddress(IREmit, A, GPRSize, true, false, CacheCtx),
    .Offset = 0,
  };
}


}; // namespace FEXCore::IR
