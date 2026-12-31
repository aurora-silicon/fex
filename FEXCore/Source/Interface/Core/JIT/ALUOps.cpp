// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#include "CodeEmitter/Emitter.h"
#include "FEXCore/Debug/InternalThreadState.h"
#include "FEXCore/IR/IR.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"

#include <bit>

namespace FEXCore::CPU {
namespace {
  constexpr bool IsSingleInsnLoadConstant(uint64_t Val, bool Is64) {
    const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
    const uint64_t V = Val & Mask;
    const uint64_t Inv = (~Val) & Mask;
    const unsigned Bits = Is64 ? 64U : 32U;
    for (unsigned Shift = 0; Shift < Bits; Shift += 16U) {
      const uint64_t Chunk = 0xFFFFULL << Shift;
      if ((V & ~Chunk) == 0 || (Inv & ~Chunk) == 0) {
        return true;
      }
    }
    return ARMEmitter::Emitter::IsImmLogical(V, Bits);
  }

  // Exact O(1) don't-care ARM64 logical immediate finder:
  // Finds a valid `Bits`-bit ARM64 logical immediate `OutImm` satisfying
  // `(OutImm & KnownMask) == (TargetBits & KnownMask)`, allowing bits outside
  // `KnownMask` to take arbitrary values to form a valid repeating bitmask.
  bool FindDontCareLogicalImm(uint64_t KnownMask, uint64_t TargetBits, unsigned Bits, uint64_t& OutImm) {
    const uint64_t MaskAll = Bits == 64U ? ~0ULL : 0xFFFF'FFFFULL;
    KnownMask &= MaskAll;
    TargetBits &= KnownMask;
    const uint64_t MustOne = TargetBits;
    const uint64_t MustZero = KnownMask ^ TargetBits;

    auto Replicate = [&](uint64_t Pattern, unsigned E) -> uint64_t {
      uint64_t Res = 0;
      for (unsigned Shift = 0; Shift < Bits; Shift += E) {
        Res |= Pattern << Shift;
      }
      return Res & MaskAll;
    };

    for (unsigned E = 2U; E <= Bits; E <<= 1U) {
      const uint64_t EMask = E == 64U ? ~0ULL : ((1ULL << E) - 1ULL);
      uint64_t MO = 0;
      uint64_t MZ = 0;
      for (unsigned Shift = 0; Shift < Bits; Shift += E) {
        MO |= (MustOne >> Shift) & EMask;
        MZ |= (MustZero >> Shift) & EMask;
      }
      if ((MO & MZ) != 0) {
        continue;
      }

      uint64_t Pattern = 0;
      bool Found = false;
      if (MO == 0) {
        if (MZ != EMask) {
          const uint64_t Free = (~MZ) & EMask;
          Pattern = Free & (~Free + 1ULL);
          Found = true;
        }
      } else if (MZ == 0) {
        if (MO != EMask) {
          const uint64_t Free = (~MO) & EMask;
          Pattern = EMask ^ (Free & (~Free + 1ULL));
          Found = true;
        }
      } else {
        const unsigned Lo1 = static_cast<unsigned>(std::countr_zero(MO));
        const unsigned Hi1 = 63U - static_cast<unsigned>(std::countl_zero(MO));
        const unsigned W1 = Hi1 - Lo1 + 1U;
        const uint64_t Span1 = W1 == 64U ? ~0ULL : (((1ULL << W1) - 1ULL) << Lo1);
        if ((Span1 & MZ) == 0 && Span1 != EMask) {
          Pattern = Span1;
          Found = true;
        } else {
          const unsigned Lo0 = static_cast<unsigned>(std::countr_zero(MZ));
          const unsigned Hi0 = 63U - static_cast<unsigned>(std::countl_zero(MZ));
          const unsigned W0 = Hi0 - Lo0 + 1U;
          const uint64_t Span0 = W0 == 64U ? ~0ULL : (((1ULL << W0) - 1ULL) << Lo0);
          if ((Span0 & MO) == 0 && Span0 != EMask) {
            Pattern = EMask ^ Span0;
            Found = true;
          }
        }
      }

      if (Found) {
        const uint64_t Candidate = Replicate(Pattern, E);
        if ((Candidate & KnownMask) == TargetBits && ARMEmitter::Emitter::IsImmLogical(Candidate, Bits)) {
          OutImm = Candidate;
          return true;
        }
      }
    }
    return false;
  }

  // Exact instruction count matching Arm64Emitter::LoadConstant (NOPAD).
  unsigned CountLoadConstInsns(uint64_t Val, unsigned Bits) {
    if (Bits == 64U && (Val >> 32) == 0) {
      Bits = 32U;
    }
    const uint64_t MaskAll = Bits == 64U ? ~0ULL : 0xFFFF'FFFFULL;
    const uint64_t V = Val & MaskAll;
    if (V <= 0xFFFFULL) {
      return 1U;
    }
    const unsigned Chunks = Bits / 16U;
    unsigned NonZero = 0;
    unsigned NonOnes = 0;
    for (unsigned i = 0; i < Chunks; ++i) {
      const uint16_t Part = static_cast<uint16_t>(V >> (i * 16U));
      if (Part != 0) {
        ++NonZero;
      }
      if (Part != 0xFFFFU) {
        ++NonOnes;
      }
    }
    if (NonZero <= 1U || NonOnes <= 1U || ARMEmitter::Emitter::IsImmLogical(V, Bits)) {
      return 1U;
    }
    if (NonZero == 2U || NonOnes == 2U) {
      return 2U;
    }
    if (Bits == 64U) {
      uint64_t Dummy {};
      for (unsigned p = 0; p < 4U; ++p) {
        const uint64_t Known = ~(0xFFFFULL << (p * 16U));
        if (FindDontCareLogicalImm(Known, V & Known, 64U, Dummy)) {
          return 2U;
        }
      }
    }
    if (NonZero == 3U || NonOnes == 3U) {
      return 3U;
    }
    if (Bits == 64U) {
      uint64_t Dummy {};
      for (unsigned p0 = 0; p0 < 4U; ++p0) {
        for (unsigned p1 = p0 + 1U; p1 < 4U; ++p1) {
          const uint64_t Known = ~((0xFFFFULL << (p0 * 16U)) | (0xFFFFULL << (p1 * 16U)));
          if (FindDontCareLogicalImm(Known, V & Known, 64U, Dummy)) {
            return 3U;
          }
        }
      }
    }
    return 4U;
  }

  constexpr uint64_t ApplyIRShiftConst(uint64_t Val, IR::ShiftType Shift, uint8_t Amount, unsigned Bits) {
    const uint64_t Mask = Bits == 64U ? ~0ULL : 0xFFFF'FFFFULL;
    const uint64_t V = Val & Mask;
    if (Amount == 0U) {
      return V;
    }
    switch (Shift) {
    case IR::ShiftType::LSL: return Amount >= Bits ? 0ULL : ((V << Amount) & Mask);
    case IR::ShiftType::LSR: return Amount >= Bits ? 0ULL : (V >> Amount);
    case IR::ShiftType::ASR:
      if (Bits == 64U) {
        return static_cast<uint64_t>(static_cast<int64_t>(V) >> std::min<unsigned>(Amount, 63U));
      }
      return static_cast<uint32_t>(static_cast<int32_t>(static_cast<uint32_t>(V)) >> std::min<unsigned>(Amount, 31U));
    case IR::ShiftType::ROR:
      if (Bits == 64U) {
        return std::rotr(V, static_cast<int>(Amount & 63U));
      }
      return std::rotr(static_cast<uint32_t>(V), static_cast<int>(Amount & 31U));
    default: return V;
    }
  }

  struct BitRun {
    uint8_t Lsb;
    uint8_t Width;
    uint8_t CompactPos;
  };

  // Extracts contiguous 1-bit runs of M up to MaxRuns; returns total run count (> MaxRuns means truncated).
  unsigned ExtractBitRuns(uint64_t M, BitRun* Runs, unsigned MaxRuns) {
    unsigned Count = 0;
    uint8_t CompactPos = 0;
    while (M != 0) {
      const uint8_t Lsb = static_cast<uint8_t>(std::countr_zero(M));
      const uint8_t Width = static_cast<uint8_t>(std::countr_one(M >> Lsb));
      if (Count < MaxRuns) {
        Runs[Count] = {.Lsb = Lsb, .Width = Width, .CompactPos = CompactPos};
      }
      ++Count;
      CompactPos = static_cast<uint8_t>(CompactPos + Width);
      const uint64_t RunMask = Width == 64U ? ~0ULL : (((1ULL << Width) - 1ULL) << Lsb);
      M ^= RunMask;
    }
    return Count;
  }

  // Proves whether a sparse constant-mask PExt can be computed as
  //   ((Input & M) * Mul) >> (Bits - popcount(M))
  // with strictly zero bit collisions (and therefore zero carries) for every input.
  bool TryFindCollisionFreePExtMul(uint64_t M, unsigned Bits, uint64_t& OutMul) {
    const unsigned Pop = static_cast<unsigned>(std::popcount(M));
    if (Pop < 3U || Pop > 16U) {
      return false;
    }
    uint8_t Pos[16] {};
    uint64_t T = M;
    for (unsigned i = 0; i < Pop; ++i) {
      Pos[i] = static_cast<uint8_t>(std::countr_zero(T));
      T &= T - 1ULL;
    }

    uint64_t Mul = 0;
    for (unsigned i = 0; i < Pop; ++i) {
      const unsigned Target = (Bits - Pop) + i;
      const unsigned Sh = Target - Pos[i];
      Mul |= (1ULL << Sh);
    }

    uint8_t Hit[64] {};
    uint64_t S = Mul;
    while (S != 0) {
      const unsigned Sh = static_cast<unsigned>(std::countr_zero(S));
      S &= S - 1ULL;
      for (unsigned i = 0; i < Pop; ++i) {
        const unsigned Col = Pos[i] + Sh;
        if (Col < Bits) {
          if (++Hit[Col] > 1U) {
            return false;
          }
        }
      }
    }
    for (unsigned i = 0; i < Pop; ++i) {
      if (Hit[(Bits - Pop) + i] != 1U) {
        return false;
      }
    }
    OutMul = Mul;
    return true;
  }

  // Proves whether a sparse constant-mask PDep can be computed as
  //   (((Input & ((1 << Pop) - 1)) * Mul) [& FinalMask])
  // with strictly zero bit collisions for every input.
  bool TryFindCollisionFreePDepMul(uint64_t M, unsigned Bits, uint64_t& OutMul, uint64_t& OutProducedMask) {
    const unsigned Pop = static_cast<unsigned>(std::popcount(M));
    if (Pop < 3U || Pop > 16U) {
      return false;
    }
    uint8_t Pos[16] {};
    uint64_t T = M;
    for (unsigned i = 0; i < Pop; ++i) {
      Pos[i] = static_cast<uint8_t>(std::countr_zero(T));
      T &= T - 1ULL;
    }

    uint64_t Mul = 0;
    for (unsigned i = 0; i < Pop; ++i) {
      const unsigned Sh = Pos[i] - i;
      Mul |= (1ULL << Sh);
    }

    uint8_t Hit[64] {};
    uint64_t Produced = 0;
    uint64_t S = Mul;
    while (S != 0) {
      const unsigned Sh = static_cast<unsigned>(std::countr_zero(S));
      S &= S - 1ULL;
      for (unsigned i = 0; i < Pop; ++i) {
        const unsigned Col = i + Sh;
        if (Col < Bits) {
          if (++Hit[Col] > 1U) {
            return false;
          }
          Produced |= (1ULL << Col);
        }
      }
    }
    for (unsigned i = 0; i < Pop; ++i) {
      if (Hit[Pos[i]] != 1U) {
        return false;
      }
    }
    OutMul = Mul;
    OutProducedMask = Produced;
    return true;
  }

  enum class ButterflyStageKind : uint8_t {
    ShiftOnly,
    OrrAndImm,
    OrrAndConst,
    SplitMVImm,
    SplitStayImm,
    SplitMVConst,
    SplitStayConst,
  };

  struct ButterflyStagePlan {
    ButterflyStageKind Kind;
    uint8_t Shift;
    uint8_t Cost;
    uint64_t Imm;
  };

  ButterflyStagePlan PlanCleanButterflyStage(uint64_t InM, uint64_t OutM, uint64_t Stay, uint64_t MoveIn, uint64_t MoveOut, unsigned Shift,
                                             bool IsLeft, unsigned Bits) {
    const uint64_t MaskAll = Bits == 64U ? ~0ULL : 0xFFFF'FFFFULL;
    if (Stay == 0) {
      return {.Kind = ButterflyStageKind::ShiftOnly, .Shift = static_cast<uint8_t>(Shift), .Cost = 1U, .Imm = 0};
    }

    ButterflyStagePlan Best {.Kind = ButterflyStageKind::SplitMVConst, .Shift = static_cast<uint8_t>(Shift), .Cost = 255U, .Imm = MoveIn};

    const uint64_t ShiftedIn = IsLeft ? ((InM << Shift) & MaskAll) : (InM >> Shift);
    const bool NonOverlapping = ((ShiftedIn & Stay) == 0) && ((InM & MoveOut) == 0);
    if (NonOverlapping) {
      const uint64_t UnionM = InM | ShiftedIn;
      uint64_t DontCareImm {};
      if (FindDontCareLogicalImm(UnionM, OutM, Bits, DontCareImm)) {
        Best = {.Kind = ButterflyStageKind::OrrAndImm, .Shift = static_cast<uint8_t>(Shift), .Cost = 2U, .Imm = DontCareImm};
        return Best;
      }
      const uint8_t ConstCost = static_cast<uint8_t>(2U + CountLoadConstInsns(OutM, Bits));
      if (ConstCost < Best.Cost) {
        Best = {.Kind = ButterflyStageKind::OrrAndConst, .Shift = static_cast<uint8_t>(Shift), .Cost = ConstCost, .Imm = OutM};
      }
    }

    uint64_t DontCareImm {};
    if (FindDontCareLogicalImm(InM, MoveIn, Bits, DontCareImm)) {
      if (3U < Best.Cost) {
        Best = {.Kind = ButterflyStageKind::SplitMVImm, .Shift = static_cast<uint8_t>(Shift), .Cost = 3U, .Imm = DontCareImm};
      }
      return Best;
    }
    if (FindDontCareLogicalImm(InM, Stay, Bits, DontCareImm)) {
      if (3U < Best.Cost) {
        Best = {.Kind = ButterflyStageKind::SplitStayImm, .Shift = static_cast<uint8_t>(Shift), .Cost = 3U, .Imm = DontCareImm};
      }
      return Best;
    }

    const uint8_t CostMV = static_cast<uint8_t>(3U + CountLoadConstInsns(MoveIn, Bits));
    if (CostMV < Best.Cost) {
      Best = {.Kind = ButterflyStageKind::SplitMVConst, .Shift = static_cast<uint8_t>(Shift), .Cost = CostMV, .Imm = MoveIn};
    }
    const uint8_t CostStay = static_cast<uint8_t>(3U + CountLoadConstInsns(Stay, Bits));
    if (CostStay < Best.Cost) {
      Best = {.Kind = ButterflyStageKind::SplitStayConst, .Shift = static_cast<uint8_t>(Shift), .Cost = CostStay, .Imm = Stay};
    }
    return Best;
  }

  void EmitCleanButterflyStage(Arm64Emitter& Emitter, ARMEmitter::Size EmitSize, ARMEmitter::Register Dest, ARMEmitter::Register Cur,
                               const ButterflyStagePlan& Plan, ARMEmitter::ShiftType ShiftDir) {
    switch (Plan.Kind) {
    case ButterflyStageKind::ShiftOnly:
      if (ShiftDir == ARMEmitter::ShiftType::LSL) {
        Emitter.lsl(EmitSize, Dest, Cur, Plan.Shift);
      } else {
        Emitter.lsr(EmitSize, Dest, Cur, Plan.Shift);
      }
      break;
    case ButterflyStageKind::OrrAndImm:
      Emitter.orr(EmitSize, Dest, Cur, Cur, ShiftDir, Plan.Shift);
      Emitter.and_(EmitSize, Dest, Dest, Plan.Imm);
      break;
    case ButterflyStageKind::OrrAndConst:
      Emitter.orr(EmitSize, Dest, Cur, Cur, ShiftDir, Plan.Shift);
      Emitter.LoadConstant(EmitSize, TMP1, Plan.Imm);
      Emitter.and_(EmitSize, Dest, Dest, TMP1.R());
      break;
    case ButterflyStageKind::SplitMVImm:
      Emitter.and_(EmitSize, TMP1.R(), Cur, Plan.Imm);
      Emitter.eor(EmitSize, Dest, Cur, TMP1.R());
      Emitter.orr(EmitSize, Dest, Dest, TMP1.R(), ShiftDir, Plan.Shift);
      break;
    case ButterflyStageKind::SplitStayImm:
      Emitter.and_(EmitSize, TMP1.R(), Cur, Plan.Imm);
      Emitter.eor(EmitSize, TMP2.R(), Cur, TMP1.R());
      Emitter.orr(EmitSize, Dest, TMP1.R(), TMP2.R(), ShiftDir, Plan.Shift);
      break;
    case ButterflyStageKind::SplitMVConst:
      Emitter.LoadConstant(EmitSize, TMP2, Plan.Imm);
      Emitter.and_(EmitSize, TMP1.R(), Cur, TMP2.R());
      Emitter.eor(EmitSize, Dest, Cur, TMP1.R());
      Emitter.orr(EmitSize, Dest, Dest, TMP1.R(), ShiftDir, Plan.Shift);
      break;
    case ButterflyStageKind::SplitStayConst:
      Emitter.LoadConstant(EmitSize, TMP2, Plan.Imm);
      Emitter.and_(EmitSize, TMP1.R(), Cur, TMP2.R());
      Emitter.eor(EmitSize, TMP2.R(), Cur, TMP1.R());
      Emitter.orr(EmitSize, Dest, TMP1.R(), TMP2.R(), ShiftDir, Plan.Shift);
      break;
    }
  }

  void EmitConstMaskPDep(Arm64Emitter& Emitter, ARMEmitter::Size EmitSize, ARMEmitter::Register Dest, ARMEmitter::Register OrigInput,
                         uint64_t ConstMask, bool SupportsPMULL) {
    const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
    const unsigned Bits = Is64 ? 64U : 32U;
    const unsigned Stages = Is64 ? 6U : 5U;
    const uint64_t MaskAll = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
    const uint64_t M = ConstMask & MaskAll;

    if (M == 0) {
      Emitter.mov(EmitSize, Dest, ARMEmitter::Reg::zr);
      return;
    }
    if (M == MaskAll) {
      if (!(Is64 && Dest == OrigInput)) {
        Emitter.mov(EmitSize, Dest, OrigInput);
      }
      return;
    }

    const unsigned Offset = std::countr_zero(M);
    const unsigned Pop = std::popcount(M);
    // A 2D Morton lane selects every other bit. In a polynomial square the cross terms
    // cancel, leaving input bit i at 2*i. The low 32 input bits suffice even for PDEP64.
    // Keep short lanes on the scalar path to avoid two register-file transfers.
    if (SupportsPMULL && Pop >= 8 && Pop <= 32 && (M >> Offset) == (0x5555'5555'5555'5555ULL >> (64 - 2 * Pop))) {
      Emitter.fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), OrigInput);
      Emitter.pmull(ARMEmitter::SubRegSize::i128Bit, VTMP1.D(), VTMP1.D(), VTMP1.D());
      // For a low lane, a narrow transfer can discard the unused high bits for free.
      if (Offset == 0 && Pop == 8) {
        Emitter.umov<ARMEmitter::SubRegSize::i16Bit>(Dest, VTMP1, 0);
      } else if (Offset == 0 && Pop == 16) {
        Emitter.fmov(ARMEmitter::Size::i32Bit, Dest, VTMP1.S());
      } else {
        Emitter.fmov(ARMEmitter::Size::i64Bit, Dest, VTMP1.D());
        if (Offset || Pop != 32) {
          Emitter.ubfiz(EmitSize, Dest, Dest, Offset, 2 * Pop - 1);
        }
      }
      return;
    }

    // Strategy 1: K-run bitfield decomposition (1 insn for 1 run, 2K-1 for K<=5 or Dest!=Input, 2K for K<=8).
    constexpr unsigned MaxRuns = 8U;
    BitRun Runs[MaxRuns] {};
    const unsigned NumRuns = ExtractBitRuns(M, Runs, MaxRuns);
    if (NumRuns == 1U) {
      Emitter.ubfiz(EmitSize, Dest, OrigInput, Runs[0].Lsb, Runs[0].Width);
      return;
    }

    const bool HasRuns = NumRuns <= MaxRuns;
    const unsigned RunInsns = HasRuns ? ((Dest != OrigInput || NumRuns <= 5U) ? (2U * NumRuns - 1U) : (2U * NumRuns)) : 255U;

    // Strategy 2: Collision-free multiply-scatter for sparse masks.
    const uint64_t FinalMask = (1ULL << Pop) - 1ULL;
    uint64_t MulConst {};
    uint64_t ProducedMask {};
    uint64_t MulFinalImm {};
    bool MulFinalIsImm = false;
    const bool HasMul = TryFindCollisionFreePDepMul(M, Bits, MulConst, ProducedMask);
    unsigned MulInsns = 255U;
    if (HasMul) {
      MulInsns = 1U + CountLoadConstInsns(MulConst, Bits) + 1U;
      if (ProducedMask != M) {
        MulFinalIsImm = FindDontCareLogicalImm(ProducedMask, M, Bits, MulFinalImm);
        MulInsns += MulFinalIsImm ? 1U : (CountLoadConstInsns(M, Bits) + 1U);
      }
    }

    // Strategy 3: Clean compile-time Hacker's Delight 7-5 butterfly with don't-care immediates.
    uint64_t StageOut[6] {};
    uint64_t StageMove[6] {};
    uint64_t StageIn[6] {};
    uint64_t CurM = M;
    uint64_t MK = (~M << 1) & MaskAll;
    for (unsigned k = 0; k < Stages; ++k) {
      uint64_t MP = MK;
      for (unsigned s = 1U; s < Bits; s <<= 1U) {
        MP ^= (MP << s) & MaskAll;
      }
      const uint64_t MV = MP & CurM;
      StageOut[k] = CurM;
      StageMove[k] = MV;
      CurM = ((CurM ^ MV) | (MV >> (1U << k))) & MaskAll;
      StageIn[k] = CurM;
      MK &= ~MP;
    }

    ButterflyStagePlan Plans[6] {};
    unsigned ActiveStages = 0;
    unsigned ButterflyInsns = 1U; // Pre-mask `and Dest, OrigInput, FinalMask`.
    bool FuseFirstUbfiz = false;
    for (int k = static_cast<int>(Stages) - 1; k >= 0; --k) {
      const uint64_t MVOut = StageMove[k];
      if (MVOut == 0) {
        continue;
      }
      const unsigned Shift = 1U << static_cast<unsigned>(k);
      const uint64_t OutM = StageOut[k];
      const uint64_t InM = StageIn[k];
      const uint64_t Stay = OutM ^ MVOut;
      const uint64_t MVIn = MVOut >> Shift;
      const auto Plan = PlanCleanButterflyStage(InM, OutM, Stay, MVIn, MVOut, Shift, /*IsLeft=*/true, Bits);
      if (ActiveStages == 0 && Plan.Kind == ButterflyStageKind::ShiftOnly) {
        // Fuse initial `and #FinalMask` + `lsl #Shift` into a single `ubfiz`.
        FuseFirstUbfiz = true;
      } else {
        ButterflyInsns += Plan.Cost;
      }
      Plans[ActiveStages++] = Plan;
    }

    // Prefer bitfield runs on ties (parallel extracts, lowest critical-path latency).
    if (HasRuns && RunInsns <= ButterflyInsns && (!HasMul || RunInsns <= MulInsns)) {
      if (Dest != OrigInput) {
        Emitter.ubfiz(EmitSize, Dest, OrigInput, Runs[0].Lsb, Runs[0].Width);
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.lsr(EmitSize, TMP1.R(), OrigInput, Runs[r].CompactPos);
          Emitter.bfi(EmitSize, Dest, TMP1.R(), Runs[r].Lsb, Runs[r].Width);
        }
      } else if (NumRuns <= 5U) {
        const ARMEmitter::Register Temps[4] = {TMP1.R(), TMP2.R(), TMP3.R(), TMP4.R()};
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.lsr(EmitSize, Temps[r - 1U], OrigInput, Runs[r].CompactPos);
        }
        Emitter.ubfiz(EmitSize, Dest, OrigInput, Runs[0].Lsb, Runs[0].Width);
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.bfi(EmitSize, Dest, Temps[r - 1U], Runs[r].Lsb, Runs[r].Width);
        }
      } else {
        Emitter.mov(ARMEmitter::Size::i64Bit, TMP2.R(), OrigInput);
        Emitter.ubfiz(EmitSize, Dest, TMP2.R(), Runs[0].Lsb, Runs[0].Width);
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.lsr(EmitSize, TMP1.R(), TMP2.R(), Runs[r].CompactPos);
          Emitter.bfi(EmitSize, Dest, TMP1.R(), Runs[r].Lsb, Runs[r].Width);
        }
      }
      return;
    }

    if (HasMul && MulInsns < ButterflyInsns) {
      Emitter.and_(EmitSize, Dest, OrigInput, FinalMask);
      Emitter.LoadConstant(EmitSize, TMP1, MulConst);
      Emitter.mul(EmitSize, Dest, Dest, TMP1.R());
      if (ProducedMask != M) {
        if (MulFinalIsImm) {
          Emitter.and_(EmitSize, Dest, Dest, MulFinalImm);
        } else {
          Emitter.LoadConstant(EmitSize, TMP1, M);
          Emitter.and_(EmitSize, Dest, Dest, TMP1.R());
        }
      }
      return;
    }

    unsigned StartIdx = 0;
    if (FuseFirstUbfiz) {
      Emitter.ubfiz(EmitSize, Dest, OrigInput, Plans[0].Shift, Pop);
      StartIdx = 1U;
    } else {
      Emitter.and_(EmitSize, Dest, OrigInput, FinalMask);
    }
    for (unsigned i = StartIdx; i < ActiveStages; ++i) {
      EmitCleanButterflyStage(Emitter, EmitSize, Dest, Dest, Plans[i], ARMEmitter::ShiftType::LSL);
    }
  }

  void EmitConstMaskPExt(Arm64Emitter& Emitter, ARMEmitter::Size EmitSize, ARMEmitter::Register Dest, ARMEmitter::Register Input, uint64_t ConstMask) {
    const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
    const unsigned Bits = Is64 ? 64U : 32U;
    const unsigned Stages = Is64 ? 6U : 5U;
    const uint64_t MaskAll = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
    const uint64_t M = ConstMask & MaskAll;

    if (M == 0) {
      Emitter.mov(EmitSize, Dest, ARMEmitter::Reg::zr);
      return;
    }
    if (M == MaskAll) {
      if (!(Is64 && Dest == Input)) {
        Emitter.mov(EmitSize, Dest, Input);
      }
      return;
    }

    // Strategy 1: K-run bitfield decomposition.
    constexpr unsigned MaxRuns = 8U;
    BitRun Runs[MaxRuns] {};
    const unsigned NumRuns = ExtractBitRuns(M, Runs, MaxRuns);
    if (NumRuns == 1U) {
      Emitter.ubfx(EmitSize, Dest, Input, Runs[0].Lsb, Runs[0].Width);
      return;
    }

    if (NumRuns == 2 && Dest != Input) {
      // Extract the upper run already in position, then replace the unwanted low bits.
      // BFXIL still reads the original input, so the two registers must be distinct.
      Emitter.ubfx(EmitSize, Dest, Input, Runs[1].Lsb - Runs[0].Width, Runs[0].Width + Runs[1].Width);
      Emitter.bfxil(EmitSize, Dest, Input, Runs[0].Lsb, Runs[0].Width);
      return;
    }

    const bool HasRuns = NumRuns <= MaxRuns;
    const unsigned RunInsns = HasRuns ? ((Dest != Input || NumRuns <= 5U) ? (2U * NumRuns - 1U) : (2U * NumRuns)) : 255U;

    const unsigned PreMaskInsns = ARMEmitter::Emitter::IsImmLogical(M, Bits) ? 1U : (CountLoadConstInsns(M, Bits) + 1U);

    // Strategy 2: Collision-free multiply-shift for sparse masks.
    const unsigned Pop = static_cast<unsigned>(std::popcount(M));
    uint64_t MulConst {};
    const bool HasMul = TryFindCollisionFreePExtMul(M, Bits, MulConst);
    const unsigned MulInsns = HasMul ? (PreMaskInsns + CountLoadConstInsns(MulConst, Bits) + 2U) : 255U;

    // Strategy 3: Clean compile-time Hacker's Delight 7-4 butterfly with don't-care immediates.
    ButterflyStagePlan Plans[6] {};
    unsigned ActiveStages = 0;
    unsigned ButterflyInsns = PreMaskInsns;
    uint64_t CurM = M;
    uint64_t MK = (~M << 1) & MaskAll;
    for (unsigned k = 0; k < Stages; ++k) {
      uint64_t MP = MK;
      for (unsigned s = 1U; s < Bits; s <<= 1U) {
        MP ^= (MP << s) & MaskAll;
      }
      const uint64_t MV = MP & CurM;
      const unsigned Shift = 1U << k;
      const uint64_t Stay = CurM ^ MV;
      const uint64_t NextM = (Stay | (MV >> Shift)) & MaskAll;
      if (MV != 0) {
        const auto Plan = PlanCleanButterflyStage(CurM, NextM, Stay, MV, MV >> Shift, Shift, /*IsLeft=*/false, Bits);
        ButterflyInsns += Plan.Cost;
        Plans[ActiveStages++] = Plan;
      }
      CurM = NextM;
      MK &= ~MP;
    }

    if (HasRuns && RunInsns <= ButterflyInsns && (!HasMul || RunInsns <= MulInsns)) {
      if (Dest != Input) {
        Emitter.ubfx(EmitSize, Dest, Input, Runs[0].Lsb, Runs[0].Width);
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.ubfx(EmitSize, TMP1.R(), Input, Runs[r].Lsb, Runs[r].Width);
          Emitter.bfi(EmitSize, Dest, TMP1.R(), Runs[r].CompactPos, Runs[r].Width);
        }
      } else if (NumRuns <= 5U) {
        const ARMEmitter::Register Temps[4] = {TMP1.R(), TMP2.R(), TMP3.R(), TMP4.R()};
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.ubfx(EmitSize, Temps[r - 1U], Input, Runs[r].Lsb, Runs[r].Width);
        }
        Emitter.ubfx(EmitSize, Dest, Input, Runs[0].Lsb, Runs[0].Width);
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.bfi(EmitSize, Dest, Temps[r - 1U], Runs[r].CompactPos, Runs[r].Width);
        }
      } else {
        Emitter.mov(ARMEmitter::Size::i64Bit, TMP2.R(), Input);
        Emitter.ubfx(EmitSize, Dest, TMP2.R(), Runs[0].Lsb, Runs[0].Width);
        for (unsigned r = 1U; r < NumRuns; ++r) {
          Emitter.ubfx(EmitSize, TMP1.R(), TMP2.R(), Runs[r].Lsb, Runs[r].Width);
          Emitter.bfi(EmitSize, Dest, TMP1.R(), Runs[r].CompactPos, Runs[r].Width);
        }
      }
      return;
    }

    if (ARMEmitter::Emitter::IsImmLogical(M, Bits)) {
      Emitter.and_(EmitSize, Dest, Input, M);
    } else {
      Emitter.LoadConstant(EmitSize, TMP1, M);
      Emitter.and_(EmitSize, Dest, Input, TMP1.R());
    }

    if (HasMul && MulInsns < ButterflyInsns) {
      Emitter.LoadConstant(EmitSize, TMP1, MulConst);
      Emitter.mul(EmitSize, Dest, Dest, TMP1.R());
      Emitter.lsr(EmitSize, Dest, Dest, Bits - Pop);
      return;
    }

    for (unsigned i = 0; i < ActiveStages; ++i) {
      EmitCleanButterflyStage(Emitter, EmitSize, Dest, Dest, Plans[i], ARMEmitter::ShiftType::LSR);
    }
  }
} // namespace

bool Arm64JITCore::IsRegDeadAfter(IR::Ref ProducerNode, IR::Ref AfterNode, IR::PhysicalRegister Reg, uint32_t ExpectedUses) const {
  if (Reg.AsRegClass() != IR::RegClass::GPR) {
    return false;
  }

  // In multi-block IR, a dynamic GPR may stay live across blocks via LoopInvariantHoist
  // pre-pinning. SSA NumUses includes all cross-block uses (and RA rematerializations have
  // NumUses == 0), so requiring an exact match guarantees no uses exist outside AfterNode.
  if (HasMultipleBlocks && ProducerNode->NumUses != ExpectedUses) {
    return false;
  }

  const auto* AfterOp = IR->GetOp<IR::IROp_Header>(AfterNode);
  if (IR::GetHasDest(AfterOp->Op) && IR::PhysicalRegister(AfterNode) == Reg) {
    return true;
  }
  if ((AfterOp->Op == IR::OP_DIV || AfterOp->Op == IR::OP_UDIV) &&
      ((AfterOp->Args[3].IsImmediate() && IR::PhysicalRegister(AfterOp->Args[3]) == Reg) ||
       (AfterOp->Args[4].IsImmediate() && IR::PhysicalRegister(AfterOp->Args[4]) == Reg))) {
    return true;
  }

  for (IR::OrderedNodeWrapper CurWrap = AfterNode->Header.Next; !CurWrap.IsInvalid();) {
    IR::Ref CurNode = IR->GetNode(CurWrap);
    CurWrap = CurNode->Header.Next;
    const auto* CurOp = IR->GetOp<IR::IROp_Header>(CurNode);

    if (CurOp->Op == IR::OP_LOADCONTEXTPAIR || CurOp->Op == IR::OP_FILLREGISTERPAIR) {
      if ((CurOp->Args[0].IsImmediate() && IR::PhysicalRegister(CurOp->Args[0]) == Reg) ||
          (CurOp->Args[1].IsImmediate() && IR::PhysicalRegister(CurOp->Args[1]) == Reg)) {
        return true;
      }
      continue;
    }
    if (CurOp->Op == IR::OP_LOADMEMPAIR || CurOp->Op == IR::OP_XGETBV) {
      if (CurOp->Args[0].IsImmediate() && IR::PhysicalRegister(CurOp->Args[0]) == Reg) {
        return false;
      }
      if ((CurOp->Args[1].IsImmediate() && IR::PhysicalRegister(CurOp->Args[1]) == Reg) ||
          (CurOp->Args[2].IsImmediate() && IR::PhysicalRegister(CurOp->Args[2]) == Reg)) {
        return true;
      }
      continue;
    }
    if (CurOp->Op == IR::OP_POP) {
      if (CurOp->Args[0].IsImmediate() && IR::PhysicalRegister(CurOp->Args[0]) == Reg) {
        return false;
      }
      if (CurOp->Args[1].IsImmediate() && IR::PhysicalRegister(CurOp->Args[1]) == Reg) {
        return true;
      }
      continue;
    }
    if (CurOp->Op == IR::OP_POPTWO) {
      if (CurOp->Args[0].IsImmediate() && IR::PhysicalRegister(CurOp->Args[0]) == Reg) {
        return false;
      }
      if ((CurOp->Args[1].IsImmediate() && IR::PhysicalRegister(CurOp->Args[1]) == Reg) ||
          (CurOp->Args[2].IsImmediate() && IR::PhysicalRegister(CurOp->Args[2]) == Reg)) {
        return true;
      }
      continue;
    }
    if (CurOp->Op == IR::OP_DIV || CurOp->Op == IR::OP_UDIV) {
      for (int i = 0; i < 3; ++i) {
        if (CurOp->Args[i].IsImmediate() && IR::PhysicalRegister(CurOp->Args[i]) == Reg) {
          return false;
        }
      }
      if ((CurOp->Args[3].IsImmediate() && IR::PhysicalRegister(CurOp->Args[3]) == Reg) ||
          (CurOp->Args[4].IsImmediate() && IR::PhysicalRegister(CurOp->Args[4]) == Reg)) {
        return true;
      }
      continue;
    }
    if (CurOp->Op == IR::OP_CASPAIR) {
      for (int i = 0; i < 5; ++i) {
        if (CurOp->Args[i].IsImmediate() && IR::PhysicalRegister(CurOp->Args[i]) == Reg) {
          return false;
        }
      }
      if ((CurOp->Args[5].IsImmediate() && IR::PhysicalRegister(CurOp->Args[5]) == Reg) ||
          (CurOp->Args[6].IsImmediate() && IR::PhysicalRegister(CurOp->Args[6]) == Reg)) {
        return true;
      }
      continue;
    }

    const int NumArgs = IR::GetRAArgs(CurOp->Op);
    for (int i = 0; i < NumArgs; ++i) {
      if (CurOp->Args[i].IsImmediate() && IR::PhysicalRegister(CurOp->Args[i]) == Reg) {
        return false;
      }
    }

    if (IR::GetHasDest(CurOp->Op) && IR::PhysicalRegister(CurNode) == Reg) {
      return true;
    }
  }

  return true;
}

bool Arm64JITCore::TryEmitSelectConstPair(ARMEmitter::Size EmitSize, ARMEmitter::Register Dst, ARMEmitter::Condition Cond, uint64_t TrueVal,
                                          uint64_t FalseVal, bool Emit) {
  const uint64_t AllOnes = EmitSize == ARMEmitter::Size::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;
  uint64_t ct = TrueVal & AllOnes;
  uint64_t cf = FalseVal & AllOnes;
  auto cc = Cond;

  if (ct == cf) {
    if (Emit) {
      LoadConstant(EmitSize, Dst, ct);
    }
    return true;
  }

  auto IsSpecial = [AllOnes](uint64_t V) {
    return V == 0 || V == 1 || V == AllOnes;
  };
  if (ct == 0 || (IsSpecial(ct) && !IsSpecial(cf))) {
    std::swap(ct, cf);
    cc = InvertCondition(cc);
  }

  if (cf == 0 && (ct == 1 || ct == AllOnes)) {
    if (Emit) {
      ct == 1 ? cset(EmitSize, Dst, cc) : csetm(EmitSize, Dst, cc);
    }
    return true;
  }
  if (IsSpecial(cf)) {
    if (Emit) {
      LoadConstant(EmitSize, Dst, ct);
      if (cf == 0) {
        csel(EmitSize, Dst, Dst, ARMEmitter::Reg::zr, cc);
      } else if (cf == 1) {
        csinc(EmitSize, Dst, Dst, ARMEmitter::Reg::zr, cc);
      } else {
        csinv(EmitSize, Dst, Dst, ARMEmitter::Reg::zr, cc);
      }
    }
    return true;
  }

  if (((cf - ct) & AllOnes) == 1ULL) {
    std::swap(ct, cf);
    cc = InvertCondition(cc);
  }
  if (((ct - cf) & AllOnes) == 1ULL) {
    if (Emit) {
      LoadConstant(EmitSize, Dst, cf);
      cinc(EmitSize, Dst, Dst, cc);
    }
    return true;
  }
  if (ct == ((~cf) & AllOnes) || ct == ((0ULL - cf) & AllOnes)) {
    if (Emit) {
      const bool IsNot = ct == ((~cf) & AllOnes);
      LoadConstant(EmitSize, Dst, cf);
      IsNot ? cinv(EmitSize, Dst, Dst, cc) : cneg(EmitSize, Dst, Dst, cc);
    }
    return true;
  }
  return false;
}

bool Arm64JITCore::TryEmitCSSCSelectImm(ARMEmitter::Size EmitSize, ARMEmitter::Register Dst, ARMEmitter::Register Cmp1, IR::CondClass Cond,
                                        uint64_t Val, bool Direct, bool Emit) {
  const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
  bool IsSigned = false;
  bool IsMin = false;
  switch (Cond) {
  case IR::CondClass::SLT:
  case IR::CondClass::SLE:
    IsSigned = true;
    IsMin = Direct;
    break;
  case IR::CondClass::SGT:
  case IR::CondClass::SGE:
    IsSigned = true;
    IsMin = !Direct;
    break;
  case IR::CondClass::ULT:
  case IR::CondClass::ULE: IsMin = Direct; break;
  case IR::CondClass::UGT:
  case IR::CondClass::UGE: IsMin = !Direct; break;
  default: return false;
  }

  if (IsSigned) {
    const int64_t SignedImm = Is64 ? static_cast<int64_t>(Val) : static_cast<int32_t>(Val);
    if (SignedImm < -128 || SignedImm > 127) {
      return false;
    }
    if (Emit) {
      IsMin ? smin(EmitSize, Dst, Cmp1, SignedImm) : smax(EmitSize, Dst, Cmp1, SignedImm);
    }
    return true;
  }

  const uint64_t UnsignedImm = Is64 ? Val : static_cast<uint32_t>(Val);
  if (UnsignedImm > 255) {
    return false;
  }
  if (Emit) {
    IsMin ? umin(EmitSize, Dst, Cmp1, UnsignedImm) : umax(EmitSize, Dst, Cmp1, UnsignedImm);
  }
  return true;
}

void Arm64JITCore::EmitSelectCompare(const IR::IROp_Select* Op) {
  const auto CompareEmitSize = Op->CompareSize == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  if (IsGPR(Op->Cmp1)) {
    uint64_t Const {};
    if (IsInlineConstant(Op->Cmp2, &Const)) {
      cmp(CompareEmitSize, GetReg(Op->Cmp1), Const);
    } else {
      cmp(CompareEmitSize, GetReg(Op->Cmp1), GetReg(Op->Cmp2));
    }
  } else if (IsFPR(Op->Cmp1)) {
    EnsureAFPActive();
    fcmp(Op->CompareSize == IR::OpSize::i64Bit ? ARMEmitter::ScalarRegSize::i64Bit : ARMEmitter::ScalarRegSize::i32Bit, GetVReg(Op->Cmp1),
         GetVReg(Op->Cmp2));
  } else {
    LOGMAN_MSG_A_FMT("Select: Expected GPR or FPR");
  }
}

void Arm64JITCore::EmitSelectFromNZCV(ARMEmitter::Size EmitSize, ARMEmitter::Register Dst, ARMEmitter::Condition Cond,
                                      IR::OrderedNodeWrapper TrueVal, IR::OrderedNodeWrapper FalseVal) {
  uint64_t ConstTrue {}, ConstFalse {};
  const bool IsConstTrue = IsInlineConstant(TrueVal, &ConstTrue);
  const bool IsConstFalse = IsInlineConstant(FalseVal, &ConstFalse);
  const uint64_t AllOnes = EmitSize == ARMEmitter::Size::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;

  if (IsConstTrue && IsConstFalse) {
    const bool Handled = TryEmitSelectConstPair(EmitSize, Dst, Cond, ConstTrue, ConstFalse, /*Emit=*/true);
    LOGMAN_THROW_A_FMT(Handled, "Select: Unsupported compare inline parameters");
    return;
  }
  if (IsConstTrue || IsConstFalse) {
    const uint64_t Val = (IsConstTrue ? ConstTrue : ConstFalse) & AllOnes;
    const auto OtherReg = GetReg(IsConstTrue ? FalseVal : TrueVal);
    const auto EffCC = IsConstTrue ? InvertCondition(Cond) : Cond;
    if (Val == 0) {
      csel(EmitSize, Dst, OtherReg, ARMEmitter::Reg::zr, EffCC);
    } else if (Val == 1) {
      csinc(EmitSize, Dst, OtherReg, ARMEmitter::Reg::zr, EffCC);
    } else if (Val == AllOnes) {
      csinv(EmitSize, Dst, OtherReg, ARMEmitter::Reg::zr, EffCC);
    } else {
      LOGMAN_MSG_A_FMT("Select: Unsupported compare inline parameters");
    }
    return;
  }

  const auto TrueReg = GetReg(TrueVal);
  const auto FalseReg = GetReg(FalseVal);
  if (TrueReg == FalseReg) {
    if (EmitSize != ARMEmitter::Size::i64Bit || Dst != TrueReg) {
      mov(EmitSize, Dst, TrueReg);
    }
  } else {
    csel(EmitSize, Dst, TrueReg, FalseReg, Cond);
  }
}

bool Arm64JITCore::TryFuseSelectTwoConst(IR::Ref Const1Node, IR::Ref Const2Node, IR::Ref ConsumerNode, bool Emit) {
  const auto* C1Op = IR->GetOp<IR::IROp_Header>(Const1Node);
  const auto* C2Op = IR->GetOp<IR::IROp_Header>(Const2Node);
  if (C1Op->Op != IR::OP_CONSTANT || C1Op->C<IR::IROp_Constant>()->Pad != IR::ConstPad::NoPad || C2Op->Op != IR::OP_CONSTANT ||
      C2Op->C<IR::IROp_Constant>()->Pad != IR::ConstPad::NoPad) {
    return false;
  }

  const auto Reg1 = IR::PhysicalRegister(Const1Node);
  const auto Reg2 = IR::PhysicalRegister(Const2Node);
  if (Reg1.AsRegClass() != IR::RegClass::GPR || Reg2.AsRegClass() != IR::RegClass::GPR || Reg1 == Reg2) {
    return false;
  }

  const auto* ConsumerOp = IR->GetOp<IR::IROp_Header>(ConsumerNode);
  if (ConsumerOp->Op != IR::OP_SELECT && ConsumerOp->Op != IR::OP_NZCVSELECT) {
    return false;
  }

  const bool IsSelect = ConsumerOp->Op == IR::OP_SELECT;
  if (IsSelect) {
    const auto* Op = ConsumerOp->C<IR::IROp_Select>();
    if (IsGPR(Op->Cmp1)) {
      const auto Cmp1Reg = IR::PhysicalRegister(Op->Cmp1);
      if (Cmp1Reg == Reg1 || Cmp1Reg == Reg2) {
        return false;
      }
      if (!IsInlineConstant(Op->Cmp2)) {
        const auto Cmp2Reg = IR::PhysicalRegister(Op->Cmp2);
        if (Cmp2Reg == Reg1 || Cmp2Reg == Reg2) {
          return false;
        }
      }
    }
  }

  const auto TrueVal = IsSelect ? ConsumerOp->C<IR::IROp_Select>()->TrueVal : ConsumerOp->C<IR::IROp_NZCVSelect>()->TrueVal;
  const auto FalseVal = IsSelect ? ConsumerOp->C<IR::IROp_Select>()->FalseVal : ConsumerOp->C<IR::IROp_NZCVSelect>()->FalseVal;
  const auto Cond = IsSelect ? ConsumerOp->C<IR::IROp_Select>()->Cond : ConsumerOp->C<IR::IROp_NZCVSelect>()->Cond;
  if (IsInlineConstant(TrueVal) || IsInlineConstant(FalseVal)) {
    return false;
  }

  const auto TrueReg = IR::PhysicalRegister(TrueVal);
  const auto FalseReg = IR::PhysicalRegister(FalseVal);
  const uint64_t C1Val = C1Op->C<IR::IROp_Constant>()->Constant;
  const uint64_t C2Val = C2Op->C<IR::IROp_Constant>()->Constant;
  uint64_t TrueConst {}, FalseConst {};
  if (TrueReg == Reg1 && FalseReg == Reg2) {
    TrueConst = C1Val;
    FalseConst = C2Val;
  } else if (TrueReg == Reg2 && FalseReg == Reg1) {
    TrueConst = C2Val;
    FalseConst = C1Val;
  } else {
    return false;
  }

  if (!IsRegDeadAfter(Const1Node, ConsumerNode, Reg1, 1) || !IsRegDeadAfter(Const2Node, ConsumerNode, Reg2, 1)) {
    return false;
  }

  const auto EmitSize = ConvertSize(ConsumerOp);
  const auto Dst = GetReg(ConsumerNode);
  const auto cc = MapCC(Cond);
  if (!TryEmitSelectConstPair(EmitSize, Dst, cc, TrueConst, FalseConst, /*Emit=*/false)) {
    return false;
  }

  if (Emit) {
    const uint64_t AllOnes = EmitSize == ARMEmitter::Size::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;
    if (IsSelect && (TrueConst & AllOnes) != (FalseConst & AllOnes)) {
      EmitSelectCompare(ConsumerOp->C<IR::IROp_Select>());
    }
    (void)TryEmitSelectConstPair(EmitSize, Dst, cc, TrueConst, FalseConst, /*Emit=*/true);
  }
  return true;
}

bool Arm64JITCore::TryFuseDeadConstantALUOp(IR::Ref ConstNode, IR::Ref ConsumerNode, bool Emit) {
  const auto* ConstOp = IR->GetOp<IR::IROp_Header>(ConstNode);
  if (ConstOp->Op != IR::OP_CONSTANT || ConstOp->C<IR::IROp_Constant>()->Pad != IR::ConstPad::NoPad) {
    return false;
  }
  const auto ConstReg = IR::PhysicalRegister(ConstNode);
  if (ConstReg.AsRegClass() != IR::RegClass::GPR) {
    return false;
  }

  const uint64_t ConstVal = ConstOp->C<IR::IROp_Constant>()->Constant;
  const auto* ConsumerOp = IR->GetOp<IR::IROp_Header>(ConsumerNode);
  const auto OpSize = ConsumerOp->Size;
  const auto EmitSize = ConvertSize(ConsumerOp);
  const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
  const unsigned Bits = Is64 ? 64U : 32U;
  const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
  const uint64_t C = ConstVal & Mask;
  const uint64_t NegC = (0ULL - C) & Mask;

  auto EmitMovOrNop = [&](ARMEmitter::Register Dst, ARMEmitter::Register Src) {
    if (Emit && !(Is64 && Dst == Src)) {
      mov(EmitSize, Dst, Src);
    }
  };

  auto MatchBinaryOther = [&](IR::OrderedNodeWrapper A, IR::OrderedNodeWrapper B, bool& OutSrc1IsConst, ARMEmitter::Register& OutOther) -> bool {
    const bool AIsConst = !IsInlineConstant(A) && IR::PhysicalRegister(A) == ConstReg;
    const bool BIsConst = !IsInlineConstant(B) && IR::PhysicalRegister(B) == ConstReg;
    if (AIsConst == BIsConst) {
      return false;
    }
    const auto OtherWrap = BIsConst ? A : B;
    if (IsInlineConstant(OtherWrap)) {
      return false;
    }
    OutSrc1IsConst = AIsConst;
    OutOther = GetReg(OtherWrap);
    return IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1);
  };

  switch (ConsumerOp->Op) {
  case IR::OP_ADD:
  case IR::OP_SUB:
  case IR::OP_ADDWITHFLAGS:
  case IR::OP_SUBWITHFLAGS: {
    if (OpSize < IR::OpSize::i32Bit) {
      return false;
    }
    const bool IsSub = ConsumerOp->Op == IR::OP_SUB || ConsumerOp->Op == IR::OP_SUBWITHFLAGS;
    const bool SetsFlags = ConsumerOp->Op == IR::OP_ADDWITHFLAGS || ConsumerOp->Op == IR::OP_SUBWITHFLAGS;
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);

    if (IsSub && Src1IsConst) {
      if (C != 0) {
        return false;
      }
      if (Emit) {
        SetsFlags ? subs(EmitSize, Dst, ARMEmitter::Reg::zr, Other) : neg(EmitSize, Dst, Other);
      }
      return true;
    }

    if (!SetsFlags) {
      if (C == 0) {
        EmitMovOrNop(Dst, Other);
        return true;
      }
      if (ARMEmitter::IsImmAddSub(C)) {
        if (Emit) {
          IsSub ? sub(EmitSize, Dst, Other, C) : add(EmitSize, Dst, Other, C);
        }
        return true;
      }
      if (ARMEmitter::IsImmAddSub(NegC)) {
        if (Emit) {
          IsSub ? add(EmitSize, Dst, Other, NegC) : sub(EmitSize, Dst, Other, NegC);
        }
        return true;
      }
      if (!IsSingleInsnLoadConstant(ConstVal, Is64) && (C <= 0xFF'FFFFULL || NegC <= 0xFF'FFFFULL)) {
        if (Emit) {
          const bool UseNeg = C > 0xFF'FFFFULL;
          const uint64_t V = UseNeg ? NegC : C;
          const bool DoSub = IsSub ^ UseNeg;
          DoSub ? sub(EmitSize, Dst, Other, V & 0xFFF000ULL) : add(EmitSize, Dst, Other, V & 0xFFF000ULL);
          DoSub ? sub(EmitSize, Dst, Dst, V & 0xFFFULL) : add(EmitSize, Dst, Dst, V & 0xFFFULL);
        }
        return true;
      }
      return false;
    }

    if (ARMEmitter::IsImmAddSub(C)) {
      if (Emit) {
        IsSub ? subs(EmitSize, Dst, Other, C) : adds(EmitSize, Dst, Other, C);
      }
      return true;
    }
    // Flipping adds(x, -K) <-> subs(x, K) changes hardware AF when (K & 0xF) != 0 under APFLG.
    if (NegC != 0 && ARMEmitter::IsImmAddSub(NegC) && (!HostSupportsAPFLG || (NegC & 0xFU) == 0)) {
      if (Emit) {
        IsSub ? adds(EmitSize, Dst, Other, NegC) : subs(EmitSize, Dst, Other, NegC);
      }
      return true;
    }
    return false;
  }

  case IR::OP_ADDNZCV:
  case IR::OP_SUBNZCV: {
    const bool IsSub = ConsumerOp->Op == IR::OP_SUBNZCV;
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }

    if (IsSub && Src1IsConst) {
      const uint64_t NarrowMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(OpSize)) - 1ULL);
      if ((ConstVal & NarrowMask) != 0) {
        return false;
      }
      if (Emit) {
        OpSize < IR::OpSize::i32Bit ?
          cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, Other, ARMEmitter::ShiftType::LSL, 32 - IR::OpSizeAsBits(OpSize)) :
          cmp(EmitSize, ARMEmitter::Reg::zr, Other);
      }
      return true;
    }

    if (OpSize >= IR::OpSize::i32Bit) {
      if (ARMEmitter::IsImmAddSub(C)) {
        if (Emit) {
          IsSub ? cmp(EmitSize, Other, C) : cmn(EmitSize, Other, C);
        }
        return true;
      }
      if (NegC != 0 && ARMEmitter::IsImmAddSub(NegC) && (!HostSupportsAPFLG || (NegC & 0xFU) == 0)) {
        if (Emit) {
          IsSub ? cmn(EmitSize, Other, NegC) : cmp(EmitSize, Other, NegC);
        }
        return true;
      }
      return false;
    }

    if (OpSize == IR::OpSize::i16Bit) {
      const uint32_t C16 = static_cast<uint32_t>(ConstVal) & 0xFFFFU;
      const uint32_t NegC16 = (0x10000U - C16) & 0xFFFFU;
      if (!IsSub && C16 == 0U) {
        if (Emit) {
          cmn(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, Other, ARMEmitter::ShiftType::LSL, 16);
        }
        return true;
      }
      if (C16 <= 0xFFU || (NegC16 >= 1U && NegC16 <= 0xFFU)) {
        if (Emit) {
          const bool UseNeg = C16 > 0xFFU;
          const uint32_t Imm = (UseNeg ? NegC16 : C16) << 16;
          lsl(ARMEmitter::Size::i32Bit, TMP1, Other, 16);
          (IsSub ^ UseNeg) ? cmp(ARMEmitter::Size::i32Bit, TMP1, Imm) : cmn(ARMEmitter::Size::i32Bit, TMP1, Imm);
        }
        return true;
      }
      return false;
    }

    if ((ConstVal & 0xFFU) == 0) {
      if (Emit) {
        if (!IsSub) {
          cmn(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, Other, ARMEmitter::ShiftType::LSL, 24);
        } else {
          lsl(ARMEmitter::Size::i32Bit, TMP1, Other, 24);
          cmp(ARMEmitter::Size::i32Bit, TMP1, 0);
        }
      }
      return true;
    }
    return false;
  }

  case IR::OP_ADC:
  case IR::OP_ADCWITHFLAGS:
  case IR::OP_ADCNZCV:
  case IR::OP_SBB:
  case IR::OP_SBBWITHFLAGS:
  case IR::OP_SBBNZCV: {
    const bool IsSbb = ConsumerOp->Op == IR::OP_SBB || ConsumerOp->Op == IR::OP_SBBWITHFLAGS || ConsumerOp->Op == IR::OP_SBBNZCV;
    const bool SetsFlags = ConsumerOp->Op != IR::OP_ADC && ConsumerOp->Op != IR::OP_SBB;
    const bool IsNZCVOnly = ConsumerOp->Op == IR::OP_ADCNZCV || ConsumerOp->Op == IR::OP_SBBNZCV;
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = IsNZCVOnly ? ARMEmitter::Reg::zr : GetReg(ConsumerNode);
    if (C == 0) {
      if (Emit) {
        if (IsSbb) {
          const auto LHS = Src1IsConst ? ARMEmitter::Reg::zr : Other;
          const auto RHS = Src1IsConst ? Other : ARMEmitter::Reg::zr;
          SetsFlags ? sbcs(EmitSize, Dst, LHS, RHS) : sbc(EmitSize, Dst, LHS, RHS);
        } else {
          SetsFlags ? adcs(EmitSize, Dst, Other, ARMEmitter::Reg::zr) : adc(EmitSize, Dst, Other, ARMEmitter::Reg::zr);
        }
      }
      return true;
    }
    // x + (-1) + C_in == x + ~0 + C_in == sbc(x, 0); x - (-1) - !C_in == x + 0 + C_in == adc(x, 0).
    // Under APFLG, ADCS reports half-carry while SBCS reports half-borrow (inverted AF), so only flip
    // flag-setting forms when !HostSupportsAPFLG.
    if (C == Mask && (!IsSbb || !Src1IsConst) && (!SetsFlags || !HostSupportsAPFLG)) {
      if (Emit) {
        if (IsSbb) {
          SetsFlags ? adcs(EmitSize, Dst, Other, ARMEmitter::Reg::zr) : adc(EmitSize, Dst, Other, ARMEmitter::Reg::zr);
        } else {
          SetsFlags ? sbcs(EmitSize, Dst, Other, ARMEmitter::Reg::zr) : sbc(EmitSize, Dst, Other, ARMEmitter::Reg::zr);
        }
      }
      return true;
    }
    return false;
  }

  case IR::OP_ADCZERO:
  case IR::OP_ADCZEROWITHFLAGS: {
    const auto SrcWrap = ConsumerOp->Args[0];
    if (IsInlineConstant(SrcWrap) || IR::PhysicalRegister(SrcWrap) != ConstReg || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);
    if (ConsumerOp->Op == IR::OP_ADCZERO) {
      if (C == 0) {
        if (Emit) {
          cset(EmitSize, Dst, ARMEmitter::Condition::CC_CC);
        }
        return true;
      }
      if (C == Mask) {
        if (Emit) {
          csetm(EmitSize, Dst, ARMEmitter::Condition::CC_CS);
        }
        return true;
      }
      return false;
    }
    if (C == 0) {
      if (Emit) {
        cset(EmitSize, Dst, ARMEmitter::Condition::CC_CC);
        adds(EmitSize, Dst, Dst, 0);
      }
      return true;
    }
    return false;
  }

  case IR::OP_ADDSHIFT:
  case IR::OP_SUBSHIFT:
  case IR::OP_SUBSHIFTNZCV: {
    const bool IsAdd = ConsumerOp->Op == IR::OP_ADDSHIFT;
    const bool IsNZCV = ConsumerOp->Op == IR::OP_SUBSHIFTNZCV;
    const auto Shift = IsAdd  ? ConsumerOp->C<IR::IROp_AddShift>()->Shift :
                       IsNZCV ? ConsumerOp->C<IR::IROp_SubShiftNZCV>()->Shift :
                                ConsumerOp->C<IR::IROp_SubShift>()->Shift;
    const uint8_t ShiftAmount = IsAdd  ? ConsumerOp->C<IR::IROp_AddShift>()->ShiftAmount :
                                IsNZCV ? ConsumerOp->C<IR::IROp_SubShiftNZCV>()->ShiftAmount :
                                         ConsumerOp->C<IR::IROp_SubShift>()->ShiftAmount;
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = IsNZCV ? ARMEmitter::Reg::zr : GetReg(ConsumerNode);
    if (Src1IsConst) {
      if (C != 0) {
        return false;
      }
      if (Emit) {
        if (IsNZCV) {
          cmp(EmitSize, ARMEmitter::Reg::zr, Other, ConvertIRShiftType(Shift), ShiftAmount);
        } else if (!IsAdd) {
          sub(EmitSize, Dst, ARMEmitter::Reg::zr, Other, ConvertIRShiftType(Shift), ShiftAmount);
        } else if (ShiftAmount == 0U) {
          EmitMovOrNop(Dst, Other);
        } else {
          switch (Shift) {
          case IR::ShiftType::LSL: lsl(EmitSize, Dst, Other, ShiftAmount); break;
          case IR::ShiftType::LSR: lsr(EmitSize, Dst, Other, ShiftAmount); break;
          case IR::ShiftType::ASR: asr(EmitSize, Dst, Other, ShiftAmount); break;
          case IR::ShiftType::ROR: ror(EmitSize, Dst, Other, ShiftAmount); break;
          default: FEX_UNREACHABLE;
          }
        }
      }
      return true;
    }
    const uint64_t Eff = ApplyIRShiftConst(C, Shift, ShiftAmount, Bits);
    const uint64_t NegEff = (0ULL - Eff) & Mask;
    if (Eff == 0) {
      if (Emit) {
        IsNZCV ? cmp(EmitSize, Other, 0) : EmitMovOrNop(Dst, Other);
      }
      return true;
    }
    if (ARMEmitter::IsImmAddSub(Eff)) {
      if (Emit) {
        IsNZCV ? cmp(EmitSize, Other, Eff) : (IsAdd ? add(EmitSize, Dst, Other, Eff) : sub(EmitSize, Dst, Other, Eff));
      }
      return true;
    }
    if (NegEff != 0 && ARMEmitter::IsImmAddSub(NegEff) && (!IsNZCV || !HostSupportsAPFLG || (NegEff & 0xFU) == 0)) {
      if (Emit) {
        IsNZCV ? cmn(EmitSize, Other, NegEff) : (IsAdd ? sub(EmitSize, Dst, Other, NegEff) : add(EmitSize, Dst, Other, NegEff));
      }
      return true;
    }
    return false;
  }

  case IR::OP_SUBEXTNZCV: {
    const auto* Op = ConsumerOp->C<IR::IROp_SubExtNZCV>();
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(Op->Src1, Op->Src2, Src1IsConst, Other)) {
      return false;
    }
    if (Src1IsConst) {
      // ARM64 SUBS (extended register) encodes Rn=31 as SP, not ZR.
      return false;
    }
    uint64_t Eff = 0;
    switch (Op->ExtendSize) {
    case IR::OpSize::i8Bit:
      Eff = Op->Signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(ConstVal))) : (ConstVal & 0xFFULL);
      break;
    case IR::OpSize::i16Bit:
      Eff = Op->Signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(ConstVal))) : (ConstVal & 0xFFFFULL);
      break;
    case IR::OpSize::i32Bit:
      Eff = Op->Signed ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(ConstVal))) : (ConstVal & 0xFFFF'FFFFULL);
      break;
    default: return false;
    }
    Eff &= Mask;
    const uint64_t NegEff = (0ULL - Eff) & Mask;
    if (ARMEmitter::IsImmAddSub(Eff)) {
      if (Emit) {
        cmp(EmitSize, Other, Eff);
      }
      return true;
    }
    if (NegEff != 0 && ARMEmitter::IsImmAddSub(NegEff) && (!HostSupportsAPFLG || (NegEff & 0xFU) == 0)) {
      if (Emit) {
        cmn(EmitSize, Other, NegEff);
      }
      return true;
    }
    return false;
  }

  case IR::OP_ANDSHIFT:
  case IR::OP_XORSHIFT:
  case IR::OP_XORNSHIFT:
  case IR::OP_ORLSHL:
  case IR::OP_ORLSHR: {
    const bool IsOr = ConsumerOp->Op == IR::OP_ORLSHL || ConsumerOp->Op == IR::OP_ORLSHR;
    const bool IsAnd = ConsumerOp->Op == IR::OP_ANDSHIFT;
    const bool IsXorn = ConsumerOp->Op == IR::OP_XORNSHIFT;
    const auto Shift = ConsumerOp->Op == IR::OP_ORLSHL   ? IR::ShiftType::LSL :
                       ConsumerOp->Op == IR::OP_ORLSHR   ? IR::ShiftType::LSR :
                       ConsumerOp->Op == IR::OP_ANDSHIFT ? ConsumerOp->C<IR::IROp_AndShift>()->Shift :
                       ConsumerOp->Op == IR::OP_XORSHIFT ? ConsumerOp->C<IR::IROp_XorShift>()->Shift :
                                                           ConsumerOp->C<IR::IROp_XornShift>()->Shift;
    const uint8_t ShiftAmount = ConsumerOp->Op == IR::OP_ORLSHL   ? ConsumerOp->C<IR::IROp_Orlshl>()->BitShift :
                                ConsumerOp->Op == IR::OP_ORLSHR   ? ConsumerOp->C<IR::IROp_Orlshr>()->BitShift :
                                ConsumerOp->Op == IR::OP_ANDSHIFT ? ConsumerOp->C<IR::IROp_AndShift>()->ShiftAmount :
                                ConsumerOp->Op == IR::OP_XORSHIFT ? ConsumerOp->C<IR::IROp_XorShift>()->ShiftAmount :
                                                                    ConsumerOp->C<IR::IROp_XornShift>()->ShiftAmount;
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);
    if (Src1IsConst) {
      if (C != 0) {
        return false;
      }
      if (Emit) {
        if (IsAnd) {
          mov(EmitSize, Dst, ARMEmitter::Reg::zr);
        } else if (IsXorn) {
          orn(EmitSize, Dst, ARMEmitter::Reg::zr, Other, ConvertIRShiftType(Shift), ShiftAmount);
        } else if (ShiftAmount == 0U) {
          EmitMovOrNop(Dst, Other);
        } else {
          switch (Shift) {
          case IR::ShiftType::LSL: lsl(EmitSize, Dst, Other, ShiftAmount); break;
          case IR::ShiftType::LSR: lsr(EmitSize, Dst, Other, ShiftAmount); break;
          case IR::ShiftType::ASR: asr(EmitSize, Dst, Other, ShiftAmount); break;
          case IR::ShiftType::ROR: ror(EmitSize, Dst, Other, ShiftAmount); break;
          default: FEX_UNREACHABLE;
          }
        }
      }
      return true;
    }
    uint64_t Eff = ApplyIRShiftConst(C, Shift, ShiftAmount, Bits);
    if (IsXorn) {
      Eff = (~Eff) & Mask;
    }
    if (Eff == 0) {
      if (IsAnd) {
        if (Emit) {
          mov(EmitSize, Dst, ARMEmitter::Reg::zr);
        }
      } else {
        EmitMovOrNop(Dst, Other);
      }
      return true;
    }
    if (Eff == Mask) {
      if (IsOr) {
        return false;
      }
      if (IsAnd) {
        EmitMovOrNop(Dst, Other);
      } else if (Emit) {
        mvn(EmitSize, Dst, Other);
      }
      return true;
    }
    if (!ARMEmitter::Emitter::IsImmLogical(Eff, Bits)) {
      return false;
    }
    if (Emit) {
      if (IsAnd) {
        and_(EmitSize, Dst, Other, Eff);
      } else if (IsOr) {
        orr(EmitSize, Dst, Other, Eff);
      } else {
        eor(EmitSize, Dst, Other, Eff);
      }
    }
    return true;
  }

  case IR::OP_CONDADDNZCV:
  case IR::OP_CONDSUBNZCV: {
    const bool IsSub = ConsumerOp->Op == IR::OP_CONDSUBNZCV;
    const auto Src1Wrap = ConsumerOp->Args[0];
    const auto Src2Wrap = ConsumerOp->Args[1];
    const auto Flags = static_cast<ARMEmitter::StatusFlags>(
      IsSub ? ConsumerOp->C<IR::IROp_CondSubNZCV>()->FalseNZCV : ConsumerOp->C<IR::IROp_CondAddNZCV>()->FalseNZCV);
    const auto Cond = MapCC(IsSub ? ConsumerOp->C<IR::IROp_CondSubNZCV>()->Cond : ConsumerOp->C<IR::IROp_CondAddNZCV>()->Cond);
    const bool Src1IsConst = !IsInlineConstant(Src1Wrap) && IR::PhysicalRegister(Src1Wrap) == ConstReg;
    const bool Src2IsConst = !IsInlineConstant(Src2Wrap) && IR::PhysicalRegister(Src2Wrap) == ConstReg;
    if (!Src1IsConst && !Src2IsConst) {
      return false;
    }
    if (Src1IsConst && Src2IsConst) {
      if (C != 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 2)) {
        return false;
      }
      if (Emit) {
        IsSub ? ccmp(EmitSize, ARMEmitter::Reg::zr, 0, Flags, Cond) : ccmn(EmitSize, ARMEmitter::Reg::zr, 0, Flags, Cond);
      }
      return true;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Src1IsConst) {
      if (C != 0) {
        return false;
      }
      if (Emit) {
        uint64_t InlineConst {};
        if (IsInlineConstant(Src2Wrap, &InlineConst)) {
          IsSub ? ccmp(EmitSize, ARMEmitter::Reg::zr, InlineConst, Flags, Cond) : ccmn(EmitSize, ARMEmitter::Reg::zr, InlineConst, Flags, Cond);
        } else {
          IsSub ? ccmp(EmitSize, ARMEmitter::Reg::zr, GetReg(Src2Wrap), Flags, Cond) :
                  ccmn(EmitSize, ARMEmitter::Reg::zr, GetReg(Src2Wrap), Flags, Cond);
        }
      }
      return true;
    }
    if (C <= 31ULL) {
      if (Emit) {
        const auto Src1 = GetZeroableReg(Src1Wrap);
        IsSub ? ccmp(EmitSize, Src1, C, Flags, Cond) : ccmn(EmitSize, Src1, C, Flags, Cond);
      }
      return true;
    }
    if (NegC >= 1ULL && NegC <= 31ULL && (!HostSupportsAPFLG || (NegC & 0xFU) == 0)) {
      if (Emit) {
        const auto Src1 = GetZeroableReg(Src1Wrap);
        IsSub ? ccmn(EmitSize, Src1, NegC, Flags, Cond) : ccmp(EmitSize, Src1, NegC, Flags, Cond);
      }
      return true;
    }
    return false;
  }

  case IR::OP_NZCVSELECTINCREMENT: {
    const auto* Op = ConsumerOp->C<IR::IROp_NZCVSelectIncrement>();
    const bool TrueIsConst = !IsInlineConstant(Op->TrueVal) && IR::PhysicalRegister(Op->TrueVal) == ConstReg;
    const bool FalseIsConst = !IsInlineConstant(Op->FalseVal) && IR::PhysicalRegister(Op->FalseVal) == ConstReg;
    if (!TrueIsConst && !FalseIsConst) {
      return false;
    }
    const uint32_t Uses = (TrueIsConst ? 1U : 0U) + (FalseIsConst ? 1U : 0U);
    if (C != 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, Uses)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);
    const auto Cond = MapCC(Op->Cond);
    if (Emit) {
      if (TrueIsConst && (FalseIsConst || GetZeroableReg(Op->FalseVal) == ARMEmitter::Reg::zr)) {
        cset(EmitSize, Dst, InvertCondition(Cond));
      } else if (TrueIsConst) {
        csinc(EmitSize, Dst, ARMEmitter::Reg::zr, GetReg(Op->FalseVal), Cond);
      } else {
        csinc(EmitSize, Dst, GetReg(Op->TrueVal), ARMEmitter::Reg::zr, Cond);
      }
    }
    return true;
  }

  case IR::OP_PDEP:
  case IR::OP_PEXT: {
    if (CTX->HostFeatures.SupportsSVEBitPerm) {
      return false;
    }
    const bool IsPDep = ConsumerOp->Op == IR::OP_PDEP;
    const auto InputWrap = ConsumerOp->Args[0];
    const auto MaskWrap = ConsumerOp->Args[1];
    if (IsInlineConstant(MaskWrap) || IR::PhysicalRegister(MaskWrap) != ConstReg || IsInlineConstant(InputWrap) ||
        IR::PhysicalRegister(InputWrap) == ConstReg || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      if (IsPDep) {
        EmitConstMaskPDep(*this, EmitSize, GetReg(ConsumerNode), GetReg(InputWrap), C, CTX->HostFeatures.SupportsPMULL_128Bit);
      } else {
        EmitConstMaskPExt(*this, EmitSize, GetReg(ConsumerNode), GetReg(InputWrap), C);
      }
    }
    return true;
  }

  case IR::OP_OR:
  case IR::OP_AND:
  case IR::OP_XOR:
  case IR::OP_ANDN:
  case IR::OP_ANDWITHFLAGS:
  case IR::OP_ANDNWITHFLAGS: {
    const bool IsAndn = ConsumerOp->Op == IR::OP_ANDN || ConsumerOp->Op == IR::OP_ANDNWITHFLAGS;
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);

    if (IsAndn && Src1IsConst) {
      if (C == 0) {
        if (Emit) {
          ConsumerOp->Op == IR::OP_ANDNWITHFLAGS ? ands(EmitSize, Dst, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr) :
                                                   mov(EmitSize, Dst, ARMEmitter::Reg::zr);
        }
        return true;
      }
      if (C == Mask && ConsumerOp->Op == IR::OP_ANDN) {
        if (Emit) {
          mvn(EmitSize, Dst, Other);
        }
        return true;
      }
      return false;
    }

    const uint64_t Eff = IsAndn ? ((~C) & Mask) : C;
    const bool IsFlags = ConsumerOp->Op == IR::OP_ANDWITHFLAGS || ConsumerOp->Op == IR::OP_ANDNWITHFLAGS;
    if (Eff != 0 && Eff != Mask && !ARMEmitter::Emitter::IsImmLogical(Eff, Bits)) {
      return false;
    }

    if (ConsumerOp->Op == IR::OP_OR) {
      if (Eff == 0) {
        EmitMovOrNop(Dst, Other);
      } else if (Eff == Mask) {
        // Keep all-ones Or unfused: replacing mov #-1 + orr with mov dst, #-1 drops the source
        // dependency and can introduce back-to-back WAW overwrites on preceding register moves.
        return false;
      } else if (Emit) {
        orr(EmitSize, Dst, Other, Eff);
      }
      return true;
    }
    if (ConsumerOp->Op == IR::OP_XOR) {
      if (Eff == 0) {
        EmitMovOrNop(Dst, Other);
      } else if (Emit) {
        Eff == Mask ? mvn(EmitSize, Dst, Other) : eor(EmitSize, Dst, Other, Eff);
      }
      return true;
    }
    if (!IsFlags) {
      if (Eff == Mask) {
        EmitMovOrNop(Dst, Other);
      } else if (Emit) {
        Eff == 0 ? mov(EmitSize, Dst, ARMEmitter::Reg::zr) : and_(EmitSize, Dst, Other, Eff);
      }
      return true;
    }

    if (Eff == Mask) {
      // Keep all-ones flag-setting logical ops unfused rather than folding into self-source ands.
      return false;
    }

    if (Emit) {
      if (ConsumerOp->Op == IR::OP_ANDWITHFLAGS && OpSize < IR::OpSize::i32Bit) {
        const unsigned NarrowBits = IR::OpSizeAsBits(OpSize);
        const uint64_t NarrowMask = (1ULL << NarrowBits) - 1ULL;
        if (Eff == 0) {
          ands(ARMEmitter::Size::i32Bit, Dst, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr);
        } else if ((Eff & ~NarrowMask) == 0 && (Eff & (1ULL << (NarrowBits - 1U))) == 0) {
          ands(ARMEmitter::Size::i32Bit, Dst, Other, Eff);
        } else if (HostSupportsAPFLG && (Eff & ~NarrowMask) == 0) {
          // Upper bits above NarrowBits are masked to 0 by Eff: ANDS computes exact Z/PF/AF=0/C=0/V=0,
          // then RMIF inserts the narrow sign bit into N without clobbering PF/AF.
          ands(ARMEmitter::Size::i32Bit, Dst, Other, Eff);
          rmif(Dst.X(), NarrowBits - 4U, 1 << 3 /* Nzcv */);
        } else {
          and_(ARMEmitter::Size::i32Bit, Dst, Other, Eff);
          if (HostSupportsAPFLG) {
            APFLGTestNarrow(OpSize, Dst);
          } else {
            cmn(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, Dst, ARMEmitter::ShiftType::LSL, 32 - NarrowBits);
          }
        }
      } else if (Eff == 0) {
        ands(EmitSize, Dst, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr);
      } else {
        ands(EmitSize, Dst, Other, Eff);
      }
    }
    return true;
  }

  case IR::OP_TESTNZ:
  case IR::OP_TESTZ: {
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }

    if (OpSize >= IR::OpSize::i32Bit) {
      if (C != 0 && C != Mask && !ARMEmitter::Emitter::IsImmLogical(C, Bits)) {
        return false;
      }
      if (Emit) {
        if (C == 0) {
          tst(EmitSize, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr);
        } else if (C == Mask) {
          tst(EmitSize, Other, Other);
        } else {
          tst(EmitSize, Other, C);
        }
      }
      return true;
    }

    const unsigned NarrowBits = IR::OpSizeAsBits(OpSize);
    const uint64_t NarrowMask = (1ULL << NarrowBits) - 1ULL;
    const uint64_t MaskedC = ConstVal & NarrowMask;
    if (MaskedC != 0 && MaskedC != NarrowMask && !ARMEmitter::Emitter::IsImmLogical(MaskedC, 32)) {
      return false;
    }
    if (Emit) {
      if (MaskedC == 0) {
        tst(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr);
      } else if (ConsumerOp->Op == IR::OP_TESTZ || (MaskedC & (1ULL << (NarrowBits - 1U))) == 0) {
        tst(ARMEmitter::Size::i32Bit, Other, MaskedC);
      } else if (HostSupportsAPFLG) {
        // MaskedC has bit (NarrowBits - 1) set and all bits above NarrowMask clear, so TST sets
        // exact Z/PF/AF=0/C=0/V=0 directly on Other and RMIF pulls bit (NarrowBits - 1) from Other.
        tst(ARMEmitter::Size::i32Bit, Other, MaskedC);
        rmif(Other.X(), NarrowBits - 4U, 1 << 3 /* Nzcv */);
      } else {
        auto TestReg = Other;
        if (MaskedC != NarrowMask) {
          and_(ARMEmitter::Size::i32Bit, TMP1, Other, MaskedC);
          TestReg = TMP1;
        }
        cmn(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, TestReg, ARMEmitter::ShiftType::LSL, 32 - NarrowBits);
      }
    }
    return true;
  }

  case IR::OP_MUL:
  case IR::OP_UMUL: {
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);
    if (C == 0) {
      if (Emit) {
        mov(EmitSize, Dst, ARMEmitter::Reg::zr);
      }
      return true;
    }
    if (C == 1) {
      EmitMovOrNop(Dst, Other);
      return true;
    }
    if (C == Mask) {
      if (Emit) {
        neg(EmitSize, Dst, Other);
      }
      return true;
    }
    if (std::has_single_bit(C)) {
      if (Emit) {
        lsl(EmitSize, Dst, Other, static_cast<unsigned>(std::countr_zero(C)));
      }
      return true;
    }
    // Keep 2^k±1 and -(2^k) unfused: ARM64 shifted-register add/sub/neg cracks into 2 ALU uops
    // and contends for integer ALU/shifter ports instead of using dedicated integer MUL pipes.
    return false;
  }

  case IR::OP_UMULL:
  case IR::OP_SMULL: {
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(ConsumerOp->Args[0], ConsumerOp->Args[1], Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);
    const uint32_t C32 = static_cast<uint32_t>(ConstVal);
    if (C32 == 0) {
      if (Emit) {
        mov(ARMEmitter::Size::i64Bit, Dst, ARMEmitter::Reg::zr);
      }
      return true;
    }
    if (C32 == 1) {
      if (Emit) {
        ConsumerOp->Op == IR::OP_UMULL ? mov(ARMEmitter::Size::i32Bit, Dst, Other) : sxtw(Dst.X(), Other.W());
      }
      return true;
    }
    if (std::has_single_bit(C32)) {
      const unsigned Shift = static_cast<unsigned>(std::countr_zero(C32));
      if (ConsumerOp->Op == IR::OP_UMULL || Shift < 31U) {
        if (Emit) {
          ConsumerOp->Op == IR::OP_UMULL ? ubfiz(ARMEmitter::Size::i64Bit, Dst, Other, Shift, 32) :
                                           sbfiz(ARMEmitter::Size::i64Bit, Dst, Other, Shift, 32);
        }
        return true;
      }
    }
    return false;
  }

  case IR::OP_MULADD:
  case IR::OP_MULSUB: {
    const bool IsSub = ConsumerOp->Op == IR::OP_MULSUB;
    const auto Src1Wrap = ConsumerOp->Args[0];
    const auto Src2Wrap = ConsumerOp->Args[1];
    const auto AccWrap = ConsumerOp->Args[2];
    const bool Src1IsConst = !IsInlineConstant(Src1Wrap) && IR::PhysicalRegister(Src1Wrap) == ConstReg;
    const bool Src2IsConst = !IsInlineConstant(Src2Wrap) && IR::PhysicalRegister(Src2Wrap) == ConstReg;
    const bool AccIsConst = !IsInlineConstant(AccWrap) && IR::PhysicalRegister(AccWrap) == ConstReg;
    const auto Dst = GetReg(ConsumerNode);

    if (AccIsConst && !Src1IsConst && !Src2IsConst) {
      if (C != 0 || IsInlineConstant(Src1Wrap) || IsInlineConstant(Src2Wrap) || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
        return false;
      }
      if (Emit) {
        IsSub ? msub(EmitSize, Dst, GetReg(Src1Wrap), GetReg(Src2Wrap), ARMEmitter::Reg::zr) :
                mul(EmitSize, Dst, GetReg(Src1Wrap), GetReg(Src2Wrap));
      }
      return true;
    }

    if (AccIsConst || Src1IsConst == Src2IsConst) {
      return false;
    }
    const auto OtherWrap = Src1IsConst ? Src2Wrap : Src1Wrap;
    if (IsInlineConstant(OtherWrap) || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    const auto Other = GetReg(OtherWrap);
    const auto AccReg = GetZeroableReg(AccWrap);

    if (C == 0) {
      if (AccReg == ARMEmitter::Reg::zr) {
        if (Emit) {
          mov(EmitSize, Dst, ARMEmitter::Reg::zr);
        }
      } else {
        EmitMovOrNop(Dst, AccReg);
      }
      return true;
    }

    const bool IsPosPow2 = std::has_single_bit(C);
    const bool IsNegPow2 = !IsPosPow2 && std::has_single_bit(NegC);
    if (!IsPosPow2 && !IsNegPow2 && C != Mask) {
      return false;
    }
    const bool EffectiveSub = IsSub ^ (!IsPosPow2);
    const unsigned Shift = C == Mask ? 0U : static_cast<unsigned>(std::countr_zero(IsPosPow2 ? C : NegC));
    if (AccReg == ARMEmitter::Reg::zr && EffectiveSub && Shift > 0U) {
      return false;
    }
    if (Emit) {
      if (EffectiveSub) {
        sub(EmitSize, Dst, AccReg, Other, ARMEmitter::ShiftType::LSL, Shift);
      } else if (AccReg == ARMEmitter::Reg::zr) {
        Shift == 0U ? EmitMovOrNop(Dst, Other) : lsl(EmitSize, Dst, Other, Shift);
      } else {
        add(EmitSize, Dst, AccReg, Other, ARMEmitter::ShiftType::LSL, Shift);
      }
    }
    return true;
  }

  case IR::OP_BFI:
  case IR::OP_BFXIL: {
    const bool IsBfxil = ConsumerOp->Op == IR::OP_BFXIL;
    const auto DestWrap = IsBfxil ? ConsumerOp->C<IR::IROp_Bfxil>()->Dest : ConsumerOp->C<IR::IROp_Bfi>()->Dest;
    const auto SrcWrap = IsBfxil ? ConsumerOp->C<IR::IROp_Bfxil>()->Src : ConsumerOp->C<IR::IROp_Bfi>()->Src;
    const uint8_t OpLsb = IsBfxil ? ConsumerOp->C<IR::IROp_Bfxil>()->lsb : ConsumerOp->C<IR::IROp_Bfi>()->lsb;
    const uint8_t Width = IsBfxil ? ConsumerOp->C<IR::IROp_Bfxil>()->Width : ConsumerOp->C<IR::IROp_Bfi>()->Width;
    const bool DestIsConst = !IsInlineConstant(DestWrap) && IR::PhysicalRegister(DestWrap) == ConstReg;
    const bool SrcIsConst = !IsInlineConstant(SrcWrap) && IR::PhysicalRegister(SrcWrap) == ConstReg;
    if (DestIsConst == SrcIsConst || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }

    const unsigned DstLsb = IsBfxil ? 0U : OpLsb;
    const uint64_t FieldMask = Width == 64U ? ~0ULL : ((1ULL << Width) - 1ULL);
    const uint64_t InsertMask = (FieldMask << DstLsb) & Mask;
    const uint64_t ClearMask = (~InsertMask) & Mask;
    const auto Dst = GetReg(ConsumerNode);

    if (DestIsConst) {
      if (IsInlineConstant(SrcWrap)) {
        return false;
      }
      const auto Src = GetReg(SrcWrap);
      const uint64_t KeptConst = C & ClearMask;
      if (KeptConst == 0) {
        if (Width == Bits) {
          EmitMovOrNop(Dst, Src);
        } else if (Emit) {
          IsBfxil ? ubfx(EmitSize, Dst, Src, OpLsb, Width) : ubfiz(EmitSize, Dst, Src, OpLsb, Width);
        }
        return true;
      }
      // When the kept constant bits cost fewer instructions (or fusing eliminates the unfused move/shuffle),
      // materialize KeptConst directly instead of the full dead ConstVal.
      const bool DstIsConstReg = IR::PhysicalRegister(ConsumerNode) == ConstReg;
      const unsigned UnfusedCost = CountLoadConstInsns(ConstVal, 64U) + (DstIsConstReg ? 1U : (Dst != Src ? 2U : 3U));
      const unsigned KeptInsns = CountLoadConstInsns(KeptConst, Bits);
      const unsigned FusedCost = KeptInsns + (Dst != Src ? 1U : 2U);
      if (FusedCost < UnfusedCost && (OpSize >= IR::OpSize::i32Bit || IsBfxil || Dst != Src)) {
        if (Emit) {
          if (Dst != Src) {
            LoadConstant(EmitSize, Dst, KeptConst);
            IsBfxil ? bfxil(EmitSize, Dst, Src, OpLsb, Width) : bfi(EmitSize, Dst, Src, OpLsb, Width);
          } else {
            LoadConstant(EmitSize, TMP1, KeptConst);
            IsBfxil ? bfxil(EmitSize, TMP1, Src, OpLsb, Width) : bfi(EmitSize, TMP1, Src, OpLsb, Width);
            mov(ARMEmitter::Size::i64Bit, Dst, TMP1.R());
          }
        }
        return true;
      }
      return false;
    }

    if (IsInlineConstant(DestWrap)) {
      return false;
    }
    const auto SrcDst = GetReg(DestWrap);
    const uint64_t FieldVal = (IsBfxil ? (ConstVal >> OpLsb) : ConstVal) & FieldMask;
    if (Width == Bits || FieldVal == 0 || FieldVal == FieldMask || (Width == 16U && (DstLsb & 15U) == 0U)) {
      if (Emit) {
        if (Width == Bits) {
          LoadConstant(EmitSize, Dst, FieldVal);
        } else if (FieldVal == 0) {
          and_(EmitSize, Dst, SrcDst, ClearMask);
        } else if (FieldVal == FieldMask) {
          orr(EmitSize, Dst, SrcDst, InsertMask);
        } else {
          if (Dst != SrcDst) {
            mov(ARMEmitter::Size::i64Bit, Dst, SrcDst);
          }
          movk(EmitSize, Dst, static_cast<uint16_t>(FieldVal), DstLsb);
        }
      }
      return true;
    }
    const uint64_t ShiftedField = (FieldVal << DstLsb) & Mask;
    const bool DstIsConstReg = IR::PhysicalRegister(ConsumerNode) == ConstReg;
    if (DstIsConstReg && (OpSize >= IR::OpSize::i32Bit || IsBfxil)) {
      // Unfused Dst == Src hits the 3-insn TMP1 shuffle (4+ insns total).
      if (ARMEmitter::Emitter::IsImmLogical(ClearMask, Bits) && ARMEmitter::Emitter::IsImmLogical(ShiftedField, Bits)) {
        if (Emit) {
          and_(EmitSize, Dst, SrcDst, ClearMask);
          orr(EmitSize, Dst, Dst, ShiftedField);
        }
        return true;
      }
      const unsigned UnfusedCost = CountLoadConstInsns(ConstVal, 64U) + 3U;
      const unsigned FusedCost = CountLoadConstInsns(FieldVal, Bits) + 2U;
      if (FusedCost < UnfusedCost) {
        if (Emit) {
          LoadConstant(EmitSize, TMP1, FieldVal);
          mov(ARMEmitter::Size::i64Bit, Dst, SrcDst);
          bfi(EmitSize, Dst, TMP1.R(), DstLsb, Width);
        }
        return true;
      }
    } else if (!DstIsConstReg && CountLoadConstInsns(FieldVal, Bits) < CountLoadConstInsns(ConstVal, 64U)) {
      if (Emit) {
        LoadConstant(EmitSize, TMP1, FieldVal);
        if (Dst != SrcDst) {
          mov(ARMEmitter::Size::i64Bit, Dst, SrcDst);
        }
        bfi(EmitSize, Dst, TMP1.R(), DstLsb, Width);
      }
      return true;
    }
    return false;
  }

  case IR::OP_SELECT:
  case IR::OP_NZCVSELECT: {
    const bool IsSelect = ConsumerOp->Op == IR::OP_SELECT;
    const auto* SelectOp = IsSelect ? ConsumerOp->C<IR::IROp_Select>() : nullptr;
    if (IsSelect && IsGPR(SelectOp->Cmp1) && IR::PhysicalRegister(SelectOp->Cmp1) == ConstReg) {
      return false;
    }

    const auto TrueWrap = IsSelect ? SelectOp->TrueVal : ConsumerOp->C<IR::IROp_NZCVSelect>()->TrueVal;
    const auto FalseWrap = IsSelect ? SelectOp->FalseVal : ConsumerOp->C<IR::IROp_NZCVSelect>()->FalseVal;
    const auto Cond = IsSelect ? SelectOp->Cond : ConsumerOp->C<IR::IROp_NZCVSelect>()->Cond;

    uint64_t Cmp2Inline {}, ConstTrue {}, ConstFalse {};
    const bool Cmp2IsInline = IsSelect && IsGPR(SelectOp->Cmp1) && IsInlineConstant(SelectOp->Cmp2, &Cmp2Inline);
    const bool Cmp2IsConst = IsSelect && IsGPR(SelectOp->Cmp1) && !Cmp2IsInline && IR::PhysicalRegister(SelectOp->Cmp2) == ConstReg;
    const bool IsConstTrue = IsInlineConstant(TrueWrap, &ConstTrue);
    const bool IsConstFalse = IsInlineConstant(FalseWrap, &ConstFalse);
    const bool TrueIsConst = !IsConstTrue && IR::PhysicalRegister(TrueWrap) == ConstReg;
    const bool FalseIsConst = !IsConstFalse && IR::PhysicalRegister(FalseWrap) == ConstReg;
    const uint32_t Uses = (Cmp2IsConst ? 1U : 0U) + (TrueIsConst ? 1U : 0U) + (FalseIsConst ? 1U : 0U);
    if (Uses == 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, Uses)) {
      return false;
    }

    const auto Dst = GetReg(ConsumerNode);
    const auto cc = MapCC(Cond);

    if (TrueIsConst && FalseIsConst) {
      if (Emit) {
        LoadConstant(EmitSize, Dst, C);
      }
      return true;
    }

    if (IsSelect && CTX->HostFeatures.SupportsCSSC && IsGPR(SelectOp->Cmp1) && SelectOp->CompareSize == OpSize &&
        (OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit)) {
      const auto Cmp1 = GetReg(SelectOp->Cmp1);
      const bool ArmMatchTrue =
        !IsConstTrue && !TrueIsConst && GetReg(TrueWrap) == Cmp1 && (FalseIsConst || (IsConstFalse && (ConstFalse & Mask) == C));
      const bool ArmMatchFalse =
        !IsConstFalse && !FalseIsConst && GetReg(FalseWrap) == Cmp1 && (TrueIsConst || (IsConstTrue && (ConstTrue & Mask) == C));
      const bool Cmp2Match = Cmp2IsConst || (Cmp2IsInline && (Cmp2Inline & Mask) == C);
      if (Cmp2Match && (ArmMatchTrue || ArmMatchFalse) && TryEmitCSSCSelectImm(EmitSize, Dst, Cmp1, Cond, C, /*Direct=*/ArmMatchTrue, Emit)) {
        return true;
      }
    }

    const auto CompareEmitSize = (IsSelect && SelectOp->CompareSize == IR::OpSize::i64Bit) ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
    const uint64_t CmpMask = CompareEmitSize == ARMEmitter::Size::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;
    const uint64_t CmpC = ConstVal & CmpMask;
    const uint64_t CmpNegC = (0ULL - CmpC) & CmpMask;
    const bool CmpUsePos = Cmp2IsConst && ARMEmitter::IsImmAddSub(CmpC);
    const bool CmpUseNeg = Cmp2IsConst && !CmpUsePos && CmpNegC != 0 && ARMEmitter::IsImmAddSub(CmpNegC);
    if (Cmp2IsConst && !CmpUsePos && !CmpUseNeg) {
      return false;
    }

    auto EmitCmpIfSelect = [&] {
      if (!IsSelect) {
        return;
      }
      if (Cmp2IsConst) {
        CmpUsePos ? cmp(CompareEmitSize, GetReg(SelectOp->Cmp1), CmpC) : cmn(CompareEmitSize, GetReg(SelectOp->Cmp1), CmpNegC);
      } else {
        EmitSelectCompare(SelectOp);
      }
    };

    const bool ArmUsesConst = TrueIsConst || FalseIsConst;
    if (ArmUsesConst && (TrueIsConst ? IsConstFalse : IsConstTrue)) {
      const uint64_t OtherVal = (TrueIsConst ? ConstFalse : ConstTrue) & Mask;
      const bool EqualArms = C == OtherVal;
      const bool IsCSetOrCSetM = (OtherVal == 0 && (C == 1 || C == Mask)) || (C == 0 && (OtherVal == 1 || OtherVal == Mask));
      if (!EqualArms && !IsCSetOrCSetM && !Cmp2IsConst) {
        return false;
      }
      const uint64_t ct = TrueIsConst ? C : OtherVal;
      const uint64_t cf = FalseIsConst ? C : OtherVal;
      if (!TryEmitSelectConstPair(EmitSize, Dst, cc, ct, cf, /*Emit=*/false)) {
        return false;
      }
      if (Emit) {
        if (!EqualArms) {
          EmitCmpIfSelect();
        }
        (void)TryEmitSelectConstPair(EmitSize, Dst, cc, ct, cf, /*Emit=*/true);
      }
      return true;
    }

    if (ArmUsesConst && C != 0 && C != 1 && C != Mask) {
      return false;
    }

    if (Emit) {
      EmitCmpIfSelect();
      if (ArmUsesConst) {
        const auto OtherReg = GetReg(TrueIsConst ? FalseWrap : TrueWrap);
        const auto EffCC = TrueIsConst ? InvertCondition(cc) : cc;
        if (C == 0) {
          csel(EmitSize, Dst, OtherReg, ARMEmitter::Reg::zr, EffCC);
        } else if (C == 1) {
          csinc(EmitSize, Dst, OtherReg, ARMEmitter::Reg::zr, EffCC);
        } else {
          csinv(EmitSize, Dst, OtherReg, ARMEmitter::Reg::zr, EffCC);
        }
      } else {
        EmitSelectFromNZCV(EmitSize, Dst, cc, TrueWrap, FalseWrap);
      }
    }
    return true;
  }

  case IR::OP_LSHL:
  case IR::OP_LSHR:
  case IR::OP_ROR:
  case IR::OP_ASHR: {
    const bool IsAshr = ConsumerOp->Op == IR::OP_ASHR;
    const auto Src1Wrap = ConsumerOp->Args[0];
    const auto Src2Wrap = ConsumerOp->Args[1];
    const bool Src1IsConst = !IsInlineConstant(Src1Wrap) && IR::PhysicalRegister(Src1Wrap) == ConstReg;
    const bool Src2IsConst = !IsInlineConstant(Src2Wrap) && IR::PhysicalRegister(Src2Wrap) == ConstReg;
    if (Src1IsConst == Src2IsConst || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);
    if (Src2IsConst) {
      if (IsInlineConstant(Src1Wrap)) {
        return false;
      }
      const auto Src1 = GetReg(Src1Wrap);
      if (IsAshr && OpSize < IR::OpSize::i32Bit) {
        if (Emit) {
          const unsigned NarrowBits = IR::OpSizeAsBits(OpSize);
          const unsigned Shift = static_cast<unsigned>(ConstVal) & 31U;
          if (Shift == 0U) {
            ubfx(EmitSize, Dst, Src1, 0, NarrowBits);
          } else if (Shift < NarrowBits) {
            sbfx(EmitSize, Dst, Src1, Shift, NarrowBits - Shift);
            ubfx(EmitSize, Dst, Dst, 0, NarrowBits);
          } else {
            sbfx(EmitSize, Dst, Src1, NarrowBits - 1U, 1);
            ubfx(EmitSize, Dst, Dst, 0, NarrowBits);
          }
        }
        return true;
      }
      const unsigned Shift = static_cast<unsigned>(ConstVal) & (Bits - 1U);
      if (Emit) {
        if (Shift == 0U) {
          EmitMovOrNop(Dst, Src1);
        } else if (ConsumerOp->Op == IR::OP_LSHL) {
          lsl(EmitSize, Dst, Src1, Shift);
        } else if (ConsumerOp->Op == IR::OP_LSHR) {
          lsr(EmitSize, Dst, Src1, Shift);
        } else if (ConsumerOp->Op == IR::OP_ROR) {
          ror(EmitSize, Dst, Src1, Shift);
        } else {
          asr(EmitSize, Dst, Src1, Shift);
        }
      }
      return true;
    }
    // Src1 is dead constant 0: shift/rotate of 0 is always 0.
    const uint64_t WidthMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(OpSize)) - 1ULL);
    if ((ConstVal & WidthMask) != 0ULL || IsInlineConstant(Src2Wrap)) {
      return false;
    }
    if (Emit) {
      mov(EmitSize, Dst, ARMEmitter::Reg::zr);
    }
    return true;
  }

  case IR::OP_ORNROR: {
    const auto* Op = ConsumerOp->C<IR::IROp_Ornror>();
    bool Src1IsConst = false;
    ARMEmitter::Register Other = ARMEmitter::Reg::zr;
    if (!MatchBinaryOther(Op->Src1, Op->Src2, Src1IsConst, Other)) {
      return false;
    }
    const auto Dst = GetReg(ConsumerNode);
    if (Src1IsConst) {
      if (C == 0) {
        if (Emit) {
          orn(EmitSize, Dst, ARMEmitter::Reg::zr, Other, ARMEmitter::ShiftType::ROR, Op->BitShift);
        }
        return true;
      }
      if (C == Mask) {
        if (Emit) {
          LoadConstant(EmitSize, Dst, Mask);
        }
        return true;
      }
      return false;
    }
    const unsigned Shift = Op->BitShift & (Bits - 1U);
    const uint64_t Eff = Shift == 0U ? C : (((C >> Shift) | (C << (Bits - Shift))) & Mask);
    const uint64_t InvEff = (~Eff) & Mask;
    if (InvEff == 0) {
      EmitMovOrNop(Dst, Other);
      return true;
    }
    if (InvEff == Mask) {
      if (Emit) {
        LoadConstant(EmitSize, Dst, Mask);
      }
      return true;
    }
    if (ARMEmitter::Emitter::IsImmLogical(InvEff, Bits)) {
      if (Emit) {
        orr(EmitSize, Dst, Other, InvEff);
      }
      return true;
    }
    return false;
  }

  case IR::OP_UDIV:
  case IR::OP_DIV: {
    if (OpSize < IR::OpSize::i32Bit) {
      return false;
    }
    const bool IsSigned = ConsumerOp->Op == IR::OP_DIV;
    const auto LowerWrap = ConsumerOp->Args[0];
    const auto UpperWrap = ConsumerOp->Args[1];
    const auto DivisorWrap = ConsumerOp->Args[2];
    if (!UpperWrap.IsInvalid() || IsInlineConstant(DivisorWrap) || IsInlineConstant(LowerWrap)) {
      return false;
    }
    if (IR::PhysicalRegister(DivisorWrap) != ConstReg || IR::PhysicalRegister(LowerWrap) == ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (C == 0 || !std::has_single_bit(C)) {
      return false;
    }
    const unsigned Shift = static_cast<unsigned>(std::countr_zero(C));
    if (IsSigned && Shift > Bits - 2U) {
      return false;
    }
    const auto Quotient = GetReg(ConsumerOp->Args[3]);
    const auto Remainder = GetReg(ConsumerOp->Args[4]);
    if (Quotient == Remainder) {
      return false;
    }
    const auto Lower = GetReg(LowerWrap);
    if (Emit) {
      if (Shift == 0U) {
        EmitMovOrNop(Quotient, Lower);
        mov(EmitSize, Remainder, ARMEmitter::Reg::zr);
      } else if (!IsSigned) {
        const uint64_t RemMask = C - 1ULL;
        if (Quotient == Lower) {
          and_(EmitSize, Remainder, Lower, RemMask);
          lsr(EmitSize, Quotient, Lower, Shift);
        } else {
          lsr(EmitSize, Quotient, Lower, Shift);
          and_(EmitSize, Remainder, Lower, RemMask);
        }
      } else {
        if (Shift == 1U) {
          add(EmitSize, TMP1, Lower, Lower, ARMEmitter::ShiftType::LSR, Bits - 1U);
        } else {
          asr(EmitSize, TMP1, Lower, Bits - 1U);
          add(EmitSize, TMP1, Lower, TMP1, ARMEmitter::ShiftType::LSR, Bits - Shift);
        }
        if (Quotient != Lower) {
          asr(EmitSize, Quotient, TMP1, Shift);
          sub(EmitSize, Remainder, Lower, Quotient, ARMEmitter::ShiftType::LSL, Shift);
        } else {
          asr(EmitSize, TMP1, TMP1, Shift);
          sub(EmitSize, Remainder, Lower, TMP1, ARMEmitter::ShiftType::LSL, Shift);
          mov(EmitSize, Quotient, TMP1);
        }
      }
    }
    return true;
  }

  case IR::OP_STOREREGISTER: {
    const auto Reg = IR::PhysicalRegister(ConsumerNode);
    if (Reg.AsRegClass() != IR::RegClass::GPRFixed) {
      return false;
    }
    const auto* Op = ConsumerOp->C<IR::IROp_StoreRegister>();
    if (IsInlineConstant(Op->Value) || IR::PhysicalRegister(Op->Value) != ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      LoadConstant(ARMEmitter::Size::i64Bit, GetReg(Reg), ConstVal);
    }
    return true;
  }

  case IR::OP_STOREPF:
  case IR::OP_STOREAF: {
    const auto ValWrap = ConsumerOp->Args[0];
    if (IsInlineConstant(ValWrap) || IR::PhysicalRegister(ValWrap) != ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      const auto Dst = StaticRegisters[StaticRegisters.size() - (ConsumerOp->Op == IR::OP_STOREPF ? 2 : 1)];
      LoadConstant(ARMEmitter::Size::i64Bit, Dst, ConstVal);
    }
    return true;
  }

  case IR::OP_PUSH: {
    const auto* Op = ConsumerOp->C<IR::IROp_Push>();
    const uint64_t WidthMask = Op->ValueSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(Op->ValueSize)) - 1ULL);
    if ((ConstVal & WidthMask) != 0ULL || IsInlineConstant(Op->Value) || IR::PhysicalRegister(Op->Value) != ConstReg ||
        IR::PhysicalRegister(Op->Addr) == ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      const auto ValueSize = IR::OpSizeToSize(Op->ValueSize);
      const auto AddrSrc = GetReg(Op->Addr);
      const auto Dst = GetReg(ConsumerNode);
      const auto AddrOpSize = OpSize == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
      if (Dst != AddrSrc) {
        mov(AddrOpSize, Dst, AddrSrc);
      }
      switch (ValueSize) {
      case 1: strb<ARMEmitter::IndexType::PRE>(ARMEmitter::Reg::zr.W(), Dst, -ValueSize); break;
      case 2: strh<ARMEmitter::IndexType::PRE>(ARMEmitter::Reg::zr.W(), Dst, -ValueSize); break;
      case 4: str<ARMEmitter::IndexType::PRE>(ARMEmitter::Reg::zr.W(), Dst, -ValueSize); break;
      case 8: str<ARMEmitter::IndexType::PRE>(ARMEmitter::Reg::zr.X(), Dst, -ValueSize); break;
      default: LOGMAN_MSG_A_FMT("Unhandled Push size: {}", ValueSize); break;
      }
    }
    return true;
  }

  case IR::OP_PUSHTWO: {
    const auto* Op = ConsumerOp->C<IR::IROp_PushTwo>();
    const uint64_t WidthMask = Op->ValueSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(Op->ValueSize)) - 1ULL);
    if ((ConstVal & WidthMask) != 0ULL || IR::PhysicalRegister(Op->Addr) == ConstReg) {
      return false;
    }
    const bool V1IsConst = !IsInlineConstant(Op->Value1) && IR::PhysicalRegister(Op->Value1) == ConstReg;
    const bool V2IsConst = !IsInlineConstant(Op->Value2) && IR::PhysicalRegister(Op->Value2) == ConstReg;
    const uint32_t Uses = (V1IsConst ? 1U : 0U) + (V2IsConst ? 1U : 0U);
    if (Uses == 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, Uses)) {
      return false;
    }
    if (Emit) {
      const auto ValueSize = IR::OpSizeToSize(Op->ValueSize);
      const auto Src1 = V1IsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Value1);
      const auto Src2 = V2IsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Value2);
      const auto Dst = GetReg(Op->Addr);
      switch (ValueSize) {
      case 4: stp<ARMEmitter::IndexType::PRE>(Src1.W(), Src2.W(), Dst, -2 * ValueSize); break;
      case 8: stp<ARMEmitter::IndexType::PRE>(Src1.X(), Src2.X(), Dst, -2 * ValueSize); break;
      default: LOGMAN_MSG_A_FMT("Unhandled PushTwo size: {}", ValueSize); break;
      }
    }
    return true;
  }

  case IR::OP_STOREMEM: {
    const auto* Op = ConsumerOp->C<IR::IROp_StoreMem>();
    if (Op->Class != IR::RegClass::GPR || OpSize > IR::OpSize::i64Bit) {
      return false;
    }
    const uint64_t WidthMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(OpSize)) - 1ULL);
    if ((ConstVal & WidthMask) != 0ULL || IsInlineConstant(Op->Value) || IR::PhysicalRegister(Op->Value) != ConstReg ||
        IR::PhysicalRegister(Op->Addr) == ConstReg) {
      return false;
    }
    if (!Op->Offset.IsInvalid() && !IsInlineConstant(Op->Offset) && IR::PhysicalRegister(Op->Offset) == ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      const auto MemSrc = GenerateMemOperand(OpSize, GetReg(Op->Addr), Op->Offset, Op->OffsetType, Op->OffsetScale);
      switch (OpSize) {
      case IR::OpSize::i8Bit: strb(ARMEmitter::Reg::zr, MemSrc); break;
      case IR::OpSize::i16Bit: strh(ARMEmitter::Reg::zr, MemSrc); break;
      case IR::OpSize::i32Bit: str(ARMEmitter::Reg::zr.W(), MemSrc); break;
      case IR::OpSize::i64Bit: str(ARMEmitter::Reg::zr.X(), MemSrc); break;
      default: LOGMAN_MSG_A_FMT("Unhandled StoreMem size: {}", OpSize); break;
      }
    }
    return true;
  }

  case IR::OP_STOREMEMTSO: {
    const auto* Op = ConsumerOp->C<IR::IROp_StoreMemTSO>();
    if (Op->Class != IR::RegClass::GPR || OpSize > IR::OpSize::i64Bit) {
      return false;
    }
    const uint64_t WidthMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(OpSize)) - 1ULL);
    if ((ConstVal & WidthMask) != 0ULL || IsInlineConstant(Op->Value) || IR::PhysicalRegister(Op->Value) != ConstReg ||
        IR::PhysicalRegister(Op->Addr) == ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      const auto MemReg = GetReg(Op->Addr);
      if (CTX->HostFeatures.SupportsTSOImm9) {
        uint64_t Offset = 0;
        if (!Op->Offset.IsInvalid()) {
          const bool IsInline = IsInlineConstant(Op->Offset, &Offset);
          LOGMAN_THROW_A_FMT(IsInline, "expected immediate");
        }
        if (OpSize == IR::OpSize::i8Bit) {
          stlurb(ARMEmitter::Reg::zr, MemReg, Offset);
        } else {
          nop();
          switch (OpSize) {
          case IR::OpSize::i16Bit: stlurh(ARMEmitter::Reg::zr, MemReg, Offset); break;
          case IR::OpSize::i32Bit: stlur(ARMEmitter::Reg::zr.W(), MemReg, Offset); break;
          case IR::OpSize::i64Bit: stlur(ARMEmitter::Reg::zr.X(), MemReg, Offset); break;
          default: LOGMAN_MSG_A_FMT("Unhandled StoreMemTSO size: {}", OpSize); break;
          }
        }
      } else {
        if (OpSize == IR::OpSize::i8Bit) {
          stlrb(ARMEmitter::Reg::zr, MemReg);
        } else {
          nop();
          switch (OpSize) {
          case IR::OpSize::i16Bit: stlrh(ARMEmitter::Reg::zr, MemReg); break;
          case IR::OpSize::i32Bit: stlr(ARMEmitter::Reg::zr.W(), MemReg); break;
          case IR::OpSize::i64Bit: stlr(ARMEmitter::Reg::zr.X(), MemReg); break;
          default: LOGMAN_MSG_A_FMT("Unhandled StoreMemTSO size: {}", OpSize); break;
          }
        }
      }
    }
    return true;
  }

  case IR::OP_STOREMEMPAIR: {
    const auto* Op = ConsumerOp->C<IR::IROp_StoreMemPair>();
    if (Op->Class != IR::RegClass::GPR || (OpSize != IR::OpSize::i32Bit && OpSize != IR::OpSize::i64Bit)) {
      return false;
    }
    if (C != 0 || IR::PhysicalRegister(Op->Addr) == ConstReg) {
      return false;
    }
    const bool V1IsConst = !IsInlineConstant(Op->Value1) && IR::PhysicalRegister(Op->Value1) == ConstReg;
    const bool V2IsConst = !IsInlineConstant(Op->Value2) && IR::PhysicalRegister(Op->Value2) == ConstReg;
    const uint32_t Uses = (V1IsConst ? 1U : 0U) + (V2IsConst ? 1U : 0U);
    if (Uses == 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, Uses)) {
      return false;
    }
    if (Emit) {
      const auto Src1 = V1IsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Value1);
      const auto Src2 = V2IsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Value2);
      const auto Addr = GetReg(Op->Addr);
      if (OpSize == IR::OpSize::i32Bit) {
        stp<ARMEmitter::IndexType::OFFSET>(Src1.W(), Src2.W(), Addr, Op->Offset);
      } else {
        stp<ARMEmitter::IndexType::OFFSET>(Src1.X(), Src2.X(), Addr, Op->Offset);
      }
    }
    return true;
  }

  case IR::OP_STORECONTEXT: {
    const auto* Op = ConsumerOp->C<IR::IROp_StoreContext>();
    if (Op->Class != IR::RegClass::GPR || OpSize > IR::OpSize::i64Bit) {
      return false;
    }
    const uint64_t WidthMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(OpSize)) - 1ULL);
    if ((ConstVal & WidthMask) != 0ULL || IsInlineConstant(Op->Value) || IR::PhysicalRegister(Op->Value) != ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      switch (OpSize) {
      case IR::OpSize::i8Bit: strb(ARMEmitter::Reg::zr, STATE, Op->Offset); break;
      case IR::OpSize::i16Bit: strh(ARMEmitter::Reg::zr, STATE, Op->Offset); break;
      case IR::OpSize::i32Bit: str(ARMEmitter::Reg::zr.W(), STATE, Op->Offset); break;
      case IR::OpSize::i64Bit: str(ARMEmitter::Reg::zr.X(), STATE, Op->Offset); break;
      default: LOGMAN_MSG_A_FMT("Unhandled StoreContext size: {}", OpSize); break;
      }
    }
    return true;
  }

  case IR::OP_STORECONTEXTPAIR: {
    const auto* Op = ConsumerOp->C<IR::IROp_StoreContextPair>();
    if (Op->Class != IR::RegClass::GPR || (OpSize != IR::OpSize::i32Bit && OpSize != IR::OpSize::i64Bit)) {
      return false;
    }
    if (C != 0) {
      return false;
    }
    const bool V1IsConst = !IsInlineConstant(Op->Value1) && IR::PhysicalRegister(Op->Value1) == ConstReg;
    const bool V2IsConst = !IsInlineConstant(Op->Value2) && IR::PhysicalRegister(Op->Value2) == ConstReg;
    const uint32_t Uses = (V1IsConst ? 1U : 0U) + (V2IsConst ? 1U : 0U);
    if (Uses == 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, Uses)) {
      return false;
    }
    if (Emit) {
      const auto Src1 = V1IsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Value1);
      const auto Src2 = V2IsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Value2);
      if (OpSize == IR::OpSize::i32Bit) {
        stp<ARMEmitter::IndexType::OFFSET>(Src1.W(), Src2.W(), STATE, Op->Offset);
      } else {
        stp<ARMEmitter::IndexType::OFFSET>(Src1.X(), Src2.X(), STATE, Op->Offset);
      }
    }
    return true;
  }

  case IR::OP_STORECONTEXTINDEXED: {
    const auto* Op = ConsumerOp->C<IR::IROp_StoreContextIndexed>();
    if (Op->Class != IR::RegClass::GPR || OpSize > IR::OpSize::i64Bit ||
        (Op->Stride != 1 && Op->Stride != 2 && Op->Stride != 4 && Op->Stride != 8)) {
      return false;
    }
    const uint64_t WidthMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(OpSize)) - 1ULL);
    if ((ConstVal & WidthMask) != 0ULL || IsInlineConstant(Op->Value) || IR::PhysicalRegister(Op->Value) != ConstReg ||
        IR::PhysicalRegister(Op->Index) == ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    if (Emit) {
      add(ARMEmitter::Size::i64Bit, TMP1, STATE, GetReg(Op->Index), ARMEmitter::ShiftType::LSL, FEXCore::ilog2(Op->Stride));
      switch (OpSize) {
      case IR::OpSize::i8Bit: strb(ARMEmitter::Reg::zr, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i16Bit: strh(ARMEmitter::Reg::zr, TMP1, Op->BaseOffset); break;
      case IR::OpSize::i32Bit: str(ARMEmitter::Reg::zr.W(), TMP1, Op->BaseOffset); break;
      case IR::OpSize::i64Bit: str(ARMEmitter::Reg::zr.X(), TMP1, Op->BaseOffset); break;
      default: LOGMAN_MSG_A_FMT("Unhandled StoreContextIndexed size: {}", OpSize); break;
      }
    }
    return true;
  }

  case IR::OP_ATOMICSWAP:
  case IR::OP_ATOMICFETCHADD:
  case IR::OP_ATOMICFETCHSUB:
  case IR::OP_ATOMICFETCHAND:
  case IR::OP_ATOMICFETCHCLR:
  case IR::OP_ATOMICFETCHOR:
  case IR::OP_ATOMICFETCHXOR: {
    const auto ValWrap = ConsumerOp->Args[0];
    const auto AddrWrap = ConsumerOp->Args[1];
    if (IsInlineConstant(ValWrap) || IR::PhysicalRegister(ValWrap) != ConstReg || IR::PhysicalRegister(AddrWrap) == ConstReg) {
      return false;
    }
    if (!IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, 1)) {
      return false;
    }
    const unsigned WidthBits = IR::OpSizeAsBits(OpSize);
    const uint64_t WidthMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << WidthBits) - 1ULL);
    const uint64_t Masked = ConstVal & WidthMask;
    const auto SubEmitSize = ConvertSubRegSize8(OpSize);
    const auto MemSrc = GetReg(AddrWrap);
    const auto Dst = GetReg(ConsumerNode);

    if (CTX->HostFeatures.SupportsAtomics) {
      if (ConsumerOp->Op == IR::OP_ATOMICFETCHSUB) {
        if (Masked == 0) {
          if (Emit) {
            ldaddal(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc);
          }
          return true;
        }
        const uint64_t NegMasked = (0ULL - Masked) & Mask;
        if (CountLoadConstInsns(NegMasked, Bits) <= CountLoadConstInsns(ConstVal, 64U)) {
          if (Emit) {
            LoadConstant(EmitSize, TMP2, NegMasked);
            ldaddal(SubEmitSize, TMP2, Dst, MemSrc);
          }
          return true;
        }
        return false;
      }
      if (ConsumerOp->Op == IR::OP_ATOMICFETCHAND) {
        if (Masked == WidthMask) {
          if (Emit) {
            ldclral(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc);
          }
          return true;
        }
        const uint64_t InvNarrow = (~Masked) & WidthMask;
        const uint64_t InvWide = (~Masked) & Mask;
        const uint64_t BestInv = CountLoadConstInsns(InvNarrow, Bits) <= CountLoadConstInsns(InvWide, Bits) ? InvNarrow : InvWide;
        if (CountLoadConstInsns(BestInv, Bits) <= CountLoadConstInsns(ConstVal, 64U)) {
          if (Emit) {
            LoadConstant(EmitSize, TMP2, BestInv);
            ldclral(SubEmitSize, TMP2, Dst, MemSrc);
          }
          return true;
        }
        return false;
      }
      if (Masked != 0) {
        return false;
      }
      if (Emit) {
        switch (ConsumerOp->Op) {
        case IR::OP_ATOMICSWAP: ldswpal(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc); break;
        case IR::OP_ATOMICFETCHADD: ldaddal(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc); break;
        case IR::OP_ATOMICFETCHCLR: ldclral(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc); break;
        case IR::OP_ATOMICFETCHOR: ldsetal(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc); break;
        case IR::OP_ATOMICFETCHXOR: ldeoral(SubEmitSize, ARMEmitter::Reg::zr, Dst, MemSrc); break;
        default: break;
        }
      }
      return true;
    }

    // LLSC immediate folding when !SupportsAtomics.
    enum class LLSCKind : uint8_t { None, StoreZero, StoreOld, AddImm, SubImm, AndImm, OrrImm, EorImm };
    LLSCKind Kind = LLSCKind::None;
    uint64_t ImmVal = 0;

    if (ConsumerOp->Op == IR::OP_ATOMICSWAP) {
      if (Masked == 0) {
        Kind = LLSCKind::StoreZero;
      }
    } else if (ConsumerOp->Op == IR::OP_ATOMICFETCHADD || ConsumerOp->Op == IR::OP_ATOMICFETCHSUB) {
      const bool IsSub = ConsumerOp->Op == IR::OP_ATOMICFETCHSUB;
      const uint64_t NegW = (0ULL - Masked) & WidthMask;
      if (Masked == 0) {
        Kind = LLSCKind::StoreOld;
      } else if (ARMEmitter::IsImmAddSub(Masked)) {
        Kind = IsSub ? LLSCKind::SubImm : LLSCKind::AddImm;
        ImmVal = Masked;
      } else if (ARMEmitter::IsImmAddSub(NegW)) {
        Kind = IsSub ? LLSCKind::AddImm : LLSCKind::SubImm;
        ImmVal = NegW;
      }
    } else if (ConsumerOp->Op == IR::OP_ATOMICFETCHAND || ConsumerOp->Op == IR::OP_ATOMICFETCHCLR) {
      const uint64_t KeepMask = ConsumerOp->Op == IR::OP_ATOMICFETCHAND ? Masked : ((~Masked) & WidthMask);
      if (KeepMask == 0) {
        Kind = LLSCKind::StoreZero;
      } else if (KeepMask == WidthMask) {
        Kind = LLSCKind::StoreOld;
      } else if (ARMEmitter::Emitter::IsImmLogical(KeepMask, Bits)) {
        Kind = LLSCKind::AndImm;
        ImmVal = KeepMask;
      } else if (WidthBits < Bits && ARMEmitter::Emitter::IsImmLogical(KeepMask | ((~WidthMask) & Mask), Bits)) {
        Kind = LLSCKind::AndImm;
        ImmVal = KeepMask | ((~WidthMask) & Mask);
      }
    } else if (ConsumerOp->Op == IR::OP_ATOMICFETCHOR) {
      if (Masked == 0) {
        Kind = LLSCKind::StoreOld;
      } else if (ARMEmitter::Emitter::IsImmLogical(Masked, Bits)) {
        Kind = LLSCKind::OrrImm;
        ImmVal = Masked;
      }
    } else if (ConsumerOp->Op == IR::OP_ATOMICFETCHXOR) {
      if (Masked == 0) {
        Kind = LLSCKind::StoreOld;
      } else if (ARMEmitter::Emitter::IsImmLogical(Masked, Bits)) {
        Kind = LLSCKind::EorImm;
        ImmVal = Masked;
      }
    }

    if (Kind == LLSCKind::None) {
      return false;
    }
    if (Emit) {
      auto LoadDst = (Dst != MemSrc) ? Dst : TMP2.R();
      ARMEmitter::BackwardLabel LoopTop;
      (void)Bind(&LoopTop);
      ldaxr(SubEmitSize, LoadDst, MemSrc);
      ARMEmitter::Register StoreReg = TMP3.R();
      switch (Kind) {
      case LLSCKind::StoreZero: StoreReg = ARMEmitter::Reg::zr; break;
      case LLSCKind::StoreOld: StoreReg = LoadDst; break;
      case LLSCKind::AddImm: add(EmitSize, TMP3, LoadDst, ImmVal); break;
      case LLSCKind::SubImm: sub(EmitSize, TMP3, LoadDst, ImmVal); break;
      case LLSCKind::AndImm: and_(EmitSize, TMP3, LoadDst, ImmVal); break;
      case LLSCKind::OrrImm: orr(EmitSize, TMP3, LoadDst, ImmVal); break;
      case LLSCKind::EorImm: eor(EmitSize, TMP3, LoadDst, ImmVal); break;
      default: break;
      }
      stlxr(SubEmitSize, TMP4, StoreReg, MemSrc);
      (void)cbnz(EmitSize, TMP4, &LoopTop);
      if (LoadDst != Dst) {
        mov(EmitSize, Dst, LoadDst);
      }
    }
    return true;
  }

  case IR::OP_CAS: {
    const auto* Op = ConsumerOp->C<IR::IROp_CAS>();
    const bool ExpIsConst = !IsInlineConstant(Op->Expected) && IR::PhysicalRegister(Op->Expected) == ConstReg;
    const bool DesIsConst = !IsInlineConstant(Op->Desired) && IR::PhysicalRegister(Op->Desired) == ConstReg;
    const bool AddrIsConst = !IsInlineConstant(Op->Addr) && IR::PhysicalRegister(Op->Addr) == ConstReg;
    const uint32_t Uses = (ExpIsConst ? 1U : 0U) + (DesIsConst ? 1U : 0U);
    if (AddrIsConst || Uses == 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, Uses)) {
      return false;
    }
    const uint64_t WidthMask = OpSize == IR::OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(OpSize)) - 1ULL);
    const uint64_t Masked = ConstVal & WidthMask;
    const auto SubEmitSize = ConvertSubRegSize8(OpSize);
    const auto MemSrc = GetReg(Op->Addr);
    const auto Dst = GetReg(ConsumerNode);

    if (CTX->HostFeatures.SupportsAtomics) {
      if (DesIsConst && !ExpIsConst) {
        if (Masked != 0 || Dst == MemSrc) {
          return false;
        }
        if (Emit) {
          const auto Expected = GetReg(Op->Expected);
          if (Dst == Expected) {
            casal(SubEmitSize, Dst, ARMEmitter::Reg::zr, MemSrc);
          } else {
            mov(ARMEmitter::Size::i64Bit, Dst, Expected);
            casal(SubEmitSize, Dst, ARMEmitter::Reg::zr, MemSrc);
          }
        }
        return true;
      }
      if (ExpIsConst && (!DesIsConst || Masked == 0)) {
        const auto Desired = DesIsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Desired);
        const bool SavesInsn =
          (Dst != GetReg(ConstNode)) || DesIsConst || (CountLoadConstInsns(Masked, Bits) < CountLoadConstInsns(ConstVal, 64U));
        if (Dst != MemSrc && Dst != Desired && SavesInsn && CountLoadConstInsns(Masked, Bits) <= CountLoadConstInsns(ConstVal, 64U)) {
          if (Emit) {
            LoadConstant(EmitSize, Dst, Masked);
            casal(SubEmitSize, Dst, Desired, MemSrc);
          }
          return true;
        }
      }
      return false;
    }

    // LLSC CAS immediate folding when !SupportsAtomics.
    const bool CanFuseExp = ExpIsConst && ARMEmitter::IsImmAddSub(Masked);
    const bool CanFuseDes = DesIsConst && Masked == 0;
    if ((ExpIsConst && !CanFuseExp) || (DesIsConst && !CanFuseDes)) {
      return false;
    }
    if (Emit) {
      const auto Desired = DesIsConst ? ARMEmitter::Reg::zr : GetZeroableReg(Op->Desired);
      const auto Expected = ExpIsConst ? ARMEmitter::Reg::zr : GetReg(Op->Expected);
      const bool DirectDst = Dst != MemSrc && (ExpIsConst || Dst != Expected) && (DesIsConst || Dst != Desired);
      const auto LoadDst = DirectDst ? Dst : TMP2.R();
      ARMEmitter::BackwardLabel LoopTop;
      ARMEmitter::ForwardLabel LoopNotExpected;
      ARMEmitter::ForwardLabel LoopExpected;
      (void)Bind(&LoopTop);
      ldaxr(SubEmitSize, LoadDst, MemSrc);
      if (ExpIsConst) {
        cmp(EmitSize, LoadDst, Masked);
      } else if (OpSize == IR::OpSize::i8Bit) {
        cmp(EmitSize, LoadDst, Expected, ARMEmitter::ExtendedType::UXTB, 0);
      } else if (OpSize == IR::OpSize::i16Bit) {
        cmp(EmitSize, LoadDst, Expected, ARMEmitter::ExtendedType::UXTH, 0);
      } else {
        cmp(EmitSize, LoadDst, Expected);
      }
      (void)b(ARMEmitter::Condition::CC_NE, &LoopNotExpected);
      stlxr(SubEmitSize, TMP3, Desired, MemSrc);
      (void)cbnz(EmitSize, TMP3, &LoopTop);
      if (LoadDst != Dst) {
        mov(EmitSize, Dst, LoadDst);
      }
      (void)b(&LoopExpected);
      (void)Bind(&LoopNotExpected);
      if (LoadDst != Dst) {
        mov(EmitSize, Dst, LoadDst);
      }
      clrex();
      (void)Bind(&LoopExpected);
    }
    return true;
  }

  case IR::OP_SETROUNDINGMODE: {
    const auto* Op = ConsumerOp->C<IR::IROp_SetRoundingMode>();
    if (!Op->SetDAZ) {
      return false;
    }
    const bool RMIsConst = !IsInlineConstant(Op->RoundMode) && IR::PhysicalRegister(Op->RoundMode) == ConstReg;
    const bool MXCSRIsConst = !Op->MXCSR.IsInvalid() && !IsInlineConstant(Op->MXCSR) && IR::PhysicalRegister(Op->MXCSR) == ConstReg;
    const uint32_t Uses = (RMIsConst ? 1U : 0U) + (MXCSRIsConst ? 1U : 0U);
    if (Uses == 0 || !IsRegDeadAfter(ConstNode, ConsumerNode, ConstReg, Uses)) {
      return false;
    }
    if (Emit) {
      auto& Stub = AddOpStub(&Arm64JITCore::EmitSetRoundingModeStub, ConsumerOp, ConsumerNode);
      uint64_t InlineRM = 0;
      const bool HasRMConst = RMIsConst || IsInlineConstant(Op->RoundMode, &InlineRM);
      const uint64_t ConstRM = RMIsConst ? ConstVal : InlineRM;

      if (HasRMConst) {
        mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
        if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
          const uint32_t ArmBits = static_cast<uint32_t>((ConstRM & 4ULL) | ((ConstRM & 1ULL) << 1) | ((ConstRM >> 1) & 1ULL));
          if (ArmBits == 0) {
            and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 7U << 22);
          } else if (ArmBits == 5) {
            eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, 4U << 22);
            eor(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 22);
            and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
          } else {
            eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, static_cast<uint64_t>(ArmBits) << 22);
            and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
          }
        } else {
          if ((ConstRM & 4ULL) != 0) {
            eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, 1U << 24);
            and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 24);
          } else {
            and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 1U << 24);
          }
        }
      } else {
        auto Src = GetReg(Op->RoundMode);
        if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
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
        uint64_t InlineMXCSR = 0;
        const bool HasMXCSRConst = MXCSRIsConst || IsInlineConstant(Op->MXCSR, &InlineMXCSR);
        const uint64_t ConstMXCSR = MXCSRIsConst ? ConstVal : InlineMXCSR;
        if (HasMXCSRConst) {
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
      cbnz_OrRestart(ARMEmitter::Size::i32Bit, TMP3, &Stub.ColdLabel);
      BindOrRestart(&Stub.ResumeLabel);
    }
    return true;
  }

  default: return false;
  }
}

bool Arm64JITCore::IsConstantFusedWithNext(IR::Ref ConstNode) {
  if (!ConstNode || ConstNode->Header.Next.IsInvalid()) {
    return false;
  }
  const auto* ConstOp = IR->GetOp<IR::IROp_Header>(ConstNode);
  if (ConstOp->Op != IR::OP_CONSTANT || ConstOp->C<IR::IROp_Constant>()->Pad != IR::ConstPad::NoPad) {
    return false;
  }

  IR::Ref NextNode = IR->GetNode(ConstNode->Header.Next);
  const auto* NextOp = IR->GetOp<IR::IROp_Header>(NextNode);

  if (NextOp->Op == IR::OP_CONSTANT && !NextNode->Header.Next.IsInvalid() &&
      TryFuseSelectTwoConst(ConstNode, NextNode, IR->GetNode(NextNode->Header.Next), /*Emit=*/false)) {
    return true;
  }
  if ((NextOp->Op == IR::OP_SELECT || NextOp->Op == IR::OP_NZCVSELECT) && !ConstNode->Header.Previous.IsInvalid() &&
      TryFuseSelectTwoConst(IR->GetNode(ConstNode->Header.Previous), ConstNode, NextNode, /*Emit=*/false)) {
    return true;
  }

  return TryFuseDeadConstantALUOp(ConstNode, NextNode, /*Emit=*/false) || TryFuseDeadConstantConversionOp(ConstNode, NextNode, /*Emit=*/false);
}

#define DEF_BINOP_WITH_CONSTANT(FEXOp, VarOp, ConstOp)                                                                             \
  DEF_OP(FEXOp) {                                                                                                                  \
    if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) { \
      return;                                                                                                                      \
    }                                                                                                                              \
    auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                         \
                                                                                                                                   \
    uint64_t Const;                                                                                                                \
    if (IsInlineConstant(Op->Src2, &Const)) {                                                                                      \
      ConstOp(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src1), Const);                                                           \
    } else {                                                                                                                       \
      VarOp(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetReg(Op->Src2));                                          \
    }                                                                                                                              \
  }

#define DEF_SHIFTOP_WITH_CONSTANT(FEXOp, VarOp, ConstOp)                                                                           \
  DEF_OP(FEXOp) {                                                                                                                  \
    if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) { \
      return;                                                                                                                      \
    }                                                                                                                              \
    auto Op = IROp->C<IR::IROp_##FEXOp>();                                                                                         \
    const auto EmitSize = ConvertSize(IROp);                                                                                       \
    const auto Dst = GetReg(Node);                                                                                                 \
                                                                                                                                   \
    uint64_t Const;                                                                                                                \
    if (IsInlineConstant(Op->Src2, &Const)) {                                                                                      \
      const auto Src1 = GetReg(Op->Src1);                                                                                          \
      if ((static_cast<uint32_t>(Const) & (ARMEmitter::RegSizeInBits(EmitSize) - 1U)) == 0U) {                                     \
        if (EmitSize != ARMEmitter::Size::i64Bit || Dst != Src1) {                                                                 \
          mov(EmitSize, Dst, Src1);                                                                                                \
        }                                                                                                                          \
      } else {                                                                                                                     \
        ConstOp(EmitSize, Dst, Src1, Const);                                                                                       \
      }                                                                                                                            \
    } else {                                                                                                                       \
      VarOp(EmitSize, Dst, GetZeroableReg(Op->Src1), GetReg(Op->Src2));                                                            \
    }                                                                                                                              \
  }

DEF_BINOP_WITH_CONSTANT(Add, add, add)
DEF_OP(Sub) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Sub>();

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (IsInlineConstant(Op->Src1)) {
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported when both Sub sources are inline constants");
      sub(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), ARMEmitter::Reg::zr);
    } else {
      sub(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src1), Const);
    }
  } else {
    sub(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetReg(Op->Src2));
  }
}
DEF_BINOP_WITH_CONSTANT(AddWithFlags, adds, adds)
DEF_OP(SubWithFlags) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SubWithFlags>();

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (IsInlineConstant(Op->Src1)) {
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported when both SubWithFlags sources are inline constants");
      subs(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), ARMEmitter::Reg::zr);
    } else {
      subs(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src1), Const);
    }
  } else {
    subs(ConvertSize(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetReg(Op->Src2));
  }
}
DEF_BINOP_WITH_CONSTANT(Or, orr, orr)
DEF_BINOP_WITH_CONSTANT(And, and_, and_)
DEF_BINOP_WITH_CONSTANT(Andn, bic, bic)
DEF_BINOP_WITH_CONSTANT(AndnWithFlags, bics, bics)
DEF_BINOP_WITH_CONSTANT(Xor, eor, eor)
DEF_SHIFTOP_WITH_CONSTANT(Lshl, lslv, lsl)
DEF_SHIFTOP_WITH_CONSTANT(Lshr, lsrv, lsr)
DEF_SHIFTOP_WITH_CONSTANT(Ror, rorv, ror)

DEF_OP(Constant) {
  if (std::exchange(ZeroWrittenBySub, nullptr) == Node) {
    return;
  }
  if (IsConstantFusedWithNext(Node)) {
    return;
  }

  auto Op = IROp->C<IR::IROp_Constant>();
  auto Dst = GetReg(Node);

  const auto PadType = [Pad = Op->Pad]() {
    switch (Pad) {
    case IR::ConstPad::NoPad: return CPU::Arm64Emitter::PadType::NOPAD;
    case IR::ConstPad::DoPad: return CPU::Arm64Emitter::PadType::DOPAD;
    default: return CPU::Arm64Emitter::PadType::AUTOPAD;
    }
  }();
  LoadConstant(ARMEmitter::Size::i64Bit, Dst, Op->Constant, PadType, Op->MaxBytes);
}

DEF_OP(EntrypointOffset) {
  auto Op = IROp->C<IR::IROp_EntrypointOffset>();

  auto Constant = Entry + Op->Offset;
  uint64_t Mask = ~0ULL;
  const auto OpSize = IROp->Size;
  if (OpSize == IR::OpSize::i32Bit) {
    Mask = 0xFFFF'FFFFULL;
  }

  InsertGuestRIPMove(GetReg(Node), Constant & Mask);
}

DEF_OP(PatchableGuestData) {
  auto Op = IROp->C<IR::IROp_PatchableGuestData>();
  InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE, GetReg(Node), Op->Value, Op->SiteAddress, (uint8_t)Op->SiteSize);
}

DEF_OP(PatchableGuestRIP) {
  auto Op = IROp->C<IR::IROp_PatchableGuestRIP>();
  InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE, GetReg(Node), Op->Value, Op->SiteAddress, (uint8_t)Op->SiteSize);
}

DEF_OP(PatchableGuestCRC) {
  auto Op = IROp->C<IR::IROp_PatchableGuestRIP>();
  InsertGuestPatchableMove(RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE, GetReg(Node), Op->Value, Op->SiteAddress, (uint8_t)Op->SiteSize);
}

DEF_OP(CycleCounter) {
  auto Op = IROp->C<IR::IROp_CycleCounter>();
  if (CTX->HostFeatures.SupportsECV && Op->SelfSynchronizingLoads) {
    // CNTVCTSS_EL0 is "self-synchronizing", which means loads can't speculate past this instruction.
    // Stores still aren't synchronized although.
    mrs(GetReg(Node), ARMEmitter::SystemRegister::CNTVCTSS_EL0);
  } else {
    if (Op->SelfSynchronizingLoads) {
      // If ECV isn't supported then an ISB must be emitted to synchronize all instructions and loads before the cycle read.
      isb();
    }
    mrs(GetReg(Node), ARMEmitter::SystemRegister::CNTVCT_EL0);
  }
}

DEF_OP(AddShift) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AddShift>();

  add(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

void Arm64JITCore::APFLGFixNarrowCompare(bool IsAdd, ARMEmitter::Register Src1, ARMEmitter::Register Src2) {
  mrs(TMP2, ARMEmitter::SystemRegister::NZCV);
  if (IsAdd) {
    cmn(ARMEmitter::Size::i32Bit, Src1, Src2);
  } else {
    cmp(ARMEmitter::Size::i32Bit, Src1, Src2);
  }
  rmif(TMP2, 28, 0xf /* NZCV */);
}

void Arm64JITCore::APFLGTestNarrow(IR::OpSize OpSize, ARMEmitter::Register Src) {
  const unsigned Bits = IR::OpSizeAsBits(OpSize);
  // TST of the low bits: Z, PF and AF=0 are right, C=V=0, N is clear.
  tst(ARMEmitter::Size::i32Bit, Src, (1u << Bits) - 1);
  // N = sign bit of the narrow value.
  rmif(Src.X(), Bits - 4, 1 << 3 /* Nzcv */);
}

DEF_OP(AddNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AddNZCV>();

  const auto EmitSize = ConvertSize(IROp);
  auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    LOGMAN_THROW_A_FMT(IROp->Size >= IR::OpSize::i32Bit, "Constant not allowed here");
    cmn(EmitSize, Src1, Const);
  } else if (IROp->Size < IR::OpSize::i32Bit) {
    unsigned Shift = 32 - IR::OpSizeAsBits(IROp->Size);

    // Under APFLG, Flags.cpp emits a separate APFLGFromCompare so RFCE can
    // eliminate it when PF/AF are dead.
    lsl(ARMEmitter::Size::i32Bit, TMP1, Src1, Shift);
    cmn(EmitSize, TMP1, GetReg(Op->Src2), ARMEmitter::ShiftType::LSL, Shift);
  } else {
    cmn(EmitSize, Src1, GetReg(Op->Src2));
  }
}

DEF_OP(AdcNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AdcNZCV>();

  adcs(ConvertSize48(IROp), ARMEmitter::Reg::zr, GetReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(AdcWithFlags) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AdcWithFlags>();

  adcs(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(AdcZeroWithFlags) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AdcZeroWithFlags>();
  auto Size = ConvertSize48(IROp);

  cset(Size, TMP1, ARMEmitter::Condition::CC_CC);
  adds(Size, GetReg(Node), GetReg(Op->Src1), TMP1);
}

DEF_OP(AdcZero) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AdcZero>();
  auto Size = ConvertSize48(IROp);

  cinc(Size, GetReg(Node), GetReg(Op->Src1), ARMEmitter::Condition::CC_CC);
}

DEF_OP(Adc) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Adc>();

  adc(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(SbbWithFlags) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SbbWithFlags>();

  sbcs(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(SbbNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SbbNZCV>();

  sbcs(ConvertSize48(IROp), ARMEmitter::Reg::zr, GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(Sbb) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Sbb>();

  sbc(ConvertSize48(IROp), GetReg(Node), GetZeroableReg(Op->Src1), GetZeroableReg(Op->Src2));
}

DEF_OP(TestNZ) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_TestNZ>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  auto Src1 = GetReg(Op->Src1);

  // Shift the sign bit into place, clearing out the garbage in upper bits.
  // Adding zero does an effective test, setting NZ according to the result and
  // zeroing CV.
  if (IROp->Size < IR::OpSize::i32Bit) {
    // Cheaper to and+cmn than to lsl+lsl+tst, so do the and ourselves if
    // needed.
    if (Op->Src1 != Op->Src2) {
      if (IsInlineConstant(Op->Src2, &Const)) {
        const unsigned NarrowBits = IR::OpSizeAsBits(IROp->Size);
        const uint64_t NarrowMask = (1ULL << NarrowBits) - 1ULL;
        const uint64_t MaskedC = Const & NarrowMask;
        if (MaskedC == 0) {
          tst(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr);
          return;
        }
        if ((MaskedC & (1ULL << (NarrowBits - 1U))) == 0 && ARMEmitter::Emitter::IsImmLogical(MaskedC, 32)) {
          tst(ARMEmitter::Size::i32Bit, Src1, MaskedC);
          return;
        }
        if (HostSupportsAPFLG && ARMEmitter::Emitter::IsImmLogical(MaskedC, 32)) {
          tst(ARMEmitter::Size::i32Bit, Src1, MaskedC);
          rmif(Src1.X(), NarrowBits - 4U, 1 << 3 /* Nzcv */);
          return;
        }
        if (MaskedC != NarrowMask) {
          and_(EmitSize, TMP1, Src1, Const);
          Src1 = TMP1;
        }
      } else {
        auto Src2 = GetReg(Op->Src2);
        if (Src1 != Src2) {
          and_(EmitSize, TMP1, Src1, Src2);
          Src1 = TMP1;
        }
      }
    }

    if (HostSupportsAPFLG) {
      APFLGTestNarrow(IROp->Size, Src1);
    } else {
      unsigned Shift = 32 - IR::OpSizeAsBits(IROp->Size);
      cmn(EmitSize, ARMEmitter::Reg::zr, Src1, ARMEmitter::ShiftType::LSL, Shift);
    }
  } else {
    if (IsInlineConstant(Op->Src2, &Const)) {
      tst(EmitSize, Src1, Const);
    } else {
      const auto Src2 = GetReg(Op->Src2);
      tst(EmitSize, Src1, Src2);
    }
  }
}

DEF_OP(TestZ) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_TestZ>();
  LOGMAN_THROW_A_FMT(IROp->Size < IR::OpSize::i32Bit, "TestNZ used at higher sizes");
  const auto EmitSize = ARMEmitter::Size::i32Bit;

  uint64_t Const;
  uint64_t Mask = IROp->Size == IR::OpSize::i64Bit ? ~0ULL : ((1ull << IR::OpSizeAsBits(IROp->Size)) - 1);
  auto Src1 = GetReg(Op->Src1);

  if (IsInlineConstant(Op->Src2, &Const)) {
    // We can promote 8/16-bit tests to 32-bit since the constant is masked.
    LOGMAN_THROW_A_FMT(!(Const & ~Mask), "constant is already masked");
    tst(EmitSize, Src1, Const);
  } else {
    const auto Src2 = GetReg(Op->Src2);
    if (Src1 == Src2) {
      tst(EmitSize, Src1 /* Src2 */, Mask);
    } else {
      // If either operand was just materialized as a constant with all bits above Mask zero,
      // (Src1 & Src2) already has zero upper bits and needs no separate masking step.
      bool UpperZero = false;
      if (!Node->Header.Previous.IsInvalid()) {
        IR::Ref PrevNode = IR->GetNode(Node->Header.Previous);
        const auto* PrevOp = IR->GetOp<IR::IROp_Header>(PrevNode);
        if (PrevOp->Op == IR::OP_CONSTANT) {
          const auto* PrevConst = PrevOp->C<IR::IROp_Constant>();
          const auto PrevReg = IR::PhysicalRegister(PrevNode);
          if (PrevConst->Pad == IR::ConstPad::NoPad && (PrevReg == IR::PhysicalRegister(Op->Src1) || PrevReg == IR::PhysicalRegister(Op->Src2)) &&
              (static_cast<uint32_t>(PrevConst->Constant) & ~Mask) == 0) {
            UpperZero = true;
          }
        }
      }
      if (UpperZero) {
        tst(EmitSize, Src1, Src2);
      } else {
        and_(EmitSize, TMP1, Src1, Src2);
        tst(EmitSize, TMP1, Mask);
      }
    }
  }
}

DEF_OP(SubShift) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SubShift>();

  sub(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(SubShiftNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SubShiftNZCV>();

  cmp(ConvertSize48(IROp), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(SubExtNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SubExtNZCV>();

  ARMEmitter::ExtendedType Ext {};
  switch (Op->ExtendSize) {
  case IR::OpSize::i8Bit: Ext = Op->Signed ? ARMEmitter::ExtendedType::SXTB : ARMEmitter::ExtendedType::UXTB; break;
  case IR::OpSize::i16Bit: Ext = Op->Signed ? ARMEmitter::ExtendedType::SXTH : ARMEmitter::ExtendedType::UXTH; break;
  case IR::OpSize::i32Bit: Ext = Op->Signed ? ARMEmitter::ExtendedType::SXTW : ARMEmitter::ExtendedType::UXTW; break;
  default: FEX_UNREACHABLE;
  }

  cmp(ConvertSize48(IROp), GetReg(Op->Src1), GetReg(Op->Src2), Ext);
}

DEF_OP(SubNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SubNZCV>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (IsInlineConstant(Op->Src1)) {
      LOGMAN_THROW_A_FMT(OpSize >= IR::OpSize::i32Bit, "Constant not allowed here");
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported when both SubNZCV sources are inline constants");

      // `xor reg, reg` with live flags: the zero for reg follows, so write it here too.
      auto Dst = ARMEmitter::Reg::zr;
      if (!Node->Header.Next.IsInvalid()) {
        const auto NextNode = IR->GetNode(Node->Header.Next);
        const auto NextOp = IR->GetOp<IR::IROp_Header>(NextNode);
        if (NextOp->Op == IR::OP_CONSTANT) {
          const auto Zero = NextOp->C<IR::IROp_Constant>();
          if (Zero->Constant == 0 && Zero->Pad == IR::ConstPad::NoPad && !IsConstantFusedWithNext(NextNode)) {
            ZeroWrittenBySub = NextNode;
            Dst = GetReg(NextNode);
          }
        }
      }
      subs(EmitSize, Dst, GetZeroableReg(Op->Src1), ARMEmitter::Reg::zr);
    } else if (OpSize < IR::OpSize::i32Bit) {
      LOGMAN_THROW_A_FMT(Const == 0, "Only zero inline constant supported for narrow SubNZCV");
      lsl(ARMEmitter::Size::i32Bit, TMP1, GetReg(Op->Src1), 32 - IR::OpSizeAsBits(OpSize));
      cmp(EmitSize, TMP1, 0);
    } else {
      cmp(EmitSize, GetReg(Op->Src1), Const);
    }
  } else {
    unsigned Shift = OpSize < IR::OpSize::i32Bit ? (32 - IR::OpSizeAsBits(OpSize)) : 0;
    ARMEmitter::Register ShiftedSrc1 = GetZeroableReg(Op->Src1);

    // Shift to fix flags for <32-bit ops.
    // Any shift of zero is still zero so optimize out silly zero shifts.
    if (OpSize < IR::OpSize::i32Bit && ShiftedSrc1 != ARMEmitter::Reg::zr) {
      lsl(ARMEmitter::Size::i32Bit, TMP1, ShiftedSrc1, Shift);
      ShiftedSrc1 = TMP1;
    }

    if (OpSize < IR::OpSize::i32Bit) {
      // Under APFLG, Flags.cpp emits a separate APFLGFromCompare so RFCE can
      // eliminate it when PF/AF are dead or when SubNZCV is promoted to 32-bit.
      cmp(EmitSize, ShiftedSrc1, GetReg(Op->Src2), ARMEmitter::ShiftType::LSL, Shift);
    } else {
      cmp(EmitSize, ShiftedSrc1, GetReg(Op->Src2));
    }
  }
}

DEF_OP(CmpPairZ) {
  auto Op = IROp->C<IR::IROp_CmpPairZ>();
  const auto EmitSize = ConvertSize(IROp);

  const bool PreserveNCV = (Op->PreserveMask & 0x1U) != 0;
  const bool PreservePA = HostSupportsAPFLG && ((Op->PreserveMask & 0x2U) != 0);

  if (!PreserveNCV && !PreservePA) {
    // Only Z is live afterwards; skip saving/restoring N/C/V (and APFLG P/A).
    cmp(EmitSize, GetReg(Op->Src1Lo), GetReg(Op->Src2Lo));
    ccmp(EmitSize, GetReg(Op->Src1Hi), GetReg(Op->Src2Hi), ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_EQ);
    return;
  }

  // Save NZCV
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);

  // Compare, setting Z and clobbering NzCV (plus APFLG PF/AF).
  cmp(EmitSize, GetReg(Op->Src1Lo), GetReg(Op->Src2Lo));
  ccmp(EmitSize, GetReg(Op->Src1Hi), GetReg(Op->Src2Hi), ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_EQ);

  // Restore NzCV via single-instruction RMIF whenever APFLG PF/AF are dead
  // (or absent). Only take the serializing MSR path when non-FlagM or when
  // APFLG bits 26/27 must be preserved.
  if (CTX->HostFeatures.SupportsFlagM && !PreservePA) {
    rmif(TMP1, 28, 0xb /* NzCV */);
  } else {
    cset(ARMEmitter::Size::i32Bit, TMP2, ARMEmitter::Condition::CC_EQ);
    bfi(ARMEmitter::Size::i32Bit, TMP1, TMP2, 30 /* lsb: Z */, 1);
    msr(ARMEmitter::SystemRegister::NZCV, TMP1);
  }
}

DEF_OP(CarryInvert) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsFlagM, "Unsupported flagm op");
  cfinv();
}

DEF_OP(RmifNZCV) {
  auto Op = IROp->C<IR::IROp_RmifNZCV>();
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsFlagM, "Unsupported flagm op");

  rmif(GetZeroableReg(Op->Src).X(), Op->Rotate, Op->Mask);
}

DEF_OP(SetSmallNZV) {
  auto Op = IROp->C<IR::IROp_SetSmallNZV>();
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsFlagM, "Unsupported flagm op");

  const auto OpSize = IROp->Size;
  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i8Bit || OpSize == IR::OpSize::i16Bit, "Unsupported {} size: {}", __func__, OpSize);

  if (OpSize == IR::OpSize::i8Bit) {
    setf8(GetReg(Op->Src).W());
  } else {
    setf16(GetReg(Op->Src).W());
  }
}

DEF_OP(AXFlag) {
  if (CTX->HostFeatures.SupportsFlagM2) {
    axflag();
  } else {
    // AXFLAG is defined in the Arm spec as
    //
    //   gt: nzCv -> nzCv
    //   lt: Nzcv -> nzcv  <==>  1 + 0
    //   eq: nZCv -> nZCv  <==>  1 + (~0)
    //   un: nzCV -> nZcv  <==>  0 + 0
    //
    // For the latter 3 cases, we therefore get the right NZCV by adding V_inv
    // to (eq ? ~0 : 0). The remaining case is forced with ccmn.
    auto V_inv = GetReg(IROp->Args[0]);
    csetm(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Condition::CC_EQ);
    ccmn(ARMEmitter::Size::i64Bit, V_inv, TMP1, ARMEmitter::StatusFlags {0x2} /* nzCv */, ARMEmitter::Condition::CC_LE);
  }
}

DEF_OP(Parity) {
  auto Op = IROp->C<IR::IROp_Parity>();
  auto Raw = GetReg(Op->Raw);
  auto Dest = GetReg(Node);

  if (CTX->HostFeatures.SupportsCSSC && !Op->Invert) {
    // Hardware popcount of low 8 bits: bit 0 holds exact odd parity in 2 instructions instead of 3.
    uxtb(ARMEmitter::Size::i32Bit, Dest, Raw);
    cnt(ARMEmitter::Size::i32Bit, Dest, Dest);
    if (Op->Mask) {
      and_(ARMEmitter::Size::i32Bit, Dest, Dest, 1);
    }
    return;
  }

  // Cascade to calculate parity of bottom 8-bits to bottom bit.
  eor(ARMEmitter::Size::i32Bit, TMP1, Raw, Raw, ARMEmitter::ShiftType::LSR, 4);
  eor(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 2);

  if (Op->Invert) {
    eon(ARMEmitter::Size::i32Bit, Dest, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 1);
  } else {
    eor(ARMEmitter::Size::i32Bit, Dest, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 1);
  }

  // The above sequence leaves garbage in the upper bits.
  if (Op->Mask) {
    and_(ARMEmitter::Size::i32Bit, Dest, Dest, 1);
  }
}

DEF_OP(CondAddNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_CondAddNZCV>();

  ARMEmitter::StatusFlags Flags = (ARMEmitter::StatusFlags)Op->FalseNZCV;
  uint64_t Const = 0;
  auto Src1 = GetZeroableReg(Op->Src1);

  if (IsInlineConstant(Op->Src2, &Const)) {
    ccmn(ConvertSize48(IROp), Src1, Const, Flags, MapCC(Op->Cond));
  } else {
    ccmn(ConvertSize48(IROp), Src1, GetReg(Op->Src2), Flags, MapCC(Op->Cond));
  }
}

DEF_OP(CondSubNZCV) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_CondSubNZCV>();

  ARMEmitter::StatusFlags Flags = (ARMEmitter::StatusFlags)Op->FalseNZCV;
  uint64_t Const = 0;
  auto Src1 = GetZeroableReg(Op->Src1);

  if (IsInlineConstant(Op->Src2, &Const)) {
    ccmp(ConvertSize48(IROp), Src1, Const, Flags, MapCC(Op->Cond));
  } else {
    ccmp(ConvertSize48(IROp), Src1, GetReg(Op->Src2), Flags, MapCC(Op->Cond));
  }
}

DEF_OP(Neg) {
  auto Op = IROp->C<IR::IROp_Neg>();

  if (Op->Cond == IR::CondClass::AL) {
    neg(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src));
  } else {
    cneg(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src), MapCC(Op->Cond));
  }
}

DEF_OP(Mul) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Mul>();

  mul(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(UMul) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_UMul>();

  mul(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
}

DEF_OP(UMull) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_UMull>();
  umull(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W());
}

DEF_OP(SMull) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_SMull>();
  smull(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W());
}

DEF_OP(MulAdd) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_MulAdd>();
  madd(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), GetZeroableReg(Op->Addend));
}

DEF_OP(MulSub) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_MulSub>();
  msub(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), GetZeroableReg(Op->Minuend));
}

DEF_OP(SMulAddL) {
  auto Op = IROp->C<IR::IROp_SMulAddL>();
  smaddl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Addend).X());
}

DEF_OP(SMulSubL) {
  auto Op = IROp->C<IR::IROp_SMulSubL>();
  smsubl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Minuend).X());
}

DEF_OP(UMulAddL) {
  auto Op = IROp->C<IR::IROp_UMulAddL>();
  umaddl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Addend).X());
}

DEF_OP(UMulSubL) {
  auto Op = IROp->C<IR::IROp_UMulSubL>();
  umsubl(GetReg(Node).X(), GetReg(Op->Src1).W(), GetReg(Op->Src2).W(), GetZeroableReg(Op->Minuend).X());
}

DEF_OP(MulH) {
  auto Op = IROp->C<IR::IROp_MulH>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit, "Unsupported {} size: {}", __func__, OpSize);

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);
  const auto Src2 = GetReg(Op->Src2);

  if (OpSize == IR::OpSize::i32Bit) {
    smull(Dst.X(), Src1.W(), Src2.W());
    lsr(ARMEmitter::Size::i64Bit, Dst, Dst, 32);
  } else {
    smulh(Dst.X(), Src1.X(), Src2.X());
  }
}

DEF_OP(UMulH) {
  auto Op = IROp->C<IR::IROp_UMulH>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit, "Unsupported {} size: {}", __func__, OpSize);

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);
  const auto Src2 = GetReg(Op->Src2);

  if (OpSize == IR::OpSize::i32Bit) {
    umull(Dst.X(), Src1.W(), Src2.W());
    lsr(ARMEmitter::Size::i64Bit, Dst, Dst, 32);
  } else {
    umulh(Dst.X(), Src1.X(), Src2.X());
  }
}

DEF_OP(Orlshl) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Orlshl>();
  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    orr(ConvertSize(IROp), Dst, Src1, Const << Op->BitShift);
  } else {
    const auto Src2 = GetReg(Op->Src2);
    orr(ConvertSize(IROp), Dst, Src1, Src2, ARMEmitter::ShiftType::LSL, Op->BitShift);
  }
}

DEF_OP(Orlshr) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Orlshr>();

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    orr(ConvertSize(IROp), Dst, Src1, Const >> Op->BitShift);
  } else {
    const auto Src2 = GetReg(Op->Src2);
    orr(ConvertSize(IROp), Dst, Src1, Src2, ARMEmitter::ShiftType::LSR, Op->BitShift);
  }
}

DEF_OP(Ornror) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Ornror>();

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  const auto Src2 = GetReg(Op->Src2);
  orn(ConvertSize(IROp), Dst, Src1, Src2, ARMEmitter::ShiftType::ROR, Op->BitShift);
}

DEF_OP(AndWithFlags) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AndWithFlags>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  const auto Dst = GetReg(Node);
  auto Src1 = GetReg(Op->Src1);

  // See TestNZ
  if (OpSize < IR::OpSize::i32Bit) {
    if (IsInlineConstant(Op->Src2, &Const)) {
      const unsigned NarrowBits = IR::OpSizeAsBits(OpSize);
      const uint64_t NarrowMask = (1ULL << NarrowBits) - 1ULL;
      if ((Const & ~NarrowMask) == 0 && (Const & (1ULL << (NarrowBits - 1U))) == 0) {
        ands(EmitSize, Dst, Src1, Const);
        return;
      }
      if (HostSupportsAPFLG && (Const & ~NarrowMask) == 0) {
        ands(ARMEmitter::Size::i32Bit, Dst, Src1, Const);
        rmif(Dst.X(), NarrowBits - 4U, 1 << 3 /* Nzcv */);
        return;
      }
      and_(EmitSize, Dst, Src1, Const);
    } else {
      auto Src2 = GetReg(Op->Src2);

      if (Src1 != Src2) {
        and_(EmitSize, Dst, Src1, Src2);
      } else if (Dst != Src1) {
        mov(ARMEmitter::Size::i64Bit, Dst, Src1);
      }
    }

    if (HostSupportsAPFLG) {
      APFLGTestNarrow(OpSize, Dst);
    } else {
      unsigned Shift = 32 - IR::OpSizeAsBits(OpSize);
      cmn(EmitSize, ARMEmitter::Reg::zr, Dst, ARMEmitter::ShiftType::LSL, Shift);
    }
  } else {
    if (IsInlineConstant(Op->Src2, &Const)) {
      ands(EmitSize, Dst, Src1, Const);
    } else {
      const auto Src2 = GetReg(Op->Src2);
      ands(EmitSize, Dst, Src1, Src2);
    }
  }
}

DEF_OP(AndShift) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_AndShift>();

  and_(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(XorShift) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_XorShift>();

  eor(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(XornShift) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_XornShift>();

  eon(ConvertSize48(IROp), GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2), ConvertIRShiftType(Op->Shift), Op->ShiftAmount);
}

DEF_OP(Ashr) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Ashr>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src1 = GetReg(Op->Src1);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    if (OpSize >= IR::OpSize::i32Bit) {
      if ((static_cast<uint32_t>(Const) & (ARMEmitter::RegSizeInBits(EmitSize) - 1U)) == 0U) {
        if (EmitSize != ARMEmitter::Size::i64Bit || Dst != Src1) {
          mov(EmitSize, Dst, Src1);
        }
      } else {
        asr(EmitSize, Dst, Src1, (unsigned int)Const);
      }
    } else {
      const unsigned Bits = IR::OpSizeAsBits(OpSize);
      const unsigned Shift = static_cast<unsigned>(Const) & 31U;
      if (Shift == 0) {
        ubfx(EmitSize, Dst, Src1, 0, Bits);
      } else if (Shift < Bits) {
        sbfx(EmitSize, Dst, Src1, Shift, Bits - Shift);
        ubfx(EmitSize, Dst, Dst, 0, Bits);
      } else {
        sbfx(EmitSize, Dst, Src1, Bits - 1, 1);
        ubfx(EmitSize, Dst, Dst, 0, Bits);
      }
    }
  } else {
    const auto Src2 = GetReg(Op->Src2);
    if (OpSize >= IR::OpSize::i32Bit) {
      asrv(EmitSize, Dst, Src1, Src2);
    } else {
      sbfx(EmitSize, TMP1, Src1, 0, IR::OpSizeAsBits(OpSize));
      asrv(EmitSize, Dst, TMP1, Src2);
      ubfx(EmitSize, Dst, Dst, 0, IR::OpSizeAsBits(OpSize));
    }
  }
}

DEF_OP(ShiftFlags) {
  auto Op = IROp->C<IR::IROp_ShiftFlags>();
  const auto OpSize = Op->Size;
  const auto EmitSize = OpSize == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  constexpr uint8_t FlagV = 1U << 0;
  constexpr uint8_t FlagC = 1U << 1;
  constexpr uint8_t FlagZ = 1U << 2;
  constexpr uint8_t FlagN = 1U << 3;
  constexpr uint8_t FlagP = 1U << 4;

  const uint8_t LiveFlags = Op->LiveFlags;
  const bool NeedNZ = (LiveFlags & (FlagN | FlagZ)) != 0;
  const bool NeedC = (LiveFlags & FlagC) != 0;
  const bool NeedV = (LiveFlags & FlagV) != 0;
  const bool NeedPF = (LiveFlags & FlagP) != 0;
  const bool NeedPFGPR = !HostSupportsAPFLG && NeedPF;
  const bool NeedTest = NeedNZ || (HostSupportsAPFLG && NeedPF);

  if (!NeedTest && !NeedC && !NeedV && !NeedPFGPR) {
    return;
  }

  const auto Dst = GetReg(Op->Result);
  const auto Src1 = GetReg(Op->Src1);
  const auto Src2 = GetReg(Op->Src2);

  ARMEmitter::Register PFOutput = ARMEmitter::Reg::r0;
  ARMEmitter::Register PFTemp = ARMEmitter::Reg::r0;
  if (NeedPFGPR) {
    PFOutput = GetReg(Node);
    const auto PFInput = GetReg(Op->PFInput);
    const bool PFBlocked = (PFOutput == Dst) || (PFOutput == Src1) || (PFOutput == Src2);
    PFTemp = PFBlocked ? TMP4.R() : PFOutput;

    // Set the output outside the branch to avoid needing an extra leg of the
    // branch. We specifically do not hardcode the PF register anywhere (relying
    // on a tied SRA register instead) to avoid fighting with RA.
    if (PFTemp != PFInput) {
      mov(ARMEmitter::Size::i64Bit, PFTemp, PFInput);
    }
  }

  // Mask the shift count before testing for zero unless RFCE already proved Src2 fits in ShiftMask.
  const uint64_t ShiftMask = OpSize == IR::OpSize::i64Bit ? 0x3f : 0x1f;
  ARMEmitter::Register ShiftTestReg = Src2;
  if (Op->NeedMask) {
    and_(ARMEmitter::Size::i32Bit, TMP1, Src2, ShiftMask);
    ShiftTestReg = TMP1.R();
  }

  ARMEmitter::ForwardLabel Done;
  (void)cbz(EmitSize, ShiftTestReg, &Done);
  {
    const unsigned Bits = IR::OpSizeToSize(OpSize) * 8;

    // PF/SF/ZF/OF
    if (NeedTest) {
      if (OpSize >= IR::OpSize::i32Bit) {
        if (NeedPFGPR) {
          ands(EmitSize, PFTemp, Dst, Dst);
        } else {
          tst(EmitSize, Dst, Dst);
        }
      } else {
        if (HostSupportsAPFLG) {
          APFLGTestNarrow(OpSize, Dst);
        } else {
          unsigned Shift = 32 - Bits;
          cmn(EmitSize, ARMEmitter::Reg::zr, Dst, ARMEmitter::ShiftType::LSL, Shift);
        }
        if (NeedPFGPR) {
          mov(ARMEmitter::Size::i64Bit, PFTemp, Dst);
        }
      }
    } else if (NeedPFGPR) {
      mov(ARMEmitter::Size::i64Bit, PFTemp, Dst);
    }

    // NeedTest already clears C and V, so ASR (which sets OF=0 on shift=1) only
    // needs an explicit V clear when NeedTest is skipped.
    const bool EmitOF = NeedV && (Op->Shift != IR::ShiftType::ASR || !NeedTest);
    if (NeedC || EmitOF) {
      auto CFWord = TMP1;
      unsigned CFBit = 0;

      if (NeedC) {
        // Extract the last bit shifted in to CF
        if (Op->Shift == IR::ShiftType::LSL) {
          if (OpSize >= IR::OpSize::i32Bit) {
            neg(EmitSize, CFWord, Src2);
            lsrv(EmitSize, CFWord, Src1, CFWord);
          } else {
            CFWord = Dst.X();
            CFBit = Bits;
          }
        } else {
          sub(ARMEmitter::Size::i64Bit, CFWord, Src2, 1);
          lsrv(EmitSize, CFWord, Src1, CFWord);
        }
      }

      const bool ComputeOFXor = EmitOF && Op->Shift != IR::ShiftType::ASR;
      if (ComputeOFXor) {
        // Only defined when Shift is 1 else undefined
        // OF flag is set if a sign change occurred
        eor(EmitSize, TMP3, Src1, Dst);
      }

      if (!NeedTest && !HostSupportsAPFLG && NeedC && !EmitOF && Op->InvertCF && CFBit == 0) {
        // C-only inverted carry from bit 0 (N/Z/V dead): 0 - (bit0 << 31) sets C = !bit0 in 1 insn
        // (beats both FlagM mvn+rmif and non-FlagM and+cmp).
        cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, CFWord, ARMEmitter::ShiftType::LSL, 31);
      } else if (CTX->HostFeatures.SupportsFlagM) {
        if (NeedC) {
          if (Op->InvertCF) {
            mvn(ARMEmitter::Size::i64Bit, TMP1, CFWord);
            CFWord = TMP1;
          }
          rmif(CFWord, (CFBit - 1) % 64, (1 << 1) /* C */);
        }

        if (EmitOF) {
          if (ComputeOFXor) {
            rmif(TMP3, Bits - 1, (1 << 0) /* V */);
          } else {
            rmif(ARMEmitter::Reg::zr.X(), 0, (1 << 0) /* V */);
          }
        }
      } else if (!NeedTest && !HostSupportsAPFLG && NeedC && !EmitOF) {
        // Non-FlagM C-only path (N/Z/V dead): set C without mrs/msr nzcv.
        if (CFBit != 0) {
          ubfx(ARMEmitter::Size::i64Bit, TMP1, CFWord, CFBit, 1);
        } else {
          and_(ARMEmitter::Size::i32Bit, TMP1, CFWord, 1);
        }
        if (Op->InvertCF) {
          cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, TMP1);
        } else {
          cmp(ARMEmitter::Size::i32Bit, TMP1, 1);
        }
      } else if (!NeedTest && !HostSupportsAPFLG && EmitOF && !NeedC) {
        // Non-FlagM V-only path (N/Z/C dead): set V without mrs/msr nzcv.
        if (ComputeOFXor) {
          if (OpSize >= IR::OpSize::i32Bit) {
            and_(EmitSize, TMP3, TMP3, 1ULL << (Bits - 1));
            adds(EmitSize, TMP3, TMP3, TMP3);
          } else {
            // 0 - (bit0 << 31) sets V = bit0 (INT32_MIN negation overflows signed 32-bit).
            lsr(ARMEmitter::Size::i32Bit, TMP3, TMP3, Bits - 1);
            cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, TMP3, ARMEmitter::ShiftType::LSL, 31);
          }
        } else {
          tst(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, ARMEmitter::Reg::zr);
        }
      } else {
        if (NeedTest || HostSupportsAPFLG) {
          mrs(TMP2, ARMEmitter::SystemRegister::NZCV);
        } else {
          movz(ARMEmitter::Size::i32Bit, TMP2, 0);
        }

        if (NeedC) {
          if (Op->InvertCF) {
            mvn(ARMEmitter::Size::i64Bit, TMP1, CFWord);
            CFWord = TMP1;
          }
          if (CFBit != 0) {
            lsr(ARMEmitter::Size::i64Bit, TMP1, CFWord, CFBit);
            CFWord = TMP1;
          }
          bfi(ARMEmitter::Size::i32Bit, TMP2, CFWord, 29 /* C */, 1);
        }

        if (EmitOF) {
          if (ComputeOFXor) {
            lsr(EmitSize, TMP3, TMP3, Bits - 1);
            bfi(ARMEmitter::Size::i32Bit, TMP2, TMP3, 28 /* V */, 1);
          } else {
            bfi(ARMEmitter::Size::i32Bit, TMP2, ARMEmitter::Reg::zr, 28 /* V */, 1);
          }
        }

        msr(ARMEmitter::SystemRegister::NZCV, TMP2);
      }
    }
  }
  (void)Bind(&Done);

  // TODO: Make RA less dumb so this can't happen (e.g. with late-kill).
  if (NeedPFGPR && PFOutput != PFTemp) {
    mov(ARMEmitter::Size::i64Bit, PFOutput, PFTemp);
  }
}

DEF_OP(RotateFlags) {
  auto Op = IROp->C<IR::IROp_RotateFlags>();
  const uint8_t LiveFlags = Op->LiveFlags;
  const bool NeedV = (LiveFlags & (1U << 0)) != 0;
  const bool NeedC = (LiveFlags & (1U << 1)) != 0;
  if (!NeedC && !NeedV) {
    return;
  }

  const auto Result = GetReg(Op->Result);
  const auto Shift = GetReg(Op->Shift);
  const bool Left = Op->Left;
  const auto EmitSize = Op->Size == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;

  // If shift=0, flags are unaffected. Wrap the whole implementation in a cbz.
  ARMEmitter::ForwardLabel Done;
  (void)cbz(EmitSize, Shift, &Done);
  {
    // Extract the last bit shifted in to CF
    const unsigned BitSize = IR::OpSizeToSize(Op->Size) * 8U;
    const unsigned CFBit = Left ? 0 : BitSize - 1;
    const unsigned OFBit = Left ? 0 : BitSize - 2;
    // For wide rotates on FlagM, keep the carry and overflow computations independent.
    // Combining them into a single RMIF adds a dependent EOR on the path to the flag consumers.
    const bool UseALUFlags = !Op->PreserveOtherFlags && !HostSupportsAPFLG && (!CTX->HostFeatures.SupportsFlagM || BitSize < 32U);

    if (UseALUFlags && NeedC && !NeedV && (Left || BitSize >= 32U)) {
      // Single-insn inverted carry without rmif or mrs/msr nzcv:
      //   ROL: 0 - (bit0 << 31) sets C = !bit0.
      //   ROR 32/64: 0 - (Result >> (W-1)) sets C = !bit[W-1].
      if (Left) {
        cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, Result, ARMEmitter::ShiftType::LSL, 31);
      } else {
        cmp(EmitSize, ARMEmitter::Reg::zr, Result, ARMEmitter::ShiftType::LSR, BitSize - 1);
      }
    } else if (UseALUFlags && NeedV && !NeedC) {
      // Single/2-insn V-only without rmif or mrs/msr nzcv:
      // Adding X + X always yields V = bit[W-1](X) ^ bit[W-2](X).
      if (!Left && BitSize >= 32U) {
        cmn(EmitSize, Result, Result);
      } else if (!Left) {
        lsl(ARMEmitter::Size::i32Bit, TMP1, Result, 32 - BitSize);
        cmn(ARMEmitter::Size::i32Bit, TMP1, TMP1);
      } else if (BitSize >= 32U) {
        ror(EmitSize, TMP1, Result, 1);
        cmn(EmitSize, TMP1, TMP1);
      } else {
        eor(ARMEmitter::Size::i32Bit, TMP1, Result, Result, ARMEmitter::ShiftType::LSR, BitSize - 1);
        cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, TMP1, ARMEmitter::ShiftType::LSL, 31);
      }
    } else if (UseALUFlags && NeedC && NeedV && (!Left || !CTX->HostFeatures.SupportsFlagM)) {
      // Flipping both top bits (b1, b0) and computing X + X yields C = !b1 = !CF and
      // V = (!b1) ^ (!b0) = b1 ^ b0 = OF in 2-4 ALU instructions with zero rmif/msr nzcv.
      if (!Left && BitSize >= 32U) {
        eor(EmitSize, TMP1, Result, 3ULL << (BitSize - 2));
        cmn(EmitSize, TMP1, TMP1);
      } else if (!Left) {
        lsl(ARMEmitter::Size::i32Bit, TMP1, Result, 32 - BitSize);
        eor(ARMEmitter::Size::i32Bit, TMP1, TMP1, 0xC000'0000U);
        cmn(ARMEmitter::Size::i32Bit, TMP1, TMP1);
      } else if (BitSize >= 32U) {
        ror(EmitSize, TMP1, Result, 1);
        eor(EmitSize, TMP1, TMP1, 3ULL << (BitSize - 2));
        cmn(EmitSize, TMP1, TMP1);
      } else {
        lsl(ARMEmitter::Size::i32Bit, TMP1, Result, 31 - BitSize);
        bfi(ARMEmitter::Size::i32Bit, TMP1, Result, 31, 1);
        eor(ARMEmitter::Size::i32Bit, TMP1, TMP1, 0xC000'0000U);
        cmn(ARMEmitter::Size::i32Bit, TMP1, TMP1);
      }
    } else if (!CTX->HostFeatures.SupportsFlagM && NeedC && NeedV && !Left) {
      // Combined 2-bit BFI for non-FlagM ROR (all sizes 8/16/32/64): 6 insns instead of 8.
      if (BitSize >= 32U) {
        lsr(EmitSize, TMP1, Result, BitSize - 2);
      } else {
        ubfx(ARMEmitter::Size::i32Bit, TMP1, Result, BitSize - 2, 2);
      }
      eor(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 1);
      eor(ARMEmitter::Size::i32Bit, TMP1, TMP1, 2);
      if (Op->PreserveOtherFlags) {
        mrs(TMP3, ARMEmitter::SystemRegister::NZCV);
      } else {
        movz(ARMEmitter::Size::i32Bit, TMP3, 0);
      }
      bfi(ARMEmitter::Size::i32Bit, TMP3, TMP1, 28 /* CV */, 2);
      msr(ARMEmitter::SystemRegister::NZCV, TMP3);
    } else {
      // For ROR, OF is the XOR of the new CF bit and the most significant bit of the result.
      // For ROL, OF is the LSB and MSB XOR'd together.
      // OF is architecturally only defined for 1-bit rotate.
      if (NeedV) {
        eor(ARMEmitter::Size::i64Bit, TMP1, Result, Result, ARMEmitter::ShiftType::LSR, Left ? BitSize - 1 : 1);
      }

      if (CTX->HostFeatures.SupportsFlagM) {
        if (NeedC) {
          // Invert result so we get inverted carry.
          mvn(ARMEmitter::Size::i64Bit, TMP2, Result);
          rmif(TMP2, (CFBit - 1) % 64, 1 << 1 /* nzCv */);
        }
        if (NeedV) {
          rmif(TMP1, OFBit, 1 << 0 /* nzcV */);
        }
      } else if (UseALUFlags && NeedC && !NeedV) {
        // Non-FlagM 8/16-bit ROR C-only path (other flags dead): set inverted C without mrs/msr nzcv.
        ubfx(ARMEmitter::Size::i64Bit, TMP2, Result, CFBit, 1);
        cmp(ARMEmitter::Size::i32Bit, ARMEmitter::Reg::zr, TMP2);
      } else {
        if (NeedV && OFBit != 0) {
          lsr(EmitSize, TMP1, TMP1, OFBit);
        }
        if (NeedC) {
          mvn(ARMEmitter::Size::i64Bit, TMP2, Result);
          if (CFBit != 0) {
            lsr(EmitSize, TMP2, TMP2, CFBit);
          }
        }

        if (Op->PreserveOtherFlags) {
          mrs(TMP3, ARMEmitter::SystemRegister::NZCV);
        } else {
          movz(ARMEmitter::Size::i32Bit, TMP3, 0);
        }
        if (NeedV) {
          bfi(ARMEmitter::Size::i32Bit, TMP3, TMP1, 28 /* V */, 1);
        }
        if (NeedC) {
          bfi(ARMEmitter::Size::i32Bit, TMP3, TMP2, 29 /* C */, 1);
        }
        msr(ARMEmitter::SystemRegister::NZCV, TMP3);
      }
    }
  }
  (void)Bind(&Done);
}

DEF_OP(Extr) {
  auto Op = IROp->C<IR::IROp_Extr>();
  const auto EmitSize = ConvertSize48(IROp);
  const auto Dst = GetReg(Node);
  const auto Upper = GetReg(Op->Upper);
  const auto Lower = GetReg(Op->Lower);

  if (Op->LSB == 0) {
    if (EmitSize != ARMEmitter::Size::i64Bit || Dst != Lower) {
      mov(EmitSize, Dst, Lower);
    }
    return;
  }
  extr(EmitSize, Dst, Upper, Lower, Op->LSB);
}

DEF_OP(PDep) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_PDep>();
  const auto EmitSize = ConvertSize48(IROp);
  const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
  const uint64_t MaskAll = Is64 ? ~0ULL : 0xFFFF'FFFFULL;

  const auto Dest = GetReg(Node);
  const auto OrigInput = GetReg(Op->Input);

  if (CTX->HostFeatures.SupportsSVEBitPerm) {
    ARMEmitter::Register MaskReg = TMP1.R();
    uint64_t ConstMask {};
    if (IsInlineConstant(Op->Mask, &ConstMask)) {
      LoadConstant(EmitSize, TMP1, ConstMask & MaskAll);
    } else {
      MaskReg = GetReg(Op->Mask);
    }

    // SVE added support for PDEP but it needs to be done in a vector register.
    if (EmitSize == ARMEmitter::Size::i32Bit) {
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), OrigInput);
      fmov(ARMEmitter::Size::i32Bit, VTMP2.S(), MaskReg);
      bdep(ARMEmitter::SubRegSize::i32Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i32Bit>(Dest, VTMP1, 0);
    } else {
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), OrigInput);
      fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), MaskReg);
      bdep(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i64Bit>(Dest, VTMP1, 0);
    }
    return;
  }

  // Check for compile-time constant mask (inlined by ConstProp via IR.json "Inline": ["", "Any"]).
  uint64_t ConstMask {};
  if (IsInlineConstant(Op->Mask, &ConstMask)) {
    EmitConstMaskPDep(*this, EmitSize, Dest, OrigInput, ConstMask, CTX->HostFeatures.SupportsPMULL_128Bit);
    return;
  }

  // Variable-mask non-SVE_BitPerm path: call compact shared Dispatcher helper
  // (fast zero / contiguous / sparse loop / dense branchless parallel-prefix butterfly).
  constexpr size_t PDep32Offset =
    offsetof(FEXCore::Core::InternalThreadState, PDep32Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t PDep64Offset =
    offsetof(FEXCore::Core::InternalThreadState, PDep64Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(PDep32Offset % 8 == 0 && PDep32Offset <= 32760, "PDep32Handler offset must fit scaled ldr immediate");
  static_assert(PDep64Offset % 8 == 0 && PDep64Offset <= 32760, "PDep64Handler offset must fit scaled ldr immediate");

  const auto OrigMask = GetReg(Op->Mask);
  mov(ARMEmitter::Size::i64Bit, TMP1.R(), OrigInput);
  mov(ARMEmitter::Size::i64Bit, TMP2.R(), OrigMask);
  ldr(TMP3, STATE, Is64 ? PDep64Offset : PDep32Offset);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  blr(TMP3);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  mov(EmitSize, Dest, TMP1.R());
}

DEF_OP(PExt) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_PExt>();
  const auto EmitSize = ConvertSize48(IROp);
  const bool Is64 = EmitSize == ARMEmitter::Size::i64Bit;
  const uint64_t MaskAll = Is64 ? ~0ULL : 0xFFFF'FFFFULL;

  const auto Input = GetReg(Op->Input);
  const auto Dest = GetReg(Node);

  if (CTX->HostFeatures.SupportsSVEBitPerm) {
    ARMEmitter::Register MaskReg = TMP1.R();
    uint64_t ConstMask {};
    if (IsInlineConstant(Op->Mask, &ConstMask)) {
      LoadConstant(EmitSize, TMP1, ConstMask & MaskAll);
    } else {
      MaskReg = GetReg(Op->Mask);
    }

    // SVE added support for PEXT but it needs to be done in a vector register.
    if (EmitSize == ARMEmitter::Size::i32Bit) {
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Input);
      fmov(ARMEmitter::Size::i32Bit, VTMP2.S(), MaskReg);
      bext(ARMEmitter::SubRegSize::i32Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i32Bit>(Dest, VTMP1, 0);
    } else {
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), Input);
      fmov(ARMEmitter::Size::i64Bit, VTMP2.D(), MaskReg);
      bext(ARMEmitter::SubRegSize::i64Bit, VTMP1.Z(), VTMP1.Z(), VTMP2.Z());
      umov<ARMEmitter::SubRegSize::i64Bit>(Dest, VTMP1, 0);
    }
    return;
  }

  // Check for compile-time constant mask (inlined by ConstProp via IR.json "Inline": ["", "Any"]).
  uint64_t ConstMask {};
  if (IsInlineConstant(Op->Mask, &ConstMask)) {
    EmitConstMaskPExt(*this, EmitSize, Dest, Input, ConstMask);
    return;
  }

  // Variable-mask non-SVE_BitPerm path: call compact shared Dispatcher helper
  // (fast zero / contiguous / sparse loop / dense branchless parallel-prefix butterfly).
  constexpr size_t PExt32Offset =
    offsetof(FEXCore::Core::InternalThreadState, PExt32Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t PExt64Offset =
    offsetof(FEXCore::Core::InternalThreadState, PExt64Handler) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(PExt32Offset % 8 == 0 && PExt32Offset <= 32760, "PExt32Handler offset must fit scaled ldr immediate");
  static_assert(PExt64Offset % 8 == 0 && PExt64Offset <= 32760, "PExt64Handler offset must fit scaled ldr immediate");

  const auto Mask = GetReg(Op->Mask);
  mov(ARMEmitter::Size::i64Bit, TMP1.R(), Input);
  mov(ARMEmitter::Size::i64Bit, TMP2.R(), Mask);
  ldr(TMP3, STATE, Is64 ? PExt64Offset : PExt32Offset);
  str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
  blr(TMP3);
  ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
  mov(EmitSize, Dest, TMP1.R());
}

// Divide a uint128_t by a uint64_t, producing quotient and remainder.
//
// Adapted from divllu() in libdivide: https://github.com/ridiculousfish/libdivide/blob/master/doc/divlu.c
// divllu() specifically is licensed as public domain, despite the zlib license that covers the rest of libdivide.
// divllu() is itself an adaptation of Knuth's classic Algorithm D for long division, with some optimizations.
// Where possible we have followed divllu() to the letter, including comments, but some changes were needed
// due to our limited set of temp registers. Some comments below represent the original C code from divllu()
// which is intended to match the assembly we emit.
//
// Additional reading:
// https://ridiculousfish.com/blog/posts/labor-of-division-episode-iv.html
// https://ridiculousfish.com/blog/posts/labor-of-division-episode-v.html
void Arm64JITCore::EmitDivllu(ARMEmitter::Register Quotient, ARMEmitter::Register Remainder, ARMEmitter::Register Upper,
                              ARMEmitter::Register Lower, ARMEmitter::Register Divisor, ARMEmitter::ForwardLabel* DoesNotFit) {
  const auto EmitSize = ARMEmitter::Size::i64Bit;

  // The algorithm needs Upper < Divisor. Otherwise the quotient doesn't fit or the divisor is zero.
  cmp(EmitSize, Upper, Divisor);
  (void)b(ARMEmitter::Condition::CC_HS, DoesNotFit);

  // We work in base 2**32.
  // A uint32 holds a single digit. A uint64 holds two digits.
  // Our numerator is conceptually [num3, num2, num1, num0].
  // Our denominator is [den1, den0].

  // The normalization shift factor.
  const auto Shift = TMP1;

  // The divisor, and the high and low words of the dividend.
  const auto Den = TMP2;
  const auto NumHi = TMP3;
  const auto NumLo = TMP4;

  // A partial remainder.
  const auto Rem = TMP3;

  if (NumHi != Upper) {
    mov(EmitSize, NumHi, Upper);
  }

  // Determine the normalization factor. We multiply den by this, so that its leading digit is at
  // least half b. In binary this means just shifting left by the number of leading zeros, so that
  // there's a 1 in the MSB.
  // We also shift numer by the same amount. This cannot overflow because numhi < den.
  // The expression (-shift & 63) is the same as (64 - shift), except it avoids the UB of shifting
  // by 64. The funny bitwise 'and' ensures that numlo does not get shifted into numhi if shift is 0.

  // shift = divlu_count_leading_zeros64(den);
  clz(EmitSize, Shift, Divisor);
  // den <<= shift;
  lslv(EmitSize, Den, Divisor, Shift);
  // numhi <<= shift;
  lslv(EmitSize, NumHi, NumHi, Shift);
  // numhi |= (numlo >> (-shift & 63)) & (-(int64_t)shift >> 63);
  mvn(EmitSize, Quotient, Shift);
  lsr(EmitSize, Remainder, Lower, 1);
  lsrv(EmitSize, Remainder, Remainder, Quotient);
  orr(EmitSize, NumHi, NumHi, Remainder);
  // numlo <<= shift;
  lslv(EmitSize, NumLo, Lower, Shift);

  // We wish to compute q1 = [n3 n2 n1] / [d1 d0].
  // Estimate q1 as [n3 n2] / [d1], and then correct it.
  // Note while qhat may be 2 digits, q1 is always 1 digit.
  {
    const auto Den1 = TMP1;
    const auto Den0 = TMP1;

    // The estimated quotient, and estimated remainder.
    const auto QHat = Quotient;
    const auto RHat = Remainder;

    // Variables used to correct the estimated quotient.
    const auto C1 = TMP1;
    const auto C2 = Remainder;

    // qhat = numhi / den1;
    lsr(EmitSize, Den1, Den, 32);
    udiv(EmitSize, QHat, NumHi, Den1);
    // rhat = numhi % den1;
    msub(EmitSize, RHat, QHat, Den1, NumHi);
    // c1 = qhat * den0;
    mov(ARMEmitter::Size::i32Bit, Den0, Den);
    mul(EmitSize, C1, QHat, Den0);
    // c2 = rhat * b + num1;
    extr(EmitSize, C2, RHat, NumLo, 32);
    // if (c1 > c2)
    //     qhat -= (c1 - c2 > den) ? 2 : 1;
    // C1 holds c1 - c2 after the subs; C2 (Remainder) is dead afterwards.
    subs(EmitSize, C1, C1, C2);
    cset(EmitSize, C2, ARMEmitter::Condition::CC_HI);
    ccmp(EmitSize, C1, Den, ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_HI);
    cinc(EmitSize, C2, C2, ARMEmitter::Condition::CC_HI);
    sub(EmitSize, QHat, QHat, C2);
    // q1 = (uint32_t)qhat;
    // This move is a nop for us.
  }

  // Compute the true (partial) remainder.
  // rem = numhi * b + num1 - q1 * den;
  extr(EmitSize, Rem, NumHi, NumLo, 32);
  msub(EmitSize, Rem, Quotient, Den, Rem);

  // We wish to compute q0 = [rem1 rem0 n0] / [d1 d0].
  // Estimate q0 as [rem1 rem0] / [d1] and correct it.
  {
    const auto Den1 = TMP1;
    const auto Den0 = TMP3;

    // The estimated quotient, and its corresponding remainder
    const auto QHat = Remainder;
    const auto RHat = TMP1;

    // Variables used to correct the estimated quotient.
    const auto C1 = TMP3;
    const auto C2 = NumLo;

    // qhat = rem / den1;
    lsr(EmitSize, Den1, Den, 32);
    udiv(EmitSize, QHat, Rem, Den1);
    // rhat = rem % den1;
    msub(EmitSize, RHat, QHat, Den1, Rem);
    // c1 = qhat * den0;
    mov(ARMEmitter::Size::i32Bit, Den0, Den);
    mul(EmitSize, C1, QHat, Den0);
    // c2 = rhat * b + num0;
    bfi(EmitSize, C2, RHat, 32, 32);
    // if (c1 > c2)
    //     qhat -= (c1 - c2 > den) ? 2 : 1;
    // C1 holds c1 - c2 after the subs; C2 (NumLo) is dead afterwards.
    subs(EmitSize, C1, C1, C2);
    cset(EmitSize, C2, ARMEmitter::Condition::CC_HI);
    ccmp(EmitSize, C1, Den, ARMEmitter::StatusFlags::None, ARMEmitter::Condition::CC_HI);
    cinc(EmitSize, C2, C2, ARMEmitter::Condition::CC_HI);
    sub(EmitSize, QHat, QHat, C2);
    // q0 = (uint32_t)qhat;
    // This move is a nop for us.
  }

  // q = ((uint64_t)q1 << 32) | q0;
  orr(EmitSize, Quotient, Remainder, Quotient, ARMEmitter::ShiftType::LSL, 32);
}

ARMEmitter::ForwardLabel* Arm64JITCore::AddDivideErrorStub() {
  const auto& GuestOpcode = DebugData->GuestOpcodes.back();
  for (auto& Stub : PendingDivideErrorStubs) {
    if (Stub.GuestEntryOffset == GuestOpcode.GuestEntryOffset && Stub.CarryInverted == GuestOpcode.CarryInverted &&
        Stub.PinnedFPRSlots == CurrentPinnedSlots) {
      return &Stub.Label;
    }
  }
  return &PendingDivideErrorStubs
            .emplace_back(PendingDivideErrorStub {
              .GuestEntryOffset = GuestOpcode.GuestEntryOffset,
              .CarryInverted = GuestOpcode.CarryInverted != 0,
              .PinnedFPRSlots = CurrentPinnedSlots,
            })
            .Label;
}

void Arm64JITCore::EmitNarrowingDivide(IR::OpSize Size, bool Signed, ARMEmitter::Register Quotient, ARMEmitter::Register Remainder,
                                       ARMEmitter::Register Lower, IR::OrderedNodeWrapper Upper, ARMEmitter::Register Divisor,
                                       ARMEmitter::ForwardLabel* DivideError) {
  const auto EmitSize = Size == IR::OpSize::i32Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  const auto Bits = IR::OpSizeAsBits(Size);
  const auto Dividend = TMP1;
  const auto WideDivisor = TMP2;
  const auto WideQuotient = TMP3;

  // The registers can have anything above their Size.
  if (Upper.IsInvalid()) {
    if (Signed) {
      sbfx(EmitSize, Dividend, Lower, 0, Bits * 2);
    } else {
      ubfx(EmitSize, Dividend, Lower, 0, Bits * 2);
    }
  } else {
    mov(EmitSize, Dividend, Lower);
    bfi(EmitSize, Dividend, GetReg(Upper), Bits, Bits);
  }

  // Zero only if the quotient fits in Size. If the dividend fills the register, the most negative one divided by -1 wraps to itself, which
  // doesn't fit either.
  const auto Excess = TMP4;
  if (Signed) {
    const auto Extend = Size == IR::OpSize::i8Bit  ? ARMEmitter::ExtendedType::SXTB :
                        Size == IR::OpSize::i16Bit ? ARMEmitter::ExtendedType::SXTH :
                                                     ARMEmitter::ExtendedType::SXTW;
    sbfx(EmitSize, WideDivisor, Divisor, 0, Bits);
    cbz_OrRestart(EmitSize, WideDivisor, DivideError);
    sdiv(EmitSize, WideQuotient, Dividend, WideDivisor);
    sub(EmitSize, Excess, WideQuotient, WideQuotient, Extend);
  } else {
    ubfx(EmitSize, WideDivisor, Divisor, 0, Bits);
    cbz_OrRestart(EmitSize, WideDivisor, DivideError);
    udiv(EmitSize, WideQuotient, Dividend, WideDivisor);
    lsr(EmitSize, Excess, WideQuotient, Bits);
  }
  cbnz_OrRestart(EmitSize, Excess, DivideError);

  // Both results fit in Size now. Zero-extends them from 32 bits.
  msub(ARMEmitter::Size::i32Bit, Remainder, WideQuotient, WideDivisor, Dividend);
  mov(ARMEmitter::Size::i32Bit, Quotient, WideQuotient);
}

// The long divisions need NZCV, which can hold the flags of the guest.
void Arm64JITCore::SpillNZCV() {
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[X86State::RFLAG_NZCV_LOC]));
}

void Arm64JITCore::FillNZCV() {
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[X86State::RFLAG_NZCV_LOC]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);
}

// The outputs can be the registers of the guest. At a fault, every division leaves them as they were.
DEF_OP(Div) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Div>();
  const auto OpSize = IROp->Size;

  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  const auto DivideLower = [&] {
    const auto EmitSize = ConvertSize(IROp);
    cbz_OrRestart(EmitSize, Divisor, DivideError);
    // Only the most negative number divided by -1 doesn't fit.
    eor(EmitSize, TMP1, Lower, 1ULL << (IR::OpSizeAsBits(OpSize) - 1));
    orn(EmitSize, TMP1, TMP1, Divisor);
    cbz_OrRestart(EmitSize, TMP1, DivideError);

    sdiv(EmitSize, Quotient, Lower, Divisor);
    msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  };

  if (OpSize >= IR::OpSize::i32Bit && Op->Upper.IsInvalid()) {
    DivideLower();
    return;
  }

  if (OpSize < IR::OpSize::i64Bit) {
    EmitNarrowingDivide(OpSize, true, Quotient, Remainder, Lower, Op->Upper, Divisor, DivideError);
    return;
  }

  // 128-bit by 64-bit: keep the 64-bit fast path straight-line (zero taken branches)
  // and outline the cold 128-by-64 long division into a PendingOpStub.
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Upper = GetReg(Op->Upper);
  auto& Stub = AddOpStub(&Arm64JITCore::EmitDiv128Stub, IROp, Node);
  Stub.CustomResume = true;

  // Check if the upper bits match the sign-extended top bit of the lower 64 bits.
  eor(EmitSize, TMP1, Upper, Lower, ARMEmitter::ShiftType::ASR, 63);
  cbnz_OrRestart(EmitSize, TMP1, &Stub.ColdLabel);

  DivideLower();
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EmitDiv128Stub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_Div>();
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Upper = GetReg(Op->Upper);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  // Long divide
  // EmitDivllu() is the unsigned case, so we need to "cast" to unsigned first,
  // and then apply the correct sign back to the results afterwards.
  const auto Sign = TMP1;
  const auto AbsUpper = TMP3;
  const auto AbsLower = TMP4;
  const auto AbsDivisor = TMP2;
  ARMEmitter::ForwardLabel DoesNotFit {};

  SpillNZCV();
  // EmitDivllu() writes these before it is known that the signed quotient fits.
  stp<ARMEmitter::IndexType::PRE>(Quotient.X(), Remainder.X(), ARMEmitter::Reg::rsp, -16);

  // Extract sign bit of the dividend.
  asr(EmitSize, Sign, Upper, 63);

  // Compute absolute value of the 128 bit dividend.
  eor(EmitSize, AbsLower, Lower, Sign);
  eor(EmitSize, AbsUpper, Upper, Sign);
  subs(EmitSize, AbsLower, AbsLower, Sign);
  sbc(EmitSize, AbsUpper, AbsUpper, Sign);

  // Absolute value of the divisor.
  cmp(EmitSize, Divisor, 0);
  cneg(EmitSize, AbsDivisor, Divisor, ARMEmitter::Condition::CC_LT);

  // Now do the unsigned divide.
  EmitDivllu(Quotient, Remainder, AbsUpper, AbsLower, AbsDivisor, &DoesNotFit);

  // The quotient is negative when the dividend and the divisor have different signs.
  eor(EmitSize, TMP1, Upper, Divisor);
  cmp(EmitSize, TMP1, 0);
  cneg(EmitSize, Quotient, Quotient, ARMEmitter::Condition::CC_LT);

  // It isn't zero here, so if it has the wrong sign then it was too large.
  eor(EmitSize, TMP1, TMP1, Quotient);
  (void)tbnz(TMP1, 63, &DoesNotFit);

  FillNZCV();
  add(EmitSize, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 16);

  // Compute the remainder.
  msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  b_OrRestart(&CurrentOpStub->ResumeLabel);

  (void)Bind(&DoesNotFit);
  FillNZCV();
  ldp<ARMEmitter::IndexType::POST>(Quotient.X(), Remainder.X(), ARMEmitter::Reg::rsp, 16);
  b_OrRestart(DivideError);
}

DEF_OP(UDiv) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_UDiv>();
  const auto OpSize = IROp->Size;

  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  const auto DivideLower = [&] {
    const auto EmitSize = ConvertSize(IROp);
    cbz_OrRestart(EmitSize, Divisor, DivideError);
    udiv(EmitSize, Quotient, Lower, Divisor);
    msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  };

  if (OpSize >= IR::OpSize::i32Bit && Op->Upper.IsInvalid()) {
    DivideLower();
    return;
  }

  if (OpSize < IR::OpSize::i64Bit) {
    EmitNarrowingDivide(OpSize, false, Quotient, Remainder, Lower, Op->Upper, Divisor, DivideError);
    return;
  }

  // 128-bit by 64-bit: keep the 64-bit fast path straight-line (zero taken branches)
  // and outline the cold 128-by-64 long division into a PendingOpStub.
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Upper = GetReg(Op->Upper);
  auto& Stub = AddOpStub(&Arm64JITCore::EmitUDiv128Stub, IROp, Node);
  Stub.CustomResume = true;

  // If the upper bits are non-zero, branch out of line to the 128-by-64 stub.
  cbnz_OrRestart(EmitSize, Upper, &Stub.ColdLabel);

  DivideLower();
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EmitUDiv128Stub(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_UDiv>();
  const auto EmitSize = ARMEmitter::Size::i64Bit;
  const auto Quotient = GetReg(Op->OutQuotient);
  const auto Remainder = GetReg(Op->OutRemainder);
  const auto Lower = GetReg(Op->Lower);
  const auto Upper = GetReg(Op->Upper);
  const auto Divisor = GetReg(Op->Divisor);
  auto* DivideError = AddDivideErrorStub();

  ARMEmitter::ForwardLabel DoesNotFit {};
  SpillNZCV();
  EmitDivllu(Quotient, Remainder, Upper, Lower, Divisor, &DoesNotFit);
  FillNZCV();

  // Compute the remainder.
  msub(EmitSize, Remainder, Quotient, Divisor, Lower);
  b_OrRestart(&CurrentOpStub->ResumeLabel);

  (void)Bind(&DoesNotFit);
  FillNZCV();
  b_OrRestart(DivideError);
}

DEF_OP(Not) {
  auto Op = IROp->C<IR::IROp_Not>();

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  mvn(ConvertSize48(IROp), Dst, Src);
}

DEF_OP(Popcount) {
  auto Op = IROp->C<IR::IROp_Popcount>();
  const auto OpSize = IROp->Size;

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (CTX->HostFeatures.SupportsCSSC) {
    switch (OpSize) {
    case IR::OpSize::i8Bit:
      uxtb(ARMEmitter::Size::i32Bit, Dst, Src);
      cnt(ARMEmitter::Size::i32Bit, Dst, Dst);
      break;
    case IR::OpSize::i16Bit:
      uxth(ARMEmitter::Size::i32Bit, Dst, Src);
      cnt(ARMEmitter::Size::i32Bit, Dst, Dst);
      break;
    case IR::OpSize::i32Bit: cnt(ARMEmitter::Size::i32Bit, Dst, Src); break;
    case IR::OpSize::i64Bit: cnt(ARMEmitter::Size::i64Bit, Dst, Src); break;
    default: LOGMAN_MSG_A_FMT("Unsupported Popcount size: {}", OpSize);
    }
  } else {
    switch (OpSize) {
    case IR::OpSize::i8Bit:
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Src);
      // only use lowest byte
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      break;
    case IR::OpSize::i16Bit:
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Src);
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      // only count two lowest bytes
      addp(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D(), VTMP1.D());
      break;
    case IR::OpSize::i32Bit:
      fmov(ARMEmitter::Size::i32Bit, VTMP1.S(), Src);
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      // fmov has zero extended, unused bytes are zero
      addv(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      break;
    case IR::OpSize::i64Bit:
      fmov(ARMEmitter::Size::i64Bit, VTMP1.D(), Src);
      cnt(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      // fmov has zero extended, unused bytes are zero
      addv(ARMEmitter::SubRegSize::i8Bit, VTMP1.D(), VTMP1.D());
      break;
    default: LOGMAN_MSG_A_FMT("Unsupported Popcount size: {}", OpSize);
    }

    umov<ARMEmitter::SubRegSize::i8Bit>(Dst, VTMP1, 0);
  }
}

DEF_OP(FindLSB) {
  auto Op = IROp->C<IR::IROp_FindLSB>();
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  // We assume the source is nonzero, so we can ignore upper garbage for smaller types.
  if (CTX->HostFeatures.SupportsCSSC) {
    ctz(EmitSize, Dst, Src);
  } else {
    rbit(EmitSize, TMP1, Src);
    clz(EmitSize, Dst, TMP1);
  }
}

DEF_OP(FindMSB) {
  auto Op = IROp->C<IR::IROp_FindMSB>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  // We assume the source is nonzero, so clz is in [0, Bits - 1] and
  // (Bits - 1) - clz == clz ^ (Bits - 1).
  if (OpSize == IR::OpSize::i16Bit) {
    lsl(EmitSize, Dst, Src, 16);
    clz(EmitSize, Dst, Dst);
  } else {
    clz(EmitSize, Dst, Src);
  }

  eor(EmitSize, Dst, Dst, IR::OpSizeAsBits(OpSize) - 1);
}

DEF_OP(FindTrailingZeroes) {
  auto Op = IROp->C<IR::IROp_FindTrailingZeroes>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (CTX->HostFeatures.SupportsCSSC) {
    if (OpSize == IR::OpSize::i16Bit) {
      // Setting bit 16 ensures zero (masked) inputs return 16 and ignores upper
      // garbage in Src without explicitly masking.
      orr(EmitSize, Dst, Src, 0x10000);
      ctz(EmitSize, Dst, Dst);
    } else {
      ctz(EmitSize, Dst, Src);
    }
    return;
  }

  rbit(EmitSize, Dst, Src);

  if (OpSize == IR::OpSize::i16Bit) {
    // This orr does two things. First, if the (masked) source is zero, it
    // reverses to zero in the top so it forces clz to return 16. Second, it
    // ensures garbage in the upper bits of the source don't affect clz, because
    // they'll rbit to garbage in the bottom below the 0x8000 and be ignored by
    // the clz. So we handle Src upper garbage without explicitly masking.
    orr(EmitSize, Dst, Dst, 0x8000);
  }

  clz(EmitSize, Dst, Dst);
}

DEF_OP(CountLeadingZeroes) {
  auto Op = IROp->C<IR::IROp_CountLeadingZeroes>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (OpSize == IR::OpSize::i16Bit) {
    // Expressing as lsl+orr+clz clears away any garbage in the upper bits
    // (alternatively could do uxth+clz+sub.. equal cost in total).
    lsl(EmitSize, Dst, Src, 16);
    orr(EmitSize, Dst, Dst, 0x8000);
    clz(EmitSize, Dst, Dst);
  } else {
    clz(EmitSize, Dst, Src);
  }
}

DEF_OP(Rev) {
  auto Op = IROp->C<IR::IROp_Rev>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i16Bit || OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit,
                     "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (OpSize == IR::OpSize::i16Bit) {
    rev16(EmitSize, Dst, Src);
  } else {
    rev(EmitSize, Dst, Src);
  }
}

DEF_OP(Rbit) {
  auto Op = IROp->C<IR::IROp_Rbit>();
  const auto OpSize = IROp->Size;

  LOGMAN_THROW_A_FMT(OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit, "Unsupported {} size: {}", __func__, OpSize);
  const auto EmitSize = ConvertSize48(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  rbit(EmitSize, Dst, Src);
}

DEF_OP(Bfi) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Bfi>();
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto SrcDst = GetReg(Op->Dest);
  const auto Src = GetReg(Op->Src);

  if (Dst == SrcDst) {
    // If Dst and SrcDst match then this turns in to a simple BFI instruction.
    bfi(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else if (Dst != Src) {
    // If the destination isn't the source then we can move the DstSrc and insert directly.
    //
    // The move is 64-bit to allow register renaming, the upper bits don't
    // matter because of the bfi's EmitSize.
    mov(ARMEmitter::Size::i64Bit, Dst, SrcDst);
    bfi(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else {
    // Destination didn't match the dst source register.
    // TODO: Inefficient until FEX can have RA constraints here.
    // Use 64-bit moves for 0-cycle register renaming; bfi with EmitSize already zeroes upper bits for i32Bit.
    mov(ARMEmitter::Size::i64Bit, TMP1, SrcDst);
    bfi(EmitSize, TMP1, Src, Op->lsb, Op->Width);

    if (IROp->Size >= IR::OpSize::i32Bit) {
      mov(ARMEmitter::Size::i64Bit, Dst, TMP1.R());
    } else {
      ubfx(EmitSize, Dst, TMP1, 0, IR::OpSizeAsBits(IROp->Size));
    }
  }
}

DEF_OP(Bfxil) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_Bfxil>();
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto SrcDst = GetReg(Op->Dest);
  const auto Src = GetReg(Op->Src);

  if (Dst == SrcDst) {
    // If Dst and SrcDst match then this turns in to a single instruction.
    bfxil(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else if (Dst != Src) {
    // If the destination isn't the source then we can move the DstSrc and insert directly.
    // The move is 64-bit for 0-cycle register renaming; bfxil with EmitSize ignores/zeroes upper bits for i32Bit.
    mov(ARMEmitter::Size::i64Bit, Dst, SrcDst);
    bfxil(EmitSize, Dst, Src, Op->lsb, Op->Width);
  } else {
    // Destination didn't match the dst source register.
    // TODO: Inefficient until FEX can have RA constraints here.
    mov(ARMEmitter::Size::i64Bit, TMP1, SrcDst);
    bfxil(EmitSize, TMP1, Src, Op->lsb, Op->Width);
    mov(ARMEmitter::Size::i64Bit, Dst, TMP1.R());
  }
}

DEF_OP(Bfe) {
  auto Op = IROp->C<IR::IROp_Bfe>();
  LOGMAN_THROW_A_FMT(IROp->Size <= IR::OpSize::i64Bit, "OpSize is too large for BFE: {}", IROp->Size);
  LOGMAN_THROW_A_FMT(Op->Width != 0, "Invalid BFE width of 0");
  const auto EmitSize = ConvertSize(IROp);

  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  if (Op->lsb == 0 && Op->Width == 32) {
    mov(ARMEmitter::Size::i32Bit, Dst, Src);
  } else if (Op->lsb == 0 && Op->Width == 64) {
    LOGMAN_THROW_A_FMT(IROp->Size == IR::OpSize::i64Bit, "Must be 64-bit wide register");
    if (Dst != Src) {
      mov(ARMEmitter::Size::i64Bit, Dst, Src);
    }
  } else {
    ubfx(EmitSize, Dst, Src, Op->lsb, Op->Width);
  }
}

DEF_OP(Sbfe) {
  auto Op = IROp->C<IR::IROp_Sbfe>();
  const auto Dst = GetReg(Node);
  const auto Src = GetReg(Op->Src);

  sbfx(ConvertSize(IROp), Dst, Src, Op->lsb, Op->Width);
}

DEF_OP(MaskGenerateFromBitWidth) {
  auto Op = IROp->C<IR::IROp_MaskGenerateFromBitWidth>();
  auto BitWidth = GetReg(Op->BitWidth);

  // BitWidth is masked to [0, 63] by callers (SSE4a EXTRQ/INSERTQ):
  //   BitWidth == 0  -> (-1ULL) >> (-0 & 63)  == ~0ULL
  //   BitWidth in 1..63 -> (-1ULL) >> (64 - BitWidth) == (1ULL << BitWidth) - 1
  LoadConstant(ARMEmitter::Size::i64Bit, TMP1, -1);
  neg(ARMEmitter::Size::i64Bit, TMP2, BitWidth);
  lsrv(ARMEmitter::Size::i64Bit, GetReg(Node), TMP1, TMP2);
}

DEF_OP(Select) {
  if (!Node->Header.Previous.IsInvalid()) {
    IR::Ref Prev1 = IR->GetNode(Node->Header.Previous);
    if (!Prev1->Header.Previous.IsInvalid() && TryFuseSelectTwoConst(IR->GetNode(Prev1->Header.Previous), Prev1, Node, /*Emit=*/true)) {
      return;
    }
    if (TryFuseDeadConstantALUOp(Prev1, Node, /*Emit=*/true)) {
      return;
    }
  }

  auto Op = IROp->C<IR::IROp_Select>();
  const auto OpSize = IROp->Size;
  const auto EmitSize = ConvertSize(IROp);
  const auto AllOnes = OpSize == IR::OpSize::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;

  uint64_t Const {}, const_true {}, const_false {};
  const bool is_const_true = IsInlineConstant(Op->TrueVal, &const_true);
  const bool is_const_false = IsInlineConstant(Op->FalseVal, &const_false);
  const auto Dst = GetReg(Node);

  if (is_const_true && is_const_false && (const_true & AllOnes) == (const_false & AllOnes)) {
    LoadConstant(EmitSize, Dst, const_true & AllOnes);
    return;
  }
  if (!is_const_true && !is_const_false && GetReg(Op->TrueVal) == GetReg(Op->FalseVal)) {
    const auto TrueReg = GetReg(Op->TrueVal);
    if (EmitSize != ARMEmitter::Size::i64Bit || Dst != TrueReg) {
      mov(EmitSize, Dst, TrueReg);
    }
    return;
  }

  if (CTX->HostFeatures.SupportsCSSC && IsGPR(Op->Cmp1) && Op->CompareSize == OpSize &&
      (OpSize == IR::OpSize::i32Bit || OpSize == IR::OpSize::i64Bit)) {
    const auto Cmp1 = GetReg(Op->Cmp1);
    if (!IsInlineConstant(Op->Cmp2, &Const)) {
      if (!is_const_true && !is_const_false) {
        const auto Cmp2 = GetReg(Op->Cmp2);
        const auto TrueReg = GetReg(Op->TrueVal);
        const auto FalseReg = GetReg(Op->FalseVal);
        const bool Direct = TrueReg == Cmp1 && FalseReg == Cmp2;
        const bool Swapped = TrueReg == Cmp2 && FalseReg == Cmp1;
        if (Direct || Swapped) {
          switch (Op->Cond) {
          case IR::CondClass::SLT:
          case IR::CondClass::SLE: Direct ? smin(EmitSize, Dst, Cmp1, Cmp2) : smax(EmitSize, Dst, Cmp1, Cmp2); return;
          case IR::CondClass::SGT:
          case IR::CondClass::SGE: Direct ? smax(EmitSize, Dst, Cmp1, Cmp2) : smin(EmitSize, Dst, Cmp1, Cmp2); return;
          case IR::CondClass::ULT:
          case IR::CondClass::ULE: Direct ? umin(EmitSize, Dst, Cmp1, Cmp2) : umax(EmitSize, Dst, Cmp1, Cmp2); return;
          case IR::CondClass::UGT:
          case IR::CondClass::UGE: Direct ? umax(EmitSize, Dst, Cmp1, Cmp2) : umin(EmitSize, Dst, Cmp1, Cmp2); return;
          default: break;
          }
        }
      }
    } else if (is_const_true != is_const_false) {
      const uint64_t ArmConst = (is_const_true ? const_true : const_false) & AllOnes;
      const auto ArmReg = GetReg(is_const_true ? Op->FalseVal : Op->TrueVal);
      if (ArmReg == Cmp1 && ArmConst == (Const & AllOnes) &&
          TryEmitCSSCSelectImm(EmitSize, Dst, Cmp1, Op->Cond, ArmConst, /*Direct=*/!is_const_true, /*Emit=*/true)) {
        return;
      }
    }
  }

  EmitSelectCompare(Op);
  EmitSelectFromNZCV(EmitSize, Dst, MapCC(Op->Cond), Op->TrueVal, Op->FalseVal);
}

DEF_OP(SMin) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for SMin");
  auto Op = IROp->C<IR::IROp_SMin>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const int64_t SignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<int32_t>(Const) : static_cast<int64_t>(Const);
    smin(EmitSize, GetReg(Node), GetReg(Op->Src1), SignedImm);
  } else {
    smin(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(SMax) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for SMax");
  auto Op = IROp->C<IR::IROp_SMax>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const int64_t SignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<int32_t>(Const) : static_cast<int64_t>(Const);
    smax(EmitSize, GetReg(Node), GetReg(Op->Src1), SignedImm);
  } else {
    smax(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(UMin) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for UMin");
  auto Op = IROp->C<IR::IROp_UMin>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const uint64_t UnsignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<uint32_t>(Const) : Const;
    umin(EmitSize, GetReg(Node), GetReg(Op->Src1), UnsignedImm);
  } else {
    umin(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(UMax) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for UMax");
  auto Op = IROp->C<IR::IROp_UMax>();
  const auto EmitSize = ConvertSize(IROp);

  uint64_t Const;
  if (IsInlineConstant(Op->Src2, &Const)) {
    const uint64_t UnsignedImm = IROp->Size == IR::OpSize::i32Bit ? static_cast<uint32_t>(Const) : Const;
    umax(EmitSize, GetReg(Node), GetReg(Op->Src1), UnsignedImm);
  } else {
    umax(EmitSize, GetReg(Node), GetReg(Op->Src1), GetReg(Op->Src2));
  }
}

DEF_OP(Abs) {
  LOGMAN_THROW_A_FMT(CTX->HostFeatures.SupportsCSSC, "Need CSSC for Abs");
  auto Op = IROp->C<IR::IROp_Abs>();
  abs(ConvertSize(IROp), GetReg(Node), GetReg(Op->Src));
}

DEF_OP(NZCVSelect) {
  if (!Node->Header.Previous.IsInvalid()) {
    IR::Ref Prev1 = IR->GetNode(Node->Header.Previous);
    if (!Prev1->Header.Previous.IsInvalid() && TryFuseSelectTwoConst(IR->GetNode(Prev1->Header.Previous), Prev1, Node, /*Emit=*/true)) {
      return;
    }
    if (TryFuseDeadConstantALUOp(Prev1, Node, /*Emit=*/true)) {
      return;
    }
  }

  auto Op = IROp->C<IR::IROp_NZCVSelect>();
  EmitSelectFromNZCV(ConvertSize(IROp), GetReg(Node), MapCC(Op->Cond), Op->TrueVal, Op->FalseVal);
}

DEF_OP(NZCVSelectV) {
  auto Op = IROp->C<IR::IROp_NZCVSelectV>();

  auto cc = MapCC(Op->Cond);
  const auto SubRegSize = ConvertSubRegSizePair248(IROp);
  fcsel(SubRegSize.Scalar, GetVReg(Node), GetVReg(Op->TrueVal), GetVReg(Op->FalseVal), cc);
}

DEF_OP(NZCVSelectIncrement) {
  if (!Node->Header.Previous.IsInvalid() && TryFuseDeadConstantALUOp(IR->GetNode(Node->Header.Previous), Node, /*Emit=*/true)) {
    return;
  }
  auto Op = IROp->C<IR::IROp_NZCVSelectIncrement>();

  csinc(ConvertSize(IROp), GetReg(Node), GetReg(Op->TrueVal), GetZeroableReg(Op->FalseVal), MapCC(Op->Cond));
}

DEF_OP(VExtractToGPR) {
  const auto Op = IROp->C<IR::IROp_VExtractToGPR>();
  const auto OpSize = IROp->Size;

  constexpr auto AVXRegBitSize = Core::CPUState::XMM_AVX_REG_SIZE * 8;
  constexpr auto SSERegBitSize = Core::CPUState::XMM_SSE_REG_SIZE * 8;
  const auto ElementSizeBits = IR::OpSizeAsBits(Op->Header.ElementSize);

  const auto Offset = ElementSizeBits * Op->Index;
  const auto Is256Bit = Offset >= SSERegBitSize;
  LOGMAN_THROW_A_FMT(!Is256Bit || HostSupportsSVE256, "Need SVE256 support in order to use {} with 256-bit operation", __func__);

  const auto Dst = GetReg(Node);
  const auto Vector = GetVReg(Op->Vector);

  const auto PerformMove = [&](const ARMEmitter::VRegister reg, int index) {
    switch (OpSize) {
    case IR::OpSize::i8Bit: umov<ARMEmitter::SubRegSize::i8Bit>(Dst, reg, index); break;
    case IR::OpSize::i16Bit: umov<ARMEmitter::SubRegSize::i16Bit>(Dst, reg, index); break;
    case IR::OpSize::i32Bit: umov<ARMEmitter::SubRegSize::i32Bit>(Dst, reg, index); break;
    case IR::OpSize::i64Bit: umov<ARMEmitter::SubRegSize::i64Bit>(Dst, reg, index); break;
    default: LOGMAN_MSG_A_FMT("Unhandled ExtractElementSize: {}", OpSize); break;
    }
  };

  if (Offset < SSERegBitSize) {
    // Desired data lies within the lower 128-bit lane, so we
    // can treat the operation as a 128-bit operation, even
    // when acting on larger register sizes.
    PerformMove(Vector, Op->Index);
  } else {
    LOGMAN_THROW_A_FMT(Is256Bit, "Can't perform 256-bit extraction with op side: {}", OpSize);
    LOGMAN_THROW_A_FMT(Offset < AVXRegBitSize, "Trying to extract element outside bounds of register. Offset={}, Index={}", Offset, Op->Index);

    // Move the upper 128-bit lane down into VTMP1 in a single unpredicated instruction.
    dup(ARMEmitter::SubRegSize::i128Bit, VTMP1.Z(), Vector.Z(), 1);

    // Sanitize the zero-based index to work on the now-moved
    // upper half of the vector.
    const auto SanitizedIndex = [OpSize, Op] {
      switch (OpSize) {
      case IR::OpSize::i8Bit: return Op->Index - 16;
      case IR::OpSize::i16Bit: return Op->Index - 8;
      case IR::OpSize::i32Bit: return Op->Index - 4;
      case IR::OpSize::i64Bit: return Op->Index - 2;
      default: LOGMAN_MSG_A_FMT("Unhandled OpSize: {}", OpSize); return 0;
      }
    }();

    // Move the value from the now-low-lane data.
    PerformMove(VTMP1, SanitizedIndex);
  }
}

DEF_OP(Float_ToGPR_ZS) {
  // FP -> GPR fcvtzs writes a GPR (unaffected by FPCR.NEP) and produces identical
  // values and FPSR flags under FPCR.AH=0/1.
  auto Op = IROp->C<IR::IROp_Float_ToGPR_ZS>();

  ARMEmitter::Register Dst = GetReg(Node);
  ARMEmitter::VRegister Src = GetVReg(Op->Scalar);

  if (Op->SrcElementSize == IR::OpSize::i64Bit) {
    fcvtzs(ConvertSize(IROp), Dst, Src.D());
  } else {
    fcvtzs(ConvertSize(IROp), Dst, Src.S());
  }
}

DEF_OP(FCmp) {
  EnsureAFPActive();
  auto Op = IROp->C<IR::IROp_FCmp>();
  const auto EmitSubSize = Op->ElementSize == IR::OpSize::i64Bit ? ARMEmitter::ScalarRegSize::i64Bit : ARMEmitter::ScalarRegSize::i32Bit;

  ARMEmitter::VRegister Scalar1 = GetVReg(Op->Scalar1);

  uint64_t Const {};
  if (IsInlineConstant(Op->Scalar2, &Const)) {
    LOGMAN_THROW_A_FMT(Const == 0, "FCmp only supports #0.0 inline constant");
    if (Op->ElementSize == IR::OpSize::i64Bit) {
      fcmp(Scalar1.D());
    } else {
      fcmp(Scalar1.S());
    }
  } else {
    ARMEmitter::VRegister Scalar2 = GetVReg(Op->Scalar2);
    fcmp(EmitSubSize, Scalar1, Scalar2);
  }
}

} // namespace FEXCore::CPU
