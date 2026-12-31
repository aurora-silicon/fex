// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
$end_info$
*/

#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/Passes/LoopInvariantHoist.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/RegisterAllocationData.h"
#include "Interface/IR/Passes.h"
#include "Interface/Core/CPUID.h"
#include "Interface/Core/JIT/LazyAFPAnalysis.h"
#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>

using namespace FEXCore;

namespace FEXCore::IR {
namespace {
  // One bit for each register by the raw value of PhysicalRegister, so that a set of registers fits in one host register. The lower half is
  // for general purpose registers and the upper half for vector registers. In each half, the registers that this pass hands out count up from
  // the lowest bit, and the statically allocated ones count down from the highest. What isn't a register has no bit, so it's in no set.
  constexpr auto RegisterBits = [] {
    std::array<uint64_t, 256> Bits {};
    for (uint32_t Reg = 0; Reg < 32; ++Reg) {
      Bits[FEXCore::ToUnderlying(IR::RegClass::GPR) << 5 | Reg] = 1ULL << Reg;
      Bits[FEXCore::ToUnderlying(IR::RegClass::GPRFixed) << 5 | Reg] = 1ULL << (31 - Reg);
      Bits[FEXCore::ToUnderlying(IR::RegClass::FPR) << 5 | Reg] = 1ULL << (32 + Reg);
      Bits[FEXCore::ToUnderlying(IR::RegClass::FPRFixed) << 5 | Reg] = 1ULL << (63 - Reg);
    }
    return Bits;
  }();

  IR::RegClass GetRegClassFromNode(const IR::IROp_Header* IROp) {
    const auto Class = IR::GetRegClass(IROp->Op);
    if (Class != IR::RegClass::Complex) {
      return Class;
    }

    // Complex register class handling
    switch (IROp->Op) {
    case IR::OP_LOADCONTEXT: return IROp->C<IR::IROp_LoadContext>()->Class;
    case IR::OP_LOADREGISTER: return IROp->C<IR::IROp_LoadRegister>()->Class;
    case IR::OP_LOADCONTEXTINDEXED: return IROp->C<IR::IROp_LoadContextIndexed>()->Class;
    case IR::OP_LOADMEM:
    case IR::OP_LOADMEMTSO: return IROp->C<IR::IROp_LoadMem>()->Class;
    case IR::OP_FILLREGISTER: return IROp->C<IR::IROp_FillRegister>()->Class;
    default: return IR::RegClass::Invalid;
    }
  }

  // Returns the tied source index for ops whose ARM64 codegen is strictly destructive on
  // the tied operand and must copy through a scratch temp (2 moves) if Dst != TiedSrc
  // and Dst aliases another source. Choosing a free non-fixed TiedSrc instead eliminates
  // the scratch copy (leaving at most 1 move at the subsequent StoreRegister).
  static int GetDestructiveTiedSource(const IROp_Header* IROp) {
    switch (IROp->Op) {
    case IR::OP_VFMLA:
    case IR::OP_VFNMLA:
    case IR::OP_VFMLS:
    case IR::OP_VFNMLS:
      // Scalar fmadd/fmsub/fnmsub/fnmadd are 4-operand non-destructive; SVE256 uses 1-insn fmla/fmad on any operand.
      return (IROp->ElementSize == IROp->Size || IROp->Size == OpSize::i256Bit) ? -1 : 2;
    case IR::OP_VFMLAELEMENT:
    case IR::OP_VFNMLAELEMENT:
    case IR::OP_VFMLSELEMENT:
    case IR::OP_VFNMLSELEMENT:
    case IR::OP_VSQRDMLAH:
    case IR::OP_VSMLAL:
    case IR::OP_VSMLAL2:
    case IR::OP_VMLA:
    case IR::OP_VMLS:
    case IR::OP_VMLAELEMENT:
    case IR::OP_VMLSELEMENT: return 2;
    case IR::OP_VUABAL:
    case IR::OP_VANDIMM: return 0;
    case IR::OP_VORN:
    case IR::OP_VADDP:
    case IR::OP_VFADDP: return IROp->Size == OpSize::i256Bit ? 0 : -1;
    case IR::OP_VINSELEMENT:
      // 256-bit SVE uses non-destructive SEL; 128-bit 64-bit element uses ZIP1/ZIP2 or opposite-lane INS.
      return (IROp->Size == OpSize::i256Bit || IROp->ElementSize == OpSize::i64Bit) ? -1 : 0;
    case IR::OP_VBSL:
      // 256-bit SVE BSL is destructive on VectorTrue (Args[1]); <=128-bit BSL/BIT/BIF handles all operands.
      return IROp->Size == OpSize::i256Bit ? 1 : -1;
    case IR::OP_VFCADD: return IROp->Size == OpSize::i256Bit ? 0 : -1;
    case IR::OP_VFADDSCALARINSERT:
    case IR::OP_VFSUBSCALARINSERT:
    case IR::OP_VFMULSCALARINSERT:
    case IR::OP_VFDIVSCALARINSERT:
    case IR::OP_VFMINSCALARINSERT:
    case IR::OP_VFMAXSCALARINSERT:
    case IR::OP_VFCMPSCALARINSERT:
    case IR::OP_VFSQRTSCALARINSERT:
    case IR::OP_VFRSQRTSCALARINSERT:
    case IR::OP_VFRECPSCALARINSERT:
    case IR::OP_VFTOFSCALARINSERT:
    case IR::OP_VFTOISCALARINSERT:
    case IR::OP_VFMLASCALARINSERT:
    case IR::OP_VFMLSSCALARINSERT:
    case IR::OP_VFNMLASCALARINSERT:
    case IR::OP_VFNMLSSCALARINSERT:
      // Non-64-bit scalar insert with Dst != Upper must copy through VTMP1 + mov + ins.
      return (IROp->Size != IROp->ElementSize && IROp->ElementSize != OpSize::i64Bit) ? 0 : -1;
    case IR::OP_VSTOFVECTORINSERT:
      return (IROp->Size != IROp->ElementSize && IROp->ElementSize != OpSize::i64Bit && !IROp->C<IR::IROp_VSToFVectorInsert>()->HasTwoElements) ?
               0 :
               -1;
    case IR::OP_VEXTR:
      if (IROp->Size == OpSize::i256Bit) {
        const auto* Extr = IROp->C<IR::IROp_VExtr>();
        return Extr->Index < IR::OpSizeToSize(IROp->Size) ? 1 : -1;
      }
      return -1;
    case IR::OP_VUSHL: return (IROp->Size == OpSize::i256Bit && !IROp->C<IR::IROp_VUShl>()->RangeCheck) ? 0 : -1;
    case IR::OP_VUSHR: return (IROp->Size == OpSize::i256Bit && !IROp->C<IR::IROp_VUShr>()->RangeCheck) ? 0 : -1;
    case IR::OP_VSSHR: return (IROp->Size == OpSize::i256Bit && !IROp->C<IR::IROp_VSShr>()->RangeCheck) ? 0 : -1;
    case IR::OP_VUSDOT:
    case IR::OP_VSDOT:
    case IR::OP_VSADALP:
    case IR::OP_VFCVTN2:
    case IR::OP_VBFCVTN2:
    case IR::OP_VSQXTN2:
    case IR::OP_VSQXTUN2:
    case IR::OP_VUSHRNI2:
    case IR::OP_VTBX1:
    case IR::OP_BFI:
    case IR::OP_BFXIL:
    case IR::OP_VSHA1C:
    case IR::OP_VSHA1M:
    case IR::OP_VSHA1P:
    case IR::OP_VSHA1SU0:
    case IR::OP_VSHA1SU1:
    case IR::OP_VSHA256H:
    case IR::OP_VSHA256H2:
    case IR::OP_VSHA256U0:
    case IR::OP_VSHA256U1: return 0;
    default: return -1;
    }
  }

  // Returns up to 3 candidate tied source indices whose coalescing with Dst eliminates
  // a move (in preference order). For ops that are non-destructive for the given size,
  // returns 0.
  static int GetTiedCandidates(const IROp_Header* IROp, int (&Out)[3]) {
    switch (IROp->Op) {
    case IR::OP_VBSL:
      if (IROp->Size == OpSize::i256Bit) {
        Out[0] = 1; // SVE256 BSL is destructive on VectorTrue.
        return 1;
      }
      Out[0] = 0; // VectorMask (bsl)
      Out[1] = 1; // VectorTrue (bif)
      Out[2] = 2; // VectorFalse (bit)
      return 3;
    case IR::OP_VBLENDMASK:
      Out[0] = 0; // VectorFalse (bit)
      Out[1] = 1; // VectorTrue (bif)
      Out[2] = 2; // VectorMask (bsl)
      return 3;
    case IR::OP_VBLENDIMM:
      // SVE SEL handles distinct destinations in a single instruction.
      return 0;
    case IR::OP_VFMIN:
    case IR::OP_VFMAX:
      if (IROp->Size == OpSize::i256Bit) {
        // SVE256 uses non-destructive FCMGT + SEL.
        return 0;
      }
      Out[0] = 0;
      Out[1] = 1;
      return 2;
    case IR::OP_VAESENC:
    case IR::OP_VAESENCLAST:
    case IR::OP_VAESDEC:
    case IR::OP_VAESDECLAST:
    case IR::OP_VAESKEYGENASSIST:
      Out[0] = 0; // State / Src
      Out[1] = 2; // ZeroReg / PreXor (AESE/AESD is commutative in Args[0], Args[2])
      return 2;
    case IR::OP_VINSELEMENT:
      if (IROp->Size == OpSize::i256Bit) {
        // SVE256 uses non-destructive SEL.
        return 0;
      }
      if (IROp->ElementSize == OpSize::i64Bit) {
        const auto* Ins = IROp->C<IR::IROp_VInsElement>();
        if (Ins->DestIdx != Ins->SrcIdx) {
          // ZIP1 / ZIP2 is non-destructive for any Dst.
          return 0;
        }
        Out[0] = 0;
        Out[1] = 1;
        return 2;
      }
      Out[0] = 0;
      return 1;
    case IR::OP_VINSGPR:
      // 256-bit VInsGPR !InUpperLane uses AdvSIMD INS on Dst before SPLICE from DestVector,
      // so Dst must not alias DestVector on 256-bit.
      if (IROp->Size == OpSize::i256Bit) {
        return 0;
      }
      Out[0] = 0;
      return 1;
    case IR::OP_VFMLA:
    case IR::OP_VFNMLA:
    case IR::OP_VFMLS:
    case IR::OP_VFNMLS:
      if (IROp->Size == IROp->ElementSize) {
        // Scalar fmadd/fmsub/fnmsub/fnmadd are 4-operand and non-destructive.
        return 0;
      }
      if (IROp->Size == OpSize::i256Bit) {
        // SVE256 has 1-insn fmla/fnmls (Addend) and fmad/fnmsb (Vector1/Vector2).
        Out[0] = 2;
        Out[1] = 0;
        Out[2] = 1;
        return 3;
      }
      Out[0] = 2;
      return 1;
    case IR::OP_VFCADD:
    case IR::OP_VORN:
    case IR::OP_VADDP:
    case IR::OP_VFADDP:
      if (IROp->Size == OpSize::i256Bit) {
        Out[0] = 0;
        return 1;
      }
      return 0;
    case IR::OP_VXAR:
      // SVE XAR is commutative in LHS (Args[0]) and RHS (Args[1]).
      Out[0] = 0;
      Out[1] = 1;
      return 2;
    case IR::OP_VFDIV:
    case IR::OP_VUMIN:
    case IR::OP_VSMIN:
    case IR::OP_VUMAX:
    case IR::OP_VSMAX:
    case IR::OP_VURAVG:
      if (IROp->Size == OpSize::i256Bit) {
        // SVE256 supports fdiv/fdivr and commutative min/max/uravg with either operand tied to Dst.
        Out[0] = 0;
        Out[1] = 1;
        return 2;
      }
      return 0;
    case IR::OP_VEXTR:
      if (IROp->Size == OpSize::i256Bit) {
        const auto* Extr = IROp->C<IR::IROp_VExtr>();
        Out[0] = Extr->Index < IR::OpSizeToSize(IROp->Size) ? 1 : 0;
        return 1;
      }
      return 0;
    case IR::OP_VFADDSCALARINSERT:
    case IR::OP_VFSUBSCALARINSERT:
    case IR::OP_VFMULSCALARINSERT:
    case IR::OP_VFDIVSCALARINSERT:
    case IR::OP_VFMINSCALARINSERT:
    case IR::OP_VFMAXSCALARINSERT:
    case IR::OP_VFCMPSCALARINSERT:
    case IR::OP_VFSQRTSCALARINSERT:
    case IR::OP_VFRSQRTSCALARINSERT:
    case IR::OP_VFRECPSCALARINSERT:
    case IR::OP_VFTOFSCALARINSERT:
    case IR::OP_VSTOFVECTORINSERT:
    case IR::OP_VSTOFGPRINSERT:
    case IR::OP_VFTOISCALARINSERT:
    case IR::OP_VFMLASCALARINSERT:
    case IR::OP_VFMLSSCALARINSERT:
    case IR::OP_VFNMLASCALARINSERT:
    case IR::OP_VFNMLSSCALARINSERT:
      if (IROp->Size == IROp->ElementSize) {
        // Narrowed scalar op is non-destructive.
        return 0;
      }
      Out[0] = 0;
      return 1;
    default:
      if (const int TiedIdx = IR::TiedSource_[IROp->Op]; TiedIdx >= 0) {
        Out[0] = TiedIdx;
        return 1;
      }
      return 0;
    }
  }

  // Returns the bitmask of dynamic registers of Class that should be avoided when picking
  // a fallback register in ChooseReg to prevent unnecessary scratch-temp (VTMP1/VTMP2) bounces.
  static uint32_t GetAliasingConflictMask(const IROp_Header* IROp, int NumArgs, RegClass Class) {
    uint32_t ConflictMask = 0;
    const auto AddConflictArg = [&](int ArgIdx) {
      if (IROp->Args[ArgIdx].IsImmediate()) {
        const auto SrcReg = PhysicalRegister(IROp->Args[ArgIdx]);
        if (SrcReg.AsRegClass() == Class) {
          ConflictMask |= 1U << SrcReg.Reg;
        }
      }
    };

    if (const int TiedIdx = GetDestructiveTiedSource(IROp); TiedIdx >= 0) {
      for (int s = 0; s < NumArgs; ++s) {
        if (s != TiedIdx) {
          AddConflictArg(s);
        }
      }
      return ConflictMask;
    }

    switch (IROp->Op) {
    case IR::OP_VAESENC:
    case IR::OP_VAESENCLAST:
    case IR::OP_VAESDEC:
    case IR::OP_VAESDECLAST:
    case IR::OP_VAESKEYGENASSIST:
      // Only Args[1] (Key / KeyGenTBLSwizzle) causes a scratch move; Args[0] and Args[2] are commutative.
      AddConflictArg(1);
      break;
    case IR::OP_VRSHRNPAIR:
      if (IROp->Size == OpSize::i128Bit) {
        // Lower-half narrow writes Dst before reading VectorUpper.
        AddConflictArg(1);
      }
      break;
    case IR::OP_VSQXTNPAIR:
    case IR::OP_VSQXTUNPAIR:
      if (IROp->Size == OpSize::i128Bit && IROp->Args[0].NodeOffset != IROp->Args[1].NodeOffset) {
        // Lower-half narrow writes Dst before reading VectorUpper.
        AddConflictArg(1);
      }
      break;
    case IR::OP_VSADDLP:
      if (IROp->Size == OpSize::i256Bit) {
        AddConflictArg(0);
      }
      break;
    case IR::OP_VINSGPR:
      if (IROp->Size == OpSize::i256Bit) {
        AddConflictArg(0);
      }
      break;
    case IR::OP_CAS:
      AddConflictArg(1);
      AddConflictArg(2);
      break;
    case IR::OP_VSTRINGEQUALORDERED:
      // Keeps Acc in TMP4 when Dst == Inv2.
      AddConflictArg(3);
      break;
    case IR::OP_VFADDSCALARINSERT:
    case IR::OP_VFSUBSCALARINSERT:
    case IR::OP_VFMULSCALARINSERT:
    case IR::OP_VFDIVSCALARINSERT:
    case IR::OP_VFMINSCALARINSERT:
    case IR::OP_VFMAXSCALARINSERT:
    case IR::OP_VFCMPSCALARINSERT:
    case IR::OP_VFSQRTSCALARINSERT:
    case IR::OP_VFRSQRTSCALARINSERT:
    case IR::OP_VFRECPSCALARINSERT:
    case IR::OP_VFTOFSCALARINSERT:
    case IR::OP_VSTOFVECTORINSERT:
    case IR::OP_VFTOISCALARINSERT:
      // Avoid Dst == Vector2 when upper lanes must be merged from Vector1.
      if (IROp->Size != IROp->ElementSize) {
        AddConflictArg(1);
      }
      break;
    case IR::OP_VMADDUBS:
      // Uses VTMP2 when Dst == OddMinusEven.
      AddConflictArg(2);
      break;
    case IR::OP_VMADDUBSWD:
      // Uses VTMP1 when Dst aliases Vector or Bytes.
      AddConflictArg(0);
      AddConflictArg(1);
      break;
    case IR::OP_VLOADVECTORMASKED:
      // AdvSIMD i8/i16/i128 masked load uses VTMP1 when Dst == Mask.
      if (IROp->Size == OpSize::i128Bit && IROp->ElementSize != OpSize::i32Bit && IROp->ElementSize != OpSize::i64Bit) {
        AddConflictArg(0);
      }
      break;
    case IR::OP_ATOMICSWAP:
    case IR::OP_ATOMICFETCHADD:
    case IR::OP_ATOMICFETCHSUB:
    case IR::OP_ATOMICFETCHAND:
    case IR::OP_ATOMICFETCHCLR:
    case IR::OP_ATOMICFETCHOR:
    case IR::OP_ATOMICFETCHXOR:
      // LL/SC path uses TMP2 + extra mov when Dst aliases Value (Args[0]) or Addr (Args[1]).
      AddConflictArg(0);
      AddConflictArg(1);
      break;
    case IR::OP_ATOMICFETCHNEG:
      // Both LSE CAS loop and LL/SC use TMP2 when Dst == Addr.
      AddConflictArg(0);
      break;
    default: break;
    }
    return ConflictMask;
  }

  // If Reg (the SRA PreferredReg) aliases a non-tied source of a destructive op and
  // a free non-fixed tied source is available, redirect Dst to that tied source to
  // eliminate a 2-move VTMP1 scratch bounce.
  static PhysicalRegister GetDestructiveTiedRedirect(const IROp_Header* IROp, int NumArgs, PhysicalRegister Reg, uint64_t FreeRegs) {
    const int TiedIdx = GetDestructiveTiedSource(IROp);
    if (TiedIdx < 0) {
      return PhysicalRegister::Invalid();
    }

    const auto IsFreeDynamic = [&](PhysicalRegister Cand) {
      return !Cand.IsInvalid() && Cand != Reg && Cand.AsRegClass() != RegClass::GPRFixed && Cand.AsRegClass() != RegClass::FPRFixed &&
             (FreeRegs & RegisterBits[Cand.Raw]) != 0;
    };

    switch (IROp->Op) {
    case IR::OP_VFMLS:
    case IR::OP_VFNMLS:
    case IR::OP_VFMLSELEMENT:
    case IR::OP_VFNMLSELEMENT: {
      if (!IROp->Args[TiedIdx].IsImmediate()) {
        return PhysicalRegister::Invalid();
      }
      const auto TiedReg = PhysicalRegister(IROp->Args[TiedIdx]);
      if (!IsFreeDynamic(TiedReg)) {
        return PhysicalRegister::Invalid();
      }
      // On non-SVE AdvSIMD, fneg(Addend) writes Dst before fmla/fmls reads Vector1/Vector2,
      // so redirecting to TiedReg is only safe/profitable when TiedReg does not alias Vector1/Vector2.
      bool RegAliasesOther = false;
      for (int s = 0; s < 2; ++s) {
        if (IROp->Args[s].IsImmediate()) {
          const auto Other = PhysicalRegister(IROp->Args[s]);
          if (Other == TiedReg) {
            return PhysicalRegister::Invalid();
          }
          if (Other == Reg) {
            RegAliasesOther = true;
          }
        }
      }
      return RegAliasesOther ? TiedReg : PhysicalRegister::Invalid();
    }
    default: {
      if (!IROp->Args[TiedIdx].IsImmediate()) {
        return PhysicalRegister::Invalid();
      }
      const auto TiedReg = PhysicalRegister(IROp->Args[TiedIdx]);
      if (!IsFreeDynamic(TiedReg)) {
        return PhysicalRegister::Invalid();
      }
      for (int s = 0; s < NumArgs; ++s) {
        if (s != TiedIdx && IROp->Args[s].IsImmediate() && PhysicalRegister(IROp->Args[s]) == Reg) {
          return TiedReg;
        }
      }
      return PhysicalRegister::Invalid();
    }
    }
  }

  // What the two passes over a block ask about every op, so that they only have to look it up once.
  enum OpTrait : uint32_t {
    // Loads a statically allocated register.
    TRAIT_SRA_LOAD = 1U << 0,
    // A preference that got propagated through a tied source must not be hoisted across this op.
    TRAIT_ENDS_CHAINS = 1U << 1,
    // Only exists for the register allocator, IsTrivial can be true.
    TRAIT_MAYBE_TRIVIAL = 1U << 2,
    // TryPostRAMerge can merge two of these in a row.
    TRAIT_MERGES_WITH_SAME = 1U << 3,
    // TryPostRAMerge can do something with this op after any op.
    TRAIT_MERGES_WITH_ANY = 1U << 4,
    // Stores a statically allocated register. The value is the first argument.
    TRAIT_SRA_STORE = 1U << 5,
    TRAIT_SRA = TRAIT_SRA_LOAD | TRAIT_SRA_STORE,
    // Can fault with the state of the guest at that point. No store of a guest register must be hoisted across it.
    TRAIT_CAN_FAULT = 1U << 6,
    // An op that can fault and writes registers which are its arguments.
    TRAIT_WRITES_ARGUMENTS = 1U << 7,
    // Has a result, which needs a register.
    TRAIT_HAS_DEST = 1U << 8,
    // The register that the result should get is also good for the tied source, see GetPropagatableTiedSource.
    TRAIT_PROPAGATES = 1U << 9,
    // Can be a move that TryPostRAMerge removes, see KillMove.
    TRAIT_MOVE = 1U << 10,
    TRAIT_INLINE_CONSTANT = 1U << 11,
    TRAIT_GUEST_OPCODE = 1U << 12,
    // OP_ALLOCATEGPR, OP_ALLOCATEGPRAFTER, or OP_ALLOCATEFPR.
    TRAIT_IS_ALLOCATE = 1U << 13,
    // LazyAFPAnalysis::Effect (0=None, 1=Needs, 2=Disables), 2 bits [14:15].
    TRAIT_LAZY_AFP_SHIFT = 14,
    TRAIT_LAZY_AFP_MASK = 3U,
    // Tied source index + 1 (0 if none), 3 bits [16:18].
    TRAIT_TIED_SHIFT = 16,
    TRAIT_TIED_MASK = 7U,
    // Static RegClass (IR::GetRegClass(Op)), 3 bits [19:21].
    TRAIT_CLASS_SHIFT = 19,
    TRAIT_CLASS_MASK = 7U,
    // Can open or match a post-RA spill/mem/context pair window.
    TRAIT_PAIR_CANDIDATE = 1U << 22,
    // The number of arguments is in the bits above [23:31].
    TRAIT_ARGS_SHIFT = 23,
  };

  constexpr auto OpTraits = [] {
    static_assert(IR::NumClasses <= 8, "RegClass must fit in 3 trait bits");
    std::array<uint32_t, IR::OP_LAST + 1> Traits {};
    for (size_t Op = 0; Op < Traits.size(); ++Op) {
      const uint32_t NumArgs = IR::IRRAArgs[Op];
      Traits[Op] |= NumArgs << TRAIT_ARGS_SHIFT;
      if (uint32_t(Traits[Op]) >> TRAIT_ARGS_SHIFT != NumArgs) {
        // Too many for the bits that are left. This isn't a constant expression, so it doesn't compile.
        std::abort();
      }
      const uint32_t ClassRaw = FEXCore::ToUnderlying(IR::IRRegClasses[Op]);
      Traits[Op] |= (ClassRaw & TRAIT_CLASS_MASK) << TRAIT_CLASS_SHIFT;
      if (IR::IRDest[Op]) {
        Traits[Op] |= TRAIT_HAS_DEST;
      }
      const int TiedIdx = IR::TiedSource_[Op];
      if (TiedIdx >= 0) {
        if (TiedIdx + 1 > int(TRAIT_TIED_MASK)) {
          std::abort();
        }
        Traits[Op] |= uint32_t(TiedIdx + 1) << TRAIT_TIED_SHIFT;
        if (TiedIdx < int(NumArgs) && !IR::HasSideEffects_[Op] && !IR::CanFault_[Op]) {
          Traits[Op] |= TRAIT_PROPAGATES;
        }
      }
      if (IR::HasSideEffects_[Op]) {
        Traits[Op] |= TRAIT_ENDS_CHAINS;
      }
      if (IR::CanFault_[Op]) {
        Traits[Op] |= TRAIT_CAN_FAULT;
      }
      const uint32_t LazyAFP = FEXCore::ToUnderlying(CPU::ClassifyLazyAFP(IR::IROps(Op)));
      Traits[Op] |= (LazyAFP & TRAIT_LAZY_AFP_MASK) << TRAIT_LAZY_AFP_SHIFT;
    }
    // 256-bit SVE destructive ops that are non-destructive on <=128-bit AdvSIMD,
    // plus scalar FP insert ops that preserve upper bits from Args[0] (Vector1).
    for (auto Op : {IR::OP_VFCADD,
                    IR::OP_VORN,
                    IR::OP_VADDP,
                    IR::OP_VFADDP,
                    IR::OP_VFDIV,
                    IR::OP_VUMIN,
                    IR::OP_VSMIN,
                    IR::OP_VUMAX,
                    IR::OP_VSMAX,
                    IR::OP_VURAVG,
                    IR::OP_VFADDSCALARINSERT,
                    IR::OP_VFSUBSCALARINSERT,
                    IR::OP_VFMULSCALARINSERT,
                    IR::OP_VFDIVSCALARINSERT,
                    IR::OP_VFMINSCALARINSERT,
                    IR::OP_VFMAXSCALARINSERT,
                    IR::OP_VFCMPSCALARINSERT,
                    IR::OP_VFSQRTSCALARINSERT,
                    IR::OP_VFRSQRTSCALARINSERT,
                    IR::OP_VFRECPSCALARINSERT,
                    IR::OP_VFTOFSCALARINSERT,
                    IR::OP_VSTOFVECTORINSERT,
                    IR::OP_VSTOFGPRINSERT,
                    IR::OP_VFTOISCALARINSERT}) {
      Traits[Op] |= TRAIT_PROPAGATES;
    }
    for (auto Op : {IR::OP_LOADMEMPAIR, IR::OP_VLOADVECTORMASKEDPAIR, IR::OP_VLOADVECTORGATHERMASKEDPAIR, IR::OP_POP, IR::OP_POPTWO,
                    IR::OP_MEMCPY, IR::OP_REPSCAS, IR::OP_REPCMPS, IR::OP_CASPAIR, IR::OP_DIV, IR::OP_UDIV}) {
      Traits[Op] |= TRAIT_WRITES_ARGUMENTS;
    }
    for (auto Op : {IR::OP_GUESTOPCODE, IR::OP_STOREMEM, IR::OP_STOREMEMTSO}) {
      Traits[Op] |= TRAIT_ENDS_CHAINS;
    }
    // Pure single-instruction loads do not write Dst before faulting, so they may
    // consume a chained SRA preference (if no later op in the guest instruction can
    // fault) while TRAIT_CAN_FAULT still clears ChainedPreferences immediately after
    // validating the load so nothing earlier can coalesce across it.
    for (auto Op : {IR::OP_LOADMEM, IR::OP_LOADMEMTSO, IR::OP_LOADMEMSIGNED}) {
      Traits[Op] &= ~TRAIT_ENDS_CHAINS;
    }
    for (auto Op : {IR::OP_LOADREGISTER, IR::OP_LOADPF, IR::OP_LOADAF}) {
      Traits[Op] |= TRAIT_SRA_LOAD | TRAIT_MAYBE_TRIVIAL;
    }
    for (auto Op : {IR::OP_STOREREGISTER, IR::OP_STOREPF, IR::OP_STOREAF}) {
      Traits[Op] |= TRAIT_SRA_STORE | TRAIT_MAYBE_TRIVIAL;
    }
    for (auto Op : {IR::OP_ALLOCATEGPR, IR::OP_ALLOCATEGPRAFTER, IR::OP_ALLOCATEFPR}) {
      Traits[Op] |= TRAIT_MAYBE_TRIVIAL | TRAIT_IS_ALLOCATE;
    }
    Traits[IR::OP_RMWHANDLE] |= TRAIT_MAYBE_TRIVIAL;
    for (auto Op : {IR::OP_PUSH, IR::OP_POP}) {
      Traits[Op] |= TRAIT_MERGES_WITH_SAME;
    }
    for (auto Op : {IR::OP_DIV, IR::OP_UDIV, IR::OP_XGETBV}) {
      Traits[Op] |= TRAIT_MERGES_WITH_ANY;
    }
    for (auto Op : {IR::OP_BFE, IR::OP_STOREREGISTER}) {
      Traits[Op] |= TRAIT_MOVE;
    }
    Traits[IR::OP_INLINECONSTANT] |= TRAIT_INLINE_CONSTANT;
    Traits[IR::OP_GUESTOPCODE] |= TRAIT_GUEST_OPCODE;
    for (auto Op : {IR::OP_SPILLREGISTER, IR::OP_FILLREGISTER, IR::OP_LOADMEM, IR::OP_STOREMEM, IR::OP_LOADCONTEXT, IR::OP_STORECONTEXT}) {
      Traits[Op] |= TRAIT_PAIR_CANDIDATE;
    }

    // The walks over a block have short paths for the most common ops, which leave out what these don't have. StoreRegister has a
    // destination, but its register is set when it's created, so there is nothing to allocate for it.
    for (const auto Trait : Traits) {
      const uint32_t NumArgs = Trait >> TRAIT_ARGS_SHIFT;
      if ((Trait & TRAIT_SRA_LOAD) && (NumArgs != 0 || !(Trait & TRAIT_HAS_DEST))) {
        std::abort();
      }
      if ((Trait & TRAIT_SRA_STORE) && (NumArgs != 1 || (Trait & (TRAIT_CAN_FAULT | TRAIT_PROPAGATES)))) {
        std::abort();
      }
      if ((Trait & (TRAIT_INLINE_CONSTANT | TRAIT_GUEST_OPCODE)) &&
          (NumArgs != 0 || (Trait & (TRAIT_HAS_DEST | TRAIT_CAN_FAULT)) || !(Trait & TRAIT_ENDS_CHAINS))) {
        std::abort();
      }
      if ((Trait & (TRAIT_SRA | TRAIT_INLINE_CONSTANT | TRAIT_GUEST_OPCODE)) && ((Trait >> TRAIT_LAZY_AFP_SHIFT) & TRAIT_LAZY_AFP_MASK) != 0) {
        std::abort();
      }
    }
    return Traits;
  }();

  // Fail-closed compile-time table of ops that may clobber rematerializable CPUState fields.
  // OP_STORECONTEXT, OP_STORECONTEXTPAIR, OP_CONTEXTCLEAR, and OP_STOREMEM are handled with
  // range/ToContext precision before consulting this table.
  constexpr auto OpMayClobberContext = [] {
    std::array<bool, IR::OP_LAST + 1> Clobbers {};
    for (size_t Op = 0; Op < Clobbers.size(); ++Op) {
      Clobbers[Op] = IR::HasSideEffects_[Op];
    }
    for (auto Op : {
           IR::OP_FORMCONTEXTADDRESS,
           IR::OP_PROCESSORID,
           IR::OP_VPCMPESTRX,
           IR::OP_VPCMPISTRX,
           IR::OP_READSTACKVALUE,
           IR::OP_STACKVALIDTAG,
           IR::OP_F64ATAN,
           IR::OP_F64FPREM,
           IR::OP_F64FPREM1,
           IR::OP_F64SCALE,
           IR::OP_F64F2XM1,
           IR::OP_F64FYL2X,
           IR::OP_F64FYL2XP1,
           IR::OP_F64TAN,
           IR::OP_F64SIN,
           IR::OP_F64COS,
           IR::OP_F80ADD,
           IR::OP_F80SUB,
           IR::OP_F80MUL,
           IR::OP_F80DIV,
           IR::OP_F80ATAN,
           IR::OP_F80SCALE,
           IR::OP_F80CVT,
           IR::OP_F80CVTINT,
           IR::OP_F80CVTTO,
           IR::OP_F80CVTTOINT,
           IR::OP_F80ROUND,
           IR::OP_F80F2XM1,
           IR::OP_F80TAN,
           IR::OP_F80SIN,
           IR::OP_F80COS,
           IR::OP_F80SQRT,
           IR::OP_F80XTRACT_EXP,
           IR::OP_F80XTRACT_SIG,
           IR::OP_F80STACKTEST,
           IR::OP_F80CMPSTACK,
           IR::OP_F80CMP,
           IR::OP_F80BCDLOAD,
           IR::OP_F80BCDSTORE,
           IR::OP_F80FYL2X,
           IR::OP_F80FYL2XP1,
         }) {
      Clobbers[Op] = true;
    }
    for (auto Op : {
           IR::OP_DUMMY,
           IR::OP_BEGINBLOCK,
           IR::OP_INVALIDATEFLAGS,
           IR::OP_ENDBLOCK,
           IR::OP_GUESTOPCODE,
           IR::OP_SETROUNDINGMODE,
           IR::OP_PUSHROUNDINGMODE,
           IR::OP_POPROUNDINGMODE,
           IR::OP_YIELD,
           IR::OP_WFET,
           IR::OP_JUMP,
           IR::OP_CONDJUMP,
           IR::OP_SWITCHJUMP,
           IR::OP_EXITFUNCTION,
           IR::OP_STOREREGISTER,
           IR::OP_STOREPF,
           IR::OP_STOREAF,
           IR::OP_LOADCONTEXTPAIR,
           IR::OP_SPILLREGISTER,
           IR::OP_SPILLREGISTERPAIR,
           IR::OP_FILLREGISTERPAIR,
           IR::OP_APFLGFROMCOMPARE,
           IR::OP_STORENZCV,
           IR::OP_STOREAPFLG,
           IR::OP_LOADMEM,
           IR::OP_LOADMEMSIGNED,
           IR::OP_LOADMEMPAIR,
           IR::OP_STOREMEMPAIR,
           IR::OP_STOREMEMX87SVEOPTPREDICATE,
           IR::OP_LOADMEMTSO,
           IR::OP_STOREMEMTSO,
           IR::OP_VLOADVECTORMASKED,
           IR::OP_VLOADVECTORMASKEDPAIR,
           IR::OP_VSTOREVECTORMASKED,
           IR::OP_VSTOREVECTORMASKEDPAIR,
           IR::OP_VLOADVECTORGATHERMASKED,
           IR::OP_VLOADVECTORGATHERMASKEDPAIR,
           IR::OP_VLOADVECTORGATHERMASKEDQPS,
           IR::OP_VLOADVECTORELEMENT,
           IR::OP_VSTOREVECTORELEMENT,
           IR::OP_PUSH,
           IR::OP_PUSHTWO,
           IR::OP_RMWHANDLE,
           IR::OP_POP,
           IR::OP_POPTWO,
           IR::OP_MEMSET,
           IR::OP_MEMCPY,
           IR::OP_REPSCAS,
           IR::OP_REPCMPS,
           IR::OP_CACHELINECLEAR,
           IR::OP_CACHELINECLEAN,
           IR::OP_CACHELINEZERO,
           IR::OP_FENCE,
           IR::OP_PREFETCH,
           IR::OP_VSTORENONTEMPORAL,
           IR::OP_VSTORENONTEMPORALPAIR,
           IR::OP_VLOADNONTEMPORAL,
           IR::OP_CAS,
           IR::OP_CASPAIR,
           IR::OP_ATOMICSWAP,
           IR::OP_ATOMICFETCHADD,
           IR::OP_ATOMICFETCHSUB,
           IR::OP_ATOMICFETCHAND,
           IR::OP_ATOMICFETCHCLR,
           IR::OP_ATOMICFETCHOR,
           IR::OP_ATOMICFETCHXOR,
           IR::OP_ATOMICFETCHNEG,
           IR::OP_TELEMETRYSETVALUE,
           IR::OP_INLINEENTRYPOINTOFFSET,
           IR::OP_INLINECONSTANT,
           IR::OP_ADDWITHFLAGS,
           IR::OP_ADDNZCV,
           IR::OP_SETSMALLNZV,
           IR::OP_CARRYINVERT,
           IR::OP_AXFLAG,
           IR::OP_RMIFNZCV,
           IR::OP_CONDADDNZCV,
           IR::OP_CONDSUBNZCV,
           IR::OP_ADCWITHFLAGS,
           IR::OP_ADCZEROWITHFLAGS,
           IR::OP_SBBWITHFLAGS,
           IR::OP_ADCNZCV,
           IR::OP_SBBNZCV,
           IR::OP_SUBWITHFLAGS,
           IR::OP_CMPPAIRZ,
           IR::OP_SUBNZCV,
           IR::OP_SUBSHIFTNZCV,
           IR::OP_SUBEXTNZCV,
           IR::OP_ANDWITHFLAGS,
           IR::OP_ANDNWITHFLAGS,
           IR::OP_TESTNZ,
           IR::OP_TESTZ,
           IR::OP_SHIFTFLAGS,
           IR::OP_ROTATEFLAGS,
           IR::OP_DIV,
           IR::OP_UDIV,
           IR::OP_FCMP,
         }) {
      Clobbers[Op] = false;
    }
    return Clobbers;
  }();

  // Barrier/call/terminator/bulk-memory ops that reset the post-RA spill/fill pairing window.
  constexpr auto OpClearsSpillPairWindow = [] {
    std::array<bool, IR::OP_LAST + 1> Clears = OpMayClobberContext;
    // Context and guest-memory stores do not touch host-stack spill slots.
    Clears[IR::OP_STORECONTEXT] = false;
    Clears[IR::OP_STORECONTEXTPAIR] = false;
    Clears[IR::OP_CONTEXTCLEAR] = false;
    Clears[IR::OP_CLEARAVXHIGH] = false;
    Clears[IR::OP_MARKAVXHIGHDIRTY] = false;
    Clears[IR::OP_STOREMEM] = false;
    for (auto Op : {
           IR::OP_JUMP,
           IR::OP_CONDJUMP,
           IR::OP_SWITCHJUMP,
           IR::OP_EXITFUNCTION,
           IR::OP_ENDBLOCK,
           IR::OP_MEMSET,
           IR::OP_MEMCPY,
           IR::OP_REPSCAS,
           IR::OP_REPCMPS,
           IR::OP_FENCE,
           IR::OP_SETROUNDINGMODE,
           IR::OP_PUSHROUNDINGMODE,
           IR::OP_POPROUNDINGMODE,
           IR::OP_PDEP,
           IR::OP_PEXT,
         }) {
      Clears[Op] = true;
    }
    return Clears;
  }();

  // Fail-closed table of ops that reset the post-RA CpuState LoadContext/StoreContext pairing window.
  // Built from OpClearsSpillPairWindow plus all ops that read or write CpuState outside explicit
  // LoadContext/StoreContext/ContextClear ops. OP_STOREMEM with ToContext=true is checked dynamically.
  constexpr auto OpClearsCtxPairWindow = [] {
    std::array<bool, IR::OP_LAST + 1> Clears = OpClearsSpillPairWindow;
    for (auto Op : {
           IR::OP_BEGINBLOCK,
           IR::OP_LOADCONTEXTINDEXED,
           IR::OP_STORECONTEXTINDEXED,
           IR::OP_CLEARAVXHIGH,
           IR::OP_MARKAVXHIGHDIRTY,
           IR::OP_FORMCONTEXTADDRESS,
           IR::OP_LOADDF,
           IR::OP_TELEMETRYSETVALUE,
           IR::OP_YIELD,
           IR::OP_WFET,
           IR::OP_DIV,
           IR::OP_UDIV,
         }) {
      Clears[Op] = true;
    }
    return Clears;
  }();

  // Fail-closed table of ops that reset the post-RA guest LoadMem/StoreMem pairing window.
  // Clears on every potentially faulting op and every guest memory/cache/barrier/atomic/call/terminator
  // op so no two guest memory operations are ever reordered across one another (strictly preserving
  // Hardware TSO, aliasing, and fault ordering). OP_LOADMEM and OP_STOREMEM are handled directly.
  constexpr auto OpClearsMemPairWindow = [] {
    std::array<bool, IR::OP_LAST + 1> Clears = OpClearsCtxPairWindow;
    for (size_t Op = 0; Op < Clears.size(); ++Op) {
      if (IR::CanFault_[Op]) {
        Clears[Op] = true;
      }
    }
    for (auto Op : {
           IR::OP_PREFETCH,
           IR::OP_CACHELINECLEAR,
           IR::OP_CACHELINECLEAN,
           IR::OP_CACHELINEZERO,
           IR::OP_FENCE,
           IR::OP_VSTORENONTEMPORAL,
           IR::OP_VSTORENONTEMPORALPAIR,
           IR::OP_VLOADNONTEMPORAL,
           IR::OP_LOADMEMTSO,
           IR::OP_STOREMEMTSO,
           IR::OP_LOADMEMPAIR,
           IR::OP_STOREMEMPAIR,
           IR::OP_LOADMEMSIGNED,
           IR::OP_STOREMEMX87SVEOPTPREDICATE,
           IR::OP_PUSH,
           IR::OP_PUSHTWO,
           IR::OP_POP,
           IR::OP_POPTWO,
         }) {
      Clears[Op] = true;
    }
    Clears[IR::OP_LOADMEM] = false;
    Clears[IR::OP_STOREMEM] = false;
    return Clears;
  }();

  enum class PairWindowCandidate : uint8_t {
    None = 0,
    Spill,
    Mem,
    Ctx,
  };

  constexpr auto OpPairWindowCandidate = [] {
    std::array<PairWindowCandidate, IR::OP_LAST + 1> Kind {};
    Kind[IR::OP_SPILLREGISTER] = PairWindowCandidate::Spill;
    Kind[IR::OP_FILLREGISTER] = PairWindowCandidate::Spill;
    Kind[IR::OP_LOADMEM] = PairWindowCandidate::Mem;
    Kind[IR::OP_STOREMEM] = PairWindowCandidate::Mem;
    Kind[IR::OP_LOADCONTEXT] = PairWindowCandidate::Ctx;
    Kind[IR::OP_STORECONTEXT] = PairWindowCandidate::Ctx;
    return Kind;
  }();

  enum class RematTier : uint8_t {
    None = 0,
    DirectLoad = 1,
    Immediate = 2,
  };

  enum class AdjacentMergeResult : uint8_t {
    None,
    KilledLastKeepCur,
    ReplacedBoth,
    ReplacedCurOnly,
  };

  enum class SpillPairKind : uint8_t {
    SpillRegister,
    FillRegister,
  };

  constexpr uint8_t SpillHazardReadSelf = 1U << 0;
  constexpr uint8_t SpillHazardWriteSelf = 1U << 1;
  constexpr uint8_t SpillHazardReadLowNeigh = 1U << 2;
  constexpr uint8_t SpillHazardWriteLowNeigh = 1U << 3;
  constexpr uint8_t SpillHazardReadHighNeigh = 1U << 4;
  constexpr uint8_t SpillHazardWriteHighNeigh = 1U << 5;
  constexpr uint8_t SpillHazardCanFault = 1U << 6;

  struct PendingSpillPair {
    Ref Node {};
    SpillPairKind Kind {};
    uint32_t Slot {};
    PhysicalRegister DataReg {PhysicalRegister::Invalid()};
    OrderedNodeWrapper ValueArg {};
    uint8_t Distance {};
    uint8_t Hazards {};
    uint64_t InterveningReads {};
    uint64_t InterveningWrites {};
  };

  enum class MemPairKind : uint8_t {
    LoadMem,
    StoreMem,
  };

  static bool IsStackBaseReg(PhysicalRegister Reg) {
    return !Reg.IsInvalid() && Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg == X86State::REG_RSP;
  }

  struct PendingMemPair {
    Ref Node {};
    MemPairKind Kind {};
    RegClass Class {};
    OpSize Size {};
    PhysicalRegister BaseReg {PhysicalRegister::Invalid()};
    OrderedNodeWrapper BaseArg {};
    PhysicalRegister DataReg {PhysicalRegister::Invalid()};
    OrderedNodeWrapper ValueArg {};
    int64_t Offset {};
    uint8_t Distance {};
    bool CrossedGuestOpcode {};
    uint64_t InterveningReads {};
    uint64_t InterveningWrites {};
  };

  enum class CtxPairKind : uint8_t {
    LoadContext,
    StoreContext,
  };

  constexpr uint8_t CtxHazardReadSelf = 1U << 0;
  constexpr uint8_t CtxHazardWriteSelf = 1U << 1;
  constexpr uint8_t CtxHazardReadLowNeigh = 1U << 2;
  constexpr uint8_t CtxHazardWriteLowNeigh = 1U << 3;
  constexpr uint8_t CtxHazardReadHighNeigh = 1U << 4;
  constexpr uint8_t CtxHazardWriteHighNeigh = 1U << 5;
  constexpr uint8_t CtxHazardCanFault = 1U << 6;
  constexpr uint8_t CtxHazardCrossedGuestOpcode = 1U << 7;

  struct PendingCtxPair {
    Ref Node {};
    CtxPairKind Kind {};
    RegClass Class {};
    OpSize Size {};
    uint32_t Offset {};
    PhysicalRegister DataReg {PhysicalRegister::Invalid()};
    OrderedNodeWrapper ValueArg {};
    uint8_t Distance {};
    uint8_t Hazards {};
    uint64_t InterveningReads {};
    uint64_t InterveningWrites {};
  };

  struct PendingMove {
    Ref Node {};
    PhysicalRegister DstReg {PhysicalRegister::Invalid()};
    PhysicalRegister SrcReg {PhysicalRegister::Invalid()};
    uint64_t DstBit {};
    uint64_t SrcBit {};
    uint8_t Distance {};
  };

  struct PairedCtxNodeInfo {
    Ref PairNode {};
    Ref FirstNode {};
    Ref SecondNode {};
  };

  static bool IsForwardableContextRange(uint32_t Offset, uint32_t Size) {
    if (Size == 0 || Size > 32 || Offset >= sizeof(Core::CPUState)) {
      return false;
    }
    const uint64_t End = static_cast<uint64_t>(Offset) + Size;
    if (End > sizeof(Core::CPUState)) {
      return false;
    }
    const auto InRange = [&](uint32_t Begin, uint32_t RangeEnd) {
      return Offset >= Begin && End <= RangeEnd;
    };
    constexpr uint32_t AVXHighBegin = offsetof(Core::CPUState, avx_high);
    constexpr uint32_t AVXHighEnd = AVXHighBegin + sizeof(Core::CPUState::avx_high);
    constexpr uint32_t XMMBegin = offsetof(Core::CPUState, xmm);
    constexpr uint32_t XMMEnd = XMMBegin + sizeof(Core::CPUState::xmm);
    constexpr uint32_t SegBegin = offsetof(Core::CPUState, es_idx);
    constexpr uint32_t SegEnd = offsetof(Core::CPUState, fs_cached) + sizeof(Core::CPUState::fs_cached);
    constexpr uint32_t FlagsBegin = offsetof(Core::CPUState, flags);
    constexpr uint32_t FlagsEnd = FlagsBegin + sizeof(Core::CPUState::flags);
    constexpr uint32_t TFOffset = FlagsBegin + X86State::RFLAG_TF_RAW_LOC;
    constexpr uint32_t MMBegin = offsetof(Core::CPUState, mm);
    constexpr uint32_t MMEnd = MMBegin + sizeof(Core::CPUState::mm);
    constexpr uint32_t TailBegin = offsetof(Core::CPUState, FCW);
    constexpr uint32_t TailEnd = sizeof(Core::CPUState);

    if (InRange(FlagsBegin, FlagsEnd)) {
      // Never forward or DSE the trap flag byte, which is checked by runtime/exit code.
      return End <= TFOffset || Offset > TFOffset;
    }
    return InRange(AVXHighBegin, AVXHighEnd) || InRange(XMMBegin, XMMEnd) || InRange(SegBegin, SegEnd) || InRange(MMBegin, MMEnd) ||
           InRange(TailBegin, TailEnd);
  }

  static bool IsRematerializableContextRange(uint32_t Offset, uint32_t Size) {
    if (Size == 0 || Size > 16 || Offset >= sizeof(Core::CPUState)) {
      return false;
    }
    const uint64_t End = static_cast<uint64_t>(Offset) + Size;
    if (End > sizeof(Core::CPUState)) {
      return false;
    }
    if (Offset > 255U && (Offset & (Size - 1U)) != 0) {
      return false;
    }

    const auto InRange = [&](uint32_t Begin, uint32_t RangeEnd) {
      return Offset >= Begin && End <= RangeEnd;
    };
    constexpr uint32_t CoreFlagsBegin = offsetof(Core::CPUState, CoreFlags);
    constexpr uint32_t CoreFlagsEnd = CoreFlagsBegin + sizeof(Core::CPUState::CoreFlags);
    constexpr uint32_t AVXHighBegin = offsetof(Core::CPUState, avx_high);
    constexpr uint32_t AVXHighEnd = AVXHighBegin + sizeof(Core::CPUState::avx_high);
    constexpr uint32_t SegBegin = offsetof(Core::CPUState, es_idx);
    constexpr uint32_t SegEnd = offsetof(Core::CPUState, fs_cached) + sizeof(Core::CPUState::fs_cached);
    constexpr uint32_t MMBegin = offsetof(Core::CPUState, mm);
    constexpr uint32_t MMEnd = MMBegin + sizeof(Core::CPUState::mm);
    constexpr uint32_t TailBegin = offsetof(Core::CPUState, segment_arrays);
    constexpr uint32_t TailEnd = sizeof(Core::CPUState);

    return InRange(CoreFlagsBegin, CoreFlagsEnd) || InRange(AVXHighBegin, AVXHighEnd) || InRange(SegBegin, SegEnd) ||
           InRange(MMBegin, MMEnd) || InRange(TailBegin, TailEnd);
  }

  constexpr size_t NumSpillSizeBuckets = 6; // i8, i16, i32, i64, i128, i256
  constexpr size_t NumSpillPools = 2 * NumSpillSizeBuckets;
  // Keep small spill frames (<= 256 bytes) zero-aliasing; above that, require
  // >= 2 queued slots so back-to-back spills do not immediately reuse a slot,
  // until approaching ARM64 immediate offset limits (64 * 32 = 2048 bytes).
  constexpr uint32_t MinSpillSlotsBeforeReuse = 8;
  constexpr uint32_t AggressiveSpillReuseThreshold = 64;

  int GetSpillPool(IR::RegClass Class, IR::OpSize Size) {
    int ClassIdx = -1;
    if (Class == IR::RegClass::GPR) {
      ClassIdx = 0;
    } else if (Class == IR::RegClass::FPR) {
      ClassIdx = 1;
    } else {
      return -1;
    }

    int SizeIdx = -1;
    switch (Size) {
    case IR::OpSize::i8Bit: SizeIdx = 0; break;
    case IR::OpSize::i16Bit: SizeIdx = 1; break;
    case IR::OpSize::i32Bit: SizeIdx = 2; break;
    case IR::OpSize::i64Bit: SizeIdx = 3; break;
    case IR::OpSize::i128Bit: SizeIdx = 4; break;
    case IR::OpSize::i256Bit: SizeIdx = 5; break;
    default: return -1;
    }
    return ClassIdx * NumSpillSizeBuckets + SizeIdx;
  }

  struct SpillSlotQueue {
    fextl::vector<uint32_t> Slots;
    size_t Head {};

    bool Empty() const {
      return Head >= Slots.size();
    }
    size_t Size() const {
      return Slots.size() - Head;
    }
    uint32_t PopFront() {
      uint32_t Slot = Slots[Head++];
      if (Head == Slots.size()) {
        Slots.clear();
        Head = 0;
      }
      return Slot;
    }
    bool TryPopValue(uint32_t Target) {
      for (size_t i = Head; i < Slots.size(); ++i) {
        if (Slots[i] == Target) {
          Slots.erase(Slots.begin() + i);
          if (Head == Slots.size()) {
            Slots.clear();
            Head = 0;
          }
          return true;
        }
      }
      return false;
    }
    void PushBack(uint32_t Slot) {
      if (Head >= 32 && Head * 2 >= Slots.size()) {
        Slots.erase(Slots.begin(), Slots.begin() + Head);
        Head = 0;
      }
      Slots.push_back(Slot);
    }
    void Clear() {
      Slots.clear();
      Head = 0;
    }
  };
} // Anonymous namespace

void RegisterAllocationPass::SetNumPairRegs(uint32_t NumRegs) {
  LOGMAN_THROW_A_FMT((NumRegs % 2) == 0, "Number of pair regs must be even. (Given: {})", NumRegs);
  PairRegs = NumRegs;
}

class ConstrainedRAPass final : public RegisterAllocationPass {
public:
  ConstrainedRAPass(const FEXCore::CPUIDEmu* CPUID, bool SlowVectorPairLoads, bool EnableLICM = true, bool SupportsSVE256 = false)
    : CPUID {CPUID}
    , SlowVectorPairLoads {SlowVectorPairLoads}
    , EnableLICM {EnableLICM}
    , SupportsSVE256 {SupportsSVE256} { }
  void Run(IREmitter* IREmit) override;
  void AddRegisters(IR::RegClass Class, uint32_t RegisterCount) override;
  void UsePinnedFPRs(uint32_t Count);
  AdjacentMergeResult TryPostRAMerge(Ref LastNode, Ref CodeNode, IROp_Header* IROp, Ref& OutMergedNode);

  // If this is false then TryPostRAMerge would not do anything. That is so for nearly every op. LastTraits is 0 without a LastNode.
  static bool MayPostRAMerge(const IRListView& IR, Ref LastNode, uint32_t LastTraits, Ref CodeNode, const IROp_Header* IROp, uint32_t Traits) {
    if (((Traits & TRAIT_MERGES_WITH_ANY) | (Traits & LastTraits & TRAIT_MERGES_WITH_SAME) | (LastTraits & TRAIT_MOVE)) == 0) [[likely]] {
      return false;
    }
    if (!LastNode) {
      return false;
    }

    return (Traits & TRAIT_MERGES_WITH_ANY) || ((LastTraits & TRAIT_MOVE) && PhysicalRegister(LastNode) == PhysicalRegister(CodeNode)) ||
           ((Traits & TRAIT_MERGES_WITH_SAME) && IR.GetOp<IROp_Header>(LastNode)->Op == IROp->Op);
  }

  void SetSpillSlotsGenerationForTest(uint32_t SpillSlotsGenVal) {
    CurrentSpillSlotsGenTag = (SpillSlotsGenVal & 0x0FFFu) << SpillGenShift;
  }

private:
  static constexpr uint32_t SpillGenShift = 20;
  static constexpr uint32_t SpillGenStep = 1U << SpillGenShift;
  static constexpr uint32_t SpillSlotMask = SpillGenStep - 1U;
  static constexpr size_t MaxSpillPairWindow = 8;
  static constexpr size_t MaxMemPairWindow = 8;
  static constexpr size_t MaxCtxPairWindow = 8;
  static constexpr size_t MaxMoveWindow = 4;

  // The registers of each class, and of all classes, see RegisterBits.
  std::array<uint64_t, IR::NumClasses> ClassRegisters {};
  uint64_t AllRegisters {};
  uint32_t NumDynamicGPRs {};
  // Dynamic registers pinned across the current block by LoopInvariantHoister.
  uint64_t CurrentBlockReservedRegs {};
  // PF, followed by AF. These are the last two of the statically allocated GPRs.
  uint8_t FirstFlagReg {};
  // All registers of these classes. In a block with pinned registers, fewer are dynamic, see UsePinnedFPRs.
  uint32_t NumDynamicFPRs {};
  uint32_t NumStaticFPRs {};
  uint32_t NumPinnedFPRs {};

  // Registers that are free. The forward pass has its own copy, because the CPU would have to wait for the memory several times per op.
  // This one is for the functions that it calls in rarer cases.
  uint64_t Available {};

  // The node that a register is allocated to, by the raw value of PhysicalRegister. UNDEFINED for registers that are available, there is no
  // need to clear this when freeing them.
  std::array<Ref, 256> RegToSSA {};
  // Generation-tagged per-SSA reverse-walk last-use indices for SRA conflict avoidance.
  fextl::vector<uint32_t> NodeLastUseBackIdx;
  uint32_t BackOpCounter {1};

  IREmitter* IREmit {};
  IRListView* IR {};
  const FEXCore::CPUIDEmu* CPUID {};
  // HostFeatures::HasSlowVectorPairLoads
  const bool SlowVectorPairLoads;
  const bool EnableLICM;
  const bool SupportsSVE256;
  LoopInvariantHoister Hoister;

  // Fixed-size, zero-allocation per-block windows for post-RA pair coalescing:
  // - SpillPairWindow: 128-bit FPR host-stack SpillRegister/FillRegister pairs.
  // - PendingMemPairEntry: single pending LoadMem/StoreMem across up to MaxMemPairWindow
  //   non-memory, non-faulting ops (never reorders any two guest memory operations).
  // - CtxPairWindow: thread-private CpuState LoadContext/StoreContext pairs.
  std::array<PendingSpillPair, MaxSpillPairWindow> SpillPairWindow {};
  uint32_t SpillPairWindowCount {};
  uint32_t LastSpilledFPR128Slot {UINT32_MAX};
  PendingMemPair PendingMemPairEntry {};
  bool HasPendingMemPair {};
  std::array<PendingCtxPair, MaxCtxPairWindow> CtxPairWindow {};
  uint32_t CtxPairWindowCount {};
  std::array<PendingMove, MaxMoveWindow> MoveWindow {};
  uint32_t MoveWindowCount {};
  fextl::vector<PairedCtxNodeInfo> PairedCtxNodes;

  bool HasActivePairWindow() const {
    return (SpillPairWindowCount | CtxPairWindowCount | static_cast<uint32_t>(HasPendingMemPair)) != 0;
  }

  void ClearSpillPairWindow() {
    SpillPairWindowCount = 0;
    LastSpilledFPR128Slot = UINT32_MAX;
  }

  void ClearMemPairWindow() {
    HasPendingMemPair = false;
  }

  void ClearCtxPairWindow() {
    CtxPairWindowCount = 0;
  }

  void ClearMoveWindow() {
    MoveWindowCount = 0;
  }

  void RemoveMoveWindowNode(Ref Node) {
    for (uint32_t i = 0; i < MoveWindowCount; ++i) {
      if (MoveWindow[i].Node == Node) {
        for (uint32_t j = i + 1; j < MoveWindowCount; ++j) {
          MoveWindow[j - 1] = MoveWindow[j];
        }
        --MoveWindowCount;
        return;
      }
    }
  }

  void ClearAllPairWindows() {
    SpillPairWindowCount = 0;
    LastSpilledFPR128Slot = UINT32_MAX;
    HasPendingMemPair = false;
    CtxPairWindowCount = 0;
    MoveWindowCount = 0;
  }

  void MarkGuestOpcodeBoundary() {
    if (HasPendingMemPair) {
      if (IsStackBaseReg(PendingMemPairEntry.BaseReg) && (PendingMemPairEntry.Size != OpSize::i128Bit || PendingMemPairEntry.Distance == 0)) {
        PendingMemPairEntry.CrossedGuestOpcode = true;
      } else {
        HasPendingMemPair = false;
      }
    }
    for (uint32_t j = 0; j < CtxPairWindowCount; ++j) {
      CtxPairWindow[j].Hazards |= CtxHazardCrossedGuestOpcode;
    }
  }

  void FinishReplaceMatchedPair(Ref FirstNode, Ref CodeNode, Ref PairNode, bool PlaceAtFirst, IROp_CodeBlock* BlockIROp, uintptr_t ListBase,
                                Ref& LastNode, uint32_t& LastTraits);
  void GetPostRAOpRegEffects(Ref Node, const IROp_Header* IROp, uint64_t& Reads, uint64_t& Writes) const;
  bool TryExtractSpillPairCandidate(Ref Node, const IROp_Header* IROp, PendingSpillPair& Out) const;
  bool ObserveSpillPairOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                          uint32_t& LastTraits, Ref& OutPairNode);
  bool TryExtractMemPairCandidate(Ref Node, const IROp_Header* IROp, PendingMemPair& Out) const;
  bool ObserveMemPairOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                        uint32_t& LastTraits, Ref& OutPairNode);
  bool TryExtractCtxPairCandidate(Ref Node, const IROp_Header* IROp, PendingCtxPair& Out) const;
  bool ObserveCtxPairOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                        uint32_t& LastTraits, Ref& OutPairNode);
  [[gnu::noinline]] bool
  ObservePostRAOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode, uint32_t& LastTraits);
  [[gnu::noinline]] void ObserveMoveWindowOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                                             uint32_t& LastTraits, bool AllowKill = true, uint64_t KilledRegs = 0);
  [[gnu::noinline]] bool OptimizeBlockContextAccesses(IROp_CodeBlock* BlockIROp, const IRListView& View);
  [[gnu::noinline]] void GetPairWindowAvoidMasks(const IROp_Header* IROp, RegClass Class, uint32_t& MustAvoid, uint32_t& PreferAvoid) const;
  void ObserveInsertedPostRAOps(OrderedNodeWrapper OldPrevWrap, Ref StopNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase,
                                uintptr_t DataBase, Ref& LastNode, uint32_t& LastTraits);

  // Number of nodes before this pass adds any.
  size_t SSACount {};

  // Maps defs to their assigned spill slot + 1, packed as (CurrentSpillSlotsGenTag | (Slot + 1)).
  // Persistent across compiles and lazily allocated on the first non-rematerializable spill.
  fextl::vector<uint32_t> SpillSlotsGen;
  uint32_t CurrentSpillSlotsGenTag {};
  bool HasSpillSlots {};
  // Per-(RegClass, OpSize) FIFO freelists of reusable spill slots.
  std::array<SpillSlotQueue, NumSpillPools> FreeSpillSlots;
  // Immutable pool index per allocated spill slot, or -1 if unpooled.
  fextl::vector<int8_t> SpillSlotPool;
  // Whether each spill slot is currently live in the active block (0/1).
  fextl::vector<uint8_t> SpillSlotInUse;
  // Spill slots acquired during the current block, for end-of-block release.
  fextl::vector<uint32_t> ActiveSpillSlots;

  // Next-use distance relative to the block end of each source, last first.
  fextl::vector<uint32_t> SourcesNextUses;

  // SourcesNextUses is read backwards, this tracks the index
  int64_t SourceIndex {};

  // Preferred register of a node, to coalesce load/store reg.
  static PhysicalRegister PreferredReg(Ref Node) {
    return PhysicalRegister::FromRaw(Node->PreferredReg);
  }

  // Register that has the value of a node. Invalid for a node that this pass hasn't come to, and for those that never get one.
  static PhysicalRegister CurrentReg(Ref Node) {
    return PhysicalRegister::FromRaw(Node->CurrentReg);
  }

  uint32_t GetSpillSlot(uint32_t ID) const {
    const uint32_t Diff = SpillSlotsGen[ID] ^ CurrentSpillSlotsGenTag;
    return Diff <= SpillSlotMask ? Diff : 0U;
  }

  void SetSpillSlot(uint32_t ID, uint32_t SlotPlusOne) {
    LOGMAN_THROW_A_FMT(SlotPlusOne <= SpillSlotMask, "Spill slot exceeds packed range");
    SpillSlotsGen[ID] = CurrentSpillSlotsGenTag | SlotPlusOne;
  }

  void ClearSpillSlot(uint32_t ID) {
    SpillSlotsGen[ID] = 0;
  }

  // The value isn't used anymore, so another one can have its slot.
  void FreeSpillSlot(uint32_t ID) {
    const uint32_t SlotPlusOne = GetSpillSlot(ID);
    if (SlotPlusOne == 0) {
      return;
    }

    const uint32_t Slot = SlotPlusOne - 1;
    ClearSpillSlot(ID);
    const int Pool = SpillSlotPool[Slot];
    if (Pool >= 0 && SpillSlotInUse[Slot]) {
      SpillSlotInUse[Slot] = 0;
      FreeSpillSlots[Pool].PushBack(Slot);
    }
  }

  // Frees the slots of all values that an op is the last use of.
  void FreeKilledSpillSlots(const IROp_Header* IROp, int NumArgs) {
    for (int s = 0; s < NumArgs; ++s) {
      auto Arg = IROp->Args[s];
      if (Arg.HasKill()) {
        Arg.ClearKill();
        FreeSpillSlot(Arg.ID().Value);
      }
    }
  }

  static constexpr size_t ContextClobberGranule = 4;
  static constexpr size_t ContextClobberBits = (sizeof(Core::CPUState) + ContextClobberGranule - 1) / ContextClobberGranule;
  static constexpr size_t ContextClobberWords = (ContextClobberBits + 63) / 64;
  static_assert(ContextClobberWords == 5);

  // 4-byte-granule bitset of clobbered CPUState bytes in the active spilling block,
  // plus interval-exact clean rematerialization ID sets for LoadContext and unmodified
  // GPRFixed Add/Sub offset nodes. Computed lazily on the first spill in a block so
  // non-spilling blocks pay zero overhead.
  std::array<uint64_t, ContextClobberWords> BlockContextClobbers {};
  bool BlockContextAllClobbered {};
  fextl::vector<uint32_t> CleanCtxRematIDs;
  fextl::vector<uint32_t> CleanSRARematIDs;
  fextl::vector<uint32_t> BlockLastUsePos;
  fextl::vector<uint32_t> BlockLastUseGen;
  uint32_t CurrentLastUseGen {};

  struct CtxRematCand {
    uint32_t ID;
    uint32_t DefPos;
    uint32_t Offset;
    uint32_t Size;
  };
  struct CtxClobberEvent {
    uint32_t Pos;
    uint32_t Offset;
    uint32_t Size;
    bool All;
  };
  struct SRARematCand {
    uint32_t ID;
    uint32_t DefPos;
    uint8_t BaseReg;
  };
  fextl::vector<CtxRematCand> ScratchCtxCands;
  fextl::vector<CtxClobberEvent> ScratchCtxClobbers;
  fextl::vector<SRARematCand> ScratchSRACands;
  fextl::vector<std::pair<uint32_t, uint32_t>> ScratchGPRClobbers;

  uint32_t GetBlockLastUsePos(uint32_t ID) const {
    return (ID < BlockLastUseGen.size() && BlockLastUseGen[ID] == CurrentLastUseGen) ? BlockLastUsePos[ID] : 0U;
  }

  void SetBlockLastUsePos(uint32_t ID, uint32_t Pos) {
    BlockLastUseGen[ID] = CurrentLastUseGen;
    BlockLastUsePos[ID] = Pos;
  }

  static bool HasSortedID(const fextl::vector<uint32_t>& SortedIDs, uint32_t ID) {
    return !SortedIDs.empty() && std::binary_search(SortedIDs.begin(), SortedIDs.end(), ID);
  }

  bool IsContextRangeClean(uint32_t Offset, uint32_t Size) const {
    if (BlockContextAllClobbered || Size == 0 || Offset >= sizeof(Core::CPUState)) {
      return false;
    }
    const uint64_t End = static_cast<uint64_t>(Offset) + Size;
    if (End > sizeof(Core::CPUState)) {
      return false;
    }
    const uint32_t FirstBit = Offset / ContextClobberGranule;
    const uint32_t LastBit = static_cast<uint32_t>((End - 1) / ContextClobberGranule);
    for (uint32_t Bit = FirstBit; Bit <= LastBit; ++Bit) {
      if ((BlockContextClobbers[Bit / 64] & (1ULL << (Bit % 64))) != 0) {
        return false;
      }
    }
    return true;
  }

  bool IsSRARematOp(const IROp_Header* IROp) const {
    if (IROp->Op == OP_VCASTFROMGPR) {
      return (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit) &&
             (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit);
    }
    if (IROp->Op == OP_VDUPFROMGPR) {
      return (IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit) &&
             (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit ||
              IROp->ElementSize == OpSize::i64Bit);
    }
    if (IROp->Size != OpSize::i32Bit && IROp->Size != OpSize::i64Bit) {
      return false;
    }
    switch (IROp->Op) {
    case OP_BFE:
    case OP_SBFE:
    case OP_NOT:
    case OP_REV:
    case OP_RBIT:
    case OP_COUNTLEADINGZEROES: return true;
    case OP_NEG: return IROp->C<IR::IROp_Neg>()->Cond == CondClass::AL;
    case OP_ADD:
    case OP_SUB:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ASHR:
    case OP_ROR: {
      auto Arg1 = IROp->Args[1];
      if (Arg1.IsInvalid() || Arg1.IsImmediate()) {
        return false;
      }
      Arg1.ClearKill();
      const auto* Arg1Op = IR->GetOp<IROp_Header>(Arg1);
      if (Arg1Op->Op != OP_INLINECONSTANT) {
        return false;
      }
      const uint64_t Const = Arg1Op->C<IROp_InlineConstant>()->Constant;
      if (IROp->Op == OP_ADD || IROp->Op == OP_SUB) {
        return ARMEmitter::IsImmAddSub(Const);
      }
      if (IROp->Op == OP_AND || IROp->Op == OP_OR || IROp->Op == OP_XOR) {
        return ARMEmitter::Emitter::IsImmLogical(Const, IROp->Size == OpSize::i64Bit ? 64 : 32);
      }
      return true;
    }
    default: return false;
    }
  }

  [[gnu::noinline]] void ScanBlockSpillInfo(IROp_CodeBlock* BlockIROp, IROp_Header* Exclude) {
    auto& CtxCands = ScratchCtxCands;
    auto& CtxClobbers = ScratchCtxClobbers;
    auto& SRACands = ScratchSRACands;
    auto& GPRClobbers = ScratchGPRClobbers;
    CtxCands.clear();
    CtxClobbers.clear();
    SRACands.clear();
    GPRClobbers.clear();

    auto MarkRange = [&](uint32_t Pos, uint32_t Offset, uint32_t Size) {
      if (Size == 0 || Offset >= sizeof(Core::CPUState)) {
        return;
      }
      const uint64_t End = std::min<uint64_t>(static_cast<uint64_t>(Offset) + Size, sizeof(Core::CPUState));
      const uint32_t FirstBit = Offset / ContextClobberGranule;
      const uint32_t LastBit = static_cast<uint32_t>((End - 1) / ContextClobberGranule);
      for (uint32_t Bit = FirstBit; Bit <= LastBit; ++Bit) {
        BlockContextClobbers[Bit / 64] |= 1ULL << (Bit % 64);
      }
      CtxClobbers.push_back({Pos, Offset, static_cast<uint32_t>(End - Offset), false});
    };

    const uint32_t AllGuestGPRMask = FirstFlagReg > 0 ? ((1U << FirstFlagReg) - 1U) : 0U;
    auto TryRecordLoadCtxCand = [&](Ref CandNode, uint32_t Pos) {
      const uint32_t ID = IR->GetID(CandNode).Value;
      if (ID >= SSACount) {
        return;
      }
      const auto* CandOp = IR->GetOp<IROp_Header>(CandNode);
      if (CandOp->Op != OP_LOADCONTEXT || CandOp->Size == OpSize::i256Bit) {
        return;
      }
      const auto* Op = CandOp->C<IROp_LoadContext>();
      if (Op->Class != RegClass::GPR && Op->Class != RegClass::FPR) {
        return;
      }
      const uint32_t Size = IR::OpSizeToSize(CandOp->Size);
      if (IsRematerializableContextRange(Op->Offset, Size)) {
        CtxCands.push_back({ID, Pos, Op->Offset, Size});
      }
    };

    BlockContextClobbers.fill(0);
    BlockContextAllClobbered = false;
    CleanCtxRematIDs.clear();
    CleanSRARematIDs.clear();
    if (++CurrentLastUseGen == 0) [[unlikely]] {
      CurrentLastUseGen = 1;
      std::fill(BlockLastUseGen.begin(), BlockLastUseGen.end(), 0U);
    }
    if (BlockLastUsePos.size() < SSACount) [[unlikely]] {
      BlockLastUsePos.resize(SSACount, 0U);
      BlockLastUseGen.resize(SSACount, 0U);
    }

    bool HasFormContextAddress = false;
    uint32_t FormContextAddressPos = UINT32_MAX;
    bool ReachedExclude = false;
    uint32_t Pos = 0;

    auto It = IR->at(BlockIROp->Begin);
    const auto Last = IR->at(BlockIROp->Last);
    while (true) {
      ++Pos;
      const auto [CodeNode, IROp] = It();
      if (IROp == Exclude) {
        ReachedExclude = true;
      }

      const uint32_t Traits = OpTraits[IROp->Op];
      const int NumArgs = Traits >> TRAIT_ARGS_SHIFT;

      if (ReachedExclude) {
        for (int s = 0; s < NumArgs; ++s) {
          auto Arg = IROp->Args[s];
          if (Arg.IsInvalid() || Arg.IsImmediate()) {
            continue;
          }
          Arg.ClearKill();
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID < SSACount) {
            SetBlockLastUsePos(ArgID, Pos);
          }
        }
      }

      if (IROp->Op == OP_LOADCONTEXT) {
        TryRecordLoadCtxCand(CodeNode, Pos);
      } else if (IROp->Op == OP_LOADCONTEXTPAIR) {
        for (const auto& Paired : PairedCtxNodes) {
          if (Paired.PairNode == CodeNode) {
            TryRecordLoadCtxCand(Paired.FirstNode, Pos);
            TryRecordLoadCtxCand(Paired.SecondNode, Pos);
            break;
          }
        }
      } else if (IsSRARematOp(IROp) && FirstFlagReg > 0) {
        const uint32_t ID = IR->GetID(CodeNode).Value;
        if (ID < SSACount) {
          uint8_t BaseReg = 0xFF;
          if (IROp->Args[0].IsImmediate()) {
            const auto Base = PhysicalRegister(IROp->Args[0]);
            if (Base.AsRegClass() == RegClass::GPRFixed && Base.Reg < FirstFlagReg) {
              BaseReg = Base.Reg;
            }
          } else if (ReachedExclude && !IROp->Args[0].IsInvalid()) {
            auto Arg0 = IROp->Args[0];
            Arg0.ClearKill();
            const auto* Arg0Op = IR->GetOp<IROp_Header>(Arg0);
            if (Arg0Op->Op == OP_LOADREGISTER) {
              const auto* Load = Arg0Op->C<IROp_LoadRegister>();
              if (Load->Class == RegClass::GPR && Load->Reg < FirstFlagReg) {
                BaseReg = Load->Reg;
              }
            }
          }
          if (BaseReg < FirstFlagReg) {
            const PhysicalRegister BaseFixed {RegClass::GPRFixed, BaseReg};
            if (PhysicalRegister(CodeNode) != BaseFixed && PreferredReg(CodeNode) != BaseFixed) {
              SRACands.push_back({ID, Pos, BaseReg});
            }
          }
        }
      }

      switch (IROp->Op) {
      case OP_FORMCONTEXTADDRESS: {
        if (!HasFormContextAddress) {
          HasFormContextAddress = true;
          FormContextAddressPos = Pos;
        }
        BlockContextAllClobbered = true;
        break;
      }
      case OP_STORECONTEXT: {
        const auto* Op = IROp->C<IROp_StoreContext>();
        MarkRange(Pos, Op->Offset, IR::OpSizeToSize(IROp->Size));
        break;
      }
      case OP_STORECONTEXTPAIR: {
        const auto* Op = IROp->C<IROp_StoreContextPair>();
        MarkRange(Pos, Op->Offset, IR::OpSizeToSize(IROp->Size) * 2);
        break;
      }
      case OP_CONTEXTCLEAR: {
        const auto* Op = IROp->C<IROp_ContextClear>();
        MarkRange(Pos, Op->Offset, Op->Size);
        break;
      }
      case OP_CLEARAVXHIGH: {
        uint32_t Mask = IROp->C<IROp_ClearAvxHigh>()->Mask;
        while (Mask != 0) {
          const uint32_t Slot = static_cast<uint32_t>(std::countr_zero(Mask));
          MarkRange(Pos, offsetof(Core::CPUState, avx_high) + Slot * sizeof(Core::CPUState::avx_high[0]),
                    sizeof(Core::CPUState::avx_high[0]));
          Mask &= Mask - 1U;
        }
        break;
      }
      case OP_MARKAVXHIGHDIRTY: break;
      case OP_STOREMEM: {
        if (IROp->C<IROp_StoreMem>()->ToContext) {
          BlockContextAllClobbered = true;
          CtxClobbers.push_back({Pos, 0, 0, true});
        }
        break;
      }
      default: {
        if (OpMayClobberContext[IROp->Op]) {
          BlockContextAllClobbered = true;
          CtxClobbers.push_back({Pos, 0, 0, true});
        }
        break;
      }
      }

      if (AllGuestGPRMask != 0) {
        uint32_t GPRMask = 0;
        const auto MarkGPRFixed = [&](PhysicalRegister Reg) {
          if (!Reg.IsInvalid() && Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < FirstFlagReg) {
            GPRMask |= 1U << Reg.Reg;
          }
        };

        const bool OpClobbersAllGPRs = (OpMayClobberContext[IROp->Op] && IROp->Op != OP_STORECONTEXT && IROp->Op != OP_STORECONTEXTPAIR &&
                                        IROp->Op != OP_CONTEXTCLEAR && IROp->Op != OP_STOREMEM) ||
                                       IROp->Op == OP_MEMCPY || IROp->Op == OP_MEMSET || IROp->Op == OP_REPSCAS || IROp->Op == OP_REPCMPS ||
                                       IROp->Op == OP_DIV || IROp->Op == OP_UDIV || IROp->Op == OP_XGETBV;

        if (!ReachedExclude) {
          if (OpClobbersAllGPRs) {
            GPRMask = AllGuestGPRMask;
          } else {
            uint64_t R {}, W {};
            GetPostRAOpRegEffects(CodeNode, IROp, R, W);
            for (uint64_t Bits = W & ClassRegisters[FEXCore::ToUnderlying(RegClass::GPRFixed)]; Bits != 0; Bits &= Bits - 1) {
              const uint8_t Reg = static_cast<uint8_t>(31 - std::countr_zero(Bits));
              if (Reg < FirstFlagReg) {
                GPRMask |= 1U << Reg;
              }
            }
          }
        } else {
          if (OpClobbersAllGPRs) {
            GPRMask = AllGuestGPRMask;
          } else {
            if (!(Traits & TRAIT_SRA_LOAD)) {
              MarkGPRFixed(PhysicalRegister(CodeNode));
              MarkGPRFixed(PreferredReg(CodeNode));
            }
            if (IROp->Op == OP_CASPAIR) {
              MarkGPRFixed(PhysicalRegister(RegClass::GPRFixed, X86State::REG_RAX));
              MarkGPRFixed(PhysicalRegister(RegClass::GPRFixed, X86State::REG_RDX));
            }
            if (IROp->Op == OP_PUSH || IROp->Op == OP_POP || IROp->Op == OP_PUSHTWO || IROp->Op == OP_POPTWO) {
              MarkGPRFixed(PhysicalRegister(RegClass::GPRFixed, X86State::REG_RSP));
            }
            if (Traits & TRAIT_WRITES_ARGUMENTS) {
              for (int s = 0; s < NumArgs; ++s) {
                if (IROp->Args[s].IsImmediate()) {
                  MarkGPRFixed(PhysicalRegister(IROp->Args[s]));
                } else if (!IROp->Args[s].IsInvalid()) {
                  auto Arg = IROp->Args[s];
                  Arg.ClearKill();
                  const Ref ArgNode = IR->GetNode(Arg);
                  MarkGPRFixed(PreferredReg(ArgNode));
                  const auto* ArgOp = IR->GetOp<IROp_Header>(ArgNode);
                  if (ArgOp->Op == OP_LOADREGISTER && ArgOp->C<IROp_LoadRegister>()->Class == RegClass::GPR) {
                    MarkGPRFixed(PhysicalRegister(RegClass::GPRFixed, ArgOp->C<IROp_LoadRegister>()->Reg));
                  } else if (ArgOp->Op == OP_RMWHANDLE) {
                    GPRMask = AllGuestGPRMask;
                    break;
                  }
                }
              }
            }
          }
        }

        if (GPRMask != 0) {
          GPRClobbers.push_back({Pos, GPRMask});
        }
      }

      if (It == Last) {
        break;
      }
      ++It;
    }

    for (const auto& C : CtxCands) {
      const uint32_t LastPos = GetBlockLastUsePos(C.ID);
      const uint32_t EndPos = LastPos != 0 ? LastPos : UINT32_MAX;
      if (HasFormContextAddress && FormContextAddressPos < EndPos) {
        continue;
      }
      const uint64_t CEnd = static_cast<uint64_t>(C.Offset) + C.Size;
      bool Clobbered = false;
      for (const auto& E : CtxClobbers) {
        if (E.Pos <= C.DefPos) {
          continue;
        }
        if (E.Pos >= EndPos) {
          break;
        }
        if (E.All || (C.Offset < static_cast<uint64_t>(E.Offset) + E.Size && E.Offset < CEnd)) {
          Clobbered = true;
          break;
        }
      }
      if (!Clobbered) {
        CleanCtxRematIDs.push_back(C.ID);
      }
    }
    std::sort(CleanCtxRematIDs.begin(), CleanCtxRematIDs.end());

    for (const auto& S : SRACands) {
      const uint32_t LastPos = GetBlockLastUsePos(S.ID);
      const uint32_t EndPos = LastPos != 0 ? LastPos : UINT32_MAX;
      const uint32_t Bit = 1U << S.BaseReg;
      bool Clobbered = false;
      for (const auto& [GPos, GMask] : GPRClobbers) {
        if (GPos < S.DefPos) {
          continue;
        }
        if (GPos >= EndPos) {
          break;
        }
        if ((GMask & Bit) != 0) {
          Clobbered = true;
          break;
        }
      }
      if (!Clobbered) {
        CleanSRARematIDs.push_back(S.ID);
      }
    }
    std::sort(CleanSRARematIDs.begin(), CleanSRARematIDs.end());
  }

  static uint32_t EstimateLoadConstantInsns(uint64_t Constant) {
    const bool Is64Bit = (Constant >> 32) != 0;
    const int UpperBound = Is64Bit ? 4 : 2;
    const uint64_t EffConstant = Is64Bit ? Constant : (Constant & 0xFFFF'FFFFULL);
    int NonZero = 0;
    int NonOnes = 0;
    for (int i = 0; i < UpperBound; ++i) {
      const uint16_t Part = static_cast<uint16_t>(EffConstant >> (i * 16));
      if (Part != 0) {
        ++NonZero;
      }
      if (Part != 0xFFFF) {
        ++NonOnes;
      }
    }
    if (NonZero <= 1 || NonOnes <= 1) {
      return 1;
    }
    if (ARMEmitter::Emitter::IsImmLogical(EffConstant, Is64Bit ? 64 : 32)) {
      return 1;
    }
    if (NonZero == 2 || NonOnes == 2) {
      return 2;
    }
    if (NonZero == 3 || NonOnes == 3) {
      return 3;
    }
    return 4;
  }

  RematTier GetRematTier(uint32_t NodeID, const IROp_Header* IROp) const {
    if (IROp->Op == OP_CONSTANT) {
      const auto* Op = IROp->C<IR::IROp_Constant>();
      if (Op->Pad == ConstPad::NoPad && EstimateLoadConstantInsns(Op->Constant) <= 2) {
        return RematTier::Immediate;
      }
      return RematTier::DirectLoad;
    }
    if (IROp->Op == OP_ENTRYPOINTOFFSET || IROp->Op == OP_VECTORIMM) {
      return RematTier::Immediate;
    }
    if (IsSRARematOp(IROp) && IROp->Args[0].IsImmediate() && HasSortedID(CleanSRARematIDs, NodeID)) {
      const auto Base = PhysicalRegister(IROp->Args[0]);
      if (Base.AsRegClass() == RegClass::GPRFixed && Base.Reg < FirstFlagReg) {
        return RematTier::Immediate;
      }
    }
    if (IROp->Op == OP_LOADNAMEDVECTORCONSTANT) {
      const auto* Op = IROp->C<IR::IROp_LoadNamedVectorConstant>();
      const auto Size = IROp->Size;
      switch (Op->Constant) {
      case IR::NamedVectorConstant::NAMED_VECTOR_ZERO: return RematTier::Immediate;
      case IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_I32:
        if (Size == OpSize::i32Bit || Size == OpSize::i64Bit || Size == OpSize::i128Bit || (Size == OpSize::i256Bit && SupportsSVE256)) {
          return RematTier::Immediate;
        }
        break;
      case IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_I64:
        if (Size == OpSize::i256Bit && SupportsSVE256) {
          return RematTier::Immediate;
        }
        break;
      case IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I32:
      case IR::NamedVectorConstant::NAMED_VECTOR_CVTMAX_F32_I64:
        if (Size == OpSize::i32Bit || Size == OpSize::i64Bit || Size == OpSize::i128Bit) {
          return RematTier::Immediate;
        }
        break;
      default: break;
      }

      // Direct 1-instruction ldr s/d/q from immutable CpuStateFrame::Pointers.NamedVectorConstants
      // avoids stack spill store + spill slot allocation. Never remat i256Bit (pointer-indirected 2-insn load).
      if ((Size == OpSize::i32Bit || Size == OpSize::i64Bit || Size == OpSize::i128Bit) &&
          Op->Constant < IR::NamedVectorConstant::NAMED_VECTOR_CONST_POOL_MAX) {
        const uint32_t SizeBytes = IR::OpSizeToSize(Size);
        const uint32_t ConstantOffset = ARRAY_OFFSETOF(Core::CpuStateFrame, Pointers.NamedVectorConstants, Op->Constant);
        if (ConstantOffset <= 255U || ((ConstantOffset & (SizeBytes - 1U)) == 0 && (ConstantOffset / SizeBytes) <= 4095U)) {
          return RematTier::DirectLoad;
        }
      }
      return RematTier::None;
    }
    if (IROp->Op == OP_LOADCONTEXT) {
      const auto* Op = IROp->C<IR::IROp_LoadContext>();
      if ((Op->Class != RegClass::GPR && Op->Class != RegClass::FPR) || IROp->Size == OpSize::i256Bit) {
        return RematTier::None;
      }
      const uint32_t Size = IR::OpSizeToSize(IROp->Size);
      if (IsRematerializableContextRange(Op->Offset, Size) && (HasSortedID(CleanCtxRematIDs, NodeID) || IsContextRangeClean(Op->Offset, Size))) {
        return RematTier::DirectLoad;
      }
    }
    return RematTier::None;
  }

  bool Rematerializable(uint32_t NodeID, const IROp_Header* IROp) const {
    return GetRematTier(NodeID, IROp) != RematTier::None;
  }

  Ref InsertFill(Ref Node) {
    const auto* IROp = IR->GetOp<IROp_Header>(Node);
    const uint32_t NodeID = IR->GetID(Node).Value;

    // Remat if we can
    if (Rematerializable(NodeID, IROp)) {
      if (IROp->Op == OP_CONSTANT) {
        const auto* Op = IROp->C<IR::IROp_Constant>();
        const uint64_t Const = Op->Constant;
        return IREmit->_Constant(Const, Op->Pad, Op->MaxBytes);
      }
      if (IROp->Op == OP_ENTRYPOINTOFFSET) {
        const auto* Op = IROp->C<IR::IROp_EntrypointOffset>();
        auto Remat = IREmit->_EntrypointOffset(IROp->Size, Op->Offset);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_VECTORIMM) {
        const auto* Op = IROp->C<IR::IROp_VectorImm>();
        return IREmit->_VectorImm(IROp->Size, IROp->ElementSize, Op->Immediate, Op->ShiftAmount, Op->Do64BitExpansion);
      }
      if (IROp->Op == OP_ADD) {
        auto Remat = IREmit->IREmitterBase::_Add(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_SUB) {
        auto Remat = IREmit->IREmitterBase::_Sub(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_AND) {
        auto Remat = IREmit->IREmitterBase::_And(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_OR) {
        auto Remat = IREmit->IREmitterBase::_Or(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_XOR) {
        auto Remat = IREmit->IREmitterBase::_Xor(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_LSHL) {
        auto Remat = IREmit->IREmitterBase::_Lshl(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_LSHR) {
        auto Remat = IREmit->IREmitterBase::_Lshr(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_ASHR) {
        auto Remat = IREmit->IREmitterBase::_Ashr(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_ROR) {
        auto Remat = IREmit->IREmitterBase::_Ror(IROp->Size, IROp->Args[0], IROp->Args[1]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_BFE) {
        const auto* Op = IROp->C<IR::IROp_Bfe>();
        auto Remat = IREmit->IREmitterBase::_Bfe(IROp->Size, Op->Width, Op->lsb, IROp->Args[0]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_SBFE) {
        const auto* Op = IROp->C<IR::IROp_Sbfe>();
        auto Remat = IREmit->IREmitterBase::_Sbfe(IROp->Size, Op->Width, Op->lsb, IROp->Args[0]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_NEG) {
        const auto* Op = IROp->C<IR::IROp_Neg>();
        auto Remat = IREmit->IREmitterBase::_Neg(IROp->Size, IROp->Args[0], Op->Cond);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_NOT) {
        auto Remat = IREmit->IREmitterBase::_Not(IROp->Size, IROp->Args[0]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_REV) {
        auto Remat = IREmit->IREmitterBase::_Rev(IROp->Size, IROp->Args[0]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_RBIT) {
        auto Remat = IREmit->IREmitterBase::_Rbit(IROp->Size, IROp->Args[0]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_COUNTLEADINGZEROES) {
        auto Remat = IREmit->IREmitterBase::_CountLeadingZeroes(IROp->Size, IROp->Args[0]);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_VCASTFROMGPR) {
        return IREmit->IREmitterBase::_VCastFromGPR(IROp->Size, IROp->ElementSize, IROp->Args[0]);
      }
      if (IROp->Op == OP_VDUPFROMGPR) {
        return IREmit->IREmitterBase::_VDupFromGPR(IROp->Size, IROp->ElementSize, IROp->Args[0]);
      }
      if (IROp->Op == OP_LOADNAMEDVECTORCONSTANT) {
        const auto* Op = IROp->C<IR::IROp_LoadNamedVectorConstant>();
        auto Remat = IREmit->_LoadNamedVectorConstant(IROp->Size, Op->Constant);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
      if (IROp->Op == OP_LOADCONTEXT) {
        const auto* Op = IROp->C<IR::IROp_LoadContext>();
        auto Remat = IREmit->_LoadContext(IROp->Size, Op->Class, Op->Offset);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
    }

    // Otherwise fill from stack
    LOGMAN_THROW_A_FMT(HasSpillSlots, "Node must have been spilled");
    const uint32_t SlotPlusOne = GetSpillSlot(NodeID);
    LOGMAN_THROW_A_FMT(SlotPlusOne >= 1, "Node must have been spilled");

    const auto RegClass = GetRegClassFromNode(IROp);
    return IREmit->_FillRegister(IROp->Size, IROp->ElementSize, SlotPlusOne - 1, RegClass);
  }

  // IP of next-use of each source. IPs are measured from the end of the block,
  // so we don't need to size the block up-front. Persistent and self-restoring:
  // CalculateNextUses pushes each prior value onto SourcesNextUses in reverse
  // order and the forward pass pops them back in forward order (SourceIndex == 0
  // at block end), restoring every modified entry to 0.
  fextl::vector<uint32_t> NextUses;

  bool AnySpilled {};

  bool IsValidArg(OrderedNodeWrapper Arg) const {
    if (Arg.IsInvalid()) {
      return false;
    }

    auto Op = IR->GetOp<IROp_Header>(Arg)->Op;
    return Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET;
  }

  static uint64_t GetRegBit(PhysicalRegister Reg) {
    return RegisterBits[Reg.Raw];
  }

  // The registers of one class that are in a set, starting from the lowest bit. Only for the classes that this pass hands out.
  uint32_t GetRegsOfClass(uint64_t Registers, RegClass Class) const {
    LOGMAN_THROW_A_FMT(Class == RegClass::GPR || Class == RegClass::FPR, "Not a class to allocate from");
    Registers &= ClassRegisters[FEXCore::ToUnderlying(Class)];
    // One of the halves is empty.
    return Registers | Registers >> 32;
  }

  // Some ops that can fault write their results to registers that are arguments. These writes come after the point where they fault. Not
  // inlined because few ops need it, and the loop that calls it has no registers left.
  [[gnu::noinline]] uint64_t GetWrittenArguments(const IROp_Header* IROp, Ref* PoppedAddress) const {
    uint64_t Written = 0;
    for (int i = 0; i < IR::GetRAArgs(IROp->Op); ++i) {
      auto Arg = IROp->Args[i];
      Arg.ClearKill();
      if (!IsValidArg(Arg)) {
        continue;
      }
      const Ref Value = IR->GetNode(Arg);
      const auto Reg = PreferredReg(Value);
      if (Reg.IsInvalid() || RegToSSA[Reg.Raw] != Value) {
        continue;
      }
      const auto ArgOp = IR->GetOp<IROp_Header>(Value)->Op;
      if (ArgOp != OP_ALLOCATEGPR && ArgOp != OP_ALLOCATEGPRAFTER && ArgOp != OP_ALLOCATEFPR) {
        if ((IROp->Op == OP_REPSCAS || IROp->Op == OP_REPCMPS) && ArgOp == OP_RMWHANDLE) {
          // RepScas/RepCmps update guest RDI/RSI/RCX in place via RMWHandle so architectural
          // progress stays live in SRA registers if a memory load faults mid-scan.
        } else {
          // The stack pointer of a POP was copied from the same register before, or from RBP by LEAVE, which can run again with that.
          // Only the last POP of an instruction can write it to the guest register.
          if (IROp->Op != OP_POP || Value == *PoppedAddress) {
            continue;
          }
          *PoppedAddress = Value;
        }
      }
      Written |= GetRegBit(Reg);
    }
    return Written;
  }

  bool IsInRegisterFile(Ref Node, uint64_t FreeRegs) const {
    LOGMAN_THROW_A_FMT(IR->GetID(Node).Value < SSACount, "Only old nodes looked up");

    const PhysicalRegister Reg = CurrentReg(Node);
    return (FreeRegs & GetRegBit(Reg)) == 0 && RegToSSA[Reg.Raw] == Node;
  }

  void FreeReg(PhysicalRegister Reg) {
    LOGMAN_THROW_A_FMT(!(Available & GetRegBit(Reg)), "Register double-free");

    Available |= GetRegBit(Reg);
  }

  bool HasSource(IROp_Header* I, PhysicalRegister Reg) {
    int NumArgs = IR::GetRAArgs(I->Op);
    for (int s = 0; s < NumArgs; ++s) {
      if (I->Args[s].IsImmediate()) {
        // When spilling for a destination, we'll see register sources
        if (PhysicalRegister(I->Args[s]) == Reg) {
          return true;
        }
      } else {
        // When spilling for SRA correctness, we'll see SSA sources. This is
        // pretty obscure.
        auto V = I->Args[s];
        V.ClearKill();

        if (IsValidArg(V) && CurrentReg(IR->GetNode(V)) == Reg) {
          return true;
        }
      }
    }

    return false;
  }

  // Sets the kill bit of an argument if it's the last use of a value. This is for a walk that comes from the end of the block, so the first
  // use that it finds is the last one. That is hard to predict, so there is always a store. Invalid arguments need no check, see Run.
  [[gnu::always_inline]] void MarkLastUse(const IRListView& IR, OrderedNodeWrapper* WArg, uint32_t CurBackOp) {
    auto Arg = *WArg;
    const Ref Value = IR.GetNode(Arg);
    if (!Value->FoundLastUse) {
      const uint32_t ValID = Arg.ID().Value;
      Arg.SetKill();
      NodeLastUseBackIdx[ValID] = CurBackOp;
    }
    *WArg = Arg;
    Value->FoundLastUse = 1;
  }

  // The value that a store of a statically allocated register stores.
  static Ref GetStoredValue(const IRListView& IR, const IROp_Header* IROp) {
    auto V = IROp->Args[0];
    V.ClearKill();
    return IR.GetNode(V);
  }

  // The statically allocated register that an op loads or stores.
  [[gnu::always_inline]] PhysicalRegister DecodeSRAReg(const IROp_Header* IROp, Ref Node) const {
    if (IROp->Op == OP_STOREREGISTER) {
      return PhysicalRegister(Node);
    } else if (IROp->Op == OP_LOADREGISTER) {
      const IROp_LoadRegister* Op = IROp->C<IR::IROp_LoadRegister>();

      LOGMAN_THROW_A_FMT(Op->Class == RegClass::GPR || Op->Class == RegClass::FPR, "SRA classes");
      return PhysicalRegister {Op->Class == RegClass::FPR ? RegClass::FPRFixed : RegClass::GPRFixed, uint8_t(Op->Reg)};
    }

    const bool IsAF = IROp->Op == OP_LOADAF || IROp->Op == OP_STOREAF;
    return PhysicalRegister {RegClass::GPRFixed, uint8_t(FirstFlagReg + IsAF)};
  }

  // SRAReg is only used for stores of statically allocated registers. Loads don't get here.
  [[gnu::always_inline]] static bool IsTrivial(Ref Node, const IROp_Header* Header, PhysicalRegister SRAReg) {
    switch (Header->Op) {
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF: return PhysicalRegister(Header->Args[0]) == SRAReg;
    case OP_ALLOCATEGPR:
    case OP_ALLOCATEGPRAFTER:
    case OP_ALLOCATEFPR: return true;
    case OP_RMWHANDLE: return PhysicalRegister(Node) == PhysicalRegister(Header->Args[0]);
    default: return false;
    }
  }

  // Helper macro to walk the set bits b in a 32-bit word x, using ffs to get
  // the next set bit and then clearing on each iteration.
#define foreach_bit(b, x) for (uint32_t __x = (x), b; ((b) = __builtin_ffs(__x) - 1, __x); __x &= ~(1 << (b)))

  // Forgets which nodes want the registers in a set of statically allocated ones.
  [[gnu::noinline]] void ClearPreferences(uint64_t Registers) {
    for (; Registers != 0; Registers &= Registers - 1) {
      const uint32_t Bit = std::countr_zero(Registers);
      const PhysicalRegister Reg {Bit < 32 ? RegClass::GPRFixed : RegClass::FPRFixed, uint8_t(31 - Bit % 32)};
      LOGMAN_THROW_A_FMT(GetRegBit(Reg) == 1ULL << Bit, "Only statically allocated registers");
      RegToSSA[Reg.Raw] = nullptr;
    }
  }

  void CalculateNextUses(IROp_CodeBlock* BlockIROp, IROp_Header* Until) {
    SourcesNextUses.clear();
    if (NextUses.size() < SSACount) [[unlikely]] {
      NextUses.resize(SSACount, 0U);
    }

    const uintptr_t ListBase = IR->GetListData();
    const uintptr_t DataBase = IR->GetData();
    const OrderedNodeWrapper BeginWrap = BlockIROp->Begin;

    // IP relative to the end of the block.
    uint32_t IP = 1;

    for (OrderedNodeWrapper CurWrap = BlockIROp->Last;;) {
      Ref CodeNode = CurWrap.GetNode(ListBase);
      const IROp_Header* IROp = CodeNode->Op(DataBase);
      if (IROp == Until) {
        break;
      }

      const int NumArgs = OpTraits[IROp->Op] >> TRAIT_ARGS_SHIFT;
      for (int i = NumArgs - 1; i >= 0; --i) {
        auto V = IROp->Args[i];
        V.ClearKill();

        if (!V.IsInvalid()) {
          const auto ArgOp = V.GetNode(ListBase)->Op(DataBase)->Op;
          if (ArgOp != OP_INLINECONSTANT && ArgOp != OP_INLINEENTRYPOINTOFFSET) {
            const uint32_t Index = V.ID().Value;

            SourcesNextUses.push_back(NextUses[Index]);
            NextUses[Index] = IP;
          }
        }
      }

      // IP is relative to block end and we iterate backwards, so increment.
      ++IP;

      if (CurWrap == BeginWrap) {
        break;
      }
      CurWrap = CodeNode->Header.Previous;
    }

    SourceIndex = SourcesNextUses.size();
  }

  bool IsSpillableSize(RegClass Class, OpSize Size) const {
    if (Class == RegClass::GPR) {
      return Size == OpSize::i8Bit || Size == OpSize::i16Bit || Size == OpSize::i32Bit || Size == OpSize::i64Bit;
    }
    return Size == OpSize::i32Bit || Size == OpSize::i64Bit || Size == OpSize::i128Bit || (Size == OpSize::i256Bit && SupportsSVE256);
  }

  void EmitSpillForNode(const IROp_Header* Header, uint32_t Value, PhysicalRegister Reg, RegClass Class) {
    LOGMAN_THROW_A_FMT(Class == GetRegClassFromNode(Header), "Consistent");

    // SpillSlotsGen allocation and generation advance are deferred until first spill.
    if (!HasSpillSlots) {
      CurrentSpillSlotsGenTag += SpillGenStep;
      if (CurrentSpillSlotsGenTag == 0) [[unlikely]] {
        CurrentSpillSlotsGenTag = SpillGenStep;
        std::fill(SpillSlotsGen.begin(), SpillSlotsGen.end(), 0U);
      }
      if (SpillSlotsGen.size() < SSACount) [[unlikely]] {
        SpillSlotsGen.resize(SSACount, 0U);
      }
      HasSpillSlots = true;
    }

    const int Pool = GetSpillPool(Class, Header->Size);
    const uint32_t TotalSlots = IR->GetHeader()->SpillSlots;
    const bool IsPairableFPR128 = !SupportsSVE256 && Class == RegClass::FPR && Header->Size == OpSize::i128Bit;
    uint32_t Slot;
    if (Pool >= 0 && ((TotalSlots >= AggressiveSpillReuseThreshold && !FreeSpillSlots[Pool].Empty()) ||
                      (TotalSlots >= MinSpillSlotsBeforeReuse && FreeSpillSlots[Pool].Size() >= 2))) {
      bool PoppedAdjacent = false;
      if (IsPairableFPR128) {
        const auto TryAdjacentTo = [&](uint32_t Anchor) {
          if (Anchor <= 63U && FreeSpillSlots[Pool].TryPopValue(Anchor + 1U)) {
            Slot = Anchor + 1U;
            return true;
          }
          if (Anchor > 0U && Anchor <= 64U && FreeSpillSlots[Pool].TryPopValue(Anchor - 1U)) {
            Slot = Anchor - 1U;
            return true;
          }
          return false;
        };
        if (LastSpilledFPR128Slot != UINT32_MAX && TryAdjacentTo(LastSpilledFPR128Slot)) {
          PoppedAdjacent = true;
        } else {
          for (int i = static_cast<int>(SpillPairWindowCount) - 1; i >= 0; --i) {
            const auto& First = SpillPairWindow[i];
            if (First.Kind == SpillPairKind::SpillRegister && TryAdjacentTo(First.Slot)) {
              PoppedAdjacent = true;
              break;
            }
          }
        }
      }
      if (!PoppedAdjacent) {
        Slot = FreeSpillSlots[Pool].PopFront();
      }
      LOGMAN_THROW_A_FMT(!SpillSlotInUse[Slot], "Reused spill slot still in use");
      SpillSlotInUse[Slot] = 1;
      if (IsPairableFPR128) {
        LastSpilledFPR128Slot = PoppedAdjacent ? UINT32_MAX : Slot;
      }
    } else {
      Slot = IR->GetHeader()->SpillSlots++;
      SpillSlotPool.push_back(static_cast<int8_t>(Pool));
      SpillSlotInUse.push_back(1);
      if (IsPairableFPR128) {
        const bool PairedWithLast =
          LastSpilledFPR128Slot != UINT32_MAX &&
          ((Slot == LastSpilledFPR128Slot + 1U && LastSpilledFPR128Slot <= 63U) || (LastSpilledFPR128Slot == Slot + 1U && Slot <= 63U));
        LastSpilledFPR128Slot = PairedWithLast ? UINT32_MAX : Slot;
      }
    }

    if (Pool >= 0) {
      ActiveSpillSlots.push_back(Slot);
    }

    // We must map here in case we're spilling something we shuffled.
    auto SpillOp = IREmit->_SpillRegister(OrderedNodeWrapper::FromImmediate(Reg.Raw), Slot, Class);
    SpillOp.first->Header.Size = Header->Size;
    SpillOp.first->Header.ElementSize = Header->ElementSize;
    SetSpillSlot(Value, Slot + 1);
  }

  void SpillReg(RegClass Class, IROp_CodeBlock* Block, IROp_Header* Exclude) {
    // We're about to use next-use information, so calculate it.
    if (!AnySpilled) {
      CalculateNextUses(Block, Exclude);
      ScanBlockSpillInfo(Block, Exclude);
    }

    // Find the best node to spill according to the "furthest-first" heuristic.
    // Since we defined IPs relative to the end of the block, the furthest
    // next-use has the /smallest/ unsigned IP.
    Ref Candidate = nullptr;
    uint32_t BestDistance = UINT32_MAX;
    uint8_t BestReg = ~0;
    uint32_t Allocated = GetRegsOfClass(~Available & ~CurrentBlockReservedRegs, Class);

    foreach_bit(i, Allocated) {
      Ref Node = RegToSSA[PhysicalRegister(Class, i).Raw];
      LOGMAN_THROW_A_FMT(Node != nullptr, "Invariant3");

      auto Reg = CurrentReg(Node);
      LOGMAN_THROW_A_FMT(Reg.Reg == i, "Invariant4");

      // Skip any source used by the current instruction, it is unspillable.
      if (!HasSource(Exclude, Reg)) {
        const uint32_t NodeID = IR->GetID(Node).Value;
        uint32_t NextUse = NextUses[NodeID];

        // Prioritize pure immediate/SRA-offset remat first (+0), direct-STATE load remat
        // or already-spilled values second (+50000: 0 store, 0 new slot, 1 load),
        // and fresh stack spills last (+100000: 1 store + 1 slot + 1 load).
        const bool NodeSpilled = HasSpillSlots && GetSpillSlot(NodeID) != 0;
        const auto Tier = GetRematTier(NodeID, IR->GetOp<IROp_Header>(Node));
        if (Tier == RematTier::Immediate) {
          // Tier 0 (+0)
        } else if (Tier == RematTier::DirectLoad || NodeSpilled) {
          NextUse += 50000;
        } else {
          NextUse += 100000;
        }

        if (NextUse < BestDistance) {
          BestDistance = NextUse;
          BestReg = i;
          Candidate = Node;
        }
      }
    }

    LOGMAN_THROW_A_FMT(Candidate != nullptr, "must've found something..");

    PhysicalRegister Reg = CurrentReg(Candidate);
    LOGMAN_THROW_A_FMT(Reg.Reg == BestReg, "Invariant6");

    IROp_Header* Header = IR->GetOp<IROp_Header>(Candidate);
    uint32_t Value = IR->GetID(Candidate).Value;
    bool Spilled = HasSpillSlots && GetSpillSlot(Value) != 0;

    // If we already spilled the Candidate, we don't need to spill again.
    // Similarly, if we can rematerialize the instruction, we don't spill it.
    if (!Spilled && !Rematerializable(Value, Header)) {
      EmitSpillForNode(Header, Value, Reg, Reg.AsRegClass());
    }

    // Now that we've spilled the value, take it out of the register file
    FreeReg(Reg);
    AnySpilled = true;
  }

  void RemapReg(Ref Node, PhysicalRegister Reg) {
    RegToSSA[Reg.Raw] = Node;
    Node->CurrentReg = Reg.Raw;
  }

  // Record a given assignment of register Reg to Node. The caller takes it out of the available ones.
  void RecordReg(Ref Node, PhysicalRegister Reg) {
    RemapReg(Node, Reg);
    Node->Reg = Reg.Raw;
  }

  void SetReg(Ref Node, PhysicalRegister Reg) {
    LOGMAN_THROW_A_FMT(Available & GetRegBit(Reg), "Precondition");

    Available &= ~GetRegBit(Reg);
    RecordReg(Node, Reg);
  }

  // The register that the result of an op should get. Invalid if there is none left.
  PhysicalRegister ChooseReg(const IROp_Header* IROp, uint32_t Traits, uint64_t FreeRegs) const {
    // Try to handle tied registers. This can fail, the JIT will insert moves.
    int TiedCandidates[3];
    const int NumTied = GetTiedCandidates(IROp, TiedCandidates);
    if (NumTied > 0) {
      const bool IsAES = IROp->Op == OP_VAESENC || IROp->Op == OP_VAESENCLAST || IROp->Op == OP_VAESDEC || IROp->Op == OP_VAESDECLAST ||
                         IROp->Op == OP_VAESKEYGENASSIST;
      const PhysicalRegister AESConflict = (IsAES && IROp->Args[1].IsImmediate()) ? PhysicalRegister(IROp->Args[1]) : PhysicalRegister::Invalid();
      for (int i = 0; i < NumTied; ++i) {
        const auto Arg = IROp->Args[TiedCandidates[i]];
        if (!Arg.IsImmediate()) {
          continue;
        }
        const auto Reg = PhysicalRegister(Arg);
        if (Reg != AESConflict && Reg.AsRegClass() != RegClass::GPRFixed && Reg.AsRegClass() != RegClass::FPRFixed && (FreeRegs & GetRegBit(Reg))) {
          return Reg;
        }
      }
    }

    RegClass Class = static_cast<RegClass>((Traits >> TRAIT_CLASS_SHIFT) & TRAIT_CLASS_MASK);
    if (Class == RegClass::Complex) {
      Class = GetRegClassFromNode(IROp);
    }
    uint32_t Free = GetRegsOfClass(FreeRegs, Class);

    // Try to coalesce reserved pairs. Just a heuristic to remove some moves.
    if (Traits & TRAIT_IS_ALLOCATE) [[unlikely]] {
      if (IROp->Op == OP_ALLOCATEGPR && IROp->C<IROp_AllocateGPR>()->ForPair) {
        // Only choose base register R if R and R + 1 are both free
        uint32_t Pairs = Free & (Free >> 1);

        // Only consider aligned registers in the pair region
        constexpr uint32_t EVEN_BITS = 0x55555555;
        Pairs &= (EVEN_BITS & ((1u << PairRegs) - 1));

        if (Pairs) {
          return PhysicalRegister(RegClass::GPR, std::countr_zero(Pairs));
        }
      } else if (IROp->Op == OP_ALLOCATEGPRAFTER) {
        auto After = PhysicalRegister(IROp->Args[0]);
        if ((After.Reg & 1) == 0 && Free & (1ull << (After.Reg + 1))) {
          return PhysicalRegister(RegClass::GPR, After.Reg + 1);
        }
      }
    }

    if (Free) {
      if (const uint32_t ConflictMask = GetAliasingConflictMask(IROp, Traits >> TRAIT_ARGS_SHIFT, Class); ConflictMask) {
        if (const uint32_t NonConflicting = Free & ~ConflictMask; NonConflicting) {
          Free = NonConflicting;
        }
      }
      if ((Traits & TRAIT_PAIR_CANDIDATE) && HasActivePairWindow()) [[unlikely]] {
        uint32_t MustAvoid {};
        uint32_t PreferAvoid {};
        GetPairWindowAvoidMasks(IROp, Class, MustAvoid, PreferAvoid);
        if (const uint32_t Best = Free & ~PreferAvoid; PreferAvoid && Best) {
          Free = Best;
        } else if (const uint32_t Good = Free & ~MustAvoid; MustAvoid && Good) {
          Free = Good;
        }
      }
      return PhysicalRegister(Class, std::countr_zero(Free));
    }

    return PhysicalRegister::Invalid();
  }

  // Assign a register for a node that this pass adds, spilling if necessary.
  void AssignReg(IROp_Header* IROp, IROp_CodeBlock* Block, Ref CodeNode, IROp_Header* Pivot) {
    LOGMAN_THROW_A_FMT(PreferredReg(CodeNode).IsInvalid(), "Only nodes from before this pass have preferences");

    if (const auto Reg = ChooseReg(IROp, OpTraits[IROp->Op], Available); !Reg.IsInvalid()) {
      SetReg(CodeNode, Reg);
    } else {
      SpillAndAssignReg(IROp, Block, CodeNode, Pivot);
    }
  }

  // Assign a register for a given Node if there is none left. This inserts a spill instruction before CodeNode.
  [[gnu::noinline]] void SpillAndAssignReg(IROp_Header* IROp, IROp_CodeBlock* Block, Ref CodeNode, IROp_Header* Pivot) {
    // Spill to make room in the register file.
    const RegClass Class = GetRegClassFromNode(IROp);
    IREmit->SetWriteCursorBefore(CodeNode);
    SpillReg(Class, Block, Pivot);

    // Assign a free register in the appropriate class.
    const uint32_t Free = GetRegsOfClass(Available, Class);
    LOGMAN_THROW_A_FMT(Free != 0, "Post-condition of spilling");
    SetReg(CodeNode, PhysicalRegister(Class, std::countr_zero(Free)));
  }

  // Evict a live SSA value currently occupying SRAReg before an SRA load/store.
  [[gnu::noinline]] void EvictSRAReg(PhysicalRegister SRAReg, Ref Old, Ref CodeNode, IROp_CodeBlock* BlockIROp, IROp_Header* IROp,
                                     uint64_t& FreeRegs) {
    IREmit->SetWriteCursorBefore(CodeNode);

    const RegClass Class = SRAReg.AsRegClass() == RegClass::FPRFixed ? RegClass::FPR : RegClass::GPR;
    Available = FreeRegs;

    // When no dynamic register of Class is free, evicting SRAReg by copy would force a
    // cascading spill of some dynamic register. Drop Old directly if it is already spilled
    // or rematerializable (0 instructions), or spill Old straight from SRAReg when no
    // spillable dynamic register is cheaper/further (saving the copy and keeping hotter
    // dynamic values live).
    if (GetRegsOfClass(Available, Class) == 0) {
      if (!AnySpilled) {
        CalculateNextUses(BlockIROp, IROp);
        ScanBlockSpillInfo(BlockIROp, IROp);
        AnySpilled = true;
      }

      const IROp_Header* OldHeader = IR->GetOp<IROp_Header>(Old);
      const uint32_t OldID = IR->GetID(Old).Value;
      const bool OldSpilled = HasSpillSlots && GetSpillSlot(OldID) != 0;
      if (OldSpilled || Rematerializable(OldID, OldHeader)) {
        FreeReg(SRAReg);
        FreeRegs = Available;
        return;
      }

      if (GetRegClassFromNode(OldHeader) == Class && IsSpillableSize(Class, OldHeader->Size)) {
        const uint32_t OldScore = NextUses[OldID] + 100000;
        uint32_t BestDynamicScore = UINT32_MAX;
        const uint32_t Allocated = GetRegsOfClass(~Available & ~CurrentBlockReservedRegs, Class);
        foreach_bit(i, Allocated) {
          Ref Node = RegToSSA[PhysicalRegister(Class, i).Raw];
          LOGMAN_THROW_A_FMT(Node != nullptr, "Invariant3");
          const auto Reg = CurrentReg(Node);
          if (!HasSource(IROp, Reg)) {
            const uint32_t NodeID = IR->GetID(Node).Value;
            uint32_t Score = NextUses[NodeID];
            const bool NodeSpilled = HasSpillSlots && GetSpillSlot(NodeID) != 0;
            const auto Tier = GetRematTier(NodeID, IR->GetOp<IROp_Header>(Node));
            if (Tier == RematTier::Immediate) {
              // Tier 0 (+0)
            } else if (Tier == RematTier::DirectLoad || NodeSpilled) {
              Score += 50000;
            } else {
              Score += 100000;
            }
            if (Score < BestDynamicScore) {
              BestDynamicScore = Score;
            }
          }
        }

        if (OldScore <= BestDynamicScore) {
          EmitSpillForNode(OldHeader, OldID, SRAReg, Class);
          FreeReg(SRAReg);
          FreeRegs = Available;
          return;
        }
      }
    }

    Ref Copy;
    if (Class == RegClass::FPR) {
      IROp_Header* Header = IR->GetOp<IROp_Header>(Old);
      Copy = IREmit->_VMov(Header->Size, OrderedNodeWrapper::FromImmediate(SRAReg.Raw));
    } else {
      Copy = IREmit->_Copy(OrderedNodeWrapper::FromImmediate(SRAReg.Raw));
    }

    FreeReg(SRAReg);
    AssignReg(IR->GetOp<IROp_Header>(Copy), BlockIROp, Copy, IROp);
    RemapReg(Old, PhysicalRegister(Copy));
    FreeRegs = Available;
  }

  // Fill spilled sources and update next-use tracking when a block has spilled.
  [[gnu::noinline]] bool FillSpilledSources(Ref CodeNode, IROp_CodeBlock* BlockIROp, IROp_Header* IROp, int NumArgs, uint64_t& FreeRegs,
                                            PhysicalRegister DirectSRAReg = PhysicalRegister::Invalid()) {
    bool InsertedAny = false;
    Available = FreeRegs;
    for (int s = 0; s < NumArgs; ++s) {
      auto V = IROp->Args[s];
      V.ClearKill();

      if (!IsValidArg(V)) {
        continue;
      }

      Ref Old = IR->GetNode(V);

      SourceIndex--;
      LOGMAN_THROW_A_FMT(SourceIndex >= 0, "Consistent source count");
      NextUses[V.ID().Value] = SourcesNextUses[SourceIndex];

      if (!IsInRegisterFile(Old, Available)) {
        IREmit->SetWriteCursorBefore(CodeNode);
        InsertedAny = true;

        Ref Fill = InsertFill(Old);
        IROp_Header* FillHeader = IR->GetOp<IROp_Header>(Fill);
        const RegClass FillClass = GetRegClassFromNode(FillHeader);
        const bool CanDirectSRA = !DirectSRAReg.IsInvalid() && (Available & GetRegBit(DirectSRAReg)) != 0 &&
                                  ((DirectSRAReg.AsRegClass() == RegClass::GPRFixed && FillClass == RegClass::GPR) ||
                                   (DirectSRAReg.AsRegClass() == RegClass::FPRFixed && FillClass == RegClass::FPR));
        if (CanDirectSRA) {
          SetReg(Fill, DirectSRAReg);
        } else {
          AssignReg(FillHeader, BlockIROp, Fill, IROp);
        }
        RemapReg(Old, PhysicalRegister(Fill));
      }
    }
    FreeRegs = Available;
    return InsertedAny;
  }

  // Propagate a valid SRA preference backward through a killed TiedSource operand.
  // When an op has multiple equivalent tied candidates (e.g. VBSL, VBlendMask,
  // VFMin/VFMax, VAES*), pick the candidate produced latest in the block (highest SSA ID)
  // to minimize live-range extension and avoid colliding with live SRA inputs.
  [[gnu::noinline]] void PropagateTiedPreference(const IRListView& View, const IROp_Header* IROp, int NumArgs, PhysicalRegister ValidPref,
                                                 uint64_t& ChainedPreferences) {
    int Candidates[3];
    const int NumCandidates = GetTiedCandidates(IROp, Candidates);
    if (NumCandidates == 0) {
      return;
    }

    // VInsElement with DestVector == SrcVector still executes in place via single INS.
    const bool AllowSelfAlias = IROp->Op == OP_VINSELEMENT;

    Ref BestNode = nullptr;
    uint32_t BestID = 0;

    for (int c = 0; c < NumCandidates; ++c) {
      const int TiedIdx = Candidates[c];
      if (TiedIdx < 0 || TiedIdx >= NumArgs) {
        continue;
      }
      const auto TiedArg = IROp->Args[TiedIdx];
      if (TiedArg.IsInvalid() || TiedArg.IsImmediate() || !TiedArg.HasKill()) {
        continue;
      }
      auto TiedArgUnmarked = TiedArg;
      TiedArgUnmarked.ClearKill();
      if (!IsValidArg(TiedArgUnmarked)) {
        continue;
      }
      const uint32_t TiedID = TiedArgUnmarked.ID().Value;
      if (!AllowSelfAlias) {
        bool AliasesOther = false;
        for (int i = 0; i < NumArgs; ++i) {
          if (i == TiedIdx || IROp->Args[i].IsInvalid() || IROp->Args[i].IsImmediate()) {
            continue;
          }
          if (IROp->Args[i].ID().Value == TiedID) {
            AliasesOther = true;
            break;
          }
        }
        if (AliasesOther) {
          continue;
        }
      }
      Ref TiedNode = View.GetNode(TiedArgUnmarked);
      if (!PreferredReg(TiedNode).IsInvalid()) {
        continue;
      }
      const IROp_Header* TiedOp = IR->GetOp<IROp_Header>(TiedNode);
      const auto TiedClass = GetRegClassFromNode(TiedOp);
      const bool ClassMatches = (ValidPref.AsRegClass() == RegClass::GPRFixed && TiedClass == RegClass::GPR) ||
                                (ValidPref.AsRegClass() == RegClass::FPRFixed && TiedClass == RegClass::FPR);
      const bool IsSRAOp = TiedOp->Op == OP_LOADREGISTER || TiedOp->Op == OP_LOADPF || TiedOp->Op == OP_LOADAF ||
                           TiedOp->Op == OP_ALLOCATEGPR || TiedOp->Op == OP_ALLOCATEGPRAFTER || TiedOp->Op == OP_ALLOCATEFPR;
      if (ClassMatches && !IsSRAOp && (!BestNode || TiedID > BestID)) {
        BestNode = TiedNode;
        BestID = TiedID;
      }
    }

    if (BestNode) {
      BestNode->PreferredReg = ValidPref.Raw;
      RegToSSA[ValidPref.Raw] = BestNode;
      ChainedPreferences |= GetRegBit(ValidPref);
    }
  }
};

// Pinned registers are the last dynamic ones, but their accesses use registers after the static ones, see RegisterAllocationData.h
void ConstrainedRAPass::UsePinnedFPRs(uint32_t Count) {
  LOGMAN_THROW_A_FMT(Count <= MaxPinnedFPRs && Count <= NumDynamicFPRs, "Too many pinned registers");
  NumPinnedFPRs = Count;

  auto& Dynamic = ClassRegisters[FEXCore::ToUnderlying(RegClass::FPR)];
  auto& Fixed = ClassRegisters[FEXCore::ToUnderlying(RegClass::FPRFixed)];
  AllRegisters &= ~(Dynamic | Fixed);
  Dynamic = Fixed = 0;
  for (uint32_t Reg = 0; Reg < NumDynamicFPRs - Count; ++Reg) {
    Dynamic |= GetRegBit(PhysicalRegister(RegClass::FPR, Reg));
  }
  for (uint32_t Reg = 0; Reg < NumStaticFPRs + Count; ++Reg) {
    Fixed |= GetRegBit(PhysicalRegister(RegClass::FPRFixed, Reg));
  }
  LOGMAN_THROW_A_FMT(!(Dynamic & Fixed), "Each register needs its own bit");
  AllRegisters |= Dynamic | Fixed;
}

void ConstrainedRAPass::AddRegisters(IR::RegClass Class, uint32_t RegisterCount) {
  LOGMAN_THROW_A_FMT(RegisterCount <= 31, "Up to 31 regs supported");

  auto& Registers = ClassRegisters[FEXCore::ToUnderlying(Class)];
  Registers = 0;
  for (uint32_t Reg = 0; Reg < RegisterCount; ++Reg) {
    Registers |= GetRegBit(PhysicalRegister(Class, Reg));
  }

  if (Class == RegClass::GPR) {
    NumDynamicGPRs = RegisterCount;
  } else if (Class == RegClass::GPRFixed) {
    FirstFlagReg = RegisterCount - 2;
  } else if (Class == RegClass::FPR) {
    NumDynamicFPRs = RegisterCount;
  } else if (Class == RegClass::FPRFixed) {
    NumStaticFPRs = RegisterCount;
  }

  AllRegisters = 0;
  for (const auto Set : ClassRegisters) {
    LOGMAN_THROW_A_FMT(!(AllRegisters & Set), "Up to 32 registers for both classes of a register file");
    AllRegisters |= Set;
  }
}

static bool IsKillableBfe32Consumer(const IROp_Header* IROp) {
  const auto Op = IROp->Op;
  if (Op == OP_UMULL || Op == OP_SMULL) {
    return true;
  }
  if (Op == OP_BFE) {
    const auto* Bfe = IROp->C<IR::IROp_Bfe>();
    return IROp->Size <= OpSize::i32Bit || (IROp->Size == OpSize::i64Bit && Bfe->lsb + Bfe->Width <= 32);
  }
  if (Op == OP_SBFE) {
    const auto* Sbfe = IROp->C<IR::IROp_Sbfe>();
    return IROp->Size <= OpSize::i32Bit || (IROp->Size == OpSize::i64Bit && Sbfe->lsb + Sbfe->Width <= 32);
  }
  if (Op == OP_CRC32) {
    return IROp->C<IR::IROp_CRC32>()->SrcSize <= OpSize::i32Bit;
  }
  if (Op == OP_SELECT) {
    return IROp->Size == OpSize::i32Bit && IROp->C<IR::IROp_Select>()->CompareSize == OpSize::i32Bit;
  }
  if (IROp->Size == OpSize::i32Bit) {
    return Op == OP_ADD || Op == OP_ADDWITHFLAGS || Op == OP_SUB || Op == OP_SUBWITHFLAGS || Op == OP_OR || Op == OP_XOR || Op == OP_AND ||
           Op == OP_ANDWITHFLAGS || Op == OP_ANDN || Op == OP_ANDNWITHFLAGS || Op == OP_MUL || Op == OP_UMUL || Op == OP_MULADD ||
           Op == OP_MULSUB || Op == OP_MULH || Op == OP_UMULH || Op == OP_NEG || Op == OP_NOT || Op == OP_ADDSHIFT || Op == OP_SUBSHIFT ||
           Op == OP_ANDSHIFT || Op == OP_XORSHIFT || Op == OP_XORNSHIFT || Op == OP_ORLSHL || Op == OP_ORLSHR || Op == OP_ORNROR ||
           Op == OP_LSHL || Op == OP_LSHR || Op == OP_ASHR || Op == OP_ROR || Op == OP_EXTR || Op == OP_REV || Op == OP_RBIT ||
           Op == OP_COUNTLEADINGZEROES || Op == OP_FINDTRAILINGZEROES || Op == OP_FINDLSB || Op == OP_FINDMSB || Op == OP_POPCOUNT ||
           Op == OP_SMIN || Op == OP_SMAX || Op == OP_UMIN || Op == OP_UMAX || Op == OP_ABS || Op == OP_ADC || Op == OP_ADCWITHFLAGS ||
           Op == OP_ADCZERO || Op == OP_ADCZEROWITHFLAGS || Op == OP_SBB || Op == OP_SBBWITHFLAGS || Op == OP_NZCVSELECT ||
           Op == OP_NZCVSELECTINCREMENT;
  }
  return false;
}

static bool CanNarrowAndTo32(const IRListView* IR, const IROp_Header* IROp) {
  if (IROp->Size == OpSize::i32Bit) {
    return true;
  }
  if (IROp->Size != OpSize::i64Bit) {
    return false;
  }
  if (IROp->Args[1].IsImmediate()) {
    return true;
  }
  if (IROp->Args[1].IsInvalid()) {
    return false;
  }
  const auto* RHS = IR->GetOp<IROp_Header>(IROp->Args[1]);
  if (RHS->Op != OP_INLINECONSTANT) {
    return false;
  }
  const uint64_t C = RHS->C<IROp_InlineConstant>()->Constant;
  return ARMEmitter::Emitter::IsImmLogical(C, 32);
}

static bool CanElideKilledBfe32(const IRListView* IR, Ref CodeNode, IROp_Header* IROp, PhysicalRegister DstReg, PhysicalRegister SrcReg) {
  const auto Op = IROp->Op;
  switch (Op) {
  case OP_STOREMEM:
  case OP_STOREMEMTSO: {
    const auto* Store = IROp->C<IROp_StoreMem>();
    return Store->Class == RegClass::GPR && IROp->Size <= OpSize::i32Bit && Store->Value.IsImmediate() &&
           PhysicalRegister(Store->Value) == DstReg && (!Store->Addr.IsImmediate() || PhysicalRegister(Store->Addr) != DstReg) &&
           (!Store->Offset.IsImmediate() || PhysicalRegister(Store->Offset) != DstReg);
  }
  case OP_STOREMEMPAIR: {
    const auto* Store = IROp->C<IROp_StoreMemPair>();
    return Store->Class == RegClass::GPR && IROp->Size == OpSize::i32Bit &&
           (!Store->Addr.IsImmediate() || PhysicalRegister(Store->Addr) != DstReg) &&
           ((Store->Value1.IsImmediate() && PhysicalRegister(Store->Value1) == DstReg) ||
            (Store->Value2.IsImmediate() && PhysicalRegister(Store->Value2) == DstReg));
  }
  case OP_PUSH: {
    const auto* Push = IROp->C<IROp_Push>();
    return Push->ValueSize <= OpSize::i32Bit && Push->Value.IsImmediate() && PhysicalRegister(Push->Value) == DstReg &&
           (!Push->Addr.IsImmediate() || (PhysicalRegister(Push->Addr) != DstReg && PhysicalRegister(Push->Addr) != SrcReg)) &&
           PhysicalRegister(CodeNode) != SrcReg;
  }
  case OP_STORECONTEXT: {
    const auto* Store = IROp->C<IROp_StoreContext>();
    return Store->Class == RegClass::GPR && IROp->Size <= OpSize::i32Bit;
  }
  case OP_STORECONTEXTPAIR: {
    const auto* Store = IROp->C<IROp_StoreContextPair>();
    return Store->Class == RegClass::GPR && IROp->Size == OpSize::i32Bit;
  }
  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_TESTNZ:
  case OP_TESTZ: return IROp->Size <= OpSize::i32Bit;
  case OP_ADCNZCV:
  case OP_SBBNZCV:
  case OP_SUBSHIFTNZCV:
  case OP_SUBEXTNZCV:
  case OP_CONDADDNZCV:
  case OP_CONDSUBNZCV: return IROp->Size == OpSize::i32Bit;
  case OP_VCASTFROMGPR:
  case OP_VDUPFROMGPR: return IROp->ElementSize <= OpSize::i32Bit;
  case OP_VINSGPR: {
    const auto* Ins = IROp->C<IROp_VInsGPR>();
    return IROp->ElementSize <= OpSize::i32Bit && Ins->Src.IsImmediate() && PhysicalRegister(Ins->Src) == DstReg;
  }
  case OP_BFI:
  case OP_BFXIL: {
    if (IROp->Size != OpSize::i32Bit) {
      return false;
    }
    const auto DstArg = IROp->Args[0];
    const auto SrcArg = IROp->Args[1];
    return SrcArg.IsImmediate() && PhysicalRegister(SrcArg) == DstReg && (!DstArg.IsImmediate() || PhysicalRegister(DstArg) != DstReg) &&
           PhysicalRegister(CodeNode) != SrcReg;
  }
  case OP_AND:
    if (CanNarrowAndTo32(IR, IROp)) {
      IROp->Size = OpSize::i32Bit;
      return true;
    }
    return false;
  default: return IsKillableBfe32Consumer(IROp);
  }
}

static bool KillMove(const IRListView* IR, const IROp_Header* LastOp, IROp_Header* IROp, Ref LastNode, Ref CodeNode) {
  // 32-bit moves in x86_64 are represented as a Bfe, detect them.
  if (LastOp->Op == OP_BFE && LastOp->C<IR::IROp_Bfe>()->lsb == 0 && LastOp->C<IR::IROp_Bfe>()->Width == 32) {
    if (IROp->Op == OP_AND) {
      // Rewrite "mov wA, wB; and xA, xA, xC" into "and wA, wB, wC", since
      // ((b & 0xffffffff) & c) == (b & c) & 0xffffffff.
      if (CanNarrowAndTo32(IR, IROp)) {
        IROp->Size = OpSize::i32Bit;
        return true;
      }
      return false;
    }
    return IsKillableBfe32Consumer(IROp);
  }

  if (LastOp->Op != OP_STOREREGISTER) {
    return false;
  }

  // If the op faults, the signal handler sees the register, and the instruction may run again from its start.
  return !IR::CanFault(IROp->Op);
}

static uint32_t ComputePreRAGPRKnownZeroAboveBits(const IRListView& View, Ref Node, unsigned Depth = 0) {
  if (!Node || Depth >= 6) {
    return 64;
  }
  const auto* H = View.GetOp<IROp_Header>(Node);
  switch (H->Op) {
  case OP_CONSTANT: {
    const uint64_t C = H->C<IROp_Constant>()->Constant;
    if (C == 0) {
      return 0;
    }
    if ((C & ~0xFFULL) == 0) {
      return 8;
    }
    if ((C & ~0xFFFFULL) == 0) {
      return 16;
    }
    if ((C & ~0xFFFF'FFFFULL) == 0) {
      return 32;
    }
    return 64;
  }
  case OP_LOADMEM:
  case OP_LOADMEMTSO:
  case OP_LOADCONTEXT:
  case OP_LOADCONTEXTINDEXED:
  case OP_VEXTRACTTOGPR: return IR::OpSizeAsBits(H->Size);
  case OP_BFE: {
    const auto* Op = H->C<IROp_Bfe>();
    return std::min<uint32_t>(Op->Width, IR::OpSizeAsBits(H->Size));
  }
  case OP_COPY: return ComputePreRAGPRKnownZeroAboveBits(View, View.GetNode(H->Args[0]), Depth + 1);
  case OP_AND: {
    uint32_t Bits = H->Size <= OpSize::i32Bit ? 32U : 64U;
    if (!H->Args[1].IsInvalid()) {
      const auto* RHS = View.GetOp<IROp_Header>(H->Args[1]);
      if (RHS->Op == OP_INLINECONSTANT) {
        const uint64_t Mask = RHS->C<IROp_InlineConstant>()->Constant;
        if (Mask == 0) {
          return 0;
        }
        if ((Mask & ~0xFFULL) == 0) {
          return 8;
        }
        if ((Mask & ~0xFFFFULL) == 0) {
          return 16;
        }
        if ((Mask & ~0xFFFF'FFFFULL) == 0) {
          return 32;
        }
      } else {
        Bits = std::min(Bits, ComputePreRAGPRKnownZeroAboveBits(View, View.GetNode(H->Args[1]), Depth + 1));
      }
    }
    if (!H->Args[0].IsInvalid()) {
      Bits = std::min(Bits, ComputePreRAGPRKnownZeroAboveBits(View, View.GetNode(H->Args[0]), Depth + 1));
    }
    return Bits;
  }
  case OP_LSHR: {
    const uint32_t Width = H->Size <= OpSize::i32Bit ? 32U : 64U;
    if (!H->Args[1].IsInvalid()) {
      const auto* ShiftH = View.GetOp<IROp_Header>(H->Args[1]);
      if (ShiftH->Op == OP_INLINECONSTANT) {
        const uint32_t Shift = static_cast<uint32_t>(ShiftH->C<IROp_InlineConstant>()->Constant) & (Width - 1U);
        const uint32_t SrcBits =
          std::min(Width, H->Args[0].IsInvalid() ? Width : ComputePreRAGPRKnownZeroAboveBits(View, View.GetNode(H->Args[0]), Depth + 1));
        return SrcBits > Shift ? SrcBits - Shift : 0U;
      }
    }
    return Width;
  }
  case OP_OR:
  case OP_XOR: {
    const uint32_t Width = H->Size <= OpSize::i32Bit ? 32U : 64U;
    const uint32_t A = H->Args[0].IsInvalid() ? Width : ComputePreRAGPRKnownZeroAboveBits(View, View.GetNode(H->Args[0]), Depth + 1);
    const uint32_t B = H->Args[1].IsInvalid() ? Width : ComputePreRAGPRKnownZeroAboveBits(View, View.GetNode(H->Args[1]), Depth + 1);
    return std::min(Width, std::max(A, B));
  }
  case OP_SELECT:
  case OP_NZCVSELECT: {
    const uint32_t Width = H->Size <= OpSize::i32Bit ? 32U : 64U;
    const uint8_t TrueIdx = H->Op == OP_SELECT ? IROp_Select::TrueVal_Index : IROp_NZCVSelect::TrueVal_Index;
    const uint8_t FalseIdx = H->Op == OP_SELECT ? IROp_Select::FalseVal_Index : IROp_NZCVSelect::FalseVal_Index;
    const auto EvalArm = [&](OrderedNodeWrapper Arm) -> uint32_t {
      if (Arm.IsInvalid()) {
        return Width;
      }
      const auto* ArmH = View.GetOp<IROp_Header>(Arm);
      if (ArmH->Op == OP_INLINECONSTANT) {
        const uint64_t C = ArmH->C<IROp_InlineConstant>()->Constant;
        if (C == 0) {
          return 0;
        }
        if ((C & ~0xFFULL) == 0) {
          return 8;
        }
        if ((C & ~0xFFFFULL) == 0) {
          return 16;
        }
        if ((C & ~0xFFFF'FFFFULL) == 0) {
          return 32;
        }
        return 64;
      }
      return ComputePreRAGPRKnownZeroAboveBits(View, View.GetNode(Arm), Depth + 1);
    };
    return std::min(Width, std::max(EvalArm(H->Args[TrueIdx]), EvalArm(H->Args[FalseIdx])));
  }
  case OP_ADD:
  case OP_SUB:
  case OP_ADDWITHFLAGS:
  case OP_SUBWITHFLAGS:
  case OP_MUL:
  case OP_UMUL:
  case OP_NEG:
  case OP_NOT:
  case OP_LSHL:
  case OP_ASHR:
  case OP_ROR:
  case OP_REV:
  case OP_RBIT:
  case OP_COUNTLEADINGZEROES:
  case OP_FINDTRAILINGZEROES:
  case OP_POPCOUNT:
  case OP_ABS:
  case OP_SMIN:
  case OP_SMAX:
  case OP_UMIN:
  case OP_UMAX:
  case OP_SBFE: return H->Size == OpSize::i32Bit ? 32U : 64U;
  default: return 64U;
  }
}

static uint32_t ComputePreRAFPRKnownZeroAboveBits(const IRListView& View, Ref Node, bool SupportsSVE256, unsigned Depth = 0) {
  const uint32_t RegBits = SupportsSVE256 ? 256U : 128U;
  if (!Node || Depth >= 6) {
    return RegBits;
  }
  const auto* H = View.GetOp<IROp_Header>(Node);
  switch (H->Op) {
  case OP_LOADCONTEXT:
  case OP_LOADCONTEXTINDEXED:
  case OP_LOADMEM:
  case OP_LOADMEMTSO: return IR::OpSizeAsBits(H->Size);
  case OP_LOADNAMEDVECTORCONSTANT:
    if (H->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
      return 0U;
    }
    return IR::OpSizeAsBits(H->Size);
  case OP_VECTORIMM: return IR::OpSizeAsBits(H->Size);
  case OP_VCASTFROMGPR: return IR::OpSizeAsBits(H->ElementSize);
  case OP_VDUPFROMGPR: return IR::OpSizeAsBits(H->Size);
  case OP_COPY: return ComputePreRAFPRKnownZeroAboveBits(View, View.GetNode(H->Args[0]), SupportsSVE256, Depth + 1);
  default: return RegBits;
  }
}

bool ConstrainedRAPass::OptimizeBlockContextAccesses(IROp_CodeBlock* BlockIROp, const IRListView& View) {
  const uintptr_t ListBase = View.GetListData();
  const uintptr_t DataBase = View.GetData();
  const Ref BeginNode = BlockIROp->Begin.GetNode(ListBase);
  const Ref LastNode = BlockIROp->Last.GetNode(ListBase);

  constexpr size_t MaxCtxSlots = 16;
  constexpr uint32_t MaxCtxForwardDistance = 24;
  constexpr uint32_t FlagsOffset = offsetof(Core::CPUState, flags);
  constexpr uint32_t DFOffset = FlagsOffset + X86State::RFLAG_DF_RAW_LOC;

  struct CtxSlot {
    uint32_t Offset {};
    uint32_t Size {};
    RegClass Class {};
    Ref ValueNode {};
    Ref PendingStoreNode {};
    uint32_t LastPos {};
    bool ValueZeroExtAbove {};
    bool ValueIsSRALoad {};
    PhysicalRegister SRAReg {PhysicalRegister::Invalid()};
  };

  std::array<CtxSlot, MaxCtxSlots> Slots {};
  uint32_t NumSlots = 0;
  bool Modified = false;
  uint32_t OpIdx = 0;

  const auto Overlaps = [](uint32_t AOff, uint32_t ASize, uint32_t BOff, uint32_t BSize) {
    return AOff < static_cast<uint64_t>(BOff) + BSize && BOff < static_cast<uint64_t>(AOff) + ASize;
  };
  const auto Covers = [](uint32_t OuterOff, uint32_t OuterSize, uint32_t InnerOff, uint32_t InnerSize) {
    return OuterOff <= InnerOff && static_cast<uint64_t>(OuterOff) + OuterSize >= static_cast<uint64_t>(InnerOff) + InnerSize;
  };

  const auto ClearPendingStores = [&]() {
    for (uint32_t i = 0; i < NumSlots; ++i) {
      Slots[i].PendingStoreNode = nullptr;
    }
  };

  const auto InvalidateSRALoadValues = [&](PhysicalRegister WrittenReg, bool AllSRA) {
    for (uint32_t i = 0; i < NumSlots; ++i) {
      if (Slots[i].ValueIsSRALoad && (AllSRA || Slots[i].SRAReg == WrittenReg)) {
        Slots[i].ValueNode = nullptr;
        Slots[i].ValueZeroExtAbove = false;
        Slots[i].ValueIsSRALoad = false;
      }
    }
  };

  const auto HandleContextWriteRange = [&](uint32_t Offset, uint32_t Size) {
    uint32_t WriteIdx = 0;
    for (uint32_t i = 0; i < NumSlots; ++i) {
      const auto& S = Slots[i];
      if (!Overlaps(Offset, Size, S.Offset, S.Size)) {
        if (WriteIdx != i) {
          Slots[WriteIdx] = S;
        }
        ++WriteIdx;
        continue;
      }
      if (Covers(Offset, Size, S.Offset, S.Size) && S.PendingStoreNode != nullptr && S.PendingStoreNode != BeginNode &&
          S.PendingStoreNode != LastNode && IsForwardableContextRange(S.Offset, S.Size)) {
        IREmit->Remove(S.PendingStoreNode);
        Modified = true;
      }
    }
    NumSlots = WriteIdx;
  };

  const auto MakeSlotFromValue = [&](uint32_t Offset, uint32_t Size, RegClass Class, OrderedNodeWrapper ValWrap, Ref PendingStore,
                                     uint32_t Pos) -> CtxSlot {
    CtxSlot S {};
    S.Offset = Offset;
    S.Size = Size;
    S.Class = Class;
    S.PendingStoreNode = PendingStore;
    S.LastPos = Pos;

    if (!ValWrap.IsInvalid() && !ValWrap.IsImmediate()) {
      Ref ValNode = ValWrap.GetNode(ListBase);
      const IROp_Header* ValH = ValNode->Op(DataBase);
      if (ValH->Op != OP_INLINECONSTANT && ValH->Op != OP_INLINEENTRYPOINTOFFSET) {
        S.ValueNode = ValNode;
        const uint32_t NeedBits = Size * 8U;
        if (Class == RegClass::GPR) {
          S.ValueZeroExtAbove = (Size == 8U) || (ComputePreRAGPRKnownZeroAboveBits(View, ValNode) <= NeedBits);
        } else if (Class == RegClass::FPR) {
          if (Size == 32U) {
            S.ValueZeroExtAbove = (ValH->Size == OpSize::i256Bit);
          } else if (Size == 16U && !SupportsSVE256) {
            S.ValueZeroExtAbove = true;
          } else {
            S.ValueZeroExtAbove = (ComputePreRAFPRKnownZeroAboveBits(View, ValNode, SupportsSVE256) <= NeedBits);
          }
        }
        if (ValH->Op == OP_LOADREGISTER || ValH->Op == OP_LOADPF || ValH->Op == OP_LOADAF) {
          S.ValueIsSRALoad = true;
          S.SRAReg = DecodeSRAReg(ValH, ValNode);
        }
      }
    }
    return S;
  };

  const auto InsertSlot = [&](const CtxSlot& NewSlot) {
    if (NumSlots == MaxCtxSlots) {
      uint32_t EvictIdx = 0;
      for (uint32_t i = 0; i < NumSlots; ++i) {
        if (Slots[i].PendingStoreNode == nullptr) {
          EvictIdx = i;
          break;
        }
      }
      for (uint32_t i = EvictIdx + 1; i < NumSlots; ++i) {
        Slots[i - 1] = Slots[i];
      }
      --NumSlots;
    }
    Slots[NumSlots++] = NewSlot;
  };

  for (OrderedNodeWrapper CurWrap = BlockIROp->Begin; !CurWrap.IsInvalid();) {
    Ref CodeNode = CurWrap.GetNode(ListBase);
    const OrderedNodeWrapper NextWrap = CodeNode->Header.Next;
    const IROp_Header* IROp = CodeNode->Op(DataBase);
    const IROps OpCode = IROp->Op;
    const uint32_t Traits = OpTraits[OpCode];
    ++OpIdx;

    if (OpCode == OP_LOADCONTEXT) {
      const auto* Load = IROp->C<IROp_LoadContext>();
      const uint32_t Offset = Load->Offset;
      const uint32_t Size = IR::OpSizeToSize(IROp->Size);
      const RegClass Class = Load->Class;

      bool Forwarded = false;
      if (IsForwardableContextRange(Offset, Size) && CodeNode != BeginNode && CodeNode != LastNode) {
        for (uint32_t i = 0; i < NumSlots; ++i) {
          const auto& S = Slots[i];
          if (S.Offset != Offset || S.Size != Size || S.Class != Class) {
            continue;
          }
          if (S.ValueNode == nullptr || !S.ValueZeroExtAbove || (OpIdx - S.LastPos) > MaxCtxForwardDistance) {
            break;
          }
          const uint32_t TotalUses = CodeNode->GetUses();
          if (TotalUses == 0) {
            IREmit->Remove(CodeNode);
            Modified = true;
            Forwarded = true;
            break;
          }

          // Verify all uses of this LoadContext are inside this block, and if forwarding an
          // SRA LoadRegister value, ensure its fixed register is not overwritten before any use.
          const NodeID LoadID = View.GetID(CodeNode);
          uint32_t FoundUses = 0;
          bool SRASafe = true;
          bool SRAClobberedSoFar = false;
          for (OrderedNodeWrapper ScanWrap = NextWrap; !ScanWrap.IsInvalid();) {
            Ref ScanNode = ScanWrap.GetNode(ListBase);
            const IROp_Header* ScanOp = ScanNode->Op(DataBase);
            const uint8_t ScanArgs = IR::GetArgs(ScanOp->Op);
            for (uint8_t a = 0; a < ScanArgs; ++a) {
              if (!ScanOp->Args[a].IsInvalid() && !ScanOp->Args[a].IsImmediate() && ScanOp->Args[a].ID() == LoadID) {
                if (SRAClobberedSoFar) {
                  SRASafe = false;
                }
                ++FoundUses;
              }
            }
            if (FoundUses == TotalUses || !SRASafe) {
              break;
            }
            if (S.ValueIsSRALoad) {
              const uint32_t ScanTraits = OpTraits[ScanOp->Op];
              if (ScanTraits & TRAIT_SRA_STORE) {
                if (DecodeSRAReg(ScanOp, ScanNode) == S.SRAReg) {
                  SRAClobberedSoFar = true;
                }
              } else if (ScanTraits & TRAIT_WRITES_ARGUMENTS) {
                SRAClobberedSoFar = true;
              } else if (ScanOp->Op == OP_CASPAIR && (S.SRAReg == PhysicalRegister(RegClass::GPRFixed, X86State::REG_RAX) ||
                                                      S.SRAReg == PhysicalRegister(RegClass::GPRFixed, X86State::REG_RDX))) {
                SRAClobberedSoFar = true;
              } else if ((ScanOp->Op == OP_PUSH || ScanOp->Op == OP_POP || ScanOp->Op == OP_PUSHTWO || ScanOp->Op == OP_POPTWO) &&
                         S.SRAReg == PhysicalRegister(RegClass::GPRFixed, X86State::REG_RSP)) {
                SRAClobberedSoFar = true;
              }
            }
            if (ScanWrap == BlockIROp->Last) {
              break;
            }
            ScanWrap = ScanNode->Header.Next;
          }

          if (FoundUses == TotalUses && SRASafe) {
            for (OrderedNodeWrapper RepWrap = NextWrap; !RepWrap.IsInvalid();) {
              Ref RepNode = RepWrap.GetNode(ListBase);
              const IROp_Header* RepOp = RepNode->Op(DataBase);
              const uint8_t RepArgs = IR::GetArgs(RepOp->Op);
              for (uint8_t a = 0; a < RepArgs; ++a) {
                if (!RepOp->Args[a].IsInvalid() && !RepOp->Args[a].IsImmediate() && RepOp->Args[a].ID() == LoadID) {
                  IREmit->ReplaceNodeArgument(RepNode, a, S.ValueNode);
                  if (CodeNode->GetUses() == 0) {
                    break;
                  }
                }
              }
              if (CodeNode->GetUses() == 0 || RepWrap == BlockIROp->Last) {
                break;
              }
              RepWrap = RepNode->Header.Next;
            }
            IREmit->Remove(CodeNode);
            Modified = true;
            Forwarded = true;
          }
          break;
        }
      }

      if (!Forwarded) {
        for (uint32_t i = 0; i < NumSlots; ++i) {
          if (Overlaps(Offset, Size, Slots[i].Offset, Slots[i].Size)) {
            Slots[i].PendingStoreNode = nullptr;
          }
        }
        if (IsForwardableContextRange(Offset, Size)) {
          bool UpdatedExisting = false;
          for (uint32_t i = 0; i < NumSlots; ++i) {
            if (Slots[i].Offset == Offset && Slots[i].Size == Size && Slots[i].Class == Class) {
              Slots[i].ValueNode = CodeNode;
              Slots[i].PendingStoreNode = nullptr;
              Slots[i].LastPos = OpIdx;
              Slots[i].ValueZeroExtAbove = true;
              Slots[i].ValueIsSRALoad = false;
              Slots[i].SRAReg = PhysicalRegister::Invalid();
              UpdatedExisting = true;
              break;
            }
          }
          if (!UpdatedExisting) {
            InsertSlot(CtxSlot {
              .Offset = Offset,
              .Size = Size,
              .Class = Class,
              .ValueNode = CodeNode,
              .PendingStoreNode = nullptr,
              .LastPos = OpIdx,
              .ValueZeroExtAbove = true,
              .ValueIsSRALoad = false,
              .SRAReg = PhysicalRegister::Invalid(),
            });
          }
        }
      }
    } else if (OpCode == OP_STORECONTEXT) {
      const auto* Store = IROp->C<IROp_StoreContext>();
      const uint32_t Offset = Store->Offset;
      const uint32_t Size = IR::OpSizeToSize(IROp->Size);
      const RegClass Class = Store->Class;

      // Eliminate an identical store of the exact same SSA value already present in the slot.
      bool RedundantSameValue = false;
      if (IsForwardableContextRange(Offset, Size) && CodeNode != BeginNode && CodeNode != LastNode && !Store->Value.IsInvalid() &&
          !Store->Value.IsImmediate()) {
        Ref ValNode = View.GetNode(Store->Value);
        const IROp_Header* ValH = ValNode->Op(DataBase);
        if (ValH->Op != OP_INLINECONSTANT && ValH->Op != OP_INLINEENTRYPOINTOFFSET) {
          for (uint32_t i = 0; i < NumSlots; ++i) {
            if (Slots[i].Offset == Offset && Slots[i].Size == Size && Slots[i].Class == Class && Slots[i].ValueNode == ValNode) {
              IREmit->Remove(CodeNode);
              Modified = true;
              RedundantSameValue = true;
              break;
            }
          }
        }
      }

      if (!RedundantSameValue) {
        HandleContextWriteRange(Offset, Size);
        if (IsForwardableContextRange(Offset, Size)) {
          InsertSlot(MakeSlotFromValue(Offset, Size, Class, Store->Value, CodeNode, OpIdx));
        }
      }
    } else if (OpCode == OP_STORECONTEXTPAIR) {
      const auto* Store = IROp->C<IROp_StoreContextPair>();
      const uint32_t Offset = Store->Offset;
      const uint32_t ElemSize = IR::OpSizeToSize(IROp->Size);
      HandleContextWriteRange(Offset, ElemSize * 2U);
      if (IsForwardableContextRange(Offset, ElemSize)) {
        InsertSlot(MakeSlotFromValue(Offset, ElemSize, Store->Class, Store->Value1, nullptr, OpIdx));
      }
      if (IsForwardableContextRange(Offset + ElemSize, ElemSize)) {
        InsertSlot(MakeSlotFromValue(Offset + ElemSize, ElemSize, Store->Class, Store->Value2, nullptr, OpIdx));
      }
    } else if (OpCode == OP_CONTEXTCLEAR) {
      const auto* Clear = IROp->C<IROp_ContextClear>();
      HandleContextWriteRange(Clear->Offset, Clear->Size);
    } else if (OpCode == OP_LOADCONTEXTPAIR) {
      const auto* Load = IROp->C<IROp_LoadContextPair>();
      const uint32_t Offset = Load->Offset;
      const uint32_t TotalSize = IR::OpSizeToSize(IROp->Size) * 2U;
      for (uint32_t i = 0; i < NumSlots; ++i) {
        if (Overlaps(Offset, TotalSize, Slots[i].Offset, Slots[i].Size)) {
          Slots[i].PendingStoreNode = nullptr;
        }
      }
    } else if (OpCode == OP_LOADDF) {
      for (uint32_t i = 0; i < NumSlots; ++i) {
        if (Overlaps(DFOffset, 1U, Slots[i].Offset, Slots[i].Size)) {
          Slots[i].PendingStoreNode = nullptr;
        }
      }
    } else if (OpCode == OP_STOREMEM && IROp->C<IROp_StoreMem>()->ToContext) {
      NumSlots = 0;
    } else if (OpClearsCtxPairWindow[OpCode]) {
      NumSlots = 0;
    } else {
      if (Traits & TRAIT_CAN_FAULT) {
        ClearPendingStores();
      }
      if (NumSlots != 0) {
        if (Traits & TRAIT_SRA_STORE) {
          InvalidateSRALoadValues(DecodeSRAReg(IROp, CodeNode), /*AllSRA=*/false);
        } else if (Traits & TRAIT_WRITES_ARGUMENTS) {
          InvalidateSRALoadValues(PhysicalRegister::Invalid(), /*AllSRA=*/true);
        } else if (OpCode == OP_CASPAIR) {
          InvalidateSRALoadValues(PhysicalRegister(RegClass::GPRFixed, X86State::REG_RAX), /*AllSRA=*/false);
          InvalidateSRALoadValues(PhysicalRegister(RegClass::GPRFixed, X86State::REG_RDX), /*AllSRA=*/false);
        } else if (OpCode == OP_PUSH || OpCode == OP_POP || OpCode == OP_PUSHTWO || OpCode == OP_POPTWO) {
          InvalidateSRALoadValues(PhysicalRegister(RegClass::GPRFixed, X86State::REG_RSP), /*AllSRA=*/false);
        }
      }
    }

    if (CurWrap == BlockIROp->Last) {
      break;
    }
    CurWrap = NextWrap;
  }

  // Clean up any pure dead producers freed by context forwarding or DSE so RA never
  // allocates/pins a register for a 0-use value.
  if (Modified) {
    for (OrderedNodeWrapper CurWrap = BlockIROp->Last; !CurWrap.IsInvalid();) {
      Ref CodeNode = CurWrap.GetNode(ListBase);
      const OrderedNodeWrapper PrevWrap = CodeNode->Header.Previous;
      if (CodeNode != BeginNode && CodeNode != LastNode && CodeNode->GetUses() == 0) {
        const IROp_Header* IROp = CodeNode->Op(DataBase);
        const IROps OpCode = IROp->Op;
        const uint32_t Traits = OpTraits[OpCode];
        if ((Traits & TRAIT_HAS_DEST) && !IR::HasSideEffects_[OpCode] && !IR::CanFault_[OpCode] && OpCode != OP_DUMMY &&
            !(Traits & TRAIT_IS_ALLOCATE) && OpCode != OP_RMWHANDLE) {
          IREmit->Remove(CodeNode);
        }
      }
      if (CurWrap == BlockIROp->Begin) {
        break;
      }
      CurWrap = PrevWrap;
    }
  }

  return Modified;
}

static bool IsSignext(const IROp_Header* IROp, OrderedNodeWrapper Src, OpSize Size) {
  if (IROp->Op == OP_SBFE) {
    auto Sbfe = IROp->C<IR::IROp_Sbfe>();
    return Sbfe->Width == 1 && Sbfe->lsb == (IR::OpSizeAsBits(Size) - 1) && Sbfe->Src == Src;
  } else {
    return false;
  }
}

static bool IsZero(const IROp_Header* IROp) {
  return IROp->Op == OP_CONSTANT && IROp->C<IROp_Constant>()->Constant == 0;
}

static bool IsRegInClass(PhysicalRegister Reg, RegClass Class) {
  if (Reg.IsInvalid()) {
    return false;
  }

  const auto Assigned = Reg.AsRegClass();
  if (Class == RegClass::GPR) {
    return Assigned == RegClass::GPR || Assigned == RegClass::GPRFixed;
  }
  if (Class == RegClass::FPR) {
    return Assigned == RegClass::FPR || Assigned == RegClass::FPRFixed;
  }
  return false;
}

static bool IsSupportedMemPairOp(RegClass Class, OpSize Size) {
  if (Class == RegClass::GPR) {
    return Size == OpSize::i32Bit || Size == OpSize::i64Bit;
  }
  if (Class == RegClass::FPR) {
    return Size == OpSize::i32Bit || Size == OpSize::i64Bit || Size == OpSize::i128Bit;
  }
  return false;
}

static bool ExtractMemConstOffset(const IRListView* IR, OrderedNodeWrapper Offset, MemOffsetType OffsetType, uint8_t OffsetScale,
                                  int64_t& OutOffset) {
  if (Offset.IsInvalid()) {
    OutOffset = 0;
    return true;
  }

  if (Offset.IsImmediate() || OffsetType != MemOffsetType::SXTX || OffsetScale != 1) {
    return false;
  }

  const auto* OffsetOp = IR->GetOp<IROp_Header>(Offset);
  if (OffsetOp->Op != OP_INLINECONSTANT) {
    return false;
  }

  OutOffset = static_cast<int64_t>(OffsetOp->C<IROp_InlineConstant>()->Constant);
  return true;
}

static bool IsAdjacentMemPairOffset(OpSize Size, int64_t Offset1, int64_t Offset2) {
  const int64_t SizeBytes = static_cast<int64_t>(IR::OpSizeToSize(Size));
  const int64_t MinOffset = -64 * SizeBytes;
  const int64_t MaxOffset = 63 * SizeBytes;
  return Offset1 >= MinOffset && Offset1 <= MaxOffset && (Offset1 & (SizeBytes - 1)) == 0 && Offset2 == Offset1 + SizeBytes;
}

static bool IsValidStoreMemPairValue(const IRListView* IR, RegClass Class, OrderedNodeWrapper Value) {
  if (Value.IsImmediate()) {
    return IsRegInClass(PhysicalRegister(Value), Class);
  }

  if (Class != RegClass::GPR || Value.IsInvalid()) {
    return false;
  }

  const auto* ValueOp = IR->GetOp<IROp_Header>(Value);
  return ValueOp->Op == OP_INLINECONSTANT && ValueOp->C<IROp_InlineConstant>()->Constant == 0;
}

namespace {
  struct SpillWindowEffects {
    uint64_t Reads {};
    uint64_t Writes {};
    bool CanFault {};
    bool HasSpillAccess {};
    bool SpillIsRead {};
    bool SpillIsWrite {};
    uint32_t SpillSlot {};
    uint32_t SpillCount {};
  };

  static bool SpillRangesOverlap(int64_t AStart, int64_t AEnd, int64_t BStart, int64_t BEnd) {
    return AStart < BEnd && BStart < AEnd;
  }

  static SpillWindowEffects EffectsFromPendingSpillPair(const PendingSpillPair& P) {
    SpillWindowEffects E {};
    const uint64_t DataBit = RegisterBits[P.DataReg.Raw];
    E.HasSpillAccess = true;
    E.SpillSlot = P.Slot;
    E.SpillCount = 1;
    if (P.Kind == SpillPairKind::FillRegister) {
      E.Writes = DataBit;
      E.SpillIsRead = true;
    } else {
      E.Reads = DataBit;
      E.SpillIsWrite = true;
    }
    return E;
  }

  static bool ApplySpillEffectsToCandidate(PendingSpillPair& Cand, const SpillWindowEffects& E, size_t MaxWindow) {
    ++Cand.Distance;
    if (Cand.Distance > MaxWindow) {
      return false;
    }

    if (E.CanFault) {
      Cand.Hazards |= SpillHazardCanFault;
    }
    if (E.HasSpillAccess && E.SpillCount > 0) {
      const int64_t SBegin = static_cast<int64_t>(E.SpillSlot);
      const int64_t SEnd = SBegin + static_cast<int64_t>(E.SpillCount);
      const int64_t CandSlot = static_cast<int64_t>(Cand.Slot);
      if (SpillRangesOverlap(SBegin, SEnd, CandSlot, CandSlot + 1)) {
        if (E.SpillIsRead) {
          Cand.Hazards |= SpillHazardReadSelf;
        }
        if (E.SpillIsWrite) {
          Cand.Hazards |= SpillHazardWriteSelf;
        }
      }
      if (SpillRangesOverlap(SBegin, SEnd, CandSlot - 1, CandSlot)) {
        if (E.SpillIsRead) {
          Cand.Hazards |= SpillHazardReadLowNeigh;
        }
        if (E.SpillIsWrite) {
          Cand.Hazards |= SpillHazardWriteLowNeigh;
        }
      }
      if (SpillRangesOverlap(SBegin, SEnd, CandSlot + 1, CandSlot + 2)) {
        if (E.SpillIsRead) {
          Cand.Hazards |= SpillHazardReadHighNeigh;
        }
        if (E.SpillIsWrite) {
          Cand.Hazards |= SpillHazardWriteHighNeigh;
        }
      }
    }
    Cand.InterveningReads |= E.Reads;
    Cand.InterveningWrites |= E.Writes;
    return true;
  }

  struct CtxWindowEffects {
    uint64_t Reads {};
    uint64_t Writes {};
    bool CanFault {};
    bool HasCtxAccess {};
    bool CtxIsRead {};
    bool CtxIsWrite {};
    uint32_t CtxOffset {};
    uint32_t CtxSize {};
  };

  static CtxWindowEffects EffectsFromPendingCtxPair(const PendingCtxPair& P) {
    CtxWindowEffects E {};
    const uint64_t DataBit = RegisterBits[P.DataReg.Raw];
    E.HasCtxAccess = true;
    E.CtxOffset = P.Offset;
    E.CtxSize = IR::OpSizeToSize(P.Size);
    if (P.Kind == CtxPairKind::LoadContext) {
      E.Writes = DataBit;
      E.CtxIsRead = true;
    } else {
      E.Reads = DataBit;
      E.CtxIsWrite = true;
    }
    return E;
  }

  static bool ApplyCtxEffectsToCandidate(PendingCtxPair& Cand, const CtxWindowEffects& E, size_t MaxWindow) {
    ++Cand.Distance;
    if (Cand.Distance > MaxWindow) {
      return false;
    }

    if (E.CanFault) {
      Cand.Hazards |= CtxHazardCanFault;
    }
    if (E.HasCtxAccess && E.CtxSize > 0) {
      const int64_t EBegin = static_cast<int64_t>(E.CtxOffset);
      const int64_t EEnd = EBegin + static_cast<int64_t>(E.CtxSize);
      const int64_t CandBegin = static_cast<int64_t>(Cand.Offset);
      const int64_t CandSize = static_cast<int64_t>(IR::OpSizeToSize(Cand.Size));
      if (SpillRangesOverlap(EBegin, EEnd, CandBegin, CandBegin + CandSize)) {
        if (E.CtxIsRead) {
          Cand.Hazards |= CtxHazardReadSelf;
        }
        if (E.CtxIsWrite) {
          Cand.Hazards |= CtxHazardWriteSelf;
        }
      }
      if (SpillRangesOverlap(EBegin, EEnd, CandBegin - CandSize, CandBegin)) {
        if (E.CtxIsRead) {
          Cand.Hazards |= CtxHazardReadLowNeigh;
        }
        if (E.CtxIsWrite) {
          Cand.Hazards |= CtxHazardWriteLowNeigh;
        }
      }
      if (SpillRangesOverlap(EBegin, EEnd, CandBegin + CandSize, CandBegin + 2 * CandSize)) {
        if (E.CtxIsRead) {
          Cand.Hazards |= CtxHazardReadHighNeigh;
        }
        if (E.CtxIsWrite) {
          Cand.Hazards |= CtxHazardWriteHighNeigh;
        }
      }
    }
    Cand.InterveningReads |= E.Reads;
    Cand.InterveningWrites |= E.Writes;
    return true;
  }
} // Anonymous namespace

void ConstrainedRAPass::FinishReplaceMatchedPair(Ref FirstNode, Ref CodeNode, Ref PairNode, bool PlaceAtFirst, IROp_CodeBlock* BlockIROp,
                                                 uintptr_t ListBase, Ref& LastNode, uint32_t& LastTraits) {
  if (PlaceAtFirst) {
    if (FirstNode == BlockIROp->Begin.GetNode(ListBase)) {
      BlockIROp->Begin = PairNode->Wrapped(ListBase);
    }
    FirstNode->Unlink(ListBase);
    if (CodeNode == BlockIROp->Last.GetNode(ListBase)) {
      BlockIROp->Last = CodeNode->Header.Previous;
    }
    CodeNode->Unlink(ListBase);
  } else {
    if (FirstNode == BlockIROp->Begin.GetNode(ListBase)) {
      BlockIROp->Begin = FirstNode->Header.Next;
    }
    FirstNode->Unlink(ListBase);
    if (CodeNode == BlockIROp->Last.GetNode(ListBase)) {
      BlockIROp->Last = PairNode->Wrapped(ListBase);
    }
    CodeNode->Unlink(ListBase);
  }

  if (LastNode == FirstNode || LastNode == CodeNode || !PlaceAtFirst) {
    LastNode = nullptr;
    LastTraits = 0;
  }
}

void ConstrainedRAPass::GetPostRAOpRegEffects(Ref Node, const IROp_Header* IROp, uint64_t& Reads, uint64_t& Writes) const {
  Reads = 0;
  Writes = 0;
  switch (IROp->Op) {
  case OP_LOADCONTEXTPAIR: {
    const auto* Op = IROp->C<IROp_LoadContextPair>();
    if (Op->OutValue1.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutValue1));
    }
    if (Op->OutValue2.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutValue2));
    }
    return;
  }
  case OP_FILLREGISTERPAIR: {
    const auto* Op = IROp->C<IROp_FillRegisterPair>();
    if (Op->OutValue1.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutValue1));
    }
    if (Op->OutValue2.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutValue2));
    }
    return;
  }
  case OP_LOADMEMPAIR: {
    const auto* Op = IROp->C<IROp_LoadMemPair>();
    if (Op->Addr.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Addr));
    }
    if (Op->OutValue1.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutValue1));
    }
    if (Op->OutValue2.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutValue2));
    }
    return;
  }
  case OP_PUSHTWO: {
    const auto* Op = IROp->C<IROp_PushTwo>();
    if (Op->Value1.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Value1));
    }
    if (Op->Value2.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Value2));
    }
    if (Op->Addr.IsImmediate()) {
      const uint64_t AddrBit = GetRegBit(PhysicalRegister(Op->Addr));
      Reads |= AddrBit;
      Writes |= AddrBit;
    }
    return;
  }
  case OP_XGETBV: {
    const auto* Op = IROp->C<IROp_XGetBV>();
    if (Op->Function.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Function));
    }
    if (Op->OutEAX.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutEAX));
    }
    if (Op->OutEDX.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutEDX));
    }
    return;
  }
  case OP_VSTRINGEQUALANY: {
    const auto* Op = IROp->C<IROp_VStringEqualAny>();
    if (Op->Src1.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Src1));
    }
    if (Op->Src2.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Src2));
    }
    if (Op->Inv1.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Inv1));
    }
    if (Op->OutMatches.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutMatches));
    }
    if (Op->OutTemp.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutTemp));
    }
    return;
  }
  case OP_VSTRINGRANGES: {
    const auto* Op = IROp->C<IROp_VStringRanges>();
    if (Op->Src1.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Src1));
    }
    if (Op->Src2.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Src2));
    }
    if (Op->Inv1.IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(Op->Inv1));
    }
    if (Op->OutMatches.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutMatches));
    }
    if (Op->OutTemp.IsImmediate()) {
      Writes |= GetRegBit(PhysicalRegister(Op->OutTemp));
    }
    return;
  }
  case OP_STOREPF: {
    if (IROp->Args[0].IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(IROp->Args[0]));
    }
    Writes |= GetRegBit(PhysicalRegister(RegClass::GPRFixed, FirstFlagReg));
    return;
  }
  case OP_STOREAF: {
    if (IROp->Args[0].IsImmediate()) {
      Reads |= GetRegBit(PhysicalRegister(IROp->Args[0]));
    }
    Writes |= GetRegBit(PhysicalRegister(RegClass::GPRFixed, FirstFlagReg + 1));
    return;
  }
  default: break;
  }

  const uint32_t Traits = OpTraits[IROp->Op];
  const int NumArgs = Traits >> TRAIT_ARGS_SHIFT;
  const bool WritesArgs = (Traits & TRAIT_WRITES_ARGUMENTS) != 0;
  for (int s = 0; s < NumArgs; ++s) {
    if (IROp->Args[s].IsImmediate()) {
      const uint64_t Bit = GetRegBit(PhysicalRegister(IROp->Args[s]));
      Reads |= Bit;
      if (WritesArgs) {
        Writes |= Bit;
      }
    }
  }
  const auto DstReg = PhysicalRegister(Node);
  if (!DstReg.IsInvalid()) {
    Writes |= GetRegBit(DstReg);
  }
}

bool ConstrainedRAPass::TryExtractSpillPairCandidate(Ref Node, const IROp_Header* IROp, PendingSpillPair& Out) const {
  if (SupportsSVE256 || IROp->Size != OpSize::i128Bit) {
    return false;
  }

  Out = PendingSpillPair {};
  Out.Node = Node;

  if (IROp->Op == OP_SPILLREGISTER) {
    const auto* Spill = IROp->C<IROp_SpillRegister>();
    if (Spill->Class != RegClass::FPR || Spill->Slot > 64U || !Spill->Value.IsImmediate()) {
      return false;
    }
    const auto ValReg = PhysicalRegister(Spill->Value);
    if (!IsRegInClass(ValReg, RegClass::FPR)) {
      return false;
    }
    Out.Kind = SpillPairKind::SpillRegister;
    Out.Slot = Spill->Slot;
    Out.DataReg = ValReg;
    Out.ValueArg = Spill->Value;
    return true;
  }

  if (IROp->Op == OP_FILLREGISTER) {
    if (SlowVectorPairLoads) {
      return false;
    }
    const auto* Fill = IROp->C<IROp_FillRegister>();
    if (Fill->Class != RegClass::FPR || Fill->Slot > 64U) {
      return false;
    }
    const auto Dst = PhysicalRegister(Node);
    if (!IsRegInClass(Dst, RegClass::FPR)) {
      return false;
    }
    Out.Kind = SpillPairKind::FillRegister;
    Out.Slot = Fill->Slot;
    Out.DataReg = Dst;
    return true;
  }

  return false;
}

bool ConstrainedRAPass::ObserveSpillPairOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                                           uint32_t& LastTraits, Ref& OutPairNode) {
  OutPairNode = nullptr;
  const IROp_Header* IROp = CodeNode->Op(DataBase);
  const IROps OpCode = IROp->Op;

  const bool IsSpillOrFill = OpCode == OP_SPILLREGISTER || OpCode == OP_FILLREGISTER;
  if (SpillPairWindowCount == 0 && !IsSpillOrFill) [[likely]] {
    return false;
  }

  if (OpClearsSpillPairWindow[OpCode]) {
    ClearSpillPairWindow();
    return false;
  }

  SpillWindowEffects CurEffects {};
  GetPostRAOpRegEffects(CodeNode, IROp, CurEffects.Reads, CurEffects.Writes);
  CurEffects.CanFault = (OpTraits[OpCode] & TRAIT_CAN_FAULT) != 0;

  switch (OpCode) {
  case OP_SPILLREGISTER:
    CurEffects.HasSpillAccess = true;
    CurEffects.SpillIsWrite = true;
    CurEffects.SpillSlot = IROp->C<IROp_SpillRegister>()->Slot;
    CurEffects.SpillCount = 1;
    break;
  case OP_SPILLREGISTERPAIR:
    CurEffects.HasSpillAccess = true;
    CurEffects.SpillIsWrite = true;
    CurEffects.SpillSlot = IROp->C<IROp_SpillRegisterPair>()->Slot;
    CurEffects.SpillCount = 2;
    break;
  case OP_FILLREGISTER:
    CurEffects.HasSpillAccess = true;
    CurEffects.SpillIsRead = true;
    CurEffects.SpillSlot = IROp->C<IROp_FillRegister>()->Slot;
    CurEffects.SpillCount = 1;
    break;
  case OP_FILLREGISTERPAIR:
    CurEffects.HasSpillAccess = true;
    CurEffects.SpillIsRead = true;
    CurEffects.SpillSlot = IROp->C<IROp_FillRegisterPair>()->Slot;
    CurEffects.SpillCount = 2;
    break;
  default: break;
  }

  PendingSpillPair CurCand {};
  const bool IsEligibleCand = IsSpillOrFill && TryExtractSpillPairCandidate(CodeNode, IROp, CurCand);

  if (IsEligibleCand && SpillPairWindowCount != 0) {
    // Search from most recent candidate backward to minimize motion and live-range extension.
    for (int i = static_cast<int>(SpillPairWindowCount) - 1; i >= 0; --i) {
      const auto& First = SpillPairWindow[i];
      if (First.Kind != CurCand.Kind) {
        continue;
      }

      const bool IsAsc = (CurCand.Slot == First.Slot + 1U) && First.Slot <= 63U;
      const bool IsDesc = !IsAsc && (First.Slot == CurCand.Slot + 1U) && CurCand.Slot <= 63U;
      if (!IsAsc && !IsDesc) {
        continue;
      }

      bool CanPlaceAtFirst = false;
      bool CanPlaceAtSecond = false;

      if (CurCand.Kind == SpillPairKind::SpillRegister) {
        const uint8_t SecondMemHaz =
          IsAsc ? (SpillHazardReadHighNeigh | SpillHazardWriteHighNeigh) : (SpillHazardReadLowNeigh | SpillHazardWriteLowNeigh);
        const uint8_t FirstMemHaz = SpillHazardReadSelf | SpillHazardWriteSelf;
        CanPlaceAtFirst = (First.Hazards & SecondMemHaz) == 0 && (First.InterveningWrites & GetRegBit(CurCand.DataReg)) == 0;
        CanPlaceAtSecond = (First.Hazards & FirstMemHaz) == 0 && (First.InterveningWrites & GetRegBit(First.DataReg)) == 0;
      } else {
        const auto Dst1 = First.DataReg;
        const auto Dst2 = CurCand.DataReg;
        if (Dst1 == Dst2) {
          continue;
        }
        if ((First.Hazards & SpillHazardCanFault) != 0 && (Dst1.AsRegClass() != RegClass::FPR || Dst2.AsRegClass() != RegClass::FPR)) {
          continue;
        }
        const uint8_t SecondWriteHaz = IsAsc ? SpillHazardWriteHighNeigh : SpillHazardWriteLowNeigh;
        CanPlaceAtFirst = (First.Hazards & SecondWriteHaz) == 0 && ((First.InterveningReads | First.InterveningWrites) & GetRegBit(Dst2)) == 0;
        CanPlaceAtSecond =
          (First.Hazards & SpillHazardWriteSelf) == 0 && ((First.InterveningReads | First.InterveningWrites) & GetRegBit(Dst1)) == 0;
      }

      if (!CanPlaceAtFirst && !CanPlaceAtSecond) {
        continue;
      }

      const PendingSpillPair FirstCopy = First;
      const bool PlaceAtFirst = CanPlaceAtFirst;
      const Ref FirstNode = FirstCopy.Node;
      IREmit->SetWriteCursorBefore(PlaceAtFirst ? FirstNode : CodeNode);

      const uint32_t MinSlot = IsAsc ? FirstCopy.Slot : CurCand.Slot;
      Ref PairNode = nullptr;
      if (CurCand.Kind == SpillPairKind::SpillRegister) {
        const auto LoVal = IsAsc ? FirstCopy.ValueArg : CurCand.ValueArg;
        const auto HiVal = IsAsc ? CurCand.ValueArg : FirstCopy.ValueArg;
        PairNode = IREmit->_SpillRegisterPair(OpSize::i128Bit, LoVal, HiVal, MinSlot, RegClass::FPR);
        if (LastSpilledFPR128Slot == FirstCopy.Slot || LastSpilledFPR128Slot == CurCand.Slot) {
          LastSpilledFPR128Slot = UINT32_MAX;
        }
      } else {
        const auto LoDst = IsAsc ? FirstCopy.DataReg : CurCand.DataReg;
        const auto HiDst = IsAsc ? CurCand.DataReg : FirstCopy.DataReg;
        PairNode = IREmit->_FillRegisterPair(OpSize::i128Bit, MinSlot, RegClass::FPR, OrderedNodeWrapper::FromImmediate(LoDst.Raw),
                                             OrderedNodeWrapper::FromImmediate(HiDst.Raw));
      }

      FinishReplaceMatchedPair(FirstNode, CodeNode, PairNode, PlaceAtFirst, BlockIROp, ListBase, LastNode, LastTraits);

      const uint32_t MatchedIdx = static_cast<uint32_t>(i);
      const SpillWindowEffects FirstEffects = PlaceAtFirst ? SpillWindowEffects {} : EffectsFromPendingSpillPair(FirstCopy);
      uint32_t WriteIdx = 0;
      for (uint32_t j = 0; j < SpillPairWindowCount; ++j) {
        if (j == MatchedIdx) {
          continue;
        }
        PendingSpillPair Entry = SpillPairWindow[j];
        bool Keep = true;
        if (j < MatchedIdx) {
          Keep = ApplySpillEffectsToCandidate(Entry, CurEffects, MaxSpillPairWindow);
        } else if (!PlaceAtFirst) {
          Keep = ApplySpillEffectsToCandidate(Entry, FirstEffects, MaxSpillPairWindow) &&
                 ApplySpillEffectsToCandidate(Entry, CurEffects, MaxSpillPairWindow);
        }
        if (Keep) {
          SpillPairWindow[WriteIdx++] = Entry;
        }
      }
      SpillPairWindowCount = WriteIdx;
      OutPairNode = PairNode;
      return true;
    }
  }

  uint32_t WriteIdx = 0;
  for (uint32_t j = 0; j < SpillPairWindowCount; ++j) {
    if (ApplySpillEffectsToCandidate(SpillPairWindow[j], CurEffects, MaxSpillPairWindow)) {
      if (WriteIdx != j) {
        SpillPairWindow[WriteIdx] = SpillPairWindow[j];
      }
      ++WriteIdx;
    }
  }
  SpillPairWindowCount = WriteIdx;

  if (IsEligibleCand) {
    if (SpillPairWindowCount == MaxSpillPairWindow) {
      for (uint32_t j = 1; j < MaxSpillPairWindow; ++j) {
        SpillPairWindow[j - 1] = SpillPairWindow[j];
      }
      SpillPairWindowCount = MaxSpillPairWindow - 1;
    }
    SpillPairWindow[SpillPairWindowCount++] = CurCand;
  }

  return false;
}

bool ConstrainedRAPass::TryExtractMemPairCandidate(Ref Node, const IROp_Header* IROp, PendingMemPair& Out) const {
  Out = PendingMemPair {};
  Out.Node = Node;
  Out.Size = IROp->Size;

  if (IROp->Op == OP_LOADMEM) {
    // Without a fast instruction for the pair, two loads are better, as each has its own guest instruction if it faults.
    if (SlowVectorPairLoads && IROp->Size == OpSize::i128Bit) {
      return false;
    }
    const auto* Load = IROp->C<IROp_LoadMem>();
    if (!IsSupportedMemPairOp(Load->Class, IROp->Size) || !Load->Addr.IsImmediate()) {
      return false;
    }
    const auto Base = PhysicalRegister(Load->Addr);
    const auto Dst = PhysicalRegister(Node);
    int64_t Offset {};
    // Require destination != Base (Dst1 == Base breaks RAW; Dst2 == Base risks base corruption on Data Abort restart).
    if (!IsRegInClass(Base, RegClass::GPR) || !IsRegInClass(Dst, Load->Class) || Dst == Base ||
        !ExtractMemConstOffset(IR, Load->Offset, Load->OffsetType, Load->OffsetScale, Offset)) {
      return false;
    }
    Out.Kind = MemPairKind::LoadMem;
    Out.Class = Load->Class;
    Out.BaseReg = Base;
    Out.BaseArg = Load->Addr;
    Out.DataReg = Dst;
    Out.Offset = Offset;
    return true;
  }

  if (IROp->Op == OP_STOREMEM) {
    // Match OP_LOADMEM under SlowVectorPairLoads: avoid pairing 128-bit stores into 32-byte
    // stp q, q while 128-bit loads stay 16-byte ldr q (avoids 32B->16B STLF mismatch).
    if (SlowVectorPairLoads && IROp->Size == OpSize::i128Bit) {
      return false;
    }
    const auto* Store = IROp->C<IROp_StoreMem>();
    if (Store->ToContext || !IsSupportedMemPairOp(Store->Class, IROp->Size) || !Store->Addr.IsImmediate()) {
      return false;
    }
    const auto Base = PhysicalRegister(Store->Addr);
    int64_t Offset {};
    // Non-writeback stp permits Value1 == Value2 (including xzr/wzr) and Value == Base.
    if (!IsRegInClass(Base, RegClass::GPR) || !IsValidStoreMemPairValue(IR, Store->Class, Store->Value) ||
        !ExtractMemConstOffset(IR, Store->Offset, Store->OffsetType, Store->OffsetScale, Offset)) {
      return false;
    }
    Out.Kind = MemPairKind::StoreMem;
    Out.Class = Store->Class;
    Out.BaseReg = Base;
    Out.BaseArg = Store->Addr;
    Out.DataReg = Store->Value.IsImmediate() ? PhysicalRegister(Store->Value) : PhysicalRegister::Invalid();
    Out.ValueArg = Store->Value;
    Out.Offset = Offset;
    return true;
  }

  return false;
}

bool ConstrainedRAPass::ObserveMemPairOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                                         uint32_t& LastTraits, Ref& OutPairNode) {
  OutPairNode = nullptr;
  const IROp_Header* IROp = CodeNode->Op(DataBase);
  const IROps OpCode = IROp->Op;

  const bool IsMemOp = OpCode == OP_LOADMEM || OpCode == OP_STOREMEM;
  if (!HasPendingMemPair && !IsMemOp) [[likely]] {
    return false;
  }

  if (OpClearsMemPairWindow[OpCode]) {
    ClearMemPairWindow();
    return false;
  }

  if (!IsMemOp) {
    // Non-memory, non-faulting intervening op: advance window distance and accumulate register hazards.
    // Cross-instruction 128-bit RSP ops only pair when strictly adjacent (Distance == 0).
    if (PendingMemPairEntry.CrossedGuestOpcode && PendingMemPairEntry.Size == OpSize::i128Bit) {
      ClearMemPairWindow();
      return false;
    }
    ++PendingMemPairEntry.Distance;
    if (PendingMemPairEntry.Distance > MaxMemPairWindow) {
      ClearMemPairWindow();
      return false;
    }
    uint64_t Reads {};
    uint64_t Writes {};
    GetPostRAOpRegEffects(CodeNode, IROp, Reads, Writes);
    if ((Writes & GetRegBit(PendingMemPairEntry.BaseReg)) != 0) {
      ClearMemPairWindow();
      return false;
    }
    PendingMemPairEntry.InterveningReads |= Reads;
    PendingMemPairEntry.InterveningWrites |= Writes;
    return false;
  }

  PendingMemPair CurCand {};
  const bool IsEligibleCand = TryExtractMemPairCandidate(CodeNode, IROp, CurCand);

  if (IsEligibleCand && HasPendingMemPair) {
    // Allow intra-instruction pairing for all supported sizes and GPR bases (e.g. 256-bit AVX2
    // stores across intervening LoadContext), and ascending-only cross-instruction pairing
    // (Offset1 then Offset2 = Offset1 + Size) on the RSP stack base:
    // - <=64-bit GPR/FPR accesses (pair width <= 16 bytes) across up to MaxMemPairWindow
    //   intervening non-memory, non-faulting ops.
    // - 128-bit vector accesses (32 bytes) only when strictly adjacent (Distance == 0): x86-64
    //   RSP is never guaranteed 32-byte aligned, and hoisting/sinking interleaved 128-bit stack
    //   saves/restores into unaligned or cacheline-splitting 32-byte stp/ldp q regresses
    //   Hardware TSO throughput on Apple Silicon.
    // Because no intervening guest memory op or fence is ever crossed and pairing stays strictly
    // ascending, Hardware TSO order, aliasing, and fault ordering are preserved.
    // LoadMemTSO/StoreMemTSO are never paired.
    const auto& First = PendingMemPairEntry;
    const bool AllowCrossInst = IsStackBaseReg(First.BaseReg) && (First.Size != OpSize::i128Bit || First.Distance == 0);
    if (First.Kind == CurCand.Kind && First.Class == CurCand.Class && First.Size == CurCand.Size && First.BaseReg == CurCand.BaseReg &&
        (!First.CrossedGuestOpcode || AllowCrossInst) && IsAdjacentMemPairOffset(First.Size, First.Offset, CurCand.Offset)) {
      bool CanPlaceAtFirst = false;
      bool CanPlaceAtSecond = false;

      if (CurCand.Kind == MemPairKind::StoreMem) {
        CanPlaceAtFirst = (First.InterveningWrites & GetRegBit(CurCand.DataReg)) == 0;
        CanPlaceAtSecond = (First.InterveningWrites & GetRegBit(First.DataReg)) == 0;
      } else {
        const auto Dst1 = First.DataReg;
        const auto Dst2 = CurCand.DataReg;
        // Require distinct destinations (ldp with Rt1 == Rt2 is CONSTRAINED UNPREDICTABLE).
        if (Dst1 != Dst2) {
          CanPlaceAtFirst = ((First.InterveningReads | First.InterveningWrites) & GetRegBit(Dst2)) == 0;
          CanPlaceAtSecond = ((First.InterveningReads | First.InterveningWrites) & GetRegBit(Dst1)) == 0;
        }
      }

      if (CanPlaceAtFirst || CanPlaceAtSecond) {
        const bool PlaceAtFirst = CanPlaceAtFirst;
        const Ref FirstNode = First.Node;
        IREmit->SetWriteCursorBefore(PlaceAtFirst ? FirstNode : CodeNode);

        Ref PairNode = nullptr;
        if (CurCand.Kind == MemPairKind::StoreMem) {
          PairNode = IREmit->_StoreMemPair(First.Class, First.Size, First.ValueArg, CurCand.ValueArg, First.BaseArg,
                                           static_cast<uint32_t>(static_cast<int32_t>(First.Offset)));
        } else {
          PairNode = IREmit->_LoadMemPair(First.Class, First.Size, First.BaseArg, static_cast<uint32_t>(static_cast<int32_t>(First.Offset)),
                                          OrderedNodeWrapper::FromImmediate(First.DataReg.Raw),
                                          OrderedNodeWrapper::FromImmediate(CurCand.DataReg.Raw));
        }

        FinishReplaceMatchedPair(FirstNode, CodeNode, PairNode, PlaceAtFirst, BlockIROp, ListBase, LastNode, LastTraits);
        ClearMemPairWindow();
        OutPairNode = PairNode;
        return true;
      }
    }
  }

  // Never reorder any two guest LoadMem/StoreMem ops across one another: replace pending entry.
  if (IsEligibleCand) {
    PendingMemPairEntry = CurCand;
    HasPendingMemPair = true;
  } else {
    ClearMemPairWindow();
  }
  return false;
}

bool ConstrainedRAPass::TryExtractCtxPairCandidate(Ref Node, const IROp_Header* IROp, PendingCtxPair& Out) const {
  Out = PendingCtxPair {};
  Out.Node = Node;
  Out.Size = IROp->Size;

  if (IROp->Op == OP_LOADCONTEXT) {
    // On cores with SlowVectorPairLoads, 128-bit LoadContextPair splits back into two ldr q via
    // LoadVectorPair anyway; skip pairing to avoid extending live ranges for zero codegen gain.
    if (SlowVectorPairLoads && IROp->Size == OpSize::i128Bit) {
      return false;
    }
    const auto* Load = IROp->C<IROp_LoadContext>();
    if (!IsSupportedMemPairOp(Load->Class, IROp->Size)) {
      return false;
    }
    const auto Dst = PhysicalRegister(Node);
    if (!IsRegInClass(Dst, Load->Class)) {
      return false;
    }
    const int64_t SizeBytes = static_cast<int64_t>(IR::OpSizeToSize(IROp->Size));
    const int64_t Offset = static_cast<int64_t>(Load->Offset);
    if ((Offset & (SizeBytes - 1)) != 0 || Offset > 64 * SizeBytes) {
      return false;
    }
    Out.Kind = CtxPairKind::LoadContext;
    Out.Class = Load->Class;
    Out.Offset = Load->Offset;
    Out.DataReg = Dst;
    return true;
  }

  if (IROp->Op == OP_STORECONTEXT) {
    // Match LoadContext under SlowVectorPairLoads: avoid pairing 128-bit CpuState stores into
    // 32-byte stp q, q while 128-bit loads stay 16-byte ldr q (avoids 32B->16B STLF mismatch).
    if (SlowVectorPairLoads && IROp->Size == OpSize::i128Bit) {
      return false;
    }
    const auto* Store = IROp->C<IROp_StoreContext>();
    if (!IsSupportedMemPairOp(Store->Class, IROp->Size) || !IsValidStoreMemPairValue(IR, Store->Class, Store->Value)) {
      return false;
    }
    const int64_t SizeBytes = static_cast<int64_t>(IR::OpSizeToSize(IROp->Size));
    const int64_t Offset = static_cast<int64_t>(Store->Offset);
    if ((Offset & (SizeBytes - 1)) != 0 || Offset > 64 * SizeBytes) {
      return false;
    }
    Out.Kind = CtxPairKind::StoreContext;
    Out.Class = Store->Class;
    Out.Offset = Store->Offset;
    Out.DataReg = Store->Value.IsImmediate() ? PhysicalRegister(Store->Value) : PhysicalRegister::Invalid();
    Out.ValueArg = Store->Value;
    return true;
  }

  return false;
}

bool ConstrainedRAPass::ObserveCtxPairOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                                         uint32_t& LastTraits, Ref& OutPairNode) {
  OutPairNode = nullptr;
  const IROp_Header* IROp = CodeNode->Op(DataBase);
  const IROps OpCode = IROp->Op;

  const bool IsCtxOp = OpCode == OP_LOADCONTEXT || OpCode == OP_STORECONTEXT;
  if (CtxPairWindowCount == 0 && !IsCtxOp) [[likely]] {
    return false;
  }

  if (OpClearsCtxPairWindow[OpCode] || (OpCode == OP_STOREMEM && IROp->C<IROp_StoreMem>()->ToContext)) {
    ClearCtxPairWindow();
    return false;
  }

  CtxWindowEffects CurEffects {};
  GetPostRAOpRegEffects(CodeNode, IROp, CurEffects.Reads, CurEffects.Writes);
  CurEffects.CanFault = (OpTraits[OpCode] & TRAIT_CAN_FAULT) != 0;

  switch (OpCode) {
  case OP_LOADCONTEXT:
    CurEffects.HasCtxAccess = true;
    CurEffects.CtxIsRead = true;
    CurEffects.CtxOffset = IROp->C<IROp_LoadContext>()->Offset;
    CurEffects.CtxSize = IR::OpSizeToSize(IROp->Size);
    break;
  case OP_LOADCONTEXTPAIR:
    CurEffects.HasCtxAccess = true;
    CurEffects.CtxIsRead = true;
    CurEffects.CtxOffset = IROp->C<IROp_LoadContextPair>()->Offset;
    CurEffects.CtxSize = 2U * IR::OpSizeToSize(IROp->Size);
    break;
  case OP_STORECONTEXT:
    CurEffects.HasCtxAccess = true;
    CurEffects.CtxIsWrite = true;
    CurEffects.CtxOffset = IROp->C<IROp_StoreContext>()->Offset;
    CurEffects.CtxSize = IR::OpSizeToSize(IROp->Size);
    break;
  case OP_STORECONTEXTPAIR:
    CurEffects.HasCtxAccess = true;
    CurEffects.CtxIsWrite = true;
    CurEffects.CtxOffset = IROp->C<IROp_StoreContextPair>()->Offset;
    CurEffects.CtxSize = 2U * IR::OpSizeToSize(IROp->Size);
    break;
  case OP_CONTEXTCLEAR:
    CurEffects.HasCtxAccess = true;
    CurEffects.CtxIsWrite = true;
    CurEffects.CtxOffset = IROp->C<IROp_ContextClear>()->Offset;
    CurEffects.CtxSize = IROp->C<IROp_ContextClear>()->Size;
    break;
  default: break;
  }

  PendingCtxPair CurCand {};
  const bool IsEligibleCand = IsCtxOp && TryExtractCtxPairCandidate(CodeNode, IROp, CurCand);

  if (IsEligibleCand && CtxPairWindowCount != 0) {
    // Search from most recent candidate backward to minimize motion and live-range extension.
    for (int i = static_cast<int>(CtxPairWindowCount) - 1; i >= 0; --i) {
      const auto& First = CtxPairWindow[i];
      if (First.Kind != CurCand.Kind || First.Class != CurCand.Class || First.Size != CurCand.Size) {
        continue;
      }

      const int64_t Offset1 = static_cast<int64_t>(First.Offset);
      const int64_t Offset2 = static_cast<int64_t>(CurCand.Offset);
      const bool IsAsc = IsAdjacentMemPairOffset(First.Size, Offset1, Offset2);
      const bool IsDesc = !IsAsc && IsAdjacentMemPairOffset(First.Size, Offset2, Offset1);
      if (!IsAsc && !IsDesc) {
        continue;
      }

      bool CanPlaceAtFirst = false;
      bool CanPlaceAtSecond = false;

      if (CurCand.Kind == CtxPairKind::StoreContext) {
        // Never move a CpuState store across a potentially faulting op so a fault handler
        // always observes exact CpuState prior to the faulting instruction.
        if ((First.Hazards & CtxHazardCanFault) != 0) {
          continue;
        }
        const uint8_t SecondMemHaz = IsAsc ? (CtxHazardReadHighNeigh | CtxHazardWriteHighNeigh) : (CtxHazardReadLowNeigh | CtxHazardWriteLowNeigh);
        const uint8_t FirstMemHaz = CtxHazardReadSelf | CtxHazardWriteSelf;
        CanPlaceAtFirst = (First.Hazards & SecondMemHaz) == 0 && (First.InterveningWrites & GetRegBit(CurCand.DataReg)) == 0;
        CanPlaceAtSecond = (First.Hazards & FirstMemHaz) == 0 && (First.InterveningWrites & GetRegBit(First.DataReg)) == 0;
      } else {
        const auto Dst1 = First.DataReg;
        const auto Dst2 = CurCand.DataReg;
        if (Dst1 == Dst2) {
          continue;
        }
        // Thread-private CpuStateFrame loads cannot fault; require same guest opcode and no
        // intervening faulting op when either destination is a fixed SRA guest register.
        const bool BothNonFixed = Dst1.AsRegClass() == First.Class && Dst2.AsRegClass() == First.Class;
        if (!BothNonFixed && (First.Hazards & (CtxHazardCrossedGuestOpcode | CtxHazardCanFault)) != 0) {
          continue;
        }
        const uint8_t SecondWriteHaz = IsAsc ? CtxHazardWriteHighNeigh : CtxHazardWriteLowNeigh;
        CanPlaceAtFirst = (First.Hazards & SecondWriteHaz) == 0 && ((First.InterveningReads | First.InterveningWrites) & GetRegBit(Dst2)) == 0;
        CanPlaceAtSecond =
          (First.Hazards & CtxHazardWriteSelf) == 0 && ((First.InterveningReads | First.InterveningWrites) & GetRegBit(Dst1)) == 0;
      }

      if (!CanPlaceAtFirst && !CanPlaceAtSecond) {
        continue;
      }

      const PendingCtxPair FirstCopy = First;
      const bool PlaceAtFirst = CanPlaceAtFirst;
      const Ref FirstNode = FirstCopy.Node;
      IREmit->SetWriteCursorBefore(PlaceAtFirst ? FirstNode : CodeNode);

      const uint32_t MinOffset = IsAsc ? FirstCopy.Offset : CurCand.Offset;
      Ref PairNode = nullptr;
      if (CurCand.Kind == CtxPairKind::StoreContext) {
        const auto LoVal = IsAsc ? FirstCopy.ValueArg : CurCand.ValueArg;
        const auto HiVal = IsAsc ? CurCand.ValueArg : FirstCopy.ValueArg;
        PairNode = IREmit->_StoreContextPair(FirstCopy.Size, FirstCopy.Class, LoVal, HiVal, MinOffset);
      } else {
        const auto LoDst = IsAsc ? FirstCopy.DataReg : CurCand.DataReg;
        const auto HiDst = IsAsc ? CurCand.DataReg : FirstCopy.DataReg;
        PairNode = IREmit->_LoadContextPair(FirstCopy.Size, FirstCopy.Class, MinOffset, OrderedNodeWrapper::FromImmediate(LoDst.Raw),
                                            OrderedNodeWrapper::FromImmediate(HiDst.Raw));
        if (!AnySpilled) {
          PairedCtxNodes.push_back({PairNode, FirstNode, CodeNode});
        }
      }

      FinishReplaceMatchedPair(FirstNode, CodeNode, PairNode, PlaceAtFirst, BlockIROp, ListBase, LastNode, LastTraits);

      const uint32_t MatchedIdx = static_cast<uint32_t>(i);
      const CtxWindowEffects FirstEffects = PlaceAtFirst ? CtxWindowEffects {} : EffectsFromPendingCtxPair(FirstCopy);
      uint32_t WriteIdx = 0;
      for (uint32_t j = 0; j < CtxPairWindowCount; ++j) {
        if (j == MatchedIdx) {
          continue;
        }
        PendingCtxPair Entry = CtxPairWindow[j];
        bool Keep = true;
        if (j < MatchedIdx) {
          Keep = ApplyCtxEffectsToCandidate(Entry, CurEffects, MaxCtxPairWindow);
        } else if (!PlaceAtFirst) {
          Keep = ApplyCtxEffectsToCandidate(Entry, FirstEffects, MaxCtxPairWindow) &&
                 ApplyCtxEffectsToCandidate(Entry, CurEffects, MaxCtxPairWindow);
        }
        if (Keep) {
          CtxPairWindow[WriteIdx++] = Entry;
        }
      }
      CtxPairWindowCount = WriteIdx;
      OutPairNode = PairNode;
      return true;
    }
  }

  uint32_t WriteIdx = 0;
  for (uint32_t j = 0; j < CtxPairWindowCount; ++j) {
    if (ApplyCtxEffectsToCandidate(CtxPairWindow[j], CurEffects, MaxCtxPairWindow)) {
      if (WriteIdx != j) {
        CtxPairWindow[WriteIdx] = CtxPairWindow[j];
      }
      ++WriteIdx;
    }
  }
  CtxPairWindowCount = WriteIdx;

  if (IsEligibleCand) {
    if (CtxPairWindowCount == MaxCtxPairWindow) {
      for (uint32_t j = 1; j < MaxCtxPairWindow; ++j) {
        CtxPairWindow[j - 1] = CtxPairWindow[j];
      }
      CtxPairWindowCount = MaxCtxPairWindow - 1;
    }
    CtxPairWindow[CtxPairWindowCount++] = CurCand;
  }

  return false;
}

bool ConstrainedRAPass::ObservePostRAOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                                        uint32_t& LastTraits) {
  const IROp_Header* IROp = CodeNode->Op(DataBase);
  const PairWindowCandidate CandKind = OpPairWindowCandidate[IROp->Op];
  if (!HasActivePairWindow() && CandKind == PairWindowCandidate::None) [[likely]] {
    return false;
  }

  Ref PairNode = nullptr;
  switch (CandKind) {
  case PairWindowCandidate::Spill: {
    const bool Matched = ObserveSpillPairOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, PairNode);
    const Ref EffectNode = Matched ? PairNode : CodeNode;
    if (HasPendingMemPair) {
      Ref UnusedPair = nullptr;
      ObserveMemPairOp(EffectNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    if (CtxPairWindowCount != 0) {
      Ref UnusedPair = nullptr;
      ObserveCtxPairOp(EffectNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    return Matched;
  }

  case PairWindowCandidate::Mem: {
    const bool Matched = ObserveMemPairOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, PairNode);
    const Ref EffectNode = Matched ? PairNode : CodeNode;
    if (SpillPairWindowCount != 0) {
      Ref UnusedPair = nullptr;
      ObserveSpillPairOp(EffectNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    if (CtxPairWindowCount != 0) {
      Ref UnusedPair = nullptr;
      ObserveCtxPairOp(EffectNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    return Matched;
  }

  case PairWindowCandidate::Ctx: {
    const bool Matched = ObserveCtxPairOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, PairNode);
    const Ref EffectNode = Matched ? PairNode : CodeNode;
    if (SpillPairWindowCount != 0) {
      Ref UnusedPair = nullptr;
      ObserveSpillPairOp(EffectNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    if (HasPendingMemPair) {
      Ref UnusedPair = nullptr;
      ObserveMemPairOp(EffectNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    return Matched;
  }

  case PairWindowCandidate::None: {
    Ref UnusedPair = nullptr;
    if (SpillPairWindowCount != 0) {
      ObserveSpillPairOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    if (HasPendingMemPair) {
      ObserveMemPairOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    if (CtxPairWindowCount != 0) {
      ObserveCtxPairOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, UnusedPair);
    }
    return false;
  }
  }

  return false;
}

void ConstrainedRAPass::GetPairWindowAvoidMasks(const IROp_Header* IROp, RegClass Class, uint32_t& MustAvoid, uint32_t& PreferAvoid) const {
  MustAvoid = 0;
  PreferAvoid = 0;

  switch (IROp->Op) {
  case OP_FILLREGISTER: {
    if (SpillPairWindowCount == 0 || SupportsSVE256 || SlowVectorPairLoads || IROp->Size != OpSize::i128Bit) {
      return;
    }
    const auto* Fill = IROp->C<IROp_FillRegister>();
    if (Fill->Class != RegClass::FPR || Class != RegClass::FPR || Fill->Slot > 64U) {
      return;
    }
    for (int i = static_cast<int>(SpillPairWindowCount) - 1; i >= 0; --i) {
      const auto& First = SpillPairWindow[i];
      if (First.Kind != SpillPairKind::FillRegister) {
        continue;
      }
      const bool IsAsc = (Fill->Slot == First.Slot + 1U) && First.Slot <= 63U;
      const bool IsDesc = !IsAsc && (First.Slot == Fill->Slot + 1U) && Fill->Slot <= 63U;
      if (!IsAsc && !IsDesc) {
        continue;
      }
      if ((First.Hazards & SpillHazardCanFault) != 0 && First.DataReg.AsRegClass() != RegClass::FPR) {
        continue;
      }
      const uint8_t SecondWriteHaz = IsAsc ? SpillHazardWriteHighNeigh : SpillHazardWriteLowNeigh;
      const bool CanPlaceAtFirstMem = (First.Hazards & SecondWriteHaz) == 0;
      const bool CanPlaceAtSecond =
        (First.Hazards & SpillHazardWriteSelf) == 0 && ((First.InterveningReads | First.InterveningWrites) & GetRegBit(First.DataReg)) == 0;
      if (!CanPlaceAtFirstMem && !CanPlaceAtSecond) {
        continue;
      }
      uint64_t MustBits = GetRegBit(First.DataReg);
      const uint64_t IntervBits = First.InterveningReads | First.InterveningWrites;
      if (!CanPlaceAtSecond) {
        MustBits |= IntervBits;
      }
      const uint64_t PreferBits = MustBits | (CanPlaceAtFirstMem ? IntervBits : 0ULL);
      MustAvoid = GetRegsOfClass(MustBits, Class);
      PreferAvoid = GetRegsOfClass(PreferBits, Class);
      return;
    }
    return;
  }
  case OP_LOADCONTEXT: {
    if (CtxPairWindowCount == 0 || (SlowVectorPairLoads && IROp->Size == OpSize::i128Bit)) {
      return;
    }
    const auto* Load = IROp->C<IROp_LoadContext>();
    if (Load->Class != Class || !IsSupportedMemPairOp(Load->Class, IROp->Size)) {
      return;
    }
    const int64_t SizeBytes = static_cast<int64_t>(IR::OpSizeToSize(IROp->Size));
    const int64_t Offset = static_cast<int64_t>(Load->Offset);
    if ((Offset & (SizeBytes - 1)) != 0 || Offset > 64 * SizeBytes) {
      return;
    }
    for (int i = static_cast<int>(CtxPairWindowCount) - 1; i >= 0; --i) {
      const auto& First = CtxPairWindow[i];
      if (First.Kind != CtxPairKind::LoadContext || First.Class != Load->Class || First.Size != IROp->Size) {
        continue;
      }
      const int64_t Offset1 = static_cast<int64_t>(First.Offset);
      const bool IsAsc = IsAdjacentMemPairOffset(First.Size, Offset1, Offset);
      const bool IsDesc = !IsAsc && IsAdjacentMemPairOffset(First.Size, Offset, Offset1);
      if (!IsAsc && !IsDesc) {
        continue;
      }
      if (First.DataReg.AsRegClass() != First.Class && (First.Hazards & (CtxHazardCrossedGuestOpcode | CtxHazardCanFault)) != 0) {
        continue;
      }
      const uint8_t SecondWriteHaz = IsAsc ? CtxHazardWriteHighNeigh : CtxHazardWriteLowNeigh;
      const bool CanPlaceAtFirstMem = (First.Hazards & SecondWriteHaz) == 0;
      const bool CanPlaceAtSecond =
        (First.Hazards & CtxHazardWriteSelf) == 0 && ((First.InterveningReads | First.InterveningWrites) & GetRegBit(First.DataReg)) == 0;
      if (!CanPlaceAtFirstMem && !CanPlaceAtSecond) {
        continue;
      }
      uint64_t MustBits = GetRegBit(First.DataReg);
      const uint64_t IntervBits = First.InterveningReads | First.InterveningWrites;
      if (!CanPlaceAtSecond) {
        MustBits |= IntervBits;
      }
      const uint64_t PreferBits = MustBits | (CanPlaceAtFirstMem ? IntervBits : 0ULL);
      MustAvoid = GetRegsOfClass(MustBits, Class);
      PreferAvoid = GetRegsOfClass(PreferBits, Class);
      return;
    }
    return;
  }
  case OP_LOADMEM: {
    if (!HasPendingMemPair || (SlowVectorPairLoads && IROp->Size == OpSize::i128Bit)) {
      return;
    }
    const auto& First = PendingMemPairEntry;
    if (First.Kind != MemPairKind::LoadMem || First.Class != Class || First.Size != IROp->Size) {
      return;
    }
    const auto* Load = IROp->C<IROp_LoadMem>();
    if (Load->Class != Class || !IsSupportedMemPairOp(Load->Class, IROp->Size) || !Load->Addr.IsImmediate()) {
      return;
    }
    const auto Base = PhysicalRegister(Load->Addr);
    if (Base != First.BaseReg) {
      return;
    }
    const bool AllowCrossInst = IsStackBaseReg(First.BaseReg) && (First.Size != OpSize::i128Bit || First.Distance == 0);
    if (First.CrossedGuestOpcode && !AllowCrossInst) {
      return;
    }
    int64_t Offset {};
    if (!ExtractMemConstOffset(IR, Load->Offset, Load->OffsetType, Load->OffsetScale, Offset) ||
        !IsAdjacentMemPairOffset(First.Size, First.Offset, Offset)) {
      return;
    }
    const uint64_t IntervBits = First.InterveningReads | First.InterveningWrites;
    const bool CanPlaceAtSecond = (IntervBits & GetRegBit(First.DataReg)) == 0;
    uint64_t MustBits = GetRegBit(First.DataReg) | GetRegBit(Base);
    if (!CanPlaceAtSecond) {
      MustBits |= IntervBits;
    }
    const uint64_t PreferBits = MustBits | IntervBits;
    MustAvoid = GetRegsOfClass(MustBits, Class);
    PreferAvoid = GetRegsOfClass(PreferBits, Class);
    return;
  }
  default: return;
  }
}

void ConstrainedRAPass::ObserveMoveWindowOp(Ref CodeNode, IROp_CodeBlock* BlockIROp, uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode,
                                            uint32_t& LastTraits, bool AllowKill, uint64_t KilledRegs) {
  IROp_Header* IROp = CodeNode->Op(DataBase);
  const IROps OpCode = IROp->Op;
  const uint32_t Traits = OpTraits[OpCode];

  const auto CheckMoveCand = [&]() {
    if (OpCode == OP_STOREREGISTER) {
      if (IROp->Args[0].IsImmediate()) {
        const auto Dst = PhysicalRegister(CodeNode);
        const auto Src = PhysicalRegister(IROp->Args[0]);
        return !Dst.IsInvalid() && !Src.IsInvalid() && Dst != Src;
      }
    } else if (OpCode == OP_BFE) {
      const auto* Bfe = IROp->C<IROp_Bfe>();
      if (Bfe->lsb == 0 && Bfe->Width == 32 && IROp->Args[0].IsImmediate()) {
        const auto Dst = PhysicalRegister(CodeNode);
        const auto Src = PhysicalRegister(IROp->Args[0]);
        return !Dst.IsInvalid() && !Src.IsInvalid();
      }
    }
    return false;
  };
  bool IsMoveCand = CheckMoveCand();

  if (MoveWindowCount == 0 && !IsMoveCand) [[likely]] {
    return;
  }

  const auto RemoveAndSubMove = [&](uint32_t Idx, int NumArgs) {
    const auto M = MoveWindow[Idx];
    for (int s = 0; s < NumArgs; ++s) {
      if (IROp->Args[s].IsImmediate() && PhysicalRegister(IROp->Args[s]) == M.DstReg) {
        IROp->Args[s].SetImmediate(M.SrcReg.Raw);
      }
    }
    if (M.Node == BlockIROp->Begin.GetNode(ListBase)) {
      BlockIROp->Begin = M.Node->Header.Next;
    }
    if (LastNode == M.Node) {
      LastNode = nullptr;
      LastTraits = 0;
    }
    M.Node->Unlink(ListBase);
    for (uint32_t j = Idx + 1; j < MoveWindowCount; ++j) {
      MoveWindow[j - 1] = MoveWindow[j];
    }
    --MoveWindowCount;
  };

  if ((Traits & TRAIT_CAN_FAULT) || OpClearsCtxPairWindow[OpCode] || (OpCode == OP_STOREMEM && IROp->C<IROp_StoreMem>()->ToContext)) {
    // A killed dynamic-GPR 32-bit Bfe (mov wD, wS) whose sole consumer is the value operand of
    // a <=32-bit GPR store or push is never architecturally visible on a fault. Fold its value
    // input directly to wS, then clear the move window as usual for faulting/barrier ops.
    if (AllowKill && MoveWindowCount != 0 && KilledRegs != 0 &&
        (OpCode == OP_STOREMEM || OpCode == OP_STOREMEMTSO || OpCode == OP_STOREMEMPAIR || OpCode == OP_PUSH)) {
      uint64_t StoreReads {};
      uint64_t StoreWrites {};
      GetPostRAOpRegEffects(CodeNode, IROp, StoreReads, StoreWrites);
      const int NumArgs = Traits >> TRAIT_ARGS_SHIFT;
      for (int i = static_cast<int>(MoveWindowCount) - 1; i >= 0; --i) {
        const auto& M = MoveWindow[i];
        if (M.DstReg.AsRegClass() != RegClass::GPR || (KilledRegs & M.DstBit) == 0 || (StoreReads & M.DstBit) == 0) {
          continue;
        }
        const IROp_Header* MoveOp = M.Node->Op(DataBase);
        if (MoveOp->Op != OP_BFE) {
          continue;
        }
        if (!CanElideKilledBfe32(IR, CodeNode, IROp, M.DstReg, M.SrcReg)) {
          continue;
        }
        KilledRegs &= ~M.DstBit;
        RemoveAndSubMove(static_cast<uint32_t>(i), NumArgs);
      }
    }
    ClearMoveWindow();
    return;
  }

  uint64_t Reads {};
  uint64_t Writes {};
  GetPostRAOpRegEffects(CodeNode, IROp, Reads, Writes);

  if (AllowKill && MoveWindowCount != 0) {
    const PhysicalRegister CurDst = PhysicalRegister(CodeNode);
    const uint64_t OrigReads = Reads;
    const int NumArgs = Traits >> TRAIT_ARGS_SHIFT;
    bool FoldedAny = false;
    for (int i = static_cast<int>(MoveWindowCount) - 1; i >= 0; --i) {
      const auto& M = MoveWindow[i];
      if ((OrigReads & M.DstBit) == 0) {
        continue;
      }
      const IROp_Header* MoveOp = M.Node->Op(DataBase);
      bool CanFold = false;
      if (!CurDst.IsInvalid() && M.DstReg == CurDst) {
        if (!(MoveOp->Op == OP_STOREREGISTER && SupportsSVE256 && M.DstReg.AsRegClass() == RegClass::FPRFixed && MoveOp->Size != IROp->Size)) {
          CanFold = KillMove(IR, MoveOp, IROp, M.Node, CodeNode);
        }
      } else if (MoveOp->Op == OP_BFE && M.DstReg.AsRegClass() == RegClass::GPR && (KilledRegs & M.DstBit) != 0) {
        CanFold = CanElideKilledBfe32(IR, CodeNode, IROp, M.DstReg, M.SrcReg);
      }
      if (!CanFold) {
        continue;
      }

      KilledRegs &= ~M.DstBit;
      RemoveAndSubMove(static_cast<uint32_t>(i), NumArgs);
      FoldedAny = true;
    }
    if (FoldedAny) {
      IsMoveCand = CheckMoveCand();
      GetPostRAOpRegEffects(CodeNode, IROp, Reads, Writes);
    }
  }

  // Keep integer copies local to their run of scalar operations. Forwarding a fixed
  // GPR through independent vector copies changes the scheduling of mixed loops
  // for a single saved move. Adjacent folds are handled by TryPostRAMerge.
  const bool VectorCopy = IsMoveCand && PhysicalRegister(CodeNode).AsRegClass() == RegClass::FPRFixed;
  uint32_t WriteIdx = 0;
  for (uint32_t j = 0; j < MoveWindowCount; ++j) {
    auto& E = MoveWindow[j];
    if (VectorCopy && E.DstReg.AsRegClass() == RegClass::GPRFixed) {
      continue;
    }
    ++E.Distance;
    if (E.Distance > MaxMoveWindow || ((Reads | Writes) & E.DstBit) != 0 || (Writes & E.SrcBit) != 0) {
      continue;
    }
    if (WriteIdx != j) {
      MoveWindow[WriteIdx] = E;
    }
    ++WriteIdx;
  }
  MoveWindowCount = WriteIdx;

  if (IsMoveCand) {
    const auto Dst = PhysicalRegister(CodeNode);
    const auto Src = PhysicalRegister(IROp->Args[0]);
    if (MoveWindowCount == MaxMoveWindow) {
      for (uint32_t j = 1; j < MaxMoveWindow; ++j) {
        MoveWindow[j - 1] = MoveWindow[j];
      }
      MoveWindowCount = MaxMoveWindow - 1;
    }
    MoveWindow[MoveWindowCount++] = PendingMove {
      .Node = CodeNode,
      .DstReg = Dst,
      .SrcReg = Src,
      .DstBit = GetRegBit(Dst),
      .SrcBit = GetRegBit(Src),
      .Distance = 0,
    };
  }
}

void ConstrainedRAPass::ObserveInsertedPostRAOps(OrderedNodeWrapper OldPrevWrap, Ref StopNode, IROp_CodeBlock* BlockIROp,
                                                 uintptr_t ListBase, uintptr_t DataBase, Ref& LastNode, uint32_t& LastTraits) {
  if (StopNode->Header.Previous == OldPrevWrap) [[likely]] {
    return;
  }
  const OrderedNodeWrapper StopWrap = StopNode->Wrapped(ListBase);
  OrderedNodeWrapper InsWrap = OldPrevWrap.IsInvalid() ? BlockIROp->Begin : OldPrevWrap.GetNode(ListBase)->Header.Next;
  while (InsWrap != StopWrap) {
    Ref InsNode = InsWrap.GetNode(ListBase);
    const OrderedNodeWrapper NextInsWrap = InsNode->Header.Next;
    if (MoveWindowCount != 0) [[unlikely]] {
      ObserveMoveWindowOp(InsNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, /*AllowKill=*/false);
    }
    ObservePostRAOp(InsNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
    InsWrap = NextInsWrap;
  }
}

AdjacentMergeResult ConstrainedRAPass::TryPostRAMerge(Ref LastNode, Ref CodeNode, IROp_Header* IROp, Ref& OutMergedNode) {
  OutMergedNode = nullptr;
  auto LastOp = IR->GetOp<IROp_Header>(LastNode);

  if (IROp->Op == OP_PUSH && LastOp->Op == OP_PUSH) {
    auto SP = PhysicalRegister(CodeNode);
    auto Push = IR->GetOp<IROp_Push>(CodeNode);
    auto LastPush = IR->GetOp<IROp_Push>(LastNode);

    if (LastOp->Size == IROp->Size && LastPush->ValueSize == Push->ValueSize && SP == PhysicalRegister(LastNode) &&
        SP == PhysicalRegister(IROp->Args[1]) && SP == PhysicalRegister(LastOp->Args[1]) && SP != PhysicalRegister(IROp->Args[0]) &&
        SP != PhysicalRegister(LastOp->Args[0]) && Push->ValueSize >= OpSize::i32Bit) {

      IREmit->SetWriteCursorBefore(LastNode);
      OutMergedNode = IREmit->_PushTwo(IROp->Size, Push->ValueSize, IROp->Args[0], LastOp->Args[0], IROp->Args[1]);
      IREmit->RemovePostRA(CodeNode);
      return AdjacentMergeResult::ReplacedBoth;
    }
  } else if (IROp->Op == OP_POP) {
    auto SP = PhysicalRegister(IROp->Args[0]);

    if (LastOp->Op == OP_POP && LastOp->Size == IROp->Size && IROp->Size >= OpSize::i32Bit && SP == PhysicalRegister(LastOp->Args[0])) {
      IREmit->SetWriteCursorBefore(LastNode);
      OutMergedNode = IREmit->_PopTwo(IROp->Size, IROp->Args[0], LastOp->Args[1], IROp->Args[1]);
      IREmit->RemovePostRA(CodeNode);
      return AdjacentMergeResult::ReplacedBoth;
    }
  } else if ((IROp->Op == OP_DIV || IROp->Op == OP_UDIV) && IROp->Size >= OpSize::i32Bit) {
    // If Upper came from a sign/zero extension, we only need a 64-bit division.
    auto Op = IROp->CW<IR::IROp_Div>();
    if (!Op->Upper.IsInvalid() && PhysicalRegister(Op->Upper) == PhysicalRegister(LastNode)) {
      if (IROp->Op == OP_DIV ? IsSignext(LastOp, Op->Lower, IROp->Size) : IsZero(LastOp)) {
        Op->Upper.SetInvalid();
        // The extension stays. If the division faults, the signal handler sees it.
        return AdjacentMergeResult::None;
      }
    }
  } else if (IROp->Op == OP_XGETBV && PhysicalRegister(IROp->Args[0]) == PhysicalRegister(LastNode) && LastOp->Op == OP_CONSTANT) {
    // Try to constant fold
    uint64_t ConstantFunction = LastOp->C<IROp_Constant>()->Constant;
    auto Op = IROp->CW<IR::IROp_XGetBV>();
    if (CPUID->DoesXCRFunctionReportConstantData(ConstantFunction)) {
      const auto Result = CPUID->RunXCRFunction(ConstantFunction);
      IREmit->SetWriteCursorBefore(CodeNode);
      IREmit->_Constant(Result.eax).Node->Reg = PhysicalRegister(Op->OutEAX).Raw;
      IREmit->_Constant(Result.edx).Node->Reg = PhysicalRegister(Op->OutEDX).Raw;
      IREmit->RemovePostRA(CodeNode);
      return AdjacentMergeResult::ReplacedCurOnly;
    }
  }

  // Merge moves that are immediately consumed.
  //
  // x86 code inserts such moves to workaround x86's 2-address code. Because
  // arm64 is 3-address code, we can optimize these out.
  //
  // Note we rely on the short-circuiting here.
  if (PhysicalRegister(LastNode) == PhysicalRegister(CodeNode) && KillMove(IR, LastOp, IROp, LastNode, CodeNode)) {
    LOGMAN_THROW_A_FMT(!PhysicalRegister(CodeNode).IsInvalid(), "invariant");

    int NumArgs = IR::GetRAArgs(IROp->Op);
    for (int s = 0; s < NumArgs; ++s) {
      if (IROp->Args[s].IsImmediate() && PhysicalRegister(IROp->Args[s]) == PhysicalRegister(LastNode)) {
        IROp->Args[s].SetImmediate(PhysicalRegister(LastOp->Args[0]).Raw);
      }
    }

    return AdjacentMergeResult::KilledLastKeepCur;
  }

  return AdjacentMergeResult::None;
}

void ConstrainedRAPass::Run(IREmitter* IREmit_) {
  FEXCORE_PROFILE_SCOPED("PassManager::RA");

  IREmit = IREmit_;

  auto IR_ = IREmit->ViewIR();
  IR = &IR_;

  if (!IsQuick()) {
    bool CtxModified = false;
    for (auto [BlockNode, BlockHeader] : IR_.GetBlocks()) {
      auto* BlockIROp = BlockHeader->CW<IR::IROp_CodeBlock>();
      if (OptimizeBlockContextAccesses(BlockIROp, IR_)) {
        CtxModified = true;
      }
    }
    if (CtxModified) {
      IR_ = IREmit->ViewIR();
      IR = &IR_;
    }
  }

  bool HasHoisted = false;
  if (EnableLICM && !IsQuick() && IR_.GetHeader()->BlockCount >= 2) {
    if (NumPinnedFPRs != 0) [[unlikely]] {
      UsePinnedFPRs(0);
    }
    const LoopInvariantHoistConfig LICMConfig {
      .NumDynamicGPRs = NumDynamicGPRs,
      .NumDynamicFPRs = NumDynamicFPRs,
      .NumStaticFPRs = NumStaticFPRs,
      .NumPairGPRs = PairRegs,
      .FirstFlagReg = FirstFlagReg,
      .AllRegisters = AllRegisters,
      .ReadOnlyQuery = ReadOnlyQuery,
    };
    HasHoisted = Hoister.Run(IREmit, LICMConfig);
    if (HasHoisted) {
      IR_ = IREmit->ViewIR();
      IR = &IR_;
    }
  }

  // The loops below go through every op of the function. Work on copies that nothing else points to, so that the base
  // pointers stay in registers.
  const IRListView View = IR_;
  const uintptr_t ListBase = View.GetListData();
  const uintptr_t DataBase = View.GetData();
  auto UnlinkDirect = [ListBase](OrderedNodeWrapper PrevWrap, OrderedNodeWrapper NextWrap) {
    PrevWrap.GetNode(ListBase)->Header.Next = NextWrap;
    NextWrap.GetNode(ListBase)->Header.Previous = PrevWrap;
  };

  SSACount = View.GetSSACount();
  if (BackOpCounter > (std::numeric_limits<uint32_t>::max() / 2)) [[unlikely]] {
    NodeLastUseBackIdx.assign(SSACount, 0);
    BackOpCounter = 1;
  } else if (NodeLastUseBackIdx.size() < SSACount) {
    NodeLastUseBackIdx.resize(SSACount, 0);
  }
  HasSpillSlots = false;
  bool AnyLazyAFPNeeds = false;

  // Arguments that are not there refer to this node. It must never get a kill bit, or they would no longer count as invalid.
  LOGMAN_THROW_A_FMT(View.WrapNode(IREmit->Invalid()).IsInvalid(), "The invalid node has to be the first");
  IREmit->Invalid()->FoundLastUse = 1;

  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    // Spilling is local, so reset this per-block
    AnySpilled = false;
    BlockContextClobbers.fill(0);
    BlockContextAllClobbered = false;
    CleanCtxRematIDs.clear();
    CleanSRARematIDs.clear();
    PairedCtxNodes.clear();
    ClearAllPairWindows();

    auto BlockIROp = BlockHeader->CW<IR::IROp_CodeBlock>();

    if (BlockIROp->NumPinnedFPRs != NumPinnedFPRs) [[unlikely]] {
      UsePinnedFPRs(BlockIROp->NumPinnedFPRs);
    }

    // At the start of each block, all unreserved registers are available.
    CurrentBlockReservedRegs = HasHoisted ? Hoister.GetBlockReservedRegs(BlockIROp->ID) : 0ULL;
    Available = AllRegisters & ~CurrentBlockReservedRegs;

    // Backwards pass: analyze kill bits and SRA affinities
    {
      const OrderedNodeWrapper BeginWrap = BlockIROp->Begin;
      OrderedNodeWrapper CurWrap = BlockIROp->Last;

      // Track chained TiedSource-propagated SRA preferences separately so they are
      // never hoisted across GuestOpcode or potentially faulting / side-effecting ops.
      uint64_t ChainedPreferences = 0;
      // Track the most recent (closest in forward order) SRA load/store per register bit so we
      // avoid coalescing a multi-use SSA value into an SRA register that will immediately have
      // to be evicted before that value's last use.
      const uint32_t BlockBackStart = ++BackOpCounter;
      std::array<uint32_t, 64> SRALastTouchBackIdx {};
      std::array<Ref, 64> SRALastTouchNode {};
      // A guest register must not change before an earlier op that can fault, of the same guest instruction or another one. If that
      // faults, the signal handler sees the register, and the instruction may run again from its start. So the store of a guest register
      // can only be hoisted if the walk hasn't passed such an op since then. One bit for each register, see RegisterBits.
      uint64_t HoistableStores = 0;
      // PF and AF are like NZCV: they are written before an instruction stores its result.
      const uint64_t AlwaysHoistable =
        GetRegBit(PhysicalRegister(RegClass::GPRFixed, FirstFlagReg)) | GetRegBit(PhysicalRegister(RegClass::GPRFixed, FirstFlagReg + 1));
      Ref PoppedAddress = nullptr;
      // The first one after the current op, which was removed from the list.
      Ref NextInlineConstant = nullptr;

      for (;;) {
        Ref CodeNode = CurWrap.GetNode(ListBase);
        const OrderedNodeWrapper PrevWrap = CodeNode->Header.Previous;
        IROp_Header* IROp = CodeNode->Op(DataBase);

        const uint32_t Traits = OpTraits[IROp->Op];

        // Around half of all ops are one of these, and need little of what follows. None of them is the first op of a block, where this ends.
        if (Traits & (TRAIT_SRA | TRAIT_INLINE_CONSTANT | TRAIT_GUEST_OPCODE)) {
          if (Traits & TRAIT_SRA) {
            const uint32_t CurBackOp = ++BackOpCounter;
            // Record preferred registers for SRA. We also record the expected SSA Node
            // owning each register, used below. Since all registers are available,
            // RegToSSA is otherwise undefined so we can stash our temps there.
            const auto Reg = DecodeSRAReg(IROp, CodeNode);
            const uint64_t Bit = GetRegBit(Reg);
            const uint32_t RegBitIdx = static_cast<uint32_t>(std::countr_zero(Bit));
            ChainedPreferences &= ~Bit;

            // The forward pass needs the register as well. PreferredReg is free for it: neither a load nor a store gets a register by
            // preference. A load gets the one that it loads, and the one of a store is set when it's created.
            CodeNode->PreferredReg = Reg.Raw;

            // That is all for a load. It has no arguments, and it always gets the register that it loads.
            if (Traits & TRAIT_SRA_LOAD) {
              RegToSSA[Reg.Raw] = CodeNode;
              SRALastTouchBackIdx[RegBitIdx] = CurBackOp;
              SRALastTouchNode[RegBitIdx] = nullptr;
              CurWrap = PrevWrap;
              continue;
            }

            auto Arg = IROp->Args[0];
            const Ref Value = Arg.GetNode(ListBase);
            const uint32_t ValueID = Arg.ID().Value;
            // If Value remains live past a subsequent conflicting SRA access to Reg in this block,
            // coalescing Value into Reg guarantees an EvictSRAReg move before Value's last use.
            // When the conflict is immediate (within a few ops, where KillMove/MoveWindow can fold
            // StoreRegister into the consumer without extending dynamic-register pressure) or Value
            // already has another SRA preference, skip coalescing Value into Reg.
            const bool HasOtherPref = !PreferredReg(Value).IsInvalid() && PreferredReg(Value) != Reg;
            const bool SRAConflicts = Value->FoundLastUse && NodeLastUseBackIdx[ValueID] >= BlockBackStart &&
                                      SRALastTouchBackIdx[RegBitIdx] > NodeLastUseBackIdx[ValueID] && SRALastTouchNode[RegBitIdx] != Value &&
                                      (HasOtherPref || (CurBackOp - SRALastTouchBackIdx[RegBitIdx]) <= 4);
            if (!SRAConflicts) {
              Value->PreferredReg = Reg.Raw;
              RegToSSA[Reg.Raw] = Value;
            } else {
              if (Value->PreferredReg == Reg.Raw) {
                Value->PreferredReg = PhysicalRegister::Invalid().Raw;
              }
              RegToSSA[Reg.Raw] = nullptr;
            }
            SRALastTouchBackIdx[RegBitIdx] = CurBackOp;
            SRALastTouchNode[RegBitIdx] = SRAConflicts ? nullptr : Value;
            HoistableStores |= Bit;
            if (!Value->FoundLastUse) {
              Arg.SetKill();
              NodeLastUseBackIdx[ValueID] = CurBackOp;
            }
            IROp->Args[0] = Arg;
            Value->FoundLastUse = 1;
            CurWrap = PrevWrap;
            continue;
          }

          // Inline constants are data of the ops that use them, which don't need the list to find them. So nothing after this has to go
          // past them. They emit no code, cannot fault, and do not mark guest instruction boundaries, so keep ChainedPreferences intact.
          if (Traits & TRAIT_INLINE_CONSTANT) {
            UnlinkDirect(PrevWrap, CodeNode->Header.Next);
            NextInlineConstant = CodeNode;
          } else if (ChainedPreferences) {
            // TRAIT_GUEST_OPCODE marks a guest instruction boundary.
            ClearPreferences(ChainedPreferences);
            ChainedPreferences = 0;
          }
          CurWrap = PrevWrap;
          continue;
        }

        if ((Traits & TRAIT_ENDS_CHAINS) && ChainedPreferences) {
          ClearPreferences(ChainedPreferences);
          ChainedPreferences = 0;
        }

        // For a compare of two constants, the JIT looks at the op that follows. An inline constant there has to stay, so that it doesn't
        // see the one after that. Only the next one can be there, and the ops around that are still the same.
        if (IROp->Op == OP_SUBNZCV && NextInlineConstant && View.GetOp<IROp_Header>(IROp->Args[0])->Op == OP_INLINECONSTANT) [[unlikely]] {
          NextInlineConstant->Header.Previous.GetNode(ListBase)->append(ListBase, NextInlineConstant);
          NextInlineConstant = nullptr;
        }

        // Coalescing an SRA store is equivalent to hoisting the store,
        // implying write-after-write and read-after-write hazards. We can only
        // coalesce if there is no intervening load/store of the register and no
        // intervening op that can fault (and for chained TiedSource
        // preferences, no intervening GuestOpcode or faulting op).
        //
        // Reset PreferredReg if that is not the case, ensuring SRA correctness.
        PhysicalRegister ValidPref = PhysicalRegister::Invalid();
        if (auto Reg = PreferredReg(CodeNode); !Reg.IsInvalid()) {
          if (RegToSSA[Reg.Raw] != CodeNode || !(HoistableStores & GetRegBit(Reg))) {
            CodeNode->PreferredReg = PhysicalRegister::Invalid().Raw;
          } else {
            ValidPref = Reg;
            ChainedPreferences &= ~GetRegBit(Reg);
          }
        }

        // An op that can fault writes its result after the point where it faults.
        if (Traits & TRAIT_CAN_FAULT) {
          HoistableStores &= (Traits & TRAIT_WRITES_ARGUMENTS) ? AlwaysHoistable | GetWrittenArguments(IROp, &PoppedAddress) : AlwaysHoistable;
          if (IROp->Op == OP_VALIDATECODE) {
            // If the guest code has changed, what comes instead of it can read PF and AF.
            HoistableStores = 0;
          }
          if (ChainedPreferences) {
            ClearPreferences(ChainedPreferences);
            ChainedPreferences = 0;
          }
        }

        const uint32_t CurBackOp = ++BackOpCounter;
        const int NumArgs = Traits >> TRAIT_ARGS_SHIFT;
        for (int i = NumArgs - 1; i >= 0; --i) {
          MarkLastUse(View, &IROp->Args[i], CurBackOp);
        }

        // Propagate a valid SRA preference backward through a killed TiedSource
        // operand within the same guest instruction so destructive ARM64 ops
        // (e.g. VFCVTN2, VBFCVTN2, VInsElement, VAES*, VSha*) execute in place
        // without an extra register-to-register move.
        if ((Traits & TRAIT_PROPAGATES) && !ValidPref.IsInvalid()) [[unlikely]] {
          PropagateTiedPreference(View, IROp, NumArgs, ValidPref, ChainedPreferences);
        }

        if (CurWrap == BeginWrap) {
          break;
        }
        CurWrap = PrevWrap;
      }
    }

    // NextUses currently contains first use distances, the exact initialization
    // assumed by the forward pass. Do not reset it.

    // Last nontrivial instruction, for merging as we go.
    Ref LastNode = nullptr;
    // Its traits, or 0 if there is none.
    uint32_t LastTraits = 0;

    // For when an instruction was inserted after LastNode, or LastNode was merged.
    const auto ForgetLastNode = [&] {
      LastNode = nullptr;
      LastTraits = 0;
    };

    // Bind loop-invariant registers hoisted into preheaders for this block.
    if (CurrentBlockReservedRegs) {
      const auto Span = Hoister.GetBlockPinSpan(BlockIROp->ID);
      const auto* Entries = Hoister.GetPinnedEntries();
      for (uint32_t i = 0; i < Span.Count; ++i) {
        const auto& Entry = Entries[Span.Offset + i];
        RegToSSA[Entry.Reg.Raw] = Entry.Node;
      }
    }

    // Every op changes this, so it stays in a register. Only the slower paths that call something else copy it to Available and back.
    uint64_t FreeRegs = Available;
    const uint64_t BlockPrePinnedOut = HasHoisted ? Hoister.GetBlockPrePinnedOutMask(BlockIROp->ID) : 0ULL;
    bool InHoistedSuffix = false;
    // Packed per-block LazyAFP summary: [1:0]=First, [3:2]=Last, bit 4=AnyNeeds.
    uint8_t BlockAFP = 0;
    // Cached AnySpilled | HasSpillSlots so the hot loop avoids member loads per op.
    bool LocalSpilledOrSlots = HasSpillSlots;

    // Forward pass: Assign registers, spilling & optimizing as we go.
    for (OrderedNodeWrapper CurWrap = BlockIROp->Begin; !CurWrap.IsInvalid();) {
      Ref CodeNode = CurWrap.GetNode(ListBase);
      const OrderedNodeWrapper NextWrap = CodeNode->Header.Next;
      IROp_Header* IROp = CodeNode->Op(DataBase);
      const uint32_t Traits = OpTraits[IROp->Op];

      // These do not read or write registers, and must be skipped for merging.
      // Since we'd be doing this check anyway for merging, do the check now so
      // we can skip the rest of the logic too.
      // GuestOpcode marks a guest instruction boundary: keep LastNode for
      // cross-instruction merges (e.g. PushTwo/PopTwo/KillMove), but record
      // that LastNode is no longer in the same guest instruction.
      if (Traits & (TRAIT_GUEST_OPCODE | TRAIT_INLINE_CONSTANT)) {
        if (Traits & TRAIT_GUEST_OPCODE) {
          MarkGuestOpcodeBoundary();
        }
        CurWrap = NextWrap;
        continue;
      }

      if (BlockPrePinnedOut && !InHoistedSuffix && Hoister.IsHoistedNode(View.GetID(CodeNode).Value)) {
        InHoistedSuffix = true;
        LOGMAN_THROW_A_FMT((FreeRegs & BlockPrePinnedOut) == BlockPrePinnedOut, "Pre-pinned registers must be free at preheader hoisted "
                                                                                "suffix");
        FreeRegs &= ~BlockPrePinnedOut;
        CurrentBlockReservedRegs |= BlockPrePinnedOut;
        ForgetLastNode();
        ClearAllPairWindows();
      }

      const OrderedNodeWrapper PrevBeforeCodeNode = CodeNode->Header.Previous;
      PhysicalRegister SRAReg = PhysicalRegister::Invalid();

      // Static registers must be consistent at SRA load/store. Evict to ensure.
      if (Traits & TRAIT_SRA) {
        // The backwards pass put it there.
        SRAReg = PreferredReg(CodeNode);
        const uint64_t Bit = GetRegBit(SRAReg);

        if (Traits & TRAIT_SRA_LOAD) {
          if (!(FreeRegs & Bit)) {
            Ref Old = RegToSSA[SRAReg.Raw];
            if (Old != CodeNode) {
              EvictSRAReg(SRAReg, Old, CodeNode, BlockIROp, IROp, FreeRegs);
              ForgetLastNode();
              ObserveInsertedPostRAOps(PrevBeforeCodeNode, CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
              LocalSpilledOrSlots = AnySpilled | HasSpillSlots;
            }
          }
          LOGMAN_THROW_A_FMT(FreeRegs & Bit, "Nothing else can have the register of a load");
          FreeRegs &= ~Bit;
          RecordReg(CodeNode, SRAReg);
          UnlinkDirect(CodeNode->Header.Previous, NextWrap);
          CurWrap = NextWrap;
          continue;
        }

        // Fast path for non-spilling SRA stores (1 arg, pre-assigned/no dest, usually coalesced).
        if (!LocalSpilledOrSlots) [[likely]] {
          auto Arg = IROp->Args[0];
          const bool Kill = Arg.HasKill();
          Arg.ClearKill();
          const Ref Value = Arg.GetNode(ListBase);

          if (!(FreeRegs & Bit)) {
            Ref Old = RegToSSA[SRAReg.Raw];
            if (Old == Value) [[likely]] {
              LOGMAN_THROW_A_FMT(CurrentReg(Value) == SRAReg, "SRA coalesced source register mismatch");
              FreeRegs |= Bit & (0 - uint64_t(Kill));
              UnlinkDirect(CodeNode->Header.Previous, NextWrap);
              CurWrap = NextWrap;
              continue;
            }
            EvictSRAReg(SRAReg, Old, CodeNode, BlockIROp, IROp, FreeRegs);
            ForgetLastNode();
            ObserveInsertedPostRAOps(PrevBeforeCodeNode, CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
            LocalSpilledOrSlots = AnySpilled | HasSpillSlots;
          }

          const PhysicalRegister Reg = CurrentReg(Value);
          LOGMAN_THROW_A_FMT(Reg.IsInvalid() ? !IsValidArg(Arg) : IsInRegisterFile(Value, FreeRegs), "sources in file");
          FreeRegs |= GetRegBit(Reg) & (0 - uint64_t(Kill));
          IROp->Args[0] = Reg.IsInvalid() ? Arg : OrderedNodeWrapper::FromImmediate(Reg.Raw);
          if (Reg == SRAReg) {
            UnlinkDirect(CodeNode->Header.Previous, NextWrap);
          } else {
            Ref MergedNode = nullptr;
            const auto MergeRes = MayPostRAMerge(View, LastNode, LastTraits, CodeNode, IROp, Traits) ?
                                    TryPostRAMerge(LastNode, CodeNode, IROp, MergedNode) :
                                    AdjacentMergeResult::None;
            if (MergeRes == AdjacentMergeResult::KilledLastKeepCur) [[unlikely]] {
              if (MoveWindowCount != 0) {
                RemoveMoveWindowNode(LastNode);
              }
              LastNode->Unlink(ListBase);
              ForgetLastNode();
              if (MoveWindowCount != 0 || (Traits & TRAIT_MOVE)) [[unlikely]] {
                ObserveMoveWindowOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
              }
              if (HasActivePairWindow()) [[unlikely]] {
                ObservePostRAOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
              }
            } else {
              if (MoveWindowCount != 0 || (Traits & TRAIT_MOVE)) [[unlikely]] {
                ObserveMoveWindowOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
              }
              if (HasActivePairWindow()) [[unlikely]] {
                ObservePostRAOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
              }
              LastNode = CodeNode;
              LastTraits = Traits;
            }
          }
          CurWrap = NextWrap;
          continue;
        }
      }

      // Track per-block LazyAFP summary (only ~1% of ops carry an effect).
      uint8_t AFPEff = static_cast<uint8_t>((Traits >> TRAIT_LAZY_AFP_SHIFT) & TRAIT_LAZY_AFP_MASK);
      // Scalar-in-vector (OpSize == ElementSize) and SVE256 Vector_FToZS retain EnsureAFPActive().
      if (IROp->Op == IR::OP_VECTOR_FTOZS && (IROp->Size == IROp->ElementSize || IROp->Size == OpSize::i256Bit)) [[unlikely]] {
        AFPEff = FEXCore::ToUnderlying(CPU::LazyAFPAnalysis::Effect::Needs);
      }
      if (AFPEff != 0) [[unlikely]] {
        if ((BlockAFP & 3U) == 0) {
          BlockAFP |= AFPEff;
        }
        BlockAFP = static_cast<uint8_t>((BlockAFP & ~0x0CU) | (AFPEff << 2));
        if (AFPEff == FEXCore::ToUnderlying(CPU::LazyAFPAnalysis::Effect::Needs)) {
          BlockAFP |= 0x10U;
        }
      }

      const int NumArgs = Traits >> TRAIT_ARGS_SHIFT;

      if (LocalSpilledOrSlots) [[unlikely]] {
        const bool SpilledBefore = AnySpilled;
        if (Traits & TRAIT_SRA_STORE) {
          const uint64_t Bit = GetRegBit(SRAReg);
          if (!(FreeRegs & Bit)) {
            const Ref Node = GetStoredValue(View, IROp);
            Ref Old = RegToSSA[SRAReg.Raw];
            if (Old != Node) {
              EvictSRAReg(SRAReg, Old, CodeNode, BlockIROp, IROp, FreeRegs);
              ForgetLastNode();
            }
          }
        }
        if (SpilledBefore) {
          const PhysicalRegister DirectSRAReg = (Traits & TRAIT_SRA_STORE) ? SRAReg : PhysicalRegister::Invalid();
          if (FillSpilledSources(CodeNode, BlockIROp, IROp, NumArgs, FreeRegs, DirectSRAReg)) {
            ForgetLastNode();
          }
        }
        if (HasSpillSlots) {
          FreeKilledSpillSlots(IROp, NumArgs);
        }
      }

      // Coalesce CASPair outputs directly into SRA RAX:RDX when the host maps
      // RAX/RDX to an aligned even/odd register pair (e.g. x4:x5). This executes
      // caspal in place without copying OutLo/OutHi back to RAX:RDX, reusing the
      // dynamic regs previously assigned to OutLo/OutHi to save ExpectedLo/ExpectedHi
      // if they remain live after CASPair (e.g. for CmpPairZ).
      if (IROp->Op == OP_CASPAIR && HasPairedRAXRDX) [[unlikely]] {
        const PhysicalRegister FixedRAX {RegClass::GPRFixed, X86State::REG_RAX};
        const PhysicalRegister FixedRDX {RegClass::GPRFixed, X86State::REG_RDX};

        auto ArgExpLo = IROp->Args[IROp_CASPair::ExpectedLo_Index];
        auto ArgExpHi = IROp->Args[IROp_CASPair::ExpectedHi_Index];
        auto ArgDesLo = IROp->Args[IROp_CASPair::DesiredLo_Index];
        auto ArgDesHi = IROp->Args[IROp_CASPair::DesiredHi_Index];
        auto ArgAddr = IROp->Args[IROp_CASPair::Addr_Index];
        auto ArgOutLo = IROp->Args[IROp_CASPair::OutLo_Index];
        auto ArgOutHi = IROp->Args[IROp_CASPair::OutHi_Index];

        const bool KillExpLo = ArgExpLo.HasKill();
        const bool KillExpHi = ArgExpHi.HasKill();
        const bool KillDesLo = ArgDesLo.HasKill();
        const bool KillDesHi = ArgDesHi.HasKill();
        const bool KillAddr = ArgAddr.HasKill();
        const bool KillOutLo = ArgOutLo.HasKill();
        const bool KillOutHi = ArgOutHi.HasKill();

        ArgExpLo.ClearKill();
        ArgExpHi.ClearKill();
        ArgDesLo.ClearKill();
        ArgDesHi.ClearKill();
        ArgAddr.ClearKill();
        ArgOutLo.ClearKill();
        ArgOutHi.ClearKill();

        if (!KillOutLo && !KillOutHi && IsValidArg(ArgExpLo) && IsValidArg(ArgExpHi) && IsValidArg(ArgDesLo) && IsValidArg(ArgDesHi) &&
            IsValidArg(ArgAddr) && IsValidArg(ArgOutLo) && IsValidArg(ArgOutHi)) {
          const Ref ExpLo = ArgExpLo.GetNode(ListBase);
          const Ref ExpHi = ArgExpHi.GetNode(ListBase);
          const Ref DesLo = ArgDesLo.GetNode(ListBase);
          const Ref DesHi = ArgDesHi.GetNode(ListBase);
          const Ref Addr = ArgAddr.GetNode(ListBase);
          const Ref OutLo = ArgOutLo.GetNode(ListBase);
          const Ref OutHi = ArgOutHi.GetNode(ListBase);

          const auto OutLoOp = View.GetOp<IROp_Header>(OutLo)->Op;
          const auto OutHiOp = View.GetOp<IROp_Header>(OutHi)->Op;
          const PhysicalRegister OldOutLoReg = CurrentReg(OutLo);
          const PhysicalRegister OldOutHiReg = CurrentReg(OutHi);
          const PhysicalRegister DesLoReg = CurrentReg(DesLo);
          const PhysicalRegister DesHiReg = CurrentReg(DesHi);
          const PhysicalRegister AddrReg = CurrentReg(Addr);

          const bool OutIsAlloc =
            (OutLoOp == OP_ALLOCATEGPR || OutLoOp == OP_ALLOCATEGPRAFTER) && (OutHiOp == OP_ALLOCATEGPR || OutHiOp == OP_ALLOCATEGPRAFTER);
          const bool DistinctDynamicOuts =
            OldOutLoReg.AsRegClass() == RegClass::GPR && OldOutHiReg.AsRegClass() == RegClass::GPR && OldOutLoReg != OldOutHiReg;
          const bool NoInputAlias = DesLoReg != FixedRAX && DesLoReg != FixedRDX && DesHiReg != FixedRAX && DesHiReg != FixedRDX &&
                                    AddrReg != FixedRAX && AddrReg != FixedRDX && DesLoReg != OldOutLoReg && DesLoReg != OldOutHiReg &&
                                    DesHiReg != OldOutLoReg && DesHiReg != OldOutHiReg && AddrReg != OldOutLoReg && AddrReg != OldOutHiReg;

          if (OutIsAlloc && DistinctDynamicOuts && NoInputAlias && PreferredReg(OutLo) == FixedRAX && PreferredReg(OutHi) == FixedRDX &&
              CurrentReg(ExpLo) == FixedRAX && CurrentReg(ExpHi) == FixedRDX) {
            LOGMAN_THROW_A_FMT(IsInRegisterFile(ExpLo, FreeRegs) && IsInRegisterFile(ExpHi, FreeRegs) &&
                                 IsInRegisterFile(DesLo, FreeRegs) && IsInRegisterFile(DesHi, FreeRegs) &&
                                 IsInRegisterFile(Addr, FreeRegs) && IsInRegisterFile(OutLo, FreeRegs) && IsInRegisterFile(OutHi, FreeRegs),
                               "CASPair sources in file");

            if (!KillExpLo) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref CopyLo = IREmit->_Copy(OrderedNodeWrapper::FromImmediate(FixedRAX.Raw));
              CopyLo->Reg = OldOutLoReg.Raw;
              CopyLo->CurrentReg = OldOutLoReg.Raw;
              RemapReg(ExpLo, OldOutLoReg);
              ForgetLastNode();
            } else {
              FreeRegs |= GetRegBit(OldOutLoReg);
            }

            if (!KillExpHi) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref CopyHi = IREmit->_Copy(OrderedNodeWrapper::FromImmediate(FixedRDX.Raw));
              CopyHi->Reg = OldOutHiReg.Raw;
              CopyHi->CurrentReg = OldOutHiReg.Raw;
              RemapReg(ExpHi, OldOutHiReg);
              ForgetLastNode();
            } else {
              FreeRegs |= GetRegBit(OldOutHiReg);
            }

            RemapReg(OutLo, FixedRAX);
            RemapReg(OutHi, FixedRDX);

            FreeRegs |= GetRegBit(DesLoReg) & (0 - uint64_t(KillDesLo));
            FreeRegs |= GetRegBit(DesHiReg) & (0 - uint64_t(KillDesHi));
            FreeRegs |= GetRegBit(AddrReg) & (0 - uint64_t(KillAddr));

            IROp->Args[IROp_CASPair::ExpectedLo_Index] = OrderedNodeWrapper::FromImmediate(FixedRAX.Raw);
            IROp->Args[IROp_CASPair::ExpectedHi_Index] = OrderedNodeWrapper::FromImmediate(FixedRDX.Raw);
            IROp->Args[IROp_CASPair::DesiredLo_Index] = OrderedNodeWrapper::FromImmediate(DesLoReg.Raw);
            IROp->Args[IROp_CASPair::DesiredHi_Index] = OrderedNodeWrapper::FromImmediate(DesHiReg.Raw);
            IROp->Args[IROp_CASPair::Addr_Index] = OrderedNodeWrapper::FromImmediate(AddrReg.Raw);
            IROp->Args[IROp_CASPair::OutLo_Index] = OrderedNodeWrapper::FromImmediate(FixedRAX.Raw);
            IROp->Args[IROp_CASPair::OutHi_Index] = OrderedNodeWrapper::FromImmediate(FixedRDX.Raw);

            ObserveInsertedPostRAOps(PrevBeforeCodeNode, CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
            ClearMoveWindow();
            if (HasActivePairWindow()) [[unlikely]] {
              ObservePostRAOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
            }

            LastNode = CodeNode;
            LastTraits = Traits;
            CurWrap = NextWrap;
            continue;
          }
        }
      }

      uint64_t KilledRegs = 0;
      for (int s = 0; s < NumArgs; ++s) {
        auto Arg = IROp->Args[s];
        const bool Kill = Arg.HasKill();
        Arg.ClearKill();
        const Ref Value = Arg.GetNode(ListBase);

        // Inline constants and invalid arguments have no register and stay as they are.
        const PhysicalRegister Reg = CurrentReg(Value);
        LOGMAN_THROW_A_FMT(Reg.IsInvalid() ? !IsValidArg(Arg) : IsInRegisterFile(Value, FreeRegs), "sources in file");

        // Which arguments are the last use is hard to predict, so there is no branch for it.
        const uint64_t KillBit = GetRegBit(Reg) & (0 - uint64_t(Kill));
        FreeRegs |= KillBit;
        KilledRegs |= KillBit;

        IROp->Args[s] = Reg.IsInvalid() ? Arg : OrderedNodeWrapper::FromImmediate(Reg.Raw);
      }

      // Assign destinations.
      if (Traits & TRAIT_HAS_DEST) {
        if (PhysicalRegister(CodeNode).IsInvalid()) {
          // Prioritize preferred registers. Without one the bit is 0.
          PhysicalRegister Reg = PreferredReg(CodeNode);
          if (FreeRegs & GetRegBit(Reg)) {
            if (const auto Redirect = GetDestructiveTiedRedirect(IROp, NumArgs, Reg, FreeRegs); !Redirect.IsInvalid()) {
              Reg = Redirect;
            }
          } else {
            Reg = ChooseReg(IROp, Traits, FreeRegs);
          }

          if (!Reg.IsInvalid()) [[likely]] {
            FreeRegs &= ~GetRegBit(Reg);
            RecordReg(CodeNode, Reg);
          } else {
            Available = FreeRegs;
            SpillAndAssignReg(IROp, BlockIROp, CodeNode, IROp);
            FreeRegs = Available;
            LocalSpilledOrSlots = true;
            ForgetLastNode();
          }
        } else if (HasHoisted && Hoister.IsPrePinnedDef(View.GetID(CodeNode).Value)) {
          const PhysicalRegister Reg = PhysicalRegister(CodeNode);
          const uint64_t Bit = GetRegBit(Reg);
          LOGMAN_THROW_A_FMT(!(FreeRegs & Bit) && (CurrentBlockReservedRegs & Bit), "Pre-pinned register must be reserved at preheader "
                                                                                    "definition");
          RemapReg(CodeNode, Reg);
          ObserveInsertedPostRAOps(PrevBeforeCodeNode, CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
          ForgetLastNode();
          ClearAllPairWindows();
          CurWrap = NextWrap;
          continue;
        }
      }

      // Feed any ops inserted by EvictSRAReg / FillSpilledSources / SpillAndAssignReg into the
      // post-RA pairing windows in exact IR list order before handling CodeNode.
      if (LocalSpilledOrSlots) [[unlikely]] {
        ObserveInsertedPostRAOps(PrevBeforeCodeNode, CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
      }

      if ((Traits & TRAIT_MAYBE_TRIVIAL) && IsTrivial(CodeNode, IROp, SRAReg)) [[unlikely]] {
        // Delete instructions that only exist for RA
        UnlinkDirect(CodeNode->Header.Previous, NextWrap);
      } else {
        Ref MergedNode = nullptr;
        const auto MergeRes = MayPostRAMerge(View, LastNode, LastTraits, CodeNode, IROp, Traits) ?
                                TryPostRAMerge(LastNode, CodeNode, IROp, MergedNode) :
                                AdjacentMergeResult::None;
        switch (MergeRes) {
        case AdjacentMergeResult::ReplacedBoth:
          if (MoveWindowCount != 0) {
            ClearMoveWindow();
          }
          LastNode->Unlink(ListBase);
          ForgetLastNode();
          if (HasActivePairWindow()) [[unlikely]] {
            ObservePostRAOp(MergedNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
          }
          break;
        case AdjacentMergeResult::ReplacedCurOnly:
          ClearAllPairWindows();
          ForgetLastNode();
          break;
        case AdjacentMergeResult::KilledLastKeepCur:
          if (MoveWindowCount != 0) {
            RemoveMoveWindowNode(LastNode);
          }
          LastNode->Unlink(ListBase);
          ForgetLastNode();
          if (MoveWindowCount != 0 || (Traits & TRAIT_MOVE)) [[unlikely]] {
            ObserveMoveWindowOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, /*AllowKill=*/true, KilledRegs);
          }
          if (HasActivePairWindow() || (Traits & TRAIT_PAIR_CANDIDATE)) [[unlikely]] {
            ObservePostRAOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits);
          }
          break;
        case AdjacentMergeResult::None:
          if (MoveWindowCount != 0 || (Traits & TRAIT_MOVE)) [[unlikely]] {
            ObserveMoveWindowOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits, /*AllowKill=*/true, KilledRegs);
          }
          if (HasActivePairWindow() || (Traits & TRAIT_PAIR_CANDIDATE)) [[unlikely]] {
            if (ObservePostRAOp(CodeNode, BlockIROp, ListBase, DataBase, LastNode, LastTraits)) {
              break;
            }
          }
          LastNode = CodeNode;
          LastTraits = Traits;
          break;
        }
      }

      CurWrap = NextWrap;
    }

    BlockIROp->LazyAFPEffect = static_cast<uint8_t>(CPU::LazyAFPAnalysis::PopulatedBit | (BlockAFP & 0x0FU));
    AnyLazyAFPNeeds |= (BlockAFP & 0x10U) != 0;

    if (AnySpilled) {
      LOGMAN_THROW_A_FMT(SourceIndex == 0, "Consistent source count in block");
      for (uint32_t Slot : ActiveSpillSlots) {
        if (SpillSlotInUse[Slot]) {
          SpillSlotInUse[Slot] = 0;
          FreeSpillSlots[SpillSlotPool[Slot]].PushBack(Slot);
        }
      }
      ActiveSpillSlots.clear();
    }
  }

  if (HasSpillSlots) [[unlikely]] {
    SpillSlotPool.clear();
    SpillSlotInUse.clear();
    ActiveSpillSlots.clear();
    for (auto& Queue : FreeSpillSlots) {
      Queue.Clear();
    }
  }

  IR->GetHeader()->HasLazyAFPOps = AnyLazyAFPNeeds;
  IR->GetHeader()->PostRA = true;
}

void SetRegisterAllocationPassGenerationForTest(RegisterAllocationPass* Pass, uint32_t SpillSlotsGenVal);
void SetRegisterAllocationPassGenerationForTest(RegisterAllocationPass* Pass, uint32_t SpillSlotsGenVal) {
  static_cast<ConstrainedRAPass*>(Pass)->SetSpillSlotsGenerationForTest(SpillSlotsGenVal);
}

fextl::unique_ptr<IR::Pass> CreateRegisterAllocationPass(const CPUIDEmu* CPUID, bool SlowVectorPairLoads, bool EnableLICM, bool SupportsSVE256) {
  return fextl::make_unique<ConstrainedRAPass>(CPUID, SlowVectorPairLoads, EnableLICM, SupportsSVE256);
}
} // namespace FEXCore::IR
