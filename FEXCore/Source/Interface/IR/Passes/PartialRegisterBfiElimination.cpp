// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Eliminates redundant partial-register Bfi/Bfe chains using demanded-bits analysis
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
#include <cstring>

namespace FEXCore::IR {

namespace {

constexpr size_t MaxSRAGPRs = 16;

constexpr uint64_t SizeMask(OpSize Size) {
  switch (Size) {
  case OpSize::i8Bit: return 0xFFULL;
  case OpSize::i16Bit: return 0xFFFFULL;
  case OpSize::i32Bit: return 0xFFFFFFFFULL;
  case OpSize::i64Bit: return ~0ULL;
  default: return ~0ULL;
  }
}

constexpr uint64_t FieldMask(uint8_t Width, uint8_t Lsb) {
  if (Width == 0 || Lsb >= 64) {
    return 0ULL;
  }
  const uint64_t Base = (Width >= 64) ? ~0ULL : ((1ULL << Width) - 1ULL);
  return Base << Lsb;
}

constexpr uint64_t LowBitsClosure(uint64_t Mask) {
  if (Mask == 0) {
    return 0ULL;
  }
  const unsigned Msb = 63U - static_cast<unsigned>(std::countl_zero(Mask));
  return (Msb == 63U) ? ~0ULL : ((1ULL << (Msb + 1U)) - 1ULL);
}

bool IsValidBfi(const IROp_Header* Op) {
  if (Op->Op != OP_BFI) {
    return false;
  }
  if (Op->Size != OpSize::i32Bit && Op->Size != OpSize::i64Bit) {
    return false;
  }
  const auto* Bfi = Op->C<IROp_Bfi>();
  const unsigned SizeBits = IR::OpSizeAsBits(Op->Size);
  return Bfi->Width > 0 && static_cast<unsigned>(Bfi->lsb) + Bfi->Width <= SizeBits;
}

uint64_t BfiModifiedMask(const IROp_Header* Op) {
  const auto* Bfi = Op->C<IROp_Bfi>();
  // A 32-bit Bfi also zeroes bits [63:32] relative to Dest on ARM64.
  return FieldMask(Bfi->Width, Bfi->lsb) | ~SizeMask(Op->Size);
}

bool IsGPRNode(const IROp_Header* Op) {
  if (!Op || Op->Op == OP_INLINECONSTANT || Op->Op == OP_INLINEENTRYPOINTOFFSET) {
    return false;
  }
  const RegClass Class = IR::GetRegClass(Op->Op);
  if (Class == RegClass::GPR || Class == RegClass::GPRFixed) {
    return true;
  }
  if (Class == RegClass::Complex) {
    switch (Op->Op) {
    case OP_LOADREGISTER: {
      const auto C = Op->C<IROp_LoadRegister>()->Class;
      return C == RegClass::GPR || C == RegClass::GPRFixed;
    }
    case OP_LOADMEM:
    case OP_LOADMEMTSO: return Op->C<IROp_LoadMem>()->Class == RegClass::GPR;
    case OP_LOADCONTEXT: return Op->C<IROp_LoadContext>()->Class == RegClass::GPR;
    case OP_LOADCONTEXTINDEXED: return Op->C<IROp_LoadContextIndexed>()->Class == RegClass::GPR;
    case OP_FILLREGISTER: return Op->C<IROp_FillRegister>()->Class == RegClass::GPR;
    default: return false;
    }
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

// Strict positive whitelist of ops guaranteed not to fault, exit the block,
// mark a GuestOpcode exception boundary, or implicitly observe fixed guest GPRs.
constexpr bool IsNonBarrierOp(IROps Op) {
  switch (Op) {
  case OP_BEGINBLOCK:
  case OP_ENDBLOCK:
  case OP_INLINECONSTANT:
  case OP_INLINEENTRYPOINTOFFSET:
  case OP_CONSTANT:
  case OP_ENTRYPOINTOFFSET:
  case OP_PATCHABLEGUESTDATA:
  case OP_PATCHABLEGUESTRIP:
  case OP_PATCHABLEGUESTCRC:
  case OP_LOADREGISTER:
  case OP_STOREREGISTER:
  case OP_LOADPF:
  case OP_LOADAF:
  case OP_LOADDF:
  case OP_LOADNZCV:
  case OP_LOADNZCVONLY:
  case OP_STOREPF:
  case OP_STOREAF:
  case OP_STORENZCV:
  case OP_STOREAPFLG:
  case OP_INVALIDATEFLAGS:
  case OP_COPY:
  case OP_NEG:
  case OP_NOT:
  case OP_POPCOUNT:
  case OP_FINDLSB:
  case OP_FINDMSB:
  case OP_FINDTRAILINGZEROES:
  case OP_COUNTLEADINGZEROES:
  case OP_REV:
  case OP_RBIT:
  case OP_ADD:
  case OP_ADC:
  case OP_SBB:
  case OP_ADDSHIFT:
  case OP_ADDWITHFLAGS:
  case OP_ADDNZCV:
  case OP_SETSMALLNZV:
  case OP_CARRYINVERT:
  case OP_AXFLAG:
  case OP_PARITY:
  case OP_RMIFNZCV:
  case OP_CONDADDNZCV:
  case OP_CONDSUBNZCV:
  case OP_ADCWITHFLAGS:
  case OP_ADCZERO:
  case OP_ADCZEROWITHFLAGS:
  case OP_SBBWITHFLAGS:
  case OP_ADCNZCV:
  case OP_SBBNZCV:
  case OP_SUB:
  case OP_SUBSHIFT:
  case OP_SUBWITHFLAGS:
  case OP_CMPPAIRZ:
  case OP_SUBNZCV:
  case OP_SUBSHIFTNZCV:
  case OP_SUBEXTNZCV:
  case OP_OR:
  case OP_ORLSHL:
  case OP_ORLSHR:
  case OP_ORNROR:
  case OP_XOR:
  case OP_XORSHIFT:
  case OP_XORNSHIFT:
  case OP_AND:
  case OP_ANDSHIFT:
  case OP_ANDWITHFLAGS:
  case OP_ANDN:
  case OP_ANDNWITHFLAGS:
  case OP_TESTNZ:
  case OP_TESTZ:
  case OP_LSHL:
  case OP_LSHR:
  case OP_ASHR:
  case OP_SHIFTFLAGS:
  case OP_ROTATEFLAGS:
  case OP_ROR:
  case OP_MUL:
  case OP_UMUL:
  case OP_UMULL:
  case OP_SMULL:
  case OP_MULADD:
  case OP_MULSUB:
  case OP_SMULADDL:
  case OP_SMULSUBL:
  case OP_UMULADDL:
  case OP_UMULSUBL:
  case OP_MULH:
  case OP_UMULH:
  case OP_BFI:
  case OP_BFXIL:
  case OP_BFE:
  case OP_SBFE:
  case OP_NZCVSELECT:
  case OP_NZCVSELECTINCREMENT:
  case OP_SELECT:
  case OP_SMIN:
  case OP_SMAX:
  case OP_UMIN:
  case OP_UMAX:
  case OP_ABS:
  case OP_MASKGENERATEFROMBITWIDTH:
  case OP_EXTR:
  case OP_PDEP:
  case OP_PEXT:
  case OP_CRC32:
  case OP_VCASTFROMGPR:
  case OP_VINSGPR:
  case OP_VDUPFROMGPR:
  case OP_VLOADTWOGPRS:
  case OP_VEXTRACTTOGPR:
  case OP_FLOAT_FROMGPR_S:
  case OP_FLOAT_TOGPR_ZS:
  case OP_VSTOFGPRINSERT:
  case OP_VECTORIMM:
  case OP_LOADNAMEDVECTORCONSTANT:
  case OP_LOADNAMEDVECTORINDEXEDCONSTANT:
  case OP_PCLMUL:
  case OP_VAESIMC:
  case OP_VAESENC:
  case OP_VAESENCLAST:
  case OP_VAESDEC:
  case OP_VAESDECLAST:
  case OP_VAESKEYGENASSIST:
  case OP_VSHA1H:
  case OP_VSHA1C:
  case OP_VSHA1M:
  case OP_VSHA1P:
  case OP_VSHA1SU0:
  case OP_VSHA1SU1:
  case OP_VSHA256H:
  case OP_VSHA256H2:
  case OP_VSHA256U0:
  case OP_VSHA256U1:
  case OP_VMOV:
  case OP_VNEG:
  case OP_VABS:
  case OP_VADD:
  case OP_VSUB:
  case OP_VMUL:
  case OP_VMLA:
  case OP_VMLS:
  case OP_VADDP:
  case OP_VAND:
  case OP_VOR:
  case OP_VXOR:
  case OP_VANDN:
  case OP_VORN:
  case OP_VNOT:
  case OP_VANDIMM:
  case OP_VEOR3:
  case OP_VBCAX:
  case OP_VBSL:
  case OP_VBLENDMASK:
  case OP_VUMIN:
  case OP_VUMAX:
  case OP_VSMIN:
  case OP_VSMAX:
  case OP_VUQADD:
  case OP_VUQSUB:
  case OP_VSQADD:
  case OP_VSQSUB:
  case OP_VCMPEQ:
  case OP_VCMPEQZ:
  case OP_VCMPGT:
  case OP_VCMPGTZ:
  case OP_VCMPLTZ:
  case OP_VUCMPGT:
  case OP_VCMPTST:
  case OP_VZIP:
  case OP_VZIP2:
  case OP_VUNZIP:
  case OP_VUNZIP2:
  case OP_VTRN:
  case OP_VTRN2:
  case OP_VEXTR:
  case OP_VREV32:
  case OP_VREV64:
  case OP_VDUPELEMENT:
  case OP_VINSELEMENT:
  case OP_VTBL1:
  case OP_VTBL2:
  case OP_VTBX1:
  case OP_VSHLI:
  case OP_VUSHRI:
  case OP_VSSHRI:
  case OP_VUSHRNI:
  case OP_VUSHRNI2:
  case OP_VSXTL:
  case OP_VSXTL2:
  case OP_VUXTL:
  case OP_VUXTL2:
  case OP_VSSHLL:
  case OP_VSSHLL2:
  case OP_VFADD:
  case OP_VFSUB:
  case OP_VFMUL:
  case OP_VFDIV:
  case OP_VFMLA:
  case OP_VFMLS:
  case OP_VFNMLA:
  case OP_VFNMLS:
  case OP_VFABS:
  case OP_VFNEG:
  case OP_VFSQRT:
  case OP_VFMIN:
  case OP_VFMAX:
  case OP_APFLGFROMCOMPARE: return true;
  default: return false;
  }
}

// Strict positive whitelist of ops guaranteed never to modify guest SRA GPRs when execution
// continues past them (used ONLY for forward RegKnownZero tracking; faulting ops remain
// TRAIT_BARRIER for backward DemandedReg and ActiveStore dead-store elimination).
constexpr bool IsSRAPreservingForKnownZero(IROps Op) {
  if (IsNonBarrierOp(Op)) {
    return true;
  }
  switch (Op) {
  case OP_LOADMEM:
  case OP_LOADMEMTSO:
  case OP_LOADMEMSIGNED:
  case OP_LOADMEMPAIR:
  case OP_STOREMEM:
  case OP_STOREMEMTSO:
  case OP_STOREMEMPAIR:
  case OP_VBROADCASTFROMMEM:
  case OP_VLOADVECTOREXTEND:
  case OP_VLOADNONTEMPORAL:
  case OP_VSTORENONTEMPORAL:
  case OP_VSTORENONTEMPORALPAIR:
  case OP_LOADCONTEXT:
  case OP_LOADCONTEXTPAIR:
  case OP_STORECONTEXT:
  case OP_STORECONTEXTPAIR:
  case OP_PREFETCH:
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
  case OP_SETROUNDINGMODE:
  case OP_PUSHROUNDINGMODE:
  case OP_POPROUNDINGMODE:
  case OP_JUMP:
  case OP_CONDJUMP:
  case OP_SWITCHJUMP: return true;
  default: return false;
  }
}

// What FindWork asks about every op, so that it only has to look closer at a few.
enum OpTrait : uint16_t {
  // Ends the region in which writes of static registers can go away.
  TRAIT_BARRIER = 1U << 0,
  // Has to stay even if nothing uses the result, with its operands.
  TRAIT_SIDE_EFFECTS = 1U << 1,
  // Can go away if nothing uses the result.
  TRAIT_PURE = 1U << 2,
  // Loads a static register (OP_LOADREGISTER).
  TRAIT_SRA_LOAD = 1U << 3,
  // Stores a static register (OP_STOREREGISTER).
  TRAIT_SRA_STORE = 1U << 4,
  // The rewrite patterns start at these ops, or at the store of a Bfi.
  TRAIT_PATTERN = 1U << 5,
  // ComputeArgDemand has a case for it. For all others, every bit of the operands counts as needed.
  TRAIT_DEMAND = 1U << 6,
  // FindWork may read Needed[ID] for this op (produces a dest value).
  TRAIT_NEEDS_ID = 1U << 7,
  // Bits [11:8]: IR::GetRAArgs(Op).
  TRAIT_ARGS_SHIFT = 8U,
  TRAIT_ARGS_MASK = 15U << 8U,
  // Zero-arg non-barrier, non-pure, non-pattern, non-SRA op (complete no-op in FindWork).
  TRAIT_SKIP = 1U << 12,
  // Zero-arg barrier, non-pure, non-pattern, non-SRA op (only resets Overwritten in FindWork).
  TRAIT_BARRIER_ONLY = 1U << 13,
  // May clobber SRA GPRs for forward KnownZero tracking (inverse of IsSRAPreservingForKnownZero).
  TRAIT_KZ_CLOBBER = 1U << 14,
};

constexpr auto OpTraits = [] {
  std::array<uint16_t, OP_LAST + 1> Ret {};
  for (size_t Op = 0; Op < Ret.size(); ++Op) {
    if (IR::IRRAArgs[Op] > (TRAIT_ARGS_MASK >> TRAIT_ARGS_SHIFT)) {
      std::abort();
    }
    uint16_t T = static_cast<uint16_t>(IR::IRRAArgs[Op] << TRAIT_ARGS_SHIFT);
    if (!IsNonBarrierOp(IROps(Op))) {
      T |= TRAIT_BARRIER;
    }
    if (!IsSRAPreservingForKnownZero(IROps(Op))) {
      T |= TRAIT_KZ_CLOBBER;
    }
    if (IR::HasSideEffects_[Op] || IR::KeepUnused_[Op]) {
      T |= TRAIT_SIDE_EFFECTS;
    } else if (IR::IRDest[Op] && Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET) {
      T |= TRAIT_PURE;
    }
    if (IR::IRDest[Op] && Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET && Op != OP_STOREREGISTER) {
      T |= TRAIT_NEEDS_ID;
    }
    Ret[Op] = T;
  }
  Ret[OP_LOADREGISTER] |= TRAIT_SRA_LOAD;
  Ret[OP_STOREREGISTER] |= TRAIT_SRA_STORE;
  for (auto Op : {OP_BFI, OP_BFXIL, OP_BFE, OP_SBFE, OP_AND}) {
    Ret[Op] |= TRAIT_PATTERN;
  }
  for (auto Op : {OP_COPY,
                  OP_BFE,
                  OP_SBFE,
                  OP_BFI,
                  OP_BFXIL,
                  OP_AND,
                  OP_OR,
                  OP_ANDN,
                  OP_XOR,
                  OP_NOT,
                  OP_ADD,
                  OP_SUB,
                  OP_ADC,
                  OP_SBB,
                  OP_ADCZERO,
                  OP_MUL,
                  OP_UMUL,
                  OP_MULADD,
                  OP_MULSUB,
                  OP_NEG,
                  OP_ADDSHIFT,
                  OP_SUBSHIFT,
                  OP_ANDSHIFT,
                  OP_XORSHIFT,
                  OP_XORNSHIFT,
                  OP_ORLSHL,
                  OP_ORLSHR,
                  OP_LSHL,
                  OP_LSHR,
                  OP_ASHR,
                  OP_ROR,
                  OP_EXTR,
                  OP_SHIFTFLAGS,
                  OP_UMULL,
                  OP_SMULL,
                  OP_SMULADDL,
                  OP_SMULSUBL,
                  OP_UMULADDL,
                  OP_UMULSUBL,
                  OP_VCASTFROMGPR,
                  OP_VINSGPR,
                  OP_VDUPFROMGPR,
                  OP_CRC32,
                  OP_FLOAT_FROMGPR_S,
                  OP_VSTOFGPRINSERT,
                  OP_STOREPF,
                  OP_STOREAF,
                  OP_CONDJUMP,
                  OP_SWITCHJUMP,
                  OP_STORECONTEXT,
                  OP_NZCVSELECT,
                  OP_NZCVSELECTINCREMENT,
                  OP_SELECT,
                  OP_PARITY,
                  OP_ADDNZCV,
                  OP_SUBNZCV,
                  OP_SUBSHIFTNZCV,
                  OP_SUBEXTNZCV,
                  OP_ADCNZCV,
                  OP_SBBNZCV,
                  OP_CONDADDNZCV,
                  OP_CONDSUBNZCV,
                  OP_CMPPAIRZ,
                  OP_TESTNZ,
                  OP_TESTZ,
                  OP_SETSMALLNZV,
                  OP_ADDWITHFLAGS,
                  OP_SUBWITHFLAGS,
                  OP_ADCWITHFLAGS,
                  OP_SBBWITHFLAGS,
                  OP_ADCZEROWITHFLAGS,
                  OP_ANDWITHFLAGS,
                  OP_ANDNWITHFLAGS,
                  OP_POPCOUNT,
                  OP_COUNTLEADINGZEROES,
                  OP_FINDTRAILINGZEROES,
                  OP_FINDLSB,
                  OP_FINDMSB,
                  OP_REV,
                  OP_RBIT,
                  OP_ABS,
                  OP_SMIN,
                  OP_SMAX,
                  OP_UMIN,
                  OP_UMAX,
                  OP_MULH,
                  OP_UMULH,
                  OP_PDEP,
                  OP_PEXT,
                  OP_ORNROR,
                  OP_MASKGENERATEFROMBITWIDTH,
                  OP_LOADMEM,
                  OP_LOADMEMTSO,
                  OP_LOADMEMSIGNED,
                  OP_STOREMEM,
                  OP_STOREMEMTSO}) {
    Ret[Op] |= TRAIT_DEMAND;
  }
  for (size_t Op = 0; Op < Ret.size(); ++Op) {
    const uint16_t T = Ret[Op];
    const uint32_t NumArgs = (T & TRAIT_ARGS_MASK) >> TRAIT_ARGS_SHIFT;
    if (NumArgs == 0 && !(T & (TRAIT_PURE | TRAIT_PATTERN | TRAIT_SRA_LOAD | TRAIT_SRA_STORE))) {
      if (T & TRAIT_BARRIER) {
        Ret[Op] |= TRAIT_BARRIER_ONLY;
      } else {
        Ret[Op] |= TRAIT_SKIP;
      }
    }
  }
  return Ret;
}();

bool GetShiftOpInfo(const IROp_Header* Op, ShiftType& OutShift, uint8_t& OutAmt) {
  switch (Op->Op) {
  case OP_ADDSHIFT: {
    const auto* S = Op->C<IROp_AddShift>();
    OutShift = S->Shift;
    OutAmt = S->ShiftAmount;
    return true;
  }
  case OP_SUBSHIFT: {
    const auto* S = Op->C<IROp_SubShift>();
    OutShift = S->Shift;
    OutAmt = S->ShiftAmount;
    return true;
  }
  case OP_ANDSHIFT: {
    const auto* S = Op->C<IROp_AndShift>();
    OutShift = S->Shift;
    OutAmt = S->ShiftAmount;
    return true;
  }
  case OP_XORSHIFT: {
    const auto* S = Op->C<IROp_XorShift>();
    OutShift = S->Shift;
    OutAmt = S->ShiftAmount;
    return true;
  }
  case OP_XORNSHIFT: {
    const auto* S = Op->C<IROp_XornShift>();
    OutShift = S->Shift;
    OutAmt = S->ShiftAmount;
    return true;
  }
  default: return false;
  }
}

void SetShiftOpInfo(IROp_Header* Op, ShiftType NewShift, uint8_t NewAmt) {
  switch (Op->Op) {
  case OP_ADDSHIFT: {
    auto* S = Op->CW<IROp_AddShift>();
    S->Shift = NewShift;
    S->ShiftAmount = NewAmt;
    break;
  }
  case OP_SUBSHIFT: {
    auto* S = Op->CW<IROp_SubShift>();
    S->Shift = NewShift;
    S->ShiftAmount = NewAmt;
    break;
  }
  case OP_ANDSHIFT: {
    auto* S = Op->CW<IROp_AndShift>();
    S->Shift = NewShift;
    S->ShiftAmount = NewAmt;
    break;
  }
  case OP_XORSHIFT: {
    auto* S = Op->CW<IROp_XorShift>();
    S->Shift = NewShift;
    S->ShiftAmount = NewAmt;
    break;
  }
  case OP_XORNSHIFT: {
    auto* S = Op->CW<IROp_XornShift>();
    S->Shift = NewShift;
    S->ShiftAmount = NewAmt;
    break;
  }
  default: break;
  }
}

bool TryGetConstValue(const IRListView& CurrentIR, OrderedNodeWrapper Arg, uint64_t& OutVal) {
  if (Arg.IsInvalid() || Arg.IsImmediate()) {
    return false;
  }
  const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
  if (H->Op == OP_INLINECONSTANT) {
    OutVal = H->C<IROp_InlineConstant>()->Constant;
    return true;
  }
  if (H->Op == OP_CONSTANT) {
    OutVal = H->C<IROp_Constant>()->Constant;
    return true;
  }
  return false;
}

bool TryGetInlineConst(const IRListView& CurrentIR, OrderedNodeWrapper Arg, uint64_t& OutVal) {
  if (Arg.IsInvalid() || Arg.IsImmediate()) {
    return false;
  }
  const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
  if (H->Op == OP_INLINECONSTANT) {
    OutVal = H->C<IROp_InlineConstant>()->Constant;
    return true;
  }
  return false;
}

bool IsValidBfxil(const IROp_Header* Op) {
  if (Op->Op != OP_BFXIL) {
    return false;
  }
  if (Op->Size != OpSize::i32Bit && Op->Size != OpSize::i64Bit) {
    return false;
  }
  const auto* Bfx = Op->C<IROp_Bfxil>();
  const unsigned SizeBits = IR::OpSizeAsBits(Op->Size);
  return Bfx->Width > 0 && static_cast<unsigned>(Bfx->lsb) + Bfx->Width <= SizeBits;
}

uint64_t BfxilModifiedMask(const IROp_Header* Op) {
  const auto* Bfx = Op->C<IROp_Bfxil>();
  // A 32-bit Bfxil also zeroes bits [63:32] relative to Dest on ARM64.
  return FieldMask(Bfx->Width, 0) | ~SizeMask(Op->Size);
}

// Compute a sound bitmask of bits provably 0 in the 64-bit host GPR output of Op.
// Every case matches the exact ARM64 JIT emission in FEXCore/Source/Interface/Core/JIT/.
template<typename GetArgKZFn>
uint64_t ComputeKnownZero(const IRListView& CurrentIR, const IROp_Header* Op, GetArgKZFn&& GetArgKZ) {
  switch (Op->Op) {
  case OP_CONSTANT: return ~Op->C<IROp_Constant>()->Constant;
  case OP_INLINECONSTANT: return ~Op->C<IROp_InlineConstant>()->Constant;
  case OP_ENTRYPOINTOFFSET: return (Op->Size == OpSize::i32Bit) ? ~0xFFFFFFFFULL : 0ULL;

  case OP_LOADMEM:
    if (Op->C<IROp_LoadMem>()->Class == RegClass::GPR) {
      return ~SizeMask(Op->Size);
    }
    return 0ULL;

  case OP_LOADMEMTSO:
    if (Op->C<IROp_LoadMemTSO>()->Class == RegClass::GPR) {
      return ~SizeMask(Op->Size);
    }
    return 0ULL;

  case OP_LOADMEMSIGNED: return (Op->Size == OpSize::i32Bit) ? ~0xFFFFFFFFULL : 0ULL;

  case OP_LOADCONTEXT:
    if (Op->C<IROp_LoadContext>()->Class == RegClass::GPR) {
      return ~SizeMask(Op->Size);
    }
    return 0ULL;

  case OP_VEXTRACTTOGPR: return ~SizeMask(Op->Size);

  case OP_COPY: return GetArgKZ(Op->Args[0]);

  case OP_BFE: {
    const auto* Bfe = Op->C<IROp_Bfe>();
    const unsigned MaxBits = (Op->Size == OpSize::i64Bit) ? 64U : 32U;
    if (Bfe->Width == 0 || static_cast<unsigned>(Bfe->lsb) + Bfe->Width > MaxBits) {
      return 0ULL;
    }
    const uint64_t LowMask = FieldMask(Bfe->Width, 0);
    return (~LowMask) | ((GetArgKZ(Bfe->Src) >> Bfe->lsb) & LowMask);
  }

  case OP_SBFE: {
    const auto* Sbfe = Op->C<IROp_Sbfe>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    if (Sbfe->Width == 0 || static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width > EmitBits) {
      return 0ULL;
    }
    const uint64_t LowMask = FieldMask(Sbfe->Width, 0);
    const uint64_t SrcKZ = GetArgKZ(Sbfe->Src);
    const uint64_t LowKZ = (SrcKZ >> Sbfe->lsb) & LowMask;
    const bool SignBitZero = (SrcKZ & (1ULL << (Sbfe->lsb + Sbfe->Width - 1))) != 0ULL;
    return (SignBitZero ? ~LowMask : ~SizeMask(EmitSize)) | LowKZ;
  }

  case OP_BFI: {
    if (!IsValidBfi(Op)) {
      return 0ULL;
    }
    const auto* Bfi = Op->C<IROp_Bfi>();
    const uint64_t EmitMask = SizeMask(Op->Size);
    const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
    return (~EmitMask) | (GetArgKZ(Bfi->Dest) & EmitMask & ~FM) | ((GetArgKZ(Bfi->Src) << Bfi->lsb) & FM);
  }

  case OP_BFXIL: {
    if (!IsValidBfxil(Op)) {
      return 0ULL;
    }
    const auto* Bfx = Op->C<IROp_Bfxil>();
    const uint64_t EmitMask = SizeMask(Op->Size);
    const uint64_t LowMask = FieldMask(Bfx->Width, 0);
    return (~EmitMask) | (GetArgKZ(Bfx->Dest) & EmitMask & ~LowMask) | ((GetArgKZ(Bfx->Src) >> Bfx->lsb) & LowMask);
  }

  case OP_AND: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    return (~EmitMask) | GetArgKZ(Op->Args[0]) | GetArgKZ(Op->Args[1]);
  }

  case OP_ANDWITHFLAGS: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    if (Op->Size < OpSize::i32Bit) {
      // Narrow register-register AndWithFlags lowers to a 64-bit mov if RA assigns Src1 == Src2,
      // preserving [63:32]. Inline-constant AndWithFlags always emits 32-bit `and w`.
      uint64_t C = 0;
      if (TryGetInlineConst(CurrentIR, Op->Args[1], C)) {
        return (~0xFFFFFFFFULL) | GetArgKZ(Op->Args[0]) | ~C;
      }
      return GetArgKZ(Op->Args[0]) | GetArgKZ(Op->Args[1]);
    }
    return (~EmitMask) | GetArgKZ(Op->Args[0]) | GetArgKZ(Op->Args[1]);
  }

  case OP_ANDN:
  case OP_ANDNWITHFLAGS: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    uint64_t C = 0;
    const uint64_t ClearedBySrc2 = TryGetConstValue(CurrentIR, Op->Args[1], C) ? C : 0ULL;
    return (~EmitMask) | GetArgKZ(Op->Args[0]) | ClearedBySrc2;
  }

  case OP_OR: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    return (~EmitMask) | (GetArgKZ(Op->Args[0]) & GetArgKZ(Op->Args[1]));
  }

  case OP_XOR: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    if (!Op->Args[0].IsInvalid() && Op->Args[0] == Op->Args[1]) {
      return ~0ULL;
    }
    return (~EmitMask) | (GetArgKZ(Op->Args[0]) & GetArgKZ(Op->Args[1]));
  }

  case OP_ORLSHL: {
    const auto* OrSh = Op->C<IROp_Orlshl>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    if (OrSh->BitShift < EmitBits) {
      const uint64_t ShiftedKZ = (GetArgKZ(OrSh->Src2) << OrSh->BitShift) | FieldMask(OrSh->BitShift, 0);
      return (~EmitMask) | (GetArgKZ(OrSh->Src1) & ShiftedKZ);
    }
    return ~EmitMask;
  }

  case OP_ORLSHR: {
    const auto* OrSh = Op->C<IROp_Orlshr>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    uint64_t C = 0;
    if (TryGetInlineConst(CurrentIR, OrSh->Src2, C)) {
      const uint64_t ShiftedVal = (OrSh->BitShift < 64) ? (C >> OrSh->BitShift) : 0ULL;
      return (~EmitMask) | (GetArgKZ(OrSh->Src1) & ~ShiftedVal);
    }
    if (OrSh->BitShift < EmitBits) {
      const uint64_t HighZeros = (OrSh->BitShift == 0) ? ~EmitMask : ~FieldMask(static_cast<uint8_t>(EmitBits - OrSh->BitShift), 0);
      const uint64_t ShiftedKZ = HighZeros | ((GetArgKZ(OrSh->Src2) & EmitMask) >> OrSh->BitShift);
      return (~EmitMask) | (GetArgKZ(OrSh->Src1) & ShiftedKZ);
    }
    return ~EmitMask;
  }

  case OP_LSHR: {
    const auto* Lshr = Op->C<IROp_Lshr>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    const uint64_t SrcKZ = GetArgKZ(Lshr->Src1);
    uint64_t ShiftAmt = 0;
    if (TryGetConstValue(CurrentIR, Lshr->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
      const uint64_t HighZeros = (ShiftAmt == 0) ? ~EmitMask : ~FieldMask(static_cast<uint8_t>(EmitBits - ShiftAmt), 0);
      return HighZeros | ((SrcKZ & EmitMask) >> ShiftAmt);
    }
    const uint64_t MaybeOne = ~(SrcKZ | ~EmitMask);
    return ~LowBitsClosure(MaybeOne);
  }

  case OP_LSHL: {
    const auto* Lshl = Op->C<IROp_Lshl>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    const uint64_t SrcKZ = GetArgKZ(Lshl->Src1);
    uint64_t ShiftAmt = 0;
    if (TryGetConstValue(CurrentIR, Lshl->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
      return (~EmitMask) | FieldMask(static_cast<uint8_t>(ShiftAmt), 0) | (SrcKZ << ShiftAmt);
    }
    return ((SrcKZ & EmitMask) == EmitMask) ? ~0ULL : ~EmitMask;
  }

  case OP_ASHR: {
    if (Op->Size < OpSize::i32Bit) {
      return ~SizeMask(Op->Size);
    }
    const auto* Ashr = Op->C<IROp_Ashr>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    const uint64_t SrcKZ = GetArgKZ(Ashr->Src1);
    if ((SrcKZ & (1ULL << (EmitBits - 1))) != 0ULL) {
      uint64_t ShiftAmt = 0;
      if (TryGetConstValue(CurrentIR, Ashr->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
        const uint64_t HighZeros = (ShiftAmt == 0) ? ~EmitMask : ~FieldMask(static_cast<uint8_t>(EmitBits - ShiftAmt), 0);
        return HighZeros | ((SrcKZ & EmitMask) >> ShiftAmt);
      }
      const uint64_t MaybeOne = ~(SrcKZ | ~EmitMask);
      return ~LowBitsClosure(MaybeOne);
    }
    return ~EmitMask;
  }

  case OP_ADD:
  case OP_ADDWITHFLAGS: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    const uint64_t MaxA = ~(GetArgKZ(Op->Args[0]) | ~EmitMask);
    const uint64_t MaxB = ~(GetArgKZ(Op->Args[1]) | ~EmitMask);
    uint64_t KZ = ~EmitMask;
    if (MaxA <= EmitMask - MaxB) {
      KZ |= ~LowBitsClosure(MaxA + MaxB);
    }
    const uint64_t OrMax = MaxA | MaxB;
    if (OrMax == 0ULL) {
      return ~0ULL;
    }
    KZ |= FieldMask(static_cast<uint8_t>(std::countr_zero(OrMax)), 0);
    return KZ;
  }

  case OP_SELECT:
  case OP_NZCVSELECT: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    const OrderedNodeWrapper TrueW = (Op->Op == OP_SELECT) ? Op->C<IROp_Select>()->TrueVal : Op->C<IROp_NZCVSelect>()->TrueVal;
    const OrderedNodeWrapper FalseW = (Op->Op == OP_SELECT) ? Op->C<IROp_Select>()->FalseVal : Op->C<IROp_NZCVSelect>()->FalseVal;
    return (~EmitMask) | (GetArgKZ(TrueW) & GetArgKZ(FalseW));
  }

  case OP_NZCVSELECTINCREMENT: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    const auto* Sel = Op->C<IROp_NZCVSelectIncrement>();
    uint64_t FalseC = 0;
    if (TryGetConstValue(CurrentIR, Sel->FalseVal, FalseC)) {
      return (~EmitMask) | (GetArgKZ(Sel->TrueVal) & ~((FalseC + 1ULL) & EmitMask));
    }
    return ~EmitMask;
  }

  case OP_POPCOUNT:
    switch (Op->Size) {
    case OpSize::i8Bit: return ~0xFULL;
    case OpSize::i16Bit: return ~0x1FULL;
    case OpSize::i32Bit: return ~0x3FULL;
    case OpSize::i64Bit: return ~0x7FULL;
    default: return 0ULL;
    }

  case OP_COUNTLEADINGZEROES:
  case OP_FINDTRAILINGZEROES:
    switch (Op->Size) {
    case OpSize::i16Bit: return ~0x1FULL;
    case OpSize::i32Bit: return ~0x3FULL;
    case OpSize::i64Bit: return ~0x7FULL;
    default: return 0ULL;
    }

  case OP_FINDMSB:
  case OP_FINDLSB: return (Op->Size == OpSize::i64Bit) ? ~0x7FULL : ~0x3FULL;

  case OP_PARITY: return Op->C<IROp_Parity>()->Mask ? ~1ULL : ~0xFFFFFFFFULL;

  case OP_CRC32: return ~0xFFFFFFFFULL;

  case OP_ANDSHIFT:
  case OP_XORSHIFT: {
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    ShiftType Shift {};
    uint8_t ShiftAmount {};
    GetShiftOpInfo(Op, Shift, ShiftAmount);
    uint64_t ShiftedKZ = 0ULL;
    if (ShiftAmount < EmitBits) {
      const uint64_t Src2KZ = GetArgKZ(Op->Args[1]);
      if (Shift == ShiftType::LSL) {
        ShiftedKZ = (Src2KZ << ShiftAmount) | FieldMask(ShiftAmount, 0);
      } else if (Shift == ShiftType::LSR) {
        const uint64_t HighZeros = (ShiftAmount == 0) ? ~EmitMask : ~FieldMask(static_cast<uint8_t>(EmitBits - ShiftAmount), 0);
        ShiftedKZ = HighZeros | ((Src2KZ & EmitMask) >> ShiftAmount);
      } else if (Shift == ShiftType::ROR) {
        ShiftedKZ = (EmitBits == 64) ? std::rotr(Src2KZ, static_cast<int>(ShiftAmount)) :
                                       static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(Src2KZ), static_cast<int>(ShiftAmount)));
      }
    }
    const uint64_t Src1KZ = GetArgKZ(Op->Args[0]);
    return (~EmitMask) | ((Op->Op == OP_ANDSHIFT) ? (Src1KZ | ShiftedKZ) : (Src1KZ & ShiftedKZ));
  }

  case OP_ADDSHIFT: {
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    ShiftType Shift {};
    uint8_t ShiftAmount {};
    GetShiftOpInfo(Op, Shift, ShiftAmount);
    if (Shift == ShiftType::LSL && ShiftAmount < EmitBits) {
      const uint64_t Src2KZ = (GetArgKZ(Op->Args[1]) << ShiftAmount) | FieldMask(ShiftAmount, 0);
      const uint64_t MaxA = ~(GetArgKZ(Op->Args[0]) | ~EmitMask);
      const uint64_t MaxB = ~(Src2KZ | ~EmitMask);
      uint64_t KZ = ~EmitMask;
      if (MaxA <= EmitMask - MaxB) {
        KZ |= ~LowBitsClosure(MaxA + MaxB);
      }
      const uint64_t OrMax = MaxA | MaxB;
      if (OrMax == 0ULL) {
        return ~0ULL;
      }
      KZ |= FieldMask(static_cast<uint8_t>(std::countr_zero(OrMax)), 0);
      return KZ;
    }
    return ~EmitMask;
  }

  case OP_MUL:
  case OP_UMUL: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    const uint64_t MaxA = ~(GetArgKZ(Op->Args[0]) | ~EmitMask);
    const uint64_t MaxB = ~(GetArgKZ(Op->Args[1]) | ~EmitMask);
    if (MaxA == 0ULL || MaxB == 0ULL) {
      return ~0ULL;
    }
    uint64_t KZ = ~EmitMask;
    const unsigned Trail = static_cast<unsigned>(std::countr_zero(MaxA)) + static_cast<unsigned>(std::countr_zero(MaxB));
    if (Trail > 0) {
      KZ |= FieldMask(static_cast<uint8_t>(std::min(Trail, 64U)), 0);
    }
    if (MaxA <= EmitMask / MaxB) {
      KZ |= ~LowBitsClosure(MaxA * MaxB);
    }
    return KZ;
  }

  case OP_UMULL: {
    const uint64_t MaxA = ~(GetArgKZ(Op->Args[0]) | ~0xFFFFFFFFULL);
    const uint64_t MaxB = ~(GetArgKZ(Op->Args[1]) | ~0xFFFFFFFFULL);
    if (MaxA == 0ULL || MaxB == 0ULL) {
      return ~0ULL;
    }
    uint64_t KZ = ~LowBitsClosure(MaxA * MaxB);
    const unsigned Trail = static_cast<unsigned>(std::countr_zero(MaxA)) + static_cast<unsigned>(std::countr_zero(MaxB));
    if (Trail > 0) {
      KZ |= FieldMask(static_cast<uint8_t>(std::min(Trail, 64U)), 0);
    }
    return KZ;
  }

  case OP_ROR: {
    const auto* Ror = Op->C<IROp_Ror>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    uint64_t ShiftAmt = 0;
    if (TryGetConstValue(CurrentIR, Ror->Src2, ShiftAmt)) {
      const unsigned Rot = static_cast<unsigned>(ShiftAmt & (EmitBits - 1U));
      const uint64_t SrcKZ = GetArgKZ(Ror->Src1);
      if (EmitBits == 64) {
        return std::rotr(SrcKZ, static_cast<int>(Rot));
      }
      return (~0xFFFFFFFFULL) | static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(SrcKZ), static_cast<int>(Rot)));
    }
    return ~EmitMask;
  }

  case OP_EXTR: {
    const auto* Extr = Op->C<IROp_Extr>();
    const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitSize);
    const unsigned EmitBits = IR::OpSizeAsBits(EmitSize);
    if (Extr->LSB < EmitBits) {
      const uint64_t LoKZ = (GetArgKZ(Extr->Lower) & EmitMask) >> Extr->LSB;
      const uint64_t HiKZ = (Extr->LSB == 0) ? 0ULL : ((GetArgKZ(Extr->Upper) << (EmitBits - Extr->LSB)) & EmitMask);
      return (~EmitMask) | LoKZ | HiKZ;
    }
    return ~EmitMask;
  }

  case OP_REV: {
    const uint64_t SrcKZ = GetArgKZ(Op->Args[0]);
    switch (Op->Size) {
    case OpSize::i16Bit: {
      const uint32_t W = static_cast<uint32_t>(SrcKZ);
      return (~0xFFFFFFFFULL) | static_cast<uint64_t>(((W & 0x00FF00FFU) << 8) | ((W & 0xFF00FF00U) >> 8));
    }
    case OpSize::i32Bit: {
      const uint32_t W = static_cast<uint32_t>(SrcKZ);
      return (~0xFFFFFFFFULL) |
             static_cast<uint64_t>(((W & 0x000000FFU) << 24) | ((W & 0x0000FF00U) << 8) | ((W & 0x00FF0000U) >> 8) | ((W & 0xFF000000U) >> 24));
    }
    case OpSize::i64Bit: {
      const uint32_t Lo = static_cast<uint32_t>(SrcKZ);
      const uint32_t Hi = static_cast<uint32_t>(SrcKZ >> 32);
      const uint32_t SLo = ((Lo & 0x000000FFU) << 24) | ((Lo & 0x0000FF00U) << 8) | ((Lo & 0x00FF0000U) >> 8) | ((Lo & 0xFF000000U) >> 24);
      const uint32_t SHi = ((Hi & 0x000000FFU) << 24) | ((Hi & 0x0000FF00U) << 8) | ((Hi & 0x00FF0000U) >> 8) | ((Hi & 0xFF000000U) >> 24);
      return (static_cast<uint64_t>(SLo) << 32) | static_cast<uint64_t>(SHi);
    }
    default: return 0ULL;
    }
  }

  case OP_UMIN: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    const uint64_t MaxA = ~(GetArgKZ(Op->Args[0]) | ~EmitMask);
    const uint64_t MaxB = ~(GetArgKZ(Op->Args[1]) | ~EmitMask);
    return (~EmitMask) | ~LowBitsClosure(std::min(MaxA, MaxB));
  }

  case OP_UMAX: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    const uint64_t MaxA = ~(GetArgKZ(Op->Args[0]) | ~EmitMask);
    const uint64_t MaxB = ~(GetArgKZ(Op->Args[1]) | ~EmitMask);
    return (~EmitMask) | ~LowBitsClosure(std::max(MaxA, MaxB));
  }

  case OP_PDEP: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    uint64_t Mask = 0;
    if (TryGetConstValue(CurrentIR, Op->Args[1], Mask)) {
      return (~EmitMask) | ~(Mask & EmitMask);
    }
    return ~EmitMask;
  }

  case OP_PEXT: {
    const uint64_t EmitMask = (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFFFFFFULL;
    uint64_t Mask = 0;
    if (TryGetConstValue(CurrentIR, Op->Args[1], Mask)) {
      const unsigned Pop = static_cast<unsigned>(std::popcount(Mask & EmitMask));
      return (~EmitMask) | ((Pop >= 64) ? 0ULL : ~FieldMask(static_cast<uint8_t>(Pop), 0));
    }
    return ~EmitMask;
  }

  case OP_SUB:
  case OP_SUBWITHFLAGS:
    if (!Op->Args[0].IsInvalid() && Op->Args[0] == Op->Args[1]) {
      return ~0ULL;
    }
    return (Op->Size != OpSize::i64Bit) ? ~0xFFFFFFFFULL : 0ULL;

  case OP_ADC:
  case OP_ADCWITHFLAGS:
  case OP_ADCZERO:
  case OP_ADCZEROWITHFLAGS:
  case OP_SBB:
  case OP_SBBWITHFLAGS:
  case OP_SUBSHIFT:
  case OP_XORNSHIFT:
  case OP_ORNROR:
  case OP_NEG:
  case OP_NOT:
  case OP_MULADD:
  case OP_MULSUB:
  case OP_MULH:
  case OP_UMULH:
  case OP_RBIT:
  case OP_SMIN:
  case OP_SMAX:
  case OP_ABS:
  case OP_FLOAT_TOGPR_ZS: return (Op->Size != OpSize::i64Bit) ? ~0xFFFFFFFFULL : 0ULL;

  default: return 0ULL;
  }
}

// Sound O(1) upper bound on ComputeKnownZero(Op) used by FindWork so it never misses a
// KnownZero rewrite while rejecting obvious non-candidates (e.g. 64-bit loads/sub/mul).
uint64_t UpperBoundKnownZero(const IRListView& CurrentIR, OrderedNodeWrapper Wrap, uint32_t& OutLoadReg) {
  OutLoadReg = MaxSRAGPRs;
  if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
    return 0ULL;
  }
  const auto* Op = CurrentIR.GetOp<IROp_Header>(Wrap);
  switch (Op->Op) {
  case OP_CONSTANT: return ~Op->C<IROp_Constant>()->Constant;
  case OP_INLINECONSTANT: return ~Op->C<IROp_InlineConstant>()->Constant;
  case OP_ENTRYPOINTOFFSET: return (Op->Size == OpSize::i32Bit) ? ~0xFFFFFFFFULL : 0ULL;
  case OP_LOADMEM: return (Op->C<IROp_LoadMem>()->Class == RegClass::GPR) ? ~SizeMask(Op->Size) : 0ULL;
  case OP_LOADMEMTSO: return (Op->C<IROp_LoadMemTSO>()->Class == RegClass::GPR) ? ~SizeMask(Op->Size) : 0ULL;
  case OP_LOADMEMSIGNED: return (Op->Size == OpSize::i32Bit) ? ~0xFFFFFFFFULL : 0ULL;
  case OP_LOADCONTEXT: return (Op->C<IROp_LoadContext>()->Class == RegClass::GPR) ? ~SizeMask(Op->Size) : 0ULL;
  case OP_VEXTRACTTOGPR: return ~SizeMask(Op->Size);
  case OP_POPCOUNT:
    switch (Op->Size) {
    case OpSize::i8Bit: return ~0xFULL;
    case OpSize::i16Bit: return ~0x1FULL;
    case OpSize::i32Bit: return ~0x3FULL;
    case OpSize::i64Bit: return ~0x7FULL;
    default: return 0ULL;
    }
  case OP_COUNTLEADINGZEROES:
  case OP_FINDTRAILINGZEROES:
    switch (Op->Size) {
    case OpSize::i16Bit: return ~0x1FULL;
    case OpSize::i32Bit: return ~0x3FULL;
    case OpSize::i64Bit: return ~0x7FULL;
    default: return 0ULL;
    }
  case OP_FINDMSB:
  case OP_FINDLSB: return (Op->Size == OpSize::i64Bit) ? ~0x7FULL : ~0x3FULL;
  case OP_PARITY: return Op->C<IROp_Parity>()->Mask ? ~1ULL : ~0xFFFFFFFFULL;
  case OP_CRC32: return ~0xFFFFFFFFULL;
  case OP_SUB:
  case OP_SUBWITHFLAGS:
    if (!Op->Args[0].IsInvalid() && Op->Args[0] == Op->Args[1]) {
      return ~0ULL;
    }
    return (Op->Size != OpSize::i64Bit) ? ~0xFFFFFFFFULL : 0ULL;
  case OP_ADC:
  case OP_ADCWITHFLAGS:
  case OP_ADCZERO:
  case OP_ADCZEROWITHFLAGS:
  case OP_SBB:
  case OP_SBBWITHFLAGS:
  case OP_SUBSHIFT:
  case OP_XORNSHIFT:
  case OP_ORNROR:
  case OP_NEG:
  case OP_NOT:
  case OP_MULADD:
  case OP_MULSUB:
  case OP_MULH:
  case OP_UMULH:
  case OP_RBIT:
  case OP_SMIN:
  case OP_SMAX:
  case OP_ABS:
  case OP_FLOAT_TOGPR_ZS: return (Op->Size != OpSize::i64Bit) ? ~0xFFFFFFFFULL : 0ULL;
  case OP_LOADREGISTER: {
    uint32_t Reg = 0;
    if (IsSRAGPRLoad(Op, Reg)) {
      OutLoadReg = Reg;
      return ~0ULL;
    }
    return 0ULL;
  }
  case OP_COPY:
  case OP_BFE:
  case OP_SBFE:
  case OP_BFI:
  case OP_BFXIL:
  case OP_AND:
  case OP_ANDWITHFLAGS:
  case OP_ANDN:
  case OP_ANDNWITHFLAGS:
  case OP_OR:
  case OP_XOR:
  case OP_ORLSHL:
  case OP_ORLSHR:
  case OP_LSHR:
  case OP_LSHL:
  case OP_ASHR:
  case OP_ADD:
  case OP_ADDWITHFLAGS:
  case OP_ADDSHIFT:
  case OP_ANDSHIFT:
  case OP_XORSHIFT:
  case OP_MUL:
  case OP_UMUL:
  case OP_UMULL:
  case OP_ROR:
  case OP_EXTR:
  case OP_REV:
  case OP_UMIN:
  case OP_UMAX:
  case OP_PDEP:
  case OP_PEXT:
  case OP_SELECT:
  case OP_NZCVSELECT:
  case OP_NZCVSELECTINCREMENT: return ~0ULL;
  default: return 0ULL;
  }
}

// Compute the exact bitmask of operand ArgIdx demanded by Op given OutMask
// demanded from Op's result. Conservative (~0ULL) for any unhandled op.
uint64_t ComputeArgDemand(const IRListView& CurrentIR, const IROp_Header* Op, uint8_t ArgIdx, uint64_t OutMask) {
  const OpSize EmitOpSize = (Op->Size >= OpSize::i32Bit && Op->Size <= OpSize::i64Bit) ? Op->Size : OpSize::i32Bit;
  const uint64_t EmitMask = SizeMask(EmitOpSize);

  switch (Op->Op) {
  case OP_COPY: return (ArgIdx == 0) ? OutMask : ~0ULL;

  case OP_BFE: {
    if (ArgIdx != 0) {
      return ~0ULL;
    }
    const auto* Bfe = Op->C<IROp_Bfe>();
    if (Bfe->Width == 0 || static_cast<unsigned>(Bfe->lsb) + Bfe->Width > 64) {
      return ~0ULL;
    }
    const uint64_t RelOut = OutMask & FieldMask(Bfe->Width, 0);
    return RelOut << Bfe->lsb;
  }

  case OP_SBFE: {
    if (ArgIdx != 0) {
      return ~0ULL;
    }
    const auto* Sbfe = Op->C<IROp_Sbfe>();
    if (Sbfe->Width == 0 || static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width > 64) {
      return ~0ULL;
    }
    const uint64_t MaskedOut = OutMask & EmitMask;
    const uint64_t LowFM = FieldMask(Sbfe->Width, 0);
    uint64_t Demand = (MaskedOut & LowFM) << Sbfe->lsb;
    if ((MaskedOut & ~LowFM) != 0) {
      Demand |= (1ULL << (Sbfe->lsb + Sbfe->Width - 1));
    }
    return Demand;
  }

  case OP_BFI: {
    if (!IsValidBfi(Op)) {
      return ~0ULL;
    }
    const auto* Bfi = Op->C<IROp_Bfi>();
    const uint64_t MaskedOut = OutMask & SizeMask(Op->Size);
    const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
    if (ArgIdx == IROp_Bfi::Dest_Index) {
      return MaskedOut & ~FM;
    }
    if (ArgIdx == IROp_Bfi::Src_Index) {
      return (MaskedOut & FM) >> Bfi->lsb;
    }
    return ~0ULL;
  }

  case OP_BFXIL: {
    if (!IsValidBfxil(Op)) {
      return ~0ULL;
    }
    const auto* Bfx = Op->C<IROp_Bfxil>();
    const uint64_t MaskedOut = OutMask & EmitMask;
    const uint64_t LowMask = FieldMask(Bfx->Width, 0);
    if (ArgIdx == IROp_Bfxil::Dest_Index) {
      return MaskedOut & ~LowMask;
    }
    if (ArgIdx == IROp_Bfxil::Src_Index) {
      return (MaskedOut & LowMask) << Bfx->lsb;
    }
    return ~0ULL;
  }

  case OP_AND: {
    const uint64_t MaskedOut = OutMask & EmitMask;
    if (ArgIdx == 0) {
      uint64_t C = 0;
      if (TryGetConstValue(CurrentIR, Op->Args[1], C)) {
        return MaskedOut & C;
      }
    } else if (ArgIdx == 1) {
      uint64_t C = 0;
      if (TryGetConstValue(CurrentIR, Op->Args[0], C)) {
        return MaskedOut & C;
      }
    }
    return MaskedOut;
  }

  case OP_OR: {
    const uint64_t MaskedOut = OutMask & EmitMask;
    if (ArgIdx == 0) {
      uint64_t C = 0;
      if (TryGetConstValue(CurrentIR, Op->Args[1], C)) {
        return MaskedOut & ~C;
      }
    } else if (ArgIdx == 1) {
      uint64_t C = 0;
      if (TryGetConstValue(CurrentIR, Op->Args[0], C)) {
        return MaskedOut & ~C;
      }
    }
    return MaskedOut;
  }

  case OP_ANDN: {
    const uint64_t MaskedOut = OutMask & EmitMask;
    if (ArgIdx == 0) {
      uint64_t C = 0;
      if (TryGetConstValue(CurrentIR, Op->Args[1], C)) {
        return MaskedOut & ~C;
      }
    }
    return MaskedOut;
  }

  case OP_XOR:
  case OP_NOT: return OutMask & EmitMask;

  case OP_ADD:
  case OP_SUB:
  case OP_ADC:
  case OP_SBB:
  case OP_ADCZERO:
  case OP_MUL:
  case OP_UMUL:
  case OP_MULADD:
  case OP_MULSUB:
  case OP_NEG: return LowBitsClosure(OutMask & EmitMask);

  case OP_ADDSHIFT:
  case OP_SUBSHIFT: {
    ShiftType Shift {};
    uint8_t ShiftAmount {};
    GetShiftOpInfo(Op, Shift, ShiftAmount);
    const uint64_t Closed = LowBitsClosure(OutMask & EmitMask);
    if (Shift == ShiftType::LSL) {
      if (ArgIdx == 0) {
        return Closed;
      }
      if (ArgIdx == 1) {
        return (ShiftAmount >= 64) ? 0ULL : (Closed >> ShiftAmount);
      }
      return ~0ULL;
    }
    if (Shift == ShiftType::LSR) {
      const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
      if (ArgIdx == 0) {
        return Closed;
      }
      if (ArgIdx == 1 && ShiftAmount < EmitBits) {
        return (Closed << ShiftAmount) & EmitMask;
      }
      return EmitMask;
    }
    return EmitMask;
  }

  case OP_ANDSHIFT:
  case OP_XORSHIFT:
  case OP_XORNSHIFT: {
    ShiftType Shift {};
    uint8_t ShiftAmount {};
    GetShiftOpInfo(Op, Shift, ShiftAmount);
    const uint64_t MaskedOut = OutMask & EmitMask;
    if (Shift == ShiftType::LSL) {
      if (ArgIdx == 0) {
        return MaskedOut;
      }
      if (ArgIdx == 1) {
        return (ShiftAmount >= 64) ? 0ULL : (MaskedOut >> ShiftAmount);
      }
      return ~0ULL;
    }
    if (Shift == ShiftType::LSR) {
      const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
      if (ArgIdx == 0) {
        return MaskedOut;
      }
      if (ArgIdx == 1 && ShiftAmount < EmitBits) {
        return (MaskedOut << ShiftAmount) & EmitMask;
      }
      return EmitMask;
    }
    return EmitMask;
  }

  case OP_ORLSHL: {
    const auto* OrSh = Op->C<IROp_Orlshl>();
    const uint64_t MaskedOut = OutMask & EmitMask;
    if (ArgIdx == 0) {
      return MaskedOut;
    }
    if (ArgIdx == 1) {
      return (OrSh->BitShift >= 64) ? 0ULL : (MaskedOut >> OrSh->BitShift);
    }
    return ~0ULL;
  }

  case OP_ORLSHR: {
    const auto* OrSh = Op->C<IROp_Orlshr>();
    const uint64_t MaskedOut = OutMask & EmitMask;
    const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
    if (ArgIdx == 0) {
      return MaskedOut;
    }
    if (ArgIdx == 1 && OrSh->BitShift < EmitBits) {
      return (MaskedOut << OrSh->BitShift) & EmitMask;
    }
    return EmitMask;
  }

  case OP_LSHL: {
    const auto* Lshl = Op->C<IROp_Lshl>();
    const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
    if (ArgIdx == 0) {
      const uint64_t MaskedOut = OutMask & EmitMask;
      uint64_t ShiftAmt = 0;
      if (TryGetConstValue(CurrentIR, Lshl->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
        return MaskedOut >> ShiftAmt;
      }
      return LowBitsClosure(MaskedOut);
    }
    if (ArgIdx == 1) {
      return (EmitOpSize == OpSize::i64Bit) ? 0x3FULL : 0x1FULL;
    }
    return ~0ULL;
  }

  case OP_LSHR: {
    const auto* Lshr = Op->C<IROp_Lshr>();
    const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
    if (ArgIdx == 0) {
      uint64_t ShiftAmt = 0;
      if (TryGetConstValue(CurrentIR, Lshr->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
        return ((OutMask & EmitMask) << ShiftAmt) & EmitMask;
      }
      return EmitMask;
    }
    if (ArgIdx == 1) {
      return (EmitOpSize == OpSize::i64Bit) ? 0x3FULL : 0x1FULL;
    }
    return ~0ULL;
  }

  case OP_ASHR: {
    const auto* Ashr = Op->C<IROp_Ashr>();
    const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
    if (ArgIdx == 0) {
      if (Op->Size < OpSize::i32Bit) {
        return SizeMask(Op->Size);
      }
      uint64_t ShiftAmt = 0;
      if (TryGetConstValue(CurrentIR, Ashr->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
        const uint64_t MaskedOut = OutMask & EmitMask;
        uint64_t Need = (MaskedOut << ShiftAmt) & EmitMask;
        if (ShiftAmt > 0 && (MaskedOut >> (EmitBits - ShiftAmt)) != 0ULL) {
          Need |= 1ULL << (EmitBits - 1);
        }
        return Need;
      }
      return EmitMask;
    }
    if (ArgIdx == 1) {
      return (EmitOpSize == OpSize::i64Bit) ? 0x3FULL : 0x1FULL;
    }
    return ~0ULL;
  }

  case OP_ROR: {
    const auto* Ror = Op->C<IROp_Ror>();
    const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
    if (ArgIdx == 0) {
      uint64_t ShiftAmt = 0;
      if (TryGetConstValue(CurrentIR, Ror->Src2, ShiftAmt)) {
        const unsigned Rot = static_cast<unsigned>(ShiftAmt & (EmitBits - 1));
        const uint64_t MaskedOut = OutMask & EmitMask;
        if (EmitBits == 64) {
          return std::rotl(MaskedOut, static_cast<int>(Rot));
        }
        return static_cast<uint64_t>(std::rotl(static_cast<uint32_t>(MaskedOut), static_cast<int>(Rot)));
      }
      return EmitMask;
    }
    if (ArgIdx == 1) {
      return (EmitOpSize == OpSize::i64Bit) ? 0x3FULL : 0x1FULL;
    }
    return ~0ULL;
  }

  case OP_EXTR: {
    const auto* Extr = Op->C<IROp_Extr>();
    const OpSize ExtrSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
    const unsigned EmitBits = IR::OpSizeAsBits(ExtrSize);
    const uint64_t ExtrMask = SizeMask(ExtrSize);
    if (Extr->LSB >= EmitBits) {
      return ~0ULL;
    }
    const uint64_t MaskedOut = OutMask & ExtrMask;
    if (ArgIdx == IROp_Extr::Lower_Index) {
      return (MaskedOut << Extr->LSB) & ExtrMask;
    }
    if (ArgIdx == IROp_Extr::Upper_Index) {
      return (Extr->LSB == 0) ? 0ULL : (MaskedOut >> (EmitBits - Extr->LSB));
    }
    return ~0ULL;
  }

  case OP_SHIFTFLAGS: {
    if (ArgIdx == IROp_ShiftFlags::Src2_Index) {
      const auto* SF = Op->C<IROp_ShiftFlags>();
      if (!SF->NeedMask) {
        return (SF->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFF'FFFFULL;
      }
      return (SF->Size == OpSize::i64Bit) ? 0x3FULL : 0x1FULL;
    }
    return ~0ULL;
  }

  case OP_UMULL:
  case OP_SMULL: return (ArgIdx == 0 || ArgIdx == 1) ? 0xFFFFFFFFULL : ~0ULL;

  case OP_SMULADDL:
  case OP_SMULSUBL:
  case OP_UMULADDL:
  case OP_UMULSUBL:
    if (ArgIdx == 0 || ArgIdx == 1) {
      return 0xFFFFFFFFULL;
    }
    return LowBitsClosure(OutMask & EmitMask);

  case OP_VCASTFROMGPR:
  case OP_VDUPFROMGPR: return (ArgIdx == 0) ? SizeMask(Op->ElementSize) : ~0ULL;

  case OP_VINSGPR:
    return (ArgIdx == IROp_VInsGPR::Src_Index) ? SizeMask(Op->ElementSize) : ~0ULL;

  case OP_CRC32: {
    const auto* Crc = Op->C<IROp_CRC32>();
    if (ArgIdx == IROp_CRC32::Src1_Index) {
      return 0xFFFFFFFFULL;
    }
    if (ArgIdx == IROp_CRC32::Src2_Index) {
      return SizeMask(Crc->SrcSize);
    }
    return ~0ULL;
  }

  case OP_FLOAT_FROMGPR_S: return (ArgIdx == 0) ? SizeMask(Op->C<IROp_Float_FromGPR_S>()->SrcElementSize) : ~0ULL;

  case OP_VSTOFGPRINSERT:
    return (ArgIdx == IROp_VSToFGPRInsert::Src_Index) ? SizeMask(Op->C<IROp_VSToFGPRInsert>()->SrcElementSize) : ~0ULL;

  case OP_ORNROR: {
    const auto* Orn = Op->C<IROp_Ornror>();
    const uint64_t MaskedOut = OutMask & EmitMask;
    if (ArgIdx == 0) {
      return MaskedOut;
    }
    if (ArgIdx == 1) {
      const unsigned EmitBits = IR::OpSizeAsBits(EmitOpSize);
      const unsigned Rot = static_cast<unsigned>(Orn->BitShift & (EmitBits - 1U));
      if (EmitBits == 64) {
        return std::rotl(MaskedOut, static_cast<int>(Rot));
      }
      return static_cast<uint64_t>(std::rotl(static_cast<uint32_t>(MaskedOut), static_cast<int>(Rot)));
    }
    return ~0ULL;
  }

  case OP_MASKGENERATEFROMBITWIDTH: return (ArgIdx == 0) ? 0x3FULL : ~0ULL;

  case OP_POPCOUNT:
  case OP_COUNTLEADINGZEROES:
  case OP_FINDTRAILINGZEROES:
  case OP_FINDMSB: return (ArgIdx == 0) ? SizeMask(Op->Size) : ~0ULL;

  case OP_FINDLSB:
  case OP_RBIT:
  case OP_ABS: return (ArgIdx == 0) ? EmitMask : ~0ULL;

  case OP_REV: {
    if (ArgIdx != 0) {
      return ~0ULL;
    }
    if (Op->Size == OpSize::i16Bit) {
      const uint32_t W = static_cast<uint32_t>(OutMask);
      return static_cast<uint64_t>(((W & 0x00FF00FFU) << 8) | ((W & 0xFF00FF00U) >> 8));
    }
    if (Op->Size == OpSize::i32Bit) {
      const uint32_t W = static_cast<uint32_t>(OutMask);
      return static_cast<uint64_t>(((W & 0x000000FFU) << 24) | ((W & 0x0000FF00U) << 8) | ((W & 0x00FF0000U) >> 8) | ((W & 0xFF000000U) >> 24));
    }
    if (Op->Size == OpSize::i64Bit) {
      const uint32_t Lo = static_cast<uint32_t>(OutMask);
      const uint32_t Hi = static_cast<uint32_t>(OutMask >> 32);
      const uint32_t SLo = ((Lo & 0x000000FFU) << 24) | ((Lo & 0x0000FF00U) << 8) | ((Lo & 0x00FF0000U) >> 8) | ((Lo & 0xFF000000U) >> 24);
      const uint32_t SHi = ((Hi & 0x000000FFU) << 24) | ((Hi & 0x0000FF00U) << 8) | ((Hi & 0x00FF0000U) >> 8) | ((Hi & 0xFF000000U) >> 24);
      return (static_cast<uint64_t>(SLo) << 32) | static_cast<uint64_t>(SHi);
    }
    return ~0ULL;
  }

  case OP_SMIN:
  case OP_SMAX:
  case OP_UMIN:
  case OP_UMAX:
  case OP_MULH:
  case OP_UMULH: return EmitMask;

  case OP_PDEP: {
    if (ArgIdx == 0) {
      uint64_t Mask = 0;
      if (TryGetConstValue(CurrentIR, Op->Args[1], Mask)) {
        const unsigned Pop = static_cast<unsigned>(std::popcount(Mask & EmitMask));
        return (Pop == 0) ? 0ULL : FieldMask(static_cast<uint8_t>(std::min(Pop, 64U)), 0);
      }
    }
    return EmitMask;
  }

  case OP_PEXT: {
    if (ArgIdx == 0) {
      uint64_t Mask = 0;
      if (TryGetConstValue(CurrentIR, Op->Args[1], Mask)) {
        return Mask & EmitMask;
      }
    }
    return EmitMask;
  }

  case OP_STOREPF: return (ArgIdx == 0) ? 0xFFULL : ~0ULL;
  case OP_STOREAF: return (ArgIdx == 0) ? 0x10ULL : ~0ULL;

  case OP_CONDJUMP: {
    const auto* Jmp = Op->C<IROp_CondJump>();
    if (!Jmp->FromNZCV && ArgIdx == IROp_CondJump::Cmp1_Index) {
      if (Jmp->Cond == CondClass::EQ || Jmp->Cond == CondClass::NEQ) {
        return SizeMask(Jmp->CompareSize == OpSize::i32Bit ? OpSize::i32Bit : OpSize::i64Bit);
      }
      if (Jmp->Cond == CondClass::TSTZ || Jmp->Cond == CondClass::TSTNZ) {
        uint64_t Bit = 0;
        if (TryGetInlineConst(CurrentIR, Jmp->Cmp2, Bit) && Bit < 64) {
          return 1ULL << Bit;
        }
      }
    }
    return ~0ULL;
  }

  case OP_SWITCHJUMP:
    return (ArgIdx == IROp_SwitchJump::Index_Index) ? SizeMask(Op->Size == OpSize::i32Bit ? OpSize::i32Bit : OpSize::i64Bit) : ~0ULL;

  case OP_STORECONTEXT: {
    const auto* Store = Op->C<IROp_StoreContext>();
    if (Store->Class == RegClass::GPR && ArgIdx == 0) {
      return SizeMask(Op->Size);
    }
    return ~0ULL;
  }

  case OP_NZCVSELECT: return OutMask & EmitMask;

  case OP_NZCVSELECTINCREMENT:
    if (ArgIdx == IROp_NZCVSelectIncrement::TrueVal_Index) {
      return OutMask & EmitMask;
    }
    if (ArgIdx == IROp_NZCVSelectIncrement::FalseVal_Index) {
      return LowBitsClosure(OutMask & EmitMask);
    }
    return ~0ULL;

  case OP_SELECT: {
    const auto* Sel = Op->C<IROp_Select>();
    if (ArgIdx == 0 || ArgIdx == 1) {
      const OpSize CmpSize = (Sel->CompareSize >= OpSize::i32Bit && Sel->CompareSize <= OpSize::i64Bit) ? Sel->CompareSize : OpSize::i32Bit;
      return SizeMask(CmpSize);
    }
    return OutMask & EmitMask;
  }

  case OP_PARITY: {
    const auto* Par = Op->C<IROp_Parity>();
    if (ArgIdx == 0 && (Par->Mask || (OutMask & ~1ULL) == 0)) {
      return 0xFFULL;
    }
    return 0xFFFFFFFFULL;
  }

  // Flag-setting ops (side effects demand input bits regardless of OutMask).
  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_SUBSHIFTNZCV:
  case OP_TESTNZ:
  case OP_TESTZ: return SizeMask(Op->Size);

  case OP_ADCNZCV:
  case OP_SBBNZCV:
  case OP_CONDADDNZCV:
  case OP_CONDSUBNZCV:
  case OP_CMPPAIRZ: return EmitMask;

  case OP_SUBEXTNZCV: return ArgIdx == IROp_SubExtNZCV::Src2_Index ? SizeMask(Op->C<IROp_SubExtNZCV>()->ExtendSize) : SizeMask(Op->Size);

  // SETF8/SETF16 read the sign+1 bit to compute V = bit[N] ^ bit[N-1].
  case OP_SETSMALLNZV: return (SizeMask(Op->Size) << 1) | 1ULL;

  case OP_ADDWITHFLAGS:
  case OP_SUBWITHFLAGS:
  case OP_ADCWITHFLAGS:
  case OP_SBBWITHFLAGS:
  case OP_ADCZEROWITHFLAGS:
  case OP_ANDNWITHFLAGS: return SizeMask(EmitOpSize);

  case OP_ANDWITHFLAGS:
    // Narrow AndWithFlags(x, x) lowers to a 64-bit mov when Src1 == Src2, preserving [63:32].
    if (Op->Size < OpSize::i32Bit && ArgIdx < 2 && Op->Args[0] == Op->Args[1]) {
      return SizeMask(Op->Size) | OutMask;
    }
    return SizeMask(Op->Size) | (OutMask & EmitMask);

  // Memory ops: UXTW/SXTW offset mode reads only the low 32 bits of Offset.
  case OP_LOADMEM: {
    const auto* Load = Op->C<IROp_LoadMem>();
    if (ArgIdx == IROp_LoadMem::Offset_Index && Op->Size != OpSize::i256Bit &&
        (Load->OffsetType == MemOffsetType::UXTW || Load->OffsetType == MemOffsetType::SXTW)) {
      return 0xFFFFFFFFULL;
    }
    return ~0ULL;
  }

  case OP_LOADMEMTSO: {
    const auto* Load = Op->C<IROp_LoadMemTSO>();
    if (ArgIdx == IROp_LoadMemTSO::Offset_Index && Load->Class == RegClass::FPR && Op->Size != OpSize::i256Bit &&
        (Load->OffsetType == MemOffsetType::UXTW || Load->OffsetType == MemOffsetType::SXTW)) {
      return 0xFFFFFFFFULL;
    }
    return ~0ULL;
  }

  case OP_LOADMEMSIGNED: {
    const auto* Load = Op->C<IROp_LoadMemSigned>();
    if (ArgIdx == IROp_LoadMemSigned::Offset_Index && (Load->OffsetType == MemOffsetType::UXTW || Load->OffsetType == MemOffsetType::SXTW)) {
      return 0xFFFFFFFFULL;
    }
    return ~0ULL;
  }

  // Memory stores only read the low SizeMask(Op->Size) bits of Value (Arg 0) and low 32 bits of UXTW/SXTW Offset.
  case OP_STOREMEM: {
    const auto* Store = Op->C<IROp_StoreMem>();
    if (Store->Class == RegClass::GPR && ArgIdx == IROp_StoreMem::Value_Index) {
      return SizeMask(Op->Size);
    }
    if (ArgIdx == IROp_StoreMem::Offset_Index && Op->Size != OpSize::i256Bit &&
        (Store->OffsetType == MemOffsetType::UXTW || Store->OffsetType == MemOffsetType::SXTW)) {
      return 0xFFFFFFFFULL;
    }
    return ~0ULL;
  }

  case OP_STOREMEMTSO: {
    const auto* Store = Op->C<IROp_StoreMemTSO>();
    if (Store->Class == RegClass::GPR && ArgIdx == IROp_StoreMemTSO::Value_Index) {
      return SizeMask(Op->Size);
    }
    if (ArgIdx == IROp_StoreMemTSO::Offset_Index && Store->Class == RegClass::FPR && Op->Size != OpSize::i256Bit &&
        (Store->OffsetType == MemOffsetType::UXTW || Store->OffsetType == MemOffsetType::SXTW)) {
      return 0xFFFFFFFFULL;
    }
    return ~0ULL;
  }

  default: return ~0ULL;
  }
}

// Whether pattern 1 can match at a store of this op. It also does that for a Bfi or a Bfxil.
bool IsShift(const IROp_Header* Op) {
  return Op->Op == OP_LSHR || Op->Op == OP_LSHL;
}

// Whether a block has to be looked at because of this op. Dead code only goes away in blocks with such an op.
bool IsCandidate(const IROp_Header* Op) {
  switch (Op->Op) {
  case OP_BFI:
  case OP_BFXIL:
  case OP_AND: return true;
  case OP_BFE: return Op->C<IROp_Bfe>()->lsb == 0;
  case OP_SBFE: return Op->C<IROp_Sbfe>()->lsb == 0;
  default: return false;
  }
}

// Whether one of the patterns 2 to 4 of Run can match at this op, if something needs these bits of its result. They have more conditions,
// so this can say yes for an op that stays, but it must never say no for one that a pattern changes.
// Sets bits in RegKZNeeded when a KnownZero match depends on a LoadRegister(r) being preceded by a StoreRegister(r).
bool MayRewrite(const IRListView& CurrentIR, const IROp_Header* Op, uint64_t Need, uint16_t& RegKZNeeded, bool AllowKnownZero) {
  switch (Op->Op) {
  case OP_BFI: {
    if (!IsValidBfi(Op)) {
      return false;
    }
    const auto* Bfi = Op->C<IROp_Bfi>();
    const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
    const uint64_t MM = BfiModifiedMask(Op);
    const uint64_t EmitMask = SizeMask(Op->Size);
    if ((Need & MM) == 0ULL || (Bfi->lsb == 0 && (Need & ~FM) == 0ULL)) {
      return true;
    }
    if (Bfi->lsb == 0 && Bfi->Dest == Bfi->Src && (Op->Size == OpSize::i64Bit || (Need & ~EmitMask) == 0ULL)) {
      return true;
    }
    const auto* DestOp = CurrentIR.GetOp<IROp_Header>(Bfi->Dest);
    if ((IsValidBfi(DestOp) && (ComputeArgDemand(CurrentIR, Op, IROp_Bfi::Dest_Index, Need) & BfiModifiedMask(DestOp)) == 0ULL) ||
        (IsValidBfxil(DestOp) && (ComputeArgDemand(CurrentIR, Op, IROp_Bfi::Dest_Index, Need) & BfxilModifiedMask(DestOp)) == 0ULL)) {
      return true;
    }
    if (!AllowKnownZero) {
      return false;
    }

    uint32_t DestReg = MaxSRAGPRs;
    uint32_t SrcReg = MaxSRAGPRs;
    const uint64_t DestUB = UpperBoundKnownZero(CurrentIR, Bfi->Dest, DestReg);
    const uint64_t SrcUB = UpperBoundKnownZero(CurrentIR, Bfi->Src, SrcReg);

    // KnownZero 32-bit identity Bfi(x, x, w, lsb=0) -> x when upper 32 bits of x are provably 0.
    if (Bfi->lsb == 0 && Bfi->Dest == Bfi->Src && ((Need & ~EmitMask) & ~DestUB) == 0ULL) {
      if (DestReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << DestReg);
      } else {
        return true;
      }
    }

    // KnownZero Bfi -> Dest: both Dest and Src provably 0 on demanded modified bits.
    const uint64_t NeedMod = Need & MM;
    const uint64_t NeedSrcBits = (Need & FM) >> Bfi->lsb;
    if ((NeedMod & ~DestUB) == 0ULL && (NeedSrcBits & ~SrcUB) == 0ULL) {
      if (DestReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << DestReg);
      } else if (NeedSrcBits != 0ULL && SrcReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << SrcReg);
      } else {
        return true;
      }
    }

    // When the preserved bits are zero, either forward Src or extract its low field (lsb==0),
    // or fold a shifted high-field insert into And (from matching Lshr) or Lshl (when upper Src bits are zero).
    const uint64_t Preserved = Need & EmitMask & ~FM;
    if ((Preserved & ~DestUB) == 0ULL) {
      if (Bfi->lsb == 0) {
        if (Preserved && DestReg < MaxSRAGPRs) {
          RegKZNeeded |= static_cast<uint16_t>(1U << DestReg);
        } else {
          return true;
        }
      } else if (NeedSrcBits != 0ULL && Bfi->Dest != Bfi->Src) {
        const uint64_t AboveField = (static_cast<unsigned>(Bfi->lsb) + Bfi->Width >= 64U) ?
                                      0ULL :
                                      ((Need & EmitMask) & ~FieldMask(static_cast<uint8_t>(Bfi->lsb + Bfi->Width), 0));
        const uint64_t NeedSrcAbove = AboveField >> Bfi->lsb;
        bool CanFoldLshr = false;
        if (!Bfi->Src.IsInvalid() && !Bfi->Src.IsImmediate()) {
          const auto* SrcOp = CurrentIR.GetOp<IROp_Header>(Bfi->Src);
          if (SrcOp->Op == OP_LSHR) {
            uint64_t ShiftAmt = 0;
            const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
            if (TryGetConstValue(CurrentIR, SrcOp->C<IROp_Lshr>()->Src2, ShiftAmt) && ShiftAmt == Bfi->lsb &&
                static_cast<unsigned>(Bfi->lsb) + Bfi->Width <= SrcEmitBits && Bfi->Width < IR::OpSizeAsBits(Op->Size)) {
              CanFoldLshr = true;
            }
          }
        }
        const bool CanFoldLshl = (NeedSrcAbove & ~SrcUB) == 0ULL;
        if (CanFoldLshr || CanFoldLshl) {
          if (Preserved && DestReg < MaxSRAGPRs) {
            RegKZNeeded |= static_cast<uint16_t>(1U << DestReg);
          } else if (!CanFoldLshr && NeedSrcAbove != 0ULL && SrcReg < MaxSRAGPRs) {
            RegKZNeeded |= static_cast<uint16_t>(1U << SrcReg);
          } else {
            return true;
          }
        }
      }
    }
    return false;
  }
  case OP_BFXIL: {
    if (!IsValidBfxil(Op)) {
      return false;
    }
    const auto* Bfx = Op->C<IROp_Bfxil>();
    const uint64_t EmitMask = SizeMask(Op->Size);
    const uint64_t LowMask = FieldMask(Bfx->Width, 0);
    const uint64_t ModMask = LowMask | ~EmitMask;
    if ((Need & ModMask) == 0ULL || (Bfx->lsb == 0 && (Need & ~LowMask) == 0ULL)) {
      return true;
    }
    if (Bfx->lsb == 0 && Bfx->Dest == Bfx->Src && (Op->Size == OpSize::i64Bit || (Need & ~EmitMask) == 0ULL)) {
      return true;
    }
    const auto* DestOp = CurrentIR.GetOp<IROp_Header>(Bfx->Dest);
    if ((IsValidBfi(DestOp) && (ComputeArgDemand(CurrentIR, Op, IROp_Bfxil::Dest_Index, Need) & BfiModifiedMask(DestOp)) == 0ULL) ||
        (IsValidBfxil(DestOp) && (ComputeArgDemand(CurrentIR, Op, IROp_Bfxil::Dest_Index, Need) & BfxilModifiedMask(DestOp)) == 0ULL)) {
      return true;
    }
    if (!AllowKnownZero) {
      return false;
    }

    uint32_t DestReg = MaxSRAGPRs;
    uint32_t SrcReg = MaxSRAGPRs;
    const uint64_t DestUB = UpperBoundKnownZero(CurrentIR, Bfx->Dest, DestReg);
    const uint64_t SrcUB = UpperBoundKnownZero(CurrentIR, Bfx->Src, SrcReg);

    if (Bfx->lsb == 0 && Bfx->Dest == Bfx->Src && ((Need & ~EmitMask) & ~DestUB) == 0ULL) {
      if (DestReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << DestReg);
      } else {
        return true;
      }
    }

    const uint64_t NeedMod = Need & ModMask;
    const uint64_t NeedSrcBits = (Need & LowMask) << Bfx->lsb;
    if ((NeedMod & ~DestUB) == 0ULL && (NeedSrcBits & ~SrcUB) == 0ULL) {
      if (DestReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << DestReg);
      } else if (NeedSrcBits != 0ULL && SrcReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << SrcReg);
      } else {
        return true;
      }
    }

    const uint64_t Preserved = Need & EmitMask & ~LowMask;
    if ((Preserved & ~DestUB) == 0ULL) {
      if (Preserved && DestReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << DestReg);
      } else {
        return true;
      }
    }
    return false;
  }
  case OP_BFE: {
    const auto* Bfe = Op->C<IROp_Bfe>();
    if (Bfe->Width == 0 || static_cast<unsigned>(Bfe->lsb) + Bfe->Width > 64) {
      return false;
    }
    const unsigned MaxBits = (Op->Size == OpSize::i64Bit) ? 64U : 32U;
    if (!Bfe->Src.IsInvalid() && !Bfe->Src.IsImmediate()) {
      const auto* SrcOp = CurrentIR.GetOp<IROp_Header>(Bfe->Src);
      if (IsValidBfi(SrcOp)) {
        const auto* Bfi = SrcOp->C<IROp_Bfi>();
        const uint64_t ExtMask = FieldMask(Bfe->Width, Bfe->lsb);
        if ((ExtMask & BfiModifiedMask(SrcOp)) == 0ULL) {
          return true;
        }
        if (Bfe->lsb >= Bfi->lsb && static_cast<unsigned>(Bfe->lsb) + Bfe->Width <= static_cast<unsigned>(Bfi->lsb) + Bfi->Width) {
          return true;
        }
      } else if (IsValidBfxil(SrcOp)) {
        const auto* Bfx = SrcOp->C<IROp_Bfxil>();
        const uint64_t ExtMask = FieldMask(Bfe->Width, Bfe->lsb);
        if ((ExtMask & BfxilModifiedMask(SrcOp)) == 0ULL) {
          return true;
        }
        if (static_cast<unsigned>(Bfe->lsb) + Bfe->Width <= Bfx->Width) {
          return true;
        }
      } else if (SrcOp->Op == OP_BFE) {
        const auto* Inner = SrcOp->C<IROp_Bfe>();
        const unsigned InnerMaxBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
        if (Inner->Width > 0 && static_cast<unsigned>(Inner->lsb) + Inner->Width <= InnerMaxBits &&
            static_cast<unsigned>(Bfe->lsb) + Bfe->Width <= Inner->Width && static_cast<unsigned>(Inner->lsb) + Bfe->lsb + Bfe->Width <= MaxBits) {
          return true;
        }
      } else if (SrcOp->Op == OP_LSHR) {
        const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
        uint64_t Amt = 0;
        if (TryGetConstValue(CurrentIR, SrcOp->C<IROp_Lshr>()->Src2, Amt) && Amt < SrcEmitBits &&
            Amt + Bfe->lsb + Bfe->Width <= std::min(MaxBits, SrcEmitBits)) {
          return true;
        }
      } else if (SrcOp->Op == OP_LSHL) {
        const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
        uint64_t Amt = 0;
        if (TryGetConstValue(CurrentIR, SrcOp->C<IROp_Lshl>()->Src2, Amt) && Amt < SrcEmitBits && Bfe->lsb >= Amt &&
            static_cast<unsigned>(Bfe->lsb) + Bfe->Width <= SrcEmitBits && static_cast<unsigned>(Bfe->lsb - Amt) + Bfe->Width <= MaxBits) {
          return true;
        }
      } else if (SrcOp->Op == OP_AND) {
        const OpSize AndEmitSize = (SrcOp->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
        const uint64_t AndEmitMask = SizeMask(AndEmitSize);
        const unsigned AndEmitBits = IR::OpSizeAsBits(AndEmitSize);
        uint64_t ConstMask = 0;
        if ((TryGetConstValue(CurrentIR, SrcOp->Args[1], ConstMask) || TryGetConstValue(CurrentIR, SrcOp->Args[0], ConstMask)) &&
            static_cast<unsigned>(Bfe->lsb) + Bfe->Width <= AndEmitBits && (FieldMask(Bfe->Width, Bfe->lsb) & ~(ConstMask & AndEmitMask)) == 0ULL) {
          return true;
        }
      }
    }
    if (Bfe->lsb != 0) {
      return false;
    }
    const uint64_t NeedUpper = Need & ~FieldMask(Bfe->Width, 0);
    if (NeedUpper == 0ULL) {
      return true;
    }
    if (!AllowKnownZero) {
      return false;
    }
    uint32_t SrcReg = MaxSRAGPRs;
    const uint64_t SrcUB = UpperBoundKnownZero(CurrentIR, Bfe->Src, SrcReg);
    if ((NeedUpper & ~SrcUB) == 0ULL) {
      if (SrcReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << SrcReg);
      } else {
        return true;
      }
    }
    return false;
  }
  case OP_SBFE: {
    const auto* Sbfe = Op->C<IROp_Sbfe>();
    if (Sbfe->Width == 0 || static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width > 64) {
      return false;
    }
    const unsigned MaxBits = (Op->Size == OpSize::i64Bit) ? 64U : 32U;
    if (!Sbfe->Src.IsInvalid() && !Sbfe->Src.IsImmediate()) {
      const auto* SrcOp = CurrentIR.GetOp<IROp_Header>(Sbfe->Src);
      if (IsValidBfi(SrcOp)) {
        const auto* Bfi = SrcOp->C<IROp_Bfi>();
        const uint64_t ExtMask = FieldMask(Sbfe->Width, Sbfe->lsb);
        if ((ExtMask & BfiModifiedMask(SrcOp)) == 0ULL) {
          return true;
        }
        if (Sbfe->lsb >= Bfi->lsb && static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width <= static_cast<unsigned>(Bfi->lsb) + Bfi->Width) {
          return true;
        }
      } else if (IsValidBfxil(SrcOp)) {
        const auto* Bfx = SrcOp->C<IROp_Bfxil>();
        const uint64_t ExtMask = FieldMask(Sbfe->Width, Sbfe->lsb);
        if ((ExtMask & BfxilModifiedMask(SrcOp)) == 0ULL) {
          return true;
        }
        if (static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width <= Bfx->Width) {
          return true;
        }
      } else if (SrcOp->Op == OP_BFE) {
        const auto* Inner = SrcOp->C<IROp_Bfe>();
        const unsigned InnerMaxBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
        if (Inner->Width > 0 && static_cast<unsigned>(Inner->lsb) + Inner->Width <= InnerMaxBits &&
            static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width <= Inner->Width &&
            static_cast<unsigned>(Inner->lsb) + Sbfe->lsb + Sbfe->Width <= MaxBits) {
          return true;
        }
      } else if (SrcOp->Op == OP_LSHR) {
        const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
        uint64_t Amt = 0;
        if (TryGetConstValue(CurrentIR, SrcOp->C<IROp_Lshr>()->Src2, Amt) && Amt < SrcEmitBits &&
            Amt + Sbfe->lsb + Sbfe->Width <= std::min(MaxBits, SrcEmitBits)) {
          return true;
        }
      } else if (SrcOp->Op == OP_LSHL) {
        const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
        uint64_t Amt = 0;
        if (TryGetConstValue(CurrentIR, SrcOp->C<IROp_Lshl>()->Src2, Amt) && Amt < SrcEmitBits && Sbfe->lsb >= Amt &&
            static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width <= SrcEmitBits && static_cast<unsigned>(Sbfe->lsb - Amt) + Sbfe->Width <= MaxBits) {
          return true;
        }
      } else if (SrcOp->Op == OP_AND) {
        const OpSize AndEmitSize = (SrcOp->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
        const uint64_t AndEmitMask = SizeMask(AndEmitSize);
        const unsigned AndEmitBits = IR::OpSizeAsBits(AndEmitSize);
        uint64_t ConstMask = 0;
        if ((TryGetConstValue(CurrentIR, SrcOp->Args[1], ConstMask) || TryGetConstValue(CurrentIR, SrcOp->Args[0], ConstMask)) &&
            static_cast<unsigned>(Sbfe->lsb) + Sbfe->Width <= AndEmitBits &&
            (FieldMask(Sbfe->Width, Sbfe->lsb) & ~(ConstMask & AndEmitMask)) == 0ULL) {
          return true;
        }
      }
    }
    if (Sbfe->lsb != 0) {
      return false;
    }
    const uint64_t NeedUpper = Need & ~FieldMask(Sbfe->Width, 0);
    if (NeedUpper == 0ULL) {
      return true;
    }
    if (!AllowKnownZero) {
      return false;
    }
    if (Sbfe->Width < 64) {
      uint32_t SrcReg = MaxSRAGPRs;
      const uint64_t SrcUB = UpperBoundKnownZero(CurrentIR, Sbfe->Src, SrcReg);
      if (((SrcUB & (1ULL << (Sbfe->Width - 1))) != 0ULL) && ((NeedUpper & ~SrcUB) == 0ULL)) {
        if (SrcReg < MaxSRAGPRs) {
          RegKZNeeded |= static_cast<uint16_t>(1U << SrcReg);
        } else {
          return true;
        }
      }
    }
    return false;
  }
  case OP_AND: {
    const OpSize EmitOpSize = (Op->Size >= OpSize::i32Bit && Op->Size <= OpSize::i64Bit) ? Op->Size : OpSize::i32Bit;
    const uint64_t EmitMask = SizeMask(EmitOpSize);
    uint64_t ConstMask = 0;
    OrderedNodeWrapper SrcWrap {};
    if (TryGetConstValue(CurrentIR, Op->Args[1], ConstMask)) {
      SrcWrap = Op->Args[0];
    } else if (TryGetConstValue(CurrentIR, Op->Args[0], ConstMask)) {
      SrcWrap = Op->Args[1];
    } else {
      return false;
    }
    const uint64_t NeedCleared = Need & ~(ConstMask & EmitMask);
    if (NeedCleared == 0ULL) {
      return true;
    }
    if (!AllowKnownZero) {
      return false;
    }
    uint32_t SrcReg = MaxSRAGPRs;
    const uint64_t SrcUB = UpperBoundKnownZero(CurrentIR, SrcWrap, SrcReg);
    if ((NeedCleared & ~SrcUB) == 0ULL) {
      if (SrcReg < MaxSRAGPRs) {
        RegKZNeeded |= static_cast<uint16_t>(1U << SrcReg);
      } else {
        return true;
      }
    }
    return false;
  }
  default: return false;
  }
}

constexpr uint32_t MaxCrossBlockBlocks = 256;
constexpr uint32_t MaxCrossBlockIters = 8;
constexpr uint32_t MaxTinyDiamondArmEmitOps = 5;

struct CFGBlockInfo {
  Ref Node {};
  IROp_Header* Header {};
  Ref ValidIntraTerminator {};
  uint32_t SuccBegin {0};
  uint32_t SuccCount {0};
  uint32_t PredCount {0};
  bool ExitsMultiblock {true};
  bool EndsWithIntraJump {false};
  bool HasCondJumpPred {false};
  bool HasUnknownEntry {false};
  bool IsTinyDiamondArm {false};
  bool PreserveBranchSpacing {false};
};

// Count non-metadata, non-SRA, non-Bfi host-emitting ops in a short conditional diamond arm
// (excluding its terminating intra-block Jump). Stops early once above MaxTinyDiamondArmEmitOps.
uint32_t CountDiamondArmEmitOps(const IRListView& CurrentIR, const CFGBlockInfo& Info) {
  const auto* Block = CurrentIR.GetOp<IROp_CodeBlock>(Info.Node);
  if (Block->Begin.IsInvalid() || Block->Last.IsInvalid()) {
    return MaxTinyDiamondArmEmitOps + 1;
  }
  uint32_t Count = 0;
  for (auto [CodeNode, IROp] : CurrentIR.GetCode(Info.Node)) {
    if (CodeNode == Info.ValidIntraTerminator) {
      continue;
    }
    const uint16_t Traits = OpTraits[IROp->Op];
    if (Traits & (TRAIT_SKIP | TRAIT_SRA_LOAD | TRAIT_SRA_STORE)) {
      continue;
    }
    if (IROp->Op == OP_GUESTOPCODE || IROp->Op == OP_BFI || IROp->Op == OP_BFXIL) {
      continue;
    }
    if (++Count > MaxTinyDiamondArmEmitOps) {
      return Count;
    }
  }
  return Count;
}

struct DfsFrame {
  uint32_t BlockID {};
  uint32_t NextSucc {};
};

using RegDemandArray = std::array<uint64_t, MaxSRAGPRs>;

constexpr RegDemandArray MakeAllDemanded() {
  RegDemandArray Arr {};
  Arr.fill(~0ULL);
  return Arr;
}

// Removes the ops of a block that nothing uses, and those that only they used.
void RemoveDeadCode(IREmitter* IREmit, const IRListView& CurrentIR, Ref BlockNode) {
  const auto* Block = CurrentIR.GetOp<IROp_CodeBlock>(BlockNode);
  const auto Begin = CurrentIR.at(Block->Begin);
  for (auto It = CurrentIR.at(Block->Last); It != Begin; --It) {
    const auto [CodeNode, IROp] = It();
    if ((OpTraits[IROp->Op] & TRAIT_PURE) && CodeNode->GetUses() == 0) {
      IREmit->Remove(CodeNode);
    }
  }
}

struct BlockInst {
  Ref Node {};
  IROp_Header* Op {};
  uint32_t ID {};
  bool Removed {false};
};

struct UseEntry {
  int32_t UserIdx {};
  uint8_t ArgIdx {};
};

struct UseLink {
  int32_t UserIdx {};
  int32_t Next {};
  uint8_t ArgIdx {};
};

struct ReaderLink {
  int32_t LoadIdx {};
  int32_t Next {};
};

enum class BypassAdjust : uint8_t {
  None,
  BfeLsb,
  BfxilLsb,
  ShiftLsrAmount,
  OrlshrAmount,
  LshrAmount,
};

struct PlannedBypass {
  int32_t UserIdx {};
  uint8_t ArgIdx {};
  int32_t TargetIdx {};
  BypassAdjust Adjust {BypassAdjust::None};
  uint8_t NewAmount {0};
};

class PartialRegisterBfiElimination final : public Pass {
public:
  void Run(IREmitter* IREmit) override;

private:
  enum class BlockWork : uint8_t {
    // No op that a pattern starts at. Dead code stays in such a block.
    NoCandidate,
    // There are such ops, but they and everything else stay.
    Nothing,
    // Ops that nothing uses have to go away, and no pattern matches.
    DeadCode,
    // Patterns can match.
    Rewrite,
  };

  void ComputeBlockLiveIn(const IRListView& CurrentIR, const CFGBlockInfo& Info, const RegDemandArray& LiveOut, RegDemandArray& OutLiveIn);
  void ComputeBlockLiveOutKZ(const IRListView& CurrentIR, const CFGBlockInfo& Info, const RegDemandArray& LiveInKZ, RegDemandArray& OutLiveOutKZ);
  bool ComputeCrossBlockDemanded(const IRListView& CurrentIR, uint32_t NumBlocks);
  BlockWork FindWork(const IRListView& CurrentIR, Ref BlockNode, const RegDemandArray& LiveOutDemanded, const RegDemandArray& LiveInKZ,
                     Ref ValidIntraTerminator, bool AllowKnownZero);

  // For FindWork and ComputeBlockLiveIn, by node ID: the bits of the result that something needs.
  // Always restored to all-zero after each call.
  fextl::vector<uint64_t> NeededBits;

  // Cross-block demanded-bits and forward KnownZero dataflow scratch storage (reused across
  // compiles; untouched on 1-block IR).
  fextl::vector<CFGBlockInfo> CFGBlocks;
  fextl::vector<uint32_t> SuccEdges;
  fextl::vector<uint32_t> PredHead;
  fextl::vector<std::pair<uint32_t, uint32_t>> PredEdges; // (PredBlockID, NextEdgeIdx)
  fextl::vector<RegDemandArray> LiveInDemanded;
  fextl::vector<RegDemandArray> LiveOutDemanded;
  fextl::vector<RegDemandArray> LiveInKnownZero;
  fextl::vector<RegDemandArray> LiveOutKnownZero;
  fextl::vector<uint8_t> Visited;
  fextl::vector<DfsFrame> DfsStack;
  fextl::vector<uint32_t> PostOrder;

  fextl::vector<BlockInst> Insts;
  fextl::vector<uint64_t> Demanded;
  fextl::vector<uint64_t> KnownZero;
  fextl::vector<int32_t> LoadSourceStoreIdx;
  fextl::vector<uint8_t> DemandIncreased;
  fextl::vector<int32_t> NodeToIdx;
  fextl::vector<uint32_t> NodeToIdxGen;
  uint32_t CurrentGen {0};

  // Per-block SRA StoreRegister/LoadRegister tracking within barrier-free regions.
  fextl::vector<int32_t> OverwrittenByStoreIdx;
  fextl::vector<int32_t> PrevStoreIdx;
  fextl::vector<int32_t> StoreReaderHead;
  fextl::vector<ReaderLink> StoreReaderLinks;
  fextl::vector<int32_t> UsesHead;
  fextl::vector<UseLink> UseLinks;
  fextl::vector<UseEntry> LiveUses;
  fextl::vector<PlannedBypass> ScratchPlan;

  int32_t LookupIdx(uint32_t ID) const {
    if (ID < NodeToIdxGen.size() && NodeToIdxGen[ID] == CurrentGen) {
      return NodeToIdx[ID];
    }
    return -1;
  }

  int32_t LookupWrapIdx(OrderedNodeWrapper Wrap) const {
    if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
      return -1;
    }
    return LookupIdx(Wrap.ID().Value);
  }
};

void PartialRegisterBfiElimination::ComputeBlockLiveIn(const IRListView& CurrentIR, const CFGBlockInfo& Info, const RegDemandArray& LiveOut,
                                                       RegDemandArray& OutLiveIn) {
  const IRListView View = CurrentIR;
  const auto* Block = View.GetOp<IROp_CodeBlock>(Info.Node);
  if (Block->Begin.IsInvalid() || Block->Last.IsInvalid()) {
    OutLiveIn = MakeAllDemanded();
    return;
  }

  uint64_t* const Needed = NeededBits.data();
  uint32_t MinDirty = UINT32_MAX;
  uint32_t MaxDirty = 0;

  auto MarkNeeded = [&](uint32_t ID, uint64_t Bits) {
    Needed[ID] |= Bits;
    MinDirty = std::min(MinDirty, ID);
    MaxDirty = std::max(MaxDirty, ID);
  };
  auto SetNeededAll = [&](uint32_t ID) {
    Needed[ID] = ~0ULL;
    MinDirty = std::min(MinDirty, ID);
    MaxDirty = std::max(MaxDirty, ID);
  };

  RegDemandArray NeededOfReg = LiveOut;
  const auto Begin = View.at(Block->Begin);

  for (auto It = View.at(Block->Last);; --It) {
    const auto [CodeNode, IROp] = It();
    const uint16_t Traits = OpTraits[IROp->Op];

    if (Traits & TRAIT_SKIP) {
      // No-op in backward scan.
    } else if (Traits & TRAIT_BARRIER_ONLY) {
      if ((IROp->Op == OP_GUESTOPCODE && !IROp->C<IROp_GuestOpcode>()->LeaveAtOnce) || CodeNode == Info.ValidIntraTerminator) {
        // Metadata marker or validated intra-multiblock jump: preserves NeededOfReg.
      } else {
        NeededOfReg.fill(~0ULL);
      }
    } else if (Traits & TRAIT_SRA_STORE) {
      uint32_t Reg = 0;
      const OrderedNodeWrapper Value = IROp->Args[0];
      if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
        const uint64_t RegNeed = NeededOfReg[Reg];
        if (!Value.IsInvalid() && !Value.IsImmediate()) {
          if (RegNeed == ~0ULL) {
            SetNeededAll(Value.ID().Value);
          } else if (RegNeed != 0ULL) {
            MarkNeeded(Value.ID().Value, RegNeed);
          }
        }
        NeededOfReg[Reg] = 0ULL;
      } else if (!Value.IsInvalid() && !Value.IsImmediate()) {
        SetNeededAll(Value.ID().Value);
      }
    } else if (Traits & TRAIT_SRA_LOAD) {
      uint32_t Reg = 0;
      if (IsSRAGPRLoad(IROp, Reg)) {
        NeededOfReg[Reg] |= Needed[View.GetID(CodeNode).Value];
      }
    } else {
      const uint64_t Need = (Traits & TRAIT_NEEDS_ID) ? Needed[View.GetID(CodeNode).Value] : 0ULL;
      if ((Traits & TRAIT_SIDE_EFFECTS) || Need != 0ULL) {
        const uint32_t NumArgs = (Traits & TRAIT_ARGS_MASK) >> TRAIT_ARGS_SHIFT;
        if (!(Traits & TRAIT_DEMAND)) {
          for (uint32_t a = 0; a < NumArgs; ++a) {
            const OrderedNodeWrapper Arg = IROp->Args[a];
            if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
              SetNeededAll(Arg.ID().Value);
            }
          }
        } else {
          for (uint32_t a = 0; a < NumArgs; ++a) {
            const OrderedNodeWrapper Arg = IROp->Args[a];
            if (Arg.IsInvalid() || Arg.IsImmediate()) {
              continue;
            }
            if (const uint64_t D = ComputeArgDemand(View, IROp, static_cast<uint8_t>(a), Need); D != 0ULL) {
              MarkNeeded(Arg.ID().Value, D);
            }
          }
        }
      }

      if ((Traits & TRAIT_BARRIER) && CodeNode != Info.ValidIntraTerminator) {
        NeededOfReg.fill(~0ULL);
      }
    }

    if (It == Begin) {
      break;
    }
  }

  if (MinDirty <= MaxDirty) {
    std::memset(Needed + MinDirty, 0, static_cast<size_t>(MaxDirty - MinDirty + 1U) * sizeof(uint64_t));
  }
  OutLiveIn = NeededOfReg;
}

void PartialRegisterBfiElimination::ComputeBlockLiveOutKZ(const IRListView& CurrentIR, const CFGBlockInfo& Info,
                                                          const RegDemandArray& LiveInKZ, RegDemandArray& OutLiveOutKZ) {
  const IRListView View = CurrentIR;
  const auto* Block = View.GetOp<IROp_CodeBlock>(Info.Node);
  if (Block->Begin.IsInvalid() || Block->Last.IsInvalid()) {
    OutLiveOutKZ.fill(0ULL);
    return;
  }

  // Reuse NeededBits as temporary per-node KnownZero storage (always zeroed back before returning).
  uint64_t* const NodeKZ = NeededBits.data();
  uint32_t MinDirty = UINT32_MAX;
  uint32_t MaxDirty = 0;

  auto SetNodeKZ = [&](uint32_t ID, uint64_t Val) {
    if (Val != 0ULL) {
      NodeKZ[ID] = Val;
      MinDirty = std::min(MinDirty, ID);
      MaxDirty = std::max(MaxDirty, ID);
    }
  };

  auto GetArgKZ = [&](OrderedNodeWrapper Arg) -> uint64_t {
    uint64_t C = 0;
    if (TryGetConstValue(View, Arg, C)) {
      return ~C;
    }
    if (Arg.IsInvalid() || Arg.IsImmediate()) {
      return 0ULL;
    }
    return NodeKZ[Arg.ID().Value];
  };

  RegDemandArray RegKZ = LiveInKZ;
  for (auto [CodeNode, IROp] : View.GetCode(Info.Node)) {
    const uint16_t Traits = OpTraits[IROp->Op];
    if (Traits & TRAIT_SKIP) {
      if (IROp->Op == OP_INLINECONSTANT) {
        SetNodeKZ(View.GetID(CodeNode).Value, ~IROp->C<IROp_InlineConstant>()->Constant);
      }
      continue;
    }
    if (Traits & TRAIT_BARRIER_ONLY) {
      if ((IROp->Op == OP_GUESTOPCODE && !IROp->C<IROp_GuestOpcode>()->LeaveAtOnce) || CodeNode == Info.ValidIntraTerminator) {
        continue;
      }
      if (Traits & TRAIT_KZ_CLOBBER) {
        RegKZ.fill(0ULL);
      }
      continue;
    }

    uint32_t Reg = 0;
    if ((Traits & TRAIT_SRA_LOAD) && IsSRAGPRLoad(IROp, Reg)) {
      SetNodeKZ(View.GetID(CodeNode).Value, RegKZ[Reg]);
    } else if ((Traits & TRAIT_SRA_STORE) && IsSRAGPRStore(CodeNode, IROp, Reg)) {
      RegKZ[Reg] = GetArgKZ(IROp->Args[0]);
    } else {
      if (Traits & TRAIT_NEEDS_ID) {
        SetNodeKZ(View.GetID(CodeNode).Value, ComputeKnownZero(View, IROp, GetArgKZ));
      }
      if ((Traits & TRAIT_KZ_CLOBBER) && CodeNode != Info.ValidIntraTerminator) {
        RegKZ.fill(0ULL);
      }
    }
  }

  if (MinDirty <= MaxDirty) {
    std::memset(NodeKZ + MinDirty, 0, static_cast<size_t>(MaxDirty - MinDirty + 1U) * sizeof(uint64_t));
  }
  OutLiveOutKZ = RegKZ;
}

bool PartialRegisterBfiElimination::ComputeCrossBlockDemanded(const IRListView& CurrentIR, uint32_t NumBlocks) {
  CFGBlocks.assign(NumBlocks, CFGBlockInfo {});
  SuccEdges.clear();

  uint32_t ActualBlockCount = 0;
  uint32_t EntryBlockID = UINT32_MAX;
  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
    const uint32_t ID = BlockIROp->ID;
    if (ID >= NumBlocks || CFGBlocks[ID].Node != nullptr) {
      return false;
    }
    CFGBlocks[ID].Node = BlockNode;
    CFGBlocks[ID].Header = BlockHeader;
    if (BlockIROp->EntryPoint) {
      CFGBlocks[ID].HasUnknownEntry = true;
    }
    if (EntryBlockID == UINT32_MAX || BlockIROp->EntryPoint) {
      if (EntryBlockID == UINT32_MAX || ID == 0) {
        EntryBlockID = ID;
      }
    }
    ++ActualBlockCount;
  }

  if (ActualBlockCount <= 1 || EntryBlockID == UINT32_MAX) {
    return false;
  }
  CFGBlocks[EntryBlockID].HasUnknownEntry = true;

  auto ResolveTargetBlock = [&](OrderedNodeWrapper Wrap, uint32_t& OutTargetID) -> bool {
    if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
      return false;
    }
    const auto* TargetHdr = CurrentIR.GetOp<IROp_Header>(Wrap);
    if (!TargetHdr || TargetHdr->Op != OP_CODEBLOCK) {
      return false;
    }
    OutTargetID = TargetHdr->C<IROp_CodeBlock>()->ID;
    return OutTargetID < NumBlocks && CFGBlocks[OutTargetID].Node != nullptr;
  };

  for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
    auto& Info = CFGBlocks[ID];
    if (!Info.Node) {
      continue;
    }
    Info.SuccBegin = static_cast<uint32_t>(SuccEdges.size());
    Info.SuccCount = 0;
    Info.ExitsMultiblock = true;
    Info.ValidIntraTerminator = nullptr;

    const auto* BlockIROp = Info.Header->C<IROp_CodeBlock>();
    if (BlockIROp->Begin.IsInvalid() || BlockIROp->Last.IsInvalid() || BlockIROp->Last == BlockIROp->Begin) {
      continue;
    }

    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    auto [LastNode, LastOp] = CodeLast();
    if (LastOp->Op == OP_ENDBLOCK) {
      if (CodeLast == CurrentIR.at(BlockIROp->Begin)) {
        continue;
      }
      --CodeLast;
      const auto [PrevNode, PrevOp] = CodeLast();
      LastNode = PrevNode;
      LastOp = PrevOp;
    }

    if (LastOp->Op == OP_JUMP) {
      uint32_t TargetID = 0;
      if (ResolveTargetBlock(LastOp->C<IROp_Jump>()->TargetBlock, TargetID)) {
        SuccEdges.push_back(TargetID);
        Info.SuccCount = 1;
        Info.ExitsMultiblock = false;
        Info.EndsWithIntraJump = true;
        Info.ValidIntraTerminator = LastNode;
      }
    } else if (LastOp->Op == OP_CONDJUMP) {
      const auto* CJ = LastOp->C<IROp_CondJump>();
      uint32_t TrueID = 0;
      uint32_t FalseID = 0;
      const bool ValidTrue = ResolveTargetBlock(CJ->TrueBlock, TrueID);
      const bool ValidFalse = ResolveTargetBlock(CJ->FalseBlock, FalseID);
      if (ValidTrue && ValidFalse) {
        SuccEdges.push_back(TrueID);
        if (FalseID != TrueID) {
          SuccEdges.push_back(FalseID);
        }
        Info.SuccCount = static_cast<uint32_t>(SuccEdges.size()) - Info.SuccBegin;
        Info.ExitsMultiblock = false;
        Info.ValidIntraTerminator = LastNode;
      } else {
        if (ValidTrue) {
          CFGBlocks[TrueID].HasUnknownEntry = true;
        }
        if (ValidFalse) {
          CFGBlocks[FalseID].HasUnknownEntry = true;
        }
      }
    } else if (LastOp->Op == OP_SWITCHJUMP) {
      const auto* SJ = LastOp->C<IROp_SwitchJump>();
      uint32_t FallbackID = 0;
      bool AllValid = ResolveTargetBlock(SJ->FallbackBlock, FallbackID);
      auto AddUniqueSucc = [&](uint32_t TargetID) {
        for (uint32_t k = Info.SuccBegin; k < SuccEdges.size(); ++k) {
          if (SuccEdges[k] == TargetID) {
            return;
          }
        }
        SuccEdges.push_back(TargetID);
      };
      if (AllValid) {
        AddUniqueSucc(FallbackID);
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(SJ)) {
          uint32_t TargetID = 0;
          if (!ResolveTargetBlock(Target, TargetID)) {
            AllValid = false;
            break;
          }
          AddUniqueSucc(TargetID);
        }
      }
      if (AllValid) {
        Info.SuccCount = static_cast<uint32_t>(SuccEdges.size()) - Info.SuccBegin;
        Info.ExitsMultiblock = false;
        Info.ValidIntraTerminator = LastNode;
      } else {
        if (ResolveTargetBlock(SJ->FallbackBlock, FallbackID)) {
          CFGBlocks[FallbackID].HasUnknownEntry = true;
        }
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(SJ)) {
          uint32_t TargetID = 0;
          if (ResolveTargetBlock(Target, TargetID)) {
            CFGBlocks[TargetID].HasUnknownEntry = true;
          }
        }
        SuccEdges.resize(Info.SuccBegin);
      }
    } else if (LastOp->Op == OP_EXITFUNCTION) {
      uint32_t CallRetID = 0;
      if (ResolveTargetBlock(LastOp->C<IROp_ExitFunction>()->CallReturnBlock, CallRetID)) {
        CFGBlocks[CallRetID].HasUnknownEntry = true;
      }
    }
  }

  // Build post-order (successors before predecessors) via iterative DFS so acyclic CFGs converge in 1 pass.
  Visited.assign(NumBlocks, 0);
  PostOrder.clear();
  PostOrder.reserve(ActualBlockCount);
  DfsStack.clear();

  auto RunDfsFrom = [&](uint32_t StartID) {
    if (!CFGBlocks[StartID].Node || Visited[StartID]) {
      return;
    }
    Visited[StartID] = 1;
    DfsStack.push_back(DfsFrame {.BlockID = StartID, .NextSucc = 0});
    while (!DfsStack.empty()) {
      auto& Frame = DfsStack.back();
      const auto& Info = CFGBlocks[Frame.BlockID];
      if (Frame.NextSucc < Info.SuccCount) {
        const uint32_t SuccID = SuccEdges[Info.SuccBegin + Frame.NextSucc++];
        if (!Visited[SuccID]) {
          Visited[SuccID] = 1;
          DfsStack.push_back(DfsFrame {.BlockID = SuccID, .NextSucc = 0});
        }
      } else {
        PostOrder.push_back(Frame.BlockID);
        DfsStack.pop_back();
      }
    }
  };

  RunDfsFrom(EntryBlockID);
  for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
    if (CFGBlocks[ID].Node && !Visited[ID]) {
      CFGBlocks[ID].HasUnknownEntry = true;
    }
  }
  for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
    RunDfsFrom(ID);
  }

  // Monotone backward fixpoint starting from bottom (0ULL). Any non-convergence falls back to all ~0ULL.
  LiveInDemanded.assign(NumBlocks, RegDemandArray {});
  LiveOutDemanded.assign(NumBlocks, MakeAllDemanded());

  for (uint32_t Iter = 0; Iter < MaxCrossBlockIters; ++Iter) {
    bool AnyChanged = false;
    for (const uint32_t B : PostOrder) {
      const auto& Info = CFGBlocks[B];
      RegDemandArray NewLiveOut {};
      if (Info.ExitsMultiblock) {
        NewLiveOut = MakeAllDemanded();
      } else {
        for (uint32_t k = 0; k < Info.SuccCount; ++k) {
          const auto& SuccIn = LiveInDemanded[SuccEdges[Info.SuccBegin + k]];
          for (size_t r = 0; r < MaxSRAGPRs; ++r) {
            NewLiveOut[r] |= SuccIn[r];
          }
        }
      }

      if (Iter > 0 && NewLiveOut == LiveOutDemanded[B]) {
        continue;
      }

      LiveOutDemanded[B] = NewLiveOut;
      RegDemandArray NewLiveIn {};
      ComputeBlockLiveIn(CurrentIR, Info, NewLiveOut, NewLiveIn);
      if (NewLiveIn != LiveInDemanded[B]) {
        LiveInDemanded[B] = NewLiveIn;
        AnyChanged = true;
      }
    }

    if (!AnyChanged) {
      PredHead.assign(NumBlocks, UINT32_MAX);
      PredEdges.clear();
      PredEdges.reserve(SuccEdges.size());
      for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
        const auto& Info = CFGBlocks[ID];
        if (!Info.Node || Info.ExitsMultiblock) {
          continue;
        }
        const bool IsCondJump = Info.ValidIntraTerminator && CurrentIR.GetOp<IROp_Header>(Info.ValidIntraTerminator)->Op == OP_CONDJUMP;
        for (uint32_t k = 0; k < Info.SuccCount; ++k) {
          const uint32_t SuccID = SuccEdges[Info.SuccBegin + k];
          auto& Succ = CFGBlocks[SuccID];
          ++Succ.PredCount;
          if (IsCondJump) {
            Succ.HasCondJumpPred = true;
          }
          const uint32_t EdgeIdx = static_cast<uint32_t>(PredEdges.size());
          PredEdges.emplace_back(ID, PredHead[SuccID]);
          PredHead[SuccID] = EdgeIdx;
        }
      }

      // Monotone forward KnownZero greatest-fixpoint (RPO = reverse PostOrder, meet = &).
      // Blocks with unknown external entry (EntryBlockID, EntryPoint, CallReturnBlock,
      // zero internal predecessors, or targets of partially-invalid branches) are pinned to 0ULL.
      // After 2 exact iterations, any still-descending register mask is widened monotonically
      // downward along x86 partial-register boundaries (~0xFF -> ~0xFFFF -> ~0xFFFFFFFF -> 0) so
      // induction variables (e.g. `inc rcx` carrying 1 bit/iter) converge in <= 6 iterations
      // without forcing unrelated registers (e.g. zero-extended `al` indices) to abort.
      // Any non-convergence conservatively resets LiveInKnownZero to all 0ULL.
      auto WidenKnownZero = [](uint64_t Mask) constexpr -> uint64_t {
        if ((Mask & ~0xFFULL) == ~0xFFULL) {
          return ~0xFFULL;
        }
        if ((Mask & ~0xFFFFULL) == ~0xFFFFULL) {
          return ~0xFFFFULL;
        }
        if ((Mask & ~0xFFFFFFFFULL) == ~0xFFFFFFFFULL) {
          return ~0xFFFFFFFFULL;
        }
        return 0ULL;
      };
      constexpr uint32_t MaxKZIters = 12;
      LiveInKnownZero.assign(NumBlocks, RegDemandArray {});
      LiveOutKnownZero.assign(NumBlocks, MakeAllDemanded());
      for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
        if (!CFGBlocks[ID].Node || CFGBlocks[ID].PredCount == 0) {
          CFGBlocks[ID].HasUnknownEntry = true;
        }
      }
      bool KZConverged = false;
      for (uint32_t KZIter = 0; KZIter < MaxKZIters; ++KZIter) {
        bool KZChanged = false;
        for (size_t idx = PostOrder.size(); idx-- > 0;) {
          const uint32_t B = PostOrder[idx];
          const auto& Info = CFGBlocks[B];
          RegDemandArray NewIn {};
          if (!Info.HasUnknownEntry) {
            NewIn = MakeAllDemanded();
            for (uint32_t E = PredHead[B]; E != UINT32_MAX; E = PredEdges[E].second) {
              const auto& PredOut = LiveOutKnownZero[PredEdges[E].first];
              for (size_t r = 0; r < MaxSRAGPRs; ++r) {
                NewIn[r] &= PredOut[r];
              }
            }
          }
          if (KZIter > 0 && NewIn == LiveInKnownZero[B]) {
            continue;
          }
          LiveInKnownZero[B] = NewIn;
          RegDemandArray NewOut {};
          ComputeBlockLiveOutKZ(CurrentIR, Info, NewIn, NewOut);
          auto& CurOut = LiveOutKnownZero[B];
          for (size_t r = 0; r < MaxSRAGPRs; ++r) {
            // Rewrites may discard any undemanded bits, including a zero extension.
            // Successors can only rely on zeros the predecessor must preserve.
            uint64_t Next = NewOut[r] & CurOut[r] & LiveOutDemanded[B][r];
            if (Next != CurOut[r]) {
              if (KZIter >= 2) {
                Next = WidenKnownZero(Next);
              }
              CurOut[r] = Next;
              KZChanged = true;
            }
          }
        }
        if (!KZChanged) {
          KZConverged = true;
          break;
        }
      }
      if (!KZConverged) {
        LiveInKnownZero.assign(NumBlocks, RegDemandArray {});
      }

      // Guard tiny internal conditional diamond/triangle arms from speculative local KnownZero /
      // dead-overwritten-store elision that would collapse branch-to-branch spacing below ~16-20B
      // and pack conditional, merge, and loop-latch branches into one 64B fetch group. Cross-block
      // demanded-bits Bfi/Bfxil elimination still runs normally on these blocks.
      for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
        auto& Info = CFGBlocks[ID];
        if (!Info.Node || ID == EntryBlockID || !Info.EndsWithIntraJump || Info.PredCount != 1 || !Info.HasCondJumpPred) {
          continue;
        }
        const uint32_t TargetID = SuccEdges[Info.SuccBegin];
        if (CFGBlocks[TargetID].PredCount >= 2 && CountDiamondArmEmitOps(CurrentIR, Info) <= MaxTinyDiamondArmEmitOps) {
          Info.IsTinyDiamondArm = true;
          Info.PreserveBranchSpacing = true;
        }
      }

      // Also guard the CondJump header of a compact diamond/triangle feeding tiny diamond arm(s)
      // that reconverge at a merge block (PredCount >= 2), so shrinking the header cannot pull
      // a short-branch diamond loop across a 64B fetch-group alignment cliff while keeping full
      // cross-block demanded-bits Bfi/Bfxil elimination enabled.
      for (uint32_t ID = 0; ID < NumBlocks; ++ID) {
        auto& Info = CFGBlocks[ID];
        if (!Info.Node || Info.ExitsMultiblock || Info.SuccCount != 2 || !Info.ValidIntraTerminator ||
            CurrentIR.GetOp<IROp_Header>(Info.ValidIntraTerminator)->Op != OP_CONDJUMP) {
          continue;
        }
        const uint32_t Succ0 = SuccEdges[Info.SuccBegin];
        const uint32_t Succ1 = SuccEdges[Info.SuccBegin + 1];
        const bool Arm0 = CFGBlocks[Succ0].IsTinyDiamondArm;
        const bool Arm1 = CFGBlocks[Succ1].IsTinyDiamondArm;
        const bool CompactDiamond = Arm0 && Arm1 && SuccEdges[CFGBlocks[Succ0].SuccBegin] == SuccEdges[CFGBlocks[Succ1].SuccBegin];
        const bool CompactTriangle =
          (Arm0 && SuccEdges[CFGBlocks[Succ0].SuccBegin] == Succ1) || (Arm1 && SuccEdges[CFGBlocks[Succ1].SuccBegin] == Succ0);
        if (CompactDiamond || CompactTriangle) {
          Info.PreserveBranchSpacing = true;
        }
      }

      return true;
    }
  }

  return false;
}

// Finds out if the patterns can change anything in a block, with one look at each op and without lists of uses. This does what phase 2 of
// Run does, and stops at the first op that a pattern may change.
PartialRegisterBfiElimination::BlockWork
PartialRegisterBfiElimination::FindWork(const IRListView& CurrentIR, Ref BlockNode, const RegDemandArray& LiveOutDemanded,
                                        const RegDemandArray& LiveInKZ, Ref ValidIntraTerminator, bool AllowKnownZero) {
  // A copy that nothing else points to, so that the base pointers stay in registers.
  const IRListView View = CurrentIR;
  const auto* Block = View.GetOp<IROp_CodeBlock>(BlockNode);
  const auto Last = View.at(Block->Last);

  bool HasDeadCode = false;
  uint16_t RegStoredBeforeFirst = 0;
  if (AllowKnownZero) {
    for (uint32_t r = 0; r < MaxSRAGPRs; ++r) {
      if (LiveInKZ[r] != 0ULL) {
        RegStoredBeforeFirst |= static_cast<uint16_t>(1U << r);
      }
    }
  }

  // The first op that a pattern can match at. This can be before the first candidate: patterns also match at extracts of other bits than
  // the lowest ones, and at stores of shifted values.
  auto First = View.at(Block->Begin);
  bool FoundFirst = false;
  for (auto It = First;; ++It) {
    const auto [CodeNode, IROp] = It();
    const uint16_t Traits = OpTraits[IROp->Op];
    if (!FoundFirst) {
      FoundFirst = (Traits & TRAIT_PATTERN) || ((Traits & TRAIT_SRA_STORE) && IsShift(View.GetOp<IROp_Header>(IROp->Args[0])));
      First = It;
    }
    if ((Traits & TRAIT_PATTERN) && IsCandidate(IROp)) {
      break;
    }
    if (!FoundFirst && AllowKnownZero && (Traits & TRAIT_SRA_STORE)) {
      uint32_t Reg = 0;
      if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
        uint32_t ValReg = MaxSRAGPRs;
        if (UpperBoundKnownZero(View, IROp->Args[0], ValReg) != 0ULL) {
          RegStoredBeforeFirst |= static_cast<uint16_t>(1U << Reg);
        }
      }
    }
    HasDeadCode |= (Traits & TRAIT_PURE) && CodeNode->GetUses() == 0;
    if (It == Last) {
      return BlockWork::NoCandidate;
    }
  }

  uint64_t* const Needed = NeededBits.data();
  uint32_t MinDirty = UINT32_MAX;
  uint32_t MaxDirty = 0;

  auto MarkNeeded = [&](uint32_t ID, uint64_t Bits) {
    Needed[ID] |= Bits;
    MinDirty = std::min(MinDirty, ID);
    MaxDirty = std::max(MaxDirty, ID);
  };
  auto SetNeededAll = [&](uint32_t ID) {
    Needed[ID] = ~0ULL;
    MinDirty = std::min(MinDirty, ID);
    MaxDirty = std::max(MaxDirty, ID);
  };
  auto Finish = [&](BlockWork Res) -> BlockWork {
    if (MinDirty <= MaxDirty) {
      std::memset(Needed + MinDirty, 0, static_cast<size_t>(MaxDirty - MinDirty + 1U) * sizeof(uint64_t));
    }
    return Res;
  };

  // Overwritten tracks registers overwritten by a later store in the same barrier-free region of this block (for Pattern 1).
  // NeededOfReg tracks demanded bits for each static register, seeded from cross-block LiveOutDemanded.
  uint32_t Overwritten = 0;
  RegDemandArray NeededOfReg = LiveOutDemanded;
  uint16_t RegKZNeeded = 0;

  for (auto It = Last;; --It) {
    const auto [CodeNode, IROp] = It();
    const uint16_t Traits = OpTraits[IROp->Op];

    if (Traits & TRAIT_SKIP) {
      // No-op in backward scan (e.g. InlineConstant, InvalidateFlags).
    } else if (Traits & TRAIT_BARRIER_ONLY) {
      if ((IROp->Op == OP_GUESTOPCODE && !IROp->C<IROp_GuestOpcode>()->LeaveAtOnce) || CodeNode == ValidIntraTerminator) {
        // Metadata marker or validated intra-multiblock jump: preserves Overwritten and NeededOfReg.
      } else {
        Overwritten = 0;
        NeededOfReg.fill(~0ULL);
      }
    } else if (Traits & TRAIT_SRA_STORE) {
      uint32_t Reg = 0;
      const OrderedNodeWrapper Value = IROp->Args[0];
      if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
        const uint32_t RegBit = 1U << Reg;
        const auto* ValOp = View.GetOp<IROp_Header>(Value);
        if ((Overwritten & RegBit) && (IsValidBfi(ValOp) || IsValidBfxil(ValOp))) {
          // Pattern 1
          return Finish(BlockWork::Rewrite);
        }
        if (AllowKnownZero && (Overwritten & RegBit) && NeededOfReg[Reg] != 0ULL && IsShift(ValOp)) {
          const unsigned ShiftEmitBits = (ValOp->Size == OpSize::i64Bit) ? 64U : 32U;
          uint64_t Amt = 0;
          if (TryGetConstValue(View, ValOp->Args[1], Amt) && Amt < ShiftEmitBits) {
            return Finish(BlockWork::Rewrite);
          }
        }
        if (AllowKnownZero && (RegKZNeeded & RegBit) != 0) {
          uint32_t DummyReg = MaxSRAGPRs;
          if (UpperBoundKnownZero(View, Value, DummyReg) != 0ULL) {
            return Finish(BlockWork::Rewrite);
          }
        }
        const uint64_t RegNeed = NeededOfReg[Reg];
        if (!Value.IsInvalid() && !Value.IsImmediate()) {
          if (RegNeed == ~0ULL) {
            SetNeededAll(Value.ID().Value);
          } else if (RegNeed != 0ULL) {
            MarkNeeded(Value.ID().Value, RegNeed);
          }
        }
        Overwritten |= RegBit;
        NeededOfReg[Reg] = 0ULL;
      } else if (!Value.IsInvalid() && !Value.IsImmediate()) {
        SetNeededAll(Value.ID().Value);
      }
    } else if (Traits & TRAIT_SRA_LOAD) {
      if (CodeNode->GetUses() == 0) {
        HasDeadCode = true;
      } else {
        uint32_t Reg = 0;
        if (IsSRAGPRLoad(IROp, Reg)) {
          NeededOfReg[Reg] |= Needed[View.GetID(CodeNode).Value];
        }
      }
    } else {
      const uint64_t Need = (Traits & TRAIT_NEEDS_ID) ? Needed[View.GetID(CodeNode).Value] : 0ULL;

      if ((Traits & TRAIT_PURE) && CodeNode->GetUses() == 0) {
        HasDeadCode = true;
      } else if ((Traits & TRAIT_PATTERN) && MayRewrite(View, IROp, Need, RegKZNeeded, AllowKnownZero)) {
        return Finish(BlockWork::Rewrite);
      }

      if ((Traits & TRAIT_SIDE_EFFECTS) || Need != 0ULL) {
        const uint32_t NumArgs = (Traits & TRAIT_ARGS_MASK) >> TRAIT_ARGS_SHIFT;
        if (!(Traits & TRAIT_DEMAND)) {
          for (uint32_t a = 0; a < NumArgs; ++a) {
            const OrderedNodeWrapper Arg = IROp->Args[a];
            if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
              SetNeededAll(Arg.ID().Value);
            }
          }
        } else {
          const OpSize EmitOpSize = (IROp->Size >= OpSize::i32Bit && IROp->Size <= OpSize::i64Bit) ? IROp->Size : OpSize::i32Bit;
          const uint64_t EmitMask = SizeMask(EmitOpSize);
          switch (IROp->Op) {
          case OP_COPY: {
            const OrderedNodeWrapper Arg = IROp->Args[0];
            if (!Arg.IsInvalid() && !Arg.IsImmediate() && Need != 0ULL) {
              MarkNeeded(Arg.ID().Value, Need);
            }
            break;
          }
          case OP_XOR:
          case OP_NOT:
          case OP_NZCVSELECT: {
            const uint64_t D = Need & EmitMask;
            if (D != 0ULL) {
              for (uint32_t a = 0; a < NumArgs; ++a) {
                const OrderedNodeWrapper Arg = IROp->Args[a];
                if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
                  MarkNeeded(Arg.ID().Value, D);
                }
              }
            }
            break;
          }
          case OP_ADD:
          case OP_SUB:
          case OP_ADC:
          case OP_SBB:
          case OP_ADCZERO:
          case OP_MUL:
          case OP_UMUL:
          case OP_MULADD:
          case OP_MULSUB:
          case OP_NEG: {
            const uint64_t Masked = Need & EmitMask;
            const uint64_t D = (Masked == ~0ULL) ? ~0ULL : LowBitsClosure(Masked);
            if (D != 0ULL) {
              for (uint32_t a = 0; a < NumArgs; ++a) {
                const OrderedNodeWrapper Arg = IROp->Args[a];
                if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
                  MarkNeeded(Arg.ID().Value, D);
                }
              }
            }
            break;
          }
          case OP_ADDNZCV:
          case OP_SUBNZCV:
          case OP_SUBSHIFTNZCV:
          case OP_TESTNZ:
          case OP_TESTZ: {
            const uint64_t D = SizeMask(IROp->Size);
            for (uint32_t a = 0; a < NumArgs; ++a) {
              const OrderedNodeWrapper Arg = IROp->Args[a];
              if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
                MarkNeeded(Arg.ID().Value, D);
              }
            }
            break;
          }
          case OP_SUBEXTNZCV: {
            const auto* Ext = IROp->C<IROp_SubExtNZCV>();
            if (!Ext->Src1.IsInvalid() && !Ext->Src1.IsImmediate()) {
              MarkNeeded(Ext->Src1.ID().Value, SizeMask(IROp->Size));
            }
            if (!Ext->Src2.IsInvalid() && !Ext->Src2.IsImmediate()) {
              MarkNeeded(Ext->Src2.ID().Value, SizeMask(Ext->ExtendSize));
            }
            break;
          }
          case OP_ADDWITHFLAGS:
          case OP_SUBWITHFLAGS: {
            for (uint32_t a = 0; a < NumArgs; ++a) {
              const OrderedNodeWrapper Arg = IROp->Args[a];
              if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
                MarkNeeded(Arg.ID().Value, EmitMask);
              }
            }
            break;
          }
          case OP_STOREMEM:
          case OP_STOREMEMTSO: {
            const bool IsTSO = (IROp->Op == OP_STOREMEMTSO);
            const RegClass Class = IsTSO ? IROp->C<IROp_StoreMemTSO>()->Class : IROp->C<IROp_StoreMem>()->Class;
            const MemOffsetType OffsetType = IsTSO ? IROp->C<IROp_StoreMemTSO>()->OffsetType : IROp->C<IROp_StoreMem>()->OffsetType;
            const uint64_t ValDemand = (Class == RegClass::GPR) ? SizeMask(IROp->Size) : ~0ULL;
            if (!IROp->Args[0].IsInvalid() && !IROp->Args[0].IsImmediate()) {
              MarkNeeded(IROp->Args[0].ID().Value, ValDemand);
            }
            if (NumArgs > 1 && !IROp->Args[1].IsInvalid() && !IROp->Args[1].IsImmediate()) {
              SetNeededAll(IROp->Args[1].ID().Value);
            }
            if (NumArgs > 2 && !IROp->Args[2].IsInvalid() && !IROp->Args[2].IsImmediate()) {
              const bool NarrowOffset = (!IsTSO || Class == RegClass::FPR) && IROp->Size != OpSize::i256Bit &&
                                        (OffsetType == MemOffsetType::UXTW || OffsetType == MemOffsetType::SXTW);
              if (NarrowOffset) {
                MarkNeeded(IROp->Args[2].ID().Value, 0xFFFFFFFFULL);
              } else {
                SetNeededAll(IROp->Args[2].ID().Value);
              }
            }
            break;
          }
          case OP_STORECONTEXT: {
            if (!IROp->Args[0].IsInvalid() && !IROp->Args[0].IsImmediate()) {
              const uint64_t D = (IROp->C<IROp_StoreContext>()->Class == RegClass::GPR) ? SizeMask(IROp->Size) : ~0ULL;
              MarkNeeded(IROp->Args[0].ID().Value, D);
            }
            break;
          }
          case OP_BFE: {
            const auto* Bfe = IROp->C<IROp_Bfe>();
            const uint64_t D = (Bfe->Width == 0 || static_cast<unsigned>(Bfe->lsb) + Bfe->Width > 64) ?
                                 ~0ULL :
                                 ((Need & FieldMask(Bfe->Width, 0)) << Bfe->lsb);
            if (D != 0ULL && !IROp->Args[0].IsInvalid() && !IROp->Args[0].IsImmediate()) {
              MarkNeeded(IROp->Args[0].ID().Value, D);
            }
            break;
          }
          case OP_BFI: {
            if (!IsValidBfi(IROp)) {
              for (uint32_t a = 0; a < NumArgs; ++a) {
                if (!IROp->Args[a].IsInvalid() && !IROp->Args[a].IsImmediate()) {
                  SetNeededAll(IROp->Args[a].ID().Value);
                }
              }
            } else {
              const auto* Bfi = IROp->C<IROp_Bfi>();
              const uint64_t MaskedOut = Need & SizeMask(IROp->Size);
              const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
              const uint64_t DestD = MaskedOut & ~FM;
              const uint64_t SrcD = (MaskedOut & FM) >> Bfi->lsb;
              if (DestD != 0ULL && !IROp->Args[IROp_Bfi::Dest_Index].IsInvalid() && !IROp->Args[IROp_Bfi::Dest_Index].IsImmediate()) {
                MarkNeeded(IROp->Args[IROp_Bfi::Dest_Index].ID().Value, DestD);
              }
              if (SrcD != 0ULL && !IROp->Args[IROp_Bfi::Src_Index].IsInvalid() && !IROp->Args[IROp_Bfi::Src_Index].IsImmediate()) {
                MarkNeeded(IROp->Args[IROp_Bfi::Src_Index].ID().Value, SrcD);
              }
            }
            break;
          }
          default: {
            for (uint32_t a = 0; a < NumArgs; ++a) {
              const OrderedNodeWrapper Arg = IROp->Args[a];
              if (Arg.IsInvalid() || Arg.IsImmediate()) {
                continue;
              }
              if (const uint64_t D = ComputeArgDemand(View, IROp, static_cast<uint8_t>(a), Need); D != 0ULL) {
                MarkNeeded(Arg.ID().Value, D);
              }
            }
            break;
          }
          }
        }
      }

      if ((Traits & TRAIT_BARRIER) && CodeNode != ValidIntraTerminator) {
        Overwritten = 0;
        NeededOfReg.fill(~0ULL);
      }
    }

    if (It == First) {
      if (AllowKnownZero && (RegKZNeeded & RegStoredBeforeFirst) != 0) {
        return Finish(BlockWork::Rewrite);
      }
      return Finish(HasDeadCode ? BlockWork::DeadCode : BlockWork::Nothing);
    }
  }
}

void PartialRegisterBfiElimination::Run(IREmitter* IREmit) {
  FEXCORE_PROFILE_SCOPED("PassManager::PartialRegisterBfiElimination");

  auto CurrentIR = IREmit->ViewIR();
  const uint32_t SSACount = CurrentIR.GetSSACount();
  if (SSACount == 0) {
    return;
  }

  const auto* Header = CurrentIR.GetHeader();
#if !defined(ASSERTIONS_ENABLED) || !ASSERTIONS_ENABLED
  if (!Header->HasPartialRegCandidate) {
    return;
  }
#endif

  bool SizedNeeded = false;
  bool SizedRewriteScratch = false;

  auto EnsureNeededSized = [&]() {
    if (!SizedNeeded) {
      if (NeededBits.size() < SSACount) {
        NeededBits.resize(SSACount, 0ULL);
      }
      SizedNeeded = true;
    }
  };

  // Run cross-block backward demanded-bits dataflow only on multi-block IR with candidates.
  // Single-block IR skips all CFG work with zero compile-time overhead.
  bool HasCrossBlockDemanded = false;
  const uint32_t HeaderBlockCount = Header->BlockCount;
  if (HeaderBlockCount > 1 && HeaderBlockCount <= MaxCrossBlockBlocks && Header->HasPartialRegCandidate) {
    EnsureNeededSized();
    HasCrossBlockDemanded = ComputeCrossBlockDemanded(CurrentIR, HeaderBlockCount);
  }

  constexpr RegDemandArray AllDemanded = MakeAllDemanded();
  constexpr RegDemandArray NoKnownZero {};

  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
    const uint8_t PartialFlags = BlockIROp->PartialRegFlags;
    const bool SkipByDFE = !Header->HasPartialRegCandidate || ((PartialFlags & 0x80U) && !(PartialFlags & 0x01U));
#if !defined(ASSERTIONS_ENABLED) || !ASSERTIONS_ENABLED
    if (SkipByDFE) {
      continue;
    }
#endif

    EnsureNeededSized();

    const uint32_t BlockID = BlockIROp->ID;
    const bool UseCrossBlock = HasCrossBlockDemanded && BlockID < LiveOutDemanded.size();
    const RegDemandArray& BlockLiveOut = UseCrossBlock ? LiveOutDemanded[BlockID] : AllDemanded;
    const RegDemandArray& BlockLiveInKZ = (UseCrossBlock && BlockID < LiveInKnownZero.size()) ? LiveInKnownZero[BlockID] : NoKnownZero;
    const Ref ValidIntraTerminator = UseCrossBlock ? CFGBlocks[BlockID].ValidIntraTerminator : nullptr;
    const bool AllowKnownZero = !(UseCrossBlock && CFGBlocks[BlockID].PreserveBranchSpacing);

    const BlockWork Work = FindWork(CurrentIR, BlockNode, BlockLiveOut, BlockLiveInKZ, ValidIntraTerminator, AllowKnownZero);
    LOGMAN_THROW_A_FMT(!SkipByDFE || Work == BlockWork::NoCandidate, "DFE missed a PartialRegisterBfiElimination candidate");
    if (Work == BlockWork::NoCandidate) {
      continue;
    }
    if (Work == BlockWork::DeadCode) {
      RemoveDeadCode(IREmit, CurrentIR, BlockNode);
      continue;
    }
#if !defined(ASSERTIONS_ENABLED) || !ASSERTIONS_ENABLED
    // With assertions, go on, to see at the end that there really is nothing.
    if (Work == BlockWork::Nothing) {
      continue;
    }
#endif

    if (!SizedRewriteScratch) {
      if (NodeToIdx.size() < SSACount) {
        NodeToIdx.resize(SSACount, -1);
        NodeToIdxGen.resize(SSACount, 0);
      }
      SizedRewriteScratch = true;
    }

    Insts.clear();
    for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
      Insts.push_back(BlockInst {
        .Node = CodeNode,
        .Op = IROp,
        .ID = CurrentIR.GetID(CodeNode).Value,
        .Removed = false,
      });
    }

    if (++CurrentGen == 0) {
      std::fill(NodeToIdxGen.begin(), NodeToIdxGen.end(), 0);
      CurrentGen = 1;
    }

    const int32_t M = static_cast<int32_t>(Insts.size());
    Demanded.assign(M, 0ULL);
    KnownZero.assign(M, 0ULL);
    LoadSourceStoreIdx.assign(M, -1);
    DemandIncreased.assign(M, 0);
    OverwrittenByStoreIdx.assign(M, -1);
    PrevStoreIdx.assign(M, -1);
    StoreReaderHead.assign(M, -1);
    StoreReaderLinks.clear();
    UsesHead.assign(M, -1);
    UseLinks.clear();
    for (int32_t i = 0; i < M; ++i) {
      const uint32_t ID = Insts[i].ID;
      if (ID < NodeToIdx.size()) {
        NodeToIdx[ID] = i;
        NodeToIdxGen[ID] = CurrentGen;
      }
    }

    auto AddUseLink = [&](int32_t TargetIdx, int32_t UserIdx, uint8_t ArgIdx) {
      const int32_t LinkIdx = static_cast<int32_t>(UseLinks.size());
      UseLinks.push_back(UseLink {.UserIdx = UserIdx, .Next = UsesHead[TargetIdx], .ArgIdx = ArgIdx});
      UsesHead[TargetIdx] = LinkIdx;
    };

    auto GetArgKZ = [&](OrderedNodeWrapper Arg) -> uint64_t {
      uint64_t C = 0;
      if (TryGetConstValue(CurrentIR, Arg, C)) {
        return ~C;
      }
      const int32_t Idx = LookupWrapIdx(Arg);
      return (Idx >= 0 && !Insts[Idx].Removed) ? KnownZero[Idx] : 0ULL;
    };

    // Phase 1: Forward scan to build barrier-free region StoreRegister/LoadRegister
    // def-use chains, per-node SSA use lists, and forward KnownZero bitmasks.
    std::array<int32_t, MaxSRAGPRs> ActiveStore {};
    ActiveStore.fill(-1);
    std::array<uint64_t, MaxSRAGPRs> RegKnownZero = AllowKnownZero ? BlockLiveInKZ : NoKnownZero;

    for (int32_t i = 0; i < M; ++i) {
      const auto& Inst = Insts[i];
      const IROp_Header* Op = Inst.Op;
      const uint16_t Traits = OpTraits[Op->Op];

      if (Traits & TRAIT_SKIP) {
        if (AllowKnownZero && Op->Op == OP_INLINECONSTANT) {
          KnownZero[i] = ~Op->C<IROp_InlineConstant>()->Constant;
        }
        continue;
      }
      if (Traits & TRAIT_BARRIER_ONLY) {
        if ((Op->Op == OP_GUESTOPCODE && !Op->C<IROp_GuestOpcode>()->LeaveAtOnce) || Inst.Node == ValidIntraTerminator) {
          continue;
        }
        ActiveStore.fill(-1);
        if (Traits & TRAIT_KZ_CLOBBER) {
          RegKnownZero.fill(0ULL);
        }
        continue;
      }

      // Record explicit SSA uses for every op in the block.
      const uint32_t NumArgs = (Traits & TRAIT_ARGS_MASK) >> TRAIT_ARGS_SHIFT;
      for (uint32_t a = 0; a < NumArgs; ++a) {
        const OrderedNodeWrapper Arg = Op->Args[a];
        if (Arg.IsInvalid() || Arg.IsImmediate()) {
          continue;
        }
        const int32_t ArgIdx = LookupIdx(Arg.ID().Value);
        if (ArgIdx >= 0) {
          AddUseLink(ArgIdx, i, static_cast<uint8_t>(a));
        }
      }

      uint32_t Reg = 0;
      if ((Traits & TRAIT_SRA_LOAD) && IsSRAGPRLoad(Op, Reg)) {
        if (ActiveStore[Reg] >= 0) {
          const int32_t LinkIdx = static_cast<int32_t>(StoreReaderLinks.size());
          StoreReaderLinks.push_back(ReaderLink {.LoadIdx = i, .Next = StoreReaderHead[ActiveStore[Reg]]});
          StoreReaderHead[ActiveStore[Reg]] = LinkIdx;
          LoadSourceStoreIdx[i] = ActiveStore[Reg];
        }
        if (AllowKnownZero) {
          KnownZero[i] = RegKnownZero[Reg];
        }
      } else if ((Traits & TRAIT_SRA_STORE) && IsSRAGPRStore(Inst.Node, Op, Reg)) {
        if (ActiveStore[Reg] >= 0) {
          OverwrittenByStoreIdx[ActiveStore[Reg]] = i;
          PrevStoreIdx[i] = ActiveStore[Reg];
        }
        ActiveStore[Reg] = i;
        if (AllowKnownZero) {
          RegKnownZero[Reg] = GetArgKZ(Op->Args[0]);
        }
      } else {
        if (AllowKnownZero) {
          KnownZero[i] = ComputeKnownZero(CurrentIR, Op, GetArgKZ);
        }
        if ((Traits & TRAIT_BARRIER) && Inst.Node != ValidIntraTerminator) {
          // Barrier: break all StoreRegister chains so guest GPR state stays exact at every
          // faulting op, LeaveAtOnce, or control-flow exit.
          ActiveStore.fill(-1);
        }
        if ((Traits & TRAIT_KZ_CLOBBER) && Inst.Node != ValidIntraTerminator) {
          // Only clear forward KnownZero state on ops that may actually clobber SRA GPRs.
          RegKnownZero.fill(0ULL);
        }
      }
    }

    // Phase 2: Backward demanded-bits propagation across the entire block,
    // seeded from cross-block LiveOutDemanded.
    RegDemandArray DemandedReg = BlockLiveOut;

    for (int32_t i = M - 1; i >= 0; --i) {
      const auto& Inst = Insts[i];
      const IROp_Header* Op = Inst.Op;
      const uint16_t Traits = OpTraits[Op->Op];

      if (Traits & TRAIT_SKIP) {
        continue;
      }
      if (Traits & TRAIT_BARRIER_ONLY) {
        if ((Op->Op == OP_GUESTOPCODE && !Op->C<IROp_GuestOpcode>()->LeaveAtOnce) || Inst.Node == ValidIntraTerminator) {
          continue;
        }
        DemandedReg.fill(~0ULL);
        continue;
      }

      uint32_t Reg = 0;
      if ((Traits & TRAIT_SRA_STORE) && IsSRAGPRStore(Inst.Node, Op, Reg)) {
        const uint64_t Need = DemandedReg[Reg];
        Demanded[i] = Need;
        const OrderedNodeWrapper Val = Op->Args[0];
        if (!Val.IsInvalid() && !Val.IsImmediate()) {
          const int32_t ValIdx = LookupIdx(Val.ID().Value);
          if (ValIdx >= 0) {
            Demanded[ValIdx] |= Need;
          }
        }
        DemandedReg[Reg] = 0ULL;
        continue;
      }

      if ((Traits & TRAIT_SRA_LOAD) && IsSRAGPRLoad(Op, Reg)) {
        DemandedReg[Reg] |= Demanded[i];
        continue;
      }

      const uint64_t Need = Demanded[i];
      if ((Traits & TRAIT_SIDE_EFFECTS) || Need != 0ULL) {
        const uint32_t NumArgs = (Traits & TRAIT_ARGS_MASK) >> TRAIT_ARGS_SHIFT;
        for (uint32_t a = 0; a < NumArgs; ++a) {
          const OrderedNodeWrapper Arg = Op->Args[a];
          if (Arg.IsInvalid() || Arg.IsImmediate()) {
            continue;
          }
          const int32_t ArgIdx = LookupIdx(Arg.ID().Value);
          if (ArgIdx < 0) {
            continue;
          }
          const uint64_t ArgDemand = (Traits & TRAIT_DEMAND) ? ComputeArgDemand(CurrentIR, Op, static_cast<uint8_t>(a), Need) : ~0ULL;
          Demanded[ArgIdx] |= ArgDemand;
        }
      }

      if ((Traits & TRAIT_BARRIER) && Inst.Node != ValidIntraTerminator) {
        DemandedReg.fill(~0ULL);
      }
    }

    // Helper: verify that our tracked live uses match Node->GetUses() exactly.
    auto CollectLiveUses = [&](int32_t NodeIdx, fextl::vector<UseEntry>& OutUses) -> bool {
      OutUses.clear();
      const uint32_t TargetID = Insts[NodeIdx].ID;
      for (int32_t Link = UsesHead[NodeIdx]; Link >= 0; Link = UseLinks[Link].Next) {
        const UseLink& U = UseLinks[Link];
        if (Insts[U.UserIdx].Removed) {
          continue;
        }
        const OrderedNodeWrapper ArgWrap = Insts[U.UserIdx].Op->Args[U.ArgIdx];
        if (ArgWrap.IsInvalid() || ArgWrap.IsImmediate() || ArgWrap.ID().Value != TargetID) {
          continue;
        }
        OutUses.push_back(UseEntry {.UserIdx = U.UserIdx, .ArgIdx = U.ArgIdx});
      }
      return OutUses.size() == Insts[NodeIdx].Node->GetUses();
    };

    auto ReplaceAllTrackedUses = [&](int32_t OldIdx, int32_t NewIdx, const fextl::vector<UseEntry>& LiveUsesVec) {
      Ref NewNode = Insts[NewIdx].Node;
      for (const UseEntry& U : LiveUsesVec) {
        IREmit->ReplaceNodeArgument(Insts[U.UserIdx].Node, U.ArgIdx, NewNode);
        AddUseLink(NewIdx, U.UserIdx, U.ArgIdx);
      }
    };

    auto RemoveInst = [&](int32_t Idx) {
      if (!Insts[Idx].Removed) {
        Insts[Idx].Removed = true;
        IREmit->Remove(Insts[Idx].Node);
      }
    };

    auto CanRemoveDeadPure = [&](int32_t Idx) -> bool {
      if (Insts[Idx].Removed) {
        return false;
      }
      const IROps OpCode = Insts[Idx].Op->Op;
      return (OpTraits[OpCode] & TRAIT_PURE) && Insts[Idx].Node->GetUses() == 0;
    };

    // Propagate demand increases caused by KnownZero eliminations transitively to earlier
    // producers in the backward sweep so no earlier node sees stale under-approximated demand.
    auto IncreaseDemand = [&](int32_t Idx, uint64_t Extra) {
      if (Idx < 0 || Insts[Idx].Removed) {
        return;
      }
      const uint64_t Updated = Demanded[Idx] | Extra;
      if (Updated != Demanded[Idx]) {
        Demanded[Idx] = Updated;
        DemandIncreased[Idx] = 1;
      }
    };

    auto PropagateDemandIfIncreased = [&](int32_t Idx) {
      if (Insts[Idx].Removed || !DemandIncreased[Idx]) {
        return;
      }
      DemandIncreased[Idx] = 0;
      const IROp_Header* Op = Insts[Idx].Op;
      const uint16_t Traits = OpTraits[Op->Op];
      const uint64_t Need = Demanded[Idx];
      uint32_t Reg = 0;

      if ((Traits & TRAIT_SRA_LOAD) && IsSRAGPRLoad(Op, Reg)) {
        const int32_t SrcStoreIdx = LoadSourceStoreIdx[Idx];
        if (SrcStoreIdx >= 0 && !Insts[SrcStoreIdx].Removed) {
          IncreaseDemand(SrcStoreIdx, Need);
          IncreaseDemand(LookupWrapIdx(Insts[SrcStoreIdx].Op->Args[0]), Need);
        }
        return;
      }

      if ((Traits & TRAIT_SRA_STORE) && IsSRAGPRStore(Insts[Idx].Node, Op, Reg)) {
        IncreaseDemand(LookupWrapIdx(Op->Args[0]), Need);
        return;
      }

      const uint32_t NumArgs = (Traits & TRAIT_ARGS_MASK) >> TRAIT_ARGS_SHIFT;
      for (uint32_t a = 0; a < NumArgs; ++a) {
        const int32_t ArgIdx = LookupWrapIdx(Op->Args[a]);
        if (ArgIdx < 0) {
          continue;
        }
        const uint64_t ArgDemand = (Traits & TRAIT_DEMAND) ? ComputeArgDemand(CurrentIR, Op, static_cast<uint8_t>(a), Need) : ~0ULL;
        IncreaseDemand(ArgIdx, ArgDemand);
      }
    };

    // Eliminating a zero-offset Bfe/Sbfe/And extends SrcIdx's live range to the
    // latest live user of NodeIdx. Avoid doing so when SrcIdx would otherwise die
    // at an in-place destructive consumer (Bfi/Bfxil Dest or CAS Expected) before
    // MaxUserIdx, which would prevent RA from coalescing that consumer in place.
    auto WouldBreakCoalescing = [&](int32_t NodeIdx, int32_t SrcIdx, const fextl::vector<UseEntry>& NodeLiveUses) -> bool {
      int32_t MaxUserIdx = -1;
      for (const UseEntry& U : NodeLiveUses) {
        MaxUserIdx = std::max(MaxUserIdx, U.UserIdx);
      }
      if (MaxUserIdx <= SrcIdx) {
        return false;
      }

      const uint32_t SrcID = Insts[SrcIdx].ID;
      int32_t EarliestDestructive = M;
      int32_t MaxOtherSrcUse = -1;
      for (int32_t Link = UsesHead[SrcIdx]; Link >= 0; Link = UseLinks[Link].Next) {
        const UseLink& U = UseLinks[Link];
        if (Insts[U.UserIdx].Removed) {
          continue;
        }
        const IROp_Header* UserOp = Insts[U.UserIdx].Op;
        const OrderedNodeWrapper ArgWrap = UserOp->Args[U.ArgIdx];
        if (ArgWrap.IsInvalid() || ArgWrap.IsImmediate() || ArgWrap.ID().Value != SrcID) {
          continue;
        }
        if (U.UserIdx != NodeIdx) {
          MaxOtherSrcUse = std::max(MaxOtherSrcUse, U.UserIdx);
        }
        const bool IsDestructive =
          ((UserOp->Op == OP_BFI || UserOp->Op == OP_BFXIL) && U.ArgIdx == 0) ||
          (UserOp->Op == OP_CAS && U.ArgIdx == IROp_CAS::Expected_Index);
        if (IsDestructive) {
          EarliestDestructive = std::min(EarliestDestructive, U.UserIdx);
        }
      }

      if (EarliestDestructive < MaxUserIdx && MaxOtherSrcUse <= EarliestDestructive) {
        return true;
      }

      uint32_t SrcReg = 0;
      if (IsSRAGPRLoad(Insts[SrcIdx].Op, SrcReg)) {
        for (int32_t k = SrcIdx + 1; k < MaxUserIdx; ++k) {
          if (Insts[k].Removed) {
            continue;
          }
          uint32_t StoreReg = 0;
          if (IsSRAGPRStore(Insts[k].Node, Insts[k].Op, StoreReg) && StoreReg == SrcReg) {
            if (MaxOtherSrcUse <= k) {
              return true;
            }
            break;
          }
        }
      }

      return false;
    };

    // Remove a dead intra-block overwritten StoreRegister when all readers in its region are dead.
    // Strictly intra-block (OverwrittenByStoreIdx[i] >= 0 guarantees a later store in the same
    // barrier-free region) and only called after ChangedAny is already true so FindWork stays exact.
    auto TryRemoveDeadOverwrittenStore = [&](int32_t StoreIdx) -> bool {
      const int32_t NextStore = OverwrittenByStoreIdx[StoreIdx];
      if (NextStore < 0 || Insts[NextStore].Removed) {
        return false;
      }
      for (int32_t RLink = StoreReaderHead[StoreIdx]; RLink >= 0; RLink = StoreReaderLinks[RLink].Next) {
        const int32_t LoadIdx = StoreReaderLinks[RLink].LoadIdx;
        if (!Insts[LoadIdx].Removed && Insts[LoadIdx].Node->GetUses() > 0) {
          return false;
        }
      }
      for (int32_t RLink = StoreReaderHead[StoreIdx]; RLink >= 0; RLink = StoreReaderLinks[RLink].Next) {
        const int32_t LoadIdx = StoreReaderLinks[RLink].LoadIdx;
        if (!Insts[LoadIdx].Removed && Insts[LoadIdx].Node->GetUses() == 0) {
          RemoveInst(LoadIdx);
        }
      }
      if (PrevStoreIdx[StoreIdx] >= 0) {
        OverwrittenByStoreIdx[PrevStoreIdx[StoreIdx]] = NextStore;
        PrevStoreIdx[NextStore] = PrevStoreIdx[StoreIdx];
      }
      RemoveInst(StoreIdx);
      return true;
    };

    // A low-field insert into a zero base needs no read of the old register.
    // Keep the same SSA definition so earlier stores can see the dead reader in this sweep.
    auto RewriteAsExtract = [&](int32_t Idx, int32_t DestIdx, int32_t SrcIdx, uint8_t Width, uint8_t Lsb) {
      static_assert(sizeof(IROp_Bfe) <= sizeof(IROp_Bfi) && sizeof(IROp_Bfe) <= sizeof(IROp_Bfxil));
      auto* Op = Insts[Idx].Op;
      const auto Src = Op->Args[1];
      Insts[DestIdx].Node->RemoveUse();
      Op->Op = OP_BFE;
      auto* Extract = Op->CW<IROp_Bfe>();
      Extract->Src = Src;
      Extract->Width = Width;
      Extract->lsb = Lsb;

      // The source moved from argument one to zero. The stale Dest link is
      // ignored by CollectLiveUses because the two producers are distinct.
      for (int32_t Link = UsesHead[SrcIdx]; Link >= 0; Link = UseLinks[Link].Next) {
        auto& U = UseLinks[Link];
        if (U.UserIdx == Idx && U.ArgIdx == 1) {
          U.ArgIdx = 0;
          break;
        }
      }

      // A high-byte source (e.g. MOV AL, BH) is initially a right shift.
      // Only read the original register if the whole field survives that shift.
      const auto* SrcOp = Insts[SrcIdx].Op;
      if (SrcOp->Op == OP_LSHR && Insts[SrcIdx].Node->GetUses() == 1) {
        const auto* Shift = SrcOp->C<IROp_Lshr>();
        uint64_t Amount {};
        const unsigned Bits = std::min(IR::OpSizeAsBits(Op->Size), IR::OpSizeAsBits(SrcOp->Size));
        if (TryGetConstValue(CurrentIR, Shift->Src2, Amount) && Amount < Bits && Amount + Lsb + Width <= Bits) {
          const int32_t Input = LookupWrapIdx(Shift->Src1);
          LiveUses.clear();
          LiveUses.push_back(UseEntry {.UserIdx = Idx, .ArgIdx = 0});
          if (Input >= 0 && !Insts[Input].Removed && IsGPRNode(Insts[Input].Op) && !WouldBreakCoalescing(SrcIdx, Input, LiveUses)) {
            Extract->lsb = Lsb + Amount;
            IREmit->ReplaceNodeArgument(Insts[Idx].Node, 0, Insts[Input].Node);
            if (Input != DestIdx) {
              // Otherwise the original argument-zero link is live again.
              AddUseLink(Input, Idx, 0);
            }
            IncreaseDemand(Input, ComputeArgDemand(CurrentIR, Op, 0, Demanded[Idx]));
          }
        }
      }
    };

    auto MakeInlineConstBefore = [&](Ref Anchor, uint64_t Val) -> Ref {
      IREmit->SetWriteCursorBefore(Anchor);
      Ref ConstNode = IREmit->_InlineConstant(Val);
      CurrentIR = IREmit->ViewIR();
      if (NeededBits.size() < CurrentIR.GetSSACount()) {
        NeededBits.resize(CurrentIR.GetSSACount(), 0ULL);
      }
      return ConstNode;
    };

    bool ChangedAny = false;
    bool Pattern1AdjustedBfe = false;
    bool Pattern1AdjustedZeroShift = false;

    // Phase 3: Backward rewrite pass collapsing redundant Bfi StoreRegister chains
    // and direct SSA Bfi/Bfe/Sbfe/And nodes using Demanded and KnownZero.
    for (int32_t i = M - 1; i >= 0; --i) {
      if (Insts[i].Removed) {
        continue;
      }

      IROp_Header* Op = Insts[i].Op;
      uint32_t Reg = 0;

      do {
        // Pattern 1: Overwritten StoreRegister(r, Bfi/Bfxil) within a barrier-free region.
        if (IsSRAGPRStore(Insts[i].Node, Op, Reg) && OverwrittenByStoreIdx[i] >= 0) {
          const int32_t BfiIdx = LookupWrapIdx(Op->Args[0]);
          const bool IsStoreBfi = (BfiIdx >= 0 && !Insts[BfiIdx].Removed && IsValidBfi(Insts[BfiIdx].Op) && Insts[BfiIdx].Node->GetUses() == 1);
          const bool IsStoreBfxil =
            (!IsStoreBfi && BfiIdx >= 0 && !Insts[BfiIdx].Removed && IsValidBfxil(Insts[BfiIdx].Op) && Insts[BfiIdx].Node->GetUses() == 1);
          if (IsStoreBfi || IsStoreBfxil) {
            const OrderedNodeWrapper DestWrap = IsStoreBfi ? Insts[BfiIdx].Op->C<IROp_Bfi>()->Dest : Insts[BfiIdx].Op->C<IROp_Bfxil>()->Dest;
            const OrderedNodeWrapper SrcWrap = IsStoreBfi ? Insts[BfiIdx].Op->C<IROp_Bfi>()->Src : Insts[BfiIdx].Op->C<IROp_Bfxil>()->Src;
            const uint8_t FieldW = IsStoreBfi ? Insts[BfiIdx].Op->C<IROp_Bfi>()->Width : Insts[BfiIdx].Op->C<IROp_Bfxil>()->Width;
            const uint8_t FieldLsb = IsStoreBfi ? Insts[BfiIdx].Op->C<IROp_Bfi>()->lsb : 0U;
            const uint8_t SrcExtractLsb = IsStoreBfi ? 0U : Insts[BfiIdx].Op->C<IROp_Bfxil>()->lsb;
            const int32_t DestIdx = LookupWrapIdx(DestWrap);
            const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
            if (DestIdx >= 0 && SrcIdx >= 0 && !Insts[DestIdx].Removed && !Insts[SrcIdx].Removed && IsGPRNode(Insts[DestIdx].Op) &&
                IsGPRNode(Insts[SrcIdx].Op)) {
              const uint64_t FM = FieldMask(FieldW, FieldLsb);
              const uint64_t MM = IsStoreBfi ? BfiModifiedMask(Insts[BfiIdx].Op) : BfxilModifiedMask(Insts[BfiIdx].Op);
              const int32_t NextStore = OverwrittenByStoreIdx[i];

              ScratchPlan.clear();
              bool AllBypassable = true;

              for (int32_t RLink = StoreReaderHead[i]; RLink >= 0; RLink = StoreReaderLinks[RLink].Next) {
                const int32_t LoadIdx = StoreReaderLinks[RLink].LoadIdx;
                if (Insts[LoadIdx].Removed) {
                  continue;
                }
                if (!CollectLiveUses(LoadIdx, LiveUses)) {
                  AllBypassable = false;
                  break;
                }
                for (const UseEntry& U : LiveUses) {
                  // Do not extend a bypassed LoadRegister across the overwriting StoreRegister.
                  if (U.UserIdx >= NextStore) {
                    AllBypassable = false;
                    break;
                  }
                  const IROp_Header* UserOp = Insts[U.UserIdx].Op;
                  const uint64_t EdgeMask = ComputeArgDemand(CurrentIR, UserOp, U.ArgIdx, Demanded[U.UserIdx]);
                  if ((EdgeMask & MM) == 0ULL) {
                    ScratchPlan.push_back(PlannedBypass {
                      .UserIdx = U.UserIdx,
                      .ArgIdx = U.ArgIdx,
                      .TargetIdx = DestIdx,
                    });
                  } else if (FieldLsb == 0 && SrcExtractLsb == 0 && (EdgeMask & ~FM) == 0ULL) {
                    ScratchPlan.push_back(PlannedBypass {
                      .UserIdx = U.UserIdx,
                      .ArgIdx = U.ArgIdx,
                      .TargetIdx = SrcIdx,
                    });
                  } else if ((UserOp->Op == OP_BFE || UserOp->Op == OP_SBFE) && U.ArgIdx == 0) {
                    const uint8_t UserW = (UserOp->Op == OP_BFE) ? UserOp->C<IROp_Bfe>()->Width : UserOp->C<IROp_Sbfe>()->Width;
                    const uint8_t UserLsb = (UserOp->Op == OP_BFE) ? UserOp->C<IROp_Bfe>()->lsb : UserOp->C<IROp_Sbfe>()->lsb;
                    const unsigned UserMaxBits = (UserOp->Size == OpSize::i64Bit) ? 64U : 32U;
                    if (UserW > 0 && UserLsb >= FieldLsb && static_cast<unsigned>(UserLsb) + UserW <= static_cast<unsigned>(FieldLsb) + FieldW &&
                        static_cast<unsigned>(UserLsb - FieldLsb) + SrcExtractLsb + UserW <= UserMaxBits &&
                        (UserW < 64 || UserOp->Size == OpSize::i64Bit)) {
                      ScratchPlan.push_back(PlannedBypass {
                        .UserIdx = U.UserIdx,
                        .ArgIdx = U.ArgIdx,
                        .TargetIdx = SrcIdx,
                        .Adjust = BypassAdjust::BfeLsb,
                        .NewAmount = static_cast<uint8_t>((UserLsb - FieldLsb) + SrcExtractLsb),
                      });
                    } else {
                      AllBypassable = false;
                      break;
                    }
                  } else if (IsValidBfxil(UserOp) && U.ArgIdx == IROp_Bfxil::Src_Index) {
                    const auto* UserBfx = UserOp->C<IROp_Bfxil>();
                    const unsigned UserMaxBits = IR::OpSizeAsBits(UserOp->Size);
                    if (UserBfx->lsb >= FieldLsb && static_cast<unsigned>(UserBfx->lsb) + UserBfx->Width <= static_cast<unsigned>(FieldLsb) + FieldW &&
                        static_cast<unsigned>(UserBfx->lsb - FieldLsb) + SrcExtractLsb + UserBfx->Width <= UserMaxBits) {
                      ScratchPlan.push_back(PlannedBypass {
                        .UserIdx = U.UserIdx,
                        .ArgIdx = U.ArgIdx,
                        .TargetIdx = SrcIdx,
                        .Adjust = BypassAdjust::BfxilLsb,
                        .NewAmount = static_cast<uint8_t>((UserBfx->lsb - FieldLsb) + SrcExtractLsb),
                      });
                    } else {
                      AllBypassable = false;
                      break;
                    }
                  } else if (U.ArgIdx == 1 && (UserOp->Op == OP_ADDSHIFT || UserOp->Op == OP_SUBSHIFT || UserOp->Op == OP_ANDSHIFT ||
                                               UserOp->Op == OP_XORSHIFT || UserOp->Op == OP_XORNSHIFT)) {
                    ShiftType Shift {};
                    uint8_t ShiftAmount {};
                    GetShiftOpInfo(UserOp, Shift, ShiftAmount);
                    const OpSize UserEmitSize =
                      (UserOp->Size >= OpSize::i32Bit && UserOp->Size <= OpSize::i64Bit) ? UserOp->Size : OpSize::i32Bit;
                    const unsigned EmitBits = IR::OpSizeAsBits(UserEmitSize);
                    const uint64_t UserOut = Demanded[U.UserIdx] & SizeMask(UserEmitSize);
                    const uint64_t NeedShifted =
                      (UserOp->Op == OP_ADDSHIFT || UserOp->Op == OP_SUBSHIFT) ? LowBitsClosure(UserOut) : UserOut;
                    // Verify no demanded output bits come from LSR zero-fill above EmitBits
                    // and every demanded input bit falls strictly within Bfi/Bfxil's inserted field.
                    const bool ValidInShift = (Shift == ShiftType::LSR && ShiftAmount > 0) || (Shift == ShiftType::LSL && ShiftAmount == 0);
                    if (ValidInShift && ShiftAmount >= FieldLsb && ShiftAmount < EmitBits &&
                        (ShiftAmount == 0 || (NeedShifted >> (EmitBits - ShiftAmount)) == 0ULL) && ((NeedShifted << ShiftAmount) & ~FM) == 0ULL) {
                      const unsigned NewShift = static_cast<unsigned>(ShiftAmount - FieldLsb) + SrcExtractLsb;
                      if (NewShift < EmitBits && (NewShift == 0 || (NeedShifted >> (EmitBits - NewShift)) == 0ULL)) {
                        ScratchPlan.push_back(PlannedBypass {
                          .UserIdx = U.UserIdx,
                          .ArgIdx = U.ArgIdx,
                          .TargetIdx = SrcIdx,
                          .Adjust = BypassAdjust::ShiftLsrAmount,
                          .NewAmount = static_cast<uint8_t>(NewShift),
                        });
                      } else {
                        AllBypassable = false;
                        break;
                      }
                    } else {
                      AllBypassable = false;
                      break;
                    }
                  } else if (UserOp->Op == OP_ORLSHR && U.ArgIdx == 1) {
                    const uint8_t ShiftAmount = UserOp->C<IROp_Orlshr>()->BitShift;
                    const OpSize UserEmitSize = (UserOp->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
                    const unsigned EmitBits = IR::OpSizeAsBits(UserEmitSize);
                    const uint64_t NeedShifted = Demanded[U.UserIdx] & SizeMask(UserEmitSize);
                    if (ShiftAmount >= FieldLsb && ShiftAmount < EmitBits &&
                        (ShiftAmount == 0 || (NeedShifted >> (EmitBits - ShiftAmount)) == 0ULL) && ((NeedShifted << ShiftAmount) & ~FM) == 0ULL) {
                      const unsigned NewShift = static_cast<unsigned>(ShiftAmount - FieldLsb) + SrcExtractLsb;
                      if (NewShift < EmitBits && (NewShift == 0 || (NeedShifted >> (EmitBits - NewShift)) == 0ULL)) {
                        ScratchPlan.push_back(PlannedBypass {
                          .UserIdx = U.UserIdx,
                          .ArgIdx = U.ArgIdx,
                          .TargetIdx = SrcIdx,
                          .Adjust = BypassAdjust::OrlshrAmount,
                          .NewAmount = static_cast<uint8_t>(NewShift),
                        });
                      } else {
                        AllBypassable = false;
                        break;
                      }
                    } else {
                      AllBypassable = false;
                      break;
                    }
                  } else if (UserOp->Op == OP_LSHR && U.ArgIdx == 0) {
                    uint64_t ShiftAmt = 0;
                    const OpSize UserEmitSize = (UserOp->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
                    const unsigned EmitBits = IR::OpSizeAsBits(UserEmitSize);
                    const uint64_t UserOut = Demanded[U.UserIdx] & SizeMask(UserEmitSize);
                    if (TryGetConstValue(CurrentIR, UserOp->C<IROp_Lshr>()->Src2, ShiftAmt) && ShiftAmt >= FieldLsb && ShiftAmt < EmitBits &&
                        (ShiftAmt == 0 || (UserOut >> (EmitBits - ShiftAmt)) == 0ULL) && ((UserOut << ShiftAmt) & ~FM) == 0ULL) {
                      const unsigned NewShift = static_cast<unsigned>(ShiftAmt - FieldLsb) + SrcExtractLsb;
                      if (NewShift < EmitBits && (NewShift == 0 || (UserOut >> (EmitBits - NewShift)) == 0ULL)) {
                        ScratchPlan.push_back(PlannedBypass {
                          .UserIdx = U.UserIdx,
                          .ArgIdx = U.ArgIdx,
                          .TargetIdx = SrcIdx,
                          .Adjust = BypassAdjust::LshrAmount,
                          .NewAmount = static_cast<uint8_t>(NewShift),
                        });
                      } else {
                        AllBypassable = false;
                        break;
                      }
                    } else {
                      AllBypassable = false;
                      break;
                    }
                  } else {
                    AllBypassable = false;
                    break;
                  }
                }
                if (!AllBypassable) {
                  break;
                }
              }

              if (AllBypassable) {
                for (const PlannedBypass& P : ScratchPlan) {
                  if (P.Adjust == BypassAdjust::BfeLsb) {
                    if (Insts[P.UserIdx].Op->Op == OP_BFE) {
                      Insts[P.UserIdx].Op->CW<IROp_Bfe>()->lsb = P.NewAmount;
                    } else {
                      Insts[P.UserIdx].Op->CW<IROp_Sbfe>()->lsb = P.NewAmount;
                    }
                    if (P.NewAmount == 0) {
                      Pattern1AdjustedBfe = true;
                    }
                  } else if (P.Adjust == BypassAdjust::BfxilLsb) {
                    Insts[P.UserIdx].Op->CW<IROp_Bfxil>()->lsb = P.NewAmount;
                  } else if (P.Adjust == BypassAdjust::ShiftLsrAmount) {
                    SetShiftOpInfo(Insts[P.UserIdx].Op, (P.NewAmount == 0) ? ShiftType::LSL : ShiftType::LSR, P.NewAmount);
                  } else if (P.Adjust == BypassAdjust::OrlshrAmount) {
                    Insts[P.UserIdx].Op->CW<IROp_Orlshr>()->BitShift = P.NewAmount;
                  } else if (P.Adjust == BypassAdjust::LshrAmount) {
                    Ref NewAmtNode = MakeInlineConstBefore(Insts[P.UserIdx].Node, P.NewAmount);
                    IREmit->ReplaceNodeArgument(Insts[P.UserIdx].Node, IROp_Lshr::Src2_Index, NewAmtNode);
                    if (P.NewAmount == 0) {
                      Pattern1AdjustedZeroShift = true;
                    }
                  }
                  IREmit->ReplaceNodeArgument(Insts[P.UserIdx].Node, P.ArgIdx, Insts[P.TargetIdx].Node);
                  AddUseLink(P.TargetIdx, P.UserIdx, P.ArgIdx);
                  const uint64_t NewEdgeMask = ComputeArgDemand(CurrentIR, Insts[P.UserIdx].Op, P.ArgIdx, Demanded[P.UserIdx]);
                  IncreaseDemand(P.TargetIdx, NewEdgeMask);
                }

                for (int32_t RLink = StoreReaderHead[i]; RLink >= 0; RLink = StoreReaderLinks[RLink].Next) {
                  const int32_t LoadIdx = StoreReaderLinks[RLink].LoadIdx;
                  if (!Insts[LoadIdx].Removed && Insts[LoadIdx].Node->GetUses() == 0) {
                    RemoveInst(LoadIdx);
                  }
                }

                // Chain PrevStoreIdx's overwrite target directly to NextStore so
                // earlier stores in the same region can collapse in this same sweep.
                if (PrevStoreIdx[i] >= 0) {
                  OverwrittenByStoreIdx[PrevStoreIdx[i]] = NextStore;
                  PrevStoreIdx[NextStore] = PrevStoreIdx[i];
                }

                RemoveInst(i);
                RemoveInst(BfiIdx);
                ChangedAny = true;
                break;
              }
            }
          } else if (AllowKnownZero && BfiIdx >= 0 && !Insts[BfiIdx].Removed && Insts[BfiIdx].Node->GetUses() == 1 &&
                     (Insts[BfiIdx].Op->Op == OP_LSHR || Insts[BfiIdx].Op->Op == OP_LSHL)) {
            // Pattern 1 (shift-extract): Overwritten StoreRegister(r, Lshr/Lshl(Src, Amt)) whose
            // readers are all Bfe/Sbfe extracts that fall strictly inside the surviving bits of Src.
            const IROp_Header* ShiftOp = Insts[BfiIdx].Op;
            const bool IsRightShift = (ShiftOp->Op == OP_LSHR);
            const unsigned ShiftEmitBits = (ShiftOp->Size == OpSize::i64Bit) ? 64U : 32U;
            uint64_t Amt = 0;
            const int32_t ShiftSrcIdx = LookupWrapIdx(ShiftOp->Args[0]);
            if (TryGetConstValue(CurrentIR, ShiftOp->Args[1], Amt) && Amt < ShiftEmitBits && ShiftSrcIdx >= 0 &&
                !Insts[ShiftSrcIdx].Removed && IsGPRNode(Insts[ShiftSrcIdx].Op)) {
              const int32_t NextStore = OverwrittenByStoreIdx[i];
              ScratchPlan.clear();
              bool AllBypassable = true;
              for (int32_t RLink = StoreReaderHead[i]; RLink >= 0; RLink = StoreReaderLinks[RLink].Next) {
                const int32_t LoadIdx = StoreReaderLinks[RLink].LoadIdx;
                if (Insts[LoadIdx].Removed) {
                  continue;
                }
                if (!CollectLiveUses(LoadIdx, LiveUses)) {
                  AllBypassable = false;
                  break;
                }
                for (const UseEntry& U : LiveUses) {
                  if (U.UserIdx >= NextStore) {
                    AllBypassable = false;
                    break;
                  }
                  const IROp_Header* UserOp = Insts[U.UserIdx].Op;
                  if ((UserOp->Op == OP_BFE || UserOp->Op == OP_SBFE) && U.ArgIdx == 0) {
                    const uint8_t UserW = (UserOp->Op == OP_BFE) ? UserOp->C<IROp_Bfe>()->Width : UserOp->C<IROp_Sbfe>()->Width;
                    const uint8_t UserLsb = (UserOp->Op == OP_BFE) ? UserOp->C<IROp_Bfe>()->lsb : UserOp->C<IROp_Sbfe>()->lsb;
                    const unsigned UserMaxBits = (UserOp->Size == OpSize::i64Bit) ? 64U : 32U;
                    if (UserW > 0 && static_cast<unsigned>(UserLsb) + UserW <= 64) {
                      if (IsRightShift && Amt + UserLsb + UserW <= std::min(UserMaxBits, ShiftEmitBits)) {
                        ScratchPlan.push_back(PlannedBypass {
                          .UserIdx = U.UserIdx,
                          .ArgIdx = U.ArgIdx,
                          .TargetIdx = ShiftSrcIdx,
                          .Adjust = BypassAdjust::BfeLsb,
                          .NewAmount = static_cast<uint8_t>(Amt + UserLsb),
                        });
                        continue;
                      }
                      if (!IsRightShift && UserLsb >= Amt && static_cast<unsigned>(UserLsb) + UserW <= ShiftEmitBits &&
                          static_cast<unsigned>(UserLsb - Amt) + UserW <= UserMaxBits) {
                        ScratchPlan.push_back(PlannedBypass {
                          .UserIdx = U.UserIdx,
                          .ArgIdx = U.ArgIdx,
                          .TargetIdx = ShiftSrcIdx,
                          .Adjust = BypassAdjust::BfeLsb,
                          .NewAmount = static_cast<uint8_t>(UserLsb - Amt),
                        });
                        continue;
                      }
                    }
                  }
                  AllBypassable = false;
                  break;
                }
                if (!AllBypassable) {
                  break;
                }
              }

              if (AllBypassable && !ScratchPlan.empty()) {
                for (const PlannedBypass& P : ScratchPlan) {
                  if (Insts[P.UserIdx].Op->Op == OP_BFE) {
                    Insts[P.UserIdx].Op->CW<IROp_Bfe>()->lsb = P.NewAmount;
                  } else {
                    Insts[P.UserIdx].Op->CW<IROp_Sbfe>()->lsb = P.NewAmount;
                  }
                  if (P.NewAmount == 0) {
                    Pattern1AdjustedBfe = true;
                  }
                  IREmit->ReplaceNodeArgument(Insts[P.UserIdx].Node, P.ArgIdx, Insts[P.TargetIdx].Node);
                  AddUseLink(P.TargetIdx, P.UserIdx, P.ArgIdx);
                  const uint64_t NewEdgeMask = ComputeArgDemand(CurrentIR, Insts[P.UserIdx].Op, P.ArgIdx, Demanded[P.UserIdx]);
                  IncreaseDemand(P.TargetIdx, NewEdgeMask);
                }

                for (int32_t RLink = StoreReaderHead[i]; RLink >= 0; RLink = StoreReaderLinks[RLink].Next) {
                  const int32_t LoadIdx = StoreReaderLinks[RLink].LoadIdx;
                  if (!Insts[LoadIdx].Removed && Insts[LoadIdx].Node->GetUses() == 0) {
                    RemoveInst(LoadIdx);
                  }
                }

                if (PrevStoreIdx[i] >= 0) {
                  OverwrittenByStoreIdx[PrevStoreIdx[i]] = NextStore;
                  PrevStoreIdx[NextStore] = PrevStoreIdx[i];
                }

                RemoveInst(i);
                RemoveInst(BfiIdx);
                ChangedAny = true;
                break;
              }
            }
          }
          if (AllowKnownZero && ChangedAny) {
            TryRemoveDeadOverwrittenStore(i);
          }
          break;
        }

        // Pattern 2: Direct SSA Bfi simplification and elimination (Demanded + KnownZero).
        if (IsValidBfi(Op)) {
          if (Insts[i].Node->GetUses() == 0) {
            RemoveInst(i);
            ChangedAny = true;
            break;
          }
          const auto* Bfi = Op->C<IROp_Bfi>();
          const int32_t DestIdx = LookupWrapIdx(Bfi->Dest);
          const int32_t SrcIdx = LookupWrapIdx(Bfi->Src);
          if (DestIdx >= 0 && SrcIdx >= 0 && !Insts[DestIdx].Removed && !Insts[SrcIdx].Removed && IsGPRNode(Insts[DestIdx].Op) &&
              IsGPRNode(Insts[SrcIdx].Op)) {
            const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
            const uint64_t MM = BfiModifiedMask(Op);
            const uint64_t EmitMask = SizeMask(Op->Size);
            const uint64_t Need = Demanded[i];
            const uint64_t DestKZ = KnownZero[DestIdx];
            const uint64_t SrcKZ = KnownZero[SrcIdx];

            // Identity collapse: Bfi(x, x, w, lsb=0) == x on 64-bit, or on 32-bit when upper 32 bits are dead/zero.
            const bool IdentityMatches = (Bfi->lsb == 0 && DestIdx == SrcIdx && ((Need & ~EmitMask & ~DestKZ) == 0ULL));

            // Prefer Dest when modified bits are dead or provably 0 in both Dest and Src.
            const uint64_t NeedMod = Need & MM;
            const uint64_t NeedSrcBits = (Need & FM) >> Bfi->lsb;
            const bool DestMatches = IdentityMatches || (((NeedMod & ~DestKZ) == 0ULL) && ((NeedSrcBits & ~SrcKZ) == 0ULL));

            // Collapse lsb==0 Bfi to Src when upper bits are dead or provably 0 in both Dest and Src.
            const uint64_t NeedUpper = Need & ~FM;
            const bool SrcMatches = (Bfi->lsb == 0) && (((NeedUpper & EmitMask) & ~DestKZ) == 0ULL) && ((NeedUpper & ~SrcKZ) == 0ULL);

            if (DestMatches) {
              if (CollectLiveUses(i, LiveUses)) {
                ReplaceAllTrackedUses(i, DestIdx, LiveUses);
                IncreaseDemand(DestIdx, Need);
                RemoveInst(i);
                ChangedAny = true;
                break;
              }
            } else if (SrcMatches) {
              if (CollectLiveUses(i, LiveUses)) {
                ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
                IncreaseDemand(SrcIdx, Need);
                RemoveInst(i);
                ChangedAny = true;
                break;
              }
            } else if (AllowKnownZero && NeedSrcBits && Bfi->lsb == 0 && DestIdx != SrcIdx && (NeedUpper & EmitMask & ~DestKZ) == 0ULL) {
              RewriteAsExtract(i, DestIdx, SrcIdx, Bfi->Width, Bfi->lsb);
              ChangedAny = true;
            } else if (AllowKnownZero && NeedSrcBits && Bfi->lsb > 0 && DestIdx != SrcIdx && (NeedUpper & EmitMask & ~DestKZ) == 0ULL) {
              // Shifted high-field insert into a known-zero base (e.g. `xor eax, eax; mov ah, bh/bl`):
              // 1) If Src is a matching Lshr(X, lsb), fold `((X >> lsb) & mask) << lsb` into `And(X, FM)`.
              // 2) Otherwise, if all demanded bits above `lsb + Width - 1` are provably 0 in Src,
              //    fold into `Lshl(Src, lsb)` (eliminates the RMW Dest dependency and dead zero base).
              bool RewroteHighField = false;
              const unsigned EmitBits = IR::OpSizeAsBits(Op->Size);
              const IROp_Header* SrcOp = Insts[SrcIdx].Op;
              if (SrcOp->Op == OP_LSHR && Bfi->Width < EmitBits) {
                const auto* Shift = SrcOp->C<IROp_Lshr>();
                const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
                uint64_t ShiftAmt = 0;
                if (TryGetConstValue(CurrentIR, Shift->Src2, ShiftAmt) && ShiftAmt == Bfi->lsb &&
                    static_cast<unsigned>(Bfi->lsb) + Bfi->Width <= SrcEmitBits) {
                  const int32_t XIdx = LookupWrapIdx(Shift->Src1);
                  LiveUses.clear();
                  LiveUses.push_back(UseEntry {.UserIdx = i, .ArgIdx = 0});
                  if (XIdx >= 0 && !Insts[XIdx].Removed && IsGPRNode(Insts[XIdx].Op) && !WouldBreakCoalescing(SrcIdx, XIdx, LiveUses)) {
                    static_assert(sizeof(IROp_And) <= sizeof(IROp_Bfi));
                    const OrderedNodeWrapper XWrap = Shift->Src1;
                    Ref MaskNode = MakeInlineConstBefore(Insts[i].Node, FM);
                    Insts[DestIdx].Node->RemoveUse();
                    Insts[SrcIdx].Node->RemoveUse();
                    Insts[XIdx].Node->AddUse();
                    MaskNode->AddUse();
                    Op->Op = OP_AND;
                    auto* AndOp = Op->CW<IROp_And>();
                    AndOp->Src1 = XWrap;
                    AndOp->Src2 = IREmit->WrapNode(MaskNode);
                    if (XIdx != DestIdx) {
                      AddUseLink(XIdx, i, 0);
                    }
                    IncreaseDemand(XIdx, Need & FM);
                    ChangedAny = true;
                    RewroteHighField = true;
                  }
                }
              }
              if (!RewroteHighField) {
                const uint64_t AboveField = (static_cast<unsigned>(Bfi->lsb) + Bfi->Width >= 64U) ?
                                              0ULL :
                                              ((Need & EmitMask) & ~FieldMask(static_cast<uint8_t>(Bfi->lsb + Bfi->Width), 0));
                if (((AboveField >> Bfi->lsb) & ~SrcKZ) == 0ULL) {
                  static_assert(sizeof(IROp_Lshl) <= sizeof(IROp_Bfi));
                  const OrderedNodeWrapper SrcWrap = Bfi->Src;
                  const uint8_t ShiftLsb = Bfi->lsb;
                  Ref ShiftAmtNode = MakeInlineConstBefore(Insts[i].Node, ShiftLsb);
                  Insts[DestIdx].Node->RemoveUse();
                  ShiftAmtNode->AddUse();
                  Op->Op = OP_LSHL;
                  auto* LshlOp = Op->CW<IROp_Lshl>();
                  LshlOp->Src1 = SrcWrap;
                  LshlOp->Src2 = IREmit->WrapNode(ShiftAmtNode);
                  for (int32_t Link = UsesHead[SrcIdx]; Link >= 0; Link = UseLinks[Link].Next) {
                    auto& U = UseLinks[Link];
                    if (U.UserIdx == i && U.ArgIdx == 1) {
                      U.ArgIdx = 0;
                      break;
                    }
                  }
                  IncreaseDemand(SrcIdx, (Need & EmitMask) >> ShiftLsb);
                  ChangedAny = true;
                }
              }
            } else if (IsValidBfi(Insts[DestIdx].Op) || IsValidBfxil(Insts[DestIdx].Op)) {
              // Overwritten-Dest SSA Bfi bypass: Bfi(Dest=Bfi/Bfxil(Orig, S1), S2) -> Bfi(Orig, S2).
              const uint64_t DestEdgeMask = ComputeArgDemand(CurrentIR, Op, IROp_Bfi::Dest_Index, Need);
              const bool PrevIsBfi = IsValidBfi(Insts[DestIdx].Op);
              const uint64_t PrevMM = PrevIsBfi ? BfiModifiedMask(Insts[DestIdx].Op) : BfxilModifiedMask(Insts[DestIdx].Op);
              if ((DestEdgeMask & PrevMM) == 0ULL) {
                const OrderedNodeWrapper OrigWrap = PrevIsBfi ? Insts[DestIdx].Op->C<IROp_Bfi>()->Dest : Insts[DestIdx].Op->C<IROp_Bfxil>()->Dest;
                const int32_t OrigIdx = LookupWrapIdx(OrigWrap);
                if (OrigIdx >= 0 && !Insts[OrigIdx].Removed && IsGPRNode(Insts[OrigIdx].Op)) {
                  IREmit->ReplaceNodeArgument(Insts[i].Node, IROp_Bfi::Dest_Index, Insts[OrigIdx].Node);
                  AddUseLink(OrigIdx, i, IROp_Bfi::Dest_Index);
                  IncreaseDemand(OrigIdx, DestEdgeMask);
                  ChangedAny = true;
                }
              }
            }
          }
          break;
        }

        // Pattern 2b: Redundant Bfxil simplification and elimination (Demanded + KnownZero).
        if (IsValidBfxil(Op)) {
          if (Insts[i].Node->GetUses() == 0) {
            RemoveInst(i);
            ChangedAny = true;
            break;
          }
          const auto* Bfx = Op->C<IROp_Bfxil>();
          const int32_t DestIdx = LookupWrapIdx(Bfx->Dest);
          const int32_t SrcIdx = LookupWrapIdx(Bfx->Src);
          if (DestIdx >= 0 && SrcIdx >= 0 && !Insts[DestIdx].Removed && !Insts[SrcIdx].Removed && IsGPRNode(Insts[DestIdx].Op) &&
              IsGPRNode(Insts[SrcIdx].Op)) {
            const uint64_t EmitMask = SizeMask(Op->Size);
            const uint64_t LowMask = FieldMask(Bfx->Width, 0);
            const uint64_t ModMask = LowMask | ~EmitMask;
            const uint64_t Need = Demanded[i];
            const uint64_t DestKZ = KnownZero[DestIdx];
            const uint64_t SrcKZ = KnownZero[SrcIdx];

            const bool IdentityMatches = (Bfx->lsb == 0 && DestIdx == SrcIdx && ((Need & ~EmitMask & ~DestKZ) == 0ULL));

            const uint64_t NeedMod = Need & ModMask;
            const uint64_t NeedSrcBits = (Need & LowMask) << Bfx->lsb;
            const bool DestMatches = IdentityMatches || (((NeedMod & ~DestKZ) == 0ULL) && ((NeedSrcBits & ~SrcKZ) == 0ULL));

            const uint64_t NeedUpper = Need & ~LowMask;
            const bool SrcMatches = (Bfx->lsb == 0) && (((NeedUpper & EmitMask) & ~DestKZ) == 0ULL) && ((NeedUpper & ~SrcKZ) == 0ULL);

            if (DestMatches) {
              if (CollectLiveUses(i, LiveUses)) {
                ReplaceAllTrackedUses(i, DestIdx, LiveUses);
                IncreaseDemand(DestIdx, Need);
                RemoveInst(i);
                ChangedAny = true;
                break;
              }
            } else if (SrcMatches) {
              if (CollectLiveUses(i, LiveUses)) {
                ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
                IncreaseDemand(SrcIdx, Need);
                RemoveInst(i);
                ChangedAny = true;
                break;
              }
            } else if (AllowKnownZero && NeedSrcBits && DestIdx != SrcIdx && (NeedUpper & EmitMask & ~DestKZ) == 0ULL) {
              RewriteAsExtract(i, DestIdx, SrcIdx, Bfx->Width, Bfx->lsb);
              ChangedAny = true;
            } else if (IsValidBfi(Insts[DestIdx].Op) || IsValidBfxil(Insts[DestIdx].Op)) {
              // Overwritten-Dest SSA Bfxil bypass: Bfxil(Dest=Bfi/Bfxil(Orig, S1), S2) -> Bfxil(Orig, S2).
              const uint64_t DestEdgeMask = ComputeArgDemand(CurrentIR, Op, IROp_Bfxil::Dest_Index, Need);
              const bool PrevIsBfi = IsValidBfi(Insts[DestIdx].Op);
              const uint64_t PrevMM = PrevIsBfi ? BfiModifiedMask(Insts[DestIdx].Op) : BfxilModifiedMask(Insts[DestIdx].Op);
              if ((DestEdgeMask & PrevMM) == 0ULL) {
                const OrderedNodeWrapper OrigWrap = PrevIsBfi ? Insts[DestIdx].Op->C<IROp_Bfi>()->Dest : Insts[DestIdx].Op->C<IROp_Bfxil>()->Dest;
                const int32_t OrigIdx = LookupWrapIdx(OrigWrap);
                if (OrigIdx >= 0 && !Insts[OrigIdx].Removed && IsGPRNode(Insts[OrigIdx].Op)) {
                  IREmit->ReplaceNodeArgument(Insts[i].Node, IROp_Bfxil::Dest_Index, Insts[OrigIdx].Node);
                  AddUseLink(OrigIdx, i, IROp_Bfxil::Dest_Index);
                  IncreaseDemand(OrigIdx, DestEdgeMask);
                  ChangedAny = true;
                }
              }
            }
          }
          break;
        }

        // Pattern 3: Direct SSA Bfe / Sbfe bypass across Bfi/Bfxil/Bfe/Lshr/Lshl/And and zero-offset elimination.
        if (Op->Op == OP_BFE || Op->Op == OP_SBFE) {
          const bool IsSigned = (Op->Op == OP_SBFE);
          uint8_t Lsb = IsSigned ? Op->C<IROp_Sbfe>()->lsb : Op->C<IROp_Bfe>()->lsb;
          const uint8_t Width = IsSigned ? Op->C<IROp_Sbfe>()->Width : Op->C<IROp_Bfe>()->Width;
          OrderedNodeWrapper SrcWrap = IsSigned ? Op->C<IROp_Sbfe>()->Src : Op->C<IROp_Bfe>()->Src;
          if (Width > 0 && static_cast<unsigned>(Lsb) + Width <= 64) {
            int32_t SrcIdx = LookupWrapIdx(SrcWrap);
            if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op)) {
              auto TryEliminateZeroLsb = [&]() -> bool {
                if (Lsb != 0) {
                  return false;
                }
                const uint64_t Need = Demanded[i];
                const uint64_t NeedUpper = Need & ~FieldMask(Width, 0);
                const uint64_t SrcKZ = KnownZero[SrcIdx];
                const bool Redundant = (NeedUpper == 0ULL) ||
                                       ((NeedUpper & ~SrcKZ) == 0ULL && (!IsSigned || (Width < 64 && (SrcKZ & (1ULL << (Width - 1))) != 0ULL)));
                if (Redundant && CollectLiveUses(i, LiveUses) && !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
                  ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
                  IncreaseDemand(SrcIdx, Need);
                  RemoveInst(i);
                  ChangedAny = true;
                  return true;
                }
                return false;
              };

              // If a zero-offset extract is already redundant on its current producer (e.g. from
              // a multi-use Lshr/And whose KnownZero already clears all upper bits), eliminate it
              // immediately before bypassing to an upstream source that might lose KnownZero.
              if (TryEliminateZeroLsb()) {
                break;
              }

              const IROp_Header* SrcOp = Insts[SrcIdx].Op;
              const unsigned MaxBits = (Op->Size == OpSize::i64Bit) ? 64U : 32U;
              int32_t BypassIdx = -1;
              uint8_t NewLsb = Lsb;

              if (IsValidBfi(SrcOp)) {
                const auto* Bfi = SrcOp->C<IROp_Bfi>();
                const uint64_t ExtMask = FieldMask(Width, Lsb);
                if ((ExtMask & BfiModifiedMask(SrcOp)) == 0ULL) {
                  BypassIdx = LookupWrapIdx(Bfi->Dest);
                } else if (Lsb >= Bfi->lsb && static_cast<unsigned>(Lsb) + Width <= static_cast<unsigned>(Bfi->lsb) + Bfi->Width) {
                  BypassIdx = LookupWrapIdx(Bfi->Src);
                  NewLsb = static_cast<uint8_t>(Lsb - Bfi->lsb);
                }
              } else if (IsValidBfxil(SrcOp)) {
                const auto* Bfx = SrcOp->C<IROp_Bfxil>();
                const uint64_t ExtMask = FieldMask(Width, Lsb);
                if ((ExtMask & BfxilModifiedMask(SrcOp)) == 0ULL) {
                  BypassIdx = LookupWrapIdx(Bfx->Dest);
                } else if (static_cast<unsigned>(Lsb) + Width <= Bfx->Width && static_cast<unsigned>(Lsb) + Bfx->lsb + Width <= MaxBits) {
                  BypassIdx = LookupWrapIdx(Bfx->Src);
                  NewLsb = static_cast<uint8_t>(Lsb + Bfx->lsb);
                }
              } else if (SrcOp->Op == OP_BFE) {
                const auto* Inner = SrcOp->C<IROp_Bfe>();
                const unsigned InnerMaxBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
                if (Inner->Width > 0 && static_cast<unsigned>(Inner->lsb) + Inner->Width <= InnerMaxBits &&
                    static_cast<unsigned>(Lsb) + Width <= Inner->Width && static_cast<unsigned>(Inner->lsb) + Lsb + Width <= MaxBits) {
                  BypassIdx = LookupWrapIdx(Inner->Src);
                  NewLsb = static_cast<uint8_t>(Inner->lsb + Lsb);
                }
              } else if (SrcOp->Op == OP_LSHR) {
                const auto* Shift = SrcOp->C<IROp_Lshr>();
                const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
                uint64_t Amt = 0;
                if (TryGetConstValue(CurrentIR, Shift->Src2, Amt) && Amt < SrcEmitBits &&
                    Amt + Lsb + Width <= std::min(MaxBits, SrcEmitBits) && (Amt == 0 || Insts[SrcIdx].Node->GetUses() == 1)) {
                  BypassIdx = LookupWrapIdx(Shift->Src1);
                  NewLsb = static_cast<uint8_t>(Amt + Lsb);
                }
              } else if (SrcOp->Op == OP_LSHL) {
                const auto* Shift = SrcOp->C<IROp_Lshl>();
                const unsigned SrcEmitBits = (SrcOp->Size == OpSize::i64Bit) ? 64U : 32U;
                uint64_t Amt = 0;
                if (TryGetConstValue(CurrentIR, Shift->Src2, Amt) && Amt < SrcEmitBits && Lsb >= Amt &&
                    static_cast<unsigned>(Lsb) + Width <= SrcEmitBits && static_cast<unsigned>(Lsb - Amt) + Width <= MaxBits &&
                    (Lsb == Amt || Insts[SrcIdx].Node->GetUses() == 1)) {
                  BypassIdx = LookupWrapIdx(Shift->Src1);
                  NewLsb = static_cast<uint8_t>(Lsb - Amt);
                }
              } else if (SrcOp->Op == OP_AND && Insts[SrcIdx].Node->GetUses() == 1) {
                const OpSize AndEmitSize = (SrcOp->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
                const uint64_t AndEmitMask = SizeMask(AndEmitSize);
                const unsigned AndEmitBits = IR::OpSizeAsBits(AndEmitSize);
                uint64_t ConstMask = 0;
                OrderedNodeWrapper OtherArg {};
                if (TryGetConstValue(CurrentIR, SrcOp->Args[1], ConstMask)) {
                  OtherArg = SrcOp->Args[0];
                } else if (TryGetConstValue(CurrentIR, SrcOp->Args[0], ConstMask)) {
                  OtherArg = SrcOp->Args[1];
                }
                if (!OtherArg.IsInvalid() && static_cast<unsigned>(Lsb) + Width <= AndEmitBits &&
                    (FieldMask(Width, Lsb) & ~(ConstMask & AndEmitMask)) == 0ULL) {
                  BypassIdx = LookupWrapIdx(OtherArg);
                }
              }

              if (BypassIdx >= 0 && !Insts[BypassIdx].Removed && IsGPRNode(Insts[BypassIdx].Op)) {
                // Only bypass when it does not extend BypassIdx past an in-place destructive consumer.
                LiveUses.clear();
                LiveUses.push_back(UseEntry {.UserIdx = i, .ArgIdx = 0});
                if (!WouldBreakCoalescing(SrcIdx, BypassIdx, LiveUses)) {
                  if (NewLsb != Lsb) {
                    if (IsSigned) {
                      Op->CW<IROp_Sbfe>()->lsb = NewLsb;
                    } else {
                      Op->CW<IROp_Bfe>()->lsb = NewLsb;
                    }
                    Lsb = NewLsb;
                  }
                  IREmit->ReplaceNodeArgument(Insts[i].Node, 0, Insts[BypassIdx].Node);
                  AddUseLink(BypassIdx, i, 0);
                  const uint64_t NewEdgeMask = ComputeArgDemand(CurrentIR, Op, 0, Demanded[i]);
                  IncreaseDemand(BypassIdx, NewEdgeMask);
                  SrcIdx = BypassIdx;
                  ChangedAny = true;
                }
              }

              if (TryEliminateZeroLsb()) {
                break;
              }
            }
          }
        }

        // Pattern 4: Redundant constant-mask And whose cleared bits are never demanded
        // or already provably 0 in Src.
        if (Op->Op == OP_AND) {
          const OpSize EmitOpSize = (Op->Size >= OpSize::i32Bit && Op->Size <= OpSize::i64Bit) ? Op->Size : OpSize::i32Bit;
          const uint64_t EmitMask = SizeMask(EmitOpSize);
          uint64_t ConstMask = 0;
          int32_t SrcIdx = -1;
          if (TryGetConstValue(CurrentIR, Op->Args[1], ConstMask)) {
            SrcIdx = LookupWrapIdx(Op->Args[0]);
          } else if (TryGetConstValue(CurrentIR, Op->Args[0], ConstMask)) {
            SrcIdx = LookupWrapIdx(Op->Args[1]);
          }
          if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op)) {
            const uint64_t Need = Demanded[i];
            const uint64_t NeedCleared = Need & ~(ConstMask & EmitMask);
            if ((NeedCleared & ~KnownZero[SrcIdx]) == 0ULL && CollectLiveUses(i, LiveUses) && !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
              ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
              IncreaseDemand(SrcIdx, Need);
              RemoveInst(i);
              ChangedAny = true;
              break;
            }
          }
        }

        if (CanRemoveDeadPure(i)) {
          RemoveInst(i);
          ChangedAny = true;
        }
      } while (false);

      if (!Insts[i].Removed && DemandIncreased[i]) {
        PropagateDemandIfIncreased(i);
      }
    }

    LOGMAN_THROW_A_FMT(Work == BlockWork::Rewrite || !ChangedAny, "FindWork has to find everything that the patterns change");

    // Phase 4: Final cleanup sweep for newly exposed lsb==0 Bfes/Sbfes (from shifted Bfe->Src
    // rewrites in Phase 3), newly dead pure producers (e.g. dead LoadRegister/Constant), and
    // newly dead intra-block overwritten StoreRegisters.
    if (ChangedAny) {
      if (AllowKnownZero && (Pattern1AdjustedBfe || Pattern1AdjustedZeroShift)) {
        // Recompute KnownZero on surviving ops since Phase 3 rewrites may have altered producers.
        KnownZero.assign(M, 0ULL);
        RegKnownZero = BlockLiveInKZ;
        for (int32_t i = 0; i < M; ++i) {
          if (Insts[i].Removed) {
            continue;
          }
          const IROp_Header* Op = Insts[i].Op;
          const uint16_t Traits = OpTraits[Op->Op];
          if (Traits & TRAIT_SKIP) {
            if (Op->Op == OP_INLINECONSTANT) {
              KnownZero[i] = ~Op->C<IROp_InlineConstant>()->Constant;
            }
            continue;
          }
          if (Traits & TRAIT_BARRIER_ONLY) {
            if ((Op->Op == OP_GUESTOPCODE && !Op->C<IROp_GuestOpcode>()->LeaveAtOnce) || Insts[i].Node == ValidIntraTerminator) {
              continue;
            }
            if (Traits & TRAIT_KZ_CLOBBER) {
              RegKnownZero.fill(0ULL);
            }
            continue;
          }
          uint32_t Reg = 0;
          if ((Traits & TRAIT_SRA_LOAD) && IsSRAGPRLoad(Op, Reg)) {
            KnownZero[i] = RegKnownZero[Reg];
          } else if ((Traits & TRAIT_SRA_STORE) && IsSRAGPRStore(Insts[i].Node, Op, Reg)) {
            RegKnownZero[Reg] = GetArgKZ(Op->Args[0]);
          } else {
            KnownZero[i] = ComputeKnownZero(CurrentIR, Op, GetArgKZ);
            if ((Traits & TRAIT_KZ_CLOBBER) && Insts[i].Node != ValidIntraTerminator) {
              RegKnownZero.fill(0ULL);
            }
          }
        }
      }

      for (int32_t i = M - 1; i >= 0; --i) {
        if (Insts[i].Removed) {
          continue;
        }
        IROp_Header* Op = Insts[i].Op;
        uint32_t Reg = 0;
        do {
          if (Pattern1AdjustedZeroShift && Op->Op == OP_LSHR) {
            uint64_t Amt = 0;
            if (TryGetConstValue(CurrentIR, Op->C<IROp_Lshr>()->Src2, Amt) && Amt == 0) {
              const int32_t SrcIdx = LookupWrapIdx(Op->C<IROp_Lshr>()->Src1);
              if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op)) {
                const OpSize EmitSize = (Op->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
                const uint64_t Need = Demanded[i];
                const uint64_t NeedUpper = Need & ~SizeMask(EmitSize);
                const bool Redundant = (NeedUpper == 0ULL) || (AllowKnownZero && (NeedUpper & ~KnownZero[SrcIdx]) == 0ULL);
                if (Redundant && CollectLiveUses(i, LiveUses) && !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
                  ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
                  IncreaseDemand(SrcIdx, Need);
                  RemoveInst(i);
                  break;
                }
              }
            }
          }
          if (Op->Op == OP_BFE || Op->Op == OP_SBFE) {
            const bool IsSigned = (Op->Op == OP_SBFE);
            const uint8_t Lsb = IsSigned ? Op->C<IROp_Sbfe>()->lsb : Op->C<IROp_Bfe>()->lsb;
            const uint8_t Width = IsSigned ? Op->C<IROp_Sbfe>()->Width : Op->C<IROp_Bfe>()->Width;
            const OrderedNodeWrapper SrcWrap = IsSigned ? Op->C<IROp_Sbfe>()->Src : Op->C<IROp_Bfe>()->Src;
            if (Lsb == 0 && Width > 0 && Width <= 64) {
              const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
              if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op)) {
                const uint64_t Need = Demanded[i];
                const uint64_t NeedUpper = Need & ~FieldMask(Width, 0);
                const bool Redundant =
                  (NeedUpper == 0ULL) || (AllowKnownZero && Pattern1AdjustedBfe && (NeedUpper & ~KnownZero[SrcIdx]) == 0ULL &&
                                          (!IsSigned || (Width < 64 && (KnownZero[SrcIdx] & (1ULL << (Width - 1))) != 0ULL)));
                if (Redundant && CollectLiveUses(i, LiveUses) && !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
                  ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
                  IncreaseDemand(SrcIdx, Need);
                  RemoveInst(i);
                  break;
                }
              }
            }
          }
          if (AllowKnownZero && IsSRAGPRStore(Insts[i].Node, Op, Reg) && OverwrittenByStoreIdx[i] >= 0) {
            TryRemoveDeadOverwrittenStore(i);
            break;
          }
          if (CanRemoveDeadPure(i)) {
            RemoveInst(i);
          }
        } while (false);

        if (!Insts[i].Removed && DemandIncreased[i]) {
          PropagateDemandIfIncreased(i);
        }
      }
    }
  }
}

} // namespace

fextl::unique_ptr<Pass> CreatePartialRegisterBfiEliminationPass() {
  return fextl::make_unique<PartialRegisterBfiElimination>();
}

} // namespace FEXCore::IR
