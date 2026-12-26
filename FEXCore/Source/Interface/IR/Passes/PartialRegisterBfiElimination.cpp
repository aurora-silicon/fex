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
  case OP_APFLGFROMCOMPARE: return true;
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
                  OP_TESTNZ,
                  OP_TESTZ,
                  OP_SETSMALLNZV,
                  OP_ADDWITHFLAGS,
                  OP_SUBWITHFLAGS,
                  OP_ANDWITHFLAGS,
                  OP_ANDNWITHFLAGS,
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
      if (TryGetInlineConst(CurrentIR, Lshl->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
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
      if (TryGetInlineConst(CurrentIR, Lshr->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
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
      if (TryGetInlineConst(CurrentIR, Ashr->Src2, ShiftAmt) && ShiftAmt < EmitBits) {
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
      if (TryGetInlineConst(CurrentIR, Ror->Src2, ShiftAmt)) {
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
        return (Op->Size == OpSize::i64Bit) ? ~0ULL : 0xFFFF'FFFFULL;
      }
      return (Op->Size == OpSize::i64Bit) ? 0x3FULL : 0x1FULL;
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
    return (ArgIdx == 0) ? SizeMask(Op->ElementSize) : ~0ULL;

  case OP_VINSGPR:
    return (ArgIdx == IROp_VInsGPR::Src_Index) ? SizeMask(Op->ElementSize) : ~0ULL;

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

  case OP_SUBEXTNZCV: return ArgIdx == IROp_SubExtNZCV::Src2_Index ? SizeMask(Op->C<IROp_SubExtNZCV>()->ExtendSize) : SizeMask(Op->Size);

  // SETF8/SETF16 read the sign+1 bit to compute V = bit[N] ^ bit[N-1].
  case OP_SETSMALLNZV: return (SizeMask(Op->Size) << 1) | 1ULL;

  case OP_ADDWITHFLAGS:
  case OP_SUBWITHFLAGS:
  case OP_ANDNWITHFLAGS: return SizeMask(EmitOpSize);

  case OP_ANDWITHFLAGS:
    // Narrow AndWithFlags(x, x) lowers to a 64-bit mov when Src1 == Src2, preserving [63:32].
    if (Op->Size < OpSize::i32Bit && ArgIdx < 2 && Op->Args[0] == Op->Args[1]) {
      return SizeMask(Op->Size) | OutMask;
    }
    return SizeMask(Op->Size) | (OutMask & EmitMask);

  // Memory stores only read the low SizeMask(Op->Size) bits of Value (Arg 0).
  case OP_STOREMEM: {
    const auto* Store = Op->C<IROp_StoreMem>();
    if (Store->Class == RegClass::GPR && ArgIdx == 0) {
      return SizeMask(Op->Size);
    }
    return ~0ULL;
  }

  case OP_STOREMEMTSO: {
    const auto* Store = Op->C<IROp_StoreMemTSO>();
    if (Store->Class == RegClass::GPR && ArgIdx == 0) {
      return SizeMask(Op->Size);
    }
    return ~0ULL;
  }

  default: return ~0ULL;
  }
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
bool MayRewrite(const IRListView& CurrentIR, const IROp_Header* Op, uint64_t Need) {
  switch (Op->Op) {
  case OP_BFI: {
    if (!IsValidBfi(Op)) {
      return false;
    }
    const auto* Bfi = Op->C<IROp_Bfi>();
    if ((Bfi->lsb == 0 && (Need & ~FieldMask(Bfi->Width, 0)) == 0ULL) || (Need & BfiModifiedMask(Op)) == 0ULL) {
      return true;
    }
    const auto* DestOp = CurrentIR.GetOp<IROp_Header>(Bfi->Dest);
    return IsValidBfi(DestOp) && (ComputeArgDemand(CurrentIR, Op, IROp_Bfi::Dest_Index, Need) & BfiModifiedMask(DestOp)) == 0ULL;
  }
  case OP_BFXIL: {
    if (!IsValidBfxil(Op)) {
      return false;
    }
    const auto* Bfx = Op->C<IROp_Bfxil>();
    const uint64_t LowMask = FieldMask(Bfx->Width, 0);
    return (Bfx->lsb == 0 && (Need & ~LowMask) == 0ULL) || (Need & (LowMask | ~SizeMask(Op->Size))) == 0ULL;
  }
  case OP_BFE: {
    const auto* Bfe = Op->C<IROp_Bfe>();
    return Bfe->lsb == 0 && Bfe->Width > 0 && Bfe->Width <= 64 && (Need & ~FieldMask(Bfe->Width, 0)) == 0ULL;
  }
  case OP_SBFE: {
    const auto* Sbfe = Op->C<IROp_Sbfe>();
    return Sbfe->lsb == 0 && Sbfe->Width > 0 && Sbfe->Width <= 64 && (Need & ~FieldMask(Sbfe->Width, 0)) == 0ULL;
  }
  case OP_AND: {
    const OpSize EmitOpSize = (Op->Size >= OpSize::i32Bit && Op->Size <= OpSize::i64Bit) ? Op->Size : OpSize::i32Bit;
    uint64_t ConstMask = 0;
    return (TryGetConstValue(CurrentIR, Op->Args[1], ConstMask) || TryGetConstValue(CurrentIR, Op->Args[0], ConstMask)) &&
           (Need & ~(ConstMask & SizeMask(EmitOpSize))) == 0ULL;
  }
  default: return false;
  }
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
  ShiftLsrAmount,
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
  BlockWork FindWork(const IRListView& CurrentIR, Ref BlockNode);

  // For FindWork, by node ID: the bits of the result that something needs. All zero before Run gets to the first block.
  fextl::vector<uint64_t> NeededBits;

  fextl::vector<BlockInst> Insts;
  fextl::vector<uint64_t> Demanded;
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

// Finds out if the patterns can change anything in a block, with one look at each op and without lists of uses. This does what phase 2 of
// Run does, and stops at the first op that a pattern may change.
PartialRegisterBfiElimination::BlockWork PartialRegisterBfiElimination::FindWork(const IRListView& CurrentIR, Ref BlockNode) {
  // A copy that nothing else points to, so that the base pointers stay in registers.
  const IRListView View = CurrentIR;
  const auto* Block = View.GetOp<IROp_CodeBlock>(BlockNode);
  const auto Last = View.at(Block->Last);

  bool HasDeadCode = false;

  // No pattern can match before the first candidate.
  auto First = View.at(Block->Begin);
  while (true) {
    const auto [CodeNode, IROp] = First();
    const uint16_t Traits = OpTraits[IROp->Op];
    if ((Traits & TRAIT_PATTERN) && IsCandidate(IROp)) {
      break;
    }
    HasDeadCode |= (Traits & TRAIT_PURE) && CodeNode->GetUses() == 0;
    if (First == Last) {
      return BlockWork::NoCandidate;
    }
    ++First;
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

  // The static registers that a later store in the same region overwrites, and what is needed of them before that. All bits of the other
  // registers are needed.
  uint32_t Overwritten = 0;
  std::array<uint64_t, MaxSRAGPRs> NeededOfReg {};

  for (auto It = Last;; --It) {
    const auto [CodeNode, IROp] = It();
    const uint16_t Traits = OpTraits[IROp->Op];

    if (Traits & TRAIT_SKIP) {
      // No-op in backward scan (e.g. InlineConstant, InvalidateFlags).
    } else if (Traits & TRAIT_BARRIER_ONLY) {
      Overwritten = 0;
    } else if (Traits & TRAIT_SRA_STORE) {
      uint32_t Reg = 0;
      const OrderedNodeWrapper Value = IROp->Args[0];
      if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
        const uint32_t RegBit = 1U << Reg;
        if (!(Overwritten & RegBit)) {
          SetNeededAll(Value.ID().Value);
        } else if (IsValidBfi(View.GetOp<IROp_Header>(Value))) {
          // Pattern 1
          return Finish(BlockWork::Rewrite);
        } else if (const uint64_t RegNeed = NeededOfReg[Reg]; RegNeed != 0ULL) {
          MarkNeeded(Value.ID().Value, RegNeed);
        }
        Overwritten |= RegBit;
        NeededOfReg[Reg] = 0ULL;
      } else if (!Value.IsInvalid()) {
        SetNeededAll(Value.ID().Value);
      }
    } else if (Traits & TRAIT_SRA_LOAD) {
      if (CodeNode->GetUses() == 0) {
        HasDeadCode = true;
      } else if (Overwritten != 0) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (LoadOp->Reg < MaxSRAGPRs && (Overwritten & (1U << LoadOp->Reg)) &&
            (LoadOp->Class == RegClass::GPR || LoadOp->Class == RegClass::GPRFixed)) {
          NeededOfReg[LoadOp->Reg] |= Needed[View.GetID(CodeNode).Value];
        }
      }
    } else {
      const uint64_t Need = (Traits & TRAIT_NEEDS_ID) ? Needed[View.GetID(CodeNode).Value] : 0ULL;

      if ((Traits & TRAIT_PURE) && CodeNode->GetUses() == 0) {
        HasDeadCode = true;
      } else if ((Traits & TRAIT_PATTERN) && MayRewrite(View, IROp, Need)) {
        return Finish(BlockWork::Rewrite);
      }

      if ((Traits & TRAIT_SIDE_EFFECTS) || Need != 0ULL) {
        const uint32_t NumArgs = (Traits & TRAIT_ARGS_MASK) >> TRAIT_ARGS_SHIFT;
        if (!(Traits & TRAIT_DEMAND)) {
          for (uint32_t a = 0; a < NumArgs; ++a) {
            const OrderedNodeWrapper Arg = IROp->Args[a];
            if (!Arg.IsInvalid()) {
              SetNeededAll(Arg.ID().Value);
            }
          }
        } else {
          const OpSize EmitOpSize = (IROp->Size >= OpSize::i32Bit && IROp->Size <= OpSize::i64Bit) ? IROp->Size : OpSize::i32Bit;
          const uint64_t EmitMask = SizeMask(EmitOpSize);
          switch (IROp->Op) {
          case OP_COPY: {
            const OrderedNodeWrapper Arg = IROp->Args[0];
            if (!Arg.IsInvalid() && Need != 0ULL) {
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
                if (!Arg.IsInvalid()) {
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
                if (!Arg.IsInvalid()) {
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
              if (!Arg.IsInvalid()) {
                MarkNeeded(Arg.ID().Value, D);
              }
            }
            break;
          }
          case OP_SUBEXTNZCV: {
            const auto* Ext = IROp->C<IROp_SubExtNZCV>();
            if (!Ext->Src1.IsInvalid()) {
              MarkNeeded(Ext->Src1.ID().Value, SizeMask(IROp->Size));
            }
            if (!Ext->Src2.IsInvalid()) {
              MarkNeeded(Ext->Src2.ID().Value, SizeMask(Ext->ExtendSize));
            }
            break;
          }
          case OP_ADDWITHFLAGS:
          case OP_SUBWITHFLAGS: {
            for (uint32_t a = 0; a < NumArgs; ++a) {
              const OrderedNodeWrapper Arg = IROp->Args[a];
              if (!Arg.IsInvalid()) {
                MarkNeeded(Arg.ID().Value, EmitMask);
              }
            }
            break;
          }
          case OP_STOREMEM:
          case OP_STOREMEMTSO: {
            const RegClass Class =
              (IROp->Op == OP_STOREMEM) ? IROp->C<IROp_StoreMem>()->Class : IROp->C<IROp_StoreMemTSO>()->Class;
            const uint64_t ValDemand = (Class == RegClass::GPR) ? SizeMask(IROp->Size) : ~0ULL;
            if (!IROp->Args[0].IsInvalid()) {
              MarkNeeded(IROp->Args[0].ID().Value, ValDemand);
            }
            for (uint32_t a = 1; a < NumArgs; ++a) {
              const OrderedNodeWrapper Arg = IROp->Args[a];
              if (!Arg.IsInvalid()) {
                SetNeededAll(Arg.ID().Value);
              }
            }
            break;
          }
          case OP_STORECONTEXT: {
            if (!IROp->Args[0].IsInvalid()) {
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
            if (D != 0ULL && !IROp->Args[0].IsInvalid()) {
              MarkNeeded(IROp->Args[0].ID().Value, D);
            }
            break;
          }
          case OP_BFI: {
            if (!IsValidBfi(IROp)) {
              for (uint32_t a = 0; a < NumArgs; ++a) {
                if (!IROp->Args[a].IsInvalid()) {
                  SetNeededAll(IROp->Args[a].ID().Value);
                }
              }
            } else {
              const auto* Bfi = IROp->C<IROp_Bfi>();
              const uint64_t MaskedOut = Need & SizeMask(IROp->Size);
              const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
              const uint64_t DestD = MaskedOut & ~FM;
              const uint64_t SrcD = (MaskedOut & FM) >> Bfi->lsb;
              if (DestD != 0ULL && !IROp->Args[IROp_Bfi::Dest_Index].IsInvalid()) {
                MarkNeeded(IROp->Args[IROp_Bfi::Dest_Index].ID().Value, DestD);
              }
              if (SrcD != 0ULL && !IROp->Args[IROp_Bfi::Src_Index].IsInvalid()) {
                MarkNeeded(IROp->Args[IROp_Bfi::Src_Index].ID().Value, SrcD);
              }
            }
            break;
          }
          default: {
            for (uint32_t a = 0; a < NumArgs; ++a) {
              const OrderedNodeWrapper Arg = IROp->Args[a];
              if (Arg.IsInvalid()) {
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

      if (Traits & TRAIT_BARRIER) {
        Overwritten = 0;
      }
    }

    if (It == First) {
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

  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    const uint8_t PartialFlags = BlockHeader->C<IROp_CodeBlock>()->PartialRegFlags;
    const bool SkipByDFE = !Header->HasPartialRegCandidate || ((PartialFlags & 0x80U) && !(PartialFlags & 0x01U));
#if !defined(ASSERTIONS_ENABLED) || !ASSERTIONS_ENABLED
    if (SkipByDFE) {
      continue;
    }
#endif

    if (!SizedNeeded) {
      if (NeededBits.size() < SSACount) {
        NeededBits.resize(SSACount, 0ULL);
      }
      SizedNeeded = true;
    }

    const BlockWork Work = FindWork(CurrentIR, BlockNode);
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

    // Phase 1: Forward scan to build barrier-free region StoreRegister/LoadRegister
    // def-use chains and per-node SSA use lists.
    std::array<int32_t, MaxSRAGPRs> ActiveStore {};
    ActiveStore.fill(-1);

    for (int32_t i = 0; i < M; ++i) {
      const auto& Inst = Insts[i];
      const IROp_Header* Op = Inst.Op;
      const uint16_t Traits = OpTraits[Op->Op];

      if (Traits & TRAIT_SKIP) {
        continue;
      }
      if (Traits & TRAIT_BARRIER_ONLY) {
        ActiveStore.fill(-1);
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
        }
      } else if ((Traits & TRAIT_SRA_STORE) && IsSRAGPRStore(Inst.Node, Op, Reg)) {
        if (ActiveStore[Reg] >= 0) {
          OverwrittenByStoreIdx[ActiveStore[Reg]] = i;
          PrevStoreIdx[i] = ActiveStore[Reg];
        }
        ActiveStore[Reg] = i;
      } else if (Traits & TRAIT_BARRIER) {
        // Barrier: break all StoreRegister chains so guest GPR state stays exact
        // at every faulting op, GuestOpcode, or control-flow transfer.
        ActiveStore.fill(-1);
      }
    }

    // Phase 2: Backward demanded-bits propagation across the entire block.
    std::array<uint64_t, MaxSRAGPRs> DemandedReg {};
    DemandedReg.fill(~0ULL);

    for (int32_t i = M - 1; i >= 0; --i) {
      const auto& Inst = Insts[i];
      const IROp_Header* Op = Inst.Op;
      const uint16_t Traits = OpTraits[Op->Op];

      if (Traits & TRAIT_SKIP) {
        continue;
      }
      if (Traits & TRAIT_BARRIER_ONLY) {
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

      if (Traits & TRAIT_BARRIER) {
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

    bool ChangedAny = false;

    // Phase 3: Backward rewrite pass collapsing redundant Bfi StoreRegister chains
    // and direct SSA Bfi/Bfe nodes.
    for (int32_t i = M - 1; i >= 0; --i) {
      if (Insts[i].Removed) {
        continue;
      }

      IROp_Header* Op = Insts[i].Op;
      uint32_t Reg = 0;

      // Pattern 1: Overwritten StoreRegister(r, Bfi) within a barrier-free region.
      if (IsSRAGPRStore(Insts[i].Node, Op, Reg) && OverwrittenByStoreIdx[i] >= 0) {
        const int32_t BfiIdx = LookupWrapIdx(Op->Args[0]);
        if (BfiIdx >= 0 && !Insts[BfiIdx].Removed && IsValidBfi(Insts[BfiIdx].Op) && Insts[BfiIdx].Node->GetUses() == 1) {
          const auto* Bfi = Insts[BfiIdx].Op->C<IROp_Bfi>();
          const int32_t DestIdx = LookupWrapIdx(Bfi->Dest);
          const int32_t SrcIdx = LookupWrapIdx(Bfi->Src);
          if (DestIdx >= 0 && SrcIdx >= 0 && !Insts[DestIdx].Removed && !Insts[SrcIdx].Removed &&
              IsGPRNode(Insts[DestIdx].Op) && IsGPRNode(Insts[SrcIdx].Op)) {
              const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
              const uint64_t MM = BfiModifiedMask(Insts[BfiIdx].Op);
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
                  } else if (Bfi->lsb == 0 && (EdgeMask & ~FM) == 0ULL) {
                    ScratchPlan.push_back(PlannedBypass {
                      .UserIdx = U.UserIdx,
                      .ArgIdx = U.ArgIdx,
                      .TargetIdx = SrcIdx,
                    });
                  } else if ((UserOp->Op == OP_BFE || UserOp->Op == OP_SBFE) && U.ArgIdx == 0) {
                    const uint8_t UserW = (UserOp->Op == OP_BFE) ? UserOp->C<IROp_Bfe>()->Width : UserOp->C<IROp_Sbfe>()->Width;
                    const uint8_t UserLsb = (UserOp->Op == OP_BFE) ? UserOp->C<IROp_Bfe>()->lsb : UserOp->C<IROp_Sbfe>()->lsb;
                    if (UserW > 0 && UserLsb >= Bfi->lsb &&
                        static_cast<unsigned>(UserLsb) + UserW <= static_cast<unsigned>(Bfi->lsb) + Bfi->Width &&
                        (UserW < 64 || UserOp->Size == OpSize::i64Bit)) {
                      ScratchPlan.push_back(PlannedBypass {
                        .UserIdx = U.UserIdx,
                        .ArgIdx = U.ArgIdx,
                        .TargetIdx = SrcIdx,
                        .Adjust = BypassAdjust::BfeLsb,
                        .NewAmount = static_cast<uint8_t>(UserLsb - Bfi->lsb),
                      });
                    } else {
                      AllBypassable = false;
                      break;
                    }
                  } else if (U.ArgIdx == 1 &&
                             (UserOp->Op == OP_ADDSHIFT || UserOp->Op == OP_SUBSHIFT || UserOp->Op == OP_ANDSHIFT ||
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
                    // and every demanded input bit falls strictly within Bfi's inserted field.
                    if (Shift == ShiftType::LSR && ShiftAmount > 0 && ShiftAmount >= Bfi->lsb && ShiftAmount < EmitBits &&
                        (NeedShifted >> (EmitBits - ShiftAmount)) == 0ULL &&
                        ((NeedShifted << ShiftAmount) & ~FM) == 0ULL) {
                      ScratchPlan.push_back(PlannedBypass {
                        .UserIdx = U.UserIdx,
                        .ArgIdx = U.ArgIdx,
                        .TargetIdx = SrcIdx,
                        .Adjust = BypassAdjust::ShiftLsrAmount,
                        .NewAmount = static_cast<uint8_t>(ShiftAmount - Bfi->lsb),
                      });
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
                  } else if (P.Adjust == BypassAdjust::ShiftLsrAmount) {
                    SetShiftOpInfo(Insts[P.UserIdx].Op, (P.NewAmount == 0) ? ShiftType::LSL : ShiftType::LSR, P.NewAmount);
                  }
                  IREmit->ReplaceNodeArgument(Insts[P.UserIdx].Node, P.ArgIdx, Insts[P.TargetIdx].Node);
                  AddUseLink(P.TargetIdx, P.UserIdx, P.ArgIdx);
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
                continue;
              }
          }
        }
        continue;
      }

      // Pattern 2: Direct SSA Bfi simplification and elimination.
      if (IsValidBfi(Op)) {
        if (Insts[i].Node->GetUses() == 0) {
          RemoveInst(i);
          ChangedAny = true;
          continue;
        }
        const auto* Bfi = Op->C<IROp_Bfi>();
        const int32_t DestIdx = LookupWrapIdx(Bfi->Dest);
        const int32_t SrcIdx = LookupWrapIdx(Bfi->Src);
        if (DestIdx >= 0 && SrcIdx >= 0 && !Insts[DestIdx].Removed && !Insts[SrcIdx].Removed &&
            IsGPRNode(Insts[DestIdx].Op) && IsGPRNode(Insts[SrcIdx].Op)) {
          const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
          const uint64_t MM = BfiModifiedMask(Op);
          const uint64_t Need = Demanded[i];

          if (Bfi->lsb == 0 && (Need & ~FM) == 0ULL) {
            if (CollectLiveUses(i, LiveUses)) {
              ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
              RemoveInst(i);
              ChangedAny = true;
              continue;
            }
          } else if ((Need & MM) == 0ULL) {
            if (CollectLiveUses(i, LiveUses)) {
              ReplaceAllTrackedUses(i, DestIdx, LiveUses);
              RemoveInst(i);
              ChangedAny = true;
              continue;
            }
          } else if (IsValidBfi(Insts[DestIdx].Op)) {
            // Overwritten-Dest SSA Bfi bypass: Bfi(Dest=Bfi(Orig, S1), S2) -> Bfi(Orig, S2).
            const uint64_t DestEdgeMask = ComputeArgDemand(CurrentIR, Op, IROp_Bfi::Dest_Index, Need);
            const uint64_t PrevMM = BfiModifiedMask(Insts[DestIdx].Op);
            if ((DestEdgeMask & PrevMM) == 0ULL) {
              const auto* PrevBfi = Insts[DestIdx].Op->C<IROp_Bfi>();
              const int32_t OrigIdx = LookupWrapIdx(PrevBfi->Dest);
              if (OrigIdx >= 0 && !Insts[OrigIdx].Removed && IsGPRNode(Insts[OrigIdx].Op)) {
                IREmit->ReplaceNodeArgument(Insts[i].Node, IROp_Bfi::Dest_Index, Insts[OrigIdx].Node);
                AddUseLink(OrigIdx, i, IROp_Bfi::Dest_Index);
                ChangedAny = true;
              }
            }
          }
        }
        continue;
      }

      // Pattern 2b: Redundant Bfxil simplification and elimination.
      if (IsValidBfxil(Op)) {
        if (Insts[i].Node->GetUses() == 0) {
          RemoveInst(i);
          ChangedAny = true;
          continue;
        }
        const auto* Bfx = Op->C<IROp_Bfxil>();
        const int32_t DestIdx = LookupWrapIdx(Bfx->Dest);
        const int32_t SrcIdx = LookupWrapIdx(Bfx->Src);
        if (DestIdx >= 0 && SrcIdx >= 0 && !Insts[DestIdx].Removed && !Insts[SrcIdx].Removed &&
            IsGPRNode(Insts[DestIdx].Op) && IsGPRNode(Insts[SrcIdx].Op)) {
          const uint64_t LowMask = FieldMask(Bfx->Width, 0);
          const uint64_t ModMask = LowMask | ~SizeMask(Op->Size);
          const uint64_t Need = Demanded[i];
          if (Bfx->lsb == 0 && (Need & ~LowMask) == 0ULL) {
            if (CollectLiveUses(i, LiveUses)) {
              ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
              RemoveInst(i);
              ChangedAny = true;
              continue;
            }
          } else if ((Need & ModMask) == 0ULL) {
            if (CollectLiveUses(i, LiveUses)) {
              ReplaceAllTrackedUses(i, DestIdx, LiveUses);
              RemoveInst(i);
              ChangedAny = true;
              continue;
            }
          }
        }
        continue;
      }

      // Pattern 3: Redundant zero-offset Bfe / Sbfe whose upper bits are never demanded.
      if (Op->Op == OP_BFE || Op->Op == OP_SBFE) {
        const uint8_t Lsb = (Op->Op == OP_BFE) ? Op->C<IROp_Bfe>()->lsb : Op->C<IROp_Sbfe>()->lsb;
        const uint8_t Width = (Op->Op == OP_BFE) ? Op->C<IROp_Bfe>()->Width : Op->C<IROp_Sbfe>()->Width;
        const OrderedNodeWrapper SrcWrap = (Op->Op == OP_BFE) ? Op->C<IROp_Bfe>()->Src : Op->C<IROp_Sbfe>()->Src;
        if (Lsb == 0 && Width > 0 && Width <= 64 && (Demanded[i] & ~FieldMask(Width, 0)) == 0ULL) {
          const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
          if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) && CollectLiveUses(i, LiveUses) &&
              !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
            ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
            RemoveInst(i);
            ChangedAny = true;
            continue;
          }
        }
      }

      // Pattern 4: Redundant constant-mask And whose cleared bits are never demanded.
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
        if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) &&
            (Demanded[i] & ~(ConstMask & EmitMask)) == 0ULL && CollectLiveUses(i, LiveUses) &&
            !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
          ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
          RemoveInst(i);
          ChangedAny = true;
          continue;
        }
      }

      if (CanRemoveDeadPure(i)) {
        RemoveInst(i);
        ChangedAny = true;
      }
    }

    LOGMAN_THROW_A_FMT(Work == BlockWork::Rewrite || !ChangedAny, "FindWork has to find everything that the patterns change");

    // Phase 4: Final cleanup sweep for newly exposed lsb==0 Bfes/Sbfes (from shifted Bfe->Src
    // rewrites in Phase 3) and newly dead pure producers (e.g. dead LoadRegister/Constant).
    if (ChangedAny) {
      for (int32_t i = M - 1; i >= 0; --i) {
        if (Insts[i].Removed) {
          continue;
        }
        IROp_Header* Op = Insts[i].Op;
        if (Op->Op == OP_BFE || Op->Op == OP_SBFE) {
          const uint8_t Lsb = (Op->Op == OP_BFE) ? Op->C<IROp_Bfe>()->lsb : Op->C<IROp_Sbfe>()->lsb;
          const uint8_t Width = (Op->Op == OP_BFE) ? Op->C<IROp_Bfe>()->Width : Op->C<IROp_Sbfe>()->Width;
          const OrderedNodeWrapper SrcWrap = (Op->Op == OP_BFE) ? Op->C<IROp_Bfe>()->Src : Op->C<IROp_Sbfe>()->Src;
          if (Lsb == 0 && Width > 0 && Width <= 64 && (Demanded[i] & ~FieldMask(Width, 0)) == 0ULL) {
            const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
            if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) && CollectLiveUses(i, LiveUses) &&
                !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
              ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
              RemoveInst(i);
              continue;
            }
          }
        }
        if (CanRemoveDeadPure(i)) {
          RemoveInst(i);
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
