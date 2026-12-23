// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Eliminates redundant partial-register Bfi/Bfe chains and register copies using demanded-bits analysis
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

// Whether the bits of a value from Width up are known to be zero.
bool IsZeroAbove(const IRListView& CurrentIR, const IROp_Header* Op, uint8_t Width) {
  switch (Op->Op) {
  case OP_NZCVSELECT:
    // SETcc
    for (unsigned i = 0; i < 2; ++i) {
      const auto* Src = CurrentIR.GetOp<IROp_Header>(Op->Args[i]);
      if (Src->Op != OP_INLINECONSTANT || (Src->C<IROp_InlineConstant>()->Constant & ~FieldMask(Width, 0)) != 0) {
        return false;
      }
    }
    return true;
  case OP_LOADMEM: return Op->C<IROp_LoadMem>()->Class == RegClass::GPR && IR::OpSizeAsBits(Op->Size) <= Width;
  case OP_BFE: return Op->C<IROp_Bfe>()->Width <= Width;
  default: return false;
  }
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

// Vector ops that only compute, and accesses to the thread's own CPU state: they can't fault
// and don't read or write static registers behind the allocator's back.
constexpr bool IsNonBarrierVectorOp(IROps Op) {
  switch (Op) {
  case OP_VEXTRACTTOGPR:
  case OP_FLOAT_TOGPR_S:
  case OP_FLOAT_TOGPR_ZS:
  case OP_VFADDSCALARINSERT:
  case OP_VFSUBSCALARINSERT:
  case OP_VFMULSCALARINSERT:
  case OP_VFDIVSCALARINSERT:
  case OP_VFMINSCALARINSERT:
  case OP_VFMAXSCALARINSERT:
  case OP_VFSQRTSCALARINSERT:
  case OP_VFTOFSCALARINSERT:
  case OP_VSTOFVECTORINSERT:
  case OP_VSTOFGPRINSERT:
  case OP_VFTOISCALARINSERT:
  case OP_VFCMPSCALARINSERT:
  case OP_VFMLASCALARINSERT:
  case OP_VFMLSSCALARINSERT:
  case OP_VFNMLASCALARINSERT:
  case OP_VFNMLSSCALARINSERT:
  case OP_VMOV:
  case OP_VECTORIMM:
  case OP_LOADNAMEDVECTORCONSTANT:
  case OP_VNEG:
  case OP_VNOT:
  case OP_VABS:
  case OP_VPOPCOUNT:
  case OP_VADDV:
  case OP_VFABS:
  case OP_VFNEG:
  case OP_VFSQRT:
  case OP_VCMPEQZ:
  case OP_VCMPGTZ:
  case OP_VCMPLTZ:
  case OP_VDUPELEMENT:
  case OP_VSHLI:
  case OP_VUSHRI:
  case OP_VSSHRI:
  case OP_VUSHRNI:
  case OP_VUSHRNI2:
  case OP_VSXTL:
  case OP_VSXTL2:
  case OP_VSSHLL:
  case OP_VSSHLL2:
  case OP_VUXTL:
  case OP_VUXTL2:
  case OP_VSQXTN:
  case OP_VSQXTN2:
  case OP_VSQXTNPAIR:
  case OP_VSQXTUN:
  case OP_VSQXTUN2:
  case OP_VSQXTUNPAIR:
  case OP_VREV32:
  case OP_VREV64:
  case OP_VADD:
  case OP_VSUB:
  case OP_VAND:
  case OP_VANDN:
  case OP_VORN:
  case OP_VOR:
  case OP_VXOR:
  case OP_VUQADD:
  case OP_VUQSUB:
  case OP_VSQADD:
  case OP_VSQSUB:
  case OP_VADDP:
  case OP_VURAVG:
  case OP_VUMIN:
  case OP_VUMAX:
  case OP_VSMIN:
  case OP_VSMAX:
  case OP_VZIP:
  case OP_VZIP2:
  case OP_VUNZIP:
  case OP_VUNZIP2:
  case OP_VTRN:
  case OP_VTRN2:
  case OP_VFADD:
  case OP_VFADDP:
  case OP_VFSUB:
  case OP_VFMUL:
  case OP_VFDIV:
  case OP_VFMIN:
  case OP_VFMAX:
  case OP_VMUL:
  case OP_VUMULL:
  case OP_VSMULL:
  case OP_VUMULL2:
  case OP_VSMULL2:
  case OP_VSADDLP:
  case OP_VSADALP:
  case OP_VUMULH:
  case OP_VSMULH:
  case OP_VUABDL:
  case OP_VINSELEMENT:
  case OP_VINSGPR:
  case OP_VEXTR:
  case OP_VCMPEQ:
  case OP_VCMPGT:
  case OP_VFCMPEQ:
  case OP_VFCMPNEQ:
  case OP_VFCMPLT:
  case OP_VFCMPGT:
  case OP_VFCMPLE:
  case OP_VFCMPORD:
  case OP_VFCMPUNO:
  case OP_VTBL1:
  case OP_VBSL:
  case OP_VFMLA:
  case OP_VFMLS:
  case OP_VFNMLA:
  case OP_VFNMLS:
  case OP_VCASTFROMGPR:
  case OP_VDUPFROMGPR:
  case OP_FLOAT_FROMGPR_S:
  case OP_FLOAT_FTOF:
  case OP_VECTOR_STOF:
  case OP_VECTOR_FTOS:
  case OP_VECTOR_FTOZS:
  case OP_VECTOR_FTOF:
  case OP_VECTOR_FTOI:
  case OP_LOADCONTEXT:
  case OP_STORECONTEXT: return true;
  default: return false;
  }
}

// What the phases need to know about every op, so that they only look closer at a few.
enum OpTrait : uint8_t {
  // Ends the region in which writes of static registers can move or go away.
  TRAIT_BARRIER = 1U << 0,
  // Has to stay even if nothing uses the result, with its operands.
  TRAIT_SIDE_EFFECTS = 1U << 1,
  // Can go away if nothing uses the result.
  TRAIT_PURE = 1U << 2,
  // Loads or stores a static register.
  TRAIT_SRA = 1U << 3,
  // The phases about whole registers look at it: TRAIT_BARRIER, TRAIT_SRA or a Bfe.
  TRAIT_REGISTER_EVENT = 1U << 4,
  // Can be a reason to look at a block, see IsCandidate and IsCopy. The rewrite patterns start at the same ops.
  TRAIT_PATTERN = 1U << 5,
  // ComputeArgDemand knows more than that all bits of an operand are needed. Without this they count as needed.
  TRAIT_DEMAND = 1U << 6,
};

constexpr auto OpTraits = [] {
  std::array<uint8_t, OP_LAST + 1> Ret {};
  for (size_t Op = 0; Op < Ret.size(); ++Op) {
    if (!IsNonBarrierOp(IROps(Op)) && !IsNonBarrierVectorOp(IROps(Op))) {
      Ret[Op] |= TRAIT_BARRIER | TRAIT_REGISTER_EVENT;
    }
    if (IR::HasSideEffects_[Op] || IR::KeepUnused_[Op]) {
      Ret[Op] |= TRAIT_SIDE_EFFECTS;
    } else if (IR::IRDest[Op] && Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET) {
      Ret[Op] |= TRAIT_PURE;
    }
  }
  for (auto Op : {OP_LOADREGISTER, OP_STOREREGISTER}) {
    Ret[Op] |= TRAIT_SRA | TRAIT_REGISTER_EVENT;
  }
  Ret[OP_BFE] |= TRAIT_REGISTER_EVENT;
  for (auto Op : {OP_STOREREGISTER, OP_BFI, OP_BFXIL, OP_BFE, OP_SBFE, OP_AND}) {
    Ret[Op] |= TRAIT_PATTERN;
  }
  for (auto Op : {OP_COPY,         OP_BFE,         OP_SBFE,         OP_BFI,          OP_BFXIL,        OP_AND,       OP_OR,
                  OP_ANDN,         OP_XOR,         OP_NOT,          OP_ADD,          OP_SUB,          OP_MUL,       OP_UMUL,
                  OP_NEG,          OP_ADDSHIFT,    OP_SUBSHIFT,     OP_ANDSHIFT,     OP_XORSHIFT,     OP_XORNSHIFT, OP_ORLSHL,
                  OP_ORLSHR,       OP_LSHL,        OP_LSHR,         OP_ASHR,         OP_ROR,          OP_EXTR,      OP_SHIFTFLAGS,
                  OP_UMULL,        OP_SMULL,       OP_VCASTFROMGPR, OP_VINSGPR,      OP_STOREPF,      OP_STOREAF,   OP_CONDJUMP,
                  OP_STORECONTEXT, OP_NZCVSELECT,  OP_SELECT,       OP_PARITY,       OP_ADDNZCV,      OP_SUBNZCV,   OP_TESTNZ,
                  OP_TESTZ,        OP_SETSMALLNZV, OP_ADDWITHFLAGS, OP_SUBWITHFLAGS, OP_ANDWITHFLAGS, OP_STOREMEM,  OP_STOREMEMTSO}) {
    Ret[Op] |= TRAIT_DEMAND;
  }
  return Ret;
}();

// The traits together with the number of operands, for the loops that need both for every op.
struct OpInfo {
  uint8_t Traits;
  uint8_t NumArgs;
};

constexpr auto OpInfos = [] {
  std::array<OpInfo, OP_LAST + 1> Ret {};
  for (size_t Op = 0; Op < OP_LAST; ++Op) {
    Ret[Op] = {.Traits = OpTraits[Op], .NumArgs = IR::IRRAArgs[Op]};
  }
  return Ret;
}();

bool IsRegionBarrier(IROps Op) {
  return OpTraits[Op] & TRAIT_BARRIER;
}

// Static registers of both classes in one index space: GPRs first, then FPRs.
constexpr uint32_t MaxSRARegs = 2 * MaxSRAGPRs;

bool IsSRALoad(const IROp_Header* Op, uint32_t& OutReg) {
  if (Op->Op != OP_LOADREGISTER) {
    return false;
  }
  const auto* LoadOp = Op->C<IROp_LoadRegister>();
  if (LoadOp->Reg >= MaxSRAGPRs) {
    return false;
  }
  OutReg = LoadOp->Reg + (LoadOp->Class == RegClass::FPR ? MaxSRAGPRs : 0);
  return true;
}

bool IsSRAStore(Ref Node, const IROp_Header* Op, uint32_t& OutReg) {
  if (Op->Op != OP_STOREREGISTER) {
    return false;
  }
  const auto Phys = PhysicalRegister(Node);
  OutReg = Phys.Reg + (Phys.AsRegClass() == RegClass::FPRFixed ? MaxSRAGPRs : 0);
  return Phys.Reg < MaxSRAGPRs;
}

bool IsZeroExtend32(const IROp_Header* Op) {
  return Op->Op == OP_BFE && Op->C<IROp_Bfe>()->lsb == 0 && Op->C<IROp_Bfe>()->Width == 32;
}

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

// The number of low bits that can be set in the result of the host instruction for a GPR op. 64 if nothing is known.
// GetSrc1Bits returns the same for the first operand.
template<typename F>
uint8_t MaxResultBits(const IRListView& CurrentIR, const IROp_Header* Op, F&& GetSrc1Bits) {
  const auto BitsOf = [](uint64_t Value) { return static_cast<uint8_t>(std::bit_width(Value)); };
  uint64_t Const {}, Const2 {};

  switch (Op->Op) {
  case OP_CONSTANT: return BitsOf(Op->C<IROp_Constant>()->Constant);
  case OP_BFE: return Op->C<IROp_Bfe>()->Width;
  case OP_LOADMEM:
  case OP_LOADMEMTSO: return Op->C<IROp_LoadMem>()->Class == RegClass::GPR && Op->Size <= OpSize::i64Bit ? IR::OpSizeAsBits(Op->Size) : 64;
  case OP_NZCVSELECT:
    return TryGetInlineConst(CurrentIR, Op->Args[0], Const) && TryGetInlineConst(CurrentIR, Op->Args[1], Const2) ? BitsOf(Const | Const2) : 64;
  // Counts of at most 64, whatever the size.
  case OP_POPCOUNT:
  case OP_FINDTRAILINGZEROES:
  case OP_COUNTLEADINGZEROES: return 7;
  case OP_AND:
  case OP_ANDWITHFLAGS:
    if (Op->Size != OpSize::i32Bit && Op->Size != OpSize::i64Bit) {
      return 64;
    }
    return std::min({GetSrc1Bits(), static_cast<uint8_t>(IR::OpSizeAsBits(Op->Size)),
                     TryGetConstValue(CurrentIR, Op->Args[1], Const) ? BitsOf(Const) : uint8_t {64}});
  case OP_LSHR: {
    if (Op->Size != OpSize::i32Bit && Op->Size != OpSize::i64Bit) {
      return 64;
    }
    const uint8_t Src1Bits = std::min(GetSrc1Bits(), static_cast<uint8_t>(IR::OpSizeAsBits(Op->Size)));
    if (TryGetInlineConst(CurrentIR, Op->Args[1], Const) && Const < IR::OpSizeAsBits(Op->Size)) {
      return Src1Bits > Const ? Src1Bits - Const : 0;
    }
    return Src1Bits;
  }
  case OP_ADD:
  case OP_ADDSHIFT:
  case OP_ADDWITHFLAGS:
  case OP_SUB:
  case OP_SUBSHIFT:
  case OP_SUBWITHFLAGS:
  case OP_ANDSHIFT:
  case OP_ANDN:
  case OP_OR:
  case OP_ORLSHL:
  case OP_ORLSHR:
  case OP_XOR:
  case OP_XORSHIFT:
  case OP_NEG:
  case OP_NOT:
  case OP_LSHL:
  case OP_ASHR:
  case OP_ROR:
  case OP_EXTR:
  case OP_MUL:
  case OP_UMUL:
  case OP_SBFE:
  case OP_BFI:
  case OP_BFXIL: return Op->Size == OpSize::i32Bit ? 32 : 64;
  default: return 64;
  }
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
  case OP_MUL:
  case OP_UMUL:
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
      return (Op->Size == OpSize::i64Bit) ? 0x3FULL : 0x1FULL;
    }
    return ~0ULL;
  }

  case OP_UMULL:
  case OP_SMULL: return (ArgIdx == 0 || ArgIdx == 1) ? 0xFFFFFFFFULL : ~0ULL;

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

  case OP_STORECONTEXT: {
    const auto* Store = Op->C<IROp_StoreContext>();
    if (Store->Class == RegClass::GPR && ArgIdx == 0) {
      return SizeMask(Op->Size);
    }
    return ~0ULL;
  }

  case OP_NZCVSELECT: return OutMask & EmitMask;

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
  case OP_TESTNZ:
  case OP_TESTZ: return SizeMask(Op->Size);

  // SETF8/SETF16 read the sign+1 bit to compute V = bit[N] ^ bit[N-1].
  case OP_SETSMALLNZV: return (SizeMask(Op->Size) << 1) | 1ULL;

  case OP_ADDWITHFLAGS:
  case OP_SUBWITHFLAGS: return SizeMask(EmitOpSize);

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

// Whether a block has something to do because of this op.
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

// Whether this copies a static register to another one.
bool IsCopy(const IRListView& CurrentIR, const IROp_Header* Op) {
  if (Op->Op != OP_STOREREGISTER) {
    return false;
  }
  const auto* Value = CurrentIR.GetOp<IROp_Header>(Op->Args[0]);
  if (IsZeroExtend32(Value)) {
    Value = CurrentIR.GetOp<IROp_Header>(Value->Args[0]);
  }
  return Value->Op == OP_LOADREGISTER;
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
    return Bfe->lsb == 0 && Bfe->Width > 0 && Bfe->Width <= 64 &&
           ((Need & ~FieldMask(Bfe->Width, 0)) == 0ULL || IsZeroAbove(CurrentIR, CurrentIR.GetOp<IROp_Header>(Bfe->Src), Bfe->Width));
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

// At most what KnownBits of the pass returns. This doesn't know what is in the static registers, and says 0 if that matters.
uint8_t MinResultBits(const IRListView& CurrentIR, const IROp_Header* Op, uint32_t Depth = 0) {
  uint32_t Reg = 0;
  if (Depth == 8 || IsSRAGPRLoad(Op, Reg)) {
    return 0;
  }
  return MaxResultBits(CurrentIR, Op, [&] { return MinResultBits(CurrentIR, CurrentIR.GetOp<IROp_Header>(Op->Args[0]), Depth + 1); });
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
  Ref Node;
  IROp_Header* Op;
  // Bits of the result that something needs.
  uint64_t Demanded;
  uint32_t ID;
  // Neighbours in the chain of stores to the same static register within a region, or -1.
  int32_t OverwrittenByStoreIdx;
  int32_t PrevStoreIdx;
  // Heads of lists in ListEntries, or -1.
  int32_t FirstUse;
  int32_t FirstReader;
  bool Removed;
};

// Element of a list of the uses of a value, or of the loads that read a store to a static register.
struct ListEntry {
  int32_t Idx;
  int32_t Next;
  uint8_t ArgIdx;
};

struct UseEntry {
  int32_t UserIdx {};
  uint8_t ArgIdx {};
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

// Instruction of the region that DropCopies looks at. The indices below count from the start of the region.
struct RegionInst {
  IROp_Header* Op;
  Ref Node; // nullptr once it is removed
  OrderedNodeWrapper Value;
};

// A static register that holds the same value as another one since StoreIdx.
struct RegisterCopy {
  static constexpr uint32_t MaxReaders = 8;

  int32_t StoreIdx {};
  // Store that ends Src's copy of the value, or -1.
  int32_t SrcOverwrittenIdx {};
  // Last store to Src in the region before the copy, or -1.
  int32_t SrcStoreIdx {};
  uint8_t Src {};
  // Only bits [31:0] are the same, the copy's others are zero.
  bool Low32 {};
  uint8_t NumReaders {};
  std::array<int32_t, MaxReaders> Readers {};
};

class PartialRegisterBfiElimination final : public Pass {
public:
  void Run(IREmitter* IREmit) override;

private:
  enum class BlockWork : uint8_t {
    // Everything stays.
    Nothing,
    // Only a store in front of the first candidate could go away. That isn't worth a look.
    TooLittle,
    // Ops that nothing uses have to go away, and that is all.
    DeadCode,
    // The phases of Run can find something.
    Rewrite,
  };
  // The first op of a block that IsCandidate knows, and what is in front of it.
  struct Candidate {
    Ref Node;
    // The op in front of its region, and the static registers that this region has copied from others before it.
    Ref Front;
    uint32_t Copied;
    // CopyRegions has its region already.
    bool HasCopy;
  };
  bool FindCandidate(const IRListView& CurrentIR, Ref BlockNode, Candidate& Ret);
  BlockWork FindWork(const IRListView& CurrentIR, Ref BlockNode, const Candidate& First);
  void DropCopies(IREmitter* IREmit, const IRListView& CurrentIR, Ref Front);

  // By node ID: the bits of the result that something needs. All zero before Run gets to the first block.
  fextl::vector<uint64_t> NeededBits;

  // The regions of the current block with a copy that they overwrite, by the op in front of each. FindCandidate and FindWork fill this.
  fextl::vector<Ref> CopyRegions;
  // For DropCopies
  fextl::vector<RegionInst> Region;

  // The instructions of the current block. This and the arrays below only grow, nothing clears them.
  fextl::vector<BlockInst> Insts;
  uint32_t NumInsts {};
  // By node ID: IndexBase plus the index in Insts. Nodes of the blocks before this one are below IndexBase.
  fextl::vector<uint32_t> NodeToIdx;
  uint32_t IndexBase {1};

  fextl::vector<ListEntry> ListEntries;
  uint32_t NumListEntries {};
  fextl::vector<UseEntry> LiveUses;
  fextl::vector<PlannedBypass> ScratchPlan;
  std::array<RegisterCopy, MaxSRARegs> Copies;
  // Instructions that the phases about whole registers look at: accesses to static registers, the ends of regions and
  // zero extensions. If nothing else is between the ends of several regions, then only one of them is here.
  fextl::vector<int32_t> RegisterEvents;
  uint32_t NumRegisterEvents {};
  // For a load of a static register, the index of the value that the same region stored there, or -1.
  fextl::vector<int32_t> LoadedValue;

  uint8_t KnownBits(const IRListView& CurrentIR, int32_t Idx, uint32_t Depth = 0) const {
    // Both the operand and the stored value come before Idx, so this ends without the limit too. That is for translation time.
    if (Idx < 0 || Depth == 8) {
      return 64;
    }
    const IROp_Header* Op = Insts[Idx].Op;
    uint32_t Reg = 0;
    if (IsSRAGPRLoad(Op, Reg)) {
      return KnownBits(CurrentIR, LoadedValue[Idx], Depth + 1);
    }
    return MaxResultBits(CurrentIR, Op, [&] { return KnownBits(CurrentIR, LookupWrapIdx(Op->Args[0]), Depth + 1); });
  }

  int32_t LookupIdx(uint32_t ID) const {
    const uint32_t Idx = NodeToIdx[ID] - IndexBase;
    return Idx < NumInsts ? static_cast<int32_t>(Idx) : -1;
  }

  [[gnu::noinline]] void GrowForBlock() {
    constexpr size_t MaxRAArgs = *std::max_element(IR::IRRAArgs.begin(), IR::IRRAArgs.end() - 1);
    const size_t Size = std::max<size_t>(Insts.size() * 2, 256);
    Insts.resize(Size);
    RegisterEvents.resize(Size);
    LoadedValue.resize(Size);
    // One per operand, and one per load of a static register. The rewrites below can need more.
    ListEntries.resize(std::max(ListEntries.size(), Size * (MaxRAArgs + 1)));
  }

  void AddToList(int32_t& First, int32_t Idx, uint8_t ArgIdx = 0) {
    if (NumListEntries == ListEntries.size()) [[unlikely]] {
      ListEntries.resize(NumListEntries * 2);
    }
    ListEntries[NumListEntries] = {.Idx = Idx, .Next = First, .ArgIdx = ArgIdx};
    First = static_cast<int32_t>(NumListEntries++);
  }

  int32_t LookupWrapIdx(OrderedNodeWrapper Wrap) const {
    if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
      return -1;
    }
    return LookupIdx(Wrap.ID().Value);
  }
};

// Looks for the first op in a block that IsCandidate knows. If there is none, then CopyRegions is complete afterwards, and none of those
// copies has a zero extension.
bool PartialRegisterBfiElimination::FindCandidate(const IRListView& CurrentIR, Ref BlockNode, Candidate& Ret) {
  const IRListView View = CurrentIR;
  CopyRegions.clear();
  Ref Front = View.GetNode(View.GetOp<IROp_CodeBlock>(BlockNode)->Begin);
  // One bit per static register: it was copied from another one in this region.
  uint32_t Copied = 0;

  for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
    const auto Traits = OpTraits[IROp->Op];
    if (!(Traits & (TRAIT_PATTERN | TRAIT_BARRIER))) {
      continue;
    }

    uint32_t Reg = 0;
    if (Traits & TRAIT_BARRIER) {
      Front = CodeNode;
      Copied = 0;
    } else if (IsSRAStore(CodeNode, IROp, Reg)) {
      const uint32_t RegBit = 1U << Reg;
      if ((Copied & RegBit) && (CopyRegions.empty() || CopyRegions.back() != Front)) {
        CopyRegions.push_back(Front);
      }
      // A zero extension would be a candidate.
      const bool CopiesRegister = View.GetOp<IROp_Header>(IROp->Args[0])->Op == OP_LOADREGISTER;
      Copied = CopiesRegister ? Copied | RegBit : Copied & ~RegBit;
    } else if (IsCandidate(IROp)) {
      Ret = {
        .Node = CodeNode,
        .Front = Front,
        .Copied = Copied,
        .HasCopy = !CopyRegions.empty() && CopyRegions.back() == Front,
      };
      return true;
    }
  }
  return false;
}

// Computes the needed bits of the results in a block, and finds out if the phases of Run can change anything. In most blocks they can't, so
// this looks at each op only once, from the last one to the first, and doesn't make any lists. In front of the first candidate it only goes
// on if there is a reason to. If the phases have to run, then it goes through the whole block, because they use the needed bits.
//
// Copies don't count here, CopyRegions has those afterwards.
PartialRegisterBfiElimination::BlockWork
PartialRegisterBfiElimination::FindWork(const IRListView& CurrentIR, Ref BlockNode, const Candidate& First) {
  // A copy that nothing else points to, so that the base pointers stay in registers.
  const IRListView View = CurrentIR;
  uint64_t* const Needed = NeededBits.data();

  bool HasDeadCode = false;
  bool CanRewrite = false;
  // The current region overwrites a copy.
  bool HasCopy = false;
  bool InFrontOfFirst = false;
  // With assertions, Run goes on if this finds nothing, to see that the phases don't either. They need all needed bits for that.
  bool OnlyForAssertions = false;

  // One bit per static register, numbered like in IsSRAStore: a later store in the same region overwrites it.
  uint32_t Overwritten = 0;
  // What is needed of these registers before that. All bits of the others are needed.
  std::array<uint64_t, MaxSRAGPRs> NeededOfReg {};
  // One bit per register: phase 5 drops a later zero extension in this region if the value that is stored here has at most so many bits.
  uint32_t Extended = 0;
  std::array<uint8_t, MaxSRAGPRs> ExtendedWidth {};

  // Whether a value has at most Width bits. If it comes from a register then the stores before this have to answer that.
  const auto IsNarrow = [&](const IROp_Header* Value, uint8_t Width) {
    uint32_t Reg = 0;
    if (!IsSRAGPRLoad(Value, Reg)) {
      return MinResultBits(View, Value) <= Width;
    }
    const uint32_t RegBit = 1U << Reg;
    ExtendedWidth[Reg] = (Extended & RegBit) ? std::max(ExtendedWidth[Reg], Width) : Width;
    Extended |= RegBit;
    return false;
  };

  const auto* Block = View.GetOp<IROp_CodeBlock>(BlockNode);
  // This is BeginBlock, and there is nothing to know about that.
  const auto Begin = View.at(Block->Begin);
  auto It = View.at(Block->Last);
  for (; It != Begin; --It) {
    if (InFrontOfFirst && !CanRewrite && Extended == 0) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      OnlyForAssertions = true;
#else
      break;
#endif
    }

    const auto [CodeNode, IROp] = It();
    const auto [Traits, NumArgs] = OpInfos[IROp->Op];
    const uint32_t ID = It.ID().Value;
    const uint64_t Need = Needed[ID];

    if (Traits & TRAIT_SRA) {
      uint32_t Reg = 0;
      if (IsSRAStore(CodeNode, IROp, Reg)) {
        const uint32_t RegBit = 1U << Reg;
        const bool IsOverwritten = Overwritten & RegBit;
        Overwritten |= RegBit;
        HasCopy = HasCopy || (IsOverwritten && IsCopy(View, IROp));

        if (Reg < MaxSRAGPRs) {
          const uint64_t RegNeed = IsOverwritten ? NeededOfReg[Reg] : ~0ULL;
          NeededOfReg[Reg] = 0ULL;
          Needed[ID] = RegNeed;
          Needed[IROp->Args[0].ID().Value] |= RegNeed;

          if (!CanRewrite) {
            const auto* Value = View.GetOp<IROp_Header>(IROp->Args[0]);
            // Pattern 1. Without needed bits, either nothing reads the register, or only dead code does.
            CanRewrite = (IsOverwritten && (RegNeed == 0ULL || IsValidBfi(Value))) ||
                         // Phase 5. This doesn't clear the bit, because it doesn't know if the load is before or behind this store.
                         ((Extended & RegBit) && IsNarrow(Value, ExtendedWidth[Reg]));
          }
          continue;
        }
      } else if (IsSRAGPRLoad(IROp, Reg)) {
        // This only matters if the register is in Overwritten. If not, then the store before this doesn't look at it.
        NeededOfReg[Reg] |= Need;
      }
    }

    if ((Traits & TRAIT_PURE) && CodeNode->GetUses() == 0) {
      HasDeadCode = true;
    } else if ((Traits & TRAIT_PATTERN) && !CanRewrite) {
      CanRewrite = MayRewrite(View, IROp, Need);
      if (IROp->Op == OP_BFE && IROp->C<IROp_Bfe>()->lsb == 0) {
        CanRewrite = CanRewrite || IsNarrow(View.GetOp<IROp_Header>(IROp->C<IROp_Bfe>()->Src), IROp->C<IROp_Bfe>()->Width);
      }
    }

    if ((Traits & TRAIT_SIDE_EFFECTS) || Need != 0ULL) {
      for (uint8_t a = 0; a < NumArgs; ++a) {
        const OrderedNodeWrapper Arg = IROp->Args[a];
        if (!Arg.IsInvalid() && !Arg.IsImmediate()) {
          Needed[Arg.ID().Value] |= (Traits & TRAIT_DEMAND) ? ComputeArgDemand(View, IROp, a, Need) : ~0ULL;
        }
      }
    }

    if (Traits & TRAIT_BARRIER) {
      Overwritten = 0;
      if (HasCopy && !InFrontOfFirst) {
        CopyRegions.push_back(CodeNode);
      }
      HasCopy = false;
      // If an op without side effects turns out to be dead then it doesn't end a region for phase 5.
      if (Traits & TRAIT_SIDE_EFFECTS) {
        Extended = 0;
      }
    }

    if (CodeNode == First.Node) {
      // FindCandidate has looked at the copies from here on, but it can't know if this region overwrites them later.
      if (!First.HasCopy && (HasCopy || (Overwritten & First.Copied))) {
        CopyRegions.push_back(First.Front);
      }
      InFrontOfFirst = true;
    }
  }

  for (; It != Begin && !CanRewrite && !HasDeadCode; --It) {
    const auto [CodeNode, IROp] = It();
    HasDeadCode = (OpTraits[IROp->Op] & TRAIT_PURE) && CodeNode->GetUses() == 0;
  }

  if (CanRewrite && !OnlyForAssertions) {
    return BlockWork::Rewrite;
  }
  if (CanRewrite && !HasDeadCode) {
    return BlockWork::TooLittle;
  }
  return HasDeadCode ? BlockWork::DeadCode : BlockWork::Nothing;
}

// Copies between static registers. x86 code copies a register before a two-operand instruction overwrites it.
// The allocator merges a copy only with the instruction directly behind it, but compilers schedule others in between.
// If the copy is overwritten in the same region then nothing can observe it: no op in a region faults or leaves the
// block, and the RIP that an asynchronous signal sees is the one in front of the region. So its readers can read the
// original register, as long as that wasn't written, and the copy goes away.
//
// A region is only a few instructions long, so this looks for the uses of a value in the ops behind it instead of making lists.
void PartialRegisterBfiElimination::DropCopies(IREmitter* IREmit, const IRListView& CurrentIR, Ref Front) {
  const IRListView View = CurrentIR;
  Region.clear();
  for (auto It = ++View.at(Front);; ++It) {
    const auto [CodeNode, IROp] = It();
    if (IsRegionBarrier(IROp->Op)) {
      break;
    }
    Region.push_back({.Op = IROp, .Node = CodeNode, .Value = CodeNode->Wrapped(View.GetListData())});
  }
  const int32_t Size = static_cast<int32_t>(Region.size());

  // Puts the uses of a value in front of End into LiveUses, the first one first. Returns if these are all.
  const auto CollectUses = [&](int32_t Idx, int32_t End) -> bool {
    LiveUses.clear();
    const auto Value = Region[Idx].Value;
    uint32_t Left = Region[Idx].Node->GetUses();
    for (int32_t i = Idx + 1; i < End && Left != 0; ++i) {
      if (!Region[i].Node) {
        continue;
      }
      const IROp_Header* Op = Region[i].Op;
      const uint8_t NumArgs = OpInfos[Op->Op].NumArgs;
      for (uint8_t a = 0; a < NumArgs; ++a) {
        if (Op->Args[a] == Value) {
          LiveUses.push_back({.UserIdx = i, .ArgIdx = a});
          --Left;
        }
      }
    }
    return Left == 0;
  };

  const auto LastUse = [&](int32_t Idx) -> int32_t {
    if (!CollectUses(Idx, Size)) {
      return Size;
    }
    return LiveUses.empty() ? -1 : LiveUses.back().UserIdx;
  };

  const auto RemoveInst = [&](int32_t Idx) {
    IREmit->Remove(Region[Idx].Node);
    Region[Idx].Node = nullptr;
  };

  // Lets the users in LiveUses, which are all of them, read another load of the same value.
  const auto ReplaceLoad = [&](int32_t OldIdx, int32_t NewIdx) {
    for (const UseEntry& U : LiveUses) {
      IREmit->ReplaceNodeArgument(Region[U.UserIdx].Node, U.ArgIdx, Region[NewIdx].Node);
    }
    NeededBits[Region[NewIdx].Value.ID().Value] |= NeededBits[Region[OldIdx].Value.ID().Value];
    RemoveInst(OldIdx);
  };

  const auto CanDrop = [&](const RegisterCopy& Copy, int32_t Overwrite) -> bool {
    const int32_t End = Copy.SrcOverwrittenIdx >= 0 ? std::min(Overwrite, Copy.SrcOverwrittenIdx + 1) : Overwrite;
    for (uint32_t r = 0; r < Copy.NumReaders; ++r) {
      if (!Region[Copy.Readers[r]].Node) {
        continue;
      }
      if (!CollectUses(Copy.Readers[r], End)) {
        return false;
      }
      if (Copy.Low32) {
        for (const UseEntry& U : LiveUses) {
          const IROp_Header* UserOp = Region[U.UserIdx].Op;
          uint64_t Need = NeededBits[Region[U.UserIdx].Value.ID().Value];
          if (UserOp->Op != OP_STOREREGISTER) {
            Need = ComputeArgDemand(View, UserOp, U.ArgIdx, Need);
          }
          if ((Need >> 32) != 0) {
            return false;
          }
        }
      }
    }
    return true;
  };

  uint32_t ActiveCopies = 0;

  // Makes a load of the copy a load of the original. Two loads of a static register that are live at the same time cost
  // a move in the allocator, so this shares one where they would overlap.
  const auto RetargetLoad = [&](const RegisterCopy& Copy, int32_t LoadIdx) {
    uint32_t Reg = 0;
    for (int32_t k = LoadIdx - 1; k > Copy.StoreIdx; --k) {
      if (Region[k].Node && IsSRALoad(Region[k].Op, Reg) && Reg == Copy.Src && LastUse(k) > LoadIdx) {
        CollectUses(LoadIdx, Size);
        ReplaceLoad(LoadIdx, k);
        return;
      }
    }

    const int32_t Last = LastUse(LoadIdx);
    Region[LoadIdx].Op->CW<IROp_LoadRegister>()->Reg = Copy.Src % MaxSRAGPRs;
    if (Copy.SrcStoreIdx >= 0) {
      // The original can be a copy itself, and can still go away.
      auto& SrcCopy = Copies[Copy.Src];
      if (((ActiveCopies >> Copy.Src) & 1) && SrcCopy.StoreIdx == Copy.SrcStoreIdx) {
        if (SrcCopy.NumReaders == RegisterCopy::MaxReaders) {
          ActiveCopies &= ~(1U << Copy.Src);
        } else {
          SrcCopy.Readers[SrcCopy.NumReaders++] = LoadIdx;
        }
      }
    }
    for (int32_t k = LoadIdx + 1; k < Last; ++k) {
      if (Region[k].Node && IsSRALoad(Region[k].Op, Reg) && Reg == Copy.Src && CollectUses(k, Size)) {
        ReplaceLoad(k, LoadIdx);
      }
    }
  };

  std::array<int32_t, MaxSRARegs> LastStore;
  LastStore.fill(-1);
  bool Changed = false;

  for (int32_t i = 0; i < Size; ++i) {
    const IROp_Header* Op = Region[i].Op;
    if (!(OpTraits[Op->Op] & TRAIT_SRA) || !Region[i].Node) {
      continue;
    }

    uint32_t Reg = 0;
    if (IsSRALoad(Op, Reg)) {
      if ((ActiveCopies >> Reg) & 1) {
        auto& Copy = Copies[Reg];
        if (Copy.NumReaders == RegisterCopy::MaxReaders) {
          ActiveCopies &= ~(1U << Reg);
        } else {
          Copy.Readers[Copy.NumReaders++] = i;
        }
      }
      continue;
    }

    if (!IsSRAStore(Region[i].Node, Op, Reg)) {
      continue;
    }

    const uint32_t RegBit = 1U << Reg;
    if ((ActiveCopies & RegBit) && CanDrop(Copies[Reg], i)) {
      const RegisterCopy& Copy = Copies[Reg];
      for (uint32_t r = 0; r < Copy.NumReaders; ++r) {
        if (Region[Copy.Readers[r]].Node) {
          RetargetLoad(Copy, Copy.Readers[r]);
        }
      }
      // A copy of this copy is now one of the original.
      for (uint32_t Bits = ActiveCopies & ~RegBit; Bits != 0; Bits &= Bits - 1) {
        auto& Other = Copies[std::countr_zero(Bits)];
        if (Other.Src == Reg && Other.SrcOverwrittenIdx < 0) {
          Other.Src = Copy.Src;
          Other.SrcOverwrittenIdx = Copy.SrcOverwrittenIdx;
          Other.SrcStoreIdx = Copy.SrcStoreIdx;
          Other.Low32 |= Copy.Low32;
        }
      }
      RemoveInst(Copy.StoreIdx);
      Changed = true;
    }

    for (uint32_t Bits = ActiveCopies; Bits != 0; Bits &= Bits - 1) {
      auto& Copy = Copies[std::countr_zero(Bits)];
      if (Copy.Src == Reg && Copy.SrcOverwrittenIdx < 0) {
        Copy.SrcOverwrittenIdx = i;
      }
    }
    ActiveCopies &= ~RegBit;

    // The value is a load, maybe with a zero extension behind it. Both have to be in this region.
    const auto FindInst = [&](OrderedNodeWrapper Value) {
      int32_t Idx = i - 1;
      while (Idx >= 0 && !(Region[Idx].Node && Region[Idx].Value == Value)) {
        --Idx;
      }
      return Idx;
    };
    if (IsCopy(View, Op)) {
      const auto* Value = View.GetOp<IROp_Header>(Op->Args[0]);
      const bool Low32 = IsZeroExtend32(Value);
      const int32_t LoadIdx = Low32 && View.GetNode(Op->Args[0])->GetUses() != 1 ? -1 : FindInst(Low32 ? Value->Args[0] : Op->Args[0]);
      uint32_t Src = 0;
      if (LoadIdx >= 0 && IsSRALoad(Region[LoadIdx].Op, Src) && Src != Reg && LastStore[Src] < LoadIdx) {
        Copies[Reg] = RegisterCopy {
          .StoreIdx = i,
          .SrcOverwrittenIdx = -1,
          .SrcStoreIdx = LastStore[Src],
          .Src = static_cast<uint8_t>(Src),
          .Low32 = Low32,
        };
        ActiveCopies |= RegBit;
      }
    }
    LastStore[Reg] = i;
  }

  if (Changed) {
    for (int32_t i = Size - 1; i >= 0; --i) {
      if (Region[i].Node && (OpTraits[Region[i].Op->Op] & TRAIT_PURE) && Region[i].Node->GetUses() == 0) {
        RemoveInst(i);
      }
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

  if (NodeToIdx.size() < SSACount) {
    NodeToIdx.resize(SSACount, 0);
  }
  NeededBits.assign(SSACount, 0ULL);

  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    // Most of the code is in blocks without anything to do here, which the flag pass has found. Most of the others also stay as they are.
    Candidate First {};
    if (!BlockHeader->C<IROp_CodeBlock>()->MayHavePartials) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      LOGMAN_THROW_A_FMT(!FindCandidate(CurrentIR, BlockNode, First), "The flag pass has to find every candidate");
#endif
      continue;
    }
    const bool HasCandidate = FindCandidate(CurrentIR, BlockNode, First);
    const BlockWork Work = HasCandidate ? FindWork(CurrentIR, BlockNode, First) : BlockWork::Nothing;
    for (Ref Front : CopyRegions) {
      DropCopies(IREmit, CurrentIR, Front);
    }
    if (!HasCandidate || Work == BlockWork::TooLittle) {
      continue;
    }
    if (Work == BlockWork::DeadCode) {
      RemoveDeadCode(IREmit, CurrentIR, BlockNode);
      continue;
    }
#if !defined(ASSERTIONS_ENABLED) || !ASSERTIONS_ENABLED
    // With assertions, go on, to see that there really is nothing.
    if (Work == BlockWork::Nothing) {
      continue;
    }
#endif

    IndexBase += NumInsts;
    if (IndexBase > UINT32_MAX - SSACount) [[unlikely]] {
      std::fill(NodeToIdx.begin(), NodeToIdx.end(), 0);
      IndexBase = 1;
    }

    // Phase 1: Forward scan to build barrier-free region StoreRegister/LoadRegister
    // def-use chains and per-node SSA use lists.
    bool HasZeroExtend = false;
    std::array<int32_t, MaxSRAGPRs> ActiveStore {};
    ActiveStore.fill(-1);
    {
      // This looks at every op, so keep everything in locals.
      const IRListView View = CurrentIR;
      BlockInst* Inst = Insts.data();
      ListEntry* Entries = ListEntries.data();
      int32_t* Events = RegisterEvents.data();
      uint32_t* const ToIdx = NodeToIdx.data();
      const uint64_t* const Needed = NeededBits.data();
      const uint32_t Base = IndexBase;
      int32_t Capacity = Insts.size();
      uint32_t EntryCount = 0, EventCount = 0;
      // The number of events up to the last end of a region.
      uint32_t BarrierEventCount = 0;
      // An entry of ActiveStore only counts if it is behind the last end of a region.
      int32_t LastBarrier = -1;
      int32_t i = 0;

      const auto Code = View.GetCode(BlockNode);
      for (auto It = Code.begin(), End = Code.end(); It != End; ++It) {
        const auto [CodeNode, IROp] = *It;
        if (i == Capacity) [[unlikely]] {
          GrowForBlock();
          Inst = Insts.data();
          Entries = ListEntries.data();
          Events = RegisterEvents.data();
          Capacity = Insts.size();
        }

        const auto [Traits, NumArgs] = OpInfos[IROp->Op];
        const uint32_t ID = It.ID().Value;
        Inst[i] = {
          .Node = CodeNode,
          .Op = IROp,
          .Demanded = Needed[ID],
          .ID = ID,
          .OverwrittenByStoreIdx = -1,
          .PrevStoreIdx = -1,
          .FirstUse = -1,
          .FirstReader = -1,
          .Removed = false,
        };
        ToIdx[ID] = Base + i;

        // Record explicit SSA uses for every op in the block.
        for (uint8_t a = 0; a < NumArgs; ++a) {
          const OrderedNodeWrapper Arg = IROp->Args[a];
          if (Arg.IsInvalid() || Arg.IsImmediate()) {
            continue;
          }
          const uint32_t ArgIdx = ToIdx[Arg.ID().Value] - Base;
          if (ArgIdx < static_cast<uint32_t>(i)) {
            Entries[EntryCount] = {.Idx = i, .Next = Inst[ArgIdx].FirstUse, .ArgIdx = a};
            Inst[ArgIdx].FirstUse = static_cast<int32_t>(EntryCount++);
          }
        }

        HasZeroExtend |= IROp->Op == OP_BFE && IROp->C<IROp_Bfe>()->lsb == 0;

        if (Traits & TRAIT_BARRIER) {
          // Break all StoreRegister chains so guest GPR state stays exact
          // at every faulting op, GuestOpcode, or control-flow transfer.
          LastBarrier = i;
          if (EventCount != BarrierEventCount) {
            Events[EventCount++] = i;
            // The phases below can remove an op without side effects, and it doesn't end a region then.
            if (Traits & TRAIT_SIDE_EFFECTS) {
              BarrierEventCount = EventCount;
            }
          }
        } else if (Traits & TRAIT_REGISTER_EVENT) {
          Events[EventCount++] = i;

          uint32_t Reg = 0;
          if (IsSRAGPRLoad(IROp, Reg)) {
            if (ActiveStore[Reg] > LastBarrier) {
              auto& Store = Inst[ActiveStore[Reg]];
              Entries[EntryCount] = {.Idx = i, .Next = Store.FirstReader, .ArgIdx = 0};
              Store.FirstReader = static_cast<int32_t>(EntryCount++);
            }
          } else if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
            if (ActiveStore[Reg] > LastBarrier) {
              Inst[ActiveStore[Reg]].OverwrittenByStoreIdx = i;
              Inst[i].PrevStoreIdx = ActiveStore[Reg];
            }
            ActiveStore[Reg] = i;
          }
        }
        ++i;
      }

      NumInsts = i;
      NumListEntries = EntryCount;
      NumRegisterEvents = EventCount;
    }
    const int32_t M = static_cast<int32_t>(NumInsts);

    // Phase 2, the backward demanded-bits propagation, is in FindWork. DropCopies has removed the copies already.

    // Helper: verify that our tracked live uses match Node->GetUses() exactly.
    auto CollectLiveUses = [&](int32_t NodeIdx, fextl::vector<UseEntry>& OutUses) -> bool {
      OutUses.clear();
      const uint32_t TargetID = Insts[NodeIdx].ID;
      for (int32_t e = Insts[NodeIdx].FirstUse; e >= 0; e = ListEntries[e].Next) {
        const UseEntry U {.UserIdx = ListEntries[e].Idx, .ArgIdx = ListEntries[e].ArgIdx};
        if (Insts[U.UserIdx].Removed) {
          continue;
        }
        const OrderedNodeWrapper ArgWrap = Insts[U.UserIdx].Op->Args[U.ArgIdx];
        if (ArgWrap.IsInvalid() || ArgWrap.IsImmediate() || ArgWrap.ID().Value != TargetID) {
          continue;
        }
        OutUses.push_back(U);
      }
      return OutUses.size() == Insts[NodeIdx].Node->GetUses();
    };

    auto ReplaceAllTrackedUses = [&](int32_t OldIdx, int32_t NewIdx, const fextl::vector<UseEntry>& LiveUses) {
      Ref NewNode = Insts[NewIdx].Node;
      for (const UseEntry& U : LiveUses) {
        IREmit->ReplaceNodeArgument(Insts[U.UserIdx].Node, U.ArgIdx, NewNode);
        AddToList(Insts[NewIdx].FirstUse, U.UserIdx, U.ArgIdx);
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
      for (int32_t e = Insts[SrcIdx].FirstUse; e >= 0; e = ListEntries[e].Next) {
        const UseEntry U {.UserIdx = ListEntries[e].Idx, .ArgIdx = ListEntries[e].ArgIdx};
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
      IROp_Header* Op = Insts[i].Op;
      if (!(OpTraits[Op->Op] & TRAIT_PATTERN)) {
        if (CanRemoveDeadPure(i)) {
          RemoveInst(i);
          ChangedAny = true;
        }
        continue;
      }
      if (Insts[i].Removed) {
        continue;
      }

      uint32_t Reg = 0;

      // Pattern 1: Overwritten StoreRegister(r, Bfi) within a barrier-free region.
      if (IsSRAGPRStore(Insts[i].Node, Op, Reg) && Insts[i].OverwrittenByStoreIdx >= 0) {
        // Nothing reads the value from the register, like a zero that only breaks the dependency of the next write.
        bool HasReader = false;
        for (int32_t e = Insts[i].FirstReader; e >= 0 && !HasReader; e = ListEntries[e].Next) {
          const auto& Load = Insts[ListEntries[e].Idx];
          HasReader = !Load.Removed && Load.Node->GetUses() != 0;
        }
        if (!HasReader) {
          const int32_t NextStore = Insts[i].OverwrittenByStoreIdx;
          if (Insts[i].PrevStoreIdx >= 0) {
            Insts[Insts[i].PrevStoreIdx].OverwrittenByStoreIdx = NextStore;
          }
          Insts[NextStore].PrevStoreIdx = Insts[i].PrevStoreIdx;
          RemoveInst(i);
          ChangedAny = true;
          continue;
        }

        const int32_t BfiIdx = LookupWrapIdx(Op->Args[0]);
        if (BfiIdx >= 0 && !Insts[BfiIdx].Removed && IsValidBfi(Insts[BfiIdx].Op) && Insts[BfiIdx].Node->GetUses() == 1) {
          const auto* Bfi = Insts[BfiIdx].Op->C<IROp_Bfi>();
          const int32_t DestIdx = LookupWrapIdx(Bfi->Dest);
          const int32_t SrcIdx = LookupWrapIdx(Bfi->Src);
          if (DestIdx >= 0 && SrcIdx >= 0 && !Insts[DestIdx].Removed && !Insts[SrcIdx].Removed &&
              IsGPRNode(Insts[DestIdx].Op) && IsGPRNode(Insts[SrcIdx].Op)) {
              const uint64_t FM = FieldMask(Bfi->Width, Bfi->lsb);
              const uint64_t MM = BfiModifiedMask(Insts[BfiIdx].Op);
              const int32_t NextStore = Insts[i].OverwrittenByStoreIdx;

              ScratchPlan.clear();
              bool AllBypassable = true;

              for (int32_t e = Insts[i].FirstReader; e >= 0; e = ListEntries[e].Next) {
                const int32_t LoadIdx = ListEntries[e].Idx;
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
                  const uint64_t EdgeMask = ComputeArgDemand(CurrentIR, UserOp, U.ArgIdx, Insts[U.UserIdx].Demanded);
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
                    const uint64_t UserOut = Insts[U.UserIdx].Demanded & SizeMask(UserEmitSize);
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
                  AddToList(Insts[P.TargetIdx].FirstUse, P.UserIdx, P.ArgIdx);
                }

                for (int32_t e = Insts[i].FirstReader; e >= 0; e = ListEntries[e].Next) {
                  const int32_t LoadIdx = ListEntries[e].Idx;
                  if (!Insts[LoadIdx].Removed && Insts[LoadIdx].Node->GetUses() == 0) {
                    RemoveInst(LoadIdx);
                  }
                }

                // Chain PrevStoreIdx's overwrite target directly to NextStore so
                // earlier stores in the same region can collapse in this same sweep.
                if (Insts[i].PrevStoreIdx >= 0) {
                  Insts[Insts[i].PrevStoreIdx].OverwrittenByStoreIdx = NextStore;
                  Insts[NextStore].PrevStoreIdx = Insts[i].PrevStoreIdx;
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
          const uint64_t Need = Insts[i].Demanded;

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
                AddToList(Insts[OrigIdx].FirstUse, i, IROp_Bfi::Dest_Index);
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
          const uint64_t Need = Insts[i].Demanded;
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
        if (Lsb == 0 && Width > 0 && Width <= 64 &&
            ((Insts[i].Demanded & ~FieldMask(Width, 0)) == 0ULL ||
             (Op->Op == OP_BFE && !SrcWrap.IsInvalid() && IsZeroAbove(CurrentIR, CurrentIR.GetOp<IROp_Header>(SrcWrap), Width)))) {
          const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
          if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) && CollectLiveUses(i, LiveUses) &&
              !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
            // The users now rely on the zero bits of the source.
            Insts[SrcIdx].Demanded |= Insts[i].Demanded;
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
        if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) && (Insts[i].Demanded & ~(ConstMask & EmitMask)) == 0ULL &&
            CollectLiveUses(i, LiveUses) && !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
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

    LOGMAN_THROW_A_FMT(Work == BlockWork::Rewrite || !ChangedAny, "FindWork has to find everything that the phases change");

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
          if (Lsb == 0 && Width > 0 && Width <= 64 &&
              ((Insts[i].Demanded & ~FieldMask(Width, 0)) == 0ULL ||
               (Op->Op == OP_BFE && !SrcWrap.IsInvalid() && IsZeroAbove(CurrentIR, CurrentIR.GetOp<IROp_Header>(SrcWrap), Width)))) {
            const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
            if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) && CollectLiveUses(i, LiveUses) &&
                !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
              Insts[SrcIdx].Demanded |= Insts[i].Demanded;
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

    // Phase 5: zero extensions of values that don't have the bits in the first place, like a byte that was just loaded or the
    // result of SETcc. What is left of a 32-bit register copy is a 64-bit move. Apple cores rename that, while a 32-bit move
    // takes an ALU and a cycle. This has to be last, as the phases above drop truncations that the demanded bits don't need.
    if (HasZeroExtend) {
      std::array<int32_t, MaxSRAGPRs> StoredValue {};
      StoredValue.fill(-1);
      for (uint32_t e = 0; e < NumRegisterEvents; ++e) {
        const int32_t i = RegisterEvents[e];
        if (Insts[i].Removed) {
          continue;
        }
        const IROp_Header* Op = Insts[i].Op;
        uint32_t Reg = 0;
        if (IsSRAGPRLoad(Op, Reg)) {
          LoadedValue[i] = StoredValue[Reg];
        } else if (IsSRAGPRStore(Insts[i].Node, Op, Reg)) {
          StoredValue[Reg] = LookupWrapIdx(Op->Args[0]);
        } else if (Op->Op == OP_BFE) {
          const auto* Bfe = Op->C<IROp_Bfe>();
          const int32_t SrcIdx = LookupWrapIdx(Bfe->Src);
          if (Bfe->lsb == 0 && KnownBits(CurrentIR, SrcIdx) <= Bfe->Width && CollectLiveUses(i, LiveUses) &&
              !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
            LOGMAN_THROW_A_FMT(Work == BlockWork::Rewrite, "FindWork has to find everything that the phases change");
            ReplaceAllTrackedUses(i, SrcIdx, LiveUses);
            RemoveInst(i);
          }
        } else if (IsRegionBarrier(Op->Op)) {
          // The handler of a fault can put anything in the registers. Values that aren't in one stay as they are.
          StoredValue.fill(-1);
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
