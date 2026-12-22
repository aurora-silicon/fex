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
bool IsNonBarrierOp(IROps Op) {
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
bool IsNonBarrierVectorOp(IROps Op) {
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

bool IsRegionBarrier(IROps Op) {
  return !IsNonBarrierOp(Op) && !IsNonBarrierVectorOp(Op);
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
  fextl::vector<BlockInst> Insts;
  fextl::vector<uint64_t> Demanded;
  fextl::vector<int32_t> NodeToIdx;
  fextl::vector<uint32_t> NodeToIdxGen;
  uint32_t CurrentGen {0};

  // Per-block SRA StoreRegister/LoadRegister tracking within barrier-free regions.
  fextl::vector<int32_t> OverwrittenByStoreIdx;
  fextl::vector<int32_t> PrevStoreIdx;
  fextl::vector<fextl::vector<int32_t>> StoreReaders;
  fextl::vector<fextl::vector<UseEntry>> UsesOf;
  fextl::vector<PlannedBypass> ScratchPlan;
  std::array<RegisterCopy, MaxSRARegs> Copies;
  // Instructions that the phases about whole registers look at: accesses to static registers, the ends of regions and
  // zero extensions.
  fextl::vector<int32_t> RegisterEvents;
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

void PartialRegisterBfiElimination::Run(IREmitter* IREmit) {
  FEXCORE_PROFILE_SCOPED("PassManager::PartialRegisterBfiElimination");

  auto CurrentIR = IREmit->ViewIR();
  const uint32_t SSACount = CurrentIR.GetSSACount();
  if (SSACount == 0) {
    return;
  }

  if (NodeToIdx.size() < SSACount) {
    NodeToIdx.resize(SSACount, -1);
    NodeToIdxGen.resize(SSACount, 0);
  }

  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    Insts.clear();
    bool HasCandidate = false;
    bool HasZeroExtend = false;
    bool HasCopy = false;

    for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
      switch (IROp->Op) {
      case OP_BFI:
      case OP_BFXIL:
      case OP_AND: HasCandidate = true; break;
      case OP_BFE:
        if (IROp->C<IROp_Bfe>()->lsb == 0) {
          HasCandidate = true;
        }
        break;
      case OP_SBFE:
        if (IROp->C<IROp_Sbfe>()->lsb == 0) {
          HasCandidate = true;
        }
        break;
      case OP_STOREREGISTER: {
        const auto* Value = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
        if (IsZeroExtend32(Value)) {
          Value = CurrentIR.GetOp<IROp_Header>(Value->Args[0]);
        }
        HasCopy |= Value->Op == OP_LOADREGISTER;
        break;
      }
      default: break;
      }
      HasZeroExtend |= IROp->Op == OP_BFE && IROp->C<IROp_Bfe>()->lsb == 0;
      Insts.push_back(BlockInst {
        .Node = CodeNode,
        .Op = IROp,
        .ID = CurrentIR.GetID(CodeNode).Value,
        .Removed = false,
      });
    }

    if (!HasCandidate && !HasCopy) {
      continue;
    }

    if (++CurrentGen == 0) {
      std::fill(NodeToIdxGen.begin(), NodeToIdxGen.end(), 0);
      CurrentGen = 1;
    }

    const int32_t M = static_cast<int32_t>(Insts.size());
    Demanded.assign(M, 0ULL);
    OverwrittenByStoreIdx.assign(M, -1);
    PrevStoreIdx.assign(M, -1);
    if (StoreReaders.size() < static_cast<size_t>(M)) {
      StoreReaders.resize(M);
    }
    if (UsesOf.size() < static_cast<size_t>(M)) {
      UsesOf.resize(M);
    }
    for (int32_t i = 0; i < M; ++i) {
      StoreReaders[i].clear();
      UsesOf[i].clear();
      const uint32_t ID = Insts[i].ID;
      if (ID < NodeToIdx.size()) {
        NodeToIdx[ID] = i;
        NodeToIdxGen[ID] = CurrentGen;
      }
    }

    // Phase 1: Forward scan to build barrier-free region StoreRegister/LoadRegister
    // def-use chains and per-node SSA use lists.
    std::array<int32_t, MaxSRAGPRs> ActiveStore {};
    ActiveStore.fill(-1);
    RegisterEvents.clear();

    for (int32_t i = 0; i < M; ++i) {
      const auto& Inst = Insts[i];
      const IROp_Header* Op = Inst.Op;

      // Record explicit SSA uses for every op in the block.
      const uint8_t NumArgs = IR::GetRAArgs(Op->Op);
      for (uint8_t a = 0; a < NumArgs; ++a) {
        const OrderedNodeWrapper Arg = Op->Args[a];
        if (Arg.IsInvalid() || Arg.IsImmediate()) {
          continue;
        }
        const int32_t ArgIdx = LookupIdx(Arg.ID().Value);
        if (ArgIdx >= 0) {
          UsesOf[ArgIdx].push_back(UseEntry {.UserIdx = i, .ArgIdx = a});
        }
      }

      uint32_t Reg = 0;
      if (IsSRAGPRLoad(Op, Reg)) {
        if (ActiveStore[Reg] >= 0) {
          StoreReaders[ActiveStore[Reg]].push_back(i);
        }
        RegisterEvents.push_back(i);
      } else if (IsSRAGPRStore(Inst.Node, Op, Reg)) {
        if (ActiveStore[Reg] >= 0) {
          OverwrittenByStoreIdx[ActiveStore[Reg]] = i;
          PrevStoreIdx[i] = ActiveStore[Reg];
        }
        ActiveStore[Reg] = i;
        RegisterEvents.push_back(i);
      } else if (Op->Op == OP_LOADREGISTER || Op->Op == OP_STOREREGISTER || Op->Op == OP_BFE) {
        RegisterEvents.push_back(i);
      } else if (IsRegionBarrier(Op->Op)) {
        RegisterEvents.push_back(i);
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

      uint32_t Reg = 0;
      if (IsSRAGPRStore(Inst.Node, Op, Reg)) {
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

      if (IsSRAGPRLoad(Op, Reg)) {
        DemandedReg[Reg] |= Demanded[i];
        continue;
      }

      const bool NonBarrier = !IsRegionBarrier(Op->Op);
      const bool SideEffects = IR::HasSideEffects(Op->Op);
      const uint8_t NumArgs = IR::GetRAArgs(Op->Op);

      for (uint8_t a = 0; a < NumArgs; ++a) {
        const OrderedNodeWrapper Arg = Op->Args[a];
        if (Arg.IsInvalid() || Arg.IsImmediate()) {
          continue;
        }
        const int32_t ArgIdx = LookupIdx(Arg.ID().Value);
        if (ArgIdx < 0) {
          continue;
        }
        if (!SideEffects && Demanded[i] == 0ULL) {
          continue;
        }
        Demanded[ArgIdx] |= ComputeArgDemand(CurrentIR, Op, a, Demanded[i]);
      }

      if (!NonBarrier) {
        DemandedReg.fill(~0ULL);
      }
    }

    // Helper: verify that our tracked live uses match Node->GetUses() exactly.
    auto CollectLiveUses = [&](int32_t NodeIdx, fextl::vector<UseEntry>& OutUses) -> bool {
      OutUses.clear();
      const uint32_t TargetID = Insts[NodeIdx].ID;
      for (const UseEntry& U : UsesOf[NodeIdx]) {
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
        UsesOf[NewIdx].push_back(U);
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
      if (OpCode == OP_INLINECONSTANT || OpCode == OP_INLINEENTRYPOINTOFFSET) {
        return false;
      }
      return IR::GetHasDest(OpCode) && !IR::HasSideEffects(OpCode) && Insts[Idx].Node->GetUses() == 0;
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
      for (const UseEntry& U : UsesOf[SrcIdx]) {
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

    fextl::vector<UseEntry> LiveUses;
    bool ChangedAny = false;

    // Phase 2b: copies between static registers. x86 code copies a register before a two-operand instruction overwrites it.
    // The allocator merges a copy only with the instruction directly behind it, but compilers schedule others in between.
    // If the copy is overwritten in the same region then nothing can observe it: no op in a region faults or leaves the
    // block, and the RIP that an asynchronous signal sees is the one in front of the region. So its readers can read the
    // original register, as long as that wasn't written, and the copy goes away.
    if (HasCopy) {
      std::array<int32_t, MaxSRARegs> LastStore {};
      std::array<int32_t, MaxSRARegs> RegionStore {};
      LastStore.fill(-1);
      RegionStore.fill(-1);
      uint32_t ActiveCopies = 0;
      int32_t LastBarrier = -1;

      const auto LastLiveUse = [&](int32_t Idx) -> int32_t {
        int32_t Last = -1;
        if (!CollectLiveUses(Idx, LiveUses)) {
          return M;
        }
        for (const UseEntry& U : LiveUses) {
          Last = std::max(Last, U.UserIdx);
        }
        return Last;
      };

      const auto CanDropCopy = [&](const RegisterCopy& Copy, int32_t Overwrite) -> bool {
        for (uint32_t r = 0; r < Copy.NumReaders; ++r) {
          if (Insts[Copy.Readers[r]].Removed) {
            continue;
          }
          if (!CollectLiveUses(Copy.Readers[r], LiveUses)) {
            return false;
          }
          for (const UseEntry& U : LiveUses) {
            if (U.UserIdx >= Overwrite || (Copy.SrcOverwrittenIdx >= 0 && U.UserIdx > Copy.SrcOverwrittenIdx)) {
              return false;
            }
            if (Copy.Low32) {
              const IROp_Header* UserOp = Insts[U.UserIdx].Op;
              const uint64_t Need = UserOp->Op == OP_STOREREGISTER ? Demanded[U.UserIdx] :
                                                                    ComputeArgDemand(CurrentIR, UserOp, U.ArgIdx, Demanded[U.UserIdx]);
              if ((Need >> 32) != 0) {
                return false;
              }
            }
          }
        }
        return true;
      };

      // Makes a load of the copy a load of the original. Two loads of a static register that are live at the same time cost
      // a move in the allocator, so this shares one where they would overlap.
      const auto RetargetLoad = [&](const RegisterCopy& Copy, int32_t LoadIdx) {
        uint32_t Reg = 0;
        for (int32_t k = LoadIdx - 1; k > Copy.StoreIdx; --k) {
          if (!Insts[k].Removed && IsSRALoad(Insts[k].Op, Reg) && Reg == Copy.Src && LastLiveUse(k) > LoadIdx) {
            if (CollectLiveUses(LoadIdx, LiveUses)) {
              Demanded[k] |= Demanded[LoadIdx];
              ReplaceAllTrackedUses(LoadIdx, k, LiveUses);
              RemoveInst(LoadIdx);
              return;
            }
            break;
          }
        }

        const int32_t Last = LastLiveUse(LoadIdx);
        Insts[LoadIdx].Op->CW<IROp_LoadRegister>()->Reg = Copy.Src % MaxSRAGPRs;
        if (Copy.SrcStoreIdx >= 0) {
          StoreReaders[Copy.SrcStoreIdx].push_back(LoadIdx);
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
          if (!Insts[k].Removed && IsSRALoad(Insts[k].Op, Reg) && Reg == Copy.Src && CollectLiveUses(k, LiveUses)) {
            Demanded[LoadIdx] |= Demanded[k];
            ReplaceAllTrackedUses(k, LoadIdx, LiveUses);
            RemoveInst(k);
          }
        }
      };

      for (const int32_t i : RegisterEvents) {
        const IROp_Header* Op = Insts[i].Op;
        if (Insts[i].Removed) {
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

        if (!IsSRAStore(Insts[i].Node, Op, Reg)) {
          if (IsRegionBarrier(Op->Op)) {
            ActiveCopies = 0;
            RegionStore.fill(-1);
            LastBarrier = i;
          }
          continue;
        }

        const uint32_t RegBit = 1U << Reg;
        if (ActiveCopies & RegBit) {
          const RegisterCopy& Copy = Copies[Reg];
          if (CanDropCopy(Copy, i)) {
            for (uint32_t r = 0; r < Copy.NumReaders; ++r) {
              if (!Insts[Copy.Readers[r]].Removed) {
                RetargetLoad(Copy, Copy.Readers[r]);
              }
            }
            if (Reg < MaxSRAGPRs) {
              const int32_t Prev = PrevStoreIdx[Copy.StoreIdx];
              if (Prev >= 0) {
                OverwrittenByStoreIdx[Prev] = i;
              }
              PrevStoreIdx[i] = Prev;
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
            ChangedAny = true;
          }
        }

        for (uint32_t Bits = ActiveCopies; Bits != 0; Bits &= Bits - 1) {
          auto& Copy = Copies[std::countr_zero(Bits)];
          if (Copy.Src == Reg && Copy.SrcOverwrittenIdx < 0) {
            Copy.SrcOverwrittenIdx = i;
          }
        }
        ActiveCopies &= ~RegBit;

        const int32_t ValueIdx = LookupWrapIdx(Op->Args[0]);
        if (ValueIdx >= 0) {
          const IROp_Header* Value = Insts[ValueIdx].Op;
          const bool Low32 = IsZeroExtend32(Value) && Insts[ValueIdx].Node->GetUses() == 1;
          const int32_t LoadIdx = Low32 ? LookupWrapIdx(Value->C<IROp_Bfe>()->Src) : ValueIdx;
          uint32_t Src = 0;
          if (LoadIdx > LastBarrier && IsSRALoad(Insts[LoadIdx].Op, Src) && Src != Reg && LastStore[Src] < LoadIdx) {
            Copies[Reg] = RegisterCopy {
              .StoreIdx = i,
              .SrcOverwrittenIdx = -1,
              .SrcStoreIdx = RegionStore[Src],
              .Src = static_cast<uint8_t>(Src),
              .Low32 = Low32,
            };
            ActiveCopies |= RegBit;
          }
        }
        LastStore[Reg] = i;
        RegionStore[Reg] = i;
      }
    }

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
        // Nothing reads the value from the register, like a zero that only breaks the dependency of the next write.
        const bool HasReader = std::any_of(StoreReaders[i].begin(), StoreReaders[i].end(), [&](int32_t LoadIdx) {
          return !Insts[LoadIdx].Removed && Insts[LoadIdx].Node->GetUses() != 0;
        });
        if (!HasReader) {
          const int32_t NextStore = OverwrittenByStoreIdx[i];
          if (PrevStoreIdx[i] >= 0) {
            OverwrittenByStoreIdx[PrevStoreIdx[i]] = NextStore;
          }
          PrevStoreIdx[NextStore] = PrevStoreIdx[i];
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
              const int32_t NextStore = OverwrittenByStoreIdx[i];

              ScratchPlan.clear();
              bool AllBypassable = true;

              for (const int32_t LoadIdx : StoreReaders[i]) {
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
                  UsesOf[P.TargetIdx].push_back(UseEntry {.UserIdx = P.UserIdx, .ArgIdx = P.ArgIdx});
                }

                for (const int32_t LoadIdx : StoreReaders[i]) {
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
                UsesOf[OrigIdx].push_back(UseEntry {.UserIdx = i, .ArgIdx = IROp_Bfi::Dest_Index});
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
        if (Lsb == 0 && Width > 0 && Width <= 64 &&
            ((Demanded[i] & ~FieldMask(Width, 0)) == 0ULL ||
             (Op->Op == OP_BFE && !SrcWrap.IsInvalid() && IsZeroAbove(CurrentIR, CurrentIR.GetOp<IROp_Header>(SrcWrap), Width)))) {
          const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
          if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) && CollectLiveUses(i, LiveUses) &&
              !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
            // The users now rely on the zero bits of the source.
            Demanded[SrcIdx] |= Demanded[i];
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
            ((Demanded[i] & ~FieldMask(Width, 0)) == 0ULL ||
             (Op->Op == OP_BFE && !SrcWrap.IsInvalid() && IsZeroAbove(CurrentIR, CurrentIR.GetOp<IROp_Header>(SrcWrap), Width)))) {
            const int32_t SrcIdx = LookupWrapIdx(SrcWrap);
            if (SrcIdx >= 0 && !Insts[SrcIdx].Removed && IsGPRNode(Insts[SrcIdx].Op) && CollectLiveUses(i, LiveUses) &&
                !WouldBreakCoalescing(i, SrcIdx, LiveUses)) {
              Demanded[SrcIdx] |= Demanded[i];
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
      if (LoadedValue.size() < static_cast<size_t>(M)) {
        LoadedValue.resize(M);
      }
      for (const int32_t i : RegisterEvents) {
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
