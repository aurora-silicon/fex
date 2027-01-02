// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Post-middle-end constant propagation, algebraic folding, context forwarding/DCSE, dead flag elimination, and bounded CSE
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <CodeEmitter/Emitter.h>

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <utility>

namespace FEXCore::IR {
namespace {

  constexpr size_t MaxSRAGPRs = 16;
  constexpr size_t MaxCtxTrackEntries = 24;
  constexpr size_t MaxDCSETrackedSlots = 64;
  constexpr size_t VNTableSize = 256;
  constexpr size_t VNTableMask = VNTableSize - 1;
  constexpr uint32_t MaxCSEWindowOps = 24;
  constexpr uint32_t MaxCtxLoadCSEWindowOps = 24;
  constexpr uint32_t MaxCtxForwardWindowOps = 64;

  // Flag bit masks matching FEX's post-RFCE flag liveness model.
  constexpr uint8_t FLAG_N = 1U << 0;
  constexpr uint8_t FLAG_Z = 1U << 1;
  constexpr uint8_t FLAG_C = 1U << 2;
  constexpr uint8_t FLAG_V = 1U << 3;
  constexpr uint8_t FLAG_P = 1U << 4;
  constexpr uint8_t FLAG_A = 1U << 5;
  constexpr uint8_t FLAG_NZCV = FLAG_N | FLAG_Z | FLAG_C | FLAG_V;
  constexpr uint8_t FLAG_ALL = FLAG_NZCV | FLAG_P | FLAG_A;

  constexpr uint64_t OpSizeMask(OpSize Size) {
    switch (Size) {
    case OpSize::i8Bit: return 0xFFULL;
    case OpSize::i16Bit: return 0xFFFFULL;
    case OpSize::i32Bit: return 0xFFFF'FFFFULL;
    case OpSize::i64Bit: return ~0ULL;
    default: return 0ULL;
    }
  }

  constexpr unsigned OpSizeBits(OpSize Size) {
    switch (Size) {
    case OpSize::i8Bit: return 8U;
    case OpSize::i16Bit: return 16U;
    case OpSize::i32Bit: return 32U;
    case OpSize::i64Bit: return 64U;
    default: return 0U;
    }
  }

  constexpr uint64_t LowBitsMask(unsigned Width) {
    if (Width == 0) {
      return 0ULL;
    }
    if (Width >= 64) {
      return ~0ULL;
    }
    return (1ULL << Width) - 1ULL;
  }

  constexpr uint64_t SignExtendBits(uint64_t Val, unsigned Bits) {
    if (Bits == 0 || Bits >= 64) {
      return Val;
    }
    const uint64_t SignBit = 1ULL << (Bits - 1U);
    const uint64_t Masked = Val & LowBitsMask(Bits);
    return (Masked & SignBit) ? (Masked | ~LowBitsMask(Bits)) : Masked;
  }

  constexpr uint64_t ApplyIRShiftConst(uint64_t Val, ShiftType Shift, uint8_t ShiftAmt, unsigned Bits) {
    const uint64_t Mask = LowBitsMask(Bits);
    const uint64_t M = Val & Mask;
    const unsigned Sh = static_cast<unsigned>(ShiftAmt) & (Bits - 1U);
    if (Sh == 0) {
      return M;
    }
    switch (Shift) {
    case ShiftType::LSL: return (M << Sh) & Mask;
    case ShiftType::LSR: return M >> Sh;
    case ShiftType::ASR: return static_cast<uint64_t>(static_cast<int64_t>(SignExtendBits(M, Bits)) >> Sh) & Mask;
    case ShiftType::ROR: return ((M >> Sh) | (M << (Bits - Sh))) & Mask;
    default: return M;
    }
  }

  constexpr void ShiftKnownBits(uint64_t KZ, uint64_t KO, ShiftType Shift, uint8_t ShiftAmt, unsigned Bits, uint64_t& OutKZ, uint64_t& OutKO) {
    const uint64_t Mask = LowBitsMask(Bits);
    const uint64_t UpperZero = ~Mask;
    const unsigned Sh = static_cast<unsigned>(ShiftAmt) & (Bits - 1U);
    if (Sh == 0) {
      OutKZ = KZ | UpperZero;
      OutKO = KO & Mask;
      return;
    }
    const uint64_t MKZ = KZ & Mask;
    const uint64_t MKO = KO & Mask;
    switch (Shift) {
    case ShiftType::LSL:
      OutKZ = UpperZero | ((MKZ << Sh) & Mask) | LowBitsMask(Sh);
      OutKO = (MKO << Sh) & Mask;
      return;
    case ShiftType::LSR:
      OutKZ = UpperZero | (MKZ >> Sh) | (~LowBitsMask(Bits - Sh) & Mask);
      OutKO = MKO >> Sh;
      return;
    case ShiftType::ASR: {
      const uint64_t SignBit = 1ULL << (Bits - 1U);
      const uint64_t Fill = ~LowBitsMask(Bits - Sh) & Mask;
      OutKZ = UpperZero | (MKZ >> Sh) | ((MKZ & SignBit) ? Fill : 0ULL);
      OutKO = (MKO >> Sh) | ((MKO & SignBit) ? Fill : 0ULL);
      return;
    }
    case ShiftType::ROR:
      OutKZ = UpperZero | (((MKZ >> Sh) | (MKZ << (Bits - Sh))) & Mask);
      OutKO = ((MKO >> Sh) | (MKO << (Bits - Sh))) & Mask;
      return;
    default:
      OutKZ = UpperZero;
      OutKO = 0ULL;
      return;
    }
  }

  constexpr uint64_t ReverseBits(uint64_t Val, unsigned Bits) {
    uint64_t Out = 0;
    for (unsigned i = 0; i < Bits; ++i) {
      Out = (Out << 1) | ((Val >> i) & 1ULL);
    }
    return Out;
  }

  constexpr bool IsValidMemImm(uint32_t AccessBytes, int64_t Offset) {
    if (AccessBytes == 0 || AccessBytes > 16 || (AccessBytes & (AccessBytes - 1)) != 0) {
      return false;
    }
    if (Offset >= -256 && Offset <= 255) {
      return true;
    }
    if (Offset >= 0 && (static_cast<uint64_t>(Offset) & (AccessBytes - 1)) == 0 && static_cast<uint64_t>(Offset) <= 4095ULL * AccessBytes) {
      return true;
    }
    return false;
  }

  constexpr bool IsSafeDirectContextOffset(uint32_t Offset, uint32_t ByteSize) {
    const uint64_t End = static_cast<uint64_t>(Offset) + ByteSize;
    constexpr uint64_t GregsBegin = offsetof(Core::CPUState, gregs);
    constexpr uint64_t GregsEnd = GregsBegin + sizeof(Core::CPUState::gregs);
    constexpr uint64_t XmmBegin = offsetof(Core::CPUState, xmm);
    constexpr uint64_t XmmEnd = XmmBegin + sizeof(Core::CPUState::xmm);
    if (Offset < GregsEnd && End > GregsBegin) {
      return false;
    }
    if (Offset < XmmEnd && End > XmmBegin) {
      return false;
    }
    return true;
  }

  // Pure-marked ops that lower to host runtime calls or inspect non-SSA guest state.
  constexpr bool IsRuntimeHelperPureOp(IROps Op) {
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

  // Ops that cannot modify CpuState (except explicit StoreContext/StoreContextPair/ContextClear/StoreMem(ToContext)).
  constexpr bool IsNonContextWritingSideEffectOp(IROps Op) {
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_AXFLAG:
    case OP_FCMP:
    case OP_CMPPAIRZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_SWITCHJUMP:
    case OP_STOREMEMTSO:
    case OP_STOREMEMPAIR:
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_SPILLREGISTER:
    case OP_SPILLREGISTERPAIR:
    case OP_ATOMICFETCHADD:
    case OP_ATOMICFETCHSUB:
    case OP_ATOMICFETCHAND:
    case OP_ATOMICFETCHCLR:
    case OP_ATOMICFETCHOR:
    case OP_ATOMICFETCHXOR:
    case OP_ATOMICFETCHNEG:
    case OP_ATOMICSWAP:
    case OP_CAS:
    case OP_CASPAIR:
    case OP_FENCE:
    case OP_PREFETCH:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_YIELD: return true;
    default: return false;
    }
  }

  // Ops that neither read CpuState nor can fault/exit into a signal handler or runtime call.
  constexpr bool IsNonContextReadingSideEffectOp(IROps Op) {
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_AXFLAG:
    case OP_FCMP:
    case OP_CMPPAIRZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_SWITCHJUMP:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_CONTEXTCLEAR:
    case OP_SPILLREGISTER:
    case OP_SPILLREGISTERPAIR:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_PREFETCH:
    case OP_YIELD: return true;
    default: return false;
    }
  }

  // Side-effect ops that preserve all static-RA guest GPR values.
  constexpr bool IsSRAGPRPreservingSideEffectOp(IROps Op) {
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_CONTEXTCLEAR:
    case OP_STOREMEM:
    case OP_STOREMEMTSO:
    case OP_STOREMEMPAIR:
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_SPILLREGISTER:
    case OP_SPILLREGISTERPAIR:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_AXFLAG:
    case OP_FCMP:
    case OP_CMPPAIRZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_SWITCHJUMP:
    case OP_ATOMICFETCHADD:
    case OP_ATOMICFETCHSUB:
    case OP_ATOMICFETCHAND:
    case OP_ATOMICFETCHCLR:
    case OP_ATOMICFETCHOR:
    case OP_ATOMICFETCHXOR:
    case OP_ATOMICFETCHNEG:
    case OP_ATOMICSWAP:
    case OP_CAS:
    case OP_CASPAIR:
    case OP_FENCE:
    case OP_PREFETCH:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_YIELD: return true;
    default: return false;
    }
  }

  enum OpFlags : uint8_t {
    OF_PURE_DCE = 1U << 0,
    OF_MAY_WRITE_CTX = 1U << 1,
    OF_MAY_READ_CTX = 1U << 2,
    OF_PRESERVES_SRA_GPR = 1U << 3,
  };

  constexpr std::array<uint8_t, OP_LAST + 1> OpTable = [] {
    std::array<uint8_t, OP_LAST + 1> T {};
    for (unsigned i = 0; i < OP_LAST; ++i) {
      const auto Op = static_cast<IROps>(i);
      const bool HasSE = IR::HasSideEffects_[i];
      const bool CanFlt = IR::CanFault_[i];
      const bool CodeChg = IR::CodeMayChange_[i];
      const bool KeepUn = IR::KeepUnused_[i];
      const bool RuntimePure = IsRuntimeHelperPureOp(Op);

      uint8_t Flags = 0;

      if (!HasSE && !CanFlt && !CodeChg && !KeepUn && !RuntimePure && IR::IRDest[i] && Op != OP_INLINECONSTANT &&
          Op != OP_INLINEENTRYPOINTOFFSET && Op != OP_ALLOCATEGPR && Op != OP_ALLOCATEGPRAFTER && Op != OP_ALLOCATEFPR) {
        Flags |= OF_PURE_DCE;
      }

      // Context write check (StoreContext/StoreContextPair/ContextClear/StoreMem(ToContext) handled explicitly).
      const bool SafeNoCtxWrite = (!HasSE && !RuntimePure && Op != OP_FORMCONTEXTADDRESS) || IsNonContextWritingSideEffectOp(Op);
      if (!SafeNoCtxWrite) {
        Flags |= OF_MAY_WRITE_CTX;
      }

      // Context read check (LoadContext/LoadContextPair/GuestOpcode handled explicitly).
      // Any faulting op can transfer to a signal handler that inspects CpuState.
      const bool SafeNoCtxRead = !CanFlt && !CodeChg &&
                                 ((!HasSE && !RuntimePure && Op != OP_LOADCONTEXTINDEXED && Op != OP_FORMCONTEXTADDRESS &&
                                   Op != OP_VBROADCASTFROMMEM && Op != OP_LOADMEMX87SVEOPTPREDICATE) ||
                                  IsNonContextReadingSideEffectOp(Op));
      if (!SafeNoCtxRead) {
        Flags |= OF_MAY_READ_CTX;
      }

      const bool SafeSRAGPR = (!HasSE && !RuntimePure) || IsSRAGPRPreservingSideEffectOp(Op);
      if (SafeSRAGPR) {
        Flags |= OF_PRESERVES_SRA_GPR;
      }

      T[i] = Flags;
    }
    return T;
  }();

  bool OpMayWriteContext(const IROp_Header* IROp) {
    if (IROp->Op == OP_STOREMEM) {
      return IROp->C<IROp_StoreMem>()->ToContext;
    }
    return (OpTable[IROp->Op] & OF_MAY_WRITE_CTX) != 0;
  }

  bool OpMayReadContext(const IROp_Header* IROp) {
    if (IROp->Op == OP_GUESTOPCODE) {
      return IROp->C<IROp_GuestOpcode>()->LeaveAtOnce;
    }
    return (OpTable[IROp->Op] & OF_MAY_READ_CTX) != 0;
  }

  bool IsZeroVectorOp(const IROp_Header* IROp) {
    if (IROp->Op == OP_LOADNAMEDVECTORCONSTANT) {
      return IROp->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
    }
    if (IROp->Op == OP_VECTORIMM) {
      return IROp->C<IROp_VectorImm>()->Immediate == 0;
    }
    return false;
  }

  uint8_t FlagsForCond(CondClass Cond) {
    switch (Cond) {
    case CondClass::AL: return 0;
    case CondClass::MI:
    case CondClass::PL: return FLAG_N;
    case CondClass::EQ:
    case CondClass::NEQ: return FLAG_Z;
    case CondClass::UGE:
    case CondClass::ULT: return FLAG_C;
    case CondClass::VS:
    case CondClass::VC:
    case CondClass::FU:
    case CondClass::FNU: return FLAG_V;
    case CondClass::UGT:
    case CondClass::ULE: return FLAG_Z | FLAG_C;
    case CondClass::SGE:
    case CondClass::SLT:
    case CondClass::FLU:
    case CondClass::FGE: return FLAG_N | FLAG_V;
    case CondClass::SGT:
    case CondClass::SLE:
    case CondClass::FLEU:
    case CondClass::FGT: return FLAG_N | FLAG_Z | FLAG_V;
    default: return FLAG_NZCV;
    }
  }

  bool EvalConstCond(CondClass Cond, uint64_t LHS, uint64_t RHS, OpSize Size, bool& OutResult) {
    const unsigned Bits = OpSizeBits(Size);
    if (Bits == 0) {
      return false;
    }
    const uint64_t Mask = LowBitsMask(Bits);
    const uint64_t UL = LHS & Mask;
    const uint64_t UR = RHS & Mask;
    const int64_t SL = static_cast<int64_t>(SignExtendBits(UL, Bits));
    const int64_t SR = static_cast<int64_t>(SignExtendBits(UR, Bits));

    switch (Cond) {
    case CondClass::AL: OutResult = true; return true;
    case CondClass::EQ: OutResult = (UL == UR); return true;
    case CondClass::NEQ: OutResult = (UL != UR); return true;
    case CondClass::UGE: OutResult = (UL >= UR); return true;
    case CondClass::ULT: OutResult = (UL < UR); return true;
    case CondClass::UGT: OutResult = (UL > UR); return true;
    case CondClass::ULE: OutResult = (UL <= UR); return true;
    case CondClass::SGE: OutResult = (SL >= SR); return true;
    case CondClass::SLT: OutResult = (SL < SR); return true;
    case CondClass::SGT: OutResult = (SL > SR); return true;
    case CondClass::SLE: OutResult = (SL <= SR); return true;
    default: return false;
    }
  }

  bool IsCommutativePureOp(IROps Op) {
    switch (Op) {
    case OP_ADD:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_MUL:
    case OP_UMUL:
    case OP_UMULL:
    case OP_SMULL:
    case OP_MULH:
    case OP_UMULH:
    case OP_VADD:
    case OP_VAND:
    case OP_VOR:
    case OP_VXOR: return true;
    default: return false;
    }
  }

  bool IsVNEligibleOp(IROps Op) {
    switch (Op) {
    case OP_ADD:
    case OP_SUB:
    case OP_ADDSHIFT:
    case OP_SUBSHIFT:
    case OP_ANDSHIFT:
    case OP_XORSHIFT:
    case OP_XORNSHIFT:
    case OP_ORLSHL:
    case OP_ORLSHR:
    case OP_ORNROR:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_ANDN:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ASHR:
    case OP_ROR:
    case OP_BFE:
    case OP_SBFE:
    case OP_BFI:
    case OP_BFXIL:
    case OP_EXTR:
    case OP_MUL:
    case OP_UMUL:
    case OP_UMULL:
    case OP_SMULL:
    case OP_MULH:
    case OP_UMULH:
    case OP_NOT:
    case OP_REV:
    case OP_RBIT:
    case OP_COUNTLEADINGZEROES:
    case OP_FINDTRAILINGZEROES:
    case OP_POPCOUNT:
    case OP_FINDLSB:
    case OP_FINDMSB:
    case OP_VAND:
    case OP_VOR:
    case OP_VXOR:
    case OP_VANDN:
    case OP_VADD:
    case OP_VSUB: return true;
    default: return false;
    }
  }

  struct ConstFlagRW {
    uint8_t Read {};
    uint8_t Write {};
    IROps DowngradeOp {OP_DUMMY};
    bool CanEliminate {};
  };

  ConstFlagRW ClassifyFlagOp(const IROp_Header* IROp, bool APFLG) {
    const IROps Op = IROp->Op;
    // Any faulting op or unknown side-effect op may exit into a signal handler or runtime helper that reads all flags.
    if (IR::CanFault_[Op] || IR::CodeMayChange_[Op] || IR::ImplicitFlagClobber(Op)) {
      return {.Read = FLAG_ALL, .Write = 0};
    }

    switch (Op) {
    case OP_ADDWITHFLAGS:
      return {.Read = 0, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .DowngradeOp = OP_ADD};
    case OP_SUBWITHFLAGS:
      return {.Read = 0, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .DowngradeOp = OP_SUB};
    case OP_ANDWITHFLAGS:
      return {.Read = 0, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .DowngradeOp = OP_AND};
    case OP_ANDNWITHFLAGS:
      return {.Read = 0, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .DowngradeOp = OP_ANDN};
    case OP_ADCWITHFLAGS:
      return {.Read = FLAG_C, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .DowngradeOp = OP_ADC};
    case OP_ADCZEROWITHFLAGS:
      return {.Read = FLAG_C, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .DowngradeOp = OP_ADCZERO};
    case OP_SBBWITHFLAGS:
      return {.Read = FLAG_C, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .DowngradeOp = OP_SBB};

    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_FCMP:
    case OP_STORENZCV: return {.Read = 0, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .CanEliminate = true};

    case OP_ADCNZCV:
    case OP_SBBNZCV:
      return {.Read = FLAG_C, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .CanEliminate = true};

    case OP_AXFLAG:
      return {.Read = FLAG_Z | FLAG_C | FLAG_V, .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .CanEliminate = true};

    case OP_CARRYINVERT: return {.Read = FLAG_C, .Write = FLAG_C, .CanEliminate = true};

    case OP_SETSMALLNZV:
      return {.Read = 0, .Write = static_cast<uint8_t>(FLAG_N | FLAG_Z | FLAG_V | (APFLG ? (FLAG_P | FLAG_A) : 0)), .CanEliminate = true};

    case OP_STOREPF: return {.Read = 0, .Write = FLAG_P, .CanEliminate = true};
    case OP_STOREAF: return {.Read = 0, .Write = FLAG_A, .CanEliminate = true};
    case OP_LOADPF: return {.Read = FLAG_P, .Write = 0};
    case OP_LOADAF: return {.Read = FLAG_A, .Write = 0};
    case OP_LOADNZCV: return {.Read = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)), .Write = 0};
    case OP_LOADNZCVONLY: return {.Read = FLAG_NZCV, .Write = 0};
    case OP_ADC:
    case OP_ADCZERO:
    case OP_SBB: return {.Read = FLAG_C, .Write = 0};

    case OP_APFLGFROMCOMPARE: return {.Read = 0, .Write = FLAG_P | FLAG_A, .CanEliminate = true};
    case OP_STOREAPFLG: {
      const uint8_t Mask = IROp->C<IROp_StoreAPFLG>()->Mask;
      uint8_t W = 0;
      if (Mask & 1U) {
        W |= FLAG_P;
      }
      if (Mask & 2U) {
        W |= FLAG_A;
      }
      return {.Read = 0, .Write = W, .CanEliminate = (W != 0)};
    }
    case OP_RMIFNZCV: {
      const uint8_t Mask = IROp->C<IROp_RmifNZCV>()->Mask;
      uint8_t W = 0;
      if (Mask & 8U) {
        W |= FLAG_N;
      }
      if (Mask & 4U) {
        W |= FLAG_Z;
      }
      if (Mask & 2U) {
        W |= FLAG_C;
      }
      if (Mask & 1U) {
        W |= FLAG_V;
      }
      return {.Read = 0, .Write = W, .CanEliminate = (W != 0)};
    }
    case OP_CONDJUMP: {
      const auto* CJ = IROp->C<IROp_CondJump>();
      if (CJ->FromNZCV) {
        return {.Read = FlagsForCond(CJ->Cond), .Write = 0};
      }
      return {};
    }
    case OP_NZCVSELECT: return {.Read = FlagsForCond(IROp->C<IROp_NZCVSelect>()->Cond), .Write = 0};
    case OP_NZCVSELECTV: return {.Read = FlagsForCond(IROp->C<IROp_NZCVSelectV>()->Cond), .Write = 0};
    case OP_NZCVSELECTINCREMENT: return {.Read = FlagsForCond(IROp->C<IROp_NZCVSelectIncrement>()->Cond), .Write = 0};
    case OP_NEG: {
      const auto Cond = IROp->C<IROp_Neg>()->Cond;
      return {.Read = Cond == CondClass::AL ? uint8_t {0} : FlagsForCond(Cond), .Write = 0};
    }
    case OP_CONDSUBNZCV: {
      const auto Cond = IROp->C<IROp_CondSubNZCV>()->Cond;
      return {.Read = static_cast<uint8_t>(FlagsForCond(Cond) | (APFLG ? (FLAG_P | FLAG_A) : 0)),
              .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)),
              .CanEliminate = true};
    }
    case OP_CONDADDNZCV: {
      const auto Cond = IROp->C<IROp_CondAddNZCV>()->Cond;
      return {.Read = static_cast<uint8_t>(FlagsForCond(Cond) | (APFLG ? (FLAG_P | FLAG_A) : 0)),
              .Write = static_cast<uint8_t>(FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0)),
              .CanEliminate = true};
    }
    case OP_CMPPAIRZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS: return {.Read = FLAG_ALL, .Write = 0};
    case OP_INVALIDATEFLAGS: {
      const uint64_t Inv = IROp->C<IROp_InvalidateFlags>()->Flags;
      uint8_t W = 0;
      if (Inv & (1ULL << 7)) {
        W |= FLAG_N;
      }
      if (Inv & (1ULL << 6)) {
        W |= FLAG_Z;
      }
      if (Inv & (1ULL << 0)) {
        W |= FLAG_C;
      }
      if (Inv & (1ULL << 11)) {
        W |= FLAG_V;
      }
      if (Inv & (1ULL << 2)) {
        W |= FLAG_P;
      }
      if (Inv & (1ULL << 4)) {
        W |= FLAG_A;
      }
      return {.Read = 0, .Write = W};
    }
    case OP_RDRAND: return {.Read = 0, .Write = FLAG_NZCV};
    case OP_WFET: return {.Read = 0, .Write = FLAG_ALL};
    case OP_GUESTOPCODE: return {.Read = IROp->C<IROp_GuestOpcode>()->LeaveAtOnce ? FLAG_ALL : uint8_t {0}, .Write = 0};
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_DUMMY:
    case OP_JUMP:
    case OP_SWITCHJUMP:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREREGISTER:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_CONTEXTCLEAR:
    case OP_SPILLREGISTER:
    case OP_SPILLREGISTERPAIR:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_PREFETCH:
    case OP_YIELD: return {};
    default:
      if (IR::HasSideEffects_[Op] || IsRuntimeHelperPureOp(Op)) {
        return {.Read = FLAG_ALL, .Write = 0};
      }
      return {};
    }
  }

  // Returns true if Val can be materialized on ARM64 in a single instruction (MOVZ/MOVN/ORR-imm).
  bool IsSingleInsnARM64Const(uint64_t Val, unsigned Bits) {
    if (Bits == 32) {
      Val &= 0xFFFF'FFFFULL;
      if (Val == 0 || (Val & ~0xFFFFULL) == 0 || (Val & ~0xFFFF'0000ULL) == 0) {
        return true;
      }
      const uint32_t Inv = ~static_cast<uint32_t>(Val);
      if ((Inv & ~0xFFFFU) == 0 || (Inv & ~0xFFFF'0000U) == 0) {
        return true;
      }
      return ARMEmitter::Emitter::IsImmLogical(Val, 32);
    }

    if (Val == 0) {
      return true;
    }
    unsigned NonZeroChunks = 0;
    unsigned NonOnesChunks = 0;
    for (unsigned s = 0; s < 64; s += 16) {
      const uint16_t Chunk = static_cast<uint16_t>((Val >> s) & 0xFFFFULL);
      if (Chunk != 0) {
        ++NonZeroChunks;
      }
      if (Chunk != 0xFFFFU) {
        ++NonOnesChunks;
      }
    }
    if (NonZeroChunks <= 1 || NonOnesChunks <= 1) {
      return true;
    }
    return ARMEmitter::Emitter::IsImmLogical(Val, 64);
  }

  struct KnownNZCVState {
    bool Valid {};
    bool N {};
    bool Z {};
    bool C {};
    bool V {};
  };

  bool EvalKnownNZCVCond(CondClass Cond, const KnownNZCVState& S, bool& OutTaken) {
    if (!S.Valid) {
      return false;
    }
    switch (Cond) {
    case CondClass::AL: OutTaken = true; return true;
    case CondClass::EQ: OutTaken = S.Z; return true;
    case CondClass::NEQ: OutTaken = !S.Z; return true;
    case CondClass::UGE: OutTaken = S.C; return true;
    case CondClass::ULT: OutTaken = !S.C; return true;
    case CondClass::MI: OutTaken = S.N; return true;
    case CondClass::PL: OutTaken = !S.N; return true;
    case CondClass::VS: OutTaken = S.V; return true;
    case CondClass::VC: OutTaken = !S.V; return true;
    case CondClass::UGT: OutTaken = S.C && !S.Z; return true;
    case CondClass::ULE: OutTaken = !S.C || S.Z; return true;
    case CondClass::SGE: OutTaken = (S.N == S.V); return true;
    case CondClass::SLT: OutTaken = (S.N != S.V); return true;
    case CondClass::SGT: OutTaken = !S.Z && (S.N == S.V); return true;
    case CondClass::SLE: OutTaken = S.Z || (S.N != S.V); return true;
    default: return false;
    }
  }

  bool OpPreservesKnownNZCV(const IROp_Header* IROp, bool APFLG) {
    const IROps Op = IROp->Op;
    if (IR::CanFault_[Op] || IR::CodeMayChange_[Op] || IR::ImplicitFlagClobber(Op)) {
      return false;
    }
    if ((ClassifyFlagOp(IROp, APFLG).Write & FLAG_NZCV) != 0) {
      return false;
    }
    if (!IR::HasSideEffects_[Op] && !IsRuntimeHelperPureOp(Op)) {
      return true;
    }
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREREGISTER:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_CONTEXTCLEAR:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_INVALIDATEFLAGS:
    case OP_SPILLREGISTER:
    case OP_SPILLREGISTERPAIR:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_PREFETCH:
    case OP_YIELD:
    case OP_CONDJUMP:
    case OP_JUMP:
    case OP_SWITCHJUMP: return true;
    case OP_GUESTOPCODE: return !IROp->C<IROp_GuestOpcode>()->LeaveAtOnce;
    default: return false;
    }
  }

  struct SRAConstEntry {
    bool Valid {};
    uint64_t Val {};
  };

  struct CtxConstEntry {
    uint32_t Offset {};
    uint32_t Size {};
    uint64_t Val {};
    bool IsZero {};
    bool HasConst {};
  };

  struct CtxTrackEntry {
    uint32_t Offset {};
    uint32_t Size {};
    RegClass Class {RegClass::Invalid};
    Ref ValRef {};
    uint64_t ConstVal {};
    uint32_t OpIdx {};
    bool IsZero {};
    bool HasConst {};
    bool IsFromStore {};
  };

  struct BlockCFG {
    Ref Node {};
    const IROp_CodeBlock* Header {};
    uint32_t SuccBegin {};
    uint32_t SuccCount {};
    uint32_t PredBegin {};
    uint32_t PredCount {};
    bool HasUnknownPred {};
    bool Reachable {};
    bool Processed {};
    bool EndsWithIntraJump {};
    bool EndsWithCondJump {};
    bool IsTinyDiamondArm {};
    bool PreserveBranchSpacing {};

    std::array<SRAConstEntry, MaxSRAGPRs> ExitSRAGPR {};
    std::array<CtxConstEntry, 8> ExitCtxConsts {};
    uint32_t ExitCtxConstCount {};

    // Phase 3 DCSE liveness
    uint64_t CtxGen {};
    uint64_t CtxKill {};
    uint64_t CtxLiveIn {};
    uint64_t CtxLiveOut {};

    // Phase 4 Flag liveness
    uint8_t FlagGen {};
    uint8_t FlagKill {};
    uint8_t FlagLiveIn {};
    uint8_t FlagLiveOut {};
  };

  struct VNArg {
    uint64_t Val {};
    uint8_t Kind {};  // 0 = SSA CanonID, 1 = ScalarConst, 2 = VectorImm, 3 = NamedVectorConst
    uint8_t Extra {}; // Subtype metadata for vector constants

    bool operator==(const VNArg&) const = default;
    bool operator<(const VNArg& O) const {
      if (Kind != O.Kind) {
        return Kind < O.Kind;
      }
      if (Extra != O.Extra) {
        return Extra < O.Extra;
      }
      return Val < O.Val;
    }
  };

  struct VNKey {
    IROps Op {OP_DUMMY};
    OpSize Size {OpSize::iInvalid};
    uint32_t Extra {};
    VNArg Arg0 {};
    VNArg Arg1 {};

    bool operator==(const VNKey& O) const = default;
  };

  struct VNEntry {
    VNKey Key {};
    Ref Node {};
    uint32_t OpIdx {};
    bool Occupied {};
  };

  uint32_t HashVNKey(const VNKey& K) {
    uint64_t H = static_cast<uint64_t>(K.Op) * 0x9E3779B97F4A7C15ULL;
    H ^= static_cast<uint64_t>(K.Size) * 0xBF58476D1CE4E5B9ULL;
    H ^= static_cast<uint64_t>(K.Extra) * 0x94D049BB133111EBULL;
    H ^= (K.Arg0.Val ^ (static_cast<uint64_t>(K.Arg0.Kind) << 56) ^ (static_cast<uint64_t>(K.Arg0.Extra) << 48)) * 0xD6E8FEB86659FD93ULL;
    H ^= (K.Arg1.Val ^ (static_cast<uint64_t>(K.Arg1.Kind) << 56) ^ (static_cast<uint64_t>(K.Arg1.Extra) << 48)) * 0xA0761D6478BD642FULL;
    H ^= H >> 33;
    H *= 0xFF51AFD7ED558CCDULL;
    H ^= H >> 33;
    return static_cast<uint32_t>(H);
  }

  class ConstPropAndDeadStorePass final : public Pass {
  public:
    explicit ConstPropAndDeadStorePass(bool APFLG_)
      : APFLG(APFLG_) { }

    void Run(IREmitter* IREmit) override;

  private:
    bool APFLG {};
    bool CFGValid {};

    // Reusable per-run scratch storage (avoiding repeated heap allocations).
    fextl::vector<BlockCFG> Blocks;
    fextl::vector<uint32_t> SuccEdges;
    fextl::vector<uint32_t> PredEdges;
    fextl::vector<uint32_t> PredWriteCursor;
    fextl::vector<uint32_t> RPOOrder;
    fextl::vector<uint8_t> Visited;
    fextl::vector<uint32_t> Worklist;
    fextl::vector<uint8_t> InWorklist;

    // Per-SSA-node forward facts (sized to SSACount, grown as needed).
    fextl::vector<uint8_t> NodeHasConst;
    fextl::vector<uint64_t> NodeConstVal;
    fextl::vector<uint8_t> NodeIsZeroVec;
    fextl::vector<uint64_t> NodeKnownZero;
    fextl::vector<uint64_t> NodeKnownOne;
    fextl::vector<uint32_t> NodeCanonID; // Canonical SSA ID in current block for CSE
    fextl::vector<uint32_t> NodeBlockOpIdx;
    uint32_t CurBlockOpIdxBase {};

    // Per-block active state.
    std::array<SRAConstEntry, MaxSRAGPRs> CurSRAGPR {};
    std::array<Ref, MaxSRAGPRs> SameBlockGPRVal {};
    std::array<Ref, 32> SameBlockFPRVal {};
    KnownNZCVState CurNZCV {};
    std::array<CtxTrackEntry, MaxCtxTrackEntries> CtxEntries {};
    uint32_t NumCtxEntries {};
    std::array<VNEntry, VNTableSize> VNTable {};

    // Phase 3 DCSE tracked fixed-offset CpuState intervals.
    struct CtxSlot {
      uint32_t Offset {};
      uint32_t Size {};
    };
    std::array<CtxSlot, MaxDCSETrackedSlots> DCSETracked {};
    uint32_t NumDCSETracked {};

    void EnsureNodeCapacity(uint32_t Count) {
      if (NodeHasConst.size() < Count) {
        const uint32_t NewSize = std::max<uint32_t>(Count + 64, static_cast<uint32_t>(NodeHasConst.size() * 2));
        NodeHasConst.resize(NewSize, 0);
        NodeConstVal.resize(NewSize, 0);
        NodeIsZeroVec.resize(NewSize, 0);
        NodeKnownZero.resize(NewSize, 0);
        NodeKnownOne.resize(NewSize, 0);
        NodeCanonID.resize(NewSize, 0);
        NodeBlockOpIdx.resize(NewSize, 0);
      }
    }

    void RefreshBlockHeaders(IRListView& CurrentIR) {
      for (auto& B : Blocks) {
        if (B.Node) {
          B.Header = CurrentIR.GetOp<IROp_CodeBlock>(B.Node);
        }
      }
    }

    bool BuildCFG(IRListView& CurrentIR);
    void InitEntryState(uint32_t BlockID);
    void SaveExitState(uint32_t BlockID);
    bool ProcessBlockForward(IREmitter* IREmit, uint32_t BlockID, bool& OutFoldedBranch);
    void PruneUnreachableBlocks(IREmitter* IREmit);
    void RunDeadContextStoreElimination(IREmitter* IREmit);
    bool RunPostOptDeadFlagsAndDCE(IREmitter* IREmit, bool& OutRemovedLoadCtx, bool& OutDowngradedFlagOp);

    void InvalidateCtxOverlaps(uint32_t Off, uint32_t Size) {
      uint32_t Out = 0;
      for (uint32_t i = 0; i < NumCtxEntries; ++i) {
        const auto& E = CtxEntries[i];
        const bool Overlaps = (E.Offset < Off + Size) && (Off < E.Offset + E.Size);
        if (!Overlaps) {
          CtxEntries[Out++] = E;
        }
      }
      NumCtxEntries = Out;
    }

    void PushCtxEntry(const CtxTrackEntry& Entry) {
      if (NumCtxEntries == MaxCtxTrackEntries) {
        // Evict oldest entry (FIFO).
        for (uint32_t i = 1; i < MaxCtxTrackEntries; ++i) {
          CtxEntries[i - 1] = CtxEntries[i];
        }
        --NumCtxEntries;
      }
      CtxEntries[NumCtxEntries++] = Entry;
    }

    uint64_t ComputeOverlapMask(uint32_t Off, uint32_t Size) const {
      uint64_t Mask = 0;
      for (uint32_t i = 0; i < NumDCSETracked; ++i) {
        const auto& S = DCSETracked[i];
        if (S.Offset < Off + Size && Off < S.Offset + S.Size) {
          Mask |= (1ULL << i);
        }
      }
      return Mask;
    }

    uint64_t ComputeCoverMask(uint32_t Off, uint32_t Size) const {
      uint64_t Mask = 0;
      for (uint32_t i = 0; i < NumDCSETracked; ++i) {
        const auto& S = DCSETracked[i];
        if (Off <= S.Offset && (S.Offset + S.Size) <= (Off + Size)) {
          Mask |= (1ULL << i);
        }
      }
      return Mask;
    }

    bool HasExactTrackedSlot(uint32_t Off, uint32_t Size) const {
      for (uint32_t i = 0; i < NumDCSETracked; ++i) {
        if (DCSETracked[i].Offset == Off && DCSETracked[i].Size == Size) {
          return true;
        }
      }
      return false;
    }

    bool TryGetConst(const IRListView& CurrentIR, OrderedNodeWrapper Arg, uint64_t& OutVal, bool* OutIsInline = nullptr) const {
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return false;
      }
      const uint32_t ID = Arg.ID().Value;
      const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
      if (H->Op == OP_INLINECONSTANT) {
        OutVal = H->C<IROp_InlineConstant>()->Constant;
        if (OutIsInline) {
          *OutIsInline = true;
        }
        return true;
      }
      if (H->Op == OP_CONSTANT) {
        const auto* C = H->C<IROp_Constant>();
        if (C->Pad != ConstPad::NoPad) {
          return false;
        }
        OutVal = C->Constant;
        if (OutIsInline) {
          *OutIsInline = false;
        }
        return true;
      }
      if (ID < NodeHasConst.size() && NodeHasConst[ID]) {
        OutVal = NodeConstVal[ID];
        if (OutIsInline) {
          *OutIsInline = false;
        }
        return true;
      }
      return false;
    }

    uint64_t GetKnownZero(const IRListView& CurrentIR, OrderedNodeWrapper Arg) const {
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return 0ULL;
      }
      const uint32_t ID = Arg.ID().Value;
      const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
      if (H->Op == OP_INLINECONSTANT) {
        return ~static_cast<uint64_t>(H->C<IROp_InlineConstant>()->Constant);
      }
      if (H->Op == OP_CONSTANT) {
        const auto* C = H->C<IROp_Constant>();
        if (C->Pad == ConstPad::NoPad) {
          return ~static_cast<uint64_t>(C->Constant);
        }
        return 0ULL;
      }
      if (ID < NodeKnownZero.size()) {
        return NodeKnownZero[ID];
      }
      return 0ULL;
    }

    uint64_t GetKnownOne(const IRListView& CurrentIR, OrderedNodeWrapper Arg) const {
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return 0ULL;
      }
      const uint32_t ID = Arg.ID().Value;
      const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
      if (H->Op == OP_INLINECONSTANT) {
        return static_cast<uint64_t>(H->C<IROp_InlineConstant>()->Constant);
      }
      if (H->Op == OP_CONSTANT) {
        const auto* C = H->C<IROp_Constant>();
        if (C->Pad == ConstPad::NoPad) {
          return static_cast<uint64_t>(C->Constant);
        }
        return 0ULL;
      }
      if (ID < NodeKnownOne.size()) {
        return NodeKnownOne[ID];
      }
      return 0ULL;
    }

    bool IsKnownZeroExtended32(const IRListView& CurrentIR, OrderedNodeWrapper Arg) const {
      return (GetKnownZero(CurrentIR, Arg) & 0xFFFF'FFFF'0000'0000ULL) == 0xFFFF'FFFF'0000'0000ULL;
    }

    bool IsZeroVec(const IRListView& CurrentIR, OrderedNodeWrapper Arg) const {
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return false;
      }
      const uint32_t ID = Arg.ID().Value;
      if (ID < NodeIsZeroVec.size() && NodeIsZeroVec[ID]) {
        return true;
      }
      return IsZeroVectorOp(CurrentIR.GetOp<IROp_Header>(Arg));
    }

    bool IsExactZeroConst(const IRListView& CurrentIR, OrderedNodeWrapper Arg) const {
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return false;
      }
      const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
      if (H->Op == OP_INLINECONSTANT) {
        return H->C<IROp_InlineConstant>()->Constant == 0;
      }
      if (H->Op == OP_CONSTANT) {
        const auto* C = H->C<IROp_Constant>();
        return C->Pad == ConstPad::NoPad && C->Constant == 0;
      }
      const uint32_t ID = Arg.ID().Value;
      return ID < NodeHasConst.size() && NodeHasConst[ID] && NodeConstVal[ID] == 0;
    }

    bool IsLiteralConstOp(const IRListView& CurrentIR, OrderedNodeWrapper Arg) const {
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return false;
      }
      const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
      return H->Op == OP_INLINECONSTANT || (H->Op == OP_CONSTANT && H->C<IROp_Constant>()->Pad == ConstPad::NoPad);
    }

    VNArg CanonicalVNArg(const IRListView& CurrentIR, OrderedNodeWrapper Arg) const {
      if (Arg.IsInvalid()) {
        return {};
      }
      uint64_t CVal = 0;
      if (TryGetConst(CurrentIR, Arg, CVal)) {
        return VNArg {.Val = CVal, .Kind = 1, .Extra = 0};
      }
      const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
      if (H->Op == OP_VECTORIMM) {
        const auto* VI = H->C<IROp_VectorImm>();
        return VNArg {
          .Val = VI->Immediate,
          .Kind = 2,
          .Extra = static_cast<uint8_t>((static_cast<uint8_t>(H->Size) << 4) | static_cast<uint8_t>(H->ElementSize)),
        };
      }
      if (H->Op == OP_LOADNAMEDVECTORCONSTANT) {
        const auto* NVC = H->C<IROp_LoadNamedVectorConstant>();
        return VNArg {
          .Val = static_cast<uint64_t>(NVC->Constant),
          .Kind = 3,
          .Extra = static_cast<uint8_t>(H->Size),
        };
      }
      const uint32_t ID = Arg.ID().Value;
      if (ID < NodeCanonID.size() && NodeCanonID[ID] != 0) {
        return VNArg {.Val = NodeCanonID[ID], .Kind = 0, .Extra = 0};
      }
      return VNArg {.Val = ID, .Kind = 0, .Extra = 0};
    }

    void ReplaceInBlock(IREmitter* IREmit, IRListView& CurrentIR, Ref OldNode, Ref NewNode, AllNodesIterator BlockEnd) {
      if (OldNode == NewNode || OldNode->GetUses() == 0) {
        return;
      }
      auto NextIt = CurrentIR.at(OldNode);
      ++NextIt;
      IREmit->ReplaceAllUsesWithRange(OldNode, NewNode, NextIt, BlockEnd);
    }

    void ReplaceNodeArg(IREmitter* IREmit, Ref Node, uint8_t ArgIdx, Ref NewArg) {
      IREmit->ReplaceNodeArgument(Node, ArgIdx, NewArg);
    }
  };

  bool ConstPropAndDeadStorePass::BuildCFG(IRListView& CurrentIR) {
    CFGValid = false;
    const uint32_t BlockCount = CurrentIR.GetHeader()->BlockCount;
    if (BlockCount == 0) {
      return false;
    }

    uint32_t MaxID = BlockCount;
    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      const uint32_t ID = BlockHeader->C<IROp_CodeBlock>()->ID;
      if (ID >= MaxID) {
        MaxID = ID + 1;
      }
    }

    Blocks.assign(MaxID, BlockCFG {});
    SuccEdges.clear();
    SuccEdges.reserve(MaxID * 2);

    uint32_t EntryID = std::numeric_limits<uint32_t>::max();
    bool First = true;

    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      auto* BHeader = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BHeader->ID;
      auto& B = Blocks[ID];
      B.Node = BlockNode;
      B.Header = BHeader;
      if (First) {
        EntryID = ID;
        B.HasUnknownPred = true;
        First = false;
      }
      if (BHeader->EntryPoint) {
        B.HasUnknownPred = true;
      }
    }

    if (EntryID == std::numeric_limits<uint32_t>::max()) {
      return false;
    }

    auto AddSucc = [&](uint32_t FromID, OrderedNodeWrapper TargetWrap) {
      if (TargetWrap.IsInvalid()) {
        return;
      }
      const auto* TargetOp = CurrentIR.GetOp<IROp_Header>(TargetWrap);
      if (TargetOp->Op != OP_CODEBLOCK) {
        return;
      }
      const uint32_t DstID = TargetOp->C<IROp_CodeBlock>()->ID;
      if (DstID >= MaxID || Blocks[DstID].Node == nullptr) {
        return;
      }
      // Deduplicate successors for this block.
      const uint32_t Begin = Blocks[FromID].SuccBegin;
      const uint32_t End = Begin + Blocks[FromID].SuccCount;
      for (uint32_t k = Begin; k < End; ++k) {
        if (SuccEdges[k] == DstID) {
          return;
        }
      }
      SuccEdges.push_back(DstID);
      ++Blocks[FromID].SuccCount;
      ++Blocks[DstID].PredCount;
    };

    for (uint32_t ID = 0; ID < MaxID; ++ID) {
      auto& B = Blocks[ID];
      if (!B.Node) {
        continue;
      }
      B.SuccBegin = static_cast<uint32_t>(SuccEdges.size());
      auto LastIt = CurrentIR.at(B.Header->Last);
      --LastIt;
      auto [TermNode, TermOp] = LastIt();
      if (TermOp->Op == OP_JUMP) {
        AddSucc(ID, TermOp->Args[0]);
        B.EndsWithIntraJump = (B.SuccCount == 1);
      } else if (TermOp->Op == OP_CONDJUMP) {
        const auto* CJ = TermOp->C<IROp_CondJump>();
        AddSucc(ID, CJ->TrueBlock);
        AddSucc(ID, CJ->FalseBlock);
        B.EndsWithCondJump = true;
      } else if (TermOp->Op == OP_SWITCHJUMP) {
        const auto* SJ = TermOp->C<IROp_SwitchJump>();
        AddSucc(ID, SJ->FallbackBlock);
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(SJ)) {
          AddSucc(ID, Target);
        }
      } else if (TermOp->Op == OP_EXITFUNCTION) {
        const auto* EF = TermOp->C<IROp_ExitFunction>();
        if (!EF->CallReturnBlock.IsInvalid()) {
          const auto* RetOp = CurrentIR.GetOp<IROp_Header>(EF->CallReturnBlock);
          if (RetOp->Op == OP_CODEBLOCK) {
            const uint32_t RetID = RetOp->C<IROp_CodeBlock>()->ID;
            if (RetID < MaxID && Blocks[RetID].Node) {
              Blocks[RetID].HasUnknownPred = true;
            }
          }
        }
      }
    }

    uint32_t TotalPreds = 0;
    PredWriteCursor.resize(MaxID);
    for (uint32_t ID = 0; ID < MaxID; ++ID) {
      Blocks[ID].PredBegin = TotalPreds;
      PredWriteCursor[ID] = TotalPreds;
      TotalPreds += Blocks[ID].PredCount;
    }
    PredEdges.resize(TotalPreds);
    for (uint32_t SrcID = 0; SrcID < MaxID; ++SrcID) {
      const auto& B = Blocks[SrcID];
      for (uint32_t k = 0; k < B.SuccCount; ++k) {
        const uint32_t DstID = SuccEdges[B.SuccBegin + k];
        PredEdges[PredWriteCursor[DstID]++] = SrcID;
      }
    }

    // Match PartialRegisterBfiElimination's compact-diamond branch-spacing guard so local
    // KnownZero / dead-StoreRegister elision never collapses short-branch diamond spacing below
    // ~16-20B and packs conditional, merge, and loop-latch branches into one 64B fetch group.
    constexpr uint32_t MaxTinyDiamondArmEmitOps = 5;
    auto CountDiamondArmEmitOps = [&](const BlockCFG& Info) -> uint32_t {
      if (Info.Header->Begin.IsInvalid() || Info.Header->Last.IsInvalid()) {
        return MaxTinyDiamondArmEmitOps + 1;
      }
      auto LastIt = CurrentIR.at(Info.Header->Last);
      --LastIt;
      Ref TermNode = (*LastIt).Node;
      uint32_t Count = 0;
      for (auto [CodeNode, IROp] : CurrentIR.GetCode(Info.Node)) {
        if (CodeNode == TermNode) {
          continue;
        }
        const IROps Op = IROp->Op;
        if (Op == OP_BEGINBLOCK || Op == OP_ENDBLOCK || Op == OP_GUESTOPCODE || Op == OP_INLINECONSTANT || Op == OP_LOADREGISTER ||
            Op == OP_STOREREGISTER || Op == OP_BFI || Op == OP_BFXIL) {
          continue;
        }
        if (++Count > MaxTinyDiamondArmEmitOps) {
          return Count;
        }
      }
      return Count;
    };

    for (uint32_t ID = 0; ID < MaxID; ++ID) {
      auto& Info = Blocks[ID];
      if (!Info.Node || Info.HasUnknownPred || !Info.EndsWithIntraJump || Info.PredCount != 1 || Info.SuccCount != 1) {
        continue;
      }
      const uint32_t PredID = PredEdges[Info.PredBegin];
      const uint32_t TargetID = SuccEdges[Info.SuccBegin];
      if (Blocks[PredID].EndsWithCondJump && Blocks[TargetID].PredCount >= 2 && CountDiamondArmEmitOps(Info) <= MaxTinyDiamondArmEmitOps) {
        Info.IsTinyDiamondArm = true;
        Info.PreserveBranchSpacing = true;
      }
    }

    for (uint32_t ID = 0; ID < MaxID; ++ID) {
      auto& Info = Blocks[ID];
      if (!Info.Node || !Info.EndsWithCondJump || Info.SuccCount != 2) {
        continue;
      }
      const uint32_t Succ0 = SuccEdges[Info.SuccBegin];
      const uint32_t Succ1 = SuccEdges[Info.SuccBegin + 1];
      const bool Arm0 = Blocks[Succ0].IsTinyDiamondArm;
      const bool Arm1 = Blocks[Succ1].IsTinyDiamondArm;
      const bool CompactDiamond = Arm0 && Arm1 && SuccEdges[Blocks[Succ0].SuccBegin] == SuccEdges[Blocks[Succ1].SuccBegin];
      const bool CompactTriangle = (Arm0 && SuccEdges[Blocks[Succ0].SuccBegin] == Succ1) || (Arm1 && SuccEdges[Blocks[Succ1].SuccBegin] == Succ0);
      if (CompactDiamond || CompactTriangle) {
        Info.PreserveBranchSpacing = true;
      }
    }

    // Iterative DFS for RPO.
    Visited.assign(MaxID, 0);
    RPOOrder.clear();
    RPOOrder.reserve(MaxID);

    struct Frame {
      uint32_t ID;
      uint32_t NextSucc;
    };
    fextl::vector<Frame> Stack;
    Stack.reserve(MaxID);

    auto RunDFS = [&](uint32_t Root, bool MarkReachable) {
      if (Root >= MaxID || !Blocks[Root].Node || Visited[Root]) {
        return;
      }
      Visited[Root] = 1;
      if (MarkReachable) {
        Blocks[Root].Reachable = true;
      }
      Stack.push_back({Root, 0});
      while (!Stack.empty()) {
        auto& F = Stack.back();
        const auto& B = Blocks[F.ID];
        if (F.NextSucc < B.SuccCount) {
          const uint32_t Succ = SuccEdges[B.SuccBegin + F.NextSucc++];
          if (!Visited[Succ]) {
            Visited[Succ] = 1;
            if (MarkReachable) {
              Blocks[Succ].Reachable = true;
            }
            Stack.push_back({Succ, 0});
          }
        } else {
          RPOOrder.push_back(F.ID);
          Stack.pop_back();
        }
      }
    };

    RunDFS(EntryID, true);
    for (uint32_t ID = 0; ID < MaxID; ++ID) {
      if (Blocks[ID].Node && Blocks[ID].HasUnknownPred) {
        RunDFS(ID, true);
      }
    }
    std::reverse(RPOOrder.begin(), RPOOrder.end());
    CFGValid = true;
    return true;
  }

  void ConstPropAndDeadStorePass::InitEntryState(uint32_t BlockID) {
    CurSRAGPR.fill({});
    SameBlockGPRVal.fill(nullptr);
    SameBlockFPRVal.fill(nullptr);
    CurNZCV = {};
    NumCtxEntries = 0;

    const auto& B = Blocks[BlockID];
    if (B.HasUnknownPred || B.PredCount == 0) {
      return;
    }

    // Require all predecessors to have been processed (acyclic join / single pred) before inheriting constants.
    for (uint32_t i = 0; i < B.PredCount; ++i) {
      const uint32_t PredID = PredEdges[B.PredBegin + i];
      if (!Blocks[PredID].Processed) {
        return;
      }
    }

    const uint32_t FirstPred = PredEdges[B.PredBegin];
    CurSRAGPR = Blocks[FirstPred].ExitSRAGPR;

    // Intersect SRA GPR constants across all predecessors.
    for (uint32_t i = 1; i < B.PredCount; ++i) {
      const auto& PredExit = Blocks[PredEdges[B.PredBegin + i]].ExitSRAGPR;
      for (size_t r = 0; r < MaxSRAGPRs; ++r) {
        if (!CurSRAGPR[r].Valid || !PredExit[r].Valid || CurSRAGPR[r].Val != PredExit[r].Val) {
          CurSRAGPR[r].Valid = false;
        }
      }
    }

    // Intersect CpuState constant/zero entries across all predecessors.
    const auto& FirstP = Blocks[FirstPred];
    for (uint32_t e = 0; e < FirstP.ExitCtxConstCount; ++e) {
      const auto& Cand = FirstP.ExitCtxConsts[e];
      bool AllMatch = true;
      for (uint32_t i = 1; i < B.PredCount; ++i) {
        const auto& OtherP = Blocks[PredEdges[B.PredBegin + i]];
        bool Found = false;
        for (uint32_t j = 0; j < OtherP.ExitCtxConstCount; ++j) {
          const auto& O = OtherP.ExitCtxConsts[j];
          if (O.Offset == Cand.Offset && O.Size == Cand.Size && O.IsZero == Cand.IsZero && O.HasConst == Cand.HasConst &&
              (!Cand.HasConst || O.Val == Cand.Val)) {
            Found = true;
            break;
          }
        }
        if (!Found) {
          AllMatch = false;
          break;
        }
      }
      if (AllMatch) {
        PushCtxEntry(CtxTrackEntry {
          .Offset = Cand.Offset,
          .Size = Cand.Size,
          .Class = RegClass::Invalid,
          .ValRef = nullptr,
          .ConstVal = Cand.Val,
          .OpIdx = 0,
          .IsZero = Cand.IsZero,
          .HasConst = Cand.HasConst,
          .IsFromStore = true,
        });
      }
    }
  }

  void ConstPropAndDeadStorePass::SaveExitState(uint32_t BlockID) {
    auto& B = Blocks[BlockID];
    B.ExitSRAGPR = CurSRAGPR;
    B.ExitCtxConstCount = 0;
    for (uint32_t i = 0; i < NumCtxEntries && B.ExitCtxConstCount < B.ExitCtxConsts.size(); ++i) {
      const auto& E = CtxEntries[i];
      if (E.IsZero || E.HasConst) {
        B.ExitCtxConsts[B.ExitCtxConstCount++] = CtxConstEntry {
          .Offset = E.Offset,
          .Size = E.Size,
          .Val = E.IsZero ? 0ULL : E.ConstVal,
          .IsZero = E.IsZero,
          .HasConst = E.HasConst,
        };
      }
    }
    B.Processed = true;
  }

  bool ConstPropAndDeadStorePass::ProcessBlockForward(IREmitter* IREmit, uint32_t BlockID, bool& OutFoldedBranch) {
    auto CurrentIR = IREmit->ViewIR();
    EnsureNodeCapacity(CurrentIR.GetSSACount() + 32);

    auto& B = Blocks[BlockID];
    if (!B.Node) {
      return false;
    }

    InitEntryState(BlockID);
    VNTable.fill({});

    IREmit->SetCurrentCodeBlock(B.Node);
    const auto BlockEnd = CurrentIR.at(B.Header->Last);

    bool Changed = false;
    uint32_t OpIdx = 0;
    CurBlockOpIdxBase += 0x10000U;
    if (CurBlockOpIdxBase == 0) {
      std::fill(NodeBlockOpIdx.begin(), NodeBlockOpIdx.end(), 0U);
      CurBlockOpIdxBase = 0x10000U;
    }

    auto CodeIt = CurrentIR.at(B.Header->Begin);
    while (CodeIt != BlockEnd) {
      auto NextIt = CodeIt;
      ++NextIt;

      auto [CodeNode, IROp] = CodeIt();
      const uint32_t NodeID = CurrentIR.GetID(CodeNode).Value;
      EnsureNodeCapacity(NodeID + 16);
      NodeHasConst[NodeID] = 0;
      NodeConstVal[NodeID] = 0;
      NodeIsZeroVec[NodeID] = 0;
      NodeKnownZero[NodeID] = 0;
      NodeKnownOne[NodeID] = 0;
      NodeCanonID[NodeID] = NodeID;

      const IROps Op = IROp->Op;
      ++OpIdx;
      NodeBlockOpIdx[NodeID] = CurBlockOpIdxBase + OpIdx;

      // Refresh view safely after any insertions in prior iterations.
      if (Op == OP_BEGINBLOCK || Op == OP_DUMMY) {
        CodeIt = NextIt;
        continue;
      }

      // Track basic constant / zero-vector producers first.
      if (Op == OP_CONSTANT) {
        const auto* C = IROp->C<IROp_Constant>();
        if (C->Pad == ConstPad::NoPad) {
          NodeHasConst[NodeID] = 1;
          NodeConstVal[NodeID] = C->Constant;
          NodeKnownZero[NodeID] = ~static_cast<uint64_t>(C->Constant);
          NodeKnownOne[NodeID] = static_cast<uint64_t>(C->Constant);
        }
        CodeIt = NextIt;
        continue;
      }
      if (Op == OP_INLINECONSTANT) {
        const uint64_t V = IROp->C<IROp_InlineConstant>()->Constant;
        NodeHasConst[NodeID] = 1;
        NodeConstVal[NodeID] = V;
        NodeKnownZero[NodeID] = ~V;
        NodeKnownOne[NodeID] = V;
        CodeIt = NextIt;
        continue;
      }
      if (IsZeroVectorOp(IROp)) {
        NodeIsZeroVec[NodeID] = 1;
        CodeIt = NextIt;
        continue;
      }

      // -----------------------------------------------------------------------
      // 1. Static-RA GPR & FPR tracking (LoadRegister / StoreRegister)
      // -----------------------------------------------------------------------
      if (Op == OP_LOADREGISTER) {
        const auto* LR = IROp->C<IROp_LoadRegister>();
        if (LR->Class == RegClass::GPR && LR->Reg < MaxSRAGPRs) {
          if (CurSRAGPR[LR->Reg].Valid) {
            const uint64_t CVal = CurSRAGPR[LR->Reg].Val;
            NodeHasConst[NodeID] = 1;
            NodeConstVal[NodeID] = CVal;
            NodeKnownZero[NodeID] = ~CVal;
            NodeKnownOne[NodeID] = CVal;
          }
          if (SameBlockGPRVal[LR->Reg] != nullptr) {
            const uint32_t PrevID = CurrentIR.GetID(SameBlockGPRVal[LR->Reg]).Value;
            NodeCanonID[NodeID] = (PrevID < NodeCanonID.size() && NodeCanonID[PrevID] != 0) ? NodeCanonID[PrevID] : PrevID;
            if (!CurSRAGPR[LR->Reg].Valid) {
              NodeKnownZero[NodeID] |= (PrevID < NodeKnownZero.size()) ? NodeKnownZero[PrevID] : 0ULL;
              NodeKnownOne[NodeID] |= (PrevID < NodeKnownOne.size()) ? NodeKnownOne[PrevID] : 0ULL;
              NodeKnownOne[NodeID] &= ~NodeKnownZero[NodeID];
            }
          } else {
            SameBlockGPRVal[LR->Reg] = CodeNode;
          }
        } else if (LR->Class == RegClass::FPR && LR->Reg < 32) {
          if (SameBlockFPRVal[LR->Reg] != nullptr) {
            const auto* PrevH = CurrentIR.GetOp<IROp_Header>(SameBlockFPRVal[LR->Reg]);
            if (PrevH->Size == IROp->Size) {
              const uint32_t PrevID = CurrentIR.GetID(SameBlockFPRVal[LR->Reg]).Value;
              NodeCanonID[NodeID] = (PrevID < NodeCanonID.size() && NodeCanonID[PrevID] != 0) ? NodeCanonID[PrevID] : PrevID;
              if (PrevID < NodeIsZeroVec.size() && NodeIsZeroVec[PrevID]) {
                NodeIsZeroVec[NodeID] = 1;
              }
            }
          } else {
            SameBlockFPRVal[LR->Reg] = CodeNode;
          }
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_STOREREGISTER) {
        const auto* SR = IROp->C<IROp_StoreRegister>();
        const auto PhysReg = PhysicalRegister(CodeNode);
        if (PhysReg.AsRegClass() == RegClass::GPRFixed && PhysReg.Reg < MaxSRAGPRs) {
          const uint32_t R = PhysReg.Reg;
          Ref ValNode = CurrentIR.GetNode(SR->Value);
          uint64_t CVal = 0;
          if (TryGetConst(CurrentIR, SR->Value, CVal)) {
            CurSRAGPR[R] = {.Valid = true, .Val = CVal};
          } else {
            CurSRAGPR[R].Valid = false;
          }
          SameBlockGPRVal[R] = ValNode;
        } else if (PhysReg.AsRegClass() == RegClass::FPRFixed && PhysReg.Reg < 32) {
          SameBlockFPRVal[PhysReg.Reg] = CurrentIR.GetNode(SR->Value);
        }
        CodeIt = NextIt;
        continue;
      }

      // -----------------------------------------------------------------------
      // 2. CpuState Context tracking: StoreContext / StoreContextPair / ContextClear / LoadContext
      // -----------------------------------------------------------------------
      if (Op == OP_STORECONTEXT) {
        const auto* SC = IROp->C<IROp_StoreContext>();
        const uint32_t ByteSize = IR::OpSizeToSize(IROp->Size);
        const uint32_t Off = SC->Offset;
        Ref ValNode = CurrentIR.GetNode(SC->Value);

        // Canonicalize zero-mod-width constant -> InlineConstant(0) on GPR StoreContext (uses GetZeroableReg -> str wzr/xzr).
        uint64_t PreCVal = 0;
        if (SC->Class == RegClass::GPR && CurrentIR.GetOp<IROp_Header>(SC->Value)->Op != OP_INLINECONSTANT &&
            TryGetConst(CurrentIR, SC->Value, PreCVal) && (PreCVal & OpSizeMask(IROp->Size)) == 0) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          SC = IROp->C<IROp_StoreContext>();
          ValNode = ZeroImm;
          Changed = true;
        }

        uint64_t CVal = 0;
        const bool ValIsConst = (SC->Class == RegClass::GPR) && TryGetConst(CurrentIR, IROp->Args[0], CVal);
        const bool ValIsZeroVec = (SC->Class == RegClass::FPR) && IsZeroVec(CurrentIR, IROp->Args[0]);
        const bool ValIsZero = (ValIsConst && (CVal & OpSizeMask(IROp->Size)) == 0) || ValIsZeroVec;

        // Redundant same-value StoreContext elision (100% fault-safe: CpuState already holds identical bits).
        bool Redundant = false;
        for (uint32_t i = 0; i < NumCtxEntries; ++i) {
          const auto& E = CtxEntries[i];
          if (E.Offset == Off && E.Size == ByteSize) {
            if (E.Class == SC->Class && E.ValRef != nullptr && E.ValRef == ValNode) {
              Redundant = true;
              break;
            }
            if (ValIsZero && E.IsZero) {
              Redundant = true;
              break;
            }
            if (ValIsConst && E.HasConst && ((E.ConstVal ^ CVal) & OpSizeMask(IROp->Size)) == 0) {
              Redundant = true;
              break;
            }
          } else if (ValIsZero && E.IsZero && E.Offset <= Off && (Off + ByteSize) <= (E.Offset + E.Size)) {
            Redundant = true;
            break;
          }
        }

        if (Redundant) {
          IREmit->Remove(CodeNode);
          Changed = true;
          CodeIt = NextIt;
          continue;
        }

        InvalidateCtxOverlaps(Off, ByteSize);
        PushCtxEntry(CtxTrackEntry {
          .Offset = Off,
          .Size = ByteSize,
          .Class = SC->Class,
          .ValRef = ValNode,
          .ConstVal = ValIsConst ? (CVal & OpSizeMask(IROp->Size)) : 0ULL,
          .OpIdx = OpIdx,
          .IsZero = ValIsZero,
          .HasConst = ValIsConst,
          .IsFromStore = true,
        });
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_STORECONTEXTPAIR) {
        const auto* SCP = IROp->C<IROp_StoreContextPair>();
        const uint32_t ByteSize = IR::OpSizeToSize(IROp->Size);
        const uint32_t Off = SCP->Offset;

        if (SCP->Class == RegClass::GPR) {
          for (uint8_t ArgIdx = 0; ArgIdx < 2; ++ArgIdx) {
            uint64_t PreCVal = 0;
            if (CurrentIR.GetOp<IROp_Header>(IROp->Args[ArgIdx])->Op != OP_INLINECONSTANT &&
                TryGetConst(CurrentIR, IROp->Args[ArgIdx], PreCVal) && (PreCVal & OpSizeMask(IROp->Size)) == 0) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ZeroImm = IREmit->_InlineConstant(0);
              ReplaceNodeArg(IREmit, CodeNode, ArgIdx, ZeroImm);
              CurrentIR = IREmit->ViewIR();
              IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
              SCP = IROp->C<IROp_StoreContextPair>();
              Changed = true;
            }
          }
        }

        InvalidateCtxOverlaps(Off, ByteSize * 2);
        for (uint8_t Half = 0; Half < 2; ++Half) {
          Ref VNode = CurrentIR.GetNode(IROp->Args[Half]);
          uint64_t CVal = 0;
          const bool VConst = (SCP->Class == RegClass::GPR) && TryGetConst(CurrentIR, IROp->Args[Half], CVal);
          const bool VZeroVec = (SCP->Class == RegClass::FPR) && IsZeroVec(CurrentIR, IROp->Args[Half]);
          const bool VZero = (VConst && (CVal & OpSizeMask(IROp->Size)) == 0) || VZeroVec;
          PushCtxEntry(CtxTrackEntry {
            .Offset = Off + Half * ByteSize,
            .Size = ByteSize,
            .Class = SCP->Class,
            .ValRef = VNode,
            .ConstVal = VConst ? (CVal & OpSizeMask(IROp->Size)) : 0ULL,
            .OpIdx = OpIdx,
            .IsZero = VZero,
            .HasConst = VConst,
            .IsFromStore = true,
          });
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_CONTEXTCLEAR) {
        const auto* CC = IROp->C<IROp_ContextClear>();
        const uint32_t Off = CC->Offset;
        const uint32_t Size = CC->Size;

        // Check if already covered by an existing IsZero entry.
        bool AlreadyZero = false;
        for (uint32_t i = 0; i < NumCtxEntries; ++i) {
          const auto& E = CtxEntries[i];
          if (E.IsZero && E.Offset <= Off && (Off + Size) <= (E.Offset + E.Size)) {
            AlreadyZero = true;
            break;
          }
        }
        if (AlreadyZero) {
          IREmit->Remove(CodeNode);
          Changed = true;
          CodeIt = NextIt;
          continue;
        }

        InvalidateCtxOverlaps(Off, Size);
        PushCtxEntry(CtxTrackEntry {
          .Offset = Off,
          .Size = Size,
          .Class = RegClass::Invalid,
          .ValRef = nullptr,
          .ConstVal = 0ULL,
          .OpIdx = OpIdx,
          .IsZero = true,
          .HasConst = true,
          .IsFromStore = true,
        });
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_LOADCONTEXT) {
        const auto* LC = IROp->C<IROp_LoadContext>();
        const uint32_t ByteSize = IR::OpSizeToSize(IROp->Size);
        const uint32_t Off = LC->Offset;

        if (LC->Class == RegClass::GPR) {
          NodeKnownZero[NodeID] = ~OpSizeMask(IROp->Size);
        }

        bool Forwarded = false;
        for (uint32_t i = 0; i < NumCtxEntries; ++i) {
          const auto& E = CtxEntries[i];
          // Case A: Exact match same-block value forwarding (from StoreContext or bounded LoadContext CSE).
          if (E.Offset == Off && E.Size == ByteSize && E.Class == LC->Class && E.ValRef != nullptr) {
            const uint32_t MaxDist = E.IsFromStore ? MaxCtxForwardWindowOps : MaxCtxLoadCSEWindowOps;
            if ((OpIdx - E.OpIdx) <= MaxDist) {
              bool SafeToForward = false;
              const auto* ValHeader = CurrentIR.GetOp<IROp_Header>(E.ValRef);
              if (ValHeader->Op == OP_INLINECONSTANT) {
                // InlineConstant cannot directly replace a register-allocated LoadContext for arbitrary consumers;
                // handle via constant materialization below instead.
                SafeToForward = false;
              } else if (LC->Class == RegClass::FPR) {
                SafeToForward = (ValHeader->Size == IROp->Size);
              } else if (LC->Class == RegClass::GPR) {
                if (IROp->Size == OpSize::i64Bit) {
                  SafeToForward = true;
                } else {
                  // LoadContext(i8/i16/i32) zero-extends upper bits; only forward directly if ValRef is already zero-extended.
                  const uint64_t UpperMask = ~OpSizeMask(IROp->Size);
                  SafeToForward = ((GetKnownZero(CurrentIR, IREmit->WrapNode(E.ValRef)) & UpperMask) == UpperMask);
                }
              }

              if (SafeToForward) {
                ReplaceInBlock(IREmit, CurrentIR, CodeNode, E.ValRef, BlockEnd);
                if (CodeNode->GetUses() == 0) {
                  IREmit->Remove(CodeNode);
                }
                Changed = true;
                Forwarded = true;
                break;
              }
            }
          }

          // Case B: ContextClear / known-zero range covering this LoadContext (intra- or cross-block).
          if (E.IsZero && E.Offset <= Off && (Off + ByteSize) <= (E.Offset + E.Size)) {
            if (LC->Class == RegClass::FPR && (IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit)) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ZeroVec = IREmit->_LoadNamedVectorConstant(IROp->Size, NamedVectorConstant::NAMED_VECTOR_ZERO);
              CurrentIR = IREmit->ViewIR();
              const uint32_t ZID = CurrentIR.GetID(ZeroVec).Value;
              EnsureNodeCapacity(ZID + 8);
              NodeIsZeroVec[ZID] = 1;
              ReplaceInBlock(IREmit, CurrentIR, CodeNode, ZeroVec, BlockEnd);
              if (CodeNode->GetUses() == 0) {
                IREmit->Remove(CodeNode);
              }
              Changed = true;
              Forwarded = true;
              break;
            }
            if (LC->Class == RegClass::GPR) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ZeroConst = IREmit->_Constant(0);
              CurrentIR = IREmit->ViewIR();
              const uint32_t ZID = CurrentIR.GetID(ZeroConst).Value;
              EnsureNodeCapacity(ZID + 8);
              NodeHasConst[ZID] = 1;
              NodeConstVal[ZID] = 0;
              NodeKnownZero[ZID] = ~0ULL;
              NodeKnownOne[ZID] = 0ULL;
              ReplaceInBlock(IREmit, CurrentIR, CodeNode, ZeroConst, BlockEnd);
              if (CodeNode->GetUses() == 0) {
                IREmit->Remove(CodeNode);
              }
              Changed = true;
              Forwarded = true;
              break;
            }
          }

          // Case C: Exact-match known GPR constant from StoreContext (including InlineConstant(0) or cross-block).
          if (LC->Class == RegClass::GPR && E.HasConst && E.Offset == Off && E.Size == ByteSize) {
            const uint64_t MaskedVal = E.ConstVal & OpSizeMask(IROp->Size);
            // Only rematerialize if cheap (single ARM64 instruction).
            if (IsSingleInsnARM64Const(MaskedVal, 64)) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ConstNode = IREmit->_Constant(MaskedVal);
              CurrentIR = IREmit->ViewIR();
              const uint32_t CID = CurrentIR.GetID(ConstNode).Value;
              EnsureNodeCapacity(CID + 8);
              NodeHasConst[CID] = 1;
              NodeConstVal[CID] = MaskedVal;
              NodeKnownZero[CID] = ~MaskedVal;
              NodeKnownOne[CID] = MaskedVal;
              ReplaceInBlock(IREmit, CurrentIR, CodeNode, ConstNode, BlockEnd);
              if (CodeNode->GetUses() == 0) {
                IREmit->Remove(CodeNode);
              }
              Changed = true;
              Forwarded = true;
              break;
            }
          }
        }

        if (!Forwarded) {
          InvalidateCtxOverlaps(Off, ByteSize);
          PushCtxEntry(CtxTrackEntry {
            .Offset = Off,
            .Size = ByteSize,
            .Class = LC->Class,
            .ValRef = CodeNode,
            .ConstVal = 0ULL,
            .OpIdx = OpIdx,
            .IsZero = false,
            .HasConst = false,
            .IsFromStore = false,
          });
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_LOADCONTEXTPAIR) {
        // Record nothing or invalidate? LoadContextPair only reads context, does not write it.
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_LOADCONTEXTINDEXED) {
        const auto* LCI = IROp->C<IROp_LoadContextIndexed>();
        uint64_t IdxVal = 0;
        const uint32_t ByteSize = IR::OpSizeToSize(IROp->Size);
        if (IROp->Size <= OpSize::i128Bit && CodeNode->GetUses() > 0 && TryGetConst(CurrentIR, LCI->Index, IdxVal) && IdxVal <= 255) {
          const uint64_t Eff64 = static_cast<uint64_t>(LCI->BaseOffset) + IdxVal * static_cast<uint64_t>(LCI->Stride);
          if (Eff64 <= 4095ULL * ByteSize && (Eff64 % ByteSize) == 0 && IsSafeDirectContextOffset(static_cast<uint32_t>(Eff64), ByteSize)) {
            const OpSize OpSz = IROp->Size;
            const RegClass Cls = LCI->Class;
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref LCNode = IREmit->_LoadContext(OpSz, Cls, static_cast<uint32_t>(Eff64));
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, LCNode, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(LCNode);
            continue;
          }
        }
        if (LCI->Class == RegClass::GPR) {
          NodeKnownZero[NodeID] = ~OpSizeMask(IROp->Size);
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_STORECONTEXTINDEXED) {
        const auto* SCI = IROp->C<IROp_StoreContextIndexed>();
        uint64_t PreCVal = 0;
        if (SCI->Class == RegClass::GPR && CurrentIR.GetOp<IROp_Header>(SCI->Value)->Op != OP_INLINECONSTANT &&
            TryGetConst(CurrentIR, SCI->Value, PreCVal) && (PreCVal & OpSizeMask(IROp->Size)) == 0) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          SCI = IROp->C<IROp_StoreContextIndexed>();
          Changed = true;
        }
        uint64_t IdxVal = 0;
        const uint32_t ByteSize = IR::OpSizeToSize(IROp->Size);
        if (IROp->Size <= OpSize::i128Bit && TryGetConst(CurrentIR, SCI->Index, IdxVal) && IdxVal <= 255) {
          const uint64_t Eff64 = static_cast<uint64_t>(SCI->BaseOffset) + IdxVal * static_cast<uint64_t>(SCI->Stride);
          if (Eff64 <= 4095ULL * ByteSize && (Eff64 % ByteSize) == 0 && IsSafeDirectContextOffset(static_cast<uint32_t>(Eff64), ByteSize)) {
            const OpSize OpSz = IROp->Size;
            const RegClass Cls = SCI->Class;
            Ref ValNode = CurrentIR.GetNode(SCI->Value);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref SCNode = IREmit->_StoreContext(OpSz, Cls, ValNode, static_cast<uint32_t>(Eff64));
            IREmit->Remove(CodeNode);
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(SCNode);
            continue;
          }
        }
        NumCtxEntries = 0;
        CurNZCV.Valid = false;
        CodeIt = NextIt;
        continue;
      }

      // Context/SRA invalidation for barrier / runtime / side-effect ops.
      if (OpMayWriteContext(IROp)) {
        NumCtxEntries = 0;
      }
      if ((OpTable[Op] & OF_PRESERVES_SRA_GPR) == 0) {
        CurSRAGPR.fill({});
        SameBlockGPRVal.fill(nullptr);
        SameBlockFPRVal.fill(nullptr);
      }

      // -----------------------------------------------------------------------
      // 3. Control-flow constant folding: CondJump / SwitchJump
      // -----------------------------------------------------------------------
      if (Op == OP_CONDJUMP) {
        const auto* CJ = IROp->C<IROp_CondJump>();
        if (CJ->FromNZCV) {
          bool KnownTaken = false;
          // A plain Jump cannot emit the deferred float flags on either edge.
          if (CJ->TrueFloatFlags == 0 && CJ->FalseFloatFlags == 0 && EvalKnownNZCVCond(CJ->Cond, CurNZCV, KnownTaken)) {
            Ref TargetBlock = CurrentIR.GetNode(KnownTaken ? CJ->TrueBlock : CJ->FalseBlock);
            IREmit->SetWriteCursorBefore(CodeNode);
            IREmit->_Jump(TargetBlock);
            IREmit->Remove(CodeNode);
            CurrentIR = IREmit->ViewIR();
            OutFoldedBranch = true;
            Changed = true;
            CodeIt = NextIt;
            continue;
          }
        } else if (CJ->TrueFloatFlags == 0 && CJ->FalseFloatFlags == 0 && !CJ->Cmp1.IsInvalid() && !CJ->Cmp2.IsInvalid()) {
          uint64_t V2 = 0;
          bool Cmp2Inline = false;
          if (TryGetConst(CurrentIR, CJ->Cmp2, V2, &Cmp2Inline) && Cmp2Inline) {
            const uint64_t Mask = (CJ->CompareSize == OpSize::i32Bit) ? 0xFFFF'FFFFULL : ~0ULL;
            const uint64_t KZ1 = GetKnownZero(CurrentIR, CJ->Cmp1);
            const uint64_t KO1 = GetKnownOne(CurrentIR, CJ->Cmp1);
            bool KnownTaken = false;
            bool CanFold = false;
            switch (CJ->Cond) {
            case CondClass::EQ:
              if (V2 == 0) {
                if ((KZ1 & Mask) == Mask) {
                  KnownTaken = true;
                  CanFold = true;
                } else if ((KO1 & Mask) != 0) {
                  KnownTaken = false;
                  CanFold = true;
                }
              }
              break;
            case CondClass::NEQ:
              if (V2 == 0) {
                if ((KZ1 & Mask) == Mask) {
                  KnownTaken = false;
                  CanFold = true;
                } else if ((KO1 & Mask) != 0) {
                  KnownTaken = true;
                  CanFold = true;
                }
              }
              break;
            case CondClass::TSTZ:
              if (V2 < 64) {
                const uint64_t Bit = 1ULL << V2;
                if ((KZ1 & Bit) != 0) {
                  KnownTaken = true;
                  CanFold = true;
                } else if ((KO1 & Bit) != 0) {
                  KnownTaken = false;
                  CanFold = true;
                }
              }
              break;
            case CondClass::TSTNZ:
              if (V2 < 64) {
                const uint64_t Bit = 1ULL << V2;
                if ((KZ1 & Bit) != 0) {
                  KnownTaken = false;
                  CanFold = true;
                } else if ((KO1 & Bit) != 0) {
                  KnownTaken = true;
                  CanFold = true;
                }
              }
              break;
            default: break;
            }

            if (CanFold) {
              Ref TargetBlock = CurrentIR.GetNode(KnownTaken ? CJ->TrueBlock : CJ->FalseBlock);
              IREmit->SetWriteCursorBefore(CodeNode);
              IREmit->_Jump(TargetBlock);
              IREmit->Remove(CodeNode);
              CurrentIR = IREmit->ViewIR();
              OutFoldedBranch = true;
              Changed = true;
              CodeIt = NextIt;
              continue;
            }
          }
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_SWITCHJUMP) {
        const auto* SJ = IROp->C<IROp_SwitchJump>();
        uint64_t IdxVal = 0;
        if (TryGetConst(CurrentIR, SJ->Index, IdxVal)) {
          const uint64_t Masked = IdxVal & OpSizeMask(IROp->Size);
          const auto Targets = CurrentIR.GetSwitchJumpTargets(SJ);
          OrderedNodeWrapper Chosen = (Masked < SJ->Count) ? Targets[Masked] : SJ->FallbackBlock;
          Ref TargetBlock = CurrentIR.GetNode(Chosen);
          IREmit->SetWriteCursorBefore(CodeNode);
          IREmit->_Jump(TargetBlock);
          IREmit->Remove(CodeNode);
          CurrentIR = IREmit->ViewIR();
          OutFoldedBranch = true;
          Changed = true;
          CodeIt = NextIt;
          continue;
        }
        CodeIt = NextIt;
        continue;
      }

      // Shared helpers for folding & memory-address canonicalization in Sections 4–7.
      const auto FoldToConstant = [&](uint64_t Val) {
        if (CodeNode->GetUses() == 0) {
          return;
        }
        IREmit->SetWriteCursorBefore(CodeNode);
        Ref CNode = IREmit->_Constant(Val);
        CurrentIR = IREmit->ViewIR();
        const uint32_t CID = CurrentIR.GetID(CNode).Value;
        EnsureNodeCapacity(CID + 8);
        NodeHasConst[CID] = 1;
        NodeConstVal[CID] = Val;
        NodeKnownZero[CID] = ~Val;
        NodeKnownOne[CID] = Val;
        ReplaceInBlock(IREmit, CurrentIR, CodeNode, CNode, BlockEnd);
        if (CodeNode->GetUses() == 0) {
          IREmit->Remove(CodeNode);
        }
        Changed = true;
      };

      const auto FoldToExisting = [&](Ref Replacement) {
        if (CodeNode->GetUses() == 0 || Replacement == CodeNode) {
          return;
        }
        ReplaceInBlock(IREmit, CurrentIR, CodeNode, Replacement, BlockEnd);
        if (CodeNode->GetUses() == 0) {
          IREmit->Remove(CodeNode);
        }
        Changed = true;
      };

      const auto SafeReplacePreservingWidth = [&](OpSize OpSz, OrderedNodeWrapper Cand) -> bool {
        if (Cand.IsInvalid() || Cand.IsImmediate()) {
          return false;
        }
        if (CurrentIR.GetOp<IROp_Header>(Cand)->Op == OP_INLINECONSTANT) {
          return false;
        }
        if (OpSz == OpSize::i64Bit) {
          return true;
        }
        if (OpSz == OpSize::i32Bit) {
          return IsKnownZeroExtended32(CurrentIR, Cand);
        }
        return false;
      };

      const auto TryFoldMemAddress = [&](uint32_t AccessBytes, uint8_t AddrIdx, uint8_t OffIdx, auto SetOffsetMeta, bool AllowNegative = true) {
        // Step A: Fold a constant Offset register into an inline displacement when it fits ARM64 immediate addressing.
        auto* CurH = CurrentIR.GetOp<IROp_Header>(CodeNode);
        if (!CurH->Args[OffIdx].IsInvalid() && CurrentIR.GetOp<IROp_Header>(CurH->Args[OffIdx])->Op != OP_INLINECONSTANT) {
          uint64_t OffVal = 0;
          if (TryGetConst(CurrentIR, CurH->Args[OffIdx], OffVal)) {
            MemOffsetType CurType = MemOffsetType::SXTX;
            uint8_t CurScale = 1;
            if (CurH->Op == OP_LOADMEM) {
              const auto* M = CurH->C<IROp_LoadMem>();
              CurType = M->OffsetType;
              CurScale = M->OffsetScale;
            } else if (CurH->Op == OP_LOADMEMSIGNED) {
              const auto* M = CurH->C<IROp_LoadMemSigned>();
              CurType = M->OffsetType;
              CurScale = M->OffsetScale;
            } else if (CurH->Op == OP_STOREMEM) {
              const auto* M = CurH->C<IROp_StoreMem>();
              CurType = M->OffsetType;
              CurScale = M->OffsetScale;
            } else if (CurH->Op == OP_PREFETCH) {
              const auto* M = CurH->C<IROp_Prefetch>();
              CurType = M->OffsetType;
              CurScale = M->OffsetScale;
            }
            uint64_t Ext = OffVal;
            if (CurType == MemOffsetType::UXTW) {
              Ext = OffVal & 0xFFFF'FFFFULL;
            } else if (CurType == MemOffsetType::SXTW) {
              Ext = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(OffVal)));
            }
            const int64_t Eff = static_cast<int64_t>(Ext * static_cast<uint64_t>(CurScale));
            if (Eff == 0) {
              ReplaceNodeArg(IREmit, CodeNode, OffIdx, IREmit->Invalid());
              CurrentIR = IREmit->ViewIR();
              SetOffsetMeta(CurrentIR.GetOp<IROp_Header>(CodeNode), MemOffsetType::SXTX, uint8_t {1});
              Changed = true;
            } else if ((AllowNegative || Eff >= 0) && IsValidMemImm(AccessBytes, Eff)) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref Imm = IREmit->_InlineConstant(static_cast<uint64_t>(Eff));
              ReplaceNodeArg(IREmit, CodeNode, OffIdx, Imm);
              CurrentIR = IREmit->ViewIR();
              SetOffsetMeta(CurrentIR.GetOp<IROp_Header>(CodeNode), MemOffsetType::SXTX, uint8_t {1});
              Changed = true;
            }
          }
        }

        // Step B: Fold 64-bit Add/Sub(Base, Const) in Addr into the immediate Offset when combined displacement fits.
        CurH = CurrentIR.GetOp<IROp_Header>(CodeNode);
        const bool OffIsInvalid = CurH->Args[OffIdx].IsInvalid();
        const bool OffIsInline = !OffIsInvalid && CurrentIR.GetOp<IROp_Header>(CurH->Args[OffIdx])->Op == OP_INLINECONSTANT;
        if (!OffIsInvalid && !OffIsInline) {
          return;
        }
        const int64_t CurDisp = OffIsInvalid ? 0 : static_cast<int64_t>(CurrentIR.GetOp<IROp_InlineConstant>(CurH->Args[OffIdx])->Constant);
        const auto* AddrOp = CurrentIR.GetOp<IROp_Header>(CurH->Args[AddrIdx]);
        if (AddrOp->Size != OpSize::i64Bit || (AddrOp->Op != OP_ADD && AddrOp->Op != OP_SUB)) {
          return;
        }
        OrderedNodeWrapper BaseWrap {};
        int64_t Delta = 0;
        uint64_t C = 0;
        if (TryGetConst(CurrentIR, AddrOp->Args[1], C) && CurrentIR.GetOp<IROp_Header>(AddrOp->Args[0])->Op != OP_INLINECONSTANT &&
            CurrentIR.GetOp<IROp_Header>(AddrOp->Args[0])->Op != OP_CONSTANT) {
          BaseWrap = AddrOp->Args[0];
          Delta = (AddrOp->Op == OP_ADD) ? static_cast<int64_t>(C) : static_cast<int64_t>(0ULL - C);
        } else if (AddrOp->Op == OP_ADD && TryGetConst(CurrentIR, AddrOp->Args[0], C) &&
                   CurrentIR.GetOp<IROp_Header>(AddrOp->Args[1])->Op != OP_INLINECONSTANT &&
                   CurrentIR.GetOp<IROp_Header>(AddrOp->Args[1])->Op != OP_CONSTANT) {
          BaseWrap = AddrOp->Args[1];
          Delta = static_cast<int64_t>(C);
        } else {
          return;
        }
        const int64_t TotalDisp = static_cast<int64_t>(static_cast<uint64_t>(CurDisp) + static_cast<uint64_t>(Delta));
        if ((!AllowNegative && TotalDisp < 0) || !IsValidMemImm(AccessBytes, TotalDisp)) {
          return;
        }
        Ref BaseNode = CurrentIR.GetNode(BaseWrap);
        if (TotalDisp == 0) {
          ReplaceNodeArg(IREmit, CodeNode, AddrIdx, BaseNode);
          ReplaceNodeArg(IREmit, CodeNode, OffIdx, IREmit->Invalid());
          CurrentIR = IREmit->ViewIR();
          SetOffsetMeta(CurrentIR.GetOp<IROp_Header>(CodeNode), MemOffsetType::SXTX, uint8_t {1});
          Changed = true;
        } else {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref Imm = IREmit->_InlineConstant(static_cast<uint64_t>(TotalDisp));
          ReplaceNodeArg(IREmit, CodeNode, AddrIdx, BaseNode);
          ReplaceNodeArg(IREmit, CodeNode, OffIdx, Imm);
          CurrentIR = IREmit->ViewIR();
          SetOffsetMeta(CurrentIR.GetOp<IROp_Header>(CodeNode), MemOffsetType::SXTX, uint8_t {1});
          Changed = true;
        }
      };

      // -----------------------------------------------------------------------
      // 4. Zero-register & immediate canonicalization on memory / atomic / side-effecting ops
      // -----------------------------------------------------------------------
      if (Op == OP_STOREMEM || Op == OP_STOREMEMTSO) {
        CurNZCV.Valid = false;
        const auto Class = Op == OP_STOREMEMTSO ? IROp->C<IROp_StoreMemTSO>()->Class : IROp->C<IROp_StoreMem>()->Class;
        uint64_t PreCVal = 0;
        if (Class == RegClass::GPR && CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op != OP_INLINECONSTANT &&
            TryGetConst(CurrentIR, IROp->Args[0], PreCVal) && (PreCVal & OpSizeMask(IROp->Size)) == 0) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          Changed = true;
        }
        if (Op == OP_STOREMEM && IROp->Size <= OpSize::i128Bit) {
          TryFoldMemAddress(IR::OpSizeToSize(IROp->Size), 1, 2, [](IROp_Header* H, MemOffsetType T, uint8_t S) {
            auto* M = H->CW<IROp_StoreMem>();
            M->OffsetType = T;
            M->OffsetScale = S;
          });
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_STOREMEMPAIR) {
        CurNZCV.Valid = false;
        const auto* SMP = IROp->C<IROp_StoreMemPair>();
        if (SMP->Class == RegClass::GPR) {
          for (uint8_t ArgIdx = 0; ArgIdx < 2; ++ArgIdx) {
            uint64_t PreCVal = 0;
            if (CurrentIR.GetOp<IROp_Header>(IROp->Args[ArgIdx])->Op != OP_INLINECONSTANT &&
                TryGetConst(CurrentIR, IROp->Args[ArgIdx], PreCVal) && (PreCVal & OpSizeMask(IROp->Size)) == 0) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ZeroImm = IREmit->_InlineConstant(0);
              ReplaceNodeArg(IREmit, CodeNode, ArgIdx, ZeroImm);
              CurrentIR = IREmit->ViewIR();
              IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
              Changed = true;
            }
          }
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_PUSH) {
        CurNZCV.Valid = false;
        // Do not inline InlineConstant(0) into OP_PUSH: ConstrainedRAPass::TryPostRAMerge
        // unconditionally inspects PhysicalRegister(Args[0]). Post-RA dead-constant fusion
        // in ALUOps lowers dead Constant(0) on OP_PUSH/OP_PUSHTWO directly to wzr/xzr.
        if (IROp->Size == OpSize::i32Bit) {
          NodeKnownZero[NodeID] = 0xFFFF'FFFF'0000'0000ULL;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_PUSHTWO) {
        CurNZCV.Valid = false;
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_PREFETCH) {
        // Restrict OP_PREFETCH inline offsets to non-negative displacements because
        // ARMEmitter::prfum forwards Imm without masking to 9 bits.
        TryFoldMemAddress(
          8U, 0, 1,
          [](IROp_Header* H, MemOffsetType T, uint8_t S) {
            auto* M = H->CW<IROp_Prefetch>();
            M->OffsetType = T;
            M->OffsetScale = S;
          },
          /*AllowNegative=*/false);
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_CAS) {
        CurNZCV.Valid = false;
        uint64_t PreCVal = 0;
        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[1])->Op != OP_INLINECONSTANT && TryGetConst(CurrentIR, IROp->Args[1], PreCVal) &&
            (PreCVal & OpSizeMask(IROp->Size)) == 0) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 1, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          Changed = true;
        }
        NodeKnownZero[NodeID] = ~OpSizeMask(IROp->Size);
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_ATOMICSWAP || Op == OP_ATOMICFETCHADD || Op == OP_ATOMICFETCHSUB || Op == OP_ATOMICFETCHAND || Op == OP_ATOMICFETCHCLR ||
          Op == OP_ATOMICFETCHOR || Op == OP_ATOMICFETCHXOR) {
        CurNZCV.Valid = false;
        const uint64_t WMask = OpSizeMask(IROp->Size);
        uint64_t CVal = 0;
        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op != OP_INLINECONSTANT && TryGetConst(CurrentIR, IROp->Args[0], CVal)) {
          const uint64_t Masked = CVal & WMask;
          if (Op == OP_ATOMICFETCHSUB) {
            if (Masked == 0) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ZeroImm = IREmit->_InlineConstant(0);
              CurrentIR = IREmit->ViewIR();
              CurrentIR.GetOp<IROp_Header>(CodeNode)->Op = OP_ATOMICFETCHADD;
              ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
              CurrentIR = IREmit->ViewIR();
              Changed = true;
            } else if (CurrentIR.GetNode(IROp->Args[0])->GetUses() == 1) {
              const uint64_t NegC = 0ULL - Masked;
              if (IsSingleInsnARM64Const(NegC, 64)) {
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref NegNode = IREmit->_Constant(NegC);
                CurrentIR = IREmit->ViewIR();
                const uint32_t NID = CurrentIR.GetID(NegNode).Value;
                EnsureNodeCapacity(NID + 8);
                NodeHasConst[NID] = 1;
                NodeConstVal[NID] = NegC;
                NodeKnownZero[NID] = ~NegC;
                NodeKnownOne[NID] = NegC;
                CurrentIR.GetOp<IROp_Header>(CodeNode)->Op = OP_ATOMICFETCHADD;
                ReplaceNodeArg(IREmit, CodeNode, 0, NegNode);
                CurrentIR = IREmit->ViewIR();
                Changed = true;
              }
            }
          } else if (Op == OP_ATOMICFETCHAND) {
            if (Masked == WMask) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ZeroImm = IREmit->_InlineConstant(0);
              CurrentIR = IREmit->ViewIR();
              CurrentIR.GetOp<IROp_Header>(CodeNode)->Op = OP_ATOMICFETCHCLR;
              ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
              CurrentIR = IREmit->ViewIR();
              Changed = true;
            } else if (CurrentIR.GetNode(IROp->Args[0])->GetUses() == 1) {
              const uint64_t InvMasked = (~Masked) & WMask;
              const uint64_t InvC = IsSingleInsnARM64Const(InvMasked, 64) ? InvMasked : ~Masked;
              if (IsSingleInsnARM64Const(InvC, 64)) {
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref InvNode = IREmit->_Constant(InvC);
                CurrentIR = IREmit->ViewIR();
                const uint32_t IID = CurrentIR.GetID(InvNode).Value;
                EnsureNodeCapacity(IID + 8);
                NodeHasConst[IID] = 1;
                NodeConstVal[IID] = InvC;
                NodeKnownZero[IID] = ~InvC;
                NodeKnownOne[IID] = InvC;
                CurrentIR.GetOp<IROp_Header>(CodeNode)->Op = OP_ATOMICFETCHCLR;
                ReplaceNodeArg(IREmit, CodeNode, 0, InvNode);
                CurrentIR = IREmit->ViewIR();
                Changed = true;
              }
            }
          } else if (Masked == 0) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref ZeroImm = IREmit->_InlineConstant(0);
            ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
            CurrentIR = IREmit->ViewIR();
            Changed = true;
          }
        }
        NodeKnownZero[NodeID] = ~WMask;
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_SETROUNDINGMODE) {
        const auto* SRM = IROp->C<IROp_SetRoundingMode>();
        if (SRM->SetDAZ) {
          uint64_t CVal = 0;
          if (CurrentIR.GetOp<IROp_Header>(SRM->RoundMode)->Op != OP_INLINECONSTANT && TryGetConst(CurrentIR, SRM->RoundMode, CVal)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref Imm = IREmit->_InlineConstant(CVal & 7ULL);
            ReplaceNodeArg(IREmit, CodeNode, 0, Imm);
            CurrentIR = IREmit->ViewIR();
            IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
            SRM = IROp->C<IROp_SetRoundingMode>();
            Changed = true;
          }
          if (!SRM->MXCSR.IsInvalid() && CurrentIR.GetOp<IROp_Header>(SRM->MXCSR)->Op != OP_INLINECONSTANT &&
              TryGetConst(CurrentIR, SRM->MXCSR, CVal)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref Imm = IREmit->_InlineConstant(CVal & (1ULL << 6));
            ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
            CurrentIR = IREmit->ViewIR();
            Changed = true;
          }
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_STOREAPFLG) {
        const auto* SAP = IROp->C<IROp_StoreAPFLG>();
        uint64_t CVal = 0;
        if ((SAP->Mask & 1U) && !SAP->PF.IsInvalid() && CurrentIR.GetOp<IROp_Header>(SAP->PF)->Op != OP_INLINECONSTANT &&
            TryGetConst(CurrentIR, SAP->PF, CVal) && (CVal == 0 || CVal == 1)) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref Imm = IREmit->_InlineConstant(CVal);
          ReplaceNodeArg(IREmit, CodeNode, 0, Imm);
          CurrentIR = IREmit->ViewIR();
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          SAP = IROp->C<IROp_StoreAPFLG>();
          Changed = true;
        }
        if ((SAP->Mask & 2U) && !SAP->AF.IsInvalid() && CurrentIR.GetOp<IROp_Header>(SAP->AF)->Op != OP_INLINECONSTANT &&
            IsExactZeroConst(CurrentIR, SAP->AF)) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 1, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          Changed = true;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_UDIV || Op == OP_DIV) {
        CurNZCV.Valid = false;
        if (IROp->Size >= OpSize::i32Bit && !IROp->Args[1].IsInvalid()) {
          const unsigned Bits = OpSizeBits(IROp->Size);
          const uint64_t Mask = OpSizeMask(IROp->Size);
          bool CanDropUpper = false;
          uint64_t UVal = 0;
          if (Op == OP_UDIV) {
            CanDropUpper = TryGetConst(CurrentIR, IROp->Args[1], UVal) && (UVal & Mask) == 0;
          } else {
            if (TryGetConst(CurrentIR, IROp->Args[1], UVal) && (UVal & Mask) == 0 &&
                (GetKnownZero(CurrentIR, IROp->Args[0]) & (1ULL << (Bits - 1U))) != 0) {
              CanDropUpper = true;
            } else {
              const auto ResolveCanonID = [&](OrderedNodeWrapper W) -> uint32_t {
                const uint32_t RawID = W.ID().Value;
                return (RawID < NodeCanonID.size() && NodeCanonID[RawID] != 0) ? NodeCanonID[RawID] : RawID;
              };
              const uint32_t UpperCanon = ResolveCanonID(IROp->Args[1]);
              const IROp_Header* UpperOp =
                CurrentIR.GetOp<IROp_Header>(OrderedNodeWrapper::WrapOffset(UpperCanon * static_cast<uint32_t>(sizeof(OrderedNode))));
              const uint32_t LowerCanon = ResolveCanonID(IROp->Args[0]);
              uint64_t Sh = 0;
              if (UpperOp->Op == OP_ASHR && UpperOp->Size == IROp->Size && ResolveCanonID(UpperOp->Args[0]) == LowerCanon &&
                  TryGetConst(CurrentIR, UpperOp->Args[1], Sh) && (Sh & (Bits - 1U)) == (Bits - 1U)) {
                CanDropUpper = true;
              } else if (UpperOp->Op == OP_SBFE && UpperOp->Size == IROp->Size) {
                const auto* Sbfe = UpperOp->C<IROp_Sbfe>();
                if (Sbfe->Width == 1 && Sbfe->lsb == Bits - 1U && ResolveCanonID(Sbfe->Src) == LowerCanon) {
                  CanDropUpper = true;
                }
              }
            }
          }
          if (CanDropUpper) {
            ReplaceNodeArg(IREmit, CodeNode, 1, IREmit->Invalid());
            CurrentIR = IREmit->ViewIR();
            Changed = true;
          }
        }
        IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
        if (IROp->Size >= OpSize::i32Bit && IROp->Args[1].IsInvalid()) {
          const unsigned Bits = OpSizeBits(IROp->Size);
          const uint64_t Mask = OpSizeMask(IROp->Size);
          uint64_t DVal = 0;
          if (TryGetConst(CurrentIR, IROp->Args[2], DVal)) {
            const uint64_t M = DVal & Mask;
            if (M != 0 && std::has_single_bit(M) && (Op == OP_UDIV || static_cast<unsigned>(std::countr_zero(M)) <= Bits - 2U)) {
              const auto* DivH = CurrentIR.GetOp<IROp_Header>(IROp->Args[2]);
              const bool AlreadyAdjacentConst = DivH->Op == OP_CONSTANT && DivH->C<IROp_Constant>()->Pad == ConstPad::NoPad &&
                                                !CodeNode->Header.Previous.IsInvalid() &&
                                                CurrentIR.GetNode(CodeNode->Header.Previous) == CurrentIR.GetNode(IROp->Args[2]) &&
                                                CurrentIR.GetNode(IROp->Args[2])->GetUses() == 1;
              if (!AlreadyAdjacentConst) {
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref CNode = IREmit->_Constant(M);
                CurrentIR = IREmit->ViewIR();
                const uint32_t CID = CurrentIR.GetID(CNode).Value;
                EnsureNodeCapacity(CID + 8);
                NodeHasConst[CID] = 1;
                NodeConstVal[CID] = M;
                NodeKnownZero[CID] = ~M;
                NodeKnownOne[CID] = M;
                ReplaceNodeArg(IREmit, CodeNode, 2, CNode);
                CurrentIR = IREmit->ViewIR();
                Changed = true;
              }
            }
          }
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_VINSGPR) {
        uint64_t PreCVal = 0;
        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[1])->Op != OP_INLINECONSTANT && TryGetConst(CurrentIR, IROp->Args[1], PreCVal) &&
            (PreCVal & OpSizeMask(IROp->ElementSize)) == 0) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 1, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          Changed = true;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_REPSCAS) {
        CurNZCV.Valid = false;
        // RepScas::Value (Arg 0) calls GetZeroableReg.
        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op != OP_INLINECONSTANT && IsExactZeroConst(CurrentIR, IROp->Args[0])) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          Changed = true;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_MULADD || Op == OP_MULSUB || Op == OP_SMULADDL || Op == OP_SMULSUBL || Op == OP_UMULADDL || Op == OP_UMULSUBL) {
        if ((Op == OP_MULADD || Op == OP_MULSUB) && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
          const unsigned Bits = OpSizeBits(IROp->Size);
          const uint64_t Mask = OpSizeMask(IROp->Size);
          const bool IsAdd = (Op == OP_MULADD);
          uint64_t C0 = 0, C1 = 0, C2 = 0;
          const bool HasC0 = TryGetConst(CurrentIR, IROp->Args[0], C0);
          const bool HasC1 = TryGetConst(CurrentIR, IROp->Args[1], C1);
          const bool HasC2 = TryGetConst(CurrentIR, IROp->Args[2], C2);

          if (HasC0 && HasC1 && HasC2) {
            const uint64_t Prod = ((C0 & Mask) * (C1 & Mask)) & Mask;
            const uint64_t Res = IsAdd ? ((C2 + Prod) & Mask) : ((C2 - Prod) & Mask);
            const bool AllLit = IsLiteralConstOp(CurrentIR, IROp->Args[0]) && IsLiteralConstOp(CurrentIR, IROp->Args[1]) &&
                                IsLiteralConstOp(CurrentIR, IROp->Args[2]);
            if (AllLit || IsSingleInsnARM64Const(Res, Bits)) {
              FoldToConstant(Res);
            } else {
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = Res;
              NodeKnownZero[NodeID] = ~Res;
              NodeKnownOne[NodeID] = Res;
            }
            CodeIt = NextIt;
            continue;
          }
          if ((HasC0 && (C0 & Mask) == 0) || (HasC1 && (C1 & Mask) == 0)) {
            if (HasC2) {
              FoldToConstant(C2 & Mask);
              CodeIt = NextIt;
              continue;
            }
            if (SafeReplacePreservingWidth(IROp->Size, IROp->Args[2])) {
              FoldToExisting(CurrentIR.GetNode(IROp->Args[2]));
              CodeIt = NextIt;
              continue;
            }
          }
          if (CodeNode->GetUses() > 0 && ((HasC0 && (C0 & Mask) == 1) || (HasC1 && (C1 & Mask) == 1))) {
            const OrderedNodeWrapper OtherWrap = (HasC0 && (C0 & Mask) == 1) ? IROp->Args[1] : IROp->Args[0];
            if (HasC2 && (C2 & Mask) == 0) {
              if (IsAdd && SafeReplacePreservingWidth(IROp->Size, OtherWrap)) {
                FoldToExisting(CurrentIR.GetNode(OtherWrap));
                CodeIt = NextIt;
                continue;
              }
              if (!IsAdd && CurrentIR.GetOp<IROp_Header>(OtherWrap)->Op != OP_INLINECONSTANT) {
                const OpSize OpSz = IROp->Size;
                Ref OtherNode = CurrentIR.GetNode(OtherWrap);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref NegNode = IREmit->_Neg(OpSz, OtherNode);
                CurrentIR = IREmit->ViewIR();
                ReplaceInBlock(IREmit, CurrentIR, CodeNode, NegNode, BlockEnd);
                if (CodeNode->GetUses() == 0) {
                  IREmit->Remove(CodeNode);
                }
                CurrentIR = IREmit->ViewIR();
                Changed = true;
                CodeIt = CurrentIR.at(NegNode);
                continue;
              }
            } else if (CurrentIR.GetOp<IROp_Header>(IROp->Args[2])->Op != OP_INLINECONSTANT &&
                       CurrentIR.GetOp<IROp_Header>(OtherWrap)->Op != OP_INLINECONSTANT) {
              const OpSize OpSz = IROp->Size;
              Ref AccNode = CurrentIR.GetNode(IROp->Args[2]);
              Ref OtherNode = CurrentIR.GetNode(OtherWrap);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewOp = IsAdd ? IREmit->_Add(OpSz, AccNode, OtherNode) : IREmit->_Sub(OpSz, AccNode, OtherNode);
              CurrentIR = IREmit->ViewIR();
              ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
              if (CodeNode->GetUses() == 0) {
                IREmit->Remove(CodeNode);
              }
              CurrentIR = IREmit->ViewIR();
              Changed = true;
              CodeIt = CurrentIR.at(NewOp);
              continue;
            }
          }
        }
        uint64_t AccC = 0;
        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[2])->Op != OP_INLINECONSTANT && TryGetConst(CurrentIR, IROp->Args[2], AccC) &&
            (AccC & OpSizeMask(IROp->Size)) == 0) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 2, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          Changed = true;
        }
        if (IROp->Size == OpSize::i32Bit) {
          NodeKnownZero[NodeID] = 0xFFFF'FFFF'0000'0000ULL;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_RMIFNZCV) {
        CurNZCV.Valid = false;
        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op != OP_INLINECONSTANT && IsExactZeroConst(CurrentIR, IROp->Args[0])) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          Changed = true;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_CARRYINVERT) {
        if (CurNZCV.Valid) {
          CurNZCV.C = !CurNZCV.C;
        }
        CodeIt = NextIt;
        continue;
      }

      // -----------------------------------------------------------------------
      // 5. KnownZero propagation & address folding for loads
      // -----------------------------------------------------------------------
      if (Op == OP_LOADMEM || Op == OP_LOADMEMTSO) {
        CurNZCV.Valid = false;
        if (Op == OP_LOADMEM && IROp->Size <= OpSize::i128Bit) {
          TryFoldMemAddress(IR::OpSizeToSize(IROp->Size), 0, 1, [](IROp_Header* H, MemOffsetType T, uint8_t S) {
            auto* M = H->CW<IROp_LoadMem>();
            M->OffsetType = T;
            M->OffsetScale = S;
          });
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
        }
        const auto Class = Op == OP_LOADMEMTSO ? IROp->C<IROp_LoadMemTSO>()->Class : IROp->C<IROp_LoadMem>()->Class;
        if (Class == RegClass::GPR) {
          NodeKnownZero[NodeID] = ~OpSizeMask(IROp->Size);
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_LOADMEMSIGNED) {
        CurNZCV.Valid = false;
        const auto* LMS = IROp->C<IROp_LoadMemSigned>();
        TryFoldMemAddress(IR::OpSizeToSize(LMS->LoadSize), 0, 1, [](IROp_Header* H, MemOffsetType T, uint8_t S) {
          auto* M = H->CW<IROp_LoadMemSigned>();
          M->OffsetType = T;
          M->OffsetScale = S;
        });
        IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
        if (IROp->Size == OpSize::i32Bit) {
          NodeKnownZero[NodeID] = 0xFFFF'FFFF'0000'0000ULL;
        }
        CodeIt = NextIt;
        continue;
      }

      // -----------------------------------------------------------------------
      // 6. Flag-setting ALU / Compare / Carry ops: InlineConstant canonicalization & KnownNZCV
      // -----------------------------------------------------------------------
      if (Op == OP_ADDWITHFLAGS || Op == OP_SUBWITHFLAGS || Op == OP_ADDNZCV || Op == OP_SUBNZCV) {
        CurNZCV.Valid = false;
        const bool IsAdd = (Op == OP_ADDWITHFLAGS || Op == OP_ADDNZCV);
        if (!IsAdd && IROp->Args[0] == IROp->Args[1]) {
          CurNZCV = {.Valid = true, .N = false, .Z = true, .C = true, .V = false};
          if (Op == OP_SUBWITHFLAGS) {
            NodeHasConst[NodeID] = 1;
            NodeConstVal[NodeID] = 0;
            NodeKnownZero[NodeID] = ~0ULL;
            NodeKnownOne[NodeID] = 0ULL;
          }
        }
        if (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) {
          const unsigned Bits = OpSizeBits(IROp->Size);
          const uint64_t Mask = OpSizeMask(IROp->Size);
          const uint64_t SignBit = 1ULL << (Bits - 1U);
          const bool S1Inline = CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op == OP_INLINECONSTANT;
          const bool S2Inline = CurrentIR.GetOp<IROp_Header>(IROp->Args[1])->Op == OP_INLINECONSTANT;
          uint64_t C1 = 0, C2 = 0;
          const bool HasC1 = TryGetConst(CurrentIR, IROp->Args[0], C1);
          const bool HasC2 = TryGetConst(CurrentIR, IROp->Args[1], C2);

          if (HasC1 && HasC2) {
            const uint64_t M0 = C1 & Mask;
            const uint64_t M1 = C2 & Mask;
            const uint64_t Res = IsAdd ? ((M0 + M1) & Mask) : ((M0 - M1) & Mask);
            CurNZCV.Valid = true;
            CurNZCV.N = (Res & SignBit) != 0;
            CurNZCV.Z = (Res == 0);
            CurNZCV.C = IsAdd ? (Res < M0) : (M0 >= M1);
            CurNZCV.V = IsAdd ? (((~(M0 ^ M1) & (M0 ^ Res)) & SignBit) != 0) : ((((M0 ^ M1) & (M0 ^ Res)) & SignBit) != 0);
            if (Op == OP_ADDWITHFLAGS || Op == OP_SUBWITHFLAGS) {
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = Res;
              NodeKnownZero[NodeID] = ~Res;
              NodeKnownOne[NodeID] = Res;
            }
          }

          if (!S1Inline && !S2Inline) {
            if (HasC2 && ARMEmitter::IsImmAddSub(C2 & Mask)) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref Imm = IREmit->_InlineConstant(C2 & Mask);
              ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
              CurrentIR = IREmit->ViewIR();
              Changed = true;
            } else if (IsAdd && HasC1 && ARMEmitter::IsImmAddSub(C1 & Mask)) {
              Ref OrigSrc2 = CurrentIR.GetNode(IROp->Args[1]);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref Imm = IREmit->_InlineConstant(C1 & Mask);
              ReplaceNodeArg(IREmit, CodeNode, 0, OrigSrc2);
              ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
              CurrentIR = IREmit->ViewIR();
              Changed = true;
            } else if (Op != OP_ADDNZCV && IsExactZeroConst(CurrentIR, IROp->Args[0])) {
              // AddNZCV calls GetReg(Src1); AddWithFlags, SubWithFlags, and SubNZCV call GetZeroableReg(Src1).
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ZeroImm = IREmit->_InlineConstant(0);
              ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
              CurrentIR = IREmit->ViewIR();
              Changed = true;
            }
          }
          if (IROp->Size == OpSize::i32Bit && (Op == OP_ADDWITHFLAGS || Op == OP_SUBWITHFLAGS)) {
            NodeKnownZero[NodeID] |= 0xFFFF'FFFF'0000'0000ULL;
          }
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_ANDWITHFLAGS || Op == OP_TESTNZ) {
        CurNZCV.Valid = false;
        if (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) {
          const unsigned Bits = OpSizeBits(IROp->Size);
          const uint64_t Mask = OpSizeMask(IROp->Size);
          const uint64_t SignBit = 1ULL << (Bits - 1U);
          const bool S1Inline = CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op == OP_INLINECONSTANT;
          const bool S2Inline = CurrentIR.GetOp<IROp_Header>(IROp->Args[1])->Op == OP_INLINECONSTANT;
          uint64_t C1 = 0, C2 = 0;
          const bool HasC1 = TryGetConst(CurrentIR, IROp->Args[0], C1);
          const bool HasC2 = TryGetConst(CurrentIR, IROp->Args[1], C2);

          if (HasC1 && HasC2) {
            const uint64_t Res = (C1 & C2) & Mask;
            CurNZCV.Valid = true;
            CurNZCV.N = (Res & SignBit) != 0;
            CurNZCV.Z = (Res == 0);
            CurNZCV.C = false;
            CurNZCV.V = false;
            if (Op == OP_ANDWITHFLAGS) {
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = Res;
              NodeKnownZero[NodeID] = ~Res;
              NodeKnownOne[NodeID] = Res;
            }
          } else if (((GetKnownZero(CurrentIR, IROp->Args[0]) | GetKnownZero(CurrentIR, IROp->Args[1])) & Mask) == Mask) {
            CurNZCV = {.Valid = true, .N = false, .Z = true, .C = false, .V = false};
            if (Op == OP_ANDWITHFLAGS) {
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = 0;
              NodeKnownZero[NodeID] = ~0ULL;
              NodeKnownOne[NodeID] = 0ULL;
            }
          }

          if (!S1Inline && !S2Inline) {
            if (HasC2 && ARMEmitter::Emitter::IsImmLogical(C2 & Mask, Bits)) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref Imm = IREmit->_InlineConstant(C2 & Mask);
              ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
              CurrentIR = IREmit->ViewIR();
              Changed = true;
            } else if (HasC1 && ARMEmitter::Emitter::IsImmLogical(C1 & Mask, Bits)) {
              Ref OrigSrc2 = CurrentIR.GetNode(IROp->Args[1]);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref Imm = IREmit->_InlineConstant(C1 & Mask);
              ReplaceNodeArg(IREmit, CodeNode, 0, OrigSrc2);
              ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
              CurrentIR = IREmit->ViewIR();
              Changed = true;
            }
          }
          if (IROp->Size == OpSize::i32Bit && Op == OP_ANDWITHFLAGS) {
            NodeKnownZero[NodeID] |= 0xFFFF'FFFF'0000'0000ULL;
          }
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_CONDADDNZCV || Op == OP_CONDSUBNZCV) {
        const bool IsAdd = (Op == OP_CONDADDNZCV);
        const CondClass Cond = IsAdd ? IROp->C<IROp_CondAddNZCV>()->Cond : IROp->C<IROp_CondSubNZCV>()->Cond;
        const uint8_t FalseNZCV = IsAdd ? IROp->C<IROp_CondAddNZCV>()->FalseNZCV : IROp->C<IROp_CondSubNZCV>()->FalseNZCV;
        const unsigned Bits = OpSizeBits(IROp->Size);
        const uint64_t Mask = OpSizeMask(IROp->Size);
        uint64_t C1 = 0, C2 = 0;
        const bool HasC1 = TryGetConst(CurrentIR, IROp->Args[0], C1);
        const bool HasC2 = TryGetConst(CurrentIR, IROp->Args[1], C2);

        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op != OP_INLINECONSTANT && HasC1 && (C1 & Mask) == 0) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroImm = IREmit->_InlineConstant(0);
          ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
          CurrentIR = IREmit->ViewIR();
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          Changed = true;
        }
        if (CurrentIR.GetOp<IROp_Header>(IROp->Args[1])->Op != OP_INLINECONSTANT && HasC2 && (C2 & Mask) <= 31ULL) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref Imm = IREmit->_InlineConstant(C2 & Mask);
          ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
          CurrentIR = IREmit->ViewIR();
          Changed = true;
        }

        bool Taken = false;
        if (EvalKnownNZCVCond(Cond, CurNZCV, Taken)) {
          if (!Taken) {
            CurNZCV = {
              .Valid = true,
              .N = (FalseNZCV & 8U) != 0,
              .Z = (FalseNZCV & 4U) != 0,
              .C = (FalseNZCV & 2U) != 0,
              .V = (FalseNZCV & 1U) != 0,
            };
          } else if (HasC1 && HasC2 && (Bits == 32 || Bits == 64)) {
            const uint64_t M0 = C1 & Mask;
            const uint64_t M1 = C2 & Mask;
            const uint64_t SignBit = 1ULL << (Bits - 1U);
            const uint64_t Res = IsAdd ? ((M0 + M1) & Mask) : ((M0 - M1) & Mask);
            CurNZCV = {
              .Valid = true,
              .N = (Res & SignBit) != 0,
              .Z = (Res == 0),
              .C = IsAdd ? (Res < M0) : (M0 >= M1),
              .V = IsAdd ? (((~(M0 ^ M1) & (M0 ^ Res)) & SignBit) != 0) : ((((M0 ^ M1) & (M0 ^ Res)) & SignBit) != 0),
            };
          } else {
            CurNZCV.Valid = false;
          }
        } else {
          CurNZCV.Valid = false;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_ADC || Op == OP_ADCWITHFLAGS || Op == OP_SBB || Op == OP_SBBWITHFLAGS || Op == OP_SBBNZCV) {
        const bool IsSbb = (Op == OP_SBB || Op == OP_SBBWITHFLAGS || Op == OP_SBBNZCV);
        const bool SetsFlags = (Op != OP_ADC && Op != OP_SBB);
        const uint64_t Mask = OpSizeMask(IROp->Size);
        const unsigned Bits = OpSizeBits(IROp->Size);
        const KnownNZCVState InNZCV = CurNZCV;
        if (SetsFlags) {
          CurNZCV.Valid = false;
        }

        if (!SetsFlags && InNZCV.Valid && (Bits == 32 || Bits == 64)) {
          uint64_t C0 = 0, C1 = 0;
          const bool HasC0 = TryGetConst(CurrentIR, IROp->Args[0], C0);
          const bool HasC1 = TryGetConst(CurrentIR, IROp->Args[1], C1);
          if (HasC0 && HasC1) {
            const uint64_t M0 = C0 & Mask;
            const uint64_t M1 = C1 & Mask;
            const uint64_t Res = IsSbb ? ((M0 - M1 - (InNZCV.C ? 0ULL : 1ULL)) & Mask) : ((M0 + M1 + (InNZCV.C ? 1ULL : 0ULL)) & Mask);
            FoldToConstant(Res);
            CodeIt = NextIt;
            continue;
          }
          if ((!IsSbb && !InNZCV.C) || (IsSbb && InNZCV.C)) {
            IROp->Op = IsSbb ? OP_SUB : OP_ADD;
            Changed = true;
            CodeIt = CurrentIR.at(CodeNode);
            continue;
          }
        }

        for (uint8_t ArgIdx = 0; ArgIdx < 2; ++ArgIdx) {
          uint64_t CVal = 0;
          if (CurrentIR.GetOp<IROp_Header>(IROp->Args[ArgIdx])->Op != OP_INLINECONSTANT &&
              TryGetConst(CurrentIR, IROp->Args[ArgIdx], CVal) && (CVal & Mask) == 0) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref ZeroImm = IREmit->_InlineConstant(0);
            ReplaceNodeArg(IREmit, CodeNode, ArgIdx, ZeroImm);
            CurrentIR = IREmit->ViewIR();
            IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
            Changed = true;
          }
        }
        if (IROp->Size == OpSize::i32Bit && Op != OP_SBBNZCV) {
          NodeKnownZero[NodeID] = 0xFFFF'FFFF'0000'0000ULL;
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_ADCZERO) {
        // AdcZero emits cinc(Dst, Src1, CC_CC): adds 1 when C == 0, adds 0 when C == 1.
        if (CurNZCV.Valid && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
          const uint64_t Mask = OpSizeMask(IROp->Size);
          uint64_t C0 = 0;
          if (TryGetConst(CurrentIR, IROp->Args[0], C0)) {
            const uint64_t Res = ((C0 & Mask) + (CurNZCV.C ? 0ULL : 1ULL)) & Mask;
            FoldToConstant(Res);
            CodeIt = NextIt;
            continue;
          }
          if (CurNZCV.C && SafeReplacePreservingWidth(IROp->Size, IROp->Args[0])) {
            FoldToExisting(CurrentIR.GetNode(IROp->Args[0]));
            CodeIt = NextIt;
            continue;
          }
          if (!CurNZCV.C && CodeNode->GetUses() > 0 && CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op != OP_INLINECONSTANT) {
            const OpSize OpSz = IROp->Size;
            Ref SrcNode = CurrentIR.GetNode(IROp->Args[0]);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref OneImm = IREmit->_InlineConstant(1);
            Ref AddNode = IREmit->_Add(OpSz, SrcNode, OneImm);
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, AddNode, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(AddNode);
            continue;
          }
        }
        if (IROp->Size == OpSize::i32Bit) {
          NodeKnownZero[NodeID] = 0xFFFF'FFFF'0000'0000ULL;
        }
        CodeIt = NextIt;
        continue;
      }

      if (!OpPreservesKnownNZCV(IROp, APFLG)) {
        CurNZCV.Valid = false;
      }

      // -----------------------------------------------------------------------
      // 7. Pure Scalar & Vector Constant Folding, Algebraic Identities & CSE
      // -----------------------------------------------------------------------
      bool HandledFold = false;

      // 7a. Select / NZCVSelect folding & {0, 1, AllOnes} inline canonicalization
      const auto TryInlineSelectArm = [&](uint8_t ArmArgIdx, uint8_t OtherArgIdx, OpSize SelSize) {
        if (SelSize != OpSize::i32Bit && SelSize != OpSize::i64Bit) {
          return;
        }
        const uint64_t AllOnes = OpSizeMask(SelSize);
        const auto IsSpecial = [AllOnes](uint64_t V) {
          return V == 0 || V == 1 || V == AllOnes;
        };
        const auto* ArmH = CurrentIR.GetOp<IROp_Header>(IROp->Args[ArmArgIdx]);
        if (ArmH->Op == OP_INLINECONSTANT) {
          return;
        }
        const auto* OtherH = CurrentIR.GetOp<IROp_Header>(IROp->Args[OtherArgIdx]);
        if (OtherH->Op == OP_INLINECONSTANT) {
          const uint64_t OtherV = OtherH->C<IROp_InlineConstant>()->Constant & AllOnes;
          if (!IsSpecial(OtherV)) {
            return;
          }
        }
        uint64_t ArmV = 0;
        if (TryGetConst(CurrentIR, IROp->Args[ArmArgIdx], ArmV)) {
          const uint64_t M = ArmV & AllOnes;
          if (IsSpecial(M)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref Imm = IREmit->_InlineConstant(M);
            ReplaceNodeArg(IREmit, CodeNode, ArmArgIdx, Imm);
            CurrentIR = IREmit->ViewIR();
            Changed = true;
          }
        }
      };

      if (Op == OP_SELECT) {
        const auto* Sel = IROp->C<IROp_Select>();
        if (Sel->TrueVal == Sel->FalseVal && SafeReplacePreservingWidth(IROp->Size, Sel->TrueVal)) {
          FoldToExisting(CurrentIR.GetNode(Sel->TrueVal));
          HandledFold = true;
        } else {
          bool HaveCondRes = false;
          bool CondRes = false;
          uint64_t C1 = 0, C2 = 0;
          const bool HasC1 = TryGetConst(CurrentIR, Sel->Cmp1, C1);
          const bool HasC2 = TryGetConst(CurrentIR, Sel->Cmp2, C2);
          if (HasC1 && HasC2) {
            HaveCondRes = EvalConstCond(Sel->Cond, C1, C2, Sel->CompareSize, CondRes);
          } else if (Sel->Cmp1 == Sel->Cmp2) {
            const auto C1Class = IREmit->WalkFindRegClass(Sel->Cmp1);
            if (C1Class == RegClass::GPR || C1Class == RegClass::GPRFixed) {
              HaveCondRes = EvalConstCond(Sel->Cond, 0, 0, Sel->CompareSize, CondRes);
            }
          } else if (HasC2 && (Sel->CompareSize == OpSize::i32Bit || Sel->CompareSize == OpSize::i64Bit)) {
            const uint64_t CmpMask = OpSizeMask(Sel->CompareSize);
            if ((C2 & CmpMask) == 0) {
              const auto C1Class = IREmit->WalkFindRegClass(Sel->Cmp1);
              if (C1Class == RegClass::GPR || C1Class == RegClass::GPRFixed) {
                const uint64_t KZ1 = GetKnownZero(CurrentIR, Sel->Cmp1);
                const uint64_t KO1 = GetKnownOne(CurrentIR, Sel->Cmp1);
                const uint64_t SignBit = 1ULL << (OpSizeBits(Sel->CompareSize) - 1U);
                switch (Sel->Cond) {
                case CondClass::EQ:
                case CondClass::ULE:
                  if ((KZ1 & CmpMask) == CmpMask) {
                    CondRes = true;
                    HaveCondRes = true;
                  } else if ((KO1 & CmpMask) != 0) {
                    CondRes = false;
                    HaveCondRes = true;
                  }
                  break;
                case CondClass::NEQ:
                case CondClass::UGT:
                  if ((KZ1 & CmpMask) == CmpMask) {
                    CondRes = false;
                    HaveCondRes = true;
                  } else if ((KO1 & CmpMask) != 0) {
                    CondRes = true;
                    HaveCondRes = true;
                  }
                  break;
                case CondClass::SLT:
                  if ((KO1 & SignBit) != 0) {
                    CondRes = true;
                    HaveCondRes = true;
                  } else if ((KZ1 & SignBit) != 0) {
                    CondRes = false;
                    HaveCondRes = true;
                  }
                  break;
                case CondClass::SGE:
                  if ((KZ1 & SignBit) != 0) {
                    CondRes = true;
                    HaveCondRes = true;
                  } else if ((KO1 & SignBit) != 0) {
                    CondRes = false;
                    HaveCondRes = true;
                  }
                  break;
                case CondClass::UGE:
                  CondRes = true;
                  HaveCondRes = true;
                  break;
                case CondClass::ULT:
                  CondRes = false;
                  HaveCondRes = true;
                  break;
                default: break;
                }
              }
            }
          }

          if (HaveCondRes) {
            OrderedNodeWrapper Chosen = CondRes ? Sel->TrueVal : Sel->FalseVal;
            uint64_t ChosenConst = 0;
            if (TryGetConst(CurrentIR, Chosen, ChosenConst)) {
              FoldToConstant(ChosenConst & OpSizeMask(IROp->Size));
              HandledFold = true;
            } else if (SafeReplacePreservingWidth(IROp->Size, Chosen)) {
              FoldToExisting(CurrentIR.GetNode(Chosen));
              HandledFold = true;
            }
          }
        }
        if (!HandledFold) {
          // Canonicalize Select Cmp2 to InlineConstant when GPR compare fits AddSub immediate.
          const auto* CurSel = IROp->C<IROp_Select>();
          if ((CurSel->CompareSize == OpSize::i32Bit || CurSel->CompareSize == OpSize::i64Bit) &&
              CurrentIR.GetOp<IROp_Header>(CurSel->Cmp1)->Op != OP_INLINECONSTANT &&
              CurrentIR.GetOp<IROp_Header>(CurSel->Cmp2)->Op != OP_INLINECONSTANT) {
            uint64_t C2 = 0;
            const uint64_t CmpMask = OpSizeMask(CurSel->CompareSize);
            if (TryGetConst(CurrentIR, CurSel->Cmp2, C2) && ARMEmitter::IsImmAddSub(C2 & CmpMask)) {
              // Ensure Cmp1 is GPR (not FPR float compare).
              const auto C1Class = IREmit->WalkFindRegClass(CurSel->Cmp1);
              if (C1Class == RegClass::GPR || C1Class == RegClass::GPRFixed) {
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref Imm = IREmit->_InlineConstant(C2 & CmpMask);
                ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                CurrentIR = IREmit->ViewIR();
                IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                Changed = true;
              }
            }
          }
          TryInlineSelectArm(2, 3, IROp->Size);
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          TryInlineSelectArm(3, 2, IROp->Size);
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          const auto* FinalSel = IROp->C<IROp_Select>();
          NodeKnownZero[NodeID] = (GetKnownZero(CurrentIR, FinalSel->TrueVal) & GetKnownZero(CurrentIR, FinalSel->FalseVal)) |
                                  (IROp->Size == OpSize::i32Bit ? 0xFFFF'FFFF'0000'0000ULL : 0ULL);
          NodeKnownOne[NodeID] =
            (GetKnownOne(CurrentIR, FinalSel->TrueVal) & GetKnownOne(CurrentIR, FinalSel->FalseVal)) & OpSizeMask(IROp->Size);
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_NZCVSELECT) {
        const auto* Sel = IROp->C<IROp_NZCVSelect>();
        bool KnownCond = false;
        if (Sel->TrueVal == Sel->FalseVal && SafeReplacePreservingWidth(IROp->Size, Sel->TrueVal)) {
          FoldToExisting(CurrentIR.GetNode(Sel->TrueVal));
          HandledFold = true;
        } else if (EvalKnownNZCVCond(Sel->Cond, CurNZCV, KnownCond)) {
          OrderedNodeWrapper Chosen = KnownCond ? Sel->TrueVal : Sel->FalseVal;
          uint64_t ChosenConst = 0;
          if (TryGetConst(CurrentIR, Chosen, ChosenConst)) {
            FoldToConstant(ChosenConst & OpSizeMask(IROp->Size));
            HandledFold = true;
          } else if (SafeReplacePreservingWidth(IROp->Size, Chosen)) {
            FoldToExisting(CurrentIR.GetNode(Chosen));
            HandledFold = true;
          }
        }
        if (!HandledFold) {
          TryInlineSelectArm(0, 1, IROp->Size);
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          TryInlineSelectArm(1, 0, IROp->Size);
          IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
          const auto* FinalSel = IROp->C<IROp_NZCVSelect>();
          NodeKnownZero[NodeID] = (GetKnownZero(CurrentIR, FinalSel->TrueVal) & GetKnownZero(CurrentIR, FinalSel->FalseVal)) |
                                  (IROp->Size == OpSize::i32Bit ? 0xFFFF'FFFF'0000'0000ULL : 0ULL);
          NodeKnownOne[NodeID] =
            (GetKnownOne(CurrentIR, FinalSel->TrueVal) & GetKnownOne(CurrentIR, FinalSel->FalseVal)) & OpSizeMask(IROp->Size);
        }
        CodeIt = NextIt;
        continue;
      }

      if (Op == OP_NZCVSELECTINCREMENT) {
        const auto* Sel = IROp->C<IROp_NZCVSelectIncrement>();
        const uint64_t Mask = OpSizeMask(IROp->Size);
        bool KnownCond = false;
        if ((IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) && EvalKnownNZCVCond(Sel->Cond, CurNZCV, KnownCond)) {
          if (KnownCond) {
            uint64_t CTrue = 0;
            if (TryGetConst(CurrentIR, Sel->TrueVal, CTrue)) {
              FoldToConstant(CTrue & Mask);
              HandledFold = true;
            } else if (SafeReplacePreservingWidth(IROp->Size, Sel->TrueVal)) {
              FoldToExisting(CurrentIR.GetNode(Sel->TrueVal));
              HandledFold = true;
            }
          } else {
            uint64_t CFalse = 0;
            if (TryGetConst(CurrentIR, Sel->FalseVal, CFalse)) {
              FoldToConstant((CFalse + 1ULL) & Mask);
              HandledFold = true;
            } else if (CodeNode->GetUses() > 0 && CurrentIR.GetOp<IROp_Header>(Sel->FalseVal)->Op != OP_INLINECONSTANT) {
              const OpSize OpSz = IROp->Size;
              Ref FalseNode = CurrentIR.GetNode(Sel->FalseVal);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref OneImm = IREmit->_InlineConstant(1);
              Ref AddNode = IREmit->_Add(OpSz, FalseNode, OneImm);
              CurrentIR = IREmit->ViewIR();
              ReplaceInBlock(IREmit, CurrentIR, CodeNode, AddNode, BlockEnd);
              if (CodeNode->GetUses() == 0) {
                IREmit->Remove(CodeNode);
              }
              CurrentIR = IREmit->ViewIR();
              Changed = true;
              CodeIt = CurrentIR.at(AddNode);
              continue;
            }
          }
        }
        if (!HandledFold) {
          uint64_t FalseC = 0;
          if (CurrentIR.GetOp<IROp_Header>(Sel->FalseVal)->Op != OP_INLINECONSTANT && TryGetConst(CurrentIR, Sel->FalseVal, FalseC) &&
              (FalseC & Mask) == 0) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref ZeroImm = IREmit->_InlineConstant(0);
            ReplaceNodeArg(IREmit, CodeNode, 1, ZeroImm);
            CurrentIR = IREmit->ViewIR();
            Changed = true;
          }
          if (IROp->Size == OpSize::i32Bit) {
            NodeKnownZero[NodeID] = 0xFFFF'FFFF'0000'0000ULL;
          }
        }
        CodeIt = NextIt;
        continue;
      }

      // 7b. Vector zero/self identities
      if (Op == OP_VAND || Op == OP_VOR || Op == OP_VXOR || Op == OP_VANDN) {
        const OrderedNodeWrapper A = IROp->Args[0];
        const OrderedNodeWrapper BArg = IROp->Args[1];
        Ref Replacement {};
        if (IsZeroVec(CurrentIR, A)) {
          Replacement = CurrentIR.GetNode((Op == OP_VAND || Op == OP_VANDN) ? A : BArg);
        } else if (IsZeroVec(CurrentIR, BArg)) {
          Replacement = CurrentIR.GetNode(Op == OP_VAND ? BArg : A);
        } else if (A == BArg) {
          if (Op == OP_VAND || Op == OP_VOR) {
            Replacement = CurrentIR.GetNode(A);
          } else if (IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Replacement = IREmit->_LoadNamedVectorConstant(IROp->Size, NamedVectorConstant::NAMED_VECTOR_ZERO);
            CurrentIR = IREmit->ViewIR();
            const uint32_t ZID = CurrentIR.GetID(Replacement).Value;
            EnsureNodeCapacity(ZID + 8);
            NodeIsZeroVec[ZID] = 1;
          }
        }
        // Narrow vector writes clear upper lanes, even for an identity operation.
        if (Replacement && CurrentIR.GetOp<IROp_Header>(Replacement)->Size == IROp->Size) {
          FoldToExisting(Replacement);
          CodeIt = NextIt;
          continue;
        }
      }

      auto IsLiveLoadReg = [&](OrderedNodeWrapper W) -> bool {
        if (W.IsInvalid() || W.IsImmediate()) {
          return false;
        }
        const auto* H = CurrentIR.GetOp<IROp_Header>(W);
        if (H->Op == OP_INLINECONSTANT) {
          return false;
        }
        if (H->Op != OP_LOADREGISTER) {
          return true;
        }
        const auto* LR = H->C<IROp_LoadRegister>();
        Ref N = CurrentIR.GetNode(W);
        if (LR->Class == RegClass::GPR) {
          return LR->Reg < MaxSRAGPRs && SameBlockGPRVal[LR->Reg] == N;
        }
        if (LR->Class == RegClass::FPR) {
          return LR->Reg < 32 && SameBlockFPRVal[LR->Reg] == N;
        }
        return false;
      };

      // 7b1. Fold VDupElement(VCastFromGPR(GPR), 0) -> single-insn VDupFromGPR(GPR)
      // Replaces `fmov s/d, w/x; dup v.4s/2d, v.s/d[0]` with `dup v.4s/2d, w/x`
      // whenever CastElemSize >= DupElemSize and GPR is still live at CodeNode.
      if (Op == OP_VDUPELEMENT && IROp->Size == OpSize::i128Bit && CodeNode->GetUses() != 0 &&
          (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit ||
           IROp->ElementSize == OpSize::i64Bit)) {
        const auto* Dup = IROp->C<IROp_VDupElement>();
        if (Dup->Index == 0 && !Dup->Vector.IsInvalid() && !Dup->Vector.IsImmediate()) {
          Ref CastNode = CurrentIR.GetNode(Dup->Vector);
          const auto* CastH = CurrentIR.GetOp<IROp_Header>(CastNode);
          if (CastH->Op == OP_VCASTFROMGPR && CastH->ElementSize >= IROp->ElementSize) {
            const auto* Cast = CastH->C<IROp_VCastFromGPR>();
            if (IsLiveLoadReg(Cast->Src) && (CastNode->GetUses() == 1U || CurrentIR.GetOp<IROp_Header>(Cast->Src)->Op == OP_LOADREGISTER)) {
              Ref SrcNode = CurrentIR.GetNode(Cast->Src);
              const OpSize DupElemSize = IROp->ElementSize;
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref DupGPR = IREmit->_VDupFromGPR(OpSize::i128Bit, DupElemSize, SrcNode);
              CurrentIR = IREmit->ViewIR();
              const uint32_t NewID = CurrentIR.GetID(DupGPR).Value;
              EnsureNodeCapacity(NewID + 8);
              NodeBlockOpIdx[NewID] = CurBlockOpIdxBase + OpIdx;
              FoldToExisting(DupGPR);
              CodeIt = NextIt;
              continue;
            }
          }
        }
      }

      // 7b1b. Fold VExtractToGPR(VExtr(VLo, VHi, Shift), Idx) -> direct VExtractToGPR(Src, NewIdx)
      // Eliminates movi #0 + ext + fmov chains (e.g. PSRLDQ + MOVD/MOVQ/PEXTRW -> single umov/fmov).
      if (Op == OP_VEXTRACTTOGPR && IROp->Size == IROp->ElementSize &&
          (IROp->Size == OpSize::i8Bit || IROp->Size == OpSize::i16Bit || IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
        auto* Ext = IROp->CW<IROp_VExtractToGPR>();
        const uint32_t ExtractBytes = IR::OpSizeToSize(IROp->Size);
        uint32_t CurByteOff = static_cast<uint32_t>(Ext->Index) * ExtractBytes;
        if (CurByteOff + ExtractBytes <= 16U && !Ext->Vector.IsInvalid() && !Ext->Vector.IsImmediate()) {
          OrderedNodeWrapper Cur = Ext->Vector;
          const uint32_t FirstVExtrUses = CurrentIR.GetNode(Cur)->GetUses();
          OrderedNodeWrapper BestSrc {};
          uint32_t BestIdx = 0;
          for (unsigned Depth = 0; Depth < 4; ++Depth) {
            if (Cur.IsInvalid() || Cur.IsImmediate()) {
              break;
            }
            const auto* CH = CurrentIR.GetOp<IROp_Header>(Cur);
            if (CH->Op != OP_VEXTR || (CH->Size != OpSize::i128Bit && CH->Size != OpSize::i64Bit)) {
              break;
            }
            const auto* VEx = CH->C<IROp_VExtr>();
            const uint32_t RegBytes = IR::OpSizeToSize(CH->Size);
            const uint32_t VExElemBytes = IR::OpSizeToSize(CH->ElementSize);
            if (VEx->Index >= RegBytes || CurByteOff + ExtractBytes > RegBytes) {
              break;
            }
            const uint32_t ShiftBytes = static_cast<uint32_t>(VEx->Index) * VExElemBytes;
            if (ShiftBytes >= RegBytes) {
              break;
            }
            const uint32_t NextByteOff = ShiftBytes + CurByteOff;
            OrderedNodeWrapper NextSrc {};
            uint32_t NextOff = 0;
            if (NextByteOff + ExtractBytes <= RegBytes) {
              // VExtr places VectorUpper in low bytes [0, RegBytes) and VectorLower in high bytes [RegBytes, 2*RegBytes).
              NextSrc = VEx->VectorUpper;
              NextOff = NextByteOff;
            } else if (NextByteOff >= RegBytes && NextByteOff + ExtractBytes <= 2U * RegBytes) {
              NextSrc = VEx->VectorLower;
              NextOff = NextByteOff - RegBytes;
            } else {
              break;
            }
            Cur = NextSrc;
            CurByteOff = NextOff;
            if (CurByteOff % ExtractBytes == 0 && CurByteOff + ExtractBytes <= 16U && IsLiveLoadReg(Cur)) {
              const auto* SrcH = CurrentIR.GetOp<IROp_Header>(Cur);
              const uint32_t SrcNID = Cur.ID().Value;
              const uint32_t CurOpNum = CurBlockOpIdxBase + OpIdx;
              const bool SrcClose = (FirstVExtrUses == 1U) || (SrcH->Op == OP_LOADREGISTER) ||
                                    (SrcNID < NodeBlockOpIdx.size() && NodeBlockOpIdx[SrcNID] >= CurBlockOpIdxBase &&
                                     NodeBlockOpIdx[SrcNID] <= CurOpNum && (CurOpNum - NodeBlockOpIdx[SrcNID]) <= 16U);
              if (SrcClose) {
                BestSrc = Cur;
                BestIdx = CurByteOff / ExtractBytes;
              }
            }
          }
          if (!BestSrc.IsInvalid()) {
            ReplaceNodeArg(IREmit, CodeNode, IROp_VExtractToGPR::Vector_Index, CurrentIR.GetNode(BestSrc));
            Ext->Index = static_cast<uint8_t>(BestIdx);
            Changed = true;
          }
        }
      }

      // 7b2. 16-bit Rev / CLZ / CTZ folding & KnownZero propagation
      if (IROp->Size == OpSize::i16Bit && (Op == OP_REV || Op == OP_COUNTLEADINGZEROES || Op == OP_FINDTRAILINGZEROES)) {
        uint64_t V = 0;
        if (TryGetConst(CurrentIR, IROp->Args[0], V)) {
          uint64_t Res = 0;
          if (Op == OP_REV) {
            const uint32_t W = static_cast<uint32_t>(V);
            Res = static_cast<uint64_t>(((W & 0x00FF00FFU) << 8) | ((W & 0xFF00FF00U) >> 8));
          } else if (Op == OP_COUNTLEADINGZEROES) {
            const uint32_t V16 = static_cast<uint32_t>(V & 0xFFFFU);
            Res = (V16 == 0) ? 16ULL : static_cast<uint64_t>(std::countl_zero(V16) - 16);
          } else {
            const uint32_t V16 = static_cast<uint32_t>(V & 0xFFFFU);
            Res = (V16 == 0) ? 16ULL : static_cast<uint64_t>(std::countr_zero(V16));
          }
          FoldToConstant(Res);
          CodeIt = NextIt;
          continue;
        }
        if (Op == OP_REV) {
          const auto* Inner = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
          if (Inner->Op == OP_REV && Inner->Size == OpSize::i16Bit && SafeReplacePreservingWidth(OpSize::i32Bit, Inner->Args[0])) {
            FoldToExisting(CurrentIR.GetNode(Inner->Args[0]));
            CodeIt = NextIt;
            continue;
          }
          NodeKnownZero[NodeID] = 0xFFFF'FFFF'0000'0000ULL;
        } else {
          NodeKnownZero[NodeID] = ~0x1FULL;
        }
      }

      // 7c. Pure scalar integer ALU, Shift, Bitfield folding (i32Bit / i64Bit)
      if (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) {
        const unsigned Bits = OpSizeBits(IROp->Size);
        const uint64_t Mask = OpSizeMask(IROp->Size);
        const uint64_t UpperZero = ~Mask;

        const auto FinishKnownBits = [&](uint64_t KZ, uint64_t KO) {
          KZ |= UpperZero;
          KO &= (Mask & ~KZ);
          NodeKnownZero[NodeID] = KZ;
          NodeKnownOne[NodeID] = KO;
          if (((KZ | KO) & Mask) == Mask) {
            const uint64_t Res = KO & Mask;
            if (IsSingleInsnARM64Const(Res, Bits)) {
              FoldToConstant(Res);
              HandledFold = true;
            } else {
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = Res;
            }
          }
        };

        // Conditional Neg folding under known NZCV.
        if (Op == OP_NEG && IROp->C<IROp_Neg>()->Cond != CondClass::AL) {
          bool Taken = false;
          if (EvalKnownNZCVCond(IROp->C<IROp_Neg>()->Cond, CurNZCV, Taken)) {
            if (Taken) {
              IROp->CW<IROp_Neg>()->Cond = CondClass::AL;
              Changed = true;
            } else {
              uint64_t V = 0;
              if (TryGetConst(CurrentIR, IROp->Args[0], V)) {
                FoldToConstant(V & Mask);
                HandledFold = true;
              } else if (SafeReplacePreservingWidth(IROp->Size, IROp->Args[0])) {
                FoldToExisting(CurrentIR.GetNode(IROp->Args[0]));
                HandledFold = true;
              } else {
                NodeKnownZero[NodeID] = UpperZero;
              }
            }
          } else {
            NodeKnownZero[NodeID] = UpperZero;
          }
        }

        // Unary constant folds & involutions
        if (!HandledFold &&
            (Op == OP_NOT || (Op == OP_NEG && IROp->C<IROp_Neg>()->Cond == CondClass::AL) || Op == OP_REV || Op == OP_RBIT ||
             Op == OP_COUNTLEADINGZEROES || Op == OP_FINDTRAILINGZEROES || Op == OP_POPCOUNT || Op == OP_FINDLSB || Op == OP_FINDMSB)) {
          uint64_t V = 0;
          if (TryGetConst(CurrentIR, IROp->Args[0], V)) {
            const uint64_t MV = V & Mask;
            uint64_t Res = 0;
            bool Ok = true;
            switch (Op) {
            case OP_NOT: Res = (~MV) & Mask; break;
            case OP_NEG: Res = (0ULL - MV) & Mask; break;
            case OP_REV:
              Res = (Bits == 32) ? static_cast<uint64_t>(__builtin_bswap32(static_cast<uint32_t>(MV))) : __builtin_bswap64(MV);
              break;
            case OP_RBIT: Res = ReverseBits(MV, Bits); break;
            case OP_COUNTLEADINGZEROES:
              Res = (MV == 0) ? static_cast<uint64_t>(Bits) : static_cast<uint64_t>(std::countl_zero(MV) - (64U - Bits));
              break;
            case OP_FINDTRAILINGZEROES: Res = (MV == 0) ? static_cast<uint64_t>(Bits) : static_cast<uint64_t>(std::countr_zero(MV)); break;
            case OP_POPCOUNT: Res = static_cast<uint64_t>(std::popcount(MV)); break;
            case OP_FINDLSB:
              if (MV != 0) {
                Res = static_cast<uint64_t>(std::countr_zero(MV));
              } else {
                Ok = false;
              }
              break;
            case OP_FINDMSB:
              if (MV != 0) {
                Res = static_cast<uint64_t>((Bits - 1U) - (std::countl_zero(MV) - (64U - Bits)));
              } else {
                Ok = false;
              }
              break;
            default: Ok = false; break;
            }
            if (Ok) {
              FoldToConstant(Res);
              HandledFold = true;
            }
          } else if (Op == OP_NOT || Op == OP_NEG || Op == OP_REV || Op == OP_RBIT) {
            const auto* Inner = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
            if (Inner->Op == Op && Inner->Size == IROp->Size && (Op != OP_NEG || Inner->C<IROp_Neg>()->Cond == CondClass::AL) &&
                SafeReplacePreservingWidth(IROp->Size, Inner->Args[0])) {
              FoldToExisting(CurrentIR.GetNode(Inner->Args[0]));
              HandledFold = true;
            }
          }
          if (!HandledFold) {
            if (Op == OP_NOT) {
              FinishKnownBits(GetKnownOne(CurrentIR, IROp->Args[0]), GetKnownZero(CurrentIR, IROp->Args[0]));
            } else if (Op == OP_COUNTLEADINGZEROES || Op == OP_FINDTRAILINGZEROES || Op == OP_POPCOUNT || Op == OP_FINDLSB || Op == OP_FINDMSB) {
              NodeKnownZero[NodeID] = ~0x7FULL;
            } else {
              NodeKnownZero[NodeID] = UpperZero;
            }
          }
        } else if (!HandledFold && (Op == OP_UMULL || Op == OP_SMULL || Op == OP_MULH || Op == OP_UMULH)) {
          const OrderedNodeWrapper A0 = IROp->Args[0];
          const OrderedNodeWrapper A1 = IROp->Args[1];
          const uint64_t InMask = (Op == OP_UMULL || Op == OP_SMULL) ? 0xFFFF'FFFFULL : Mask;
          uint64_t C0 = 0, C1 = 0;
          const bool HasC0 = TryGetConst(CurrentIR, A0, C0);
          const bool HasC1 = TryGetConst(CurrentIR, A1, C1);
          if (HasC0 && HasC1) {
            uint64_t Res = 0;
            if (Op == OP_UMULL) {
              Res = static_cast<uint64_t>(static_cast<uint32_t>(C0)) * static_cast<uint64_t>(static_cast<uint32_t>(C1));
            } else if (Op == OP_SMULL) {
              Res = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(C0)) * static_cast<int64_t>(static_cast<int32_t>(C1)));
            } else if (Op == OP_UMULH) {
              if (Bits == 32) {
                Res = (static_cast<uint64_t>(static_cast<uint32_t>(C0)) * static_cast<uint64_t>(static_cast<uint32_t>(C1))) >> 32;
              } else {
                Res = static_cast<uint64_t>((static_cast<unsigned __int128>(C0) * static_cast<unsigned __int128>(C1)) >> 64);
              }
            } else {
              if (Bits == 32) {
                const int64_t P = static_cast<int64_t>(static_cast<int32_t>(C0)) * static_cast<int64_t>(static_cast<int32_t>(C1));
                Res = (static_cast<uint64_t>(P) >> 32) & 0xFFFF'FFFFULL;
              } else {
                const __int128 P = static_cast<__int128>(static_cast<int64_t>(C0)) * static_cast<__int128>(static_cast<int64_t>(C1));
                Res = static_cast<uint64_t>(static_cast<unsigned __int128>(P) >> 64);
              }
            }
            const bool BothLiteral = IsLiteralConstOp(CurrentIR, A0) && IsLiteralConstOp(CurrentIR, A1);
            if (BothLiteral || IsSingleInsnARM64Const(Res, Bits)) {
              FoldToConstant(Res);
            } else {
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = Res;
              NodeKnownZero[NodeID] = ~Res;
              NodeKnownOne[NodeID] = Res;
            }
            HandledFold = true;
          } else if ((HasC0 && (C0 & InMask) == 0) || (HasC1 && (C1 & InMask) == 0)) {
            FoldToConstant(0);
            HandledFold = true;
          } else if (Op == OP_UMULH && ((HasC0 && (C0 & Mask) == 1) || (HasC1 && (C1 & Mask) == 1))) {
            FoldToConstant(0);
            HandledFold = true;
          } else if (CodeNode->GetUses() > 0 && ((HasC0 && (C0 & InMask) == 1) || (HasC1 && (C1 & InMask) == 1))) {
            const OrderedNodeWrapper OtherWrap = (HasC0 && (C0 & InMask) == 1) ? A1 : A0;
            if (CurrentIR.GetOp<IROp_Header>(OtherWrap)->Op != OP_INLINECONSTANT) {
              if (Op == OP_UMULL) {
                if (IsKnownZeroExtended32(CurrentIR, OtherWrap) && SafeReplacePreservingWidth(OpSize::i64Bit, OtherWrap)) {
                  FoldToExisting(CurrentIR.GetNode(OtherWrap));
                  HandledFold = true;
                } else {
                  Ref OtherNode = CurrentIR.GetNode(OtherWrap);
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref BfeNode = IREmit->_Bfe(OpSize::i64Bit, 32, 0, OtherNode);
                  CurrentIR = IREmit->ViewIR();
                  ReplaceInBlock(IREmit, CurrentIR, CodeNode, BfeNode, BlockEnd);
                  if (CodeNode->GetUses() == 0) {
                    IREmit->Remove(CodeNode);
                  }
                  CurrentIR = IREmit->ViewIR();
                  Changed = true;
                  CodeIt = CurrentIR.at(BfeNode);
                  continue;
                }
              } else if (Op == OP_SMULL) {
                Ref OtherNode = CurrentIR.GetNode(OtherWrap);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref SbfeNode = IREmit->_Sbfe(OpSize::i64Bit, 32, 0, OtherNode);
                CurrentIR = IREmit->ViewIR();
                ReplaceInBlock(IREmit, CurrentIR, CodeNode, SbfeNode, BlockEnd);
                if (CodeNode->GetUses() == 0) {
                  IREmit->Remove(CodeNode);
                }
                CurrentIR = IREmit->ViewIR();
                Changed = true;
                CodeIt = CurrentIR.at(SbfeNode);
                continue;
              } else if (Op == OP_MULH) {
                const OpSize OpSz = IROp->Size;
                Ref OtherNode = CurrentIR.GetNode(OtherWrap);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref ShImm = IREmit->_InlineConstant(Bits - 1U);
                Ref AshrNode = IREmit->_Ashr(OpSz, OtherNode, ShImm);
                CurrentIR = IREmit->ViewIR();
                ReplaceInBlock(IREmit, CurrentIR, CodeNode, AshrNode, BlockEnd);
                if (CodeNode->GetUses() == 0) {
                  IREmit->Remove(CodeNode);
                }
                CurrentIR = IREmit->ViewIR();
                Changed = true;
                CodeIt = CurrentIR.at(AshrNode);
                continue;
              }
            }
          }
          if (!HandledFold) {
            NodeKnownZero[NodeID] = UpperZero;
          }
        } else if (!HandledFold && (Op == OP_ADDSHIFT || Op == OP_SUBSHIFT || Op == OP_ANDSHIFT || Op == OP_XORSHIFT ||
                                    Op == OP_XORNSHIFT || Op == OP_ORLSHL || Op == OP_ORLSHR || Op == OP_ORNROR)) {
          ShiftType ShType = ShiftType::LSL;
          uint8_t ShAmt = 0;
          switch (Op) {
          case OP_ADDSHIFT:
            ShType = IROp->C<IROp_AddShift>()->Shift;
            ShAmt = IROp->C<IROp_AddShift>()->ShiftAmount;
            break;
          case OP_SUBSHIFT:
            ShType = IROp->C<IROp_SubShift>()->Shift;
            ShAmt = IROp->C<IROp_SubShift>()->ShiftAmount;
            break;
          case OP_ANDSHIFT:
            ShType = IROp->C<IROp_AndShift>()->Shift;
            ShAmt = IROp->C<IROp_AndShift>()->ShiftAmount;
            break;
          case OP_XORSHIFT:
            ShType = IROp->C<IROp_XorShift>()->Shift;
            ShAmt = IROp->C<IROp_XorShift>()->ShiftAmount;
            break;
          case OP_XORNSHIFT:
            ShType = IROp->C<IROp_XornShift>()->Shift;
            ShAmt = IROp->C<IROp_XornShift>()->ShiftAmount;
            break;
          case OP_ORLSHL:
            ShType = ShiftType::LSL;
            ShAmt = IROp->C<IROp_Orlshl>()->BitShift;
            break;
          case OP_ORLSHR:
            ShType = ShiftType::LSR;
            ShAmt = IROp->C<IROp_Orlshr>()->BitShift;
            break;
          case OP_ORNROR:
            ShType = ShiftType::ROR;
            ShAmt = IROp->C<IROp_Ornror>()->BitShift;
            break;
          default: break;
          }

          const OrderedNodeWrapper A0 = IROp->Args[0];
          const OrderedNodeWrapper A1 = IROp->Args[1];
          uint64_t C0 = 0, C1 = 0;
          const bool HasC0 = TryGetConst(CurrentIR, A0, C0);
          const bool HasC1 = TryGetConst(CurrentIR, A1, C1);

          auto ReplaceAndRevisit = [&](Ref NewNode) {
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewNode, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(NewNode);
          };

          if (HasC0 && HasC1) {
            const uint64_t M0 = C0 & Mask;
            const uint64_t Eff = ApplyIRShiftConst(C1, ShType, ShAmt, Bits);
            uint64_t Res = 0;
            switch (Op) {
            case OP_ADDSHIFT: Res = (M0 + Eff) & Mask; break;
            case OP_SUBSHIFT: Res = (M0 - Eff) & Mask; break;
            case OP_ANDSHIFT: Res = (M0 & Eff) & Mask; break;
            case OP_XORSHIFT: Res = (M0 ^ Eff) & Mask; break;
            case OP_XORNSHIFT: Res = (M0 ^ (~Eff)) & Mask; break;
            case OP_ORLSHL:
            case OP_ORLSHR: Res = (M0 | Eff) & Mask; break;
            case OP_ORNROR: Res = (M0 | (~Eff)) & Mask; break;
            default: break;
            }
            const bool BothLiteral = IsLiteralConstOp(CurrentIR, A0) && IsLiteralConstOp(CurrentIR, A1);
            if (BothLiteral || IsSingleInsnARM64Const(Res, Bits)) {
              FoldToConstant(Res);
            } else {
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = Res;
              NodeKnownZero[NodeID] = ~Res;
              NodeKnownOne[NodeID] = Res;
            }
            HandledFold = true;
          } else if (HasC1) {
            const uint64_t Eff = ApplyIRShiftConst(C1, ShType, ShAmt, Bits);
            const uint64_t InvEff = (~Eff) & Mask;
            const bool A0NotInline = CurrentIR.GetOp<IROp_Header>(A0)->Op != OP_INLINECONSTANT;
            const OpSize OpSz = IROp->Size;
            if (Op == OP_ADDSHIFT || Op == OP_SUBSHIFT) {
              if (Eff == 0 && SafeReplacePreservingWidth(OpSz, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if (CodeNode->GetUses() > 0 && A0NotInline) {
                const uint64_t SignedEff = (Op == OP_ADDSHIFT) ? Eff : ((0ULL - Eff) & Mask);
                const uint64_t NegEff = (0ULL - SignedEff) & Mask;
                if (ARMEmitter::IsImmAddSub(SignedEff)) {
                  Ref Base = CurrentIR.GetNode(A0);
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref Imm = IREmit->_InlineConstant(SignedEff);
                  ReplaceAndRevisit(IREmit->_Add(OpSz, Base, Imm));
                  continue;
                }
                if (NegEff != 0 && ARMEmitter::IsImmAddSub(NegEff)) {
                  Ref Base = CurrentIR.GetNode(A0);
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref Imm = IREmit->_InlineConstant(NegEff);
                  ReplaceAndRevisit(IREmit->_Sub(OpSz, Base, Imm));
                  continue;
                }
              }
            } else if (Op == OP_ANDSHIFT) {
              if (Eff == 0) {
                FoldToConstant(0);
                HandledFold = true;
              } else if (Eff == Mask && SafeReplacePreservingWidth(OpSz, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if (CodeNode->GetUses() > 0 && A0NotInline && ARMEmitter::Emitter::IsImmLogical(Eff, Bits)) {
                Ref Base = CurrentIR.GetNode(A0);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref Imm = IREmit->_InlineConstant(Eff);
                ReplaceAndRevisit(IREmit->_And(OpSz, Base, Imm));
                continue;
              }
            } else if (Op == OP_XORSHIFT || Op == OP_XORNSHIFT) {
              const uint64_t XorVal = (Op == OP_XORNSHIFT) ? InvEff : Eff;
              if (XorVal == 0 && SafeReplacePreservingWidth(OpSz, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if (XorVal == Mask && CodeNode->GetUses() > 0 && A0NotInline) {
                Ref Base = CurrentIR.GetNode(A0);
                IREmit->SetWriteCursorBefore(CodeNode);
                ReplaceAndRevisit(IREmit->_Not(OpSz, Base));
                continue;
              } else if (CodeNode->GetUses() > 0 && A0NotInline && ARMEmitter::Emitter::IsImmLogical(XorVal, Bits)) {
                Ref Base = CurrentIR.GetNode(A0);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref Imm = IREmit->_InlineConstant(XorVal);
                ReplaceAndRevisit(IREmit->_Xor(OpSz, Base, Imm));
                continue;
              }
            } else {
              // OP_ORLSHL, OP_ORLSHR, OP_ORNROR
              const uint64_t OrVal = (Op == OP_ORNROR) ? InvEff : Eff;
              if (OrVal == 0 && SafeReplacePreservingWidth(OpSz, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if (OrVal == Mask) {
                FoldToConstant(Mask);
                HandledFold = true;
              } else if (CodeNode->GetUses() > 0 && A0NotInline && ARMEmitter::Emitter::IsImmLogical(OrVal, Bits)) {
                Ref Base = CurrentIR.GetNode(A0);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref Imm = IREmit->_InlineConstant(OrVal);
                ReplaceAndRevisit(IREmit->_Or(OpSz, Base, Imm));
                continue;
              }
            }
          } else if (HasC0) {
            const uint64_t M0 = C0 & Mask;
            const OpSize OpSz = IROp->Size;
            const unsigned EffSh = static_cast<unsigned>(ShAmt) & (Bits - 1U);
            if (Op == OP_ANDSHIFT && M0 == 0) {
              FoldToConstant(0);
              HandledFold = true;
            } else if ((Op == OP_ORLSHL || Op == OP_ORLSHR || Op == OP_ORNROR) && M0 == Mask) {
              FoldToConstant(Mask);
              HandledFold = true;
            } else if (((Op == OP_ADDSHIFT || Op == OP_XORSHIFT || Op == OP_ORLSHL || Op == OP_ORLSHR) && M0 == 0) ||
                       (Op == OP_ANDSHIFT && M0 == Mask)) {
              if (EffSh == 0 && SafeReplacePreservingWidth(OpSz, A1)) {
                FoldToExisting(CurrentIR.GetNode(A1));
                HandledFold = true;
              } else if (EffSh != 0 && CodeNode->GetUses() > 0 && CurrentIR.GetOp<IROp_Header>(A1)->Op != OP_INLINECONSTANT) {
                Ref Rhs = CurrentIR.GetNode(A1);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref ShImm = IREmit->_InlineConstant(EffSh);
                Ref ShNode {};
                if (ShType == ShiftType::LSL) {
                  ShNode = IREmit->_Lshl(OpSz, Rhs, ShImm);
                } else if (ShType == ShiftType::LSR) {
                  ShNode = IREmit->_Lshr(OpSz, Rhs, ShImm);
                } else if (ShType == ShiftType::ASR) {
                  ShNode = IREmit->_Ashr(OpSz, Rhs, ShImm);
                } else {
                  ShNode = IREmit->_Ror(OpSz, Rhs, ShImm);
                }
                ReplaceAndRevisit(ShNode);
                continue;
              }
            }
          }

          if (!HandledFold) {
            if (Op == OP_ADDSHIFT || Op == OP_SUBSHIFT) {
              NodeKnownZero[NodeID] = UpperZero;
            } else {
              const uint64_t KZ0 = GetKnownZero(CurrentIR, A0);
              const uint64_t KO0 = GetKnownOne(CurrentIR, A0);
              uint64_t KZ1 = 0, KO1 = 0;
              ShiftKnownBits(GetKnownZero(CurrentIR, A1), GetKnownOne(CurrentIR, A1), ShType, ShAmt, Bits, KZ1, KO1);
              uint64_t ResKZ = UpperZero;
              uint64_t ResKO = 0ULL;
              switch (Op) {
              case OP_ANDSHIFT:
                ResKZ = KZ0 | KZ1;
                ResKO = KO0 & KO1;
                break;
              case OP_XORSHIFT:
                ResKZ = (KZ0 & KZ1) | (KO0 & KO1);
                ResKO = (KZ0 & KO1) | (KO0 & KZ1);
                break;
              case OP_XORNSHIFT:
                ResKZ = (KZ0 & KO1) | (KO0 & KZ1);
                ResKO = (KZ0 & KZ1) | (KO0 & KO1);
                break;
              case OP_ORLSHL:
              case OP_ORLSHR:
                ResKZ = KZ0 & KZ1;
                ResKO = KO0 | KO1;
                break;
              case OP_ORNROR:
                ResKZ = KZ0 & KO1;
                ResKO = KO0 | KZ1;
                break;
              default: break;
              }
              FinishKnownBits(ResKZ, ResKO);
            }
          }
        } else if (!HandledFold && Op == OP_BFE) {
          const auto* Bfe = IROp->C<IROp_Bfe>();
          uint64_t V = 0;
          if (TryGetConst(CurrentIR, Bfe->Src, V)) {
            const uint64_t Res = ((V & Mask) >> Bfe->lsb) & LowBitsMask(Bfe->Width);
            FoldToConstant(Res & Mask);
            HandledFold = true;
          } else {
            const uint64_t SrcKZ = GetKnownZero(CurrentIR, Bfe->Src);
            const uint64_t WMask = LowBitsMask(Bfe->Width);
            // Preserve intentional full-width Bfe(Bits, 0, LoadRegister) SRA live-range split copies (e.g. CMPXCHG).
            const bool IsSRACopyIdiom = (Bfe->Width == Bits && CurrentIR.GetOp<IROp_Header>(Bfe->Src)->Op == OP_LOADREGISTER);
            if (!Blocks[BlockID].PreserveBranchSpacing && !IsSRACopyIdiom && Bfe->lsb == 0 && ((~SrcKZ & ~WMask) == 0) &&
                SafeReplacePreservingWidth(IROp->Size, Bfe->Src)) {
              // All bits above Width are already proven zero.
              FoldToExisting(CurrentIR.GetNode(Bfe->Src));
              HandledFold = true;
            } else {
              // Compose Bfe(Bfe/Lshr/Lshl(x, ...), lsb, w).
              const auto* SrcOp = CurrentIR.GetOp<IROp_Header>(Bfe->Src);
              if (SrcOp->Op == OP_BFE && SrcOp->Size >= IROp->Size) {
                const auto* Inner = SrcOp->C<IROp_Bfe>();
                if (static_cast<uint32_t>(Bfe->lsb) + Bfe->Width <= Inner->Width &&
                    static_cast<uint32_t>(Inner->lsb) + Bfe->lsb + Bfe->Width <= Bits) {
                  auto* MutBfe = IROp->CW<IROp_Bfe>();
                  MutBfe->lsb = static_cast<uint8_t>(Inner->lsb + Bfe->lsb);
                  ReplaceNodeArg(IREmit, CodeNode, 0, CurrentIR.GetNode(Inner->Src));
                  CurrentIR = IREmit->ViewIR();
                  Changed = true;
                }
              } else if (SrcOp->Op == OP_LSHR && SrcOp->Size == IROp->Size && CurrentIR.GetOp<IROp_Header>(SrcOp->Args[0])->Op != OP_INLINECONSTANT) {
                // A register shift accepts inline zero as Src1, but Bfe requires a register.
                uint64_t ShiftAmt = 0;
                if (TryGetConst(CurrentIR, SrcOp->Args[1], ShiftAmt)) {
                  const uint32_t S = static_cast<uint32_t>(ShiftAmt & (Bits - 1U));
                  if (S + Bfe->lsb + Bfe->Width <= Bits) {
                    auto* MutBfe = IROp->CW<IROp_Bfe>();
                    MutBfe->lsb = static_cast<uint8_t>(S + Bfe->lsb);
                    ReplaceNodeArg(IREmit, CodeNode, 0, CurrentIR.GetNode(SrcOp->Args[0]));
                    CurrentIR = IREmit->ViewIR();
                    Changed = true;
                  }
                }
              } else if (SrcOp->Op == OP_LSHL && SrcOp->Size == IROp->Size) {
                uint64_t ShiftAmt = 0;
                if (TryGetConst(CurrentIR, SrcOp->Args[1], ShiftAmt)) {
                  const uint32_t S = static_cast<uint32_t>(ShiftAmt & (Bits - 1U));
                  if (static_cast<uint32_t>(Bfe->lsb) + Bfe->Width <= S) {
                    FoldToConstant(0);
                    HandledFold = true;
                  } else if (Bfe->lsb >= S && CurrentIR.GetOp<IROp_Header>(SrcOp->Args[0])->Op != OP_INLINECONSTANT) {
                    auto* MutBfe = IROp->CW<IROp_Bfe>();
                    MutBfe->lsb = static_cast<uint8_t>(Bfe->lsb - S);
                    ReplaceNodeArg(IREmit, CodeNode, 0, CurrentIR.GetNode(SrcOp->Args[0]));
                    CurrentIR = IREmit->ViewIR();
                    Changed = true;
                  }
                }
              }
              if (!HandledFold) {
                IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                const auto* CurBfe = IROp->C<IROp_Bfe>();
                const uint64_t CurSrcKZ = GetKnownZero(CurrentIR, CurBfe->Src);
                const uint64_t CurSrcKO = GetKnownOne(CurrentIR, CurBfe->Src);
                FinishKnownBits((~WMask) | ((CurSrcKZ >> CurBfe->lsb) & WMask), (CurSrcKO >> CurBfe->lsb) & WMask);
              }
            }
          }
        } else if (!HandledFold && Op == OP_SBFE) {
          const auto* Sbfe = IROp->C<IROp_Sbfe>();
          uint64_t V = 0;
          if (TryGetConst(CurrentIR, Sbfe->Src, V)) {
            const uint64_t Raw = ((V & Mask) >> Sbfe->lsb) & LowBitsMask(Sbfe->Width);
            const uint64_t Res = SignExtendBits(Raw, Sbfe->Width) & Mask;
            FoldToConstant(Res);
            HandledFold = true;
          } else {
            const uint64_t WMask = LowBitsMask(Sbfe->Width);
            const uint64_t SignMask = 1ULL << (Sbfe->Width - 1U);
            const uint64_t SrcKZ = GetKnownZero(CurrentIR, Sbfe->Src);
            const uint64_t SrcKO = GetKnownOne(CurrentIR, Sbfe->Src);
            const uint64_t LowKZ = (SrcKZ >> Sbfe->lsb) & WMask;
            const uint64_t LowKO = (SrcKO >> Sbfe->lsb) & WMask;
            if (!Blocks[BlockID].PreserveBranchSpacing && Sbfe->lsb == 0 && (LowKZ & SignMask) != 0 && ((~SrcKZ & ~WMask & Mask) == 0) &&
                SafeReplacePreservingWidth(IROp->Size, Sbfe->Src)) {
              FoldToExisting(CurrentIR.GetNode(Sbfe->Src));
              HandledFold = true;
            } else {
              const uint64_t HighMask = (~WMask) & Mask;
              FinishKnownBits(LowKZ | ((LowKZ & SignMask) ? HighMask : 0ULL), LowKO | ((LowKO & SignMask) ? HighMask : 0ULL));
            }
          }
        } else if (!HandledFold && Op == OP_BFI) {
          const auto* Bfi = IROp->C<IROp_Bfi>();
          const uint64_t WMask = LowBitsMask(Bfi->Width);
          const uint64_t FieldMask = WMask << Bfi->lsb;
          uint64_t VD = 0, VS = 0;
          const bool HasVD = TryGetConst(CurrentIR, Bfi->Dest, VD);
          const bool HasVS = TryGetConst(CurrentIR, Bfi->Src, VS);
          if (HasVD && HasVS) {
            const uint64_t Res = (((VD & Mask) & ~FieldMask) | (((VS & WMask) << Bfi->lsb) & FieldMask)) & Mask;
            FoldToConstant(Res);
            HandledFold = true;
          } else if (Bfi->lsb == 0 && Bfi->Width == Bits && SafeReplacePreservingWidth(IROp->Size, Bfi->Src)) {
            FoldToExisting(CurrentIR.GetNode(Bfi->Src));
            HandledFold = true;
          } else if (Bfi->Dest == Bfi->Src && Bfi->lsb == 0 && SafeReplacePreservingWidth(IROp->Size, Bfi->Dest)) {
            FoldToExisting(CurrentIR.GetNode(Bfi->Dest));
            HandledFold = true;
          } else if (HasVD && (VD & Mask) == 0 && CodeNode->GetUses() > 0 && CurrentIR.GetOp<IROp_Header>(Bfi->Src)->Op != OP_INLINECONSTANT) {
            if (Bfi->lsb == 0) {
              const OpSize OpSz = IROp->Size;
              const uint8_t W = Bfi->Width;
              Ref SrcNode = CurrentIR.GetNode(Bfi->Src);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewOp = IREmit->_Bfe(OpSz, W, 0, SrcNode);
              CurrentIR = IREmit->ViewIR();
              ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
              if (CodeNode->GetUses() == 0) {
                IREmit->Remove(CodeNode);
              }
              CurrentIR = IREmit->ViewIR();
              Changed = true;
              CodeIt = CurrentIR.at(NewOp);
              continue;
            }
            if (static_cast<uint32_t>(Bfi->lsb) + Bfi->Width == Bits) {
              const OpSize OpSz = IROp->Size;
              const uint8_t Sh = Bfi->lsb;
              Ref SrcNode = CurrentIR.GetNode(Bfi->Src);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref ShImm = IREmit->_InlineConstant(Sh);
              Ref NewOp = IREmit->_Lshl(OpSz, SrcNode, ShImm);
              CurrentIR = IREmit->ViewIR();
              ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
              if (CodeNode->GetUses() == 0) {
                IREmit->Remove(CodeNode);
              }
              CurrentIR = IREmit->ViewIR();
              Changed = true;
              CodeIt = CurrentIR.at(NewOp);
              continue;
            }
          } else if (HasVS && (VS & WMask) == 0 && CodeNode->GetUses() > 0 && CurrentIR.GetOp<IROp_Header>(Bfi->Dest)->Op != OP_INLINECONSTANT &&
                     ARMEmitter::Emitter::IsImmLogical((~FieldMask) & Mask, Bits)) {
            const OpSize OpSz = IROp->Size;
            Ref DestNode = CurrentIR.GetNode(Bfi->Dest);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref MaskImm = IREmit->_InlineConstant((~FieldMask) & Mask);
            Ref NewOp = IREmit->_And(OpSz, DestNode, MaskImm);
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(NewOp);
            continue;
          }
          if (!HandledFold) {
            const uint64_t DestKZ = GetKnownZero(CurrentIR, Bfi->Dest);
            const uint64_t DestKO = GetKnownOne(CurrentIR, Bfi->Dest);
            const uint64_t SrcKZ = GetKnownZero(CurrentIR, Bfi->Src);
            const uint64_t SrcKO = GetKnownOne(CurrentIR, Bfi->Src);
            FinishKnownBits((DestKZ & ~FieldMask) | (((SrcKZ & WMask) << Bfi->lsb) & FieldMask),
                            (DestKO & ~FieldMask) | (((SrcKO & WMask) << Bfi->lsb) & FieldMask));
          }
        } else if (!HandledFold && Op == OP_BFXIL) {
          const auto* Bfx = IROp->C<IROp_Bfxil>();
          const uint64_t FieldMask = LowBitsMask(Bfx->Width);
          uint64_t VD = 0, VS = 0;
          const bool HasVD = TryGetConst(CurrentIR, Bfx->Dest, VD);
          const bool HasVS = TryGetConst(CurrentIR, Bfx->Src, VS);
          if (HasVD && HasVS) {
            const uint64_t Res = (((VD & Mask) & ~FieldMask) | (((VS & Mask) >> Bfx->lsb) & FieldMask)) & Mask;
            FoldToConstant(Res);
            HandledFold = true;
          } else if (Bfx->lsb == 0 && Bfx->Width == Bits && SafeReplacePreservingWidth(IROp->Size, Bfx->Src)) {
            FoldToExisting(CurrentIR.GetNode(Bfx->Src));
            HandledFold = true;
          } else if (Bfx->Dest == Bfx->Src && Bfx->lsb == 0 && SafeReplacePreservingWidth(IROp->Size, Bfx->Dest)) {
            FoldToExisting(CurrentIR.GetNode(Bfx->Dest));
            HandledFold = true;
          } else if (HasVD && (VD & Mask) == 0 && CodeNode->GetUses() > 0 && CurrentIR.GetOp<IROp_Header>(Bfx->Src)->Op != OP_INLINECONSTANT) {
            const OpSize OpSz = IROp->Size;
            const uint8_t W = Bfx->Width;
            const uint8_t L = Bfx->lsb;
            Ref SrcNode = CurrentIR.GetNode(Bfx->Src);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewOp = IREmit->_Bfe(OpSz, W, L, SrcNode);
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(NewOp);
            continue;
          } else if (HasVS && (((VS & Mask) >> Bfx->lsb) & FieldMask) == 0 && CodeNode->GetUses() > 0 &&
                     CurrentIR.GetOp<IROp_Header>(Bfx->Dest)->Op != OP_INLINECONSTANT &&
                     ARMEmitter::Emitter::IsImmLogical((~FieldMask) & Mask, Bits)) {
            const OpSize OpSz = IROp->Size;
            Ref DestNode = CurrentIR.GetNode(Bfx->Dest);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref MaskImm = IREmit->_InlineConstant((~FieldMask) & Mask);
            Ref NewOp = IREmit->_And(OpSz, DestNode, MaskImm);
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(NewOp);
            continue;
          }
          if (!HandledFold) {
            const uint64_t DestKZ = GetKnownZero(CurrentIR, Bfx->Dest);
            const uint64_t DestKO = GetKnownOne(CurrentIR, Bfx->Dest);
            const uint64_t SrcKZ = GetKnownZero(CurrentIR, Bfx->Src);
            const uint64_t SrcKO = GetKnownOne(CurrentIR, Bfx->Src);
            FinishKnownBits((DestKZ & ~FieldMask) | (((SrcKZ & Mask) >> Bfx->lsb) & FieldMask),
                            (DestKO & ~FieldMask) | (((SrcKO & Mask) >> Bfx->lsb) & FieldMask));
          }
        } else if (!HandledFold && Op == OP_EXTR) {
          const auto* Ex = IROp->C<IROp_Extr>();
          const unsigned Shift = Ex->LSB;
          uint64_t VU = 0, VL = 0;
          const bool HasVU = TryGetConst(CurrentIR, Ex->Upper, VU);
          const bool HasVL = TryGetConst(CurrentIR, Ex->Lower, VL);
          if (HasVU && HasVL) {
            uint64_t Res = 0;
            if (Shift == 0) {
              Res = VL & Mask;
            } else if (Shift < Bits) {
              Res = (((VL & Mask) >> Shift) | ((VU & Mask) << (Bits - Shift))) & Mask;
            }
            FoldToConstant(Res);
            HandledFold = true;
          } else if (Shift == 0 && SafeReplacePreservingWidth(IROp->Size, Ex->Lower)) {
            FoldToExisting(CurrentIR.GetNode(Ex->Lower));
            HandledFold = true;
          } else if (Shift > 0 && Shift < Bits && HasVU && (VU & Mask) == 0 && CodeNode->GetUses() > 0 &&
                     CurrentIR.GetOp<IROp_Header>(Ex->Lower)->Op != OP_INLINECONSTANT) {
            const OpSize OpSz = IROp->Size;
            Ref LowerNode = CurrentIR.GetNode(Ex->Lower);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref ShImm = IREmit->_InlineConstant(Shift);
            Ref NewOp = IREmit->_Lshr(OpSz, LowerNode, ShImm);
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(NewOp);
            continue;
          } else if (Shift > 0 && Shift < Bits && HasVL && (VL & Mask) == 0 && CodeNode->GetUses() > 0 &&
                     CurrentIR.GetOp<IROp_Header>(Ex->Upper)->Op != OP_INLINECONSTANT) {
            const OpSize OpSz = IROp->Size;
            Ref UpperNode = CurrentIR.GetNode(Ex->Upper);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref ShImm = IREmit->_InlineConstant(Bits - Shift);
            Ref NewOp = IREmit->_Lshl(OpSz, UpperNode, ShImm);
            CurrentIR = IREmit->ViewIR();
            ReplaceInBlock(IREmit, CurrentIR, CodeNode, NewOp, BlockEnd);
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
            }
            CurrentIR = IREmit->ViewIR();
            Changed = true;
            CodeIt = CurrentIR.at(NewOp);
            continue;
          }
          if (!HandledFold) {
            if (Shift == 0) {
              FinishKnownBits(GetKnownZero(CurrentIR, Ex->Lower), GetKnownOne(CurrentIR, Ex->Lower));
            } else if (Shift < Bits) {
              const uint64_t KZU = GetKnownZero(CurrentIR, Ex->Upper) & Mask;
              const uint64_t KOU = GetKnownOne(CurrentIR, Ex->Upper) & Mask;
              const uint64_t KZL = GetKnownZero(CurrentIR, Ex->Lower) & Mask;
              const uint64_t KOL = GetKnownOne(CurrentIR, Ex->Lower) & Mask;
              FinishKnownBits((KZL >> Shift) | ((KZU << (Bits - Shift)) & Mask), (KOL >> Shift) | ((KOU << (Bits - Shift)) & Mask));
            } else {
              NodeKnownZero[NodeID] = UpperZero;
            }
          }
        } else if (!HandledFold && (Op == OP_ADD || Op == OP_SUB || Op == OP_AND || Op == OP_OR || Op == OP_XOR || Op == OP_ANDN ||
                                    Op == OP_LSHL || Op == OP_LSHR || Op == OP_ASHR || Op == OP_ROR || Op == OP_MUL || Op == OP_UMUL)) {
          const OrderedNodeWrapper A0 = IROp->Args[0];
          const OrderedNodeWrapper A1 = IROp->Args[1];
          uint64_t C0 = 0, C1 = 0;
          const bool HasC0 = TryGetConst(CurrentIR, A0, C0);
          const bool HasC1 = TryGetConst(CurrentIR, A1, C1);

          // Full binary constant folding
          if (HasC0 && HasC1) {
            const uint64_t M0 = C0 & Mask;
            const uint64_t M1 = C1 & Mask;
            const unsigned Sh = static_cast<unsigned>(M1 & (Bits - 1U));
            uint64_t Res = 0;
            switch (Op) {
            case OP_ADD: Res = (M0 + M1) & Mask; break;
            case OP_SUB: Res = (M0 - M1) & Mask; break;
            case OP_AND: Res = (M0 & M1) & Mask; break;
            case OP_OR: Res = (M0 | M1) & Mask; break;
            case OP_XOR: Res = (M0 ^ M1) & Mask; break;
            case OP_ANDN: Res = (M0 & ~M1) & Mask; break;
            case OP_LSHL: Res = (M0 << Sh) & Mask; break;
            case OP_LSHR: Res = (M0 >> Sh) & Mask; break;
            case OP_ASHR: Res = static_cast<uint64_t>(static_cast<int64_t>(SignExtendBits(M0, Bits)) >> Sh) & Mask; break;
            case OP_ROR: Res = (Sh == 0) ? M0 : (((M0 >> Sh) | (M0 << (Bits - Sh))) & Mask); break;
            case OP_MUL:
            case OP_UMUL: Res = (M0 * M1) & Mask; break;
            default: break;
            }
            const bool BothLiteral = IsLiteralConstOp(CurrentIR, A0) && IsLiteralConstOp(CurrentIR, A1);
            if (BothLiteral || IsSingleInsnARM64Const(Res, Bits)) {
              FoldToConstant(Res);
              HandledFold = true;
            } else {
              // Keep cheap 1-insn op using already-live SRA/SSA register instead of expanding to mov+movk,
              // while still recording the exact constant value for downstream consumers.
              NodeHasConst[NodeID] = 1;
              NodeConstVal[NodeID] = Res;
              NodeKnownZero[NodeID] = ~Res;
              NodeKnownOne[NodeID] = Res;
              HandledFold = true;
            }
          } else {
            // Self-operand identities
            if (A0 == A1) {
              if (Op == OP_SUB || Op == OP_XOR || Op == OP_ANDN) {
                FoldToConstant(0);
                HandledFold = true;
              } else if ((Op == OP_AND || Op == OP_OR) && SafeReplacePreservingWidth(IROp->Size, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              }
            }

            // Single-constant identities & strength reductions
            if (!HandledFold && HasC1) {
              const uint64_t M1 = C1 & Mask;
              if ((Op == OP_ADD || Op == OP_SUB || Op == OP_OR || Op == OP_XOR || Op == OP_ANDN) && M1 == 0 &&
                  SafeReplacePreservingWidth(IROp->Size, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if ((Op == OP_LSHL || Op == OP_LSHR || Op == OP_ASHR || Op == OP_ROR) && (M1 & (Bits - 1U)) == 0 &&
                         SafeReplacePreservingWidth(IROp->Size, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if (Op == OP_AND && M1 == 0) {
                FoldToConstant(0);
                HandledFold = true;
              } else if (!Blocks[BlockID].PreserveBranchSpacing && Op == OP_AND && ((~GetKnownZero(CurrentIR, A0) & ~M1 & Mask) == 0) &&
                         SafeReplacePreservingWidth(IROp->Size, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if (Op == OP_OR && M1 == Mask) {
                FoldToConstant(Mask);
                HandledFold = true;
              } else if (Op == OP_ANDN && M1 == Mask) {
                FoldToConstant(0);
                HandledFold = true;
              } else if (Op == OP_XOR && M1 == Mask && CodeNode->GetUses() > 0 && CurrentIR.GetOp<IROp_Header>(A0)->Op != OP_INLINECONSTANT) {
                const OpSize OpSz = IROp->Size;
                Ref BaseNode = CurrentIR.GetNode(A0);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref NotNode = IREmit->_Not(OpSz, BaseNode);
                CurrentIR = IREmit->ViewIR();
                ReplaceInBlock(IREmit, CurrentIR, CodeNode, NotNode, BlockEnd);
                if (CodeNode->GetUses() == 0) {
                  IREmit->Remove(CodeNode);
                }
                CurrentIR = IREmit->ViewIR();
                Changed = true;
                CodeIt = CurrentIR.at(NotNode);
                continue;
              } else if ((Op == OP_MUL || Op == OP_UMUL) && M1 == 0) {
                FoldToConstant(0);
                HandledFold = true;
              } else if ((Op == OP_MUL || Op == OP_UMUL) && M1 == 1 && SafeReplacePreservingWidth(IROp->Size, A0)) {
                FoldToExisting(CurrentIR.GetNode(A0));
                HandledFold = true;
              } else if ((Op == OP_MUL || Op == OP_UMUL) && std::has_single_bit(M1)) {
                const unsigned Shift = static_cast<unsigned>(std::countr_zero(M1));
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref ShiftImm = IREmit->_InlineConstant(Shift);
                CurrentIR = IREmit->ViewIR();
                IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                IROp->Op = OP_LSHL;
                ReplaceNodeArg(IREmit, CodeNode, 1, ShiftImm);
                CurrentIR = IREmit->ViewIR();
                IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                Changed = true;
                // The folds below use C1 as the second argument of the new shift.
                C1 = Shift;
              }
            } else if (!HandledFold && HasC0) {
              const uint64_t M0 = C0 & Mask;
              if ((Op == OP_ADD || Op == OP_OR || Op == OP_XOR) && M0 == 0 && SafeReplacePreservingWidth(IROp->Size, A1)) {
                FoldToExisting(CurrentIR.GetNode(A1));
                HandledFold = true;
              } else if ((Op == OP_AND || Op == OP_ANDN || Op == OP_MUL || Op == OP_UMUL) && M0 == 0) {
                FoldToConstant(0);
                HandledFold = true;
              } else if (!Blocks[BlockID].PreserveBranchSpacing && Op == OP_AND && ((~GetKnownZero(CurrentIR, A1) & ~M0 & Mask) == 0) &&
                         SafeReplacePreservingWidth(IROp->Size, A1)) {
                FoldToExisting(CurrentIR.GetNode(A1));
                HandledFold = true;
              } else if (Op == OP_OR && M0 == Mask) {
                FoldToConstant(Mask);
                HandledFold = true;
              } else if ((Op == OP_XOR || Op == OP_SUB) && M0 == Mask && CodeNode->GetUses() > 0 &&
                         CurrentIR.GetOp<IROp_Header>(A1)->Op != OP_INLINECONSTANT) {
                const OpSize OpSz = IROp->Size;
                Ref BaseNode = CurrentIR.GetNode(A1);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref NotNode = IREmit->_Not(OpSz, BaseNode);
                CurrentIR = IREmit->ViewIR();
                ReplaceInBlock(IREmit, CurrentIR, CodeNode, NotNode, BlockEnd);
                if (CodeNode->GetUses() == 0) {
                  IREmit->Remove(CodeNode);
                }
                CurrentIR = IREmit->ViewIR();
                Changed = true;
                CodeIt = CurrentIR.at(NotNode);
                continue;
              } else if ((Op == OP_MUL || Op == OP_UMUL) && M0 == 1 && SafeReplacePreservingWidth(IROp->Size, A1)) {
                FoldToExisting(CurrentIR.GetNode(A1));
                HandledFold = true;
              } else if ((Op == OP_MUL || Op == OP_UMUL) && std::has_single_bit(M0)) {
                const unsigned Shift = static_cast<unsigned>(std::countr_zero(M0));
                Ref OrigSrc2 = CurrentIR.GetNode(A1);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref ShiftImm = IREmit->_InlineConstant(Shift);
                CurrentIR = IREmit->ViewIR();
                IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                IROp->Op = OP_LSHL;
                ReplaceNodeArg(IREmit, CodeNode, 0, OrigSrc2);
                ReplaceNodeArg(IREmit, CodeNode, 1, ShiftImm);
                CurrentIR = IREmit->ViewIR();
                IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                Changed = true;
              }
            }

            // Unary-op absorption: And(x, Not(y))->Andn, Andn(x, Not(y))->And, Add(x, Neg(y))->Sub, Sub(x, Neg(y))->Add.
            if (!HandledFold && (IROp->Op == OP_AND || IROp->Op == OP_ANDN || IROp->Op == OP_ADD || IROp->Op == OP_SUB)) {
              const auto* H0 = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
              const auto* H1 = CurrentIR.GetOp<IROp_Header>(IROp->Args[1]);
              if (IROp->Op == OP_AND) {
                if (H1->Op == OP_NOT && H1->Size == IROp->Size && H0->Op != OP_INLINECONSTANT &&
                    CurrentIR.GetOp<IROp_Header>(H1->Args[0])->Op != OP_INLINECONSTANT) {
                  IROp->Op = OP_ANDN;
                  ReplaceNodeArg(IREmit, CodeNode, 1, CurrentIR.GetNode(H1->Args[0]));
                  CurrentIR = IREmit->ViewIR();
                  IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                  Changed = true;
                } else if (H0->Op == OP_NOT && H0->Size == IROp->Size && H1->Op != OP_INLINECONSTANT &&
                           CurrentIR.GetOp<IROp_Header>(H0->Args[0])->Op != OP_INLINECONSTANT) {
                  Ref Keep = CurrentIR.GetNode(IROp->Args[1]);
                  Ref InvSrc = CurrentIR.GetNode(H0->Args[0]);
                  IROp->Op = OP_ANDN;
                  ReplaceNodeArg(IREmit, CodeNode, 0, Keep);
                  ReplaceNodeArg(IREmit, CodeNode, 1, InvSrc);
                  CurrentIR = IREmit->ViewIR();
                  IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                  Changed = true;
                }
              } else if (IROp->Op == OP_ANDN) {
                if (H1->Op == OP_NOT && H1->Size == IROp->Size && H0->Op != OP_INLINECONSTANT &&
                    CurrentIR.GetOp<IROp_Header>(H1->Args[0])->Op != OP_INLINECONSTANT) {
                  IROp->Op = OP_AND;
                  ReplaceNodeArg(IREmit, CodeNode, 1, CurrentIR.GetNode(H1->Args[0]));
                  CurrentIR = IREmit->ViewIR();
                  IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                  Changed = true;
                }
              } else if (IROp->Op == OP_ADD) {
                if (H1->Op == OP_NEG && H1->Size == IROp->Size && H1->C<IROp_Neg>()->Cond == CondClass::AL && H0->Op != OP_INLINECONSTANT &&
                    CurrentIR.GetOp<IROp_Header>(H1->Args[0])->Op != OP_INLINECONSTANT) {
                  IROp->Op = OP_SUB;
                  ReplaceNodeArg(IREmit, CodeNode, 1, CurrentIR.GetNode(H1->Args[0]));
                  CurrentIR = IREmit->ViewIR();
                  IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                  Changed = true;
                } else if (H0->Op == OP_NEG && H0->Size == IROp->Size && H0->C<IROp_Neg>()->Cond == CondClass::AL &&
                           H1->Op != OP_INLINECONSTANT && CurrentIR.GetOp<IROp_Header>(H0->Args[0])->Op != OP_INLINECONSTANT) {
                  Ref Keep = CurrentIR.GetNode(IROp->Args[1]);
                  Ref NegSrc = CurrentIR.GetNode(H0->Args[0]);
                  IROp->Op = OP_SUB;
                  ReplaceNodeArg(IREmit, CodeNode, 0, Keep);
                  ReplaceNodeArg(IREmit, CodeNode, 1, NegSrc);
                  CurrentIR = IREmit->ViewIR();
                  IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                  Changed = true;
                }
              } else if (IROp->Op == OP_SUB) {
                if (H1->Op == OP_NEG && H1->Size == IROp->Size && H1->C<IROp_Neg>()->Cond == CondClass::AL && H0->Op != OP_INLINECONSTANT &&
                    CurrentIR.GetOp<IROp_Header>(H1->Args[0])->Op != OP_INLINECONSTANT) {
                  IROp->Op = OP_ADD;
                  ReplaceNodeArg(IREmit, CodeNode, 1, CurrentIR.GetNode(H1->Args[0]));
                  CurrentIR = IREmit->ViewIR();
                  IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                  Changed = true;
                }
              }
            }

            // Bitfield extract fusions: And(Lshr/Bfe, LowMask) -> Bfe, Lshr/Ashr(Lshl, SR) -> Bfe/Sbfe.
            if (!HandledFold && CodeNode->GetUses() > 0 && (IROp->Op == OP_AND || IROp->Op == OP_LSHR || IROp->Op == OP_ASHR)) {
              if (IROp->Op == OP_AND && (HasC0 != HasC1)) {
                const uint64_t M = (HasC1 ? C1 : C0) & Mask;
                const OrderedNodeWrapper NonConstW = HasC1 ? IROp->Args[0] : IROp->Args[1];
                if (M != 0 && M != Mask && ((M + 1ULL) & M) == 0) {
                  const uint8_t W = static_cast<uint8_t>(std::popcount(M));
                  const auto* Inner = CurrentIR.GetOp<IROp_Header>(NonConstW);
                  if (Inner->Size == IROp->Size && Inner->Op == OP_LSHR && CurrentIR.GetOp<IROp_Header>(Inner->Args[0])->Op != OP_INLINECONSTANT) {
                    uint64_t ShVal = 0;
                    if (TryGetConst(CurrentIR, Inner->Args[1], ShVal)) {
                      const uint8_t S = static_cast<uint8_t>(ShVal & (Bits - 1U));
                      if (S > 0 && S < Bits) {
                        const uint8_t EffW = static_cast<uint8_t>(std::min<uint32_t>(W, Bits - S));
                        const OpSize OpSz = IROp->Size;
                        Ref BaseNode = CurrentIR.GetNode(Inner->Args[0]);
                        IREmit->SetWriteCursorBefore(CodeNode);
                        Ref BfeNode = IREmit->_Bfe(OpSz, EffW, S, BaseNode);
                        CurrentIR = IREmit->ViewIR();
                        ReplaceInBlock(IREmit, CurrentIR, CodeNode, BfeNode, BlockEnd);
                        if (CodeNode->GetUses() == 0) {
                          IREmit->Remove(CodeNode);
                        }
                        CurrentIR = IREmit->ViewIR();
                        Changed = true;
                        CodeIt = CurrentIR.at(BfeNode);
                        continue;
                      }
                    }
                  } else if (Inner->Size == IROp->Size && Inner->Op == OP_BFE) {
                    const auto* InnerBfe = Inner->C<IROp_Bfe>();
                    if (W < InnerBfe->Width && CurrentIR.GetOp<IROp_Header>(InnerBfe->Src)->Op != OP_INLINECONSTANT) {
                      const OpSize OpSz = IROp->Size;
                      const uint8_t L = InnerBfe->lsb;
                      Ref BaseNode = CurrentIR.GetNode(InnerBfe->Src);
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref BfeNode = IREmit->_Bfe(OpSz, W, L, BaseNode);
                      CurrentIR = IREmit->ViewIR();
                      ReplaceInBlock(IREmit, CurrentIR, CodeNode, BfeNode, BlockEnd);
                      if (CodeNode->GetUses() == 0) {
                        IREmit->Remove(CodeNode);
                      }
                      CurrentIR = IREmit->ViewIR();
                      Changed = true;
                      CodeIt = CurrentIR.at(BfeNode);
                      continue;
                    }
                  }
                }
              } else if ((IROp->Op == OP_LSHR || IROp->Op == OP_ASHR) && HasC1) {
                const auto* Inner = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
                if (Inner->Op == OP_LSHL && Inner->Size == IROp->Size && CurrentIR.GetOp<IROp_Header>(Inner->Args[0])->Op != OP_INLINECONSTANT) {
                  uint64_t C_SL = 0;
                  if (TryGetConst(CurrentIR, Inner->Args[1], C_SL)) {
                    const unsigned SL = static_cast<unsigned>(C_SL & (Bits - 1U));
                    const unsigned SR = static_cast<unsigned>(C1 & (Bits - 1U));
                    if (SL > 0 && SL <= SR && SR < Bits) {
                      const OpSize OpSz = IROp->Size;
                      const bool IsSigned = (IROp->Op == OP_ASHR);
                      Ref BaseNode = CurrentIR.GetNode(Inner->Args[0]);
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref BfNode = IsSigned ?
                                     Ref(IREmit->_Sbfe(OpSz, static_cast<uint8_t>(Bits - SR), static_cast<uint8_t>(SR - SL), BaseNode)) :
                                     Ref(IREmit->_Bfe(OpSz, static_cast<uint8_t>(Bits - SR), static_cast<uint8_t>(SR - SL), BaseNode));
                      CurrentIR = IREmit->ViewIR();
                      ReplaceInBlock(IREmit, CurrentIR, CodeNode, BfNode, BlockEnd);
                      if (CodeNode->GetUses() == 0) {
                        IREmit->Remove(CodeNode);
                      }
                      CurrentIR = IREmit->ViewIR();
                      Changed = true;
                      CodeIt = CurrentIR.at(BfNode);
                      continue;
                    }
                  }
                }
              }
            }

            // Reassociation of chained constant ops when combined constant stays single-instruction ARM64 immediate.
            if (!HandledFold && HasC1 &&
                (IROp->Op == OP_ADD || IROp->Op == OP_SUB || IROp->Op == OP_AND || IROp->Op == OP_OR || IROp->Op == OP_XOR ||
                 IROp->Op == OP_LSHL || IROp->Op == OP_LSHR || IROp->Op == OP_ASHR)) {
              const auto* InnerOp = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
              if (InnerOp->Size == IROp->Size) {
                uint64_t InnerC = 0;
                if ((IROp->Op == OP_ADD || IROp->Op == OP_SUB) && (InnerOp->Op == OP_ADD || InnerOp->Op == OP_SUB) &&
                    TryGetConst(CurrentIR, InnerOp->Args[1], InnerC)) {
                  const uint64_t SignedInner = (InnerOp->Op == OP_ADD) ? (InnerC & Mask) : ((0ULL - InnerC) & Mask);
                  const uint64_t SignedOuter = (IROp->Op == OP_ADD) ? (C1 & Mask) : ((0ULL - C1) & Mask);
                  const uint64_t Sum = (SignedInner + SignedOuter) & Mask;
                  const uint64_t NegSum = (0ULL - Sum) & Mask;
                  if (Sum == 0 && SafeReplacePreservingWidth(IROp->Size, InnerOp->Args[0])) {
                    FoldToExisting(CurrentIR.GetNode(InnerOp->Args[0]));
                    HandledFold = true;
                  } else if (ARMEmitter::IsImmAddSub(Sum) && CurrentIR.GetOp<IROp_Header>(InnerOp->Args[0])->Op != OP_INLINECONSTANT) {
                    Ref BaseNode = CurrentIR.GetNode(InnerOp->Args[0]);
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(Sum);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    IROp->Op = OP_ADD;
                    ReplaceNodeArg(IREmit, CodeNode, 0, BaseNode);
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  } else if (ARMEmitter::IsImmAddSub(NegSum) && CurrentIR.GetOp<IROp_Header>(InnerOp->Args[0])->Op != OP_INLINECONSTANT) {
                    Ref BaseNode = CurrentIR.GetNode(InnerOp->Args[0]);
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(NegSum);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    IROp->Op = OP_SUB;
                    ReplaceNodeArg(IREmit, CodeNode, 0, BaseNode);
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  }
                } else if (InnerOp->Op == IROp->Op && (IROp->Op == OP_AND || IROp->Op == OP_OR || IROp->Op == OP_XOR) &&
                           TryGetConst(CurrentIR, InnerOp->Args[1], InnerC) &&
                           CurrentIR.GetOp<IROp_Header>(InnerOp->Args[0])->Op != OP_INLINECONSTANT) {
                  uint64_t Comb = 0;
                  if (IROp->Op == OP_AND) {
                    Comb = (InnerC & C1) & Mask;
                  } else if (IROp->Op == OP_OR) {
                    Comb = (InnerC | C1) & Mask;
                  } else {
                    Comb = (InnerC ^ C1) & Mask;
                  }
                  if (Comb == 0 && IROp->Op == OP_AND) {
                    FoldToConstant(0);
                    HandledFold = true;
                  } else if (Comb == 0 && IROp->Op == OP_XOR && SafeReplacePreservingWidth(IROp->Size, InnerOp->Args[0])) {
                    FoldToExisting(CurrentIR.GetNode(InnerOp->Args[0]));
                    HandledFold = true;
                  } else if (Comb == Mask && IROp->Op == OP_OR) {
                    FoldToConstant(Mask);
                    HandledFold = true;
                  } else if (ARMEmitter::Emitter::IsImmLogical(Comb, Bits)) {
                    Ref BaseNode = CurrentIR.GetNode(InnerOp->Args[0]);
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(Comb);
                    ReplaceNodeArg(IREmit, CodeNode, 0, BaseNode);
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  }
                } else if (InnerOp->Op == IROp->Op && (IROp->Op == OP_LSHL || IROp->Op == OP_LSHR || IROp->Op == OP_ASHR) &&
                           TryGetConst(CurrentIR, InnerOp->Args[1], InnerC) &&
                           CurrentIR.GetOp<IROp_Header>(InnerOp->Args[0])->Op != OP_INLINECONSTANT) {
                  const unsigned S1 = static_cast<unsigned>(InnerC & (Bits - 1U));
                  const unsigned S2 = static_cast<unsigned>(C1 & (Bits - 1U));
                  if (S1 + S2 < Bits) {
                    Ref BaseNode = CurrentIR.GetNode(InnerOp->Args[0]);
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(S1 + S2);
                    ReplaceNodeArg(IREmit, CodeNode, 0, BaseNode);
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  }
                }
              }
            }

            // KnownBits folds on remaining non-constant logical binary ops.
            if (!HandledFold && (IROp->Op == OP_AND || IROp->Op == OP_OR || IROp->Op == OP_ANDN)) {
              const uint64_t KZ0 = GetKnownZero(CurrentIR, IROp->Args[0]);
              const uint64_t KO0 = GetKnownOne(CurrentIR, IROp->Args[0]);
              const uint64_t KZ1 = GetKnownZero(CurrentIR, IROp->Args[1]);
              const uint64_t KO1 = GetKnownOne(CurrentIR, IROp->Args[1]);
              if (IROp->Op == OP_AND) {
                if (((KZ0 | KZ1) & Mask) == Mask) {
                  FoldToConstant(0);
                  HandledFold = true;
                }
              } else if (IROp->Op == OP_OR) {
                if (((KO0 | KO1) & Mask) == Mask) {
                  FoldToConstant(Mask);
                  HandledFold = true;
                } else if (!Blocks[BlockID].PreserveBranchSpacing) {
                  if (((~KZ1 & ~KO0 & Mask) == 0) && SafeReplacePreservingWidth(IROp->Size, IROp->Args[0])) {
                    FoldToExisting(CurrentIR.GetNode(IROp->Args[0]));
                    HandledFold = true;
                  } else if (((~KZ0 & ~KO1 & Mask) == 0) && SafeReplacePreservingWidth(IROp->Size, IROp->Args[1])) {
                    FoldToExisting(CurrentIR.GetNode(IROp->Args[1]));
                    HandledFold = true;
                  }
                }
              } else if (IROp->Op == OP_ANDN) {
                if (((KZ0 | KO1) & Mask) == Mask) {
                  FoldToConstant(0);
                  HandledFold = true;
                } else if (!Blocks[BlockID].PreserveBranchSpacing && ((~KZ0 & ~KZ1 & Mask) == 0) &&
                           SafeReplacePreservingWidth(IROp->Size, IROp->Args[0])) {
                  FoldToExisting(CurrentIR.GetNode(IROp->Args[0]));
                  HandledFold = true;
                }
              }
            }

            // InlineConstant canonicalization on remaining non-folded binary ALU/Logical/Shift ops.
            if (!HandledFold) {
              const IROps CurOp = IROp->Op;
              const bool S1Inline = CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op == OP_INLINECONSTANT;
              const bool S2Inline = CurrentIR.GetOp<IROp_Header>(IROp->Args[1])->Op == OP_INLINECONSTANT;
              uint64_t CurC0 = 0, CurC1 = 0;
              const bool CurHasC0 = TryGetConst(CurrentIR, IROp->Args[0], CurC0);
              const bool CurHasC1 = TryGetConst(CurrentIR, IROp->Args[1], CurC1);

              if (!S1Inline && !S2Inline) {
                if (CurOp == OP_ADD || CurOp == OP_SUB) {
                  if (CurHasC1) {
                    const uint64_t M = CurC1 & Mask;
                    const uint64_t NegM = (0ULL - M) & Mask;
                    if (ARMEmitter::IsImmAddSub(M)) {
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref Imm = IREmit->_InlineConstant(M);
                      ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                      CurrentIR = IREmit->ViewIR();
                      IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                      Changed = true;
                    } else if (NegM != 0 && ARMEmitter::IsImmAddSub(NegM)) {
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref Imm = IREmit->_InlineConstant(NegM);
                      CurrentIR = IREmit->ViewIR();
                      IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                      IROp->Op = (CurOp == OP_ADD) ? OP_SUB : OP_ADD;
                      ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                      CurrentIR = IREmit->ViewIR();
                      IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                      Changed = true;
                    }
                  } else if (CurOp == OP_ADD && CurHasC0) {
                    const uint64_t M = CurC0 & Mask;
                    const uint64_t NegM = (0ULL - M) & Mask;
                    if (ARMEmitter::IsImmAddSub(M)) {
                      Ref Other = CurrentIR.GetNode(IROp->Args[1]);
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref Imm = IREmit->_InlineConstant(M);
                      ReplaceNodeArg(IREmit, CodeNode, 0, Other);
                      ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                      CurrentIR = IREmit->ViewIR();
                      IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                      Changed = true;
                    } else if (NegM != 0 && ARMEmitter::IsImmAddSub(NegM)) {
                      Ref Other = CurrentIR.GetNode(IROp->Args[1]);
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref Imm = IREmit->_InlineConstant(NegM);
                      CurrentIR = IREmit->ViewIR();
                      IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                      IROp->Op = OP_SUB;
                      ReplaceNodeArg(IREmit, CodeNode, 0, Other);
                      ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                      CurrentIR = IREmit->ViewIR();
                      IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                      Changed = true;
                    }
                  } else if (CurOp == OP_SUB && CurHasC0 && (CurC0 & Mask) == 0) {
                    // Sub(0, x) -> uses GetZeroableReg(Src1) with wzr/xzr.
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref ZeroImm = IREmit->_InlineConstant(0);
                    ReplaceNodeArg(IREmit, CodeNode, 0, ZeroImm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  }
                } else if (CurOp == OP_AND || CurOp == OP_OR || CurOp == OP_XOR) {
                  if (CurHasC1 && ARMEmitter::Emitter::IsImmLogical(CurC1 & Mask, Bits)) {
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(CurC1 & Mask);
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  } else if (CurHasC0 && ARMEmitter::Emitter::IsImmLogical(CurC0 & Mask, Bits)) {
                    Ref Other = CurrentIR.GetNode(IROp->Args[1]);
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(CurC0 & Mask);
                    ReplaceNodeArg(IREmit, CodeNode, 0, Other);
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  }
                } else if (CurOp == OP_ANDN && CurHasC1) {
                  const uint64_t InvM = (~CurC1) & Mask;
                  if (ARMEmitter::Emitter::IsImmLogical(InvM, Bits)) {
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(InvM);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    IROp->Op = OP_AND;
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  }
                } else if (CurOp == OP_LSHL || CurOp == OP_LSHR || CurOp == OP_ASHR || CurOp == OP_ROR) {
                  if (CurHasC1) {
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref Imm = IREmit->_InlineConstant(CurC1 & (Bits - 1U));
                    ReplaceNodeArg(IREmit, CodeNode, 1, Imm);
                    CurrentIR = IREmit->ViewIR();
                    IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);
                    Changed = true;
                  }
                }
              }

              // Update KnownZero & KnownOne for remaining binary op.
              const uint64_t KZ0 = GetKnownZero(CurrentIR, IROp->Args[0]);
              const uint64_t KO0 = GetKnownOne(CurrentIR, IROp->Args[0]);
              const uint64_t KZ1 = GetKnownZero(CurrentIR, IROp->Args[1]);
              const uint64_t KO1 = GetKnownOne(CurrentIR, IROp->Args[1]);
              switch (IROp->Op) {
              case OP_AND: FinishKnownBits(KZ0 | KZ1, KO0 & KO1); break;
              case OP_OR: FinishKnownBits(KZ0 & KZ1, KO0 | KO1); break;
              case OP_XOR: FinishKnownBits((KZ0 & KZ1) | (KO0 & KO1), (KZ0 & KO1) | (KO0 & KZ1)); break;
              case OP_ANDN: FinishKnownBits(KZ0 | KO1, KO0 & KZ1); break;
              case OP_LSHL:
              case OP_LSHR:
              case OP_ASHR:
              case OP_ROR: {
                uint64_t S = 0;
                if (TryGetConst(CurrentIR, IROp->Args[1], S)) {
                  const ShiftType ST = IROp->Op == OP_LSHL ? ShiftType::LSL :
                                       IROp->Op == OP_LSHR ? ShiftType::LSR :
                                       IROp->Op == OP_ASHR ? ShiftType::ASR :
                                                             ShiftType::ROR;
                  uint64_t ResKZ = 0, ResKO = 0;
                  ShiftKnownBits(KZ0, KO0, ST, static_cast<uint8_t>(S), Bits, ResKZ, ResKO);
                  FinishKnownBits(ResKZ, ResKO);
                } else {
                  NodeKnownZero[NodeID] = UpperZero;
                }
                break;
              }
              default: NodeKnownZero[NodeID] = UpperZero; break;
              }
            }
          }
        }
      }

      if (HandledFold) {
        CodeIt = NextIt;
        continue;
      }

      // -----------------------------------------------------------------------
      // 8. Bounded Intra-Block Pure Expression CSE (Value Numbering)
      // -----------------------------------------------------------------------
      if (IsVNEligibleOp(IROp->Op) && CodeNode->GetUses() > 0) {
        VNKey Key {};
        Key.Op = IROp->Op;
        Key.Size = IROp->Size;

        bool BuildOk = true;
        const uint8_t NumArgs = IR::GetRAArgs(IROp->Op);
        if (NumArgs == 1) {
          Key.Arg0 = CanonicalVNArg(CurrentIR, IROp->Args[0]);
          if (IROp->Op == OP_BFE) {
            const auto* Bfe = IROp->C<IROp_Bfe>();
            Key.Extra = (static_cast<uint32_t>(Bfe->Width) << 8) | Bfe->lsb;
          } else if (IROp->Op == OP_SBFE) {
            const auto* Sbfe = IROp->C<IROp_Sbfe>();
            Key.Extra = (static_cast<uint32_t>(Sbfe->Width) << 8) | Sbfe->lsb;
          }
        } else if (NumArgs == 2) {
          Key.Arg0 = CanonicalVNArg(CurrentIR, IROp->Args[0]);
          Key.Arg1 = CanonicalVNArg(CurrentIR, IROp->Args[1]);
          if (IsCommutativePureOp(IROp->Op) && Key.Arg1 < Key.Arg0) {
            std::swap(Key.Arg0, Key.Arg1);
          }
          if (IROp->Op == OP_ADDSHIFT) {
            const auto* AS = IROp->C<IROp_AddShift>();
            Key.Extra = (static_cast<uint32_t>(AS->Shift) << 8) | AS->ShiftAmount;
          } else if (IROp->Op == OP_SUBSHIFT) {
            const auto* SS = IROp->C<IROp_SubShift>();
            Key.Extra = (static_cast<uint32_t>(SS->Shift) << 8) | SS->ShiftAmount;
          } else if (IROp->Op == OP_ANDSHIFT) {
            const auto* AS = IROp->C<IROp_AndShift>();
            Key.Extra = (static_cast<uint32_t>(AS->Shift) << 8) | AS->ShiftAmount;
          } else if (IROp->Op == OP_XORSHIFT) {
            const auto* XS = IROp->C<IROp_XorShift>();
            Key.Extra = (static_cast<uint32_t>(XS->Shift) << 8) | XS->ShiftAmount;
          } else if (IROp->Op == OP_XORNSHIFT) {
            const auto* XS = IROp->C<IROp_XornShift>();
            Key.Extra = (static_cast<uint32_t>(XS->Shift) << 8) | XS->ShiftAmount;
          } else if (IROp->Op == OP_ORLSHL) {
            Key.Extra = IROp->C<IROp_Orlshl>()->BitShift;
          } else if (IROp->Op == OP_ORLSHR) {
            Key.Extra = IROp->C<IROp_Orlshr>()->BitShift;
          } else if (IROp->Op == OP_ORNROR) {
            Key.Extra = IROp->C<IROp_Ornror>()->BitShift;
          } else if (IROp->Op == OP_BFI) {
            const auto* Bfi = IROp->C<IROp_Bfi>();
            Key.Extra = (static_cast<uint32_t>(Bfi->Width) << 8) | Bfi->lsb;
          } else if (IROp->Op == OP_BFXIL) {
            const auto* Bfx = IROp->C<IROp_Bfxil>();
            Key.Extra = (static_cast<uint32_t>(Bfx->Width) << 8) | Bfx->lsb;
          } else if (IROp->Op == OP_EXTR) {
            Key.Extra = IROp->C<IROp_Extr>()->LSB;
          } else if (IROp->Op == OP_VADD || IROp->Op == OP_VSUB) {
            Key.Extra = static_cast<uint32_t>(IROp->ElementSize);
          }
        } else {
          BuildOk = false;
        }

        if (BuildOk) {
          const uint32_t SlotBase = HashVNKey(Key) & VNTableMask;
          bool Found = false;
          uint32_t InsertSlot = SlotBase;
          for (uint32_t Probe = 0; Probe < 4; ++Probe) {
            const uint32_t Idx = (SlotBase + Probe) & VNTableMask;
            auto& E = VNTable[Idx];
            if (!E.Occupied) {
              InsertSlot = Idx;
              break;
            }
            if (E.Key == Key) {
              // Ensure hit is within bounded window and still live (not deleted/dummy).
              if ((OpIdx - E.OpIdx) <= MaxCSEWindowOps && E.Node && CurrentIR.GetOp<IROp_Header>(E.Node)->Op != OP_DUMMY) {
                ReplaceInBlock(IREmit, CurrentIR, CodeNode, E.Node, BlockEnd);
                if (CodeNode->GetUses() == 0) {
                  IREmit->Remove(CodeNode);
                }
                Changed = true;
                Found = true;
              } else {
                // Refresh stale entry.
                E.Node = CodeNode;
                E.OpIdx = OpIdx;
                Found = true;
              }
              break;
            }
          }
          if (!Found) {
            VNTable[InsertSlot] = VNEntry {.Key = Key, .Node = CodeNode, .OpIdx = OpIdx, .Occupied = true};
          }
        }
      }

      CodeIt = NextIt;
    }

    SaveExitState(BlockID);
    return Changed;
  }

  void ConstPropAndDeadStorePass::PruneUnreachableBlocks(IREmitter* IREmit) {
    auto CurrentIR = IREmit->ViewIR();
    if (!BuildCFG(CurrentIR)) {
      return;
    }

    fextl::vector<uint8_t> IsDead(Blocks.size(), 0);
    bool AnyDead = false;
    const Ref FirstBlock = CurrentIR.GetNode(CurrentIR.GetHeader()->Blocks);

    for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
      auto& B = Blocks[ID];
      if (!B.Node || B.Reachable || B.HasUnknownPred || B.Node == FirstBlock || B.Header->EntryPoint) {
        continue;
      }
      IsDead[ID] = 1;
      AnyDead = true;
    }

    if (!AnyDead) {
      return;
    }

    // Verify no surviving block retains any reference to a candidate dead block (including
    // SwitchJump target tables or CallReturnBlock) before removing bodies or unlinking.
    auto MarkRefAlive = [&](OrderedNodeWrapper Wrapper) {
      if (Wrapper.IsInvalid()) {
        return;
      }
      const auto* TargetOp = CurrentIR.GetOp<IROp_Header>(Wrapper);
      if (TargetOp->Op == OP_CODEBLOCK) {
        const uint32_t TargetID = TargetOp->C<IROp_CodeBlock>()->ID;
        if (TargetID < IsDead.size()) {
          IsDead[TargetID] = 0;
        }
      }
    };

    for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
      const auto& B = Blocks[ID];
      if (!B.Node || IsDead[ID]) {
        continue;
      }
      for (auto [OpNode, IROp] : CurrentIR.GetCode(B.Node)) {
        const uint8_t NumArgs = IR::GetArgs(IROp->Op);
        for (uint8_t k = 0; k < NumArgs; ++k) {
          MarkRefAlive(IROp->Args[k]);
        }
        if (IROp->Op == OP_SWITCHJUMP) {
          for (const auto Target : CurrentIR.GetSwitchJumpTargets(IROp->C<IROp_SwitchJump>())) {
            MarkRefAlive(Target);
          }
        } else if (IROp->Op == OP_EXITFUNCTION) {
          MarkRefAlive(IROp->C<IROp_ExitFunction>()->CallReturnBlock);
        }
      }
    }

    fextl::vector<Ref> DeadBlocks;
    for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
      if (IsDead[ID] && Blocks[ID].Node) {
        DeadBlocks.push_back(Blocks[ID].Node);
      }
    }

    if (DeadBlocks.empty()) {
      return;
    }

    // First remove bodies of all verified-unreferenced dead blocks in reverse order so
    // cross-references among dead blocks release SSA value use counts cleanly.
    for (Ref DeadNode : DeadBlocks) {
      auto* BlockOp = CurrentIR.GetOp<IROp_CodeBlock>(DeadNode);
      if (!BlockOp->Begin.IsInvalid() && !BlockOp->Last.IsInvalid() && BlockOp->Begin != BlockOp->Last) {
        const auto BeginIt = CurrentIR.at(BlockOp->Begin);
        auto It = CurrentIR.at(BlockOp->Last);
        if (It != BeginIt) {
          --It;
          while (It != BeginIt) {
            auto Prev = It;
            --Prev;
            auto [OpNode, _] = It();
            IREmit->Remove(OpNode);
            It = Prev;
          }
        }
      }
    }

    // UnlinkDeadCodeBlock asserts NumUses == 2 (BeginBlock/EndBlock); SetJumpTarget in
    // OpcodeDispatcher/RFCE does not maintain OP_CODEBLOCK::NumUses, and we verified above
    // that zero surviving blocks reference any node in DeadBlocks.
    for (Ref DeadNode : DeadBlocks) {
      DeadNode->NumUses = 2;
      IREmit->UnlinkDeadCodeBlock(DeadNode);
    }

    IREmit->CompactCodeBlockIDs();
    CFGValid = false;
  }

  void ConstPropAndDeadStorePass::RunDeadContextStoreElimination(IREmitter* IREmit) {
    auto CurrentIR = IREmit->ViewIR();
    if (CFGValid) {
      RefreshBlockHeaders(CurrentIR);
    } else if (!BuildCFG(CurrentIR)) {
      return;
    }

    // Collect fixed-offset CpuState intervals written by StoreContext / StoreContextPair / ContextClear.
    // Even if more than MaxDCSETrackedSlots distinct slots exist, track the first 64 and gate deletions on HasExactTrackedSlot.
    NumDCSETracked = 0;
    auto TrackInterval = [&](uint32_t Off, uint32_t Size) {
      if (Size == 0) {
        return;
      }
      for (uint32_t i = 0; i < NumDCSETracked; ++i) {
        if (DCSETracked[i].Offset == Off && DCSETracked[i].Size == Size) {
          return;
        }
      }
      if (NumDCSETracked < MaxDCSETrackedSlots) {
        DCSETracked[NumDCSETracked++] = {.Offset = Off, .Size = Size};
      }
    };

    for (const uint32_t ID : RPOOrder) {
      const auto& B = Blocks[ID];
      if (!B.Node) {
        continue;
      }
      for (auto [CodeNode, IROp] : CurrentIR.GetCode(B.Node)) {
        if (IROp->Op == OP_STORECONTEXT) {
          const auto* SC = IROp->C<IROp_StoreContext>();
          TrackInterval(SC->Offset, IR::OpSizeToSize(IROp->Size));
        } else if (IROp->Op == OP_STORECONTEXTPAIR) {
          const auto* SCP = IROp->C<IROp_StoreContextPair>();
          const uint32_t Sz = IR::OpSizeToSize(IROp->Size);
          TrackInterval(SCP->Offset, Sz);
          TrackInterval(SCP->Offset + Sz, Sz);
        } else if (IROp->Op == OP_CONTEXTCLEAR) {
          const auto* CC = IROp->C<IROp_ContextClear>();
          TrackInterval(CC->Offset, CC->Size);
        }
      }
    }

    if (NumDCSETracked == 0) {
      return;
    }

    const uint64_t AllSlots = (NumDCSETracked == 64) ? ~0ULL : ((1ULL << NumDCSETracked) - 1ULL);

    // Fast path for single-block functions without intra-IR successors: all context slots are live-out.
    if (RPOOrder.size() == 1 && Blocks[RPOOrder[0]].SuccCount == 0) {
      Blocks[RPOOrder[0]].CtxLiveOut = AllSlots;
    } else {
      // Precompute per-block Gen/Kill transfer summaries once so the backward worklist uses pure bitops.
      Worklist.clear();
      InWorklist.assign(Blocks.size(), 0);
      for (auto It = RPOOrder.rbegin(); It != RPOOrder.rend(); ++It) {
        const uint32_t ID = *It;
        auto& B = Blocks[ID];
        uint64_t Gen = 0;
        uint64_t Kill = 0;
        const auto BeginIt = CurrentIR.at(B.Header->Begin);
        auto CodeIt = CurrentIR.at(B.Header->Last);
        while (CodeIt != BeginIt) {
          --CodeIt;
          auto [CodeNode, IROp] = CodeIt();
          const IROps Op = IROp->Op;
          if (Op == OP_LOADCONTEXT) {
            const auto* LC = IROp->C<IROp_LoadContext>();
            Gen |= ComputeOverlapMask(LC->Offset, IR::OpSizeToSize(IROp->Size));
          } else if (Op == OP_LOADCONTEXTPAIR) {
            const auto* LCP = IROp->C<IROp_LoadContextPair>();
            Gen |= ComputeOverlapMask(LCP->Offset, IR::OpSizeToSize(IROp->Size) * 2U);
          } else if (Op == OP_STORECONTEXT) {
            const auto* SC = IROp->C<IROp_StoreContext>();
            const uint64_t Cov = ComputeCoverMask(SC->Offset, IR::OpSizeToSize(IROp->Size));
            Gen &= ~Cov;
            Kill |= Cov;
          } else if (Op == OP_STORECONTEXTPAIR) {
            const auto* SCP = IROp->C<IROp_StoreContextPair>();
            const uint64_t Cov = ComputeCoverMask(SCP->Offset, IR::OpSizeToSize(IROp->Size) * 2U);
            Gen &= ~Cov;
            Kill |= Cov;
          } else if (Op == OP_CONTEXTCLEAR) {
            const auto* CC = IROp->C<IROp_ContextClear>();
            const uint64_t Cov = ComputeCoverMask(CC->Offset, CC->Size);
            Gen &= ~Cov;
            Kill |= Cov;
          } else if (OpMayReadContext(IROp)) {
            Gen = AllSlots;
            Kill = AllSlots;
          }
        }
        B.CtxGen = Gen;
        B.CtxKill = Kill;
        B.CtxLiveIn = 0;
        B.CtxLiveOut = 0;
        Worklist.push_back(ID);
        InWorklist[ID] = 1;
      }

      while (!Worklist.empty()) {
        const uint32_t ID = Worklist.back();
        Worklist.pop_back();
        InWorklist[ID] = 0;

        auto& B = Blocks[ID];
        uint64_t Out = 0;
        if (B.SuccCount == 0) {
          // ExitFunction / unknown exit: all context bytes are live-out.
          Out = AllSlots;
        } else {
          for (uint32_t k = 0; k < B.SuccCount; ++k) {
            Out |= Blocks[SuccEdges[B.SuccBegin + k]].CtxLiveIn;
          }
        }
        B.CtxLiveOut = Out;

        const uint64_t NewIn = (Out & ~B.CtxKill) | B.CtxGen;
        if (NewIn != B.CtxLiveIn) {
          B.CtxLiveIn = NewIn;
          for (uint32_t k = 0; k < B.PredCount; ++k) {
            const uint32_t PredID = PredEdges[B.PredBegin + k];
            if (!InWorklist[PredID]) {
              InWorklist[PredID] = 1;
              Worklist.push_back(PredID);
            }
          }
        }
      }
    }

    // Final backward elimination sweep per block.
    for (const uint32_t ID : RPOOrder) {
      const auto& B = Blocks[ID];
      if (!B.Node) {
        continue;
      }
      IREmit->SetCurrentCodeBlock(B.Node);
      uint64_t Live = B.CtxLiveOut;
      const Ref BeginNode = CurrentIR.GetNode(B.Header->Begin);
      auto It = CurrentIR.at(B.Header->Last);
      if (It == CurrentIR.at(BeginNode)) {
        continue;
      }
      --It;
      while (true) {
        auto [CodeNode, IROp] = It();
        if (CodeNode == BeginNode) {
          break;
        }
        auto PrevIt = It;
        --PrevIt;
        Ref PrevNode = (*PrevIt).Node;
        const IROps Op = IROp->Op;
        if (Op == OP_LOADCONTEXT) {
          const auto* LC = IROp->C<IROp_LoadContext>();
          Live |= ComputeOverlapMask(LC->Offset, IR::OpSizeToSize(IROp->Size));
        } else if (Op == OP_LOADCONTEXTPAIR) {
          const auto* LCP = IROp->C<IROp_LoadContextPair>();
          Live |= ComputeOverlapMask(LCP->Offset, IR::OpSizeToSize(IROp->Size) * 2U);
        } else if (Op == OP_STORECONTEXT) {
          const auto* SC = IROp->C<IROp_StoreContext>();
          const uint32_t Sz = IR::OpSizeToSize(IROp->Size);
          const uint64_t Overlap = ComputeOverlapMask(SC->Offset, Sz);
          if (HasExactTrackedSlot(SC->Offset, Sz) && Overlap != 0 && (Live & Overlap) == 0) {
            IREmit->Remove(CodeNode);
          } else {
            Live &= ~ComputeCoverMask(SC->Offset, Sz);
          }
        } else if (Op == OP_STORECONTEXTPAIR) {
          const auto* SCP = IROp->C<IROp_StoreContextPair>();
          const uint32_t Sz = IR::OpSizeToSize(IROp->Size);
          const uint64_t Overlap0 = ComputeOverlapMask(SCP->Offset, Sz);
          const uint64_t Overlap1 = ComputeOverlapMask(SCP->Offset + Sz, Sz);
          const bool Dead0 = HasExactTrackedSlot(SCP->Offset, Sz) && (Overlap0 != 0) && ((Live & Overlap0) == 0);
          const bool Dead1 = HasExactTrackedSlot(SCP->Offset + Sz, Sz) && (Overlap1 != 0) && ((Live & Overlap1) == 0);
          if (Dead0 && Dead1) {
            IREmit->Remove(CodeNode);
          } else if (Dead0) {
            Ref V2 = CurrentIR.GetNode(SCP->Value2);
            const RegClass Cls = SCP->Class;
            const uint32_t Off2 = SCP->Offset + Sz;
            const OpSize OpSz = IROp->Size;
            IREmit->SetWriteCursorBefore(CodeNode);
            IREmit->_StoreContext(OpSz, Cls, V2, Off2);
            IREmit->Remove(CodeNode);
            CurrentIR = IREmit->ViewIR();
            Live &= ~ComputeCoverMask(Off2, Sz);
          } else if (Dead1) {
            Ref V1 = CurrentIR.GetNode(SCP->Value1);
            const RegClass Cls = SCP->Class;
            const uint32_t Off1 = SCP->Offset;
            const OpSize OpSz = IROp->Size;
            IREmit->SetWriteCursorBefore(CodeNode);
            IREmit->_StoreContext(OpSz, Cls, V1, Off1);
            IREmit->Remove(CodeNode);
            CurrentIR = IREmit->ViewIR();
            Live &= ~ComputeCoverMask(Off1, Sz);
          } else {
            Live &= ~ComputeCoverMask(SCP->Offset, Sz * 2U);
          }
        } else if (Op == OP_CONTEXTCLEAR) {
          const auto* CC = IROp->C<IROp_ContextClear>();
          const uint64_t Overlap = ComputeOverlapMask(CC->Offset, CC->Size);
          if (HasExactTrackedSlot(CC->Offset, CC->Size) && Overlap != 0 && (Live & Overlap) == 0) {
            IREmit->Remove(CodeNode);
          } else {
            Live &= ~ComputeCoverMask(CC->Offset, CC->Size);
          }
        } else if (OpMayReadContext(IROp)) {
          Live = AllSlots;
        }
        It = CurrentIR.at(PrevNode);
      }
    }
  }

  bool ConstPropAndDeadStorePass::RunPostOptDeadFlagsAndDCE(IREmitter* IREmit, bool& OutRemovedLoadCtx, bool& OutDowngradedFlagOp) {
    OutRemovedLoadCtx = false;
    OutDowngradedFlagOp = false;
    auto CurrentIR = IREmit->ViewIR();
    if (CFGValid) {
      RefreshBlockHeaders(CurrentIR);
    } else if (!BuildCFG(CurrentIR)) {
      return false;
    }

    // 1. Backward CFG flag liveness dataflow.
    if (RPOOrder.size() == 1 && Blocks[RPOOrder[0]].SuccCount == 0) {
      Blocks[RPOOrder[0]].FlagLiveOut = FLAG_ALL;
    } else {
      Worklist.clear();
      InWorklist.assign(Blocks.size(), 0);
      for (auto It = RPOOrder.rbegin(); It != RPOOrder.rend(); ++It) {
        const uint32_t ID = *It;
        auto& B = Blocks[ID];
        uint8_t Gen = 0;
        uint8_t Kill = 0;
        const auto BeginIt = CurrentIR.at(B.Header->Begin);
        auto CodeIt = CurrentIR.at(B.Header->Last);
        while (CodeIt != BeginIt) {
          --CodeIt;
          auto [CodeNode, IROp] = CodeIt();
          const auto RW = ClassifyFlagOp(IROp, APFLG);
          Gen = static_cast<uint8_t>((Gen & ~RW.Write) | RW.Read);
          Kill = static_cast<uint8_t>(Kill | RW.Write);
        }
        B.FlagGen = Gen;
        B.FlagKill = Kill;
        B.FlagLiveIn = 0;
        B.FlagLiveOut = 0;
        Worklist.push_back(ID);
        InWorklist[ID] = 1;
      }

      while (!Worklist.empty()) {
        const uint32_t ID = Worklist.back();
        Worklist.pop_back();
        InWorklist[ID] = 0;

        auto& B = Blocks[ID];
        uint8_t Out = 0;
        if (B.SuccCount == 0) {
          Out = FLAG_ALL;
        } else {
          for (uint32_t k = 0; k < B.SuccCount; ++k) {
            Out |= Blocks[SuccEdges[B.SuccBegin + k]].FlagLiveIn;
          }
        }
        B.FlagLiveOut = Out;

        const uint8_t NewIn = static_cast<uint8_t>((Out & ~B.FlagKill) | B.FlagGen);
        if (NewIn != B.FlagLiveIn) {
          B.FlagLiveIn = NewIn;
          for (uint32_t k = 0; k < B.PredCount; ++k) {
            const uint32_t PredID = PredEdges[B.PredBegin + k];
            if (!InWorklist[PredID]) {
              InWorklist[PredID] = 1;
              Worklist.push_back(PredID);
            }
          }
        }
      }
    }

    // 2. Final backward elimination sweep per block:
    //    - Dead flag ops & flag-setting ALU downgrades
    //    - Intra-block non-faulting dead StoreRegister(GPRFixed / FPRFixed)
    //    - Cascading pure DCE
    bool Changed = false;
    for (const uint32_t ID : RPOOrder) {
      const auto& B = Blocks[ID];
      if (!B.Node) {
        continue;
      }
      uint8_t LiveFlags = B.FlagLiveOut;
      uint16_t LiveGPR = 0xFFFFU;
      uint32_t LiveFPR = 0xFFFF'FFFFU;

      const auto BeginIt = CurrentIR.at(B.Header->Begin);
      auto It = CurrentIR.at(B.Header->Last);
      while (It != BeginIt) {
        --It;
        auto [CodeNode, IROp] = It();
        const IROps Op = IROp->Op;

        // Pure DCE first (cascades as we walk strictly backward).
        if ((OpTable[Op] & OF_PURE_DCE) && CodeNode->GetUses() == 0) {
          if (Op == OP_LOADCONTEXT || Op == OP_LOADCONTEXTPAIR) {
            OutRemovedLoadCtx = true;
          }
          IREmit->Remove(CodeNode);
          Changed = true;
          continue;
        }

        // Intra-block dead StoreRegister elimination (strictly between non-faulting ops).
        if (Op == OP_STOREREGISTER) {
          const auto PhysReg = PhysicalRegister(CodeNode);
          if (PhysReg.AsRegClass() == RegClass::GPRFixed && PhysReg.Reg < MaxSRAGPRs) {
            const uint16_t Bit = static_cast<uint16_t>(1U << PhysReg.Reg);
            if ((LiveGPR & Bit) == 0 && !B.PreserveBranchSpacing) {
              IREmit->Remove(CodeNode);
              Changed = true;
              continue;
            }
            LiveGPR &= ~Bit;
            continue;
          }
          if (PhysReg.AsRegClass() == RegClass::FPRFixed && PhysReg.Reg < 32) {
            const uint32_t Bit = 1U << PhysReg.Reg;
            if ((LiveFPR & Bit) == 0 && !B.PreserveBranchSpacing) {
              IREmit->Remove(CodeNode);
              Changed = true;
              continue;
            }
            LiveFPR &= ~Bit;
            continue;
          }
        } else if (Op == OP_LOADREGISTER) {
          const auto* LR = IROp->C<IROp_LoadRegister>();
          if (LR->Class == RegClass::GPR && LR->Reg < MaxSRAGPRs) {
            LiveGPR |= static_cast<uint16_t>(1U << LR->Reg);
          } else if (LR->Class == RegClass::FPR && LR->Reg < 32) {
            LiveFPR |= (1U << LR->Reg);
          }
        } else if (IR::CanFault_[Op] || IR::CodeMayChange_[Op] || (Op == OP_GUESTOPCODE && IROp->C<IROp_GuestOpcode>()->LeaveAtOnce) ||
                   (OpTable[Op] & OF_PRESERVES_SRA_GPR) == 0) {
          LiveGPR = 0xFFFFU;
          LiveFPR = 0xFFFF'FFFFU;
        }

        // Dead flag calculation elimination / downgrade.
        const auto RW = ClassifyFlagOp(IROp, APFLG);
        if (RW.Write != 0 && (LiveFlags & RW.Write) == 0) {
          if (RW.CanEliminate) {
            IREmit->Remove(CodeNode);
            Changed = true;
            continue;
          }
          if (RW.DowngradeOp != OP_DUMMY) {
            if (CodeNode->GetUses() == 0) {
              IREmit->Remove(CodeNode);
              Changed = true;
              continue;
            }
            // Only downgrade ops whose non-flagging equivalent accepts the exact same args/size.
            if (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) {
              IROp->Op = RW.DowngradeOp;
              OutDowngradedFlagOp = true;
              Changed = true;
              LiveFlags = static_cast<uint8_t>(LiveFlags | RW.Read);
              continue;
            }
          }
        }

        LiveFlags = static_cast<uint8_t>((LiveFlags & ~RW.Write) | RW.Read);
      }
    }
    return Changed;
  }

  void ConstPropAndDeadStorePass::Run(IREmitter* IREmit) {
    FEXCORE_PROFILE_SCOPED("PassManager::ConstPropAndDeadStore");

    auto CurrentIR = IREmit->ViewIR();
    const uint32_t BlockCount = CurrentIR.GetHeader()->BlockCount;
    if (BlockCount == 0) {
      return;
    }

    if (!BuildCFG(CurrentIR)) {
      return;
    }

    // Clear per-node state for this function.
    const uint32_t InitialSSACount = CurrentIR.GetSSACount();
    EnsureNodeCapacity(InitialSSACount + 32);
    std::fill_n(NodeHasConst.begin(), InitialSSACount, uint8_t {0});
    std::fill_n(NodeIsZeroVec.begin(), InitialSSACount, uint8_t {0});
    std::fill_n(NodeKnownZero.begin(), InitialSSACount, uint64_t {0});
    std::fill_n(NodeKnownOne.begin(), InitialSSACount, uint64_t {0});
    std::fill_n(NodeCanonID.begin(), InitialSSACount, uint32_t {0});

    // Phase 1: Forward constant propagation, algebraic folding, context forwarding & bounded CSE in RPO.
    bool FoldedAnyBranch = false;
    for (const uint32_t BlockID : RPOOrder) {
      ProcessBlockForward(IREmit, BlockID, FoldedAnyBranch);
    }

    // Phase 2: Prune newly unreachable blocks when constant branch folding fired.
    if (FoldedAnyBranch) {
      PruneUnreachableBlocks(IREmit);
    }

    // Phase 3: Cross-block backward Dead Context Store Elimination (DCSE).
    RunDeadContextStoreElimination(IREmit);

    // Phase 4: Post-middle-end Dead Flag Calculation Elimination + Dead StoreRegister + Cascading Pure DCE.
    bool RemovedLoadCtx = false;
    bool DowngradedFlagOp = false;
    RunPostOptDeadFlagsAndDCE(IREmit, RemovedLoadCtx, DowngradedFlagOp);

    // Bounded single cascading cleanup pass if Phase 4 exposed new pure ops or dead context stores.
    if (DowngradedFlagOp) {
      CurrentIR = IREmit->ViewIR();
      bool Ready = false;
      if (CFGValid) {
        RefreshBlockHeaders(CurrentIR);
        for (auto& B : Blocks) {
          B.Processed = false;
        }
        Ready = true;
      } else {
        Ready = BuildCFG(CurrentIR);
      }
      if (Ready) {
        const uint32_t CurSSACount = CurrentIR.GetSSACount();
        EnsureNodeCapacity(CurSSACount + 32);
        std::fill_n(NodeHasConst.begin(), CurSSACount, uint8_t {0});
        std::fill_n(NodeIsZeroVec.begin(), CurSSACount, uint8_t {0});
        std::fill_n(NodeKnownZero.begin(), CurSSACount, uint64_t {0});
        std::fill_n(NodeKnownOne.begin(), CurSSACount, uint64_t {0});
        std::fill_n(NodeCanonID.begin(), CurSSACount, uint32_t {0});
        bool Folded2 = false;
        for (const uint32_t BlockID : RPOOrder) {
          ProcessBlockForward(IREmit, BlockID, Folded2);
        }
        if (Folded2) {
          PruneUnreachableBlocks(IREmit);
        }
      }
    }
    if (RemovedLoadCtx || DowngradedFlagOp) {
      RunDeadContextStoreElimination(IREmit);
      bool DummyLoad = false;
      bool DummyDown = false;
      RunPostOptDeadFlagsAndDCE(IREmit, DummyLoad, DummyDown);
    }
  }

} // namespace

fextl::unique_ptr<Pass> CreateConstPropAndDeadStorePass(bool APFLG) {
  return fextl::make_unique<ConstPropAndDeadStorePass>(APFLG);
}

} // namespace FEXCore::IR
