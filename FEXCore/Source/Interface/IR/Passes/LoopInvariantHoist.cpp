// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: General loop-invariant code motion and cross-block dynamic register pinning
$end_info$
*/

#include "Interface/IR/Passes/LoopInvariantHoist.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace FEXCore::IR {
namespace {
  // Maximum expression depth hoisted into a preheader.
  constexpr uint8_t MaxExprDepth = 16;
  // Cap per-loop pinned dynamic registers so preheaders stay compact and never starve inner/outer loops.
  constexpr uint32_t MaxPinnedGPRsPerLoop = 4;
  constexpr uint32_t MaxPinnedFPRsPerLoop = 8;

  uint64_t GetRegBit(PhysicalRegister Reg) {
    if (Reg.IsInvalid()) {
      return 0ULL;
    }
    switch (Reg.AsRegClass()) {
    case RegClass::GPR: return 1ULL << Reg.Reg;
    case RegClass::GPRFixed: return 1ULL << (31 - Reg.Reg);
    case RegClass::FPR: return 1ULL << (32 + Reg.Reg);
    case RegClass::FPRFixed: return 1ULL << (63 - Reg.Reg);
    default: return 0ULL;
    }
  }

  RegClass GetNodeRegClass(const IROp_Header* IROp) {
    const auto Class = IR::GetRegClass(IROp->Op);
    if (Class != RegClass::Complex) {
      return Class;
    }
    switch (IROp->Op) {
    case OP_LOADCONTEXT: return IROp->C<IROp_LoadContext>()->Class;
    case OP_LOADREGISTER: return IROp->C<IROp_LoadRegister>()->Class;
    case OP_LOADCONTEXTINDEXED: return IROp->C<IROp_LoadContextIndexed>()->Class;
    case OP_LOADMEM:
    case OP_LOADMEMTSO: return IROp->C<IROp_LoadMem>()->Class;
    case OP_FILLREGISTER: return IROp->C<IROp_FillRegister>()->Class;
    default: return RegClass::Invalid;
    }
  }

  bool IsValidDynamicArg(const IRListView& View, OrderedNodeWrapper Arg) {
    if (Arg.IsInvalid() || Arg.IsImmediate()) {
      return false;
    }
    const auto Op = View.GetOp<IROp_Header>(Arg)->Op;
    return Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET;
  }

  // A chain of inserts preserves the other bits only when it starts with
  // a read of the very register being written. Union these masks over *all*
  // paths, including latches. A W write also replaces the high half with zero.
  uint64_t GPRWriteMask(const IRListView& View, const IROp_StoreRegister* Store, uint32_t Reg) {
    if (Store->Header.Size != OpSize::i32Bit && Store->Header.Size != OpSize::i64Bit) {
      return UINT64_MAX;
    }
    auto Value = Store->Value;
    uint64_t Written = Store->Header.Size == OpSize::i64Bit ? 0 : ~uint64_t {UINT32_MAX};
    for (unsigned Depth = 0; Depth < MaxExprDepth && !Value.IsInvalid() && !Value.IsImmediate(); ++Depth) {
      const auto* Op = View.GetOp<IROp_Header>(Value);
      // Ordinary SSA is block-local. Never walk through a pinned definition
      // inherited from another block or an earlier hoist.
      if (!PhysicalRegister(View.GetNode(Value)).IsInvalid()) {
        break;
      }
      if (Op->Op == OP_LOADREGISTER) {
        const auto* Load = Op->C<IROp_LoadRegister>();
        if (Depth && Load->Class == RegClass::GPR && Load->Reg == Reg && Op->Size == Store->Header.Size) {
          return Written;
        }
        break;
      }
      if ((Op->Op != OP_BFI && Op->Op != OP_BFXIL) || (Op->Size != OpSize::i32Bit && Op->Size != OpSize::i64Bit)) {
        break;
      }
      const unsigned Width = Op->Op == OP_BFI ? Op->C<IROp_Bfi>()->Width : Op->C<IROp_Bfxil>()->Width;
      const unsigned Lsb = Op->Op == OP_BFI ? Op->C<IROp_Bfi>()->lsb : Op->C<IROp_Bfxil>()->lsb;
      if (!Width || Width + Lsb > IR::OpSizeAsBits(Op->Size)) {
        break;
      }
      // Bfxil's lsb selects the source field. Its destination starts at bit 0.
      Written |= (UINT64_MAX >> (64 - Width)) << (Op->Op == OP_BFI ? Lsb : 0);
      if (Op->Size == OpSize::i32Bit) {
        Written |= ~uint64_t {UINT32_MAX};
      }
      Value = Op->Args[0];
    }
    return UINT64_MAX;
  }

  // Bits of the input observed by a field operation. For logical shifts
  // also return the shift count so a later mask can ignore more input bits.
  uint64_t GPRReadMask(const IRListView& View, const IROp_Header* Op, unsigned Index, unsigned& Shift) {
    if (Op->Size != OpSize::i32Bit && Op->Size != OpSize::i64Bit) {
      return UINT64_MAX;
    }
    // AndShift folds the shifted value into argument one, with the mask
    // in argument zero. Other field operations read the value first.
    if (Index != (Op->Op == OP_ANDSHIFT ? 1U : 0U)) {
      return UINT64_MAX;
    }
    const unsigned Bits = IR::OpSizeAsBits(Op->Size);
    if (Op->Op == OP_BFE || Op->Op == OP_SBFE) {
      const unsigned Width = Op->Op == OP_BFE ? Op->C<IROp_Bfe>()->Width : Op->C<IROp_Sbfe>()->Width;
      const unsigned Lsb = Op->Op == OP_BFE ? Op->C<IROp_Bfe>()->lsb : Op->C<IROp_Sbfe>()->lsb;
      if (Width && Width + Lsb <= Bits) {
        return (UINT64_MAX >> (64 - Width)) << Lsb;
      }
    } else if (Op->Op == OP_LSHR || Op->Op == OP_LSHL || Op->Op == OP_AND || Op->Op == OP_ANDN || Op->Op == OP_OR || Op->Op == OP_PEXT ||
               Op->Op == OP_PDEP || Op->Op == OP_ANDSHIFT) {
      const auto Arg = Op->Args[1 - Index];
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return UINT64_MAX;
      }
      const auto* RHS = View.GetOp<IROp_Header>(Arg);
      uint64_t Imm;
      if (RHS->Op == OP_INLINECONSTANT) {
        Imm = RHS->C<IROp_InlineConstant>()->Constant;
      } else if (RHS->Op == OP_CONSTANT && RHS->C<IROp_Constant>()->Pad == ConstPad::NoPad) {
        Imm = RHS->C<IROp_Constant>()->Constant;
      } else {
        return UINT64_MAX;
      }
      const uint64_t Mask = UINT64_MAX >> (64 - Bits);
      if (Op->Op == OP_ANDSHIFT) {
        const auto* And = Op->C<IROp_AndShift>();
        const unsigned Amount = And->ShiftAmount;
        if (Amount < Bits) {
          if (And->Shift == ShiftType::LSR) {
            return Mask & (Imm << Amount);
          }
          if (And->Shift == ShiftType::LSL) {
            return (Mask & Imm) >> Amount;
          }
        }
        return UINT64_MAX;
      }
      if (Op->Op == OP_AND || Op->Op == OP_PEXT) {
        return Mask & Imm;
      }
      if (Op->Op == OP_OR || Op->Op == OP_ANDN) {
        return Mask & ~Imm;
      }
      if (Op->Op == OP_PDEP) {
        // PDEP consumes one low input bit for each set destination bit.
        const unsigned Count = std::popcount(Mask & Imm);
        return Count == 64 ? UINT64_MAX : (uint64_t {1} << Count) - 1;
      }
      if (Imm < Bits) {
        Shift = static_cast<unsigned>(Imm);
        return Op->Op == OP_LSHR ? Mask & (UINT64_MAX << Shift) : Mask >> Shift;
      }
    }
    return UINT64_MAX;
  }

  // Portable 64x64 -> upper 64-bit product helpers for compile-time constant folding.
  uint64_t MulHighU64(uint64_t A, uint64_t B) {
    const uint64_t ALo = static_cast<uint32_t>(A);
    const uint64_t AHi = A >> 32;
    const uint64_t BLo = static_cast<uint32_t>(B);
    const uint64_t BHi = B >> 32;

    const uint64_t P0 = ALo * BLo;
    const uint64_t P1 = AHi * BLo;
    const uint64_t P2 = ALo * BHi;
    const uint64_t P3 = AHi * BHi;

    const uint64_t Mid = (P0 >> 32) + static_cast<uint32_t>(P1) + static_cast<uint32_t>(P2);
    return P3 + (P1 >> 32) + (P2 >> 32) + (Mid >> 32);
  }

  uint64_t MulHighS64(uint64_t A, uint64_t B) {
    uint64_t Hi = MulHighU64(A, B);
    if (static_cast<int64_t>(A) < 0) {
      Hi -= B;
    }
    if (static_cast<int64_t>(B) < 0) {
      Hi -= A;
    }
    return Hi;
  }

  uint64_t BitReverse64(uint64_t V) {
    V = ((V >> 1) & 0x5555'5555'5555'5555ULL) | ((V & 0x5555'5555'5555'5555ULL) << 1);
    V = ((V >> 2) & 0x3333'3333'3333'3333ULL) | ((V & 0x3333'3333'3333'3333ULL) << 2);
    V = ((V >> 4) & 0x0F0F'0F0F'0F0F'0F0FULL) | ((V & 0x0F0F'0F0F'0F0F'0F0FULL) << 4);
    V = ((V >> 8) & 0x00FF'00FF'00FF'00FFULL) | ((V & 0x00FF'00FF'00FF'00FFULL) << 8);
    V = ((V >> 16) & 0x0000'FFFF'0000'FFFFULL) | ((V & 0x0000'FFFF'0000'FFFFULL) << 16);
    return (V >> 32) | (V << 32);
  }

  uint32_t ByteSwap32(uint32_t V) {
    return ((V & 0x0000'00FFU) << 24) | ((V & 0x0000'FF00U) << 8) | ((V & 0x00FF'0000U) >> 8) | ((V & 0xFF00'0000U) >> 24);
  }

  uint64_t ByteSwap64(uint64_t V) {
    return (static_cast<uint64_t>(ByteSwap32(static_cast<uint32_t>(V))) << 32) |
           static_cast<uint64_t>(ByteSwap32(static_cast<uint32_t>(V >> 32)));
  }

  // Matches Arm64Emitter::LoadConstant (NoPad) instruction count tiers.
  uint32_t EstimateLoadConstantInsns(uint64_t Constant) {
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

  // Operations that call out to host/runtime fallbacks or exit the block, clobbering
  // caller-saved dynamic registers across loop iterations.
  bool IsDisqualifyingClobberOp(IROps Op) {
    switch (Op) {
    case OP_THUNK:
    case OP_PRINT:
    case OP_PRINTMSG:
    case OP_RDRAND:
    case OP_MONOBACKPATCHERWRITE:
    case OP_XGETBV:
    case OP_PROCESSORID:
    case OP_VPCMPESTRX:
    case OP_VPCMPISTRX:
    case OP_SYSCALL:
    case OP_BREAK:
    case OP_CALLBACKRETURN:
    case OP_CPUID:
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
    case OP_F64SINCOS: return true;
    default:
      // All x87 F80 fallback / stack ops call C++ handlers or alias CPUState::mm.
      return Op >= OP_SYNCSTACKTOSLOW && Op <= OP_F80VBSLSTACK;
    }
  }

  // True if Op cannot fault, cannot exit the block, and cannot observe or clobber
  // guest SRA registers (OP_LOADREGISTER / OP_STOREREGISTER / OP_*PF / OP_*AF are
  // handled explicitly by callers).
  bool IsNonFaultingSRAPreservingOp(IROps Op) {
    if (IR::CanFault(Op) || IsDisqualifyingClobberOp(Op)) {
      return false;
    }
    if (!IR::HasSideEffects(Op)) {
      return true;
    }
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_GUESTOPCODE:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_LOADPF:
    case OP_LOADAF:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_INVALIDATEFLAGS:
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
    case OP_SETSMALLNZV:
    case OP_AXFLAG:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_CMPPAIRZ:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_FCMP:
    case OP_LOADCONTEXT:
    case OP_LOADCONTEXTPAIR:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_PREFETCH:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE: return true;
    default: return false;
    }
  }

  // True if Op preserves all guest SRA registers when it completes normally (used
  // only for forward intra-block SRA value tracking; faulting ops still act as
  // barriers against backward dead-store elimination).
  bool IsSRAPreservingForForwarding(IROps Op) {
    if (IsNonFaultingSRAPreservingOp(Op)) {
      return true;
    }
    if (IsDisqualifyingClobberOp(Op)) {
      return false;
    }
    if (!IR::HasSideEffects(Op)) {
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
    case OP_PUSH:
    case OP_POP:
    case OP_POPTWO:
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
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_SWITCHJUMP: return true;
    default: return false;
    }
  }

  constexpr uint32_t X87TopOffset = offsetof(Core::CPUState, flags) + X86State::X87FLAG_TOP_LOC;
  constexpr uint32_t X87Stride = sizeof(Core::CPUState::mm[0]);

  bool IsX87SlotAddress(const IRListView& View, const IROp_FormContextAddress* Addr) {
    if (Addr->Stride != X87Stride || Addr->Header.Size != OpSize::i64Bit || !IsValidDynamicArg(View, Addr->Index)) {
      return false;
    }
    const auto* Index = View.GetOp<IROp_Header>(Addr->Index);
    if (Index->Op == OP_LOADCONTEXT) {
      const auto* Load = Index->C<IROp_LoadContext>();
      return Index->Size == OpSize::i8Bit && Load->Class == RegClass::GPR && Load->Offset == X87TopOffset;
    }
    // x87 stack offsets wrap with (TOP + offset) & 7.
    if (Index->Op == OP_AND && Index->Size == OpSize::i32Bit) {
      const auto Mask = Index->Args[1];
      return !Mask.IsInvalid() && !Mask.IsImmediate() && View.GetOp<IROp_Header>(Mask)->Op == OP_INLINECONSTANT &&
             View.GetOp<IROp_InlineConstant>(Mask)->Constant == 7;
    }
    return false;
  }

  template<typename MemOp>
  bool IsX87SlotAccess(const IRListView& View, const MemOp* Mem) {
    return Mem->Class == RegClass::FPR && (Mem->Header.Size == OpSize::i64Bit || Mem->Header.Size == OpSize::i128Bit) &&
           Mem->OffsetType == MemOffsetType::SXTX && Mem->OffsetScale == 1 && !Mem->Offset.IsInvalid() && !Mem->Offset.IsImmediate() &&
           View.GetOp<IROp_Header>(Mem->Offset)->Op == OP_INLINECONSTANT &&
           View.GetOp<IROp_InlineConstant>(Mem->Offset)->Constant == offsetof(Core::CPUState, mm);
  }

  // Strict allowlist of non-volatile guest context fields eligible for read-only LICM.
  // Explicitly excludes CPUState::avx_high (handled by AVXHighPromotion).
  // mxcsr and FCW are only eligible when FPCRModified is false across the loop region.
  bool IsSafeHoistableContextRange(uint32_t Offset, uint32_t ByteSize, bool FPCRModified) {
    if (ByteSize == 0) {
      return false;
    }
    const uint32_t End = Offset + ByteSize;
    if (End < Offset) {
      return false;
    }

    using CPUState = FEXCore::Core::CPUState;
    constexpr uint32_t AvxHighBegin = offsetof(CPUState, avx_high);
    constexpr uint32_t AvxHighEnd = AvxHighBegin + sizeof(CPUState::avx_high);
    if (Offset < AvxHighEnd && AvxHighBegin < End) {
      return false;
    }

    auto Within = [&](uint32_t FieldBegin, uint32_t FieldSize) {
      return Offset >= FieldBegin && End <= FieldBegin + FieldSize;
    };

    if (Within(offsetof(CPUState, fs_cached), sizeof(CPUState::fs_cached)) || Within(offsetof(CPUState, gs_cached), sizeof(CPUState::gs_cached)) ||
        Within(offsetof(CPUState, es_cached), sizeof(CPUState::es_cached)) || Within(offsetof(CPUState, cs_cached), sizeof(CPUState::cs_cached)) ||
        Within(offsetof(CPUState, ss_cached), sizeof(CPUState::ss_cached)) || Within(offsetof(CPUState, ds_cached), sizeof(CPUState::ds_cached)) ||
        Within(offsetof(CPUState, mm), sizeof(CPUState::mm)) || Within(offsetof(CPUState, segment_arrays), sizeof(CPUState::segment_arrays))) {
      return true;
    }

    if (!FPCRModified && (Within(offsetof(CPUState, mxcsr), sizeof(CPUState::mxcsr)) || Within(offsetof(CPUState, FCW), sizeof(CPUState::FCW)))) {
      return true;
    }

    return false;
  }

  bool IsFloatElemSize(OpSize Size) {
    return Size == OpSize::i16Bit || Size == OpSize::i32Bit || Size == OpSize::i64Bit;
  }

  bool OverlapsFPCRContext(uint32_t Offset, uint32_t ByteSize) {
    if (ByteSize == 0) {
      return false;
    }
    const uint32_t End = Offset + ByteSize;
    if (End < Offset) {
      return true;
    }
    using CPUState = FEXCore::Core::CPUState;
    constexpr uint32_t MxcsrBegin = offsetof(CPUState, mxcsr);
    constexpr uint32_t MxcsrEnd = MxcsrBegin + sizeof(CPUState::mxcsr);
    constexpr uint32_t FcwBegin = offsetof(CPUState, FCW);
    constexpr uint32_t FcwEnd = FcwBegin + sizeof(CPUState::FCW);
    return (Offset < MxcsrEnd && MxcsrBegin < End) || (Offset < FcwEnd && FcwBegin < End);
  }

  bool IsCommutativeIntOp(IROps Op) {
    switch (Op) {
    case OP_ADD:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_MUL:
    case OP_UMUL:
    case OP_SMULL:
    case OP_UMULL:
    case OP_MULADD:
    case OP_MULSUB:
    case OP_SMULADDL:
    case OP_SMULSUBL:
    case OP_UMULADDL:
    case OP_UMULSUBL:
    case OP_MULH:
    case OP_UMULH:
    case OP_SMIN:
    case OP_SMAX:
    case OP_UMIN:
    case OP_UMAX:
    case OP_VADD:
    case OP_VMUL:
    case OP_VAND:
    case OP_VOR:
    case OP_VXOR:
    case OP_VUMIN:
    case OP_VUMAX:
    case OP_VSMIN:
    case OP_VSMAX:
    case OP_VCMPEQ:
    case OP_VCMPTST:
    case OP_VUQADD:
    case OP_VSQADD:
    case OP_VURAVG:
    case OP_VUABD:
    case OP_VUABDL:
    case OP_VUSAD8:
    case OP_VUMULL:
    case OP_VSMULL:
    case OP_VUMULL2:
    case OP_VSMULL2:
    case OP_VUMULH:
    case OP_VSMULH:
    case OP_VSQDMULH:
    case OP_VXAR: return true;
    default: return false;
    }
  }

  // Strict allowlist of pure, non-flag-setting, non-faulting ops eligible for LICM.
  // FPCR-sensitive floating-point ops (dependent on FPCR.RMode / FZ / FIZ) are only
  // eligible when FPCRModified is false across the hoisted region.
  bool IsPureHoistableOp(const IROp_Header* IROp, bool FPCRModified) {
    switch (IROp->Op) {
    case OP_ADD:
    case OP_SUB:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_ANDN:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ROR:
    case OP_MUL:
    case OP_UMUL:
    case OP_SMULL:
    case OP_UMULL:
    case OP_MULADD:
    case OP_MULSUB:
    case OP_SMULADDL:
    case OP_SMULSUBL:
    case OP_UMULADDL:
    case OP_UMULSUBL:
    case OP_NOT:
    case OP_BFE:
    case OP_SBFE:
    case OP_ADDSHIFT:
    case OP_SUBSHIFT:
    case OP_ANDSHIFT:
    case OP_XORSHIFT:
    case OP_XORNSHIFT:
    case OP_ORLSHL:
    case OP_ORLSHR:
    case OP_ORNROR:
    case OP_VDUPFROMGPR:
    case OP_VCASTFROMGPR:
    case OP_VLOADTWOGPRS:
    case OP_VINSGPR:
    case OP_VEXTRACTTOGPR:
    case OP_VDUPELEMENT:
    case OP_VAND:
    case OP_VOR:
    case OP_VXOR:
    case OP_VANDN:
    case OP_VORN:
    case OP_VNOT: return true;
    case OP_PARITY: return IROp->Size == OpSize::i32Bit;
    case OP_MASKGENERATEFROMBITWIDTH: return IROp->Size == OpSize::i64Bit;
    case OP_CRC32: {
      const auto SrcSize = IROp->C<IROp_CRC32>()->SrcSize;
      return IROp->Size == OpSize::i32Bit &&
             (SrcSize == OpSize::i8Bit || SrcSize == OpSize::i16Bit || SrcSize == OpSize::i32Bit || SrcSize == OpSize::i64Bit);
    }
    case OP_PDEP:
    case OP_PEXT:
      // Only constant-mask (InlineConst) forms are inline/branchless/zero-NZCV; checked in TryInternNode.
      return IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit;
    case OP_PCLMUL:
    case OP_VAESENC:
    case OP_VAESENCLAST:
    case OP_VAESDEC:
    case OP_VAESDECLAST:
    case OP_VUSAD8:
    case OP_VUSDOT:
    case OP_VSDOT:
    case OP_VXAR:
    case OP_VBLENDIMM: return IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit;
    case OP_VAESIMC:
    case OP_VAESKEYGENASSIST:
    case OP_VSHA1C:
    case OP_VSHA1M:
    case OP_VSHA1P:
    case OP_VSHA1SU0:
    case OP_VSHA1SU1:
    case OP_VSHA256H:
    case OP_VSHA256H2:
    case OP_VSHA256U0:
    case OP_VSHA256U1:
    case OP_VUABD: return IROp->Size == OpSize::i128Bit;
    case OP_VSHA1H: return IROp->Size == OpSize::i32Bit;
    case OP_VMLAELEMENT:
      return IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i32Bit && IROp->C<IROp_VMLAElement>()->Index < 4;
    case OP_VMLSELEMENT:
      return IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i32Bit && IROp->C<IROp_VMLSElement>()->Index < 4;
    case OP_VMULELEMENT:
      return IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i32Bit && IROp->C<IROp_VMulElement>()->Index < 4;
    case OP_VSMLAL:
    case OP_VSMLAL2: return IROp->Size == OpSize::i128Bit && IROp->ElementSize >= OpSize::i16Bit && IROp->ElementSize <= OpSize::i64Bit;
    case OP_VPOPCOUNT: return (IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit) && IROp->ElementSize == OpSize::i8Bit;
    case OP_VUMAXP: return IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit;
    case OP_VSQDMULH: return IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit;
    case OP_VUADDLP:
    case OP_VUABAL: return IROp->Size == OpSize::i128Bit && IROp->ElementSize >= OpSize::i16Bit && IROp->ElementSize <= OpSize::i64Bit;
    case OP_POPCOUNT:
      return IROp->Size == OpSize::i8Bit || IROp->Size == OpSize::i16Bit || IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit;
    case OP_FINDTRAILINGZEROES:
    case OP_COUNTLEADINGZEROES:
    case OP_REV: return IROp->Size == OpSize::i16Bit || IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit;
    case OP_ASHR:
    case OP_RBIT:
    case OP_MULH:
    case OP_UMULH:
    case OP_ABS:
    case OP_SMIN:
    case OP_SMAX:
    case OP_UMIN:
    case OP_UMAX:
    case OP_BFI:
    case OP_BFXIL:
    case OP_EXTR: return IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit;
    case OP_VBSL:
    case OP_VTBL1:
    case OP_VTBL2:
    case OP_VTBX1:
    case OP_VFCOPYSIGN: return IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit;
    case OP_VMLA: return IROp->Size == OpSize::i128Bit;
    case OP_VMLS: return IROp->Size == OpSize::i128Bit && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit;
    case OP_VBLENDMASK:
    case OP_VEOR3:
    case OP_VBCAX: return IROp->Size == OpSize::i128Bit;
    case OP_VMOV:
    case OP_VNEG:
    case OP_VABS:
    case OP_VADD:
    case OP_VSUB:
    case OP_VMUL:
    case OP_VADDP:
    case OP_VUMIN:
    case OP_VUMAX:
    case OP_VSMIN:
    case OP_VSMAX:
    case OP_VUQADD:
    case OP_VUQSUB:
    case OP_VSQADD:
    case OP_VSQSUB:
    case OP_VUMULH:
    case OP_VSMULH:
    case OP_VURAVG:
    case OP_VADDV:
    case OP_VUMINV:
    case OP_VUMAXV:
    case OP_VUSHL:
    case OP_VSSHL:
    case OP_VUSHR:
    case OP_VSSHR:
    case OP_VUSHLS:
    case OP_VUSHRS:
    case OP_VSSHRS:
    case OP_VUSHRSWIDE:
    case OP_VSSHRSWIDE:
    case OP_VUSHLSWIDE:
    case OP_VSRSHR:
    case OP_VSQSHL:
    case OP_VUQSHL:
    case OP_VCMPEQZ:
    case OP_VCMPEQ:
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
    case OP_VREV32:
    case OP_VREV64:
    case OP_VINSELEMENT:
    case OP_VEXTR:
    case OP_VANDIMM:
      // 256-bit SVE integer comparisons and VInsElement touch NZCV/predicates; <= 128-bit AdvSIMD ops are pure.
      return IROp->Size != OpSize::i256Bit;
    case OP_VSHLI: return IROp->Size != OpSize::i256Bit && IROp->C<IROp_VShlI>()->BitShift > 0;
    case OP_VUSHRI:
      return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i64Bit &&
             IROp->C<IROp_VUShrI>()->BitShift > 0;
    case OP_VSSHRI:
      return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i64Bit &&
             IROp->C<IROp_VSShrI>()->BitShift > 0;
    case OP_VUSHRNI:
    case OP_VSQXTN:
    case OP_VSQXTN2:
    case OP_VSQXTNPAIR:
    case OP_VSQXTUN:
    case OP_VSQXTUN2:
    case OP_VSQXTUNPAIR: return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit;
    case OP_VUSHRNI2:
      return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit &&
             IROp->C<IROp_VUShrNI2>()->BitShift > 0 && IROp->C<IROp_VUShrNI2>()->BitShift <= IR::OpSizeAsBits(IROp->ElementSize << 1);
    case OP_VRSHRN:
      return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit &&
             IROp->C<IROp_VRSHRN>()->BitShift > 0 && IROp->C<IROp_VRSHRN>()->BitShift <= IR::OpSizeAsBits(IROp->ElementSize << 1);
    case OP_VRSHRNPAIR:
      return (IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) && IROp->ElementSize >= OpSize::i8Bit &&
             IROp->ElementSize <= OpSize::i32Bit && IROp->C<IROp_VRSHRNPair>()->BitShift > 0 &&
             IROp->C<IROp_VRSHRNPair>()->BitShift <= IR::OpSizeAsBits(IROp->ElementSize << 1);
    case OP_VSXTL:
    case OP_VSXTL2:
    case OP_VUXTL:
    case OP_VUXTL2:
    case OP_VSSHLL:
    case OP_VSSHLL2:
    case OP_VUMULL:
    case OP_VSMULL:
    case OP_VUMULL2:
    case OP_VSMULL2:
    case OP_VSADDLP:
    case OP_VSADALP:
    case OP_VUABDL: return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i16Bit && IROp->ElementSize <= OpSize::i64Bit;
    case OP_NEG:
      // Conditional OP_NEG reads NZCV; only unconditional Neg is pure.
      return IROp->C<IROp_Neg>()->Cond == CondClass::AL;
    // Bitwise FP sign operations do not read FPCR.RMode / FZ / FIZ.
    case OP_VFABS: return (IROp->Size == IROp->ElementSize || IROp->Size == OpSize::i128Bit) && IsFloatElemSize(IROp->ElementSize);
    case OP_VFNEG: return IROp->Size != OpSize::i256Bit && IsFloatElemSize(IROp->ElementSize);
    // Rounding-mode / FPCR-sensitive floating-point ops (<= 128-bit AdvSIMD / scalar; zero NZCV clobbers).
    case OP_VFADD:
    case OP_VFSUB:
    case OP_VFMUL:
    case OP_VFMLA:
    case OP_VFMLS:
    case OP_VFNMLA:
    case OP_VFNMLS:
    case OP_VECTOR_STOF:
    case OP_VECTOR_FTOZS:
      return !FPCRModified && IsFloatElemSize(IROp->ElementSize) &&
             (IROp->Size == IROp->ElementSize || IROp->Size == OpSize::i128Bit ||
              (IROp->Size == OpSize::i64Bit && IROp->ElementSize < OpSize::i64Bit));
    case OP_VFDIV:
    case OP_VFSQRT:
    case OP_VFCMPEQ:
    case OP_VFCMPNEQ:
    case OP_VFCMPLT:
    case OP_VFCMPGT:
    case OP_VFCMPLE:
    case OP_VFCMPORD:
    case OP_VFCMPUNO:
    case OP_VECTOR_FTOI:
      return !FPCRModified && IsFloatElemSize(IROp->ElementSize) && (IROp->Size == IROp->ElementSize || IROp->Size == OpSize::i128Bit);
    case OP_VFRSQRT:
    case OP_VFRECP:
      return !FPCRModified && IsFloatElemSize(IROp->ElementSize) &&
             (IROp->Size == IROp->ElementSize || IROp->Size == OpSize::i128Bit ||
              (IROp->Size == OpSize::i64Bit && IROp->ElementSize == OpSize::i32Bit));
    case OP_VFADDP:
      return !FPCRModified && ((IROp->Size == OpSize::i64Bit && (IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit)) ||
                               (IROp->Size == OpSize::i128Bit && IsFloatElemSize(IROp->ElementSize)));
    case OP_VFADDV:
      return !FPCRModified && ((IROp->Size == OpSize::i64Bit && IROp->ElementSize == OpSize::i32Bit) ||
                               (IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)));
    case OP_VFMAX:
    case OP_VFMIN:
      // Scalar VFMin/VFMax are forbidden by backend assert; 128-bit vector forms use AdvSIMD fmin/fmax or fcmgt+bit/bif.
      return !FPCRModified && IROp->Size == OpSize::i128Bit && IsFloatElemSize(IROp->ElementSize);
    case OP_VFMULELEMENT:
      return !FPCRModified && IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
             IROp->C<IROp_VFMulElement>()->Index < 16U / IR::OpSizeToSize(IROp->ElementSize);
    case OP_VFMLAELEMENT:
      return !FPCRModified && IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
             IROp->C<IROp_VFMLAElement>()->Index < 16U / IR::OpSizeToSize(IROp->ElementSize);
    case OP_VFMLSELEMENT:
      return !FPCRModified && IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
             IROp->C<IROp_VFMLSElement>()->Index < 16U / IR::OpSizeToSize(IROp->ElementSize);
    case OP_VFNMLAELEMENT:
      return !FPCRModified && IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
             IROp->C<IROp_VFNMLAElement>()->Index < 16U / IR::OpSizeToSize(IROp->ElementSize);
    case OP_VFNMLSELEMENT:
      return !FPCRModified && IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
             IROp->C<IROp_VFNMLSElement>()->Index < 16U / IR::OpSizeToSize(IROp->ElementSize);
    case OP_VFADDSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFAddScalarInsert>()->ZeroUpperBits;
    case OP_VFSUBSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFSubScalarInsert>()->ZeroUpperBits;
    case OP_VFMULSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFMulScalarInsert>()->ZeroUpperBits;
    case OP_VFDIVSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFDivScalarInsert>()->ZeroUpperBits;
    case OP_VFSQRTSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFSqrtScalarInsert>()->ZeroUpperBits;
    case OP_VFRSQRTSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFRSqrtScalarInsert>()->ZeroUpperBits;
    case OP_VFRECPSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFRecpScalarInsert>()->ZeroUpperBits;
    case OP_VFMLASCALARINSERT:
    case OP_VFMLSSCALARINSERT:
    case OP_VFNMLASCALARINSERT:
    case OP_VFNMLSSCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize);
    case OP_VFTOFSCALARINSERT: {
      const auto* Op = IROp->C<IROp_VFToFScalarInsert>();
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             IsFloatElemSize(Op->SrcElementSize) && Op->SrcElementSize != IROp->ElementSize && !Op->ZeroUpperBits;
    }
    case OP_VSTOFGPRINSERT: {
      const auto* Op = IROp->C<IROp_VSToFGPRInsert>();
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             (Op->SrcElementSize == OpSize::i32Bit || Op->SrcElementSize == OpSize::i64Bit) && !Op->ZeroUpperBits;
    }
    case OP_VSTOFVECTORINSERT: {
      const auto* Op = IROp->C<IROp_VSToFVectorInsert>();
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) &&
             (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
             (!Op->HasTwoElements || IROp->ElementSize == OpSize::i32Bit) && !Op->ZeroUpperBits;
    }
    case OP_VFTOISCALARINSERT:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !IROp->C<IROp_VFToIScalarInsert>()->ZeroUpperBits;
    case OP_VFCMPSCALARINSERT: {
      const auto* Op = IROp->C<IROp_VFCMPScalarInsert>();
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == IROp->ElementSize) && IsFloatElemSize(IROp->ElementSize) &&
             !Op->ZeroUpperBits && FEXCore::ToUnderlying(Op->Op) < 6U;
    }
    case OP_FLOAT_FROMGPR_S: {
      const auto* Op = IROp->C<IROp_Float_FromGPR_S>();
      return !FPCRModified && IsFloatElemSize(IROp->Size) && IROp->ElementSize == IROp->Size &&
             (Op->SrcElementSize == OpSize::i32Bit || Op->SrcElementSize == OpSize::i64Bit);
    }
    case OP_FLOAT_FTOF: {
      const auto* Op = IROp->C<IROp_Float_FToF>();
      return !FPCRModified && IsFloatElemSize(IROp->Size) && IROp->ElementSize == IROp->Size && IsFloatElemSize(Op->SrcElementSize) &&
             Op->SrcElementSize != IROp->Size;
    }
    case OP_FLOAT_TOGPR_ZS: {
      const auto* Op = IROp->C<IROp_Float_ToGPR_ZS>();
      return !FPCRModified && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) &&
             (Op->SrcElementSize == OpSize::i32Bit || Op->SrcElementSize == OpSize::i64Bit);
    }
    case OP_VECTOR_FTOF: {
      const auto* Op = IROp->C<IROp_Vector_FToF>();
      const uint16_t Conv = (IR::OpSizeToSize(IROp->ElementSize) << 8) | IR::OpSizeToSize(Op->SrcElementSize);
      return !FPCRModified && IROp->Size != OpSize::i256Bit && (Conv == 0x0402 || Conv == 0x0804 || Conv == 0x0204 || Conv == 0x0408);
    }
    case OP_VFCVTL2:
      return !FPCRModified && IROp->Size != OpSize::i256Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit);
    case OP_VFCVTN2:
      return !FPCRModified && IROp->Size != OpSize::i256Bit && (IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit);
    case OP_VECTOR_F64TOI32: return !FPCRModified && IROp->Size == OpSize::i128Bit;
    case OP_VECTOR_FTOISIZED:
      return !FPCRModified && IsFloatElemSize(IROp->ElementSize) &&
             (IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit);
    case OP_VECTOR_FTOFINTERLEAVED:
      return !FPCRModified && (IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) && IROp->ElementSize == OpSize::i32Bit &&
             IROp->C<IROp_Vector_FToFInterleaved>()->SrcElementSize == OpSize::i16Bit;
    case OP_VBFCVTN:
    case OP_VBFCVTN2: return !FPCRModified && IROp->Size != OpSize::i256Bit;
    case OP_VFRECPPRECISION:
    case OP_VFRSQRTPRECISION:
      return !FPCRModified && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) && IROp->ElementSize == OpSize::i32Bit;
    case OP_VFCADD:
      return !FPCRModified && IsFloatElemSize(IROp->ElementSize) &&
             (IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) &&
             (IROp->C<IROp_VFCADD>()->Rotate == 90 || IROp->C<IROp_VFCADD>()->Rotate == 270);
    default: return false;
    }
  }

  uint32_t PureOpCost(IROps Op) {
    switch (Op) {
    case OP_VFDIV:
    case OP_VFDIVSCALARINSERT:
    case OP_VFSQRT:
    case OP_VFSQRTSCALARINSERT: return 6;
    case OP_VBLENDIMM:
    case OP_VUSHRSWIDE:
    case OP_VSSHRSWIDE:
    case OP_VUSHLSWIDE:
    case OP_PDEP:
    case OP_PEXT:
    case OP_VAESKEYGENASSIST:
    case OP_VFRECPPRECISION:
    case OP_VFRSQRTPRECISION: return 4;
    case OP_VFRSQRT:
    case OP_VFRSQRTSCALARINSERT:
    case OP_VFRECP:
    case OP_VFRECPSCALARINSERT:
    case OP_VFMLA:
    case OP_VFMLS:
    case OP_VFNMLA:
    case OP_VFNMLS:
    case OP_VFMLASCALARINSERT:
    case OP_VFMLSSCALARINSERT:
    case OP_VFNMLASCALARINSERT:
    case OP_VFNMLSSCALARINSERT:
    case OP_VFMLAELEMENT:
    case OP_VFMLSELEMENT:
    case OP_VFNMLAELEMENT:
    case OP_VFNMLSELEMENT:
    case OP_VECTOR_STOF:
    case OP_FLOAT_FROMGPR_S:
    case OP_VSTOFGPRINSERT:
    case OP_VSTOFVECTORINSERT:
    case OP_VECTOR_FTOZS:
    case OP_FLOAT_TOGPR_ZS:
    case OP_VECTOR_F64TOI32:
    case OP_PARITY:
    case OP_MASKGENERATEFROMBITWIDTH:
    case OP_CRC32:
    case OP_PCLMUL:
    case OP_VAESIMC:
    case OP_VAESENC:
    case OP_VAESENCLAST:
    case OP_VAESDEC:
    case OP_VAESDECLAST:
    case OP_VSHA1H:
    case OP_VSHA1C:
    case OP_VSHA1M:
    case OP_VSHA1P:
    case OP_VSHA1SU0:
    case OP_VSHA1SU1:
    case OP_VSHA256H:
    case OP_VSHA256H2:
    case OP_VSHA256U0:
    case OP_VSHA256U1: return 3;
    case OP_VFADD:
    case OP_VFADDSCALARINSERT:
    case OP_VFADDP:
    case OP_VFADDV:
    case OP_VFSUB:
    case OP_VFSUBSCALARINSERT:
    case OP_VFMUL:
    case OP_VFMULSCALARINSERT:
    case OP_VFMULELEMENT:
    case OP_VFMAX:
    case OP_VFMIN:
    case OP_FLOAT_FTOF:
    case OP_VECTOR_FTOF:
    case OP_VFTOFSCALARINSERT:
    case OP_VFCVTL2:
    case OP_VFCVTN2:
    case OP_VECTOR_FTOI:
    case OP_VFTOISCALARINSERT:
    case OP_VECTOR_FTOISIZED:
    case OP_VECTOR_FTOFINTERLEAVED:
    case OP_VBFCVTN:
    case OP_VBFCVTN2:
    case OP_VFCADD:
    case OP_VFCMPEQ:
    case OP_VFCMPNEQ:
    case OP_VFCMPLT:
    case OP_VFCMPGT:
    case OP_VFCMPLE:
    case OP_VFCMPORD:
    case OP_VFCMPUNO:
    case OP_VFCMPSCALARINSERT:
    case OP_VLOADTWOGPRS:
    case OP_VMLA:
    case OP_VMLS:
    case OP_VMLAELEMENT:
    case OP_VMLSELEMENT:
    case OP_VMULELEMENT:
    case OP_VSMLAL:
    case OP_VSMLAL2:
    case OP_VPOPCOUNT:
    case OP_VUMAXP:
    case OP_VMUL:
    case OP_VUMULL:
    case OP_VSMULL:
    case OP_VUMULL2:
    case OP_VSMULL2:
    case OP_VUMULH:
    case OP_VSMULH:
    case OP_VSQDMULH:
    case OP_VUSAD8:
    case OP_VUSDOT:
    case OP_VSDOT:
    case OP_VADDV:
    case OP_VUMINV:
    case OP_VUMAXV:
    case OP_VUSHL:
    case OP_VSSHL:
    case OP_VUSHR:
    case OP_VSSHR:
    case OP_VUSHLS:
    case OP_VUSHRS:
    case OP_VSSHRS:
    case OP_VSQXTNPAIR:
    case OP_VSQXTUNPAIR:
    case OP_VRSHRNPAIR:
    case OP_VXAR:
    case OP_MUL:
    case OP_UMUL:
    case OP_SMULL:
    case OP_UMULL:
    case OP_MULADD:
    case OP_MULSUB:
    case OP_SMULADDL:
    case OP_SMULSUBL:
    case OP_UMULADDL:
    case OP_UMULSUBL:
    case OP_MULH:
    case OP_UMULH:
    case OP_POPCOUNT:
    case OP_FINDTRAILINGZEROES:
    case OP_COUNTLEADINGZEROES:
    case OP_BFI:
    case OP_BFXIL:
    case OP_VINSELEMENT:
    case OP_VTBL1:
    case OP_VTBL2:
    case OP_VTBX1:
    case OP_VBLENDMASK:
    case OP_VFCOPYSIGN: return 2;
    default: return 1;
    }
  }
} // namespace

bool LoopInvariantHoister::Run(IREmitter* IREmit, const LoopInvariantHoistConfig& Config) {
  FEXCORE_PROFILE_SCOPED("PassManager::LICM");

  AnyHoisted = false;

  auto View = IREmit->ViewIR();
  uint32_t BlockCount = View.GetHeader()->BlockCount;
  if (BlockCount < 2 || (Config.NumDynamicGPRs <= 2 && Config.NumDynamicFPRs <= 2)) {
    return false;
  }

  // Fast acyclic pre-scan: avoid initializing CFG scratch vectors when no block
  // terminator targets a previously visited block (back-edge).
  if (BlockCount <= 64) {
    uint64_t SeenMask = 0ULL;
    bool FoundBackEdge = false;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BlockIROp->ID;
      if (ID < 64) {
        SeenMask |= (1ULL << ID);
      }
      if (BlockIROp->Begin.IsInvalid() || BlockIROp->Last.IsInvalid() || BlockIROp->Last == BlockIROp->Begin) {
        continue;
      }
      auto It = View.at(BlockIROp->Last);
      auto [LastNode, LastOp] = It();
      if (LastOp->Op == OP_ENDBLOCK) {
        if (It == View.at(BlockIROp->Begin)) {
          continue;
        }
        --It;
      }
      auto [ExitNode, ExitOp] = It();
      if (ExitOp->Op == OP_JUMP) {
        const auto Target = ExitOp->C<IROp_Jump>()->TargetBlock;
        if (!Target.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(Target)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
      } else if (ExitOp->Op == OP_CONDJUMP) {
        const auto* CJ = ExitOp->C<IROp_CondJump>();
        if (!CJ->TrueBlock.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(CJ->TrueBlock)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
        if (!CJ->FalseBlock.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
      } else if (ExitOp->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = ExitOp->C<IROp_SwitchJump>();
        for (const auto Target : View.GetSwitchJumpTargets(SwitchOp)) {
          if (!Target.IsInvalid()) {
            const uint32_t Dst = View.GetOp<IROp_CodeBlock>(Target)->ID;
            if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
              FoundBackEdge = true;
              break;
            }
          }
        }
        if (!FoundBackEdge && !SwitchOp->FallbackBlock.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
        if (FoundBackEdge) {
          break;
        }
      }
    }
    if (!FoundBackEdge) {
      return false;
    }
  }

  OrderedNode* LastBlockNode = nullptr;

  auto BuildCFG = [&]() -> bool {
    View = IREmit->ViewIR();
    BlockCount = View.GetHeader()->BlockCount;

    BlockNodes.assign(BlockCount, nullptr);
    BlockTerminators.assign(BlockCount, nullptr);
    BlockOrder.assign(BlockCount, ~0U);
    BlockEntryPoint.assign(BlockCount, 0);
    IsCallReturnBlock.assign(BlockCount, 0);
    SuccHead.assign(BlockCount, ~0U);
    SuccEdges.clear();
    PredHead.assign(BlockCount, ~0U);
    PredEdges.clear();
    BackEdges.clear();
    CandidateHeaders.clear();
    LastBlockNode = nullptr;

    uint32_t Order = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BlockIROp->ID;
      BlockNodes[ID] = BlockNode;
      BlockOrder[ID] = Order++;
      BlockEntryPoint[ID] = BlockIROp->EntryPoint ? 1 : 0;
      LastBlockNode = BlockNode;
    }

    auto AddEdge = [&](uint32_t Src, uint32_t Dst) {
      if (Dst >= BlockCount || BlockNodes[Dst] == nullptr) {
        return;
      }
      for (uint32_t Edge = SuccHead[Src]; Edge != ~0U; Edge = SuccEdges[Edge].Next) {
        if (SuccEdges[Edge].Dst == Dst) {
          return;
        }
      }
      const uint32_t SuccIdx = static_cast<uint32_t>(SuccEdges.size());
      SuccEdges.push_back({Dst, SuccHead[Src]});
      SuccHead[Src] = SuccIdx;
      const uint32_t EdgeIdx = static_cast<uint32_t>(PredEdges.size());
      PredEdges.push_back({Src, PredHead[Dst]});
      PredHead[Dst] = EdgeIdx;

      if (BlockOrder[Dst] <= BlockOrder[Src]) {
        BackEdges.emplace_back(Src, Dst);
      }
    };

    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BlockIROp->ID;
      if (BlockIROp->Begin.IsInvalid() || BlockIROp->Last.IsInvalid() || BlockIROp->Last == BlockIROp->Begin) {
        continue;
      }

      auto It = View.at(BlockIROp->Last);
      auto [LastNode, LastOp] = It();
      if (LastOp->Op == OP_ENDBLOCK) {
        if (It == View.at(BlockIROp->Begin)) {
          continue;
        }
        --It;
      }
      auto [ExitNode, ExitOp] = It();
      BlockTerminators[ID] = ExitNode;

      if (ExitOp->Op == OP_JUMP) {
        const auto* Jump = ExitOp->C<IROp_Jump>();
        if (!Jump->TargetBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(Jump->TargetBlock)->ID);
        }
      } else if (ExitOp->Op == OP_CONDJUMP) {
        const auto* CondJump = ExitOp->C<IROp_CondJump>();
        if (!CondJump->TrueBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(CondJump->TrueBlock)->ID);
        }
        if (!CondJump->FalseBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(CondJump->FalseBlock)->ID);
        }
      } else if (ExitOp->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = ExitOp->C<IROp_SwitchJump>();
        for (const auto Target : View.GetSwitchJumpTargets(SwitchOp)) {
          if (!Target.IsInvalid()) {
            AddEdge(ID, View.GetOp<IROp_CodeBlock>(Target)->ID);
          }
        }
        if (!SwitchOp->FallbackBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID);
        }
      } else if (ExitOp->Op == OP_EXITFUNCTION) {
        const auto* ExitFn = ExitOp->C<IROp_ExitFunction>();
        if (!ExitFn->CallReturnBlock.IsInvalid()) {
          const uint32_t RetID = View.GetOp<IROp_CodeBlock>(ExitFn->CallReturnBlock)->ID;
          if (RetID < BlockCount) {
            IsCallReturnBlock[RetID] = 1;
          }
        }
      }
    }

    return !BackEdges.empty();
  };

  if (!BuildCFG()) {
    return false;
  }

  // Compute natural loop for a candidate header on the current CFG and verify it is a
  // single-entry natural loop with no external entry points inside the loop body.
  auto DiscoverNaturalLoop = [&](uint32_t HeaderID) -> bool {
    if (HeaderID == 0 || HeaderID >= BlockCount || BlockNodes[HeaderID] == nullptr || BlockEntryPoint[HeaderID] || IsCallReturnBlock[HeaderID]) {
      return false;
    }

    if (InLoopStamp.size() < BlockCount) {
      InLoopStamp.resize(BlockCount, 0U);
    }
    ++CurrentLoopStamp;
    if (CurrentLoopStamp == 0) {
      std::fill(InLoopStamp.begin(), InLoopStamp.end(), 0U);
      CurrentLoopStamp = 1;
    }

    LoopBlocks.clear();
    WorkQueue.clear();
    OutsidePreds.clear();

    InLoopStamp[HeaderID] = CurrentLoopStamp;
    LoopBlocks.push_back(HeaderID);

    bool HasBackEdge = false;
    for (const auto& [Latch, Target] : BackEdges) {
      if (Target != HeaderID) {
        continue;
      }
      HasBackEdge = true;
      if (InLoopStamp[Latch] != CurrentLoopStamp) {
        InLoopStamp[Latch] = CurrentLoopStamp;
        LoopBlocks.push_back(Latch);
        WorkQueue.push_back(Latch);
      }
    }
    if (!HasBackEdge) {
      return false;
    }

    size_t Head = 0;
    while (Head < WorkQueue.size()) {
      const uint32_t Cur = WorkQueue[Head++];
      for (uint32_t Edge = PredHead[Cur]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
        const uint32_t Pred = PredEdges[Edge].Pred;
        if (InLoopStamp[Pred] != CurrentLoopStamp) {
          InLoopStamp[Pred] = CurrentLoopStamp;
          LoopBlocks.push_back(Pred);
          WorkQueue.push_back(Pred);
        }
      }
    }

    // Verify single entry: no block other than HeaderID may be an entry point or have a pred outside the loop.
    for (uint32_t B : LoopBlocks) {
      if (B == HeaderID) {
        continue;
      }
      if (B == 0 || BlockEntryPoint[B] || IsCallReturnBlock[B]) {
        return false;
      }
      for (uint32_t Edge = PredHead[B]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
        if (InLoopStamp[PredEdges[Edge].Pred] != CurrentLoopStamp) {
          return false;
        }
      }
    }

    // Verify HeaderID actually reaches every block in LoopBlocks inside LoopBlocks (and stays
    // inside LoopBlocks on at least one outgoing edge). Without this, an acyclic backward branch
    // from an unreachable or disconnected subgraph could pass the single-entry pred check even
    // though HeaderID never reaches it.
    if (ReachStamp.size() < BlockCount) {
      ReachStamp.resize(BlockCount, 0U);
    }
    ++CurrentReachStamp;
    if (CurrentReachStamp == 0) {
      std::fill(ReachStamp.begin(), ReachStamp.end(), 0U);
      CurrentReachStamp = 1;
    }
    WorkQueue.clear();
    ReachStamp[HeaderID] = CurrentReachStamp;
    WorkQueue.push_back(HeaderID);
    bool HeaderHasInLoopSucc = false;
    size_t ReachHead = 0;
    while (ReachHead < WorkQueue.size()) {
      const uint32_t Cur = WorkQueue[ReachHead++];
      for (uint32_t Edge = SuccHead[Cur]; Edge != ~0U; Edge = SuccEdges[Edge].Next) {
        const uint32_t Dst = SuccEdges[Edge].Dst;
        if (InLoopStamp[Dst] != CurrentLoopStamp) {
          continue;
        }
        if (Cur == HeaderID) {
          HeaderHasInLoopSucc = true;
        }
        if (ReachStamp[Dst] != CurrentReachStamp) {
          ReachStamp[Dst] = CurrentReachStamp;
          WorkQueue.push_back(Dst);
        }
      }
    }
    if (!HeaderHasInLoopSucc || WorkQueue.size() != LoopBlocks.size()) {
      return false;
    }

    for (uint32_t Edge = PredHead[HeaderID]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
      const uint32_t Pred = PredEdges[Edge].Pred;
      if (InLoopStamp[Pred] != CurrentLoopStamp) {
        if (std::find(OutsidePreds.begin(), OutsidePreds.end(), Pred) == OutsidePreds.end()) {
          OutsidePreds.push_back(Pred);
        }
      }
    }

    return !OutsidePreds.empty();
  };

  // Deduplicate candidate headers and rank innermost-first by initial loop block count.
  RankedHeaders.clear();
  for (const auto& [Latch, Target] : BackEdges) {
    if (std::find(CandidateHeaders.begin(), CandidateHeaders.end(), Target) == CandidateHeaders.end()) {
      CandidateHeaders.push_back(Target);
    }
  }
  for (uint32_t HeaderID : CandidateHeaders) {
    if (DiscoverNaturalLoop(HeaderID)) {
      RankedHeaders.emplace_back(static_cast<uint32_t>(LoopBlocks.size()), HeaderID);
    }
  }
  if (RankedHeaders.empty()) {
    return false;
  }

  std::sort(RankedHeaders.begin(), RankedHeaders.end(), [](const auto& A, const auto& B) {
    if (A.first != B.first) {
      return A.first < B.first;
    }
    return A.second < B.second;
  });

  // Lazily initialize output buffers only when we have at least one valid natural loop.
  BlockReservedRegs.assign(BlockCount, 0ULL);
  BlockPrePinnedOutMask.assign(BlockCount, 0ULL);
  PrePinnedDefs.clear();
  RawBlockPins.clear();
  ROPageCache.clear();

  const auto* ROQuery = (Config.ReadOnlyQuery && Config.ReadOnlyQuery->IsEnabled()) ? Config.ReadOnlyQuery : nullptr;
  const uint64_t GuestEntry = (ROQuery && ROQuery->GuestEntry != 0) ? ROQuery->GuestEntry : View.GetHeader()->OriginalRIP;

  auto QueryROPage = [&](uint64_t PageBase, bool& OutSameImage) -> bool {
    OutSameImage = false;
    if (!ROQuery || PageBase == 0 || PageBase > UINT64_MAX - FEXCore::Utils::FEX_PAGE_SIZE) {
      return false;
    }
    for (const auto& Cached : ROPageCache) {
      if (Cached.PageBase == PageBase) {
        OutSameImage = Cached.SameImageSection;
        return Cached.IsRO;
      }
    }
    bool SameImg = false;
    const bool IsRO = ROQuery->IsRangeReadOnly(ROQuery->UserData, PageBase, FEXCore::Utils::FEX_PAGE_SIZE, GuestEntry, &SameImg);
    const bool EffectiveSameImg = IsRO && SameImg;
    ROPageCache.push_back({PageBase, IsRO, EffectiveSameImg});
    OutSameImage = EffectiveSameImg;
    return IsRO;
  };

  auto QueryRORange = [&](uint64_t Addr, uint8_t ByteSize, bool& OutAllSameImage) -> bool {
    OutAllSameImage = false;
    if (!ROQuery || ByteSize == 0 || Addr == 0 || Addr > UINT64_MAX - ByteSize) {
      return false;
    }
    const uint64_t FirstPage = Addr & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t LastPage = (Addr + ByteSize - 1U) & FEXCore::Utils::FEX_PAGE_MASK;
    if (FirstPage == 0 || LastPage > UINT64_MAX - FEXCore::Utils::FEX_PAGE_SIZE) {
      return false;
    }
    bool AllSame = true;
    for (uint64_t Page = FirstPage;; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      bool PageSame = false;
      if (!QueryROPage(Page, PageSame)) {
        return false;
      }
      AllSame &= PageSame;
      if (Page == LastPage) {
        break;
      }
    }
    OutAllSameImage = AllSame;
    return true;
  };

  auto RecordEmittedROPages = [&](uint64_t Addr, uint8_t ByteSize, bool AllSameImage) {
    if (!ROQuery || ByteSize == 0) {
      return;
    }
    if (ROQuery->OutHasCrossImageROPage && !AllSameImage) {
      *ROQuery->OutHasCrossImageROPage = true;
    }
    if (ROQuery->OutROCodePages) {
      const uint64_t FirstPage = Addr & FEXCore::Utils::FEX_PAGE_MASK;
      const uint64_t LastPage = (Addr + ByteSize - 1U) & FEXCore::Utils::FEX_PAGE_MASK;
      for (uint64_t Page = FirstPage;; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
        if (std::find(ROQuery->OutROCodePages->begin(), ROQuery->OutROCodePages->end(), Page) == ROQuery->OutROCodePages->end()) {
          ROQuery->OutROCodePages->push_back(Page);
        }
        if (Page == LastPage) {
          break;
        }
      }
    }
  };

  bool AllowPartialGPR = false;
  // Step 1 helper: Scan all ops in a region for disqualifying clobbers, SRA/context writes,
  // FPCR/rounding-mode mutations, pair allocations, and already-reserved registers from inner loops / shared diamonds.
  auto ScanRegionState = [&](const fextl::vector<uint32_t>& Blocks, bool& OutDisqualified, bool& OutAllContextWritten,
                             bool& OutFPCRModified, bool& OutHasPairAllocGPR, uint64_t& OutAlreadyReservedMask, uint32_t& OutMaxPinnedFPRs) {
    OutDisqualified = false;
    OutAllContextWritten = false;
    OutFPCRModified = false;
    OutHasPairAllocGPR = false;
    OutAlreadyReservedMask = 0ULL;
    OutMaxPinnedFPRs = 0U;

    AllowPartialGPR = true;
    SRAWritesGPR.assign(32, 0);
    SRAWritesFPR.assign(32, 0);
    WrittenContextRanges.clear();

    for (uint32_t B : Blocks) {
      // Account for every use of a formed address. Only local x87 slot
      // loads and write-throughs can be proven disjoint from TOP. An escape,
      // even to another block, keeps the full context barrier.
      std::array<OrderedNodeWrapper, 8> SlotAddresses;
      unsigned NumSlots = 0;
      uint64_t UncheckedUses = 0;
      auto MatchSlot = [&](OrderedNodeWrapper Addr) {
        for (unsigned i = 0; i < NumSlots; ++i) {
          if (Addr == SlotAddresses[i]) {
            --UncheckedUses;
            return true;
          }
        }
        return false;
      };
      OutAlreadyReservedMask |= BlockReservedRegs[B] | BlockPrePinnedOutMask[B];
      OutMaxPinnedFPRs = std::max<uint32_t>(OutMaxPinnedFPRs, View.GetOp<IROp_CodeBlock>(BlockNodes[B])->NumPinnedFPRs);
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        const IROps Op = IROp->Op;
        if (IsDisqualifyingClobberOp(Op)) {
          OutDisqualified = true;
          return;
        }
        if (AllowPartialGPR && IR::HasSideEffects(Op) && !IsSRAPreservingForForwarding(Op)) {
          AllowPartialGPR = false;
        }
        switch (Op) {
        case OP_STOREREGISTER: {
          const PhysicalRegister Reg(CodeNode);
          if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
            if (SRAWritesGPR[Reg.Reg] != UINT64_MAX) {
              SRAWritesGPR[Reg.Reg] |= GPRWriteMask(View, IROp->C<IROp_StoreRegister>(), Reg.Reg);
            }
          } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
            SRAWritesFPR[Reg.Reg] = 1;
          }
          break;
        }
        case OP_STOREPF:
          if (Config.FirstFlagReg < 32) {
            SRAWritesGPR[Config.FirstFlagReg] = UINT64_MAX;
          }
          break;
        case OP_STOREAF:
          if (Config.FirstFlagReg + 1 < 32) {
            SRAWritesGPR[Config.FirstFlagReg + 1] = UINT64_MAX;
          }
          break;
        case OP_STORECONTEXT: {
          const auto* Store = IROp->C<IROp_StoreContext>();
          const uint32_t Bytes = IR::OpSizeToSize(IROp->Size);
          WrittenContextRanges.push_back({Store->Offset, Store->Offset + Bytes});
          if (OverlapsFPCRContext(Store->Offset, Bytes)) {
            OutFPCRModified = true;
          }
          break;
        }
        case OP_STORECONTEXTPAIR: {
          const auto* Store = IROp->C<IROp_StoreContextPair>();
          const uint32_t Bytes = IR::OpSizeToSize(IROp->Size) * 2;
          WrittenContextRanges.push_back({Store->Offset, Store->Offset + Bytes});
          if (OverlapsFPCRContext(Store->Offset, Bytes)) {
            OutFPCRModified = true;
          }
          break;
        }
        case OP_FORMCONTEXTADDRESS:
          OutFPCRModified = true;
          if (NumSlots < SlotAddresses.size() && IsX87SlotAddress(View, IROp->C<IROp_FormContextAddress>())) {
            SlotAddresses[NumSlots++] = IREmit->WrapNode(CodeNode);
            UncheckedUses += CodeNode->GetUses();
            // Even an unmasked TOP byte addresses mm or later, never TOP.
            if (NumSlots == 1) {
              WrittenContextRanges.push_back({offsetof(Core::CPUState, mm), UINT32_MAX});
            }
          } else {
            OutAllContextWritten = true;
          }
          break;
        case OP_LOADMEM:
          if (NumSlots && IsX87SlotAccess(View, IROp->C<IROp_LoadMem>())) {
            MatchSlot(IROp->C<IROp_LoadMem>()->Addr);
          }
          break;
        case OP_STOREMEM: {
          const auto* Store = IROp->C<IROp_StoreMem>();
          if (Store->ToContext && (!NumSlots || !IsX87SlotAccess(View, Store) || !MatchSlot(Store->Addr))) {
            OutAllContextWritten = true;
            OutFPCRModified = true;
          }
          break;
        }
        case OP_STORECONTEXTINDEXED:
        case OP_CONTEXTCLEAR:
          OutAllContextWritten = true;
          OutFPCRModified = true;
          break;
        case OP_SETROUNDINGMODE:
        case OP_PUSHROUNDINGMODE:
        case OP_POPROUNDINGMODE: OutFPCRModified = true; break;
        case OP_GUESTOPCODE:
          if (IROp->C<IROp_GuestOpcode>()->RoundingInFCW) {
            OutFPCRModified = true;
          }
          break;
        case OP_ALLOCATEGPR:
          if (IROp->C<IROp_AllocateGPR>()->ForPair) {
            OutHasPairAllocGPR = true;
          }
          break;
        case OP_ALLOCATEGPRAFTER: OutHasPairAllocGPR = true; break;
        default: break;
        }
      }
      OutAllContextWritten |= UncheckedUses != 0;
    }
  };

  // Step 2 helper: Compute exact peak dynamic GPR and FPR pressure across every block in Blocks,
  // accounting for SRA eviction copies, 0-use dests, and guaranteed immediate SRA coalescing.
  auto ComputePeakPressure = [&](const fextl::vector<uint32_t>& Blocks, uint32_t OldSSACount, uint32_t& OutMaxPeakGPR, uint32_t& OutMaxPeakFPR) {
    if (LastUseIP.size() < OldSSACount) {
      LastUseIP.resize(OldSSACount, 0U);
    }
    if (RemovedMark.size() < OldSSACount) {
      RemovedMark.resize(OldSSACount, 0);
    }

    OutMaxPeakGPR = 0U;
    OutMaxPeakFPR = 0U;

    for (uint32_t B : Blocks) {
      BlockOps.clear();
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        BlockOps.push_back(CodeNode);
      }

      for (uint32_t IP = 1; IP <= BlockOps.size(); ++IP) {
        OrderedNode* CodeNode = BlockOps[IP - 1];
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (IsValidDynamicArg(View, Arg)) {
            const uint32_t ArgID = Arg.ID().Value;
            if (ArgID < OldSSACount) {
              LastUseIP[ArgID] = IP;
            }
          }
        }
      }

      std::array<uint32_t, 32> LiveSRAGPR {};
      std::array<uint32_t, 32> LiveSRAFPR {};
      uint32_t LiveGPR = 0;
      uint32_t LiveFPR = 0;
      uint32_t PeakGPR = 0;
      uint32_t PeakFPR = 0;

      for (uint32_t IP = 1; IP <= BlockOps.size(); ++IP) {
        OrderedNode* CodeNode = BlockOps[IP - 1];
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        const IROps Op = IROp->Op;

        if (Op == OP_GUESTOPCODE || Op == OP_INLINECONSTANT || Op == OP_INLINEENTRYPOINTOFFSET) {
          continue;
        }

        // Check SRA eviction before freeing killed sources (matches ConstrainedRAPass).
        if (Op == OP_LOADREGISTER || Op == OP_LOADPF || Op == OP_LOADAF || Op == OP_STOREREGISTER || Op == OP_STOREPF || Op == OP_STOREAF) {
          bool IsFPR = false;
          uint32_t RegIdx = 0;
          if (Op == OP_LOADREGISTER) {
            const auto* Load = IROp->C<IROp_LoadRegister>();
            IsFPR = Load->Class == RegClass::FPR;
            RegIdx = Load->Reg;
          } else if (Op == OP_STOREREGISTER) {
            const PhysicalRegister Reg(CodeNode);
            IsFPR = Reg.AsRegClass() == RegClass::FPRFixed;
            RegIdx = Reg.Reg;
          } else {
            IsFPR = false;
            RegIdx = Config.FirstFlagReg + ((Op == OP_LOADAF || Op == OP_STOREAF) ? 1U : 0U);
          }

          if (RegIdx < 32) {
            auto& Slot = IsFPR ? LiveSRAFPR[RegIdx] : LiveSRAGPR[RegIdx];
            const bool IsLoad = (Op == OP_LOADREGISTER || Op == OP_LOADPF || Op == OP_LOADAF);
            uint32_t ExpectedID = NodeID;
            if (!IsLoad && IsValidDynamicArg(View, IROp->Args[0])) {
              ExpectedID = IROp->Args[0].ID().Value;
            }
            if (Slot != 0 && Slot != ExpectedID && LastUseIP[Slot] >= IP) {
              // Evicted SRA load moves into a dynamic register until its last use.
              if (!RemovedMark[Slot]) {
                RemovedMark[Slot] = IsFPR ? 2 : 1;
                if (IsFPR) {
                  ++LiveFPR;
                  PeakFPR = std::max(PeakFPR, LiveFPR);
                } else {
                  ++LiveGPR;
                  PeakGPR = std::max(PeakGPR, LiveGPR);
                }
              }
              Slot = 0;
            }
            if (IsLoad) {
              if (LastUseIP[NodeID] > IP) {
                Slot = NodeID;
              }
              continue;
            }
          }
        }

        // Free sources killed at this instruction (deduplicated per instruction).
        const int NumArgs = IR::GetRAArgs(Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID < OldSSACount && LastUseIP[ArgID] == IP) {
            LastUseIP[ArgID] = 0;
            if (RemovedMark[ArgID] == 1) {
              RemovedMark[ArgID] = 0;
              if (LiveGPR > 0) {
                --LiveGPR;
              }
            } else if (RemovedMark[ArgID] == 2) {
              RemovedMark[ArgID] = 0;
              if (LiveFPR > 0) {
                --LiveFPR;
              }
            }
          }
        }

        // Destination allocation (accounts for guaranteed immediate SRA coalescing).
        if (IR::GetHasDest(Op) && PhysicalRegister(CodeNode).IsInvalid()) {
          const RegClass Class = GetNodeRegClass(IROp);
          if (Class == RegClass::GPR || Class == RegClass::FPR) {
            bool GuaranteedSRACoalesced = false;
            if (IR::TiedSource_[Op] < 0 && !IR::CanFault(Op) && !IR::KeepUnused_[Op] && Op != OP_ALLOCATEGPR && Op != OP_ALLOCATEFPR &&
                Op != OP_ALLOCATEGPRAFTER && CodeNode->GetUses() == 1 && LastUseIP[NodeID] == IP + 1 && IP < BlockOps.size()) {
              OrderedNode* NextNode = BlockOps[IP];
              const auto* NextOp = View.GetOp<IROp_Header>(NextNode);
              if (NextOp->Op == OP_STOREREGISTER) {
                const PhysicalRegister NextReg(NextNode);
                const bool ClassMatch =
                  (Class == RegClass::GPR) ? (NextReg.AsRegClass() == RegClass::GPRFixed) : (NextReg.AsRegClass() == RegClass::FPRFixed);
                if (ClassMatch && NextReg.Reg < 32) {
                  const uint32_t Slot = (Class == RegClass::FPR) ? LiveSRAFPR[NextReg.Reg] : LiveSRAGPR[NextReg.Reg];
                  if (Slot == 0 || LastUseIP[Slot] == 0) {
                    GuaranteedSRACoalesced = true;
                  }
                }
              }
            }

            if (!GuaranteedSRACoalesced) {
              if (Class == RegClass::GPR) {
                ++LiveGPR;
                PeakGPR = std::max(PeakGPR, LiveGPR);
                if (LastUseIP[NodeID] > IP) {
                  RemovedMark[NodeID] = 1;
                } else if (CodeNode->GetUses() > 0) {
                  --LiveGPR;
                } else {
                  RemovedMark[NodeID] = 1;
                }
              } else {
                ++LiveFPR;
                PeakFPR = std::max(PeakFPR, LiveFPR);
                if (LastUseIP[NodeID] > IP) {
                  RemovedMark[NodeID] = 2;
                } else if (CodeNode->GetUses() > 0) {
                  --LiveFPR;
                } else {
                  RemovedMark[NodeID] = 2;
                }
              }
            }
          }
        }
      }

      // Clear LastUseIP and RemovedMark entries touched by this block.
      for (OrderedNode* CodeNode : BlockOps) {
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        if (NodeID < OldSSACount) {
          LastUseIP[NodeID] = 0;
          RemovedMark[NodeID] = 0;
        }
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (IsValidDynamicArg(View, Arg)) {
            const uint32_t ArgID = Arg.ID().Value;
            if (ArgID < OldSSACount) {
              LastUseIP[ArgID] = 0;
              RemovedMark[ArgID] = 0;
            }
          }
        }
      }

      OutMaxPeakGPR = std::max(OutMaxPeakGPR, PeakGPR);
      OutMaxPeakFPR = std::max(OutMaxPeakFPR, PeakFPR);
    }
  };

  // Shared Step 3 expression table helpers.
  auto InternExpr = [&](const ExprEntry& Key) -> int32_t {
    for (size_t i = 0; i < ExprTable.size(); ++i) {
      if (ExprTable[i].MatchesKey(Key)) {
        return static_cast<int32_t>(i);
      }
    }
    ExprTable.push_back(Key);
    return static_cast<int32_t>(ExprTable.size() - 1);
  };

  uint64_t CurrentInheritedPinnedMask = 0ULL;
  uint32_t CurrentLoopHeaderID = ~0U;

  auto IsInheritedPrePinnedNode = [&](OrderedNode* Node) -> bool {
    if (CurrentInheritedPinnedMask == 0ULL || Node == nullptr) {
      return false;
    }
    const uint32_t NodeID = View.GetID(Node).Value;
    if (!IsPrePinnedDef(NodeID)) {
      return false;
    }
    const PhysicalRegister Reg(Node);
    const RegClass Class = Reg.AsRegClass();
    if (Class != RegClass::GPR && Class != RegClass::FPR) {
      return false;
    }
    const uint64_t Bit = GetRegBit(Reg);
    if ((CurrentInheritedPinnedMask & Bit) == 0ULL) {
      return false;
    }
    bool FoundOnHeader = false;
    for (const auto& Pin : RawBlockPins) {
      if (Pin.BlockID == CurrentLoopHeaderID && Pin.Entry.Reg == Reg) {
        if (Pin.Entry.Node != Node) {
          return false;
        }
        FoundOnHeader = true;
      }
    }
    if (!FoundOnHeader) {
      return false;
    }
    for (uint32_t PredID : OutsidePreds) {
      if ((BlockReservedRegs[PredID] & Bit) != 0ULL) {
        bool MatchedPred = false;
        for (const auto& Pin : RawBlockPins) {
          if (Pin.BlockID == PredID && Pin.Entry.Reg == Reg) {
            if (Pin.Entry.Node != Node) {
              return false;
            }
            MatchedPred = true;
          }
        }
        if (!MatchedPred) {
          return false;
        }
      } else if ((BlockPrePinnedOutMask[PredID] & Bit) != 0ULL) {
        bool FoundInPred = false;
        for (auto [PredNode, PredOp] : View.GetCode(BlockNodes[PredID])) {
          if (PredNode == Node) {
            FoundInPred = true;
            break;
          }
        }
        if (!FoundInPred) {
          return false;
        }
      } else {
        return false;
      }
    }
    return true;
  };

  auto InternArg = [&](OrderedNodeWrapper Arg, uint32_t OldSSACount) -> int32_t {
    if (Arg.IsInvalid() || Arg.IsImmediate()) {
      return -1;
    }
    const uint32_t ArgID = Arg.ID().Value;
    const auto* ArgOp = View.GetOp<IROp_Header>(Arg);
    if (ArgOp->Op == OP_INLINECONSTANT) {
      ExprEntry E {};
      E.ExprKind = ExprEntry::Kind::InlineConst;
      E.Op = OP_INLINECONSTANT;
      E.Size = ArgOp->Size;
      E.ElementSize = ArgOp->ElementSize;
      E.Class = RegClass::Invalid;
      E.Imm0 = static_cast<uint64_t>(ArgOp->C<IROp_InlineConstant>()->Constant);
      E.Depth = 0;
      return InternExpr(E);
    }
    if (ArgID < OldSSACount && NodeToExpr[ArgID] >= 0) {
      return NodeToExpr[ArgID];
    }
    OrderedNode* ArgNode = View.GetNode(Arg);
    if (IsInheritedPrePinnedNode(ArgNode)) {
      ExprEntry E {};
      E.ExprKind = ExprEntry::Kind::PrePinnedRef;
      E.Op = ArgOp->Op;
      E.Size = ArgOp->Size;
      E.ElementSize = ArgOp->ElementSize;
      E.Class = PhysicalRegister(ArgNode).AsRegClass();
      E.Imm0 = ArgID;
      E.Depth = 0;
      E.Cost = 0;
      E.StandaloneEligible = false;
      E.PromotedSourceNode = ArgNode;
      return InternExpr(E);
    }
    return -1;
  };

  auto ContextOverlapsWrite = [&](bool AllContextWritten, uint32_t Offset, uint32_t ByteSize) -> bool {
    if (AllContextWritten) {
      return true;
    }
    const uint32_t End = Offset + ByteSize;
    for (const auto& R : WrittenContextRanges) {
      if (Offset < R.End && R.Begin < End) {
        return true;
      }
    }
    return false;
  };

  // Compile-time evaluator for pure scalar GPR expressions.
  // AllowEntrypoint == false rejects EntrypointOffset leaves (which may require relocations during
  // constant folding), while AllowEntrypoint == true resolves GuestEntry + Offset for read-only
  // guest address evaluation across the full scalar ALU operator set.
  // Matches ARM64 32-bit W-register zero-extension into 64-bit X registers.
  auto TryEvalConstExprImpl = [&](auto& Self, int32_t ExprIdx, uint64_t& OutVal, bool AllowEntrypoint) -> bool {
    if (ExprIdx < 0) {
      return false;
    }
    const auto& E = ExprTable[ExprIdx];
    switch (E.ExprKind) {
    case ExprEntry::Kind::InlineConst:
    case ExprEntry::Kind::Constant: OutVal = E.Imm0; return true;
    case ExprEntry::Kind::EntrypointOffset: {
      if (!AllowEntrypoint) {
        return false;
      }
      uint64_t Val = GuestEntry + static_cast<uint64_t>(static_cast<int64_t>(E.Imm0));
      if (E.Size == OpSize::i32Bit) {
        Val &= 0xFFFF'FFFFULL;
      }
      OutVal = Val;
      return true;
    }
    case ExprEntry::Kind::PureOp: {
      if (E.Class != RegClass::GPR) {
        return false;
      }

      if (E.Op == OP_BFE || E.Op == OP_SBFE) {
        if (E.Size < OpSize::i8Bit || E.Size > OpSize::i64Bit) {
          return false;
        }
        const bool Is64 = (E.Size == OpSize::i64Bit);
        const uint32_t Bits = Is64 ? 64U : 32U;
        uint64_t A = 0;
        if (!Self(Self, E.Child0, A, AllowEntrypoint) || E.Aux0 == 0 || static_cast<uint32_t>(E.Aux0) + E.Aux1 > Bits) {
          return false;
        }
        if (E.Op == OP_BFE) {
          const uint64_t Mask = (E.Aux0 >= 64) ? ~0ULL : ((1ULL << E.Aux0) - 1ULL);
          const uint64_t Val = (A >> E.Aux1) & Mask;
          OutVal = Is64 ? Val : (Val & 0xFFFF'FFFFULL);
        } else {
          const uint32_t ShiftLeft = 64U - E.Aux0 - E.Aux1;
          const int64_t Signed = static_cast<int64_t>(A << ShiftLeft) >> (64U - E.Aux0);
          OutVal = Is64 ? static_cast<uint64_t>(Signed) : (static_cast<uint64_t>(Signed) & 0xFFFF'FFFFULL);
        }
        return true;
      }

      if (E.Op == OP_POPCOUNT || E.Op == OP_FINDTRAILINGZEROES || E.Op == OP_COUNTLEADINGZEROES || E.Op == OP_REV) {
        uint64_t A = 0;
        if (!Self(Self, E.Child0, A, AllowEntrypoint)) {
          return false;
        }
        switch (E.Op) {
        case OP_POPCOUNT:
          switch (E.Size) {
          case OpSize::i8Bit: OutVal = static_cast<uint64_t>(std::popcount(static_cast<uint8_t>(A))); return true;
          case OpSize::i16Bit: OutVal = static_cast<uint64_t>(std::popcount(static_cast<uint16_t>(A))); return true;
          case OpSize::i32Bit: OutVal = static_cast<uint64_t>(std::popcount(static_cast<uint32_t>(A))); return true;
          case OpSize::i64Bit: OutVal = static_cast<uint64_t>(std::popcount(A)); return true;
          default: return false;
          }
        case OP_FINDTRAILINGZEROES:
          switch (E.Size) {
          case OpSize::i16Bit: OutVal = static_cast<uint64_t>(std::countr_zero(static_cast<uint16_t>(A))); return true;
          case OpSize::i32Bit: OutVal = static_cast<uint64_t>(std::countr_zero(static_cast<uint32_t>(A))); return true;
          case OpSize::i64Bit: OutVal = static_cast<uint64_t>(std::countr_zero(A)); return true;
          default: return false;
          }
        case OP_COUNTLEADINGZEROES:
          switch (E.Size) {
          case OpSize::i16Bit: OutVal = static_cast<uint64_t>(std::countl_zero(static_cast<uint16_t>(A))); return true;
          case OpSize::i32Bit: OutVal = static_cast<uint64_t>(std::countl_zero(static_cast<uint32_t>(A))); return true;
          case OpSize::i64Bit: OutVal = static_cast<uint64_t>(std::countl_zero(A)); return true;
          default: return false;
          }
        case OP_REV:
          switch (E.Size) {
          case OpSize::i16Bit: {
            const uint32_t W = static_cast<uint32_t>(A);
            OutVal = static_cast<uint64_t>(((W & 0x00FF'00FFU) << 8) | ((W & 0xFF00'FF00U) >> 8));
            return true;
          }
          case OpSize::i32Bit: OutVal = static_cast<uint64_t>(ByteSwap32(static_cast<uint32_t>(A))); return true;
          case OpSize::i64Bit: OutVal = ByteSwap64(A); return true;
          default: return false;
          }
        default: return false;
        }
      }

      // Binary ops whose ARM64 codegen uses ConvertSize(IROp) (narrow i8/i16 run at 32-bit
      // W-register width, except OP_ASHR which sign-extends and masks to the narrow width).
      if ((E.Size == OpSize::i8Bit || E.Size == OpSize::i16Bit || E.Size == OpSize::i32Bit || E.Size == OpSize::i64Bit) &&
          (E.Op == OP_ADD || E.Op == OP_SUB || E.Op == OP_AND || E.Op == OP_OR || E.Op == OP_XOR || E.Op == OP_ANDN || E.Op == OP_LSHL ||
           E.Op == OP_LSHR || E.Op == OP_ASHR || E.Op == OP_ROR || E.Op == OP_ORLSHL || E.Op == OP_ORLSHR || E.Op == OP_ORNROR)) {
        const bool Is64 = (E.Size == OpSize::i64Bit);
        const uint32_t Bits = Is64 ? 64U : 32U;
        auto Trunc = [&](uint64_t V) -> uint64_t {
          return Is64 ? V : (V & 0xFFFF'FFFFULL);
        };
        uint64_t A = 0;
        uint64_t B = 0;
        if (!Self(Self, E.Child0, A, AllowEntrypoint) || !Self(Self, E.Child1, B, AllowEntrypoint)) {
          return false;
        }
        switch (E.Op) {
        case OP_ADD: OutVal = Trunc(A + B); return true;
        case OP_SUB: OutVal = Trunc(A - B); return true;
        case OP_AND: OutVal = Trunc(A & B); return true;
        case OP_OR: OutVal = Trunc(A | B); return true;
        case OP_XOR: OutVal = Trunc(A ^ B); return true;
        case OP_ANDN: OutVal = Trunc(A & ~B); return true;
        case OP_LSHL: OutVal = Trunc(Trunc(A) << (static_cast<uint32_t>(B) & (Bits - 1U))); return true;
        case OP_LSHR: OutVal = Trunc(Trunc(A) >> (static_cast<uint32_t>(B) & (Bits - 1U))); return true;
        case OP_ASHR: {
          const uint32_t Amt = static_cast<uint32_t>(B) & (Bits - 1U);
          switch (E.Size) {
          case OpSize::i8Bit:
            OutVal = static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(A)) >> Amt) & 0xFFU);
            return true;
          case OpSize::i16Bit:
            OutVal = static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(A)) >> Amt) & 0xFFFFU);
            return true;
          case OpSize::i32Bit: OutVal = static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(A) >> Amt)); return true;
          case OpSize::i64Bit: OutVal = static_cast<uint64_t>(static_cast<int64_t>(A) >> Amt); return true;
          default: return false;
          }
        }
        case OP_ROR: {
          const int Amt = static_cast<int>(static_cast<uint32_t>(B) & (Bits - 1U));
          OutVal = Is64 ? std::rotr(A, Amt) : static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(A), Amt));
          return true;
        }
        case OP_ORLSHL:
          if (E.Aux0 >= Bits) {
            return false;
          }
          OutVal = Trunc(A | (Trunc(B) << E.Aux0));
          return true;
        case OP_ORLSHR:
          if (E.Aux0 >= Bits || (!Is64 && ExprTable[E.Child1].ExprKind == ExprEntry::Kind::InlineConst && B > 0xFFFF'FFFFULL)) {
            return false;
          }
          OutVal = Trunc(A | (Trunc(B) >> E.Aux0));
          return true;
        case OP_ORNROR: {
          if (E.Aux0 >= Bits) {
            return false;
          }
          const uint64_t Rot = Is64 ? std::rotr(B, static_cast<int>(E.Aux0)) :
                                      static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(B), static_cast<int>(E.Aux0)));
          OutVal = Trunc(A | ~Rot);
          return true;
        }
        default: return false;
        }
      }

      if (E.Size != OpSize::i32Bit && E.Size != OpSize::i64Bit) {
        return false;
      }
      const bool Is32 = (E.Size == OpSize::i32Bit);
      const uint32_t Bits = Is32 ? 32U : 64U;
      auto Trunc = [&](uint64_t V) -> uint64_t {
        return Is32 ? (V & 0xFFFF'FFFFULL) : V;
      };

      // Unary ops.
      if (E.Op == OP_NEG || E.Op == OP_NOT || E.Op == OP_ABS || E.Op == OP_RBIT || E.Op == OP_PARITY || E.Op == OP_MASKGENERATEFROMBITWIDTH) {
        uint64_t A = 0;
        if (!Self(Self, E.Child0, A, AllowEntrypoint)) {
          return false;
        }
        switch (E.Op) {
        case OP_NEG: OutVal = Trunc(0ULL - A); return true;
        case OP_NOT: OutVal = Trunc(~A); return true;
        case OP_ABS:
          OutVal = Is32 ? static_cast<uint64_t>(static_cast<int32_t>(A) < 0 ? (0U - static_cast<uint32_t>(A)) : static_cast<uint32_t>(A)) :
                          (static_cast<int64_t>(A) < 0 ? (0ULL - A) : A);
          return true;
        case OP_RBIT: OutVal = Is32 ? (BitReverse64(A) >> 32) : BitReverse64(A); return true;
        case OP_PARITY: {
          if (E.Aux0 != 0) {
            const uint32_t P = static_cast<uint32_t>(std::popcount(static_cast<uint8_t>(A))) & 1U;
            OutVal = static_cast<uint64_t>(E.Aux1 != 0 ? (P ^ 1U) : P);
          } else {
            uint32_t T = static_cast<uint32_t>(A);
            T ^= T >> 4;
            T ^= T >> 2;
            T = (E.Aux1 != 0) ? (T ^ ~(T >> 1)) : (T ^ (T >> 1));
            OutVal = static_cast<uint64_t>(T);
          }
          return true;
        }
        case OP_MASKGENERATEFROMBITWIDTH: {
          const uint32_t Shift = static_cast<uint32_t>(0ULL - A) & 63U;
          OutVal = (~0ULL) >> Shift;
          return true;
        }
        default: return false;
        }
      }

      // Ternary multiply-accumulate / multiply-subtract ops.
      if (E.Op == OP_MULADD || E.Op == OP_MULSUB || E.Op == OP_SMULADDL || E.Op == OP_SMULSUBL || E.Op == OP_UMULADDL || E.Op == OP_UMULSUBL) {
        uint64_t A = 0;
        uint64_t B = 0;
        uint64_t C = 0;
        if (!Self(Self, E.Child0, A, AllowEntrypoint) || !Self(Self, E.Child1, B, AllowEntrypoint) || !Self(Self, E.Child2, C, AllowEntrypoint)) {
          return false;
        }
        switch (E.Op) {
        case OP_MULADD: OutVal = Trunc(C + A * B); return true;
        case OP_MULSUB: OutVal = Trunc(C - A * B); return true;
        case OP_SMULADDL:
          if (Is32) {
            return false;
          }
          OutVal = C + static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(A)) * static_cast<int64_t>(static_cast<int32_t>(B)));
          return true;
        case OP_SMULSUBL:
          if (Is32) {
            return false;
          }
          OutVal = C - static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(A)) * static_cast<int64_t>(static_cast<int32_t>(B)));
          return true;
        case OP_UMULADDL:
          if (Is32) {
            return false;
          }
          OutVal = C + static_cast<uint64_t>(static_cast<uint32_t>(A)) * static_cast<uint64_t>(static_cast<uint32_t>(B));
          return true;
        case OP_UMULSUBL:
          if (Is32) {
            return false;
          }
          OutVal = C - static_cast<uint64_t>(static_cast<uint32_t>(A)) * static_cast<uint64_t>(static_cast<uint32_t>(B));
          return true;
        default: return false;
        }
      }

      // 32/64-bit binary ops.
      uint64_t A = 0;
      uint64_t B = 0;
      if (!Self(Self, E.Child0, A, AllowEntrypoint) || !Self(Self, E.Child1, B, AllowEntrypoint)) {
        return false;
      }
      switch (E.Op) {
      case OP_MUL:
      case OP_UMUL: OutVal = Trunc(A * B); return true;
      case OP_SMULL:
        if (Is32) {
          return false;
        }
        OutVal = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(A)) * static_cast<int64_t>(static_cast<int32_t>(B)));
        return true;
      case OP_UMULL:
        if (Is32) {
          return false;
        }
        OutVal = static_cast<uint64_t>(static_cast<uint32_t>(A)) * static_cast<uint64_t>(static_cast<uint32_t>(B));
        return true;
      case OP_MULH:
        OutVal = Is32 ?
                   (static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(A)) * static_cast<int64_t>(static_cast<int32_t>(B))) >> 32) :
                   MulHighS64(A, B);
        return true;
      case OP_UMULH:
        OutVal = Is32 ? ((static_cast<uint64_t>(static_cast<uint32_t>(A)) * static_cast<uint64_t>(static_cast<uint32_t>(B))) >> 32) :
                        MulHighU64(A, B);
        return true;
      case OP_SMIN:
        OutVal = Is32 ? static_cast<uint64_t>(static_cast<uint32_t>(std::min(static_cast<int32_t>(A), static_cast<int32_t>(B)))) :
                        static_cast<uint64_t>(std::min(static_cast<int64_t>(A), static_cast<int64_t>(B)));
        return true;
      case OP_SMAX:
        OutVal = Is32 ? static_cast<uint64_t>(static_cast<uint32_t>(std::max(static_cast<int32_t>(A), static_cast<int32_t>(B)))) :
                        static_cast<uint64_t>(std::max(static_cast<int64_t>(A), static_cast<int64_t>(B)));
        return true;
      case OP_UMIN:
        OutVal = Is32 ? static_cast<uint64_t>(std::min(static_cast<uint32_t>(A), static_cast<uint32_t>(B))) : std::min(A, B);
        return true;
      case OP_UMAX:
        OutVal = Is32 ? static_cast<uint64_t>(std::max(static_cast<uint32_t>(A), static_cast<uint32_t>(B))) : std::max(A, B);
        return true;
      case OP_BFI: {
        if (E.Aux0 == 0 || static_cast<uint32_t>(E.Aux0) + E.Aux1 > Bits) {
          return false;
        }
        const uint64_t Mask = (E.Aux0 >= 64) ? ~0ULL : ((1ULL << E.Aux0) - 1ULL);
        OutVal = Trunc((A & ~(Mask << E.Aux1)) | ((B & Mask) << E.Aux1));
        return true;
      }
      case OP_BFXIL: {
        if (E.Aux0 == 0 || static_cast<uint32_t>(E.Aux0) + E.Aux1 > Bits) {
          return false;
        }
        const uint64_t Mask = (E.Aux0 >= 64) ? ~0ULL : ((1ULL << E.Aux0) - 1ULL);
        OutVal = Trunc((A & ~Mask) | ((B >> E.Aux1) & Mask));
        return true;
      }
      case OP_EXTR: {
        if (E.Aux0 >= Bits) {
          return false;
        }
        OutVal = (E.Aux0 == 0) ? Trunc(B) : Trunc((Trunc(A) << (Bits - E.Aux0)) | (Trunc(B) >> E.Aux0));
        return true;
      }
      case OP_PDEP:
      case OP_PEXT: {
        uint64_t In = Trunc(A);
        uint64_t Mask = Trunc(B);
        uint64_t Res = 0;
        if (E.Op == OP_PDEP) {
          for (uint64_t Bit = 1; Mask != 0; Mask &= (Mask - 1ULL), Bit <<= 1) {
            if ((In & Bit) != 0) {
              Res |= (Mask & (0ULL - Mask));
            }
          }
        } else {
          for (uint64_t Bit = 1; Mask != 0; Mask &= (Mask - 1ULL), Bit <<= 1) {
            if ((In & (Mask & (0ULL - Mask))) != 0) {
              Res |= Bit;
            }
          }
        }
        OutVal = Trunc(Res);
        return true;
      }
      case OP_ADDSHIFT:
      case OP_SUBSHIFT:
      case OP_ANDSHIFT:
      case OP_XORSHIFT:
      case OP_XORNSHIFT: {
        if (E.Aux1 >= Bits) {
          return false;
        }
        const auto Shift = static_cast<ShiftType>(E.Aux0);
        if ((E.Op == OP_ADDSHIFT || E.Op == OP_SUBSHIFT) && Shift == ShiftType::ROR) {
          return false;
        }
        uint64_t Shifted = 0;
        switch (Shift) {
        case ShiftType::LSL: Shifted = Trunc(B) << E.Aux1; break;
        case ShiftType::LSR: Shifted = Trunc(B) >> E.Aux1; break;
        case ShiftType::ASR:
          Shifted = Is32 ? static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(B) >> E.Aux1)) :
                           static_cast<uint64_t>(static_cast<int64_t>(B) >> E.Aux1);
          break;
        case ShiftType::ROR:
          Shifted = Is32 ? static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(B), static_cast<int>(E.Aux1))) :
                           std::rotr(B, static_cast<int>(E.Aux1));
          break;
        default: return false;
        }
        switch (E.Op) {
        case OP_ADDSHIFT: OutVal = Trunc(A + Shifted); return true;
        case OP_SUBSHIFT: OutVal = Trunc(A - Shifted); return true;
        case OP_ANDSHIFT: OutVal = Trunc(A & Shifted); return true;
        case OP_XORSHIFT: OutVal = Trunc(A ^ Shifted); return true;
        case OP_XORNSHIFT: OutVal = Trunc(A ^ ~Shifted); return true;
        default: return false;
        }
      }
      default: return false;
      }
    }
    default: return false;
    }
  };

  auto TryEvalConstExpr = [&](int32_t ExprIdx, uint64_t& OutVal) -> bool {
    return TryEvalConstExprImpl(TryEvalConstExprImpl, ExprIdx, OutVal, /*AllowEntrypoint=*/false);
  };

  auto TryEvalConstAddr = [&](int32_t ExprIdx, uint64_t& OutAddr) -> bool {
    return TryEvalConstExprImpl(TryEvalConstExprImpl, ExprIdx, OutAddr, /*AllowEntrypoint=*/true);
  };

  auto AddSignedOffsetChecked = [](uint64_t Base, int64_t SignedOff, uint64_t& OutAddr) -> bool {
    if (SignedOff >= 0) {
      const uint64_t Pos = static_cast<uint64_t>(SignedOff);
      if (Base > UINT64_MAX - Pos) {
        return false;
      }
      OutAddr = Base + Pos;
      return true;
    }
    const uint64_t Neg = 0ULL - static_cast<uint64_t>(SignedOff);
    if (Base < Neg) {
      return false;
    }
    OutAddr = Base - Neg;
    return true;
  };

  auto TryEvalLoadGuestAddr = [&](int32_t AddrExpr, int32_t OffsetExpr, MemOffsetType OffsetType, uint8_t OffsetScale, uint8_t ByteSize,
                                  bool IsSVE256, uint64_t& OutGuestAddr) -> bool {
    uint64_t BaseAddr = 0;
    if (!TryEvalConstAddr(AddrExpr, BaseAddr)) {
      return false;
    }
    if (OffsetExpr < 0) {
      OutGuestAddr = BaseAddr;
      return true;
    }
    uint64_t OffsetVal = 0;
    if (!TryEvalConstAddr(OffsetExpr, OffsetVal)) {
      return false;
    }
    const bool IsInlineOffset = ExprTable[OffsetExpr].ExprKind == ExprEntry::Kind::InlineConst;
    if (IsInlineOffset) {
      // GenerateMemOperand adds inline offsets directly without multiplying by OffsetScale.
      if (OffsetScale != 1) {
        return false;
      }
      return AddSignedOffsetChecked(BaseAddr, static_cast<int64_t>(OffsetVal), OutGuestAddr);
    }

    if (IsSVE256) {
      if (OffsetScale != 1 || OffsetType != MemOffsetType::SXTX) {
        return false;
      }
    } else if (OffsetScale != 1 && OffsetScale != ByteSize) {
      return false;
    }

    const uint32_t Shift = std::countr_zero(static_cast<uint32_t>(OffsetScale));
    switch (OffsetType) {
    case MemOffsetType::UXTW: {
      const uint64_t Scaled = static_cast<uint64_t>(static_cast<uint32_t>(OffsetVal)) << Shift;
      if (BaseAddr > UINT64_MAX - Scaled) {
        return false;
      }
      OutGuestAddr = BaseAddr + Scaled;
      return true;
    }
    case MemOffsetType::SXTW: {
      const int64_t Ext = static_cast<int64_t>(static_cast<int32_t>(OffsetVal));
      const int64_t Scaled = static_cast<int64_t>(static_cast<uint64_t>(Ext) << Shift);
      if ((Scaled >> Shift) != Ext) {
        return false;
      }
      return AddSignedOffsetChecked(BaseAddr, Scaled, OutGuestAddr);
    }
    case MemOffsetType::SXTX: {
      const int64_t Ext = static_cast<int64_t>(OffsetVal);
      const int64_t Scaled = static_cast<int64_t>(static_cast<uint64_t>(Ext) << Shift);
      if ((Scaled >> Shift) != Ext) {
        return false;
      }
      return AddSignedOffsetChecked(BaseAddr, Scaled, OutGuestAddr);
    }
    default: return false;
    }
  };

  // Keep partial reads negative so ordinary consumers never treat the whole
  // register as invariant. -1 is unknown, -2 is a low-word extract (or a
  // killed local value). Smaller numbers identify an SRA leaf or a shift
  // of one. Only a consumer that ignores every varying bit can be pinned.
  constexpr int32_t PartialGPRLow32 = -2;
  constexpr int32_t PartialGPRBase = -3;
  auto IsPartialGPR = [](int32_t Value) {
    return Value <= PartialGPRBase;
  };
  auto PartialExpr = [](int32_t Value) {
    return PartialGPRBase - Value;
  };
  auto InternSRALoad = [&](const IROp_LoadRegister* Load) {
    ExprEntry E {};
    E.ExprKind = ExprEntry::Kind::SRALoad;
    E.Op = OP_LOADREGISTER;
    E.Size = Load->Header.Size;
    E.ElementSize = Load->Header.ElementSize;
    E.Class = Load->Class;
    E.Imm0 = Load->Reg;
    if (Load->Class == RegClass::GPR) {
      E.VaryingBits = SRAWritesGPR[Load->Reg];
    }
    E.Depth = 0;
    E.Cost = 0;
    E.StandaloneEligible = false;
    return InternExpr(E);
  };

  auto TryInternNode = [&](OrderedNode* CodeNode, const IROp_Header* IROp, uint32_t OldSSACount, bool AllContextWritten, bool FPCRModified,
                           bool AllowPrePinned, const std::array<int32_t, 32>* LocalGPRVal, const std::array<int32_t, 32>* LocalFPRVal,
                           const std::array<OpSize, 32>* LocalFPRSize) -> int32_t {
    const IROps Op = IROp->Op;
    if (!IR::GetHasDest(Op) || (!AllowPrePinned && !PhysicalRegister(CodeNode).IsInvalid())) {
      return -1;
    }

    if (Op == OP_COPY) {
      const int32_t C0 = InternArg(IROp->Args[0], OldSSACount);
      if (C0 >= 0 && ExprTable[C0].Class == RegClass::GPR) {
        return C0;
      }
      return -1;
    }

    if (Op == OP_LOADREGISTER) {
      const auto* Load = IROp->C<IROp_LoadRegister>();
      if (Load->Reg < 32 && (Load->Class == RegClass::GPR || Load->Class == RegClass::FPR)) {
        if (Load->Class == RegClass::GPR && LocalGPRVal != nullptr) {
          const int32_t LocalVal = (*LocalGPRVal)[Load->Reg];
          if (LocalVal >= 0) {
            return LocalVal;
          }
          if (IsPartialGPR(LocalVal) && ExprTable[PartialExpr(LocalVal)].Size == IROp->Size) {
            return LocalVal;
          }
          if (AllowPartialGPR && SRAWritesGPR[Load->Reg] != 0 && SRAWritesGPR[Load->Reg] != UINT64_MAX) {
            return PartialGPRBase - InternSRALoad(Load);
          }
          if (LocalVal == -2) {
            return -1;
          }
        } else if (Load->Class == RegClass::FPR && LocalFPRVal != nullptr && LocalFPRSize != nullptr) {
          const int32_t LocalVal = (*LocalFPRVal)[Load->Reg];
          if (LocalVal >= 0) {
            if (IROp->Size != OpSize::iInvalid && IROp->Size == (*LocalFPRSize)[Load->Reg]) {
              return LocalVal;
            }
            return -1;
          }
          if (LocalVal == -2) {
            return -1;
          }
        }
        const bool Written = (Load->Class == RegClass::FPR) ? (SRAWritesFPR[Load->Reg] != 0) : (SRAWritesGPR[Load->Reg] != 0);
        if (!Written) {
          return InternSRALoad(Load);
        }
      }
      return -1;
    }

    if (Op == OP_ENTRYPOINTOFFSET) {
      const auto* EO = IROp->C<IROp_EntrypointOffset>();
      ExprEntry E {};
      E.ExprKind = ExprEntry::Kind::EntrypointOffset;
      E.Op = OP_ENTRYPOINTOFFSET;
      E.Size = IROp->Size;
      E.ElementSize = IROp->ElementSize;
      E.Class = RegClass::GPR;
      E.Imm0 = static_cast<uint64_t>(EO->Offset);
      E.Depth = 0;
      E.Cost = (IROp->Size == OpSize::i32Bit) ? 2U : 3U;
      E.StandaloneEligible = true;
      return InternExpr(E);
    }

    if (Op == OP_CONSTANT) {
      const auto* C = IROp->C<IROp_Constant>();
      if (C->Pad != ConstPad::NoPad) {
        return -1;
      }
      const uint32_t Insns = EstimateLoadConstantInsns(static_cast<uint64_t>(C->Constant));
      ExprEntry E {};
      E.ExprKind = ExprEntry::Kind::Constant;
      E.Op = OP_CONSTANT;
      E.Size = IROp->Size;
      E.ElementSize = IROp->ElementSize;
      E.Class = RegClass::GPR;
      E.Imm0 = static_cast<uint64_t>(C->Constant);
      E.Imm1 = static_cast<uint64_t>(static_cast<uint32_t>(C->MaxBytes));
      E.Depth = 0;
      E.Cost = Insns;
      E.StandaloneEligible = (Insns >= 2U);
      return InternExpr(E);
    }

    if (Op == OP_VECTORIMM) {
      if (IROp->Size != OpSize::i256Bit) {
        const auto* VI = IROp->C<IROp_VectorImm>();
        ExprEntry E {};
        E.ExprKind = ExprEntry::Kind::VectorImm;
        E.Op = OP_VECTORIMM;
        E.Size = IROp->Size;
        E.ElementSize = IROp->ElementSize;
        E.Class = RegClass::FPR;
        E.Imm0 = VI->Immediate;
        E.Aux0 = VI->ShiftAmount;
        E.Aux1 = VI->Do64BitExpansion ? 1U : 0U;
        E.Depth = 0;
        E.Cost = 1U;
        E.StandaloneEligible = false;
        return InternExpr(E);
      }
      return -1;
    }

    if (Op == OP_LOADNAMEDVECTORCONSTANT) {
      const auto* NVC = IROp->C<IROp_LoadNamedVectorConstant>();
      const bool IsZero = (NVC->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO);
      ExprEntry E {};
      E.ExprKind = ExprEntry::Kind::NamedVectorConst;
      E.Op = OP_LOADNAMEDVECTORCONSTANT;
      E.Size = IROp->Size;
      E.ElementSize = IROp->ElementSize;
      E.Class = RegClass::FPR;
      E.Imm0 = static_cast<uint64_t>(NVC->Constant);
      E.Depth = 0;
      // NAMED_VECTOR_ZERO emits a 1-insn movi; keep it non-standalone unless deduplicated across >=2 defs,
      // while allowing it to participate in larger invariant expression trees (e.g. VZip/VCMPEQ/VAES/VBSL).
      E.Cost = IsZero ? 1U : 3U;
      E.StandaloneEligible = !IsZero;
      return InternExpr(E);
    }

    if (Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
      const auto* NVIC = IROp->C<IROp_LoadNamedVectorIndexedConstant>();
      ExprEntry E {};
      E.ExprKind = ExprEntry::Kind::NamedVectorIndexedConst;
      E.Op = OP_LOADNAMEDVECTORINDEXEDCONSTANT;
      E.Size = IROp->Size;
      E.ElementSize = IROp->ElementSize;
      E.Class = RegClass::FPR;
      E.Imm0 = static_cast<uint64_t>(NVIC->Constant);
      E.Imm1 = NVIC->Index;
      E.Depth = 0;
      E.Cost = 4U; // 2-insn dependent pointer chase (ldr ptr; ldr q, [ptr, #idx]).
      E.StandaloneEligible = true;
      return InternExpr(E);
    }

    if (Op == OP_LOADCONTEXT) {
      const auto* LC = IROp->C<IROp_LoadContext>();
      const uint32_t ByteSize = IR::OpSizeToSize(IROp->Size);
      const bool IsX87Top = LC->Class == RegClass::GPR && LC->Offset == X87TopOffset && ByteSize == 1;
      if ((LC->Class == RegClass::GPR || LC->Class == RegClass::FPR) &&
          (IsX87Top || IsSafeHoistableContextRange(LC->Offset, ByteSize, FPCRModified)) &&
          !ContextOverlapsWrite(AllContextWritten, LC->Offset, ByteSize)) {
        ExprEntry E {};
        E.ExprKind = ExprEntry::Kind::LoadContext;
        E.Op = OP_LOADCONTEXT;
        E.Size = IROp->Size;
        E.ElementSize = IROp->ElementSize;
        E.Class = LC->Class;
        E.Imm0 = LC->Offset;
        E.Depth = 0;
        E.Cost = 2U; // Context memory load from STATE.
        E.StandaloneEligible = true;
        return InternExpr(E);
      }
      return -1;
    }

    if (Op == OP_LOADDF) {
      if (!ContextOverlapsWrite(AllContextWritten, offsetof(Core::CPUState, flags) + X86State::RFLAG_DF_RAW_LOC, 1)) {
        ExprEntry E {};
        E.ExprKind = ExprEntry::Kind::LoadDF;
        E.Op = OP_LOADDF;
        E.Size = IROp->Size;
        E.ElementSize = IROp->ElementSize;
        E.Class = RegClass::GPR;
        E.Depth = 0;
        E.Cost = 2U; // Context memory load (ldrsb STATE, #DF).
        E.StandaloneEligible = true;
        return InternExpr(E);
      }
      return -1;
    }

    if (Op == OP_LOADMEM && ROQuery != nullptr) {
      const auto* LM = IROp->C<IROp_LoadMem>();
      const RegClass Class = LM->Class;
      const OpSize Size = IROp->Size;
      const bool ValidSize =
        (Class == RegClass::GPR && (Size == OpSize::i8Bit || Size == OpSize::i16Bit || Size == OpSize::i32Bit || Size == OpSize::i64Bit)) ||
        (Class == RegClass::FPR && (Size == OpSize::i8Bit || Size == OpSize::i16Bit || Size == OpSize::i32Bit || Size == OpSize::i64Bit ||
                                    Size == OpSize::i128Bit || Size == OpSize::i256Bit));
      if (ValidSize && LM->Align != OpSize::iInvalid) {
        const int32_t C0 = InternArg(LM->Addr, OldSSACount);
        const bool HasOffset = !LM->Offset.IsInvalid();
        const int32_t C1 = HasOffset ? InternArg(LM->Offset, OldSSACount) : -1;
        if (C0 >= 0 && (!HasOffset || C1 >= 0)) {
          const uint8_t ChildDepth = std::max(ExprTable[C0].Depth, C1 >= 0 ? ExprTable[C1].Depth : uint8_t {0});
          const uint8_t ByteSize = static_cast<uint8_t>(IR::OpSizeToSize(Size));
          uint64_t GuestAddr = 0;
          bool SameImageSection = false;
          if (ChildDepth + 1 <= MaxExprDepth &&
              TryEvalLoadGuestAddr(C0, C1, LM->OffsetType, LM->OffsetScale, ByteSize, Size == OpSize::i256Bit, GuestAddr) &&
              QueryRORange(GuestAddr, ByteSize, SameImageSection)) {
            ExprEntry E {};
            E.ExprKind = ExprEntry::Kind::ReadOnlyLoadMem;
            E.Op = OP_LOADMEM;
            E.Size = Size;
            E.ElementSize = IROp->ElementSize;
            E.Class = Class;
            E.Aux0 = static_cast<uint8_t>(LM->Align);
            E.Aux1 = static_cast<uint8_t>(LM->OffsetType);
            E.Imm0 = LM->OffsetScale;
            E.Child0 = C0;
            E.Child1 = C1;
            E.Depth = static_cast<uint8_t>(ChildDepth + 1);
            E.ROGuestAddr = GuestAddr;
            E.ROByteSize = ByteSize;
            E.ROSameImageSection = SameImageSection;
            E.Cost = 4U + ExprTable[C0].Cost + (C1 >= 0 ? ExprTable[C1].Cost : 0U);
            E.StandaloneEligible = true;
            return InternExpr(E);
          }
        }
      }
      return -1;
    }

    if (Op == OP_LOADMEMSIGNED && ROQuery != nullptr) {
      const auto* LMS = IROp->C<IROp_LoadMemSigned>();
      const OpSize DestSize = IROp->Size;
      const OpSize LoadSize = LMS->LoadSize;
      const bool ValidDest = (DestSize == OpSize::i16Bit || DestSize == OpSize::i32Bit || DestSize == OpSize::i64Bit);
      const bool ValidLoad = (LoadSize == OpSize::i8Bit || LoadSize == OpSize::i16Bit || LoadSize == OpSize::i32Bit);
      if (ValidDest && ValidLoad && LMS->Align != OpSize::iInvalid) {
        const int32_t C0 = InternArg(LMS->Addr, OldSSACount);
        const bool HasOffset = !LMS->Offset.IsInvalid();
        const int32_t C1 = HasOffset ? InternArg(LMS->Offset, OldSSACount) : -1;
        if (C0 >= 0 && (!HasOffset || C1 >= 0)) {
          const uint8_t ChildDepth = std::max(ExprTable[C0].Depth, C1 >= 0 ? ExprTable[C1].Depth : uint8_t {0});
          const uint8_t ByteSize = static_cast<uint8_t>(IR::OpSizeToSize(LoadSize));
          uint64_t GuestAddr = 0;
          bool SameImageSection = false;
          if (ChildDepth + 1 <= MaxExprDepth && TryEvalLoadGuestAddr(C0, C1, LMS->OffsetType, LMS->OffsetScale, ByteSize, false, GuestAddr) &&
              QueryRORange(GuestAddr, ByteSize, SameImageSection)) {
            ExprEntry E {};
            E.ExprKind = ExprEntry::Kind::ReadOnlyLoadMemSigned;
            E.Op = OP_LOADMEMSIGNED;
            E.Size = DestSize;
            E.ElementSize = IROp->ElementSize;
            E.Class = RegClass::GPR;
            E.Aux0 = static_cast<uint8_t>(LMS->Align);
            E.Aux1 = static_cast<uint8_t>(LMS->OffsetType);
            E.Imm0 = LMS->OffsetScale;
            E.Imm1 = static_cast<uint64_t>(LoadSize);
            E.Child0 = C0;
            E.Child1 = C1;
            E.Depth = static_cast<uint8_t>(ChildDepth + 1);
            E.ROGuestAddr = GuestAddr;
            E.ROByteSize = ByteSize;
            E.ROSameImageSection = SameImageSection;
            E.Cost = 4U + ExprTable[C0].Cost + (C1 >= 0 ? ExprTable[C1].Cost : 0U);
            E.StandaloneEligible = true;
            return InternExpr(E);
          }
        }
      }
      return -1;
    }

    if (Op == OP_VBROADCASTFROMMEM && ROQuery != nullptr) {
      const auto* BM = IROp->C<IROp_VBroadcastFromMem>();
      const OpSize Size = IROp->Size;
      const OpSize ElemSize = IROp->ElementSize;
      const bool ValidSize = (Size == OpSize::i128Bit || Size == OpSize::i256Bit);
      const bool ValidElem = (ElemSize == OpSize::i8Bit || ElemSize == OpSize::i16Bit || ElemSize == OpSize::i32Bit ||
                              ElemSize == OpSize::i64Bit || ElemSize == OpSize::i128Bit);
      if (ValidSize && ValidElem) {
        const uint8_t ByteSize = static_cast<uint8_t>(IR::OpSizeToSize(ElemSize));
        const int32_t Off = BM->Offset;
        const bool ValidOffset =
          (Off == 0) || (ElemSize == OpSize::i128Bit ?
                           (Size == OpSize::i256Bit && (Off & 15) == 0 && Off >= -128 && Off <= 112) :
                           (Off >= 0 && (Off % static_cast<int32_t>(ByteSize)) == 0 && Off <= 63 * static_cast<int32_t>(ByteSize)));
        const int32_t C0 = ValidOffset ? InternArg(BM->Address, OldSSACount) : -1;
        if (C0 >= 0) {
          const uint8_t ChildDepth = ExprTable[C0].Depth;
          uint64_t BaseAddr = 0;
          uint64_t GuestAddr = 0;
          bool SameImageSection = false;
          if (ChildDepth + 1 <= MaxExprDepth && TryEvalConstAddr(C0, BaseAddr) &&
              AddSignedOffsetChecked(BaseAddr, static_cast<int64_t>(BM->Offset), GuestAddr) &&
              QueryRORange(GuestAddr, ByteSize, SameImageSection)) {
            ExprEntry E {};
            E.ExprKind = ExprEntry::Kind::ReadOnlyVBroadcastFromMem;
            E.Op = OP_VBROADCASTFROMMEM;
            E.Size = Size;
            E.ElementSize = ElemSize;
            E.Class = RegClass::FPR;
            E.Imm0 = static_cast<uint64_t>(static_cast<int64_t>(BM->Offset));
            E.Child0 = C0;
            E.Depth = static_cast<uint8_t>(ChildDepth + 1);
            E.ROGuestAddr = GuestAddr;
            E.ROByteSize = ByteSize;
            E.ROSameImageSection = SameImageSection;
            E.Cost = 4U + ExprTable[C0].Cost;
            E.StandaloneEligible = true;
            return InternExpr(E);
          }
        }
      }
      return -1;
    }

    if (Op == OP_VLOADVECTOREXTEND && ROQuery != nullptr) {
      const auto* LVE = IROp->C<IROp_VLoadVectorExtend>();
      const OpSize Size = IROp->Size;
      const OpSize SrcElem = IROp->ElementSize;
      const OpSize DstElem = LVE->DstElementSize;
      const bool ValidSize = (Size == OpSize::i128Bit || Size == OpSize::i256Bit);
      const bool ValidSrc = (SrcElem == OpSize::i8Bit || SrcElem == OpSize::i16Bit || SrcElem == OpSize::i32Bit);
      const bool ValidDst = (DstElem == OpSize::i16Bit || DstElem == OpSize::i32Bit || DstElem == OpSize::i64Bit);
      if (ValidSize && ValidSrc && ValidDst && SrcElem < DstElem) {
        const int32_t C0 = InternArg(LVE->Addr, OldSSACount);
        const bool HasOffset = !LVE->Offset.IsInvalid();
        const int32_t C1 = HasOffset ? InternArg(LVE->Offset, OldSSACount) : -1;
        if (C0 >= 0 && (!HasOffset || C1 >= 0)) {
          const uint8_t ChildDepth = std::max(ExprTable[C0].Depth, C1 >= 0 ? ExprTable[C1].Depth : uint8_t {0});
          const uint8_t ByteSize = static_cast<uint8_t>((IR::OpSizeToSize(Size) / IR::OpSizeToSize(DstElem)) * IR::OpSizeToSize(SrcElem));
          uint64_t GuestAddr = 0;
          bool SameImageSection = false;
          if (ChildDepth + 1 <= MaxExprDepth &&
              TryEvalLoadGuestAddr(C0, C1, LVE->OffsetType, LVE->OffsetScale, ByteSize, Size == OpSize::i256Bit, GuestAddr) &&
              QueryRORange(GuestAddr, ByteSize, SameImageSection)) {
            ExprEntry E {};
            E.ExprKind = ExprEntry::Kind::ReadOnlyVLoadVectorExtend;
            E.Op = OP_VLOADVECTOREXTEND;
            E.Size = Size;
            E.ElementSize = SrcElem;
            E.Class = RegClass::FPR;
            E.Aux0 = static_cast<uint8_t>(DstElem);
            E.Aux1 = static_cast<uint8_t>(LVE->OffsetType);
            E.Imm0 = LVE->OffsetScale;
            E.Imm1 = LVE->Signed ? 1ULL : 0ULL;
            E.Child0 = C0;
            E.Child1 = C1;
            E.Depth = static_cast<uint8_t>(ChildDepth + 1);
            E.ROGuestAddr = GuestAddr;
            E.ROByteSize = ByteSize;
            E.ROSameImageSection = SameImageSection;
            E.Cost = 4U + ExprTable[C0].Cost + (C1 >= 0 ? ExprTable[C1].Cost : 0U);
            E.StandaloneEligible = true;
            return InternExpr(E);
          }
        }
      }
      return -1;
    }

    if (Op == OP_VLOADNONTEMPORAL && ROQuery != nullptr) {
      const auto* LNT = IROp->C<IROp_VLoadNonTemporal>();
      const OpSize Size = IROp->Size;
      if (Size == OpSize::i128Bit || Size == OpSize::i256Bit) {
        const uint8_t ByteSize = static_cast<uint8_t>(IR::OpSizeToSize(Size));
        if ((LNT->Offset % static_cast<int32_t>(ByteSize)) == 0) {
          const int32_t C0 = InternArg(LNT->Addr, OldSSACount);
          if (C0 >= 0) {
            const uint8_t ChildDepth = ExprTable[C0].Depth;
            uint64_t BaseAddr = 0;
            uint64_t GuestAddr = 0;
            bool SameImageSection = false;
            if (ChildDepth + 1 <= MaxExprDepth && TryEvalConstAddr(C0, BaseAddr) &&
                AddSignedOffsetChecked(BaseAddr, static_cast<int64_t>(LNT->Offset), GuestAddr) &&
                QueryRORange(GuestAddr, ByteSize, SameImageSection)) {
              ExprEntry E {};
              E.ExprKind = ExprEntry::Kind::ReadOnlyVLoadNonTemporal;
              E.Op = OP_VLOADNONTEMPORAL;
              E.Size = Size;
              E.ElementSize = IROp->ElementSize;
              E.Class = RegClass::FPR;
              E.Imm0 = static_cast<uint64_t>(static_cast<int64_t>(LNT->Offset));
              E.Child0 = C0;
              E.Depth = static_cast<uint8_t>(ChildDepth + 1);
              E.ROGuestAddr = GuestAddr;
              E.ROByteSize = ByteSize;
              E.ROSameImageSection = SameImageSection;
              E.Cost = 4U + ExprTable[C0].Cost;
              E.StandaloneEligible = true;
              return InternExpr(E);
            }
          }
        }
      }
      return -1;
    }

    // Slot loads, write-throughs and tag updates stay in the loop. Only
    // the address and its invariant inputs (including TOP) can move.
    if (IsPureHoistableOp(IROp, FPCRModified) || (Op == OP_FORMCONTEXTADDRESS && !AllContextWritten)) {
      const int NumArgs = IR::GetRAArgs(Op);
      if (NumArgs < 1 || NumArgs > 4) {
        return -1;
      }
      uint64_t VaryingBits = 0;
      auto ResolvePartial = [&](unsigned Index) -> int32_t {
        const auto Source = IROp->Args[Index];
        if (!IsValidDynamicArg(View, Source) || Source.ID().Value >= OldSSACount) {
          return -1;
        }
        int32_t Value = NodeToExpr[Source.ID().Value];
        if (!IsPartialGPR(Value) && Value != PartialGPRLow32) {
          return -1;
        }
        unsigned Shift = 0;
        const uint64_t Read = GPRReadMask(View, IROp, Index, Shift);
        const bool Low32 = Value == PartialGPRLow32;
        if (Low32) {
          // Bypass a zero-extension only if its high half is unused.
          if (Read > UINT32_MAX) {
            return -1;
          }
          Value = NodeToExpr[View.GetOp<IROp_Bfe>(Source)->Src.ID().Value];
        }
        const auto& Input = ExprTable[PartialExpr(Value)];
        if (Input.Size != OpSize::i64Bit && (Input.Size != OpSize::i32Bit || Read > UINT32_MAX)) {
          return -1;
        }
        const uint64_t Observed = Input.VaryingBits & Read;
        if (!Observed) {
          return PartialExpr(Value);
        }
        if (Shift) {
          // The shift itself can still change. Keep it as an unpinnable
          // child, with the affected bits in the result's coordinates.
          VaryingBits = Op == OP_LSHR ? Observed >> Shift : Observed << Shift;
          return PartialExpr(Value);
        }
        if (!Low32 && Op == OP_BFE && IROp->C<IROp_Bfe>()->Width == 32 && !IROp->C<IROp_Bfe>()->lsb) {
          return PartialGPRLow32;
        }
        return -1;
      };
      int32_t C0 = InternArg(IROp->Args[0], OldSSACount);
      if (C0 < 0) {
        C0 = ResolvePartial(0);
        if (C0 < 0) {
          return C0;
        }
      }
      int32_t C1 = -1;
      if (NumArgs >= 2) {
        const bool OptionalKey = (Op == OP_VAESENC || Op == OP_VAESENCLAST || Op == OP_VAESDEC || Op == OP_VAESDECLAST);
        if (OptionalKey && IROp->Args[1].IsInvalid()) {
          C1 = -1;
        } else {
          C1 = InternArg(IROp->Args[1], OldSSACount);
          if (C1 < 0 && Op == OP_ANDSHIFT) {
            C1 = ResolvePartial(1);
          }
          if (C1 < 0) {
            return -1;
          }
        }
      }
      if ((Op == OP_PDEP || Op == OP_PEXT) && (C1 < 0 || ExprTable[C1].ExprKind != ExprEntry::Kind::InlineConst)) {
        return -1;
      }
      int32_t C2 = -1;
      if (NumArgs >= 3) {
        if (Op == OP_VSHA256U1 && IROp->Args[2].IsInvalid()) {
          C2 = -1;
        } else {
          C2 = InternArg(IROp->Args[2], OldSSACount);
          if (C2 < 0) {
            return -1;
          }
        }
      }
      int32_t C3 = -1;
      if (NumArgs == 4) {
        C3 = InternArg(IROp->Args[3], OldSSACount);
        if (C3 < 0) {
          return -1;
        }
      }
      if (IsCommutativeIntOp(Op) && C0 >= 0 && C1 >= 0 && C0 > C1 && ExprTable[C0].ExprKind != ExprEntry::Kind::InlineConst &&
          ExprTable[C1].ExprKind != ExprEntry::Kind::InlineConst) {
        std::swap(C0, C1);
      }
      const uint8_t ChildDepth = std::max({ExprTable[C0].Depth, C1 >= 0 ? ExprTable[C1].Depth : uint8_t {0},
                                           C2 >= 0 ? ExprTable[C2].Depth : uint8_t {0}, C3 >= 0 ? ExprTable[C3].Depth : uint8_t {0}});
      if (ChildDepth + 1 > MaxExprDepth) {
        return -1;
      }

      const RegClass Class = GetNodeRegClass(IROp);
      if (Class != RegClass::GPR && Class != RegClass::FPR) {
        return -1;
      }

      ExprEntry E {};
      E.ExprKind = ExprEntry::Kind::PureOp;
      E.Op = Op;
      E.Size = IROp->Size;
      E.ElementSize = IROp->ElementSize;
      E.Class = Class;
      E.Child0 = C0;
      E.Child1 = C1;
      E.Child2 = C2;
      E.Child3 = C3;
      E.Depth = static_cast<uint8_t>(ChildDepth + 1);
      E.Cost = PureOpCost(Op) + ExprTable[C0].Cost + (C1 >= 0 ? ExprTable[C1].Cost : 0U) + (C2 >= 0 ? ExprTable[C2].Cost : 0U) +
               (C3 >= 0 ? ExprTable[C3].Cost : 0U);
      if (VaryingBits) {
        E.VaryingBits = VaryingBits;
        return PartialGPRBase - InternExpr(E);
      }
      E.StandaloneEligible = true;

      switch (Op) {
      case OP_BFE: {
        const auto* Bfe = IROp->C<IROp_Bfe>();
        E.Aux0 = Bfe->Width;
        E.Aux1 = Bfe->lsb;
        // 32-bit zero-extending Bfe of an SRA register is folded away for free by KillMove.
        if (Bfe->Width == 32 && Bfe->lsb == 0 && ExprTable[C0].ExprKind == ExprEntry::Kind::SRALoad) {
          E.StandaloneEligible = false;
        }
        break;
      }
      case OP_SBFE: {
        const auto* Sbfe = IROp->C<IROp_Sbfe>();
        E.Aux0 = Sbfe->Width;
        E.Aux1 = Sbfe->lsb;
        break;
      }
      case OP_BFI: {
        const auto* Bfi = IROp->C<IROp_Bfi>();
        E.Aux0 = Bfi->Width;
        E.Aux1 = Bfi->lsb;
        break;
      }
      case OP_BFXIL: {
        const auto* Bfxil = IROp->C<IROp_Bfxil>();
        E.Aux0 = Bfxil->Width;
        E.Aux1 = Bfxil->lsb;
        break;
      }
      case OP_EXTR: E.Aux0 = IROp->C<IROp_Extr>()->LSB; break;
      case OP_ADDSHIFT:
      case OP_SUBSHIFT:
      case OP_ANDSHIFT:
      case OP_XORSHIFT:
      case OP_XORNSHIFT: {
        const auto* Sh = IROp->C<IROp_AddShift>();
        E.Aux0 = static_cast<uint8_t>(Sh->Shift);
        E.Aux1 = Sh->ShiftAmount;
        break;
      }
      case OP_ORLSHL:
      case OP_ORLSHR:
      case OP_ORNROR: {
        const auto* OrSh = IROp->C<IROp_Orlshl>();
        E.Aux0 = OrSh->BitShift;
        break;
      }
      case OP_VMOV:
        if (IROp->Size == OpSize::i128Bit && ExprTable[C0].ExprKind == ExprEntry::Kind::SRALoad) {
          E.StandaloneEligible = false;
        }
        break;
      case OP_VINSGPR: E.Aux0 = IROp->C<IROp_VInsGPR>()->DestIdx; break;
      case OP_VEXTRACTTOGPR: E.Aux0 = IROp->C<IROp_VExtractToGPR>()->Index; break;
      case OP_VDUPELEMENT: E.Aux0 = IROp->C<IROp_VDupElement>()->Index; break;
      case OP_VSHLI: E.Aux0 = IROp->C<IROp_VShlI>()->BitShift; break;
      case OP_VUSHRI: E.Aux0 = IROp->C<IROp_VUShrI>()->BitShift; break;
      case OP_VSSHRI: E.Aux0 = IROp->C<IROp_VSShrI>()->BitShift; break;
      case OP_VUSHRNI: E.Aux0 = IROp->C<IROp_VUShrNI>()->BitShift; break;
      case OP_VSSHLL: E.Aux0 = IROp->C<IROp_VSSHLL>()->BitShift; break;
      case OP_VSSHLL2: E.Aux0 = IROp->C<IROp_VSSHLL2>()->BitShift; break;
      case OP_VINSELEMENT: {
        const auto* Ins = IROp->C<IROp_VInsElement>();
        E.Aux0 = Ins->DestIdx;
        E.Aux1 = Ins->SrcIdx;
        break;
      }
      case OP_VEXTR: E.Aux0 = IROp->C<IROp_VExtr>()->Index; break;
      case OP_VANDIMM: E.Imm0 = IROp->C<IROp_VAndImm>()->Immediate; break;
      case OP_VFMULELEMENT: E.Aux0 = IROp->C<IROp_VFMulElement>()->Index; break;
      case OP_VFMLAELEMENT: E.Aux0 = IROp->C<IROp_VFMLAElement>()->Index; break;
      case OP_VFMLSELEMENT: E.Aux0 = IROp->C<IROp_VFMLSElement>()->Index; break;
      case OP_VFNMLAELEMENT: E.Aux0 = IROp->C<IROp_VFNMLAElement>()->Index; break;
      case OP_VFNMLSELEMENT: E.Aux0 = IROp->C<IROp_VFNMLSElement>()->Index; break;
      case OP_VFADDSCALARINSERT: E.Aux0 = IROp->C<IROp_VFAddScalarInsert>()->ZeroUpperBits ? 1U : 0U; break;
      case OP_VFSUBSCALARINSERT: E.Aux0 = IROp->C<IROp_VFSubScalarInsert>()->ZeroUpperBits ? 1U : 0U; break;
      case OP_VFMULSCALARINSERT: E.Aux0 = IROp->C<IROp_VFMulScalarInsert>()->ZeroUpperBits ? 1U : 0U; break;
      case OP_VFDIVSCALARINSERT: E.Aux0 = IROp->C<IROp_VFDivScalarInsert>()->ZeroUpperBits ? 1U : 0U; break;
      case OP_VFSQRTSCALARINSERT: E.Aux0 = IROp->C<IROp_VFSqrtScalarInsert>()->ZeroUpperBits ? 1U : 0U; break;
      case OP_VFRSQRTSCALARINSERT: E.Aux0 = IROp->C<IROp_VFRSqrtScalarInsert>()->ZeroUpperBits ? 1U : 0U; break;
      case OP_VFRECPSCALARINSERT: E.Aux0 = IROp->C<IROp_VFRecpScalarInsert>()->ZeroUpperBits ? 1U : 0U; break;
      case OP_VFTOFSCALARINSERT: {
        const auto* FToF = IROp->C<IROp_VFToFScalarInsert>();
        E.Aux0 = static_cast<uint8_t>(FToF->SrcElementSize);
        E.Aux1 = FToF->ZeroUpperBits ? 1U : 0U;
        break;
      }
      case OP_VSTOFGPRINSERT: {
        const auto* SToF = IROp->C<IROp_VSToFGPRInsert>();
        E.Aux0 = static_cast<uint8_t>(SToF->SrcElementSize);
        E.Aux1 = SToF->ZeroUpperBits ? 1U : 0U;
        break;
      }
      case OP_VSTOFVECTORINSERT: {
        const auto* SToF = IROp->C<IROp_VSToFVectorInsert>();
        E.Aux0 = static_cast<uint8_t>(SToF->SrcElementSize);
        E.Aux1 = static_cast<uint8_t>(SToF->HasTwoElements);
        E.Imm0 = SToF->ZeroUpperBits ? 1ULL : 0ULL;
        break;
      }
      case OP_VFTOISCALARINSERT: {
        const auto* FToI = IROp->C<IROp_VFToIScalarInsert>();
        E.Aux0 = static_cast<uint8_t>(FToI->Round);
        E.Aux1 = FToI->ZeroUpperBits ? 1U : 0U;
        break;
      }
      case OP_VFCMPSCALARINSERT: {
        const auto* FCmp = IROp->C<IROp_VFCMPScalarInsert>();
        E.Aux0 = static_cast<uint8_t>(FCmp->Op);
        E.Aux1 = FCmp->ZeroUpperBits ? 1U : 0U;
        break;
      }
      case OP_FLOAT_FROMGPR_S: E.Aux0 = static_cast<uint8_t>(IROp->C<IROp_Float_FromGPR_S>()->SrcElementSize); break;
      case OP_FLOAT_FTOF: E.Aux0 = static_cast<uint8_t>(IROp->C<IROp_Float_FToF>()->SrcElementSize); break;
      case OP_FLOAT_TOGPR_ZS: E.Aux0 = static_cast<uint8_t>(IROp->C<IROp_Float_ToGPR_ZS>()->SrcElementSize); break;
      case OP_VECTOR_FTOF: E.Aux0 = static_cast<uint8_t>(IROp->C<IROp_Vector_FToF>()->SrcElementSize); break;
      case OP_VECTOR_FTOI: E.Aux0 = static_cast<uint8_t>(IROp->C<IROp_Vector_FToI>()->Round); break;
      case OP_VECTOR_F64TOI32: {
        const auto* F64 = IROp->C<IROp_Vector_F64ToI32>();
        E.Aux0 = static_cast<uint8_t>(F64->Round);
        E.Aux1 = F64->EnsureZeroUpperHalf ? 1U : 0U;
        break;
      }
      case OP_PARITY: {
        const auto* P = IROp->C<IROp_Parity>();
        E.Aux0 = P->Mask ? 1U : 0U;
        E.Aux1 = P->Invert ? 1U : 0U;
        break;
      }
      case OP_CRC32: E.Aux0 = static_cast<uint8_t>(IROp->C<IROp_CRC32>()->SrcSize); break;
      case OP_PCLMUL: E.Aux0 = IROp->C<IROp_PCLMUL>()->Selector; break;
      case OP_VAESKEYGENASSIST: E.Aux0 = IROp->C<IROp_VAESKeyGenAssist>()->RCON; break;
      case OP_VUSHRNI2: E.Aux0 = IROp->C<IROp_VUShrNI2>()->BitShift; break;
      case OP_VRSHRN: E.Aux0 = IROp->C<IROp_VRSHRN>()->BitShift; break;
      case OP_VRSHRNPAIR: E.Aux0 = IROp->C<IROp_VRSHRNPair>()->BitShift; break;
      case OP_VMLAELEMENT: E.Aux0 = IROp->C<IROp_VMLAElement>()->Index; break;
      case OP_VMLSELEMENT: E.Aux0 = IROp->C<IROp_VMLSElement>()->Index; break;
      case OP_VMULELEMENT: E.Aux0 = IROp->C<IROp_VMulElement>()->Index; break;
      case OP_VUSHL: E.Aux0 = IROp->C<IROp_VUShl>()->RangeCheck ? 1U : 0U; break;
      case OP_VUSHR: E.Aux0 = IROp->C<IROp_VUShr>()->RangeCheck ? 1U : 0U; break;
      case OP_VSSHR: E.Aux0 = IROp->C<IROp_VSShr>()->RangeCheck ? 1U : 0U; break;
      case OP_VSRSHR: E.Aux0 = IROp->C<IROp_VSRSHR>()->BitShift; break;
      case OP_VSQSHL: E.Aux0 = IROp->C<IROp_VSQSHL>()->BitShift; break;
      case OP_VUQSHL: E.Aux0 = IROp->C<IROp_VUQSHL>()->BitShift; break;
      case OP_VXAR: E.Aux0 = IROp->C<IROp_VXar>()->Rotate; break;
      case OP_VBLENDIMM: E.Imm0 = IROp->C<IROp_VBlendImm>()->Selector; break;
      case OP_VECTOR_FTOISIZED: {
        const auto* FToI = IROp->C<IROp_Vector_FToISized>();
        E.Aux0 = FToI->HostRound ? 1U : 0U;
        E.Aux1 = static_cast<uint8_t>(FToI->IntSize);
        break;
      }
      case OP_VECTOR_FTOFINTERLEAVED: {
        const auto* FToF = IROp->C<IROp_Vector_FToFInterleaved>();
        E.Aux0 = static_cast<uint8_t>(FToF->SrcElementSize);
        E.Aux1 = FToF->Odd ? 1U : 0U;
        break;
      }
      case OP_VFCADD: E.Imm0 = IROp->C<IROp_VFCADD>()->Rotate; break;
      default: break;
      }

      return InternExpr(E);
    }

    return -1;
  };

  // Step 3 helper: Value-number invariant expressions in block B with intra-block SRA
  // StoreRegister -> LoadRegister value forwarding (plus optional header-to-body entry seeds),
  // and mark strictly shadowed StoreRegister nodes overwritten later in the same block with no
  // intervening faults.
  auto ScanBlockExpressionsAndShadowedStores = [&](uint32_t B, uint32_t OldSSACount, bool AllContextWritten, bool FPCRModified,
                                                   const std::array<int32_t, 32>* SeedGPRVal = nullptr,
                                                   const std::array<int32_t, 32>* SeedFPRVal = nullptr,
                                                   const std::array<OpSize, 32>* SeedFPRSize = nullptr,
                                                   std::array<int32_t, 32>* OutExitGPRVal = nullptr, std::array<int32_t, 32>* OutExitFPRVal = nullptr,
                                                   std::array<OpSize, 32>* OutExitFPRSize = nullptr) {
    std::array<int32_t, 32> LocalGPRVal;
    std::array<int32_t, 32> LocalFPRVal;
    std::array<OpSize, 32> LocalFPRSize;
    if (SeedGPRVal != nullptr) {
      LocalGPRVal = *SeedGPRVal;
    } else {
      LocalGPRVal.fill(-1);
    }
    if (SeedFPRVal != nullptr && SeedFPRSize != nullptr) {
      LocalFPRVal = *SeedFPRVal;
      LocalFPRSize = *SeedFPRSize;
    } else {
      LocalFPRVal.fill(-1);
      LocalFPRSize.fill(OpSize::iInvalid);
    }

    BlockOps.clear();
    for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
      BlockOps.push_back(CodeNode);
      const uint32_t NodeID = View.GetID(CodeNode).Value;
      const IROps Op = IROp->Op;

      if (Op == OP_STOREREGISTER) {
        const PhysicalRegister Reg(CodeNode);
        const auto* StoreOp = IROp->C<IROp_StoreRegister>();
        const int32_t ValExpr = IsValidDynamicArg(View, StoreOp->Value) ? InternArg(StoreOp->Value, OldSSACount) : -1;
        if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
          LocalGPRVal[Reg.Reg] = (ValExpr >= 0 && ExprTable[ValExpr].Class == RegClass::GPR) ? ValExpr : -2;
          // A mov through another SRA register can feed a masked read in
          // this block. Do not export this partial fact to successor seeds.
          if (ValExpr < 0 && IsValidDynamicArg(View, StoreOp->Value) && StoreOp->Value.ID().Value < OldSSACount) {
            const int32_t Source = NodeToExpr[StoreOp->Value.ID().Value];
            if (IsPartialGPR(Source) && ExprTable[PartialExpr(Source)].Size == IROp->Size) {
              LocalGPRVal[Reg.Reg] = Source;
            }
          }
        } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
          if (ValExpr >= 0 && ExprTable[ValExpr].Class == RegClass::FPR && IROp->Size != OpSize::iInvalid) {
            LocalFPRVal[Reg.Reg] = ValExpr;
            LocalFPRSize[Reg.Reg] = IROp->Size;
          } else {
            LocalFPRVal[Reg.Reg] = -2;
            LocalFPRSize[Reg.Reg] = OpSize::iInvalid;
          }
        }
        continue;
      }

      if (Op == OP_STOREPF) {
        if (Config.FirstFlagReg < 32) {
          LocalGPRVal[Config.FirstFlagReg] = -2;
        }
        continue;
      }
      if (Op == OP_STOREAF) {
        if (Config.FirstFlagReg + 1 < 32) {
          LocalGPRVal[Config.FirstFlagReg + 1] = -2;
        }
        continue;
      }

      const int32_t ExprIdx = TryInternNode(CodeNode, IROp, OldSSACount, AllContextWritten, FPCRModified, /*AllowPrePinned=*/false,
                                            &LocalGPRVal, &LocalFPRVal, &LocalFPRSize);
      if (ExprIdx >= 0) {
        NodeToExpr[NodeID] = ExprIdx;
        if (Op != OP_COPY && Op != OP_LOADREGISTER) {
          ++ExprTable[ExprIdx].DefCount;
        }
      } else if (IsPartialGPR(ExprIdx) || ExprIdx == PartialGPRLow32) {
        NodeToExpr[NodeID] = ExprIdx;
      } else if (!IsSRAPreservingForForwarding(Op)) {
        LocalGPRVal.fill(-2);
        LocalFPRVal.fill(-2);
        LocalFPRSize.fill(OpSize::iInvalid);
      }
    }

    if (OutExitGPRVal != nullptr) {
      *OutExitGPRVal = LocalGPRVal;
    }
    if (OutExitFPRVal != nullptr) {
      *OutExitFPRVal = LocalFPRVal;
    }
    if (OutExitFPRSize != nullptr) {
      *OutExitFPRSize = LocalFPRSize;
    }

    // Backward pass: mark StoreRegister ops strictly overwritten later in this block with
    // no intervening potentially-faulting or side-effecting barrier.
    uint32_t SeenStoreGPR = 0U;
    uint32_t SeenStoreFPR = 0U;
    std::array<OpSize, 32> SeenStoreFPRSize;
    SeenStoreFPRSize.fill(OpSize::iInvalid);

    for (size_t idx = BlockOps.size(); idx-- > 0;) {
      OrderedNode* CodeNode = BlockOps[idx];
      const uint32_t NodeID = View.GetID(CodeNode).Value;
      const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
      const IROps Op = IROp->Op;

      if (Op == OP_STOREREGISTER) {
        const PhysicalRegister Reg(CodeNode);
        if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
          const uint32_t Bit = 1U << Reg.Reg;
          if ((SeenStoreGPR & Bit) != 0U) {
            if (NodeID < OldSSACount) {
              ShadowedStoreMark[NodeID] = 1;
            }
          } else {
            SeenStoreGPR |= Bit;
          }
        } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
          const uint32_t Bit = 1U << Reg.Reg;
          if ((SeenStoreFPR & Bit) != 0U && IROp->Size != OpSize::iInvalid && IROp->Size == SeenStoreFPRSize[Reg.Reg]) {
            if (NodeID < OldSSACount) {
              ShadowedStoreMark[NodeID] = 1;
            }
          } else if (IROp->Size != OpSize::iInvalid) {
            SeenStoreFPR |= Bit;
            SeenStoreFPRSize[Reg.Reg] = IROp->Size;
          } else {
            SeenStoreFPR &= ~Bit;
            SeenStoreFPRSize[Reg.Reg] = OpSize::iInvalid;
          }
        }
      } else if (Op == OP_STOREPF) {
        if (Config.FirstFlagReg < 32) {
          SeenStoreGPR &= ~(1U << Config.FirstFlagReg);
        }
      } else if (Op == OP_STOREAF) {
        if (Config.FirstFlagReg + 1 < 32) {
          SeenStoreGPR &= ~(1U << (Config.FirstFlagReg + 1));
        }
      } else if (!IsNonFaultingSRAPreservingOp(Op)) {
        SeenStoreGPR = 0U;
        SeenStoreFPR = 0U;
      }
    }
  };

  const uint32_t PinnedFPRBase = Config.NumStaticFPRs != 0 ? Config.NumStaticFPRs : 8U;
  auto ExprUsesPinnedSRAFPR = [&](auto& Self, int32_t ExprIdx) -> bool {
    if (ExprIdx < 0) {
      return false;
    }
    const auto& E = ExprTable[ExprIdx];
    if (E.ExprKind == ExprEntry::Kind::SRALoad && E.Class == RegClass::FPR && E.Imm0 >= PinnedFPRBase) {
      return true;
    }
    return Self(Self, E.Child0) || Self(Self, E.Child1) || Self(Self, E.Child2) || Self(Self, E.Child3);
  };

  bool CFGDirty = false;

  // Step 7 helper: Select or synthesize a dedicated preheader before TargetHeaderID,
  // preserving fallthrough layout and propagating InheritedReserved pins into new preheaders.
  auto EmitPreheaderAndRedirect = [&](uint32_t TargetHeaderID, const fextl::vector<uint32_t>& TargetOutsidePreds, uint64_t NewPinnedMask,
                                      uint32_t& OutPreheaderID, OrderedNode*& OutPreheaderTerminator) {
    OutPreheaderID = ~0U;
    OutPreheaderTerminator = nullptr;

    auto CanReusePreheader = [&](uint32_t PredID) -> bool {
      if (TargetOutsidePreds.size() != 1 || PredID >= BlockCount || BlockNodes[PredID] == nullptr || BlockTerminators[PredID] == nullptr) {
        return false;
      }
      if (BlockReservedRegs[PredID] != 0ULL || BlockPrePinnedOutMask[PredID] != 0ULL) {
        return false;
      }
      const auto* PredBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[PredID]);
      const auto* HeaderBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[TargetHeaderID]);
      if (PredBlockOp->NumPinnedFPRs != HeaderBlockOp->NumPinnedFPRs ||
          (PredBlockOp->PinnedFPRSlots != 0 && PredBlockOp->PinnedFPRSlots != HeaderBlockOp->PinnedFPRSlots)) {
        return false;
      }
      const auto* TermOp = View.GetOp<IROp_Header>(BlockTerminators[PredID]);
      if (TermOp->Op != OP_JUMP) {
        return false;
      }
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[PredID])) {
        if (IR::GetHasDest(IROp->Op) && PhysicalRegister(CodeNode).IsInvalid() && CodeNode->GetUses() == 0) {
          return false;
        }
      }
      return true;
    };

    if (CanReusePreheader(TargetOutsidePreds[0])) {
      OutPreheaderID = TargetOutsidePreds[0];
      OutPreheaderTerminator = BlockTerminators[OutPreheaderID];
      return;
    }

    // Create a fresh preheader block. If there is a single outside predecessor whose fallthrough
    // is TargetHeaderID immediately following it in block order, insert the preheader between
    // Pred and TargetHeaderID to preserve zero-branch fallthrough.
    OrderedNode* InsertAfterNode = LastBlockNode;
    if (TargetOutsidePreds.size() == 1) {
      const uint32_t PredID = TargetOutsidePreds[0];
      if (PredID < BlockCount && BlockTerminators[PredID] != nullptr && BlockOrder[TargetHeaderID] == BlockOrder[PredID] + 1U) {
        const auto* TermOp = View.GetOp<IROp_Header>(BlockTerminators[PredID]);
        if (TermOp->Op == OP_CONDJUMP) {
          const auto* CJ = TermOp->C<IROp_CondJump>();
          const uint32_t FalseID = View.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID;
          if (FalseID == TargetHeaderID) {
            InsertAfterNode = BlockNodes[PredID];
          }
        } else if (TermOp->Op == OP_JUMP) {
          const uint32_t TargetID = View.GetOp<IROp_CodeBlock>(TermOp->C<IROp_Jump>()->TargetBlock)->ID;
          if (TargetID == TargetHeaderID) {
            InsertAfterNode = BlockNodes[PredID];
          }
        }
      }
    }

    auto NewBlock = IREmit->CreateNewCodeBlockAfter(InsertAfterNode);
    const auto* HeaderBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[TargetHeaderID]);
    NewBlock.first->GuestEntryOffset = HeaderBlockOp->GuestEntryOffset;
    NewBlock.first->NumPinnedFPRs = HeaderBlockOp->NumPinnedFPRs;
    NewBlock.first->PinnedFPRSlots = HeaderBlockOp->PinnedFPRSlots;
    OutPreheaderID = NewBlock.first->ID;

    if (InsertAfterNode == LastBlockNode) {
      LastBlockNode = NewBlock.Node;
    }

    auto OldCursor = IREmit->GetWriteCursor();
    IREmit->SetWriteCursor(IREmit->UnwrapNode(NewBlock.first->Begin));
    auto Jump = IREmit->_Jump(BlockNodes[TargetHeaderID]);
    OutPreheaderTerminator = Jump.Node;
    IREmit->SetWriteCursor(OldCursor);

    View = IREmit->ViewIR();

    for (uint32_t PredID : TargetOutsidePreds) {
      OrderedNode* PredTerm = BlockTerminators[PredID];
      if (PredTerm == nullptr) {
        continue;
      }
      auto* TermOp = View.GetOp<IROp_Header>(PredTerm);
      if (TermOp->Op == OP_JUMP) {
        auto* JumpOp = TermOp->CW<IROp_Jump>();
        if (View.GetOp<IROp_CodeBlock>(JumpOp->TargetBlock)->ID == TargetHeaderID) {
          IREmit->SetJumpTarget(JumpOp, NewBlock.Node);
        }
      } else if (TermOp->Op == OP_CONDJUMP) {
        auto* CJ = TermOp->CW<IROp_CondJump>();
        if (View.GetOp<IROp_CodeBlock>(CJ->TrueBlock)->ID == TargetHeaderID) {
          IREmit->SetTrueJumpTarget(CJ, NewBlock.Node);
        }
        if (View.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID == TargetHeaderID) {
          IREmit->SetFalseJumpTarget(CJ, NewBlock.Node);
        }
      } else if (TermOp->Op == OP_SWITCHJUMP) {
        auto* SwitchOp = TermOp->CW<IROp_SwitchJump>();
        const auto Targets = View.GetSwitchJumpTargets(SwitchOp);
        for (uint16_t i = 0; i < SwitchOp->Count; ++i) {
          if (!Targets[i].IsInvalid() && View.GetOp<IROp_CodeBlock>(Targets[i])->ID == TargetHeaderID) {
            IREmit->SetSwitchJumpTarget(SwitchOp, i, NewBlock.Node);
          }
        }
        if (!SwitchOp->FallbackBlock.IsInvalid() && View.GetOp<IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID == TargetHeaderID) {
          IREmit->SetSwitchJumpFallbackTarget(SwitchOp, NewBlock.Node);
        }
      }
    }

    if (BlockReservedRegs.size() <= OutPreheaderID) {
      BlockReservedRegs.resize(OutPreheaderID + 1, 0ULL);
      BlockPrePinnedOutMask.resize(OutPreheaderID + 1, 0ULL);
    }

    // Propagate any already-live pinned registers across TargetOutsidePreds -> NewBlock -> TargetHeaderID
    // so ConstrainedRAPass preserves outer/diamond pins across newly synthesized inner preheaders.
    uint64_t InheritedMask = BlockReservedRegs[TargetHeaderID];
    for (uint32_t PredID : TargetOutsidePreds) {
      const uint64_t PredLive = (PredID < BlockReservedRegs.size()) ? (BlockReservedRegs[PredID] | BlockPrePinnedOutMask[PredID]) : 0ULL;
      InheritedMask &= PredLive;
    }
    InheritedMask &= ~NewPinnedMask;
    if (InheritedMask != 0ULL) {
      BlockReservedRegs[OutPreheaderID] |= InheritedMask;
      const size_t PinSnapshotSize = RawBlockPins.size();
      for (size_t i = 0; i < PinSnapshotSize; ++i) {
        if (RawBlockPins[i].BlockID == TargetHeaderID && (InheritedMask & GetRegBit(RawBlockPins[i].Entry.Reg)) != 0ULL) {
          RawBlockPins.push_back({OutPreheaderID, RawBlockPins[i].Entry});
        }
      }
    }

    CFGDirty = true;
  };

  // Step 8 helper: Emit admitted expressions (and invariant dependencies) before PreheaderTerminator.
  auto EmitAdmittedInPreheader = [&](uint32_t PreheaderID, OrderedNode* PreheaderTerminator) {
    auto SavedCursor = IREmit->GetWriteCursor();
    IREmit->SetWriteCursorBefore(PreheaderTerminator);

    fextl::vector<uint32_t> TempConstExprs;

    auto FinalizeEmitted = [&](ExprEntry& E, OrderedNode* Result) -> OrderedNode* {
      E.EmittedRef = Result;
      if (Result != nullptr && E.ExprKind != ExprEntry::Kind::InlineConst) {
        const uint32_t NewID = IREmit->ViewIR().GetID(Result).Value;
        if (PrePinnedDefs.size() <= NewID) {
          PrePinnedDefs.resize(NewID + 1, 0);
        }
        if (E.Admitted) {
          Result->Reg = E.AssignedReg.Raw;
          Result->CurrentReg = E.AssignedReg.Raw;
          Result->FoundLastUse = 1;
          PrePinnedDefs[NewID] = 1;
          BlockPrePinnedOutMask[PreheaderID] |= GetRegBit(E.AssignedReg);
        } else {
          PrePinnedDefs[NewID] = 2;
        }
      }
      return Result;
    };

    auto EmitExpr = [&](auto& Self, uint32_t Idx) -> OrderedNode* {
      auto& E = ExprTable[Idx];
      if (E.ExprKind == ExprEntry::Kind::PrePinnedRef) {
        return E.PromotedSourceNode;
      }
      if (E.EmittedRef != nullptr) {
        return E.EmittedRef;
      }

      uint64_t FoldedConst = 0;
      if (E.ExprKind == ExprEntry::Kind::PureOp && TryEvalConstExpr(static_cast<int32_t>(Idx), FoldedConst)) {
        // Constant-fold all-constant scalar GPR expressions before emitting children so no
        // dead intermediate nodes are left in the preheader and forwarded Constant + InlineConst
        // combinations (e.g. Sub(InlineConstant(0), Constant(42))) collapse into a single Constant.
        OrderedNode* Result = IREmit->_Constant(static_cast<int64_t>(FoldedConst), ConstPad::NoPad, 0).Node;
        if (!E.Admitted) {
          TempConstExprs.push_back(Idx);
        }
        return FinalizeEmitted(E, Result);
      }

      OrderedNode* C0 = (E.Child0 >= 0) ? Self(Self, static_cast<uint32_t>(E.Child0)) : nullptr;
      OrderedNode* C1 = (E.Child1 >= 0) ? Self(Self, static_cast<uint32_t>(E.Child1)) : nullptr;
      OrderedNode* C2 = (E.Child2 >= 0) ? Self(Self, static_cast<uint32_t>(E.Child2)) : nullptr;
      OrderedNode* C3 = (E.Child3 >= 0) ? Self(Self, static_cast<uint32_t>(E.Child3)) : nullptr;

      OrderedNode* Result = nullptr;
      switch (E.ExprKind) {
      case ExprEntry::Kind::PrePinnedRef: return E.PromotedSourceNode;
      case ExprEntry::Kind::InlineConst: Result = IREmit->_InlineConstant(static_cast<int64_t>(E.Imm0)).Node; break;
      case ExprEntry::Kind::SRALoad: {
        auto Pair = IREmit->_LoadRegister(static_cast<uint32_t>(E.Imm0), E.Class, E.Size);
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::EntrypointOffset: {
        auto Pair = IREmit->_EntrypointOffset(E.Size, static_cast<int64_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::Constant: {
        auto Pair = IREmit->_Constant(static_cast<int64_t>(E.Imm0), ConstPad::NoPad, static_cast<int32_t>(static_cast<uint32_t>(E.Imm1)));
        Pair.first->Header.Size = E.Size;
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        if (!E.Admitted) {
          TempConstExprs.push_back(Idx);
        }
        break;
      }
      case ExprEntry::Kind::VectorImm: {
        auto Pair = IREmit->_VectorImm(E.Size, E.ElementSize, static_cast<uint8_t>(E.Imm0), E.Aux0, E.Aux1 != 0);
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::NamedVectorConst: {
        auto Pair = IREmit->_LoadNamedVectorConstant(E.Size, static_cast<NamedVectorConstant>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::NamedVectorIndexedConst: {
        auto Pair = IREmit->_LoadNamedVectorIndexedConstant(E.Size, static_cast<IndexNamedVectorConstant>(E.Imm0), static_cast<uint32_t>(E.Imm1));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::LoadContext: {
        auto Pair = IREmit->_LoadContext(E.Size, E.Class, static_cast<uint32_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::LoadDF: {
        auto Pair = IREmit->_LoadDF();
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::ReadOnlyLoadMem: {
        auto Pair = IREmit->_LoadMem(E.Class, E.Size, C0, C1 ? C1 : IREmit->Invalid(), static_cast<OpSize>(E.Aux0),
                                     static_cast<MemOffsetType>(E.Aux1), static_cast<uint8_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        RecordEmittedROPages(E.ROGuestAddr, E.ROByteSize, E.ROSameImageSection);
        break;
      }
      case ExprEntry::Kind::ReadOnlyLoadMemSigned: {
        auto Pair = IREmit->_LoadMemSigned(E.Size, static_cast<OpSize>(E.Imm1), C0, C1 ? C1 : IREmit->Invalid(),
                                           static_cast<OpSize>(E.Aux0), static_cast<MemOffsetType>(E.Aux1), static_cast<uint8_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        RecordEmittedROPages(E.ROGuestAddr, E.ROByteSize, E.ROSameImageSection);
        break;
      }
      case ExprEntry::Kind::ReadOnlyVBroadcastFromMem: {
        auto Pair = IREmit->_VBroadcastFromMem(E.Size, E.ElementSize, C0, static_cast<int16_t>(E.Imm0));
        Result = Pair.Node;
        RecordEmittedROPages(E.ROGuestAddr, E.ROByteSize, E.ROSameImageSection);
        break;
      }
      case ExprEntry::Kind::ReadOnlyVLoadVectorExtend: {
        auto Pair = IREmit->_VLoadVectorExtend(E.Size, E.ElementSize, static_cast<OpSize>(E.Aux0), E.Imm1 != 0, C0,
                                               C1 ? C1 : IREmit->Invalid(), static_cast<MemOffsetType>(E.Aux1), static_cast<uint8_t>(E.Imm0));
        Result = Pair.Node;
        RecordEmittedROPages(E.ROGuestAddr, E.ROByteSize, E.ROSameImageSection);
        break;
      }
      case ExprEntry::Kind::ReadOnlyVLoadNonTemporal: {
        auto Pair = IREmit->_VLoadNonTemporal(E.Size, C0, static_cast<int16_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        RecordEmittedROPages(E.ROGuestAddr, E.ROByteSize, E.ROSameImageSection);
        break;
      }
      case ExprEntry::Kind::PureOp: {
        // RFCE can strip dead flags from narrow ALU ops (e.g. i8/i16 OP_ANDWITHFLAGS -> OP_AND,
        // OP_ADDWITHFLAGS -> OP_ADD, OP_SUBWITHFLAGS -> OP_SUB, OP_ANDNWITHFLAGS -> OP_ANDN) in
        // place while retaining the narrow Header.Size. In ARM64 codegen every 32/64-only
        // ConvertSize scalar op runs at 32-bit W-register width for Size < i64Bit, whereas
        // IREmitter asserts Size == i32Bit || Size == i64Bit. Widen narrow sizes to i32Bit for
        // those ops while preserving exact E.Size for narrow-native ops and vectors.
        const OpSize GPR32Size = (E.Size < OpSize::i32Bit) ? OpSize::i32Bit : E.Size;
        switch (E.Op) {
        case OP_ADD: Result = IREmit->_Add(GPR32Size, C0, C1).Node; break;
        case OP_SUB: {
          // Defensive backstop: IREmitter::_Sub runs InlineSubtractZero(C0, C1) then
          // InlineLargeAddSub(C1). Materialize C0 if it is already an InlineConstant and
          // C1 is a Constant/InlineConstant so _Sub can never emit two inline constants.
          if (IREmit->IsValueInlineConstant(IREmit->WrapNode(C0)) &&
              (IREmit->IsValueConstant(IREmit->WrapNode(C1)) || IREmit->IsValueInlineConstant(IREmit->WrapNode(C1)))) {
            const int64_t Val0 = IREmit->ViewIR().GetOp<IROp_InlineConstant>(C0)->Constant;
            C0 = IREmit->_Constant(Val0, ConstPad::NoPad, 0).Node;
            const uint32_t HelperID = IREmit->ViewIR().GetID(C0).Value;
            if (PrePinnedDefs.size() <= HelperID) {
              PrePinnedDefs.resize(HelperID + 1, 0);
            }
            PrePinnedDefs[HelperID] = 2;
          }
          Result = IREmit->_Sub(GPR32Size, C0, C1).Node;
          break;
        }
        case OP_AND: Result = IREmit->_And(GPR32Size, C0, C1).Node; break;
        case OP_OR: Result = IREmit->_Or(GPR32Size, C0, C1).Node; break;
        case OP_XOR: Result = IREmit->_Xor(GPR32Size, C0, C1).Node; break;
        case OP_ANDN: Result = IREmit->_Andn(GPR32Size, C0, C1).Node; break;
        case OP_LSHL: Result = IREmit->_Lshl(GPR32Size, C0, C1).Node; break;
        case OP_LSHR: Result = IREmit->_Lshr(GPR32Size, C0, C1).Node; break;
        case OP_ASHR: Result = IREmit->_Ashr(E.Size, C0, C1).Node; break;
        case OP_ROR: Result = IREmit->_Ror(GPR32Size, C0, C1).Node; break;
        case OP_MUL: Result = IREmit->_Mul(GPR32Size, C0, C1).Node; break;
        case OP_UMUL: Result = IREmit->_UMul(GPR32Size, C0, C1).Node; break;
        case OP_SMULL: Result = IREmit->_SMull(C0, C1).Node; break;
        case OP_UMULL: Result = IREmit->_UMull(C0, C1).Node; break;
        case OP_MULADD: Result = IREmit->_MulAdd(GPR32Size, C0, C1, C2).Node; break;
        case OP_MULSUB: Result = IREmit->_MulSub(GPR32Size, C0, C1, C2).Node; break;
        case OP_SMULADDL: Result = IREmit->_SMulAddL(C0, C1, C2).Node; break;
        case OP_SMULSUBL: Result = IREmit->_SMulSubL(C0, C1, C2).Node; break;
        case OP_UMULADDL: Result = IREmit->_UMulAddL(C0, C1, C2).Node; break;
        case OP_UMULSUBL: Result = IREmit->_UMulSubL(C0, C1, C2).Node; break;
        case OP_MULH: Result = IREmit->_MulH(E.Size, C0, C1).Node; break;
        case OP_UMULH: Result = IREmit->_UMulH(E.Size, C0, C1).Node; break;
        case OP_NEG: Result = IREmit->_Neg(GPR32Size, C0, CondClass::AL).Node; break;
        case OP_NOT: Result = IREmit->_Not(GPR32Size, C0).Node; break;
        case OP_FORMCONTEXTADDRESS: Result = IREmit->_FormContextAddress(E.Size, C0, X87Stride).Node; break;
        case OP_BFE: Result = IREmit->_Bfe(GPR32Size, E.Aux0, E.Aux1, C0).Node; break;
        case OP_SBFE: Result = IREmit->_Sbfe(GPR32Size, E.Aux0, E.Aux1, C0).Node; break;
        case OP_BFI: Result = IREmit->_Bfi(E.Size, E.Aux0, E.Aux1, C0, C1).Node; break;
        case OP_BFXIL: Result = IREmit->_Bfxil(E.Size, E.Aux0, E.Aux1, C0, C1).Node; break;
        case OP_EXTR: Result = IREmit->_Extr(E.Size, C0, C1, E.Aux0).Node; break;
        case OP_POPCOUNT: Result = IREmit->_Popcount(E.Size, C0).Node; break;
        case OP_FINDTRAILINGZEROES: Result = IREmit->_FindTrailingZeroes(E.Size, C0).Node; break;
        case OP_COUNTLEADINGZEROES: Result = IREmit->_CountLeadingZeroes(E.Size, C0).Node; break;
        case OP_REV: Result = IREmit->_Rev(E.Size, C0).Node; break;
        case OP_RBIT: Result = IREmit->_Rbit(E.Size, C0).Node; break;
        case OP_ADDSHIFT: Result = IREmit->_AddShift(GPR32Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_SUBSHIFT: Result = IREmit->_SubShift(GPR32Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_ANDSHIFT: Result = IREmit->_AndShift(GPR32Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_XORSHIFT: Result = IREmit->_XorShift(GPR32Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_XORNSHIFT: Result = IREmit->_XornShift(GPR32Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_ORLSHL: Result = IREmit->_Orlshl(GPR32Size, C0, C1, E.Aux0).Node; break;
        case OP_ORLSHR: Result = IREmit->_Orlshr(GPR32Size, C0, C1, E.Aux0).Node; break;
        case OP_ORNROR: Result = IREmit->_Ornror(GPR32Size, C0, C1, E.Aux0).Node; break;
        case OP_ABS: Result = IREmit->_Abs(E.Size, C0).Node; break;
        case OP_SMIN: Result = IREmit->_SMin(E.Size, C0, C1).Node; break;
        case OP_SMAX: Result = IREmit->_SMax(E.Size, C0, C1).Node; break;
        case OP_UMIN: Result = IREmit->_UMin(E.Size, C0, C1).Node; break;
        case OP_UMAX: Result = IREmit->_UMax(E.Size, C0, C1).Node; break;
        case OP_VDUPFROMGPR: Result = IREmit->_VDupFromGPR(E.Size, E.ElementSize, C0).Node; break;
        case OP_VCASTFROMGPR: Result = IREmit->_VCastFromGPR(E.Size, E.ElementSize, C0).Node; break;
        case OP_VLOADTWOGPRS: Result = IREmit->_VLoadTwoGPRs(C0, C1).Node; break;
        case OP_VINSGPR: Result = IREmit->_VInsGPR(E.Size, E.ElementSize, E.Aux0, C0, C1).Node; break;
        case OP_VEXTRACTTOGPR: Result = IREmit->_VExtractToGPR(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VDUPELEMENT: Result = IREmit->_VDupElement(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VMOV: Result = IREmit->_VMov(E.Size, C0).Node; break;
        case OP_VNEG: Result = IREmit->_VNeg(E.Size, E.ElementSize, C0).Node; break;
        case OP_VABS: Result = IREmit->_VAbs(E.Size, E.ElementSize, C0).Node; break;
        case OP_VADD: Result = IREmit->_VAdd(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSUB: Result = IREmit->_VSub(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VMUL: Result = IREmit->_VMul(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VADDP: Result = IREmit->_VAddP(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUMIN: Result = IREmit->_VUMin(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUMAX: Result = IREmit->_VUMax(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSMIN: Result = IREmit->_VSMin(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSMAX: Result = IREmit->_VSMax(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VAND: Result = IREmit->_VAnd(E.Size, C0, C1).Node; break;
        case OP_VOR: Result = IREmit->_VOr(E.Size, C0, C1).Node; break;
        case OP_VXOR: Result = IREmit->_VXor(E.Size, C0, C1).Node; break;
        case OP_VANDN: Result = IREmit->_VAndn(E.Size, C0, C1).Node; break;
        case OP_VORN: Result = IREmit->_VOrn(E.Size, C0, C1).Node; break;
        case OP_VNOT: Result = IREmit->_VNot(E.Size, C0).Node; break;
        case OP_VANDIMM: Result = IREmit->_VAndImm(E.Size, E.ElementSize, C0, E.Imm0).Node; break;
        case OP_VEOR3: Result = IREmit->_VEor3(E.Size, C0, C1, C2).Node; break;
        case OP_VBCAX: Result = IREmit->_VBcax(E.Size, C0, C1, C2).Node; break;
        case OP_VBSL: Result = IREmit->_VBSL(E.Size, C0, C1, C2).Node; break;
        case OP_VBLENDMASK: Result = IREmit->_VBlendMask(E.Size, C0, C1, C2).Node; break;
        case OP_VFCOPYSIGN: Result = IREmit->_VFCopySign(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VMLA: Result = IREmit->_VMLA(E.ElementSize, C0, C1, C2).Node; break;
        case OP_VMLS: Result = IREmit->_VMLS(E.ElementSize, C0, C1, C2).Node; break;
        case OP_VCMPEQZ: Result = IREmit->_VCMPEQZ(E.Size, E.ElementSize, C0).Node; break;
        case OP_VCMPEQ: Result = IREmit->_VCMPEQ(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VCMPGT: Result = IREmit->_VCMPGT(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VCMPGTZ: Result = IREmit->_VCMPGTZ(E.Size, E.ElementSize, C0).Node; break;
        case OP_VCMPLTZ: Result = IREmit->_VCMPLTZ(E.Size, E.ElementSize, C0).Node; break;
        case OP_VUCMPGT: Result = IREmit->_VUCMPGT(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VCMPTST: Result = IREmit->_VCMPTST(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSHLI: Result = IREmit->_VShlI(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VUSHRI: Result = IREmit->_VUShrI(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VSSHRI: Result = IREmit->_VSShrI(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VUSHRNI: Result = IREmit->_VUShrNI(E.Size, E.ElementSize << 1, C0, E.Aux0).Node; break;
        case OP_VSXTL: Result = IREmit->_VSXTL(E.Size, E.ElementSize >> 1, C0).Node; break;
        case OP_VSXTL2: Result = IREmit->_VSXTL2(E.Size, E.ElementSize >> 1, C0).Node; break;
        case OP_VUXTL: Result = IREmit->_VUXTL(E.Size, E.ElementSize >> 1, C0).Node; break;
        case OP_VUXTL2: Result = IREmit->_VUXTL2(E.Size, E.ElementSize >> 1, C0).Node; break;
        case OP_VSSHLL: Result = IREmit->_VSSHLL(E.Size, E.ElementSize >> 1, C0, E.Aux0).Node; break;
        case OP_VSSHLL2: Result = IREmit->_VSSHLL2(E.Size, E.ElementSize >> 1, C0, E.Aux0).Node; break;
        case OP_VZIP: Result = IREmit->_VZip(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VZIP2: Result = IREmit->_VZip2(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUNZIP: Result = IREmit->_VUnZip(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUNZIP2: Result = IREmit->_VUnZip2(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VTRN: Result = IREmit->_VTrn(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VTRN2: Result = IREmit->_VTrn2(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VREV32: Result = IREmit->_VRev32(E.Size, E.ElementSize, C0).Node; break;
        case OP_VREV64: Result = IREmit->_VRev64(E.Size, E.ElementSize, C0).Node; break;
        case OP_VINSELEMENT: Result = IREmit->_VInsElement(E.Size, E.ElementSize, E.Aux0, E.Aux1, C0, C1).Node; break;
        case OP_VEXTR: Result = IREmit->_VExtr(E.Size, E.ElementSize, C0, C1, E.Aux0).Node; break;
        case OP_VTBL1: Result = IREmit->_VTBL1(E.Size, C0, C1).Node; break;
        case OP_VTBL2: Result = IREmit->_VTBL2(E.Size, C0, C1, C2).Node; break;
        case OP_VTBX1: Result = IREmit->_VTBX1(E.Size, C0, C1, C2).Node; break;
        case OP_VFABS: Result = IREmit->_VFAbs(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFNEG: Result = IREmit->_VFNeg(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFADD: Result = IREmit->_VFAdd(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFADDP: Result = IREmit->_VFAddP(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFADDV: Result = IREmit->_VFAddV(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFSUB: Result = IREmit->_VFSub(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFMUL: Result = IREmit->_VFMul(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFMULELEMENT: Result = IREmit->_VFMulElement(E.ElementSize, C0, C1, E.Aux0).Node; break;
        case OP_VFDIV: Result = IREmit->_VFDiv(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFSQRT: Result = IREmit->_VFSqrt(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFRSQRT: Result = IREmit->_VFRSqrt(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFRECP: Result = IREmit->_VFRecp(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFMAX: Result = IREmit->_VFMax(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFMIN: Result = IREmit->_VFMin(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFMLA: Result = IREmit->_VFMLA(E.Size, E.ElementSize, C0, C1, C2).Node; break;
        case OP_VFMLS: Result = IREmit->_VFMLS(E.Size, E.ElementSize, C0, C1, C2).Node; break;
        case OP_VFNMLA: Result = IREmit->_VFNMLA(E.Size, E.ElementSize, C0, C1, C2).Node; break;
        case OP_VFNMLS: Result = IREmit->_VFNMLS(E.Size, E.ElementSize, C0, C1, C2).Node; break;
        case OP_VFMLAELEMENT: Result = IREmit->_VFMLAElement(E.ElementSize, C0, C1, C2, E.Aux0).Node; break;
        case OP_VFMLSELEMENT: Result = IREmit->_VFMLSElement(E.ElementSize, C0, C1, C2, E.Aux0).Node; break;
        case OP_VFNMLAELEMENT: Result = IREmit->_VFNMLAElement(E.ElementSize, C0, C1, C2, E.Aux0).Node; break;
        case OP_VFNMLSELEMENT: Result = IREmit->_VFNMLSElement(E.ElementSize, C0, C1, C2, E.Aux0).Node; break;
        case OP_VFADDSCALARINSERT: Result = IREmit->_VFAddScalarInsert(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VFSUBSCALARINSERT: Result = IREmit->_VFSubScalarInsert(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VFMULSCALARINSERT: Result = IREmit->_VFMulScalarInsert(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VFDIVSCALARINSERT: Result = IREmit->_VFDivScalarInsert(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VFSQRTSCALARINSERT: Result = IREmit->_VFSqrtScalarInsert(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VFRSQRTSCALARINSERT: Result = IREmit->_VFRSqrtScalarInsert(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VFRECPSCALARINSERT: Result = IREmit->_VFRecpScalarInsert(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VFMLASCALARINSERT: Result = IREmit->_VFMLAScalarInsert(E.Size, E.ElementSize, C0, C1, C2, C3).Node; break;
        case OP_VFMLSSCALARINSERT: Result = IREmit->_VFMLSScalarInsert(E.Size, E.ElementSize, C0, C1, C2, C3).Node; break;
        case OP_VFNMLASCALARINSERT: Result = IREmit->_VFNMLAScalarInsert(E.Size, E.ElementSize, C0, C1, C2, C3).Node; break;
        case OP_VFNMLSSCALARINSERT: Result = IREmit->_VFNMLSScalarInsert(E.Size, E.ElementSize, C0, C1, C2, C3).Node; break;
        case OP_VFCMPEQ: Result = IREmit->_VFCMPEQ(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFCMPNEQ: Result = IREmit->_VFCMPNEQ(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFCMPLT: Result = IREmit->_VFCMPLT(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFCMPGT: Result = IREmit->_VFCMPGT(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFCMPLE: Result = IREmit->_VFCMPLE(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFCMPORD: Result = IREmit->_VFCMPORD(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFCMPUNO: Result = IREmit->_VFCMPUNO(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VFCMPSCALARINSERT:
          Result = IREmit->_VFCMPScalarInsert(E.Size, E.ElementSize, C0, C1, static_cast<FloatCompareOp>(E.Aux0), E.Aux1 != 0).Node;
          break;
        case OP_FLOAT_FROMGPR_S: Result = IREmit->_Float_FromGPR_S(E.Size, static_cast<OpSize>(E.Aux0), C0).Node; break;
        case OP_FLOAT_FTOF: Result = IREmit->_Float_FToF(E.Size, static_cast<OpSize>(E.Aux0), C0).Node; break;
        case OP_FLOAT_TOGPR_ZS: Result = IREmit->_Float_ToGPR_ZS(E.Size, static_cast<OpSize>(E.Aux0), C0).Node; break;
        case OP_VECTOR_STOF: Result = IREmit->_Vector_SToF(E.Size, E.ElementSize, C0).Node; break;
        case OP_VECTOR_FTOZS: Result = IREmit->_Vector_FToZS(E.Size, E.ElementSize, C0).Node; break;
        case OP_VECTOR_FTOF: Result = IREmit->_Vector_FToF(E.Size, E.ElementSize, C0, static_cast<OpSize>(E.Aux0)).Node; break;
        case OP_VECTOR_FTOI: Result = IREmit->_Vector_FToI(E.Size, E.ElementSize, C0, static_cast<RoundMode>(E.Aux0)).Node; break;
        case OP_VECTOR_F64TOI32: Result = IREmit->_Vector_F64ToI32(E.Size, C0, static_cast<RoundMode>(E.Aux0), E.Aux1 != 0).Node; break;
        case OP_VFTOFSCALARINSERT:
          Result = IREmit->_VFToFScalarInsert(E.Size, E.ElementSize, static_cast<OpSize>(E.Aux0), C0, C1, E.Aux1 != 0).Node;
          break;
        case OP_VSTOFGPRINSERT:
          Result = IREmit->_VSToFGPRInsert(E.Size, E.ElementSize, static_cast<OpSize>(E.Aux0), C0, C1, E.Aux1 != 0).Node;
          break;
        case OP_VSTOFVECTORINSERT:
          Result =
            IREmit->_VSToFVectorInsert(E.Size, E.ElementSize, static_cast<OpSize>(E.Aux0), C0, C1, static_cast<int8_t>(E.Aux1), E.Imm0 != 0).Node;
          break;
        case OP_VFTOISCALARINSERT:
          Result = IREmit->_VFToIScalarInsert(E.Size, E.ElementSize, C0, C1, static_cast<RoundMode>(E.Aux0), E.Aux1 != 0).Node;
          break;
        case OP_VFCVTL2: Result = IREmit->_VFCVTL2(E.Size, E.ElementSize >> 1, C0).Node; break;
        case OP_VFCVTN2: Result = IREmit->_VFCVTN2(E.Size, E.ElementSize << 1, C0, C1).Node; break;
        case OP_PARITY: Result = IREmit->_Parity(C0, E.Aux0 != 0, E.Aux1 != 0).Node; break;
        case OP_MASKGENERATEFROMBITWIDTH: Result = IREmit->_MaskGenerateFromBitWidth(C0).Node; break;
        case OP_CRC32: Result = IREmit->_CRC32(C0, C1, static_cast<OpSize>(E.Aux0)).Node; break;
        case OP_PDEP: Result = IREmit->_PDep(E.Size, C0, C1).Node; break;
        case OP_PEXT: Result = IREmit->_PExt(E.Size, C0, C1).Node; break;
        case OP_PCLMUL: Result = IREmit->_PCLMUL(E.Size, C0, C1, E.Aux0).Node; break;
        case OP_VAESIMC: Result = IREmit->_VAESImc(C0).Node; break;
        case OP_VAESENC: Result = IREmit->_VAESEnc(E.Size, C0, C1 ? C1 : IREmit->Invalid(), C2).Node; break;
        case OP_VAESENCLAST: Result = IREmit->_VAESEncLast(E.Size, C0, C1 ? C1 : IREmit->Invalid(), C2).Node; break;
        case OP_VAESDEC: Result = IREmit->_VAESDec(E.Size, C0, C1 ? C1 : IREmit->Invalid(), C2).Node; break;
        case OP_VAESDECLAST: Result = IREmit->_VAESDecLast(E.Size, C0, C1 ? C1 : IREmit->Invalid(), C2).Node; break;
        case OP_VAESKEYGENASSIST: Result = IREmit->_VAESKeyGenAssist(C0, C1, C2, E.Aux0).Node; break;
        case OP_VSHA1H: Result = IREmit->_VSha1H(C0).Node; break;
        case OP_VSHA1C: Result = IREmit->_VSha1C(C0, C1, C2).Node; break;
        case OP_VSHA1M: Result = IREmit->_VSha1M(C0, C1, C2).Node; break;
        case OP_VSHA1P: Result = IREmit->_VSha1P(C0, C1, C2).Node; break;
        case OP_VSHA1SU0: Result = IREmit->_VSha1SU0(C0, C1, C2).Node; break;
        case OP_VSHA1SU1: Result = IREmit->_VSha1SU1(C0, C1).Node; break;
        case OP_VSHA256H: Result = IREmit->_VSha256H(C0, C1, C2).Node; break;
        case OP_VSHA256H2: Result = IREmit->_VSha256H2(C0, C1, C2).Node; break;
        case OP_VSHA256U0: Result = IREmit->_VSha256U0(C0, C1).Node; break;
        case OP_VSHA256U1: Result = IREmit->_VSha256U1(C0, C1, C2 ? C2 : IREmit->Invalid()).Node; break;
        case OP_VUABD: Result = IREmit->_VUABD(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSQDMULH: Result = IREmit->_VSQDMulH(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUQADD: Result = IREmit->_VUQAdd(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUQSUB: Result = IREmit->_VUQSub(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSQADD: Result = IREmit->_VSQAdd(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSQSUB: Result = IREmit->_VSQSub(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSQXTN: Result = IREmit->_VSQXTN(E.Size, E.ElementSize << 1, C0).Node; break;
        case OP_VSQXTN2: Result = IREmit->_VSQXTN2(E.Size, E.ElementSize << 1, C0, C1).Node; break;
        case OP_VSQXTNPAIR: Result = IREmit->_VSQXTNPair(E.Size, E.ElementSize << 1, C0, C1).Node; break;
        case OP_VSQXTUN: Result = IREmit->_VSQXTUN(E.Size, E.ElementSize << 1, C0).Node; break;
        case OP_VSQXTUN2: Result = IREmit->_VSQXTUN2(E.Size, E.ElementSize << 1, C0, C1).Node; break;
        case OP_VSQXTUNPAIR: Result = IREmit->_VSQXTUNPair(E.Size, E.ElementSize << 1, C0, C1).Node; break;
        case OP_VUSHRNI2: Result = IREmit->_VUShrNI2(E.Size, E.ElementSize << 1, C0, C1, E.Aux0).Node; break;
        case OP_VRSHRN: Result = IREmit->_VRSHRN(E.Size, E.ElementSize << 1, C0, E.Aux0).Node; break;
        case OP_VRSHRNPAIR: Result = IREmit->_VRSHRNPair(E.Size, E.ElementSize << 1, C0, C1, E.Aux0).Node; break;
        case OP_VUMULL: Result = IREmit->_VUMull(E.Size, E.ElementSize >> 1, C0, C1).Node; break;
        case OP_VSMULL: Result = IREmit->_VSMull(E.Size, E.ElementSize >> 1, C0, C1).Node; break;
        case OP_VUMULL2: Result = IREmit->_VUMull2(E.Size, E.ElementSize >> 1, C0, C1).Node; break;
        case OP_VSMULL2: Result = IREmit->_VSMull2(E.Size, E.ElementSize >> 1, C0, C1).Node; break;
        case OP_VUMULH: Result = IREmit->_VUMulH(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSMULH: Result = IREmit->_VSMulH(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUADDLP: Result = IREmit->_VUAddLP(E.Size, E.ElementSize >> 1, C0).Node; break;
        case OP_VSADDLP: Result = IREmit->_VSAddLP(E.Size, E.ElementSize >> 1, C0).Node; break;
        case OP_VSADALP: Result = IREmit->_VSAdALP(E.Size, E.ElementSize >> 1, C0, C1).Node; break;
        case OP_VURAVG: Result = IREmit->_VURAvg(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUABDL: Result = IREmit->_VUABDL(E.Size, E.ElementSize >> 1, C0, C1).Node; break;
        case OP_VUABAL: Result = IREmit->_VUABAL(E.Size, E.ElementSize >> 1, C0, C1, C2).Node; break;
        case OP_VUSAD8: Result = IREmit->_VUSAD8(E.Size, C0, C1).Node; break;
        case OP_VADDV: Result = IREmit->_VAddV(E.Size, E.ElementSize, C0).Node; break;
        case OP_VUMINV: Result = IREmit->_VUMinV(E.Size, E.ElementSize, C0).Node; break;
        case OP_VUMAXV: Result = IREmit->_VUMaxV(E.Size, E.ElementSize, C0).Node; break;
        case OP_VUSDOT: Result = IREmit->_VUSDot(E.Size, C0, C1, C2).Node; break;
        case OP_VSDOT: Result = IREmit->_VSDot(E.Size, C0, C1, C2).Node; break;
        case OP_VMLAELEMENT: Result = IREmit->_VMLAElement(C0, C1, C2, E.Aux0).Node; break;
        case OP_VMLSELEMENT: Result = IREmit->_VMLSElement(C0, C1, C2, E.Aux0).Node; break;
        case OP_VMULELEMENT: Result = IREmit->_VMulElement(C0, C1, E.Aux0).Node; break;
        case OP_VSMLAL: Result = IREmit->_VSMLAL(E.ElementSize >> 1, C0, C1, C2).Node; break;
        case OP_VSMLAL2: Result = IREmit->_VSMLAL2(E.ElementSize >> 1, C0, C1, C2).Node; break;
        case OP_VPOPCOUNT: Result = IREmit->_VPopcount(E.Size, E.ElementSize, C0).Node; break;
        case OP_VUMAXP: Result = IREmit->_VUMaxP(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUSHL: Result = IREmit->_VUShl(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VSSHL: Result = IREmit->_VSShl(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUSHR: Result = IREmit->_VUShr(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VSSHR: Result = IREmit->_VSShr(E.Size, E.ElementSize, C0, C1, E.Aux0 != 0).Node; break;
        case OP_VUSHLS: Result = IREmit->_VUShlS(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUSHRS: Result = IREmit->_VUShrS(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSSHRS: Result = IREmit->_VSShrS(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUSHRSWIDE: Result = IREmit->_VUShrSWide(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSSHRSWIDE: Result = IREmit->_VSShrSWide(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VUSHLSWIDE: Result = IREmit->_VUShlSWide(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSRSHR: Result = IREmit->_VSRSHR(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VSQSHL: Result = IREmit->_VSQSHL(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VUQSHL: Result = IREmit->_VUQSHL(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VXAR: Result = IREmit->_VXar(E.Size, E.ElementSize, C0, C1, E.Aux0).Node; break;
        case OP_VBLENDIMM: Result = IREmit->_VBlendImm(E.Size, E.ElementSize, C0, C1, static_cast<uint16_t>(E.Imm0)).Node; break;
        case OP_VECTOR_FTOISIZED:
          Result = IREmit->_Vector_FToISized(E.Size, E.ElementSize, C0, E.Aux0 != 0, static_cast<OpSize>(E.Aux1)).Node;
          break;
        case OP_VECTOR_FTOFINTERLEAVED:
          Result = IREmit->_Vector_FToFInterleaved(E.Size, E.ElementSize, C0, static_cast<OpSize>(E.Aux0), E.Aux1 != 0).Node;
          break;
        case OP_VBFCVTN: Result = IREmit->_VBFCVTN(E.Size, C0).Node; break;
        case OP_VBFCVTN2: Result = IREmit->_VBFCVTN2(E.Size, C0, C1).Node; break;
        case OP_VFRECPPRECISION: Result = IREmit->_VFRecpPrecision(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFRSQRTPRECISION: Result = IREmit->_VFRSqrtPrecision(E.Size, E.ElementSize, C0).Node; break;
        case OP_VFCADD: Result = IREmit->_VFCADD(E.Size, E.ElementSize, C0, C1, static_cast<uint16_t>(E.Imm0)).Node; break;
        default: LOGMAN_MSG_A_FMT("Unhandled pure LICM op {}", IR::GetName(E.Op)); break;
        }
        break;
      }
      }

      return FinalizeEmitted(E, Result);
    };

    for (uint32_t Idx : AdmittedExprs) {
      EmitExpr(EmitExpr, Idx);
    }
    IREmit->SetWriteCursor(SavedCursor);

    // Clean up non-admitted temporary constants only after all admitted expressions have been
    // emitted, so a constant shared by an enclosing or sibling expression cannot be deleted
    // before all of its consumers have attached their arguments.
    for (uint32_t ConstIdx : TempConstExprs) {
      auto& ConstEntry = ExprTable[ConstIdx];
      if (!ConstEntry.Admitted && ConstEntry.EmittedRef != nullptr && ConstEntry.EmittedRef->GetUses() == 0) {
        const uint32_t ConstID = IREmit->ViewIR().GetID(ConstEntry.EmittedRef).Value;
        IREmit->Remove(ConstEntry.EmittedRef);
        ConstEntry.EmittedRef = nullptr;
        if (ConstID < PrePinnedDefs.size()) {
          PrePinnedDefs[ConstID] = 0;
        }
      }
    }
  };

  // Step 9 helper: Two-pass cross-block rewrite and unified dead worklist DCE across Blocks.
  auto RewriteAndDCEBlocks = [&](const fextl::vector<uint32_t>& Blocks, uint32_t OldSSACount) {
    View = IREmit->ViewIR();
    RemovedMark.assign(OldSSACount, 0);
    DeadWorklist.clear();

    // Pass 9a: Rewrite all non-admitted consumer arguments across every block in Blocks first,
    // so cross-block uses of promoted inner preheader defs drop to 0 before Pass 9b deletes them.
    for (uint32_t B : Blocks) {
      BlockOps.clear();
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        BlockOps.push_back(CodeNode);
      }

      for (OrderedNode* CodeNode : BlockOps) {
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        if (NodeID < OldSSACount && NodeToExpr[NodeID] >= 0 && ExprTable[NodeToExpr[NodeID]].Admitted) {
          continue;
        }
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID < OldSSACount && NodeToExpr[ArgID] >= 0 && ExprTable[NodeToExpr[ArgID]].Admitted) {
            IREmit->ReplaceNodeArgument(CodeNode, static_cast<uint8_t>(s), ExprTable[NodeToExpr[ArgID]].EmittedRef);
          }
        }
      }

      for (size_t idx = BlockOps.size(); idx-- > 0;) {
        OrderedNode* CodeNode = BlockOps[idx];
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        if (NodeID < OldSSACount && NodeToExpr[NodeID] >= 0 && ExprTable[NodeToExpr[NodeID]].Admitted) {
          DeadWorklist.push_back(CodeNode);
        }
      }
    }

    // Pass 9b: Drain unified dead worklist (handles intra-block and cross-block promoted chains),
    // then eliminate now-dead overwritten invariant StoreRegister ops in straight-line segments
    // without crossing any potentially-faulting or side-effecting barrier.
    auto DrainDeadWorklist = [&]() {
      while (!DeadWorklist.empty()) {
        OrderedNode* DeadNode = DeadWorklist.back();
        DeadWorklist.pop_back();

        const uint32_t DeadID = View.GetID(DeadNode).Value;
        if (DeadID >= OldSSACount || RemovedMark[DeadID] || DeadNode->GetUses() != 0) {
          continue;
        }

        const auto* DeadOp = View.GetOp<IROp_Header>(DeadNode);
        const int NumArgs = IR::GetRAArgs(DeadOp->Op);
        OrderedNode* SavedArgs[4] {};
        uint8_t HadUses[4] {};
        int SavedCount = 0;
        for (int s = 0; s < NumArgs && s < 4; ++s) {
          const auto Arg = DeadOp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID < OldSSACount && !RemovedMark[ArgID] &&
              (IsPartialGPR(NodeToExpr[ArgID]) || NodeToExpr[ArgID] == PartialGPRLow32 ||
               (NodeToExpr[ArgID] >= 0 && ExprTable[NodeToExpr[ArgID]].ExprKind != ExprEntry::Kind::InlineConst))) {
            OrderedNode* ArgNode = View.GetNode(Arg);
            SavedArgs[SavedCount] = ArgNode;
            HadUses[SavedCount] = ArgNode->GetUses() > 0 ? 1 : 0;
            ++SavedCount;
          }
        }

        RemovedMark[DeadID] = 1;
        if (DeadID < PrePinnedDefs.size()) {
          PrePinnedDefs[DeadID] = 0;
        }
        IREmit->Remove(DeadNode);

        for (int s = 0; s < SavedCount; ++s) {
          if (HadUses[s] && SavedArgs[s]->GetUses() == 0) {
            const uint32_t ArgID = View.GetID(SavedArgs[s]).Value;
            if (!RemovedMark[ArgID]) {
              DeadWorklist.push_back(SavedArgs[s]);
            }
          }
        }
      }
    };

    DrainDeadWorklist();

    for (uint32_t B : Blocks) {
      BlockOps.clear();
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        BlockOps.push_back(CodeNode);
      }

      uint32_t DeadGPRMask = 0U;
      uint32_t DeadFPRMask = 0U;
      std::array<OpSize, 32> DeadFPRSize;
      DeadFPRSize.fill(OpSize::iInvalid);

      for (size_t idx = BlockOps.size(); idx-- > 0;) {
        OrderedNode* CodeNode = BlockOps[idx];
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        if (NodeID < OldSSACount && RemovedMark[NodeID]) {
          continue;
        }

        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const IROps Op = IROp->Op;

        if (Op == OP_STOREREGISTER) {
          const PhysicalRegister Reg(CodeNode);
          const auto* StoreOp = IROp->C<IROp_StoreRegister>();
          const bool IsGPR = (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32);
          const bool IsFPR = (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32);
          const uint32_t Bit = (IsGPR || IsFPR) ? (1U << Reg.Reg) : 0U;
          const bool Overwritten = (IsGPR && (DeadGPRMask & Bit) != 0U) ||
                                   (IsFPR && (DeadFPRMask & Bit) != 0U && IROp->Size != OpSize::iInvalid && IROp->Size == DeadFPRSize[Reg.Reg]);

          if (Overwritten && IsValidDynamicArg(View, StoreOp->Value)) {
            const uint32_t ValID = StoreOp->Value.ID().Value;
            const bool CanDropShadowed = ValID >= OldSSACount || NodeToExpr[ValID] >= 0 || IsPartialGPR(NodeToExpr[ValID]);
            if (CanDropShadowed) {
              OrderedNode* ValNode = View.GetNode(StoreOp->Value);
              const bool ValHadUses = ValNode->GetUses() > 0;
              if (NodeID < OldSSACount) {
                RemovedMark[NodeID] = 1;
              }
              IREmit->Remove(CodeNode);
              if (ValHadUses && ValNode->GetUses() == 0 && ValID < OldSSACount && !RemovedMark[ValID]) {
                DeadWorklist.push_back(ValNode);
                DrainDeadWorklist();
              }
              continue;
            }
          }

          if (IsGPR) {
            DeadGPRMask |= Bit;
          } else if (IsFPR) {
            if (IROp->Size != OpSize::iInvalid) {
              DeadFPRMask |= Bit;
              DeadFPRSize[Reg.Reg] = IROp->Size;
            } else {
              DeadFPRMask &= ~Bit;
              DeadFPRSize[Reg.Reg] = OpSize::iInvalid;
            }
          }
        } else if (Op == OP_LOADREGISTER) {
          if (CodeNode->GetUses() == 0) {
            if (NodeID < OldSSACount && NodeToExpr[NodeID] >= 0 && !RemovedMark[NodeID]) {
              RemovedMark[NodeID] = 1;
              IREmit->Remove(CodeNode);
            }
          } else {
            const auto* Load = IROp->C<IROp_LoadRegister>();
            if (Load->Reg < 32) {
              if (Load->Class == RegClass::GPR) {
                DeadGPRMask &= ~(1U << Load->Reg);
              } else if (Load->Class == RegClass::FPR) {
                DeadFPRMask &= ~(1U << Load->Reg);
              }
            }
          }
        } else if (Op == OP_LOADPF || Op == OP_STOREPF) {
          if (Config.FirstFlagReg < 32) {
            DeadGPRMask &= ~(1U << Config.FirstFlagReg);
          }
        } else if (Op == OP_LOADAF || Op == OP_STOREAF) {
          if (Config.FirstFlagReg + 1 < 32) {
            DeadGPRMask &= ~(1U << (Config.FirstFlagReg + 1));
          }
        } else if (!IsNonFaultingSRAPreservingOp(Op)) {
          DeadGPRMask = 0U;
          DeadFPRMask = 0U;
        }
      }
    }
  };

  // Step 9c helper: Hoist loop-invariant StoreRegister(SRA, AdmittedVal) into PreheaderID when
  // every entry header unconditionally writes the exact same admitted value and full-register
  // width to SRA before any read of SRA or potentially-faulting op, no guard/bridge block reads
  // or writes SRA or can fault, and every write to SRA in AllBodyBlocks stores the identical
  // (AdmittedVal, Size). Eliminates repeated per-iteration SRA moves in hot loops and epilogues.
  auto HoistInvariantStoreRegisters = [&](OrderedNode* PreheaderTerminator, const fextl::vector<uint32_t>& EntryHeaders,
                                          const fextl::vector<uint32_t>& AllBodyBlocks, const fextl::vector<uint32_t>* GuardAndBridgeBlocks) {
    if (AdmittedExprs.empty() || EntryHeaders.empty() || PreheaderTerminator == nullptr) {
      return;
    }

    View = IREmit->ViewIR();

    auto IsAdmittedEmitted = [&](OrderedNode* Node) -> bool {
      if (Node == nullptr) {
        return false;
      }
      for (uint32_t Idx : AdmittedExprs) {
        if (ExprTable[Idx].EmittedRef == Node) {
          return true;
        }
      }
      return false;
    };

    struct HoistStoreCand {
      OrderedNode* Val {};
      OpSize Size {OpSize::iInvalid};
      bool Seen {false};
      bool Invalid {false};
    };

    std::array<HoistStoreCand, 32> CandGPR {};
    std::array<HoistStoreCand, 32> CandFPR {};
    if (Config.FirstFlagReg < 32) {
      CandGPR[Config.FirstFlagReg].Invalid = true;
    }
    if (Config.FirstFlagReg + 1 < 32) {
      CandGPR[Config.FirstFlagReg + 1].Invalid = true;
    }
    for (uint32_t r = PinnedFPRBase; r < 32; ++r) {
      CandFPR[r].Invalid = true;
    }

    if (GuardAndBridgeBlocks != nullptr) {
      for (uint32_t B : *GuardAndBridgeBlocks) {
        for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
          const IROps Op = IROp->Op;
          if (Op == OP_LOADREGISTER) {
            const auto* Load = IROp->C<IROp_LoadRegister>();
            if (Load->Reg < 32) {
              if (Load->Class == RegClass::GPR) {
                CandGPR[Load->Reg].Invalid = true;
              } else if (Load->Class == RegClass::FPR) {
                CandFPR[Load->Reg].Invalid = true;
              }
            }
          } else if (Op == OP_STOREREGISTER) {
            const PhysicalRegister Reg(CodeNode);
            if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
              CandGPR[Reg.Reg].Invalid = true;
            } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
              CandFPR[Reg.Reg].Invalid = true;
            }
          } else if (Op != OP_JUMP && Op != OP_CONDJUMP && Op != OP_CONTEXTCLEAR && !IsNonFaultingSRAPreservingOp(Op)) {
            return;
          }
        }
      }
    }

    // Verify each entry header unconditionally performs a leading StoreRegister(SRA, AdmittedVal)
    // before any read of SRA or any potentially-faulting/exiting op, and all entry headers agree.
    for (uint32_t H : EntryHeaders) {
      uint32_t SeenGPR = 0U;
      uint32_t SeenFPR = 0U;
      uint32_t ReadBeforeWriteGPR = 0U;
      uint32_t ReadBeforeWriteFPR = 0U;

      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[H])) {
        const IROps Op = IROp->Op;
        if (Op == OP_STOREREGISTER) {
          const PhysicalRegister Reg(CodeNode);
          const auto* StoreOp = IROp->C<IROp_StoreRegister>();
          OrderedNode* ValNode = IsValidDynamicArg(View, StoreOp->Value) ? View.GetNode(StoreOp->Value) : nullptr;
          if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
            const uint32_t Bit = 1U << Reg.Reg;
            auto& C = CandGPR[Reg.Reg];
            const bool ValidStore = (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) && IsAdmittedEmitted(ValNode);
            if ((SeenGPR & Bit) == 0U) {
              SeenGPR |= Bit;
              if ((ReadBeforeWriteGPR & Bit) != 0U || !ValidStore) {
                C.Invalid = true;
              } else if (!C.Seen) {
                C.Seen = true;
                C.Val = ValNode;
                C.Size = IROp->Size;
              } else if (C.Val != ValNode || C.Size != IROp->Size) {
                C.Invalid = true;
              }
            } else if (C.Val != ValNode || C.Size != IROp->Size) {
              C.Invalid = true;
            }
          } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
            const uint32_t Bit = 1U << Reg.Reg;
            auto& C = CandFPR[Reg.Reg];
            const bool ValidStore = (IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) && IsAdmittedEmitted(ValNode);
            if ((SeenFPR & Bit) == 0U) {
              SeenFPR |= Bit;
              if ((ReadBeforeWriteFPR & Bit) != 0U || !ValidStore) {
                C.Invalid = true;
              } else if (!C.Seen) {
                C.Seen = true;
                C.Val = ValNode;
                C.Size = IROp->Size;
              } else if (C.Val != ValNode || C.Size != IROp->Size) {
                C.Invalid = true;
              }
            } else if (C.Val != ValNode || C.Size != IROp->Size) {
              C.Invalid = true;
            }
          }
        } else if (Op == OP_LOADREGISTER) {
          const auto* Load = IROp->C<IROp_LoadRegister>();
          if (Load->Reg < 32) {
            const uint32_t Bit = 1U << Load->Reg;
            if (Load->Class == RegClass::GPR && (SeenGPR & Bit) == 0U) {
              ReadBeforeWriteGPR |= Bit;
            } else if (Load->Class == RegClass::FPR && (SeenFPR & Bit) == 0U) {
              ReadBeforeWriteFPR |= Bit;
            }
          }
        } else if (Op != OP_CONTEXTCLEAR && !IsNonFaultingSRAPreservingOp(Op)) {
          break;
        }
      }

      for (uint32_t r = 0; r < 32; ++r) {
        if ((SeenGPR & (1U << r)) == 0U) {
          CandGPR[r].Invalid = true;
        }
        if ((SeenFPR & (1U << r)) == 0U) {
          CandFPR[r].Invalid = true;
        }
      }
    }

    auto HasAnySurviving = [&]() -> bool {
      for (uint32_t r = 0; r < 32; ++r) {
        if ((CandGPR[r].Seen && !CandGPR[r].Invalid) || (CandFPR[r].Seen && !CandFPR[r].Invalid)) {
          return true;
        }
      }
      return false;
    };
    if (!HasAnySurviving()) {
      return;
    }

    // Verify no block in AllBodyBlocks clobbers SRA or writes a different (Val, Size) to any candidate.
    for (uint32_t B : AllBodyBlocks) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        const IROps Op = IROp->Op;
        if (Op == OP_STOREREGISTER) {
          const PhysicalRegister Reg(CodeNode);
          const auto* StoreOp = IROp->C<IROp_StoreRegister>();
          OrderedNode* ValNode = IsValidDynamicArg(View, StoreOp->Value) ? View.GetNode(StoreOp->Value) : nullptr;
          if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
            auto& C = CandGPR[Reg.Reg];
            if (C.Seen && !C.Invalid && (C.Val != ValNode || C.Size != IROp->Size)) {
              C.Invalid = true;
            }
          } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
            auto& C = CandFPR[Reg.Reg];
            if (C.Seen && !C.Invalid && (C.Val != ValNode || C.Size != IROp->Size)) {
              C.Invalid = true;
            }
          }
        } else if (!IsSRAPreservingForForwarding(Op) && Op != OP_CONTEXTCLEAR && Op != OP_EXITFUNCTION && Op != OP_SWITCHJUMP) {
          return;
        }
      }
    }

    if (!HasAnySurviving()) {
      return;
    }

    // Remove all loop-body StoreRegisters for surviving invariant candidates.
    for (uint32_t B : AllBodyBlocks) {
      BlockOps.clear();
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        if (IROp->Op == OP_STOREREGISTER) {
          const PhysicalRegister Reg(CodeNode);
          if ((Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32 && CandGPR[Reg.Reg].Seen && !CandGPR[Reg.Reg].Invalid) ||
              (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32 && CandFPR[Reg.Reg].Seen && !CandFPR[Reg.Reg].Invalid)) {
            BlockOps.push_back(CodeNode);
          }
        }
      }
      for (OrderedNode* StNode : BlockOps) {
        IREmit->Remove(StNode);
      }
    }

    // Emit each hoisted StoreRegister once into PreheaderID right before PreheaderTerminator.
    auto SavedCursor = IREmit->GetWriteCursor();
    IREmit->SetWriteCursorBefore(PreheaderTerminator);
    for (uint32_t r = 0; r < 32; ++r) {
      if (CandGPR[r].Seen && !CandGPR[r].Invalid) {
        Ref St = IREmit->_StoreRegister(CandGPR[r].Val, CandGPR[r].Size);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, static_cast<uint8_t>(r)).Raw;
      }
    }
    for (uint32_t r = 0; r < 32; ++r) {
      if (CandFPR[r].Seen && !CandFPR[r].Invalid) {
        Ref St = IREmit->_StoreRegister(CandFPR[r].Val, CandFPR[r].Size);
        St->Reg = PhysicalRegister(RegClass::FPRFixed, static_cast<uint8_t>(r)).Raw;
      }
    }
    IREmit->SetWriteCursor(SavedCursor);
  };

  // Phase 1: Guarded {Guard, L1, L2} Diamond Shared-Preheader Hoisting.
  // When a guard CondJump dominates an unrolled/epilogue loop pair (L1, L2) such that all entries
  // to L1 and L2 pass through Guard (optionally via straight-line non-faulting bridge blocks such
  // as AVXHighPromotion entry/clear/exit blocks), hoist invariants shared by BOTH L1 and L2 once
  // before Guard instead of emitting duplicate preheaders for L1 and L2.
  if (RankedHeaders.size() >= 2) {
    auto IsStraightLineBridgeBlock = [&](uint32_t B, uint32_t& OutTarget) -> bool {
      if (B == 0 || B >= BlockCount || BlockNodes[B] == nullptr || BlockEntryPoint[B] || IsCallReturnBlock[B] || BlockTerminators[B] == nullptr) {
        return false;
      }
      if (BlockReservedRegs[B] != 0ULL || BlockPrePinnedOutMask[B] != 0ULL) {
        return false;
      }
      const auto* TermOp = View.GetOp<IROp_Header>(BlockTerminators[B]);
      if (TermOp->Op != OP_JUMP) {
        return false;
      }
      const auto* JumpOp = TermOp->C<IROp_Jump>();
      if (JumpOp->TargetBlock.IsInvalid()) {
        return false;
      }
      OutTarget = View.GetOp<IROp_CodeBlock>(JumpOp->TargetBlock)->ID;
      if (OutTarget == 0 || OutTarget >= BlockCount || OutTarget == B || BlockNodes[OutTarget] == nullptr) {
        return false;
      }
      if (PredHead[B] == ~0U) {
        return false;
      }
      for (const auto& [Latch, Target] : BackEdges) {
        if (Target == B) {
          return false;
        }
      }
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        const IROps Op = IROp->Op;
        if (IR::CanFault(Op) || IsDisqualifyingClobberOp(Op) || Op == OP_EXITFUNCTION) {
          return false;
        }
      }
      return true;
    };

    auto HasSolePred = [&](uint32_t B, uint32_t ExpectedPred) -> bool {
      bool Seen = false;
      for (uint32_t Edge = PredHead[B]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
        if (PredEdges[Edge].Pred != ExpectedPred) {
          return false;
        }
        Seen = true;
      }
      return Seen;
    };

    const uint32_t InitialBlockCount = BlockCount;
    for (uint32_t G = 1; G < InitialBlockCount; ++G) {
      if (CFGDirty) {
        BuildCFG();
        CFGDirty = false;
        if (BlockReservedRegs.size() < BlockCount) {
          BlockReservedRegs.resize(BlockCount, 0ULL);
          BlockPrePinnedOutMask.resize(BlockCount, 0ULL);
        }
      }

      if (G >= BlockCount || BlockNodes[G] == nullptr || BlockEntryPoint[G] || IsCallReturnBlock[G] || BlockTerminators[G] == nullptr) {
        continue;
      }
      if (BlockReservedRegs[G] != 0ULL || BlockPrePinnedOutMask[G] != 0ULL) {
        continue;
      }

      const auto* TermOp = View.GetOp<IROp_Header>(BlockTerminators[G]);
      if (TermOp->Op != OP_CONDJUMP) {
        continue;
      }
      const auto* CJ = TermOp->C<IROp_CondJump>();
      if (CJ->TrueBlock.IsInvalid() || CJ->FalseBlock.IsInvalid()) {
        continue;
      }
      const uint32_t TrueID = View.GetOp<IROp_CodeBlock>(CJ->TrueBlock)->ID;
      const uint32_t FalseID = View.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID;
      if (TrueID == FalseID || TrueID == G || FalseID == G) {
        continue;
      }

      uint32_t H1 = ~0U;
      uint32_t H2 = ~0U;
      bool FoundDiamond = false;
      DiamondBridgeBlocks.clear();

      // Prefer LoopUnrollPass orientation (False = Unrolled L1, True = Epilogue L2), then reversed.
      const std::array<std::pair<uint32_t, uint32_t>, 2> Orientations = {{{FalseID, TrueID}, {TrueID, FalseID}}};
      for (const auto& [Branch1Target, Branch2Target] : Orientations) {
        DiamondBridge1Chain.clear();
        uint32_t CandH1 = Branch1Target;
        uint32_t ExpectedH1Pred = G;
        bool FoundL1 = false;

        // Branch 1: allow G -> H1 directly, or G -> Bridge1 (up to 2 single-pred straight-line hops) -> H1.
        for (uint32_t Hop = 0; Hop <= 2; ++Hop) {
          if (DiscoverNaturalLoop(CandH1)) {
            if (OutsidePreds.size() == 1 && OutsidePreds[0] == ExpectedH1Pred && InLoopStamp[G] != CurrentLoopStamp) {
              bool BridgeInL1 = false;
              for (uint32_t Br : DiamondBridge1Chain) {
                if (InLoopStamp[Br] == CurrentLoopStamp) {
                  BridgeInL1 = true;
                  break;
                }
              }
              if (!BridgeInL1) {
                FoundL1 = true;
              }
            }
            break;
          }
          if (Hop == 2) {
            break;
          }
          uint32_t NextTarget = ~0U;
          if (CandH1 == G || CandH1 == Branch2Target ||
              std::find(DiamondBridge1Chain.begin(), DiamondBridge1Chain.end(), CandH1) != DiamondBridge1Chain.end() ||
              !HasSolePred(CandH1, ExpectedH1Pred) || !IsStraightLineBridgeBlock(CandH1, NextTarget)) {
            break;
          }
          DiamondBridge1Chain.push_back(CandH1);
          ExpectedH1Pred = CandH1;
          CandH1 = NextTarget;
        }
        if (!FoundL1) {
          continue;
        }
        DiamondL1Blocks = LoopBlocks;

        auto InPrefixOrL1 = [&](uint32_t B) -> bool {
          return B == G || std::find(DiamondBridge1Chain.begin(), DiamondBridge1Chain.end(), B) != DiamondBridge1Chain.end() ||
                 std::find(DiamondL1Blocks.begin(), DiamondL1Blocks.end(), B) != DiamondL1Blocks.end();
        };

        // Branch 2: allow G -> SideBridge? -> L2Join, where L2Join is either H2 directly or Bridge2 -> H2.
        uint32_t SideBridge = ~0U;
        uint32_t GuardToL2Pred = G;
        uint32_t L2Join = Branch2Target;
        if (InPrefixOrL1(L2Join)) {
          continue;
        }

        uint32_t Bridge2 = ~0U;
        uint32_t CandH2 = ~0U;
        bool FoundL2 = false;
        DiamondL2EntryPreds.clear();

        auto TryMatchL2At = [&](uint32_t JoinBlock) -> bool {
          if (InPrefixOrL1(JoinBlock) || JoinBlock == SideBridge) {
            return false;
          }
          if (DiscoverNaturalLoop(JoinBlock)) {
            Bridge2 = ~0U;
            CandH2 = JoinBlock;
            DiamondL2EntryPreds = OutsidePreds;
            return true;
          }
          uint32_t BridgeTarget = ~0U;
          if (!IsStraightLineBridgeBlock(JoinBlock, BridgeTarget) || InPrefixOrL1(BridgeTarget) || BridgeTarget == SideBridge) {
            return false;
          }
          if (!DiscoverNaturalLoop(BridgeTarget)) {
            return false;
          }
          if (OutsidePreds.size() != 1 || OutsidePreds[0] != JoinBlock || InLoopStamp[JoinBlock] == CurrentLoopStamp) {
            return false;
          }
          Bridge2 = JoinBlock;
          CandH2 = BridgeTarget;
          DiamondL2EntryPreds.clear();
          for (uint32_t Edge = PredHead[JoinBlock]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
            const uint32_t P = PredEdges[Edge].Pred;
            if (std::find(DiamondL2EntryPreds.begin(), DiamondL2EntryPreds.end(), P) == DiamondL2EntryPreds.end()) {
              DiamondL2EntryPreds.push_back(P);
            }
          }
          return !DiamondL2EntryPreds.empty();
        };

        if (TryMatchL2At(L2Join)) {
          FoundL2 = true;
        } else if (HasSolePred(Branch2Target, G)) {
          uint32_t NextTarget = ~0U;
          if (IsStraightLineBridgeBlock(Branch2Target, NextTarget)) {
            SideBridge = Branch2Target;
            GuardToL2Pred = SideBridge;
            L2Join = NextTarget;
            FoundL2 = TryMatchL2At(L2Join);
          }
        }
        if (!FoundL2) {
          continue;
        }

        // Verify L2 is disjoint from {G} U DiamondBridge1Chain U L1 U {SideBridge, Bridge2}.
        if (InLoopStamp[G] == CurrentLoopStamp || (SideBridge != ~0U && InLoopStamp[SideBridge] == CurrentLoopStamp) ||
            (Bridge2 != ~0U && InLoopStamp[Bridge2] == CurrentLoopStamp)) {
          continue;
        }
        bool Disjoint = true;
        for (uint32_t Br : DiamondBridge1Chain) {
          if (InLoopStamp[Br] == CurrentLoopStamp) {
            Disjoint = false;
            break;
          }
        }
        for (uint32_t B1 : DiamondL1Blocks) {
          if (InLoopStamp[B1] == CurrentLoopStamp) {
            Disjoint = false;
            break;
          }
        }
        if (!Disjoint) {
          continue;
        }

        DiamondBridgeBlocks = DiamondBridge1Chain;
        if (SideBridge != ~0U) {
          DiamondBridgeBlocks.push_back(SideBridge);
        }
        if (Bridge2 != ~0U) {
          DiamondBridgeBlocks.push_back(Bridge2);
        }

        // Verify every external predecessor of L2Join is GuardToL2Pred, inside L1, or a straight-line
        // exit bridge (e.g. AVXHighPromotion AddLoopExits block) whose predecessors are all inside L1.
        bool HasGPred = false;
        bool ValidH2Preds = true;
        for (uint32_t P : DiamondL2EntryPreds) {
          if (P == GuardToL2Pred) {
            HasGPred = true;
            continue;
          }
          if (std::find(DiamondL1Blocks.begin(), DiamondL1Blocks.end(), P) != DiamondL1Blocks.end()) {
            continue;
          }
          uint32_t ExitTarget = ~0U;
          if (P == G || InLoopStamp[P] == CurrentLoopStamp ||
              std::find(DiamondBridgeBlocks.begin(), DiamondBridgeBlocks.end(), P) != DiamondBridgeBlocks.end() ||
              !IsStraightLineBridgeBlock(P, ExitTarget) || ExitTarget != L2Join) {
            ValidH2Preds = false;
            break;
          }
          bool ExitPredsInL1 = false;
          for (uint32_t Edge = PredHead[P]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
            const uint32_t ExitPred = PredEdges[Edge].Pred;
            if (std::find(DiamondL1Blocks.begin(), DiamondL1Blocks.end(), ExitPred) == DiamondL1Blocks.end()) {
              ExitPredsInL1 = false;
              break;
            }
            ExitPredsInL1 = true;
          }
          if (!ExitPredsInL1) {
            ValidH2Preds = false;
            break;
          }
          DiamondBridgeBlocks.push_back(P);
        }
        if (!HasGPred || !ValidH2Preds) {
          continue;
        }

        DiamondL2Blocks = LoopBlocks;
        H1 = CandH1;
        H2 = CandH2;
        FoundDiamond = true;
        break;
      }

      if (!FoundDiamond) {
        continue;
      }

      // Collect Guard's predecessors and ensure none come from {G} U Bridges U L1 U L2.
      BlockRegionTag.assign(BlockCount, 0);
      BlockRegionTag[G] = 3;
      for (uint32_t Br : DiamondBridgeBlocks) {
        BlockRegionTag[Br] = 3;
      }
      for (uint32_t B : DiamondL1Blocks) {
        BlockRegionTag[B] = 1;
      }
      for (uint32_t B : DiamondL2Blocks) {
        BlockRegionTag[B] = 2;
      }

      GuardOutsidePreds.clear();
      bool GuardHasInternalPred = false;
      for (uint32_t Edge = PredHead[G]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
        const uint32_t Pred = PredEdges[Edge].Pred;
        if (Pred < BlockCount && BlockRegionTag[Pred] != 0) {
          GuardHasInternalPred = true;
          break;
        }
        if (std::find(GuardOutsidePreds.begin(), GuardOutsidePreds.end(), Pred) == GuardOutsidePreds.end()) {
          GuardOutsidePreds.push_back(Pred);
        }
      }
      if (GuardHasInternalPred || GuardOutsidePreds.empty()) {
        continue;
      }

      // Build unified region {G} U Bridges U L1 U L2 (deterministic order).
      LoopBlocks.clear();
      LoopBlocks.push_back(G);
      for (uint32_t Br : DiamondBridgeBlocks) {
        LoopBlocks.push_back(Br);
      }
      for (uint32_t B : DiamondL1Blocks) {
        LoopBlocks.push_back(B);
      }
      for (uint32_t B : DiamondL2Blocks) {
        LoopBlocks.push_back(B);
      }

      // Check AVXHighPromotion pinned FPR layout across the diamond.
      // When loops/bridges pin upper YMM halves while Guard is unpinned (0/0), hoisting before
      // Guard stays sound because EffectiveDynamicFPRs excludes MaxRegionPinnedFPRs,
      // ScanRegionState covers all bridges, and ScoreSharedExpr rejects pinned SRA FPR reads.
      const auto* GBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[G]);
      bool PinnedFPRDiffers = false;
      for (uint32_t B : LoopBlocks) {
        const auto* BlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[B]);
        if (BlockOp->NumPinnedFPRs != GBlockOp->NumPinnedFPRs || BlockOp->PinnedFPRSlots != GBlockOp->PinnedFPRSlots) {
          PinnedFPRDiffers = true;
          break;
        }
      }
      if (PinnedFPRDiffers && (GBlockOp->NumPinnedFPRs != 0 || GBlockOp->PinnedFPRSlots != 0)) {
        continue;
      }

      View = IREmit->ViewIR();
      const uint32_t OldSSACount = static_cast<uint32_t>(View.GetSSACount());

      bool Disqualified = false;
      bool AllContextWritten = false;
      bool FPCRModified = false;
      bool HasPairAllocGPR = false;
      uint64_t AlreadyReservedMask = 0ULL;
      uint32_t MaxRegionPinnedFPRs = 0U;
      ScanRegionState(LoopBlocks, Disqualified, AllContextWritten, FPCRModified, HasPairAllocGPR, AlreadyReservedMask, MaxRegionPinnedFPRs);
      if (Disqualified) {
        continue;
      }

      uint32_t MaxFullPeakGPR = 0U;
      uint32_t MaxFullPeakFPR = 0U;
      ComputePeakPressure(LoopBlocks, OldSSACount, MaxFullPeakGPR, MaxFullPeakFPR);

      const uint32_t EffectiveDynamicFPRs = Config.NumDynamicFPRs > MaxRegionPinnedFPRs ? (Config.NumDynamicFPRs - MaxRegionPinnedFPRs) : 0U;
      const uint32_t UsedGPRMask = static_cast<uint32_t>(AlreadyReservedMask & ((1ULL << Config.NumDynamicGPRs) - 1ULL));
      const uint32_t UsedFPRMask = static_cast<uint32_t>((AlreadyReservedMask >> 32) & ((1ULL << EffectiveDynamicFPRs) - 1ULL));
      const uint32_t UsedGPRCount = static_cast<uint32_t>(std::popcount(UsedGPRMask));
      const uint32_t UsedFPRCount = static_cast<uint32_t>(std::popcount(UsedFPRMask));

      const uint32_t MinFreeGPRs = HasPairAllocGPR ? std::max(2U, Config.NumPairGPRs) : 2U;
      const uint32_t MinFreeFPRs = 2U;
      const uint32_t NeededGPRs = std::max(MaxFullPeakGPR + 1U, MinFreeGPRs) + UsedGPRCount;
      const uint32_t NeededFPRs = std::max(MaxFullPeakFPR + 1U, MinFreeFPRs) + UsedFPRCount;

      uint32_t FreeSlotsGPR = Config.NumDynamicGPRs > NeededGPRs ? std::min(Config.NumDynamicGPRs - NeededGPRs, MaxPinnedGPRsPerLoop) : 0U;
      uint32_t FreeSlotsFPR = EffectiveDynamicFPRs > NeededFPRs ? std::min(EffectiveDynamicFPRs - NeededFPRs, MaxPinnedFPRsPerLoop) : 0U;
      if (FreeSlotsGPR == 0 && FreeSlotsFPR == 0) {
        continue;
      }

      // Value-number invariant expressions across L1 U L2 (excluding Guard and bridge blocks).
      CurrentInheritedPinnedMask = 0ULL;
      CurrentLoopHeaderID = ~0U;
      ExprTable.clear();
      NodeToExpr.assign(OldSSACount, -1);
      ShadowedStoreMark.assign(OldSSACount, 0);

      for (uint32_t B : LoopBlocks) {
        if (BlockRegionTag[B] == 3) {
          continue;
        }
        ScanBlockExpressionsAndShadowedStores(B, OldSSACount, AllContextWritten, FPCRModified);
      }
      if (ExprTable.empty()) {
        continue;
      }

      // Count frontier consumers separately for L1 and L2 (excluding Guard and bridge blocks).
      for (uint32_t B : LoopBlocks) {
        if (BlockRegionTag[B] == 3) {
          continue;
        }
        const bool IsL1 = (BlockRegionTag[B] == 1);
        const bool IsHeader = (B == H1 || B == H2);
        for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
          const uint32_t UserID = View.GetID(CodeNode).Value;
          const int32_t UserExpr = NodeToExpr[UserID];
          const bool UserIsStandalone = (UserExpr >= 0 && ExprTable[UserExpr].StandaloneEligible);
          if (UserIsStandalone) {
            continue;
          }
          const bool IsStoreReg = (IROp->Op == OP_STOREREGISTER);
          if (IsStoreReg && UserID < OldSSACount && ShadowedStoreMark[UserID]) {
            continue;
          }
          const int NumArgs = IR::GetRAArgs(IROp->Op);
          for (int s = 0; s < NumArgs; ++s) {
            const auto Arg = IROp->Args[s];
            if (!IsValidDynamicArg(View, Arg)) {
              continue;
            }
            const uint32_t ArgID = Arg.ID().Value;
            if (ArgID >= OldSSACount) {
              continue;
            }
            const int32_t ArgExpr = NodeToExpr[ArgID];
            if (ArgExpr < 0) {
              continue;
            }
            auto& E = ExprTable[ArgExpr];
            E.HasExternalConsumer = true;
            if (IsL1) {
              ++E.L1Uses;
            } else {
              ++E.L2Uses;
            }
            if (IsHeader) {
              ++E.HeaderUses;
            } else {
              ++E.BodyUses;
            }
            if (IsStoreReg) {
              ++E.StoreRegUses;
            } else {
              ++E.NonStoreRegUses;
            }
          }
        }
      }

      uint32_t AvailGPRMask = static_cast<uint32_t>(((1ULL << Config.NumDynamicGPRs) - 1ULL)) & ~UsedGPRMask;
      uint32_t AvailFPRMask = static_cast<uint32_t>(((1ULL << EffectiveDynamicFPRs) - 1ULL)) & ~UsedFPRMask;
      if (HasPairAllocGPR && Config.NumPairGPRs < 32) {
        AvailGPRMask &= ~((1U << Config.NumPairGPRs) - 1U);
      }

      auto AllocTopReg = [&](RegClass Class) -> PhysicalRegister {
        if (Class == RegClass::GPR) {
          if (FreeSlotsGPR == 0 || AvailGPRMask == 0) {
            return PhysicalRegister::Invalid();
          }
          const uint32_t TopBit = 31U - static_cast<uint32_t>(std::countl_zero(AvailGPRMask));
          AvailGPRMask &= ~(1U << TopBit);
          --FreeSlotsGPR;
          return PhysicalRegister(RegClass::GPR, static_cast<uint8_t>(TopBit));
        }
        if (Class == RegClass::FPR) {
          if (FreeSlotsFPR == 0 || AvailFPRMask == 0) {
            return PhysicalRegister::Invalid();
          }
          const uint32_t TopBit = 31U - static_cast<uint32_t>(std::countl_zero(AvailFPRMask));
          AvailFPRMask &= ~(1U << TopBit);
          --FreeSlotsFPR;
          return PhysicalRegister(RegClass::FPR, static_cast<uint8_t>(TopBit));
        }
        return PhysicalRegister::Invalid();
      };

      auto IsMultiUseFPRImm = [](const ExprEntry& E) -> bool {
        return E.Class == RegClass::FPR && E.Cost == 1U &&
               (E.ExprKind == ExprEntry::Kind::VectorImm || (E.ExprKind == ExprEntry::Kind::NamedVectorConst &&
                                                             static_cast<NamedVectorConstant>(E.Imm0) == NamedVectorConstant::NAMED_VECTOR_ZERO)) &&
               E.DefCount >= 2U && E.NonStoreRegUses >= 2U && E.StoreRegUses == 0U;
      };

      auto IsMultiUseGPRConst = [](const ExprEntry& E) -> bool {
        return E.Class == RegClass::GPR && E.ExprKind == ExprEntry::Kind::Constant && E.Cost == 1U && E.Imm0 != 0ULL && E.DefCount >= 2U &&
               E.NonStoreRegUses >= 2U && E.StoreRegUses == 0U;
      };

      // Only hoist expressions shared by BOTH L1 and L2 before Guard so L1-only setup (e.g.
      // unrolled Limit = Bound - StepN) stays off the short-trip G -> L2 path.
      auto ScoreSharedExpr = [&](uint32_t ExprIdx) -> uint32_t {
        const auto& E = ExprTable[ExprIdx];
        if (E.L1Uses == 0 || E.L2Uses == 0 || (!E.StandaloneEligible && !IsMultiUseFPRImm(E) && !IsMultiUseGPRConst(E)) || !E.HasExternalConsumer) {
          return 0;
        }
        if (PinnedFPRDiffers && ExprUsesPinnedSRAFPR(ExprUsesPinnedSRAFPR, static_cast<int32_t>(ExprIdx))) {
          return 0;
        }
        if (E.Cost < 2 && (E.NonStoreRegUses == 0 || E.StoreRegUses >= E.DefCount)) {
          return 0;
        }
        const uint32_t WeightedUses = E.HeaderUses * 2U + E.BodyUses;
        const uint32_t EffectiveCost = (E.NonStoreRegUses == 0 || E.StoreRegUses >= E.DefCount) ? (E.Cost - 1U) : E.Cost;
        return EffectiveCost * WeightedUses + (E.Depth > 0 ? 1U : 0U);
      };

      AdmittedExprs.clear();

      auto AdmitSharedRound = [&]() {
        CandidateIndices.clear();
        for (uint32_t i = 0; i < ExprTable.size(); ++i) {
          const auto& E = ExprTable[i];
          if (!E.Admitted && ScoreSharedExpr(i) > 0) {
            CandidateIndices.push_back(i);
          }
        }
        if (CandidateIndices.empty()) {
          return;
        }

        std::sort(CandidateIndices.begin(), CandidateIndices.end(), [&](uint32_t A, uint32_t B) {
          const uint32_t SA = ScoreSharedExpr(A);
          const uint32_t SB = ScoreSharedExpr(B);
          if (SA != SB) {
            return SA > SB;
          }
          if (ExprTable[A].Depth != ExprTable[B].Depth) {
            return ExprTable[A].Depth > ExprTable[B].Depth;
          }
          return A < B;
        });

        auto RemainingSlotsForClass = [&](RegClass Class) -> uint32_t {
          if (Class == RegClass::GPR) {
            return std::min(FreeSlotsGPR, static_cast<uint32_t>(std::popcount(AvailGPRMask)));
          }
          if (Class == RegClass::FPR) {
            return std::min(FreeSlotsFPR, static_cast<uint32_t>(std::popcount(AvailFPRMask)));
          }
          return 0U;
        };

        for (size_t Pos = 0; Pos < CandidateIndices.size(); ++Pos) {
          const uint32_t Idx = CandidateIndices[Pos];
          auto& E = ExprTable[Idx];
          if (E.Admitted) {
            continue;
          }
          if (RemainingSlotsForClass(E.Class) == 1U) {
            int32_t BestSharedChild = -1;
            uint32_t BestSharedBenefit = 0;
            auto CheckSharedChild = [&](int32_t ChildIdx) {
              if (ChildIdx < 0) {
                return;
              }
              const auto& C = ExprTable[ChildIdx];
              if (C.Admitted || !C.StandaloneEligible || C.Class != E.Class || C.Cost < 2) {
                return;
              }
              uint32_t SharedParents = 0;
              uint32_t SharedHeaderParents = 0;
              uint32_t SharedBodyParents = 0;
              for (size_t j = Pos; j < CandidateIndices.size(); ++j) {
                const auto& P = ExprTable[CandidateIndices[j]];
                if (P.Admitted || P.Class != E.Class) {
                  continue;
                }
                if (P.Child0 == ChildIdx || P.Child1 == ChildIdx || P.Child2 == ChildIdx || P.Child3 == ChildIdx) {
                  ++SharedParents;
                  if (P.HeaderUses > 0) {
                    ++SharedHeaderParents;
                  }
                  if (P.BodyUses > 0) {
                    ++SharedBodyParents;
                  }
                }
              }
              if (SharedParents < 2U) {
                return;
              }
              const uint32_t CBlocksWeighted = (SharedHeaderParents > 0 ? 2U : 0U) + SharedBodyParents;
              const uint32_t Benefit = C.Cost * CBlocksWeighted;
              if (Benefit > BestSharedBenefit) {
                BestSharedBenefit = Benefit;
                BestSharedChild = ChildIdx;
              }
            };
            for (size_t j = Pos; j < CandidateIndices.size(); ++j) {
              const auto& P = ExprTable[CandidateIndices[j]];
              if (P.Admitted || P.Class != E.Class) {
                continue;
              }
              CheckSharedChild(P.Child0);
              CheckSharedChild(P.Child1);
              CheckSharedChild(P.Child2);
              CheckSharedChild(P.Child3);
            }
            if (BestSharedChild >= 0) {
              const uint32_t EWeightedUses = E.HeaderUses * 2U + E.BodyUses;
              const bool IsROLoad = E.ExprKind == ExprEntry::Kind::ReadOnlyLoadMem || E.ExprKind == ExprEntry::Kind::ReadOnlyLoadMemSigned ||
                                    E.ExprKind == ExprEntry::Kind::ReadOnlyVBroadcastFromMem ||
                                    E.ExprKind == ExprEntry::Kind::ReadOnlyVLoadVectorExtend ||
                                    E.ExprKind == ExprEntry::Kind::ReadOnlyVLoadNonTemporal;
              const uint32_t EOwnInsts =
                IsROLoad ? 1U : (E.Cost > ExprTable[BestSharedChild].Cost ? (E.Cost - ExprTable[BestSharedChild].Cost) : 1U);
              if (BestSharedBenefit >= EOwnInsts * EWeightedUses) {
                auto& C = ExprTable[BestSharedChild];
                const PhysicalRegister Reg = AllocTopReg(C.Class);
                if (!Reg.IsInvalid()) {
                  C.Admitted = true;
                  C.AssignedReg = Reg;
                  AdmittedExprs.push_back(static_cast<uint32_t>(BestSharedChild));
                  continue;
                }
              }
            }
          }
          const PhysicalRegister Reg = AllocTopReg(E.Class);
          if (!Reg.IsInvalid()) {
            E.Admitted = true;
            E.AssignedReg = Reg;
            AdmittedExprs.push_back(Idx);
          }
        }
      };

      AdmitSharedRound();

      bool ExposedChild = false;
      for (size_t i = ExprTable.size(); i-- > 0;) {
        const auto& E = ExprTable[i];
        if (!E.StandaloneEligible || !E.HasExternalConsumer || E.Admitted || E.L1Uses == 0 || E.L2Uses == 0) {
          continue;
        }
        auto ExposeChild = [&](int32_t ChildIdx) {
          if (ChildIdx < 0) {
            return;
          }
          auto& C = ExprTable[ChildIdx];
          if (C.Admitted) {
            return;
          }
          C.HasExternalConsumer = true;
          C.L1Uses += E.L1Uses;
          C.L2Uses += E.L2Uses;
          C.HeaderUses += E.HeaderUses;
          C.BodyUses += E.BodyUses;
          C.NonStoreRegUses += E.HeaderUses + E.BodyUses;
          if (C.StandaloneEligible || IsMultiUseFPRImm(C) || IsMultiUseGPRConst(C)) {
            ExposedChild = true;
          }
        };
        ExposeChild(E.Child0);
        ExposeChild(E.Child1);
        ExposeChild(E.Child2);
        ExposeChild(E.Child3);
      }
      if (ExposedChild) {
        AdmitSharedRound();
      }

      if (AdmittedExprs.empty()) {
        continue;
      }

      uint64_t DiamondPinnedMask = 0ULL;
      for (uint32_t Idx : AdmittedExprs) {
        DiamondPinnedMask |= GetRegBit(ExprTable[Idx].AssignedReg);
      }

      uint32_t PreheaderID = ~0U;
      OrderedNode* PreheaderTerminator = nullptr;
      EmitPreheaderAndRedirect(G, GuardOutsidePreds, DiamondPinnedMask, PreheaderID, PreheaderTerminator);
      EmitAdmittedInPreheader(PreheaderID, PreheaderTerminator);

      // Rewrite and DCE dead ops across L1 U L2 (leaving Guard and bridge blocks untouched).
      DiamondL1Blocks.insert(DiamondL1Blocks.end(), DiamondL2Blocks.begin(), DiamondL2Blocks.end());
      RewriteAndDCEBlocks(DiamondL1Blocks, OldSSACount);

      // Hoist invariant StoreRegister(SRA, AdmittedVal) once before Guard when both L1 and L2
      // headers unconditionally perform the identical leading write and Guard/Bridges are clean.
      {
        fextl::vector<uint32_t> GuardAndBridges;
        GuardAndBridges.reserve(1 + DiamondBridgeBlocks.size());
        GuardAndBridges.push_back(G);
        GuardAndBridges.insert(GuardAndBridges.end(), DiamondBridgeBlocks.begin(), DiamondBridgeBlocks.end());
        fextl::vector<uint32_t> EntryHeaders {H1, H2};
        HoistInvariantStoreRegisters(PreheaderTerminator, EntryHeaders, DiamondL1Blocks, &GuardAndBridges);
      }

      // Reserve and bind pinned regs across the full diamond {G} U Bridges U L1 U L2.
      for (uint32_t B : LoopBlocks) {
        BlockReservedRegs[B] |= DiamondPinnedMask;
        for (uint32_t Idx : AdmittedExprs) {
          RawBlockPins.push_back({B, {ExprTable[Idx].AssignedReg, ExprTable[Idx].EmittedRef}});
        }
      }

      AnyHoisted = true;
    }
  }

  // Phase 2: Per-loop LICM (innermost-first) with nested-loop outer-hoist promotion.
  for (const auto& [InitialSize, HeaderID] : RankedHeaders) {
    if (CFGDirty) {
      BuildCFG();
      CFGDirty = false;
      if (BlockReservedRegs.size() < BlockCount) {
        BlockReservedRegs.resize(BlockCount, 0ULL);
        BlockPrePinnedOutMask.resize(BlockCount, 0ULL);
      }
    }

    if (!DiscoverNaturalLoop(HeaderID)) {
      continue;
    }

    // Deterministic order for loop blocks: Header first, then sorted by BlockOrder.
    std::sort(LoopBlocks.begin(), LoopBlocks.end(), [&](uint32_t A, uint32_t B) {
      if (A == HeaderID || B == HeaderID) {
        return A != B && A == HeaderID;
      }
      return BlockOrder[A] < BlockOrder[B];
    });

    View = IREmit->ViewIR();
    const uint32_t OldSSACount = static_cast<uint32_t>(View.GetSSACount());

    // Step 1: Scan loop blocks for clobbers, SRA/context writes, FPCR mutations, pair allocs, and reserved regs.
    bool Disqualified = false;
    bool AllContextWritten = false;
    bool FPCRModified = false;
    bool HasPairAllocGPR = false;
    uint64_t AlreadyReservedMask = 0ULL;
    uint32_t MaxLoopPinnedFPRs = 0U;
    ScanRegionState(LoopBlocks, Disqualified, AllContextWritten, FPCRModified, HasPairAllocGPR, AlreadyReservedMask, MaxLoopPinnedFPRs);
    if (Disqualified) {
      continue;
    }

    // Step 2: Compute peak dynamic GPR and FPR pressure across every block in the loop.
    uint32_t MaxFullPeakGPR = 0U;
    uint32_t MaxFullPeakFPR = 0U;
    ComputePeakPressure(LoopBlocks, OldSSACount, MaxFullPeakGPR, MaxFullPeakFPR);

    // Dynamic FPRs [NumDynamicFPRs - MaxLoopPinnedFPRs, NumDynamicFPRs) are pinned by AVXHighPromotion.
    const uint32_t EffectiveDynamicFPRs = Config.NumDynamicFPRs > MaxLoopPinnedFPRs ? (Config.NumDynamicFPRs - MaxLoopPinnedFPRs) : 0U;

    const uint32_t UsedGPRMask = static_cast<uint32_t>(AlreadyReservedMask & ((1ULL << Config.NumDynamicGPRs) - 1ULL));
    const uint32_t UsedFPRMask = static_cast<uint32_t>((AlreadyReservedMask >> 32) & ((1ULL << EffectiveDynamicFPRs) - 1ULL));
    const uint32_t UsedGPRCount = static_cast<uint32_t>(std::popcount(UsedGPRMask));
    const uint32_t UsedFPRCount = static_cast<uint32_t>(std::popcount(UsedFPRMask));

    const uint32_t MinFreeGPRs = HasPairAllocGPR ? std::max(2U, Config.NumPairGPRs) : 2U;
    const uint32_t MinFreeFPRs = 2U;
    const uint32_t NeededGPRs = std::max(MaxFullPeakGPR + 1U, MinFreeGPRs) + UsedGPRCount;
    const uint32_t NeededFPRs = std::max(MaxFullPeakFPR + 1U, MinFreeFPRs) + UsedFPRCount;

    uint32_t FreeSlotsGPR = Config.NumDynamicGPRs > NeededGPRs ? std::min(Config.NumDynamicGPRs - NeededGPRs, MaxPinnedGPRsPerLoop) : 0U;
    uint32_t FreeSlotsFPR = EffectiveDynamicFPRs > NeededFPRs ? std::min(EffectiveDynamicFPRs - NeededFPRs, MaxPinnedFPRsPerLoop) : 0U;
    const bool CanPromoteGPR = (UsedGPRCount > 0U && NeededGPRs <= Config.NumDynamicGPRs);
    const bool CanPromoteFPR = (UsedFPRCount > 0U && NeededFPRs <= EffectiveDynamicFPRs);

    if (FreeSlotsGPR == 0 && FreeSlotsFPR == 0 && !CanPromoteGPR && !CanPromoteFPR) {
      continue;
    }

    // Step 3: Value-number loop-invariant expressions across all blocks in the loop.
    // Any outer/diamond pre-pinned def live across HeaderID and every OutsidePred is an
    // invariant leaf available inside this loop's preheader via InheritedMask propagation.
    CurrentLoopHeaderID = HeaderID;
    CurrentInheritedPinnedMask = BlockReservedRegs[HeaderID];
    for (uint32_t PredID : OutsidePreds) {
      const uint64_t PredLive = (PredID < BlockReservedRegs.size()) ? (BlockReservedRegs[PredID] | BlockPrePinnedOutMask[PredID]) : 0ULL;
      CurrentInheritedPinnedMask &= PredLive;
    }

    ExprTable.clear();
    NodeToExpr.assign(OldSSACount, -1);
    ShadowedStoreMark.assign(OldSSACount, 0);

    // Track SRA registers written in any non-header loop block so single-entry Header-to-Body
    // invariant SRA defs (written only in HeaderID, never in any body block) can be forwarded
    // across blocks inside this loop.
    uint32_t NonHeaderWritesGPR = 0U;
    uint32_t NonHeaderWritesFPR = 0U;
    if (LoopBlocks.size() > 1U) {
      for (size_t bi = 1; bi < LoopBlocks.size(); ++bi) {
        const uint32_t B = LoopBlocks[bi];
        for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
          const IROps Op = IROp->Op;
          if (Op == OP_STOREREGISTER) {
            const PhysicalRegister Reg(CodeNode);
            if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
              NonHeaderWritesGPR |= (1U << Reg.Reg);
            } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
              NonHeaderWritesFPR |= (1U << Reg.Reg);
            }
          } else if (Op == OP_STOREPF) {
            if (Config.FirstFlagReg < 32) {
              NonHeaderWritesGPR |= (1U << Config.FirstFlagReg);
            }
          } else if (Op == OP_STOREAF) {
            if (Config.FirstFlagReg + 1 < 32) {
              NonHeaderWritesGPR |= (1U << (Config.FirstFlagReg + 1));
            }
          } else if (!IsSRAPreservingForForwarding(Op)) {
            NonHeaderWritesGPR = ~0U;
            NonHeaderWritesFPR = ~0U;
          }
        }
      }
    }

    std::array<int32_t, 32> HeaderExitGPRVal;
    std::array<int32_t, 32> HeaderExitFPRVal;
    std::array<OpSize, 32> HeaderExitFPRSize;
    HeaderExitGPRVal.fill(-1);
    HeaderExitFPRVal.fill(-1);
    HeaderExitFPRSize.fill(OpSize::iInvalid);

    ScanBlockExpressionsAndShadowedStores(LoopBlocks[0], OldSSACount, AllContextWritten, FPCRModified, nullptr, nullptr, nullptr,
                                          &HeaderExitGPRVal, &HeaderExitFPRVal, &HeaderExitFPRSize);

    if (LoopBlocks.size() > 1U) {
      std::array<int32_t, 32> BodySeedGPRVal;
      std::array<int32_t, 32> BodySeedFPRVal;
      std::array<OpSize, 32> BodySeedFPRSize;
      BodySeedGPRVal.fill(-1);
      BodySeedFPRVal.fill(-1);
      BodySeedFPRSize.fill(OpSize::iInvalid);

      bool AnySeededGPR = false;
      bool AnySeededFPR = false;
      for (uint32_t r = 0; r < 32; ++r) {
        if (HeaderExitGPRVal[r] >= 0 && (NonHeaderWritesGPR & (1U << r)) == 0U) {
          BodySeedGPRVal[r] = HeaderExitGPRVal[r];
          AnySeededGPR = true;
        }
        if (HeaderExitFPRVal[r] >= 0 && (NonHeaderWritesFPR & (1U << r)) == 0U) {
          BodySeedFPRVal[r] = HeaderExitFPRVal[r];
          BodySeedFPRSize[r] = HeaderExitFPRSize[r];
          AnySeededFPR = true;
        }
      }

      const auto* HeaderBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[HeaderID]);
      for (size_t bi = 1; bi < LoopBlocks.size(); ++bi) {
        const uint32_t B = LoopBlocks[bi];
        const auto* BBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[B]);
        const bool PinnedFPRDiffers =
          (BBlockOp->NumPinnedFPRs != HeaderBlockOp->NumPinnedFPRs || BBlockOp->PinnedFPRSlots != HeaderBlockOp->PinnedFPRSlots);

        const std::array<int32_t, 32>* UseGPRSeed = AnySeededGPR ? &BodySeedGPRVal : nullptr;
        const std::array<int32_t, 32>* UseFPRSeed = nullptr;
        const std::array<OpSize, 32>* UseFPRSizeSeed = nullptr;
        std::array<int32_t, 32> FilteredFPRVal;
        std::array<OpSize, 32> FilteredFPRSize;

        if (AnySeededFPR) {
          if (!PinnedFPRDiffers) {
            UseFPRSeed = &BodySeedFPRVal;
            UseFPRSizeSeed = &BodySeedFPRSize;
          } else {
            FilteredFPRVal.fill(-1);
            FilteredFPRSize.fill(OpSize::iInvalid);
            bool AnySafeFPR = false;
            for (uint32_t r = 0; r < std::min<uint32_t>(PinnedFPRBase, 32U); ++r) {
              if (BodySeedFPRVal[r] >= 0 && !ExprUsesPinnedSRAFPR(ExprUsesPinnedSRAFPR, BodySeedFPRVal[r])) {
                FilteredFPRVal[r] = BodySeedFPRVal[r];
                FilteredFPRSize[r] = BodySeedFPRSize[r];
                AnySafeFPR = true;
              }
            }
            if (AnySafeFPR) {
              UseFPRSeed = &FilteredFPRVal;
              UseFPRSizeSeed = &FilteredFPRSize;
            }
          }
        }

        ScanBlockExpressionsAndShadowedStores(B, OldSSACount, AllContextWritten, FPCRModified, UseGPRSeed, UseFPRSeed, UseFPRSizeSeed);
      }
    }

    // Step 3.5: Nested-loop outer-hoist promotion.
    // Promote outer-invariant pre-pinned definitions from inner preheaders inside LoopBlocks
    // up into this outer loop's preheader while keeping their exact assigned register (zero
    // extra register pressure and automatic deduplication against outer-loop invariants).
    AdmittedExprs.clear();
    PromotedExprs.clear();

    if (CanPromoteGPR || CanPromoteFPR) {
      const auto* OuterHeaderOp = View.GetOp<IROp_CodeBlock>(BlockNodes[HeaderID]);
      for (uint32_t P : LoopBlocks) {
        if (BlockPrePinnedOutMask[P] == 0ULL) {
          continue;
        }
        const auto* PBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[P]);
        const bool PinnedFPRDiffers =
          (PBlockOp->NumPinnedFPRs != OuterHeaderOp->NumPinnedFPRs || PBlockOp->PinnedFPRSlots != OuterHeaderOp->PinnedFPRSlots);

        for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[P])) {
          const uint32_t NodeID = View.GetID(CodeNode).Value;
          if (!IsPrePinnedDef(NodeID)) {
            continue;
          }
          const PhysicalRegister Reg(CodeNode);
          const RegClass Class = Reg.AsRegClass();
          const uint64_t Bit = GetRegBit(Reg);
          if (Bit == 0ULL || (BlockPrePinnedOutMask[P] & Bit) == 0ULL || (BlockReservedRegs[P] & Bit) != 0ULL) {
            continue;
          }

          if (Class == RegClass::GPR) {
            if (!CanPromoteGPR || Reg.Reg >= Config.NumDynamicGPRs || (HasPairAllocGPR && Reg.Reg < Config.NumPairGPRs)) {
              continue;
            }
          } else if (Class == RegClass::FPR) {
            if (!CanPromoteFPR || Reg.Reg >= EffectiveDynamicFPRs) {
              continue;
            }
          } else {
            continue;
          }

          // Require Reg to have no conflicting PrePinnedOut def in any other block of this outer loop.
          bool RegConflict = false;
          for (uint32_t B : LoopBlocks) {
            if (B != P && (BlockPrePinnedOutMask[B] & Bit) != 0ULL) {
              RegConflict = true;
              break;
            }
          }
          if (RegConflict) {
            continue;
          }

          // Verify every block using CodeNode is inside this outer loop, and no pin in this loop
          // maps Reg to a different node.
          bool ValidPins = true;
          for (const auto& Pin : RawBlockPins) {
            const bool PinInOuter = (Pin.BlockID < BlockCount && InLoopStamp[Pin.BlockID] == CurrentLoopStamp);
            if (Pin.Entry.Node == CodeNode && !PinInOuter) {
              ValidPins = false;
              break;
            }
            if (PinInOuter && Pin.Entry.Reg == Reg && Pin.Entry.Node != CodeNode) {
              ValidPins = false;
              break;
            }
          }
          if (!ValidPins) {
            continue;
          }

          const int32_t ExprIdx =
            TryInternNode(CodeNode, IROp, OldSSACount, AllContextWritten, FPCRModified, /*AllowPrePinned=*/true, nullptr, nullptr, nullptr);
          if (ExprIdx < 0) {
            continue;
          }
          auto& E = ExprTable[ExprIdx];
          const bool IsPromotableFPRImm =
            E.Class == RegClass::FPR && E.Cost == 1U &&
            (E.ExprKind == ExprEntry::Kind::VectorImm || (E.ExprKind == ExprEntry::Kind::NamedVectorConst &&
                                                          static_cast<NamedVectorConstant>(E.Imm0) == NamedVectorConstant::NAMED_VECTOR_ZERO));
          const bool IsPromotableGPRConst = E.Class == RegClass::GPR && E.ExprKind == ExprEntry::Kind::Constant && E.Cost == 1U && E.Imm0 != 0ULL;
          if ((!E.StandaloneEligible && !IsPromotableFPRImm && !IsPromotableGPRConst) || E.Class != Class || E.PromotedFromInner || E.Admitted) {
            continue;
          }
          if (PinnedFPRDiffers && ExprUsesPinnedSRAFPR(ExprUsesPinnedSRAFPR, ExprIdx)) {
            continue;
          }

          NodeToExpr[NodeID] = ExprIdx;
          E.Admitted = true;
          E.PromotedFromInner = true;
          E.PromotedSourceBlockID = P;
          E.PromotedSourceNode = CodeNode;
          E.AssignedReg = Reg;
          AdmittedExprs.push_back(static_cast<uint32_t>(ExprIdx));
          PromotedExprs.push_back(static_cast<uint32_t>(ExprIdx));
        }
      }
    }

    if (ExprTable.empty()) {
      continue;
    }

    // Step 5: Compute frontier consumer statistics (non-standalone or non-invariant consumers).
    for (uint32_t B : LoopBlocks) {
      const bool IsHeader = (B == HeaderID);
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        const uint32_t UserID = View.GetID(CodeNode).Value;
        const int32_t UserExpr = NodeToExpr[UserID];
        const bool UserIsStandalone = (UserExpr >= 0 && ExprTable[UserExpr].StandaloneEligible);
        if (UserIsStandalone) {
          continue;
        }
        const bool IsStoreReg = (IROp->Op == OP_STOREREGISTER);
        if (IsStoreReg && UserID < OldSSACount && ShadowedStoreMark[UserID]) {
          continue;
        }
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID >= OldSSACount) {
            continue;
          }
          const int32_t ArgExpr = NodeToExpr[ArgID];
          if (ArgExpr < 0) {
            continue;
          }
          auto& E = ExprTable[ArgExpr];
          E.HasExternalConsumer = true;
          if (IsHeader) {
            ++E.HeaderUses;
          } else {
            ++E.BodyUses;
          }
          if (IsStoreReg) {
            ++E.StoreRegUses;
          } else {
            ++E.NonStoreRegUses;
          }
        }
      }
    }

    // Step 6: Two-round frontier candidate selection & top-down dynamic register assignment.
    uint32_t AvailGPRMask = static_cast<uint32_t>(((1ULL << Config.NumDynamicGPRs) - 1ULL)) & ~UsedGPRMask;
    uint32_t AvailFPRMask = static_cast<uint32_t>(((1ULL << EffectiveDynamicFPRs) - 1ULL)) & ~UsedFPRMask;
    if (HasPairAllocGPR && Config.NumPairGPRs < 32) {
      // Never touch aligned pair registers [0, NumPairGPRs) when the loop has pair allocs.
      AvailGPRMask &= ~((1U << Config.NumPairGPRs) - 1U);
    }

    auto AllocTopReg = [&](RegClass Class) -> PhysicalRegister {
      if (Class == RegClass::GPR) {
        if (FreeSlotsGPR == 0 || AvailGPRMask == 0) {
          return PhysicalRegister::Invalid();
        }
        const uint32_t TopBit = 31U - static_cast<uint32_t>(std::countl_zero(AvailGPRMask));
        AvailGPRMask &= ~(1U << TopBit);
        --FreeSlotsGPR;
        return PhysicalRegister(RegClass::GPR, static_cast<uint8_t>(TopBit));
      }
      if (Class == RegClass::FPR) {
        if (FreeSlotsFPR == 0 || AvailFPRMask == 0) {
          return PhysicalRegister::Invalid();
        }
        const uint32_t TopBit = 31U - static_cast<uint32_t>(std::countl_zero(AvailFPRMask));
        AvailFPRMask &= ~(1U << TopBit);
        --FreeSlotsFPR;
        return PhysicalRegister(RegClass::FPR, static_cast<uint8_t>(TopBit));
      }
      return PhysicalRegister::Invalid();
    };

    auto IsMultiUseFPRImm = [](const ExprEntry& E) -> bool {
      return E.Class == RegClass::FPR && E.Cost == 1U &&
             (E.ExprKind == ExprEntry::Kind::VectorImm || (E.ExprKind == ExprEntry::Kind::NamedVectorConst &&
                                                           static_cast<NamedVectorConstant>(E.Imm0) == NamedVectorConstant::NAMED_VECTOR_ZERO)) &&
             E.DefCount >= 2U && E.NonStoreRegUses >= 2U && E.StoreRegUses == 0U;
    };

    auto IsMultiUseGPRConst = [](const ExprEntry& E) -> bool {
      return E.Class == RegClass::GPR && E.ExprKind == ExprEntry::Kind::Constant && E.Cost == 1U && E.Imm0 != 0ULL && E.DefCount >= 2U &&
             E.NonStoreRegUses >= 2U && E.StoreRegUses == 0U;
    };

    auto ScoreExpr = [&](const ExprEntry& E) -> uint32_t {
      const uint32_t TotalUses = E.HeaderUses + E.BodyUses;
      if (TotalUses == 0 || (!E.StandaloneEligible && !IsMultiUseFPRImm(E) && !IsMultiUseGPRConst(E)) || !E.HasExternalConsumer) {
        return 0;
      }
      if (E.Cost < 2 && (E.NonStoreRegUses == 0 || E.StoreRegUses >= E.DefCount)) {
        // Every loop computation still needs a non-shadowed StoreRegister mov in the loop:
        // only hoist if Cost >= 2 (multi-insn constants, EntrypointOffset, memory/context loads,
        // or multi-op pure chains).
        return 0;
      }
      const uint32_t WeightedUses = E.HeaderUses * 2U + E.BodyUses;
      const uint32_t EffectiveCost = (E.NonStoreRegUses == 0 || E.StoreRegUses >= E.DefCount) ? (E.Cost - 1U) : E.Cost;
      return EffectiveCost * WeightedUses + (E.Depth > 0 ? 1U : 0U);
    };

    auto AdmitFrontierRound = [&]() {
      CandidateIndices.clear();
      for (uint32_t i = 0; i < ExprTable.size(); ++i) {
        const auto& E = ExprTable[i];
        if (!E.Admitted && ScoreExpr(E) > 0) {
          CandidateIndices.push_back(i);
        }
      }
      if (CandidateIndices.empty()) {
        return;
      }

      std::sort(CandidateIndices.begin(), CandidateIndices.end(), [&](uint32_t A, uint32_t B) {
        const uint32_t SA = ScoreExpr(ExprTable[A]);
        const uint32_t SB = ScoreExpr(ExprTable[B]);
        if (SA != SB) {
          return SA > SB;
        }
        if (ExprTable[A].Depth != ExprTable[B].Depth) {
          return ExprTable[A].Depth > ExprTable[B].Depth;
        }
        return A < B;
      });

      auto RemainingSlotsForClass = [&](RegClass Class) -> uint32_t {
        if (Class == RegClass::GPR) {
          return std::min(FreeSlotsGPR, static_cast<uint32_t>(std::popcount(AvailGPRMask)));
        }
        if (Class == RegClass::FPR) {
          return std::min(FreeSlotsFPR, static_cast<uint32_t>(std::popcount(AvailFPRMask)));
        }
        return 0U;
      };

      for (size_t Pos = 0; Pos < CandidateIndices.size(); ++Pos) {
        const uint32_t Idx = CandidateIndices[Pos];
        auto& E = ExprTable[Idx];
        if (E.Admitted) {
          continue;
        }
        if (RemainingSlotsForClass(E.Class) == 1U) {
          int32_t BestSharedChild = -1;
          uint32_t BestSharedBenefit = 0;
          auto CheckSharedChild = [&](int32_t ChildIdx) {
            if (ChildIdx < 0) {
              return;
            }
            const auto& C = ExprTable[ChildIdx];
            if (C.Admitted || !C.StandaloneEligible || C.Class != E.Class || C.Cost < 2) {
              return;
            }
            uint32_t SharedParents = 0;
            uint32_t SharedHeaderParents = 0;
            uint32_t SharedBodyParents = 0;
            for (size_t j = Pos; j < CandidateIndices.size(); ++j) {
              const auto& P = ExprTable[CandidateIndices[j]];
              if (P.Admitted || P.Class != E.Class) {
                continue;
              }
              if (P.Child0 == ChildIdx || P.Child1 == ChildIdx || P.Child2 == ChildIdx || P.Child3 == ChildIdx) {
                ++SharedParents;
                if (P.HeaderUses > 0) {
                  ++SharedHeaderParents;
                }
                if (P.BodyUses > 0) {
                  ++SharedBodyParents;
                }
              }
            }
            if (SharedParents < 2U) {
              return;
            }
            const uint32_t CBlocksWeighted = (SharedHeaderParents > 0 ? 2U : 0U) + SharedBodyParents;
            const uint32_t Benefit = C.Cost * CBlocksWeighted;
            if (Benefit > BestSharedBenefit) {
              BestSharedBenefit = Benefit;
              BestSharedChild = ChildIdx;
            }
          };
          for (size_t j = Pos; j < CandidateIndices.size(); ++j) {
            const auto& P = ExprTable[CandidateIndices[j]];
            if (P.Admitted || P.Class != E.Class) {
              continue;
            }
            CheckSharedChild(P.Child0);
            CheckSharedChild(P.Child1);
            CheckSharedChild(P.Child2);
            CheckSharedChild(P.Child3);
          }
          if (BestSharedChild >= 0) {
            const uint32_t EWeightedUses = E.HeaderUses * 2U + E.BodyUses;
            const bool IsROLoad = E.ExprKind == ExprEntry::Kind::ReadOnlyLoadMem || E.ExprKind == ExprEntry::Kind::ReadOnlyLoadMemSigned ||
                                  E.ExprKind == ExprEntry::Kind::ReadOnlyVBroadcastFromMem ||
                                  E.ExprKind == ExprEntry::Kind::ReadOnlyVLoadVectorExtend ||
                                  E.ExprKind == ExprEntry::Kind::ReadOnlyVLoadNonTemporal;
            const uint32_t EOwnInsts =
              IsROLoad ? 1U : (E.Cost > ExprTable[BestSharedChild].Cost ? (E.Cost - ExprTable[BestSharedChild].Cost) : 1U);
            if (BestSharedBenefit >= EOwnInsts * EWeightedUses) {
              auto& C = ExprTable[BestSharedChild];
              const PhysicalRegister Reg = AllocTopReg(C.Class);
              if (!Reg.IsInvalid()) {
                C.Admitted = true;
                C.AssignedReg = Reg;
                AdmittedExprs.push_back(static_cast<uint32_t>(BestSharedChild));
                continue;
              }
            }
          }
        }
        const PhysicalRegister Reg = AllocTopReg(E.Class);
        if (!Reg.IsInvalid()) {
          E.Admitted = true;
          E.AssignedReg = Reg;
          AdmittedExprs.push_back(Idx);
        }
      }
    };

    AdmitFrontierRound();

    // Fallback round: if a standalone frontier expression was rejected (e.g. class budget full),
    // expose its invariant children (e.g. EntrypointOffset beneath an unadmitted FPR LoadMem).
    bool ExposedChild = false;
    for (size_t i = ExprTable.size(); i-- > 0;) {
      const auto& E = ExprTable[i];
      if (!E.StandaloneEligible || !E.HasExternalConsumer || E.Admitted) {
        continue;
      }
      auto ExposeChild = [&](int32_t ChildIdx) {
        if (ChildIdx < 0) {
          return;
        }
        auto& C = ExprTable[ChildIdx];
        if (C.Admitted) {
          return;
        }
        C.HasExternalConsumer = true;
        C.HeaderUses += E.HeaderUses;
        C.BodyUses += E.BodyUses;
        C.NonStoreRegUses += E.HeaderUses + E.BodyUses;
        if (C.StandaloneEligible || IsMultiUseFPRImm(C) || IsMultiUseGPRConst(C)) {
          ExposedChild = true;
        }
      };
      ExposeChild(E.Child0);
      ExposeChild(E.Child1);
      ExposeChild(E.Child2);
      ExposeChild(E.Child3);
    }
    if (ExposedChild) {
      AdmitFrontierRound();
    }

    if (AdmittedExprs.empty()) {
      continue;
    }

    uint64_t LoopPinnedMask = 0ULL;
    for (uint32_t Idx : AdmittedExprs) {
      LoopPinnedMask |= GetRegBit(ExprTable[Idx].AssignedReg);
    }

    // Step 7 & 8: Select or synthesize preheader and emit admitted expressions.
    uint32_t PreheaderID = ~0U;
    OrderedNode* PreheaderTerminator = nullptr;
    EmitPreheaderAndRedirect(HeaderID, OutsidePreds, LoopPinnedMask, PreheaderID, PreheaderTerminator);
    EmitAdmittedInPreheader(PreheaderID, PreheaderTerminator);

    // Step 9: Rewrite loop uses to canonical pre-pinned defs and worklist-DCE dead ops.
    RewriteAndDCEBlocks(LoopBlocks, OldSSACount);
    {
      fextl::vector<uint32_t> EntryHeaders {HeaderID};
      HoistInvariantStoreRegisters(PreheaderTerminator, EntryHeaders, LoopBlocks, nullptr);
    }

    // Finalize promoted inner defs: clear their old PrePinnedOut bits and erase stale pins
    // before Step 10 records the unified outer-loop pins across all of LoopBlocks.
    if (!PromotedExprs.empty()) {
      for (uint32_t Idx : PromotedExprs) {
        const auto& E = ExprTable[Idx];
        BlockPrePinnedOutMask[E.PromotedSourceBlockID] &= ~GetRegBit(E.AssignedReg);
      }
      RawBlockPins.erase(std::remove_if(RawBlockPins.begin(), RawBlockPins.end(),
                                        [&](const BlockPinEntry& Pin) {
                                          for (uint32_t Idx : PromotedExprs) {
                                            if (Pin.Entry.Node == ExprTable[Idx].PromotedSourceNode) {
                                              return true;
                                            }
                                          }
                                          return false;
                                        }),
                         RawBlockPins.end());
    }

    // Step 10: Record per-block reserved masks and pinned register bindings for every block in this loop.
    for (uint32_t B : LoopBlocks) {
      BlockReservedRegs[B] |= LoopPinnedMask;
      for (uint32_t Idx : AdmittedExprs) {
        RawBlockPins.push_back({B, {ExprTable[Idx].AssignedReg, ExprTable[Idx].EmittedRef}});
      }
    }

    AnyHoisted = true;
  }

  if (!AnyHoisted) {
    return false;
  }

  // Pack RawBlockPins into O(1)-indexed BlockPinSpans + PinnedEntries.
  const uint32_t FinalBlockCount = IREmit->ViewIR().GetHeader()->BlockCount;
  if (BlockReservedRegs.size() < FinalBlockCount) {
    BlockReservedRegs.resize(FinalBlockCount, 0ULL);
  }
  BlockPinSpans.assign(FinalBlockCount, BlockPinSpan {});
  TempBlockPinCounts.assign(FinalBlockCount, 0U);

  for (const auto& P : RawBlockPins) {
    if (P.BlockID < FinalBlockCount) {
      ++TempBlockPinCounts[P.BlockID];
    }
  }

  uint32_t RunningOffset = 0;
  for (uint32_t B = 0; B < FinalBlockCount; ++B) {
    BlockPinSpans[B].Offset = RunningOffset;
    BlockPinSpans[B].Count = TempBlockPinCounts[B];
    RunningOffset += TempBlockPinCounts[B];
    TempBlockPinCounts[B] = BlockPinSpans[B].Offset;
  }

  PinnedEntries.resize(RunningOffset);
  for (const auto& P : RawBlockPins) {
    if (P.BlockID < FinalBlockCount) {
      PinnedEntries[TempBlockPinCounts[P.BlockID]++] = P.Entry;
    }
  }

  return true;
}

} // namespace FEXCore::IR
