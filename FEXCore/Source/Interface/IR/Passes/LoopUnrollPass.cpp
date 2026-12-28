// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>

namespace FEXCore::IR {

namespace {

  // Flag bit masks matching RedundantFlagCalculationElimination.
  constexpr unsigned FLAG_V = 1U << 0;
  constexpr unsigned FLAG_C = 1U << 1;
  constexpr unsigned FLAG_Z = 1U << 2;
  constexpr unsigned FLAG_N = 1U << 3;
  constexpr unsigned FLAG_P = 1U << 4;
  constexpr unsigned FLAG_A = 1U << 5;
  constexpr unsigned FLAG_ZCV = FLAG_Z | FLAG_C | FLAG_V;
  constexpr unsigned FLAG_NZCV = FLAG_N | FLAG_ZCV;
  constexpr unsigned FLAG_ALL = FLAG_NZCV | FLAG_A | FLAG_P;

  // Conservative code-size and compile-time caps.
  constexpr uint32_t MaxFunctionBlocks = 256;
  constexpr uint32_t MaxFunctionSSANodes = 4096;
  constexpr uint32_t MaxUnrolledLoopsPerFunction = 8;
  constexpr uint32_t MaxEffectiveBodyOps = 40;
  constexpr uint32_t MaxRawBodyOps = 96;
  constexpr uint32_t MaxTotalRawBodyOps = 160;
  constexpr uint32_t MaxGuestOpcodes = 16;
  constexpr uint32_t MaxUnroll4EffectiveBodyOps = 16;
  constexpr uint32_t MaxUnroll4RawBodyOps = 44;
  constexpr uint32_t MaxUnroll4GuestOpcodes = 8;
  constexpr uint32_t MaxUnroll2EffectiveBodyOps = 32;
  constexpr uint32_t MaxUnroll2RawBodyOps = 72;
  constexpr uint32_t MaxUnroll2GuestOpcodes = 14;
  constexpr size_t MaxFoldableBodyNodes = 128;
  constexpr uint64_t MaxStep = 1ULL << 28; // Guarantees 4 * Step never overflows signed 32-bit.

  constexpr uint32_t NumGuestGPRs = 16;

  constexpr unsigned FlagsForCondClass(CondClass Cond) {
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

  constexpr bool IsSupportedLoopCond(CondClass Cond) {
    switch (Cond) {
    case CondClass::EQ:
    case CondClass::NEQ:
    case CondClass::ULT:
    case CondClass::ULE:
    case CondClass::UGT:
    case CondClass::UGE:
    case CondClass::SLT:
    case CondClass::SLE:
    case CondClass::SGT:
    case CondClass::SGE:
    case CondClass::MI:
    case CondClass::PL: return true;
    default: return false;
    }
  }

  constexpr CondClass InvertCond(CondClass Cond) {
    switch (Cond) {
    case CondClass::EQ: return CondClass::NEQ;
    case CondClass::NEQ: return CondClass::EQ;
    case CondClass::ULT: return CondClass::UGE;
    case CondClass::UGE: return CondClass::ULT;
    case CondClass::ULE: return CondClass::UGT;
    case CondClass::UGT: return CondClass::ULE;
    case CondClass::SLT: return CondClass::SGE;
    case CondClass::SGE: return CondClass::SLT;
    case CondClass::SLE: return CondClass::SGT;
    case CondClass::SGT: return CondClass::SLE;
    case CondClass::MI: return CondClass::PL;
    case CondClass::PL: return CondClass::MI;
    default: return CondClass::AL;
    }
  }

  constexpr CondClass SwapCompareCond(CondClass Cond) {
    switch (Cond) {
    case CondClass::EQ: return CondClass::EQ;
    case CondClass::NEQ: return CondClass::NEQ;
    case CondClass::ULT: return CondClass::UGT;
    case CondClass::UGT: return CondClass::ULT;
    case CondClass::ULE: return CondClass::UGE;
    case CondClass::UGE: return CondClass::ULE;
    case CondClass::SLT: return CondClass::SGT;
    case CondClass::SGT: return CondClass::SLT;
    case CondClass::SLE: return CondClass::SGE;
    case CondClass::SGE: return CondClass::SLE;
    default: return CondClass::AL;
    }
  }

  struct FlagRW {
    unsigned Read = 0;
    unsigned Write = 0;
  };

  FlagRW ClassifyFlags(const IROp_Header* IROp, bool APFLG) {
    FlagRW RW {};
    switch (IROp->Op) {
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_FCMP:
    case OP_STORENZCV: RW.Write = FLAG_NZCV; break;
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
      RW.Read = FLAG_C;
      RW.Write = FLAG_NZCV;
      break;
    case OP_ADC:
    case OP_ADCZERO:
    case OP_SBB: RW.Read = FLAG_C; break;
    case OP_SHIFTFLAGS: {
      const auto* Op = IROp->C<IROp_ShiftFlags>();
      const uint8_t Live = Op->LiveFlags & (FLAG_NZCV | FLAG_P);
      RW.Read = Live;
      RW.Write = ((Live & FLAG_NZCV) ? FLAG_NZCV : 0U) | (Live & FLAG_P);
      break;
    }
    case OP_ROTATEFLAGS: {
      const auto* Op = IROp->C<IROp_RotateFlags>();
      const uint8_t Live = Op->LiveFlags & (FLAG_C | FLAG_V);
      RW.Read = Live;
      RW.Write = Op->PreserveOtherFlags ? Live : FLAG_NZCV;
      break;
    }
    case OP_AXFLAG:
      RW.Read = FLAG_ZCV;
      RW.Write = FLAG_NZCV;
      break;
    case OP_CMPPAIRZ: RW.Write = (IROp->C<IROp_CmpPairZ>()->PreserveMask & 0x1U) ? FLAG_Z : FLAG_NZCV; break;
    case OP_CARRYINVERT:
      RW.Read = FLAG_C;
      RW.Write = FLAG_C;
      break;
    case OP_SETSMALLNZV: RW.Write = FLAG_N | FLAG_Z | FLAG_V; break;
    case OP_LOADNZCV:
    case OP_LOADNZCVONLY: RW.Read = FLAG_NZCV; break;
    case OP_LOADPF: RW.Read = FLAG_P; break;
    case OP_LOADAF: RW.Read = FLAG_A; break;
    case OP_STOREPF: RW.Write = FLAG_P; break;
    case OP_STOREAF: RW.Write = FLAG_A; break;
    case OP_APFLGFROMCOMPARE: RW.Write = FLAG_P | FLAG_A; break;
    case OP_STOREAPFLG: {
      const auto* Op = IROp->C<IROp_StoreAPFLG>();
      RW.Write = ((Op->Mask & 1U) ? FLAG_P : 0U) | ((Op->Mask & 2U) ? FLAG_A : 0U);
      break;
    }
    case OP_NZCVSELECT:
    case OP_NZCVSELECTINCREMENT: {
      const auto* Op = IROp->C<IROp_NZCVSelect>();
      RW.Read = FlagsForCondClass(Op->Cond);
      break;
    }
    case OP_NZCVSELECTV: {
      const auto* Op = IROp->C<IROp_NZCVSelectV>();
      RW.Read = FlagsForCondClass(Op->Cond);
      break;
    }
    case OP_NEG: {
      const auto* Op = IROp->C<IROp_Neg>();
      RW.Read = FlagsForCondClass(Op->Cond);
      break;
    }
    case OP_CONDJUMP: {
      const auto* Op = IROp->C<IROp_CondJump>();
      if (Op->FromNZCV) {
        RW.Read = FlagsForCondClass(Op->Cond);
      }
      break;
    }
    case OP_CONDSUBNZCV:
    case OP_CONDADDNZCV: {
      const auto* Op = IROp->C<IROp_CondAddNZCV>();
      RW.Read = FlagsForCondClass(Op->Cond);
      RW.Write = FLAG_NZCV;
      break;
    }
    case OP_RMIFNZCV: {
      const auto* Op = IROp->C<IROp_RmifNZCV>();
      RW.Write = Op->Mask;
      break;
    }
    case OP_INVALIDATEFLAGS: {
      const auto* Op = IROp->C<IROp_InvalidateFlags>();
      if (Op->Flags & (1U << X86State::RFLAG_SF_RAW_LOC)) {
        RW.Write |= FLAG_N;
      }
      if (Op->Flags & (1U << X86State::RFLAG_ZF_RAW_LOC)) {
        RW.Write |= FLAG_Z;
      }
      if (Op->Flags & (1U << X86State::RFLAG_CF_RAW_LOC)) {
        RW.Write |= FLAG_C;
      }
      if (Op->Flags & (1U << X86State::RFLAG_OF_RAW_LOC)) {
        RW.Write |= FLAG_V;
      }
      if (Op->Flags & (1U << X86State::RFLAG_PF_RAW_LOC)) {
        RW.Write |= FLAG_P;
      }
      if (Op->Flags & (1U << X86State::RFLAG_AF_RAW_LOC)) {
        RW.Write |= FLAG_A;
      }
      break;
    }
    default:
      if (IR::ImplicitFlagClobber(IROp->Op)) {
        RW.Read = FLAG_ALL;
      }
      break;
    }

    if (APFLG) {
      switch (IROp->Op) {
      case OP_RMIFNZCV:
      case OP_CARRYINVERT:
      case OP_INVALIDATEFLAGS: break;
      case OP_ROTATEFLAGS:
        if (!IROp->C<IROp_RotateFlags>()->PreserveOtherFlags) {
          RW.Write |= FLAG_P | FLAG_A;
        }
        break;
      case OP_CMPPAIRZ:
        if ((IROp->C<IROp_CmpPairZ>()->PreserveMask & 0x2U) == 0) {
          RW.Write |= FLAG_P | FLAG_A;
        }
        break;
      case OP_LOADNZCV: RW.Read |= FLAG_P | FLAG_A; break;
      case OP_CONDADDNZCV:
      case OP_CONDSUBNZCV:
        RW.Read |= FLAG_P | FLAG_A;
        RW.Write |= FLAG_P | FLAG_A;
        break;
      case OP_SHIFTFLAGS: {
        const auto* Op = IROp->C<IROp_ShiftFlags>();
        if (Op->LiveFlags & (FLAG_N | FLAG_Z | FLAG_P)) {
          RW.Read |= FLAG_P | FLAG_A;
          RW.Write |= FLAG_NZCV | FLAG_P | FLAG_A;
        }
        break;
      }
      default:
        if (RW.Write & FLAG_NZCV) {
          RW.Write |= FLAG_P | FLAG_A;
        }
        break;
      }
    }

    return RW;
  }

  bool IsPureFlagWriter(IROps Op) {
    switch (Op) {
    case OP_RMIFNZCV:
    case OP_STORENZCV:
    case OP_CARRYINVERT:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_FCMP:
    case OP_CMPPAIRZ:
    case OP_SETSMALLNZV:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_AXFLAG:
    case OP_INVALIDATEFLAGS: return true;
    default: return false;
    }
  }

  bool IsDeadEliminableFlagValueOp(IROps Op) {
    // Pure value-producing ops that only read flags or extract/combine flag bits.
    // When all their SSA users are dead, RFCE deletes them and their flag reads disappear.
    switch (Op) {
    case OP_NZCVSELECT:
    case OP_NZCVSELECTINCREMENT:
    case OP_NZCVSELECTV:
    case OP_LOADNZCV:
    case OP_LOADNZCVONLY:
    case OP_LOADPF:
    case OP_LOADAF:
    case OP_BFE:
    case OP_BFI:
    case OP_COPY: return true;
    default: return false;
    }
  }

  bool IsProfitableFlagFixup(IROps Op) {
    // Partial-flag preservation, carry-polarity rectification, and narrow APFLG fixups whose
    // removal across both unrolled iterations breaks NZCV serialization and restores fused branches.
    switch (Op) {
    case OP_RMIFNZCV:
    case OP_STORENZCV:
    case OP_CARRYINVERT:
    case OP_APFLGFROMCOMPARE:
    case OP_STOREAPFLG: return true;
    default: return false;
    }
  }

  unsigned ComputeExitLiveIn(const IRListView& CurrentIR, Ref ExitBlockNode, bool APFLG) {
    if (!ExitBlockNode) {
      return FLAG_ALL;
    }

    // Scan straight-line exit blocks (following up to 4 unconditional jumps) to determine which
    // architectural flags may be live-out of the loop exit edge.
    unsigned Read = 0;
    unsigned Written = 0;
    std::array<Ref, 4> Visited {};
    uint32_t VisitedCount = 0;
    uint32_t ScannedOps = 0;
    constexpr uint32_t MaxExitScanOps = 64;

    Ref CurBlock = ExitBlockNode;
    while (CurBlock && VisitedCount < Visited.size()) {
      for (uint32_t i = 0; i < VisitedCount; ++i) {
        if (Visited[i] == CurBlock) {
          return Read | (FLAG_ALL & ~Written);
        }
      }
      Visited[VisitedCount++] = CurBlock;

      Ref NextBlock = nullptr;
      for (auto [Node, Header] : CurrentIR.GetCode(CurBlock)) {
        if (++ScannedOps > MaxExitScanOps) {
          return Read | (FLAG_ALL & ~Written);
        }

        if (Header->Op == OP_JUMP) {
          const auto Target = Header->C<IROp_Jump>()->TargetBlock;
          if (!Target.IsInvalid()) {
            NextBlock = CurrentIR.GetNode(Target);
          }
          break;
        }

        const FlagRW RW = ClassifyFlags(Header, APFLG);
        Read |= (RW.Read & ~Written);
        Written |= RW.Write;
        if ((Read | Written) == FLAG_ALL) {
          return Read;
        }

        if (Header->Op == OP_CONDJUMP || Header->Op == OP_SWITCHJUMP || Header->Op == OP_EXITFUNCTION || Header->Op == OP_SYSCALL ||
            Header->Op == OP_THUNK || Header->Op == OP_BREAK || Header->Op == OP_CALLBACKRETURN) {
          return Read | (FLAG_ALL & ~Written);
        }
      }

      if (!NextBlock) {
        return Read | (FLAG_ALL & ~Written);
      }
      CurBlock = NextBlock;
    }

    return Read | (FLAG_ALL & ~Written);
  }

  bool IsForbiddenInLoopBody(const IROp_Header* IROp) {
    const IROps Op = IROp->Op;
    if (Op >= OP_F64ATAN) {
      // Reject all F64 transcendental and F80/x87 stack ops.
      return true;
    }

    switch (Op) {
    // Control flow, calls, exits, traps, inline SMC checks, CPUID/XGETBV.
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_SWITCHJUMP:
    case OP_EXITFUNCTION:
    case OP_BREAK:
    case OP_CALLBACKRETURN:
    case OP_SYSCALL:
    case OP_THUNK:
    case OP_CPUID:
    case OP_XGETBV:
    case OP_VALIDATECODE:
    // Atomics, barriers, cache maintenance, bulk string ops, backpatching.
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
    case OP_TELEMETRYSETVALUE:
    case OP_FENCE:
    case OP_CACHELINECLEAR:
    case OP_CACHELINECLEAN:
    case OP_CACHELINEZERO:
    case OP_MEMSET:
    case OP_MEMCPY:
    case OP_REPSCAS:
    case OP_REPCMPS:
    case OP_MONOBACKPATCHERWRITE:
    // Stack-modifying / RMW / rounding-mode / non-deterministic / debug / patchable ops.
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_POP:
    case OP_POPTWO:
    case OP_RMWHANDLE:
    case OP_SETROUNDINGMODE:
    case OP_PUSHROUNDINGMODE:
    case OP_POPROUNDINGMODE:
    case OP_PROCESSORID:
    case OP_RDRAND:
    case OP_YIELD:
    case OP_WFET:
    case OP_CYCLECOUNTER:
    case OP_PRINT:
    case OP_PRINTMSG:
    case OP_PATCHABLEGUESTDATA:
    case OP_PATCHABLEGUESTRIP:
    case OP_PATCHABLEGUESTCRC:
    // High-latency division ops (no benefit from unrolling and may trap #DE).
    case OP_DIV:
    case OP_UDIV:
    // Special RA/indexed-context ops not produced in ordinary scalar/vector loop bodies.
    case OP_ALLOCATEGPRAFTER:
    case OP_LOADCONTEXTPAIR:
    case OP_LOADCONTEXTINDEXED:
    case OP_STORECONTEXTINDEXED:
    case OP_FORMCONTEXTADDRESS:
    case OP_SPILLREGISTER:
    case OP_FILLREGISTER:
    case OP_STOREMEMX87SVEOPTPREDICATE:
    case OP_LOADMEMX87SVEOPTPREDICATE:
    case OP_CONTEXTCLEAR: return true;
    case OP_ALLOCATEGPR: return IROp->C<IROp_AllocateGPR>()->ForPair;
    case OP_GUESTOPCODE: return IROp->C<IROp_GuestOpcode>()->LeaveAtOnce;
    case OP_STORECONTEXT: {
      const auto* Ctx = IROp->C<IROp_StoreContext>();
      return Ctx->Offset < offsetof(Core::CPUState, gregs) + sizeof(Core::CPUState::gregs);
    }
    case OP_STORECONTEXTPAIR: {
      const auto* Ctx = IROp->C<IROp_StoreContextPair>();
      return Ctx->Offset < offsetof(Core::CPUState, gregs) + sizeof(Core::CPUState::gregs);
    }
    default: return false;
    }
  }

  bool IsLazyFlagOverheadOp(IROps Op) {
    switch (Op) {
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STOREAPFLG:
    case OP_INVALIDATEFLAGS: return true;
    default: return false;
    }
  }

  bool IsMetadataOrFlagOverheadOp(IROps Op) {
    switch (Op) {
    case OP_GUESTOPCODE:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_ALLOCATEGPR:
    case OP_ALLOCATEFPR:
    case OP_INVALIDATEFLAGS:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV: return true;
    default: return false;
    }
  }

  bool IsZeroValueNode(const IRListView& IR, OrderedNodeWrapper W) {
    if (W.IsImmediate() || !W.ID().IsValid()) {
      return false;
    }
    const auto* H = IR.GetOp<IROp_Header>(W);
    switch (H->Op) {
    case OP_LOADNAMEDVECTORCONSTANT: return H->C<IROp_LoadNamedVectorConstant>()->Constant == IR::NamedVectorConstant::NAMED_VECTOR_ZERO;
    case OP_VECTORIMM: return H->C<IROp_VectorImm>()->Immediate == 0;
    case OP_VXOR:
    case OP_VSUB: return !H->Args[0].IsImmediate() && !H->Args[1].IsImmediate() && H->Args[0].ID() == H->Args[1].ID();
    case OP_INLINECONSTANT: return H->C<IROp_InlineConstant>()->Constant == 0;
    case OP_CONSTANT: return H->C<IROp_Constant>()->Constant == 0;
    default: return false;
    }
  }

  uint16_t GetAvxHighSlotsMask(const IRListView& IR, const IROp_Header* IROp, bool& OutIsZeroStore) {
    constexpr uint32_t AvxHighBegin = offsetof(Core::CPUState, avx_high);
    constexpr uint32_t AvxHighSlotSize = sizeof(Core::CPUState::avx_high[0]);
    constexpr uint32_t AvxHighEnd = AvxHighBegin + sizeof(Core::CPUState::avx_high);
    static_assert(AvxHighSlotSize == 16 && sizeof(Core::CPUState::avx_high) / AvxHighSlotSize == 16);

    OutIsZeroStore = false;
    uint32_t Off = 0;
    uint32_t ByteSize = 0;
    if (IROp->Op == OP_LOADCONTEXT) {
      Off = IROp->C<IROp_LoadContext>()->Offset;
      ByteSize = IR::OpSizeToSize(IROp->Size);
    } else if (IROp->Op == OP_STORECONTEXT) {
      const auto* Store = IROp->C<IROp_StoreContext>();
      Off = Store->Offset;
      ByteSize = IR::OpSizeToSize(IROp->Size);
      OutIsZeroStore = IsZeroValueNode(IR, Store->Value);
    } else if (IROp->Op == OP_STORECONTEXTPAIR) {
      const auto* Store = IROp->C<IROp_StoreContextPair>();
      Off = Store->Offset;
      ByteSize = IR::OpSizeToSize(IROp->Size) * 2U;
      OutIsZeroStore = IsZeroValueNode(IR, Store->Value1) && IsZeroValueNode(IR, Store->Value2);
    } else {
      return 0;
    }

    if (ByteSize == 0 || Off < AvxHighBegin || Off + ByteSize > AvxHighEnd) {
      return 0;
    }
    const uint32_t FirstSlot = (Off - AvxHighBegin) / AvxHighSlotSize;
    const uint32_t LastSlot = (Off + ByteSize - 1U - AvxHighBegin) / AvxHighSlotSize;
    uint16_t Mask = 0;
    for (uint32_t S = FirstSlot; S <= LastSlot; ++S) {
      Mask |= static_cast<uint16_t>(1U << S);
    }
    return Mask;
  }

  bool IsMemoryBodyOp(IROps Op) {
    switch (Op) {
    case OP_LOADMEM:
    case OP_LOADMEMSIGNED:
    case OP_LOADMEMTSO:
    case OP_LOADMEMPAIR:
    case OP_STOREMEM:
    case OP_STOREMEMTSO:
    case OP_STOREMEMPAIR:
    case OP_VBROADCASTFROMMEM:
    case OP_VLOADVECTOREXTEND:
    case OP_VLOADNONTEMPORAL:
    case OP_VSTORENONTEMPORAL:
    case OP_VSTORENONTEMPORALPAIR:
    case OP_VLOADVECTORMASKED:
    case OP_VLOADVECTORMASKEDPAIR:
    case OP_VSTOREVECTORMASKED:
    case OP_VSTOREVECTORMASKEDPAIR:
    case OP_VLOADVECTORGATHERMASKED:
    case OP_VLOADVECTORGATHERMASKEDPAIR:
    case OP_VLOADVECTORGATHERMASKEDQPS: return true;
    default: return false;
    }
  }

  bool IsVectorOrFPBodyOp(Ref Node, const IROp_Header* IROp) {
    if (IR::GetRegClass(IROp->Op) == RegClass::FPR || IROp->Op == OP_FCMP) {
      return true;
    }
    if (IROp->Op == OP_LOADREGISTER && IROp->C<IROp_LoadRegister>()->Class == RegClass::FPR) {
      return true;
    }
    if (IROp->Op == OP_STOREREGISTER && PhysicalRegister(Node).AsRegClass() == RegClass::FPRFixed) {
      return true;
    }
    return false;
  }

  bool MayFaultInBody(IROps Op) {
    return IR::CanFault(Op) || Op == OP_VBROADCASTFROMMEM || Op == OP_LOADMEMX87SVEOPTPREDICATE || Op == OP_PREFETCH;
  }

  uint64_t MaskToWidth(uint64_t Val, OpSize Width) {
    return Width == OpSize::i32Bit ? (Val & 0xFFFF'FFFFULL) : Val;
  }

  int64_t SignExtendToWidth(uint64_t Val, OpSize Width) {
    return Width == OpSize::i32Bit ? static_cast<int64_t>(static_cast<int32_t>(Val)) : static_cast<int64_t>(Val);
  }

  bool TryGetConstant(const IRListView& IR, OrderedNodeWrapper W, uint64_t& Out) {
    if (W.IsImmediate() || !W.ID().IsValid()) {
      return false;
    }
    const auto* H = IR.GetOp<IROp_Header>(W);
    if (H->Op == OP_INLINECONSTANT) {
      Out = H->C<IROp_InlineConstant>()->Constant;
      return true;
    }
    if (H->Op == OP_CONSTANT) {
      Out = H->C<IROp_Constant>()->Constant;
      return true;
    }
    return false;
  }

  enum class NodeOriginKind : uint8_t {
    Unknown = 0,
    PreUpdateGPR,
    PostUpdateGPR,
  };

  struct NodeOrigin {
    NodeOriginKind Kind = NodeOriginKind::Unknown;
    uint8_t Reg = 0;
    OpSize ForwardSize = OpSize::iInvalid;
    uint32_t WriteGen = 0;
    OrderedNodeWrapper ForwardVal {};
  };

  struct FoldedIVInfo {
    bool Active = false;
    bool ReadByBody = false;
    bool IsCountUp = false;
    OpSize UpdWidth = OpSize::iInvalid;
    OpSize LoadSize = OpSize::iInvalid;
    OpSize StoreSize = OpSize::iInvalid;
    uint8_t StoreRegRaw = 0;
    uint64_t Step = 0;
    Ref UpdateNode = nullptr;
    Ref WrapNode = nullptr;
  };

  struct LoopCandidate {
    Ref LoopBlockNode = nullptr;
    Ref CondJumpNode = nullptr;
    uint32_t GuestEntryOffset = 0;
    uint32_t UnrollFactor = 2;

    OpSize Width = OpSize::iInvalid;
    OpSize IVLoadSize = OpSize::iInvalid;
    OpSize BoundLoadSize = OpSize::iInvalid;
    uint8_t IVReg = 0;
    bool IsCountUp = false;
    bool IsPreUpdateCmp = false;
    uint64_t Step = 0;

    CondClass RelCond = CondClass::AL;
    bool BoundIsConst = false;
    uint64_t BoundConst = 0;
    uint8_t BoundReg = 0;

    // Precomputed constant-bound limit for relational and non-zero NEQ checks.
    uint64_t ConstLimit = 0;
    uint64_t ConstLimitNeg = 0;
    bool UseAddNZCVForNegLimit = false;
    bool UseConstNEQLimit = false;

    // Fault-free unrolled linear IV folding / parallel fan-out metadata.
    bool AnyFoldedIV = false;
    uint64_t InvalidateFlagsInUnrolled = 0;
    std::array<uint64_t, 2> DeadInUnrolledMask {};
    std::array<FoldedIVInfo, NumGuestGPRs> FoldedIVs {};
  };

  class LoopUnrollPass final : public Pass {
  public:
    explicit LoopUnrollPass(bool APFLG)
      : APFLG {APFLG} { }

    void Run(IREmitter* IREmit) override;

  private:
    bool AnalyzeLoop(const IRListView& CurrentIR, Ref LoopBlockNode, const IROp_CodeBlock* BlockOp, LoopCandidate& Out);
    void EnsureBlockCFG(const IRListView& CurrentIR);
    bool ComputeConstantRelationalLimit(LoopCandidate& Cand, uint32_t UnrollFactor) const;
    bool ComputeConstantNEQLimit(LoopCandidate& Cand, uint32_t UnrollFactor) const;
    void TransformLoop(IREmitter* IREmit, const LoopCandidate& Cand);
    void EmitRangeCheck(IREmitter* IREmit, const LoopCandidate& Cand, bool IsGuard, Ref UnrolledNode, Ref EpilogueNode) const;
    void EmitSubNZCVConst(IREmitter* IREmit, OpSize Width, Ref LHS, uint64_t ConstVal) const;
    void EmitAddNZCVConst(IREmitter* IREmit, OpSize Width, Ref LHS, uint64_t ConstVal) const;
    void EmitCondSubNZCVConst(IREmitter* IREmit, OpSize Width, Ref Diff, uint64_t StepN, CondClass Cond) const;
    Ref EmitConstMinusVal(IREmitter* IREmit, OpSize Width, uint64_t ConstVal, Ref Val) const;
    Ref EmitValMinusConst(IREmitter* IREmit, OpSize Width, Ref Val, uint64_t ConstVal) const;

    const bool APFLG;

    // Reusable scratch buffers to keep CompileBlock allocation-free across blocks.
    fextl::vector<Ref> BodyNodes;
    fextl::vector<NodeOrigin> Origins;
    fextl::vector<uint32_t> OriginGen;
    fextl::vector<uint32_t> NeededGen;
    fextl::vector<Ref> Remap;
    fextl::vector<uint32_t> RemapGen;
    fextl::vector<Ref> ExternalPreds;
    fextl::vector<uint32_t> BlockPredCount;
    fextl::vector<uint32_t> BlockOrderIndex;
    bool BlockCFGBuilt = false;
    uint32_t CurrentOriginGen = 0;
    uint32_t CurrentNeededGen = 0;
    uint32_t CurrentRemapGen = 0;
  };

  void LoopUnrollPass::EnsureBlockCFG(const IRListView& CurrentIR) {
    if (BlockCFGBuilt) {
      return;
    }
    const uint32_t BlockCount = CurrentIR.GetHeader()->BlockCount;
    BlockPredCount.assign(BlockCount, 0);
    BlockOrderIndex.assign(BlockCount, 0);

    auto CountTarget = [&](OrderedNodeWrapper Target) {
      if (Target.IsInvalid()) {
        return;
      }
      const uint32_t ID = CurrentIR.GetOp<IROp_CodeBlock>(Target)->ID;
      if (ID < BlockCount) {
        ++BlockPredCount[ID];
      }
    };

    uint32_t Order = 0;
    for (auto [BNode, BHeader] : CurrentIR.GetBlocks()) {
      const auto* BOp = BHeader->C<IROp_CodeBlock>();
      if (BOp->ID < BlockCount) {
        BlockOrderIndex[BOp->ID] = Order++;
      }
      if (BOp->Last == BOp->Begin) {
        continue;
      }
      auto BLast = CurrentIR.at(BOp->Last);
      --BLast;
      const auto* TermHdr = BLast().Header;
      if (TermHdr->Op == OP_JUMP) {
        CountTarget(TermHdr->C<IROp_Jump>()->TargetBlock);
      } else if (TermHdr->Op == OP_CONDJUMP) {
        const auto* CJ = TermHdr->C<IROp_CondJump>();
        CountTarget(CJ->TrueBlock);
        CountTarget(CJ->FalseBlock);
      } else if (TermHdr->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = TermHdr->C<IROp_SwitchJump>();
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(SwitchOp)) {
          CountTarget(Target);
        }
        CountTarget(SwitchOp->FallbackBlock);
      }
    }
    BlockCFGBuilt = true;
  }

  bool LoopUnrollPass::ComputeConstantNEQLimit(LoopCandidate& Cand, uint32_t UnrollFactor) const {
    const uint64_t StepN = Cand.Step * static_cast<uint64_t>(Cand.IsPreUpdateCmp ? (UnrollFactor - 1U) : UnrollFactor);
    const bool Is32 = Cand.Width == OpSize::i32Bit;
    const uint64_t BoundU = MaskToWidth(Cand.BoundConst, Cand.Width);
    const uint64_t MaxU = Is32 ? std::numeric_limits<uint32_t>::max() : std::numeric_limits<uint64_t>::max();

    Cand.ConstLimit = 0;
    Cand.ConstLimitNeg = 0;
    Cand.UseAddNZCVForNegLimit = false;
    Cand.UseConstNEQLimit = false;

    if (BoundU == 0) {
      return false;
    }

    uint64_t Limit = 0;
    if (Cand.IsCountUp) {
      if (BoundU <= StepN) {
        return false;
      }
      Limit = BoundU - StepN;
    } else {
      if (MaxU - BoundU <= StepN) {
        return false;
      }
      Limit = BoundU + StepN;
    }

    // 0 < Limit < 2^W guarantees both cmp(IV, Limit) and cmn(IV, 2^W - Limit) produce identical C/Z flags.
    Cand.ConstLimit = Limit;
    Cand.UseConstNEQLimit = true;
    const uint64_t NegLimit = MaskToWidth(0ULL - Limit, Cand.Width);
    if (!ARMEmitter::IsImmAddSub(Limit) && NegLimit != 0 && ARMEmitter::IsImmAddSub(NegLimit)) {
      Cand.UseAddNZCVForNegLimit = true;
      Cand.ConstLimitNeg = NegLimit;
    }
    return true;
  }

  bool LoopUnrollPass::ComputeConstantRelationalLimit(LoopCandidate& Cand, uint32_t UnrollFactor) const {
    const uint64_t StepN = Cand.Step * static_cast<uint64_t>(Cand.IsPreUpdateCmp ? (UnrollFactor - 1U) : UnrollFactor);
    const bool Is32 = Cand.Width == OpSize::i32Bit;
    const bool IsStrict =
      (Cand.RelCond == CondClass::ULT || Cand.RelCond == CondClass::SLT || Cand.RelCond == CondClass::UGT || Cand.RelCond == CondClass::SGT);
    const bool IsSigned =
      (Cand.RelCond == CondClass::SLT || Cand.RelCond == CondClass::SLE || Cand.RelCond == CondClass::SGT || Cand.RelCond == CondClass::SGE);

    Cand.ConstLimit = 0;
    Cand.ConstLimitNeg = 0;
    Cand.UseAddNZCVForNegLimit = false;

    if (!IsSigned) {
      const uint64_t BoundU = MaskToWidth(Cand.BoundConst, Cand.Width);
      const uint64_t MaxU = Is32 ? std::numeric_limits<uint32_t>::max() : std::numeric_limits<uint64_t>::max();
      if (Cand.IsCountUp) {
        // Need IV + UnrollFactor*Step < Bound (strict) or <= Bound (non-strict) without unsigned wrap.
        if (IsStrict ? (BoundU <= StepN) : (BoundU < StepN)) {
          return false;
        }
        Cand.ConstLimit = BoundU - StepN;
      } else {
        // Need IV - UnrollFactor*Step > Bound (strict) or >= Bound (non-strict) without unsigned underflow.
        const uint64_t DistToMax = MaxU - BoundU;
        if (IsStrict ? (DistToMax <= StepN) : (DistToMax < StepN)) {
          return false;
        }
        Cand.ConstLimit = BoundU + StepN;
      }
      return true;
    }

    // Signed relational check.
    const int64_t BoundS = SignExtendToWidth(Cand.BoundConst, Cand.Width);
    const uint64_t MinSU = Is32 ? static_cast<uint64_t>(static_cast<int64_t>(std::numeric_limits<int32_t>::min())) :
                                  static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
    const uint64_t MaxSU =
      Is32 ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

    int64_t LimitS = 0;
    if (Cand.IsCountUp) {
      // Distance from MinS up to BoundS in unsigned 64-bit arithmetic (exact even for full 64-bit range).
      const uint64_t DistFromMin = static_cast<uint64_t>(BoundS) - MinSU;
      if (IsStrict ? (DistFromMin <= StepN) : (DistFromMin < StepN)) {
        return false;
      }
      LimitS = static_cast<int64_t>(static_cast<uint64_t>(BoundS) - StepN);
    } else {
      // Distance from BoundS up to MaxS in unsigned 64-bit arithmetic.
      const uint64_t DistToMax = MaxSU - static_cast<uint64_t>(BoundS);
      if (IsStrict ? (DistToMax <= StepN) : (DistToMax < StepN)) {
        return false;
      }
      LimitS = static_cast<int64_t>(static_cast<uint64_t>(BoundS) + StepN);
    }

    Cand.ConstLimit = MaskToWidth(static_cast<uint64_t>(LimitS), Cand.Width);

    // Use `cmn iv, #(-LimitS)` when LimitS is negative and -LimitS fits in AddSub immediate.
    if (LimitS < 0) {
      const uint64_t NegLimit = 0ULL - static_cast<uint64_t>(LimitS);
      const uint64_t SignBit = Is32 ? (1ULL << 31) : (1ULL << 63);
      if (NegLimit != SignBit && ARMEmitter::IsImmAddSub(NegLimit)) {
        Cand.UseAddNZCVForNegLimit = true;
        Cand.ConstLimitNeg = NegLimit;
      }
    }
    return true;
  }

  bool LoopUnrollPass::AnalyzeLoop(const IRListView& CurrentIR, Ref LoopBlockNode, const IROp_CodeBlock* BlockOp, LoopCandidate& Out) {
    // Never unroll the fragment entry block or internal sub-instruction loops (e.g. REP MOVS)
    // which have GuestEntryOffset == 0 (StartsWithInterruptCheck requires GuestEntryOffset != 0).
    if (BlockOp->GuestEntryOffset == 0) {
      return false;
    }

    auto CodeIt = CurrentIR.at(BlockOp->Last);
    if (CodeIt == CurrentIR.at(BlockOp->Begin)) {
      return false;
    }
    --CodeIt;
    auto [CondJumpNode, CondHeader] = CodeIt();
    if (CondHeader->Op != OP_CONDJUMP) {
      return false;
    }

    const auto* CondOp = CondHeader->C<IROp_CondJump>();
    const Ref TrueTarget = CurrentIR.GetNode(CondOp->TrueBlock);
    const Ref FalseTarget = CurrentIR.GetNode(CondOp->FalseBlock);
    const bool TrueIsSelf = (TrueTarget == LoopBlockNode);
    const bool FalseIsSelf = (FalseTarget == LoopBlockNode);
    if (TrueIsSelf == FalseIsSelf) {
      return false;
    }

    if (!IsSupportedLoopCond(CondOp->Cond)) {
      return false;
    }

    const CondClass BackedgeCond = TrueIsSelf ? CondOp->Cond : InvertCond(CondOp->Cond);
    const Ref ExitBlockNode = TrueIsSelf ? FalseTarget : TrueTarget;

    // Single forward pass over L (strictly between BeginBlock and CondJump):
    // - Enforce op safety filters and body size limits.
    // - Verify every SSA argument is block-local (or global InlineConstant / IRHeader).
    // - Track GPR writes and PreUpdate/PostUpdate GPR origins.
    BodyNodes.clear();
    const uint32_t SSACount = CurrentIR.GetSSACount();
    if (Origins.size() < SSACount) {
      Origins.resize(SSACount);
      OriginGen.resize(SSACount, 0);
    }
    if (++CurrentOriginGen == 0) {
      std::fill(OriginGen.begin(), OriginGen.end(), 0);
      CurrentOriginGen = 1;
    }

    std::array<uint32_t, NumGuestGPRs> GPRWriteCount {};
    std::array<OrderedNodeWrapper, NumGuestGPRs> GPRStoreVal;
    std::array<OrderedNodeWrapper, NumGuestGPRs> GPRLastStoreVal;
    std::array<Ref, NumGuestGPRs> GPRStoreNode {};
    std::array<OpSize, NumGuestGPRs> GPRRegLoadSize {};
    GPRRegLoadSize.fill(OpSize::iInvalid);
    std::array<bool, NumGuestGPRs> GPRRegSizeConflict {};
    std::array<OpSize, NumGuestGPRs> GPRStoreSize {};
    GPRStoreSize.fill(OpSize::iInvalid);
    std::array<OpSize, NumGuestGPRs> GPRLastStoreSize {};
    GPRLastStoreSize.fill(OpSize::iInvalid);
    std::array<bool, NumGuestGPRs> GPRHasNarrowStore {};
    bool SawAnyGPR = false;

    uint32_t RawOpCount = 0;
    uint32_t AvxHighCtxOpCount = 0;
    uint32_t LazyFlagOpCount = 0;
    uint16_t ActiveAvxHighSlotsMask = 0;
    uint32_t EffectiveOpCount = 0;
    uint32_t GuestOpcodeCount = 0;
    bool HasMemOp = false;
    bool HasVectorOrFPOp = false;
    bool BodyHasCanFault = false;
    uint64_t LastGuestEntryOffset = std::numeric_limits<uint64_t>::max();

    auto It = CurrentIR.at(BlockOp->Begin);
    ++It; // Skip BeginBlock.
    for (; It != CodeIt; ++It) {
      auto [Node, Header] = It();
      if (++RawOpCount > MaxTotalRawBodyOps) {
        return false;
      }

      if (IsForbiddenInLoopBody(Header)) {
        return false;
      }

      if (MayFaultInBody(Header->Op)) {
        BodyHasCanFault = true;
      }

      if (IsMemoryBodyOp(Header->Op)) {
        HasMemOp = true;
      }
      if (IsVectorOrFPBodyOp(Node, Header)) {
        HasVectorOrFPOp = true;
      }

      if (IsLazyFlagOverheadOp(Header->Op)) {
        ++LazyFlagOpCount;
      }

      bool IsZeroAvxHighStore = false;
      const uint16_t AvxHighMask = GetAvxHighSlotsMask(CurrentIR, Header, IsZeroAvxHighStore);
      if (Header->Op == OP_GUESTOPCODE) {
        const uint64_t GuestOff = static_cast<uint64_t>(Header->C<IROp_GuestOpcode>()->GuestEntryOffset);
        if (GuestOff != LastGuestEntryOffset) {
          LastGuestEntryOffset = GuestOff;
          if (++GuestOpcodeCount > MaxGuestOpcodes) {
            return false;
          }
        }
      } else if (AvxHighMask != 0) {
        // AVXHighPromotion eliminates avx_high context loads/stores across the loop.
        ++AvxHighCtxOpCount;
        HasVectorOrFPOp = true;
        if (!IsZeroAvxHighStore) {
          ActiveAvxHighSlotsMask |= AvxHighMask;
        }
      } else if (!IsMetadataOrFlagOverheadOp(Header->Op)) {
        if (++EffectiveOpCount > MaxEffectiveBodyOps) {
          return false;
        }
      }

      if (RawOpCount - AvxHighCtxOpCount > MaxRawBodyOps) {
        return false;
      }

      // Verify all SSA arguments are block-local or globally pooled constants before any IR mutation.
      const uint8_t NumArgs = IR::GetArgs(Header->Op);
      for (uint8_t i = 0; i < NumArgs; ++i) {
        const OrderedNodeWrapper Arg = Header->Args[i];
        if (Arg.IsImmediate() || !Arg.ID().IsValid()) {
          continue;
        }
        const uint32_t ArgID = Arg.ID().Value;
        if (ArgID >= SSACount) {
          return false;
        }
        if (OriginGen[ArgID] != CurrentOriginGen) {
          const IROps ArgOp = CurrentIR.GetOp<IROp_Header>(Arg)->Op;
          if (ArgOp != OP_INLINECONSTANT && ArgOp != OP_IRHEADER) {
            return false;
          }
        }
      }

      const uint32_t NodeIDVal = CurrentIR.GetID(Node).Value;
      if (NodeIDVal >= SSACount) {
        return false;
      }
      OriginGen[NodeIDVal] = CurrentOriginGen;
      Origins[NodeIDVal] = {};

      if (Header->Op == OP_LOADREGISTER) {
        const auto* Load = Header->C<IROp_LoadRegister>();
        if (Load->Class == RegClass::GPR && Load->Reg < NumGuestGPRs) {
          if (Load->Header.Size != OpSize::i32Bit && Load->Header.Size != OpSize::i64Bit) {
            return false;
          }
          SawAnyGPR = true;
          const uint8_t Reg = static_cast<uint8_t>(Load->Reg);
          if (GPRRegLoadSize[Reg] == OpSize::iInvalid) {
            GPRRegLoadSize[Reg] = Load->Header.Size;
          } else if (GPRRegLoadSize[Reg] != Load->Header.Size) {
            GPRRegSizeConflict[Reg] = true;
          }
          if (GPRWriteCount[Reg] == 0) {
            Origins[NodeIDVal] = {.Kind = NodeOriginKind::PreUpdateGPR, .Reg = Reg};
          } else {
            Origins[NodeIDVal] = {
              .Kind = NodeOriginKind::PostUpdateGPR,
              .Reg = Reg,
              .ForwardSize = GPRLastStoreSize[Reg],
              .WriteGen = GPRWriteCount[Reg],
              .ForwardVal = GPRLastStoreVal[Reg],
            };
          }
        }
      } else if (Header->Op == OP_STOREREGISTER) {
        const PhysicalRegister PhyReg(Node);
        if (PhyReg.AsRegClass() == RegClass::GPRFixed && PhyReg.Reg < NumGuestGPRs) {
          if (Header->Size != OpSize::i32Bit && Header->Size != OpSize::i64Bit) {
            return false;
          }
          SawAnyGPR = true;
          const uint8_t Reg = PhyReg.Reg;
          ++GPRWriteCount[Reg];
          GPRLastStoreVal[Reg] = Header->C<IROp_StoreRegister>()->Value;
          GPRLastStoreSize[Reg] = Header->Size;
          if (Header->Size == OpSize::i32Bit) {
            GPRHasNarrowStore[Reg] = true;
          }
          if (GPRWriteCount[Reg] == 1) {
            GPRStoreVal[Reg] = GPRLastStoreVal[Reg];
            GPRStoreNode[Reg] = Node;
            GPRStoreSize[Reg] = Header->Size;
          }
        }
      }

      BodyNodes.push_back(Node);
    }

    if (BodyNodes.empty() || !SawAnyGPR) {
      return false;
    }

    // Identify a trailing OP_CARRYINVERT that RFCE::SinkCarryInvert will already sink out of
    // LoopBlockNode into ExitBlockNode (matching DeadFlagCalculationEliminination::SinkCarryInvert).
    // Counting an already-sinkable CarryInvert as a live per-iteration fixup would unroll already
    // macro-fused loops like `add rcx, 1; jnz` that execute zero `cfinv` inside the loop body.
    Ref SinkableCarryInvert = nullptr;
    if (!CondOp->FromNZCV || (CondOp->Cond != CondClass::ULE && CondOp->Cond != CondClass::UGT)) {
      Ref CandidateCarryInv = nullptr;
      for (auto RevIt = BodyNodes.rbegin(); RevIt != BodyNodes.rend(); ++RevIt) {
        Ref Node = *RevIt;
        const IROps Op = CurrentIR.GetOp<IROp_Header>(Node)->Op;
        if (Op == OP_CARRYINVERT) {
          CandidateCarryInv = Node;
          break;
        }
        if (Op == OP_STOREREGISTER || Op == OP_STOREPF || Op == OP_STOREAF || Op == OP_STOREAPFLG || Op == OP_INVALIDATEFLAGS ||
            Op == OP_GUESTOPCODE || Op == OP_INLINECONSTANT) {
          continue;
        }
        break;
      }

      if (CandidateCarryInv) {
        const auto* ExitBlockOp = CurrentIR.GetOp<IROp_CodeBlock>(ExitBlockNode);
        if (!ExitBlockOp->EntryPoint && ExitBlockNode != LoopBlockNode) {
          EnsureBlockCFG(CurrentIR);
          const uint32_t LoopID = BlockOp->ID;
          const uint32_t ExitID = ExitBlockOp->ID;
          if (LoopID < BlockOrderIndex.size() && ExitID < BlockOrderIndex.size() && BlockOrderIndex[LoopID] < BlockOrderIndex[ExitID] &&
              BlockPredCount[ExitID] == 1) {
            SinkableCarryInvert = CandidateCarryInv;
          }
        }
      }
    }

    // Exact backward flag liveness + dead-flag-value elimination over BodyNodes.
    if (NeededGen.size() < SSACount) {
      NeededGen.resize(SSACount, 0);
    }

    auto RunBackwardPass = [&](unsigned LiveAtEnd, bool SeedCondJumpArgs, uint32_t& OutLiveFixupCount) -> unsigned {
      if (++CurrentNeededGen == 0) {
        std::fill(NeededGen.begin(), NeededGen.end(), 0);
        CurrentNeededGen = 1;
      }

      auto MarkArgsNeeded = [&](const IROp_Header* H) {
        const uint8_t NumArgs = IR::GetArgs(H->Op);
        for (uint8_t i = 0; i < NumArgs; ++i) {
          const OrderedNodeWrapper Arg = H->Args[i];
          if (!Arg.IsImmediate() && Arg.ID().IsValid()) {
            const uint32_t ArgID = Arg.ID().Value;
            if (ArgID < SSACount) {
              NeededGen[ArgID] = CurrentNeededGen;
            }
          }
        }
      };

      if (SeedCondJumpArgs) {
        MarkArgsNeeded(CondHeader);
      }

      unsigned Live = LiveAtEnd;
      OutLiveFixupCount = 0;

      for (auto RevIt = BodyNodes.rbegin(); RevIt != BodyNodes.rend(); ++RevIt) {
        Ref Node = *RevIt;
        const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
        const FlagRW RW = ClassifyFlags(H, APFLG);

        bool IsLive = true;
        if (IsPureFlagWriter(H->Op)) {
          IsLive = (Live & RW.Write) != 0;
        } else if (IsDeadEliminableFlagValueOp(H->Op)) {
          const uint32_t NodeIDVal = CurrentIR.GetID(Node).Value;
          IsLive = (NodeIDVal < SSACount && NeededGen[NodeIDVal] == CurrentNeededGen);
        }

        if (!IsLive) {
          continue;
        }

        if (IsProfitableFlagFixup(H->Op) && Node != SinkableCarryInvert) {
          ++OutLiveFixupCount;
        }
        MarkArgsNeeded(H);
        Live = (Live & ~RW.Write) | RW.Read;
      }

      return Live;
    };

    const FlagRW CondRW = ClassifyFlags(CondHeader, APFLG);
    const unsigned GuardClobberFlags = APFLG ? FLAG_ALL : FLAG_NZCV;

    auto ComputeLoopFixedPoint = [&](unsigned ExitLive, uint32_t& OutFixupCount) -> unsigned {
      unsigned LoopLiveIn = 0;
      for (uint32_t Iter = 0; Iter < 8; ++Iter) {
        const unsigned LiveAtBackedge = CondRW.Read | ExitLive | LoopLiveIn;
        const unsigned NextLiveIn = RunBackwardPass(LiveAtBackedge, /*SeedCondJumpArgs=*/true, OutFixupCount);
        if (NextLiveIn == LoopLiveIn) {
          return LoopLiveIn;
        }
        LoopLiveIn = NextLiveIn;
      }
      return FLAG_ALL;
    };

    // 1. Soundness: require the loop body itself to kill all GuardClobberFlags before any live
    // read (even assuming all flags are live-out on exit), so Guard and Unrolled range checks
    // safely use fused NZCV compares without clobbering live incoming flags (e.g. adc carry chains).
    uint32_t ConservativeFixups = 0;
    const unsigned LoopLiveInConservative = ComputeLoopFixedPoint(FLAG_ALL, ConservativeFixups);
    if ((LoopLiveInConservative & GuardClobberFlags) != 0) {
      return false;
    }

    // 2. Profitability & unroll-factor tiering:
    // - Tier 1 (Tiny, 4x): <= 16 effective ops, <= 44 non-avx_high raw ops, <= 8 guest opcodes.
    //   Eliminates 3/4 taken branches, backedge compares, and lazy PF/AF updates.
    // - Tier 2 (Medium/AVX2 with memory or FP/SIMD work, 2x): <= 32 effective ops, <= 72
    //   non-avx_high raw ops, <= 14 guest opcodes, and <= MaxPinnedFPRs distinct non-zero YMM
    //   upper halves. Unrolls 2x even when MainFixups == 0 (e.g. modern add/sub+cmp+jcc SSE/AVX2
    //   and scalar memory loops) to halve branch/compare overhead and unlock 2x cross-iteration
    //   ILP/MLP and load/store pairing without register-pressure spills or I-cache bloat.
    // - Tier 3 (Larger/pure-GPR medium, 2x): up to 40 effective / 96 non-avx_high raw / 16 guest
    //   opcodes, unrolling 2x only when exiting Unrolled exclusively to Epilogue lets RFCE
    //   eliminate live partial-flag or un-sinkable carry-fixup ops (e.g. dec/inc CF rmif).
    const uint32_t NonAvxRawOpCount = RawOpCount - AvxHighCtxOpCount;
    const uint32_t MediumRawOpCount = NonAvxRawOpCount - LazyFlagOpCount;
    const bool IsTinyBody = (EffectiveOpCount <= MaxUnroll4EffectiveBodyOps && GuestOpcodeCount <= MaxUnroll4GuestOpcodes &&
                             (NonAvxRawOpCount <= MaxUnroll4RawBodyOps || (EffectiveOpCount <= 8 && MediumRawOpCount <= MaxUnroll4RawBodyOps)));
    const bool IsMediumUnroll2Body = (!IsTinyBody && EffectiveOpCount <= MaxUnroll2EffectiveBodyOps && MediumRawOpCount <= MaxUnroll2RawBodyOps &&
                                      GuestOpcodeCount <= MaxUnroll2GuestOpcodes && (HasMemOp || HasVectorOrFPOp) &&
                                      static_cast<uint32_t>(std::popcount(ActiveAvxHighSlotsMask)) <= MaxPinnedFPRs);

    if (!IsTinyBody && !IsMediumUnroll2Body) {
      const unsigned LiveOutOnExit = ComputeExitLiveIn(CurrentIR, ExitBlockNode, APFLG);
      uint32_t MainFixups = 0;
      const unsigned LoopLiveIn = ComputeLoopFixedPoint(LiveOutOnExit, MainFixups);
      if (MainFixups == 0) {
        return false;
      }

      const unsigned LiveAtEndOfIter2 = LoopLiveIn & ~GuardClobberFlags;
      uint32_t Iter2Fixups = 0;
      const unsigned LiveInIter2 = RunBackwardPass(LiveAtEndOfIter2, /*SeedCondJumpArgs=*/false, Iter2Fixups);
      uint32_t Iter1Fixups = 0;
      RunBackwardPass(LiveInIter2, /*SeedCondJumpArgs=*/false, Iter1Fixups);
      if (Iter1Fixups + Iter2Fixups >= MainFixups * 2U) {
        return false;
      }
    }

    auto GetOrigin = [&](Ref Node) -> NodeOrigin {
      if (!Node) {
        return {};
      }
      const uint32_t ID = CurrentIR.GetID(Node).Value;
      if (ID < SSACount && OriginGen[ID] == CurrentOriginGen) {
        return Origins[ID];
      }
      return {};
    };

    // Peel trivial Copy, width-32 zero-extract Bfe, and single-write PostUpdateGPR copies.
    auto PeelNode = [&](OrderedNodeWrapper W, OpSize TargetWidth) -> Ref {
      if (W.IsImmediate() || !W.ID().IsValid()) {
        return nullptr;
      }
      Ref Cur = CurrentIR.GetNode(W);
      for (uint32_t Depth = 0; Depth < 4; ++Depth) {
        const auto* H = CurrentIR.GetOp<IROp_Header>(Cur);
        if (H->Op == OP_COPY) {
          const auto Src = H->C<IROp_Copy>()->Source;
          if (Src.IsImmediate() || !Src.ID().IsValid()) {
            return nullptr;
          }
          Cur = CurrentIR.GetNode(Src);
          continue;
        }
        if (TargetWidth == OpSize::i32Bit && H->Op == OP_BFE) {
          const auto* Bfe = H->C<IROp_Bfe>();
          if (Bfe->Width == 32 && Bfe->lsb == 0 && !Bfe->Src.IsImmediate() && Bfe->Src.ID().IsValid()) {
            Cur = CurrentIR.GetNode(Bfe->Src);
            continue;
          }
        }
        if (H->Op == OP_LOADREGISTER) {
          const NodeOrigin Orig = GetOrigin(Cur);
          if (Orig.Kind == NodeOriginKind::PostUpdateGPR && Orig.Reg < NumGuestGPRs) {
            const OpSize StoreSz = Orig.ForwardSize;
            const bool WidthSafe = (TargetWidth == OpSize::i32Bit) ? (H->Size == OpSize::i32Bit || H->Size == OpSize::i64Bit) :
                                   (TargetWidth == OpSize::i64Bit) ? (H->Size == OpSize::i64Bit && StoreSz == OpSize::i64Bit) :
                                                                     (H->Size == StoreSz);
            const OrderedNodeWrapper Stored = Orig.ForwardVal;
            if (WidthSafe && !Stored.IsImmediate() && Stored.ID().IsValid()) {
              Cur = CurrentIR.GetNode(Stored);
              continue;
            }
          }
        }
        break;
      }
      return Cur;
    };

    auto ResolveGPRLoadSize = [&](uint8_t Reg, OpSize RequiredWidth, OpSize& OutSize) -> bool {
      if (Reg >= NumGuestGPRs || GPRRegSizeConflict[Reg]) {
        return false;
      }
      OpSize S = GPRRegLoadSize[Reg];
      if (S == OpSize::iInvalid) {
        S = GPRStoreSize[Reg];
      }
      if (S != OpSize::i32Bit && S != OpSize::i64Bit) {
        return false;
      }
      if (S == OpSize::i32Bit && RequiredWidth == OpSize::i64Bit) {
        return false;
      }
      OutSize = S;
      return true;
    };

    // Match an induction variable written once as a chain of 1..4 same-direction
    // Add/Sub/AddShift/SubShift(OldIV, ConstStep) ops (e.g. coalesced RegCache updates).
    struct IVMatch {
      uint8_t Reg = 0;
      Ref UpdateNode = nullptr;
      OpSize Width = OpSize::iInvalid;
      bool IsCountUp = false;
      bool IsDirectSubPos = false;
      bool IsMultiStep = false;
      uint64_t Step = 0;
    };

    auto TryMatchIVForReg = [&](uint8_t Reg, OpSize ExpectedWidth, IVMatch& Match) -> bool {
      constexpr uint32_t MaxIVChainSteps = 4;
      if (Reg >= NumGuestGPRs || GPRWriteCount[Reg] == 0 || GPRWriteCount[Reg] > MaxIVChainSteps) {
        return false;
      }
      Ref UpdateNode = PeelNode(GPRLastStoreVal[Reg], ExpectedWidth);
      if (!UpdateNode) {
        return false;
      }

      Ref Cur = UpdateNode;
      OpSize EffectiveWidth = ExpectedWidth;
      OpSize FirstUpdWidth = OpSize::iInvalid;
      bool IsCountUp = false;
      bool FirstIsDirectSubPos = false;
      uint64_t TotalStep = 0;
      uint32_t ChainLen = 0;

      for (; ChainLen < MaxIVChainSteps && Cur; ++ChainLen) {
        const auto* UpdHdr = CurrentIR.GetOp<IROp_Header>(Cur);
        const bool IsAdd = (UpdHdr->Op == OP_ADD || UpdHdr->Op == OP_ADDWITHFLAGS);
        const bool IsSub = (UpdHdr->Op == OP_SUB || UpdHdr->Op == OP_SUBWITHFLAGS);
        const bool IsAddShift = (UpdHdr->Op == OP_ADDSHIFT);
        const bool IsSubShift = (UpdHdr->Op == OP_SUBSHIFT);
        if (!IsAdd && !IsSub && !IsAddShift && !IsSubShift) {
          return false;
        }

        const OpSize UpdWidth = UpdHdr->Size;
        if (UpdWidth != OpSize::i32Bit && UpdWidth != OpSize::i64Bit) {
          return false;
        }

        if (ChainLen == 0) {
          // A 32-bit IV update cannot feed a 64-bit compare (32-bit wrap clears upper 32 bits),
          // whereas a 64-bit add/sub (e.g. `lea eax, [rax + 1]` lowered as `Bfe32(Add64(rax, 1))`)
          // advances the low 32 bits identically to a 32-bit add/sub.
          if (ExpectedWidth != OpSize::iInvalid && UpdWidth != ExpectedWidth) {
            if (!(ExpectedWidth == OpSize::i32Bit && UpdWidth == OpSize::i64Bit)) {
              return false;
            }
          }
          FirstUpdWidth = UpdWidth;
          EffectiveWidth = (ExpectedWidth != OpSize::iInvalid) ? ExpectedWidth : UpdWidth;
          if (GPRHasNarrowStore[Reg] && EffectiveWidth == OpSize::i64Bit) {
            return false;
          }
        } else {
          // Every earlier op in a multi-step chain must preserve linearity at EffectiveWidth
          // (no inner 32-bit zero-extension feeding a 64-bit add/sub).
          if (UpdWidth != FirstUpdWidth && !(EffectiveWidth == OpSize::i32Bit && UpdWidth == OpSize::i64Bit)) {
            return false;
          }
        }

        const OrderedNodeWrapper Src1W = UpdHdr->Args[0];
        const OrderedNodeWrapper Src2W = UpdHdr->Args[1];

        uint64_t ConstRaw = 0;
        Ref BaseNode = nullptr;
        if (IsAddShift || IsSubShift) {
          const ShiftType Shift = IsAddShift ? UpdHdr->C<IROp_AddShift>()->Shift : UpdHdr->C<IROp_SubShift>()->Shift;
          const uint8_t ShiftAmt = IsAddShift ? UpdHdr->C<IROp_AddShift>()->ShiftAmount : UpdHdr->C<IROp_SubShift>()->ShiftAmount;
          if (Shift != ShiftType::LSL || ShiftAmt >= IR::OpSizeAsBits(UpdWidth) || !TryGetConstant(CurrentIR, Src2W, ConstRaw)) {
            return false;
          }
          ConstRaw = MaskToWidth(ConstRaw << ShiftAmt, UpdWidth);
          BaseNode = PeelNode(Src1W, EffectiveWidth);
        } else if (TryGetConstant(CurrentIR, Src2W, ConstRaw)) {
          BaseNode = PeelNode(Src1W, EffectiveWidth);
        } else if (IsAdd && TryGetConstant(CurrentIR, Src1W, ConstRaw)) {
          BaseNode = PeelNode(Src2W, EffectiveWidth);
        } else {
          return false;
        }

        if (UpdWidth == OpSize::i64Bit && EffectiveWidth == OpSize::i32Bit) {
          // Require the 64-bit displacement/step to be a sign-extended 32-bit offset.
          if (SignExtendToWidth(ConstRaw, OpSize::i32Bit) != static_cast<int64_t>(ConstRaw)) {
            return false;
          }
        }

        const int64_t SignedConst = SignExtendToWidth(ConstRaw, EffectiveWidth);
        const uint64_t NegSignedConst = 0ULL - static_cast<uint64_t>(SignedConst);
        bool StepUp = false;
        uint64_t StepMag = 0;
        if (IsAdd || IsAddShift) {
          if (SignedConst >= 1 && static_cast<uint64_t>(SignedConst) <= MaxStep) {
            StepUp = true;
            StepMag = static_cast<uint64_t>(SignedConst);
          } else if (SignedConst <= -1 && NegSignedConst <= MaxStep) {
            StepUp = false;
            StepMag = NegSignedConst;
          } else {
            return false;
          }
        } else {
          if (SignedConst >= 1 && static_cast<uint64_t>(SignedConst) <= MaxStep) {
            StepUp = false;
            StepMag = static_cast<uint64_t>(SignedConst);
          } else if (SignedConst <= -1 && NegSignedConst <= MaxStep) {
            StepUp = true;
            StepMag = NegSignedConst;
          } else {
            return false;
          }
        }

        if (ChainLen == 0) {
          IsCountUp = StepUp;
          FirstIsDirectSubPos = (IsSub && SignedConst >= 1);
        } else if (StepUp != IsCountUp) {
          return false;
        }

        if (StepMag > MaxStep - TotalStep) {
          return false;
        }
        TotalStep += StepMag;

        const NodeOrigin BaseOrig = GetOrigin(BaseNode);
        if (BaseOrig.Kind == NodeOriginKind::PreUpdateGPR && BaseOrig.Reg == Reg) {
          const bool MultiStep = (ChainLen > 0) || (GPRWriteCount[Reg] > 1);
          Match = {
            .Reg = Reg,
            .UpdateNode = UpdateNode,
            .Width = EffectiveWidth,
            .IsCountUp = IsCountUp,
            .IsDirectSubPos = (!MultiStep && FirstIsDirectSubPos),
            .IsMultiStep = MultiStep,
            .Step = TotalStep,
          };
          return true;
        }
        Cur = BaseNode;
      }

      return false;
    };

    // Identify the IV candidate produced by a post-update SSA value.
    auto TryMatchPostUpdateIV = [&](OrderedNodeWrapper ValW, OpSize ExpectedWidth, IVMatch& Match) -> bool {
      Ref Val = PeelNode(ValW, ExpectedWidth);
      if (!Val) {
        return false;
      }

      // Case 1: Value came from a LoadRegister(R) issued after the final StoreRegister(R, ...).
      const NodeOrigin Orig = GetOrigin(Val);
      if (Orig.Kind == NodeOriginKind::PostUpdateGPR && Orig.Reg < NumGuestGPRs && Orig.WriteGen == GPRWriteCount[Orig.Reg]) {
        return TryMatchIVForReg(Orig.Reg, ExpectedWidth, Match);
      }

      // Case 2: Value is directly the final SSA update node stored to some GPR R (possibly via a single copy).
      for (uint8_t Reg = 0; Reg < NumGuestGPRs; ++Reg) {
        if (GPRWriteCount[Reg] >= 1 && GPRWriteCount[Reg] <= 4 && PeelNode(GPRLastStoreVal[Reg], ExpectedWidth) == Val) {
          if (TryMatchIVForReg(Reg, ExpectedWidth, Match)) {
            return true;
          }
        }
      }
      return false;
    };

    // Identify an IV candidate compared before its linear update (e.g. `cmp iv, bound; lea iv, [iv+step]; jb`).
    auto TryMatchPreUpdateIV = [&](OrderedNodeWrapper ValW, OpSize ExpectedWidth, IVMatch& Match) -> bool {
      Ref Val = PeelNode(ValW, ExpectedWidth);
      if (!Val) {
        return false;
      }
      const NodeOrigin Orig = GetOrigin(Val);
      if (Orig.Kind == NodeOriginKind::PreUpdateGPR) {
        return TryMatchIVForReg(Orig.Reg, ExpectedWidth, Match);
      }
      return false;
    };

    auto TryMatchBound = [&](OrderedNodeWrapper BoundW, OpSize Width, uint8_t IVReg, bool& OutIsConst, uint64_t& OutConst, uint8_t& OutReg) -> bool {
      uint64_t C = 0;
      if (TryGetConstant(CurrentIR, BoundW, C)) {
        OutIsConst = true;
        OutConst = MaskToWidth(C, Width);
        OutReg = 0;
        return true;
      }

      Ref BoundNode = PeelNode(BoundW, Width);
      const NodeOrigin Orig = GetOrigin(BoundNode);
      if (Orig.Kind == NodeOriginKind::PreUpdateGPR && Orig.Reg < NumGuestGPRs && Orig.Reg != IVReg && GPRWriteCount[Orig.Reg] == 0) {
        OutIsConst = false;
        OutConst = 0;
        OutReg = Orig.Reg;
        return true;
      }
      return false;
    };

    IVMatch IV {};
    bool IsPreUpdateCmp = false;
    CondClass RelCond = CondClass::AL;
    bool BoundIsConst = false;
    uint64_t BoundConst = 0;
    uint8_t BoundReg = 0;

    if (!CondOp->FromNZCV) {
      // Direct CondJump(IV, 0, NEQ) form (e.g. post-folded or synthetic IR).
      if (BackedgeCond != CondClass::NEQ) {
        return false;
      }
      const OpSize CmpWidth = CondOp->CompareSize;
      if (CmpWidth != OpSize::i32Bit && CmpWidth != OpSize::i64Bit) {
        return false;
      }
      uint64_t Cmp2Val = 0;
      if (!TryGetConstant(CurrentIR, CondOp->Cmp2, Cmp2Val) || MaskToWidth(Cmp2Val, CmpWidth) != 0) {
        return false;
      }
      if (!TryMatchPostUpdateIV(CondOp->Cmp1, CmpWidth, IV)) {
        if (!TryMatchPreUpdateIV(CondOp->Cmp1, CmpWidth, IV)) {
          return false;
        }
        IsPreUpdateCmp = true;
      }
      RelCond = CondClass::NEQ;
      BoundIsConst = true;
      BoundConst = 0;
    } else {
      const unsigned RequiredFlags = FlagsForCondClass(BackedgeCond);
      if (RequiredFlags == 0) {
        return false;
      }

      // Walk backward from CondJump to locate the single producer of RequiredFlags.
      Ref FlagProdNode = nullptr;
      bool SawCarryInvert = false;
      for (auto RevIt = BodyNodes.rbegin(); RevIt != BodyNodes.rend(); ++RevIt) {
        Ref Node = *RevIt;
        const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
        if (H->Op == OP_CARRYINVERT) {
          if (RequiredFlags & FLAG_C) {
            SawCarryInvert = true;
          }
          continue;
        }
        if (H->Op == OP_RMIFNZCV) {
          const auto* Rmif = H->C<IROp_RmifNZCV>();
          if ((Rmif->Mask & RequiredFlags) != 0) {
            return false;
          }
          continue;
        }
        if (H->Op == OP_INVALIDATEFLAGS) {
          const FlagRW RW = ClassifyFlags(H, APFLG);
          if ((RW.Write & RequiredFlags) != 0) {
            return false;
          }
          continue;
        }
        if (H->Op == OP_STOREPF || H->Op == OP_STOREAF || H->Op == OP_STOREAPFLG || H->Op == OP_APFLGFROMCOMPARE) {
          continue;
        }

        const FlagRW RW = ClassifyFlags(H, APFLG);
        if ((RW.Write & RequiredFlags) != 0 || IR::ImplicitFlagClobber(H->Op)) {
          FlagProdNode = Node;
          break;
        }
      }

      if (!FlagProdNode) {
        return false;
      }

      // An explicit CarryInvert between flag producer and unsigned compare indicates ADD carry
      // rather than CMP/SUB borrow; reject all C-dependent conditions in that case.
      if ((RequiredFlags & FLAG_C) && SawCarryInvert) {
        return false;
      }

      const auto* ProdHdr = CurrentIR.GetOp<IROp_Header>(FlagProdNode);
      const OpSize CmpWidth = ProdHdr->Size;
      if (CmpWidth != OpSize::i32Bit && CmpWidth != OpSize::i64Bit) {
        return false;
      }

      // Pattern B1: Flag producer is the IV update itself:
      // - `dec/inc/sub/add reg, imm; jnz L` -> NewIV != 0 (NEQ 0).
      // - `sub reg, +imm; ja/jae L` -> OldIV >u/<=u imm across K iterations iff IV >u/>=u K*imm (UGT/UGE 0).
      // - `sub/dec/add reg, -imm; jg/jge/jns L` -> OldIV >s/>=s imm (or NewIV >=s 0) across K iterations (SGT/SGE 0).
      // - `add/inc reg, +imm; jl/jle/js L` -> OldIV + imm <s/<=s 0 across K iterations (SLT/SLE 0).
      bool MatchedAsIVUpdate = false;
      if (ProdHdr->Op == OP_SUBWITHFLAGS || ProdHdr->Op == OP_ADDWITHFLAGS) {
        for (uint8_t Reg = 0; Reg < NumGuestGPRs; ++Reg) {
          if (GPRWriteCount[Reg] == 1 && PeelNode(GPRStoreVal[Reg], CmpWidth) == FlagProdNode && TryMatchIVForReg(Reg, CmpWidth, IV)) {
            MatchedAsIVUpdate = true;
            if (BackedgeCond == CondClass::NEQ) {
              RelCond = CondClass::NEQ;
            } else if (IV.IsMultiStep) {
              // Intermediate ops in a multi-step chain can overflow differently than a single combined step,
              // so only ZF (NEQ 0) is exact when flags come directly from the final update.
              return false;
            } else if (!IV.IsCountUp) {
              if ((BackedgeCond == CondClass::UGT || BackedgeCond == CondClass::UGE) && IV.IsDirectSubPos) {
                RelCond = BackedgeCond;
              } else if (BackedgeCond == CondClass::SGT || BackedgeCond == CondClass::SGE) {
                RelCond = BackedgeCond;
              } else if (BackedgeCond == CondClass::PL) {
                RelCond = CondClass::SGE;
              } else {
                return false;
              }
            } else {
              if (BackedgeCond == CondClass::SLT || BackedgeCond == CondClass::SLE) {
                RelCond = BackedgeCond;
              } else if (BackedgeCond == CondClass::MI) {
                RelCond = CondClass::SLT;
              } else {
                return false;
              }
            }
            BoundIsConst = true;
            BoundConst = 0;
            break;
          }
        }
      }

      if (!MatchedAsIVUpdate) {
        if (ProdHdr->Op == OP_SUBWITHFLAGS || ProdHdr->Op == OP_SUBNZCV) {
          // Pattern B2: `cmp iv, Bound` (or `test iv, iv` lowered to `SubWithFlags(iv, 0)`) or swapped `cmp Bound, iv`,
          // matching either post-update IV or pre-update IV (e.g. `cmp iv, bound; lea iv, [iv+step]; jb`).
          const OrderedNodeWrapper LHS = ProdHdr->Args[0];
          const OrderedNodeWrapper RHS = ProdHdr->Args[1];
          bool MatchedSub = false;
          for (bool PreUpd : {false, true}) {
            auto MatchIV = [&](OrderedNodeWrapper W, IVMatch& M) {
              return PreUpd ? TryMatchPreUpdateIV(W, CmpWidth, M) : TryMatchPostUpdateIV(W, CmpWidth, M);
            };
            if (MatchIV(LHS, IV) && TryMatchBound(RHS, CmpWidth, IV.Reg, BoundIsConst, BoundConst, BoundReg)) {
              if ((BackedgeCond == CondClass::PL || BackedgeCond == CondClass::MI) && BoundIsConst && BoundConst == 0) {
                // Subtracting 0 sets OF=0, so SF==0 <=> IV >=s 0 and SF==1 <=> IV <s 0.
                RelCond = (BackedgeCond == CondClass::PL) ? CondClass::SGE : CondClass::SLT;
              } else {
                RelCond = BackedgeCond;
              }
              IsPreUpdateCmp = PreUpd;
              MatchedSub = true;
              break;
            }
            if (MatchIV(RHS, IV) && TryMatchBound(LHS, CmpWidth, IV.Reg, BoundIsConst, BoundConst, BoundReg)) {
              RelCond = SwapCompareCond(BackedgeCond);
              IsPreUpdateCmp = PreUpd;
              MatchedSub = true;
              break;
            }
          }
          if (!MatchedSub) {
            return false;
          }
        } else if (ProdHdr->Op == OP_ADDWITHFLAGS || ProdHdr->Op == OP_ADDNZCV) {
          // Pattern B3: `cmp iv, -K` lowered to `AddWithFlags(iv, +K)` (result unused except by
          // dead flag-materialization ops like StorePF/StoreAF/StoreAPFLG, and no CarryInvert).
          if (BackedgeCond == CondClass::MI || BackedgeCond == CondClass::PL) {
            return false;
          }
          if (ProdHdr->Op == OP_ADDWITHFLAGS && FlagProdNode->NumUses != 0) {
            const NodeID ProdID = CurrentIR.GetID(FlagProdNode);
            bool OnlyFlagUses = true;
            for (Ref BodyNode : BodyNodes) {
              const auto* BH = CurrentIR.GetOp<IROp_Header>(BodyNode);
              const uint8_t NumArgs = IR::GetArgs(BH->Op);
              bool UsesProd = false;
              for (uint8_t a = 0; a < NumArgs; ++a) {
                if (!BH->Args[a].IsImmediate() && BH->Args[a].ID() == ProdID) {
                  UsesProd = true;
                  break;
                }
              }
              if (UsesProd && BH->Op != OP_STOREPF && BH->Op != OP_STOREAF && BH->Op != OP_STOREAPFLG) {
                OnlyFlagUses = false;
                break;
              }
            }
            if (!OnlyFlagUses) {
              return false;
            }
          }
          uint64_t K = 0;
          const OrderedNodeWrapper LHS = ProdHdr->Args[0];
          const OrderedNodeWrapper RHS = ProdHdr->Args[1];
          bool MatchedAdd = false;
          for (bool PreUpd : {false, true}) {
            auto MatchIV = [&](OrderedNodeWrapper W, IVMatch& M) {
              return PreUpd ? TryMatchPreUpdateIV(W, CmpWidth, M) : TryMatchPostUpdateIV(W, CmpWidth, M);
            };
            if ((TryGetConstant(CurrentIR, RHS, K) && MatchIV(LHS, IV)) || (TryGetConstant(CurrentIR, LHS, K) && MatchIV(RHS, IV))) {
              IsPreUpdateCmp = PreUpd;
              MatchedAdd = true;
              break;
            }
          }
          if (!MatchedAdd) {
            return false;
          }
          const uint64_t MaskedK = MaskToWidth(K, CmpWidth);
          const uint64_t SignBit = (CmpWidth == OpSize::i32Bit) ? (1ULL << 31) : (1ULL << 63);
          // Negating 0 or INT_MIN does not preserve all compare flags identically.
          if (MaskedK == 0 || MaskedK == SignBit) {
            return false;
          }
          RelCond = BackedgeCond;
          BoundIsConst = true;
          BoundConst = MaskToWidth(0ULL - MaskedK, CmpWidth);
        } else if (ProdHdr->Op == OP_ANDWITHFLAGS || ProdHdr->Op == OP_TESTNZ || ProdHdr->Op == OP_TESTZ) {
          // Pattern B4: `test iv, iv` / `test iv, -1` -> jnz/jg/jge/jl/jle/jns/js L
          // (TestZ only defines ZF, so restrict OP_TESTZ to NEQ).
          if (ProdHdr->Op == OP_TESTZ) {
            if (BackedgeCond != CondClass::NEQ) {
              return false;
            }
          } else if (BackedgeCond != CondClass::NEQ && BackedgeCond != CondClass::SGT && BackedgeCond != CondClass::SGE &&
                     BackedgeCond != CondClass::SLT && BackedgeCond != CondClass::SLE && BackedgeCond != CondClass::PL &&
                     BackedgeCond != CondClass::MI) {
            return false;
          }
          const OrderedNodeWrapper LHS = ProdHdr->Args[0];
          const OrderedNodeWrapper RHS = ProdHdr->Args[1];
          const uint64_t AllOnes = MaskToWidth(~0ULL, CmpWidth);
          uint64_t ConstVal = 0;
          const bool RHSIsAllOnes = TryGetConstant(CurrentIR, RHS, ConstVal) && MaskToWidth(ConstVal, CmpWidth) == AllOnes;
          const bool LHSIsAllOnes = !RHSIsAllOnes && TryGetConstant(CurrentIR, LHS, ConstVal) && MaskToWidth(ConstVal, CmpWidth) == AllOnes;
          IVMatch IV2 {};
          if ((TryMatchPostUpdateIV(LHS, CmpWidth, IV) && (RHSIsAllOnes || (TryMatchPostUpdateIV(RHS, CmpWidth, IV2) && IV.Reg == IV2.Reg))) ||
              (LHSIsAllOnes && TryMatchPostUpdateIV(RHS, CmpWidth, IV))) {
            IsPreUpdateCmp = false;
          } else if ((TryMatchPreUpdateIV(LHS, CmpWidth, IV) && (RHSIsAllOnes || (TryMatchPreUpdateIV(RHS, CmpWidth, IV2) && IV.Reg == IV2.Reg))) ||
                     (LHSIsAllOnes && TryMatchPreUpdateIV(RHS, CmpWidth, IV))) {
            IsPreUpdateCmp = true;
          } else {
            return false;
          }
          if (BackedgeCond == CondClass::PL) {
            RelCond = CondClass::SGE;
          } else if (BackedgeCond == CondClass::MI) {
            RelCond = CondClass::SLT;
          } else {
            RelCond = BackedgeCond;
          }
          BoundIsConst = true;
          BoundConst = 0;
        } else {
          return false;
        }
      }
    }

    // Validate direction and step constraints.
    if (RelCond == CondClass::NEQ) {
      // Dist >u UnrollFactor * Step is exact for any 1 <= Step <= MaxStep (since UnrollFactor * Step < 2^32):
      // none of IV +/- j*Step for 1 <= j <= UnrollFactor can equal Bound mod 2^W.
    } else if (RelCond == CondClass::ULT || RelCond == CondClass::ULE || RelCond == CondClass::SLT || RelCond == CondClass::SLE) {
      if (!IV.IsCountUp) {
        return false;
      }
    } else if (RelCond == CondClass::UGT || RelCond == CondClass::UGE || RelCond == CondClass::SGT || RelCond == CondClass::SGE) {
      if (IV.IsCountUp) {
        return false;
      }
    } else {
      return false;
    }

    OpSize IVLoadSize = OpSize::iInvalid;
    if (!ResolveGPRLoadSize(IV.Reg, IV.Width, IVLoadSize)) {
      return false;
    }
    OpSize BoundLoadSize = IVLoadSize;
    if (!BoundIsConst && !ResolveGPRLoadSize(BoundReg, IV.Width, BoundLoadSize)) {
      return false;
    }

    uint32_t SelectedFactor = IsTinyBody ? 4U : 2U;

    Out = {
      .LoopBlockNode = LoopBlockNode,
      .CondJumpNode = CondJumpNode,
      .GuestEntryOffset = BlockOp->GuestEntryOffset,
      .UnrollFactor = SelectedFactor,
      .Width = IV.Width,
      .IVLoadSize = IVLoadSize,
      .BoundLoadSize = BoundLoadSize,
      .IVReg = IV.Reg,
      .IsCountUp = IV.IsCountUp,
      .IsPreUpdateCmp = IsPreUpdateCmp,
      .Step = IV.Step,
      .RelCond = RelCond,
      .BoundIsConst = BoundIsConst,
      .BoundConst = BoundConst,
      .BoundReg = BoundReg,
    };

    if (Out.BoundIsConst && Out.RelCond != CondClass::NEQ) {
      if (SelectedFactor == 4U) {
        if (!ComputeConstantRelationalLimit(Out, 4U)) {
          // Tiny constant-bound loop doesn't have enough range for 4 * Step (e.g. Bound = 3, Step = 1):
          // fall back cleanly to 2x.
          SelectedFactor = 2U;
          if (!ComputeConstantRelationalLimit(Out, 2U)) {
            return false;
          }
        }
      } else {
        if (!ComputeConstantRelationalLimit(Out, 2U)) {
          return false;
        }
        if (!IsMediumUnroll2Body && !Out.UseAddNZCVForNegLimit && !ARMEmitter::IsImmAddSub(MaskToWidth(Out.ConstLimit, Out.Width))) {
          return false;
        }
      }
    } else if (Out.BoundIsConst && Out.RelCond == CondClass::NEQ && Out.BoundConst != 0) {
      ComputeConstantNEQLimit(Out, SelectedFactor);
    }

    Out.UnrollFactor = SelectedFactor;

    // Fault-free unrolled linear IV folding & parallel fan-out:
    // When the loop body contains zero faulting ops, mid-loop guest RIP/register reconstruction
    // on synchronous traps cannot fire, so linear IVs whose update flags are dead inside Unrolled
    // can fold K sequential updates into a single final `R +/- K*Step` (and emit parallel
    // `R_j = R_0 +/- j*Step` from the unmodified SRA register if read by live body ops).
    if (!BodyHasCanFault && BodyNodes.size() <= MaxFoldableBodyNodes) {
      if (++CurrentNeededGen == 0) {
        std::fill(NeededGen.begin(), NeededGen.end(), 0);
        CurrentNeededGen = 1;
      }

      std::array<uint64_t, 2> DeadMask {};
      std::array<unsigned, MaxFoldableBodyNodes> FlagsLiveAfter {};
      auto SetDeadBit = [&](size_t Idx) {
        DeadMask[Idx >> 6] |= (1ULL << (Idx & 63));
      };
      auto IsDeadBit = [&](size_t Idx) {
        return (DeadMask[Idx >> 6] & (1ULL << (Idx & 63))) != 0;
      };

      unsigned Live = LoopLiveInConservative & ~GuardClobberFlags;
      for (size_t Idx = BodyNodes.size(); Idx-- > 0;) {
        Ref Node = BodyNodes[Idx];
        const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
        const FlagRW RW = ClassifyFlags(H, APFLG);
        FlagsLiveAfter[Idx] = Live;

        const uint32_t NodeIDVal = CurrentIR.GetID(Node).Value;
        bool IsLive = true;
        if (IsPureFlagWriter(H->Op)) {
          IsLive = (Live & RW.Write) != 0;
        } else if (IsDeadEliminableFlagValueOp(H->Op) || (IR::GetHasDest(H->Op) && !IR::HasSideEffects(H->Op) && !IR::KeepUnused_[H->Op] &&
                                                          H->Op != OP_INLINECONSTANT && H->Op != OP_INLINEENTRYPOINTOFFSET && RW.Write == 0)) {
          IsLive = (NodeIDVal < SSACount && NeededGen[NodeIDVal] == CurrentNeededGen);
        } else if (H->Op == OP_ADDWITHFLAGS || H->Op == OP_SUBWITHFLAGS || H->Op == OP_ANDWITHFLAGS) {
          IsLive = ((Live & RW.Write) != 0) || (NodeIDVal < SSACount && NeededGen[NodeIDVal] == CurrentNeededGen);
        }

        if (!IsLive) {
          SetDeadBit(Idx);
          continue;
        }

        const uint8_t NumArgs = IR::GetArgs(H->Op);
        for (uint8_t a = 0; a < NumArgs; ++a) {
          const OrderedNodeWrapper Arg = H->Args[a];
          if (!Arg.IsImmediate() && Arg.ID().IsValid()) {
            const uint32_t ArgID = Arg.ID().Value;
            if (ArgID < SSACount) {
              NeededGen[ArgID] = CurrentNeededGen;
            }
          }
        }
        Live = (Live & ~RW.Write) | RW.Read;
      }

      for (uint8_t Reg = 0; Reg < NumGuestGPRs; ++Reg) {
        // A split update may have one intermediate register write. The
        // final update must consume it directly, and nothing else may
        // observe the intermediate register value.
        const bool Split = GPRWriteCount[Reg] == 2 && GPRStoreSize[Reg] == GPRLastStoreSize[Reg];
        if (GPRWriteCount[Reg] != 1 && !Split) {
          continue;
        }
        IVMatch RegIV {};
        if (!TryMatchIVForReg(Reg, OpSize::iInvalid, RegIV)) {
          continue;
        }

        // Verify the store value is directly UpdateNode or a single Bfe32/Copy wrapper around it.
        const OrderedNodeWrapper StoreValW = GPRLastStoreVal[Reg];
        if (StoreValW.IsImmediate() || !StoreValW.ID().IsValid()) {
          continue;
        }
        Ref StoreValNode = CurrentIR.GetNode(StoreValW);
        Ref WrapNode = nullptr;
        OpSize EffectiveUpdWidth = RegIV.Width;
        if (StoreValNode != RegIV.UpdateNode) {
          const auto* WrapHdr = CurrentIR.GetOp<IROp_Header>(StoreValNode);
          if (WrapHdr->Op == OP_BFE) {
            const auto* Bfe = WrapHdr->C<IROp_Bfe>();
            if (Bfe->Width == 32 && Bfe->lsb == 0 && !Bfe->Src.IsImmediate() && Bfe->Src.ID().IsValid() &&
                CurrentIR.GetNode(Bfe->Src) == RegIV.UpdateNode) {
              WrapNode = StoreValNode;
              EffectiveUpdWidth = OpSize::i32Bit;
            } else {
              continue;
            }
          } else if (WrapHdr->Op == OP_COPY && !WrapHdr->Args[0].IsImmediate() && WrapHdr->Args[0].ID().IsValid() &&
                     CurrentIR.GetNode(WrapHdr->Args[0]) == RegIV.UpdateNode) {
            WrapNode = StoreValNode;
          } else {
            continue;
          }
        }

        // Require either a single-write linear chain proved by TryMatchIVForReg, or for a split
        // two-write update, a final update directly consuming the first write.
        const auto* UpdHdr = CurrentIR.GetOp<IROp_Header>(RegIV.UpdateNode);
        const bool IsShiftUpd = (UpdHdr->Op == OP_ADDSHIFT || UpdHdr->Op == OP_SUBSHIFT);
        if (!IsShiftUpd && UpdHdr->Op != OP_ADD && UpdHdr->Op != OP_ADDWITHFLAGS && UpdHdr->Op != OP_SUB && UpdHdr->Op != OP_SUBWITHFLAGS) {
          continue;
        }
        OpSize FoldLoadSize = OpSize::iInvalid;
        if (!ResolveGPRLoadSize(Reg, EffectiveUpdWidth, FoldLoadSize)) {
          continue;
        }
        if (Split) {
          uint64_t DummyC = 0;
          OrderedNodeWrapper RawBaseW = (IsShiftUpd || TryGetConstant(CurrentIR, UpdHdr->Args[1], DummyC)) ? UpdHdr->Args[0] : UpdHdr->Args[1];
          if (RawBaseW.IsImmediate() || !RawBaseW.ID().IsValid()) {
            continue;
          }
          const NodeOrigin RawBaseOrig = GetOrigin(CurrentIR.GetNode(RawBaseW));
          if (RawBaseOrig.Reg != Reg || RawBaseOrig.Kind != NodeOriginKind::PostUpdateGPR || RawBaseOrig.WriteGen != 1) {
            continue;
          }
        }

        // Locate UpdateNode and ensure its flags are completely dead in Unrolled.
        size_t UpdIdx = BodyNodes.size();
        for (size_t Idx = 0; Idx < BodyNodes.size(); ++Idx) {
          if (BodyNodes[Idx] == RegIV.UpdateNode) {
            UpdIdx = Idx;
            break;
          }
        }
        if (UpdIdx == BodyNodes.size()) {
          continue;
        }
        const FlagRW UpdRW = ClassifyFlags(UpdHdr, APFLG);
        if ((FlagsLiveAfter[UpdIdx] & UpdRW.Write) != 0) {
          continue;
        }

        // Check all live body ops except the final update, wrapper and stores for uses of Reg.
        // Skip post-update reads: fanning out `Base + 1..K` for post-update ALU uses saves zero
        // instructions over in-place `add R, R, #Step` while adding a live dynamic GPR and fan-out.
        bool UnsafeUse = false;
        bool ReadByBody = false;
        for (size_t Idx = 0; Idx < BodyNodes.size(); ++Idx) {
          if (IsDeadBit(Idx)) {
            continue;
          }
          Ref Node = BodyNodes[Idx];
          const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
          if (Node == RegIV.UpdateNode || Node == WrapNode) {
            continue;
          }
          if (H->Op == OP_STOREREGISTER && Node->Reg == GPRStoreNode[Reg]->Reg) {
            // StoreRegister can itself define an SSA value. Removing either
            // write would leave a direct user without its producer.
            if (Node->GetUses() != 0) {
              UnsafeUse = true;
              break;
            }
            continue;
          }
          const uint8_t NumArgs = IR::GetArgs(H->Op);
          for (uint8_t a = 0; a < NumArgs; ++a) {
            const OrderedNodeWrapper Arg = H->Args[a];
            if (Arg.IsImmediate() || !Arg.ID().IsValid()) {
              continue;
            }
            Ref ArgNode = CurrentIR.GetNode(Arg);
            if (ArgNode == RegIV.UpdateNode || (WrapNode && ArgNode == WrapNode)) {
              UnsafeUse = true;
              break;
            }
            const NodeOrigin ArgOrig = GetOrigin(ArgNode);
            if (ArgOrig.Reg == Reg) {
              if (ArgOrig.Kind == NodeOriginKind::PostUpdateGPR) {
                UnsafeUse = true;
                break;
              }
              if (ArgOrig.Kind == NodeOriginKind::PreUpdateGPR) {
                ReadByBody = true;
              }
            }
          }
          if (UnsafeUse) {
            break;
          }
        }
        if (UnsafeUse) {
          continue;
        }

        // Require immediate add/sub encoding for every emitted offset so instruction count never increases.
        bool AllImmsFit = ARMEmitter::IsImmAddSub(RegIV.Step * static_cast<uint64_t>(SelectedFactor));
        if (AllImmsFit && ReadByBody) {
          for (uint32_t j = 1; j < SelectedFactor; ++j) {
            if (!ARMEmitter::IsImmAddSub(RegIV.Step * static_cast<uint64_t>(j))) {
              AllImmsFit = false;
              break;
            }
          }
        }
        if (!AllImmsFit) {
          continue;
        }

        Out.FoldedIVs[Reg] = {
          .Active = true,
          .ReadByBody = ReadByBody,
          .IsCountUp = RegIV.IsCountUp,
          .UpdWidth = EffectiveUpdWidth,
          .LoadSize = FoldLoadSize,
          .StoreSize = CurrentIR.GetOp<IROp_Header>(GPRStoreNode[Reg])->Size,
          .StoreRegRaw = GPRStoreNode[Reg]->Reg,
          .Step = RegIV.Step,
          .UpdateNode = RegIV.UpdateNode,
          .WrapNode = WrapNode,
        };
        Out.AnyFoldedIV = true;
      }

      if (Out.AnyFoldedIV) {
        // Re-run dead pure op cleanup treating folded IV Update/Wrap/Store ops as skipped so no
        // orphaned Bfe/Copy/Constant/LoadRegister producers remain inside Unrolled.
        if (++CurrentNeededGen == 0) {
          std::fill(NeededGen.begin(), NeededGen.end(), 0);
          CurrentNeededGen = 1;
        }
        std::array<uint64_t, 2> CleanDeadMask {};
        auto SetCleanDead = [&](size_t Idx) {
          CleanDeadMask[Idx >> 6] |= (1ULL << (Idx & 63));
        };
        auto IsFoldedSkipped = [&](Ref Node) -> bool {
          if (CurrentIR.GetOp<IROp_Header>(Node)->Op == OP_STOREREGISTER) {
            const PhysicalRegister Dest(Node);
            return Dest.AsRegClass() == RegClass::GPRFixed && Dest.Reg < NumGuestGPRs && Out.FoldedIVs[Dest.Reg].Active;
          }
          for (uint8_t Reg = 0; Reg < NumGuestGPRs; ++Reg) {
            const auto& Info = Out.FoldedIVs[Reg];
            if (Info.Active && (Node == Info.UpdateNode || Node == Info.WrapNode)) {
              return true;
            }
          }
          return false;
        };

        unsigned CleanLive = LoopLiveInConservative & ~GuardClobberFlags;
        for (size_t Idx = BodyNodes.size(); Idx-- > 0;) {
          Ref Node = BodyNodes[Idx];
          if (IsDeadBit(Idx) || IsFoldedSkipped(Node)) {
            SetCleanDead(Idx);
            continue;
          }
          const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
          const FlagRW RW = ClassifyFlags(H, APFLG);
          const uint32_t NodeIDVal = CurrentIR.GetID(Node).Value;
          bool IsLive = true;
          if (IsPureFlagWriter(H->Op)) {
            IsLive = (CleanLive & RW.Write) != 0;
          } else if (IsDeadEliminableFlagValueOp(H->Op) || (IR::GetHasDest(H->Op) && !IR::HasSideEffects(H->Op) && !IR::KeepUnused_[H->Op] &&
                                                            H->Op != OP_INLINECONSTANT && H->Op != OP_INLINEENTRYPOINTOFFSET && RW.Write == 0)) {
            IsLive = (NodeIDVal < SSACount && NeededGen[NodeIDVal] == CurrentNeededGen);
          } else if (H->Op == OP_ADDWITHFLAGS || H->Op == OP_SUBWITHFLAGS || H->Op == OP_ANDWITHFLAGS) {
            IsLive = ((CleanLive & RW.Write) != 0) || (NodeIDVal < SSACount && NeededGen[NodeIDVal] == CurrentNeededGen);
          }
          if (!IsLive) {
            SetCleanDead(Idx);
            continue;
          }
          const uint8_t NumArgs = IR::GetArgs(H->Op);
          for (uint8_t a = 0; a < NumArgs; ++a) {
            const OrderedNodeWrapper Arg = H->Args[a];
            if (!Arg.IsImmediate() && Arg.ID().IsValid()) {
              const uint32_t ArgID = Arg.ID().Value;
              if (ArgID < SSACount) {
                NeededGen[ArgID] = CurrentNeededGen;
              }
            }
          }
          CleanLive = (CleanLive & ~RW.Write) | RW.Read;
        }
        Out.DeadInUnrolledMask = CleanDeadMask;
        // Preserve RFCE's cross-block PF/AF kill visibility for Unrolled when dead PF/AF stores were
        // stripped: InvalidateFlags is a JIT NoOp and RFCE eliminates it while propagating the kill
        // backward into Preheader/Guard (avoiding live-in fixed-point retention on Unrolled's self-edge).
        if (!APFLG) {
          if ((LoopLiveInConservative & FLAG_P) == 0) {
            Out.InvalidateFlagsInUnrolled |= (1ULL << X86State::RFLAG_PF_RAW_LOC);
          }
          if ((LoopLiveInConservative & FLAG_A) == 0) {
            Out.InvalidateFlagsInUnrolled |= (1ULL << X86State::RFLAG_AF_RAW_LOC);
          }
        }
      }
    }

    return true;
  }

  void LoopUnrollPass::EmitSubNZCVConst(IREmitter* IREmit, OpSize Width, Ref LHS, uint64_t ConstVal) const {
    const uint64_t Masked = MaskToWidth(ConstVal, Width);
    Ref RHS = ARMEmitter::IsImmAddSub(Masked) ? IREmit->_InlineConstant(Masked).Node : IREmit->_Constant(Masked).Node;
    LHS->AddUse();
    RHS->AddUse();
    IREmit->_SubNZCV(Width, IREmit->WrapNode(LHS), IREmit->WrapNode(RHS));
  }

  void LoopUnrollPass::EmitAddNZCVConst(IREmitter* IREmit, OpSize Width, Ref LHS, uint64_t ConstVal) const {
    const uint64_t Masked = MaskToWidth(ConstVal, Width);
    Ref RHS = ARMEmitter::IsImmAddSub(Masked) ? IREmit->_InlineConstant(Masked).Node : IREmit->_Constant(Masked).Node;
    LHS->AddUse();
    RHS->AddUse();
    IREmit->_AddNZCV(Width, IREmit->WrapNode(LHS), IREmit->WrapNode(RHS));
  }

  void LoopUnrollPass::EmitCondSubNZCVConst(IREmitter* IREmit, OpSize Width, Ref Diff, uint64_t StepN, CondClass Cond) const {
    // ARM64 `ccmp` immediate encoding only accepts 5-bit [0..31]; keep larger values in a register.
    Ref RHS = (StepN <= 31ULL) ? IREmit->_InlineConstant(StepN).Node : IREmit->_Constant(StepN).Node;
    Diff->AddUse();
    RHS->AddUse();
    IREmit->_CondSubNZCV(Width, IREmit->WrapNode(Diff), IREmit->WrapNode(RHS), Cond, 0);
  }

  Ref LoopUnrollPass::EmitConstMinusVal(IREmitter* IREmit, OpSize Width, uint64_t ConstVal, Ref Val) const {
    const uint64_t Masked = MaskToWidth(ConstVal, Width);
    Ref LHS = (Masked == 0) ? IREmit->_InlineConstant(0).Node : IREmit->_Constant(Masked).Node;
    LHS->AddUse();
    Val->AddUse();
    return IREmit->_Sub(Width, IREmit->WrapNode(LHS), IREmit->WrapNode(Val)).Node;
  }

  Ref LoopUnrollPass::EmitValMinusConst(IREmitter* IREmit, OpSize Width, Ref Val, uint64_t ConstVal) const {
    const uint64_t Masked = MaskToWidth(ConstVal, Width);
    if (Masked == 0) {
      return Val;
    }
    Ref RHS = ARMEmitter::IsImmAddSub(Masked) ? IREmit->_InlineConstant(Masked).Node : IREmit->_Constant(Masked).Node;
    Val->AddUse();
    RHS->AddUse();
    return IREmit->_Sub(Width, IREmit->WrapNode(Val), IREmit->WrapNode(RHS)).Node;
  }

  void LoopUnrollPass::EmitRangeCheck(IREmitter* IREmit, const LoopCandidate& Cand, bool IsGuard, Ref UnrolledNode, Ref EpilogueNode) const {
    // Guard falls through to Unrolled (FalseBlock) and branches to Epilogue (TrueBlock) only for short trips.
    // Unrolled backedge branches to Unrolled (TrueBlock) and falls through to Epilogue (FalseBlock).
    Ref TrueTarget = IsGuard ? EpilogueNode : UnrolledNode;
    Ref FalseTarget = IsGuard ? UnrolledNode : EpilogueNode;
    const uint64_t StepN = Cand.Step * static_cast<uint64_t>(Cand.IsPreUpdateCmp ? (Cand.UnrollFactor - 1U) : Cand.UnrollFactor);

    auto EmitCondJumpNZCV = [&](CondClass BackedgeCond) {
      const CondClass FinalCond = IsGuard ? InvertCond(BackedgeCond) : BackedgeCond;
      IREmit->_CondJump(IREmit->Invalid(), IREmit->Invalid(), TrueTarget, FalseTarget, FinalCond, Cand.Width, true);
    };

    Ref IV = IREmit->_LoadRegister(Cand.IVReg, RegClass::GPR, Cand.IVLoadSize).Node;

    // A non-wrapping strict range is sufficient for !=, including a pre-update
    // compare. Use the same invariant limit as < or > so LICM can remove the
    // distance subtraction from the backedge. Wrapped starts run the original
    // loop. Keep the modular check for strides requiring a materialized limit.
    const bool UseRegisterLimit = !Cand.BoundIsConst && ARMEmitter::IsImmAddSub(StepN);
    const auto RangeCond = Cand.RelCond == CondClass::NEQ && UseRegisterLimit ? (Cand.IsCountUp ? CondClass::ULT : CondClass::UGT) : Cand.RelCond;
    if (RangeCond == CondClass::NEQ) {
      // All GuardClobberFlags are killed before live read, and StepN <= 4 * MaxStep < 2^32.
      if (Cand.BoundIsConst && Cand.BoundConst == 0) {
        if (!Cand.IsCountUp) {
          // Countdown to zero: unsigned IV > StepN guarantees none of the K unrolled compares equal 0.
          EmitSubNZCVConst(IREmit, Cand.Width, IV, StepN);
          EmitCondJumpNZCV(CondClass::UGT);
        } else if (!Cand.IsPreUpdateCmp) {
          // Post-update count-up to zero: unsigned IV + StepN does not carry iff IV is not in [-StepN .. -1],
          // guaranteeing IV + j*Step != 0 for all 1 <= j <= UnrollFactor (including IV == 0 wraparound).
          EmitAddNZCVConst(IREmit, Cand.Width, IV, StepN);
          EmitCondJumpNZCV(CondClass::ULT);
        } else {
          // Pre-update count-up to zero: IV == 0 exits on Iter 1, so check modular distance (0 - IV) > StepN.
          Ref Dist = EmitConstMinusVal(IREmit, Cand.Width, 0, IV);
          EmitSubNZCVConst(IREmit, Cand.Width, Dist, StepN);
          EmitCondJumpNZCV(CondClass::UGT);
        }
        return;
      }

      if (Cand.UseConstNEQLimit) {
        // Direct unsigned limit check: IV <u (Bound - StepN) for count-up, IV >u (Bound + StepN)
        // for count-down. Eliminates materializing Bound and computing (Bound - IV) per backedge;
        // wraparound starts safely route to Epilogue.
        if (Cand.UseAddNZCVForNegLimit) {
          EmitAddNZCVConst(IREmit, Cand.Width, IV, Cand.ConstLimitNeg);
        } else {
          EmitSubNZCVConst(IREmit, Cand.Width, IV, Cand.ConstLimit);
        }
        EmitCondJumpNZCV(Cand.IsCountUp ? CondClass::ULT : CondClass::UGT);
        return;
      }

      // Modular distance Dist = (Bound - IV) for count-up, or (IV - Bound) for count-down.
      // Unsigned Dist > StepN guarantees none of the K unrolled compares equal Bound (mod 2^W).
      Ref Dist = nullptr;
      if (Cand.IsCountUp) {
        if (Cand.BoundIsConst) {
          Dist = EmitConstMinusVal(IREmit, Cand.Width, Cand.BoundConst, IV);
        } else {
          Ref Bound = IREmit->_LoadRegister(Cand.BoundReg, RegClass::GPR, Cand.BoundLoadSize).Node;
          Bound->AddUse();
          IV->AddUse();
          Dist = IREmit->_Sub(Cand.Width, IREmit->WrapNode(Bound), IREmit->WrapNode(IV)).Node;
        }
      } else {
        if (Cand.BoundIsConst) {
          Dist = EmitValMinusConst(IREmit, Cand.Width, IV, Cand.BoundConst);
        } else {
          Ref Bound = IREmit->_LoadRegister(Cand.BoundReg, RegClass::GPR, Cand.BoundLoadSize).Node;
          IV->AddUse();
          Bound->AddUse();
          Dist = IREmit->_Sub(Cand.Width, IREmit->WrapNode(IV), IREmit->WrapNode(Bound)).Node;
        }
      }

      EmitSubNZCVConst(IREmit, Cand.Width, Dist, StepN);
      EmitCondJumpNZCV(CondClass::UGT);
      return;
    }

    // Relational count-up or count-down check.
    if (Cand.BoundIsConst) {
      if (Cand.UseAddNZCVForNegLimit) {
        EmitAddNZCVConst(IREmit, Cand.Width, IV, Cand.ConstLimitNeg);
      } else {
        EmitSubNZCVConst(IREmit, Cand.Width, IV, Cand.ConstLimit);
      }
      EmitCondJumpNZCV(Cand.RelCond);
      return;
    }

    // Register bound:
    // - Guard strictly dominates Unrolled and proves Hi - Lo {>|>=} StepN with zero wraparound,
    //   which also guarantees Limit = Bound -/+ StepN cannot underflow/overflow in Cand.Width.
    // - Inside Unrolled (!IsGuard), emit pure `Limit = Bound -/+ StepN; SubNZCV(IV, Limit); b.cc`
    //   so LoopInvariantHoist hoists Limit into Unrolled's fallthrough preheader and turns the hot
    //   backedge into a 2-instruction macro-fused `cmp + b.cc` (zero serial `subs -> ccmp`).
    Ref Bound = IREmit->_LoadRegister(Cand.BoundReg, RegClass::GPR, Cand.BoundLoadSize).Node;
    if (!IsGuard) {
      Ref StepNode = ARMEmitter::IsImmAddSub(StepN) ? IREmit->_InlineConstant(StepN).Node : IREmit->_Constant(StepN).Node;
      Bound->AddUse();
      StepNode->AddUse();
      Ref Limit = Cand.IsCountUp ? IREmit->_Sub(Cand.Width, IREmit->WrapNode(Bound), IREmit->WrapNode(StepNode)).Node :
                                   IREmit->_Add(Cand.Width, IREmit->WrapNode(Bound), IREmit->WrapNode(StepNode)).Node;
      IV->AddUse();
      Limit->AddUse();
      IREmit->_SubNZCV(Cand.Width, IREmit->WrapNode(IV), IREmit->WrapNode(Limit));
      EmitCondJumpNZCV(RangeCond);
      return;
    }

    const bool IsSigned =
      (RangeCond == CondClass::SLT || RangeCond == CondClass::SLE || RangeCond == CondClass::SGT || RangeCond == CondClass::SGE);
    const bool IsStrict =
      (RangeCond == CondClass::ULT || RangeCond == CondClass::SLT || RangeCond == CondClass::UGT || RangeCond == CondClass::SGT);

    // CCMP has only a 5-bit immediate. Compute the adjusted limit with
    // SUBS/ADDS instead, and compare registers only if the adjustment fits.
    // Order the operands so the false flags always fail the range check.
    if (UseRegisterLimit && (StepN > 31 || Cand.RelCond == CondClass::NEQ)) {
      Ref StepNode = IREmit->_InlineConstant(StepN);
      Ref Limit =
        Cand.IsCountUp ? IREmit->_SubWithFlags(Cand.Width, Bound, StepNode).Node : IREmit->_AddWithFlags(Cand.Width, Bound, StepNode).Node;
      const auto NoWrap = IsSigned ? CondClass::VC : (Cand.IsCountUp ? CondClass::UGE : CondClass::ULT);
      const auto Strict = IsSigned ? CondClass::SGT : CondClass::UGT;
      const auto Inclusive = IsSigned ? CondClass::SGE : CondClass::UGE;
      IREmit->_CondSubNZCV(Cand.Width, Cand.IsCountUp ? Limit : IV, Cand.IsCountUp ? IV : Limit, NoWrap, IsSigned ? FLAG_N : 0);
      EmitCondJumpNZCV(IsStrict ? Strict : Inclusive);
      return;
    }

    Ref Hi = Cand.IsCountUp ? Bound : IV;
    Ref Lo = Cand.IsCountUp ? IV : Bound;
    Hi->AddUse();
    Lo->AddUse();
    Ref Diff = IREmit->_SubWithFlags(Cand.Width, IREmit->WrapNode(Hi), IREmit->WrapNode(Lo)).Node;

    EmitCondSubNZCVConst(IREmit, Cand.Width, Diff, StepN, IsSigned ? CondClass::SGE : CondClass::UGE);
    EmitCondJumpNZCV(IsStrict ? CondClass::UGT : CondClass::UGE);
  }

  void LoopUnrollPass::TransformLoop(IREmitter* IREmit, const LoopCandidate& Cand) {
    auto CurrentIR = IREmit->ViewIR();

    // Find the block immediately preceding LoopBlockNode in block layout order and all in-fragment
    // Jump/CondJump predecessors (excluding LoopBlockNode itself).
    Ref PrevBlockNode = nullptr;
    ExternalPreds.clear();
    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      if (BlockNode == Cand.LoopBlockNode) {
        continue;
      }
      const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
      if (BlockNode->Header.Next.ID() == CurrentIR.GetID(Cand.LoopBlockNode)) {
        PrevBlockNode = BlockNode;
      }
      if (BlockOp->Last == BlockOp->Begin) {
        continue;
      }
      auto LastIt = CurrentIR.at(BlockOp->Last);
      --LastIt;
      auto [TermNode, TermHeader] = LastIt();
      if (TermHeader->Op == OP_JUMP) {
        if (CurrentIR.GetNode(TermHeader->C<IROp_Jump>()->TargetBlock) == Cand.LoopBlockNode) {
          ExternalPreds.push_back(TermNode);
        }
      } else if (TermHeader->Op == OP_CONDJUMP) {
        const auto* CJ = TermHeader->C<IROp_CondJump>();
        if (CurrentIR.GetNode(CJ->TrueBlock) == Cand.LoopBlockNode || CurrentIR.GetNode(CJ->FalseBlock) == Cand.LoopBlockNode) {
          ExternalPreds.push_back(TermNode);
        }
      } else if (TermHeader->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = TermHeader->C<IROp_SwitchJump>();
        bool HitsLoop = (!SwitchOp->FallbackBlock.IsInvalid() && CurrentIR.GetNode(SwitchOp->FallbackBlock) == Cand.LoopBlockNode);
        if (!HitsLoop) {
          for (const auto Target : CurrentIR.GetSwitchJumpTargets(SwitchOp)) {
            if (!Target.IsInvalid() && CurrentIR.GetNode(Target) == Cand.LoopBlockNode) {
              HitsLoop = true;
              break;
            }
          }
        }
        if (HitsLoop) {
          ExternalPreds.push_back(TermNode);
        }
      }
    }

    if (!PrevBlockNode || ExternalPreds.empty()) {
      return;
    }

    // Snapshot the body ops and pinned FPR metadata of LoopBlockNode before creating new blocks/nodes.
    const auto* LoopBlockOp = CurrentIR.GetOp<IROp_CodeBlock>(Cand.LoopBlockNode);
    const uint8_t LoopNumPinnedFPRs = LoopBlockOp->NumPinnedFPRs;
    const uint64_t LoopPinnedFPRSlots = LoopBlockOp->PinnedFPRSlots;
    BodyNodes.clear();
    {
      auto It = CurrentIR.at(LoopBlockOp->Begin);
      ++It; // Skip BeginBlock.
      const auto EndIt = CurrentIR.at(Cand.CondJumpNode);
      for (; It != EndIt; ++It) {
        BodyNodes.push_back(It().Node);
      }
    }

    const uint32_t InitialSSACount = CurrentIR.GetSSACount();
    if (Remap.size() < InitialSSACount) {
      Remap.resize(InitialSSACount, nullptr);
      RemapGen.resize(InitialSSACount, 0);
    }

    // Create Guard and Unrolled with EntryPoint = false and GuestEntryOffset = L->GuestEntryOffset.
    // Inherit NumPinnedFPRs / PinnedFPRSlots so RA and LoopInvariantHoist preserve any outer-loop
    // pinned FPRs (e.g. from x87StackOptimizationPass) across Guard, Unrolled, and Epilogue.
    // Layout: PrevBlock -> Guard -> Unrolled -> L (Epilogue) -> Exit.
    auto Guard = IREmit->CreateCodeNode(/*EntryPoint=*/false, Cand.GuestEntryOffset);
    Guard.first->NumPinnedFPRs = LoopNumPinnedFPRs;
    Guard.first->PinnedFPRSlots = LoopPinnedFPRSlots;
    auto Unrolled = IREmit->CreateCodeNode(/*EntryPoint=*/false, Cand.GuestEntryOffset);
    Unrolled.first->NumPinnedFPRs = LoopNumPinnedFPRs;
    Unrolled.first->PinnedFPRSlots = LoopPinnedFPRSlots;
    IREmit->LinkCodeBlocks(PrevBlockNode, Guard.Node);
    IREmit->LinkCodeBlocks(Guard.Node, Unrolled.Node);

    // Redirect all external in-fragment predecessors of L to Guard.
    // Keep any ExitFunction CallReturnBlock pointing to L intact.
    for (Ref TermNode : ExternalPreds) {
      auto* TermHeader = CurrentIR.GetOp<IROp_Header>(TermNode);
      if (TermHeader->Op == OP_JUMP) {
        auto* JumpOp = TermHeader->CW<IROp_Jump>();
        if (CurrentIR.GetNode(JumpOp->TargetBlock) == Cand.LoopBlockNode) {
          IREmit->SetJumpTarget(JumpOp, Guard.Node);
        }
      } else if (TermHeader->Op == OP_CONDJUMP) {
        auto* CondOp = TermHeader->CW<IROp_CondJump>();
        if (CurrentIR.GetNode(CondOp->TrueBlock) == Cand.LoopBlockNode) {
          IREmit->SetTrueJumpTarget(CondOp, Guard.Node);
        }
        if (CurrentIR.GetNode(CondOp->FalseBlock) == Cand.LoopBlockNode) {
          IREmit->SetFalseJumpTarget(CondOp, Guard.Node);
        }
      } else if (TermHeader->Op == OP_SWITCHJUMP) {
        auto* SwitchOp = TermHeader->CW<IROp_SwitchJump>();
        const auto Targets = CurrentIR.GetSwitchJumpTargets(SwitchOp);
        for (uint16_t i = 0; i < SwitchOp->Count; ++i) {
          if (!Targets[i].IsInvalid() && CurrentIR.GetNode(Targets[i]) == Cand.LoopBlockNode) {
            IREmit->SetSwitchJumpTarget(SwitchOp, i, Guard.Node);
          }
        }
        if (!SwitchOp->FallbackBlock.IsInvalid() && CurrentIR.GetNode(SwitchOp->FallbackBlock) == Cand.LoopBlockNode) {
          IREmit->SetSwitchJumpFallbackTarget(SwitchOp, Guard.Node);
        }
      }
    }

    // Populate Guard: mark guest RIP at loop header, check range, fall through to Unrolled.
    IREmit->SetCurrentCodeBlock(Guard.Node);
    IREmit->SetWriteCursor(CurrentIR.GetNode(Guard.first->Begin));
    IREmit->_GuestOpcode(Cand.GuestEntryOffset);
    EmitRangeCheck(IREmit, Cand, /*IsGuard=*/true, Unrolled.Node, Cand.LoopBlockNode);

    // Populate Unrolled: clone loop body UnrollFactor times preserving every GuestOpcode,
    // StoreRegister, and LoadMem/StoreMem in exact guest order (and folding linear IV updates
    // into parallel fan-out + single final update when the body has zero faulting ops), then
    // emit backedge check.
    IREmit->SetCurrentCodeBlock(Unrolled.Node);
    IREmit->SetWriteCursor(CurrentIR.GetNode(Unrolled.first->Begin));

    constexpr uint32_t MaxFoldedUnroll = 4;
    std::array<std::array<Ref, MaxFoldedUnroll + 1>, NumGuestGPRs> FoldedOffsetIV {};
    if (Cand.AnyFoldedIV) {
      for (uint8_t Reg = 0; Reg < NumGuestGPRs; ++Reg) {
        if (Cand.FoldedIVs[Reg].Active && Cand.FoldedIVs[Reg].ReadByBody) {
          FoldedOffsetIV[Reg][0] = IREmit->_LoadRegister(Reg, RegClass::GPR, Cand.FoldedIVs[Reg].LoadSize).Node;
        }
      }
    }

    auto GetFoldedOffsetIV = [&](uint8_t Reg, uint32_t StepMult) -> Ref {
      if (FoldedOffsetIV[Reg][StepMult]) {
        return FoldedOffsetIV[Reg][StepMult];
      }
      const auto& Info = Cand.FoldedIVs[Reg];
      if (StepMult == 0) {
        FoldedOffsetIV[Reg][0] = IREmit->_LoadRegister(Reg, RegClass::GPR, Info.LoadSize).Node;
        return FoldedOffsetIV[Reg][0];
      }
      if (!FoldedOffsetIV[Reg][0]) {
        FoldedOffsetIV[Reg][0] = IREmit->_LoadRegister(Reg, RegClass::GPR, Info.LoadSize).Node;
      }
      Ref BaseR = FoldedOffsetIV[Reg][0];
      const uint64_t Delta = Info.Step * static_cast<uint64_t>(StepMult);
      Ref StepNode = ARMEmitter::IsImmAddSub(Delta) ? IREmit->_InlineConstant(Delta).Node : IREmit->_Constant(Delta).Node;
      BaseR->AddUse();
      StepNode->AddUse();
      FoldedOffsetIV[Reg][StepMult] = Info.IsCountUp ? IREmit->_Add(Info.UpdWidth, IREmit->WrapNode(BaseR), IREmit->WrapNode(StepNode)).Node :
                                                       IREmit->_Sub(Info.UpdWidth, IREmit->WrapNode(BaseR), IREmit->WrapNode(StepNode)).Node;
      return FoldedOffsetIV[Reg][StepMult];
    };

    for (uint32_t Iter = 0; Iter < Cand.UnrollFactor; ++Iter) {
      if (++CurrentRemapGen == 0) {
        std::fill(RemapGen.begin(), RemapGen.end(), 0);
        CurrentRemapGen = 1;
      }

      for (size_t Idx = 0; Idx < BodyNodes.size(); ++Idx) {
        if (Cand.AnyFoldedIV && ((Cand.DeadInUnrolledMask[Idx >> 6] & (1ULL << (Idx & 63))) != 0)) {
          continue;
        }
        Ref OldNode = BodyNodes[Idx];

        const auto* OldOp = CurrentIR.GetOp<IROp_Header>(OldNode);
        if (Cand.AnyFoldedIV && OldOp->Op == OP_LOADREGISTER) {
          const auto* Load = OldOp->C<IROp_LoadRegister>();
          if (Load->Class == RegClass::GPR && Load->Reg < NumGuestGPRs && Cand.FoldedIVs[Load->Reg].Active) {
            const auto& Info = Cand.FoldedIVs[Load->Reg];
            if (!Info.ReadByBody) {
              continue;
            }
            Ref MappedVal = GetFoldedOffsetIV(Load->Reg, Iter);
            const uint32_t OldID = CurrentIR.GetID(OldNode).Value;
            Remap[OldID] = MappedVal;
            RemapGen[OldID] = CurrentRemapGen;
            continue;
          }
        }

        const size_t OpBytes = FEXCore::IR::GetSize(OldOp->Op);
        auto NewPair = IREmit->AllocateRawOp(OpBytes);
        std::memcpy(NewPair.first, OldOp, OpBytes);
        NewPair.Node->Reg = OldNode->Reg;

        const uint8_t NumArgs = FEXCore::IR::GetArgs(OldOp->Op);
        for (uint8_t i = 0; i < NumArgs; ++i) {
          const OrderedNodeWrapper OldArg = OldOp->Args[i];
          if (OldArg.IsImmediate()) {
            NewPair.first->Args[i] = OldArg;
            continue;
          }
          if (!OldArg.ID().IsValid()) {
            NewPair.first->Args[i] = OldArg;
            IREmit->Invalid()->AddUse();
            continue;
          }

          const uint32_t OldArgID = OldArg.ID().Value;
          if (OldArgID < RemapGen.size() && RemapGen[OldArgID] == CurrentRemapGen) {
            Ref Mapped = Remap[OldArgID];
            Mapped->AddUse();
            NewPair.first->Args[i] = IREmit->WrapNode(Mapped);
          } else {
            // Globally pooled InlineConstant or IRHeader outside L.
            Ref OrigArg = CurrentIR.GetNode(OldArg);
            OrigArg->AddUse();
            NewPair.first->Args[i] = OldArg;
          }
        }

        const uint32_t OldID = CurrentIR.GetID(OldNode).Value;
        Remap[OldID] = NewPair.Node;
        RemapGen[OldID] = CurrentRemapGen;
      }
    }

    if (Cand.AnyFoldedIV) {
      for (uint8_t Reg = 0; Reg < NumGuestGPRs; ++Reg) {
        const auto& Info = Cand.FoldedIVs[Reg];
        if (!Info.Active) {
          continue;
        }
        Ref FinalR = GetFoldedOffsetIV(Reg, Cand.UnrollFactor);
        auto Store = IREmit->_StoreRegister(FinalR, Info.StoreSize);
        Store.Node->Reg = Info.StoreRegRaw;
      }
    }

    if (Cand.InvalidateFlagsInUnrolled != 0) {
      IREmit->_InvalidateFlags(Cand.InvalidateFlagsInUnrolled);
    }

    EmitRangeCheck(IREmit, Cand, /*IsGuard=*/false, Unrolled.Node, Cand.LoopBlockNode);
  }

  void LoopUnrollPass::Run(IREmitter* IREmit) {
    FEXCORE_PROFILE_SCOPED("PassManager::LoopUnroll");

    auto CurrentIR = IREmit->ViewIR();
    const auto* Header = CurrentIR.GetHeader();
    if (Header->BlockCount < 2 || Header->BlockCount > MaxFunctionBlocks || CurrentIR.GetSSACount() > MaxFunctionSSANodes) {
      return;
    }

    // O(Blocks) fast-exit: collect only single-block self-loop candidates.
    BlockCFGBuilt = false;
    fextl::vector<LoopCandidate> Candidates;
    bool IsEntryBlock = true;
    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      if (IsEntryBlock) {
        IsEntryBlock = false;
        continue;
      }

      const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
      if (BlockOp->GuestEntryOffset == 0 || BlockOp->Last == BlockOp->Begin) {
        continue;
      }

      auto LastIt = CurrentIR.at(BlockOp->Last);
      --LastIt;
      auto [TermNode, TermHeader] = LastIt();
      if (TermHeader->Op != OP_CONDJUMP) {
        continue;
      }

      const auto* CondOp = TermHeader->C<IROp_CondJump>();
      const bool TrueIsSelf = (CurrentIR.GetNode(CondOp->TrueBlock) == BlockNode);
      const bool FalseIsSelf = (CurrentIR.GetNode(CondOp->FalseBlock) == BlockNode);
      if (TrueIsSelf == FalseIsSelf) {
        continue;
      }

      LoopCandidate Cand {};
      if (AnalyzeLoop(CurrentIR, BlockNode, BlockOp, Cand)) {
        Candidates.push_back(Cand);
        if (Candidates.size() >= MaxUnrolledLoopsPerFunction) {
          break;
        }
      }
    }

    if (Candidates.empty()) {
      return;
    }

    for (const auto& Cand : Candidates) {
      if (Header->BlockCount + 2 > MaxFunctionBlocks + MaxUnrolledLoopsPerFunction * 2 || IREmit->ViewIR().GetSSACount() > MaxFunctionSSANodes) {
        break;
      }
      TransformLoop(IREmit, Cand);
    }
  }

} // namespace

fextl::unique_ptr<Pass> CreateLoopUnrollPass(bool APFLG) {
  return fextl::make_unique<LoopUnrollPass>(APFLG);
}

} // namespace FEXCore::IR
