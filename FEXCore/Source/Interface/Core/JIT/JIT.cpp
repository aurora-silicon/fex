// SPDX-License-Identifier: MIT
/*
$info$
glossary: Splatter ~ a code generator backend that concatenates configurable macros instead of doing isel
glossary: IR ~ Intermediate Representation, our high-level opcode representation, loosely modeling arm64
glossary: SSA ~ Single Static Assignment, a form of representing IR in memory
glossary: Basic Block ~ A block of instructions with no control flow, terminated by control flow
glossary: Fragment ~ A Collection of basic blocks, possibly an entire guest function or a subset of it
tags: backend|arm64
desc: Main glue logic of the arm64 splatter backend
$end_info$
*/

#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Interpreter/InterpreterOps.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"

#include "Utils/MemberFunctionToPointer.h"
#include "Utils/variable_length_integer.h"

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/LongJump.h>

#include <bit>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/Telemetry.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>
#include <type_traits>
#include <unistd.h>
#ifdef _WIN32
#include <atomic>
#else
#include <FEXHeaderUtils/Syscalls.h>
#endif

namespace {
#ifndef _WIN32

static std::optional<uint64_t> RDRANDFallback(uint64_t Reseed) {
  uint64_t Value {};
  FHU::Syscalls::getrandom(&Value, sizeof(Value), 0);
  return Value;
}

#else

// Windows does not have an equivalent to getrandom() without dynamically linking
// bcrypt et al. Since this fallback is just for compat it does not need to be
// cryptographic, so instead we vendor SplitMix64 as a naive fallback.

// Reference implementation by Sebastiano Vigna, public domain (CC0)
// https://prng.di.unimi.it/splitmix64.c
static std::atomic<uint64_t> RNGState {static_cast<uint64_t>(__builtin_readcyclecounter())};

static std::optional<uint64_t> RDRANDFallback(uint64_t Reseed) {
  const uint64_t State = RNGState.load(std::memory_order_relaxed) + 0x9E3779B97F4A7C15ULL;
  RNGState.store(State, std::memory_order_relaxed);
  uint64_t Value = (State ^ (State >> 30)) * 0xBF58476D1CE4E5B9ULL;
  Value = (Value ^ (Value >> 27)) * 0x94D049BB133111EBULL;
  return Value ^ (Value >> 31);
}
#endif

static void PrintValue(uint64_t Value) {
  LogMan::Msg::DFmt("Value: 0x{:x}", Value);
}

static void PrintMsg(const char* Value) {
  LogMan::Msg::DFmt("{}", Value);
}

static void PrintVectorValue(uint64_t Value, uint64_t ValueUpper) {
  LogMan::Msg::DFmt("Value: 0x{:016x}'{:016x}", ValueUpper, Value);
}
} // namespace

namespace FEXCore::CPU {

static bool FallbackHandlerIgnoresFuncReg(Core::FallbackHandlerIndex Index) {
  switch (Index) {
  // Inline ARM64 converters in Dispatcher::GenerateABICall (pure register ops, never read TMP4).
  case Core::OPINDEX_F80CVTTO_4:
  case Core::OPINDEX_F80CVTTO_8:
  case Core::OPINDEX_F80CVTTOINT_2:
  case Core::OPINDEX_F80CVTTOINT_4:
  // Fast ARM64 handlers emitted unconditionally by Dispatcher::EmitF80Handlers();
  // each overwrites TMP4 on its fast path and reloads Func inside EmitF80Fallback.
  case Core::OPINDEX_F80ADD:
  case Core::OPINDEX_F80SUB:
  case Core::OPINDEX_F80MUL:
  case Core::OPINDEX_F80DIV:
  case Core::OPINDEX_F80CMP:
  case Core::OPINDEX_F80CVT_4:
  case Core::OPINDEX_F80CVT_8:
  case Core::OPINDEX_F80CVTINT_2:
  case Core::OPINDEX_F80CVTINT_4:
  case Core::OPINDEX_F80CVTINT_8:
  case Core::OPINDEX_F80CVTINT_TRUNC2:
  case Core::OPINDEX_F80CVTINT_TRUNC4:
  case Core::OPINDEX_F80CVTINT_TRUNC8:
  case Core::OPINDEX_F80ROUND:
  case Core::OPINDEX_F80SQRT:
  case Core::OPINDEX_F80SCALE:
  case Core::OPINDEX_F80XTRACT_EXP:
  case Core::OPINDEX_F80XTRACT_SIG:
  case Core::OPINDEX_F80FPREM:
  case Core::OPINDEX_F80FPREM1: return true;
  default: return false;
  }
}

static bool IsUnhandledFallbackOp(IR::IROps Op) {
  switch (Op) {
  // All F80 ops route to Op_Unhandled (none have direct JIT dispatch).
  case IR::OP_F80CVTTO:
  case IR::OP_F80CVT:
  case IR::OP_F80CVTINT:
  case IR::OP_F80CMP:
  case IR::OP_F80CVTTOINT:
  case IR::OP_F80ROUND:
  case IR::OP_F80F2XM1:
  case IR::OP_F80TAN:
  case IR::OP_F80SQRT:
  case IR::OP_F80SIN:
  case IR::OP_F80COS:
  case IR::OP_F80SINCOS:
  case IR::OP_F80XTRACT_EXP:
  case IR::OP_F80XTRACT_SIG:
  case IR::OP_F80BCDSTORE:
  case IR::OP_F80BCDLOAD:
  case IR::OP_F80ADD:
  case IR::OP_F80SUB:
  case IR::OP_F80MUL:
  case IR::OP_F80DIV:
  case IR::OP_F80FYL2X:
  case IR::OP_F80FYL2XP1:
  case IR::OP_F80ATAN:
  case IR::OP_F80FPREM1:
  case IR::OP_F80FPREM:
  case IR::OP_F80SCALE:
  // Only F64SINCOS among F64 fallback ops lacks direct JIT dispatch.
  case IR::OP_F64SINCOS:
  // SSE4.2 fallbacks.
  case IR::OP_VPCMPESTRX:
  case IR::OP_VPCMPISTRX: return true;
  default: return false;
  }
}

static bool IsZeroInsnMetadataOp(IR::IROps Op) {
  return Op == IR::OP_GUESTOPCODE || Op == IR::OP_INLINECONSTANT || Op == IR::OP_INLINEENTRYPOINTOFFSET || Op == IR::OP_INVALIDATEFLAGS;
}

bool Arm64JITCore::IsPhysRegLiveAfter(const IR::IROp_Header* CurOp, IR::Ref Node, IR::PhysicalRegister TargetReg) const {
  if (!IR->PostRA() || TargetReg.IsInvalid()) {
    return true;
  }

  const auto TargetClass = TargetReg.AsRegClass();
  if (TargetClass != IR::RegClass::GPR && TargetClass != IR::RegClass::FPR) {
    return true;
  }

  const auto MatchesTarget = [TargetReg](IR::OrderedNodeWrapper Arg) {
    return Arg.IsImmediate() && IR::PhysicalRegister(Arg) == TargetReg;
  };

  // If the current op itself writes TargetReg on completion, any prior value in TargetReg is dead.
  if (IR::GetHasDest(CurOp->Op) && IR::PhysicalRegister(Node) == TargetReg) {
    return false;
  }
  if (CurOp->Op == IR::OP_F80SINCOS) {
    const auto* Op = CurOp->C<IR::IROp_F80SINCOS>();
    if (MatchesTarget(Op->OutSin) || MatchesTarget(Op->OutCos)) {
      return false;
    }
  } else if (CurOp->Op == IR::OP_F64SINCOS) {
    const auto* Op = CurOp->C<IR::IROp_F64SINCOS>();
    if (MatchesTarget(Op->OutSin) || MatchesTarget(Op->OutCos)) {
      return false;
    }
  }

  auto It = IR->at(IR->WrapNode(Node));
  const auto End = IR->end();
  if (It != End) {
    ++It;
  }

  for (; It != End; ++It) {
    auto [AfterNode, AfterOp] = It();
    const auto OpCode = AfterOp->Op;
    if (OpCode == IR::OP_ENDBLOCK) {
      return false;
    }
    if (IsZeroInsnMetadataOp(OpCode)) {
      continue;
    }

    switch (OpCode) {
    case IR::OP_LOADCONTEXTPAIR: {
      const auto* Op = AfterOp->C<IR::IROp_LoadContextPair>();
      if (MatchesTarget(Op->OutValue1) || MatchesTarget(Op->OutValue2)) {
        return false;
      }
      continue;
    }
    case IR::OP_FILLREGISTERPAIR: {
      const auto* Op = AfterOp->C<IR::IROp_FillRegisterPair>();
      if (MatchesTarget(Op->OutValue1) || MatchesTarget(Op->OutValue2)) {
        return false;
      }
      continue;
    }
    case IR::OP_LOADMEMPAIR: {
      const auto* Op = AfterOp->C<IR::IROp_LoadMemPair>();
      if (MatchesTarget(Op->Addr)) {
        return true;
      }
      if (MatchesTarget(Op->OutValue1) || MatchesTarget(Op->OutValue2)) {
        return false;
      }
      continue;
    }
    case IR::OP_VLOADVECTORMASKEDPAIR: {
      const auto* Op = AfterOp->C<IR::IROp_VLoadVectorMaskedPair>();
      if (MatchesTarget(Op->Mask1) || MatchesTarget(Op->Mask2) || MatchesTarget(Op->Addr)) {
        return true;
      }
      if (MatchesTarget(Op->OutValue1) || MatchesTarget(Op->OutValue2)) {
        return false;
      }
      continue;
    }
    case IR::OP_VLOADVECTORGATHERMASKEDPAIR: {
      const auto* Op = AfterOp->C<IR::IROp_VLoadVectorGatherMaskedPair>();
      if (MatchesTarget(Op->Incoming1) || MatchesTarget(Op->Incoming2) || MatchesTarget(Op->Mask1) || MatchesTarget(Op->Mask2) ||
          MatchesTarget(Op->AddrBase) || MatchesTarget(Op->VectorIndexLow) || MatchesTarget(Op->VectorIndexHigh)) {
        return true;
      }
      if (MatchesTarget(Op->OutValue1) || MatchesTarget(Op->OutValue2)) {
        return false;
      }
      continue;
    }
    case IR::OP_F80SINCOS: {
      const auto* Op = AfterOp->C<IR::IROp_F80SINCOS>();
      if (MatchesTarget(Op->X80Src)) {
        return true;
      }
      if (MatchesTarget(Op->OutSin) || MatchesTarget(Op->OutCos)) {
        return false;
      }
      continue;
    }
    case IR::OP_F64SINCOS: {
      const auto* Op = AfterOp->C<IR::IROp_F64SINCOS>();
      if (MatchesTarget(Op->Src)) {
        return true;
      }
      if (MatchesTarget(Op->OutSin) || MatchesTarget(Op->OutCos)) {
        return false;
      }
      continue;
    }
    case IR::OP_XGETBV: {
      const auto* Op = AfterOp->C<IR::IROp_XGetBV>();
      if (MatchesTarget(Op->Function)) {
        return true;
      }
      if (MatchesTarget(Op->OutEAX) || MatchesTarget(Op->OutEDX)) {
        return false;
      }
      continue;
    }
    case IR::OP_POP: {
      const auto* Op = AfterOp->C<IR::IROp_Pop>();
      if (MatchesTarget(Op->InoutAddr)) {
        return true;
      }
      if (MatchesTarget(Op->OutValue)) {
        return false;
      }
      continue;
    }
    case IR::OP_POPTWO: {
      const auto* Op = AfterOp->C<IR::IROp_PopTwo>();
      if (MatchesTarget(Op->InoutAddr)) {
        return true;
      }
      if (MatchesTarget(Op->OutValue1) || MatchesTarget(Op->OutValue2)) {
        return false;
      }
      continue;
    }
    case IR::OP_CASPAIR: {
      const auto* Op = AfterOp->C<IR::IROp_CASPair>();
      if (MatchesTarget(Op->ExpectedLo) || MatchesTarget(Op->ExpectedHi) || MatchesTarget(Op->DesiredLo) || MatchesTarget(Op->DesiredHi) ||
          MatchesTarget(Op->Addr)) {
        return true;
      }
      if (MatchesTarget(Op->OutLo) || MatchesTarget(Op->OutHi)) {
        return false;
      }
      continue;
    }
    case IR::OP_DIV: {
      const auto* Op = AfterOp->C<IR::IROp_Div>();
      if (MatchesTarget(Op->Lower) || MatchesTarget(Op->Upper) || MatchesTarget(Op->Divisor)) {
        return true;
      }
      if (MatchesTarget(Op->OutQuotient) || MatchesTarget(Op->OutRemainder)) {
        return false;
      }
      continue;
    }
    case IR::OP_UDIV: {
      const auto* Op = AfterOp->C<IR::IROp_UDiv>();
      if (MatchesTarget(Op->Lower) || MatchesTarget(Op->Upper) || MatchesTarget(Op->Divisor)) {
        return true;
      }
      if (MatchesTarget(Op->OutQuotient) || MatchesTarget(Op->OutRemainder)) {
        return false;
      }
      continue;
    }
    case IR::OP_VSTRINGEQUALANY: {
      const auto* Op = AfterOp->C<IR::IROp_VStringEqualAny>();
      if (MatchesTarget(Op->Src1) || MatchesTarget(Op->Src2) || MatchesTarget(Op->Inv1)) {
        return true;
      }
      if (MatchesTarget(Op->OutMatches) || MatchesTarget(Op->OutTemp)) {
        return false;
      }
      continue;
    }
    case IR::OP_VSTRINGRANGES: {
      const auto* Op = AfterOp->C<IR::IROp_VStringRanges>();
      if (MatchesTarget(Op->Src1) || MatchesTarget(Op->Src2) || MatchesTarget(Op->Inv1)) {
        return true;
      }
      if (MatchesTarget(Op->OutMatches) || MatchesTarget(Op->OutTemp)) {
        return false;
      }
      continue;
    }
    default: break;
    }

    const int NumArgs = IR::GetRAArgs(OpCode);
    for (int s = 0; s < NumArgs; ++s) {
      if (MatchesTarget(AfterOp->Args[s])) {
        return true;
      }
    }

    if (IR::GetHasDest(OpCode) && IR::PhysicalRegister(AfterNode) == TargetReg) {
      return false;
    }
  }

  return false;
}

static bool GetFallbackVTMP1Input(FallbackABI ABI, Arm64JITCore::FallbackVTMP1Kind& OutKind, bool& OutBinary) {
  switch (ABI) {
  case FABI_F80_I16_F32_PTR:
    OutKind = Arm64JITCore::FallbackVTMP1Kind::F32;
    OutBinary = false;
    return true;
  case FABI_F80_I16_F64_PTR:
  case FABI_F64_F64_PTR:
  case FABI_F64x2_F64_PTR:
    OutKind = Arm64JITCore::FallbackVTMP1Kind::F64;
    OutBinary = false;
    return true;
  case FABI_F64_F64_F64_PTR:
    OutKind = Arm64JITCore::FallbackVTMP1Kind::F64;
    OutBinary = true;
    return true;
  case FABI_F32_I16_F80_PTR:
  case FABI_F64_I16_F80_PTR:
  case FABI_I16_I16_F80_PTR:
  case FABI_I32_I16_F80_PTR:
  case FABI_I64_I16_F80_PTR:
  case FABI_F80_I16_F80_PTR:
  case FABI_F80x2_I16_F80_PTR:
    OutKind = Arm64JITCore::FallbackVTMP1Kind::F80;
    OutBinary = false;
    return true;
  case FABI_I64_I16_F80_F80_PTR:
  case FABI_F80_I16_F80_F80_PTR:
    OutKind = Arm64JITCore::FallbackVTMP1Kind::F80;
    OutBinary = true;
    return true;
  default: return false;
  }
}

template<typename GetVRegIdxFn>
static bool
PreservesFallbackVTMP1Op(const IR::IROp_Header* IROp, IR::Ref Node, uint32_t TargetVRegIdx, bool IsDeferred, GetVRegIdxFn&& GetVRegIdx) {
  auto AliasesFPR = [&](IR::PhysicalRegister Reg) {
    const auto Cls = Reg.AsRegClass();
    return (Cls == IR::RegClass::FPR || Cls == IR::RegClass::FPRFixed) && GetVRegIdx(Reg) == TargetVRegIdx;
  };
  auto ArgAliasesFPR = [&](IR::OrderedNodeWrapper Arg) {
    return Arg.IsImmediate() && AliasesFPR(IR::PhysicalRegister(Arg));
  };

  switch (IROp->Op) {
  case IR::OP_CONSTANT:
  case IR::OP_COPY:
  case IR::OP_ADD:
  case IR::OP_SUB:
  case IR::OP_AND:
  case IR::OP_OR:
  case IR::OP_XOR:
  case IR::OP_LSHL:
  case IR::OP_LSHR:
  case IR::OP_ASHR:
  case IR::OP_BFE:
  case IR::OP_SBFE:
  case IR::OP_BFI:
  case IR::OP_LOADPF:
  case IR::OP_STOREPF:
  case IR::OP_LOADAF:
  case IR::OP_STOREAF: return true;
  case IR::OP_LOADNAMEDVECTORCONSTANT: return !AliasesFPR(IR::PhysicalRegister(Node));
  case IR::OP_LOADCONTEXT: return IROp->C<IR::IROp_LoadContext>()->Class == IR::RegClass::GPR || !AliasesFPR(IR::PhysicalRegister(Node));
  case IR::OP_STORECONTEXT: {
    const auto* Op = IROp->C<IR::IROp_StoreContext>();
    return Op->Class == IR::RegClass::GPR || !IsDeferred || !ArgAliasesFPR(Op->Value);
  }
  case IR::OP_LOADCONTEXTINDEXED:
    return IROp->C<IR::IROp_LoadContextIndexed>()->Class == IR::RegClass::GPR || !AliasesFPR(IR::PhysicalRegister(Node));
  case IR::OP_STORECONTEXTINDEXED: {
    const auto* Op = IROp->C<IR::IROp_StoreContextIndexed>();
    return Op->Class == IR::RegClass::GPR || !IsDeferred || !ArgAliasesFPR(Op->Value);
  }
  case IR::OP_LOADREGISTER: {
    const auto* Op = IROp->C<IR::IROp_LoadRegister>();
    if (Op->Class == IR::RegClass::GPR) {
      return true;
    }
    if (AliasesFPR(IR::PhysicalRegister(Node))) {
      return false;
    }
    return !IsDeferred || !AliasesFPR(IR::PhysicalRegister(IR::RegClass::FPRFixed, Op->Reg));
  }
  case IR::OP_STOREREGISTER: {
    const auto DstReg = IR::PhysicalRegister(Node);
    if (DstReg.AsRegClass() == IR::RegClass::GPRFixed) {
      return true;
    }
    const auto* Op = IROp->C<IR::IROp_StoreRegister>();
    if (AliasesFPR(DstReg)) {
      return false;
    }
    return !IsDeferred || !ArgAliasesFPR(Op->Value);
  }
  case IR::OP_VMOV: {
    const auto* Op = IROp->C<IR::IROp_VMov>();
    if (AliasesFPR(IR::PhysicalRegister(Node))) {
      return false;
    }
    return !IsDeferred || !ArgAliasesFPR(Op->Source);
  }
  case IR::OP_LOADMEM:
    // Never defer across potentially-faulting guest memory ops; cached (!Deferred) VTMP1 reuse is safe.
    return !IsDeferred && (IROp->C<IR::IROp_LoadMem>()->Class == IR::RegClass::GPR || !AliasesFPR(IR::PhysicalRegister(Node)));
  case IR::OP_STOREMEM: return !IsDeferred;
  default: return false;
  }
}

bool Arm64JITCore::CanDeferFallbackVTMP1(IR::Ref Node, IR::PhysicalRegister DstReg, FallbackVTMP1Kind Kind) const {
  if (!IR->PostRA() || DstReg.AsRegClass() != IR::RegClass::FPR) {
    return false;
  }

  const auto DstVRegIdx = GetVReg(DstReg).Idx();
  const auto GetVRegIdx = [this](IR::PhysicalRegister Reg) {
    return GetVReg(Reg).Idx();
  };

  auto It = IR->at(IR->WrapNode(Node));
  const auto End = IR->end();
  if (It != End) {
    ++It;
  }

  for (; It != End; ++It) {
    auto [NextNode, NextOp] = It();
    if (IsZeroInsnMetadataOp(NextOp->Op)) {
      continue;
    }
    if (PreservesFallbackVTMP1Op(NextOp, NextNode, DstVRegIdx, /*IsDeferred=*/true, GetVRegIdx)) {
      continue;
    }
    if (!IsUnhandledFallbackOp(NextOp->Op)) {
      return false;
    }

    FallbackInfo NextInfo;
    if (!InterpreterOps::GetFallbackHandler(NextOp, &NextInfo)) {
      return false;
    }

    FallbackVTMP1Kind NextKind = FallbackVTMP1Kind::None;
    bool NextBinary = false;
    if (!GetFallbackVTMP1Input(NextInfo.ABI, NextKind, NextBinary) || NextKind != Kind) {
      return false;
    }

    const bool ReadsSrc1 = NextOp->Args[0].IsImmediate() && IR::PhysicalRegister(NextOp->Args[0]) == DstReg;
    const bool ReadsSrc2 = NextBinary && NextOp->Args[1].IsImmediate() && IR::PhysicalRegister(NextOp->Args[1]) == DstReg;
    if (!ReadsSrc1 && !ReadsSrc2) {
      return false;
    }

    return !IsPhysRegLiveAfter(NextOp, NextNode, DstReg);
  }

  return false;
}

void Arm64JITCore::Op_Unhandled(const IR::IROp_Header* IROp, IR::Ref Node) {
  const FallbackVTMP1State IncomingVTMP1 = FallbackVTMP1;
  FallbackVTMP1 = {};

  FallbackInfo Info;
  if (!InterpreterOps::GetFallbackHandler(IROp, &Info)) {
    LOGMAN_THROW_A_FMT(!IncomingVTMP1.Deferred, "Deferred FallbackVTMP1 was not consumed");
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_MSG_A_FMT("Unhandled IR Op: {}", FEXCore::IR::GetName(IROp->Op));
#endif
  } else {
    auto EmitVTMPMove = [&](ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src, FallbackVTMP1Kind Kind) {
      switch (Kind) {
      case FallbackVTMP1Kind::F32: fmov(Dst.S(), Src.S()); break;
      case FallbackVTMP1Kind::F64: fmov(Dst.D(), Src.D()); break;
      case FallbackVTMP1Kind::F80: mov(Dst.Q(), Src.Q()); break;
      case FallbackVTMP1Kind::None: break;
      }
    };

    auto LoadUnaryVTMP1 = [&](IR::OrderedNodeWrapper Arg, FallbackVTMP1Kind Kind) {
      const bool InVTMP1 = Arg.IsImmediate() && IncomingVTMP1.Kind == Kind && IncomingVTMP1.Reg == IR::PhysicalRegister(Arg);
      if (InVTMP1) {
        return;
      }
      LOGMAN_THROW_A_FMT(!IncomingVTMP1.Deferred, "Deferred FallbackVTMP1 was not consumed by unary op");
      EmitVTMPMove(VTMP1, GetVReg(Arg), Kind);
    };

    const bool IsCommutativeBinary = IROp->Op == IR::OP_F80ADD || IROp->Op == IR::OP_F80MUL;
    auto LoadBinaryVTMP12 = [&](IR::OrderedNodeWrapper Arg0, IR::OrderedNodeWrapper Arg1, FallbackVTMP1Kind Kind) {
      const bool Src1InVTMP1 = Arg0.IsImmediate() && IncomingVTMP1.Kind == Kind && IncomingVTMP1.Reg == IR::PhysicalRegister(Arg0);
      const bool Src2InVTMP1 = Arg1.IsImmediate() && IncomingVTMP1.Kind == Kind && IncomingVTMP1.Reg == IR::PhysicalRegister(Arg1);
      if (Src1InVTMP1 && Src2InVTMP1) {
        EmitVTMPMove(VTMP2, VTMP1, Kind);
      } else if (Src1InVTMP1) {
        EmitVTMPMove(VTMP2, GetVReg(Arg1), Kind);
      } else if (Src2InVTMP1 && IsCommutativeBinary) {
        // Commutative F80ADD/F80MUL: keep Arg1 in VTMP1 and load Arg0 straight into VTMP2.
        EmitVTMPMove(VTMP2, GetVReg(Arg0), Kind);
      } else if (Src2InVTMP1 && IncomingVTMP1.Deferred) {
        EmitVTMPMove(VTMP2, VTMP1, Kind);
        EmitVTMPMove(VTMP1, GetVReg(Arg0), Kind);
      } else {
        LOGMAN_THROW_A_FMT(!IncomingVTMP1.Deferred, "Deferred FallbackVTMP1 was not consumed by binary op");
        EmitVTMPMove(VTMP1, GetVReg(Arg0), Kind);
        EmitVTMPMove(VTMP2, GetVReg(Arg1), Kind);
      }
    };

    auto FinishVTMP1Result = [&](FallbackVTMP1Kind Kind) {
      const IR::PhysicalRegister DstReg(Node);
      if (CanDeferFallbackVTMP1(Node, DstReg, Kind)) {
        FallbackVTMP1 = {DstReg, Kind, true};
        return;
      }
      EmitVTMPMove(GetVReg(Node), VTMP1, Kind);
      if (IR->PostRA()) {
        FallbackVTMP1 = {DstReg, Kind, false};
      }
    };

    auto FillF80x2Result = [&](auto DstLo, auto DstHi) {
      mov(DstLo.Q(), VTMP1.Q());
      mov(DstHi.Q(), VTMP2.Q());
      if (IR->PostRA() && IROp->Args[1].IsImmediate() && IROp->Args[2].IsImmediate() &&
          IR::PhysicalRegister(IROp->Args[1]) != IR::PhysicalRegister(IROp->Args[2])) {
        FallbackVTMP1 = {IR::PhysicalRegister(IROp->Args[1]), FallbackVTMP1Kind::F80, false};
      }
    };

    auto FillF64x2Result = [&](auto DstLo, auto DstHi) {
      fmov(DstLo.D(), VTMP1.D());
      fmov(DstHi.D(), VTMP2.D());
      if (IR->PostRA() && IROp->Args[1].IsImmediate() && IROp->Args[2].IsImmediate() &&
          IR::PhysicalRegister(IROp->Args[1]) != IR::PhysicalRegister(IROp->Args[2])) {
        FallbackVTMP1 = {IR::PhysicalRegister(IROp->Args[1]), FallbackVTMP1Kind::F64, false};
      }
    };

    auto FillF80Result = [&]() {
      FinishVTMP1Result(FallbackVTMP1Kind::F80);
    };

    auto FillF64Result = [&]() {
      FinishVTMP1Result(FallbackVTMP1Kind::F64);
    };

    auto FillF32Result = [&]() {
      FinishVTMP1Result(FallbackVTMP1Kind::F32);
    };

    auto FillI64Result = [&]() {
      const auto Dst = GetReg(Node);
      mov(Dst.X(), TMP1);
    };

    auto FillI32Result = [&]() {
      const auto Dst = GetReg(Node);
      mov(Dst.W(), TMP1.W());
    };

    auto FillI16Result = [&]() {
      const auto Dst = GetReg(Node);
      mov(Dst.W(), TMP1.W());
    };

    const bool NeedSaveLR = IsPhysRegLiveAfter(IROp, Node, LRPhysReg);
    const bool NeedLoadFunc = !FallbackHandlerIgnoresFuncReg(Info.HandlerIndex);
    bool ClobbersAFP = true;

    const auto SaveLR = [&]() {
      if (NeedSaveLR) {
        str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
      }
    };

    const auto RestoreLR = [&]() {
      if (NeedSaveLR) {
        ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      }
    };

    const auto CallABIHandler = [&]() {
      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      if (NeedLoadFunc) {
        ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      }
      blr(TMP1);
    };

    switch (Info.ABI) {
    case FABI_F80_I16_F32_PTR: {
      // Linux Reg/Win32 Reg:
      // x30: return
      // vtmp1 (v0/v16): source
      // Inline ARM64 converter: pure bit ops, never calls SpillForABICall or touches FPCR/AFPActive.
      ClobbersAFP = false;
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F32);

      CallABIHandler();

      RestoreLR();
      FillF80Result();
    } break;

    case FABI_F80_I16_F64_PTR: {
      // Linux Reg/Win32 Reg:
      // x30: return
      // vtmp1 (v0/v16): source
      ClobbersAFP = false;
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F64);

      CallABIHandler();

      RestoreLR();
      FillF80Result();
    } break;

    case FABI_F80_I16_I16_PTR:
    case FABI_F80_I16_I32_PTR: {
      // Linux Reg/Win32 Reg:
      // x30: return
      // tmp2 (x1/x11): source
      LOGMAN_THROW_A_FMT(!IncomingVTMP1.Deferred, "Deferred FallbackVTMP1 was not consumed");
      ClobbersAFP = false;
      SaveLR();

      const auto Src1 = GetReg(IROp->Args[0]);

      // Need to sign or zero extend this for the dispatcher handler.
      if (Info.ABI == FABI_F80_I16_I16_PTR) {
        sxth(ARMEmitter::Size::i32Bit, TMP2, Src1);
      } else {
        mov(ARMEmitter::Size::i32Bit, TMP2, Src1);
      }

      CallABIHandler();

      RestoreLR();
      FillF80Result();
    } break;

    case FABI_F32_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): source
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillF32Result();
    } break;

    case FABI_F64_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): source
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillF64Result();
    } break;

    case FABI_F64_F64_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F64);

      CallABIHandler();

      RestoreLR();
      FillF64Result();
    } break;
    case FABI_F64x2_F64_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source
      // vtmp2 (v1/v16): vector source
#ifdef VIXL_SIMULATOR
      LOGMAN_THROW_A_FMT(CTX->Config.DisableVixlIndirectCalls, "Vector register pairs unsupported by simulator currently");
#endif
      SaveLR();

      const auto DstLo = GetVReg(IROp->Args[1]);
      const auto DstHi = GetVReg(IROp->Args[2]);

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F64);

      CallABIHandler();

      RestoreLR();
      FillF64x2Result(DstLo, DstHi);
    } break;

    case FABI_F64_F64_F64_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      SaveLR();

      LoadBinaryVTMP12(IROp->Args[0], IROp->Args[1], FallbackVTMP1Kind::F64);

      CallABIHandler();

      RestoreLR();
      FillF64Result();
    } break;

    case FABI_I16_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): source
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillI16Result();
    } break;

    case FABI_I32_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): source
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillI32Result();
    } break;

    case FABI_I64_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): source
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillI64Result();
    } break;

    case FABI_I64_I16_F80_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      SaveLR();

      LoadBinaryVTMP12(IROp->Args[0], IROp->Args[1], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillI64Result();
    } break;

    case FABI_F80_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      SaveLR();

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillF80Result();
    } break;

    case FABI_F80x2_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v16): vector source 2
#ifdef VIXL_SIMULATOR
      LOGMAN_THROW_A_FMT(CTX->Config.DisableVixlIndirectCalls, "Vector register pairs unsupported by simulator currently");
#endif
      SaveLR();

      const auto DstLo = GetVReg(IROp->Args[1]);
      const auto DstHi = GetVReg(IROp->Args[2]);

      LoadUnaryVTMP1(IROp->Args[0], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillF80x2Result(DstLo, DstHi);
    } break;

    case FABI_F80_I16_F80_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler (when non-fast ABI stub)
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      SaveLR();

      LoadBinaryVTMP12(IROp->Args[0], IROp->Args[1], FallbackVTMP1Kind::F80);

      CallABIHandler();

      RestoreLR();
      FillF80Result();
    } break;

    case FABI_I32_I64_I64_V128_V128_I16: {
      LOGMAN_THROW_A_FMT(!IncomingVTMP1.Deferred, "Deferred FallbackVTMP1 was not consumed");
      // Linux Reg/Win32 Reg:
      // stack: FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      // tmp1 (x0/x10): source 1
      // tmp2 (x1/x11): source 2
      // tmp3 (x2/x12): source 3
      const auto Op = IROp->C<IR::IROp_VPCMPESTRX>();
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));

      if (NeedSaveLR) {
        stp<ARMEmitter::IndexType::PRE>(TMP1, ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
      } else {
        str<ARMEmitter::IndexType::PRE>(TMP1, ARMEmitter::Reg::rsp, -16);
      }

      const auto SrcRAX = GetReg(Op->RAX);
      const auto SrcRDX = GetReg(Op->RDX);
      const auto Control = Op->Control;

      mov(TMP1, SrcRAX.X());
      mov(TMP2, SrcRDX.X());
      movz(ARMEmitter::Size::i32Bit, TMP3, Control);

      const auto Src1 = GetVReg(Op->LHS);
      const auto Src2 = GetVReg(Op->RHS);

      mov(VTMP1.Q(), Src1.Q());
      mov(VTMP2.Q(), Src2.Q());

      blr(TMP4);

      if (NeedSaveLR) {
        ldp<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::zr, ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      } else {
        add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 16);
      }
      FillI32Result();
    } break;
    case FABI_I32_V128_V128_I16: {
      LOGMAN_THROW_A_FMT(!IncomingVTMP1.Deferred, "Deferred FallbackVTMP1 was not consumed");
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      // tmp1 (x0/x10): source 1
      const auto Op = IROp->C<IR::IROp_VPCMPISTRX>();
      SaveLR();

      const auto Src1 = GetVReg(Op->LHS);
      const auto Src2 = GetVReg(Op->RHS);
      const auto Control = Op->Control;

      mov(VTMP1.Q(), Src1.Q());
      mov(VTMP2.Q(), Src2.Q());
      movz(ARMEmitter::Size::i32Bit, TMP1, Control);

      ldr(TMP2, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP2);

      RestoreLR();
      FillI32Result();
    } break;
    case FABI_UNKNOWN:
    default:
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      LOGMAN_MSG_A_FMT("Unhandled IR Fallback ABI: {} {}", FEXCore::IR::GetName(IROp->Op), ToUnderlying(Info.ABI));
#endif
      break;
    }
    if (ClobbersAFP) {
      // Fallback ABI calls can clear FPCR.NEP|AH and AFPActive when LazyAFP is active (see Dispatcher::GenerateABICall).
      InvalidateBlockAFPEnsured();
    }
  }
}

// The jump thunk of an exit, and its callsite: the B or BL that leads to the thunk, or to the linked block.
static uintptr_t JumpThunkOf(const FEXCore::Context::ExitFunctionLinkData* Record) {
  return reinterpret_cast<uintptr_t>(Record) - 0x10;
}
static uintptr_t CallerOf(const FEXCore::Context::ExitFunctionLinkData* Record) {
  return JumpThunkOf(Record) + Record->CallerOffset;
}

static constexpr uint32_t BRANCH_OFFSET_MASK = (1U << 26) - 1;

static uint32_t BranchOffsetTo(uintptr_t Address, uintptr_t Target) {
  return static_cast<uint32_t>(Target / 4 - Address / 4) & BRANCH_OFFSET_MASK;
}

// Whether the instruction at Address is a B or BL to Target
static bool BranchesTo(uintptr_t Address, uintptr_t Target) {
  constexpr uint32_t LinkBit = 1U << 31;
  const uint32_t Inst = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(Address)).load(std::memory_order::relaxed);
  return (Inst & ~LinkBit) == (0x1400'0000 | BranchOffsetTo(Address, Target));
}

// Has the B or BL at Address branch to Target, and returns Address
static void* RedirectBranch(uintptr_t Address, uintptr_t Target) {
  std::atomic_ref<uint32_t> Inst(*reinterpret_cast<uint32_t*>(Address));
  Inst.store((Inst.load(std::memory_order::relaxed) & ~BRANCH_OFFSET_MASK) | BranchOffsetTo(Address, Target), std::memory_order::relaxed);
  return reinterpret_cast<void*>(Address);
}

static void* DirectBlockDelinker(FEXCore::Context::ExitFunctionLinkData* Record) {
  return RedirectBranch(CallerOf(Record), JumpThunkOf(Record));
}

static void* IndirectBlockDelinker(FEXCore::Context::ExitFunctionLinkData* Record) {
  const uintptr_t JumpThunkStartAddress = JumpThunkOf(Record);
  uint32_t BranchInst = 0;
  ARMEmitter::Emitter BranchEmit(reinterpret_cast<uint8_t*>(&BranchInst), 4);
  // Restore branch +2 instructions to jump to the linker block
  BranchEmit.b(0x2);

  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(JumpThunkStartAddress)).store(BranchInst, std::memory_order::relaxed);

  // No need to reset HostCode here as the exit linker pointer is stored separately, and if the block is relinked it will be updated.
  return reinterpret_cast<void*>(JumpThunkStartAddress);
}

// Whether the exit of Record is patched. If so, the BlockLinks of the generation that patched it has the link as well. The reverse doesn't
// hold: SeverLinks undoes links that stay in the table until LinksSevered drops it, and it does that for another generation, too, if both
// use the same mapped code cache.
static bool IsBlockLinked(const FEXCore::Context::ExitFunctionLinkData* Record) {
  // Without a link, the callsite leads to the jump thunk, and that to the linker. See DirectBlockDelinker and IndirectBlockDelinker.
  const uintptr_t JumpThunkStartAddress = JumpThunkOf(Record);
  return !BranchesTo(CallerOf(Record), JumpThunkStartAddress) || !BranchesTo(JumpThunkStartAddress, JumpThunkStartAddress + 2 * 4);
}

// Patches the exit of Record to branch to HostCode, the code of its target, and records the link in Map. Returns the address of the patched
// instruction, for the caller to clear the instruction cache there, or nullptr if the exit is linked already. Requires BlockLinksLock to
// be held.
static void* LinkBlockExit(GuestToHostMap& Map, FEXCore::Context::ExitFunctionLinkData* Record, uintptr_t HostCode) {
  if (IsBlockLinked(Record)) {
    return nullptr;
  }

  // See ExitFunction in BranchOps.cpp for an assembly level view of the handled cases.
  const uintptr_t CallerAddress = CallerOf(Record);
  if (ARMEmitter::Emitter::IsInt26(HostCode / 4 - CallerAddress / 4)) {
    // The callsite branches to HostCode directly.
    void* const Patched = RedirectBranch(CallerAddress, HostCode);
    Map.AddBlockLinkLocked(Record->GuestRIP, Record, DirectBlockDelinker);
    return Patched;
  }

  std::atomic_ref<uint64_t>(Record->HostCode).store(HostCode, std::memory_order::seq_cst);
#ifdef ARCHITECTURE_arm64
  // Make memory write visible to other threads reading the same location
  asm volatile("dc cvau, %0; dsb ish" : : "r"(&Record->HostCode) :);
#endif

  const uintptr_t JumpThunkStartAddress = JumpThunkOf(Record);
  uint32_t LdrInst = 0;
  ARMEmitter::Emitter LdrEmit(reinterpret_cast<uint8_t*>(&LdrInst), 4);
  LdrEmit.ldr(TMP1, reinterpret_cast<uint64_t>(&Record->HostCode) - JumpThunkStartAddress);
  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(JumpThunkStartAddress)).store(LdrInst, std::memory_order::relaxed);
  Map.AddBlockLinkLocked(Record->GuestRIP, Record, IndirectBlockDelinker);
  return reinterpret_cast<void*>(JumpThunkStartAddress);
}

// The B or BL of an indirect branch that leads to the linked block, or to the code that links it
static uintptr_t PicBranchOf(const FEXCore::Context::IndirectBranchPicData* Record) {
  return reinterpret_cast<uintptr_t>(Record) + Record->BranchOffset;
}
static uintptr_t PicRelinkOf(const FEXCore::Context::IndirectBranchPicData* Record) {
  return reinterpret_cast<uintptr_t>(Record) + Record->RelinkOffset;
}

// IsBlockLinked for an indirect branch
static bool IsPicLinked(const FEXCore::Context::IndirectBranchPicData* Record) {
  return !BranchesTo(PicBranchOf(Record), PicRelinkOf(Record));
}

static void* PicDelinker(FEXCore::Context::ExitFunctionLinkData* RawRecord) {
  auto* Record = reinterpret_cast<FEXCore::Context::IndirectBranchPicData*>(RawRecord);
  return RedirectBranch(PicBranchOf(Record), PicRelinkOf(Record));
}

// LinkBlockExit for an indirect branch that isn't linked yet. Returns nullptr if HostCode is out of range.
static void* LinkPicBranch(GuestToHostMap& Map, FEXCore::Context::IndirectBranchPicData* Record, uint64_t GuestRIP, uintptr_t HostCode) {
  const uintptr_t BranchAddr = PicBranchOf(Record);
  if (!ARMEmitter::Emitter::IsInt26(HostCode / 4 - BranchAddr / 4)) {
    return nullptr;
  }

  void* const Patched = RedirectBranch(BranchAddr, HostCode);
  Map.AddBlockLinkLocked(GuestRIP, reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(Record), PicDelinker);
  return Patched;
}

static void* PatchPicGateToNop(FEXCore::Context::IndirectBranchPicData* Record) {
  const uintptr_t RecordAddr = reinterpret_cast<uintptr_t>(Record);
  const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecordAddr) + Record->GateOffset);

  uint32_t NopInst = 0;
  ARMEmitter::Emitter Emit(reinterpret_cast<uint8_t*>(&NopInst), 4);
  Emit.nop();

  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(GateAddr)).store(NopInst, std::memory_order::relaxed);
  return reinterpret_cast<void*>(GateAddr);
}

static void* PatchPicGateToL1(FEXCore::Context::IndirectBranchPicData* Record) {
  const uintptr_t RecordAddr = reinterpret_cast<uintptr_t>(Record);
  const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecordAddr) + Record->GateOffset);
  const uintptr_t InlineL1Addr = static_cast<uintptr_t>(static_cast<int64_t>(RecordAddr) + Record->InlineL1Offset);
  const int64_t BranchDelta = static_cast<int64_t>(InlineL1Addr / 4) - static_cast<int64_t>(GateAddr / 4);

  uint32_t BranchInst = 0;
  ARMEmitter::Emitter Emit(reinterpret_cast<uint8_t*>(&BranchInst), 4);
  Emit.b(BranchDelta);

  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(GateAddr)).store(BranchInst, std::memory_order::relaxed);
  return reinterpret_cast<void*>(GateAddr);
}

bool Arm64JITCore::IsIndirectBranchPicDelinker(FEXCore::Context::BlockDelinkerFunc Delinker) {
  return Delinker == &PicDelinker;
}

uint64_t Arm64JITCore::GetCarriedExitGuestRIP(FEXCore::Context::ExitFunctionLinkData* Record, FEXCore::Context::BlockDelinkerFunc Delinker) {
  if (IsIndirectBranchPicDelinker(Delinker)) {
    auto* Pic = reinterpret_cast<FEXCore::Context::IndirectBranchPicData*>(Record);
    return std::atomic_ref<uint64_t>(Pic->GuestRIP).load(std::memory_order::acquire);
  }
  return Record->GuestRIP;
}

bool Arm64JITCore::LinkCarriedExit(GuestToHostMap& Map, FEXCore::Context::ExitFunctionLinkData* Record,
                                   FEXCore::Context::BlockDelinkerFunc Delinker, uintptr_t HostCode) {
  if (IsIndirectBranchPicDelinker(Delinker)) {
    auto* Pic = reinterpret_cast<FEXCore::Context::IndirectBranchPicData*>(Record);
    return std::atomic_ref<uint8_t>(Pic->State).load(std::memory_order::acquire) == FEXCore::Context::IndirectBranchPicData::STATE_BOUND &&
           !IsPicLinked(Pic) && LinkPicBranch(Map, Pic, Pic->GuestRIP, HostCode);
  }
  return LinkBlockExit(Map, Record, HostCode);
}

uint64_t Arm64JITCore::IndirectBranchLink(FEXCore::Core::CpuStateFrame* Frame, uintptr_t RecordWithFlags, uint64_t GuestRip) {
  auto* Thread = Frame->Thread;
  const bool LatchMega = (RecordWithFlags & 1U) != 0;
  auto* Record = reinterpret_cast<FEXCore::Context::IndirectBranchPicData*>(RecordWithFlags & ~uintptr_t {1U});
  const uintptr_t RecordAddress = reinterpret_cast<uintptr_t>(Record);

  // Keep Frame->State.rip current so a deferred async signal fired at IndirectBranchLinkerAddress's
  // EmitPendingInterruptFaultCheck sees the exact target RIP rather than a stale earlier RIP.
  Frame->State.rip = GuestRip;

  // Touch PIC record and patchable instructions BEFORE taking CodeInvalidationMutex so lazy
  // MappedCodeCacheFile finalization never faults while holding the lock.
  {
    const auto* RecordBytes = reinterpret_cast<const volatile uint8_t*>(Record);
    (void)RecordBytes[0];
    (void)RecordBytes[sizeof(FEXCore::Context::IndirectBranchPicData) - 1];
    const uintptr_t GateAddr = static_cast<uintptr_t>(static_cast<int64_t>(RecordAddress) + Record->GateOffset);
    (void)*reinterpret_cast<const volatile uint32_t*>(GateAddr);
    (void)*reinterpret_cast<const volatile uint32_t*>(PicBranchOf(Record));
  }

  auto* CTXImpl = static_cast<Context::ContextImpl*>(Thread->CTX);
  auto* Backend = static_cast<Arm64JITCore*>(Thread->CPUBackend.get());
  const bool TFSet = Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC] != 0;

  auto IsSiteLinkable = [&]() -> bool {
    return Backend->IsAddressInCurrentCodeBuffer(RecordAddress) || Thread->CTX->GetCodeCache().IsAddressInMappedCodeBuffer(RecordAddress);
  };

  auto LatchRecordToL1Locked = [&]() -> void* {
    std::atomic_ref<uint8_t> StateRef(Record->State);
    if (StateRef.load(std::memory_order::acquire) == FEXCore::Context::IndirectBranchPicData::STATE_DISABLED) {
      return nullptr;
    }
    StateRef.store(FEXCore::Context::IndirectBranchPicData::STATE_DISABLED, std::memory_order::release);
    return PatchPicGateToL1(Record);
  };

  auto LatchSiteToL1 = [&]() {
    void* ClearGateAddr = nullptr;
    {
      auto lk_inval = GuardSignalDeferringSection<std::shared_lock>(CTXImpl->CodeInvalidationMutex, Thread);
      if (IsSiteLinkable()) {
        auto* SharedMap = Thread->LookupCache->Shared;
        auto ReadLk = SharedMap->AcquireReadLock();
        std::lock_guard LinksLk(SharedMap->BlockLinksLock);
        ClearGateAddr = LatchRecordToL1Locked();
      }
    }
    if (ClearGateAddr) {
      ARMEmitter::Emitter::ClearICache(ClearGateAddr, 4);
    }
  };

  // Publish or relink Record -> (GuestRip, HostCode) while CodeInvalidationMutex (shared) and
  // SharedMap ReadLk are held. Releases BlockLinksLock around ClearICache(BranchAddr) before
  // patching Gate -> nop so no core observes Gate == nop before GuestRIP and PatchBranch are visible.
  auto TryPublishPicLink = [&](auto* SharedMap, uintptr_t HostCode, void*& OutClearGateAddr, void*& OutClearBranchAddr) {
    if (SharedMap->LinksFrozen.load(std::memory_order::relaxed)) {
      return;
    }

    bool Bound = false;
    void* BranchAddrToFlush = nullptr;
    {
      std::lock_guard LinksLk(SharedMap->BlockLinksLock);
      std::atomic_ref<uint8_t> StateRef(Record->State);
      const uint8_t CurState = StateRef.load(std::memory_order::acquire);
      if (CurState == FEXCore::Context::IndirectBranchPicData::STATE_DISABLED) {
        return;
      }

      Bound = CurState == FEXCore::Context::IndirectBranchPicData::STATE_BOUND;
      if (Bound && (std::atomic_ref<uint64_t>(Record->GuestRIP).load(std::memory_order::acquire) != GuestRip || IsPicLinked(Record))) {
        return;
      }

      BranchAddrToFlush = LinkPicBranch(*SharedMap, Record, GuestRip, HostCode);
      if (!BranchAddrToFlush) {
        OutClearGateAddr = LatchRecordToL1Locked();
        return;
      }
      if (!Bound) {
        std::atomic_ref<uint64_t>(Record->GuestRIP).store(GuestRip, std::memory_order::release);
        StateRef.store(FEXCore::Context::IndirectBranchPicData::STATE_BOUND, std::memory_order::release);
      }
    }

    if (!Bound) {
      ARMEmitter::Emitter::ClearICache(BranchAddrToFlush, 4);
      std::lock_guard LinksLk(SharedMap->BlockLinksLock);
      if (std::atomic_ref<uint8_t>(Record->State).load(std::memory_order::acquire) == FEXCore::Context::IndirectBranchPicData::STATE_BOUND) {
        OutClearGateAddr = PatchPicGateToNop(Record);
      }
    } else {
      OutClearBranchAddr = BranchAddrToFlush;
    }
  };

  if (LatchMega) {
    LatchSiteToL1();
    if (TFSet) {
      return Frame->Pointers.DispatcherLoopTop;
    }
#ifdef ARCHITECTURE_arm64ec
    if (GuestRip < EC_CODE_BITMAP_MAX_ADDRESS && RtlIsEcCode(GuestRip)) {
      if (auto Existing = Thread->LookupCache->FindBlock(Thread, GuestRip)) {
        return Existing;
      }
      if (Thread->LastUncacheableNativeEC == GuestRip) {
        return Frame->Pointers.DispatcherLoopTop;
      }
      if (auto TrampHost = CTXImpl->CacheArm64ECNativeTrampoline(Frame, GuestRip)) {
        return TrampHost;
      }
      return Frame->Pointers.DispatcherLoopTop;
    }
#endif
    if (auto Existing = Thread->LookupCache->FindBlock(Thread, GuestRip)) {
      return Existing;
    }
    auto HostCode = CTXImpl->CompileBlock(Frame, GuestRip, 0);
    return HostCode ? HostCode : Frame->Pointers.DispatcherLoopTop;
  }

  if (TFSet) {
    return Frame->Pointers.DispatcherLoopTop;
  }

  // Fast path: keep a single shared hold of CodeInvalidationMutex and GuestToHostMap::Lock
  // across target lookup (both x86 blocks and cached ARM64EC native trampolines) and PIC linking.
  uintptr_t HostCode {};
  {
    auto lk_inval = GuardSignalDeferringSection<std::shared_lock>(CTXImpl->CodeInvalidationMutex, Thread);
    const bool CanLink = IsSiteLinkable();

    if (!CanLink) {
      HostCode = Thread->LookupCache->FindBlock(Thread, GuestRip);
      if (HostCode) {
        return HostCode;
      }
    } else {
      void* ClearGateAddr = nullptr;
      void* ClearBranchAddr = nullptr;
      bool NeedsLocalCacheUpdate = false;
      uint64_t InlineCodePages[6];
      size_t InlineCodePageCount = 0;
      fextl::vector<uint64_t> OverflowCodePages;

      {
        auto* SharedMap = Thread->LookupCache->Shared;
        auto ReadLk = SharedMap->AcquireReadLock();
        const auto* Entry = SharedMap->FindBlock(GuestRip, ReadLk);
        if (Entry && Entry->HostCode) {
          if (Backend->CurrentCodeBuffer->Retired) {
            return Frame->Pointers.DispatcherLoopTop;
          }

          Entry->MarkUsed();
          HostCode = Entry->HostCode;

          if (!Entry->Counted) {
            TryPublishPicLink(SharedMap, HostCode, ClearGateAddr, ClearBranchAddr);
          }

          if (Thread->LookupCache->LookupL1(GuestRip) != HostCode) {
            NeedsLocalCacheUpdate = true;
            const auto Pages = Entry->CodePages();
            if (Pages.size() <= std::size(InlineCodePages)) {
              InlineCodePageCount = Pages.size();
              std::copy(Pages.begin(), Pages.end(), InlineCodePages);
            } else {
              OverflowCodePages.assign(Pages.begin(), Pages.end());
            }
          }
        }
      }

      if (HostCode) {
        if (NeedsLocalCacheUpdate) {
          const std::span<const uint64_t> Pages = OverflowCodePages.empty() ? std::span<const uint64_t>(InlineCodePages, InlineCodePageCount) :
                                                                              std::span<const uint64_t>(OverflowCodePages);
          Thread->LookupCache->CacheBlockMappingNoLock(GuestRip, Pages, HostCode, false);
        }
        if (ClearBranchAddr) {
          ARMEmitter::Emitter::ClearICache(ClearBranchAddr, 4);
        }
        if (ClearGateAddr) {
          ARMEmitter::Emitter::ClearICache(ClearGateAddr, 4);
        }
        return HostCode;
      }
    }
  }

  // Slow path: compile x86 target block or create ARM64EC native indirect trampoline.
  {
    auto CodeBuffer = Backend->CurrentCodeBuffer;
#ifdef ARCHITECTURE_arm64ec
    if (GuestRip < EC_CODE_BITMAP_MAX_ADDRESS && RtlIsEcCode(GuestRip)) {
      if (Thread->LastUncacheableNativeEC == GuestRip) {
        LatchSiteToL1();
        return Frame->Pointers.DispatcherLoopTop;
      }
      HostCode = CTXImpl->CacheArm64ECNativeTrampoline(Frame, GuestRip);
      if (!HostCode) {
        if (Thread->LastUncacheableNativeEC == GuestRip) {
          LatchSiteToL1();
        }
        return Frame->Pointers.DispatcherLoopTop;
      }
    } else
#endif
    {
      HostCode = CTXImpl->CompileBlock(Frame, GuestRip, 0);
      if (!HostCode) {
        return Frame->Pointers.DispatcherLoopTop;
      }
    }
    if (Thread->LookupCache->Shared != CodeBuffer->LookupCache.get()) {
      return HostCode;
    }
  }

  if (Thread->LookupCache->Shared->LinksFrozen.load(std::memory_order_relaxed)) {
    return HostCode;
  }

  if (!IsSiteLinkable()) {
    return HostCode;
  }

  auto lk_inval = GuardSignalDeferringSection<std::shared_lock>(CTXImpl->CodeInvalidationMutex, Thread);
  void* ClearGateAddr = nullptr;
  void* ClearBranchAddr = nullptr;
  {
    auto* SharedMap = Thread->LookupCache->Shared;
    auto ReadLk = SharedMap->AcquireReadLock();

    const auto& BlockList = SharedMap->BlockList;
    auto BlockIt = BlockList.find(GuestRip);
    if (Backend->CurrentCodeBuffer->Retired || BlockIt == BlockList.end() || BlockIt->second.HostCode != HostCode) {
      return Frame->Pointers.DispatcherLoopTop;
    }
    if (BlockIt->second.Counted) {
      return HostCode;
    }

    TryPublishPicLink(SharedMap, HostCode, ClearGateAddr, ClearBranchAddr);
  }

  if (ClearBranchAddr) {
    ARMEmitter::Emitter::ClearICache(ClearBranchAddr, 4);
  }
  if (ClearGateAddr) {
    ARMEmitter::Emitter::ClearICache(ClearGateAddr, 4);
  }

  return HostCode;
}

uint64_t Arm64JITCore::ExitFunctionLink(FEXCore::Core::CpuStateFrame* Frame, FEXCore::Context::ExitFunctionLinkData* Record) {
  auto Thread = Frame->Thread;
  bool TFSet = Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC];
  uintptr_t HostCode {};
  auto GuestRip = Record->GuestRIP;

  // Keep Frame->State.rip current so a deferred async signal fired at ExitFunctionLinkerAddress's
  // EmitPendingInterruptFaultCheck sees the exact target RIP rather than a stale earlier RIP.
  Frame->State.rip = GuestRip;

#ifdef ARCHITECTURE_arm64ec
  if (GuestRip < EC_CODE_BITMAP_MAX_ADDRESS && RtlIsEcCode(GuestRip)) {
    // The target was x86 code when this exit was made, and has been replaced by native code. Leave it to the dispatcher, which runs that.
    return Frame->Pointers.DispatcherLoopTop;
  }
#endif

  if (TFSet) {
    // If TF is set, the cache must be skipped as different code needs to be generated.
    return Frame->Pointers.DispatcherLoopTop;
  }

  auto* CTXImpl = static_cast<Context::ContextImpl*>(Thread->CTX);
  auto* Backend = static_cast<Arm64JITCore*>(Thread->CPUBackend.get());
  const auto RecordAddress = reinterpret_cast<uintptr_t>(Record);

  // Fast path: keep a single shared hold of CodeInvalidationMutex and GuestToHostMap::Lock
  // across target lookup and exit linking whenever the target block already exists in L3.
  {
    auto lk_inval = GuardSignalDeferringSection<std::shared_lock>(CTXImpl->CodeInvalidationMutex, Thread);
    const bool CanLink =
      Backend->IsAddressInCurrentCodeBuffer(RecordAddress) || Thread->CTX->GetCodeCache().IsAddressInMappedCodeBuffer(RecordAddress);

    if (!CanLink) {
      HostCode = Thread->LookupCache->FindBlock(Thread, GuestRip);
      if (HostCode) {
        return HostCode;
      }
    } else {
      void* ClearICacheAddr = nullptr;
      bool NeedsLocalCacheUpdate = false;
      uint64_t InlineCodePages[4];
      size_t InlineCodePageCount = 0;
      fextl::vector<uint64_t> OverflowCodePages;

      {
        auto* SharedMap = Thread->LookupCache->Shared;
        auto ReadLk = SharedMap->AcquireReadLock();
        const auto* Entry = SharedMap->FindBlock(GuestRip, ReadLk);
        if (Entry && Entry->HostCode) {
          if (Backend->CurrentCodeBuffer->Retired) {
            return Frame->Pointers.DispatcherLoopTop;
          }

          Entry->MarkUsed();
          HostCode = Entry->HostCode;

          if (!Entry->Counted && !SharedMap->LinksFrozen.load(std::memory_order_relaxed)) {
            // The blocks of this generation are not being copied yet; links can't be frozen while ReadLk is held.
            std::lock_guard LinksLk(SharedMap->BlockLinksLock);
            ClearICacheAddr = LinkBlockExit(*SharedMap, Record, HostCode);
          }

          if (Thread->LookupCache->LookupL1(GuestRip) != HostCode) {
            NeedsLocalCacheUpdate = true;
            const auto Pages = Entry->CodePages();
            if (Pages.size() <= std::size(InlineCodePages)) {
              InlineCodePageCount = Pages.size();
              std::copy(Pages.begin(), Pages.end(), InlineCodePages);
            } else {
              OverflowCodePages.assign(Pages.begin(), Pages.end());
            }
          }
        }
      }

      if (HostCode) {
        if (NeedsLocalCacheUpdate) {
          const std::span<const uint64_t> Pages = OverflowCodePages.empty() ? std::span<const uint64_t>(InlineCodePages, InlineCodePageCount) :
                                                                              std::span<const uint64_t>(OverflowCodePages);
          Thread->LookupCache->CacheBlockMappingNoLock(GuestRip, Pages, HostCode, false);
        }
        if (ClearICacheAddr) {
          // Flush icache outside BlockLinksLock and GuestToHostMap::Lock while still protected by CodeInvalidationMutex shared.
          ARMEmitter::Emitter::ClearICache(ClearICacheAddr, 4);
        }
        return HostCode;
      }
    }
  }

  // Slow path: target block not yet compiled.
  // Hold a reference to the code buffer, to avoid linking unmapped code if compilation triggers a recreation.
  {
    auto CodeBuffer = Backend->CurrentCodeBuffer;
    HostCode = CTXImpl->CompileBlock(Frame, GuestRip, 0);
    if (Thread->LookupCache->Shared != CodeBuffer->LookupCache.get()) {
      return HostCode;
    }
  }

  // No links are made while the blocks of this generation are being copied, see below. This exit gets here again and again until that is
  // done, so don't have it take the locks each time.
  if (HostCode && Thread->LookupCache->Shared->LinksFrozen.load(std::memory_order_relaxed)) {
    return HostCode;
  }

  // Only record links for callsites that live in the generation currently being written to or in a mapped code
  // cache file. A block of an older generation may still execute (e.g. after returning from a signal handler);
  // linking it would store a delinker for a callsite that outlives the generation's lookup data and its memory.
  if (!Backend->IsAddressInCurrentCodeBuffer(RecordAddress) && !Thread->CTX->GetCodeCache().IsAddressInMappedCodeBuffer(RecordAddress)) {
    return HostCode;
  }

  // Guard the LookupCache lock with the code invalidation mutex, to avoid issues with forking
  // and to prevent concurrent invalidation/retirement (which take CodeInvalidationMutex exclusively).
  auto lk_inval = GuardSignalDeferringSection<std::shared_lock>(CTXImpl->CodeInvalidationMutex, Thread);

  void* ClearICacheAddr = nullptr;
  {
    // Shared read lock on GuestToHostMap::Lock suffices to read BlockList safely without blocking
    // concurrent L3 lookup readers; BlockLinksLock serializes BlockLinks insertion and code patching.
    auto* SharedMap = Thread->LookupCache->Shared;
    auto ReadLk = SharedMap->AcquireReadLock();

    // CodeInvalidationMutex was dropped during CompileBlock. If RetireOldCodeBuffers ran meanwhile, this generation's
    // links get severed and its blocks copied elsewhere by ReuseRetiredBlock, so a branch patched in now would land
    // at a stale relative target in the copy. If invalidation ran, HostCode is gone. Either way, look the target up again.
    const auto& BlockList = SharedMap->BlockList;
    auto BlockIt = BlockList.find(GuestRip);
    if (Backend->CurrentCodeBuffer->Retired || BlockIt == BlockList.end() || BlockIt->second.HostCode != HostCode) {
      return Frame->Pointers.DispatcherLoopTop;
    }
    // The code of the second step replaces it soon, and is linked then.
    if (BlockIt->second.Counted) {
      return HostCode;
    }

    // The blocks of this generation are being copied into the next one (see ContextImpl::CarrySurvivingBlocks), which needs to know
    // every link they have. Run the target unlinked; this thread leaves the generation soon. The links can't be frozen while ReadLk is
    // held.
    if (SharedMap->LinksFrozen.load(std::memory_order_relaxed)) {
      return HostCode;
    }
    std::lock_guard LinksLk(SharedMap->BlockLinksLock);
    ClearICacheAddr = LinkBlockExit(*SharedMap, Record, HostCode);
  }

  if (ClearICacheAddr) {
    // Flush icache outside BlockLinksLock and GuestToHostMap::Lock while still protected by CodeInvalidationMutex shared.
    ARMEmitter::Emitter::ClearICache(ClearICacheAddr, 4);
  }

  return HostCode;
}

void Arm64JITCore::Op_NoOp(const IR::IROp_Header* IROp, IR::Ref Node) {}

void Arm64JITCore::Op_InlineConstant(const IR::IROp_Header* IROp, IR::Ref Node) {}

void Arm64JITCore::Op_InlineEntrypointOffset(const IR::IROp_Header* IROp, IR::Ref Node) {}

void Arm64JITCore::Op_GuestOpcode(const IR::IROp_Header* IROp, IR::Ref Node) {
  auto Op = IROp->C<IR::IROp_GuestOpcode>();
  // metadata
  DebugData->GuestOpcodes.push_back({static_cast<uint64_t>(Op->GuestEntryOffset), GetCursorAddress<uint8_t*>() - CodeData.BlockBegin,
                                     Op->CarryInverted, Op->PendingState, Op->RoundingInFCW});
}

void Arm64JITCore::Op_Jump(const IR::IROp_Header* IROp, IR::Ref Node) {
  const auto Op = IROp->C<IR::IROp_Jump>();

  EnsureAFPForTarget(Op->TargetBlock);
  PendingTargetLabel = JumpTarget(Op->TargetBlock);
}

Arm64JITCore::Arm64JITCore(FEXCore::Context::ContextImpl* ctx, FEXCore::Core::InternalThreadState* Thread)
  : CPUBackend(*ctx, Thread)
  , Arm64Emitter(ctx)
  , HostSupportsSVE128 {ctx->HostFeatures.SupportsSVE128()}
  , HostSupportsSVE256 {ctx->HostFeatures.SupportsSVE256()}
  , HostSupportsAVX256 {ctx->HostFeatures.SupportsAVX() && ctx->HostFeatures.SupportsSVE256()}
  , HostSupportsRPRES {ctx->HostFeatures.SupportsRPRES != 0 && ctx->HostFeatures.SupportsAFP != 0}
  , HostSupportsAFP {ctx->HostFeatures.SupportsAFP != 0}
  , HostLazyAFP {ctx->HostFeatures.SupportsAFP != 0 && ctx->HostFeatures.ProcessFeatures.LazyAFP != 0}
  , HostSupportsAPFLG {ctx->HostFeatures.SupportsAPFLG != 0}
  , HostSupportsSHA3 {ctx->HostFeatures.SupportsSHA3 != 0}
  , CTX {ctx}
  , TempCodeBufferAllocator(ctx->CPUBackendAllocator, 0) {

  RAPass = Thread->PassManager->GetPass<IR::RegisterAllocationPass>("RA");

  RAPass->AddRegisters(IR::RegClass::GPR, GeneralRegisters.size());
  for (size_t i = 0; i < GeneralRegisters.size(); ++i) {
    if (GeneralRegisters[i] == ARMEmitter::Reg::r30) {
      LRPhysReg = IR::PhysicalRegister(IR::RegClass::GPR, static_cast<uint8_t>(i));
      break;
    }
  }
  RAPass->AddRegisters(IR::RegClass::GPRFixed, StaticRegisters.size());
  RAPass->AddRegisters(IR::RegClass::FPR, GeneralFPRegisters.size());
  static_assert(IR::GetPinnedFPRBase(true) + IR::MaxPinnedFPRs <= 32, "Doesn't fit in PhysicalRegister");
  LOGMAN_THROW_A_FMT(StaticFPRegisters.size() == IR::GetPinnedFPRBase(CTX->Config.Is64BitMode) &&
                       GeneralFPRegisters.size() >= IR::MinDynamicFPRs &&
                       StaticFPRegisters.size() + GeneralFPRegisters.size() <= 32,
                     "Pinned registers don't fit");
  RAPass->AddRegisters(IR::RegClass::FPRFixed, StaticFPRegisters.size());
  RAPass->SetNumPairRegs(PairRegisters);
  const bool PairedRAXRDX = StaticRegisters.size() > X86State::REG_RDX && (StaticRegisters[X86State::REG_RAX].Idx() & 1U) == 0 &&
                            StaticRegisters[X86State::REG_RDX].Idx() == (StaticRegisters[X86State::REG_RAX].Idx() + 1U);
  RAPass->SetHasPairedRAXRDX(PairedRAXRDX);

  {
    // Set up pointers that the JIT needs to load

    // Common
    auto& Ptrs = ThreadState->CurrentFrame->Pointers;

    Ptrs.PrintValue = reinterpret_cast<uint64_t>(PrintValue);
    Ptrs.PrintVectorValue = reinterpret_cast<uint64_t>(PrintVectorValue);
    Ptrs.PrintMsgValue = reinterpret_cast<uint64_t>(PrintMsg);

    Ptrs.ThreadRemoveCodeEntryFromJIT = reinterpret_cast<uintptr_t>(&Context::ContextImpl::ThreadRemoveCodeEntryFromJit);
    Ptrs.MonoBackpatcherWrite = reinterpret_cast<uint64_t>(&Context::ContextImpl::MonoBackpatcherWrite);
    Ptrs.CPUIDObj = reinterpret_cast<uint64_t>(&CTX->CPUID);

    {
      FEXCore::Utils::MemberFunctionToPointerCast PMF(&FEXCore::CPUIDEmu::RunFunction);
      Ptrs.CPUIDFunction = PMF.GetConvertedPointer();
    }

    {
      FEXCore::Utils::MemberFunctionToPointerCast PMF(&FEXCore::CPUIDEmu::RunXCRFunction);
      Ptrs.XCRFunction = PMF.GetConvertedPointer();
    }

    {
      FEXCore::Utils::MemberFunctionToPointerCast PMF(&FEXCore::HLE::SyscallHandler::HandleSyscall);
      Ptrs.SyscallHandlerObj = reinterpret_cast<uint64_t>(CTX->SyscallHandler);
      Ptrs.SyscallHandlerFunc = PMF.GetVTableEntry(CTX->SyscallHandler);
    }
    Ptrs.ExitFunctionLink = reinterpret_cast<uintptr_t>(&Arm64JITCore::ExitFunctionLink);
    Ptrs.RDRANDFallback = reinterpret_cast<uint64_t>(RDRANDFallback);
    ThreadState->IndirectBranchLink = reinterpret_cast<uintptr_t>(&Arm64JITCore::IndirectBranchLink);
  }

  CurrentCodeBuffer = SharedCodeBuffers.GetLatest();
  ThreadState->LookupCache->Shared = CurrentCodeBuffer->LookupCache.get();
}

void Arm64JITCore::ClearCache() {
  // NOTE: Holding on to the reference here is required to ensure validity of the WriteLock mutex
  auto PrevCodeBuffer = CurrentCodeBuffer;
  auto lk = PrevCodeBuffer->LookupCache->AcquireWriteLock();

  auto CodeBuffer = AcquireNewSharedCodeBuffer();
  ThreadState->LookupCache->ChangeGuestToHostMapping(*PrevCodeBuffer, *CodeBuffer->LookupCache, lk);
}

Arm64JITCore::~Arm64JITCore() {}

void Arm64JITCore::EmitTFCheck() {
  ARMEmitter::ForwardLabel l_TFUnset;
  ARMEmitter::ForwardLabel l_TFBlocked;

  // Note that this needs to be before the below suspend checks, as X86 checks this flag immediately after executing an instruction.
  ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));

  (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &l_TFUnset);

  // X86 semantically checks TF after executing each instruction, so e.g. setting a context with TF set will execute a single instruction
  // and then raise an exception. However on the FEX side this is simpler to implement by checking at the start of each instruction, handle this by having bit 1 being unset in the flag state indicate that TF is blocked for a single instruction.
  (void)tbz(TMP1, 1, &l_TFBlocked);

  // Block TF for a single instruction when the frontend jumps to a new context by unsetting bit 1.
  and_(ARMEmitter::Size::i32Bit, TMP1, TMP1, ~(1 << 1));
  strb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));

  StoreSynchronousFaultData(
    {
      .ErrorRegister = 0,
      .Signal = Core::FAULT_SIGTRAP,
      .TrapNumber = X86State::X86_TRAPNO_DB,
      .si_code = 2,
    },
    ARMEmitter::Reg::zr);

  ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGTRAP));
  br(TMP1);

  (void)Bind(&l_TFBlocked);
  // If TF was blocked for this instruction, unblock it for the next.
  LoadConstant(ARMEmitter::Size::i32Bit, TMP1, 0b11);
  strb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
  (void)Bind(&l_TFUnset);
}

void Arm64JITCore::EmitPendingInterruptFaultCheck() {
  // Trigger a fault if there are any pending interrupts
  constexpr size_t InterruptPageOffset =
    offsetof(FEXCore::Core::InternalThreadState, InterruptFaultPage) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  if constexpr (InterruptPageOffset <= 32760) {
    str(ARMEmitter::XReg::zr, STATE, InterruptPageOffset);
  } else {
    // Need to use vector 128-bit store for this range.
    // Doesn't matter which register we use to store.
    str(ARMEmitter::QReg::q0, STATE, InterruptPageOffset);
  }
}

void Arm64JITCore::EmitSuspendInterruptCheck() {
#ifdef _WIN32
  static constexpr uint16_t SuspendMagic {0xCAFE};

  ldr(TMP2.W(), STATE_PTR(CpuStateFrame, SuspendDoorbell));
  ARMEmitter::ForwardLabel l_NoSuspend;
  (void)cbz(ARMEmitter::Size::i32Bit, TMP2, &l_NoSuspend);
  brk(SuspendMagic);
  (void)Bind(&l_NoSuspend);
#endif
}

void Arm64JITCore::EnsureAFPActive() {
  if (!HostLazyAFP || BlockAFPEnsured) {
    return;
  }
  BlockAFPEnsured = true;
  auto& Stub = PendingAFPColdStubs.emplace_back(PendingAFPColdStub {.PinnedFPRSlots = CurrentPinnedSlots});
  // Hot path: 2 instructions, not-taken branch when AFP is already active; preserves all RA regs (incl. LR) and NZCV.
  ldrb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  cbz_OrRestart(ARMEmitter::Size::i32Bit, TMP1, &Stub.ColdLabel);
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EnsureAFPForTarget(IR::OrderedNodeWrapper TargetBlock) {
  if (IsAFPEnsuredAtEntry(IR->GetOp<IR::IROp_CodeBlock>(TargetBlock)->ID)) {
    // Emits nothing if the current block has enabled it.
    EnsureAFPActive();
  }
}

void Arm64JITCore::MarkAvxHighDirty(uint16_t Mask) {
  if (HostSupportsAVX256) {
    return;
  }
  const uint16_t NeedSet = Mask & ~BlockAvxHighDirtyMask;
  if (NeedSet == 0) {
    return;
  }
  const uint32_t Offset = offsetof(FEXCore::Core::CpuStateFrame, AvxHighDirtyMask);
  if (NeedSet == 0xFFFFU || static_cast<uint16_t>(BlockAvxHighDirtyMask | NeedSet) == 0xFFFFU) {
    movz(ARMEmitter::Size::i32Bit, TMP1, 0xFFFFU);
    strh(TMP1.W(), STATE, Offset);
  } else {
    ldrh(TMP1.W(), STATE, Offset);
    if (ARMEmitter::Emitter::IsImmLogical(NeedSet, 32)) {
      orr(ARMEmitter::Size::i32Bit, TMP1, TMP1, NeedSet);
    } else {
      movz(ARMEmitter::Size::i32Bit, TMP2, NeedSet);
      orr(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP2);
    }
    strh(TMP1.W(), STATE, Offset);
  }
  BlockAvxHighDirtyMask |= NeedSet;
  BlockAvxHighCleanMask &= ~NeedSet;
}

void Arm64JITCore::EmitAvxHighZeroStores(uint16_t Mask) {
  constexpr uint32_t BaseOffset = offsetof(FEXCore::Core::CPUState, avx_high);
  const uint16_t FullMask = CTX->Config.Is64BitMode ? 0xFFFFU : 0x00FFU;
  if (CTX->HostFeatures.PreferZVAForVZero && (Mask == FullMask || Mask == 0xFFFFU)) {
    const uint32_t Size = (Mask == 0xFFFFU) ? sizeof(FEXCore::Core::CPUState::avx_high)
                                            : (sizeof(FEXCore::Core::CPUState::avx_high) / 2U);
    EmitContextClearStores(BaseOffset, Size);
    return;
  }

  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  for (uint32_t i = 0; i < 16;) {
    if (i + 1 < 16 && (Mask & (3U << i)) == (3U << i)) {
      stp<ARMEmitter::IndexType::OFFSET>(VTMP1.Q(), VTMP1.Q(), STATE.R(), BaseOffset + i * 16U);
      i += 2;
    } else if (Mask & (1U << i)) {
      str(VTMP1.Q(), STATE.R(), BaseOffset + i * 16U);
      ++i;
    } else {
      ++i;
    }
  }
}

void Arm64JITCore::EmitClearAvxHighDirtyMaskBits(uint16_t Mask) {
  const uint32_t Offset = offsetof(FEXCore::Core::CpuStateFrame, AvxHighDirtyMask);
  if (Mask == 0xFFFFU) {
    strh(ARMEmitter::WReg::zr, STATE, Offset);
    return;
  }
  ldrh(TMP1.W(), STATE, Offset);
  const uint32_t InvMask = ~static_cast<uint32_t>(Mask);
  if (ARMEmitter::Emitter::IsImmLogical(InvMask, 32)) {
    and_(ARMEmitter::Size::i32Bit, TMP1, TMP1, InvMask);
  } else {
    movz(ARMEmitter::Size::i32Bit, TMP2, Mask);
    bic(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP2);
  }
  strh(TMP1.W(), STATE, Offset);
}

void Arm64JITCore::EmitClearAvxHigh(uint16_t Mask) {
  if (HostSupportsAVX256) {
    return;
  }
  Mask &= ~BlockAvxHighCleanMask;
  if (Mask == 0) {
    return;
  }

  const uint16_t KnownDirty = Mask & BlockAvxHighDirtyMask;
  const uint16_t Unknown = Mask & ~BlockAvxHighDirtyMask;

  if (KnownDirty != 0) {
    EmitAvxHighZeroStores(KnownDirty);
    // Clear AvxHighDirtyMask bits AFTER the stores so any mid-clear signal remains conservative.
    if (static_cast<uint16_t>(KnownDirty | BlockAvxHighCleanMask) == 0xFFFFU) {
      strh(ARMEmitter::WReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, AvxHighDirtyMask));
    } else {
      EmitClearAvxHighDirtyMaskBits(KnownDirty);
    }
    BlockAvxHighDirtyMask &= ~KnownDirty;
    BlockAvxHighCleanMask |= KnownDirty;
  }

  if (Unknown == 0) {
    return;
  }

  // Common case (128-bit VEX zero-flush & vzeroupper): emit an NZCV-, LR-, and RA-preserving
  // 2-4 instruction not-taken guard inline and keep zero stores out-of-line.
  auto& Stub = PendingAvxHighClearStubs.emplace_back(PendingAvxHighClearStub {
    .Mask = Unknown,
    .PinnedFPRSlots = CurrentPinnedSlots,
  });

  const uint32_t Offset = offsetof(FEXCore::Core::CpuStateFrame, AvxHighDirtyMask);
  ldrh(TMP1.W(), STATE, Offset);
  if (Unknown == 0xFFFFU || static_cast<uint16_t>(Unknown | BlockAvxHighCleanMask) == 0xFFFFU) {
    cbnz_OrRestart(ARMEmitter::Size::i32Bit, TMP1, &Stub.ColdLabel);
  } else if (std::has_single_bit(Unknown)) {
    tbnz_OrRestart(TMP1, std::countr_zero(Unknown), &Stub.ColdLabel);
  } else if (ARMEmitter::Emitter::IsImmLogical(Unknown, 32)) {
    and_(ARMEmitter::Size::i32Bit, TMP1, TMP1, Unknown);
    cbnz_OrRestart(ARMEmitter::Size::i32Bit, TMP1, &Stub.ColdLabel);
  } else {
    movz(ARMEmitter::Size::i32Bit, TMP2, Unknown);
    and_(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP2);
    cbnz_OrRestart(ARMEmitter::Size::i32Bit, TMP1, &Stub.ColdLabel);
  }
  BindOrRestart(&Stub.ResumeLabel);
  BlockAvxHighCleanMask |= Unknown;
}

void Arm64JITCore::EmitContextClearStores(uint32_t Offset, uint32_t Size) {
  if (CTX->HostFeatures.PreferZVAForVZero) {
    for (size_t i = 0; i < Size; i += 64) {
      add(ARMEmitter::Size::i64Bit, TMP1, STATE.R(), Offset + i);
      dc(ARMEmitter::DataCacheOperation::ZVA, TMP1);
    }
  } else {
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
    for (size_t i = 0; i < Size; i += 32) {
      stp<ARMEmitter::IndexType::OFFSET>(VTMP1.Q(), VTMP1.Q(), STATE.R(), Offset + i);
    }
  }
}

void Arm64JITCore::EmitEntryPoint(bool CheckTF, bool EmitSuspendCheck) {
  if (HotCount) {
    // Threads that enter at the same time can lose a count, which doesn't matter. Has to preserve the flags.
    adr_OrRestart(TMP1, &EntryCount);
    ldr(TMP2.W(), TMP1, 0);
    cbz_OrRestart(ARMEmitter::Size::i32Bit, TMP2, &CountUsedUp);
    sub(ARMEmitter::Size::i32Bit, TMP2, TMP2, 1);
    str(TMP2.W(), TMP1, 0);
  }

  if (CheckTF) {
    EmitTFCheck();
  }

  if (SpillSlots) {
    const auto TotalSpillSlotsSize = SpillSlots * GetSpillSlotSize();

    if (ARMEmitter::IsImmAddSub(TotalSpillSlotsSize)) {
      sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, TotalSpillSlotsSize);
    } else {
      LoadConstant(ARMEmitter::Size::i64Bit, TMP1, TotalSpillSlotsSize);
      sub(ARMEmitter::Size::i64Bit, ARMEmitter::XReg::rsp, ARMEmitter::XReg::rsp, TMP1, ARMEmitter::ExtendedType::LSL_64, 0);
    }
  }

  if (EmitSuspendCheck) {
    EmitSuspendInterruptCheck();
  }
}


CodeBuffer::CodeBufferAllocation Arm64JITCore::AllocateCodeBufferInSharedCache(size_t Size) {
  CodeBuffer::CodeBufferAllocation AllocatedInfo {};
  LOGMAN_THROW_A_FMT(CurrentCodeBuffer->LookupCache.get() == ThreadState->LookupCache->Shared, "INVARIANT VIOLATED: SharedLookupCache "
                                                                                               "doesn't match up!\n");
  // Bring CodeBuffer up to date
  UpdateCodeBuffer();

  // Attempt to allocate a buffer from the SharedCodeBuffers.
  while (AllocatedInfo.BufferAllocationOffset == nullptr) {
    AllocatedInfo = CurrentCodeBuffer->AtomicAllocateBuffer(Size);

    if (AllocatedInfo.BufferAllocationOffset == nullptr) {
      // If it didn't fit then clear the buffer and try again.
      // This has the possibility of migrating the SharedCodeBuffer. See above in `Arm64JITCore::ClearCache()`
      CTX->ClearCodeCache(ThreadState);
      continue;
    }
  }

  if (!CTX->CodeCache.IsGeneratingCache && CTX->CanCarryBlocks()) {
    SharedCodeBuffers.RequestNextIfNearlyFull(*CurrentCodeBuffer);
  }

  return AllocatedInfo;
}

// If a store hits the page of its own block and that has PendingState, the fault handler lets the block go on to its next interrupt check,
// with the page not protected anymore. If a second store changed the code on the way there, nothing would notice that, and the old
// instructions behind it would run. So keep PendingState only where no path to the next check has another store, or anything else after
// which the thread can see changed code.
void Arm64JITCore::ClearPendingStateBeforeStores() {
  // For each block if there is a store between its start and the next check. Go backwards in emission order, so that this is known
  // for jump targets. Without a check only loops inside of an instruction jump backwards. Expect a store in those.
  StoresBeforeCheck.assign(IR->GetHeader()->BlockCount, 1);
  for (auto BlockIt = BlockLayout.OrderedBlocks.rbegin(); BlockIt != BlockLayout.OrderedBlocks.rend(); ++BlockIt) {
    const auto Block = BlockIt->BlockOp;
    if (Block->Last == Block->Begin) {
      continue;
    }

    auto StoresAfterJump = [&](IR::OrderedNodeWrapper Target) -> bool {
      const auto TargetBlock = IR->GetOp<IR::IROp_CodeBlock>(Target);
      return !StartsWithInterruptCheck(TargetBlock) && StoresBeforeCheck[TargetBlock->ID];
    };

    // Stores of guest instructions behind the current one, and of the rest of the current one
    bool LaterStores = false;
    bool OwnStores = false;
    bool InCall = false;

    const auto Begin = IR->at(Block->Begin);
    for (auto CodeIt = IR->at(Block->Last); CodeIt != Begin; --CodeIt) {
      const auto IROp = CodeIt().Header;
      switch (IROp->Op) {
      case IR::OP_JUMP: LaterStores = StoresAfterJump(IROp->C<IR::IROp_Jump>()->TargetBlock); break;
      case IR::OP_CONDJUMP: {
        const auto Op = IROp->C<IR::IROp_CondJump>();
        LaterStores = StoresAfterJump(Op->TrueBlock) || StoresAfterJump(Op->FalseBlock);
        break;
      }
      case IR::OP_SWITCHJUMP: {
        const auto Op = IROp->C<IR::IROp_SwitchJump>();
        LaterStores = StoresAfterJump(Op->FallbackBlock);
        for (const auto Target : IR->GetSwitchJumpTargets(Op)) {
          LaterStores |= StoresAfterJump(Target);
        }
        break;
      }
      case IR::OP_EXITFUNCTION:
        // All code that can run next starts with a check.
        LaterStores = OwnStores = false;
        InCall = IROp->C<IR::IROp_ExitFunction>()->Hint == IR::BranchHint::Call;
        break;
      case IR::OP_SYSCALL:
      case IR::OP_THUNK:
        // The rest of the block only leaves it, and the next code starts with a check.
        LaterStores = OwnStores = false;
        break;
      case IR::OP_GUESTOPCODE:
        if (LaterStores) {
          IROp->CW<IR::IROp_GuestOpcode>()->PendingState = false;
        }
        LaterStores |= OwnStores;
        OwnStores = InCall = false;
        break;
      case IR::OP_PUSH:
        if (InCall) {
          // The return address of a call that leaves the block. Nothing runs between this store and the check.
          InCall = false;
          break;
        }
        OwnStores = true;
        break;
      case IR::OP_STOREMEM:
        // The end of a block stores x87 registers to the context with this as well.
        OwnStores |= !IROp->C<IR::IROp_StoreMem>()->ToContext;
        break;
      default: OwnStores |= IR::CodeMayChange(IROp->Op); break;
      }
    }
    StoresBeforeCheck[Block->ID] = LaterStores || OwnStores;
  }
}

bool Arm64JITCore::BlockHasEntryPointPrologue(const IR::IROp_CodeBlock* Block) const {
  if (!Block->EntryPoint) {
    return false;
  }
  if (HotCount != 0 || CompilingCheckTF || SpillSlots != 0) {
    return true;
  }
#ifdef _WIN32
  const bool IsCallLoopHeader = SuspendAnalysis.IsCallLoopBackEdgeTarget[Block->ID] != 0;
  const bool IsLeafDAG = SuspendAnalysis.IsPureLeafRetDAG;
  const bool IsCallReturn = SuspendAnalysis.IsCallReturnBlock[Block->ID] != 0;
  return !(IsCallLoopHeader || IsLeafDAG || IsCallReturn);
#else
  return false;
#endif
}

bool Arm64JITCore::ShouldInvertCondJump(uint32_t BlockID, const IR::IROp_CondJump* Op) const {
  if (!CanInvertCondJump(Op)) {
    return false;
  }
  const auto* TrueBlock = IR->GetOp<IR::IROp_CodeBlock>(Op->TrueBlock);
  const auto* FalseBlock = IR->GetOp<IR::IROp_CodeBlock>(Op->FalseBlock);
  if (TrueBlock->ID == FalseBlock->ID) {
    return false;
  }
  const uint32_t NextID = BlockLayout.GetNextBlockID(BlockID);
  if (TrueBlock->ID != NextID || FalseBlock->ID == NextID) {
    return false;
  }
  return !BlockHasEntryPointPrologue(TrueBlock);
}

Arm64JITCore::PendingOpStub& Arm64JITCore::AddOpStub(OpType Emit, const IR::IROp_Header* IROp, IR::Ref Node) {
  return PendingOpStubs.emplace_back(PendingOpStub {
    .Emit = Emit,
    .IROp = IROp,
    .Node = Node,
    .GuestOpcode = DebugData->GuestOpcodes.back(),
    .PinnedFPRSlots = CurrentPinnedSlots,
  });
}

void Arm64JITCore::UpdatePinnedVectorRange(uint64_t PinnedSlots) {
  if (PinnedSlots == CurrentPinnedSlots) {
    return;
  }

  const uint32_t Offset = GetCursorOffset();
  if (CurrentPinnedSlots != 0) {
    PinnedVectorRanges.back().HostEnd = Offset;
  }
  if (PinnedSlots != 0) {
    auto& Range = PinnedVectorRanges.emplace_back(JITPinnedVectorRange {.HostBegin = Offset});
    for (; Range.Count < IR::MaxPinnedFPRs && ((PinnedSlots >> (Range.Count * 8)) & 0xFF) != 0; ++Range.Count) {
      Range.Slot[Range.Count] = ((PinnedSlots >> (Range.Count * 8)) & 0xFF) - 1;
      Range.VReg[Range.Count] = GetVReg(IR::PhysicalRegister(IR::RegClass::FPRFixed, StaticFPRegisters.size() + Range.Count)).Idx();
    }
  }
  CurrentPinnedSlots = PinnedSlots;
}

CPUBackend::CompiledCode Arm64JITCore::EmitJITCode(uint64_t Entry, uint64_t Size, bool SingleInst, const FEXCore::IR::IRListView* IR,
                                                   FEXCore::Core::DebugData* DebugData, bool CheckTF, uint32_t HotCount) {
  FEXCORE_PROFILE_SCOPED("Arm64::EmitJITCode");
  this->HotCount = HotCount;
  CompilingCheckTF = CheckTF;

  const auto PrevNumAllocations = Relocations.size();

  this->Entry = Entry;
  this->DebugData = DebugData;
  this->IR = IR;
  RequiresFarARM64Jumps = false;
  SSANodeMultiplier = 24;

  ComputeBlockLayoutOrder(*IR, BlockLayout, HostLazyAFP);

  if (CTX->Config.NeedsPendingInterruptFaultCheck) {
    const uint32_t BlockCount = IR->GetHeader()->BlockCount;
    IsBackEdgeTarget.assign(BlockCount, 0);
    // ComputeBlockLayoutOrder guarantees all edges in a fully reachable DAG go strictly forward
    // in LayoutPos (Invariant 5), so skip the CFG terminator walk whenever no loops or unreachable
    // blocks exist. Otherwise reuse BlockLayout.LayoutPos directly without copying BlockOrder.
    const bool IsPureReachableDAG = BlockCount == 1 || (BlockLayout.UniqueHeaders.empty() && BlockLayout.PostOrder.size() == BlockCount);
    if (!IsPureReachableDAG) {
      auto MarkIfBackEdge = [&](IR::OrderedNodeWrapper DstWrapper, uint32_t SrcOrder) {
        auto DstBlock = IR->GetOp<FEXCore::IR::IROp_CodeBlock>(DstWrapper);
        if (BlockLayout.LayoutPos[DstBlock->ID] <= SrcOrder) {
          IsBackEdgeTarget[DstBlock->ID] = 1;
        }
      };

      for (const auto& LayoutEntry : BlockLayout.OrderedBlocks) {
        auto BlockIROp = LayoutEntry.BlockOp;
        const uint32_t SrcOrder = BlockLayout.LayoutPos[BlockIROp->ID];
        if (BlockIROp->Last == BlockIROp->Begin) {
          continue;
        }
        auto CodeLast = IR->at(BlockIROp->Last);
        auto [LastNode, LastOp] = CodeLast();
        if (LastOp->Op == IR::OP_ENDBLOCK) {
          --CodeLast;
        }
        auto [ExitNode, ExitOp] = CodeLast();
        if (ExitOp->Op == IR::OP_JUMP) {
          MarkIfBackEdge(ExitOp->C<IR::IROp_Jump>()->TargetBlock, SrcOrder);
        } else if (ExitOp->Op == IR::OP_CONDJUMP) {
          auto CondJumpOp = ExitOp->C<IR::IROp_CondJump>();
          MarkIfBackEdge(CondJumpOp->TrueBlock, SrcOrder);
          MarkIfBackEdge(CondJumpOp->FalseBlock, SrcOrder);
        } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
          auto SwitchJumpOp = ExitOp->C<IR::IROp_SwitchJump>();
          MarkIfBackEdge(SwitchJumpOp->FallbackBlock, SrcOrder);
          for (const auto Target : IR->GetSwitchJumpTargets(SwitchJumpOp)) {
            MarkIfBackEdge(Target, SrcOrder);
          }
        }
      }
    }

    if (IR->GetHeader()->HasPendingState) {
      ClearPendingStateBeforeStores();
    }
  }

#ifdef _WIN32
  AnalyzeMultiblockSuspend(
    IR, Entry, SingleInst, CheckTF, Context::BLOCK_DEBUGGING,
    [](uint64_t InlineRIP) -> bool {
#ifdef ARCHITECTURE_arm64ec
      return InlineRIP < EC_CODE_BITMAP_MAX_ADDRESS && RtlIsEcCode(InlineRIP);
#else
      (void)InlineRIP;
      return false;
#endif
    },
    BlockOrder, SuspendAnalysis);
#endif

  // Prepare restart via long jump in case branch encoding fails.
  // This uses UncheckedLongJump since we don't implement std::longjmp in WoA setups
  switch (static_cast<RestartOptions::Control>(FEXCore::UncheckedLongJump::SetJump(ThreadState->RestartJump))) {
  case RestartOptions::Control::Incoming:
    // Nothing
    break;
  case RestartOptions::Control::EnableFarARM64Jumps: RequiresFarARM64Jumps = true; break;
  case RestartOptions::Control::NeedsLargerJITSpace:
    // Get rid of the claimed buffer immediately, we can't fit in it at all.
    TempCodeBufferAllocator.UnclaimBuffer();
    SSANodeMultiplier *= 2;
    break;
  default: LOGMAN_MSG_A_FMT("Unhandled Arm64 restart condition!");
  }

  uint32_t SSACount = IR->GetSSACount();
  const uint32_t BlockCount = IR->GetHeader()->BlockCount;
  if (JumpTargets.size() < BlockCount) {
    JumpTargets.resize(BlockCount);
  }
  for (uint32_t i = 0; i < BlockCount; ++i) {
    JumpTargets[i].Reset();
  }
  HasMultipleBlocks = BlockCount > 1;
  if (HasMultipleBlocks) {
    if (CallReturnTargets.size() < BlockCount) {
      CallReturnTargets.resize(BlockCount);
    }
    for (uint32_t i = 0; i < BlockCount; ++i) {
      CallReturnTargets[i].Reset();
    }
  }
  OnlyBlockReturnTarget.Reset();
  PendingJumpThunks.clear();
  PendingAFPColdStubs.clear();
  PendingAvxHighClearStubs.clear();
#ifdef ARCHITECTURE_arm64ec
  PendingQPCFallbackStubs.clear();
  PendingInlineFastLeafFallbackStubs.clear();
#endif
  PendingRetMissStubs.clear();
  PendingL1ColdStubs.clear();
  PendingIndirectPicStubs.clear();
  PendingOpStubs.clear();
  CurrentOpStub = nullptr;
  PendingDivideErrorStubs.clear();
  PendingCodeChangedStubs.clear();
  PendingFloatFlagsStubs.clear();
  CurrentPinnedSlots = 0;
  PinnedVectorRanges.clear();
#ifdef _WIN32
  PendingExternalEntryStubs.clear();
#endif
  EntryCount = {};
  EntryRIP = {};
  CountUsedUp = {};
  BlockAFPEnsured = false;
  BlockAvxHighDirtyMask = 0;
  BlockAvxHighCleanMask = 0;
  RoundingSkipStubReg = ARMEmitter::Reg::zr;
  BlockHasArm64ECFastLeaf = false;
  BlockSkipDiskCache = false;
  Relocations.resize(PrevNumAllocations, FEXCore::CPU::Relocation::Default()); // Discard any relocations generated from a previous attempt

  CodeData.EntryPoints.clear();
  CodeData.ExtraCodePages.clear();
  DebugData->GuestOpcodes.clear();
  DebugData->Subblocks.clear();

  // Fairly excessive buffer range to make sure we don't overflow
  // One page baseline, plus SSANodeMultipler bytes, plus another page for guard page.
  const uint32_t DesiredBufferRange = AlignUp(FEXCore::Utils::FEX_PAGE_SIZE * 2 + SSACount * SSANodeMultiplier, FEXCore::Utils::FEX_PAGE_SIZE);

  // JIT output is first written to a temporary buffer and later relocated to the CodeBuffer.
  // This minimizes lock contention of CodeBufferWriteMutex.
  auto TempCodeBufferInfo = TempCodeBufferAllocator.ReownOrClaimBufferWithSize(DesiredBufferRange);
  auto TempCodeBuffer = TempCodeBufferInfo.Ptr;
  const uint32_t UsableBufferRange = TempCodeBufferInfo.Size - FEXCore::Utils::FEX_PAGE_SIZE;

  SetBuffer(TempCodeBuffer, UsableBufferRange);

  ThreadState->JITGuardPage = reinterpret_cast<uintptr_t>(TempCodeBuffer) + UsableBufferRange;
  ThreadState->JITGuardOverflowArgument = FEXCore::ToUnderlying(RestartOptions::Control::NeedsLargerJITSpace);

  CodeData.BlockBegin = GetCursorAddress<uint8_t*>();
  LOGMAN_THROW_A_FMT(GetCursorOffset() == 0, "Needs to be zero");

  // Put the code header at the start of the data block.
  // JITCodeHeader* is recovered lock-free from HostPC via CodeBuffer::BlockStartBitmap.
  JITCodeHeader* CodeHeader = GetCursorAddress<JITCodeHeader*>();
  CursorIncrement(sizeof(JITCodeHeader));

  auto CodeBegin = GetCursorAddress<uint8_t*>();

  if (HotCount) {
    (void)Bind(&EntryCount);
    dc32(HotCount);
    (void)Bind(&EntryRIP);
    dc64(Entry);
  }

  // AAPCS64
  // r30      = LR
  // r29      = FP
  // r19..r28 = Callee saved
  // r18      = Platform Register (Matters if we target Windows or iOS)
  // r16..r17 = Inter-procedure scratch
  //  r9..r15 = Temp
  //  r8      = Indirect Result
  //  r0...r7 = Parameter/Results
  //
  //  FPRS:
  //  v8..v15 = (lower 64bits) Callee saved

  // Our allocation:
  // X0 = ThreadState
  // X1 = MemBase
  //
  // X1-X3 = Temp
  // X4-r18 = RA

  SpillSlots = IR->SpillSlots();

  PendingTargetLabel = nullptr;
  PendingCallReturnTargetLabel = nullptr;
  ZeroWrittenBySub = nullptr;

  // LazyAFP: find the blocks that every jump enters with AFP enabled, so that loops don't check it in each iteration.
  LazyAFP.EnsuredAtEntry.clear();
  if (HostLazyAFP && IR->GetHeader()->HasLazyAFPOps && IR->GetHeader()->BlockCount > 1) {
    AnalyzeLazyAFP(
      *IR,
      [&](uint32_t ID) {
#ifdef _WIN32
        // These blocks start with a suspend check, which can leave the JIT.
        return CheckTF || !SuspendAnalysis.IsCallLoopBackEdgeTarget[ID];
#else
        return true;
#endif
      },
      [&](uint32_t BlockID, const IR::IROp_CondJump* Op) { return ShouldInvertCondJump(BlockID, Op); }, LazyAFP);
  }

  // Forward-CFG AvxHighCleanMask propagation: a non-EntryPoint block whose predecessors have all
  // already been emitted inherits the intersection of their exit BlockAvxHighCleanMask, eliding
  // redundant per-block ClearAvxHigh guards in dominated internal blocks.
  fextl::vector<fextl::vector<uint32_t>> AvxHighBlockPreds;
  fextl::vector<uint8_t> AvxHighBlockVisited;
  fextl::vector<uint16_t> AvxHighBlockExitCleanMask;
  if (!HostSupportsAVX256 && IR->GetHeader()->HasAVXHigh && BlockCount > 1) {
    AvxHighBlockPreds.resize(BlockCount);
    AvxHighBlockVisited.assign(BlockCount, 0);
    AvxHighBlockExitCleanMask.assign(BlockCount, 0);
    for (const auto& LayoutEntry : BlockLayout.OrderedBlocks) {
      const auto* BlockOp = LayoutEntry.BlockOp;
      const uint32_t PredID = BlockOp->ID;
      if (BlockOp->Last == BlockOp->Begin) {
        continue;
      }
      auto CodeLast = IR->at(BlockOp->Last);
      auto [LastNode, LastOp] = CodeLast();
      if (LastOp->Op == IR::OP_ENDBLOCK) {
        --CodeLast;
      }
      auto [ExitNode, ExitOp] = CodeLast();
      if (ExitOp->Op == IR::OP_JUMP) {
        const uint32_t DstID = IR->GetOp<IR::IROp_CodeBlock>(ExitOp->C<IR::IROp_Jump>()->TargetBlock)->ID;
        AvxHighBlockPreds[DstID].push_back(PredID);
      } else if (ExitOp->Op == IR::OP_CONDJUMP) {
        const auto* CJ = ExitOp->C<IR::IROp_CondJump>();
        const uint32_t TrueID = IR->GetOp<IR::IROp_CodeBlock>(CJ->TrueBlock)->ID;
        const uint32_t FalseID = IR->GetOp<IR::IROp_CodeBlock>(CJ->FalseBlock)->ID;
        AvxHighBlockPreds[TrueID].push_back(PredID);
        if (FalseID != TrueID) {
          AvxHighBlockPreds[FalseID].push_back(PredID);
        }
      } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
        const auto* SJ = ExitOp->C<IR::IROp_SwitchJump>();
        AvxHighBlockPreds[IR->GetOp<IR::IROp_CodeBlock>(SJ->FallbackBlock)->ID].push_back(PredID);
        for (const auto Target : IR->GetSwitchJumpTargets(SJ)) {
          AvxHighBlockPreds[IR->GetOp<IR::IROp_CodeBlock>(Target)->ID].push_back(PredID);
        }
      }
    }
  }

  for (const auto& LayoutEntry : BlockLayout.OrderedBlocks) {
    auto* BlockIROp = LayoutEntry.BlockOp;
    CurrentEmittedBlockID = BlockIROp->ID;
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_THROW_A_FMT(BlockIROp->Header.Op == IR::OP_CODEBLOCK, "IR type failed to be a code block");
#endif
    BlockAFPEnsured = IsAFPEnsuredAtEntry(BlockIROp->ID);
    BlockAvxHighDirtyMask = 0;
    BlockAvxHighCleanMask = 0;
    if (!AvxHighBlockPreds.empty() && !BlockIROp->EntryPoint && !AvxHighBlockPreds[BlockIROp->ID].empty()
#ifdef _WIN32
        && (CheckTF || !SuspendAnalysis.IsCallLoopBackEdgeTarget[BlockIROp->ID])
#endif
        && !(CTX->Config.NeedsPendingInterruptFaultCheck && StartsWithInterruptCheck(BlockIROp))) {
      bool AllPredsVisited = true;
      uint16_t CommonClean = 0xFFFFU;
      for (const uint32_t PredID : AvxHighBlockPreds[BlockIROp->ID]) {
        if (!AvxHighBlockVisited[PredID]) {
          AllPredsVisited = false;
          break;
        }
        CommonClean &= AvxHighBlockExitCleanMask[PredID];
      }
      if (AllPredsVisited) {
        BlockAvxHighCleanMask = CommonClean;
      }
    }
    RoundingSkipStubReg = ARMEmitter::Reg::zr;

    auto BlockStartHostCode = GetCursorAddress<uint8_t*>();
    {
      const auto Target = &JumpTargets[BlockIROp->ID];

      // if there's a pending branch, and it is not fall-through
      if (PendingTargetLabel && PendingTargetLabel != Target) {
        b_OrRestart(PendingTargetLabel);
        PendingTargetLabel = nullptr;
      }
      UpdatePinnedVectorRange(BlockIROp->PinnedFPRSlots);

      if (BlockIROp->EntryPoint) {
        LOGMAN_THROW_A_FMT(CurrentPinnedSlots == 0, "EntryPoint must not have pinned vector state");
        uint64_t BlockStartRIP = Entry + BlockIROp->GuestEntryOffset;

#ifdef _WIN32
        const bool IsCallLoopHeader = !CheckTF && SuspendAnalysis.IsCallLoopBackEdgeTarget[BlockIROp->ID];
        const bool IsLeafDAG = !CheckTF && SuspendAnalysis.IsPureLeafRetDAG;
        const bool IsCallReturn = !CheckTF && SuspendAnalysis.IsCallReturnBlock[BlockIROp->ID];
        const bool EmitSuspend = !(IsCallLoopHeader || IsLeafDAG || IsCallReturn);
        const bool WillEmitEntryPoint = CheckTF || SpillSlots != 0 || EmitSuspend;
#else
        const bool WillEmitEntryPoint = CheckTF || SpillSlots != 0;
#endif

        auto* ReturnTarget = HasMultipleBlocks ? &CallReturnTargets[BlockIROp->ID] : &OnlyBlockReturnTarget;
        if (PendingTargetLabel) {
          // If there is a fallthrough branch to this block, skip over the entrypoint code
          // (no branch needed when EmitEntryPoint emits 0 bytes).
          if (WillEmitEntryPoint) {
            b_OrRestart(Target);
          }
        } else if (PendingCallReturnTargetLabel && PendingCallReturnTargetLabel != ReturnTarget) {
          // If we just emitted a call, but the block we're now emitting is not the return block so don't fallthrough.
          b_OrRestart(PendingCallReturnTargetLabel);
        }
        PendingCallReturnTargetLabel = nullptr;

        BindOrRestart(ReturnTarget);
        DebugData->GuestOpcodes.push_back({BlockIROp->GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});

#ifdef _WIN32
        if (IsCallLoopHeader) {
          // Defer SuspendDoorbell check to BindOrRestart(Target) directly below so both
          // initial entry and back-edges of loops calling pure leaf-RET DAGs execute a
          // single suspend check without duplicating it.
          CodeData.EntryPoints.emplace_back(BlockStartRIP, GetCursorAddress<uint8_t*>());
          EmitEntryPoint(false, /*EmitSuspendCheck=*/false);
        } else if (IsLeafDAG) {
          // Pure leaf-RET DAG multiblock: bounded straight-line/forward-only execution
          // ending in RET (or native EC exit / syscall / break). Skip SuspendDoorbell at
          // entry; forged push+ret loops are guarded in PendingRetMissStubs.
          CodeData.EntryPoints.emplace_back(BlockStartRIP, GetCursorAddress<uint8_t*>());
          EmitEntryPoint(false, /*EmitSuspendCheck=*/false);
        } else if (IsCallReturn) {
          // Internal CallRetStack fast return path: skip EmitSuspendInterruptCheck (callee
          // already checked) and emit 0 instructions when SpillSlots == 0. External entries
          // into this RIP route through a cold stub at the end of the multiblock that checks
          // SuspendDoorbell and branches back here.
          EmitEntryPoint(false, /*EmitSuspendCheck=*/false);
          PendingExternalEntryStubs.push_back({
            .GuestRIP = BlockStartRIP,
            .GuestEntryOffset = BlockIROp->GuestEntryOffset,
            .InternalTarget = (SpillSlots == 0) ? Target : ReturnTarget,
          });
        } else {
          CodeData.EntryPoints.emplace_back(BlockStartRIP, GetCursorAddress<uint8_t*>());
          EmitEntryPoint(CheckTF);
        }
#else
        CodeData.EntryPoints.emplace_back(BlockStartRIP, GetCursorAddress<uint8_t*>());
        EmitEntryPoint(CheckTF);
#endif
      }

      if (PendingCallReturnTargetLabel) {
        // If there is still a pending call return target, then the block we're emitting is not the return block so don't fallthrough.
        b_OrRestart(PendingCallReturnTargetLabel);
        PendingCallReturnTargetLabel = nullptr;
      }
      PendingTargetLabel = nullptr;

      BindOrRestart(Target);

#ifdef _WIN32
      if (!CheckTF && SuspendAnalysis.IsCallLoopBackEdgeTarget[BlockIROp->ID]) {
        if (!BlockIROp->EntryPoint) {
          DebugData->GuestOpcodes.push_back({BlockIROp->GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
        }
        EmitSuspendInterruptCheck();
      }
#endif

      if (CTX->Config.NeedsPendingInterruptFaultCheck && StartsWithInterruptCheck(BlockIROp)) {
        if (!BlockIROp->EntryPoint) {
          DebugData->GuestOpcodes.push_back({BlockIROp->GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
        }
        EmitPendingInterruptFaultCheck();
      }
    }

    VTBL2TableCached = false;
    FallbackVTMP1 = {};
    const uintptr_t ListBase = IR->GetListData();
    const uintptr_t DataBase = IR->GetData();
    for (IR::OrderedNodeWrapper CurWrap = BlockIROp->Begin; !CurWrap.IsInvalid();) {
      IR::Ref CodeNode = CurWrap.GetNode(ListBase);
      CurWrap = CodeNode->Header.Next;
      const auto* IROp = CodeNode->Op(DataBase);
      if (IROp->Op != FEXCore::IR::IROps::OP_VTBL2) {
        VTBL2TableCached = false;
      }
      if (FallbackVTMP1.Kind != FallbackVTMP1Kind::None && !IsZeroInsnMetadataOp(IROp->Op) && !IsUnhandledFallbackOp(IROp->Op)) {
        const auto TargetVRegIdx = GetVReg(FallbackVTMP1.Reg).Idx();
        if (!PreservesFallbackVTMP1Op(IROp, CodeNode, TargetVRegIdx, FallbackVTMP1.Deferred,
                                      [this](IR::PhysicalRegister Reg) { return GetVReg(Reg).Idx(); })) {
          LOGMAN_THROW_A_FMT(!FallbackVTMP1.Deferred, "Deferred FallbackVTMP1 was not consumed");
          FallbackVTMP1 = {};
        }
      }
      switch (IROp->Op) {
#define REGISTER_OP(op, x) \
  case FEXCore::IR::IROps::OP_##op: Op_##x(IROp, CodeNode); break

#define IROP_DISPATCH_DISPATCH
#include <FEXCore/IR/IRDefines_Dispatch.inc>
#undef REGISTER_OP

      default: Op_Unhandled(IROp, CodeNode); break;
      }
    }
    LOGMAN_THROW_A_FMT(!FallbackVTMP1.Deferred, "Deferred FallbackVTMP1 leaked past end of block");
    FallbackVTMP1 = {};

    if (!AvxHighBlockVisited.empty()) {
      AvxHighBlockVisited[BlockIROp->ID] = 1;
      AvxHighBlockExitCleanMask[BlockIROp->ID] = BlockAvxHighCleanMask;
    }

    DebugData->Subblocks.push_back({static_cast<uint32_t>(BlockStartHostCode - CodeData.BlockBegin),
                                    static_cast<uint32_t>(GetCursorAddress<uint8_t*>() - BlockStartHostCode)});
  }

  // Make sure last branch is generated. It certainly can't be eliminated here.
  if (PendingTargetLabel) {
    b_OrRestart(PendingTargetLabel);
  }
  PendingTargetLabel = nullptr;
  UpdatePinnedVectorRange(0);

  if (PendingCallReturnTargetLabel) {
    b_OrRestart(PendingCallReturnTargetLabel);
    PendingCallReturnTargetLabel = nullptr;
  }

  if (!PendingAFPColdStubs.empty()) {
    auto EmitEnableAFPBody = [&]() {
      // Set AFPActive = 1 BEFORE msr fpcr so FPCR.NEP|AH == 1 is never observed with AFPActive == 0.
      movz(ARMEmitter::Size::i32Bit, TMP1, 1);
      strb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      orr(ARMEmitter::Size::i64Bit, TMP1, TMP1,
          (1U << 2) |   // NEP
            (1U << 1)); // AH
      msr(ARMEmitter::SystemRegister::FPCR, TMP1);
    };

    const uint64_t FirstPinnedSlots = PendingAFPColdStubs.front().PinnedFPRSlots;
    const bool UniformPinnedSlots = std::ranges::all_of(
      PendingAFPColdStubs, [&](const auto& Stub) { return Stub.PinnedFPRSlots == FirstPinnedSlots; });
    if (PendingAFPColdStubs.size() == 1 || RequiresFarARM64Jumps || !UniformPinnedSlots) {
      for (auto& Stub : PendingAFPColdStubs) {
        UpdatePinnedVectorRange(Stub.PinnedFPRSlots);
        BindOrRestart(&Stub.ColdLabel);
        EmitEnableAFPBody();
        b_OrRestart(&Stub.ResumeLabel);
      }
      UpdatePinnedVectorRange(0);
    } else {
      UpdatePinnedVectorRange(FirstPinnedSlots);
      ARMEmitter::ForwardLabel SharedEnableAFP;
      for (auto& Stub : PendingAFPColdStubs) {
        BindOrRestart(&Stub.ColdLabel);
        adr_OrRestart(TMP2, &Stub.ResumeLabel);
        b_OrRestart(&SharedEnableAFP);
      }
      BindOrRestart(&SharedEnableAFP);
      EmitEnableAFPBody();
      br(TMP2);
      UpdatePinnedVectorRange(0);
    }
  }

  if (!PendingAvxHighClearStubs.empty()) {
    auto EmitClearBody = [&](uint16_t Mask) {
      EmitAvxHighZeroStores(Mask);
      // Clear AvxHighDirtyMask bits AFTER the stores so any mid-clear signal remains conservative.
      EmitClearAvxHighDirtyMaskBits(Mask);
    };

    const size_t Count = PendingAvxHighClearStubs.size();
    fextl::vector<uint8_t> Handled(Count, 0);
    for (size_t i = 0; i < Count; ++i) {
      if (Handled[i]) {
        continue;
      }
      const uint16_t Mask = PendingAvxHighClearStubs[i].Mask;
      const uint64_t PinnedSlots = PendingAvxHighClearStubs[i].PinnedFPRSlots;
      size_t GroupCount = 0;
      for (size_t j = i; j < Count; ++j) {
        if (!Handled[j] && PendingAvxHighClearStubs[j].Mask == Mask && PendingAvxHighClearStubs[j].PinnedFPRSlots == PinnedSlots) {
          ++GroupCount;
        }
      }

      UpdatePinnedVectorRange(PinnedSlots);
      if (GroupCount == 1 || RequiresFarARM64Jumps) {
        for (size_t j = i; j < Count; ++j) {
          if (!Handled[j] && PendingAvxHighClearStubs[j].Mask == Mask && PendingAvxHighClearStubs[j].PinnedFPRSlots == PinnedSlots) {
            Handled[j] = 1;
            auto& Stub = PendingAvxHighClearStubs[j];
            BindOrRestart(&Stub.ColdLabel);
            EmitClearBody(Mask);
            b_OrRestart(&Stub.ResumeLabel);
          }
        }
      } else {
        ARMEmitter::ForwardLabel SharedClear;
        for (size_t j = i; j < Count; ++j) {
          if (!Handled[j] && PendingAvxHighClearStubs[j].Mask == Mask && PendingAvxHighClearStubs[j].PinnedFPRSlots == PinnedSlots) {
            Handled[j] = 1;
            auto& Stub = PendingAvxHighClearStubs[j];
            BindOrRestart(&Stub.ColdLabel);
            adr_OrRestart(TMP3, &Stub.ResumeLabel);
            b_OrRestart(&SharedClear);
          }
        }
        BindOrRestart(&SharedClear);
        EmitClearBody(Mask);
        br(TMP3);
      }
    }
    UpdatePinnedVectorRange(0);
  }

#ifdef ARCHITECTURE_arm64ec
  for (auto& Stub : PendingQPCFallbackStubs) {
    BindOrRestart(&Stub.ColdLabel);
    if (Stub.PushCallRet) {
      // Direct CALL site elided CallRetStack on the hot path; push it here before delegating
      // to Frame->Pointers.FastLeafQPC (FastLeaf_QPC for shift32/no_ecv, or LeafFallbackEC
      // when revoked/unready/suspended). GuestReturnRIP is already on the guest stack at [RSP].
      ARMEmitter::ForwardLabel l_StubReturn;
      ldr(TMP1, StaticRegisters[X86State::REG_RSP].X(), 0);
      (void)adr(TMP2, &l_StubReturn);
      stp<ARMEmitter::IndexType::PRE>(TMP1, TMP2, REG_CALLRET_SP, -0x10);
      InsertGuestRIPMove(EC_CALL_CHECKER_PC_REG, Stub.NewRIP);
      ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.FastLeafQPC));
      blr(TMP2);
      (void)Bind(&l_StubReturn);
      b_OrRestart(&Stub.CallReturnLabel);
    } else {
      // Tail JMP site: caller already pushed HW RAS and CallRetStack.
      InsertGuestRIPMove(EC_CALL_CHECKER_PC_REG, Stub.NewRIP);
      ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.FastLeafQPC));
      br(TMP2);

      // CallRetStack mismatch on inline QPC tail-JMP return: x9 holds popped GuestReturnRIP.
      BindOrRestart(&Stub.RetMissLabel);
      str(EC_CALL_CHECKER_PC_REG, STATE_PTR(CpuStateFrame, State.rip));
      ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.DispatcherLoopTop));
      br(TMP2);
    }
  }

  for (auto& Stub : PendingInlineFastLeafFallbackStubs) {
    BindOrRestart(&Stub.ColdLabel);
    if (Stub.PushCallRet) {
      // Direct CALL site elided CallRetStack on the hot path; push {GuestReturnRIP, l_StubReturn}
      // here, spill CallRetSP / clear callret_use, switch sp to guest RSP, and delegate directly
      // to ExitFunctionEC with x9 = Stub.NewRIP. Works uniformly for all inline TEB/TLS leaves
      // (SuspendDoorbell != 0, TlsSetValue/TlsGetValue idx >= 64, GetProcessHeap null PEB).
      ARMEmitter::ForwardLabel l_StubReturn;
      ldr(TMP1, StaticRegisters[X86State::REG_RSP].X(), 0);
      (void)adr(TMP2, &l_StubReturn);
      stp<ARMEmitter::IndexType::PRE>(TMP1, TMP2, REG_CALLRET_SP, -0x10);
      stp<ARMEmitter::IndexType::OFFSET>(REG_CALLRET_SP, ARMEmitter::XReg::zr, STATE_PTR(CpuStateFrame, State.callret_sp));
      add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, StaticRegisters[X86State::REG_RSP], 0);
      InsertGuestRIPMove(EC_CALL_CHECKER_PC_REG, Stub.NewRIP);
      ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.ExitFunctionEC));
      blr(TMP2);
      (void)Bind(&l_StubReturn);
      b_OrRestart(&Stub.CallReturnLabel);
    } else {
      // Tail JMP site: caller already pushed HW RAS and CallRetStack.
      stp<ARMEmitter::IndexType::OFFSET>(REG_CALLRET_SP, ARMEmitter::XReg::zr, STATE_PTR(CpuStateFrame, State.callret_sp));
      add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, StaticRegisters[X86State::REG_RSP], 0);
      InsertGuestRIPMove(EC_CALL_CHECKER_PC_REG, Stub.NewRIP);
      ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.ExitFunctionEC));
      br(TMP2);

      // CallRetStack mismatch or zero host PC on inline tail-JMP return: x9 holds popped GuestReturnRIP.
      BindOrRestart(&Stub.RetMissLabel);
      str(EC_CALL_CHECKER_PC_REG, STATE_PTR(CpuStateFrame, State.rip));
      ldr(TMP2, STATE_PTR(CpuStateFrame, Pointers.DispatcherLoopTop));
      br(TMP2);
    }
  }
#endif
  for (auto& Stub : PendingRetMissStubs) {
    BindOrRestart(&Stub.ColdLabel);
    ARMEmitter::ForwardLabel l_Hit;
    const auto RipReg = Stub.RipReg;

    // Preserve popped CallRetStack host pointer across L1 probe: non-zero means
    // a real bl/blr pushed HW RAS (exit via ret to stay balanced); zero is the
    // sentinel from an invalid/truncated call (exit via br).
    mov(TMP4, TMP2);

#ifdef _WIN32
    // Soundness guard against forged `push addr; ret` infinite loops through pure leaf-RET
    // DAGs: check SuspendDoorbell on CallRetStack miss. If nonzero, store RipReg into
    // State.rip and branch to the Dispatcher's 1-instruction `brk #0xCAFE` stub (where
    // IsDispatcherAddress(Pc) is true, so RestoreRIPFromHostPC returns Frame->State.rip =
    // RipReg without re-executing RET or corrupting guest RSP).
    ARMEmitter::ForwardLabel l_NoSuspend;
    ldr(TMP1.W(), STATE_PTR(CpuStateFrame, SuspendDoorbell));
    (void)cbz(ARMEmitter::Size::i32Bit, TMP1, &l_NoSuspend);
    str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.SuspendTrapHandler));
    br(TMP2);
    (void)Bind(&l_NoSuspend);
#endif

    // 2-way set-associative L1 Cache
    ldp<ARMEmitter::IndexType::OFFSET>(TMP1, TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.L1Pointer));
    eor(ARMEmitter::Size::i64Bit, TMP3, RipReg, RipReg, ARMEmitter::ShiftType::LSR, LookupCache::L1_HASH_SHIFT);
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP2, TMP3, ARMEmitter::ShiftType::LSL, FEXCore::ilog2(sizeof(LookupCache::L1Set)));
    add(TMP1, TMP1, TMP2);

    // Probe Way 0 (MRU).
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP3, TMP1, 0);
    sub(TMP3, TMP3, RipReg.X());
    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &l_Hit);

    // Probe Way 1 in the same 64-byte cache line on Way 0 miss.
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP3, TMP1, sizeof(LookupCache::LookupCacheEntry));
    sub(TMP3, TMP3, RipReg.X());
    (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &l_Hit);

    ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop));
    str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));

    (void)Bind(&l_Hit);
    ARMEmitter::ForwardLabel l_UseBr;
    (void)cbz(ARMEmitter::Size::i64Bit, TMP4, &l_UseBr);
    ret(TMP2);
    (void)Bind(&l_UseBr);
    br(TMP2);
  }

  for (auto& Stub : PendingL1ColdStubs) {
    BindOrRestart(&Stub.ColdLabel);
    const auto RipReg = Stub.RipReg;

    // Entry: TMP1 = L1Set pointer, RipReg = target guest RIP.
    // Probe Way 1 in the same 64-byte cache line before falling back to DispatcherLoopTop.
    // Note: sub+cbz/cbnz used over cmp+b.cc to preserve flags.
    ldp<ARMEmitter::IndexType::OFFSET>(TMP2, TMP3, TMP1, sizeof(LookupCache::LookupCacheEntry));
    sub(TMP3, TMP3, RipReg.X());
    if (Stub.IsCall) {
      cbz_OrRestart(ARMEmitter::Size::i64Bit, TMP3, &Stub.ResumeLabel);
      ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop));
      str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
      b_OrRestart(&Stub.ResumeLabel);
    } else {
      ARMEmitter::ForwardLabel l_Hit;
      (void)cbz(ARMEmitter::Size::i64Bit, TMP3, &l_Hit);
      ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop));
      str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
      (void)Bind(&l_Hit);
      br(TMP2);
    }
  }

  if (!PendingIndirectPicStubs.empty()) {
    constexpr size_t IndirectBranchLinkerOffset =
      offsetof(FEXCore::Core::InternalThreadState, IndirectBranchLinker) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
    static_assert(IndirectBranchLinkerOffset % 8 == 0 && IndirectBranchLinkerOffset <= 32760, "IndirectBranchLinker offset must fit scaled "
                                                                                              "ldr immediate");

    for (auto& Stub : PendingIndirectPicStubs) {
      ARMEmitter::ForwardLabel l_LatchMega;
      ARMEmitter::ForwardLabel l_LinkCommon;

      // PicMiss: decrement MissCountdown (preserving NZCV/PF/AF); jump to adjacent InlineL1
      // while > 0, or fall through to PicLatchMega once threshold hits 0.
      BindOrRestart(&Stub.MissLabel);
      adr_OrRestart(TMP1, &Stub.PicRecordLabel);
      ldr(TMP2.W(), TMP1, offsetof(FEXCore::Context::IndirectBranchPicData, MissCountdown));
      (void)cbz(ARMEmitter::Size::i32Bit, TMP2, &l_LatchMega);
      sub(ARMEmitter::Size::i32Bit, TMP2, TMP2, 1);
      str(TMP2.W(), TMP1, offsetof(FEXCore::Context::IndirectBranchPicData, MissCountdown));
      b_OrRestart(&Stub.InlineL1Label);

      // PicLink: first execution at this site (Gate == `b PicLink`).
      BindOrRestart(&Stub.LinkLabel);
      adr_OrRestart(TMP1, &Stub.PicRecordLabel);
      (void)b(&l_LinkCommon);

      // PicLatchMega: TMP1 already holds &PicRecord; set bit 0 to latch Gate -> `b InlineL1`.
      (void)Bind(&l_LatchMega);
      add(ARMEmitter::Size::i64Bit, TMP1, TMP1, 1);

      (void)Bind(&l_LinkCommon);
      if (Stub.IsCall) {
        ARMEmitter::ForwardLabel l_ColdCallRet;
        (void)adr(TMP3, &l_ColdCallRet);
        stp<ARMEmitter::IndexType::PRE>(Stub.CallReturnAddressReg, TMP3, REG_CALLRET_SP, -0x10);
        mov(TMP2, Stub.RipReg.X());
        ldr(TMP3, STATE, IndirectBranchLinkerOffset);
        blr(TMP3);
        (void)Bind(&l_ColdCallRet);
        b_OrRestart(Stub.CallReturnTarget);
      } else {
        mov(TMP2, Stub.RipReg.X());
        ldr(TMP3, STATE, IndirectBranchLinkerOffset);
        br(TMP3);
      }

      // PicRelink: reached after PicDelinker resets PatchBranch on invalidation/turnover.
      // Reloads GuestRIP from PicRecord because `bl PicRelink` clobbers LR (which may alias RipReg).
      // Tail-branches via `br` so CallRetStack and HW RAS remain balanced.
      const uint64_t RelinkAddress = GetCursorAddress<uint64_t>();
      BindOrRestart(&Stub.RelinkLabel);
      adr_OrRestart(TMP1, &Stub.PicRecordLabel);
      ldr(TMP2, TMP1, offsetof(FEXCore::Context::IndirectBranchPicData, GuestRIP));
      ldr(TMP3, STATE, IndirectBranchLinkerOffset);
      br(TMP3);

      // 8-byte aligned 32-byte position-independent IndirectBranchPicData record.
      Align(8);
      const uint64_t RecordAddress = GetCursorAddress<uint64_t>();
      BindOrRestart(&Stub.PicRecordLabel);

      const int64_t GateOffset = static_cast<int64_t>(Stub.GateAddress) - static_cast<int64_t>(RecordAddress);
      const int64_t BranchOffset = static_cast<int64_t>(Stub.BranchAddress) - static_cast<int64_t>(RecordAddress);
      const int64_t RelinkOffset = static_cast<int64_t>(RelinkAddress) - static_cast<int64_t>(RecordAddress);
      const int64_t InlineL1Offset = static_cast<int64_t>(Stub.InlineL1Address) - static_cast<int64_t>(RecordAddress);

      dc64(0); // GuestRIP
      dc32(static_cast<uint32_t>(static_cast<int32_t>(GateOffset)));
      dc32(static_cast<uint32_t>(static_cast<int32_t>(BranchOffset)));
      dc32(static_cast<uint32_t>(static_cast<int32_t>(RelinkOffset)));
      dc32(static_cast<uint32_t>(static_cast<int32_t>(InlineL1Offset)));
      dc32(FEXCore::Context::IndirectBranchPicData::DEFAULT_MEGA_MISS_THRESHOLD);
      dc8(0);
      dc8(FEXCore::Context::IndirectBranchPicData::STATE_EMPTY);
      dc16(0);
    }
  }

  if (!PendingOpStubs.empty()) {
    const auto LastGuestOpcode = DebugData->GuestOpcodes.back();
    const auto AddGuestOpcode = [this, DebugData](FEXCore::Core::DebugDataGuestOpcode GuestOpcode) {
      GuestOpcode.HostEntryOffset = GetCursorAddress<uint8_t*>() - CodeData.BlockBegin;
      DebugData->GuestOpcodes.push_back(GuestOpcode);
    };
    for (auto& Stub : PendingOpStubs) {
      UpdatePinnedVectorRange(Stub.PinnedFPRSlots);
      BindOrRestart(&Stub.ColdLabel);
      AddGuestOpcode(Stub.GuestOpcode);
      CurrentOpStub = &Stub;
      (this->*Stub.Emit)(Stub.IROp, Stub.Node);
      CurrentOpStub = nullptr;
      if (!Stub.CustomResume) {
        b_OrRestart(&Stub.ResumeLabel);
      }
    }
    UpdatePinnedVectorRange(0);
    // The code after the stubs keeps the guest instruction that it had without them.
    AddGuestOpcode(LastGuestOpcode);
  }

  for (auto& Stub : PendingFloatFlagsStubs) {
    UpdatePinnedVectorRange(Stub.PinnedFPRSlots);
    BindOrRestart(&Stub.Label);
    EmitFloatFlags(Stub.Cond, Stub.Flags);
    b_OrRestart(Stub.Target);
  }
  UpdatePinnedVectorRange(0);

  for (auto& Stub : PendingDivideErrorStubs) {
    UpdatePinnedVectorRange(Stub.PinnedFPRSlots);
    BindOrRestart(&Stub.Label);
    // The frontend gets the guest state at this HLT the same way as at a fault of a memory access.
    DebugData->GuestOpcodes.push_back({Stub.GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin, Stub.CarryInverted});
    StoreSynchronousFaultData(
      {
        .ErrorRegister = 0,
        .Signal = Core::FAULT_SIGFPE,
        .TrapNumber = X86State::X86_TRAPNO_DE,
        .si_code = 1, // FPE_INTDIV
      },
      ARMEmitter::Reg::zr);
    hlt(0);
  }
  UpdatePinnedVectorRange(0);

  EmitCodeChangedStubs();

#ifdef _WIN32
  for (auto& Stub : PendingExternalEntryStubs) {
    CodeData.EntryPoints.emplace_back(Stub.GuestRIP, GetCursorAddress<uint8_t*>());
    DebugData->GuestOpcodes.push_back({Stub.GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
    EmitSuspendInterruptCheck();
    b_OrRestart(Stub.InternalTarget);
  }
#endif

  if (HotCount) {
    BindOrRestart(&CountUsedUp);
    // No guest instruction has run yet.
    DebugData->GuestOpcodes.push_back({0, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
    InsertGuestRIPMove(TMP1, Entry);
    str(TMP1, STATE_PTR(CpuStateFrame, State.rip));
    ldr(TMP2, STATE_PTR(CpuStateFrame, CompileHotBlock));
    br(TMP2);
  }

  if (!PendingJumpThunks.empty()) {
    ARMEmitter::ForwardLabel l_ExitLink;
    for (auto& PendingJumpThunk : PendingJumpThunks) {
      // Align as 64-bit atomics are used on the HostCode field.
      Align(8);

      ARMEmitter::ForwardLabel l_DoLink;
      uint64_t ThunkAddress = GetCursorAddress<uint64_t>();
      BindOrRestart(&PendingJumpThunk.Label);
      b_OrRestart(&l_DoLink);
      br(TMP1);
      BindOrRestart(&l_DoLink);
      ldr(TMP1, &l_ExitLink);
      blr(TMP1);

      // This is a ExitFunctionLinkData struct
      dc64(0); // HostCode
      if (PendingJumpThunk.PatchSiteAddress) {
        // GuestRIP with an extra step
        PlaceNamedSymbolLiteral(
          InsertGuestPatchableRIPLiteral(PendingJumpThunk.GuestRIP, PendingJumpThunk.PatchSiteAddress, PendingJumpThunk.PatchSiteSize));
      } else {
        PlaceNamedSymbolLiteral(InsertGuestRIPLiteral(PendingJumpThunk.GuestRIP)); // GuestRIP
      }
      dc64(PendingJumpThunk.CallerAddress - ThunkAddress); // CallerOffset
    }

    BindOrRestart(&l_ExitLink);
    PlaceNamedSymbolLiteral(InsertNamedSymbolLiteral(RelocNamedSymbolLiteral::NamedSymbol::SYMBOL_LITERAL_EXITFUNCTION_LINKER));
  }

  // CodeSize not including the header or tail data.
  const uint64_t CodeOnlySize = GetCursorAddress<uint8_t*>() - CodeBegin;

  // Add the JitCodeTail (written later)
  Align(alignof(JITCodeTail));
  const auto JITBlockTailLocation = GetCursorAddress<uint8_t*>();
  CodeHeader->OffsetToBlockTail = JITBlockTailLocation - CodeData.BlockBegin;

  JITCodeTail JITBlockTail {
    .RIP = Entry,
    .GuestSize = Size,
    .SpinLockFutex = 0,
    .StackSize = SpillSlots * GetSpillSlotSize(),
    .SingleInst = SingleInst,
  };

  // Entries that live after the JITCodeTail.
  // These entries correlate JIT code regions with guest RIP regions.
  // Using these entries FEX is able to reconstruct the guest RIP accurately when an instruction cause a signal fault.
  // Packed using two variable length integer entries to ensure the size isn't too large.
  // These smaller sizes means that each entry is relative to each other instead of absolute offset from the start of the JIT block.
  // When reconstructing the RIP, each entry must be walked linearly and accumulated with the previous entries.
  // This is a trade-off between compression inside the JIT code space and execution time when reconstruction the RIP.
  // RIP reconstruction when faulting is less likely so we are requiring the accumulation.
  //
  // struct {
  //   // The Host PC offset from the previous entry.
  //   FEXCore::Utils::vl64 HostPCOffset;
  //   // How much to offset the RIP from the previous entry.
  //   FEXCore::Utils::vl64 GuestRIPOffset;
  // };
  //
  // The bits at OffsetToCarryNotInverted, OffsetToPendingState and OffsetToRoundingInFCW follow.

  // The pinned vector ranges come first because they need to be aligned.
  JITBlockTail.NumberOfPinnedVectorRanges = PinnedVectorRanges.size();
  JITBlockTail.OffsetToPinnedVectorRanges = sizeof(JITBlockTail);
  const auto PinnedVectorRangesSize = PinnedVectorRanges.size() * sizeof(JITPinnedVectorRange);
  if (PinnedVectorRangesSize != 0) {
    memcpy(JITBlockTailLocation + sizeof(JITBlockTail), PinnedVectorRanges.data(), PinnedVectorRangesSize);
  }

  const auto JITRIPEntriesBegin = JITBlockTailLocation + sizeof(JITBlockTail) + PinnedVectorRangesSize;
  auto JITRIPEntriesLocation = JITRIPEntriesBegin;

  {
    // Store the RIP entries.
    JITBlockTail.NumberOfRIPEntries = DebugData->GuestOpcodes.size();
    JITBlockTail.OffsetToRIPEntries = JITRIPEntriesBegin - JITBlockTailLocation;
    uintptr_t CurrentRIPOffset = 0;
    uint64_t CurrentPCOffset = 0;
    bool AnyCarryNotInverted = false;
    bool AnyPendingState = false;
    bool AnyRoundingInFCW = false;

    for (const auto& GuestOpcode : DebugData->GuestOpcodes) {
      int64_t HostPCOffset = GuestOpcode.HostEntryOffset - CurrentPCOffset;
      int64_t GuestRIPOffset = GuestOpcode.GuestEntryOffset - CurrentRIPOffset;

      JITRIPEntriesLocation += FEXCore::Utils::vl64pair::Encode(JITRIPEntriesLocation, HostPCOffset, GuestRIPOffset);

      CurrentPCOffset = GuestOpcode.HostEntryOffset;
      CurrentRIPOffset = GuestOpcode.GuestEntryOffset;
      AnyCarryNotInverted |= !GuestOpcode.CarryInverted;
      AnyPendingState |= GuestOpcode.PendingState;
      AnyRoundingInFCW |= GuestOpcode.RoundingInFCW;
    }

    // Stores one bit for each entry and returns the offset to them, or 0 if none is set.
    auto StoreBits = [&](bool Any, auto IsSet) -> uint32_t {
      if (!Any) {
        return 0;
      }

      const uint32_t Offset = JITRIPEntriesLocation - JITBlockTailLocation;
      uint32_t Bits = 0;
      uint32_t NumBits = 0;
      for (const auto& GuestOpcode : DebugData->GuestOpcodes) {
        Bits |= uint32_t {IsSet(GuestOpcode)} << NumBits;
        if (++NumBits == 8) {
          *JITRIPEntriesLocation++ = Bits;
          Bits = 0;
          NumBits = 0;
        }
      }
      if (NumBits != 0) {
        *JITRIPEntriesLocation++ = Bits;
      }
      return Offset;
    };
    JITBlockTail.OffsetToCarryNotInverted =
      StoreBits(AnyCarryNotInverted, [](const auto& GuestOpcode) -> bool { return !GuestOpcode.CarryInverted; });
    JITBlockTail.OffsetToPendingState = StoreBits(AnyPendingState, [](const auto& GuestOpcode) -> bool { return GuestOpcode.PendingState; });
    JITBlockTail.OffsetToRoundingInFCW =
      StoreBits(AnyRoundingInFCW, [](const auto& GuestOpcode) -> bool { return GuestOpcode.RoundingInFCW; });
  }

  SetCursorOffset(JITRIPEntriesLocation - CodeData.BlockBegin);
  // Make sure code is 16B aligned on the tail.
  // Can't use Align16B here as vl64pair can cause non-4byte alignment.
  Align(16);

  // Beginning of emission is guaranteed to be offset zero. So the code data size is just the current cursor offset.
  CodeData.Size = GetCursorOffset();

  // Finalize and write block tail data
  JITBlockTail.Size = CodeData.Size;
  {
    memcpy(JITBlockTailLocation, &JITBlockTail, sizeof(JITBlockTail));
    if (!HotCount) {
      SetCursorOffset(JITBlockTailLocation - CodeData.BlockBegin + offsetof(JITCodeTail, RIP));
      PlaceNamedSymbolLiteral(InsertGuestRIPLiteral(JITBlockTail.RIP));
    }

    // Emitter buffer is no longer used, guard against misuse by setting to nullptr.
    SetBuffer(nullptr, 0);
  }

  // Migrate the compile output from temporary storage to the actual CodeBuffer.
  {
    LOGMAN_THROW_A_FMT(CodeData.Size % 16 == 0, "Needs to be 16B aligned!");

    const auto* const PrevCodeBuffer = CurrentCodeBuffer.get();
    auto AllocatedInfo = AllocateCodeBufferInSharedCache(CodeData.Size);
    // NOTE: 16-byte alignment of the new cursor offset must be preserved for block linking records
    LOGMAN_THROW_A_FMT((reinterpret_cast<uintptr_t>(AllocatedInfo.BufferAllocationOffset) % 16) == 0, "Allocated buffer wasn't 16B "
                                                                                                      "aligned?");

    // Adjust host addresses
    const auto Delta = AllocatedInfo.BufferAllocationOffset - CodeData.BlockBegin;
    CodeData.BlockBegin += Delta;
    for (auto& EntryPoint : CodeData.EntryPoints) {
      EntryPoint.second += Delta;
    }
    CodeBegin += Delta;
    CodeData.HostCodeOffset = CodeData.BlockBegin - CurrentCodeBuffer->GetBufferBase();

    // Copy over CodeBuffer contents
    memcpy(AllocatedInfo.BufferAllocationOffset, TempCodeBuffer, CodeData.Size);

    // CodeCache generation accumulates relocations across all blocks in CurrentCodeBuffer and
    // expects CurrentCodeBuffer-relative offsets, whereas runtime DiskCache::Store expects
    // single-block offsets relative to CompiledCode.BlockBegin.
    if (CTX->CodeCache.IsGeneratingCache) {
      size_t RelocStart = PrevNumAllocations;
      if (CurrentCodeBuffer.get() != PrevCodeBuffer && PrevNumAllocations != 0) {
        // CurrentCodeBuffer rolled over during allocation, so earlier relocations belong to the
        // discarded previous buffer.
        Relocations.erase(Relocations.begin(), Relocations.begin() + static_cast<decltype(Relocations)::difference_type>(PrevNumAllocations));
        RelocStart = 0;
      }
      for (size_t i = RelocStart; i < Relocations.size(); ++i) {
        Relocations[i].Header.Offset += CodeData.HostCodeOffset;
      }
    }
  }

  TempCodeBufferAllocator.DelayedDisownBuffer();

  ClearICache(CodeBegin, CodeOnlySize);

  // Publish the 16-byte-aligned block start in the lock-free bitmap BEFORE publishing to LookupCache or executing.
  CurrentCodeBuffer->MarkBlockStart(CodeData.BlockBegin);

#ifdef VIXL_DISASSEMBLER
  if (Disassemble() & FEXCore::Config::Disassemble::STATS) {
    auto HeaderOp = IR->GetHeader();
    LOGMAN_THROW_A_FMT(HeaderOp->Header.Op == IR::OP_IRHEADER, "First op wasn't IRHeader");

    LogMan::Msg::IFmt("RIP: 0x{:x}", Entry);
    LogMan::Msg::IFmt("Guest Code instructions: {}", HeaderOp->NumHostInstructions);
    LogMan::Msg::IFmt("Host Code instructions: {}", CodeOnlySize >> 2);
    LogMan::Msg::IFmt("Blow-up Amt: {}x", double(CodeOnlySize >> 2) / double(HeaderOp->NumHostInstructions));
  }

  if (Disassemble() & FEXCore::Config::Disassemble::BLOCKS) {
    const auto DisasmBegin = reinterpret_cast<const vixl::aarch64::Instruction*>(CodeBegin);
    const auto DisasmEnd = reinterpret_cast<const vixl::aarch64::Instruction*>(CodeBegin + CodeOnlySize);
    LogMan::Msg::IFmt("Disassemble Begin");
    for (auto PCToDecode = DisasmBegin; PCToDecode < DisasmEnd; PCToDecode += 4) {
      DisasmDecoder->Decode(PCToDecode);
      auto Output = Disasm->GetOutput();
      LogMan::Msg::IFmt("{}", Output);
    }
    LogMan::Msg::IFmt("Disassemble End");
  }
#endif

  DebugData->HostCodeSize = CodeData.Size;
  DebugData->Relocations = &Relocations;
  CodeData.SkipDiskCache = BlockHasArm64ECFastLeaf || BlockSkipDiskCache;

  this->IR = nullptr;

  return std::move(CodeData);
}

CPUBackend::CompiledCode Arm64JITCore::LoadCachedCode(std::span<const uint8_t> HostBytes) {
  // we stored it aligned, better still be?
  LOGMAN_THROW_A_FMT(HostBytes.size() % 16 == 0, "Needs to be 16B aligned!");
  auto AllocatedInfo = AllocateCodeBufferInSharedCache(HostBytes.size());

  uint8_t* Dest = AllocatedInfo.BufferAllocationOffset;
  memcpy(Dest, HostBytes.data(), HostBytes.size());
  ClearICache(Dest, HostBytes.size());

  // Publish the 16-byte-aligned block start in the lock-free bitmap BEFORE publishing to LookupCache or executing.
  CurrentCodeBuffer->MarkBlockStart(Dest);

  CPUBackend::CompiledCode Result;
  Result.BlockBegin = Dest;
  Result.Size = HostBytes.size();
  Result.HostCodeOffset = Dest - CurrentCodeBuffer->GetBufferBase();
  return Result;
}

void Arm64JITCore::ResetStack() {
  if (SpillSlots == 0) {
    return;
  }

  const auto TotalSpillSlotsSize = SpillSlots * GetSpillSlotSize();

  if (ARMEmitter::IsImmAddSub(TotalSpillSlotsSize)) {
    add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, TotalSpillSlotsSize);
  } else {
    // Too big to fit in a 12bit immediate
    LoadConstant(ARMEmitter::Size::i64Bit, TMP1, TotalSpillSlotsSize);
    add(ARMEmitter::Size::i64Bit, ARMEmitter::XReg::rsp, ARMEmitter::XReg::rsp, TMP1, ARMEmitter::ExtendedType::LSL_64, 0);
  }
}

fextl::unique_ptr<CPUBackend> CreateArm64JITCore(FEXCore::Context::ContextImpl* ctx, FEXCore::Core::InternalThreadState* Thread) {
  return fextl::make_unique<Arm64JITCore>(ctx, Thread);
}

} // namespace FEXCore::CPU
