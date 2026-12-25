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
#include <sys/auxv.h>
#endif

#ifndef _WIN32
// Since glibc 2.35. Weak, because older versions and other libcs don't have them.
extern "C" {
[[gnu::weak]] extern const ptrdiff_t __rseq_offset;
[[gnu::weak]] extern const unsigned int __rseq_size;
}
#endif

namespace {
#ifndef _WIN32

// Offset from the thread pointer to a registered rseq area in which the kernel maintains both cpu_id and node_id, or zero.
static uint64_t GetRseqOffset() {
#ifdef ARCHITECTURE_arm64
  // The kernel has written node_id since 6.3, the first version to report a feature size. Some versions of glibc give a size that
  // leaves node_id out although they register the full original 32 bytes, so ask the kernel for that.
  constexpr unsigned long RseqFeatureSize = 27; // AT_RSEQ_FEATURE_SIZE
  constexpr unsigned long NodeIDEnd = 24;
  if (&__rseq_offset && &__rseq_size && __rseq_size != 0 && ::getauxval(RseqFeatureSize) >= NodeIDEnd) {
    return static_cast<uint64_t>(__rseq_offset);
  }
#endif
  return 0;
}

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

void Arm64JITCore::Op_Unhandled(const IR::IROp_Header* IROp, IR::Ref Node) {
  FallbackInfo Info;
  if (!InterpreterOps::GetFallbackHandler(IROp, &Info)) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_MSG_A_FMT("Unhandled IR Op: {}", FEXCore::IR::GetName(IROp->Op));
#endif
  } else {
    auto FillF80x2Result = [&](auto DstLo, auto DstHi) {
      mov(DstLo.Q(), VTMP1.Q());
      mov(DstHi.Q(), VTMP2.Q());
    };

    auto FillF64x2Result = [&](auto DstLo, auto DstHi) {
      fmov(DstLo.D(), VTMP1.D());
      fmov(DstHi.D(), VTMP2.D());
    };

    auto FillF80Result = [&]() {
      const auto Dst = GetVReg(Node);
      mov(Dst.Q(), VTMP1.Q());
    };

    auto FillF64Result = [&]() {
      const auto Dst = GetVReg(Node);
      fmov(Dst.D(), VTMP1.D());
    };

    auto FillF32Result = [&]() {
      const auto Dst = GetVReg(Node);
      fmov(Dst.S(), VTMP1.S());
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

    switch (Info.ABI) {
    case FABI_F80_I16_F32_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      fmov(VTMP1.S(), Src1.S());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF80Result();
    } break;

    case FABI_F80_I16_F64_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      fmov(VTMP1.D(), Src1.D());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF80Result();
    } break;

    case FABI_F80_I16_I16_PTR:
    case FABI_F80_I16_I32_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // tmp2 (x1/x11): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetReg(IROp->Args[0]);

      // Need to sign or zero extend this for the dispatcher handler.
      if (Info.ABI == FABI_F80_I16_I16_PTR) {
        sxth(ARMEmitter::Size::i32Bit, TMP2, Src1);
      } else {
        mov(ARMEmitter::Size::i32Bit, TMP2, Src1);
      }

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF80Result();
    } break;

    case FABI_F32_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      mov(VTMP1.Q(), Src1.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF32Result();
    } break;

    case FABI_F64_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      mov(VTMP1.Q(), Src1.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF64Result();
    } break;

    case FABI_F64_F64_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      fmov(VTMP1.D(), Src1.D());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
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
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      const auto DstLo = GetVReg(IROp->Args[1]);
      const auto DstHi = GetVReg(IROp->Args[2]);

      fmov(VTMP1.D(), Src1.D());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF64x2Result(DstLo, DstHi);
    } break;

    case FABI_F64_F64_F64_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      const auto Src2 = GetVReg(IROp->Args[1]);

      fmov(VTMP1.D(), Src1.D());
      fmov(VTMP2.D(), Src2.D());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF64Result();
    } break;

    case FABI_I16_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      mov(VTMP1.Q(), Src1.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillI16Result();
    } break;

    case FABI_I32_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      mov(VTMP1.Q(), Src1.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillI32Result();
    } break;

    case FABI_I64_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): source
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      mov(VTMP1.Q(), Src1.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillI64Result();
    } break;

    case FABI_I64_I16_F80_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      const auto Src2 = GetVReg(IROp->Args[1]);
      mov(VTMP1.Q(), Src1.Q());
      mov(VTMP2.Q(), Src2.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillI64Result();
    } break;

    case FABI_F80_I16_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      mov(VTMP1.Q(), Src1.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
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
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      const auto DstLo = GetVReg(IROp->Args[1]);
      const auto DstHi = GetVReg(IROp->Args[2]);

      mov(VTMP1.Q(), Src1.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF80x2Result(DstLo, DstHi);
    } break;

    case FABI_F80_I16_F80_F80_PTR: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(IROp->Args[0]);
      const auto Src2 = GetVReg(IROp->Args[1]);

      mov(VTMP1.Q(), Src1.Q());
      mov(VTMP2.Q(), Src2.Q());

      ldr(TMP1, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP1);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillF80Result();
    } break;

    case FABI_I32_I64_I64_V128_V128_I16: {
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

      stp<ARMEmitter::IndexType::PRE>(TMP1, ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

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

      ldp<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::zr, ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillI32Result();
    } break;
    case FABI_I32_V128_V128_I16: {
      // Linux Reg/Win32 Reg:
      // tmp4 (x4/x13): FallbackHandler
      // x30: return
      // vtmp1 (v0/v16): vector source 1
      // vtmp2 (v1/v17): vector source 2
      // tmp1 (x0/x10): source 1
      const auto Op = IROp->C<IR::IROp_VPCMPISTRX>();
      str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);

      const auto Src1 = GetVReg(Op->LHS);
      const auto Src2 = GetVReg(Op->RHS);
      const auto Control = Op->Control;

      mov(VTMP1.Q(), Src1.Q());
      mov(VTMP2.Q(), Src2.Q());
      movz(ARMEmitter::Size::i32Bit, TMP1, Control);

      ldr(TMP2, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, ABIHandler));
      ldr(TMP4, FALLBACK_HANDLER_OFFSET(Info.HandlerIndex, Func));
      blr(TMP2);

      ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
      FillI32Result();
    } break;
    case FABI_UNKNOWN:
    default:
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      LOGMAN_MSG_A_FMT("Unhandled IR Fallback ABI: {} {}", FEXCore::IR::GetName(IROp->Op), ToUnderlying(Info.ABI));
#endif
      break;
    }
    // Fallback ABI calls spill/fill static regs (clearing FPCR.NEP|AH and AFPActive when LazyAFP is active).
    InvalidateBlockAFPEnsured();
  }
}

static void* DirectBlockDelinker(FEXCore::Context::ExitFunctionLinkData* Record, bool Call, bool Flush) {
  uintptr_t JumpThunkStartAddress = reinterpret_cast<uintptr_t>(Record) - 0x10;
  uintptr_t CallerAddress = JumpThunkStartAddress + Record->CallerOffset;
  auto BranchOffset = JumpThunkStartAddress / 4 - CallerAddress / 4;

  // Replace the patched callsite with a branch to the jump thunk.
  uint32_t BranchInst = 0;
  ARMEmitter::Emitter BranchEmit(reinterpret_cast<uint8_t*>(&BranchInst), 4);
  if (Call) {
    BranchEmit.bl(BranchOffset);
  } else {
    BranchEmit.b(BranchOffset);
  }

  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(CallerAddress)).store(BranchInst, std::memory_order::relaxed);
  if (Flush) {
    ARMEmitter::Emitter::ClearICache(reinterpret_cast<void*>(CallerAddress), 4);
  }
  return reinterpret_cast<void*>(CallerAddress);
}

static void* ResetJumpThunk(FEXCore::Context::ExitFunctionLinkData* Record, bool Flush) {
  uintptr_t JumpThunkStartAddress = reinterpret_cast<uintptr_t>(Record) - 0x10;
  uint32_t BranchInst = 0;
  ARMEmitter::Emitter BranchEmit(reinterpret_cast<uint8_t*>(&BranchInst), 4);
  // Restore branch +2 instructions to jump to the linker block
  BranchEmit.b(0x2);

  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(JumpThunkStartAddress)).store(BranchInst, std::memory_order::relaxed);
  if (Flush) {
    ARMEmitter::Emitter::ClearICache(reinterpret_cast<void*>(JumpThunkStartAddress), 4);
  }

  // No need to reset HostCode here as the exit linker pointer is stored separately, and if the block is relinked it will be updated.
  return reinterpret_cast<void*>(JumpThunkStartAddress);
}

static void* IndirectBlockDelinker(FEXCore::Context::ExitFunctionLinkData* Record, bool Flush) {
  return ResetJumpThunk(Record, Flush);
}

namespace {
  struct PatchedLink {
    FEXCore::Context::BlockDelinkerFunc Delinker;
    // The patched instruction, whose instruction cache line the caller clears
    void* Address;
  };
} // namespace

// Patches the exit of Record to branch to HostCode and returns how to undo it.
static PatchedLink PatchBlockLink(FEXCore::Context::ExitFunctionLinkData* Record, uintptr_t HostCode, bool Copied = false) {
  // See ExitFunction in BranchOps.cpp for an assembly level view of the handled cases.
  uintptr_t JumpThunkStartAddress = reinterpret_cast<uintptr_t>(Record) - 0x10;
  uintptr_t CallerAddress = JumpThunkStartAddress + Record->CallerOffset;
  auto BranchOffset = HostCode / 4 - CallerAddress / 4;

  uint32_t ExpectedKnownCallMarkerInst = 0;
  ARMEmitter::Emitter ExpectedKnownCallMarkerEmit(reinterpret_cast<uint8_t*>(&ExpectedKnownCallMarkerInst), 4);
  ExpectedKnownCallMarkerEmit.adr(TMP1, 0xC);

  // For non-calls, this would extend into the block's code, however that's fine as an out-of-range adr would never
  // be generated avoiding any false positives.
  uintptr_t KnownCallMarkerAddr = CallerAddress - 0x8;
  uint32_t KnownCallMarkerInst = *reinterpret_cast<uint32_t*>(KnownCallMarkerAddr);

  if (ARMEmitter::Emitter::IsInt26(BranchOffset)) {
    // Directly patch the callsite with the appropriate branch instruction.
    uint32_t BranchInst = 0;
    ARMEmitter::Emitter BranchEmit(reinterpret_cast<uint8_t*>(&BranchInst), 4);

    FEXCore::Context::BlockDelinkerFunc Delinker;
    if (KnownCallMarkerInst == ExpectedKnownCallMarkerInst) {
      BranchEmit.bl(BranchOffset);
      Delinker = [](FEXCore::Context::ExitFunctionLinkData* Record, bool Flush) -> void* {
        return DirectBlockDelinker(Record, true, Flush);
      };
    } else {
      BranchEmit.b(BranchOffset);
      Delinker = [](FEXCore::Context::ExitFunctionLinkData* Record, bool Flush) -> void* {
        return DirectBlockDelinker(Record, false, Flush);
      };
    }

    std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(CallerAddress)).store(BranchInst, std::memory_order::relaxed);
    return {Delinker, reinterpret_cast<void*>(CallerAddress)};
  }

  // A copied direct B/BL still has its old displacement. Redirect it to the local thunk
  // before linking the far target. CarrySurvivingBlocks flushes the whole copy before publication.
  if (Copied) {
    DirectBlockDelinker(Record, KnownCallMarkerInst == ExpectedKnownCallMarkerInst, false);
  }
  std::atomic_ref<uint64_t>(Record->HostCode).store(HostCode, std::memory_order::seq_cst);
#ifdef ARCHITECTURE_arm64
  // Make memory write visible to other threads reading the same location
  asm volatile("dc cvau, %0; dsb ish" : : "r"(&Record->HostCode) :);
#endif

  uint32_t LdrInst = 0;
  ARMEmitter::Emitter LdrEmit(reinterpret_cast<uint8_t*>(&LdrInst), 4);
  LdrEmit.ldr(TMP1, reinterpret_cast<uint64_t>(&Record->HostCode) - JumpThunkStartAddress);
  std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(JumpThunkStartAddress)).store(LdrInst, std::memory_order::relaxed);
  return {IndirectBlockDelinker, reinterpret_cast<void*>(JumpThunkStartAddress)};
}

FEXCore::Context::BlockDelinkerFunc Arm64JITCore::LinkBlockExit(FEXCore::Context::ExitFunctionLinkData* Record, uintptr_t HostCode) {
  // A copy may have been linked indirectly where it was copied from, and a direct link leaves the jump thunk as it is: the thunk must
  // reach the linker once the direct link is undone.
  ResetJumpThunk(Record, false);
  return PatchBlockLink(Record, HostCode, true).Delinker;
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

          if (!Entry->Counted) {
            std::lock_guard LinksLk(SharedMap->BlockLinksLock);
            // The blocks of this generation are being copied into the next one (see ContextImpl::CarrySurvivingBlocks), which needs to know
            // every link they have. Run the target unlinked; this thread leaves the generation soon.
            if (!SharedMap->LinksFrozen) {
              // Patched and recorded under one hold of BlockLinksLock, so that whoever freezes the links knows of every patched exit.
              const auto Patch = PatchBlockLink(Record, HostCode);
              SharedMap->AddBlockLinkLocked(GuestRip, Record, Patch.Delinker);
              ClearICacheAddr = Patch.Address;
            }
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

    std::lock_guard LinksLk(SharedMap->BlockLinksLock);
    // The blocks of this generation are being copied into the next one (see ContextImpl::CarrySurvivingBlocks), which needs to know
    // every link they have. Run the target unlinked; this thread leaves the generation soon.
    if (SharedMap->LinksFrozen) {
      return HostCode;
    }
    // Patched and recorded under one hold of BlockLinksLock, so that whoever freezes the links knows of every patched exit.
    const auto Patch = PatchBlockLink(Record, HostCode);
    SharedMap->AddBlockLinkLocked(GuestRip, Record, Patch.Delinker);
    ClearICacheAddr = Patch.Address;
  }

  // Flush icache outside BlockLinksLock and GuestToHostMap::Lock while still protected by CodeInvalidationMutex shared.
  ARMEmitter::Emitter::ClearICache(ClearICacheAddr, 4);

  return HostCode;
}

void Arm64JITCore::Op_NoOp(const IR::IROp_Header* IROp, IR::Ref Node) {}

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
  RAPass->AddRegisters(IR::RegClass::GPRFixed, StaticRegisters.size());
  RAPass->AddRegisters(IR::RegClass::FPR, GeneralFPRegisters.size());
  RAPass->AddRegisters(IR::RegClass::FPRFixed, StaticFPRegisters.size());
  RAPass->SetNumPairRegs(PairRegisters);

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
#ifndef _WIN32
    Ptrs.RseqOffset = GetRseqOffset();
#endif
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

bool Arm64JITCore::IsInlineConstant(const IR::OrderedNodeWrapper& WNode, uint64_t* Value) const {
  if (WNode.IsImmediate()) {
    return false;
  }

  auto OpHeader = IR->GetOp<IR::IROp_Header>(WNode);

  if (OpHeader->Op == IR::IROps::OP_INLINECONSTANT) {
    auto Op = OpHeader->C<IR::IROp_InlineConstant>();
    if (Value) {
      *Value = Op->Constant;
    }
    return true;
  } else {
    return false;
  }
}

bool Arm64JITCore::IsInlineEntrypointOffset(const IR::OrderedNodeWrapper& WNode, uint64_t* Value) const {
  if (WNode.IsImmediate()) {
    return false;
  }

  auto OpHeader = IR->GetOp<IR::IROp_Header>(WNode);

  if (OpHeader->Op == IR::IROps::OP_INLINEENTRYPOINTOFFSET) {
    auto Op = OpHeader->C<IR::IROp_InlineEntrypointOffset>();
    if (Value) {
      uint64_t Mask = ~0ULL;
      const auto Size = OpHeader->Size;
      if (Size == IR::OpSize::i32Bit) {
        Mask = 0xFFFF'FFFFULL;
      }
      *Value = (Entry + Op->Offset) & Mask;
    }
    return true;
  } else {
    return false;
  }
}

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
  ldrb(TMP1, STATE_PTR(CpuStateFrame, State.flags[X86State::RFLAG_TF_RAW_LOC]));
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

void Arm64JITCore::EmitSuspendInterruptCheck([[maybe_unused]] uint32_t GuestEntryOffset) {
#ifdef _WIN32
  // The trap lives out of line, so a check that finds no suspend request falls straight through. Skipping over an inline trap
  // would add a taken branch to every function entry and every iteration of a loop with a call.
  // The trap never resumes: the exception handlers rebuild the guest state from its RIP entry and re-enter through the dispatcher.
  // No register changes between the check and the trap apart from TMP2, so the state they read is the same as at the check.
  PendingSuspendStubs.emplace_back(PendingSuspendStub {.GuestEntryOffset = GuestEntryOffset});
  ldr(TMP2.W(), STATE_PTR(CpuStateFrame, SuspendDoorbell));
  cbnz_OrRestart(ARMEmitter::Size::i32Bit, TMP2, &PendingSuspendStubs.back().ColdLabel);
#endif
}

void Arm64JITCore::EnsureAFPActive() {
  if (!HostLazyAFP || BlockAFPEnsured) {
    return;
  }
  BlockAFPEnsured = true;
  PendingAFPColdStubs.emplace_back();
  auto& Stub = PendingAFPColdStubs.back();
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

void Arm64JITCore::EmitEntryPoint(uint32_t GuestEntryOffset, bool CheckTF, bool EmitSuspendCheck) {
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
    EmitSuspendInterruptCheck(GuestEntryOffset);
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

  return AllocatedInfo;
}

void Arm64JITCore::FindPendingInterruptChecks(bool CheckTF) {
  // A return through the call-return stack doesn't need a check: the callee was entered through one. So any number of calls and
  // returns has as many checks as calls, and returns alone end when they have used up the calls before them.
  // Everything else that enters the block goes through a stub with a check.
#ifdef _WIN32
  ReturnsSkipCheck = false;
#else
  ReturnsSkipCheck = !CheckTF && !Context::BLOCK_DEBUGGING;
#endif

  // Most code has no loop.
  HasLoopHeaders = IR->GetHeader()->HasBackwardJump;
  if (!HasLoopHeaders) {
    return;
  }

  struct BlockGraph {
    using Block = const IR::IROp_CodeBlock*;
    const Arm64JITCore* JIT;
    const IR::IRListView* IR;

    uint32_t ID(Block Node) const {
      return Node->ID;
    }

    bool IsAlwaysChecked(Block Node) const {
      return JIT->HasCheckAtEntry(Node);
    }

    std::pair<Block, Block> Successors(Block Node) const {
      if (Node->Last == Node->Begin) {
        return {};
      }
      auto CodeLast = IR->at(Node->Last);
      auto [LastNode, LastOp] = CodeLast();
      if (LastOp->Op == IR::OP_ENDBLOCK) {
        --CodeLast;
      }
      auto [ExitNode, ExitOp] = CodeLast();
      if (ExitOp->Op == IR::OP_JUMP) {
        return {Target(ExitOp->C<IR::IROp_Jump>()->TargetBlock), nullptr};
      }
      if (ExitOp->Op == IR::OP_CONDJUMP) {
        const auto* Op = ExitOp->C<IR::IROp_CondJump>();
        return {Target(Op->TrueBlock), Target(Op->FalseBlock)};
      }
      return {};
    }

    Block Target(IR::OrderedNodeWrapper Node) const {
      return IR->GetOp<IR::IROp_CodeBlock>(Node);
    }
  };

  const BlockGraph Graph {this, IR};
  LoopHeaders.Reset(IR->GetHeader()->BlockCount);
  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    if (auto BlockIROp = BlockHeader->C<IR::IROp_CodeBlock>(); BlockIROp->EntryPoint) {
      LoopHeaders.Walk(Graph, BlockIROp);
    }
  }
}

// If a store hits the page of its own block and that has PendingState, the fault handler lets the block go on to its next interrupt check,
// with the page not protected anymore. If a second store changed the code on the way there, nothing would notice that, and the old
// instructions behind it would run. So keep PendingState only where no path to the next check has another store, or anything else after
// which the thread can see changed code.
void Arm64JITCore::ClearPendingStateBeforeStores() {
  OrderedBlocks.clear();
  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    OrderedBlocks.push_back(BlockHeader->C<IR::IROp_CodeBlock>());
  }

  // For each block if there is a store between its start and the next check. Go backwards, so that this is known for most jump targets.
  // Code that the compiler has put behind the rest of its function jumps backwards, and the block it comes back to only has a check if
  // it starts a loop. So look at the blocks that jump there again. If one of them turns out to lead to a store, go over all blocks again
  // until nothing changes.
  enum : uint8_t { NoStore, Store, NotKnownYet };
  StoresBeforeCheck.assign(IR->GetHeader()->BlockCount, NotKnownYet);
  bool Again {};
  bool TargetNotKnown {};
  auto CheckBlock = [&](const IR::IROp_CodeBlock* Block) {
    TargetNotKnown = false;
    if (Block->Last == Block->Begin) {
      StoresBeforeCheck[Block->ID] = Store;
      return;
    }

    auto StoresAfterJump = [&](IR::OrderedNodeWrapper Target) -> bool {
      const auto TargetBlock = IR->GetOp<IR::IROp_CodeBlock>(Target);
      if (NeedsPendingInterruptCheck(TargetBlock)) {
        return false;
      }
      const auto Stores = StoresBeforeCheck[TargetBlock->ID];
      TargetNotKnown |= Stores == NotKnownYet;
      return Stores == Store;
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
      case IR::OP_EXITFUNCTION:
        // All code that can run next starts with a check. Only a return through the call-return stack doesn't lead to one, but the
        // invalidation has emptied that stack, see InvalidateThreadCachedCodeRange.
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
    const uint8_t Stores = LaterStores || OwnStores ? Store : NoStore;
    Again |= StoresBeforeCheck[Block->ID] == NoStore && Stores == Store;
    StoresBeforeCheck[Block->ID] = Stores;
  };

  // The blocks to look at again move to the end of the list, over ones that are done.
  auto FirstAgain = OrderedBlocks.end();
  for (auto BlockIt = OrderedBlocks.end(); BlockIt != OrderedBlocks.begin();) {
    CheckBlock(*--BlockIt);
    if (TargetNotKnown) {
      std::swap(*--FirstAgain, *BlockIt);
    }
  }
  for (auto BlockIt = OrderedBlocks.end(); BlockIt != FirstAgain;) {
    CheckBlock(*--BlockIt);
  }
  while (Again) {
    Again = false;
    for (auto BlockIt = OrderedBlocks.end(); BlockIt != OrderedBlocks.begin();) {
      CheckBlock(*--BlockIt);
    }
  }
}

Arm64JITCore::PendingOpStub& Arm64JITCore::AddOpStub(OpType Emit, const IR::IROp_Header* IROp, IR::Ref Node) {
  return PendingOpStubs.emplace_back(PendingOpStub {.Emit = Emit, .IROp = IROp, .Node = Node, .GuestOpcode = DebugData->GuestOpcodes.back()});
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

  if (CTX->Config.NeedsPendingInterruptFaultCheck) {
    FindPendingInterruptChecks(CheckTF);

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
  JumpTargets.clear();
  CallReturnTargets.clear();
  OnlyBlockReturnTarget = {};
  PendingJumpThunks.clear();
  PendingAFPColdStubs.clear();
#ifdef ARCHITECTURE_arm64ec
  PendingQPCFallbackStubs.clear();
#endif
  PendingRetMissStubs.clear();
  PendingL1ColdStubs.clear();
  PendingOpStubs.clear();
  PendingDivideErrorStubs.clear();
  PendingCodeChangedStubs.clear();
  PendingFloatFlagsStubs.clear();
  PendingExternalEntryStubs.clear();
#ifdef _WIN32
  PendingSuspendStubs.clear();
#endif
  EntryCount = {};
  EntryRIP = {};
  CountUsedUp = {};
  BlockAFPEnsured = false;
  BlockHasArm64ECFastLeaf = false;
  BlockSkipDiskCache = false;
  JumpTargets.resize(IR->GetHeader()->BlockCount, {});
  Relocations.resize(PrevNumAllocations, FEXCore::CPU::Relocation::Default()); // Discard any relocations generated from a previous attempt

  CodeData.EntryPoints.clear();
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
  if (HostLazyAFP && IR->GetHeader()->BlockCount > 1) {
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
      LazyAFP);
  }

  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    auto BlockIROp = BlockHeader->CW<FEXCore::IR::IROp_CodeBlock>();
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_THROW_A_FMT(BlockIROp->Header.Op == IR::OP_CODEBLOCK, "IR type failed to be a code block");
#endif
    BlockAFPEnsured = IsAFPEnsuredAtEntry(BlockIROp->ID);

    auto BlockStartHostCode = GetCursorAddress<uint8_t*>();
    {
      const auto Node = IR->GetID(BlockNode);
      const auto Target = &JumpTargets[BlockIROp->ID];

      // if there's a pending branch, and it is not fall-through
      if (PendingTargetLabel && PendingTargetLabel != Target) {
        b_OrRestart(PendingTargetLabel);
        PendingTargetLabel = nullptr;
      }

      if (BlockIROp->EntryPoint) {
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

        auto* ReturnTarget = &OnlyBlockReturnTarget;
        if (IR->GetHeader()->BlockCount > 1) {
          ReturnTarget = &CallReturnTargets.try_emplace(Node).first->second;
        }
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
          EmitEntryPoint(BlockIROp->GuestEntryOffset, false, /*EmitSuspendCheck=*/false);
        } else if (IsLeafDAG) {
          // Pure leaf-RET DAG multiblock: bounded straight-line/forward-only execution
          // ending in RET (or native EC exit / syscall / break). Skip SuspendDoorbell at
          // entry; forged push+ret loops are guarded in PendingRetMissStubs.
          CodeData.EntryPoints.emplace_back(BlockStartRIP, GetCursorAddress<uint8_t*>());
          EmitEntryPoint(BlockIROp->GuestEntryOffset, false, /*EmitSuspendCheck=*/false);
        } else if (IsCallReturn) {
          // Internal CallRetStack fast return path: skip EmitSuspendInterruptCheck (callee
          // already checked) and emit 0 instructions when SpillSlots == 0. External entries
          // into this RIP route through a cold stub at the end of the multiblock that checks
          // SuspendDoorbell and branches back here.
          EmitEntryPoint(BlockIROp->GuestEntryOffset, false, /*EmitSuspendCheck=*/false);
          PendingExternalEntryStubs.push_back({
            .GuestRIP = BlockStartRIP,
            .GuestEntryOffset = BlockIROp->GuestEntryOffset,
            .InternalTarget = (SpillSlots == 0) ? Target : ReturnTarget,
          });
        } else {
          CodeData.EntryPoints.emplace_back(BlockStartRIP, GetCursorAddress<uint8_t*>());
          EmitEntryPoint(BlockIROp->GuestEntryOffset, CheckTF);
        }
#else
        if (CTX->Config.NeedsPendingInterruptFaultCheck && !NeedsPendingInterruptCheck(BlockIROp)) {
          // Only returns through the call-return stack come here directly, see FindPendingInterruptChecks.
          EmitEntryPoint(BlockIROp->GuestEntryOffset, false);
          PendingExternalEntryStubs.push_back({
            .GuestRIP = BlockStartRIP,
            .GuestEntryOffset = BlockIROp->GuestEntryOffset,
            .InternalTarget = Target,
          });
        } else {
          CodeData.EntryPoints.emplace_back(BlockStartRIP, GetCursorAddress<uint8_t*>());
          EmitEntryPoint(BlockIROp->GuestEntryOffset, CheckTF);
        }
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
        EmitSuspendInterruptCheck(BlockIROp->GuestEntryOffset);
      }
#endif

      // Blocks the decoder made for a guest address start a guest instruction: they carry its offset, or are the entry block.
      // Emit the pending interrupt check wherever a multiblock is entered (covering inter-multiblock edges) and once in every loop
      // inside it, while skipping other blocks, where execution reaches an exit or a loop in bounded instructions. Blocks inside an
      // instruction, like a REP loop, have neither an offset nor an entry, so that loop finishes first. No loop between instructions
      // is missed by that: it enters each instruction at its start, so that is what the walk reaches first.
      if (CTX->Config.NeedsPendingInterruptFaultCheck && NeedsPendingInterruptCheck(BlockIROp)) {
        if (!BlockIROp->EntryPoint) {
          DebugData->GuestOpcodes.push_back({BlockIROp->GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
        }
        EmitPendingInterruptFaultCheck();
      }
    }

    for (auto [CodeNode, IROp] : IR->GetCode(BlockNode)) {
      switch (IROp->Op) {
#define REGISTER_OP(op, x) \
  case FEXCore::IR::IROps::OP_##op: Op_##x(IROp, CodeNode); break

#define IROP_DISPATCH_DISPATCH
#include <FEXCore/IR/IRDefines_Dispatch.inc>
#undef REGISTER_OP

      default: Op_Unhandled(IROp, CodeNode); break;
      }
    }

    DebugData->Subblocks.push_back({static_cast<uint32_t>(BlockStartHostCode - CodeData.BlockBegin),
                                    static_cast<uint32_t>(GetCursorAddress<uint8_t*>() - BlockStartHostCode)});
  }

  // Make sure last branch is generated. It certainly can't be eliminated here.
  if (PendingTargetLabel) {
    b_OrRestart(PendingTargetLabel);
  }
  PendingTargetLabel = nullptr;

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

    if (PendingAFPColdStubs.size() == 1 || RequiresFarARM64Jumps) {
      for (auto& Stub : PendingAFPColdStubs) {
        BindOrRestart(&Stub.ColdLabel);
        EmitEnableAFPBody();
        b_OrRestart(&Stub.ResumeLabel);
      }
    } else {
      ARMEmitter::ForwardLabel SharedEnableAFP;
      for (auto& Stub : PendingAFPColdStubs) {
        BindOrRestart(&Stub.ColdLabel);
        adr_OrRestart(TMP2, &Stub.ResumeLabel);
        b_OrRestart(&SharedEnableAFP);
      }
      BindOrRestart(&SharedEnableAFP);
      EmitEnableAFPBody();
      br(TMP2);
    }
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
    ARMEmitter::ForwardLabel l_Suspend;
    ldr(TMP1.W(), STATE_PTR(CpuStateFrame, SuspendDoorbell));
    (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &l_Suspend);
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

#ifdef _WIN32
    (void)Bind(&l_Suspend);
    str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.SuspendTrapHandler));
    br(TMP2);
#endif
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
      ARMEmitter::ForwardLabel l_Miss;
      (void)cbnz(ARMEmitter::Size::i64Bit, TMP3, &l_Miss);
      br(TMP2);
      (void)Bind(&l_Miss);
      ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.DispatcherLoopTop));
      str(RipReg.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
      br(TMP2);
    }
  }

  if (!PendingOpStubs.empty()) {
    const auto LastGuestOpcode = DebugData->GuestOpcodes.back();
    const auto AddGuestOpcode = [this, DebugData](FEXCore::Core::DebugDataGuestOpcode GuestOpcode) {
      GuestOpcode.HostEntryOffset = GetCursorAddress<uint8_t*>() - CodeData.BlockBegin;
      DebugData->GuestOpcodes.push_back(GuestOpcode);
    };
    for (auto& Stub : PendingOpStubs) {
      BindOrRestart(&Stub.ColdLabel);
      AddGuestOpcode(Stub.GuestOpcode);
      (this->*Stub.Emit)(Stub.IROp, Stub.Node);
      b_OrRestart(&Stub.ResumeLabel);
    }
    // The code after the stubs keeps the guest instruction that it had without them.
    AddGuestOpcode(LastGuestOpcode);
  }

  for (auto& Stub : PendingFloatFlagsStubs) {
    BindOrRestart(&Stub.Label);
    EmitFloatFlags(Stub.Cond, Stub.Flags);
    b_OrRestart(Stub.Target);
  }

  for (auto& Stub : PendingDivideErrorStubs) {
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

  EmitCodeChangedStubs();

#ifdef _WIN32
  // The exception handlers recognize a suspend request by this instruction.
  static constexpr uint16_t SuspendMagic {0xCAFE};
#endif
  for (auto& Stub : PendingExternalEntryStubs) {
    CodeData.EntryPoints.emplace_back(Stub.GuestRIP, GetCursorAddress<uint8_t*>());
    DebugData->GuestOpcodes.push_back({Stub.GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
#ifdef _WIN32
    ldr(TMP2.W(), STATE_PTR(CpuStateFrame, SuspendDoorbell));
    cbz_OrRestart(ARMEmitter::Size::i32Bit, TMP2, Stub.InternalTarget);
    brk(SuspendMagic);
#else
    // The spill slots come first, like in the other entry points: code that is left at a check has to release them.
    EmitEntryPoint(Stub.GuestEntryOffset, false);
    EmitPendingInterruptFaultCheck();
    b_OrRestart(Stub.InternalTarget);
#endif
  }

#ifdef _WIN32
  for (auto& Stub : PendingSuspendStubs) {
    BindOrRestart(&Stub.ColdLabel);
    // Each check needs its own trap: the RIP entry is what tells the exception handlers where the guest stopped.
    DebugData->GuestOpcodes.push_back({Stub.GuestEntryOffset, GetCursorAddress<uint8_t*>() - CodeData.BlockBegin});
    brk(SuspendMagic);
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

  if (!HotCount) {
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

  const auto JITRIPEntriesBegin = JITBlockTailLocation + sizeof(JITBlockTail);
  auto JITRIPEntriesLocation = JITRIPEntriesBegin;

  {
    // Store the RIP entries.
    JITBlockTail.NumberOfRIPEntries = DebugData->GuestOpcodes.size();
    JITBlockTail.OffsetToRIPEntries = JITRIPEntriesBegin - JITBlockTailLocation;
    uintptr_t CurrentRIPOffset = 0;
    uint64_t CurrentPCOffset = 0;

    for (const auto& GuestOpcode : DebugData->GuestOpcodes) {
      int64_t HostPCOffset = GuestOpcode.HostEntryOffset - CurrentPCOffset;
      int64_t GuestRIPOffset = GuestOpcode.GuestEntryOffset - CurrentRIPOffset;

      JITRIPEntriesLocation += FEXCore::Utils::vl64pair::Encode(JITRIPEntriesLocation, HostPCOffset, GuestRIPOffset);

      CurrentPCOffset = GuestOpcode.HostEntryOffset;
      CurrentRIPOffset = GuestOpcode.GuestEntryOffset;
    }

    // Stores one bit for each entry and returns the offset to them, or 0 if none is set.
    auto StoreBits = [&](auto IsSet) -> uint32_t {
      if (std::ranges::none_of(DebugData->GuestOpcodes, IsSet)) {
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
    JITBlockTail.OffsetToCarryNotInverted = StoreBits([](const auto& GuestOpcode) -> bool { return !GuestOpcode.CarryInverted; });
    JITBlockTail.OffsetToPendingState = StoreBits([](const auto& GuestOpcode) -> bool { return GuestOpcode.PendingState; });
    JITBlockTail.OffsetToRoundingInFCW = StoreBits([](const auto& GuestOpcode) -> bool { return GuestOpcode.RoundingInFCW; });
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
