// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#ifndef _WIN32
#include <syscall.h>
#endif

#include "Interface/Context/Context.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/JITClass.h"

#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/EnumUtils.h>

namespace FEXCore::CPU {

DEF_OP(WFET) {
  auto Op = IROp->C<IR::IROp_WFET>();
  const auto Lower = GetReg(Op->Lower);
  const auto Upper = GetReg(Op->Upper);

  // Combine registers.
  mov(ARMEmitter::Size::i64Bit, TMP1, Lower);
  bfi(ARMEmitter::Size::i64Bit, TMP1, Upper, 32, 32);
  if (CTX->Config.TSCScale) {
    // Scale back to ARM64 TSC scale if necessary
    lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, CTX->Config.TSCScale);
  }

  // Clear the exclusive monitor so it can't spuriously wake up with that event.
  clrex();

  // Execute wfet to wait until the TSC.
  wfet(TMP1);
}

DEF_OP(GuestOpcode) {
  auto Op = IROp->C<IR::IROp_GuestOpcode>();
  // metadata
  DebugData->GuestOpcodes.push_back(
    {static_cast<uint64_t>(Op->GuestEntryOffset), GetCursorAddress<uint8_t*>() - CodeData.BlockBegin, Op->CarryInverted});
}

DEF_OP(Fence) {
  auto Op = IROp->C<IR::IROp_Fence>();
  switch (Op->Fence) {
  case IR::FenceType::Load: dmb(ARMEmitter::BarrierScope::ISHLD); break;
  case IR::FenceType::LoadStore: dmb(ARMEmitter::BarrierScope::ISH); break;
  case IR::FenceType::Store: dmb(ARMEmitter::BarrierScope::ISHST); break;
  case IR::FenceType::Inst: isb(); break;
  default: LOGMAN_MSG_A_FMT("Unknown Fence: {}", Op->Fence); break;
  }
}

DEF_OP(Break) {
  auto Op = IROp->C<IR::IROp_Break>();

  // First we must reset the stack
  ResetStack();

  Core::CpuStateFrame::SynchronousFaultDataStruct State = {
    .FaultToTopAndGeneratedException = 1,
    .Signal = Op->Reason.Signal,
    .TrapNo = Op->Reason.TrapNumber,
    .si_code = Op->Reason.si_code,
    .err_code = Op->Reason.ErrorRegister,
    .FaultAddress = 0, // Comes from SSA argument.
  };

  uint64_t Constant {};
  memcpy(&Constant, &State, sizeof(uint64_t));

  LoadConstant(ARMEmitter::Size::i64Bit, TMP1, static_cast<uint64_t>(Constant));

  auto FaultGPR = GetZeroableReg(Op->FaultAddress);

  // Can't use stp, offset is too large.
  str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, SynchronousFaultData));
  str(FaultGPR.X(), STATE, offsetof(FEXCore::Core::CpuStateFrame, SynchronousFaultData) + 8);

  if (CTX->HostFeatures.ProcessFeatures.SupportsFaultFreeSynchronousFaults) {
    ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SynchronousFault));
    br(TMP1);
  } else {
    switch (Op->Reason.Signal) {
    case Core::FAULT_SIGILL:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGILL));
      br(TMP1);
      break;
    case Core::FAULT_SIGTRAP:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGTRAP));
      br(TMP1);
      break;
    case Core::FAULT_SIGSEGV:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGSEGV));
      br(TMP1);
      break;
    default:
      ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.GuestSignal_SIGTRAP));
      br(TMP1);
      break;
    }
  }
}

DEF_OP(GetRoundingMode) {
  auto Dst = GetReg(Node);
  mrs(Dst, ARMEmitter::SystemRegister::FPCR);
  ubfx(ARMEmitter::Size::i64Bit, Dst, Dst, 22, 3);

  // FTZ is already in the correct location
  // Rounding mode is different
  //
  // Need to remap rounding mode from order nearest, pos inf, neg inf, toward
  // zero. Just swapping 01 and 10. That's a bitfield reverse. Round mode is in
  // bottom two bits. After reversing as a 32-bit operation, it'll be in [31:30]
  // and ripe for reinsertion back at 0.
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::Nearest) == 0);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::NegInfinity) == 1);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::PosInfinity) == 2);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::TowardsZero) == 3);

  rbit(ARMEmitter::Size::i32Bit, TMP1, Dst);
  bfi(ARMEmitter::Size::i64Bit, Dst, TMP1, 30, 2);
}

DEF_OP(SetRoundingMode) {
  auto Op = IROp->C<IR::IROp_SetRoundingMode>();
  auto Src = GetReg(Op->RoundMode);
  auto MXCSR = GetReg(Op->MXCSR);

  // As above, setup the rounding flags in [31:30]
  rbit(ARMEmitter::Size::i32Bit, TMP2, Src);
  // and extract
  lsr(ARMEmitter::Size::i32Bit, TMP2, TMP2, 30);

  mrs(TMP1, ARMEmitter::SystemRegister::FPCR);

  if (Op->SetDAZ) {
    // Only MXCSR updates carry FTZ (FPCR.FZ) and DAZ (FPCR.FIZ); x87 control word
    // updates must only change FPCR.RMode and preserve existing FTZ/DAZ state.
    if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
      // Insert {FTZ, R1, R0} into FPCR[24:22], then overwrite [23:22] with bit-reversed {R0, R1}.
      bfi(ARMEmitter::Size::i64Bit, TMP1, Src, 22, 3);
      bfi(ARMEmitter::Size::i64Bit, TMP1, TMP2, 22, 2);
    } else {
      lsr(ARMEmitter::Size::i64Bit, TMP2, Src, 2);
      bfi(ARMEmitter::Size::i64Bit, TMP1, TMP2, 24, 1);
    }

    if (HostSupportsAFP) {
      // Extract DAZ from MXCSR and insert into FPCR.FIZ
      bfxil(ARMEmitter::Size::i64Bit, TMP1, MXCSR, 6, 1);
    }
  } else if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
    // vixl simulator doesn't support anything beyond ties-to-even rounding
    // Insert the rounding flags
    bfi(ARMEmitter::Size::i64Bit, TMP1, TMP2, 22, 2);
  }

  // Now save the new FPCR
  msr(ARMEmitter::SystemRegister::FPCR, TMP1);
}

DEF_OP(PushRoundingMode) {
  auto Op = IROp->C<IR::IROp_PushRoundingMode>();
  auto Dest = GetReg(Node);

  // Activate lazy AFP before saving FPCR so SavedFPCR carries NEP|AH == 1 and PopRoundingMode does
  // not turn AFP off mid-block before subsequent FP ops.
  EnsureAFPActive();

  // Save the old rounding mode
  mrs(Dest, ARMEmitter::SystemRegister::FPCR);

  // vixl simulator doesn't support anything beyond ties-to-even rounding
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    return;
  }

  // Insert the rounding flags, reversing the mode bits as above
  if (Op->RoundMode == 3) {
    orr(ARMEmitter::Size::i64Bit, TMP1, Dest, 3 << 22);
  } else if (Op->RoundMode == 0) {
    and_(ARMEmitter::Size::i64Bit, TMP1, Dest, ~(3 << 22));
  } else {
    LOGMAN_THROW_A_FMT(Op->RoundMode == 1 || Op->RoundMode == 2, "expect a valid round mode");

    and_(ARMEmitter::Size::i64Bit, TMP1, Dest, ~(3 << 22));
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, (Op->RoundMode == 2 ? 1 : 2) << 22);
  }

  // Now save the new FPCR
  msr(ARMEmitter::SystemRegister::FPCR, TMP1);
}

DEF_OP(PopRoundingMode) {
  auto Op = IROp->C<IR::IROp_PopRoundingMode>();
  auto SavedFPCR = GetReg(Op->FPCR);
  if (HostLazyAFP) {
    // Set AFPActive non-zero before msr so hardware NEP|AH == 1 is never observed with AFPActive == 0,
    // then synchronize AFPActive with the restored FPCR's NEP|AH bits (bits [2:1]) without clobbering NZCV.
    movz(ARMEmitter::Size::i32Bit, TMP1, 1);
    strb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  }
  msr(ARMEmitter::SystemRegister::FPCR, SavedFPCR);
  if (HostLazyAFP) {
    and_(ARMEmitter::Size::i64Bit, TMP1, SavedFPCR, (1U << 2) | (1U << 1));
    strb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
    InvalidateBlockAFPEnsured();
  }
}

DEF_OP(Print) {
  auto Op = IROp->C<IR::IROp_Print>();

  PushDynamicRegs(TMP1);
  SpillStaticRegs(TMP1);

  if (IsGPR(Op->Value)) {
    mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, GetReg(Op->Value));
    ldr(ARMEmitter::XReg::x3, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.PrintValue));
  } else {
    fmov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, GetVReg(Op->Value), false);
    fmov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, GetVReg(Op->Value), true);
    ldr(ARMEmitter::XReg::x3, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.PrintVectorValue));
  }

  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    if (IsGPR(Op->Value)) {
      GenerateIndirectRuntimeCall<void, uint64_t>(ARMEmitter::Reg::r3);
    } else {
      GenerateIndirectRuntimeCall<void, uint64_t, uint64_t>(ARMEmitter::Reg::r3);
    }
  } else {
    blr(ARMEmitter::Reg::r3);
  }

  FillStaticRegs();
  InvalidateBlockAFPEnsured();
  PopDynamicRegs();
}

DEF_OP(PrintMsg) {
  auto Op = IROp->C<IR::IROp_PrintMsg>();

  PushDynamicRegs(TMP1);
  SpillStaticRegs(TMP1);

  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, reinterpret_cast<uintptr_t>(Op->Value));
  ldr(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.PrintMsgValue));

  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<void, uint64_t>(ARMEmitter::Reg::r1);
  } else {
    blr(ARMEmitter::Reg::r1);
  }

  FillStaticRegs();
  InvalidateBlockAFPEnsured();
  PopDynamicRegs();
}

DEF_OP(ProcessorID) {
  if (CTX->HostFeatures.SupportsCPUIndexInTPIDRRO) {
    mrs(GetReg(Node), ARMEmitter::SystemRegister::TPIDRRO_EL0);
    return;
  }
#ifdef _WIN32
  else {
    // If on Windows and TPIDRRO isn't supported (like in wine), then this is a programming error.
    ERROR_AND_DIE_FMT("Unsupported");
  }
#else
  ARMEmitter::ForwardLabel UseSyscall;
  ARMEmitter::ForwardLabel Done;

  // The kernel updates cpu_id and node_id in the thread's rseq area before it returns to user space on another CPU, so they are as
  // recent as what getcpu returns. The guest can't tell the difference, and RDTSCP is common in timers.
  // The offset comes from the state and not from a constant because cached code may run with another libc.
  constexpr uint32_t RseqCPUID = 4;
  constexpr uint32_t RseqNodeID = 20;
  ldr(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.RseqOffset));
  (void)cbz(ARMEmitter::Size::i64Bit, TMP1, &UseSyscall);
  mrs(TMP2, ARMEmitter::SystemRegister::TPIDR_EL0);
  add(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP2);
  ldr(TMP2.W(), TMP1, RseqCPUID);
  ldr(TMP3.W(), TMP1, RseqNodeID);
  ldr(TMP1.W(), TMP1, RseqCPUID);
  // Negative in a thread for which registration failed.
  (void)tbnz(TMP2, 31, &UseSyscall);
  // If the thread moved between the loads, CPU and node might not belong together.
  sub(ARMEmitter::Size::i32Bit, TMP1, TMP1, TMP2);
  (void)cbnz(ARMEmitter::Size::i32Bit, TMP1, &UseSyscall);
  // uint32_t Res = (node << 12) | cpu;
  orr(ARMEmitter::Size::i64Bit, GetReg(Node), TMP2, TMP3, ARMEmitter::ShiftType::LSL, 12);
  (void)b(&Done);

  (void)Bind(&UseSyscall);
  // We always need to spill x8 since we can't know if it is live at this SSA location
  uint32_t SpillMask = 1U << 8;

  // Ordering is incredibly important here
  // We must spill any overlapping registers first THEN claim we are in a syscall without invalidating state at all
  // Only spill the registers that intersect with our usage
  SpillStaticRegs(TMP1, {
                          .GPRSpillMask = SpillMask,
                          .FPRs = false,
                        });

  // Now that we are spilled, store in the state that we are in a syscall
  // Still without overwriting registers that matter
  // 16bit LoadConstant to be a single instruction
  // We must always spill at least one register (x8) so this value always has a bit set
  // This gives the signal handler a value to check to see if we are in a syscall at all
  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, SpillMask & 0xFFFF);
  str(ARMEmitter::XReg::x0, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

  // Allocate some temporary space for storing the uint32_t CPU and Node IDs
  sub(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 16);

  // Load the getcpu syscall number
#if defined(ARCHITECTURE_x86_64)
  // Just to ensure the syscall number doesn't change if compiled for an x86_64 host.
  constexpr auto GetCPUSyscallNum = 0xa8;
#else
  constexpr auto GetCPUSyscallNum = SYS_getcpu;
#endif
  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r8, GetCPUSyscallNum);

  // CPU pointer in x0
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, ARMEmitter::Reg::rsp, 0);
  // Node in x1
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, ARMEmitter::Reg::rsp, 4);

  svc(0);
  // On updated signal mask we can receive a signal RIGHT HERE

  // Load the values returned by the kernel
  ldp<ARMEmitter::IndexType::OFFSET>(ARMEmitter::WReg::w0, ARMEmitter::WReg::w1, ARMEmitter::Reg::rsp);
  // Deallocate stack space
  add(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::rsp, ARMEmitter::Reg::rsp, 16);

  // Now that we are done in the syscall we need to carefully peel back the state
  // First unspill the registers from before

  FillStaticRegs({
    .OptionalReg = ARMEmitter::Reg::r8,
    .OptionalReg2 = ARMEmitter::Reg::r2,
    .GPRFillMask = SpillMask,
    .FPRs = false,
  });
  InvalidateBlockAFPEnsured();

  // Now the registers we've spilled are back in their original host registers
  // We can safely claim we are no longer in a syscall
  str(ARMEmitter::XReg::zr, STATE, offsetof(FEXCore::Core::CpuStateFrame, InSyscallInfo));

  // Now store the result in the destination in the expected format
  // uint32_t Res = (node << 12) | cpu;
  // CPU is in w0
  // Node is in w1
  orr(ARMEmitter::Size::i64Bit, GetReg(Node), ARMEmitter::Reg::r0, ARMEmitter::Reg::r1, ARMEmitter::ShiftType::LSL, 12);
  (void)Bind(&Done);
#endif
}

DEF_OP(RDRAND) {
  auto Op = IROp->C<IR::IROp_RDRAND>();

  if (CTX->HostFeatures.SupportsRAND) {
    mrs(GetReg(Node), Op->GetReseeded ? ARMEmitter::SystemRegister::RNDRRS : ARMEmitter::SystemRegister::RNDR);
    return;
  }

  // Software fallback, call the host RNG generator.
  PushDynamicRegs(TMP4);
  SpillStaticRegs(TMP4);

  // x0 = Reseed
  // x1 = Generator
  LoadConstant(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, Op->GetReseeded ? 1 : 0);
  ldr(ARMEmitter::XReg::x1, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.RDRANDFallback));

  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<__uint128_t, uint64_t>(ARMEmitter::Reg::r1);
  } else {
    blr(ARMEmitter::Reg::r1);
  }

  if (!TMP_ABIARGS) {
    mov(ARMEmitter::Size::i64Bit, TMP1, ARMEmitter::Reg::r0);
    mov(ARMEmitter::Size::i64Bit, TMP2, ARMEmitter::Reg::r1);
  }

  FillStaticRegs();
  InvalidateBlockAFPEnsured();
  PopDynamicRegs();

  // Results are in x0, x1
  // std::optional<uint64_t>: value in x0, engaged flag in the low byte of x1. Match the hardware behaviour of setting Z when
  // no number was produced.
  mov(ARMEmitter::Size::i64Bit, GetReg(Node), TMP1);
  tst(ARMEmitter::Size::i64Bit, TMP2, 0xFF);
}

DEF_OP(Yield) {
  yield();
}

DEF_OP(MonoBackpatcherWrite) {
  auto Op = IROp->C<IR::IROp_MonoBackpatcherWrite>();

  mov(ARMEmitter::Size::i64Bit, TMP3, GetReg(Op->Addr));
  mov(ARMEmitter::Size::i64Bit, TMP4, GetReg(Op->Value));

  PushDynamicRegs(TMP1);
  SpillStaticRegs(TMP1);

  mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r0, STATE.R());
  mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r1, IR::OpSizeToSize(Op->Size));

  if (!TMP_ABIARGS) {
    mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r2, TMP3);
    mov(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r3, TMP4);
  }

#ifdef ARCHITECTURE_arm64ec
  ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
  LoadConstant(ARMEmitter::Size::i32Bit, TMP1, 1);
  strb(TMP1.W(), TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
#endif

  ldr(ARMEmitter::XReg::x4, STATE, offsetof(FEXCore::Core::CpuStateFrame, Pointers.MonoBackpatcherWrite));
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    GenerateIndirectRuntimeCall<void, void*, uint8_t, uint64_t, uint64_t>(ARMEmitter::Reg::r4);
  } else {
    blr(ARMEmitter::Reg::r4);
  }

#ifdef ARCHITECTURE_arm64ec
  ldr(TMP2, ARMEmitter::XReg::x18, TEB_CPU_AREA_OFFSET);
  strb(ARMEmitter::WReg::zr, TMP2, CPU_AREA_IN_SYSCALL_CALLBACK_OFFSET);
#endif

  FillStaticRegs();
  InvalidateBlockAFPEnsured();
  PopDynamicRegs();
}

} // namespace FEXCore::CPU
