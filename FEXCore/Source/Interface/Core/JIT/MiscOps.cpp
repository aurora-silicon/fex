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
#include "Interface/Core/JIT/WFETClamp.h"

#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/EnumUtils.h>

namespace FEXCore::CPU {

DEF_OP(WFET) {
  auto Op = IROp->C<IR::IROp_WFET>();
  const auto Dst = GetReg(Node);
  const auto Lower = GetReg(Op->Lower);
  const auto Upper = GetReg(Op->Upper);

  // Combine EDX:EAX into the 64-bit unsigned target TSC (upper 32 bits ignored).
  mov(ARMEmitter::Size::i64Bit, TMP1, Lower);
  bfi(ARMEmitter::Size::i64Bit, TMP1, Upper, 32, 32);
  if (CTX->Config.TSCScale) {
    // Scale back to ARM64 CNTVCT_EL0 counter ticks.
    lsr(ARMEmitter::Size::i64Bit, TMP1, TMP1, CTX->Config.TSCScale);
  }

  auto ReadCounter = [this](ARMEmitter::Register Reg) {
    if (CTX->HostFeatures.SupportsECV) {
      mrs(Reg, ARMEmitter::SystemRegister::CNTVCTSS_EL0);
    } else {
      isb();
      mrs(Reg, ARMEmitter::SystemRegister::CNTVCT_EL0);
    }
  };

  // Clamp wait duration to an IA32_UMWAIT_CONTROL-compatible OS max-time window so
  // large or UINT64_MAX deadlines never hang WFET indefinitely.
  const uint64_t MaxCntDelta = GetWFETMaxCounterDelta(CTX->Config.TSCScale);

  ARMEmitter::ForwardLabel Done;
  ARMEmitter::ForwardLabel Unclamped;

  // Default result: CF = 0 (not terminated by OS max-time limit).
  movz(ARMEmitter::Size::i32Bit, Dst, 0);

  // Read current virtual counter into TMP2.
  ReadCounter(TMP2);

  // Delta = TargetCnt - NowCnt. Skip waiting if TargetCnt <= NowCnt (unsigned).
  subs(ARMEmitter::Size::i64Bit, TMP3, TMP1, TMP2);
  (void)b(ARMEmitter::Condition::CC_LS, &Done);

  // Compare Delta against MaxCntDelta.
  LoadConstant(ARMEmitter::Size::i64Bit, TMP4, MaxCntDelta);
  cmp(ARMEmitter::Size::i64Bit, TMP3, TMP4);
  (void)b(ARMEmitter::Condition::CC_LS, &Unclamped);

  // Clamped to OS deadline: Delta > MaxCntDelta implies NowCnt + MaxCntDelta < TargetCnt <= UINT64_MAX.
  add(ARMEmitter::Size::i64Bit, TMP1, TMP2, TMP4);
  clrex();
  wfet(TMP1);

  // Intel SDM: CF = 1 iff clamped to OS deadline and counter reached or exceeded it on wake.
  ReadCounter(TMP2);
  cmp(ARMEmitter::Size::i64Bit, TMP2, TMP1);
  cset(ARMEmitter::Size::i32Bit, Dst, ARMEmitter::Condition::CC_HS);
  (void)b(&Done);

  (void)Bind(&Unclamped);
  // Clear the exclusive monitor so it can't spuriously wake up with that event.
  clrex();
  wfet(TMP1);

  (void)Bind(&Done);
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

  StoreSynchronousFaultData(Op->Reason, GetZeroableReg(Op->FaultAddress));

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

DEF_OP(SetRoundingMode) {
  auto Op = IROp->C<IR::IROp_SetRoundingMode>();

  // Remap x86 rounding mode (RN=00, RM=01, RP=10, RZ=11) to ARM64 FPCR.RMode
  // (RN=00, RP=01, RM=10, RZ=11) by swapping bits [1:0].
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::Nearest) == 0);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::NegInfinity) == 1);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::PosInfinity) == 2);
  static_assert(FEXCore::ToUnderlying(IR::RoundMode::TowardsZero) == 3);

  // VIXL simulator doesn't support anything beyond ties-to-even rounding; without SetDAZ nothing in FPCR changes.
  if (!Op->SetDAZ && !CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    return;
  }

  // Compute TMP3 = (old_FPCR ^ new_FPCR) masked strictly to the updated FPCR bits (with upper 32 bits 0).
  // Writing FPCR is expensive even when unchanged and most writes are no-ops, so EmitSetRoundingModeStub
  // applies TMP1 ^= TMP3 and executes msr FPCR out of line. Do not touch NZCV because host flags may hold
  // live guest flags here.
  auto& Stub = AddOpStub(&Arm64JITCore::EmitSetRoundingModeStub, IROp, Node);

  if (Op->SetDAZ) {
    // Only MXCSR updates carry FTZ (FPCR.FZ, bit 24) and DAZ (FPCR.FIZ, bit 0); x87 control word
    // updates must only change FPCR.RMode and preserve existing FTZ/DAZ state.
    uint64_t ConstRoundMode = 0;
    if (IsInlineConstant(Op->RoundMode, &ConstRoundMode)) {
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
        const uint32_t ArmBits = static_cast<uint32_t>((ConstRoundMode & 4ULL) | ((ConstRoundMode & 1ULL) << 1) | ((ConstRoundMode >> 1) & 1ULL));
        if (ArmBits == 0) {
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 7U << 22);
        } else if (ArmBits == 5) {
          // 0b101 << 22 is two non-contiguous bits; toggle FTZ (bit 24) and RMode[0] (bit 22) without a register load.
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, 4U << 22);
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 22);
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
        } else {
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, static_cast<uint64_t>(ArmBits) << 22);
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
        }
      } else {
        if ((ConstRoundMode & 4ULL) != 0) {
          eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, 1U << 24);
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 24);
        } else {
          and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 1U << 24);
        }
      }
    } else {
      auto Src = GetReg(Op->RoundMode);
      if (CTX->Config.DisableVixlIndirectCalls) [[likely]] {
        // rbit places {R0, R1} in TMP2[31:30]; bfxil places FTZ (Src[2]) in TMP2[0].
        // ROR #8 aligns {FTZ, R0, R1} directly to FPCR[24:22].
        rbit(ARMEmitter::Size::i32Bit, TMP2, Src);
        bfxil(ARMEmitter::Size::i32Bit, TMP2, Src, 2, 1);
        mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
        eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, TMP2, ARMEmitter::ShiftType::ROR, 8);
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 7U << 22);
      } else {
        mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
        eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, Src, ARMEmitter::ShiftType::LSL, 22);
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 1U << 24);
      }
    }

    if (HostSupportsAFP) {
      // Compare FPCR.FIZ (bit 0) against MXCSR.DAZ (bit 6) and insert diff into TMP3[0].
      uint64_t ConstMXCSR = 0;
      if (IsInlineConstant(Op->MXCSR, &ConstMXCSR)) {
        if ((ConstMXCSR & (1ULL << 6)) != 0) {
          eor(ARMEmitter::Size::i32Bit, TMP2, TMP1, 1);
          bfxil(ARMEmitter::Size::i32Bit, TMP3, TMP2, 0, 1);
        } else {
          bfxil(ARMEmitter::Size::i32Bit, TMP3, TMP1, 0, 1);
        }
      } else {
        auto MXCSR = GetReg(Op->MXCSR);
        eor(ARMEmitter::Size::i32Bit, TMP2, TMP1, MXCSR, ARMEmitter::ShiftType::LSR, 6);
        bfxil(ARMEmitter::Size::i32Bit, TMP3, TMP2, 0, 1);
      }
    }
  } else {
    uint64_t ConstRoundMode = 0;
    if (IsInlineConstant(Op->RoundMode, &ConstRoundMode)) {
      const uint32_t ArmRMode = static_cast<uint32_t>(((ConstRoundMode & 1ULL) << 1) | ((ConstRoundMode >> 1) & 1ULL));
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      if (ArmRMode == 0) {
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP1, 3U << 22);
      } else {
        eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, static_cast<uint64_t>(ArmRMode) << 22);
        and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 3U << 22);
      }
    } else {
      // rbit places {R0, R1} in TMP2[31:30]; LSR #8 aligns them to FPCR[23:22].
      auto Src = GetReg(Op->RoundMode);
      rbit(ARMEmitter::Size::i32Bit, TMP2, Src);
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      eor(ARMEmitter::Size::i32Bit, TMP3, TMP1, TMP2, ARMEmitter::ShiftType::LSR, 8);
      and_(ARMEmitter::Size::i32Bit, TMP3, TMP3, 3U << 22);
    }
  }

  cbnz_OrRestart(ARMEmitter::Size::i32Bit, TMP3, &Stub.ColdLabel);
  BindOrRestart(&Stub.ResumeLabel);
}

void Arm64JITCore::EmitSetRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  // TMP1 = current FPCR, TMP3 = differing bits (old ^ new) with upper 32 bits zero.
  eor(ARMEmitter::Size::i64Bit, TMP1, TMP1, TMP3);
  msr(ARMEmitter::SystemRegister::FPCR, TMP1);
}

DEF_OP(PushRoundingMode) {
  auto Op = IROp->C<IR::IROp_PushRoundingMode>();
  auto Dest = GetReg(Node);

  // Activate lazy AFP before saving FPCR so SavedFPCR carries NEP|AH == 1 and PopRoundingMode does
  // not turn AFP off mid-block before subsequent FP ops.
  EnsureAFPActive();

  // vixl simulator doesn't support anything beyond ties-to-even rounding; PopRoundingMode also returns early.
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    return;
  }

  bool CanUseSkipStub = false;
  if (Op->RoundMode != 3) {
    auto NextWrap = Node->Header.Next;
    for (uint32_t Steps = 0; Steps < 8 && !NextWrap.IsInvalid(); ++Steps) {
      auto NextNode = IR->GetNode(NextWrap);
      const auto* NextOp = IR->GetOp<IR::IROp_Header>(NextNode);
      if (NextOp->Op == IR::OP_POPROUNDINGMODE) {
        CanUseSkipStub = GetReg(NextOp->C<IR::IROp_PopRoundingMode>()->FPCR) == Dest;
        break;
      }
      if (NextOp->Op == IR::OP_ENDBLOCK || NextOp->Op == IR::OP_SPILLREGISTER || NextOp->Op == IR::OP_PUSHROUNDINGMODE) {
        break;
      }
      NextWrap = NextNode->Header.Next;
    }
  }

  if (CanUseSkipStub) {
    // Fast path when FPCR.RMode already matches Op->RoundMode: avoid both serializing msr FPCR writes
    // and preserve host NZCV (live guest flags may cross vcvtps2ph).
    // Mode 0 (RN) keeps Dest == 0 on match so PopRoundingMode uses cbnz (avoids Apple Silicon mrs->tbnz penalty).
    // Modes 1/2 (RM/RP) test bits 22/23 directly with tbz/tbnz (-1 insn vs ubfx+sub+cbnz) and tag bit 63 (RES0) in the stub.
    RoundingSkipStubReg = Dest;
    RoundingSkipStubUsesBit63 = (Op->RoundMode != 0);
    auto& Stub = AddOpStub(&Arm64JITCore::EmitPushRoundingModeStub, IROp, Node);
    if (Op->RoundMode == 0) {
      mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
      and_(ARMEmitter::Size::i64Bit, Dest, TMP1, 3ULL << 22);
      cbnz_OrRestart(ARMEmitter::Size::i64Bit, Dest, &Stub.ColdLabel);
    } else if (Op->RoundMode == 1) {
      // NegInfinity (ARM RMode = 0b10: bit 23 = 1, bit 22 = 0)
      mrs(Dest, ARMEmitter::SystemRegister::FPCR);
      tbz_OrRestart(Dest, 23, &Stub.ColdLabel);
      tbnz_OrRestart(Dest, 22, &Stub.ColdLabel);
    } else {
      LOGMAN_THROW_A_FMT(Op->RoundMode == 2, "expect a valid round mode");
      // PosInfinity (ARM RMode = 0b01: bit 23 = 0, bit 22 = 1)
      mrs(Dest, ARMEmitter::SystemRegister::FPCR);
      tbz_OrRestart(Dest, 22, &Stub.ColdLabel);
      tbnz_OrRestart(Dest, 23, &Stub.ColdLabel);
    }
    BindOrRestart(&Stub.ResumeLabel);
    return;
  }

  RoundingSkipStubReg = ARMEmitter::Reg::zr;
  RoundingSkipStubUsesBit63 = false;

  // Save the old rounding mode (Mode 3 / TowardsZero stays inline to avoid 4 taken cold-stub
  // branches under default RN MXCSR).
  mrs(Dest, ARMEmitter::SystemRegister::FPCR);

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

void Arm64JITCore::EmitPushRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  auto Op = IROp->C<IR::IROp_PushRoundingMode>();
  auto Dest = GetReg(Node);
  if (Op->RoundMode == 0) {
    // TMP1 holds the original FPCR value read in PushRoundingMode (with non-zero RMode bits [23:22],
    // so Dest = TMP1 is guaranteed non-zero).
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP1, ~(3ULL << 22));
    msr(ARMEmitter::SystemRegister::FPCR, TMP2);
    mov(ARMEmitter::Size::i64Bit, Dest, TMP1);
  } else {
    // Dest holds the original FPCR value read in PushRoundingMode (with bit 63 == 0).
    LOGMAN_THROW_A_FMT(Op->RoundMode == 1 || Op->RoundMode == 2, "expect a valid round mode");
    const uint64_t ArmRMode = (Op->RoundMode == 2 ? 1ULL : 2ULL);
    and_(ARMEmitter::Size::i64Bit, TMP1, Dest, ~(3ULL << 22));
    orr(ARMEmitter::Size::i64Bit, TMP1, TMP1, ArmRMode << 22);
    msr(ARMEmitter::SystemRegister::FPCR, TMP1);
    // Tag bit 63 (RES0 in FPCR) so PopRoundingMode knows FPCR was modified.
    orr(ARMEmitter::Size::i64Bit, Dest, Dest, 1ULL << 63);
  }
}

DEF_OP(PopRoundingMode) {
  if (!CTX->Config.DisableVixlIndirectCalls) [[unlikely]] {
    return;
  }

  auto Op = IROp->C<IR::IROp_PopRoundingMode>();
  auto SavedFPCR = GetReg(Op->FPCR);
  if (SavedFPCR == RoundingSkipStubReg && RoundingSkipStubReg != ARMEmitter::Reg::zr) {
    const bool UsesBit63 = RoundingSkipStubUsesBit63;
    RoundingSkipStubReg = ARMEmitter::Reg::zr;
    RoundingSkipStubUsesBit63 = false;
    auto& Stub = AddOpStub(&Arm64JITCore::EmitPopRoundingModeStub, IROp, Node);
    if (UsesBit63) {
      tbnz_OrRestart(SavedFPCR, 63, &Stub.ColdLabel);
    } else {
      cbnz_OrRestart(ARMEmitter::Size::i64Bit, SavedFPCR, &Stub.ColdLabel);
    }
    BindOrRestart(&Stub.ResumeLabel);
    return;
  }

  if (HostLazyAFP) {
    // Set AFPActive non-zero before msr so hardware NEP|AH == 1 is never observed with AFPActive == 0,
    // then synchronize AFPActive with the restored FPCR's NEP|AH bits (bits [2:1]) without clobbering NZCV.
    // PushRoundingMode calls EnsureAFPActive() before saving SavedFPCR, so NEP|AH stays enabled and
    // BlockAFPEnsured remains valid (matching LazyAFPAnalysis::Effect::None for OP_POPROUNDINGMODE).
    movz(ARMEmitter::Size::i32Bit, TMP1, 1);
    strb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  }
  msr(ARMEmitter::SystemRegister::FPCR, SavedFPCR);
  if (HostLazyAFP) {
    and_(ARMEmitter::Size::i64Bit, TMP1, SavedFPCR, (1U << 2) | (1U << 1));
    strb(TMP1.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  }
}

void Arm64JITCore::EmitPopRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node) {
  auto Op = IROp->C<IR::IROp_PopRoundingMode>();
  auto SavedFPCR = GetReg(Op->FPCR);
  and_(ARMEmitter::Size::i64Bit, TMP1, SavedFPCR, ~(1ULL << 63));
  if (HostLazyAFP) {
    // Keep AFPActive non-zero before msr so hardware NEP|AH == 1 is never observed with AFPActive == 0,
    // then synchronize AFPActive with the restored FPCR's NEP|AH bits (bits [2:1]) without clobbering NZCV.
    movz(ARMEmitter::Size::i32Bit, TMP2, 1);
    strb(TMP2.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  }
  msr(ARMEmitter::SystemRegister::FPCR, TMP1);
  if (HostLazyAFP) {
    and_(ARMEmitter::Size::i64Bit, TMP2, TMP1, (1U << 2) | (1U << 1));
    strb(TMP2.W(), STATE, offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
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

  // Load the values returned by the kernel and deallocate stack space.
  ldp<ARMEmitter::IndexType::POST>(ARMEmitter::WReg::w0, ARMEmitter::WReg::w1, ARMEmitter::Reg::rsp, 16);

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
