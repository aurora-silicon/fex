.text
.balign 16

  // __os_arm64x_x64_jump in ARM64EC docs
  // Expects target code address in x9
.globl DispatchJump
DispatchJump:
  str lr, [sp, #-8]! // Push return address to stack, this will be popped by the x86 RET instr.
  b check_target_ec

  // __os_arm64x_dispatch_ret in ARM64EC docs
  // Expects target code address in lr
.globl RetToEntryThunk
RetToEntryThunk:
  mov x9, lr
  // Fast return to x86-64 JIT via CallRetStack[0] when FillSpecialRegs is a no-op
  // (non-SVE + LazyAFP/no-AFP, enabled at ProcessInit). Uses only volatile ARM64EC registers
  // (x9..x12, x15..x17) before setting InSimulation = 1, with CallRetSP in x17 so
  // CallRetStack::HandleAccessViolation resets the exact base register on guard fault.
  // Hoist TEB->ChpeV2CpuAreaInfo and EmulatorStackBase loads to hide dependent L1 latency.
  ldr x15, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  adrp x10, RetToEntryFastReturnEnabled
  ldr w10, [x10, #:lo12:RetToEntryFastReturnEnabled]
  cbz w10, check_target_ec

  cbz x15, check_target_ec
  ldr x16, [x15, #0x30] // EmulatorData[0] = CpuStateFrame* (STATE)
  ldr x10, [x15, #0x8]  // ChpeV2CpuAreaInfo->EmulatorStackBase (hoisted before InSimulation = 1)
  cbz x16, check_target_ec
  ldr x17, [x16, #0xb0] // CpuStateFrame::State.callret_sp (verified by static_assert)
  ldp x11, x12, [x17]   // x11 = CallRetStack[0].GuestRIP, x12 = HostRetPC
  sub x11, x11, x9
  cbnz x11, check_target_ec
  cbz x12, check_target_ec

  // HIT: CallRetStack holds only compiled JIT x86-64 return blocks or Dispatcher::l_ExitReturnToEC.
  // Preserve x10 = GuestReturnRIP (= x9) for l_ExitReturnToEC; no memory accesses follow InSimulation = 1.
  str x16, [x16, #0xb8] // CpuStateFrame::State.callret_use: in translated code (verified by static_assert)
  mov w11, #1
  strb w11, [x15, #0x0] // ChpeV2CpuAreaInfo->InSimulation = 1
  mov x28, x16 // STATE = CpuStateFrame*
  mov x23, sp // StaticRegisters[REG_RSP] = guest RSP
  mov sp, x10 // sp = EmulatorStackBase
  mov x10, x9 // TMP1 = GuestReturnRIP (preserved for l_ExitReturnToEC)
  add x17, x17, #0x10 // Pop REG_CALLRET_SP
  ret x12 // HW-RAS-matched return to l_CallReturn / l_ExitReturnToEC

check_target_ec:
  // Check if target is in fact x86 code
  ldr x16, [x18, #0x60] // TEB->PEB
  ldr x16, [x16, #0x368] // PEB->EcCodeBitMap
  lsr x17, x9, #18
  ldr x16, [x16, x17, lsl #3]
  lsr x17, x9, #12
  lsr x16, x16, x17
  tbnz x16, #0, ExitFunctionSuspendResumePoint
  b enter_jit

  // __os_arm64x_dispatch_call_no_redirect in ARM64EC docs
  // Expects target code address in x9, and to be called using a 'blr x16' instruction.
.globl ExitToX64
ExitToX64:
  str lr, [sp, #-8]! // Push return address to stack, this will be popped by the x86 RET instr.
  mov w12, #1 // Inform DispatcherLoopTopEnterEC to push {lr, l_ExitReturnToEC} onto CallRetStack.
  b enter_jit_with_flag

enter_jit:
  mov w12, #0
enter_jit_with_flag:
  ldr x17, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  mov w16, #1
  strb w16, [x17, #0x0] // ChpeV2CpuAreaInfo->InSimulation
  ldr x16, [x17, #0x40] // ChpeV2CpuAreaInfo->EmulatorData[2] - DispatcherLoopTopEnterEC
  br x16 // DispatcherLoopTopEnterEC(RIP:x9, FromExitToX64:w12, LR:lr, CPUArea:x17)

  // Invoked by KiUserEmulationDispatcher after e.g. an NtContinue to x86 code
.global BeginSimulation
BeginSimulation:
  ldr x17, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  ldr x16, [x17, #0x8] // ChpeV2CpuAreaInfo->EmulatorStackBase
  mov sp, x16
  ldr x0, [x17, #0x18] // ChpeV2CpuAreaInfo->ContextAmd64
  bl "#SyncThreadContext"

  // Runs the guest from CpuStateFrame::State. InSimulation has to be set already
.global "#ResumeSimulation"
"#ResumeSimulation":
  ldr x17, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  ldr x16, [x17, #0x8] // ChpeV2CpuAreaInfo->EmulatorStackBase
  mov sp, x16
  ldr x16, [x17, #0x48] // ChpeV2CpuAreaInfo->EmulatorData[3] - DispatcherLoopTopEnterECFillSRA
  mov x11, #0 // Zero ENTRY_FILL_SRA_SINGLE_INST_REG to avoid single step
  br x16 // DispatcherLoopTopEnterECFillSRA(SingleInst:x10, CPUArea:x17)

  // Called into by FEXCore
  // Expects the target code address in x9
.global ExitFunctionEC
ExitFunctionEC:
  // Lazy FEAT_AFP: only clear FPCR.NEP|AH when JIT actually enabled them.
  // Interleave TEB->ChpeV2CpuAreaInfo load (x16) with CpuStateFrame::AFPActive load (w17)
  // to hide load-use latency while preserving strict exception/suspend ordering:
  //   1. Clear FPCR.NEP|AH and AFPActive BEFORE clearing InSimulation = 0.
  //   2. Check SuspendDoorbell AFTER clearing InSimulation = 0.
  ldrb w17, [x28, #0x534] // CpuStateFrame::AFPActive (verified by static_assert in Module.cpp)
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo (hoisted to hide load latency)
  cbz w17, 1f
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x28, #0x534] // CpuStateFrame::AFPActive = 0
1:
  strb wzr, [x16, #0x0] // ChpeV2CpuAreaInfo->InSimulation
  ldr w17, [x28, #0x530] // CpuStateFrame::SuspendDoorbell (verified by static_assert in Module.cpp)
  cbnz w17, ExitFunctionSuspendPoint

.global ExitFunctionSuspendResumePoint
ExitFunctionSuspendResumePoint:
  // Either return to an exit thunk (return to ARM64EC function) or call an entry thunk (call to ARM64EC function).
  // It is assumed that a 'blr x16' instruction is only ever used to call into x86 code from an exit thunk, and that all
  // exported ARM64EC functions have a 4-byte offset to their entry thunk immediately before their first instruction.
  ldursw x23, [x9, #-0x4] // Load either the entry thunk offset or the calling instruction (hoisted to hide latency).
  mov w16, #0x200
  movk w16, #0xd63f, lsl 16 // blr x16
  mov x17, x9
  cmp w23, w16
  beq ret_to_exit_thunk

  and x23, x23, #-0x4
  add x17, x17, x23 // Resolve entry thunk address.

  mov x4, sp
  tbz x4, #3, ret_sp_misaligned
  ldr lr, [x4], #0x8 // Pop the return address into lr.
  mov sp, x4

ret_sp_aligned:
  br x17

ret_to_exit_thunk:
  // Returning to the instruction immediately after `blr x16` (ExitToX64) in an ARM64EC
  // exit thunk; use `ret x17` to pop the matching entry from the CPU hardware RAS.
  ret x17

ret_sp_misaligned:
  // In the case of the x64 caller leaving sp only 8-byte aligned, leave the return address on the stack to keep 16-byte
  // alignment and have the callee return to an x86 ret instruction. FEX can then return to the actual caller keeping
  // the misaligned RSP.
  adrp lr, X64ReturnInstr
  ldr lr, [lr, #:lo12:X64ReturnInstr]
  br x17

.global ExitFunctionSuspendPoint
ExitFunctionSuspendPoint:
  brk #0xCAFE
  // Resume will jump back to `ExitFunctionSuspendResumePoint`

  // Direct entry-thunk dispatch for constant ARM64EC targets whose immutable entry thunk
  // was resolved at JIT compile time. Avoids reading [x9, #-4] and the blr x16 check.
  // Expects x9 = native ARM64EC target address, x10 = resolved entry thunk address.
.balign 16
.global ExitFunctionECDirect
ExitFunctionECDirect:
  ldrb w17, [x28, #0x534] // CpuStateFrame::AFPActive (verified by static_assert in Module.cpp)
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  cbz w17, 1f
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x28, #0x534] // CpuStateFrame::AFPActive = 0
1:
  strb wzr, [x16, #0x0] // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530] // CpuStateFrame::SuspendDoorbell (verified by static_assert in Module.cpp)
  mov x4, sp // Hoist sp copy across SuspendDoorbell load latency (x4 is scratch on suspend/resume)
  cbnz w17, ExitFunctionSuspendPoint

  tbz x4, #3, direct_sp_misaligned
  ldr lr, [x4], #0x8 // Pop the return address into lr.
  mov sp, x4
  br x10

direct_sp_misaligned:
  adrp lr, X64ReturnInstr
  ldr lr, [lr, #:lo12:X64ReturnInstr]
  br x10

  // Direct return to an ARM64EC exit thunk (immediately after `blr x16` / ExitToX64).
  // Reached via Dispatcher::l_ExitReturnToEC on a CallRetStack hit (or cold AFP/suspend fallback).
  // Expects x9 = ExitThunkReturnPC.
.balign 16
.global ExitFunctionECReturn
ExitFunctionECReturn:
  ldrb w17, [x28, #0x534] // CpuStateFrame::AFPActive (verified by static_assert in Module.cpp)
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  cbz w17, 1f
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x28, #0x534] // CpuStateFrame::AFPActive = 0
1:
  strb wzr, [x16, #0x0] // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530] // CpuStateFrame::SuspendDoorbell (verified by static_assert in Module.cpp)
  cbnz w17, ExitFunctionSuspendPoint
  ret x9

  // Pre-epilogue dependent load chain for ExitFunctionECFused_<Kind>.
  // Precondition: fused entry stubs are only installed when RetToEntryFastReturnEnabled != 0,
  // so no global flag load is needed. Reloads STATE from TEB->ChpeV2CpuAreaInfo->EmulatorData[0]
  // AFTER `blr x9` returns to stay safe across SwitchToFiber, and overlaps the 3 serial L1D loads
  // (TEB -> ChpeV2CpuAreaInfo -> STATE -> callret_sp) with the epilogue's stack restores.
  // Leaves sp, x29, x30, InSimulation, and CallRetStack untouched until after .seh_endepilogue
  // so SEH unwinding and CallRetStack::HandleAccessViolation remain exact.
.macro FUSED_PRE_EPILOGUE_LOADS
  ldr x15, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  mov x16, xzr
  cbz x15, 3f
  ldr x16, [x15, #0x30]   // EmulatorData[0] = CpuStateFrame* (STATE)
  ldr x10, [x15, #0x8]    // ChpeV2CpuAreaInfo->EmulatorStackBase
  cbz x16, 3f
  ldr x17, [x16, #0xb0]   // CpuStateFrame::State.callret_sp
3:
.endm

  // Inlined fast-return epilogue tail placed immediately after .seh_endproc so each fused bridge
  // falls straight through with zero unconditional branch and consumes pre-loaded x15/x16/x10/x17.
  // Keeps CallRetSP in x17 for CallRetStack::HandleAccessViolation and preserves x10 = GuestReturnRIP
  // (= x30) for Dispatcher::l_ExitReturnToEC. Non-zero x16 implies non-zero x15.
.macro FUSED_FAST_RETURN_TAIL
  ldp x11, x12, [x17]     // x11 = CallRetStack[0].GuestRIP, x12 = HostRetPC
  mov w9, #1              // Overlap immediate setup with CallRetStack load latency
  sub x11, x11, x30
  cbnz x11, fused_ret_slow
  cbz x12, fused_ret_slow

  str x16, [x16, #0xb8]   // CpuStateFrame::State.callret_use: in translated code (verified by static_assert)
  strb w9, [x15, #0x0]    // ChpeV2CpuAreaInfo->InSimulation = 1
  mov x28, x16            // STATE = CpuStateFrame*
  mov x23, sp             // StaticRegisters[REG_RSP] = guest RSP
  mov sp, x10             // sp = EmulatorStackBase
  mov x10, x30            // TMP1 = GuestReturnRIP (preserved for l_ExitReturnToEC)
  add x17, x17, #0x10     // Pop REG_CALLRET_SP
  ret x12                 // HW-RAS-matched return to l_CallReturn / l_ExitReturnToEC
.endm

.balign 16
fused_ret_slow:
  // If returning via CallRetStack miss from a zero-FPCR NoFP fused leaf bridge, clear
  // FPCR.NEP|AH and AFPActive before branching to check_target_ec (which may return to
  // a native ARM64EC exit thunk expecting clean native FPCR).
  cbz x15, 1f
  cbz x16, 1f
  ldrb w17, [x16, #0x534] // CpuStateFrame::AFPActive
  cbz w17, 1f
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x16, #0x534] // CpuStateFrame::AFPActive = 0
1:
  mov x9, x30
  b check_target_ec

  // Cold suspend/misaligned-SP exits for ExitFunctionECFusedNoFP_* bridges: clear
  // FPCR.NEP|AH and AFPActive before delegating to ExitFunctionSuspendPoint /
  // ExitFunctionSuspendResumePoint (zero overhead on the hot NoFP call path).
.balign 16
ExitFunctionNoFPSuspendPoint:
  ldrb w17, [x28, #0x534] // CpuStateFrame::AFPActive
  cbz w17, ExitFunctionSuspendPoint
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x28, #0x534] // CpuStateFrame::AFPActive = 0
  b ExitFunctionSuspendPoint

.balign 16
ExitFunctionNoFPMisaligned:
  ldrb w17, [x28, #0x534] // CpuStateFrame::AFPActive
  cbz w17, ExitFunctionSuspendResumePoint
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x28, #0x534] // CpuStateFrame::AFPActive = 0
  b ExitFunctionSuspendResumePoint

.macro FUSED_LOAD_ARGS_4
.endm
.macro FUSED_LOAD_ARGS_5
  ldr x4, [x4, #0x20]
.endm
.macro FUSED_LOAD_ARGS_6
  ldp x4, x5, [x4, #0x20]
.endm
.macro FUSED_LOAD_ARGS_7
  ldr x6, [x4, #0x30]
  ldp x4, x5, [x4, #0x20]
.endm
.macro FUSED_LOAD_ARGS_8
  ldp x6, x7, [x4, #0x30]
  ldp x4, x5, [x4, #0x20]
.endm
.macro FUSED_LOAD_ARGS_FmovS0S1
  fmov s0, s1
.endm
.macro FUSED_LOAD_ARGS_FmovS0S1_S1S2
  fmov s0, s1
  fmov s1, s2
.endm
.macro FUSED_LOAD_ARGS_FmovS0S1_S1S2_S2S3
  fmov s0, s1
  fmov s1, s2
  fmov s2, s3
.endm
.macro FUSED_LOAD_ARGS_FmovS0S2
  fmov s0, s2
.endm
.macro FUSED_LOAD_ARGS_FmovS0S2_S1S3
  fmov s0, s2
  fmov s1, s3
.endm
.macro FUSED_LOAD_ARGS_FmovS0S3
  fmov s0, s3
.endm
.macro FUSED_LOAD_ARGS_FmovD0D1
  fmov d0, d1
.endm
.macro FUSED_LOAD_ARGS_FmovD0D1_D1D2
  fmov d0, d1
  fmov d1, d2
.endm
.macro FUSED_LOAD_ARGS_FmovD0D2
  fmov d0, d2
.endm

.macro FUSED_SRET_ARGS_0
  mov x19, x0
  mov x8, x0
.endm
.macro FUSED_SRET_ARGS_1
  mov x19, x0
  mov x8, x0
  mov x0, x1
.endm
.macro FUSED_SRET_ARGS_2
  mov x19, x0
  mov x8, x0
  mov x0, x1
  mov x1, x2
.endm
.macro FUSED_SRET_ARGS_3
  mov x19, x0
  mov x8, x0
  mov x0, x1
  mov x1, x2
  mov x2, x3
.endm

  // Fused ARM64EC entry + call + fast-return bridge for verified standard integer/void `$ientry_thunk`s.
  // Eliminates the indirect jump into the DLL's `$ientry_thunk`, its GOT load of __os_arm64x_dispatch_ret,
  // the `x10` entry-thunk delta, and the global RetToEntryFastReturnEnabled load, while emitting exact
  // ARM64EC `.pdata`/`.xdata` unwind metadata matching LLVM's `$ientry_thunk` frame layout.
  // Expects x9 = native ARM64EC target address, sp = guest RSP, x28 = STATE, x18 = TEB.
.macro DEFINE_EXIT_FUNCTION_EC_FUSED Name, Arity, CopyRet
.balign 16
.global ExitFunctionECFused_\Name
ExitFunctionECFused_\Name:
  ldrb w17, [x28, #0x534] // CpuStateFrame::AFPActive
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  cbz w17, 1f
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x28, #0x534] // CpuStateFrame::AFPActive = 0
1:
  strb wzr, [x16, #0x0] // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530] // CpuStateFrame::SuspendDoorbell
  mov x4, sp
  cbnz w17, ExitFunctionSuspendPoint

  tbz x4, #3, ExitFunctionSuspendResumePoint
  ldr lr, [x4], #0x8 // Pop x64 return address into lr (x30)
  mov sp, x4

.global ExitFunctionECFused_\Name\()_Body
ExitFunctionECFused_\Name\()_Body:
.seh_proc ExitFunctionECFused_\Name\()_Body
  stp q6, q7, [sp, #-176]!
  .seh_save_any_reg_px q6, 176
  stp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  stp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  stp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  stp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  stp x29, x30, [sp, #160]
  .seh_save_fplr 160
  add x29, sp, #160
  .seh_add_fp 160
  .seh_endprologue
  FUSED_LOAD_ARGS_\Arity
  blr x9
  .if \CopyRet
  mov x8, x0
  .endif
  FUSED_PRE_EPILOGUE_LOADS
  .seh_startepilogue
  ldp x29, x30, [sp, #160]
  .seh_save_fplr 160
  ldp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  ldp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  ldp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  ldp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  ldp q6, q7, [sp], #176
  .seh_save_any_reg_px q6, 176
  .seh_endepilogue
  cbz x16, fused_ret_slow
.seh_endproc
  FUSED_FAST_RETURN_TAIL
.endm

DEFINE_EXIT_FUNCTION_EC_FUSED Void4, 4, 0
DEFINE_EXIT_FUNCTION_EC_FUSED Int4,  4, 1
DEFINE_EXIT_FUNCTION_EC_FUSED Void5, 5, 0
DEFINE_EXIT_FUNCTION_EC_FUSED Int5,  5, 1
DEFINE_EXIT_FUNCTION_EC_FUSED Void6, 6, 0
DEFINE_EXIT_FUNCTION_EC_FUSED Int6,  6, 1
DEFINE_EXIT_FUNCTION_EC_FUSED Void7, 7, 0
DEFINE_EXIT_FUNCTION_EC_FUSED Int7,  7, 1
DEFINE_EXIT_FUNCTION_EC_FUSED Void8, 8, 0
DEFINE_EXIT_FUNCTION_EC_FUSED Int8,  8, 1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovS0S1,           FmovS0S1,           0
DEFINE_EXIT_FUNCTION_EC_FUSED IntFmovS0S1,            FmovS0S1,           1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovS0S1_S1S2,      FmovS0S1_S1S2,      0
DEFINE_EXIT_FUNCTION_EC_FUSED IntFmovS0S1_S1S2,       FmovS0S1_S1S2,      1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovS0S1_S1S2_S2S3, FmovS0S1_S1S2_S2S3, 0
DEFINE_EXIT_FUNCTION_EC_FUSED IntFmovS0S1_S1S2_S2S3,  FmovS0S1_S1S2_S2S3, 1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovS0S2,           FmovS0S2,           0
DEFINE_EXIT_FUNCTION_EC_FUSED IntFmovS0S2,            FmovS0S2,           1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovS0S2_S1S3,      FmovS0S2_S1S3,      0
DEFINE_EXIT_FUNCTION_EC_FUSED IntFmovS0S2_S1S3,       FmovS0S2_S1S3,      1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovS0S3,           FmovS0S3,           0
DEFINE_EXIT_FUNCTION_EC_FUSED IntFmovS0S3,            FmovS0S3,           1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovD0D1,           FmovD0D1,           0
DEFINE_EXIT_FUNCTION_EC_FUSED IntFmovD0D1,            FmovD0D1,           1
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovD0D1_D1D2,      FmovD0D1_D1D2,      0
DEFINE_EXIT_FUNCTION_EC_FUSED VoidFmovD0D2,           FmovD0D2,           0

  // Fused ARM64EC entry + call + fast-return bridge for hidden `sret` `$ientry_thunk`s
  // (192-byte frame saving q6..q15, x19, fp/lr; moves x64 RCX/x0 -> x8 & x19, shifts 0..3
  // integer args x0..x2 <- x1..x3, restores x8 = x19 after `blr x9`).
.macro DEFINE_EXIT_FUNCTION_EC_FUSED_SRET Name, ShiftCount
.balign 16
.global ExitFunctionECFused_\Name
ExitFunctionECFused_\Name:
  ldrb w17, [x28, #0x534] // CpuStateFrame::AFPActive
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  cbz w17, 1f
  mrs x17, fpcr
  and x17, x17, #~6 // NEP + AH (preserve FIZ = MXCSR.DAZ)
  msr fpcr, x17
  strb wzr, [x28, #0x534] // CpuStateFrame::AFPActive = 0
1:
  strb wzr, [x16, #0x0] // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530] // CpuStateFrame::SuspendDoorbell
  mov x4, sp
  cbnz w17, ExitFunctionSuspendPoint

  tbz x4, #3, ExitFunctionSuspendResumePoint
  ldr lr, [x4], #0x8 // Pop x64 return address into lr (x30)
  mov sp, x4

.global ExitFunctionECFused_\Name\()_Body
ExitFunctionECFused_\Name\()_Body:
.seh_proc ExitFunctionECFused_\Name\()_Body
  stp q6, q7, [sp, #-192]!
  .seh_save_any_reg_px q6, 192
  stp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  stp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  stp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  stp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  str x19, [sp, #160]
  .seh_save_reg x19, 160
  stp x29, x30, [sp, #168]
  .seh_save_fplr 168
  add x29, sp, #168
  .seh_add_fp 168
  .seh_endprologue
  FUSED_SRET_ARGS_\ShiftCount
  blr x9
  mov x8, x19
  FUSED_PRE_EPILOGUE_LOADS
  .seh_startepilogue
  ldp x29, x30, [sp, #168]
  .seh_save_fplr 168
  ldr x19, [sp, #160]
  .seh_save_reg x19, 160
  ldp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  ldp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  ldp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  ldp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  ldp q6, q7, [sp], #192
  .seh_save_any_reg_px q6, 192
  .seh_endepilogue
  cbz x16, fused_ret_slow
.seh_endproc
  FUSED_FAST_RETURN_TAIL
.endm

DEFINE_EXIT_FUNCTION_EC_FUSED_SRET Sret0, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_SRET Sret1, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_SRET Sret2, 2
DEFINE_EXIT_FUNCTION_EC_FUSED_SRET Sret3, 3

  // Zero-FPCR, zero-QSave fused ARM64EC entry + call + fast-return bridges for verified
  // NoFP native leaves (`VerifyArm64ECNoFPLeaf`): runs with InSimulation == 0 and a minimal
  // 16-byte `.seh_proc` frame (full native SEH unwinding + cooperative suspend), skipping
  // `mrs`/`msr fpcr` and all 10 `stp`/`ldp q6..q15` (320 bytes of stack traffic).
.macro DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Name, Arity, CopyRet
.balign 16
.global ExitFunctionECFusedNoFP_\Name
ExitFunctionECFusedNoFP_\Name:
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  strb wzr, [x16, #0x0]   // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530]  // CpuStateFrame::SuspendDoorbell
  mov x4, sp
  cbnz w17, ExitFunctionNoFPSuspendPoint

  tbz x4, #3, ExitFunctionNoFPMisaligned
  ldr lr, [x4], #0x8 // Pop x64 return address into lr (x30)
  mov sp, x4

.global ExitFunctionECFusedNoFP_\Name\()_Body
ExitFunctionECFusedNoFP_\Name\()_Body:
.seh_proc ExitFunctionECFusedNoFP_\Name\()_Body
  stp x29, x30, [sp, #-16]!
  .seh_save_fplr_x 16
  mov x29, sp
  .seh_set_fp
  .seh_endprologue
  FUSED_LOAD_ARGS_\Arity
  blr x9
  .if \CopyRet
  mov x8, x0
  .endif
  FUSED_PRE_EPILOGUE_LOADS
  .seh_startepilogue
  ldp x29, x30, [sp], #16
  .seh_save_fplr_x 16
  .seh_endepilogue
  cbz x16, fused_ret_slow
.seh_endproc
  FUSED_FAST_RETURN_TAIL
.endm

DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Void4, 4, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Int4,  4, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Void5, 5, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Int5,  5, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Void6, 6, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Int6,  6, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Void7, 7, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Int7,  7, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Void8, 8, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP Int8,  8, 1

  // Zero-FPCR, zero-QSave fused ARM64EC hidden `sret` bridge (32-byte `.seh_proc` frame
  // saving only x29, x30, and x19; elides `mrs`/`msr fpcr` and all 10 `stp`/`ldp q6..q15`).
.macro DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP_SRET Name, ShiftCount
.balign 16
.global ExitFunctionECFusedNoFP_\Name
ExitFunctionECFusedNoFP_\Name:
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  strb wzr, [x16, #0x0]   // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530]  // CpuStateFrame::SuspendDoorbell
  mov x4, sp
  cbnz w17, ExitFunctionNoFPSuspendPoint

  tbz x4, #3, ExitFunctionNoFPMisaligned
  ldr lr, [x4], #0x8 // Pop x64 return address into lr (x30)
  mov sp, x4

.global ExitFunctionECFusedNoFP_\Name\()_Body
ExitFunctionECFusedNoFP_\Name\()_Body:
.seh_proc ExitFunctionECFusedNoFP_\Name\()_Body
  stp x29, x30, [sp, #-32]!
  .seh_save_fplr_x 32
  str x19, [sp, #16]
  .seh_save_reg x19, 16
  mov x29, sp
  .seh_set_fp
  .seh_endprologue
  FUSED_SRET_ARGS_\ShiftCount
  blr x9
  mov x8, x19
  FUSED_PRE_EPILOGUE_LOADS
  .seh_startepilogue
  ldr x19, [sp, #16]
  .seh_save_reg x19, 16
  ldp x29, x30, [sp], #32
  .seh_save_fplr_x 32
  .seh_endepilogue
  cbz x16, fused_ret_slow
.seh_endproc
  FUSED_FAST_RETURN_TAIL
.endm

DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP_SRET Sret0, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP_SRET Sret1, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP_SRET Sret2, 2
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFP_SRET Sret3, 3

  // Zero-FPCR (with full q6..q15 save/restore) fused ARM64EC entry + call + fast-return
  // bridges for verified NoFPCR native functions (`VerifyArm64ECNoFPCRBody` with NeedsQSave):
  // runs with InSimulation == 0 and full 176-byte `.seh_proc` q6..q15 frame, skipping the
  // costly `mrs`/`msr fpcr` pipeline flush on entry.
.macro DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Name, Arity, CopyRet
.balign 16
.global ExitFunctionECFusedNoFPCR_\Name
ExitFunctionECFusedNoFPCR_\Name:
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  strb wzr, [x16, #0x0]   // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530]  // CpuStateFrame::SuspendDoorbell
  mov x4, sp
  cbnz w17, ExitFunctionNoFPSuspendPoint

  tbz x4, #3, ExitFunctionNoFPMisaligned
  ldr lr, [x4], #0x8 // Pop x64 return address into lr (x30)
  mov sp, x4

.global ExitFunctionECFusedNoFPCR_\Name\()_Body
ExitFunctionECFusedNoFPCR_\Name\()_Body:
.seh_proc ExitFunctionECFusedNoFPCR_\Name\()_Body
  stp q6, q7, [sp, #-176]!
  .seh_save_any_reg_px q6, 176
  stp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  stp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  stp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  stp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  stp x29, x30, [sp, #160]
  .seh_save_fplr 160
  add x29, sp, #160
  .seh_add_fp 160
  .seh_endprologue
  FUSED_LOAD_ARGS_\Arity
  blr x9
  .if \CopyRet
  mov x8, x0
  .endif
  FUSED_PRE_EPILOGUE_LOADS
  .seh_startepilogue
  ldp x29, x30, [sp, #160]
  .seh_save_fplr 160
  ldp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  ldp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  ldp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  ldp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  ldp q6, q7, [sp], #176
  .seh_save_any_reg_px q6, 176
  .seh_endepilogue
  cbz x16, fused_ret_slow
.seh_endproc
  FUSED_FAST_RETURN_TAIL
.endm

DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Void4, 4, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Int4,  4, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Void5, 5, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Int5,  5, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Void6, 6, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Int6,  6, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Void7, 7, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Int7,  7, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Void8, 8, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR Int8,  8, 1

  // Zero-FPCR (with full q6..q15 save/restore) fused ARM64EC hidden `sret` bridge
  // (192-byte `.seh_proc` frame saving q6..q15, x19, x29, x30; elides `mrs`/`msr fpcr`).
.macro DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR_SRET Name, ShiftCount
.balign 16
.global ExitFunctionECFusedNoFPCR_\Name
ExitFunctionECFusedNoFPCR_\Name:
  ldr x16, [x18, #0x1788] // TEB->ChpeV2CpuAreaInfo
  strb wzr, [x16, #0x0]   // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530]  // CpuStateFrame::SuspendDoorbell
  mov x4, sp
  cbnz w17, ExitFunctionNoFPSuspendPoint

  tbz x4, #3, ExitFunctionNoFPMisaligned
  ldr lr, [x4], #0x8 // Pop x64 return address into lr (x30)
  mov sp, x4

.global ExitFunctionECFusedNoFPCR_\Name\()_Body
ExitFunctionECFusedNoFPCR_\Name\()_Body:
.seh_proc ExitFunctionECFusedNoFPCR_\Name\()_Body
  stp q6, q7, [sp, #-192]!
  .seh_save_any_reg_px q6, 192
  stp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  stp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  stp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  stp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  str x19, [sp, #160]
  .seh_save_reg x19, 160
  stp x29, x30, [sp, #168]
  .seh_save_fplr 168
  add x29, sp, #168
  .seh_add_fp 168
  .seh_endprologue
  FUSED_SRET_ARGS_\ShiftCount
  blr x9
  mov x8, x19
  FUSED_PRE_EPILOGUE_LOADS
  .seh_startepilogue
  ldp x29, x30, [sp, #168]
  .seh_save_fplr 168
  ldr x19, [sp, #160]
  .seh_save_reg x19, 160
  ldp q14, q15, [sp, #128]
  .seh_save_any_reg_p q14, 128
  ldp q12, q13, [sp, #96]
  .seh_save_any_reg_p q12, 96
  ldp q10, q11, [sp, #64]
  .seh_save_any_reg_p q10, 64
  ldp q8, q9, [sp, #32]
  .seh_save_any_reg_p q8, 32
  ldp q6, q7, [sp], #192
  .seh_save_any_reg_px q6, 192
  .seh_endepilogue
  cbz x16, fused_ret_slow
.seh_endproc
  FUSED_FAST_RETURN_TAIL
.endm

DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR_SRET Sret0, 0
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR_SRET Sret1, 1
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR_SRET Sret2, 2
DEFINE_EXIT_FUNCTION_EC_FUSED_NOFPCR_SRET Sret3, 3

  // This table will contain all of the possible SVC #x instructions that we might need.
  // We index into this table in DIRECT_SYSCALL_WRAPPER based on the syscall number we find
  // by parsing the table __arm64ec_syscall_ffs from NTDLL.
#define SYSCALL_TABLE_ENTRIES 512
.global SyscallTable
SyscallTable:
  .set SyscallId, 0
  .rept SYSCALL_TABLE_ENTRIES
    svc #SyscallId
    ret
    .set SyscallId, SyscallId + 1
  .endr
.global SyscallTableEnd
SyscallTableEnd:

  // Makes a wrapper for calling a system call directly, skipping the usual ntdll thunks
#define HASH #
#define DIRECT_SYSCALL_WRAPPER(Name, WineIdName) \
  .global Name; \
  Name:; \
    adrp x16, WineSyscallDispatcher; \
    ldr x16, [x16, HASH:lo12:WineSyscallDispatcher]; \
    cbz x16, 1f; \
    mov x9, x30; \
    adrp x8, WineIdName; \
    ldr x8, [x8, HASH:lo12:WineIdName]; \
    blr x16; \
    ret; \
  1:; \
    adrp x16, SyscallTable; \
    add x16, x16, HASH:lo12:SyscallTable; \
    adrp x17, WineIdName; \
    ldr x17, [x17, HASH:lo12:WineIdName]; \
    add x16, x16, x17, lsl HASH 3; \
    br x16

  // Allows for continuing from a full native context, as the NTDLL NtContinue export takes in an x64 context with EC and
  // the conversion to that loses the ARM64EC ABI-disallowed registers that FEX uses.
DIRECT_SYSCALL_WRAPPER("#NtContinueNative", WineNtContinueSyscallId)
DIRECT_SYSCALL_WRAPPER("#NtRaiseExceptionNative", WineNtRaiseExceptionSyscallId)

  // Both of these are wrapped as FEX needs them to setup its call checker at startup time and their NTDLL thunks could
  // already be patched by then (and because the call checker isn't installed, their patched x86 versions would be invoked
  // when called by FEX).
DIRECT_SYSCALL_WRAPPER("#NtAllocateVirtualMemoryNative", WineNtAllocateVirtualMemorySyscallId)
DIRECT_SYSCALL_WRAPPER("#NtProtectVirtualMemoryNative", WineNtProtectVirtualMemorySyscallId)

  // A replacement for the standard ARM64EC call checker that ignores any FFS patches and always redirects to a function's
  // native implementation. As the only library FEX calls into is NTDLL, this is done using a LUT generated at init time.
  // Expects the FFS address in x11, exit thunk address in x10 (unused) and it's own address in x9. Return address is in x11.
.global "CheckCall"
"CheckCall":
  adrp x9, NtDllBase
  ldr x9, [x9, #:lo12:NtDllBase]
  subs x16, x11, x9
  b.lo end
  adrp x17, NtDllRedirectionLUTSize
  ldr w17, [x17, #:lo12:NtDllRedirectionLUTSize]
  cmp x16, x17
  b.hs end
  adrp x17, NtDllRedirectionLUT
  ldr x17, [x17, #:lo12:NtDllRedirectionLUT]
  ldr w11, [x17, x16, lsl #2]
  add x11, x11, x9
end:
  ret

  // Expects target address in x0, and the SP to set in x1
.global "#JumpSetStack"
"#JumpSetStack":
  mov sp, x1
  br x0
