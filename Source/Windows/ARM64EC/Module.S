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
  // Until that store, another thread can empty the stack and give the memory of the block back. So only what is there now counts, see
  // ContextImpl::GiveBackOldCodeBuffers.
  ldp x11, x12, [x17]
  sub x11, x11, x9
  cbnz x11, check_target_ec
  cbz x12, check_target_ec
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
  // The block that came here has set callret_use to CALLRET_LEFT, but was still running then.
  mov w17, #4 // CPUState::CALLRET_OUTSIDE (verified by static_assert in Module.cpp)
  str x17, [x28, #0xb8] // CpuStateFrame::State.callret_use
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
  // The block that came here has set callret_use to CALLRET_LEFT, but was still running then.
  mov w17, #4 // CPUState::CALLRET_OUTSIDE (verified by static_assert in Module.cpp)
  str x17, [x28, #0xb8] // CpuStateFrame::State.callret_use
  strb wzr, [x16, #0x0] // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530] // CpuStateFrame::SuspendDoorbell (verified by static_assert in Module.cpp)
  cbnz w17, ExitFunctionSuspendPoint

  mov x4, sp
  tbz x4, #3, direct_sp_misaligned
  ldr lr, [x4], #0x8 // Pop the return address into lr.
  mov sp, x4
  br x10

direct_sp_misaligned:
  adrp lr, X64ReturnInstr
  ldr lr, [lr, #:lo12:X64ReturnInstr]
  br x10

  // Direct return to an ARM64EC exit thunk (immediately after `blr x16` / ExitToX64).
  // Reached via Dispatcher::l_ExitReturnToEC on a CallRetStack hit.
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
  // The block that came here has set callret_use to CALLRET_LEFT, but was still running then.
  mov w17, #4 // CPUState::CALLRET_OUTSIDE (verified by static_assert in Module.cpp)
  str x17, [x28, #0xb8] // CpuStateFrame::State.callret_use
  strb wzr, [x16, #0x0] // ChpeV2CpuAreaInfo->InSimulation = 0
  ldr w17, [x28, #0x530] // CpuStateFrame::SuspendDoorbell (verified by static_assert in Module.cpp)
  cbnz w17, ExitFunctionSuspendPoint
  ret x9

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
