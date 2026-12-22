%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000137f00020002",
    "RBX": "0x0000000000000000",
    "RCX": "0x0000000201020201",
    "RDX": "0x000000000000037f"
  },
  "Env": { "FEX_X87REDUCEDPRECISION": "1" }
}
%endif

; Verify x87 control word updates under X87ReducedPrecision (F64) mode:
; 1. With MXCSR.FTZ = 0, FLDCW/FLDENV with x87 bit 12 (Infinity Control) set
;    must NOT leak into FPCR.FZ (denormal 0x00000001 + 0x00000001 == 0x00000002).
; 2. With MXCSR.FTZ = 1, FLDCW/FLDENV/FNINIT/FNSAVE/FRSTOR must NOT clobber
;    FPCR.FZ back to 0 (denormal 0x00000001 + 0x00000001 stays flushed to 0).
; 3. Rounding control (RC bits 11:10) still takes effect cleanly.

mov r15, 0xe0000000
mov dword [r15 + 0x00], 0x00000001  ; smallest positive float32 denormal (2^-149)
mov dword [r15 + 0x04], 0x3fa00000  ; +1.25f
mov dword [r15 + 0x08], 0xbfa00000  ; -1.25f
mov dword [r15 + 0x0c], 0x00001f80  ; MXCSR: FTZ=0, RC=00, all masked
mov dword [r15 + 0x10], 0x00009f80  ; MXCSR: FTZ=1, RC=00, all masked

xor eax, eax
xor ebx, ebx
xor ecx, ecx
xor edx, edx

; --- Test 1: MXCSR.FTZ = 0 + FLDCW 0x137F / FLDENV 0x137F (IC bit 12 = 1) ---
ldmxcsr [r15 + 0x0c]

; 1a. FLDCW 0x137F (IC=1, RC=00 nearest)
mov word [r15 + 0x20], 0x137f
fldcw [r15 + 0x20]
fnstcw [r15 + 0x22]
movzx rax, word [r15 + 0x22]
shl rax, 32

; Denormal addss must produce 0x00000002 (unpatched leaks bit 12 -> FTZ -> 0)
movss xmm0, [r15 + 0x00]
addss xmm0, xmm0
movd r8d, xmm0
or rax, r8

; Rounding mode check (RC=00 nearest): +1.25 -> 1
fld dword [r15 + 0x04]
fistp dword [r15 + 0x24]
movzx rcx, byte [r15 + 0x24]

; 1b. FLDENV with FCW = 0x137F (IC=1, RC=00 nearest)
fnstenv [r15 + 0x100]
mov word [r15 + 0x100], 0x137f
fldenv [r15 + 0x100]

; Denormal addss must produce 0x00000002 (unpatched leaks bit 12 -> FTZ -> 0)
movss xmm0, [r15 + 0x00]
addss xmm0, xmm0
movd r8d, xmm0
shl r8, 16
or rax, r8

; --- Test 2: MXCSR.FTZ = 1 + FLDCW / FLDENV / FNINIT / FNSAVE / FRSTOR ---
ldmxcsr [r15 + 0x10]

; 2a. FLDCW 0x0B7F (IC=0, RC=10 round up / +inf)
mov word [r15 + 0x20], 0x0b7f
fldcw [r15 + 0x20]
movss xmm0, [r15 + 0x00]
addss xmm0, xmm0
movd r8d, xmm0
or rbx, r8

; RC=10 (+inf): +1.25 -> 2
fld dword [r15 + 0x04]
fistp dword [r15 + 0x24]
movzx r8, byte [r15 + 0x24]
shl r8, 8
or rcx, r8

; 2b. FLDENV with FCW = 0x077F (IC=0, RC=01 round down / -inf)
fnstenv [r15 + 0x100]
mov word [r15 + 0x100], 0x077f
fldenv [r15 + 0x100]
movss xmm0, [r15 + 0x00]
addss xmm0, xmm0
movd r8d, xmm0
shl r8, 8
or rbx, r8

; RC=01 (-inf): -1.25 -> -2 (negated -> 2)
fld dword [r15 + 0x08]
fistp dword [r15 + 0x24]
mov r8d, dword [r15 + 0x24]
neg r8d
and r8, 0xff
shl r8, 16
or rcx, r8

; 2c. FNINIT (resets FCW to 0x037F, RC=00 nearest)
fninit
fnstcw [r15 + 0x22]
movzx rdx, word [r15 + 0x22]
movss xmm0, [r15 + 0x00]
addss xmm0, xmm0
movd r8d, xmm0
shl r8, 16
or rbx, r8

; RC=00 (nearest): +1.25 -> 1
fld dword [r15 + 0x04]
fistp dword [r15 + 0x24]
movzx r8, byte [r15 + 0x24]
shl r8, 24
or rcx, r8

; 2d. FNSAVE (saves state and re-initializes x87)
fnsave [r15 + 0x200]
movss xmm0, [r15 + 0x00]
addss xmm0, xmm0
movd r8d, xmm0
shl r8, 24
or rbx, r8

; 2e. FRSTOR with FCW = 0x0B7F (IC=0, RC=10 round up / +inf)
mov word [r15 + 0x200], 0x0b7f
frstor [r15 + 0x200]
movss xmm0, [r15 + 0x00]
addss xmm0, xmm0
movd r8d, xmm0
shl r8, 32
or rbx, r8

; RC=10 (+inf): +1.25 -> 2
fld dword [r15 + 0x04]
fistp dword [r15 + 0x24]
movzx r8, byte [r15 + 0x24]
shl r8, 32
or rcx, r8

hlt
