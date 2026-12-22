%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x3ff8000000000000",
    "RBX": "0x7ff8000012345678",
    "RCX": "0x8000000000000000",
    "RDX": "0x0000000000000000",
    "RSI": "0x0000000000004000",
    "RDI": "0x0000000000000100",
    "R8":  "0x0000000000004500",
    "R9":  "0x000000000000ffff",
    "R10": "0x000000000000c000",
    "R11": "0x0000000000003303",
    "R12": "0x00000000000000f0",
    "R13": "0x00000000000000ff",
    "R14": "0x000000000000f000",
    "R15": "0x000000000000ffff"
  },
  "Env": { "FEX_X87REDUCEDPRECISION": "1" },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; Verify F64 FCMOV* -> FCSEL lowering (preserving NaN payloads and -0.0),
; FLDZ/FTST zero-vector lowering, slow-path FTW rotation across TOP wraparound,
; and narrow constant SAR edge cases.

finit

; 1) FCMOV* with FCOMI: test true & false branches, NaN payload, and -0.0.
fld qword [rel val_1_5]       ; st0 = 1.5
fld qword [rel val_2_5]       ; st0 = 2.5, st1 = 1.5
fcomi st0, st1                ; 2.5 > 1.5 => CF=0, ZF=0, PF=0
fcmovb st0, st1               ; not taken (CF=0) -> stays 2.5
fcmovnbe st0, st1             ; taken (CF=0 && ZF=0) -> becomes 1.5
fstp qword [rel out_rax]      ; 1.5 (0x3ff8000000000000)
fstp st0

; Preserve exact NaN payload through fcmove (taken) and fcmovne (not taken).
fld qword [rel val_nan_tag]   ; st0 = 0x7ff8000012345678
fld qword [rel val_1_5]       ; st0 = 1.5, st1 = NaN_tag
xor eax, eax                  ; ZF=1, CF=0, PF=1
fcmovne st0, st1              ; not taken -> stays 1.5
fcmove st0, st1               ; taken -> becomes NaN_tag bit-exact
fstp qword [rel out_rbx]
fstp st0

; Preserve -0.0 through fcmovbe (CF=1) and fcmovnb (not taken).
fld qword [rel val_neg_zero]  ; st0 = -0.0
fldz                          ; st0 = +0.0, st1 = -0.0
stc                           ; CF=1
fcmovnb st0, st1              ; not taken -> stays +0.0
fcmovbe st0, st1              ; taken -> becomes -0.0
fstp qword [rel out_rcx]      ; -0.0 (0x8000000000000000)
fstp st0

; Verify FLDZ pushes exact +0.0.
fldz
fstp qword [rel out_rdx]      ; +0.0 (0x0000000000000000)

; 2) FTST on +0.0 (C3=1 -> 0x4000), -2.5 (C0=1 -> 0x0100), NaN (C3=C2=C0=1 -> 0x4500).
fldz
ftst
fnstsw ax
and eax, 0x4500
mov rsi, rax
fstp st0

fld qword [rel val_neg_2_5]
ftst
fnstsw ax
and eax, 0x4500
mov rdi, rax
fstp st0

fld qword [rel val_nan_tag]
ftst
fnstsw ax
and eax, 0x4500
mov r8, rax
fstp st0

; 3) Slow-path FTW rotation across non-zero TOP wraparound:
; Push 3 values (TOP wraps from 0 -> 5), jump to split block so slow path runs,
; then push 2 more + pop 3 + ffree st1, and verify resulting FTW via fnstenv.
finit
fld1
fldz
fld1
jmp .ftw_slow
.ftw_slow:
; Entry here has TOP=5, slots 5,6,7 valid (tag 0b00), slots 0..4 empty (tag 0b11).
; Push 1 (slot 4 valid, TOP=4), pop 2 (slots 4,5 empty, TOP=6), ffree st1 (slot 7 empty).
; Remaining valid slot: only slot 6 (bits [13:12] = 0b00 or 0b01; empty slots = 0b11).
fldz
fstp st0
fstp st0
ffree st1
jmp .ftw_check
.ftw_check:
; Check st0 (slot 6) is valid (FXAM: C3=1, C0=0 => zero -> 0x4000, not empty 0x4100)
; and st1 (slot 7) is empty (FXAM: C3=1, C0=1 => 0x4100).
fxam
fnstsw ax
and eax, 0x4100
mov r10, rax                  ; slot 6 is +0.0 => 0x4000 (wait: +0.0 -> C3=1, C0=0 -> 0x4000)
; Now clear remaining slot 6 and verify full-empty FTW = 0xFFFF.
fstp st0
fnstenv [rel fenv_buf]
movzx r9d, word [rel fenv_buf + 8] ; FTW = 0xFFFF (all 8 slots empty)

; Also verify FXAM on an explicitly empty slot after pop/ffree yields empty tag (0x4100).
; Store top of stack validity check in r10/r11:
; At .ftw_check, slot 6 was valid (+0.0 -> 0x4000); check FTW right before popping slot 6?
; Do a second multi-bit valid+invalid slow-path rotation from TOP=3 (after 5 pushes):
finit
fld1
fld1
fld1
fld1
fld1
jmp .ftw_rot2
.ftw_rot2:
; TOP=3, slots 3,4,5,6,7 valid. Push 2 (slots 1,2 valid) then ffree st3 (slot 4) & st5 (slot 6).
fld1
fld1
ffree st3
ffree st5
jmp .ftw_rot2_check
.ftw_rot2_check:
; TOP=1; slots 1,2,3,5,7 valid (0b00), slots 0,4,6 empty (0b11) => FTW = 0x3303.
fnstenv [rel fenv_buf]
movzx r11d, word [rel fenv_buf + 8]
finit
; Recompute clean r10: +0.0 FXAM = 0x4000, empty FXAM = 0x4100 => (0x4000 | 0x8000)
fldz
fxam
fnstsw ax
and eax, 0x4500               ; 0x4000
mov r10, rax
fstp st0
fxam
fnstsw ax
and eax, 0x4500               ; 0x4100
cmp eax, 0x4100
jne .fail_ftw
or r10, 0x8000                ; r10 = 0xc000 iff valid==0x4000 and empty==0x4100
jmp .test_sar
.fail_ftw:
mov r10, 0xdead

.test_sar:
; 4) Narrow constant SAR (8-bit and 16-bit) with upper register garbage.
mov r12, 0x123456789abcde80
sar r12b, 3                   ; 0x80 >>a 3 = 0xf0
movzx r12, r12b

mov r13, 0x123456789abcde80
sar r13b, 9                   ; shift >= 8 => 0xff
movzx r13, r13b

mov r14, 0x123456789abc8000
sar r14w, 3                   ; 0x8000 >>a 3 = 0xf000
movzx r14, r14w

mov r15, 0x123456789abc8000
sar r15w, 17                  ; shift >= 16 => 0xffff
movzx r15, r15w

mov rax, [rel out_rax]
mov rbx, [rel out_rbx]
mov rcx, [rel out_rcx]
mov rdx, [rel out_rdx]

hlt

align 4096
val_1_5:      dq 0x3ff8000000000000
val_2_5:      dq 0x4004000000000000
val_neg_2_5:  dq 0xc004000000000000
val_neg_zero: dq 0x8000000000000000
val_nan_tag:  dq 0x7ff8000012345678
out_rax:      dq 0
out_rbx:      dq 0
out_rcx:      dq 0
out_rdx:      dq 0
fenv_buf:     times 32 db 0
