%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000000000001",
    "RBX": "0x0000000000005600",
    "RCX": "0x000000007ffffff0",
    "RDX": "0x0000000080000001",
    "R8":  "0xfffffffffffffeee",
    "R9":  "0x4000000000000000",
    "R10": "0xbff9000000000000",
    "R11": "0xfff0000000000000",
    "R12": "0x7ff0000000000000",
    "R13": "0x7ff8000000000001"
  },
  "Env": { "FEX_X87REDUCEDPRECISION" : "1" },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; Verify AtomicConstantFoldPass (lock and/sub/add/or/xor with constants and 0),
; AtomicFetchNeg in-place Dst CASAL loop, and reduced-precision F64 FXTRACT.

lea rdi, [rel mem_b]
mov byte [rdi], 0xAB
lock and byte [rdi], 0xFF
lock and byte [rdi], 1
movzx eax, byte [rdi]          ; RAX = 0x1

lea rdi, [rel mem_w]
mov word [rdi], 0x5678
lock and word [rdi], 0xFFFF
lock sub word [rdi], 0x78
lock add word [rdi], 0
movzx ebx, word [rdi]          ; RBX = 0x5600

lea rdi, [rel mem_d]
mov dword [rdi], 0x80000000
lock and dword [rdi], 0xFFFFFFFF
lock sub dword [rdi], 0x10
lock or dword [rdi], 0
lock xor dword [rdi], 0
mov ecx, dword [rdi]           ; RCX = 0x7ffffff0

lea rdi, [rel mem_q]
mov qword [rdi], 0x2
lock sub qword [rdi], -2147483647 ; 2 - (-0x7fffffff) = 0x80000001
mov rdx, qword [rdi]           ; RDX = 0x80000001

; AtomicFetchNeg across widths, ending with 64-bit value 0x112 -> -0x112 = 0xfffffffffffffeee
lea rdi, [rel mem_neg]
mov qword [rdi], 0x112
lock neg qword [rdi]
mov r8, qword [rdi]            ; R8 = 0xfffffffffffffeee

; Also exercise 8/16/32-bit lock neg round-trip (double neg = identity)
lock neg byte [rdi]
lock neg byte [rdi]
lock neg word [rdi]
lock neg word [rdi]
lock neg dword [rdi]
lock neg dword [rdi]

; Reduced-precision F64 FXTRACT: -6.25, -0.0, +Inf, QNaN
finit
fld qword [rel val_norm]
fxtract
fstp qword [rel out_sig]
fstp qword [rel out_exp]
mov r9,  [rel out_exp]         ; 2.0 (0x4000000000000000)
mov r10, [rel out_sig]         ; -1.5625 (0xbff9000000000000)

fld qword [rel val_negzero]
fxtract
fstp qword [rel out_sig]
fstp qword [rel out_exp]
mov r11, [rel out_exp]         ; -Inf (0xfff0000000000000)

fld qword [rel val_posinf]
fxtract
fstp qword [rel out_sig]
fstp qword [rel out_exp]
mov r12, [rel out_exp]         ; +Inf (0x7ff0000000000000)

fld qword [rel val_qnan]
fxtract
fstp qword [rel out_sig]
fstp qword [rel out_exp]
mov r13, [rel out_exp]         ; QNaN (0x7ff8000000000001)

hlt

align 64
mem_b:       dq 0
mem_w:       dq 0
mem_d:       dq 0
mem_q:       dq 0
mem_neg:     dq 0
val_norm:    dq 0xc019000000000000
val_negzero: dq 0x8000000000000000
val_posinf:  dq 0x7ff0000000000000
val_qnan:    dq 0x7ff8000000000001
out_exp:     dq 0
out_sig:     dq 0
