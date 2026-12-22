%ifdef CONFIG
{
  "RegData": {
    "RAX": "0xffffffdebd0cfdb7",
    "RDX": "0xffffffffffffffff",
    "RBX": "0xfffffffc00000011",
    "RCX": "0x7fffffda00000012",
    "RSI": "0x99999998c6336d75",
    "RDI": "0xfffffffdd0ab1f43",
    "R8":  "0x0000000000003412",
    "R9":  "0x000000000000cdab",
    "R12": "0x000000000001fb43",
    "R13": "0x000000000000edef",
    "R14": "0x1122334455667788",
    "R15": "0x0000000000000778"
  },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; Verify 64-bit DIV/IDIV (fast path + 128-by-64 Knuth qhat -= 2 branchless
; adjustment), 32/64-bit PEXT (sparse, dense, zero mask, aliasing), SSE4a
; register-form EXTRQ (MaskGenerateFromBitWidth width=0 and width=12), and
; 16-bit MOVBE store (Rev i16Bit -> rev16).

; 1. 128-by-64 unsigned DIV hitting Knuth qhat -= 2 (c1 > c2 and c1 - c2 > den)
mov rdx, 0x8000000000000000
mov rax, 0x0000000000000001
mov rbp, 0x80000001ffffffff
div rbp
mov rbx, rax
mov rcx, rdx

; 2. 128-by-64 signed IDIV (negative dividend / negative divisor, long path)
mov rdx, 0xfffffffcffffffff
mov rax, 0xedcba98765432110
mov rbp, 0xfffffffafffffff9
idiv rbp
mov rsi, rax
mov rdi, rdx

; 3. 64-bit signed IDIV fast path (sign-extended negative dividend)
mov rax, -1000000000000
cqo
mov rbp, 7
idiv rbp

; 4. 64-bit and 32-bit PEXT (including Dest==Src aliasing and zero mask)
mov r12, 0xf0e1d2c3b4a59687
mov rbp, 0x80818001ff000055
pext r12, r12, rbp

mov r13d, 0xdeadbeef
mov ebp,  0x0f0f0f0f
pext r13d, r13d, ebp

; Zero-mask PEXT with Dest==Mask aliasing (must produce 0)
mov rbp, 0
pext rbp, r12, rbp
or r13, rbp

; 5. SSE4a register-form EXTRQ (MaskGenerateFromBitWidth: width=0 and width=12)
mov r14, 0x1122334455667788
movq xmm0, r14
pxor xmm1, xmm1
extrq xmm0, xmm1
movq r14, xmm0

movq xmm2, r14
mov r15, 0x040c
movq xmm3, r15
extrq xmm2, xmm3
movq r15, xmm2

; 6. 16-bit MOVBE to memory (exercises Rev i16Bit -> rev16 with upper reg garbage)
mov rbp, 0x100000000
mov r8, 0xdeadbeef1234
movbe word [rbp], r8w
movzx r8d, word [rbp]

mov r9, 0xffffabcd
movbe word [rbp + 2], r9w
movzx r9d, word [rbp + 2]

hlt
