%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "XMM0": ["0x4847464544434241", "0x5857565554535251", "0x0", "0x0"],
    "XMM1": ["0x4847464544434241", "0x5857565554535251", "0x6867666564636261", "0x7877767574737271"],
    "XMM5": ["0x4847464544434241", "0x5857565554535251", "0x0", "0x0"],
    "XMM6": ["0x5857565554535251", "0x4847464544434241", "0x0", "0x0"],
    "RAX": "0x4847464544434241",
    "RBX": "0x4847464544434241"
  },
  "MemoryRegions": {
    "0x10000000": "0x4000"
  }
}
%endif

; ModRM.mod = 0 and SIB.base = 101 with VEX.B is an address without a base register, like it is with REX.B.
; See sib_no_base.asm
mov r14, 0x10000000
mov rax, 0x4847464544434241
mov [r14], rax
mov rax, 0x5857565554535251
mov [r14 + 8], rax
mov rax, 0x6867666564636261
mov [r14 + 16], rax
mov rax, 0x7877767574737271
mov [r14 + 24], rax

; What gets used if R13 is added. All zeros there, and mapped.
mov r13, 0x1000

; Indexes for the gathers
mov rax, 0x0000000100000000
mov [r14 + 0x100], rax
mov rax, 0x0000000300000002
mov [r14 + 0x108], rax
mov qword [r14 + 0x110], 1
mov qword [r14 + 0x118], 0
vmovdqu xmm12, [r14 + 0x100]
vmovdqu xmm4, [r14 + 0x110]

jmp .test
.test:

; vmovdqu xmm0, [0x10000000]
db 0xc4, 0xc1, 0x7a, 0x6f, 0x04, 0x25
dd 0x10000000
; vmovdqu ymm1, [0x10000000]
db 0xc4, 0xc1, 0x7e, 0x6f, 0x0c, 0x25
dd 0x10000000
; vmovdqu [0x10000200], xmm0
db 0xc4, 0xc1, 0x7a, 0x7f, 0x04, 0x25
dd 0x10000200

; vpgatherdd xmm5, [xmm12 * 4 + 0x10000000], xmm2
vpcmpeqd xmm2, xmm2, xmm2
db 0xc4, 0x82, 0x69, 0x90, 0x2c, 0xa5
dd 0x10000000
; vpgatherqq xmm6, [xmm4 * 8 + 0x10000000], xmm2. An index of 100 isn't special with a vector.
vpcmpeqd xmm2, xmm2, xmm2
db 0xc4, 0xc2, 0xe9, 0x91, 0x34, 0xe5
dd 0x10000000

; rorx rax, [0x10000000], 0
db 0xc4, 0xc3, 0xfb, 0xf0, 0x04, 0x25
dd 0x10000000
db 0

mov rbx, [r14 + 0x200]
hlt
