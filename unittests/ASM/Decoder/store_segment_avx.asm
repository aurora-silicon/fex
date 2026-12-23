%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000044434241",
    "RBX": "0x4847464544434241",
    "RCX": "0x4847464544434241",
    "RDX": "0x4847464544434241",
    "RSI": "0x6867666564636261",
    "RDI": "0x4847464544434241",
    "XMM2": ["0x4847464544434241", "0x5857565554535251", "0x0", "0x0"],
    "XMM3": ["0x4847464544434241", "0x5857565554535251", "0x6867666564636261", "0x7877767574737271"],
    "XMM4": ["0x0000006100000041", "0x0000005100000041", "0x0", "0x0"],
    "XMM5": ["0x4847464544434241", "0x6867666564636261", "0x0", "0x0"]
  },
  "MemoryRegions": {
    "0x10000000": "0x3000"
  },
  "HostFeatures": ["AVX", "FSGSBASE"]
}
%endif

; These AVX instructions ignored the FS and GS prefix in FEX. Also see store_segment.asm.
rdfsbase r14
rdgsbase r15
mov eax, 0x10001000
wrfsbase rax
wrgsbase rax
vmovdqu ymm0, [rel .data]
mov eax, 0x100
vpxor xmm6, xmm6, xmm6

jmp .test
.test:

vmovd dword [fs:rax], xmm0
; vmovq qword [gs:rax + 0x10], xmm0 with opcode 7E, and not with D6 like the assembler
db 0x65, 0xc4, 0xe1, 0xf9, 0x7e, 0x40, 0x10
vmovntdq [fs:rax + 0x20], xmm0
vmovntdq [fs:rax + 0x40], ymm0
vmovntps [gs:rax + 0x60], xmm0
vmovntdqa xmm2, [fs:rax + 0x40]
vmovntdqa ymm3, [gs:rax + 0x40]
; The bytes next to each other: [0x40], [0x50], [0x40] and [0x48] have other values
vpcmpeqd xmm7, xmm7, xmm7
vmovdqu xmm1, [rel .index32]
vpgatherdd xmm4, [fs:rax + xmm1 * 4 + 0x40], xmm7
vpcmpeqd xmm7, xmm7, xmm7
vmovdqu xmm1, [rel .index64]
vpgatherqq xmm5, [gs:rax + xmm1 * 8 + 0x40], xmm7
vpand xmm4, xmm4, [rel .mask]
sfence

mov r12d, 0x10001100
mov rdi, [r12 + 0x60]
mov rsi, [r12 + 0x50]
mov rdx, [r12 + 0x40]
mov rcx, [r12 + 0x20]
mov rbx, [r12 + 0x10]
mov rax, [r12]

wrfsbase r14
wrgsbase r15
hlt

align 32
.data:
dq 0x4847464544434241, 0x5857565554535251, 0x6867666564636261, 0x7877767574737271
.index32:
dd 0, 4, 0, 2
.index64:
dq 0, 2
.mask:
dd 0xff, 0xff, 0xff, 0xff
