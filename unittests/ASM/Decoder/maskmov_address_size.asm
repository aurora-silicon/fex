%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x4847464544434241",
    "RBX": "0x4847464544434241",
    "RCX": "0x4847464544434241",
    "RDX": "0x4847464544434241",
    "RSI": "0x4847464544434241"
  },
  "MemoryRegions": {
    "0x10000000": "0x2000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; MASKMOVQ and MASKMOVDQU write to DS:RDI. With the address size prefix, that is EDI. FEX used all of RDI.
rdfsbase r14
mov eax, 0x10001000
wrfsbase rax
mov rax, 0x4847464544434241
movq xmm0, rax
movq mm0, rax
pcmpeqb xmm1, xmm1
pcmpeqb mm1, mm1

jmp .test
.test:

mov rdi, 0x10000000
maskmovdqu xmm0, xmm1
mov rdi, 0x1234567810000020
a32 maskmovdqu xmm0, xmm1
mov rdi, 0x1234567810000040
a32 maskmovq mm0, mm1
mov rdi, 0x1234567800000060
a32 fs maskmovdqu xmm0, xmm1
mov rdi, 0x80
fs maskmovq mm0, mm1

mov r8d, 0x10000000
mov rax, [r8]
mov rbx, [r8 + 0x20]
mov rcx, [r8 + 0x40]
mov rdx, [r8 + 0x1060]
mov rsi, [r8 + 0x1080]
wrfsbase r14
hlt
