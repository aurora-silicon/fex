%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000044434241",
    "RBX": "0x4847464544434241",
    "RCX": "0x0000000044434241",
    "RDX": "0x4847464544434241",
    "RSI": "0x4847464544434241",
    "RDI": "0x4847464544434241",
    "RBP": "0x4847464544434241",
    "R8":  "0x4847464544434241",
    "R9":  "0x4847464544434241",
    "R10": "0xFFFFFFFFFFFE0000",
    "R11": "0x0",
    "XMM2": ["0x4847464544434241", "0x5857565554535251"]
  },
  "MemoryRegions": {
    "0x10000000": "0x2000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; These instructions ignored the FS and GS prefix in FEX.
rdfsbase r14
rdgsbase r15
mov eax, 0x10001000
wrfsbase rax
wrgsbase rax
mov rax, 0x5857565554535251
movq xmm1, rax
mov rax, 0x4847464544434241
movq mm0, rax
movq xmm0, rax
punpcklqdq xmm0, xmm1
mov eax, 0x100
; Next to where FS and GS point
mov r13d, 0x10000000

jmp .test
.test:

movd dword [fs:rax], xmm0
; movq qword [gs:rax + 0x10], xmm0 with opcode 7E, and not with D6 like the assembler
db 0x65, 0x66, 0x48, 0x0f, 0x7e, 0x40, 0x10
movd dword [fs:rax + 0x20], mm0
movq qword [fs:rax + 0x30], mm0
movntdq [fs:rax + 0x40], xmm0
movntps [gs:rax + 0x50], xmm0
movntpd [fs:rax + 0x60], xmm0
movntq [fs:rax + 0x70], mm0
movntdqa xmm2, [fs:rax + 0x40]
a32 movntdq [fs:eax + 0x80], xmm0
sgdt [fs:rax + 0x90]
sfence

mov r12d, 0x10001100
mov r11w, [r12 + 0x90]
movzx r11d, r11w
mov r10, [r12 + 0x92]
mov r9, [r12 + 0x80]
mov r8, [r12 + 0x70]
mov rbp, [r12 + 0x60]
mov rdi, [r12 + 0x50]
mov rsi, [r12 + 0x40]
mov rdx, [r12 + 0x30]
mov rcx, [r12 + 0x20]
mov rbx, [r12 + 0x10]
mov rax, [r12]

wrfsbase r14
wrgsbase r15
hlt
