%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x4847464544434241",
    "RBX": "0x5857565554535251",
    "RSI": "0x0000000000000018",
    "RDI": "0x0000000010000108",
    "RDX": "0x0000000000000020",
    "RCX": "0x0000000010000118",
    "RBP": "0x5857565554535251",
    "R8":  "0x0000000000000024",
    "R9":  "0x0000000054535251"
  },
  "MemoryRegions": {
    "0x10000000": "0x2000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; MOVS reads from DS:RSI, and a segment prefix replaces DS. FEX also added the segment base to RSI.
rdfsbase r14
mov ebx, 0x10000000
mov rax, 0x4847464544434241
mov [rbx + 0x1010], rax
mov rax, 0x5857565554535251
mov [rbx + 0x1018], rax
mov [rbx + 0x1020], rax
mov eax, 0x10001000
wrfsbase rax
cld

jmp .test
.test:

mov esi, 0x10
mov edi, 0x10000100
fs movsq
mov r10, rsi
mov r11, rdi

mov edi, 0x10000110
mov ecx, 1
fs rep movsq
mov rdx, rsi
mov r12, rdi

mov rsi, 0x1234567800000020
mov rdi, 0x1234567810000120
a32 fs movsd
mov r8, rsi

mov r9d, [rbx + 0x120]
mov rbp, [rbx + 0x110]
mov rax, [rbx + 0x100]
mov rbx, rbp
mov rcx, r12
mov rsi, r10
mov rdi, r11
wrfsbase r14
hlt
