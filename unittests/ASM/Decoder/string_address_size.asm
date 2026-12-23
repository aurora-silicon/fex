%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x4847464544434241",
    "RBX": "0x4847464544434241",
    "RCX": "0x4847464544434241",
    "RDX": "0x4141414141414141",
    "RSI": "0x4141414141414141",
    "RDI": "0x0000000000004141",
    "RBP": "0x0000000000000000",
    "R8":  "0x0000000010000108",
    "R9":  "0x0000000010000008",
    "R10": "0x0000000010000148",
    "R11": "0x0000000010000210",
    "R12": "0x00000000100001FF",
    "R13": "0x0000000010001008",
    "R14": "0x4847464544434241"
  },
  "MemoryRegions": {
    "0x10000000": "0x3000"
  }
}
%endif

; With the address size prefix, MOVS and STOS use ESI, EDI and ECX, and zero-extend what they write to them.
; FEX raised an invalid instruction.
mov rax, 0x4847464544434241
mov ebx, 0x10000000
mov [rbx], rax
mov [rbx + 0x1000], rax
mov dword [rbx + 0x208], 0
cld

jmp .test
.test:

mov rsi, 0x1234567810000000
mov rdi, 0x1234567810000100
a32 movsq
mov r8, rdi
mov r9, rsi
mov rdi, 0x1234567810000140
a32 stosq
mov r10, rdi

mov rsi, 0x1234567810000000
mov rdi, 0x1234567810000180
mov rcx, 0x1234567800000008
a32 rep movsb
mov rbp, rcx

mov rdi, 0x1234567810000200
mov rcx, 0x1234567800000010
a32 rep stosb
or rbp, rcx
mov r11, rdi

; Backwards
std
mov rdi, 0x1234567810000301
mov rcx, 0x1234567800000002
a32 rep stosb
or rbp, rcx
mov r12, rdi
sub r12, 0x100
mov rsi, 0x1234567810001000
mov rdi, 0x1234567810000240
a32 movsq
lea r13, [rsi + 0x10]
cld

mov r14, [rbx + 0x240]
mov rdi, [rbx + 0x300]
mov rsi, [rbx + 0x208]
mov rdx, [rbx + 0x200]
mov rcx, [rbx + 0x180]
mov rax, [rbx + 0x140]
mov rbx, [rbx + 0x100]
hlt
