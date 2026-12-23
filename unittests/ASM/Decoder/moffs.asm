%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x8877665544332211",
    "RBX": "0x8877665544332211",
    "RCX": "0x0000000044332211",
    "RDX": "0xFFFFFFFFFFFF2211",
    "RSI": "0xFFFFFFFFFFFFFF11",
    "RDI": "0x8877665544332211",
    "RBP": "0x0000000044332211",
    "R8":  "0x8877665544332211",
    "R9":  "0x0000000044332211",
    "R10": "0x0000000000002211",
    "R11": "0x0000000000000011",
    "R12": "0x8877665544332211",
    "R13": "0x0000000000000071",
    "R14": "0x0000000000000061"
  },
  "MemoryRegions": {
    "0x90000000": "0x2000",
    "0x110000000": "0x3000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; Opcodes A0 to A3 have an address in the instruction. It has 8 bytes, or 4 bytes with the address size prefix. Those get zero-extended.
; The operand size, with 66 or REX.W, doesn't change that.
rdfsbase r15
mov r8, 0x110000000
mov r9d, 0x90000000
mov rax, 0x8877665544332211
mov [r8], rax
mov [r9], rax
mov dword [r8 + 0x2f00], 0x71
mov dword [r9 + 0x1000], 0x61

jmp .test
.test:

; mov rax, [0x110000000]
mov rax, -1
db 0x48, 0xa1
dq 0x110000000
mov rbx, rax
; mov eax, [0x110000000]
mov rax, -1
db 0xa1
dq 0x110000000
mov rcx, rax
; mov ax, [0x110000000]
mov rax, -1
db 0x66, 0xa1
dq 0x110000000
mov rdx, rax
; mov al, [0x110000000]
mov rax, -1
db 0xa0
dq 0x110000000
mov rsi, rax

; mov eax, [0x90000000] with 4 bytes
mov rax, -1
db 0x67, 0xa1
dd 0x90000000
mov rbp, rax
; mov rax, [0x90000000] with 4 bytes
mov rax, -1
db 0x67, 0x48, 0xa1
dd 0x90000000
mov rdi, rax

; Stores of all sizes, with 8 bytes and with 4
db 0x48, 0xa3
dq 0x110000100
db 0xa3
dq 0x110000110
db 0x67, 0x66, 0xa3
dd 0x90000120
db 0x67, 0xa2
dd 0x90000130
db 0x67, 0x48, 0xa3
dd 0x90000140

; A segment base is added after zero-extending
mov r12, 0x110003000
wrfsbase r12
; mov eax, fs:[-0x100]
db 0x64, 0xa1
dq -0x100
mov r13, rax
mov r12, 0x1000
wrfsbase r12
; mov eax, fs:[0x90000000]
db 0x64, 0x67, 0xa1
dd 0x90000000
mov r14, rax
wrfsbase r15

mov r12, [r9 + 0x140]
mov r11, [r9 + 0x130]
mov r10, [r9 + 0x120]
mov r9, [r8 + 0x110]
mov r8, [r8 + 0x100]
mov rax, rbx
hlt
