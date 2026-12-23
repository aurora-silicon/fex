%ifdef CONFIG
{
  "RegData": {
    "RBX": "0x0000000044444444",
    "RCX": "0x0000000022222222",
    "RDX": "0x3333333344444444",
    "RSI": "0x1111111122222222",
    "RDI": "0x1111111122224444",
    "RBP": "0x3333333344442222",
    "R9":  "0x0000000044444444",
    "R10": "0x0000000022222222",
    "R11": "0x1111111122222222",
    "R12": "0x1111111122222222",
    "R13": "0x1111111122222222",
    "R14": "0x1111111122222222",
    "R15": "0x1111111122222222",
    "RSP": "0x1111111122222222"
  }
}
%endif

; Opcode 90 is a NOP with every prefix but REX.B: Then it is an exchange of RAX with R8.
%macro set 0
mov rax, 0x1111111122222222
mov r8, 0x3333333344444444
%endmacro

set
jmp .test
.test:

; xchg r8d, eax. This zero-extends both.
db 0x41, 0x90
mov rbx, rax
mov rcx, r8
; xchg r8, rax
set
db 0x49, 0x90
mov rdx, rax
mov rsi, r8
; xchg r8w, ax
set
db 0x66, 0x41, 0x90
mov rdi, rax
mov rbp, r8
; Not a PAUSE
set
db 0xf3, 0x41, 0x90
mov r9, rax
mov r10, r8

; These don't zero-extend RAX
set
db 0x90
mov r11, rax
db 0x40, 0x90
mov r12, rax
db 0x48, 0x90
db 0x4e, 0x90 ; REX.W, REX.R and REX.X
mov r13, rax
db 0x66, 0x90
db 0xf3, 0x90
mov r14, rax
; REX.B isn't next to the opcode, so it does nothing
db 0x41, 0x66, 0x90
db 0x49, 0xf3, 0x90
mov r15, rax
db 0x49, 0x40, 0x90
mov rsp, rax

hlt
