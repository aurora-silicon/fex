%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000000000071",
    "RBX": "0x0000000000000082",
    "R8":  "0x0000000000000071",
    "R9":  "0x0000000000000082",
    "R10": "0x1111111111115011",
    "R11": "0x2222222222222251",
    "R12": "0x1111111111115211",
    "R13": "0x2222222222222253",
    "R14": "0x0000000000000071",
    "R15": "0x0000000000000082"
  }
}
%endif

; Without a REX prefix, the byte registers 4 to 7 are AH, CH, DH and BH. With any REX prefix, also an empty one, they are SPL, BPL, SIL and DIL.
; A REX prefix that isn't next to the opcode does nothing, so then they are AH, CH, DH and BH again.
%macro set 0
mov eax, 0x7100 ; AH
mov esp, 0x82   ; SPL
%endmacro

set
jmp .test
.test:

; ModRM.reg: mov bl, ah or mov bl, spl
xor ebx, ebx
db 0x88, 0xe3
mov r8, rbx
xor ebx, ebx
db 0x40, 0x88, 0xe3
mov r9, rbx

; ModRM.rm of another opcode map: movzx ebx, ah or movzx ebx, spl
db 0x0f, 0xb6, 0xdc
mov r14, rbx
db 0x40, 0x0f, 0xb6, 0xdc
mov r15, rbx

; The register in the opcode: mov ch, 0x50 or mov bpl, 0x51
mov rcx, 0x1111111111111111
mov rbp, 0x2222222222222222
db 0xb5, 0x50
db 0x40, 0xb5, 0x51
mov r10, rcx
mov r11, rbp

; ModRM.rm of a group: add ch, 2 or add bpl, 2
db 0x80, 0xc5, 2
db 0x40, 0x80, 0xc5, 2
mov r12, rcx
mov r13, rbp

; An ignored REX prefix: movzx ebx, ah
xor ebx, ebx
db 0x40, 0x3e, 0x0f, 0xb6, 0xdc
mov rdx, rbx
db 0x40, 0x0f, 0xb6, 0xdc

mov rax, rdx
hlt
