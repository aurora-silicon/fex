%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000012345678",
    "RBX": "0xFFFFFFFFFFFFFFF0",
    "RCX": "0x0000000000030020",
    "RDX": "0x00000000000C0020",
    "RSI": "0x00000000000C0020",
    "RDI": "0x0000000000000220",
    "RSP": "0x00000000FFFFFFF0",
    "R8":  "0x0000000000002020",
    "R9":  "0x0000000000001010",
    "R10": "0x0000000000001020",
    "R11": "0x0000000000050010",
    "R14": "0x0000000000050020",
    "R15": "0x0000000000031020"
  }
}
%endif

; With ModRM.mod = 0, SIB.base = 101 means that there is no base register, only a 32-bit displacement.
; The CPU doesn't look at REX.B for that, so it isn't R13 either. FEX used R13.
; The assembler never encodes it like this, but some code generators and obfuscators do.
mov r13, 0x1000
mov rbp, 0x50000
mov r12, 0x30000
mov ecx, 0x100

; Break the block, so that the registers aren't constants
jmp .test
.test:

; lea rax, [0x12345678] with REX.B
db 0x49, 0x8d, 0x04, 0x25
dd 0x12345678
; lea rbx, [-0x10] with REX.B, and a scale that nothing uses
db 0x49, 0x8d, 0x1c, 0x65
dd -0x10
; lea rsp, [-0x10] with REX.B and the address size prefix
db 0x67, 0x49, 0x8d, 0x24, 0x25
dd -0x10
; lea rdi, [rcx * 2 + 0x20] with REX.B
db 0x49, 0x8d, 0x3c, 0x4d
dd 0x20
; lea r8, [r13 * 2 + 0x20] with REX.B. R13 is a normal index.
db 0x4f, 0x8d, 0x04, 0x6d
dd 0x20

; Index 100 only means that there is no index without REX.X
; lea rcx, [r12 + 0x20] with REX.B
db 0x4b, 0x8d, 0x0c, 0x25
dd 0x20
; lea rdx, [r12 * 4 + 0x20], without and with REX.B
db 0x4a, 0x8d, 0x14, 0xa5
dd 0x20
db 0x4b, 0x8d, 0x34, 0xa5
dd 0x20

; With another ModRM.mod, SIB.base = 101 is RBP or R13
; lea r9, [r13 + 0x10]
db 0x4d, 0x8d, 0x4c, 0x25, 0x10
; lea r10, [r13 + 0x20]
db 0x4d, 0x8d, 0x94, 0x25
dd 0x20
; lea r11, [rbp + 0x10]
db 0x4c, 0x8d, 0x5c, 0x25, 0x10
; lea r14, [rbp + 0x20]
db 0x4c, 0x8d, 0xb4, 0x25
dd 0x20
; lea r15, [r13 + r12 + 0x20]
db 0x4f, 0x8d, 0xbc, 0x25
dd 0x20

hlt
