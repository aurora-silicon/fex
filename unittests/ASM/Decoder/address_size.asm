%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000000000051",
    "RBX": "0x0000000000000051",
    "RDX": "0x0000000000000051",
    "RSI": "0x0000000000000051",
    "RDI": "0x00000000FFFFFFF0",
    "R8":  "0x000000000FFFFFF0",
    "R9":  "0x000000000000FFF0",
    "R10": "0x0000000000000051",
    "R14": "0x0000000000000061"
  },
  "MemoryRegions": {
    "0x10000000": "0x2000",
    "0x90000000": "0x1000"
  }
}
%endif

; With the address size prefix, base + index * scale + displacement is truncated to 32 bits and zero-extended.
mov eax, 0x10000000
mov dword [rax + 0x100], 0x51
mov eax, 0x90000000
mov dword [rax], 0x61

mov r12, 0x1234567810000000
mov r13, 0x1234567810000200
mov rcx, 0x1234567800000040
mov r15, 0xFFFFFFFF
xor r9d, r9d

jmp .test
.test:

; Upper halves of the base and the index
a32 mov eax, [r12d + 0x100]
a32 mov ebx, [r13d - 0x100]
a32 mov edx, [r12d + ecx * 4]
; The sum is over 4 GB
a32 mov esi, [r15d + r12d + 0x101]
; Only an index, from REX.X and without a base: mov r10d, [r12d * 1 + 0x100]
db 0x67, 0x46, 0x8b, 0x14, 0x25
dd 0x100

; A displacement on its own gets zero-extended: mov r14d, [0x90000000]
db 0x67, 0x44, 0x8b, 0x34, 0x25
dd 0x90000000

; lea rdi, [-0x10]
db 0x67, 0x48, 0x8d, 0x3c, 0x25
dd -0x10
; lea r8, [r12d - 0x10]
a32 lea r8, [r12d - 0x10]
; lea r9w, [-0x10]
db 0x67, 0x66, 0x44, 0x8d, 0x0c, 0x25
dd -0x10

hlt
