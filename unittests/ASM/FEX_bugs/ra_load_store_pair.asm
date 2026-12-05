%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x5555666677778888",
    "RBX": "0x13579bdf2468ace0",
    "RCX": "0x0",
    "RDX": "0x0",
    "RBP": "0xfeedface11223344",
    "R10": "0x12345678",
    "R11": "0x9abcdef0",
    "R12": "0xa1b2c3d4e5f60718",
    "R13": "0xa1b2c3d4e5f60718",
    "R14": "0x0f0e0d0c0b0a0908",
    "XMM2": ["0x0011223344556677", "0x8899aabbccddeeff"],
    "XMM3": ["0xfedcba9876543210", "0x0123456789abcdef"],
    "XMM4": ["0x0011223344556677", "0x0"],
    "XMM5": ["0xfedcba9876543210", "0x0"],
    "XMM6": ["0x44556677", "0x0"],
    "XMM7": ["0x76543210", "0x0"]
  }
}
%endif

; Verify post-RA intra-instruction LoadMem/StoreMem pairing (e.g. fnstenv's
; adjacent 32-bit zero/value stores into stp) and correctness of cross-instruction
; adjacent 32/64-bit GPR and 32/64/128-bit FPR loads/stores, boundary offsets,
; zero stores, and register aliasing cases.

mov r15, 0xe0000800

; 1. 64-bit GPR basic 0/+8, negative -16/-8, and crossing-zero -8/0 sequences
mov rax, 0x1111222233334444
mov rbx, 0x5555666677778888
mov [r15], rax
mov [r15 + 8], rbx
mov rcx, [r15]
mov rdx, [r15 + 8]

mov [r15 - 16], rdx
mov [r15 - 8], rcx
mov rsi, [r15 - 16]
mov rdi, [r15 - 8]

mov r8, [r15 - 8]
mov r9, [r15]
xor rcx, r8
xor rdx, rsi
xor rdi, r9
or rcx, rdi

; 2. 64-bit max in-range offset (+504/+512) and out-of-range (+512/+520)
mov rax, 0x0102030405060708
mov rbx, 0x090a0b0c0d0e0f10
mov [r15 + 504], rax
mov [r15 + 512], rbx
mov [r15 + 520], rax
mov r8, [r15 + 504]
mov r9, [r15 + 512]
mov r10, [r15 + 512]
mov r11, [r15 + 520]
xor r8, r11
xor r9, r10
or rcx, r8
or rcx, r9

; 3. Unaligned 64-bit immediate offsets (+0x104/+0x10c)
mov [r15 + 0x104], rax
mov [r15 + 0x10c], rbx
mov r8, [r15 + 0x104]
mov r9, [r15 + 0x10c]
xor r8, rax
xor r9, rbx
or rcx, r8
or rcx, r9

; 4. 64-bit zero stores and Value == Base (r15)
mov [r15 + 0x20], rax
mov [r15 + 0x28], rbx
mov qword [r15 + 0x20], 0
mov qword [r15 + 0x28], 0
mov r8, [r15 + 0x20]
mov r9, [r15 + 0x28]
or rcx, r8
or rcx, r9

mov [r15 + 0x30], rbx
mov qword [r15 + 0x30], 0
mov [r15 + 0x38], rax
mov r8, [r15 + 0x30]
mov r9, [r15 + 0x38]
xor r9, rax
or rcx, r8
or rcx, r9

mov [r15 + 0x40], r15
mov [r15 + 0x48], rbx
mov r8, [r15 + 0x40]
mov r9, [r15 + 0x48]
xor r8, r15
xor r9, rbx
or rcx, r8
or rcx, r9

; 5. 32-bit GPR adjacent accesses: min (-256/-252), max (+252/+256),
;    out-of-range (+256/+260), zero-extension, and zero stores
mov r8, 0xdeadbeef12345678
mov r9, 0xcafebabe9abcdef0
mov [r15 - 256], r8d
mov [r15 - 252], r9d
mov [r15 + 252], r8d
mov [r15 + 256], r9d
mov [r15 + 260], r8d

mov r10, -1
mov r11, -1
mov r10d, [r15 - 256]
mov r11d, [r15 - 252]

mov rsi, -1
mov rdi, -1
mov esi, [r15 + 252]
mov edi, [r15 + 256]
xor rsi, r10
xor rdi, r11
or rcx, rsi
or rcx, rdi

mov esi, [r15 + 256]
mov edi, [r15 + 260]
xor esi, r11d
xor edi, r10d
or rcx, rsi
or rcx, rdi

mov [r15 + 0x58], r8d
mov [r15 + 0x5c], r9d
mov dword [r15 + 0x58], 0
mov dword [r15 + 0x5c], 0
mov rsi, -1
mov rdi, -1
mov esi, [r15 + 0x58]
mov edi, [r15 + 0x5c]
or rcx, rsi
or rcx, rdi

; 6. Aliasing hazards:
; 6a. Overwritten load to same guest register
mov rax, [r15]
mov rax, [r15 + 8]

; 6b. Dst1 == Base pointer chase (must NOT read [old_base + 8])
lea r8, [r15 + 0xc0]
mov r9, 0xbad0bad0bad0bad0
mov [r15 + 0xa0], r8
mov [r15 + 0xa8], r9
mov r8, 0x0f0e0d0c0b0a0908
mov r9, 0xa1b2c3d4e5f60718
mov [r15 + 0xc0], r8
mov [r15 + 0xc8], r9
lea r12, [r15 + 0xa0]
mov r12, [r12]
mov r13, [r12 + 8]

; 6c. Dst2 == Base (must leave both r14 and r12 exact)
mov r14, [r12]
mov r12, [r12 + 8]

; 6d. Descending offsets (must preserve exact values without swapping)
mov rsi, 0xfeedface11223344
mov rdi, 0x13579bdf2468ace0
mov [r15 + 0xb8], rsi
mov [r15 + 0xb0], rdi
mov rbp, [r15 + 0xb8]
mov rbx, [r15 + 0xb0]

; 7. FPR 128-bit, 64-bit, and 32-bit consecutive stores & loads
lea r8, [rel .vec_data]
movups xmm0, [r8]
movups xmm1, [r8 + 16]

movups [r15 + 0x60], xmm0
movups [r15 + 0x70], xmm1
movups xmm2, [r15 + 0x60]
movups xmm3, [r15 + 0x70]

movups xmm4, xmm0
movups xmm5, xmm1
movsd qword [r15 + 0x80], xmm2
movsd qword [r15 + 0x88], xmm3
movsd xmm4, [r15 + 0x80]
movsd xmm5, [r15 + 0x88]

movups xmm6, xmm0
movups xmm7, xmm1
movss dword [r15 + 0x90], xmm2
movss dword [r15 + 0x94], xmm3
movss xmm6, [r15 + 0x90]
movss xmm7, [r15 + 0x94]

; 8. Intra-instruction stp pairing via fnstenv (stores 4 consecutive dwords at
;    +12, +16, +20, +24 within one guest instruction, merged into two stps)
mov r8d, 0xdeadbeef
mov [r15 + 0xd0], r8d
mov [r15 + 0xd4], r8d
mov [r15 + 0xd8], r8d
mov [r15 + 0xdc], r8d
mov [r15 + 0xe0], r8d
mov [r15 + 0xe4], r8d
mov [r15 + 0xe8], r8d
mov [r15 + 0xec], r8d

fninit
fnstenv [r15 + 0xd0]

; Verify FCW (0x037f), FSW (0x0000), FTW (0xffff) low 16 bits
mov esi, [r15 + 0xd0]
and esi, 0xffff
xor esi, 0x037f
or rcx, rsi

mov esi, [r15 + 0xd4]
and esi, 0xffff
or rcx, rsi

mov esi, [r15 + 0xd8]
and esi, 0xffff
xor esi, 0xffff
or rcx, rsi

; Verify FIP and selector/data fields (+12, +16, +20, +24) written by paired stps
mov esi, [r15 + 0xdc]
mov edi, [r15 + 0xe0]
or rcx, rsi
or rcx, rdi

mov esi, [r15 + 0xe4]
mov edi, [r15 + 0xe8]
or rcx, rsi
or rcx, rdi

; Verify trailing guard sentinel (+28) was untouched
mov esi, [r15 + 0xec]
xor esi, 0xdeadbeef
or rcx, rsi

hlt

align 16
.vec_data:
dq 0x0011223344556677, 0x8899aabbccddeeff
dq 0xfedcba9876543210, 0x0123456789abcdef
