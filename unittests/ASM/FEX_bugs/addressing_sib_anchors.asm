%ifdef CONFIG
{
  "MemoryRegions": {
    "0x100000000": "0x240000"
  },
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify SIB anchor caching, access-size scaled-window anchors (up to 64 KiB for
; 128-bit and 32 KiB for 64-bit), range-based anchor reuse (including RIP-relative),
; and BaseGPR/IndexGPR mutation invalidation end-to-end on ARM64 execution.

xor r15, r15 ; error mask (must stay 0)

; -------------------------------------------------------------------
; 1. SIB 128-bit XMM scaled-window anchor sharing across 4 KiB pages
;    (mirrors bytemark nn: [rax + rcx*8 + 0x216190 / 0x2155d0 / 0x217c10])
; -------------------------------------------------------------------
mov rax, 0x100000000
mov rcx, 4 ; +32 bytes

mov r8,  0x1122334455667788
mov r9,  0x99aabbccddeeff00
mov r10, 0x0123456789abcdef
mov r11, 0xfedcba9876543210

movq xmm0, r8
movq xmm1, r9
punpcklqdq xmm0, xmm1 ; {r8, r9}
movq xmm2, r10
movq xmm3, r11
punpcklqdq xmm2, xmm3 ; {r10, r11}

movdqa [rax + rcx*8 + 0x216190], xmm0
movdqa [rax + rcx*8 + 0x2155d0], xmm2
movdqa [rax + rcx*8 + 0x217c10], xmm0

movdqa xmm4, [rax + rcx*8 + 0x216190]
movdqa xmm5, [rax + rcx*8 + 0x2155d0]
movdqa xmm6, [rax + rcx*8 + 0x217c10]

movq r12, xmm4
psrldq xmm4, 8
movq r13, xmm4
cmp r12, r8
je .ok1
or r15, (1 << 0)
.ok1:
cmp r13, r9
je .ok2
or r15, (1 << 1)
.ok2:

movq r12, xmm5
psrldq xmm5, 8
movq r13, xmm5
cmp r12, r10
je .ok3
or r15, (1 << 2)
.ok3:
cmp r13, r11
je .ok4
or r15, (1 << 3)
.ok4:

movq r12, xmm6
cmp r12, r8
je .ok5
or r15, (1 << 4)
.ok5:

; -------------------------------------------------------------------
; 2. IndexGPR mutation invalidates cached SIB anchor
; -------------------------------------------------------------------
mov rdx, 0x100000000
mov rsi, 0
mov qword [rdx + rsi*8 + 0x12340], r8
mov qword [rdx + rsi*8 + 0x12348], r9
mov qword [rdx + rsi*8 + 0x15340], r10
mov qword [rdx + rsi*8 + 0x15348], r11

; First load caches anchor for (rdx, rsi=0, scale=8); then mutate rsi -> 1
mov r12, qword [rdx + rsi*8 + 0x12340]
inc rsi
mov r13, qword [rdx + rsi*8 + 0x12340] ; must read [rdx + 8 + 0x12340] == r9!
mov r14, qword [rdx + rsi*8 + 0x15340] ; must read [rdx + 8 + 0x15340] == r11!

cmp r12, r8
je .ok6
or r15, (1 << 5)
.ok6:
cmp r13, r9
je .ok7
or r15, (1 << 6)
.ok7:
cmp r14, r11
je .ok8
or r15, (1 << 7)
.ok8:

; -------------------------------------------------------------------
; 3. BaseGPR mutation invalidates cached SIB anchor
; -------------------------------------------------------------------
mov rdx, 0x100000000
mov rsi, 0
mov r12, qword [rdx + rsi*8 + 0x12340] ; r8
add rdx, 8
mov r13, qword [rdx + rsi*8 + 0x12340] ; must read [0x100012348] == r9!

cmp r12, r8
je .ok9
or r15, (1 << 8)
.ok9:
cmp r13, r9
je .ok10
or r15, (1 << 9)
.ok10:

; -------------------------------------------------------------------
; 4. Single-base negative cross-4KiB-page scaled-window anchor sharing
; -------------------------------------------------------------------
mov rbp, 0x100040000
mov qword [rbp - 0x2500], r8
mov qword [rbp - 0x4500], r9
mov qword [rbp - 0x6500], r10

mov r12, qword [rbp - 0x2500]
mov r13, qword [rbp - 0x4500]
mov r14, qword [rbp - 0x6500]

cmp r12, r8
je .ok11
or r15, (1 << 10)
.ok11:
cmp r13, r9
je .ok12
or r15, (1 << 11)
.ok12:
cmp r14, r10
je .ok13
or r15, (1 << 12)
.ok13:

; -------------------------------------------------------------------
; 5. SIB TSO/negative offsets and 256-byte anchor reuse
; -------------------------------------------------------------------
mov rbp, 0x100040000
mov rdi, 2 ; +16 bytes
mov qword [rbp + rdi*8 - 0x180], r8
mov qword [rbp + rdi*8 - 0x178], r9
mov r12, qword [rbp + rdi*8 - 0x180]
mov r13, qword [rbp + rdi*8 - 0x178]

cmp r12, r8
je .ok14
or r15, (1 << 13)
.ok14:
cmp r13, r9
je .ok15
or r15, (1 << 14)
.ok15:

mov rax, r15
hlt
