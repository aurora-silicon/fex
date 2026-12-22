%ifdef CONFIG
{
  "MemoryRegions": {
    "0x100000000": "0x40000"
  },
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify Addressing single-base anchor tiers (256B SIMM9, 4 KiB page-aligned
; unsigned-scaled, 4 KiB page-boundary negative SIMM9, LRCPC2 TSO RMW/multi-access,
; and BaseGPR mutation invalidation) end-to-end on ARM64 execution.

xor r15, r15 ; error mask (must stay 0)

; -------------------------------------------------------------------
; 1. Tier 2: Large negative stack frame sharing anchor rbp - 0x3000
; -------------------------------------------------------------------
mov rbp, 0x100020000

mov rax, 0x1122334455667788
mov rcx, 0x99aabbccddeeff00
mov rdx, 0x0123456789abcdef
mov r8,  0xfedcba9876543210

mov qword [rbp - 0x2500], rax
mov qword [rbp - 0x2508], rcx
mov qword [rbp - 0x2510], rdx
mov qword [rbp - 0x2800], r8
mov dword [rbp - 0x2ff8], 0xdeadbeef
mov byte  [rbp - 0x2fff], 0x5a

mov r9,  qword [rbp - 0x2500]
mov r10, qword [rbp - 0x2508]
mov r11, qword [rbp - 0x2510]
mov r12, qword [rbp - 0x2800]
mov r13d, dword [rbp - 0x2ff8]
movzx r14d, byte [rbp - 0x2fff]

cmp r9, rax
je .ok1
or r15, (1 << 0)
.ok1:
cmp r10, rcx
je .ok2
or r15, (1 << 1)
.ok2:
cmp r11, rdx
je .ok3
or r15, (1 << 2)
.ok3:
cmp r12, r8
je .ok4
or r15, (1 << 3)
.ok4:
cmp r13d, 0xdeadbeef
je .ok5
or r15, (1 << 4)
.ok5:
cmp r14d, 0x5a
je .ok6
or r15, (1 << 5)
.ok6:

; -------------------------------------------------------------------
; 2. Tier 2: Large positive offsets > 64 KiB sharing anchor rbx + 0x12000
;    (including 128-bit XMM aligned access)
; -------------------------------------------------------------------
mov rbx, 0x100000000

mov qword [rbx + 0x12340], rax
mov qword [rbx + 0x12348], rcx
mov qword [rbx + 0x12800], rdx
movq xmm0, rax
movq xmm1, rcx
punpcklqdq xmm0, xmm1
movdqa [rbx + 0x12ff0], xmm0

mov r9,  qword [rbx + 0x12340]
mov r10, qword [rbx + 0x12348]
mov r11, qword [rbx + 0x12800]
movdqa xmm2, [rbx + 0x12ff0]
movq r12, xmm2
psrldq xmm2, 8
movq r13, xmm2

cmp r9, rax
je .ok7
or r15, (1 << 6)
.ok7:
cmp r10, rcx
je .ok8
or r15, (1 << 7)
.ok8:
cmp r11, rdx
je .ok9
or r15, (1 << 8)
.ok9:
cmp r12, rax
je .ok10
or r15, (1 << 9)
.ok10:
cmp r13, rcx
je .ok11
or r15, (1 << 10)
.ok11:

; -------------------------------------------------------------------
; 3. Tier 1 + Tier 2 sharing the exact same 4 KiB anchor (rbx + 0x14000)
; -------------------------------------------------------------------
mov qword [rbx + 0x14008], rax
mov qword [rbx + 0x14400], rcx
mov r9,  qword [rbx + 0x14008]
mov r10, qword [rbx + 0x14400]
cmp r9, rax
je .ok12
or r15, (1 << 11)
.ok12:
cmp r10, rcx
je .ok13
or r15, (1 << 12)
.ok13:

; -------------------------------------------------------------------
; 4. Tier 3: Unaligned offsets straddling a 4 KiB boundary ([-256, -1] & [+0, +255])
; -------------------------------------------------------------------
mov qword [rbp - 0x100c], rax
mov qword [rbp - 0x0ffc], rcx
mov qword [rbx + 0x1ff4], rdx
mov qword [rbx + 0x2004], r8

mov r9,  qword [rbp - 0x100c]
mov r10, qword [rbp - 0x0ffc]
mov r11, qword [rbx + 0x1ff4]
mov r12, qword [rbx + 0x2004]

cmp r9, rax
je .ok14
or r15, (1 << 13)
.ok14:
cmp r10, rcx
je .ok15
or r15, (1 << 14)
.ok15:
cmp r11, rdx
je .ok16
or r15, (1 << 15)
.ok16:
cmp r12, r8
je .ok17
or r15, (1 << 16)
.ok17:

; -------------------------------------------------------------------
; 5. RMW accesses (exercises LRCPC2 TSO anchor reuse when TSO is enabled)
; -------------------------------------------------------------------
mov rsi, 0x100008000
mov qword [rsi + 0x128], 100
add qword [rsi + 0x128], 23
add qword [rbp - 0x180], 0
mov qword [rbp - 0x180], 50
add qword [rbp - 0x180], 7
mov qword [rbp - 0x1008], 0x300
add qword [rbp - 0x1008], 0x45

mov r9,  qword [rsi + 0x128]
mov r10, qword [rbp - 0x180]
mov r11, qword [rbp - 0x1008]

cmp r9, 123
je .ok18
or r15, (1 << 17)
.ok18:
cmp r10, 57
je .ok19
or r15, (1 << 18)
.ok19:
cmp r11, 0x345
je .ok20
or r15, (1 << 19)
.ok20:

; -------------------------------------------------------------------
; 6. BaseGPR mutation invalidates cached 4 KiB page anchor
; -------------------------------------------------------------------
mov r9, qword [rbx + 0x12340]
add rbx, 8
mov r10, qword [rbx + 0x12340] ; must read original [0x100012348] == rcx!
cmp r9, rax
je .ok21
or r15, (1 << 20)
.ok21:
cmp r10, rcx
je .ok22
or r15, (1 << 21)
.ok22:

mov rax, r15
hlt
