%ifdef CONFIG
{
  "MemoryRegions": {
    "0x100000000": "8192"
  },
  "RegData": {
    "RAX": "0x0",
    "RBX": "0xffffffffffffff80",
    "RCX": "0x00000000ffffff80",
    "RDX": "0x112233445566ff80",
    "RSI": "0xffffffffffff8001",
    "RDI": "0xffffffff80000001"
  }
}
%endif

; Verify LoadMem + Sbfe -> LoadMemSigned (ldrsb/ldrsh/ldrsw and unscaled
; ldursb/ldursh/ldursw) correctness across widths, positive/negative values,
; and negative/unaligned/large/scaled addressing modes, plus multi-use
; (non-fold) and intervening-store correctness checks.

xor r15, r15 ; error accumulator (must remain 0)

mov r10, 0x100000100 ; base pointer inside mapped 8 KiB region

; Populate distinct non-overlapping test slots:
mov dword [r10 - 8],  0x80000001 ; neg i32
mov dword [r10 - 4],  0x7ffffffe ; pos i32
mov word  [r10 - 12], 0x8001     ; neg i16
mov word  [r10 - 10], 0x7ffe     ; pos i16
mov byte  [r10 - 14], 0x80       ; neg i8 (-128)
mov byte  [r10 - 13], 0x7f       ; pos i8 (+127)

mov byte  [r10 + 0],  0x80       ; neg i8
mov byte  [r10 + 1],  0x7f       ; pos i8
mov word  [r10 + 4],  0x8001     ; neg i16 aligned
mov word  [r10 + 6],  0x7ffe     ; pos i16 aligned
mov word  [r10 + 9],  0xfe01     ; neg i16 unaligned (+9)
mov dword [r10 + 16], 0x80000001 ; neg i32 aligned
mov dword [r10 + 20], 0x7ffffffe ; pos i32 aligned
mov dword [r10 + 27], 0xfedcba98 ; neg i32 unaligned (+27)
mov dword [r10 + 0x1000], 0x87654321 ; neg i32 large scaled disp (+4096)

; 1. 8->16 (movsx r16, byte [mem]): preserves upper 48 bits, sign-extends bit 7 to 15..8
mov rdx, 0x1122334455667788
movsx dx, byte [r10]
mov r11, 0x112233445566ff80
cmp rdx, r11
je .ok1
or r15, 1
.ok1:

mov r8, 0x1122334455667788
movsx r8w, byte [r10 + 1]
mov r11, 0x112233445566007f
cmp r8, r11
je .ok2
or r15, 2
.ok2:

; 2. 8->32 (movsx r32, byte [mem]): sign-extends to 32-bit, zeroes upper 32 bits
mov rcx, 0xdeadbeefcafebabe
movsx ecx, byte [r10]
mov r11, 0x00000000ffffff80
cmp rcx, r11
je .ok3
or r15, 4
.ok3:

mov r8, 0xdeadbeefcafebabe
movsx r8d, byte [r10 - 14] ; negative disp (ldursb w)
cmp r8, r11
je .ok4
or r15, 8
.ok4:

mov r8, 0xdeadbeefcafebabe
movsx r8d, byte [r10 - 13] ; negative disp positive byte
cmp r8, 0x7f
je .ok5
or r15, 16
.ok5:

; 3. 8->64 (movsx r64, byte [mem])
mov rbx, 0x123456789abcdef0
movsx rbx, byte [r10]
mov r11, 0xffffffffffffff80
cmp rbx, r11
je .ok6
or r15, 32
.ok6:

movsx r8, byte [r10 - 14] ; negative disp (ldursb x)
cmp r8, r11
je .ok7
or r15, 64
.ok7:

; 4. 16->32 and 16->64 (aligned, negative disp, unaligned disp, scaled reg index)
mov r8, 0xdeadbeefcafebabe
movsx r8d, word [r10 + 4]
mov r11, 0x00000000ffff8001
cmp r8, r11
je .ok8
or r15, 128
.ok8:

movsx rsi, word [r10 + 4]
mov r11, 0xffffffffffff8001
cmp rsi, r11
je .ok9
or r15, 256
.ok9:

movsx r8, word [r10 - 12] ; negative disp (ldursh x)
cmp r8, r11
je .ok10
or r15, 512
.ok10:

movsx r8, word [r10 + 9] ; unaligned disp (ldursh x)
mov r11, 0xfffffffffffffe01
cmp r8, r11
je .ok11
or r15, 1024
.ok11:

mov r9, 2
movsx r8, word [r10 + r9*2] ; scaled index [r10 + 4] (ldrsh x, [x, x, sxtx #1])
mov r11, 0xffffffffffff8001
cmp r8, r11
je .ok12
or r15, 2048
.ok12:

movsx r8d, word [r10 + 6] ; positive i16 -> i32
cmp r8, 0x7ffe
je .ok13
or r15, 4096
.ok13:

; 5. 32->64 (movsxd r64, dword [mem]): aligned, neg disp, unaligned disp, large scaled disp, scaled reg index
movsxd rdi, dword [r10 + 16]
mov r11, 0xffffffff80000001
cmp rdi, r11
je .ok14
or r15, 8192
.ok14:

movsxd r8, dword [r10 - 8] ; negative disp (ldursw x)
cmp r8, r11
je .ok15
or r15, 16384
.ok15:

movsxd r8, dword [r10 - 4] ; negative disp positive i32
mov r11, 0x7ffffffe
cmp r8, r11
je .ok16
or r15, 32768
.ok16:

movsxd r8, dword [r10 + 27] ; unaligned disp (ldursw x)
mov r11, 0xfffffffffedcba98
cmp r8, r11
je .ok17
or r15, 65536
.ok17:

movsxd r8, dword [r10 + 0x1000] ; large scaled disp (+4096)
mov r11, 0xffffffff87654321
cmp r8, r11
je .ok18
or r15, 131072
.ok18:

mov r9, 4
movsxd r8, dword [r10 + r9*4] ; scaled index [r10 + 16] (ldrsw x, [x, x, sxtx #2])
mov r11, 0xffffffff80000001
cmp r8, r11
je .ok19
or r15, 262144
.ok19:

; 6. Multi-use load (non-fold case): both zero-extended 32-bit value and sign-extended 64-bit value must match
mov r8d, dword [r10 + 16]
movsxd r9, r8d
mov r11, 0x0000000080000001
cmp r8, r11
je .ok20
or r15, 524288
.ok20:
mov r11, 0xffffffff80000001
cmp r9, r11
je .ok21
or r15, 1048576
.ok21:

; 7. Intervening store to the same address between load and sign-extension:
; ensures the sign-extended result always observes the pre-store value.
mov dword [r10 + 64], 0x80001234
mov r8d, dword [r10 + 64]
mov dword [r10 + 64], 0x00005678
movsxd r9, r8d
xor r8d, r8d
mov r11, 0xffffffff80001234
cmp r9, r11
je .ok22
or r15, 2097152
.ok22:

; Verify final architectural registers (RBX, RCX, RDX, RSI, RDI) stay intact
mov rax, r15
hlt
