%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify IR folding for inverted bitwise ops (bic/orn/eon, including shifted
; variants), complement-shift combine (extr), and bitfield extracts (ubfx/sbfx)
; across 32-bit and 64-bit widths, dirty upper-32-bit zeroing, boundary shift
; amounts, live-register preservation, and non-foldable negative cases.

xor r15, r15 ; error bitmask accumulator (must remain 0)

; 1. 32-bit AND-NOT (bic): dirty upper bits must zero
mov rax, 0xdeadbeef0f0f0f0f
mov rbx, 0xcafebabeff00ff00
not eax
and eax, ebx
test r14, r14
mov r10, 0xf000f000
cmp rax, r10
je .ok1
or r15, 1
.ok1:

; 2. 64-bit AND-NOT (bic)
mov rax, 0x0f0f0f0f00ff00ff
mov rbx, 0xffffffff12345678
not rax
and rax, rbx
test r14, r14
mov r10, 0xf0f0f0f012005600
cmp rax, r10
je .ok2
or r15, 2
.ok2:

; 3. 32-bit OR-NOT (orn) with dirty upper bits
mov rax, 0xdeadbeeff0f0f0f0
mov rbx, 0xcafebabe00ff00ff
not eax
or eax, ebx
test r14, r14
mov r10, 0x0fff0fff
cmp rax, r10
je .ok3
or r15, 4
.ok3:

; 4. 64-bit OR-NOT (orn)
mov rax, 0xf0f0f0f0ff00ff00
mov rbx, 0x0000ffff000000ff
not rax
or rax, rbx
test r14, r14
mov r10, 0x0f0fffff00ff00ff
cmp rax, r10
je .ok4
or r15, 8
.ok4:

; 5. 32-bit ROR + NOT + OR (orn ..., ror #5)
; ror32(0x12345678, 5) = (0x12345678 >> 5) | (0x12345678 << 27) = 0x0091a2b3 | 0xc0000000 = 0xc091a2b3
; ~0xc091a2b3 = 0x3f6e5d4c; 0x3f6e5d4c | 0x80000001 = 0xbf6e5d4d
mov rax, 0xdeadbeef12345678
mov rbx, 0xcafebabe80000001
ror eax, 5
not eax
or eax, ebx
test r14, r14
mov r10, 0xbf6e5d4d
cmp rax, r10
je .ok5
or r15, 16
.ok5:

; 6. 64-bit ROR + NOT + OR (orn ..., ror #16)
; ror64(0x0123456789abcdef, 16) = 0xcdef0123456789ab
; ~0xcdef0123456789ab = 0x3210fedcba987654; | 0x00000000000000ff = 0x3210fedcba9876ff
mov rax, 0x0123456789abcdef
mov rbx, 0x00000000000000ff
ror rax, 16
not rax
or rax, rbx
test r14, r14
mov r10, 0x3210fedcba9876ff
cmp rax, r10
je .ok6
or r15, 32
.ok6:

; 7. 32-bit XOR-NOT (eon)
mov rax, 0xdeadbeef12345678
mov rbx, 0xcafebabea5a5a5a5
not eax
xor eax, ebx
test r14, r14
mov r10, 0x486e0c22
cmp rax, r10
je .ok7
or r15, 64
.ok7:

; 8. 64-bit XOR-NOT (eon)
mov rax, 0x1122334455667788
mov rbx, 0xff00ff00ff00ff00
not rax
xor rax, rbx
test r14, r14
mov r10, 0x11dd33bb55997777
cmp rax, r10
je .ok8
or r15, 128
.ok8:

; 9. 32-bit SHL + NOT + XOR (eon ..., lsl #7)
; shl32(0x01234567, 7) = 0x91a2b380; ~0x91a2b380 = 0x6e5d4c7f; ^ 0x0f0f0f0f = 0x61524370
mov rax, 0xdeadbeef01234567
mov rbx, 0xcafebabe0f0f0f0f
shl eax, 7
not eax
xor eax, ebx
test r14, r14
mov r10, 0x61524370
cmp rax, r10
je .ok9
or r15, 256
.ok9:

; 10. 64-bit SHR + NOT + XOR (eon ..., lsr #8)
; shr64(0x1122334455667788, 8) = 0x0011223344556677; ~ = 0xffeeddccbbaa9988; ^ 0x00ff00ff00ff00ff = 0xff11dd33bb559977
mov rax, 0x1122334455667788
mov rbx, 0x00ff00ff00ff00ff
shr rax, 8
not rax
xor rax, rbx
test r14, r14
mov r10, 0xff11dd33bb559977
cmp rax, r10
je .ok10
or r15, 512
.ok10:

; 11. 32-bit SAR + NOT + XOR (eon ..., asr #4)
; sar32(0x80000010, 4) = 0xf8000001; ~ = 0x07fffffe; ^ 0x12345678 = 0x15cba986
mov rax, 0xdeadbeef80000010
mov rbx, 0xcafebabe12345678
sar eax, 4
not eax
xor eax, ebx
test r14, r14
mov r10, 0x15cba986
cmp rax, r10
je .ok11
or r15, 1024
.ok11:

; 12. 32-bit NOT + SHL + XOR (MUST NOT fold as eon ..., lsl! (~x << 5) ^ y != ~(x << 5) ^ y)
; not32(0x00000001) = 0xfffffffe; << 5 = 0xffffffc0; ^ 0x00000000 = 0xffffffc0
; (wrong fold ~(1 << 5) ^ 0 would produce 0xffffffdf!)
mov rax, 0xdeadbeef00000001
xor ebx, ebx
not eax
shl eax, 5
xor eax, ebx
test r14, r14
mov r10, 0xffffffc0
cmp rax, r10
je .ok12
or r15, 2048
.ok12:

; 13. 32-bit UBFX via SHL + SHR (dirty upper bits zeroed)
; (0x12345678 << 8) >>u 24 = 0x34
mov rax, 0xdeadbeef12345678
shl eax, 8
shr eax, 24
test r14, r14
cmp rax, 0x34
je .ok13
or r15, 4096
.ok13:

; 14. 64-bit UBFX via SHL + SHR (s1 == s2 == 32 -> zero-extend low 32 bits)
mov rax, 0xdeadbeef87654321
shl rax, 32
shr rax, 32
test r14, r14
mov r10, 0x87654321
cmp rax, r10
je .ok14
or r15, 8192
.ok14:

; 15. 32-bit SBFX via SHL + SAR (negative sign extension, upper 32 bits zeroed!)
; (0x12348078 << 16) >>s 24 = 0xffffff80 (zero-extended to 0x00000000ffffff80)
mov rax, 0xdeadbeef12348078
shl eax, 16
sar eax, 24
test r14, r14
mov r10, 0xffffff80
cmp rax, r10
je .ok15
or r15, 16384
.ok15:

; 16. 64-bit SBFX via SHL + SAR (negative sign extension to full 64 bits!)
; (0x0000000080000000 << 24) >>s 56 -> bit 39..32 is 0x00; test bit 31:
; (0x1122338055667788 << 24) >>s 56 = 0xffffffffffffff80
mov rax, 0x1122338055667788
shl rax, 24
sar rax, 56
test r14, r14
mov r10, 0xffffffffffffff80
cmp rax, r10
je .ok16
or r15, 32768
.ok16:

; 17. 32-bit UBFX via SHR + AND
mov rax, 0xdeadbeef12345678
shr eax, 8
and eax, 0xff
test r14, r14
cmp rax, 0x56
je .ok17
or r15, 65536
.ok17:

; 18. 64-bit UBFX via SHR + AND with mask wider than remaining bits (clamped width)
mov rax, 0xab123456789abcde
shr rax, 56
and rax, 0xffff
test r14, r14
cmp rax, 0xab
je .ok18
or r15, 131072
.ok18:

; 19. 32-bit UBFX via AND + SHR
mov rax, 0xdeadbeef12345678
and eax, 0xff00
shr eax, 8
test r14, r14
cmp rax, 0x56
je .ok19
or r15, 262144
.ok19:

; 20. 64-bit UBFX via AND + SHR where low bits < lsb are set in mask
mov rax, 0x123456789abcdef0
and rax, 0x00ffffff
shr rax, 8
test r14, r14
cmp rax, 0xbcde
je .ok20
or r15, 524288
.ok20:

; 21. 32-bit EXTR via SHL + SHR + OR (killed scratch reg rcx)
; (0x12345678 << 8) | (0x9abcdef0 >>u 24) = 0x3456789a
mov rax, 0xdeadbeef12345678
mov rcx, 0xcafebabe9abcdef0
shl eax, 8
shr ecx, 24
or eax, ecx
xor ecx, ecx
test r14, r14
mov r10, 0x3456789a
cmp rax, r10
je .ok21
or r15, 1048576
.ok21:

; 22. 64-bit EXTR via SHL + SHR + XOR (killed scratch reg rcx)
; (0x0123456789abcdef << 16) ^ (0xfedcba9876543210 >>u 48) = 0x456789abcdef0000 ^ 0x000000000000fedc = 0x456789abcdeffedc
mov rax, 0x0123456789abcdef
mov rcx, 0xfedcba9876543210
shl rax, 16
shr rcx, 48
xor rax, rcx
mov ecx, 0
test r14, r14
mov r10, 0x456789abcdeffedc
cmp rax, r10
je .ok22
or r15, 2097152
.ok22:

; 23. 32-bit EXTR via SHL + SHR + ADD (killed scratch reg rcx)
; (0x12345678 << 12) + (0x9abcdef0 >>u 20) = 0x45678000 + 0x000009ab = 0x456789ab
mov rax, 0xdeadbeef12345678
mov rcx, 0xcafebabe9abcdef0
shl eax, 12
shr ecx, 20
add eax, ecx
mov ecx, edx
test r14, r14
mov r10, 0x456789ab
cmp rax, r10
je .ok23
or r15, 4194304
.ok23:

; 24. Negative guard: SHL + SHR with s1 > s2 (must preserve low zeros, NOT ubfx!)
; (0x12345678 << 16) >>u 8 = 0x00567800
mov rax, 0xdeadbeef12345678
shl eax, 16
shr eax, 8
test r14, r14
mov r10, 0x00567800
cmp rax, r10
je .ok24
or r15, 8388608
.ok24:

; 25. Negative guard: EXTR with SAR instead of SHR (sign extension overlaps upper bits!)
; (0x00000000 << 8) | (0x80000000 >>s 24) = 0xffffff80 (NOT extr = 0x00000080!)
xor eax, eax
mov rcx, 0x80000000
shl eax, 8
sar ecx, 24
or eax, ecx
xor ecx, ecx
test r14, r14
mov r10, 0xffffff80
cmp rax, r10
je .ok25
or r15, 16777216
.ok25:

; 26. Negative guard: live second reg in SHL+SHR+OR must preserve shifted ecx!
mov rax, 0x12345678
mov rcx, 0x9abcdef0
shl eax, 8
shr ecx, 24
or eax, ecx
test r14, r14
mov r10, 0x3456789a
cmp rax, r10
je .ok26a
or r15, 33554432
.ok26a:
cmp rcx, 0x9a
je .ok26b
or r15, 67108864
.ok26b:

; 27. Negative guard: mismatched width NOT32 + AND64 (upper 32 bits of rax are zeroed by not eax!)
mov rax, 0x1111111100000000
mov rbx, 0xffffffffffffffff
not eax
and rax, rbx
test r14, r14
mov r10, 0x00000000ffffffff
cmp rax, r10
je .ok27
or r15, 134217728
.ok27:

; 28. Negative guard: mismatched width SHL32 + SHR64 (upper 32 bits zeroed by shl eax!)
mov rax, 0xffffffff12345678
shl eax, 8
shr rax, 16
test r14, r14
mov r10, 0x00003456
cmp rax, r10
je .ok28
or r15, 268435456
.ok28:

; 29. Negative guard: live flags from AND must remain exact (no folding into ubfx!)
mov rax, 0x12345600
shr eax, 8
and eax, 0xff
setz r11b
cmp rax, 0x56
je .ok29a
or r15, 536870912
.ok29a:
test r11b, r11b
je .ok29b
or r15, 1073741824
.ok29b:

mov rax, r15
hlt
