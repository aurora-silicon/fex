%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  },
  "HostFeatures": ["BMI1"]
}
%endif

; Verify ARM64 JIT lowering for:
;   - SHL r/m, 1 (8/high-8/16/32/64-bit reg & memory, all defined flags + carry chain)
;   - TZCNT / LZCNT (16/32/64-bit, zero / zero-count / mid-bit inputs, CF & ZF, dirty upper)
;   - BSR (16/32/64-bit, zero input preserving dest + ZF=1, bit 0, MSB, mid-bit, dirty upper)
;   - POPCNT 16-bit (dirty upper 48 bits ignored, ZF=1 on zero low 16 bits, upper dest preserved)
;   - x87 FILD (word/dword/qword: 0, +1, -1, INT_MIN, INT64_MAX, negative 64-bit, flags preserved)

xor r15, r15 ; error bitmask accumulator (must remain 0)
mov rbp, 0xe0000000

; Pack (OF<<4)|(SF<<3)|(ZF<<2)|(PF<<1)|CF into r10d without clobbering flags before reading.
%macro PACK_FLAGS 0
  setc r10b
  setp r11b
  setz r12b
  sets r13b
  seto r14b
  movzx r10d, r10b
  movzx r11d, r11b
  movzx r12d, r12b
  movzx r13d, r13b
  movzx r14d, r14b
  lea r10d, [r10 + r11*2]
  lea r10d, [r10 + r12*4]
  lea r10d, [r10 + r13*8]
  lea r14d, [r14*8]
  lea r10d, [r10 + r14*2]
%endmacro

%macro CHECK_RES_FLAGS 4 ; expected_reg_val, expected_flags, err_bit, label
  cmp rax, %1
  jne %%fail
  cmp r10d, %2
  je %%ok
%%fail:
  bts r15, %3
%%ok:
%endmacro

; ============================================================
; 1. SHL 8-bit (al & ah) with dirty upper bits
; ============================================================

; 1a. al = 0x40 -> 0x80: OF=1(16), SF=1(8), ZF=0, PF=0(1 bit), CF=0 => 24
mov rax, 0xdeadbeefcafe0040
shl al, 1
PACK_FLAGS
mov rdx, 0xdeadbeefcafe0080
CHECK_RES_FLAGS rdx, 24, 0, shl8_40

; 1b. al = 0x80 -> 0x00: OF=1(16), SF=0, ZF=1(4), PF=1(2), CF=1(1) => 23
mov rax, 0xdeadbeefcafeff80
shl al, 1
PACK_FLAGS
mov rdx, 0xdeadbeefcafeff00
CHECK_RES_FLAGS rdx, 23, 1, shl8_80

; 1c. al = 0xc1 -> 0x82: OF=0, SF=1(8), ZF=0, PF=1(2, 2 bits), CF=1(1) => 11
mov rax, 0x123456789abc00c1
shl al, 1
PACK_FLAGS
mov rdx, 0x123456789abc0082
CHECK_RES_FLAGS rdx, 11, 2, shl8_c1

; 1d. ah = 0x81 -> 0x02 (bits 8..15): OF=1(16), SF=0, ZF=0, PF=0(1 bit), CF=1(1) => 17
mov rax, 0x123456789abc815a
shl ah, 1
PACK_FLAGS
mov rdx, 0x123456789abc025a
CHECK_RES_FLAGS rdx, 17, 3, shl8_ah

; ============================================================
; 2. SHL 16-bit (ax) with dirty upper 48 bits
; ============================================================

; 2a. ax = 0x4003 -> 0x8006: low byte 0x06 has 2 bits (PF=1): OF=1(16), SF=1(8), ZF=0, PF=1(2), CF=0 => 26
mov rax, 0xdeadbeefcafe4003
shl ax, 1
PACK_FLAGS
mov rdx, 0xdeadbeefcafe8006
CHECK_RES_FLAGS rdx, 26, 4, shl16_4003

; 2b. ax = 0x8000 -> 0x0000: OF=1(16), SF=0, ZF=1(4), PF=1(2), CF=1(1) => 23
mov rax, 0xdeadbeefcafe8000
shl ax, 1
PACK_FLAGS
mov rdx, 0xdeadbeefcafe0000
CHECK_RES_FLAGS rdx, 23, 5, shl16_8000

; 2c. ax = 0xc000 -> 0x8000: low byte 0x00 (PF=1): OF=0, SF=1(8), ZF=0, PF=1(2), CF=1(1) => 11
mov rax, 0xdeadbeefcafec000
shl ax, 1
PACK_FLAGS
mov rdx, 0xdeadbeefcafe8000
CHECK_RES_FLAGS rdx, 11, 6, shl16_c000

; ============================================================
; 3. SHL 32-bit (eax) & 64-bit (rax) + carry chain + memory
; ============================================================

; 3a. eax = 0x40000001 -> 0x80000002 (upper 32 zeroed): low byte 0x02 (PF=0): OF=1(16), SF=1(8), ZF=0, PF=0, CF=0 => 24
mov rax, 0xffffffff40000001
shl eax, 1
PACK_FLAGS
mov rdx, 0x0000000080000002
CHECK_RES_FLAGS rdx, 24, 7, shl32_40000001

; 3b. eax = 0x80000000 -> 0x00000000: OF=1(16), SF=0, ZF=1(4), PF=1(2), CF=1(1) => 23
mov rax, 0xdeadbeef80000000
shl eax, 1
PACK_FLAGS
xor edx, edx
CHECK_RES_FLAGS rdx, 23, 8, shl32_80000000

; 3c. rax = 0xc000000000000003 -> 0x8000000000000006: low byte 0x06 (PF=1): OF=0, SF=1(8), ZF=0, PF=1(2), CF=1(1) => 11
mov rax, 0xc000000000000003
shl rax, 1
PACK_FLAGS
mov rdx, 0x8000000000000006
CHECK_RES_FLAGS rdx, 11, 9, shl64_c000

; 3d. rax = 0x8000000000000000 -> 0x0, followed directly by adc rbx, 0
mov rax, 0x8000000000000000
mov rbx, 41
shl rax, 1
adc rbx, 0
test rax, rax
jnz .fail_3d
cmp rbx, 42
je .ok_3d
.fail_3d:
bts r15, 10
.ok_3d:

; 3e. Memory operands: shl byte/word/dword/qword [rbp], 1
mov byte [rbp], 0x81
shl byte [rbp], 1
PACK_FLAGS
movzx eax, byte [rbp]
; 0x81 << 1 = 0x02: OF=1(16), SF=0, ZF=0, PF=0, CF=1(1) => 17
CHECK_RES_FLAGS 2, 17, 11, shl_mem8

mov word [rbp], 0x8003
shl word [rbp], 1
PACK_FLAGS
movzx eax, word [rbp]
; 0x8003 << 1 = 0x0006: OF=1(16), SF=0, ZF=0, PF=1(2), CF=1(1) => 19
CHECK_RES_FLAGS 6, 19, 12, shl_mem16

mov dword [rbp], 0x40000000
shl dword [rbp], 1
PACK_FLAGS
mov eax, dword [rbp]
; 0x40000000 << 1 = 0x80000000: low byte 0x00 (PF=1): OF=1(16), SF=1(8), ZF=0, PF=1(2), CF=0 => 26
mov rdx, 0x80000000
CHECK_RES_FLAGS rdx, 26, 13, shl_mem32

mov rax, 0x8000000000000000
mov qword [rbp], rax
shl qword [rbp], 1
PACK_FLAGS
mov rax, qword [rbp]
; 0x8000... << 1 = 0: OF=1(16), SF=0, ZF=1(4), PF=1(2), CF=1(1) => 23
CHECK_RES_FLAGS 0, 23, 14, shl_mem64

; ============================================================
; 4. TZCNT & LZCNT (16/32/64-bit, CF & ZF, dirty upper bits)
; ============================================================

; Helper macro: captures (ZF<<1)|CF in r10d
%macro PACK_ZF_CF 0
  setc r10b
  setz r11b
  movzx r10d, r10b
  movzx r11d, r11b
  lea r10d, [r10 + r11*2]
%endmacro

; 4a. tzcnt ax, bx with bx low16 == 0 (dirty upper 48): ax=16, upper rax preserved, CF=1, ZF=0 => 1
mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0000
tzcnt ax, bx
PACK_ZF_CF
mov rdx, 0x1122334455660010
CHECK_RES_FLAGS rdx, 1, 15, tzcnt16_zero

; 4b. tzcnt ax, bx with bit 0 set: ax=0, CF=0, ZF=1 => 2
mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0001
tzcnt ax, bx
PACK_ZF_CF
mov rdx, 0x1122334455660000
CHECK_RES_FLAGS rdx, 2, 16, tzcnt16_bit0

; 4c. tzcnt ax, bx with bit 6 set (0x0040): ax=6, CF=0, ZF=0 => 0
mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0040
tzcnt ax, bx
PACK_ZF_CF
mov rdx, 0x1122334455660006
CHECK_RES_FLAGS rdx, 0, 17, tzcnt16_mid

; 4d. tzcnt eax, ebx: zero -> 32 (CF=1,ZF=0 => 1), bit0 -> 0 (CF=0,ZF=1 => 2), bit17 -> 17 (0)
mov rax, 0xffffffffffffffff
mov rbx, 0xdeadbeef00000000
tzcnt eax, ebx
PACK_ZF_CF
CHECK_RES_FLAGS 32, 1, 18, tzcnt32_zero

mov rax, 0xffffffffffffffff
mov rbx, 0xdeadbeef00000001
tzcnt eax, ebx
PACK_ZF_CF
CHECK_RES_FLAGS 0, 2, 19, tzcnt32_bit0

mov rbx, 0x00020000
tzcnt eax, ebx
PACK_ZF_CF
CHECK_RES_FLAGS 17, 0, 20, tzcnt32_mid

; 4e. tzcnt rax, rbx: zero -> 64 (1), bit0 -> 0 (2), bit45 -> 45 (0)
xor ebx, ebx
tzcnt rax, rbx
PACK_ZF_CF
CHECK_RES_FLAGS 64, 1, 21, tzcnt64_zero

mov rbx, 1
tzcnt rax, rbx
PACK_ZF_CF
CHECK_RES_FLAGS 0, 2, 22, tzcnt64_bit0

mov rbx, (1 << 45)
tzcnt rax, rbx
PACK_ZF_CF
CHECK_RES_FLAGS 45, 0, 23, tzcnt64_mid

; 4f. lzcnt ax/eax/rax: zero -> Width (1), MSB -> 0 (2), mid -> count (0)
mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0000
lzcnt ax, bx
PACK_ZF_CF
mov rdx, 0x1122334455660010
CHECK_RES_FLAGS rdx, 1, 24, lzcnt16_zero

mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe8000
lzcnt ax, bx
PACK_ZF_CF
mov rdx, 0x1122334455660000
CHECK_RES_FLAGS rdx, 2, 25, lzcnt16_msb

mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0040
lzcnt ax, bx
PACK_ZF_CF
mov rdx, 0x1122334455660009
CHECK_RES_FLAGS rdx, 0, 26, lzcnt16_mid

mov rax, 0xffffffffffffffff
mov rbx, 0xdeadbeef00000000
lzcnt eax, ebx
PACK_ZF_CF
CHECK_RES_FLAGS 32, 1, 27, lzcnt32_zero

mov rbx, 0x80000000
lzcnt eax, ebx
PACK_ZF_CF
CHECK_RES_FLAGS 0, 2, 28, lzcnt32_msb

mov rbx, 0x00100000
lzcnt eax, ebx
PACK_ZF_CF
CHECK_RES_FLAGS 11, 0, 29, lzcnt32_mid

xor ebx, ebx
lzcnt rax, rbx
PACK_ZF_CF
CHECK_RES_FLAGS 64, 1, 30, lzcnt64_zero

mov rbx, 0x8000000000000000
lzcnt rax, rbx
PACK_ZF_CF
CHECK_RES_FLAGS 0, 2, 31, lzcnt64_msb

mov rbx, 0x0002000000000000
lzcnt rax, rbx
PACK_ZF_CF
CHECK_RES_FLAGS 14, 0, 32, lzcnt64_mid

; ============================================================
; 5. BSR / FindMSB (16/32/64-bit, zero preserves dest, ZF)
; ============================================================

; 5a. bsr ax, bx: zero preserves full rax & ZF=1; bit 0 -> 0; bit 15 -> 15; bit 8 -> 8
mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0000
bsr ax, bx
setz r10b
movzx r10d, r10b
mov rdx, 0x1122334455667788
CHECK_RES_FLAGS rdx, 1, 33, bsr16_zero

mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0001
bsr ax, bx
setz r10b
movzx r10d, r10b
mov rdx, 0x1122334455660000
CHECK_RES_FLAGS rdx, 0, 34, bsr16_bit0

mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe8001
bsr ax, bx
setz r10b
movzx r10d, r10b
mov rdx, 0x112233445566000f
CHECK_RES_FLAGS rdx, 0, 35, bsr16_msb

mov rax, 0x1122334455667788
mov rbx, 0xdeadbeefcafe0120
bsr ax, bx
setz r10b
movzx r10d, r10b
mov rdx, 0x1122334455660008
CHECK_RES_FLAGS rdx, 0, 36, bsr16_mid

; 5b. bsr eax, ebx: zero preserves rax & ZF=1; bit 0 -> 0 (zeros upper 32); bit 31 -> 31; bit 20 -> 20
mov rax, 0x1122334455667788
mov rbx, 0xdeadbeef00000000
bsr eax, ebx
setz r10b
movzx r10d, r10b
mov rdx, 0x1122334455667788
CHECK_RES_FLAGS rdx, 1, 37, bsr32_zero

mov rax, 0xffffffffffffffff
mov rbx, 0xdeadbeef00000001
bsr eax, ebx
setz r10b
movzx r10d, r10b
CHECK_RES_FLAGS 0, 0, 38, bsr32_bit0

mov rbx, 0x80000000
bsr eax, ebx
setz r10b
movzx r10d, r10b
CHECK_RES_FLAGS 31, 0, 39, bsr32_msb

mov rbx, 0x00104000
bsr eax, ebx
setz r10b
movzx r10d, r10b
CHECK_RES_FLAGS 20, 0, 40, bsr32_mid

; 5c. bsr rax, rbx: zero preserves rax & ZF=1; bit 0 -> 0; bit 63 -> 63; bit 49 -> 49
mov rax, 0x1122334455667788
xor ebx, ebx
bsr rax, rbx
setz r10b
movzx r10d, r10b
mov rdx, 0x1122334455667788
CHECK_RES_FLAGS rdx, 1, 41, bsr64_zero

mov rbx, 1
bsr rax, rbx
setz r10b
movzx r10d, r10b
CHECK_RES_FLAGS 0, 0, 42, bsr64_bit0

mov rbx, 0x8000000000000000
bsr rax, rbx
setz r10b
movzx r10d, r10b
CHECK_RES_FLAGS 63, 0, 43, bsr64_msb

mov rbx, 0x0002000000000000
bsr rax, rbx
setz r10b
movzx r10d, r10b
CHECK_RES_FLAGS 49, 0, 44, bsr64_mid

; ============================================================
; 6. POPCNT 16-bit with dirty upper 48 bits
; ============================================================

; 6a. popcnt ax, bx with low16 == 0, upper48 == all 1s -> ax=0 (upper rax preserved), ZF=1, CF=OF=SF=PF=0 => 4
mov rax, 0x1122334455667788
mov rbx, 0xffffffffffff0000
popcnt ax, bx
PACK_FLAGS
mov rdx, 0x1122334455660000
CHECK_RES_FLAGS rdx, 4, 45, popcnt16_zero

; 6b. popcnt ax, bx with low16 == 0xa55a (8 bits), dirty upper48 -> ax=8, all flags 0 => 0
mov rax, 0x1122334455667788
mov rbx, 0xffffffffffffa55a
popcnt ax, bx
PACK_FLAGS
mov rdx, 0x1122334455660008
CHECK_RES_FLAGS rdx, 0, 46, popcnt16_a55a

; 6c. popcnt ax, bx with low16 == 0xffff (16 bits), dirty upper48 -> ax=16, all flags 0 => 0
mov rax, 0x1122334455667788
mov rbx, 0x123456789abcffff
popcnt ax, bx
PACK_FLAGS
mov rdx, 0x1122334455660010
CHECK_RES_FLAGS rdx, 0, 47, popcnt16_ffff

; ============================================================
; 7. x87 FILD (word / dword / qword) exact 80-bit IEEE-754 + flag preservation
; ============================================================

%macro CHECK_FILD80 3 ; expected_mantissa, expected_sign_exp, err_bit
  fstp tword [rbp + 16]
  mov rax, qword [rbp + 16]
  movzx edx, word [rbp + 24]
  mov rcx, %1
  cmp rax, rcx
  jne %%fail
  cmp edx, %2
  je %%ok
%%fail:
  bts r15, %3
%%ok:
%endmacro

; 7a. word 0 -> mant=0, exp=0; also verify guest flags survive FILD!
mov word [rbp], 0
mov rax, 0x80000000
add eax, eax ; sets CF=1, OF=1, ZF=1, SF=0, PF=1 => 23
fild word [rbp]
PACK_FLAGS
cmp r10d, 23
je .ok_7a_flags
bts r15, 48
.ok_7a_flags:
CHECK_FILD80 0x0000000000000000, 0x0000, 49

; 7b. word +1 -> mant=0x8000000000000000, exp=0x3fff
mov word [rbp], 1
fild word [rbp]
CHECK_FILD80 0x8000000000000000, 0x3fff, 50

; 7c. word -1 -> mant=0x8000000000000000, exp=0xbfff
mov word [rbp], -1
fild word [rbp]
CHECK_FILD80 0x8000000000000000, 0xbfff, 51

; 7d. word INT16_MIN (-32768) -> mant=0x8000000000000000, exp=0xc00e
mov word [rbp], -32768
fild word [rbp]
CHECK_FILD80 0x8000000000000000, 0xc00e, 52

; 7e. dword 0 -> mant=0, exp=0
mov dword [rbp], 0
fild dword [rbp]
CHECK_FILD80 0x0000000000000000, 0x0000, 53

; 7f. dword INT32_MIN (-2147483648) -> mant=0x8000000000000000, exp=0xc01e
mov dword [rbp], 0x80000000
fild dword [rbp]
CHECK_FILD80 0x8000000000000000, 0xc01e, 54

; 7g. qword 0 -> mant=0, exp=0
mov qword [rbp], 0
fild qword [rbp]
CHECK_FILD80 0x0000000000000000, 0x0000, 55

; 7h. qword INT64_MIN (-2^63) -> mant=0x8000000000000000, exp=0xc03e
mov rax, 0x8000000000000000
mov qword [rbp], rax
fild qword [rbp]
CHECK_FILD80 0x8000000000000000, 0xc03e, 56

; 7i. qword INT64_MAX (2^63 - 1) -> mant=0xfffffffffffffffe, exp=0x403d
mov rax, 0x7fffffffffffffff
mov qword [rbp], rax
fild qword [rbp]
CHECK_FILD80 0xfffffffffffffffe, 0x403d, 57

; 7j. qword -0x0123456789abcdef -> abs=0x0123456789abcdef, clz=7, mant=0x91a2b3c4d5e6f780, exp=0xc037
mov rax, -0x0123456789abcdef
mov qword [rbp], rax
fild qword [rbp]
CHECK_FILD80 0x91a2b3c4d5e6f780, 0xc037, 58

mov rax, r15
hlt
