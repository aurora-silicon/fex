%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify DeadFlagCalculationElimination::FoldShiftedALU runtime correctness
; across 32/64-bit AddShift, SubShift, AndShift, XorShift, Orlshl, Orlshr,
; chained Sekiro-style carry propagation, non-commutative sub, self-use,
; width mismatches, and overwritten shift input registers.

section .data
align 8
mem_val: dd 0x11223344

section .text
global _start
_start:
  ; 1. add32 lsl (shl + add) with upper-32 zero-extension check
  mov rax, 0xdeadbeef00001234
  mov rbx, 0xcafebabe00000055
  shl eax, 5
  add eax, ebx
  test r8, r8
  mov rcx, ((0x00001234 << 5) + 0x00000055) & 0xffffffff
  cmp rax, rcx
  jne fail1

  ; 2. add64 lsr (shr + add)
  mov rax, 0xf123456789abcdef
  mov rbx, 0x0102030405060708
  shr rax, 17
  add rax, rbx
  test r8, r8
  mov rcx, (0xf123456789abcdef >> 17) + 0x0102030405060708
  cmp rax, rcx
  jne fail2

  ; 3. add32 asr chain (negative sign propagation, Sekiro-style)
  mov eax, 0x84000000
  mov ebx, 0x00000010
  mov ecx, 0x00000100
  sar eax, 26
  add eax, ebx
  sar eax, 2
  add eax, ecx
  test r8, r8
  ; (int32)0x84000000 >> 26 = -31; -31 + 16 = -15; -15 >> 2 = -4; -4 + 256 = 252
  cmp rax, 252
  jne fail3

  ; 4. non-commutative sub32: (eax << 3) - ebx MUST NOT become ebx - (eax << 3)
  mov eax, 0x00000010
  mov ebx, 0x00000005
  shl eax, 3
  sub eax, ebx
  test r8, r8
  cmp rax, (0x10 << 3) - 0x5
  jne fail4

  ; 5. and32 lsr + and64 ror
  mov eax, 0xabcdef10
  mov ebx, 0x0f0f0f0f
  shr eax, 4
  and eax, ebx
  test r8, r8
  cmp rax, (0xabcdef10 >> 4) & 0x0f0f0f0f
  jne fail5

  mov rax, 0x0123456789abcdef
  mov rbx, 0xff00ff00ff00ff00
  ror rax, 13
  and rax, rbx
  test r8, r8
  mov rcx, (((0x0123456789abcdef >> 13) | ((0x0123456789abcdef & ((1 << 13) - 1)) << 51)) & 0xff00ff00ff00ff00)
  cmp rax, rcx
  jne fail6

  ; 6. xor32 asr (sign mask) + xor64 ror
  mov eax, 0x80000001
  mov ebx, 0x12345678
  sar eax, 31
  xor eax, ebx
  test r8, r8
  mov rcx, (0xffffffff ^ 0x12345678)
  cmp rax, rcx
  jne fail7

  mov rax, 0xfedcba9876543210
  mov rbx, 0x1111222233334444
  ror rax, 7
  xor rax, rbx
  test r8, r8
  mov rcx, (((0xfedcba9876543210 >> 7) | ((0xfedcba9876543210 & 0x7f) << 57)) ^ 0x1111222233334444)
  cmp rax, rcx
  jne fail8

  ; 7. or32 lsl + or64 lsr
  mov eax, 0x00001234
  mov ebx, 0x000000ab
  shl eax, 8
  or eax, ebx
  test r8, r8
  cmp rax, 0x001234ab
  jne fail9

  mov rax, 0xfedcba9876543000
  mov rbx, 0x0000000000000fff
  shr rax, 12
  or rax, rbx
  test r8, r8
  mov rcx, (0xfedcba9876543000 >> 12) | 0xfff
  cmp rax, rcx
  jne fail10

  ; 8. self-use (shl eax, 3; add eax, eax) must compute (x<<3)+(x<<3)
  mov eax, 7
  shl eax, 3
  add eax, eax
  test r8, r8
  cmp rax, 112
  jne fail11

  ; 9. width mismatch: shr eax, 5 (zero-extends!) then add rax, rbx
  mov rax, 0xffffffff00000040
  mov rbx, 0x0000000100000000
  shr eax, 5
  add rax, rbx
  test r8, r8
  mov rcx, 0x0000000100000002
  cmp rax, rcx
  jne fail12

  ; 10. width mismatch: shr rax, 5 then add eax, ebx (upper bits shift down!)
  mov rax, 0x0000000100000000
  mov ebx, 3
  shr rax, 5
  add eax, ebx
  test r8, r8
  mov rcx, 0x08000003
  cmp rax, rcx
  jne fail13

  ; 11. overwritten shift input register before consumer
  mov ebx, 0x15
  mov ecx, 0x03
  mov eax, ebx
  shl eax, 3
  add ebx, 1
  add eax, ecx
  test r8, r8
  cmp rax, (0x15 << 3) + 3
  jne fail14
  cmp rbx, 0x16
  jne fail15

  ; 12. intervening memory load
  lea rdx, [rel mem_val]
  mov eax, 0x10
  shl eax, 4
  mov ecx, dword [rdx]
  add eax, ecx
  test r8, r8
  cmp rax, 0x11223444
  jne fail16

  ; 13. ror + add (ARM64 add has no ror)
  mov eax, 0x00000001
  mov ebx, 0x00000005
  ror eax, 1
  add eax, ebx
  test r8, r8
  mov rcx, 0x80000005
  cmp rax, rcx
  jne fail17

  ; 14. or32 + asr (must not drop sign bits)
  mov eax, 0x80000000
  mov ebx, 0x0000000f
  sar eax, 4
  or eax, ebx
  test r8, r8
  mov rcx, 0xf800000f
  cmp rax, rcx
  jne fail18

  xor eax, eax
  hlt

fail1:  mov eax, 1
  hlt
fail2:  mov eax, 2
  hlt
fail3:  mov eax, 3
  hlt
fail4:  mov eax, 4
  hlt
fail5:  mov eax, 5
  hlt
fail6:  mov eax, 6
  hlt
fail7:  mov eax, 7
  hlt
fail8:  mov eax, 8
  hlt
fail9:  mov eax, 9
  hlt
fail10: mov eax, 10
  hlt
fail11: mov eax, 11
  hlt
fail12: mov eax, 12
  hlt
fail13: mov eax, 13
  hlt
fail14: mov eax, 14
  hlt
fail15: mov eax, 15
  hlt
fail16: mov eax, 16
  hlt
fail17: mov eax, 17
  hlt
fail18: mov eax, 18
  hlt
