%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; Verify every defined flag, and the result, of operations whose flags are all
; still live when they are read: cmp r/m8/16 with 0, xor reg,reg, immediate
; shl/shr/sar and comiss/ucomiss/fcomi.
;
; On failure RAX is the number of the failing check.

%define CF 0x001
%define PF 0x004
%define AF 0x010
%define ZF 0x040
%define SF 0x080
%define OF 0x800

%define ALL   (CF | PF | AF | ZF | SF | OF)
; Shifts by 1 leave AF undefined, other shifts OF too.
%define SHF1  (CF | PF | ZF | SF | OF)
%define SHFN  (CF | PF | ZF | SF)

%assign CHECK 0

; Start from flags that differ from what the next instruction should set.
%macro dirty_flags 0
  mov r15d, 0x7fffffff
  add r15d, 1             ; OF SF AF PF
  stc
%endmacro

; %1 = mask, %2 = expected
%macro check_flags 2
  %assign CHECK CHECK + 1
  pushfq
  pop r14
  and r14d, %1
  mov r13d, CHECK
  cmp r14d, %2
  jne .fail
%endmacro

; %1 = register, %2 = expected
%macro check_reg 2
  %assign CHECK CHECK + 1
  mov r13d, CHECK
  mov r14, %2
  cmp %1, r14
  jne .fail
%endmacro

; %1 = value, %2 = expected flags
%macro cmp8_zero 2
  mov byte [rbx], %1
  dirty_flags
  cmp byte [rbx], 0
  check_flags ALL, %2

  ; Register with garbage above the low byte.
  mov ecx, 0xa5a5a500 | %1
  dirty_flags
  cmp cl, 0
  check_flags ALL, %2

  mov ecx, 0xa5a500a5 | (%1 << 8)
  dirty_flags
  cmp ch, 0
  check_flags ALL, %2
%endmacro

%macro cmp16_zero 2
  mov word [rbx], %1
  dirty_flags
  cmp word [rbx], 0
  check_flags ALL, %2

  mov ecx, 0xa5a50000 | %1
  dirty_flags
  cmp cx, 0
  check_flags ALL, %2
%endmacro

; %1 = op, %2 = register, %3 = source, %4 = amount, %5 = result, %6 = mask, %7 = flags
%macro shift 7
  mov %2, %3
  dirty_flags
  %1 %2, %4
  check_flags %6, %7
  mov %2, %3
  %1 %2, %4
  check_reg rcx, %5
%endmacro

; %1 = op, %2 = xmm0 source, %3 = xmm1 source, %4 = flags
%macro fcompare 4
  movss xmm0, [rel %2]
  movss xmm1, [rel %3]
  dirty_flags
  %1 xmm0, xmm1
  check_flags ALL, %4
%endmacro

%macro x87compare 3
  fld dword [rel %2]
  fld dword [rel %1]
  dirty_flags
  fcomip st0, st1
  check_flags ALL, %3
  fstp st0
%endmacro

mov rsp, 0x100000f00
mov rbx, 0x100000000

; cmp r/m8, 0
cmp8_zero 0x00, ZF | PF
cmp8_zero 0x01, 0
cmp8_zero 0x03, PF
cmp8_zero 0x7f, 0
cmp8_zero 0x80, SF
cmp8_zero 0xff, SF | PF

; cmp r/m16, 0: PF only covers the low byte.
cmp16_zero 0x0000, ZF | PF
cmp16_zero 0x0001, 0
cmp16_zero 0x0100, PF
cmp16_zero 0x0080, 0
cmp16_zero 0x7fff, PF
cmp16_zero 0x8000, SF | PF
cmp16_zero 0x80ff, SF | PF
cmp16_zero 0x8001, SF

; Signed and unsigned users of the same compare.
mov byte [rbx], 0x80
xor ecx, ecx
cmp byte [rbx], 0
setl cl
check_reg rcx, 1
xor ecx, ecx
cmp byte [rbx], 0
setb cl
check_reg rcx, 0
xor ecx, ecx
cmp byte [rbx], 0
setg cl
check_reg rcx, 0
xor ecx, ecx
cmp byte [rbx], 0
seto cl
check_reg rcx, 0

; xor reg, reg: result and flags.
mov rcx, -1
dirty_flags
xor ecx, ecx
check_flags (CF | PF | ZF | SF | OF), ZF | PF
mov rcx, -1
dirty_flags
xor ecx, ecx
check_reg rcx, 0
mov rcx, -1
dirty_flags
xor rcx, rcx
jmp .xor_target
.xor_target:
check_flags (CF | PF | ZF | SF | OF), ZF | PF
check_reg rcx, 0

; The zero is also the high half of a dividend.
mov rdx, -1
mov eax, 100
mov ecx, 7
xor edx, edx
div ecx
check_reg rax, 14
check_reg rdx, 2

; shl: CF is the last bit shifted out.
shift shl, ecx, 0x40000001, 2,  0x4, SHFN, CF
shift shl, ecx, 0x20000000, 2,  0x80000000, SHFN, SF | PF
shift shl, ecx, 0xc0000000, 2,  0x0, SHFN, ZF | PF | CF
shift shl, ecx, 0x80000000, 2,  0x0, SHFN, ZF | PF
shift shl, ecx, 0x00000003, 31, 0x80000000, SHFN, SF | PF | CF
shift shl, ecx, 0x00000002, 31, 0x0, SHFN, ZF | PF | CF
shift shl, ecx, 0x00000001, 31, 0x80000000, SHFN, SF | PF
shift shl, ecx, 0x40000001, 1,  0x80000002, SHF1, SF | OF
shift shl, rcx, 0x2000000000000001, 3,  0x8, SHFN, CF
shift shl, rcx, 0x1000000000000000, 3,  0x8000000000000000, SHFN, SF | PF
shift shl, rcx, 0x0000000080000000, 3,  0x0000000400000000, SHFN, PF
shift shl, rcx, 0x0000000000000003, 63, 0x8000000000000000, SHFN, SF | PF | CF
shift shl, rcx, 0x0000000000000002, 63, 0x0, SHFN, ZF | PF | CF

; Users of single shl flags.
mov ecx, 0x40000001
shl ecx, 2
adc ecx, 0
check_reg rcx, 5
mov ecx, 0xc0000000
xor edx, edx
shl ecx, 2
setz dl
check_reg rdx, 1
mov ecx, 0x20000000
xor edx, edx
shl ecx, 2
sets dl
check_reg rdx, 1
mov ecx, 0x40000000
mov edx, 3
shl ecx, 2
jz .shl_zero
mov edx, 4
.shl_zero:
test edx, edx
check_reg rdx, 3

; An add of a shifted value to itself has a defined OF, which must not be lost.
mov ecx, 0x10000000
dirty_flags
shl ecx, 2
add ecx, ecx
check_flags ALL, SF | OF | PF
mov ecx, 0x10000000
xor edx, edx
shl ecx, 2
add ecx, ecx
seto dl
check_reg rdx, 1
mov ecx, 0x10000001
shl ecx, 2
add ecx, ecx
check_reg rcx, 0x80000008
; ... also where both amounts add up to the operand size.
mov ecx, 0x3
shl ecx, 31
add ecx, ecx
check_reg rcx, 0

; shr
shift shr, ecx, 0x80000003, 1,  0x40000001, SHF1, CF | OF
shift shr, ecx, 0x00000001, 1,  0x0, SHF1, ZF | PF | CF
shift shr, ecx, 0x00000006, 2,  0x1, SHFN, CF
shift shr, ecx, 0x00000002, 2,  0x0, SHFN, ZF | PF | CF
shift shr, ecx, 0x0000000c, 2,  0x3, SHFN, PF
shift shr, ecx, 0xc0000000, 31, 0x1, SHFN, CF
shift shr, rcx, 0x8000000000000001, 1,  0x4000000000000000, SHF1, PF | CF | OF
shift shr, rcx, 0x2000000000000000, 62, 0x0, SHFN, ZF | PF | CF
shift shr, rcx, 0xc000000000000000, 63, 0x1, SHFN, CF
shift shr, rcx, 0x0000000300000000, 33, 0x1, SHFN, CF

; sar
shift sar, ecx, 0x80000001, 1,  0xc0000000, SHF1, SF | PF | CF
shift sar, ecx, 0x80000002, 2,  0xe0000000, SHFN, SF | PF | CF
shift sar, ecx, 0x40000000, 31, 0x0, SHFN, ZF | PF | CF
shift sar, rcx, 0xc000000000000000, 63, 0xffffffffffffffff, SHFN, SF | PF | CF
shift sar, rcx, 0x0000000200000000, 34, 0x0, SHFN, ZF | PF | CF

; comiss/ucomiss/fcomip
fcompare ucomiss, .two, .one, 0
fcompare ucomiss, .one, .two, CF
fcompare ucomiss, .one, .one, ZF
fcompare ucomiss, .one, .nan, ZF | PF | CF
fcompare ucomiss, .nan, .one, ZF | PF | CF
fcompare comiss, .two, .one, 0
fcompare comiss, .one, .two, CF
fcompare comiss, .one, .one, ZF
fcompare comiss, .nan, .nan, ZF | PF | CF
x87compare .two, .one, 0
x87compare .one, .two, CF
x87compare .one, .one, ZF
x87compare .nan, .one, ZF | PF | CF

xor eax, eax
hlt

.fail:
mov eax, r13d
hlt

align 16
.one: dd 1.0
.two: dd 2.0
.nan: dd 0x7fc00000
