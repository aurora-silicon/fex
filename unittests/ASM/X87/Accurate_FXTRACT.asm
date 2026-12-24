%ifdef CONFIG
{
  "RegData": {
    "RAX": "0",
    "RBX": "0x1b"
  }
}
%endif

; FXTRACT with numbers, denormals and special operands. The expected results are from a real CPU.
; Each operand is used twice: once with both results stored, and once with both dropped, which has to keep the flag.
; RAX is the number of wrong results of both loops. RBX is the index of the last wrong one, or else the number of cases.

lea rsi, [rel .cases]
xor eax, eax
xor edi, edi
mov ebx, (.end - .cases) / 38

.loop:
fninit
fld tword [rsi]
fxtract
fnstsw [rel .status]
fstp tword [rel .significand]
fstp tword [rel .exponent]

mov rcx, [rel .exponent]
xor rcx, [rsi + 10]
movzx edx, word [rel .exponent + 8]
xor dx, [rsi + 18]
or rcx, rdx
mov rdx, [rel .significand]
xor rdx, [rsi + 20]
or rcx, rdx
movzx edx, word [rel .significand + 8]
xor dx, [rsi + 28]
or rcx, rdx
movzx edx, word [rel .status]
and edx, 1 ; Invalid operation
xor rdx, [rsi + 30]
or rcx, rdx
jz .next
inc eax
mov ebx, edi

.next:
inc edi
add rsi, 38
lea rcx, [rel .end]
cmp rsi, rcx
jb .loop

; The invalid flag stays if the program drops both results.
lea rsi, [rel .cases]
xor edi, edi

.loop2:
fninit
fld tword [rsi]
fxtract
fstp st0
fstp st0
fnstsw [rel .status]

movzx edx, word [rel .status]
and edx, 1 ; Invalid operation
cmp rdx, [rsi + 30]
je .next2
inc eax
mov ebx, edi

.next2:
inc edi
add rsi, 38
lea rcx, [rel .end]
cmp rsi, rcx
jb .loop2

hlt

align 8
.exponent:
dq 0, 0
.significand:
dq 0, 0
.status:
dq 0

%macro CASE 7
  dq %1
  dw %2
  dq %3
  dw %4
  dq %5
  dw %6
  dq %7
%endmacro

align 8
; Operand, exponent, significand, invalid operation
.cases:
CASE 0x0000000000000000, 0x0000, 0x8000000000000000, 0xffff, 0x0000000000000000, 0x0000, 0 ; +0
CASE 0x0000000000000000, 0x8000, 0x8000000000000000, 0xffff, 0x0000000000000000, 0x8000, 0 ; -0
CASE 0x8000000000000000, 0x3fff, 0x0000000000000000, 0x0000, 0x8000000000000000, 0x3fff, 0 ; +1
CASE 0xc800000000000000, 0xc001, 0x8000000000000000, 0x4000, 0xc800000000000000, 0xbfff, 0 ; -6.25
CASE 0xffffffffffffffff, 0x3ffe, 0x8000000000000000, 0xbfff, 0xffffffffffffffff, 0x3fff, 0 ; +<1
CASE 0xffffffffffffffff, 0x7ffe, 0xfffc000000000000, 0x400c, 0xffffffffffffffff, 0x3fff, 0 ; largest number
CASE 0x8000000000000000, 0x0001, 0xfff8000000000000, 0xc00c, 0x8000000000000000, 0x3fff, 0 ; smallest normal number
CASE 0xc000000000000001, 0x8001, 0xfff8000000000000, 0xc00c, 0xc000000000000001, 0xbfff, 0 ; -normal, lowest exponent
CASE 0x0000000000000001, 0x0000, 0x807a000000000000, 0xc00d, 0x8000000000000000, 0x3fff, 0 ; +smallest denormal
CASE 0x0000000000000001, 0x8000, 0x807a000000000000, 0xc00d, 0x8000000000000000, 0xbfff, 0 ; -smallest denormal
CASE 0x7fffffffffffffff, 0x0000, 0xfffc000000000000, 0xc00c, 0xfffffffffffffffe, 0x3fff, 0 ; +largest denormal
CASE 0x00f0000000000000, 0x8000, 0x800c000000000000, 0xc00d, 0xf000000000000000, 0xbfff, 0 ; -denormal
CASE 0x4000000000000000, 0x0000, 0xfffc000000000000, 0xc00c, 0x8000000000000000, 0x3fff, 0 ; +denormal
CASE 0x8000000000000000, 0x0000, 0xfff8000000000000, 0xc00c, 0x8000000000000000, 0x3fff, 0 ; +denormal with the highest bit
CASE 0xa000000000000005, 0x8000, 0xfff8000000000000, 0xc00c, 0xa000000000000005, 0xbfff, 0 ; -denormal with the highest bit
CASE 0x8000000000000000, 0x7fff, 0x8000000000000000, 0x7fff, 0x8000000000000000, 0x7fff, 0 ; +inf
CASE 0x8000000000000000, 0xffff, 0x8000000000000000, 0x7fff, 0x8000000000000000, 0xffff, 0 ; -inf
CASE 0xc000000000000000, 0xffff, 0xc000000000000000, 0xffff, 0xc000000000000000, 0xffff, 0 ; -QNaN, default
CASE 0xc123456789abcdef, 0x7fff, 0xc123456789abcdef, 0x7fff, 0xc123456789abcdef, 0x7fff, 0 ; +QNaN
CASE 0x8000000000000001, 0x7fff, 0xc000000000000001, 0x7fff, 0xc000000000000001, 0x7fff, 1 ; +SNaN
CASE 0xa5a5a5a5a5a5a5a5, 0xffff, 0xe5a5a5a5a5a5a5a5, 0xffff, 0xe5a5a5a5a5a5a5a5, 0xffff, 1 ; -SNaN
CASE 0xbfffffffffffffff, 0x7fff, 0xffffffffffffffff, 0x7fff, 0xffffffffffffffff, 0x7fff, 1 ; +SNaN
CASE 0x0000000000000000, 0x7fff, 0xc000000000000000, 0xffff, 0xc000000000000000, 0xffff, 1 ; +unsupported, infinity
CASE 0x4000000000000001, 0xffff, 0xc000000000000000, 0xffff, 0xc000000000000000, 0xffff, 1 ; -unsupported, NaN
CASE 0x7fffffffffffffff, 0x3fff, 0xc000000000000000, 0xffff, 0xc000000000000000, 0xffff, 1 ; +unsupported, number
CASE 0x0000000000000000, 0xc123, 0xc000000000000000, 0xffff, 0xc000000000000000, 0xffff, 1 ; -unsupported, zero
CASE 0x0000000000000001, 0x0001, 0xc000000000000000, 0xffff, 0xc000000000000000, 0xffff, 1 ; +unsupported, lowest exponent
.end:
