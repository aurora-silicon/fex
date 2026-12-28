%ifdef CONFIG
{
  "HostFeatures": ["AFP", "SSE4.2"],
  "MemoryRegions": {
    "0x100000000": "4096"
  },
  "RegData": {
    "RAX": "0"
  }
}
%endif

; The JIT calls C++ functions for these x87 instructions and string comparisons while MXCSR's DAZ and rounding mode and FEAT_AFP are active.
; Their results must not depend on that, and scalar instructions behind them still have to work like on x86.

; Keeps the upper elements, needs DAZ or doesn't get it, and returns the second operand if one is NaN. Differences are collected in xmm15.
%macro Scalar 0
  movaps xmm1, [rel four]
  addss xmm1, [rel three]
  pxor xmm1, [rel seven]
  por xmm15, xmm1
  movss xmm2, [rel denormal32]
  mulss xmm2, [rel large]
  pxor xmm2, xmm14
  por xmm15, xmm2
  movss xmm3, [rel nan]
  minss xmm3, [rel three]
  pxor xmm3, [rel three]
  por xmm15, xmm3
%endmacro

mov rsp, 0x100001000
mov r15, 0x100000000
pxor xmm15, xmm15
finit

; The results with the default mode are the expected ones.
lea rdi, [r15]
mov dword [r15 + 0xf00], 0x1f80
ldmxcsr [r15 + 0xf00]
movss xmm14, [rel product]
call Run

; DAZ
lea rdi, [r15 + 0x400]
mov dword [r15 + 0xf00], 0x1fc0
ldmxcsr [r15 + 0xf00]
pxor xmm14, xmm14
call Run

; DAZ, FTZ and rounding toward zero
lea rdi, [r15 + 0x800]
mov dword [r15 + 0xf00], 0xffc0
ldmxcsr [r15 + 0xf00]
call Run

mov eax, 1
ptest xmm15, xmm15
jnz .end

mov eax, 2
lea rsi, [r15]
lea rdi, [r15 + 0x400]
mov ecx, 368
repe cmpsb
jne .end

mov eax, 3
lea rsi, [r15]
lea rdi, [r15 + 0x800]
mov ecx, 368
repe cmpsb
jne .end

xor eax, eax
.end:
hlt

Run:
  fld tword [rel half]
  f2xm1
  fstp tword [rdi + 0]
  Scalar
  fld tword [rel y]
  fld tword [rel x]
  fpatan
  fstp tword [rdi + 16]
  Scalar
  fld tword [rel y]
  fld tword [rel x]
  fyl2x
  fstp tword [rdi + 32]
  Scalar
  fld tword [rel y]
  fld tword [rel tenth]
  fyl2xp1
  fstp tword [rdi + 48]
  Scalar
  fld tword [rel x]
  fsin
  fstp tword [rdi + 64]
  Scalar
  fld tword [rel x]
  fcos
  fstp tword [rdi + 80]
  Scalar
  fld tword [rel x]
  fptan
  fstp st0
  fstp tword [rdi + 96]
  Scalar
  fld tword [rel x]
  fsincos
  faddp
  fstp tword [rdi + 112]
  Scalar
  fld tword [rel x]
  fsqrt
  fstp tword [rdi + 128]
  Scalar
  fld tword [rel y]
  fld tword [rel x]
  fprem
  fstp st1
  fstp tword [rdi + 144]
  Scalar
  fld tword [rel y]
  fld tword [rel x]
  fprem1
  fstp st1
  fstp tword [rdi + 160]
  Scalar
  fld tword [rel y]
  fld tword [rel x]
  fscale
  fstp st1
  fstp tword [rdi + 176]
  Scalar
  fld tword [rel x]
  frndint
  fstp tword [rdi + 192]
  Scalar
  fld tword [rel x]
  fxtract
  faddp
  fstp tword [rdi + 208]
  Scalar
  fld tword [rel x]
  fdiv dword [rel denormal32]
  fstp tword [rdi + 224]
  Scalar
  fld tword [rel x]
  fld qword [rel denormal64]
  fmulp
  fstp tword [rdi + 240]
  Scalar
  fld tword [rel x]
  fbstp tword [rdi + 256]
  Scalar
  fld tword [rel tiny32]
  fstp dword [rdi + 272]
  Scalar
  fld tword [rel tiny64]
  fstp qword [rdi + 288]
  Scalar
  fld tword [rel x]
  fistp qword [rdi + 304]
  Scalar
  movdqu xmm6, [rel text]
  pcmpistri xmm6, [rel text + 16], 0x0c
  mov [rdi + 320], ecx
  Scalar
  movdqu xmm6, [rel text]
  mov eax, 9
  mov edx, 13
  pcmpestri xmm6, [rel text + 16], 0x00
  mov [rdi + 336], ecx
  Scalar
  movdqu xmm6, [rel text]
  pcmpistrm xmm6, [rel text + 16], 0x40
  movdqu [rdi + 352], xmm0
  Scalar
  ret

align 16
four:
  dd 4.0, 0x11111111, 0x22222222, 0x33333333
three:
  dd 3.0, 0, 0, 0
seven:
  dd 7.0, 0x11111111, 0x22222222, 0x33333333
nan:
  dd 0x7fc00000, 0, 0, 0
large:
  dd 0x7f000000 ; 2^127
denormal32:
  dd 0x00400000 ; 2^-127
product:
  dd 1.0
align 8
denormal64:
  dq 0x0008000000000001
half:
  dt 0.5
tenth:
  dt 0.1
x:
  dt 2.718281828459045235360287
y:
  dt 1234.5678901234567890123
tiny32: ; Denormal as a float
  dt 3.3e-40
tiny64: ; Denormal as a double
  dt 3.3e-310
align 16
text:
  db "needle in a hay", 0
  db "haystack needle", 0
