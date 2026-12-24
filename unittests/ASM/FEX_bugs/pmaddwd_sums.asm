%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x38aac8d243a8a536",
    "RBX": "0x444a6f550816487e",
    "RBP": "0x38ab794e3cf69190",
    "R12": "0x817d9e7dd0982467"
  },
  "HostFeatures": ["AVX"]
}
%endif

; FEX adds the products of several PMADDWD before it joins neighbors, if PADDD adds the results. This compares sums over data with
; extreme words. RAX has 256-bit instructions, RBX has cases that need a single result too, that change a factor in between, or
; that aren't a plain sum, RBP mixes 256-bit, 128-bit and legacy SSE instructions, and R12 has only legacy SSE.

%define results rdi
%define sums rdi + 0x400

; Stores a register in the next slot.
%macro store 1
  vmovdqa [results + slot * 32], %1
%assign slot slot + 1
%endmacro

; Data in ymm0-3, coefficients in ymm4 and ymm5
%define c0 rsi
%define c1 rsi + 32
%macro load_inputs 0
  vmovdqa ymm0, [rdx]
  vmovdqa ymm1, [rdx + 32]
  vmovdqa ymm2, [rdx + 64]
  vmovdqa ymm3, [rdx + 96]
  vmovdqa ymm4, [c0]
  vmovdqa ymm5, [c1]
%endmacro

mov rsp, 0xe0001000
mov rdi, 0xe0000000
vpxor ymm15, ymm15, ymm15
vmovdqa [sums], ymm15
vmovdqa [sums + 32], ymm15
vmovdqa [sums + 64], ymm15
vmovdqa [sums + 96], ymm15

lea rdx, [rel .data]
mov r9d, 2

.data_loop:
lea rsi, [rel .coefficients]
mov r8d, 4

.coefficient_loop:
vmovdqa ymm15, [sums]
%assign slot 0
load_inputs
; Two results
vpmaddwd ymm6, ymm0, ymm4
vpmaddwd ymm7, ymm1, ymm5
vpaddd ymm6, ymm6, ymm7

; Four, one after the other, with the operands of the additions in both orders
vpmaddwd ymm7, ymm0, ymm5
vpmaddwd ymm8, ymm1, ymm4
vpaddd ymm7, ymm7, ymm8
vpmaddwd ymm8, ymm2, ymm4
vpaddd ymm7, ymm8, ymm7
vpmaddwd ymm8, ymm3, ymm5
vpaddd ymm8, ymm7, ymm8

; Four, in pairs
vpmaddwd ymm9, ymm0, ymm4
vpmaddwd ymm10, ymm1, ymm4
vpmaddwd ymm11, ymm2, ymm5
vpmaddwd ymm12, ymm3, ymm5
vpaddd ymm9, ymm9, ymm10
vpaddd ymm11, ymm11, ymm12
vpaddd ymm9, ymm9, ymm11

; Three, and squares
vpmaddwd ymm10, ymm0, ymm0
vpmaddwd ymm11, ymm1, ymm1
vpaddd ymm10, ymm10, ymm11
vpmaddwd ymm12, ymm2, ymm2
vpaddd ymm10, ymm10, ymm12
vpxor ymm7, ymm7, ymm7
vpxor ymm11, ymm11, ymm11
vpxor ymm12, ymm12, ymm12
store ymm6
store ymm8
store ymm9
store ymm10
mov ecx, 4
call .add
vmovdqa [sums + 0], ymm15

vmovdqa ymm15, [sums + 32]
%assign slot 0
load_inputs
; Both results stay.
vpmaddwd ymm6, ymm0, ymm4
vpmaddwd ymm7, ymm1, ymm5
vpaddd ymm8, ymm6, ymm7

; Only the first one, or only the second one stays.
vpmaddwd ymm9, ymm2, ymm4
vpmaddwd ymm10, ymm3, ymm5
vpaddd ymm10, ymm9, ymm10
vpmaddwd ymm11, ymm2, ymm5
vpmaddwd ymm12, ymm3, ymm4
vpaddd ymm11, ymm11, ymm12
store ymm6
store ymm7
store ymm8
store ymm9
store ymm10
store ymm11
store ymm12

; A result is added to itself.
vpmaddwd ymm6, ymm0, ymm5
vpaddd ymm6, ymm6, ymm6

; Sum and difference
vpmaddwd ymm7, ymm1, ymm4
vpmaddwd ymm8, ymm2, ymm5
vpaddd ymm9, ymm7, ymm8
vpsubd ymm7, ymm7, ymm8
vpmaddwd ymm8, ymm3, ymm4
vpsubd ymm8, ymm9, ymm8

; One result in two sums
vpmaddwd ymm10, ymm0, ymm4
vpmaddwd ymm11, ymm1, ymm5
vpmaddwd ymm12, ymm2, ymm5
vpaddd ymm11, ymm10, ymm11
vpaddd ymm12, ymm10, ymm12
vpaddd ymm10, ymm11, ymm12
store ymm6
store ymm7
store ymm8
store ymm9
store ymm10
store ymm11
store ymm12

; Sums of 16-bit elements
vpmaddwd ymm6, ymm0, ymm4
vpmaddwd ymm7, ymm1, ymm5
vpaddw ymm6, ymm6, ymm7

; PHADDD joins neighbors too.
vphaddd ymm7, ymm2, ymm3
vpmaddwd ymm8, ymm1, ymm4
vpaddd ymm7, ymm7, ymm8
vpmaddwd ymm8, ymm1, ymm5
vphaddd ymm9, ymm0, ymm3
vpaddd ymm8, ymm9, ymm8

; Memory accesses in between, with and without the results
vpmaddwd ymm9, ymm0, [c0]
vpmaddwd ymm10, ymm1, [c1]
vpaddd ymm9, ymm9, ymm10
vpmaddwd ymm10, ymm2, [c0]
store ymm9
vpaddd ymm9, ymm9, ymm10
vpmaddwd ymm10, ymm3, ymm5
store ymm10
vpaddd ymm9, ymm10, ymm9
vpxor ymm10, ymm10, ymm10

; The registers of the factors change in between.
vpmaddwd ymm11, ymm0, ymm4
vpmaddwd ymm12, ymm1, ymm5
vmovdqa ymm1, ymm2
vpaddd ymm5, ymm5, ymm4
vpaddd ymm11, ymm11, ymm12
vpmaddwd ymm12, ymm3, ymm4
vmovdqa ymm3, ymm0
vpxor ymm4, ymm4, ymm4
vpaddd ymm12, ymm11, ymm12
store ymm1
store ymm3
store ymm4
store ymm5
store ymm6
store ymm7
store ymm8
store ymm9
store ymm10
store ymm11
store ymm12
mov ecx, 27
call .add
vmovdqa [sums + 32], ymm15

vmovdqa ymm15, [sums + 64]
%assign slot 0
load_inputs
; Only the lower halves
vpmaddwd xmm6, xmm0, xmm4
vpmaddwd xmm7, xmm1, xmm5
vpaddd xmm6, xmm6, xmm7

; The upper half of one result is zero.
vpmaddwd ymm8, ymm2, ymm4
vpmaddwd xmm7, xmm3, xmm5
vpaddd ymm8, ymm8, ymm7
vpmaddwd ymm9, ymm0, ymm5
vpmaddwd ymm7, ymm1, ymm4
vpaddd xmm9, xmm9, xmm7

; The addition keeps the upper half.
vpmaddwd ymm10, ymm2, ymm5
vpmaddwd ymm7, ymm3, ymm4
paddd xmm10, xmm7
vmovdqa ymm11, ymm0
pmaddwd xmm11, xmm4
vpmaddwd ymm7, ymm1, ymm5
vpaddd ymm11, ymm11, ymm7
vpmaddwd ymm12, ymm2, ymm4
vmovdqa ymm7, ymm3
pmaddwd xmm7, xmm5
vpaddd ymm12, ymm7, ymm12
vpxor ymm7, ymm7, ymm7
store ymm6
store ymm8
store ymm9
store ymm10
store ymm11
store ymm12
mov ecx, 6
call .add
vmovdqa [sums + 64], ymm15

vmovdqa ymm15, [sums + 96]
%assign slot 0
load_inputs
vmovdqa ymm6, ymm0
vmovdqa ymm7, ymm0
vmovdqa ymm8, ymm0
vmovdqa ymm9, ymm0
vmovdqa ymm10, ymm0
vmovdqa ymm11, ymm0
vmovdqa ymm12, ymm0
; Two results
movdqa xmm6, xmm0
movdqa xmm7, xmm1
pmaddwd xmm6, xmm4
pmaddwd xmm7, xmm5
paddd xmm6, xmm7

; Four, with the sum on both sides
movdqa xmm8, xmm0
pmaddwd xmm8, xmm5
movdqa xmm7, xmm1
pmaddwd xmm7, xmm4
paddd xmm7, xmm8
movdqa xmm8, xmm2
pmaddwd xmm8, xmm4
paddd xmm8, xmm7
movdqa xmm7, xmm3
pmaddwd xmm7, xmm5
paddd xmm8, xmm7

; With memory accesses
movdqa xmm9, xmm2
movdqa xmm7, xmm3
pmaddwd xmm9, [c0]
pmaddwd xmm7, [c1]
paddd xmm9, xmm7
movdqa xmm7, xmm0
store ymm9
pmaddwd xmm7, [c1]
paddd xmm9, xmm7

; The second result stays, and then the first one.
movdqa xmm10, xmm1
pmaddwd xmm10, xmm4
movdqa xmm11, xmm2
pmaddwd xmm11, xmm5
paddd xmm10, xmm11
movdqa xmm12, xmm3
pmaddwd xmm12, xmm4
movdqa xmm7, xmm12
pmaddwd xmm0, xmm5
paddd xmm12, xmm0

; The factors are overwritten.
pmaddwd xmm1, xmm4
pmaddwd xmm4, xmm5
pmaddwd xmm5, xmm3
paddd xmm1, xmm4
paddd xmm5, xmm1
pxor xmm4, xmm4
store ymm0
store ymm1
store ymm4
store ymm5
store ymm6
store ymm7
store ymm8
store ymm9
store ymm10
store ymm11
store ymm12
mov ecx, 12
call .add
vmovdqa [sums + 96], ymm15

add rsi, 64
dec r8d
jnz .coefficient_loop

add rdx, 128
dec r9d
jnz .data_loop

vmovdqa ymm15, [sums]
call .fold
mov rbx, rax
vmovdqa ymm15, [sums + 32]
call .fold
xchg rbx, rax
mov r13, rax
vmovdqa ymm15, [sums + 64]
call .fold
mov rbp, rax
vmovdqa ymm15, [sums + 96]
call .fold
mov r12, rax
mov rax, r13
hlt

; Adds ecx results to the sum in ymm15 and rotates it left by one bit before each of them.
.add:
mov rax, rdi
.add_loop:
vpslld ymm14, ymm15, 1
vpsrld ymm15, ymm15, 31
vpor ymm15, ymm15, ymm14
vpaddd ymm15, ymm15, [rax]
add rax, 32
dec ecx
jnz .add_loop
ret

; RAX = the sum of the four 64-bit parts of ymm15, in 32-bit elements
.fold:
vextracti128 xmm14, ymm15, 1
vpaddd xmm15, xmm15, xmm14
vpsrldq xmm14, xmm15, 8
vpaddd xmm15, xmm15, xmm14
vmovq rax, xmm15
ret

align 32
.data:
  dq 0x8000800080008000, 0x8000800080008000
  dq 0x8000800080008000, 0x8000800080008000
  dq 0x42b7c2d89d082a94, 0x360ce87107e38862
  dq 0x691db7dc0ad7ff2b, 0xa090bcb96e58bc12
  dq 0x7fffffff80000001, 0xffff0001ffff0000
  dq 0x7fff7fff00000000, 0x0000800100017fff
  dq 0x8f8d13da322a3a64, 0x846fe89c93bd37a9
  dq 0x3348a879fc3d364c, 0x0bc9d51c11e655c4
  dq 0x800000007fff7fff, 0x0001800000007fff
  dq 0x800180000000ffff, 0x7fffffffffff8000
  dq 0x6e97eb64ee872612, 0x54d733817a56342e
  dq 0x7a23d354d4afe306, 0x0c37911a99d1d997
  dq 0x7fff7fff7fff7fff, 0x7fff7fff7fff7fff
  dq 0x7fff7fff7fff7fff, 0x7fff7fff7fff7fff
  dq 0x7fff80007fff8000, 0x7fff80007fff8000
  dq 0x7fff80007fff8000, 0x7fff80007fff8000

align 32
.coefficients:
  ; the smallest words: one PMADDWD returns 0x80000000
  dq 0x8000800080008000, 0x8000800080008000
  dq 0x8000800080008000, 0x8000800080008000
  dq 0x8000800080008000, 0x8000800080008000
  dq 0x8000800080008000, 0x8000800080008000
  ; coefficients of a filter
  dq 0x003a0011fffb0040, 0x003a0011fffb0040
  dq 0x003a0011fffb0040, 0x003a0011fffb0040
  dq 0x0000ffff0004fff6, 0x0000ffff0004fff6
  dq 0x0000ffff0004fff6, 0x0000ffff0004fff6
  ; extremes, other words
  dq 0x000180017fff0000, 0x7fff7fffffff0000
  dq 0x0001800180000000, 0x7fff800000010000
  dq 0x480cc1ad028be6f1, 0xd729d8e6580f68cd
  dq 0x1f732c87985af58d, 0xd0a395d2e909c1fe
  ; other words, extremes
  dq 0xd615c652ae8c9ab2, 0x4a876fc42d8e82f4
  dq 0x1203e28e3dec38bd, 0x8d28d015f07e3884
  dq 0x80007fff80007fff, 0x80007fff80007fff
  dq 0x80007fff80007fff, 0x80007fff80007fff
