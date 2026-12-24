%ifdef CONFIG
{
  "RegData": {
    "RAX": "0xe7f11fa25d495f40",
    "RBX": "0xe921d596ebd508fa",
    "RBP": "0x5af0d528a2e3ae75",
    "R12": "0x9a92b343db9189b4"
  },
  "HostFeatures": ["AVX"]
}
%endif

; PMADDUBSW and then PMADDWD with ones is a dot product of bytes, if the first one doesn't saturate. If a block has many pairs
; like that, it checks the coefficients and the words once. This uses coefficients that can and can't saturate with words that are
; and aren't all ones, and each result goes into a sum: RAX has 256-bit instructions, RBX has cases that need the result of PMADDUBSW
; too or that change a source in between, RBP mixes 256-bit, 128-bit and legacy SSE instructions, and R12 has only legacy SSE.

%define results rdi
%define sums rdi + 0x400

; Stores a register in the next slot.
%macro store 1
  vmovdqa [results + slot * 32], %1
%assign slot slot + 1
%endmacro

; Data in ymm0-3, words in ymm4, coefficients in ymm5
%macro load_inputs 0
  vmovdqa ymm0, [rdx]
  vmovdqa ymm1, [rdx + 32]
  vmovdqa ymm2, [rdx + 64]
  vmovdqa ymm3, [rdx + 96]
  vmovdqa ymm4, [r10]
  vmovdqa ymm5, [rsi]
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
lea r10, [rel .words]
mov r11d, 4

.word_loop:

vmovdqa ymm15, [sums]
%assign slot 0
load_inputs
; Two at once, with the checks between the two instructions of the second pair
vpmaddubsw ymm9, ymm3, ymm5
vpmaddubsw ymm10, ymm0, ymm5
vpmaddwd ymm9, ymm9, ymm4
vpmaddwd ymm10, ymm10, ymm4

; The usual order, and with the operands of PMADDWD swapped
vpmaddubsw ymm6, ymm0, ymm5
vpmaddwd ymm6, ymm6, ymm4
vpmaddubsw ymm7, ymm1, ymm5
vpmaddwd ymm7, ymm4, ymm7

; The result overwrites the data.
vmovdqa ymm8, ymm2
vpmaddubsw ymm8, ymm8, ymm5
vpmaddwd ymm8, ymm8, ymm4

; The coefficients are the data too.
vpmaddubsw ymm11, ymm5, ymm5
vpmaddwd ymm11, ymm11, ymm4
store ymm6
store ymm7
store ymm8
store ymm9
store ymm10
store ymm11
jmp .add_256

align 16
.add_256:
mov ecx, 6
call .add
vmovdqa [sums + 0], ymm15

vmovdqa ymm15, [sums + 32]
%assign slot 0
load_inputs
; The register of the data changes in between.
vpmaddubsw ymm13, ymm3, ymm5
vmovdqa ymm3, ymm2
vpmaddwd ymm13, ymm13, ymm4

; PMADDWD writes to another register.
vpmaddubsw ymm6, ymm0, ymm5
vpmaddwd ymm7, ymm6, ymm4

; Another instruction reads the result in between.
vpmaddubsw ymm8, ymm1, ymm5
vpaddd ymm9, ymm8, ymm8
vpmaddwd ymm8, ymm8, ymm4

; Memory accesses in between, with and without the result
vpmaddubsw ymm10, ymm2, ymm5
store ymm10
vpmaddwd ymm10, ymm10, ymm4
vpmaddubsw ymm11, ymm1, ymm5
store ymm0
vpmaddwd ymm11, ymm11, ymm4

; Both operands of PMADDWD are the result.
vpmaddubsw ymm12, ymm0, ymm5
vpmaddwd ymm12, ymm12, ymm12

; The register of the coefficients changes in between.
vpmaddubsw ymm14, ymm1, ymm5
vmovdqa ymm5, ymm2
vpmaddwd ymm14, ymm14, ymm4

; PMADDWD overwrites the words.
vpmaddubsw ymm3, ymm1, ymm2
vpmaddwd ymm4, ymm3, ymm4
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
store ymm13
store ymm14
jmp .add_other_uses

align 16
.add_other_uses:
mov ecx, 14
call .add
vmovdqa [sums + 32], ymm15

vmovdqa ymm15, [sums + 64]
%assign slot 0
load_inputs
; Only the lower halves, then all
vpmaddubsw xmm6, xmm0, xmm5
vpmaddwd xmm6, xmm6, xmm4
vpmaddubsw ymm7, ymm1, ymm5
vpmaddwd ymm7, ymm7, ymm4

; PMADDWD clears the upper half.
vpmaddubsw ymm8, ymm2, ymm5
vpmaddwd xmm8, xmm8, xmm4

; PMADDWD keeps the upper half.
vpmaddubsw ymm9, ymm3, ymm5
pmaddwd xmm9, xmm4
vmovdqa ymm10, ymm0
pmaddubsw xmm10, xmm5
pmaddwd xmm10, xmm4

; PMADDUBSW wrote only the lower half.
vmovdqa ymm11, ymm1
pmaddubsw xmm11, xmm5
vpmaddwd ymm11, ymm11, ymm4
vpmaddubsw xmm12, xmm2, xmm5
vpmaddwd ymm12, ymm12, ymm4

; The words are in the destination.
vmovdqa ymm13, ymm4
vpmaddubsw ymm14, ymm3, ymm5
pmaddwd xmm13, xmm14
store ymm6
store ymm7
store ymm8
store ymm9
store ymm10
store ymm11
store ymm12
store ymm13
store ymm14
jmp .add_mixed

align 16
.add_mixed:
mov ecx, 9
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
movdqa xmm6, xmm0
pmaddubsw xmm6, xmm5
pmaddwd xmm6, xmm4
movdqa xmm7, xmm1
pmaddubsw xmm7, xmm5
pmaddwd xmm7, xmm4
movdqa xmm8, xmm2
pmaddubsw xmm8, xmm5
movdqa xmm9, xmm8
pmaddwd xmm8, xmm4
movdqa xmm10, xmm3
pmaddubsw xmm10, xmm5
paddd xmm9, xmm10
pmaddwd xmm10, xmm4
movdqa xmm11, xmm0
pmaddubsw xmm11, xmm5
pmaddwd xmm11, xmm11
store ymm6
store ymm7
store ymm8
store ymm9
store ymm10
store ymm11
jmp .add_sse

align 16
.add_sse:
mov ecx, 6
call .add
vmovdqa [sums + 96], ymm15

add r10, 32
dec r11d
jnz .word_loop

add rsi, 32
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
  dq 0xffffffffffffffff, 0xffffffffffffffff
  dq 0xffffffffffffffff, 0xffffffffffffffff
  dq 0xed0f7b61121e2007, 0x2b02ff967764e1a7
  dq 0x9375a1822ad08eea, 0x22c59437cd37230f
  dq 0x808000010100ff00, 0xff01fffe008080ff
  dq 0x0080007f7f007f7f, 0x8080000000ff0101
  dq 0x00ff00ff00ff00ff, 0x00ff00ff00ff00ff
  dq 0xff00ff00ff00ff00, 0xff00ff00ff00ff00
  dq 0x3bc4d64361e5605a, 0x6b0a9b8a006cd7ca
  dq 0x84e26d4a1533c95f, 0x6a2e2625c597a804
  dq 0x8080808080808080, 0x8080808080808080
  dq 0x7f7f7f7f7f7f7f7f, 0x7f7f7f7f7f7f7f7f
  dq 0xfefffefffffffefe, 0xfefefefefffefeff
  dq 0xfefefefffefffffe, 0xfffffffffffefffe
  dq 0x6c8f25f574402359, 0x1e7fe4d289230868
  dq 0x46b92f43bc905a17, 0x9fb7f3091147a9e6

align 32
.coefficients:
  ; no pair can saturate
  dq 0x80000080017f4040, 0x04ffff81c0c08101
  dq 0x11fbf63a01ff0101, 0x64e41c647f000000
  ; 129 in the lower half
  dq 0x11fbf63a01ff0101, 0x64e41c64027f0000
  dq 0x80000080017f4040, 0x04ffff81c0c08101
  ; -129 in the upper half
  dq 0x11fbf63a01ff0101, 0x64e41c647f000000
  dq 0x11fbf63a01ffff80, 0x64e41c647f000000
  ; extremes
  dq 0x7f80807f80807f7f, 0xc0bf037e80818180
  dq 0x808181807e03bfc0, 0x7f7f80807f80807f

align 32
.words:
  ; ones
  dq 0x0001000100010001, 0x0001000100010001
  dq 0x0001000100010001, 0x0001000100010001
  ; the last word of the lower half is 0x8001
  dq 0x0001000100010001, 0x8001000100010001
  dq 0x0001000100010001, 0x0001000100010001
  ; the first word of the upper half is 0
  dq 0x0001000100010001, 0x0001000100010001
  dq 0x0001000100010000, 0x0001000100010001
  ; other words
  dq 0x8000800080007fff, 0x00010002ffffffff
  dq 0x305ff35e61e7eee7, 0x50e7ca152e489be4
