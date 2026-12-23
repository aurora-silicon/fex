%ifdef CONFIG
{
  "RegData": {
    "RAX": "0xffffffffffffffff",
    "RBX": "0x001e00240048004e",
    "RBP": "0x00480042003c0042",
    "R12": "0x0030002c00380034",
    "R13": "0x0038004000340020"
  },
  "HostFeatures": ["AVX"]
}
%endif

; With many uses of the same coefficients in a block, PMADDUBSW checks once if any pair can saturate. All results are compared with
; a sum in 32 bits that PACKSSDW saturates.
; Results: RAX is all ones if every result was right. The others count the saturated results in each 16-bit element.

; The coefficients have pairs with sums of the two magnitudes of 128, which can't saturate, and of 129, which can, in either half of the register.

%define results rdi
%define coefficients rdi + 0x200

; Stores the result of an instruction in the next slot.
%macro store 1
  vmovdqa [results + slot * 32], %1
%assign slot slot + 1
%endmacro

; Uses the coefficients in ymm5 with the data in ymm0-3 and as the unsigned operand.
%macro use256 0
  vpmaddubsw ymm8, ymm0, ymm5
  store ymm8
  vpmaddubsw ymm8, ymm1, ymm5
  store ymm8
  vpmaddubsw ymm8, ymm2, ymm5
  store ymm8
  vpmaddubsw ymm8, ymm3, ymm5
  store ymm8
  vpmaddubsw ymm8, ymm5, ymm5
  store ymm8
%endmacro

%macro use128 0
  vpmaddubsw xmm8, xmm0, xmm5
  store ymm8
  vpmaddubsw xmm8, xmm1, xmm5
  store ymm8
  vpmaddubsw xmm8, xmm2, xmm5
  store ymm8
  vpmaddubsw xmm8, xmm3, xmm5
  store ymm8
  vpmaddubsw xmm8, xmm5, xmm5
  store ymm8
%endmacro

%macro sse 1
  movdqa xmm8, %1
  pmaddubsw xmm8, xmm5
  store ymm8
%endmacro

; Compares the result in the next slot with the exact one.
%macro compare 2 ; unsigned, signed
  vmovdqa ymm6, %1
  vmovdqa ymm7, %2
  vpsllw ymm8, ymm6, 8
  vpsrlw ymm8, ymm8, 8
  vpsrlw ymm9, ymm6, 8
  vpsllw ymm10, ymm7, 8
  vpsraw ymm10, ymm10, 8
  vpsraw ymm11, ymm7, 8
  vpunpcklwd ymm6, ymm8, ymm9
  vpunpckhwd ymm8, ymm8, ymm9
  vpunpcklwd ymm7, ymm10, ymm11
  vpunpckhwd ymm10, ymm10, ymm11
  vpmaddwd ymm6, ymm6, ymm7
  vpmaddwd ymm8, ymm8, ymm10
  vpackssdw ymm6, ymm6, ymm8
  vpcmpeqw ymm7, ymm6, [results + slot * 32]
  vpand ymm15, ymm15, ymm7
  vpcmpeqw ymm7, ymm6, ymm13
  vpsubw ymm14, ymm14, ymm7
  vpcmpeqw ymm7, ymm6, ymm12
  vpsubw ymm14, ymm14, ymm7
%assign slot slot + 1
%endmacro

; Compares the results of use256, or one like it, with these coefficients in memory.
%macro compare_all 1
  compare ymm0, %1
  compare ymm1, %1
  compare ymm2, %1
  compare ymm3, %1
  compare %1, %1
%endmacro

mov rdi, 0xe0000000
vpcmpeqw ymm15, ymm15, ymm15
vpxor ymm14, ymm14, ymm14
vpsrlw ymm13, ymm15, 1  ; 0x7fff
vpsllw ymm12, ymm15, 15 ; 0x8000

lea rdx, [rel .data]
mov r9d, 2

.data_loop:
vmovdqa ymm0, [rdx]
vmovdqa ymm1, [rdx + 32]
vmovdqa ymm2, [rdx + 64]
vmovdqa ymm3, [rdx + 96]
lea rsi, [rel .coefficients]
mov r8d, 12

.loop:
%assign slot 0
vmovdqa ymm5, [rsi]
use256

; Only the lower half changes. The upper half keeps its value.
movdqa xmm5, [rsi + 32]
vmovdqa [coefficients], ymm5
use256
jmp .compare1

align 16
.compare1:
%assign slot 0
compare_all [rsi]
compare_all [coefficients]

; 128-bit uses first, then both halves
%assign slot 0
vmovdqa ymm5, [coefficients]
vmovdqa xmm6, xmm5
vmovdqa [coefficients + 32], ymm6
use128
use256
jmp .compare2

align 16
.compare2:
%assign slot 0
compare_all [coefficients + 32]
compare_all [coefficients]

; Legacy SSE, and then coefficients that the last use overwrites
%assign slot 0
vmovdqa ymm5, [coefficients]
vpxor ymm8, ymm8, ymm8
sse xmm0
sse xmm1
sse xmm2
sse xmm3
sse xmm5
vmovdqa ymm5, [rsi]
vpmaddubsw ymm4, ymm0, ymm5
vpmaddubsw ymm6, ymm1, ymm5
vpmaddubsw ymm7, ymm2, ymm5
vpmaddubsw ymm8, ymm3, ymm5
vpmaddubsw ymm5, ymm5, ymm5
store ymm4
store ymm6
store ymm7
store ymm8
store ymm5
jmp .compare3

align 16
.compare3:
%assign slot 0
compare_all [coefficients + 32]
compare_all [rsi]

add rsi, 32
dec r8d
jnz .loop

add rdx, 128
dec r9d
jnz .data_loop

vextracti128 xmm0, ymm15, 1
vpand xmm0, xmm0, xmm15
vpsrldq xmm1, xmm0, 8
vpand xmm0, xmm0, xmm1
vmovq rax, xmm0
vmovdqa [results], ymm14
mov rbx, [results]
mov rbp, [results + 8]
mov r12, [results + 16]
mov r13, [results + 24]
hlt

align 32
.data:
  dq 0xffffffffffffffff, 0xffffffffffffffff
  dq 0xffffffffffffffff, 0xffffffffffffffff
  dq 0x00ff00ff00ff00ff, 0x00ff00ff00ff00ff
  dq 0x00ff00ff00ff00ff, 0x00ff00ff00ff00ff
  dq 0xff00ff00ff00ff00, 0xff00ff00ff00ff00
  dq 0xff00ff00ff00ff00, 0xff00ff00ff00ff00
  dq 0x2593e5affd99297c, 0x14d7fa4daf54d63c
  dq 0x2f23e9feb3aea027, 0xc591e49e1f21f28a
  dq 0x00fe017f80007fff, 0x8001ff017f010080
  dq 0x7ffe808001008080, 0xff7f80ff7ffe8001
  dq 0x77764d5a2a4d76c2, 0xd64a0290865df806
  dq 0xcccbc8e91b40a3bd, 0x6a22611fcdf635c9
  dq 0x8080808080808080, 0x8080808080808080
  dq 0x7f7f7f7f7f7f7f7f, 0x7f7f7f7f7f7f7f7f
  dq 0xfefefefefffefeff, 0xfffefffefefefffe
  dq 0xfffffffefeffffff, 0xfffffffefefeffff

align 32
.coefficients:
  ; no unsafe pair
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
  ; -129 in the last pair
  dq 0x80000080017f4040, 0x04ffff81c0c08101
  dq 0x11fbf63a01ff0101, 0x80ff1c647f000000
  ; random
  dq 0x1dbb302518ca4da5, 0x2e7b23d6de2c136d
  dq 0x7119cb1f723f1ed9, 0x5c9d3c49d6944417
  ; -128 everywhere
  dq 0x8080808080808080, 0x8080808080808080
  dq 0x8080808080808080, 0x8080808080808080
  ; no unsafe pair
  dq 0x11fbf63a01ff0101, 0x64e41c647f000000
  dq 0x11fbf63a01ff0101, 0x64e41c647f000000
  ; zero
  dq 0x0000000000000000, 0x0000000000000000
  dq 0x0000000000000000, 0x0000000000000000
  ; random in the lower half
  dq 0xfe691e2031be6034, 0x5c7f99b9e8eea0da
  dq 0x80000080017f4040, 0x04ffff81c0c08101
  ; extremes in the upper half
  dq 0x80000080017f4040, 0x04ffff81c0c08101
  dq 0x7f80807f80807f7f, 0xc0bf037e80818180
  ; 128 in all pairs
  dq 0x4040404040404040, 0x4040404040404040
  dq 0x4040404040404040, 0x4040404040404040
  ; the first ones again
  dq 0x80000080017f4040, 0x04ffff81c0c08101
  dq 0x11fbf63a01ff0101, 0x64e41c647f000000
