%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify post-RA LoadContext pairing (LoadContextPair / ldp) across ascending
; and descending adjacent YMM high-half loads, non-adjacent pairs, single-load
; same-register operands, high YMM14/YMM15 boundary offsets, and AVX2 chains.

section .data
align 32
vec1: dd 100, 200, 300, 400, 1000, 2000, 3000, 4000
vec2: dd  15,  25,  35,  45,  150,  250,  350,  450
vec3: dd   7,  11,  13,  17,   70,  110,  130,  170

; Expected results (32-bit lanes):
; sub12 = vec1 - vec2 (ascending ymm1, ymm2)
exp_sub12: dd  85, 175, 265, 355,  850, 1750, 2650, 3550
; sub21 = vec2 - vec1 (descending ymm2, ymm1 - non-commutative!)
exp_sub21: dd -85, -175, -265, -355, -850, -1750, -2650, -3550
; sub13 = vec1 - vec3 (non-adjacent ymm1, ymm3)
exp_sub13: dd  93, 189, 287, 383,  930, 1890, 2870, 3830
; add11 = vec1 + vec1 (same register ymm1, ymm1)
exp_add11: dd 200, 400, 600, 800, 2000, 4000, 6000, 8000
; fma_chain = (vec1 - vec2) ^ (vec2 - vec3)
exp_xor_sub:
  dd (85 ^ 8), (175 ^ 14), (265 ^ 22), (355 ^ 28)
  dd (850 ^ 80), (1750 ^ 140), (2650 ^ 220), (3550 ^ 280)

section .text
xor eax, eax

; Helper macro: compare ymm0 against [rel expected], set bit N in eax on mismatch.
%macro CHECK_YMM0 2
  vpcmpeqd ymm7, ymm0, [rel %1]
  vpmovmskb edx, ymm7
  cmp edx, -1
  je %%ok
  or eax, (1 << %2)
%%ok:
%endmacro

; Load inputs into ymm1, ymm2, ymm3, ymm14, ymm15
vmovdqa ymm1, [rel vec1]
vmovdqa ymm2, [rel vec2]
vmovdqa ymm3, [rel vec3]
vmovdqa ymm14, [rel vec1]
vmovdqa ymm15, [rel vec2]

; Case 0: Ascending adjacent LoadContext (ymm1=#208, ymm2=#224 -> ldp q [x28, #208])
vpsubd ymm0, ymm1, ymm2
CHECK_YMM0 exp_sub12, 0

; Case 1: Descending adjacent LoadContext (ymm2=#224, ymm1=#208 -> swapped ldp q [x28, #208])
; Non-commutative subtraction ensures operand order is preserved after swapping.
vpsubd ymm0, ymm2, ymm1
CHECK_YMM0 exp_sub21, 1

; Case 2: Non-adjacent LoadContext (ymm1=#208, ymm3=#240 -> must stay separate ldr q)
vpsubd ymm0, ymm1, ymm3
CHECK_YMM0 exp_sub13, 2

; Case 3: Same-register operands (RegCache emits a single LoadContext for ymm1)
vpaddd ymm0, ymm1, ymm1
CHECK_YMM0 exp_add11, 3

; Case 4: High boundary ascending (ymm14=#416, ymm15=#432 -> ldp q [x28, #416])
vpsubd ymm0, ymm14, ymm15
CHECK_YMM0 exp_sub12, 4

; Case 5: High boundary descending (ymm15=#432, ymm14=#416 -> swapped ldp q [x28, #416])
vpsubd ymm0, ymm15, ymm14
CHECK_YMM0 exp_sub21, 5

; Case 6: Multi-instruction chain mixing ascending, descending, and cross-instruction loads
vmovdqa ymm8, [rel vec1]
vmovdqa ymm9, [rel vec2]
vmovdqa ymm10, [rel vec3]
vpsubd ymm4, ymm8, ymm9
vpsubd ymm5, ymm9, ymm10
vpxor ymm0, ymm4, ymm5
CHECK_YMM0 exp_xor_sub, 6

; Case 7: Descending order in second op of chain (ymm5 ^ ymm4)
vpxor ymm0, ymm5, ymm4
CHECK_YMM0 exp_xor_sub, 7

hlt
