%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify FoldVectorBitwise (VBSL bsl/bit/bif and FEAT_SHA3 eor3/bcax) across
; SSE, AVX 128-bit, AVX 256-bit, and MMX 64-bit patterns, register-aliasing
; combinations, and multi-use preservation.

section .data
align 32
vec_a: dq 0x0123456789abcdef, 0xfedcba9876543210, 0x1122334455667788, 0x99aabbccddeeff00
vec_b: dq 0xa5a5a5a55a5a5a5a, 0x3c3c3c3cc3c3c3c3, 0xdeadbeefcafebabe, 0x0f1e2d3c4b5a6978
vec_c: dq 0x13579bdf2468ace0, 0x86420eca97531fdb, 0x55aa55aaaa55aa55, 0x1234567890abcdef
vec_d: dq 0x77777777eeeeeeee, 0x1111111188888888, 0x00ff00ffff00ff00, 0xabcdef0123456789
vec_e: dq 0xfeedfacebeeff00d, 0x0102030405060708, 0x8040201008040201, 0xf0e0d0c0b0a09080
vec_m: dq 0xf0f0f0f00f0f0f0f, 0xff00ff0000ff00ff, 0xaaaaaaaaaaaaaaaa, 0x33333333cccccccc

; Expected 128-bit results:
; eor3(a, b, c) = a ^ b ^ c
exp_eor3:
  dq (0x0123456789abcdef ^ 0xa5a5a5a55a5a5a5a ^ 0x13579bdf2468ace0)
  dq (0xfedcba9876543210 ^ 0x3c3c3c3cc3c3c3c3 ^ 0x86420eca97531fdb)

; eor5(a, b, c, d, e) = a ^ b ^ c ^ d ^ e
exp_eor5:
  dq (0x0123456789abcdef ^ 0xa5a5a5a55a5a5a5a ^ 0x13579bdf2468ace0 ^ 0x77777777eeeeeeee ^ 0xfeedfacebeeff00d)
  dq (0xfedcba9876543210 ^ 0x3c3c3c3cc3c3c3c3 ^ 0x86420eca97531fdb ^ 0x1111111188888888 ^ 0x0102030405060708)

; bcax(c, b, a) = c ^ (b & ~a)  (from pandn xmm_a, xmm_b; pxor xmm_a, xmm_c)
exp_bcax:
  dq (0x13579bdf2468ace0 ^ (0xa5a5a5a55a5a5a5a & ~0x0123456789abcdef))
  dq (0x86420eca97531fdb ^ (0x3c3c3c3cc3c3c3c3 & ~0xfedcba9876543210))

; bsl(m, a, b) = (a & m) | (b & ~m)
exp_bsl:
  dq ((0x0123456789abcdef & 0xf0f0f0f00f0f0f0f) | (0xa5a5a5a55a5a5a5a & ~0xf0f0f0f00f0f0f0f))
  dq ((0xfedcba9876543210 & 0xff00ff0000ff00ff) | (0x3c3c3c3cc3c3c3c3 & ~0xff00ff0000ff00ff))

; bsl_inv(m, a, b) = (b & m) | (a & ~m) = ((a ^ b) & ~m) ^ b
exp_bsl_inv:
  dq ((0xa5a5a5a55a5a5a5a & 0xf0f0f0f00f0f0f0f) | (0x0123456789abcdef & ~0xf0f0f0f00f0f0f0f))
  dq ((0x3c3c3c3cc3c3c3c3 & 0xff00ff0000ff00ff) | (0xfedcba9876543210 & ~0xff00ff0000ff00ff))

section .text
xor r15, r15 ; error accumulator (must remain 0)

; Helper macro: compare xmm0 with [mem], set bit in r15 on mismatch
%macro CHECK_XMM0 2
  pcmpeqb xmm0, [rel %1]
  pmovmskb eax, xmm0
  cmp eax, 0xffff
  je %%ok
  or r15, %2
%%ok:
%endmacro

; 1. SSE EOR3: pxor + pxor
movdqa xmm0, [rel vec_a]
movdqa xmm1, [rel vec_b]
movdqa xmm2, [rel vec_c]
pxor xmm0, xmm1
pxor xmm0, xmm2
CHECK_XMM0 exp_eor3, (1 << 0)

; 2. SSE 5-way XOR chain -> 2x EOR3
movdqa xmm0, [rel vec_a]
movdqa xmm1, [rel vec_b]
movdqa xmm2, [rel vec_c]
movdqa xmm3, [rel vec_d]
movdqa xmm4, [rel vec_e]
pxor xmm0, xmm1
pxor xmm0, xmm2
pxor xmm0, xmm3
pxor xmm0, xmm4
CHECK_XMM0 exp_eor5, (1 << 1)

; 3. SSE BCAX: pandn + pxor
movdqa xmm0, [rel vec_a]
movdqa xmm1, [rel vec_b]
movdqa xmm2, [rel vec_c]
pandn xmm0, xmm1
pxor xmm0, xmm2
CHECK_XMM0 exp_bcax, (1 << 2)

; 4. SSE VBSL (pand + pandn + por), dst == true
movdqa xmm0, [rel vec_a]
movdqa xmm1, [rel vec_b]
movdqa xmm2, [rel vec_m]
movdqa xmm3, xmm2
pand xmm0, xmm2
pandn xmm3, xmm1
por xmm0, xmm3
CHECK_XMM0 exp_bsl, (1 << 3)

; 5. SSE VBSL (pand + pandn + pxor), dst == mask
movdqa xmm0, [rel vec_m]
movdqa xmm1, [rel vec_a]
movdqa xmm2, [rel vec_b]
movdqa xmm3, xmm1
pand xmm3, xmm0
pandn xmm0, xmm2
pxor xmm0, xmm3
CHECK_XMM0 exp_bsl, (1 << 4)

; 6. SSE VBSL (pxor + pand + pxor), dst == false (bit)
movdqa xmm0, [rel vec_b]
movdqa xmm1, [rel vec_a]
movdqa xmm2, [rel vec_m]
movdqa xmm3, xmm1
pxor xmm3, xmm0
pand xmm3, xmm2
pxor xmm0, xmm3
CHECK_XMM0 exp_bsl, (1 << 5)

; 7. SSE VBSL (pxor + pandn + pxor), inverted mask (bif)
movdqa xmm0, [rel vec_b]
movdqa xmm1, [rel vec_a]
movdqa xmm2, [rel vec_m]
movdqa xmm3, xmm1
pxor xmm3, xmm0
movdqa xmm4, xmm2
pandn xmm4, xmm3
pxor xmm0, xmm4
CHECK_XMM0 exp_bsl_inv, (1 << 6)

; 8. AVX VBSL with disjoint dst (mov + bsl)
vmovdqa xmm1, [rel vec_a]
vmovdqa xmm2, [rel vec_b]
vmovdqa xmm3, [rel vec_m]
vpand xmm4, xmm1, xmm3
vpandn xmm5, xmm3, xmm2
vpor xmm0, xmm4, xmm5
CHECK_XMM0 exp_bsl, (1 << 7)

; 9. AVX EOR3 + BCAX
vmovdqa xmm1, [rel vec_a]
vmovdqa xmm2, [rel vec_b]
vmovdqa xmm3, [rel vec_c]
vpxor xmm4, xmm1, xmm2
vpxor xmm0, xmm4, xmm3
CHECK_XMM0 exp_eor3, (1 << 8)

vpandn xmm4, xmm1, xmm2
vpxor xmm0, xmm3, xmm4
CHECK_XMM0 exp_bcax, (1 << 9)

; 10. Multi-use intermediate must preserve both outputs
movdqa xmm0, [rel vec_a]
movdqa xmm1, [rel vec_b]
movdqa xmm2, [rel vec_c]
movdqa xmm3, [rel vec_d]
pxor xmm0, xmm1         ; xmm0 = a ^ b (used twice!)
movdqa xmm4, xmm0
pxor xmm4, xmm2         ; xmm4 = a ^ b ^ c
pxor xmm0, xmm3         ; xmm0 = a ^ b ^ d
movdqa xmm5, xmm0
movdqa xmm0, xmm4
CHECK_XMM0 exp_eor3, (1 << 10)
movdqa xmm6, [rel vec_a]
pxor xmm6, [rel vec_b]
pxor xmm6, [rel vec_d]
pcmpeqb xmm5, xmm6
pmovmskb eax, xmm5
cmp eax, 0xffff
je .ok11
or r15, (1 << 11)
.ok11:

; 11. Self-masked copy blend (regression test: OldMask reused as VBSL true input
; must NOT delete the movdqa store feeding it)
movdqa xmm0, [rel vec_a]
movdqa xmm1, [rel vec_b]
movdqa xmm2, [rel vec_d]  ; stale distinct value in xmm2 before overwrite
movdqa xmm2, xmm0         ; xmm2 = a
pand xmm2, xmm2           ; xmm2 = a & a
movdqa xmm3, xmm0         ; xmm3 = a
pandn xmm3, xmm1          ; xmm3 = b & ~a
por xmm2, xmm3            ; xmm2 = (a & a) | (b & ~a) = a | b
pxor xmm3, xmm3
movdqa xmm4, [rel vec_a]
por xmm4, [rel vec_b]
pcmpeqb xmm2, xmm4
pmovmskb eax, xmm2
cmp eax, 0xffff
je .ok11b
or r15, (1 << 13)
.ok11b:

; 12. 64-bit MMX VBSL (pand + pandn + por)
movq mm0, [rel vec_a]
movq mm1, [rel vec_b]
movq mm2, [rel vec_m]
movq mm3, mm2
pand mm0, mm2
pandn mm3, mm1
por mm0, mm3
movq rax, mm0
emms
mov rbx, [rel exp_bsl]
cmp rax, rbx
je .ok12
or r15, (1 << 12)
.ok12:

mov rax, r15
hlt
