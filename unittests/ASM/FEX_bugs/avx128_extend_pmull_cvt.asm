%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0"
  }
}
%endif

; Verify 256-bit AVX2 VPMOVSX*/VPMOVZX*, VPMULDQ/VPMULUDQ, VCVTPD2PS,
; VCVTPD2DQ, and VCVTTPD2DQ (register, memory, self-aliasing, overflow/NaN,
; and upper-128 zeroing) across all host feature matrices.

lea rdx, [rel .bytes]
vmovdqu xmm0, [rdx]

; --- 1. vpmovsxbw (reg + mem + self-alias) ---
vpmovsxbw ymm1, xmm0
lea rsi, [rel .exp_sxbw]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_1

vpmovsxbw ymm1, [rdx]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_2

vmovdqu xmm1, [rdx]
vpmovsxbw ymm1, xmm1
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_3

; --- 2. vpmovzxbw ---
vpmovzxbw ymm1, xmm0
lea rsi, [rel .exp_zxbw]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_4

; --- 3. vpmovsxbd & vpmovzxbd (reg + mem) ---
vpmovsxbd ymm1, xmm0
lea rsi, [rel .exp_sxbd]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_5

vpmovsxbd ymm1, [rdx]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_6

vpmovzxbd ymm1, xmm0
lea rsi, [rel .exp_zxbd]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_7

; --- 4. vpmovsxbq & vpmovzxbq (reg + mem + self-alias) ---
vpmovsxbq ymm1, xmm0
lea rsi, [rel .exp_sxbq]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_8

vpmovsxbq ymm1, [rdx]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_9

vmovdqu xmm1, [rdx]
vpmovzxbq ymm1, xmm1
lea rsi, [rel .exp_zxbq]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_10

; --- 5. vpmovsxwd, vpmovzxwd, vpmovsxwq, vpmovzxwq ---
lea rdx, [rel .words]
vmovdqu xmm0, [rdx]

vpmovsxwd ymm1, xmm0
lea rsi, [rel .exp_sxwd]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_11

vpmovzxwd ymm1, [rdx]
lea rsi, [rel .exp_zxwd]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_12

vpmovsxwq ymm1, xmm0
lea rsi, [rel .exp_sxwq]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_13

vpmovzxwq ymm1, [rdx]
lea rsi, [rel .exp_zxwq]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_14

; --- 6. vpmovsxdq & vpmovzxdq ---
lea rdx, [rel .dwords]
vmovdqu xmm0, [rdx]

vpmovsxdq ymm1, xmm0
lea rsi, [rel .exp_sxdq]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_15

vpmovzxdq ymm1, [rdx]
lea rsi, [rel .exp_zxdq]
vpcmpeqb ymm2, ymm1, [rsi]
vpmovmskb eax, ymm2
cmp eax, 0xffffffff
jne .fail_16

; --- 7. vpmuldq & vpmuludq (256-bit, garbage odd lanes, self-alias) ---
lea rdx, [rel .pmull_a]
lea rcx, [rel .pmull_b]
vmovdqu ymm2, [rdx]
vmovdqu ymm3, [rcx]

vpmuldq ymm1, ymm2, ymm3
lea rsi, [rel .exp_pmuldq]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_17

vpmuludq ymm1, ymm2, ymm3
lea rsi, [rel .exp_pmuludq]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_18

; Self-aliasing: dst == src1
vmovdqu ymm5, ymm2
vpmuldq ymm5, ymm5, ymm3
lea rsi, [rel .exp_pmuldq]
vpcmpeqb ymm4, ymm5, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_19

; Self-aliasing: dst == src2
vmovdqu ymm5, ymm3
vpmuludq ymm5, ymm2, ymm5
lea rsi, [rel .exp_pmuludq]
vpcmpeqb ymm4, ymm5, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_20

; --- 8. vcvtpd2ps xmm, ymm & yword [mem] (check upper 128 zeroed) ---
lea rdx, [rel .doubles_ps]
vmovupd ymm2, [rdx]
vpcmpeqd ymm1, ymm1, ymm1 ; poison upper 128 bits of ymm1
vcvtpd2ps xmm1, ymm2
lea rsi, [rel .exp_cvtpd2ps]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_21

vpcmpeqd ymm1, ymm1, ymm1
vcvtpd2ps xmm1, yword [rdx]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_22

; --- 9. vcvtpd2dq & vcvttpd2dq xmm, ymm (rounding, truncation, overflow, NaN, Inf) ---
lea rdx, [rel .doubles_frac]
vmovupd ymm2, [rdx]
vpcmpeqd ymm1, ymm1, ymm1
vcvtpd2dq xmm1, ymm2
lea rsi, [rel .exp_cvtpd2dq_frac]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_23

vpcmpeqd ymm1, ymm1, ymm1
vcvttpd2dq xmm1, ymm2
lea rsi, [rel .exp_cvttpd2dq_frac]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_24

lea rdx, [rel .doubles_edge1]
vmovupd ymm2, [rdx]
vpcmpeqd ymm1, ymm1, ymm1
vcvtpd2dq xmm1, ymm2
lea rsi, [rel .exp_edge1]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_25

vpcmpeqd ymm1, ymm1, ymm1
vcvttpd2dq xmm1, ymm2
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_26

lea rdx, [rel .doubles_edge2]
vmovupd ymm2, [rdx]
vpcmpeqd ymm1, ymm1, ymm1
vcvtpd2dq xmm1, ymm2
lea rsi, [rel .exp_edge2]
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_27

vpcmpeqd ymm1, ymm1, ymm1
vcvttpd2dq xmm1, ymm2
vpcmpeqb ymm4, ymm1, [rsi]
vpmovmskb eax, ymm4
cmp eax, 0xffffffff
jne .fail_28

xor eax, eax
hlt

.fail_1: mov eax, 1
hlt
.fail_2: mov eax, 2
hlt
.fail_3: mov eax, 3
hlt
.fail_4: mov eax, 4
hlt
.fail_5: mov eax, 5
hlt
.fail_6: mov eax, 6
hlt
.fail_7: mov eax, 7
hlt
.fail_8: mov eax, 8
hlt
.fail_9: mov eax, 9
hlt
.fail_10: mov eax, 10
hlt
.fail_11: mov eax, 11
hlt
.fail_12: mov eax, 12
hlt
.fail_13: mov eax, 13
hlt
.fail_14: mov eax, 14
hlt
.fail_15: mov eax, 15
hlt
.fail_16: mov eax, 16
hlt
.fail_17: mov eax, 17
hlt
.fail_18: mov eax, 18
hlt
.fail_19: mov eax, 19
hlt
.fail_20: mov eax, 20
hlt
.fail_21: mov eax, 21
hlt
.fail_22: mov eax, 22
hlt
.fail_23: mov eax, 23
hlt
.fail_24: mov eax, 24
hlt
.fail_25: mov eax, 25
hlt
.fail_26: mov eax, 26
hlt
.fail_27: mov eax, 27
hlt
.fail_28: mov eax, 28
hlt

align 32
.bytes:
  db 0x80, 0x7f, 0xff, 0x01, 0x81, 0x00, 0xfe, 0x02
  db 0x90, 0x10, 0xa0, 0x20, 0xb0, 0x30, 0xc0, 0x40

.exp_sxbw:
  dw 0xff80, 0x007f, 0xffff, 0x0001, 0xff81, 0x0000, 0xfffe, 0x0002
  dw 0xff90, 0x0010, 0xffa0, 0x0020, 0xffb0, 0x0030, 0xffc0, 0x0040

.exp_zxbw:
  dw 0x0080, 0x007f, 0x00ff, 0x0001, 0x0081, 0x0000, 0x00fe, 0x0002
  dw 0x0090, 0x0010, 0x00a0, 0x0020, 0x00b0, 0x0030, 0x00c0, 0x0040

.exp_sxbd:
  dd 0xffffff80, 0x0000007f, 0xffffffff, 0x00000001
  dd 0xffffff81, 0x00000000, 0xfffffffe, 0x00000002

.exp_zxbd:
  dd 0x00000080, 0x0000007f, 0x000000ff, 0x00000001
  dd 0x00000081, 0x00000000, 0x000000fe, 0x00000002

.exp_sxbq:
  dq 0xffffffffffffff80, 0x000000000000007f
  dq 0xffffffffffffffff, 0x0000000000000001

.exp_zxbq:
  dq 0x0000000000000080, 0x000000000000007f
  dq 0x00000000000000ff, 0x0000000000000001

.words:
  dw 0x8000, 0x7fff, 0xffff, 0x0001, 0x8001, 0x0000, 0xfffe, 0x1234

.exp_sxwd:
  dd 0xffff8000, 0x00007fff, 0xffffffff, 0x00000001
  dd 0xffff8001, 0x00000000, 0xfffffffe, 0x00001234

.exp_zxwd:
  dd 0x00008000, 0x00007fff, 0x0000ffff, 0x00000001
  dd 0x00008001, 0x00000000, 0x0000fffe, 0x00001234

.exp_sxwq:
  dq 0xffffffffffff8000, 0x0000000000007fff
  dq 0xffffffffffffffff, 0x0000000000000001

.exp_zxwq:
  dq 0x0000000000008000, 0x0000000000007fff
  dq 0x000000000000ffff, 0x0000000000000001

.dwords:
  dd 0x80000000, 0x7fffffff, 0xffffffff, 0x00000001

.exp_sxdq:
  dq 0xffffffff80000000, 0x000000007fffffff
  dq 0xffffffffffffffff, 0x0000000000000001

.exp_zxdq:
  dq 0x0000000080000000, 0x000000007fffffff
  dq 0x00000000ffffffff, 0x0000000000000001

.pmull_a:
  dd -3, 0xdeadbeef, 7, 0xcafebabe, 0x80000000, 0x11111111, 100000, 0x22222222

.pmull_b:
  dd 5, 0x33333333, -9, 0x44444444, -2, 0x55555555, 100000, 0x66666666

.exp_pmuldq:
  dq -15, -63, 4294967296, 10000000000

.exp_pmuludq:
  dq 0x00000004fffffff1, 0x00000006ffffffc1, 0x7fffffff00000000, 10000000000

.doubles_ps:
  dq 1.5, -2.25, 0.0, -0.0

.exp_cvtpd2ps:
  dd 0x3fc00000, 0xc0100000, 0x00000000, 0x80000000
  dq 0, 0

.doubles_frac:
  dq 1.6, -1.6, 2.5, -2.5

.exp_cvtpd2dq_frac:
  dd 2, -2, 2, -2
  dq 0, 0

.exp_cvttpd2dq_frac:
  dd 1, -1, 2, -2
  dq 0, 0

.doubles_edge1:
  dq 2147483647.0, -2147483648.0, 2147483648.0, 0x7ff8000000000000

.exp_edge1:
  dd 0x7fffffff, 0x80000000, 0x80000000, 0x80000000
  dq 0, 0

.doubles_edge2:
  dq 0x7ff0000000000000, 0xfff0000000000000, -2147483649.0, 0.0

.exp_edge2:
  dd 0x80000000, 0x80000000, 0x80000000, 0
  dq 0, 0
