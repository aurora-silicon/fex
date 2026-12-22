%ifdef CONFIG
{
  "HostFeatures": ["AES", "AVX"],
  "MemoryRegions": {
    "0x100000000": "4096"
  },
  "RegData": {
    "RCX":   "0x0",
    "RDX":   "0x0",
    "XMM0":  ["0xfb09dc021d842539", "0x320b6a19978511dc"],
    "XMM1":  ["0xfb09dc021d842539", "0x320b6a19978511dc"],
    "XMM2":  ["0x8d305a88a8f64332", "0x340737e0a2983131"],
    "XMM3":  ["0x2be2f4a0bee33d19", "0x0848f8e92a8dc69a"],
    "XMM4":  ["0x2b359f68f27f9ca4", "0x49506a0243ea5b6b"],
    "XMM5":  ["0xcaeaaf3fc91219bb", "0x656087048b523726"],
    "XMM6":  ["0x876fd47303b5d1fc", "0xace00119eb20bcb0"],
    "XMM7":  ["0x2b359f68f27f9ca4", "0x49506a0243ea5b6b"],
    "XMM8":  ["0xcaeaaf3fc91219bb", "0x656087048b523726"],
    "XMM9":  ["0xcaeaaf3fc91219bb", "0x656087048b523726"],
    "XMM10": ["0x9fcb87c3c3affa77", "0x39675f3bbf04d3a1"],
    "XMM11": ["0xcaeaaf3fc91219bb", "0x656087048b523726"],
    "XMM12": ["0xc3108f9bcb502561", "0xec0835fb20512900"],
    "XMM13": ["0xce614f3d1cb0144f", "0x7a2dba27462ebd9c"],
    "XMM14": ["0x2b359f68f27f9ca4", "0x49506a0243ea5b6b", "0x0", "0x0"],
    "XMM15": ["0x2b359f68f27f9ca4", "0x49506a0243ea5b6b", "0x0", "0x0"]
  }
}
%endif

mov rbp, 0x100000000
lea rsi, [rel .enc_rk]
lea rdi, [rel .dec_rk]

; 1) Full 10-round FIPS-197 AES-128 encrypt using register round keys (pxor + 9x aesenc + aesenclast)
movdqa xmm0,  [rel .pt]
movdqa xmm5,  [rsi + 16 * 0]
movdqa xmm6,  [rsi + 16 * 1]
movdqa xmm7,  [rsi + 16 * 2]
movdqa xmm8,  [rsi + 16 * 3]
movdqa xmm9,  [rsi + 16 * 4]
movdqa xmm10, [rsi + 16 * 5]
movdqa xmm11, [rsi + 16 * 6]
movdqa xmm12, [rsi + 16 * 7]
movdqa xmm13, [rsi + 16 * 8]
movdqa xmm14, [rsi + 16 * 9]
movdqa xmm15, [rsi + 16 * 10]

pxor       xmm0, xmm5
aesenc     xmm0, xmm6
aesenc     xmm0, xmm7
aesenc     xmm0, xmm8
aesenc     xmm0, xmm9
aesenc     xmm0, xmm10
aesenc     xmm0, xmm11
aesenc     xmm0, xmm12
aesenc     xmm0, xmm13
aesenc     xmm0, xmm14
aesenclast xmm0, xmm15

; 2) Full 10-round FIPS-197 AES-128 encrypt using memory round keys
movdqa     xmm1, [rel .pt]
pxor       xmm1, [rsi + 16 * 0]
aesenc     xmm1, [rsi + 16 * 1]
aesenc     xmm1, [rsi + 16 * 2]
aesenc     xmm1, [rsi + 16 * 3]
aesenc     xmm1, [rsi + 16 * 4]
aesenc     xmm1, [rsi + 16 * 5]
aesenc     xmm1, [rsi + 16 * 6]
aesenc     xmm1, [rsi + 16 * 7]
aesenc     xmm1, [rsi + 16 * 8]
aesenc     xmm1, [rsi + 16 * 9]
aesenclast xmm1, [rsi + 16 * 10]

; 3) Full 10-round FIPS-197 AES-128 decrypt from ciphertext (pxor + 9x aesdec + aesdeclast)
movdqa     xmm2, xmm0
pxor       xmm2, [rdi + 16 * 0]
aesdec     xmm2, [rdi + 16 * 1]
aesdec     xmm2, [rdi + 16 * 2]
aesdec     xmm2, [rdi + 16 * 3]
aesdec     xmm2, [rdi + 16 * 4]
aesdec     xmm2, [rdi + 16 * 5]
aesdec     xmm2, [rdi + 16 * 6]
aesdec     xmm2, [rdi + 16 * 7]
aesdec     xmm2, [rdi + 16 * 8]
aesdec     xmm2, [rdi + 16 * 9]
aesdeclast xmm2, [rdi + 16 * 10]

; 4) Multi-use movdqa snapshots must preserve intermediate values verbatim
movdqa     xmm5, [rel .pt]
pxor       xmm5, [rsi + 16 * 0]
movdqa     xmm3, xmm5
aesenc     xmm5, [rsi + 16 * 1]
movdqa     xmm4, xmm5
aesenclast xmm5, [rsi + 16 * 2]

; 5) Self-key aliasing (aesenc xmm6, xmm6) must not fuse away prior key XOR
movdqa     xmm6, [rel .pt]
pxor       xmm6, [rsi + 16 * 0]
aesenc     xmm6, [rsi + 16 * 1]
aesenc     xmm6, xmm6

; 6) Memory store of intermediate round must preserve post-XOR value
movdqa     xmm8, [rel .pt]
pxor       xmm8, [rsi + 16 * 0]
aesenc     xmm8, [rsi + 16 * 1]
movdqu     [rbp], xmm8
aesenclast xmm8, [rsi + 16 * 2]
movdqu     xmm7, [rbp]

; 7) Clobbering key register between fused rounds must preserve original SSA key
movdqa     xmm9,  [rel .pt]
movdqa     xmm12, [rsi + 16 * 1]
pxor       xmm9,  [rsi + 16 * 0]
aesenc     xmm9,  xmm12
movdqa     xmm12, [rsi + 16 * 10]
aesenclast xmm9,  [rsi + 16 * 2]

; 8) Chained rounds without preceding pxor + mixed aesenc -> aesdeclast
movdqa     xmm10, [rel .pt]
aesenc     xmm10, [rsi + 16 * 1]
aesenc     xmm10, [rsi + 16 * 2]
aesdeclast xmm10, [rsi + 16 * 3]

; 9) 2-way interleaved rounds (parallel lanes sharing round keys)
movdqa     xmm11, [rel .pt]
movdqa     xmm12, xmm0
movdqa     xmm13, [rsi + 16 * 0]
movdqa     xmm14, [rsi + 16 * 1]
movdqa     xmm15, [rsi + 16 * 2]
pxor       xmm11, xmm13
pxor       xmm12, xmm13
aesenc     xmm11, xmm14
aesenc     xmm12, xmm14
aesenclast xmm11, xmm15
aesenclast xmm12, xmm15

; 10) Self-keyed prior round followed by another round (aesenc xmm6, xmm6 -> aesenc xmm6, xmm7)
; Start a fresh block so xmm6 is loaded via LoadRegister (not forwarded from RegCache),
; verifying we do not refresh OldPrevKey (xmm6) after StoreNode overwrote xmm6.
movdqa     xmm14, xmm6
movdqa     xmm15, xmm7
movdqa     xmm6,  [rel .pt]
movdqa     xmm7,  [rsi + 16 * 1]
lea        rax,   [rel .test10]
jmp        rax
.test10:
aesenc     xmm6,  xmm6
aesenc     xmm6,  xmm7
movdqa     xmm13, xmm6
movdqa     xmm6,  xmm14
movdqa     xmm7,  xmm15

; Save xmm12/xmm13 so tests 11-14 can use them as round key registers.
movdqu     [rbp + 64], xmm12
movdqu     [rbp + 80], xmm13
vmovdqa    xmm12, [rsi + 16 * 0]
vmovdqa    xmm13, [rsi + 16 * 1]

; 11) 128-bit VEX vaesenc -> legacy SSE aesenc on SVE256 must preserve upper-128-bit zeroing
;     and produce the exact chained result (compare against unfused vaesenc+vaesenc).
vmovdqu    ymm14, [rel .ymm_poison]
vaesenc    xmm14, xmm2, xmm12
aesenc     xmm14, xmm13
vmovdqu    ymm15, [rel .ymm_poison]
vaesenc    xmm15, xmm2, xmm12
vaesenc    xmm15, xmm15, xmm13
vpxor      ymm14, ymm14, ymm15
vmovdqu    [rbp + 128], ymm14
mov        rcx, [rbp + 128]
or         rcx, [rbp + 136]
or         rcx, [rbp + 144]
or         rcx, [rbp + 152]

; 12) 128-bit VEX vpxor (distinct srcs) -> 128-bit VEX vaesenc on SVE256 (exercises Remove(State) + RegCache)
vmovdqu    ymm14, [rel .ymm_poison]
vpxor      xmm14, xmm2, xmm12
vaesenc    xmm14, xmm14, xmm13
vmovdqu    [rbp + 160], ymm14
mov        rdx, [rbp + 160]
xor        rdx, [rbp + 160]
or         rdx, [rbp + 176]
or         rdx, [rbp + 184]
; Also verify lower 128 bits match xmm4 (AESEnc(pt ^ rk0, rk1)).
vpxor      xmm15, xmm14, xmm4
vmovdqu    [rbp + 192], xmm15
or         rdx, [rbp + 192]
or         rdx, [rbp + 200]

; 13) 128-bit VEX vpxor (distinct srcs) -> legacy SSE aesenc on SVE256:
;     must not leave removed State in RegCache and must keep ymm14[255:128] zeroed.
vmovdqu    ymm14, [rel .ymm_poison]
vpxor      xmm14, xmm2, xmm12
aesenc     xmm14, xmm13

; 14) 128-bit VEX vpxor (dest == src1) -> legacy SSE aesenc on SVE256:
;     must not delete vpxor's StoreRegister that zeroed ymm15[255:128].
vmovdqu    ymm15, [rel .ymm_poison]
vpxor      xmm15, xmm15, xmm12
aesenc     xmm15, xmm13

movdqu     xmm12, [rbp + 64]
movdqu     xmm13, [rbp + 80]

hlt

align 32
.ymm_poison:
dq 0x8d305a88a8f64332, 0x340737e0a2983131, 0xdeadbeefcafebabe, 0x0123456789abcdef

align 16
.pt:
dq 0x8d305a88a8f64332, 0x340737e0a2983131

align 16
.enc_rk:
dq 0xa6d2ae2816157e2b, 0x3c4fcf098815f7ab
dq 0xb12c548817fefaa0, 0x05766c2a3939a323
dq 0x43b9967af295c2f2, 0x7ff659737a803559
dq 0x3efe16477d47803d, 0x3b887a6d447e231e
dq 0x7f5b52a841a544ef, 0x00ad0bdb3b2571b6
dq 0x879d837cf8c6d1d4, 0xbc15f911bcb8f2ca
dq 0xfd3e0b117aa3886d, 0xfd9300ca4186f9db
dq 0xf3c95f5f0ef7544e, 0x4fdca64eb24fa684
dq 0xd2ba8db52173d2ea, 0x2f298d7f60f52b31
dq 0x21dcfa19f36677ac, 0x6e005c574129d128
dq 0x8925eec9a8f914d0, 0xa60c63b6c80c3fe1

align 16
.dec_rk:
dq 0x8925eec9a8f914d0, 0xa60c63b6c80c3fe1
dq 0xfeea1913635a7b0c, 0xb4fb4c66908839b0
dq 0x9db0621f5a927ddf, 0x247375d66e6220a3
dq 0xc7221fc04776c012, 0x4a115575f3d242bc
dq 0x8054dfd276d8fc6e, 0xb9c317c934f05d7c
dq 0xf68c23bcfc0aa36e, 0x8d334ab5b4a482ae
dq 0x0a8680d213448890, 0x3997c81b4228a112
dq 0x19c20842f7131f7c, 0x7bbf690948ae21c0
dq 0xeed1173eeb0575cc, 0x331148c9516c2982
dq 0x05d462f2a708372b, 0x627d614bbfbd3ebc
dq 0xa6d2ae2816157e2b, 0x3c4fcf098815f7ab
