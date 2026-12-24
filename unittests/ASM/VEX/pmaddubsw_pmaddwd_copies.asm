%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x046136100034007c",
    "XMM10": ["0x3bc4d64361e5605a", "0x6b0a9b8a006cd7ca", "0x0f72112cfff40027", "0x1094567c3b6d03b7"],
    "XMM11": ["0x3bc4d64361e5605a", "0x6b0a9b8a006cd7ca", "0x046136100034007c", "0xfdd46af8441a0148"],
    "XMM12": ["0x0000000000000000", "0x0000000000000000", "0x046a2294006500e6", "0x51c453082bd402b9"],
    "XMM13": ["0x3bc4d64361e5605a", "0x6b0a9b8a006cd7ca", "0x001706d2ff7c00ba", "0x28b446dc006c040c"],
    "XMM15": ["0x0392a496fff9e91d", "0x03c067cc058f3766", "0xffbe00000004e800", "0x000edc00fe7e1200"]
  },
  "HostFeatures": ["AVX"]
}
%endif

; If PMADDWD overwrites the result of PMADDUBSW, FEX can turn the two into one dot product and drop the first result.
; Here an instruction in between copies that result, and the copy goes to the upper half of a YMM register or to an MMX register.
; FEX only writes these at the end of the block. The copies have to get the result of PMADDUBSW, not what the register had before.
; Each block has enough pairs for the dot product. No memory access is in between, because that would keep the result anyway.

lea rdx, [rel .data]
vmovdqa ymm1, [rdx]
vmovdqa ymm4, [rdx + 32]
vmovdqa ymm7, [rdx + 64]
vmovdqa ymm9, [rdx + 96]
vmovdqa ymm2, [rel .coefficients]
vmovdqa ymm3, [rel .ones]
vmovdqa ymm0, [rel .old]
vpxor ymm15, ymm15, ymm15
movq mm0, [rel .old]
movq mm1, mm0
jmp .vinserti128

align 16
.vinserti128:
vpmaddubsw xmm0, xmm1, xmm2
vinserti128 ymm10, ymm4, xmm0, 1
vpmaddwd xmm0, xmm0, xmm3
vpmaddubsw xmm6, xmm7, xmm2
vpmaddwd xmm6, xmm6, xmm3
vpmaddubsw xmm8, xmm9, xmm2
vpmaddwd xmm8, xmm8, xmm3
vpaddd ymm15, ymm15, ymm0
vpaddd ymm15, ymm15, ymm6
vpsubd ymm15, ymm15, ymm8
jmp .vperm2i128

align 16
.vperm2i128:
vpmaddubsw ymm0, ymm7, ymm2
vperm2i128 ymm11, ymm4, ymm0, 0x20
vpmaddwd ymm0, ymm0, ymm3
vpmaddubsw ymm6, ymm4, ymm2
vpmaddwd ymm6, ymm6, ymm3
vpmaddubsw ymm8, ymm1, ymm2
vpmaddwd ymm8, ymm8, ymm3
vpslld ymm15, ymm15, 3
vpaddd ymm15, ymm15, ymm0
vpaddd ymm15, ymm15, ymm6
vpsubd ymm15, ymm15, ymm8
jmp .vpermq

align 16
.vpermq:
vpmaddubsw xmm0, xmm9, xmm2
vpermq ymm12, ymm0, 0x4e
vpmaddwd xmm0, xmm0, xmm3
vpmaddubsw xmm6, xmm1, xmm2
vpmaddwd xmm6, xmm6, xmm3
vpmaddubsw xmm8, xmm4, xmm2
vpmaddwd xmm8, xmm8, xmm3
vpslld ymm15, ymm15, 3
vpaddd ymm15, ymm15, ymm0
vpaddd ymm15, ymm15, ymm6
vpsubd ymm15, ymm15, ymm8
movdqa xmm0, xmm4
movdqa xmm6, xmm9
movdqa xmm8, xmm7
jmp .sse

align 16
.sse:
pmaddubsw xmm0, xmm2
vinsertf128 ymm13, ymm4, xmm0, 1
pmaddwd xmm0, xmm3
pmaddubsw xmm6, xmm2
pmaddwd xmm6, xmm3
pmaddubsw xmm8, xmm2
pmaddwd xmm8, xmm3
vpslld ymm15, ymm15, 3
vpaddd ymm15, ymm15, ymm0
vpaddd ymm15, ymm15, ymm6
vpsubd ymm15, ymm15, ymm8
movdqa xmm0, xmm7
movdqa xmm6, xmm1
movdqa xmm8, xmm4
jmp .movdq2q

align 16
.movdq2q:
movq mm0, mm1
pmaddubsw xmm0, xmm2
movdq2q mm1, xmm0
pmaddwd xmm0, xmm3
pmaddubsw xmm6, xmm2
pmaddwd xmm6, xmm3
pmaddubsw xmm8, xmm2
pmaddwd xmm8, xmm3
vpslld ymm15, ymm15, 3
vpaddd ymm15, ymm15, ymm0
vpaddd ymm15, ymm15, ymm6
vpsubd ymm15, ymm15, ymm8
jmp .end

align 16
.end:
movq rax, mm1
emms
hlt

align 32
.data:
  dq 0xed0f7b61121e2007, 0x2b02ff967764e1a7
  dq 0x9375a1822ad08eea, 0x22c59437cd37230f
  dq 0x3bc4d64361e5605a, 0x6b0a9b8a006cd7ca
  dq 0x84e26d4a1533c95f, 0x6a2e2625c597a804
  dq 0x6c8f25f574402359, 0x1e7fe4d289230868
  dq 0x46b92f43bc905a17, 0x9fb7f3091147a9e6
  dq 0x4b1df0c29a357e68, 0xd3067fb1582ce94d
  dq 0x5ca8e1370fd2b649, 0xf0813de47a9615c2

align 32
; No pair can saturate.
.coefficients:
  dq 0x11fbf63a01ff0101, 0x64e41c647f010203
  dq 0x80000080017f4040, 0x04ffff81c0c08101

align 32
.ones:
  dq 0x0001000100010001, 0x0001000100010001
  dq 0x0001000100010001, 0x0001000100010001

; What the first register has before
.old:
  dq 0x1111111111111111, 0x2222222222222222
  dq 0x3333333333333333, 0x4444444444444444
