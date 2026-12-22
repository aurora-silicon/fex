%ifdef CONFIG
{
  "RegData": {
    "XMM0": ["0xFFFFFFFFFFFFFFFF", "0x0000000000000000"],
    "XMM1": ["0x4142434445464748", "0x0000000000000000"],
    "XMM2": ["0x4142434445464748", "0x5152535455565758"],
    "XMM3": ["0x00000000FFFFFFFF", "0x0000000000000000"]
  }
}
%endif

; MOVQ2DQ clears the upper half of its destination. FEX copied whatever an earlier instruction of the same block had left there: the result of a
; 128-bit operation on the MMX register, or the upper half of the source of MOVDQ2Q.

  pxor mm0, mm0
  pcmpeqb mm0, mm0
  pcmpeqw xmm0, xmm0
  movq2dq xmm0, mm0

  movups xmm2, [rel .data]
  pcmpeqw xmm1, xmm1
  movdq2q mm1, xmm2
  movq2dq xmm1, mm1

  pcmpeqw xmm3, xmm3
  pcmpeqd mm2, mm2
  psrlq mm2, 32
  movq2dq xmm3, mm2
  hlt

align 16
.data:
dq 0x4142434445464748, 0x5152535455565758
