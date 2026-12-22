%ifdef CONFIG
{
  "RegData": {
    "XMM0": ["0x0000000100000000", "0x8000000000000000", "0x0000000000000000", "0x0000000200000002"],
    "XMM1": ["0x0000000000000001", "0x0000000080000000", "0x0000000000000000", "0x0000000100000001"],
    "XMM2": ["0x0000000100000000", "0x8000000000000000", "0x0000000000000000", "0x0000000000000000"],
    "XMM3": ["0x0000000000000001", "0x0000000080000000", "0x0000000000000000", "0x0000000000000000"],
    "XMM4": ["0x0000000000000000", "0x4142434445464748", "0x0000000000000000", "0x5152535455565758"],
    "XMM5": ["0xFFFFFFFFFFFFFFFF", "0x1112131415161718", "0xFFFFFFFFFFFFFFFF", "0x2122232425262728"]
  },
  "Mode": "32BIT",
  "HostFeatures": ["AVX"]
}
%endif

; VEX.W selects 64-bit elements for these instructions in 32-bit mode as well. FEX used 32-bit elements.

  mov esp, 0xe0000000
  vmovups ymm6, [rel .left]
  vmovups ymm7, [rel .count]
  vpsllvq ymm0, ymm6, ymm7
  vpsllvq xmm2, xmm6, [rel .count]
  vmovups ymm6, [rel .right]
  vpsrlvq ymm1, ymm6, [rel .count]
  vpsrlvq xmm3, xmm6, xmm7

  vmovups ymm6, [rel .mask]
  vpmaskmovq ymm4, ymm6, [rel .data]
  vpcmpeqd ymm5, ymm5, ymm5
  vmovups [esp], ymm5
  vmovups ymm7, [rel .data2]
  vpmaskmovq [esp], ymm6, ymm7
  vmovups ymm5, [esp]
  hlt

align 32
.left:  dq 0x0000000000000001, 0x0000000080000000, 0xFFFFFFFFFFFFFFFF, 0x0000000100000001
.count: dq 32, 32, 64, 1
.right: dq 0x0000000100000000, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0x0000000200000002
; Only the sign of each qword counts
.mask:  dq 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x0000000080000000, 0x8000000000000001
.data:  dq 0x3132333435363738, 0x4142434445464748, 0x4142434445464748, 0x5152535455565758
.data2: dq 0x0102030405060708, 0x1112131415161718, 0x3132333435363738, 0x2122232425262728
