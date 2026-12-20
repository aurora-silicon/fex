%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "XMM0": ["0x4100000040800000", "0x4180000041400000", "0x4240000042200000", "0x4280000042600000"],
    "XMM1": ["0x40e0000040800000", "0x4150000041200000", "0", "0"],
    "XMM2": ["0x40c0000040400000", "0x4140000041100000", "0", "0"],
    "XMM3": ["0x40a0000040400000", "0x4110000040e00000", "0", "0"],
    "XMM4": ["0x80000000fffffffd", "0x0000000c00000009"],
    "XMM5": ["0x4018000000000000", "0x4022000000000000", "0", "0"],
    "XMM6": ["0xa8800000a8800000", "0xa8800000a8800000", "0", "0"],
    "XMM7": ["0x4000000040000000", "0x4000000040000000"],
    "XMM8": ["0x4080000040000000", "0x4100000040c00000"],
    "XMM9": ["0x408000003f800000", "0x4100000040400000", "0", "0"]
  }
}
%endif

vmovups ymm10, [rel .values]
vmovups xmm11, [rel .ones]

; Each 128-bit half uses its own lane 3, including the split AVX2 path.
vpshufd ymm0, ymm10, 0xff
vmulps ymm0, ymm10, ymm0

; The FMA destination aliases the lane source, then the other multiplicand.
vmovaps xmm1, xmm10
vpshufd xmm1, xmm1, 0xaa
vfmadd213ps xmm1, xmm10, xmm11
vmovaps xmm3, xmm10
vpshufd xmm12, xmm10, 0x55
vfmadd132ps xmm3, xmm11, xmm12
vxorps xmm12, xmm12, xmm12

; Overwrite the source before the multiply. The old value still supplies lane 2.
vmovaps xmm13, xmm10
vpshufd xmm2, xmm13, 0xaa
vmovaps xmm13, xmm11
vmulps xmm2, xmm10, xmm2

; Integer multiplication may exchange its operands. Check wrapping products.
vmovdqu xmm14, [rel .integers]
pshufd xmm4, xmm14, 0xaa
pmulld xmm4, xmm14

vmovupd xmm15, [rel .doubles]
vpermilpd xmm5, xmm15, 3
vmulpd xmm5, xmm15, xmm5

; (1 + 2^-23) * (1 - 2^-23) - 1 is -2^-46 with one rounding, zero with two.
vmovups xmm6, [rel .minus_one]
vmovups xmm12, [rel .above_one]
vmovups xmm13, [rel .below_one]
vpshufd xmm14, xmm13, 0
vfmadd231ps xmm6, xmm12, xmm14
vxorps xmm14, xmm14, xmm14

; A broadcast that is still live at exit must survive.
movaps xmm8, xmm10
pshufd xmm7, xmm10, 0x55
mulps xmm8, xmm7

; The 64-bit broadcast feeds a 32-bit multiply. Preserve both halves of the pair.
pshufd xmm9, xmm10, 0x44
vmulps xmm9, xmm10, xmm9

hlt

align 32
.values: dd 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
.ones: times 4 dd 1.0
.integers: dd -1, 0x80000000, 3, 4
.doubles: dq 2.0, 3.0
.minus_one: times 4 dd -1.0
.above_one: times 4 dd 0x3f800001
.below_one: dd 0x3f7ffffe, 0, 0, 0
