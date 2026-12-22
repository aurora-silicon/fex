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
    "XMM9": ["0x408000003f800000", "0x4100000040400000", "0", "0"],
    "XMM10": ["0x4100000028800000", "0xc05ffffec0000002", "0", "0"],
    "XMM11": ["0x40e0000040a00000", "0x4130000041100000", "0", "0"],
    "XMM12": ["0x0000000080000000", "0x41700000c1200000", "0", "0"],
    "XMM13": ["0x4010000000000000", "0xc027000000000000", "0", "0"],
    "XMM14": ["0x4046800000000000", "0x4037c00000000000", "0", "0"],
    "XMM15": ["0xc02c000000000000", "0xc00c000000000000", "0", "0"],
    "RAX": "0xfffffff500000002",
    "RBX": "0x0000000000000003",
    "RCX": "0x0000001ffffffffc",
    "RDX": "0x000003e800000007",
    "RSI": "0xffb886be80198007",
    "RDI": "0x009e007d003c002f",
    "R8": "0x0098797e800f800d",
    "R9": "0x0002000f003c0035",
    "R10": "0x0000000480000001",
    "R11": "0x000002bc00000003",
    "R12": "0x0000001ffffffff8",
    "R13": "0xffffff388000000c",
    "R14": "0xffffffe100000004",
    "R15": "0x00000019fffffffa"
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

; Integer VMLA / VMLS (32-bit wrapping)
vmovdqu xmm10, [rel .i32_a]
vmovdqu xmm11, [rel .i32_b]
vmovdqu xmm12, [rel .i32_c]
pmulld xmm10, xmm11
paddd xmm12, xmm10
pxor xmm10, xmm10
movq rax, xmm12
pextrq rbx, xmm12, 1

vmovdqu xmm10, [rel .i32_a]
vmovdqu xmm11, [rel .i32_b]
vmovdqu xmm12, [rel .i32_c]
pmulld xmm10, xmm11
psubd xmm12, xmm10
pxor xmm10, xmm10
movq rcx, xmm12
pextrq rdx, xmm12, 1

; Integer VMLA / VMLS (16-bit wrapping)
vmovdqu xmm10, [rel .i16_a]
vmovdqu xmm11, [rel .i16_b]
vmovdqu xmm12, [rel .i16_c]
pmullw xmm10, xmm11
paddw xmm12, xmm10
pxor xmm10, xmm10
movq rsi, xmm12
pextrq rdi, xmm12, 1

vmovdqu xmm10, [rel .i16_a]
vmovdqu xmm11, [rel .i16_b]
vmovdqu xmm12, [rel .i16_c]
pmullw xmm10, xmm11
psubw xmm12, xmm10
pxor xmm10, xmm10
movq r8, xmm12
pextrq r9, xmm12, 1

; 3-insn broadcast + pmulld + paddd / psubd -> VMLAElement / VMLSElement
vmovdqu xmm11, [rel .i32_b]
vmovdqu xmm12, [rel .i32_a]
vmovdqu xmm13, [rel .i32_c]
pshufd xmm10, xmm11, 0xaa
pmulld xmm10, xmm12
paddd xmm13, xmm10
pxor xmm10, xmm10
movq r10, xmm13
pextrq r11, xmm13, 1

vmovdqu xmm11, [rel .i32_b]
vmovdqu xmm12, [rel .i32_a]
vmovdqu xmm13, [rel .i32_c]
pshufd xmm10, xmm11, 0x55
pmulld xmm10, xmm12
psubd xmm13, xmm10
pxor xmm10, xmm10
movq r12, xmm13
pextrq r13, xmm13, 1

; Non-commutative psubd minuend (product - addend) must not fold to MLS.
vmovdqu xmm10, [rel .i32_a]
vmovdqu xmm11, [rel .i32_b]
vmovdqu xmm12, [rel .i32_c]
pmulld xmm10, xmm11
psubd xmm10, xmm12
movq r14, xmm10

; 3-insn VMLAElement where destination aliases lane source (Dst == Vector2).
vmovdqu xmm10, [rel .i32_b]
vmovdqu xmm12, [rel .i32_a]
vmovdqu xmm13, [rel .i32_c]
pshufd xmm10, xmm10, 0xff
pmulld xmm10, xmm12
paddd xmm10, xmm13
movq r15, xmm10

; VFNMADD231PS indexed FMLS with single-rounding check in lane 0.
vmovups xmm10, [rel .vfnmadd_add]
vmovups xmm12, [rel .vfnmadd_vec1]
vmovups xmm13, [rel .below_one]
vpshufd xmm14, xmm13, 0
vfnmadd231ps xmm10, xmm12, xmm14
vxorps xmm14, xmm14, xmm14

; VFMSUB231PS where destination aliases both lane source and addend.
vmovups xmm11, [rel .values]
vmovups xmm12, [rel .vfmsub_vec1]
vpshufd xmm14, xmm11, 0xaa
vfmsub231ps xmm11, xmm12, xmm14
vxorps xmm14, xmm14, xmm14

; Double-precision VFNMADD231PD and VFNMSUB231PD by element.
vmovupd xmm12, [rel .doubles]
vmovupd xmm13, [rel .d_add]
vpermilpd xmm14, xmm12, 3
vfnmadd231pd xmm13, xmm12, xmm14
vxorpd xmm14, xmm14, xmm14

vmovupd xmm15, [rel .d_add]
vpermilpd xmm14, xmm12, 0
vfnmsub231pd xmm15, xmm12, xmm14
vxorpd xmm14, xmm14, xmm14

; VFNMSUB231PS where destination aliases both vector and addend, plus signed zeros.
vmovups xmm12, [rel .vfnmsub_in]
vmovups xmm14, [rel .values]
vpshufd xmm14, xmm14, 0xff
vfnmsub231ps xmm12, xmm12, xmm14
vxorps xmm14, xmm14, xmm14

; Double-precision VFMSUB213PD by element (overwrites broadcast in place).
vpermilpd xmm14, xmm15, 3
vfmsub213pd xmm14, xmm15, xmm13

hlt

align 32
.values: dd 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
.ones: times 4 dd 1.0
.integers: dd -1, 0x80000000, 3, 4
.doubles: dq 2.0, 3.0
.minus_one: times 4 dd -1.0
.above_one: times 4 dd 0x3f800001
.below_one: dd 0x3f7ffffe, 0, 0, 0
.vfnmadd_add: dd 1.0, 10.0, -5.0, 0.5
.vfnmadd_vec1: dd 0x3f800001, 2.0, -3.0, 4.0
.vfmsub_vec1: dd 2.0, 3.0, 4.0, 5.0
.vfnmsub_in: dd 0x00000000, 0x80000000, 2.0, -3.0
.d_add: dq 10.0, -2.5
.i32_a: dd 0x80000001, -3, 0x7fffffff, 100
.i32_b: dd 3, 7, 2, -5
.i32_c: dd 0x7fffffff, 10, 5, 500
.i16_a: dw 0x7fff, 0x8001, 1000, 0xfff0, 3, 4, 5, 6
.i16_b: dw 3, 5, 100, 7, 0xffff, 0x8000, 11, 13
.i16_c: dw 10, 20, 30, 40, 50, 60, 70, 80
