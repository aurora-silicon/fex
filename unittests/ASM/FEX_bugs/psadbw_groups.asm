%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "XMM0": ["0x7F8", "0x3FC", "0x100", "0xFF"],
    "XMM1": ["0x7F8", "0x3FC", "0x100", "0xFF"],
    "XMM2": ["0x7F8", "0x3FC", "0x5555555555555555", "0xAAAAAAAAAAAAAAAA"],
    "XMM3": ["0x7F8", "0x3FC", "0", "0"],
    "XMM4": ["0", "0", "0", "0"]
  }
}
%endif

; Distinct sums in every group of eight bytes, including the maximum 8 * 255.
; Exercise both destination aliases, with differences in both directions.
vmovdqa ymm0, [rel .a]
vmovdqa ymm1, [rel .b]
vmovdqa ymm2, ymm0
vmovdqa ymm3, ymm1
vmovdqa ymm4, ymm0
vpsadbw ymm0, ymm0, ymm1
vpsadbw ymm1, ymm4, ymm1
psadbw xmm2, [rel .b]
vpsadbw xmm3, xmm4, xmm3
vpsadbw ymm4, ymm4, ymm4
hlt

align 32
.a:
dq 0x00FF00FF00FF00FF, 0xFF00FF00FF00FF00
dq 0x5555555555555555, 0xAAAAAAAAAAAAAAAA
.b:
dq 0xFF00FF00FF00FF00, 0
dq 0x7535753575357535, 0xAAFFAAAAAAAAAA00
