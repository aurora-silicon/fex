%ifdef CONFIG
{
  "RegData": {
    "XMM0": ["0xAAAAAAAABBBBBBBB", "0x3333333344444444", "0", "0"],
    "XMM3": ["0xAAAAAAAA22222222", "0x33333333DDDDDDDD", "0x5555555566666666", "0x9999999988888888"],
    "XMM4": ["0xAAAAAAAABBBBBBBB", "0x3333333344444444", "0x5555555566666666", "0x9999999988888888"],
    "XMM5": ["0xAAAAAAAA22BBBBBB", "0x33CCCCCCDDDDDDDD", "0x5555555566666666", "0x9912991288348834"],
    "XMM6": ["0xAAAAAAAA22222222", "0x33333333DDDDDDDD", "0", "0"],
    "XMM7": ["0xAAAAAAAA22BBBBBB", "0x33CCCCCCDDDDDDDD", "0", "0"]
  },
  "Mode": "32BIT",
  "Env": { "FEX_HOSTFEATURES" : "enableavx" },
  "HostFeatures": ["AVX"]
}
%endif

; The variable blends have the register of the mask in bits [7:4] of the immediate. 32-bit code has only eight registers, and the CPU ignores
; bit 7 there. Assemblers don't set it, so the instructions are written as bytes. The mask is ymm2 in all of them, with bit 7 set.

vmovups ymm0, [rel .not_selected]
vmovups ymm1, [rel .selected]
vmovups ymm2, [rel .mask]

; vblendvps ymm3, ymm0, ymm1, ymm2
db 0xC4, 0xE3, 0x7D, 0x4A, 0xD9, 0xA0
; vblendvpd ymm4, ymm0, ymm1, ymm2
db 0xC4, 0xE3, 0x7D, 0x4B, 0xE1, 0xA0
; vpblendvb ymm5, ymm0, ymm1, ymm2
db 0xC4, 0xE3, 0x7D, 0x4C, 0xE9, 0xA0

; vblendvps xmm6, xmm0, xmm1, xmm2
db 0xC4, 0xE3, 0x79, 0x4A, 0xF1, 0xA0
; vpblendvb xmm7, xmm0, xmm1, xmm2
db 0xC4, 0xE3, 0x79, 0x4C, 0xF9, 0xA0
; vblendvpd xmm0, xmm0, xmm1, xmm2
db 0xC4, 0xE3, 0x79, 0x4B, 0xC1, 0xA0

hlt

align 32
.not_selected:
dq 0xAAAAAAAABBBBBBBB, 0xCCCCCCCCDDDDDDDD, 0xEEEEEEEEFFFFFFFF, 0x9999999988888888
.selected:
dq 0x1111111122222222, 0x3333333344444444, 0x5555555566666666, 0x1212121234343434
.mask:
dq 0x0000000080000000, 0x8000000000000000, 0x8080808080808080, 0x0080008000800080
