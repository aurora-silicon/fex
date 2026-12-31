%ifdef CONFIG
{
  "HostFeatures": ["AVX", "SHA"],
  "RegData": {
    "XMM0": ["0x461b52543dd7ebdf", "0x4be7e95e84d21cdc", "0x0000000000000000", "0x0000000000000000"],
    "XMM3": ["0xd62dec5e179e6b8f", "0xf32a25a67c54878d", "0x0000000000000000", "0x0000000000000000"]
  }
}
%endif

; FEX removes a shuffle that only the SHA-1 instruction after it uses.
; The VEX shuffle also clears the upper half of the YMM register, which has to stay clear.

vmovaps ymm0, [rel .data]
vmovaps ymm1, [rel .data + 32]
vmovaps ymm2, [rel .data + 64]
vmovaps ymm3, [rel .data]

vpshufd xmm0, xmm1, 0x1b
sha1rnds4 xmm0, xmm2, 1

vpshufd xmm3, xmm1, 0x1b
sha1msg2 xmm3, xmm2

hlt

align 32
.data:
dq 0x91b7584a2265b1f5, 0xcd613e30d8f16adf, 0x1027c4d1c386bbc4, 0x1e2feb89414c343c
dq 0xc2ce6f447ed4d57b, 0x78e510617311d8a3, 0x612e7696a6cecc1b, 0x35bf992dc9e9c616
dq 0x7ce42c8218072e8c, 0xe4b06ce60741c7a8, 0x63ca828dd5f4b3b2, 0x9b810e766ec9d286
