%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "Env": { "FEX_MULTIBLOCK": "1", "FEX_HOTCOUNT": "0" },
  "RegData": {
    "XMM0": ["0x0000000000000000", "0x0000000000000000"],
    "XMM1": ["0x4325000043250000", "0x4325000043250000"],
    "XMM2": ["0x40a0000040a00000", "0x40a0000040a00000"],
    "XMM3": ["0x0000000000000000", "0x0000000000000000"]
  }
}
%endif

; VEX encoded 128-bit instructions zero the upper half of the YMM register.
; FEX doesn't zero it in a loop if it already is zero on all ways into the loop. But the code ahead of the loop could keep the upper
; half in a host register, and didn't write its zero back on the way into the loop, because the loop used to zero it first.
; The upper half from before that came back then.

mov rsp, 0xe0000ff0
lea rdx, [rel .data]
vmovaps ymm5, [rdx + 32]

; Goes into the loop.
vmovaps ymm4, [rdx]
mov ebx, 1
call .test
vextractf128 xmm0, ymm4, 1
vmovaps xmm1, xmm4

; Goes around the loop.
vmovaps ymm4, [rdx]
xor ebx, ebx
call .test
vextractf128 xmm3, ymm4, 1
vmovaps xmm2, xmm4
hlt

.test:
vpmovmskb eax, ymm4
test eax, eax
jne .skip_store
vmovaps [rdx + 64], ymm4
.skip_store:
vmovaps xmm4, [rdx + 32]
test bl, bl
je .end
; The loop zeroes the upper half of this before anything reads it.
vaddps ymm4, ymm5, ymm5
mov ecx, 31
.loop:
vaddps xmm4, xmm4, xmm5
dec ecx
jnz .loop
.end:
ret

align 32
.data:
dd 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
dd 5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0
dd 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
